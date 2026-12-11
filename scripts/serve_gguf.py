"""An editor-style completion server for Aether Code, on top of llama.cpp.

  llama-server -m aether-code-q4.gguf -c 2048 --port 8088        # llama.cpp runs the model
  python -m scripts.serve_gguf --tokenizer checkpoints/millelith-aether-2/tokenizer.json  # this script

This script listens on port 8089 and speaks the OpenAI "completions" format that editors use:

  POST /v1/completions  {"prompt": code before the cursor, "suffix": code after it, "max_tokens": 64}

With a suffix the model is asked to fill in the middle (the format it was trained on); without
one it just continues the text. It answers {"choices": [{"text": ..., "finish_reason": ...}]}.
Zed sends no suffix field: it writes <|fim_prefix|>before<|fim_suffix|>after<|fim_middle|> into the
prompt (its "qwen" prompt format), and that is understood too.

Why not let llama.cpp read the text itself? Our rule for splitting text into words is not one of
the rules llama.cpp knows, and a different split quietly makes the model worse. So the text is
split and turned into token IDs here, with our own tokenizer, and llama.cpp only gets IDs. It
needs nothing but Python and the aether folder (aether/bpe.py).
"""

import argparse
import json
import itertools
import re
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from aether.bpe import BPETokenizer

FILE_TOKEN = "<|file|>"
FIM_PREFIX_TOKEN = "<|fim_prefix|>"
FIM_SUFFIX_TOKEN = "<|fim_suffix|>"
FIM_MIDDLE_TOKEN = "<|fim_middle|>"
SPECIAL = (FILE_TOKEN, FIM_PREFIX_TOKEN, FIM_SUFFIX_TOKEN, FIM_MIDDLE_TOKEN)
REPETITION_WINDOW = 128  # the same window the model was tested with (aether/model.py)
SUFFIX_SHARE = 0.25  # of the room for the prompt, at most this share goes to the code after the cursor


# llama-server is always on this machine: never send those calls through an HTTP proxy (a school or
# office proxy in HTTP_PROXY would answer 403)
LOCAL = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def build_prompt_ids(tokenizer, prefix, suffix, path, room):
    """Token IDs of the prompt, at most `room` long. Too much code is cut where it matters least:
    the start of the code before the cursor, and the end of the code after it."""
    def plain(text):
        return tokenizer.encode(text)

    def special(name):
        return tokenizer.special_token_id(name)

    head = [special(FILE_TOKEN)] + plain(path + "\n")
    if suffix is None:
        body = plain(prefix)
        return head + body[max(0, len(body) - (room - len(head))):]
    # head, three markers, then the two pieces of code share what is left
    budget = max(0, room - len(head) - 3)
    suffix_ids = plain(suffix)[: int(budget * SUFFIX_SHARE)]
    prefix_ids = plain(prefix)
    prefix_ids = prefix_ids[max(0, len(prefix_ids) - (budget - len(suffix_ids))):]
    return (head + [special(FIM_PREFIX_TOKEN)] + prefix_ids + [special(FIM_SUFFIX_TOKEN)] + suffix_ids
            + [special(FIM_MIDDLE_TOKEN)])


FIM_IN_TEXT = re.compile(
    re.escape(FIM_PREFIX_TOKEN) + "(.*?)" + re.escape(FIM_SUFFIX_TOKEN) + "(.*?)" + re.escape(FIM_MIDDLE_TOKEN), re.S
)


def split_fill_in_the_middle(prompt):
    """(prefix, suffix) when the prompt already has the markers written into its text, as editors
    like Zed send it (its "qwen" format is <|fim_prefix|>code<|fim_suffix|>code<|fim_middle|>);
    otherwise None. Text before the first marker counts as more code before the cursor."""
    found = FIM_IN_TEXT.search(prompt)
    if found is None:
        return None
    return prompt[: found.start()] + found.group(1), found.group(2)


def cut_at_suffix(text, suffix, minimum=5):
    """The model has no end-of-middle marker: after the missing part it goes on and writes the code
    that already follows the cursor, and then more. Cut the answer where it starts to repeat the
    beginning of that code (at least `minimum` characters of it, or all of a shorter suffix)."""
    need = min(len(suffix), minimum)
    if need == 0:
        return text, False
    for start in range(len(text)):
        shared = 0
        while shared < len(suffix) and start + shared < len(text) and text[start + shared] == suffix[shared]:
            shared += 1
        if shared >= need:
            return text[:start], True
    return text, False


RUST_HINTS = re.compile(
    r"\bfn \w+|\blet mut\b|\bimpl\b|\buse (std|crate|tokio|serde)\b|\bpub (fn|struct|enum|mod)\b|println!|vec!\[|&self|&mut |->\s*Result<|::new\(|#\[derive"
)
TS_HINTS = re.compile(r"\bimport .* from\b|\bconst \w+\s*[=:]|=>|\binterface \w+|\bexport (class|const|function|interface)\b|@Component|@Injectable")
HTML_HINTS = re.compile(r"</?(div|span|html|body|section|ul|li|button|p|a|h[1-6])\b")


def guess_path(code, default="src/main.ts"):
    """The editor does not say which file it is in, and the model uses the name as a hint, so guess
    it from the code around the cursor: Rust, HTML, or else TypeScript."""
    rust, ts, html = len(RUST_HINTS.findall(code)), len(TS_HINTS.findall(code)), len(HTML_HINTS.findall(code))
    if rust > ts and rust >= html and rust > 0:
        return "src/main.rs"
    if html > ts and html > rust:
        return "src/index.html"
    return default


def tidy(text, prefix, suffix):
    """No trailing blank lines. When the cursor is on an empty line and the code after it starts on
    the next line, a finished line keeps its one newline, or it would run into that code."""
    ends_line = text.endswith("\n")
    text = text.rstrip()
    on_empty_line = prefix.split("\n")[-1].strip() == ""
    wants_newline = suffix is not None and on_empty_line and not suffix.startswith("\n")
    return text + "\n" if ends_line and wants_newline else text


def heal_whitespace(prefix):
    """(code to ask with, whitespace that was cut off its end). The model learned a newline glued to
    the next line's indentation, never alone at the end, so the whitespace is left for the model to write."""
    stripped = prefix.rstrip()
    return stripped, prefix[len(stripped):]


def finish(tokenizer, new_ids, max_tokens, stops=()):
    """(text, finish_reason): the answer ends where the model starts a marker, or at a stop text."""
    special_ids = set(tokenizer.special_token_ids.values())
    reason = "length" if len(new_ids) >= max_tokens else "stop"
    for position, token_id in enumerate(new_ids):
        if token_id in special_ids:  # the next file, or a new fill-in-the-middle block: not the answer
            new_ids, reason = new_ids[:position], "stop"
            break
    text = tokenizer.decode(new_ids)
    for stop in stops:
        found = text.find(stop)
        if found != -1:
            text, reason = text[:found], "stop"
    return text, reason


def completion_response(text, reason, prompt_tokens, completion_tokens, number):
    """The full OpenAI "text completion" object. Editors parse it strictly: Zed rejects an answer
    without an id, so every field of the format is present."""
    return {
        "id": f"cmpl-aether-{number}", "object": "text_completion", "created": int(time.time()), "model": "aether-code",
        "choices": [{"index": 0, "text": text, "logprobs": None, "finish_reason": reason}],
        "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
                  "total_tokens": prompt_tokens + completion_tokens},
    }


class Completer:
    counter = itertools.count(1)

    def __init__(self, tokenizer, llama_url, context_length, default_path):
        self.tokenizer, self.llama_url = tokenizer, llama_url.rstrip("/")
        self.context_length, self.default_path = context_length, default_path

    def complete(self, request):
        max_tokens = int(request.get("max_tokens") or 64)
        stops = request.get("stop") or []
        stops = [stops] if isinstance(stops, str) else stops
        suffix = request.get("suffix")
        prefix, cut_off = request.get("prompt") or "", ""
        in_text = split_fill_in_the_middle(prefix) if suffix is None else None
        if in_text is not None:  # the editor wrote the markers into the prompt
            prefix, suffix = in_text
        if suffix is None:  # a plain continuation; with a suffix the model is used to any cut
            prefix, cut_off = heal_whitespace(prefix)
        ids = build_prompt_ids(
            self.tokenizer, prefix, suffix,
            request.get("path") or self.default_path or guess_path(prefix + (suffix or "")),
            room=self.context_length - max_tokens,
        )
        body = {
            "prompt": ids, "n_predict": max_tokens, "return_tokens": True, "cache_prompt": True,
            "temperature": float(request.get("temperature", 0.2)), "top_k": 40, "top_p": 1.0, "min_p": 0.0,
            "repeat_penalty": 1.05, "repeat_last_n": REPETITION_WINDOW,
            # the markers are never an answer; stopping there saves time
            "stop": [], "seed": request.get("seed", -1),
        }
        call = urllib.request.Request(self.llama_url + "/completion", json.dumps(body).encode(),
                                      {"Content-Type": "application/json"})
        with LOCAL.open(call, timeout=300) as reply:
            new_ids = json.loads(reply.read())["tokens"]
        text, reason = finish(self.tokenizer, new_ids, max_tokens, stops)
        if suffix is not None:
            text, repeated = cut_at_suffix(text, suffix)
            reason = "stop" if repeated else reason
        if text.startswith(cut_off):  # the model wrote the whitespace we held back: the editor has it already
            text = text[len(cut_off):]
        text = tidy(text, prefix, suffix)
        return completion_response(text, reason, len(ids), len(new_ids), next(self.counter))


def make_handler(completer):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code, payload):
            data = json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path in ("/health", "/v1/models"):
                self._send(200, {"status": "ok", "data": [{"id": "aether-code", "object": "model"}]})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            if self.path.rstrip("/") not in ("/v1/completions", "/completions"):
                return self._send(404, {"error": "not found"})
            try:
                request = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                self._send(200, completer.complete(request))
            except urllib.error.URLError as error:
                self._send(502, {"error": f"llama-server is not reachable: {error}"})
            except (ValueError, KeyError) as error:
                self._send(400, {"error": str(error)})

        def log_message(self, *args):  # no line per request
            pass

    return Handler


def main():
    parser = argparse.ArgumentParser(description="OpenAI-style completion server for Aether Code on llama.cpp")
    parser.add_argument("--tokenizer", default="checkpoints/millelith-aether-2/tokenizer.json")
    parser.add_argument("--llama-url", default="http://localhost:8088")
    parser.add_argument("--port", type=int, default=8089)
    parser.add_argument("--context-length", type=int, default=2048, help="the same as llama-server's -c")
    parser.add_argument("--path", default=None, help="always tell the model it is editing this file (default: guess from the code)")
    args = parser.parse_args()

    tokenizer = BPETokenizer.from_dict(json.loads(Path(args.tokenizer).read_text()))
    completer = Completer(tokenizer, args.llama_url, args.context_length, args.path)
    print(f"completion server on http://localhost:{args.port}/v1/completions, model from {args.llama_url}")
    ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(completer)).serve_forever()


if __name__ == "__main__":
    main()
