from aether.bpe import BPETokenizer
from scripts.serve_gguf import (
    FILE_TOKEN, FIM_MIDDLE_TOKEN, FIM_PREFIX_TOKEN, FIM_SUFFIX_TOKEN, build_prompt_ids, completion_response, cut_at_suffix, finish, guess_path, heal_whitespace, split_fill_in_the_middle, tidy,
)

SPECIALS = [FILE_TOKEN, FIM_PREFIX_TOKEN, FIM_SUFFIX_TOKEN, FIM_MIDDLE_TOKEN]
tokenizer = BPETokenizer.train("function add(a, b) { return a + b; }\n" * 20, 300, special_tokens=SPECIALS, pattern="code")
ids = lambda name: tokenizer.special_token_id(name)

# fill in the middle: file marker, path, prefix, suffix, middle marker, in the order of training
prompt = build_prompt_ids(tokenizer, "function add(a, b) {\n", "}\n", "src/a.ts", room=200)
assert prompt[0] == ids(FILE_TOKEN) and prompt[-1] == ids(FIM_MIDDLE_TOKEN)
assert prompt.index(ids(FIM_PREFIX_TOKEN)) < prompt.index(ids(FIM_SUFFIX_TOKEN)) < len(prompt) - 1
print("the fill-in-the-middle prompt has the training layout")

# too much code is cut at the start of the prefix and the end of the suffix, never the markers
long_prefix, long_suffix = "a" * 400, "b" * 400
cut = build_prompt_ids(tokenizer, long_prefix, long_suffix, "x.ts", room=100)
assert len(cut) <= 100 and cut[-1] == ids(FIM_MIDDLE_TOKEN) and cut.count(ids(FIM_SUFFIX_TOKEN)) == 1
plain = build_prompt_ids(tokenizer, long_prefix, None, "x.ts", room=100)
assert len(plain) <= 100 and plain[-1] != ids(FIM_MIDDLE_TOKEN)
print("a long prompt is cut to fit, keeping the markers")

# the answer stops where the model starts a marker
body = tokenizer.encode("return 1;")
text, reason = finish(tokenizer, body + [ids(FILE_TOKEN)] + tokenizer.encode("junk"), max_tokens=50)
assert text == "return 1;" and reason == "stop"
text, reason = finish(tokenizer, body, max_tokens=len(body))
assert reason == "length"
text, reason = finish(tokenizer, tokenizer.encode("a;\nb;"), max_tokens=50, stops=["\n"])
assert text == "a;" and reason == "stop"
print("the answer stops at a marker, a stop text or the length limit")

# whitespace left for the model, and tidy trailing lines
assert heal_whitespace("class A {\n  ") == ("class A {", "\n  ")
assert heal_whitespace("x = ") == ("x =", " ")
assert tidy("a;\n\n\n", "", None) == "a;"
assert tidy("  return 1;\n\n", "function f() {\n", "}\n") == "  return 1;\n"  # cursor on an empty line: keep one newline
assert tidy("2, 3\n", "f(1, ", "));\n") == "2, 3"  # in the middle of a line: no newline
assert tidy("x\n", "{\n  ", "\n}") == "x"  # the code after already starts a new line
print("whitespace is healed and trailing blank lines are removed")

# Zed writes the markers into the prompt text (its "qwen" format)
zed = "<|fim_prefix|>function add(a, b) {\n  return <|fim_suffix|>\n}\n<|fim_middle|>"
assert split_fill_in_the_middle(zed) == ("function add(a, b) {\n  return ", "\n}\n")
assert split_fill_in_the_middle("// header\n" + zed) == ("// header\nfunction add(a, b) {\n  return ", "\n}\n")
assert split_fill_in_the_middle("plain code") is None
print("fill-in-the-middle markers written into the prompt are understood")

# the model writes on into the code that already follows the cursor: cut where it repeats it
assert cut_at_suffix("[];\n  }\n\n  more() {}", ";\n  }\n}\n") == ("[]", True)
assert cut_at_suffix("2));\nmore", "));\n") == ("2", True)  # a short suffix must match whole
assert cut_at_suffix("a + b;", "\n}\n") == ("a + b;", False)  # no overlap: kept as it is
assert cut_at_suffix("anything", "") == ("anything", False)
assert cut_at_suffix(";\n  }", ";\n  }\n}") == ("", True)  # it only repeats: nothing to insert
print("the answer is cut where it repeats the code after the cursor")

# editors parse the answer strictly (Zed refused one without an id)
answer = completion_response("x", "stop", 10, 1, 7)
assert answer["id"] == "cmpl-aether-7" and answer["object"] == "text_completion" and isinstance(answer["created"], int)
assert answer["choices"][0] == {"index": 0, "text": "x", "logprobs": None, "finish_reason": "stop"}
assert answer["usage"] == {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11}
print("the answer has every field of the OpenAI format")

# the editor never says which file it is in: guess it from the code
assert guess_path("use std::collections::HashMap;\n\nfn main() {\n    let mut counts = HashMap::new();\n") == "src/main.rs"
assert guess_path("impl Shape for Circle {\n    fn area(&self) -> f64 {\n") == "src/main.rs"
assert guess_path("import { Component } from '@angular/core';\nexport class App {\n  items = [1].map((n) => n);\n") == "src/main.ts"
assert guess_path("<div class=\"card\">\n  <button>Save</button>\n</div>\n") == "src/index.html"
assert guess_path("x = 1") == "src/main.ts"  # nothing to go on: TypeScript, the main language of the model
print("the file type is guessed from the code")
