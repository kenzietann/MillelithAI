"""Build a folder you can hand to a friend, so they can run Aether Code on their own computer.

  python -m scripts.make_bundle --checkpoint checkpoints/millelith-aether-2 --output dist/aether-code-bundle

It needs llama.cpp installed here (llama-quantize). The folder holds the 16-bit model (about 1 GB,
the default) and the 4-bit one (about 0.3 GB, for a slow computer), the tokenizer, the little server that speaks the editor format, a start script for macOS/Linux and one
for Windows, and a README. The friend needs llama.cpp and Python 3, nothing else.
"""

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

README = """# Aether Code, local code completion

A small (489M parameters) code model, trained from scratch on TypeScript, Angular, NestJS, Rust,
HTML/CSS, shell and SQL. It runs on your own computer and completes code, including filling in the
middle of a file. Nothing leaves your machine.

It is a base model, not a chat model: it continues code, it does not answer questions. It is good at
framework boilerplate (Angular, NestJS, TypeORM) and weak at algorithm logic, so read what it writes.

## What you need

- about 1.5 GB of free memory (a slow computer can use the small 4-bit model instead: `./start.sh small`,
  `start.bat small`; it needs about 0.5 GB and is a little less exact)
- Python 3 (no packages to install)
- llama.cpp: download the build for your system from https://github.com/ggml-org/llama.cpp/releases
  (or `brew install llama.cpp` on macOS). Make sure `llama-server` can be run from a terminal.

## Run it

macOS / Linux:  `./start.sh`          (small model: `./start.sh small`)
Windows:        `start.bat`           (small model: `start.bat small`)

This starts the model on port 8088 and a small server on port 8089. Leave the window open.

Try it:

    curl localhost:8089/v1/completions -H "Content-Type: application/json" \\
      -d '{"prompt": "function add(a, b) {\\n  return ", "suffix": "\\n}\\n", "max_tokens": 20}'

`prompt` is the code before the cursor and `suffix` the code after it. Leave out `suffix` to just
continue the text.

## Zed

In Zed's settings.json (the settings are from Zed's documentation; not yet tried in the app itself):

    "edit_predictions": {
      "provider": "open_ai_compatible_api",
      "open_ai_compatible_api": {
        "api_url": "http://localhost:8089/v1/completions",
        "model": "aether-code",
        "prompt_format": "qwen",
        "max_output_tokens": 64
      }
    }

Use `"prompt_format": "qwen"`: Zed then writes `<|fim_prefix|>code<|fim_suffix|>code<|fim_middle|>`
into the prompt, which are the names of this model's own markers. The server turns them into the
real marker tokens. Other editors that can call an OpenAI-style completions URL work the same way.

## Notes

- The tokenizer is applied by `scripts/serve_gguf.py`, not by llama.cpp: this model splits text into
  words with its own rule, which llama.cpp does not know. That is why the server is needed.
- On a slow computer lower `max_tokens`; the model writes at several dozen tokens per second or more
  on a modern laptop CPU (measured on one fast Apple chip only, so this is a guess for yours).
"""

START_SH = """#!/usr/bin/env bash
# starts the model (llama.cpp) and the editor-format server; Ctrl+C stops both
set -euo pipefail
cd "$(dirname "$0")"
command -v llama-server >/dev/null || { echo "llama-server was not found: install llama.cpp first (see README.md)" >&2; exit 1; }
MODEL=aether-code-f16.gguf
[[ "${1:-}" == "small" ]] && MODEL=aether-code-q4.gguf
echo "model: $MODEL"
llama-server -m "$MODEL" -c 2048 --port 8088 >llama-server.log 2>&1 &
LLAMA_PID=$!
trap 'kill $LLAMA_PID 2>/dev/null || true' EXIT
echo "starting the model (log: llama-server.log)..."
python3 -m scripts.serve_gguf --tokenizer tokenizer.json
"""

START_BAT = """@echo off
rem starts the model (llama.cpp) and the editor-format server; close the window to stop both
cd /d "%~dp0"
where llama-server >nul 2>nul || (echo llama-server was not found: install llama.cpp first, see README.md & exit /b 1)
set MODEL=aether-code-f16.gguf
if /i "%1"=="small" set MODEL=aether-code-q4.gguf
echo model: %MODEL%
start "aether model" /min cmd /c "llama-server -m %MODEL% -c 2048 --port 8088 > llama-server.log 2>&1"
echo starting the model (log: llama-server.log)...
python -m scripts.serve_gguf --tokenizer tokenizer.json
taskkill /f /im llama-server.exe >nul 2>nul
"""


def main():
    parser = argparse.ArgumentParser(description="build the folder to share Aether Code")
    parser.add_argument("--checkpoint", default="checkpoints/millelith-aether-2")
    parser.add_argument("--output", default="dist/aether-code-bundle")
    parser.add_argument("--quant", default="Q4_K_M")
    args = parser.parse_args()
    if shutil.which("llama-quantize") is None:
        raise SystemExit("llama-quantize was not found: install llama.cpp first (brew install llama.cpp)")

    out = Path(args.output)
    if out.exists():
        shutil.rmtree(out)
    (out / "aether").mkdir(parents=True)
    (out / "scripts").mkdir()

    with tempfile.TemporaryDirectory() as temp:
        full = Path(temp) / "aether-code-f16.gguf"
        subprocess.run([sys.executable, "-m", "scripts.export_gguf", "--checkpoint", args.checkpoint, "--output", str(full)], check=True)
        shutil.copy(full, out / "aether-code-f16.gguf")
        subprocess.run(["llama-quantize", str(full), str(out / "aether-code-q4.gguf"), args.quant], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)  # one warning per layer is noise

    shutil.copy(Path(args.checkpoint) / "tokenizer.json", out / "tokenizer.json")
    shutil.copy("aether/bpe.py", out / "aether" / "bpe.py")
    shutil.copy("scripts/serve_gguf.py", out / "scripts" / "serve_gguf.py")
    (out / "aether" / "__init__.py").write_text("")
    (out / "scripts" / "__init__.py").write_text("")
    (out / "README.md").write_text(README)
    (out / "start.sh").write_text(START_SH)
    (out / "start.sh").chmod(0o755)
    (out / "start.bat").write_text(START_BAT.replace("\n", "\r\n"))
    size = sum(path.stat().st_size for path in out.rglob("*") if path.is_file())
    print(f"bundle in {out}: {size / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
