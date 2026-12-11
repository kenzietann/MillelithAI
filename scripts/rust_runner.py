"""Compile and test Rust code written by the model: the Rust side of the self-improvement loop.

A Rust task is like a JavaScript one (see scripts/self_improve.py), with lang "rs":
  prompt     a comment and an item header that ends right after the opening brace and newline
  tests      the lines inside one #[test] function (assert!, assert_eq!), which use `super::*`
  reference  a known-good body, ending with the closing brace
  after      (optional) what must follow the body to finish the file, for example "\\n}" when the
             function is a method and the prompt opened an impl block

The model's code is compiled with rustc (a compile error is a fail, with the first error as the
reason), and then its tests run, with a 10 second limit. Generated code runs on this machine, so
use it only for our own tasks, in a temporary folder.
"""

import subprocess
import uuid
from pathlib import Path

HEADER = "#![allow(unused)]\nuse std::collections::{HashMap, HashSet};\n\n"
COMPILE_SECONDS = 120
RUN_SECONDS = 10


def cut_at_end_rust(text):
    """The text up to and including the brace that closes the function (we start inside it), or None.
    Braces inside strings, characters and comments don't count. A quote that starts a lifetime
    ('a) is not a character, so it is skipped on its own."""
    depth, index, length = 1, 0, len(text)
    while index < length:
        char = text[index]
        if text.startswith("//", index):
            newline = text.find("\n", index)
            index = length if newline == -1 else newline
            continue
        if text.startswith("/*", index):
            end = text.find("*/", index + 2)
            if end == -1:
                return None
            index = end + 2
            continue
        if char == '"':
            index += 1
            while index < length and text[index] != '"':
                index += 2 if text[index] == "\\" else 1
            if index >= length:
                return None  # a string that never ends
            index += 1
            continue
        if char == "'":
            if text[index + 1:index + 2] == "\\":  # an escaped character like '\n'
                end = text.find("'", index + 2)
                index = index + 1 if end == -1 else end + 1
            elif text[index + 2:index + 3] == "'":  # a character like 'x'
                index += 3
            else:  # a lifetime
                index += 1
            continue
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[: index + 1]
        index += 1
    return None


def rust_source(task, body):
    tests = "\n#[cfg(test)]\nmod tests {\n    use super::*;\n\n    #[test]\n    fn check() {\n" + task["tests"] + "\n    }\n}\n"
    return HEADER + task["prompt"].rstrip() + body + task.get("after", "") + "\n" + tests


def first_line(text, words):
    for line in text.splitlines():
        if any(word in line for word in words):
            return line.strip()
    lines = [line for line in text.splitlines() if line.strip()]
    return lines[0].strip() if lines else "failed"


def run_rust_task(task, body, folder):
    """Compile the finished code and run its tests; return (passed, reason). Safe to call from several
    threads at once: every call uses its own file names."""
    name = f"{task['name']}_{uuid.uuid4().hex[:8]}"
    source, binary = Path(folder) / f"{name}.rs", Path(folder) / name
    source.write_text(rust_source(task, body))
    try:
        compiled = subprocess.run(
            ["rustc", "--edition", "2021", "--test", "-C", "opt-level=0", "-A", "warnings", str(source), "-o", str(binary)],
            capture_output=True, text=True, timeout=COMPILE_SECONDS, cwd=folder,
        )
        if compiled.returncode != 0:
            return False, "compile: " + first_line(compiled.stderr, ["error"])[:90]
        try:
            ran = subprocess.run([str(binary)], capture_output=True, text=True, timeout=RUN_SECONDS, cwd=folder)
        except subprocess.TimeoutExpired:
            return False, "timeout"
        if ran.returncode == 0:
            return True, ""
        return False, "test: " + first_line(ran.stdout + ran.stderr, ["panicked", "assertion"])[:90]
    except subprocess.TimeoutExpired:
        return False, "compile timeout"
    finally:
        for path in (source, binary):
            path.unlink(missing_ok=True)
