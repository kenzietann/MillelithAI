"""Tests for the Rust side of the self-improvement loop: python -m tests.test_rust_runner"""

import tempfile

from scripts.make_rust_tasks import all_tasks
from scripts.rust_runner import cut_at_end_rust, run_rust_task

TASK = next(t for t in all_tasks() if t["name"] == "is_even")
LONGER = next(t for t in all_tasks() if t["name"] == "longer_of")

# the cutter stops at the brace that closes the function and ignores braces in text
assert cut_at_end_rust("\n    n % 2 == 0\n}\n\nfn other() {}") == "\n    n % 2 == 0\n}"
assert cut_at_end_rust('\n    let s = "}";\n    s.len()\n}\nfn x() {}') == '\n    let s = "}";\n    s.len()\n}'
assert cut_at_end_rust("\n    let c = '}';\n    1\n}\nrest") == "\n    let c = '}';\n    1\n}"
assert cut_at_end_rust("\n    // }\n    1\n}\nrest") == "\n    // }\n    1\n}"
assert cut_at_end_rust("\n    if a { 1 } else { 2 }\n}\nrest") == "\n    if a { 1 } else { 2 }\n}"
assert cut_at_end_rust("\n    let x: &'a str = \"{\";\n    x\n}\nmore") == "\n    let x: &'a str = \"{\";\n    x\n}"  # a lifetime is not a character
assert cut_at_end_rust("\n    never closes {") is None
print("the cutter finds the end of a Rust function")

with tempfile.TemporaryDirectory() as folder:
    assert run_rust_task(TASK, TASK["reference"], folder) == (True, "")
    passed, reason = run_rust_task(TASK, "\n    n % 2 == 1\n}", folder)
    assert not passed and reason.startswith("test:"), reason
    passed, reason = run_rust_task(TASK, "\n    n.nope()\n}", folder)
    assert not passed and reason.startswith("compile:"), reason
    passed, reason = run_rust_task(TASK, "\n    loop {}\n}", folder)
    assert not passed and reason == "timeout", reason
    assert run_rust_task(LONGER, LONGER["reference"], folder)[0]
    print("a good solution passes; wrong answers, compile errors and endless loops fail")
    import os
    assert os.listdir(folder) == [], "the temporary files are removed"
print("ok")
