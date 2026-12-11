import json
import tempfile
from pathlib import Path

from scripts.self_improve import (
    keep_passing, load_tasks, read_candidates, sample_round, solution_text, validate, write_candidates,
)

GOOD = dict(
    name="addTwo", lang="js",
    prompt="// Add two numbers.\nfunction addTwo(a, b) {\n",
    tests="assert.equal(addTwo(1, 2), 3); assert.equal(addTwo(-1, 1), 0);",
    reference="  return a + b;\n}",
)
BROKEN = dict(GOOD, name="brokenTask", tests="assert.equal(addTwo(1, 2), 4);")
EMPTY_PASSES = dict(GOOD, name="vacuous", tests="assert.equal(1, 1);")


def write(folder, tasks):
    path = Path(folder) / "tasks.jsonl"
    path.write_text("\n".join(json.dumps(task) for task in tasks) + "\n")
    return path


def refused(tasks, folder, words):
    try:
        load_tasks(write(folder, tasks))
    except ValueError as error:
        assert words in str(error), error
        return True
    return False


with tempfile.TemporaryDirectory() as folder:
    assert load_tasks(write(folder, [GOOD]))[0]["name"] == "addTwo"
    assert refused([{"name": "x", "lang": "js"}], folder, "missing")
    assert refused([GOOD, GOOD], folder, "unique")
    assert refused([dict(GOOD, name="fizzBuzz")], folder, "benchmark")  # benchmark tasks must never be trained on
    print("task files are checked")

    good, bad = validate(load_tasks(write(folder, [GOOD, BROKEN, EMPTY_PASSES])))
    assert [task["name"] for task in good] == ["addTwo"]
    assert sorted(task["name"] for task, _ in bad) == ["brokenTask", "vacuous"]
    print("tasks whose reference fails, or whose tests an empty function passes, are dropped")

answers = iter([
    "  return a + b;\n}",           # passes
    "  return a + b;\n}",           # the same again: counted, kept once
    "  return a - b;\n}",           # wrong
    "  return b + a;\n}\n\nfoo()",  # passes, the text after the function is cut off
    "  return (a",                  # never ends
])
calls = []


def fake_generate(task, count):
    calls.append(count)
    return [next(answers) for _ in range(count)]


kept, passes = sample_round([GOOD], fake_generate, samples=5, batch=2)
assert calls == [2, 2, 1]  # the samples are asked for in batches
assert passes["addTwo"] == 3
assert [body.strip() for body in kept["addTwo"]] == ["return a + b;\n}", "return b + a;\n}"]
print("only passing, unique solutions are kept, written in batches")

with tempfile.TemporaryDirectory() as folder:  # generating and keeping can happen on different machines
    path = Path(folder) / "candidates.jsonl"
    write_candidates({"addTwo": ["  return a + b;\n}", "  return 0;\n}"]}, path)
    assert read_candidates(path) == {"addTwo": ["  return a + b;\n}", "  return 0;\n}"]}
    kept, passes = keep_passing([GOOD], read_candidates(path))
    assert passes["addTwo"] == 1 and len(kept["addTwo"]) == 1
print("candidates survive being written to a file and tested elsewhere")

assert solution_text(GOOD, GOOD["reference"]) == GOOD["prompt"].rstrip() + GOOD["reference"]
print("the training text is the prompt plus the body")
