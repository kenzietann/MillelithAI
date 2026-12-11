"""A small JavaScript/TypeScript benchmark: the model finishes a function, and real tests decide.

  python -m scripts.bench_ts --checkpoint checkpoints/aether-code-1

Each task is a comment and a function (or class) header. The model writes the body greedily
(temperature 0), the code is cut where the function ends, and then it runs under Node with
assert tests that the model never sees. The score is the share of tasks that pass at the first try.

The 26 tasks are our own and small, so this measures everyday coding, not the whole of a language.
Generated code runs on this machine with a 10 second limit and no tests that touch the network or
the disk, but it is still model-written code: run it only here, in this folder.
"""

import argparse
import subprocess
import tempfile
import time
from pathlib import Path

import mlx.core as mx

from aether.checkpoint import load_checkpoint
from aether.generate import trim_at_markers

HEADER = 'import assert from "node:assert/strict";\n'

TASKS = [
    # ---- JavaScript ----
    dict(name="sumArray", lang="js",
         prompt="// Return the sum of all numbers in the array.\nfunction sumArray(nums) {\n",
         tests='assert.equal(sumArray([1, 2, 3]), 6); assert.equal(sumArray([]), 0); assert.equal(sumArray([-1, 1, 5]), 5);'),
    dict(name="isPalindrome", lang="js",
         prompt="// Return true if s reads the same forwards and backwards, ignoring case and anything that is not a letter or digit.\nfunction isPalindrome(s) {\n",
         tests='assert.equal(isPalindrome("A man, a plan, a canal: Panama"), true); assert.equal(isPalindrome("hello"), false); assert.equal(isPalindrome(""), true);'),
    dict(name="fizzBuzz", lang="js",
         prompt='// Return an array of strings for 1..n: "Fizz" for multiples of 3, "Buzz" for multiples of 5, "FizzBuzz" for both, otherwise the number as a string.\nfunction fizzBuzz(n) {\n',
         tests='assert.deepEqual(fizzBuzz(5), ["1", "2", "Fizz", "4", "Buzz"]); assert.equal(fizzBuzz(15)[14], "FizzBuzz");'),
    dict(name="reverseWords", lang="js",
         prompt="// Reverse the order of the words in a sentence. Words are separated by single spaces.\nfunction reverseWords(s) {\n",
         tests='assert.equal(reverseWords("one two three"), "three two one"); assert.equal(reverseWords("a"), "a");'),
    dict(name="unique", lang="js",
         prompt="// Return a new array without duplicates, keeping the first occurrence of each value.\nfunction unique(arr) {\n",
         tests='assert.deepEqual(unique([1, 2, 1, 3, 2]), [1, 2, 3]); assert.deepEqual(unique([]), []);'),
    dict(name="chunk", lang="js",
         prompt="// Split arr into chunks of the given size. The last chunk may be smaller.\nfunction chunk(arr, size) {\n",
         tests='assert.deepEqual(chunk([1, 2, 3, 4, 5], 2), [[1, 2], [3, 4], [5]]); assert.deepEqual(chunk([], 3), []);'),
    dict(name="flatten", lang="js",
         prompt="// Flatten a nested array of any depth into one flat array.\nfunction flatten(arr) {\n",
         tests='assert.deepEqual(flatten([1, [2, [3, [4]], 5]]), [1, 2, 3, 4, 5]); assert.deepEqual(flatten([]), []);'),
    dict(name="countWords", lang="js",
         prompt="// Count how many times each lowercase word appears. Words are separated by whitespace. Return an object from word to count.\nfunction countWords(s) {\n",
         tests='assert.deepEqual(countWords("the cat The dog"), { the: 2, cat: 1, dog: 1 });'),
    dict(name="factorial", lang="js",
         prompt="// Return n! for a whole number n >= 0.\nfunction factorial(n) {\n",
         tests='assert.equal(factorial(0), 1); assert.equal(factorial(5), 120); assert.equal(factorial(10), 3628800);'),
    dict(name="fib", lang="js",
         prompt="// Return the n-th Fibonacci number, with fib(0) = 0 and fib(1) = 1.\nfunction fib(n) {\n",
         tests='assert.equal(fib(0), 0); assert.equal(fib(1), 1); assert.equal(fib(10), 55); assert.equal(fib(20), 6765);'),
    dict(name="groupBy", lang="js",
         prompt="// Group the items of arr by the string that fn(item) returns. Return an object whose values are arrays.\nfunction groupBy(arr, fn) {\n",
         tests='assert.deepEqual(groupBy([1, 2, 3, 4, 5], (x) => (x % 2 === 0 ? "even" : "odd")), { odd: [1, 3, 5], even: [2, 4] });'),
    dict(name="binarySearch", lang="js",
         prompt="// Return the index of target in the sorted array, or -1 if it is not there. Use binary search.\nfunction binarySearch(sorted, target) {\n",
         tests='assert.equal(binarySearch([1, 3, 5, 7, 9], 7), 3); assert.equal(binarySearch([1, 3, 5, 7, 9], 4), -1); assert.equal(binarySearch([], 1), -1);'),
    dict(name="mergeSorted", lang="js",
         prompt="// Merge two sorted arrays of numbers into one sorted array.\nfunction mergeSorted(a, b) {\n",
         tests='assert.deepEqual(mergeSorted([1, 3, 5], [2, 4, 6]), [1, 2, 3, 4, 5, 6]); assert.deepEqual(mergeSorted([], [1]), [1]);'),
    dict(name="twoSum", lang="js",
         prompt="// Return the indices [i, j] with i < j of two numbers in nums that add up to target, or null if there are none.\nfunction twoSum(nums, target) {\n",
         tests='assert.deepEqual(twoSum([2, 7, 11, 15], 9), [0, 1]); assert.deepEqual(twoSum([3, 2, 4], 6), [1, 2]); assert.equal(twoSum([1, 2], 10), null);'),
    dict(name="isAnagram", lang="js",
         prompt="// Return true if the two strings contain exactly the same letters, in any order.\nfunction isAnagram(a, b) {\n",
         tests='assert.equal(isAnagram("listen", "silent"), true); assert.equal(isAnagram("abc", "abd"), false); assert.equal(isAnagram("a", "aa"), false);'),
    dict(name="camelToSnake", lang="js",
         prompt="// Convert a camelCase string to snake_case.\nfunction camelToSnake(s) {\n",
         tests='assert.equal(camelToSnake("helloWorldFoo"), "hello_world_foo"); assert.equal(camelToSnake("simple"), "simple");'),
    dict(name="parseQuery", lang="js",
         prompt='// Parse a query string like "a=1&b=two" into an object of strings.\nfunction parseQuery(q) {\n',
         tests='assert.deepEqual(parseQuery("a=1&b=two"), { a: "1", b: "two" }); assert.deepEqual(parseQuery(""), {});'),
    dict(name="range", lang="js",
         prompt="// Return the numbers from start up to but not including end, stepping by step (default 1).\nfunction range(start, end, step = 1) {\n",
         tests='assert.deepEqual(range(0, 5), [0, 1, 2, 3, 4]); assert.deepEqual(range(1, 10, 3), [1, 4, 7]); assert.deepEqual(range(5, 5), []);'),
    dict(name="pick", lang="js",
         prompt="// Return a new object with only the given keys that exist in obj.\nfunction pick(obj, keys) {\n",
         tests='assert.deepEqual(pick({ a: 1, b: 2, c: 3 }, ["a", "c", "z"]), { a: 1, c: 3 });'),
    dict(name="compose", lang="js",
         prompt="// Return a function that applies the given functions from right to left.\nfunction compose(...fns) {\n",
         tests='assert.equal(compose((x) => x + 1, (x) => x * 2)(5), 11);'),
    # ---- TypeScript ----
    dict(name="sumBy", lang="ts",
         prompt="// Return the sum of fn(item) over all items.\nfunction sumBy<T>(items: T[], fn: (item: T) => number): number {\n",
         tests='assert.equal(sumBy([{ n: 1 }, { n: 2 }, { n: 4 }], (x) => x.n), 7); assert.equal(sumBy([], () => 1), 0);'),
    dict(name="activeNames", lang="ts",
         prompt="interface User {\n  name: string;\n  age: number;\n  active: boolean;\n}\n\n// Return the names of the active users, sorted alphabetically.\nfunction activeNames(users: User[]): string[] {\n",
         tests='assert.deepEqual(activeNames([{ name: "bo", age: 3, active: true }, { name: "al", age: 5, active: true }, { name: "cy", age: 9, active: false }]), ["al", "bo"]);'),
    dict(name="Stack", lang="ts", max_new_tokens=260,
         prompt="// A stack with push(item), pop() and peek() (both return undefined when empty) and size().\nclass Stack<T> {\n  private items: T[] = [];\n\n",
         tests='const s = new Stack<number>(); s.push(1); s.push(2); assert.equal(s.peek(), 2); assert.equal(s.pop(), 2); assert.equal(s.size(), 1); assert.equal(s.pop(), 1); assert.equal(s.pop(), undefined);'),
    dict(name="safeParseInt", lang="ts",
         prompt="type Result<T> = { ok: true; value: T } | { ok: false; error: string };\n\n// Parse an integer string. Return { ok: true, value } for a valid integer like \"42\" or \"-7\", otherwise { ok: false, error } with a message.\nfunction safeParseInt(s: string): Result<number> {\n",
         tests='const a = safeParseInt("42"); assert.equal(a.ok, true); assert.equal(a.ok && a.value, 42); const b = safeParseInt("x"); assert.equal(b.ok, false); assert.equal(typeof (!b.ok && b.error), "string"); assert.equal((safeParseInt("-7") as any).value, -7);'),
    dict(name="isNonEmptyString", lang="ts",
         prompt="// A type guard: true only for strings that have at least one non-whitespace character.\nfunction isNonEmptyString(x: unknown): x is string {\n",
         tests='assert.equal(isNonEmptyString("a"), true); assert.equal(isNonEmptyString("  "), false); assert.equal(isNonEmptyString(5), false); assert.equal(isNonEmptyString(""), false);'),
]


def cut_at_end(prompt_depth_one_text):
    """The text up to and including the brace that closes the function or class (we start inside it)."""
    depth, quote, escaped, index = 1, None, False, 0
    text = prompt_depth_one_text
    while index < len(text):
        char = text[index]
        if quote:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = None
        elif char in "\"'`":
            quote = char
        elif char == "/" and text[index:index + 2] == "//":
            newline = text.find("\n", index)
            index = len(text) if newline == -1 else newline
            continue
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[: index + 1]
        index += 1
    return None


def run_task(task, body, folder):
    """Run the finished code and its tests under Node; return (passed, reason)."""
    suffix = ".ts" if task["lang"] == "ts" else ".mjs"
    path = Path(folder) / f"{task['name']}{suffix}"
    path.write_text(HEADER + task["prompt"].rstrip() + body + "\n\n" + task["tests"] + "\n")
    try:
        done = subprocess.run(["node", str(path)], capture_output=True, text=True, timeout=10, cwd=folder)
    except subprocess.TimeoutExpired:
        return False, "timeout"
    if done.returncode == 0:
        return True, ""
    lines = [line for line in done.stderr.splitlines() if line.strip()]
    reason = next((line for line in lines if "Error" in line), lines[0] if lines else "failed")
    kind = "syntax" if "SyntaxError" in done.stderr else "assertion" if "AssertionError" in done.stderr else "error"
    return False, f"{kind}: {reason.strip()[:90]}"


def main():
    parser = argparse.ArgumentParser(description="JavaScript/TypeScript function benchmark")
    parser.add_argument("--checkpoint", default="checkpoints/aether-code-1")
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.2, help="0 is greedy; this model loops when greedy")
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--repetition-penalty", type=float, default=1.05)
    parser.add_argument("--samples", type=int, default=3, help="tries per task; the score is the average pass rate")
    parser.add_argument("--show", action="store_true", help="print every generated body")
    parser.add_argument("--only", default=None, help="comma separated task names, for example sumArray,Stack")
    args = parser.parse_args()

    model, tokenizer = load_checkpoint(args.checkpoint)
    tasks = TASKS
    if args.only:
        wanted = args.only.split(",")
        tasks = [task for task in TASKS if task["name"] in wanted]
    results = []
    with tempfile.TemporaryDirectory() as folder:
        for task in tasks:
            start = time.time()
            outcomes, reasons, last_body = [], [], ""
            for _ in range(args.samples):
                prompt_ids = mx.array([tokenizer.encode(task["prompt"].rstrip())])
                generated = model.generate(
                    prompt_ids, task.get("max_new_tokens", args.max_new_tokens),
                    args.temperature, args.top_k, args.repetition_penalty,
                )
                text = trim_at_markers(tokenizer.decode(generated[0, prompt_ids.shape[1]:].tolist()))
                body = cut_at_end(text)
                if body is None:
                    passed, reason, body = False, "the function never ends", text
                else:
                    passed, reason = run_task(task, body, folder)
                outcomes.append(passed)
                if not passed:
                    reasons.append(reason)
                last_body = body
                if args.show:
                    print(("PASS " if passed else "FAIL ") + task["prompt"].rstrip() + body + "\n")
            rate = sum(outcomes) / len(outcomes)
            results.append((task, rate, reasons[0] if reasons else ""))
            print(f"{sum(outcomes)}/{len(outcomes)}  {task['lang']}  {task['name']:<18} {reasons[0] if reasons else ''}  ({time.time() - start:.0f}s)", flush=True)

    for lang in ("js", "ts"):
        mine = [rate for task, rate, _ in results if task["lang"] == lang]
        if mine:
            print(f"{lang}: {100 * sum(mine) / len(mine):.0f}% pass@1 over {len(mine)} tasks")
    total = sum(rate for _, rate, _ in results)
    print(f"all: {100 * total / len(results):.0f}% pass@1 over {len(results)} tasks, {args.samples} samples each")


if __name__ == "__main__":
    main()
