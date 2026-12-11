import tempfile

from scripts.bench_ts import TASKS, cut_at_end, run_task

# A correct solution for every task. If the tests were wrong (or too easy), this file would show it:
# every reference must pass and a do-nothing answer must fail.
REFERENCE = {
    "sumArray": "\n  return nums.reduce((a, b) => a + b, 0);\n}",
    "isPalindrome": '\n  const t = s.toLowerCase().replace(/[^a-z0-9]/g, "");\n  return t === [...t].reverse().join("");\n}',
    "fizzBuzz": '\n  const out = [];\n  for (let i = 1; i <= n; i++) {\n    out.push(i % 15 === 0 ? "FizzBuzz" : i % 3 === 0 ? "Fizz" : i % 5 === 0 ? "Buzz" : String(i));\n  }\n  return out;\n}',
    "reverseWords": '\n  return s.split(" ").reverse().join(" ");\n}',
    "unique": "\n  return [...new Set(arr)];\n}",
    "chunk": "\n  const out = [];\n  for (let i = 0; i < arr.length; i += size) out.push(arr.slice(i, i + size));\n  return out;\n}",
    "flatten": "\n  return arr.flat(Infinity);\n}",
    "countWords": "\n  const counts = {};\n  for (const w of s.toLowerCase().split(/\\s+/).filter(Boolean)) counts[w] = (counts[w] || 0) + 1;\n  return counts;\n}",
    "factorial": "\n  return n <= 1 ? 1 : n * factorial(n - 1);\n}",
    "fib": "\n  let a = 0, b = 1;\n  for (let i = 0; i < n; i++) [a, b] = [b, a + b];\n  return a;\n}",
    "groupBy": "\n  const out = {};\n  for (const item of arr) (out[fn(item)] ||= []).push(item);\n  return out;\n}",
    "binarySearch": "\n  let lo = 0, hi = sorted.length - 1;\n  while (lo <= hi) {\n    const mid = (lo + hi) >> 1;\n    if (sorted[mid] === target) return mid;\n    if (sorted[mid] < target) lo = mid + 1; else hi = mid - 1;\n  }\n  return -1;\n}",
    "mergeSorted": "\n  const out = [];\n  let i = 0, j = 0;\n  while (i < a.length && j < b.length) out.push(a[i] <= b[j] ? a[i++] : b[j++]);\n  return out.concat(a.slice(i), b.slice(j));\n}",
    "twoSum": "\n  for (let i = 0; i < nums.length; i++)\n    for (let j = i + 1; j < nums.length; j++)\n      if (nums[i] + nums[j] === target) return [i, j];\n  return null;\n}",
    "isAnagram": '\n  return [...a].sort().join("") === [...b].sort().join("");\n}',
    "camelToSnake": '\n  return s.replace(/[A-Z]/g, (c) => "_" + c.toLowerCase());\n}',
    "parseQuery": '\n  const out = {};\n  if (!q) return out;\n  for (const pair of q.split("&")) { const [k, v] = pair.split("="); out[k] = v; }\n  return out;\n}',
    "range": "\n  const out = [];\n  for (let x = start; x < end; x += step) out.push(x);\n  return out;\n}",
    "pick": "\n  const out = {};\n  for (const k of keys) if (k in obj) out[k] = obj[k];\n  return out;\n}",
    "compose": "\n  return (x) => fns.reduceRight((acc, f) => f(acc), x);\n}",
    "sumBy": "\n  return items.reduce((t, item) => t + fn(item), 0);\n}",
    "activeNames": "\n  return users.filter((u) => u.active).map((u) => u.name).sort();\n}",
    "Stack": "\n  push(item: T): void { this.items.push(item); }\n  pop(): T | undefined { return this.items.pop(); }\n  peek(): T | undefined { return this.items[this.items.length - 1]; }\n  size(): number { return this.items.length; }\n}",
    "safeParseInt": '\n  if (/^-?\\d+$/.test(s)) return { ok: true, value: parseInt(s, 10) };\n  return { ok: false, error: "not an integer" };\n}',
    "isNonEmptyString": '\n  return typeof x === "string" && x.trim().length > 0;\n}',
}

assert set(REFERENCE) == {task["name"] for task in TASKS}, "every task needs a reference solution"
print(f"{len(TASKS)} tasks, one reference solution each")

with tempfile.TemporaryDirectory() as folder:
    for task in TASKS:
        body = cut_at_end(REFERENCE[task["name"]])
        assert body == REFERENCE[task["name"]], task["name"]  # the cutter keeps the whole function
        passed, reason = run_task(task, body, folder)
        assert passed, (task["name"], reason)
        # a function that does nothing must fail the tests, or the task proves nothing
        wrong, _ = run_task(task, "\n}", folder)
        assert not wrong, f"{task['name']}: an empty function passes"
print("every reference solution passes and every empty answer fails")

# the cutter ignores braces in strings and comments, and says so when the code never ends
assert cut_at_end('\n  const s = "}"; // }\n  return 1;\n}\nrest') == '\n  const s = "}"; // }\n  return 1;\n}'
assert cut_at_end("\n  if (a) {\n    return 1;\n") is None
print("the function cutter is exact")
