"""Writes the training tasks for the self-improvement loop (scripts/self_improve.py).

  python -m scripts.make_tasks data/self_improve/tasks.jsonl

Every task is built from our own templates, so there is no outside text and no model output in
them. Each one has a comment, a function header, hidden assert tests, and a reference body. We keep
away from the kinds of task the benchmark (scripts/bench_ts.py) uses, so its score stays honest.
`python -m scripts.self_improve validate` then runs every reference against its tests.
"""

import json
import sys
from pathlib import Path


def task(name, lang, comment, header, reference, tests):
    """header: everything before the opening brace, for example 'function clamp(n, lo, hi)'."""
    return dict(
        name=name, lang=lang,
        prompt=f"// {comment}\n{header} {{\n",
        reference="\n" + reference.strip("\n") + "\n}",
        tests=tests,
    )


# (field, plural noun) pairs for the object-list templates
FIELDS = [("price", "prices"), ("qty", "quantities"), ("score", "scores"), ("age", "ages"),
          ("weight", "weights"), ("views", "view counts"), ("stock", "stock levels")]


def field_tasks():
    out = []
    for field, noun in FIELDS:
        cap = field.capitalize()
        for lang in ("js", "ts"):
            tag = "" if lang == "js" else "Typed"
            item = "items" if lang == "js" else "items: { id: number; %s: number }[]" % field
            number = "" if lang == "js" else ": number"
            nullable = "" if lang == "js" else ": number | null"
            out.append(task(
                f"total{cap}{tag}", lang, f"Return the sum of the {noun} of all items.",
                f"function total{cap}{tag}({item}){number}", f"  return items.reduce((sum, item) => sum + item.{field}, 0);",
                f"assert.equal(total{cap}{tag}([{{ id: 1, {field}: 4 }}, {{ id: 2, {field}: 6 }}]), 10); assert.equal(total{cap}{tag}([]), 0);"))
            out.append(task(
                f"highest{cap}{tag}", lang, f"Return the largest of the {noun}, or null when there are no items.",
                f"function highest{cap}{tag}({item}){nullable}",
                f"  if (items.length === 0) return null;\n  return Math.max(...items.map((item) => item.{field}));",
                f"assert.equal(highest{cap}{tag}([{{ id: 1, {field}: 4 }}, {{ id: 2, {field}: 9 }}, {{ id: 3, {field}: 2 }}]), 9); assert.equal(highest{cap}{tag}([]), null);"))
            limit_item = "items, limit" if lang == "js" else "items: { id: number; %s: number }[], limit: number" % field
            out.append(task(
                f"countAbove{cap}{tag}", lang, f"Count the items whose {field} is strictly greater than limit.",
                f"function countAbove{cap}{tag}({limit_item}){number}",
                f"  return items.filter((item) => item.{field} > limit).length;",
                f"assert.equal(countAbove{cap}{tag}([{{ id: 1, {field}: 4 }}, {{ id: 2, {field}: 9 }}, {{ id: 3, {field}: 9 }}], 4), 2); assert.equal(countAbove{cap}{tag}([], 1), 0);"))
    return out


def number_tasks():
    j = "js"
    return [
        task("isEven", j, "Return true when n is an even whole number.", "function isEven(n)", "  return n % 2 === 0;",
             "assert.equal(isEven(4), true); assert.equal(isEven(7), false); assert.equal(isEven(0), true); assert.equal(isEven(-2), true);"),
        task("isPrime", j, "Return true when n is a prime number.", "function isPrime(n)",
             "  if (n < 2) return false;\n  for (let i = 2; i * i <= n; i++) {\n    if (n % i === 0) return false;\n  }\n  return true;",
             "assert.equal(isPrime(2), true); assert.equal(isPrime(15), false); assert.equal(isPrime(17), true); assert.equal(isPrime(1), false); assert.equal(isPrime(0), false);"),
        task("gcd", j, "Return the greatest common divisor of two positive whole numbers.", "function gcd(a, b)",
             "  while (b !== 0) {\n    [a, b] = [b, a % b];\n  }\n  return a;",
             "assert.equal(gcd(12, 18), 6); assert.equal(gcd(7, 13), 1); assert.equal(gcd(100, 25), 25);"),
        task("lcm", j, "Return the least common multiple of two positive whole numbers.", "function lcm(a, b)",
             "  let x = a, y = b;\n  while (y !== 0) {\n    [x, y] = [y, x % y];\n  }\n  return (a * b) / x;",
             "assert.equal(lcm(4, 6), 12); assert.equal(lcm(3, 5), 15); assert.equal(lcm(7, 7), 7);"),
        task("sumDigits", j, "Return the sum of the decimal digits of a non-negative whole number.", "function sumDigits(n)",
             "  let total = 0;\n  while (n > 0) {\n    total += n % 10;\n    n = Math.floor(n / 10);\n  }\n  return total;",
             "assert.equal(sumDigits(123), 6); assert.equal(sumDigits(0), 0); assert.equal(sumDigits(9999), 36);"),
        task("isPowerOfTwo", j, "Return true when n is a positive power of two (1, 2, 4, 8, ...).", "function isPowerOfTwo(n)",
             "  return n > 0 && (n & (n - 1)) === 0;",
             "assert.equal(isPowerOfTwo(1), true); assert.equal(isPowerOfTwo(64), true); assert.equal(isPowerOfTwo(12), false); assert.equal(isPowerOfTwo(0), false);"),
        task("clamp", j, "Return n limited to the range from lo to hi.", "function clamp(n, lo, hi)",
             "  return Math.min(hi, Math.max(lo, n));",
             "assert.equal(clamp(5, 0, 10), 5); assert.equal(clamp(-3, 0, 10), 0); assert.equal(clamp(99, 0, 10), 10);"),
        task("roundTo", j, "Round n to the given number of decimal places.", "function roundTo(n, places)",
             "  const factor = 10 ** places;\n  return Math.round(n * factor) / factor;",
             "assert.equal(roundTo(3.14159, 2), 3.14); assert.equal(roundTo(2.5, 0), 3); assert.equal(roundTo(10, 3), 10);"),
        task("percentOf", j, "Return part as a percentage of total, rounded to a whole number. Return 0 when total is 0.", "function percentOf(part, total)",
             "  if (total === 0) return 0;\n  return Math.round((part / total) * 100);",
             "assert.equal(percentOf(1, 4), 25); assert.equal(percentOf(2, 3), 67); assert.equal(percentOf(5, 0), 0);"),
        task("celsiusToFahrenheit", j, "Convert degrees Celsius to degrees Fahrenheit.", "function celsiusToFahrenheit(c)",
             "  return (c * 9) / 5 + 32;",
             "assert.equal(celsiusToFahrenheit(0), 32); assert.equal(celsiusToFahrenheit(100), 212); assert.equal(celsiusToFahrenheit(-40), -40);"),
        task("reverseDigits", j, "Return the digits of a non-negative whole number in reverse order, as a number.", "function reverseDigits(n)",
             "  let result = 0;\n  while (n > 0) {\n    result = result * 10 + (n % 10);\n    n = Math.floor(n / 10);\n  }\n  return result;",
             "assert.equal(reverseDigits(123), 321); assert.equal(reverseDigits(1200), 21); assert.equal(reverseDigits(0), 0);"),
        task("collatzSteps", j, "Count the steps to reach 1 when halving even numbers and turning odd n into 3n + 1.", "function collatzSteps(n)",
             "  let steps = 0;\n  while (n !== 1) {\n    n = n % 2 === 0 ? n / 2 : 3 * n + 1;\n    steps++;\n  }\n  return steps;",
             "assert.equal(collatzSteps(1), 0); assert.equal(collatzSteps(6), 8); assert.equal(collatzSteps(27), 111);"),
        task("countDivisors", j, "Count how many whole numbers from 1 to n divide n exactly.", "function countDivisors(n)",
             "  let count = 0;\n  for (let i = 1; i <= n; i++) {\n    if (n % i === 0) count++;\n  }\n  return count;",
             "assert.equal(countDivisors(1), 1); assert.equal(countDivisors(12), 6); assert.equal(countDivisors(13), 2);"),
        task("sumTo", j, "Return 1 + 2 + ... + n, and 0 when n is 0.", "function sumTo(n)",
             "  let total = 0;\n  for (let i = 1; i <= n; i++) total += i;\n  return total;",
             "assert.equal(sumTo(0), 0); assert.equal(sumTo(5), 15); assert.equal(sumTo(100), 5050);"),
        task("isLeapYear", j, "Return true when the year is a leap year in the Gregorian calendar.", "function isLeapYear(year)",
             "  return (year % 4 === 0 && year % 100 !== 0) || year % 400 === 0;",
             "assert.equal(isLeapYear(2024), true); assert.equal(isLeapYear(1900), false); assert.equal(isLeapYear(2000), true); assert.equal(isLeapYear(2023), false);"),
        task("ordinal", j, 'Return n with its English ordinal suffix: 1 becomes "1st", 2 "2nd", 3 "3rd", 4 "4th", 11 "11th".', "function ordinal(n)",
             '  const lastTwo = n % 100;\n  if (lastTwo >= 11 && lastTwo <= 13) return n + "th";\n  const suffix = { 1: "st", 2: "nd", 3: "rd" }[n % 10] || "th";\n  return n + suffix;',
             'assert.equal(ordinal(1), "1st"); assert.equal(ordinal(2), "2nd"); assert.equal(ordinal(3), "3rd"); assert.equal(ordinal(4), "4th"); assert.equal(ordinal(11), "11th"); assert.equal(ordinal(22), "22nd");'),
        task("daysInMonth", j, "Return the number of days in the month (1 to 12) of the given year, counting leap years.", "function daysInMonth(month, year)",
             "  if (month === 2) {\n    return (year % 4 === 0 && year % 100 !== 0) || year % 400 === 0 ? 29 : 28;\n  }\n  return [4, 6, 9, 11].includes(month) ? 30 : 31;",
             "assert.equal(daysInMonth(1, 2023), 31); assert.equal(daysInMonth(4, 2023), 30); assert.equal(daysInMonth(2, 2024), 29); assert.equal(daysInMonth(2, 2023), 28);"),
    ]


def string_tasks():
    j = "js"
    return [
        task("truncate", j, 'Cut s to at most max characters. If it was cut, the result ends with "..." and is still max characters long in total.', "function truncate(s, max)",
             '  if (s.length <= max) return s;\n  return s.slice(0, max - 3) + "...";',
             'assert.equal(truncate("hello", 10), "hello"); assert.equal(truncate("hello world", 8), "hello..."); assert.equal(truncate("abcdef", 6), "abcdef");'),
        task("padLeft", j, "Add ch to the left of s until it is width characters long. Return s unchanged when it is already long enough.", "function padLeft(s, width, ch)",
             "  let result = s;\n  while (result.length < width) result = ch + result;\n  return result;",
             'assert.equal(padLeft("7", 3, "0"), "007"); assert.equal(padLeft("abc", 2, "x"), "abc"); assert.equal(padLeft("", 2, "-"), "--");'),
        task("countChar", j, "Count how many times the single character ch appears in s.", "function countChar(s, ch)",
             "  let count = 0;\n  for (const c of s) {\n    if (c === ch) count++;\n  }\n  return count;",
             'assert.equal(countChar("banana", "a"), 3); assert.equal(countChar("banana", "z"), 0); assert.equal(countChar("", "a"), 0);'),
        task("removeVowels", j, "Return s without the letters a, e, i, o, u in either case.", "function removeVowels(s)",
             '  return s.replace(/[aeiou]/gi, "");',
             'assert.equal(removeVowels("Hello World"), "Hll Wrld"); assert.equal(removeVowels("aeiou"), ""); assert.equal(removeVowels("xyz"), "xyz");'),
        task("capitalizeWords", j, "Make the first letter of every space-separated word uppercase and leave the other letters as they are.", "function capitalizeWords(s)",
             '  return s.split(" ").map((word) => word.charAt(0).toUpperCase() + word.slice(1)).join(" ");',
             'assert.equal(capitalizeWords("hello big world"), "Hello Big World"); assert.equal(capitalizeWords("a"), "A"); assert.equal(capitalizeWords(""), "");'),
        task("isBlank", j, "Return true when s is empty or has only whitespace.", "function isBlank(s)",
             "  return s.trim().length === 0;",
             'assert.equal(isBlank(""), true); assert.equal(isBlank("   \\t"), true); assert.equal(isBlank(" a "), false);'),
        task("slugify", j, 'Turn a title into a url slug: lowercase, words joined by single "-", and no characters except letters, digits and "-".', "function slugify(title)",
             '  return title\n    .toLowerCase()\n    .replace(/[^a-z0-9\\s-]/g, "")\n    .trim()\n    .split(/\\s+/)\n    .join("-");',
             'assert.equal(slugify("Hello World"), "hello-world"); assert.equal(slugify("  Rust & Tokio: 101! "), "rust-tokio-101"); assert.equal(slugify("one"), "one");'),
        task("initials", j, "Return the first letter of each space-separated word, in uppercase, joined together.", "function initials(name)",
             '  return name.split(" ").filter(Boolean).map((word) => word[0].toUpperCase()).join("");',
             'assert.equal(initials("ada lovelace"), "AL"); assert.equal(initials("Grace Brewster Hopper"), "GBH"); assert.equal(initials("x"), "X");'),
        task("countVowels", j, "Count the letters a, e, i, o, u in s, in either case.", "function countVowels(s)",
             "  let count = 0;\n  for (const c of s.toLowerCase()) {\n    if (\"aeiou\".includes(c)) count++;\n  }\n  return count;",
             'assert.equal(countVowels("Hello World"), 3); assert.equal(countVowels("rhythm"), 0); assert.equal(countVowels("AEIOU"), 5);'),
        task("swapCase", j, "Make every uppercase letter lowercase and every lowercase letter uppercase.", "function swapCase(s)",
             "  return [...s].map((c) => (c === c.toUpperCase() ? c.toLowerCase() : c.toUpperCase())).join(\"\");",
             'assert.equal(swapCase("Hello"), "hELLO"); assert.equal(swapCase("ABC def"), "abc DEF"); assert.equal(swapCase("123"), "123");'),
        task("lastWord", j, "Return the last space-separated word of s, or an empty string when there are no words.", "function lastWord(s)",
             '  const words = s.trim().split(/\\s+/).filter(Boolean);\n  return words.length === 0 ? "" : words[words.length - 1];',
             'assert.equal(lastWord("one two three"), "three"); assert.equal(lastWord("solo"), "solo"); assert.equal(lastWord("  "), ""); assert.equal(lastWord("a b  "), "b");'),
        task("repeatWithSeparator", j, "Return s repeated count times with sep between the copies. Return an empty string when count is 0.", "function repeatWithSeparator(s, count, sep)",
             "  return Array(count).fill(s).join(sep);",
             'assert.equal(repeatWithSeparator("ab", 3, "-"), "ab-ab-ab"); assert.equal(repeatWithSeparator("x", 1, ","), "x"); assert.equal(repeatWithSeparator("x", 0, ","), "");'),
        task("longestWord", j, "Return the longest space-separated word of s. When several are equally long, return the first. Return an empty string for no words.", "function longestWord(s)",
             '  let best = "";\n  for (const word of s.split(" ")) {\n    if (word.length > best.length) best = word;\n  }\n  return best;',
             'assert.equal(longestWord("a quick brown fox"), "quick"); assert.equal(longestWord("aa bb cc"), "aa"); assert.equal(longestWord(""), "");'),
        task("startsWithAny", j, "Return true when s starts with at least one of the given prefixes.", "function startsWithAny(s, prefixes)",
             "  return prefixes.some((prefix) => s.startsWith(prefix));",
             'assert.equal(startsWithAny("hello", ["he", "x"]), true); assert.equal(startsWithAny("hello", ["x", "y"]), false); assert.equal(startsWithAny("hello", []), false);'),
        task("maskEmail", j, 'Hide the part before the @ except its first letter: "alice@example.com" becomes "a****@example.com". Use one * per hidden letter.', "function maskEmail(email)",
             '  const [name, domain] = email.split("@");\n  return name[0] + "*".repeat(name.length - 1) + "@" + domain;',
             'assert.equal(maskEmail("alice@example.com"), "a****@example.com"); assert.equal(maskEmail("bo@x.io"), "b*@x.io"); assert.equal(maskEmail("z@y.com"), "z@y.com");'),
    ]


def array_tasks():
    j = "js"
    return [
        task("zip", j, "Pair up the items of two arrays by position. The result is as long as the shorter array.", "function zip(a, b)",
             "  const length = Math.min(a.length, b.length);\n  const out = [];\n  for (let i = 0; i < length; i++) out.push([a[i], b[i]]);\n  return out;",
             'assert.deepEqual(zip([1, 2, 3], ["a", "b", "c"]), [[1, "a"], [2, "b"], [3, "c"]]); assert.deepEqual(zip([1, 2], ["a"]), [[1, "a"]]); assert.deepEqual(zip([], [1]), []);'),
        task("partition", j, "Split arr into two arrays: the items for which pred returns true, and the others. Keep the original order.", "function partition(arr, pred)",
             "  const yes = [];\n  const no = [];\n  for (const item of arr) (pred(item) ? yes : no).push(item);\n  return [yes, no];",
             "assert.deepEqual(partition([1, 2, 3, 4, 5], (n) => n % 2 === 0), [[2, 4], [1, 3, 5]]); assert.deepEqual(partition([], () => true), [[], []]);"),
        task("sortByKey", j, "Return a new array of objects sorted by the numeric value of the given key, smallest first. Do not change the input.", "function sortByKey(items, key)",
             "  return [...items].sort((a, b) => a[key] - b[key]);",
             'const input = [{ n: 3 }, { n: 1 }, { n: 2 }]; assert.deepEqual(sortByKey(input, "n"), [{ n: 1 }, { n: 2 }, { n: 3 }]); assert.deepEqual(input, [{ n: 3 }, { n: 1 }, { n: 2 }]);'),
        task("last", j, "Return the last item of arr, or undefined when it is empty.", "function last(arr)",
             "  return arr[arr.length - 1];",
             "assert.equal(last([1, 2, 3]), 3); assert.equal(last([]), undefined);"),
        task("without", j, "Return a new array without any item that equals value.", "function without(arr, value)",
             "  return arr.filter((item) => item !== value);",
             "assert.deepEqual(without([1, 2, 1, 3], 1), [2, 3]); assert.deepEqual(without([], 1), []); assert.deepEqual(without([4], 5), [4]);"),
        task("indexOfMax", j, "Return the index of the largest number. When several are equal, return the first. Return -1 for an empty array.", "function indexOfMax(nums)",
             "  let best = -1;\n  for (let i = 0; i < nums.length; i++) {\n    if (best === -1 || nums[i] > nums[best]) best = i;\n  }\n  return best;",
             "assert.equal(indexOfMax([3, 9, 2, 9]), 1); assert.equal(indexOfMax([5]), 0); assert.equal(indexOfMax([]), -1);"),
        task("rotateLeft", j, "Return a new array with the items moved left by k places; the items that fall off the front go to the back.", "function rotateLeft(arr, k)",
             "  if (arr.length === 0) return [];\n  const shift = k % arr.length;\n  return [...arr.slice(shift), ...arr.slice(0, shift)];",
             "assert.deepEqual(rotateLeft([1, 2, 3, 4, 5], 2), [3, 4, 5, 1, 2]); assert.deepEqual(rotateLeft([1, 2, 3], 3), [1, 2, 3]); assert.deepEqual(rotateLeft([], 4), []);"),
        task("intersection", j, "Return the values that appear in both arrays, each once, in the order of the first array.", "function intersection(a, b)",
             "  const inB = new Set(b);\n  return [...new Set(a)].filter((item) => inB.has(item));",
             "assert.deepEqual(intersection([1, 2, 2, 3], [2, 3, 4]), [2, 3]); assert.deepEqual(intersection([1], [2]), []);"),
        task("difference", j, "Return the values of the first array that are not in the second array, keeping order and repeats.", "function difference(a, b)",
             "  const inB = new Set(b);\n  return a.filter((item) => !inB.has(item));",
             "assert.deepEqual(difference([1, 2, 3, 2], [2]), [1, 3]); assert.deepEqual(difference([1], [1]), []); assert.deepEqual(difference([], [1]), []);"),
        task("takeWhile", j, "Return the items from the start of arr for as long as pred returns true.", "function takeWhile(arr, pred)",
             "  const out = [];\n  for (const item of arr) {\n    if (!pred(item)) break;\n    out.push(item);\n  }\n  return out;",
             "assert.deepEqual(takeWhile([1, 2, 5, 1], (n) => n < 3), [1, 2]); assert.deepEqual(takeWhile([5], (n) => n < 3), []); assert.deepEqual(takeWhile([], () => true), []);"),
        task("countIf", j, "Count the items for which pred returns true.", "function countIf(arr, pred)",
             "  let count = 0;\n  for (const item of arr) {\n    if (pred(item)) count++;\n  }\n  return count;",
             "assert.equal(countIf([1, 2, 3, 4], (n) => n > 2), 2); assert.equal(countIf([], () => true), 0);"),
        task("sumOfSquares", j, "Return the sum of the squares of all numbers.", "function sumOfSquares(nums)",
             "  return nums.reduce((sum, n) => sum + n * n, 0);",
             "assert.equal(sumOfSquares([1, 2, 3]), 14); assert.equal(sumOfSquares([]), 0); assert.equal(sumOfSquares([-2]), 4);"),
        task("product", j, "Return the product of all numbers. The product of an empty array is 1.", "function product(nums)",
             "  return nums.reduce((total, n) => total * n, 1);",
             "assert.equal(product([2, 3, 4]), 24); assert.equal(product([]), 1); assert.equal(product([5, 0]), 0);"),
        task("median", j, "Return the median of a non-empty array of numbers. For an even count it is the mean of the two middle values. Do not change the input.", "function median(nums)",
             "  const sorted = [...nums].sort((a, b) => a - b);\n  const mid = Math.floor(sorted.length / 2);\n  return sorted.length % 2 === 1 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;",
             "assert.equal(median([3, 1, 2]), 2); assert.equal(median([4, 1, 3, 2]), 2.5); assert.equal(median([7]), 7);"),
        task("runningTotal", j, "Return an array where each item is the sum of the numbers up to and including that position.", "function runningTotal(nums)",
             "  let total = 0;\n  return nums.map((n) => (total += n));",
             "assert.deepEqual(runningTotal([1, 2, 3, 4]), [1, 3, 6, 10]); assert.deepEqual(runningTotal([]), []); assert.deepEqual(runningTotal([5, -5]), [5, 0]);"),
        task("compact", j, "Return a new array without the falsy values (false, 0, empty string, null, undefined, NaN).", "function compact(arr)",
             "  return arr.filter(Boolean);",
             'assert.deepEqual(compact([0, 1, false, 2, "", 3, null, undefined]), [1, 2, 3]); assert.deepEqual(compact([]), []);'),
        task("minMax", j, "Return an object with the smallest and largest number as min and max. Return null for an empty array.", "function minMax(nums)",
             "  if (nums.length === 0) return null;\n  return { min: Math.min(...nums), max: Math.max(...nums) };",
             "assert.deepEqual(minMax([3, 1, 4, 1, 5]), { min: 1, max: 5 }); assert.deepEqual(minMax([2]), { min: 2, max: 2 }); assert.equal(minMax([]), null);"),
        task("interleave", j, "Alternate the items of two arrays, starting with the first. When one is longer, its extra items go at the end.", "function interleave(a, b)",
             "  const out = [];\n  const length = Math.max(a.length, b.length);\n  for (let i = 0; i < length; i++) {\n    if (i < a.length) out.push(a[i]);\n    if (i < b.length) out.push(b[i]);\n  }\n  return out;",
             "assert.deepEqual(interleave([1, 2, 3], [\"a\", \"b\"]), [1, \"a\", 2, \"b\", 3]); assert.deepEqual(interleave([], [1]), [1]); assert.deepEqual(interleave([], []), []);"),
        task("mostCommon", j, "Return the value that appears most often. When several tie, return the one that appears first. Return undefined for an empty array.", "function mostCommon(arr)",
             "  const counts = new Map();\n  let best;\n  let bestCount = 0;\n  for (const item of arr) {\n    const count = (counts.get(item) || 0) + 1;\n    counts.set(item, count);\n  }\n  for (const item of arr) {\n    if (counts.get(item) > bestCount) {\n      best = item;\n      bestCount = counts.get(item);\n    }\n  }\n  return best;",
             "assert.equal(mostCommon([1, 2, 2, 3, 3]), 2); assert.equal(mostCommon([5]), 5); assert.equal(mostCommon([]), undefined);"),
        task("isSorted", j, "Return true when the numbers are in non-decreasing order. Empty and one-item arrays count as sorted.", "function isSorted(nums)",
             "  for (let i = 1; i < nums.length; i++) {\n    if (nums[i] < nums[i - 1]) return false;\n  }\n  return true;",
             "assert.equal(isSorted([1, 2, 2, 5]), true); assert.equal(isSorted([3, 1]), false); assert.equal(isSorted([]), true); assert.equal(isSorted([9]), true);"),
    ]


def object_tasks():
    j = "js"
    return [
        task("mapValues", j, "Return a new object with the same keys where each value is fn(value).", "function mapValues(obj, fn)",
             "  const out = {};\n  for (const key of Object.keys(obj)) out[key] = fn(obj[key]);\n  return out;",
             "assert.deepEqual(mapValues({ a: 1, b: 2 }, (n) => n * 10), { a: 10, b: 20 }); assert.deepEqual(mapValues({}, (n) => n), {});"),
        task("invert", j, "Return a new object that swaps keys and values. Values are strings or numbers.", "function invert(obj)",
             "  const out = {};\n  for (const key of Object.keys(obj)) out[obj[key]] = key;\n  return out;",
             'assert.deepEqual(invert({ a: "x", b: "y" }), { x: "a", y: "b" }); assert.deepEqual(invert({}), {});'),
        task("hasAllKeys", j, "Return true when obj has every key in the list as its own property.", "function hasAllKeys(obj, keys)",
             "  return keys.every((key) => Object.prototype.hasOwnProperty.call(obj, key));",
             'assert.equal(hasAllKeys({ a: 1, b: 2 }, ["a", "b"]), true); assert.equal(hasAllKeys({ a: 1 }, ["a", "c"]), false); assert.equal(hasAllKeys({}, []), true);'),
        task("withDefaults", j, "Return a new object with all keys of defaults, replaced by the values in obj when obj has them. Do not change the inputs.", "function withDefaults(obj, defaults)",
             "  return { ...defaults, ...obj };",
             "assert.deepEqual(withDefaults({ a: 1 }, { a: 0, b: 2 }), { a: 1, b: 2 }); assert.deepEqual(withDefaults({}, { x: 1 }), { x: 1 });"),
        task("countBy", j, "Count the items per key, where the key of an item is fn(item). Return an object from key to count.", "function countBy(arr, fn)",
             "  const counts = {};\n  for (const item of arr) {\n    const key = fn(item);\n    counts[key] = (counts[key] || 0) + 1;\n  }\n  return counts;",
             "assert.deepEqual(countBy([1, 2, 3, 4, 5], (n) => (n % 2 === 0 ? \"even\" : \"odd\")), { odd: 3, even: 2 }); assert.deepEqual(countBy([], (n) => n), {});"),
        task("omit", j, "Return a new object without the listed keys.", "function omit(obj, keys)",
             "  const out = {};\n  for (const key of Object.keys(obj)) {\n    if (!keys.includes(key)) out[key] = obj[key];\n  }\n  return out;",
             'assert.deepEqual(omit({ a: 1, b: 2, c: 3 }, ["a", "c"]), { b: 2 }); assert.deepEqual(omit({ a: 1 }, []), { a: 1 });'),
        task("keysByValueDesc", j, "Return the keys of an object of numbers, ordered from the largest value to the smallest.", "function keysByValueDesc(obj)",
             "  return Object.keys(obj).sort((a, b) => obj[b] - obj[a]);",
             'assert.deepEqual(keysByValueDesc({ a: 1, b: 3, c: 2 }), ["b", "c", "a"]); assert.deepEqual(keysByValueDesc({}), []);'),
        task("sumValues", j, "Return the sum of all the numeric values of an object.", "function sumValues(obj)",
             "  return Object.values(obj).reduce((sum, n) => sum + n, 0);",
             "assert.equal(sumValues({ a: 1, b: 2, c: 3 }), 6); assert.equal(sumValues({}), 0);"),
    ]


def typed_tasks():
    t = "ts"
    return [
        task("isAdultUser", t, "Return true when the user is 18 or older.", "function isAdultUser(user: { name: string; age: number }): boolean",
             "  return user.age >= 18;",
             'assert.equal(isAdultUser({ name: "a", age: 18 }), true); assert.equal(isAdultUser({ name: "b", age: 17 }), false);'),
        task("namesOlderThan", t, "Return the names of the users older than minAge, in their original order.", "function namesOlderThan(users: { name: string; age: number }[], minAge: number): string[]",
             "  return users.filter((u) => u.age > minAge).map((u) => u.name);",
             'assert.deepEqual(namesOlderThan([{ name: "a", age: 30 }, { name: "b", age: 10 }, { name: "c", age: 40 }], 20), ["a", "c"]); assert.deepEqual(namesOlderThan([], 1), []);'),
        task("firstOrDefault", t, "Return the first item of arr, or fallback when arr is empty.", "function firstOrDefault<T>(arr: T[], fallback: T): T",
             "  return arr.length > 0 ? arr[0] : fallback;",
             'assert.equal(firstOrDefault([4, 5], 0), 4); assert.equal(firstOrDefault([], 7), 7); assert.equal(firstOrDefault(["x"], "y"), "x");'),
        task("toPair", t, "Return a two-item array holding key and value.", "function toPair<K, V>(key: K, value: V): [K, V]",
             "  return [key, value];",
             'assert.deepEqual(toPair("a", 1), ["a", 1]); assert.deepEqual(toPair(2, true), [2, true]);'),
        task("parseBool", t, 'Return true for the strings "true" and "1" and false for everything else, ignoring case.', "function parseBool(s: string): boolean",
             '  const v = s.toLowerCase();\n  return v === "true" || v === "1";',
             'assert.equal(parseBool("TRUE"), true); assert.equal(parseBool("1"), true); assert.equal(parseBool("no"), false); assert.equal(parseBool(""), false);'),
        task("findById", t, "Return the item whose id equals the given id, or undefined when there is none.", "function findById<T extends { id: number }>(items: T[], id: number): T | undefined",
             "  return items.find((item) => item.id === id);",
             'assert.deepEqual(findById([{ id: 1, n: "a" }, { id: 2, n: "b" }], 2), { id: 2, n: "b" }); assert.equal(findById([], 1), undefined);'),
        task("getOrZero", t, "Return the number stored under key in the object, or 0 when the key is missing.", "function getOrZero(obj: Record<string, number>, key: string): number",
             "  return obj[key] ?? 0;",
             'assert.equal(getOrZero({ a: 5 }, "a"), 5); assert.equal(getOrZero({ a: 5 }, "b"), 0); assert.equal(getOrZero({ a: 0 }, "a"), 0);'),
        task("toggle", t, "Return a new array with item added when it is not in arr, and removed when it is.", "function toggle<T>(arr: T[], item: T): T[]",
             "  return arr.includes(item) ? arr.filter((x) => x !== item) : [...arr, item];",
             "assert.deepEqual(toggle([1, 2], 3), [1, 2, 3]); assert.deepEqual(toggle([1, 2, 3], 2), [1, 3]); assert.deepEqual(toggle([], 1), [1]);"),
        task("safeDivide", t, "Return a divided by b, or null when b is 0.", "function safeDivide(a: number, b: number): number | null",
             "  return b === 0 ? null : a / b;",
             "assert.equal(safeDivide(6, 3), 2); assert.equal(safeDivide(1, 0), null); assert.equal(safeDivide(0, 5), 0);"),
        task("formatName", t, 'Return "Last, First" for the person.', "function formatName(person: { first: string; last: string }): string",
             "  return `${person.last}, ${person.first}`;",
             'assert.equal(formatName({ first: "Ada", last: "Lovelace" }), "Lovelace, Ada");'),
    ]


def all_tasks():
    return field_tasks() + number_tasks() + string_tasks() + array_tasks() + object_tasks() + typed_tasks()


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: python -m scripts.make_tasks OUTPUT.jsonl")
    tasks = all_tasks()
    Path(sys.argv[1]).parent.mkdir(parents=True, exist_ok=True)
    with open(sys.argv[1], "w") as out:
        for item in tasks:
            out.write(json.dumps(item) + "\n")
    print(f"wrote {len(tasks)} tasks to {sys.argv[1]}")


if __name__ == "__main__":
    main()
