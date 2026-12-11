"""Writes the Rust training tasks for the self-improvement loop (see scripts/self_improve.py).

  python -m scripts.make_rust_tasks data/self_improve/rust_tasks.jsonl
  python -m scripts.self_improve validate data/self_improve/rust_tasks.jsonl     # compiles every reference

Every task is built from our own templates: no outside text and no model output. A task is a comment
and an item header, tests that run with `cargo test`-style asserts, and a known-good body. Tasks about
ownership, borrowing, lifetimes, traits, generics, Option, Result and iterators are the point: they are
what the model gets wrong most, and the compiler is a strict judge of them.
"""

import json
import sys
from pathlib import Path


def task(name, comment, header, body, tests, close="}", after=""):
    """header: everything before the opening brace. body: the lines of the function (with their
    indentation). close: the line that ends the function, '    }' for a method."""
    return dict(
        name=name, lang="rs",
        prompt=f"// {comment}\n{header} {{\n",
        reference="\n" + body.strip("\n") + "\n" + close,
        tests=tests, after=after,
    )


def method(name, comment, definition, signature, body, tests):
    """a method in an impl block: `definition` is the struct/enum/trait and the `impl X {` line."""
    indented = "\n".join("        " + line if line.strip() else line for line in body.strip("\n").splitlines())
    return task(name, comment, f"{definition}\n    {signature}", indented, tests, close="    }", after="\n}")


def numbers():
    return [
        task("is_even", "Return true when n is an even number.", "pub fn is_even(n: i32) -> bool", "    n % 2 == 0",
             "assert!(is_even(4)); assert!(!is_even(7)); assert!(is_even(0)); assert!(is_even(-2));"),
        task("is_prime", "Return true when n is a prime number.", "pub fn is_prime(n: u32) -> bool",
             "    if n < 2 {\n        return false;\n    }\n    let mut i = 2;\n    while i * i <= n {\n        if n % i == 0 {\n            return false;\n        }\n        i += 1;\n    }\n    true",
             "assert!(is_prime(2)); assert!(!is_prime(15)); assert!(is_prime(17)); assert!(!is_prime(1)); assert!(!is_prime(0));"),
        task("gcd", "Return the greatest common divisor of two positive numbers.", "pub fn gcd(a: u64, b: u64) -> u64",
             "    let (mut a, mut b) = (a, b);\n    while b != 0 {\n        let t = b;\n        b = a % b;\n        a = t;\n    }\n    a",
             "assert_eq!(gcd(12, 18), 6); assert_eq!(gcd(7, 13), 1); assert_eq!(gcd(100, 25), 25);"),
        task("sum_digits", "Return the sum of the decimal digits of n.", "pub fn sum_digits(n: u32) -> u32",
             "    let mut n = n;\n    let mut total = 0;\n    while n > 0 {\n        total += n % 10;\n        n /= 10;\n    }\n    total",
             "assert_eq!(sum_digits(123), 6); assert_eq!(sum_digits(0), 0); assert_eq!(sum_digits(9999), 36);"),
        task("clamp_to", "Return n limited to the range from lo to hi.", "pub fn clamp_to(n: i32, lo: i32, hi: i32) -> i32",
             "    n.max(lo).min(hi)",
             "assert_eq!(clamp_to(5, 0, 10), 5); assert_eq!(clamp_to(-3, 0, 10), 0); assert_eq!(clamp_to(99, 0, 10), 10);"),
        task("collatz_steps", "Count the steps to reach 1 when halving even numbers and turning odd n into 3n + 1.", "pub fn collatz_steps(n: u64) -> u32",
             "    let mut n = n;\n    let mut steps = 0;\n    while n != 1 {\n        n = if n % 2 == 0 { n / 2 } else { 3 * n + 1 };\n        steps += 1;\n    }\n    steps",
             "assert_eq!(collatz_steps(1), 0); assert_eq!(collatz_steps(6), 8); assert_eq!(collatz_steps(27), 111);"),
        task("count_divisors", "Count how many numbers from 1 to n divide n exactly.", "pub fn count_divisors(n: u32) -> u32",
             "    (1..=n).filter(|d| n % d == 0).count() as u32",
             "assert_eq!(count_divisors(1), 1); assert_eq!(count_divisors(12), 6); assert_eq!(count_divisors(13), 2);"),
        task("is_leap_year", "Return true when the year is a leap year in the Gregorian calendar.", "pub fn is_leap_year(year: u32) -> bool",
             "    (year % 4 == 0 && year % 100 != 0) || year % 400 == 0",
             "assert!(is_leap_year(2024)); assert!(!is_leap_year(1900)); assert!(is_leap_year(2000)); assert!(!is_leap_year(2023));"),
        task("is_power_of_two", "Return true when n is a positive power of two (1, 2, 4, 8, ...).", "pub fn is_power_of_two(n: u64) -> bool",
             "    n > 0 && (n & (n - 1)) == 0",
             "assert!(is_power_of_two(1)); assert!(is_power_of_two(64)); assert!(!is_power_of_two(12)); assert!(!is_power_of_two(0));"),
        task("percent_of", "Return part as a percentage of total, rounded to a whole number. Return 0 when total is 0.", "pub fn percent_of(part: u32, total: u32) -> u32",
             "    if total == 0 {\n        return 0;\n    }\n    ((part as f64 / total as f64) * 100.0).round() as u32",
             "assert_eq!(percent_of(1, 4), 25); assert_eq!(percent_of(2, 3), 67); assert_eq!(percent_of(5, 0), 0);"),
        task("celsius_to_fahrenheit", "Convert degrees Celsius to degrees Fahrenheit.", "pub fn celsius_to_fahrenheit(c: f64) -> f64",
             "    c * 9.0 / 5.0 + 32.0",
             "assert_eq!(celsius_to_fahrenheit(0.0), 32.0); assert_eq!(celsius_to_fahrenheit(100.0), 212.0); assert_eq!(celsius_to_fahrenheit(-40.0), -40.0);"),
        task("sum_to", "Return 1 + 2 + ... + n, and 0 when n is 0.", "pub fn sum_to(n: u64) -> u64",
             "    (1..=n).sum()",
             "assert_eq!(sum_to(0), 0); assert_eq!(sum_to(5), 15); assert_eq!(sum_to(100), 5050);"),
        task("digit_count", "Return how many decimal digits n has. Zero has one digit.", "pub fn digit_count(n: u64) -> usize",
             "    n.to_string().len()",
             "assert_eq!(digit_count(0), 1); assert_eq!(digit_count(9), 1); assert_eq!(digit_count(10), 2); assert_eq!(digit_count(12345), 5);"),
        task("is_perfect_square", "Return true when n is the square of a whole number.", "pub fn is_perfect_square(n: u64) -> bool",
             "    let r = (n as f64).sqrt() as u64;\n    (r.saturating_sub(1)..=r + 1).any(|x| x * x == n)",
             "assert!(is_perfect_square(16)); assert!(!is_perfect_square(15)); assert!(is_perfect_square(0)); assert!(is_perfect_square(1)); assert!(is_perfect_square(1_000_000));"),
        task("to_binary", "Return n written in binary, without a prefix.", "pub fn to_binary(n: u32) -> String",
             '    format!("{:b}", n)',
             'assert_eq!(to_binary(5), "101"); assert_eq!(to_binary(0), "0"); assert_eq!(to_binary(8), "1000");'),
    ]


def strings():
    return [
        task("count_char", "Count how many times the character ch appears in s.", "pub fn count_char(s: &str, ch: char) -> usize",
             "    s.chars().filter(|&c| c == ch).count()",
             "assert_eq!(count_char(\"banana\", 'a'), 3); assert_eq!(count_char(\"banana\", 'z'), 0); assert_eq!(count_char(\"\", 'a'), 0);"),
        task("remove_vowels", "Return s without the letters a, e, i, o, u in either case.", "pub fn remove_vowels(s: &str) -> String",
             '    s.chars().filter(|c| !"aeiouAEIOU".contains(*c)).collect()',
             'assert_eq!(remove_vowels("Hello World"), "Hll Wrld"); assert_eq!(remove_vowels("aeiou"), ""); assert_eq!(remove_vowels("xyz"), "xyz");'),
        task("capitalize_words", "Make the first letter of every space-separated word uppercase and leave the rest as it is.", "pub fn capitalize_words(s: &str) -> String",
             "    s.split(' ')\n        .map(|w| {\n            let mut chars = w.chars();\n            match chars.next() {\n                Some(first) => first.to_uppercase().collect::<String>() + chars.as_str(),\n                None => String::new(),\n            }\n        })\n        .collect::<Vec<_>>()\n        .join(\" \")",
             'assert_eq!(capitalize_words("hello big world"), "Hello Big World"); assert_eq!(capitalize_words("a"), "A"); assert_eq!(capitalize_words(""), "");'),
        task("is_blank", "Return true when s is empty or only whitespace.", "pub fn is_blank(s: &str) -> bool",
             "    s.trim().is_empty()",
             'assert!(is_blank("")); assert!(is_blank("  \\t")); assert!(!is_blank(" a "));'),
        task("count_vowels", "Count the letters a, e, i, o, u in s, in either case.", "pub fn count_vowels(s: &str) -> usize",
             '    s.chars().filter(|c| "aeiouAEIOU".contains(*c)).count()',
             'assert_eq!(count_vowels("Hello World"), 3); assert_eq!(count_vowels("rhythm"), 0); assert_eq!(count_vowels("AEIOU"), 5);'),
        task("initials", "Return the first letter of each word in uppercase, joined together.", "pub fn initials(name: &str) -> String",
             "    name.split_whitespace()\n        .filter_map(|w| w.chars().next())\n        .map(|c| c.to_ascii_uppercase())\n        .collect()",
             'assert_eq!(initials("ada lovelace"), "AL"); assert_eq!(initials("Grace Brewster Hopper"), "GBH"); assert_eq!(initials("x"), "X");'),
        task("longest_word", "Return the longest space-separated word. When several are equally long, return the first. Return an empty string for no words.", "pub fn longest_word(s: &str) -> &str",
             '    let mut best = "";\n    for word in s.split(\' \') {\n        if word.len() > best.len() {\n            best = word;\n        }\n    }\n    best',
             'assert_eq!(longest_word("a quick brown fox"), "quick"); assert_eq!(longest_word("aa bb cc"), "aa"); assert_eq!(longest_word(""), "");'),
        task("repeat_with_separator", "Return s repeated count times with sep between the copies. Return an empty string when count is 0.", "pub fn repeat_with_separator(s: &str, count: usize, sep: &str) -> String",
             "    vec![s; count].join(sep)",
             'assert_eq!(repeat_with_separator("ab", 3, "-"), "ab-ab-ab"); assert_eq!(repeat_with_separator("x", 1, ","), "x"); assert_eq!(repeat_with_separator("x", 0, ","), "");'),
        task("pad_left", "Add ch to the left of s until it is width characters long. Return s unchanged when it is already long enough.", "pub fn pad_left(s: &str, width: usize, ch: char) -> String",
             "    let len = s.chars().count();\n    if len >= width {\n        return s.to_string();\n    }\n    let mut out: String = std::iter::repeat(ch).take(width - len).collect();\n    out.push_str(s);\n    out",
             "assert_eq!(pad_left(\"7\", 3, '0'), \"007\"); assert_eq!(pad_left(\"abc\", 2, 'x'), \"abc\"); assert_eq!(pad_left(\"\", 2, '-'), \"--\");"),
        task("truncate", 'Cut s to at most max characters. If it was cut, the result ends with "..." and is max characters long in total.', "pub fn truncate(s: &str, max: usize) -> String",
             '    if s.chars().count() <= max {\n        return s.to_string();\n    }\n    let cut: String = s.chars().take(max - 3).collect();\n    format!("{}...", cut)',
             'assert_eq!(truncate("hello", 10), "hello"); assert_eq!(truncate("hello world", 8), "hello..."); assert_eq!(truncate("abcdef", 6), "abcdef");'),
        task("swap_case", "Make every uppercase letter lowercase and every lowercase letter uppercase.", "pub fn swap_case(s: &str) -> String",
             "    s.chars()\n        .map(|c| {\n            if c.is_uppercase() {\n                c.to_lowercase().next().unwrap()\n            } else {\n                c.to_uppercase().next().unwrap()\n            }\n        })\n        .collect()",
             'assert_eq!(swap_case("Hello"), "hELLO"); assert_eq!(swap_case("ABC def"), "abc DEF"); assert_eq!(swap_case("123"), "123");'),
        task("last_word", "Return the last word of s, or an empty string when there are no words.", "pub fn last_word(s: &str) -> &str",
             '    s.split_whitespace().last().unwrap_or("")',
             'assert_eq!(last_word("one two three"), "three"); assert_eq!(last_word("solo"), "solo"); assert_eq!(last_word("  "), ""); assert_eq!(last_word("a b  "), "b");'),
        task("starts_with_any", "Return true when s starts with at least one of the prefixes.", "pub fn starts_with_any(s: &str, prefixes: &[&str]) -> bool",
             "    prefixes.iter().any(|p| s.starts_with(p))",
             'assert!(starts_with_any("hello", &["he", "x"])); assert!(!starts_with_any("hello", &["x", "y"])); assert!(!starts_with_any("hello", &[]));'),
        task("mask_email", 'Hide the part before the @ except its first letter: "alice@example.com" becomes "a****@example.com". Use one * per hidden letter.', "pub fn mask_email(email: &str) -> String",
             '    let (name, domain) = email.split_once(\'@\').unwrap();\n    let first: String = name.chars().take(1).collect();\n    format!("{}{}@{}", first, "*".repeat(name.chars().count() - 1), domain)',
             'assert_eq!(mask_email("alice@example.com"), "a****@example.com"); assert_eq!(mask_email("bo@x.io"), "b*@x.io"); assert_eq!(mask_email("z@y.com"), "z@y.com");'),
        task("slugify", 'Turn a title into a url slug: lowercase, words joined by single "-", and no characters except letters, digits and "-".', "pub fn slugify(title: &str) -> String",
             "    title\n        .to_lowercase()\n        .chars()\n        .filter(|c| c.is_alphanumeric() || c.is_whitespace() || *c == '-')\n        .collect::<String>()\n        .split_whitespace()\n        .collect::<Vec<_>>()\n        .join(\"-\")",
             'assert_eq!(slugify("Hello World"), "hello-world"); assert_eq!(slugify("  Rust & Tokio: 101! "), "rust-tokio-101"); assert_eq!(slugify("one"), "one");'),
        task("word_lengths", "Return the length of each whitespace-separated word, in order.", "pub fn word_lengths(s: &str) -> Vec<usize>",
             "    s.split_whitespace().map(|w| w.len()).collect()",
             'assert_eq!(word_lengths("a bb ccc"), vec![1, 2, 3]); assert_eq!(word_lengths(""), Vec::<usize>::new());'),
        task("caesar_shift", "Shift every lowercase letter forward by shift places, wrapping from z to a, and leave other characters as they are.", "pub fn caesar_shift(s: &str, shift: u8) -> String",
             "    s.chars()\n        .map(|c| {\n            if c.is_ascii_lowercase() {\n                (((c as u8 - b'a' + shift) % 26) + b'a') as char\n            } else {\n                c\n            }\n        })\n        .collect()",
             'assert_eq!(caesar_shift("abc", 1), "bcd"); assert_eq!(caesar_shift("xyz", 3), "abc"); assert_eq!(caesar_shift("hi!", 13), "uv!");'),
        task("is_balanced", "Return true when every ( [ { in s is closed by the matching ) ] } in the right order. Other characters are ignored.", "pub fn is_balanced(s: &str) -> bool",
             "    let mut stack = Vec::new();\n    for c in s.chars() {\n        match c {\n            '(' | '[' | '{' => stack.push(c),\n            ')' => {\n                if stack.pop() != Some('(') {\n                    return false;\n                }\n            }\n            ']' => {\n                if stack.pop() != Some('[') {\n                    return false;\n                }\n            }\n            '}' => {\n                if stack.pop() != Some('{') {\n                    return false;\n                }\n            }\n            _ => {}\n        }\n    }\n    stack.is_empty()",
             'assert!(is_balanced("([]{})")); assert!(!is_balanced("(]")); assert!(!is_balanced("((")); assert!(is_balanced("")); assert!(!is_balanced(")("));'),
        task("first_word", "Return the first word of s, or an empty string when there are no words.", "pub fn first_word<'a>(s: &'a str) -> &'a str",
             '    s.split_whitespace().next().unwrap_or("")',
             'assert_eq!(first_word("hello big world"), "hello"); assert_eq!(first_word("  x"), "x"); assert_eq!(first_word(""), "");'),
        task("longer_of", "Return the longer of the two strings. When they are equally long, return the first.", "pub fn longer_of<'a>(a: &'a str, b: &'a str) -> &'a str",
             "    if a.len() >= b.len() {\n        a\n    } else {\n        b\n    }",
             'assert_eq!(longer_of("abc", "de"), "abc"); assert_eq!(longer_of("a", "bcd"), "bcd"); assert_eq!(longer_of("ab", "cd"), "ab");'),
        task("join_numbers", 'Return the numbers as text separated by ", ". An empty slice gives an empty string.', "pub fn join_numbers(nums: &[i32]) -> String",
             '    nums.iter().map(|n| n.to_string()).collect::<Vec<_>>().join(", ")',
             'assert_eq!(join_numbers(&[1, 2, 3]), "1, 2, 3"); assert_eq!(join_numbers(&[]), ""); assert_eq!(join_numbers(&[-5]), "-5");'),
        task("sort_by_length", "Return the words as owned strings, shortest first. Words of the same length keep their order.", "pub fn sort_by_length(words: &[&str]) -> Vec<String>",
             "    let mut out: Vec<String> = words.iter().map(|w| w.to_string()).collect();\n    out.sort_by_key(|w| w.len());\n    out",
             'assert_eq!(sort_by_length(&["ccc", "a", "bb"]), vec!["a", "bb", "ccc"]); assert_eq!(sort_by_length(&["bb", "aa"]), vec!["bb", "aa"]);'),
    ]


def collections():
    return [
        task("sum_of_squares", "Return the sum of the squares of all numbers.", "pub fn sum_of_squares(nums: &[i32]) -> i32",
             "    nums.iter().map(|n| n * n).sum()",
             "assert_eq!(sum_of_squares(&[1, 2, 3]), 14); assert_eq!(sum_of_squares(&[]), 0); assert_eq!(sum_of_squares(&[-2]), 4);"),
        task("product", "Return the product of all numbers. The product of an empty slice is 1.", "pub fn product(nums: &[i64]) -> i64",
             "    nums.iter().product()",
             "assert_eq!(product(&[2, 3, 4]), 24); assert_eq!(product(&[]), 1); assert_eq!(product(&[5, 0]), 0);"),
        task("median", "Return the median of a non-empty slice. For an even count it is the mean of the two middle values.", "pub fn median(nums: &[i32]) -> f64",
             "    let mut v = nums.to_vec();\n    v.sort();\n    let mid = v.len() / 2;\n    if v.len() % 2 == 1 {\n        v[mid] as f64\n    } else {\n        (v[mid - 1] + v[mid]) as f64 / 2.0\n    }",
             "assert_eq!(median(&[3, 1, 2]), 2.0); assert_eq!(median(&[4, 1, 3, 2]), 2.5); assert_eq!(median(&[7]), 7.0);"),
        task("running_total", "Return a vector where each item is the sum of the numbers up to and including that position.", "pub fn running_total(nums: &[i32]) -> Vec<i32>",
             "    let mut total = 0;\n    nums.iter()\n        .map(|n| {\n            total += n;\n            total\n        })\n        .collect()",
             "assert_eq!(running_total(&[1, 2, 3, 4]), vec![1, 3, 6, 10]); assert_eq!(running_total(&[]), Vec::<i32>::new()); assert_eq!(running_total(&[5, -5]), vec![5, 0]);"),
        task("index_of_max", "Return the index of the largest number. When several are equal, return the first. Return None for an empty slice.", "pub fn index_of_max(nums: &[i32]) -> Option<usize>",
             "    let mut best: Option<usize> = None;\n    for (i, &n) in nums.iter().enumerate() {\n        match best {\n            None => best = Some(i),\n            Some(b) if n > nums[b] => best = Some(i),\n            _ => {}\n        }\n    }\n    best",
             "assert_eq!(index_of_max(&[3, 9, 2, 9]), Some(1)); assert_eq!(index_of_max(&[5]), Some(0)); assert_eq!(index_of_max(&[]), None);"),
        task("rotate_left_by", "Return a new vector with the items moved left by k places; the items that fall off the front go to the back.", "pub fn rotate_left_by(items: &[i32], k: usize) -> Vec<i32>",
             "    if items.is_empty() {\n        return vec![];\n    }\n    let shift = k % items.len();\n    let mut out = items[shift..].to_vec();\n    out.extend_from_slice(&items[..shift]);\n    out",
             "assert_eq!(rotate_left_by(&[1, 2, 3, 4, 5], 2), vec![3, 4, 5, 1, 2]); assert_eq!(rotate_left_by(&[1, 2, 3], 3), vec![1, 2, 3]); assert_eq!(rotate_left_by(&[], 4), Vec::<i32>::new());"),
        task("common_items", "Return the values that appear in both slices, each once, in the order of the first slice.", "pub fn common_items(a: &[i32], b: &[i32]) -> Vec<i32>",
             "    let in_b: HashSet<i32> = b.iter().copied().collect();\n    let mut seen = HashSet::new();\n    let mut out = vec![];\n    for &x in a {\n        if in_b.contains(&x) && seen.insert(x) {\n            out.push(x);\n        }\n    }\n    out",
             "assert_eq!(common_items(&[1, 2, 2, 3], &[2, 3, 4]), vec![2, 3]); assert_eq!(common_items(&[1], &[2]), Vec::<i32>::new());"),
        task("items_not_in", "Return the values of the first slice that are not in the second, keeping order and repeats.", "pub fn items_not_in(a: &[i32], b: &[i32]) -> Vec<i32>",
             "    let in_b: HashSet<i32> = b.iter().copied().collect();\n    a.iter().copied().filter(|x| !in_b.contains(x)).collect()",
             "assert_eq!(items_not_in(&[1, 2, 3, 2], &[2]), vec![1, 3]); assert_eq!(items_not_in(&[1], &[1]), Vec::<i32>::new()); assert_eq!(items_not_in(&[], &[1]), Vec::<i32>::new());"),
        task("take_while_below", "Return the items from the start for as long as they are below limit.", "pub fn take_while_below(nums: &[i32], limit: i32) -> Vec<i32>",
             "    nums.iter().copied().take_while(|&n| n < limit).collect()",
             "assert_eq!(take_while_below(&[1, 2, 5, 1], 3), vec![1, 2]); assert_eq!(take_while_below(&[5], 3), Vec::<i32>::new()); assert_eq!(take_while_below(&[], 3), Vec::<i32>::new());"),
        task("count_above", "Count the numbers that are strictly greater than limit.", "pub fn count_above(nums: &[i32], limit: i32) -> usize",
             "    nums.iter().filter(|&&n| n > limit).count()",
             "assert_eq!(count_above(&[1, 5, 9, 9], 4), 3); assert_eq!(count_above(&[], 1), 0); assert_eq!(count_above(&[2, 2], 2), 0);"),
        task("is_sorted_asc", "Return true when the numbers are in non-decreasing order. Empty and one-item slices count as sorted.", "pub fn is_sorted_asc(nums: &[i32]) -> bool",
             "    nums.windows(2).all(|w| w[0] <= w[1])",
             "assert!(is_sorted_asc(&[1, 2, 2, 5])); assert!(!is_sorted_asc(&[3, 1])); assert!(is_sorted_asc(&[])); assert!(is_sorted_asc(&[9]));"),
        task("min_max", "Return the smallest and the largest number as a pair, or None for an empty slice.", "pub fn min_max(nums: &[i32]) -> Option<(i32, i32)>",
             "    if nums.is_empty() {\n        return None;\n    }\n    Some((*nums.iter().min().unwrap(), *nums.iter().max().unwrap()))",
             "assert_eq!(min_max(&[3, 1, 4, 1, 5]), Some((1, 5))); assert_eq!(min_max(&[2]), Some((2, 2))); assert_eq!(min_max(&[]), None);"),
        task("interleave", "Alternate the items of two slices, starting with the first. When one is longer, its extra items go at the end.", "pub fn interleave(a: &[i32], b: &[i32]) -> Vec<i32>",
             "    let mut out = Vec::new();\n    for i in 0..a.len().max(b.len()) {\n        if i < a.len() {\n            out.push(a[i]);\n        }\n        if i < b.len() {\n            out.push(b[i]);\n        }\n    }\n    out",
             "assert_eq!(interleave(&[1, 2, 3], &[10, 20]), vec![1, 10, 2, 20, 3]); assert_eq!(interleave(&[], &[1]), vec![1]); assert_eq!(interleave(&[], &[]), Vec::<i32>::new());"),
        task("split_even_odd", "Split the numbers into the even ones and the odd ones, keeping their order.", "pub fn split_even_odd(nums: &[i32]) -> (Vec<i32>, Vec<i32>)",
             "    nums.iter().copied().partition(|n| n % 2 == 0)",
             "assert_eq!(split_even_odd(&[1, 2, 3, 4, 5]), (vec![2, 4], vec![1, 3, 5])); assert_eq!(split_even_odd(&[]), (vec![], vec![]));"),
        task("most_common", "Return the value that appears most often. When several tie, return the one that appears first. Return None for an empty slice.", "pub fn most_common(items: &[i32]) -> Option<i32>",
             "    let mut counts: HashMap<i32, usize> = HashMap::new();\n    for &x in items {\n        *counts.entry(x).or_insert(0) += 1;\n    }\n    let mut best: Option<i32> = None;\n    let mut best_count = 0;\n    for &x in items {\n        if counts[&x] > best_count {\n            best = Some(x);\n            best_count = counts[&x];\n        }\n    }\n    best",
             "assert_eq!(most_common(&[1, 2, 2, 3, 3]), Some(2)); assert_eq!(most_common(&[5]), Some(5)); assert_eq!(most_common(&[]), None);"),
        task("add_pairwise", "Add the items of two slices by position. The result is as long as the shorter slice.", "pub fn add_pairwise(a: &[i32], b: &[i32]) -> Vec<i32>",
             "    a.iter().zip(b.iter()).map(|(x, y)| x + y).collect()",
             "assert_eq!(add_pairwise(&[1, 2, 3], &[10, 20]), vec![11, 22]); assert_eq!(add_pairwise(&[], &[1]), Vec::<i32>::new());"),
        task("last_or", "Return the last item, or default when the slice is empty.", "pub fn last_or(items: &[i32], default: i32) -> i32",
             "    items.last().copied().unwrap_or(default)",
             "assert_eq!(last_or(&[1, 2, 3], 0), 3); assert_eq!(last_or(&[], 7), 7);"),
        task("even_squares", "Return the squares of the even numbers, in order.", "pub fn even_squares(nums: &[i32]) -> Vec<i32>",
             "    nums.iter().filter(|&&n| n % 2 == 0).map(|&n| n * n).collect()",
             "assert_eq!(even_squares(&[1, 2, 3, 4]), vec![4, 16]); assert_eq!(even_squares(&[1, 3]), Vec::<i32>::new());"),
        task("transpose", "Swap the rows and columns of a rectangular matrix. An empty matrix gives an empty matrix.", "pub fn transpose(m: &[Vec<i32>]) -> Vec<Vec<i32>>",
             "    if m.is_empty() {\n        return vec![];\n    }\n    (0..m[0].len())\n        .map(|c| m.iter().map(|row| row[c]).collect())\n        .collect()",
             "assert_eq!(transpose(&[vec![1, 2, 3], vec![4, 5, 6]]), vec![vec![1, 4], vec![2, 5], vec![3, 6]]); assert_eq!(transpose(&[]), Vec::<Vec<i32>>::new());"),
        task("invert_map", "Return a map from each value to its key.", "pub fn invert_map(map: &HashMap<String, i32>) -> HashMap<i32, String>",
             "    map.iter().map(|(k, v)| (*v, k.clone())).collect()",
             'let mut m = HashMap::new(); m.insert("a".to_string(), 1); m.insert("b".to_string(), 2); let inv = invert_map(&m); assert_eq!(inv.len(), 2); assert_eq!(inv[&1], "a"); assert_eq!(inv[&2], "b");'),
        task("sum_values", "Return the sum of all the values of the map.", "pub fn sum_values(map: &HashMap<String, i32>) -> i32",
             "    map.values().sum()",
             'let mut m = HashMap::new(); m.insert("a".to_string(), 1); m.insert("b".to_string(), 5); assert_eq!(sum_values(&m), 6); assert_eq!(sum_values(&HashMap::new()), 0);'),
        task("get_or_zero", "Return the number stored under key, or 0 when the key is missing.", "pub fn get_or_zero(map: &HashMap<String, i32>, key: &str) -> i32",
             "    *map.get(key).unwrap_or(&0)",
             'let mut m = HashMap::new(); m.insert("a".to_string(), 5); assert_eq!(get_or_zero(&m, "a"), 5); assert_eq!(get_or_zero(&m, "b"), 0);'),
        task("append_all", "Add every item of extra to the end of target.", "pub fn append_all(target: &mut Vec<i32>, extra: &[i32])",
             "    target.extend_from_slice(extra);",
             "let mut v = vec![1, 2]; append_all(&mut v, &[3, 4]); assert_eq!(v, vec![1, 2, 3, 4]); append_all(&mut v, &[]); assert_eq!(v.len(), 4);"),
        task("double_in_place", "Multiply every number by 2, changing the slice itself.", "pub fn double_in_place(nums: &mut [i32])",
             "    for n in nums.iter_mut() {\n        *n *= 2;\n    }",
             "let mut v = [1, 2, 3]; double_in_place(&mut v); assert_eq!(v, [2, 4, 6]);"),
        task("take_longest", "Return whichever of the two strings is longer, taking ownership of both. When they are equally long, return the first.", "pub fn take_longest(a: String, b: String) -> String",
             "    if a.len() >= b.len() {\n        a\n    } else {\n        b\n    }",
             'assert_eq!(take_longest("abc".to_string(), "de".to_string()), "abc"); assert_eq!(take_longest("a".to_string(), "bcd".to_string()), "bcd");'),
    ]


def option_result():
    return [
        task("safe_divide", "Return a divided by b, or None when b is 0.", "pub fn safe_divide(a: i32, b: i32) -> Option<i32>",
             "    if b == 0 {\n        None\n    } else {\n        Some(a / b)\n    }",
             "assert_eq!(safe_divide(6, 3), Some(2)); assert_eq!(safe_divide(1, 0), None); assert_eq!(safe_divide(0, 5), Some(0));"),
        task("first_even", "Return the first even number, or None when there is none.", "pub fn first_even(nums: &[i32]) -> Option<i32>",
             "    nums.iter().copied().find(|n| n % 2 == 0)",
             "assert_eq!(first_even(&[1, 3, 4, 6]), Some(4)); assert_eq!(first_even(&[1, 3]), None); assert_eq!(first_even(&[]), None);"),
        task("parse_positive", 'Parse s (surrounding spaces are fine) as a positive whole number. Return Err("zero") for 0 and Err("not a number") when it is not a whole number.', "pub fn parse_positive(s: &str) -> Result<u32, String>",
             '    match s.trim().parse::<u32>() {\n        Ok(0) => Err("zero".to_string()),\n        Ok(n) => Ok(n),\n        Err(_) => Err("not a number".to_string()),\n    }',
             'assert_eq!(parse_positive("42"), Ok(42)); assert_eq!(parse_positive("0"), Err("zero".to_string())); assert_eq!(parse_positive("abc"), Err("not a number".to_string())); assert_eq!(parse_positive(" 7 "), Ok(7));'),
        task("parse_pair", 'Parse text like "3,4" (spaces around the numbers are fine) into a pair of numbers, or None when it is not two numbers separated by a comma.', "pub fn parse_pair(s: &str) -> Option<(i32, i32)>",
             "    let (a, b) = s.split_once(',')?;\n    Some((a.trim().parse().ok()?, b.trim().parse().ok()?))",
             'assert_eq!(parse_pair("3,4"), Some((3, 4))); assert_eq!(parse_pair("-1, 5"), Some((-1, 5))); assert_eq!(parse_pair("x,1"), None); assert_eq!(parse_pair("5"), None);'),
        task("sum_optional", "Return the sum of the numbers that are present, skipping the None values.", "pub fn sum_optional(items: &[Option<i32>]) -> i32",
             "    items.iter().flatten().sum()",
             "assert_eq!(sum_optional(&[Some(1), None, Some(5)]), 6); assert_eq!(sum_optional(&[]), 0); assert_eq!(sum_optional(&[None]), 0);"),
        task("checked_add_all", "Add all the numbers, returning None if the total does not fit in a u8.", "pub fn checked_add_all(nums: &[u8]) -> Option<u8>",
             "    let mut total: u8 = 0;\n    for &n in nums {\n        total = total.checked_add(n)?;\n    }\n    Some(total)",
             "assert_eq!(checked_add_all(&[1, 2, 3]), Some(6)); assert_eq!(checked_add_all(&[200, 100]), None); assert_eq!(checked_add_all(&[]), Some(0));"),
        task("sum_numbers", 'Add up the comma-separated whole numbers of s, for example "1, 2,3" gives 6. Return the parse error when a part is not a number.', "pub fn sum_numbers(s: &str) -> Result<i32, std::num::ParseIntError>",
             "    let mut total = 0;\n    for part in s.split(',') {\n        total += part.trim().parse::<i32>()?;\n    }\n    Ok(total)",
             'assert_eq!(sum_numbers("1, 2,3"), Ok(6)); assert!(sum_numbers("1,x").is_err()); assert_eq!(sum_numbers("-4"), Ok(-4));'),
        task("checked_ratio", "Return a divided by b. Return Err(DivError::ByZero) when b is 0 and Err(DivError::Negative) when a or b is negative. Check b first.", "#[derive(Debug, PartialEq)]\npub enum DivError {\n    ByZero,\n    Negative,\n}\n\npub fn checked_ratio(a: i32, b: i32) -> Result<i32, DivError>",
             "    if b == 0 {\n        return Err(DivError::ByZero);\n    }\n    if a < 0 || b < 0 {\n        return Err(DivError::Negative);\n    }\n    Ok(a / b)",
             "assert_eq!(checked_ratio(6, 3), Ok(2)); assert_eq!(checked_ratio(1, 0), Err(DivError::ByZero)); assert_eq!(checked_ratio(-1, 2), Err(DivError::Negative)); assert_eq!(checked_ratio(-1, 0), Err(DivError::ByZero));"),
        task("largest", "Return the largest item, or None for an empty slice.", "pub fn largest<T: PartialOrd + Copy>(items: &[T]) -> Option<T>",
             "    let mut it = items.iter().copied();\n    let mut best = it.next()?;\n    for x in it {\n        if x > best {\n            best = x;\n        }\n    }\n    Some(best)",
             "assert_eq!(largest(&[3, 9, 2]), Some(9)); assert_eq!(largest(&[1.5, 0.5]), Some(1.5)); assert_eq!(largest::<i32>(&[]), None);"),
        task("apply_twice", "Apply f to x, then apply f to the result.", "pub fn apply_twice<F: Fn(i32) -> i32>(f: F, x: i32) -> i32",
             "    f(f(x))",
             "assert_eq!(apply_twice(|n| n + 3, 1), 7); assert_eq!(apply_twice(|n| n * n, 3), 81);"),
        task("count_if", "Count the items for which pred returns true.", "pub fn count_if<T, F: Fn(&T) -> bool>(items: &[T], pred: F) -> usize",
             "    items.iter().filter(|x| pred(x)).count()",
             "assert_eq!(count_if(&[1, 2, 3, 4], |n| *n > 2), 2); assert_eq!(count_if(&[\"a\", \"bb\"], |s| s.len() == 2), 1); assert_eq!(count_if::<i32, _>(&[], |_| true), 0);"),
    ]


def structs():
    return [
        method("rect_area", "Return the area of the rectangle.", "pub struct Rectangle {\n    pub width: u32,\n    pub height: u32,\n}\n\nimpl Rectangle {", "pub fn area(&self) -> u32",
               "self.width * self.height",
               "assert_eq!(Rectangle { width: 3, height: 4 }.area(), 12); assert_eq!(Rectangle { width: 0, height: 9 }.area(), 0);"),
        method("counter_increment", "Add 1 to the count.", "pub struct Counter {\n    count: u32,\n}\n\nimpl Counter {", "pub fn increment(&mut self)",
               "self.count += 1;",
               "let mut c = Counter { count: 0 }; c.increment(); c.increment(); assert_eq!(c.count, 2);"),
        method("account_withdraw", 'Take amount from the balance and return Ok(()). When the balance is too small, change nothing and return Err("insufficient funds".to_string()).', "pub struct Account {\n    balance: i64,\n}\n\nimpl Account {", "pub fn withdraw(&mut self, amount: i64) -> Result<(), String>",
               'if amount > self.balance {\n    return Err("insufficient funds".to_string());\n}\nself.balance -= amount;\nOk(())',
               'let mut a = Account { balance: 50 }; assert_eq!(a.withdraw(20), Ok(())); assert_eq!(a.balance, 30); assert_eq!(a.withdraw(100), Err("insufficient funds".to_string())); assert_eq!(a.balance, 30);'),
        method("stack_pop", "Remove and return the top item, or None when the stack is empty.", "pub struct Stack<T> {\n    items: Vec<T>,\n}\n\nimpl<T> Stack<T> {", "pub fn pop(&mut self) -> Option<T>",
               "self.items.pop()",
               "let mut s = Stack { items: vec![1, 2] }; assert_eq!(s.pop(), Some(2)); assert_eq!(s.pop(), Some(1)); assert_eq!(s.pop(), None);"),
        method("stack_peek", "Return a reference to the top item without removing it, or None when the stack is empty.", "pub struct Stack<T> {\n    items: Vec<T>,\n}\n\nimpl<T> Stack<T> {", "pub fn peek(&self) -> Option<&T>",
               "self.items.last()",
               "let s = Stack { items: vec![1, 2] }; assert_eq!(s.peek(), Some(&2)); assert_eq!(s.items.len(), 2); let e: Stack<i32> = Stack { items: vec![] }; assert_eq!(e.peek(), None);"),
        method("point_distance", "Return the straight-line distance to the other point.", "pub struct Point {\n    pub x: f64,\n    pub y: f64,\n}\n\nimpl Point {", "pub fn distance(&self, other: &Point) -> f64",
               "let dx = self.x - other.x;\nlet dy = self.y - other.y;\n(dx * dx + dy * dy).sqrt()",
               "assert_eq!(Point { x: 0.0, y: 0.0 }.distance(&Point { x: 3.0, y: 4.0 }), 5.0); assert_eq!(Point { x: 1.0, y: 1.0 }.distance(&Point { x: 1.0, y: 1.0 }), 0.0);"),
        method("shape_area", "Return the area. A circle has its radius, a rectangle its width and height.", "pub enum Shape {\n    Circle(f64),\n    Rect(f64, f64),\n}\n\nimpl Shape {", "pub fn area(&self) -> f64",
               "match self {\n    Shape::Circle(r) => std::f64::consts::PI * r * r,\n    Shape::Rect(w, h) => w * h,\n}",
               "assert_eq!(Shape::Rect(2.0, 3.0).area(), 6.0); assert!((Shape::Circle(1.0).area() - 3.14159).abs() < 0.001);"),
        method("square_area", "Return the area of the square, the side times itself.", "pub trait Shape {\n    fn area(&self) -> f64;\n}\n\npub struct Square(pub f64);\n\nimpl Shape for Square {", "fn area(&self) -> f64",
               "self.0 * self.0",
               "assert_eq!(Square(3.0).area(), 9.0); assert_eq!(Square(0.0).area(), 0.0);"),
        method("temperature_label", 'Return "cold" below 10 degrees, "warm" from 10 up to but not including 25, and "hot" from 25 up.', "pub struct Reading {\n    pub degrees: i32,\n}\n\nimpl Reading {", "pub fn label(&self) -> &'static str",
               'if self.degrees < 10 {\n    "cold"\n} else if self.degrees < 25 {\n    "warm"\n} else {\n    "hot"\n}',
               'assert_eq!(Reading { degrees: 5 }.label(), "cold"); assert_eq!(Reading { degrees: 10 }.label(), "warm"); assert_eq!(Reading { degrees: 24 }.label(), "warm"); assert_eq!(Reading { degrees: 25 }.label(), "hot");'),
        method("inventory_add", "Add qty of the item to the stock, starting from 0 when the item is new.", "pub struct Inventory {\n    stock: HashMap<String, u32>,\n}\n\nimpl Inventory {", "pub fn add(&mut self, item: &str, qty: u32)",
               "*self.stock.entry(item.to_string()).or_insert(0) += qty;",
               'let mut inv = Inventory { stock: HashMap::new() }; inv.add("bolt", 5); inv.add("bolt", 2); inv.add("nut", 1); assert_eq!(inv.stock["bolt"], 7); assert_eq!(inv.stock["nut"], 1);'),
        method("todo_complete", "Mark the item with the given id as done and return true. Return false when there is no such item.", "pub struct Item {\n    pub id: u32,\n    pub done: bool,\n}\n\npub struct TodoList {\n    pub items: Vec<Item>,\n}\n\nimpl TodoList {", "pub fn complete(&mut self, id: u32) -> bool",
               "for item in self.items.iter_mut() {\n    if item.id == id {\n        item.done = true;\n        return true;\n    }\n}\nfalse",
               "let mut t = TodoList { items: vec![Item { id: 1, done: false }, Item { id: 2, done: false }] }; assert!(t.complete(2)); assert!(t.items[1].done); assert!(!t.items[0].done); assert!(!t.complete(9));"),
    ]


def all_tasks():
    return numbers() + strings() + collections() + option_result() + structs()


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: python -m scripts.make_rust_tasks OUTPUT.jsonl")
    tasks = all_tasks()
    Path(sys.argv[1]).parent.mkdir(parents=True, exist_ok=True)
    with open(sys.argv[1], "w") as out:
        for item in tasks:
            out.write(json.dumps(item) + "\n")
    print(f"wrote {len(tasks)} Rust tasks to {sys.argv[1]}")


if __name__ == "__main__":
    main()
