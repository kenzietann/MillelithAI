import random

from aether.code_corpus import (
    Deduplicator,
    content_key,
    fill_in_the_middle,
    format_commit,
    format_file,
    format_repo,
    held_out,
    new_rng,
    plan_mix,
    repo_language,
)
from aether.code_mix import FIM_MIDDLE_TOKEN, FIM_PREFIX_TOKEN, FIM_SUFFIX_TOKEN

# --- fill-in-the-middle: nothing lost, just moved ---
text = "fn add(a: i32, b: i32) -> i32 {\n    a + b\n}\n" * 3
for seed in range(50):
    fim = fill_in_the_middle(text, random.Random(seed))
    assert fim.startswith(FIM_PREFIX_TOKEN)
    prefix, rest = fim[len(FIM_PREFIX_TOKEN):].split(FIM_SUFFIX_TOKEN)
    suffix, middle = rest.split(FIM_MIDDLE_TOKEN)
    assert prefix + middle + suffix == text and 1 <= len(middle) <= 0.3 * len(text)
assert fill_in_the_middle("short", random.Random(0)) == "short"
print("fill-in-the-middle keeps every character")

# only code files get it, at about the requested rate
rng = random.Random(1)
cut = sum(FIM_PREFIX_TOKEN in format_file("src/main.rs", text, rng, 0.5) for _ in range(1000))
assert 420 < cut < 580, cut
assert FIM_PREFIX_TOKEN not in format_file("README.md", text, random.Random(0), 1.0)
print("fill-in-the-middle hits half the code files and no docs")

repo = format_repo("me/app", [("package.json", "{}"), ("src/a.ts", "export const a = 1;")], random.Random(0), 0.0)
assert repo == "<|repo|>me/app\n<|file|>package.json\n{}\n<|file|>src/a.ts\nexport const a = 1;"
print("repos are formatted with their files together")

commit = format_commit("<commit_before>let x = 1;<commit_msg>Fix typo\n<commit_after>let y = 1;")
assert commit == "Before:\nlet x = 1;\n\nAfter:\nlet y = 1;\n\nCommit message: Fix typo"
assert format_commit("no markers") is None
print("commits become change, then message")

# --- duplicates: spacing doesn't matter, the first copy wins ---
assert content_key("a  b\n\nc") == content_key("a b c ")
dedup = Deduplicator()
assert dedup.is_new("const a = 1;") and not dedup.is_new("const  a = 1;\n") and dedup.dropped == 1
print("duplicates are caught")

# --- held-out repos: same choice whatever the order ---
names = [f"owner/repo{i}" for i in range(200)]
assert held_out(names, 5) == held_out(list(reversed(names)), 5) and len(held_out(names, 5)) == 5
print("the held-out repos are stable")

assert repo_language([("a.rs", "x" * 10), ("b.ts", "y" * 5)]) == "rust"
assert repo_language([("a.rs", "x" * 1), ("b.ts", "y" * 5)]) == "typescript"
assert new_rng(0, "a", 0).random() == new_rng(0, "a", 0).random() != new_rng(0, "a", 1).random()

# --- the mix plan: priority sources whole, bulk fills the rest, gaps are reported ---
sources = [
    dict(name="recent", slice="code", repeat=4), dict(name="bulk_a", slice="code", repeat=1),
    dict(name="bulk_b", slice="code", repeat=1), dict(name="english", slice="text", repeat=1),
]
wanted, missing = plan_mix({"recent": 30, "bulk_a": 300, "bulk_b": 100, "english": 10},
                           sources, {"code": 0.5, "text": 0.5}, total_chars=200)
assert wanted["recent"] == 30  # all of it
assert wanted["bulk_a"] == 52 and wanted["bulk_b"] == 17  # the other 70, 3 to 1
assert wanted["english"] == 10 and missing == {"text": 90}  # not enough English, reported
print("the mix plan takes the best sources first and reports gaps")
