"""Tests for the Rust-heavy plan (aether/code_mix_rust.py). Run: python -m tests.test_code_mix_rust"""

from aether.code_mix_rust import SLICES, SOURCES, check_plan, is_basic_rust, uses_stack

BASIC = 'fn main() {\n    let numbers = vec![1, 2, 3];\n    for n in &numbers {\n        println!("{n}");\n    }\n}\n' * 8


def test_plan_is_consistent():
    assert check_plan()
    rust = sum(v for k, v in SLICES.items() if k.startswith("rust"))
    assert 0.5 <= rust <= 0.6, rust  # plus the Rust books inside docs: about 60% in all
    assert SLICES["typescript"] >= 0.2  # enough TypeScript not to forget it


def test_basic_rust_filter():
    assert is_basic_rust(BASIC)
    assert not is_basic_rust(BASIC.replace("fn main", "unsafe fn main"))  # unsafe is not a beginner file
    assert not is_basic_rust("fn x() {}")  # too short to teach anything
    assert not is_basic_rust(BASIC * 40)  # too long
    assert not is_basic_rust("let x = 1;\n" * 60)  # no function


def test_stack_detection():
    assert uses_stack([("src/main.rs", "use axum::Router;\nfn main() {}")])
    assert uses_stack([("src/lib.rs", "let x = tokio::spawn(async {});")])
    assert not uses_stack([("src/main.rs", "fn main() { println!(\"hi\"); }")])
    assert not uses_stack([("README.md", "we use axum::Router")])  # only Rust files count


def test_basics_come_before_the_rest_of_starcoder():
    # the first source to see a file keeps it, so basics must be listed before the general Rust source
    names = [s["name"] for s in SOURCES]
    assert names.index("starcoder_rust_basics") < names.index("starcoder_rust")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok:", name)
