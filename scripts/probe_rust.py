"""Ask a checkpoint to continue a set of Rust learning snippets, and print the answers.

  python -m scripts.probe_rust --checkpoint checkpoints/aether-code-1

Each prompt is the start of a small, well-known Rust lesson. The answer is the model's continuation,
so it is only as good as the model: always run it through `cargo check` before trusting it.
"""

import argparse
import time

import mlx.core as mx

from aether.checkpoint import load_checkpoint
from aether.generate import trim_at_markers

PROMPTS = {
    "ownership": "// Ownership: a String is moved when it is passed by value\nfn takes_ownership(s: String) {\n    println!(\"{}\", s);\n}\n\nfn main() {\n    let s = String::from(\"hello\");",
    "borrowing": "// Borrowing: a reference lets a function read a value without taking it\nfn calculate_length(s: &String) -> usize {",
    "mutable_borrow": "// Only one mutable reference to a value can exist at a time\nfn append_world(s: &mut String) {",
    "result_question_mark": "use std::fs::File;\nuse std::io::{self, Read};\n\n// Read a whole file into a String, using ? to pass the error on\nfn read_file(path: &str) -> Result<String, io::Error> {",
    "option_match": "// Option<T> is either Some(value) or None\nfn find_first_even(numbers: &[i32]) -> Option<i32> {",
    "struct_impl": "// A struct with a method\nstruct Rectangle {\n    width: u32,\n    height: u32,\n}\n\nimpl Rectangle {",
    "trait": "// A trait describes shared behavior\ntrait Shape {\n    fn area(&self) -> f64;\n}\n\nstruct Circle {\n    radius: f64,\n}\n\nimpl Shape for Circle {",
    "generics": "// A generic function with a trait bound\nfn largest<T: PartialOrd + Copy>(items: &[T]) -> T {",
    "lifetimes": "// Lifetimes: the returned reference lives as long as both inputs\nfn longest<'a>(x: &'a str, y: &'a str) -> &'a str {",
    "iterators": "fn main() {\n    let numbers = vec![1, 2, 3, 4, 5, 6];\n    // keep the even numbers, square them, and add them up\n    let sum: i32 =",
    "hashmap": "use std::collections::HashMap;\n\nfn main() {\n    // count how many times each word appears\n    let text = \"the quick brown fox jumps over the lazy dog the end\";\n    let mut counts: HashMap<&str, i32> = HashMap::new();",
    "error_enum": "use std::fmt;\n\n// A custom error type\n#[derive(Debug)]\nenum ConfigError {\n    Missing(String),\n    Invalid(String),\n}\n\nimpl fmt::Display for ConfigError {",
}


def main():
    parser = argparse.ArgumentParser(description="Continue small Rust lessons with a checkpoint")
    parser.add_argument("--checkpoint", default="checkpoints/aether-code-1")
    parser.add_argument("--only", default=None, help="comma separated name prefixes, for example trait,generics")
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--temperature", type=float, default=0.3)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--repetition-penalty", type=float, default=1.05)
    args = parser.parse_args()

    names = list(PROMPTS)
    if args.only:
        wanted = args.only.split(",")
        names = [name for name in names if any(name.startswith(prefix) for prefix in wanted)]
        if not names:
            raise SystemExit(f"nothing matches {args.only}; the names are: {', '.join(PROMPTS)}")

    model, tokenizer = load_checkpoint(args.checkpoint)
    for name in names:
        prompt = PROMPTS[name]
        prompt_ids = mx.array([tokenizer.encode(prompt)])
        start = time.time()
        generated = model.generate(
            prompt_ids, args.max_new_tokens, args.temperature, args.top_k, args.repetition_penalty,
        )
        new_text = trim_at_markers(tokenizer.decode(generated[0, prompt_ids.shape[1]:].tolist()))
        print(f"\n===== {name} ({time.time() - start:.0f}s) =====")
        print(prompt + new_text)


if __name__ == "__main__":
    main()
