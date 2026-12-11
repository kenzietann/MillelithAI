"""Ask a checkpoint one prompt for every kind of data it was trained on, and print the answers.

  python -m scripts.probe_model --checkpoint checkpoints/aether-code-1
  python -m scripts.probe_model --checkpoint checkpoints/aether-code-1 --only rust,cs

The model is a base model: it continues text, it doesn't answer. So a question is written as
"Question: ... Answer:" and everything else as the start of the file it should finish.
"""

import argparse
import time

import mlx.core as mx

from aether.checkpoint import load_checkpoint
from aether.generate import trim_at_markers

PROMPTS = {
    "typescript": "import { Entity, PrimaryGeneratedColumn, Column, OneToMany } from 'typeorm';\n\n@Entity()\nexport class Author {",
    "nestjs": "import { Controller, Get, Param } from '@nestjs/common';\n\n@Controller('books')\nexport class BooksController {",
    "angular": "import { Component, input, output } from '@angular/core';\n\n@Component({\n  selector: 'app-counter',\n  standalone: true,\n  template: `",
    "rust": "use axum::{extract::State, routing::get, Json, Router};\nuse serde::Serialize;\n\n#[derive(Serialize)]\nstruct Health {",
    "rust_async": "use tokio::sync::mpsc;\n\n#[tokio::main]\nasync fn main() {\n    let (tx, mut rx) = mpsc::channel::<String>(32);",
    "web": "<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n  <meta charset=\"utf-8\">\n  <title>Login</title>\n  <style>\n    .card {",
    "shell": "# list the 10 biggest files under the current folder\n$ ",
    "git": "# undo the last commit but keep the changes in the working folder\n$ git",
    "config": "FROM node:22-alpine AS build\nWORKDIR /app\n",
    "sql": "-- the 5 customers with the highest total order amount\nSELECT",
    "markdown": "# my-api\n\nA small REST API built with NestJS and TypeORM.\n\n## Getting started\n\n",
    "docs": "## Dependency injection in NestJS\n\nProviders are",
    "cs": "Question: What is the difference between a process and a thread?\nAnswer:",
    "cs_hash": "Question: How does a hash table work, and what happens when two keys collide?\nAnswer:",
    "cs_big_o": "Question: What is the time complexity of binary search, and why?\nAnswer:",
    "cs_http": "Question: What happens when you type a URL into a browser and press enter?\nAnswer:",
}


def main():
    parser = argparse.ArgumentParser(description="Run one prompt per kind of training data")
    parser.add_argument("--checkpoint", default="checkpoints/aether-code-1")
    parser.add_argument("--only", default=None, help="comma separated names, for example rust,cs")
    parser.add_argument("--max-new-tokens", type=int, default=150)
    parser.add_argument("--temperature", type=float, default=0.4)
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
