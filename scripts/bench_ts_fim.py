"""The same 25 JS/TS function tasks as bench_ts, but asked the way an editor asks: fill in the middle.

  python -m scripts.bench_ts_fim --checkpoint checkpoints/aether-code-final

The model sees the code before the cursor (the comment and the function header) and the code
after it (the closing brace), and writes what goes between. This is the format of inline
completion in Zed or Copilot, and the format the model was trained on for .ts files:

  <|file|>src/name.ts\\n<|fim_prefix|>BEFORE<|fim_suffix|>AFTER<|fim_middle|>

Same real tests as bench_ts decide, so the two scores can be compared directly. As in training,
the file path is .ts for every task (the model only practiced fill-in-the-middle on a few file types).
"""

import argparse
import tempfile
import time

import mlx.core as mx

from aether.checkpoint import load_checkpoint
from aether.code_mix import FILE_TOKEN, FIM_MIDDLE_TOKEN, FIM_PREFIX_TOKEN, FIM_SUFFIX_TOKEN
from aether.generate import trim_at_markers
from scripts.bench_ts import TASKS, cut_at_end, run_task


# encode() keeps special tokens as plain text unless they are listed here on purpose
SPECIAL = (FILE_TOKEN, FIM_PREFIX_TOKEN, FIM_SUFFIX_TOKEN, FIM_MIDDLE_TOKEN)


def fim_prompt(task):
    prefix = task["prompt"]  # the comment and the function header, ending after the opening brace and newline
    suffix = "}\n"
    return f"{FILE_TOKEN}src/{task['name']}.ts\n{FIM_PREFIX_TOKEN}{prefix}{FIM_SUFFIX_TOKEN}{suffix}{FIM_MIDDLE_TOKEN}"


def main():
    parser = argparse.ArgumentParser(description="fill-in-the-middle version of the JS/TS function benchmark")
    parser.add_argument("--checkpoint", default="checkpoints/aether-code-final")
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--repetition-penalty", type=float, default=1.05)
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--only", default=None, help="comma separated task names")
    args = parser.parse_args()

    model, tokenizer = load_checkpoint(args.checkpoint)
    tasks = TASKS if not args.only else [task for task in TASKS if task["name"] in args.only.split(",")]
    results = []
    with tempfile.TemporaryDirectory() as folder:
        for task in tasks:
            start = time.time()
            outcomes, reasons = [], []
            prompt_ids = mx.array([tokenizer.encode(fim_prompt(task), allowed_special=SPECIAL)])
            for _ in range(args.samples):
                generated = model.generate(
                    prompt_ids, args.max_new_tokens, args.temperature, args.top_k, args.repetition_penalty
                )
                middle = trim_at_markers(tokenizer.decode(generated[0, prompt_ids.shape[1]:].tolist()))
                # the editor's closing brace follows the middle; if the model wrote its own, cut there
                finished = cut_at_end(middle + "\n}")
                if finished is None:  # unbalanced braces: the middle can't be closed by the editor's brace
                    body, passed, reason = "\n" + middle, False, "the middle never closes the function"
                else:
                    body = "\n" + finished
                    passed, reason = run_task(task, body, folder)
                outcomes.append(passed)
                if not passed:
                    reasons.append(reason)
                if args.show:
                    print(("PASS " if passed else "FAIL ") + task["prompt"].rstrip() + body + "\n")
            rate = sum(outcomes) / len(outcomes)
            results.append((task, rate))
            print(f"{sum(outcomes)}/{len(outcomes)}  {task['lang']}  {task['name']:<18} {reasons[0] if reasons else ''}  ({time.time() - start:.0f}s)", flush=True)

    total = sum(rate for _, rate in results)
    print(f"fill-in-the-middle: {100 * total / len(results):.0f}% pass@1 over {len(results)} tasks, {args.samples} samples each")


if __name__ == "__main__":
    main()
