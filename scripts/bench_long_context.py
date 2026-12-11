"""Does the model still find a fact that is far back in its context? (needle in a haystack, for code)

  python -m scripts.bench_long_context --checkpoint checkpoints/aether-rust-b
  python -m scripts.bench_long_context --checkpoint checkpoints/aether-code-final --lengths 1024,2048

A prompt is real code from the validation data (the "haystack"). Somewhere in it, at a chosen depth,
one line is hidden:

    const SECRET_CODE: u32 = 48213;

and the prompt ends with a comment that asks for the value:

    // the constant SECRET_CODE defined above has the value

The model passes when its greedy answer is exactly the number. The check is one forward pass: the
answer tokens are fed in, and every position must predict the next answer token as its top choice
(this is the same as generating greedily and comparing, only faster).

The result is a table: prompt length x depth. A model that was trained on 2k tokens only should
pass at 1k and 2k and fail beyond; the 16k model of Aether Code should keep passing far further.
Lengths longer than the model's context_length (from its config.json) are skipped.

The haystack comes from data/processed/aether_code_bpe32768/validation.bin (token ids of real code),
so the checkpoint's tokenizer must be the Aether Code one (all Aether Code models share it).
"""

import argparse
import json
import random
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from aether.checkpoint import load_checkpoint

HAYSTACK_FILE = "data/processed/aether_code_bpe32768/validation.bin"
NEEDLE = "\nconst SECRET_CODE: u32 = {value};\n"
QUESTION = "\n\n// the constant SECRET_CODE defined above has the value"


def make_prompt(tokenizer, haystack, length, depth, value, rng):
    """token ids of the prompt and of the answer, or None when the numbers do not fit.

    length is the number of tokens of prompt + answer together."""
    needle_ids = tokenizer.encode(NEEDLE.format(value=value))
    question_ids = tokenizer.encode(QUESTION)
    full_ids = tokenizer.encode(QUESTION + " " + str(value))
    if full_ids[: len(question_ids)] != question_ids:
        return None  # the answer merged with the end of the question, pick another number
    answer_ids = full_ids[len(question_ids):]
    filler = length - len(needle_ids) - len(question_ids) - len(answer_ids)
    if filler < 16:
        return None
    start = rng.randrange(0, len(haystack) - filler - 1)
    filler_ids = haystack[start : start + filler].astype(np.int64).tolist()
    split = int(filler * depth)
    prompt = filler_ids[:split] + needle_ids + filler_ids[split:] + question_ids
    return prompt, answer_ids


def answer_is_right(model, prompt_ids, answer_ids):
    """greedy answer == gold, and the mean log-probability of the gold tokens"""
    ids = mx.array([prompt_ids + answer_ids])
    logits = model(ids)[0]  # (positions, vocab)
    first = len(prompt_ids) - 1  # this position predicts the first answer token
    wanted = mx.array(answer_ids)
    scores = logits[first : first + len(answer_ids)].astype(mx.float32)
    top = mx.argmax(scores, axis=-1)
    log_probs = scores - mx.logsumexp(scores, axis=-1, keepdims=True)
    gold = log_probs[mx.arange(len(answer_ids)), wanted]
    mx.eval(top, gold)
    return bool(mx.all(top == wanted).item()), float(mx.mean(gold).item())


def main():
    parser = argparse.ArgumentParser(description="needle in a haystack test for code models")
    parser.add_argument("--checkpoint", default="checkpoints/aether-rust-b")
    parser.add_argument("--lengths", default="1024,2048,4096,8192,12288,16000", help="prompt lengths in tokens, comma separated")
    parser.add_argument("--depths", default="0.1,0.5,0.9", help="where the needle sits: 0 = start, 1 = right before the question")
    parser.add_argument("--trials", type=int, default=4, help="different numbers and haystacks per length and depth")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--haystack", default=HAYSTACK_FILE)
    args = parser.parse_args()

    with open(Path(args.checkpoint) / "config.json") as config_file:
        context_length = json.load(config_file)["model_config"]["context_length"]
    model, tokenizer = load_checkpoint(args.checkpoint)
    haystack = np.memmap(args.haystack, dtype=np.uint16, mode="r")
    lengths = [int(part) for part in args.lengths.split(",")]
    depths = [float(part) for part in args.depths.split(",")]
    print(f"{args.checkpoint}: context length {context_length}, {args.trials} trials per cell", flush=True)

    total_right = total_runs = 0
    start_time = time.time()
    for length in lengths:
        if length > context_length:
            print(f"L={length:>6}: skipped (the model's context is {context_length})", flush=True)
            continue
        cells, right_in_length, runs_in_length = [], 0, 0
        for depth in depths:
            right = 0
            for trial in range(args.trials):
                rng = random.Random(f"{args.seed}-{length}-{depth}-{trial}")  # the same prompts for every model
                made = None
                while made is None:
                    made = make_prompt(tokenizer, haystack, length, depth, rng.randrange(10000, 99999), rng)
                right += answer_is_right(model, *made)[0]
                mx.clear_cache()
            cells.append(f"depth {depth:.1f}: {right}/{args.trials}")
            right_in_length += right
            runs_in_length += args.trials
        total_right += right_in_length
        total_runs += runs_in_length
        print(f"L={length:>6}: {100 * right_in_length / runs_in_length:3.0f}%   " + "   ".join(cells)
              + f"   ({time.time() - start_time:.0f}s)", flush=True)
    if total_runs:
        print(f"all: {100 * total_right / total_runs:.0f}% of {total_runs} prompts found the hidden value")


if __name__ == "__main__":
    main()
