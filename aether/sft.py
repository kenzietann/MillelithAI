"""Chat fine-tuning (SFT, supervised fine-tuning): teach a pretrained model to answer.

Pretraining taught the model to continue any text. Here it reads whole conversations and is
graded only on the assistant's replies, so it learns the turn-taking format and to stop
with <|end|> when its answer is done.

    python -m aether.sft --checkpoint checkpoints/nano-bpe16384-d768-l12-c1024
"""

import argparse
import json
import math
import random
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim

from aether.chat_format import END_TOKEN, encode_conversation
from aether.checkpoint import CONFIG_FILE, load_checkpoint, save_checkpoint
from aether.schedule import make_learning_rate_schedule

DATA_PATH = Path("data/raw/chat_smoltalk.jsonl")  # made by scripts/download_chat_data.py
BATCH_SIZE = 16
EPOCHS = 2
LEARNING_RATE = 5e-5  # much smaller than pretraining: adjust the model, don't wipe what it knows
MIN_LEARNING_RATE = 5e-6
WARMUP_STEPS = 100
VALIDATION_FRACTION = 0.02
EVAL_EVERY = 500
SEED = 0


def load_conversations(path):
    with open(path, encoding="utf-8") as jsonl_file:
        return [json.loads(line)["messages"] for line in jsonl_file if line.strip()]


def build_examples(tokenizer, conversations, context_length):
    """Turn conversations into (token_ids, loss_mask) pairs that fit the model.

    A training example needs context_length + 1 tokens: the inputs are all but the last,
    the targets all but the first. Too long ones are dropped rather than cut, since a reply
    cut in half would teach the model to stop mid-sentence.
    """
    examples = []
    too_long = 0
    for messages in conversations:
        token_ids, loss_mask = encode_conversation(tokenizer, messages)
        if len(token_ids) > context_length + 1:
            too_long += 1
            continue
        if sum(loss_mask) == 0:
            continue  # no assistant reply, nothing to learn
        examples.append((token_ids, loss_mask))
    return examples, too_long


def make_batch(examples, pad_id):
    """Pad a list of examples to the same length: (inputs, targets, mask) arrays.

    Padding never counts towards the loss (its mask is 0), and the causal mask means real
    tokens never look at the padding after them, so the pad token itself doesn't matter.
    """
    length = max(len(token_ids) for token_ids, _ in examples) - 1
    inputs, targets, masks = [], [], []
    for token_ids, loss_mask in examples:
        padding = length + 1 - len(token_ids)
        token_ids = token_ids + [pad_id] * padding
        loss_mask = loss_mask + [0] * padding
        inputs.append(token_ids[:-1])
        targets.append(token_ids[1:])
        masks.append(loss_mask[1:])  # the mask belongs to the token being predicted
    return mx.array(inputs), mx.array(targets), mx.array(masks, dtype=mx.float32)


def masked_loss(model, inputs, targets, mask):
    """Average cross-entropy over the tokens the mask selects, ignoring everything else."""
    logits = model(inputs)
    per_token = nn.losses.cross_entropy(logits, targets, reduction="none")
    return (per_token * mask).sum() / mx.maximum(mask.sum(), 1)


def iterate_batches(examples, batch_size, shuffle):
    order = list(range(len(examples)))
    if shuffle:
        random.shuffle(order)
    for start in range(0, len(order), batch_size):
        yield [examples[index] for index in order[start : start + batch_size]]


def evaluate(model, examples, batch_size, pad_id):
    """Loss over all held-out examples, weighted by how many reply tokens each batch has."""
    total_loss = 0.0
    total_tokens = 0.0
    for batch in iterate_batches(examples, batch_size, shuffle=False):
        inputs, targets, mask = make_batch(batch, pad_id)
        tokens = mask.sum().item()
        total_loss += masked_loss(model, inputs, targets, mask).item() * tokens
        total_tokens += tokens
    return total_loss / max(total_tokens, 1)


def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune a pretrained model to chat")
    parser.add_argument("--checkpoint", required=True, help="the pretrained model to start from")
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--output-dir", default=None, help="default: the checkpoint folder plus -chat")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    parser.add_argument("--min-learning-rate", type=float, default=MIN_LEARNING_RATE)
    parser.add_argument("--warmup-steps", type=int, default=WARMUP_STEPS)
    parser.add_argument("--eval-every", type=int, default=EVAL_EVERY)
    parser.add_argument("--limit", type=int, default=None, help="use only this many conversations (for a quick try)")
    return parser.parse_args()


def main():
    args = parse_args()
    random.seed(SEED)
    mx.random.seed(SEED)

    model, tokenizer = load_checkpoint(args.checkpoint)
    config = json.loads((Path(args.checkpoint) / CONFIG_FILE).read_text())
    try:
        pad_id = tokenizer.special_token_id(END_TOKEN)
    except (KeyError, AttributeError):
        raise SystemExit(
            "This model's tokenizer has no chat tokens. Prepare the pretraining data with "
            "`python -m scripts.prepare_data --chat-tokens ...` and pretrain on that."
        )
    output_dir = args.output_dir or str(Path(args.checkpoint)) + "-chat"

    conversations = load_conversations(args.data)
    random.shuffle(conversations)
    if args.limit is not None:
        conversations = conversations[: args.limit]
    examples, too_long = build_examples(tokenizer, conversations, model.context_length)
    num_validation = max(1, int(len(examples) * VALIDATION_FRACTION))
    validation_examples, train_examples = examples[:num_validation], examples[num_validation:]
    print(f"{len(train_examples):,} training and {len(validation_examples):,} validation conversations "
          f"({too_long:,} dropped for being longer than {model.context_length} tokens)")

    steps_per_epoch = math.ceil(len(train_examples) / args.batch_size)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = min(args.warmup_steps, max(1, total_steps // 10))
    schedule = make_learning_rate_schedule(args.learning_rate, args.min_learning_rate, warmup_steps, total_steps)
    optimizer = optim.AdamW(learning_rate=schedule)
    loss_and_grad = nn.value_and_grad(model, masked_loss)

    print(f"validation loss before fine-tuning: {evaluate(model, validation_examples, args.batch_size, pad_id):.3f}")
    step = 0
    start_time = time.time()
    try:
        for epoch in range(args.epochs):
            for batch in iterate_batches(train_examples, args.batch_size, shuffle=True):
                inputs, targets, mask = make_batch(batch, pad_id)
                loss, grads = loss_and_grad(model, inputs, targets, mask)
                optimizer.update(model, grads)
                mx.eval(model.parameters(), optimizer.state)
                step += 1
                if step % args.eval_every == 0 or step == total_steps:
                    validation_loss = evaluate(model, validation_examples, args.batch_size, pad_id)
                    print(f"epoch {epoch + 1}, step {step}/{total_steps}: train {loss.item():.3f}, "
                          f"val {validation_loss:.3f}, {time.time() - start_time:.0f}s", flush=True)
    except KeyboardInterrupt:
        print("\ninterrupted, saving what has been fine-tuned so far...")

    save_checkpoint(model, tokenizer, output_dir, config["model_type"], config["model_config"])
    print(f"saved the chat model to {output_dir}")
    print(f"talk to it: python -m aether.chat --checkpoint {output_dir}")


if __name__ == "__main__":
    main()
