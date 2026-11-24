import argparse
import math
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map

from aether.checkpoint import (
    TRAINING_STATE_INFO_FILE,
    WEIGHTS_FILE,
    load_training_state,
    save_checkpoint,
    save_training_state,
)
from aether.data import get_batch
from aether.dataprep import load_dataset
from aether.evaluate import estimate_loss
from aether.model import MODEL_CLASSES, NANO_1_CONFIG
from aether.schedule import make_learning_rate_schedule

# defaults, every one of them can be overridden from the command line (see parse_args)
DATA_DIR = Path("data/processed/fineweb_edu_300mb_bpe4096")  # made by scripts/prepare_data.py
BATCH_SIZE = 32
CONTEXT_LENGTH = 64
NUM_STEPS = 40000  # about one pass over 300 MB of text (roughly 80 million tokens)
EVAL_EVERY = 5000
SAVE_EVERY = 5000
LEARNING_RATE = 3e-4
MIN_LEARNING_RATE = 3e-5
WARMUP_STEPS = 1000
EMBEDDING_SIZE = 256
NUM_HEADS = 8
NUM_LAYERS = 6
MODEL = "transformer"
GRAD_ACCUM_STEPS = 1

# --preset fills in the model and its size in one go
PRESETS = {
    "nano-1": dict(model="nano", **NANO_1_CONFIG),
}

# a resumed run must use the same values for these, otherwise it isn't the same training run
SETTINGS_THAT_MUST_MATCH = [
    "model",
    "grad_accum_steps",
    "batch_size",
    "context_length",
    "num_steps",
    "learning_rate",
    "min_learning_rate",
    "warmup_steps",
    "embedding_size",
    "num_heads",
    "num_layers",
]


def parse_args():
    parser = argparse.ArgumentParser(description="Train a transformer language model")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--model", choices=["transformer", "nano"], default=MODEL)
    parser.add_argument(
        "--preset",
        choices=sorted(PRESETS),
        default=None,
        help="set the model type and size at once (overrides --model, --context-length, "
        "--embedding-size, --num-heads and --num-layers)",
    )
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument(
        "--grad-accum-steps",
        type=int,
        default=GRAD_ACCUM_STEPS,
        help="add up the gradients of this many batches before each update: a big effective "
        "batch (batch-size times this) without the memory of one big batch",
    )
    parser.add_argument("--context-length", type=int, default=CONTEXT_LENGTH)
    parser.add_argument("--num-steps", type=int, default=NUM_STEPS)
    parser.add_argument("--eval-every", type=int, default=EVAL_EVERY)
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    parser.add_argument("--min-learning-rate", type=float, default=MIN_LEARNING_RATE)
    parser.add_argument("--warmup-steps", type=int, default=WARMUP_STEPS)
    parser.add_argument("--embedding-size", type=int, default=EMBEDDING_SIZE)
    parser.add_argument("--num-heads", type=int, default=NUM_HEADS)
    parser.add_argument("--num-layers", type=int, default=NUM_LAYERS)
    parser.add_argument(
        "--save-every",
        type=int,
        default=SAVE_EVERY,
        help="save a checkpoint (and what is needed to resume) every this many steps",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="continue from the last saved step in --checkpoint-dir instead of starting over",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="allow a fresh run to replace an earlier training run saved in --checkpoint-dir",
    )
    parser.add_argument(
        "--stop-after-steps",
        type=int,
        default=None,
        help="stop cleanly after this many steps in this session, to split a long run over "
        "several sessions (continue later with --resume)",
    )
    parser.add_argument(
        "--checkpoint-dir",
        default=None,
        help="where to save the model (default: a folder named after the model's settings)",
    )
    args = parser.parse_args()
    if args.preset is not None:
        for name, value in PRESETS[args.preset].items():
            setattr(args, name, value)
    if args.grad_accum_steps < 1:
        parser.error("--grad-accum-steps must be at least 1")
    if args.warmup_steps >= args.num_steps:
        parser.error(
            f"--warmup-steps ({args.warmup_steps}) must be smaller than --num-steps ({args.num_steps})"
        )
    return args


def training_settings(args):
    return {name: getattr(args, name) for name in SETTINGS_THAT_MUST_MATCH}


def resume_training(model, optimizer, args):
    """Load the last saved weights and optimizer state. Returns the step to continue from."""
    checkpoint_dir = Path(args.checkpoint_dir)
    next_step, saved_settings = load_training_state(optimizer, model, checkpoint_dir)
    model.load_weights(str(checkpoint_dir / WEIGHTS_FILE))

    current_settings = training_settings(args)
    changed = {
        name: (saved, current_settings[name])
        for name, saved in saved_settings.items()
        if saved != current_settings[name]
    }
    if changed:
        details = ", ".join(f"{name}: was {saved}, now {now}" for name, (saved, now) in changed.items())
        raise ValueError(f"Can't resume with different settings ({details})")
    return next_step


def accumulated_gradients(loss_and_grad, batches):
    """Average loss and gradients over several batches, as if they were one big batch.

    Each batch's graph is evaluated before the next one is built, so only one batch's worth
    of activations is in memory at a time.
    """
    total_loss = None
    total_grads = None
    for inputs, targets in batches:
        loss, grads = loss_and_grad(inputs, targets)
        if total_grads is None:
            total_loss, total_grads = loss, grads
        else:
            total_loss = total_loss + loss
            total_grads = tree_map(mx.add, total_grads, grads)
        mx.eval(total_loss, total_grads)
    num_batches = len(batches)
    return total_loss / num_batches, tree_map(lambda grad: grad / num_batches, total_grads)


def save_progress(model, tokenizer, optimizer, completed_steps, args, model_config):
    save_checkpoint(model, tokenizer, args.checkpoint_dir, args.model, model_config)
    save_training_state(optimizer, completed_steps, training_settings(args), args.checkpoint_dir)
    print(f"  saved after step {completed_steps} to {args.checkpoint_dir}", flush=True)


def main():
    args = parse_args()
    print(f"settings: {vars(args)}")

    # the token files stay on disk, get_batch reads only the positions it needs
    train_ids, validation_ids, tokenizer, meta = load_dataset(args.data_dir)
    chars_per_token = meta["validation_chars"] / meta["validation_tokens"]
    print(f"{len(train_ids) + len(validation_ids):,} tokens, vocab size {tokenizer.vocab_size}, "
          f"{chars_per_token:.2f} characters per token")

    if args.checkpoint_dir is None:
        # the name carries the settings, so different experiments never overwrite each other
        prefix = "" if args.model == "transformer" else f"{args.model}-"  # keeps old folder names
        args.checkpoint_dir = (
            f"checkpoints/{prefix}bpe{tokenizer.vocab_size}-d{args.embedding_size}"
            f"-l{args.num_layers}-c{args.context_length}"
        )

    existing_run = Path(args.checkpoint_dir) / TRAINING_STATE_INFO_FILE
    if existing_run.exists() and not args.resume and not args.overwrite:
        # a fresh run saves over the checkpoint after its first few thousand steps, which would
        # destroy days of training. Easy to do by accident (for instance a mistyped --resume).
        raise SystemExit(
            f"{args.checkpoint_dir} already holds a training run.\n"
            f"  to continue it: add --resume\n"
            f"  to start over and replace it: add --overwrite\n"
            f"  to keep it and train something else: use another --checkpoint-dir"
        )

    # one dict drives both building the model and the checkpoint, so they can't drift apart
    model_config = dict(
        context_length=args.context_length,
        embedding_size=args.embedding_size,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
    )
    model = MODEL_CLASSES[args.model](tokenizer.vocab_size, **model_config)
    num_parameters = sum(p.size for _, p in tree_flatten(model.parameters()))
    tokens_per_step = args.batch_size * args.grad_accum_steps * args.context_length
    print(f"{args.model} model, {num_parameters / 1e6:.2f}M parameters, "
          f"{tokens_per_step:,} tokens per step, {tokens_per_step * args.num_steps / 1e9:.2f}B tokens in total")

    learning_rate_schedule = make_learning_rate_schedule(
        args.learning_rate, args.min_learning_rate, args.warmup_steps, args.num_steps
    )
    optimizer = optim.AdamW(learning_rate=learning_rate_schedule)
    loss_and_grad = nn.value_and_grad(model, model.loss)

    start_step = 0
    if args.resume:
        start_step = resume_training(model, optimizer, args)
        print(f"resuming from step {start_step}")

    last_step = args.num_steps
    if args.stop_after_steps is not None:
        last_step = min(args.num_steps, start_step + args.stop_after_steps)

    # speed is measured per logging interval and counts only the training steps themselves
    # (not the evaluation), so a slow stretch shows up instead of being averaged away
    window_tokens = 0
    window_seconds = 0.0
    completed_steps = start_step
    try:
        for step in range(start_step, last_step):
            step_start = time.time()
            if args.grad_accum_steps == 1:
                inputs, targets = get_batch(train_ids, args.batch_size, args.context_length)
                _, grads = loss_and_grad(inputs, targets)
            else:
                batches = [
                    get_batch(train_ids, args.batch_size, args.context_length)
                    for _ in range(args.grad_accum_steps)
                ]
                _, grads = accumulated_gradients(loss_and_grad, batches)
            optimizer.update(model, grads)
            mx.eval(model.parameters(), optimizer.state)
            completed_steps = step + 1
            window_seconds += time.time() - step_start
            window_tokens += tokens_per_step

            if step % args.eval_every == 0:
                train_loss = estimate_loss(
                    model, train_ids, args.batch_size, args.context_length, num_batches=20
                )
                validation_loss = estimate_loss(
                    model, validation_ids, args.batch_size, args.context_length, num_batches=20
                )
                # loss is per token, but tokens differ between tokenizers. Bits per character
                # is comparable across all of them (lower is better).
                bits_per_character = validation_loss / chars_per_token / math.log(2)
                tokens_per_second = window_tokens / window_seconds
                window_tokens, window_seconds = 0, 0.0
                print(
                    f"step {step}: train {train_loss:.3f}, val {validation_loss:.3f} "
                    f"({bits_per_character:.3f} bits/char), "
                    f"lr {optimizer.learning_rate.item():.1e}, {tokens_per_second:,.0f} tokens/s",
                    flush=True,
                )

            if completed_steps % args.save_every == 0 and completed_steps < last_step:
                save_progress(model, tokenizer, optimizer, completed_steps, args, model_config)
    except KeyboardInterrupt:
        # Ctrl+C: keep what has been trained so far instead of throwing it away
        print("\ninterrupted, saving progress...")
        mx.eval(model.parameters(), optimizer.state)
        save_progress(model, tokenizer, optimizer, completed_steps, args, model_config)
        print("continue later with the same command plus --resume")
        return

    if completed_steps < args.num_steps:
        save_progress(model, tokenizer, optimizer, completed_steps, args, model_config)
        print(f"stopped at step {completed_steps} of {args.num_steps}, continue with --resume")
        return

    # the loop only logs every eval_every steps, so measure the finished model once more,
    # with more batches than usual to keep the number steady
    final_train_loss = estimate_loss(
        model, train_ids, args.batch_size, args.context_length, num_batches=100
    )
    final_validation_loss = estimate_loss(
        model, validation_ids, args.batch_size, args.context_length, num_batches=100
    )
    final_bits_per_character = final_validation_loss / chars_per_token / math.log(2)
    print(
        f"final: train {final_train_loss:.3f}, val {final_validation_loss:.3f} "
        f"({final_bits_per_character:.3f} bits/char)"
    )

    save_progress(model, tokenizer, optimizer, completed_steps, args, model_config)

    start = mx.array([tokenizer.encode("The ")])
    generated = model.generate(start, max_new_tokens=100)
    print(tokenizer.decode(generated[0].tolist()))


if __name__ == "__main__":
    main()
