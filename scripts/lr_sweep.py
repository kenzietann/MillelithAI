import argparse
import random
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim

from aether.data import get_batch
from aether.dataprep import load_dataset
from aether.evaluate import estimate_loss
from aether.model import TransformerModel
from aether.schedule import make_learning_rate_schedule
from aether.train import (
    BATCH_SIZE,
    CONTEXT_LENGTH,
    DATA_DIR,
    EMBEDDING_SIZE,
    NUM_HEADS,
    NUM_LAYERS,
)

LEARNING_RATES = [1e-4, 3e-4, 1e-3, 3e-3]
STEPS_PER_RUN = 1500
WARMUP_STEPS = 100
SEED = 0


def run_one(
    learning_rate, vocab_size, train_ids, validation_ids, num_steps, model_settings, warmup_steps=WARMUP_STEPS
):
    # same seeds every run, so the only difference between runs is the learning rate
    # (mx seeds the model weights, random seeds which text get_batch picks)
    mx.random.seed(SEED)
    random.seed(SEED)
    model = TransformerModel(
        vocab_size,
        context_length=model_settings["context_length"],
        embedding_size=model_settings["embedding_size"],
        num_heads=model_settings["num_heads"],
        num_layers=model_settings["num_layers"],
    )
    # a short warmup, then the learning rate stays put: it is the peak value that is being compared.
    # The real training also warms up, without it large learning rates would look worse than they are.
    warmup_steps = min(warmup_steps, num_steps // 2)  # a very short run still needs steps left after warmup
    schedule = make_learning_rate_schedule(learning_rate, learning_rate, warmup_steps, num_steps)
    optimizer = optim.AdamW(learning_rate=schedule)
    loss_and_grad = nn.value_and_grad(model, model.loss)

    batch_size, context_length = model_settings["batch_size"], model_settings["context_length"]
    for _ in range(num_steps):
        inputs, targets = get_batch(train_ids, batch_size, context_length)
        _, grads = loss_and_grad(inputs, targets)
        optimizer.update(model, grads)
        mx.eval(model.parameters(), optimizer.state)

    return estimate_loss(model, validation_ids, batch_size, context_length, num_batches=20)


def main():
    parser = argparse.ArgumentParser(description="Compare learning rates with short training runs")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--learning-rates", type=float, nargs="+", default=LEARNING_RATES)
    parser.add_argument("--steps-per-run", type=int, default=STEPS_PER_RUN)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--context-length", type=int, default=CONTEXT_LENGTH)
    parser.add_argument("--embedding-size", type=int, default=EMBEDDING_SIZE)
    parser.add_argument("--num-heads", type=int, default=NUM_HEADS)
    parser.add_argument("--num-layers", type=int, default=NUM_LAYERS)
    args = parser.parse_args()

    model_settings = dict(
        batch_size=args.batch_size,
        context_length=args.context_length,
        embedding_size=args.embedding_size,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
    )
    train_ids, validation_ids, tokenizer, _ = load_dataset(args.data_dir)

    print(f"{args.steps_per_run} steps per run, {WARMUP_STEPS} warmup steps, model {model_settings}\n")
    for learning_rate in args.learning_rates:
        start_time = time.time()
        validation_loss = run_one(
            learning_rate, tokenizer.vocab_size, train_ids, validation_ids, args.steps_per_run, model_settings
        )
        elapsed = time.time() - start_time
        print(f"lr {learning_rate:<8} val loss {validation_loss:.3f}  ({elapsed:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
