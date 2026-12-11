import random
import tempfile
from argparse import Namespace

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten

from aether.bpe import BPETokenizer
from aether.checkpoint import save_checkpoint, save_training_state
from aether.data import get_batch
from aether.model import TransformerModel
from aether.schedule import make_learning_rate_schedule
from aether.train import resume_training, training_settings

MODEL_CONFIG = dict(context_length=8, embedding_size=16, num_heads=2, num_layers=2)
SETTINGS = dict(
    model="transformer",
    grad_accum_steps=1,
    batch_size=4,
    context_length=8,
    num_steps=20,
    learning_rate=1e-2,
    min_learning_rate=1e-3,
    warmup_steps=5,
    embedding_size=16,
    num_heads=2,
    num_layers=2,
    num_kv_heads=None,  # nano2 only
    rope_scale=None,  # nano2 only
)
tokenizer = BPETokenizer.train("hello world " * 50, vocab_size=300)
data = np.random.default_rng(0).integers(0, 40, size=2000).astype(np.uint16)


def fresh_run():
    mx.random.seed(0)
    model = TransformerModel(tokenizer.vocab_size, **MODEL_CONFIG)
    schedule = make_learning_rate_schedule(1e-2, 1e-3, warmup_steps=5, total_steps=20)
    return model, optim.AdamW(learning_rate=schedule)


def train_steps(model, optimizer, first_step, last_step):
    loss_and_grad = nn.value_and_grad(model, model.loss)
    for step in range(first_step, last_step):
        random.seed(step)  # the same text for the same step, in every run
        inputs, targets = get_batch(data, 4, 8)
        _, grads = loss_and_grad(inputs, targets)
        optimizer.update(model, grads)
        mx.eval(model.parameters(), optimizer.state)


def largest_difference(model_a, model_b):
    weights_b = dict(tree_flatten(model_b.parameters()))
    return max(mx.abs(array - weights_b[name]).max().item() for name, array in tree_flatten(model_a.parameters()))


# a run that is never interrupted: 20 steps in one go
straight_model, straight_optimizer = fresh_run()
train_steps(straight_model, straight_optimizer, 0, 20)

with tempfile.TemporaryDirectory() as checkpoint_dir:
    # a run that is stopped after 10 steps and saved...
    first_model, first_optimizer = fresh_run()
    train_steps(first_model, first_optimizer, 0, 10)
    save_checkpoint(first_model, tokenizer, checkpoint_dir, "transformer", MODEL_CONFIG)
    save_training_state(first_optimizer, 10, SETTINGS, checkpoint_dir)

    # ...and continued later, in a completely fresh model and optimizer
    resumed_model, resumed_optimizer = fresh_run()
    resumed_model.update(TransformerModel(tokenizer.vocab_size, **MODEL_CONFIG).parameters())  # scramble first
    args = Namespace(checkpoint_dir=checkpoint_dir, **SETTINGS)
    next_step = resume_training(resumed_model, resumed_optimizer, args)
    assert next_step == 10
    train_steps(resumed_model, resumed_optimizer, next_step, 20)

    # the interrupted run ends up exactly where the uninterrupted one did
    assert largest_difference(straight_model, resumed_model) < 1e-5

    # the optimizer's memory matters: weights alone, with a fresh optimizer, give a different result
    weights_only_model, weights_only_optimizer = fresh_run()
    weights_only_model.load_weights(f"{checkpoint_dir}/weights.safetensors")
    train_steps(weights_only_model, weights_only_optimizer, 10, 20)
    assert largest_difference(straight_model, weights_only_model) > 1e-4

    # resuming with other settings is refused, it would not be the same training run
    changed = Namespace(checkpoint_dir=checkpoint_dir, **{**SETTINGS, "learning_rate": 5e-3})
    model, optimizer = fresh_run()
    try:
        resume_training(model, optimizer, changed)
        raise AssertionError("resume should have refused different settings")
    except ValueError as error:
        assert "learning_rate" in str(error)

    # a folder with no saved training state can't be resumed
    with tempfile.TemporaryDirectory() as empty_dir:
        try:
            resume_training(*fresh_run(), Namespace(checkpoint_dir=empty_dir, **SETTINGS))
            raise AssertionError("resume should have found nothing")
        except FileNotFoundError:
            pass

# training_settings lists exactly what a resume has to keep the same
assert set(training_settings(Namespace(**SETTINGS))) == set(SETTINGS)

print("resume works")
