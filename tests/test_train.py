import json
import subprocess
import sys
import tempfile
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from aether.checkpoint import load_checkpoint
from aether.dataprep import prepare_dataset
from aether.model import NanoModel
from aether.train import PRESETS, accumulated_gradients

# --- gradient accumulation: two half batches must give the same update as one full batch ---
mx.random.seed(0)
model = NanoModel(vocab_size=40, context_length=8, embedding_size=16, num_heads=2, num_layers=2)
loss_and_grad = nn.value_and_grad(model, model.loss)
inputs = mx.random.randint(0, 40, (6, 8))
targets = mx.random.randint(0, 40, (6, 8))

full_loss, full_grads = loss_and_grad(inputs, targets)
halves = [(inputs[:3], targets[:3]), (inputs[3:], targets[3:])]
accumulated_loss, accumulated_grads = accumulated_gradients(loss_and_grad, halves)

assert abs(full_loss.item() - accumulated_loss.item()) < 1e-5
accumulated = dict(tree_flatten(accumulated_grads))
for name, grad in tree_flatten(full_grads):
    assert mx.allclose(grad, accumulated[name], atol=1e-5), name
print("gradient accumulation works")

assert PRESETS["nano-1"]["model"] == "nano"

# --- a tiny end-to-end run of the real training script with the nano model ---
text = "\n\n".join(f"the quick brown fox number {i} jumps over the lazy dog." for i in range(400))
with tempfile.TemporaryDirectory() as folder:
    corpus = Path(folder) / "corpus.txt"
    corpus.write_text(text)
    data_dir = Path(folder) / "data"
    prepare_dataset(corpus, data_dir, vocab_size=300, special_tokens=["<|end|>"], num_workers=1)
    checkpoint_dir = Path(folder) / "checkpoint"
    command = [
        sys.executable, "-m", "aether.train",
        "--data-dir", str(data_dir), "--checkpoint-dir", str(checkpoint_dir),
        "--model", "nano", "--context-length", "16", "--embedding-size", "16",
        "--num-heads", "2", "--num-layers", "2", "--batch-size", "4", "--grad-accum-steps", "2",
        "--num-steps", "30", "--warmup-steps", "5", "--eval-every", "10", "--save-every", "1000",
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-2000:]
    assert "nano model" in result.stdout and "final:" in result.stdout, result.stdout

    config = json.loads((checkpoint_dir / "config.json").read_text())
    assert config["model_type"] == "nano"
    settings = json.loads((checkpoint_dir / "training_state.json").read_text())["settings"]
    assert settings["model"] == "nano" and settings["grad_accum_steps"] == 2
    loaded, tokenizer = load_checkpoint(checkpoint_dir)
    assert type(loaded) is NanoModel
    assert tokenizer.special_token_id("<|end|>") == 299  # the reserved token survives training
print("training a nano model end to end works")
