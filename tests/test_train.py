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
from aether.train import PRESETS, accumulated_gradients, make_loss_and_grad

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

# --- bfloat16: close to the float32 gradients, and the weights stay float32 ---
bf16_loss, bf16_grads = make_loss_and_grad(model, mx.bfloat16)(inputs, targets)
assert abs(bf16_loss.item() - full_loss.item()) < 0.05
bf16 = dict(tree_flatten(bf16_grads))
for name, grad in tree_flatten(full_grads):
    assert bf16[name].dtype == mx.float32, name  # gradients arrive as float32, for the optimizer
    scale = mx.abs(grad).max().item() + 1e-6
    assert (mx.abs(bf16[name] - grad).max().item()) / scale < 0.1, name
assert all(weight.dtype == mx.float32 for _, weight in tree_flatten(model.parameters()))
print("bfloat16 training works")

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

    # --- keep training the finished model on other text, in bfloat16 ---
    # (text like the first, so the trained weights clearly help from the very first step)
    more_text = "\n\n".join(f"the quick brown fox number {i} jumps over the lazy dog." for i in range(400, 800))
    (Path(folder) / "more.txt").write_text(more_text)
    more_data = Path(folder) / "more_data"
    more_data.mkdir()
    (more_data / "tokenizer.json").write_text((data_dir / "tokenizer.json").read_text())  # what --tokenizer-from does
    prepare_dataset(Path(folder) / "more.txt", more_data, vocab_size=300, num_workers=1)
    next_dir = Path(folder) / "next"
    init_command = [part if part != str(data_dir) else str(more_data) for part in command]
    init_command[init_command.index(str(checkpoint_dir))] = str(next_dir)
    init_command += ["--init-from", str(checkpoint_dir), "--dtype", "bfloat16"]
    result = subprocess.run(init_command, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-2000:]
    assert f"starting from the weights in {checkpoint_dir}" in result.stdout and "final:" in result.stdout

    # step 0 runs with learning rate 0, so its loss is the loaded model's: far below a random
    # model's (about log 300 = 5.7)
    first_val = float(result.stdout.split("step 0: train ")[1].split("val ")[1].split()[0])
    assert first_val < 5.0, result.stdout
    trained, _ = load_checkpoint(next_dir)
    assert all(weight.dtype == mx.float32 for _, weight in tree_flatten(trained.parameters()))

    # the same folder twice would overwrite the model it starts from
    same = subprocess.run(command + ["--init-from", str(checkpoint_dir), "--overwrite"], capture_output=True, text=True)
    assert same.returncode != 0 and "must be different folders" in same.stderr

    # data tokenized with another tokenizer is refused
    other_data = Path(folder) / "other_data"
    prepare_dataset(Path(folder) / "more.txt", other_data, vocab_size=300, num_workers=1)
    other_command = [part if part != str(more_data) else str(other_data) for part in init_command]
    other_command[other_command.index(str(next_dir))] = str(Path(folder) / "other")
    refused = subprocess.run(other_command, capture_output=True, text=True)
    assert refused.returncode != 0 and "another tokenizer" in refused.stderr, refused.stderr[-500:]
print("continuing from a trained model works")
