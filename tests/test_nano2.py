import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten

from aether.attention import GroupedQueryAttention
from aether.bpe import BPETokenizer
from aether.checkpoint import load_checkpoint, save_checkpoint
from aether.dataprep import prepare_dataset
from aether.model import NANO_2_CONFIG, NANO_2_PILOT_CONFIG, Nano2Model
from aether.train import make_loss_and_grad
from aether.transformer import SwiGLU, swiglu_hidden_size


def count_parameters(model):
    return sum(p.size for _, p in tree_flatten(model.parameters()))


mx.random.seed(0)

# --- grouped-query attention: causal, and the same as the formula written out by hand ---
attention = GroupedQueryAttention(embedding_size=32, num_heads=4, num_kv_heads=2)
embeddings = mx.random.normal((2, 6, 32))
output = attention(embeddings)
assert output.shape == (2, 6, 32)
changed = mx.array(embeddings)
changed[:, -1, :] = changed[:, -1, :] + 1.0
assert mx.allclose(output[:, :-1, :], attention(changed)[:, :-1, :], atol=1e-5)

batch_size, context_length, num_heads, num_kv_heads, head_size = 2, 6, 4, 2, 8
queries = attention.queries(embeddings).reshape(batch_size, context_length, num_heads, head_size).transpose(0, 2, 1, 3)
packed = attention.keys_values(embeddings).reshape(batch_size, context_length, 2, num_kv_heads, head_size)
keys, values = (packed[:, :, i].transpose(0, 2, 1, 3) for i in range(2))
queries, keys = attention.rope(queries), attention.rope(keys)
# query heads 0 and 1 share key/value head 0, heads 2 and 3 share head 1
keys, values = mx.repeat(keys, 2, axis=1), mx.repeat(values, 2, axis=1)
scores = (queries @ keys.transpose(0, 1, 3, 2)) * head_size**-0.5
allowed = mx.tril(mx.ones((context_length, context_length))) > 0
weights = mx.softmax(mx.where(allowed, scores, -1e9), axis=-1)
by_hand = (weights @ values).transpose(0, 2, 1, 3).reshape(batch_size, context_length, 32)
assert mx.allclose(attention.output_projection(by_hand), output, atol=1e-4)
print("grouped-query attention works, is causal and matches the formula")

# --- RoPE: the score between two tokens depends only on how far apart they are ---
rope = nn.RoPE(8)
query, key = mx.random.normal((1, 1, 8)), mx.random.normal((1, 1, 8))
def score(query_position, key_position):
    return (rope(query, offset=query_position) * rope(key, offset=key_position)).sum().item()
assert abs(score(7, 3) - score(107, 103)) < 1e-3  # 4 apart both times
assert abs(score(7, 3) - score(7, 6)) > 1e-3  # a different distance gives a different score
print("rotary positions are relative")

# --- SwiGLU keeps the size of the old 4x feed-forward ---
assert swiglu_hidden_size(1280) == 3456 and swiglu_hidden_size(512) == 1408
swiglu = SwiGLU(1280)
assert abs(count_parameters(swiglu) - 2 * 1280 * 4 * 1280) / (2 * 1280 * 4 * 1280) < 0.02
print("SwiGLU has the size of the old feed-forward")

# --- the full model ---
vocab_size = 300
model = Nano2Model(vocab_size, context_length=16, embedding_size=32, num_heads=4, num_layers=2, num_kv_heads=2)
token_ids = mx.random.randint(0, vocab_size, (3, 16))
logits = model(token_ids)
assert logits.shape == (3, 16, vocab_size)
later_changed = mx.array(token_ids)
later_changed[:, 10:] = (later_changed[:, 10:] + 1) % vocab_size
assert mx.allclose(logits[:, :10], model(later_changed)[:, :10], atol=1e-5)  # never looks ahead
# small starting weights: the first guesses are close to uniform, so the loss starts near log(vocab)
first_loss = model.loss(token_ids, mx.random.randint(0, vocab_size, (3, 16))).item()
assert abs(first_loss - math.log(vocab_size)) < 0.3, first_loss
assert "position_embedding" not in dict(tree_flatten(model.parameters()))
# it can read longer text than it was built for, because there is no position table
assert model(mx.random.randint(0, vocab_size, (1, 40))).shape == (1, 40, vocab_size)
print("Nano 2 model works, is causal and starts at log(vocab)")

# the real sizes (counted without running them)
assert 480e6 < count_parameters(Nano2Model(32768, **NANO_2_CONFIG)) < 500e6
assert 35e6 < count_parameters(Nano2Model(32768, **NANO_2_PILOT_CONFIG)) < 45e6
assert NANO_2_CONFIG["rope_base"] == NANO_2_PILOT_CONFIG["rope_base"] == 500_000
assert Nano2Model(300, **NANO_2_PILOT_CONFIG).blocks[0].attention.rope.base == 500_000
print("Nano 2 is about 490M parameters, the pilot about 39M, both with rope_base 500k")

# --- it learns: a tiny model memorizes a repeating pattern, also in bfloat16 ---
pattern = mx.array([[5, 9, 2, 7, 1, 8, 3, 6] * 4])
inputs, targets = pattern[:, :-1], pattern[:, 1:]
for dtype in (mx.float32, mx.bfloat16):
    mx.random.seed(1)
    model = Nano2Model(vocab_size, context_length=32, embedding_size=32, num_heads=4, num_layers=2, num_kv_heads=1)
    optimizer = optim.AdamW(learning_rate=3e-3)
    loss_and_grad = make_loss_and_grad(model, dtype)
    for _ in range(150):
        loss, grads = loss_and_grad(inputs, targets)
        optimizer.update(model, grads)
        mx.eval(model.parameters(), optimizer.state)
    assert loss.item() < 0.5, (dtype, loss.item())
print("Nano 2 learns, in float32 and bfloat16")

# --- checkpoints keep the key/value head count ---
tokenizer = BPETokenizer.train("int main(void) { return 0; } " * 50, vocab_size=300)
with tempfile.TemporaryDirectory() as folder:
    config = dict(context_length=16, embedding_size=32, num_heads=4, num_layers=2, num_kv_heads=2)
    model = Nano2Model(tokenizer.vocab_size, **config)
    save_checkpoint(model, tokenizer, folder, "nano2", config)
    loaded, _ = load_checkpoint(folder)
    assert type(loaded) is Nano2Model
    assert mx.allclose(model(token_ids % tokenizer.vocab_size), loaded(token_ids % tokenizer.vocab_size))
print("Nano 2 checkpoints save and load")

# --- the real training script with --model nano2 ---
text = "\n\n".join(f"fn add{i}(a: i32, b: i32) -> i32 {{ a + b }}" for i in range(400))
with tempfile.TemporaryDirectory() as folder:
    corpus = Path(folder) / "corpus.txt"
    corpus.write_text(text)
    data_dir = Path(folder) / "data"
    prepare_dataset(corpus, data_dir, vocab_size=300, num_workers=1)
    checkpoint_dir = Path(folder) / "checkpoint"
    command = [
        sys.executable, "-m", "aether.train",
        "--data-dir", str(data_dir), "--checkpoint-dir", str(checkpoint_dir),
        "--model", "nano2", "--context-length", "16", "--embedding-size", "32",
        "--num-heads", "4", "--num-kv-heads", "2", "--num-layers", "2", "--batch-size", "4",
        "--num-steps", "30", "--warmup-steps", "5", "--eval-every", "10", "--save-every", "1000",
        "--dtype", "bfloat16", "--rope-base", "500000",
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-2000:]
    assert "nano2 model" in result.stdout and "final:" in result.stdout, result.stdout
    config = json.loads((checkpoint_dir / "config.json").read_text())
    assert config["model_type"] == "nano2" and config["model_config"]["num_kv_heads"] == 2
    assert config["model_config"]["rope_base"] == 500_000
    loaded, _ = load_checkpoint(checkpoint_dir)
    assert loaded.blocks[0].attention.rope.base == 500_000  # the setting survives save and load
print("training a Nano 2 model end to end works")
