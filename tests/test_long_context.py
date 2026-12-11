import json
import subprocess
import sys
import tempfile
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

from aether.checkpoint import load_checkpoint
from aether.dataprep import prepare_dataset
from aether.model import NANO_2_PILOT_CONFIG
from aether.train import parse_args

# --- squeezing the positions: position 4p at scale 0.25 looks like position p at scale 1 ---
rope_squeezed = nn.RoPE(8, base=500_000, scale=0.25)
rope_plain = nn.RoPE(8, base=500_000)
vector = mx.random.normal((1, 1, 1, 8))
assert mx.allclose(rope_squeezed(vector, offset=40), rope_plain(vector, offset=10), atol=1e-4)
assert not mx.allclose(rope_squeezed(vector, offset=40), rope_plain(vector, offset=40), atol=1e-4)
print("rope_scale 0.25 makes position 40 act like position 10")


# --- --preset with an explicit --context-length keeps the longer context, the rest from the preset ---
def parsed(*arguments):
    sys.argv = ["train", *arguments]
    return parse_args()


plain = parsed("--preset", "nano-2-pilot")
assert plain.context_length == NANO_2_PILOT_CONFIG["context_length"]
stretched = parsed("--preset", "nano-2-pilot", "--context-length", "4096", "--rope-scale", "0.25")
assert stretched.context_length == 4096 and stretched.rope_scale == 0.25
assert stretched.embedding_size == NANO_2_PILOT_CONFIG["embedding_size"]
assert stretched.num_layers == NANO_2_PILOT_CONFIG["num_layers"]
print("an explicit --context-length wins over the preset, everything else still comes from it")

# --- the two stages end to end: train at 16, continue the same weights at 64 ---
text = "\n\n".join(f"fn add{i}(a: i32, b: i32) -> i32 {{ a + b }}" for i in range(400))
SMALL = [
    "--model", "nano2", "--embedding-size", "32", "--num-heads", "4", "--num-kv-heads", "2",
    "--num-layers", "2", "--batch-size", "2", "--warmup-steps", "5", "--eval-every", "10",
    "--save-every", "1000", "--rope-base", "500000",
]


def train(data_dir, checkpoint_dir, *extra):
    command = [
        sys.executable, "-m", "aether.train", "--data-dir", str(data_dir),
        "--checkpoint-dir", str(checkpoint_dir), *SMALL, *extra,
    ]
    return subprocess.run(command, capture_output=True, text=True)


with tempfile.TemporaryDirectory() as folder:
    corpus = Path(folder) / "corpus.txt"
    corpus.write_text(text)
    data_dir = Path(folder) / "data"
    prepare_dataset(corpus, data_dir, vocab_size=300, num_workers=1)
    short, long = Path(folder) / "short", Path(folder) / "long"

    result = train(data_dir, short, "--context-length", "16", "--num-steps", "20")
    assert result.returncode == 0, result.stderr[-2000:]
    saved = json.loads((short / "config.json").read_text())["model_config"]
    assert "rope_scale" not in saved  # a normal run leaves older configs untouched

    result = train(
        data_dir, long, "--context-length", "64", "--rope-scale", "0.25", "--num-steps", "20",
        "--init-from", str(short),
    )
    assert result.returncode == 0, result.stderr[-2000:]
    assert "starting from the weights" in result.stdout, result.stdout
    config = json.loads((long / "config.json").read_text())["model_config"]
    assert config["context_length"] == 64 and config["rope_scale"] == 0.25
    loaded, _ = load_checkpoint(long)
    assert loaded.context_length == 64
    assert loaded.blocks[0].attention.rope.scale == 0.25  # survives save and load
    print("a model trained at 16 continues at 64 with squeezed positions")

    # a real mismatch (another width) is still refused, only the context settings may differ
    wider = Path(folder) / "wider"
    command = [
        sys.executable, "-m", "aether.train", "--data-dir", str(data_dir),
        "--checkpoint-dir", str(wider), "--model", "nano2", "--embedding-size", "64",
        "--num-heads", "4", "--num-kv-heads", "2", "--num-layers", "2", "--batch-size", "2",
        "--warmup-steps", "5", "--num-steps", "20", "--context-length", "64",
        "--rope-base", "500000", "--init-from", str(short),
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode != 0 and "different model" in (result.stdout + result.stderr)
    print("--init-from still refuses a different width")
