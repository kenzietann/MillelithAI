import json
import os
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_flatten, tree_unflatten

from aether.bpe import BPETokenizer
from aether.model import MODEL_CLASSES
from aether.tokenizer import CharTokenizer

WEIGHTS_FILE = "weights.safetensors"
TOKENIZER_FILE = "tokenizer.json"
LEGACY_VOCAB_FILE = "vocab.json"  # older checkpoints only stored the characters
CONFIG_FILE = "config.json"
TRAINING_STATE_FILE = "training_state.safetensors"  # the optimizer's memory, needed to resume
TRAINING_STATE_INFO_FILE = "training_state.json"  # which step we were at and with which settings


def tokenizer_from_dict(data):
    if data["type"] == "char":
        return CharTokenizer.from_dict(data)
    if data["type"] == "bpe":
        return BPETokenizer.from_dict(data)
    raise ValueError(f"Unknown tokenizer type: {data['type']}")


def _write_json(path, data, **dump_options):
    # write to a temporary file first and swap it in, so a crash in the middle of saving
    # never leaves a half-written file where the last good checkpoint used to be
    temporary_path = path.with_name(path.name + ".tmp")
    with open(temporary_path, "w") as json_file:
        json.dump(data, json_file, **dump_options)
    os.replace(temporary_path, path)


def save_checkpoint(model, tokenizer, checkpoint_dir, model_type, model_config):
    """Save everything needed to rebuild the model: weights, tokenizer, and its settings.

    model_config is the keyword arguments the model was built with, except vocab_size
    (that one comes from the tokenizer).
    """
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    temporary_weights = checkpoint_dir / "weights.tmp.safetensors"
    model.save_weights(str(temporary_weights))
    os.replace(temporary_weights, checkpoint_dir / WEIGHTS_FILE)

    _write_json(checkpoint_dir / TOKENIZER_FILE, tokenizer.to_dict())
    _write_json(
        checkpoint_dir / CONFIG_FILE,
        {"model_type": model_type, "model_config": model_config},
        indent=2,
    )


def load_checkpoint(checkpoint_dir):
    checkpoint_dir = Path(checkpoint_dir)

    if (checkpoint_dir / TOKENIZER_FILE).exists():
        with open(checkpoint_dir / TOKENIZER_FILE) as tokenizer_file:
            tokenizer = tokenizer_from_dict(json.load(tokenizer_file))
    else:
        with open(checkpoint_dir / LEGACY_VOCAB_FILE) as vocab_file:
            tokenizer = CharTokenizer.from_dict({"vocab": json.load(vocab_file)})

    with open(checkpoint_dir / CONFIG_FILE) as config_file:
        config = json.load(config_file)

    model_class = MODEL_CLASSES[config["model_type"]]
    model = model_class(tokenizer.vocab_size, **config["model_config"])
    model.load_weights(str(checkpoint_dir / WEIGHTS_FILE))
    return model, tokenizer


def save_training_state(optimizer, next_step, settings, checkpoint_dir):
    """Save what is needed to continue a training run later, next to the model checkpoint.

    The weights alone are not enough: AdamW keeps a running average for every single weight,
    and the learning rate schedule needs to know which step we are at.
    """
    checkpoint_dir = Path(checkpoint_dir)
    temporary_state = checkpoint_dir / "training_state.tmp.safetensors"
    mx.save_safetensors(str(temporary_state), dict(tree_flatten(optimizer.state)))
    os.replace(temporary_state, checkpoint_dir / TRAINING_STATE_FILE)
    _write_json(
        checkpoint_dir / TRAINING_STATE_INFO_FILE,
        {"next_step": next_step, "settings": settings},
        indent=2,
    )


def load_training_state(optimizer, model, checkpoint_dir):
    """Give the optimizer back its saved state. Returns (next_step, settings)."""
    checkpoint_dir = Path(checkpoint_dir)
    info_path = checkpoint_dir / TRAINING_STATE_INFO_FILE
    if not info_path.exists():
        raise FileNotFoundError(f"Nothing to resume in {checkpoint_dir} (no {TRAINING_STATE_INFO_FILE})")
    info = json.loads(info_path.read_text())
    saved = mx.load(str(checkpoint_dir / TRAINING_STATE_FILE))

    # the optimizer creates its state lazily on the first update and would then overwrite
    # ours with zeros, so let it build the (empty) state first and put the saved values after
    optimizer.init(model.trainable_parameters())
    optimizer.state = tree_unflatten(list(saved.items()))
    return info["next_step"], info["settings"]
