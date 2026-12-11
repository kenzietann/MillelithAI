"""The needle-in-a-haystack prompts have the right length, hide the needle at the right depth and the check runs"""
import json
import random

import numpy as np
import mlx.core as mx

from aether.checkpoint import tokenizer_from_dict
from aether.model import Nano2Model
from scripts.bench_long_context import answer_is_right, make_prompt

with open("checkpoints/aether-code-final/tokenizer.json") as tokenizer_file:
    tokenizer = tokenizer_from_dict(json.load(tokenizer_file))

haystack = np.random.default_rng(0).integers(0, 3000, size=200_000).astype(np.uint16)
rng = random.Random(1)

for length in (512, 2048, 4000):
    for depth in (0.1, 0.5, 0.9):
        made = None
        while made is None:
            made = make_prompt(tokenizer, haystack, length, depth, 48213, rng)
        prompt, answer = made
        assert len(prompt) + len(answer) == length, (length, len(prompt), len(answer))
        assert tokenizer.decode(answer).strip() == "48213", tokenizer.decode(answer)
        text_before_needle = tokenizer.decode(prompt)
        assert "SECRET_CODE: u32 = 48213" in text_before_needle
        assert text_before_needle.rstrip().endswith("has the value")
        position = text_before_needle.index("SECRET_CODE: u32 = 48213") / len(text_before_needle)
        assert abs(position - depth) < 0.12, (depth, position)  # tokens are not all the same number of characters

# the check itself runs and returns a bool and a number (a tiny random model is wrong, that is fine)
model = Nano2Model(tokenizer.vocab_size, context_length=512, embedding_size=32, num_heads=4, num_layers=2, num_kv_heads=2)
prompt, answer = make_prompt(tokenizer, haystack, 256, 0.5, 48213, rng)
right, log_prob = answer_is_right(model, prompt, answer)
assert right in (True, False) and log_prob < 0
print("ok")
