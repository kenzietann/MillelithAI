import random

import mlx.core as mx
import numpy as np


def get_pair(token_ids, start, context_length):
    inputs = token_ids[start : start + context_length]
    targets = token_ids[start + 1 : start + 1 + context_length]
    return inputs, targets

def get_batch(token_ids, batch_size, context_length):
    max_start = len(token_ids) - context_length - 1

    if isinstance(token_ids, np.ndarray):  # includes memory-mapped files
        # read only the positions we need, one fancy-indexing step instead of a Python loop
        starts = np.array([random.randint(0, max_start) for _ in range(batch_size)])
        positions = starts[:, None] + np.arange(context_length)
        inputs = token_ids[positions].astype(np.int32)
        targets = token_ids[positions + 1].astype(np.int32)  # one position later
        return mx.array(inputs), mx.array(targets)

    batch_inputs = []
    batch_targets = []
    for _ in range(batch_size):
        start = random.randint(0, max_start)
        inputs, targets = get_pair(token_ids, start, context_length)
        batch_inputs.append(inputs)
        batch_targets.append(targets)
    return mx.array(batch_inputs), mx.array(batch_targets)