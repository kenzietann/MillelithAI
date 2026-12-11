"""The evaluation of a long context is cut into pieces, the loss must be the average of the pieces"""
import numpy as np
import mlx.core as mx

from aether import evaluate
from aether.model import Nano2Model


class Probe:
    """Remembers the shape of every batch it sees"""
    def __init__(self):
        self.shapes = []

    def loss(self, inputs, targets):
        self.shapes.append(tuple(inputs.shape))
        assert inputs.shape == targets.shape
        return mx.array(1.5)


token_ids = np.arange(100_000, dtype=np.uint16)
probe = Probe()
value = evaluate.estimate_loss(probe, token_ids, batch_size=1, context_length=16384, num_batches=2)
assert probe.shapes == [(4, 4096), (4, 4096)], probe.shapes
assert abs(value - 1.5) < 1e-6

probe = Probe()
evaluate.estimate_loss(probe, token_ids, batch_size=4, context_length=2048, num_batches=1)
assert probe.shapes == [(4, 2048)], probe.shapes  # a short context is left alone
print("ok")
