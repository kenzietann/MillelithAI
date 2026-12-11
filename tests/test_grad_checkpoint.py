"""Gradient checkpointing must change memory and speed, never the result. Run: python -m tests.test_grad_checkpoint"""

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from aether.model import Nano2Model

mx.random.seed(0)
model = Nano2Model(vocab_size=64, context_length=32, embedding_size=32, num_heads=4, num_layers=3,
                   num_kv_heads=2, rope_base=500_000)
mx.eval(model.parameters())
inputs = mx.random.randint(0, 64, (2, 32))
targets = mx.random.randint(0, 64, (2, 32))


def loss_and_grads(flag):
    model.grad_checkpoint = flag
    loss, grads = nn.value_and_grad(model, lambda a, b: model.loss(a, b))(inputs, targets)
    mx.eval(loss, grads)
    return loss.item(), grads


loss_plain, grads_plain = loss_and_grads(False)
loss_checked, grads_checked = loss_and_grads(True)
difference = max(float(mx.abs(a - b).max()) for (_, a), (_, b) in zip(tree_flatten(grads_plain), tree_flatten(grads_checked)))
assert abs(loss_plain - loss_checked) < 1e-6 and difference < 1e-5, (loss_plain, loss_checked, difference)
print("gradient checkpointing gives the same gradients")
