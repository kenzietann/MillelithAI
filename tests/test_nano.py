import tempfile

import mlx.core as mx
from mlx.utils import tree_flatten

from aether.attention import FusedMultiHeadAttention
from aether.bpe import BPETokenizer
from aether.checkpoint import load_checkpoint, save_checkpoint
from aether.model import NANO_1_CONFIG, NanoModel, penalize_repeats, sample_next_token
from aether.transformer import NanoBlock


def count_parameters(model):
    return sum(p.size for _, p in tree_flatten(model.parameters()))


# the fused attention must keep the shape and must not look into the future
attention = FusedMultiHeadAttention(embedding_size=32, num_heads=4)
embeddings = mx.random.normal((2, 6, 32))
output = attention(embeddings)
assert output.shape == (2, 6, 32)
changed = mx.array(embeddings)
changed[:, -1, :] = changed[:, -1, :] + 1.0
assert mx.allclose(output[:, :-1, :], attention(changed)[:, :-1, :], atol=1e-5)
print("fused attention works and is causal")

# it has to give the same answer as the plain formula written out by hand
batch_size, context_length, embedding_size, num_heads = 2, 5, 32, 4
head_size = embedding_size // num_heads
packed = attention.query_key_value(embeddings[:, :context_length])
packed = packed.reshape(batch_size, context_length, 3, num_heads, head_size)
queries, keys, values = (packed[:, :, i].transpose(0, 2, 1, 3) for i in range(3))
scores = (queries @ keys.transpose(0, 1, 3, 2)) * head_size**-0.5
allowed = mx.tril(mx.ones((context_length, context_length))) > 0
weights = mx.softmax(mx.where(allowed, scores, -1e9), axis=-1)
by_hand = (weights @ values).transpose(0, 2, 1, 3).reshape(batch_size, context_length, embedding_size)
by_hand = attention.output_projection(by_hand)
assert mx.allclose(by_hand, attention(embeddings[:, :context_length]), atol=1e-4)
print("fused attention matches the formula")

assert NanoBlock(embedding_size=32, num_heads=4)(embeddings).shape == (2, 6, 32)

# the whole model: shapes, causality, and the tied output layer
vocab_size = 50
model = NanoModel(vocab_size, context_length=16, embedding_size=32, num_heads=4, num_layers=2)
token_ids = mx.random.randint(0, vocab_size, (2, 16))
assert model(token_ids).shape == (2, 16, vocab_size)
changed_ids = mx.array(token_ids)
changed_ids[:, -1] = (token_ids[:, -1] + 1) % vocab_size
assert mx.allclose(model(token_ids)[:, :-1, :], model(changed_ids)[:, :-1, :], atol=1e-5)

names = [name for name, _ in tree_flatten(model.parameters())]
assert not any(name.startswith("output_layer") for name in names), "output layer should be tied"
untied = 32 * vocab_size  # what a separate output layer would have added
two_layers_by_hand = (
    vocab_size * 32  # token embedding (also the output)
    + 16 * 32  # position embedding
    + 2 * (3 * 32 * 32 + 32 * 32 + 8 * 32 * 32 + 5 * 32 + 4 * 32)  # attention, feed-forward, norms, biases
    + 2 * 32  # final norm
)
assert count_parameters(model) == two_layers_by_hand, (count_parameters(model), two_layers_by_hand)
print("nano model works, output layer is tied, untied would have added", untied)

# an untrained model guesses randomly, so its loss is close to ln(vocab_size)
inputs = mx.random.randint(0, vocab_size, (4, 16))
targets = mx.random.randint(0, vocab_size, (4, 16))
assert abs(model.loss(inputs, targets).item() - 3.9) < 1.0  # ln(50) is about 3.9
print("loss works")

# generating past the context window must still work
generated = model.generate(mx.array([[1, 2, 3]]), max_new_tokens=20)
assert generated.shape == (1, 23)

# sampling: temperature 0 is deterministic, top_k 1 is the same as taking the best token
scores = mx.array([[0.1, 2.0, 0.5, 1.0]])
assert sample_next_token(scores, temperature=0).item() == 1
for _ in range(10):
    assert sample_next_token(scores, temperature=1.0, top_k=1).item() == 1
picked = {sample_next_token(scores, temperature=5.0, top_k=2).item() for _ in range(60)}
assert picked <= {1, 3}, picked  # only the two best tokens (scores 2.0 and 1.0) are allowed
assert sample_next_token(scores, top_k=100).shape == (1, 1)  # k larger than the vocabulary is fine
print("sampling works")

# save and load: weights, tokenizer and the (tied) model must come back identical
corpus = "hello world, hello there. the world says hello to the world."
tokenizer = BPETokenizer.train(corpus * 4, vocab_size=280)
config = dict(context_length=8, embedding_size=16, num_heads=2, num_layers=2)
small = NanoModel(tokenizer.vocab_size, **config)
prompt = mx.array([tokenizer.encode("hello")])
with tempfile.TemporaryDirectory() as checkpoint_dir:
    save_checkpoint(small, tokenizer, checkpoint_dir, "nano", config)
    loaded, _ = load_checkpoint(checkpoint_dir)
assert type(loaded) is NanoModel
assert mx.allclose(small(prompt), loaded(prompt), atol=1e-6)
print("checkpoint round trip works")

# the first real model should land at about 100M parameters with a 16384-token vocabulary
nano_1 = NanoModel(16384, **NANO_1_CONFIG)
total = count_parameters(nano_1)
print(f"Aether Nano 1: {total / 1e6:.1f}M parameters")
assert 95e6 < total < 102e6

# --- repetition penalty: tokens already written get less likely, nothing else changes ---
scores = mx.array([[2.0, 1.9, -1.0, 0.5]])
seen = mx.array([[0, 2, 0]])  # token 0 twice, token 2 once
penalized = penalize_repeats(mx.array(scores), seen, 2.0)
assert mx.allclose(penalized, mx.array([[1.0, 1.9, -2.0, 0.5]])).item(), penalized.tolist()  # positive halved, negative doubled
assert sample_next_token(mx.array(scores), temperature=0).item() == 0
assert sample_next_token(mx.array(scores), temperature=0, recent_ids=seen, repetition_penalty=2.0).item() == 1
assert sample_next_token(mx.array(scores), temperature=0, recent_ids=seen, repetition_penalty=1.0).item() == 0  # 1 is off
looping = NanoModel(vocab_size=50, **{**NANO_1_CONFIG, "embedding_size": 32, "num_heads": 2, "num_layers": 1})
out = looping.generate(mx.array([[1, 2, 3]]), 10, temperature=0, repetition_penalty=1.5)
assert out.shape == (1, 13)
print("the repetition penalty lowers the odds of repeated tokens")
