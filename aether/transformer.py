import mlx.nn as nn

from aether.attention import FusedMultiHeadAttention, GroupedQueryAttention, MultiHeadAttention


class FeedForward(nn.Module):
    """A small two-layer network applied to every token on its own."""

    def __init__(self, embedding_size):
        super().__init__()
        self.expand = nn.Linear(embedding_size, 4 * embedding_size)
        self.project = nn.Linear(4 * embedding_size, embedding_size)

    def __call__(self, embeddings):
        return self.project(nn.gelu(self.expand(embeddings)))

class TransformerBlock(nn.Module):
    """Attention (tokens talk to each other), then feed-forward (each token thinks alone)."""

    def __init__(self, embedding_size, num_heads):
        super().__init__()
        self.attention_norm = nn.LayerNorm(embedding_size)
        self.attention = MultiHeadAttention(embedding_size, num_heads)
        self.feed_forward_norm = nn.LayerNorm(embedding_size)
        self.feed_forward = FeedForward(embedding_size)

    def __call__(self, embeddings):
        embeddings = embeddings + self.attention(self.attention_norm(embeddings))
        embeddings = embeddings + self.feed_forward(self.feed_forward_norm(embeddings))
        return embeddings


class NanoBlock(nn.Module):
    """Same recipe as TransformerBlock, with the fast fused attention."""

    def __init__(self, embedding_size, num_heads):
        super().__init__()
        self.attention_norm = nn.LayerNorm(embedding_size)
        self.attention = FusedMultiHeadAttention(embedding_size, num_heads)
        self.feed_forward_norm = nn.LayerNorm(embedding_size)
        self.feed_forward = FeedForward(embedding_size)

    def __call__(self, embeddings):
        embeddings = embeddings + self.attention(self.attention_norm(embeddings))
        embeddings = embeddings + self.feed_forward(self.feed_forward_norm(embeddings))
        return embeddings


def swiglu_hidden_size(embedding_size, multiple=64):
    """8/3 of the embedding size, rounded up to a multiple of 64 (fast on GPUs).

    SwiGLU has three weight matrices instead of two, so a hidden size of 8/3 instead of 4 times
    the embedding size keeps the parameter count about the same as the old feed-forward.
    """
    hidden = int(8 * embedding_size / 3)
    return (hidden + multiple - 1) // multiple * multiple


class SwiGLU(nn.Module):
    """The feed-forward of Aether Nano 2: one branch decides how much of the other gets through.

    gate and up both read the token. silu(gate) works like a soft switch per hidden unit, and it
    multiplies up. Models with this gate learn a bit better than with a plain GELU layer of the
    same size, which is why most current language models use it.
    """

    def __init__(self, embedding_size):
        super().__init__()
        hidden_size = swiglu_hidden_size(embedding_size)
        self.gate = nn.Linear(embedding_size, hidden_size, bias=False)
        self.up = nn.Linear(embedding_size, hidden_size, bias=False)
        self.down = nn.Linear(hidden_size, embedding_size, bias=False)

    def __call__(self, embeddings):
        return self.down(nn.silu(self.gate(embeddings)) * self.up(embeddings))


class Nano2Block(nn.Module):
    """The NanoBlock recipe with RMSNorm, rotary grouped-query attention and SwiGLU.

    RMSNorm only rescales each token's numbers to a steady size; it skips LayerNorm's step of
    subtracting the mean. Cheaper, and in practice just as good.
    """

    def __init__(self, embedding_size, num_heads, num_kv_heads, rope_base=10_000, rope_scale=1.0):
        super().__init__()
        self.attention_norm = nn.RMSNorm(embedding_size)
        self.attention = GroupedQueryAttention(embedding_size, num_heads, num_kv_heads, rope_base, rope_scale)
        self.feed_forward_norm = nn.RMSNorm(embedding_size)
        self.feed_forward = SwiGLU(embedding_size)

    def __call__(self, embeddings):
        embeddings = embeddings + self.attention(self.attention_norm(embeddings))
        embeddings = embeddings + self.feed_forward(self.feed_forward_norm(embeddings))
        return embeddings
