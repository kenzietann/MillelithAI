import math

import mlx.core as mx
import mlx.nn as nn


class SelfAttentionHead(nn.Module):
    """One causal self-attention head: each token looks at the tokens before it."""

    def __init__(self, embedding_size, head_size):
        super().__init__()
        self.head_size = head_size
        self.query = nn.Linear(embedding_size, head_size, bias=False)
        self.key = nn.Linear(embedding_size, head_size, bias=False)
        self.value = nn.Linear(embedding_size, head_size, bias=False)

    def __call__(self, embeddings):
        # embeddings: (batch, context, embedding_size)
        context_length = embeddings.shape[1]

        queries = self.query(embeddings)
        keys = self.key(embeddings)
        values = self.value(embeddings)

        # how well does every query match every key: (batch, context, context)
        scores = (queries @ keys.transpose(0, 2, 1)) / math.sqrt(self.head_size)

        # causal mask: a token may only look at itself and earlier tokens
        allowed = mx.tril(mx.ones((context_length, context_length))) > 0
        scores = mx.where(allowed, scores, -1e9)

        attention_weights = mx.softmax(scores, axis=-1)
        return attention_weights @ values


class MultiHeadAttention(nn.Module):
    """Several attention heads in parallel, each free to look for a different pattern."""

    def __init__(self, embedding_size, num_heads):
        super().__init__()
        assert embedding_size % num_heads == 0, "embedding_size must divide evenly by num_heads"
        head_size = embedding_size // num_heads
        self.heads = [SelfAttentionHead(embedding_size, head_size) for _ in range(num_heads)]
        self.output_projection = nn.Linear(embedding_size, embedding_size)

    def __call__(self, embeddings):
        head_outputs = [head(embeddings) for head in self.heads]
        combined = mx.concatenate(head_outputs, axis=-1)
        return self.output_projection(combined)


class FusedMultiHeadAttention(nn.Module):
    """The same idea as MultiHeadAttention, but all heads are computed in one go.

    One big matrix makes the queries, keys and values for every head at once, and MLX's
    built-in attention kernel does the scores, the causal mask and the softmax. Much faster
    than looping over heads, which is what makes a ~100M model practical on one laptop.
    """

    def __init__(self, embedding_size, num_heads):
        super().__init__()
        assert embedding_size % num_heads == 0, "embedding_size must divide evenly by num_heads"
        self.num_heads = num_heads
        self.head_size = embedding_size // num_heads
        self.query_key_value = nn.Linear(embedding_size, 3 * embedding_size, bias=False)
        self.output_projection = nn.Linear(embedding_size, embedding_size, bias=False)

    def __call__(self, embeddings):
        # embeddings: (batch, context, embedding_size)
        batch_size, context_length, embedding_size = embeddings.shape

        # (batch, context, 3, heads, head_size), then split the 3 and move heads next to batch
        packed = self.query_key_value(embeddings)
        packed = packed.reshape(batch_size, context_length, 3, self.num_heads, self.head_size)
        queries, keys, values = (packed[:, :, i].transpose(0, 2, 1, 3) for i in range(3))

        attended = mx.fast.scaled_dot_product_attention(
            queries, keys, values, scale=self.head_size**-0.5, mask="causal"
        )
        # put the heads back side by side: (batch, context, embedding_size)
        combined = attended.transpose(0, 2, 1, 3).reshape(batch_size, context_length, embedding_size)
        return self.output_projection(combined)

class GroupedQueryAttention(nn.Module):
    """Attention for Aether Nano 2: rotary positions, and fewer key/value heads than query heads.

    Rotary position embeddings (RoPE) turn each query and key by an angle that depends on its
    position, so the score between two tokens depends on how far apart they are, not on where
    they sit. That is what lets the context be stretched later (rope_scale), which a table of
    learned positions can't do.

    Grouped-query attention: every group of num_heads / num_kv_heads query heads shares one key
    and value head. While writing a reply, the keys and values of every earlier token are kept
    (the KV cache); with 4 instead of 20 key/value heads that cache is 5 times smaller, which is
    what makes very long contexts fit in memory. Quality barely changes.
    """

    def __init__(self, embedding_size, num_heads, num_kv_heads, rope_base=10_000, rope_scale=1.0):
        super().__init__()
        assert embedding_size % num_heads == 0, "embedding_size must divide evenly by num_heads"
        assert num_heads % num_kv_heads == 0, "num_heads must divide evenly by num_kv_heads"
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_size = embedding_size // num_heads
        self.queries = nn.Linear(embedding_size, embedding_size, bias=False)
        self.keys_values = nn.Linear(embedding_size, 2 * num_kv_heads * self.head_size, bias=False)
        self.output_projection = nn.Linear(embedding_size, embedding_size, bias=False)
        self.rope = nn.RoPE(self.head_size, base=rope_base, scale=rope_scale)

    def __call__(self, embeddings):
        batch_size, context_length, embedding_size = embeddings.shape
        # (batch, heads, context, head_size), the layout the attention kernel wants
        queries = self.queries(embeddings).reshape(batch_size, context_length, self.num_heads, self.head_size)
        queries = queries.transpose(0, 2, 1, 3)
        packed = self.keys_values(embeddings).reshape(
            batch_size, context_length, 2, self.num_kv_heads, self.head_size
        )
        keys, values = (packed[:, :, i].transpose(0, 2, 1, 3) for i in range(2))

        # positions go into queries and keys only: the values carry content, not position
        queries, keys = self.rope(queries), self.rope(keys)
        # the kernel pairs query head h with key/value head h // (num_heads / num_kv_heads)
        attended = mx.fast.scaled_dot_product_attention(
            queries, keys, values, scale=self.head_size**-0.5, mask="causal"
        )
        combined = attended.transpose(0, 2, 1, 3).reshape(batch_size, context_length, embedding_size)
        return self.output_projection(combined)
