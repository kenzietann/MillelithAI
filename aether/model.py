import mlx.core as mx
import mlx.nn as nn
from mlx.nn.utils import checkpoint

from aether.attention import SelfAttentionHead
from aether.transformer import Nano2Block, NanoBlock, TransformerBlock


REPETITION_WINDOW = 128  # how many of the latest tokens count as "already said"


class LanguageModel(nn.Module):
    """Shared training and generation logic.

    Subclasses implement __call__ (token IDs -> logits) and set self.context_length
    (None means the model has no limit on how much history it can read).
    """

    def loss(self, token_ids, targets):
        logits = self(token_ids)
        batch_size, context_length, vocab_size = logits.shape
        # cross_entropy wants one row of scores per token, so flatten the batch
        # in float32 even when the model runs in bfloat16: the softmax over 16k tokens needs
        # the precision, and it is a small part of the work
        logits = logits.reshape(batch_size * context_length, vocab_size).astype(mx.float32)
        targets = targets.reshape(batch_size * context_length)
        return nn.losses.cross_entropy(logits, targets, reduction="mean")

    def generate(self, token_ids, max_new_tokens, temperature=1.0, top_k=None,
                 repetition_penalty=1.0, repetition_window=REPETITION_WINDOW):
        for _ in range(max_new_tokens):
            recent_token_ids = token_ids
            if self.context_length is not None:
                # position tables only know context_length positions, so crop the history
                recent_token_ids = token_ids[:, -self.context_length :]
            logits = self(recent_token_ids)
            next_token_id = sample_next_token(
                logits[:, -1, :], temperature, top_k, token_ids[:, -repetition_window:], repetition_penalty
            )
            token_ids = mx.concatenate([token_ids, next_token_id], axis=1)
        return token_ids


def penalize_repeats(logits, recent_ids, penalty):
    """Make every token that appeared in recent_ids (batch, n) less likely: (batch, vocab) -> same.

    A positive score is divided by the penalty and a negative one multiplied by it, so either
    way the token ends up less attractive. A penalty of 1 changes nothing.
    """
    rows = mx.arange(logits.shape[0])[:, None]
    scores = logits[rows, recent_ids]
    logits[rows, recent_ids] = mx.where(scores > 0, scores / penalty, scores * penalty)
    return logits


def sample_next_token(logits, temperature=1.0, top_k=None, recent_ids=None, repetition_penalty=1.0):
    """Pick one token per row from the scores of the last position: (batch, vocab) -> (batch, 1).

    temperature below 1 makes the model more careful, above 1 more adventurous, and 0 always
    takes the best token. top_k keeps only the k best tokens, so a rare nonsense token
    can never be picked. repetition_penalty above 1 (about 1.1 to 1.3) pushes the model away from
    tokens in recent_ids (the text so far), which stops it looping over the same lines.
    """
    if repetition_penalty != 1.0 and recent_ids is not None and recent_ids.shape[-1] > 0:
        logits = penalize_repeats(logits, recent_ids, repetition_penalty)
    if temperature == 0:
        return mx.argmax(logits, axis=-1).reshape(-1, 1)
    logits = logits / temperature
    if top_k is not None:
        top_k = min(top_k, logits.shape[-1])
        # the k-th best score in each row is the cut-off, everything below it is ruled out
        cutoff = mx.sort(logits, axis=-1)[:, -top_k][:, None]
        logits = mx.where(logits < cutoff, -mx.inf, logits)
    return mx.random.categorical(logits).reshape(-1, 1)


class BigramModel(LanguageModel):
    def __init__(self, vocab_size):
        super().__init__()
        self.context_length = None
        self.token_table = nn.Embedding(vocab_size, vocab_size)

    def __call__(self, token_ids):
        return self.token_table(token_ids)


class AttentionModel(LanguageModel):
    def __init__(self, vocab_size, context_length, embedding_size, head_size):
        super().__init__()
        self.context_length = context_length
        self.token_embedding = nn.Embedding(vocab_size, embedding_size)
        self.position_embedding = nn.Embedding(context_length, embedding_size)
        self.attention_head = SelfAttentionHead(embedding_size, head_size)
        self.output_layer = nn.Linear(head_size, vocab_size)

    def __call__(self, token_ids):
        positions = mx.arange(token_ids.shape[1])
        embeddings = self.token_embedding(token_ids) + self.position_embedding(positions)
        attended = self.attention_head(embeddings)
        return self.output_layer(attended)


class TransformerModel(LanguageModel):
    def __init__(self, vocab_size, context_length, embedding_size, num_heads, num_layers):
        super().__init__()
        self.context_length = context_length
        self.token_embedding = nn.Embedding(vocab_size, embedding_size)
        self.position_embedding = nn.Embedding(context_length, embedding_size)
        self.blocks = [TransformerBlock(embedding_size, num_heads) for _ in range(num_layers)]
        self.final_norm = nn.LayerNorm(embedding_size)
        self.output_layer = nn.Linear(embedding_size, vocab_size)

    def __call__(self, token_ids):
        positions = mx.arange(token_ids.shape[1])
        embeddings = self.token_embedding(token_ids) + self.position_embedding(positions)
        for block in self.blocks:
            embeddings = block(embeddings)
        return self.output_layer(self.final_norm(embeddings))


class NanoModel(LanguageModel):
    """Aether Nano: a GPT-style transformer built to be trained at ~100M parameters.

    Two changes from TransformerModel: fast fused attention, and the output layer shares its
    weights with the token embedding ("weight tying"). Tying saves vocab_size * embedding_size
    parameters (12M for a 16k vocabulary) and usually helps small models, because a token's
    meaning on the way in and the way out is the same thing.
    """

    def __init__(self, vocab_size, context_length, embedding_size, num_heads, num_layers):
        super().__init__()
        self.context_length = context_length
        self.token_embedding = nn.Embedding(vocab_size, embedding_size)
        self.position_embedding = nn.Embedding(context_length, embedding_size)
        self.blocks = [NanoBlock(embedding_size, num_heads) for _ in range(num_layers)]
        self.final_norm = nn.LayerNorm(embedding_size)

    def __call__(self, token_ids):
        positions = mx.arange(token_ids.shape[1])
        embeddings = self.token_embedding(token_ids) + self.position_embedding(positions)
        for block in self.blocks:
            embeddings = block(embeddings)
        # as_linear runs the embedding table backwards: hidden vector -> one score per token
        return self.token_embedding.as_linear(self.final_norm(embeddings))


class Nano2Model(LanguageModel):
    """Aether Nano 2: the Nano recipe with the parts current language models use.

    - no position table: positions come from RoPE inside attention, so the context can be
      stretched after training (rope_scale) instead of being fixed forever
    - grouped-query attention (num_kv_heads), RMSNorm and SwiGLU, see Nano2Block
    - weight tying, like Nano 1
    - small starting weights (std 0.02), and the two layers that write back into the residual
      stream start even smaller (divided by sqrt(2 * num_layers)). In a deep model every block
      adds to that stream; without the extra shrink the numbers grow with depth and the first
      steps of training are unstable.
    """

    def __init__(self, vocab_size, context_length, embedding_size, num_heads, num_layers,
                 num_kv_heads=None, rope_base=10_000, rope_scale=1.0):
        super().__init__()
        self.context_length = context_length
        num_kv_heads = num_kv_heads or num_heads  # None: plain multi-head attention
        self.token_embedding = nn.Embedding(vocab_size, embedding_size)
        self.blocks = [
            Nano2Block(embedding_size, num_heads, num_kv_heads, rope_base, rope_scale)
            for _ in range(num_layers)
        ]
        self.final_norm = nn.RMSNorm(embedding_size)
        self._init_weights(num_layers)

    def _init_weights(self, num_layers, std=0.02):
        def normal(weight, scale=std):
            return mx.random.normal(weight.shape) * scale

        residual_std = std / (2 * num_layers) ** 0.5
        self.token_embedding.weight = normal(self.token_embedding.weight)
        for block in self.blocks:
            attention, feed_forward = block.attention, block.feed_forward
            attention.queries.weight = normal(attention.queries.weight)
            attention.keys_values.weight = normal(attention.keys_values.weight)
            attention.output_projection.weight = normal(attention.output_projection.weight, residual_std)
            feed_forward.gate.weight = normal(feed_forward.gate.weight)
            feed_forward.up.weight = normal(feed_forward.up.weight)
            feed_forward.down.weight = normal(feed_forward.down.weight, residual_std)

    grad_checkpoint = False  # the trainer may turn this on: each block recomputes its activations in the backward pass

    def __call__(self, token_ids):
        embeddings = self.token_embedding(token_ids)
        for block in self.blocks:
            embeddings = checkpoint(block)(embeddings) if self.grad_checkpoint else block(embeddings)
        return self.token_embedding.as_linear(self.final_norm(embeddings))


# the settings of the first real Aether model, about 98M parameters with a 16384-token vocabulary
NANO_1_CONFIG = dict(context_length=1024, embedding_size=768, num_heads=12, num_layers=12)

# Aether Nano 2 (Aether Code): about 490M parameters with a 32768-token vocabulary. 20 query heads
# of 64, sharing 4 key/value heads. Pretrained at 2048 tokens, then stretched to 64k.
# rope_base 500,000 instead of the usual 10,000 (as in Llama 3): the slowest rotations then take
# far more than 64k positions to come around once, so long positions never look like short ones.
NANO_2_CONFIG = dict(
    context_length=2048, embedding_size=1280, num_heads=20, num_layers=26, num_kv_heads=4, rope_base=500_000
)
# the same recipe at about 40M parameters, to test the data and the code in hours instead of weeks
NANO_2_PILOT_CONFIG = dict(
    context_length=1024, embedding_size=512, num_heads=8, num_layers=8, num_kv_heads=2, rope_base=500_000
)

MODEL_CLASSES = {
    "bigram": BigramModel,
    "attention": AttentionModel,
    "transformer": TransformerModel,
    "nano": NanoModel,
    "nano2": Nano2Model,
}
