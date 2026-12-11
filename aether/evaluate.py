from aether.data import get_batch

# A long training context (16k) must not make the evaluation 16k long too: the attention scores of
# one 16k sequence need more memory than is left next to the optimizer. So the evaluation cuts
# every sequence into pieces of this many tokens and averages the loss over the pieces.
EVAL_CHUNK_TOKENS = 4096


def estimate_loss(model, token_ids, batch_size, context_length, num_batches):
    """Average the loss over many random batches, so one lucky batch doesnt fool us"""
    losses = []
    for _ in range(num_batches):
        inputs, targets = get_batch(token_ids, batch_size, context_length)
        if context_length > EVAL_CHUNK_TOKENS and context_length % EVAL_CHUNK_TOKENS == 0:
            inputs = inputs.reshape(-1, EVAL_CHUNK_TOKENS)
            targets = targets.reshape(-1, EVAL_CHUNK_TOKENS)
        losses.append(model.loss(inputs, targets).item())
    return sum(losses) / len(losses)
