"""How a conversation becomes tokens, for chat fine-tuning and for chatting.

A conversation is a list of messages like {"role": "user", "content": "hi"}. Each message
becomes: <|role|> the text <|end|>. For example:

    <|user|>What is a port scan?<|end|><|assistant|>It checks which ports...<|end|>

During fine-tuning the model is only graded on the assistant's words (and the <|end|> after
them). It still reads the user's messages, but it shouldn't learn to write them.
"""

SYSTEM_TOKEN = "<|system|>"
USER_TOKEN = "<|user|>"
ASSISTANT_TOKEN = "<|assistant|>"
END_TOKEN = "<|end|>"
CHAT_SPECIAL_TOKENS = [SYSTEM_TOKEN, USER_TOKEN, ASSISTANT_TOKEN, END_TOKEN]

ROLE_TOKENS = {"system": SYSTEM_TOKEN, "user": USER_TOKEN, "assistant": ASSISTANT_TOKEN}


def encode_conversation(tokenizer, messages):
    """Return (token_ids, loss_mask): loss_mask[i] is 1 where the model should learn token i."""
    token_ids = []
    loss_mask = []
    end_id = tokenizer.special_token_id(END_TOKEN)
    for message in messages:
        role = message["role"]
        if role not in ROLE_TOKENS:
            raise ValueError(f"Unknown role {role!r}, expected one of {sorted(ROLE_TOKENS)}")
        learn = 1 if role == "assistant" else 0
        content_ids = tokenizer.encode(message["content"])

        token_ids.append(tokenizer.special_token_id(ROLE_TOKENS[role]))
        loss_mask.append(0)  # the role marker is given, never predicted
        token_ids.extend(content_ids)
        loss_mask.extend([learn] * len(content_ids))
        # learning to end the reply matters, otherwise the model never stops talking
        token_ids.append(end_id)
        loss_mask.append(learn)
    return token_ids, loss_mask


def encode_prompt(tokenizer, messages):
    """The conversation so far plus an open <|assistant|>, ready for the model to answer."""
    token_ids, _ = encode_conversation(tokenizer, messages)
    return token_ids + [tokenizer.special_token_id(ASSISTANT_TOKEN)]
