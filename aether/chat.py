"""Talk to a chat fine-tuned Aether model in the terminal.

    python -m aether.chat --checkpoint checkpoints/nano-bpe16384-d768-l12-c1024-chat

Type /reset to forget the conversation, /quit (or Ctrl+D) to leave.
"""

import argparse

import mlx.core as mx

from aether.chat_format import END_TOKEN, encode_prompt
from aether.checkpoint import load_checkpoint
from aether.model import REPETITION_WINDOW, sample_next_token

MAX_NEW_TOKENS = 400
TEMPERATURE = 0.7
TOP_K = 40


def fit_history(tokenizer, messages, context_length, reply_room):
    """Drop the oldest turns (never the system prompt) until the prompt leaves room for a reply."""
    messages = list(messages)
    while True:
        prompt_ids = encode_prompt(tokenizer, messages)
        if len(prompt_ids) + reply_room <= context_length:
            return messages, prompt_ids
        oldest = 1 if messages[0]["role"] == "system" else 0
        if len(messages) - oldest <= 1:
            # only the newest message is left: keep its last part, there's nothing else to drop
            return messages, prompt_ids[-(context_length - reply_room) :]
        del messages[oldest]


def generate_reply(model, tokenizer, prompt_ids, max_new_tokens, temperature, top_k, on_text=None,
                   repetition_penalty=1.0):
    """Sample tokens until <|end|> (or the limit). on_text gets each new piece of text as it comes."""
    end_id = tokenizer.special_token_id(END_TOKEN)
    token_ids = list(prompt_ids)
    reply_ids = []
    shown = ""
    for _ in range(max_new_tokens):
        window = token_ids[-model.context_length :]
        logits = model(mx.array([window]))
        recent = mx.array([token_ids[-REPETITION_WINDOW:]])
        next_id = sample_next_token(logits[:, -1, :], temperature, top_k, recent, repetition_penalty).item()
        if next_id == end_id:
            break
        token_ids.append(next_id)
        reply_ids.append(next_id)
        # decode the whole reply each time: one character can be split over two tokens
        text = tokenizer.decode(reply_ids)
        if on_text is not None and not text.endswith("�"):
            on_text(text[len(shown) :])
            shown = text
    reply = tokenizer.decode(reply_ids)
    if on_text is not None and len(reply) > len(shown):
        on_text(reply[len(shown) :])  # whatever was held back waiting for a full character
    return reply


def main():
    parser = argparse.ArgumentParser(description="Chat with a fine-tuned Aether model")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--system", default=None, help="an optional system prompt")
    parser.add_argument("--temperature", type=float, default=TEMPERATURE)
    parser.add_argument("--top-k", type=int, default=TOP_K)
    parser.add_argument("--repetition-penalty", type=float, default=1.0,
                        help="above 1 discourages repeating itself; 1.1 to 1.2 is mild (default 1, off)")
    parser.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    args = parser.parse_args()

    model, tokenizer = load_checkpoint(args.checkpoint)
    try:
        tokenizer.special_token_id(END_TOKEN)
    except (KeyError, AttributeError):
        raise SystemExit("This model has no chat tokens, it needs chat fine-tuning first (aether.sft).")

    start = [{"role": "system", "content": args.system}] if args.system else []
    messages = list(start)
    reply_room = min(args.max_new_tokens, model.context_length // 2)
    print("Aether is ready. /reset to start over, /quit to leave.\n")
    while True:
        try:
            user_text = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not user_text:
            continue
        if user_text == "/quit":
            return
        if user_text == "/reset":
            messages = list(start)
            print("(conversation cleared)\n")
            continue

        messages.append({"role": "user", "content": user_text})
        messages, prompt_ids = fit_history(tokenizer, messages, model.context_length, reply_room)
        print("aether> ", end="", flush=True)
        reply = generate_reply(
            model, tokenizer, prompt_ids, args.max_new_tokens, args.temperature, args.top_k,
            on_text=lambda piece: print(piece, end="", flush=True),
            repetition_penalty=args.repetition_penalty,
        )
        print("\n")
        messages.append({"role": "assistant", "content": reply})


if __name__ == "__main__":
    main()
