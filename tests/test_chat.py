import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim

from aether.bpe import BPETokenizer
from aether.chat import fit_history, generate_reply
from aether.chat_format import CHAT_SPECIAL_TOKENS, encode_conversation, encode_prompt
from aether.checkpoint import load_checkpoint, save_checkpoint
from aether.model import NanoModel
from aether.sft import build_examples, make_batch, masked_loss

corpus = "hi there. hello! how are you? i am fine, thanks. what is a port? a port is a numbered door. " * 20
tokenizer = BPETokenizer.train(corpus, vocab_size=320, special_tokens=CHAT_SPECIAL_TOKENS)
system_id, user_id, assistant_id, end_id = (tokenizer.special_token_id(name) for name in CHAT_SPECIAL_TOKENS)

# --- the chat format: role markers, ends, and a mask that only covers the assistant ---
conversation = [
    {"role": "system", "content": "be brief."},
    {"role": "user", "content": "hi there."},
    {"role": "assistant", "content": "hello!"},
]
token_ids, loss_mask = encode_conversation(tokenizer, conversation)
assert len(token_ids) == len(loss_mask)
assert token_ids[0] == system_id and token_ids[-1] == end_id
assert token_ids.count(end_id) == 3
learned = [token for token, learn in zip(token_ids, loss_mask) if learn]
assert tokenizer.decode(learned) == "hello!<|end|>"  # the reply and its end, nothing else
prompt = encode_prompt(tokenizer, conversation[:2])
assert prompt[-1] == assistant_id and prompt[-2] == end_id
try:
    encode_conversation(tokenizer, [{"role": "robot", "content": "beep"}])
    raise AssertionError("an unknown role must be refused")
except ValueError:
    pass
print("chat format works")

# --- batching: padding lines up, and padded positions never count ---
examples, too_long = build_examples(
    tokenizer,
    [conversation, conversation[1:], [{"role": "user", "content": "no reply"}], conversation * 30],
    context_length=40,
)
assert len(examples) == 2 and too_long == 1  # no reply: skipped, far too long: dropped
inputs, targets, mask = make_batch(examples, pad_id=end_id)
assert inputs.shape == targets.shape == mask.shape
longest = max(len(ids) for ids, _ in examples)
assert inputs.shape[1] == longest - 1
assert mask.sum().item() == sum(sum(m[1:]) for _, m in examples)
print("batching works")

# --- the loss only listens to masked tokens: changing a user token's target changes nothing ---
mx.random.seed(0)
model = NanoModel(tokenizer.vocab_size, context_length=48, embedding_size=32, num_heads=4, num_layers=2)
user_position = int(mx.argmin(mask[0]).item())  # the first position the mask ignores
changed_targets = mx.array(targets)
changed_targets[0, user_position] = (targets[0, user_position] + 1) % tokenizer.vocab_size
assert abs(masked_loss(model, inputs, targets, mask).item() - masked_loss(model, inputs, changed_targets, mask).item()) < 1e-6
print("masked loss works")

# --- end to end: fine-tune a tiny model on one conversation until it gives that answer back ---
chat = [{"role": "user", "content": "what is a port?"}, {"role": "assistant", "content": "a port is a numbered door."}]
examples, _ = build_examples(tokenizer, [chat], context_length=48)
inputs, targets, mask = make_batch(examples, pad_id=end_id)
optimizer = optim.AdamW(learning_rate=3e-3)
loss_and_grad = nn.value_and_grad(model, masked_loss)
for _ in range(150):
    loss, grads = loss_and_grad(model, inputs, targets, mask)
    optimizer.update(model, grads)
    mx.eval(model.parameters(), optimizer.state)
assert loss.item() < 0.05, loss.item()

pieces = []
reply = generate_reply(model, tokenizer, encode_prompt(tokenizer, chat[:1]), 30, temperature=0, top_k=None, on_text=pieces.append)
assert reply == "a port is a numbered door.", reply  # and it stopped by itself at <|end|>
assert "".join(pieces) == reply  # streamed pieces add up to the reply
print("fine-tuning and replying work")

# --- the history is trimmed from the oldest turn, the system prompt stays ---
long_history = [{"role": "system", "content": "be brief."}]
for i in range(10):
    long_history += [{"role": "user", "content": "hi there."}, {"role": "assistant", "content": "hello!"}]
long_history.append({"role": "user", "content": "how are you?"})
kept, prompt_ids = fit_history(tokenizer, long_history, context_length=48, reply_room=16)
assert len(prompt_ids) + 16 <= 48
assert kept[0]["role"] == "system" and kept[-1]["content"] == "how are you?"
assert len(kept) < len(long_history)
print("history trimming works")

# --- the sft script runs from the command line and saves a model the chat can load ---
with tempfile.TemporaryDirectory() as folder:
    folder = Path(folder)
    config = dict(context_length=48, embedding_size=32, num_heads=4, num_layers=2)
    save_checkpoint(NanoModel(tokenizer.vocab_size, **config), tokenizer, folder / "base", "nano", config)
    data = folder / "chat.jsonl"
    rows = [{"messages": chat}, {"messages": conversation}] * 30
    random.shuffle(rows)
    data.write_text("".join(json.dumps(row) + "\n" for row in rows))
    command = [
        sys.executable, "-m", "aether.sft", "--checkpoint", str(folder / "base"), "--data", str(data),
        "--batch-size", "4", "--epochs", "1", "--eval-every", "5", "--learning-rate", "1e-3",
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-2000:]
    assert "saved the chat model" in result.stdout, result.stdout
    chat_model, chat_tokenizer = load_checkpoint(folder / "base-chat")
    assert type(chat_model) is NanoModel and chat_tokenizer.special_token_id("<|end|>") == end_id

    # the chat program itself: one message, a reset, and quitting
    session = subprocess.run(
        [sys.executable, "-m", "aether.chat", "--checkpoint", str(folder / "base-chat"), "--max-new-tokens", "10"],
        input="what is a port?\n/reset\n/quit\n", capture_output=True, text=True, timeout=120,
    )
    assert session.returncode == 0, session.stderr[-2000:]
    assert "aether> " in session.stdout and "(conversation cleared)" in session.stdout, session.stdout

    # a model without chat tokens is refused with a clear message, not a crash
    plain = BPETokenizer.train(corpus, vocab_size=300)
    save_checkpoint(NanoModel(plain.vocab_size, **config), plain, folder / "plain", "nano", config)
    result = subprocess.run(command[:4] + [str(folder / "plain")] + command[5:], capture_output=True, text=True)
    assert result.returncode != 0 and "no chat tokens" in result.stderr, result.stderr[-500:]
print("sft script works")
