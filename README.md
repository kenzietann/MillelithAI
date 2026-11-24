# Millelith AI

We're building a language model from scratch. No pretrained weights, no
borrowed models. We wrote the tokenizer, the transformer and the training loop
ourselves, mostly so we actually understand how it all works.

The model is called **Aether**. The long-term goal is an AI that helps with
authorized security work.

## Aether Nano 1 is done

Our first real model. It's small, but it chats.

- **98M parameters**: 12 layers, 768 dim, 1024-token context, 16k BPE vocab
- **Pretrained** on English, Python code and some security text: 50,000 steps,
  about 1.6 billion tokens, around 2 days on a Colab L4 GPU
- **Fine-tuned to chat** on about 106k conversations, around 6 hours on an M4 Max

What talking to it looks like:

```
you> hello how are you
aether> Hello! How can I help you today?

you> python loops
aether> You can use Python's built-in `java.util` libraries to create loops...
```

So: it holds a conversation and knows when to stop talking, but it gets facts
wrong and sometimes repeats itself. That's about what you'd expect from 98M
params. It's a start, not an assistant.

## How we got here

Validation bits per character (lower is better):

| Model | Params | Bits/char |
|---|---|---|
| Bigram | ~0.01M | 3.65 |
| Small transformer, characters | 4.8M | 1.86 |
| Transformer, BPE 4096 | 13.8M | 1.52 |
| Aether Nano 1, BPE 16384 | 98M | 0.94 |

(Nano 1 trained on a different mix of text, so the last row isn't a perfectly
fair comparison. Still a big jump.)

## Running it

You need a Mac with Apple Silicon. We use [MLX](https://github.com/ml-explore/mlx).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install mlx numpy datasets
```

Talk to Nano 1 (once you have the checkpoint):

```bash
python -m aether.chat --checkpoint checkpoints/nano-bpe16384-d768-l12-c1024-chat
```

Train it yourself:

```bash
# 1. get the data
python scripts/download_dataset.py
python -m scripts.convert_dataset python_code --limit-mb 900
python -m scripts.download_chat_data

# 2. mix it and tokenize it
python -m scripts.mix_corpus
python -m scripts.prepare_data --input data/raw/nano1_mix.txt --vocab-size 16384 --chat-tokens --tokenizer-sample-mb 100

# 3. pretrain (saves every 1000 steps, Ctrl+C is safe, add --resume to continue)
python -m aether.train --data-dir data/processed/nano1_mix_bpe16384 --preset nano-1 \
    --batch-size 8 --grad-accum-steps 4 --num-steps 50000 --warmup-steps 2000 \
    --learning-rate 6e-4 --min-learning-rate 6e-5 --eval-every 1000 --save-every 1000

# 4. teach it to chat
python -m aether.sft --checkpoint checkpoints/nano-bpe16384-d768-l12-c1024
```

Pretraining on the Mac takes a long time, so we did step 3 on Google Colab with
the [Colab CLI](https://github.com/googlecolab/google-colab-cli):

```bash
scripts/colab_train.sh L4 4 8
```

It uploads everything, trains on the GPU, and pulls each checkpoint back to the
Mac. If Colab kills the session (it does after about a day), just run the same
command again and it picks up where it left off. Keep the Mac awake and the
lid open while it runs.

Tests live in `tests/`, one per module:

```bash
python -m tests.test_transformer
```

## What's where

```
aether/    the model, tokenizers, training, fine-tuning and chat
scripts/   data download and prep, benchmarks, Colab scripts
tests/     small tests so we know things work
data/      datasets (not in git)
checkpoints/  model weights (not in git)
```

## What's next

- Less repetition when chatting
- More code and security data
- Bigger models, if the hardware allows

## How we work

- Start small. A tiny model that trains beats a huge one that never does.
- Measure everything.
- Check data before training on it.
- Any security testing happens only in isolated labs, against targets we're
  allowed to test.

## License

All rights reserved. You can read the code and follow along, but you can't
copy, modify or reuse it without permission. See [LICENSE.md](LICENSE.md).
