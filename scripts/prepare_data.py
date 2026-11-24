import argparse
import time
from pathlib import Path

from aether.chat_format import CHAT_SPECIAL_TOKENS
from aether.dataprep import prepare_dataset


def main():
    parser = argparse.ArgumentParser(description="Tokenize a text file into files training can read")
    parser.add_argument("--input", type=Path, default=Path("data/raw/fineweb_edu_300mb.txt"))
    parser.add_argument("--vocab-size", type=int, default=4096)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--chunk-mb", type=int, default=1, help="how much text to hold in memory at once")
    parser.add_argument("--tokenizer-sample-mb", type=int, default=300)
    parser.add_argument("--allow-unicode", action="store_true", help="keep non-ASCII characters")
    parser.add_argument(
        "--chat-tokens",
        action="store_true",
        help="reserve the chat tokens (<|user|>, <|assistant|>, ...) for a chat fine-tune later",
    )
    args = parser.parse_args()

    output_dir = args.output_dir or Path("data/processed") / f"{args.input.stem}_bpe{args.vocab_size}"
    start_time = time.time()
    meta = prepare_dataset(
        args.input,
        output_dir,
        args.vocab_size,
        chunk_chars=args.chunk_mb * 1_000_000,
        tokenizer_sample_chars=args.tokenizer_sample_mb * 1_000_000,
        ascii_only=not args.allow_unicode,
        special_tokens=CHAT_SPECIAL_TOKENS if args.chat_tokens else (),
    )
    tokens = meta["train_tokens"] + meta["validation_tokens"]
    print(f"\ndone in {time.time() - start_time:.0f}s: {tokens:,} tokens "
          f"({tokens * 2 / 1e9:.2f} GB on disk) in {output_dir}")


if __name__ == "__main__":
    main()
