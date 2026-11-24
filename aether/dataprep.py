import json
import os
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from aether.bpe import BPETokenizer, split_into_words

TRAIN_FILE = "train.bin"
VALIDATION_FILE = "validation.bin"
TOKENIZER_FILE = "tokenizer.json"
META_FILE = "meta.json"

# a token ID takes 2 bytes on disk (a Python list of ints takes about 36), enough for 65,536 tokens
TOKEN_DTYPE = np.uint16
MAX_VOCAB_SIZE = 2**16


def _complete_bytes(raw):
    """How many leading bytes of raw can be decoded now.

    A read can end in the middle of a multi-byte character (UTF-8 uses up to 4 bytes for
    one) or between the \\r and \\n of a Windows line ending, so those bytes wait for the next read.
    """
    cut = len(raw)
    while cut > 0 and (raw[cut - 1] & 0xC0) == 0x80:  # continuation bytes of a character
        cut -= 1
    if cut > 0 and raw[cut - 1] >= 0xC0:  # the first byte of that unfinished character
        cut -= 1
    if cut > 0 and raw[cut - 1 : cut] == b"\r":
        cut -= 1
    return cut


def iter_text_chunks(path, chunk_chars, ascii_only):
    """Yield a text file in pieces of roughly chunk_chars characters.

    A piece ends right after a blank line (the gap between two documents) when it can,
    so words are not cut in half. Only about one piece is in memory at a time.

    The file is read as raw bytes and decoded by hand: Python's normal text-mode read()
    held on to over a gigabyte of memory while streaming a 280 MB file.
    """
    carry = ""
    leftover = b""  # bytes the previous read ended in the middle of
    with open(path, "rb") as text_file:
        while True:
            raw = text_file.read(chunk_chars)
            reached_end = raw == b""
            raw = leftover + raw
            if reached_end:
                block, leftover = raw.decode("utf-8"), b""
            else:
                cut = _complete_bytes(raw)
                block, leftover = raw[:cut].decode("utf-8"), raw[cut:]
            block = block.replace("\r\n", "\n").replace("\r", "\n")  # same as text mode
            if ascii_only:
                block = block.encode("ascii", errors="ignore").decode("ascii")

            text = carry + block
            if reached_end:
                if text:
                    yield text
                return

            cut = text.rfind("\n\n")
            if cut != -1:
                cut += 2
            else:
                cut = text.rfind(" ") + 1  # no blank line, fall back to the last space
            if cut <= 0:
                cut = len(text)
            yield text[:cut]
            carry = text[cut:]


_worker_tokenizer = None  # each encoding process keeps its own copy (and its own word cache)


def _start_encoder(tokenizer_data):
    global _worker_tokenizer
    _worker_tokenizer = BPETokenizer.from_dict(tokenizer_data)


def _encode_text(text):
    return np.array(_worker_tokenizer.encode(text), dtype=TOKEN_DTYPE)


class _DoneFuture:
    def __init__(self, result):
        self._result = result

    def result(self):
        return self._result


class _InlinePool:
    """Looks like a ProcessPoolExecutor, but encodes right away in this process."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def submit(self, function, text):
        return _DoneFuture(np.array(self.tokenizer.encode(text), dtype=TOKEN_DTYPE))

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False


def prepare_dataset(
    input_path,
    output_dir,
    vocab_size,
    chunk_chars=1_000_000,
    tokenizer_sample_chars=300_000_000,
    ascii_only=True,
    validation_fraction=0.1,
    special_tokens=(),
    num_workers=None,
):
    """Turn a big text file into token files on disk, using little memory.

    Writes train.bin and validation.bin (token IDs, 2 bytes each), the tokenizer and meta.json.
    The last validation_fraction of the text becomes the validation set.

    special_tokens are reserved in the tokenizer now (inside vocab_size) even though plain text
    never uses them, so a chat fine-tune later doesn't have to change the model's size.

    Encoding runs on num_workers processes (default: every CPU core). Learning the merges
    can't be split up, each merge depends on the one before it.
    """
    if vocab_size > MAX_VOCAB_SIZE:
        raise ValueError(f"vocab_size {vocab_size} doesn't fit in 2 bytes per token")
    input_path = Path(input_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # pass 1: count the characters, needed for an exact train/validation split
    total_chars = sum(len(chunk) for chunk in iter_text_chunks(input_path, chunk_chars, ascii_only))
    split_char = int((1 - validation_fraction) * total_chars)
    print(f"{total_chars:,} characters, validation starts at character {split_char:,}", flush=True)

    tokenizer_path = output_dir / TOKENIZER_FILE
    if tokenizer_path.exists():
        tokenizer = BPETokenizer.from_dict(json.loads(tokenizer_path.read_text()))
        print("reusing the tokenizer found in the output folder", flush=True)
    else:
        # pass 2: count the words of the first part of the training text, piece by piece.
        # The tokenizer only ever sees training text, never the validation part.
        sample_limit = min(tokenizer_sample_chars, split_char)
        print(f"counting words in the first {sample_limit:,} characters...", flush=True)
        word_counts = Counter()
        seen_chars = 0
        for chunk in iter_text_chunks(input_path, chunk_chars, ascii_only):
            chunk = chunk[: sample_limit - seen_chars]
            word_counts.update(split_into_words(chunk))
            seen_chars += len(chunk)
            if seen_chars >= sample_limit:
                break
        print(f"{len(word_counts):,} different words, training the tokenizer...", flush=True)
        tokenizer = BPETokenizer.train_from_word_counts(
            word_counts, vocab_size, special_tokens, progress_every=1000
        )
        del word_counts
        tokenizer_path.write_text(json.dumps(tokenizer.to_dict()))

    # pass 3: encode the pieces on every CPU core and append the token IDs, in order, to the right file
    def pieces():
        """(name, text) in file order, with the piece that holds the split point cut in two."""
        offset = 0
        for chunk in iter_text_chunks(input_path, chunk_chars, ascii_only):
            chunk_start = offset
            offset += len(chunk)
            if offset <= split_char:
                yield "train", chunk
            elif chunk_start >= split_char:
                yield "validation", chunk
            else:
                local_split = split_char - chunk_start
                yield "train", chunk[:local_split]
                yield "validation", chunk[local_split:]

    num_workers = num_workers or os.cpu_count() or 1
    token_counts = {"train": 0, "validation": 0}
    encoded_chars = 0
    # with one worker there's no point starting another process (and a script that imports
    # this module without an `if __name__ == "__main__":` guard keeps working)
    if num_workers == 1:
        pool = _InlinePool(tokenizer)
    else:
        # macOS starts worker processes by re-importing the main script, so a script that calls
        # this with several workers needs an `if __name__ == "__main__":` guard
        pool = ProcessPoolExecutor(
            max_workers=num_workers, initializer=_start_encoder, initargs=(tokenizer.to_dict(),)
        )
    with open(output_dir / TRAIN_FILE, "wb") as train_file, open(
        output_dir / VALIDATION_FILE, "wb"
    ) as validation_file, pool:
        destinations = {"train": train_file, "validation": validation_file}
        # pieces finish in any order but must be written in file order, so they wait in a queue.
        # Only a few per worker are in flight at once, which keeps memory small however big the file.
        in_flight = deque()

        def write_oldest():
            nonlocal encoded_chars
            name, num_chars, future = in_flight.popleft()
            token_ids = future.result()
            token_ids.tofile(destinations[name])
            token_counts[name] += len(token_ids)
            encoded_chars += num_chars
            print(f"  {encoded_chars / total_chars:.0%} encoded", end="\r", flush=True)

        for name, text in pieces():
            if text:
                in_flight.append((name, len(text), pool.submit(_encode_text, text)))
            if len(in_flight) >= 2 * num_workers:
                write_oldest()
        while in_flight:
            write_oldest()

    meta = {
        "source": str(input_path),
        "vocab_size": tokenizer.vocab_size,
        "ascii_only": ascii_only,
        "train_tokens": token_counts["train"],
        "validation_tokens": token_counts["validation"],
        "train_chars": split_char,
        "validation_chars": total_chars - split_char,
    }
    (output_dir / META_FILE).write_text(json.dumps(meta, indent=2))
    return meta


def load_dataset(data_dir):
    """Open a prepared dataset. The token files are memory-mapped: nothing is loaded up front."""
    data_dir = Path(data_dir)
    if not (data_dir / META_FILE).exists():
        raise FileNotFoundError(
            f"No prepared data in {data_dir}. Run `python -m scripts.prepare_data` first."
        )
    meta = json.loads((data_dir / META_FILE).read_text())
    tokenizer = BPETokenizer.from_dict(json.loads((data_dir / TOKENIZER_FILE).read_text()))
    train_ids = np.memmap(data_dir / TRAIN_FILE, dtype=TOKEN_DTYPE, mode="r")
    validation_ids = np.memmap(data_dir / VALIDATION_FILE, dtype=TOKEN_DTYPE, mode="r")
    return train_ids, validation_ids, tokenizer, meta
