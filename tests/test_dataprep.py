import tempfile
from pathlib import Path

import mlx.core as mx
import numpy as np

from aether.data import get_batch
from aether.dataprep import prepare_dataset, load_dataset

sentences = [
    "the quick brown fox jumps over the lazy dog",
    "security is not an afterthought",
    "a café and a snowman ☃ are not plain ASCII",
    "tokens, tokenizers and tokenization",
]
documents = [" ".join(sentences[i % 4] + f" number {i}." for i in range(offset, offset + 6)) for offset in range(40)]
corpus = "\n\n".join(documents) + "\n\n"
expected = corpus.encode("ascii", errors="ignore").decode("ascii")  # what the pipeline keeps
split = int(0.9 * len(expected))

with tempfile.TemporaryDirectory() as folder:
    input_path = Path(folder) / "corpus.txt"
    input_path.write_text(corpus, encoding="utf-8")
    output_dir = Path(folder) / "prepared"

    # tiny chunks on purpose: the text is cut into many pieces, and the split point lands inside one
    meta = prepare_dataset(input_path, output_dir, vocab_size=300, chunk_chars=700, tokenizer_sample_chars=3000, num_workers=1)
    train_ids, validation_ids, tokenizer, loaded_meta = load_dataset(output_dir)

    assert loaded_meta == meta
    assert meta["train_chars"] == split
    assert meta["train_chars"] + meta["validation_chars"] == len(expected)

    # nothing lost, nothing duplicated, and the split is exact
    assert tokenizer.decode(train_ids.tolist()) == expected[:split]
    assert tokenizer.decode(validation_ids.tolist()) == expected[split:]

    # compact on disk: 2 bytes per token
    assert train_ids.dtype == np.uint16
    assert (output_dir / "train.bin").stat().st_size == 2 * len(train_ids)
    assert len(train_ids) == meta["train_tokens"]

    # batches read straight from the memory-mapped file
    inputs, targets = get_batch(train_ids, batch_size=4, context_length=16)
    assert inputs.shape == (4, 16) and targets.shape == (4, 16)
    assert inputs.dtype == mx.int32
    assert mx.array_equal(inputs[:, 1:], targets[:, :-1])

    # running it again reuses the tokenizer and gives identical files
    first_bytes = (output_dir / "train.bin").read_bytes()
    prepare_dataset(input_path, output_dir, vocab_size=300, chunk_chars=700, tokenizer_sample_chars=3000, num_workers=1)
    assert (output_dir / "train.bin").read_bytes() == first_bytes

    del train_ids, validation_ids  # release the memory maps before the folder disappears

    # Windows line endings and characters made of several bytes must survive being cut by a read
    windows_path = Path(folder) / "windows.txt"
    windows_path.write_bytes(corpus.replace("\n", "\r\n").encode("utf-8"))
    windows_meta = prepare_dataset(
        windows_path, Path(folder) / "windows", vocab_size=300, chunk_chars=97, tokenizer_sample_chars=3000,
        num_workers=1,
    )
    windows_train, windows_validation, windows_tokenizer, _ = load_dataset(Path(folder) / "windows")
    assert windows_meta["train_chars"] + windows_meta["validation_chars"] == len(expected)
    rebuilt = windows_tokenizer.decode(windows_train.tolist()) + windows_tokenizer.decode(windows_validation.tolist())
    assert rebuilt == expected
    del windows_train, windows_validation

print("dataprep works")

# --- encoding on several processes must give exactly the same files as on one ---
# macOS starts worker processes by re-running this file, so this part needs the main guard
if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        input_path = Path(folder) / "corpus.txt"
        input_path.write_text(corpus, encoding="utf-8")
        outputs = {}
        for workers in (1, 3):
            output_dir = Path(folder) / f"workers{workers}"
            prepare_dataset(input_path, output_dir, vocab_size=300, chunk_chars=700,
                            tokenizer_sample_chars=3000, num_workers=workers)
            outputs[workers] = [(output_dir / name).read_bytes() for name in ("train.bin", "validation.bin", "tokenizer.json")]
        assert outputs[1] == outputs[3]
    print("parallel encoding gives identical files")
