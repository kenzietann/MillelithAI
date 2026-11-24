import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from aether.dataprep import META_FILE, TOKEN_DTYPE, TOKENIZER_FILE, TRAIN_FILE, VALIDATION_FILE


def main():
    parser = argparse.ArgumentParser(
        description="Copy the first part of a prepared dataset, small enough to upload for a quick speed test"
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed/nano1_mix_bpe16384"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-tokens", type=int, default=20_000_000)
    parser.add_argument("--validation-tokens", type=int, default=2_000_000)
    args = parser.parse_args()

    meta = json.loads((args.data_dir / META_FILE).read_text())
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, wanted in ((TRAIN_FILE, args.train_tokens), (VALIDATION_FILE, args.validation_tokens)):
        tokens = np.memmap(args.data_dir / name, dtype=TOKEN_DTYPE, mode="r")[:wanted]
        np.asarray(tokens).tofile(args.output_dir / name)
    shutil.copy(args.data_dir / TOKENIZER_FILE, args.output_dir / TOKENIZER_FILE)

    # keep characters per token the same as the full dataset, training uses it for bits per character
    for split, wanted in (("train", args.train_tokens), ("validation", args.validation_tokens)):
        kept = min(wanted, meta[f"{split}_tokens"])
        meta[f"{split}_chars"] = round(meta[f"{split}_chars"] * kept / meta[f"{split}_tokens"])
        meta[f"{split}_tokens"] = kept
    meta["source"] = f"first tokens of {args.data_dir}"
    (args.output_dir / META_FILE).write_text(json.dumps(meta, indent=2))
    print(f"wrote {meta['train_tokens']:,} + {meta['validation_tokens']:,} tokens to {args.output_dir}")


if __name__ == "__main__":
    main()
