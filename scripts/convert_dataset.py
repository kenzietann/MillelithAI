import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import HfApi

from aether.convert import cve_record_to_text, cvefixes_to_text, python_file_to_text, scrub_text

# name -> (function that turns one row into text, default Hugging Face dataset, default output file)
CONVERTERS = {
    "cvefixes": (cvefixes_to_text, "hitoshura25/cvefixes", "security_cvefixes.txt"),
    "cve_records": (cve_record_to_text, "AlicanKiraz0/All-CVE-Records-Training-Dataset", "security_cve_records.txt"),
    "python_code": (python_file_to_text, "codeparrot/codeparrot-clean", "code_python.txt"),
}
PROGRESS_EVERY = 5000


def dataset_license(repo_id):
    try:
        card = HfApi().dataset_info(repo_id).card_data
        return getattr(card, "license", None) or "not stated"
    except Exception:
        return "unknown (could not read it)"


def main():
    parser = argparse.ArgumentParser(description="Turn a Hugging Face dataset into plain training text")
    parser.add_argument("converter", choices=sorted(CONVERTERS))
    parser.add_argument("--repo-id", default=None, help="defaults to the dataset the converter was written for")
    parser.add_argument("--config", default=None)
    parser.add_argument("--split", default="train")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--limit-mb", type=int, default=150, help="stop after about this much text")
    parser.add_argument("--shuffle-buffer", type=int, default=10_000, help="rows are shuffled a bit so we don't only get the oldest")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    convert, default_repo, default_output = CONVERTERS[args.converter]
    repo_id = args.repo_id or default_repo
    output = args.output or Path("data/raw") / default_output
    output.parent.mkdir(parents=True, exist_ok=True)

    dataset = load_dataset(repo_id, args.config, split=args.split, streaming=True)
    dataset = dataset.shuffle(seed=args.seed, buffer_size=args.shuffle_buffer)

    documents = skipped = duplicates = characters = 0
    secrets_found = Counter()
    seen = set()  # fingerprints of the documents written so far, to drop exact duplicates
    limit_chars = args.limit_mb * 1_000_000
    with open(output, "w", encoding="utf-8") as output_file:
        for row in dataset:
            text = convert(row)
            if text is None:
                skipped += 1
                continue
            text = scrub_text(text, secrets_found).strip()
            fingerprint = hashlib.md5(text.encode("utf-8")).digest()
            if fingerprint in seen:
                duplicates += 1
                continue
            seen.add(fingerprint)
            output_file.write(text + "\n\n")
            documents += 1
            characters += len(text) + 2
            if documents % PROGRESS_EVERY == 0:
                print(f"{documents:,} documents, {characters / 1e6:.0f} MB", flush=True)
            if characters >= limit_chars:
                break

    if documents == 0:
        raise RuntimeError("Nothing was written, check the dataset name and the converter")

    # a record of where this text came from, so the origin and license of every model's data is known
    manifest = {
        "dataset": repo_id,
        "config": args.config,
        "converter": args.converter,
        "license": dataset_license(repo_id),
        "converted_on": time.strftime("%Y-%m-%d"),
        "documents": documents,
        "skipped_rows": skipped,
        "duplicates_dropped": duplicates,
        "characters": characters,
        "secrets_replaced": dict(secrets_found),
    }
    manifest_path = output.with_suffix(".sources.json")
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"wrote {documents:,} documents ({characters / 1e6:.0f} MB) to {output}")
    print(f"skipped {skipped:,} rows and {duplicates:,} duplicates, "
          f"replaced {sum(secrets_found.values()):,} secrets or e-mail addresses")
    print(f"source record: {manifest_path}  (license: {manifest['license']})")


if __name__ == "__main__":
    main()
