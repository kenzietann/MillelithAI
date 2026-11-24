import argparse
import json
import time
from pathlib import Path

from datasets import load_dataset

REPO_ID = "HuggingFaceTB/smoltalk"  # Apache 2.0, every row has a "messages" list
# subset -> how many conversations to keep. Everyday small talk, Python coding help,
# and chats with a system prompt (so the model learns to follow one).
DEFAULT_SUBSETS = {
    "everyday-conversations": 10_000,
    "self-oss-instruct": 50_000,
    "systemchats-30k": 30_000,
    "smol-magpie-ultra": 40_000,
}
MAX_CHARS = 3_500  # a conversation must fit in Aether's 1024-token window (about 4 characters a token)
ROLES = {"system", "user", "assistant"}


def keep(messages):
    """Only well-formed conversations that are short enough and end with an assistant reply."""
    if not messages or messages[-1].get("role") != "assistant":
        return False
    if any(message.get("role") not in ROLES or not message.get("content") for message in messages):
        return False
    return sum(len(message["content"]) for message in messages) <= MAX_CHARS


def main():
    parser = argparse.ArgumentParser(description="Download chat conversations for fine-tuning")
    parser.add_argument("--output", type=Path, default=Path("data/raw/chat_smoltalk.jsonl"))
    parser.add_argument(
        "--subset",
        action="append",
        help="subset:count, like everyday-conversations:10000 (repeat; default: a mix of four)",
    )
    args = parser.parse_args()

    subsets = DEFAULT_SUBSETS
    if args.subset:
        subsets = {name: int(count) for name, _, count in (value.rpartition(":") for value in args.subset)}

    args.output.parent.mkdir(parents=True, exist_ok=True)
    counts = {}
    with open(args.output, "w", encoding="utf-8") as output_file:
        for subset, wanted in subsets.items():
            dataset = load_dataset(REPO_ID, subset, split="train", streaming=True)
            kept = 0
            for row in dataset:
                messages = [{"role": m["role"], "content": m["content"]} for m in row["messages"]]
                if not keep(messages):
                    continue
                output_file.write(json.dumps({"source": subset, "messages": messages}) + "\n")
                kept += 1
                if kept >= wanted:
                    break
            counts[subset] = kept
            print(f"{subset}: {kept:,} conversations", flush=True)

    if sum(counts.values()) == 0:
        raise RuntimeError("Nothing was written, check the dataset and subset names")
    manifest = {
        "dataset": REPO_ID,
        "license": "apache-2.0",
        "downloaded_on": time.strftime("%Y-%m-%d"),
        "max_chars": MAX_CHARS,
        "conversations": counts,
    }
    args.output.with_suffix(".sources.json").write_text(json.dumps(manifest, indent=2))
    print(f"wrote {sum(counts.values()):,} conversations to {args.output}")


if __name__ == "__main__":
    main()
