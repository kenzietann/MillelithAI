import argparse

from datasets import load_dataset


def shorten(value, limit):
    text = str(value).replace("\n", "\\n")
    return text if len(text) <= limit else text[:limit] + f"... ({len(str(value)):,} chars in total)"


def main():
    parser = argparse.ArgumentParser(description="Look at the first rows of a Hugging Face dataset")
    parser.add_argument("repo_id")
    parser.add_argument("--config", default=None, help="the dataset's configuration name, if it has several")
    parser.add_argument("--split", default="train")
    parser.add_argument("--rows", type=int, default=3)
    parser.add_argument("--max-chars", type=int, default=300, help="how much of each field to show")
    args = parser.parse_args()

    # streaming reads rows one by one, so only the first few are fetched, not the whole dataset
    dataset = load_dataset(args.repo_id, args.config, split=args.split, streaming=True)
    print(f"columns: {list(dataset.features) if dataset.features else 'unknown until a row is read'}\n")
    for index, row in enumerate(dataset):
        if index >= args.rows:
            break
        print(f"--- row {index} ---")
        for column, value in row.items():
            print(f"{column}: {shorten(value, args.max_chars)}")
        print()


if __name__ == "__main__":
    main()
