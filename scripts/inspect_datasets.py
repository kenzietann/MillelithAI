import argparse
import re
from pathlib import Path

from huggingface_hub import HfApi

# repo ids look like "owner/name", written as load_dataset("owner/name"), repo_id = "owner/name"
# or a huggingface.co/datasets/owner/name link
QUOTED_ID = re.compile(r"""["']([\w\-.]+/[\w\-.]+)["']""")
LINK_ID = re.compile(r"huggingface\.co/datasets/([\w\-.]+/[\w\-.]+)")


def find_repo_ids(text):
    """Every dataset repo mentioned in the text, once each, in order of appearance."""
    found = []
    for pattern in (QUOTED_ID, LINK_ID):
        for match in pattern.finditer(text):
            repo_id = match.group(1)
            if repo_id not in found and not repo_id.endswith((".zip", ".py")):
                found.append(repo_id)
    return found


def describe(api, repo_id):
    # metadata only: no dataset content is downloaded here
    info = api.dataset_info(repo_id, files_metadata=True)
    size_mb = sum(file.size or 0 for file in info.siblings or []) / 1e6
    card = info.card_data
    license_name = getattr(card, "license", None) if card else None
    return {
        "repo": repo_id,
        "license": license_name or "not stated",
        "gated": bool(info.gated),
        "size_mb": size_mb,
        "downloads": info.downloads,
        "files": len(info.siblings or []),
    }


def main():
    parser = argparse.ArgumentParser(description="Show license and size of the datasets in a list")
    parser.add_argument("--list", type=Path, default=Path("datasets_list.txt"))
    args = parser.parse_args()

    api = HfApi()
    print(f"{'dataset':<66} {'license':<14} {'size':>9} {'gated':<6} files")
    for repo_id in find_repo_ids(args.list.read_text()):
        try:
            row = describe(api, repo_id)
        except Exception as error:  # a wrong name, a private repo or no network
            print(f"{repo_id:<66} could not read it ({type(error).__name__})")
            continue
        print(
            f"{row['repo']:<66} {str(row['license']):<14} {row['size_mb']:>7.1f}MB "
            f"{'yes' if row['gated'] else 'no':<6} {row['files']}"
        )


if __name__ == "__main__":
    main()
