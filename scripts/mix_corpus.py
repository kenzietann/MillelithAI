import argparse
from pathlib import Path

from aether.mix import mix_text_files

# the Aether Nano 1 recipe: mostly English, a good share of Python, some security text
DEFAULT_SOURCES = [
    "data/raw/fineweb_edu_3gb.txt:2400",
    "data/raw/code_python.txt:900",
    "data/raw/security_cvefixes.txt:55",
    "data/raw/security_cve_records.txt:60",
]


def parse_source(value):
    path, _, megabytes = value.rpartition(":")
    if not path or not megabytes.isdigit():
        raise argparse.ArgumentTypeError(f"expected path:MB, got {value!r}")
    return Path(path), int(megabytes) * 1_000_000


def main():
    parser = argparse.ArgumentParser(description="Blend several text files into one training corpus")
    parser.add_argument(
        "--source",
        type=parse_source,
        action="append",
        help="a text file and how many MB of it to use, like data/raw/code_python.txt:900 "
        "(repeat for every file; default: the Aether Nano 1 recipe)",
    )
    parser.add_argument("--output", type=Path, default=Path("data/raw/nano1_mix.txt"))
    args = parser.parse_args()

    sources = args.source or [parse_source(value) for value in DEFAULT_SOURCES]
    missing = [str(path) for path, _ in sources if not path.exists()]
    if missing:
        raise SystemExit(f"missing source files: {', '.join(missing)}")

    written = mix_text_files(sources, args.output)
    total = sum(written.values())
    for path, wanted_chars in sources:
        note = "" if written[path] >= wanted_chars else "  (file ran out early)"
        print(f"{path}: {written[path] / 1e6:,.0f} MB, {written[path] / total:.0%} of the mix{note}")
    print(f"wrote {total / 1e6:,.0f} MB to {args.output}")


if __name__ == "__main__":
    main()
