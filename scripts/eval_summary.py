"""One table with every test result of the three Aether Code models.

  python -m scripts.eval_summary            # prints the table and writes data/eval/SUMMARY.md

It only reads the logs the test runs wrote (logs/bench_*.log, data/eval/*), so it can run at any time:
a test that has not finished yet shows "-".
"""

import re
from pathlib import Path

MODELS = ["aether-code-final", "aether-rust-a", "aether-rust-b"]
SHORT = {"aether-code-final": "final (before)", "aether-rust-a": "rust-a (2k)", "aether-rust-b": "rust-b (16k)"}


def last_match(path, pattern):
    path = Path(path)
    if not path.exists():
        return None
    found = None
    for line in path.read_text(errors="replace").splitlines():
        match = re.search(pattern, line)
        if match:
            found = match.group(1)
    return found


def percent(value):
    return f"{value}%" if value is not None else "-"


def fim_from_colab(model):
    """the Colab log holds all models: sections start with '== <model>' and then come the per-task lines"""
    path = Path("data/eval/fim_colab.log")
    if not path.exists():
        return {}
    section, lines = None, []
    for line in path.read_text(errors="replace").splitlines():
        if line.startswith("== "):
            section = line[3:].strip()
        elif section == model:
            lines.append(line)
    return per_language(lines)


def per_language(lines):
    """pass rate per language from the per-task lines ("2/3  js  sumArray ..."), all 25 tasks"""
    passed, total = {}, {}
    for line in lines:
        match = re.match(r"(\d+)/(\d+)\s+(js|ts)\s", line)
        if match:
            language = match.group(3)
            passed[language] = passed.get(language, 0) + int(match.group(1))
            total[language] = total.get(language, 0) + int(match.group(2))
    found = {language: str(round(100 * passed[language] / total[language])) for language in total}
    if total:
        found["all"] = str(round(100 * sum(passed.values()) / sum(total.values())))
    return found


def rust_result(model):
    return last_match(f"data/eval/result_{model}.txt", r"passing samples: \d+ of \d+ \(([\d.]+)%\)")


def long_context(model):
    path = Path(f"logs/bench_long_{model}.log")
    if not path.exists():
        return {}
    rows = {}
    for line in path.read_text(errors="replace").splitlines():
        match = re.match(r"L=\s*(\d+):\s+(\d+)%", line)
        if match:
            rows[int(match.group(1))] = match.group(2)
        match = re.match(r"L=\s*(\d+): skipped", line)
        if match:
            rows[int(match.group(1))] = "n/a"
    return rows


def main():
    lines = ["| test | " + " | ".join(SHORT[m] for m in MODELS) + " |", "|---|" + "---|" * len(MODELS)]

    def row(name, values):
        lines.append(f"| {name} | " + " | ".join(values) + " |")

    row("Rust, 113 tasks x 10 samples (passing samples)", [percent(rust_result(m)) for m in MODELS])
    row("TypeScript/JS benchmark (pass@1, 25 tasks)", [percent(last_match(f"logs/bench_ts_{m}.log", r"^all: (\d+)% pass@1")) for m in MODELS])
    row("Angular/Nest frameworks (11 tasks)", [percent(last_match(f"logs/bench_fw_{m}.log", r"^all: (\d+)%")) for m in MODELS])

    fim = {}
    for model in MODELS:
        if model == "aether-code-final":
            path = Path(f"logs/bench_fim_{model}.log")
            fim[model] = per_language(path.read_text(errors="replace").splitlines()) if path.exists() else {}
        else:
            fim[model] = fim_from_colab(model)
    row("Fill-in-the-middle, all 25 tasks", [percent(fim[m].get("all")) for m in MODELS])
    row("Fill-in-the-middle, 20 JS tasks only", [percent(fim[m].get("js")) for m in MODELS])

    contexts = {m: long_context(m) for m in MODELS}
    for length in sorted({length for rows in contexts.values() for length in rows}):
        row(f"Long context, needle at {length} tokens", [percent(contexts[m].get(length)) if contexts[m].get(length) != "n/a" else "n/a" for m in MODELS])

    table = "\n".join(lines)
    print(table)
    Path("data/eval").mkdir(parents=True, exist_ok=True)
    Path("data/eval/SUMMARY.md").write_text("# Aether Code: before and after the Rust continued pretraining\n\n" + table + "\n")


if __name__ == "__main__":
    main()
