"""A measurable test for security knowledge: which weakness (CWE) does a code fix address?

The questions are built from the CVEfixes text made by scripts/convert_dataset.py. Every item has
a known right answer (the CWE ID from the dataset), so a model can be scored automatically, before
and after fine-tuning, on exactly the same questions.

About 10 percent of all CVEs are put aside for testing (see is_held_out). Anything that later
builds training data must leave those CVEs out, otherwise the test would measure memorizing.
"""

import hashlib
import json
import random
import re
import urllib.request
from collections import Counter
from pathlib import Path

HELD_OUT_FRACTION = 10  # one CVE out of every 10 is never used for training

HEADING = re.compile(r"^(CVE-\d{4}-\d+) \| .*?\| (CWE-\d+) \|", re.MULTILINE)
CWE_ANSWER = re.compile(r"CWE-\d+", re.IGNORECASE)

PROMPT_HEAD = (
    "You are a security analyst. Below is information about a software vulnerability fix. "
    "Which single CWE (Common Weakness Enumeration) best describes the weakness that was fixed? "
    "Answer with only the CWE ID, for example CWE-79."
)
VARIANTS = ("description_and_diff", "diff_only", "description_only")


def is_held_out(cve_id):
    """True for the CVEs reserved for testing. Decided by the ID alone, so it never changes."""
    return int(hashlib.md5(cve_id.encode()).hexdigest(), 16) % HELD_OUT_FRACTION == 0


def split_documents(text):
    """The documents of a convert_dataset.py cvefixes file (each starts with a 'CVE-... |' line)."""
    return [doc for doc in re.split(r"\n\n(?=CVE-\d{4}-\d+ \|)", text) if doc.strip()]


def parse_document(doc):
    """The fields of one cvefixes document, or None when it has no usable CWE label."""
    heading = HEADING.match(doc)
    if not heading:
        return None
    fields = {"cve_id": heading.group(1), "cwe": heading.group(2).upper()}
    for label, key in [("Description", "description"), ("Fix commit message", "commit_message"), ("Files changed", "files")]:
        match = re.search(rf"^{label}: (.+)$", doc, flags=re.MULTILINE)
        fields[key] = match.group(1).strip() if match else ""
    fields["diff"] = doc.partition("\nDiff:\n")[2].strip()
    return fields


def build_cwe_items(text, count=300, seed=0, max_share_per_cwe=0.15):
    """Pick the test questions from the held-out CVEs.

    No single CWE may fill more than max_share_per_cwe of the questions, otherwise a model that
    always answers the most common one would look good.
    """
    candidates = [fields for fields in map(parse_document, split_documents(text)) if fields and fields["diff"]]
    candidates = [fields for fields in candidates if is_held_out(fields["cve_id"])]
    random.Random(seed).shuffle(candidates)

    limit = max(1, int(count * max_share_per_cwe))
    per_cwe = Counter()
    seen_cves = set()
    items = []
    for fields in candidates:
        if fields["cve_id"] in seen_cves or per_cwe[fields["cwe"]] >= limit:
            continue
        seen_cves.add(fields["cve_id"])
        per_cwe[fields["cwe"]] += 1
        items.append(fields)
        if len(items) >= count:
            break
    return items


def build_prompt(item, variant="description_and_diff", max_diff_chars=3000):
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    parts = [PROMPT_HEAD, ""]
    if variant in ("description_and_diff", "description_only") and item["description"]:
        parts.append(f"Description: {item['description']}")
    if variant in ("description_and_diff", "diff_only"):
        if item["commit_message"]:
            parts.append(f"Fix commit message: {item['commit_message']}")
        if item["files"]:
            parts.append(f"Files changed: {item['files']}")
        parts.append("Diff:")
        parts.append(item["diff"][:max_diff_chars])
    return "\n".join(parts)


def extract_cwe(answer):
    """The first CWE ID in a model's answer, normalized (for example 'cwe-79' -> 'CWE-79')."""
    match = CWE_ANSWER.search(answer or "")
    return match.group(0).upper() if match else None


def score(results):
    """results: list of {'cwe': right answer, 'predicted': extracted answer or None}."""
    total = len(results)
    correct = sum(1 for result in results if result["predicted"] == result["cwe"])
    answered = sum(1 for result in results if result["predicted"] is not None)
    wrong = Counter((r["cwe"], r["predicted"]) for r in results if r["predicted"] != r["cwe"])
    return {
        "total": total,
        "correct": correct,
        "accuracy": correct / total if total else 0.0,
        "no_cwe_in_answer": total - answered,
        "most_common_mistakes": [(f"{right} -> {guess}", n) for (right, guess), n in wrong.most_common(8)],
    }


def ask_ollama(model, prompt, host="http://localhost:11434", think=False, num_ctx=8192, timeout=600):
    """One question to a model served by Ollama. Temperature 0, so the answer is repeatable."""
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "options": {"temperature": 0, "num_ctx": num_ctx, "num_predict": 48 if not think else 2048},
    }
    if not think:
        body["think"] = False  # skip the long reasoning phase, only the short answer is needed
    request = urllib.request.Request(
        f"{host}/api/chat", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())["message"]["content"]


def save_items(items, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as items_file:
        for item in items:
            items_file.write(json.dumps(item) + "\n")


def load_items(path):
    with open(path) as items_file:
        return [json.loads(line) for line in items_file if line.strip()]
