import ast
import math
import re
from collections import Counter

# Patterns for things that must never end up in training text. The model memorizes part of
# what it reads, so a leaked key in the data can come back out of the model later.
SECRET_PATTERNS = [
    (
        "private_key",
        re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.DOTALL),
        "<PRIVATE_KEY>",
    ),
    ("aws_key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"), "<AWS_KEY>"),
    ("github_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,}\b"), "<GITHUB_TOKEN>"),
    ("slack_token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b"), "<SLACK_TOKEN>"),
    (
        "jwt",
        re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"),
        "<JWT>",
    ),
    ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+\b"), "<EMAIL>"),
]

# api_key = "long-random-looking-value": keep the name, hide the value
ASSIGNED_SECRET = re.compile(
    r"""(?i)(\b(?:api[_-]?key|secret|token|passwd|password|private[_-]?key)\b\s*[:=]\s*)(["'])"""
    r"""([A-Za-z0-9_\-/+=.]{16,})\2"""
)

# files whose changes teach nothing: lock files, minified or generated code, images, fonts,
# archives, spreadsheets and translation catalogs
NOISY_FILE = re.compile(
    r"(\.(lock|map|svg|png|jpe?g|gif|ico|pdf|woff2?|ttf|eot|zip|gz|csv|po|pot)$"
    r"|\.min\.(js|css)$"
    r"|(^|/)(package-lock\.json|npm-shrinkwrap\.json|composer\.lock|pnpm-lock\.yaml)$)",
    re.IGNORECASE,
)
MIN_DIFF_CHARS = 150  # a smaller diff has no real code change left in it


def scrub_text(text, counts=None):
    """Replace secrets and e-mail addresses with placeholders. Pass a Counter to get totals."""
    counts = counts if counts is not None else Counter()
    for name, pattern, placeholder in SECRET_PATTERNS:
        text, replaced = pattern.subn(placeholder, text)
        counts[name] += replaced
    text, replaced = ASSIGNED_SECRET.subn(r"\1\2<SECRET>\2", text)
    counts["assigned_secret"] += replaced
    return text


def clean(value):
    """A dataset cell as plain text. Missing values (None, NaN, "nan") become an empty string."""
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    text = str(value).strip()
    return "" if text.lower() in ("nan", "none", "null") else text


def english_description(value):
    """CVE descriptions are stored as a list of {'lang': ..., 'value': ...}, keep the English one."""
    entries = value
    if isinstance(value, str):
        try:
            entries = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return clean(value)
    if isinstance(entries, list):
        for entry in entries:
            if isinstance(entry, dict) and entry.get("lang") == "en":
                return clean(entry.get("value"))
    return clean(value)


def filter_diff(diff, max_chars=8_000, max_line_chars=500):
    """Keep the part of a diff worth learning from.

    Drops the changes to lock files, minified code, images and the like, shortens very long
    lines (minified or generated code) and cuts the whole diff at max_chars.
    """
    kept = []
    for section in re.split(r"(?m)^(?=diff --git )", diff):
        header = re.match(r"diff --git a/(.+?) b/", section)
        if header and NOISY_FILE.search(header.group(1)):
            continue
        kept.append(section)

    lines = []
    for line in "".join(kept).split("\n"):
        lines.append(line if len(line) <= max_line_chars else line[:max_line_chars] + " [line cut]")
    text = "\n".join(lines).strip()
    if len(text) > max_chars:
        text = text[:max_chars] + "\n[diff cut here]"
    return text


def shorten_file_list(value, max_files=8):
    """The changed files as 'a.c, b.c', and a count instead of the rest when there are many
    (some commits touch thousands of files)."""
    files = value
    if isinstance(value, str):
        try:
            files = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return clean(value)[:300]
    if not isinstance(files, (list, tuple)):
        return clean(value)[:300]
    shown = ", ".join(str(path) for path in files[:max_files])
    return shown + (f" (+{len(files) - max_files} more)" if len(files) > max_files else "")


def cvefixes_to_text(row, max_diff_chars=8_000, max_commit_chars=1_500, max_files=8):
    """One security fix as readable text: the weakness, the description and the code change.

    The diff already contains both the vulnerable and the fixed code, so those two columns
    are left out instead of repeating the same code twice.
    """
    diff = filter_diff(clean(row.get("diff_with_context")), max_diff_chars)
    if len(diff) < MIN_DIFF_CHARS:
        return None

    severity = clean(row.get("severity"))
    score = clean(row.get("cvss3_base_score")) or clean(row.get("cvss2_base_score"))
    rating = " ".join(part for part in [f"severity {severity}" if severity else "", f"CVSS {score}" if score else ""] if part)

    commit_message = clean(row.get("commit_message"))
    if len(commit_message) > max_commit_chars:
        commit_message = commit_message[:max_commit_chars] + " [cut]"

    heading_parts = [clean(row.get("cve_id")), clean(row.get("cwe_name")), clean(row.get("cwe_id")), clean(row.get("language")), rating]
    lines = [" | ".join(part for part in heading_parts if part)]
    for label, value in [
        ("Weakness", clean(row.get("cwe_description"))),
        ("Description", english_description(row.get("cve_description"))),
        ("Fix commit message", commit_message),
        ("Files changed", shorten_file_list(row.get("file_paths"), max_files)),
    ]:
        if value:
            lines.append(f"{label}: {value}")
    lines.append("Diff:")
    lines.append(diff)
    return "\n".join(lines)


def drop_empty_affected_products(text):
    """Half of all CVE records have an 'Affected Products' block that only says n/a."""
    sections = re.split(r"(?m)^(?=### )", text)
    kept = []
    for section in sections:
        if section.startswith("### Affected Products"):
            products = re.findall(r"(?m)^\*\*(.+?)\*\*\s*$", section)
            if all(product.strip() == "n/a - n/a" for product in products):
                continue
        kept.append(section)
    return "".join(kept).rstrip()


def cve_record_to_text(row, min_chars=300, keep_references=False, max_chars=6_000):
    """The CVE record text (the Assistant column). System and User are the same sentence in
    every row, so they are left out, otherwise the model would just learn that sentence.

    The References section is a list of links, a quarter of all the text and almost no
    knowledge, so it is cut off unless keep_references is set. Empty 'Affected Products'
    blocks are dropped, very long records are cut at max_chars. Rejected records and
    records with next to no content are skipped."""
    text = clean(row.get("Assistant"))
    if "REJECTED" in text[:600]:
        return None
    if not keep_references:
        references_start = text.find("### References")
        if references_start != -1:
            text = text[:references_start].rstrip()
    text = drop_empty_affected_products(text)
    if len(text) > max_chars:
        text = text[:max_chars].rsplit("\n", 1)[0]  # cut at a line end, not in the middle of a word
    return text if len(text) >= min_chars else None


# only code whose license lets us train on it without strings attached
PERMISSIVE_LICENSES = {"mit", "apache-2.0", "bsd-2-clause", "bsd-3-clause", "isc", "unlicense", "cc0-1.0"}


def python_file_to_text(row, max_chars=20_000, min_chars=200, min_alpha_fraction=0.25, max_line_chars=1_000):
    """One Python file from codeparrot/codeparrot-clean as training text, or None to skip it.

    Skipped: generated code, data files pretending to be code (few letters, very long lines),
    huge files, and anything without a permissive license.
    """
    if row.get("autogenerated"):
        return None
    if clean(row.get("license")).lower() not in PERMISSIVE_LICENSES:
        return None
    content = clean(row.get("content"))
    if not min_chars <= len(content) <= max_chars:
        return None
    if float(row.get("alpha_frac") or 0) < min_alpha_fraction:
        return None
    if int(row.get("line_max") or 0) > max_line_chars:
        return None
    # the path tells the model what kind of file it's reading (a test, a setup script, ...)
    return f"# {clean(row.get('path'))}\n{content}"
