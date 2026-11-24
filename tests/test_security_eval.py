import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

from aether.security_eval import (
    HELD_OUT_FRACTION,
    ask_ollama,
    build_cwe_items,
    build_prompt,
    extract_cwe,
    is_held_out,
    parse_document,
    score,
    split_documents,
)

# --- the held-out rule is decided by the CVE ID alone, and about 1 in 10 are held out ---
assert is_held_out("CVE-2020-7763") == is_held_out("CVE-2020-7763")
ids = [f"CVE-2021-{number}" for number in range(2000)]
held_out = sum(is_held_out(cve_id) for cve_id in ids)
assert 0.07 < held_out / len(ids) < 0.13, held_out


# --- a small fake corpus in the format scripts/convert_dataset.py writes ---
def document(cve_id, cwe, name, description):
    return (
        f"{cve_id} | {name} | {cwe} | PHP | CVSS 8.8\n"
        f"Weakness: something general.\nDescription: {description}\n"
        f"Fix commit message: fix it\nFiles changed: a.php, b.php\nDiff:\n"
        f"diff --git a/a.php b/a.php\n" + "-old\n+new\n" * 40
    )


cwes = [("CWE-79", "XSS"), ("CWE-89", "SQL Injection"), ("CWE-22", "Path Traversal"), ("CWE-787", "Out-of-bounds Write")]
documents = []
for number in range(400):
    cwe, name = cwes[number % 4] if number % 5 else cwes[0]  # CWE-79 is over-represented on purpose
    documents.append(document(f"CVE-2022-{number}", cwe, name, f"A flaw number {number}."))
documents.append("CVE-2022-9999 | CWE-noinfo-style heading without a CWE ID\nDescription: unusable\nDiff:\n+x")
corpus = "\n\n".join(documents) + "\n\n"

assert len(split_documents(corpus)) == 401
assert parse_document(documents[0])["cwe"] in {"CWE-79", "CWE-89", "CWE-22", "CWE-787"}
assert parse_document(documents[0])["description"].startswith("A flaw number")
assert parse_document("CVE-2022-9999 | no label here\nDiff:\n+x") is None

# --- the question set only uses held-out CVEs, and no CWE may dominate ---
items = build_cwe_items(corpus, count=30, seed=1, max_share_per_cwe=0.3)
assert 0 < len(items) <= 30
assert all(is_held_out(item["cve_id"]) for item in items)
assert len({item["cve_id"] for item in items}) == len(items)
from collections import Counter
assert max(Counter(item["cwe"] for item in items).values()) <= 9  # 30% of 30
assert build_cwe_items(corpus, count=30, seed=1, max_share_per_cwe=0.3) == items  # repeatable

# --- the three ways of asking, and the right answer is never in the question ---
item = items[0]
full = build_prompt(item, "description_and_diff")
assert "Description:" in full and "Diff:" in full and item["cwe"] not in full
assert "Description:" not in build_prompt(item, "diff_only")
assert "Diff:" not in build_prompt(item, "description_only")
assert len(build_prompt({**item, "diff": "x" * 99_999}, max_diff_chars=500)) < 1500

# --- reading a model's answer ---
assert extract_cwe("CWE-79") == "CWE-79"
assert extract_cwe("The best match is cwe-89, because of the query.") == "CWE-89"
assert extract_cwe("I am not sure.") is None
assert extract_cwe(None) is None

# --- scoring ---
results = [
    {"cwe": "CWE-79", "predicted": "CWE-79"},
    {"cwe": "CWE-89", "predicted": "CWE-79"},
    {"cwe": "CWE-22", "predicted": None},
    {"cwe": "CWE-79", "predicted": "CWE-79"},
]
summary = score(results)
assert summary["correct"] == 2 and summary["total"] == 4 and summary["accuracy"] == 0.5
assert summary["no_cwe_in_answer"] == 1
assert ("CWE-89 -> CWE-79", 1) in summary["most_common_mistakes"]


# --- asking a model through Ollama's API, against a fake server (no real model is used) ---
received = []


class FakeOllama(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        received.append(body)
        reply = json.dumps({"message": {"role": "assistant", "content": "CWE-79"}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(reply)

    def log_message(self, *args):
        pass


server = HTTPServer(("127.0.0.1", 0), FakeOllama)
threading.Thread(target=server.serve_forever, daemon=True).start()
host = f"http://127.0.0.1:{server.server_address[1]}"
answer = ask_ollama("some-model", "question?", host=host)
server.shutdown()

assert answer == "CWE-79"
assert received[0]["model"] == "some-model"
assert received[0]["options"]["temperature"] == 0  # repeatable answers
assert received[0]["think"] is False and received[0]["stream"] is False

print("security_eval works")
