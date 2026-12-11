from collections import Counter

from aether.convert import (
    cve_record_to_text,
    cvefixes_to_text,
    drop_empty_affected_products,
    english_description,
    filter_diff,
    scrub_text,
    shorten_file_list,
)

# --- the CVE description column is a stringified list, keep the English entry ---
stored_description = "[{'lang': 'es', 'value': 'hola'}, {'lang': 'en', 'value': 'Path traversal in the package.'}]"
assert english_description(stored_description) == "Path traversal in the package."
assert english_description(None) == ""

# --- one security fix becomes readable text, and missing values don't show up as "nan" ---
real_diff = "diff --git a/lib/a.js b/lib/a.js\n" + "-old line of code\n+new line of code\n" * 10
row = {
    "cve_id": "CVE-2020-7763",
    "cwe_id": "CWE-22",
    "cwe_name": "Path Traversal",
    "cwe_description": "The product builds a path from external input.",
    "cve_description": stored_description,
    "severity": float("nan"),
    "cvss3_base_score": 7.5,
    "cvss2_base_score": None,
    "commit_message": "fix access to files without protocol\n",
    "language": "JavaScript",
    "file_paths": "['lib/a.js', 'test/a.js']",
    "diff_with_context": real_diff,
    "vulnerable_code": "SHOULD NOT APPEAR",
    "fixed_code": "SHOULD NOT APPEAR EITHER",
}
text = cvefixes_to_text(row)
assert text.startswith("CVE-2020-7763 | Path Traversal | CWE-22 | JavaScript | CVSS 7.5")
assert "nan" not in text.lower() and "None" not in text
assert "Description: Path traversal in the package." in text
assert "Files changed: lib/a.js, test/a.js" in text
assert "+new line of code" in text
assert "SHOULD NOT APPEAR" not in text  # the diff already contains both versions
assert cvefixes_to_text({**row, "diff_with_context": ""}) is None  # nothing to learn from
assert cvefixes_to_text({**row, "diff_with_context": "diff --git a/x b/x\n+a"}) is None  # too small to matter
assert "[diff cut here]" in cvefixes_to_text(row, max_diff_chars=200)

# a commit that touches thousands of files must not blow up the document
many_files = str([f"src/file{i}.c" for i in range(3000)])
assert shorten_file_list(many_files) == ", ".join(f"src/file{i}.c" for i in range(8)) + " (+2992 more)"
long_message = cvefixes_to_text({**row, "commit_message": "word " * 5000})
assert len(long_message) < 12_000 and "[cut]" in long_message

# --- filter_diff: noisy files go, long lines are shortened ---
mixed_diff = (
    "diff --git a/src/real.c b/src/real.c\n+int x = 1;\n"
    "diff --git a/package-lock.json b/package-lock.json\n+\"integrity\": \"sha512-abc\"\n"
    "diff --git a/static/app.min.js b/static/app.min.js\n+" + "a" * 3000 + "\n"
    "diff --git a/logo.png b/logo.png\nBinary files differ\n"
    "diff --git a/src/other.py b/src/other.py\n+" + "b" * 900 + "\n"
)
filtered = filter_diff(mixed_diff)
assert "src/real.c" in filtered and "src/other.py" in filtered
for dropped in ["package-lock", "app.min.js", "logo.png", "sha512"]:
    assert dropped not in filtered, dropped
assert "[line cut]" in filtered and "b" * 600 not in filtered  # the 900-char line was shortened
assert filter_diff("plain text without any diff header") == "plain text without any diff header"

# --- CVE records: use the Assistant text, skip rejected and nearly empty ones ---
good_record = "## CVE-2022-1 Vulnerability Details\n" + "A real description. " * 40
assert cve_record_to_text({"System": "boilerplate", "User": "boilerplate", "Assistant": good_record}) == good_record.strip()
assert cve_record_to_text({"Assistant": "## CVE-2024-1\n- **State**: REJECTED\n" + "x" * 500}) is None
assert cve_record_to_text({"Assistant": "short"}) is None

# the References section is only links, so it is cut off (and what is left must still be long enough)
with_references = good_record + "\n\n### References\n1. [x](http://example.com/a)\n2. [y](http://example.com/b)"
assert cve_record_to_text({"Assistant": with_references}) == good_record.strip()
assert "http" in cve_record_to_text({"Assistant": with_references}, keep_references=True)
assert cve_record_to_text({"Assistant": "## CVE-2022-2\nTiny.\n\n### References\n" + "1. link\n" * 200}) is None

# an 'Affected Products' block that only says n/a is dropped, a real one is kept
empty_block = "### Affected Products\n\n**n/a - n/a**\nAffected versions:\n- n/a (Status: affected)\n"
real_block = "### Affected Products\n\n**Apache - NimBLE**\nAffected versions:\n- 1.6 (Status: affected)\n"
assert "Affected Products" not in drop_empty_affected_products("### Description\nText\n\n" + empty_block + "\n### Other\nMore")
assert "Other" in drop_empty_affected_products("### Description\nText\n\n" + empty_block + "\n### Other\nMore")
assert "NimBLE" in drop_empty_affected_products("### Description\nText\n\n" + real_block)

# a huge record is cut at a line end
huge = "## CVE-2022-3\n" + "a full line of description text\n" * 1000
cut = cve_record_to_text({"Assistant": huge})
assert len(cut) <= 6_000 and cut.endswith("description text")

# --- secrets and e-mail addresses are replaced, ordinary code is left alone ---
secret_text = (
    'aws = "AKIAIOSFODNN7EXAMPLE"\n'
    "token: ghp_" + "a" * 36 + "\n"
    'api_key = "abcdef0123456789abcdef"\n'
    "contact alice@example.com for details\n"
    "-----BEGIN RSA PRIVATE KEY-----\nMIIEow\n-----END RSA PRIVATE KEY-----\n"
)
counts = Counter()
scrubbed = scrub_text(secret_text, counts)
for leaked in ["AKIAIOSFODNN7EXAMPLE", "ghp_" + "a" * 36, "abcdef0123456789abcdef", "alice@example.com", "MIIEow"]:
    assert leaked not in scrubbed, leaked
assert "<AWS_KEY>" in scrubbed and "<EMAIL>" in scrubbed and "<PRIVATE_KEY>" in scrubbed
assert 'api_key = "<SECRET>"' in scrubbed  # the name stays, the value goes
assert counts["aws_key"] == 1 and counts["email"] == 1 and counts["private_key"] == 1

harmless = 'password = "short"\nif (user.token == null) return;\nfor (i = 0; i < n; i++) {}\n'
assert scrub_text(harmless) == harmless  # short values and plain code are not touched

# --- Python files: keep clean, permissively licensed code only ---
from aether.convert import python_file_to_text

code_row = {
    "autogenerated": False, "license": "mit", "alpha_frac": 0.6, "line_max": 40, "path": "pkg/util.py",
    "content": "def double(x):\n    return x * 2\n" * 20,
}
assert python_file_to_text(code_row).startswith("# pkg/util.py\ndef double(x):")
for change in [{"autogenerated": True}, {"license": "gpl-3.0"}, {"content": "x = 1"}, {"alpha_frac": 0.1}, {"line_max": 5000}]:
    assert python_file_to_text({**code_row, **change}) is None, change

# --- C files: C only, permissive licenses, no data dressed up as code ---
from aether.convert import c_file_to_text, textbook_to_text

c_row = {"language": "C", "license": "bsd-3-clause", "path": "src/list.c",
         "code": "int add(int a, int b) {\n    return a + b;\n}\n" * 10}
assert c_file_to_text(c_row).startswith("// src/list.c\nint add(int a, int b) {")
hex_table = "static const unsigned char blob[] = {\n" + "0x00, 0x01, 0x02, 0x03,\n" * 100 + "};\n"
for change in [{"language": "C++"}, {"license": "gpl-2.0"}, {"code": "int x;"}, {"code": hex_table},
               {"code": "int a[] = {" + "1," * 2000 + "};\n"}]:
    assert c_file_to_text({**c_row, **change}) is None, change

# --- textbooks: the markdown, with the runs of blank lines squeezed ---
book = textbook_to_text({"markdown": "\n\n# Pointers\n\n\n\nA pointer holds an address. " * 30})
assert book.startswith("# Pointers\n\nA pointer") and "\n\n\n" not in book
assert textbook_to_text({"markdown": "# Too short"}) is None

print("convert works")
