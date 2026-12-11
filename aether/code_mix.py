"""The pretraining recipe of Aether Code (Nano 2): where every slice of text comes from.

This is the plan the data steps follow, kept in one place so it can be read, discussed and
changed before anything is downloaded at full size. Nothing here downloads or mixes yet.

Two numbers per source:
  share   how much of the ~10 billion training tokens the slice gets (the slices add up to 1)
  repeat  how many times the model sees the same text at most. Small, high-quality sources
          (docs, official repos, recent apps) are repeated so they count for more; more
          than about 5 times and a model starts memorizing files instead of learning patterns.
"""

TOTAL_TOKENS = 10_000_000_000

# special tokens the 32k tokenizer must reserve (like the chat tokens of Nano 1)
FILE_TOKEN = "<|file|>"  # starts a file inside a repo: <|file|>src/app/app.component.ts\n...
REPO_TOKEN = "<|repo|>"  # starts a repo: <|repo|>owner/name\n, then its files in order
FIM_PREFIX_TOKEN = "<|fim_prefix|>"  # fill-in-the-middle: the code before the gap,
FIM_SUFFIX_TOKEN = "<|fim_suffix|>"  # the code after it,
FIM_MIDDLE_TOKEN = "<|fim_middle|>"  # and then the missing middle, which the model learns to write
CODE_SPECIAL_TOKENS = [REPO_TOKEN, FILE_TOKEN, FIM_PREFIX_TOKEN, FIM_SUFFIX_TOKEN, FIM_MIDDLE_TOKEN]
FIM_RATE = 0.5  # half the code files are turned into fill-in-the-middle examples

SLICES = {  # the plan agreed on 2026-11-25
    "typescript": 0.35,
    "rust": 0.20,
    "web": 0.10,  # HTML, CSS, SCSS
    "shell": 0.06,  # shell scripts, git, Linux and macOS commands
    "docs": 0.05,  # framework docs and the libraries' own repos
    "config": 0.04,  # SQL, JSON, YAML, Dockerfiles
    "markdown": 0.02,
    "english": 0.18,
}

SOURCES = [
    # --- current framework code: the core of the model, repeated the most ---
    dict(name="recent_typescript", slice="typescript", repeat=4,
         path="data/raw/recent/repos*.jsonl", select="TypeScript and web files of recent repos",
         note="Angular 17+, NestJS 10+, TypeORM 0.3; whole repos kept together"),
    dict(name="recent_rust", slice="rust", repeat=4,
         path="data/raw/recent/repos*.jsonl", select="Rust files of recent repos",
         note="Axum, actix-web 4, SQLx, SeaORM, Diesel 2, Tokio, redis"),
    dict(name="official_repos", slice="docs", repeat=4,
         path="data/raw/official/repos.jsonl",
         note="sea-orm, diesel, sqlx, actix-web, axum, tokio, redis-rs, serde, typeorm, nest, ioredis, node-redis"),
    dict(name="framework_docs", slice="docs", repeat=5,
         path="data/raw/samples/docs", note="Angular, NestJS, TypeORM docs, Rust Book, Tokio site"),
    # a book we bought, used for our own private model only: seen once (a small model
    # memorizes text it sees more often), and kept apart so one switch leaves it out of any
    # model that is shared (see PRIVATE_SOURCES)
    dict(name="private_books", slice="docs", repeat=1, path="data/raw/samples/docs",
         note="Programming Rust (data/raw/samples/docs/programming-rust), cleaned by scripts/pdf_book.py"),
    # --- the bulk: clean, permissive, older (about 2022), teaches the languages ---
    dict(name="starcoder_typescript", slice="typescript", repeat=1, path="data/raw/starcoder/typescript.jsonl"),
    dict(name="starcoder_rust", slice="rust", repeat=1, path="data/raw/starcoder/rust.jsonl",
         note="drop files with old Rust idioms (extern crate, try!) where a newer edition is likely"),
    dict(name="starcoder_html", slice="web", repeat=1, path="data/raw/starcoder/html.jsonl"),
    dict(name="starcoder_css", slice="web", repeat=1, path="data/raw/starcoder/css.jsonl"),
    dict(name="commitpack_scss", slice="web", repeat=2, path="data/raw/samples/commits/scss.jsonl",
         note="the whole SCSS part of bigcode/commitpackft (MIT); StarCoderData has no SCSS"),
    dict(name="starcoder_shell", slice="shell", repeat=1, path="data/raw/starcoder/shell.jsonl"),
    dict(name="starcoder_commits", slice="shell", repeat=1, path="data/raw/starcoder/git-commits-cleaned.jsonl",
         note="Conventional Commits first; the 3 shards flagged by the malware scan are never read"),
    dict(name="commitpack_commits", slice="shell", repeat=1, path="data/raw/samples/commits/*.jsonl",
         note="commit messages with their change, all of commitpackft's TypeScript, Rust, shell, "
              "SCSS, Markdown, YAML and Dockerfile commits"),
    dict(name="tldr", slice="shell", repeat=3, path="data/raw/samples/tldr", note="CC BY 4.0, credited"),
    dict(name="starcoder_sql", slice="config", repeat=1, path="data/raw/starcoder/sql.jsonl"),
    dict(name="starcoder_yaml", slice="config", repeat=1, path="data/raw/starcoder/yaml.jsonl"),
    dict(name="starcoder_json", slice="config", repeat=1, path="data/raw/starcoder/json.jsonl",
         note="20% is minified: drop files with very long lines"),
    dict(name="starcoder_dockerfile", slice="config", repeat=2, path="data/raw/starcoder/dockerfile.jsonl"),
    dict(name="starcoder_markdown", slice="markdown", repeat=1, path="data/raw/starcoder/markdown.jsonl"),
    dict(name="fineweb_edu", slice="english", repeat=1, path="data/raw/fineweb_edu_3gb.txt",
         note="the first 650,000 documents of FineWeb-Edu's 10B sample"),
    dict(name="fineweb_edu_more", slice="english", repeat=1, path="data/raw/fineweb_edu_more.txt",
         note="the next 1,000,000 documents"),
]

# sources that must not go into a model that is shared or published (books we only have the right to read)
PRIVATE_SOURCES = {"private_books"}
PRIVATE_DOC_FOLDERS = {"programming-rust", "serde-website", "rust-patterns", "redis-docs", "sea-orm-website",
                       "rust-for-rustaceans", "rust-in-action",
                       "rust-atomics-and-locks", "command-line-rust", "effective-rust", "linux-rust", "ostep"}  # kept out of framework_docs, which is shared-safe

# repos never trained on: the test of "complete this file, does it still compile?"
HELD_OUT_REPOS = 50


def check_plan():
    """The slices add up to everything, and every source belongs to a slice."""
    assert abs(sum(SLICES.values()) - 1) < 1e-9, sum(SLICES.values())
    for source in SOURCES:
        assert source["slice"] in SLICES, source["name"]
        assert 1 <= source["repeat"] <= 5, source["name"]
        assert ("path" in source) != ("dataset" in source), source["name"]
    names = [source["name"] for source in SOURCES]
    assert len(names) == len(set(names)), "source names must be unique"
    return True
