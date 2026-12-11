"""Compile and test Rust code that uses crates (Axum, Tokio, Serde, thiserror, anyhow ...).

scripts/rust_runner.py compiles one file with plain rustc, which only knows the standard library. Tasks that
use crates need cargo, so this runs them in a small project (data/bench/rust_stack) whose dependencies were
downloaded once (`cargo fetch` there). Everything runs offline, and nothing needs the network: Axum handlers
are tested in-process with tower's `oneshot`, never over a socket.

Compiling the dependencies takes minutes the first time, so there are a few ready-built copies of the project
(data/bench/rust_stack/w0, w1 ...). Every test run takes a free copy, writes its test file there, runs
`cargo test --offline`, and gives the copy back. Safe to call from several threads at once.
"""

import queue
import shutil
import subprocess
import threading
import uuid
from pathlib import Path

PROJECT = Path("data/bench/rust_stack")
COMPILE_SECONDS = 400
RUN_SECONDS = 60

HEADER = "#![allow(unused)]\n"
TEST_IMPORTS = (
    "    use super::*;\n"
    "    use axum::body::Body;\n"
    "    use axum::http::{Request, StatusCode};\n"
    "    use http_body_util::BodyExt;\n"
    "    use tower::ServiceExt;\n"
)

_free = queue.Queue()
_lock = threading.Lock()
_created = 0
_limit = 4


def stack_source(task, body):
    tests = ("\n#[cfg(test)]\nmod tests {\n" + TEST_IMPORTS + "\n    #[tokio::test]\n    async fn check() {\n"
             + task["tests"] + "\n    }\n}\n")
    return HEADER + task["prompt"].rstrip() + body + task.get("after", "") + "\n" + tests


def set_workers(count):
    """How many project copies may exist (each is a few hundred MB once built)."""
    global _limit
    _limit = max(1, count)


def _first_error(text):
    for line in text.splitlines():
        if line.startswith("error") or "panicked" in line or "assertion" in line:
            return line.strip()
    lines = [line for line in text.splitlines() if line.strip()]
    return lines[-1].strip() if lines else "failed"


def _build_copy(index):
    """Worker 0 is built from scratch; the others are copies of it, with their compiled dependencies."""
    folder = PROJECT / f"w{index}"
    if folder.exists():
        return folder
    if index == 0:
        (folder / "src").mkdir(parents=True)
        (folder / "tests").mkdir()
        shutil.copy(PROJECT / "Cargo.toml", folder / "Cargo.toml")
        (folder / "src" / "lib.rs").write_text("")
        (folder / "tests" / "warm.rs").write_text(
            "use axum::Router; use serde::Serialize; use tokio::sync::mpsc; use tower::ServiceExt;\n"
            "use http_body_util::BodyExt; use anyhow::Result; use thiserror::Error; use tracing::info;\n"
            "#[tokio::test] async fn warm() { let _ = Router::<()>::new(); }\n")
        result = subprocess.run(["cargo", "test", "--offline", "--test", "warm", "-q"], cwd=folder,
                                capture_output=True, text=True, timeout=1800)
        if result.returncode != 0:
            shutil.rmtree(folder, ignore_errors=True)
            raise RuntimeError("could not build the dependencies: " + _first_error(result.stdout + result.stderr))
        (folder / "tests" / "warm.rs").unlink()
    else:
        shutil.copytree(_build_copy(0), folder)
    return folder


def _take():
    global _created
    try:
        return _free.get_nowait()
    except queue.Empty:
        pass
    with _lock:
        if _created < _limit:
            index = _created
            _created += 1
            # the copy may take a while: build it outside the lock only when it is index 0 (needed by the rest)
            folder = _build_copy(index)
            return folder
    return _free.get()


def run_stack_task(task, body, folder=None):
    """Compile the finished code and run its test; return (passed, reason)."""
    worker = _take()
    name = f"t_{task['name']}_{uuid.uuid4().hex[:8]}".replace("-", "_")
    source = worker / "tests" / f"{name}.rs"
    try:
        source.write_text(stack_source(task, body))
        try:
            ran = subprocess.run(
                ["cargo", "test", "--offline", "--test", name, "-q"],
                cwd=worker, capture_output=True, text=True, timeout=COMPILE_SECONDS + RUN_SECONDS,
            )
        except subprocess.TimeoutExpired:
            return False, "timeout"
        if ran.returncode == 0:
            return True, ""
        text = ran.stdout + ran.stderr
        if "could not compile" in text or "error[" in text or "\nerror" in text:
            return False, "compile: " + _first_error(ran.stderr or text)[:90]
        return False, "test: " + _first_error(text)[:90]
    finally:
        source.unlink(missing_ok=True)
        _free.put(worker)
