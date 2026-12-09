"""What an evaluation run needs to record so that it can be reproduced and compared.

Every ``opsmind eval`` run saves, next to its results:

* the exact code: full commit, whether the working tree had changes, and those changes
  themselves (``code.diff`` in the run folder) plus untracked files' names and hashes;
* the benchmark: question file hash, number of questions per split;
* the evaluator: ``EVALUATOR_VERSION`` and a hash of the scoring code, so a scoring edit
  that forgot to bump the version is still visible;
* the index: format, chunk count, a fingerprint over every chunk's identity and source
  hash, and the documents in it;
* the prompt: the system prompt text, its hash, and a hash of how passages are laid out;
* the model: backend, name, host, decoding (already recorded), Ollama's model digest;
* the environment: Python and library versions, and any that differ from the
  repository's ``constraints.txt`` (the lock file);
* the egress policy: whether passages left the machine, and which classifications could.

Per question, ``results.jsonl`` records the retrieved passages (chunk ID, rank, score,
source hash, classification) and the generation settings the model server reported.

Historical runs (before this module) keep their original, shorter records.
"""

import hashlib
import importlib.metadata
import json
import platform
import subprocess
from collections.abc import Iterable, Sequence
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

from opsmind.models import Chunk, SearchHit

# Bump whenever scoring.py, dataset.py, runner.py or rescore.py change what a score means, and
# record the change in evals/README.md. v1: the grader as of Step 32 (commit 4de0817).
# v2: reference evidence, all-sections retrieval, re-scoring (2026-12-09). The v1 questions
# are kept in evals/archive/questions_2026-12-08.jsonl.
EVALUATOR_VERSION = "2"
PROVENANCE_VERSION = "1"

_EVALUATOR_FILES = ("scoring.py", "dataset.py", "runner.py", "rescore.py")
_PACKAGES = (
    "opsmind",
    "torch",
    "transformers",
    "sentence-transformers",
    "chromadb",
    "numpy",
    "httpx",
    "pydantic",
    "pydantic-settings",
)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _normalised(data: bytes) -> bytes:
    """Same hash on Windows and Linux checkouts."""
    return data.replace(b"\r\n", b"\n")


def _git(args: Sequence[str], cwd: Path) -> bytes:
    return subprocess.run(
        ["git", *args], cwd=cwd, capture_output=True, check=True, timeout=30
    ).stdout


def git_state(cwd: Path | None = None) -> tuple[dict, bytes]:
    """(record, diff): the commit and uncommitted state of the repository around ``cwd``.

    ``diff`` is ``git diff HEAD`` (staged and unstaged changes to tracked files), empty when
    the tree is clean. Untracked files are listed by name and hash, not copied.
    """
    cwd = Path(cwd or Path.cwd())
    try:
        root = Path(_git(["rev-parse", "--show-toplevel"], cwd).decode().strip())
        commit = _git(["rev-parse", "HEAD"], root).decode().strip()
        diff = _git(["diff", "HEAD", "--binary"], root)
        untracked_names = (
            _git(["ls-files", "--others", "--exclude-standard", "-z"], root).decode().split("\0")
        )
    except (OSError, subprocess.SubprocessError, UnicodeDecodeError):
        return {"available": False}, b""
    untracked = {}
    for name in sorted(n for n in untracked_names if n):
        try:
            untracked[name] = _sha256(_normalised((root / name).read_bytes()))
        except OSError:
            untracked[name] = None
    record = {
        "available": True,
        "commit": commit,
        "dirty": bool(diff) or bool(untracked),
        "diff_sha256": _sha256(_normalised(diff)) if diff else None,
        "diff_file": "code.diff" if diff else None,
        "untracked": untracked,
    }
    return record, diff


def evaluator_identity() -> dict:
    """The evaluator version, and a hash of the code that computes scores."""
    folder = Path(__file__).resolve().parent
    files = {name: _sha256(_normalised((folder / name).read_bytes())) for name in _EVALUATOR_FILES}
    combined = _sha256("".join(f"{n}:{h}\n" for n, h in sorted(files.items())).encode())
    return {"version": EVALUATOR_VERSION, "source_sha256": combined, "files": files}


def benchmark_identity(path: Path, questions: Sequence) -> dict:
    data = Path(path).read_bytes()
    splits: dict[str, int] = {}
    for question in questions:
        splits[question.split] = splits.get(question.split, 0) + 1
    return {
        "file": Path(path).name,
        "sha256": _sha256(data),  # same as the older questions_sha256 field
        "sha256_normalised": _sha256(_normalised(data)),
        "questions": len(questions),
        "by_split": dict(sorted(splits.items())),
        "ids_sha256": _sha256("\n".join(q.id for q in questions).encode()),
    }


def index_identity(chunks: Iterable[Chunk], *, collection: str, index_format: str) -> dict:
    """A fingerprint that changes when any chunk, its source document or its label changes."""
    rows = sorted(
        (c.chunk_id, c.start_char, c.end_char, c.source_sha256, c.classification, _text_hash(c))
        for c in chunks
    )
    documents = sorted(
        {(c.document_id, c.version, c.classification, c.source_sha256) for c in chunks}
    )
    return {
        "available": True,
        "collection": collection,
        "index_format": index_format,
        "chunks": len(rows),
        "fingerprint": _sha256(json.dumps(rows).encode()),
        "documents": [
            {"document_id": d, "version": v, "classification": k, "source_sha256": s}
            for d, v, k, s in documents
        ],
    }


def _text_hash(chunk: Chunk) -> str:
    return _sha256(chunk.text.encode("utf-8"))


def prompt_identity(style: str) -> dict:
    """The system prompt itself, and a hash of how a question and passages are laid out."""
    from opsmind.generation.answer import build_messages, label_sources, system_prompt

    sample = Chunk(
        "DOC:1:0", "DOC", "1", "1. Section", 0, 0, 4, "Text", title="Title", classification="public"
    )
    messages = build_messages("Question?", label_sources([SearchHit(sample, 1.0, 1)]), style)
    layout = json.dumps([[m.role, m.content] for m in messages])
    text = system_prompt(style)
    return {
        "style": style,
        "system_prompt": text,
        "system_prompt_sha256": _sha256(text.encode()),
        "layout_sha256": _sha256(layout.encode()),
    }


CONSTRAINTS_FILE = Path(__file__).resolve().parents[3] / "constraints.txt"


def lock_status(path: Path = CONSTRAINTS_FILE) -> dict:
    """The lock file's hash, and installed packages whose version differs from it.

    Pins whose marker does not apply here, and pinned packages that are not installed, are
    skipped; a local build label such as ``+cpu`` is ignored.
    """
    from packaging.requirements import Requirement
    from packaging.version import Version

    path = Path(path)
    if not path.is_file():
        return {"file": None}
    data = path.read_bytes()
    differs = {}
    for raw in data.decode("utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        requirement = Requirement(line)
        if requirement.marker is not None and not requirement.marker.evaluate():
            continue
        pinned = [s.version for s in requirement.specifier if s.operator == "=="]
        if len(pinned) != 1:
            raise ValueError(f"{path.name}: {line!r} must pin one exact version (==).")
        try:
            installed = importlib.metadata.version(requirement.name)
        except importlib.metadata.PackageNotFoundError:
            continue
        if Version(installed).public != Version(pinned[0]).public:
            differs[requirement.name] = {"pinned": pinned[0], "installed": installed}
    return {
        "file": path.name,
        "sha256": _sha256(_normalised(data)),
        "differs": dict(sorted(differs.items())),
    }


def environment() -> dict:
    versions = {}
    for package in _PACKAGES:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": versions,
        "constraints": lock_status(),
    }


def redact_url(url: str) -> str:
    """Drop a user name or password embedded in a URL (http://user:secret@host)."""
    parts = urlsplit(url)
    if parts.username is None and parts.password is None:
        return url
    host = parts.hostname or ""
    netloc = f"[{host}]" if ":" in host else host
    if parts.port:
        netloc += f":{parts.port}"
    return urlunsplit((parts.scheme, f"***@{netloc}", parts.path, parts.query, parts.fragment))


def retrieved_passages(hits: Iterable[SearchHit]) -> tuple[dict, ...]:
    """Per question: exactly which passages the model was given."""
    return tuple(
        {
            "chunk_id": hit.chunk.chunk_id,
            "rank": hit.rank,
            "score": round(hit.score, 4),
            "source_sha256": hit.chunk.source_sha256,
            "classification": hit.chunk.classification,
        }
        for hit in hits
    )
