"""Which passages may leave this machine, and the checks that stop the rest.

A passage reaches a model outside this machine (a hosted API, or an Ollama server on
another host) only when two independent checks agree. Both fail closed:

1. ``ProvenancePolicy`` (in ``AnswerService``, before the answer cache and the model):
   each retrieved passage's classification must be allowed, and its source file is read
   again *now*. The file must exist, its text must have the SHA-256 recorded at indexing,
   its classification must be unchanged, and the passage must equal the file's text at
   its recorded offsets. So neither a stale index nor edited index metadata is trusted.
2. ``PayloadGuard`` (inside the generator, just before the HTTP request): the outgoing
   message text is compared with every indexed passage that is *not* verifiably allowed.
   Any shared run of ``SHINGLE_WORDS`` words blocks the request. It needs no provenance
   from the caller, so it also covers code that calls a generator directly.

Classification comes only from each document's ``.meta.json``. Allowed for outside
models by default: ``public`` and ``synthetic``. ``internal`` and ``private`` must be
listed explicitly in the settings; ``unclassified`` can never be allowed.
"""

import ipaddress
import re
from collections.abc import Iterable, Sequence
from pathlib import Path
from urllib.parse import urlparse

from opsmind.generation.base import GenerationError
from opsmind.ingestion.loader import (
    CLASSIFICATIONS,
    document_classification,
    load_document,
    text_sha256,
)
from opsmind.models import Chunk, Document

DEFAULT_OUTSIDE_ALLOWED = ("public", "synthetic")
# Long enough that ordinary phrases rarely match by chance, short enough to catch a
# copied sentence. Passages shorter than this are matched as a whole.
SHINGLE_WORDS = 8
_WORD = re.compile(r"\w+")


class EgressDenied(GenerationError):
    """Passages were stopped before reaching a model outside this machine."""


def allowed_classifications(values: Iterable[str]) -> frozenset[str]:
    """Validate the classifications that may be sent outside; unknown values are errors."""
    allowed = frozenset(values)
    unknown = sorted(allowed - set(CLASSIFICATIONS))
    if unknown:
        raise ValueError(
            f"Unknown classification(s) {', '.join(map(repr, unknown))}; "
            f"choose from {', '.join(CLASSIFICATIONS)} (unclassified can never be allowed)."
        )
    return allowed


def is_local_url(url: str) -> bool:
    """True only for this machine (localhost or a loopback address)."""
    host = urlparse(url).hostname
    if not host:
        return False
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:  # a host name other than localhost
        return False


def provenance_problem(
    chunk: Chunk, allowed: frozenset[str], sources: dict[str, Document | None] | None = None
) -> str | None:
    """Why ``chunk`` may not leave this machine, or None if it may.

    ``sources`` caches documents read during one check, keyed by path.
    """
    if chunk.classification not in allowed:
        return f"classified {chunk.classification}"
    if not chunk.source_path or not chunk.source_sha256:
        return "no recorded source"
    cache = sources if sources is not None else {}
    if chunk.source_path not in cache:
        try:
            cache[chunk.source_path] = load_document(Path(chunk.source_path))
        except (OSError, ValueError):
            cache[chunk.source_path] = None
    document = cache[chunk.source_path]
    if document is None:
        return "source file missing or unreadable (moved or deleted? run: opsmind index)"
    if (document.document_id, document.version) != (chunk.document_id, chunk.version):
        return "source file now holds a different document or version"
    if text_sha256(document.text) != chunk.source_sha256:
        return "source changed since indexing (run: opsmind index)"
    if document_classification(document) != chunk.classification:
        return f"classification is now {document_classification(document)}"
    if document.text[chunk.start_char : chunk.end_char] != chunk.text:
        return "passage differs from its source"
    return None


def _describe(problems: Sequence[tuple[Chunk, str]]) -> str:
    # Name documents and reasons only; never repeat passage text in a message or log.
    return "; ".join(f"{c.document_id} v{c.version} {c.section!r}: {why}" for c, why in problems)


class ProvenancePolicy:
    """Layer 1: retrieved passages must be allowed and match their source files now."""

    def __init__(self, allowed: Iterable[str], *, destination: str) -> None:
        self.allowed = allowed_classifications(allowed)
        self.destination = destination

    def check(self, chunks: Sequence[Chunk]) -> None:
        sources: dict[str, Document | None] = {}
        problems = [
            (chunk, why)
            for chunk in chunks
            if (why := provenance_problem(chunk, self.allowed, sources)) is not None
        ]
        if problems:
            raise EgressDenied(
                f"Refusing to send passages to {self.destination}: {_describe(problems)}. "
                "Use a local model, or allow the classification explicitly in the settings."
            )


def _words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def _shingles(words: Sequence[str]) -> set[str]:
    if len(words) < SHINGLE_WORDS:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i : i + SHINGLE_WORDS]) for i in range(len(words) - SHINGLE_WORDS + 1)}


class PayloadGuard:
    """Layer 2: blocks a request whose text overlaps any passage not cleared for outside use."""

    def __init__(self, denied: Sequence[Chunk], *, description: str) -> None:
        self.description = description
        self.denied_count = len(denied)
        self._long: dict[str, Chunk] = {}
        self._short: dict[str, Chunk] = {}
        for chunk in denied:
            words = _words(chunk.text)
            target = self._short if len(words) < SHINGLE_WORDS else self._long
            for shingle in _shingles(words):
                target.setdefault(shingle, chunk)

    @classmethod
    def from_store(cls, store, allowed: Iterable[str]) -> "PayloadGuard":
        """Deny every indexed passage that is not verifiably allowed (provenance re-checked)."""
        permitted = allowed_classifications(allowed)
        sources: dict[str, Document | None] = {}
        denied = [
            chunk
            for chunk in store.all_chunks()
            if provenance_problem(chunk, permitted, sources) is not None
        ]
        return cls(denied, description=f"index ({len(denied)} passage(s) not cleared)")

    @classmethod
    def unchecked(cls, reason: str) -> "PayloadGuard":
        """An explicit decision to send without comparing against an index (e.g. a smoke test)."""
        if not reason.strip():
            raise ValueError("Say why no index is checked.")
        return cls([], description=f"unchecked: {reason}")

    def check(self, texts: Sequence[str], *, destination: str) -> None:
        words = _words("\n".join(texts))
        hits: dict[str, Chunk] = {}
        for shingle in _shingles(words) if len(words) >= SHINGLE_WORDS else set():
            if shingle in self._long:
                hits.setdefault(self._long[shingle].chunk_id, self._long[shingle])
        padded = f" {' '.join(words)} "
        for shingle, chunk in self._short.items():
            if f" {shingle} " in padded:
                hits.setdefault(chunk.chunk_id, chunk)
        if hits:
            raise EgressDenied(
                f"Refusing to send to {destination}: the request contains text from "
                f"{_describe([(c, 'not cleared for outside models') for c in hits.values()])}. "
                f"A shared run of {SHINGLE_WORDS} or more words counts, so common wording "
                "in a private document can block a public passage; keep documents that may "
                "not leave this machine in a separate index."
            )
