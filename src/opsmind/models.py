"""Core data types shared by ingestion, retrieval and generation."""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Document:
    """A source document and the details that identify it."""

    document_id: str
    title: str
    version: str
    source: str
    text: str
    metadata: dict[str, str] = field(default_factory=dict)
    source_path: str = ""  # absolute path of the text file, to re-check it later


@dataclass(frozen=True)
class Chunk:
    """A contiguous slice of a document with its exact position.

    ``text`` always equals ``document.text[start_char:end_char]``, so any quote
    taken from a chunk can be traced back to the original document.
    """

    chunk_id: str
    document_id: str
    version: str
    section: str
    chunk_index: int
    start_char: int
    end_char: int
    text: str
    title: str = ""  # the document's title, shown to the model next to the passage
    # Provenance, checked before a passage may leave this machine (opsmind.security).
    # The default is the most restrictive: an unknown passage is never sent out.
    classification: str = "unclassified"
    source_path: str = ""  # the document's text file when the chunk was indexed
    source_sha256: str = ""  # SHA-256 of the document's whole text when indexed


@dataclass(frozen=True)
class SearchHit:
    """One search result. ``score`` is cosine similarity (higher is closer), not a confidence."""

    chunk: Chunk
    score: float
    rank: int
