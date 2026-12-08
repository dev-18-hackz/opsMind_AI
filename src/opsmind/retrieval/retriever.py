"""Build the search index from a folder of documents, and search it with plain questions."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from opsmind.ingestion.chunking import chunk_by_section
from opsmind.ingestion.loader import load_directory, select_current
from opsmind.models import Chunk, SearchHit


class TextEncoder(Protocol):
    """Anything that turns texts into unit-length vectors, such as ``Embedder``."""

    def encode(self, texts: Sequence[str]) -> np.ndarray: ...

    def encode_one(self, text: str) -> np.ndarray: ...


class VectorStore(Protocol):
    """Anything that stores chunk vectors and searches them, such as ``ChromaVectorStore``."""

    def add(self, chunks: Sequence[Chunk], vectors: np.ndarray) -> None: ...

    def search(self, query_vector: np.ndarray, *, top_k: int = 3) -> list[SearchHit]: ...


@dataclass(frozen=True)
class IndexReport:
    documents: int
    chunks: int
    skipped: tuple[str, ...] = ()  # superseded documents left out, as "ID vVERSION"


def build_index(
    documents_dir: Path,
    store: VectorStore,
    encoder: TextEncoder,
    *,
    include_superseded: bool = False,
) -> IndexReport:
    """Load the documents in the folder, split them into sections, and add them to the store.

    Superseded versions are left out unless ``include_superseded`` is set, so that an
    old rule is never given to the model as a current one.
    """
    documents = load_directory(documents_dir)
    if not documents:
        raise ValueError(f"No .txt documents found in {documents_dir}.")
    current, superseded = select_current(documents)
    chosen = documents if include_superseded else current
    chunks = [chunk for document in chosen for chunk in chunk_by_section(document)]
    store.add(chunks, encoder.encode([chunk.text for chunk in chunks]))
    skipped = (
        () if include_superseded else tuple(f"{d.document_id} v{d.version}" for d in superseded)
    )
    return IndexReport(documents=len(chosen), chunks=len(chunks), skipped=skipped)


class Retriever:
    """Answers "which passages are most similar to this question?" Not a final answer."""

    def __init__(self, store: VectorStore, encoder: TextEncoder) -> None:
        self._store = store
        self._encoder = encoder

    def search(self, question: str, *, top_k: int = 3) -> list[SearchHit]:
        if not isinstance(question, str) or not question.strip():
            raise ValueError("The question must not be empty.")
        return self._store.search(self._encoder.encode_one(question), top_k=top_k)
