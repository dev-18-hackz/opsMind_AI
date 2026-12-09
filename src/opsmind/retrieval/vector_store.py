"""Exact similarity search over chunk vectors held in memory.

This is the reference implementation: simple enough to check by hand, and used
in tests to confirm that faster stores (ChromaDB) return the same results.
"""

from collections import Counter
from collections.abc import Sequence

import numpy as np

from opsmind.models import Chunk, SearchHit

NORM_TOLERANCE = 1e-4


def check_vectors(vectors: np.ndarray, *, expected_rows: int, dimension: int | None) -> None:
    """Raise ValueError unless ``vectors`` is a finite, unit-length 2-D array of the right shape."""
    if vectors.ndim != 2 or vectors.shape[0] != expected_rows:
        raise ValueError(
            f"Expected {expected_rows} vectors in a 2-D array, got shape {vectors.shape}."
        )
    if dimension is not None and vectors.shape[1] != dimension:
        raise ValueError(f"Expected vectors of length {dimension}, got {vectors.shape[1]}.")
    if not np.isfinite(vectors).all():
        raise ValueError("Vectors must not contain NaN or infinity.")
    if not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=NORM_TOLERANCE):
        raise ValueError("Vectors must be normalized to length 1.")


def check_top_k(top_k: int) -> None:
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError("top_k must be a positive whole number.")


class InMemoryVectorStore:
    """Keeps chunks and their vectors in memory and ranks them by cosine similarity."""

    def __init__(self) -> None:
        self._chunks: list[Chunk] = []
        self._vectors: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self._chunks)

    @property
    def dimension(self) -> int | None:
        return None if self._vectors is None else int(self._vectors.shape[1])

    def add(self, chunks: Sequence[Chunk], vectors: np.ndarray) -> None:
        """Add chunks with one vector each, in the same order."""
        vectors = np.asarray(vectors, dtype=np.float32)
        check_vectors(vectors, expected_rows=len(chunks), dimension=self.dimension)

        existing = {chunk.chunk_id for chunk in self._chunks}
        new_ids = [chunk.chunk_id for chunk in chunks]
        repeated = {chunk_id for chunk_id, count in Counter(new_ids).items() if count > 1}
        duplicates = sorted((existing & set(new_ids)) | repeated)
        if duplicates:
            raise ValueError(f"Duplicate chunk IDs: {', '.join(duplicates)}.")

        self._chunks.extend(chunks)
        self._vectors = vectors if self._vectors is None else np.vstack([self._vectors, vectors])

    def all_chunks(self) -> list[Chunk]:
        return list(self._chunks)

    def search(self, query_vector: np.ndarray, *, top_k: int = 3) -> list[SearchHit]:
        """Return up to ``top_k`` hits, most similar first. Ties keep insertion order."""
        check_top_k(top_k)
        if self._vectors is None:
            return []
        query = np.asarray(query_vector, dtype=np.float32)
        if query.ndim != 1:
            raise ValueError("The query must be a single vector.")
        check_vectors(query[np.newaxis, :], expected_rows=1, dimension=self.dimension)

        scores = self._vectors @ query
        order = np.argsort(-scores, kind="stable")[:top_k]
        return [
            SearchHit(chunk=self._chunks[index], score=float(scores[index]), rank=rank)
            for rank, index in enumerate(order, start=1)
        ]
