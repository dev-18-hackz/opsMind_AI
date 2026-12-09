"""Persistent similarity search with ChromaDB, so the index survives restarts."""

from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from opsmind.models import Chunk, SearchHit
from opsmind.retrieval.vector_store import check_top_k, check_vectors

DEFAULT_COLLECTION = "opsmind_chunks"
# Raise when what the index stores changes, so an older index is rebuilt, not misread.
# 2: chunks store the document title; superseded documents are left out by default.
# 3: chunks store classification and provenance (source file, its SHA-256); an index built
#    before that cannot say which passages are private, so it is refused.
INDEX_FORMAT = "3"


class ChromaVectorStore:
    """Stores chunks and their vectors on disk and ranks them by cosine similarity.

    The collection records which embedding model built it. Opening it with a
    different model is refused, because vectors from two models cannot be compared.
    """

    def __init__(
        self,
        path: Path,
        *,
        embedding_model: str,
        embedding_revision: str,
        collection_name: str = DEFAULT_COLLECTION,
    ) -> None:
        self._client = _open_client(path)
        expected = {
            "embedding_model": embedding_model,
            "embedding_revision": embedding_revision,
            "index_format": INDEX_FORMAT,
        }
        self._collection = self._client.get_or_create_collection(
            collection_name,
            embedding_function=None,
            configuration={"hnsw": {"space": "cosine"}},
            metadata=expected,
        )
        recorded = {key: (self._collection.metadata or {}).get(key) for key in expected}
        if recorded != expected:
            raise ValueError(
                f"Collection {collection_name!r} was built with {recorded}, not {expected}. "
                "Rebuild the index with: opsmind index"
            )

    def __len__(self) -> int:
        return self._collection.count()

    def add(self, chunks: Sequence[Chunk], vectors: np.ndarray) -> None:
        """Add chunks with one vector each. Chunk IDs already in the index are rejected."""
        vectors = np.asarray(vectors, dtype=np.float32)
        check_vectors(vectors, expected_rows=len(chunks), dimension=None)

        new_ids = [chunk.chunk_id for chunk in chunks]
        repeated = sorted(chunk_id for chunk_id, count in Counter(new_ids).items() if count > 1)
        if repeated:
            raise ValueError(f"Duplicate chunk IDs: {', '.join(repeated)}.")
        # ChromaDB silently ignores IDs it already has, so check explicitly.
        existing = sorted(self._collection.get(ids=new_ids, include=[])["ids"])
        if existing:
            raise ValueError(f"Duplicate chunk IDs: {', '.join(existing)}.")

        self._collection.add(
            ids=new_ids,
            embeddings=vectors.tolist(),
            documents=[chunk.text for chunk in chunks],
            metadatas=[_chunk_metadata(chunk) for chunk in chunks],
        )

    def all_chunks(self) -> list[Chunk]:
        """Every stored chunk (used to build the outgoing-payload guard)."""
        found = self._collection.get(include=["documents", "metadatas"])
        return [
            _chunk_from(chunk_id, text, meta)
            for chunk_id, text, meta in zip(
                found["ids"], found["documents"], found["metadatas"], strict=True
            )
        ]

    def search(self, query_vector: np.ndarray, *, top_k: int = 3) -> list[SearchHit]:
        """Return up to ``top_k`` hits, most similar first."""
        check_top_k(top_k)
        count = len(self)
        if count == 0:
            return []
        query = np.asarray(query_vector, dtype=np.float32)
        if query.ndim != 1:
            raise ValueError("The query must be a single vector.")
        check_vectors(query[np.newaxis, :], expected_rows=1, dimension=None)

        found = self._collection.query(
            query_embeddings=[query.tolist()],
            n_results=min(top_k, count),
            include=["documents", "metadatas", "distances"],
        )
        rows = zip(
            found["ids"][0],
            found["documents"][0],
            found["metadatas"][0],
            found["distances"][0],
            strict=True,
        )
        return [
            # ChromaDB reports cosine distance; similarity is 1 minus that.
            SearchHit(chunk=_chunk_from(chunk_id, text, meta), score=1.0 - float(dist), rank=rank)
            for rank, (chunk_id, text, meta, dist) in enumerate(rows, start=1)
        ]


def delete_collection(path: Path, collection_name: str = DEFAULT_COLLECTION) -> bool:
    """Delete a collection, whatever model built it. Returns False if it did not exist."""
    client = _open_client(path)
    if collection_name not in {collection.name for collection in client.list_collections()}:
        return False
    client.delete_collection(collection_name)
    return True


def _open_client(path: Path):
    import chromadb
    from chromadb.config import Settings

    return chromadb.PersistentClient(path=str(path), settings=Settings(anonymized_telemetry=False))


def _chunk_metadata(chunk: Chunk) -> dict[str, str | int]:
    return {
        "document_id": chunk.document_id,
        "title": chunk.title,
        "version": chunk.version,
        "section": chunk.section,
        "chunk_index": chunk.chunk_index,
        "start_char": chunk.start_char,
        "end_char": chunk.end_char,
        "classification": chunk.classification,
        "source_path": chunk.source_path,
        "source_sha256": chunk.source_sha256,
    }


def _chunk_from(chunk_id: str, text: str, metadata: dict) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        document_id=str(metadata["document_id"]),
        version=str(metadata["version"]),
        section=str(metadata["section"]),
        chunk_index=int(metadata["chunk_index"]),
        start_char=int(metadata["start_char"]),
        end_char=int(metadata["end_char"]),
        text=text,
        title=str(metadata.get("title", "")),
        # Missing provenance reads as the most restrictive values, never as public.
        classification=str(metadata.get("classification", "unclassified")),
        source_path=str(metadata.get("source_path", "")),
        source_sha256=str(metadata.get("source_sha256", "")),
    )
