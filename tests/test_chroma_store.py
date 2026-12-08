from pathlib import Path

import numpy as np
import pytest
from chromadb.errors import InvalidArgumentError

from opsmind.ingestion.chunking import chunk_by_section
from opsmind.ingestion.loader import load_document
from opsmind.models import Chunk
from opsmind.retrieval.chroma_store import ChromaVectorStore
from opsmind.retrieval.embeddings import MODEL_NAME, MODEL_REVISION, Embedder
from opsmind.retrieval.vector_store import InMemoryVectorStore

SAMPLE_DIR = Path(__file__).resolve().parents[1] / "data" / "sample"
# The retrieval baselines were measured on this one document.
LEAVE_POLICY = SAMPLE_DIR / "nexora_leave_policy_v1.txt"


def make_chunk(chunk_id: str, index: int = 0) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        document_id="DOC",
        version="1",
        section=f"Section {chunk_id}",
        chunk_index=index,
        start_char=index * 10,
        end_char=index * 10 + 7,
        text=f"Text {chunk_id}",
        title="Test Policy",
    )


def unit(*values: float) -> np.ndarray:
    vector = np.array(values, dtype=np.float32)
    return vector / np.linalg.norm(vector)


def open_store(path: Path, model: str = "test-model") -> ChromaVectorStore:
    return ChromaVectorStore(path, embedding_model=model, embedding_revision="rev-1")


@pytest.fixture
def store(tmp_path):
    store = open_store(tmp_path)
    store.add(
        [make_chunk("a", 0), make_chunk("b", 1), make_chunk("c", 2)],
        np.stack([unit(1, 0), unit(0, 1), unit(1, 1)]),
    )
    return store


def test_hits_are_ranked_by_similarity(store):
    hits = store.search(unit(1, 0.1), top_k=3)
    assert [hit.chunk.chunk_id for hit in hits] == ["a", "c", "b"]
    assert [hit.rank for hit in hits] == [1, 2, 3]
    assert hits[0].score == pytest.approx(float(unit(1, 0) @ unit(1, 0.1)), abs=1e-5)


def test_chunks_come_back_exactly_as_stored(store):
    assert store.search(unit(0, 1), top_k=1)[0].chunk == make_chunk("b", 1)


def test_index_survives_reopening(store, tmp_path):
    reopened = open_store(tmp_path)
    assert len(reopened) == 3
    assert reopened.search(unit(1, 0), top_k=1)[0].chunk.chunk_id == "a"


def test_reopening_with_a_different_embedding_model_is_refused(store, tmp_path):
    with pytest.raises(ValueError, match="Rebuild the index"):
        open_store(tmp_path, model="another-model")


def test_an_index_built_before_titles_were_stored_must_be_rebuilt(tmp_path):
    from opsmind.retrieval.chroma_store import _open_client

    _open_client(tmp_path).create_collection(
        "opsmind_chunks",
        embedding_function=None,
        metadata={"embedding_model": "test-model", "embedding_revision": "rev-1"},
    )
    with pytest.raises(ValueError, match="opsmind index"):
        open_store(tmp_path)


def test_empty_store_returns_no_hits(tmp_path):
    assert open_store(tmp_path).search(unit(1, 0)) == []


def test_top_k_larger_than_the_store_returns_everything(store):
    assert len(store.search(unit(1, 0), top_k=10)) == 3


def test_existing_chunk_id_is_rejected_and_nothing_is_added(store):
    with pytest.raises(ValueError, match="Duplicate chunk IDs: a"):
        store.add([make_chunk("a"), make_chunk("new")], np.stack([unit(1, 0), unit(0, 1)]))
    assert len(store) == 3


def test_duplicate_ids_within_one_batch_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="Duplicate chunk IDs: x"):
        open_store(tmp_path).add([make_chunk("x"), make_chunk("x")], np.stack([unit(1, 0)] * 2))


@pytest.mark.parametrize("top_k", [0, True])
def test_invalid_top_k_is_rejected(store, top_k):
    with pytest.raises(ValueError, match="top_k"):
        store.search(unit(1, 0), top_k=top_k)


def test_vectors_must_be_normalized(tmp_path):
    with pytest.raises(ValueError, match="normalized"):
        open_store(tmp_path).add([make_chunk("a")], np.array([[3.0, 4.0]]))


def test_vectors_of_a_different_length_are_rejected(store):
    with pytest.raises(InvalidArgumentError, match="dimension"):
        store.add([make_chunk("d")], unit(1, 0, 0)[np.newaxis, :])


def test_gives_the_same_results_as_the_in_memory_reference(tmp_path):
    rng = np.random.default_rng(seed=7)
    vectors = rng.normal(size=(60, 16)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    chunks = [make_chunk(f"c{i}", i) for i in range(60)]

    chroma, reference = open_store(tmp_path), InMemoryVectorStore()
    chroma.add(chunks, vectors)
    reference.add(chunks, vectors)

    for query in vectors[:10]:
        expected = reference.search(query, top_k=5)
        actual = chroma.search(query, top_k=5)
        assert [hit.chunk.chunk_id for hit in actual] == [hit.chunk.chunk_id for hit in expected]
        np.testing.assert_allclose(
            [hit.score for hit in actual], [hit.score for hit in expected], atol=1e-5
        )


@pytest.mark.integration
def test_real_policy_search_matches_the_in_memory_reference(tmp_path):
    embedder = Embedder.load()
    chunks = chunk_by_section(load_document(LEAVE_POLICY))
    vectors = embedder.encode([chunk.text for chunk in chunks])

    chroma = ChromaVectorStore(
        tmp_path, embedding_model=MODEL_NAME, embedding_revision=MODEL_REVISION
    )
    reference = InMemoryVectorStore()
    chroma.add(chunks, vectors)
    reference.add(chunks, vectors)

    question = embedder.encode_one("When do carried-forward leave days expire?")
    assert [hit.chunk for hit in chroma.search(question)] == [
        hit.chunk for hit in reference.search(question)
    ]
