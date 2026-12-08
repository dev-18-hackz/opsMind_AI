import json
from pathlib import Path

import numpy as np
import pytest

from opsmind.ingestion.chunking import chunk_by_section
from opsmind.ingestion.loader import load_document
from opsmind.models import Chunk
from opsmind.retrieval.embeddings import Embedder
from opsmind.retrieval.vector_store import InMemoryVectorStore

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DIR = PROJECT_ROOT / "data" / "sample"
# The retrieval baselines were measured on this one document.
LEAVE_POLICY = SAMPLE_DIR / "nexora_leave_policy_v1.txt"
LEGACY_BASELINE = PROJECT_ROOT / "evals" / "baseline_minilm_development.json"


def make_chunk(chunk_id: str) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        document_id="DOC",
        version="1",
        section=f"Section {chunk_id}",
        chunk_index=0,
        start_char=0,
        end_char=1,
        text=f"Text {chunk_id}",
    )


def unit(*values: float) -> np.ndarray:
    vector = np.array(values, dtype=np.float32)
    return vector / np.linalg.norm(vector)


@pytest.fixture
def store():
    store = InMemoryVectorStore()
    store.add(
        [make_chunk("a"), make_chunk("b"), make_chunk("c")],
        np.stack([unit(1, 0), unit(0, 1), unit(1, 1)]),
    )
    return store


def test_hits_are_ranked_by_similarity(store):
    hits = store.search(unit(1, 0.1), top_k=3)
    assert [hit.chunk.chunk_id for hit in hits] == ["a", "c", "b"]
    assert [hit.rank for hit in hits] == [1, 2, 3]
    assert hits[0].score == pytest.approx(float(unit(1, 0) @ unit(1, 0.1)))


def test_top_k_limits_the_number_of_hits(store):
    assert len(store.search(unit(1, 0), top_k=2)) == 2


def test_top_k_larger_than_the_store_returns_everything(store):
    assert len(store.search(unit(1, 0), top_k=10)) == 3


def test_ties_keep_insertion_order():
    store = InMemoryVectorStore()
    store.add([make_chunk("first"), make_chunk("second")], np.stack([unit(1, 0), unit(1, 0)]))
    assert [hit.chunk.chunk_id for hit in store.search(unit(1, 0))] == ["first", "second"]


def test_empty_store_returns_no_hits():
    assert InMemoryVectorStore().search(unit(1, 0)) == []


def test_chunks_can_be_added_in_several_batches(store):
    store.add([make_chunk("d")], unit(-1, 0)[np.newaxis, :])
    assert len(store) == 4


@pytest.mark.parametrize("top_k", [0, -1, True, 1.5])
def test_invalid_top_k_is_rejected(store, top_k):
    with pytest.raises(ValueError, match="top_k"):
        store.search(unit(1, 0), top_k=top_k)


def test_chunk_and_vector_counts_must_match():
    with pytest.raises(ValueError, match="Expected 2 vectors"):
        InMemoryVectorStore().add([make_chunk("a"), make_chunk("b")], unit(1, 0)[np.newaxis, :])


def test_vectors_must_be_normalized():
    with pytest.raises(ValueError, match="normalized"):
        InMemoryVectorStore().add([make_chunk("a")], np.array([[3.0, 4.0]]))


def test_vectors_must_be_finite():
    with pytest.raises(ValueError, match="NaN"):
        InMemoryVectorStore().add([make_chunk("a")], np.array([[np.nan, 1.0]]))


def test_later_batches_must_keep_the_same_length(store):
    with pytest.raises(ValueError, match="length 2"):
        store.add([make_chunk("d")], unit(1, 0, 0)[np.newaxis, :])


def test_query_must_match_the_stored_length(store):
    with pytest.raises(ValueError, match="length 2"):
        store.search(unit(1, 0, 0))


def test_duplicate_chunk_ids_are_rejected(store):
    with pytest.raises(ValueError, match="Duplicate chunk IDs: a"):
        store.add([make_chunk("a")], unit(1, 0)[np.newaxis, :])


def test_duplicate_ids_within_one_batch_are_rejected():
    with pytest.raises(ValueError, match="Duplicate chunk IDs: x"):
        InMemoryVectorStore().add([make_chunk("x"), make_chunk("x")], np.stack([unit(1, 0)] * 2))


# ---- Integration: reproduce the legacy project's recorded retrieval results. ----


@pytest.mark.integration
def test_matches_the_legacy_retrieval_baseline():
    baseline = json.loads(LEGACY_BASELINE.read_text(encoding="utf-8"))
    embedder = Embedder.load()
    chunks = chunk_by_section(load_document(LEAVE_POLICY))
    store = InMemoryVectorStore()
    store.add(chunks, embedder.encode([chunk.text for chunk in chunks]))

    for case in baseline["cases"]:
        hits = store.search(embedder.encode_one(case["question"]), top_k=3)
        assert [hit.chunk.section for hit in hits] == [
            item["section"] for item in case["top_three"]
        ], case["question"]
        np.testing.assert_allclose(
            [hit.score for hit in hits],
            [item["score_rounded"] for item in case["top_three"]],
            atol=1e-3,
            err_msg=case["question"],
        )
