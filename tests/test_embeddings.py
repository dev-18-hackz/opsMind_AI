from pathlib import Path

import numpy as np
import pytest

from opsmind.ingestion.chunking import chunk_by_section
from opsmind.ingestion.loader import load_document
from opsmind.retrieval.embeddings import Embedder

SAMPLE_DIR = Path(__file__).resolve().parents[1] / "data" / "sample"
# The retrieval baselines were measured on this one document.
LEAVE_POLICY = SAMPLE_DIR / "nexora_leave_policy_v1.txt"


class FakeTokenizer:
    """Counts one token per word, plus two special tokens, like a real tokenizer roughly does."""

    def __call__(self, texts, **kwargs):
        return {"input_ids": [[0] * (len(text.split()) + 2) for text in texts]}


class FakeModel:
    max_seq_length = 8

    def __init__(self):
        self.tokenizer = FakeTokenizer()
        self.encode_calls = []

    def encode(self, texts, **kwargs):
        self.encode_calls.append(kwargs)
        return np.ones((len(texts), 3), dtype=np.float64)


@pytest.fixture
def fake_model():
    return FakeModel()


def test_returns_one_float32_row_per_text(fake_model):
    vectors = Embedder(fake_model).encode(["first text", "second text"])
    assert vectors.shape == (2, 3)
    assert vectors.dtype == np.float32


def test_asks_the_model_for_normalized_vectors(fake_model):
    Embedder(fake_model).encode(["some text"])
    assert fake_model.encode_calls[0]["normalize_embeddings"] is True


def test_encode_one_returns_a_single_vector(fake_model):
    assert Embedder(fake_model).encode_one("a question").shape == (3,)


@pytest.mark.parametrize("texts", [[], "a plain string is not a list"])
def test_rejects_empty_input_or_a_bare_string(fake_model, texts):
    with pytest.raises(ValueError, match="non-empty list"):
        Embedder(fake_model).encode(texts)


def test_rejects_blank_text_and_names_its_position(fake_model):
    with pytest.raises(ValueError, match="position 1"):
        Embedder(fake_model).encode(["fine", "   "])


def test_rejects_text_over_the_token_limit_without_encoding(fake_model):
    too_long = "word " * 10  # 10 words + 2 special tokens = 12 > 8
    with pytest.raises(ValueError, match="12 tokens"):
        Embedder(fake_model).encode(["short", too_long])
    assert fake_model.encode_calls == []


# ---- Integration tests: load the real model (about 90 MB, downloaded once). ----


@pytest.fixture(scope="module")
def real_embedder():
    return Embedder.load()


@pytest.fixture(scope="module")
def nexora_chunks():
    return chunk_by_section(load_document(LEAVE_POLICY))


@pytest.mark.integration
def test_real_model_returns_unit_length_384_number_vectors(real_embedder):
    vectors = real_embedder.encode(["Annual leave policy", "Office parking"])
    assert vectors.shape == (2, 384)
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5)


@pytest.mark.integration
@pytest.mark.parametrize(
    ("question", "expected_section"),
    [
        ("How many annual leave days do eligible employees receive?", "2. Annual entitlement"),
        ("How much paid sick leave do employees receive?", "5. Missing information"),
    ],
)
def test_question_is_closest_to_the_section_that_answers_it(
    real_embedder, nexora_chunks, question, expected_section
):
    chunk_vectors = real_embedder.encode([chunk.text for chunk in nexora_chunks])
    scores = chunk_vectors @ real_embedder.encode_one(question)
    assert nexora_chunks[int(np.argmax(scores))].section == expected_section


# ---- Loading: local copy first, download only when missing. ----


@pytest.fixture
def fake_libraries(monkeypatch):
    """Replace sentence-transformers and transformers with tiny stand-ins that record calls."""
    import sys
    import types

    calls = []

    class FakeSentenceTransformer(FakeModel):
        cached = True

        def __init__(self, name, **options):
            calls.append(options["local_files_only"])
            if options["local_files_only"] and not FakeSentenceTransformer.cached:
                raise OSError("not in the local cache")
            super().__init__()

    logging_module = types.SimpleNamespace(disable_progress_bar=lambda: calls.append("quiet"))
    transformers_utils = types.ModuleType("transformers.utils")
    transformers_utils.logging = logging_module
    monkeypatch.setitem(sys.modules, "transformers", types.ModuleType("transformers"))
    monkeypatch.setitem(sys.modules, "transformers.utils", transformers_utils)
    sentence_transformers = types.ModuleType("sentence_transformers")
    sentence_transformers.SentenceTransformer = FakeSentenceTransformer
    monkeypatch.setitem(sys.modules, "sentence_transformers", sentence_transformers)
    return FakeSentenceTransformer, calls


def test_load_uses_the_local_copy_without_going_online(fake_libraries):
    _, calls = fake_libraries
    Embedder.load()
    assert calls == ["quiet", True]


def test_load_downloads_only_when_the_local_copy_is_missing(fake_libraries):
    fake_class, calls = fake_libraries
    fake_class.cached = False
    Embedder.load()
    assert calls == ["quiet", True, False]


def test_load_without_permission_to_download_fails_clearly(fake_libraries):
    fake_class, _ = fake_libraries
    fake_class.cached = False
    with pytest.raises(OSError, match="local cache"):
        Embedder.load(allow_download=False)
