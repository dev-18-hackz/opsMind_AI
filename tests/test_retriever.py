import json
import re
import zlib
from pathlib import Path

import numpy as np
import pytest

from opsmind.retrieval.retriever import IndexReport, Retriever, build_index
from opsmind.retrieval.vector_store import InMemoryVectorStore

SAMPLE_DIR = Path(__file__).resolve().parents[1] / "data" / "sample"


class WordHashEncoder:
    """Tiny stand-in for the real model: texts sharing more words get more similar vectors."""

    def encode(self, texts):
        vectors = np.zeros((len(texts), 64), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in re.findall(r"[a-z]+", text.lower()):
                vectors[row, zlib.crc32(word.encode()) % 64] += 1.0
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    def encode_one(self, text):
        return self.encode([text])[0]


@pytest.fixture
def indexed():
    store, encoder = InMemoryVectorStore(), WordHashEncoder()
    report = build_index(SAMPLE_DIR, store, encoder)
    return report, Retriever(store, encoder)


def test_build_index_reports_documents_and_sections(indexed):
    report, _ = indexed
    assert report == IndexReport(documents=6, chunks=41)


def test_search_returns_the_section_sharing_the_most_words(indexed):
    _, retriever = indexed
    hits = retriever.search("carry forward unused annual leave days expire", top_k=2)
    assert hits[0].chunk.section == "4. Carry-forward"
    assert len(hits) == 2


@pytest.mark.parametrize("question", ["", "   "])
def test_empty_question_is_rejected(indexed, question):
    _, retriever = indexed
    with pytest.raises(ValueError, match="must not be empty"):
        retriever.search(question)


def test_folder_without_documents_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="No .txt documents"):
        build_index(tmp_path, InMemoryVectorStore(), WordHashEncoder())


def test_index_holds_sections_from_every_document(tmp_path):
    for name, text in [("a", "1. Alpha\nAlpha text.\n"), ("b", "1. Beta\nBeta text.\n")]:
        (tmp_path / f"{name}.txt").write_text(text, encoding="utf-8")
        meta = {"document_id": name.upper(), "title": name, "version": "1"}
        (tmp_path / f"{name}.meta.json").write_text(json.dumps(meta), encoding="utf-8")
    store = InMemoryVectorStore()
    assert build_index(tmp_path, store, WordHashEncoder()) == IndexReport(documents=2, chunks=2)
    assert len(store) == 2
