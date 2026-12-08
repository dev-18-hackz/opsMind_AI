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
    assert report == IndexReport(documents=5, chunks=34, skipped=("NEX-FIN-TRAVEL-001 v1.0",))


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


def write_document(folder: Path, name: str, document_id: str, version: str, **extra) -> None:
    (folder / f"{name}.txt").write_text(f"1. Rule\n{name} text.\n", encoding="utf-8")
    meta = {"document_id": document_id, "title": f"Title {name}", "version": version, **extra}
    (folder / f"{name}.meta.json").write_text(json.dumps(meta), encoding="utf-8")


def test_superseded_versions_are_left_out_unless_asked_for(tmp_path):
    write_document(tmp_path, "old", "POL", "1.0", status="superseded")
    write_document(tmp_path, "new", "POL", "2.0", status="current")
    store = InMemoryVectorStore()
    report = build_index(tmp_path, store, WordHashEncoder())
    assert report == IndexReport(documents=1, chunks=1, skipped=("POL v1.0",))
    assert [hit.chunk.version for hit in Retriever(store, WordHashEncoder()).search("rule")] == [
        "2.0"
    ]
    everything = build_index(
        tmp_path, InMemoryVectorStore(), WordHashEncoder(), include_superseded=True
    )
    assert everything == IndexReport(documents=2, chunks=2)


def test_two_current_versions_of_one_document_are_rejected(tmp_path):
    write_document(tmp_path, "a", "POL", "1.0")
    write_document(tmp_path, "b", "POL", "2.0", status="current")
    with pytest.raises(ValueError, match="both current versions of POL"):
        build_index(tmp_path, InMemoryVectorStore(), WordHashEncoder())


def test_unknown_status_names_the_file(tmp_path):
    write_document(tmp_path, "draft", "POL", "3.0", status="draft")
    with pytest.raises(ValueError, match="draft.txt: status must be one of current, superseded"):
        build_index(tmp_path, InMemoryVectorStore(), WordHashEncoder())


def test_chunks_carry_the_document_title(tmp_path):
    write_document(tmp_path, "pol", "POL", "1.0")
    store = InMemoryVectorStore()
    build_index(tmp_path, store, WordHashEncoder())
    assert Retriever(store, WordHashEncoder()).search("rule")[0].chunk.title == "Title pol"
