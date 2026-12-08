import json
from pathlib import Path

import pytest

from opsmind.ingestion.loader import load_directory, load_document, metadata_path_for

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DIR = PROJECT_ROOT / "data" / "sample"

VALID_METADATA = {"document_id": "DOC-1", "title": "Test policy", "version": "2.0"}


def write_document(folder: Path, name: str, text: str, metadata: dict | None) -> Path:
    text_path = folder / f"{name}.txt"
    text_path.write_text(text, encoding="utf-8")
    if metadata is not None:
        metadata_path_for(text_path).write_text(json.dumps(metadata), encoding="utf-8")
    return text_path


def test_metadata_file_name_follows_the_document_name():
    assert metadata_path_for(Path("policies/leave.txt")) == Path("policies/leave.meta.json")


def test_loads_text_identity_and_extra_metadata(tmp_path):
    metadata = {**VALID_METADATA, "owner": "HR"}
    path = write_document(tmp_path, "policy", "1. Scope\nEveryone.\n", metadata)

    document = load_document(path)

    assert document.document_id == "DOC-1"
    assert document.title == "Test policy"
    assert document.version == "2.0"
    assert document.source == "policy.txt"
    assert document.text == "1. Scope\nEveryone.\n"
    assert document.metadata == {"owner": "HR"}


def test_missing_metadata_file_is_rejected(tmp_path):
    path = write_document(tmp_path, "policy", "Text.\n", metadata=None)
    with pytest.raises(FileNotFoundError, match=r"policy\.meta\.json"):
        load_document(path)


@pytest.mark.parametrize("field", ["document_id", "title", "version"])
def test_each_required_field_must_be_present(tmp_path, field):
    metadata = {key: value for key, value in VALID_METADATA.items() if key != field}
    path = write_document(tmp_path, "policy", "Text.\n", metadata)
    with pytest.raises(ValueError, match=field):
        load_document(path)


def test_blank_required_field_is_rejected(tmp_path):
    path = write_document(tmp_path, "policy", "Text.\n", {**VALID_METADATA, "version": "  "})
    with pytest.raises(ValueError, match="version"):
        load_document(path)


def test_non_text_extra_values_are_rejected(tmp_path):
    path = write_document(tmp_path, "policy", "Text.\n", {**VALID_METADATA, "pages": 4})
    with pytest.raises(ValueError, match="pages"):
        load_document(path)


def test_directory_is_loaded_in_file_name_order(tmp_path):
    write_document(tmp_path, "b_policy", "B.\n", {**VALID_METADATA, "document_id": "B"})
    write_document(tmp_path, "a_policy", "A.\n", {**VALID_METADATA, "document_id": "A"})
    assert [document.document_id for document in load_directory(tmp_path)] == ["A", "B"]


def test_duplicate_document_id_and_version_are_rejected(tmp_path):
    write_document(tmp_path, "first", "One.\n", VALID_METADATA)
    write_document(tmp_path, "second", "Two.\n", VALID_METADATA)
    with pytest.raises(ValueError, match="DOC-1 version 2.0"):
        load_directory(tmp_path)


def test_missing_directory_is_rejected(tmp_path):
    with pytest.raises(NotADirectoryError):
        load_directory(tmp_path / "does-not-exist")


def test_sample_folder_loads_the_nexora_policies():
    documents = load_directory(SAMPLE_DIR)
    assert sorted((d.document_id, d.version) for d in documents) == [
        ("NEX-FIN-EXP-001", "1.0"),
        ("NEX-FIN-TRAVEL-001", "1.0"),
        ("NEX-FIN-TRAVEL-001", "2.0"),
        ("NEX-HR-LEAVE-001", "1.0"),
        ("NEX-IT-SEC-001", "1.0"),
        ("NEX-LEG-GIFT-001", "1.0"),
    ]
    leave = next(d for d in documents if d.document_id == "NEX-HR-LEAVE-001")
    assert leave.metadata["effective_date"] == "2026-01-01"
    statuses = {(d.document_id, d.version): d.metadata["status"] for d in documents}
    assert statuses[("NEX-FIN-TRAVEL-001", "1.0")] == "superseded"
    assert statuses[("NEX-FIN-TRAVEL-001", "2.0")] == "current"
