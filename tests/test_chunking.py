from pathlib import Path

import pytest

from opsmind.ingestion.chunking import HEADER_SECTION, chunk_by_section
from opsmind.models import Document

PROJECT_ROOT = Path(__file__).resolve().parents[1]
NEXORA_POLICY = PROJECT_ROOT / "data" / "sample" / "nexora_leave_policy_v1.txt"

SMALL_TEXT = (
    "Company handbook\n"
    "Version 1\n"
    "\n"
    "1. Scope\n"
    "Applies to everyone. See 2. Leave for details.\n"
    "\n"
    "2. Leave\n"
    "Twenty days per year.\n"
)


def make_document(text: str) -> Document:
    return Document(
        document_id="TEST-001", title="Test", version="1.0", source="test.txt", text=text
    )


def test_splits_at_numbered_headings():
    chunks = chunk_by_section(make_document(SMALL_TEXT))
    assert [chunk.section for chunk in chunks] == [HEADER_SECTION, "1. Scope", "2. Leave"]


def test_number_in_the_middle_of_a_line_is_not_a_heading():
    chunks = chunk_by_section(make_document(SMALL_TEXT))
    assert "See 2. Leave for details." in chunks[1].text


def test_chunks_rebuild_the_document_exactly():
    document = make_document(SMALL_TEXT)
    chunks = chunk_by_section(document)
    assert "".join(chunk.text for chunk in chunks) == document.text


def test_offsets_point_at_the_chunk_text():
    document = make_document(SMALL_TEXT)
    for chunk in chunk_by_section(document):
        assert document.text[chunk.start_char : chunk.end_char] == chunk.text


def test_chunk_ids_are_unique_and_predictable():
    chunks = chunk_by_section(make_document(SMALL_TEXT))
    assert [chunk.chunk_id for chunk in chunks] == [
        "TEST-001:1.0:0",
        "TEST-001:1.0:1",
        "TEST-001:1.0:2",
    ]


def test_document_starting_with_a_heading_has_no_header_chunk():
    chunks = chunk_by_section(make_document("1. Only section\nBody text.\n"))
    assert [chunk.section for chunk in chunks] == ["1. Only section"]


@pytest.mark.parametrize("text", ["", "   \n\t  "])
def test_empty_document_is_rejected(text):
    with pytest.raises(ValueError, match="empty"):
        chunk_by_section(make_document(text))


def test_nexora_policy_has_six_sections():
    document = Document(
        document_id="NEX-HR-LEAVE-001",
        title="Annual Leave Policy",
        version="1.0",
        source=NEXORA_POLICY.name,
        text=NEXORA_POLICY.read_text(encoding="utf-8"),
    )
    assert [chunk.section for chunk in chunk_by_section(document)] == [
        HEADER_SECTION,
        "1. Scope",
        "2. Annual entitlement",
        "3. Request and approval",
        "4. Carry-forward",
        "5. Missing information",
    ]
