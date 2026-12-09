import json
from dataclasses import replace
from pathlib import Path

import pytest

from opsmind.evaluation.dataset import load_questions
from opsmind.evaluation.scoring import facts_present
from opsmind.ingestion.chunking import chunk_by_section
from opsmind.ingestion.loader import load_directory
from opsmind.models import Chunk

PROJECT = Path(__file__).resolve().parents[1]
# Version 1 checks below keep running against the archived file they were written for.
QUESTIONS_FILE = PROJECT / "evals" / "archive" / "questions_2026-12-08.jsonl"
SAMPLE_DIR = PROJECT / "data" / "sample"

VALID = {
    "id": "q-1",
    "question": "How many days?",
    "answerable": True,
    "split": "development",
    "expected_sections": ["2. Annual entitlement"],
    "required_facts": [{"name": "20 days", "all_of": [r"\b20\b", "days"]}],
    "forbidden": [{"name": "per month", "all_of": ["per month"]}],
}


def write_questions(folder: Path, *records) -> Path:
    path = folder / "questions.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    return path


# ---- The real question file checks itself. ----


def test_the_project_question_file_loads():
    questions = load_questions(QUESTIONS_FILE)
    assert len(questions) >= 60
    assert any(not q.answerable for q in questions)


def test_every_reference_answer_passes_its_own_checks():
    """If a reference answer fails its own patterns, the patterns are wrong, not the model."""
    references = {
        json.loads(line)["id"]: json.loads(line)["reference_answer"]
        for line in QUESTIONS_FILE.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    for question in load_questions(QUESTIONS_FILE):
        reference = references[question.id]
        found = facts_present(question.required_facts, reference)
        assert len(found) == len(question.required_facts), question.id
        assert facts_present(question.forbidden, reference) == (), question.id


# ---- Loading and validation. ----


def test_facts_match_case_insensitively_and_need_every_pattern(tmp_path):
    question = load_questions(write_questions(tmp_path, VALID))[0]
    fact = question.required_facts[0]
    assert fact.found_in("Employees get 20 DAYS.")
    assert not fact.found_in("Employees get 20 weeks.")


def test_split_filter(tmp_path):
    held_out = {**VALID, "id": "q-2", "split": "held_out"}
    path = write_questions(tmp_path, VALID, held_out)
    assert [q.id for q in load_questions(path, split="held_out")] == ["q-2"]


def test_empty_split_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="No questions"):
        load_questions(write_questions(tmp_path, VALID), split="held_out")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"id": ""}, "'id'"),
        ({"answerable": "yes"}, "answerable"),
        ({"split": "test"}, "split"),
        ({"required_facts": []}, "at least one required fact"),
        ({"required_facts": [{"name": "x", "all_of": ["("]}]}, "bad pattern"),
        ({"forbidden": [{"name": "x"}]}, "all_of"),
        ({"expected_sections": "2. Annual"}, "expected_sections"),
    ],
)
def test_invalid_questions_name_the_line_and_field(tmp_path, change, message):
    path = write_questions(tmp_path, {**VALID, **change})
    with pytest.raises(ValueError, match=message) as error:
        load_questions(path)
    assert "line 1" in str(error.value)


def test_duplicate_ids_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="duplicate id 'q-1'"):
        load_questions(write_questions(tmp_path, VALID, VALID))


def test_broken_json_names_the_line(tmp_path):
    path = tmp_path / "questions.jsonl"
    path.write_text(json.dumps(VALID) + "\n{not json\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 2: not valid JSON"):
        load_questions(path)


@pytest.mark.parametrize(
    ("answer", "forbidden"),
    [
        ("Yes, you receive the full 20 days of annual leave for the calendar year.", True),
        ("You are eligible for the full 20 days, prorated.", True),
        ("Since you joined in July, you would not get the full 20 days this year.", False),
        ("No, you won't receive the full 20 days; it is prorated.", False),
    ],
)
def test_leave_009_forbidden_claim_respects_negation(answer, forbidden):
    (question,) = [q for q in load_questions(QUESTIONS_FILE) if q.id == "leave-009"]
    assert bool(facts_present(question.forbidden, answer)) is forbidden


# ---- Which document holds the answer. ----


def test_document_fields_are_read_and_checked(tmp_path):
    record = {**VALID, "document_id": "DOC-1", "document_version": "2.0"}
    question = load_questions(write_questions(tmp_path, record))[0]
    assert (question.document_id, question.document_version) == ("DOC-1", "2.0")
    assert load_questions(write_questions(tmp_path, VALID))[0].document_id is None


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"document_id": ""}, "document_id"),
        ({"document_id": 7}, "document_id"),
        ({"document_version": "2.0"}, "needs a 'document_id'"),
    ],
)
def test_bad_document_fields_are_rejected(tmp_path, change, message):
    with pytest.raises(ValueError, match=message):
        load_questions(write_questions(tmp_path, {**VALID, **change}))


def chunk(document_id: str, version: str, section: str) -> Chunk:
    return Chunk(f"{document_id}:{version}:0", document_id, version, section, 0, 0, 1, "x")


def test_a_section_only_counts_in_the_named_document_and_version(tmp_path):
    record = {**VALID, "document_id": "DOC-1", "document_version": "2.0"}
    question = load_questions(write_questions(tmp_path, record))[0]
    assert question.is_expected(chunk("DOC-1", "2.0", "2. Annual entitlement"))
    assert not question.is_expected(chunk("DOC-1", "1.0", "2. Annual entitlement"))
    assert not question.is_expected(chunk("DOC-2", "2.0", "2. Annual entitlement"))
    assert not question.is_expected(chunk("DOC-1", "2.0", "3. Other"))


def test_without_a_document_any_document_with_that_section_counts(tmp_path):
    question = load_questions(write_questions(tmp_path, VALID))[0]
    assert question.is_expected(chunk("DOC-2", "9", "2. Annual entitlement"))


# ---- The question file matches the sample documents. ----


def test_every_expected_section_exists_in_the_sample_documents():
    """A typo in a section or document name would make retrieval look worse than it is."""
    chunks = [c for d in load_directory(SAMPLE_DIR) for c in chunk_by_section(d)]
    for question in load_questions(QUESTIONS_FILE):
        for section in question.expected_sections:
            single = replace(question, expected_sections=(section,))
            assert any(single.is_expected(c) for c in chunks), (question.id, section)


def test_both_splits_cover_every_document_and_include_refusals():
    questions = load_questions(QUESTIONS_FILE)
    documents = {d.document_id for d in load_directory(SAMPLE_DIR)}
    for split in ("development", "held_out"):
        chosen = [q for q in questions if q.split == split]
        assert {q.document_id for q in chosen if q.document_id} == documents, split
        assert any(not q.answerable for q in chosen), split
