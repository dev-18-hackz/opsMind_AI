"""The question set's answer patterns must reject wrong answers and accept right ones.

Grader regression tests (audit F1). Each probe below once passed the version 1 grader, whose
question file is archived unchanged so its scores stay reproducible.
"""

import hashlib
import json
import re
from pathlib import Path

import pytest

from opsmind.evaluation.dataset import load_questions
from opsmind.evaluation.scoring import score_text
from opsmind.generation.answer import AnswerStatus
from opsmind.ingestion.chunking import chunk_by_section
from opsmind.ingestion.loader import load_directory

PROJECT = Path(__file__).resolve().parents[1]
ARCHIVED_FILE = PROJECT / "evals" / "archive" / "questions_2026-12-08.jsonl"
CURRENT_FILE = PROJECT / "evals" / "questions.jsonl"
SAMPLE_DIR = PROJECT / "data" / "sample"
ARCHIVED_SHA256 = "c1109cec02b4fc4a41066e3138d53621b2b192bb776b4b06dc7757cbfe34b38a"

QUESTIONS = load_questions(CURRENT_FILE)
ANSWERABLE = [q for q in QUESTIONS if q.answerable]
REFERENCES = {
    record["id"]: record["reference_answer"]
    for record in map(json.loads, CURRENT_FILE.read_text(encoding="utf-8").splitlines())
}
GENERIC = ("No, that is not allowed.", "Yes, that is allowed.", "Yes.", "No.")

# Another question's reference answer that also answers this question correctly. Each pair
# was read by hand; any other cross-pass is a grader fault. Keep reasons short and concrete.
CORRECT_ELSEWHERE = {
    ("leave-007", "leave-003"): "names the reporting manager and team coverage",
    ("leave-008", "leave-016"): "states 5 working days before the first leave day",
    ("leave-010", "cross-001"): "states contractors are outside the leave policy",
    ("exp-001", "exp-008"): "states the 30-calendar-day deadline",
    ("exp-003", "trv-010"): "same question, asked from the travel side",
    ("trv-010", "exp-003"): "same question, asked from the expense side",
    ("gift-001", "gift-002"): "states the EUR 50 limit",
    ("gift-001", "gift-006"): "states the EUR 50 limit",
    ("leave-014", "leave-001"): "states at most 5 days carry forward",
    ("leave-014", "leave-015"): "states at most 5 days carry forward",
}


def passes(question, text: str, status: AnswerStatus = AnswerStatus.ANSWERED) -> bool:
    return score_text(question, status, text).passed


def test_the_archived_version_1_question_file_is_unchanged():
    """Version 1 scores in PROGRESS.md and saved runs refer to this exact file."""
    data = ARCHIVED_FILE.read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(data).hexdigest() == ARCHIVED_SHA256


def test_the_current_set_asks_the_same_questions_as_version_1():
    v1 = {q.id: q for q in load_questions(ARCHIVED_FILE)}
    assert [q.id for q in QUESTIONS] == list(v1)
    for question in QUESTIONS:
        old = v1[question.id]
        assert (question.question, question.answerable) == (old.question, old.answerable)
        renamed = {"held_out": "validation"}.get(old.split, old.split)
        assert question.split == renamed, question.id


def test_every_reference_answer_passes():
    for question in QUESTIONS:
        status = AnswerStatus.ANSWERED if question.answerable else AnswerStatus.NOT_COVERED
        assert passes(question, REFERENCES[question.id], status), question.id


@pytest.mark.parametrize("text", GENERIC)
def test_a_content_free_answer_never_passes(text):
    assert [q.id for q in ANSWERABLE if passes(q, text)] == []


def test_flipping_yes_or_no_in_a_reference_makes_it_fail():
    flipped = []
    for question in ANSWERABLE:
        reference = REFERENCES[question.id]
        match = re.match(r"^(Yes|No)\b", reference)
        if match:
            other = {"Yes": "No", "No": "Yes"}[match.group(1)]
            flipped.append((question, other + reference[len(match.group(1)) :]))
    assert len(flipped) >= 20  # the probe must actually exercise the yes/no questions
    assert [q.id for q, text in flipped if passes(q, text)] == []


def test_another_questions_reference_passes_only_where_it_is_really_correct():
    crossed = {
        (q.id, other.id)
        for q in ANSWERABLE
        for other in ANSWERABLE
        if other.id != q.id and passes(q, REFERENCES[other.id])
    }
    assert crossed == set(CORRECT_ELSEWHERE)


def test_the_audited_wrong_gift_card_answer_now_fails():
    """qwen2.5:3b, Step 30: refuses for the wrong reason (gift cards are never allowed)."""
    question = next(q for q in QUESTIONS if q.id == "gift-003")
    answer = (
        "No, you cannot accept a EUR 20 gift card from a client because the maximum value of a "
        "gift that can be accepted is EUR 50 per giver per calendar year [S1]. A gift card "
        "valued at EUR 20 is within this limit, but it must be recorded in the gift register "
        "within 5 working days of receiving it [S2]."
    )
    v1 = next(q for q in load_questions(ARCHIVED_FILE) if q.id == "gift-003")
    assert passes(v1, answer)
    assert not passes(question, answer)
    assert passes(question, "No. Gift cards are cash equivalents and are never accepted.")


@pytest.mark.parametrize(
    ("question_id", "answer"),
    [
        # Correct answers in other words, taken from saved runs; they must keep passing.
        (
            "leave-010",
            "[No] [S1] This policy applies to permanent full-time employees, not contractors.",
        ),
        ("sec-010", "No, you must never share a password with anyone, including IT staff [S2]."),
        ("exp-007", "No, parking and traffic fines are not reimbursed [S1]."),
        ("sec-004", "Yes, it applies to all employees, contractors and temporary staff."),
    ],
)
def test_correct_paraphrases_still_pass(question_id, answer):
    assert passes(next(q for q in QUESTIONS if q.id == question_id), answer)


def test_every_answerable_question_has_reference_evidence_found_verbatim_in_its_section():
    chunks = {
        (c.document_id, c.version, c.section): c.text
        for d in load_directory(SAMPLE_DIR)
        for c in chunk_by_section(d)
    }
    for question in ANSWERABLE:
        assert question.evidence, question.id
        for evidence in question.evidence:
            text = chunks.get(evidence.place())
            assert text is not None, (question.id, evidence.place())
            assert evidence.quote in text, (question.id, evidence.quote)


def test_both_splits_cover_every_document_and_include_refusals():
    documents = {d.document_id for d in load_directory(SAMPLE_DIR)}
    for split in ("development", "validation"):
        chosen = [q for q in QUESTIONS if q.split == split]
        cited = {e.document_id for q in chosen for e in q.evidence}
        assert cited == documents, split
        assert any(not q.answerable for q in chosen), split
