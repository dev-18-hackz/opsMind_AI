"""Evaluator v2 mechanics: gold evidence, all-sections retrieval and re-scoring saved runs."""

import json
from pathlib import Path

import pytest

from opsmind.cli import main
from opsmind.evaluation.dataset import load_questions
from opsmind.evaluation.rescore import rescore_records, saved_passed
from opsmind.evaluation.runner import run_evaluation, summarize
from opsmind.evaluation.scoring import score_answer
from opsmind.generation.answer import Answer, AnswerStatus, LabelledSource
from opsmind.models import Chunk, SearchHit

LEAVE_SCOPE = ("LEAVE", "1.0", "1. Scope")
SEC_SCOPE = ("SEC", "1.0", "1. Scope")
CROSS = {
    "id": "cross",
    "question": "Do contractors follow both policies?",
    "answerable": True,
    "split": "validation",
    "required_facts": [{"name": "leave excludes", "all_of": ["outside"]}],
    "evidence": [
        {"document_id": d, "version": v, "section": s, "quote": "q"}
        for d, v, s in (LEAVE_SCOPE, SEC_SCOPE)
    ],
}


def write(folder: Path, *records, name: str = "questions.jsonl") -> Path:
    path = folder / name
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return path


def chunk(document_id: str, version: str, section: str) -> Chunk:
    return Chunk(f"{document_id}:{version}:{section}", document_id, version, section, 0, 0, 1, "x")


def answer_with(*places, text: str = "Outside the leave policy [S1].") -> Answer:
    sources = tuple(
        LabelledSource(f"S{n}", SearchHit(chunk(*place), 0.5, n))
        for n, place in enumerate(places, start=1)
    )
    return Answer("q", text, AnswerStatus.ANSWERED, sources, ("S1",), (), None)


# ---- Gold evidence in the question file ----


def test_evidence_names_the_places_and_any_other_document_does_not_count(tmp_path):
    question = load_questions(write(tmp_path, CROSS))[0]
    assert question.needed_passages() == {LEAVE_SCOPE, SEC_SCOPE}
    assert question.expected_sections == ("1. Scope",)
    assert question.document_id is None  # two documents
    assert question.is_expected(chunk(*SEC_SCOPE))
    assert not question.is_expected(chunk("EXP", "1.0", "1. Scope"))  # v1 accepted this
    assert not question.is_expected(chunk("LEAVE", "2.0", "1. Scope"))


def test_single_document_evidence_sets_the_document(tmp_path):
    record = {**CROSS, "evidence": CROSS["evidence"][:1]}
    question = load_questions(write(tmp_path, record))[0]
    assert (question.document_id, question.document_version) == ("LEAVE", "1.0")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"expected_sections": ["1. Scope"]}, "either 'evidence' or 'expected_sections'"),
        ({"document_id": "LEAVE"}, "not both"),
        ({"evidence": [{"document_id": "LEAVE", "section": "1. Scope", "quote": "q"}]}, "version"),
        ({"evidence": [{**CROSS["evidence"][0], "quote": " "}]}, "non-empty"),
        ({"evidence": "LEAVE"}, "must be a list"),
        ({"split": "test"}, "'split' must be one of development, held_out, validation"),
    ],
)
def test_bad_evidence_is_rejected(tmp_path, change, message):
    with pytest.raises(ValueError, match=message):
        load_questions(write(tmp_path, {**CROSS, **change}))


# ---- Retrieval: one needed section is not enough ----


def test_half_the_evidence_is_a_hit_but_not_complete(tmp_path):
    question = load_questions(write(tmp_path, CROSS))[0]
    half = score_answer(question, answer_with(("EXP", "1.0", "1. Scope"), LEAVE_SCOPE))
    assert (half.expected_section_rank, half.needed_found, half.needed_total) == (2, 1, 2)
    full = score_answer(question, answer_with(SEC_SCOPE, LEAVE_SCOPE, LEAVE_SCOPE))
    assert (full.expected_section_rank, full.needed_found, full.needed_total) == (1, 2, 2)


def test_the_summary_counts_complete_retrieval_separately(tmp_path):
    question = load_questions(write(tmp_path, CROSS))[0]
    replies = iter([answer_with(LEAVE_SCOPE), answer_with(LEAVE_SCOPE, SEC_SCOPE)])
    results = run_evaluation([question, question], lambda _: next(replies))
    summary = summarize([question, question], results)
    assert summary["retrieval_hit_at_k"]["found"] == 2
    assert summary["retrieval_all_at_k"] == {"found": 1, "total": 2, "rate": 0.5}


# ---- Re-scoring saved answers ----


def saved(qid, question, answer, *, status="answered", passed=True, error=None):
    return {
        "id": qid,
        "question": question,
        "status": status,
        "answer": answer,
        "error": error,
        "score": {
            "behaviour_correct": passed,
            "facts_missing": [] if passed else ["x"],
            "forbidden_found": [],
        },
    }


def test_rescoring_uses_the_new_gold_and_skips_changed_questions(tmp_path):
    question = load_questions(write(tmp_path, CROSS))[0]
    records = [
        saved("cross", CROSS["question"], "Yes, both apply."),  # v1 passed, now fails
        saved("cross", "A reworded question?", "Outside."),  # not the same question
        saved("gone", "Removed?", "Outside."),
        saved("cross", CROSS["question"], "", status="error", error="boom", passed=False),
    ]
    report = rescore_records([question], records)
    assert report["skipped"] == ["cross", "gone"]
    assert report["saved"]["passed"] == {"found": 1, "total": 2, "rate": 0.5}
    assert report["rescored"]["passed"] == {"found": 0, "total": 2, "rate": 0.0}
    assert report["rescored"]["passed_by_split"]["validation"]["total"] == 2
    assert [c["id"] for c in report["changed"]] == ["cross"]
    assert report["changed"][0]["facts_missing"] == ["leave excludes"]
    assert report["questions"][1]["facts_missing"] == ["(error)"]


def test_a_saved_error_never_counts_as_passed():
    assert not saved_passed(saved("a", "A?", "", error="boom"))
    assert saved_passed(saved("a", "A?", "fine"))


def test_the_rescore_command_reads_runs_and_writes_elsewhere(tmp_path, capsys):
    questions = write(tmp_path, CROSS)
    run = tmp_path / "runs" / "20261208T000000Z"
    run.mkdir(parents=True)
    write(run, saved("cross", CROSS["question"], "Yes, both apply."), name="results.jsonl")
    (run / "summary.json").write_text(json.dumps({"run": {"answer_model": "m"}}), "utf-8")
    before = {p.name: p.read_bytes() for p in run.iterdir()}

    out = tmp_path / "rescores"
    code = main(["rescore", str(run), "--questions", str(questions), "--out", str(out)])

    assert code == 0
    assert {p.name: p.read_bytes() for p in run.iterdir()} == before  # history untouched
    report = json.loads((out / "20261208T000000Z.json").read_text("utf-8"))
    assert report["evaluator"]["version"] == "2"
    assert report["benchmark"]["sha256"]
    printed = capsys.readouterr().out
    assert "passed when saved 1/1, now 0/1 (evaluator 2)" in printed
    assert "cross: PASS -> FAIL (missing: leave excludes)" in printed
