import json
import re

from opsmind.cli import format_summary
from opsmind.evaluation.dataset import EvalQuestion, Fact
from opsmind.evaluation.runner import run_evaluation, summarize, write_report
from opsmind.generation.answer import NOT_COVERED, Answer, AnswerStatus, LabelledSource
from opsmind.generation.base import Generation
from opsmind.models import Chunk, SearchHit

TEXT = (
    "2. Annual entitlement\nEligible employees receive 20 days of annual leave per calendar year."
)
CHUNK = Chunk("D:1:0", "D", "1", "2. Annual entitlement", 0, 0, len(TEXT), TEXT)
SOURCES = (LabelledSource("S1", SearchHit(CHUNK, 0.8, 1)),)

DAYS = EvalQuestion(
    id="days",
    question="How many days?",
    answerable=True,
    expected_sections=("2. Annual entitlement",),
    required_facts=(Fact("20 days", (re.compile(r"\b20 days", re.I),)),),
    forbidden=(),
    split="development",
)
SICK = EvalQuestion("sick", "Sick leave?", False, (), (), (), "held_out", kind="missing")
BROKEN = EvalQuestion("broken", "Crash?", False, (), (), (), "development")


def fake_answer(question: str) -> Answer:
    if question == "Crash?":
        raise RuntimeError("Ollama stopped")
    generation = Generation("x", "fake", 300, 10, 1.5, False)
    if question == "Sick leave?":
        return Answer(question, NOT_COVERED, AnswerStatus.NOT_COVERED, SOURCES, (), (), generation)
    text = "Employees receive 20 days of annual leave per calendar year [S1]."
    return Answer(
        question,
        text,
        AnswerStatus.ANSWERED,
        SOURCES,
        ("S1",),
        (),
        generation,
        evidence=SOURCES,
        search_seconds=0.05,
    )


def test_every_question_is_asked_and_a_failure_does_not_stop_the_run():
    progress = []
    results = run_evaluation(
        [DAYS, BROKEN, SICK], fake_answer, progress=lambda n, total, r: progress.append((n, total))
    )
    assert [r.id for r in results] == ["days", "broken", "sick"]
    assert results[1].status == "error" and "Ollama stopped" in results[1].error
    assert progress == [(1, 3), (2, 3), (3, 3)]
    assert results[0].prompt_tokens == 300


def test_summary_counts():
    questions = [DAYS, BROKEN, SICK]
    summary = summarize(questions, run_evaluation(questions, fake_answer))
    assert summary["questions"] == 3
    assert summary["errors"] == 1
    assert summary["passed"] == {"found": 2, "total": 3, "rate": 0.667}
    assert summary["correct_behaviour"] == {"found": 2, "total": 3, "rate": 0.667}
    assert summary["required_facts"]["found"] == 1
    assert summary["baseline_required_facts"]["found"] == 1
    assert summary["evidence_required_facts"] == {"found": 1, "total": 1, "rate": 1.0}
    assert summary["search_seconds_median"] == 0.025  # 0.05 and 0.0 (the refusal)
    assert summary["supported_citations"] == {"found": 1, "total": 1, "rate": 1.0}
    assert summary["retrieval_hit_at_1"] == {"found": 1, "total": 1, "rate": 1.0}


def test_report_is_written_to_a_new_folder(tmp_path):
    questions = [DAYS, SICK]
    results = run_evaluation(questions, fake_answer)
    folder = write_report(results, summarize(questions, results), {"model": "fake"}, tmp_path)
    lines = (folder / "results.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["id"] for line in lines] == ["days", "sick"]
    report = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    assert report["run"] == {"model": "fake"}
    assert report["summary"]["questions"] == 2


def test_passes_are_grouped_by_split_and_kind_weakest_first():
    questions = [DAYS, BROKEN, SICK]
    summary = summarize(questions, run_evaluation(questions, fake_answer))
    assert summary["passed_by_split"] == {
        "development": {"found": 1, "total": 2, "rate": 0.5},
        "held_out": {"found": 1, "total": 1, "rate": 1.0},
    }
    assert list(summary["passed_by_kind"]) == ["(no kind)", "missing"]
    printed = format_summary(summary)
    assert "Passed by split       development 1/2, held_out 1/1" in printed
    assert "missing" in printed


def test_flagging_is_reported_for_wrong_and_correct_answers():
    from dataclasses import replace

    from opsmind.evaluation.dataset import Fact
    from opsmind.generation.verification import SentenceCheck, Verdict

    full = replace(
        DAYS,
        id="full",
        question="July joiner?",
        forbidden=(Fact("full 20 days", (re.compile(r"full 20", re.I),)),),
    )

    def answers(question: str) -> Answer:
        reply = fake_answer("How many days?")
        if question == "July joiner?":
            check = SentenceCheck("You get the full 20 days.", Verdict.CONTRADICTED, "S1", 0.0, 0.9)
            return replace(
                reply,
                text="You get the full 20 days.",
                status=AnswerStatus.CONTRADICTED,
                checks=(check,),
            )
        return reply

    results = run_evaluation([DAYS, full], answers)
    assert results[1].score.behaviour_correct  # a flagged answer is still an answer
    assert results[1].checks == (("contradicted", "S1", 0.0, 0.9, "You get the full 20 days."),)
    summary = summarize([DAYS, full], results)
    assert summary["wrong_answers_flagged"] == {"found": 1, "total": 1, "rate": 1.0}
    assert summary["correct_answers_flagged"] == {"found": 0, "total": 1, "rate": 0.0}
    assert "Flagged for checking  wrong answers 1/1, correct answers 0/1" in format_summary(summary)


def test_two_reports_in_the_same_second_get_separate_folders(tmp_path, monkeypatch):
    from datetime import UTC, datetime

    import opsmind.evaluation.runner as runner

    class FrozenClock:
        @staticmethod
        def now(tz=None):
            return datetime(2026, 12, 9, 15, 0, 0, tzinfo=UTC)

    monkeypatch.setattr(runner, "datetime", FrozenClock)
    questions = [DAYS]
    results = run_evaluation(questions, fake_answer)
    summary = summarize(questions, results)
    first = write_report(results, summary, {"run": 1}, tmp_path)
    second = write_report(results, summary, {"run": 2}, tmp_path)
    assert (first.name, second.name) == ("20261209T150000Z", "20261209T150000Z-2")
    assert json.loads((first / "summary.json").read_text())["run"] == {"run": 1}
    assert json.loads((second / "summary.json").read_text())["run"] == {"run": 2}
