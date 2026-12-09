"""Run evaluation questions through the answer service, then summarise and save the results."""

import hashlib
import json
import statistics
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

from opsmind.evaluation.dataset import EvalQuestion
from opsmind.evaluation.provenance import retrieved_passages
from opsmind.evaluation.scoring import Score, score_answer
from opsmind.generation.answer import Answer


@dataclass(frozen=True)
class QuestionResult:
    id: str
    question: str
    answerable: bool
    status: str
    answer: str
    score: Score
    seconds: float
    model_seconds: float
    prompt_tokens: int
    output_tokens: int
    error: str | None = None
    search_seconds: float = 0.0  # until the passages could be shown
    kind: str = ""
    split: str = ""
    # Meaning check per sentence: (verdict, label, entailment, contradiction, sentence).
    checks: tuple[tuple, ...] = ()
    # Which passages the model was given (chunk ID, rank, score, source hash, classification).
    retrieved: tuple[dict, ...] = ()
    # What the model server reported using (decoding, host, served model, digest ...).
    generation_settings: dict = field(default_factory=dict)


def run_evaluation(
    questions: Sequence[EvalQuestion],
    answer: Callable[[str], Answer],
    *,
    progress: Callable[[int, int, QuestionResult], None] | None = None,
) -> list[QuestionResult]:
    """Ask every question once. A question that fails is recorded, and the run continues."""
    results = []
    for number, question in enumerate(questions, start=1):
        started = perf_counter()
        try:
            reply = answer(question.question)
        except Exception as error:  # one failure must not lose the whole run
            result = _failed(question, error, perf_counter() - started)
        else:
            g = reply.generation
            result = QuestionResult(
                id=question.id,
                question=question.question,
                answerable=question.answerable,
                status=reply.status.value,
                answer=reply.text,
                score=score_answer(question, reply),
                seconds=perf_counter() - started,
                model_seconds=g.seconds if g else 0.0,
                prompt_tokens=g.prompt_tokens if g else 0,
                output_tokens=g.output_tokens if g else 0,
                search_seconds=reply.search_seconds,
                kind=question.kind,
                split=question.split,
                checks=tuple(
                    (
                        c.verdict.value,
                        c.label,
                        round(c.entailment, 3),
                        round(c.contradiction, 3),
                        c.sentence,
                    )
                    for c in reply.checks
                ),
                retrieved=retrieved_passages(s.hit for s in reply.sources),
                generation_settings=dict(g.settings) if g else {},
            )
        results.append(result)
        if progress:
            progress(number, len(questions), result)
    return results


def _failed(question: EvalQuestion, error: Exception, seconds: float) -> QuestionResult:
    empty = Score(False, (), tuple(f.name for f in question.required_facts), (), (), (), None, ())
    return QuestionResult(
        question.id,
        question.question,
        question.answerable,
        "error",
        "",
        empty,
        seconds,
        0.0,
        0,
        0,
        error=f"{type(error).__name__}: {error}",
        kind=question.kind,
        split=question.split,
    )


def summarize(questions: Sequence[EvalQuestion], results: Sequence[QuestionResult]) -> dict:
    """Totals across the run. Fractions are given as found/total so small samples stay visible."""
    answerable = [r for r in results if r.answerable]
    retrieval = [
        (q, r)
        for q, r in zip(questions, results, strict=True)
        if q.needed_passages() and not r.error
    ]
    citations = [c for r in results for c in r.score.citations]
    timed = [r.seconds for r in results if not r.error]
    facts_total = sum(len(r.score.facts_found) + len(r.score.facts_missing) for r in answerable)
    return {
        "questions": len(results),
        "errors": sum(1 for r in results if r.error),
        "passed": _fraction(sum(r.score.passed for r in results), len(results)),
        "correct_behaviour": _fraction(
            sum(r.score.behaviour_correct for r in results), len(results)
        ),
        "answerable_answered": _fraction(
            sum(r.score.behaviour_correct for r in answerable), len(answerable)
        ),
        "unanswerable_refused": _fraction(
            sum(r.score.behaviour_correct for r in results if not r.answerable),
            len(results) - len(answerable),
        ),
        "required_facts": _fraction(sum(len(r.score.facts_found) for r in answerable), facts_total),
        "baseline_required_facts": _fraction(
            sum(len(r.score.baseline_facts_found) for r in answerable), facts_total
        ),
        "evidence_required_facts": _fraction(
            sum(len(r.score.evidence_facts_found) for r in answerable), facts_total
        ),
        "forbidden_claims": sum(len(r.score.forbidden_found) for r in results),
        "supported_citations": _fraction(sum(c.supported for c in citations), len(citations)),
        "uncited_sentences": sum(len(r.score.uncited_sentences) for r in results),
        "retrieval_hit_at_1": _fraction(
            sum(r.score.expected_section_rank == 1 for _, r in retrieval), len(retrieval)
        ),
        "retrieval_hit_at_k": _fraction(
            sum(r.score.expected_section_rank is not None for _, r in retrieval), len(retrieval)
        ),
        # Every needed section among the passages, not just one of them (evaluator v2).
        "retrieval_all_at_k": _fraction(
            sum(
                r.score.needed_total > 0 and r.score.needed_found == r.score.needed_total
                for _, r in retrieval
            ),
            len(retrieval),
        ),
        "seconds_median": round(statistics.median(timed), 2) if timed else None,
        "seconds_max": round(max(timed), 2) if timed else None,
        "search_seconds_median": (
            round(statistics.median(searched), 3) if (searched := _searched(results)) else None
        ),
        **_flagging(results),
        "passed_by_split": _passed_by(results, lambda r: r.split),
        "passed_by_kind": _passed_by(results, lambda r: r.kind or "(no kind)"),
    }


def _passed_by(results: Sequence[QuestionResult], group: Callable[[QuestionResult], str]) -> dict:
    """Passed questions per group, weakest group first, so problem areas stand out."""
    groups: dict[str, list[QuestionResult]] = {}
    for result in results:
        groups.setdefault(group(result), []).append(result)
    fractions = {
        name: _fraction(sum(r.score.passed for r in members), len(members))
        for name, members in groups.items()
    }
    return dict(sorted(fractions.items(), key=lambda item: (item[1]["rate"], item[0])))


FLAGGED = ("partly_supported", "unsupported", "contradicted")


def _flagging(results: Sequence[QuestionResult]) -> dict:
    """How often answers were flagged for checking, for wrong and for correct answers.

    "Wrong" means the answer makes a forbidden claim; "correct" means it passed.
    A good check flags the first and leaves the second alone.
    """
    answered = [r for r in results if r.answerable and r.score.behaviour_correct]
    wrong = [r for r in answered if r.score.forbidden_found]
    correct = [r for r in answered if r.score.passed]
    return {
        "wrong_answers_flagged": _fraction(sum(r.status in FLAGGED for r in wrong), len(wrong)),
        "correct_answers_flagged": _fraction(
            sum(r.status in FLAGGED for r in correct), len(correct)
        ),
    }


def _searched(results: Sequence[QuestionResult]) -> list[float]:
    return [r.search_seconds for r in results if not r.error]


def _fraction(found: int, total: int) -> dict:
    return {"found": found, "total": total, "rate": round(found / total, 3) if total else None}


def write_report(
    results: Sequence[QuestionResult],
    summary: dict,
    run_info: dict,
    out_root: Path,
    extra_files: dict[str, bytes] | None = None,
) -> Path:
    """Save results.jsonl, summary.json and any ``extra_files`` in a new time-stamped folder."""
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out_root.mkdir(parents=True, exist_ok=True)
    # Two runs finishing in the same second must not lose results or overwrite each other.
    for attempt in range(1, 1000):
        folder = out_root / (stamp if attempt == 1 else f"{stamp}-{attempt}")
        try:
            folder.mkdir()
            break
        except FileExistsError:
            continue
    else:
        raise FileExistsError(f"No free folder name for {stamp} in {out_root}.")
    with (folder / "results.jsonl").open("w", encoding="utf-8") as handle:
        for result in results:
            handle.write(json.dumps(asdict(result), ensure_ascii=False) + "\n")
    report = {"run": run_info, "summary": summary}
    (folder / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for name, data in (extra_files or {}).items():
        (folder / name).write_bytes(data)
    return folder


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
