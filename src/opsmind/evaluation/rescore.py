"""Score the answers of a saved eval run again, without asking the model again.

Only what depends on the answer's status and wording is re-scored: behaviour, required facts,
forbidden claims and PASS. Retrieval, citations and the meaning check need the passages the
model saw, which older runs did not save; their saved values are left as they were.

The run folder is only read. A question that is missing from the question file, or whose text
changed, is skipped and listed, because the saved answer belongs to a different question.
"""

import json
from collections.abc import Iterable, Sequence
from pathlib import Path

from opsmind.evaluation.dataset import EvalQuestion
from opsmind.evaluation.scoring import score_text
from opsmind.generation.answer import AnswerStatus


def _fraction(found: int, total: int) -> dict:
    return {"found": found, "total": total, "rate": round(found / total, 3) if total else None}


def saved_passed(record: dict) -> bool:
    """PASS as the evaluator of the time decided it, from the saved score."""
    score = record.get("score") or {}
    return bool(
        not record.get("error")
        and score.get("behaviour_correct")
        and not score.get("facts_missing")
        and not score.get("forbidden_found")
    )


def rescore_records(questions: Sequence[EvalQuestion], records: Iterable[dict]) -> dict:
    by_id = {q.id: q for q in questions}
    rows, skipped = [], []
    for record in records:
        question = by_id.get(record["id"])
        if question is None or question.question != record["question"]:
            skipped.append(record["id"])
            continue
        if record.get("error"):
            now = None
        else:
            now = score_text(question, AnswerStatus(record["status"]), record["answer"])
        rows.append(
            {
                "id": question.id,
                "split": question.split,
                "saved": saved_passed(record),
                "now": bool(now and now.passed),
                "facts_missing": list(now.facts_missing) if now else ["(error)"],
                "forbidden_found": list(now.forbidden_found) if now else [],
            }
        )
    by_split: dict[str, list[dict]] = {}
    for row in rows:
        by_split.setdefault(row["split"], []).append(row)
    return {
        "saved": {"passed": _fraction(sum(r["saved"] for r in rows), len(rows))},
        "rescored": {
            "passed": _fraction(sum(r["now"] for r in rows), len(rows)),
            "passed_by_split": {
                split: _fraction(sum(r["now"] for r in members), len(members))
                for split, members in sorted(by_split.items())
            },
        },
        "changed": [r for r in rows if r["saved"] != r["now"]],
        "questions": rows,
        "skipped": skipped,
    }


def rescore_run(folder: Path, questions: Sequence[EvalQuestion]) -> dict:
    results = folder / "results.jsonl"
    if not results.is_file():
        raise FileNotFoundError(f"{results} not found; is {folder} an eval run folder?")
    records = [
        json.loads(line)
        for line in results.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    summary = folder / "summary.json"
    run = json.loads(summary.read_text(encoding="utf-8"))["run"] if summary.is_file() else {}
    return {
        "run": folder.name,
        "answer_model": run.get("answer_model"),
        "saved_with_questions_sha256": run.get("questions_sha256"),
        **rescore_records(questions, records),
    }
