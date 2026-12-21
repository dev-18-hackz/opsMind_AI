"""Oracle experiments (audit §4-D): is a wrong answer caused by retrieval or by the model?

Runs the question set with the configured answer model (as in ``opsmind eval``) under one of
three conditions, changing only which passages the model is given:

- ``retrieved``: the passages search found (the normal pipeline, top 3).
- ``oracle``: exactly the passages the question's reference evidence names, nothing else.
  Questions without reference evidence (off-topic ones) keep the retrieved passages.
- ``retrieved_plus``: the retrieved passages, with any missing reference passage added at
  the end, so the right passage is always there but so is the usual noise.

The reference passages are built from ``data/sample`` with the same loader and chunker as the
index, so superseded versions (travel 1.0, needed by trv-008) are available too. Every
passage still goes through the egress guard. The answer cache is not used. Results are
scored with the current evaluator and saved like an eval run, under artifacts/oracle/.

If retrieved_plus or oracle passes clearly more questions than retrieved, retrieval is the
bottleneck; if not, the model (or the prompt) is.

Groq's free tier allowed 100 requests a day for this model on 2026-12-21, so a run can be
split: ``--ids`` runs only the named questions (for example those that hit the limit), and
``--changed-only`` skips questions whose passages would be the same as in ``retrieved``
(their answer would not change). oracle_compare.py merges the pieces.

Usage (repo root, uses the answer model from .env):
    python evals/analysis/oracle_eval.py retrieved|oracle|retrieved_plus
        [--ids leave-001,exp-008] [--changed-only] [--limit N]
"""

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

from opsmind import cli
from opsmind.config import get_settings
from opsmind.evaluation.dataset import load_questions
from opsmind.evaluation.runner import run_evaluation, summarize, write_report
from opsmind.ingestion.chunking import chunk_by_section
from opsmind.ingestion.loader import load_directory
from opsmind.models import SearchHit

QUESTIONS = Path("evals/questions.jsonl")
CONDITIONS = ("retrieved", "oracle", "retrieved_plus")


class ConditionSearcher:
    """Wraps the real retriever; swaps or adds passages per question."""

    def __init__(self, retriever, condition, questions, chunks):
        self.retriever, self.condition = retriever, condition
        self.reference = {}
        for q in questions:
            places = [e.place() for e in q.evidence]
            found = [chunks[p] for p in dict.fromkeys(places) if p in chunks]
            if len(found) != len(set(places)):
                raise ValueError(f"{q.id}: a reference passage is not in data/sample.")
            self.reference[q.question] = found

    def search(self, question, top_k):
        hits = self.retriever.search(question, top_k=top_k)
        reference = self.reference.get(question, [])
        if self.condition == "retrieved" or not reference:
            return hits
        if self.condition == "oracle":
            return [SearchHit(c, 1.0, n) for n, c in enumerate(reference, start=1)]
        have = {h.chunk.chunk_id for h in hits}
        extra = [c for c in reference if c.chunk_id not in have]
        return list(hits) + [SearchHit(c, 0.0, len(hits) + n) for n, c in enumerate(extra, start=1)]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("condition", choices=CONDITIONS)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--ids", help="Comma-separated question IDs to run (default: all).")
    parser.add_argument(
        "--changed-only",
        action="store_true",
        help="Skip questions whose passages are the same as with 'retrieved'.",
    )
    args = parser.parse_args()

    settings = get_settings()
    questions = load_questions(QUESTIONS)[: args.limit]
    chunks = {
        (c.document_id, c.version, c.section): c
        for document in load_directory(settings.documents_dir)
        for c in chunk_by_section(document)
    }
    loaded = cli.load_answer_service(settings, settings.top_k, use_cache=False)
    if loaded is None:
        return 1
    service, generator = loaded
    retriever = service._searcher
    searcher = ConditionSearcher(retriever, args.condition, questions, chunks)
    service._searcher = searcher
    if args.ids:
        wanted = {i.strip() for i in args.ids.split(",") if i.strip()}
        unknown = wanted - {q.id for q in questions}
        if unknown:
            print(f"Unknown question IDs: {', '.join(sorted(unknown))}", file=sys.stderr)
            return 2
        questions = [q for q in questions if q.id in wanted]
    skipped = []
    if args.changed_only:

        def ids(hits):
            return [h.chunk.chunk_id for h in hits]

        kept = []
        for q in questions:
            same = ids(searcher.search(q.question, settings.top_k)) == ids(
                retriever.search(q.question, top_k=settings.top_k)
            )
            (skipped if same else kept).append(q.id if same else q)
        questions = kept

    model = cli.answer_model_name(settings)
    print(f"Condition {args.condition}, {len(questions)} questions, {model}")
    if skipped:
        print(f"Skipped (same passages as 'retrieved'): {', '.join(skipped)}")
    started = perf_counter()

    def progress(number, total, result):
        mark = "PASS" if result.score and result.score.passed else "fail"
        print(f"  {number:2d}/{total} {result.id:10s} {mark}", flush=True)

    try:
        results = run_evaluation(questions, service.answer, progress=progress)
    finally:
        generator.close()
    summary = summarize(questions, results)
    code, diff = cli.git_state()
    run_info = {
        "experiment": "oracle (audit 4-D)",
        "condition": args.condition,
        "questions_run": [q.id for q in questions],
        "skipped_same_passages": skipped,
        "answer_model": model,
        "seconds": round(perf_counter() - started, 1),
        "provenance": cli.eval_provenance(settings, QUESTIONS, questions, service, code),
    }
    extra = {"code.diff": diff} if diff else None  # git_state gives bytes
    folder = write_report(results, summary, run_info, Path("artifacts/oracle"), extra)
    passed = summary["passed"]
    by_split = {k: f"{v['found']}/{v['total']}" for k, v in summary["passed_by_split"].items()}
    print(f"Passed {passed['found']}/{passed['total']} {json.dumps(by_split)}; saved to {folder}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
