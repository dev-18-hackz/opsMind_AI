"""Re-derive the retrieved passages per question and the NLI score of every pair.

Reads saved eval runs; changes nothing. Writes artifacts/analysis_pairs.jsonl (git-ignored),
one row per checked sentence, with each passage's document, section and scores.

Usage: python evals/analysis/nli_pairs.py . RUN_FOLDER [RUN_FOLDER ...]
"""

import json
import sys
from pathlib import Path

from opsmind.evaluation.dataset import load_questions
from opsmind.generation.verification import NliScorer, Passage, hypothesis
from opsmind.retrieval.embeddings import Embedder
from opsmind.retrieval.retriever import Retriever, build_index
from opsmind.retrieval.vector_store import InMemoryVectorStore


def main(repo: Path, runs: list[str]) -> None:
    embedder = Embedder.load()
    store = InMemoryVectorStore()
    build_index(repo / "data/sample", store, embedder)
    retriever = Retriever(store, embedder)
    nli = NliScorer.load()
    questions = {q.id: q for q in load_questions(repo / "evals/archive/questions_2026-12-08.jsonl")}
    out_path = repo / "artifacts" / "analysis_pairs.jsonl"
    out_path.parent.mkdir(exist_ok=True)
    with out_path.open("w", encoding="utf-8") as out:
        for run in runs:
            results = repo / "artifacts/evals" / run / "results.jsonl"
            with results.open(encoding="utf-8") as handle:
                for line in handle:
                    out.writelines(rows(json.loads(line), retriever, nli, questions, run))
    print(f"wrote {out_path}")


def rows(result, retriever, nli, questions, run):
    hits = retriever.search(result["question"], top_k=3)
    passages = [
        Passage(f"S{n}", h.chunk.title, h.chunk.version, h.chunk.text)
        for n, h in enumerate(hits, start=1)
    ]
    question = questions[result["id"]]
    for check in result["checks"]:
        sentence = check[4]
        scores = nli.score([(p.premise, hypothesis(sentence)) for p in passages])
        detail = [
            {
                "label": p.label,
                "doc": h.chunk.document_id,
                "section": h.chunk.section,
                "expected": question.is_expected(h.chunk),
                "ent": round(ent, 3),
                "con": round(con, 3),
            }
            for p, h, (ent, con) in zip(passages, hits, scores, strict=True)
        ]
        row = {
            "run": run,
            "id": result["id"],
            "split": result["split"],
            "status": result["status"],
            "logged": check[:4],
            "sentence": sentence,
            "passages": detail,
        }
        yield json.dumps(row, ensure_ascii=False) + "\n"


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2:])
