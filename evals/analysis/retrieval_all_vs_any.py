"""Retrieval recall: any expected section in the top 3 versus all of them.

Usage (repo root): python evals/analysis/retrieval_all_vs_any.py
"""

from pathlib import Path

from opsmind.evaluation.dataset import load_questions
from opsmind.retrieval.embeddings import Embedder
from opsmind.retrieval.retriever import Retriever, build_index
from opsmind.retrieval.vector_store import InMemoryVectorStore


def main() -> None:
    embedder = Embedder.load()
    store = InMemoryVectorStore()
    build_index(Path("data/sample"), store, embedder)
    retriever = Retriever(store, embedder)
    questions = [
        q
        for q in load_questions(Path("evals/archive/questions_2026-12-08.jsonl"))
        if q.expected_sections
    ]
    totals: dict[str, dict[str, int]] = {}
    for q in questions:
        hits = retriever.search(q.question, top_k=3)
        needed = set(q.expected_sections)
        found = {h.chunk.section for h in hits if q.is_expected(h.chunk)}
        t = totals.setdefault(q.split, {"n": 0, "first": 0, "any": 0, "all": 0})
        t["n"] += 1
        t["first"] += bool(hits) and q.is_expected(hits[0].chunk)
        t["any"] += bool(found)
        t["all"] += found == needed
        if found != needed:
            got = [(h.chunk.document_id, h.chunk.section) for h in hits]
            print(q.id, q.split, "needs", sorted(needed), "| got", got)
    for split, t in totals.items():
        print(f"{split}: n={t['n']} first={t['first']} any@3={t['any']} all@3={t['all']}")


if __name__ == "__main__":
    main()
