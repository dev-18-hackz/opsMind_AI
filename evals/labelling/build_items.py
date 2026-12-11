"""Build the sentence set for hand labelling of the meaning check (audit §4-E).

Takes every sentence the meaning check judged in the given saved runs, removes repeats (same
question and same sentence), and writes one item per sentence with what a labeller needs:
the question, the whole answer, and the passages the model was given. The check's verdicts,
scores, citations (OpsMind cites only sentences the check confirms), the run and the model are
left out on purpose, so labels stay independent of them;
`score_labels.py` looks them up again from the runs.

The passages were not saved in these runs, so retrieval is run again (same documents, pinned
embedding model, top 3). The audit confirmed this reproduces the logged NLI scores exactly.

Usage (repo root):
    python evals/labelling/build_items.py OUT.jsonl RUN_FOLDER [RUN_FOLDER ...]
"""

import json
import random
import re
import sys
from pathlib import Path

from opsmind.evaluation.dataset import load_questions
from opsmind.evaluation.label_scoring import item_id
from opsmind.retrieval.embeddings import Embedder
from opsmind.retrieval.retriever import Retriever, build_index
from opsmind.retrieval.vector_store import InMemoryVectorStore

SEED = 20261209  # fixed shuffle, so items from one model or question do not sit together
TOP_K = 3  # the runs used top_k 3
# OpsMind cites a sentence only when the meaning check confirms it, so citations in the saved
# answer would reveal the verdict. They are removed before the labeller sees the answer.
CITATION = re.compile(r"\s*\[S\d+(?:\s*[,;]\s*S\d+)*\]")


def without_citations(text: str) -> str:
    return CITATION.sub("", text).strip()


def collect(runs: list[Path]) -> dict[tuple[str, str], dict]:
    """First occurrence of each (question, sentence), with the answer it came from."""
    found: dict[tuple[str, str], dict] = {}
    for run in runs:
        for line in (run / "results.jsonl").read_text(encoding="utf-8").splitlines():
            result = json.loads(line)
            for check in result.get("checks", []):
                key = (result["id"], check[4])
                found.setdefault(
                    key,
                    {"question": result["question"], "answer": result["answer"]},
                )
    return found


def main(out: Path, runs: list[Path]) -> None:
    embedder = Embedder.load()
    store = InMemoryVectorStore()
    build_index(Path("data/sample"), store, embedder)
    retriever = Retriever(store, embedder)
    splits = {q.id: q.split for q in load_questions(Path("evals/questions.jsonl"))}

    items = []
    for (question_id, sentence), seen in collect(runs).items():
        hits = retriever.search(seen["question"], top_k=TOP_K)
        items.append(
            {
                "item": item_id(question_id, sentence),
                "question_id": question_id,
                "split": splits[question_id],
                "question": seen["question"],
                "sentence": without_citations(sentence),
                "answer": without_citations(seen["answer"]),
                "passages": [
                    {
                        "label": f"S{n}",
                        "document": f"{h.chunk.title} (version {h.chunk.version})",
                        "text": h.chunk.text,
                    }
                    for n, h in enumerate(hits, start=1)
                ],
            }
        )
    random.Random(SEED).shuffle(items)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        "".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items), encoding="utf-8"
    )
    print(f"wrote {len(items)} items to {out}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), [Path(p) for p in sys.argv[2:]])
