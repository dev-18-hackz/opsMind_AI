"""Compare citation rules on the 150 labelled sentences (2026-12-21).

A citation counts as right when it names a passage that holds the answer according to the
question's reference evidence. Needs the file written by check_variants_pairs.py.

Usage (repo root):
    python evals/analysis/citation_rules_compare.py artifacts/check_pairs.json [SPLIT]
"""

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from opsmind.evaluation.dataset import load_questions
from opsmind.generation.attribution import SUPPORT_THRESHOLD, word_overlap

T = 0.5  # entailment threshold of the check


def main(pairs_path: str, split: str | None) -> None:
    lines = Path("evals/labelling/sentences_2026-12-09.jsonl").read_text("utf-8").splitlines()
    items = [json.loads(line) for line in lines]
    entail: dict[str, list[float]] = defaultdict(list)
    for item, variant, _j, e, _c in json.loads(Path(pairs_path).read_text("utf-8"))["scores"]:
        if variant == "base":
            entail[item].append(e)
    ids = {}
    for meta in Path("data/sample").glob("*.meta.json"):
        d = json.loads(meta.read_text("utf-8"))
        ids[(d["title"], d["version"])] = d["document_id"]
    questions = {q.id: q for q in load_questions(Path("evals/questions.jsonl"))}
    with open("evals/labelling/labels_claude.csv", encoding="utf-8") as handle:
        backed = {r["item"]: r["grounded"] for r in csv.DictReader(handle)}

    def place(passage):
        title, version = passage["document"].rsplit(" (version ", 1)
        version = version.rstrip(")")
        return ids[(title, version)], version, passage["text"].strip().splitlines()[0].strip()

    def rules(item):
        e = entail[item["item"]]
        texts = []
        for p in item["passages"]:
            title, version = p["document"].rsplit(" (version ", 1)
            texts.append(f"{title} version {version.rstrip(')')}\n{p['text']}")
        overlap = [word_overlap(item["sentence"], t) for t in texts]
        best_e = max(range(len(e)), key=lambda j: e[j])
        best_o = max(range(len(overlap)), key=lambda j: overlap[j])  # ties: higher rank
        confirmed = best_e if e[best_e] >= T else None
        overlapping = best_o if overlap[best_o] >= SUPPORT_THRESHOLD else None
        return {
            "confirmed only (Step 30 to 2026-12-20)": confirmed,
            "best entailment, always": best_e,
            "word overlap (adopted 2026-12-21)": overlapping,
            "confirmed, else word overlap": confirmed if confirmed is not None else overlapping,
            "best entailment if overlap passes": best_e if overlapping is not None else None,
        }

    counts: dict[str, Counter] = defaultdict(Counter)
    for item in items:
        question = questions[item["question_id"]]
        if split and question.split != split:
            continue
        needed = question.needed_passages()
        right = {
            j
            for j, p in enumerate(item["passages"])
            if (place(p) if question.evidence else place(p)[2]) in needed
        }
        for name, cited in rules(item).items():
            if backed[item["item"]] != "yes":
                counts[name]["not backed, cited" if cited is not None else "not backed, none"] += 1
            elif cited is None:
                counts[name]["backed, none"] += 1
            else:
                counts[name]["backed, right" if cited in right else "backed, wrong"] += 1
    keys = ("backed, right", "backed, wrong", "backed, none", "not backed, cited")
    for name, c in counts.items():
        print(f"{name:40s} " + " | ".join(f"{k} {c[k]}" for k in keys))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
