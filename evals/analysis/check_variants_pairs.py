"""Score every (passage, sentence) pair the sentence-check variants need; save to a JSON file.

Variants (2026-12-21): the current check; sentence plus the next or previous answer sentence;
all three passages joined. Also records how similar each passage is to the sentence (MiniLM),
for the "only the most similar passage may contradict" variant.

Usage (repo root): python evals/analysis/check_variants_pairs.py . artifacts/check_pairs.json
"""

import json
import sys
from pathlib import Path

from opsmind.generation.attribution import split_sentences
from opsmind.generation.verification import NliScorer, hypothesis
from opsmind.retrieval.embeddings import Embedder


def sentences_of(text: str) -> list[str]:
    return [sentence for sentence, _ in split_sentences(text)]


def main(repo: Path, out: Path) -> None:
    lines = (repo / "evals/labelling/sentences_2026-12-09.jsonl").read_text("utf-8").splitlines()
    items = [json.loads(line) for line in lines]
    embedder = Embedder.load()
    pairs, keys, sims, context = [], [], {}, {}
    for item in items:
        premises = [f"{p['document']}. {p['text']}" for p in item["passages"]]
        answer = sentences_of(item["answer"])
        k = answer.index(item["sentence"]) if item["sentence"] in answer else None
        before = answer[k - 1] if k else None
        after = answer[k + 1] if k is not None and k + 1 < len(answer) else None
        context[item["item"]] = [before, after]
        claim = hypothesis(item["sentence"])
        variants = {"base": claim}
        if after:
            variants["next"] = f"{claim} {after}"
        if before:
            variants["prev"] = f"{hypothesis(before)} {item['sentence']}"
        for name, text in variants.items():
            for j, premise in enumerate(premises):
                keys.append((item["item"], name, j))
                pairs.append((premise, text))
        keys.append((item["item"], "multi", 0))
        pairs.append((" ".join(premises), claim))
        vectors = embedder.encode([claim] + [p["text"] for p in item["passages"]])
        sims[item["item"]] = [float(vectors[0] @ v) for v in vectors[1:]]
    print(f"{len(pairs)} pairs", file=sys.stderr)
    scores = NliScorer.load().score(pairs)
    rows = [[*key, *score] for key, score in zip(keys, scores, strict=True)]
    out.write_text(json.dumps({"scores": rows, "sims": sims, "context": context}), "utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
