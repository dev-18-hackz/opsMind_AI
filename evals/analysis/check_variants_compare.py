"""Compare sentence-check variants with the hand labels, per split (2026-12-21).

Needs the file written by check_variants_pairs.py and the four labelled runs. First checks
that the "current check" variant reproduces every logged verdict.

Usage (repo root): python evals/analysis/check_variants_compare.py artifacts/check_pairs.json
"""

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

from opsmind.evaluation.label_scoring import confusion

sys.path.insert(0, "evals/labelling")
from score_labels import verdicts  # noqa: E402

T = 0.5  # the product's thresholds
RUNS = ("20261208T194127Z", "20261208T195521Z", "20261208T221933Z", "20261208T222240Z")
LABELS = (
    ("Claude backed", "claude", "grounded"),
    ("Claude true", "claude", "correct"),
    ("Tushar true", "tushar", "correct"),
)


def load(path: str):
    data = json.loads(Path(path).read_text("utf-8"))
    scores: dict[str, dict[str, list]] = defaultdict(dict)
    for item, variant, _passage, entail, contra in data["scores"]:
        scores[item].setdefault(variant, []).append((entail, contra))
    return scores, data["sims"]


def variants(scores, sims):
    def entailed(i, name):
        return name in scores[i] and max(e for e, _ in scores[i][name]) >= T

    def current(i):
        row = scores[i]["base"]
        if max(e for e, _ in row) >= T:
            return "confirmed"
        return "contradicted" if max(c for _, c in row) >= T else "not_confirmed"

    def topical(i):  # only the passage most like the sentence may contradict
        row = scores[i]["base"]
        if max(e for e, _ in row) >= T:
            return "confirmed"
        j = max(range(len(row)), key=lambda k: sims[i][k])
        return "contradicted" if row[j][1] >= T else "not_confirmed"

    def with_context(rule, names):  # confirmed if the sentence with a neighbour is entailed
        def verdict(i):
            first = rule(i)
            if first != "confirmed" and any(entailed(i, n) for n in names):
                return "confirmed"
            return first

        return verdict

    def joined(i):
        first = current(i)
        return "confirmed" if first != "confirmed" and entailed(i, "multi") else first

    return {
        "current check": current,
        "2 topical contradiction": topical,
        "3a + next sentence": with_context(current, ["next"]),
        "3b + previous sentence": with_context(current, ["prev"]),
        "3c + either neighbour": with_context(current, ["next", "prev"]),
        "2+3c": with_context(topical, ["next", "prev"]),
        "(all passages joined)": joined,
    }


def main(path: str) -> None:
    scores, sims = load(path)
    logged, _models, split = verdicts([Path("artifacts/evals") / r for r in RUNS])
    rules = variants(scores, sims)
    same = sum(rules["current check"](i) == logged[i] for i in scores)
    print(f"current check reproduces logged verdicts: {same} / {len(scores)}")

    labels: dict[str, dict] = defaultdict(dict)
    for who in ("claude", "tushar"):
        with open(f"evals/labelling/labels_{who}.csv", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                labels[row["item"]][who] = row

    for flagged, shown in ((("not_confirmed", "contradicted"), "any"), (("contradicted",), "!!")):
        print(f"\n=== warnings shown: {shown}")
        for part in ("development", "validation"):
            print(f"--- {part}")
            ids = [i for i in scores if split[i] == part]
            for name, rule in rules.items():
                cells = []
                for title, who, field in LABELS:
                    pairs = [(rule(i), labels[i][who][field]) for i in ids]
                    c = confusion(pairs, flagged=flagged).rates()
                    right, caught = (
                        f"{c['tp']}/{c['tp'] + c['fp']}",
                        f"{c['tp']}/{c['tp'] + c['fn']}",
                    )
                    cells.append(f"{title}: right {right:6s} caught {caught:6s}")
                count = sum(rule(i) in flagged for i in ids)
                print(f"{name:26s} warnings {count:3d} | " + " | ".join(cells))


if __name__ == "__main__":
    main(sys.argv[1])
