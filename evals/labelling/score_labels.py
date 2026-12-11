"""Score the meaning check against hand labels: confusion matrices and agreement.

Looks up the check's verdict for each labelled sentence in the saved runs (the labels file
never contains it), then reports, overall, per split and per answer model:

- grounded: is a flag (not_confirmed or contradicted) a sentence the passages do not fully
  back up? This is what the check is for.
- correct: is a flag a sentence that is wrong or incomplete under the policies?
- contradicted only, against correct: is "contradicts the policy" right when it is said?

With labels from two labellers it also reports their agreement (Cohen's kappa) per question.

Usage (repo root):
    python evals/labelling/score_labels.py LABELS.csv [LABELS2.csv] -- RUN_FOLDER [...]
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

from opsmind.evaluation.label_scoring import (
    cohen_kappa,
    confusion,
    item_id,
    read_labels,
)

FLAGGED = ("not_confirmed", "contradicted")


def verdicts(runs: list[Path]) -> tuple[dict[str, str], dict[str, set[str]], dict[str, str]]:
    """Verdict, answer models and question split per item, from the saved runs."""
    verdict: dict[str, str] = {}
    models: dict[str, set[str]] = defaultdict(set)
    split: dict[str, str] = {}
    for run in runs:
        info = json.loads((run / "summary.json").read_text(encoding="utf-8"))["run"]
        model = info.get("answer_model") or "?"
        for line in (run / "results.jsonl").read_text(encoding="utf-8").splitlines():
            result = json.loads(line)
            for check in result.get("checks", []):
                key = item_id(result["id"], check[4])
                if verdict.setdefault(key, check[0]) != check[0]:
                    raise ValueError(f"Item {key} has different verdicts in different runs.")
                models[key].add(model)
                split[key] = {"held_out": "validation"}.get(result["split"], result["split"])
    return verdict, models, split


def report(label_files: list[Path], runs: list[Path]) -> dict:
    verdict, models, split = verdicts(runs)
    by_labeller: dict[str, dict] = defaultdict(dict)
    for path in label_files:
        for label in read_labels(path):
            if label.item not in verdict:
                raise ValueError(f"{path.name}: item {label.item} is not in these runs.")
            by_labeller[label.labeller][label.item] = label

    out: dict = {"items_judged_by_the_check": len(verdict), "labellers": {}}
    for labeller, labels in by_labeller.items():
        groups: dict[str, list] = defaultdict(list)
        for item, label in labels.items():
            for group in ("all", f"split {split[item]}", *(f"model {m}" for m in models[item])):
                groups[group].append((verdict[item], label))
        out["labellers"][labeller] = {
            "labelled": len(labels),
            "groups": {
                name: {
                    "grounded": confusion(
                        [(v, lab.grounded) for v, lab in pairs], flagged=FLAGGED
                    ).rates(),
                    "correct": confusion(
                        [(v, lab.correct) for v, lab in pairs], flagged=FLAGGED
                    ).rates(),
                    "contradicted_vs_correct": confusion(
                        [(v, lab.correct) for v, lab in pairs], flagged=("contradicted",)
                    ).rates(),
                }
                for name, pairs in sorted(groups.items())
            },
        }
    if len(by_labeller) == 2:
        first, second = by_labeller.values()
        shared = sorted(set(first) & set(second))
        out["agreement"] = {
            "items": len(shared),
            "kappa_grounded": cohen_kappa(
                [first[i].grounded for i in shared], [second[i].grounded for i in shared]
            ),
            "kappa_correct": cohen_kappa(
                [first[i].correct for i in shared], [second[i].correct for i in shared]
            ),
            "disagreements": [
                i
                for i in shared
                if (first[i].grounded, first[i].correct) != (second[i].grounded, second[i].correct)
            ],
        }
    return out


if __name__ == "__main__":
    args = sys.argv[1:]
    split_at = args.index("--")
    print(
        json.dumps(
            report([Path(a) for a in args[:split_at]], [Path(a) for a in args[split_at + 1 :]]),
            indent=2,
        )
    )
