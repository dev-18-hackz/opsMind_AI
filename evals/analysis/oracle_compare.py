"""Put oracle runs side by side: PASS per condition, and the questions that change.

Runs of the same condition are merged in time order: a later result replaces an earlier one
unless it is an error. A question skipped with --changed-only had the same passages as in
"retrieved", so it takes the merged "retrieved" result. Questions still without a result
(errors only) are listed and left out of every count, so all conditions are compared on the
same questions.

Usage (repo root): python evals/analysis/oracle_compare.py artifacts/oracle/<run> [...]
"""

import json
import sys
from pathlib import Path

ORDER = ("retrieved", "oracle", "retrieved_plus")


def read(folder: Path) -> tuple[dict, dict]:
    run = json.loads((folder / "summary.json").read_text("utf-8"))["run"]
    rows = {}
    for line in (folder / "results.jsonl").read_text("utf-8").splitlines():
        r = json.loads(line)
        s = r.get("score") or {}
        rows[r["id"]] = {
            "error": bool(r.get("error")),
            "passed": bool(
                not r.get("error")
                and s.get("behaviour_correct")
                and not s.get("facts_missing")
                and not s.get("forbidden_found")
            ),
            "split": r.get("split"),
        }
    return run, rows


def main(folders: list[str]) -> None:
    merged: dict[str, dict] = {}
    skipped: dict[str, set] = {}
    models = set()
    for folder in sorted(folders, key=lambda f: Path(f).name):  # folder names are UTC times
        run, rows = read(Path(folder))
        models.add(run["answer_model"])
        condition = run["condition"]
        target = merged.setdefault(condition, {})
        for qid, row in rows.items():
            if not row["error"] or qid not in target:
                target[qid] = row
        skipped.setdefault(condition, set()).update(run.get("skipped_same_passages", []))
    base = merged.get("retrieved", {})
    for condition, rows in merged.items():
        for qid in skipped[condition]:
            if qid in base and (qid not in rows or rows[qid]["error"]):
                rows[qid] = base[qid]
    conditions = [c for c in ORDER if c in merged]
    every = set().union(*(set(merged[c]) for c in conditions))
    missing = sorted(
        q for q in every if any(merged[c].get(q, {"error": True})["error"] for c in conditions)
    )
    ids = [q for q in merged[conditions[0]] if q not in missing]

    print(f"Model: {', '.join(sorted(models))}; compared on {len(ids)} questions")
    if missing:
        print(f"Left out (no result in every condition yet): {', '.join(missing)}")
    print(f"\n{'condition':16s} {'passed':>8s} {'development':>12s} {'validation':>11s}")
    for c in conditions:
        rows = [merged[c][q] for q in ids]

        def count(split, rows=rows):
            part = [r for r in rows if split is None or r["split"] == split]
            return f"{sum(r['passed'] for r in part)}/{len(part)}"

        print(f"{c:16s} {count(None):>8s} {count('development'):>12s} {count('validation'):>11s}")
    print("\nQuestions whose result differs between conditions:")
    changed = False
    for q in ids:
        marks = ["PASS" if merged[c][q]["passed"] else "fail" for c in conditions]
        if len(set(marks)) > 1:
            changed = True
            print(
                f"  {q:10s} "
                + "  ".join(f"{c}={m}" for c, m in zip(conditions, marks, strict=True))
            )
    if not changed:
        print("  none")
    never = [q for q in ids if not any(merged[c][q]["passed"] for c in conditions)]
    print("\nFailing in every condition:\n  " + (", ".join(never) or "none"))


if __name__ == "__main__":
    main(sys.argv[1:])
