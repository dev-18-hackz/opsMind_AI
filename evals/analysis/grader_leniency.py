"""How easily do wrong answers pass the PASS grader? Reads only the question file.

Usage: python evals/analysis/grader_leniency.py evals/archive/questions_2026-12-08.jsonl
"""

import json
import re
import sys
from pathlib import Path

from opsmind.evaluation.dataset import EvalQuestion, load_questions

FLIP = {"No": "Yes", "Yes": "No"}
GENERIC = ("No, that is not allowed.", "Yes, that is allowed.")


def passes(question: EvalQuestion, text: str) -> bool:
    facts_ok = all(fact.found_in(text) for fact in question.required_facts)
    return facts_ok and not any(fact.found_in(text) for fact in question.forbidden)


def main(path: Path) -> None:
    questions = [q for q in load_questions(path) if q.answerable]
    with path.open(encoding="utf-8-sig") as handle:
        records = [json.loads(line) for line in handle if line.strip()]
    refs = {r["id"]: r.get("reference_answer", "") for r in records}

    cross, flipped, generic = [], [], []
    for q in questions:
        others = [o.id for o in questions if o.id != q.id and passes(q, refs[o.id])]
        if others:
            cross.append((q.id, others))
        match = re.match(r"^(Yes|No)\b", refs[q.id])
        if match:
            text = FLIP[match.group(1)] + refs[q.id][len(match.group(1)) :]
            if passes(q, text):
                flipped.append((q.id, text))
        generic.extend((q.id, g) for g in GENERIC if passes(q, g))

    print(f"answerable: {len(questions)}")
    for title, items in (
        ("pass with ANOTHER question's reference answer", cross),
        ("pass with polarity-flipped reference answer", flipped),
        ("pass with a generic one-liner", generic),
    ):
        print(f"{title}: {len(items)}")
        for item in items:
            print("  ", item)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
