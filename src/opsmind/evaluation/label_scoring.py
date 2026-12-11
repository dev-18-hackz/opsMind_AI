"""Compare the meaning check's verdicts with hand labels (audit §4-E).

Hand labels, one row per sentence: ``correct`` (is the sentence true under the policies?) and
``grounded`` (do the passages the model was given back it up?), each ``yes``, ``partly``,
``no`` or ``unsure``. The check's verdict is ``confirmed``, ``not_confirmed`` or
``contradicted``; "flagged" means anything but ``confirmed``.

The check is meant to flag sentences that need a second look, so a *positive* here is a
sentence that is not fully grounded (or not fully correct): ``no`` or ``partly``. Sentences
labelled ``unsure`` are left out and counted.
"""

import csv
import hashlib
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

LABELS = ("yes", "partly", "no", "unsure")
VERDICTS = ("confirmed", "not_confirmed", "contradicted")


def item_id(question_id: str, sentence: str) -> str:
    """Stable ID of a (question, sentence) pair, as the check logged the sentence."""
    return hashlib.sha256(f"{question_id}\n{sentence}".encode()).hexdigest()[:10]


@dataclass(frozen=True)
class Label:
    item: str
    labeller: str
    correct: str
    grounded: str
    note: str = ""


def read_labels(path: Path) -> list[Label]:
    """Read a labels CSV (item, labeller, correct, grounded, note); errors name the row."""
    labels: list[Label] = []
    seen: set[tuple[str, str]] = set()
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for number, row in enumerate(csv.DictReader(handle), start=2):
            where = f"{path.name} row {number}"
            for name in ("correct", "grounded"):
                value = (row.get(name) or "").strip().lower()
                if value not in LABELS:
                    raise ValueError(f"{where}: {name} must be one of {', '.join(LABELS)}.")
                row[name] = value
            key = (row["item"].strip(), row["labeller"].strip())
            if not all(key):
                raise ValueError(f"{where}: item and labeller are required.")
            if key in seen:
                raise ValueError(f"{where}: item {key[0]} labelled twice by {key[1]}.")
            seen.add(key)
            labels.append(Label(*key, row["correct"], row["grounded"], row.get("note") or ""))
    return labels


@dataclass(frozen=True)
class Confusion:
    tp: int  # flagged, and the label says there is a problem
    fp: int  # flagged, but the label says the sentence is fine
    tn: int  # not flagged, and fine
    fn: int  # not flagged, but there is a problem
    unsure: int = 0

    @property
    def total(self) -> int:
        return self.tp + self.fp + self.tn + self.fn

    def rates(self) -> dict:
        def ratio(top: int, bottom: int) -> float | None:
            return round(top / bottom, 3) if bottom else None

        precision = ratio(self.tp, self.tp + self.fp)
        recall = ratio(self.tp, self.tp + self.fn)
        f1 = (
            round(2 * precision * recall / (precision + recall), 3)
            if precision and recall
            else None
        )
        return {
            "tp": self.tp,
            "fp": self.fp,
            "tn": self.tn,
            "fn": self.fn,
            "unsure": self.unsure,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "specificity": ratio(self.tn, self.tn + self.fp),
            "false_positive_rate": ratio(self.fp, self.fp + self.tn),
            "false_negative_rate": ratio(self.fn, self.fn + self.tp),
            "recall_interval_95": wilson(self.tp, self.tp + self.fn),
            "false_positive_rate_interval_95": wilson(self.fp, self.fp + self.tn),
        }


def wilson(found: int, total: int) -> list[float] | None:
    """95% Wilson score interval for a proportion; small samples get honest, wide intervals."""
    if not total:
        return None
    z = 1.959964
    p = found / total
    centre = (p + z * z / (2 * total)) / (1 + z * z / total)
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / (1 + z * z / total)
    return [round(max(0.0, centre - half), 3), round(min(1.0, centre + half), 3)]


def confusion(pairs: Iterable[tuple[str, str]], *, flagged: Sequence[str]) -> Confusion:
    """``pairs`` of (verdict, label). ``flagged``: the verdicts that count as a flag."""
    tp = fp = tn = fn = unsure = 0
    for verdict, label in pairs:
        if verdict not in VERDICTS:
            raise ValueError(f"Unknown verdict {verdict!r}.")
        if label == "unsure":
            unsure += 1
            continue
        problem = label in ("no", "partly")
        flag = verdict in flagged
        tp += flag and problem
        fp += flag and not problem
        tn += not flag and not problem
        fn += not flag and problem
    return Confusion(tp, fp, tn, fn, unsure)


def cohen_kappa(first: Sequence[str], second: Sequence[str]) -> float | None:
    """Agreement between two labellers beyond chance (1 = perfect, 0 = chance level)."""
    if len(first) != len(second):
        raise ValueError("Both labellers must label the same items.")
    if not first:
        return None
    n = len(first)
    observed = sum(a == b for a, b in zip(first, second, strict=True)) / n
    categories = set(first) | set(second)
    expected = sum((first.count(c) / n) * (second.count(c) / n) for c in categories)
    if expected == 1:
        return 1.0 if observed == 1 else None
    return round((observed - expected) / (1 - expected), 3)
