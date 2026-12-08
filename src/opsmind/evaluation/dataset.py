"""Evaluation questions: what each answer must contain, and must not contain.

Questions live in a JSON Lines file (one JSON object per line). Facts and
forbidden claims are written as regular expressions so a program can check
them. These checks are deliberately simple and visible; they can miss a
correct answer worded differently, so failures are worth reading by hand.
"""

import json
import re
from dataclasses import dataclass
from pathlib import Path

from opsmind.models import Chunk

SPLITS = ("development", "held_out")


@dataclass(frozen=True)
class Fact:
    """A fact counts as present when every pattern in ``all_of`` matches the answer."""

    name: str
    all_of: tuple[re.Pattern[str], ...]

    def found_in(self, text: str) -> bool:
        return all(pattern.search(text) for pattern in self.all_of)


@dataclass(frozen=True)
class EvalQuestion:
    id: str
    question: str
    answerable: bool
    expected_sections: tuple[str, ...]
    required_facts: tuple[Fact, ...]
    forbidden: tuple[Fact, ...]
    split: str
    kind: str = ""
    # Where the answer is. With several documents, section names repeat ("1. Scope"), so a
    # retrieved section only counts when it also comes from this document (and version, if
    # given). Leave both empty for questions whose answer spans several documents.
    document_id: str | None = None
    document_version: str | None = None

    def is_expected(self, chunk: Chunk) -> bool:
        """True when ``chunk`` is one of the passages that hold the answer."""
        return (
            chunk.section in self.expected_sections
            and self.document_id in (None, chunk.document_id)
            and self.document_version in (None, chunk.version)
        )


def load_questions(path: Path, *, split: str | None = None) -> list[EvalQuestion]:
    """Read and check every question; errors name the line and the field at fault."""
    questions: list[EvalQuestion] = []
    seen: set[str] = set()
    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        where = f"{path.name} line {line_number}"
        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"{where}: not valid JSON ({error.msg}).") from error
        question = _parse(record, where)
        if question.id in seen:
            raise ValueError(f"{where}: duplicate id {question.id!r}.")
        seen.add(question.id)
        if split is None or question.split == split:
            questions.append(question)
    if not questions:
        raise ValueError(
            f"No questions found in {path.name}" + (f" for split {split!r}." if split else ".")
        )
    return questions


def _parse(record: object, where: str) -> EvalQuestion:
    if not isinstance(record, dict):
        raise ValueError(f"{where}: each line must be a JSON object.")
    for name in ("id", "question", "split"):
        if not isinstance(record.get(name), str) or not record[name].strip():
            raise ValueError(f"{where}: {name!r} must be a non-empty string.")
    if not isinstance(record.get("answerable"), bool):
        raise ValueError(f"{where}: 'answerable' must be true or false.")
    if record["split"] not in SPLITS:
        raise ValueError(f"{where}: 'split' must be one of {', '.join(SPLITS)}.")
    facts = _parse_facts(record.get("required_facts", []), f"{where} required_facts")
    if record["answerable"] and not facts:
        raise ValueError(f"{where}: answerable questions need at least one required fact.")
    sections = record.get("expected_sections", [])
    if not isinstance(sections, list) or not all(isinstance(s, str) for s in sections):
        raise ValueError(f"{where}: 'expected_sections' must be a list of section names.")
    for name in ("document_id", "document_version", "kind"):
        value = record.get(name)
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise ValueError(f"{where}: {name!r} must be a non-empty string when given.")
    if record.get("document_version") and not record.get("document_id"):
        raise ValueError(f"{where}: 'document_version' needs a 'document_id'.")
    return EvalQuestion(
        id=record["id"],
        question=record["question"],
        answerable=record["answerable"],
        expected_sections=tuple(sections),
        required_facts=facts,
        forbidden=_parse_facts(record.get("forbidden", []), f"{where} forbidden"),
        split=record["split"],
        kind=record.get("kind", ""),
        document_id=record.get("document_id"),
        document_version=record.get("document_version"),
    )


def _parse_facts(items: object, where: str) -> tuple[Fact, ...]:
    if not isinstance(items, list):
        raise ValueError(f"{where}: must be a list.")
    facts = []
    for position, item in enumerate(items):
        if (
            not isinstance(item, dict)
            or not isinstance(item.get("name"), str)
            or not isinstance(item.get("all_of"), list)
            or not item["all_of"]
        ):
            raise ValueError(f"{where}[{position}]: needs 'name' and a non-empty 'all_of' list.")
        patterns = []
        for pattern in item["all_of"]:
            try:
                patterns.append(re.compile(pattern, re.IGNORECASE))
            except (re.error, TypeError) as error:
                raise ValueError(
                    f"{where}[{position}]: bad pattern {pattern!r} ({error})."
                ) from error
        facts.append(Fact(name=item["name"], all_of=tuple(patterns)))
    return tuple(facts)
