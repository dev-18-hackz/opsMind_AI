"""Evaluation questions: what each answer must contain, and must not contain.

Questions live in a JSON Lines file (one JSON object per line). Facts and
forbidden claims are written as regular expressions so a program can check
them. These checks are deliberately simple and visible; they can miss a
correct answer worded differently, so failures are worth reading by hand.

From evaluator version 2 a question can list its reference ``evidence``: the exact sentences
that hold the answer, each with its document, version and section. Evidence then decides which
retrieved passages count as the right ones, so a question that needs two sections from two
documents is only fully covered when both are retrieved.
"""

import json
import re
from dataclasses import dataclass
from pathlib import Path

from opsmind.models import Chunk

# "held_out" is the v1 name. Its questions were read and acted on during development, so v2
# calls the same questions "validation": a check of finished work, not an unseen test.
SPLITS = ("development", "held_out", "validation")


@dataclass(frozen=True)
class Fact:
    """A fact counts as present when every pattern in ``all_of`` matches the answer."""

    name: str
    all_of: tuple[re.Pattern[str], ...]

    def found_in(self, text: str) -> bool:
        return all(pattern.search(text) for pattern in self.all_of)


@dataclass(frozen=True)
class Evidence:
    """A sentence (or part of one) in a document that supports the answer, quoted exactly."""

    document_id: str
    version: str
    section: str
    quote: str

    def place(self) -> tuple[str, str, str]:
        return (self.document_id, self.version, self.section)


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
    evidence: tuple[Evidence, ...] = ()

    def is_expected(self, chunk: Chunk) -> bool:
        """True when ``chunk`` is one of the passages that hold the answer."""
        if self.evidence:
            return (chunk.document_id, chunk.version, chunk.section) in self.needed_passages()
        return (
            chunk.section in self.expected_sections
            and self.document_id in (None, chunk.document_id)
            and self.document_version in (None, chunk.version)
        )

    def needed_passages(self) -> frozenset:
        """Every place the answer needs. A chunk is one section, so a place is a section.

        Without evidence (v1 questions) each expected section counts once, in any document
        the question allows.
        """
        if self.evidence:
            return frozenset(e.place() for e in self.evidence)
        return frozenset(self.expected_sections)

    def covers(self, chunk: Chunk) -> object | None:
        """The needed place that ``chunk`` provides, or None."""
        if not self.is_expected(chunk):
            return None
        if self.evidence:
            return (chunk.document_id, chunk.version, chunk.section)
        return chunk.section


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
    evidence = _parse_evidence(record.get("evidence", []), f"{where} evidence")
    if evidence:
        given = [n for n in ("expected_sections", "document_id", "document_version") if n in record]
        if given:
            raise ValueError(
                f"{where}: give either 'evidence' or {', '.join(repr(n) for n in given)}, "
                "not both; evidence already names the document, version and section."
            )
        sections = sorted({e.section for e in evidence})
        documents = {e.document_id for e in evidence}
        versions = {(e.document_id, e.version) for e in evidence}
        record = {
            **record,
            "document_id": documents.pop() if len(documents) == 1 else None,
            "document_version": versions.pop()[1] if len(versions) == 1 else None,
        }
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
        evidence=evidence,
    )


def _parse_evidence(items: object, where: str) -> tuple[Evidence, ...]:
    if not isinstance(items, list):
        raise ValueError(f"{where}: must be a list.")
    names = ("document_id", "version", "section", "quote")
    evidence = []
    for position, item in enumerate(items):
        if not isinstance(item, dict) or not all(
            isinstance(item.get(n), str) and item[n].strip() for n in names
        ):
            raise ValueError(f"{where}[{position}]: needs non-empty {', '.join(names)}.")
        evidence.append(Evidence(*(item[n] for n in names)))
    return tuple(evidence)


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
