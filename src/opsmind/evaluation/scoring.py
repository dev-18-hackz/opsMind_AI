"""Score one answer: behaviour, required facts, forbidden claims, citations, retrieval.

Citation support is checked by word overlap between a sentence and each source
it cites. This catches citing an unrelated passage; it cannot tell whether a
sentence that reuses the source's words says something different.
"""

from dataclasses import dataclass

from opsmind.evaluation.dataset import EvalQuestion, Fact
from opsmind.generation.answer import Answer, AnswerStatus
from opsmind.generation.attribution import (
    SUPPORT_THRESHOLD,
    content_words,
    split_sentences,
    word_overlap,
)

__all__ = ["content_words", "score_answer", "split_sentences", "word_overlap"]


@dataclass(frozen=True)
class CitationCheck:
    sentence: str
    label: str
    overlap: float
    supported: bool


@dataclass(frozen=True)
class Score:
    behaviour_correct: bool
    facts_found: tuple[str, ...]
    facts_missing: tuple[str, ...]
    forbidden_found: tuple[str, ...]
    citations: tuple[CitationCheck, ...]
    uncited_sentences: tuple[str, ...]
    expected_section_rank: int | None
    baseline_facts_found: tuple[str, ...]
    evidence_facts_found: tuple[str, ...] = ()  # in the passages shown before the answer

    @property
    def passed(self) -> bool:
        """Right behaviour, every required fact, and no forbidden claim."""
        return self.behaviour_correct and not self.facts_missing and not self.forbidden_found


def facts_present(facts: tuple[Fact, ...], text: str) -> tuple[str, ...]:
    return tuple(fact.name for fact in facts if fact.found_in(text))


# The model gave an answer. How well the passages back it is reported separately
# ("flagged"), so a cautious label on a correct answer is not counted as a failure.
ANSWERING = (
    AnswerStatus.ANSWERED,
    AnswerStatus.PARTLY_SUPPORTED,
    AnswerStatus.UNSUPPORTED,
    AnswerStatus.CONTRADICTED,
)


def expected_behaviour(question: EvalQuestion, status: AnswerStatus) -> bool:
    if question.answerable:
        return status in ANSWERING
    return status in (AnswerStatus.NOT_COVERED, AnswerStatus.NO_SOURCES)


def score_answer(question: EvalQuestion, answer: Answer) -> Score:
    sources = {source.label: source.hit.chunk for source in answer.sources}
    checks: list[CitationCheck] = []
    uncited: list[str] = []
    if answer.status is not AnswerStatus.NOT_COVERED:
        for sentence, labels in split_sentences(answer.text):
            if not labels:
                uncited.append(sentence)
            for label in labels:
                if label in sources:
                    overlap = word_overlap(sentence, sources[label].text)
                    checks.append(
                        CitationCheck(sentence, label, overlap, overlap >= SUPPORT_THRESHOLD)
                    )

    rank = next(
        (
            n
            for n, source in enumerate(answer.sources, start=1)
            if question.is_expected(source.hit.chunk)
        ),
        None,
    )
    found = facts_present(question.required_facts, answer.text)
    top_passage = answer.sources[0].hit.chunk.text if answer.sources else ""
    return Score(
        behaviour_correct=expected_behaviour(question, answer.status),
        facts_found=found,
        facts_missing=tuple(f.name for f in question.required_facts if f.name not in found),
        forbidden_found=facts_present(question.forbidden, answer.text),
        citations=tuple(checks),
        uncited_sentences=tuple(uncited),
        expected_section_rank=rank,
        baseline_facts_found=facts_present(question.required_facts, top_passage),
        evidence_facts_found=facts_present(
            question.required_facts, "\n".join(s.hit.chunk.text for s in answer.evidence)
        ),
    )
