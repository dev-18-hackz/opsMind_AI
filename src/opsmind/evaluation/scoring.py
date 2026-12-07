"""Score one answer: behaviour, required facts, forbidden claims, citations, retrieval.

Citation support is checked by word overlap between a sentence and each source
it cites. This catches citing an unrelated passage; it cannot tell whether a
sentence that reuses the source's words says something different.
"""

import re
from dataclasses import dataclass

from opsmind.evaluation.dataset import EvalQuestion, Fact
from opsmind.generation.answer import Answer, AnswerStatus, find_citations

SUPPORT_THRESHOLD = 0.5
_CITATION_BLOCK = re.compile(r"\[\s*S\d+(?:\s*[,;]\s*S\d+)*\s*\]")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
_WORD = re.compile(r"[a-z]+|\d+")
# Common words that say little about content; ignored when comparing a sentence with a source.
_STOPWORD_TEXT = """
the a an and or of to in on for from with by at as is are be been was were this that these
those it its their they them you your can may must any each per not into than then there
which who whom what when where will would should does do did has have had also however yes no
"""
_STOPWORDS = frozenset(_STOPWORD_TEXT.split())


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

    @property
    def passed(self) -> bool:
        """Right behaviour, every required fact, and no forbidden claim."""
        return self.behaviour_correct and not self.facts_missing and not self.forbidden_found


def facts_present(facts: tuple[Fact, ...], text: str) -> tuple[str, ...]:
    return tuple(fact.name for fact in facts if fact.found_in(text))


def split_sentences(text: str) -> list[tuple[str, tuple[str, ...]]]:
    """Split an answer into (sentence without labels, labels cited for it).

    A citation block standing alone after a sentence, as in "... year. [S1]",
    belongs to the sentence before it.
    """
    sentences: list[tuple[str, tuple[str, ...]]] = []
    for part in _SENTENCE_END.split(text.strip()):
        labels = find_citations(part)
        words = _CITATION_BLOCK.sub("", part).strip()
        if not words and sentences:
            previous, previous_labels = sentences[-1]
            sentences[-1] = (previous, previous_labels + labels)
        elif words:
            sentences.append((words, labels))
    return sentences


def content_words(text: str) -> set[str]:
    return {
        w
        for w in _WORD.findall(text.lower())
        if w not in _STOPWORDS and (len(w) > 2 or w.isdigit())
    }


def word_overlap(sentence: str, source_text: str) -> float:
    """Share of the sentence's content words that also appear in the source."""
    sentence_words = content_words(sentence)
    if not sentence_words:
        return 0.0
    return len(sentence_words & content_words(source_text)) / len(sentence_words)


def expected_behaviour(question: EvalQuestion, status: AnswerStatus) -> bool:
    if question.answerable:
        return status is AnswerStatus.ANSWERED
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
            if source.hit.chunk.section in question.expected_sections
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
    )
