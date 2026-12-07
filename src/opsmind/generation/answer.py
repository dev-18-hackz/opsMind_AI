"""Answer a question from retrieved passages, with checked citations.

The model sees each passage labelled [S1], [S2], ... and must cite them. The
reply is then checked: did it cite anything, do the cited labels exist, did it
use the exact "not covered" sentence, was it cut off? These checks are about
form only. They do not prove that each sentence is supported by its sources.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

from opsmind.generation.base import Generation, Generator, Message, TextCallback
from opsmind.models import SearchHit

NOT_COVERED = "The provided policy documents do not answer this question."

SYSTEM_PROMPT = f"""You answer questions about company policies using only the sources provided.

Rules:
1. Use only facts stated in the sources. Never use outside knowledge.
2. End every sentence with the sources that support it, for example [S1] or [S1, S2].
3. Include the limits, dates, conditions and exceptions that the sources give.
4. If the sources do not answer the question, reply with exactly this sentence and nothing else:
{NOT_COVERED}
5. Answer in at most four short sentences."""

# A bracket holding only source labels: [S1], [S2, S3], [S1; S4].
_CITATION = re.compile(r"\[\s*(S\d+(?:\s*[,;]\s*S\d+)*)\s*\]")
_LABEL = re.compile(r"S\d+")
_TRAILING_CITATIONS = re.compile(r"(?:\s*\[\s*S\d+(?:\s*[,;]\s*S\d+)*\s*\])+\s*$")


class AnswerStatus(StrEnum):
    ANSWERED = "answered"  # cites only sources that exist; still needs a human to check facts
    NOT_COVERED = "not_covered"  # the model said the sources do not answer the question
    NO_SOURCES = "no_sources"  # retrieval found nothing, so the model was not asked
    UNCITED = "uncited"  # an answer without any source labels
    UNKNOWN_CITATION = "unknown_citation"  # cites a label that was never given to the model
    CUT_OFF = "cut_off"  # stopped at the token limit, so the answer may be incomplete


@dataclass(frozen=True)
class LabelledSource:
    label: str
    hit: SearchHit


@dataclass(frozen=True)
class Answer:
    question: str
    text: str
    status: AnswerStatus
    sources: tuple[LabelledSource, ...]
    cited_labels: tuple[str, ...]
    unknown_labels: tuple[str, ...]
    generation: Generation | None


class Searcher(Protocol):
    def search(self, question: str, *, top_k: int = 3) -> list[SearchHit]: ...


def label_sources(hits: Sequence[SearchHit]) -> tuple[LabelledSource, ...]:
    """Label hits S1, S2, ... in ranking order."""
    return tuple(LabelledSource(label=f"S{n}", hit=hit) for n, hit in enumerate(hits, start=1))


def build_messages(question: str, sources: Sequence[LabelledSource]) -> list[Message]:
    blocks = []
    for source in sources:
        chunk = source.hit.chunk
        # Stop passage text from closing its own block early.
        text = chunk.text.strip().replace("</source>", "</ source>")
        blocks.append(
            f'<source id="{source.label}" document="{chunk.document_id} v{chunk.version}" '
            f'section="{chunk.section}">\n{text}\n</source>'
        )
    user = "Sources:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question.strip()}"
    return [Message(role="system", content=SYSTEM_PROMPT), Message(role="user", content=user)]


def find_citations(text: str) -> tuple[str, ...]:
    """Return cited labels in order of first appearance, e.g. ("S2", "S1")."""
    labels: list[str] = []
    for group in _CITATION.findall(text):
        for label in _LABEL.findall(group):
            if label not in labels:
                labels.append(label)
    return tuple(labels)


def is_not_covered(text: str) -> bool:
    """True only for the exact sentence, optionally followed by source labels like [S1].

    Models often cite the passage that says information is missing, because the
    rules ask for a citation after every sentence. Any other added text still
    makes this False.
    """
    without_citations = _TRAILING_CITATIONS.sub("", text.strip())
    return without_citations.strip().strip("\"'").strip() == NOT_COVERED


def classify(
    text: str, sources: Sequence[LabelledSource], generation: Generation
) -> tuple[AnswerStatus, tuple[str, ...], tuple[str, ...]]:
    cited = find_citations(text)
    known = {source.label for source in sources}
    unknown = tuple(label for label in cited if label not in known)
    if generation.hit_token_limit:
        status = AnswerStatus.CUT_OFF
    elif is_not_covered(text):
        status = AnswerStatus.NOT_COVERED
    elif unknown:
        status = AnswerStatus.UNKNOWN_CITATION
    elif not cited:
        status = AnswerStatus.UNCITED
    else:
        status = AnswerStatus.ANSWERED
    return status, cited, unknown


class AnswerService:
    """Retrieve passages, ask the model, and check the form of its reply."""

    def __init__(
        self, searcher: Searcher, generator: Generator, *, top_k: int = 3, max_tokens: int = 256
    ) -> None:
        self._searcher = searcher
        self._generator = generator
        self._top_k = top_k
        self._max_tokens = max_tokens

    def answer(self, question: str, *, on_text: TextCallback | None = None) -> Answer:
        """Answer one question. With ``on_text``, the answer is passed on as it is written."""
        hits = self._searcher.search(question, top_k=self._top_k)
        sources = label_sources(hits)
        if not sources:
            return Answer(question, NOT_COVERED, AnswerStatus.NO_SOURCES, (), (), (), None)

        messages = build_messages(question, sources)
        if on_text is None:
            generation = self._generator.generate(messages, max_tokens=self._max_tokens)
        else:
            generation = self._generator.generate(
                messages, max_tokens=self._max_tokens, on_text=on_text
            )
        status, cited, unknown = classify(generation.text, sources, generation)
        return Answer(question, generation.text, status, sources, cited, unknown, generation)
