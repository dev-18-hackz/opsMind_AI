"""Match each answer sentence to the passage that supports it.

A passage supports a sentence when at least half of the sentence's content
words (ignoring common words such as "the" or "may") also appear in the
passage. This is a simple, visible rule: it catches sentences that no
passage backs up, such as an invented calculation, but it cannot tell when a
sentence reuses a passage's words while changing their meaning.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass

SUPPORT_THRESHOLD = 0.5

# Source labels written by a model: [S1], [S2, S3], [S1; S4].
CITATION_BLOCK = re.compile(r"\[\s*S\d+(?:\s*[,;]\s*S\d+)*\s*\]")
_CITATION_GROUP = re.compile(r"\[\s*(S\d+(?:\s*[,;]\s*S\d+)*)\s*\]")
_LABEL = re.compile(r"S\d+")
_OTHER_MODEL_CITATIONS = (
    re.compile(r"\[\s*(?:sources?|passages?)\s*\d+(?:\s*[,;&]\s*\d+)*\s*\]", re.IGNORECASE),
    re.compile(
        r"\b(?:according to|as stated in|as per|based on)\s+(?:the\s+)?(?:sources?|passages?)\s*"
        r"S?\d+\s*,?\s*",
        re.IGNORECASE,
    ),
)
_BRACKETED_WORD = re.compile(r"\[\s*(yes|no)\s*\]", re.IGNORECASE)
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
class AttributedSentence:
    text: str
    label: str | None  # the best supporting source, or None if no source supports it
    overlap: float
    needs_source: bool  # False for sentences without content words, such as "No."


def find_citations(text: str) -> tuple[str, ...]:
    """Return cited labels in order of first appearance, e.g. ("S2", "S1")."""
    labels: list[str] = []
    for group in _CITATION_GROUP.findall(text):
        for label in _LABEL.findall(group):
            if label not in labels:
                labels.append(label)
    return tuple(labels)


def strip_model_citations(text: str) -> str:
    """Remove source references the model wrote itself, in any of the forms seen so far."""
    text = CITATION_BLOCK.sub("", text)
    for pattern in _OTHER_MODEL_CITATIONS:
        text = pattern.sub("", text)
    text = _BRACKETED_WORD.sub(r"\1", text)
    text = re.sub(r"[ \t]+([.,;:!?])", r"\1", text)
    return re.sub(r"[ \t]{2,}", " ", text).strip()


def split_sentences(text: str) -> list[tuple[str, tuple[str, ...]]]:
    """Split text into (sentence without labels, labels cited for it).

    A citation block standing alone after a sentence, as in "... year. [S1]",
    belongs to the sentence before it.
    """
    sentences: list[tuple[str, tuple[str, ...]]] = []
    for part in _SENTENCE_END.split(text.strip()):
        labels = find_citations(part)
        words = CITATION_BLOCK.sub("", part).strip()
        if not words and sentences:
            previous, previous_labels = sentences[-1]
            sentences[-1] = (previous, previous_labels + labels)
        elif words:
            sentences.append((words, labels))
    return sentences


def base_form(word: str) -> str:
    """Reduce plural and third-person forms ("applies" -> "apply", "contractors" -> "contractor").

    Deliberately simple: only "-ies" and a single trailing "s" (not "-ss", "-us", "-is"),
    so different words are not merged by accident.
    """
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def content_words(text: str) -> set[str]:
    return {
        base_form(w)
        for w in _WORD.findall(text.lower())
        if w not in _STOPWORDS and (len(w) > 2 or w.isdigit())
    }


def word_overlap(sentence: str, source_text: str) -> float:
    """Share of the sentence's content words that also appear in the source."""
    sentence_words = content_words(sentence)
    if not sentence_words:
        return 0.0
    return len(sentence_words & content_words(source_text)) / len(sentence_words)


def attribute(text: str, sources: Sequence[tuple[str, str]]) -> list[AttributedSentence]:
    """Give each sentence the single source that supports it best, if any supports it.

    ``sources`` are (label, passage text) pairs in ranking order; on a tie the
    higher-ranked passage wins. Only one source per sentence, so an answer is
    never credited to an unrelated passage.
    """
    attributed = []
    for sentence, _ in split_sentences(strip_model_citations(text)):
        needs_source = bool(content_words(sentence))
        best_label, best_overlap = None, 0.0
        for label, passage in sources:
            overlap = word_overlap(sentence, passage)
            if overlap > best_overlap:
                best_label, best_overlap = label, overlap
        supported = needs_source and best_overlap >= SUPPORT_THRESHOLD
        attributed.append(
            AttributedSentence(
                text=sentence,
                label=best_label if supported else None,
                overlap=best_overlap,
                needs_source=needs_source,
            )
        )
    return attributed


def render(sentences: Sequence[AttributedSentence]) -> str:
    """Join sentences, adding each one's label before its final punctuation: "... year [S1]."."""
    parts = []
    for sentence in sentences:
        if sentence.label is None:
            parts.append(sentence.text)
            continue
        body, end = sentence.text, ""
        if body and body[-1] in ".!?":
            body, end = body[:-1].rstrip(), body[-1]
        parts.append(f"{body} [{sentence.label}]{end}")
    return " ".join(parts)
