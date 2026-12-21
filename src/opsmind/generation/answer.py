"""Answer a question from retrieved passages, with checked citations.

Two styles, chosen by the ``answer_style`` setting:

* ``opsmind_cites`` (default): the model writes a short plain answer and
  OpsMind attaches citations itself, giving each sentence the passage that
  supports it best. Sentences that no passage supports are reported, not
  hidden. Small models write better answers when they do not also have to
  format citations, and their prompt is shorter.
* ``model_cites``: the model must cite passages as [S1], [S2], ... and the
  citations it writes are checked.

Neither style proves that every sentence is true; the sources are always
shown so a person can check.

Before the model starts, the best-matching passages ("evidence") are passed to
``on_evidence`` so they can be shown at once: on the evaluation questions the
top two passages contain every required fact, and finding them takes a fraction
of a second, while the model's answer can take several seconds on a slow
computer. A saved answer (``AnswerCache``) is reused when the same question
finds the same passages again.
"""

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from time import perf_counter
from typing import Literal, Protocol

from opsmind.generation.attribution import (
    attribute,
    find_citations,
    render,
    split_sentences,
    strip_model_citations,
)
from opsmind.generation.base import Generation, Generator, Message, TextCallback
from opsmind.generation.cache import AnswerCache, normalise_question
from opsmind.generation.verification import (
    PairScorer,
    Passage,
    SentenceCheck,
    Verdict,
    check_sentences,
    needs_check,
)
from opsmind.models import Chunk, SearchHit

AnswerStyle = Literal["opsmind_cites", "model_cites"]

NOT_COVERED = "The provided policy documents do not answer this question."

SYSTEM_PROMPT = f"""You answer questions about company policies using only the sources provided.

Rules:
1. Use only facts stated in the sources. Never use outside knowledge.
2. End every sentence with the sources that support it, for example [S1] or [S1, S2].
3. Include the limits, dates, conditions and exceptions that the sources give.
4. If the sources do not answer the question, reply with exactly this sentence and nothing else:
{NOT_COVERED}
5. Answer in at most four short sentences."""

PLAIN_SYSTEM_PROMPT = f"""Answer the question using only the policy passages provided.
- If the passages do not answer the question, reply with exactly: {NOT_COVERED}
- Otherwise answer in one to three short sentences, including any limits, dates, conditions \
and exceptions the passages give.
- Do not add anything the passages do not say. Do not calculate or estimate.
- Passages can come from different policy documents. Use only passages from the policy \
the question is about."""

_TRAILING_CITATIONS = re.compile(r"(?:\s*\[\s*S\d+(?:\s*[,;]\s*S\d+)*\s*\])+\s*$")
# "The document does not specify ...", "... is not mentioned in the policy".
_REFUSAL = re.compile(
    r"\b(?:documents?|polic(?:y|ies)|sources?|passages?|information)\b[^.]{0,40}?"
    r"\b(?:do|does|did)\s*(?:not|n't)\s+"
    r"(?:answer|specify|mention|contain|say|state|provide|address|include information)\b"
    r"|\bnot\s+(?:specified|mentioned|stated|provided|addressed)\s+(?:in|by)\s+(?:the\s+)?"
    r"(?:provided\s+)?(?:documents?|polic(?:y|ies)|sources?|passages?)\b",
    re.IGNORECASE,
)

# "No, the policy does not specify a fixed schedule" answers a yes/no question.
_YES_OR_NO = re.compile(r"\W*(?:yes|no)\b", re.IGNORECASE)


class AnswerStatus(StrEnum):
    ANSWERED = "answered"  # every sentence matches a source (or, in model_cites, cites one)
    PARTLY_SUPPORTED = "partly_supported"  # some sentences match no source: check them
    UNSUPPORTED = "unsupported"  # no sentence matches any source
    CONTRADICTED = "contradicted"  # the meaning check found a sentence the passages contradict
    NOT_COVERED = "not_covered"  # the model said the sources do not answer the question
    NO_SOURCES = "no_sources"  # retrieval found nothing, so the model was not asked
    UNCITED = "uncited"  # model_cites only: an answer without any source labels
    UNKNOWN_CITATION = "unknown_citation"  # model_cites only: cites a label it was never given
    CUT_OFF = "cut_off"  # stopped at the token limit, so the answer may be incomplete


@dataclass(frozen=True)
class LabelledSource:
    label: str
    hit: SearchHit


@dataclass(frozen=True)
class Answer:
    question: str
    text: str  # what to show; in opsmind_cites, with OpsMind's citations added
    status: AnswerStatus
    sources: tuple[LabelledSource, ...]
    cited_labels: tuple[str, ...]
    unknown_labels: tuple[str, ...]
    generation: Generation | None
    raw_text: str = ""  # exactly what the model wrote
    unsupported_sentences: tuple[str, ...] = ()
    style: AnswerStyle = "opsmind_cites"
    evidence: tuple[LabelledSource, ...] = ()  # passages shown before the answer
    search_seconds: float = 0.0  # time to find the passages
    from_cache: bool = False  # reused from an earlier identical question
    checks: tuple[SentenceCheck, ...] = ()  # meaning check per sentence, when it ran

    @property
    def contradicted_sentences(self) -> tuple[str, ...]:
        return tuple(c.sentence for c in self.checks if c.verdict is Verdict.CONTRADICTED)


EvidenceCallback = Callable[[tuple[LabelledSource, ...], float], None]
# Raises if the passages may not be sent to the generator (opsmind.security.ProvenancePolicy).
EgressCheck = Callable[[Sequence[Chunk]], None]


class Searcher(Protocol):
    def search(self, question: str, *, top_k: int = 3) -> list[SearchHit]: ...


def label_sources(hits: Sequence[SearchHit]) -> tuple[LabelledSource, ...]:
    """Label hits S1, S2, ... in ranking order."""
    return tuple(LabelledSource(label=f"S{n}", hit=hit) for n, hit in enumerate(hits, start=1))


def select_evidence(
    sources: Sequence[LabelledSource], *, count: int, min_score: float
) -> tuple[LabelledSource, ...]:
    """The first ``count`` passages scoring at least ``min_score``, in ranking order.

    A low score means the passage is not about the question, so showing it would
    only mislead; then nothing is shown and the reader waits for the model.
    """
    return tuple(s for s in sources[:count] if s.hit.score >= min_score)


def system_prompt(style: AnswerStyle) -> str:
    return SYSTEM_PROMPT if style == "model_cites" else PLAIN_SYSTEM_PROMPT


def build_messages(
    question: str, sources: Sequence[LabelledSource], style: AnswerStyle = "model_cites"
) -> list[Message]:
    blocks = []
    for source in sources:
        chunk = source.hit.chunk
        # Stop passage text from closing its own block early.
        text = chunk.text.strip().replace("</source>", "</ source>")
        # Without the document's name, "1. Scope" from two policies looks the same.
        document = (
            f"{chunk.title} (version {chunk.version})"
            if chunk.title
            else (f"{chunk.document_id} v{chunk.version}")
        )
        if style == "model_cites":
            opening = (
                f'<source id="{source.label}" document="{document}" section="{chunk.section}">'
            )
        else:
            opening = f'<source document="{document}" section="{chunk.section}">'
        blocks.append(f"{opening}\n{text}\n</source>")
    heading = "Sources" if style == "model_cites" else "Passages"
    user = f"{heading}:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question.strip()}"
    return [
        Message(role="system", content=system_prompt(style)),
        Message(role="user", content=user),
    ]


def is_not_covered(text: str, *, exact_only: bool = False) -> bool:
    """Did the model say the sources do not answer the question?

    Always accepted: the exact sentence, optionally followed by labels like [S1].
    Unless ``exact_only``, also accepted: one or two sentences that say the
    documents do not specify or mention it, as long as they contain no number,
    so that "does not specify sick leave, but it is usually 10 days" is not
    mistaken for a refusal.
    """
    core = _TRAILING_CITATIONS.sub("", text.strip()).strip().strip("\"'").strip()
    if core == NOT_COVERED:
        return True
    if exact_only:
        return False
    plain = strip_model_citations(text)
    return (
        bool(_REFUSAL.search(plain))
        and not re.search(r"\d", plain)
        and not _YES_OR_NO.match(plain)
        and len(split_sentences(plain)) <= 2
    )


def classify(
    text: str, sources: Sequence[LabelledSource], generation: Generation
) -> tuple[AnswerStatus, tuple[str, ...], tuple[str, ...]]:
    """model_cites style: check the citations the model wrote."""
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


def cite_by_opsmind(
    question: str,
    sources: tuple[LabelledSource, ...],
    generation: Generation,
    verifier: PairScorer | None = None,
) -> Answer:
    """opsmind_cites style: attach the best-supporting source to each sentence.

    Citations come from word overlap: each sentence gets the passage that shares most of its
    content words (at least half). With a ``verifier`` the meaning check also runs and sets
    the status and the list of sentences it could not confirm, but it no longer decides the
    citations: measured on 150 hand-labelled sentences (2026-12-21), citing only confirmed
    sentences gave the right passage for 107 of 131 supported sentences, a wrong one for 4 and
    none for 20; word overlap gave the right one for 124, a wrong one for none, none for 7.
    """
    raw = generation.text
    checks: tuple[SentenceCheck, ...] = ()
    if generation.hit_token_limit:
        status, text, labels, unsupported = AnswerStatus.CUT_OFF, raw, (), ()
    elif is_not_covered(raw):
        status, text, labels, unsupported = (
            AnswerStatus.NOT_COVERED,
            strip_model_citations(raw),
            (),
            (),
        )
    else:
        sentences = attribute(raw, [(s.label, passage_text(s)) for s in sources])
        text = render(sentences)
        labels = tuple(dict.fromkeys(s.label for s in sentences if s.label))
        if verifier is not None:
            to_check = [s.text for s in sentences if needs_check(s.text)]
            checks = check_sentences(to_check, [as_passage(s) for s in sources], verifier)
            confirmed = {c.sentence for c in checks if c.verdict is Verdict.CONFIRMED}
            unsupported = tuple(c.sentence for c in checks if c.sentence not in confirmed)
            any_support = bool(confirmed)
        else:
            unsupported = tuple(s.text for s in sentences if s.needs_source and s.label is None)
            any_support = bool(labels)
        if any(c.verdict is Verdict.CONTRADICTED for c in checks):
            status = AnswerStatus.CONTRADICTED
        elif not any_support:
            status = AnswerStatus.UNSUPPORTED
        elif unsupported:
            status = AnswerStatus.PARTLY_SUPPORTED
        else:
            status = AnswerStatus.ANSWERED
    return Answer(
        question=question,
        text=text,
        status=status,
        sources=sources,
        cited_labels=labels,
        unknown_labels=(),
        generation=generation,
        raw_text=raw,
        unsupported_sentences=unsupported,
        style="opsmind_cites",
        checks=checks,
    )


def passage_text(source: LabelledSource) -> str:
    """A passage plus its document's title and version.

    Answers often name the document ("according to the Information Security Policy
    (version 1.0)"); those words are support too, not invented content.
    """
    chunk = source.hit.chunk
    return f"{chunk.title} version {chunk.version}\n{chunk.text}" if chunk.title else chunk.text


def as_passage(source: LabelledSource) -> Passage:
    chunk = source.hit.chunk
    return Passage(source.label, chunk.title, chunk.version, chunk.text)


class AnswerService:
    """Retrieve passages, show the best ones, ask the model (or reuse a saved answer), check it."""

    def __init__(
        self,
        searcher: Searcher,
        generator: Generator,
        *,
        top_k: int = 3,
        max_tokens: int = 256,
        style: AnswerStyle = "opsmind_cites",
        evidence_passages: int = 2,
        evidence_min_score: float = 0.3,
        cache: AnswerCache | None = None,
        verifier: PairScorer | None = None,
        egress_check: EgressCheck | None = None,
    ) -> None:
        if getattr(generator, "external", False) and egress_check is None:
            raise ValueError(
                "This model is outside this machine; an egress_check "
                "(opsmind.security.ProvenancePolicy) is required."
            )
        self._egress_check = egress_check
        self._searcher = searcher
        self._generator = generator
        self._top_k = top_k
        self._max_tokens = max_tokens
        self.style = style
        self._evidence_passages = evidence_passages
        self._evidence_min_score = evidence_min_score
        self.cache = cache
        self.verifier = verifier

    def answer(
        self,
        question: str,
        *,
        on_text: TextCallback | None = None,
        on_evidence: EvidenceCallback | None = None,
    ) -> Answer:
        """Answer one question.

        ``on_evidence`` receives the passages to show and the search time as soon
        as they are found; ``on_text`` receives the answer as it is written (all at
        once for a saved answer).
        """
        started = perf_counter()
        hits = self._searcher.search(question, top_k=self._top_k)
        sources = label_sources(hits)
        evidence = select_evidence(
            sources, count=self._evidence_passages, min_score=self._evidence_min_score
        )
        search_seconds = perf_counter() - started
        if on_evidence is not None:
            on_evidence(evidence, search_seconds)
        if not sources:
            return Answer(
                question,
                NOT_COVERED,
                AnswerStatus.NO_SOURCES,
                (),
                (),
                (),
                None,
                style=self.style,
                search_seconds=search_seconds,
            )

        # Before the cache and the model: a refusal must not depend on what was saved earlier.
        if self._egress_check is not None:
            self._egress_check([source.hit.chunk for source in sources])
        messages = build_messages(question, sources, self.style)
        # The key uses the normalised question, so "How many days?" matches "how many days".
        key_messages = build_messages(normalise_question(question), sources, self.style)
        generation = self.cache.get(key_messages) if self.cache else None
        from_cache = generation is not None
        if generation is not None:
            if on_text is not None:
                on_text(generation.text)
        else:
            if on_text is None:
                generation = self._generator.generate(messages, max_tokens=self._max_tokens)
            else:
                generation = self._generator.generate(
                    messages, max_tokens=self._max_tokens, on_text=on_text
                )
            if self.cache:
                self.cache.put(question, key_messages, generation)

        if self.style == "opsmind_cites":
            answer = cite_by_opsmind(question, sources, generation, self.verifier)
        else:
            status, cited, unknown = classify(generation.text, sources, generation)
            answer = Answer(
                question,
                generation.text,
                status,
                sources,
                cited,
                unknown,
                generation,
                raw_text=generation.text,
                style="model_cites",
            )
        return replace(
            answer, evidence=evidence, search_seconds=search_seconds, from_cache=from_cache
        )
