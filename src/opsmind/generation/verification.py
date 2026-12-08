"""Meaning check: does a passage actually say what an answer sentence says?

Word overlap (``attribution.py``) only shows that a sentence reuses a passage's
words. "You receive the full 20 days" and "the policy does not apply to
contractors" reuse the words of passages that say the opposite. A small natural
language inference (NLI) model reads the passage and the sentence together and
gives three probabilities: the passage entails the sentence, contradicts it, or
neither.

Measured on 115 saved answers from 2026-12-08 (23 with a false claim, 92
correct; PROGRESS.md, Step 30):

* word overlap flagged 3 of 23 wrong answers and 11 of 92 correct ones;
* this check flags 18 of 23 wrong answers and 17 of 92 correct ones.

So it is far better at catching wrong answers, at the cost of asking the reader
to check some correct ones. It does not judge whether a passage is the right
one for the question (an off-topic question answered from a real passage passes),
and it cannot judge a bare "Yes." or "No." against the question.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Protocol, Self

import numpy as np

from opsmind.generation.attribution import content_words

NLI_MODEL = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"  # MIT licence
# The exact model commit, so results stay reproducible if the model is updated upstream.
NLI_REVISION = "6f5cf0a2b59cabb106aca4c287eed12e357e90eb"
# The measured results hardly changed between 0.3 and 0.7, so the usual 0.5 is kept.
ENTAILMENT_THRESHOLD = 0.5
CONTRADICTION_THRESHOLD = 0.5


class Verdict(StrEnum):
    CONFIRMED = "confirmed"  # a passage says this
    CONTRADICTED = "contradicted"  # a passage says the opposite and none confirms it
    NOT_CONFIRMED = "not_confirmed"  # no passage says this: check it


@dataclass(frozen=True)
class Passage:
    label: str
    title: str
    version: str
    text: str

    @property
    def premise(self) -> str:
        """The passage as the check reads it; the document name gives context."""
        if not self.title:
            return self.text
        return f"{self.title} (version {self.version}). {self.text}"


@dataclass(frozen=True)
class SentenceCheck:
    sentence: str
    verdict: Verdict
    label: str | None  # the confirming (or contradicting) passage
    entailment: float  # highest over the passages
    contradiction: float  # highest over the passages


class PairScorer(Protocol):
    def score(self, pairs: Sequence[tuple[str, str]]) -> list[tuple[float, float]]:
        """(entailment, contradiction) probability for each (premise, hypothesis) pair."""
        ...


def hypothesis(sentence: str) -> str:
    """The claim to check: a leading "Yes," or "No," is dropped.

    The model cannot judge "No, USB storage devices are blocked" against a
    passage that never says "no"; the rest of the sentence carries the claim.
    """
    words = sentence.split(maxsplit=1)
    if len(words) == 2 and words[0].strip(",.;:!").lower() in {"yes", "no"}:
        rest = words[1]
        return rest[0].upper() + rest[1:]
    return sentence


def check_sentences(
    sentences: Sequence[str],
    passages: Sequence[Passage],
    scorer: PairScorer,
    *,
    entailment_threshold: float = ENTAILMENT_THRESHOLD,
    contradiction_threshold: float = CONTRADICTION_THRESHOLD,
) -> tuple[SentenceCheck, ...]:
    """Check each sentence against each passage; all pairs are scored in one batch."""
    pairs = [(p.premise, hypothesis(s)) for s in sentences for p in passages]
    scores = scorer.score(pairs) if pairs else []
    checks = []
    for i, sentence in enumerate(sentences):
        row = scores[i * len(passages) : (i + 1) * len(passages)]
        if not row:
            checks.append(SentenceCheck(sentence, Verdict.NOT_CONFIRMED, None, 0.0, 0.0))
            continue
        best = max(range(len(row)), key=lambda j: row[j][0])
        worst = max(range(len(row)), key=lambda j: row[j][1])
        entailment, contradiction = row[best][0], row[worst][1]
        if entailment >= entailment_threshold:
            verdict, label = Verdict.CONFIRMED, passages[best].label
        elif contradiction >= contradiction_threshold:
            verdict, label = Verdict.CONTRADICTED, passages[worst].label
        else:
            verdict, label = Verdict.NOT_CONFIRMED, None
        checks.append(SentenceCheck(sentence, verdict, label, entailment, contradiction))
    return tuple(checks)


def needs_check(sentence: str) -> bool:
    """A sentence with no content words ("Yes.") states nothing to check."""
    return bool(content_words(hypothesis(sentence)))


class NliScorer:
    """The pinned NLI model on the CPU (about 370 MB, downloaded once)."""

    def __init__(self, model: Any) -> None:
        self._model = model
        labels = {name.lower(): index for index, name in model.config.id2label.items()}
        self._entailment, self._contradiction = labels["entailment"], labels["contradiction"]

    @classmethod
    def load(cls, cache_dir: Path | None = None, *, allow_download: bool = True) -> Self:
        """Load the local copy if there is one; download it only if missing."""
        # Imported here because it takes a few seconds; tests with a fake scorer skip it.
        import torch
        from sentence_transformers import CrossEncoder
        from transformers.utils import logging as transformers_logging

        transformers_logging.disable_progress_bar()

        def build(local_only: bool) -> Any:
            return CrossEncoder(
                NLI_MODEL,
                revision=NLI_REVISION,
                device="cpu",
                cache_folder=str(cache_dir) if cache_dir else None,
                local_files_only=local_only,
                trust_remote_code=False,
                # The stored weights are half precision; on a CPU full precision is faster
                # and is what the measurement used.
                model_kwargs={"dtype": torch.float32},
            )

        try:
            return cls(build(local_only=True))
        except OSError:
            if not allow_download:
                raise
            return cls(build(local_only=False))

    def score(self, pairs: Sequence[tuple[str, str]]) -> list[tuple[float, float]]:
        if not pairs:
            return []
        logits = np.asarray(
            self._model.predict(list(pairs), batch_size=16, show_progress_bar=False),
            dtype=np.float64,
        )
        logits = logits - logits.max(axis=1, keepdims=True)
        probabilities = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
        return [
            (float(row[self._entailment]), float(row[self._contradiction])) for row in probabilities
        ]
