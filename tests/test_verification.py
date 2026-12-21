"""Meaning check: verdicts, labels and how they decide the answer's status."""

from dataclasses import replace

import pytest

from opsmind.generation.answer import AnswerService, AnswerStatus
from opsmind.generation.base import Generation
from opsmind.generation.verification import (
    Passage,
    Verdict,
    check_sentences,
    hypothesis,
    needs_check,
)
from opsmind.models import Chunk, SearchHit


def make_hit(rank: int, section: str, text: str, title: str = "") -> SearchHit:
    chunk = Chunk(f"DOC:1:{rank}", "DOC", "1", section, rank, 0, len(text), text, title)
    return SearchHit(chunk=chunk, score=1.0 - rank / 10, rank=rank)


HITS = [
    make_hit(1, "4. Carry-forward", "Up to 5 days carry forward and expire on 31 March."),
    make_hit(2, "2. Annual entitlement", "Employees receive 20 days per year."),
]


class FixedSearcher:
    def __init__(self, hits):
        self.hits = hits

    def search(self, question, *, top_k=3):
        return self.hits[:top_k]


class FakeGenerator:
    def __init__(self, text):
        self.text = text

    def generate(self, messages, *, max_tokens, on_text=None):
        return Generation(self.text, "fake", 100, 20, 0.1, False)


LEAVE = Passage("S1", "Annual Leave Policy", "1.0", "Up to 5 days carry forward.")
ENTITLEMENT = Passage("S2", "Annual Leave Policy", "1.0", "Employees receive 20 days per year.")


class FakeScorer:
    """Scores each (premise, hypothesis) pair from a table keyed by words in both."""

    def __init__(self, table):
        self.table = table  # {(premise word, hypothesis word): (entailment, contradiction)}
        self.calls = []

    def score(self, pairs):
        self.calls.append(list(pairs))
        out = []
        for premise, claim in pairs:
            scores = [v for (p, h), v in self.table.items() if p in premise and h in claim]
            out.append(scores[0] if scores else (0.1, 0.1))
        return out


def test_a_leading_yes_or_no_is_not_part_of_the_claim():
    assert hypothesis("No, USB storage devices are blocked.") == "USB storage devices are blocked."
    assert hypothesis("Yes. it applies.") == "It applies."
    assert hypothesis("Nobody may approve their own claim.") == (
        "Nobody may approve their own claim."
    )
    assert not needs_check("No.") and needs_check("No, it expires.")


def test_the_premise_names_the_document():
    assert LEAVE.premise == "Annual Leave Policy (version 1.0). Up to 5 days carry forward."
    assert Passage("S3", "", "1", "Text.").premise == "Text."


def test_verdicts_and_labels():
    scorer = FakeScorer(
        {
            ("20 days", "receive 20"): (0.9, 0.0),  # confirmed by S2
            ("20 days", "full 20"): (0.1, 0.8),  # contradicted by S2
        }
    )
    checks = check_sentences(
        ["You receive 20 days.", "You get the full 20 days in July.", "Parking is free."],
        [LEAVE, ENTITLEMENT],
        scorer,
    )
    assert [(c.verdict, c.label) for c in checks] == [
        (Verdict.CONFIRMED, "S2"),
        (Verdict.CONTRADICTED, "S2"),
        (Verdict.NOT_CONFIRMED, None),
    ]
    assert len(scorer.calls) == 1 and len(scorer.calls[0]) == 6  # one batch: 3 x 2 pairs


def test_a_confirming_passage_outweighs_a_contradicting_one():
    scorer = FakeScorer({("5 days", "5 days"): (0.8, 0.0), ("20 days", "5 days"): (0.0, 0.9)})
    (check,) = check_sentences(["Up to 5 days carry forward."], [LEAVE, ENTITLEMENT], scorer)
    assert (check.verdict, check.label) == (Verdict.CONFIRMED, "S1")


def answer_with(reply: str, table: dict):
    scorer = FakeScorer(table)
    service = AnswerService(FixedSearcher(HITS), FakeGenerator(reply), verifier=scorer)
    return service.answer("Q?")


def test_confirmed_sentences_get_the_confirming_passage_as_citation():
    answer = answer_with(
        "You can carry forward up to 5 days. They expire on 31 March.",
        {("carry forward", "carry forward"): (0.9, 0.0), ("31 March", "31 March"): (0.95, 0.0)},
    )
    assert answer.status is AnswerStatus.ANSWERED
    assert answer.text == "You can carry forward up to 5 days [S1]. They expire on 31 March [S1]."
    assert [c.verdict for c in answer.checks] == [Verdict.CONFIRMED, Verdict.CONFIRMED]


def test_citations_come_from_word_overlap_and_the_check_sets_only_the_status():
    # Since 2026-12-21 the check no longer removes citations (measured: it dropped the right
    # citation for 20 of 131 supported sentences). It still decides the status.
    answer = answer_with(
        "You receive 20 days. Joiners in July also get 20 days per year.",
        {("20 days", "receive 20"): (0.9, 0.0)},
    )
    assert answer.status is AnswerStatus.PARTLY_SUPPORTED
    assert answer.unsupported_sentences == ("Joiners in July also get 20 days per year.",)
    assert answer.text.split(". ")[1].endswith("[S2].")


def test_a_contradicted_sentence_makes_the_whole_answer_contradicted():
    answer = answer_with("Yes, you get the full 20 days.", {("20 days", "full 20"): (0.05, 0.9)})
    assert answer.status is AnswerStatus.CONTRADICTED
    assert answer.contradicted_sentences == ("Yes, you get the full 20 days.",)
    assert answer.unsupported_sentences == ("Yes, you get the full 20 days.",)


def test_nothing_confirmed_is_unsupported_and_refusals_are_not_checked():
    assert answer_with("Parking is free on Fridays.", {}).status is AnswerStatus.UNSUPPORTED
    refusal = answer_with("The provided policy documents do not answer this question.", {})
    assert refusal.status is AnswerStatus.NOT_COVERED and refusal.checks == ()


def test_without_a_verifier_word_overlap_decides_and_document_names_count():
    titled = [replace(h, chunk=replace(h.chunk, title="Annual Leave Policy")) for h in HITS]
    service = AnswerService(
        FixedSearcher(titled),
        FakeGenerator("Employees receive 20 days per year according to the Annual Leave Policy."),
    )
    answer = service.answer("Q?")
    # sec-001 (2026-12-08): naming the document lowered the overlap below 0.5.
    assert answer.status is AnswerStatus.ANSWERED and answer.cited_labels == ("S2",)
    assert answer.checks == ()


@pytest.mark.integration
def test_the_real_model_catches_the_contractor_contradiction():
    from opsmind.generation.verification import NliScorer

    security = Passage(
        "S1",
        "Information Security Policy",
        "1.0",
        "1. Scope\nThis policy applies to all employees, contractors and temporary staff "
        "who use systems or data of fictional Nexora Technologies.",
    )
    scorer = NliScorer.load()
    wrong, right = check_sentences(
        [
            "The Information Security Policy does not apply to contractors.",
            "Yes, the security policy applies to contractors.",
        ],
        [security],
        scorer,
    )
    assert wrong.verdict is Verdict.CONTRADICTED
    assert right.verdict is Verdict.CONFIRMED
