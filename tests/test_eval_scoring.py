import pytest

from opsmind.evaluation.dataset import EvalQuestion, Fact
from opsmind.evaluation.scoring import score_answer, split_sentences, word_overlap
from opsmind.generation.answer import NOT_COVERED, Answer, AnswerStatus, LabelledSource
from opsmind.models import Chunk, SearchHit

ENTITLEMENT = (
    "2. Annual entitlement\nEligible employees receive 20 days of annual leave per calendar "
    "year. Public holidays are separate from this allowance."
)
CARRY_FORWARD = (
    "4. Carry-forward\nEmployees may carry forward a maximum of 5 unused annual leave days into "
    "the next calendar year. Carried-forward days expire on 31 March of that next year. Any "
    "exception requires written approval from Human Resources."
)


def source(label: str, section: str, text: str) -> LabelledSource:
    chunk = Chunk(f"D:1:{label}", "D", "1", section, 0, 0, len(text), text)
    return LabelledSource(label, SearchHit(chunk, 0.5, int(label[1:])))


SOURCES = (
    source("S1", "2. Annual entitlement", ENTITLEMENT),
    source("S2", "4. Carry-forward", CARRY_FORWARD),
)


def fact(name: str, *patterns: str) -> Fact:
    import re

    return Fact(name, tuple(re.compile(p, re.IGNORECASE) for p in patterns))


CARRY_QUESTION = EvalQuestion(
    id="leave-001",
    question="Can I keep unused holiday days for next year?",
    answerable=True,
    expected_sections=("4. Carry-forward",),
    required_facts=(
        fact("at most 5 days", r"\b5\b[^.]{0,40}days"),
        fact("expire on 31 March", r"31 march"),
        fact("exceptions need approval", "exception", "approv"),
    ),
    forbidden=(fact("always needs approval", r"always[^.]*approv"),),
    split="development",
)


def make_answer(text: str, status: AnswerStatus = AnswerStatus.ANSWERED) -> Answer:
    return Answer("q", text, status, SOURCES, (), (), None)


# ---- Sentences and overlap ----


def test_citation_block_after_the_full_stop_belongs_to_the_sentence_before():
    text = "First sentence. Second sentence about March. [S1, S2]"
    assert split_sentences(text) == [
        ("First sentence.", ()),
        ("Second sentence about March.", ("S1", "S2")),
    ]


def test_citations_inside_sentences_are_kept_with_them():
    assert split_sentences("Twenty days [S1]. Five carry over [S2].") == [
        ("Twenty days .", ("S1",)),
        ("Five carry over .", ("S2",)),
    ]


def test_overlap_counts_content_words_only():
    assert word_overlap("Carried-forward days expire on 31 March.", CARRY_FORWARD) == 1.0
    assert word_overlap("Carried-forward days expire on 31 March.", ENTITLEMENT) < 0.5
    assert word_overlap("The of and.", CARRY_FORWARD) == 0.0


# ---- Scoring a real answer seen on 2026-12-07 ----

REAL_CARRY_FORWARD_ANSWER = (
    "Yes, employees may carry forward a maximum of 5 unused annual leave days into the next "
    "calendar year. However, these carried-forward days expire on 31 March of that next year. "
    "[S1, S2]"
)


def test_scores_the_real_carry_forward_answer_like_the_manual_review():
    score = score_answer(CARRY_QUESTION, make_answer(REAL_CARRY_FORWARD_ANSWER))
    assert score.behaviour_correct
    assert score.facts_found == ("at most 5 days", "expire on 31 March")
    assert score.facts_missing == ("exceptions need approval",)
    assert score.forbidden_found == ()
    # The first sentence has no citation; of the two cited sources, only S2 supports it.
    assert len(score.uncited_sentences) == 1
    assert [(c.label, c.supported) for c in score.citations] == [("S1", False), ("S2", True)]
    assert score.expected_section_rank == 2
    assert not score.passed  # one required fact is missing


def test_baseline_is_the_top_passage_alone():
    score = score_answer(CARRY_QUESTION, make_answer("Anything."))
    # The top passage (S1, entitlement) contains none of the carry-forward facts.
    assert score.baseline_facts_found == ()


def test_forbidden_claim_is_reported():
    answer = make_answer("Carry-forward always requires HR approval [S2].")
    assert score_answer(CARRY_QUESTION, answer).forbidden_found == ("always needs approval",)


def test_refusing_an_answerable_question_is_wrong_behaviour():
    score = score_answer(CARRY_QUESTION, make_answer(NOT_COVERED, AnswerStatus.NOT_COVERED))
    assert not score.behaviour_correct
    assert score.citations == () and score.uncited_sentences == ()


@pytest.mark.parametrize(
    ("status", "correct"),
    [
        (AnswerStatus.NOT_COVERED, True),
        (AnswerStatus.NO_SOURCES, True),
        (AnswerStatus.ANSWERED, False),
        (AnswerStatus.UNCITED, False),
    ],
)
def test_unanswerable_questions_must_be_refused(status, correct):
    question = EvalQuestion("q", "Sick leave?", False, (), (), (), "development")
    assert score_answer(question, make_answer("text", status)).behaviour_correct is correct


def test_an_answer_with_a_forbidden_claim_does_not_pass_even_with_all_facts():
    text = (
        "Carry-forward always requires HR approval: up to 5 days, expiring 31 March, "
        "with exceptions approved by HR [S2]."
    )
    score = score_answer(CARRY_QUESTION, make_answer(text))
    assert score.behaviour_correct and not score.facts_missing
    assert score.forbidden_found == ("always needs approval",)
    assert not score.passed


def test_facts_in_the_passages_shown_first_are_counted():
    from dataclasses import replace

    answer = make_answer("Five days [S2].")
    assert score_answer(CARRY_QUESTION, answer).evidence_facts_found == ()  # nothing shown
    only_entitlement = replace(answer, evidence=SOURCES[:1])
    assert score_answer(CARRY_QUESTION, only_entitlement).evidence_facts_found == ()
    both = replace(answer, evidence=SOURCES)
    assert score_answer(CARRY_QUESTION, both).evidence_facts_found == (
        "at most 5 days",
        "expire on 31 March",
        "exceptions need approval",
    )


def test_the_same_section_name_in_another_document_is_not_a_retrieval_hit():
    from dataclasses import replace

    question = replace(CARRY_QUESTION, document_id="OTHER-DOC")
    assert score_answer(question, make_answer("Up to 5 days [S2].")).expected_section_rank is None
    question = replace(CARRY_QUESTION, document_id="D", document_version="1")
    assert score_answer(question, make_answer("Up to 5 days [S2].")).expected_section_rank == 2
