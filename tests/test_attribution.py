import pytest

from opsmind.generation.attribution import (
    AttributedSentence,
    attribute,
    base_form,
    render,
    strip_model_citations,
)

CARRY = "Employees may carry forward a maximum of 5 unused days. They expire on 31 March."
ENTITLEMENT = "Eligible employees receive 20 days of annual leave per calendar year."


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Twenty days [S1].", "Twenty days."),
        ("Twenty days [S1, S2]. Five [S3]", "Twenty days. Five"),
        ("[Source 1] This document does not say.", "This document does not say."),
        ("According to source S1, twenty days.", "twenty days."),
        ("As stated in passage 2 twenty days.", "twenty days."),
        ("[No] [S1] it is not approved.", "No it is not approved."),
    ],
)
def test_strip_model_citations(text, expected):
    assert strip_model_citations(text) == expected


def test_each_sentence_gets_its_best_source_only():
    sentences = attribute(
        "Eligible employees receive 20 days per calendar year. Unused days expire on 31 March.",
        [("S1", ENTITLEMENT), ("S2", CARRY)],
    )
    assert [s.label for s in sentences] == ["S1", "S2"]


def test_on_a_tie_the_higher_ranked_source_wins():
    sentences = attribute("Employees receive days.", [("S1", ENTITLEMENT), ("S2", ENTITLEMENT)])
    assert sentences[0].label == "S1"


def test_sentence_below_the_threshold_gets_no_source():
    (sentence,) = attribute("Therefore you cannot use them in June.", [("S1", CARRY)])
    assert sentence.label is None and sentence.needs_source


@pytest.mark.parametrize(
    ("word", "expected"),
    [
        ("applies", "apply"),
        ("contractors", "contractor"),
        ("days", "day"),
        ("expires", "expire"),
        ("process", "process"),
        ("status", "status"),
        ("this", "this"),
        ("bus", "bus"),
    ],
)
def test_base_form(word, expected):
    assert base_form(word) == expected


def test_singular_and_plural_forms_match():
    # Real case (qwen2.5:1.5b): marked unsupported because "apply"/"contractors" did not
    # match "applies"/"Contractor" in the scope section.
    scope = (
        "1. Scope\nThis policy applies to permanent full-time employees of fictional Nexora "
        "Technologies. Contractor leave arrangements are outside this policy's scope."
    )
    (sentence,) = attribute(
        "No, this annual leave policy does not apply to contractors.", [("S1", scope)]
    )
    assert sentence.label == "S1"


def test_sentence_without_content_words_needs_no_source():
    (sentence,) = attribute("No.", [("S1", CARRY)])
    assert sentence.label is None and not sentence.needs_source


def test_render_puts_the_label_before_the_final_punctuation():
    sentences = [
        AttributedSentence("Twenty days per year.", "S1", 1.0, True),
        AttributedSentence("Check with HR.", None, 0.0, True),
        AttributedSentence("Really?", "S2", 0.6, True),
    ]
    assert render(sentences) == "Twenty days per year [S1]. Check with HR. Really [S2]?"
