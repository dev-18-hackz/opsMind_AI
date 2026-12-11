import pytest

from opsmind.evaluation.label_scoring import (
    cohen_kappa,
    confusion,
    item_id,
    read_labels,
    wilson,
)

FLAGGED = ("not_confirmed", "contradicted")
HEADER = "item,labeller,correct,grounded,note\n"


def write(tmp_path, body: str):
    path = tmp_path / "labels.csv"
    path.write_text(HEADER + body, encoding="utf-8")
    return path


def test_item_ids_are_stable_and_depend_on_question_and_sentence():
    assert item_id("leave-001", "Five days.") == item_id("leave-001", "Five days.")
    assert item_id("leave-001", "Five days.") != item_id("leave-002", "Five days.")
    assert len(item_id("q", "s")) == 10


def test_labels_are_read_and_normalised(tmp_path):
    labels = read_labels(write(tmp_path, "a1,tushar,Yes,PARTLY,needs next sentence\n"))
    assert (labels[0].correct, labels[0].grounded, labels[0].note) == (
        "yes",
        "partly",
        "needs next sentence",
    )


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ("a1,tushar,maybe,yes,\n", "correct must be one of"),
        ("a1,tushar,yes,,\n", "grounded must be one of"),
        (",tushar,yes,yes,\n", "item and labeller are required"),
        ("a1,tushar,yes,yes,\na1,tushar,no,no,\n", "labelled twice"),
    ],
)
def test_bad_label_rows_are_rejected_with_the_row(tmp_path, body, message):
    with pytest.raises(ValueError, match=message):
        read_labels(write(tmp_path, body))


def test_a_flag_on_a_problem_sentence_is_a_true_positive():
    pairs = [
        ("not_confirmed", "no"),  # tp
        ("contradicted", "partly"),  # tp: partly counts as a problem
        ("contradicted", "yes"),  # fp
        ("confirmed", "yes"),  # tn
        ("confirmed", "no"),  # fn
        ("confirmed", "unsure"),  # left out
    ]
    result = confusion(pairs, flagged=FLAGGED)
    assert (result.tp, result.fp, result.tn, result.fn, result.unsure) == (2, 1, 1, 1, 1)
    rates = result.rates()
    assert rates["precision"] == 0.667
    assert rates["recall"] == 0.667
    assert rates["false_positive_rate"] == 0.5
    assert rates["specificity"] == 0.5


def test_only_the_named_verdicts_count_as_flags():
    result = confusion([("not_confirmed", "no")], flagged=("contradicted",))
    assert (result.tp, result.fn) == (0, 1)


def test_unknown_verdicts_are_refused():
    with pytest.raises(ValueError, match="Unknown verdict"):
        confusion([("ok", "yes")], flagged=FLAGGED)


def test_empty_cells_give_none_not_a_division_error():
    rates = confusion([("confirmed", "yes")], flagged=FLAGGED).rates()
    assert rates["recall"] is None and rates["recall_interval_95"] is None
    assert rates["precision"] is None and rates["f1"] is None


def test_wilson_interval_matches_the_textbook_value():
    # 8 of 10: Wilson 95% interval is about 0.490 to 0.943.
    assert wilson(8, 10) == [0.49, 0.943]
    assert wilson(0, 5)[0] == 0.0


def test_kappa_perfect_chance_and_mismatch():
    assert cohen_kappa(["yes", "no", "yes"], ["yes", "no", "yes"]) == 1.0
    # Observed 0.5, expected 0.5: no agreement beyond chance.
    assert cohen_kappa(["yes", "yes", "no", "no"], ["yes", "no", "yes", "no"]) == 0.0
    assert cohen_kappa([], []) is None
    with pytest.raises(ValueError, match="same items"):
        cohen_kappa(["yes"], [])
