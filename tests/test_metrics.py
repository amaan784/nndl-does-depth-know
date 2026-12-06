"""metric direction on rankings small enough to check by hand"""

import math

import pytest

from ddk.metrics import aurc, auroc, risk_coverage_curve, selective_risk_at


def test_plan_scorer_example():
    # risks 0.10, 0.20, 0.80 for answers that are correct, wrong, correct
    risk = [0.10, 0.20, 0.80]
    correct = [1, 0, 1]
    curve = risk_coverage_curve(risk, correct)
    assert curve["coverage"].tolist() == pytest.approx([1 / 3, 2 / 3, 1.0])
    assert curve["selective_risk"].tolist() == pytest.approx([0.0, 0.5, 1 / 3])
    # the one error outranks one of the two correct answers
    assert auroc(risk, correct) == pytest.approx(0.5)


def test_perfect_order():
    risk = [0.1, 0.2, 0.7, 0.9]
    correct = [1, 1, 0, 0]
    assert auroc(risk, correct) == 1.0
    curve = risk_coverage_curve(risk, correct)
    assert curve["selective_risk"].tolist() == pytest.approx([0.0, 0.0, 1 / 3, 0.5])


def test_reversed_order_scores_zero():
    assert auroc([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0]) == 0.0


def test_ties_count_half():
    assert auroc([0.5, 0.5], [1, 0]) == 0.5
    assert auroc([0.2, 0.5, 0.5], [1, 1, 0]) == pytest.approx(0.75)


def test_tied_scores_are_accepted_together():
    curve = risk_coverage_curve([0.3, 0.3, 0.1], [0, 1, 1])
    assert curve["accepted"].tolist() == [1, 3]
    assert curve["selective_risk"].tolist() == pytest.approx([0.0, 1 / 3])


def test_one_class_gives_nan_not_half():
    # the plan's quantization case: both retained answers are correct
    assert math.isnan(auroc([0.2, 0.7], [1, 1]))
    assert math.isnan(auroc([0.2, 0.7], [0, 0]))


def test_selective_risk_at_coverage():
    curve = risk_coverage_curve([0.1, 0.2, 0.7, 0.9], [1, 1, 0, 0])
    assert selective_risk_at(curve, 0.5) == 0.0
    assert selective_risk_at(curve, 0.75) == pytest.approx(1 / 3)
    assert selective_risk_at(curve, 1.0) == 0.5
    with pytest.raises(ValueError, match="coverage"):
        selective_risk_at(curve, 0.0)


def test_aurc_weights_each_point_by_answers_added():
    perfect = risk_coverage_curve([0.1, 0.2, 0.7, 0.9], [1, 1, 0, 0])
    assert aurc(perfect) == pytest.approx((0 + 0 + 1 / 3 + 1 / 2) / 4)
    tied = risk_coverage_curve([0.3, 0.3, 0.1], [0, 1, 1])
    assert aurc(tied) == pytest.approx((0.0 * 1 + (1 / 3) * 2) / 3)


@pytest.mark.parametrize(
    "risk,correct,message",
    [
        ([0.1, math.nan], [1, 0], "finite"),
        ([0.1, 0.2], [1, 2], "0 or 1"),
        ([0.1, 0.2, 0.3], [1, 0], "same length"),
    ],
)
def test_invalid_inputs_are_rejected(risk, correct, message):
    with pytest.raises(ValueError, match=message):
        auroc(risk, correct)


def test_empty_curve_is_rejected():
    with pytest.raises(ValueError, match="no records"):
        risk_coverage_curve([], [])
