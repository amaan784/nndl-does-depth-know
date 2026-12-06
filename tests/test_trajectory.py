"""feature definitions on traces small enough to check by hand"""

import math

import pytest

from ddk.trajectory import (
    TraceError,
    convergence_depth,
    flip_count,
    patience,
    scalar_features,
    trace_from_rows,
)
from trace_fixtures import LYON, PARIS, ex01_rows, layer_rows


def test_plan_twelve_layer_example():
    # the plan's trace a a a a a a a b b c c c
    features = scalar_features(list("AAAAAAABBCCC"))
    assert features["d"] == pytest.approx(10 / 12)
    assert features["f"] == 2
    assert features["r"] == pytest.approx(7 / 12)


def test_constant_prediction_converges_at_layer_one():
    features = scalar_features(list("AAAA"))
    assert features == {"d": 0.25, "f": 0.0, "r": 1.0}


def test_switch_at_the_final_layer():
    top_tokens = list("AAAAB")
    assert convergence_depth(top_tokens) == 1.0
    assert flip_count(top_tokens) == 1
    assert patience(top_tokens) == pytest.approx(4 / 5)


def test_prediction_leaves_the_winner_and_returns():
    # c is on top early, b takes over, then c wins from layer 6 onwards
    top_tokens = list("CCCBBCCCC")
    assert convergence_depth(top_tokens) == pytest.approx(6 / 9)
    assert flip_count(top_tokens) == 2
    assert patience(top_tokens) == pytest.approx(4 / 9)


def test_tied_runs_give_the_shared_length():
    top_tokens = list("AABB")
    assert patience(top_tokens) == 0.5
    assert convergence_depth(top_tokens) == 0.75


def test_single_layer_trace():
    assert scalar_features(["A"]) == {"d": 1.0, "f": 0.0, "r": 1.0}


def test_empty_trace_is_rejected():
    with pytest.raises(TraceError) as error:
        scalar_features([])
    assert error.value.reason == "empty_trace"


def test_ex01_trace_survives_shuffled_rows():
    shuffled = ex01_rows().sample(frac=1.0, random_state=3)
    assert shuffled["layer"].tolist() != [1, 2, 3]
    trace = trace_from_rows(shuffled, num_layers=3)
    assert trace.top_tokens == [LYON, PARIS, PARIS]
    assert trace.p_final == pytest.approx([0.20, 0.55, 0.80])
    assert trace.final_confidence == pytest.approx(0.80)
    assert flip_count(trace.top_tokens) == 1
    assert trace.entropy_attn == [2.0, 4.0, 6.0]


def test_missing_layer_is_rejected():
    rows = ex01_rows()
    rows = rows[rows["layer"] != 2]
    with pytest.raises(TraceError) as error:
        trace_from_rows(rows)
    assert error.value.reason == "missing_layers"


def test_wrong_layer_count_is_rejected():
    with pytest.raises(TraceError) as error:
        trace_from_rows(ex01_rows(), num_layers=4)
    assert error.value.reason == "missing_layers"


def test_duplicate_layer_is_rejected():
    rows = ex01_rows()
    doubled = rows.iloc[[0, 1, 1, 2]]
    with pytest.raises(TraceError) as error:
        trace_from_rows(doubled)
    assert error.value.reason == "duplicate_layers"


def test_non_finite_value_is_rejected():
    rows = ex01_rows()
    rows.loc[1, "entropy_mlp"] = math.nan
    with pytest.raises(TraceError) as error:
        trace_from_rows(rows)
    assert error.value.reason == "non_finite"


def test_final_top_must_match_the_last_layer():
    rows = layer_rows("ex02", 0, [LYON, PARIS, PARIS], [0.2, 0.5, 0.9])
    rows["final_top_token_id"] = LYON
    with pytest.raises(TraceError) as error:
        trace_from_rows(rows)
    assert error.value.reason == "final_top_mismatch"


def test_no_rows_is_rejected():
    with pytest.raises(TraceError) as error:
        trace_from_rows(ex01_rows().iloc[0:0])
    assert error.value.reason == "empty_trace"
