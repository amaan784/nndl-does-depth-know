"""l2 logistic regression, the split guard and validation selection"""

import math

import numpy as np
import pandas as pd
import pytest

from ddk.baselines import candidate_feature_sets
from ddk.detector import (
    common_ok_ids,
    compare_on_validation,
    fit_detector,
    fit_logistic,
    select_best,
)
from ddk.metrics import auroc
from table_fixtures import synthetic_table


def test_matches_sklearn_on_the_same_objective():
    sklearn_linear = pytest.importorskip("sklearn.linear_model")
    rng = np.random.default_rng(0)
    features = rng.normal(size=(300, 4))
    errors = (features[:, 0] - 0.5 * features[:, 2] + rng.normal(size=300) > 0).astype(float)
    weights, bias, _ = fit_logistic(features, errors, l2=2.0)
    # sklearn minimizes c times the summed loss plus half the squared weights, so c = 1 / l2
    reference = sklearn_linear.LogisticRegression(C=0.5, tol=1e-10, max_iter=10000).fit(features, errors)
    assert weights == pytest.approx(reference.coef_[0], abs=1e-5)
    assert bias == pytest.approx(reference.intercept_[0], abs=1e-5)


def test_returned_weights_zero_the_penalized_gradient():
    # runs without scikit-learn, which is not in the requirements
    rng = np.random.default_rng(3)
    features = rng.normal(size=(200, 3))
    errors = (features[:, 1] + rng.normal(size=200) > 0).astype(float)
    weights, bias, _ = fit_logistic(features, errors, l2=1.5)
    residual = 1.0 / (1.0 + np.exp(-(features @ weights + bias))) - errors
    gradient = features.T @ residual + 1.5 * weights
    assert np.abs(gradient).max() < 1e-6
    assert abs(residual.sum()) < 1e-6


def test_separable_data_still_converges():
    features = np.array([[0.0], [1.0], [2.0], [3.0]])
    errors = np.array([0.0, 0.0, 1.0, 1.0])
    weights, bias, iterations = fit_logistic(features, errors, l2=1.0)
    assert math.isfinite(weights[0]) and math.isfinite(bias)
    assert weights[0] > 0
    assert iterations < 100


def test_non_positive_l2_is_rejected():
    with pytest.raises(ValueError, match="l2"):
        fit_logistic(np.zeros((2, 1)), np.array([0.0, 1.0]), l2=0.0)


def test_detector_ranks_errors_higher_on_validation():
    fit_table = synthetic_table("fit", 200, seed=1, variants=("first_content",))
    val_table = synthetic_table("val", 200, seed=2, variants=("first_content",))
    detector = fit_detector(fit_table, ["d"])
    # d rises for wrong answers in the fixture, so its weight must be positive
    assert detector.weights[0] > 0
    assert auroc(detector.risk(val_table), val_table["correct_strict"]) > 0.8


def test_pilot_rows_next_to_a_full_run_are_refused():
    table = synthetic_table("fit", 30, seed=1, variants=("first_content",))
    doubled = pd.concat([table, table.assign(run_id="pilot-run")], ignore_index=True)
    with pytest.raises(ValueError, match="repeat a question"):
        fit_detector(doubled, ["d"])


def test_validation_with_several_samples_per_question_is_refused():
    fit_table = synthetic_table("fit", 40, seed=1)
    val_table = synthetic_table("val", 40, seed=2)
    sampled = pd.concat([val_table, val_table.assign(sample_idx=1)], ignore_index=True)
    with pytest.raises(ValueError, match="repeat a question"):
        compare_on_validation(fit_table, sampled, {"d": ["d"]}, ["first_content", "last_token"])


def test_test_rows_never_reach_a_fit():
    table = synthetic_table("fit", 20, seed=1, variants=("first_content",))
    table.loc[3, "split"] = "test"
    with pytest.raises(ValueError, match="test rows never inform a fit"):
        fit_detector(table, ["d"])


def test_single_class_fit_is_rejected():
    table = synthetic_table("fit", 20, seed=1, variants=("first_content",))
    table["correct_strict"] = 1
    with pytest.raises(ValueError, match="both correct and wrong"):
        fit_detector(table, ["d"])


def test_constant_column_is_left_unscaled():
    table = synthetic_table("fit", 40, seed=4, variants=("first_content",))
    table["f"] = 2.0
    detector = fit_detector(table, ["d", "f"])
    assert detector.scale[1] == 1.0
    assert detector.weights[1] == pytest.approx(0.0, abs=1e-9)


def test_records_that_failed_are_left_out_and_missing_columns_are_named():
    table = synthetic_table("fit", 40, seed=4, variants=("first_content",))
    table.loc[0, "status"] = "no_content_token"
    table.loc[0, "d"] = math.nan
    fit_detector(table, ["d"])
    with pytest.raises(ValueError, match="missing"):
        fit_detector(table, ["d", "entropy_total"])


def test_common_ok_ids_share_one_denominator():
    table = synthetic_table("val", 5, seed=0)
    first_rows = table.index[table["variant"] == "first_content"]
    table.loc[first_rows[0], "status"] = "no_content_token"
    shared = common_ok_ids(table, ["first_content", "last_token"])
    assert len(shared) == 4
    assert ("run0", "val0000", 0) not in shared


def test_select_best_applies_the_tie_rule():
    comparison = pd.DataFrame(
        [
            {"variant": "last_token", "feature_set": "trajectory", "n_features": 3, "val_auroc": 0.7},
            {"variant": "last_token", "feature_set": "d", "n_features": 1, "val_auroc": 0.7},
            {"variant": "first_content", "feature_set": "f", "n_features": 1, "val_auroc": math.nan},
            {"variant": "first_content", "feature_set": "r", "n_features": 1, "val_auroc": 0.6},
        ]
    )
    assert select_best(comparison)["feature_set"] == "d"
    with pytest.raises(ValueError, match="no candidate"):
        select_best(comparison.assign(val_auroc=math.nan))


def test_validation_comparison_covers_every_candidate():
    fit_table = synthetic_table("fit", 120, seed=5)
    val_table = synthetic_table("val", 120, seed=6)
    sets = candidate_feature_sets(3)
    comparison, detectors = compare_on_validation(fit_table, val_table, sets, ["first_content", "last_token"])
    # every base set per variant, plus scalars added to that variant's best readout
    assert len(comparison) == 2 * (len(sets) + 1)
    assert comparison["n_val"].nunique() == 1
    assert comparison["feature_set"].str.startswith("scalars+").sum() == 2
    assert set(detectors) == set(zip(comparison["variant"], comparison["feature_set"]))


def test_validation_comparison_refuses_test_rows():
    fit_table = synthetic_table("fit", 30, seed=5)
    test_table = synthetic_table("test", 30, seed=6)
    with pytest.raises(ValueError, match="'val'"):
        compare_on_validation(fit_table, test_table, {"d": ["d"]}, ["first_content"])
