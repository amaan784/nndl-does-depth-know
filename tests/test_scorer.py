"""freezing the selected detector and scoring records with it"""

import math

import numpy as np
import pytest
import yaml

from ddk.detector import SELECTION_RULE, compare_on_validation, select_best
from ddk.scorer import freeze, load_frozen, save_frozen, score_records
from table_fixtures import synthetic_table

VARIANTS = ["first_content", "last_token"]


def meta(run_id, revision="0" * 40, lens="logit", num_layers=3, schema=1):
    source = {"run_id": run_id, "model_name": "tiny", "model_revision": revision, "lens": lens,
              "seed": 0, "precision": "fp16", "cache_schema_version": 1}
    return {"num_layers": num_layers, "feature_schema_version": schema, "source": source}


def frozen_on_fixtures():
    fit_table = synthetic_table("fit", 100, seed=5)
    val_table = synthetic_table("val", 100, seed=6)
    sets = {"confidence": ["final_conf"], "d": ["d"], "scalars": ["d", "f", "r"]}
    comparison, detectors = compare_on_validation(fit_table, val_table, sets, VARIANTS)
    selected = select_best(comparison)
    detector = detectors[(selected["variant"], selected["feature_set"])]
    frozen = freeze(detector, selected, comparison, meta("fit-run"), meta("val-run"), "correct_strict", seed=13)
    return frozen, val_table


def test_frozen_config_round_trips_and_scores_the_same(tmp_path):
    frozen, val_table = frozen_on_fixtures()
    path = tmp_path / "frozen_config.yaml"
    save_frozen(frozen, path)
    loaded = load_frozen(path)
    before = score_records(frozen, val_table, meta("val-run"))
    after = score_records(loaded, val_table, meta("val-run"))
    assert np.array_equal(before["risk"].to_numpy(), after["risk"].to_numpy())
    assert loaded.detector.columns == frozen.detector.columns


def test_frozen_config_records_every_choice(tmp_path):
    frozen, _ = frozen_on_fixtures()
    path = tmp_path / "frozen_config.yaml"
    save_frozen(frozen, path)
    saved = yaml.safe_load(path.read_text())
    for field in ("variant", "feature_set", "label", "seed", "model_revision", "lens", "positive_class",
                  "selection_rule", "validation", "fit_run", "val_run", "feature_schema_version", "git_dirty"):
        assert field in saved
    assert saved["fit_source"]["precision"] == "fp16"
    assert saved["val_source"]["run_id"] == "val-run"
    for field in ("columns", "mean", "scale", "weights", "bias", "l2"):
        assert field in saved["detector"]
    assert saved["positive_class"] == "wrong answer"
    assert saved["seed"] == 13


def test_records_that_failed_keep_their_status_and_get_no_risk():
    frozen, val_table = frozen_on_fixtures()
    rows = val_table.index[val_table["variant"] == frozen.variant]
    val_table.loc[rows[0], "status"] = "missing_layers"
    for column in frozen.detector.columns:
        val_table.loc[rows[0], column] = math.nan
    scores = score_records(frozen, val_table, meta("val-run"))
    assert scores.loc[0, "status"] == "missing_layers"
    assert math.isnan(scores.loc[0, "risk"])
    assert scores["risk"].notna().sum() == len(scores) - 1


@pytest.mark.parametrize("changes", [{"revision": "1" * 40}, {"lens": "tuned"}, {"num_layers": 4}, {"schema": 2}])
def test_features_from_another_model_or_lens_are_refused(changes):
    frozen, val_table = frozen_on_fixtures()
    with pytest.raises(ValueError, match="frozen for"):
        score_records(frozen, val_table, meta("val-run", **changes))


def test_fit_and_val_from_different_models_cannot_be_frozen():
    fit_table = synthetic_table("fit", 60, seed=5)
    val_table = synthetic_table("val", 60, seed=6)
    comparison, detectors = compare_on_validation(fit_table, val_table, {"d": ["d"]}, VARIANTS)
    selected = select_best(comparison)
    detector = detectors[(selected["variant"], selected["feature_set"])]
    with pytest.raises(ValueError, match="one detector belongs to one model"):
        freeze(detector, selected, comparison, meta("fit-run"), meta("val-run", revision="2" * 40),
               "correct_strict", seed=0)


def test_the_rule_actually_applied_is_frozen():
    fit_table = synthetic_table("fit", 100, seed=5)
    val_table = synthetic_table("val", 100, seed=6)
    sets = {"confidence": ["final_conf"], "d": ["d"], "scalars": ["d", "f", "r"]}
    comparison, detectors = compare_on_validation(fit_table, val_table, sets, VARIANTS)
    loose = dict(SELECTION_RULE, tie_tolerance=0.5)
    selected = select_best(comparison, loose)
    detector = detectors[(selected["variant"], selected["feature_set"])]
    frozen = freeze(detector, selected, comparison, meta("fit-run"), meta("val-run"), "correct_strict", 0,
                    rule=loose)
    assert frozen.selection_rule["tie_tolerance"] == 0.5


def test_a_detector_that_is_not_the_selection_cannot_be_frozen():
    fit_table = synthetic_table("fit", 100, seed=5)
    val_table = synthetic_table("val", 100, seed=6)
    sets = {"confidence": ["final_conf"], "d": ["d"], "scalars": ["d", "f", "r"]}
    comparison, detectors = compare_on_validation(fit_table, val_table, sets, VARIANTS)
    selected = select_best(comparison)
    loser = comparison[comparison["val_auroc"] < selected["val_auroc"]].iloc[0]
    with pytest.raises(ValueError, match="the rule picks"):
        freeze(detectors[(loser["variant"], loser["feature_set"])], loser, comparison, meta("fit-run"),
               meta("val-run"), "correct_strict", 0)
    other = "scalars" if selected["n_features"] == 1 else "d"
    with pytest.raises(ValueError, match="columns"):
        freeze(detectors[(selected["variant"], other)], selected, comparison, meta("fit-run"), meta("val-run"),
               "correct_strict", 0)


def test_other_frozen_schema_is_refused(tmp_path):
    frozen, _ = frozen_on_fixtures()
    path = tmp_path / "frozen_config.yaml"
    save_frozen(frozen, path)
    saved = yaml.safe_load(path.read_text())
    saved["frozen_schema_version"] = 99
    path.write_text(yaml.safe_dump(saved))
    with pytest.raises(ValueError, match="frozen schema 99"):
        load_frozen(path)


def test_missing_variant_is_refused():
    frozen, val_table = frozen_on_fixtures()
    other = val_table[val_table["variant"] != frozen.variant]
    with pytest.raises(ValueError, match="no records"):
        score_records(frozen, other, meta("val-run"))
