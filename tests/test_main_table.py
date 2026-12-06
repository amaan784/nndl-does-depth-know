"""held-out scoring of every frozen method with paired intervals, on synthetic records"""

import json

import numpy as np
import pandas as pd
import pytest

from ddk.features import VARIANTS
from ddk.main_table import evaluate_methods, heldout_scores, method_kind
from ddk.metrics import auroc
from ddk.scorer import load_frozen
from ddk.selection import load_features, select_and_freeze
from table_fixtures import synthetic_table


def write_features(folder, split, seed, count=120, **source_changes):
    folder.mkdir()
    synthetic_table(split, count, seed=seed, variants=VARIANTS).to_parquet(folder / "features.parquet", index=False)
    source = {"run_id": f"{split}-run", "model_name": "tiny", "model_revision": "0" * 40, "lens": "tuned"}
    source.update(source_changes)
    meta = {"feature_schema_version": 1, "num_layers": 3, "source": source}
    (folder / "features_meta.json").write_text(json.dumps(meta))
    return folder


def frozen_and_test(tmp_path):
    fit_dir = write_features(tmp_path / "fit", "fit", seed=1)
    val_dir = write_features(tmp_path / "val", "val", seed=2)
    select_and_freeze(fit_dir, val_dir, tmp_path / "frozen", seed=4)
    test_dir = write_features(tmp_path / "test", "test", seed=3)
    return load_frozen(tmp_path / "frozen" / "frozen_config.yaml"), test_dir


def test_every_method_is_scored_on_the_same_records(tmp_path):
    frozen, test_dir = frozen_and_test(tmp_path)
    table, meta = load_features(test_dir)
    scores, counts = heldout_scores(frozen, table, meta)
    assert counts == {"evaluated": 120, "excluded": {}}
    assert scores["confidence"].tolist() == pytest.approx((1.0 - table.loc[table["variant"] == frozen.variant,
                                                                           "final_conf"]).tolist())
    # fitted one-column confidence and log prob detectors would only repeat the baselines
    expected = ["confidence", "logprob"]
    for name in frozen.prespecified:
        if name not in ("confidence", "logprob"):
            expected.append(name)
    expected.append("selected")
    assert list(scores.columns[-len(expected):]) == expected


def test_records_that_failed_are_counted_not_scored(tmp_path):
    frozen, test_dir = frozen_and_test(tmp_path)
    table, meta = load_features(test_dir)
    rows = table.index[table["variant"] == frozen.variant]
    table.loc[rows[:2], "status"] = "missing_layers"
    scores, counts = heldout_scores(frozen, table, meta)
    assert counts == {"evaluated": 118, "excluded": {"missing_layers": 2}}
    assert len(scores) == 118


def test_only_test_records_are_scored(tmp_path):
    frozen, test_dir = frozen_and_test(tmp_path)
    table, meta = load_features(test_dir)
    table.loc[0, "split"] = "val"
    with pytest.raises(ValueError, match="test records only"):
        heldout_scores(frozen, table, meta)


def test_features_from_another_lens_are_refused(tmp_path):
    frozen, test_dir = frozen_and_test(tmp_path)
    table, meta = load_features(test_dir)
    meta["source"]["lens"] = "logit"
    with pytest.raises(ValueError, match="frozen for"):
        heldout_scores(frozen, table, meta)


def test_table_rows_carry_auroc_and_paired_gap(tmp_path):
    frozen, test_dir = frozen_and_test(tmp_path)
    table, meta = load_features(test_dir)
    scores, _ = heldout_scores(frozen, table, meta)
    rows, bootstrap = evaluate_methods(scores, "correct_strict", seed=0, replicates=200, confidence=0.95)
    by_method = rows.set_index("method")
    expected = auroc(scores["selected"].to_numpy(), scores["correct_strict"].to_numpy())
    assert by_method.loc["selected", "auroc"] == expected
    assert by_method.loc["selected", "auroc_low"] <= expected <= by_method.loc["selected", "auroc_high"]
    assert np.isnan(by_method.loc["confidence", "gap_to_reference"])
    gap = by_method.loc["selected", "auroc"] - by_method.loc["confidence", "auroc"]
    assert by_method.loc["selected", "gap_to_reference"] == pytest.approx(gap)
    assert bootstrap["seed"] == 0 and bootstrap["replicates"] == 200
    assert by_method.loc["selected", "kind"] == "selected"


def test_method_kinds():
    assert method_kind("confidence") == "baseline"
    assert method_kind("semantic_entropy") == "baseline"
    assert method_kind("trajectory") == "prespecified"
    assert method_kind("selected") == "selected"
