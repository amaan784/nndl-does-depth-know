"""held-out scoring of every frozen method with paired intervals, on synthetic records"""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ddk.feature_run import FEATURE_SCHEMA_VERSION
from ddk.features import VARIANTS
from ddk.main_table import (
    evaluate_methods,
    heldout_scores,
    method_kind,
    semantic_subset_scores,
    write_main_table,
)
from ddk.metrics import auroc
from ddk.scorer import load_frozen
from ddk.selection import load_features, select_and_freeze
from table_fixtures import synthetic_table

ROOT = Path(__file__).resolve().parents[1]


def write_features(folder, split, seed, count=120, **source_changes):
    folder.mkdir()
    synthetic_table(split, count, seed=seed, variants=VARIANTS).to_parquet(folder / "features.parquet", index=False)
    source = {"run_id": f"{split}-run", "model_name": "tiny", "model_revision": "0" * 40, "lens": "tuned"}
    source.update(source_changes)
    meta = {"feature_schema_version": FEATURE_SCHEMA_VERSION, "num_layers": 3, "source": source}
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


def fake_semantic(test_dir, count):
    """semantic entropy for the first test questions, values made up for the fixture only"""
    table = pd.read_parquet(test_dir / "features.parquet")
    ids = table["question_id"].drop_duplicates().tolist()[:count]
    entropies = np.linspace(0.0, 1.5, num=count)
    return pd.DataFrame({"question_id": ids, "semantic_entropy": entropies})


def test_semantic_subset_keeps_matched_questions(tmp_path):
    frozen, test_dir = frozen_and_test(tmp_path)
    table, meta = load_features(test_dir)
    scores, _ = heldout_scores(frozen, table, meta)
    matched = semantic_subset_scores(scores, fake_semantic(test_dir, 40))
    assert len(matched) == 40
    assert matched["semantic_entropy"].iloc[0] == 0.0
    with pytest.raises(ValueError, match="repeated"):
        semantic_subset_scores(scores, pd.concat([fake_semantic(test_dir, 3)] * 2))
    with pytest.raises(ValueError, match="no held-out question"):
        semantic_subset_scores(scores, pd.DataFrame({"question_id": ["elsewhere"], "semantic_entropy": [0.1]}))


def test_main_table_for_two_models_with_a_semantic_subset(tmp_path):
    frozen, test_dir = frozen_and_test(tmp_path)
    frozen_path = tmp_path / "frozen" / "frozen_config.yaml"
    semantic_path = tmp_path / "semantic_entropy.parquet"
    fake_semantic(test_dir, 50).to_parquet(semantic_path, index=False)
    runs = {"qwen": (frozen_path, test_dir), "smollm2": (frozen_path, test_dir)}
    table = write_main_table(runs, tmp_path / "main", {"qwen": semantic_path}, replicates=100)
    held_out = table[table["evaluated_on"] == "held-out"]
    subset = table[table["evaluated_on"] == "semantic-entropy subset"]
    assert held_out.groupby("model")["n"].unique().to_dict() == {"qwen": [120], "smollm2": [120]}
    assert subset["method"].tolist() == ["confidence", "selected", "semantic_entropy"]
    assert (subset["n"] == 50).all() and (subset["model"] == "qwen").all()
    for name in ("main_table.csv", "heldout_scores.parquet", "risk_coverage.pdf", "main_table_meta.json"):
        assert (tmp_path / "main" / name).exists()
    assert (tmp_path / "main" / "risk_coverage.pdf").read_bytes().startswith(b"%PDF")
    meta = json.loads((tmp_path / "main" / "main_table_meta.json").read_text())
    assert meta["counts"]["qwen"]["evaluated"] == 120
    assert meta["bootstrap"]["qwen"]["replicates"] == 100


def test_semantic_entropy_for_an_unknown_model_is_refused(tmp_path):
    frozen, test_dir = frozen_and_test(tmp_path)
    runs = {"qwen": (tmp_path / "frozen" / "frozen_config.yaml", test_dir)}
    with pytest.raises(ValueError, match="without a run"):
        write_main_table(runs, tmp_path / "main", {"smollm2": tmp_path / "missing.parquet"})


def test_main_table_command(tmp_path):
    frozen, test_dir = frozen_and_test(tmp_path)
    command = [sys.executable, "scripts/main_table.py", "--out-dir", str(tmp_path / "main"), "--replicates", "50",
               "--run", "qwen", str(tmp_path / "frozen" / "frozen_config.yaml"), str(test_dir)]
    environment = dict(os.environ, PYTHONPATH=str(ROOT))
    finished = subprocess.run(command, cwd=ROOT, env=environment, check=True, capture_output=True, text=True)
    assert "selected" in finished.stdout
    saved = pd.read_csv(tmp_path / "main" / "main_table.csv")
    assert set(saved["model"]) == {"qwen"}
