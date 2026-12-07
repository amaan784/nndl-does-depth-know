"""select and freeze from saved feature directories, on synthetic records"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

from ddk.feature_run import FEATURE_SCHEMA_VERSION
from ddk.features import VARIANTS
from ddk.scorer import load_frozen, score_records
from ddk.selection import feature_spec, load_features, select_and_freeze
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


def test_freeze_writes_spec_results_and_config(tmp_path):
    fit_dir = write_features(tmp_path / "fit", "fit", seed=1)
    val_dir = write_features(tmp_path / "val", "val", seed=2)
    frozen = select_and_freeze(fit_dir, val_dir, tmp_path / "out", seed=11)
    results = pd.read_csv(tmp_path / "out" / "validation_results.csv")
    # eleven named sets per variant plus scalars added to that variant's best readout
    assert len(results) == 3 * 12
    spec = yaml.safe_load((tmp_path / "out" / "feature_spec.yaml").read_text())
    assert spec["positive_class"] == "wrong answer"
    assert spec["feature_sets"]["d"] == ["d"]
    loaded = load_frozen(tmp_path / "out" / "frozen_config.yaml")
    assert (loaded.variant, loaded.feature_set) == (frozen.variant, frozen.feature_set)
    assert loaded.seed == 11 and loaded.lens == "tuned"


def test_prespecified_detectors_are_the_selected_variants(tmp_path):
    fit_dir = write_features(tmp_path / "fit", "fit", seed=1)
    val_dir = write_features(tmp_path / "val", "val", seed=2)
    select_and_freeze(fit_dir, val_dir, tmp_path / "out", seed=0)
    loaded = load_frozen(tmp_path / "out" / "frozen_config.yaml")
    results = pd.read_csv(tmp_path / "out" / "validation_results.csv")
    expected = results.loc[results["variant"] == loaded.variant, "feature_set"].tolist()
    assert list(loaded.prespecified) == expected
    assert loaded.prespecified[loaded.feature_set].weights == loaded.detector.weights


def test_frozen_file_scores_the_same_after_reloading(tmp_path):
    fit_dir = write_features(tmp_path / "fit", "fit", seed=1)
    val_dir = write_features(tmp_path / "val", "val", seed=2)
    frozen = select_and_freeze(fit_dir, val_dir, tmp_path / "out", seed=0)
    table, meta = load_features(val_dir)
    loaded = load_frozen(tmp_path / "out" / "frozen_config.yaml")
    before = score_records(frozen, table, meta)["risk"].to_numpy()
    after = score_records(loaded, table, meta)["risk"].to_numpy()
    assert (before == after).all()


def test_test_records_cannot_be_used_for_selection(tmp_path):
    fit_dir = write_features(tmp_path / "fit", "fit", seed=1)
    test_dir = write_features(tmp_path / "test", "test", seed=2)
    with pytest.raises(ValueError, match="'val'"):
        select_and_freeze(fit_dir, test_dir, tmp_path / "out", seed=0)


def test_fit_and_val_from_different_lenses_are_refused(tmp_path):
    fit_dir = write_features(tmp_path / "fit", "fit", seed=1)
    val_dir = write_features(tmp_path / "val", "val", seed=2, lens="logit")
    with pytest.raises(ValueError, match="differ in lens"):
        select_and_freeze(fit_dir, val_dir, tmp_path / "out", seed=0)


def test_other_feature_schema_is_refused(tmp_path):
    folder = write_features(tmp_path / "fit", "fit", seed=1)
    meta = json.loads((folder / "features_meta.json").read_text())
    meta["feature_schema_version"] = 7
    (folder / "features_meta.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="feature schema 7"):
        load_features(folder)


def test_spec_names_every_choice_before_validation():
    spec = feature_spec(3, "correct_strict", 1.0)
    for field in ("variants", "feature_sets", "label", "positive_class", "l2", "selection_rule", "metrics"):
        assert field in spec
    assert spec["metrics"]["reference"] == "confidence"


def test_select_command(tmp_path):
    fit_dir = write_features(tmp_path / "fit", "fit", seed=1)
    val_dir = write_features(tmp_path / "val", "val", seed=2)
    command = [sys.executable, "scripts/select_detector.py", "--fit-dir", str(fit_dir), "--val-dir", str(val_dir),
               "--out-dir", str(tmp_path / "out"), "--seed", "3"]
    environment = dict(os.environ, PYTHONPATH=str(ROOT))
    finished = subprocess.run(command, cwd=ROOT, env=environment, check=True, capture_output=True, text=True)
    printed = json.loads(finished.stdout)
    assert printed["lens"] == "tuned"
    assert load_frozen(tmp_path / "out" / "frozen_config.yaml").seed == 3
