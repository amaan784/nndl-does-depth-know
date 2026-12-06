"""fixture cache to frozen held-out scores, the path the pilot and main runs will take"""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ddk.baselines import baseline_risk, candidate_feature_sets
from ddk.bootstrap import paired_bootstrap
from ddk.config import CACHE_SCHEMA_VERSION
from ddk.detector import compare_on_validation, select_best
from ddk.feature_run import write_run_features
from ddk.metrics import auroc
from ddk.scorer import freeze, save_frozen
from trace_fixtures import answer_row, layer_rows

ROOT = Path(__file__).resolve().parents[1]
NUM_LAYERS = 4
VARIANTS = ["first_content", "last_token", "aggregate"]


def write_cached_run(run_dir, split, count, seed):
    """a synthetic cached run where wrong answers tend to settle in later layers"""
    rng = np.random.default_rng(seed)
    run_id = f"{split}-run"
    answers = []
    layers = []
    for index in range(count):
        question_id = f"{split}{index:03d}"
        correct = int(rng.integers(0, 2))
        settles_late = rng.random() < (0.2 if correct else 0.8)
        top_tokens = [1, 2, 3, 3] if settles_late else [3, 3, 3, 3]
        final = float(np.clip(0.55 + 0.1 * correct + rng.normal(0.0, 0.15), 0.05, 0.99))
        p_final = [final * 0.25, final * 0.5, final * 0.75, final]
        layers.append(layer_rows(question_id, 0, top_tokens, p_final, run_id=run_id))
        row = answer_row(question_id, 0, 1, 0, correct=correct, split=split, run_id=run_id,
                         mean_logprob=float(np.log(final)))
        row["token_logprobs"] = [float(np.log(final))]
        answers.append(row)

    run_dir.mkdir()
    answer_table = pd.DataFrame(answers)
    answer_table["first_content_token_idx"] = answer_table["first_content_token_idx"].astype("Int64")
    answer_table.to_parquet(run_dir / "answers.parquet", index=False)
    pd.concat(layers, ignore_index=True).to_parquet(run_dir / "token_layers.parquet", index=False)
    manifest = {"run_id": run_id, "model_name": "tiny", "model_revision": "0" * 40, "precision": "fp16",
                "split": split, "seed": seed, "lens": "logit", "cache_schema_version": CACHE_SCHEMA_VERSION,
                "num_layers": NUM_LAYERS}
    (run_dir / "manifest.json").write_text(json.dumps(manifest))


def test_fixture_cache_to_frozen_held_out_scores(tmp_path):
    tables = {}
    metas = {}
    for split, seed in (("fit", 1), ("val", 2), ("test", 3)):
        write_cached_run(tmp_path / split, split, 150, seed)
        metas[split] = write_run_features(tmp_path / split)
        tables[split] = pd.read_parquet(tmp_path / split / "features.parquet")

    # selection sees only fit and val, then the choice is frozen to a file
    sets = candidate_feature_sets(NUM_LAYERS)
    comparison, detectors = compare_on_validation(tables["fit"], tables["val"], sets, VARIANTS)
    selected = select_best(comparison)
    detector = detectors[(selected["variant"], selected["feature_set"])]
    frozen = freeze(detector, selected, comparison, metas["fit"], metas["val"], "correct_strict", seed=0)
    frozen_path = tmp_path / "frozen_config.yaml"
    save_frozen(frozen, frozen_path)

    # held-out scoring runs as the one documented command, from the saved file
    scores_path = tmp_path / "heldout_scores.parquet"
    environment = dict(os.environ, PYTHONPATH=str(ROOT))
    command = [sys.executable, "scripts/score.py", "--frozen", str(frozen_path),
               "--features-dir", str(tmp_path / "test"), "--out", str(scores_path)]
    subprocess.run(command, cwd=ROOT, env=environment, check=True, capture_output=True)
    scores = pd.read_parquet(scores_path)
    assert len(scores) == 150
    assert (scores["status"] == "ok").all()

    test_rows = tables["test"][tables["test"]["variant"] == frozen.variant].reset_index(drop=True)
    assert scores["question_id"].tolist() == test_rows["question_id"].tolist()
    risks = {"confidence": baseline_risk(test_rows, "confidence").to_numpy(), "selected": scores["risk"].to_numpy()}
    selected_auroc = auroc(risks["selected"], scores["correct_strict"])
    # the fixture puts the signal in convergence depth, so the frozen detector must find some
    assert selected_auroc > 0.6

    result = paired_bootstrap(scores["question_id"], scores["correct_strict"], risks, "confidence",
                              seed=0, replicates=200)
    assert result.used + result.skipped_single_class == 200
    point = result.estimates.set_index("method").loc["selected", "point"]
    assert point == selected_auroc
