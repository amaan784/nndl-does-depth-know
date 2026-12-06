"""a tuned-lens run read together with its logit-lens run, as plan item 6 asks"""

import json

import pandas as pd
import pytest

from ddk.feature_run import build_run_features, write_run_features
from trace_fixtures import small_cache


def write_run(path, lens, run_id, entropy_scale=1.0, p_shift=0.0, **manifest_changes):
    """the small cache as one run directory, with lens-specific values to tell them apart"""
    answers, token_layers = small_cache()
    answers["run_id"] = run_id
    answers["token_logprobs"] = [[-0.5], [-0.4, -0.5, -0.6]]
    answers["gen_token_ids"] = [[102], [7, 6, 4]]
    token_layers["run_id"] = run_id
    token_layers["lens"] = lens
    token_layers["entropy_resid"] = token_layers["entropy_resid"] * entropy_scale
    token_layers["p_final_token"] = token_layers["p_final_token"] + p_shift
    path.mkdir()
    answers.to_parquet(path / "answers.parquet", index=False)
    token_layers.to_parquet(path / "token_layers.parquet", index=False)
    manifest = {"run_id": run_id, "model_name": "tiny", "model_revision": "0" * 40, "precision": "fp16",
                "split": "fit", "seed": 0, "lens": lens, "cache_schema_version": 1, "num_layers": 3}
    manifest.update(manifest_changes)
    (path / "manifest.json").write_text(json.dumps(manifest))
    return path


def paired_runs(tmp_path, **logit_changes):
    # the tuned run gets residual entropies ten times the logit ones and shifted probabilities
    tuned = write_run(tmp_path / "run_tuned", "tuned", "run_tuned", entropy_scale=10.0, p_shift=0.05)
    logit = write_run(tmp_path / "run", "logit", "run", **logit_changes)
    return tuned, logit


def test_trajectory_from_tuned_run_and_entropy_from_logit_run(tmp_path):
    tuned, logit = paired_runs(tmp_path)
    table, meta = build_run_features(tuned, entropy_run_dir=logit)
    ex01 = table[(table["question_id"] == "ex01") & (table["variant"] == "first_content")].iloc[0]
    # ex01 trajectory 0.20, 0.55, 0.80 shifted by the tuned run's 0.05
    assert [ex01["traj_01"], ex01["traj_02"], ex01["traj_03"]] == pytest.approx([0.25, 0.60, 0.85])
    # residual entropy is 1 times the layer in the logit run, 10 times in the tuned run
    assert [ex01["ent_resid_01"], ex01["ent_resid_02"], ex01["ent_resid_03"]] == pytest.approx([1.0, 2.0, 3.0])
    assert ex01["ent_attn_02"] == pytest.approx(4.0)
    assert meta["source"]["lens"] == "tuned"
    assert meta["entropy_lens"] == "logit"
    assert meta["entropy_source"] == {"run_id": "run", "lens": "logit"}


def test_depth_and_flips_come_from_the_tuned_run(tmp_path):
    tuned, logit = paired_runs(tmp_path)
    layers = pd.read_parquet(tuned / "token_layers.parquet")
    ex01 = layers["question_id"] == "ex01"
    # in the tuned run ex01 already agrees with the final token at layer 1
    layers.loc[ex01, "top_token_id"] = layers.loc[ex01, "final_top_token_id"]
    layers.to_parquet(tuned / "token_layers.parquet", index=False)
    tuned_table, _ = build_run_features(tuned, entropy_run_dir=logit)
    logit_table, _ = build_run_features(logit)
    tuned_ex01 = tuned_table[(tuned_table["question_id"] == "ex01") & (tuned_table["variant"] == "first_content")]
    logit_ex01 = logit_table[(logit_table["question_id"] == "ex01") & (logit_table["variant"] == "first_content")]
    assert tuned_ex01["d"].iloc[0] == pytest.approx(1 / 3)
    assert tuned_ex01["f"].iloc[0] == 0
    assert logit_ex01["f"].iloc[0] == 1


def test_logit_run_alone_needs_no_entropy_run(tmp_path):
    logit = write_run(tmp_path / "run", "logit", "run")
    table, meta = build_run_features(logit)
    assert (table["status"] == "ok").all()
    assert meta["entropy_source"] is None


def test_tuned_run_alone_is_refused(tmp_path):
    tuned, _ = paired_runs(tmp_path)
    with pytest.raises(ValueError, match="all three entropies come from the logit lens"):
        build_run_features(tuned)


def test_entropy_run_must_use_the_logit_lens(tmp_path):
    tuned = write_run(tmp_path / "run_tuned", "tuned", "run_tuned")
    other = write_run(tmp_path / "other_tuned", "tuned", "other_tuned")
    with pytest.raises(ValueError, match="entropy run uses the tuned lens"):
        build_run_features(tuned, entropy_run_dir=other)


def test_logit_run_with_an_entropy_run_is_refused(tmp_path):
    first = write_run(tmp_path / "a", "logit", "a")
    second = write_run(tmp_path / "b", "logit", "b")
    with pytest.raises(ValueError, match="needs no separate entropy run"):
        build_run_features(first, entropy_run_dir=second)


@pytest.mark.parametrize("field,value", [("model_revision", "1" * 40), ("num_layers", 4), ("split", "val")])
def test_runs_from_different_settings_are_refused(tmp_path, field, value):
    tuned, logit = paired_runs(tmp_path, **{field: value})
    with pytest.raises(ValueError, match=f"differ in {field}"):
        build_run_features(tuned, entropy_run_dir=logit)


def test_different_generated_answers_are_refused(tmp_path):
    tuned, logit = paired_runs(tmp_path)
    answers = pd.read_parquet(logit / "answers.parquet")
    answers.at[1, "gen_token_ids"] = [7, 6, 5]
    answers.to_parquet(logit / "answers.parquet", index=False)
    with pytest.raises(ValueError, match="answers differ between the two runs for 1 pairs"):
        build_run_features(tuned, entropy_run_dir=logit)


def test_missing_question_in_logit_run_is_refused(tmp_path):
    tuned, logit = paired_runs(tmp_path)
    answers = pd.read_parquet(logit / "answers.parquet")
    answers.iloc[:1].to_parquet(logit / "answers.parquet", index=False)
    with pytest.raises(ValueError, match=r"different \(question, sample\) pairs"):
        build_run_features(tuned, entropy_run_dir=logit)


def test_logit_run_missing_token_layers_is_refused(tmp_path):
    tuned, logit = paired_runs(tmp_path)
    layers = pd.read_parquet(logit / "token_layers.parquet")
    layers[layers["layer"] != 2].to_parquet(logit / "token_layers.parquet", index=False)
    with pytest.raises(ValueError, match="lacks 4 token layers"):
        build_run_features(tuned, entropy_run_dir=logit)


def test_build_command_passes_the_entropy_run(tmp_path):
    tuned, logit = paired_runs(tmp_path)
    meta = write_run_features(tuned, tmp_path / "features", entropy_run_dir=logit)
    saved = json.loads((tmp_path / "features" / "features_meta.json").read_text())
    assert saved["entropy_source"] == meta["entropy_source"] == {"run_id": "run", "lens": "logit"}
