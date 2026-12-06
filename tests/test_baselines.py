"""cheap baselines, named feature sets and the run-directory feature build"""

import json
import math

import pandas as pd
import pytest

from ddk.baselines import (
    add_logprob_feature,
    baseline_risk,
    candidate_feature_sets,
    mean_answer_logprob,
    scalars_plus_readout,
)
from ddk.feature_run import write_run_features
from ddk.features import build_feature_table
from trace_fixtures import answer_row, small_cache


def test_two_token_answer_by_hand():
    # the first two tokens are the answer, the trailing newline is not
    assert mean_answer_logprob([-0.2, -0.6, -1.5], 0, 2) == pytest.approx(-0.4)


def test_leading_token_outside_the_span_is_excluded():
    assert mean_answer_logprob([-3.0, -0.2, -0.6, -1.5], 1, 3) == pytest.approx(-0.4)


@pytest.mark.parametrize("start,end", [(0, 0), (2, 1), (0, 4), (-1, 2)])
def test_empty_or_out_of_range_span_is_rejected(start, end):
    with pytest.raises(ValueError, match="answer span"):
        mean_answer_logprob([-0.1, -0.2, -0.3], start, end)


def test_non_finite_log_prob_is_rejected():
    with pytest.raises(ValueError, match="finite"):
        mean_answer_logprob([-0.1, -math.inf], 0, 2)


def cache_with_logprobs():
    answers, token_layers = small_cache()
    answers["token_logprobs"] = [[-0.5], [-0.4, -0.5, -0.6]]
    return answers, token_layers


def test_logprob_feature_is_attached_to_every_variant():
    answers, token_layers = cache_with_logprobs()
    table = add_logprob_feature(build_feature_table(answers, token_layers), answers)
    assert table["mean_logprob"].tolist() == pytest.approx([-0.5] * 6)


def test_cached_logprob_that_disagrees_with_the_span_is_rejected():
    answers, token_layers = cache_with_logprobs()
    answers.loc[1, "mean_answer_logprob"] = -0.9
    table = build_feature_table(answers, token_layers)
    with pytest.raises(ValueError, match="cached mean_answer_logprob"):
        add_logprob_feature(table, answers)


def test_empty_answer_has_no_logprob():
    answers = pd.DataFrame([answer_row("ex05", 0, 0, None, trace_status="empty_answer")])
    answers["token_logprobs"] = [[-0.1]]
    _, token_layers = small_cache()
    table = add_logprob_feature(build_feature_table(answers, token_layers, num_layers=3), answers)
    assert table["mean_logprob"].isna().all()


def test_baseline_risk_ranks_low_confidence_as_riskier():
    table = pd.DataFrame({"final_conf": [0.9, 0.2], "mean_logprob": [-0.1, -2.0]})
    assert baseline_risk(table, "confidence").tolist() == pytest.approx([0.1, 0.8])
    assert baseline_risk(table, "logprob").tolist() == pytest.approx([0.1, 2.0])
    with pytest.raises(ValueError, match="unknown baseline"):
        baseline_risk(table, "semantic_entropy")


def test_candidate_sets_are_named_and_separate():
    sets = candidate_feature_sets(2)
    assert sets["confidence"] == ["final_conf"]
    assert sets["scalars"] == ["d", "f", "r"]
    assert sets["trilens"] == ["ent_resid_01", "ent_resid_02", "ent_attn_01", "ent_attn_02",
                               "ent_mlp_01", "ent_mlp_02"]
    name, columns = scalars_plus_readout("entropy_mlp", 2)
    assert name == "scalars+entropy_mlp"
    assert columns == ["d", "f", "r", "ent_mlp_01", "ent_mlp_02"]
    with pytest.raises(ValueError, match="published readout"):
        scalars_plus_readout("trajectory", 2)


def make_run_dir(path, **manifest_changes):
    answers, token_layers = cache_with_logprobs()
    answers.to_parquet(path / "answers.parquet", index=False)
    token_layers.to_parquet(path / "token_layers.parquet", index=False)
    manifest = {"run_id": "run0", "model_name": "tiny", "model_revision": "0" * 40, "precision": "fp16",
                "split": "fit", "seed": 7, "lens": "logit", "cache_schema_version": 1, "num_layers": 3}
    manifest.update(manifest_changes)
    (path / "manifest.json").write_text(json.dumps(manifest))


def test_run_features_are_written_with_their_source(tmp_path):
    make_run_dir(tmp_path)
    meta = write_run_features(tmp_path, tmp_path / "features")
    table = pd.read_parquet(tmp_path / "features" / "features.parquet")
    assert len(table) == meta["records"] == 6
    # a key type lost in the parquet round trip would turn every record into missing rows
    assert set(table["status"]) == {"ok"}
    assert meta["source"]["model_revision"] == "0" * 40
    assert meta["source"]["lens"] == "logit"
    assert meta["source"]["lens_sha256"] is None
    assert "dataset_revision" in meta["missing_source_fields"]
    saved = json.loads((tmp_path / "features" / "features_meta.json").read_text())
    assert saved["status_counts"] == meta["status_counts"]


def test_dataset_revision_and_lens_checkpoint_are_recorded(tmp_path):
    lens_meta = {"translators_sha256": "ab" * 32, "path": "lens/qwen"}
    make_run_dir(tmp_path, lens="tuned", dataset_revision="rev1", tokenizer_revision="0" * 40,
                 splits_file_sha256="cd" * 32, lens_meta=lens_meta)
    token_layers = pd.read_parquet(tmp_path / "token_layers.parquet")
    token_layers["lens"] = "tuned"
    token_layers.to_parquet(tmp_path / "token_layers.parquet", index=False)
    meta = write_run_features(tmp_path, tmp_path / "features")
    assert meta["source"]["dataset_revision"] == "rev1"
    assert meta["source"]["lens_sha256"] == "ab" * 32
    assert meta["missing_source_fields"] == []


@pytest.mark.parametrize("frame,column", [("token_layers", "lens"), ("answers", "run_id")])
def test_rows_that_disagree_with_the_manifest_are_refused(tmp_path, frame, column):
    make_run_dir(tmp_path)
    rows = pd.read_parquet(tmp_path / f"{frame}.parquet")
    rows[column] = "other"
    rows.to_parquet(tmp_path / f"{frame}.parquet", index=False)
    with pytest.raises(ValueError, match="the manifest says"):
        write_run_features(tmp_path)


def test_run_without_a_cache_is_refused(tmp_path):
    make_run_dir(tmp_path)
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    del manifest["lens"]
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="no cache"):
        write_run_features(tmp_path)


def write_splits(path, rows):
    splits = pd.DataFrame(rows, columns=["question_id", "split", "source_split", "pilot"])
    splits.to_csv(path, index=False)
    return path


def test_pilot_rows_get_their_fit_or_val_split(tmp_path):
    make_run_dir(tmp_path, split="pilot")
    splits_csv = write_splits(tmp_path / "splits.csv", [("ex01", "fit", "validation", 1),
                                                         ("ex03", "val", "validation", 1),
                                                         ("other", "test", "validation", 0)])
    meta = write_run_features(tmp_path, splits_csv=splits_csv)
    table = pd.read_parquet(tmp_path / "features.parquet")
    resolved = table.groupby("question_id")["split"].unique()
    assert resolved["ex01"].tolist() == ["fit"]
    assert resolved["ex03"].tolist() == ["val"]
    assert meta["split_source"] == "pilot flags in splits.csv"


def test_pilot_question_missing_from_the_pilot_list_is_refused(tmp_path):
    make_run_dir(tmp_path, split="pilot")
    splits_csv = write_splits(tmp_path / "splits.csv", [("ex01", "fit", "validation", 1),
                                                         ("ex03", "test", "validation", 0)])
    with pytest.raises(ValueError, match="not flagged as pilot"):
        write_run_features(tmp_path, splits_csv=splits_csv)


def test_pilot_splits_from_another_split_file_are_refused(tmp_path):
    make_run_dir(tmp_path, split="pilot", splits_file_sha256="0" * 64)
    splits_csv = write_splits(tmp_path / "splits.csv", [("ex01", "fit", "validation", 1),
                                                         ("ex03", "val", "validation", 1)])
    with pytest.raises(ValueError, match="differs from the splits file"):
        write_run_features(tmp_path, splits_csv=splits_csv)


def test_real_split_file_flags_pilot_only_inside_fit_and_val():
    from ddk.feature_run import SPLITS_CSV

    splits = pd.read_csv(SPLITS_CSV)
    assert set(splits[splits["pilot"] == 1]["split"]) == {"fit", "val"}


def test_other_cache_schema_is_refused(tmp_path):
    make_run_dir(tmp_path, cache_schema_version=2)
    with pytest.raises(ValueError, match="cache schema 2"):
        write_run_features(tmp_path)
