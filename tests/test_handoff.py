"""Handoff checks on real runner output from tiny models, and on deliberately damaged copies."""

import json
import shutil

import numpy as np
import pandas as pd
import pytest
import torch

from ddk.config import DataConfig, DecodingConfig, ModelConfig, RunConfig
from ddk.handoff import check_pair, check_run, trajectory
from ddk.lens import LogitLens
from ddk.runner import run
from ddk.tuned_lens import TunedLens

# Questions whose tiny-model outputs give a mix of answers. One alias is a word the byte-level
# model can produce, so some rows are graded correct.
RECORDS = [{"question_id": f"q{i:02d}", "question": f"Name thing {i}?", "aliases": ["Paris", "a"]} for i in range(10)]


def _cfg(tmp_path, run_id):
    return RunConfig(run_id=run_id, model=ModelConfig(name="tiny"), data=DataConfig(split="pilot"),
                     decoding=DecodingConfig(max_new_tokens=6), output_dir=str(tmp_path), batch_size=4,
                     checkpoint_every=4)


def _tuned(lm):
    torch.manual_seed(0)
    lens = TunedLens(lm.model, lm.num_layers, lm.model.config.hidden_size)
    with torch.no_grad():
        for t in lens.translators:
            t.weight.normal_(0, 0.05)
            t.bias.normal_(0, 0.05)
    return lens


@pytest.fixture
def runs(tmp_path, tiny_lm):
    run(_cfg(tmp_path, "r"), tiny_lm, RECORDS, lens=LogitLens(tiny_lm.model), log=lambda s: None)
    run(_cfg(tmp_path, "r_tuned"), tiny_lm, RECORDS, lens=_tuned(tiny_lm), log=lambda s: None)
    return tmp_path / "r", tmp_path / "r_tuned"


def _copy(src, tmp_path, name="bad"):
    dst = tmp_path / name
    shutil.copytree(src, dst)
    return dst


def _failed(report):
    return {c["check"] for c in report["checks"] if not c["passed"]}


def test_clean_runs_pass_every_check(runs, tiny_lm):
    for d in runs:
        report = check_run(d, tiny_lm.tokenizer)
        assert report["passed"], report
        assert {c["check"] for c in report["checks"]} == {
            "schema", "manifest", "regrade", "layers", "trace", "tokens", "first", "spans"}
        assert report["answers"] == len(RECORDS) and report["token_layers"] > 0


def test_tuned_and_logit_runs_pair(runs):
    logit, tuned = runs
    assert check_pair(logit, tuned)["passed"]
    a = pd.read_parquet(logit / "token_layers.parquet")
    b = pd.read_parquet(tuned / "token_layers.parquet")
    assert not np.allclose(a.sort_values(["question_id", "answer_token_index", "layer"]).entropy_resid,
                           b.sort_values(["question_id", "answer_token_index", "layer"]).entropy_resid)


def test_trajectory_from_shuffled_rows(runs):
    layers = pd.read_parquet(runs[0] / "token_layers.parquet")
    q, s, j = layers.iloc[0][["question_id", "sample_idx", "answer_token_index"]]
    a = trajectory(layers, q, s, j)
    b = trajectory(layers.sample(frac=1.0, random_state=1), q, s, j)
    pd.testing.assert_frame_equal(a, b)
    assert a["layer"].tolist() == list(range(1, a["layer"].max() + 1))


@pytest.mark.parametrize("damage, check", [
    (lambda df: df.assign(correct_strict=1 - df.correct_strict), "regrade"),
    (lambda df: df.assign(matched_alias="Lyon"), "regrade"),
    (lambda df: df.assign(first_content_token_idx=(df.answer_token_end).astype("Int64")), "first"),
    (lambda df: df.assign(answer_token_end=df.answer_token_end + 1), "layers"),
    (lambda df: df.drop(columns="trace_status"), "schema"),
])
def test_damaged_answers_fail(runs, tmp_path, tiny_lm, damage, check):
    d = _copy(runs[0], tmp_path)
    p = d / "answers.parquet"
    damage(pd.read_parquet(p)).to_parquet(p, index=False)
    assert check in _failed(check_run(d, tiny_lm.tokenizer))


@pytest.mark.parametrize("damage, check", [
    (lambda df: df[df.layer != 2], "layers"),
    (lambda df: pd.concat([df, df.iloc[:1]]), "schema"),
    (lambda df: df.assign(gen_token_id=df.gen_token_id + 1), "tokens"),
    (lambda df: df.assign(top_token_id=np.where(df.layer == df.layer.max(), df.top_token_id + 1, df.top_token_id)), "tokens"),
])
def test_damaged_layers_fail(runs, tmp_path, tiny_lm, damage, check):
    d = _copy(runs[0], tmp_path)
    p = d / "token_layers.parquet"
    damage(pd.read_parquet(p)).to_parquet(p, index=False)
    assert check in _failed(check_run(d, tiny_lm.tokenizer))


@pytest.mark.parametrize("change", [{"grader_version": "v0"}, {"lens": "tuned"}, {"seed": None}])
def test_manifest_problems_fail(runs, tmp_path, change):
    d = _copy(runs[0], tmp_path)
    man = json.loads((d / "manifest.json").read_text())
    man.update(change)
    if change == {"seed": None}:
        del man["seed"]
    (d / "manifest.json").write_text(json.dumps(man))
    assert "manifest" in _failed(check_run(d))


def test_pair_detects_different_answers(runs, tmp_path):
    d = _copy(runs[1], tmp_path)
    p = d / "answers.parquet"
    df = pd.read_parquet(p)
    df.loc[0, "raw_output"] = df.loc[0, "raw_output"] + "x"
    df.to_parquet(p, index=False)
    assert not check_pair(runs[0], d)["passed"]


def test_checks_without_tokenizer_skip_spans(runs):
    report = check_run(runs[0])
    assert report["passed"] and not report["tokenizer_checks"]
    assert "spans" not in {c["check"] for c in report["checks"]}


def test_script_checks_a_root_and_writes_reports(runs, tmp_path, monkeypatch):
    import importlib.util
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("check_handoff", root / "scripts" / "check_handoff.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(sys, "argv", ["check_handoff.py", "--root", str(tmp_path), "--no-tokenizer"])
    with pytest.raises(SystemExit) as e:
        mod.main()
    assert e.value.code == 0
    tuned = json.loads((runs[1] / "handoff_check.json").read_text())
    assert tuned["passed"] and "pair" in {c["check"] for c in tuned["checks"]}

    p = runs[0] / "answers.parquet"
    df = pd.read_parquet(p)
    df.assign(correct_lenient=1 - df.correct_lenient).to_parquet(p, index=False)
    with pytest.raises(SystemExit) as e:
        mod.main()
    assert e.value.code == 1
