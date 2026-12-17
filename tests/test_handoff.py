"""Handoff checks on real runner output from tiny models, and on deliberately damaged copies.

Two kinds of run:
  tiny      real generation by the tiny models (outputs are ungraded noise)
  scripted  the runner with a generate_fn that returns chosen answers, so strict and lenient
            matches, empty answers, article-only answers, a leading emoji, accented text and
            two samples per question all go through the real grader and cache
Question IDs are real pilot IDs in split order, so the coverage check runs against data/splits.csv.
"""

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from ddk.config import DataConfig, DecodingConfig, ModelConfig, RunConfig
from ddk.data.splits import ids_for, load_split_file
from ddk.handoff import check_pair, check_recompute, check_run, trajectory
from ddk.lens import LogitLens
from ddk.runner import run
from ddk.tuned_lens import TunedLens
from runner_fixtures import scripted_generate

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT / "data" / "splits.csv"
PILOT = ids_for(load_split_file(str(SPLITS)), "pilot")
RECORDS = [{"question_id": q, "question": f"Name thing {i}?", "aliases": ["Paris"]} for i, q in enumerate(PILOT[:10])]

# Scripted outputs: sample 0 is the text, sample 1 appends " Lyon" (empty stays empty)
SCRIPT = [
    ("Paris", "strict"),
    ("I think it is Paris", "lenient"),
    ("", "empty_answer"),
    ("The", "no_content_token"),
    ("🎉 Paris", "emoji first word"),
    ("Côte d'Azur", "accented, wrong"),
]


def _cfg(tmp_path, run_id, n_samples=1, sample=False):
    return RunConfig(run_id=run_id, model=ModelConfig(name="tiny"), data=DataConfig(split="pilot"),
                     decoding=DecodingConfig(max_new_tokens=6, do_sample=sample, num_samples=n_samples),
                     output_dir=str(tmp_path), batch_size=4, checkpoint_every=4)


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


@pytest.fixture
def scripted(tmp_path, tiny_lm):
    recs = [{"question_id": q, "question": f"Scripted {i}?", "aliases": ["Paris", "Lyon"]}
            for i, q in enumerate(PILOT[: len(SCRIPT)])]
    texts = {r["question"]: [text, text + " Lyon" if text else ""] for r, (text, _) in zip(recs, SCRIPT)}
    cfg = _cfg(tmp_path, "s", n_samples=2, sample=True)
    run(cfg, tiny_lm, recs, lens=LogitLens(tiny_lm.model), generate_fn=scripted_generate(texts), log=lambda s: None)
    return tmp_path / "s"


def _copy(src, tmp_path, name="bad"):
    dst = tmp_path / name
    shutil.copytree(src, dst)
    return dst


def _failed(report):
    return {c["check"] for c in report["checks"] if not c["passed"]}


def _damage(d, table, fn):
    p = d / f"{table}.parquet"
    fn(pd.read_parquet(p)).to_parquet(p, index=False)


def _manifest(d, fn):
    p = d / "manifest.json"
    man = json.loads(p.read_text())
    fn(man)
    p.write_text(json.dumps(man))


# --- clean runs pass ------------------------------------------------------------------

def test_clean_runs_pass_every_check(runs, tiny_lm):
    for d in runs:
        report = check_run(d, tiny_lm.tokenizer, splits_file=SPLITS)
        assert report["passed"], [c for c in report["checks"] if not c["passed"]]
        assert {c["check"] for c in report["checks"]} == {
            "schema", "manifest", "coverage", "regrade", "layers", "values", "trace", "tokens", "first", "spans"}


def test_scripted_run_covers_every_answer_kind_and_passes(scripted, tiny_lm):
    a = pd.read_parquet(scripted / "answers.parquet")
    assert set(a.match_type.dropna()) == {"strict", "lenient"}
    assert set(a.trace_status) == {"ok", "empty_answer", "no_content_token"}
    assert all(sorted(g) == [0, 1] for _, g in a.groupby("question_id").sample_idx)
    report = check_run(scripted, tiny_lm.tokenizer, splits_file=SPLITS)
    assert report["passed"], [c for c in report["checks"] if not c["passed"]]


def test_tuned_and_logit_runs_pair(runs):
    logit, tuned = runs
    assert check_pair(logit, tuned)["passed"]
    key = ["question_id", "answer_token_index", "layer"]
    a = pd.read_parquet(logit / "token_layers.parquet").sort_values(key)
    b = pd.read_parquet(tuned / "token_layers.parquet").sort_values(key)
    assert not np.allclose(a.entropy_resid, b.entropy_resid)


def test_trajectory_from_shuffled_rows(runs):
    layers = pd.read_parquet(runs[0] / "token_layers.parquet")
    q, s, j = layers.iloc[0][["question_id", "sample_idx", "answer_token_index"]]
    a = trajectory(layers, q, s, j)
    pd.testing.assert_frame_equal(a, trajectory(layers.sample(frac=1.0, random_state=1), q, s, j))
    assert a["layer"].tolist() == list(range(1, a["layer"].max() + 1))


# --- damaged runs fail the right check ------------------------------------------------------

@pytest.mark.parametrize("damage, check", [
    (lambda df: df.assign(correct_strict=1 - df.correct_strict), "regrade"),
    (lambda df: df.assign(matched_alias="Lyon"), "regrade"),
    (lambda df: df.assign(answer_char_start=df.answer_char_start + 1), "regrade"),
    (lambda df: df.assign(first_content_token_idx=df.answer_token_end.astype("Int64")), "first"),
    (lambda df: df.assign(answer_token_end=df.answer_token_end + 1), "layers"),
    (lambda df: df.drop(columns="trace_status"), "schema"),
    (lambda df: df.iloc[:0], "schema"),
    (lambda df: df.assign(split="test"), "manifest"),
    (lambda df: df.assign(model_revision=None), "manifest"),
    (lambda df: df.iloc[::-1], "coverage"),
])
def test_damaged_answers_fail(runs, tmp_path, tiny_lm, damage, check):
    d = _copy(runs[0], tmp_path)
    _damage(d, "answers", damage)
    assert check in _failed(check_run(d, tiny_lm.tokenizer, splits_file=SPLITS))


@pytest.mark.parametrize("damage, check", [
    (lambda df: df[df.layer != 2], "layers"),
    (lambda df: pd.concat([df, df.iloc[:1]]), "schema"),
    (lambda df: df.assign(gen_token_id=df.gen_token_id + 1), "tokens"),
    (lambda df: df.assign(top_token_id=np.where(df.layer == df.layer.max(), df.top_token_id + 1, df.top_token_id)), "tokens"),
    (lambda df: df.assign(p_gen_token=np.where(df.layer == 2, 7.0, df.p_gen_token)), "values"),
    (lambda df: df.assign(entropy_resid=-1.0), "values"),
    (lambda df: df.assign(entropy_mlp=np.where(df.layer == 1, np.nan, df.entropy_mlp)), "values"),
    (lambda df: df.assign(entropy_attn=100.0), "values"),
])
def test_damaged_layers_fail(runs, tmp_path, tiny_lm, damage, check):
    d = _copy(runs[0], tmp_path)
    _damage(d, "token_layers", damage)
    assert check in _failed(check_run(d, tiny_lm.tokenizer, splits_file=SPLITS))


def test_dropping_questions_fails_coverage(runs, tmp_path):
    d = _copy(runs[0], tmp_path)
    keep = {r["question_id"] for r in RECORDS[:5]}
    _damage(d, "answers", lambda df: df[df.question_id.isin(keep)])
    _damage(d, "token_layers", lambda df: df[df.question_id.isin(keep)])
    assert _failed(check_run(d, splits_file=SPLITS)) == {"coverage"}


def test_missing_sample_fails_coverage(scripted, tmp_path):
    d = _copy(scripted, tmp_path)
    drop = lambda df: df[~((df.question_id == PILOT[0]) & (df.sample_idx == 1))]
    _damage(d, "answers", drop)
    _damage(d, "token_layers", drop)
    assert "coverage" in _failed(check_run(d, splits_file=SPLITS))


def test_relabelled_layers_pass_file_checks_but_fail_recompute(runs, tmp_path, tiny_lm):
    """The defect the file checks cannot see: values written under the wrong layer.

    Uses the tuned run, since a random tiny model's logit-lens layers look alike."""
    d = _copy(runs[1], tmp_path)
    L = tiny_lm.num_layers
    _damage(d, "token_layers", lambda df: df.assign(layer=np.where(df.layer < L, L - df.layer, df.layer)))
    assert check_run(d, tiny_lm.tokenizer, splits_file=SPLITS)["passed"]
    report = check_run(d, tiny_lm.tokenizer, splits_file=SPLITS, lm=tiny_lm, lens=_tuned(tiny_lm), recompute=5)
    assert _failed(report) == {"recompute"}


def test_recompute_passes_with_the_runs_lens_and_fails_with_another(runs, tiny_lm):
    for d, lens in zip(runs, (LogitLens(tiny_lm.model), _tuned(tiny_lm))):
        a, layers = pd.read_parquet(d / "answers.parquet"), pd.read_parquet(d / "token_layers.parquet")
        assert check_recompute(a, layers, tiny_lm, lens, n=5)["passed"]
    a, layers = pd.read_parquet(runs[1] / "answers.parquet"), pd.read_parquet(runs[1] / "token_layers.parquet")
    assert not check_recompute(a, layers, tiny_lm, LogitLens(tiny_lm.model), n=5)["passed"]


@pytest.mark.parametrize("change", [
    lambda m: m.update(grader_version="v0"),
    lambda m: m.update(lens="tuned"),
    lambda m: m.pop("seed"),
    lambda m: m.update(seed=None),
    lambda m: m.update(dataset_revision=None),
    lambda m: m.update(n_questions=11),
    lambda m: m.update(splits_file_sha256="0" * 64),
])
def test_manifest_problems_fail(runs, tmp_path, change):
    d = _copy(runs[0], tmp_path)
    _manifest(d, change)
    assert _failed(check_run(d, splits_file=SPLITS)) & {"manifest", "coverage"}


def test_pair_reports_why_answers_differ(runs, tmp_path):
    d = _copy(runs[1], tmp_path)
    _damage(d, "answers", lambda df: df.assign(raw_output=df.raw_output + "x"))
    r = check_pair(runs[0], d)
    assert not r["passed"] and "raw_output" in r["examples"][0]
    _manifest(d, lambda m: m.update(batch_size=1))
    assert any("batch_size differs" in e for e in check_pair(runs[0], d)["examples"])


def test_checks_without_tokenizer_skip_spans(runs):
    report = check_run(runs[0], splits_file=SPLITS)
    assert report["passed"] and not report["tokenizer_checks"]
    assert "spans" not in {c["check"] for c in report["checks"]}


# --- the script --------------------------------------------------------------------------

def _main(monkeypatch, *args):
    import importlib.util

    spec = importlib.util.spec_from_file_location("check_handoff", ROOT / "scripts" / "check_handoff.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(sys, "argv", ["check_handoff.py", *args, "--splits-file", str(SPLITS)])
    with pytest.raises(SystemExit) as e:
        mod.main()
    return e.value.code


def test_script_checks_a_root_and_writes_reports(runs, tmp_path, monkeypatch):
    assert _main(monkeypatch, "--root", str(tmp_path), "--no-tokenizer") == 0
    tuned = json.loads((runs[1] / "handoff_check.json").read_text())
    assert tuned["passed"] and "pair" in {c["check"] for c in tuned["checks"]}
    _damage(runs[0], "answers", lambda df: df.assign(correct_lenient=1 - df.correct_lenient))
    assert _main(monkeypatch, "--root", str(tmp_path), "--no-tokenizer") == 1


def test_script_keeps_going_past_an_unreadable_run(runs, tmp_path, monkeypatch, capsys):
    (runs[0] / "token_layers.parquet").write_bytes(b"PAR1 truncated")
    (runs[1] / "handoff_check.json").write_text('{"passed": true}')  # stale report
    assert _main(monkeypatch, "--root", str(tmp_path), "--no-tokenizer") == 1
    out = capsys.readouterr().out
    assert "FAIL r:" in out and "r_tuned" in out
    assert json.loads((runs[0] / "handoff_check.json").read_text())["error"]
    assert "checks" in json.loads((runs[1] / "handoff_check.json").read_text())  # rewritten


def test_script_fails_unfinished_and_skips_generation_only_runs(tmp_path, tiny_lm, monkeypatch, capsys):
    from ddk.generate import generate_batch

    calls = [0]

    def interrupt(lm, qs, dec):
        calls[0] += 1
        if calls[0] == 2:
            raise KeyboardInterrupt
        return generate_batch(lm, qs, dec)

    with pytest.raises(KeyboardInterrupt):
        run(_cfg(tmp_path, "half"), tiny_lm, RECORDS, lens=LogitLens(tiny_lm.model), generate_fn=interrupt, log=lambda s: None)
    run(_cfg(tmp_path, "gen"), tiny_lm, RECORDS, do_cache=False, log=lambda s: None)
    assert _main(monkeypatch, "--root", str(tmp_path), "--no-tokenizer") == 1
    out = capsys.readouterr().out
    assert "FAIL half: unfinished" in out and "SKIP gen" in out


def test_script_rejects_negative_recompute(monkeypatch):
    assert _main(monkeypatch, "--recompute", "-1", "--run-dir", "x") == 2


def test_script_names_a_missing_or_empty_root(tmp_path, monkeypatch, capsys):
    assert _main(monkeypatch, "--root", "{OUT}") == 2
    assert "'{OUT}' is not a directory" in capsys.readouterr().err
    assert _main(monkeypatch, "--root", str(tmp_path)) == 2
    assert f"no run directories under {str(tmp_path)!r}" in capsys.readouterr().err


def test_a_natural_questions_run_is_checked_against_its_own_list(tmp_path, tiny_lm):
    from ddk.data import nq_open

    data = DataConfig(dataset=nq_open.DATASET, subset="nq_open", split="test",
                      splits_file=str(ROOT / "data" / "nq_open.csv"))
    cfg = RunConfig(run_id="nq", model=ModelConfig(name="tiny"), data=data,
                    decoding=DecodingConfig(max_new_tokens=4), output_dir=str(tmp_path), batch_size=4, checkpoint_every=4)
    records = []
    for number in range(4):
        records.append({"question_id": f"nq_{number:04d}", "question": f"question {number}", "aliases": ["Paris"]})
    run(cfg, tiny_lm, records, lens=LogitLens(tiny_lm.model), log=lambda s: None)
    man = json.loads((tmp_path / "nq" / "manifest.json").read_text())
    assert (man["dataset"], man["dataset_revision"]) == (nq_open.DATASET, nq_open.DATASET_REVISION)
    report = check_run(tmp_path / "nq", tiny_lm.tokenizer, splits_file=SPLITS)
    assert report["passed"], [c for c in report["checks"] if not c["passed"]]

    # the same files labelled as a TriviaQA run no longer match their question list
    _manifest(tmp_path / "nq", lambda m: m.update(dataset="mandarjoshi/trivia_qa"))
    assert "coverage" in _failed(check_run(tmp_path / "nq", tiny_lm.tokenizer, splits_file=SPLITS))
