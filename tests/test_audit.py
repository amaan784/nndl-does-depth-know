"""Failure audit: sampling, label validation, summary, and the frozen grader."""

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

from ddk.audit import (
    AUDIT_SEED, COLUMNS, LABELS, PER_STRATUM, audit_runs, grader_sha256, sample_failures, summarize, validate,
)

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("Qwen/Qwen2.5-1.5B-Instruct", "HuggingFaceTB/SmolLM2-1.7B-Instruct")


def _answers(model, split, n=60, wrong_every=2):
    return pd.DataFrame({
        "model_name": model, "split": split, "sample_idx": 0,
        "question_id": [f"{split}_{i:03d}" for i in range(n)],
        "question": [f"Q{i}?" for i in range(n)],
        "aliases": [["Paris", "City of Light"]] * n,
        "raw_output": [f"answer {i}" for i in range(n)],
        "extracted_answer": [f"answer {i}" for i in range(n)],
        "normalized_answer": [f"answer {i}" for i in range(n)],
        "correct_strict": [0 if i % wrong_every == 0 else 1 for i in range(n)],
        "correct_lenient": [1 if i % 6 == 0 else 0 for i in range(n)],
        "match_type": [None] * n,
    })


def _all():
    return [_answers(m, s) for m in MODELS for s in ("fit", "val")]


def _labeled():
    df = sample_failures(_all())
    df["label"] = [LABELS[i % 3] for i in range(len(df))]
    df["reason"] = "checked by hand"
    return df


def test_sample_is_stratified_deterministic_and_failures_only():
    a, b = sample_failures(_all()), sample_failures(_all())
    pd.testing.assert_frame_equal(a, b)
    assert list(a.columns) == COLUMNS and len(a) == 4 * PER_STRATUM
    assert a.groupby(["model", "split"]).size().eq(PER_STRATUM).all()
    assert set(a["model"]) == {"qwen2.5-1.5b", "smollm2-1.7b"}
    assert (a["label"] == "").all() and a["audit_id"].is_unique
    full = pd.concat(_all())
    assert full.set_index(["split", "question_id"]).loc[list(zip(a.split, a.question_id))]["correct_strict"].eq(0).all()
    # a different seed gives a different sample
    assert not sample_failures(_all(), seed=AUDIT_SEED + 1)["question_id"].equals(a["question_id"])


def test_sample_is_independent_of_input_row_order():
    shuffled = [d.sample(frac=1.0, random_state=3) for d in _all()]
    pd.testing.assert_frame_equal(sample_failures(_all()), sample_failures(shuffled))


@pytest.mark.parametrize("problem", ["test_split", "too_few", "duplicate_run"])
def test_sample_refuses_bad_inputs(problem):
    parts = _all()
    if problem == "test_split":
        parts.append(_answers(MODELS[0], "test"))
        match = "audit reads only"
    elif problem == "too_few":
        parts[0] = _answers(MODELS[0], "fit", n=10)
        match = "need"
    else:
        parts.append(parts[0])
        match = "twice"
    with pytest.raises(ValueError, match=match):
        sample_failures(parts)


@pytest.mark.parametrize("damage, msg", [
    (lambda d: d.assign(label=d.label.where(d.index != 3, "wrong")), "not in"),
    (lambda d: d.assign(reason=d.reason.where(d.index != 5, " ")), "no reason"),
    (lambda d: d.iloc[1:], "rows, expected"),
    (lambda d: d.assign(audit_id="a000"), "duplicate audit_id"),
    (lambda d: d.assign(split="test"), "outside fit and val"),
    (lambda d: d.drop(columns="reason"), "missing column"),
])
def test_validate_catches_problems(damage, msg):
    assert validate(_labeled()) == []
    assert any(msg in p for p in validate(damage(_labeled())))


def test_summary_counts_and_lenient_agreement():
    df = _labeled()
    s = summarize(df)
    assert s["n"] == 100 and sum(s["labels"].values()) == 100
    lenient, para = df.correct_lenient == 1, df.label == "paraphrase"
    assert s["lenient_credited"] == lenient.sum()
    assert s["lenient_precision"] == round((lenient & para).sum() / lenient.sum(), 4)
    assert s["lenient_recall"] == round((lenient & para).sum() / para.sum(), 4)
    assert s["grader_sha256"] == grader_sha256() and s["seed"] == AUDIT_SEED


def test_summary_refuses_incomplete_labels():
    df = _labeled()
    df.loc[0, "label"] = ""
    with pytest.raises(ValueError, match="not complete"):
        summarize(df)


def test_audit_runs_selects_only_fp16_greedy_logit_dev_runs(tmp_path):
    def run(name, **man):
        d = tmp_path / name
        d.mkdir()
        base = {"run_id": name, "split": "fit", "precision": "fp16", "lens": "logit", "decoding": {"do_sample": False}}
        (d / "manifest.json").write_text(json.dumps({**base, **man}))

    run("q_fit")
    run("q_val", split="val")
    run("q_fit_tuned", lens="tuned")
    run("q_test", split="test")
    run("q_int8_fit", precision="int8")
    run("q_sample10_fit", decoding={"do_sample": True})
    run("q_pilot_first10", run_id="q_pilot_first10", split="pilot")
    run("q_fit_first10", run_id="q_fit_first10")
    assert [p.name for p in audit_runs(tmp_path)] == ["q_fit", "q_val"]


def _script(monkeypatch, *args):
    import importlib.util

    spec = importlib.util.spec_from_file_location("audit_script", ROOT / "scripts" / "audit.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(sys, "argv", ["audit.py", *args])
    mod.main()


def test_script_sample_then_summarize_and_never_overwrites_labels(tmp_path, monkeypatch):
    for m in MODELS:
        for split in ("fit", "val"):
            d = tmp_path / "runs" / f"{m.split('/')[1]}_{split}"
            d.mkdir(parents=True)
            _answers(m, split).to_parquet(d / "answers.parquet")
            (d / "manifest.json").write_text(json.dumps({"run_id": d.name, "split": split, "precision": "fp16",
                                                         "lens": "logit", "decoding": {"do_sample": False}}))
    out = tmp_path / "audit.csv"
    _script(monkeypatch, "sample", "--root", str(tmp_path / "runs"), "--out", str(out))
    df = pd.read_csv(out, keep_default_na=False)
    assert len(df) == 100
    with pytest.raises(SystemExit, match="problems"):
        _script(monkeypatch, "summarize", "--audit", str(out), "--out", str(tmp_path / "s.json"))
    df["label"], df["reason"] = "clear_error", "wrong entity"
    df.to_csv(out, index=False)
    with pytest.raises(SystemExit, match="already has labels"):
        _script(monkeypatch, "sample", "--root", str(tmp_path / "runs"), "--out", str(out))
    _script(monkeypatch, "summarize", "--audit", str(out), "--out", str(tmp_path / "s.json"))
    assert json.loads((tmp_path / "s.json").read_text())["labels"]["clear_error"] == 100


def test_script_needs_exactly_four_runs(tmp_path, monkeypatch):
    (tmp_path / "runs").mkdir()
    with pytest.raises(SystemExit, match="expected 4 runs"):
        _script(monkeypatch, "sample", "--root", str(tmp_path / "runs"), "--out", str(tmp_path / "a.csv"))


@pytest.mark.skipif(not (ROOT / "data" / "audit_summary.json").exists(), reason="audit not summarized yet")
def test_grader_is_frozen_after_the_audit():
    """The lenient rule was judged against the audit. Changing ddk/grading.py after that needs a
    new audit (and a GRADER_VERSION bump), never a quiet edit before the test split is graded."""
    frozen = json.loads((ROOT / "data" / "audit_summary.json").read_text())
    assert frozen["grader_sha256"] == grader_sha256(), "ddk/grading.py changed after the audit froze it"
    audit = pd.read_csv(ROOT / "data" / "audit.csv", keep_default_na=False)
    assert validate(audit) == [] and summarize(audit) == frozen
