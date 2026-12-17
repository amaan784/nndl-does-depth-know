"""Failure audit: sampling, label validation, regrading, summary, and the frozen grader."""

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

from ddk.audit import (
    AUDIT_SEED, COLUMNS, LABELS, PER_STRATUM, audit_runs, behavior_sha256, check_grader_versions, regrade,
    sample_failures, summarize, validate, wilson,
)
from ddk.grading import GRADER_VERSION, grade

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("Qwen/Qwen2.5-1.5B-Instruct", "HuggingFaceTB/SmolLM2-1.7B-Instruct")
ALIASES = ["Paris", "City of Light", "Paris | France"]  # an alias with a pipe survives the CSV
OUTPUTS = ["Paris", "London", "the city of Paris", "Berlin", "", "Rome"]  # strict, wrong, lenient, wrong, empty, wrong


def _answers(model, split, n=60, offset=0):
    raw = [OUTPUTS[(i + offset) % len(OUTPUTS)] for i in range(n)]
    grades = [grade(r, ALIASES) for r in raw]
    return pd.DataFrame({
        "run_id": f"{model.split('/')[1]}_{split}", "model_name": model, "split": split, "sample_idx": 0,
        "question_id": [f"{split}_{i:03d}" for i in range(n)],
        "question": [f"Q{i}?" for i in range(n)],
        "aliases": [ALIASES] * n,
        "raw_output": raw,
        "extracted_answer": [g.extracted_answer for g in grades],
        "correct_strict": [g.correct_strict for g in grades],
        "correct_lenient": [g.correct_lenient for g in grades],
        "match_type": [g.match_type for g in grades],
    })


def _all():
    return [_answers(m, s, offset=k) for k, (m, s) in enumerate((m, s) for m in MODELS for s in ("fit", "val"))]


def _csv_roundtrip(df, tmp_path):
    p = tmp_path / "audit.csv"
    df.to_csv(p, index=False)
    return pd.read_csv(p, keep_default_na=False)


def _labeled(tmp_path):
    df, meta = sample_failures(_all())
    df = _csv_roundtrip(df, tmp_path)
    # label as a careful annotator would: lenient-credited rows are paraphrases
    df["label"] = ["paraphrase" if l == 1 else LABELS[i % 2 * 2] for i, l in enumerate(df.correct_lenient)]
    df["reason"] = "checked by hand"
    return df, meta


# --- sampling -------------------------------------------------------------------------

def test_sample_is_stratified_deterministic_and_failures_only():
    (a, ma), (b, mb) = sample_failures(_all()), sample_failures(_all())
    pd.testing.assert_frame_equal(a, b)
    assert ma == mb and ma["sample_sha256"]
    assert list(a.columns) == COLUMNS and len(a) == 4 * PER_STRATUM
    assert a.groupby(["model", "split"]).size().eq(PER_STRATUM).all()
    assert set(a["model"]) == {"qwen2.5-1.5b", "smollm2-1.7b"}
    assert (a["label"] == "").all() and a["audit_id"].is_unique
    assert all(regrade(a)["correct_strict"] == 0)
    assert "" in set(a["raw_output"])  # empty answers are eligible failures
    assert set(ma["runs"]) == {d.run_id[0] for d in _all()}
    for key, s in ma["strata"].items():
        assert s["answers"] == 60 and s["strict_failures"] == 50 and s["lenient_only"] == 10
    other, _ = sample_failures(_all(), seed=AUDIT_SEED + 1)
    assert not other["question_id"].equals(a["question_id"])


def test_sample_is_independent_of_input_row_order():
    shuffled = [d.sample(frac=1.0, random_state=3) for d in _all()]
    pd.testing.assert_frame_equal(sample_failures(_all())[0], sample_failures(shuffled)[0])


def test_questions_drawn_for_both_models_are_flagged():
    df, _ = sample_failures(_all())
    both = df.groupby(["split", "question_id"]).model.nunique()
    flagged = df.set_index(["split", "question_id"]).index.map(lambda k: both[k] > 1)
    assert df["same_question_other_model"].tolist() == list(flagged)
    assert df["same_question_other_model"].any()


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


def test_runs_from_another_grader_version_are_refused():
    check_grader_versions([{"run_id": "a", "grader_version": GRADER_VERSION}])
    with pytest.raises(ValueError, match="another grader version"):
        check_grader_versions([{"run_id": "a", "grader_version": "v0"}])


# --- validation ----------------------------------------------------------------------

@pytest.mark.parametrize("damage, msg", [
    (lambda d: d.assign(label=d.label.where(d.index != 3, "wrong")), "not in"),
    (lambda d: d.assign(reason=d.reason.where(d.index != 5, " ")), "no reason"),
    (lambda d: d.iloc[1:], "rows, expected"),
    (lambda d: d.assign(audit_id="a000"), "duplicate audit_id"),
    (lambda d: d.assign(split="test"), "outside fit and val"),
    (lambda d: d.drop(columns="reason"), "missing column"),
    (lambda d: d.assign(aliases_json=d.aliases_json.where(d.index != 2, "Paris | France")), "not a JSON list"),
    (lambda d: d.assign(question_id=d.question_id.where(d.index != 0, "fit_999")), "differ from the seeded sample"),
])
def test_validate_catches_problems(tmp_path, damage, msg):
    df, meta = _labeled(tmp_path)
    assert validate(df, meta) == []
    assert any(msg in p for p in validate(damage(df), meta))


def test_labels_tolerate_spreadsheet_spelling(tmp_path):
    df, meta = _labeled(tmp_path)
    df["label"] = df["label"].map(lambda l: f"  {l.replace('_', ' ').title()} ")
    assert validate(df, meta) == []
    assert sum(summarize(df, meta)["labels"].values()) == 100


# --- summary ---------------------------------------------------------------------------

def test_summary_regrades_and_reports_counts_with_intervals(tmp_path):
    df, meta = _labeled(tmp_path)
    s = summarize(df, meta)
    assert s["n"] == 100 and sum(s["labels"].values()) == 100
    lenient = regrade(df)["correct_lenient"].values == 1
    para = (df.label == "paraphrase").values
    assert s["lenient_precision"]["k"] == (lenient & para).sum() and s["lenient_precision"]["n"] == lenient.sum()
    assert s["lenient_recall"]["n"] == para.sum()
    lo, hi = s["lenient_precision"]["wilson95"]
    assert lo <= s["lenient_precision"]["rate"] <= hi
    assert s["lenient_regrade_changed"] == []
    assert set(s["per_model"]) == {"qwen2.5-1.5b", "smollm2-1.7b"}
    assert s["strata"] == meta["strata"] and s["grader_behavior_sha256"] == behavior_sha256(regrade(df))


def test_summary_uses_the_regrade_not_the_stored_lenient_column(tmp_path):
    df, meta = _labeled(tmp_path)
    honest = summarize(df, meta)
    df["correct_lenient"] = 1 - df["correct_lenient"].astype(int)  # stale or edited column
    s = summarize(df, meta)
    assert s["lenient_precision"] == honest["lenient_precision"] and len(s["lenient_regrade_changed"]) == 100


def test_weighted_share_reweights_equal_strata(tmp_path):
    df, meta = _labeled(tmp_path)
    df["label"] = "clear_error"
    q = df.model == "qwen2.5-1.5b"
    df.loc[q & (df.split == "fit"), "label"] = "paraphrase"  # every Qwen fit failure is right
    meta = json.loads(json.dumps(meta))
    meta["strata"]["qwen2.5-1.5b/fit"]["strict_failures"] = 300
    meta["strata"]["qwen2.5-1.5b/val"]["strict_failures"] = 100
    pm = summarize(df, meta)["per_model"]["qwen2.5-1.5b"]
    assert pm["paraphrase_share"]["rate"] == 0.5 and pm["paraphrase_share_weighted"] == 0.75


def test_wilson_interval():
    assert wilson(0, 0) is None
    lo, hi = wilson(2, 2)
    assert 0.3 < lo < 0.4 and hi == 1.0
    assert wilson(5, 10)[0] < 0.5 < wilson(5, 10)[1]


def test_summary_refuses_incomplete_labels(tmp_path):
    df, meta = _labeled(tmp_path)
    df.loc[0, "label"] = ""
    with pytest.raises(ValueError, match="not complete"):
        summarize(df, meta)


def test_behavior_hash_sees_grading_changes_but_not_reordering(tmp_path, monkeypatch):
    df, _ = _labeled(tmp_path)
    h = behavior_sha256(regrade(df))
    assert behavior_sha256(regrade(df.sample(frac=1.0, random_state=1))) == h
    import ddk.audit as audit
    import ddk.grading as grading

    real = grading.grade
    monkeypatch.setattr(audit, "grade", lambda raw, aliases: real(raw.split("\n")[0] + " extra", aliases))
    assert behavior_sha256(regrade(df)) != h


def test_behavior_hash_is_the_same_on_windows(tmp_path, monkeypatch):
    """pandas ends CSV lines with os.linesep unless told otherwise, so the frozen hash once depended on the OS."""
    import os

    df, _ = _labeled(tmp_path)
    graded = regrade(df)
    h = behavior_sha256(graded)
    monkeypatch.setattr(os, "linesep", "\r\n")
    assert pd.DataFrame({"a": [1, 2]}).to_csv(index=False) == "a\r\n1\r\n2\r\n"  # the patch reaches pandas
    assert behavior_sha256(graded) == h


# --- run selection and script --------------------------------------------------------------------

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
    run("q_pilot_first10", split="pilot")
    run("q_fit_first10")
    assert [p.name for p in audit_runs(tmp_path)] == ["q_fit", "q_val"]


def _script(monkeypatch, *args):
    import importlib.util

    spec = importlib.util.spec_from_file_location("audit_script", ROOT / "scripts" / "audit.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(sys, "argv", ["audit.py", *args])
    mod.main()


def _runs(tmp_path, grader=GRADER_VERSION):
    root = tmp_path / "runs"
    for df in _all():
        d = root / df.run_id[0]
        d.mkdir(parents=True)
        df.to_parquet(d / "answers.parquet")
        (d / "manifest.json").write_text(json.dumps({"run_id": df.run_id[0], "split": df.split[0], "precision": "fp16",
                                                     "lens": "logit", "decoding": {"do_sample": False},
                                                     "grader_version": grader}))
    return root


def test_script_sample_then_summarize_and_never_overwrites_labels(tmp_path, monkeypatch):
    root, out = _runs(tmp_path), tmp_path / "audit.csv"
    _script(monkeypatch, "sample", "--root", str(root), "--out", str(out))
    assert (tmp_path / "audit_sample.json").exists()
    df = pd.read_csv(out, keep_default_na=False)
    assert len(df) == 100 and json.loads(df.aliases_json[0]) == ALIASES
    with pytest.raises(SystemExit, match="problems"):
        _script(monkeypatch, "summarize", "--audit", str(out), "--out", str(tmp_path / "s.json"))
    df["label"], df["reason"] = "clear_error", "wrong entity"
    df.to_csv(out, index=False)
    with pytest.raises(SystemExit, match="already has labels"):
        _script(monkeypatch, "sample", "--root", str(root), "--out", str(out))
    _script(monkeypatch, "summarize", "--audit", str(out), "--out", str(tmp_path / "s.json"))
    assert json.loads((tmp_path / "s.json").read_text())["labels"]["clear_error"] == 100


def test_script_makes_the_folders_it_writes_into(tmp_path, monkeypatch):
    out = tmp_path / "audit" / "audit.csv"
    _script(monkeypatch, "sample", "--root", str(_runs(tmp_path)), "--out", str(out))
    assert (out.parent / "audit_sample.json").exists()
    labelled = pd.read_csv(out, keep_default_na=False)
    labelled["label"], labelled["reason"] = "clear_error", "wrong entity"
    labelled.to_csv(out, index=False)
    summary = tmp_path / "reports" / "audit_summary.json"
    _script(monkeypatch, "summarize", "--audit", str(out), "--out", str(summary))
    assert json.loads(summary.read_text())["labels"]["clear_error"] == 100


@pytest.mark.parametrize("case", ["no_runs", "stale_grader", "not_csv", "no_meta"])
def test_script_fails_clearly(tmp_path, monkeypatch, case):
    out = tmp_path / "audit.csv"
    if case == "no_runs":
        (tmp_path / "runs").mkdir()
        args, match = ["sample", "--root", str(tmp_path / "runs"), "--out", str(out)], "expected 4 runs"
    elif case == "stale_grader":
        args, match = ["sample", "--root", str(_runs(tmp_path, grader="v1")), "--out", str(out)], "another grader version"
    elif case == "not_csv":
        out.write_text("just,some\ntext")
        args, match = ["sample", "--root", str(_runs(tmp_path)), "--out", str(out)], "no label column"
    else:
        out.write_text("x\n")
        args, match = ["summarize", "--audit", str(out)], "audit_sample.json is missing"
    with pytest.raises(SystemExit, match=match):
        _script(monkeypatch, *args)


@pytest.mark.skipif(not (ROOT / "data" / "audit_summary.json").exists(), reason="audit not summarized yet")
def test_grader_is_frozen_after_the_audit():
    """The lenient rule was judged against the audit. A change in what the grader does on the audit
    rows needs a new audit and a GRADER_VERSION bump, never a quiet edit before test is graded."""
    frozen = json.loads((ROOT / "data" / "audit_summary.json").read_text())
    meta = json.loads((ROOT / "data" / "audit_sample.json").read_text())
    audit = pd.read_csv(ROOT / "data" / "audit.csv", keep_default_na=False)
    assert validate(audit, meta) == []
    assert frozen["grader_version"] == GRADER_VERSION
    assert behavior_sha256(regrade(audit)) == frozen["grader_behavior_sha256"], "grading behavior changed after the audit"
    assert summarize(audit, meta) == frozen


# The hash the audit was first frozen with, computed on Windows where CSV lines end in \r\n.
FROZEN_V2_WINDOWS_HASH = "d9ee91306d237aa0a773c27b5ce5866d4fcad05f552814ffced94245383e2ac7"


@pytest.mark.skipif(not (ROOT / "data" / "audit_summary.json").exists(), reason="audit not summarized yet")
def test_refreshed_hash_records_the_grading_the_audit_was_frozen_with():
    """The v2 hash was refreshed only to drop the platform line ending. The current grading, written with
    Windows line endings, must still give the original hash, so the refresh hid no change in behavior."""
    import hashlib

    if GRADER_VERSION != "v2":
        pytest.skip("a new grader version comes with a new audit and a new frozen hash")
    audit = pd.read_csv(ROOT / "data" / "audit.csv", keep_default_na=False)
    cols = ["audit_id", "extracted_answer", "correct_strict", "correct_lenient", "match_type"]
    text = regrade(audit).sort_values("audit_id")[cols].astype(str).to_csv(index=False, lineterminator="\r\n")
    assert hashlib.sha256(text.encode()).hexdigest() == FROZEN_V2_WINDOWS_HASH


@pytest.mark.skipif(not (ROOT / "data" / "audit_second_pass.csv").exists(), reason="no second pass")
def test_second_pass_covers_the_audit_and_agrees_as_documented():
    audit = pd.read_csv(ROOT / "data" / "audit.csv", keep_default_na=False).set_index("audit_id")
    second = pd.read_csv(ROOT / "data" / "audit_second_pass.csv", keep_default_na=False).set_index("audit_id")
    assert sorted(second.index) == sorted(audit.index) and second.index.is_unique
    assert set(second["label"]) <= set(LABELS)
    assert second["reason"].str.strip().ne("").all()
    # label may change after a check, first_pass_label never does
    differ = audit.index[audit["first_pass_label"] != second["label"].reindex(audit.index)]
    assert sorted(differ) == ["a003", "a011", "a041"]


def test_blind_check_agrees_as_documented():
    audit = pd.read_csv(ROOT / "data" / "audit.csv", keep_default_na=False).set_index("audit_id")
    second = pd.read_csv(ROOT / "data" / "audit_second_pass.csv", keep_default_na=False).set_index("audit_id")
    blind = pd.read_csv(ROOT / "data" / "audit_blind_check.csv", keep_default_na=False).set_index("audit_id")
    assert blind.index.is_unique and set(blind["label"]) <= set(LABELS)
    assert blind["reason"].str.strip().ne("").all()
    checked = audit.loc[blind.index]
    assert (checked["model"] == blind["model"]).all()
    # every row the first pass did not call a clear error, and six that it did
    not_clear = audit.index[audit["first_pass_label"] != "clear_error"]
    assert set(not_clear) <= set(blind.index)
    assert len(not_clear) == 16 and len(blind) == 22
    assert sorted(blind.index[blind["label"] != checked["first_pass_label"]]) == ["a003", "a041", "a074"]
    assert sorted(blind.index[blind["label"] != second["label"].reindex(blind.index)]) == ["a011", "a074"]


def _unsettled(audit, second, blind):
    """Rows whose final label is not the majority of their labels."""
    wrong = []
    for audit_id in audit.index:
        votes = [audit.loc[audit_id, "first_pass_label"], second.loc[audit_id, "label"]]
        if audit_id in blind.index:
            votes.append(blind.loc[audit_id, "label"])
        # more than half, so two labels must agree and a three-way split settles nothing
        if votes.count(audit.loc[audit_id, "label"]) * 2 <= len(votes):
            wrong.append(audit_id)
    return wrong


def test_the_final_label_is_the_majority():
    audit = pd.read_csv(ROOT / "data" / "audit.csv", keep_default_na=False).set_index("audit_id")
    second = pd.read_csv(ROOT / "data" / "audit_second_pass.csv", keep_default_na=False).set_index("audit_id")
    blind = pd.read_csv(ROOT / "data" / "audit_blind_check.csv", keep_default_na=False).set_index("audit_id")
    assert _unsettled(audit, second, blind) == []
    changed = audit[audit["label"] != audit["first_pass_label"]]
    assert changed["label"].to_dict() == {"a003": "paraphrase", "a041": "ambiguous"}

    # the blind check alone cannot move a row, and a row without it keeps the label both passes gave
    edited = audit.copy()
    edited.loc["a074", "label"] = "clear_error"
    edited.loc["a000", "label"] = "ambiguous"
    assert "a000" not in blind.index
    assert _unsettled(edited, second, blind) == ["a000", "a074"]
    # two labels that differ, or three, settle nothing
    tied = second.copy()
    tied.loc["a000", "label"] = "ambiguous"
    assert _unsettled(audit, tied, blind) == ["a000"]
    split = blind.copy()
    split.loc["a041", "label"] = "paraphrase"
    assert _unsettled(audit, second, split) == ["a041"]

    # the blind check alone would give the same paraphrase shares
    by_hand = audit["first_pass_label"].copy()
    by_hand.update(blind["label"])
    for model, share in (("qwen2.5-1.5b", 6), ("smollm2-1.7b", 5)):
        rows = audit["model"] == model
        assert (by_hand[rows] == "paraphrase").sum() == share
        assert (audit["label"][rows] == "paraphrase").sum() == share


def test_an_invalid_first_pass_label_is_reported():
    audit = pd.read_csv(ROOT / "data" / "audit.csv", keep_default_na=False)
    assert validate(audit) == []
    audit.loc[3, "first_pass_label"] = ""
    problems = validate(audit)
    assert len(problems) == 1 and "first_pass_label" in problems[0] and audit.loc[3, "audit_id"] in problems[0]


def test_the_first_pass_column_does_not_change_the_summary():
    meta = json.loads((ROOT / "data" / "audit_sample.json").read_text())
    audit = pd.read_csv(ROOT / "data" / "audit.csv", keep_default_na=False)
    assert summarize(audit, meta) == summarize(audit.drop(columns="first_pass_label"), meta)


@pytest.mark.skipif(not (ROOT / "data" / "audit_summary.json").exists(), reason="audit not summarized yet")
def test_a_relabeled_row_no_longer_matches_the_frozen_summary():
    frozen = json.loads((ROOT / "data" / "audit_summary.json").read_text())
    meta = json.loads((ROOT / "data" / "audit_sample.json").read_text())
    audit = pd.read_csv(ROOT / "data" / "audit.csv", keep_default_na=False)
    audit.loc[audit["audit_id"] == "a000", "label"] = "paraphrase"
    assert summarize(audit, meta) != frozen
    # a label outside the three is refused, not counted
    audit.loc[audit["audit_id"] == "a000", "label"] = "correct"
    with pytest.raises(ValueError, match="a000"):
        summarize(audit, meta)
