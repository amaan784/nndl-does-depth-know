"""The paper's numbers come from saved files, and a missing or inconsistent file is never papered over."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
from pathlib import Path

import pandas as pd
import pytest
import yaml

from ddk import paper_numbers as paper
from ddk.paper_numbers import MAIN_TABLE_MODEL, cohen_kappa, collect, count, dec, latex_text, paper_numbers, pct, render, signed, summarize_run

ROOT = Path(__file__).resolve().parents[1]


def _load_script():
    spec = importlib.util.spec_from_file_location("paper_numbers_script", ROOT / "scripts" / "paper_numbers.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --- formatting --------------------------------------------------------------

def test_formatting():
    assert count(3000) == "3{,}000" and count(3000.0) == "3{,}000" and count(500) == "500"
    assert pct(0.325) == r"32.5\%" and pct(0.1, 0) == r"10\%"
    assert dec(0.80446) == "0.804"
    assert signed(0.0307) == "+0.031" and signed(-0.007) == r"\ensuremath{-}0.007"
    # half up from the shortest decimal form, not round-half-even on the binary value
    assert dec(0.8125) == "0.813" and pct(0.125, 0) == r"13\%" and pct(0.0355) == r"3.6\%"
    # a value that rounds to zero has no sign, and there is no negative zero
    assert signed(-0.0004) == "0.000" and signed(-0.0) == "0.000" and signed(0.0004) == "0.000"
    assert dec(-0.0004) == "0.000"
    assert latex_text("scalars+entropy_resid {x} 50% & #1") == r"scalars+entropy\_resid \{x\} 50\% \& \#1"


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), None])
def test_formatting_refuses_non_finite(bad):
    with pytest.raises(ValueError):
        dec(bad)
    with pytest.raises(ValueError):
        signed(bad)


def test_count_refuses_fractions():
    with pytest.raises(ValueError):
        count(2.5)


def test_cohen_kappa():
    assert cohen_kappa(list("aabb"), list("aabb")) == 1.0
    # observed 0.75, chance 0.5 * 0.25 + 0.5 * 0.75 = 0.5, so kappa = 0.5
    assert cohen_kappa(list("xxyy"), list("xyyy")) == pytest.approx(0.5)
    with pytest.raises(ValueError, match="undefined"):
        cohen_kappa(list("aaa"), list("aaa"))  # one label only: chance agreement is 1, kappa is 0/0
    with pytest.raises(ValueError):
        cohen_kappa(["a"], ["a", "b"])
    with pytest.raises(ValueError):
        cohen_kappa([], [])


# --- a minimal repo root -----------------------------------------------------

@pytest.fixture
def root(tmp_path):
    """data/ and configs/ from the repo, results/ empty."""
    (tmp_path / "data").mkdir()
    for name in ("splits.csv", "splits_meta.json"):
        shutil.copy(ROOT / "data" / name, tmp_path / "data" / name)
    shutil.copytree(ROOT / "configs", tmp_path / "configs")
    (tmp_path / "results").mkdir()
    return tmp_path


def test_missing_results_are_pending_and_define_the_same_macros(root):
    empty = paper_numbers(root)
    assert empty["NumTest"] == "3{,}000" and empty["QwenRevision"] == "989aa79"
    for name in ("QwenSelAUROC", "SmolAccTest", "QwenLayers", "MatchedN", "AuditN", "AuditPassKappa", "NumNQ",
                 "BlindAgreeFirst"):
        assert empty[name].startswith(r"\pending{"), name
    shutil.rmtree(root / "results")
    shutil.copytree(ROOT / "results", root / "results")
    full = paper_numbers(root)
    # a section that compiles before the results exist still compiles after
    assert set(full) == set(empty)
    assert full["QwenSelAUROC"] == "0.835" and full["SmolAccTest"] == r"29.6\%"


def test_split_counts_must_match_the_meta(root):
    meta = json.loads((root / "data/splits_meta.json").read_text())
    meta["sizes"]["test"] = 2999
    (root / "data/splits_meta.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="test"):
        paper_numbers(root)


def test_failed_lens_is_refused(root):
    dst = root / "results/lens/qwen25-1.5b"
    dst.mkdir(parents=True)
    meta = json.loads((ROOT / "results/lens/qwen25-1.5b/lens_meta.json").read_text())
    meta["passed"] = False
    (dst / "lens_meta.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="did not pass"):
        paper_numbers(root)


def _copy_lens_metas(root: Path, **smol_changes) -> None:
    for model in ("qwen25-1.5b", "smollm2-1.7b"):
        dst = root / "results/lens" / model
        dst.mkdir(parents=True)
        meta = json.loads((ROOT / "results/lens" / model / "lens_meta.json").read_text())
        if model == "smollm2-1.7b":
            meta.update(smol_changes)
        (dst / "lens_meta.json").write_text(json.dumps(meta))


def test_lens_training_size_is_one_number_for_both_models(root):
    _copy_lens_metas(root)
    assert paper_numbers(root)["LensTrainN"] == "4{,}500"


def test_lenses_trained_on_different_sizes_are_refused(root):
    _copy_lens_metas(root, n_train=4000)
    with pytest.raises(ValueError, match="LensTrainN"):
        paper_numbers(root)


def test_one_missing_lens_leaves_the_shared_size_pending(root):
    _copy_lens_metas(root)
    shutil.rmtree(root / "results/lens/smollm2-1.7b")
    numbers = paper_numbers(root)
    assert numbers["QwenLayers"] == "28" and numbers["LensTrainN"].startswith(r"\pending{")


def test_runs_from_different_commits_are_refused(root):
    (root / "results/fp16_runs").mkdir()
    runs = pd.read_csv(ROOT / "results/fp16_runs/run_summary.csv")
    runs.loc[0, "git_commit"] = "0" * 40
    runs.to_csv(root / "results/fp16_runs/run_summary.csv", index=False)
    with pytest.raises(ValueError, match="git_commit"):
        paper_numbers(root)


def test_missing_run_in_summary_is_refused(root):
    (root / "results/fp16_runs").mkdir()
    runs = pd.read_csv(ROOT / "results/fp16_runs/run_summary.csv")
    runs.iloc[1:].to_csv(root / "results/fp16_runs/run_summary.csv", index=False)
    with pytest.raises(ValueError, match="lacks runs"):
        paper_numbers(root)


# --- the audit ---------------------------------------------------------------

def _audit_files(root: Path, second_labels: list[str], qwen_k: int = 5) -> None:
    labels = ["clear_error"] * 6 + ["paraphrase"] * 3 + ["ambiguous"]
    ids = [f"a{i:03d}" for i in range(10)]
    pd.DataFrame({"audit_id": ids, "label": labels, "first_pass_label": labels}).to_csv(
        root / "data/audit.csv", index=False)
    pd.DataFrame({"audit_id": ids[::-1], "label": second_labels[::-1]}).to_csv(
        root / "data/audit_second_pass.csv", index=False)
    share = {"k": 5, "n": 50, "rate": 0.1, "wilson95": [0.0435, 0.2136]}
    qwen_share = {**share, "k": qwen_k, "rate": qwen_k / 50}
    summary = {
        "n": 10,
        "labels": {"clear_error": 6, "paraphrase": 3, "ambiguous": 1},
        "per_model": {"qwen2.5-1.5b": {"paraphrase_share": qwen_share},
                      "smollm2-1.7b": {"paraphrase_share": share}},
        "lenient_credited_by_label": {"clear_error": 1, "paraphrase": 3, "ambiguous": 0},
    }
    (root / "data/audit_summary.json").write_text(json.dumps(summary))
    (root / "data/audit_sample.json").write_text(json.dumps({"per_stratum": 25}))


def test_audit_numbers(root):
    labels = ["clear_error"] * 6 + ["paraphrase"] * 3 + ["ambiguous"]
    second = list(labels)
    second[9] = "clear_error"  # one disagreement
    _audit_files(root, second)
    n = paper_numbers(root)
    assert n["AuditN"] == "10"
    assert n["AuditClearErrors"] == "6" and n["AuditParaphrases"] == "3" and n["AuditAmbiguous"] == "1"
    assert n["AuditParaphraseShare"] == r"10\%" and n["AuditParaphraseLow"] == r"4\%" and n["AuditParaphraseHigh"] == r"21\%"
    assert n["AuditParaphrasePerModel"] == "5 of 50" and n["AuditPerStratum"] == "25"
    assert n["AuditPassAgree"] == "9"
    assert n["AuditPassKappa"] == dec(cohen_kappa(labels, second), 2)


def test_audit_share_that_differs_by_model_is_not_reported_as_one(root):
    labels = ["clear_error"] * 6 + ["paraphrase"] * 3 + ["ambiguous"]
    _audit_files(root, labels, qwen_k=6)
    n = paper_numbers(root)
    for name in ("AuditParaphraseShare", "AuditParaphraseLow", "AuditParaphraseHigh", "AuditParaphrasePerModel"):
        assert n[name].startswith(r"\pending{audit shares differ"), name
    # the numbers that do not need one share for both models still print
    assert n["AuditN"] == "10" and n["AuditClearErrors"] == "6" and n["AuditLenientParaphrases"] == "3"
    assert n["QwenAuditParaphraseCount"] == "6 of 50" and n["SmolAuditParaphraseCount"] == "5 of 50"
    assert n["QwenAuditParaphraseShare"] == r"12\%" and n["SmolAuditParaphraseShare"] == r"10\%"


def test_audit_labels_are_read_like_summarize_reads_them(root):
    labels = ["clear_error"] * 6 + ["paraphrase"] * 3 + ["ambiguous"]
    _audit_files(root, ["Clear Error", *labels[1:]])
    _edit_csv(root / "data/audit.csv", lambda f: f.loc.__setitem__((6, "label"), "Paraphrase "))
    n = paper_numbers(root)
    assert n["AuditPassAgree"] == "10" and n["AuditPassKappa"] == "1.00"


def test_a_typo_in_the_second_pass_is_refused(root):
    labels = ["clear_error"] * 6 + ["paraphrase"] * 3 + ["ambiguous"]
    _audit_files(root, ["cler_error", *labels[1:]])
    with pytest.raises(ValueError, match="audit_second_pass.csv has no valid label for .*a000"):
        paper_numbers(root)


def _relabel_first_paraphrase(root: Path, first_pass: list[str]) -> None:
    """Change one label after the passes, with the original labels kept in their own column."""
    _edit_csv(root / "data/audit.csv", lambda f: f.__setitem__("first_pass_label", first_pass))
    _edit_csv(root / "data/audit.csv", lambda f: f.loc.__setitem__((6, "label"), "ambiguous"))
    _edit_json(root / "data/audit_summary.json",
               lambda d: d.__setitem__("labels", {"clear_error": 6, "paraphrase": 2, "ambiguous": 2}))


def test_pass_agreement_ignores_labels_changed_after_the_passes(root):
    labels = ["clear_error"] * 6 + ["paraphrase"] * 3 + ["ambiguous"]
    second = list(labels)
    second[9] = "clear_error"
    _audit_files(root, second)
    before = paper_numbers(root)
    _relabel_first_paraphrase(root, labels)
    after = paper_numbers(root)
    assert after["AuditParaphrases"] == "2" and after["AuditAmbiguous"] == "2"
    assert after["AuditPassAgree"] == before["AuditPassAgree"] == "9"
    assert after["AuditPassKappa"] == before["AuditPassKappa"]


def test_a_missing_first_pass_label_is_refused(root):
    labels = ["clear_error"] * 6 + ["paraphrase"] * 3 + ["ambiguous"]
    _audit_files(root, labels)
    _relabel_first_paraphrase(root, [*labels[:9], ""])
    with pytest.raises(ValueError, match="no valid first_pass_label for .*a009"):
        paper_numbers(root)


def test_an_audit_without_the_first_pass_column_is_refused(root):
    labels = ["clear_error"] * 6 + ["paraphrase"] * 3 + ["ambiguous"]
    _audit_files(root, labels)
    _edit_csv(root / "data/audit.csv", lambda f: f.drop(columns="first_pass_label", inplace=True))
    with pytest.raises(ValueError, match="no first_pass_label column"):
        paper_numbers(root)


def test_audit_passes_over_different_rows_are_refused(root):
    labels = ["clear_error"] * 6 + ["paraphrase"] * 3 + ["ambiguous"]
    _audit_files(root, labels)
    second = pd.read_csv(root / "data/audit_second_pass.csv")
    second.iloc[1:].to_csv(root / "data/audit_second_pass.csv", index=False)
    with pytest.raises(ValueError, match="different rows"):
        paper_numbers(root)


# --- collect -----------------------------------------------------------------

def _fake_run(outputs: Path, run_id: str, ids: list[str], splits_csv: Path, aligned: bool = True,
              answer_overrides: dict | None = None, **manifest_overrides) -> Path:
    run = outputs / "outputs" / run_id
    run.mkdir(parents=True)
    model = "Qwen/Qwen2.5-1.5B-Instruct"
    rev = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
    split = run_id.rsplit("_", 1)[1]
    manifest = {
        "run_id": run_id, "model_name": model, "model_revision": rev, "tokenizer_revision": rev,
        "dataset_revision": "0f7faf3", "precision": "fp16", "split": split, "seed": 0, "batch_size": 8,
        "num_layers": 28, "n_questions": len(ids), "lens": "logit", "git_commit": "8c374ff",
        "decoding": {"max_new_tokens": 32, "do_sample": False}, "mixed_environment": False,
        "splits_file_sha256": hashlib.sha256(splits_csv.read_bytes()).hexdigest(),
        "sessions": [{"accelerator": "NVIDIA L4", "device": "cuda"}],
        "versions": {"torch": "2.9.1", "transformers": "5.26.0"},
        "grader_version": "v2", "prompt_version": "v1", "git_dirty": False,
    }
    manifest.update(manifest_overrides)
    (run / "manifest.json").write_text(json.dumps(manifest))
    (run / "alignment_check.json").write_text(json.dumps(
        {"lens_vs_model_max_abs_logit_diff": 0.0156, "max_gen_logprob_diff": 0.05, "passed": aligned}))
    # answers: 3 tokens after a 2-token "Answer:" prefix with a leading article, 1 token, and an empty answer
    answers = pd.DataFrame({
        "question_id": ids,
        "answer_token_start": [2, 0, 0][: len(ids)],
        "answer_token_end": [5, 1, 0][: len(ids)],
        "first_content_token_idx": pd.array([3, 0, None][: len(ids)], dtype="Int64"),
        "correct_strict": [1, 0, 0][: len(ids)],
        "correct_lenient": [1, 1, 0][: len(ids)],
        "trace_status": ["ok", "ok", "empty_answer"][: len(ids)],
    })
    for key in ("run_id", "model_revision", "precision"):
        answers[key] = (answer_overrides or {}).get(key, manifest[key])
    answers.to_parquet(run / "answers.parquet", index=False)
    return run


@pytest.fixture
def tiny(tmp_path):
    splits = tmp_path / "splits.csv"
    pd.DataFrame({"question_id": ["q1", "q2", "q3", "q4"], "split": ["fit", "fit", "fit", "val"],
                  "source_split": "validation", "pilot": 0}).to_csv(splits, index=False)
    configs = tmp_path / "configs"
    configs.mkdir()
    config = yaml.safe_load((ROOT / "configs/qwen_fp16_fit.yaml").read_text())
    (configs / "qwen_fp16_fit.yaml").write_text(yaml.safe_dump(config))
    return tmp_path, splits, configs


def test_summarize_run(tiny):
    tmp, splits, configs = tiny
    run = _fake_run(tmp, "qwen25-1.5b_fp16_fit", ["q1", "q2", "q3"], splits)
    row = summarize_run(run, splits, configs)
    assert row["n_answers"] == 3 and row["n_correct_strict"] == 1 and row["n_correct_lenient"] == 2
    assert row["n_empty"] == 1 and row["n_trace_ok"] == 2
    assert row["mean_answer_tokens"] == 2.0  # empty answers are left out
    assert row["share_single_token"] == 0.5
    # "The Beatles" starts at its second answer token. The empty answer has no content token and is left out.
    assert row["share_first_content_later"] == 0.5 and row["n_with_content_token"] == 2
    assert row["accelerator"] == "NVIDIA L4" and row["grader_version"] == "v2"


@pytest.mark.parametrize("ids, overrides, message", [
    (["q2", "q1", "q3"], {}, "question ids"),
    (["q1", "q2", "q3"], {"model_revision": "f" * 40}, "model_revision"),
    (["q1", "q2", "q3"], {"lens": "tuned"}, "lens"),
    (["q1", "q2", "q3"], {"decoding": {"max_new_tokens": 32, "do_sample": True}}, "sampled"),
    (["q1", "q2", "q3"], {"splits_file_sha256": "0" * 64}, "splits_file_sha256"),
    (["q1", "q2", "q3"], {"grader_version": "v1"}, "grader_version"),
    (["q1", "q2", "q3"], {"prompt_version": "v0"}, "prompt_version"),
    (["q1", "q2", "q3"], {"n_questions": 4}, "n_questions"),
    (["q1", "q2", "q3"], {"precision": "int4"}, "precision"),
    (["q1", "q2", "q3"], {"seed": 1}, "seed"),
    (["q1", "q2", "q3"], {"batch_size": 16}, "batch_size"),
    (["q1", "q2", "q3"], {"decoding": {"max_new_tokens": 64, "do_sample": False}}, "max_new_tokens"),
    (["q1", "q2", "q3"], {"versions": {"torch": "2.9.1"}}, "transformers"),
    (["q1", "q2", "q3"], {"sessions": []}, "accelerator"),
    (["q1", "q2", "q3"], {"git_dirty": True}, "uncommitted code"),
    (["q1", "q2", "q3"], {"aligned": False}, "alignment check did not pass"),
    (["q1", "q2", "q3"], {"answer_overrides": {"model_revision": "f" * 40}}, "answers.parquet has model_revision"),
    (["q1", "q2", "q3"], {"answer_overrides": {"run_id": "smollm2-1.7b_fp16_fit"}}, "answers.parquet has run_id"),
    (["q1", "q2", "q3"], {"answer_overrides": {"precision": "int4"}}, "answers.parquet has precision"),
])
def test_summarize_run_refuses_a_run_that_does_not_match(tiny, ids, overrides, message):
    tmp, splits, configs = tiny
    run = _fake_run(tmp, "qwen25-1.5b_fp16_fit", ids, splits, **overrides)
    with pytest.raises(ValueError, match=message):
        summarize_run(run, splits, configs)


def test_collect_writes_nothing_when_a_source_is_missing(tmp_path):
    outputs, results = tmp_path / "outputs_root", tmp_path / "results"
    (outputs / "main_table").mkdir(parents=True)
    (outputs / "main_table/main_table.csv").write_text("model\n")
    with pytest.raises(FileNotFoundError, match="main_table_meta.json"):
        collect(outputs, results, ROOT / "data/splits.csv", ROOT / "configs")
    assert not results.exists()


# --- the committed file and the command ----------------------------------------

def test_repo_results_give_every_number():
    """only the single audit share may wait, and only while the two models' shares differ"""
    numbers = paper_numbers(ROOT)
    waiting = []
    for name in sorted(numbers):
        if numbers[name].startswith("\\pending{"):
            waiting.append(name)
    if numbers["QwenAuditParaphraseCount"] == numbers["SmolAuditParaphraseCount"]:
        assert waiting == []
    else:
        assert waiting == ["AuditParaphraseHigh", "AuditParaphraseLow", "AuditParaphrasePerModel", "AuditParaphraseShare"]


def test_the_write_command_counts_only_waiting_macros(tmp_path, capsys):
    from scripts.paper_numbers import main

    numbers = paper_numbers(ROOT)
    waiting = 0
    for value in numbers.values():
        waiting += value.startswith("\\pending{")
    assert main(["write", "--out", str(tmp_path / "numbers.tex")]) == 0
    assert f"({len(numbers)} macros, {waiting} pending)" in capsys.readouterr().out


def test_render_is_sorted_and_defines_each_macro_once():
    text = render({"B": "2", "A": "1"})
    assert text.endswith("\\newcommand{\\A}{1}\n\\newcommand{\\B}{2}\n")
    assert text.startswith("% Generated")


def test_bad_macro_name_is_refused(root, monkeypatch):
    monkeypatch.setattr(paper, "_grader_numbers", lambda: {"Bad2": "x"})
    with pytest.raises(ValueError, match="Bad2"):
        paper_numbers(root)


def test_check_command(tmp_path, capsys):
    script = _load_script()
    stale = tmp_path / "draft" / "numbers.tex"
    assert script.main(["write", "--check", "--out", str(stale)]) == 1  # missing counts as out of date
    stale.parent.mkdir()
    stale.write_text("% old\n")
    assert script.main(["write", "--check", "--out", str(stale)]) == 1
    assert "out of date" in capsys.readouterr().err
    assert script.main(["write", "--out", str(stale)]) == 0
    assert script.main(["write", "--check", "--out", str(stale)]) == 0


# --- values pinned to the committed results ------------------------------------------

PINNED = {
    # the other main-table rows, the settling range and the bootstrap
    "QwenFAUROC": "0.556", "QwenRAUROC": "0.509", "QwenScalarsAUROC": "0.616", "QwenEntAttnAUROC": "0.656",
    "QwenEntMlpAUROC": "0.633", "SmolFAUROC": "0.580", "SmolRAUROC": "0.525", "SmolScalarsAUROC": "0.621",
    "SmolEntAttnAUROC": "0.648", "SmolEntMlpAUROC": "0.652", "SmolEntResidAUROC": "0.813",
    "QwenScalarsEntResidAUROC": "0.835", "SettleAUROCLow": "0.509", "SettleAUROCHigh": "0.608",
    "BootReplicates": "1{,}000", "CILevel": "95",
    # 8-bit on the matched questions, and how easy those questions are
    "MatchedAUROCEightBit": "0.781", "MatchedEightBitGap": r"\ensuremath{-}0.003",
    "MatchedEightBitGapLow": r"\ensuremath{-}0.008", "MatchedEightBitGapHigh": "+0.001",
    "MatchedAcc": r"50\%", "SameAnswerEightBit": r"81\%", "SameAnswerFourBit": r"50\%",
    # earlier layers added to the output baseline
    "LayerAddN": "12", "LayerAddGains": "0", "LayerAddLosses": "2",
    "LayerAddAllN": "48", "LayerAddAllGains": "2", "LayerAddAllLosses": "5",
    # error analysis of Qwen's wrong test answers
    "ErrN": "2{,}025", "ErrLowConfMax": "0.50", "ErrHighConfMin": "0.79", "ErrLowD": "0.94", "ErrHighD": "0.81",
    "ErrLowF": "9.7", "ErrHighF": "8.4", "ErrLowRisk": "0.96", "ErrHighRisk": "0.54", "ErrReviewCandidates": "20", "ErrReviewHumanPending": "0",
    "ExEarlyLayer": "2", "ExEarlyConf": "0.99", "ExLateF": "24", "ExLateConf": "0.18",
    "ExOverturnStart": "21", "ExOverturnEnd": "25", "ExOverturnConf": "0.51", "ExOverturnAgain": "27",
    # what the checked notes on the 20 reviewed errors say
    "ErrReviewLowN": "10", "ErrReviewHighN": "10", "ErrReviewHighArtifacts": "2", "ErrReviewLowRiskMin": "91.3",
    "ErrReviewHighRiskMax": "17.6",
    # Natural Questions transfer: the selected row's gain over confidence, its interval, count and accuracy
    "NumNQ": "3{,}606", "QwenNQAcc": r"10.5\%", "SmolNQAcc": r"10.0\%",
    "QwenNQSelGap": "+0.041", "QwenNQSelGapLow": "+0.022", "QwenNQSelGapHigh": "+0.060",
    "SmolNQSelGap": "+0.026", "SmolNQSelGapLow": "+0.008", "SmolNQSelGapHigh": "+0.045",
    # the blind check against each pass, and the labels it settled differently
    "BlindN": "22", "BlindAgreeFirst": "19", "BlindAgreeSecond": "20", "BlindOutvoted": "1", "AuditRelabeled": "2",
    # main table, held-out: each value is a different row or column, so a wrong pick shows
    "QwenConfAUROC": "0.804", "QwenSelAUROC": "0.835", "QwenTrajAUROC": "0.797", "QwenTriLensAUROC": "0.830",
    "QwenSelGap": "+0.031", "QwenSelGapLow": "+0.019", "QwenSelGapHigh": "+0.043",
    "QwenTrajGap": r"\ensuremath{-}0.007", "QwenTrajGapLow": r"\ensuremath{-}0.016", "QwenTrajGapHigh": "+0.002",
    "SmolConfAUROC": "0.792", "SmolSelAUROC": "0.813",
    "SmolSelGap": "+0.022", "SmolSelGapLow": "+0.008", "SmolSelGapHigh": "+0.035",
    "SmolTrajGap": "+0.004", "SmolTrajGapLow": r"\ensuremath{-}0.005", "SmolTrajGapHigh": "+0.012",
    "QwenDAUROC": "0.603", "SmolDAUROC": "0.608",
    "QwenTestWrong": "2{,}025", "SmolTestWrong": "2{,}112",
    "QwenSelFeatures": r"entropy\_resid", "SmolSelFeatures": r"scalars+entropy\_resid",
    # semantic-entropy subset
    "SubsetN": "500", "SubsetConfAUROC": "0.813", "SubsetSelAUROC": "0.838", "SubsetSEAUROC": "0.854",
    "SubsetSelGapLow": r"\ensuremath{-}0.003", "SubsetSEGapLow": "+0.008",
    # precision: int4 minus fp16 on the identical-answer subset
    "MatchedN": "1{,}378", "MatchedAUROCBase": "0.784", "MatchedAUROCFourBit": "0.751",
    "MatchedFourBitGap": r"\ensuremath{-}0.034", "QwenAccFourBit": r"27.8\%",
    # every test question. the labels change with the precision too, so this is another comparison
    "FullAUROCEightBit": "0.835", "FullAUROCFourBit": "0.835", "FullFourBitGap": r"\ensuremath{-}0.001",
    "FullFourBitGapLow": r"\ensuremath{-}0.015", "FullFourBitGapHigh": "+0.012",
    # the output baseline on both question sets, and the detector minus it
    "QwenOutAUROC": "0.846", "SmolOutAUROC": "0.829", "QwenNQOutAUROC": "0.828", "SmolNQOutAUROC": "0.809",
    "QwenNQSelAUROC": "0.817", "SmolNQConfAUROC": "0.759", "SmolTwoAUROC": "0.823", "QwenNQTwoAUROC": "0.833",
    "QwenSelOutGap": r"\ensuremath{-}0.011", "QwenSelOutGapLow": r"\ensuremath{-}0.017",
    "SmolNQSelOutGapHigh": r"\ensuremath{-}0.009", "QwenOutEntGap": r"\ensuremath{-}0.007",
    "QwenNQOutAllGapHigh": "+0.008", "SubsetOutAUROC": "0.862", "MatchedOutFourBitGap": r"\ensuremath{-}0.032",
    # the detector minus the baseline without length, and minus confidence with length
    "QwenShortAUROC": "0.832", "QwenNQSelShortGap": "+0.042", "QwenNQSelShortGapLow": "+0.028",
    "SmolSelShortGapLow": r"\ensuremath{-}0.005", "SmolNQSelTwoGap": r"\ensuremath{-}0.023",
    "QwenSelTwoGapHigh": "+0.010",
    # area under the risk-coverage curve, lower is better
    "QwenConfAURC": "0.440", "QwenSelAURC": "0.432", "QwenOutAURC": "0.425", "SmolConfAURC": "0.481",
    "SmolSelAURC": "0.479", "SmolOutAURC": "0.465", "QwenNQSelAURC": "0.776", "QwenNQConfAURC": "0.784",
    "QwenNQOutAURC": "0.774",
    "SmolNQOutAURC": "0.786", "SmolNQSelAURC": "0.799", "SmolNQConfAURC": "0.794",
    # every layer but the last, and its gap to final confidence
    "QwenEarlyAUROC": "0.769", "SmolNQEarlyAUROC": "0.713", "QwenEarlyConfGap": r"\ensuremath{-}0.035",
    "QwenNQEarlyConfGapHigh": "+0.029", "SmolEarlyConfGapLow": r"\ensuremath{-}0.075",
    # the detector minus final confidence, between answers of one length
    "QwenSameSelGap": r"\ensuremath{-}0.002", "SmolSameSelGapHigh": r"\ensuremath{-}0.006",
    "SmolNQSameConfAUROC": "0.822", "SmolNQSameSelAUROC": "0.802",
    # lenses: means over layers 1 to L-1, the last (identity) layer left out
    "QwenLayers": "28", "SmolLayers": "24", "LensTrainN": "4{,}500", "LensHoldoutN": "500",
    "QwenKLLogitMean": "9.0", "QwenKLTunedMean": "2.0", "SmolKLLogitMean": "22.7", "SmolKLTunedMean": "2.1",
    # runs
    "QwenAccTest": r"32.5\%", "SmolAccTest": r"29.6\%", "QwenAccFit": r"30.5\%", "SmolAccVal": r"29.4\%",
    "MaxLensLogitDiff": "0.031", "MaxGenLogprobDiff": "0.076", "CodeCommit": "8c374ff", "Accelerator": "NVIDIA L4",
    "FirstContentLaterLow": r"4\%", "FirstContentLaterHigh": r"7\%",
    # the two audit passes as they were made, whatever a later check changes
    "AuditN": "100", "AuditPassAgree": "97", "AuditPassKappa": "0.90",
    # data and configs
    "NumTest": "3{,}000", "PoolValidation": "9{,}958", "QwenRevision": "989aa79", "SmolRevision": "31b70e2",
}


def test_the_aurc_values_match_the_main_table():
    numbers = paper_numbers(ROOT)
    table = pd.read_csv(ROOT / "results/main_table/main_table.csv")
    table = table[table["evaluated_on"] == "held-out"].set_index(["model", "method"])
    for prefix, model in MAIN_TABLE_MODEL.items():
        for key, method in (("Conf", "confidence"), ("Sel", "selected")):
            assert numbers[f"{prefix}{key}AURC"] == f"{table.loc[(model, method), 'aurc']:.3f}"
        # lower is better, and the output baseline is ahead here too
        assert float(numbers[f"{prefix}OutAURC"]) < float(numbers[f"{prefix}SelAURC"])


def test_values_pinned_to_the_committed_results():
    numbers = paper_numbers(ROOT)
    wrong = {k: (numbers[k], v) for k, v in PINNED.items() if numbers[k] != v}
    assert not wrong, f"(got, expected): {wrong}"


# --- sources that disagree are refused -------------------------------------------------

@pytest.fixture
def full_root(root):
    """root with the committed results/ copied in."""
    shutil.rmtree(root / "results")
    shutil.copytree(ROOT / "results", root / "results")
    return root


def _edit_csv(path: Path, edit) -> None:
    frame = pd.read_csv(path)
    edit(frame)
    frame.to_csv(path, index=False)


def _move_june(frame, away: int, to: int) -> None:
    """the overturned example's accepted answer leaves one layer and tops another"""
    rows = frame["example"] == "overturned_run"
    frame.loc[rows & (frame["layer"] == away), "top_token"] = "May"
    frame.loc[rows & (frame["layer"] == to), "top_token"] = "June"


def _edit_main_table(root: Path, model: str, where: str, method: str, column: str, value) -> None:
    """change one cell of the copied main table"""
    def change(table):
        hit = (table["model"] == model) & (table["evaluated_on"] == where) & (table["method"] == method)
        assert hit.sum() == 1
        table.loc[hit, column] = value
    _edit_csv(root / "results/main_table/main_table.csv", change)


def _edit_json(path: Path, edit) -> None:
    data = json.loads(path.read_text())
    edit(data)
    path.write_text(json.dumps(data))


def _edit_output_table(root: Path, name: str, method: str, column: str, value) -> None:
    """change one method's cells in a copied output baseline table"""
    _edit_csv(root / f"results/output_baseline/{name}.csv",
              lambda frame: frame.loc.__setitem__((frame["method"] == method, column), value))


def test_committed_sources_agree(full_root):
    paper.check_sources(paper.Sources(full_root))


SUMMARY = "results/fp16_runs/run_summary.csv"


@pytest.mark.parametrize("change, message", [
    (lambda r: _edit_csv(r / SUMMARY, lambda f: f.loc.__setitem__((0, "model_revision"), "f" * 40)), "ran revision"),
    (lambda r: _edit_csv(r / SUMMARY, lambda f: f.loc.__setitem__((1, "dataset_revision"), "0" * 40)), "dataset revision"),
    (lambda r: _edit_csv(r / SUMMARY, lambda f: f.loc.__setitem__((2, "grader_version"), "v1")), "grader_version"),
    (lambda r: _edit_json(r / "results/lens/qwen25-1.5b/lens_meta.json",
                          lambda d: d.__setitem__("model_revision", "f" * 40)), "lens was trained on revision"),
    (lambda r: _edit_json(r / "results/lens/smollm2-1.7b/lens_meta.json",
                          lambda d: d.__setitem__("splits_file_sha256", "0" * 64)), "another data/splits.csv"),
    (lambda r: _edit_json(r / "results/lens/smollm2-1.7b/lens_meta.json",
                          lambda d: d.__setitem__("num_layers", 30)), "layers"),
    (lambda r: _edit_csv(r / "results/main_table/main_table.csv",
                         lambda f: f.loc.__setitem__((0, "n"), 2999)), "held-out rows evaluate"),
    (lambda r: _edit_csv(r / "results/main_table/main_table.csv",
                         lambda f: f.loc.__setitem__((f["model"] == "smollm2", "n_wrong"), 2000)), "wrong count"),
    (lambda r: _edit_json(r / "results/main_table/main_table_meta.json",
                          lambda d: d["counts"]["qwen"].__setitem__("missing", 3)), "does not cover"),
    (lambda r: _edit_json(r / "results/main_table/main_table_meta.json",
                          lambda d: d.__setitem__("git_commit", "0" * 40)), "main table was made at"),
    (lambda r: _edit_json(r / "results/main_table/main_table_meta.json",
                          lambda d: d["runs"]["smollm2"].__setitem__("model_revision", "f" * 40)), "detector is for revision"),
    (lambda r: _edit_csv(r / "results/precision/precision_full.csv",
                         lambda f: f.loc.__setitem__((0, "n_correct"), 976)), "precision table"),
    (lambda r: _edit_csv(r / "results/precision/precision_full.csv",
                         lambda f: f.loc.__setitem__((0, "auroc"), 0.8353)), "fp16 AUROC differs from the main table"),
    (lambda r: (r / "results/main_table/main_table_meta.json").unlink(), "no main_table_meta.json"),
    (lambda r: _edit_csv(r / "results/main_table/main_table.csv",
                         lambda f: f.loc.__setitem__((f["method"] == "confidence", "auroc"), 0.81)),
     "qwen confidence auroc differs from its meta"),
    (lambda r: _edit_csv(r / "results/main_table/main_table.csv",
                         lambda f: f.loc.__setitem__((f["model"] == "qwen", "selected_feature_set"), "d")),
     "qwen feature_set differs from its meta"),
    (lambda r: _edit_main_table(r, "smollm2", "held-out", "selected", "auroc", 0.8), "smollm2 selected auroc differs"),
    (lambda r: _edit_main_table(r, "qwen", "held-out", "d", "auroc_low", 0.5), "qwen d auroc_low differs"),
    (lambda r: _edit_main_table(r, "qwen", "held-out", "selected", "gap_to_reference", 0.2),
     "qwen selected gap_to_reference differs"),
    (lambda r: _edit_main_table(r, "smollm2", "held-out", "selected", "gap_high", 0.2), "smollm2 selected gap_high differs"),
    (lambda r: _edit_main_table(r, "qwen", "semantic-entropy subset", "semantic_entropy", "auroc", 0.99),
     "subset semantic_entropy auroc differs"),
    (lambda r: _edit_main_table(r, "qwen", "semantic-entropy subset", "selected", "n", 400), "subset selected n differs"),
    (lambda r: _edit_main_table(r, "qwen", "held-out", "selected", "gap_low", None), "qwen selected gap_low differs"),
    (lambda r: (r / "results/precision/precision_meta.json").unlink(), "no precision_meta.json"),
    (lambda r: _edit_json(r / "results/precision/precision_meta.json",
                          lambda d: d["source_file_sha256"].__setitem__("frozen/qwen25-1.5b/frozen_config.yaml", "0" * 64)),
     "different frozen detectors"),
    (lambda r: _edit_output_table(r, "output_baseline", "selected", "auroc", 0.84), "natural questions selected row differs"),
    (lambda r: _edit_output_table(r, "output_baseline", "confidence", "auroc_high", 0.9), "confidence row differs"),
    (lambda r: _edit_output_table(r, "output_baseline", "logprob", "n", 2999), "held-out logprob row differs"),
    (lambda r: _edit_output_table(r, "output_baseline", "selected", "gap_to_output", 0.011), "selected gap_to_output does not fit"),
    (lambda r: _edit_output_table(r, "output_baseline", "output", "detector_gap_low", 0.5), "output gap_to_detector does not fit"),
    (lambda r: _edit_output_table(r, "same_length", "selected", "gap_to_confidence", 0.01), "same-length table's .* does not fit"),
    (lambda r: _edit_csv(r / "results/output_baseline/output_precision.csv",
                         lambda f: f.loc.__setitem__((f["questions"] == "all", "auroc"), 0.8)), "all int4 detector row differs"),
    (lambda r: _edit_csv(r / "results/output_baseline/output_precision.csv",
                         lambda f: f.loc.__setitem__((f["precision"] == "int8", "auroc_delta"), 0.0)),
     "matched int8 detector row differs"),
    (lambda r: _edit_json(r / "results/output_baseline/output_baseline_meta.json",
                          lambda d: d["models"].pop("smollm2")), "another frozen smollm2 detector"),
    (lambda r: _edit_json(r / "results/output_baseline/output_baseline_meta.json",
                          lambda d: d["models"]["qwen"]["source_file_sha256"].__setitem__("frozen_config.yaml", "0" * 64)),
     "another frozen qwen detector"),
    (lambda r: (r / "results/output_baseline/same_length.csv").unlink(), "has no same_length.csv"),
])
def test_disagreeing_sources_are_refused(full_root, change, message):
    change(full_root)
    with pytest.raises(ValueError, match=message):
        paper_numbers(full_root)


def test_the_output_baseline_numbers_wait_for_its_table(full_root):
    full = paper_numbers(full_root)
    shutil.rmtree(full_root / "results/output_baseline")
    waiting = paper_numbers(full_root)
    assert set(waiting) == set(full)
    assert waiting["QwenOutAUROC"].startswith(r"\pending{") and waiting["QwenSelAUROC"] == "0.835"
    # the aurc of every method waits too, even where the main table has one
    for name in ("QwenConfAURC", "QwenSelAURC", "SmolNQOutAURC"):
        assert waiting[name].startswith(r"\pending{")


def test_config_revision_change_after_collect_is_refused(full_root):
    path = full_root / "configs/smollm2_fp16_test.yaml"
    config = yaml.safe_load(path.read_text())
    config["model"]["revision"] = "f" * 40
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="different revisions"):
        paper_numbers(full_root)


def test_empty_value_in_run_summary_is_refused(full_root):
    _edit_csv(full_root / SUMMARY, lambda f: f.__setitem__("torch", f["torch"].where(f.index != 3)))
    with pytest.raises(ValueError, match="empty values in \\['torch'\\]"):
        paper_numbers(full_root)


def test_subset_rows_on_different_questions_are_refused(full_root):
    _edit_main_table(full_root, "qwen", "semantic-entropy subset", "semantic_entropy", "n", 499)

    # the table and its meta agree, so only the two methods' questions differ
    def edit(data):
        for row in data["bootstrap"]["qwen semantic-entropy subset"]["estimates"]:
            if row["method"] == "semantic_entropy":
                row["n"] = 499
    _edit_json(full_root / "results/main_table/main_table_meta.json", edit)
    with pytest.raises(ValueError, match="same questions"):
        paper_numbers(full_root)


def test_selected_row_without_a_feature_set_is_refused(full_root):
    def edit(f):
        f.loc[(f["model"] == "qwen") & (f["method"] == "selected"), "selected_feature_set"] = None
    _edit_csv(full_root / "results/main_table/main_table.csv", edit)
    with pytest.raises(ValueError, match="no variant or feature set"):
        paper_numbers(full_root)


def test_audit_labels_that_do_not_add_up_are_refused(root):
    labels = ["clear_error"] * 6 + ["paraphrase"] * 3 + ["ambiguous"]
    _audit_files(root, labels)
    _edit_json(root / "data/audit_summary.json", lambda d: d.__setitem__("n", 11))
    with pytest.raises(ValueError, match="add up"):
        paper_numbers(root)


def test_audit_csv_that_differs_from_its_summary_is_refused(root):
    labels = ["clear_error"] * 6 + ["paraphrase"] * 3 + ["ambiguous"]
    _audit_files(root, labels)
    _edit_csv(root / "data/audit.csv", lambda f: f.loc.__setitem__((0, "label"), "paraphrase"))
    with pytest.raises(ValueError, match="do not match audit_summary.json"):
        paper_numbers(root)


# --- collect, end to end ----------------------------------------------------------------

def _fake_outputs(tmp: Path) -> Path:
    """A ddk-outputs folder with the six paper runs at full size, plus the main table and lens metas."""
    outputs = tmp / "ddk-outputs"
    splits_csv = ROOT / "data/splits.csv"
    splits = pd.read_csv(splits_csv, dtype={"question_id": str})
    for run_id in paper.paper_run_ids():
        config = yaml.safe_load(paper._config_for(run_id, ROOT / "configs").read_text())
        ids = splits.loc[splits["split"] == config["data"]["split"], "question_id"].tolist()
        model = config["model"]
        run = _fake_run(outputs, run_id, ids[:3], splits_csv, model_name=model["name"],
                        model_revision=model["revision"], tokenizer_revision=model["revision"], n_questions=len(ids))
        n = len(ids)
        pd.DataFrame({
            "run_id": run_id, "model_revision": model["revision"], "precision": "fp16",
            "question_id": ids,
            "answer_token_start": [0] * n,
            "answer_token_end": [2] * n,
            "first_content_token_idx": pd.array([0] * n, dtype="Int64"),
            "correct_strict": [int(i % 3 == 0) for i in range(n)],
            "correct_lenient": [int(i % 3 == 0) for i in range(n)],
            "trace_status": ["ok"] * n,
        }).to_parquet(run / "answers.parquet", index=False)
    for rel in ("main_table/main_table.csv", "main_table/main_table_meta.json",
                "lens/qwen25-1.5b/lens_meta.json", "lens/smollm2-1.7b/lens_meta.json"):
        (outputs / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / "results" / rel, outputs / rel)
    return outputs


def test_collect_copies_and_summarizes_every_paper_run(tmp_path):
    outputs, results = _fake_outputs(tmp_path), tmp_path / "results"
    written = collect(outputs, results, ROOT / "data/splits.csv", ROOT / "configs")
    assert {p.relative_to(results).as_posix() for p in written} == {
        "main_table/main_table.csv", "main_table/main_table_meta.json",
        "lens/qwen25-1.5b/lens_meta.json", "lens/smollm2-1.7b/lens_meta.json",
        "fp16_runs/run_summary.csv", *(f"fp16_runs/{r}/manifest.json" for r in paper.paper_run_ids())}
    for rel in ("main_table/main_table.csv", "fp16_runs/smollm2-1.7b_fp16_val/manifest.json"):
        source = outputs / (rel if rel.startswith("main") else "outputs/" + rel.split("/", 1)[1])
        assert (results / rel).read_bytes() == source.read_bytes()
    summary = pd.read_csv(results / "fp16_runs/run_summary.csv")
    assert summary["run_id"].tolist() == paper.paper_run_ids()
    assert summary["n_answers"].tolist() == [1000, 1000, 3000] * 2
    assert summary["n_correct_strict"].tolist() == [334, 334, 1000] * 2
    assert summary["model_revision"].str[:7].tolist() == ["989aa79"] * 3 + ["31b70e2"] * 3
    assert not summary.isna().any().any()


def test_collect_writes_nothing_when_one_run_does_not_match(tmp_path):
    outputs, results = _fake_outputs(tmp_path), tmp_path / "results"
    answers = outputs / "outputs/smollm2-1.7b_fp16_test/answers.parquet"
    frame = pd.read_parquet(answers)
    frame.iloc[::-1].to_parquet(answers, index=False)  # same questions, wrong order
    with pytest.raises(ValueError, match="smollm2-1.7b_fp16_test: question ids"):
        collect(outputs, results, ROOT / "data/splits.csv", ROOT / "configs")
    assert not results.exists()


# --- the blind audit check ----------------------------------------------------------------

def _blind_files(root: Path, blind: dict[str, str], first_pass: list[str] | None = None) -> None:
    """the 10-row audit of _audit_files, the first pass optionally different, and a blind check of some rows"""
    labels = ["clear_error"] * 6 + ["paraphrase"] * 3 + ["ambiguous"]
    _audit_files(root, labels)
    if first_pass is not None:
        _edit_csv(root / "data/audit.csv", lambda f: f.__setitem__("first_pass_label", first_pass))
    _edit_csv(root / "data/audit.csv", lambda f: f.__setitem__("model", ["qwen2.5-1.5b"] * 10))
    pd.DataFrame({"audit_id": list(blind), "model": "qwen2.5-1.5b", "label": list(blind.values()),
                  "reason": "r"}).to_csv(root / "data/audit_blind_check.csv", index=False)


def test_blind_check_against_each_pass(root):
    # final labels: a000-a005 clear_error, a006-a008 paraphrase, a009 ambiguous.
    # The first pass called a006 ambiguous and a009 clear_error, so two labels were settled differently.
    first_pass = ["clear_error"] * 6 + ["ambiguous", "paraphrase", "paraphrase", "clear_error"]
    _blind_files(root, {"a000": "clear_error", "a006": "paraphrase", "a009": " Ambiguous"}, first_pass)
    # the second pass says paraphrase for a000 and gives the final labels elsewhere
    second = {"a000": "paraphrase", "a006": "paraphrase", "a009": "ambiguous"}
    _edit_csv(root / "data/audit_second_pass.csv",
              lambda f: f.__setitem__("label", [second.get(i, l) for i, l in zip(f["audit_id"], f["label"])]))
    n = paper_numbers(root)
    assert n["BlindN"] == "3"
    assert n["BlindAgreeFirst"] == "1"  # a000 only
    assert n["BlindAgreeSecond"] == "2"  # a006 and a009, labels read case and space insensitively
    assert n["AuditRelabeled"] == "2"
    assert n["BlindOutvoted"] == "0"  # every blind label is the final one


def test_a_blind_label_the_passes_outvoted_is_counted(root):
    _blind_files(root, {"a001": "paraphrase", "a002": "clear_error"})
    n = paper_numbers(root)
    assert n["BlindOutvoted"] == "1" and n["BlindAgreeFirst"] == "1" and n["AuditRelabeled"] == "0"


def test_blind_check_waits_for_its_file(root):
    _audit_files(root, ["clear_error"] * 6 + ["paraphrase"] * 3 + ["ambiguous"])
    n = paper_numbers(root)
    assert n["BlindN"].startswith(r"\pending{") and n["AuditRelabeled"].startswith(r"\pending{")


@pytest.mark.parametrize("blind, message", [
    ({"a099": "paraphrase"}, "not in the audit"),
    ({"a001": "paraphrse"}, "no valid label"),
    ({"a001": ""}, "no valid label"),
])
def test_bad_blind_check_is_refused(root, blind, message):
    _blind_files(root, blind)
    with pytest.raises(ValueError, match=message):
        paper_numbers(root)


def test_blind_check_with_a_repeated_row_is_refused(root):
    _blind_files(root, {"a001": "clear_error", "a002": "clear_error"})
    _edit_csv(root / "data/audit_blind_check.csv", lambda f: f.__setitem__("audit_id", ["a001", "a001"]))
    with pytest.raises(ValueError, match="twice"):
        paper_numbers(root)


def test_blind_check_naming_another_model_is_refused(root):
    _blind_files(root, {"a001": "clear_error"})
    _edit_csv(root / "data/audit_blind_check.csv", lambda f: f.__setitem__("model", ["smollm2-1.7b"]))
    with pytest.raises(ValueError, match="another model"):
        paper_numbers(root)


def test_empty_blind_check_is_refused(root):
    _blind_files(root, {"a001": "clear_error"})
    (root / "data/audit_blind_check.csv").write_text("audit_id,model,label,reason\n")
    with pytest.raises(ValueError, match="no rows"):
        paper_numbers(root)


# --- the Natural Questions transfer -------------------------------------------------------------

TRANSFER_CSV = "results/transfer/transfer.csv"


def _transfer_row(f: pd.DataFrame, model: str, method: str, label: str = "correct_strict"):
    return (f["model"] == model) & (f["method"] == method) & (f["label"] == label)


def test_transfer_numbers_wait_for_the_table(full_root):
    (full_root / TRANSFER_CSV).unlink()
    n = paper_numbers(full_root)
    assert n["NumNQ"].startswith(r"\pending{") and n["SmolNQSelGapHigh"].startswith(r"\pending{")


def test_transfer_reads_strict_rows_only(full_root):
    # a lenient row with other values must not change the numbers
    _edit_csv(full_root / TRANSFER_CSV,
              lambda f: f.loc.__setitem__((_transfer_row(f, "qwen", "selected", "correct_lenient"), "nq_gain"), 0.5))
    assert paper_numbers(full_root)["QwenNQSelGap"] == "+0.041"


@pytest.mark.parametrize("edit, message", [
    (lambda f: f.loc.__setitem__((_transfer_row(f, "qwen", "selected"), "nq_gain_low"), 0.05), "outside its interval"),
    (lambda f: f.loc.__setitem__((_transfer_row(f, "smollm2", "selected"), "nq_gain_high"), None), "empty values"),
    (lambda f: f.loc.__setitem__((_transfer_row(f, "qwen", "logprob"), "nq_accuracy"), 0.2), "count or accuracy"),
    (lambda f: f.loc.__setitem__((f["model"] == "smollm2", "nq_n"), 3605), "count differs from its meta"),
    (lambda f: f.loc.__setitem__((_transfer_row(f, "qwen", "selected"), "trivia_auroc"), 0.9), "differs from the main table"),
    (lambda f: f.loc.__setitem__((_transfer_row(f, "smollm2", "selected"), "trivia_gain"), 0.03), "gain differs"),
    (lambda f: f.loc.__setitem__((_transfer_row(f, "qwen", "selected"), "method"), "other"), "found 0"),
    # inside its interval, so only the AUROCs of the same table show it is wrong
    (lambda f: f.loc.__setitem__((_transfer_row(f, "qwen", "selected"), "nq_gain"), 0.055), "not its AUROC minus"),
    (lambda f: f.loc.__setitem__((_transfer_row(f, "qwen", "selected"), "trivia_auroc"), None), "differs from the main table"),
    (lambda f: f.loc.__setitem__((_transfer_row(f, "smollm2", "confidence"), "trivia_low"), 0.7), "differs from the main table"),
    (lambda f: f.loc.__setitem__((_transfer_row(f, "qwen", "selected"), "trivia_gain_high"), None), "gain differs"),
])
def test_bad_transfer_table_is_refused(full_root, edit, message):
    _edit_csv(full_root / TRANSFER_CSV, edit)
    with pytest.raises(ValueError, match=message):
        paper_numbers(full_root)


def test_transfer_table_without_its_meta_is_refused(full_root):
    (full_root / "results/transfer/transfer_meta.json").unlink()
    with pytest.raises(ValueError, match="no transfer_meta.json"):
        paper_numbers(full_root)


def test_transfer_meta_with_missing_questions_is_refused(full_root):
    _edit_json(full_root / "results/transfer/transfer_meta.json",
               lambda d: d["counts"]["nq"]["qwen"].__setitem__("missing", 4))
    with pytest.raises(ValueError, match="count differs from its meta"):
        paper_numbers(full_root)


def test_models_scored_on_different_natural_questions_counts_are_refused(full_root):
    # without the output baseline, whose own check would see the count first
    shutil.rmtree(full_root / "results/output_baseline")
    _edit_csv(full_root / TRANSFER_CSV, lambda f: f.loc.__setitem__((f["model"] == "smollm2", "nq_n"), 3605))
    _edit_json(full_root / "results/transfer/transfer_meta.json",
               lambda d: d["counts"]["nq"]["smollm2"].__setitem__("evaluated", 3605))
    with pytest.raises(ValueError, match="different Natural Questions counts"):
        paper_numbers(full_root)


def test_blind_rows_missing_from_the_second_pass_are_refused(root):
    _blind_files(root, {"a001": "clear_error"})
    # without the summary, whose own check would see the passes differ first
    (root / "data/audit_summary.json").unlink()
    _edit_csv(root / "data/audit_second_pass.csv", lambda f: f.drop(f.index[f["audit_id"] == "a001"], inplace=True))
    with pytest.raises(ValueError, match="second audit pass lacks rows"):
        paper_numbers(root)


def test_blind_check_needs_the_first_pass_column(root):
    _blind_files(root, {"a001": "clear_error"})
    (root / "data/audit_summary.json").unlink()
    _edit_csv(root / "data/audit.csv", lambda f: f.drop(columns="first_pass_label", inplace=True))
    with pytest.raises(ValueError, match="which the blind check is compared with"):
        paper_numbers(root)


@pytest.mark.parametrize("name", ["audit_blind_check.csv", "audit.csv"])
def test_blind_check_needs_a_model_on_both_sides(root, name):
    _blind_files(root, {"a001": "clear_error"})
    _edit_csv(root / "data" / name, lambda f: f.drop(columns="model", inplace=True))
    with pytest.raises(ValueError, match="no model column"):
        paper_numbers(root)


# --- the section numbers: other table rows, precision, layer additions, error analysis -----------------

MAIN_META = "results/main_table/main_table_meta.json"
MATCHED = "results/precision/precision_matched.csv"
FULL = "results/precision/precision_full.csv"
OUTPUT = "results/output_baseline/output_baseline.csv"
ERRORS = "results/error_analysis"


def test_section_numbers_wait_for_their_files(full_root):
    shutil.rmtree(full_root / ERRORS)
    n = paper_numbers(full_root)
    assert n["ErrN"].startswith(r"\pending{") and n["ExOverturnEnd"].startswith(r"\pending{")
    assert n["QwenFAUROC"] == "0.556"  # the other blocks still fill


@pytest.mark.parametrize("edit, message", [
    (lambda d: d["bootstrap"]["smollm2"].update(replicates=2000, used=2000), "bootstrapped differently"),
    (lambda d: d["bootstrap"]["qwen"].update(used=990, skipped_single_class=10), "used 990 of 1000"),
])
def test_bootstrap_the_text_cannot_state_is_refused(full_root, edit, message):
    _edit_json(full_root / MAIN_META, edit)
    with pytest.raises(ValueError, match=message):
        paper_numbers(full_root)


@pytest.mark.parametrize("path, edit, message", [
    (MATCHED, lambda f: f.loc.__setitem__((f["precision"] == "fp16", "matched_wrong"), 600), "do not add up"),
    (MATCHED, lambda f: f.loc.__setitem__((f["precision"] == "int8", "matched_n"), 1377), "different matched questions"),
    (FULL, lambda f: f.loc.__setitem__((f["precision"] == "int4", "same_answer_as_fp16_n"), 1400), "does not fit its count"),
    (MATCHED, lambda f: f.loc.__setitem__((f["precision"] == "int4", "matched_correct"), 600), "different matched questions"),
])
def test_inconsistent_precision_tables_are_refused(full_root, path, edit, message):
    _edit_csv(full_root / path, edit)
    with pytest.raises(ValueError, match=message):
        paper_numbers(full_root)


def _layer_addition(f: pd.DataFrame, **where) -> pd.Series:
    rows = f["method"].isin(["output_plus_entropy", "output_plus_scalars", "output_plus_all_layers"])
    for column, value in where.items():
        rows &= f[column] == value
    return rows


def _layer_numbers(root: Path) -> dict[str, str]:
    # called directly, since the output baseline's own checks see an edited gap before this block does
    return paper._layer_addition_numbers(paper.Sources(root))


def test_layer_additions_count_clear_gains_and_losses(full_root):
    def edit(f):
        hit = _layer_addition(f, model="smollm2", evaluated_on="held-out", label="correct_strict", l2_rule="fixed",
                              method="output_plus_entropy")
        f.loc[hit, ["gap_to_output", "output_gap_low", "output_gap_high"]] = [0.02, 0.01, 0.03]
    _edit_csv(full_root / OUTPUT, edit)
    n = _layer_numbers(full_root)
    assert (n["LayerAddN"], n["LayerAddGains"], n["LayerAddLosses"]) == ("12", "1", "2")
    assert (n["LayerAddAllN"], n["LayerAddAllGains"]) == ("48", "3")


@pytest.mark.parametrize("edit, message", [
    (lambda f: f.loc.__setitem__((f.index[_layer_addition(f, evaluated_on="held-out")][0], "output_gap_low"), 0.5), "outside its interval"),
    (lambda f: f.loc.__setitem__((f.index[_layer_addition(f, evaluated_on="held-out")][0], "output_gap_high"), float("nan")), "no gap"),
    # a strict fixed-penalty row is lost
    (lambda f: f.drop(f.index[_layer_addition(f, label="correct_strict", l2_rule="fixed", evaluated_on="held-out")][0], inplace=True),
     "expected 12 strict fixed-penalty layer additions, found 11"),
    # a lenient validation-rule row is lost, which the strict count cannot see
    (lambda f: f.drop(f.index[_layer_addition(f, label="correct_lenient", l2_rule="validation",
                                              evaluated_on="natural questions")][0], inplace=True),
     "expected 48 layer additions over every grade and penalty rule, found 47"),
])
def test_inconsistent_layer_additions_are_refused(full_root, edit, message):
    _edit_csv(full_root / OUTPUT, edit)
    with pytest.raises(ValueError, match=message):
        _layer_numbers(full_root)


def test_repeated_layer_addition_is_refused(full_root):
    path = full_root / OUTPUT
    table = pd.read_csv(path)
    pd.concat([table, table[_layer_addition(table, evaluated_on="held-out")].head(1)]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="appears twice"):
        _layer_numbers(full_root)


def test_missing_main_table_row_is_refused(full_root):
    path = full_root / "results/main_table/main_table.csv"
    table = pd.read_csv(path)
    table[~((table["model"] == "qwen") & (table["method"] == "f"))].to_csv(path, index=False)
    with pytest.raises(ValueError, match="expected one held-out qwen f row, found 0"):
        paper._more_table_numbers(paper.Sources(full_root))


# a fresh run writes pending rows without notes, and a status may name no person at all
@pytest.mark.parametrize("status, note", [
    ("ai_checked_twice_human_pending", None), ("ai_checked_twice", None), ("pending", ""),
])
def test_the_review_numbers_wait_for_a_person(full_root, status, note):
    def edit(frame):
        frame.loc[3, "review_status"] = status
        if note is not None:
            frame.loc[3, "review_note"] = note
    _edit_csv(full_root / ERRORS / "reviewed_errors.csv", edit)
    numbers = paper_numbers(full_root)
    assert numbers["ErrReviewHumanPending"] == "1" and numbers["ExOverturnAgain"] == "27"
    for name in ("ErrReviewLowN", "ErrReviewHighN", "ErrReviewHighArtifacts", "ErrReviewLowRiskMin",
                 "ErrReviewHighRiskMax"):
        assert numbers[name].startswith(r"\pending{")


def test_the_review_percentiles_round_outward(full_root):
    # 91.37 would round up past the true lowest value, and 17.61 down past the true highest
    def edit(frame):
        frame.loc[frame["quartile"] == 1, "risk_percentile"] = 0.95
        frame.loc[0, "risk_percentile"] = 0.9137
        frame.loc[frame["quartile"] == 4, "risk_percentile"] = 0.05
        top = frame.index[frame["quartile"] == 4][0]
        frame.loc[top, "risk_percentile"] = 0.1761
    _edit_csv(full_root / ERRORS / "reviewed_errors.csv", edit)
    numbers = paper_numbers(full_root)
    assert numbers["ErrReviewLowRiskMin"] == "91.3" and numbers["ErrReviewHighRiskMax"] == "17.7"
    assert paper.bound(17.599999999999998, "ROUND_CEILING") == "17.6" and paper.bound(-0.04, "ROUND_FLOOR") == "-0.1"
    # float noise just above or below a round value must not move the bound
    assert paper.bound(100 * 0.07, "ROUND_CEILING") == "7.0" and paper.bound(100 * 0.29, "ROUND_FLOOR") == "29.0"


def test_error_numbers_wait_for_the_main_table(full_root):
    (full_root / MAIN_META).unlink()
    assert paper._error_numbers(paper.Sources(full_root))["ErrN"].startswith(r"\pending{")


@pytest.mark.parametrize("name, edit, message", [
    ("error_quartiles.csv", lambda f: f.loc.__setitem__(0, f.loc[0].replace(507, 500)), "four quartiles"),
    ("error_quartiles.csv", lambda f: f.loc.__setitem__((0, "confidence_min"), 0.9), "not in order"),
    ("example_cases.csv", lambda f: f.loc.__setitem__((f["example"] == "early_convergence", "d"), 0.1), "whole layer"),
    ("example_cases.csv", lambda f: f.loc.__setitem__((f["example"] == "late_convergence", "example"), "other"), "missing"),
    ("example_cases.csv", lambda f: f.loc.__setitem__((f["example"] == "overturned_run", "answer_run_end"), 40),
     "within the 28 layers"),
    ("example_cases.csv", lambda f: f.loc.__setitem__((f["example"] == "overturned_run", "answer_run_start"),
                                                      float("nan")), "within the 28 layers"),
    # quartiles that overlap, though each bound on its own still rises
    ("error_quartiles.csv", lambda f: f.loc.__setitem__((0, "confidence_max"), 0.6), "not in order"),
    ("reviewed_errors.csv", lambda f: f.loc.__setitem__((1, "question_id"), f.loc[0, "question_id"]), "reviewed cases"),
    # row 0 is one of the least confident, which the text calls clear errors
    ("reviewed_errors.csv", lambda f: f.loc.__setitem__((0, "review_note"), "Likely strict-grading artifact: x"),
     "not a clear error"),
    ("reviewed_errors.csv", lambda f: f.loc.__setitem__((0, "review_note"), "Unsure: x"), "unknown kind"),
    ("reviewed_errors.csv", lambda f: f.loc.__setitem__((0, "quartile"), 2), "lowest and the highest"),
    # the accepted answer must top its run and one later layer, nothing more or less
    ("example_trajectories.csv", lambda f: f.loc.__setitem__(
        ((f["example"] == "overturned_run") & (f["layer"] == 27), "top_token"), "May"), "one later layer"),
    ("example_trajectories.csv", lambda f: f.loc.__setitem__(
        ((f["example"] == "overturned_run") & (f["layer"] == 10), "top_token"), "June"), "one later layer"),
    ("example_trajectories.csv", lambda f: f.loc.__setitem__(
        ((f["example"] == "overturned_run") & (f["layer"] == 23), "top_token"), "May"), "one later layer"),
    # the one other layer comes before the run, or right after it where it would lengthen the run
    ("example_trajectories.csv", lambda f: _move_june(f, 27, 10), "one later layer"),
    ("example_trajectories.csv", lambda f: _move_june(f, 27, 26), "one later layer"),
])
def test_inconsistent_error_analysis_is_refused(full_root, name, edit, message):
    _edit_csv(full_root / ERRORS / name, edit)
    with pytest.raises(ValueError, match=message):
        paper_numbers(full_root)


@pytest.mark.parametrize("edit, message", [
    (lambda d: d.__setitem__("feature_set", "trilens"), "another detector"),
    (lambda d: d.__setitem__("n_wrong_total", 2000), "the main table has"),
    (lambda d: d.__setitem__("grading", "correct_lenient"), "strict grade"),
    (lambda d: d.__setitem__("model", "SmolLM2-1.7B-Instruct"), "Qwen test answers"),
    (lambda d: d.__setitem__("n_wrong_eligible", 1995), "only 1995 of 2025"),
])
def test_error_analysis_of_other_answers_is_refused(full_root, edit, message):
    _edit_json(full_root / ERRORS / "error_analysis_meta.json", edit)
    with pytest.raises(ValueError, match=message):
        paper_numbers(full_root)


LENGTHS = "results/output_baseline/by_length.csv"
LENGTH_NAMES = ("LenLongTokens", "QwenLenShortN", "QwenLenLongN", "QwenLenShortAcc", "QwenLenLongAcc",
                "QwenLenShortConf", "QwenLenLongConf")
LONG = ["4", "5", "6", "7", "8+"]


def _rows(frame, model, where, tokens=None):
    """the length rows of one model and question set, or of some of its lengths"""
    rows = (frame["model"] == model) & (frame["evaluated_on"] == where)
    if tokens is not None:
        rows &= frame["tokens"].isin(tokens)
    return rows


def _move_right_answers(frame, model, where, away, to):
    """every right answer of one length moves to another, so the total stays the output baseline's"""
    source = _rows(frame, model, where, [away])
    target = _rows(frame, model, where, [to])
    moved = (frame.loc[source, "n"] * frame.loc[source, "share_correct_strict"]).round().sum()
    frame.loc[source, "share_correct_strict"] = 0.0
    right = frame.loc[target, "n"] * frame.loc[target, "share_correct_strict"] + moved
    frame.loc[target, "share_correct_strict"] = right / frame.loc[target, "n"]


def _swap_grades(frame):
    """the strict and lenient shares trade places"""
    strict = frame["share_correct_strict"].copy()
    frame["share_correct_strict"] = frame["share_correct_lenient"]
    frame["share_correct_lenient"] = strict


def test_the_length_numbers_pool_every_long_answer(full_root):
    numbers = paper_numbers(full_root)
    # the 4-token row alone is 23.9% right, so 20.5% means the longer rows are pooled in
    assert numbers["LenLongTokens"] == "4"
    assert numbers["QwenLenShortN"] == "391" and numbers["QwenLenLongN"] == "865"
    assert numbers["QwenLenShortAcc"] == r"51.2\%" and numbers["QwenLenLongAcc"] == r"20.5\%"
    assert numbers["QwenLenShortConf"] == "0.65" and numbers["QwenLenLongConf"] == "0.73"


def test_the_length_numbers_use_the_strict_grade(full_root):
    before = paper_numbers(full_root)
    _edit_csv(full_root / LENGTHS, lambda f: f.__setitem__("share_correct_lenient", 0.99))
    after = paper_numbers(full_root)
    for name in LENGTH_NAMES:
        assert after[name] == before[name]


def test_the_length_numbers_wait_for_the_output_baseline(full_root):
    (full_root / OUTPUT).unlink()
    numbers = paper_numbers(full_root)
    for name in LENGTH_NAMES:
        assert numbers[name].startswith(r"\pending{")


def test_an_output_baseline_without_its_length_table_is_refused(full_root):
    (full_root / LENGTHS).unlink()
    with pytest.raises(ValueError, match="has no by_length.csv"):
        paper_numbers(full_root)


@pytest.mark.parametrize("edit, message", [
    # smollm2 on natural questions is checked last, so a check that stops early misses it
    (lambda f: f.drop(f.index[_rows(f, "smollm2", "natural questions")], inplace=True),
     "no answers by length for smollm2 on natural questions"),
    (lambda f: f.loc.__setitem__((_rows(f, "qwen", "held-out", ["3"]), "tokens"), "2"),
     "lists an answer length twice"),
    (lambda f: f.drop(f.index[_rows(f, "smollm2", "held-out", ["1"])], inplace=True), "needs one-token and long"),
    (lambda f: f.drop(f.index[_rows(f, "qwen", "natural questions", LONG)], inplace=True), "needs one-token and long"),
    (lambda f: f.loc.__setitem__((_rows(f, "qwen", "held-out", ["1"]), "n"), 392), "counts 3001 answers"),
    (lambda f: f.loc.__setitem__((_rows(f, "qwen", "held-out", ["5"]), "n"), 0), "a length without answers"),
    (lambda f: f.loc.__setitem__((_rows(f, "smollm2", "held-out", ["2"]), "share_correct_strict"), 1.5),
     "outside 0 to 1"),
    (lambda f: f.loc.__setitem__((_rows(f, "smollm2", "natural questions", ["8+"]), "mean_confidence"),
                                 float("nan")), "outside 0 to 1"),
    # shares that do not give the output baseline's strict count of right answers
    (lambda f: f.loc.__setitem__((_rows(f, "smollm2", "natural questions", ["4"]), "share_correct_strict"), 0.5),
     "right answers, the output baseline"),
    (_swap_grades, "right answers, the output baseline"),
    (lambda f: f.loc.__setitem__((_rows(f, "qwen", "held-out", ["2"]), "share_correct_strict"), 0.3642),
     "not a whole number of answers"),
    # long answers right more often, held with less confidence, or as confident once printed
    (lambda f: _move_right_answers(f, "smollm2", "natural questions", "1", "4"), "not right less often"),
    (lambda f: f.loc.__setitem__((_rows(f, "qwen", "natural questions", LONG), "mean_confidence"), 0.4),
     "not right less often"),
    (lambda f: f.loc.__setitem__((_rows(f, "qwen", "held-out", LONG), "mean_confidence"), 0.649),
     "not right less often"),
])
def test_a_length_table_the_text_cannot_use_is_refused(full_root, edit, message):
    _edit_csv(full_root / LENGTHS, edit)
    with pytest.raises(ValueError, match=message):
        paper_numbers(full_root)
