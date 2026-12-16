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
from ddk.paper_numbers import cohen_kappa, collect, count, dec, latex_text, paper_numbers, pct, render, signed, summarize_run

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
    assert signed(0.0307) == "+0.031" and signed(-0.007) == "$-$0.007"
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
    assert cohen_kappa(list("aaa"), list("aaa")) == 1.0  # one label only: chance is 1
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
    for name in ("QwenSelAUROC", "SmolAccTest", "QwenLayers", "MatchedN", "AuditN", "AuditPassKappa"):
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
    pd.DataFrame({"audit_id": ids, "label": labels}).to_csv(root / "data/audit.csv", index=False)
    pd.DataFrame({"audit_id": ids[::-1], "label": second_labels[::-1]}).to_csv(
        root / "data/audit_second_pass.csv", index=False)
    share = {"k": 5, "n": 50, "rate": 0.1, "wilson95": [0.0435, 0.2136]}
    summary = {
        "n": 100,
        "labels": {"clear_error": 84, "paraphrase": 10, "ambiguous": 6},
        "per_model": {"qwen2.5-1.5b": {"paraphrase_share": {**share, "k": qwen_k}},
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
    assert n["AuditClearErrors"] == "84" and n["AuditParaphrases"] == "10" and n["AuditAmbiguous"] == "6"
    assert n["AuditParaphraseShare"] == r"10\%" and n["AuditParaphraseLow"] == r"4\%" and n["AuditParaphraseHigh"] == r"21\%"
    assert n["AuditParaphrasePerModel"] == "5 of 50" and n["AuditPerStratum"] == "25"
    assert n["AuditPassAgree"] == "9"
    assert n["AuditPassKappa"] == dec(cohen_kappa(labels, second), 2)


def test_audit_share_that_differs_by_model_is_not_reported_as_one(root):
    labels = ["clear_error"] * 6 + ["paraphrase"] * 3 + ["ambiguous"]
    _audit_files(root, labels, qwen_k=6)
    n = paper_numbers(root)
    assert n["AuditParaphraseShare"].startswith(r"\pending{audit shares differ")


def test_audit_passes_over_different_rows_are_refused(root):
    labels = ["clear_error"] * 6 + ["paraphrase"] * 3 + ["ambiguous"]
    _audit_files(root, labels)
    second = pd.read_csv(root / "data/audit_second_pass.csv")
    second.iloc[1:].to_csv(root / "data/audit_second_pass.csv", index=False)
    with pytest.raises(ValueError, match="different rows"):
        paper_numbers(root)


# --- collect -----------------------------------------------------------------

def _fake_run(outputs: Path, run_id: str, ids: list[str], splits_csv: Path, **manifest_overrides) -> Path:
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
        "grader_version": "v2", "prompt_version": "v1",
    }
    manifest.update(manifest_overrides)
    (run / "manifest.json").write_text(json.dumps(manifest))
    (run / "alignment_check.json").write_text(json.dumps(
        {"lens_vs_model_max_abs_logit_diff": 0.0156, "max_gen_logprob_diff": 0.05}))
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

def test_repo_results_give_every_number_but_the_audit():
    """With results/ in git only the audit may wait, since its summary is still on amaan/audit."""
    numbers = paper_numbers(ROOT)
    waiting = sorted(n for n, v in numbers.items() if v.startswith("\\pending{"))
    assert all(n.startswith("Audit") for n in waiting), waiting
    if all((ROOT / "data" / f).exists() for f in ("audit_summary.json", "audit_second_pass.csv")):
        assert waiting == []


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
