"""one frozen detector on two question sets: the dataset choice, the checks and the table"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ddk.config import DataConfig
from ddk.data import nq_open, questions, splits
from ddk.feature_run import FEATURE_SCHEMA_VERSION
from ddk.features import VARIANTS
from ddk.main_table import write_main_table
from ddk.metrics import auroc
from ddk.run import sha256_file
from ddk.scorer import load_frozen
from ddk.selection import select_and_freeze
from ddk.transfer import compare_model, interval, model_scores, read_table, resampled_aurocs, write_transfer
from table_fixtures import synthetic_table

ROOT = Path(__file__).resolve().parents[1]


def write_features(folder, split, seed, revision, count=150, **source_changes):
    """feature files as ddk.feature_run writes them, from synthetic records"""
    folder.mkdir(parents=True)
    synthetic_table(split, count, seed=seed, variants=VARIANTS).to_parquet(folder / "features.parquet", index=False)
    source = {"run_id": folder.name, "model_name": "tiny", "model_revision": "0" * 40, "lens": "tuned",
              "lens_sha256": "a" * 64, "precision": "fp16", "cache_schema_version": 1, "dataset_revision": revision}
    source.update(source_changes)
    meta = {"feature_schema_version": FEATURE_SCHEMA_VERSION, "num_layers": 3, "source": source}
    (folder / "features_meta.json").write_text(json.dumps(meta))
    return folder


def write_questions(path, count=150):
    ids = []
    for index in range(count):
        ids.append(f"test{index:04d}")
    pd.DataFrame({"question_id": ids, "split": "test"}).to_csv(path, index=False)
    return path


@pytest.fixture
def two_tables(tmp_path):
    """the main table folder of each question set, from one frozen detector"""
    trivia = splits.DATASET_REVISION
    fit_dir = write_features(tmp_path / "fit", "fit", 1, trivia)
    val_dir = write_features(tmp_path / "val", "val", 2, trivia)
    select_and_freeze(fit_dir, val_dir, tmp_path / "frozen", seed=4)
    frozen = tmp_path / "frozen" / "frozen_config.yaml"
    listed = write_questions(tmp_path / "questions.csv")
    nq_listed = write_questions(tmp_path / "nq_questions.csv", count=140)
    trivia_features = write_features(tmp_path / "trivia_test", "test", 3, trivia)
    nq_features = write_features(tmp_path / "nq_test", "test", 5, nq_open.DATASET_REVISION, count=140)
    write_main_table({"tiny": (frozen, trivia_features)}, tmp_path / "trivia", replicates=20, splits_csv=listed)
    write_main_table({"tiny": (frozen, nq_features)}, tmp_path / "nq", replicates=20, splits_csv=nq_listed)
    return tmp_path


def test_the_table_holds_each_sets_own_auroc_and_their_difference(two_tables):
    table = write_transfer(two_tables / "trivia", two_tables / "nq", two_tables / "out", replicates=50)
    saved = pd.read_csv(two_tables / "out" / "transfer.csv")
    assert len(saved) == len(table) and set(table["label"]) == {"correct_strict", "correct_lenient"}
    strict = table[table["label"] == "correct_strict"].set_index("method")
    for name, folder in (("trivia", "trivia"), ("nq", "nq")):
        scores, meta = read_table(two_tables / folder)
        expected = auroc(scores["selected"].to_numpy(), scores["correct_strict"].to_numpy())
        assert strict.loc["selected", f"{name}_auroc"] == pytest.approx(expected)
        assert strict.loc["selected", f"{name}_n"] == len(scores)
        # the same point estimate as the main table that main_table.py wrote
        main = pd.read_csv(two_tables / folder / "main_table.csv").set_index("method")
        assert strict.loc["selected", f"{name}_auroc"] == pytest.approx(main.loc["selected", "auroc"])
        assert strict.loc["selected", f"{name}_gain"] == pytest.approx(main.loc["selected", "gap_to_reference"])
    selected = strict.loc["selected"]
    assert selected["change"] == pytest.approx(selected["nq_auroc"] - selected["trivia_auroc"])
    assert selected["change_low"] <= selected["change"] <= selected["change_high"]
    # confidence has no gain over itself
    assert np.isnan(strict.loc["confidence", "nq_gain"])


def relabel_lenient(folder, every):
    """give some wrong answers lenient credit, so the two labels differ"""
    path = folder / "heldout_scores.parquet"
    scores = pd.read_parquet(path)
    wrong = scores.index[scores["correct_strict"] == 0][::every]
    scores.loc[wrong, "correct_lenient"] = 1
    scores.to_parquet(path, index=False)
    return scores


def test_lenient_rows_use_the_lenient_labels(two_tables):
    expected = {"trivia": relabel_lenient(two_tables / "trivia", 3), "nq": relabel_lenient(two_tables / "nq", 4)}
    table = write_transfer(two_tables / "trivia", two_tables / "nq", two_tables / "out", replicates=5)
    lenient = table[table["label"] == "correct_lenient"].set_index("method")
    for name, scores in expected.items():
        assert not scores["correct_lenient"].equals(scores["correct_strict"])
        for method in lenient.index:
            value = auroc(scores[method].to_numpy(), scores["correct_lenient"].to_numpy())
            assert lenient.loc[method, f"{name}_auroc"] == pytest.approx(value), (name, method)
        assert lenient.loc["selected", f"{name}_accuracy"] == pytest.approx(scores["correct_lenient"].mean())


def test_the_change_interval_resamples_the_two_sets_apart(two_tables):
    trivia = model_scores(read_table(two_tables / "trivia")[0], "tiny")
    nq = model_scores(read_table(two_tables / "nq")[0], "tiny")
    table = compare_model(trivia, nq, "correct_strict", seed=4, replicates=60, confidence=0.9).set_index("method")
    for method in table.index:
        trivia_draws = resampled_aurocs(trivia, [method], "correct_strict", 60, 4)[method]
        nq_draws = resampled_aurocs(nq, [method], "correct_strict", 60, 4)[method]
        changes = []
        for number in range(60):
            # the next draw of the second set, since both sets start from one seed
            changes.append(nq_draws[(number + 1) % 60] - trivia_draws[number])
        low, high = np.quantile(changes, [0.05, 0.95])
        assert table.loc[method, "change_low"] == pytest.approx(low), method
        assert table.loc[method, "change_high"] == pytest.approx(high), method


def test_each_sets_intervals_equal_its_main_table(two_tables):
    # the fixture's tables were written with 20 replicates
    table = write_transfer(two_tables / "trivia", two_tables / "nq", two_tables / "out", replicates=20)
    strict = table[table["label"] == "correct_strict"].set_index("method")
    for name in ("trivia", "nq"):
        main = pd.read_csv(two_tables / name / "main_table.csv").set_index("method")
        for method in main.index:
            for ours, theirs in (("low", "auroc_low"), ("high", "auroc_high"), ("gain_low", "gap_low"),
                                 ("gain_high", "gap_high")):
                expected = main.loc[method, theirs]
                assert strict.loc[method, f"{name}_{ours}"] == pytest.approx(expected, nan_ok=True), (name, method, ours)


def test_rows_say_which_detector_was_selected(two_tables):
    table = write_transfer(two_tables / "trivia", two_tables / "nq", two_tables / "out", replicates=5)
    frozen = load_frozen(two_tables / "frozen" / "frozen_config.yaml")
    assert set(table["selected_feature_set"]) == {frozen.feature_set} and set(table["variant"]) == {frozen.variant}
    detector = json.loads((two_tables / "out" / "transfer_meta.json").read_text())["detectors"]["tiny"]
    assert detector["feature_set"] == frozen.feature_set and detector["lens_sha256"] == "a" * 64
    assert detector["nq_run"] == {"run_id": "nq_test", "dataset_revision": nq_open.DATASET_REVISION,
                                  "splits_file_sha256": None}


@pytest.mark.parametrize("folder, title", [("nq", "Natural Questions"), ("trivia", "TriviaQA")])
def test_a_table_with_missing_questions_is_refused(two_tables, folder, title):
    path = two_tables / folder / "main_table_meta.json"
    meta = json.loads(path.read_text())
    meta["counts"]["tiny"]["missing"] = 3
    path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match=f"3 {title} questions have no record"):
        write_transfer(two_tables / "trivia", two_tables / "nq", two_tables / "out", replicates=5)


def test_the_meta_names_both_sets_and_hashes_their_files(two_tables):
    write_transfer(two_tables / "trivia", two_tables / "nq", two_tables / "out", replicates=10)
    meta = json.loads((two_tables / "out" / "transfer_meta.json").read_text())
    assert meta["question_sets"] == {"trivia": splits.DATASET, "nq": nq_open.DATASET}
    assert meta["counts"]["nq"]["tiny"]["evaluated"] == 140
    assert meta["bootstrap"]["seeds"] == {"tiny": load_frozen(two_tables / "frozen" / "frozen_config.yaml").seed}
    assert len(meta["source_file_sha256"]["nq_open"]["heldout_scores.parquet"]) == 64


def test_a_rerun_gives_the_same_numbers(two_tables):
    first = write_transfer(two_tables / "trivia", two_tables / "nq", two_tables / "a", replicates=20)
    second = write_transfer(two_tables / "trivia", two_tables / "nq", two_tables / "b", replicates=20)
    pd.testing.assert_frame_equal(first, second)


def change_meta(folder, change):
    path = folder / "main_table_meta.json"
    meta = json.loads(path.read_text())
    change(meta["runs"]["tiny"])
    path.write_text(json.dumps(meta))


@pytest.mark.parametrize("field", ["frozen_config_sha256", "feature_set", "model_revision"])
def test_another_detector_is_refused(two_tables, field):
    change_meta(two_tables / "nq", lambda run: run.update({field: "other"}))
    with pytest.raises(ValueError, match=field):
        write_transfer(two_tables / "trivia", two_tables / "nq", two_tables / "out", replicates=5)


@pytest.mark.parametrize("field,value", [("lens_sha256", "b" * 64), ("precision", "int8"), ("lens_sha256", None)])
def test_another_lens_or_precision_is_refused(two_tables, field, value):
    change_meta(two_tables / "nq", lambda run: run["test_features"].update({field: value}))
    with pytest.raises(ValueError, match=field):
        write_transfer(two_tables / "trivia", two_tables / "nq", two_tables / "out", replicates=5)


def test_the_same_question_set_twice_is_refused(two_tables):
    with pytest.raises(ValueError, match="Natural Questions"):
        write_transfer(two_tables / "trivia", two_tables / "trivia", two_tables / "out", replicates=5)
    with pytest.raises(ValueError, match="TriviaQA"):
        write_transfer(two_tables / "nq", two_tables / "trivia", two_tables / "out", replicates=5)


@pytest.mark.parametrize("replicates,confidence", [(0, 0.95), (10, 1.0)])
def test_bad_bootstrap_settings_are_refused(two_tables, replicates, confidence):
    with pytest.raises(ValueError, match="replicates"):
        write_transfer(two_tables / "trivia", two_tables / "nq", two_tables / "out", replicates, confidence)


def test_a_method_only_the_other_model_has_is_dropped():
    scores = pd.DataFrame({"model": ["a", "b"], "variant": "v", "question_id": ["q1", "q2"], "correct_strict": [0, 1],
                           "confidence": [0.1, 0.2], "entropy_resid": [0.3, np.nan]})
    assert "entropy_resid" in model_scores(scores, "a").columns
    assert "entropy_resid" not in model_scores(scores, "b").columns
    with pytest.raises(ValueError, match="no scores for c"):
        model_scores(scores, "c")


def test_tables_with_different_methods_are_refused():
    trivia = pd.DataFrame({"question_id": ["q1"], "correct_strict": [1], "confidence": [0.1]})
    with pytest.raises(ValueError, match="different methods"):
        compare_model(trivia, trivia.assign(extra=0.5), "correct_strict", 0, 5, 0.95)


def test_draws_with_one_class_give_no_interval():
    scores = pd.DataFrame({"correct_strict": [1, 1, 1], "confidence": [0.1, 0.2, 0.3]})
    draws = resampled_aurocs(scores, ["confidence"], "correct_strict", 4, seed=0)
    assert np.isnan(draws["confidence"]).all()
    assert np.isnan(interval(draws["confidence"], 0.95)).all()


def test_transfer_command(two_tables):
    argv = [sys.executable, str(ROOT / "scripts" / "transfer.py"), "--trivia", str(two_tables / "trivia"),
            "--nq", str(two_tables / "nq"), "--out-dir", str(two_tables / "out"), "--replicates", "10"]
    result = subprocess.run(argv, cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "selected" in result.stdout and (two_tables / "out" / "transfer.csv").exists()


def test_dataset_fields_are_the_pinned_ones():
    assert questions.dataset_fields(DataConfig().dataset)["dataset_revision"] == splits.DATASET_REVISION
    assert questions.dataset_fields(nq_open.DATASET) == {
        "dataset": nq_open.DATASET, "dataset_subset": "nq_open", "dataset_revision": nq_open.DATASET_REVISION}
    with pytest.raises(ValueError, match="unknown dataset"):
        questions.dataset_fields("someone/else")


def test_a_config_with_the_wrong_subset_is_refused():
    with pytest.raises(ValueError, match="subset"):
        questions.load_records(DataConfig(dataset=nq_open.DATASET, split="test"))


def test_records_come_from_the_dataset_the_config_names(monkeypatch):
    rows = [{"question": "q zero", "answer": ["a"]}, {"question": "q one", "answer": ["b"]}] * 2000
    monkeypatch.setattr(nq_open, "load_nq_open", lambda: rows)
    data = DataConfig(dataset=nq_open.DATASET, subset="nq_open", splits_file=str(ROOT / "data" / "nq_open.csv"),
                      split="test")
    records = questions.load_records(data)
    assert len(records) == 3606 and records[1] == {"question_id": "nq_0001", "question": "q one", "aliases": ["b"]}


def test_question_ids_come_from_each_datasets_own_file():
    trivia_file = ROOT / "data" / "splits.csv"
    nq_file = questions.question_file(nq_open.DATASET, trivia_file)
    assert nq_file == ROOT / "data" / "nq_open.csv"
    assert questions.question_ids(nq_open.DATASET, nq_file, "test")[0] == "nq_0000"
    # manifests without a dataset field are TriviaQA runs
    assert questions.question_file(None, trivia_file) == trivia_file
    assert len(questions.question_ids(None, trivia_file, "test")) == 3000


def committed(name):
    return ROOT / "results" / name


def test_the_committed_table_agrees_with_both_committed_main_tables():
    table = pd.read_csv(committed("transfer/transfer.csv"))
    strict = table[table["label"] == "correct_strict"].set_index(["model", "method"])
    columns = {"n": "n", "auroc": "auroc", "low": "auroc_low", "high": "auroc_high", "gain": "gap_to_reference",
               "gain_low": "gap_low", "gain_high": "gap_high"}
    for name, folder in (("trivia", "main_table"), ("nq", "transfer/nq_open")):
        main = pd.read_csv(committed(folder) / "main_table.csv")
        main = main[main["evaluated_on"] == "held-out"].set_index(["model", "method"])
        assert sorted(main.index) == sorted(strict.index)
        for ours, theirs in columns.items():
            expected = main.loc[strict.index, theirs].to_numpy(dtype=float)
            assert strict[f"{name}_{ours}"].to_numpy(dtype=float) == pytest.approx(expected, abs=1e-9, nan_ok=True)


def test_every_committed_row_holds_its_own_change():
    table = pd.read_csv(committed("transfer/transfer.csv"))
    assert len(table) == 48
    change = table["nq_auroc"] - table["trivia_auroc"]
    assert table["change"].to_numpy() == pytest.approx(change.to_numpy(), abs=1e-12)
    assert (table["change_low"] < table["change"]).all() and (table["change"] < table["change_high"]).all()
    for name in ("trivia", "nq"):
        assert (table[f"{name}_low"] < table[f"{name}_auroc"]).all()
        assert (table[f"{name}_auroc"] < table[f"{name}_high"]).all()
        # the lenient rule only adds credit
        accuracy = table.pivot_table(index="model", columns="label", values=f"{name}_accuracy")
        assert (accuracy["correct_lenient"] > accuracy["correct_strict"]).all()


def test_the_committed_run_covers_every_question_with_the_frozen_detectors():
    meta = json.loads(committed("transfer/transfer_meta.json").read_text(encoding="utf-8"))
    listed = len(nq_open.load_question_file(ROOT / "data" / "nq_open.csv"))
    trivia = json.loads(committed("main_table/main_table_meta.json").read_text(encoding="utf-8"))
    for model, detector in meta["detectors"].items():
        assert meta["counts"]["nq"][model] == {"test_questions": listed, "evaluated": listed, "excluded": {}, "missing": 0}
        assert detector["frozen_config_sha256"] == trivia["runs"][model]["frozen_config_sha256"]
        assert detector["nq_run"]["splits_file_sha256"] == sha256_file(ROOT / "data" / "nq_open.csv")
    assert not meta["git_dirty"]
