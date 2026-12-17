"""the output-only baseline: what it may see, how it is fitted, and the tables it writes"""

import json
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ddk.data import nq_open, splits
from ddk.detector import fit_detector
from ddk.feature_run import FEATURE_SCHEMA_VERSION
from ddk.features import VARIANTS
from ddk.grading import GRADER_VERSION
from ddk.metrics import auroc
from ddk.output_baseline import (
    L2_GRID, SOURCE_FIELDS, check_refit, check_sources, fit_methods, method_sets, same_length_auroc,
    write_output_baseline,
)
from ddk.run import sha256_file
from ddk.scorer import load_frozen
from ddk.selection import load_features, select_and_freeze
from scripts import output_baseline as script
from table_fixtures import synthetic_table

ROOT = Path(__file__).resolve().parents[1]
RUN = "qwen25-1.5b_{}_test_tuned"


def write_features(folder, split, seed, revision=splits.DATASET_REVISION, count=150, precision="fp16"):
    """feature files as ddk.feature_run writes them, from synthetic records"""
    folder.mkdir(parents=True)
    table = synthetic_table(split, count, seed=seed, variants=VARIANTS)
    # long answers are wrong more often, and nothing else in the fixture knows it
    draws = np.random.default_rng(seed).integers(0, 2, size=count)
    table["n_tokens"] = 1 + np.tile(draws, len(VARIANTS)) + (1 - table["correct_strict"])
    table.to_parquet(folder / "features.parquet", index=False)
    source = {"run_id": folder.name, "model_name": "tiny", "model_revision": "0" * 40, "lens": "tuned",
              "tokenizer_revision": "0" * 40, "lens_sha256": "a" * 64, "precision": precision,
              "cache_schema_version": 1, "dataset_revision": revision}
    meta = {"feature_schema_version": FEATURE_SCHEMA_VERSION, "num_layers": 3, "source": source}
    (folder / "features_meta.json").write_text(json.dumps(meta))
    return folder


def write_answers(folder, features_dir, precision):
    """the answers and manifest of one run, with the labels of its features"""
    folder.mkdir(parents=True)
    table = pd.read_parquet(features_dir / "features.parquet")
    answers = table[table["variant"] == VARIANTS[0]][["question_id", "split", "correct_strict"]].copy()
    answers["extracted_answer"] = answers["correct_strict"].map({0: "wrong word", 1: "right word"})
    answers.to_parquet(folder / "answers.parquet", index=False)
    manifest = {"run_id": folder.name, "precision": precision, "model_name": "tiny", "model_revision": "0" * 40,
                "tokenizer_revision": "0" * 40, "lens": "tuned", "lens_meta": {"translators_sha256": "a" * 64},
                "dataset_revision": splits.DATASET_REVISION, "splits_file_sha256": "b" * 64, "seed": 0,
                "grader_version": GRADER_VERSION}
    (folder / "manifest.json").write_text(json.dumps(manifest))


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """one synthetic model with every file the comparison reads"""
    root = tmp_path_factory.mktemp("outputs")
    features = {"fit": write_features(root / "fit", "fit", 1), "val": write_features(root / "val", "val", 2)}
    select_and_freeze(features["fit"], features["val"], root / "frozen", seed=4)
    folders = {}
    for seed, precision in enumerate(("fp16", "int8", "int4")):
        name = RUN.format(precision)
        folder = write_features(root / "features" / name, "test", 3 + seed, precision=precision)
        write_answers(root / "outputs" / name, folder, precision)
        folders[precision] = (root / "outputs" / name, folder)
    features["held-out"] = folders["fp16"][1]
    features["natural questions"] = write_features(root / "nq", "test", 8, nq_open.DATASET_REVISION, count=140)
    question_files = {}
    for part in ("held-out", "natural questions"):
        ids = sorted(set(pd.read_parquet(features[part] / "features.parquet")["question_id"]))
        question_files[part] = root / f"{features[part].name}.csv"
        pd.DataFrame({"question_id": ids, "split": "test"}).to_csv(question_files[part], index=False)
    semantic = pd.DataFrame({"question_id": ids[:60], "semantic_entropy": np.linspace(0, 1, 60),
                             "model_name": "tiny", "model_revision": "0" * 40})
    semantic.to_parquet(root / "semantic_entropy.parquet", index=False)
    files = {"frozen": root / "frozen" / "frozen_config.yaml", "features": features,
             "semantic": root / "semantic_entropy.parquet", "precision": folders}
    return files, question_files


@pytest.fixture(scope="module")
def written(built, tmp_path_factory):
    files, question_files = built
    out = tmp_path_factory.mktemp("results")
    return out, write_output_baseline({"tiny": files}, question_files, out, replicates=20)


def parts_of(files):
    tables = {}
    metas = {}
    for part, folder in files["features"].items():
        tables[part], metas[part] = load_features(folder)
    return tables, metas


def test_the_baseline_reads_the_last_layer_and_the_answer_only():
    sets = method_sets(28)
    assert sets["output"] == ["ent_resid_28", "final_conf", "mean_logprob", "n_tokens"]
    assert sets["output_no_length"] == sets["output"][:3]
    assert sets["confidence_and_length"] == ["final_conf", "n_tokens"]
    for name in ("output_plus_entropy", "output_plus_scalars", "output_plus_all_layers"):
        assert sets[name][:4] == sets["output"]
        assert len(set(sets[name])) == len(sets[name])
    # traj, three entropies per layer and d, f, r, with the last residual entropy already in output
    assert len(sets["output_plus_all_layers"]) == 4 * 28 + 3 + 3
    assert len(sets["earlier_entropy"]) == 27 and len(sets["earlier_layers"]) == 4 * 27 + 3
    for name in ("earlier_entropy", "earlier_layers"):
        for column in sets[name]:
            assert not column.endswith("_28") and column not in sets["output"]


def test_same_length_auroc_counts_pairs_of_one_length_only():
    risk = [0.9, 0.1, 0.2, 0.8, 0.5]
    correct = [0, 1, 0, 1, 1]
    lengths = [1, 1, 2, 2, 2]
    # one pair of length 1, ranked right, and two of length 2, both ranked wrong
    assert same_length_auroc(risk, correct, lengths) == pytest.approx(1 / 3)
    # with one length it is the plain auroc, ties included
    tied = [0.5, 0.5, 0.2, 0.8, 0.5]
    assert same_length_auroc(tied, correct, [3] * 5) == pytest.approx(auroc(tied, correct))
    # a score that only knows the length ranks no pair of equally long answers
    assert same_length_auroc(lengths, correct, lengths) == 0.5


def test_same_length_auroc_edge_cases():
    assert np.isnan(same_length_auroc([0.1, 0.9], [1, 0], [1, 2]))
    for risk, correct in (([0.1, np.nan], [1, 0]), ([0.1, 0.2], [1, np.nan]), ([0.1, 0.2], [2, 0])):
        with pytest.raises(ValueError, match="finite"):
            same_length_auroc(risk, correct, [1, 1])


def test_the_l2_is_fixed_or_picked_on_validation(built):
    tables, _ = parts_of(built[0])
    fit_rows = tables["fit"][tables["fit"]["variant"] == "aggregate"]
    val_rows = tables["val"][tables["val"]["variant"] == "aggregate"]
    for detector in fit_methods(fit_rows, val_rows, 3, "correct_strict", "fixed").values():
        assert detector.l2 == 1.0
    picked = fit_methods(fit_rows, val_rows, 3, "correct_strict", "validation")
    for name, columns in method_sets(3).items():
        best = auroc(picked[name].risk(val_rows), val_rows["correct_strict"])
        for l2 in L2_GRID:
            other = fit_detector(fit_rows, columns, "correct_strict", l2)
            assert auroc(other.risk(val_rows), val_rows["correct_strict"]) <= best
    with pytest.raises(ValueError, match="unknown l2 rule"):
        fit_methods(fit_rows, val_rows, 3, "correct_strict", "test")


def test_the_baseline_is_never_fitted_on_other_splits(built):
    tables, _ = parts_of(built[0])
    for part in ("val", "held-out"):
        with pytest.raises(ValueError, match="expected only 'fit' records"):
            fit_methods(tables[part], tables["val"], 3, "correct_strict", "fixed")


def test_the_tables_hold_every_method_set_and_label(built, written):
    out, tables = written
    main = tables["output_baseline"]
    assert set(main["evaluated_on"]) == {"validation", "held-out", "natural questions", "semantic-entropy subset"}
    blocks = main.groupby(["evaluated_on", "l2_rule", "label"])
    assert len(blocks) == 16
    expected = {"confidence", "logprob", "selected", *method_sets(3)}
    for (name, _, _), rows in blocks:
        extra = {"semantic_entropy"} if name == "semantic-entropy subset" else set()
        assert set(rows["method"]) == expected | extra
        rows = rows.set_index("method")
        # only a reference has no gap to itself
        assert rows.index[rows["gap_to_output"].isna()].tolist() == ["output"]
        assert rows.index[rows["gap_to_detector"].isna()].tolist() == ["selected"]
        assert rows.index[rows["gap_to_confidence"].isna()].tolist() == ["confidence"]
        assert rows.loc["selected", "gap_to_output"] == pytest.approx(-rows.loc["output", "gap_to_detector"])
        assert rows.loc["selected", "output_gap_low"] == pytest.approx(-rows.loc["output", "detector_gap_high"])
    for name, table in tables.items():
        assert pd.read_csv(out / f"{name}.csv").shape == table.shape
        assert b"\r" not in (out / f"{name}.csv").read_bytes()


def test_the_auroc_is_that_of_the_frozen_and_the_fitted_detector(built, written):
    tables, _ = parts_of(built[0])
    frozen = load_frozen(built[0]["frozen"])
    rows = tables["held-out"][tables["held-out"]["variant"] == frozen.variant]
    fit_rows = tables["fit"][tables["fit"]["variant"] == frozen.variant]
    main = written[1]["output_baseline"]
    main = main[(main["evaluated_on"] == "held-out") & (main["l2_rule"] == "fixed")
                & (main["label"] == "correct_strict")].set_index("method")
    output = fit_detector(fit_rows, method_sets(3)["output"])
    assert main.loc["output", "auroc"] == pytest.approx(auroc(output.risk(rows), rows["correct_strict"]))
    assert main.loc["selected", "auroc"] == pytest.approx(auroc(frozen.detector.risk(rows), rows["correct_strict"]))


def test_the_length_tables(written):
    by_length = written[1]["by_length"]
    assert by_length.groupby("evaluated_on")["n"].sum().to_dict() == {"held-out": 150, "natural questions": 140}
    same = written[1]["same_length"]
    assert len(same) == 2 * 2 * 4
    confidence = same[same["method"] == "confidence"]
    assert confidence["gap_to_confidence"].isna().all() and same["auroc"].between(0, 1).all()


def test_the_meta_says_it_is_exploratory_and_names_its_files(built, written):
    meta = json.loads((written[0] / "output_baseline_meta.json").read_text())
    assert meta["status"].startswith("exploratory")
    details = meta["models"]["tiny"]
    assert details["output_detector"]["columns"] == method_sets(3)["output"]
    assert details["source_file_sha256"]["frozen_config.yaml"] == sha256_file(built[0]["frozen"])
    assert details["setup"]["tokenizer_revision"] == "0" * 40 and details["setup"]["cache_schema_version"] == 1
    assert details["runs"]["natural questions"]["dataset_revision"] == nq_open.DATASET_REVISION
    assert details["runs"]["held-out"]["precision"] == "fp16" and "seed" in details["runs"]["fit"]
    # every file that was read: two per features folder, two per precision run, the frozen one and entropy
    hashes = details["source_file_sha256"]
    folders = {*built[0]["features"].values()}
    outputs = []
    for output_dir, features_dir in built[0]["precision"].values():
        folders.add(features_dir)
        outputs.append(output_dir)
    assert len(hashes) == 2 * len(folders) + 2 * len(outputs) + 2
    for folder in folders:
        for name in ("features.parquet", "features_meta.json"):
            assert hashes[f"{folder.parent.name}/{folder.name}/{name}"] == sha256_file(folder / name)
    for folder in outputs:
        for name in ("answers.parquet", "manifest.json"):
            assert hashes[f"outputs/{folder.name}/{name}"] == sha256_file(folder / name)
    assert set(details["validation_l2"]) == set(method_sets(3))


def test_precisions_are_compared_matched_and_on_all_questions(written):
    table = written[1]["output_precision"].set_index(["method", "questions", "precision"])
    assert len(table) == 12
    for method in ("output", "selected"):
        assert table.loc[(method, "all", "int4"), "n"] == 150
        assert table.loc[(method, "matched", "int4"), "n"] < 150
        assert table.loc[(method, "matched", "fp16"), "auroc_delta"] == 0


@pytest.mark.parametrize("field", SOURCE_FIELDS)
def test_features_from_another_setup_are_refused(built, field):
    _, metas = parts_of(built[0])
    frozen = load_frozen(built[0]["frozen"])
    check_sources(frozen, metas)
    metas["natural questions"]["source"][field] = "other"
    with pytest.raises(ValueError, match=field):
        check_sources(frozen, metas)


def test_another_fit_run_or_other_fit_answers_are_refused(built):
    tables, metas = parts_of(built[0])
    frozen = load_frozen(built[0]["frozen"])
    fit_rows = tables["fit"][tables["fit"]["variant"] == frozen.variant]
    check_refit(frozen, fit_rows)
    with pytest.raises(ValueError, match="changes the frozen detector"):
        check_refit(frozen, fit_rows.iloc[:-1])
    with pytest.raises(ValueError, match="the detector used fit run"):
        check_sources(replace(frozen, fit_run="another"), metas)


def test_a_question_without_a_record_is_refused(built, tmp_path):
    files, question_files = built
    listed = pd.read_csv(question_files["held-out"])
    listed.loc[len(listed)] = ["test9999", "test"]
    listed.to_csv(tmp_path / "more.csv", index=False)
    changed = {**question_files, "held-out": tmp_path / "more.csv"}
    with pytest.raises(ValueError, match="does not cover every question"):
        write_output_baseline({"tiny": files}, changed, tmp_path / "out", replicates=5)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("field", ["lens_sha256", "tokenizer_revision", "cache_schema_version", "dataset_revision"])
def test_a_quantized_run_from_another_setup_is_refused(built, tmp_path, field):
    files, question_files = built
    output_dir, features_dir = files["precision"]["int4"]
    shutil.copytree(features_dir, tmp_path / "features" / features_dir.name)
    shutil.copytree(output_dir, tmp_path / "outputs" / output_dir.name)
    copied = (tmp_path / "outputs" / output_dir.name, tmp_path / "features" / features_dir.name)
    meta = json.loads((copied[1] / "features_meta.json").read_text())
    meta["source"][field] = "other"
    (copied[1] / "features_meta.json").write_text(json.dumps(meta))
    if field == "lens_sha256":
        # the manifest agrees here, so only the detector's own lens file can tell
        manifest = json.loads((copied[0] / "manifest.json").read_text())
        manifest["lens_meta"]["translators_sha256"] = "other"
        (copied[0] / "manifest.json").write_text(json.dumps(manifest))
    changed = {**files, "precision": {**files["precision"], "int4": copied}}
    with pytest.raises(ValueError, match=f"int4 features have {field}"):
        write_output_baseline({"tiny": changed}, question_files, tmp_path / "out", replicates=5)


def test_the_script_reads_the_ddk_outputs_layout(built, tmp_path, monkeypatch, capsys):
    models = script.model_files(Path("root"))
    assert set(models) == {"qwen", "smollm2"}
    assert models["smollm2"]["features"]["natural questions"] == Path("root/features/smollm2-1.7b_fp16_nq_tuned")
    assert models["qwen"]["precision"]["int4"][0] == Path("root/outputs/qwen25-1.5b_int4_test_tuned")
    assert "precision" not in models["smollm2"]
    for path in script.QUESTION_FILES.values():
        assert path.exists()

    files, question_files = built
    monkeypatch.setattr(script, "model_files", lambda root: {"tiny": files})
    monkeypatch.setattr(script, "QUESTION_FILES", question_files)
    monkeypatch.setattr("sys.argv", ["output_baseline.py", "--outputs-root", str(tmp_path),
                                     "--out-dir", str(tmp_path / "out"), "--replicates", "5"])
    script.main()
    assert "output_plus_all_layers" in capsys.readouterr().out
    assert (tmp_path / "out" / "same_length.csv").exists()
