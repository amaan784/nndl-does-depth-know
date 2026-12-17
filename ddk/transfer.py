"""how the frozen detectors, fitted on TriviaQA, rank errors on Natural Questions

both question sets are scored by ddk.main_table with the same frozen files, so this module
only compares two of its output folders. nothing is fitted or chosen here
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from ddk.data import nq_open, splits
from ddk.main_table import _jsonable, method_kind, methods_in
from ddk.metrics import auroc
from ddk.run import git_state, sha256_file

REFERENCE = "confidence"
# the detectors were fitted on the strict label, the lenient one is a check on the grading
LABELS = ("correct_strict", "correct_lenient")
# what must be equal for the two tables to show one detector on two question sets
SAME_RUN_FIELDS = ("frozen_config_sha256", "model_name", "model_revision", "variant", "feature_set")
SAME_FEATURE_FIELDS = ("lens", "lens_sha256", "precision", "cache_schema_version")
INTERVALS = (
    "each set uses the main table's own draws, so its intervals equal that table's. within a set "
    "every method sees the same draw, so a gain over confidence is paired. the sets share no "
    "questions, so a change pairs each TriviaQA draw with the next Natural Questions draw"
)


def read_table(folder: str | Path) -> tuple[pd.DataFrame, dict]:
    """per-question risks and the meta file of one main table folder"""
    folder = Path(folder)
    scores = pd.read_parquet(folder / "heldout_scores.parquet")
    meta = json.loads((folder / "main_table_meta.json").read_text(encoding="utf-8"))
    return scores, meta


def check_same_detector(model: str, trivia_run: dict, nq_run: dict) -> None:
    """one frozen detector, one model and one lens, on the two pinned question sets"""
    for name in SAME_RUN_FIELDS:
        if trivia_run.get(name) is None or trivia_run.get(name) != nq_run.get(name):
            raise ValueError(f"{model}: the two tables differ in {name}, "
                             f"{trivia_run.get(name)!r} and {nq_run.get(name)!r}")
    trivia_features = trivia_run["test_features"]
    nq_features = nq_run["test_features"]
    for name in SAME_FEATURE_FIELDS:
        if trivia_features.get(name) is None or trivia_features.get(name) != nq_features.get(name):
            raise ValueError(f"{model}: the two runs differ in {name}, "
                             f"{trivia_features.get(name)!r} and {nq_features.get(name)!r}")
    expected = ((trivia_features, splits.DATASET_REVISION, "TriviaQA"),
                (nq_features, nq_open.DATASET_REVISION, "Natural Questions"))
    for features, revision, name in expected:
        if features.get("dataset_revision") != revision:
            raise ValueError(f"{model}: {features.get('run_id')} did not run on the pinned {name} questions")


def describe_detector(trivia_run: dict, nq_run: dict) -> dict:
    """the frozen detector and the two runs it scored"""
    detector = {}
    for name in SAME_RUN_FIELDS:
        detector[name] = trivia_run[name]
    for name in SAME_FEATURE_FIELDS:
        detector[name] = trivia_run["test_features"][name]
    for name, run in (("trivia", trivia_run), ("nq", nq_run)):
        features = run["test_features"]
        detector[f"{name}_run"] = {"run_id": features["run_id"], "dataset_revision": features["dataset_revision"],
                                   "splits_file_sha256": features.get("splits_file_sha256")}
    return detector


def check_complete(model: str, counts: dict, name: str) -> None:
    """every listed question must have a record, whether or not it could be scored"""
    if counts["missing"]:
        raise ValueError(f"{model}: {counts['missing']} {name} questions have no record")


def model_scores(scores: pd.DataFrame, model: str) -> pd.DataFrame:
    """one model's rows, without the methods that only the other model has"""
    rows = scores[scores["model"] == model].drop(columns=["model", "variant"])
    if rows.empty:
        raise ValueError(f"no scores for {model}")
    return rows.dropna(axis="columns", how="all").reset_index(drop=True)


def resampled_aurocs(scores: pd.DataFrame, methods: list, label: str, replicates: int, seed: int) -> dict:
    """auroc per method and draw, nan for a draw that holds one class only

    the draws are those of ddk.bootstrap.paired_bootstrap with the same seed
    """
    rng = np.random.default_rng(seed)
    correct = scores[label].to_numpy()
    risks = {}
    draws = {}
    for method in methods:
        risks[method] = scores[method].to_numpy(dtype=float)
        draws[method] = np.full(replicates, np.nan)
    for number in range(replicates):
        sample = rng.integers(0, len(correct), size=len(correct))
        sample_correct = correct[sample]
        if sample_correct.min() == sample_correct.max():
            continue
        for method in methods:
            draws[method][number] = auroc(risks[method][sample], sample_correct)
    return draws


def interval(values: np.ndarray, confidence: float) -> tuple[float, float]:
    usable = values[np.isfinite(values)]
    if len(usable) == 0:
        return math.nan, math.nan
    tail = (1.0 - confidence) / 2.0
    low, high = np.quantile(usable, [tail, 1.0 - tail])
    return float(low), float(high)


def compare_model(trivia: pd.DataFrame, nq: pd.DataFrame, label: str, seed: int, replicates: int,
                  confidence: float) -> pd.DataFrame:
    """auroc on both question sets, the change, and the gain over confidence, per method"""
    methods = methods_in(trivia)
    if methods != methods_in(nq):
        raise ValueError(f"the two tables hold different methods: {methods} and {methods_in(nq)}")
    sets = {"trivia": trivia, "nq": nq}
    points = {}
    draws = {}
    for name, scores in sets.items():
        points[name] = {}
        for method in methods:
            points[name][method] = auroc(scores[method].to_numpy(), scores[label].to_numpy())
        draws[name] = resampled_aurocs(scores, methods, label, replicates, seed)

    rows = []
    for method in methods:
        row = {"method": method, "kind": method_kind(method)}
        for name, scores in sets.items():
            row[f"{name}_n"] = len(scores)
            row[f"{name}_accuracy"] = float(scores[label].mean())
            row[f"{name}_auroc"] = points[name][method]
            row[f"{name}_low"], row[f"{name}_high"] = interval(draws[name][method], confidence)
        row["change"] = points["nq"][method] - points["trivia"][method]
        # one seed starts both sets, so the same draw number is not used for both
        nq_draws = np.roll(draws["nq"][method], -1)
        row["change_low"], row["change_high"] = interval(nq_draws - draws["trivia"][method], confidence)
        for name in sets:
            row[f"{name}_gain"] = math.nan
            row[f"{name}_gain_low"] = math.nan
            row[f"{name}_gain_high"] = math.nan
            if method != REFERENCE:
                gain = draws[name][method] - draws[name][REFERENCE]
                row[f"{name}_gain"] = points[name][method] - points[name][REFERENCE]
                row[f"{name}_gain_low"], row[f"{name}_gain_high"] = interval(gain, confidence)
        rows.append(row)
    return pd.DataFrame(rows)


def write_transfer(trivia_dir: str | Path, nq_dir: str | Path, out_dir: str | Path, replicates: int = 1000,
                   confidence: float = 0.95) -> pd.DataFrame:
    """write transfer.csv and transfer_meta.json from two main table folders"""
    if replicates < 1 or not 0 < confidence < 1:
        raise ValueError(f"need replicates >= 1 and 0 < confidence < 1, got {replicates} and {confidence}")
    trivia_scores, trivia_meta = read_table(trivia_dir)
    nq_scores, nq_meta = read_table(nq_dir)
    if set(trivia_meta["runs"]) != set(nq_meta["runs"]):
        raise ValueError(f"the tables hold different models: {sorted(trivia_meta['runs'])} "
                         f"and {sorted(nq_meta['runs'])}")
    tables = []
    seeds = {}
    detectors = {}
    for model, trivia_run in trivia_meta["runs"].items():
        check_same_detector(model, trivia_run, nq_meta["runs"][model])
        check_complete(model, trivia_meta["counts"][model], "TriviaQA")
        check_complete(model, nq_meta["counts"][model], "Natural Questions")
        seeds[model] = trivia_run["seed"]
        detectors[model] = describe_detector(trivia_run, nq_meta["runs"][model])
        for label in LABELS:
            rows = compare_model(model_scores(trivia_scores, model), model_scores(nq_scores, model), label,
                                 seeds[model], replicates, confidence)
            rows.insert(0, "label", label)
            rows.insert(0, "model", model)
            rows["variant"] = trivia_run["variant"]
            rows["selected_feature_set"] = trivia_run["feature_set"]
            tables.append(rows)
    table = pd.concat(tables, ignore_index=True)

    files = {}
    for name, folder in (("triviaqa", trivia_dir), ("nq_open", nq_dir)):
        files[name] = {}
        for file in ("heldout_scores.parquet", "main_table_meta.json"):
            files[name][file] = sha256_file(Path(folder) / file)
    meta = {
        "question_sets": {"trivia": splits.DATASET, "nq": nq_open.DATASET},
        "detectors": detectors,
        "counts": {"trivia": trivia_meta["counts"], "nq": nq_meta["counts"]},
        "labels": LABELS,
        "reference": REFERENCE,
        "bootstrap": {"replicates": replicates, "confidence": confidence, "seeds": seeds, "rule": INTERVALS},
        "source_file_sha256": files,
        **git_state(),
    }
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "transfer.csv", index=False, lineterminator="\n")
    text = json.dumps(_jsonable(meta), indent=2, allow_nan=False) + "\n"
    (out / "transfer_meta.json").write_text(text, encoding="utf-8")
    return table
