"""the held-out main table: frozen detectors applied once to test records, with paired intervals"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from ddk.baselines import baseline_risk
from ddk.bootstrap import paired_bootstrap
from ddk.feature_run import SPLITS_CSV
from ddk.features import ANSWER_KEY, LABEL_COLUMNS
from ddk.metrics import aurc, auroc, risk_coverage_curve
from ddk.run import git_state, sha256_file
from ddk.scorer import FrozenDetector, check_features_match, load_frozen
from ddk.selection import load_features

UNFITTED = ("confidence", "logprob")
HELD_OUT_SPLIT = "test"
REPRODUCTION = (
    "rerunning on the same files gives the same n, auroc, gaps and aurc to 1e-9, and the same "
    "interval ends on the same numpy version, since the bootstrap seed and draws are frozen"
)


def method_kind(method: str) -> str:
    if method in UNFITTED or method == "semantic_entropy":
        return "baseline"
    if method == "selected":
        return "selected"
    return "prespecified"


def test_question_ids(splits_csv: str | Path = SPLITS_CSV) -> list:
    splits = pd.read_csv(splits_csv, dtype={"question_id": str})
    return splits.loc[splits["split"] == HELD_OUT_SPLIT, "question_id"].tolist()


def heldout_scores(frozen: FrozenDetector, table: pd.DataFrame, features_meta: dict,
                   splits_csv: str | Path = SPLITS_CSV) -> tuple[pd.DataFrame, dict]:
    """every method's risk on the frozen variant's ok test records, plus coverage counts

    a fitted one-column confidence or log prob detector only rescales the unfitted baseline,
    so those two are reported unfitted
    """
    check_features_match(frozen, features_meta)
    precision = features_meta["source"].get("precision")
    fitted_on = frozen.fit_source.get("precision")
    if precision != fitted_on:
        raise ValueError(f"test features are {precision!r}, the detector was fitted on {fitted_on!r}")
    others = sorted(set(table["split"].tolist()) - {HELD_OUT_SPLIT})
    if others:
        raise ValueError(f"held-out scoring reads {HELD_OUT_SPLIT} records only, found {others}")
    rows = table[table["variant"] == frozen.variant]
    if rows.empty:
        raise ValueError(f"no records for the frozen variant {frozen.variant!r}")
    if rows["question_id"].duplicated().any():
        raise ValueError("a test question has more than one record, score the greedy run")
    expected = set(test_question_ids(splits_csv))
    present = set(rows["question_id"].tolist())
    unknown = sorted(present - expected)
    if unknown:
        raise ValueError(f"{len(unknown)} records are not test questions in {splits_csv}, first {unknown[0]}")
    excluded = rows.loc[rows["status"] != "ok", "status"].value_counts().to_dict()
    usable = rows[rows["status"] == "ok"].reset_index(drop=True)

    scores = usable[[*ANSWER_KEY, *LABEL_COLUMNS]].copy()
    for name in UNFITTED:
        scores[name] = baseline_risk(usable, name).to_numpy()
    for name, detector in frozen.prespecified.items():
        # the selected set is reported once, under selected
        if name not in UNFITTED and name != frozen.feature_set:
            scores[name] = detector.risk(usable)
    scores["selected"] = frozen.detector.risk(usable)
    counts = {"test_questions": len(expected), "evaluated": len(usable), "excluded": excluded,
              "missing": len(expected - present)}
    return scores, counts


def methods_in(scores: pd.DataFrame) -> list[str]:
    fixed = {*ANSWER_KEY, *LABEL_COLUMNS}
    methods = []
    for column in scores.columns:
        if column not in fixed:
            methods.append(column)
    return methods


def evaluate_methods(scores: pd.DataFrame, label: str, seed: int, replicates: int, confidence: float,
                     reference: str = "confidence") -> tuple[pd.DataFrame, dict]:
    """auroc with a paired interval and the paired gap to the reference, per method"""
    methods = methods_in(scores)
    correct = scores[label].to_numpy()
    risks = {}
    for method in methods:
        risks[method] = scores[method].to_numpy()
    result = paired_bootstrap(scores["question_id"].tolist(), correct, risks, reference, seed=seed,
                              replicates=replicates, confidence=confidence)
    estimates = result.estimates.set_index("method")
    gaps = result.differences.set_index("method")
    rows = []
    for method in methods:
        row = {
            "method": method,
            "kind": method_kind(method),
            "n": len(scores),
            "n_wrong": int((correct == 0).sum()),
            "auroc": auroc(risks[method], correct),
            "auroc_low": estimates.loc[method, "low"],
            "auroc_high": estimates.loc[method, "high"],
            "gap_to_reference": np.nan,
            "gap_low": np.nan,
            "gap_high": np.nan,
            "aurc": aurc(risk_coverage_curve(risks[method], correct)),
        }
        if method in gaps.index:
            row["gap_to_reference"] = gaps.loc[method, "point"]
            row["gap_low"] = gaps.loc[method, "low"]
            row["gap_high"] = gaps.loc[method, "high"]
        rows.append(row)
    return pd.DataFrame(rows), result.to_dict()


def _jsonable(value):
    """a json-ready copy, numpy scalars as python values and nan as null"""
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            result[str(key)] = _jsonable(item)
        return result
    if isinstance(value, (list, tuple)):
        items = []
        for item in value:
            items.append(_jsonable(item))
        return items
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return str(value)


def check_semantic_model(semantic: pd.DataFrame, frozen: FrozenDetector) -> None:
    """semantic entropy must come from the model the detector was frozen for"""
    for name in ("model_name", "model_revision"):
        found = [None]
        if name in semantic.columns:
            found = sorted(set(semantic[name].tolist()))
        expected = getattr(frozen, name)
        if found != [expected]:
            raise ValueError(f"semantic entropy has {name} {found}, the detector was frozen for {expected!r}")


def semantic_subset_scores(scores: pd.DataFrame, semantic: pd.DataFrame,
                           rows: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """held-out scores on questions that also have semantic entropy, plus that column

    rows are the frozen variant's test records, used to count subset questions left out
    """
    if not semantic["question_id"].is_unique:
        raise ValueError("semantic entropy has repeated question ids")
    entropy = semantic.set_index("question_id")["semantic_entropy"]
    matched = scores[scores["question_id"].isin(set(entropy.index))].reset_index(drop=True)
    if matched.empty:
        raise ValueError("no held-out question has semantic entropy")
    matched["semantic_entropy"] = matched["question_id"].map(entropy).to_numpy()
    status = rows.set_index("question_id")["status"]
    left_out = {}
    for question_id in entropy.index:
        if question_id not in status.index:
            reason = "no test record"
        elif status[question_id] != "ok":
            reason = status[question_id]
        else:
            continue
        left_out[reason] = left_out.get(reason, 0) + 1
    return matched, {"subset": len(entropy), "matched": len(matched), "left_out": left_out}


def run_provenance(frozen_path: str | Path, frozen: FrozenDetector, meta: dict) -> dict:
    """which frozen file and which test features one model's rows come from"""
    return {
        "frozen_config": str(frozen_path),
        "frozen_config_sha256": sha256_file(frozen_path),
        "model_name": frozen.model_name,
        "model_revision": frozen.model_revision,
        "seed": frozen.seed,
        "variant": frozen.variant,
        "feature_set": frozen.feature_set,
        "frozen_git_commit": frozen.git_commit,
        "test_features": meta["source"],
        "test_feature_schema": meta.get("feature_schema_version"),
        "test_features_git_commit": meta.get("git_commit"),
    }


def semantic_provenance(path: str | Path) -> dict:
    """the parquet's hash and the meta file written next to it, when there is one"""
    parquet = Path(path)
    meta_path = parquet.parent / "semantic_entropy_meta.json"
    meta = None
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
    return {"parquet": str(parquet), "parquet_sha256": sha256_file(parquet), "meta": meta}


def plot_risk_coverage(curves: dict, path: str | Path, methods=("confidence", "selected")) -> None:
    """selective risk against coverage, one panel per model, evaluated n in each title"""
    figure = Figure(figsize=(3.4 * len(curves), 2.8))
    axes = figure.subplots(1, len(curves), squeeze=False)[0]
    for axis, (model, (scores, label)) in zip(axes, curves.items()):
        correct = scores[label].to_numpy()
        for method in methods:
            curve = risk_coverage_curve(scores[method].to_numpy(), correct)
            # a tie group's risk applies from the previous coverage up to the one it reaches
            axis.step(curve["coverage"], curve["selective_risk"], where="pre", label=method)
        axis.set_title(f"{model} (n={len(scores)})")
        axis.set_xlabel("coverage (share of answers accepted)")
        axis.set_xlim(0.0, 1.0)
    axes[0].set_ylabel("selective risk (share wrong)")
    axes[0].legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(path)


def write_main_table(runs: dict, out_dir: str | Path, semantic: dict | None = None,
                     replicates: int | None = None, splits_csv: str | Path = SPLITS_CSV) -> pd.DataFrame:
    """runs maps a model name to (frozen config path, test features directory)

    semantic optionally maps a model name to its semantic_entropy.parquet
    """
    semantic = semantic or {}
    unknown = sorted(set(semantic) - set(runs))
    if unknown:
        raise ValueError(f"semantic entropy given for models without a run: {unknown}")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tables = []
    all_scores = []
    curves = {}
    bootstraps = {}
    counts = {}
    provenance = {}
    subset_counts = {}
    for model, (frozen_path, features_dir) in runs.items():
        frozen = load_frozen(frozen_path)
        table, meta = load_features(features_dir)
        scores, count = heldout_scores(frozen, table, meta, splits_csv)
        provenance[model] = run_provenance(frozen_path, frozen, meta)
        settings = frozen.metrics
        draws = settings["bootstrap_replicates"] if replicates is None else replicates
        rows, bootstrap = evaluate_methods(scores, frozen.label, frozen.seed, draws,
                                           settings["bootstrap_confidence"], settings["reference"])
        rows.insert(0, "evaluated_on", "held-out")
        rows.insert(0, "model", model)
        rows["variant"] = frozen.variant
        rows["selected_feature_set"] = frozen.feature_set
        tables.append(rows)
        bootstraps[model] = bootstrap
        counts[model] = count
        curves[model] = (scores, frozen.label)
        all_scores.append(scores.assign(model=model, variant=frozen.variant))

        if model in semantic:
            entropy = pd.read_parquet(semantic[model])
            check_semantic_model(entropy, frozen)
            variant_rows = table[table["variant"] == frozen.variant]
            matched, subset_counts[model] = semantic_subset_scores(scores, entropy, variant_rows)
            provenance[model]["semantic_entropy"] = semantic_provenance(semantic[model])
            # every cheap signal is compared on the same subset questions
            subset_rows, subset_bootstrap = evaluate_methods(matched, frozen.label, frozen.seed, draws,
                                                             settings["bootstrap_confidence"], settings["reference"])
            subset_rows.insert(0, "evaluated_on", "semantic-entropy subset")
            subset_rows.insert(0, "model", model)
            subset_rows["variant"] = frozen.variant
            subset_rows["selected_feature_set"] = frozen.feature_set
            tables.append(subset_rows)
            bootstraps[f"{model} semantic-entropy subset"] = subset_bootstrap

    main = pd.concat(tables, ignore_index=True)
    main.to_csv(out / "main_table.csv", index=False)
    pd.concat(all_scores, ignore_index=True).to_parquet(out / "heldout_scores.parquet", index=False)
    plot_risk_coverage(curves, out / "risk_coverage.pdf")
    summary = {
        "runs": provenance,
        "counts": counts,
        "semantic_subset": subset_counts,
        "bootstrap": bootstraps,
        "splits_file_sha256": sha256_file(splits_csv),
        "reproduction": REPRODUCTION,
        **git_state(),
    }
    text = json.dumps(_jsonable(summary), indent=2, allow_nan=False)
    (out / "main_table_meta.json").write_text(text + "\n")
    return main
