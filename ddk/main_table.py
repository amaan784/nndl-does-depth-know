"""the held-out main table: frozen detectors applied once to test records, with paired intervals"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from ddk.baselines import baseline_risk
from ddk.bootstrap import paired_bootstrap
from ddk.features import ANSWER_KEY, LABEL_COLUMNS
from ddk.metrics import aurc, auroc, risk_coverage_curve
from ddk.scorer import FrozenDetector, check_features_match, load_frozen
from ddk.selection import load_features

UNFITTED = ("confidence", "logprob")
HELD_OUT_SPLIT = "test"


def method_kind(method: str) -> str:
    if method in UNFITTED or method == "semantic_entropy":
        return "baseline"
    if method == "selected":
        return "selected"
    return "prespecified"


def heldout_scores(frozen: FrozenDetector, table: pd.DataFrame, features_meta: dict) -> tuple[pd.DataFrame, dict]:
    """every method's risk on the frozen variant's ok test records, plus excluded counts

    a fitted one-column confidence or log prob detector only rescales the unfitted baseline,
    so those two are reported unfitted
    """
    check_features_match(frozen, features_meta)
    others = sorted(set(table["split"].tolist()) - {HELD_OUT_SPLIT})
    if others:
        raise ValueError(f"held-out scoring reads {HELD_OUT_SPLIT} records only, found {others}")
    rows = table[table["variant"] == frozen.variant]
    if rows.empty:
        raise ValueError(f"no records for the frozen variant {frozen.variant!r}")
    excluded = rows.loc[rows["status"] != "ok", "status"].value_counts().to_dict()
    usable = rows[rows["status"] == "ok"].reset_index(drop=True)

    scores = usable[[*ANSWER_KEY, *LABEL_COLUMNS]].copy()
    for name in UNFITTED:
        scores[name] = baseline_risk(usable, name).to_numpy()
    for name, detector in frozen.prespecified.items():
        if name not in UNFITTED:
            scores[name] = detector.risk(usable)
    scores["selected"] = frozen.detector.risk(usable)
    return scores, {"evaluated": len(usable), "excluded": excluded}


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


def _plain(value):
    # numpy scalars from pandas counts are not json serializable as they are
    if hasattr(value, "item"):
        return value.item()
    return str(value)


def semantic_subset_scores(scores: pd.DataFrame, semantic: pd.DataFrame) -> pd.DataFrame:
    """held-out scores restricted to questions that also have semantic entropy, plus that column

    only the greedy answer's record is scored, so each question appears once
    """
    if not semantic["question_id"].is_unique:
        raise ValueError("semantic entropy has repeated question ids")
    entropy = semantic.set_index("question_id")["semantic_entropy"]
    matched = scores[scores["question_id"].isin(set(entropy.index))].reset_index(drop=True)
    if matched.empty:
        raise ValueError("no held-out question has semantic entropy")
    matched["semantic_entropy"] = matched["question_id"].map(entropy).to_numpy()
    return matched


def plot_risk_coverage(curves: dict, path: str | Path, methods=("confidence", "selected")) -> None:
    """selective risk against coverage, one panel per model, evaluated n in each title"""
    figure = Figure(figsize=(3.4 * len(curves), 2.8))
    axes = figure.subplots(1, len(curves), squeeze=False)[0]
    for axis, (model, (scores, label)) in zip(axes, curves.items()):
        correct = scores[label].to_numpy()
        for method in methods:
            curve = risk_coverage_curve(scores[method].to_numpy(), correct)
            axis.step(curve["coverage"], curve["selective_risk"], where="post", label=method)
        axis.set_title(f"{model} (n={len(scores)})")
        axis.set_xlabel("coverage (share of answers accepted)")
        axis.set_xlim(0.0, 1.0)
    axes[0].set_ylabel("selective risk (share wrong)")
    axes[0].legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(path)


def write_main_table(runs: dict, out_dir: str | Path, semantic: dict | None = None,
                     replicates: int | None = None) -> pd.DataFrame:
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
    for model, (frozen_path, features_dir) in runs.items():
        frozen = load_frozen(frozen_path)
        table, meta = load_features(features_dir)
        scores, count = heldout_scores(frozen, table, meta)
        settings = frozen.metrics
        draws = replicates or settings["bootstrap_replicates"]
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
            matched = semantic_subset_scores(scores, pd.read_parquet(semantic[model]))
            keep = [*ANSWER_KEY, *LABEL_COLUMNS, "confidence", "selected", "semantic_entropy"]
            subset_rows, subset_bootstrap = evaluate_methods(matched[keep], frozen.label, frozen.seed, draws,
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
    summary = {"counts": counts, "bootstrap": bootstraps}
    (out / "main_table_meta.json").write_text(json.dumps(summary, indent=2, default=_plain) + "\n")
    return main
