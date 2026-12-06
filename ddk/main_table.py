"""the held-out main table: frozen detectors applied once to test records, with paired intervals"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ddk.baselines import baseline_risk
from ddk.bootstrap import paired_bootstrap
from ddk.features import ANSWER_KEY, LABEL_COLUMNS
from ddk.metrics import aurc, auroc, risk_coverage_curve
from ddk.scorer import FrozenDetector, check_features_match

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
