"""l2 logistic regression detectors, fitted on the fit split and compared on validation"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ddk.baselines import READOUTS, scalars_plus_readout
from ddk.features import ANSWER_KEY
from ddk.metrics import auroc

LABEL = "correct_strict"
DEFAULT_L2 = 1.0
SELECTION_RULE = {
    "criterion": "highest validation auroc with the wrong answer as the positive class",
    "tie_tolerance": 1e-9,
    "tie_break": "fewer feature columns, then variant name, then feature set name",
}


def _sigmoid(values: np.ndarray) -> np.ndarray:
    # split by sign so large magnitudes never overflow exp
    result = np.empty_like(values, dtype=float)
    positive = values >= 0
    result[positive] = 1.0 / (1.0 + np.exp(-values[positive]))
    exp_values = np.exp(values[~positive])
    result[~positive] = exp_values / (1.0 + exp_values)
    return result


def _matrix(table: pd.DataFrame, columns: list[str]) -> np.ndarray:
    missing = []
    for column in columns:
        if column not in table.columns:
            missing.append(column)
    if missing:
        raise ValueError(f"feature columns missing from the table: {missing}")
    features = table[columns].to_numpy(dtype=float)
    if not np.isfinite(features).all():
        raise ValueError("feature values must be finite, use records with status ok")
    return features


def fit_logistic(features: np.ndarray, errors: np.ndarray, l2: float, max_iter: int = 100,
                 tol: float = 1e-8) -> tuple[np.ndarray, float, int]:
    """newton steps on log loss plus l2 / 2 times the squared weights, bias unpenalized"""
    if l2 <= 0:
        raise ValueError(f"l2 must be positive, got {l2}")
    num_rows, num_features = features.shape
    design = np.hstack([features, np.ones((num_rows, 1))])
    params = np.zeros(num_features + 1)
    penalty = np.full(num_features + 1, float(l2))
    penalty[-1] = 0.0
    for iteration in range(1, max_iter + 1):
        probs = _sigmoid(design @ params)
        gradient = design.T @ (probs - errors) + penalty * params
        curvature = probs * (1.0 - probs)
        hessian = design.T @ (design * curvature[:, None]) + np.diag(penalty)
        step = np.linalg.solve(hessian, gradient)
        params = params - step
        if np.max(np.abs(step)) < tol:
            return params[:-1], float(params[-1]), iteration
    raise RuntimeError(f"logistic regression did not converge in {max_iter} newton steps")


@dataclass
class LogisticDetector:
    """predicts the probability that an answer is wrong from fixed, ordered columns"""

    columns: list[str]
    mean: list[float]
    scale: list[float]
    weights: list[float]
    bias: float
    l2: float
    iterations: int

    def risk(self, table: pd.DataFrame) -> np.ndarray:
        features = _matrix(table, self.columns)
        standardized = (features - np.asarray(self.mean)) / np.asarray(self.scale)
        return _sigmoid(standardized @ np.asarray(self.weights) + self.bias)


def _require_split(table: pd.DataFrame, split: str) -> None:
    others = sorted(set(table["split"].tolist()) - {split})
    if others:
        raise ValueError(f"expected only {split!r} records, found {others}, test rows never inform a fit")


def _require_one_per_question(table: pd.DataFrame) -> None:
    # pilot rows next to a full run, or a sampled run, would count a question twice
    repeated = table[table.duplicated(["variant", "question_id"])]
    if not repeated.empty:
        first = repeated["question_id"].iloc[0]
        raise ValueError(f"{len(repeated)} records repeat a question within a variant, first {first}, "
                         "keep one record per question")


def fit_detector(table: pd.DataFrame, columns: list[str], label: str = LABEL,
                 l2: float = DEFAULT_L2) -> LogisticDetector:
    """fit on fit-split records with status ok, scaling learned from those records only"""
    _require_split(table, "fit")
    _require_one_per_question(table)
    usable = table[table["status"] == "ok"]
    features = _matrix(usable, columns)
    errors = 1.0 - usable[label].to_numpy(dtype=float)
    if len(set(errors.tolist())) < 2:
        raise ValueError("fitting needs both correct and wrong answers")
    mean = features.mean(axis=0)
    scale = features.std(axis=0)
    # a constant column carries no signal, so leave it unscaled instead of dividing by zero
    scale[scale == 0] = 1.0
    weights, bias, iterations = fit_logistic((features - mean) / scale, errors, l2)
    return LogisticDetector(list(columns), mean.tolist(), scale.tolist(), weights.tolist(), bias, float(l2), iterations)


def common_ok_ids(table: pd.DataFrame, variants) -> set:
    """answers whose record is ok under every variant, so variants share one denominator"""
    shared = None
    for variant in variants:
        rows = table[(table["variant"] == variant) & (table["status"] == "ok")]
        keys = set(rows[ANSWER_KEY].itertuples(index=False, name=None))
        shared = keys if shared is None else shared & keys
    return shared or set()


def restrict_to_keys(table: pd.DataFrame, variant: str, keys: set) -> pd.DataFrame:
    """one variant's records for the given answer keys"""
    rows = table[table["variant"] == variant]
    keep = []
    for key in rows[ANSWER_KEY].itertuples(index=False, name=None):
        keep.append(key in keys)
    return rows[np.asarray(keep, dtype=bool)]


def _evaluate(fit_table, val_table, variant, name, columns, fit_keys, val_keys, label, l2):
    fit_rows = restrict_to_keys(fit_table, variant, fit_keys)
    val_rows = restrict_to_keys(val_table, variant, val_keys)
    detector = fit_detector(fit_rows, columns, label, l2)
    score = auroc(detector.risk(val_rows), val_rows[label].to_numpy())
    row = {"variant": variant, "feature_set": name, "n_features": len(columns), "n_fit": len(fit_rows),
           "n_val": len(val_rows), "val_auroc": score}
    return row, detector


def select_best(comparison: pd.DataFrame, rule: dict = SELECTION_RULE) -> pd.Series:
    """apply the recorded criterion and tie rule to a validation comparison"""
    scored = comparison[comparison["val_auroc"].notna()]
    if scored.empty:
        raise ValueError("no candidate has a defined validation auroc")
    best = scored["val_auroc"].max()
    tied = scored[scored["val_auroc"] >= best - rule["tie_tolerance"]]
    ordered = tied.sort_values(["n_features", "variant", "feature_set"], kind="stable")
    return ordered.iloc[0]


def compare_on_validation(fit_table: pd.DataFrame, val_table: pd.DataFrame, feature_sets: dict, variants,
                          label: str = LABEL, l2: float = DEFAULT_L2) -> tuple[pd.DataFrame, dict]:
    """fit every (variant, feature set) on fit and score it on val, all on shared answers

    scalars added to the best published readout are added per variant after the first pass
    """
    _require_split(fit_table, "fit")
    _require_split(val_table, "val")
    _require_one_per_question(fit_table)
    _require_one_per_question(val_table)
    fit_keys = common_ok_ids(fit_table, variants)
    val_keys = common_ok_ids(val_table, variants)
    num_layers = 0
    for column in fit_table.columns:
        if column.startswith("traj_"):
            num_layers += 1

    rows = []
    detectors = {}
    for variant in variants:
        variant_rows = []
        for name, columns in feature_sets.items():
            row, detector = _evaluate(fit_table, val_table, variant, name, columns, fit_keys, val_keys, label, l2)
            variant_rows.append(row)
            detectors[(variant, name)] = detector
        readouts = pd.DataFrame(variant_rows)
        readouts = readouts[readouts["feature_set"].isin(READOUTS)]
        if not readouts.empty and readouts["val_auroc"].notna().any():
            best_readout = select_best(readouts)["feature_set"]
            name, columns = scalars_plus_readout(best_readout, num_layers)
            row, detector = _evaluate(fit_table, val_table, variant, name, columns, fit_keys, val_keys, label, l2)
            variant_rows.append(row)
            detectors[(variant, name)] = detector
        rows.extend(variant_rows)
    return pd.DataFrame(rows), detectors
