"""error-detection metrics with the wrong answer as the positive class

every score here is an error risk, so larger means more likely wrong
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


def _checked(risk, correct) -> tuple[np.ndarray, np.ndarray]:
    risk = np.asarray(risk, dtype=float)
    correct = np.asarray(correct)
    if risk.shape != correct.shape or risk.ndim != 1:
        raise ValueError(f"risk {risk.shape} and correct {correct.shape} must be 1-d and the same length")
    if not np.isfinite(risk).all():
        raise ValueError("risk scores must be finite, drop or explain missing records first")
    labels = correct.astype(float)
    if not np.isin(labels, (0.0, 1.0)).all():
        raise ValueError(f"correctness labels must be 0 or 1, got {sorted(set(labels.tolist()))}")
    return risk, labels.astype(int)


def auroc(risk, correct) -> float:
    """chance a random wrong answer outranks a random correct one, with ties counted half

    nan when the records hold only one class, never a stand-in 0.5
    """
    risk, correct = _checked(risk, correct)
    errors = correct == 0
    num_errors = int(errors.sum())
    num_correct = len(correct) - num_errors
    if num_errors == 0 or num_correct == 0:
        return math.nan
    # mann-whitney u from average ranks, so tied scores share their rank
    ranks = pd.Series(risk).rank(method="average").to_numpy()
    error_rank_sum = float(ranks[errors].sum())
    u_statistic = error_rank_sum - num_errors * (num_errors + 1) / 2
    return u_statistic / (num_errors * num_correct)


def risk_coverage_curve(risk, correct) -> pd.DataFrame:
    """selective risk after accepting the lowest-risk answers first

    tied scores are accepted together, so each row ends at a distinct risk threshold
    """
    risk, correct = _checked(risk, correct)
    if len(risk) == 0:
        raise ValueError("no records to accept")
    order = np.argsort(risk, kind="stable")
    sorted_risk = risk[order]
    sorted_errors = 1 - correct[order]
    cumulative_errors = np.cumsum(sorted_errors)

    rows = []
    total = len(risk)
    for position in range(total):
        last_of_tie = position == total - 1 or sorted_risk[position + 1] != sorted_risk[position]
        if not last_of_tie:
            continue
        accepted = position + 1
        rows.append(
            {
                "threshold": float(sorted_risk[position]),
                "accepted": accepted,
                "coverage": accepted / total,
                "selective_risk": float(cumulative_errors[position]) / accepted,
            }
        )
    return pd.DataFrame(rows)


def selective_risk_at(curve: pd.DataFrame, coverage: float) -> float:
    """selective risk at the smallest curve point whose coverage reaches the target"""
    if not 0 < coverage <= 1:
        raise ValueError(f"coverage must be in (0, 1], got {coverage}")
    reached = curve[curve["coverage"] >= coverage - 1e-12]
    return float(reached.iloc[0]["selective_risk"])


def aurc(curve: pd.DataFrame) -> float:
    """area under the risk-coverage curve, each point weighted by the answers it adds"""
    added = curve["accepted"].diff().fillna(curve["accepted"].iloc[0])
    return float((curve["selective_risk"] * added).sum() / curve["accepted"].iloc[-1])
