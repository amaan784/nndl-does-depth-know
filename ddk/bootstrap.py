"""paired bootstrap over question ids, so every method sees the same resampled questions"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ddk.metrics import auroc


@dataclass
class PairedBootstrap:
    seed: int
    replicates: int
    used: int
    skipped_single_class: int
    confidence: float
    estimates: pd.DataFrame
    differences: pd.DataFrame

    def to_dict(self) -> dict:
        return {
            "seed": self.seed,
            "replicates": self.replicates,
            "used": self.used,
            "skipped_single_class": self.skipped_single_class,
            "confidence": self.confidence,
            "estimates": self.estimates.to_dict("records"),
            "differences": self.differences.to_dict("records"),
        }


def _interval(values: list[float], confidence: float) -> tuple[float, float]:
    if not values:
        return math.nan, math.nan
    tail = (1.0 - confidence) / 2.0
    low, high = np.quantile(np.asarray(values), [tail, 1.0 - tail])
    return float(low), float(high)


def paired_bootstrap(question_ids, correct, risks: dict, reference: str, seed: int, replicates: int = 1000,
                     confidence: float = 0.95, metric=auroc) -> PairedBootstrap:
    """metric and its gap to a reference for methods scored on the same questions

    a draw holding a single class has no auroc, so it is skipped for every method and counted
    """
    ids = np.asarray(question_ids)
    if len(ids) == 0:
        raise ValueError("no questions to resample")
    if len(set(ids.tolist())) != len(ids):
        raise ValueError("question ids must be unique, one record per question")
    if reference not in risks:
        raise ValueError(f"reference {reference!r} is not one of the scored methods {list(risks)}")
    if replicates < 1 or not 0 < confidence < 1:
        raise ValueError(f"need replicates >= 1 and 0 < confidence < 1, got {replicates} and {confidence}")
    correct = np.asarray(correct)
    scores = {}
    for name, values in risks.items():
        scores[name] = np.asarray(values, dtype=float)
        if scores[name].shape != correct.shape or len(correct) != len(ids):
            raise ValueError(f"{name}: scores, labels and ids must have the same length")

    draws = {}
    for name in scores:
        draws[name] = []
    skipped = 0
    total = len(ids)
    rng = np.random.default_rng(seed)
    for _ in range(replicates):
        sample = rng.integers(0, total, size=total)
        sample_correct = correct[sample]
        if sample_correct.min() == sample_correct.max():
            skipped += 1
            continue
        for name, values in scores.items():
            draws[name].append(metric(values[sample], sample_correct))

    estimate_rows = []
    difference_rows = []
    reference_point = metric(scores[reference], correct)
    for name, values in scores.items():
        point = metric(values, correct)
        low, high = _interval(draws[name], confidence)
        estimate_rows.append({"method": name, "n": total, "point": point, "low": low, "high": high})
        if name == reference:
            continue
        # differences are taken draw by draw, which is what makes the comparison paired
        gaps = []
        for method_value, reference_value in zip(draws[name], draws[reference]):
            gaps.append(method_value - reference_value)
        gap_low, gap_high = _interval(gaps, confidence)
        difference_rows.append({"method": name, "reference": reference, "point": point - reference_point,
                                "low": gap_low, "high": gap_high})

    return PairedBootstrap(
        seed=seed,
        replicates=replicates,
        used=replicates - skipped,
        skipped_single_class=skipped,
        confidence=confidence,
        estimates=pd.DataFrame(estimate_rows),
        differences=pd.DataFrame(difference_rows, columns=["method", "reference", "point", "low", "high"]),
    )
