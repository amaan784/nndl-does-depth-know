"""cheap confidence baselines and the named feature sets the detector compares"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from ddk.features import ANSWER_KEY, feature_families

LOGPROB_COLUMN = "mean_logprob"
LOGPROB_TOLERANCE = 1e-6
READOUTS = ("entropy_resid", "entropy_attn", "entropy_mlp", "trilens")


def mean_answer_logprob(token_logprobs, start: int, end: int) -> float:
    """mean log prob of answer tokens [start, end), excluding prompt and trailing tokens"""
    logprobs = np.asarray(token_logprobs, dtype=float)
    if not 0 <= start < end <= len(logprobs):
        raise ValueError(f"answer span [{start}, {end}) is empty or outside {len(logprobs)} generated tokens")
    span = logprobs[start:end]
    if not np.isfinite(span).all():
        raise ValueError(f"answer token log probs must be finite, got {span.tolist()}")
    return float(span.mean())


def add_logprob_feature(table: pd.DataFrame, answers: pd.DataFrame) -> pd.DataFrame:
    """attach mean answer-token log prob to every record, after checking the cached value"""
    by_answer = {}
    for answer in answers.to_dict("records"):
        key = (answer["run_id"], answer["question_id"], int(answer["sample_idx"]))
        if answer["trace_status"] == "empty_answer":
            by_answer[key] = math.nan
            continue
        start = int(answer["answer_token_start"])
        end = int(answer["answer_token_end"])
        recomputed = mean_answer_logprob(answer["token_logprobs"], start, end)
        cached = answer.get("mean_answer_logprob")
        # a mismatch means the span columns and token_logprobs disagree
        if cached is not None and not pd.isna(cached):
            if not math.isclose(recomputed, float(cached), rel_tol=LOGPROB_TOLERANCE, abs_tol=LOGPROB_TOLERANCE):
                raise ValueError(f"{key}: cached mean_answer_logprob {cached} but span gives {recomputed}")
        by_answer[key] = recomputed

    column = []
    for run_id, question_id, sample_idx in table[ANSWER_KEY].itertuples(index=False):
        column.append(by_answer.get((run_id, question_id, int(sample_idx)), math.nan))
    result = table.copy()
    result[LOGPROB_COLUMN] = column
    return result


def baseline_risk(table: pd.DataFrame, name: str) -> pd.Series:
    """error risk from an unfitted baseline, larger means more likely wrong"""
    if name == "confidence":
        return 1.0 - table["final_conf"]
    if name == "logprob":
        return -table[LOGPROB_COLUMN]
    raise ValueError(f"unknown baseline {name!r}, expected confidence or logprob")


def candidate_feature_sets(num_layers: int) -> dict[str, list[str]]:
    """every named feature set compared on validation, kept identifiable in results"""
    families = feature_families(num_layers)
    trilens = families["entropy_resid"] + families["entropy_attn"] + families["entropy_mlp"]
    return {
        "confidence": families["confidence"],
        "logprob": [LOGPROB_COLUMN],
        "trajectory": families["trajectory"],
        "entropy_resid": families["entropy_resid"],
        "entropy_attn": families["entropy_attn"],
        "entropy_mlp": families["entropy_mlp"],
        "trilens": trilens,
        "d": ["d"],
        "f": ["f"],
        "r": ["r"],
        "scalars": list(families["scalars"]),
    }


def scalars_plus_readout(readout: str, num_layers: int) -> tuple[str, list[str]]:
    """the plan's last candidate: d, f and r added to the best published readout"""
    if readout not in READOUTS:
        raise ValueError(f"{readout!r} is not a published readout, expected one of {READOUTS}")
    sets = candidate_feature_sets(num_layers)
    return f"scalars+{readout}", sets["scalars"] + sets[readout]
