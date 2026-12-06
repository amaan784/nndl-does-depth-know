"""Failure audit: 100 exact-match failures from dev data, labeled by hand.

Labels:
  clear_error  the answer is wrong
  paraphrase   the answer is right but does not exactly match an alias
  ambiguous    the question or aliases allow more than one reading, or the answer cannot be judged

The sample is drawn only from the fp16 greedy logit-lens runs on fit and val, 25 failures per
(model, split), with a fixed seed. Test data is never read.

summarize() compares the labels with the lenient rule: of the failures it credits, how many
are paraphrases (precision), and of the paraphrases, how many it credits (recall). The summary
records a hash of ddk/grading.py, and a test fails if the grader changes afterwards. That is
how the lenient rule stays frozen before the test split is graded.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from ddk.grading import GRADER_VERSION

LABELS = ("clear_error", "paraphrase", "ambiguous")
AUDIT_SPLITS = ("fit", "val")
PER_STRATUM = 25
AUDIT_SEED = 20261205
GRADING_SOURCE = Path(__file__).resolve().parent / "grading.py"
COLUMNS = ["audit_id", "model", "split", "question_id", "question", "aliases", "raw_output",
           "extracted_answer", "normalized_answer", "correct_lenient", "match_type", "label", "reason"]


def grader_sha256() -> str:
    return hashlib.sha256(GRADING_SOURCE.read_bytes()).hexdigest()


def short_model(name: str) -> str:
    return name.split("/")[-1].lower().replace("-instruct", "")


def audit_runs(root: str | Path) -> list[Path]:
    """Run directories eligible for the audit: fp16, greedy, logit lens, full fit or val."""
    out = []
    for man_path in sorted(Path(root).glob("*/manifest.json")):
        man = json.loads(man_path.read_text())
        if (man.get("split") in AUDIT_SPLITS and man.get("precision") == "fp16" and man.get("lens") in ("logit", None)
                and not (man.get("decoding") or {}).get("do_sample") and "_first" not in man.get("run_id", "")):
            out.append(man_path.parent)
    return out


def sample_failures(answers: list[pd.DataFrame], per_stratum: int = PER_STRATUM, seed: int = AUDIT_SEED) -> pd.DataFrame:
    """Sample exact-match failures, `per_stratum` from each (model, split)."""
    df = pd.concat(answers, ignore_index=True)
    if not df["split"].isin(AUDIT_SPLITS).all():
        raise ValueError(f"audit reads only {AUDIT_SPLITS}, got {sorted(set(df['split']) - set(AUDIT_SPLITS))}")
    if df.duplicated(["model_name", "split", "question_id", "sample_idx"]).any():
        raise ValueError("the same run appears twice")
    fails = df[df["correct_strict"] == 0].copy()
    fails["model"] = fails["model_name"].map(short_model)
    parts = []
    for (model, split), g in fails.groupby(["model", "split"], sort=True):
        if len(g) < per_stratum:
            raise ValueError(f"{model} {split} has {len(g)} failures, need {per_stratum}")
        parts.append(g.sort_values("question_id").sample(n=per_stratum, random_state=seed))
    out = pd.concat(parts, ignore_index=True)
    out["aliases"] = out["aliases"].map(lambda a: " | ".join(a))
    out["label"], out["reason"] = "", ""
    out["audit_id"] = [f"a{i:03d}" for i in range(len(out))]
    return out[COLUMNS]


def validate(df: pd.DataFrame, expected: int = 4 * PER_STRATUM) -> list[str]:
    problems = [f"missing column {c}" for c in COLUMNS if c not in df]
    if problems:
        return problems
    if len(df) != expected:
        problems.append(f"{len(df)} rows, expected {expected}")
    if df["audit_id"].duplicated().any():
        problems.append("duplicate audit_id")
    if df.duplicated(["model", "split", "question_id"]).any():
        problems.append("duplicate (model, split, question_id)")
    if not df["split"].isin(AUDIT_SPLITS).all():
        problems.append("rows outside fit and val")
    bad = df[~df["label"].isin(LABELS)]
    problems += [f"{r.audit_id}: label {r.label!r} not in {LABELS}" for r in bad.itertuples()]
    empty = df[df["reason"].fillna("").str.strip() == ""]
    problems += [f"{r.audit_id}: no reason" for r in empty.itertuples()]
    return problems


def summarize(df: pd.DataFrame) -> dict:
    problems = validate(df)
    if problems:
        raise ValueError(f"audit is not complete: {problems[:5]}")
    lenient = df["correct_lenient"].astype(int) == 1
    para = df["label"] == "paraphrase"
    by_label = {k: int((df["label"] == k).sum()) for k in LABELS}
    return {
        "n": len(df),
        "labels": by_label,
        "labels_by_model": {m: {k: int(((g["label"]) == k).sum()) for k in LABELS} for m, g in df.groupby("model")},
        "lenient_credited": int(lenient.sum()),
        "lenient_credited_by_label": {k: int((lenient & (df["label"] == k)).sum()) for k in LABELS},
        "lenient_precision": round(float((lenient & para).sum() / lenient.sum()), 4) if lenient.any() else None,
        "lenient_recall": round(float((lenient & para).sum() / para.sum()), 4) if para.any() else None,
        "strict_failures_that_are_right": round(by_label["paraphrase"] / len(df), 4),
        "grader_version": GRADER_VERSION,
        "grader_sha256": grader_sha256(),
        "seed": AUDIT_SEED,
        "per_stratum": PER_STRATUM,
    }
