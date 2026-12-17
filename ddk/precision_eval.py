from __future__ import annotations

import math
import numpy as np
import pandas as pd
from ddk.grading import GRADER_VERSION
from ddk.metrics import auroc
from ddk.scorer import score_records

PRECISIONS = ("fp16", "int8", "int4")
# one detector on one set of questions, so only the precision may differ between runs
SAME_RUN_FIELDS = ("model_name", "model_revision", "tokenizer_revision", "lens", "dataset_revision",
                   "splits_file_sha256", "seed", "grader_version")
RISK_TOLERANCE = 1e-9


def lens_checkpoint(manifest: dict) -> str | None:
    return (manifest.get("lens_meta") or {}).get("translators_sha256")


def check_run(manifest: dict, features_meta: dict, run_id: str, precision: str) -> None:
    """the run and its features must be the ones the file names say"""
    if manifest.get("run_id") != run_id or manifest.get("precision") != precision:
        raise ValueError(f"expected {run_id} at {precision}, the manifest says {manifest.get('run_id')} "
                         f"at {manifest.get('precision')}")
    if manifest.get("grader_version") != GRADER_VERSION:
        raise ValueError(f"{run_id} was graded with {manifest.get('grader_version')}, expected {GRADER_VERSION}")
    source = features_meta["source"]
    for name in ("run_id", "precision", "model_name", "model_revision", "lens"):
        if source.get(name) != manifest.get(name):
            raise ValueError(f"{run_id}: features and manifest differ in {name}")
    if lens_checkpoint(manifest) is None or source.get("lens_sha256") != lens_checkpoint(manifest):
        raise ValueError(f"{run_id}: features and manifest name different lens checkpoints")


def check_same_setup(manifests: dict) -> None:
    """every precision must share the model, lens checkpoint, questions and grader"""
    base = manifests["fp16"]
    for precision, manifest in manifests.items():
        for name in SAME_RUN_FIELDS:
            if manifest.get(name) is None or manifest.get(name) != base.get(name):
                raise ValueError(f"{precision} and fp16 differ in {name}")
        if lens_checkpoint(manifest) != lens_checkpoint(base):
            raise ValueError(f"{precision} and fp16 use different lens checkpoints")


def check_saved_risks(frozen, features: pd.DataFrame, features_meta: dict, scores: pd.DataFrame) -> None:
    """the frozen detector must give the saved risks again from the saved features"""
    again = score_records(frozen, features, features_meta).set_index("question_id")
    saved = scores.set_index("question_id")
    if set(again.index) != set(saved.index):
        raise ValueError("the saved scores and the features hold different questions")
    again = again.reindex(saved.index)
    same = np.isclose(again["risk"], saved["risk"], rtol=0, atol=RISK_TOLERANCE, equal_nan=True)
    if not same.all():
        raise ValueError(f"{int((~same).sum())} saved risks do not come from this frozen detector")


def full_set_aurocs(scores: dict, seed: int = 0, replicates: int = 1000, confidence: float = 0.95) -> pd.DataFrame:
    """auroc on every question, each precision against its own answers' labels

    every draw takes the same questions for all precisions, so a change is paired by question
    """
    ids = scores["fp16"]["question_id"].tolist()
    risks = {}
    labels = {}
    points = {}
    draws = {}
    for precision in PRECISIONS:
        rows = scores[precision].set_index("question_id").loc[ids]
        risks[precision] = rows["risk"].to_numpy(dtype=float)
        labels[precision] = rows["correct_strict"].to_numpy(dtype=int)
        points[precision] = auroc(risks[precision], labels[precision])
        draws[precision] = np.full(replicates, np.nan)
    rng = np.random.default_rng(seed)
    for draw in range(replicates):
        sample = rng.integers(0, len(ids), size=len(ids))
        for precision in PRECISIONS:
            draws[precision][draw] = auroc(risks[precision][sample], labels[precision][sample])
    tail = (1.0 - confidence) / 2.0
    table = []
    for precision in PRECISIONS:
        low, high = np.nanquantile(draws[precision], [tail, 1.0 - tail])
        # fp16 against itself gives zeros
        change_low, change_high = np.nanquantile(draws[precision] - draws["fp16"], [tail, 1.0 - tail])
        table.append({"precision": precision, "auroc": points[precision], "auroc_ci_low": low, "auroc_ci_high": high,
                      "auroc_delta": points[precision] - points["fp16"], "delta_ci_low": change_low,
                      "delta_ci_high": change_high})
    return pd.DataFrame(table)


def _index_answers(frame: pd.DataFrame, precision: str) -> pd.DataFrame:
    required = {"question_id", "extracted_answer", "correct_strict"}
    if missing := required - set(frame.columns):
        raise ValueError(f"{precision} missing {sorted(missing)}")
    if frame.question_id.isna().any() or frame.question_id.duplicated().any():
        raise ValueError(f"{precision} must have unique question IDs")
    if frame.extracted_answer.isna().any() or not frame.correct_strict.isin([0, 1]).all():
        raise ValueError(f"{precision} has invalid answers or labels")
    return frame.set_index("question_id", verify_integrity=True)


def compare_precisions(answers: dict[str, pd.DataFrame], scores: dict[str, pd.DataFrame] | None = None,
                       score_column: str = "risk", expected_ids: list[str] | None = None):
    if set(answers) != set(PRECISIONS):
        raise ValueError("Supply fp16, int8 and int4 answers")
    indexed = {p: _index_answers(answers[p], p) for p in PRECISIONS}
    ids = indexed["fp16"].index
    if expected_ids is not None and (len(expected_ids) != len(set(expected_ids)) or set(ids) != set(expected_ids)):
        raise ValueError("FP16 question IDs differ from expected IDs")
    for p in PRECISIONS[1:]:
        if set(indexed[p].index) != set(ids):
            raise ValueError(f"{p} question IDs differ from fp16")
        indexed[p] = indexed[p].reindex(ids)
    if scores is not None and set(scores) != set(PRECISIONS):
        raise ValueError("Supply scores for all three precisions")
    full = pd.DataFrame([{"precision": p, "n": len(ids),
                          "n_correct": int(indexed[p].correct_strict.sum()),
                          "qa_accuracy": float(indexed[p].correct_strict.mean())} for p in PRECISIONS])
    same = indexed["fp16"].extracted_answer.eq(indexed["int8"].extracted_answer) & indexed["fp16"].extracted_answer.eq(indexed["int4"].extracted_answer)
    matched_ids = ids[same.to_numpy()]
    labels = [indexed[p].loc[matched_ids, "correct_strict"].to_numpy(dtype=int) for p in PRECISIONS]
    if any(not np.array_equal(labels[0], x) for x in labels[1:]):
        raise ValueError("Identical answers have conflicting labels")
    rows = []
    for p, y in zip(PRECISIONS, labels):
        metric = math.nan
        if scores is not None:
            frame = scores[p]
            if not {"question_id", score_column}.issubset(frame.columns) or frame.question_id.isna().any() or frame.question_id.duplicated().any():
                raise ValueError(f"Invalid {p} score table")
            score_index = frame.set_index("question_id")
            if not set(matched_ids).issubset(score_index.index):
                raise ValueError(f"Missing matched scores in {p}")
            if len(y):
                risk = score_index.loc[matched_ids, score_column].to_numpy(dtype=float)
                if not np.isfinite(risk).all():
                    raise ValueError(f"Nonfinite {p} scores")
                metric = auroc(risk, y)
        rows.append({"precision": p, "matched_n": len(y), "matched_fraction": len(y) / len(ids) if len(ids) else math.nan,
                     "matched_correct": int(y.sum()), "matched_wrong": int((y == 0).sum()), "auroc": metric})
    return full, pd.DataFrame(rows), {"n_full": len(ids), "n_matched": len(matched_ids),
                                      "matching_rule": "exact extracted_answer match", "matched_ids": list(matched_ids)}
