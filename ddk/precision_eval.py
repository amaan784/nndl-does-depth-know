from __future__ import annotations

import math
import numpy as np
import pandas as pd
from ddk.metrics import auroc

PRECISIONS = ("fp16", "int8", "int4")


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
