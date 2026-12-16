"""Evaluate the frozen Qwen detector on saved FP16, INT8 and INT4 test runs.

No model loading, inference, fitting or device dependencies are needed.
Run from the repository root:
    python scripts/evaluate_precision.py --outputs-root /path/to/ddk-outputs \
        --out-dir results/precision
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ddk.bootstrap import paired_bootstrap
from ddk.precision_eval import PRECISIONS, compare_precisions


def evaluate_precision(answers, scores, expected_ids, *, seed=0, replicates=1000):
    """Compare identical extracted answers, using the same held-out IDs for all risks."""
    signatures = set()
    for p in PRECISIONS:
        a, s = answers[p], scores[p]
        required = {"question_id", "correct_strict", "split", "status", "risk",
                    "run_id", "variant", "feature_set"}
        if missing := required - set(s.columns):
            raise ValueError(f"{p}: missing score columns {sorted(missing)}")
        if s.question_id.isna().any() or s.question_id.duplicated().any():
            raise ValueError(f"{p}: score question IDs must be non-null and unique")
        if set(s.question_id) != set(a.question_id):
            raise ValueError(f"{p}: answer and score question IDs differ")
        if not s["split"].eq("test").fillna(False).all():
            raise ValueError(f"{p}: scores must be from test")
        if not s["run_id"].eq(f"qwen25-1.5b_{p}_test_tuned").fillna(False).all():
            raise ValueError(f"{p}: unexpected score run ID")
        if not s.status.eq("ok").fillna(False).all() or not np.isfinite(s.risk.to_numpy(dtype=float, na_value=np.nan)).all():
            raise ValueError(f"{p}: invalid scores; report exclusions before comparison")
        if s[["variant", "feature_set"]].isna().any().any():
            raise ValueError(f"{p}: missing detector signature")
        signatures.update(tuple(row) for row in s[["variant", "feature_set"]].drop_duplicates().itertuples(index=False, name=None))
        aligned = s.set_index("question_id").reindex(a.question_id)
        if not aligned.correct_strict.isin([0, 1]).all() or not np.array_equal(
            aligned.correct_strict.to_numpy(), a.correct_strict.to_numpy()
        ):
            raise ValueError(f"{p}: answer and score labels differ")
    if len(signatures) != 1:
        raise ValueError("All precisions must use the same detector variant and feature set")

    full, matched, meta = compare_precisions(answers, scores, expected_ids=expected_ids)
    ids = meta.pop("matched_ids")
    if not ids:
        raise ValueError("No matched answers across all three precisions")
    reference = answers["fp16"].set_index("question_id")
    full["same_answer_as_fp16_n"] = [
        int(reference.extracted_answer.eq(answers[p].set_index("question_id").reindex(reference.index).extracted_answer).sum())
        for p in PRECISIONS
    ]
    full["same_answer_as_fp16_fraction"] = full.same_answer_as_fp16_n / full.n

    labels = reference.loc[ids, "correct_strict"].to_numpy(dtype=int)
    risks = {p: scores[p].set_index("question_id").loc[ids, "risk"].to_numpy(dtype=float)
             for p in PRECISIONS}
    boot = paired_bootstrap(ids, labels, risks, reference="fp16", seed=seed,
                            replicates=replicates, confidence=0.95)
    intervals = boot.estimates.rename(columns={"method": "precision", "point": "bootstrap_point",
                                               "low": "auroc_ci_low", "high": "auroc_ci_high"})
    gaps = boot.differences.rename(columns={"method": "precision", "point": "auroc_delta",
                                            "low": "delta_ci_low", "high": "delta_ci_high"})
    matched = matched.merge(intervals[["precision", "auroc_ci_low", "auroc_ci_high"]],
                            on="precision", validate="one_to_one")
    matched = matched.merge(gaps[["precision", "auroc_delta", "delta_ci_low", "delta_ci_high"]],
                            on="precision", how="left", validate="one_to_one")
    matched.loc[matched.precision == "fp16", ["auroc_delta", "delta_ci_low", "delta_ci_high"]] = 0.0

    variant, feature_set = next(iter(signatures))
    meta.update({"variant": variant, "feature_set": feature_set,
                 "positive_class": "incorrect", "label": "correct_strict",
                 "bootstrap": {"seed": boot.seed, "replicates": boot.replicates,
                               "used": boot.used, "skipped_single_class": boot.skipped_single_class,
                               "confidence": boot.confidence, "reference": "fp16"}})
    return full, matched, meta


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs-root", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--splits", type=Path, default=Path(__file__).resolve().parents[1] / "data/splits.csv")
    args = parser.parse_args()

    split_table = pd.read_csv(args.splits, dtype={"question_id": str})
    expected_ids = split_table.loc[split_table["split"] == "test", "question_id"].tolist()
    if not expected_ids:
        raise ValueError("No test IDs in splits file")
    answers, scores, fingerprints = {}, {}, {}
    for p in PRECISIONS:
        run = f"qwen25-1.5b_{p}_test_tuned"
        answer_path = args.outputs_root / "outputs" / run / "answers.parquet"
        score_path = args.outputs_root / "features" / run / "heldout_scores.parquet"
        manifest_path = answer_path.with_name("manifest.json")
        answers[p] = pd.read_parquet(answer_path)
        scores[p] = pd.read_parquet(score_path)
        for path in (answer_path, score_path, manifest_path):
            fingerprints[str(path.relative_to(args.outputs_root))] = sha256(path)
    frozen_path = args.outputs_root / "frozen" / "qwen25-1.5b" / "frozen_config.yaml"
    fingerprints[str(frozen_path.relative_to(args.outputs_root))] = sha256(frozen_path)
    full, matched, meta = evaluate_precision(answers, scores, expected_ids)
    meta.update({"source_file_sha256": fingerprints,
                 "splits_sha256": sha256(args.splits),
                 "numpy_version": np.__version__, "pandas_version": pd.__version__})
    args.out_dir.mkdir(parents=True, exist_ok=True)
    full.to_csv(args.out_dir / "precision_full.csv", index=False)
    matched.to_csv(args.out_dir / "precision_matched.csv", index=False)
    (args.out_dir / "precision_meta.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
    print(full.to_string(index=False))
    print(matched.to_string(index=False))


if __name__ == "__main__":
    main()
