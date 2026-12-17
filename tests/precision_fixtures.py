"""a small ddk-outputs folder for the precision and error analysis scripts, not project results"""

import json

from ddk.grading import GRADER_VERSION
from ddk.scorer import save_frozen, score_records
from table_fixtures import synthetic_table
from test_scorer import VARIANTS, frozen_on_fixtures

RUN_NAME = "qwen25-1.5b_{}_test_tuned"


def edit_json(path, change):
    data = json.loads(path.read_text())
    change(data)
    path.write_text(json.dumps(data))


def write_outputs(root, precisions=("fp16", "int8", "int4"), count=60):
    """runs, features and scores of one frozen detector, and a splits file with their questions"""
    frozen, _ = frozen_on_fixtures()
    (root / "frozen" / "qwen25-1.5b").mkdir(parents=True)
    save_frozen(frozen, root / "frozen" / "qwen25-1.5b" / "frozen_config.yaml")
    for seed, precision in enumerate(precisions):
        run = RUN_NAME.format(precision)
        (root / "outputs" / run).mkdir(parents=True)
        (root / "features" / run).mkdir(parents=True)
        manifest = {"run_id": run, "precision": precision, "model_name": "tiny", "model_revision": "0" * 40,
                    "tokenizer_revision": "0" * 40, "lens": "logit", "lens_meta": {"translators_sha256": "a" * 64},
                    "dataset_revision": "1" * 40, "splits_file_sha256": "b" * 64, "seed": 0,
                    "grader_version": GRADER_VERSION}
        (root / "outputs" / run / "manifest.json").write_text(json.dumps(manifest))
        source = {"lens_sha256": "a" * 64, "cache_schema_version": 1}
        for name in ("run_id", "precision", "model_name", "model_revision", "lens", "seed"):
            source[name] = manifest[name]
        features_meta = {"num_layers": 3, "feature_schema_version": 1, "source": source}
        (root / "features" / run / "features_meta.json").write_text(json.dumps(features_meta))
        features = synthetic_table("test", count, seed=20 + seed, variants=VARIANTS)
        features["run_id"] = run
        features.to_parquet(root / "features" / run / "features.parquet", index=False)
        scores = score_records(frozen, features, features_meta)
        scores.to_parquet(root / "features" / run / "heldout_scores.parquet", index=False)
        answers = scores[["run_id", "question_id", "sample_idx", "split", "correct_strict", "correct_lenient"]].copy()
        answers["precision"] = precision
        # one answer text per label, so equal answers always have equal labels
        answers["extracted_answer"] = answers["correct_strict"].map({0: "wrong word", 1: "right word"})
        answers.to_parquet(root / "outputs" / run / "answers.parquet", index=False)
    answers[["question_id", "split"]].to_csv(root / "splits.csv", index=False)
    return root
