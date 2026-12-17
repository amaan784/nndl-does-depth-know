"""compare the frozen depth detectors with a baseline from the model's final output only

    python scripts/output_baseline.py --outputs-root /path/to/ddk-outputs --out-dir results/output_baseline

reads saved features only, so it needs no model and no gpu
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ddk.output_baseline import write_output_baseline
from ddk.precision_eval import PRECISIONS

ROOT = Path(__file__).resolve().parents[1]
RUNS = {"qwen": "qwen25-1.5b", "smollm2": "smollm2-1.7b"}
# the part names the comparison uses, and the split names in the folder names
PARTS = {"fit": "fit", "val": "val", "held-out": "test", "natural questions": "nq"}
QUESTION_FILES = {"held-out": ROOT / "data/splits.csv", "natural questions": ROOT / "data/nq_open.csv"}


def model_files(root: Path) -> dict:
    """where a ddk-outputs folder keeps each model's files"""
    models = {}
    for model, run in RUNS.items():
        features = {}
        for part, split in PARTS.items():
            features[part] = root / "features" / f"{run}_fp16_{split}_tuned"
        models[model] = {"frozen": root / "frozen" / run / "frozen_config.yaml", "features": features}
    # semantic entropy and the quantized runs exist for qwen only
    run = RUNS["qwen"]
    models["qwen"]["semantic"] = root / "semantic" / run / "semantic_entropy.parquet"
    folders = {}
    for precision in PRECISIONS:
        name = f"{run}_{precision}_test_tuned"
        folders[precision] = (root / "outputs" / name, root / "features" / name)
    models["qwen"]["precision"] = folders
    return models


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs-root", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--replicates", type=int)
    args = parser.parse_args()

    written = write_output_baseline(model_files(args.outputs_root), QUESTION_FILES, args.out_dir, args.replicates)
    table = written["output_baseline"]
    strict = table[(table["label"] == "correct_strict") & (table["l2_rule"] == "fixed")]
    columns = ["model", "evaluated_on", "method", "auroc", "gap_to_confidence", "gap_to_detector", "gap_to_output"]
    print(strict[columns].round(4).to_string(index=False))
    print(written["same_length"].round(4).to_string(index=False))
    print(written["output_precision"].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
