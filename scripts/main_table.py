"""the held-out main table for one or more models, from frozen configs and test features

    python scripts/main_table.py --out-dir results/main \
        --run qwen <qwen_frozen_config.yaml> <qwen_test_features_dir> \
        --run smollm2 <smollm2_frozen_config.yaml> <smollm2_test_features_dir> \
        --semantic qwen <semantic_entropy.parquet>
"""

from __future__ import annotations

import argparse

from ddk.main_table import write_main_table


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", nargs=3, action="append", required=True,
                        metavar=("MODEL", "FROZEN_CONFIG", "FEATURES_DIR"))
    parser.add_argument("--semantic", nargs=2, action="append", default=[], metavar=("MODEL", "PARQUET"))
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--replicates", type=int, default=None, help="defaults to the frozen metric settings")
    parser.add_argument("--splits", default="data/splits.csv", help="the test ids the features must cover")
    args = parser.parse_args()

    runs = {}
    for model, frozen_path, features_dir in args.run:
        if model in runs:
            raise SystemExit(f"model {model!r} is given twice")
        runs[model] = (frozen_path, features_dir)
    semantic = {}
    for model, path in args.semantic:
        if model in semantic:
            raise SystemExit(f"semantic entropy for {model!r} is given twice")
        semantic[model] = path
    table = write_main_table(runs, args.out_dir, semantic, args.replicates, args.splits)
    columns = ["model", "evaluated_on", "method", "n", "auroc", "auroc_low", "auroc_high"]
    print(table[columns].to_string(index=False))


if __name__ == "__main__":
    main()
