"""score one run's features with a frozen detector

    python scripts/score.py --frozen frozen_config.yaml --features-dir <run_dir> --out scores.parquet
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from ddk.scorer import load_frozen, score_records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frozen", required=True, help="frozen_config.yaml for this model")
    parser.add_argument("--features-dir", required=True, help="holds features.parquet and features_meta.json")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    features_dir = Path(args.features_dir)
    frozen = load_frozen(args.frozen)
    table = pd.read_parquet(features_dir / "features.parquet")
    meta = json.loads((features_dir / "features_meta.json").read_text())
    scores = score_records(frozen, table, meta)
    scores.to_parquet(args.out, index=False)
    counts = scores["status"].value_counts().to_dict()
    print(json.dumps({"variant": frozen.variant, "feature_set": frozen.feature_set, "records": counts}))


if __name__ == "__main__":
    main()
