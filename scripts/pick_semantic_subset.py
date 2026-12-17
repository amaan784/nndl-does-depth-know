"""fix the 500 test question ids for the semantic-entropy comparison, once, before the freeze

the first 500 test questions in the split file, so a --limit 500 sampled run covers them

    python scripts/pick_semantic_subset.py --out data/semantic_subset.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from ddk.semantic_entropy import SUBSET_SIZE, pick_subset


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", default="data/splits.csv")
    parser.add_argument("--out", default="data/semantic_subset.csv")
    parser.add_argument("--size", type=int, default=SUBSET_SIZE)
    parser.add_argument("--force", action="store_true", help="replace an existing subset file")
    args = parser.parse_args()

    out = Path(args.out)
    # the subset is fixed once, so redrawing it needs an explicit flag
    if out.exists() and not args.force:
        raise SystemExit(f"{out} already exists, pass --force to redraw it")
    splits = pd.read_csv(args.splits, dtype={"question_id": str})
    subset = pick_subset(splits, args.size)
    # runs record this file's hash, so windows must not write its own line endings
    subset.to_csv(out, index=False, lineterminator="\n")
    print(f"wrote {len(subset)} {subset['split'].iloc[0]} ids to {out}")


if __name__ == "__main__":
    main()
