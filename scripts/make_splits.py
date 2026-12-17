"""Build data/splits.csv and data/splits_meta.json from TriviaQA rc.nocontext.

    python scripts/make_splits.py --seed 20261205
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from ddk.data.splits import (
    DATASET,
    DATASET_REVISION,
    SUBSET,
    SplitSizes,
    dedupe,
    load_triviaqa,
    make_splits,
    validate_splits,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", default="data/splits.csv")
    args = ap.parse_args()

    sizes = SplitSizes()
    pools, excluded = {}, {}
    for name in ("validation", "train"):
        ds = load_triviaqa(name).select_columns(["question_id", "question", "answer"])
        pools[name], excluded[name] = dedupe(ds)
        print(f"{name}: {len(ds)} rows -> {len(pools[name])} unique IDs, {len(excluded[name])} excluded")

    df = make_splits(pools["validation"], pools["train"], seed=args.seed, sizes=sizes)
    validate_splits(df, sizes)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    # runs record this file's hash, so windows must not write its own line endings
    df.to_csv(out, index=False, lineterminator="\n")
    meta = {
        "dataset": DATASET,
        "subset": SUBSET,
        "dataset_revision": DATASET_REVISION,
        "seed": args.seed,
        "sizes": asdict(sizes),
        "pool_sizes": {k: len(v) for k, v in pools.items()},
        "excluded_conflicting_ids": excluded,
        "counts": df["split"].value_counts().to_dict(),
        "pilot_by_split": df[df["pilot"] == 1]["split"].value_counts().to_dict(),
    }
    out.with_name("splits_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta["counts"]), "pilot:", json.dumps(meta["pilot_by_split"]))


if __name__ == "__main__":
    main()
