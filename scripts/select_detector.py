"""fit every candidate on fit, choose on validation and freeze, for one model

    python scripts/select_detector.py --fit-dir <fit_features> --val-dir <val_features> --out-dir <frozen_dir>
"""

from __future__ import annotations

import argparse
import json

from ddk.detector import DEFAULT_L2, LABEL
from ddk.selection import select_and_freeze


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fit-dir", required=True, help="features built from the fit run")
    parser.add_argument("--val-dir", required=True, help="features built from the val run")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--seed", type=int, default=0, help="saved with the freeze, seeds the bootstrap")
    parser.add_argument("--label", default=LABEL)
    parser.add_argument("--l2", type=float, default=DEFAULT_L2)
    args = parser.parse_args()
    frozen = select_and_freeze(args.fit_dir, args.val_dir, args.out_dir, args.seed, args.label, args.l2)
    print(json.dumps({"model": frozen.model_name, "lens": frozen.lens, "variant": frozen.variant,
                      "feature_set": frozen.feature_set}))


if __name__ == "__main__":
    main()
