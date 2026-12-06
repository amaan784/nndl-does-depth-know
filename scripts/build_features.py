"""build question-level features for one cached run

    python scripts/build_features.py --run-dir outputs/qwen25-1.5b_fp16_pilot
    python scripts/build_features.py --run-dir outputs/<run>_tuned --entropy-run-dir outputs/<run>
"""

from __future__ import annotations

import argparse
import json

from ddk.feature_run import write_run_features


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--out-dir", default=None, help="defaults to the run directory")
    parser.add_argument("--entropy-run-dir", default=None,
                        help="the logit-lens run of the same answers, required for a tuned-lens run")
    args = parser.parse_args()
    meta = write_run_features(args.run_dir, args.out_dir, entropy_run_dir=args.entropy_run_dir)
    print(json.dumps(meta["status_counts"], indent=2))


if __name__ == "__main__":
    main()
