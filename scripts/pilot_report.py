"""the pilot gate report for one model, from a run whose features are built

    python scripts/pilot_report.py --run-dir outputs/qwen25-1.5b_fp16_pilot --out-dir reports/pilot_qwen
"""

from __future__ import annotations

import argparse
import json

from ddk.pilot import write_pilot_report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True, help="holds answers.parquet for the question text")
    parser.add_argument("--features-dir", default=None, help="defaults to the run directory")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--case-variant", default="first_content")
    args = parser.parse_args()
    summary = write_pilot_report(args.run_dir, args.out_dir, args.features_dir, case_variant=args.case_variant)
    print(json.dumps({"answers": summary["answers"], "by_split": summary["by_split"]}, indent=2))


if __name__ == "__main__":
    main()
