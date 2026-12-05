"""Generate, grade and cache one run config, with checkpoints every `checkpoint_every` questions.

    python scripts/run.py --config configs/qwen_fp16_pilot.yaml [--lens DIR] [--no-cache] [--limit N]

Re-running the same command resumes an interrupted run. Run from the repo root.
Outputs go to <output_dir>/<run_id>/ (point output_dir at Drive on Colab).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys

from ddk.config import load_config
from ddk.data.triviaqa import load_records
from ddk.lens import LogitLens
from ddk.models import load_model
from ddk.runner import run


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--lens", default=None, help="tuned lens directory. Default: logit lens")
    ap.add_argument("--no-cache", action="store_true", help="generate and grade only")
    ap.add_argument("--limit", type=int, default=None, help="first N questions only. Changes run_id")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.limit:
        cfg = dataclasses.replace(cfg, run_id=f"{cfg.run_id}_first{args.limit}")
    records = load_records(cfg.data.split, cfg.data.splits_file)[: args.limit]
    lm = load_model(cfg.model, cfg.device)
    lens = None
    if not args.no_cache:
        if args.lens:
            from ddk.tuned_lens import load_lens

            lens = load_lens(args.lens, lm.model, lm.name, lm.revision)
        else:
            lens = LogitLens(lm.model)
    print(f"{cfg.run_id}: {lm.name}@{lm.revision[:8]} on {lm.device} ({lm.dtype}), "
          f"{len(records)} questions, lens {lens.name if lens else 'none'}", file=sys.stderr)
    check = run(cfg, lm, records, lens=lens, do_cache=not args.no_cache)
    print(json.dumps(check))


if __name__ == "__main__":
    main()
