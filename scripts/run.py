"""Generate, grade and cache one run config, with checkpoints every `checkpoint_every` questions.

    python scripts/run.py --config configs/qwen_fp16_pilot.yaml [--lens DIR] [--no-cache] [--limit N] [--output-dir DIR]

Re-running the same command resumes an interrupted run. Run from the repo root.
Outputs go to <output_dir>/<run_id>/. On Colab pass --output-dir on Drive. The output directory
is not part of the resume check, so a run directory can be moved and resumed.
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


def run_id_for(run_id: str, limit: int | None, lens: str | None, no_cache: bool) -> str:
    """A limited run and a tuned-lens run each get their own directory, so neither resumes into another run."""
    if limit is not None:
        run_id = f"{run_id}_first{limit}"
    if lens and not no_cache:
        run_id = f"{run_id}_tuned"
    return run_id


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--lens", default=None, help="tuned lens directory. Default: logit lens. Adds _tuned to run_id")
    ap.add_argument("--no-cache", action="store_true", help="generate and grade only")
    ap.add_argument("--limit", type=int, default=None, help="first N questions only. Changes run_id")
    ap.add_argument("--output-dir", default=None, help="override the config's output_dir (for example on Drive)")
    args = ap.parse_args()

    if args.limit is not None and args.limit < 1:
        ap.error("--limit must be at least 1")
    cfg = load_config(args.config)
    if args.output_dir:
        cfg = dataclasses.replace(cfg, output_dir=args.output_dir)
    records = load_records(cfg.data.split, cfg.data.splits_file)
    if args.limit is not None:
        records = records[: args.limit]
    cfg = dataclasses.replace(cfg, run_id=run_id_for(cfg.run_id, args.limit, args.lens, args.no_cache))
    lm = load_model(cfg.model, cfg.device)
    lens = None
    if not args.no_cache:
        if args.lens:
            from ddk.tuned_lens import load_lens

            lens = load_lens(args.lens, lm.model, lm.name, lm.revision)
            trained = (getattr(lens, "meta", None) or {}).get("model_precision")
            if trained != lm.precision:
                print(f"warning: tuned lens trained at {trained}, run is {lm.precision}. "
                      f"The manifest records lens_precision_matches_run: false", file=sys.stderr)
        else:
            lens = LogitLens(lm.model)
    print(f"{cfg.run_id}: {lm.name}@{lm.revision[:8]} on {lm.device} ({lm.dtype}), "
          f"{len(records)} questions, lens {lens.name if lens else 'none'}", file=sys.stderr)
    check = run(cfg, lm, records, lens=lens, do_cache=not args.no_cache)
    print(json.dumps(check))


if __name__ == "__main__":
    main()
