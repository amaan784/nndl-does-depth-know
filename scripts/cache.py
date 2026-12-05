"""Build the per-layer cache for a finished generation run.

    python scripts/cache.py --run-dir outputs/qwen25-1.5b_fp16_pilot [--lens lens_checkpoints/qwen25-1.5b]

Adds answer-token span columns to answers.parquet, writes token_layers.parquet and
alignment_check.json, and records the lens and cache commit in manifest.json.
Exits non-zero and writes no cache files if alignment is out of bounds.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tqdm import tqdm

from ddk.cache_run import cache_run
from ddk.config import ModelConfig
from ddk.lens import LogitLens
from ddk.models import load_model
from ddk.tuned_lens import load_lens


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--lens", default=None, help="tuned lens directory. Default: logit lens")
    ap.add_argument("--force", action="store_true", help="replace a cache built with a different lens")
    args = ap.parse_args()

    man = json.loads((Path(args.run_dir) / "manifest.json").read_text())
    lm = load_model(ModelConfig(name=man["model_name"], revision=man["model_revision"], precision=man["precision"]), args.device)
    lens = load_lens(args.lens, lm.model, lm.name, lm.revision) if args.lens else LogitLens(lm.model)
    previous = man.get("lens")
    if previous and previous != lens.name and not args.force:
        raise SystemExit(f"{args.run_dir} already holds a {previous}-lens cache. Copy the run directory "
                         f"for the {lens.name} lens (one token_layers file per lens), or pass --force")
    check = cache_run(args.run_dir, lm, lens, progress=tqdm)
    print(json.dumps(check))


if __name__ == "__main__":
    main()
