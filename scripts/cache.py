"""Build the per-layer cache for a finished generation run.

    python scripts/cache.py --run-dir outputs/qwen25-1.5b_fp16_pilot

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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    man = json.loads((Path(args.run_dir) / "manifest.json").read_text())
    lm = load_model(ModelConfig(name=man["model_name"], revision=man["model_revision"], precision=man["precision"]), args.device)
    check = cache_run(args.run_dir, lm, LogitLens(lm.model), progress=tqdm)
    print(json.dumps(check))


if __name__ == "__main__":
    main()
