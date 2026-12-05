"""Generate and grade answers for one run config.

    python scripts/generate.py --config configs/qwen_fp16_pilot.yaml [--limit 20] [--batch-size 8]

Writes <output_dir>/<run_id>/answers.parquet, manifest.json and run_config.yaml.
Run from the repo root. Checkpointing and resume come with the runner PR.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from ddk.config import load_config, save_config
from ddk.data.triviaqa import load_records
from ddk.generate import generate_batch
from ddk.models import load_model
from ddk.run import answer_row, manifest, run_start


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--limit", type=int, default=None, help="first N questions only (smoke tests)")
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()

    start = run_start()
    cfg = load_config(args.config)
    records = load_records(cfg.data.split, cfg.data.splits_file)[: args.limit]

    import torch

    torch.manual_seed(cfg.seed)
    lm = load_model(cfg.model, cfg.device)
    info = {k: getattr(lm, k) for k in ("name", "revision", "precision", "device", "dtype", "num_layers", "hub_generation_config")}
    print(f"{lm.name}@{lm.revision[:8]} on {lm.device} ({lm.dtype}), {len(records)} questions")

    rows = []
    for i in tqdm(range(0, len(records), args.batch_size)):
        batch = records[i : i + args.batch_size]
        outs = generate_batch(lm, [r["question"] for r in batch], cfg.decoding)
        for rec, samples in zip(batch, outs):
            rows.extend(answer_row(cfg, info, rec, s) for s in samples)

    out_dir = Path(cfg.output_dir) / cfg.run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_parquet(out_dir / "answers.parquet", index=False)
    save_config(cfg, out_dir / "run_config.yaml")
    (out_dir / "manifest.json").write_text(json.dumps(manifest(cfg, info, args.batch_size, len(records), start), indent=2) + "\n")
    print(f"wrote {len(df)} rows to {out_dir}. strict acc {df.correct_strict.mean():.3f}, lenient {df.correct_lenient.mean():.3f}")
    print(df.stopped_by.value_counts().to_dict())


if __name__ == "__main__":
    main()
