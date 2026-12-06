"""Train a tuned lens for one model on the `lens` split (TriviaQA train, disjoint from experiments).

    python scripts/train_lens.py --config configs/qwen_fp16_pilot.yaml --out lens_checkpoints/qwen25-1.5b
    python scripts/train_lens.py --config configs/smollm2_fp16_pilot.yaml --out lens_checkpoints/smollm2-1.7b

On Colab, point --out at Drive. Prints per-layer held-out KL for the logit and tuned lens
and fails if the tuned lens is not better at every layer below the last.
"""

from __future__ import annotations

import argparse
import dataclasses
import shutil
import tempfile
import time
from pathlib import Path

from ddk.config import load_config
from ddk.data.triviaqa import load_records
from ddk.lens import LogitLens
from ddk.models import load_model
from ddk.run import sha256_file
from ddk.tuned_lens import (
    TrainConfig,
    load_lens,
    shared_prefix_len,
    per_layer_kl,
    save_lens,
    split_holdout,
    train_meta,
    train_tuned_lens,
    training_texts,
)


def enable_tf32(device) -> bool:
    """TF32 float32 matmuls on CUDA (A100, L4, newer). Several times faster for the float32 head.

    Lens training only. Generation and caching run in fp16 and are unaffected. MPS and CPU ignore it.
    """
    import torch

    if str(device).startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = True
        return True
    return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="run config naming the model and revision")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--positions-per-batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--limit", type=int, default=None, help="use only the first N lens questions (smoke tests)")
    args = ap.parse_args()

    run_cfg = load_config(args.config)
    cfg = TrainConfig(epochs=args.epochs, batch_size=args.batch_size,
                      positions_per_batch=args.positions_per_batch, lr=args.lr, seed=run_cfg.seed)
    lm = load_model(run_cfg.model, run_cfg.device)
    tf32 = enable_tf32(lm.device)
    records = load_records("lens", run_cfg.data.splits_file)[: args.limit]
    train, held = split_holdout(records, cfg.holdout_frac, cfg.seed)
    if not train or not held:
        raise SystemExit(f"need training and held-out prompts, got {len(train)} and {len(held)}")
    train_texts, held_texts = training_texts(train, lm.tokenizer), training_texts(held, lm.tokenizer)
    cfg = dataclasses.replace(cfg, prefix_len=shared_prefix_len(lm.tokenizer, train_texts + held_texts))
    print(f"{lm.name}@{lm.revision[:8]} on {lm.device}: {len(train)} train, {len(held)} held-out prompts, "
          f"masking {cfg.prefix_len} shared template tokens")

    t0 = time.time()
    lens = train_tuned_lens(lm.model, lm.tokenizer, train_texts, cfg)
    print(f"trained in {time.time() - t0:.0f}s")

    kl_logit = per_layer_kl(lm.model, lm.tokenizer, LogitLens(lm.model), held_texts, cfg)
    kl_tuned = per_layer_kl(lm.model, lm.tokenizer, lens, held_texts, cfg)
    print("layer  KL logit  KL tuned")
    for l, (a, b) in enumerate(zip(kl_logit, kl_tuned), 1):
        print(f"{l:5d}  {a:8.4f}  {b:8.4f}")

    meta = train_meta(lm, [r["question_id"] for r in train], [r["question_id"] for r in held], cfg, kl_logit, kl_tuned)
    meta["splits_file_sha256"] = sha256_file(run_cfg.data.splits_file)
    meta["tf32"] = tf32
    if not meta["passed"]:
        worse = [l for l, (a, b) in enumerate(zip(kl_logit[:-1], kl_tuned[:-1]), 1) if b >= a]
        raise SystemExit(f"tuned lens not better than logit lens at layers {worse}. Nothing saved")

    # Save to a temporary directory, verify the reload reproduces the held-out KL, then move into place.
    tmp = Path(tempfile.mkdtemp(prefix="lens_", dir=Path(args.out).parent if Path(args.out).parent.exists() else None))
    save_lens(lens, tmp, meta)
    reloaded = load_lens(tmp, lm.model, lm.name, lm.revision)
    again = per_layer_kl(lm.model, lm.tokenizer, reloaded, held_texts, cfg)
    if any(abs(a - b) > 1e-4 * max(1.0, abs(a)) for a, b in zip(kl_tuned, again)):
        shutil.rmtree(tmp)
        raise SystemExit(f"reloaded lens does not reproduce held-out KL: {kl_tuned} vs {again}")
    if Path(args.out).exists():
        shutil.rmtree(args.out)
    shutil.move(str(tmp), args.out)
    print(f"saved to {args.out}, reload reproduces held-out KL at every layer")


if __name__ == "__main__":
    main()
