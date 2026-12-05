"""Train a tuned lens for one model on the `lens` split (TriviaQA train, disjoint from experiments).

    python scripts/train_lens.py --config configs/qwen_fp16_pilot.yaml --out lens_checkpoints/qwen25-1.5b
    python scripts/train_lens.py --config configs/smollm2_fp16_pilot.yaml --out lens_checkpoints/smollm2-1.7b

On Colab, point --out at Drive. Prints per-layer held-out KL for the logit and tuned lens
and fails if the tuned lens is not better at every layer below the last.
"""

from __future__ import annotations

import argparse
import time

from ddk.config import load_config
from ddk.data.triviaqa import load_records
from ddk.lens import LogitLens
from ddk.models import load_model
from ddk.tuned_lens import (
    TrainConfig,
    load_lens,
    per_layer_kl,
    save_lens,
    split_holdout,
    train_meta,
    train_tuned_lens,
    training_texts,
)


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
    records = load_records("lens", run_cfg.data.splits_file)[: args.limit]
    train, held = split_holdout(records, cfg.holdout_frac, cfg.seed)
    train_texts, held_texts = training_texts(train, lm.tokenizer), training_texts(held, lm.tokenizer)
    print(f"{lm.name}@{lm.revision[:8]} on {lm.device}: {len(train)} train, {len(held)} held-out prompts")

    t0 = time.time()
    lens = train_tuned_lens(lm.model, lm.tokenizer, train_texts, cfg)
    print(f"trained in {time.time() - t0:.0f}s")

    kl_logit = per_layer_kl(lm.model, lm.tokenizer, LogitLens(lm.model), held_texts, cfg)
    kl_tuned = per_layer_kl(lm.model, lm.tokenizer, lens, held_texts, cfg)
    print("layer  KL logit  KL tuned")
    for l, (a, b) in enumerate(zip(kl_logit, kl_tuned), 1):
        print(f"{l:5d}  {a:8.4f}  {b:8.4f}")

    meta = train_meta(lm, [r["question_id"] for r in train], [r["question_id"] for r in held], cfg, kl_logit, kl_tuned)
    save_lens(lens, args.out, meta)
    reloaded = load_lens(args.out, lm.model, lm.name, lm.revision)
    check = per_layer_kl(lm.model, lm.tokenizer, reloaded, held_texts[: cfg.batch_size], cfg)
    print(f"saved to {args.out}, reload check KL layer 1: {check[0]:.4f}")
    worse = [l for l, (a, b) in enumerate(zip(kl_logit[:-1], kl_tuned[:-1]), 1) if b >= a]
    if worse:
        raise SystemExit(f"tuned lens not better than logit lens at layers {worse}")


if __name__ == "__main__":
    main()
