"""Build the per-layer cache for a finished generation run.

    python scripts/cache.py --run-dir outputs/qwen25-1.5b_fp16_pilot

Adds answer-token span columns to answers.parquet, writes token_layers.parquet and
alignment_check.json, and records the lens in manifest.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from ddk.cache import answer_span, cache_answer, model_output_check
from ddk.config import ModelConfig
from ddk.lens import LogitLens
from ddk.models import load_model


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    run = Path(args.run_dir)
    man = json.loads((run / "manifest.json").read_text())
    answers = pd.read_parquet(run / "answers.parquet")
    lm = load_model(ModelConfig(name=man["model_name"], revision=man["model_revision"], precision=man["precision"]), args.device)
    lens = LogitLens(lm.model)

    spans, rows = [], []
    max_diff, max_gap, agree, total = 0.0, 0.0, 0, 0
    for rec in tqdm(answers.to_dict("records")):
        span = answer_span(lm.tokenizer, rec)
        spans.append(vars(span))
        rows.extend(cache_answer(lm, lens, rec, span))
        if span.trace_status != "empty_answer":
            chk = model_output_check(lm, lens, rec, span)
            max_diff = max(max_diff, chk["max_abs_logit_diff"])
            max_gap = max([max_gap, *chk["top_minus_gen_logprob"]])
            agree += sum(a == b for a, b in zip(chk["model_top"], chk["gen_tokens"]))
            total += len(chk["gen_tokens"])

    answers = pd.concat([answers.drop(columns=[c for c in spans[0] if c in answers], errors="ignore"), pd.DataFrame(spans)], axis=1)
    layers = pd.DataFrame(rows)
    answers.to_parquet(run / "answers.parquet", index=False)
    layers.to_parquet(run / "token_layers.parquet", index=False)

    check = {
        "lens_vs_model_max_abs_logit_diff": max_diff,
        "model_top_equals_generated": agree,
        "answer_tokens": total,
        "max_top_minus_gen_logprob": max_gap,
        "trace_status": {k: int(v) for k, v in answers["trace_status"].value_counts().items()},
    }
    (run / "alignment_check.json").write_text(json.dumps(check, indent=2) + "\n")
    man.update(lens=lens.name, token_layers_rows=len(layers), cache_device=lm.device)
    (run / "manifest.json").write_text(json.dumps(man, indent=2) + "\n")
    print(json.dumps(check))


if __name__ == "__main__":
    main()
