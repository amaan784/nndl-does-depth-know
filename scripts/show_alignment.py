"""Print the token alignment for one cached answer (plan step 7).

    python scripts/show_alignment.py --run-dir outputs/qwen25-1.5b_fp16_pilot [--question-id ID]

Without --question-id, picks the first multi-token answer whose first token is not its
first content token (leading article, quote or whitespace).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from ddk.cache import _ids, capture
from ddk.config import ModelConfig
from ddk.lens import LogitLens
from ddk.models import load_model


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--question-id")
    args = ap.parse_args()
    run = Path(args.run_dir)
    man = json.loads((run / "manifest.json").read_text())
    a = pd.read_parquet(run / "answers.parquet")
    if args.question_id:
        row = a[a.question_id == args.question_id].iloc[0]
    else:
        multi = a[(a.answer_token_end - a.answer_token_start >= 2) & (a.first_content_token_idx > a.answer_token_start)]
        row = (multi if len(multi) else a[a.answer_token_end - a.answer_token_start >= 2]).iloc[0]
    row = row.to_dict()

    lm = load_model(ModelConfig(name=man["model_name"], revision=man["model_revision"], precision=man["precision"]))
    tok = lm.tokenizer
    prompt, gen = _ids(row["prompt_token_ids"]), _ids(row["gen_token_ids"])
    if pd.isna(row["first_content_token_idx"]):
        raise SystemExit(f"{row['question_id']} has no content token ({row['trace_status']})")
    P, fc = len(prompt), int(row["first_content_token_idx"])

    print(f"question_id {row['question_id']}: {row['question']}")
    print(f"raw_output {row['raw_output']!r}  extracted {row['extracted_answer']!r}  correct_strict {row['correct_strict']}")
    print(f"prompt boundary (last 6 prompt tokens, P = {P}):")
    for k in range(P - 6, P):
        print(f"  pos {k:4d}  id {prompt[k]:7d}  {tok.decode([prompt[k]])!r}")
    print("generated tokens:")
    for j, t in enumerate(gen):
        tags = []
        if row["answer_token_start"] <= j < row["answer_token_end"]:
            tags.append("answer")
        if j == fc:
            tags.append("FIRST CONTENT")
        print(f"  j {j}  pos {P + j:4d}  id {t:7d}  {tok.decode([t])!r:14} predicted at pos {P + j - 1}  {' '.join(tags)}")

    acts = capture(lm.model, torch.tensor([prompt + gen], device=lm.model.device), [P + fc - 1])
    with torch.inference_mode():
        lens_logits = LogitLens(lm.model).logits(acts["resid"][-1], lm.num_layers)[0].float()
    model_logits = acts["_logits"][0].float()
    cached = pd.read_parquet(run / "token_layers.parquet")
    c = cached[(cached.question_id == row["question_id"]) & (cached.answer_token_index == fc) & (cached.layer == lm.num_layers)].iloc[0]
    print(f"first content token j = {fc}: generated {tok.decode([gen[fc]])!r}")
    print(f"  model output top     {tok.decode([int(model_logits.argmax())])!r}")
    print(f"  lens layer {lm.num_layers} top      {tok.decode([int(lens_logits.argmax())])!r}  max |logit diff| {float((lens_logits - model_logits).abs().max()):.4f}")
    print(f"  cache layer {lm.num_layers} top     {tok.decode([int(c.top_token_id)])!r}  p_gen_token {c.p_gen_token:.4f}  exp(token_logprob) {float(torch.tensor(row['token_logprobs'][fc]).exp()):.4f}")


if __name__ == "__main__":
    main()
