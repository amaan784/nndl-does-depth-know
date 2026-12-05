"""Cache a finished generation run: span columns, token_layers.parquet, alignment check."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from ddk.cache import answer_span, cache_answer
from ddk.run import git_state

SPAN_COLUMNS = ["answer_token_start", "answer_token_end", "first_content_token_idx", "mean_answer_logprob", "trace_status"]
MAX_LOGIT_DIFF = 0.1  # last-layer lens vs model logits (fp16 resolution is about 0.016)
MAX_TOP_GEN_GAP = 0.05  # single-pass argmax may differ from the generated token only at near-ties


class AlignmentError(RuntimeError):
    pass


def _atomic_parquet(df: pd.DataFrame, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def _atomic_text(text: str, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def cache_run(run_dir: str | Path, lm, lens, progress=lambda it: it,
              max_logit_diff: float = MAX_LOGIT_DIFF, max_gap: float = MAX_TOP_GEN_GAP) -> dict:
    """Build the cache for one run directory. Re-running replaces earlier cache outputs.

    Writes nothing but alignment_check.json if the alignment bounds are exceeded.
    """
    run = Path(run_dir)
    answers = pd.read_parquet(run / "answers.parquet")
    if answers.empty:
        raise ValueError(f"{run / 'answers.parquet'} has no rows")
    answers = answers.drop(columns=[c for c in SPAN_COLUMNS if c in answers.columns])

    spans, rows = [], []
    max_diff, max_seen_gap, agree, total = 0.0, 0.0, 0, 0
    for rec in progress(answers.to_dict("records")):
        span = answer_span(lm.tokenizer, rec)
        spans.append(vars(span))
        res = cache_answer(lm, lens, rec, span)
        rows.extend(res.rows)
        if res.gen_tokens:
            max_diff = max(max_diff, res.max_abs_logit_diff)
            max_seen_gap = max([max_seen_gap, *res.top_minus_gen_logprob])
            agree += sum(a == b for a, b in zip(res.model_top, res.gen_tokens))
            total += len(res.gen_tokens)

    span_df = pd.DataFrame(spans, columns=SPAN_COLUMNS)
    span_df["first_content_token_idx"] = span_df["first_content_token_idx"].astype("Int64")
    answers = pd.concat([answers.reset_index(drop=True), span_df], axis=1)
    layers = pd.DataFrame(rows)

    check = {
        "lens": lens.name,
        "lens_vs_model_max_abs_logit_diff": max_diff,
        "model_top_equals_generated": agree,
        "answer_tokens": total,
        "max_top_minus_gen_logprob": max_seen_gap,
        "bounds": {"max_logit_diff": max_logit_diff, "max_top_minus_gen_logprob": max_gap},
        "trace_status": {k: int(v) for k, v in answers["trace_status"].value_counts().items()},
    }
    check["passed"] = max_diff <= max_logit_diff and max_seen_gap <= max_gap
    _atomic_text(json.dumps(check, indent=2) + "\n", run / "alignment_check.json")
    if not check["passed"]:
        raise AlignmentError(f"alignment out of bounds, nothing written: {check}")

    _atomic_parquet(layers, run / "token_layers.parquet")
    _atomic_parquet(answers, run / "answers.parquet")
    man_path = run / "manifest.json"
    man = json.loads(man_path.read_text())
    git = git_state()
    man.update(
        lens=lens.name,
        lens_meta=getattr(lens, "meta", None),
        token_layers_rows=len(layers),
        cache_device=str(lm.model.device),
        cache_finished_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        cache_git_commit=git["git_commit"],
        cache_git_dirty=git["git_dirty"],
    )
    _atomic_text(json.dumps(man, indent=2) + "\n", man_path)
    return check
