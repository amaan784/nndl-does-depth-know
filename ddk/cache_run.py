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
MAX_GEN_LOGPROB_DIFF = 0.1  # single-pass log p(generated token) vs the log prob recorded at generation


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


def cache_frame(answers: pd.DataFrame, lm, lens, progress=lambda it: it) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Cache a frame of answer rows in memory.

    Returns (answers with span columns, token_layers rows, alignment stats). Writes nothing.
    """
    answers = answers.drop(columns=[c for c in SPAN_COLUMNS if c in answers.columns]).reset_index(drop=True)
    spans, rows = [], []
    stats = {"max_abs_logit_diff": 0.0, "max_gen_logprob_diff": 0.0, "max_top_minus_gen_logprob": 0.0, "agree": 0, "total": 0}
    for rec in progress(answers.to_dict("records")):
        span = answer_span(lm.tokenizer, rec)
        spans.append(vars(span))
        res = cache_answer(lm, lens, rec, span)
        rows.extend(res.rows)
        if res.gen_tokens:
            stats["max_abs_logit_diff"] = max(stats["max_abs_logit_diff"], res.max_abs_logit_diff)
            stats["max_top_minus_gen_logprob"] = max([stats["max_top_minus_gen_logprob"], *res.top_minus_gen_logprob])
            stats["max_gen_logprob_diff"] = max([stats["max_gen_logprob_diff"], *res.gen_logprob_diff])
            stats["agree"] += sum(a == b for a, b in zip(res.model_top, res.gen_tokens))
            stats["total"] += len(res.gen_tokens)
    span_df = pd.DataFrame(spans, columns=SPAN_COLUMNS)
    span_df["first_content_token_idx"] = span_df["first_content_token_idx"].astype("Int64")
    return pd.concat([answers, span_df], axis=1), pd.DataFrame(rows), stats


def merge_stats(parts: list[dict]) -> dict:
    return {
        "max_abs_logit_diff": max((p["max_abs_logit_diff"] for p in parts), default=0.0),
        "max_top_minus_gen_logprob": max((p["max_top_minus_gen_logprob"] for p in parts), default=0.0),
        "max_gen_logprob_diff": max((p["max_gen_logprob_diff"] for p in parts), default=0.0),
        "agree": sum(p["agree"] for p in parts),
        "total": sum(p["total"] for p in parts),
    }


def alignment_check(stats: dict, answers: pd.DataFrame, lens_name: str,
                    max_logit_diff: float = MAX_LOGIT_DIFF, max_gen_diff: float = MAX_GEN_LOGPROB_DIFF) -> dict:
    """Two bounds, valid for greedy and sampled runs alike.

    1. The last-layer lens reproduces the model's output logits.
    2. At every cached position, the single forward pass gives the generated token the log
       prob recorded during generation. Reading the wrong position breaks this.
    max_top_minus_gen_logprob is reported for greedy runs (0 except at fp16 near-ties) but
    not bounded, because sampled tokens are not argmax.
    """
    check = {
        "lens": lens_name,
        "lens_vs_model_max_abs_logit_diff": stats["max_abs_logit_diff"],
        "model_top_equals_generated": stats["agree"],
        "answer_tokens": stats["total"],
        "max_gen_logprob_diff": stats["max_gen_logprob_diff"],
        "max_top_minus_gen_logprob": stats["max_top_minus_gen_logprob"],
        "bounds": {"max_logit_diff": max_logit_diff, "max_gen_logprob_diff": max_gen_diff},
        "trace_status": {k: int(v) for k, v in answers["trace_status"].value_counts().items()},
    }
    check["passed"] = stats["max_abs_logit_diff"] <= max_logit_diff and stats["max_gen_logprob_diff"] <= max_gen_diff
    return check


def cache_manifest_fields(lm, lens, n_layer_rows: int) -> dict:
    git = git_state()
    return {
        "lens": lens.name,
        "lens_meta": getattr(lens, "meta", None),
        "token_layers_rows": n_layer_rows,
        "cache_device": str(lm.model.device),
        "cache_finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "cache_git_commit": git["git_commit"],
        "cache_git_dirty": git["git_dirty"],
    }


def cache_run(run_dir: str | Path, lm, lens, progress=lambda it: it,
              max_logit_diff: float = MAX_LOGIT_DIFF, max_gen_diff: float = MAX_GEN_LOGPROB_DIFF) -> dict:
    """Build the cache for one run directory. Re-running replaces earlier cache outputs.

    Writes nothing but alignment_check.json if the alignment bounds are exceeded.
    """
    run = Path(run_dir)
    answers = pd.read_parquet(run / "answers.parquet")
    if answers.empty:
        raise ValueError(f"{run / 'answers.parquet'} has no rows")
    answers, layers, stats = cache_frame(answers, lm, lens, progress)
    check = alignment_check(stats, answers, lens.name, max_logit_diff, max_gen_diff)
    _atomic_text(json.dumps(check, indent=2) + "\n", run / "alignment_check.json")
    if not check["passed"]:
        raise AlignmentError(f"alignment out of bounds, nothing written: {check}")

    _atomic_parquet(layers, run / "token_layers.parquet")
    _atomic_parquet(answers, run / "answers.parquet")
    man_path = run / "manifest.json"
    man = json.loads(man_path.read_text())
    man.update(cache_manifest_fields(lm, lens, len(layers)))
    _atomic_text(json.dumps(man, indent=2) + "\n", man_path)
    return check
