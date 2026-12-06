"""Cache a finished generation run: span columns, token_layers.parquet, alignment check."""

from __future__ import annotations

import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from ddk.cache import answer_span, cache_answer
from ddk.run import git_state

SPAN_COLUMNS = ["answer_token_start", "answer_token_end", "first_content_token_idx", "mean_answer_logprob", "trace_status"]
MAX_LOGIT_DIFF = 0.1  # last-layer lens vs model logits (fp16 resolution is about 0.016)
# Single-pass log p(generated token) vs the log prob recorded at generation. fp16 batch effects
# give rare outliers (pilot: max 0.043, 99th percentile 0.018), and int8 / large sampled batches
# may give more. A misalignment shifts nearly every token. So: a soft bound that only a small
# fraction of tokens may exceed, and a hard bound no token may exceed. A small floor on the
# allowed count keeps a single outlier from failing a short run (16 questions are about 60
# tokens, where 1% allows none). A shift still pushes nearly every token over.
GEN_DIFF_SOFT = 0.1
GEN_DIFF_MAX_FRACTION_OVER_SOFT = 0.01
GEN_DIFF_MIN_ALLOWED_OVER_SOFT = 2
GEN_DIFF_HARD = 1.0

# LLM.int8 picks fp16 outlier columns from all rows of each matmul input, so a token's result
# depends on the tokens computed with it. Generation (one new token per step) and the cache's
# single forward pass then differ well beyond fp16 noise. Colab T4, 64 pilot questions:
# max gen diff 1.01, 59 of 191 tokens over 0.1, cache top token = generated token for 173.
# For int8 the bound therefore tests what the check exists for, reading the right positions:
# a shift makes the top token match the generated one almost never and moves nearly every
# token past 0.1. The cache is an approximation of the generation pass, recorded as such.
INT8_MIN_TOP_AGREEMENT = 0.7
INT8_MAX_FRACTION_OVER_SOFT = 0.6


class AlignmentError(RuntimeError):
    pass


def _fsync(path: Path) -> None:
    with open(path, "rb+") as f:
        os.fsync(f.fileno())


def _atomic_parquet(df: pd.DataFrame, path: Path) -> None:
    """Write to a temp file, flush it to disk, then rename over the target."""
    tmp = path.with_name(path.name + ".tmp")
    df.to_parquet(tmp, index=False)
    _fsync(tmp)
    os.replace(tmp, path)


def _atomic_text(text: str, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    _fsync(tmp)
    os.replace(tmp, path)


def _max(values) -> float:
    """Max that propagates NaN (the builtin max silently drops it after the first element)."""
    vals = list(values)
    if any(math.isnan(v) for v in vals):
        return math.nan
    return max(vals, default=0.0)


def cache_frame(answers: pd.DataFrame, lm, lens, progress=lambda it: it) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Cache a frame of answer rows in memory.

    Returns (answers with span columns, token_layers rows, alignment stats). Writes nothing.
    """
    answers = answers.drop(columns=[c for c in SPAN_COLUMNS if c in answers.columns]).reset_index(drop=True)
    spans, rows = [], []
    stats = {"max_abs_logit_diff": 0.0, "max_gen_logprob_diff": 0.0, "max_top_minus_gen_logprob": 0.0,
             "gen_diff_over_soft": 0, "agree": 0, "total": 0}
    for rec in progress(answers.to_dict("records")):
        span = answer_span(lm.tokenizer, rec)
        spans.append(vars(span))
        res = cache_answer(lm, lens, rec, span)
        rows.extend(res.rows)
        if res.gen_tokens:
            stats["max_abs_logit_diff"] = _max([stats["max_abs_logit_diff"], res.max_abs_logit_diff])
            stats["max_top_minus_gen_logprob"] = _max([stats["max_top_minus_gen_logprob"], *res.top_minus_gen_logprob])
            stats["max_gen_logprob_diff"] = _max([stats["max_gen_logprob_diff"], *res.gen_logprob_diff])
            stats["gen_diff_over_soft"] += sum(not (d <= GEN_DIFF_SOFT) for d in res.gen_logprob_diff)
            stats["agree"] += sum(a == b for a, b in zip(res.model_top, res.gen_tokens))
            stats["total"] += len(res.gen_tokens)
    span_df = pd.DataFrame(spans, columns=SPAN_COLUMNS)
    span_df["first_content_token_idx"] = span_df["first_content_token_idx"].astype("Int64")
    return pd.concat([answers, span_df], axis=1), pd.DataFrame(rows), stats


def merge_stats(parts: list[dict]) -> dict:
    return {
        "max_abs_logit_diff": _max(p["max_abs_logit_diff"] for p in parts),
        "max_top_minus_gen_logprob": _max(p["max_top_minus_gen_logprob"] for p in parts),
        "max_gen_logprob_diff": _max(p["max_gen_logprob_diff"] for p in parts),
        "gen_diff_over_soft": sum(p["gen_diff_over_soft"] for p in parts),
        "agree": sum(p["agree"] for p in parts),
        "total": sum(p["total"] for p in parts),
    }


def alignment_check(stats: dict, answers: pd.DataFrame, lens_name: str, precision: str = "fp16",
                    max_logit_diff: float = MAX_LOGIT_DIFF,
                    soft: float = GEN_DIFF_SOFT, max_fraction: float = GEN_DIFF_MAX_FRACTION_OVER_SOFT,
                    hard: float = GEN_DIFF_HARD, min_allowed: int = GEN_DIFF_MIN_ALLOWED_OVER_SOFT) -> dict:
    """Two bounds, valid for greedy and sampled runs alike.

    1. The last-layer lens reproduces the model's output logits.
    2. At cached positions, the single forward pass gives the generated token the log prob
       recorded during generation: no token more than `hard` away and at most
       max(`max_fraction` of tokens, `min_allowed` tokens) more than `soft` away. Reading the wrong position breaks this for nearly
       every token.
    Any non-finite statistic fails the check.
    int8 (profile "int8_approximate"): bound 2 is replaced by a position test. At least
    INT8_MIN_TOP_AGREEMENT of tokens have the cache's top token equal to the generated one
    (int8 runs are greedy), and at most INT8_MAX_FRACTION_OVER_SOFT are more than `soft` away.
    The hard bound is reported, not enforced. See the note at INT8_MIN_TOP_AGREEMENT.
    max_top_minus_gen_logprob is reported for greedy runs (0 except at fp16 near-ties) but
    not bounded, because sampled tokens are not argmax.
    """
    check = {
        "lens": lens_name,
        "lens_vs_model_max_abs_logit_diff": stats["max_abs_logit_diff"],
        "model_top_equals_generated": stats["agree"],
        "answer_tokens": stats["total"],
        "max_gen_logprob_diff": stats["max_gen_logprob_diff"],
        "gen_diff_over_soft": stats["gen_diff_over_soft"],
        "max_top_minus_gen_logprob": stats["max_top_minus_gen_logprob"],
        "bounds": {"max_logit_diff": max_logit_diff, "gen_diff_soft": soft,
                   "gen_diff_max_fraction_over_soft": max_fraction, "gen_diff_min_allowed_over_soft": min_allowed,
                   "gen_diff_hard": hard},
        "trace_status": {k: int(v) for k, v in answers["trace_status"].value_counts().items()},
    }
    if precision == "int8":
        agreement = stats["agree"] / stats["total"] if stats["total"] else float("nan")
        check["profile"] = "int8_approximate"
        check["top_agreement"] = round(agreement, 4) if math.isfinite(agreement) else None
        check["bounds"] = {"max_logit_diff": max_logit_diff, "gen_diff_soft": soft,
                           "min_top_agreement": INT8_MIN_TOP_AGREEMENT,
                           "max_fraction_over_soft": INT8_MAX_FRACTION_OVER_SOFT}
        check["passed"] = bool(
            math.isfinite(stats["max_abs_logit_diff"]) and math.isfinite(stats["max_gen_logprob_diff"])
            and stats["max_abs_logit_diff"] <= max_logit_diff
            and agreement >= INT8_MIN_TOP_AGREEMENT
            and stats["gen_diff_over_soft"] <= INT8_MAX_FRACTION_OVER_SOFT * stats["total"]
        )
        return check
    check["profile"] = "exact"
    finite = all(math.isfinite(stats[k]) for k in ("max_abs_logit_diff", "max_gen_logprob_diff", "max_top_minus_gen_logprob"))
    allowed = max(max_fraction * stats["total"], min_allowed)
    check["passed"] = bool(
        finite
        and stats["max_abs_logit_diff"] <= max_logit_diff
        and stats["max_gen_logprob_diff"] <= hard
        and stats["gen_diff_over_soft"] <= allowed
    )
    return check


def lens_precision_fields(lm, lens) -> dict:
    """A tuned lens is trained at one precision. Applied to another (an fp16 lens on an int8 or
    int4 run) it is an approximation, which the manifest states outright."""
    trained = (getattr(lens, "meta", None) or {}).get("model_precision")
    if trained is None:  # logit lens: no training
        return {"lens_precision": None, "lens_precision_matches_run": True}
    return {"lens_precision": trained, "lens_precision_matches_run": trained == lm.precision}


def cache_manifest_fields(lm, lens, n_layer_rows: int) -> dict:
    git = git_state()
    return {
        "lens": lens.name,
        "lens_meta": getattr(lens, "meta", None),
        **lens_precision_fields(lm, lens),
        "token_layers_rows": n_layer_rows,
        "cache_device": str(lm.model.device),
        "cache_finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "cache_git_commit": git["git_commit"],
        "cache_git_dirty": git["git_dirty"],
    }


def cache_run(run_dir: str | Path, lm, lens, progress=lambda it: it) -> dict:
    """Build the cache for one run directory. Re-running replaces earlier cache outputs.

    Writes nothing but alignment_check.json if the alignment bounds are exceeded.
    """
    run = Path(run_dir)
    answers = pd.read_parquet(run / "answers.parquet")
    if answers.empty:
        raise ValueError(f"{run / 'answers.parquet'} has no rows")
    answers, layers, stats = cache_frame(answers, lm, lens, progress)
    check = alignment_check(stats, answers, lens.name, getattr(lm, "precision", "fp16"))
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
