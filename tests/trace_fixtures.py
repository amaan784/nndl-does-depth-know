"""synthetic token_layers rows in cache schema v1, so feature tests need no model"""

from __future__ import annotations

import pandas as pd

# token ids for the plan's worked example
LYON = 101
PARIS = 102


def layer_rows(question_id, token_index, top_tokens, p_final, run_id="run0", sample_idx=0,
               entropies=None) -> pd.DataFrame:
    """token_layers rows for one answer token, one row per layer in layer order"""
    final_token = top_tokens[-1]
    rows = []
    for position, top_token in enumerate(top_tokens):
        layer = position + 1
        if entropies is None:
            # distinct values per family so a mixed-up column shows in a test
            resid_entropy = 1.0 * layer
            attn_entropy = 2.0 * layer
            mlp_entropy = 3.0 * layer
        else:
            resid_entropy, attn_entropy, mlp_entropy = entropies[position]
        prob_final = p_final[position]
        rows.append(
            {
                "run_id": run_id,
                "question_id": question_id,
                "sample_idx": sample_idx,
                "answer_token_index": token_index,
                "layer": layer,
                "lens": "logit",
                "gen_token_id": final_token,
                "final_top_token_id": final_token,
                "top_token_id": top_token,
                "p_top": max(prob_final, 1.0 - prob_final),
                "p_final_token": prob_final,
                "p_gen_token": prob_final,
                "entropy_resid": resid_entropy,
                "entropy_attn": attn_entropy,
                "entropy_mlp": mlp_entropy,
            }
        )
    return pd.DataFrame(rows)


def ex01_rows() -> pd.DataFrame:
    """plan example: top tokens lyon, paris, paris with p(paris) 0.20, 0.55, 0.80"""
    return layer_rows("ex01", 0, [LYON, PARIS, PARIS], [0.20, 0.55, 0.80])


def answer_row(question_id, start, end, first_content, correct=1, split="fit", trace_status="ok",
               run_id="run0", sample_idx=0, mean_logprob=-0.5) -> dict:
    """the answers.parquet columns the feature code reads"""
    return {
        "run_id": run_id,
        "question_id": question_id,
        "sample_idx": sample_idx,
        "split": split,
        "answer_token_start": start,
        "answer_token_end": end,
        "first_content_token_idx": first_content,
        "trace_status": trace_status,
        "mean_answer_logprob": mean_logprob,
        "correct_strict": correct,
        "correct_lenient": correct,
    }


def beatles_rows() -> pd.DataFrame:
    """ex03 answers the beatles as an article token and two content tokens, three layers each"""
    the_token = layer_rows("ex03", 0, [7, 8, 9], [0.1, 0.2, 0.3])
    beat_token = layer_rows("ex03", 1, [5, 5, 6], [0.3, 0.4, 0.6])
    les_token = layer_rows("ex03", 2, [4, 4, 4], [0.7, 0.8, 0.9])
    return pd.concat([the_token, beat_token, les_token], ignore_index=True)


def small_cache() -> tuple[pd.DataFrame, pd.DataFrame]:
    """answers and token_layers for ex01 (one token) and ex03 (three tokens)"""
    answers = pd.DataFrame([answer_row("ex01", 0, 1, 0), answer_row("ex03", 0, 3, 1, correct=0)])
    answers["first_content_token_idx"] = answers["first_content_token_idx"].astype("Int64")
    token_layers = pd.concat([ex01_rows(), beatles_rows()], ignore_index=True)
    return answers, token_layers
