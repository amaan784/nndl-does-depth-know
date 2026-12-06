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
