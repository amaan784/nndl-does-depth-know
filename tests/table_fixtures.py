"""synthetic feature tables for detector and scorer tests, not project results"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ddk.features import RECORD_COLUMNS, feature_columns


def synthetic_table(split, count, seed, num_layers=3, variants=("first_content", "last_token")) -> pd.DataFrame:
    """records where d tracks errors strongly, final_conf weakly and the rest not at all"""
    rng = np.random.default_rng(seed)
    correct = rng.integers(0, 2, size=count)
    records = []
    for variant in variants:
        for index in range(count):
            wrong = 1 - int(correct[index])
            record = {
                "run_id": "run0",
                "question_id": f"{split}{index:04d}",
                "sample_idx": 0,
                "split": split,
                "correct_strict": int(correct[index]),
                "correct_lenient": int(correct[index]),
                "variant": variant,
                "status": "ok",
                "n_tokens": 1,
                "token_index": 0,
            }
            for column in feature_columns(num_layers):
                record[column] = float(rng.uniform())
            record["d"] = 0.3 + 0.4 * wrong + float(rng.normal(0.0, 0.1))
            record["final_conf"] = 0.7 - 0.1 * wrong + float(rng.normal(0.0, 0.2))
            record["mean_logprob"] = float(rng.normal(-1.0, 0.5))
            records.append(record)
    table = pd.DataFrame(records)
    ordered = [*RECORD_COLUMNS, *feature_columns(num_layers), "mean_logprob"]
    return table[ordered]
