"""the pilot gate: row counts, d by correctness and a first auroc table on 200 questions"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from ddk.baselines import baseline_risk, candidate_feature_sets
from ddk.detector import LABEL, common_ok_ids, compare_on_validation, restrict_to_keys
from ddk.features import ANSWER_KEY, VARIANTS, status_counts
from ddk.metrics import auroc

CASE_COLUMNS = ["question", "extracted_answer", "matched_alias"]


def layers_in(table: pd.DataFrame) -> int:
    count = 0
    for column in table.columns:
        if column.startswith("traj_"):
            count += 1
    return count


def row_counts(table: pd.DataFrame, label: str = LABEL) -> dict:
    """answers per split with their wrong counts, and records per variant and status"""
    answers = table.drop_duplicates(ANSWER_KEY)
    by_split = {}
    for split, rows in answers.groupby("split"):
        by_split[split] = {"answers": len(rows), "wrong": int((rows[label] == 0).sum())}
    records_per_variant = {}
    for variant, rows in table.groupby("variant"):
        records_per_variant[variant] = len(rows)
    return {
        "answers": len(answers),
        "by_split": by_split,
        "records_per_variant": records_per_variant,
        "one_record_per_answer": set(records_per_variant.values()) == {len(answers)},
        "status_counts": status_counts(table).to_dict("records"),
    }


def d_histogram(table: pd.DataFrame, variants, label: str = LABEL) -> pd.DataFrame:
    """counts of each depth d = k / layers for correct and wrong answers, ok records only"""
    num_layers = layers_in(table)
    rows = []
    for variant in variants:
        usable = table[(table["variant"] == variant) & (table["status"] == "ok")]
        # d is a whole number of layers over the layer count, so round to that number
        layer_index = np.rint(usable["d"].to_numpy() * num_layers).astype(int)
        correct = usable[label].to_numpy()
        for k in range(1, num_layers + 1):
            at_layer = layer_index == k
            rows.append({
                "variant": variant,
                "d": k / num_layers,
                "correct": int((at_layer & (correct == 1)).sum()),
                "wrong": int((at_layer & (correct == 0)).sum()),
            })
    return pd.DataFrame(rows)


def plot_d_histogram(counts: pd.DataFrame, path: str | Path) -> None:
    """one panel per variant, bars give the share of each class settling at each depth"""
    variants = list(dict.fromkeys(counts["variant"].tolist()))
    figure = Figure(figsize=(3.2 * len(variants), 2.6))
    axes = figure.subplots(1, len(variants), squeeze=False)[0]
    for axis, variant in zip(axes, variants):
        rows = counts[counts["variant"] == variant]
        width = 0.4 / len(rows)
        for offset, column in ((-width / 2, "correct"), (width / 2, "wrong")):
            total = rows[column].sum()
            shares = rows[column] / total if total else rows[column] * 0.0
            axis.bar(rows["d"] + offset, shares, width=width, label=f"{column} (n={total})")
        axis.set_title(variant)
        axis.set_xlabel("convergence depth d")
    axes[0].set_ylabel("share of answers")
    axes[0].legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(path)


def pilot_auroc_table(table: pd.DataFrame, variants, label: str = LABEL) -> pd.DataFrame:
    """every candidate fitted on the pilot's fit questions and scored on its val questions

    unfitted confidence and log prob baselines are added on the same validation answers
    """
    fit_table = table[table["split"] == "fit"]
    val_table = table[table["split"] == "val"]
    if fit_table.empty or val_table.empty:
        raise ValueError("the pilot table needs both fit and val records, build it with resolved splits")
    sets = candidate_feature_sets(layers_in(table))
    comparison, _ = compare_on_validation(fit_table, val_table, sets, variants, label)
    comparison["fitted"] = True

    val_keys = common_ok_ids(val_table, variants)
    unfitted = []
    for variant in variants:
        rows = restrict_to_keys(val_table, variant, val_keys)
        for name in ("confidence", "logprob"):
            unfitted.append({
                "variant": variant,
                "feature_set": f"{name} (unfitted)",
                "n_features": 1,
                "n_fit": 0,
                "n_val": len(rows),
                "val_auroc": auroc(baseline_risk(rows, name).to_numpy(), rows[label].to_numpy()),
                "fitted": False,
            })
    return pd.concat([pd.DataFrame(unfitted), comparison], ignore_index=True)


def surprising_cases(table: pd.DataFrame, answers: pd.DataFrame, variant: str, count: int = 5,
                     label: str = LABEL) -> pd.DataFrame:
    """confident wrong answers and late-settling correct answers, to inspect with adit"""
    usable = table[(table["variant"] == variant) & (table["status"] == "ok")]
    wrong = usable[usable[label] == 0].sort_values(["final_conf", "question_id"], ascending=[False, True])
    late = usable[usable[label] == 1].sort_values(["d", "question_id"], ascending=[False, True])
    picked = pd.concat([
        wrong.head(count).assign(case="confident but wrong"),
        late.head(count).assign(case="correct but settles late"),
    ])
    keep = [*ANSWER_KEY, "case", label, "final_conf", "d", "f", "r"]
    text_columns = []
    for column in CASE_COLUMNS:
        if column in answers.columns:
            text_columns.append(column)
    text = answers[[*ANSWER_KEY, *text_columns]]
    return picked[keep].merge(text, on=ANSWER_KEY, how="left").reset_index(drop=True)


def write_pilot_report(run_dir: str | Path, out_dir: str | Path, features_dir: str | Path | None = None,
                       variants=VARIANTS, case_variant: str = "first_content") -> dict:
    """write the pilot summary, auroc table, d histogram and cases for one model's pilot"""
    run = Path(run_dir)
    features = Path(features_dir) if features_dir is not None else run
    out = Path(out_dir)
    table = pd.read_parquet(features / "features.parquet")
    meta = json.loads((features / "features_meta.json").read_text())
    answers = pd.read_parquet(run / "answers.parquet")

    out.mkdir(parents=True, exist_ok=True)
    counts = d_histogram(table, variants)
    counts.to_csv(out / "d_histogram.csv", index=False)
    plot_d_histogram(counts, out / "d_histogram.pdf")
    pilot_auroc_table(table, variants).to_csv(out / "pilot_auroc.csv", index=False)
    surprising_cases(table, answers, case_variant).to_csv(out / "pilot_cases.csv", index=False)
    summary = {"source": meta["source"], "entropy_source": meta.get("entropy_source"), **row_counts(table)}
    (out / "pilot_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
