"""the pilot gate report on synthetic records, not on project results"""

import json

import numpy as np
import pandas as pd
import pytest

from ddk.features import VARIANTS
from ddk.metrics import auroc
from ddk.pilot import d_histogram, pilot_auroc_table, plot_d_histogram, row_counts, surprising_cases, write_pilot_report
from table_fixtures import synthetic_table


def pilot_table():
    fit_table = synthetic_table("fit", 60, seed=1, variants=VARIANTS)
    val_table = synthetic_table("val", 60, seed=2, variants=VARIANTS)
    table = pd.concat([fit_table, val_table], ignore_index=True)
    # snap d onto the grid of a three-layer model, as a real trace gives
    table["d"] = np.clip(np.rint(table["d"] * 3), 1, 3) / 3
    return table


def answer_text(table):
    answers = table.drop_duplicates(["run_id", "question_id", "sample_idx"])[["run_id", "question_id", "sample_idx"]]
    answers = answers.copy()
    answers["question"] = "question " + answers["question_id"]
    answers["extracted_answer"] = "answer " + answers["question_id"]
    return answers


def test_row_counts_per_split_and_variant():
    table = pilot_table()
    counts = row_counts(table)
    first = table[table["variant"] == "first_content"]
    assert counts["answers"] == 120
    assert counts["by_split"]["fit"]["answers"] == 60
    assert counts["by_split"]["val"]["wrong"] == int((first[first["split"] == "val"]["correct_strict"] == 0).sum())
    assert counts["records_per_variant"] == {"aggregate": 120, "first_content": 120, "last_token": 120}
    assert counts["one_record_per_answer"]
    assert not row_counts(table.iloc[1:])["one_record_per_answer"]


def test_d_histogram_by_hand():
    table = synthetic_table("fit", 4, seed=0, variants=("first_content",))
    table["d"] = [1 / 3, 1 / 3, 1.0, 2 / 3]
    table["correct_strict"] = [1, 0, 0, 1]
    counts = d_histogram(table, ["first_content"])
    assert counts["d"].tolist() == pytest.approx([1 / 3, 2 / 3, 1.0])
    assert counts["correct"].tolist() == [1, 1, 0]
    assert counts["wrong"].tolist() == [1, 0, 1]


def test_d_histogram_leaves_out_records_that_failed():
    table = pilot_table()
    first_rows = table.index[table["variant"] == "first_content"]
    table.loc[first_rows[0], "status"] = "no_content_token"
    counts = d_histogram(table, VARIANTS)
    totals = counts.groupby("variant")[["correct", "wrong"]].sum().sum(axis=1)
    assert totals.to_dict() == {"aggregate": 120, "first_content": 119, "last_token": 120}


def test_histogram_plot_is_written(tmp_path):
    counts = d_histogram(pilot_table(), VARIANTS)
    plot_d_histogram(counts, tmp_path / "d_histogram.pdf")
    assert (tmp_path / "d_histogram.pdf").read_bytes().startswith(b"%PDF")


def test_auroc_table_adds_unfitted_baselines_on_the_same_answers():
    table = pilot_table()
    result = pilot_auroc_table(table, VARIANTS)
    unfitted = result[~result["fitted"]]
    assert len(unfitted) == 6
    # eleven named sets per variant plus scalars added to that variant's best readout
    assert len(result[result["fitted"]]) == 3 * 12
    assert result["n_val"].nunique() == 1
    val_rows = table[(table["split"] == "val") & (table["variant"] == "first_content")]
    expected = auroc(1.0 - val_rows["final_conf"].to_numpy(), val_rows["correct_strict"].to_numpy())
    row = unfitted[(unfitted["variant"] == "first_content") & (unfitted["feature_set"] == "confidence (unfitted)")]
    assert row["val_auroc"].iloc[0] == pytest.approx(expected)


def test_pilot_without_val_records_is_refused():
    table = pilot_table()
    with pytest.raises(ValueError, match="both fit and val"):
        pilot_auroc_table(table[table["split"] == "fit"], VARIANTS)


def test_surprising_cases_rank_and_carry_the_text():
    table = pilot_table()
    cases = surprising_cases(table, answer_text(table), "first_content", count=2)
    first = table[table["variant"] == "first_content"]
    wrong = first[first["correct_strict"] == 0]
    assert len(cases) == 4
    assert cases.loc[0, "case"] == "confident but wrong"
    assert cases.loc[0, "final_conf"] == wrong["final_conf"].max()
    assert cases.loc[2, "d"] == first[first["correct_strict"] == 1]["d"].max()
    assert cases.loc[0, "question"] == "question " + cases.loc[0, "question_id"]


def test_report_writes_every_output(tmp_path):
    table = pilot_table()
    table.to_parquet(tmp_path / "features.parquet", index=False)
    meta = {"source": {"run_id": "run0", "lens": "logit"}, "entropy_source": None}
    (tmp_path / "features_meta.json").write_text(json.dumps(meta))
    answer_text(table).to_parquet(tmp_path / "answers.parquet", index=False)
    summary = write_pilot_report(tmp_path, tmp_path / "report")
    for name in ("d_histogram.csv", "d_histogram.pdf", "pilot_auroc.csv", "pilot_cases.csv", "pilot_summary.json"):
        assert (tmp_path / "report" / name).exists()
    saved = json.loads((tmp_path / "report" / "pilot_summary.json").read_text())
    assert saved["answers"] == summary["answers"] == 120
    assert saved["source"]["lens"] == "logit"
