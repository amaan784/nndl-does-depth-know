"""The README's result numbers match the result files."""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")


def _output_rows():
    """the output baseline's strict rows at the fixed l2"""
    table = pd.read_csv(ROOT / "results/output_baseline/output_baseline.csv")
    table = table[(table.label == "correct_strict") & (table.l2_rule == "fixed")]
    return table.set_index(["evaluated_on", "model", "method"]).sort_index()


def _added_layer_rows():
    """every held-out comparison of the output baseline with and without layer features"""
    table = pd.read_csv(ROOT / "results/output_baseline/output_baseline.csv")
    held_out = table.evaluated_on.isin(["held-out", "natural questions"])
    return table[held_out & table.method.str.startswith("output_plus")]


def _interval(row, name, low, high):
    return f"{row[name]:.3f} ({row[low]:.3f} to {row[high]:.3f})"


def _expected():
    """every line or phrase the README must hold, built from results/"""
    transfer = pd.read_csv(ROOT / "results/transfer/transfer.csv")
    transfer = transfer[transfer.label == "correct_strict"].set_index(["model", "method"])
    main = pd.read_csv(ROOT / "results/main_table/main_table.csv")
    held_out = main[main.evaluated_on == "held-out"].set_index(["model", "method"])
    subset = main[main.evaluated_on != "held-out"].set_index("method")
    matched = pd.read_csv(ROOT / "results/precision/precision_matched.csv").set_index("precision")
    full = pd.read_csv(ROOT / "results/precision/precision_full.csv").set_index("precision")

    expected = []
    names = {"confidence": "Final confidence", "logprob": "Answer log probability", "selected": "Depth detector"}
    for method, name in names.items():
        cells = [name]
        for column in ("trivia_auroc", "nq_auroc"):
            for model in ("qwen", "smollm2"):
                cells.append(f"{transfer.loc[(model, method), column]:.3f}")
        expected.append("| " + " | ".join(cells) + " |")
    output = _output_rows()
    columns = []
    for where in ("held-out", "natural questions"):
        for model in ("qwen", "smollm2"):
            columns.append((where, model))
    cells = ["Output baseline (exploratory)"]
    for where, model in columns:
        cells.append(f"{output.loc[(where, model, 'output'), 'auroc']:.3f}")
    expected.append("| " + " | ".join(cells) + " |")
    cells = ["Depth detector minus output baseline"]
    for where, model in columns:
        cells.append(_interval(output.loc[(where, model, "selected")], "gap_to_reference", "gap_low", "gap_high"))
    expected.append("| " + " | ".join(cells) + " |")
    cells = ["Depth detector minus final confidence"]
    for model in ("qwen", "smollm2"):
        cells.append(_interval(held_out.loc[(model, "selected")], "gap_to_reference", "gap_low", "gap_high"))
    for model in ("qwen", "smollm2"):
        cells.append(_interval(transfer.loc[(model, "selected")], "nq_gain", "nq_gain_low", "nq_gain_high"))
    expected.append("| " + " | ".join(cells) + " |")

    row = transfer.loc[("qwen", "selected")]
    expected.append(f"{int(row.trivia_n):,} TriviaQA test questions and {int(row.nq_n):,} Natural Questions")
    scalars = held_out[held_out.index.get_level_values("method").isin(["d", "f", "r"])].auroc
    expected.append(f"(AUROC {scalars.min():.2f} to {scalars.max():.2f})")
    subset_output = output.loc[("semantic-entropy subset", "qwen", "output"), "auroc"]
    expected.append(f"It scores {subset.auroc['semantic_entropy']:.3f} there, the output baseline {subset_output:.3f}, "
                    f"the depth detector {subset.auroc['selected']:.3f} and final confidence {subset.auroc['confidence']:.3f}")
    added = _added_layer_rows()
    expected.append(f"of {len(added)} comparisons, {(added.gap_low > 0).sum()} show a clear gain "
                    f"and {(added.gap_high < 0).sum()} a clear loss")
    again = pd.read_csv(ROOT / "results/output_baseline/output_precision.csv")
    again = again.set_index(["method", "questions", "precision"]).auroc_delta
    expected.append(f"and the output baseline's by {-again[('output', 'matched', 'int4')]:.3f}")
    expected.append(f"On the {int(matched.matched_n['int4']):,} questions where")
    expected.append(f"lowers the detector's AUROC by {-matched.auroc_delta['int4']:.3f}")
    expected.append(f"On all {int(full.n['int4']):,} the detector stays at {full.auroc['int4']:.3f}")

    splits = pd.read_csv(ROOT / "data/splits.csv").split.value_counts()
    expected.append(f"frozen on {splits['fit'] + splits['val']:,} other TriviaQA questions")
    expected.append(f"fitted on the same {splits['fit']:,} questions as the detector")
    two = []
    for where, model in columns:
        two.append(f"{output.loc[(where, model, 'confidence_and_length'), 'auroc']:.3f}")
    expected.append(f"already score {two[0]}, {two[1]}, {two[2]} and {two[3]} in the four columns")
    expected.append(f"tuned lens used {splits['lens']:,} more")
    expected.append(f"run for Qwen on {int(subset.n['semantic_entropy'])} test questions")
    audit = pd.read_csv(ROOT / "data/audit.csv", keep_default_na=False)
    share = (audit.label == "paraphrase").mean()
    expected.append(f"audit of {len(audit)} TriviaQA answers marked wrong, about one in {'ten' if round(share, 1) == 0.1 else share}")
    expected.append(f"a person checked {len(pd.read_csv(ROOT / 'data/audit_blind_check.csv'))} of the rows")
    reviewed = pd.read_csv(ROOT / "results/error_analysis/reviewed_errors.csv", keep_default_na=False)
    # change this line once a person has read the notes
    assert reviewed.review_status.str.endswith("human_pending").all()
    expected.append(f"{len(reviewed)} cases with AI-written notes that no person has checked yet")
    return expected


def _missing(text):
    missing = []
    for line in _expected():
        if line not in text:
            missing.append(line)
    return missing


def test_the_readme_numbers_match_the_results():
    assert _missing(README) == []


def test_a_wrong_number_is_caught():
    for old, new in (("0.835 | 0.813", "0.845 | 0.813"), ("0.846 | 0.829", "0.856 | 0.829"), ("-0.016 (", "0.016 ("),
                     ("of 48 comparisons, 2", "of 48 comparisons, 12"), ("already score 0.834", "already score 0.843"),
                     ("It scores 0.854", "It scores 0.845"), ("0.034", "0.043"), ("baseline's by 0.032", "baseline's by 0.023"),
                     ("audit of 100", "audit of 200"), ("one in ten", "one in five"), ("2,000 other", "5,000 other"),
                     ("on 500 test", "on 600 test"), ("20 cases", "30 cases")):
        assert README.count(old) == 1
        assert len(_missing(README.replace(old, new))) == 1


def test_the_claims_hold_in_the_result_files():
    main = pd.read_csv(ROOT / "results/main_table/main_table.csv").set_index(["evaluated_on", "model", "method"]).sort_index()
    transfer = pd.read_csv(ROOT / "results/transfer/transfer.csv")
    transfer = transfer[transfer.label == "correct_strict"].set_index(["model", "method"]).sort_index()
    for model in ("qwen", "smollm2"):
        assert main.loc[("held-out", model, "selected"), "gap_low"] > 0
        assert transfer.loc[(model, "selected"), "nq_gain_low"] > 0
        # the detector also beats the answer log probability, by less than it beats confidence
        for column in ("trivia_auroc", "nq_auroc"):
            auroc = transfer.loc[model][column]
            assert auroc["confidence"] < auroc["logprob"] < auroc["selected"]


def test_the_output_baseline_claims_hold_in_the_result_files():
    output = _output_rows()
    same = pd.read_csv(ROOT / "results/output_baseline/same_length.csv")
    same = same[(same.label == "correct_strict") & (same.method == "selected")].set_index(["evaluated_on", "model"])
    assert len(same) == 4
    for where, model in same.index:
        assert output.loc[(where, model, "selected"), "gap_high"] < 0
        assert same.loc[(where, model), "gap_to_confidence"] < 0
        # clearly worse for smollm2, and not clear for qwen
        assert (same.loc[(where, model), "gap_high"] < 0) == (model == "smollm2")
    entropy = output.loc[("semantic-entropy subset", "qwen", "semantic_entropy")]
    assert entropy.gap_low < 0 < entropy.gap_high
    by_length = pd.read_csv(ROOT / "results/output_baseline/by_length.csv").set_index("tokens")
    for _, rows in by_length.groupby(["model", "evaluated_on"]):
        assert rows.mean_confidence["1"] == rows.mean_confidence.min()
        assert rows.share_correct_strict["1"] == rows.share_correct_strict.max()
        assert rows.mean_confidence["8+"] > rows.mean_confidence["2"]
        assert rows.share_correct_strict["8+"] < rows.share_correct_strict["2"]


def test_the_files_the_readme_names_exist():
    for name in ("main_table", "transfer", "precision", "output_baseline", "error_analysis", "lens", "fp16_runs"):
        assert f"`results/{name}/`" in README and any((ROOT / "results" / name).iterdir())
    for name in ("evaluate_precision", "error_analysis", "transfer", "output_baseline", "paper_numbers", "make_splits", "run"):
        assert f"scripts/{name}.py" in README and (ROOT / f"scripts/{name}.py").exists()
