"""The README's result numbers and findings match the result files."""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")
# the table's columns, left to right
COLUMNS = (("held-out", "qwen"), ("held-out", "smollm2"),
           ("natural questions", "qwen"), ("natural questions", "smollm2"))


def _interval(row, name, low, high):
    return f"{row[name]:.3f} ({row[low]:.3f} to {row[high]:.3f})"


def _output_table():
    return pd.read_csv(ROOT / "results/output_baseline/output_baseline.csv")


def _main_settings(table):
    """the rows with the main table's grading and penalty"""
    return table[(table.label == "correct_strict") & (table.l2_rule == "fixed")]


def _output_rows():
    return _main_settings(_output_table()).set_index(["evaluated_on", "model", "method"]).sort_index()


def _added_layers(table):
    """the held-out comparisons of the output baseline with and without layer features"""
    held_out = table.evaluated_on.isin(["held-out", "natural questions"])
    return table[held_out & table.method.str.startswith("output_plus")]


def _results_table(rows):
    """the README's table, built from the result files"""
    transfer = pd.read_csv(ROOT / "results/transfer/transfer.csv")
    transfer = transfer[transfer.label == "correct_strict"].set_index(["model", "method"])
    main = pd.read_csv(ROOT / "results/main_table/main_table.csv")
    main = main[main.evaluated_on == "held-out"].set_index(["model", "method"])
    lines = ["| Method | Qwen, TriviaQA | SmolLM2, TriviaQA | Qwen, Natural Questions | SmolLM2, Natural Questions |",
             "|---|---|---|---|---|"]
    names = {"confidence": "Final confidence", "logprob": "Answer log probability", "selected": "Depth detector",
             "earlier_layers": "Earlier layers only *", "output": "Output baseline *"}
    for method, name in names.items():
        cells = [name]
        for where, model in COLUMNS:
            cells.append(f"{rows.loc[(where, model, method), 'auroc']:.3f}")
        lines.append("| " + " | ".join(cells) + " |")
    cells = ["Depth detector minus final confidence"]
    for where, model in COLUMNS:
        if where == "held-out":
            cells.append(_interval(main.loc[(model, "selected")], "gap_to_reference", "gap_low", "gap_high"))
        else:
            cells.append(_interval(transfer.loc[(model, "selected")], "nq_gain", "nq_gain_low", "nq_gain_high"))
    lines.append("| " + " | ".join(cells) + " |")
    cells = ["Depth detector minus output baseline *"]
    for where, model in COLUMNS:
        row = rows.loc[(where, model, "selected")]
        cells.append(_interval(row, "gap_to_output", "output_gap_low", "output_gap_high"))
    lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _expected():
    """every table or phrase with a number that the README must hold, built from results/ and data/"""
    rows = _output_rows()
    expected = [_results_table(rows)]
    main = pd.read_csv(ROOT / "results/main_table/main_table.csv")
    held_out = main[main.evaluated_on == "held-out"].set_index(["model", "method"])
    transfer = pd.read_csv(ROOT / "results/transfer/transfer.csv")
    transfer = transfer[(transfer.label == "correct_strict") & (transfer.method == "selected")].set_index("model")
    expected.append(f"{int(transfer.trivia_n['qwen']):,} TriviaQA test questions and "
                    f"{int(transfer.nq_n['qwen']):,} Natural Questions")
    shares = transfer[["trivia_accuracy", "nq_accuracy"]]
    expected.append(f"Qwen gets {shares.loc['qwen'].iloc[0]:.1%} and {shares.loc['qwen'].iloc[1]:.1%} of them right, "
                    f"SmolLM2 {shares.loc['smollm2'].iloc[0]:.1%} and {shares.loc['smollm2'].iloc[1]:.1%}")
    bootstrap = pd.read_json(ROOT / "results/output_baseline/output_baseline_meta.json").models["qwen"]["bootstrap"]
    expected.append(f"Brackets are {bootstrap['confidence']:.0%} bootstrap intervals over questions")

    table = _output_table()
    table_only = "none of {n} comparisons shows a clear gain and {loss} show a clear loss"
    all_settings = "there are {n}, and {gain} show a clear gain and {loss} a clear loss"
    for added, text in ((_added_layers(_main_settings(table)), table_only), (_added_layers(table), all_settings)):
        gain = int((added.output_gap_low > 0).sum())
        assert "{gain}" in text or gain == 0
        expected.append(text.format(n=len(added), gain=gain, loss=int((added.output_gap_high < 0).sum())))
    two = []
    for where, model in COLUMNS:
        two.append(f"{rows.loc[(where, model, 'confidence_and_length'), 'auroc']:.3f}")
    expected.append(f"already score {two[0]}, {two[1]}, {two[2]} and {two[3]} in the four columns")
    scalars = held_out[held_out.index.get_level_values("method").isin(["d", "f", "r"])].auroc
    expected.append(f"score {scalars.min():.2f} to {scalars.max():.2f} alone on TriviaQA")

    subset = rows.loc[("semantic-entropy subset", "qwen")]
    expected.append(f"run for Qwen on {int(subset.n['semantic_entropy'])} test questions")
    expected.append(f"It scores {subset.auroc['semantic_entropy']:.3f} there, "
                    f"the output baseline {subset.auroc['output']:.3f}, the depth detector {subset.auroc['selected']:.3f} "
                    f"and final confidence {subset.auroc['confidence']:.3f}")
    precision = pd.read_csv(ROOT / "results/output_baseline/output_precision.csv")
    precision = precision[precision.precision == "int4"].set_index(["method", "questions"])
    expected.append(f"On the {int(precision.n[('selected', 'matched')]):,} questions where")
    expected.append(f"lowers the detector's AUROC by {-precision.auroc_delta[('selected', 'matched')]:.3f} "
                    f"and the output baseline's by {-precision.auroc_delta[('output', 'matched')]:.3f}")
    expected.append(f"On all {int(precision.n[('selected', 'all')]):,} the detector stays at "
                    f"{precision.auroc[('selected', 'all')]:.3f}")

    splits = pd.read_csv(ROOT / "data/splits.csv").split.value_counts()
    expected.append(f"frozen on {splits['fit'] + splits['val']:,} other TriviaQA questions")
    expected.append(f"trained on {splits['lens']:,} more questions")
    audit = pd.read_csv(ROOT / "data/audit.csv", keep_default_na=False).set_index("audit_id")
    assert round((audit.label == "paraphrase").mean(), 1) == 0.1
    expected.append(f"audit of {len(audit)} TriviaQA answers marked wrong, about one in ten")
    check = pd.read_csv(ROOT / "data/audit_blind_check.csv", keep_default_na=False).set_index("audit_id")
    agreed = int((check.label == audit.first_pass_label.loc[check.index]).sum())
    expected.append(f"labeled {len(check)} chosen rows without seeing those labels and agreed on {agreed}")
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


def test_a_wrong_number_or_column_is_caught():
    for old, new in (("0.835 | 0.813", "0.845 | 0.813"), ("0.846 | 0.829", "0.856 | 0.829"), ("-0.016 (", "0.016 ("),
                     ("| Qwen, TriviaQA | SmolLM2, TriviaQA |", "| SmolLM2, TriviaQA | Qwen, TriviaQA |"),
                     ("32.5%", "35.2%"), ("95% bootstrap", "90% bootstrap"),
                     ("there are 48, and 2", "there are 48, and 12"),
                     ("already score 0.834", "already score 0.843"), ("It scores 0.854", "It scores 0.845"),
                     ("AUROC by 0.034", "AUROC by 0.043"), ("stays at 0.835", "stays at 0.853"),
                     ("audit of 100", "audit of 200"),
                     ("one in ten", "one in five"), ("agreed on 19", "agreed on 22"), ("2,000 other", "5,000 other"),
                     ("on 500 test", "on 600 test"), ("20 cases", "30 cases")):
        assert README.count(old) == 1, old
        assert len(_missing(README.replace(old, new))) == 1, old


def _clear(rows, method, name, sign):
    """per column, whether a gap's interval lies on one side of zero"""
    answers = []
    for where, model in COLUMNS:
        row = rows.loc[(where, model, method)]
        answers.append(row[f"{name}_gap_low"] > 0 if sign > 0 else row[f"{name}_gap_high"] < 0)
    return answers


def _findings():
    """the README's sentences without numbers, each with what the result files say about it"""
    rows = _output_rows()
    same = pd.read_csv(ROOT / "results/output_baseline/same_length.csv")
    same = same[(same.label == "correct_strict") & (same.method == "selected")].set_index(["evaluated_on", "model"])
    same = same.loc[list(COLUMNS)]
    subset = rows.loc[("semantic-entropy subset", "qwen", "semantic_entropy")]
    lengths = pd.read_csv(ROOT / "results/output_baseline/by_length.csv").set_index("tokens")
    longer = True
    for _, group in lengths.groupby(["model", "evaluated_on"]):
        longer &= group.mean_confidence["1"] < group.mean_confidence["2"] < group.mean_confidence["8+"]
        longer &= group.share_correct_strict["1"] > group.share_correct_strict["2"] > group.share_correct_strict["8+"]
    every = [True] * 4
    qwen_only = [True, False, True, False]
    return [
        ("It clearly beats final confidence in all four columns.", _clear(rows, "selected", "confidence", 1) == every),
        # the gap is log prob minus the detector, so the detector wins where it is below zero
        ("It clearly beats answer log probability for Qwen, and for SmolLM2 the gain is not clear.",
         _clear(rows, "logprob", "detector", -1) == qwen_only),
        ("The output baseline clearly beats it in all four columns.", _clear(rows, "output", "detector", 1) == every),
        ("score clearly below final confidence in three columns and about the same for Qwen on Natural Questions",
         _clear(rows, "earlier_layers", "confidence", -1) == [True, True, False, True]
         and abs(rows.loc[("natural questions", "qwen", "earlier_layers"), "gap_to_confidence"]) < 0.005),
        ("Both models tend to be more confident in longer answers and get fewer of them right.", longer),
        ("the detector does not beat final confidence in any column, and for SmolLM2 it is clearly worse",
         (same.gap_to_confidence < 0).all() and (same.gap_high < 0).tolist() == [False, True, False, True]),
        ("Without it, it is not ahead of the detector in any column, "
         "and for Qwen on Natural Questions it is clearly behind.",
         (rows.xs("output_no_length", level="method").loc[list(COLUMNS), "gap_to_detector"] < 0).all()
         and _clear(rows, "output_no_length", "detector", -1) == [False, False, True, False]),
        ("Semantic entropy does not clearly beat the output baseline.",
         subset.output_gap_low < 0 < subset.output_gap_high),
        ("were added after we had seen the test results, so they are exploratory",
         "after the held-out results were seen" in (ROOT / "results/output_baseline/output_baseline_meta.json").read_text()),
    ]


def test_the_findings_hold_in_the_result_files():
    for sentence, holds in _findings():
        assert README.count(sentence) == 1, sentence
        assert holds, sentence


def test_a_reworded_finding_is_caught():
    for old, new in (("The output baseline clearly beats it in all", "It clearly beats the output baseline in all"),
                     ("for SmolLM2 it is clearly worse", "for Qwen it is clearly worse"),
                     ("for SmolLM2 the gain is not clear", "for SmolLM2 too"), ("get fewer of them", "get more of them"),
                     ("after we had seen the test", "before we had seen the test"),
                     ("in three columns and about", "in no column and about"),
                     ("does not clearly beat", "clearly beats")):
        assert README.count(old) == 1, old
        reworded = README.replace(old, new)
        lost = []
        for sentence, _ in _findings():
            if sentence not in reworded:
                lost.append(sentence)
        assert len(lost) == 1, old


def test_the_detector_reads_what_the_readme_says():
    meta = pd.read_json(ROOT / "results/output_baseline/output_baseline_meta.json").models
    assert meta["qwen"]["selected_feature_set"] == "entropy_resid"
    assert meta["smollm2"]["selected_feature_set"] == "scalars+entropy_resid"
    for model, layers in (("qwen", 28), ("smollm2", 24)):
        columns = [f"ent_resid_{layers}", "final_conf", "mean_logprob", "n_tokens"]
        assert meta[model]["output_detector"]["columns"] == columns


def test_the_files_the_readme_names_exist():
    for name in ("main_table", "transfer", "precision", "output_baseline", "error_analysis", "lens", "fp16_runs"):
        assert f"`results/{name}/`" in README and any((ROOT / "results" / name).iterdir())
    for name in ("evaluate_precision", "error_analysis", "transfer", "output_baseline", "paper_numbers", "main_table",
                 "make_splits", "run"):
        assert f"scripts/{name}.py" in README and (ROOT / f"scripts/{name}.py").exists()
