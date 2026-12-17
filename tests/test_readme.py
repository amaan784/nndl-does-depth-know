"""The README's result numbers match the result files."""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")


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
    names = {"confidence": "Final confidence", "logprob": "Answer log probability", "selected": "Our detector"}
    for method, name in names.items():
        cells = [name]
        for column in ("trivia_auroc", "nq_auroc"):
            for model in ("qwen", "smollm2"):
                cells.append(f"{transfer.loc[(model, method), column]:.3f}")
        expected.append("| " + " | ".join(cells) + " |")
    cells = ["Detector gain over final confidence"]
    for model in ("qwen", "smollm2"):
        cells.append(_interval(held_out.loc[(model, "selected")], "gap_to_reference", "gap_low", "gap_high"))
    for model in ("qwen", "smollm2"):
        cells.append(_interval(transfer.loc[(model, "selected")], "nq_gain", "nq_gain_low", "nq_gain_high"))
    expected.append("| " + " | ".join(cells) + " |")

    row = transfer.loc[("qwen", "selected")]
    expected.append(f"{int(row.trivia_n):,} TriviaQA test questions and {int(row.nq_n):,} Natural Questions")
    scalars = held_out[held_out.index.get_level_values("method").isin(["d", "f", "r"])].auroc
    expected.append(f"(AUROC {scalars.min():.2f} to {scalars.max():.2f})")
    expected.append(f"It scores {subset.auroc['semantic_entropy']:.3f} there, the detector "
                    f"{subset.auroc['selected']:.3f} and final confidence {subset.auroc['confidence']:.3f}")
    gap = subset.loc["selected"]
    expected.append(f"not clear ({gap.gap_to_reference:.3f}, {gap.gap_low:.3f} to {gap.gap_high:.3f})")
    expected.append(f"On the {int(matched.matched_n['int4']):,} questions where")
    expected.append(f"lowers the detector's AUROC by {-matched.auroc_delta['int4']:.3f}")
    expected.append(f"On all {int(full.n['int4']):,} it stays at {full.auroc['int4']:.3f}")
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
    for old, new in (("0.835 | 0.813", "0.845 | 0.813"), ("It scores 0.854", "It scores 0.845"), ("0.034", "0.043")):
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
    # the gain is not clear on the subset, and semantic entropy is not below the detector there
    subset = main.loc[("semantic-entropy subset", "qwen")]
    assert subset.gap_low["selected"] < 0 < subset.gap_high["selected"]
    assert subset.auroc["semantic_entropy"] >= subset.auroc["selected"]
    audit = pd.read_csv(ROOT / "data/audit.csv", keep_default_na=False)
    assert 0.08 <= (audit.label == "paraphrase").mean() <= 0.12


def test_the_files_the_readme_names_exist():
    for name in ("main_table", "transfer", "precision", "error_analysis", "lens", "fp16_runs"):
        assert f"`results/{name}/`" in README and any((ROOT / "results" / name).iterdir())
    for name in ("evaluate_precision", "error_analysis", "paper_numbers", "make_splits", "run"):
        assert f"scripts/{name}.py" in README and (ROOT / f"scripts/{name}.py").exists()
