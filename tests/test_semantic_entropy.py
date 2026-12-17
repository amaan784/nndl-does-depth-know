"""meaning clusters and their entropy, with a fake entailment model that needs no download"""

import json
import math
import runpy
import sys
from pathlib import Path

import pandas as pd
import pytest

from ddk.semantic_entropy import (
    MEANING_RULE,
    SUBSET_MODEL,
    NliEntailment,
    cluster_answers,
    cluster_entropy,
    max_entropy,
    pick_subset,
    same_meaning,
    write_semantic_entropy,
)

ROOT = Path(__file__).resolve().parents[1]
QUESTION = "What is the capital of France?"
# each answer's facts, a claim entails another when it holds all of the other's facts
FACTS = {
    "Paris": {"paris"},
    "the city of Paris": {"paris"},
    "Paris, France": {"paris", "france"},
    "France": {"france"},
    "Lyon": {"lyon"},
}


def fake_entails(premise, hypothesis):
    premise_answer = premise[len(QUESTION) + 1:]
    hypothesis_answer = hypothesis[len(QUESTION) + 1:]
    return FACTS[hypothesis_answer] <= FACTS[premise_answer]


def never_called(premise, hypothesis):
    raise AssertionError("the entailment model should not be needed here")


def test_ten_samples_in_one_cluster_give_zero():
    value = cluster_entropy([0] * 10)
    assert value == 0.0
    assert math.copysign(1.0, value) == 1.0


def test_ten_meanings_give_log_ten():
    assert cluster_entropy(list(range(10))) == pytest.approx(math.log(10))
    assert max_entropy() == pytest.approx(math.log(10))


def test_entropy_by_hand():
    assert cluster_entropy([0] * 5 + [1] * 5) == pytest.approx(math.log(2))
    expected = -(0.7 * math.log(0.7) + 0.2 * math.log(0.2) + 0.1 * math.log(0.1))
    assert cluster_entropy([0] * 7 + [1] * 2 + [2]) == pytest.approx(expected)


@pytest.mark.parametrize("labels,message", [([], "at least one"), ([0, -1], "non-negative"),
                                            ([0.9, 0.2, 1], "integers")])
def test_invalid_labels_are_rejected(labels, message):
    with pytest.raises(ValueError, match=message):
        cluster_entropy(labels)


def test_clusters_need_entailment_both_ways():
    answers = ["Paris", "the city of Paris", "Lyon", "Paris, France", "France", "paris"]
    # paris, france entails paris but not the other way, so they stay apart
    assert cluster_answers(QUESTION, answers, fake_entails) == [0, 0, 1, 2, 3, 0]


def test_equal_normalized_text_needs_no_model():
    assert cluster_answers(QUESTION, ["Paris", "paris.", "PARIS", "The Paris"], never_called) == [0, 0, 0, 0]


def test_empty_answers_form_their_own_meaning():
    assert cluster_answers(QUESTION, ["", "Paris", " ", "Paris"], never_called) == [0, 1, 0, 1]


def test_numbers_that_differ_only_in_punctuation_go_to_the_model():
    calls = []

    def recording(premise, hypothesis):
        calls.append((premise, hypothesis))
        return False

    assert cluster_answers(QUESTION, ["1.5", "15", "2.5 million", "25 million"], recording) == [0, 1, 2, 3]
    assert calls


def test_a_one_letter_answer_is_not_blank():
    calls = []

    def recording(premise, hypothesis):
        calls.append(hypothesis[len(QUESTION) + 1:])
        return True

    # a lone article normalizes to nothing, but it is an answer and goes to the model
    assert cluster_answers(QUESTION, ["", "A", "Vitamin A"], recording) == [0, 1, 1]
    assert "A" in calls


def test_question_goes_in_front_of_each_answer():
    calls = []

    def recording(premise, hypothesis):
        calls.append((premise, hypothesis))
        return True

    assert same_meaning(QUESTION, "Paris", "Lyon", recording)
    assert calls == [(f"{QUESTION} Paris", f"{QUESTION} Lyon"), (f"{QUESTION} Lyon", f"{QUESTION} Paris")]


def fake_splits():
    rows = []
    for index in range(30):
        rows.append({"question_id": f"t{index:02d}", "split": "test"})
    for index in range(10):
        rows.append({"question_id": f"f{index:02d}", "split": "fit"})
    return pd.DataFrame(rows)


def test_subset_is_the_first_test_questions_in_file_order():
    splits = fake_splits().iloc[::-1].reset_index(drop=True)
    subset = pick_subset(splits, size=10)
    expected = []
    for index in range(29, 19, -1):
        expected.append(f"t{index:02d}")
    assert subset["question_id"].tolist() == expected
    assert subset["test_position"].tolist() == list(range(10))
    assert (subset["split"] == "test").all()


@pytest.mark.parametrize("size", [0, 31])
def test_subset_size_outside_the_pool_is_rejected(size):
    with pytest.raises(ValueError, match="cannot take"):
        pick_subset(fake_splits(), size=size)


def test_repeated_ids_are_rejected():
    splits = pd.concat([fake_splits(), fake_splits().iloc[:1]], ignore_index=True)
    with pytest.raises(ValueError, match="unique"):
        pick_subset(splits, size=5)


def test_committed_subset_is_the_first_500_test_questions():
    splits = pd.read_csv(ROOT / "data" / "splits.csv", dtype={"question_id": str})
    saved = pd.read_csv(ROOT / "data" / "semantic_subset.csv", dtype={"question_id": str})
    test_ids = splits.loc[splits["split"] == "test", "question_id"].tolist()
    assert len(saved) == 500 and saved["question_id"].is_unique
    # the same ids, in the same order, as a --limit 500 run over the test split
    assert saved["question_id"].tolist() == test_ids[:500]


def test_a_redraw_gives_the_committed_bytes_on_every_platform(tmp_path, monkeypatch):
    # runs record the file's hash, so windows must not write its own line endings
    out = tmp_path / "subset.csv"
    argv = ["pick_semantic_subset.py", "--splits", str(ROOT / "data" / "splits.csv"), "--out", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    runpy.run_path(str(ROOT / "scripts" / "pick_semantic_subset.py"), run_name="__main__")
    assert out.read_bytes() == (ROOT / "data" / "semantic_subset.csv").read_bytes()


def test_script_refuses_to_redraw_without_force(tmp_path, monkeypatch):
    out = tmp_path / "subset.csv"
    out.write_text("question_id\n")
    argv = ["pick_semantic_subset.py", "--splits", str(ROOT / "data" / "splits.csv"), "--out", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit, match="already exists"):
        runpy.run_path(str(ROOT / "scripts" / "pick_semantic_subset.py"), run_name="__main__")


def sampled_run(path, answers_by_question, **decoding_changes):
    """a sampled run directory holding only what semantic entropy reads"""
    rows = []
    for question_id, texts in answers_by_question.items():
        for sample_idx, text in enumerate(texts):
            rows.append({"run_id": "sampled", "question_id": question_id, "sample_idx": sample_idx,
                         "question": QUESTION, "extracted_answer": text})
    path.mkdir()
    pd.DataFrame(rows).to_parquet(path / "answers.parquet", index=False)
    decoding = {"max_new_tokens": 32, "do_sample": True, "temperature": 1.0, "num_samples": 10}
    decoding.update(decoding_changes)
    manifest = {"run_id": "sampled", "model_name": SUBSET_MODEL, "model_revision": "0" * 40, "split": "test",
                "seed": 0, "precision": "fp16", "decoding": decoding}
    (path / "manifest.json").write_text(json.dumps(manifest))
    return path


def write_subset(path, ids, split="test"):
    pd.DataFrame({"question_id": ids, "split": split, "test_position": range(len(ids))}).to_csv(path, index=False)
    return path


def test_run_entropy_per_question(tmp_path):
    answers = {
        "q1": ["Paris"] * 10,
        "q2": ["Paris"] * 5 + ["Lyon"] * 5,
        "q3": ["France"] * 4,
    }
    answers["q3"] = answers["q3"] + ["Paris, France"] * 6
    run = sampled_run(tmp_path / "run", answers)
    subset = write_subset(tmp_path / "subset.csv", ["q1", "q2"])
    meta = write_semantic_entropy(run, subset, tmp_path / "out", fake_entails)
    table = pd.read_parquet(tmp_path / "out" / "semantic_entropy.parquet")
    # q3 is outside the subset, so it is left out and counted
    assert table["question_id"].tolist() == ["q1", "q2"]
    assert table["semantic_entropy"].tolist() == pytest.approx([0.0, math.log(2)])
    assert table["n_clusters"].tolist() == [1, 2]
    assert meta["questions"] == 2 and meta["ignored_questions"] == 1
    assert meta["meaning_rule"] == MEANING_RULE
    assert meta["seed"] == 0 and meta["precision"] == "fp16"
    assert len(meta["answers_sha256"]) == 64
    assert table["model_name"].unique().tolist() == [SUBSET_MODEL]
    assert table["run_id"].unique().tolist() == ["sampled"]


def test_missing_subset_question_is_refused(tmp_path):
    run = sampled_run(tmp_path / "run", {"q1": ["Paris"] * 10})
    subset = write_subset(tmp_path / "subset.csv", ["q1", "q9"])
    with pytest.raises(ValueError, match="1 subset questions have no samples, first q9"):
        write_semantic_entropy(run, subset, tmp_path / "out", fake_entails)


def test_wrong_sample_count_is_refused(tmp_path):
    run = sampled_run(tmp_path / "run", {"q1": ["Paris"] * 9})
    subset = write_subset(tmp_path / "subset.csv", ["q1"])
    with pytest.raises(ValueError, match="expected 0..9"):
        write_semantic_entropy(run, subset, tmp_path / "out", fake_entails)


@pytest.mark.parametrize(
    "changes,message",
    [({"do_sample": False}, "greedily"), ({"temperature": 0.7}, "temperature"), ({"num_samples": 5}, "samples")],
)
def test_run_outside_the_sampling_mode_is_refused(tmp_path, changes, message):
    run = sampled_run(tmp_path / "run", {"q1": ["Paris"] * 10}, **changes)
    subset = write_subset(tmp_path / "subset.csv", ["q1"])
    with pytest.raises(ValueError, match=message):
        write_semantic_entropy(run, subset, tmp_path / "out", fake_entails)


def test_run_from_another_model_is_refused(tmp_path):
    run = sampled_run(tmp_path / "run", {"q1": ["Paris"] * 10})
    manifest = json.loads((run / "manifest.json").read_text())
    manifest["model_name"] = "HuggingFaceTB/SmolLM2-1.7B-Instruct"
    (run / "manifest.json").write_text(json.dumps(manifest))
    subset = write_subset(tmp_path / "subset.csv", ["q1"])
    with pytest.raises(ValueError, match="the subset compares"):
        write_semantic_entropy(run, subset, tmp_path / "out", fake_entails)


@pytest.mark.parametrize("ids,split,message", [([], "test", "no questions"), (["q1"], "val", "test questions only")])
def test_bad_subset_files_are_refused(tmp_path, ids, split, message):
    run = sampled_run(tmp_path / "run", {"q1": ["Paris"] * 10})
    subset = write_subset(tmp_path / "subset.csv", ids, split)
    with pytest.raises(ValueError, match=message):
        write_semantic_entropy(run, subset, tmp_path / "out", fake_entails)


def test_run_on_another_split_is_refused(tmp_path):
    run = sampled_run(tmp_path / "run", {"q1": ["Paris"] * 10})
    manifest = json.loads((run / "manifest.json").read_text())
    manifest["split"] = "val"
    (run / "manifest.json").write_text(json.dumps(manifest))
    subset = write_subset(tmp_path / "subset.csv", ["q1"])
    with pytest.raises(ValueError, match="drawn from test"):
        write_semantic_entropy(run, subset, tmp_path / "out", fake_entails)


def test_nli_model_loads_the_pinned_commit_without_hub_kernels(monkeypatch):
    import transformers

    seen = {}

    def fake_from_pretrained(name, **kwargs):
        seen.update(kwargs)
        raise LookupError("stop before the weights")

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda name, revision: None)
    monkeypatch.setattr(transformers.AutoModelForSequenceClassification, "from_pretrained", fake_from_pretrained)
    with pytest.raises(LookupError):
        NliEntailment(revision="e" * 40, device="cpu")
    assert seen == {"revision": "e" * 40, "use_kernels": False}


@pytest.mark.slow
def test_real_nli_model_needs_both_directions():
    entails = NliEntailment(device="cpu")
    assert same_meaning(QUESTION, "Paris", "It is Paris", entails)
    assert not same_meaning(QUESTION, "Paris", "Lyon", entails)
    assert len(entails.revision) == 40
