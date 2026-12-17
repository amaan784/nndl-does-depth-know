import copy

import numpy as np
import pandas as pd
import pytest

from ddk.bootstrap import paired_bootstrap
from ddk.grading import GRADER_VERSION
from ddk.metrics import auroc
from ddk.precision_eval import (
    PRECISIONS, check_run, check_same_setup, check_saved_risks, compare_precisions, full_set_aurocs,
)
from ddk.scorer import score_records
from test_scorer import frozen_on_fixtures, meta


def sample(words, labels):
    return pd.DataFrame({"question_id": ["ex01", "ex02", "ex03"], "extracted_answer": words,
                         "correct_strict": labels})


def test_document_fixture_undefined_auroc():
    answers = {"fp16": sample(["Paris", "Rome", "Oslo"], [1, 1, 1]),
               "int8": sample(["Paris", "Rome", "Oslo"], [1, 1, 1]),
               "int4": sample(["Paris", "Milan", "Oslo"], [1, 0, 1])}
    scores = {p: pd.DataFrame({"question_id": ["ex01", "ex02", "ex03"], "risk": [.1, .5, .2]}) for p in answers}
    full, matched, meta = compare_precisions(answers, scores)
    assert full.n.tolist() == [3, 3, 3]
    assert meta["matched_ids"] == ["ex01", "ex03"]
    assert matched.matched_n.tolist() == [2, 2, 2]
    assert matched.auroc.isna().all()


def test_shuffled_questions_align():
    answers = {p: sample(["Paris", "Rome", "Oslo"], [1, 0, 1]) for p in ("fp16", "int8", "int4")}
    answers["int8"] = answers["int8"].iloc[::-1]
    answers["int4"] = answers["int4"].iloc[[1, 0, 2]]
    _, matched, meta = compare_precisions(answers)
    assert meta["n_matched"] == 3
    assert matched.matched_wrong.tolist() == [1, 1, 1]


def test_duplicate_rejected():
    answers = {p: sample(["Paris", "Rome", "Oslo"], [1, 0, 1]) for p in ("fp16", "int8", "int4")}
    answers["int8"].loc[0, "question_id"] = "ex02"
    with pytest.raises(ValueError, match="unique"):
        compare_precisions(answers)


def test_missing_question_rejected():
    answers = {p: sample(["Paris", "Rome", "Oslo"], [1, 0, 1]) for p in ("fp16", "int8", "int4")}
    answers["int4"].loc[0, "question_id"] = "different"
    with pytest.raises(ValueError, match="differ"):
        compare_precisions(answers)


# --- do the files belong together ------------------------------------------------------

def manifest(precision="fp16"):
    return {"run_id": f"tiny_{precision}", "precision": precision, "model_name": "tiny", "model_revision": "1" * 40,
            "tokenizer_revision": "1" * 40, "lens": "tuned", "lens_meta": {"translators_sha256": "a" * 64},
            "dataset_revision": "2" * 40, "splits_file_sha256": "b" * 64, "seed": 0, "grader_version": GRADER_VERSION}


def features_meta(run):
    source = {"lens_sha256": run["lens_meta"]["translators_sha256"]}
    for name in ("run_id", "precision", "model_name", "model_revision", "lens"):
        source[name] = run[name]
    return {"source": source}


def test_a_matching_run_and_its_features_pass():
    for precision in PRECISIONS:
        run = manifest(precision)
        check_run(run, features_meta(run), f"tiny_{precision}", precision)


@pytest.mark.parametrize("field, value, message", [
    ("run_id", "tiny_int8", "the manifest says tiny_int8"),
    ("precision", "int8", "at int8"),
    ("grader_version", "v1", "graded with v1"),
    ("model_revision", "9" * 40, "differ in model_revision"),
    ("lens", "logit", "differ in lens"),
    ("lens_meta", {"translators_sha256": "c" * 64}, "different lens checkpoints"),
    ("lens_meta", None, "different lens checkpoints"),
])
def test_a_manifest_of_another_run_is_refused(field, value, message):
    run = manifest()
    described = features_meta(run)
    run[field] = value
    with pytest.raises(ValueError, match=message):
        check_run(run, described, "tiny_fp16", "fp16")


@pytest.mark.parametrize("field, value", [
    ("model_revision", "9" * 40), ("grader_version", "v1"), ("splits_file_sha256", None),
    ("lens_meta", {"translators_sha256": "c" * 64}),
])
def test_precisions_with_another_setup_are_refused(field, value):
    manifests = {}
    for precision in PRECISIONS:
        manifests[precision] = manifest(precision)
    check_same_setup(manifests)
    manifests["int4"] = copy.deepcopy(manifests["int4"])
    manifests["int4"][field] = value
    with pytest.raises(ValueError, match="int4 and fp16"):
        check_same_setup(manifests)


def test_saved_risks_must_come_from_the_frozen_detector():
    frozen, table = frozen_on_fixtures()
    described = meta("val-run")
    scores = score_records(frozen, table, described)
    # row order does not matter
    check_saved_risks(frozen, table, described, scores.iloc[::-1])
    other = scores.copy()
    other.loc[0, "risk"] = other.loc[0, "risk"] + 1e-6
    with pytest.raises(ValueError, match="1 saved risks"):
        check_saved_risks(frozen, table, described, other)
    with pytest.raises(ValueError, match="different questions"):
        check_saved_risks(frozen, table, described, scores.iloc[1:])
    with pytest.raises(ValueError, match="model_revision"):
        check_saved_risks(frozen, table, meta("val-run", revision="9" * 40), scores)


# --- every question, not only the matched ones -------------------------------------------

def scored(seed, count=80):
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, 2, size=count)
    ids = []
    for number in range(count):
        ids.append(f"q{number:03d}")
    return pd.DataFrame({"question_id": ids, "correct_strict": labels,
                         "risk": 0.5 - 0.2 * labels + rng.normal(0, 0.3, size=count)})


def test_full_set_uses_each_precision_s_own_labels():
    scores = {"fp16": scored(1), "int8": scored(2), "int4": scored(3)}
    table = full_set_aurocs(scores, seed=4, replicates=50).set_index("precision")
    for precision in PRECISIONS:
        expected = auroc(scores[precision]["risk"], scores[precision]["correct_strict"])
        assert table.loc[precision, "auroc"] == pytest.approx(expected)
        change = expected - table.loc["fp16", "auroc"]
        assert table.loc[precision, "auroc_delta"] == pytest.approx(change)
        assert table.loc[precision, "auroc_ci_low"] < expected < table.loc[precision, "auroc_ci_high"]
    assert table.loc["fp16", ["auroc_delta", "delta_ci_low", "delta_ci_high"]].tolist() == [0.0, 0.0, 0.0]


def test_full_set_fp16_interval_equals_the_main_table_s_bootstrap():
    scores = {"fp16": scored(1), "int8": scored(2), "int4": scored(3)}
    table = full_set_aurocs(scores, seed=4, replicates=50).set_index("precision")
    rows = scores["fp16"]
    expected = paired_bootstrap(rows["question_id"], rows["correct_strict"], {"fp16": rows["risk"]}, "fp16", 4, 50)
    assert table.loc["fp16", "auroc_ci_low"] == pytest.approx(expected.estimates["low"].iloc[0])
    assert table.loc["fp16", "auroc_ci_high"] == pytest.approx(expected.estimates["high"].iloc[0])


def test_full_set_change_is_paired_by_question():
    # the same answers and risks again, so a paired change is zero in every draw
    table = full_set_aurocs({"fp16": scored(1), "int8": scored(1), "int4": scored(3)}, replicates=50)
    table = table.set_index("precision")
    assert table.loc["int8", ["auroc_delta", "delta_ci_low", "delta_ci_high"]].tolist() == [0.0, 0.0, 0.0]
    assert table.loc["int4", "delta_ci_low"] < table.loc["int4", "delta_ci_high"]


def test_full_set_lines_questions_up_by_id():
    scores = {"fp16": scored(1), "int8": scored(2), "int4": scored(3)}
    shuffled = dict(scores)
    shuffled["int4"] = scores["int4"].sample(frac=1, random_state=0)
    pd.testing.assert_frame_equal(full_set_aurocs(scores, replicates=20), full_set_aurocs(shuffled, replicates=20))
    shuffled["int4"] = scores["int4"].iloc[1:]
    with pytest.raises(KeyError):
        full_set_aurocs(shuffled, replicates=20)
