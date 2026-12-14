import pandas as pd
import pytest
from ddk.precision_eval import compare_precisions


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
