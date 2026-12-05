"""Checks against real tokenizers and the real TriviaQA split. Marked slow (downloads)."""

import pytest

from ddk.grading import alias_list, grade, is_gradable
from ddk.prompting import render_prompt

pytestmark = pytest.mark.slow

MODELS = ["Qwen/Qwen2.5-1.5B-Instruct", "HuggingFaceTB/SmolLM2-1.7B-Instruct"]


@pytest.mark.parametrize("model", MODELS)
def test_prompt_renders_with_chat_template(model):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model)
    text = render_prompt(tok, "What is the capital of France?")
    assert "Question: What is the capital of France?" in text
    assert "Reply with only the answer" in text
    assert text.rstrip().endswith("assistant")  # ends at the open assistant turn


@pytest.fixture(scope="module")
def validation_records():
    from ddk.data.splits import dedupe, load_triviaqa

    ds = load_triviaqa("validation").select_columns(["question_id", "question", "answer"])
    records, _ = dedupe(ds)
    return records


def test_every_gradable_canonical_answer_grades_correct(validation_records):
    failures = [
        q
        for q, r in validation_records.items()
        if is_gradable([r["answer"]["value"]])
        and grade(r["answer"]["value"], alias_list(r["answer"])).correct_strict != 1
    ]
    assert not failures, f"{len(failures)} canonical answers fail strict grading, e.g. {failures[:5]}"


def test_no_ungradable_question_in_experiment(validation_records):
    from ddk.data.splits import load_split_file

    ungradable = {q for q, r in validation_records.items() if not is_gradable([r["answer"]["value"]])}
    assert "qf_1637" in ungradable  # known broken label: value '(a'
    split_ids = set(load_split_file("data/splits.csv")["question_id"])
    assert not ungradable & split_ids
