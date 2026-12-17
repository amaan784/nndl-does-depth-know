"""the Natural Questions list: which questions are in it, their ids and their records"""

import json
from pathlib import Path

import pandas as pd
import pytest

from ddk.data import nq_open, triviaqa
from ddk.data.splits import ALL_SPLITS
from ddk.run import sha256_file

ROOT = Path(__file__).resolve().parents[1]
QUESTIONS = ROOT / "data" / "nq_open.csv"
META = ROOT / "data" / "nq_open_meta.json"

ROWS = [
    {"question": "who wrote hamlet", "answer": ["William Shakespeare", "Shakespeare", "Shakespeare", " "]},
    {"question": "how many breeds of pigs are there", "answer": ["---"]},
    {"question": "how many senators are in the us senate", "answer": ["100"]},
    {"question": "what is the capital of france", "answer": ["Paris"]},
]
TRIVIA = {"tc_1": "How many senators are in the US Senate?", "tc_2": "Who painted the Mona Lisa?"}


def test_ungradable_and_triviaqa_questions_are_left_out():
    chosen, left_out = nq_open.choose_questions(ROWS, TRIVIA)
    assert chosen == ["nq_0000", "nq_0003"]
    assert left_out == {"ungradable": ["nq_0001"], "in_triviaqa_splits": {"nq_0002": "tc_1"}}


def test_records_follow_the_ids_and_drop_blank_or_repeated_answers():
    records = nq_open.records_for(["nq_0003", "nq_0000"], ROWS)
    assert records[0] == {"question_id": "nq_0003", "question": "what is the capital of france", "aliases": ["Paris"]}
    assert records[1]["aliases"] == ["William Shakespeare", "Shakespeare"]


def test_an_id_past_the_dataset_is_refused():
    with pytest.raises(KeyError, match="nq_0009"):
        nq_open.records_for(["nq_0009"], ROWS)


@pytest.mark.parametrize("name", ["tc_12", "nq_", "nq_x1", "12"])
def test_other_ids_are_refused(name):
    with pytest.raises(ValueError, match="not a Natural Questions id"):
        nq_open.row_number(name)


def write_list(path, rows, columns=("question_id", "split")):
    pd.DataFrame(rows, columns=list(columns)).to_csv(path, index=False)
    return path


@pytest.mark.parametrize("rows,message", [
    ([], "each question once"),
    ([("nq_0001", "test"), ("nq_0001", "test")], "each question once"),
    ([("nq_0001", "fit")], "test split only"),
    ([("nq_0002", "test"), ("nq_0001", "test")], "dataset order"),
])
def test_a_bad_question_list_is_refused(tmp_path, rows, message):
    with pytest.raises(ValueError, match=message):
        nq_open.load_question_file(write_list(tmp_path / "nq.csv", rows))


def test_the_triviaqa_splits_file_is_not_a_question_list():
    with pytest.raises(ValueError, match="columns"):
        nq_open.load_question_file(ROOT / "data" / "splits.csv")


def test_only_the_test_split_exists():
    table = nq_open.load_question_file(QUESTIONS)
    assert len(nq_open.ids_for(table, "test")) == 3606
    with pytest.raises(ValueError, match="'fit'"):
        nq_open.ids_for(table, "fit")


def test_the_committed_list_matches_its_meta_and_the_rule():
    meta = json.loads(META.read_text(encoding="utf-8"))
    ids = set(nq_open.load_question_file(QUESTIONS)["question_id"])
    left_out = set(meta["left_out"]["ungradable"]) | set(meta["left_out"]["in_triviaqa_splits"])
    every_row = set()
    for number in range(meta["source_rows"]):
        every_row.add(nq_open.question_id(number))
    # no other question is missing
    assert ids | left_out == every_row and not ids & left_out
    assert meta["questions"] == len(ids) and meta["dataset_revision"] == nq_open.DATASET_REVISION
    assert meta["triviaqa_splits_sha256"] == sha256_file(ROOT / "data" / "splits.csv")


@pytest.mark.slow
def test_the_list_is_what_the_pinned_dataset_gives():
    rows = nq_open.load_nq_open()
    meta = json.loads(META.read_text(encoding="utf-8"))
    assert len(rows) == meta["source_rows"]
    trivia = {}
    for split in ALL_SPLITS:
        for record in triviaqa.load_records(split, str(ROOT / "data" / "splits.csv")):
            trivia[record["question_id"]] = record["question"]
    chosen, left_out = nq_open.choose_questions(rows, trivia)
    assert chosen == nq_open.load_question_file(QUESTIONS)["question_id"].tolist()
    assert left_out == meta["left_out"]
    records = nq_open.load_records("test", QUESTIONS)
    assert len(records) == 3606 and records[0]["question"] == rows[0]["question"]
