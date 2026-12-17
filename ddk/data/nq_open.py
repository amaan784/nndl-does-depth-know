"""Natural Questions Open, the question set the frozen detectors are transferred to

the dataset has no question ids, so an id is the row number in the pinned validation split.
every validation question is used, in dataset order, except two kinds that the rule leaves
out before any model sees them: questions no answer can match, because every accepted answer
is empty after normalization, and questions that also are in the TriviaQA splits
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path

import pandas as pd

from ddk.grading import is_gradable, normalize

DATASET = "google-research-datasets/nq_open"
SUBSET = "nq_open"
DATASET_REVISION = "5dd9790a83002ad084ddeb7c420dc716852c6f28"
SOURCE_SPLIT = "validation"
# the detectors are frozen, so these questions are only ever a test split
SPLIT = "test"
QUESTIONS_FILE = "nq_open.csv"
COLUMNS = ["question_id", "split"]


def question_id(row_number: int) -> str:
    return f"nq_{row_number:04d}"


def row_number(name: str) -> int:
    """the dataset row an id names"""
    digits = name.removeprefix("nq_")
    if digits == name or not digits.isdigit():
        raise ValueError(f"{name!r} is not a Natural Questions id")
    return int(digits)


def accepted_answers(answers: Iterable[str]) -> list[str]:
    """the accepted answers without blanks or repeats, in dataset order"""
    accepted = []
    for answer in answers:
        if answer.strip() and answer not in accepted:
            accepted.append(answer)
    return accepted


def choose_questions(rows: Iterable[Mapping], trivia_questions: Mapping[str, str]) -> tuple[list[str], dict]:
    """ids to evaluate, plus the ids left out by reason

    trivia_questions maps each TriviaQA id in the splits file to its question text. texts are
    compared after the grader's normalization, so case and punctuation do not hide a match
    """
    trivia_ids = {}
    for trivia_id, text in trivia_questions.items():
        trivia_ids[normalize(text)] = trivia_id
    chosen = []
    ungradable = []
    in_triviaqa = {}
    for number, row in enumerate(rows):
        name = question_id(number)
        text = normalize(row["question"])
        if not is_gradable(accepted_answers(row["answer"])):
            ungradable.append(name)
        elif text in trivia_ids:
            in_triviaqa[name] = trivia_ids[text]
        else:
            chosen.append(name)
    return chosen, {"ungradable": ungradable, "in_triviaqa_splits": in_triviaqa}


def question_table(ids: list[str]) -> pd.DataFrame:
    return pd.DataFrame({"question_id": ids, "split": SPLIT}, columns=COLUMNS)


def load_question_file(path: str | Path) -> pd.DataFrame:
    """the committed question list, refusing a file that is not one"""
    table = pd.read_csv(path, dtype=str)
    if list(table.columns) != COLUMNS:
        raise ValueError(f"{path} has columns {list(table.columns)}, expected {COLUMNS}")
    if table.empty or not table["question_id"].is_unique:
        raise ValueError(f"{path} must list each question once")
    if set(table["split"].tolist()) != {SPLIT}:
        raise ValueError(f"{path} may hold the {SPLIT} split only")
    numbers = []
    for name in table["question_id"]:
        numbers.append(row_number(name))
    if numbers != sorted(numbers):
        raise ValueError(f"{path} is not in dataset order")
    return table


def ids_for(table: pd.DataFrame, split: str) -> list[str]:
    if split != SPLIT:
        raise ValueError(f"Natural Questions has the {SPLIT} split only, not {split!r}")
    return table["question_id"].tolist()


def load_nq_open(revision: str = DATASET_REVISION):
    """the validation split at the pinned revision"""
    from datasets import load_dataset

    return load_dataset(DATASET, SUBSET, split=SOURCE_SPLIT, revision=revision)


def records_for(ids: list[str], rows) -> list[dict]:
    """records in the order of ids, each with question_id, question and aliases"""
    records = []
    for name in ids:
        number = row_number(name)
        if number >= len(rows):
            raise KeyError(f"{name} is past the dataset's {len(rows)} rows")
        row = rows[number]
        records.append({"question_id": name, "question": row["question"], "aliases": accepted_answers(row["answer"])})
    return records


def load_records(split: str, splits_file: str | Path = f"data/{QUESTIONS_FILE}") -> list[dict]:
    ids = ids_for(load_question_file(splits_file), split)
    return records_for(ids, load_nq_open())
