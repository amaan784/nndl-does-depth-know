"""TriviaQA records (question text and aliases) for the IDs of a run split."""

from __future__ import annotations

from collections.abc import Mapping

from ddk.data.splits import dedupe, ids_for, load_split_file, load_triviaqa
from ddk.grading import alias_list


def records_for(ids: list[str], records_by_id: Mapping[str, dict]) -> list[dict]:
    """Records in the order of `ids`, each with question_id, question and aliases."""
    missing = [q for q in ids if q not in records_by_id]
    if missing:
        raise KeyError(f"{len(missing)} split IDs not in the dataset, e.g. {missing[:3]}")
    return [
        {
            "question_id": q,
            "question": records_by_id[q]["question"],
            "aliases": alias_list(records_by_id[q]["answer"]),
        }
        for q in ids
    ]


def load_records(split: str, splits_file: str = "data/splits.csv") -> list[dict]:
    """Records for a run split (pilot, fit, val, test or lens) in splits-file order."""
    df = load_split_file(splits_file)
    ids = ids_for(df, split)
    source = "train" if split == "lens" else "validation"
    ds = load_triviaqa(source).select_columns(["question_id", "question", "answer"])
    by_id, _ = dedupe(ds)
    return records_for(ids, by_id)
