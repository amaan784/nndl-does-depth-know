"""build data/nq_open.csv and data/nq_open_meta.json from Natural Questions Open

    python scripts/make_nq_questions.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ddk.data.nq_open import DATASET, DATASET_REVISION, SOURCE_SPLIT, SUBSET, choose_questions, load_nq_open
from ddk.data.nq_open import question_table
from ddk.data.splits import ALL_SPLITS
from ddk.data.triviaqa import load_records
from ddk.run import sha256_file


def trivia_questions(splits_file: str) -> dict:
    """question text for every TriviaQA id the project uses, lens prompts included"""
    questions = {}
    for split in ALL_SPLITS:
        for record in load_records(split, splits_file):
            questions[record["question_id"]] = record["question"]
    return questions


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", default="data/splits.csv", help="the TriviaQA splits to stay clear of")
    parser.add_argument("--out", default="data/nq_open.csv")
    args = parser.parse_args()

    rows = load_nq_open()
    chosen, left_out = choose_questions(rows, trivia_questions(args.splits))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    question_table(chosen).to_csv(out, index=False, lineterminator="\n")
    meta = {
        "dataset": DATASET,
        "subset": SUBSET,
        "dataset_revision": DATASET_REVISION,
        "source_split": SOURCE_SPLIT,
        "source_rows": len(rows),
        "questions": len(chosen),
        "left_out": left_out,
        "triviaqa_splits_sha256": sha256_file(args.splits),
    }
    text = json.dumps(meta, indent=2) + "\n"
    out.with_name("nq_open_meta.json").write_text(text, encoding="utf-8")
    print(json.dumps({"questions": len(chosen), "left_out": left_out}))


if __name__ == "__main__":
    main()
