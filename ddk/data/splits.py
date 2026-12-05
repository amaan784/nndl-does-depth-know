"""Fixed experimental split over TriviaQA (rc.nocontext).

From the validation split: fit (1,000) / val (1,000) / test (3,000), with a 200-question
pilot flagged inside fit ∪ val. From the train split: lens-training prompts, disjoint
from the experimental questions by construction.

TriviaQA rc.nocontext repeats each question once per evidence source, so rows are
collapsed to one per question_id. IDs whose repeated rows disagree (question text or
answer) are excluded rather than resolved arbitrarily.
"""

from __future__ import annotations

import random
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import pandas as pd

DATASET = "mandarjoshi/trivia_qa"
SUBSET = "rc.nocontext"
DATASET_REVISION = "0f7faf33a3908546c6fd5b73a660e0f8ff173c2f"

EXPERIMENT_SPLITS = ("fit", "val", "test")
ALL_SPLITS = (*EXPERIMENT_SPLITS, "lens")
COLUMNS = ["question_id", "split", "source_split", "pilot"]


@dataclass(frozen=True)
class SplitSizes:
    fit: int = 1000
    val: int = 1000
    test: int = 3000
    pilot: int = 200
    lens: int = 5000


def dedupe(rows: Iterable[Mapping]) -> tuple[dict[str, dict], list[str]]:
    """Collapse rows to one per question_id.

    Each row needs question_id, question, answer (with value and aliases).
    Returns (unique records keyed by ID, sorted list of excluded conflicting IDs).
    """
    seen: dict[str, dict] = {}
    signature: dict[str, tuple] = {}
    conflicts: set[str] = set()
    for row in rows:
        qid = row["question_id"]
        ans = row["answer"]
        sig = (row["question"], ans["value"], tuple(ans["aliases"]))
        if qid not in seen:
            seen[qid] = {"question_id": qid, "question": row["question"], "answer": ans}
            signature[qid] = sig
        elif signature[qid] != sig:
            conflicts.add(qid)
    for qid in conflicts:
        del seen[qid]
    return seen, sorted(conflicts)


def make_splits(
    validation_ids: Iterable[str],
    train_ids: Iterable[str],
    seed: int,
    sizes: SplitSizes = SplitSizes(),
) -> pd.DataFrame:
    """Deterministically assign IDs to splits.

    Inputs are sorted before shuffling, so the result depends only on the ID sets
    and the seed, not on dataset row order.
    """
    val_pool = sorted(set(validation_ids))
    train_pool = sorted(set(train_ids))
    n_exp = sizes.fit + sizes.val + sizes.test
    if len(val_pool) < n_exp:
        raise ValueError(f"validation pool has {len(val_pool)} IDs, need {n_exp}")
    if len(train_pool) < sizes.lens:
        raise ValueError(f"train pool has {len(train_pool)} IDs, need {sizes.lens}")
    if sizes.pilot > sizes.fit + sizes.val:
        raise ValueError("pilot must fit inside fit ∪ val")

    rng = random.Random(seed)
    chosen = rng.sample(val_pool, n_exp)
    fit = chosen[: sizes.fit]
    val = chosen[sizes.fit : sizes.fit + sizes.val]
    test = chosen[sizes.fit + sizes.val :]
    pilot = set(rng.sample(sorted(fit + val), sizes.pilot))
    lens = rng.sample(train_pool, sizes.lens)

    rows = (
        [(q, "fit", "validation") for q in fit]
        + [(q, "val", "validation") for q in val]
        + [(q, "test", "validation") for q in test]
        + [(q, "lens", "train") for q in lens]
    )
    df = pd.DataFrame(rows, columns=COLUMNS[:3])
    df["pilot"] = df["question_id"].isin(pilot).astype(int)
    return df[COLUMNS]


def validate_splits(df: pd.DataFrame, sizes: SplitSizes = SplitSizes()) -> None:
    """Raise AssertionError if counts, uniqueness, disjointness or pilot placement are wrong."""
    assert list(df.columns) == COLUMNS, f"columns {list(df.columns)} != {COLUMNS}"
    assert df["question_id"].is_unique, "duplicate question_id across splits"
    counts = df["split"].value_counts().to_dict()
    expected = {"fit": sizes.fit, "val": sizes.val, "test": sizes.test, "lens": sizes.lens}
    assert counts == expected, f"split counts {counts} != {expected}"
    assert set(df.loc[df["split"] == "lens", "source_split"]) == {"train"}
    assert set(df.loc[df["split"] != "lens", "source_split"]) == {"validation"}
    pilot = df[df["pilot"] == 1]
    assert len(pilot) == sizes.pilot, f"pilot has {len(pilot)} rows"
    assert set(pilot["split"]) <= {"fit", "val"}, "pilot must come from fit ∪ val"


def ids_for(df: pd.DataFrame, split: str) -> list[str]:
    """IDs for a run split: fit | val | test | lens | pilot (in file order)."""
    if split == "pilot":
        return df.loc[df["pilot"] == 1, "question_id"].tolist()
    if split not in ALL_SPLITS:
        raise ValueError(f"unknown split {split!r}")
    return df.loc[df["split"] == split, "question_id"].tolist()


def load_split_file(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"question_id": str, "split": str, "source_split": str, "pilot": int})
    validate_splits(df)
    return df


def load_triviaqa(split: str, revision: str = DATASET_REVISION):
    """Load one TriviaQA rc.nocontext split ('train' or 'validation') at a pinned revision."""
    from datasets import load_dataset

    return load_dataset(DATASET, SUBSET, split=split, revision=revision)
