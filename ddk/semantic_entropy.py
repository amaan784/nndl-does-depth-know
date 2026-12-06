"""semantic entropy over sampled answers, the plan's expensive baseline

answers are clustered by meaning and the entropy of the cluster shares is the error risk
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from ddk.grading import normalize

SUBSET_SIZE = 500
SUBSET_SEED = 0
SUBSET_SPLIT = "test"
SAMPLES_PER_QUESTION = 10
MEANING_RULE = (
    "two answers share a meaning when their normalized text is equal, or when each entails "
    "the other with the question as context, empty answers form their own meaning"
)


def pick_subset(splits: pd.DataFrame, size: int = SUBSET_SIZE, seed: int = SUBSET_SEED) -> pd.DataFrame:
    """a seeded draw of test question ids, made from split labels alone before the freeze"""
    pool = sorted(splits.loc[splits["split"] == SUBSET_SPLIT, "question_id"].tolist())
    if len(set(pool)) != len(pool):
        raise ValueError("question ids in the splits file must be unique")
    if not 0 < size <= len(pool):
        raise ValueError(f"cannot draw {size} questions from {len(pool)} {SUBSET_SPLIT} questions")
    rng = np.random.default_rng(seed)
    positions = sorted(rng.choice(len(pool), size=size, replace=False).tolist())
    chosen = []
    for position in positions:
        chosen.append(pool[position])
    return pd.DataFrame({"question_id": chosen, "split": SUBSET_SPLIT, "subset_seed": seed})


def same_meaning(question: str, first: str, second: str, entails) -> bool:
    """bidirectional entailment with the question in front of each answer"""
    first_norm = normalize(first)
    second_norm = normalize(second)
    if first_norm == second_norm:
        return True
    # an empty answer never entails or is entailed by a real one
    if not first_norm or not second_norm:
        return False
    first_claim = f"{question} {first}"
    second_claim = f"{question} {second}"
    return bool(entails(first_claim, second_claim)) and bool(entails(second_claim, first_claim))


def cluster_answers(question: str, answers, entails) -> list[int]:
    """greedy clustering: an answer joins the first cluster whose first member shares its meaning"""
    representatives = []
    labels = []
    for answer in answers:
        label = None
        for index, representative in enumerate(representatives):
            if same_meaning(question, representative, answer, entails):
                label = index
                break
        if label is None:
            representatives.append(answer)
            label = len(representatives) - 1
        labels.append(label)
    return labels


def cluster_entropy(labels) -> float:
    """minus the sum of p log p over cluster shares, natural log, zero for one cluster"""
    values = np.asarray(labels, dtype=int)
    if values.size == 0:
        raise ValueError("entropy needs at least one answer")
    if values.min() < 0:
        raise ValueError("cluster labels must be non-negative")
    counts = np.bincount(values)
    shares = counts[counts > 0] / values.size
    return 0.0 - float((shares * np.log(shares)).sum())


def max_entropy(samples: int = SAMPLES_PER_QUESTION) -> float:
    """the value when every sample has its own meaning, log of the sample count"""
    return math.log(samples)
