"""the question set a run config names: its pinned source, its question ids and its records"""

from __future__ import annotations

from pathlib import Path

from ddk.config import DataConfig
from ddk.data import nq_open, splits, triviaqa

# dataset name on the hub -> its subset and pinned revision
SOURCES = {
    splits.DATASET: (splits.SUBSET, splits.DATASET_REVISION),
    nq_open.DATASET: (nq_open.SUBSET, nq_open.DATASET_REVISION),
}


def dataset_fields(dataset: str) -> dict:
    """the manifest's dataset fields, refusing a dataset the project does not pin"""
    if dataset not in SOURCES:
        raise ValueError(f"unknown dataset {dataset!r}, expected one of {sorted(SOURCES)}")
    subset, revision = SOURCES[dataset]
    return {"dataset": dataset, "dataset_subset": subset, "dataset_revision": revision}


def load_records(data: DataConfig) -> list[dict]:
    """question, aliases and id for every question of the config's split"""
    subset = dataset_fields(data.dataset)["dataset_subset"]
    if data.subset != subset:
        raise ValueError(f"{data.dataset} is read as subset {subset!r}, the config says {data.subset!r}")
    if data.dataset == nq_open.DATASET:
        return nq_open.load_records(data.split, data.splits_file)
    return triviaqa.load_records(data.split, data.splits_file)


def question_file(dataset: str | None, splits_file: str | Path) -> Path:
    """the file that lists a run's questions, next to the TriviaQA splits file"""
    if dataset == nq_open.DATASET:
        return Path(splits_file).with_name(nq_open.QUESTIONS_FILE)
    return Path(splits_file)


def question_ids(dataset: str | None, path: str | Path, split: str) -> list[str]:
    """a split's ids in run order. older manifests without a dataset field are TriviaQA runs"""
    if dataset == nq_open.DATASET:
        return nq_open.ids_for(nq_open.load_question_file(path), split)
    return splits.ids_for(splits.load_split_file(str(path)), split)
