"""semantic entropy over sampled answers, the plan's expensive baseline

answers are clustered by meaning and the entropy of the cluster shares is the error risk
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from ddk.grading import normalize
from ddk.run import git_state, sha256_file

SUBSET_SIZE = 500
SUBSET_SPLIT = "test"
SUBSET_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
# a prefix of the split order, so a --limit run covers it and passes the handoff check
SUBSET_RULE = "the first 500 test questions in data/splits.csv order"
SAMPLES_PER_QUESTION = 10
SAMPLE_TEMPERATURE = 1.0
# the nli model of kuhn et al. (2023), whose clustering rule this follows
NLI_MODEL = "microsoft/deberta-large-mnli"
MEANING_RULE = (
    "two answers share a meaning when their normalized text is equal with punctuation both "
    "dropped and spaced, or when each entails the other with the question as context, "
    "blank answers form their own meaning"
)
RUN_FIELDS = (
    "run_id", "model_name", "model_revision", "precision", "split", "seed", "n_questions", "decoding",
    "dataset_revision", "splits_file_sha256", "grader_version", "cache_schema_version",
)


def pick_subset(splits: pd.DataFrame, size: int = SUBSET_SIZE) -> pd.DataFrame:
    """the first test question ids in file order, which the seeded split already shuffled"""
    pool = splits.loc[splits["split"] == SUBSET_SPLIT, "question_id"].tolist()
    if len(set(pool)) != len(pool):
        raise ValueError("question ids in the splits file must be unique")
    if not 0 < size <= len(pool):
        raise ValueError(f"cannot take {size} questions from {len(pool)} {SUBSET_SPLIT} questions")
    return pd.DataFrame({"question_id": pool[:size], "split": SUBSET_SPLIT, "test_position": range(size)})


def same_text(first: str, second: str) -> bool:
    """equal after normalization with punctuation dropped and spaced, so 1.5 and 15 differ"""
    plain = normalize(first)
    if not plain:
        return False
    spaced = normalize(first, punct_as_space=True)
    return plain == normalize(second) and spaced == normalize(second, punct_as_space=True)


def same_meaning(question: str, first: str, second: str, entails) -> bool:
    """bidirectional entailment with the question in front of each answer"""
    first_blank = not str(first).strip()
    second_blank = not str(second).strip()
    # a blank answer never entails or is entailed by a real one
    if first_blank or second_blank:
        return first_blank and second_blank
    if same_text(first, second):
        return True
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
    values = np.asarray(labels)
    if values.size == 0:
        raise ValueError("entropy needs at least one answer")
    if not np.issubdtype(values.dtype, np.integer):
        raise ValueError(f"cluster labels must be integers, got {values.dtype}")
    if values.min() < 0:
        raise ValueError("cluster labels must be non-negative")
    counts = np.bincount(values)
    shares = counts[counts > 0] / values.size
    return 0.0 - float((shares * np.log(shares)).sum())


def max_entropy(samples: int = SAMPLES_PER_QUESTION) -> float:
    """the value when every sample has its own meaning, log of the sample count"""
    return math.log(samples)


class NliEntailment:
    """entailment decisions from an nli classifier, cached per (premise, hypothesis)"""

    def __init__(self, model_name: str = NLI_MODEL, revision: str | None = None, device: str = "auto"):
        import torch
        import transformers
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        from ddk.device import resolve_device
        from ddk.models import resolve_revision

        self.torch = torch
        self.device = resolve_device(device)
        # one commit for both loads, so neither follows a moving branch
        commit = resolve_revision(model_name, revision or "main")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, revision=commit)
        # the plain torch layers, as ddk.models loads them
        model = AutoModelForSequenceClassification.from_pretrained(model_name, revision=commit, use_kernels=False)
        self.model = model.to(self.device).eval()
        self.entailment_index = None
        for index, label in self.model.config.id2label.items():
            if str(label).lower() == "entailment":
                self.entailment_index = int(index)
        if self.entailment_index is None:
            raise ValueError(f"{model_name} has no entailment label in {self.model.config.id2label}")
        self.name = model_name
        self.revision = commit
        self.versions = {"torch": torch.__version__, "transformers": transformers.__version__}
        self.cache = {}

    def __call__(self, premise: str, hypothesis: str) -> bool:
        key = (premise, hypothesis)
        if key not in self.cache:
            encoded = self.tokenizer(premise, hypothesis, return_tensors="pt", truncation=True).to(self.device)
            with self.torch.no_grad():
                logits = self.model(**encoded).logits[0]
            self.cache[key] = int(logits.argmax()) == self.entailment_index
        return self.cache[key]


def read_subset(path: str | Path) -> pd.DataFrame:
    subset = pd.read_csv(path, dtype={"question_id": str})
    if subset.empty:
        raise ValueError(f"{path} holds no questions")
    if not subset["question_id"].is_unique:
        raise ValueError(f"{path} repeats question ids")
    if set(subset["split"].tolist()) != {SUBSET_SPLIT}:
        raise ValueError(f"{path} must hold {SUBSET_SPLIT} questions only")
    return subset


def check_sampling_run(manifest: dict, samples: int) -> None:
    """the sampled run must use the plan's sampling mode on held-out questions"""
    if manifest.get("model_name") != SUBSET_MODEL:
        raise ValueError(f"the subset compares {SUBSET_MODEL}, the run used {manifest.get('model_name')}")
    decoding = manifest.get("decoding", {})
    if not decoding.get("do_sample"):
        raise ValueError("semantic entropy needs a sampled run, this run decodes greedily")
    if decoding.get("temperature") != SAMPLE_TEMPERATURE:
        raise ValueError(f"expected temperature {SAMPLE_TEMPERATURE}, the run used {decoding.get('temperature')}")
    if decoding.get("num_samples") != samples:
        raise ValueError(f"expected {samples} samples per question, the run drew {decoding.get('num_samples')}")
    if manifest.get("split") != SUBSET_SPLIT:
        raise ValueError(f"the subset is drawn from {SUBSET_SPLIT}, the run covers {manifest.get('split')}")


def semantic_entropy_table(answers: pd.DataFrame, subset: pd.DataFrame, entails, manifest: dict,
                           samples: int = SAMPLES_PER_QUESTION) -> pd.DataFrame:
    """one row per subset question with its clusters and entropy, every subset id required"""
    wanted = subset["question_id"].tolist()
    present = set(answers["question_id"].tolist())
    missing = []
    for question_id in wanted:
        if question_id not in present:
            missing.append(question_id)
    if missing:
        raise ValueError(f"{len(missing)} subset questions have no samples, first {missing[0]}")

    rows = []
    grouped = answers[answers["question_id"].isin(set(wanted))].groupby("question_id")
    for question_id in wanted:
        group = grouped.get_group(question_id).sort_values("sample_idx")
        if group["sample_idx"].tolist() != list(range(samples)):
            raise ValueError(f"{question_id} has samples {group['sample_idx'].tolist()}, expected 0..{samples - 1}")
        texts = group["extracted_answer"].fillna("").tolist()
        labels = cluster_answers(str(group["question"].iloc[0]), texts, entails)
        rows.append({
            "question_id": question_id,
            "run_id": manifest.get("run_id"),
            "model_name": manifest.get("model_name"),
            "model_revision": manifest.get("model_revision"),
            "n_samples": len(labels),
            "n_clusters": max(labels) + 1,
            "semantic_entropy": cluster_entropy(labels),
            "cluster_labels": labels,
        })
    return pd.DataFrame(rows)


def write_semantic_entropy(run_dir: str | Path, subset_csv: str | Path, out_dir: str | Path, entails,
                           samples: int = SAMPLES_PER_QUESTION) -> dict:
    """semantic_entropy.parquet and its meta for one sampled run"""
    run = Path(run_dir)
    manifest = json.loads((run / "manifest.json").read_text())
    check_sampling_run(manifest, samples)
    subset = read_subset(subset_csv)
    answers = pd.read_parquet(run / "answers.parquet")
    table = semantic_entropy_table(answers, subset, entails, manifest, samples)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out / "semantic_entropy.parquet", index=False)
    source = {}
    for name in RUN_FIELDS:
        source[name] = manifest.get(name)
    meta = {
        **source,
        "answers_sha256": sha256_file(run / "answers.parquet"),
        "subset_file_sha256": sha256_file(subset_csv),
        "subset_rule": SUBSET_RULE,
        "questions": len(table),
        "ignored_questions": len(set(answers["question_id"].tolist()) - set(subset["question_id"].tolist())),
        "nli_model": getattr(entails, "name", None),
        "nli_revision": getattr(entails, "revision", None),
        "nli_device": str(getattr(entails, "device", None)),
        "nli_versions": getattr(entails, "versions", None),
        "meaning_rule": MEANING_RULE,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **git_state(),
    }
    (out / "semantic_entropy_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta
