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
SUBSET_SEED = 0
SUBSET_SPLIT = "test"
SAMPLES_PER_QUESTION = 10
SAMPLE_TEMPERATURE = 1.0
# the nli model of kuhn et al. (2023), whose clustering rule this follows
NLI_MODEL = "microsoft/deberta-large-mnli"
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


class NliEntailment:
    """entailment decisions from an nli classifier, cached per (premise, hypothesis)"""

    def __init__(self, model_name: str = NLI_MODEL, revision: str | None = None, device: str = "auto"):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        from ddk.device import resolve_device

        self.torch = torch
        self.device = resolve_device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
        model = AutoModelForSequenceClassification.from_pretrained(model_name, revision=revision)
        self.model = model.to(self.device).eval()
        self.entailment_index = None
        for index, label in self.model.config.id2label.items():
            if str(label).lower() == "entailment":
                self.entailment_index = int(index)
        if self.entailment_index is None:
            raise ValueError(f"{model_name} has no entailment label in {self.model.config.id2label}")
        self.name = model_name
        # the hub commit actually loaded, recorded instead of a hand-typed hash
        self.revision = getattr(self.model.config, "_commit_hash", None) or revision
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
    if not subset["question_id"].is_unique:
        raise ValueError(f"{path} repeats question ids")
    return subset


def check_sampling_run(manifest: dict, samples: int) -> None:
    """the sampled run must use the plan's sampling mode on held-out questions"""
    decoding = manifest.get("decoding", {})
    if not decoding.get("do_sample"):
        raise ValueError("semantic entropy needs a sampled run, this run decodes greedily")
    if decoding.get("temperature") != SAMPLE_TEMPERATURE:
        raise ValueError(f"expected temperature {SAMPLE_TEMPERATURE}, the run used {decoding.get('temperature')}")
    if decoding.get("num_samples") != samples:
        raise ValueError(f"expected {samples} samples per question, the run drew {decoding.get('num_samples')}")
    if manifest.get("split") != SUBSET_SPLIT:
        raise ValueError(f"the subset is drawn from {SUBSET_SPLIT}, the run covers {manifest.get('split')}")


def semantic_entropy_table(answers: pd.DataFrame, subset: pd.DataFrame, entails,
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
    table = semantic_entropy_table(answers, subset, entails, samples)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out / "semantic_entropy.parquet", index=False)
    meta = {
        "run_id": manifest.get("run_id"),
        "model_name": manifest.get("model_name"),
        "model_revision": manifest.get("model_revision"),
        "decoding": manifest.get("decoding"),
        "subset_file_sha256": sha256_file(subset_csv),
        "subset_seed": int(subset["subset_seed"].iloc[0]),
        "questions": len(table),
        "ignored_questions": len(set(answers["question_id"].tolist()) - set(subset["question_id"].tolist())),
        "nli_model": getattr(entails, "name", None),
        "nli_revision": getattr(entails, "revision", None),
        "meaning_rule": MEANING_RULE,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **git_state(),
    }
    (out / "semantic_entropy_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta
