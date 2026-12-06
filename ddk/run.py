"""Assemble graded answer rows and the run manifest."""

from __future__ import annotations

import hashlib
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from ddk.config import CACHE_SCHEMA_VERSION, RunConfig
from ddk.grading import GRADER_VERSION, extract_span, grade
from ddk.prompting import PROMPT_VERSION


def answer_row(cfg: RunConfig, lm_info: dict, record: dict, sample: dict) -> dict:
    """One answers.parquet row: identity, generation, and grade."""
    g = grade(sample["raw_output"], record["aliases"])
    start, end = extract_span(sample["raw_output"])
    return {
        "run_id": cfg.run_id,
        "question_id": record["question_id"],
        "split": cfg.data.split,
        "sample_idx": sample["sample_idx"],
        "model_name": lm_info["name"],
        "model_revision": lm_info["revision"],
        "precision": lm_info["precision"],
        "question": record["question"],
        "aliases": list(record["aliases"]),
        "prompt": sample["prompt"],
        "prompt_token_ids": sample["prompt_token_ids"],
        "gen_token_ids": sample["gen_token_ids"],
        "token_logprobs": sample["token_logprobs"],
        "stopped_by": sample["stopped_by"],
        "raw_output": sample["raw_output"],
        "extracted_answer": g.extracted_answer,
        "answer_char_start": start,
        "answer_char_end": end,
        "normalized_answer": g.normalized_answer,
        "matched_alias": g.matched_alias,
        "match_type": g.match_type,
        "correct_strict": g.correct_strict,
        "correct_lenient": g.correct_lenient,
    }


def _git(*args: str) -> str | None:
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None


def git_state() -> dict:
    """Commit and whether tracked files have uncommitted changes, from the current directory."""
    status = _git("status", "--porcelain", "--untracked-files=no")
    return {"git_commit": _git("rev-parse", "HEAD"), "git_dirty": None if status is None else bool(status)}


def sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_start() -> dict:
    """Call before generation: start time and git state at the moment the run began."""
    return {"started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), **git_state()}


def library_versions() -> dict:
    """Versions that can change outputs. bitsandbytes only where installed (CUDA runs)."""
    import importlib.metadata as md

    import torch
    import transformers

    out = {"python": platform.python_version(), "torch": torch.__version__, "transformers": transformers.__version__}
    try:
        out["bitsandbytes"] = md.version("bitsandbytes")
    except md.PackageNotFoundError:
        pass
    return out


def manifest(cfg: RunConfig, lm_info: dict, batch_size: int, n_questions: int, start: dict) -> dict:
    from ddk.data.splits import DATASET, DATASET_REVISION, SUBSET
    from ddk.generate import generation_settings

    return {
        "run_id": cfg.run_id,
        **start,
        "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model_name": lm_info["name"],
        "model_revision": lm_info["revision"],
        "tokenizer_revision": lm_info["revision"],
        "precision": lm_info["precision"],
        "dtype": lm_info["dtype"],
        "device": lm_info["device"],
        "num_layers": lm_info["num_layers"],
        "split": cfg.data.split,
        "n_questions": n_questions,
        "seed": cfg.seed,
        "decoding": vars(cfg.decoding),
        "generation_settings": generation_settings(cfg.decoding),
        "hub_generation_config_replaced": lm_info.get("hub_generation_config"),
        "quantization": lm_info.get("quantization"),
        "batch_size": batch_size,
        "prompt_version": PROMPT_VERSION,
        "grader_version": GRADER_VERSION,
        "cache_schema_version": CACHE_SCHEMA_VERSION,
        "dataset": DATASET,
        "dataset_subset": SUBSET,
        "dataset_revision": DATASET_REVISION,
        "splits_file_sha256": sha256_file(cfg.data.splits_file),
        "versions": library_versions(),
        "platform": platform.platform(),
    }
