"""Checkpointed, resumable generation and cache runs.

The question list is cut into chunks of `checkpoint_every` questions and each chunk into
batches of `batch_size` (the last batch of a chunk may be smaller). Chunk and batch
boundaries depend only on the question order and these two settings, so a resumed run
feeds the model exactly the same batches as a clean run. Sampled runs
seed every batch from (seed, batch start), so they also reproduce after a resume.

For each chunk: generate, grade, cache, write shards/answers_<start>.parquet and
shards/layers_<start>.parquet atomically, then record the chunk in progress.json.
A crash between the shard write and the progress update leaves an unrecorded shard,
which is regenerated and overwritten on resume, so it appears exactly once.
On completion the shards are joined into answers.parquet and token_layers.parquet.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pandas as pd

from ddk.cache_run import (
    AlignmentError,
    _atomic_parquet,
    _atomic_text,
    alignment_check,
    cache_frame,
    cache_manifest_fields,
    merge_stats,
)
from ddk.config import RunConfig, save_config
from ddk.generate import generate_batch
from ddk.run import answer_row, manifest, run_start

PROGRESS = "progress.json"


class ResumeMismatch(RuntimeError):
    pass


def lm_info(lm) -> dict:
    return {k: getattr(lm, k) for k in ("name", "revision", "precision", "device", "dtype", "num_layers", "hub_generation_config")}


def fingerprint(cfg: RunConfig, lm, lens, question_ids: list[str], do_cache: bool) -> str:
    """Everything that must match for a resume to continue an earlier run."""
    payload = {
        "config": cfg.to_dict(),
        "model_revision": lm.revision,
        "precision": lm.precision,
        "lens": None if not do_cache else {"name": lens.name, "meta": getattr(lens, "meta", None)},
        "question_ids": hashlib.sha256("\n".join(question_ids).encode()).hexdigest(),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


def batch_seed(seed: int, batch_start: int) -> int:
    return seed * 1_000_003 + batch_start


def _chunk(cfg, lm, lens, records, start, generate_fn, do_cache, info):
    import torch

    rows = []
    for b in range(0, len(records), cfg.batch_size):
        batch = records[b : b + cfg.batch_size]
        if cfg.decoding.do_sample:
            torch.manual_seed(batch_seed(cfg.seed, start + b))
        outs = generate_fn(lm, [r["question"] for r in batch], cfg.decoding)
        for rec, samples in zip(batch, outs):
            rows.extend(answer_row(cfg, info, rec, s) for s in samples)
    answers = pd.DataFrame(rows)
    if not do_cache:
        return answers, None, None
    return cache_frame(answers, lm, lens)


def run(cfg: RunConfig, lm, records: list[dict], lens=None, do_cache: bool = True,
        generate_fn=generate_batch, log=print) -> dict:
    """Run or resume `cfg` over `records`. Returns the final alignment check (or {} without cache)."""
    out = Path(cfg.output_dir) / cfg.run_id
    shards = out / "shards"
    shards.mkdir(parents=True, exist_ok=True)
    ids = [r["question_id"] for r in records]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate question IDs in records")
    fp = fingerprint(cfg, lm, lens, ids, do_cache)
    info = lm_info(lm)

    prog_path = out / PROGRESS
    if prog_path.exists():
        prog = json.loads(prog_path.read_text())
        if prog["fingerprint"] != fp:
            raise ResumeMismatch(f"{out} holds a different run (config, model, lens or questions changed)")
        if prog.get("finalized"):
            log(f"{out} already complete")
            return prog.get("check", {})
        log(f"resuming {cfg.run_id}: {prog['done']}/{len(ids)} questions done")
    else:
        prog = {"fingerprint": fp, "start": run_start(), "done": 0, "chunks": []}
        save_config(cfg, out / "run_config.yaml")
        _atomic_text(json.dumps(prog, indent=2) + "\n", prog_path)

    for start in range(prog["done"], len(ids), cfg.checkpoint_every):
        chunk = records[start : start + cfg.checkpoint_every]
        answers, layers, stats = _chunk(cfg, lm, lens, chunk, start, generate_fn, do_cache, info)
        got = answers.drop_duplicates("question_id")["question_id"].tolist()
        if got != [r["question_id"] for r in chunk]:
            raise RuntimeError(f"chunk at {start} produced questions out of order")
        if stats is not None:
            check = alignment_check(stats, answers, lens.name)
            if not check["passed"]:
                raise AlignmentError(f"chunk at {start} out of alignment bounds: {check}")
            _atomic_parquet(layers, shards / f"layers_{start:06d}.parquet")
        _atomic_parquet(answers, shards / f"answers_{start:06d}.parquet")
        prog["chunks"].append({"start": start, "n": len(chunk), "stats": stats})
        prog["done"] = start + len(chunk)
        _atomic_text(json.dumps(prog, indent=2) + "\n", prog_path)
        log(f"checkpoint {prog['done']}/{len(ids)}")

    return _finalize(cfg, lm, lens, ids, prog, out, do_cache, info, log)


def _finalize(cfg, lm, lens, ids, prog, out, do_cache, info, log) -> dict:
    shards = out / "shards"
    starts = [c["start"] for c in prog["chunks"]]
    answers = pd.concat([pd.read_parquet(shards / f"answers_{s:06d}.parquet") for s in starts], ignore_index=True)
    if answers.duplicated(["question_id", "sample_idx"]).any():
        raise RuntimeError("duplicate (question_id, sample_idx) rows after joining shards")
    if answers.drop_duplicates("question_id")["question_id"].tolist() != ids:
        raise RuntimeError("joined shards do not match the question list")

    man = manifest(cfg, info, cfg.batch_size, len(ids), prog["start"])
    check = {}
    if do_cache:
        layers = pd.concat([pd.read_parquet(shards / f"layers_{s:06d}.parquet") for s in starts], ignore_index=True)
        check = alignment_check(merge_stats([c["stats"] for c in prog["chunks"]]), answers, lens.name)
        _atomic_parquet(layers, out / "token_layers.parquet")
        _atomic_text(json.dumps(check, indent=2) + "\n", out / "alignment_check.json")
        man.update(cache_manifest_fields(lm, lens, len(layers)))
    _atomic_parquet(answers, out / "answers.parquet")
    man["checkpoints"] = len(starts)
    _atomic_text(json.dumps(man, indent=2) + "\n", out / "manifest.json")

    prog.update(finalized=True, check=check)
    _atomic_text(json.dumps(prog, indent=2) + "\n", out / PROGRESS)
    shutil.rmtree(shards)
    acc = answers["correct_strict"].mean()
    log(f"done: {len(answers)} rows, strict acc {acc:.3f}, {len(starts)} checkpoints")
    return check
