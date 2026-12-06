"""Checkpointed, resumable generation and cache runs.

The question list is cut into chunks of `checkpoint_every` questions and each chunk into
batches of `batch_size` (the last batch of a chunk may be smaller). Chunk and batch
boundaries depend only on the question order and these two settings, so a resumed run
feeds the model exactly the same batches as a clean run. Sampled runs seed every batch
from (seed, batch start), so they also reproduce after a resume on the same device type.

For each chunk: generate, grade, cache, write shards/answers_<start>.parquet and
shards/layers_<start>.parquet atomically, then record the chunk (with its row counts) in
progress.json. On resume every recorded shard is checked against its row counts. If a
shard is missing or wrong, for example because Drive synced progress.json but not the
shard, progress is cut back to the last good chunk and the rest is redone. A crash
between the shard write and the progress update leaves an unrecorded shard, which is
regenerated and overwritten, so it appears exactly once.

Each process that works on a run is recorded as a session (time, device, git state,
library versions), and the manifest lists all sessions.
"""

from __future__ import annotations

import hashlib
import json
import platform
import shutil
from datetime import datetime, timezone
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
from ddk.config import CACHE_SCHEMA_VERSION, RunConfig, save_config
from ddk.generate import generate_batch
from ddk.grading import GRADER_VERSION
from ddk.prompting import PROMPT_VERSION
from ddk.run import answer_row, git_state, library_versions, manifest, run_start

PROGRESS = "progress.json"


class ResumeMismatch(RuntimeError):
    pass


def lm_info(lm) -> dict:
    info = {k: getattr(lm, k) for k in ("name", "revision", "precision", "device", "dtype", "num_layers", "hub_generation_config")}
    info["quantization"] = getattr(lm, "quantization", None)
    return info


def device_type(lm) -> str:
    return str(getattr(lm, "device", None) or lm.model.device).split(":")[0]


def fingerprint(cfg: RunConfig, lm, lens, question_ids: list[str], do_cache: bool) -> str:
    """Everything that must match for a resume to continue an earlier run.

    output_dir is excluded so a run directory can move (for example another Drive mount
    path). The device type is included because fp16 and sampled outputs depend on it.
    """
    config = cfg.to_dict()
    config.pop("output_dir")
    payload = {
        "config": config,
        "model_revision": lm.revision,
        "precision": lm.precision,
        "device_type": device_type(lm),
        "prompt_version": PROMPT_VERSION,
        "grader_version": GRADER_VERSION,
        "cache_schema_version": CACHE_SCHEMA_VERSION,
        "lens": None if not do_cache else {"name": lens.name, "meta": _lens_identity(lens)},
        "question_ids": hashlib.sha256("\n".join(question_ids).encode()).hexdigest(),
    }
    # Added only when set, so fp16 runs made before quantized modes existed still resume
    if getattr(lm, "quantization", None) is not None:
        payload["quantization"] = lm.quantization
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


def _lens_identity(lens) -> dict | None:
    meta = getattr(lens, "meta", None)
    if not meta:
        return None
    return {k: meta.get(k) for k in ("model_name", "model_revision", "translators_sha256")}


def accelerator_name(device: str) -> str | None:
    """The GPU model on CUDA (T4, L4, A100 give different fp16 and int8 numerics), else None."""
    if not str(device).startswith("cuda"):
        return None
    import torch

    return torch.cuda.get_device_name()


def session_record(lm) -> dict:
    device = str(lm.device) if hasattr(lm, "device") else str(lm.model.device)
    return {
        "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "device": device,
        "accelerator": accelerator_name(device),
        "platform": platform.platform(),
        "versions": library_versions(),
        **git_state(),
    }


def environment_key(session: dict) -> tuple:
    """What must be equal across sessions for a resumed run to equal a clean one."""
    v = session.get("versions", {})
    return (session.get("device"), session.get("accelerator"), session.get("git_commit"),
            v.get("torch"), v.get("transformers"), v.get("bitsandbytes"))


def batch_seed(seed: int, batch_start: int) -> int:
    return seed * 1_000_003 + batch_start


def _shard(out: Path, kind: str, start: int) -> Path:
    return out / "shards" / f"{kind}_{start:06d}.parquet"


def _parquet_rows(path: Path) -> int | None:
    if not path.exists():
        return None
    try:
        import pyarrow.parquet as pq

        return pq.ParquetFile(path).metadata.num_rows
    except Exception:  # unreadable or truncated file
        return None


def _validate_chunks(prog: dict, out: Path, do_cache: bool, log) -> None:
    """Cut progress back to the last chunk whose shards exist with the recorded row counts."""
    good = []
    for c in prog["chunks"]:
        ok = _parquet_rows(_shard(out, "answers", c["start"])) == c["answer_rows"]
        if do_cache:
            ok = ok and _parquet_rows(_shard(out, "layers", c["start"])) == c["layer_rows"]
        if not ok:
            log(f"shard for chunk at {c['start']} is missing or incomplete, redoing from there")
            break
        good.append(c)
    if len(good) != len(prog["chunks"]):
        prog["chunks"] = good
        prog["done"] = good[-1]["start"] + good[-1]["n"] if good else 0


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
    if not records:
        raise ValueError("no records to run")
    if do_cache and lens is None:
        raise ValueError("do_cache=True needs a lens (LogitLens or a tuned lens)")
    ids = [r["question_id"] for r in records]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate question IDs in records")

    out = Path(cfg.output_dir) / cfg.run_id
    (out / "shards").mkdir(parents=True, exist_ok=True)
    fp = fingerprint(cfg, lm, lens, ids, do_cache)
    info = lm_info(lm)
    session = session_record(lm)

    prog_path = out / PROGRESS
    if prog_path.exists():
        prog = json.loads(prog_path.read_text())
        if prog["fingerprint"] != fp:
            raise ResumeMismatch(f"{out} holds a different run (config, model, device, lens, code version or questions changed)")
        if prog.get("finalized"):
            missing = [n for n in ("answers.parquet", "manifest.json") + (("token_layers.parquet",) if do_cache else ()) if not (out / n).exists()]
            if not missing:
                _cleanup(out)
                log(f"{out} already complete")
                return prog.get("check", {})
            log(f"{out} was finalized but {missing} are missing, rebuilding from shards")
            prog["finalized"] = False
        _validate_chunks(prog, out, do_cache, log)
        log(f"resuming {cfg.run_id}: {prog['done']}/{len(ids)} questions done")
    else:
        prog = {"fingerprint": fp, "start": run_start(), "done": 0, "chunks": [], "sessions": []}
        save_config(cfg, out / "run_config.yaml")
    if prog["sessions"] and environment_key(session) != environment_key(prog["sessions"][0]):
        log(f"warning: resuming in a different environment than the run started in "
            f"({environment_key(prog['sessions'][0])} then {environment_key(session)}). "
            f"The manifest will record mixed_environment: true")
    prog["sessions"].append(session)
    sid = len(prog["sessions"]) - 1
    _atomic_text(json.dumps(prog, indent=2) + "\n", prog_path)

    for start in range(prog["done"], len(ids), cfg.checkpoint_every):
        chunk = records[start : start + cfg.checkpoint_every]
        answers, layers, stats = _chunk(cfg, lm, lens, chunk, start, generate_fn, do_cache, info)
        got = answers.drop_duplicates("question_id")["question_id"].tolist()
        if got != [r["question_id"] for r in chunk]:
            raise RuntimeError(f"chunk at {start} produced questions out of order")
        entry = {"start": start, "n": len(chunk), "answer_rows": len(answers), "session": sid}
        if stats is not None:
            check = alignment_check(stats, answers, lens.name, getattr(lm, "precision", "fp16"))
            if not check["passed"]:
                raise AlignmentError(f"chunk at {start} out of alignment bounds: {check}")
            _atomic_parquet(layers, _shard(out, "layers", start))
            entry.update(layer_rows=len(layers), stats=stats)
        _atomic_parquet(answers, _shard(out, "answers", start))
        prog["chunks"].append(entry)
        prog["done"] = start + len(chunk)
        _atomic_text(json.dumps(prog, indent=2) + "\n", prog_path)
        log(f"checkpoint {prog['done']}/{len(ids)}")

    return _finalize(cfg, lm, lens, ids, prog, out, do_cache, info, log)


def _finalize(cfg, lm, lens, ids, prog, out, do_cache, info, log) -> dict:
    starts = [c["start"] for c in prog["chunks"]]
    answers = pd.concat([pd.read_parquet(_shard(out, "answers", s)) for s in starts], ignore_index=True)
    if answers.duplicated(["question_id", "sample_idx"]).any():
        raise RuntimeError("duplicate (question_id, sample_idx) rows after joining shards")
    if answers.drop_duplicates("question_id")["question_id"].tolist() != ids:
        raise RuntimeError("joined shards do not match the question list")
    per_q = answers.groupby("question_id", sort=False).size()
    if not (per_q == cfg.decoding.num_samples).all():
        raise RuntimeError(f"expected {cfg.decoding.num_samples} samples per question")

    man = manifest(cfg, info, cfg.batch_size, len(ids), prog["start"])
    check = {}
    if do_cache:
        layers = pd.concat([pd.read_parquet(_shard(out, "layers", s)) for s in starts], ignore_index=True)
        expected = int((answers.answer_token_end - answers.answer_token_start).sum()) * lm.num_layers
        if len(layers) != expected:
            raise RuntimeError(f"token_layers has {len(layers)} rows, expected {expected} from the answer spans")
        keys = set(map(tuple, layers[["question_id", "sample_idx"]].drop_duplicates().to_numpy().tolist()))
        if not keys <= set(map(tuple, answers[["question_id", "sample_idx"]].to_numpy().tolist())):
            raise RuntimeError("token_layers has rows for answers that do not exist")
        check = alignment_check(merge_stats([c["stats"] for c in prog["chunks"]]), answers, lens.name, getattr(lm, "precision", "fp16"))
        _atomic_parquet(layers, out / "token_layers.parquet")
        _atomic_text(json.dumps(check, indent=2) + "\n", out / "alignment_check.json")
        man.update(cache_manifest_fields(lm, lens, len(layers)))
    _atomic_parquet(answers, out / "answers.parquet")

    sessions = prog["sessions"]
    man["checkpoints"] = len(starts)
    man["sessions"] = sessions
    man["mixed_environment"] = len({environment_key(s) for s in sessions}) > 1
    _atomic_text(json.dumps(man, indent=2) + "\n", out / "manifest.json")

    prog.update(finalized=True, check=check)
    _atomic_text(json.dumps(prog, indent=2) + "\n", out / PROGRESS)
    _cleanup(out)
    acc = answers["correct_strict"].mean()
    log(f"done: {len(answers)} rows, strict acc {acc:.3f}, {len(starts)} checkpoints, {len(sessions)} session(s)")
    return check


def _cleanup(out: Path) -> None:
    """Remove shards and leftover temp files once a run is final."""
    shutil.rmtree(out / "shards", ignore_errors=True)
    for tmp in out.glob("*.tmp"):
        tmp.unlink(missing_ok=True)
