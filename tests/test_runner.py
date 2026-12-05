"""Checkpoint and resume tests for the runner on tiny local models (no downloads)."""

import json

import pandas as pd
import pytest

from ddk.config import DataConfig, DecodingConfig, ModelConfig, RunConfig
from ddk.generate import generate_batch
from ddk.lens import LogitLens
from ddk.runner import ResumeMismatch, batch_seed, run

N = 23  # three chunks of 8, 8 and 7, the last ending in a partial batch of 3
RECORDS = [{"question_id": f"q{i:02d}", "question": f"Question number {i}?", "aliases": ["Paris"]} for i in range(N)]


def _cfg(tmp_path, run_id="r", **kw):
    decoding = kw.pop("decoding", DecodingConfig(max_new_tokens=3))
    return RunConfig(run_id=run_id, model=ModelConfig(name="tiny"), data=DataConfig(split="pilot"),
                     decoding=decoding, output_dir=str(tmp_path), batch_size=4, checkpoint_every=8, **kw)


class Recorder:
    """generate_fn wrapper that records batches and can fail on a given call."""

    def __init__(self, fail_on_call=None):
        self.calls, self.batches, self.fail_on_call = 0, [], fail_on_call

    def __call__(self, lm, questions, decoding):
        self.calls += 1
        if self.calls == self.fail_on_call:
            raise KeyboardInterrupt("simulated interruption")
        self.batches.append(list(questions))
        return generate_batch(lm, questions, decoding)


def _outputs(tmp_path, run_id):
    d = tmp_path / run_id
    layers = d / "token_layers.parquet"
    return pd.read_parquet(d / "answers.parquet"), (pd.read_parquet(layers) if layers.exists() else None)


def _clean(tmp_path, lm, **kw):
    rec = Recorder()
    run(_cfg(tmp_path, "clean", **kw), lm, RECORDS, lens=LogitLens(lm.model), generate_fn=rec, log=lambda s: None)
    return rec, *_outputs(tmp_path, "clean")


def test_clean_run_outputs(tmp_path, tiny_lm):
    rec, answers, layers = _clean(tmp_path, tiny_lm)
    out = tmp_path / "clean"
    assert answers["question_id"].tolist() == [r["question_id"] for r in RECORDS]
    assert [len(b) for b in rec.batches] == [4, 4, 4, 4, 4, 3]  # chunks of 8, 8, 7, batches cut within each
    assert len(layers) == int((answers.answer_token_end - answers.answer_token_start).sum()) * tiny_lm.num_layers
    assert not (out / "shards").exists()
    prog = json.loads((out / "progress.json").read_text())
    assert prog["finalized"] and prog["done"] == N and prog["check"]["passed"]
    man = json.loads((out / "manifest.json").read_text())
    assert (man["checkpoints"], man["batch_size"], man["n_questions"]) == (3, 4, N)
    assert (out / "run_config.yaml").exists() and json.loads((out / "alignment_check.json").read_text())["passed"]


def test_interrupted_run_resumes_to_identical_output(tmp_path, tiny_lm):
    clean_rec, clean_answers, clean_layers = _clean(tmp_path, tiny_lm)
    cfg = _cfg(tmp_path, "resumed")
    with pytest.raises(KeyboardInterrupt):
        run(cfg, tiny_lm, RECORDS, lens=LogitLens(tiny_lm.model), generate_fn=Recorder(fail_on_call=4), log=lambda s: None)
    prog = json.loads((tmp_path / "resumed" / "progress.json").read_text())
    assert prog["done"] == 8 and not prog.get("finalized")

    rec = Recorder()
    run(cfg, tiny_lm, RECORDS, lens=LogitLens(tiny_lm.model), generate_fn=rec, log=lambda s: None)
    assert rec.batches == clean_rec.batches[2:]  # resumed at the chunk boundary with the same batches
    answers, layers = _outputs(tmp_path, "resumed")
    pd.testing.assert_frame_equal(answers.drop(columns="run_id"), clean_answers.drop(columns="run_id"))
    pd.testing.assert_frame_equal(layers.drop(columns="run_id"), clean_layers.drop(columns="run_id"))


def test_crash_after_shard_write_recovers_partial_chunk_once(tmp_path, tiny_lm, monkeypatch):
    """The final, partial chunk is written but the crash hits before progress.json records it."""
    import ddk.runner as runner

    _, clean_answers, clean_layers = _clean(tmp_path, tiny_lm)
    cfg = _cfg(tmp_path, "crash")
    real = runner._atomic_text
    state = {"progress_writes": 0}

    def flaky(text, path):
        if path.name == "progress.json":
            state["progress_writes"] += 1
            if state["progress_writes"] == 4:  # initial write, chunk 0, chunk 8, then chunk 16
                raise OSError("simulated crash")
        real(text, path)

    monkeypatch.setattr(runner, "_atomic_text", flaky)
    with pytest.raises(OSError):
        run(cfg, tiny_lm, RECORDS, lens=LogitLens(tiny_lm.model), log=lambda s: None)
    assert (tmp_path / "crash" / "shards" / "answers_000016.parquet").exists()  # orphan shard
    assert json.loads((tmp_path / "crash" / "progress.json").read_text())["done"] == 16

    monkeypatch.setattr(runner, "_atomic_text", real)
    rec = Recorder()
    run(cfg, tiny_lm, RECORDS, lens=LogitLens(tiny_lm.model), generate_fn=rec, log=lambda s: None)
    assert sum(len(b) for b in rec.batches) == 7  # only the unrecorded chunk is redone
    answers, layers = _outputs(tmp_path, "crash")
    assert not answers.duplicated(["question_id", "sample_idx"]).any()
    pd.testing.assert_frame_equal(answers.drop(columns="run_id"), clean_answers.drop(columns="run_id"))
    pd.testing.assert_frame_equal(layers.drop(columns="run_id"), clean_layers.drop(columns="run_id"))


def test_sampled_run_reproduces_after_resume(tmp_path, tiny_lm):
    dec = DecodingConfig(max_new_tokens=3, do_sample=True, num_samples=2)
    _, clean_answers, _ = _clean(tmp_path, tiny_lm, decoding=dec)
    cfg = _cfg(tmp_path, "sampled", decoding=dec)
    with pytest.raises(KeyboardInterrupt):
        run(cfg, tiny_lm, RECORDS, lens=LogitLens(tiny_lm.model), generate_fn=Recorder(fail_on_call=3), log=lambda s: None)
    run(cfg, tiny_lm, RECORDS, lens=LogitLens(tiny_lm.model), log=lambda s: None)
    answers, _ = _outputs(tmp_path, "sampled")
    assert len(answers) == 2 * N
    pd.testing.assert_frame_equal(answers.drop(columns="run_id"), clean_answers.drop(columns="run_id"))


@pytest.mark.parametrize("change", ["batch_size", "questions", "decoding"])
def test_resume_refuses_a_different_run(tmp_path, tiny_lm, change):
    cfg = _cfg(tmp_path, "x")
    with pytest.raises(KeyboardInterrupt):
        run(cfg, tiny_lm, RECORDS, lens=LogitLens(tiny_lm.model), generate_fn=Recorder(fail_on_call=4), log=lambda s: None)
    records = RECORDS
    if change == "batch_size":
        cfg = _cfg(tmp_path, "x")
        cfg.batch_size = 2
    elif change == "questions":
        records = RECORDS[:-1]
    else:
        cfg = _cfg(tmp_path, "x", decoding=DecodingConfig(max_new_tokens=5))
    with pytest.raises(ResumeMismatch):
        run(cfg, tiny_lm, records, lens=LogitLens(tiny_lm.model), log=lambda s: None)


def test_finished_run_is_not_redone(tmp_path, tiny_lm):
    _clean(tmp_path, tiny_lm)
    rec = Recorder()
    run(_cfg(tmp_path, "clean"), tiny_lm, RECORDS, lens=LogitLens(tiny_lm.model), generate_fn=rec, log=lambda s: None)
    assert rec.calls == 0


def test_generation_only_run(tmp_path, tiny_lm):
    run(_cfg(tmp_path, "gen"), tiny_lm, RECORDS, do_cache=False, log=lambda s: None)
    answers, layers = _outputs(tmp_path, "gen")
    assert layers is None and len(answers) == N and "trace_status" not in answers


def test_duplicate_question_ids_rejected(tmp_path, tiny_lm):
    with pytest.raises(ValueError, match="duplicate"):
        run(_cfg(tmp_path), tiny_lm, RECORDS + RECORDS[:1], lens=LogitLens(tiny_lm.model), log=lambda s: None)


def test_batch_seed_differs_per_batch():
    assert batch_seed(0, 0) != batch_seed(0, 4) != batch_seed(1, 0)
