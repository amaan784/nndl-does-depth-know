"""Modes on a real CUDA GPU: int8 and int4 Qwen, and 10-sample Qwen.

Run on Colab with: DDK_LENS_DIR=<lens dir> python -m pytest -q -s -m gpu tests/test_modes_gpu.py
-s prints the alignment statistics, the baseline for the int8 and int4 bounds.
With DDK_LENS_DIR (holding qwen25-1.5b), the tuned lens is also tested.
"""

import dataclasses
import json
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT / "data" / "splits.csv"
LENS = Path(os.environ.get("DDK_LENS_DIR", "/nonexistent")) / "qwen25-1.5b"


def _cuda():
    try:
        import torch

        return torch.cuda.is_available()
    except Exception:
        return False


pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not _cuda(), reason="needs CUDA")]


def _setup(config, tmp_path, n, suffix=""):
    from ddk.config import load_config
    from ddk.data.triviaqa import load_records

    cfg = load_config(ROOT / "configs" / config)
    cfg = dataclasses.replace(cfg, output_dir=str(tmp_path), run_id=f"{cfg.run_id}_first{n}{suffix}")
    return cfg, load_records("pilot", str(SPLITS))[:n]


def _report(check, label):
    print(f"\n{label}: {check['answer_tokens']} tokens, max gen log-prob diff {check['max_gen_logprob_diff']:.4f}, "
          f"{check['gen_diff_over_soft']} over 0.1, lens vs model {check['lens_vs_model_max_abs_logit_diff']:.4f}, "
          f"top token = generated {check['model_top_equals_generated']}/{check['answer_tokens']}, profile {check.get('profile')}")


@pytest.mark.parametrize("prec", ["int8", "int4"])
def test_quantized_greedy(tmp_path, prec):
    import torch

    from ddk.handoff import check_run
    from ddk.lens import LogitLens
    from ddk.models import load_model
    from ddk.runner import run

    cfg, records = _setup(f"qwen_{prec}_pilot.yaml", tmp_path, 64)  # 8 batches
    lm = load_model(cfg.model, "cuda")
    head = lm.model.get_output_embeddings()
    assert type(head) is torch.nn.Linear and head.weight.dtype == torch.float16
    check = run(cfg, lm, records, lens=LogitLens(lm.model), log=print)
    _report(check, prec)
    assert check["passed"], check
    out = tmp_path / cfg.run_id
    man = json.loads((out / "manifest.json").read_text())
    assert man["precision"] == prec and man["quantization"] == lm.quantization
    assert "bitsandbytes" in man["versions"] and man["sessions"][0]["accelerator"]
    report = check_run(out, lm.tokenizer, splits_file=SPLITS, lm=lm, lens=LogitLens(lm.model), recompute=4)
    assert report["passed"], [c for c in report["checks"] if not c["passed"]]

    if prec == "int4" and (LENS / "lens_meta.json").exists():
        from ddk.tuned_lens import load_lens

        lens = load_lens(LENS, lm.model, lm.name, lm.revision)
        cfg_t, recs = _setup(f"qwen_{prec}_pilot.yaml", tmp_path, 16, "_tuned")
        check = run(cfg_t, lm, recs, lens=lens, log=print)
        _report(check, "int4 tuned lens")
        man = json.loads((tmp_path / cfg_t.run_id / "manifest.json").read_text())
        assert man["lens_precision"] == "fp16" and man["lens_precision_matches_run"] is False


def test_sampling_reproduces_on_cuda(tmp_path):
    from ddk.handoff import check_pair, check_run
    from ddk.lens import LogitLens
    from ddk.models import load_model
    from ddk.runner import run

    cfg, records = _setup("qwen_sample10_pilot.yaml", tmp_path, 16)  # 2 batches of 80 sequences
    import torch

    lm = load_model(cfg.model, "cuda")
    torch.cuda.reset_peak_memory_stats()
    check = run(cfg, lm, records, lens=LogitLens(lm.model), log=print)
    _report(check, "sample10")
    print(f"peak CUDA memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
    assert check["passed"], check
    first = tmp_path / cfg.run_id

    again = dataclasses.replace(cfg, run_id=cfg.run_id + "_again")
    run(again, lm, records, lens=LogitLens(lm.model), log=print)
    import pandas as pd

    a = pd.read_parquet(first / "answers.parquet").drop(columns="run_id")
    b = pd.read_parquet(tmp_path / again.run_id / "answers.parquet").drop(columns="run_id")
    pd.testing.assert_frame_equal(a, b)  # seeded sampling reproduces on CUDA
    assert a.groupby("question_id").sample_idx.nunique().eq(10).all()

    report = check_run(first, lm.tokenizer, splits_file=SPLITS, lm=lm, lens=LogitLens(lm.model), recompute=4)
    assert report["passed"], [c for c in report["checks"] if not c["passed"]]
    if (LENS / "lens_meta.json").exists():
        from ddk.tuned_lens import load_lens

        tuned = dataclasses.replace(cfg, run_id=cfg.run_id + "_tuned")
        run(tuned, lm, records, lens=load_lens(LENS, lm.model, lm.name, lm.revision), log=print)
        assert check_pair(first, tmp_path / tuned.run_id)["passed"]
