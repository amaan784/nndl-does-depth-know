"""Real 8-bit and 4-bit Qwen on CUDA: loads, generates, caches within alignment bounds, passes the handoff check.

Run on Colab with: python -m pytest -q -m gpu tests/test_modes_gpu.py
"""

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _cuda():
    try:
        import torch

        return torch.cuda.is_available()
    except Exception:
        return False


@pytest.mark.gpu
@pytest.mark.skipif(not _cuda(), reason="needs CUDA")
@pytest.mark.parametrize("prec", ["int8", "int4"])
def test_quantized_pilot_slice(tmp_path, prec):
    import dataclasses

    import torch

    from ddk.config import load_config
    from ddk.data.triviaqa import load_records
    from ddk.handoff import check_run
    from ddk.lens import LogitLens
    from ddk.models import load_model
    from ddk.runner import run

    cfg = load_config(ROOT / "configs" / f"qwen_{prec}_pilot.yaml")
    cfg = dataclasses.replace(cfg, output_dir=str(tmp_path), run_id=f"{cfg.run_id}_first16")
    records = load_records("pilot", str(ROOT / "data" / "splits.csv"))[:16]
    lm = load_model(cfg.model, "cuda")
    assert lm.quantization["load_in_8bit" if prec == "int8" else "load_in_4bit"]
    head = lm.model.get_output_embeddings()
    assert type(head) is torch.nn.Linear and head.weight.dtype == torch.float16
    check = run(cfg, lm, records, lens=LogitLens(lm.model), log=print)
    assert check["passed"], check
    out = tmp_path / cfg.run_id
    man = json.loads((out / "manifest.json").read_text())
    assert man["precision"] == prec and man["quantization"] == lm.quantization and "bitsandbytes" in man["versions"]
    report = check_run(out, lm.tokenizer, splits_file=ROOT / "data" / "splits.csv", lm=lm, lens=LogitLens(lm.model), recompute=4)
    assert report["passed"], [c for c in report["checks"] if not c["passed"]]
