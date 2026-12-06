"""Sampling, 8-bit and 4-bit modes: configs, quantization settings, provenance, validation."""

import types
from pathlib import Path

import pytest
import torch

from ddk.config import DataConfig, DecodingConfig, ModelConfig, RunConfig, load_config
from ddk.models import QUANT_SETTINGS, check_head_unquantized, quantization_config, quantization_settings

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("pilot", "fit", "val")


@pytest.mark.parametrize("split", SPLITS)
@pytest.mark.parametrize("mode", ["sample10", "int8", "int4"])
def test_mode_configs_differ_from_fp16_only_where_intended(mode, split):
    base = load_config(ROOT / "configs" / f"qwen_fp16_{split}.yaml")
    cfg = load_config(ROOT / "configs" / f"qwen_{mode}_{split}.yaml")
    assert cfg.run_id == f"qwen25-1.5b_{mode}_{split}" and cfg.data == base.data
    assert (cfg.model.name, cfg.model.revision) == (base.model.name, base.model.revision)
    assert (cfg.seed, cfg.batch_size, cfg.checkpoint_every) == (base.seed, base.batch_size, base.checkpoint_every)
    if mode == "sample10":
        assert cfg.model.precision == "fp16"
        assert cfg.decoding == DecodingConfig(max_new_tokens=32, do_sample=True, temperature=1.0, num_samples=10)
    else:
        assert cfg.model.precision == mode and cfg.decoding == base.decoding


def test_sampling_settings_are_pure_sampling():
    from ddk.generate import generation_settings

    s = generation_settings(DecodingConfig(do_sample=True, temperature=1.0, num_samples=10))
    assert s["top_k"] == 0 and s["top_p"] == 1.0 and s["repetition_penalty"] == 1.0
    assert s["temperature"] == 1.0 and s["num_return_sequences"] == 10


def test_quantization_settings_are_explicit():
    assert quantization_settings("fp16") is None and quantization_config("fp16") is None
    assert QUANT_SETTINGS["int4"]["bnb_4bit_quant_type"] == "nf4"
    c4, c8 = quantization_config("int4"), quantization_config("int8")
    assert c4.load_in_4bit and c4.bnb_4bit_quant_type == "nf4" and c4.bnb_4bit_compute_dtype == torch.float16
    assert not c4.bnb_4bit_use_double_quant
    assert c8.load_in_8bit and c8.llm_int8_threshold == 6.0
    # the returned settings are a copy, safe to record
    s = quantization_settings("int4")
    s["bnb_4bit_quant_type"] = "fp4"
    assert QUANT_SETTINGS["int4"]["bnb_4bit_quant_type"] == "nf4"


def test_head_guard(tiny_lm):
    check_head_unquantized(tiny_lm.model)

    class FakeQuantLinear(torch.nn.Module):
        weight = torch.zeros(2, 2, dtype=torch.int8)

    tiny_lm.model.set_output_embeddings(FakeQuantLinear())
    with pytest.raises(TypeError, match="unquantized"):
        check_head_unquantized(tiny_lm.model)


@pytest.mark.parametrize("decoding, msg", [
    (DecodingConfig(do_sample=True, temperature=0.0), "temperature"),
    (DecodingConfig(do_sample=True, temperature=-1.0), "temperature"),
    (DecodingConfig(num_samples=0), "positive"),
    (DecodingConfig(max_new_tokens=0), "positive"),
    (DecodingConfig(num_samples=10), "do_sample"),
])
def test_invalid_decoding_rejected(decoding, msg):
    with pytest.raises(ValueError, match=msg):
        RunConfig(run_id="x", model=ModelConfig(name="m"), data=DataConfig(), decoding=decoding)


def test_quantization_is_recorded_and_fingerprinted(tiny_lm):
    from ddk.lens import LogitLens
    from ddk.run import manifest, run_start
    from ddk.runner import fingerprint, lm_info

    cfg = RunConfig(run_id="x", model=ModelConfig(name="tiny"), data=DataConfig())
    q = types.SimpleNamespace(**{**vars(tiny_lm), "quantization": quantization_settings("int8")})
    lens = LogitLens(tiny_lm.model)
    assert fingerprint(cfg, tiny_lm, lens, ["a"], True) != fingerprint(cfg, q, lens, ["a"], True)
    man = manifest(cfg, lm_info(q), 8, 1, run_start())
    assert man["quantization"]["llm_int8_threshold"] == 6.0
    assert manifest(cfg, lm_info(tiny_lm), 8, 1, run_start())["quantization"] is None


def test_library_versions_include_bitsandbytes_when_installed(monkeypatch):
    import importlib.metadata as md

    from ddk.run import library_versions

    real = md.version
    monkeypatch.setattr(md, "version", lambda name: "0.99" if name == "bitsandbytes" else real(name))
    assert library_versions()["bitsandbytes"] == "0.99"

    def missing(name):
        raise md.PackageNotFoundError(name)

    monkeypatch.setattr(md, "version", missing)
    assert "bitsandbytes" not in library_versions()


@pytest.mark.parametrize("prec", ["int8", "int4"])
def test_quantized_loading_fails_early_off_cuda(prec):
    from ddk.device import check_precision

    for dev in ("cpu", "mps"):
        with pytest.raises(RuntimeError, match="CUDA"):
            check_precision(prec, dev)
