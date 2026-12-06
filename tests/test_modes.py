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


# --- review fixes ---------------------------------------------------------------------

def test_fp16_fingerprint_unchanged_by_quantized_modes():
    """Pinned to the value main produced before this PR. Runs on Drive resume only if it holds.
    A legitimate change (prompt, grader or cache schema version, config fields) changes it and
    is meant to stop resumes, so update this value only together with such a change."""
    from ddk.runner import fingerprint

    cfg = RunConfig(run_id="golden", model=ModelConfig(name="Qwen/Qwen2.5-1.5B-Instruct", revision="abc"),
                    data=DataConfig(split="pilot"))
    lm = types.SimpleNamespace(revision="abc", precision="fp16", device="cuda")
    lens = types.SimpleNamespace(name="logit", meta=None)
    assert fingerprint(cfg, lm, lens, ["q1", "q2"], True) == "4ad2f5d1e4d99f8bf9afef5387886c01087cf1dd7624405c224b328aff5f6d92"
    lm.quantization = None
    assert fingerprint(cfg, lm, lens, ["q1", "q2"], True) == "4ad2f5d1e4d99f8bf9afef5387886c01087cf1dd7624405c224b328aff5f6d92"


def test_environment_key_covers_gpu_and_libraries():
    from ddk.runner import environment_key

    s = {"device": "cuda", "accelerator": "Tesla T4", "git_commit": "a",
         "versions": {"torch": "2", "transformers": "5", "bitsandbytes": "0.45"}}
    assert environment_key(s) == environment_key(dict(s))
    for change in ({"accelerator": "NVIDIA L4"}, {"versions": {**s["versions"], "bitsandbytes": "0.46"}},
                   {"versions": {**s["versions"], "transformers": "6"}}):
        assert environment_key({**s, **change}) != environment_key(s)


def test_accelerator_is_none_off_cuda():
    from ddk.runner import accelerator_name

    assert accelerator_name("cpu") is None and accelerator_name("mps") is None


def test_resume_in_another_environment_warns_and_is_flagged(tmp_path, tiny_lm, monkeypatch):
    import json

    import ddk.runner as runner
    from ddk.lens import LogitLens

    recs = [{"question_id": f"q{i}", "question": f"Q{i}?", "aliases": ["a"]} for i in range(6)]
    cfg = RunConfig(run_id="env", model=ModelConfig(name="tiny"), data=DataConfig(split="pilot"),
                    decoding=DecodingConfig(max_new_tokens=3), output_dir=str(tmp_path), batch_size=3, checkpoint_every=3)
    calls = [0]
    real = runner.generate_batch

    def stop_second(lm, qs, dec):
        calls[0] += 1
        if calls[0] == 2:
            raise KeyboardInterrupt
        return real(lm, qs, dec)

    with pytest.raises(KeyboardInterrupt):
        runner.run(cfg, tiny_lm, recs, lens=LogitLens(tiny_lm.model), generate_fn=stop_second, log=lambda s: None)
    monkeypatch.setattr(runner, "accelerator_name", lambda d: "NVIDIA A100")
    logs = []
    runner.run(cfg, tiny_lm, recs, lens=LogitLens(tiny_lm.model), log=logs.append)
    assert any("different environment" in l for l in logs)
    man = json.loads((tmp_path / "env" / "manifest.json").read_text())
    assert man["mixed_environment"] is True and [s["accelerator"] for s in man["sessions"]] == [None, "NVIDIA A100"]


@pytest.mark.parametrize("total, over, passed", [(60, 1, True), (60, 2, True), (60, 3, False),
                                                 (1000, 10, True), (1000, 11, False)])
def test_alignment_allows_max_of_fraction_and_floor(total, over, passed):
    import pandas as pd

    from ddk.cache_run import alignment_check

    stats = {"max_abs_logit_diff": 0.01, "max_gen_logprob_diff": 0.3, "max_top_minus_gen_logprob": 0.0,
             "gen_diff_over_soft": over, "agree": total, "total": total}
    assert alignment_check(stats, pd.DataFrame({"trace_status": ["ok"]}), "logit")["passed"] is passed


def test_lens_precision_fields(tiny_lm):
    from ddk.cache_run import lens_precision_fields
    from ddk.lens import LogitLens

    assert lens_precision_fields(tiny_lm, LogitLens(tiny_lm.model)) == {"lens_precision": None, "lens_precision_matches_run": True}
    lens = types.SimpleNamespace(name="tuned", meta={"model_precision": "fp16"})
    q = types.SimpleNamespace(precision="int4")
    assert lens_precision_fields(q, lens) == {"lens_precision": "fp16", "lens_precision_matches_run": False}
    assert lens_precision_fields(types.SimpleNamespace(precision="fp16"), lens)["lens_precision_matches_run"]


@pytest.mark.parametrize("head", ["subclass", "int8_weight"])
def test_head_guard_rejects_linear_lookalikes(tiny_lm, head):
    d = tiny_lm.model.config.hidden_size
    v = tiny_lm.model.get_output_embeddings().weight.shape[0]
    if head == "subclass":
        class Linear8bitLt(torch.nn.Linear):  # bitsandbytes layers subclass nn.Linear
            pass

        new = Linear8bitLt(d, v, bias=False)
    else:
        new = torch.nn.Linear(d, v, bias=False)
        new.weight = torch.nn.Parameter(torch.zeros(v, d, dtype=torch.int8), requires_grad=False)
    tiny_lm.model.set_output_embeddings(new)
    with pytest.raises(TypeError, match="unquantized"):
        check_head_unquantized(tiny_lm.model)


def test_handoff_flags_quantization_that_does_not_match_precision():
    import pandas as pd

    from ddk.handoff import MANIFEST_FIELDS, check_manifest
    from ddk.config import CACHE_SCHEMA_VERSION
    from ddk.grading import GRADER_VERSION
    from ddk.prompting import PROMPT_VERSION

    base = {k: "x" for k in MANIFEST_FIELDS}
    base.update(run_id="r", model_revision="x", model_name="m", split="pilot", lens="logit",
                grader_version=GRADER_VERSION, prompt_version=PROMPT_VERSION, cache_schema_version=CACHE_SCHEMA_VERSION)
    answers = pd.DataFrame({"run_id": ["r"], "model_revision": ["x"], "model_name": ["m"], "precision": ["int8"], "split": ["pilot"]})
    layers = pd.DataFrame({"lens": ["logit"]})
    bad = check_manifest({**base, "precision": "int8", "quantization": None}, answers, layers)
    assert any("does not match precision" in e for e in bad["examples"])
    good = check_manifest({**base, "precision": "int8", "quantization": quantization_settings("int8")}, answers, layers)
    assert good["passed"], good["examples"]
    lying = check_manifest({**base, "precision": "int8", "quantization": quantization_settings("int8"),
                            "lens_meta": {"model_precision": "fp16"}, "lens_precision_matches_run": True}, answers, layers)
    assert any("lens_precision_matches_run" in e for e in lying["examples"])


# --- int8 alignment profile ------------------------------------------------------------------

T4_INT8 = {"max_abs_logit_diff": 0.015625, "max_gen_logprob_diff": 1.0135, "max_top_minus_gen_logprob": 1.43,
           "gen_diff_over_soft": 59, "agree": 173, "total": 191}  # measured on Colab, 64 pilot questions


def _check(stats, precision):
    import pandas as pd

    from ddk.cache_run import alignment_check

    return alignment_check(stats, pd.DataFrame({"trace_status": ["ok"]}), "logit", precision)


def test_measured_int8_stats_pass_the_int8_profile_only():
    assert not _check(T4_INT8, "fp16")["passed"]  # what failed on Colab
    c = _check(T4_INT8, "int8")
    assert c["passed"] and c["profile"] == "int8_approximate" and c["top_agreement"] == round(173 / 191, 4)
    assert _check({**T4_INT8, "max_gen_logprob_diff": 0.02, "gen_diff_over_soft": 0, "agree": 191}, "int4")["profile"] == "exact"


@pytest.mark.parametrize("damage", [
    {"agree": 20},                          # a shift: top token rarely matches
    {"gen_diff_over_soft": 180},            # a shift: nearly every token moves
    {"max_abs_logit_diff": 0.5},            # lens does not reproduce the model
    {"max_gen_logprob_diff": float("nan")},
    {"total": 0, "agree": 0, "gen_diff_over_soft": 0},
])
def test_int8_profile_fails_on_shifts_and_bad_values(damage):
    assert not _check({**T4_INT8, **damage}, "int8")["passed"]
