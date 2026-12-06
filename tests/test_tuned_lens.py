"""Tuned lens tests on tiny local models (no downloads)."""

import json

import pytest
import torch

from ddk.lens import LogitLens
from ddk.tuned_lens import (
    TrainConfig,
    TunedLens,
    _check_norm,
    _float_logits,
    _norm_eps,
    content_mask,
    load_lens,
    shared_prefix_len,
    per_layer_kl,
    save_lens,
    split_holdout,
    train_tuned_lens,
    training_texts,
)

TEXTS = [f"Question {i}: what is {i} plus {i * 3}? Answer {i * 4}" for i in range(80)]
CFG = TrainConfig(epochs=3, batch_size=8, positions_per_batch=128, lr=1e-2)


def _lens(lm):
    return TunedLens(lm.model, lm.num_layers, lm.model.config.hidden_size)


def test_identity_init_equals_logit_lens(tiny_lm):
    h = torch.randn(5, tiny_lm.model.config.hidden_size)
    tl, ll = _lens(tiny_lm), LogitLens(tiny_lm.model)
    for l in range(1, tiny_lm.num_layers + 1):
        assert torch.equal(tl.logits(h, l), ll.logits(h, l))


def test_last_layer_is_never_translated(tiny_lm):
    tl = _lens(tiny_lm)
    assert len(tl.translators) == tiny_lm.num_layers - 1
    h = torch.randn(2, tiny_lm.model.config.hidden_size)
    assert torch.equal(tl.translate(h, tiny_lm.num_layers), h)


@pytest.mark.parametrize("layer", [0, 4, -1])
def test_layer_out_of_range(tiny_lm, layer):
    with pytest.raises(ValueError):
        _lens(tiny_lm).translate(torch.zeros(1, tiny_lm.model.config.hidden_size), layer)


def _float_args(model):
    norm = model.model.norm
    return norm.weight.float(), model.get_output_embeddings().weight.float(), _norm_eps(norm)


@pytest.mark.parametrize("dtype, atol", [(torch.float32, 1e-5), (torch.float16, 2e-2)])
def test_float_training_path_matches_inference_path(tiny_lm, dtype, atol):
    tiny_lm.model.to(dtype)
    tl = _lens(tiny_lm)  # translators stay float32, as in training on an fp16 model
    with torch.no_grad():
        for t in tl.translators:
            t.weight.normal_(0, 0.1)
            t.bias.normal_(0, 0.1)
    h = torch.randn(4, tiny_lm.model.config.hidden_size).to(dtype)
    for l in range(1, tiny_lm.num_layers):
        ref = _float_logits(tl, h.float(), l, *_float_args(tiny_lm.model))
        assert torch.allclose(ref, tl.logits(h, l).float(), atol=atol)


def test_unsupported_norm_is_rejected(tiny_lm):
    tiny_lm.model.model.norm = torch.nn.LayerNorm(tiny_lm.model.config.hidden_size)
    with pytest.raises(TypeError, match="RMSNorm"):
        _check_norm(tiny_lm.model)


def test_shared_prefix_len_and_content_mask(tiny_lm):
    from ddk.prompting import render_prompt

    tok = tiny_lm.tokenizer
    texts = [render_prompt(tok, q) + "x" for q in ("Who?", "Pick one.")]
    k = shared_prefix_len(tok, texts)
    assert tok.decode(tok(texts[0], add_special_tokens=False).input_ids[:k]).endswith("Question: ")
    enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False)
    mask = content_mask(enc["attention_mask"], k)
    for row, m in zip(enc["input_ids"], mask):
        kept = tok.decode(row[m])
        assert not kept.startswith("<|im_start|>system") and "Question" not in kept
    assert mask.sum(1).tolist() == [len(tok(t, add_special_tokens=False).input_ids) - k for t in texts]


def test_empty_inputs_raise_clear_errors(tiny_lm):
    with pytest.raises(ValueError, match="no training texts"):
        train_tuned_lens(tiny_lm.model, tiny_lm.tokenizer, [], CFG, log=lambda s: None)
    with pytest.raises(ValueError, match="no texts"):
        per_layer_kl(tiny_lm.model, tiny_lm.tokenizer, _lens(tiny_lm), [], CFG)
    with pytest.raises(ValueError):
        shared_prefix_len(tiny_lm.tokenizer, [])


def test_training_restores_requires_grad(tiny_lm):
    before = [p.requires_grad for p in tiny_lm.model.parameters()]
    train_tuned_lens(tiny_lm.model, tiny_lm.tokenizer, TEXTS[:8], TrainConfig(batch_size=8), log=lambda s: None)
    assert [p.requires_grad for p in tiny_lm.model.parameters()] == before


def test_training_beats_logit_lens_on_held_out_text(tiny_lm):
    lens = train_tuned_lens(tiny_lm.model, tiny_lm.tokenizer, TEXTS[:64], CFG, log=lambda s: None)
    kl_logit = per_layer_kl(tiny_lm.model, tiny_lm.tokenizer, LogitLens(tiny_lm.model), TEXTS[64:], CFG)
    kl_tuned = per_layer_kl(tiny_lm.model, tiny_lm.tokenizer, lens, TEXTS[64:], CFG)
    assert all(b < a for a, b in zip(kl_logit[:-1], kl_tuned[:-1])), (kl_logit, kl_tuned)
    assert kl_tuned[-1] == pytest.approx(0.0, abs=1e-6)


def test_training_leaves_model_unchanged(tiny_lm):
    before = {k: v.clone() for k, v in tiny_lm.model.state_dict().items()}
    train_tuned_lens(tiny_lm.model, tiny_lm.tokenizer, TEXTS[:16], TrainConfig(batch_size=8), log=lambda s: None)
    after = tiny_lm.model.state_dict()
    assert all(torch.equal(before[k], after[k]) for k in before)


def test_training_is_deterministic(tiny_lm):
    cfg = TrainConfig(batch_size=8, positions_per_batch=32, lr=1e-2)
    a = train_tuned_lens(tiny_lm.model, tiny_lm.tokenizer, TEXTS[:32], cfg, log=lambda s: None)
    b = train_tuned_lens(tiny_lm.model, tiny_lm.tokenizer, TEXTS[:32], cfg, log=lambda s: None)
    for ta, tb in zip(a.translators, b.translators):
        assert torch.equal(ta.weight, tb.weight) and torch.equal(ta.bias, tb.bias)


def _meta(lm):
    return {"model_name": lm.name, "model_revision": lm.revision, "passed": True}


def test_save_load_roundtrip(tmp_path, tiny_lm):
    lens = train_tuned_lens(tiny_lm.model, tiny_lm.tokenizer, TEXTS[:16], TrainConfig(batch_size=8, lr=1e-2), log=lambda s: None)
    save_lens(lens, tmp_path / "lens", _meta(tiny_lm))
    re = load_lens(tmp_path / "lens", tiny_lm.model, tiny_lm.name, tiny_lm.revision)
    h = torch.randn(3, tiny_lm.model.config.hidden_size)
    for l in range(1, tiny_lm.num_layers + 1):
        assert torch.equal(re.logits(h, l), lens.logits(h, l))
    meta = json.loads((tmp_path / "lens" / "lens_meta.json").read_text())
    assert meta["num_layers"] == tiny_lm.num_layers and "layer_order" in meta
    assert len(re.meta["translators_sha256"]) == 64 and re.meta["path"] == str(tmp_path / "lens")


def test_reloaded_lens_returns_one_distribution_per_layer_and_position(tmp_path, tiny_lm):
    """Plan row 7: reload on a short batch, one prediction distribution per expected layer and position."""
    save_lens(_lens(tiny_lm), tmp_path / "lens", _meta(tiny_lm))
    re = load_lens(tmp_path / "lens", tiny_lm.model)
    ids = tiny_lm.tokenizer(["a short batch", "of text"], return_tensors="pt", padding=True).input_ids
    from ddk.cache import capture

    for row in ids:
        acts = capture(tiny_lm.model, row.unsqueeze(0), list(range(len(row))))
        assert len(acts["resid"]) == tiny_lm.num_layers
        for l, h in enumerate(acts["resid"], 1):
            p = torch.softmax(re.logits(h, l).float(), -1)
            assert p.shape == (len(row), len(tiny_lm.tokenizer))
            assert torch.allclose(p.sum(-1), torch.ones(len(row)), atol=1e-4)


def test_failed_lens_cannot_be_saved_or_loaded(tmp_path, tiny_lm):
    with pytest.raises(ValueError, match="did not pass"):
        save_lens(_lens(tiny_lm), tmp_path / "a", {**_meta(tiny_lm), "passed": False})
    save_lens(_lens(tiny_lm), tmp_path / "b", _meta(tiny_lm))
    p = tmp_path / "b" / "lens_meta.json"
    p.write_text(json.dumps({**json.loads(p.read_text()), "passed": False}))
    with pytest.raises(ValueError, match="did not pass"):
        load_lens(tmp_path / "b", tiny_lm.model)


@pytest.mark.parametrize(
    "kwargs, match",
    [({"expected_name": "other/model"}, "trained for"), ({"expected_revision": "f" * 40}, "revision")],
)
def test_load_rejects_wrong_model(tmp_path, tiny_lm, kwargs, match):
    save_lens(_lens(tiny_lm), tmp_path / "lens", _meta(tiny_lm))
    with pytest.raises(ValueError, match=match):
        load_lens(tmp_path / "lens", tiny_lm.model, **kwargs)


def test_load_rejects_layer_count_mismatch(tmp_path, tiny_lm):
    from conftest import make_lm

    save_lens(_lens(tiny_lm), tmp_path / "lens", _meta(tiny_lm))
    other = make_lm("llama", True)
    other.model.model.layers = other.model.model.layers[:2]
    with pytest.raises(ValueError, match="layers"):
        load_lens(tmp_path / "lens", other.model)


def test_load_rejects_unknown_format(tmp_path, tiny_lm):
    save_lens(_lens(tiny_lm), tmp_path / "lens", _meta(tiny_lm))
    p = tmp_path / "lens" / "lens_meta.json"
    p.write_text(json.dumps({**json.loads(p.read_text()), "format_version": 99}))
    with pytest.raises(ValueError, match="format"):
        load_lens(tmp_path / "lens", tiny_lm.model)


def test_split_holdout_deterministic_and_disjoint():
    recs = [{"question_id": f"t{i}"} for i in range(100)]
    tr, ho = split_holdout(recs, 0.1, seed=3)
    tr2, ho2 = split_holdout(list(reversed(recs)), 0.1, seed=3)
    assert len(ho) == 10 and len(tr) == 90
    assert {r["question_id"] for r in ho} == {r["question_id"] for r in ho2}
    assert not {r["question_id"] for r in tr} & {r["question_id"] for r in ho}


def test_training_texts_append_reference_answer(tiny_lm):
    texts = training_texts([{"question": "Capital of France?", "aliases": ["Paris", "Paname"]}], tiny_lm.tokenizer)
    assert texts[0].endswith("<|im_start|>assistant\nParis")


def test_cache_with_tuned_lens_passes_alignment(tmp_path, tiny_lm):
    """Last layer is untranslated, so a tuned-lens cache must still reproduce model logits."""
    from test_cache import _write_run

    from ddk.cache_run import cache_run

    lens = train_tuned_lens(tiny_lm.model, tiny_lm.tokenizer, TEXTS[:16], TrainConfig(batch_size=8, lr=1e-2), log=lambda s: None)
    run = _write_run(tmp_path, tiny_lm)
    check = cache_run(run, tiny_lm, lens)
    assert check["passed"] and check["lens"] == "tuned"
    assert check["lens_vs_model_max_abs_logit_diff"] < 1e-4


def test_tf32_only_on_cuda():
    import importlib.util

    spec = importlib.util.spec_from_file_location("train_lens", "scripts/train_lens.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    before = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        assert mod.enable_tf32("mps") is False and mod.enable_tf32("cpu") is False
        assert torch.backends.cuda.matmul.allow_tf32 is False
        assert mod.enable_tf32("cuda:0") is True and torch.backends.cuda.matmul.allow_tf32 is True
    finally:
        torch.backends.cuda.matmul.allow_tf32 = before
