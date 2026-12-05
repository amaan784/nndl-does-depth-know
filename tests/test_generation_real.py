"""Real-model generation checks. Slow: uses Qwen2.5-1.5B-Instruct and SmolLM2-1.7B-Instruct (about 3 GB each)."""

import pytest
import torch

from ddk.config import DecodingConfig, ModelConfig

pytestmark = pytest.mark.slow

MODELS = {
    "qwen": ("Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306", 28),
    "smollm2": ("HuggingFaceTB/SmolLM2-1.7B-Instruct", "31b70e2e869a7173562077fd711b654946d38674", 24),
}
QUESTIONS = [
    "What is the capital of France?",
    "Which Greek dramatist wrote Medea?",
    "The Limpopo River separates Zimbabwe and Botswana from what country?",
    "Who wrote the screenplay for the 1994 film Four Weddings and a Funeral?",
    "Red, Blue, Yellow: what kind of colours are these?",
]


@pytest.fixture(scope="module", params=list(MODELS), ids=list(MODELS))
def lm(request):
    from ddk.models import load_model

    name, rev, _ = MODELS[request.param]
    m = load_model(ModelConfig(name=name, revision=rev), "auto")
    m.key = request.param
    yield m
    del m


def test_revision_layers_and_clean_generation_config(lm):
    assert lm.revision == MODELS[lm.key][1]
    assert lm.num_layers == MODELS[lm.key][2]
    gc = lm.model.generation_config
    assert gc.repetition_penalty in (None, 1.0) and not gc.do_sample
    if lm.key == "qwen":  # the hub default that motivated replacing the config
        assert lm.hub_generation_config["repetition_penalty"] == 1.1


def test_greedy_outputs_are_well_formed(lm):
    from ddk.generate import generate_batch

    outs = generate_batch(lm, QUESTIONS, DecodingConfig())
    for (s,) in outs:
        assert s["raw_output"].strip()
        assert len(s["token_logprobs"]) == len(s["gen_token_ids"]) > 0
        assert all(lp <= 1e-4 for lp in s["token_logprobs"])
        assert lm.tokenizer.decode(s["gen_token_ids"], skip_special_tokens=True) == s["raw_output"]
        assert s["gen_token_ids"] == s["raw_top_token_ids"], "greedy must be argmax of raw logits"
    assert "paris" in outs[0][0]["raw_output"].lower()


def test_logprobs_match_separate_forward_pass(lm):
    from ddk.generate import generate_batch

    outs = generate_batch(lm, QUESTIONS, DecodingConfig())
    worst = 0.0
    for (s,) in outs:
        P, gen = len(s["prompt_token_ids"]), s["gen_token_ids"]
        ids = torch.tensor([s["prompt_token_ids"] + gen], device=lm.model.device)
        with torch.no_grad():
            logp = torch.log_softmax(lm.model(input_ids=ids).logits[0].float(), -1)
        ref = [float(logp[P + j - 1, t]) for j, t in enumerate(gen)]
        worst = max(worst, max(abs(a - b) for a, b in zip(ref, s["token_logprobs"])))
    assert worst < 0.1, f"fp16 batched vs single forward log prob gap {worst}"


def test_greedy_is_deterministic_at_fixed_batch_size(lm):
    from ddk.generate import generate_batch

    a = generate_batch(lm, QUESTIONS, DecodingConfig())
    b = generate_batch(lm, QUESTIONS, DecodingConfig())
    assert [s[0]["gen_token_ids"] for s in a] == [s[0]["gen_token_ids"] for s in b]


def test_sampling_returns_ten_samples(lm):
    from ddk.generate import generate_batch

    torch.manual_seed(0)
    outs = generate_batch(lm, QUESTIONS[:2], DecodingConfig(do_sample=True, temperature=1.0, num_samples=10))
    assert [len(o) for o in outs] == [10, 10]
    assert [s["sample_idx"] for s in outs[0]] == list(range(10))
