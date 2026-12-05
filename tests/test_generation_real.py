"""Real-model generation checks. Slow: downloads Qwen2.5-1.5B-Instruct (about 3 GB)."""

import pytest

from ddk.config import DecodingConfig, ModelConfig

pytestmark = pytest.mark.slow

QUESTIONS = [
    "What is the capital of France?",
    "Which Greek dramatist wrote Medea?",
    "The Limpopo River separates Zimbabwe and Botswana from what country?",
    "Who wrote the screenplay for the 1994 film Four Weddings and a Funeral?",
]


@pytest.fixture(scope="module")
def lm():
    from ddk.models import load_model

    return load_model(ModelConfig(name="Qwen/Qwen2.5-1.5B-Instruct"), "auto")


def test_revision_is_resolved_to_commit(lm):
    assert len(lm.revision) == 40
    assert lm.num_layers == 28


def test_greedy_outputs_are_well_formed(lm):
    from ddk.generate import generate_batch

    outs = generate_batch(lm, QUESTIONS, DecodingConfig())
    assert len(outs) == len(QUESTIONS) and all(len(o) == 1 for o in outs)
    for (s,) in outs:
        assert s["raw_output"].strip()
        assert len(s["token_logprobs"]) == len(s["gen_token_ids"]) > 0
        assert all(lp <= 1e-4 for lp in s["token_logprobs"])
        assert s["stopped_by"] in ("eos", "newline", "length")
        assert lm.tokenizer.decode(s["gen_token_ids"], skip_special_tokens=True) == s["raw_output"]
    assert "paris" in outs[0][0]["raw_output"].lower()


def test_greedy_is_deterministic_at_fixed_batch_size(lm):
    from ddk.generate import generate_batch

    a = generate_batch(lm, QUESTIONS, DecodingConfig())
    b = generate_batch(lm, QUESTIONS, DecodingConfig())
    assert [s[0]["gen_token_ids"] for s in a] == [s[0]["gen_token_ids"] for s in b]


def test_sampling_returns_ten_samples(lm):
    import torch

    from ddk.generate import generate_batch

    torch.manual_seed(0)
    outs = generate_batch(lm, QUESTIONS[:2], DecodingConfig(do_sample=True, temperature=1.0, num_samples=10))
    assert [len(o) for o in outs] == [10, 10]
    assert [s["sample_idx"] for s in outs[0]] == list(range(10))
