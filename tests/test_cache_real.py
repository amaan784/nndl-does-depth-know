"""Cache alignment on the real models (plan step 7). Slow: uses both cached models."""

import pytest
import torch

from ddk.config import DecodingConfig, ModelConfig

pytestmark = pytest.mark.slow

MODELS = {
    "qwen": ("Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"),
    "smollm2": ("HuggingFaceTB/SmolLM2-1.7B-Instruct", "31b70e2e869a7173562077fd711b654946d38674"),
}
QUESTIONS = [
    "Which band released the album Abbey Road?",
    "What was the name of the aeroplane in which Wiley Post became the first pilot to fly solo around the world?",
    "Who wrote the screenplay for the 1994 film Four Weddings and a Funeral?",
    "What is the capital of France?",
]
NEAR_TIE = 0.05  # fp16 batched vs single-pass log prob margin under which argmax may flip


@pytest.fixture(scope="module", params=list(MODELS), ids=list(MODELS))
def cached(request):
    from ddk.cache import answer_span
    from ddk.generate import generate_batch
    from ddk.grading import extract_span
    from ddk.lens import LogitLens
    from ddk.models import load_model

    name, rev = MODELS[request.param]
    lm = load_model(ModelConfig(name=name, revision=rev), "auto")
    rows = []
    for q, (s,) in zip(QUESTIONS, generate_batch(lm, QUESTIONS, DecodingConfig())):
        start, end = extract_span(s["raw_output"])
        row = {"run_id": "t", "question_id": q, **s, "answer_char_start": start, "answer_char_end": end}
        rows.append((row, answer_span(lm.tokenizer, row)))
    return lm, LogitLens(lm.model), rows


def test_residual_identity_on_real_model(cached):
    from ddk.cache import capture

    lm, _, rows = cached
    row, _ = rows[0]
    ids = torch.tensor([row["prompt_token_ids"] + row["gen_token_ids"]], device=lm.model.device)
    acts = capture(lm.model, ids, [ids.shape[1] - 1])
    for l in range(1, lm.num_layers):
        recon = (acts["resid"][l - 1].float() + acts["attn"][l].float() + acts["mlp"][l].float())
        scale = acts["resid"][l].float().abs().max()
        assert (recon - acts["resid"][l].float()).abs().max() <= 2e-2 * scale + 1e-2


def test_last_layer_matches_model_and_generation(cached):
    from ddk.cache import cache_answer

    lm, lens, rows = cached
    for row, span in rows:
        assert span.trace_status == "ok"
        res = cache_answer(lm, lens, row, span)
        assert res.max_abs_logit_diff < 0.1
        # Batched generation and a single forward pass may pick different tokens only at fp16 near-ties.
        assert max(res.top_minus_gen_logprob) < NEAR_TIE
        last = [r for r in res.rows if r["layer"] == lm.num_layers]
        for r in last:
            lp = row["token_logprobs"][r["answer_token_index"]]
            assert r["p_gen_token"] == pytest.approx(float(torch.tensor(lp).exp()), abs=0.02)


def test_first_content_token_skips_leading_article(cached):
    lm, _, rows = cached
    for row, span in rows:
        first_piece = lm.tokenizer.decode([row["gen_token_ids"][span.answer_token_start]])
        if first_piece.strip().lower() == "the":
            assert span.first_content_token_idx == span.answer_token_start + 1


@pytest.mark.parametrize("answer, first_char", [
    ("Annie Hall", "A"), ("Ankara", "A"), ("Thelma", "T"), ("Astrakhan", "A"), ("The Beatles", "B"),
    ('"The Who"', "W"), ("Ångström", "Å"), ("東京", "東"),
])
def test_first_content_token_on_real_tokenizer(cached, answer, first_char):
    from ddk.cache import answer_span

    lm, _, _ = cached
    tok = lm.tokenizer
    ids = tok(answer, add_special_tokens=False).input_ids
    row = {"gen_token_ids": ids, "token_logprobs": [-1.0] * len(ids), "answer_char_start": 0,
           "answer_char_end": len(tok.decode(ids))}
    span = answer_span(tok, row)
    assert (span.answer_token_start, span.answer_token_end) == (0, len(ids))
    from ddk.cache import token_char_offsets

    text = tok.decode(ids)
    offsets = token_char_offsets(tok, ids)
    a, b = offsets[span.first_content_token_idx]
    assert a <= text.index(first_char) < b, (answer, [tok.decode([i]) for i in ids], span.first_content_token_idx)
