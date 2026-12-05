"""Cache alignment tests on tiny local models (no downloads)."""

import pytest
import torch

from ddk.cache import (
    AnswerSpan,
    answer_span,
    answer_token_span,
    cache_answer,
    capture,
    first_content_token,
    model_output_check,
    token_char_offsets,
)
from ddk.config import DecodingConfig
from ddk.generate import generate_batch
from ddk.lens import LogitLens, decoder_layers

QS = ["What is the capital of France?", "Who?", "Name the longest river in the world."]


class WordTok:
    """Decodes ids to fixed word pieces, like a real tokenizer's ' The' and ' Beatles' tokens."""

    pieces = ["\n", " The", " Beatles", ".", ' "', "Paris", '"', " the"]

    def decode(self, ids, skip_special_tokens=True):
        return "".join(self.pieces[i] for i in ids)


# --- offsets and spans -----------------------------------------------------------

def test_offsets_cover_decoded_text_with_multibyte_chars(tiny_lm):
    tok = tiny_lm.tokenizer
    text = " Œdipus 東京 🦁."
    ids = tok(text, add_special_tokens=False).input_ids
    assert len(ids) > len(text)  # byte-level: multibyte chars span several tokens
    offs = token_char_offsets(tok, ids)
    assert offs[0][0] == 0 and offs[-1][1] == len(tok.decode(ids))
    assert all(a <= b for a, b in offs) and all(offs[k][1] == offs[k + 1][0] for k in range(len(offs) - 1))


@pytest.mark.parametrize(
    "span, expected",
    [((1, 6), (0, 2)), ((0, 13), (0, 3)), ((5, 13), (1, 3)), ((12, 13), (2, 3)), ((3, 3), (0, 0)), ((20, 25), (0, 0))],
)
def test_answer_token_span(span, expected):
    # " The", " Beatles", "." -- a token is in the span if it overlaps the answer chars at all,
    # so an answer starting after the leading space still includes the " The" token.
    offsets = [(0, 4), (4, 12), (12, 13)]
    assert answer_token_span(offsets, *span) == expected


def test_first_content_token_skips_article_and_punctuation():
    tok = WordTok()
    ids = [0, 1, 2, 3]  # "\n The Beatles."
    assert first_content_token(tok, ids, (1, 4)) == 2
    assert first_content_token(tok, [4, 5, 6], (0, 3)) == 1  # ' "Paris"'
    assert first_content_token(tok, [1, 7, 3], (0, 3)) is None


def test_answer_span_from_row():
    tok = WordTok()
    row = {"gen_token_ids": [0, 1, 2, 3], "token_logprobs": [-9.0, -1.0, -3.0, -9.0],
           "answer_char_start": 1, "answer_char_end": 13}  # "The Beatles" inside "\n The Beatles."
    sp = answer_span(tok, row)
    assert (sp.answer_token_start, sp.answer_token_end, sp.first_content_token_idx) == (1, 3, 2)
    assert sp.mean_answer_logprob == pytest.approx(-2.0)
    assert sp.trace_status == "ok"


def test_empty_answer_has_no_trace():
    row = {"gen_token_ids": [], "token_logprobs": [], "answer_char_start": 0, "answer_char_end": 0}
    sp = answer_span(WordTok(), row)
    assert sp.trace_status == "empty_answer" and sp.mean_answer_logprob is None
    assert cache_answer(None, None, row, sp) == []


# --- activations and per-layer rows -------------------------------------------------

def _rows(lm, max_new_tokens=5):
    outs = generate_batch(lm, QS, DecodingConfig(max_new_tokens=max_new_tokens))
    rows = []
    for q, (s,) in zip(QS, outs):
        raw = s["raw_output"]
        rows.append({"run_id": "r", "question_id": q, "sample_idx": 0, **s,
                     "answer_char_start": 0, "answer_char_end": len(raw)})
    return rows


def _full_span(lm, row):
    n = len(row["gen_token_ids"])
    return AnswerSpan(0, n, 0, None, "ok")


def test_hooks_satisfy_residual_identity(tiny_lm):
    """resid[l] == resid[l-1] + attn[l] + mlp[l]: each view is hooked at the right place."""
    ids = tiny_lm.tokenizer("hello world", return_tensors="pt").input_ids
    acts = capture(tiny_lm.model, ids, list(range(ids.shape[1])))
    for l in range(1, len(acts["resid"])):
        recon = acts["resid"][l - 1] + acts["attn"][l] + acts["mlp"][l]
        assert torch.allclose(recon, acts["resid"][l], atol=1e-5)


def test_hooks_are_removed(tiny_lm):
    ids = tiny_lm.tokenizer("hi", return_tensors="pt").input_ids
    capture(tiny_lm.model, ids, [0])
    layer = decoder_layers(tiny_lm.model)[0]
    assert not layer._forward_hooks and not layer.self_attn._forward_hooks and not layer.mlp._forward_hooks


def test_last_layer_lens_reproduces_model_output(tiny_lm):
    lens = LogitLens(tiny_lm.model)
    for row in _rows(tiny_lm):
        chk = model_output_check(tiny_lm, lens, row, _full_span(tiny_lm, row))
        assert chk["max_abs_logit_diff"] < 1e-4
        assert chk["model_top"] == chk["lens_top"] == chk["gen_tokens"]


def test_cache_rows_align_with_generation(tiny_lm):
    """Last-layer p_gen_token must equal exp(token_logprob) from generation. An off-by-one breaks this."""
    lens = LogitLens(tiny_lm.model)
    L = tiny_lm.model.config.num_hidden_layers
    for row in _rows(tiny_lm):
        span = _full_span(tiny_lm, row)
        rows = cache_answer(tiny_lm, lens, row, span)
        n = len(row["gen_token_ids"])
        assert len(rows) == n * L
        assert sorted({r["layer"] for r in rows}) == list(range(1, L + 1))
        last = sorted((r for r in rows if r["layer"] == L), key=lambda r: r["answer_token_index"])
        for j, r in enumerate(last):
            assert r["gen_token_id"] == row["gen_token_ids"][j]
            assert r["top_token_id"] == r["final_top_token_id"] == r["gen_token_id"]  # greedy
            assert r["p_gen_token"] == pytest.approx(torch.tensor(row["token_logprobs"][j]).exp().item(), abs=1e-4)
            assert r["p_final_token"] == pytest.approx(r["p_top"])
        for r in rows:
            assert 0 <= r["p_gen_token"] <= 1 and 0 <= r["p_top"] <= 1
            assert min(r["entropy_resid"], r["entropy_attn"], r["entropy_mlp"]) >= -1e-5


def test_off_by_one_would_be_detected(tiny_lm):
    """Sanity check on the test above: reading position P + j instead of P + j - 1 gives other numbers."""
    row = _rows(tiny_lm, max_new_tokens=4)[0]
    P, gen = len(row["prompt_token_ids"]), row["gen_token_ids"]
    ids = torch.tensor([row["prompt_token_ids"] + gen])
    with torch.no_grad():
        logp = torch.log_softmax(tiny_lm.model(input_ids=ids).logits[0], -1)
    right = [float(logp[P + j - 1, t]) for j, t in enumerate(gen)]
    wrong = [float(logp[P + j, t]) for j, t in enumerate(gen[:-1])]
    assert right == pytest.approx(row["token_logprobs"], abs=1e-4)
    assert wrong != pytest.approx(row["token_logprobs"][:-1], abs=1e-4)
