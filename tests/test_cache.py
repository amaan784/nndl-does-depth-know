"""Cache alignment tests on tiny local models (no downloads)."""

import json
import math

import pandas as pd
import pytest
import torch

from ddk.cache import (
    AnswerSpan,
    answer_span,
    answer_token_span,
    cache_answer,
    capture,
    first_content_char,
    token_char_offsets,
)
from ddk.config import DataConfig, DecodingConfig, ModelConfig, RunConfig
from ddk.generate import generate_batch
from ddk.lens import LogitLens, decoder_layers

QS = ["What is the capital of France?", "Who?", "Name the longest river in the world."]


class PieceTok:
    """Decodes ids to fixed word pieces, the way real tokenizers split words."""

    def __init__(self, pieces):
        self.pieces = pieces

    def decode(self, ids, skip_special_tokens=True):
        return "".join(self.pieces[i] for i in ids)


def _span_for(pieces, answer):
    tok = PieceTok(pieces)
    text = "".join(pieces)
    cs = text.index(answer)
    row = {"gen_token_ids": list(range(len(pieces))), "token_logprobs": [-1.0] * len(pieces),
           "answer_char_start": cs, "answer_char_end": cs + len(answer)}
    sp = answer_span(tok, row)
    return sp, pieces[sp.first_content_token_idx] if sp.first_content_token_idx is not None else None


# --- offsets and spans -----------------------------------------------------------

@pytest.mark.parametrize(
    "pieces, answer, first",
    [
        (["The", " Beatles"], "The Beatles", " Beatles"),
        (['"The', " Who", '"'], '"The Who"', " Who"),  # Qwen keeps the quote and article together
        (['"', "The", " Who", '"'], '"The Who"', " Who"),  # SmolLM2 splits them
        (["A", " Tale", " of"], "A Tale of", " Tale"),
        # Subword pieces that spell an article must not be skipped (review finding).
        (["An", "nie", " Hall"], "Annie Hall", "An"),
        (["An", "k", "ara"], "Ankara", "An"),
        (["The", "l", "ma"], "Thelma", "The"),
        (["A", "str", "ak", "han"], "Astrakhan", "A"),
        (["Th", "eodore"], "Theodore", "Th"),
        (["Å", "ng", "str", "öm"], "Ångström", "Å"),
        (["\n", "The", " Beatles", "."], "The Beatles", " Beatles"),
    ],
)
def test_first_content_token(pieces, answer, first):
    sp, got = _span_for(pieces, answer)
    assert sp.trace_status == "ok"
    assert got == first


def test_no_content_token():
    sp, got = _span_for(["The", " the", "."], "The the.")
    assert (sp.trace_status, got) == ("no_content_token", None)


def test_first_content_char_skips_quotes_inside_word():
    text = ' "Paris"'
    assert text[first_content_char(text, 0, len(text))] == "P"


@pytest.mark.parametrize(
    "span, expected",
    [((1, 6), (0, 2)), ((0, 13), (0, 3)), ((5, 13), (1, 3)), ((12, 13), (2, 3)), ((3, 3), (0, 0)), ((20, 25), (0, 0))],
)
def test_answer_token_span(span, expected):
    # " The", " Beatles", "." A token is in the span if it overlaps the answer chars at all,
    # so an answer starting after the leading space still includes the " The" token.
    offsets = [(0, 4), (4, 12), (12, 13)]
    assert answer_token_span(offsets, *span) == expected


def test_zero_width_tokens_completing_a_char_stay_in_span():
    # A multibyte char split over tokens 1-3: token 1 gets the char, tokens 2 and 3 are zero-width.
    offsets = [(0, 1), (1, 2), (2, 2), (2, 2), (2, 3)]
    assert answer_token_span(offsets, 1, 2) == (1, 4)
    assert answer_token_span(offsets, 0, 1) == (0, 1)  # zero-width tokens after the span are not pulled in


def test_offsets_and_span_with_real_multibyte_tokens(tiny_lm):
    tok = tiny_lm.tokenizer
    raw = "Answer: 東京"
    ids = tok(raw, add_special_tokens=False).input_ids
    offs = token_char_offsets(tok, ids)
    assert offs[0][0] == 0 and offs[-1][1] == len(tok.decode(ids))
    assert all(a <= b for a, b in offs) and all(offs[k][1] == offs[k + 1][0] for k in range(len(offs) - 1))
    start, end = answer_token_span(offs, raw.index("東"), len(raw))
    assert end == len(ids), "the last byte token of 京 must be in the span"
    assert tok.decode(ids[start:end]) == "東京"


def test_empty_answer_has_no_trace():
    row = {"gen_token_ids": [], "token_logprobs": [], "answer_char_start": 0, "answer_char_end": 0}
    sp = answer_span(PieceTok([]), row)
    assert sp.trace_status == "empty_answer" and sp.mean_answer_logprob is None
    assert cache_answer(None, None, row, sp).rows == []


def test_mean_answer_logprob_over_span_only():
    tok = PieceTok(["\n", "The", " Beatles", "."])
    row = {"gen_token_ids": [0, 1, 2, 3], "token_logprobs": [-9.0, -1.0, -3.0, -9.0],
           "answer_char_start": 1, "answer_char_end": 12}
    sp = answer_span(tok, row)
    assert (sp.answer_token_start, sp.answer_token_end) == (1, 3)
    assert sp.mean_answer_logprob == pytest.approx(-2.0)


# --- activations and per-layer rows -------------------------------------------------

def _rows(lm, max_new_tokens=5):
    outs = generate_batch(lm, QS, DecodingConfig(max_new_tokens=max_new_tokens))
    return [
        {"run_id": "r", "question_id": q, **s, "answer_char_start": 0, "answer_char_end": len(s["raw_output"])}
        for q, (s,) in zip(QS, outs)
    ]


def _full_span(row):
    return AnswerSpan(0, len(row["gen_token_ids"]), 0, None, "ok")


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
        res = cache_answer(tiny_lm, lens, row, _full_span(row))
        assert res.max_abs_logit_diff < 1e-4
        assert res.model_top == res.gen_tokens
        assert max(res.top_minus_gen_logprob) < 1e-5


def test_cache_rows_align_with_generation(tiny_lm):
    """Last-layer p_gen_token must equal exp(token_logprob) from generation. An off-by-one breaks this."""
    lens = LogitLens(tiny_lm.model)
    L = tiny_lm.model.config.num_hidden_layers
    for row in _rows(tiny_lm):
        rows = cache_answer(tiny_lm, lens, row, _full_span(row)).rows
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


class ShiftedLens(LogitLens):
    """Reads the wrong position for the residual view: a stand-in for an off-by-one bug."""

    name = "shifted"

    def logits(self, h, layer):
        return super().logits(torch.roll(h, 1, dims=0), layer)


def test_off_by_one_is_detected_by_the_alignment_check(tiny_lm):
    row = _rows(tiny_lm, max_new_tokens=4)[0]
    good = cache_answer(tiny_lm, LogitLens(tiny_lm.model), row, _full_span(row))
    bad = cache_answer(tiny_lm, ShiftedLens(tiny_lm.model), row, _full_span(row))
    assert good.max_abs_logit_diff < 1e-4
    assert bad.max_abs_logit_diff > 1e-2


def test_component_views_always_use_logit_lens(tiny_lm):
    row = _rows(tiny_lm, max_new_tokens=3)[0]
    plain = cache_answer(tiny_lm, LogitLens(tiny_lm.model), row, _full_span(row)).rows
    shifted = cache_answer(tiny_lm, ShiftedLens(tiny_lm.model), row, _full_span(row)).rows
    assert [r["entropy_attn"] for r in plain] == [r["entropy_attn"] for r in shifted]
    assert [r["entropy_mlp"] for r in plain] == [r["entropy_mlp"] for r in shifted]


# --- whole run on disk -----------------------------------------------------------------

def _write_run(tmp_path, lm):
    from ddk.run import answer_row

    cfg = RunConfig(run_id="tiny", model=ModelConfig(name=lm.name), data=DataConfig(split="pilot"))
    info = {"name": lm.name, "revision": lm.revision, "precision": "fp32"}
    outs = generate_batch(lm, QS, DecodingConfig(max_new_tokens=5))
    rows = [answer_row(cfg, info, {"question_id": f"q{i}", "question": q, "aliases": ["Paris"]}, s)
            for i, (q, (s,)) in enumerate(zip(QS, outs))]
    run = tmp_path / "tiny"
    run.mkdir()
    pd.DataFrame(rows).to_parquet(run / "answers.parquet", index=False)
    (run / "manifest.json").write_text(json.dumps({"model_name": lm.name}))
    return run


def _schema_columns(table):
    from pathlib import Path

    plan = (Path(__file__).resolve().parents[1] / "docs" / "PLAN_ADIT.md").read_text()
    if table == "token_layers":
        key = next(l for l in plan.splitlines() if l.startswith("Key: `(run_id"))
        vals = next(l for l in plan.splitlines() if l.startswith("Values: `lens"))
        cols = key.split("`")[1].strip("()") + ", " + vals.split("`")[1]
    else:
        cols = next(l for l in plan.splitlines() if l.startswith("`run_id, question_id, split, sample_idx")).strip("`")
    return {c.strip() for c in cols.split(",")}


def test_cache_run_end_to_end_and_idempotent(tmp_path, tiny_lm):
    from ddk.cache_run import cache_run

    run = _write_run(tmp_path, tiny_lm)
    check = cache_run(run, tiny_lm, LogitLens(tiny_lm.model))
    assert check["passed"] and sum(check["trace_status"].values()) == len(QS)

    answers = pd.read_parquet(run / "answers.parquet")
    layers = pd.read_parquet(run / "token_layers.parquet")
    assert _schema_columns("answers") <= set(answers.columns)
    assert _schema_columns("token_layers") <= set(layers.columns)
    assert str(answers["first_content_token_idx"].dtype) == "Int64"
    expected_rows = int((answers.answer_token_end - answers.answer_token_start).sum()) * tiny_lm.num_layers
    assert len(layers) == expected_rows
    man = json.loads((run / "manifest.json").read_text())
    assert man["lens"] == "logit" and "cache_git_commit" in man and "cache_finished_utc" in man

    cache_run(run, tiny_lm, LogitLens(tiny_lm.model))  # re-run on the same directory
    pd.testing.assert_frame_equal(pd.read_parquet(run / "answers.parquet"), answers)
    pd.testing.assert_frame_equal(pd.read_parquet(run / "token_layers.parquet"), layers)
    assert not list(run.glob("*.tmp"))


def test_cache_run_refuses_misaligned_lens(tmp_path, tiny_lm):
    from ddk.cache_run import AlignmentError, cache_run

    run = _write_run(tmp_path, tiny_lm)
    before = pd.read_parquet(run / "answers.parquet")
    with pytest.raises(AlignmentError):
        cache_run(run, tiny_lm, ShiftedLens(tiny_lm.model))
    assert not (run / "token_layers.parquet").exists()
    pd.testing.assert_frame_equal(pd.read_parquet(run / "answers.parquet"), before)
    assert json.loads((run / "alignment_check.json").read_text())["passed"] is False


def test_cache_run_rejects_empty_answers(tmp_path, tiny_lm):
    from ddk.cache_run import cache_run

    run = tmp_path / "empty"
    run.mkdir()
    pd.DataFrame({"question_id": []}).to_parquet(run / "answers.parquet")
    with pytest.raises(ValueError, match="no rows"):
        cache_run(run, tiny_lm, LogitLens(tiny_lm.model))


def test_cache_run_refuses_shifted_generation_logprobs(tmp_path, tiny_lm):
    """If cached positions and generated tokens are misaligned, the log prob check fails."""
    from ddk.cache_run import AlignmentError, cache_run

    run = _write_run(tmp_path, tiny_lm)
    a = pd.read_parquet(run / "answers.parquet")
    a["token_logprobs"] = a["token_logprobs"].map(lambda lp: [x - 1.0 for x in lp])
    a.to_parquet(run / "answers.parquet", index=False)
    with pytest.raises(AlignmentError):
        cache_run(run, tiny_lm, LogitLens(tiny_lm.model))
    assert json.loads((run / "alignment_check.json").read_text())["max_gen_logprob_diff"] > 0.5


# --- alignment bound: NaN, rare outliers, real position shifts ---------------------------------

def _stats(**kw):
    base = {"max_abs_logit_diff": 0.01, "max_gen_logprob_diff": 0.02, "max_top_minus_gen_logprob": 0.0,
            "gen_diff_over_soft": 0, "agree": 100, "total": 100}
    return {**base, **kw}


def _answers_frame():
    return pd.DataFrame({"trace_status": ["ok"]})


@pytest.mark.parametrize("key", ["max_abs_logit_diff", "max_gen_logprob_diff", "max_top_minus_gen_logprob"])
def test_alignment_check_fails_on_nan(key):
    from ddk.cache_run import alignment_check

    assert alignment_check(_stats(), _answers_frame(), "logit")["passed"]
    assert not alignment_check(_stats(**{key: float("nan")}), _answers_frame(), "logit")["passed"]


def test_nan_survives_stat_merging():
    from ddk.cache_run import _max, merge_stats

    assert math.isnan(_max([0.0, float("nan"), 0.5]))
    merged = merge_stats([_stats(), _stats(max_gen_logprob_diff=float("nan"))])
    assert math.isnan(merged["max_gen_logprob_diff"])


def test_alignment_check_tolerates_rare_outliers_but_not_drift():
    from ddk.cache_run import alignment_check

    ok = lambda **kw: alignment_check(_stats(**kw), _answers_frame(), "logit")["passed"]
    assert ok(max_gen_logprob_diff=0.3, gen_diff_over_soft=1, total=1000)  # 0.1% over soft
    assert not ok(max_gen_logprob_diff=0.3, gen_diff_over_soft=20, total=1000)  # 2% over soft
    assert not ok(max_gen_logprob_diff=1.5, gen_diff_over_soft=1, total=1000)  # one token over hard


@pytest.mark.parametrize("shift", [-1, 1])
def test_off_by_one_position_fails_alignment(tmp_path, tiny_lm, monkeypatch, shift):
    """Simulate the bug the check guards against: reading positions one off from P + j - 1."""
    import ddk.cache as cache
    from ddk.cache_run import AlignmentError, cache_run

    run = _write_run(tmp_path, tiny_lm)
    real = cache.capture

    def shifted(model, input_ids, positions):
        n = input_ids.shape[1]
        return real(model, input_ids, [min(max(p + shift, 0), n - 1) for p in positions])

    monkeypatch.setattr(cache, "capture", shifted)
    with pytest.raises(AlignmentError):
        cache_run(run, tiny_lm, LogitLens(tiny_lm.model))
    check = json.loads((run / "alignment_check.json").read_text())
    assert check["lens_vs_model_max_abs_logit_diff"] <= 0.1  # the lens check alone cannot see a shift
    assert check["gen_diff_over_soft"] / check["answer_tokens"] > 0.01


@pytest.mark.parametrize("shift", [-1, 1, 0])
def test_int8_profile_still_catches_a_position_shift(tmp_path, tiny_lm, monkeypatch, shift):
    """The int8 bound is looser than fp16's, but a real off-by-one must still fail it, and the
    correct read must pass."""
    import ddk.cache as cache
    from ddk.cache_run import AlignmentError, cache_run

    run = _write_run(tmp_path, tiny_lm)
    real = cache.capture
    monkeypatch.setattr(tiny_lm, "precision", "int8")
    monkeypatch.setattr(cache, "capture", lambda model, ids, pos: real(model, ids, [min(max(p + shift, 0), ids.shape[1] - 1) for p in pos]))
    if shift:
        with pytest.raises(AlignmentError):
            cache_run(run, tiny_lm, LogitLens(tiny_lm.model))
    else:
        cache_run(run, tiny_lm, LogitLens(tiny_lm.model))
    check = json.loads((run / "alignment_check.json").read_text())
    assert check["profile"] == "int8_approximate"
    assert (check["top_agreement"] < 0.5) == bool(shift)  # a shift drops agreement to about 0
