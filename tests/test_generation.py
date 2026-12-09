"""Fast tests for generation plumbing, run assembly and model loading guards (no downloads)."""

import pytest
import torch

from ddk.config import DataConfig, DecodingConfig, ModelConfig, RunConfig
from ddk.data.triviaqa import records_for
from ddk.generate import (
    NewlineAfterContent,
    generate_batch,
    generation_settings,
    has_line_after_content,
    stop_reason,
    trim_generated,
)
from ddk.models import load_model, resolve_revision
from ddk.run import answer_row


@pytest.mark.parametrize(
    "text, expected",
    [("Paris", False), ("Paris\n", True), ("\n\nParis", False), ("\n Paris\nmore", True), ("", False), ("\n", False)],
)
def test_has_line_after_content(text, expected):
    assert has_line_after_content(text) is expected


def test_trim_generated_stops_at_first_stop_id():
    assert trim_generated([5, 6, 2, 7, 2], {2}) == ([5, 6], True)
    assert trim_generated([5, 6], {2}) == ([5, 6], False)
    assert trim_generated([2, 5], {2}) == ([], True)


class FakeTok:
    """Decodes token id t to the t-th string of a small vocabulary."""

    vocab = ["<pad>", "Par", "is", "\n", " ", "Rome"]

    def batch_decode(self, rows, skip_special_tokens=True):
        return ["".join(self.vocab[t] for t in row.tolist() if t != 0) for row in rows]


def test_newline_criterion_is_per_row_and_skips_leading_newlines():
    prompt = [9, 9]  # prompt tokens are excluded by prompt_len
    ids = torch.tensor(
        [
            prompt + [1, 2, 3],  # "Paris\n" -> stop
            prompt + [3, 1, 2],  # "\nParis" -> keep going
            prompt + [5, 0, 0],  # "Rome" -> keep going
        ]
    )
    ids[:, :2] = 0
    stop = NewlineAfterContent(FakeTok(), prompt_len=2)(ids, None)
    assert stop.tolist() == [True, False, False]


def test_records_for_keeps_split_order_and_builds_aliases():
    by_id = {
        "a": {"question": "Qa", "answer": {"value": "A", "aliases": ["A", "AA"]}},
        "b": {"question": "Qb", "answer": {"value": "B", "aliases": []}},
    }
    recs = records_for(["b", "a"], by_id)
    assert [r["question_id"] for r in recs] == ["b", "a"]
    assert recs[1]["aliases"] == ["A", "AA"]


def test_records_for_missing_id_raises():
    with pytest.raises(KeyError, match="not in the dataset"):
        records_for(["zz"], {})


def _cfg():
    return RunConfig(run_id="r1", model=ModelConfig(name="m"), data=DataConfig(split="pilot"))


def test_answer_row_ex01():
    info = {"name": "m", "revision": "abc", "precision": "fp16"}
    record = {"question_id": "ex01", "question": "What is the capital of France?", "aliases": ["Paris"]}
    sample = {
        "sample_idx": 0, "prompt": "p", "prompt_token_ids": [1], "gen_token_ids": [1, 2],
        "token_logprobs": [-0.1, -0.2], "stopped_by": "eos", "raw_output": " Paris.",
    }
    row = answer_row(_cfg(), info, record, sample)
    assert row["raw_output"][row["answer_char_start"] : row["answer_char_end"]] == "Paris"
    assert (row["correct_strict"], row["match_type"], row["split"]) == (1, "strict", "pilot")
    assert len(row["token_logprobs"]) == len(row["gen_token_ids"])


def test_answer_row_covers_schema_columns():
    from pathlib import Path

    plan = (Path(__file__).resolve().parents[1] / "docs" / "PLAN_ADIT.md").read_text()
    # Columns this PR is responsible for. Token-span columns arrive with the cache PR.
    later = {"answer_token_start", "answer_token_end", "first_content_token_idx", "mean_answer_logprob"}
    line = next(l for l in plan.splitlines() if l.startswith("`run_id, question_id, split, sample_idx"))
    schema = {c.strip(" `") for c in line.split(",")}
    info = {"name": "m", "revision": "abc", "precision": "fp16"}
    sample = {"sample_idx": 0, "prompt": "p", "prompt_token_ids": [], "gen_token_ids": [],
              "token_logprobs": [], "stopped_by": "eos", "raw_output": ""}
    row = answer_row(_cfg(), info, {"question_id": "q", "question": "Q", "aliases": ["x"]}, sample)
    assert schema - later <= set(row), f"missing: {schema - later - set(row)}"


def test_resolve_revision_passes_commit_hash_through():
    sha = "0123456789abcdef0123456789abcdef01234567"
    assert resolve_revision("any/model", sha) == sha


@pytest.mark.parametrize("precision", ["int8", "int4"])
def test_quantized_load_fails_before_download_off_cuda(precision):
    if torch.cuda.is_available():
        pytest.skip("CUDA present")
    with pytest.raises(RuntimeError, match="CUDA"):
        load_model(ModelConfig(name="does/not-exist", precision=precision), device="cpu")


def test_load_model_keeps_the_plain_torch_layers(monkeypatch):
    import transformers

    from ddk import models

    seen = {}

    def fake_from_pretrained(name, **kwargs):
        seen.update(kwargs)
        raise LookupError("stop before the weights")

    monkeypatch.setattr(models, "load_tokenizer", lambda name, revision: None)
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", fake_from_pretrained)
    with pytest.raises(LookupError):
        load_model(ModelConfig(name="any/model", revision="0" * 40), device="cpu")
    # hub kernels would replace layers with code fetched at load time
    assert seen["use_kernels"] is False and seen["revision"] == "0" * 40


def test_sampling_config_requires_do_sample():
    with pytest.raises(ValueError):
        RunConfig(run_id="r", model=ModelConfig(name="m"), decoding=DecodingConfig(num_samples=10))


def test_git_state_reports_commit_and_dirty_flag():
    from ddk.run import git_state

    st = git_state()
    assert set(st) == {"git_commit", "git_dirty"}
    if st["git_commit"] is not None:
        assert len(st["git_commit"]) == 40 and isinstance(st["git_dirty"], bool)


# --- stop reason ------------------------------------------------------------

@pytest.mark.parametrize(
    "raw, hit, expected",
    [("Paris\n", True, "newline"), ("Paris\n", False, "newline"), ("Paris", True, "eos"),
     ("", True, "eos"), ("Paris", False, "length"), ("\n", True, "eos")],
)
def test_stop_reason_precedence(raw, hit, expected):
    assert stop_reason(raw, hit) == expected


# --- generate_batch on tiny local models --------------------------------------

QS = ["What is the capital of France?", "Who?", "Name the longest river in the world, please."]


def _recompute_logprobs(lm, sample):
    prompt, gen = sample["prompt_token_ids"], sample["gen_token_ids"]
    ids = torch.tensor([prompt + gen])
    with torch.no_grad():
        logp = torch.log_softmax(lm.model(input_ids=ids).logits[0].float(), -1)
    P = len(prompt)
    return [float(logp[P + j - 1, t]) for j, t in enumerate(gen)], [int(logp[P + j - 1].argmax()) for j in range(len(gen))]


def test_greedy_logprobs_match_unbatched_forward(tiny_lm):
    outs = generate_batch(tiny_lm, QS, DecodingConfig(max_new_tokens=8))
    for (s,) in outs:
        lps, tops = _recompute_logprobs(tiny_lm, s)
        assert s["token_logprobs"] == pytest.approx(lps, abs=1e-4)
        assert s["gen_token_ids"] == tops == s["raw_top_token_ids"]  # greedy is argmax of raw logits
        assert tiny_lm.tokenizer.decode(s["gen_token_ids"], skip_special_tokens=True) == s["raw_output"]


def test_prompt_ids_strip_left_padding(tiny_lm):
    outs = generate_batch(tiny_lm, QS, DecodingConfig(max_new_tokens=2))
    tok = tiny_lm.tokenizer
    for q, (s,) in zip(QS, outs):
        assert s["prompt_token_ids"] == tok(s["prompt"], add_special_tokens=False).input_ids
        assert tok.pad_token_id not in s["prompt_token_ids"] or tok.pad_token_id == tok.eos_token_id


def test_sampled_rows_belong_to_their_question(tiny_lm):
    torch.manual_seed(0)
    outs = generate_batch(tiny_lm, QS, DecodingConfig(max_new_tokens=6, do_sample=True, num_samples=3))
    assert [len(o) for o in outs] == [3, 3, 3]
    for samples in outs:
        assert [s["sample_idx"] for s in samples] == [0, 1, 2]
        for s in samples:  # wrong row order would pair a question's prompt with another's tokens
            lps, _ = _recompute_logprobs(tiny_lm, s)
            assert s["token_logprobs"] == pytest.approx(lps, abs=1e-4)


def test_hub_defaults_do_not_leak_into_greedy(tiny_lm):
    """A hub config like Qwen2.5's (repetition_penalty, top_k, temperature) must not change greedy."""
    from transformers import GenerationConfig

    g = tiny_lm.model.generation_config
    tiny_lm.model.generation_config = GenerationConfig(
        eos_token_id=g.eos_token_id, pad_token_id=g.pad_token_id,
        do_sample=True, temperature=0.7, top_k=20, top_p=0.8, repetition_penalty=5.0,
    )
    outs = generate_batch(tiny_lm, QS, DecodingConfig(max_new_tokens=8))
    for (s,) in outs:
        assert s["gen_token_ids"] == s["raw_top_token_ids"]


def test_clean_generation_config_keeps_only_special_ids():
    from transformers import GenerationConfig

    from ddk.models import clean_generation_config

    hub = GenerationConfig(eos_token_id=[1, 2], pad_token_id=3, bos_token_id=4, repetition_penalty=1.1, top_k=20, temperature=0.7, do_sample=True)
    clean = clean_generation_config(hub, tokenizer=None)
    assert (clean.eos_token_id, clean.pad_token_id, clean.bos_token_id) == ([1, 2], 3, 4)
    assert clean.repetition_penalty in (None, 1.0) and not clean.do_sample and clean.top_k in (None, 50)
    assert clean.to_diff_dict().keys() <= {"eos_token_id", "pad_token_id", "bos_token_id", "transformers_version"}


def test_generation_settings_are_explicit():
    greedy = generation_settings(DecodingConfig())
    assert greedy["do_sample"] is False and greedy["repetition_penalty"] == 1.0
    sampled = generation_settings(DecodingConfig(do_sample=True, temperature=1.0, num_samples=10))
    assert (sampled["top_k"], sampled["top_p"], sampled["temperature"], sampled["num_return_sequences"]) == (0, 1.0, 1.0, 10)


class _AlwaysEOS(torch.nn.Module):
    def __init__(self, vocab, eos):
        super().__init__()
        self.vocab, self.eos = vocab, eos

    def forward(self, h):
        out = torch.zeros(*h.shape[:-1], self.vocab)
        out[..., self.eos] = 10.0
        return out


def test_immediate_eos_gives_empty_answer(tiny_lm):
    tiny_lm.model.lm_head = _AlwaysEOS(len(tiny_lm.tokenizer), tiny_lm.tokenizer.eos_token_id)
    outs = generate_batch(tiny_lm, QS, DecodingConfig(max_new_tokens=4))
    for (s,) in outs:
        assert (s["gen_token_ids"], s["raw_output"], s["stopped_by"], s["token_logprobs"]) == ([], "", "eos", [])


class _Script(torch.nn.Module):
    """Output head that emits a fixed token sequence, one token per generate step."""

    def __init__(self, vocab, script):
        super().__init__()
        self.vocab, self.script, self.calls = vocab, script, 0

    def forward(self, h):
        tok = self.script[min(self.calls, len(self.script) - 1)]
        self.calls += 1
        out = torch.zeros(*h.shape[:-1], self.vocab)
        out[..., tok] = 10.0
        return out


def test_newline_after_content_stops_generation(tiny_lm):
    tok = tiny_lm.tokenizer
    a, nl, b = (tok.convert_tokens_to_ids(t) for t in ("a", "Ċ", "b"))  # byte-level "\n" is "Ċ"
    tiny_lm.model.lm_head = _Script(len(tok), [nl, a, nl, b, b, b])
    (s,), = generate_batch(tiny_lm, ["Q?"], DecodingConfig(max_new_tokens=6))
    assert s["raw_output"] == "\na\n"  # leading newline does not stop, the one after content does
    assert s["stopped_by"] == "newline"
    assert s["gen_token_ids"] == [nl, a, nl]
