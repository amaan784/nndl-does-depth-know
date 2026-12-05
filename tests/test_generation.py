"""Fast tests for generation plumbing, run assembly and model loading guards (no downloads)."""

import pytest
import torch

from ddk.config import DataConfig, DecodingConfig, ModelConfig, RunConfig
from ddk.data.triviaqa import records_for
from ddk.generate import NewlineAfterContent, has_line_after_content, trim_generated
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


def test_sampling_config_requires_do_sample():
    with pytest.raises(ValueError):
        RunConfig(run_id="r", model=ModelConfig(name="m"), decoding=DecodingConfig(num_samples=10))


def test_git_state_reports_commit_and_dirty_flag():
    from ddk.run import git_state

    st = git_state()
    assert set(st) == {"git_commit", "git_dirty"}
    if st["git_commit"] is not None:
        assert len(st["git_commit"]) == 40 and isinstance(st["git_dirty"], bool)
