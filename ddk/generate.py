"""Batched greedy or sampled generation with per-token log probabilities.

Generation stops at EOS, at the first newline that follows answer content (the same
rule as ddk.prompting.stop_span), or at max_new_tokens.
"""

from __future__ import annotations

from collections.abc import Iterable

from ddk.config import DecodingConfig
from ddk.prompting import render_prompt


def eos_ids(model, tokenizer) -> set[int]:
    ids = model.generation_config.eos_token_id
    ids = set(ids if isinstance(ids, list) else [ids] if ids is not None else [])
    if tokenizer.eos_token_id is not None:
        ids.add(tokenizer.eos_token_id)
    return ids


def has_line_after_content(text: str) -> bool:
    stripped = text.lstrip()
    return bool(stripped) and "\n" in stripped


def trim_generated(token_ids: Iterable[int], stop_ids: set[int]) -> tuple[list[int], bool]:
    """Generated IDs up to (not including) the first stop ID. Returns (ids, hit_stop)."""
    out = []
    for t in token_ids:
        if t in stop_ids:
            return out, True
        out.append(int(t))
    return out, False


def stop_reason(raw_output: str, hit_stop_id: bool) -> str:
    """Why a row stopped. Newline wins: rows stopped by the criterion are then padded, and pad may equal EOS."""
    if has_line_after_content(raw_output):
        return "newline"
    return "eos" if hit_stop_id else "length"


class NewlineAfterContent:
    """Per-row stopping criterion: stop once a newline follows non-blank generated text."""

    def __init__(self, tokenizer, prompt_len: int):
        self.tokenizer = tokenizer
        self.prompt_len = prompt_len

    def __call__(self, input_ids, scores, **kwargs):
        import torch

        texts = self.tokenizer.batch_decode(input_ids[:, self.prompt_len :], skip_special_tokens=True)
        return torch.tensor([has_line_after_content(t) for t in texts], device=input_ids.device)


def generation_settings(decoding: DecodingConfig) -> dict:
    """Every decoding knob, set explicitly. Recorded in the manifest as the effective settings."""
    return {
        "max_new_tokens": decoding.max_new_tokens,
        "do_sample": decoding.do_sample,
        "temperature": decoding.temperature if decoding.do_sample else 1.0,
        "top_k": 0 if decoding.do_sample else None,
        "top_p": 1.0,
        "repetition_penalty": 1.0,
        "num_return_sequences": decoding.num_samples,
    }


def generate_batch(lm, questions: list[str], decoding: DecodingConfig) -> list[list[dict]]:
    """Generate for a batch of questions. Returns one list of samples per question.

    Each sample: prompt, prompt_token_ids, gen_token_ids, raw_output, token_logprobs, stopped_by.
    token_logprobs are under the model's unscaled distribution (log softmax of raw logits).
    """
    import torch
    from transformers import StoppingCriteriaList

    tok, model = lm.tokenizer, lm.model
    prompts = [render_prompt(tok, q) for q in questions]
    enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    prompt_len = enc["input_ids"].shape[1]
    n = decoding.num_samples

    settings = generation_settings(decoding)
    with torch.no_grad():
        out = model.generate(
            **enc,
            **settings,
            pad_token_id=tok.pad_token_id,
            stopping_criteria=StoppingCriteriaList([NewlineAfterContent(tok, prompt_len)]),
            return_dict_in_generate=True,
            output_logits=True,
        )

    gen = out.sequences[:, prompt_len:]
    # One step at a time so full-vocab fp32 log probs are never held for every step.
    chosen = torch.stack(
        [
            torch.log_softmax(step.float(), dim=-1).gather(-1, gen[:, t : t + 1]).squeeze(-1)
            for t, step in enumerate(out.logits)
        ],
        dim=1,
    )
    raw_top = torch.stack([step.argmax(-1) for step in out.logits], dim=1)

    stop_ids = eos_ids(model, tok) | ({tok.pad_token_id} if tok.pad_token_id is not None else set())
    results: list[list[dict]] = []
    for qi, prompt in enumerate(prompts):
        mask = enc["attention_mask"][qi].bool()
        prompt_ids = enc["input_ids"][qi][mask].tolist()
        samples = []
        for s in range(n):
            row = qi * n + s
            ids, hit_eos = trim_generated(gen[row].tolist(), stop_ids)
            raw = tok.decode(ids, skip_special_tokens=True)
            stopped_by = stop_reason(raw, hit_eos)
            samples.append(
                {
                    "sample_idx": s,
                    "prompt": prompt,
                    "prompt_token_ids": prompt_ids,
                    "gen_token_ids": ids,
                    "raw_output": raw,
                    "token_logprobs": chosen[row, : len(ids)].tolist(),
                    "raw_top_token_ids": raw_top[row, : len(ids)].tolist(),
                    "stopped_by": stopped_by,
                }
            )
        results.append(samples)
    return results
