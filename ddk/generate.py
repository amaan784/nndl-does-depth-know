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


class NewlineAfterContent:
    """Per-row stopping criterion: stop once a newline follows non-blank generated text."""

    def __init__(self, tokenizer, prompt_len: int):
        self.tokenizer = tokenizer
        self.prompt_len = prompt_len

    def __call__(self, input_ids, scores, **kwargs):
        import torch

        texts = self.tokenizer.batch_decode(input_ids[:, self.prompt_len :], skip_special_tokens=True)
        return torch.tensor([has_line_after_content(t) for t in texts], device=input_ids.device)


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

    with torch.no_grad():
        out = model.generate(
            **enc,
            max_new_tokens=decoding.max_new_tokens,
            do_sample=decoding.do_sample,
            temperature=decoding.temperature if decoding.do_sample else None,
            top_p=1.0 if decoding.do_sample else None,
            top_k=0 if decoding.do_sample else None,
            num_return_sequences=n,
            pad_token_id=tok.pad_token_id,
            stopping_criteria=StoppingCriteriaList([NewlineAfterContent(tok, prompt_len)]),
            return_dict_in_generate=True,
            output_logits=True,
        )

    gen = out.sequences[:, prompt_len:]
    logprobs = torch.stack([torch.log_softmax(l.float(), dim=-1) for l in out.logits], dim=1)
    chosen = logprobs.gather(-1, gen[:, : logprobs.shape[1]].unsqueeze(-1)).squeeze(-1)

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
            # Newline first: rows stopped by the criterion are padded afterwards, and pad may equal EOS.
            if has_line_after_content(raw):
                stopped_by = "newline"
            elif hit_eos:
                stopped_by = "eos"
            else:
                stopped_by = "length"
            samples.append(
                {
                    "sample_idx": s,
                    "prompt": prompt,
                    "prompt_token_ids": prompt_ids,
                    "gen_token_ids": ids,
                    "raw_output": raw,
                    "token_logprobs": chosen[row, : len(ids)].tolist(),
                    "stopped_by": stopped_by,
                }
            )
        results.append(samples)
    return results
