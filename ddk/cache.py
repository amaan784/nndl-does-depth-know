"""Per-layer cache for each answer token.

For generated token j (0-based within gen_token_ids), the prediction comes from the
hidden state at absolute position P + j - 1, where P is the prompt length. The last
prompt position predicts the first generated token. Getting this wrong by one would
shift every trajectory, so tests compare the cached final layer with the model output.

Three views per layer, each decoded with the same lens and summarized by entropy:
  resid: residual stream after the decoder layer
  attn:  the attention block's output (its write into the residual stream)
  mlp:   the MLP block's output (its write into the residual stream)
"""

from __future__ import annotations

from dataclasses import dataclass

from ddk.grading import normalize
from ddk.lens import decoder_layers

VIEWS = ("resid", "attn", "mlp")


def _ids(x) -> list[int]:
    """Token IDs as Python ints (rows read from parquet hold numpy arrays)."""
    return [int(t) for t in x]


# --- token and character alignment -------------------------------------------

def token_char_offsets(tokenizer, ids: list[int]) -> list[tuple[int, int]]:
    """Character span of each generated token inside decode(ids), by incremental decoding."""
    offsets, prev = [], 0
    for k in range(1, len(ids) + 1):
        cur = len(tokenizer.decode(ids[:k], skip_special_tokens=True))
        cur = max(cur, prev)  # a partial multi-byte char can decode shorter, never go backwards
        offsets.append((prev, cur))
        prev = cur
    return offsets


def answer_token_span(offsets: list[tuple[int, int]], char_start: int, char_end: int) -> tuple[int, int]:
    """[start, end) token indices of tokens overlapping the answer's character span. (0, 0) if empty."""
    if char_end <= char_start:
        return 0, 0
    hits = [k for k, (a, b) in enumerate(offsets) if a < char_end and b > char_start]
    return (hits[0], hits[-1] + 1) if hits else (0, 0)


def first_content_token(tokenizer, ids: list[int], span: tuple[int, int]) -> int | None:
    """First token in the answer span whose own text survives normalization.

    Skips whitespace, quotes, punctuation and articles, so in " The Beatles" it is "Beatles".
    """
    for k in range(*span):
        if normalize(tokenizer.decode([ids[k]], skip_special_tokens=True)):
            return k
    return None


# --- activation capture --------------------------------------------------------

def _first(out):
    return out[0] if isinstance(out, tuple) else out


def capture(model, input_ids, positions: list[int]) -> dict[str, list]:
    """One forward pass. Returns view -> list over layers of [len(positions), d] tensors."""
    import torch

    layers = decoder_layers(model)
    store: dict[str, list] = {v: [None] * len(layers) for v in VIEWS}
    idx = torch.tensor(positions, device=input_ids.device)
    handles = []

    def hook(view, i):
        def fn(module, args, out):
            store[view][i] = _first(out)[0, idx].detach()
        return fn

    for i, layer in enumerate(layers):
        handles.append(layer.register_forward_hook(hook("resid", i)))
        handles.append(layer.self_attn.register_forward_hook(hook("attn", i)))
        handles.append(layer.mlp.register_forward_hook(hook("mlp", i)))
    try:
        with torch.no_grad():
            out = model(input_ids=input_ids, use_cache=False)
    finally:
        for h in handles:
            h.remove()
    store["_logits"] = out.logits[0, idx].detach()
    return store


# --- per-answer cache -----------------------------------------------------------

@dataclass
class AnswerSpan:
    answer_token_start: int
    answer_token_end: int
    first_content_token_idx: int | None
    mean_answer_logprob: float | None
    trace_status: str  # ok | empty_answer | no_content_token


def answer_span(tokenizer, row: dict) -> AnswerSpan:
    ids = _ids(row["gen_token_ids"])
    offsets = token_char_offsets(tokenizer, ids)
    start, end = answer_token_span(offsets, row["answer_char_start"], row["answer_char_end"])
    if end <= start:
        return AnswerSpan(start, end, None, None, "empty_answer")
    lps = [float(x) for x in row["token_logprobs"]][start:end]
    first = first_content_token(tokenizer, ids, (start, end))
    status = "ok" if first is not None else "no_content_token"
    return AnswerSpan(start, end, first, float(sum(lps) / len(lps)), status)


def _entropy(logp):
    return -(logp.exp() * logp).sum(-1)


def cache_answer(lm, lens, row: dict, span: AnswerSpan) -> list[dict]:
    """token_layers rows for every answer token of one answer row."""
    import torch

    if span.trace_status == "empty_answer":
        return []
    prompt = _ids(row["prompt_token_ids"])
    gen = _ids(row["gen_token_ids"])
    P = len(prompt)
    tokens = list(range(span.answer_token_start, span.answer_token_end))
    positions = [P + j - 1 for j in tokens]
    input_ids = torch.tensor([prompt + gen], device=lm.model.device)
    acts = capture(lm.model, input_ids, positions)
    gen_tok = torch.tensor([gen[j] for j in tokens], device=input_ids.device)

    n_layers = len(acts["resid"])
    with torch.inference_mode():
        logp = {
            v: [torch.log_softmax(lens.logits(acts[v][i], i + 1).float(), dim=-1) for i in range(n_layers)]
            for v in VIEWS
        }
    final_top = logp["resid"][-1].argmax(-1)
    ar = torch.arange(len(tokens), device=input_ids.device)

    rows = []
    for i in range(n_layers):
        lp = logp["resid"][i]
        top = lp.argmax(-1)
        stats = {
            "top_token_id": top.tolist(),
            "p_top": lp[ar, top].exp().tolist(),
            "p_final_token": lp[ar, final_top].exp().tolist(),
            "p_gen_token": lp[ar, gen_tok].exp().tolist(),
            "entropy_resid": _entropy(lp).tolist(),
            "entropy_attn": _entropy(logp["attn"][i]).tolist(),
            "entropy_mlp": _entropy(logp["mlp"][i]).tolist(),
        }
        for t, j in enumerate(tokens):
            rows.append(
                {
                    "run_id": row["run_id"],
                    "question_id": row["question_id"],
                    "sample_idx": int(row["sample_idx"]),
                    "answer_token_index": j,
                    "layer": i + 1,
                    "lens": lens.name,
                    "gen_token_id": gen[j],
                    "final_top_token_id": int(final_top[t]),
                    **{k: v[t] for k, v in stats.items()},
                }
            )
    return rows


def model_output_check(lm, lens, row: dict, span: AnswerSpan) -> dict:
    """Compare the lens at the last layer with the model's own logits at the same positions."""
    import torch

    prompt, gen = _ids(row["prompt_token_ids"]), _ids(row["gen_token_ids"])
    P = len(prompt)
    positions = [P + j - 1 for j in range(span.answer_token_start, span.answer_token_end)]
    acts = capture(lm.model, torch.tensor([prompt + gen], device=lm.model.device), positions)
    with torch.inference_mode():
        lens_logits = lens.logits(acts["resid"][-1], len(acts["resid"])).float()
    model_logits = acts["_logits"].float()
    gen_tokens = gen[span.answer_token_start : span.answer_token_end]
    logp = torch.log_softmax(model_logits, -1)
    gen_idx = torch.tensor(gen_tokens, device=logp.device).unsqueeze(-1)
    return {
        "max_abs_logit_diff": float((lens_logits - model_logits).abs().max()),
        "lens_top": lens_logits.argmax(-1).tolist(),
        "model_top": model_logits.argmax(-1).tolist(),
        "gen_tokens": gen_tokens,
        # log p(top) - log p(generated) in a single forward pass. 0 when they agree.
        "top_minus_gen_logprob": (logp.max(-1).values - logp.gather(-1, gen_idx).squeeze(-1)).tolist(),
    }
