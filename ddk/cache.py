"""Per-layer cache for each answer token.

For generated token j (0-based within gen_token_ids), the prediction comes from the
hidden state at absolute position P + j - 1, where P is the prompt length. The last
prompt position predicts the first generated token. Getting this wrong by one would
shift every trajectory, so tests compare the cached final layer with the model output.

Three views per layer, each summarized by the entropy of its decoded distribution:
  resid: residual stream after the decoder layer, decoded with the run's lens
         (logit or tuned). This is the trajectory view.
  attn:  the attention block's output (its write into the residual stream)
  mlp:   the MLP block's output (its write into the residual stream)

attn and mlp are always decoded with the logit lens (final norm and unembedding).
A tuned-lens translator is trained on the residual stream, so applying it to a block
output would be off-distribution. Because the final RMSNorm is scale-invariant, the
attn and mlp entropies describe the direction a block writes in, not how much it
contributes. They are not entropies of attention weights.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from ddk.grading import normalize
from ddk.lens import LogitLens, decoder_layers

VIEWS = ("resid", "attn", "mlp")
_WORD = re.compile(r"\S+")
_ALNUM = re.compile(r"\w", re.UNICODE)


def _ids(x) -> list[int]:
    """Token IDs as Python ints (rows read from parquet hold numpy arrays)."""
    return [int(t) for t in x]


# --- token and character alignment -------------------------------------------

def token_char_offsets(tokenizer, ids: list[int]) -> list[tuple[int, int]]:
    """Character span of each generated token inside decode(ids), by cumulative decoding.

    A token that only completes a multibyte character started by an earlier token gets a
    zero-width span (a, a).
    """
    offsets, prev = [], 0
    for k in range(1, len(ids) + 1):
        cur = len(tokenizer.decode(ids[:k], skip_special_tokens=True))
        cur = max(cur, prev)  # a partial multibyte char can decode shorter, never go backwards
        offsets.append((prev, cur))
        prev = cur
    return offsets


def answer_token_span(offsets: list[tuple[int, int]], char_start: int, char_end: int) -> tuple[int, int]:
    """[start, end) token indices covering the answer's character span. (0, 0) if empty.

    A token is in the span if it overlaps the answer characters, or if it is zero-width
    and sits inside or at the end of the span (it completes a multibyte character).
    """
    if char_end <= char_start:
        return 0, 0
    hits = [
        k for k, (a, b) in enumerate(offsets)
        if (a < char_end and b > char_start) or (a == b and char_start < a <= char_end)
    ]
    return (hits[0], hits[-1] + 1) if hits else (0, 0)


def first_content_char(text: str, char_start: int, char_end: int) -> int | None:
    """Index of the first letter or digit of the first answer word that survives normalization.

    Words are whitespace-separated, so "The" in "The Beatles" is skipped but the "An" in
    "Annie" is not, however the tokenizer splits them.
    """
    for m in _WORD.finditer(text, char_start, char_end):
        if normalize(m.group()):
            inner = _ALNUM.search(text, m.start(), m.end())
            return inner.start() if inner else m.start()
    return None


def token_at_char(offsets: list[tuple[int, int]], c: int) -> int | None:
    for k, (a, b) in enumerate(offsets):
        if a <= c < b:
            return k
    return None


# --- activation capture --------------------------------------------------------

def _first(out):
    return out[0] if isinstance(out, tuple) else out


def capture(model, input_ids, positions: list[int]) -> dict[str, list]:
    """One forward pass. Returns view -> list over layers of [len(positions), d] tensors,
    plus "_logits": the model's output logits at those positions."""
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
    cs, ce = int(row["answer_char_start"]), int(row["answer_char_end"])
    start, end = answer_token_span(offsets, cs, ce)
    if end <= start:
        return AnswerSpan(start, end, None, None, "empty_answer")
    lps = [float(x) for x in row["token_logprobs"]][start:end]
    text = tokenizer.decode(ids, skip_special_tokens=True)
    c = first_content_char(text, cs, ce)
    first = token_at_char(offsets, c) if c is not None else None
    status = "ok" if first is not None else "no_content_token"
    return AnswerSpan(start, end, first, float(sum(lps) / len(lps)), status)


def _entropy(logp):
    return -(logp.exp() * logp).sum(-1)


@dataclass
class CacheResult:
    rows: list[dict]
    max_abs_logit_diff: float  # last-layer lens vs model output logits
    model_top: list[int]  # single-pass argmax at each answer position
    gen_tokens: list[int]
    top_minus_gen_logprob: list[float]  # log p(top) - log p(generated), 0 when they agree (greedy)
    gen_logprob_diff: list[float]  # |single-pass log p(generated) - log prob recorded at generation|


def cache_answer(lm, lens, row: dict, span: AnswerSpan, component_lens=None) -> CacheResult:
    """token_layers rows for every answer token of one answer row, plus an alignment check."""
    import torch

    if span.trace_status == "empty_answer":
        return CacheResult([], 0.0, [], [], [], [])
    component_lens = component_lens or LogitLens(lm.model)
    prompt = _ids(row["prompt_token_ids"])
    gen = _ids(row["gen_token_ids"])
    P = len(prompt)
    tokens = list(range(span.answer_token_start, span.answer_token_end))
    positions = [P + j - 1 for j in tokens]
    input_ids = torch.tensor([prompt + gen], device=lm.model.device)
    acts = capture(lm.model, input_ids, positions)
    dev = input_ids.device
    gen_tok = torch.tensor([gen[j] for j in tokens], device=dev)
    ar = torch.arange(len(tokens), device=dev)
    n_layers = len(acts["resid"])

    with torch.inference_mode():
        model_logits = acts["_logits"].float()
        model_logp = torch.log_softmax(model_logits, -1)
        final_lens_logits = lens.logits(acts["resid"][-1], n_layers).float()
        final_top = final_lens_logits.argmax(-1)
        max_diff = float((final_lens_logits - model_logits).abs().max())
        model_top = model_logits.argmax(-1).tolist()
        gap = (model_logp.max(-1).values - model_logp[ar, gen_tok]).tolist()
        recorded = torch.tensor([float(row["token_logprobs"][j]) for j in tokens], device=dev)
        gen_diff = (model_logp[ar, gen_tok] - recorded).abs().tolist()
        del final_lens_logits, model_logits, model_logp

        per_layer = []
        for i in range(n_layers):  # one layer at a time keeps memory to a few vocab-sized tensors
            lp = torch.log_softmax(lens.logits(acts["resid"][i], i + 1).float(), -1)
            top = lp.argmax(-1)
            stats = {
                "top_token_id": top.tolist(),
                "p_top": lp[ar, top].exp().tolist(),
                "p_final_token": lp[ar, final_top].exp().tolist(),
                "p_gen_token": lp[ar, gen_tok].exp().tolist(),
                "entropy_resid": _entropy(lp).tolist(),
            }
            del lp
            for v in ("attn", "mlp"):
                lpv = torch.log_softmax(component_lens.logits(acts[v][i], i + 1).float(), -1)
                stats[f"entropy_{v}"] = _entropy(lpv).tolist()
                del lpv
            per_layer.append(stats)

    rows = []
    for i, stats in enumerate(per_layer):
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
    return CacheResult(rows, max_diff, model_top, [gen[j] for j in tokens], gap, gen_diff)
