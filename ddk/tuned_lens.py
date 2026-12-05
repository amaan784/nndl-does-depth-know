"""Tuned lens (Belrose et al., 2023): a learned affine translator per layer.

lens_l(h) = unembed(final_norm(h + W_l h + b_l)) for l < L, and the plain model head
for l = L, so the last layer still reproduces the model output exactly. Translators
start at identity (W = 0, b = 0), which is the logit lens, and are trained to minimize
KL(model final distribution || lens distribution) at every position.

Training text is the rendered chat prompt plus the reference answer for TriviaQA
*train* questions (the `lens` split), disjoint from the experimental questions.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn

from ddk.lens import LogitLens, _decoder, decoder_layers

LENS_FORMAT_VERSION = 1


class TunedLens(nn.Module):
    name = "tuned"

    def __init__(self, model, num_layers: int, d_model: int):
        super().__init__()
        self.num_layers = num_layers
        self.translators = nn.ModuleList(nn.Linear(d_model, d_model) for _ in range(num_layers - 1))
        for t in self.translators:
            nn.init.zeros_(t.weight)
            nn.init.zeros_(t.bias)
        # Frozen references to the model's own norm and head, not registered as parameters.
        self._base = LogitLens(model)

    def translate(self, h, layer: int):
        """Translated hidden state for `layer` in 1..L. Layer L is returned unchanged."""
        if not 1 <= layer <= self.num_layers:
            raise ValueError(f"layer {layer} outside 1..{self.num_layers}")
        if layer == self.num_layers:
            return h
        t = self.translators[layer - 1]
        return h + t(h.to(t.weight.dtype)).to(h.dtype)

    def logits(self, h, layer: int):
        return self._base.logits(self.translate(h, layer), layer)


# --- data -----------------------------------------------------------------------

def training_texts(records: list[dict], tokenizer) -> list[str]:
    """Rendered prompt followed by the reference answer, one string per question."""
    from ddk.prompting import render_prompt

    return [render_prompt(tokenizer, r["question"]) + r["aliases"][0] for r in records]


def split_holdout(records: list[dict], frac: float, seed: int) -> tuple[list[dict], list[dict]]:
    ids = sorted(r["question_id"] for r in records)
    rng = random.Random(seed)
    held = set(rng.sample(ids, max(1, int(len(ids) * frac))))
    return [r for r in records if r["question_id"] not in held], [r for r in records if r["question_id"] in held]


# --- training -------------------------------------------------------------------

@dataclass
class TrainConfig:
    epochs: int = 1
    batch_size: int = 8
    positions_per_batch: int = 256
    lr: float = 1e-3
    weight_decay: float = 0.0
    holdout_frac: float = 0.1
    seed: int = 0
    max_length: int = 256


def _hidden_and_target(model, enc):
    """Residual stream after every layer and the model's final log probs, for a batch."""
    layers = decoder_layers(model)
    store = [None] * len(layers)
    handles = [
        layer.register_forward_hook(lambda m, a, out, i=i: store.__setitem__(i, (out[0] if isinstance(out, tuple) else out).detach()))
        for i, layer in enumerate(layers)
    ]
    try:
        with torch.no_grad():
            logits = model(**enc, use_cache=False).logits
    finally:
        for h in handles:
            h.remove()
    return store, torch.log_softmax(logits.float(), -1)


def _sample_positions(mask, k: int, gen: torch.Generator):
    """(batch_idx, pos_idx) of up to k random non-pad positions."""
    b, p = mask.nonzero(as_tuple=True)
    if len(b) > k:
        keep = torch.randperm(len(b), generator=gen)[:k].to(b.device)
        b, p = b[keep], p[keep]
    return b, p


def _kl(target_logp, lens_logits):
    lens_logp = torch.log_softmax(lens_logits.float(), -1)
    return (target_logp.exp() * (target_logp - lens_logp)).sum(-1).mean()


def per_layer_kl(model, tokenizer, lens, texts: list[str], cfg: TrainConfig) -> list[float]:
    """Mean KL(final || lens) per layer over all non-pad positions of `texts`."""
    device = model.device
    sums = torch.zeros(lens.num_layers if hasattr(lens, "num_layers") else len(decoder_layers(model)))
    count = 0
    for i in range(0, len(texts), cfg.batch_size):
        enc = tokenizer(texts[i : i + cfg.batch_size], return_tensors="pt", padding=True,
                        truncation=True, max_length=cfg.max_length, add_special_tokens=False).to(device)
        hidden, target = _hidden_and_target(model, enc)
        mask = enc["attention_mask"].bool()
        tgt = target[mask]
        with torch.no_grad():
            for l in range(len(hidden)):
                sums[l] += _kl(tgt, lens.logits(hidden[l][mask], l + 1)).item() * len(tgt)
        count += len(tgt)
    return (sums / count).tolist()


def train_tuned_lens(model, tokenizer, train_texts: list[str], cfg: TrainConfig, log=print) -> TunedLens:
    torch.manual_seed(cfg.seed)
    L = len(decoder_layers(model))
    d = model.config.hidden_size
    lens = TunedLens(model, L, d).to(model.device)  # translators in float32
    for p in model.parameters():
        p.requires_grad_(False)
    opt = torch.optim.Adam(lens.translators.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    gen = torch.Generator().manual_seed(cfg.seed)
    order = list(range(len(train_texts)))
    rng = random.Random(cfg.seed)
    steps = cfg.epochs * math.ceil(len(order) / cfg.batch_size)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, steps // 10)) * max(0.0, 1 - s / steps))

    step = 0
    for epoch in range(cfg.epochs):
        rng.shuffle(order)
        for i in range(0, len(order), cfg.batch_size):
            batch = [train_texts[j] for j in order[i : i + cfg.batch_size]]
            enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=True,
                            max_length=cfg.max_length, add_special_tokens=False).to(model.device)
            hidden, target = _hidden_and_target(model, enc)
            b, p = _sample_positions(enc["attention_mask"].bool(), cfg.positions_per_batch, gen)
            tgt = target[b, p]
            opt.zero_grad(set_to_none=True)
            total = 0.0
            for l in range(L - 1):  # the last layer has no translator
                h = hidden[l][b, p].float()
                loss = _kl(tgt, _float_logits(lens, model, h, l + 1)) / (L - 1)
                loss.backward()  # per layer: translators are independent, so this keeps memory flat
                total += loss.item()
            opt.step()
            sched.step()
            step += 1
            if step % 20 == 0 or step == steps:
                log(f"epoch {epoch} step {step}/{steps} mean KL over layers {total:.4f}")
    return lens.eval()


def _float_logits(lens, model, h, layer):
    """Lens logits with norm and head in float32 for stable gradients."""
    t = lens.translators[layer - 1]
    x = h + t(h)
    norm = _decoder(model).norm
    var = x.pow(2).mean(-1, keepdim=True)
    eps = getattr(norm, "variance_epsilon", getattr(norm, "eps", 1e-6))
    x = x * torch.rsqrt(var + eps) * norm.weight.float()
    return x @ model.get_output_embeddings().weight.float().T


# --- save and load -------------------------------------------------------------

def ids_hash(ids: list[str]) -> str:
    return hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()


def save_lens(lens: TunedLens, path: str | Path, meta: dict) -> None:
    from safetensors.torch import save_file

    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu().contiguous() for k, v in lens.translators.state_dict().items()}
    save_file(state, path / "translators.safetensors")
    full = {"format_version": LENS_FORMAT_VERSION, "num_layers": lens.num_layers,
            "layer_order": "translators[i] maps the residual stream after decoder layer i+1", **meta}
    (path / "lens_meta.json").write_text(json.dumps(full, indent=2) + "\n")


def load_lens(path: str | Path, model, expected_name: str | None = None, expected_revision: str | None = None) -> TunedLens:
    from safetensors.torch import load_file

    path = Path(path)
    meta = json.loads((path / "lens_meta.json").read_text())
    if meta.get("format_version") != LENS_FORMAT_VERSION:
        raise ValueError(f"lens format {meta.get('format_version')} != {LENS_FORMAT_VERSION}")
    if expected_name and meta["model_name"] != expected_name:
        raise ValueError(f"lens trained for {meta['model_name']}, not {expected_name}")
    if expected_revision and meta["model_revision"] != expected_revision:
        raise ValueError(f"lens trained on revision {meta['model_revision']}, not {expected_revision}")
    L = len(decoder_layers(model))
    if meta["num_layers"] != L:
        raise ValueError(f"lens has {meta['num_layers']} layers, model has {L}")
    lens = TunedLens(model, L, model.config.hidden_size)
    lens.translators.load_state_dict(load_file(path / "translators.safetensors"))
    lens.meta = meta
    return lens.to(model.device).eval()


def train_meta(lm, train_ids: list[str], holdout_ids: list[str], cfg: TrainConfig,
               kl_logit: list[float], kl_tuned: list[float]) -> dict:
    return {
        "model_name": lm.name,
        "model_revision": lm.revision,
        "train_config": asdict(cfg),
        "train_ids_sha256": ids_hash(train_ids),
        "holdout_ids_sha256": ids_hash(holdout_ids),
        "n_train": len(train_ids),
        "n_holdout": len(holdout_ids),
        "holdout_kl_logit_lens": kl_logit,
        "holdout_kl_tuned_lens": kl_tuned,
    }
