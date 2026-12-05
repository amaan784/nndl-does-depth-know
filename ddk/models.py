"""Model and tokenizer loading with pinned, recorded revisions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ddk.config import ModelConfig
from ddk.device import check_precision, resolve_device, torch_dtype


@dataclass
class LoadedModel:
    model: Any
    tokenizer: Any
    name: str
    revision: str  # resolved commit hash, used for both model and tokenizer
    precision: str
    device: str
    dtype: str
    num_layers: int
    hub_generation_config: dict  # the model's published defaults, replaced at load time


def clean_generation_config(hub_config, tokenizer):
    """A generation config with only special-token IDs from the hub.

    Hub defaults such as Qwen2.5's repetition_penalty 1.1, top_k 20, top_p 0.8 and
    temperature 0.7 would otherwise leak into generate(), so "greedy" would not be
    argmax and the two models would be decoded under different rules.
    """
    from transformers import GenerationConfig

    pad = hub_config.pad_token_id if hub_config.pad_token_id is not None else tokenizer.pad_token_id
    return GenerationConfig(
        eos_token_id=hub_config.eos_token_id,
        bos_token_id=hub_config.bos_token_id,
        pad_token_id=pad,
    )


def resolve_revision(name: str, revision: str) -> str:
    """Branch or tag to commit hash, so a run records exactly which weights it used."""
    if len(revision) == 40 and all(c in "0123456789abcdef" for c in revision):
        return revision
    from huggingface_hub import HfApi

    return HfApi().model_info(name, revision=revision).sha


def quantization_config(precision: str):
    if precision not in ("int8", "int4"):
        return None
    import torch
    from transformers import BitsAndBytesConfig

    if precision == "int8":
        return BitsAndBytesConfig(load_in_8bit=True)
    return BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)


def load_tokenizer(name: str, revision: str):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name, revision=revision)
    tok.padding_side = "left"  # decoder-only batched generation
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_model(cfg: ModelConfig, device: str = "auto") -> LoadedModel:
    from transformers import AutoModelForCausalLM

    device = resolve_device(device)
    check_precision(cfg.precision, device)
    dtype = torch_dtype(cfg.precision, device)
    revision = resolve_revision(cfg.name, cfg.revision)
    tok = load_tokenizer(cfg.name, revision)

    quant = quantization_config(cfg.precision)
    kwargs = {"revision": revision, "dtype": dtype}
    if quant is not None:
        kwargs.update(quantization_config=quant, device_map={"": 0})
    model = AutoModelForCausalLM.from_pretrained(cfg.name, **kwargs)
    if quant is None:
        model = model.to(device)
    model.eval()
    hub_gen = model.generation_config.to_diff_dict()
    model.generation_config = clean_generation_config(model.generation_config, tok)
    return LoadedModel(
        model=model,
        tokenizer=tok,
        name=cfg.name,
        revision=revision,
        precision=cfg.precision,
        device=device,
        dtype=str(dtype).replace("torch.", ""),
        num_layers=model.config.num_hidden_layers,
        hub_generation_config=hub_gen,
    )
