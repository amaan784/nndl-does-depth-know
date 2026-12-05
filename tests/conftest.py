"""Tiny local models for fast tests: a byte-level tokenizer and random Llama / Qwen2 models.

No downloads. Lets fast tests run the real generate, cache and lens code paths.
"""

from types import SimpleNamespace

import pytest

CHAT_TEMPLATE = (
    "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)


def make_tokenizer(pad_equals_eos: bool):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    alphabet = pre_tokenizers.ByteLevel.alphabet()
    vocab = {ch: i for i, ch in enumerate(sorted(alphabet))}
    tk = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    tk.decoder = decoders.ByteLevel()
    specials = ["<|eos|>", "<|im_start|>", "<|im_end|>"] + ([] if pad_equals_eos else ["<|pad|>"])
    tk.add_special_tokens(specials)
    tok = PreTrainedTokenizerFast(
        tokenizer_object=tk,
        eos_token="<|eos|>",
        pad_token="<|eos|>" if pad_equals_eos else "<|pad|>",
        chat_template=CHAT_TEMPLATE,
    )
    tok.padding_side = "left"
    return tok


def make_lm(arch: str = "llama", pad_equals_eos: bool = True, seed: int = 0):
    import torch
    from transformers import GenerationConfig, LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(seed)
    tok = make_tokenizer(pad_equals_eos)
    common = dict(
        vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=3,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=1024,
        eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id, bos_token_id=None,
    )
    cfg_cls, model_cls = (LlamaConfig, LlamaForCausalLM) if arch == "llama" else (Qwen2Config, Qwen2ForCausalLM)
    model = model_cls(cfg_cls(**common)).eval()
    model.generation_config = GenerationConfig(eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
    return SimpleNamespace(
        model=model, tokenizer=tok, name=f"tiny-{arch}", revision="0" * 40, precision="fp32",
        device="cpu", dtype="float32", num_layers=3, hub_generation_config={},
    )


@pytest.fixture(params=[("llama", True), ("qwen2", False)], ids=["llama-pad=eos", "qwen2-pad!=eos"])
def tiny_lm(request):
    arch, pad_eq = request.param
    return make_lm(arch, pad_eq)
