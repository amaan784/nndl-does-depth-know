"""a scripted generate_fn for the runner, shared by the handoff and feature tests

moved from tests/test_handoff.py so other test modules need not import a test module
"""

import torch

from ddk.prompting import render_prompt


def scripted_generate(texts_by_question):
    """generate_fn returning chosen outputs, with log probs from the model itself."""

    def fn(lm, questions, decoding):
        tok, model = lm.tokenizer, lm.model
        outs = []
        for q in questions:
            prompt = render_prompt(tok, q)
            p_ids = tok(prompt, add_special_tokens=False).input_ids
            samples = []
            for s, text in enumerate(texts_by_question[q][: decoding.num_samples]):
                g_ids = tok(text, add_special_tokens=False).input_ids if text else []
                # an empty answer is a bare end of turn
                ids = g_ids or [tok.eos_token_id]
                with torch.no_grad():
                    logits = model(torch.tensor([p_ids + ids])).logits[0, len(p_ids) - 1 : -1].float()
                lp = torch.log_softmax(logits, -1)[torch.arange(len(ids)), torch.tensor(ids)].tolist()
                samples.append({"sample_idx": s, "prompt": prompt, "prompt_token_ids": p_ids, "gen_token_ids": ids,
                                "raw_output": text, "token_logprobs": lp, "raw_top_token_ids": ids, "stopped_by": "eos"})
            outs.append(samples)
        return outs

    return fn
