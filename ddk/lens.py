"""Lenses: map a hidden vector at some layer to next-token logits.

LogitLens applies the model's own final norm and unembedding. The tuned lens (PR 7)
adds a learned per-layer affine map before the same norm and unembedding.

Layer numbering: layer l in 1..L is the residual stream after decoder layer l.
Layer L through the lens reproduces the model's output logits exactly.
"""

from __future__ import annotations


def _decoder(model):
    return model.model if hasattr(model, "model") else model.base_model


def decoder_layers(model):
    return _decoder(model).layers


class LogitLens:
    name = "logit"

    def __init__(self, model):
        self.norm = _decoder(model).norm
        self.head = model.get_output_embeddings()

    def logits(self, h, layer: int):
        """h: [..., d] hidden vectors from `layer`. Returns [..., vocab] logits."""
        return self.head(self.norm(h))
