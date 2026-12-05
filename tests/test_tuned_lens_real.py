"""Checks on trained lens checkpoints, if present in lens_checkpoints/. Slow: loads the real model."""

import json
from pathlib import Path

import pytest

pytestmark = pytest.mark.slow

ROOT = Path(__file__).resolve().parents[1] / "lens_checkpoints"
CHECKPOINTS = sorted(p for p in ROOT.glob("*") if (p / "lens_meta.json").exists()) if ROOT.exists() else []


@pytest.mark.skipif(not CHECKPOINTS, reason="no trained lens checkpoints")
@pytest.mark.parametrize("path", CHECKPOINTS, ids=lambda p: p.name)
def test_checkpoint_beats_logit_lens_and_reloads(path):
    from ddk.config import ModelConfig
    from ddk.models import load_model
    from ddk.tuned_lens import load_lens

    meta = json.loads((path / "lens_meta.json").read_text())
    kl_logit, kl_tuned = meta["holdout_kl_logit_lens"], meta["holdout_kl_tuned_lens"]
    assert all(b < a for a, b in zip(kl_logit[:-1], kl_tuned[:-1]))
    lm = load_model(ModelConfig(name=meta["model_name"], revision=meta["model_revision"], precision=meta["model_precision"]), "auto")
    lens = load_lens(path, lm.model, lm.name, lm.revision)
    assert len(lens.translators) == lm.num_layers - 1
    assert meta["passed"] and meta["train_config"]["prefix_len"] > 0
