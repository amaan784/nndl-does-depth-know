"""Handoff check on real run directories, if any exist locally (outputs/ or DDK_RUNS)."""

import os
from pathlib import Path

import pytest

from ddk.handoff import check_pair, check_run

ROOT = Path(os.environ.get("DDK_RUNS", Path(__file__).resolve().parents[1] / "outputs"))
RUNS = sorted(p.parent for p in ROOT.glob("*/token_layers.parquet") if (p.parent / "manifest.json").exists()) if ROOT.exists() else []


@pytest.mark.slow
@pytest.mark.skipif(not RUNS, reason="no finished run directories")
@pytest.mark.parametrize("run_dir", RUNS, ids=[p.name for p in RUNS])
def test_real_run_passes_handoff(run_dir):
    from ddk.models import load_tokenizer
    import json

    man = json.loads((run_dir / "manifest.json").read_text())
    report = check_run(run_dir, load_tokenizer(man["model_name"], man["tokenizer_revision"]))
    assert report["passed"], [c for c in report["checks"] if not c["passed"]]
    base = run_dir.parent / run_dir.name.removesuffix("_tuned")
    if run_dir.name.endswith("_tuned") and base.exists():
        assert check_pair(base, run_dir)["passed"]
