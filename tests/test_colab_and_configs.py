"""The Colab notebook, the run configs it uses, and run.py argument checks."""

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from ddk.config import load_config

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks" / "colab.ipynb"


def _code():
    nb = json.loads(NB.read_text())
    return "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")


def test_notebook_has_no_outputs_and_references_real_files():
    nb = json.loads(NB.read_text())
    assert all(not c.get("outputs") for c in nb["cells"] if c["cell_type"] == "code")
    code = _code()
    # The lens cells come with the tuned lens PR. Until it is merged, its script may be absent.
    pending = set() if (ROOT / "ddk" / "tuned_lens.py").exists() else {"scripts/train_lens.py"}
    for path in set(re.findall(r"(?:configs|scripts)/[\w.]+\.(?:yaml|py)", code)) - pending:
        assert (ROOT / path).exists(), path
    assert "requirements-cuda.txt" in code and "drive.mount" in code


def test_notebook_flags_exist_in_run_script():
    help_text = (ROOT / "scripts" / "run.py").read_text()
    for flag in set(re.findall(r"scripts/run\.py[^\n]*", _code())):
        for f in re.findall(r"--[\w-]+", flag):
            assert f'"{f}"' in help_text, f


@pytest.mark.parametrize("model", ["qwen", "smollm2"])
def test_fit_and_val_configs_match_the_pilot(model):
    pilot = load_config(ROOT / "configs" / f"{model}_fp16_pilot.yaml")
    for split in ("fit", "val"):
        cfg = load_config(ROOT / "configs" / f"{model}_fp16_{split}.yaml")
        assert cfg.data.split == split and cfg.run_id.endswith(f"_fp16_{split}")
        assert cfg.model == pilot.model and cfg.decoding == pilot.decoding and cfg.seed == pilot.seed
        assert cfg.batch_size == pilot.batch_size  # fp16 outputs depend on batch composition


@pytest.mark.parametrize("limit", ["0", "-3"])
def test_run_script_rejects_non_positive_limit(limit):
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "run.py"), "--config", "configs/qwen_fp16_pilot.yaml",
                        "--limit", limit], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 2 and "--limit must be at least 1" in r.stderr
