"""The Colab notebook, the run configs it uses, and run.py argument checks."""

import dataclasses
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


def test_every_val_config_has_a_test_twin():
    val_configs = sorted((ROOT / "configs").glob("*_val.yaml"))
    assert len(val_configs) == 5
    for path in val_configs:
        twin = path.with_name(path.name.replace("_val.yaml", "_test.yaml"))
        assert twin.exists(), twin.name


@pytest.mark.parametrize("name", ["qwen_fp16", "smollm2_fp16", "qwen_sample10", "qwen_int8", "qwen_int4"])
def test_test_config_differs_from_val_only_in_split_and_run_id(name):
    val = load_config(ROOT / "configs" / f"{name}_val.yaml")
    test = load_config(ROOT / "configs" / f"{name}_test.yaml")
    assert test.data.split == "test"
    assert test.run_id == val.run_id.replace("_val", "_test")
    # put the val split and run id back and the two configs must be equal
    back = dataclasses.replace(test, run_id=val.run_id, data=dataclasses.replace(test.data, split="val"))
    assert back == val


@pytest.mark.parametrize("limit", ["0", "-3"])
def test_run_script_rejects_non_positive_limit(limit):
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "run.py"), "--config", "configs/qwen_fp16_pilot.yaml",
                        "--limit", limit], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 2 and "--limit must be at least 1" in r.stderr


def _run_script():
    import importlib.util

    spec = importlib.util.spec_from_file_location("run_script", ROOT / "scripts" / "run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_run_ids_keep_limited_and_tuned_runs_apart():
    f = _run_script().run_id_for
    assert f("r", None, None, False) == "r"
    assert f("r", 10, None, False) == "r_first10"
    assert f("r", None, "lens/q", False) == "r_tuned"
    assert f("r", 10, "lens/q", False) == "r_first10_tuned"
    assert f("r", None, "lens/q", True) == "r"  # no cache, so no lens is used
    assert "lens_args" in _code()  # the notebook runs logit then tuned, into separate directories


@pytest.mark.parametrize("lens", [None, "lens/q"])
def test_limit_slices_records_with_or_without_lens(monkeypatch, tmp_path, lens):
    """main() passes exactly the first N records to the runner, whatever the lens flag."""
    mod = _run_script()
    seen = {}
    records = [{"question_id": f"q{i}", "question": "?", "aliases": ["a"]} for i in range(20)]
    monkeypatch.setattr(mod, "load_records", lambda split, f: records)
    monkeypatch.setattr(mod, "load_model", lambda m, d: type("LM", (), {"model": None, "name": "n", "revision": "r" * 8, "device": "cpu", "dtype": "f", "precision": "fp16"})())
    monkeypatch.setattr(mod, "LogitLens", lambda m: type("L", (), {"name": "logit"})())
    monkeypatch.setitem(sys.modules, "ddk.tuned_lens", type(sys)("ddk.tuned_lens"))
    sys.modules["ddk.tuned_lens"].load_lens = lambda *a: type("L", (), {"name": "tuned"})()

    def fake_run(cfg, lm, recs, lens=None, do_cache=True):
        seen.update(run_id=cfg.run_id, n=len(recs))
        return {}

    monkeypatch.setattr(mod, "run", fake_run)
    argv = ["run.py", "--config", str(ROOT / "configs" / "qwen_fp16_pilot.yaml"), "--limit", "5", "--output-dir", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", argv + (["--lens", lens] if lens else []))
    mod.main()
    assert seen["n"] == 5
    assert seen["run_id"] == "qwen25-1.5b_fp16_pilot_first5" + ("_tuned" if lens else "")


def test_notebook_shell_lines_expand_in_ipython():
    """IPython expands {name} in ! lines, but leaves the whole line unexpanded if any {...} is
    not valid Python (for example a shell ${VAR[0]}). Then {OUT} reaches the script literally."""
    for line in _code().splitlines():
        line = line.strip()
        if not line.startswith("!"):
            continue
        assert "${" not in line and "$(" not in line, line
        for expr in re.findall(r"\{([^{}]*)\}", line):
            assert re.fullmatch(r"[A-Za-z_]\w*", expr), f"{expr!r} in {line}"
