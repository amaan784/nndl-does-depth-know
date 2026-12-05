from pathlib import Path

import pytest

from ddk.config import load_config, save_config

CONFIGS = sorted(Path(__file__).resolve().parents[1].joinpath("configs").glob("*.yaml"))


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.name)
def test_shipped_configs_load(path):
    cfg = load_config(path)
    assert cfg.run_id
    assert cfg.model.name


def test_roundtrip(tmp_path):
    cfg = load_config(CONFIGS[0])
    out = tmp_path / "run_config.yaml"
    save_config(cfg, out)
    assert load_config(out) == cfg


def _write(tmp_path, text):
    p = tmp_path / "c.yaml"
    p.write_text(text)
    return p


def test_unknown_key_rejected(tmp_path):
    with pytest.raises(ValueError, match="Unknown"):
        load_config(_write(tmp_path, "run_id: x\nmodel: {name: m}\ntypo: 1\n"))


def test_bad_precision_rejected(tmp_path):
    with pytest.raises(ValueError, match="precision"):
        load_config(_write(tmp_path, "run_id: x\nmodel: {name: m, precision: int3}\n"))


def test_multi_sample_needs_sampling(tmp_path):
    with pytest.raises(ValueError, match="do_sample"):
        load_config(_write(tmp_path, "run_id: x\nmodel: {name: m}\ndecoding: {num_samples: 10}\n"))
