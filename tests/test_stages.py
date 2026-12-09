"""the stage plan modal_app.py runs: commands, run ids, the freeze gate and the lane runner"""

import importlib.util
from pathlib import Path

import pytest

from ddk import stages
from ddk.config import load_config

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def run_script():
    spec = importlib.util.spec_from_file_location("run_script", ROOT / "scripts" / "run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("config", ["qwen_fp16_pilot", "smollm2_fp16_test", "qwen_sample10_test"])
@pytest.mark.parametrize("tuned,limit,no_cache", [(False, None, False), (True, None, False), (False, 500, True),
                                                  (True, 10, False), (True, 500, True)])
def test_run_ids_match_the_run_script(run_script, config, tuned, limit, no_cache):
    base = load_config(ROOT / "configs" / f"{config}.yaml").run_id
    lens = "some/lens" if tuned else None
    assert stages.run_id(config, tuned, limit, no_cache) == run_script.run_id_for(base, limit, lens, no_cache)


def test_model_keys_are_the_run_id_prefixes():
    for model in stages.MODELS:
        for split in ("pilot", "fit", "val", "test"):
            config = load_config(ROOT / "configs" / f"{model.config}_fp16_{split}.yaml")
            assert config.run_id == f"{model.key}_fp16_{split}"
    with pytest.raises(ValueError, match="no model"):
        stages.model_for("llama_fp16_fit")
