"""the stage plan modal_app.py runs: commands, run ids, the freeze gate and the lane runner"""

import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from ddk import stages
from ddk.config import load_config

ROOT = Path(__file__).resolve().parents[1]
# a run or features folder of the test split, with or without a limit or the tuned lens
TEST_RUN = re.compile(r"_test(_first\d+)?(_tuned)?(/|$)")


def quiet(message):
    pass


def all_steps():
    found = []
    for stage in stages.build_stages():
        for lane in stage.lanes:
            for step in lane:
                found.append((stage, step))
    return found


def value_after(step, flag):
    return step.argv[step.argv.index(flag) + 1]


def touches_test_split(step):
    for arg in step.argv:
        if arg.startswith("configs/") and load_config(ROOT / arg).data.split == "test":
            return True
        if TEST_RUN.search(arg):
            return True
    return False


def written_by(step):
    """the folders and files a step writes"""
    written = []
    for flag in ("--out-dir", "--out"):
        if flag in step.argv:
            written.append(value_after(step, flag))
    if step.argv[0] == "scripts/run.py":
        config = Path(value_after(step, "--config")).stem
        limit = int(value_after(step, "--limit")) if "--limit" in step.argv else None
        run = stages.run_id(config, "--lens" in step.argv, limit, "--no-cache" in step.argv)
        written.append(f"{value_after(step, '--output-dir')}/{run}")
    return written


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


def test_every_step_names_a_real_script_its_flags_and_configs():
    for stage, step in all_steps():
        if step.argv[0] == "-m":
            assert step.argv[1] == "pytest"
            continue
        script = ROOT / step.argv[0]
        assert script.exists(), step.argv[0]
        text = script.read_text(encoding="utf-8")
        for arg in step.argv[1:]:
            if arg.startswith("--"):
                assert f'"{arg}"' in text, (step.argv[0], arg)
            if arg.startswith("configs/") or arg.startswith("tests/"):
                assert (ROOT / arg).exists(), arg


def test_every_step_on_the_test_split_waits_for_both_freezes():
    count = 0
    for stage, step in all_steps():
        if touches_test_split(step):
            count += 1
            for path in stages.frozen_configs():
                assert path in step.requires, step.argv
    # heldout 5, precision 4, test features 4, semantic 1, main table 1, precision scores 7
    assert count == 22


def test_test_split_stages_come_after_the_freeze():
    names = []
    for stage in stages.build_stages():
        names.append(stage.name)
    for stage, step in all_steps():
        if touches_test_split(step):
            assert names.index(stage.name) > names.index("freeze"), stage.name


def test_freeze_reads_fit_and_val_tuned_features_and_runs_once():
    for model in stages.MODELS:
        step = stages.freeze_step(model)
        assert value_after(step, "--fit-dir").endswith(f"/{model.key}_fp16_fit_tuned")
        assert value_after(step, "--val-dir").endswith(f"/{model.key}_fp16_val_tuned")
        assert step.done_if == stages.frozen_config(model)
        assert not touches_test_split(step)


def test_lens_is_trained_once_and_tuned_runs_wait_for_it():
    tuned_runs = 0
    for stage, step in all_steps():
        if "--lens" in step.argv:
            tuned_runs += 1
            assert f"{value_after(step, '--lens')}/lens_meta.json" in step.requires
        if step.argv[0] == "scripts/train_lens.py":
            assert step.done_if == f"{value_after(step, '--out')}/lens_meta.json"
    # pilot 2, dev 4, modes 3, heldout 2, precision 2
    assert tuned_runs == 13


def test_tuned_features_read_entropy_from_the_matching_logit_run():
    pairs = 0
    for stage, step in all_steps():
        if "--entropy-run-dir" in step.argv:
            pairs += 1
            assert value_after(step, "--run-dir") == value_after(step, "--entropy-run-dir") + "_tuned"
            assert stages.manifest(Path(value_after(step, "--entropy-run-dir")).name) in step.requires
    # pilot gate 2, features 4, test features 2, precision scores 2
    assert pairs == 10


def test_lanes_of_a_stage_never_write_the_same_place():
    for stage in stages.build_stages():
        owner = {}
        for number, lane in enumerate(stage.lanes):
            for step in lane:
                for path in written_by(step):
                    assert owner.setdefault(path, number) == number, (stage.name, path)


def test_named_stages_come_back_once_in_plan_order():
    names = []
    for stage in stages.stages_named(" freeze,pilot,freeze "):
        names.append(stage.name)
    assert names == ["pilot", "freeze"]
    assert len(stages.stages_named("all")) == len(stages.build_stages())


@pytest.mark.parametrize("names", ["", " , ", "pilot,nope"])
def test_empty_or_unknown_stage_names_are_refused(names):
    with pytest.raises(ValueError):
        stages.stages_named(names)


def test_stage_plans_are_plain_data():
    for stage in stages.build_stages():
        plan = stage.as_dict()
        assert json.loads(json.dumps(plan)) == plan


def test_the_plan_printer_lists_commands_and_refuses_a_bad_name():
    shown = subprocess.run([sys.executable, "-m", "ddk.stages", "freeze"], cwd=ROOT, capture_output=True, text=True)
    assert shown.returncode == 0 and "scripts/select_detector.py" in shown.stdout
    refused = subprocess.run([sys.executable, "-m", "ddk.stages", "nope"], cwd=ROOT, capture_output=True, text=True)
    assert refused.returncode == 2 and "unknown stage nope" in refused.stderr
