"""the stage plan modal_app.py runs: commands, run ids, the freeze gate and the lane runner"""

import dataclasses
import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from ddk import stages
from ddk.config import load_config
from ddk.data import nq_open
from ddk.stages import Step

ROOT = Path(__file__).resolve().parents[1]
# a run or features folder of either test set, with or without a limit or the tuned lens
TEST_RUN = re.compile(r"_(test|nq)(_first\d+)?(_tuned)?(/|$)")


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
    # runs and handoff checks: heldout 5 and 3, precision 4 and 2
    # then test features 4, semantic 1, main table 1, precision scores 7
    # then natural questions: runs 4, handoff checks 2, features 4, table 1
    assert count == 38


def test_every_test_run_is_handoff_checked_in_its_own_lane():
    for stage in stages.stages_named("heldout,precision"):
        for lane in stage.lanes:
            made = []
            for step in lane[:-1]:
                made.extend(written_by(step))
            check = lane[-1]
            checked = []
            for index, arg in enumerate(check.argv):
                if arg == "--run-dir":
                    checked.append(check.argv[index + 1])
            assert check.argv[0] == "scripts/check_handoff.py" and "--recompute" in check.argv
            assert checked == made and len(made) > 0, stage.name
            for run_dir in made:
                assert f"{run_dir}/manifest.json" in check.requires


def test_transfer_runs_are_checked_before_their_features_are_read():
    runs, checks, features, tables = stages.stages_named("transfer,transfer-check,transfer-features,transfer-table")
    made = []
    for lane in runs.lanes:
        # the four runs go side by side
        assert len(lane) == 1
        made.extend(written_by(lane[0]))
    checked = []
    for lane in checks.lanes:
        for index, arg in enumerate(lane[0].argv):
            if arg == "--run-dir":
                checked.append(lane[0].argv[index + 1])
        assert "--recompute" in lane[0].argv
    assert checked == made and len(made) == 4
    table, comparison = tables.lanes[0]
    assert value_after(table, "--splits") == "data/nq_open.csv" and (ROOT / "data" / "nq_open.csv").exists()
    # the natural questions table never replaces the main table
    assert value_after(table, "--out-dir") == value_after(comparison, "--nq") == "/vol/transfer/nq_open"
    assert value_after(comparison, "--trivia") == stages.MAIN_TABLE != value_after(comparison, "--out-dir")
    assert f"{stages.MAIN_TABLE}/main_table_meta.json" in comparison.requires


def test_transfer_configs_change_only_the_questions():
    for model in stages.MODELS:
        trivia = load_config(ROOT / "configs" / f"{model.config}_fp16_test.yaml")
        transfer = load_config(ROOT / "configs" / f"{stages.transfer_config(model)}.yaml")
        assert transfer.run_id == f"{model.key}_fp16_nq"
        assert (transfer.data.dataset, transfer.data.split) == (nq_open.DATASET, "test")
        # put the triviaqa questions and run id back and the two configs must be equal
        assert dataclasses.replace(transfer, run_id=trivia.run_id, data=trivia.data) == trivia


def test_gpu_check_finds_the_qwen_lens_where_the_gpu_test_looks():
    step = stages.stages_named("gpu-check")[0].lanes[0][0]
    lens_root = dict(step.env)["DDK_LENS_DIR"]
    # tests/test_modes_gpu.py adds the qwen folder to its lens dir
    assert '/ "qwen25-1.5b"' in (ROOT / "tests" / "test_modes_gpu.py").read_text(encoding="utf-8")
    assert f"{lens_root}/qwen25-1.5b/lens_meta.json" == stages.lens_meta(stages.QWEN)
    assert stages.lens_meta(stages.QWEN) in step.requires


def test_done_markers_are_the_files_their_scripts_write_last():
    audit = stages.stages_named("audit")[0].lanes[0][0]
    semantic = stages.stages_named("semantic")[0].lanes[0][0]
    assert audit.done_if == "/vol/audit/audit_sample.json"
    assert semantic.done_if == "/vol/semantic/qwen25-1.5b/semantic_entropy_meta.json"
    audit_script = (ROOT / "scripts" / "audit.py").read_text(encoding="utf-8")
    assert audit_script.index("df.to_csv(out") < audit_script.index("meta_path(out).write_text")
    semantic_code = (ROOT / "ddk" / "semantic_entropy.py").read_text(encoding="utf-8")
    parquet = semantic_code.index('out / "semantic_entropy.parquet"')
    assert parquet < semantic_code.index('out / "semantic_entropy_meta.json"')


def test_each_sampled_run_has_its_own_lane_and_quantized_runs_share_one():
    modes = stages.stages_named("modes")[0]
    sizes = []
    for lane in modes.lanes:
        sizes.append(len(lane))
    # six 10-sample runs alone, then the 8-bit and the 4-bit lanes of three runs each
    assert sizes == [1, 1, 1, 1, 1, 1, 3, 3]
    for lane in modes.lanes[:6]:
        assert "qwen_sample10_" in value_after(lane[0], "--config")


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
    # pilot 2, dev 4, modes 3, heldout 2, precision 2, transfer 2
    assert tuned_runs == 15


def test_tuned_features_read_entropy_from_the_matching_logit_run():
    pairs = 0
    for stage, step in all_steps():
        if "--entropy-run-dir" in step.argv:
            pairs += 1
            assert value_after(step, "--run-dir") == value_after(step, "--entropy-run-dir") + "_tuned"
            assert stages.manifest(Path(value_after(step, "--entropy-run-dir")).name) in step.requires
    # pilot gate 2, features 4, test features 2, precision scores 2, transfer features 2
    assert pairs == 12


def test_lanes_of_a_stage_never_write_the_same_place():
    for stage in stages.build_stages():
        owner = {}
        for number, lane in enumerate(stage.lanes):
            for step in lane:
                for path in written_by(step):
                    assert owner.setdefault(path, number) == number, (stage.name, path)


def test_only_semantic_entropy_and_the_slow_tests_go_online():
    for stage, step in all_steps():
        online = ("HF_HUB_OFFLINE", "0") in step.env
        assert online == (step.argv[0] == "scripts/semantic_entropy.py" or stage.name == "slow-check"), step.argv


def test_the_test_stages_run_different_tests():
    # the fast suite is pytest's default here, so the other two must name their marker
    markers = {}
    for name in ("check", "slow-check", "gpu-check"):
        argv = stages.stages_named(name)[0].lanes[0][0].argv
        marker = None
        # the first -m runs pytest itself, a later one picks the tests
        if "-m" in argv[2:]:
            marker = argv[argv.index("-m", 2) + 1]
        markers[name] = marker
    assert markers == {"check": None, "slow-check": "slow", "gpu-check": "gpu"}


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


class FakeProcess:
    """a process that times out `waits` times before it exits with `code`"""

    def __init__(self, code, waits):
        self.code = code
        self.waits = waits

    def wait(self, timeout):
        if self.waits:
            self.waits -= 1
            raise subprocess.TimeoutExpired("python", timeout)
        return self.code


class StuckProcess:
    """a process that never exits on its own, until it is terminated"""

    def __init__(self):
        self.terminated = False

    def wait(self, timeout=None):
        if self.terminated:
            return -15
        raise subprocess.TimeoutExpired("python", timeout)

    def terminate(self):
        self.terminated = True


def test_run_lane_stops_its_step_when_a_save_fails(tmp_path):
    process = StuckProcess()

    def failing_save():
        raise ConnectionError("Deadline exceeded")

    steps = [Step(("scripts/run.py",)).as_dict()]
    with pytest.raises(ConnectionError):
        stages.run_lane(steps, str(tmp_path), failing_save, popen=lambda argv, cwd, env: process, log=quiet)
    # a retried lane must not meet this step still writing
    assert process.terminated


def fake_popen(outcomes, calls):
    def popen(argv, cwd, env):
        calls.append({"argv": argv, "cwd": cwd, "env": env})
        code, waits = outcomes.pop(0)
        return FakeProcess(code, waits)

    return popen


def test_run_lane_saves_while_a_step_runs_and_after_each_step(tmp_path):
    saves = []
    calls = []
    steps = [Step(("scripts/a.py", "--x", "1"), env=(("DDK_LENS_DIR", "/vol/lens/q"),)).as_dict(),
             Step(("scripts/b.py",)).as_dict()]
    results = stages.run_lane(steps, str(tmp_path), lambda: saves.append(1), popen=fake_popen([(0, 2), (0, 0)], calls),
                              log=quiet)
    statuses = []
    for result in results:
        statuses.append(result["status"])
    assert statuses == ["ok", "ok"] and stages.lane_passed(steps, results)
    # two saves while the first step runs, then one after each step
    assert len(saves) == 4
    assert calls[0]["argv"] == [sys.executable, "scripts/a.py", "--x", "1"] and calls[0]["cwd"] == str(tmp_path)
    assert calls[0]["env"]["DDK_LENS_DIR"] == "/vol/lens/q" and calls[0]["env"]["PYTHONPATH"] == str(tmp_path)
    # a step's env does not leak into the next step
    assert calls[1]["env"].get("DDK_LENS_DIR") == os.environ.get("DDK_LENS_DIR")


def test_run_lane_skips_done_steps_and_stops_at_a_missing_input(tmp_path):
    done = tmp_path / "lens_meta.json"
    done.write_text("{}")
    frozen = tmp_path / "frozen_config.yaml"
    calls = []
    steps = [Step(("scripts/train_lens.py",), done_if=str(done)).as_dict(),
             Step(("scripts/run.py",), requires=(str(done), str(frozen))).as_dict(),
             Step(("scripts/never.py",)).as_dict()]
    results = stages.run_lane(steps, str(tmp_path), lambda: None, popen=fake_popen([], calls), log=quiet)
    assert results[0]["status"] == "skipped"
    assert results[1]["status"] == "missing" and results[1]["missing"] == [str(frozen)]
    assert len(results) == 2 and calls == []
    assert not stages.lane_passed(steps, results)


def test_run_lane_stops_at_the_first_failed_step(tmp_path):
    calls = []
    steps = [Step(("scripts/a.py",)).as_dict(), Step(("scripts/b.py",)).as_dict()]
    results = stages.run_lane(steps, str(tmp_path), lambda: None, popen=fake_popen([(1, 0), (0, 0)], calls), log=quiet)
    assert len(results) == 1 and results[0]["status"] == "failed" and results[0]["returncode"] == 1
    assert len(calls) == 1 and not stages.lane_passed(steps, results)


class Handle:
    def __init__(self, results=None, error=None):
        self.results = results
        self.error = error

    def get(self):
        if self.error:
            raise self.error
        return self.results


def plan_of(*stage_lanes):
    """a plan whose steps are named by their first argument, one stage per list of lanes"""
    plan = []
    for number, lanes in enumerate(stage_lanes):
        stage_lanes_steps = []
        for lane in lanes:
            steps = []
            for name in lane:
                steps.append(Step((name,)).as_dict())
            stage_lanes_steps.append(steps)
        plan.append({"name": f"stage{number}", "gpu": number == 0, "lanes": stage_lanes_steps})
    return plan


def outcome(steps, failing):
    results = []
    for step in steps:
        name = step["argv"][0]
        results.append({"step": name, "status": "failed" if name in failing else "ok"})
        if name in failing:
            break
    return results


def test_conduct_runs_a_stage_s_lanes_together_and_stops_after_a_failed_stage():
    spawned = []

    def spawn(gpu, steps):
        spawned.append((gpu, steps[0]["argv"][0]))
        return Handle(outcome(steps, {"bad"}))

    plan = plan_of([["a1", "a2"], ["b1"]], [["bad", "after"], ["c1"]], [["never"]])
    report = stages.conduct(plan, spawn, log=quiet)
    passed = []
    for stage in report:
        passed.append(stage["passed"])
    assert passed == [True, False]
    # both lanes of the failed stage ran, and the third stage never started
    assert spawned == [(True, "a1"), (True, "b1"), (False, "bad"), (False, "c1")]
    lines = stages.report_lines(report)
    assert "stage stage1: FAILED" in lines and "  lane 1: failed: bad" in lines


def test_conduct_records_a_lane_whose_container_failed():
    def spawn(gpu, steps):
        if steps[0]["argv"][0] == "lost":
            return Handle(error=RuntimeError("container lost"))
        return Handle(outcome(steps, set()))

    report = stages.conduct(plan_of([["lost"], ["fine"]]), spawn, log=quiet)
    assert not report[0]["passed"]
    assert report[0]["lanes"][0][0]["status"] == "error" and "container lost" in report[0]["lanes"][0][0]["error"]
    assert report[0]["lanes"][1][0]["status"] == "ok"


def fake_ls_remote(listing, calls):
    def run(argv, capture_output, text, check):
        calls.append(argv)
        return SimpleNamespace(stdout=listing)

    return run


def test_resolve_commit_prefers_a_branch_over_a_tag_of_the_same_name():
    calls = []
    listing = "b" * 40 + "\trefs/tags/main\n" + "a" * 40 + "\trefs/heads/main\n"
    assert stages.resolve_commit("main", "repo-url", run=fake_ls_remote(listing, calls)) == "a" * 40
    assert calls == [["git", "ls-remote", "repo-url", "main"]]


def test_resolve_commit_takes_the_commit_an_annotated_tag_points_at():
    calls = []
    listing = "e" * 40 + "\trefs/tags/v1\n" + "f" * 40 + "\trefs/tags/v1^{}\n"
    assert stages.resolve_commit("v1", "repo-url", run=fake_ls_remote(listing, calls)) == "f" * 40


def test_resolve_commit_refuses_a_short_commit_by_name():
    with pytest.raises(ValueError, match="all 40 characters"):
        stages.resolve_commit("8c374ff", "repo-url", run=fake_ls_remote("", []))


def test_resolve_commit_keeps_a_full_commit_and_refuses_an_unknown_ref():
    calls = []
    assert stages.resolve_commit("c" * 40, "repo-url", run=fake_ls_remote("", calls)) == "c" * 40
    assert calls == []
    with pytest.raises(ValueError, match="Push it first"):
        stages.resolve_commit("amaan/unpushed", "repo-url", run=fake_ls_remote("", calls))
