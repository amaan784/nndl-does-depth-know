"""every run and analysis step of the project, in plan order, as commands for remote workers

modal_app.py runs these stages on Modal. a stage is a set of lanes that run side by side, and
a lane is a list of steps that run one after another in one container. each step is a
`python <argv>` command from the repo root, so every stage runs the same scripts as by hand
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from ddk.config import load_config

ROOT = Path(__file__).resolve().parents[1]

# folders on the shared volume, mounted at the same path in every container
VOLUME = "/vol"
OUTPUTS = f"{VOLUME}/outputs"
SMOKE = f"{VOLUME}/smoke"
LENS = f"{VOLUME}/lens"
FEATURES = f"{VOLUME}/features"
REPORTS = f"{VOLUME}/reports"
FROZEN = f"{VOLUME}/frozen"
SEMANTIC = f"{VOLUME}/semantic"
MAIN_TABLE = f"{VOLUME}/main_table"
AUDIT = f"{VOLUME}/audit"
TRANSFER = f"{VOLUME}/transfer"
NQ_TABLE = f"{TRANSFER}/nq_open"
NQ_QUESTIONS = "data/nq_open.csv"

FREEZE_SEED = 0
SEMANTIC_LIMIT = 500
SMOKE_LIMIT = 10
HANDOFF_RECOMPUTE = 5


@dataclass(frozen=True)
class Model:
    """the prefix of a model's config files and of its run ids"""

    config: str
    key: str


MODELS = (Model("qwen", "qwen25-1.5b"), Model("smollm2", "smollm2-1.7b"))
QWEN = MODELS[0]


@dataclass(frozen=True)
class Step:
    """one `python <argv>` command, with the paths it needs and the path that marks it done"""

    argv: tuple[str, ...]
    requires: tuple[str, ...] = ()
    done_if: str | None = None
    env: tuple[tuple[str, str], ...] = ()

    def as_dict(self) -> dict:
        env = {}
        for name, value in self.env:
            env[name] = value
        return {"argv": list(self.argv), "requires": list(self.requires), "done_if": self.done_if, "env": env}


@dataclass(frozen=True)
class Stage:
    name: str
    gpu: bool
    lanes: tuple[tuple[Step, ...], ...]
    about: str

    def as_dict(self) -> dict:
        lanes = []
        for lane in self.lanes:
            steps = []
            for step in lane:
                steps.append(step.as_dict())
            lanes.append(steps)
        return {"name": self.name, "gpu": self.gpu, "lanes": lanes}


def config_path(config: str) -> str:
    return f"configs/{config}.yaml"


def run_id(config: str, tuned: bool = False, limit: int | None = None, no_cache: bool = False) -> str:
    """the folder name scripts/run.py gives a run with these flags"""
    name = load_config(ROOT / config_path(config)).run_id
    if limit is not None:
        name = f"{name}_first{limit}"
    if tuned and not no_cache:
        name = f"{name}_tuned"
    return name


def model_for(config: str) -> Model:
    for model in MODELS:
        if config.startswith(f"{model.config}_"):
            return model
    raise ValueError(f"no model for config {config}")


def lens_dir(model: Model) -> str:
    return f"{LENS}/{model.key}"


def lens_meta(model: Model) -> str:
    return f"{lens_dir(model)}/lens_meta.json"


def manifest(run: str, root: str = OUTPUTS) -> str:
    """a run writes its manifest when it finishes"""
    return f"{root}/{run}/manifest.json"


def features_meta(run: str) -> str:
    return f"{FEATURES}/{run}/features_meta.json"


def frozen_config(model: Model) -> str:
    return f"{FROZEN}/{model.key}/frozen_config.yaml"


def frozen_configs() -> tuple[str, ...]:
    """both models must be frozen before any step reads or writes the test split"""
    paths = []
    for model in MODELS:
        paths.append(frozen_config(model))
    return tuple(paths)


def run_step(config: str, tuned: bool = False, limit: int | None = None, no_cache: bool = False,
             output_dir: str = OUTPUTS, requires: tuple[str, ...] = ()) -> Step:
    argv = ["scripts/run.py", "--config", config_path(config), "--output-dir", output_dir]
    needed = list(requires)
    if tuned:
        model = model_for(config)
        argv.extend(["--lens", lens_dir(model)])
        needed.append(lens_meta(model))
    if limit is not None:
        argv.extend(["--limit", str(limit)])
    if no_cache:
        argv.append("--no-cache")
    return Step(tuple(argv), tuple(needed))


def run_pair(config: str, requires: tuple[str, ...] = ()) -> tuple[Step, Step]:
    """the logit-lens run, then the tuned-lens run of the same config"""
    return run_step(config, requires=requires), run_step(config, tuned=True, requires=requires)


def train_lens_step(model: Model) -> Step:
    argv = ("scripts/train_lens.py", "--config", config_path(f"{model.config}_fp16_pilot"), "--out", lens_dir(model))
    # a second training would replace the lens that earlier tuned runs were cached with
    return Step(argv, done_if=lens_meta(model))


def features_step(config: str, tuned: bool, requires: tuple[str, ...] = ()) -> Step:
    """features of one run, with a tuned run's entropies from its logit run"""
    logit_run = run_id(config)
    if not tuned:
        argv = ("scripts/build_features.py", "--run-dir", f"{OUTPUTS}/{logit_run}",
                "--out-dir", f"{FEATURES}/{logit_run}")
        return Step(argv, requires + (manifest(logit_run),))
    tuned_run = run_id(config, tuned=True)
    argv = ("scripts/build_features.py", "--run-dir", f"{OUTPUTS}/{tuned_run}",
            "--entropy-run-dir", f"{OUTPUTS}/{logit_run}", "--out-dir", f"{FEATURES}/{tuned_run}")
    return Step(argv, requires + (manifest(tuned_run), manifest(logit_run)))


def features_pair(config: str, requires: tuple[str, ...] = ()) -> tuple[Step, Step]:
    return features_step(config, False, requires), features_step(config, True, requires)


def pilot_report_step(run: str) -> Step:
    argv = ("scripts/pilot_report.py", "--run-dir", f"{OUTPUTS}/{run}", "--features-dir", f"{FEATURES}/{run}",
            "--out-dir", f"{REPORTS}/pilot/{run}")
    return Step(argv, (features_meta(run),))


def freeze_step(model: Model) -> Step:
    """select on the fit and val features of the tuned-lens runs, the plan's main path"""
    fit_run = run_id(f"{model.config}_fp16_fit", tuned=True)
    val_run = run_id(f"{model.config}_fp16_val", tuned=True)
    out_dir = f"{FROZEN}/{model.key}"
    argv = ("scripts/select_detector.py", "--fit-dir", f"{FEATURES}/{fit_run}", "--val-dir", f"{FEATURES}/{val_run}",
            "--out-dir", out_dir, "--seed", str(FREEZE_SEED))
    # never freeze twice, since held-out runs may already have used the first freeze
    return Step(argv, (features_meta(fit_run), features_meta(val_run)), done_if=frozen_config(model))


def semantic_run() -> str:
    return run_id("qwen_sample10_test", limit=SEMANTIC_LIMIT, no_cache=True)


def score_step(config: str) -> Step:
    """score a qwen test run with the frozen qwen detector, saved next to its features"""
    run = run_id(config, tuned=True)
    argv = ("scripts/score.py", "--frozen", frozen_config(QWEN), "--features-dir", f"{FEATURES}/{run}",
            "--out", f"{FEATURES}/{run}/heldout_scores.parquet")
    return Step(argv, frozen_configs() + (features_meta(run),))


def main_table_step() -> Step:
    frozen = frozen_configs()
    argv = ["scripts/main_table.py"]
    needed = list(frozen)
    for model in MODELS:
        test_run = run_id(f"{model.config}_fp16_test", tuned=True)
        argv.extend(["--run", model.config, frozen_config(model), f"{FEATURES}/{test_run}"])
        needed.append(features_meta(test_run))
    argv.extend(["--semantic", QWEN.config, semantic_parquet(), "--out-dir", MAIN_TABLE])
    needed.append(semantic_parquet())
    return Step(tuple(argv), tuple(needed))


def transfer_config(model: Model) -> str:
    return f"{model.config}_fp16_nq"


def nq_table_step() -> Step:
    """the main table's own script, on the natural questions runs"""
    frozen = frozen_configs()
    argv = ["scripts/main_table.py"]
    needed = list(frozen)
    for model in MODELS:
        run = run_id(transfer_config(model), tuned=True)
        argv.extend(["--run", model.config, frozen_config(model), f"{FEATURES}/{run}"])
        needed.append(features_meta(run))
    argv.extend(["--splits", NQ_QUESTIONS, "--out-dir", NQ_TABLE])
    return Step(tuple(argv), tuple(needed))


def transfer_step() -> Step:
    """both tables side by side, written after main_table.py has written each meta file"""
    argv = ("scripts/transfer.py", "--trivia", MAIN_TABLE, "--nq", NQ_TABLE, "--out-dir", TRANSFER)
    tables = (f"{MAIN_TABLE}/main_table_meta.json", f"{NQ_TABLE}/main_table_meta.json")
    return Step(argv, frozen_configs() + tables)


def semantic_parquet() -> str:
    return f"{SEMANTIC}/{QWEN.key}/semantic_entropy.parquet"


def semantic_meta() -> str:
    """written after the parquet, so it marks a finished semantic entropy step"""
    return f"{SEMANTIC}/{QWEN.key}/semantic_entropy_meta.json"


def online() -> tuple:
    """for a step that looks up the nli model's revision on the hub, its weights come from the image"""
    return (("HF_HUB_OFFLINE", "0"),)


def semantic_step() -> Step:
    run = semantic_run()
    argv = ("scripts/semantic_entropy.py", "--run-dir", f"{OUTPUTS}/{run}", "--out-dir", f"{SEMANTIC}/{QWEN.key}")
    return Step(argv, frozen_configs() + (manifest(run),), done_if=semantic_meta(), env=online())


def per_model(make) -> tuple[tuple[Step, ...], ...]:
    """one lane per model, each holding the steps make(model) returns"""
    lanes = []
    for model in MODELS:
        lanes.append(tuple(make(model)))
    return tuple(lanes)


def build_stages() -> tuple[Stage, ...]:
    """every stage in the order to run them, with run ids read from the configs"""
    frozen = frozen_configs()
    stages = []
    stages.append(Stage("check", False, ((Step(("-m", "pytest", "-q")),),), "the fast test suite in the worker image"))
    slow_tests = Step(("-m", "pytest", "-q", "-m", "slow"), env=online())
    stages.append(Stage("slow-check", True, ((slow_tests,),), "the tests that load the real models and datasets"))
    smoke = run_step("qwen_fp16_pilot", limit=SMOKE_LIMIT, output_dir=SMOKE)
    stages.append(Stage("smoke", True, ((smoke,),), "a 10-question qwen run, kept apart from the real runs"))
    stages.append(Stage("lens", True, per_model(lambda model: [train_lens_step(model)]), "one tuned lens per model"))
    # the gpu test looks for the qwen folder inside its lens dir, as colab sets it
    gpu_tests = Step(("-m", "pytest", "-q", "-s", "-m", "gpu", "tests/test_modes_gpu.py"), (lens_meta(QWEN),),
                     env=(("DDK_LENS_DIR", LENS),))
    stages.append(Stage("gpu-check", True, ((gpu_tests,),), "the 8-bit, 4-bit and sampling checks on this gpu"))
    stages.append(Stage("pilot", True, per_model(lambda model: run_pair(f"{model.config}_fp16_pilot")),
                        "the 200-question pilot, logit then tuned lens"))
    stages.append(Stage("pilot-gate", False, per_model(pilot_gate_steps), "pilot features and the pilot report"))
    stages.append(Stage("dev", True, per_model(dev_run_steps), "fit and val runs, logit then tuned lens"))
    stages.append(Stage("modes", True, mode_lanes(), "10-sample, 8-bit and 4-bit qwen runs on pilot, fit and val"))
    handoff = Step(("scripts/check_handoff.py", "--root", OUTPUTS, "--recompute", str(HANDOFF_RECOMPUTE)))
    stages.append(Stage("handoff", True, ((handoff,),), "adit's handoff check on every finished run"))
    # audit.py writes audit_sample.json after the csv, so it marks a finished sample
    audit = Step(("scripts/audit.py", "sample", "--root", OUTPUTS, "--out", f"{AUDIT}/audit.csv"),
                 done_if=f"{AUDIT}/audit_sample.json")
    stages.append(Stage("audit", False, ((audit,),), "the 100 strict failures to label, from fit and val"))
    stages.append(Stage("features", False, per_model(dev_feature_steps), "fit and val features for both lenses"))
    stages.append(Stage("freeze", False, per_model(lambda model: [freeze_step(model)]),
                        "select on val and freeze, once per model"))
    stages.append(Stage("heldout", True, heldout_lanes(frozen), "test runs, and the 10-sample qwen subset run"))
    stages.append(Stage("precision", True, precision_lanes(frozen), "8-bit and 4-bit qwen test runs"))
    stages.append(Stage("test-features", False,
                        per_model(lambda model: features_pair(f"{model.config}_fp16_test", frozen)),
                        "test features for both lenses"))
    stages.append(Stage("semantic", True, ((semantic_step(),),), "semantic entropy on the 500 qwen subset questions"))
    stages.append(Stage("main-table", False, ((main_table_step(),),), "the held-out main table"))
    stages.append(Stage("precision-scores", False, precision_score_lanes(frozen),
                        "frozen qwen scores on the fp16, 8-bit and 4-bit test runs"))
    stages.append(Stage("transfer", True, transfer_lanes(frozen), "natural questions runs for both models and lenses"))
    stages.append(Stage("transfer-check", True, per_model(lambda model: [transfer_check_step(model, frozen)]),
                        "the handoff check on the natural questions runs"))
    stages.append(Stage("transfer-features", False,
                        per_model(lambda model: features_pair(transfer_config(model), frozen)),
                        "natural questions features for both lenses"))
    stages.append(Stage("transfer-table", False, ((nq_table_step(), transfer_step()),),
                        "the natural questions table and its comparison with the main table"))
    return tuple(stages)


def pilot_gate_steps(model: Model) -> list[Step]:
    config = f"{model.config}_fp16_pilot"
    logit_features, tuned_features = features_pair(config)
    return [logit_features, pilot_report_step(run_id(config)),
            tuned_features, pilot_report_step(run_id(config, tuned=True))]


def dev_run_steps(model: Model) -> list[Step]:
    steps = []
    for split in ("fit", "val"):
        steps.extend(run_pair(f"{model.config}_fp16_{split}"))
    return steps


def dev_feature_steps(model: Model) -> list[Step]:
    steps = []
    for split in ("fit", "val"):
        steps.extend(features_pair(f"{model.config}_fp16_{split}"))
    return steps


def mode_lanes() -> tuple[tuple[Step, ...], ...]:
    """the 10-sample runs use both lenses, and quantized runs the logit lens only, as in colab

    each 10-sample run gets its own lane. a fit or val one takes about 44 minutes on an l4,
    so six in one lane would take over three hours
    """
    lanes = []
    int8 = []
    int4 = []
    for split in ("pilot", "fit", "val"):
        for step in run_pair(f"qwen_sample10_{split}"):
            lanes.append((step,))
        int8.append(run_step(f"qwen_int8_{split}"))
        int4.append(run_step(f"qwen_int4_{split}"))
    lanes.append(tuple(int8))
    lanes.append(tuple(int4))
    return tuple(lanes)


def handoff_step(runs: list[str], requires: tuple[str, ...] = ()) -> Step:
    """adit's handoff check on the runs a lane just made, before anything reads them"""
    argv = ["scripts/check_handoff.py"]
    needed = list(requires)
    for run in runs:
        argv.extend(["--run-dir", f"{OUTPUTS}/{run}"])
        needed.append(manifest(run))
    argv.extend(["--recompute", str(HANDOFF_RECOMPUTE)])
    return Step(tuple(argv), tuple(needed))


def checked_pair(config: str, frozen: tuple[str, ...]) -> tuple[Step, ...]:
    """a test run pair, then the handoff check on both runs"""
    runs = [run_id(config), run_id(config, tuned=True)]
    return run_pair(config, frozen) + (handoff_step(runs, frozen),)


def heldout_lanes(frozen: tuple[str, ...]) -> tuple[tuple[Step, ...], ...]:
    lanes = list(per_model(lambda model: checked_pair(f"{model.config}_fp16_test", frozen)))
    sampled = run_step("qwen_sample10_test", limit=SEMANTIC_LIMIT, no_cache=True, requires=frozen)
    lanes.append((sampled, handoff_step([semantic_run()], frozen)))
    return tuple(lanes)


def precision_lanes(frozen: tuple[str, ...]) -> tuple[tuple[Step, ...], ...]:
    """the frozen detector reads tuned-lens features, so these runs use the fp16 tuned lens too"""
    return checked_pair("qwen_int8_test", frozen), checked_pair("qwen_int4_test", frozen)


def transfer_lanes(frozen: tuple[str, ...]) -> tuple[tuple[Step, ...], ...]:
    """one lane per run, since the logit and tuned runs do not need each other"""
    lanes = []
    for model in MODELS:
        for step in run_pair(transfer_config(model), frozen):
            lanes.append((step,))
    return tuple(lanes)


def transfer_check_step(model: Model, frozen: tuple[str, ...]) -> Step:
    """a stage of its own, because the pair check needs both of a model's runs finished"""
    config = transfer_config(model)
    return handoff_step([run_id(config), run_id(config, tuned=True)], frozen)


def precision_score_lanes(frozen: tuple[str, ...]) -> tuple[tuple[Step, ...], ...]:
    lanes = [(score_step("qwen_fp16_test"),)]
    for precision in ("int8", "int4"):
        config = f"qwen_{precision}_test"
        lanes.append(features_pair(config, frozen) + (score_step(config),))
    return tuple(lanes)


def stages_named(names: str) -> list[Stage]:
    """the stages in a comma-separated list, or all, in plan order whatever the given order"""
    wanted = set()
    for name in names.split(","):
        if name.strip():
            wanted.add(name.strip())
    if not wanted:
        raise ValueError("name at least one stage")
    chosen = []
    known = []
    for stage in build_stages():
        known.append(stage.name)
        if stage.name in wanted or wanted == {"all"}:
            chosen.append(stage)
    if wanted == {"all"}:
        return chosen
    unknown = sorted(wanted - set(known))
    if unknown:
        raise ValueError(f"unknown stage {', '.join(unknown)}. The stages, in order: {', '.join(known)}")
    return chosen


def describe(stage: Stage) -> str:
    kind = "gpu" if stage.gpu else "cpu"
    lines = [f"stage {stage.name} ({kind}, {len(stage.lanes)} lane(s) side by side): {stage.about}"]
    for number, lane in enumerate(stage.lanes, start=1):
        for step in lane:
            lines.append(f"  lane {number}: python {' '.join(step.argv)}")
    return "\n".join(lines)


def missing_paths(paths: list[str]) -> list[str]:
    missing = []
    for path in paths:
        if not os.path.exists(path):
            missing.append(path)
    return missing


def run_lane(steps: list[dict], repo_dir: str, save, commit_every: float = 300.0, popen=subprocess.Popen,
             log=print) -> list[dict]:
    """run a lane's steps in order and stop at the first that fails or misses an input

    save() commits the volume. it runs every commit_every seconds and after each step,
    so a lost container resumes from the runner's last checkpoint
    """
    results = []
    for step in steps:
        label = "python " + " ".join(step["argv"])
        done_if = step.get("done_if")
        if done_if and os.path.exists(done_if):
            log(f"skipped, {done_if} already exists: {label}")
            results.append({"step": label, "status": "skipped"})
            continue
        missing = missing_paths(step["requires"])
        if missing:
            log(f"not started, missing {', '.join(missing)}: {label}")
            results.append({"step": label, "status": "missing", "missing": missing})
            break
        env = dict(os.environ)
        env.update(step["env"])
        env["PYTHONPATH"] = repo_dir
        log(f"started: {label}")
        started = time.monotonic()
        process = popen([sys.executable, *step["argv"]], cwd=repo_dir, env=env)
        code = None
        try:
            while code is None:
                try:
                    code = process.wait(timeout=commit_every)
                except subprocess.TimeoutExpired:
                    save()
        except BaseException:
            # a retry of this lane must not find the step still writing to the volume
            if code is None:
                process.terminate()
                process.wait()
            raise
        save()
        minutes = round((time.monotonic() - started) / 60, 1)
        status = "ok" if code == 0 else "failed"
        log(f"{status} after {minutes} min with exit code {code}: {label}")
        results.append({"step": label, "status": status, "returncode": code, "minutes": minutes})
        if code != 0:
            break
    return results


def lane_passed(steps: list[dict], results: list[dict]) -> bool:
    if len(results) != len(steps):
        return False
    for result in results:
        if result["status"] not in ("ok", "skipped"):
            return False
    return True


def conduct(plan: list[dict], spawn, log=print) -> list[dict]:
    """run the stages in order, each stage's lanes side by side, and stop after a failed stage

    spawn(gpu, steps) starts one lane and returns a handle whose get() waits for its results
    """
    report = []
    for stage in plan:
        handles = []
        for steps in stage["lanes"]:
            handles.append((steps, spawn(stage["gpu"], steps)))
        lanes = []
        passed = True
        for steps, handle in handles:
            try:
                results = handle.get()
            except Exception as error:
                # a lane whose container failed on every retry, the others still finish
                results = [{"step": "lane", "status": "error", "error": repr(error)}]
            lanes.append(results)
            if not lane_passed(steps, results):
                passed = False
        report.append({"stage": stage["name"], "passed": passed, "lanes": lanes})
        log(f"stage {stage['name']} {'passed' if passed else 'failed'}")
        if not passed:
            break
    return report


def report_lines(report: list[dict]) -> list[str]:
    lines = []
    for stage in report:
        lines.append(f"stage {stage['stage']}: {'passed' if stage['passed'] else 'FAILED'}")
        for number, results in enumerate(stage["lanes"], start=1):
            for result in results:
                extra = ""
                if result.get("missing"):
                    extra = f" (missing {', '.join(result['missing'])})"
                if result.get("error"):
                    extra = f" ({result['error']})"
                lines.append(f"  lane {number}: {result['status']}{extra}: {result['step']}")
    return lines


def resolve_commit(ref: str, repo_url: str, run=subprocess.run) -> str:
    """a branch or tag on the remote to its commit, so every worker checks out the same code"""
    if re.fullmatch(r"[0-9a-f]{40}", ref):
        return ref
    listing = run(["git", "ls-remote", repo_url, ref], capture_output=True, text=True, check=True).stdout
    found = {}
    for line in listing.splitlines():
        commit, name = line.split("\t")
        found[name] = commit
    # a branch wins over a tag of the same name, and a peeled tag names the commit itself
    for name in (f"refs/heads/{ref}", f"refs/tags/{ref}^{{}}", f"refs/tags/{ref}", ref):
        if name in found:
            return found[name]
    if re.fullmatch(r"[0-9a-f]{7,39}", ref):
        raise ValueError(f"{ref} looks like a short commit. Give all 40 characters")
    raise ValueError(f"{ref} is not a branch or tag on {repo_url}. Push it first, the workers clone from there")


def main(argv: list[str] | None = None) -> None:
    import argparse

    parser = argparse.ArgumentParser(description="print the commands of the named stages")
    parser.add_argument("stages", help="comma-separated stage names, or all")
    args = parser.parse_args(argv)
    try:
        chosen = stages_named(args.stages)
    except ValueError as error:
        parser.error(str(error))
    for stage in chosen:
        print(describe(stage))


if __name__ == "__main__":
    main()
