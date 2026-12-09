"""every run and analysis step of the project, in plan order, as commands for remote workers

modal_app.py runs these stages on Modal. a stage is a set of lanes that run side by side, and
a lane is a list of steps that run one after another in one container. each step is a
`python <argv>` command from the repo root, so every stage runs the same scripts as by hand
"""

from __future__ import annotations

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
