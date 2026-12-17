"""run every stage of the project on Modal, with all outputs on one Modal volume

    pip install modal==1.6.3
    modal setup
    python -m ddk.stages lens,pilot          # print the commands, no modal account needed
    modal run --detach modal_app.py --stage lens,pilot,pilot-gate --ref main

the stages and their commands come from ddk/stages.py. workers clone the pushed commit that
--ref names, so every run records a real git commit, as the colab notebook does. see
docs/MODAL.md for the order of the stages and how to download the results
"""

from __future__ import annotations

import importlib
import subprocess
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
REPO_URL = "https://github.com/amaan784/nndl-does-depth-know.git"
REPO_DIR = "/root/repo"
VOLUME_PATH = "/vol"
DAY = 24 * 60 * 60
# how often and how long the conductor waits again after a dropped connection
RECONNECTS = 5
RECONNECT_PAUSE = 30.0

# every main run uses this one gpu type, since fp16 outputs depend on it. colab measured
# the int8 and int4 alignment bounds on a t4, so gpu-check checks them on this one
GPU = "L4"

# weights and data baked into the image, so no worker downloads them again
MODELS = (
    ("Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"),
    ("HuggingFaceTB/SmolLM2-1.7B-Instruct", "31b70e2e869a7173562077fd711b654946d38674"),
)
NLI_MODEL = "microsoft/deberta-large-mnli"
DATASET = "mandarjoshi/trivia_qa"
SUBSET = "rc.nocontext"
DATASET_REVISION = "0f7faf33a3908546c6fd5b73a660e0f8ff173c2f"
NQ_DATASET = "google-research-datasets/nq_open"
NQ_SUBSET = "nq_open"
NQ_REVISION = "5dd9790a83002ad084ddeb7c420dc716852c6f28"
SKIPPED_WEIGHTS = ["*.h5", "*.msgpack", "*.ot", "*.onnx", "onnx/*", "*.gguf", "*.tflite"]
TORCH = "torch==2.9.1"
BITSANDBYTES = "bitsandbytes==0.50.2"


def prefetch() -> None:
    """download both models, the nli model and both trivia qa splits at image build time"""
    from datasets import load_dataset
    from huggingface_hub import snapshot_download

    for name, revision in MODELS:
        snapshot_download(name, revision=revision, ignore_patterns=SKIPPED_WEIGHTS)
    snapshot_download(NLI_MODEL, ignore_patterns=SKIPPED_WEIGHTS)
    for split in ("validation", "train"):
        load_dataset(DATASET, SUBSET, split=split, revision=DATASET_REVISION)


def prefetch_transfer() -> None:
    """download natural questions open, in its own layer so the weights are not fetched again"""
    from datasets import load_dataset

    load_dataset(NQ_DATASET, NQ_SUBSET, split="validation", revision=NQ_REVISION)


image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install(TORCH)
    .pip_install_from_requirements(str(HERE / "requirements.txt"))
    .pip_install(BITSANDBYTES)
    .env({"HF_HOME": "/hf", "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false"})
    .run_function(prefetch)
    .run_function(prefetch_transfer)
    # everything is in the image, so workers stay off the hub, its rate limits and its
    # kernels, which would swap unpinned code into the model layers
    .env({"HF_HUB_OFFLINE": "1", "USE_HUB_KERNELS": "0"})
)
volume = modal.Volume.from_name("ddk-outputs", create_if_missing=True)
app = modal.App("ddk", image=image)
retries = modal.Retries(max_retries=2, initial_delay=30.0)


def checkout(commit: str):
    """clone the repo at the commit and import its ddk.stages"""
    if not Path(REPO_DIR, ".git").exists():
        subprocess.run(["git", "clone", "--quiet", REPO_URL, REPO_DIR], check=True)
    head = subprocess.run(["git", "-C", REPO_DIR, "rev-parse", "HEAD"], capture_output=True, text=True,
                          check=True).stdout.strip()
    if head != commit:
        subprocess.run(["git", "-C", REPO_DIR, "fetch", "--quiet", "origin"], check=True)
        subprocess.run(["git", "-C", REPO_DIR, "checkout", "--quiet", "--force", commit], check=True)
    if REPO_DIR not in sys.path:
        sys.path.insert(0, REPO_DIR)
    import ddk.stages

    # a warm container may hold the module from an earlier commit
    return importlib.reload(ddk.stages)


def lane(commit: str, steps: list) -> list:
    stages = checkout(commit)
    volume.reload()
    return stages.run_lane(steps, REPO_DIR, volume.commit)


@app.function(gpu=GPU, volumes={VOLUME_PATH: volume}, timeout=DAY, retries=retries)
def gpu_lane(commit: str, steps: list) -> list:
    return lane(commit, steps)


@app.function(cpu=4.0, memory=16384, volumes={VOLUME_PATH: volume}, timeout=DAY, retries=retries)
def cpu_lane(commit: str, steps: list) -> list:
    return lane(commit, steps)


class Lane:
    """a spawned lane whose get() asks again when the connection drops, since the lane runs on"""

    def __init__(self, call):
        self.call = call

    def get(self) -> list:
        for _ in range(RECONNECTS):
            try:
                return self.call.get()
            except modal.exception.ConnectionError as error:
                print(f"lost the lane for a moment ({error!r}), asking again")
                time.sleep(RECONNECT_PAUSE)
        return self.call.get()


@app.function(timeout=DAY)
def conduct(commit: str, names: str) -> list:
    """plan the named stages from the commit itself, then start each stage's lanes side by side

    the conductor waits for the lanes, so a detached run needs no laptop
    """
    stages = checkout(commit)
    plan = []
    for stage in stages.stages_named(names):
        plan.append(stage.as_dict())

    def spawn(gpu: bool, steps: list):
        worker = gpu_lane if gpu else cpu_lane
        return Lane(worker.spawn(commit, steps))

    return stages.conduct(plan, spawn)


@app.local_entrypoint()
def main(stage: str, ref: str = "main") -> None:
    sys.path.insert(0, str(HERE))
    from ddk import stages

    chosen = stages.stages_named(stage)
    for current in chosen:
        print(stages.describe(current))
    commit = stages.resolve_commit(ref, REPO_URL)
    print(f"workers check out {ref} at {commit}")
    local = subprocess.run(["git", "-C", str(HERE), "rev-parse", "HEAD"], capture_output=True, text=True).stdout
    if local.strip() != commit:
        print(f"note: the plan above is from this checkout at {local.strip()[:8]}, the workers plan from {ref}")
    # the conductor plans from the commit, so local edits never change what runs
    report = conduct.remote(commit, stage)
    for line in stages.report_lines(report):
        print(line)
    if len(report) < len(chosen) or not report[-1]["passed"]:
        raise SystemExit(1)
