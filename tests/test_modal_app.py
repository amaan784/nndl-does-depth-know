"""modal_app.py against a stand-in for the modal package, so no account or network is needed"""

import importlib.util
import sys
import types
from pathlib import Path

import pytest

from ddk import stages
from ddk.config import load_config
from ddk.data import splits
from ddk.semantic_entropy import NLI_MODEL

ROOT = Path(__file__).resolve().parents[1]
COMMIT = "d" * 40


class FakeImage:
    """records each builder call and returns itself, as modal.Image does"""

    def __init__(self):
        self.calls = []

    @classmethod
    def debian_slim(cls, python_version=None):
        image = cls()
        image.calls.append(("debian_slim", (python_version,), {}))
        return image

    def __getattr__(self, name):
        def record(*args, **kwargs):
            self.calls.append((name, args, kwargs))
            return self

        return record


class FakeFunction:
    def __init__(self, raw, options):
        self.raw = raw
        self.options = options
        self.reply = None
        self.remote_calls = []
        self.spawned = []

    def remote(self, *args):
        self.remote_calls.append(args)
        return self.reply

    def spawn(self, *args):
        self.spawned.append(args)
        return types.SimpleNamespace(get=lambda: [])


class FakeApp:
    def __init__(self, name, image=None):
        self.name = name
        self.image = image

    def function(self, **options):
        def wrap(raw):
            return FakeFunction(raw, options)

        return wrap

    def local_entrypoint(self):
        def wrap(raw):
            return raw

        return wrap


class FakeVolume:
    def __init__(self, name):
        self.name = name
        self.events = []

    def reload(self):
        self.events.append("reload")

    def commit(self):
        self.events.append("commit")


def fake_modal():
    module = types.ModuleType("modal")
    module.Image = FakeImage
    module.App = FakeApp
    module.Volume = types.SimpleNamespace(from_name=lambda name, create_if_missing=False: FakeVolume(name))
    module.Retries = lambda **options: options
    return module


@pytest.fixture
def modal_app(monkeypatch):
    monkeypatch.setitem(sys.modules, "modal", fake_modal())
    spec = importlib.util.spec_from_file_location("modal_app_under_test", ROOT / "modal_app.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def image_calls(modal_app, name):
    found = []
    for call in modal_app.image.calls:
        if call[0] == name:
            found.append(call)
    return found


def test_workers_share_one_gpu_type_and_the_volume_the_plan_names(modal_app):
    gpu = modal_app.gpu_lane.options
    cpu = modal_app.cpu_lane.options
    assert gpu["gpu"] == "L4" and "gpu" not in cpu
    assert modal_app.VOLUME_PATH == stages.VOLUME
    assert gpu["volumes"] == {stages.VOLUME: modal_app.volume} == cpu["volumes"]
    assert gpu["timeout"] == cpu["timeout"] == modal_app.conduct.options["timeout"] == 24 * 60 * 60
    assert "volumes" not in modal_app.conduct.options


def test_image_installs_the_pinned_requirements_and_bakes_the_weights_last(modal_app):
    requirements = image_calls(modal_app, "pip_install_from_requirements")
    assert requirements[0][1] == (str(ROOT / "requirements.txt"),)
    cuda_pins = (ROOT / "requirements-cuda.txt").read_text()
    assert modal_app.BITSANDBYTES in cuda_pins
    assert "torch>=2.6" in (ROOT / "requirements.txt").read_text() and modal_app.TORCH == "torch==2.9.1"
    assert modal_app.image.calls[-1][0] == "run_function" and modal_app.image.calls[-1][1] == (modal_app.prefetch,)
    assert image_calls(modal_app, "env")[0][1][0]["HF_HOME"] == "/hf"


def test_baked_models_and_data_are_the_ones_the_configs_and_scripts_load(modal_app):
    configured = set()
    for path in (ROOT / "configs").glob("*.yaml"):
        model = load_config(path).model
        configured.add((model.name, model.revision))
    assert configured == set(modal_app.MODELS)
    assert (modal_app.DATASET, modal_app.SUBSET) == (splits.DATASET, splits.SUBSET)
    assert modal_app.DATASET_REVISION == splits.DATASET_REVISION
    assert modal_app.NLI_MODEL == NLI_MODEL
