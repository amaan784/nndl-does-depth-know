"""modal_app.py against a stand-in for the modal package, so no account or network is needed"""

import importlib.util
import subprocess
import sys
import types
from pathlib import Path

import pytest

from ddk import stages
from ddk.config import load_config
from ddk.data import nq_open, splits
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


class FakeConnectionError(Exception):
    pass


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
    module.exception = types.SimpleNamespace(ConnectionError=FakeConnectionError)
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
    # the transfer data comes after the weights, so adding it did not change the weights layer
    downloads = image_calls(modal_app, "run_function")
    assert downloads == modal_app.image.calls[-3:-1]
    assert downloads[0][1] == (modal_app.prefetch,) and downloads[1][1] == (modal_app.prefetch_transfer,)
    # after the download, workers never call the hub
    assert modal_app.image.calls[-1] == ("env", ({"HF_HUB_OFFLINE": "1", "USE_HUB_KERNELS": "0"},), {})
    assert image_calls(modal_app, "env")[0][1][0]["HF_HOME"] == "/hf"


def test_baked_models_and_data_are_the_ones_the_configs_and_scripts_load(modal_app):
    configured = set()
    for path in (ROOT / "configs").glob("*.yaml"):
        model = load_config(path).model
        configured.add((model.name, model.revision))
    assert configured == set(modal_app.MODELS)
    assert (modal_app.DATASET, modal_app.SUBSET) == (splits.DATASET, splits.SUBSET)
    assert modal_app.DATASET_REVISION == splits.DATASET_REVISION
    assert (modal_app.NQ_DATASET, modal_app.NQ_SUBSET) == (nq_open.DATASET, nq_open.SUBSET)
    assert modal_app.NQ_REVISION == nq_open.DATASET_REVISION
    assert modal_app.NLI_MODEL == NLI_MODEL


def test_main_sends_the_plan_to_the_conductor_and_fails_on_a_failed_stage(modal_app, monkeypatch, capsys):
    monkeypatch.setattr(stages, "resolve_commit", lambda ref, url: COMMIT)
    modal_app.conduct.reply = [{"stage": "lens", "passed": True, "lanes": []},
                               {"stage": "pilot", "passed": True, "lanes": []}]
    modal_app.main("pilot,lens", ref="main")
    # only the names travel, the conductor plans from the commit itself
    assert modal_app.conduct.remote_calls == [(COMMIT, "pilot,lens")]
    assert "train_lens.py" in capsys.readouterr().out
    modal_app.conduct.reply = [{"stage": "lens", "passed": False, "lanes": []}]
    with pytest.raises(SystemExit):
        modal_app.main("pilot,lens", ref="main")
    # a report that stops early is a failure too
    modal_app.conduct.reply = [{"stage": "lens", "passed": True, "lanes": []}]
    with pytest.raises(SystemExit):
        modal_app.main("pilot,lens", ref="main")


def test_main_refuses_an_unknown_stage_before_reaching_modal(modal_app):
    with pytest.raises(ValueError, match="unknown stage"):
        modal_app.main("pilot,nope")
    assert modal_app.conduct.remote_calls == []


def test_lanes_reload_the_volume_then_commit_through_the_runner(modal_app, monkeypatch):
    seen = []
    fake_stages = types.SimpleNamespace(run_lane=lambda steps, repo, save: seen.append((steps, repo, save)) or [])
    monkeypatch.setattr(modal_app, "checkout", lambda commit: fake_stages)
    steps = [stages.Step(("scripts/run.py",)).as_dict()]
    modal_app.gpu_lane.raw(COMMIT, steps)
    modal_app.cpu_lane.raw(COMMIT, steps)
    assert modal_app.volume.events == ["reload", "reload"]
    assert seen[0][0] == steps and seen[0][1] == modal_app.REPO_DIR
    seen[0][2]()
    assert modal_app.volume.events[-1] == "commit"


def test_the_conductor_sends_gpu_and_cpu_lanes_to_their_workers(modal_app, monkeypatch):
    checked_out = []

    def checkout(commit):
        checked_out.append(commit)
        return stages

    monkeypatch.setattr(modal_app, "checkout", checkout)
    modal_app.conduct.raw(COMMIT, "heldout,freeze")
    assert checked_out == [COMMIT]
    assert len(modal_app.cpu_lane.spawned) == 2 and len(modal_app.gpu_lane.spawned) == 0
    # the fake lanes return no results, so the freeze stage fails and heldout never starts
    assert modal_app.cpu_lane.spawned[0][0] == COMMIT


class FlakyCall:
    """a spawned call whose first few get() calls lose the connection"""

    def __init__(self, drops):
        self.drops = drops
        self.asked = 0

    def get(self):
        self.asked += 1
        if self.asked <= self.drops:
            raise FakeConnectionError("Deadline exceeded")
        return [{"step": "x", "status": "ok"}]


def test_a_lane_is_asked_again_after_a_dropped_connection(modal_app, monkeypatch):
    monkeypatch.setattr(modal_app, "RECONNECT_PAUSE", 0.0)
    call = FlakyCall(drops=2)
    assert modal_app.Lane(call).get() == [{"step": "x", "status": "ok"}]
    assert call.asked == 3


def test_a_lane_that_stays_unreachable_still_fails(modal_app, monkeypatch):
    monkeypatch.setattr(modal_app, "RECONNECT_PAUSE", 0.0)
    call = FlakyCall(drops=modal_app.RECONNECTS + 1)
    with pytest.raises(FakeConnectionError):
        modal_app.Lane(call).get()
    assert call.asked == modal_app.RECONNECTS + 1


def test_checkout_moves_a_clone_to_the_asked_commit(modal_app, monkeypatch, tmp_path):
    older = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD~1"], capture_output=True, text=True,
                           check=True).stdout.strip()
    monkeypatch.setattr(modal_app, "REPO_URL", str(ROOT))
    monkeypatch.setattr(modal_app, "REPO_DIR", str(tmp_path / "repo"))
    monkeypatch.setattr(sys, "path", list(sys.path))
    module = modal_app.checkout(older)
    head = subprocess.run(["git", "-C", str(tmp_path / "repo"), "rev-parse", "HEAD"], capture_output=True, text=True,
                          check=True).stdout.strip()
    assert head == older and hasattr(module, "run_lane")
    # a second call at the same commit keeps the clone
    modal_app.checkout(older)
    assert sys.path.count(str(tmp_path / "repo")) == 1
