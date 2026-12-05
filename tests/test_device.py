import pytest

torch = pytest.importorskip("torch")

from ddk.device import check_precision, resolve_device, torch_dtype


def test_auto_resolves_to_available_backend():
    assert resolve_device("auto") in ("cuda", "mps", "cpu")


def test_cpu_always_available():
    assert resolve_device("cpu") == "cpu"


def test_unknown_device_rejected():
    with pytest.raises(ValueError):
        resolve_device("tpu")


@pytest.mark.parametrize("precision", ["int8", "int4"])
@pytest.mark.parametrize("device", ["mps", "cpu"])
def test_quantized_requires_cuda(precision, device):
    with pytest.raises(RuntimeError, match="CUDA"):
        check_precision(precision, device)


def test_fp16_upcast_on_cpu():
    with pytest.warns(UserWarning):
        assert torch_dtype("fp16", "cpu") == torch.float32


def test_fp16_on_mps():
    assert torch_dtype("fp16", "mps") == torch.float16


@pytest.mark.gpu
@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no MPS")
def test_mps_fp16_matmul_runs():
    x = torch.randn(4, 4, device="mps", dtype=torch.float16)
    assert (x @ x).isfinite().all()
