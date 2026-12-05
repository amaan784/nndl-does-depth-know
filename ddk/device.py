"""Device and precision resolution shared by every run.

Supported backends:
  * cuda: Colab. All precisions (fp16, int8, int4).
  * mps:  Apple Silicon, for local testing. fp16 / fp32 only; bitsandbytes
          quantization is CUDA-only.
  * cpu:  Fallback. fp16 is upcast to fp32 because many CPU kernels lack fp16.
"""

from __future__ import annotations

import warnings

PRECISIONS = ("fp32", "fp16", "int8", "int4")
QUANTIZED = ("int8", "int4")


def available_backends() -> dict[str, bool]:
    import torch

    return {
        "cuda": torch.cuda.is_available(),
        "mps": bool(getattr(torch.backends, "mps", None)) and torch.backends.mps.is_available(),
        "cpu": True,
    }


def resolve_device(preference: str = "auto") -> str:
    """Return 'cuda', 'mps' or 'cpu'. 'auto' picks the first available in that order."""
    backends = available_backends()
    if preference == "auto":
        for name in ("cuda", "mps", "cpu"):
            if backends[name]:
                return name
    if preference not in backends:
        raise ValueError(f"Unknown device {preference!r}; expected auto, cuda, mps or cpu")
    if not backends[preference]:
        raise RuntimeError(f"Device {preference!r} requested but not available")
    return preference


def check_precision(precision: str, device: str) -> None:
    """Fail early when a precision cannot run on a device."""
    if precision not in PRECISIONS:
        raise ValueError(f"Unknown precision {precision!r}; expected one of {PRECISIONS}")
    if precision in QUANTIZED and device != "cuda":
        raise RuntimeError(
            f"{precision} loading uses bitsandbytes, which needs CUDA (got {device!r}). "
            "Run quantized modes on Colab."
        )


def torch_dtype(precision: str, device: str):
    """Compute dtype for model weights / activations.

    Quantized runs keep fp16 compute. On CPU, fp16 is upcast to fp32 with a warning,
    so a CPU run is not numerically identical to a GPU fp16 run.
    """
    import torch

    check_precision(precision, device)
    if precision == "fp32":
        return torch.float32
    if device == "cpu":
        warnings.warn("fp16 requested on CPU; using fp32 instead", stacklevel=2)
        return torch.float32
    return torch.float16
