"""Inference-oriented Triton linear layer on supported DCUs: y = x @ W.T + b.

Thin wrapper over ``kernels/linear/linear.py``, the device-side Triton
implementation -- the same layout as the C++ kernels: the implementation
lives under ``kernels/<name>/`` and this module owns validation and the DCU
guard.  setup.py's kernel discovery only counts ``<name>.cpp`` directories,
so the Triton source stays out of the ``kernels._C`` extension build.

The contract is contiguous FP32 tensors: ``x`` is ``(M, K)``, ``weight`` is
``(N, K)`` (torch.nn.Linear layout, ``y = x @ weight.T``), and the optional
``bias`` is ``(N,)``.  Accumulation is FP32 in ``tl.dot``; the DTK stack has
no tf32 lowering path (docs/gemm.md), so the operator is strict-FP32 by
construction.  The tile config and its provenance live with the kernel
(kernels/linear/linear.py: the recorded 64x64x32 w4 s2 GROUP_M=2 champion,
1.02-1.03x rocBLAS on the gfx928 pod).
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import torch

from .native import require_dcu

#: The device-side implementation, loaded from the kernel source tree.
_IMPL_PATH = Path(__file__).resolve().parents[2] / "kernels" / "linear" / "linear.py"


def _load_impl():
    if not _IMPL_PATH.is_file():
        raise FileNotFoundError(f"missing Triton kernel source: {_IMPL_PATH}")
    spec = importlib.util.spec_from_file_location(
        "dcu_kernels_linear_impl", _IMPL_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


try:
    _impl = _load_impl()
    _TRITON_ERROR = _impl._TRITON_ERROR
    _launch_linear = _impl.launch_linear
except Exception as _error:  # pragma: no cover - broken checkout or import
    _impl = None
    _TRITON_ERROR = _error


def _validate(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None) -> None:
    if not isinstance(x, torch.Tensor):
        raise TypeError("linear input must be a tensor")
    if x.dtype != torch.float32:
        raise TypeError("linear requires float32 input")
    if x.ndim != 2:
        raise ValueError("linear input must be 2-D (M, in_features)")
    if min(x.shape) <= 0:
        raise ValueError("linear input dimensions must be positive")
    if not x.is_contiguous():
        raise ValueError("linear input must be contiguous")
    if not isinstance(weight, torch.Tensor):
        raise TypeError("linear weight must be a tensor")
    if weight.dtype != torch.float32:
        raise TypeError("linear weight must be float32")
    if weight.ndim != 2 or min(weight.shape) <= 0:
        raise ValueError("linear weight must be 2-D (out_features, in_features) with positive dimensions")
    if weight.shape[1] != x.shape[1]:
        raise ValueError("linear weight's in_features must match the input")
    if not weight.is_contiguous():
        raise ValueError("linear weight must be contiguous")
    if weight.device != x.device:
        raise ValueError("linear input and weight must share a device")
    if bias is not None:
        if not isinstance(bias, torch.Tensor):
            raise TypeError("linear bias must be a tensor or None")
        if bias.dtype != torch.float32:
            raise TypeError("linear bias must be float32")
        if bias.shape != (weight.shape[0],):
            raise ValueError("linear bias must have shape (out_features,)")
        if bias.device != x.device:
            raise ValueError("linear input and bias must share a device")
        if not bias.is_contiguous():
            raise ValueError("linear bias must be contiguous")


def linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute ``y = x @ weight.T (+ bias)`` with the fused Triton kernel.

    The contract is contiguous FP32 tensors: ``x`` is ``(M, K)``,
    ``weight`` is ``(N, K)`` in torch.nn.Linear layout, and the optional
    ``bias`` is ``(N,)``.  Accumulation is FP32; there is no implicit
    fallback -- a non-DCU environment or a missing triton build raises.
    """
    _validate(x, weight, bias)
    require_dcu(x, weight, bias)
    if _TRITON_ERROR is not None:
        raise RuntimeError(
            "the Triton linear operator needs a usable triton build (the DTK "
            f"environment carries it with torch); import failed: {_TRITON_ERROR!r}"
        )
    return _launch_linear(x, weight, bias)


def linear_available() -> bool:
    """Return whether this process can run the Triton linear on a supported DCU."""
    if _TRITON_ERROR is not None:
        return False
    try:
        require_dcu()
    except Exception:
        return False
    return True


__all__ = ["linear", "linear_available"]
