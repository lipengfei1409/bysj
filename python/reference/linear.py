"""PyTorch oracle for the Triton linear contract."""
from __future__ import annotations

import torch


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
    """The oracle: ``torch.nn.functional.linear(x, weight, bias)``.

    Same validation contract as the Triton operator, so the two can be
    compared on the same inputs on any device.
    """
    _validate(x, weight, bias)
    return torch.nn.functional.linear(x, weight, bias)
