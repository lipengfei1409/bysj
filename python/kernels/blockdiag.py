"""Block-diagonal mixing GEMM (C7-b).

One launch for the whole diagonal block set: the weight is consumed as stored
-- one flat row-major ``(size, size)`` chunk per diagonal block, each block's
width the real one (blocks may differ in width; nothing is copied or padded) --
and the output is written once instead of being concatenated.

The reverse direction supplies the activation gradient only -- inference freezes
the weights, which is the same boundary the other fused operators draw.
"""

from __future__ import annotations

import torch

from .native import _extension, require_dcu


def blockdiag_available() -> bool:
    """Return whether this process can load both block-diagonal entry points."""
    try:
        require_dcu()
        extension = _extension("blockdiag_gemm")
    except (ImportError, OSError, RuntimeError):
        return False
    return hasattr(extension, "blockdiag_gemm_backward")


def _validate(x: torch.Tensor, weights: torch.Tensor, offsets: torch.Tensor) -> None:
    if x.dim() != 2:
        raise ValueError("x must be (E, ROW)")
    if x.dtype != torch.float32:
        raise TypeError("x must be float32")
    if weights.dim() != 1:
        raise ValueError(
            "weights must be one flat 1-D row-major (size, size) chunk per block")
    if offsets.dtype != torch.int64 or offsets.dim() != 1 or offsets.numel() < 2:
        raise TypeError("offsets must be an int64 (blocks + 1) vector")
    widths = (offsets[1:] - offsets[:-1]).tolist()
    if any(width <= 0 for width in widths):
        raise ValueError("every block width must be positive")
    if int(offsets[0]) != 0 or int(offsets[-1]) != x.shape[1]:
        raise ValueError("offsets must span the activation width")
    needed = sum(width * width for width in widths)
    if weights.numel() != needed:
        raise ValueError(
            f"the flat weight storage holds {weights.numel()} elements; the "
            f"{len(widths)} block(s) of widths {widths} need {needed}")
    if not (x.is_contiguous() and weights.is_contiguous() and offsets.is_contiguous()):
        raise ValueError("inputs must be contiguous")


def blockdiag_gemm(x: torch.Tensor, weights: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
    """``out[e, off+o] = sum_k W_b[o,k] * x[e, off+k]``."""
    _validate(x, weights, offsets)
    require_dcu(x)
    return _extension("blockdiag_gemm").blockdiag_gemm(x, weights, offsets)


def blockdiag_gemm_backward(grad_out: torch.Tensor, weights: torch.Tensor,
                            offsets: torch.Tensor) -> torch.Tensor:
    """``gx[e, off+k] = sum_o W_b[o,k] * gout[e, off+o]``."""
    _validate(grad_out, weights, offsets)
    require_dcu(grad_out)
    return _extension("blockdiag_gemm_backward").blockdiag_gemm_backward(
        grad_out, weights, offsets
    )
