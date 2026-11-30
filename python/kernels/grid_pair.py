"""Python seam for the fused grid-pair product (the grid_net pair, section 3 of
the optimize plan).

`SO3GridNet._pair_grid` in the DeepMD checkout calls this with already-flattened
coefficient operands -- ``(N, P, C)`` with ``P = coeff_dim * n_frames`` -- plus the
two projectors, both ``(G, P)``, the from-grid one already transposed.  The kernel
evaluates ``from_grid(to_grid(left) * to_grid(right))`` in one pass and keeps the
grid field in registers.

Every gate here mirrors what the C++ entry checks; anything that does not qualify
returns ``None`` and the caller falls back to the dense einsum composition, so the
model code never has to branch on the fused path.
"""
from __future__ import annotations

import torch

from .native import _extension

#: Slot counts the kernel is instantiated for.  ``P = coeff_dim * n_frames`` is 48
#: for this checkpoint (``coeff_dim = (lmax+1)^2 = 16``, ``n_frames = kmax+1 = 3``).
SUPPORTED_SLOTS = frozenset({48})

_EXTENSION_NAME = "grid_pair"


def grid_pair_available() -> bool:
    """Whether the built extension carries the fused grid-pair entry point."""
    try:
        _extension(_EXTENSION_NAME)
        return True
    except Exception:
        return False


def grid_pair(
    left: torch.Tensor,
    right: torch.Tensor,
    to_grid: torch.Tensor,
    from_grid: torch.Tensor,
):
    """The fused product, or ``None`` when this shape does not qualify.

    ``left``/``right`` are ``(N, P, C)`` fp32 DCU tensors of equal shape with
    ``C % 32 == 0``; ``to_grid`` and ``from_grid`` are ``(G, P)`` fp32.
    """
    if left.dtype is not torch.float32 or left.device.type != "cuda":
        return None
    if left.dim() != 3 or right.shape != left.shape:
        return None
    if left.shape[1] not in SUPPORTED_SLOTS:
        return None
    if left.shape[2] % 32 != 0:
        return None
    if to_grid.dim() != 2 or from_grid.shape != to_grid.shape:
        return None
    if to_grid.shape[1] != left.shape[1]:
        return None
    return _extension(_EXTENSION_NAME).grid_pair(left, right, to_grid, from_grid)


__all__ = ["SUPPORTED_SLOTS", "grid_pair", "grid_pair_available"]
