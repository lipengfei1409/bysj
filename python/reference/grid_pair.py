"""PyTorch oracle for the fused grid-pair contract: the dense einsum composition
the seam falls back to, written out so the tests compare against the same math
the kernel accelerates."""
from __future__ import annotations

import torch


def grid_pair(
    left: torch.Tensor,
    right: torch.Tensor,
    to_grid: torch.Tensor,
    from_grid: torch.Tensor,
) -> torch.Tensor:
    """``from_grid(to_grid(left) * to_grid(right))`` with ``(N, P, C)`` operands.

    ``to_grid`` and ``from_grid`` are both ``(G, P)``; the from-grid matrix arrives
    already transposed to grid-point row-major, matching the kernel's inputs.
    """
    lg = torch.einsum("gp,npc->ngc", to_grid, left)
    rg = torch.einsum("gp,npc->ngc", to_grid, right)
    return torch.einsum("gp,ngc->npc", from_grid, lg * rg)


def project_frames(
    coeff: torch.Tensor, weight: torch.Tensor, n_frames: int
) -> torch.Tensor:
    """Per-degree channel map over ``(N, D, F, K*C)`` with weight ``(D, C_out, C_in)``.

    The same ``_project_frames`` composition GridBranch wraps around the pair
    product: the frame axis folds the channel axis into per-degree matrices, so
    the projections commute with the grid projection and stay at coefficient
    resolution.
    """
    n_batch, coeff_dim, n_focus, width = coeff.shape
    channels = width // n_frames
    projected = torch.einsum(
        "ndfki,doi->ndfko",
        coeff.reshape(n_batch, coeff_dim, n_focus, n_frames, channels),
        weight,
    )
    return projected.reshape(
        n_batch, coeff_dim, n_focus, n_frames * projected.shape[-1]
    )


def grid_branch_self_pair(
    query: torch.Tensor,
    left_weight: torch.Tensor,
    right_weight: torch.Tensor,
    out_weight: torch.Tensor,
    to_grid: torch.Tensor,
    from_grid: torch.Tensor,
    n_frames: int,
    pair_fn=grid_pair,
) -> torch.Tensor:
    """The GridBranch (single-branch) composition the FFN seam serves.

    ``query`` is the so3-linear output in ``(N, D, F, 2*K*C)`` layout: mode='self'
    chunks it into two operands, each passes its per-degree channel projection,
    then the fused (or dense) pair product, then the output projection.  ``pair_fn``
    switches between the dense oracle and the kernel shim, which is exactly the
    choice ``SO3GridNet._pair_grid`` makes.
    """
    left, right = torch.chunk(query, chunks=2, dim=-1)
    left = project_frames(left, left_weight, n_frames)
    right = project_frames(right, right_weight, n_frames)
    n_batch, coeff_dim, n_focus, width = left.shape
    channels = width // n_frames
    flat_p = coeff_dim * n_frames
    coeff = pair_fn(
        left.reshape(n_batch, flat_p, channels),
        right.reshape(n_batch, flat_p, channels),
        to_grid,
        from_grid,
    )
    if coeff is None:
        coeff = grid_pair(
            left.reshape(n_batch, flat_p, channels),
            right.reshape(n_batch, flat_p, channels),
            to_grid,
            from_grid,
        )
    coeff = coeff.reshape(n_batch, coeff_dim, n_focus, width)
    return project_frames(coeff, out_weight, n_frames)


__all__ = ["grid_branch_self_pair", "grid_pair", "project_frames"]
