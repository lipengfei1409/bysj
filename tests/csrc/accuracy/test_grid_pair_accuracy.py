"""Opt-in fused grid-pair accuracy on a supported DCU (the grid_net seam).

The kernel keeps the grid field in registers; the reference is the dense einsum
composition the seam falls back to.  The g sum accumulates in ascending order,
so a repeat call is bitwise identical even though the dense order differs.
`DPA4_DEBUG_GRID_PAIR=1` prints the register, LDS and grid counts of the launch.
"""
import unittest

import torch

from kernels.grid_pair import grid_pair, grid_pair_available
from reference.grid_pair import (
    grid_branch_self_pair,
    grid_pair as reference_grid_pair,
)

_RTOL = 1e-4

_SKIP = ("requires the built grid-pair HIP extension (kernels/grid_pair, "
         "kernels._C.grid_pair) and a supported DCU")


def _check(actual: torch.Tensor, expected: torch.Tensor) -> None:
    scale = float(expected.abs().max())
    torch.testing.assert_close(actual, expected, rtol=_RTOL,
                               atol=_RTOL * max(scale, 1.0))


@unittest.skipUnless(
    grid_pair_available() and torch.cuda.is_available(), _SKIP
)
class GridPairDCUAccuracyTests(unittest.TestCase):
    def test_full_and_partial_node_counts(self):
        # (N, C, G): N=1 single warp, N=7 exercises the dead warps of the last
        # block, 3000 is the production node count, C=192 is the GridBranch
        # width after its projections, C=96 overruns the second 64-lane channel
        # block (the mask path), G=8 is a single staged block.
        for n, c, g in ((1, 64, 152), (7, 64, 152), (3000, 64, 152),
                        (64, 192, 152), (3, 96, 152), (5, 32, 8), (5, 64, 8)):
            with self.subTest(shape=(n, c, g)):
                torch.manual_seed(n * 7 + c)
                left = torch.randn(n, 48, c, device="cuda")
                right = torch.randn(n, 48, c, device="cuda")
                to_grid = torch.randn(g, 48, device="cuda")
                from_grid = torch.randn(g, 48, device="cuda")
                actual = grid_pair(left, right, to_grid, from_grid)
                self.assertEqual(tuple(actual.shape), (n, 48, c))
                _check(actual, reference_grid_pair(left, right, to_grid, from_grid))

    def test_rejected_shapes_return_none(self):
        to_grid = torch.randn(152, 48, device="cuda")
        left = torch.randn(4, 48, 100, device="cuda")  # C % 32 != 0
        self.assertIsNone(grid_pair(left, left.clone(), to_grid, to_grid.clone()))
        narrow = torch.randn(4, 27, 64, device="cuda")  # P not instantiated
        narrow_t = torch.randn(152, 27, device="cuda")
        self.assertIsNone(grid_pair(narrow, narrow.clone(), narrow_t, narrow_t.clone()))
        self.assertIsNone(grid_pair(left.cpu(), left.cpu(), to_grid.cpu(),
                                    to_grid.cpu()))

    def test_repeat_call_is_bitwise_stable(self):
        torch.manual_seed(11)
        left = torch.randn(33, 48, 64, device="cuda")
        right = torch.randn(33, 48, 64, device="cuda")
        to_grid = torch.randn(152, 48, device="cuda")
        from_grid = torch.randn(152, 48, device="cuda")
        first = grid_pair(left, right, to_grid, from_grid)
        second = grid_pair(left, right, to_grid, from_grid)
        self.assertTrue(torch.equal(first, second))

    def test_grid_branch_self_pair_composition(self):
        # The full GridBranch (single-branch) composition the FFN seam serves:
        # chunk -> per-degree projections -> fused pair -> output projection,
        # against the same composition with the dense pair.  d=16 makes the flat
        # slot count D*K equal 48, the instantiated one; C=32 puts the fused
        # kernel on its channel-block mask path.
        n, d, frames, ch = 6, 16, 3, 32
        torch.manual_seed(3)
        query = torch.randn(n, d, 1, 2 * frames * ch, device="cuda")
        weights = [torch.randn(d, ch, ch, device="cuda") for _ in range(3)]
        to_grid = torch.randn(152, 48, device="cuda")
        from_grid = torch.randn(152, 48, device="cuda")
        fused = grid_branch_self_pair(query, *weights, to_grid, from_grid,
                                      frames, pair_fn=grid_pair)
        dense = grid_branch_self_pair(query, *weights, to_grid, from_grid, frames)
        self.assertEqual(tuple(fused.shape), tuple(dense.shape))
        _check(fused, dense)


if __name__ == "__main__":
    unittest.main()
