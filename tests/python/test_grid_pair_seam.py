"""Host-side contract for the fused grid-pair seam (the grid_net pair).

Three layers, none needing a DCU: the shim's gates (every miss returns ``None``
so the stock ``_pair_grid`` falls back), the dense oracle the fallback uses, and
the ``fused_deepmd`` binding over a stand-in ``SO3GridNet`` -- the same duck-typed
seam attribute DeepMD's ``BaseGridNet.__init__`` would set.  The stand-in carries
a faithful mini-port of the stock ``_pair_grid``: same gates, same reshapes.
"""
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from kernels.grid_pair import grid_pair, grid_pair_available
from model.fused_deepmd import deepmd_patch, uninstall
from reference.grid_pair import (
    grid_branch_self_pair,
    grid_pair as reference_grid_pair,
)

_ROOT = Path(__file__).resolve().parents[2]


def _projectors(g: int, p: int, seed: int = 0):
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(g, p, generator=gen), torch.randn(g, p, generator=gen)


class ShimGateTests(unittest.TestCase):
    """Every gate miss returns None; nothing may raise."""

    def test_cpu_tensors_are_rejected_as_none(self):
        to_grid, from_grid = _projectors(152, 48)
        left = torch.randn(3, 48, 64)
        self.assertIsNone(grid_pair(left, left.clone(), to_grid, from_grid))

    def test_bad_slot_count_is_rejected(self):
        to_grid, from_grid = _projectors(152, 27)
        left = torch.randn(3, 27, 64)
        self.assertIsNone(grid_pair(left, left.clone(), to_grid, from_grid))

    def test_bad_channel_width_is_rejected(self):
        to_grid, from_grid = _projectors(152, 48)
        left = torch.randn(3, 48, 100)
        self.assertIsNone(grid_pair(left, left.clone(), to_grid, from_grid))

    def test_unequal_operands_and_projectors_are_rejected(self):
        to_grid, from_grid = _projectors(152, 48)
        left = torch.randn(3, 48, 64)
        self.assertIsNone(grid_pair(left, torch.randn(3, 48, 64), to_grid, from_grid))
        self.assertIsNone(grid_pair(left, left.clone(), to_grid, from_grid[:8]))
        self.assertIsNone(grid_pair(left.unsqueeze(0), left.unsqueeze(0).clone(),
                                    to_grid, from_grid))

    def test_available_reports_the_build(self):
        # On a host without the HIP build this is False; on a DCU with
        # `make -C kernels/grid_pair` it is True.  Either way it must not raise.
        self.assertIsInstance(grid_pair_available(), bool)


class OracleTests(unittest.TestCase):
    """The dense einsum composition, checked against a hand-rolled matmul path."""

    def test_dense_oracle_matches_the_matmul_composition(self):
        n, p, c, g = 3, 48, 64, 12
        torch.manual_seed(0)
        # float64: einsum and matmul may lower to different BLAS reduction
        # orders, and an fp32 comparison would be testing the BLAS build
        # rather than the formula.
        left = torch.randn(n, p, c, dtype=torch.float64)
        right = torch.randn(n, p, c, dtype=torch.float64)
        gen = torch.Generator().manual_seed(1)
        to_grid = torch.randn(g, p, generator=gen, dtype=torch.float64)
        from_grid = torch.randn(g, p, generator=gen, dtype=torch.float64)
        lg = torch.matmul(to_grid, left)
        rg = torch.matmul(to_grid, right)
        expected = torch.matmul(from_grid.transpose(0, 1), lg * rg)
        actual = reference_grid_pair(left, right, to_grid, from_grid)
        torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)

    def test_self_pair_composition_falls_back_when_pair_fn_rejects(self):
        n, d, frames, ch = 3, 4, 3, 32
        torch.manual_seed(1)
        query = torch.randn(n, d, 1, 2 * frames * ch)
        weights = [torch.randn(d, ch, ch) for _ in range(3)]
        to_grid, from_grid = _projectors(24, 12, seed=2)
        dense = grid_branch_self_pair(query, *weights, to_grid, from_grid, frames)
        rejected = grid_branch_self_pair(
            query, *weights, to_grid, from_grid, frames,
            pair_fn=lambda *args: None,
        )
        self.assertEqual(tuple(rejected.shape), tuple(dense.shape))
        self.assertTrue(torch.equal(rejected, dense))


class _StandInGridNet(torch.nn.Module):
    """The seam surface of DeepMD's SO3GridNet, nothing more."""

    def __init__(self, op_type="branch", p=48, g=8, frames=3):
        super().__init__()
        self.op_type = op_type
        self.n_frames = frames
        self.projector = SimpleNamespace(to_grid_mat=torch.randn(g, p))
        self._from_grid_t = torch.randn(g, p)
        self._grid_pair_fn = None

    def _pair_grid(self, left, right):
        # Faithful mini-port of the stock seam: same gates, same reshapes.
        if self._grid_pair_fn is None or left.shape[2] != 1:
            return None
        c_wide = left.shape[3] // self.n_frames
        if c_wide % 32 != 0 or left.shape != right.shape:
            return None
        n_batch, coeff_dim = left.shape[0], left.shape[1]
        flat_p = coeff_dim * self.n_frames
        out = self._grid_pair_fn(
            left.reshape(n_batch, flat_p, c_wide),
            right.reshape(n_batch, flat_p, c_wide),
            self.projector.to_grid_mat,
            self._from_grid_t,
        )
        if out is None:
            return None
        return out.reshape(n_batch, coeff_dim, 1, self.n_frames * c_wide)


def _operands(n=2, d=16, frames=3, c=64):
    torch.manual_seed(5)
    left = torch.randn(n, d, 1, frames * c)
    right = torch.randn(n, d, 1, frames * c)
    return left, right


def _patch(model, **kwargs):
    defaults = dict(ops=None, softmax=False, envelope=False, force=False,
                    aggregate=False, pack=False, grid_pair=True, verbose=False)
    defaults.update(kwargs)
    return deepmd_patch(model, **defaults)


class BindingTests(unittest.TestCase):
    """deepmd_patch binds the seam attribute; uninstall puts None back."""

    def setUp(self):
        self.branch_a = _StandInGridNet("branch")
        self.branch_b = _StandInGridNet("branch")
        self.mlp = _StandInGridNet("mlp")
        self.narrow = _StandInGridNet("branch", p=27)
        self.model = torch.nn.Sequential(
            self.branch_a, self.branch_b, self.mlp, self.narrow
        )
        self.fake = lambda left, right, to_grid, from_grid: torch.ones_like(left)

    def tearDown(self):
        uninstall()

    def _bind(self, grid_pair_fn="__unset__", **kwargs):
        defaults = dict(ops=None, softmax=False, envelope=False, force=False,
                        aggregate=False, pack=False, grid_pair=True, verbose=False)
        defaults.update(kwargs)
        defaults["grid_pair_fn"] = (
            self.fake if grid_pair_fn == "__unset__" else grid_pair_fn
        )
        return deepmd_patch(self.model, **defaults)

    def test_branch_instances_bind_and_mlp_does_not(self):
        stats = self._bind()
        self.assertTrue(stats.bound_grid_pair)
        self.assertEqual(stats.grid_pair_targets, 3)
        for standin in (self.branch_a, self.branch_b):
            self.assertIsNotNone(standin._grid_pair_fn)
            self.assertIsNot(standin._grid_pair_fn, self.fake)
        self.assertIsNone(self.mlp._grid_pair_fn)
        self.assertIsNone(self.narrow._grid_pair_fn)

    def test_hit_flows_through_the_stock_gates(self):
        self._bind()
        left, right = _operands()
        out = self.branch_a._pair_grid(left, right)
        self.assertEqual(tuple(out.shape), left.shape)
        self.assertTrue(torch.equal(out, torch.ones(left.shape)))

    def test_shim_rejection_falls_back_to_the_dense_oracle(self):
        rejecting = lambda left, right, to_grid, from_grid: None
        stats = self._bind(grid_pair_fn=rejecting)
        self.assertTrue(stats.bound_grid_pair)
        left, right = _operands()
        out = self.branch_a._pair_grid(left, right)
        flat_l = left.reshape(2, 48, 64)
        flat_r = right.reshape(2, 48, 64)
        to_grid = self.branch_a.projector.to_grid_mat
        from_grid = self.branch_a._from_grid_t
        expected = reference_grid_pair(flat_l, flat_r, to_grid, from_grid)
        torch.testing.assert_close(
            out.reshape(2, 48, 64), expected, rtol=1e-6, atol=1e-6
        )
        self.assertEqual(stats.grid_pair_fallbacks, 1)
        self.assertEqual(stats.grid_pair_hits, 0)

    def test_uninstall_restores_none_everywhere(self):
        self._bind()
        uninstall()
        for standin in (self.branch_a, self.branch_b, self.mlp, self.narrow):
            self.assertIsNone(standin._grid_pair_fn)

    def test_binding_without_the_build_is_a_clean_skip(self):
        # On a DCU with the kernel built, the real shim binds the stand-ins and
        # this test would say nothing; on a host it must skip cleanly.
        if grid_pair_available():
            self.skipTest("the fused grid-pair extension is built on this host")
        stats = self._bind(grid_pair_fn=None)
        self.assertFalse(stats.bound_grid_pair)
        self.assertIsNone(self.branch_a._grid_pair_fn)


class SourceContractTests(unittest.TestCase):
    """The kernel file keeps the invariants the build and the wave64 port need."""

    KERNEL = _ROOT / "kernels" / "grid_pair" / "grid_pair.cpp"

    def test_the_kernel_is_registered_and_hip_native(self):
        kernel = self.KERNEL.read_text()
        self.assertIn("__global__ void __launch_bounds__(kThreads)", kernel)
        self.assertIn("void grid_pair_bind(pybind11::module& m)", kernel)
        self.assertNotIn("<<<", kernel)
        self.assertNotIn("__shfl", kernel)

    def test_struct_fields_are_accessed_through_the_args(self):
        # The device body takes `const GridPairArgs& g`; a bare `left`/`right`/
        # `out` compiles into "use of undeclared identifier" on the DCU (the
        # first build caught exactly that), so the qualified form is pinned.
        kernel = self.KERNEL.read_text()
        self.assertIn("g.left[at]", kernel)
        self.assertIn("g.right[at]", kernel)
        self.assertIn("g.out[base", kernel)
        self.assertNotIn("? left[", kernel)
        self.assertNotIn("? right[", kernel)

    def test_only_the_production_slot_count_is_instantiated(self):
        kernel = self.KERNEL.read_text()
        self.assertIn("grid_pair_body<48>(g)", kernel)
        self.assertIn("grid_pair_kernel_48", kernel)
        self.assertNotIn("grid_pair_body<27>", kernel)
        self.assertNotIn("grid_pair_body<108>", kernel)

    def test_the_kernel_makefile_is_registered(self):
        registry = (_ROOT / "kernels" / "Makefile").read_text()
        self.assertIn("grid_pair", registry)
        self.assertTrue((_ROOT / "kernels" / "grid_pair" / "Makefile").exists())


if __name__ == "__main__":
    unittest.main()
