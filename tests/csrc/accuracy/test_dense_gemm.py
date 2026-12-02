"""DCU accuracy tests for the ordinary dense GEMM (`kernels/gemm/gemm.cpp`).

The kernel is built into the extension from `kernels/gemm/gemm.cpp`, which carries its
own Python binding (`gemm_bind`); it also builds standalone with `kernels/gemm/Makefile`.  This kernel is the yardstick the model's GEMM shapes are measured
against, so it has to be right on the same shapes and against the same reference --
`torch.matmul`, which is rocBLAS on the device.  The store is direct, so m and n
must be multiples of the selected tile (the entry guards; ragged shapes are
rejected), while k is arbitrary (the stager zero-fills past it).
"""
import unittest

import torch

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "python"))
from kernels.native import _extension  # noqa: E402

try:
    _extension("gemm")
    _AVAILABLE = True
except Exception:  # noqa: BLE001 - a host build has no extension
    _AVAILABLE = False


def _launch_dense(a, b):
    """`d = a @ b` through the dense kernel; the addend defaults to zeros."""
    m, n = a.shape[0], b.shape[1]
    c = torch.zeros((m, n), device=a.device, dtype=a.dtype)
    d = torch.empty((m, n), device=a.device, dtype=a.dtype)
    return _extension("gemm").gemm(a, b, c, d)


def _launch_tile(a, b, block_m, block_n, block_k):
    """Same, with an explicit compiled tile (block shape from kTiles)."""
    m, n = a.shape[0], b.shape[1]
    c = torch.zeros((m, n), device=a.device, dtype=a.dtype)
    d = torch.empty((m, n), device=a.device, dtype=a.dtype)
    return _extension("gemm").gemm(a, b, c, d, block_m, block_n, block_k)

_SKIP = ("requires the built dense GEMM (kernels._C.gemm, from "
         "kernels/gemm/gemm.cpp) and a supported DCU")

#: Tile-multiple shapes (m a multiple of 128, n of 64 for the default tile),
#: with ragged k for the zero-fill path.
SHAPES = (
    (128, 64, 8),
    (128, 64, 1),
    (128, 128, 128),
    (256, 512, 256),
    (512, 512, 512),
    (1024, 1024, 1024),
    (2048, 2048, 2048),
    (2048, 512, 2048),
    (512, 2048, 512),
)

#: Ragged shapes: m or n not a tile multiple, which the entry rejects.
RAGGED_SHAPES = (
    (1, 1, 1),
    (17, 33, 5),
    (63, 65, 7),
    (100, 100, 100),
    (129, 257, 33),
)


def _check(m: int, n: int, k: int, seed: int = 0, rtol: float = 1e-4) -> None:
    torch.manual_seed(seed)
    a = torch.randn(m, k, device="cuda")
    b = torch.randn(k, n, device="cuda")
    c = _launch_dense(a, b)
    torch.cuda.synchronize()
    expected = a @ b
    scale = float(expected.abs().max())
    torch.testing.assert_close(c, expected, rtol=rtol, atol=rtol * max(scale, 1.0))


def _check_batched(batch: int, m: int, n: int, k: int, seed: int = 0,
                   rtol: float = 1e-4) -> None:
    """Batched form: d[b] = a[b] @ b[b] + c[b] through the same entry."""
    torch.manual_seed(seed)
    a = torch.randn(batch, m, k, device="cuda")
    b = torch.randn(batch, k, n, device="cuda")
    c = torch.zeros(batch, m, n, device="cuda")
    d = torch.empty_like(c)
    d = _extension("gemm").gemm(a, b, c, d)
    torch.cuda.synchronize()
    expected = torch.baddbmm(c, a, b)
    scale = float(expected.abs().max())
    torch.testing.assert_close(d, expected, rtol=rtol, atol=rtol * max(scale, 1.0))


@unittest.skipUnless(_AVAILABLE and torch.cuda.is_available(), _SKIP)
class DenseGemmAccuracyTests(unittest.TestCase):
    def test_tile_filling_shapes_match_rocblas(self) -> None:
        for m, n, k in SHAPES:
            with self.subTest(shape=(m, n, k)):
                _check(m, n, k)

    def test_ragged_shapes_are_rejected(self) -> None:
        # The store is direct with no edge predicates; the entry guards.
        for m, n, k in RAGGED_SHAPES:
            with self.subTest(shape=(m, n, k)):
                a = torch.zeros(m, k, device="cuda")
                b = torch.zeros(k, n, device="cuda")
                with self.assertRaises(RuntimeError):
                    _launch_dense(a, b)

    def test_the_128x128_tile_matches_rocblas(self) -> None:
        # The col_groups=2 tile: its direct store was never covered and
        # carried a wrong-column (missing wave_col0) bug until 12-02.  The
        # full-tile shape exercises the direct store, the ragged one the
        # edge slab + bounds-checked copy.
        for m, n, k in ((256, 256, 64), (256, 128, 33)):
            with self.subTest(shape=(m, n, k)):
                torch.manual_seed(0)
                a = torch.randn(m, k, device="cuda")
                b = torch.randn(k, n, device="cuda")
                d = _launch_tile(a, b, 128, 128, 8)
                expected = a @ b
                scale = float(expected.abs().max())
                torch.testing.assert_close(d, expected, rtol=1e-4,
                                           atol=1e-4 * max(scale, 1.0))

    def test_batched_gemm_matches_baddbmm(self) -> None:
        for batch, m, n, k in ((2, 128, 128, 64), (5, 128, 64, 48), (3, 128, 64, 1)):
            with self.subTest(shape=(batch, m, n, k)):
                _check_batched(batch, m, n, k)

    def test_batched_shared_operands_and_rejection(self) -> None:
        # a/c 2-D shared across the batch, b per-batch: one weight book each.
        torch.manual_seed(3)
        a = torch.randn(128, 48, device="cuda")
        b = torch.randn(4, 48, 64, device="cuda")
        c = torch.randn(128, 64, device="cuda")
        d = torch.empty(4, 128, 64, device="cuda")
        d = _extension("gemm").gemm(a, b, c, d)
        torch.cuda.synchronize()
        expected = torch.baddbmm(c, a.expand(4, 128, 48), b)
        scale = float(expected.abs().max())
        torch.testing.assert_close(d, expected, rtol=1e-4, atol=1e-4 * max(scale, 1.0))
        # disagreeing batch counts are rejected
        with self.assertRaises(RuntimeError):
            _extension("gemm").gemm(torch.randn(2, 8, 8, device="cuda"),
                                    torch.randn(3, 8, 8, device="cuda"),
                                    torch.zeros(2, 8, 8, device="cuda"),
                                    torch.empty(2, 8, 8, device="cuda"))

    def test_the_result_does_not_depend_on_the_launch_order(self) -> None:
        m, n, k = 128, 128, 64
        torch.manual_seed(7)
        a = torch.randn(m, k, device="cuda")
        b = torch.randn(k, n, device="cuda")
        first = _launch_dense(a, b).clone()
        second = _launch_dense(a, b)
        torch.testing.assert_close(second, first, rtol=0, atol=0)

    def test_a_mismatched_k_is_rejected(self) -> None:
        a = torch.zeros(128, 16, device="cuda")
        b = torch.zeros(8, 64, device="cuda")
        with self.assertRaises(RuntimeError):
            _launch_dense(a, b)

    def test_the_output_is_a_fresh_tensor(self) -> None:
        a = torch.randn(128, 64, device="cuda")
        b = torch.randn(64, 64, device="cuda")
        c = _launch_dense(a, b)
        self.assertEqual(c.shape, (128, 64))
        self.assertIsNot(c, a)
        self.assertIsNot(c, b)


if __name__ == "__main__":
    unittest.main()
