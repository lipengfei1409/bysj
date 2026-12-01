"""Triton linear numerics versus torch.nn.functional.linear on the DCU.

Covers both kernel variants (the EVEN specialization and the masked path),
the fused-bias epilogue, and the shapes the DPA4 model actually issues.
Timing lives in tools/triton_probe.py / tools/tilelang_probe.py; this file
only pins the numbers.
"""
import unittest

import torch

from kernels.linear import linear, linear_available
from reference.linear import linear as reference_linear

_HAS_HIP_DEVICE = torch.cuda.is_available() and torch.version.hip is not None


@unittest.skipUnless(
    _HAS_HIP_DEVICE and linear_available(),
    "needs a supported DCU with a usable triton build",
)
class TritonLinearNumericsTests(unittest.TestCase):
    def _check(self, m, n, k, bias):
        torch.manual_seed(0)
        x = torch.randn(m, k, device="cuda", dtype=torch.float32)
        weight = torch.randn(n, k, device="cuda", dtype=torch.float32)
        b = torch.randn(n, device="cuda", dtype=torch.float32) if bias else None
        y = linear(x, weight, b)
        expected = torch.nn.functional.linear(x, weight, b)
        torch.testing.assert_close(y, expected, rtol=1e-4, atol=1e-4)
        # the oracle agrees with torch itself on the same device
        torch.testing.assert_close(reference_linear(x, weight, b), expected)

    def test_square_even_shape_with_bias(self):
        # 2048^3 divides by the 64x64x32 tile: the EVEN specialization
        self._check(2048, 2048, 2048, True)

    def test_square_even_shape_without_bias(self):
        self._check(2048, 2048, 2048, False)

    def test_model_slot_rows_shape(self):
        # the dense GEMM the DPA4 model actually issues
        self._check(144000, 384, 384, True)

    def test_model_node_mix_shape(self):
        # 3000 % 64 != 0: the masked variant on the M axis
        self._check(3000, 192, 384, True)

    def test_undivisible_shape(self):
        # nothing divides by the tile: the masked variant on every axis
        self._check(1000, 333, 257, True)
        self._check(1000, 333, 257, False)


if __name__ == "__main__":
    unittest.main()
