"""CPU contracts and reference checks for the Triton linear wrapper."""
import importlib
import unittest
from unittest.mock import patch

import torch

from kernels.linear import linear, linear_available
from reference.linear import linear as reference_linear

_linear_module = importlib.import_module("kernels.linear")

_HAS_HIP_DEVICE = torch.cuda.is_available() and torch.version.hip is not None


class LinearReferenceTests(unittest.TestCase):
    def test_reference_matches_functional_linear(self):
        shapes = [
            (8, 3, 5),
            (2048, 384, 384),  # the model's slot-rows shape, CPU-sized sample
            (17, 129, 65),  # nothing divides by the tile: the masked contract
        ]
        for m, k, n in shapes:
            for bias in (True, False):
                with self.subTest(shape=(m, k, n), bias=bias):
                    torch.manual_seed(0)
                    x = torch.randn(m, k, dtype=torch.float32)
                    weight = torch.randn(n, k, dtype=torch.float32)
                    b = torch.randn(n, dtype=torch.float32) if bias else None
                    expected = x @ weight.t() + (b if bias else 0.0)
                    # hand-composed vs F.linear differ by accumulation
                    # order at K=384 (~3e-5): allow that, nothing more
                    torch.testing.assert_close(
                        reference_linear(x, weight, b), expected,
                        rtol=1e-4, atol=1e-4)

    def test_reference_rejects_invalid_inputs(self):
        with self.assertRaisesRegex(TypeError, "input must be a tensor"):
            reference_linear(None, torch.ones(2, 3))
        with self.assertRaisesRegex(TypeError, "float32"):
            reference_linear(torch.ones(2, 3, dtype=torch.float64), torch.ones(4, 3))
        with self.assertRaisesRegex(ValueError, "2-D"):
            reference_linear(torch.ones(2, 3, 4), torch.ones(5, 12))
        with self.assertRaisesRegex(ValueError, "positive"):
            reference_linear(torch.empty(2, 0), torch.ones(4, 0))
        with self.assertRaisesRegex(ValueError, "contiguous"):
            reference_linear(torch.ones(3, 5).t(), torch.ones(4, 5))
        with self.assertRaisesRegex(ValueError, "in_features must match"):
            reference_linear(torch.ones(2, 3), torch.ones(4, 5))
        with self.assertRaisesRegex(ValueError, "share a device"):
            reference_linear(torch.ones(2, 3), torch.ones(4, 3, device="meta"))
        with self.assertRaisesRegex(ValueError, "bias must have shape"):
            reference_linear(torch.ones(2, 3), torch.ones(4, 3), torch.ones(5))
        with self.assertRaisesRegex(TypeError, "bias must be a tensor"):
            reference_linear(torch.ones(2, 3), torch.ones(4, 3), 0.5)


class LinearWrapperTests(unittest.TestCase):
    def test_invalid_contracts_fail_before_dcu_check(self):
        # Validation runs before any DCU/triton touch, so the same
        # TypeError/ValueError surface reaches a CPU host.
        with self.assertRaisesRegex(TypeError, "input must be a tensor"):
            linear(None, torch.ones(4, 3))
        with self.assertRaisesRegex(TypeError, "float32"):
            linear(torch.ones(2, 3, dtype=torch.float64), torch.ones(4, 3))
        with self.assertRaisesRegex(ValueError, "2-D"):
            linear(torch.ones(2, 3, 4), torch.ones(5, 12))
        with self.assertRaisesRegex(ValueError, "contiguous"):
            linear(torch.ones(3, 5).t(), torch.ones(4, 5))
        with self.assertRaisesRegex(ValueError, "in_features must match"):
            linear(torch.ones(2, 3), torch.ones(4, 5))
        with self.assertRaisesRegex(ValueError, "bias must have shape"):
            linear(torch.ones(2, 3), torch.ones(4, 3), torch.ones(5))

    def test_cpu_tensor_reaches_dcu_guard_after_validation(self):
        with patch.object(
            _linear_module,
            "require_dcu",
            side_effect=RuntimeError("DCU unavailable"),
        ):
            with self.assertRaisesRegex(RuntimeError, "DCU unavailable"):
                linear(torch.ones(2, 3), torch.ones(4, 3))

    def test_missing_triton_reports_after_dcu_guard(self):
        # On a DCU without a usable triton the failure is explicit, not a
        # silent fallback: the require_dcu gate runs first, then the import
        # error surfaces with its cause.
        with patch.object(
            _linear_module,
            "require_dcu",
            return_value=torch.device("cpu"),
        ), patch.object(
            _linear_module,
            "_TRITON_ERROR",
            RuntimeError("no triton"),
        ):
            with self.assertRaisesRegex(RuntimeError, "triton"):
                linear(torch.ones(2, 3), torch.ones(4, 3))

    @unittest.skipIf(
        _HAS_HIP_DEVICE,
        "on a DCU host the operator is available there",
    )
    def test_available_false_without_dcu(self):
        self.assertFalse(linear_available())


if __name__ == "__main__":
    unittest.main()
