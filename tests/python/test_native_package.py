"""Package contracts for the native operator module."""
from __future__ import annotations

import importlib
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from setuptools import find_packages

ROOT = Path(__file__).resolve().parents[2]


class NativePackageTests(unittest.TestCase):
    def test_kernels_package_is_discovered(self):
        packages = find_packages(str(ROOT / "python"))
        self.assertIn("kernels", packages)
        self.assertTrue((ROOT / "python" / "kernels" / "linear.py").is_file())
        self.assertTrue((ROOT / "python" / "kernels" / "native.py").is_file())

    def test_removed_kernel_modules_are_gone(self):
        package = ROOT / "python" / "kernels"
        for name in (
            "blockdiag",
            "combine",
            "gie",
            "grid_pair",
            "monomial",
            "rmsnorm",
            "segment",
            "slot",
            "so2_conv",
        ):
            with self.subTest(module=name):
                self.assertFalse((package / f"{name}.py").exists())

    def test_package_exports_only_linear(self):
        with patch.dict(sys.modules, {"tilelang": None}):
            kernels = importlib.import_module("kernels")
        self.assertEqual(kernels.__all__, ["linear", "linear_available"])
        self.assertFalse(hasattr(kernels, "tilelang_ops"))


if __name__ == "__main__":
    unittest.main()
