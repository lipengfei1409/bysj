"""Contracts for the DeepMD-backed DPA4 facade.

The facade is thin on purpose: DeepMD owns the graph, and this module only owns
the lifecycle (``eval`` aliases, ``close``/context manager), the backend name and
the guards for the selectors the project has removed.  The operator-level tests
live next to the operators (``tests/csrc`` and ``tests/python/test_linear.py``).
"""
from __future__ import annotations

import unittest
from unittest import mock

import numpy as np

from model import dpa4
from model.dpa4 import DPA4Model


class _FakeBackend:
    def __init__(self, module_name):
        self.__class__ = type("Backend", (_FakeBackend,), {"__module__": module_name})


class _FakeDeepPot:
    def __init__(self, backend_module="deepmd.pt.infer.deep_eval"):
        self.deep_eval = _FakeBackend(backend_module)
        self.calls = []
        self.closed = False
        self.rcut = 6.0

    def eval(self, coords, cells, atom_types, **kwargs):
        self.calls.append((coords, cells, atom_types, kwargs))
        return {"energy": 1.0, "force": 2.0, "virial": 3.0}

    def get_rcut(self):
        return self.rcut

    def get_type_map(self):
        return ["O", "H"]

    def get_ntypes(self):
        return 2

    def get_model_def_script(self):
        return {"type": "dpa4"}

    def close(self):
        self.closed = True


def _model(fake_pot, **kwargs):
    with mock.patch.object(dpa4, "_create_deep_pot", return_value=fake_pot):
        return DPA4Model("water.pt", **kwargs)


class DPA4ModelFacadeTests(unittest.TestCase):
    def test_eval_forwards_every_argument(self):
        fake = _FakeDeepPot()
        model = _model(fake)
        coords, cells, types = np.zeros((1, 3, 3)), np.zeros((1, 3, 3)), np.zeros((1, 3), dtype=int)
        output = model.eval(coords, cells, types, atomic=True, fparam=[0.5], aparam=[0.1])
        self.assertEqual(output["energy"], 1.0)
        forwarded = fake.calls[0]
        self.assertIs(forwarded[0], coords)
        self.assertIs(forwarded[1], cells)
        self.assertIs(forwarded[2], types)
        self.assertEqual(forwarded[3], {"atomic": True, "fparam": [0.5], "aparam": [0.1]})
        self.assertIs(model.predict.__func__, model.eval.__func__)
        self.assertEqual(model.get_rcut(), 6.0)
        self.assertEqual(model.get_type_map(), ["O", "H"])
        self.assertEqual(model.get_ntypes(), 2)
        self.assertEqual(model.get_model_def_script(), {"type": "dpa4"})

    def test_backend_name_comes_from_the_evaluator_module(self):
        self.assertEqual(_model(_FakeDeepPot()).backend, "pt")
        self.assertEqual(
            _model(_FakeDeepPot("deepmd.pt_expt.infer.deep_eval")).backend, "pt_expt"
        )
        self.assertEqual(_model(_FakeDeepPot("torch")).backend, "unknown")

    def test_default_leaves_deepmd_untouched(self):
        model = _model(_FakeDeepPot())
        self.assertIsNone(model.fused_seams)
        self.assertFalse(hasattr(model, "fused_ops"))

    def test_fused_switch_is_rejected_before_loading(self):
        with mock.patch.object(dpa4, "_create_deep_pot") as create:
            with self.assertRaisesRegex(RuntimeError, "fused operator seams were removed"):
                DPA4Model("water.pt", fused=True)
        create.assert_not_called()

    def test_so2_conv_is_rejected_before_loading(self):
        with mock.patch.object(dpa4, "_create_deep_pot") as create:
            with self.assertRaisesRegex(ValueError, "so2_conv"):
                DPA4Model("water.pt", so2_conv="hip")
        create.assert_not_called()

    def test_removed_selectors_fail_loudly_before_loading(self):
        for keyword in ("tilelang_ops", "native_ops"):
            with self.subTest(keyword=keyword):
                with mock.patch.object(dpa4, "_create_deep_pot") as create:
                    with self.assertRaisesRegex(RuntimeError, f"{keyword} was removed"):
                        DPA4Model("water.pt", **{keyword: ("gie",)})
                create.assert_not_called()

    def test_close_closes_the_pot_once_per_call(self):
        fake = _FakeDeepPot()
        model = _model(fake)
        model.close()
        self.assertTrue(fake.closed)

    def test_context_manager_closes_the_pot(self):
        fake = _FakeDeepPot()
        with _model(fake) as model:
            self.assertIsInstance(model, DPA4Model)
        self.assertTrue(fake.closed)

    def test_repr_names_the_backend(self):
        text = repr(_model(_FakeDeepPot()))
        self.assertIn("model_file='water.pt'", text)
        self.assertIn("backend='pt'", text)


if __name__ == "__main__":
    unittest.main()
