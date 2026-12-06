"""CPU neighbor-search adapter tests; no DeepMD installation or GPU needed."""
import importlib.util
import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

_SPEC = importlib.util.spec_from_file_location(
    "profile_neighbors_cli", Path(__file__).with_name("test_dpa4_inference_profile.py")
)
cli = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(cli)


class NeighborAdapterTests(unittest.TestCase):
    def test_scoped_functions_restore_after_success_and_failure(self):
        selector = ModuleType("selector")
        selector._select_neighbor_builder = object()
        nlist = ModuleType("nlist")
        nlist.VesinNeighborList = lambda: "stock DeepMD builder"
        graph = ModuleType("graph")
        graph.vesin_search_ijs = object()
        modules = {
            "deepmd.pt.model.model.sezm_model": selector,
            "deepmd.pt_expt.utils.vesin_neighbor_list": nlist,
            "deepmd.pt_expt.utils.vesin_graph_builder": graph,
        }
        backend_type = type("DeepEval", (), {"__module__": "deepmd.pt.infer.deep_eval"})
        backend = backend_type()
        backend.dp = SimpleNamespace(model={
            "Default": SimpleNamespace(use_self_built_nlist=lambda: True)
        })
        model = SimpleNamespace(deep_eval=backend)
        vesin = ModuleType("vesin")
        vesin.NeighborList = object
        old_selector, old_search = selector._select_neighbor_builder, graph.vesin_search_ijs
        for fail in (False, True):
            with self.subTest(fail=fail), patch.object(cli.torch.version, "hip", "test"), \
                 patch.dict(sys.modules, {"vesin": vesin}), \
                 patch.object(cli.importlib, "import_module", side_effect=modules.__getitem__):
                try:
                    with cli._profile_neighbor_search(model) as report:
                        self.assertTrue(report["runtime_adapter"])
                        self.assertFalse(report["deepmd_source_modified"])
                        self.assertIs(graph.vesin_search_ijs, cli._vesin_cpu_search_ijs)
                        self.assertEqual(selector._select_neighbor_builder(1, "cuda:0"),
                                         "stock DeepMD builder")
                        if fail:
                            raise ValueError("inference failed")
                except ValueError:
                    if not fail:
                        raise
                self.assertIs(selector._select_neighbor_builder, old_selector)
                self.assertIs(graph.vesin_search_ijs, old_search)

    def test_non_hip_never_loads_adapter_dependencies(self):
        with patch.object(cli.torch.version, "hip", None), \
             patch.object(cli.importlib, "import_module") as load:
            with cli._profile_neighbor_search(object()) as report:
                self.assertFalse(report["runtime_adapter"])
            load.assert_not_called()

    def test_missing_vesin_has_actionable_error(self):
        backend_type = type("DeepEval", (), {"__module__": "deepmd.pt.infer.deep_eval"})
        backend = backend_type()
        backend.dp = SimpleNamespace(model={
            "Default": SimpleNamespace(use_self_built_nlist=lambda: True)
        })
        with patch.object(cli.torch.version, "hip", "test"), \
             patch.dict(sys.modules, {"vesin": None}):
            with self.assertRaisesRegex(RuntimeError, "pip install vesin"):
                with cli._profile_neighbor_search(SimpleNamespace(deep_eval=backend)):
                    pass


@unittest.skipUnless(importlib.util.find_spec("vesin"), "install plain vesin for numerical tests")
class VesinSearchTests(unittest.TestCase):
    def test_periodic_pairs_and_geometry_gradients(self):
        # The closest pair crosses the periodic box boundary.
        positions = torch.tensor([[0.1, 0., 0.], [9.9, 0., 0.]],
                                 dtype=torch.float64, requires_grad=True)
        cell = torch.eye(3, dtype=torch.float64, requires_grad=True) * 10
        ii, jj, shifts = cli._vesin_cpu_search_ijs(positions, cell, True, 0.5, "cpu")
        pairs = sorted((int(i), int(j), tuple(s))
                       for i, j, s in zip(ii, jj, shifts.tolist()))
        self.assertEqual(pairs, [(0, 1, (-1, 0, 0)), (1, 0, (1, 0, 0))])
        for tensor in (ii, jj, shifts):
            self.assertEqual(tensor.dtype, torch.int64)
            self.assertFalse(tensor.requires_grad)
        # Only indices are detached; reconstruction from original coords and
        # cell retains the derivative path used for force and virial.
        edge = positions[jj] - positions[ii] + shifts.to(cell.dtype) @ cell
        energy = (edge.square()).sum() / 2
        grad_pos, grad_cell = torch.autograd.grad(energy, (positions, cell))
        torch.testing.assert_close(energy, torch.tensor(0.04, dtype=torch.float64))
        torch.testing.assert_close(grad_pos[:, 0], torch.tensor([0.4, -0.4], dtype=torch.float64))
        self.assertTrue(torch.isfinite(grad_cell).all())
        self.assertGreater(grad_cell.abs().sum().item(), 0)

    def test_nonperiodic_search_matches_bruteforce(self):
        points = np.random.default_rng(42).random((30, 3))
        xyz = torch.tensor(points, dtype=torch.float64)
        ii, jj, shifts = cli._vesin_cpu_search_ijs(xyz, None, False, 0.4, "cpu")
        expected = {(i, j) for i in range(30) for j in range(30)
                    if i != j and np.linalg.norm(points[i] - points[j]) < 0.4}
        self.assertEqual(set(zip(ii.tolist(), jj.tolist())), expected)
        self.assertEqual(shifts.shape, (len(expected), 3))
        self.assertTrue(torch.all(shifts == 0))

    def test_empty_input(self):
        xyz = torch.empty((0, 3), dtype=torch.float64)
        ii, jj, shifts = cli._vesin_cpu_search_ijs(xyz, None, False, 1., "cpu")
        self.assertEqual(ii.shape, (0,))
        self.assertEqual(jj.shape, (0,))
        self.assertEqual(shifts.shape, (0, 3))


if __name__ == "__main__":
    unittest.main()
