"""Regression tests for DeepPot's integer atom-type input contract."""

import contextlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

import numpy as np

_TOOL = Path(__file__).resolve().parents[2] / "tools" / "bmm_attribution.py"
_SPEC = importlib.util.spec_from_file_location("bmm_attribution", _TOOL)
cli = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(cli)


class BmmAttributionTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "water.npz"
        self.coords = np.arange(9, dtype=np.float64).reshape(1, 3, 3)
        self.cells = (np.eye(3) * 10).reshape(1, 9)
        self.model_types = ["H", "C", "N", "O"]

    def write_input(self, *, types=None, type_map=None, periodic=True):
        arrays = {
            "coords": self.coords,
            "atom_types": np.asarray([[0, 1, 1]], dtype=np.int32) if types is None else types,
        }
        if type_map is not None:
            arrays["type_map"] = np.asarray(type_map)
        if periodic:
            arrays["cells"] = self.cells
        np.savez(self.path, **arrays)

    def read_input(self, explicit=None, model_types=None):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return cli._inputs(
                str(self.path), self.model_types if model_types is None else model_types, explicit
            )

    def test_legacy_water_remaps_to_model_integer_indices(self):
        self.write_input()
        warning = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(warning):
            coords, cells, types = cli._inputs(str(self.path), self.model_types)
        np.testing.assert_array_equal(types, [[3, 0, 0]])
        self.assertEqual(types.dtype, np.dtype(np.int32))
        np.testing.assert_array_equal(coords, self.coords)
        np.testing.assert_array_equal(cells, self.cells)
        self.assertIn("assuming O,H", warning.getvalue())

    def test_embedded_map_works_for_nonwater_inputs(self):
        self.write_input(type_map=["C", "H"])
        _, _, types = self.read_input()
        np.testing.assert_array_equal(types, [[1, 0, 0]])
        # Source arrays must not be overwritten with model indices.
        with np.load(self.path) as data:
            np.testing.assert_array_equal(data["atom_types"], [[0, 1, 1]])

    def test_sidecar_map_is_used_when_npz_has_none(self):
        self.write_input()
        self.path.with_suffix(".metadata.json").write_text(json.dumps({"type_map": ["C", "O"]}))
        _, _, types = self.read_input()
        np.testing.assert_array_equal(types, [[1, 3, 3]])

    def test_cli_map_overrides_embedded_and_sidecar_maps(self):
        self.write_input(type_map=["C", "N"])
        self.path.with_suffix(".metadata.json").write_text(json.dumps({"type_map": ["C", "O"]}))
        _, _, types = self.read_input(" H, O ")
        np.testing.assert_array_equal(types, [[0, 3, 3]])

    def test_embedded_map_has_priority_over_sidecar(self):
        self.write_input(type_map=["O", "H"])
        self.path.with_suffix(".metadata.json").write_text(json.dumps({"type_map": ["C", "O"]}))
        _, _, types = self.read_input()
        np.testing.assert_array_equal(types, [[3, 0, 0]])

    def test_missing_model_element_is_rejected(self):
        self.write_input(type_map=["O", "H"])
        with self.assertRaisesRegex(ValueError, "'O'.*absent"):
            self.read_input(model_types=["H", "C"])

    def test_invalid_indices_fail_before_indexing(self):
        for types in (np.array([-1, 0, 1]), np.array([0, 1, 2])):
            with self.subTest(types=types):
                self.write_input(types=types, type_map=["O", "H"])
                with self.assertRaisesRegex(ValueError, "outside.*input type_map"):
                    self.read_input()

    def test_noninteger_and_empty_types_are_rejected(self):
        for types in (np.array([0.5, 1.0]), np.array(["O", "H"]), np.array([], dtype=int)):
            with self.subTest(types=types):
                self.write_input(types=types, type_map=["O", "H"])
                with self.assertRaisesRegex(ValueError, "nonempty integer array"):
                    self.read_input()

    def test_invalid_type_maps_are_rejected(self):
        self.write_input()
        for labels in ("O,O", "O,", ""):
            with self.subTest(labels=labels):
                with self.assertRaisesRegex(ValueError, "input type_map"):
                    self.read_input(labels)
        with self.assertRaisesRegex(ValueError, "model type_map"):
            self.read_input("O,H", model_types=["O", "O"])

    def test_nonperiodic_input_preserves_none_cell(self):
        self.write_input(types=np.array([0, 1, 1]), type_map=["O", "H"], periodic=False)
        _, cells, types = self.read_input()
        self.assertIsNone(cells)
        np.testing.assert_array_equal(types, [3, 0, 0])

    def test_warmup_and_profile_both_pass_model_indices_to_deep_pot(self):
        self.write_input(type_map=["O", "H"])
        potential = Mock()
        potential.get_type_map.return_value = self.model_types
        profiler = MagicMock()
        profiler.__enter__.return_value = profiler
        profiler.key_averages.return_value = []
        with patch.object(cli, "_load_pot", return_value=potential), \
                patch("torch.profiler.profile", return_value=profiler), \
                contextlib.redirect_stdout(io.StringIO()):
            result = cli.main(["--model", "model.pt", "--input-npz", str(self.path), "--device", "cpu"])
        self.assertEqual(result, 0)
        self.assertEqual(potential.eval.call_count, 2)
        for call in potential.eval.call_args_list:
            np.testing.assert_array_equal(call.args[2], [[3, 0, 0]])
            self.assertEqual(call.args[2].dtype, np.dtype(np.int32))


if __name__ == "__main__":
    unittest.main()
