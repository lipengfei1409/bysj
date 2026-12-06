"""Host-side regression tests for the three profiling scenarios."""
import contextlib
import importlib.util
import io
import json
import tempfile
import unittest
import sys
import zipfile
from types import ModuleType
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import numpy as np

_SPEC = importlib.util.spec_from_file_location(
    "dpa4_profile_cli", Path(__file__).with_name("test_dpa4_inference_profile.py")
)
cli = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(cli)


class ProfileContracts(unittest.TestCase):
    def test_cli_defaults_select_fixed_input_and_warmup(self):
        args = cli.build_parser().parse_args([
            "dpa4", "--model-file", "m.pt", "--input-npz", "s.npz",
            "--output-dir", "out",
        ])
        self.assertTrue(getattr(args, "auto_size", False))
        self.assertEqual(args.memory_fraction, 0.70)
        self.assertEqual(getattr(args, "warmup", None), 5)
        self.assertFalse(args.no_profile)
        self.assertFalse(args.compile)
        self.assertEqual(args.iterations, 10)
        self.assertFalse(hasattr(args, "with_stack"))

    def test_compile_is_an_opt_in_direct_dpa4_switch(self):
        args = cli.build_parser().parse_args([
            "dpa4", "--model-file", "m.pt", "--input-npz", "s.npz",
            "--output-dir", "out", "--compile",
        ])
        self.assertTrue(args.compile)
        lammps_args = cli.build_parser().parse_args([
            "lammps", "--model-file", "m.pt2", "--data-file", "s.data",
            "--lammps-input", "in", "--lammps-exe", "lmp", "--gpu-ids", "0",
            "--output-dir", "out",
        ])
        self.assertFalse(hasattr(lammps_args, "compile"))

    def test_no_profile_mode_is_explicit(self):
        args = cli.build_parser().parse_args([
            "dpa4", "--model-file", "m.pt", "--input-npz", "s.npz",
            "--output-dir", "out", "--no-profile", "--iterations", "3",
        ])
        self.assertTrue(args.no_profile)
        self.assertEqual(args.iterations, 3)

    def test_fixed_input_never_runs_sizing(self):
        source = (np.zeros((1, 2, 3)), np.zeros((1, 2), dtype=np.int32), np.eye(3).reshape(1, 9))
        args = SimpleNamespace(auto_size=False, max_atoms=0)
        with patch.object(cli, "_choose_large_system", side_effect=AssertionError("sizing")):
            result, replicas, report = cli._prepare_direct_system(None, source, args)
        self.assertIs(result, source)
        self.assertEqual(replicas, (1, 1, 1))
        self.assertEqual(report["selected_atoms"], 2)
        args.max_atoms = 1
        with self.assertRaisesRegex(ValueError, "max-atoms"):
            cli._prepare_direct_system(None, source, args)

    def test_explicit_warmup_finishes_before_capture(self):
        model = Mock()
        model.eval.return_value = (np.zeros(1), np.zeros((1, 3)), np.zeros(9))
        system = ("coords", "types", "cell")
        with patch.object(cli.torch.cuda, "synchronize") as sync:
            cli._warmup_model(model, system, "cuda:0", 5)
        self.assertEqual(model.eval.call_count, 5)
        model.eval.assert_called_with("coords", "cell", "types")
        sync.assert_called_once_with("cuda:0")

    def test_bmm_attribution_groups_by_op_shape_and_both_deepmd_backends(self):
        shape = [[2, 3, 4], [2, 4, 5]]
        profiler = Mock()
        profiler.key_averages.return_value = [
            SimpleNamespace(key="aten::bmm", count=2, input_shapes=shape,
                            stack=["/site/deepmd/pt/model/so2.py:123"]),
            SimpleNamespace(key="aten::bmm", count=3, input_shapes=shape,
                            stack=["/site/deepmd/pt/model/so2.py:123"]),
            SimpleNamespace(key="aten::bmm", count=1, input_shapes=shape,
                            stack=["/site/deepmd/pt_expt/model/so3.py:45"]),
            SimpleNamespace(key="aten::mm", count=1, input_shapes=[[3, 4], [4, 5]],
                            stack=[]),
            SimpleNamespace(key="aten::add", count=99),
        ]
        report = cli._bmm_attribution(profiler)
        self.assertEqual(report["calls"], 7)
        self.assertEqual(report["stacked_calls"], 6)
        self.assertEqual(len(report["sites"]), 3)
        self.assertEqual(report["sites"][0]["calls"], 5)
        self.assertEqual(report["sites"][0]["input_shapes"], shape)
        self.assertEqual(report["sites"][-1]["source"], "?")
        json.dumps(report)
        profiler.key_averages.assert_called_once_with(
            group_by_input_shape=True, group_by_stack_n=8
        )

    def test_bmm_attribution_is_opt_in_and_requires_a_profile(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "model.pt"
            model.touch()
            data = Path(tmp) / "input.npz"
            np.savez(data, coords=np.zeros((1, 2, 3)), atom_types=np.zeros(2, dtype=np.int32))
            command = ["dpa4", "--model-file", str(model), "--input-npz", str(data),
                       "--output-dir", str(Path(tmp) / "out")]
            self.assertFalse(cli.build_parser().parse_args(command).bmm_attribution)
            error = io.StringIO()
            with contextlib.redirect_stderr(error), patch.object(cli, "_run_dpa4") as run:
                self.assertEqual(cli.main(command + ["--bmm-attribution", "--no-profile"]), 1)
            run.assert_not_called()
            self.assertIn("--bmm-attribution requires profiling", error.getvalue())

    def test_trace_requires_actual_kernels_and_summarizes_by_rank(self):
        with tempfile.TemporaryDirectory() as tmp:
            trace = Path(tmp) / "rank0.json"
            trace.write_text(json.dumps({"traceEvents": [
                {"ph": "X", "cat": "cpu_op", "name": "aten::mul", "dur": 20},
                {"ph": "X", "cat": "kernel", "name": "original_deepmd_kernel", "dur": 4},
                {"ph": "X", "cat": "kernel", "name": "original_deepmd_kernel", "dur": 6},
            ]}))
            result = cli._summarize_trace(trace)
            self.assertEqual(result["device_kernel_calls"], 2)
            self.assertEqual(result["top_device_kernels"][0]["duration_us"], 10)
            self.assertNotIn("native_execution", result)
            trace.write_text('{"traceEvents": []}')
            with self.assertRaisesRegex(RuntimeError, "device kernel"):
                cli._summarize_trace(trace)

    def test_lammps_checks_each_rank_and_completed_window(self):
        with tempfile.TemporaryDirectory() as tmp:
            stem = Path(tmp) / "profile"
            trace = Path(f"{stem}_rank0_gpu0.json")
            trace.write_text(json.dumps({"traceEvents": [
                {"ph": "X", "cat": "kernel", "name": "compute", "dur": 10}
            ]}))
            Path(str(trace) + ".summary.json").write_text(json.dumps({
                "complete": True, "aborted": False, "captured_calls": 10,
                "skip_calls": 5, "active_calls": 10,
            }))
            result = cli._collect_lammps_profiles(stem, 1, 5, 10)
            self.assertEqual(len(result), 1)
            with self.assertRaisesRegex(RuntimeError, "rank 1"):
                cli._collect_lammps_profiles(stem, 2, 5, 10)
            Path(str(trace) + ".summary.json").write_text('{"complete": false}')
            with self.assertRaisesRegex(RuntimeError, "incomplete"):
                cli._collect_lammps_profiles(stem, 1, 5, 10)

    def test_lammps_defaults_are_real_md_with_bounded_capture(self):
        args = cli.build_parser().parse_args([
            "lammps", "--model-file", "m.pt2", "--data-file", "s.data",
            "--lammps-input", "in", "--lammps-exe", "lmp", "--gpu-ids", "0",
            "--output-dir", "out",
        ])
        self.assertEqual(args.steps, 20)
        self.assertEqual(getattr(args, "profile_skip", None), 5)
        self.assertEqual(getattr(args, "profile_calls", None), 10)
        template = cli.WATER_TEMPLATE_TEXT
        self.assertIn("fix integrate all nve", template)
        self.assertIn("timestep 0.25", template)
        self.assertIn("velocity all create 300.0 20261113", template)
        self.assertIn("dump trajectory all custom 1 trajectory.lammpstrj id type x y z", template)

    def test_geometry_styles_and_image_flags(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "system.data"
            for style, row in [
                ("atomic", "1 2 0.2 0.3 0.4 1 -1 2"),
                ("charge", "1 2 -0.8 0.2 0.3 0.4 1 -1 2"),
                ("full", "1 7 2 -0.8 0.2 0.3 0.4 1 -1 2"),
            ]:
                with self.subTest(style=style):
                    path.write_text(f"1 atoms\n0 3 xlo xhi\n0 4 ylo yhi\n0 5 zlo zhi\n\nAtoms # {style}\n\n{row}\n")
                    coords, types, _ = cli._read_lammps_system(path)
                    np.testing.assert_allclose(coords[0, 0], [0.2, 0.3, 0.4])
                    self.assertEqual(types[0, 0], 1)
            path.write_text("1 atoms\n0 3 xlo xhi\n0 4 ylo yhi\n0 5 zlo zhi\n\nAtoms # sphere\n\n1 2 1 1 0 0 0\n")
            with self.assertRaisesRegex(ValueError, "atom style"):
                cli._read_lammps_system(path)

    def test_world_size_matches_gpu_count(self):
        args = cli.build_parser().parse_args([
            "lammps", "--model-file", "m.pt2", "--data-file", "s.data",
            "--lammps-input", "in", "--lammps-exe", "lmp", "--gpu-ids", "0,1",
            "--world-size", "2", "--output-dir", "out",
        ])
        self.assertEqual(cli._lammps_rank_count(args), 2)
        args.world_size = 4
        with self.assertRaisesRegex(ValueError, "world-size"):
            cli._lammps_rank_count(args)

    def test_gpu_selection_preserves_existing_allocation(self):
        self.assertEqual(cli._gpu_visibility((0, 1), {"HIP_VISIBLE_DEVICES": "4,5"}), "4,5")
        self.assertEqual(cli._gpu_visibility((1,), {"CUDA_VISIBLE_DEVICES": "4,5"}), "5")
        self.assertEqual(cli._gpu_visibility((0, 2), {}), "0,2")
        with self.assertRaisesRegex(ValueError, "visibility"):
            cli._gpu_visibility((0,), {"HIP_VISIBLE_DEVICES": "4,5", "CUDA_VISIBLE_DEVICES": "0,1"})

    def test_autosizing_rejects_successful_probe_over_memory_budget(self):
        source = (np.zeros((1, 1, 3)), np.zeros((1, 1), dtype=np.int32), np.eye(3).reshape(1, 9))
        args = SimpleNamespace(device="cuda:0", max_atoms=10, memory_fraction=0.70)
        with patch.object(cli.torch.cuda, "mem_get_info", return_value=(1000000, 1000000)), \
             patch.object(cli.torch.cuda, "empty_cache"), \
             patch.object(cli, "_memory_delta_for_inference", side_effect=[65536, 900000, 500000]), \
             patch.object(cli, "_MAX_SIZING_PROBES", 2):
            selected, _, report = cli._choose_large_system(Mock(), source, args)
        self.assertEqual(selected[0].shape[1], 7)
        self.assertLessEqual(report["selected_peak_increment_bytes"], report["memory_budget_bytes"])
        self.assertEqual(report["sizing_probes"][1]["status"], "over_budget")

    def test_autosizing_does_not_hide_operator_errors(self):
        source = (np.zeros((1, 1, 3)), np.zeros((1, 1), dtype=np.int32), np.eye(3).reshape(1, 9))
        args = SimpleNamespace(device="cuda:0", max_atoms=10, memory_fraction=0.70)
        with patch.object(cli.torch.cuda, "mem_get_info", return_value=(1000000, 1000000)), \
             patch.object(cli.torch.cuda, "empty_cache"), \
             patch.object(cli, "_memory_delta_for_inference", side_effect=[65536, ValueError("operator bug")]):
            with self.assertRaisesRegex(ValueError, "operator bug"):
                cli._choose_large_system(Mock(), source, args)

    def test_direct_constructor_uses_original_deepmd_for_both_backends(self):
        args = SimpleNamespace(device="cuda:1", model_file=Path("model.pt"), compile=True)
        for backend in ("pt", "pt_expt"):
            with self.subTest(backend=backend):
                backend_type = type("DeepEval", (), {"__module__": f"deepmd.{backend}.infer.deep_eval"})
                expected = SimpleNamespace(deep_eval=backend_type())
                def create(path, **kwargs):
                    self.assertEqual(path, "model.pt")
                    self.assertEqual(kwargs, {"auto_batch_size": False})
                    self.assertEqual(cli.os.environ["DEVICE"], "cuda")
                    self.assertEqual(cli.os.environ["LOCAL_RANK"], "1")
                    self.assertEqual(
                        cli.os.environ["DP_COMPILE_INFER"],
                        "1" if args.compile else "0",
                    )
                    return expected
                package = ModuleType("deepmd")
                infer = ModuleType("deepmd.infer")
                infer.DeepPot = Mock(side_effect=create)
                with patch.dict(sys.modules, {"deepmd": package, "deepmd.infer": infer}), \
                     patch.object(cli, "_loaded_deepmd_device_modules", return_value=[]), \
                     patch.dict(
                         cli.os.environ,
                         {"DEVICE": "cpu", "LOCAL_RANK": "7", "DP_COMPILE_INFER": "shell-value"},
                     ):
                    actual = cli._construct_deepmd_model(args)
                    self.assertIs(actual, expected)
                    self.assertEqual(cli._deepmd_backend_name(actual), backend)
                    self.assertEqual(cli.os.environ["DEVICE"], "cpu")
                    self.assertEqual(cli.os.environ["LOCAL_RANK"], "7")
                    self.assertEqual(cli.os.environ["DP_COMPILE_INFER"], "shell-value")
                    args.compile = False
                    cli.os.environ.pop("DP_COMPILE_INFER", None)
                    actual = cli._construct_deepmd_model(args)
                    self.assertIs(actual, expected)
                    self.assertEqual(cli.os.environ["DEVICE"], "cpu")
                    self.assertEqual(cli.os.environ["LOCAL_RANK"], "7")
                    self.assertNotIn("DP_COMPILE_INFER", cli.os.environ)
                self.assertEqual(infer.DeepPot.call_count, 2)

    def test_direct_cli_does_not_offer_native_patches(self):
        args = cli.build_parser().parse_args([
            "dpa4", "--model-file", "m.pt", "--input-npz", "s.npz",
            "--output-dir", "out",
        ])
        self.assertFalse(hasattr(args, "native_ops"))

    def test_triton_levels_are_opt_in_direct_dpa4_switches(self):
        args = cli.build_parser().parse_args([
            "dpa4", "--model-file", "m.pt", "--input-npz", "s.npz",
            "--output-dir", "out",
        ])
        self.assertIsNone(args.triton_infer)
        self.assertIsNone(args.triton_train)
        args = cli.build_parser().parse_args([
            "dpa4", "--model-file", "m.pt", "--input-npz", "s.npz",
            "--output-dir", "out", "--triton-infer", "2", "--triton-train", "1",
        ])
        self.assertEqual(args.triton_infer, 2)
        self.assertEqual(args.triton_train, 1)
        lammps_args = cli.build_parser().parse_args([
            "lammps", "--model-file", "m.pt2", "--data-file", "s.data",
            "--lammps-input", "in", "--lammps-exe", "lmp", "--gpu-ids", "0",
            "--output-dir", "out",
        ])
        self.assertFalse(hasattr(lammps_args, "triton_infer"))

    def test_triton_report_distinguishes_cli_environment_and_unset(self):
        with patch.dict(cli.os.environ, {}, clear=False):
            cli.os.environ.pop("DP_TRITON_INFER", None)
            cli.os.environ.pop("DP_TRITON_TRAIN", None)
            report = cli._triton_report(SimpleNamespace(triton_infer=None, triton_train=None))
            self.assertEqual(report["DP_TRITON_INFER"], {"level": None, "source": "unset"})
            cli.os.environ["DP_TRITON_INFER"] = "1"
            report = cli._triton_report(SimpleNamespace(triton_infer=None, triton_train=None))
            self.assertEqual(report["DP_TRITON_INFER"], {"level": 1, "source": "environment"})
            report = cli._triton_report(SimpleNamespace(triton_infer=3, triton_train=0))
            self.assertEqual(report["DP_TRITON_INFER"], {"level": 3, "source": "cli"})
            self.assertEqual(report["DP_TRITON_TRAIN"], {"level": 0, "source": "cli"})

    def test_direct_constructor_restores_triton_switches(self):
        args = SimpleNamespace(
            device="cuda:0", model_file=Path("model.pt"), compile=False,
            triton_infer=2, triton_train=None,
        )
        expected = SimpleNamespace(deep_eval=object())
        def create(path, **kwargs):
            self.assertEqual(cli.os.environ["DP_TRITON_INFER"], "2")
            self.assertNotIn("DP_TRITON_TRAIN", cli.os.environ)
            return expected
        package = ModuleType("deepmd")
        infer = ModuleType("deepmd.infer")
        infer.DeepPot = Mock(side_effect=create)
        with patch.dict(sys.modules, {"deepmd": package, "deepmd.infer": infer}), \
             patch.object(cli, "_loaded_deepmd_device_modules", return_value=[]), \
             patch.dict(cli.os.environ, {"DP_TRITON_INFER": "shell-value"}):
            cli.os.environ.pop("DP_TRITON_TRAIN", None)
            actual = cli._construct_deepmd_model(args)
            self.assertIs(actual, expected)
            self.assertEqual(cli.os.environ["DP_TRITON_INFER"], "shell-value")
            self.assertNotIn("DP_TRITON_TRAIN", cli.os.environ)

    def test_water_metadata_remaps_types_for_multi_element_model(self):
        model = Mock()
        model.get_type_map.return_value = ["H", "C", "N", "O"]
        source = (np.zeros((1, 3, 3)), np.asarray([[0, 1, 1]], dtype=np.int32), np.eye(3).reshape(1, 9))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "water.npz"
            np.savez(path, coords=source[0], atom_types=source[1], cells=source[2])
            path.with_suffix(".metadata.json").write_text('{"type_map": ["O", "H"]}')
            args = SimpleNamespace(input_npz=path, input_type_map=None)
            result, report = cli._remap_input_types(model, source, args)
            np.testing.assert_array_equal(result[1], [[3, 0, 0]])
            np.testing.assert_array_equal(source[1], [[0, 1, 1]])
            self.assertEqual(report["input_type_map"], ["O", "H"])
            self.assertEqual(report["model_type_map"], ["H", "C", "N", "O"])
            model.get_type_map.return_value = ["H", "C"]
            with self.assertRaisesRegex(ValueError, "O"):
                cli._remap_input_types(model, source, args)

    def test_explicit_input_types_override_metadata_and_check_indices(self):
        model = Mock()
        model.get_type_map.return_value = ["H", "O"]
        source = (np.zeros((1, 2, 3)), np.asarray([[0, 1]], dtype=np.int32), None)
        args = SimpleNamespace(input_npz=None, input_type_map="O,H")
        result, _ = cli._remap_input_types(model, source, args)
        np.testing.assert_array_equal(result[1], [[1, 0]])
        args.input_type_map = None
        result, report = cli._remap_input_types(model, source, args)
        np.testing.assert_array_equal(result[1], source[1])
        self.assertEqual(report["source"], "model type indices")
        source[1][0, 0] = 2
        with self.assertRaisesRegex(ValueError, "type indices"):
            cli._remap_input_types(model, source, args)

    def test_generate_data_preserves_water_element_labels_for_profiling(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "expanded.npz"
            source = Path(tmp) / "water.npz"
            np.savez(source, coords=np.zeros((1, 4500, 3)),
                     atom_types=np.tile([0, 1, 1], 1500), cells=np.eye(3) * 35)
            self.assertEqual(cli.main([
                "generate-data", "--input-npz", str(source),
                "--replicate", "2,1,1", "--output-npz", str(path),
                "--input-type-map", "O,H",
            ]), 0)
            with np.load(path) as sample:
                self.assertIn("type_map", sample.files)
                np.testing.assert_array_equal(sample["type_map"], ["O", "H"])
            model = Mock()
            model.get_type_map.return_value = ["H", "C", "N", "O"]
            remapped, report = cli._remap_input_types(model, cli._load_npz_system(path), SimpleNamespace(input_npz=path, input_type_map=None))
            self.assertEqual(np.count_nonzero(remapped[1] == 3), 3000)
            self.assertEqual(np.count_nonzero(remapped[1] == 0), 6000)
            self.assertEqual(report["input_type_map"], ["O", "H"])

    def test_triton_parity_switch_defaults_and_requirements(self):
        args = cli.build_parser().parse_args([
            "dpa4", "--model-file", "m.pt", "--input-npz", "s.npz",
            "--output-dir", "out",
        ])
        self.assertFalse(args.triton_parity)
        self.assertEqual(args.triton_parity_atol, 1.0e-4)
        self.assertEqual(args.triton_parity_rtol, 1.0e-2)
        args = cli.build_parser().parse_args([
            "dpa4", "--model-file", "m.pt", "--input-npz", "s.npz",
            "--output-dir", "out", "--triton-infer", "2", "--triton-parity",
        ])
        self.assertTrue(args.triton_parity)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "m.pt").touch()
            np.savez(root / "s.npz", coords=np.zeros((1, 1, 3)),
                     atom_types=np.zeros(1, dtype=np.int32))
            err = io.StringIO()
            with tempfile.TemporaryDirectory() as out:
                with contextlib.redirect_stderr(err):
                    rc = cli.main([
                        "dpa4", "--model-file", str(root / "m.pt"),
                        "--input-npz", str(root / "s.npz"),
                        "--output-dir", out, "--triton-parity",
                    ])
            self.assertEqual(rc, 1)
            self.assertIn("--triton-infer", err.getvalue())

    def test_triton_parity_compare_reports_per_output_diffs(self):
        baseline = {"energy": np.array([[1.0]]), "force": np.zeros((1, 2, 3))}
        candidate = {"energy": np.array([[1.0 + 5.0e-5]]), "force": np.zeros((1, 2, 3))}
        report = cli._compare_inference_outputs(baseline, candidate, 1.0e-4, 1.0e-2)
        self.assertTrue(report["passed"])
        self.assertAlmostEqual(report["outputs"]["energy"]["max_abs_diff"], 5.0e-5)
        candidate = {"energy": baseline["energy"], "force": np.full((1, 2, 3), 1.0)}
        report = cli._compare_inference_outputs(baseline, candidate, 1.0e-4, 1.0e-2)
        self.assertFalse(report["passed"])
        self.assertFalse(report["outputs"]["force"]["passed"])
        self.assertGreater(report["outputs"]["force"]["max_rel_diff"], 0.5)
        report = cli._compare_inference_outputs({"energy": np.zeros(1)}, {}, 1.0e-4, 1.0e-2)
        self.assertFalse(report["passed"])
        self.assertIn("keys differ", report["error"])
        report = cli._compare_inference_outputs(
            {"force": np.zeros((1, 2, 3))}, {"force": np.zeros((1, 3, 3))}, 1.0e-4, 1.0e-2)
        self.assertFalse(report["passed"])
        self.assertIn("shape", report["outputs"]["force"]["error"])

    def test_triton_trace_evidence_matches_official_kernel_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            trace = Path(tmp) / "t.json"
            trace.write_text(json.dumps({"traceEvents": [
                {"ph": "X", "cat": "kernel", "name": "_seg_softmax_kernel", "dur": 7},
                {"ph": "X", "cat": "kernel", "name": "_seg_softmax_kernel", "dur": 3},
                {"ph": "X", "cat": "kernel", "name": "void at::native::other_kernel", "dur": 100},
                {"ph": "X", "cat": "cpu_op", "name": "_seg_softmax_kernel", "dur": 5},
                {"ph": "X", "cat": "kernel", "name": "_seg_softmax_kernel", "dur": 0},
            ]}))
            with patch.object(cli, "_official_triton_kernel_names",
                              return_value=({"_seg_softmax_kernel"}, "test")):
                evidence = cli._triton_trace_evidence(trace)
            self.assertEqual(evidence["known_kernel_count"], 1)
            self.assertEqual(evidence["matched_kernel_count"], 1)
            self.assertEqual(evidence["matched_kernels"][0]["calls"], 2)
            self.assertEqual(evidence["matched_kernels"][0]["duration_us"], 10.0)
            self.assertEqual(evidence["triton_device_time_us"], 10.0)
            self.assertEqual(evidence["note"], "")

    def test_triton_trace_evidence_flags_dense_reference_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            trace = Path(tmp) / "t.json"
            trace.write_text(json.dumps({"traceEvents": [
                {"ph": "X", "cat": "kernel", "name": "void at::native::x", "dur": 100},
            ]}))
            with patch.object(cli, "_official_triton_kernel_names",
                              return_value=({"_seg_softmax_kernel"}, "test")):
                evidence = cli._triton_trace_evidence(trace)
            self.assertEqual(evidence["matched_kernel_count"], 0)
            self.assertIn("dense reference", evidence["note"])
            with patch.object(cli, "_official_triton_kernel_names",
                              return_value=(set(), "none (imported 0 modules)")):
                evidence = cli._triton_trace_evidence(trace)
            self.assertIn("registry unavailable", evidence["note"])


def write_trace(path):
    Path(path).write_text(json.dumps({"traceEvents": [
        {"ph": "X", "cat": "kernel", "name": "test_kernel", "dur": 10},
    ]}))


class ProfileRunners(unittest.TestCase):
    def test_direct_prints_backend_before_inference_failure(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            root = Path(tmp)
            model_path = root / "model.pt"
            model_path.touch()
            np.savez(root / "system.npz", coords=np.zeros((2, 3)), atom_types=np.zeros(2, dtype=np.int32))
            args = cli.build_parser().parse_args([
                "dpa4", "--model-file", str(model_path), "--input-npz", str(root / "system.npz"),
                "--output-dir", str(root / "out"), "--fixed-input",
            ])
            backend_type = type("DeepEval", (), {"__module__": "deepmd.pt_expt.infer.deep_eval"})
            model = Mock()
            model.deep_eval = backend_type()
            model.deep_eval.metadata = {"lower_input_kind": "graph"}
            output = io.StringIO()
            stack.enter_context(patch.object(cli, "_construct_deepmd_model", return_value=model))
            stack.enter_context(patch.object(cli, "_remap_input_types", side_effect=RuntimeError("inference failed")))
            stack.enter_context(patch.object(cli.torch.version, "hip", "test"))
            for method, value in {"is_available": True, "device_count": 1, "get_device_name": "K500SM_AI"}.items():
                stack.enter_context(patch.object(cli.torch.cuda, method, return_value=value))
            stack.enter_context(patch.object(cli.torch.cuda, "set_device"))
            stack.enter_context(contextlib.redirect_stdout(output))
            with self.assertRaisesRegex(RuntimeError, "inference failed"):
                cli._run_dpa4(args)
            self.assertIn("DeepMD backend: pt_expt", output.getvalue())
            self.assertIn("lower_input_kind: graph", output.getvalue())
            model.close.assert_called_once()

    def test_direct_records_one_eval_after_five_warmups(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            root = Path(tmp)
            model_path = root / "model.pt"
            model_path.touch()
            np.savez(root / "system.npz", coords=np.zeros((2, 3)), atom_types=np.zeros(2, dtype=np.int32))
            args = cli.build_parser().parse_args([
                "dpa4", "--model-file", str(model_path), "--input-npz", str(root / "system.npz"),
                "--output-dir", str(root / "out"), "--fixed-input", "--compile",
                "--input-type-map", "O,H", "--bmm-attribution",
            ])
            args.cli_command = ["test"]
            model = Mock()
            backend_type = type("DeepEval", (), {"__module__": "deepmd.pt.infer.deep_eval"})
            model.deep_eval = backend_type()
            model.get_type_map.return_value = ["H", "C", "O"]
            model.eval.return_value = (np.zeros(1), np.zeros((2, 3)), np.zeros(9))
            profiler = MagicMock()
            profiler.__enter__.return_value = profiler
            profiler.key_averages.return_value = [SimpleNamespace(
                key="dpa4/inference.single_energy_force", count=1, self_device_time_total=10,
                self_cpu_time_total=10, cpu_time_total=10,
            ), SimpleNamespace(
                key="aten::bmm", count=2, self_device_time_total=5,
                self_cpu_time_total=5, cpu_time_total=5,
                input_shapes=[[2, 3, 4], [2, 4, 5]],
                stack=["/site/deepmd/pt/model/so2.py:123"],
            )]
            profiler.export_chrome_trace.side_effect = write_trace
            stack.enter_context(patch.object(cli, "_construct_deepmd_model", return_value=model))
            stack.enter_context(patch.object(cli.torch.profiler, "profile", return_value=profiler))
            stack.enter_context(patch.object(cli.torch.version, "hip", "test"))
            for method, value in {"is_available": True, "device_count": 1, "get_device_name": "K500SM_AI", "memory_allocated": 0, "max_memory_allocated": 1024}.items():
                stack.enter_context(patch.object(cli.torch.cuda, method, return_value=value))
            for method in ("reset_peak_memory_stats", "synchronize", "set_device"):
                stack.enter_context(patch.object(cli.torch.cuda, method))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            self.assertEqual(cli._run_dpa4(args), 0)
            self.assertEqual(model.eval.call_count, 6)
            for call in model.eval.call_args_list:
                np.testing.assert_array_equal(call.args[2], [[2, 2]])
                self.assertEqual(call.args[2].dtype, np.dtype(np.int32))
            model.close.assert_called_once()
            report = json.loads(next((root / "out").rglob("*summary.json")).read_text())
            self.assertEqual(report["backend"], "pt")
            self.assertEqual(report["operator_source"], "original DeepMD")
            self.assertNotIn("native_ops", report)
            self.assertEqual(report["profiled_inference_calls"], 1)
            self.assertEqual(report["bmm_attribution"]["calls"], 2)
            self.assertEqual(report["bmm_attribution"]["stacked_calls"], 2)
            self.assertEqual(report["bmm_attribution"]["sites"][0]["op"], "aten::bmm")
            self.assertTrue(report["compile_requested"])
            self.assertEqual(report["warmup_calls"], 5)
            self.assertEqual(report["atom_count"], 2)
            self.assertEqual(report["trace_analysis"]["device_kernel_calls"], 1)
            self.assertTrue(report["with_stack"])
            self.assertNotIn("python_call_tree_file", report)
            self.assertTrue(Path(report["trace_file"]).is_file())
            self.assertEqual(cli.torch.profiler.profile.call_args.kwargs["with_stack"], True)
            profiler.export_chrome_trace.assert_called_once()

    def test_direct_no_profile_measures_repeated_eval_without_trace(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            root = Path(tmp)
            model_path = root / "model.pt"
            model_path.touch()
            np.savez(root / "system.npz", coords=np.zeros((2, 3)), atom_types=np.zeros(2, dtype=np.int32))
            args = cli.build_parser().parse_args([
                "dpa4", "--model-file", str(model_path), "--input-npz", str(root / "system.npz"),
                "--output-dir", str(root / "out"), "--fixed-input", "--no-profile", "--iterations", "3",
            ])
            args.cli_command = ["test"]
            model = Mock()
            backend_type = type("DeepEval", (), {"__module__": "deepmd.pt.infer.deep_eval"})
            model.deep_eval = backend_type()
            model.get_type_map.return_value = ["O", "H"]
            model.eval.return_value = (np.zeros(1), np.zeros((2, 3)), np.zeros(9))
            stack.enter_context(patch.object(cli, "_construct_deepmd_model", return_value=model))
            profiler = stack.enter_context(patch.object(cli.torch.profiler, "profile"))
            stack.enter_context(patch.object(cli.torch.version, "hip", "test"))
            for method, value in {"is_available": True, "device_count": 1, "get_device_name": "K500SM_AI", "memory_allocated": 0, "max_memory_allocated": 1024}.items():
                stack.enter_context(patch.object(cli.torch.cuda, method, return_value=value))
            for method in ("reset_peak_memory_stats", "synchronize", "set_device"):
                stack.enter_context(patch.object(cli.torch.cuda, method))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))

            self.assertEqual(cli._run_dpa4(args), 0)
            self.assertEqual(model.eval.call_count, 8)  # five warmups plus three samples
            model.close.assert_called_once()
            profiler.assert_not_called()
            reports = list((root / "out").rglob("dpa4_inference_summary.json"))
            self.assertEqual(len(reports), 1)
            report = json.loads(reports[0].read_text())
            self.assertFalse(report["profiled"])
            self.assertFalse(report["compile_requested"])
            self.assertFalse(report["with_stack"])
            self.assertEqual(report["timed_inference_calls"], 3)
            self.assertEqual(len(report["inference_wall_ms_samples"]), 3)
            self.assertGreaterEqual(report["inference_wall_ms_median"], 0.0)
            self.assertFalse(list((root / "out").rglob("dpa4_inference_trace.json")))

    def test_lammps_single_and_multi_rank_collect_complete_windows(self):
        for ranks in (1, 2):
            with self.subTest(ranks=ranks), tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
                root = Path(tmp)
                model = root / "model.pt2"
                with zipfile.ZipFile(model, "w") as archive:
                    archive.writestr("metadata.json", '{"has_comm_artifact": true}')
                (root / "water.data").write_text("2 atoms\n")
                (root / "water.template").write_text(cli.WATER_TEMPLATE_TEXT)
                executable = root / "lmp"
                executable.touch()
                args = cli.build_parser().parse_args([
                    "lammps", "--model-file", str(model), "--data-file", str(root / "water.data"),
                    "--lammps-input", str(root / "water.template"),
                    "--lammps-exe", str(executable), "--mpi-exe", str(executable),
                    "--gpu-ids", ",".join(map(str, range(ranks))), "--world-size", str(ranks),
                    "--output-dir", str(root / "out"),
                ])
                args.cli_command = ["test"]
                def simulate(command, *, env, cwd, **kwargs):
                    self.assertEqual(env["WORLD_SIZE"], str(ranks))
                    self.assertEqual(env["DP_PROFILER_SKIP"], "5")
                    self.assertEqual(env["DP_PROFILER_ACTIVE"], "10")
                    self.assertTrue((Path(cwd) / "profile.in").is_file())
                    for rank in range(ranks):
                        suffix = f"_rank{rank}" if ranks > 1 else ""
                        trace = Path(env["DPA4_DP_PROFILER_STEM"] + suffix + f"_gpu{rank}.json")
                        write_trace(trace)
                        Path(str(trace) + ".summary.json").write_text(json.dumps({
                            "complete": True, "aborted": False, "captured_calls": 10,
                            "skip_calls": 5, "active_calls": 10,
                        }))
                    return SimpleNamespace(returncode=0)
                stack.enter_context(patch.object(cli.subprocess, "run", side_effect=simulate))
                stack.enter_context(patch.object(cli.torch.version, "hip", "test"))
                stack.enter_context(patch.object(cli.torch.cuda, "is_available", return_value=True))
                stack.enter_context(patch.object(cli.torch.cuda, "device_count", return_value=ranks))
                stack.enter_context(patch.dict(cli.os.environ, {}, clear=True))
                stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
                self.assertEqual(cli._run_lammps(args), 0)
                report = json.loads(next((root / "out").rglob("profile_summary.json")).read_text())
                self.assertTrue(report["profile_valid"])
                self.assertEqual(report["world_size"], ranks)
                self.assertEqual(len(report["rank_profiles"]), ranks)
