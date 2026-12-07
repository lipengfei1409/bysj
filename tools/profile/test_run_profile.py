"""Input sizes and resume checks for the profiling launcher (CPU only)."""
import argparse
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

_SPEC = importlib.util.spec_from_file_location(
    "run_profile_tests", Path(__file__).with_name("run_profile.py")
)
profile = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(profile)


def config(mode="direct", *options):
    parser = argparse.ArgumentParser()
    profile.add_common_args(parser, multi=mode == "multi-rank")
    args = parser.parse_args(list(options))
    args.mode = mode
    return profile.finalize_cfg(args)


class ProfileInputTests(unittest.TestCase):
    def test_both_cases_default_to_3000_per_rank(self):
        for mode in ("direct", "single", "multi-rank"):
            with self.subTest(mode=mode):
                cfg = config(mode)
                self.assertEqual(cfg.fe_cells, (10, 10, 15))
                self.assertEqual(cfg.fe_atoms, 3000)
                self.assertEqual(cfg.replicate, (1, 1, 2) if mode == "multi-rank" else (1, 1, 1))
                cases = profile.build_cases(cfg, mode)
                total = 6000 if mode == "multi-rank" else 3000
                self.assertEqual([c.atom_count for c in cases], [total, total])
                self.assertEqual(cases[0].name, "fe-plus-2r" if mode == "multi-rank" else "fe-plus")
                self.assertEqual(cases[0].model.name,
                                 profile.PLUS_PT_NAME if mode == "direct" else profile.DEFAULT_PT2)

    def test_multi_rank_weak_scaling_and_explicit_replication(self):
        for ranks in (2, 3, 4, 8, 12):
            with self.subTest(ranks=ranks):
                ids = ",".join(map(str, range(ranks)))
                cfg = config("multi-rank", "--gpu-ids", ids)
                self.assertEqual(profile.math.prod(cfg.replicate), ranks)
                for case in profile.build_cases(cfg, "multi-rank"):
                    self.assertEqual(case.atom_count, 3000 * ranks)
                    self.assertEqual(len(case.gpus), ranks)
                    argv = profile.case_argv(case, cfg, Path("/tmp/output"))
                    self.assertEqual(argv[argv.index("--replicate") + 1],
                                     ",".join(map(str, cfg.replicate)))
        cfg = config("multi-rank", "--gpu-ids", "0,1,2,3", "--replicate", "4,1,1")
        self.assertEqual(cfg.fe_lammps_atoms, 12000)
        for options in (("--gpu-ids", "0"), ("--gpu-ids", "0,0"),
                        ("--gpu-ids=-1,0",), ("--replicate", "1,1,1")):
            with self.subTest(options=options), self.assertRaises(ValueError):
                config("multi-rank", *options)

    def test_missing_gpus_cannot_silently_change_weak_scaling(self):
        cfg = config("multi-rank", "--gpu-ids", "0,1")
        fake_torch = SimpleNamespace(
            __version__="test", version=SimpleNamespace(hip="test"),
            cuda=SimpleNamespace(is_available=lambda: True, device_count=lambda: 1,
                                 get_device_name=lambda index: "test GPU"))
        with patch.dict("sys.modules", {"torch": fake_torch}):
            with self.assertRaisesRegex(SystemExit, "refusing to change the rank count"):
                profile.preflight(cfg)
        self.assertEqual(cfg.gpu_ids, [0, 1])
        self.assertEqual(cfg.fe_lammps_atoms, 6000)

    def test_cube_override_and_replication_count(self):
        cfg = config("single", "--fe-cells", "8", "--replicate", "2,1,1")
        self.assertEqual(cfg.fe_cells, (8, 8, 8))
        self.assertEqual(cfg.fe_atoms, 1024)
        self.assertEqual([c.atom_count for c in profile.build_cases(cfg, "single")],
                         [2048, 6000])
        for bad in ("4,10,15", "10,15", "1,2,3,4"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                config("direct", "--fe-cells", bad)

    def test_fe_exact_count_density_roundtrip_and_old_npz_rejection(self):
        cfg = config()
        with tempfile.TemporaryDirectory() as tmp:
            cfg.fe_data = Path(tmp) / "fe.data"
            cfg.fe_npz = Path(tmp) / "fe.npz"
            with patch.object(profile, "FE_TEMPLATE", Path(tmp) / "fe.template"):
                profile.generate_fe(cfg)
                self.assertTrue(profile._validate_fe_artifacts(cfg))
                with np.load(cfg.fe_npz) as sample:
                    coords = sample["coords"].copy()
                    cell = sample["cells"].copy()
                self.assertEqual(coords.shape, (1, 3000, 3))
                np.testing.assert_allclose(cell.reshape(3, 3),
                                           np.diag([10, 10, 15]) * 2.8665)
                self.assertAlmostEqual(3000 / np.linalg.det(cell.reshape(3, 3)),
                                       2 / 2.8665 ** 3)
                mtime = cfg.fe_data.stat().st_mtime_ns
                profile.generate_fe(cfg)
                self.assertEqual(mtime, cfg.fe_data.stat().st_mtime_ns)
                # An older 3456-atom file must never pass the new cache check.
                np.savez(cfg.fe_npz, coords=np.repeat(coords[:, :1], 3456, axis=1),
                         atom_types=np.zeros((1, 3456), dtype=np.int32), cells=cell)
                self.assertFalse(profile._validate_fe_artifacts(cfg))
                profile.generate_fe(cfg)
                self.assertTrue(profile._validate_fe_artifacts(cfg))

    def test_resume_requires_the_requested_atom_count(self):
        for mode, count_key, subdir, summary_name in (
            ("direct", "atom_count", "dpa4_1", "dpa4_inference_profile_summary.json"),
            ("single", "requested_atom_count", "lammps-single/run_1", "profile_summary.json"),
            ("multi-rank", "requested_atom_count", "lammps/run_1", "profile_summary.json"),
        ):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                cfg = config(mode)
                case = profile.build_cases(cfg, mode)[0]
                root = Path(tmp)
                run = root / subdir
                run.mkdir(parents=True)
                path = run / summary_name
                report = {"return_code": 0, "profile_valid": True, count_key: 3456}
                path.write_text(json.dumps(report))
                self.assertFalse(profile.case_status(case, root))
                if mode == "multi-rank":
                    report[count_key] = 3000  # old fixed-global-size multi-rank run
                    path.write_text(json.dumps(report))
                    self.assertFalse(profile.case_status(case, root))
                report[count_key] = case.atom_count
                path.write_text(json.dumps(report))
                self.assertTrue(profile.case_status(case, root))
                with patch.object(profile.subprocess, "run",
                                  return_value=SimpleNamespace(returncode=1)):
                    result = profile.run_case(case, cfg, root, root / "launch.log")
                self.assertFalse(result["complete"])


if __name__ == "__main__":
    unittest.main()
