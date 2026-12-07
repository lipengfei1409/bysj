"""Systems, sizing, resume and baseline checks for the launcher (CPU only)."""
import argparse
import importlib.util
import json
import subprocess
import sys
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

_COMPARE_SPEC = importlib.util.spec_from_file_location(
    "compare_baseline_tests", Path(__file__).with_name("analysis") / "compare_baseline.py"
)
compare = importlib.util.module_from_spec(_COMPARE_SPEC)
_COMPARE_SPEC.loader.exec_module(compare)


def config(mode="direct", *options):
    parser = argparse.ArgumentParser()
    profile.add_common_args(parser, multi=mode == "multi-rank")
    args = parser.parse_args(list(options))
    args.mode = mode
    return profile.finalize_cfg(args)


def names(cases):
    return [case.name for case in cases]


class ProfileInputTests(unittest.TestCase):
    def test_all_systems_default_to_3000_per_rank(self):
        for mode in ("direct", "single"):
            cfg = config(mode)
            cases = profile.build_cases(cfg, mode)
            self.assertEqual(names(cases),
                             ["fe-plus", "w-plus", "ni-plus", "water-air"])
            self.assertTrue(all(case.atom_count == 3000 for case in cases))
        cfg = config("multi-rank", "--gpu-ids", "0,1")
        cases = profile.build_cases(cfg, "multi-rank")
        self.assertEqual(names(cases),
                         ["fe-plus-2r", "w-plus-2r", "ni-plus-2r", "water-air-2r"])
        self.assertTrue(all(case.atom_count == 6000 for case in cases))
        self.assertEqual(cfg.replicate, (1, 1, 2))

    def test_systems_flag_selects_and_validates_subsets(self):
        cfg = config("direct", "--systems", "w,ni")
        cases = profile.build_cases(cfg, "direct")
        self.assertEqual(names(cases), ["w-plus", "ni-plus"])
        self.assertFalse(any("parity" in str(vars(case)) for case in cases))
        with self.assertRaises(ValueError):
            config("direct", "--systems", "w,cu")
        with self.assertRaises(ValueError):
            config("direct", "--systems", "")

    def test_parity_gate_stays_on_water_only(self):
        cfg = config("direct")
        cases = {case.name: case for case in profile.build_cases(cfg, "direct")}
        self.assertTrue(cases["water-air"].triton_parity)
        for metal in ("fe-plus", "w-plus", "ni-plus"):
            self.assertIsNone(getattr(cases[metal], "triton_parity", None))

    def test_multi_rank_weak_scaling_and_explicit_replication(self):
        for gpu_ids, expected in (("0,1", 6000), ("0,1,2,3", 12000), ("0,1,2,3,4,5,6,7", 24000)):
            cfg = config("multi-rank", "--gpu-ids", gpu_ids)
            cases = profile.build_cases(cfg, "multi-rank")
            self.assertTrue(all(case.atom_count == expected for case in cases))
            self.assertEqual(len(cases[0].gpus), len(gpu_ids.split(",")))
        cfg = config("multi-rank", "--gpu-ids", "0,1", "--replicate", "1,1,2")
        self.assertEqual(cfg.replicate, (1, 1, 2))
        for bad in (("0,1", "2,2,2"), ("0,1,2,3", "1,1,2"), ("0", None),
                    ("0,0", None), ("0,-1", None)):
            with self.assertRaises(ValueError):
                config("multi-rank", "--gpu-ids", bad[0],
                       *(["--replicate", bad[1]] if bad[1] else []))

    def test_missing_gpus_cannot_silently_change_weak_scaling(self):
        cfg = config("multi-rank", "--gpu-ids", "0,1,2,3")
        fake = SimpleNamespace(
            cuda=SimpleNamespace(is_available=lambda: True, device_count=lambda: 1,
                                 get_device_name=lambda index: "one"),
            version=SimpleNamespace(hip="6.3"), __version__="fake")
        with patch.dict(sys.modules, {"torch": fake}):
            with self.assertRaises(SystemExit):
                profile.preflight(cfg)
        self.assertEqual(cfg.gpu_ids, [0, 1, 2, 3])

    def test_preflight_requires_hip_build(self):
        with self.assertRaises(SystemExit):
            profile.preflight(config())

    def test_crystal_generation_roundtrip_and_cache(self):
        expectations = {"fe": 64, "w": 58, "ni": 78}
        with tempfile.TemporaryDirectory() as tmp:
            cfg = config()
            for key in expectations:
                crystal = cfg.crystal[key]
                crystal.data = Path(tmp) / f"{key}.data"
                crystal.npz = Path(tmp) / f"{key}.npz"
                crystal.template = Path(tmp) / f"{key}.template"
                profile.generate_crystal(cfg, key)
                self.assertTrue(profile._validate_crystal_artifacts(cfg, key))
                with np.load(crystal.npz) as sample:
                    coords = sample["coords"].copy()
                    cell = np.asarray(sample["cells"]).reshape(3, 3)
                self.assertEqual(coords.shape, (1, 3000, 3))
                np.testing.assert_allclose(cell, np.diag(np.asarray(crystal.cells) * crystal.alat))
                mtime = crystal.data.stat().st_mtime_ns
                profile.generate_crystal(cfg, key)
                self.assertEqual(mtime, crystal.data.stat().st_mtime_ns)
                np.savez(crystal.npz, coords=coords[:, :2999],
                         atom_types=np.zeros((1, 2999), dtype=np.int32),
                         cells=cell.reshape(1, 9))
                self.assertFalse(profile._validate_crystal_artifacts(cfg, key))
                profile.generate_crystal(cfg, key)
                self.assertTrue(profile._validate_crystal_artifacts(cfg, key))

    def test_resume_requires_the_requested_atom_count(self):
        for mode, count_key, subdir, summary_name in (
            ("direct", "atom_count", "dpa4_1", "dpa4_inference_profile_summary.json"),
            ("single", "requested_atom_count", "lammps-single/run_1", "profile_summary.json"),
            ("multi-rank", "requested_atom_count", "lammps/run_1", "profile_summary.json"),
        ):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                cfg = config(mode)
                case = next(c for c in profile.build_cases(cfg, mode) if c.name.startswith("fe-"))
                run = Path(tmp) / subdir
                run.mkdir(parents=True)
                path = run / summary_name
                report = {"return_code": 0, "profile_valid": True, count_key: 2999}
                path.write_text(json.dumps(report))
                self.assertFalse(profile.case_status(case, Path(tmp)))
                report[count_key] = case.atom_count
                path.write_text(json.dumps(report))
                self.assertTrue(profile.case_status(case, Path(tmp)))

    def test_baseline_case_set_and_potentials(self):
        cfg = config("baseline")
        cases = profile.build_baseline_cases(cfg)
        self.assertEqual(names(cases),
                         ["fe-baseline", "w-baseline", "ni-baseline", "water-baseline"])
        self.assertEqual([case.pair_style for case in cases],
                         ["eam/fs", "eam/alloy", "eam", None])
        self.assertTrue(all(case.atom_count == 3000 for case in cases))
        cfg = config("baseline", "--systems", "fe,w")
        self.assertEqual(names(profile.build_baseline_cases(cfg)),
                         ["fe-baseline", "w-baseline"])

    def test_find_potfile_uses_potentials_dir_first(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = config("baseline", "--potentials-dir", tmp)
            potfile = (Path(tmp) / "Fe_mm.eam.fs").resolve()
            potfile.write_text("fake eam/fs\n")
            self.assertEqual(profile.find_potfile(cfg, "Fe_mm.eam.fs").resolve(), potfile)
            self.assertIsNone(profile.find_potfile(cfg, "Missing.eam"))

    def test_baseline_argv_shapes(self):
        cfg = config("baseline", "--systems", "fe")
        case = profile.build_baseline_cases(cfg)[0]
        case.potfile = Path("/opt/lammps/potentials/Fe_mm.eam.fs")
        lmp = profile.baseline_lmp_argv(case, cfg)
        self.assertIn("in.baseline", lmp)
        pairs = list(zip(lmp, lmp[1:]))
        for flag, value in (("-var", "data"), ("-var", "dump"),
                             ("-var", "potfile"), ("-var", "element")):
            self.assertIn((flag, value), pairs)
        case.potfile = None
        pairs = list(zip(profile.baseline_lmp_argv(case, cfg),
                         profile.baseline_lmp_argv(case, cfg)[1:]))
        self.assertNotIn(("-var", "potfile"), pairs)
        dpa4 = profile.baseline_dpa4_argv(case, Path("casedir"))
        self.assertIn("--no-profile", dpa4)
        self.assertIn("--iterations", dpa4)
        self.assertIn("1", dpa4)
        self.assertIn("--save-outputs-npz", dpa4)
        self.assertNotIn("--triton-infer", dpa4)
        cmp_argv = profile.baseline_compare_argv(case, Path("casedir"))
        self.assertIn("--units", cmp_argv)
        self.assertIn("metal", cmp_argv)
        self.assertIn("--json", cmp_argv)

    def test_baseline_status_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = config("baseline", "--systems", "fe")
            case = profile.build_baseline_cases(cfg)[0]
            path = Path(tmp) / "comparison.json"
            path.write_text(json.dumps({"return_code": 0, "atom_count": 3000}))
            self.assertTrue(profile.baseline_status(case, Path(tmp)))
            path.write_text(json.dumps({"return_code": 1, "atom_count": 3000}))
            self.assertFalse(profile.baseline_status(case, Path(tmp)))
            path.write_text(json.dumps({"return_code": 0, "atom_count": 2999}))
            self.assertFalse(profile.baseline_status(case, Path(tmp)))

    def test_compare_baseline_end_to_end(self):
        coords = np.array([[1.0, 2.0, 3.0], [2.0, 3.0, 4.0], [3.0, 4.0, 5.0],
                           [4.0, 5.0, 6.0]])
        forces = np.array([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0],
                            [0.0, 0.0, 3.0], [1.0, 1.0, 1.0]])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dump = root / "forces.dump"
            lines = ["ITEM: TIMESTEP", "0", "ITEM: NUMBER OF ATOMS", "4",
                     "ITEM: BOX BOUNDS pp pp pp", "0.0 10.0", "0.0 10.0", "0.0 10.0",
                     "ITEM: ATOMS id type x y z fx fy fz"]
            for i in range(4):
                lines.append(" ".join([str(i + 1), "1", *map(str, coords[i]),
                                       *map(str, forces[i])]))
            dump.write_text("\n".join(lines) + "\n")
            log = root / "lammps-baseline.log"
            log.write_text("Step PotEng Press\n       0   -100.0    1e5\nLoop time\n")
            input_npz = root / "input.npz"
            np.savez(input_npz, coords=coords[None], cells=np.diag([10.0, 10.0, 10.0]).reshape(1, 9))
            dpa4_npz = root / "dpa4-outputs.npz"
            np.savez(dpa4_npz, energy=np.array([-100.0]), force=forces[None])
            json_path = root / "comparison.json"
            script = Path(__file__).with_name("analysis") / "compare_baseline.py"
            argv = [sys.executable, str(script),
                    "--dump", str(dump), "--lammps-log", str(log), "--units", "metal",
                    "--dpa4-npz", str(dpa4_npz), "--input-npz", str(input_npz),
                    "--json", str(json_path)]
            self.assertEqual(subprocess.run(argv).returncode, 0)
            report = json.loads(json_path.read_text())
            self.assertEqual(report["atom_count"], 4)
            self.assertAlmostEqual(report["force"]["corr_xyz"], 1.0)
            self.assertAlmostEqual(report["force"]["rmsd_ev_per_ang"], 0.0)
            self.assertAlmostEqual(report["energy"]["baseline_per_atom_ev"], -25.0)
            expected = (float(np.einsum("ij,ij->", coords, forces)) / 3000.0
                        * compare.EV_A3_TO_BAR)
            self.assertAlmostEqual(report["pressure"]["dpa4_from_forces_bar"], expected)
            self.assertAlmostEqual(report["pressure"]["baseline_bar"], 1e5, delta=1.0)
            # water side: kcal/mol and atm conversions round-trip on the same files.
            water = root / "water.json"
            argv = [sys.executable, str(script),
                    "--dump", str(dump), "--lammps-log", str(log), "--units", "real",
                    "--dpa4-npz", str(dpa4_npz), "--input-npz", str(input_npz),
                    "--json", str(water)]
            self.assertEqual(subprocess.run(argv).returncode, 0)
            report = json.loads(water.read_text())
            self.assertAlmostEqual(report["energy"]["baseline_per_atom_ev"],
                                    -100.0 / 4 * compare.KCAL_MOL_TO_EV)


class CrystalNameTests(unittest.TestCase):
    """The fe artifact names must not drift: server resume depends on them."""

    def test_fe_paths_match_the_synced_server_names(self):
        cfg = config()
        for key, lattice in (("fe", "bcc"), ("w", "bcc"), ("ni", "fcc")):
            self.assertEqual(cfg.crystal[key].data.name, f"{key}_{lattice}_3000.data")
            self.assertEqual(cfg.crystal[key].npz.name, f"{key}_{lattice}_3000.npz")
            self.assertEqual(cfg.crystal[key].template.name, f"dpa4_{key}_profile.template")


if __name__ == "__main__":
    unittest.main(verbosity=2)
