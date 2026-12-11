"""Test build orchestration with fake tools; no DCU or compilation required."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).with_name("build-dcu.sh")


class BuildDCUMPITests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.mpi = self.root / "mpi with spaces"
        for name in ("mpicc", "mpicxx", "mpirun"):
            self.make_tool(self.mpi / "bin" / name)
        self.source = self.root / "lammps"
        (self.source / "cmake").mkdir(parents=True)
        (self.source / "cmake" / "CMakeLists.txt").touch()
        self.torch_dir = self.root / "torch"
        self.torch_dir.mkdir()
        (self.torch_dir / "TorchConfig.cmake").touch()
        self.lmp = self.root / "lammps-install" / "bin" / "lmp"
        self.make_tool(self.lmp)
        self.env = dict(os.environ)
        for name in (
            "PY_BUILD",
            "DP_BUILD",
            "LMP_BUILD",
            "HIP_VISIBLE_DEVICES",
            "CUDA_VISIBLE_DEVICES",
        ):
            self.env.pop(name, None)
        self.env.update(
            BASE=str(self.root),
            MPI_PREFIX=str(self.mpi),
            MPI_CHECK_RANKS="1",
            PYTHON=sys.executable,
            LMP_SRC=str(self.source),
            DP_SRC=str(self.root / "deepmd-kit"),
            LMP_PREFIX=str(self.root / "lammps-install"),
            DP_PREFIX=str(self.root / "deepmd-rocm"),
            MODEL_DIR=str(self.root / "model"),
        )

    def make_tool(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("#!/usr/bin/env bash\nexit 0\n")
        path.chmod(0o755)

    def run_shell(self, body, expected=0):
        setup = """
source "$1"
init_torch() { PYTHON_BIN=python; TORCH_KEY=testkey; PYTORCH_ROOT="$BASE/torch"; TORCH_DIR="$PYTORCH_ROOT"; }
init_rocm() { ROCM_ROOT="$BASE/rocm"; }
check_compile_version() { :; }
cmake() { printf 'CMAKE'; printf ' <%s>' "$@"; printf '\\n'; }
"""
        result = subprocess.run(
            ["bash", "-c", setup + body, "test", str(SCRIPT)],
            env=self.env,
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(result.returncode, expected, result.stdout + result.stderr)
        return result.stdout + result.stderr

    def test_lammps_enables_mpi_and_runs_two_rank_probe(self):
        self.env["MPI_CHECK_RANKS"] = "2"
        launcher = self.mpi / "bin" / "mpirun"
        launcher.write_text(
            '#!/usr/bin/env bash\nprintf "MPI"; printf " <%s>" "$@"; printf "\\n"\n'
        )
        output = self.run_shell("""
step_lammps
printf 'PROBE\\n'
for input in "$BASE"/.lammps-mpi-check.*/check.in; do
  while IFS= read -r line; do printf '%s\\n' "$line"; done < "$input"
done
""")
        self.assertIn("<-DBUILD_MPI=ON>", output)
        self.assertIn("<-DCMAKE_REQUIRE_FIND_PACKAGE_MPI=ON>", output)
        self.assertIn(f"<-DMPI_CXX_COMPILER={self.mpi}/bin/mpicxx>", output)
        self.assertIn("build-deepmd-mpi", output)
        self.assertIn("processors 2 1 1", output)
        self.assertIn("MPI <--allow-run-as-root> <-np> <2>", output)
        self.assertNotIn("BUILD_MPI=OFF", output)

    def test_failed_two_rank_probe_stops_stage(self):
        self.env["MPI_CHECK_RANKS"] = "2"
        launcher = self.mpi / "bin" / "mpirun"
        launcher.write_text("#!/usr/bin/env bash\nexit 9\n")
        self.run_shell("step_lammps; echo UNREACHABLE", expected=9)

    def test_missing_mpi_fails_instead_of_using_serial_stubs(self):
        self.env["MPI_PREFIX"] = str(self.root / "missing")
        output = self.run_shell("step_lammps", expected=1)
        self.assertIn("缺少 MPI 工具", output)
        self.assertNotIn("CMAKE", output)

    def test_cxx_uses_required_mpi_and_new_cache(self):
        output = self.run_shell("step_cxx")
        self.assertIn("build-cxx-rocm-mpi-testkey", output)
        self.assertIn("<-DCMAKE_DISABLE_FIND_PACKAGE_MPI=OFF>", output)
        self.assertIn("<-DCMAKE_REQUIRE_FIND_PACKAGE_MPI=ON>", output)
        self.assertIn(f"<-DMPI_C_COMPILER={self.mpi}/bin/mpicc>", output)
        self.assertIn(f"<-DMPI_CXX_COMPILER={self.mpi}/bin/mpicxx>", output)
        self.assertIn(f"<-DMPIEXEC_EXECUTABLE={self.mpi}/bin/mpirun>", output)

    def test_python_passes_mpi_wrappers_as_separate_pip_settings(self):
        dp = Path(self.env["DP_SRC"])
        old_build = self.make_build(dp, "build-python-rocm-old")
        cxx_build = self.make_build(dp, "build-cxx-rocm-mpi-testkey")
        output = self.run_shell("""
write_constraints() { CONSTRAINT="$BASE/constraints.txt"; }
python() {
  printf 'PYTHON'; printf ' <%s>' "$@"; printf '\\n'
}
step_python
printf 'ARGS=%s\\n' "$CMAKE_ARGS"
""")
        self.assertIn("build-python-rocm-mpi-testkey", output)
        self.assertIn(
            f"<--config-settings=cmake.define.MPI_CXX_COMPILER={self.mpi}/bin/mpicxx>",
            output,
        )
        self.assertIn("-DCMAKE_REQUIRE_FIND_PACKAGE_MPI=ON", output)
        self.assertNotIn("-DCMAKE_DISABLE_FIND_PACKAGE_MPI=ON", output)
        self.assertFalse(old_build.exists())
        self.assertTrue(cxx_build.exists())

    def test_rocm_initialization_does_not_set_single_gpu_mask(self):
        # Use the real init_rocm, not the mock in run_shell.
        result = subprocess.run(
            [
                "bash",
                "-c",
                (
                    'source "$1"; ROCM_ROOT="$BASE"; init_rocm; '
                    'test "${HIP_VISIBLE_DEVICES+x}" != x'
                ),
                "test",
                str(SCRIPT),
            ],
            env=self.env,
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_runtime_preserves_explicit_gpu_mask(self):
        self.env["HIP_VISIBLE_DEVICES"] = "2,3"
        output = self.run_shell("""
init_runtime
printf 'MASK=%s\\n' "$HIP_VISIBLE_DEVICES"
""")
        self.assertIn("MASK=2,3", output)

    def test_default_single_rank_probe_does_not_launch_mpi(self):
        (self.mpi / "bin" / "mpirun").write_text("#!/usr/bin/env bash\nexit 9\n")
        output = self.run_shell("""
step_lammps
for input in "$BASE"/.lammps-mpi-check.*/check.in; do
  while IFS= read -r line; do printf '%s\\n' "$line"; done < "$input"
done
""")
        self.assertIn("processors 1 1 1", output)
        self.assertIn("<-DBUILD_MPI=ON>", output)
        self.assertNotIn("processors 2 1 1", output)

    def test_failed_single_rank_probe_stops_stage(self):
        self.lmp.write_text("#!/usr/bin/env bash\nexit 8\n")
        self.run_shell("step_lammps; echo UNREACHABLE", expected=8)

    def test_runtime_and_env_do_not_assume_eight_visible_gpus(self):
        self.run_shell("""
init_runtime
test "${HIP_VISIBLE_DEVICES+x}" != x
step_env
""")
        saved = (self.root / "deepmd-rocm-env.sh").read_text()
        self.assertNotIn("export HIP_VISIBLE_DEVICES", saved)
        self.assertNotIn("export CUDA_VISIBLE_DEVICES", saved)

    def test_env_preserves_explicit_single_card_masks(self):
        self.env.update(HIP_VISIBLE_DEVICES="0", CUDA_VISIBLE_DEVICES="0")
        self.run_shell("step_env")
        saved = (self.root / "deepmd-rocm-env.sh").read_text()
        self.assertIn("export HIP_VISIBLE_DEVICES=0", saved)
        self.assertIn("export CUDA_VISIBLE_DEVICES=0", saved)

    def make_build(self, source, name):
        build = source / name
        build.mkdir(parents=True)
        (build / "CMakeCache.txt").write_text("old build cache")
        return build

    def test_clean_removes_legacy_and_current_builds_not_sources_or_install(self):
        dp = Path(self.env["DP_SRC"])
        builds = [
            self.make_build(self.source, "build-deepmd-single"),
            self.make_build(self.source, "build-deepmd-mpi"),
            self.make_build(self.source, "build"),
            self.make_build(dp, "build-python-rocm-old"),
            self.make_build(dp, "build-cxx-rocm-mpi-old"),
            self.make_build(dp, "build"),
            self.make_build(dp / "source", "build"),
        ]
        for key in ("DP_PREFIX", "MODEL_DIR"):
            Path(self.env[key]).mkdir(parents=True)
        self.run_shell("step_clean")
        self.assertTrue(all(not p.exists() for p in builds))
        self.assertTrue((self.source / "cmake" / "CMakeLists.txt").exists())
        self.assertTrue(self.lmp.exists())
        self.assertTrue(Path(self.env["DP_PREFIX"]).exists())
        self.assertTrue(Path(self.env["MODEL_DIR"]).exists())

    def test_lammps_build_automatically_cleans_previous_caches(self):
        old = self.make_build(self.source, "build-deepmd-single")
        current = self.make_build(self.source, "build-deepmd-mpi")
        self.run_shell("step_lammps")
        self.assertFalse(old.exists())
        self.assertFalse(current.exists())

    def test_cxx_build_does_not_delete_python_editable_build(self):
        dp = Path(self.env["DP_SRC"])
        old = self.make_build(dp, "build-cxx-rocm-old")
        current = self.make_build(dp, "build-cxx-rocm-mpi-testkey")
        python_build = self.make_build(dp, "build-python-rocm-mpi-testkey")
        self.run_shell("step_cxx")
        self.assertFalse(old.exists())
        self.assertFalse(current.exists())
        self.assertTrue(python_build.exists())

    def test_clean_rejects_source_root(self):
        self.env["LMP_BUILD"] = str(self.source)
        output = self.run_shell("step_clean", expected=1)
        self.assertIn("拒绝清理", output)
        self.assertTrue((self.source / "cmake" / "CMakeLists.txt").exists())

    def test_clean_rejects_outside_tree_and_leaves_plan_untouched(self):
        safe = self.make_build(self.source, "build-deepmd-single")
        outside = self.make_build(self.root, "build-outside")
        self.env["LMP_BUILD"] = str(outside)
        self.run_shell("step_clean", expected=1)
        self.assertTrue(safe.exists())
        self.assertTrue(outside.exists())

    def test_clean_rejects_symlink(self):
        target = self.make_build(self.root, "build-target")
        link = self.source / "build-deepmd-mpi"
        link.symlink_to(target, target_is_directory=True)
        self.run_shell("step_clean", expected=1)
        self.assertTrue(target.exists())
        self.assertTrue(link.is_symlink())

    def test_clean_protects_install_even_with_build_name(self):
        install = self.make_build(self.source, "build-install")
        self.env.update(LMP_PREFIX=str(install), LMP_BUILD=str(install))
        self.run_shell("step_clean", expected=1)
        self.assertTrue(install.exists())


if __name__ == "__main__":
    unittest.main()
