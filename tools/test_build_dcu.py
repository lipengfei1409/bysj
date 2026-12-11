"""Test build orchestration with fake tools; no DCU or compilation required."""

import os
import subprocess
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
        self.env.update(BASE=str(self.root), MPI_PREFIX=str(self.mpi))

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


if __name__ == "__main__":
    unittest.main()
