"""Tests for the fused-operator validation ladder runner.

Everything here runs on a machine with no DCU: the plan is pure construction,
so a broken unittest pattern or an inverted criterion fails here instead of on
the cluster.
"""

from __future__ import annotations

import contextlib
import io
import importlib.util
import unittest
from pathlib import Path

_TOOLS = Path(__file__).resolve().parents[2] / "tools"
_SPEC = importlib.util.spec_from_file_location("verify_fused", _TOOLS / "verify_fused.py")
verify_fused = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(verify_fused)


class PlanTests(unittest.TestCase):
    def test_project_root_is_the_checkout_that_has_setup_py(self) -> None:
        # Regression: the first version counted parents from this file and ran
        # every command from <root>/tests, so `discover -s tests/python` failed
        # with "Start directory is not importable".
        self.assertTrue((verify_fused._PROJECT / "setup.py").is_file())
        self.assertTrue((verify_fused._PROJECT / "tests").is_dir())
        self.assertTrue((verify_fused._PROJECT / "python").is_dir())

    def test_plan_commands_are_relative_to_the_project_root(self) -> None:
        plan = verify_fused.build_plan()
        for entries in plan.values():
            for command, _extra, _label in entries:
                for token in command:
                    if "test_" in token or token.startswith("tests/"):
                        self.assertFalse(token.startswith("/"), token)

    def test_no_rung_drives_the_profiling_tool(self) -> None:
        # The e2e A/B rung used to call test_dpa4_inference_profile.py with
        # --fused to patch this project's operators into the profiled model.
        # The profiler now measures stock DeepMD only, and the ladder must not
        # grow a rung that reaches for it again.
        self.assertNotIn("e2e", verify_fused.STAGES)
        self.assertEqual(set(verify_fused.build_plan()), set(verify_fused.STAGES))
        for entries in verify_fused.build_plan().values():
            for command, _extra, _label in entries:
                for token in command:
                    self.assertNotIn("test_dpa4_inference_profile", token)

    def test_host_stage_runs_the_python_contracts(self) -> None:
        plan = verify_fused.build_plan()
        (command, extra, _label), = plan["host"]
        self.assertIn("tests/python", command)
        self.assertEqual(extra, {})

    def test_latency_stage_sets_the_opt_in_gates(self) -> None:
        plan = verify_fused.build_plan(out_dir=Path("/tmp/v"))
        environ = [extra for _command, extra, _label in plan["lat"]]
        self.assertIn("DPA4_RUN_SEGMENT_LATENCY", environ[0])
        self.assertIn("DPA4_RUN_SLOT_LATENCY", environ[1])
        self.assertEqual(environ[0]["DPA4_SEGMENT_LATENCY_JSON"], "/tmp/v/seg_latency.json")

    def test_operator_end_to_end_stage_runs_the_edge_combine_suite(self) -> None:
        plan = verify_fused.build_plan(out_dir=Path("/tmp/v"))
        (command, extra, _label), = plan["ope2e"]
        self.assertIn("tests/csrc/e2e", command)
        self.assertEqual(extra, {"DPA4_RUN_EDGE_COMBINE_E2E": "1"})

    def test_stages_always_run_in_canonical_order(self) -> None:
        # A user typing `--stage acc --stage build` must still build first.
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            verify_fused.main(["--dry-run", "--stage", "acc", "--stage", "build"])
        text = buffer.getvalue()
        self.assertLess(text.index("[build]"), text.index("[acc]"))

    def test_dry_run_prints_without_spawning(self) -> None:
        calls: list[list[str]] = []

        def explode(command, **kwargs):  # pragma: no cover - must not run
            calls.append(command)
            raise AssertionError("dry run must not spawn a process")

        original = verify_fused.subprocess.call
        verify_fused.subprocess.call = explode
        buffer = io.StringIO()
        try:
            with contextlib.redirect_stdout(buffer):
                code = verify_fused.main(
                    ["--dry-run", "--stage", "acc", "--stage", "par"]
                )
        finally:
            verify_fused.subprocess.call = original
        self.assertIn("test_segment_ops*", buffer.getvalue())
        self.assertIn("DP_RUN_FUSED_DEEPMD_PARITY=1", buffer.getvalue())
        self.assertEqual(code, 0)
        self.assertEqual(calls, [])

    def test_a_full_ladder_dry_run_needs_no_model_or_input(self) -> None:
        # The removed e2e rung used to require --model-file/--input-npz before
        # anything ran; --stage all must now be printable on any host.
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            code = verify_fused.main(["--dry-run", "--stage", "all"])
        self.assertEqual(code, 0)
        for stage in verify_fused.STAGES:
            self.assertIn(f"[{stage}]", buffer.getvalue())


class LadderTests(unittest.TestCase):
    def test_ladder_stops_at_the_first_failing_rung(self) -> None:
        calls: list[list[str]] = []

        def fail(command, **kwargs):
            calls.append(command)
            return 3

        original = verify_fused.subprocess.call
        verify_fused.subprocess.call = fail
        buffer = io.StringIO()
        try:
            with contextlib.redirect_stdout(buffer):
                code = verify_fused.main(
                    ["--stage", "acc", "--stage", "build", "--out-dir", "/tmp/vf-stop"]
                )
        finally:
            verify_fused.subprocess.call = original
        self.assertEqual(code, 1)
        self.assertEqual(len(calls), 1)          # build ran, accuracy never started
        self.assertIn("SKIP", buffer.getvalue())


if __name__ == "__main__":
    unittest.main()
