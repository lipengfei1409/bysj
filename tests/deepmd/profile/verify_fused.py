"""Run the fused-operator validation ladder in one command.

The ladder has six rungs, each answering a different question (see
``docs/operators.md`` §4):

===== ============================== =========================================
rung  question                       needs
===== ============================== =========================================
host  do the references and contracts hold?                nothing (any host)
build is the HIP extension built?                          DCU + hipcc
acc   is the operator numerically right?                   DCU
lat   is the operator faster than the ATen chain?          DCU
ope2e does the fused chain stay correct at operator scope? DCU
par   does the seam match DeepMD's own implementation?      DCU (no checkpoint)
===== ============================== =========================================

The model-level A/B rung that used to close this ladder (profile CLI
``--fused`` on, then compare two summaries) was removed: the profiling tool
measures stock DeepMD only, so operator-level evidence ends at ``ope2e`` and
``par``; model-level conclusions come from the DeepMD-only profile matrix
(D1-D4) instead.

Usage::

    # what would run?
    python tests/deepmd/profile/verify_fused.py --dry-run

    # the cheap rungs on any host
    python tests/deepmd/profile/verify_fused.py --stage host

    # the full ladder on a DCU
    python tests/deepmd/profile/verify_fused.py --stage all
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent


def _find_project(start: Path) -> Path:
    """Return the checkout root: the nearest ancestor with ``setup.py`` and ``tests/``.

    The checkout is not always named ``myproject`` -- on the DCU host the repo
    root is the directory the shell is already in -- so the root is discovered
    instead of counted from this file's depth.  Getting this wrong runs every
    command from the wrong cwd, which is what the first version did.
    """
    for parent in start.parents:
        if (parent / "setup.py").is_file() and (parent / "tests").is_dir():
            return parent
    return start.parents[2]


_PROJECT = _find_project(_HERE)
STAGES = ("host", "build", "acc", "lat", "ope2e", "par")
DEFAULT_OUT_DIR = Path("/root/private_data/lipengfei/test_result/verify")


def _python() -> str:
    return sys.executable or "python3"


def _base_env(project: Path) -> dict:
    env = dict(os.environ)
    python_dir = str(project / "python")
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = python_dir + (os.pathsep + existing if existing else "")
    return env


def build_plan(
    *,
    project: Path = _PROJECT,
    out_dir: Path = DEFAULT_OUT_DIR,
) -> dict[str, list[tuple[list[str], dict, str]]]:
    """Return ``{stage: [(argv, extra_env, label), ...]}``.

    Pure construction on purpose: ``--dry-run`` prints this and the tests assert
    it, so a typo in a unittest pattern shows up on a machine that has no DCU.
    """
    py = _python()
    plan: dict[str, list[tuple[list[str], dict, str]]] = {}

    plan["host"] = [
        ([py, "-m", "unittest", "discover", "-s", "tests/python"], {}, "python contracts"),
    ]
    plan["build"] = [
        ([py, "setup.py", "build_ext", "--inplace"], {"MAX_JOBS": "4"}, "HIP extension"),
    ]
    plan["acc"] = [
        ([py, "-m", "unittest", "discover", "-s", "tests/csrc/accuracy",
          "-p", "test_segment_ops*", "-v"], {}, "segment ops accuracy"),
        ([py, "-m", "unittest", "discover", "-s", "tests/csrc/accuracy",
          "-p", "test_slot_ops*", "-v"], {}, "slot ops accuracy"),
        ([py, "-m", "unittest", "discover", "-s", "tests/csrc/accuracy",
          "-p", "test_edge_combine*", "-v"], {}, "edge combine accuracy"),
    ]
    plan["lat"] = [
        ([py, "-m", "unittest", "discover", "-s", "tests/csrc/latency",
          "-p", "test_segment_ops*", "-v"],
         {"DPA4_RUN_SEGMENT_LATENCY": "1",
          "DPA4_SEGMENT_LATENCY_JSON": str(out_dir / "seg_latency.json")},
         "segment ops A/B latency"),
        ([py, "-m", "unittest", "discover", "-s", "tests/csrc/latency",
          "-p", "test_slot_ops*", "-v"],
         {"DPA4_RUN_SLOT_LATENCY": "1",
          "DPA4_SLOT_LATENCY_JSON": str(out_dir / "slot_latency.json")},
         "slot ops A/B latency"),
        ([py, "-m", "unittest", "discover", "-s", "tests/csrc/latency",
          "-p", "test_edge_combine*", "-v"],
         {"DPA4_RUN_EDGE_COMBINE_LATENCY": "1",
          "DPA4_EDGE_COMBINE_LATENCY_JSON": str(out_dir / "edge_combine_latency.json")},
         "edge combine A/B latency"),
    ]
    plan["ope2e"] = [
        ([py, "-m", "unittest", "discover", "-s", "tests/csrc/e2e",
          "-p", "test_edge_combine*", "-v"],
         {"DPA4_RUN_EDGE_COMBINE_E2E": "1"},
         "edge combine end-to-end (operator scope)"),
    ]
    plan["par"] = [
        ([py, "-m", "unittest", "discover", "-s", "tests/csrc/accuracy",
          "-p", "test_fused_deepmd_parity.py", "-v"],
         {"DP_RUN_FUSED_DEEPMD_PARITY": "1"}, "seam parity vs DeepMD"),
    ]
    return plan


def _run(command: list[str], env: dict, cwd: Path) -> int:
    print("$ " + " ".join(command), flush=True)
    return subprocess.call(command, cwd=str(cwd), env=env)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", action="append", choices=(*STAGES, "all"), default=[])
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    requested = args.stage or ["host"]
    # Always run the ladder in its canonical order: `--stage acc --stage build`
    # must not measure an extension that has not been built yet.
    stages = list(STAGES) if "all" in requested else [s for s in STAGES if s in requested]
    if not str(args.out_dir).strip():
        args.out_dir = DEFAULT_OUT_DIR
    plan = build_plan(out_dir=args.out_dir)

    if args.dry_run:
        for stage in stages:
            print(f"[{stage}]")
            for command, extra, label in plan.get(stage) or []:
                print(f"  # {label}")
                print("  $ " + " ".join(command))
                for key, value in extra.items():
                    print(f"    env {key}={value}")
        return 0

    print(f"project: {_PROJECT}")
    print(f"out dir: {args.out_dir}\n", flush=True)
    # Only the stage that writes artifacts needs the directory, so a host-only
    # run stays possible where /root is not writable.
    if "lat" in stages:
        try:
            args.out_dir.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            print(f"cannot create out dir {args.out_dir}: {error}", file=sys.stderr)
            return 2
    # A ladder: a failed rung makes every later rung meaningless (no extension,
    # no numbers, nothing to compare), so stop instead of piling up failures.
    results: list[tuple[str, str, str]] = []
    failed_stage: str | None = None
    for stage in stages:
        if failed_stage is not None:
            results.append((stage, "SKIP", f"not run: {failed_stage} failed"))
            continue
        entries = plan.get(stage) or []
        if not entries:
            results.append((stage, "SKIP", "no command configured"))
            continue
        env = _base_env(_PROJECT)
        for command, extra, label in entries:
            code = _run(command, dict(env, **extra), _PROJECT)
            if code != 0:
                results.append((stage, "FAIL", f"{label}: exit {code}"))
                failed_stage = stage
                break
        else:
            results.append((stage, "PASS", "all commands exited 0"))

    print("\n-- summary --")
    for label, status, detail in results:
        print(f"  {status:4s}  {label:20s} {detail}")
    return 1 if any(status == "FAIL" for _label, status, _detail in results) else 0


if __name__ == "__main__":
    sys.exit(main())
