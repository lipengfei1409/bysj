#!/usr/bin/env python3
"""Multi-card profiling entrypoint (multi-rank LAMMPS, one rank per GPU),
water and bcc Fe.

The ONE capture core is tools/profile/test_dpa4_inference_profile.py -- this
script only orchestrates. Single-machine (direct inference + single-card
LAMMPS) lives in run_profile_single.py; everything shared is in
tools/profile_runner.py.

Scenarios (run from the project root, inside the DTK environment), with
N = len(--gpu-ids) = rank count (2 for a first two-card pass, then 4/8):

* L2-plus-water-Nr  LAMMPS N ranks, water (replicate 2,2,2 -> 36 000 global)
* L4-plus-fe-Nr     LAMMPS N ranks, bcc Fe (replicate 2,2,2 -> 27 648 global)
* L6-air-water-Nr   LAMMPS N ranks, water, Air control (--skip-air drops it)

The rank count enters the scenario name and output directory, so 2/4/8-card
runs never overwrite each other. Multi-rank requires the frozen .pt2 to carry
the with-comm artifact (model/extra/forward_lower_with_comm.pt2); the runner
verifies this after freezing and refuses to launch without it. Use the same
--replicate as run_profile_single.py so the global atom count matches.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import profile_runner as pr

DEFAULT_OUT = "/root/private_data/lipengfei/test_result/profile-plus-multi"


def build_scenarios(cfg) -> list[pr.Scenario]:
    pt2, gpus = Path(cfg.pt2), cfg.gpu_ids
    ranks = f"{len(gpus)}r"
    scenarios = [
        pr.Scenario(f"L2-plus-water-{ranks}", "lammps",
                    model=pt2, data=pr.WATER_DATA, template=pr.WATER_TEMPLATE, gpus=gpus),
        pr.Scenario(f"L4-plus-fe-{ranks}", "lammps",
                    model=pt2, data=pr.FE_DATA, template=pr.FE_TEMPLATE, gpus=gpus),
    ]
    if not cfg.skip_air:
        scenarios.append(pr.Scenario(f"L6-air-water-{ranks}", "lammps",
                                      model=cfg.air_pt2, data=pr.WATER_DATA,
                                      template=pr.WATER_TEMPLATE, gpus=gpus))
    return scenarios


def freeze_targets(cfg) -> list[tuple[Path, Path]]:
    """(.pt, .pt2) pairs to freeze before the LAMMPS scenarios."""
    targets = [(Path(cfg.model_file), Path(cfg.pt2))]
    if not cfg.skip_air:
        targets.append((Path(cfg.air_pt), Path(cfg.air_pt2)))
    return targets


def main() -> int:
    p = argparse.ArgumentParser(
        description=__doc__.split("\n", 1)[0],
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    pr.add_common_args(p, multi=True)
    p.add_argument("--skip-air", action="store_true",
                   help="drop the L6 Air control")
    cfg = pr.finalize_cfg(p.parse_args())
    return pr.run_matrix(build_scenarios, cfg,
                         freeze_targets=freeze_targets(cfg),
                         need_mpi=True, require_with_comm=True,
                         default_out=DEFAULT_OUT)


if __name__ == "__main__":
    sys.exit(main())
