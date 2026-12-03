#!/usr/bin/env python3
"""Single-machine profiling entrypoint (direct DeepMD inference + single-card
LAMMPS), water and bcc Fe.

The ONE capture core is tools/profile/test_dpa4_inference_profile.py -- this
script only orchestrates. Multi-card LAMMPS lives in run_profile_multi.py;
everything shared is in tools/profile_runner.py.

Scenarios (run from the project root, inside the DTK environment):

* D1-plus-water3000     direct DeepPot eval, 3000-atom water (.pt, device 0)
* D2-plus-fe3456        direct DeepPot eval, 3456-atom bcc Fe (.pt, device 0)
* D3-air-triton-water3000  direct eval, Air + official Triton (--triton-infer
  --triton-parity: dense parity vs DP_TRITON_INFER=0 + kernel trace evidence)
* D4-air-triton-fe3456  same, bcc Fe
* L1-plus-water-single  LAMMPS single card, water (replicate 2,2,2 -> 36 000)
* L3-plus-fe-single     LAMMPS single card, bcc Fe (replicate 2,2,2 -> 27 648)
* L5-air-water-single   LAMMPS single card, water, Air control

Use the same --replicate in run_profile_multi.py so single-card and
multi-rank keep the same global atom count.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import profile_runner as pr

DEFAULT_OUT = "/root/private_data/lipengfei/test_result/profile-plus-single"


def build_scenarios(cfg) -> list[pr.Scenario]:
    scenarios: list[pr.Scenario] = []
    if not cfg.skip_direct:
        pt = Path(cfg.model_file)
        scenarios.append(pr.Scenario("D1-plus-water3000", "dpa4",
                                     model=pt, npz=Path(cfg.water3000), device=0))
        scenarios.append(pr.Scenario("D2-plus-fe3456", "dpa4",
                                     model=pt, npz=pr.FE_NPZ, device=0))
    if not cfg.skip_triton:
        # Official-Triton runs with the dense parity gate: each summary records
        # triton_parity (energy/force/virial vs DP_TRITON_INFER=0) and
        # triton.trace_evidence (official kernel hits in the trace).
        parity = dict(triton_infer=cfg.triton_level, triton_parity=True)
        scenarios.append(pr.Scenario("D3-air-triton-water3000", "dpa4",
                                     model=cfg.air_pt, npz=Path(cfg.water3000),
                                     device=0, **parity))
        scenarios.append(pr.Scenario("D4-air-triton-fe3456", "dpa4",
                                     model=cfg.air_pt, npz=pr.FE_NPZ,
                                     device=0, **parity))
    if not cfg.skip_lammps:
        pt2 = Path(cfg.pt2)
        common = dict(gpus=[0])
        scenarios.append(pr.Scenario("L1-plus-water-single", "lammps-single",
                                     model=pt2, data=pr.WATER_DATA,
                                     template=pr.WATER_TEMPLATE, **common))
        scenarios.append(pr.Scenario("L3-plus-fe-single", "lammps-single",
                                     model=pt2, data=pr.FE_DATA,
                                     template=pr.FE_TEMPLATE, **common))
        if not cfg.skip_air:
            scenarios.append(pr.Scenario("L5-air-water-single", "lammps-single",
                                         model=cfg.air_pt2, data=pr.WATER_DATA,
                                         template=pr.WATER_TEMPLATE, **common))
    return scenarios


def freeze_targets(cfg) -> list[tuple[Path, Path]]:
    """(.pt, .pt2) pairs to freeze before the LAMMPS scenarios."""
    targets: list[tuple[Path, Path]] = []
    if not cfg.skip_lammps:
        targets.append((Path(cfg.model_file), Path(cfg.pt2)))
        if not cfg.skip_air:
            targets.append((Path(cfg.air_pt), Path(cfg.air_pt2)))
    return targets


def main() -> int:
    p = argparse.ArgumentParser(
        description=__doc__.split("\n", 1)[0],
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    pr.add_common_args(p, multi=False)
    p.add_argument("--skip-direct", action="store_true", help="drop D1/D2")
    p.add_argument("--skip-triton", action="store_true",
                   help="drop D3/D4 official-Triton parity runs")
    p.add_argument("--triton-level", type=int, default=2, choices=(1, 2, 3),
                   help="DP_TRITON_INFER level for D3/D4 (default 2)")
    p.add_argument("--skip-lammps", action="store_true", help="drop L1/L3/L5")
    p.add_argument("--skip-air", action="store_true", help="drop the L5 Air control")
    cfg = pr.finalize_cfg(p.parse_args())
    return pr.run_matrix(build_scenarios, cfg,
                         freeze_targets=freeze_targets(cfg),
                         need_mpi=False, require_with_comm=False,
                         default_out=DEFAULT_OUT)


if __name__ == "__main__":
    sys.exit(main())
