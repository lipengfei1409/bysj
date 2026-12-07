#!/usr/bin/env python3
"""Compare DPA4 inference against a classical LAMMPS reference at t=0.

    python3 tools/profile/analysis/compare_baseline.py \
        --dump forces.dump --lammps-log lammps-baseline.log --units metal \
        --dpa4-npz dpa4-outputs.npz --input-npz fe_bcc_3000.npz \
        --json comparison.json

The baseline side comes from a LAMMPS `run 0` with a classical potential:
per-atom forces from write_dump and pe/press from the last thermo table. The
DPA4 side comes from the direct-inference outputs NPZ saved by
test_dpa4_inference_profile.py --save-outputs-npz, on the same geometry (the
shared input NPZ). Units are converted to eV, eV/A and eV/A^3 before
comparison; pressures are reported in bar.

This is an informational physics reference, not a pass/fail gate: for the
out-of-distribution metal systems it quantifies how far the model is from
the classical potential; for water it checks in-distribution plausibility.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

KCAL_MOL_TO_EV = 4.184 / 96.485332123  # 1 kcal/mol in eV
ATM_TO_EV_A3 = 101325.0 / 1.602176634e11  # 1 atm in eV/A^3
BAR_TO_EV_A3 = 1.0e5 / 1.602176634e11  # 1 bar in eV/A^3
EV_A3_TO_BAR = 1.602176634e6

FORCE_SCALE = {"real": KCAL_MOL_TO_EV, "metal": 1.0}
ENERGY_SCALE = {"real": KCAL_MOL_TO_EV, "metal": 1.0}
PRESSURE_SCALE = {"real": ATM_TO_EV_A3, "metal": BAR_TO_EV_A3}


def read_dump(path: Path):
    """Read a write_dump file; return (ids, types, coords, forces)."""
    lines = path.read_text().splitlines()
    i, columns = 0, None
    rows = []
    for i, line in enumerate(lines):
        if line.startswith("ITEM: ATOMS"):
            columns = line.split()[2:]
            rows = [np.array(later.split(), dtype=float) for later in lines[i + 1:]
                    if later.strip() and not later.startswith("ITEM:")]
            break
    if not columns or not rows:
        raise ValueError(f"no 'ITEM: ATOMS' table with rows in {path}")
    table = np.array(rows)
    column = {name: index for index, name in enumerate(columns)}

    def field(name):
        return table[:, column[name]]

    ids = field("id").astype(int)
    order = np.argsort(ids)
    return (ids[order], field("type")[order].astype(int),
            np.stack([field("x")[order], field("y")[order], field("z")[order]], axis=1),
            np.stack([field("fx")[order], field("fy")[order], field("fz")[order]], axis=1))


def read_thermo(path: Path) -> dict:
    """Return the last thermo table (header names -> values) from a log."""
    tables = []
    lines = path.read_text().splitlines()
    for i, line in enumerate(lines):
        parts = line.split()
        if parts and parts[0] == "Step" and len(parts) > 1:
            for later in lines[i + 1:]:
                fields = later.split()
                if fields and fields[0].lstrip("-").replace(".", "", 1).isdigit():
                    tables.append({name: float(value)
                                   for name, value in zip(parts, fields)})
                    break
                if fields and fields[0] == "Loop":
                    break
    if not tables:
        raise ValueError(f"no thermo table in {path}")
    return tables[-1]


def _frame0(array, name):
    value = np.asarray(array)
    if name == "energy":
        return float(np.asarray(value).reshape(-1)[0])
    if value.ndim == 3:  # [nframes, natoms, 3] or [nframes, 9]→3x3 handled by caller
        return value[0]
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--dump", type=Path, required=True,
                        help="LAMMPS write_dump output with fx fy fz, sorted by id")
    parser.add_argument("--lammps-log", dest="lammps_log", type=Path, required=True)
    parser.add_argument("--units", choices=("real", "metal"), required=True,
                        help="units block of the baseline run")
    parser.add_argument("--dpa4-npz", dest="dpa4_npz", type=Path, required=True,
                        help="energy/force/virial arrays from --save-outputs-npz")
    parser.add_argument("--input-npz", dest="input_npz", type=Path, required=True,
                        help="the input NPZ shared by both sides (coords, cells)")
    parser.add_argument("--json", type=Path, required=True, help="output comparison JSON")
    args = parser.parse_args()

    ids, _, _, base_forces = read_dump(args.dump)
    thermo = read_thermo(args.lammps_log)
    with np.load(args.input_npz) as input_npz:
        coords = np.asarray(input_npz["coords"]).reshape(-1, 3)
        cells = np.asarray(input_npz["cells"]).reshape(-1, 3, 3)[0]
    with np.load(args.dpa4_npz) as outputs:
        energy = float(np.asarray(outputs["energy"]).reshape(-1)[0])
        force = np.asarray(outputs["force"])
        force = force[0] if force.ndim == 3 else force
        virial = (np.asarray(outputs["virial"]).reshape(-1, 9)[0]
                  if "virial" in outputs.files else None)

    natoms = coords.shape[0]
    if not (base_forces.shape == (natoms, 3) and force.shape == (natoms, 3)):
        message = (f"atom-count mismatch: dump {base_forces.shape}, dpa4 {force.shape}, "
                   f"input {natoms}")
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({"return_code": 2, "error": message}, indent=2) + "\n")
        print(message)
        return 2

    fscale = FORCE_SCALE[args.units]
    base_forces = base_forces * fscale
    escale = ENERGY_SCALE[args.units]
    base_pe = thermo["PotEng"] * escale
    base_press_ev_a3 = thermo["Press"] * PRESSURE_SCALE[args.units]

    diff = force - base_forces
    corr = float(np.corrcoef(force.reshape(-1), base_forces.reshape(-1))[0, 1])
    report = {
        "return_code": 0,
        "units": args.units,
        "atom_count": natoms,
        "files": {name: str(path) for name, path in
                  (("dump", args.dump), ("log", args.lammps_log),
                   ("dpa4", args.dpa4_npz), ("input", args.input_npz))},
        "force": {
            "corr_xyz": corr,
            "rmsd_ev_per_ang": float(np.sqrt((diff ** 2).sum() / diff.size)),
            "max_abs_diff_ev_per_ang": float(np.abs(diff).max()),
            "norm_ratio_dpa4_over_baseline": float(
                np.linalg.norm(force) / np.linalg.norm(base_forces)),
            "note": "forces are the primary comparison; metals are "
                    "out-of-distribution for OMol25 models",
        },
        "energy": {
            "baseline_per_atom_ev": base_pe / natoms,
            "dpa4_per_atom_ev": energy / natoms,
            "delta_per_atom_ev": (energy - base_pe) / natoms,
            "note": "different energy zero points; compare scale, not sign",
        },
        "pressure": {
            "baseline_bar": base_press_ev_a3 * EV_A3_TO_BAR,
        },
    }
    volume = float(abs(np.linalg.det(cells)))
    # LAMMPS press = NkT/V + (1/3V) * sum_i r_i . f_i at t=0 without velocities;
    # the same configurational virial computed from the DPA4 forces directly.
    virial_from_forces = float(np.einsum("ij,ij->", coords, force))
    report["pressure"]["dpa4_from_forces_bar"] = virial_from_forces / (3 * volume) * EV_A3_TO_BAR
    if virial is not None:
        trace = float(np.trace(virial.reshape(3, 3)))
        report["pressure"]["dpa4_from_virial_trace_bar"] = trace / (3 * volume) * EV_A3_TO_BAR

    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(report, indent=2) + "\n")
    print(f"compare: force corr {corr:.4f} | rmsd "
          f"{report['force']['rmsd_ev_per_ang']:.3e} eV/A | max "
          f"{report['force']['max_abs_diff_ev_per_ang']:.3e} | dE/N "
          f"{report['energy']['delta_per_atom_ev']:+.3e} eV | P "
          f"{report['pressure']['baseline_bar']:.3e} vs "
          f"{report['pressure']['dpa4_from_forces_bar']:.3e} bar")
    return 0


if __name__ == "__main__":
    sys.exit(main())
