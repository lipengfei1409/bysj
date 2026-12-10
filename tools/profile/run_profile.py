#!/usr/bin/env python3
"""Profile DeepMD across systems and run modes, with a classical baseline.

    bash tools/profile/run_profile.sh direct|single|multi-rank|baseline

direct runs single-GPU DeepMD inference on the .pt checkpoints, with Triton
level 2 and the parity gate on. single runs single-rank LAMMPS on the .pt2
files. multi-rank runs LAMMPS with one rank per --gpu-ids entry, and the rank
count goes into the case name. baseline runs the classical potentials
(EAM metals, SPC/E water) and the .pt models on the same t=0 geometries and
compares forces, per-atom energy and pressure (informational reference).

The system axis is bcc Fe (64 directed edges/atom at 6 A), bcc W (58) and fcc
Ni (78), plus SPC/E water (60.6); all systems run on one model -- the Plus
checkpoint by default, swappable via --model-file/--pt2. Select systems with
--systems fe,w,ni,water. Metals default to 3000 atoms per rank. Multi-rank
replicates the system to 3000*N global atoms for N ranks (nominal owned atoms
per rank; ghost atoms are additional).

Capture lives in test_dpa4_inference_profile.py. This file handles the
freeze, input generation, resume, analysis and packaging around it. Run it
from the project root inside the DTK environment.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROFILE_DIR = Path(__file__).resolve().parent
PROFILE_TOOL = PROFILE_DIR / "test_dpa4_inference_profile.py"
ANALYZE_TOOL = PROFILE_DIR / "analysis" / "analyze_trace.py"
COMPARE_TOOL = PROFILE_DIR / "analysis" / "compare_baseline.py"

WATER_DATA = (ROOT.parent / "lammps" / "examples" / "rdf-adf" / "data.spce").resolve()
WATER3000_NPZ = PROFILE_DIR / "water_spce_3000.npz"   # generated from WATER_DATA
WATER3000_DATA = PROFILE_DIR / "water_spce_3000.data"  # same molecules, LAMMPS input
WATER_TEMPLATE = PROFILE_DIR / "dpa4_water_profile.template"

DEFAULT_MODEL_DIR = "/root/private_data/lipengfei/model/DPA4-OMol"
PLUS_PT_NAME = "DPA4-Plus-OMol25-100M-v20260820.pt"
DEFAULT_PT2 = "DPA4-Plus.pt2"
DEFAULT_LMP_EXE = "/root/private_data/lipengfei/lammps-install/bin/lmp"
DEFAULT_MPI_EXE = "/opt/mpi/bin/mpirun"

OUT_DIRS = {
    "direct": "/root/private_data/lipengfei/test_result/profile-direct",
    "single": "/root/private_data/lipengfei/test_result/profile-single",
    "multi-rank": "/root/private_data/lipengfei/test_result/profile-multi",
    "baseline": "/root/private_data/lipengfei/test_result/profile-baseline",
}

# Lattice-built metal systems on the Plus model, ordered by edge density at
# rcut 6.0 A: fe 64, w 58, ni 78 directed edges/atom. All are out-of-
# distribution for the molecular OMol25 models; forces carry no physics.
# key: element, lattice, alat A, mass amu, default cells, edges/atom.
CRYSTAL_SYSTEMS = {
    "fe": ("Fe", "bcc", 2.8665, 55.845, (10, 10, 15), 64),
    "w": ("W", "bcc", 3.165, 183.84, (10, 10, 15), 58),
    "ni": ("Ni", "fcc", 3.52, 58.71, (5, 10, 15), 78),
}
METAL_ORDER = ("fe", "w", "ni")

# Classical baselines: pair_style, potential file, element.
BASELINE_POTENTIALS = {
    "fe": ("eam/fs", "Fe_mm.eam.fs", "Fe"),
    "w": ("eam/alloy", "W_zhou.eam.alloy", "W"),
    "ni": ("eam", "Ni_u3.eam", "Ni"),
}
POTENTIALS_CANDIDATES = (
    Path("/root/private_data/lipengfei/lammps-install/share/lammps/potentials"),
    Path("/opt/lammps/potentials"),
    Path("/opt/lammps/share/lammps/potentials"),
    PROFILE_DIR / "potentials",
)

CRYSTAL_TEMPLATE_TEXT = """\
# DPA4 profiling template for the {lattice} {element} crystal (run_profile.py).
# Profiling input only. OMol25 models are molecular, so forces on a metal
# carry no physical meaning and sit far out of distribution; one NVE step of
# them would throw atoms out of the box. fix setforce 0 keeps the atoms put
# while pair deepmd still computes every call: the timing is unaffected.
units real
atom_style atomic
boundary p p p
atom_modify map yes
read_data ${{data}}
replicate ${{rx}} ${{ry}} ${{rz}}
pair_style deepmd ${{model}}
pair_coeff * * {element}
velocity all create 300.0 20261113 mom yes rot yes dist gaussian
timestep 0.25
fix integrate all nve
fix hold all setforce 0.0 0.0 0.0
thermo 1
thermo_style custom step atoms temp pe ke etotal
dump trajectory all custom 1 trajectory.lammpstrj id type x y z
dump_modify trajectory sort id
run ${{steps}}
"""

METAL_BASELINE_TEXT = """\
# Classical-potential reference at the same t=0 geometry (run_profile.py baseline).
# units metal: energy in eV, forces in eV/A, pressure in bar.
units metal
atom_style atomic
boundary p p p
atom_modify map yes
read_data ${data}
pair_style ${pair_style}
pair_coeff * * ${potfile} ${element}
thermo_style custom step pe press
run 0
write_dump all custom ${dump} id type x y z fx fy fz modify sort id
"""

WATER_BASELINE_TEXT = """\
# SPC/E reference at the same t=0 geometry (run_profile.py baseline).
# units real: energy in kcal/mol, forces in kcal/mol/A, pressure in atm.
# Parameters follow the stock LAMMPS SPC/E example, including the same
# special_bonds convention as the DPA4 water template.
units real
atom_style full
boundary p p p
atom_modify map yes
bond_style harmonic
angle_style harmonic
special_bonds lj/coul 1.0e-100 1.0e-100 1.0
read_data ${data}
bond_coeff 1 1000.00 1.000
angle_coeff 1 100.0 109.47
pair_style lj/cut/coul/long 10.0
pair_coeff 1 1 0.1553 3.166
pair_coeff 2 2 0.0 0.0
kspace_style pppm 1.0e-4
thermo_style custom step pe press
run 0
write_dump all custom ${dump} id type q x y z fx fy fz modify sort id
"""


# --------------------------------------------------------------------------- #
# cases


class Case:
    def __init__(self, name, mode, model, **kw):
        self.__dict__.update(name=name, mode=mode, model=model, **kw)
        # mode: dpa4 | lammps-single | lammps | baseline


def case_argv(sc: Case, cfg, out_dir: Path) -> list[str]:
    argv = [sys.executable, str(PROFILE_TOOL), sc.mode]
    if sc.mode == "dpa4":
        argv += ["--model-file", str(sc.model), "--input-npz", str(sc.npz),
                 "--fixed-input", "--device", f"cuda:{sc.device}",
                 "--output-dir", str(out_dir)]
        if getattr(sc, "triton_infer", None) is not None:
            argv += ["--triton-infer", str(sc.triton_infer)]
        if getattr(sc, "triton_parity", False):
            argv += ["--triton-parity"]
        return argv
    argv += ["--model-file", str(sc.model), "--data-file", str(sc.data),
             "--lammps-input", str(sc.template), "--lammps-exe", cfg.lammps_exe,
             "--gpu-ids", ",".join(map(str, sc.gpus)),
             "--replicate", ",".join(map(str, cfg.replicate)),
             "--steps", str(cfg.steps), "--profile-skip", str(cfg.profile_skip),
             "--profile-calls", str(cfg.profile_calls), "--output-dir", str(out_dir)]
    if len(sc.gpus) > 1:
        argv += ["--world-size", str(len(sc.gpus)), "--mpi-exe", cfg.mpi_exe]
    return argv


# --------------------------------------------------------------------------- #
# resume detection / output validation (same layout the capture core writes)


def _read_json(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def direct_status(out_dir: Path):
    for path in sorted(out_dir.glob("dpa4_*/dpa4_inference_profile_summary.json"),
                       reverse=True):
        data = _read_json(path)
        if data and data.get("return_code") == 0:
            return True, data
    return False, None


def lammps_status(out_dir: Path, mode: str):
    for run in sorted((out_dir / mode).glob("run_*"), reverse=True):
        data = _read_json(run / "profile_summary.json")
        if data and data.get("return_code") == 0 and data.get("profile_valid"):
            return True, run, data
    return False, None, None


def case_status(sc: Case, out_dir: Path) -> bool:
    if sc.mode == "dpa4":
        done, summary = direct_status(out_dir)
        count_key = "atom_count"
    else:
        done, _, summary = lammps_status(out_dir, sc.mode)
        count_key = "requested_atom_count"
    expected = getattr(sc, "atom_count", None)
    return done and (expected is None or summary.get(count_key) == expected)


def _rank_no(p: Path) -> int:
    for part in p.stem.split("_"):
        if part.startswith("rank") and part[4:].isdigit():
            return int(part[4:])
    return 0


def find_traces(sc: Case, out_dir: Path) -> list[Path]:
    if sc.mode == "dpa4":
        return sorted(out_dir.glob("dpa4_*/dpa4_inference_trace.json"))[-1:]
    run = lammps_status(out_dir, sc.mode)[1]
    if run is None:
        return []
    traces = [p for p in sorted(run.glob("deepmd_profile_*.json"))
              if not p.name.endswith(".summary.json")]
    if len(sc.gpus) > 1:
        traces.sort(key=_rank_no)
    return traces


# --------------------------------------------------------------------------- #
# freeze + input generation


def preflight(cfg) -> None:
    import torch

    if not (torch.cuda.is_available() and torch.version.hip):
        raise SystemExit("preflight: torch is not a HIP/DCU build; run inside "
                         "`source /opt/dtk/env.sh`")
    count = torch.cuda.device_count()
    print(f"preflight: torch {torch.__version__} | hip {torch.version.hip} | "
          f"{count} devices | {torch.cuda.get_device_name(0)}")
    if any(index >= count for index in cfg.gpu_ids):
        raise SystemExit(f"preflight: requested GPU IDs {cfg.gpu_ids}, but only {count} "
                         "devices are visible; refusing to change the rank count")


def with_comm_ok(pt2: Path) -> bool:
    import zipfile

    with zipfile.ZipFile(pt2) as zf:
        return any(n.endswith("model/extra/forward_lower_with_comm.pt2") for n in zf.namelist())


def pt2_complete(pt2: Path) -> bool:
    import zipfile

    try:
        with zipfile.ZipFile(pt2) as zf:
            names = zf.namelist()
    except Exception:
        return False
    return any(n.endswith("model/extra/metadata.json") for n in names)


def ensure_pt2(pt: Path, pt2: Path, cfg, log_dir: Path, *, require_with_comm: bool) -> Path:
    """Freeze a .pt checkpoint into a .pt2 and verify the with-comm artifact."""
    label = pt2.stem
    if pt2.exists() and not cfg.force:
        if with_comm_ok(pt2):
            print(f"freeze: {label}: exists with with-comm, skip")
            return pt2
        if not pt2_complete(pt2):
            print(f"freeze: {label}: exists but incomplete, re-freezing")
        elif not require_with_comm:
            print(f"freeze: {label}: single-rank copy without with-comm, skip; "
                  f"multi-rank re-freezes")
            return pt2
        else:
            print(f"freeze: {label}: without with-comm, re-freezing")
    dp = shutil.which("dp")
    argv = ([dp, "--pt", "freeze", "-c", str(pt), "-o", str(pt2)] if dp else
            [sys.executable, "-m", "deepmd.pt.entrypoints.main",
             "freeze", "-c", str(pt), "-o", str(pt2)])
    if dp is None:
        print("freeze: `dp` not on PATH; using deepmd.pt.entrypoints.main")
    log = log_dir / f"freeze-{label}.log"
    print(f"freeze: {label}: running (log {log}); AOTI takes minutes")
    # Pin the kernel levels baked into the .pt2. A shell that sourced the
    # runtime env file exports DP_TRITON_INFER=0, and freeze treats any
    # present value as an explicit override, silently baking eager kernels
    # into the archive the profile is supposed to time at level 2.
    freeze_env = dict(os.environ, DP_TRITON_INFER="2", DP_CUDA_INFER="1")
    with log.open("w") as fh:
        rc = subprocess.run(argv, cwd=ROOT, env=freeze_env,
                            stdout=fh, stderr=subprocess.STDOUT).returncode
    if rc != 0 or not pt2.exists():
        sys.stdout.write(log.read_text()[-4000:])
        raise SystemExit(f"freeze failed for {label} (rc={rc})")
    if not with_comm_ok(pt2):
        message = (f"{pt2} has no model/extra/forward_lower_with_comm.pt2; SeZM "
                   f"should auto-export it; attach freeze-{label}.log")
        if require_with_comm:
            raise SystemExit(message)
        print(f"freeze: {label}: WARNING: no with-comm artifact, single-rank only")
    return pt2


def _crystal_paths(key: str, lattice: str, atoms: int):
    stem = f"{key}_{lattice}_{atoms}"
    return {"data": PROFILE_DIR / f"{stem}.data",
            "npz": PROFILE_DIR / f"{stem}.npz",
            "template": PROFILE_DIR / f"dpa4_{key}_profile.template"}


def _validate_crystal_artifacts(cfg, key: str) -> bool:
    crystal = cfg.crystal[key]
    if not all(p.exists() for p in (crystal.data, crystal.npz, crystal.template)):
        return False
    sys.path.insert(0, str(PROFILE_DIR))
    import numpy as np
    import test_dpa4_inference_profile as tool

    a = tool._read_lammps_system(crystal.data)
    b = tool._load_npz_system(crystal.npz)
    expected_cell = np.diag(np.asarray(crystal.cells) * crystal.alat)
    if (a[0].shape[1] != crystal.atoms or b[0].shape[1] != crystal.atoms
            or not np.allclose(a[0], b[0])
            or not np.allclose(np.asarray(a[2]), expected_cell.reshape(1, 9))
            or not np.allclose(np.asarray(a[2]), np.asarray(b[2]))
            or not np.all(a[1] == 0) or not np.all(b[1] == 0)
            or tool._lammps_atom_count(crystal.data) != crystal.atoms):
        return False
    text = crystal.template.read_text()
    if "setforce" not in text:
        # Templates written before the fix-hold guard let out-of-distribution
        # forces blow atoms out of the box (Lost atoms). Regenerate them.
        return False
    tool._validate_lammps_template(text, cfg.replicate)
    return True


def _lattice_points(lattice: str, alat: float):
    import numpy as np

    if lattice == "bcc":
        return np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]]) * alat, 2
    return (np.array([[0.0, 0.0, 0.0], [0.0, 0.5, 0.5],
                      [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]]) * alat, 4)


def generate_crystal(cfg, key: str) -> None:
    crystal = cfg.crystal[key]
    if not cfg.force and _validate_crystal_artifacts(cfg, key):
        print(f"{key}-system: {crystal.atoms} atoms present, round-trip OK, skip")
        return
    import numpy as np

    cells, alat, rcut = crystal.cells, crystal.alat, 6.0
    base, _ = _lattice_points(crystal.lattice, alat)
    axes = [np.arange(n, dtype=np.float64) * alat for n in cells]
    coords = np.concatenate([base + np.array([i, j, k])
                             for i in axes[0] for j in axes[1] for k in axes[2]])
    box = np.asarray(cells) * alat
    lines = [f"{crystal.lattice} {crystal.element} {len(coords)} atoms, "
             f"a={alat} A (profiling input, no physics)", "",
             f"{len(coords)} atoms", "1 atom types", "",
             f"0.0 {box[0]:.6f} xlo xhi", f"0.0 {box[1]:.6f} ylo yhi",
             f"0.0 {box[2]:.6f} zlo zhi",
             "", "Masses", "", f"1 {crystal.mass}", "", "Atoms # atomic", ""]
    lines += [f"{n} 1 {x:.6f} {y:.6f} {z:.6f}" for n, (x, y, z) in enumerate(coords, 1)]
    crystal.data.write_text("\n".join(lines) + "\n")
    np.savez(crystal.npz, coords=coords[None].astype(np.float64),
             atom_types=np.zeros((1, len(coords)), dtype=np.int32),
             cells=np.diag(box).reshape(1, 9),
             type_map=np.asarray([crystal.element], dtype=np.str_))
    crystal.template.write_text(CRYSTAL_TEMPLATE_TEXT.format(
        lattice=crystal.lattice, element=crystal.element))

    n, edges = len(coords), 0
    for s in range(0, n, 512):
        d = coords[None, :, :] - coords[s:s + 512, None, :]
        d -= box * np.round(d / box)
        dist2 = np.einsum("ijk,ijk->ij", d, d)
        edges += int(((dist2 < rcut * rcut) & (dist2 > 1e-8)).sum())
    print(f"{key}-system: atoms {n} | box {box.tolist()} A | directed edges {edges} "
          f"({edges / n:.1f}/atom, {crystal.lattice} expects {crystal.edges_per_atom})")
    assert n == crystal.atoms and edges == crystal.edges_per_atom * n, (n, edges)
    if not _validate_crystal_artifacts(cfg, key):
        raise SystemExit(f"{key}-system: round-trip validation failed")


def _water_template_text() -> str:
    sys.path.insert(0, str(PROFILE_DIR))
    import test_dpa4_inference_profile as tool

    return tool.WATER_TEMPLATE_TEXT


def _validate_water_artifacts(cfg) -> bool:
    if not (WATER3000_NPZ.exists() and WATER3000_DATA.exists()
            and WATER_TEMPLATE.exists()):
        return False
    sys.path.insert(0, str(PROFILE_DIR))
    import numpy as np
    import test_dpa4_inference_profile as tool

    coords, types, _ = tool._load_npz_system(WATER3000_NPZ)
    if not (coords.shape[1] == 3000
            and set(np.unique(types).tolist()) <= {0, 1}
            and tool._lammps_atom_count(WATER3000_DATA) == 3000):
        return False
    tool._validate_lammps_template(WATER_TEMPLATE.read_text(), cfg.replicate)
    return True


def generate_water(cfg) -> None:
    """3000-atom SPC/E water (1000 molecules) from the LAMMPS geometry: the
    direct NPZ, the single/multi-rank data file and the LAMMPS input."""
    if not WATER_TEMPLATE.exists() or cfg.force:
        WATER_TEMPLATE.write_text(_water_template_text())
    if WATER3000_NPZ.exists() and WATER3000_DATA.exists() and not cfg.force:
        if _validate_water_artifacts(cfg):
            print("water-input: 3000 atoms present and valid, skip")
            return
    WATER3000_NPZ.unlink(missing_ok=True)
    WATER3000_DATA.unlink(missing_ok=True)
    argv = [sys.executable, str(PROFILE_TOOL), "generate-data",
            "--geometry", str(WATER_DATA), "--atoms", "3000",
            "--output-data", str(WATER3000_DATA),
            "--output-npz", str(WATER3000_NPZ),
            "--input-type-map", "O,H"]
    print("+", " ".join(argv))
    done = subprocess.run(argv, check=False)
    if done.returncode != 0:
        raise SystemExit(f"generate-data failed rc={done.returncode} "
                         f"(needs {WATER_DATA})")
    if not _validate_water_artifacts(cfg):
        raise SystemExit("water-input: validation failed "
                         "(expected 3000 atoms, types O/H only)")
    print(f"water-input: 3000 atoms (1000 SPC/E molecules) from {WATER_DATA.name}")


def freeze_targets(cfg) -> list[tuple[Path, Path]]:
    return [(Path(cfg.model_file), Path(cfg.pt2))]


# --------------------------------------------------------------------------- #
# execution


def run_case(sc: Case, cfg, out_dir: Path, log_path: Path) -> dict:
    argv = case_argv(sc, cfg, out_dir)
    print(f"\n=== {sc.name}: {argv[2]}, log at {log_path}")
    started = time.perf_counter()
    with log_path.open("w") as fh:
        rc = subprocess.run(argv, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT).returncode
    record = {"command": argv, "return_code": rc,
              "elapsed_seconds": round(time.perf_counter() - started, 1)}
    if sc.mode == "dpa4":
        done, summary = direct_status(out_dir)
        if done:
            record.update(complete=True, backend=summary.get("backend"),
                          atom_count=summary.get("atom_count"),
                          triton=summary.get("triton"),
                          triton_parity=summary.get("triton_parity"))
    else:
        done, run, summary = lammps_status(out_dir, sc.mode)
        if done:
            record.update(complete=True, run_dir=str(run), ranks=summary.get("ranks"))
    record["complete"] = rc == 0 and case_status(sc, out_dir)
    if rc != 0 and not record["complete"]:
        record["log_tail"] = log_path.read_text()[-1500:]
    return record


def analyze_case(sc: Case, out_dir: Path) -> dict:
    traces = find_traces(sc, out_dir)
    record = {"traces": [str(t) for t in traces], "analyses": []}
    single_rank = sc.mode == "dpa4" or len(sc.gpus) == 1
    for i, trace in enumerate(traces):
        suffix = "analysis.json" if single_rank else f"analysis-rank{i}.json"
        out_json = out_dir / suffix
        argv = [sys.executable, str(ANALYZE_TOOL), str(trace), "--json", str(out_json)]
        rc = subprocess.run(argv, cwd=ROOT, capture_output=True, text=True).returncode
        record["analyses"].append({"trace": str(trace), "json": str(out_json),
                                   "return_code": rc})
        print(f"analyze: {sc.name}: rank{i} -> {out_json} (rc={rc})")
    return record


def pack(out_dir: Path) -> Path:
    tar_path = out_dir.parent / f"{out_dir.name}-results.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tar:
        tar.add(out_dir, arcname=out_dir.name)
    print(f"pack: {tar_path} ({tar_path.stat().st_size / 1e6:.1f} MB)")
    return tar_path


# --------------------------------------------------------------------------- #
# baseline mode: classical potential + .pt model on the same t=0 geometry


def find_potfile(cfg, name: str) -> Path | None:
    bases = ([Path(cfg.potentials_dir)] if cfg.potentials_dir else []) + \
        list(POTENTIALS_CANDIDATES)
    for base in bases:
        if (base / name).is_file():
            return (base / name).resolve()
    return None


def build_baseline_cases(cfg) -> list[Case]:
    cases = []
    for key in (k for k in METAL_ORDER if k in cfg.systems):
        crystal = cfg.crystal[key]
        pair_style, potname, element = BASELINE_POTENTIALS[key]
        cases.append(Case(f"{key}-baseline", "baseline",
                          model=Path(cfg.model_file), npz=crystal.npz, data=crystal.data,
                          units="metal", element=element, pair_style=pair_style,
                          potfile=find_potfile(cfg, potname), potname=potname,
                          template_text=METAL_BASELINE_TEXT, atom_count=crystal.atoms))
    if "water" in cfg.systems:
        cases.append(Case("water-baseline", "baseline", model=Path(cfg.model_file),
                          npz=WATER3000_NPZ, data=WATER3000_DATA, units="real",
                          element="SPC/E", pair_style=None, potfile=None,
                          potname=None, template_text=WATER_BASELINE_TEXT,
                          atom_count=3000))
    return cases


def baseline_status(sc: Case, case_dir: Path) -> bool:
    data = _read_json(case_dir / "comparison.json")
    expected = getattr(sc, "atom_count", None)
    return bool(data and data.get("return_code") == 0
                and (expected is None or data.get("atom_count") == expected))


def baseline_lmp_argv(sc: Case, cfg) -> list[str]:
    argv = [cfg.lammps_exe, "-in", "in.baseline",
            "-var", "data", str(Path(sc.data).resolve()),
            "-var", "dump", "forces.dump", "-log", "lammps-baseline.log"]
    if sc.potfile is not None:
        argv += ["-var", "potfile", str(sc.potfile), "-var", "element", sc.element]
    return argv


def baseline_dpa4_argv(sc: Case, case_dir: Path) -> list[str]:
    return [sys.executable, str(PROFILE_TOOL), "dpa4",
            "--model-file", str(sc.model), "--input-npz", str(sc.npz),
            "--fixed-input", "--device", "cuda:0",
            "--output-dir", str(case_dir / "dpa4"),
            "--no-profile", "--iterations", "1",
            "--save-outputs-npz", str(case_dir / "dpa4-outputs.npz")]


def baseline_compare_argv(sc: Case, case_dir: Path) -> list[str]:
    return [sys.executable, str(COMPARE_TOOL),
            "--dump", str(case_dir / "forces.dump"),
            "--lammps-log", str(case_dir / "lammps-baseline.log"),
            "--units", sc.units,
            "--dpa4-npz", str(case_dir / "dpa4-outputs.npz"),
            "--input-npz", str(sc.npz),
            "--json", str(case_dir / "comparison.json")]


def _run(argv: list[str], cwd: Path, log_path: Path) -> int:
    with log_path.open("w") as fh:
        return subprocess.run(argv, cwd=cwd, stdout=fh,
                              stderr=subprocess.STDOUT).returncode


def run_baseline(cfg) -> int:
    out_dir = Path(cfg.out or OUT_DIRS["baseline"]).resolve()
    cases = build_baseline_cases(cfg)

    print(f"plan: {len(cases)} baseline cases -> {out_dir}")
    for sc in cases:
        pot = sc.potname if sc.potfile is None else f"{sc.potname} ({sc.potfile})"
        print(f"  - {sc.name:16s} {sc.pair_style or 'spce'} | {pot or 'inline'} | "
              f"{sc.atom_count} atoms")

    if cfg.dry_run:
        for sc in cases:
            case_dir = out_dir / sc.name
            print("\n" + " ".join(baseline_lmp_argv(sc, cfg)))
            print(" ".join(baseline_dpa4_argv(sc, case_dir)))
            print(" ".join(baseline_compare_argv(sc, case_dir)))
        print("\ndry-run: nothing executed")
        return 0

    missing_potfiles = [sc.potname for sc in cases
                        if sc.potname is not None and sc.potfile is None]
    if missing_potfiles:
        bases = [str(b) for b in POTENTIALS_CANDIDATES]
        if cfg.potentials_dir:
            bases.insert(0, str(Path(cfg.potentials_dir)))
        raise SystemExit(f"baseline: missing EAM potential files {missing_potfiles}; "
                         f"looked in {bases}; copy them from the lammps checkout "
                         f"(lammps/potentials) into one of those directories")

    preflight(cfg)

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.json"
    manifest = {"argv": sys.argv, "started": time.strftime("%Y-%m-%d %H:%M:%S"),
                "mode": "baseline", "cases": {}}
    if manifest_path.exists() and not cfg.force:
        old = _read_json(manifest_path) or {}
        manifest["cases"] = old.get("cases") or {}

    def save_manifest():
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")

    for key in (k for k in METAL_ORDER if k in cfg.systems):
        generate_crystal(cfg, key)
    if "water" in cfg.systems:
        generate_water(cfg)

    missing = [p for p in _baseline_inputs(cases, cfg) if not p.exists()]
    if missing:
        raise SystemExit(f"preflight: missing inputs: {[str(m) for m in missing]}")

    for sc in cases:
        case_dir = out_dir / sc.name
        case_dir.mkdir(parents=True, exist_ok=True)
        if not cfg.force and baseline_status(sc, case_dir):
            print(f"\n=== {sc.name}: complete on disk, skip (use --force)")
            continue
        (case_dir / "in.baseline").write_text(sc.template_text)
        started = time.perf_counter()

        rc_lmp = _run(baseline_lmp_argv(sc, cfg), case_dir, case_dir / "launch-lmp.log")
        rc_dpa4 = (_run(baseline_dpa4_argv(sc, case_dir), ROOT,
                        case_dir / "launch-dpa4.log")
                   if rc_lmp == 0 else 1)
        rc_cmp = (_run(baseline_compare_argv(sc, case_dir), ROOT,
                       case_dir / "launch-compare.log")
                  if rc_lmp == 0 and rc_dpa4 == 0 else 1)
        if rc_lmp != 0:
            print((case_dir / "launch-lmp.log").read_text()[-1500:])
        elif rc_dpa4 != 0:
            print((case_dir / "launch-dpa4.log").read_text()[-1500:])

        comparison = _read_json(case_dir / "comparison.json") or {}
        record = {"lammps_return_code": rc_lmp, "dpa4_return_code": rc_dpa4,
                  "compare_return_code": rc_cmp,
                  "elapsed_seconds": round(time.perf_counter() - started, 1),
                  "complete": bool(rc_lmp == 0 and rc_dpa4 == 0 and rc_cmp == 0
                                   and baseline_status(sc, case_dir)),
                  "summary": {k: comparison.get(k) for k in
                              ("force", "energy", "pressure")}}
        manifest["cases"][sc.name] = record
        save_manifest()
        ok = record["complete"] and comparison
        line = (f"force corr {comparison['force']['corr_xyz']:.4f} | "
                f"rmsd {comparison['force']['rmsd_ev_per_ang']:.3e} eV/A"
                ) if ok else "no comparison"
        print(f"=== {sc.name}: {'OK' if record['complete'] else 'FAILED'} "
              f"in {record['elapsed_seconds']} s | {line}")

    print("\nsummary")
    for sc in cases:
        rec = manifest["cases"].get(sc.name, {})
        print(f"  {sc.name:16s} {'OK' if rec.get('complete') else 'failed/absent':12s} "
              f"{rec.get('elapsed_seconds', '-')} s")
    if cfg.pack:
        pack(out_dir)
    print("\nnext: the comparison is informational; for the metals expect large "
          "deviations (out-of-distribution), for water the force correlation is "
          "the in-distribution plausibility check.")
    return 0


def _baseline_inputs(cases: list[Case], cfg) -> list[Path]:
    inputs = set()
    for sc in cases:
        inputs |= {Path(sc.model), Path(sc.npz), Path(sc.data)}
        if sc.potfile is not None:
            inputs.add(Path(sc.potfile))
    inputs.add(Path(cfg.lammps_exe))
    return sorted(inputs)


# --------------------------------------------------------------------------- #
# CLI


def add_common_args(p: argparse.ArgumentParser, *, multi: bool) -> None:
    p.add_argument("--model-file", default=None,
                   help=f".pt checkpoint, default Plus ({DEFAULT_MODEL_DIR}/{PLUS_PT_NAME}); "
                        "swap to profile another DPA4 model")
    p.add_argument("--pt2", default=None,
                   help=f".pt2 target, default {DEFAULT_MODEL_DIR}/{DEFAULT_PT2}; "
                        "must match --model-file when swapped")
    p.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    p.add_argument("--lammps-exe", default=DEFAULT_LMP_EXE)
    p.add_argument("--systems", default="fe,w,ni,water",
                   help="comma list among fe,w,ni,water; every system runs on "
                        "the one model selected by --model-file/--pt2 "
                        "(default all four)")
    p.add_argument("--potentials-dir", default=None,
                   help="extra directory for EAM potential files (baseline mode; "
                        "searched first, then the built-in candidates)")
    p.add_argument("--fe-cells", default="10,10,15",
                   help="bcc Fe cells nx,ny,nz; default 10,10,15 gives 3000 atoms. "
                        "One integer selects a cube (8 gives 1024 atoms).")
    p.add_argument("--replicate", default=None,
                   help="LAMMPS replication nx,ny,nz; defaults to 1,1,1 for single "
                        "and balanced rank-count replication for multi-rank")
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--profile-skip", dest="profile_skip", type=int, default=5)
    p.add_argument("--profile-calls", dest="profile_calls", type=int, default=10)
    p.add_argument("--out", default=None, help="output root (manifest lives here)")
    p.add_argument("--no-analysis", dest="analysis", action="store_false")
    p.add_argument("--no-pack", dest="pack", action="store_false")
    p.add_argument("--force", action="store_true", help="rerun completed runs too")
    p.add_argument("--dry-run", action="store_true",
                   help="print the plan and every command; execute nothing")
    if multi:
        p.add_argument("--mpi-exe", default=DEFAULT_MPI_EXE)
        p.add_argument("--gpu-ids", default="0,1",
                       help="visible GPU indices; the count is the rank count (2/4/8)")


def _rank_replication(ranks: int) -> tuple[int, int, int]:
    """Near-cubic replication whose product is exactly the MPI rank count."""
    factors = [(x, y, ranks // (x * y))
               for x in range(1, math.isqrt(ranks) + 1) if ranks % x == 0
               for y in range(x, math.isqrt(ranks // x) + 1)
               if (ranks // x) % y == 0]
    return min(factors, key=lambda dims: dims[2] - dims[0])


def finalize_cfg(args):
    model_dir = Path(args.model_dir)
    if args.model_file is None:
        args.model_file = str(model_dir / PLUS_PT_NAME)
    if args.pt2 is None:
        args.pt2 = str(model_dir / DEFAULT_PT2)
    multi = getattr(args, "mode", None) == "multi-rank" or hasattr(args, "mpi_exe")
    args.gpu_ids = [int(x) for x in getattr(args, "gpu_ids", "0").split(",") if x.strip()]
    if not args.gpu_ids or min(args.gpu_ids) < 0 or len(set(args.gpu_ids)) != len(args.gpu_ids):
        raise ValueError("--gpu-ids must contain distinct nonnegative device indices")
    if multi and len(args.gpu_ids) < 2:
        raise ValueError("multi-rank requires at least two GPU IDs; use single for one rank")
    ranks = len(args.gpu_ids) if multi else 1
    args.replicate = (tuple(int(x) for x in args.replicate.split(","))
                      if args.replicate is not None else _rank_replication(ranks))
    if len(args.replicate) != 3 or any(x < 1 for x in args.replicate):
        raise ValueError("--replicate must contain three positive integers")
    if multi and math.prod(args.replicate) != ranks:
        raise ValueError("multi-rank --replicate product must equal the rank count "
                         "to keep one base input per rank")

    systems = [s.strip().lower() for s in str(args.systems).split(",") if s.strip()]
    unknown = [s for s in systems if s not in CRYSTAL_SYSTEMS and s != "water"]
    if unknown or not systems:
        raise ValueError(f"--systems accepts fe,w,ni,water; got {args.systems}")
    args.systems = list(dict.fromkeys(systems))

    fe_cells = tuple(int(x) for x in str(args.fe_cells).split(","))
    fe_cells = fe_cells * 3 if len(fe_cells) == 1 else fe_cells
    if len(fe_cells) != 3 or min(fe_cells) < 5:
        raise ValueError("--fe-cells needs three counts >= 5 "
                         "(box must exceed twice the 6 A cutoff)")

    args.crystal = {}
    for key, (element, lattice, alat, mass, cells, edges) in CRYSTAL_SYSTEMS.items():
        cells = fe_cells if key == "fe" else cells
        per_cell = 2 if lattice == "bcc" else 4
        atoms = per_cell * math.prod(cells)
        crystal = {"element": element, "lattice": lattice, "alat": alat,
                   "mass": mass, "cells": cells, "edges_per_atom": edges,
                   "atoms": atoms, "lammps_atoms": atoms}
        crystal.update(_crystal_paths(key, lattice, atoms))
        args.crystal[key] = argparse.Namespace(**crystal)
    for copies in args.replicate:
        for crystal in args.crystal.values():
            crystal.lammps_atoms *= copies
    args.water_lammps_atoms = 3000 * math.prod(args.replicate)
    args.triton_level = 2
    return args


def _selected_metals(cfg):
    return [k for k in METAL_ORDER if k in cfg.systems]


def build_cases(cfg, mode: str) -> list[Case]:
    if mode == "direct":
        cases = []
        for key in _selected_metals(cfg):
            crystal = cfg.crystal[key]
            # Metals are out-of-distribution for the OMol25 models: forces and
            # energies are physically meaningless garbage at ~1e5-1e10 scale,
            # where fp32 summation-order differences amplify to O(1) relative
            # error. Parity there only measures cancellation noise, so the
            # metal cases run timing-only; water keeps the numeric gate.
            cases.append(Case(f"{key}-plus", "dpa4", model=Path(cfg.model_file),
                              npz=crystal.npz, device=0, atom_count=crystal.atoms,
                              triton_infer=cfg.triton_level))
        if "water" in cfg.systems:
            cases.append(Case("water-plus", "dpa4", model=Path(cfg.model_file),
                              npz=WATER3000_NPZ, device=0, atom_count=3000,
                              triton_infer=cfg.triton_level, triton_parity=True))
        return cases
    gpus = cfg.gpu_ids if mode == "multi-rank" else [0]
    rank_suffix = f"-{len(gpus)}r" if mode == "multi-rank" else ""
    default_total = 3000 * len(gpus)
    lammps_mode = "lammps-single" if mode == "single" else "lammps"
    cases = []
    for key in _selected_metals(cfg):
        crystal = cfg.crystal[key]
        name = (f"{key}-plus" if crystal.lammps_atoms == default_total
                else f"{key}-plus-{crystal.lammps_atoms}")
        cases.append(Case(name + rank_suffix, lammps_mode, model=Path(cfg.pt2),
                          data=crystal.data, template=crystal.template, gpus=gpus,
                          atom_count=crystal.lammps_atoms))
    if "water" in cfg.systems:
        water_name = ("water-plus" if cfg.water_lammps_atoms == default_total
                      else f"water-plus-{cfg.water_lammps_atoms}")
        cases.append(Case(water_name + rank_suffix, lammps_mode, model=Path(cfg.pt2),
                          data=WATER3000_DATA, template=WATER_TEMPLATE, gpus=gpus,
                          atom_count=cfg.water_lammps_atoms))
    return cases


def _case_inputs(cases: list[Case], cfg) -> list[Path]:
    inputs = {Path(c.model) for c in cases}
    lammps_cases = [c for c in cases if c.mode != "dpa4"]
    for c in cases:
        if c.mode == "dpa4":
            inputs.add(Path(c.npz))
            if Path(c.npz) == WATER3000_NPZ:
                inputs.add(WATER_DATA)
        else:
            inputs |= {Path(c.data), Path(c.template)}
            if Path(c.data) == WATER3000_DATA:
                inputs.add(WATER_DATA)
    if lammps_cases:
        inputs.add(Path(cfg.lammps_exe))
        if any(len(c.gpus) > 1 for c in lammps_cases):
            inputs.add(Path(cfg.mpi_exe))
    return sorted(inputs)


def run_matrix(cfg, mode: str) -> int:
    out_dir = Path(cfg.out or OUT_DIRS[mode]).resolve()
    cases = build_cases(cfg, mode)

    def print_plan():
        print(f"plan: {len(cases)} cases -> {out_dir}")
        for sc in cases:
            ranks = 1 if sc.mode == "dpa4" else len(sc.gpus)
            print(f"  - {sc.name:24s} {sc.mode} | {sc.atom_count} atoms total, "
                  f"{sc.atom_count / ranks:g} atoms/rank (average owned)")
    print_plan()

    if cfg.dry_run:
        for sc in cases:
            print("\n" + " ".join(case_argv(sc, cfg, out_dir / sc.name)))
        print("\ndry-run: nothing executed")
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.json"
    manifest = {"argv": sys.argv, "started": time.strftime("%Y-%m-%d %H:%M:%S"),
                 "mode": mode, "cases": {}}
    if manifest_path.exists() and not cfg.force:
        old = _read_json(manifest_path) or {}
        manifest["cases"] = old.get("cases") or old.get("scenarios") or {}

    def save_manifest():
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")

    if mode == "multi-rank":
        preflight(cfg)

    targets = freeze_targets(cfg) if mode in ("single", "multi-rank") else []
    producible = ({Path(pt2) for _, pt2 in targets} | {WATER3000_NPZ, WATER3000_DATA,
                                                       WATER_TEMPLATE})
    for key in _selected_metals(cfg):
        crystal = cfg.crystal[key]
        producible |= {crystal.data, crystal.npz, crystal.template}
    missing = [p for p in _case_inputs(cases, cfg)
               if not p.exists() and p not in producible]
    if missing:
        raise SystemExit(f"preflight: missing inputs: {[str(m) for m in missing]}")

    for pt, pt2 in targets:
        pt2 = ensure_pt2(Path(pt), Path(pt2), cfg, out_dir,
                          require_with_comm=(mode == "multi-rank"))
        manifest[f"pt2::{pt2.name}"] = str(pt2)
    if targets:
        save_manifest()
    for key in _selected_metals(cfg):
        generate_crystal(cfg, key)
    if "water" in cfg.systems:
        generate_water(cfg)

    for sc in cases:
        sc_dir = out_dir / sc.name
        sc_dir.mkdir(parents=True, exist_ok=True)
        if not cfg.force and case_status(sc, sc_dir):
            print(f"\n=== {sc.name}: complete on disk, skip (use --force)")
            continue
        record = run_case(sc, cfg, sc_dir, sc_dir / "launch.log")
        manifest["cases"][sc.name] = record
        save_manifest()
        print(f"=== {sc.name}: {'OK' if record.get('complete') else 'FAILED'} "
              f"in {record['elapsed_seconds']} s (rc={record['return_code']})")

    if cfg.analysis:
        for sc in cases:
            if not case_status(sc, out_dir / sc.name):
                continue
            rec = manifest["cases"].setdefault(sc.name, {})
            rec["analysis"] = analyze_case(sc, out_dir / sc.name)
            save_manifest()

    print("\nsummary")
    for sc in cases:
        rec = manifest["cases"].get(sc.name, {})
        print(f"  {sc.name:24s} {'OK' if rec.get('complete') else 'failed/absent':12s} "
              f"{rec.get('elapsed_seconds', '-')} s")
    if cfg.pack:
        pack(out_dir)
    print("\nnext: send back the tar and manifest.json, then check that fe-plus "
          "energy and force are finite before trusting the Fe timings.")
    return 0


SUBCOMMAND_HELP = {
    "direct": "single-GPU DeepMD inference on the .pt checkpoints",
    "single": "single-rank LAMMPS on the .pt2 files",
    "multi-rank": "LAMMPS with one rank per --gpu-ids entry",
    "baseline": "classical potentials (EAM, SPC/E) vs the .pt models at t=0",
}


def main() -> int:
    p = argparse.ArgumentParser(
        description=__doc__.split("\n", 1)[0],
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    for name in SUBCOMMAND_HELP:
        sp = sub.add_parser(name, help=SUBCOMMAND_HELP[name])
        add_common_args(sp, multi=(name == "multi-rank"))
    args = p.parse_args()
    cfg = finalize_cfg(args)
    if args.mode == "baseline":
        return run_baseline(cfg)
    return run_matrix(cfg, args.mode)


if __name__ == "__main__":
    sys.exit(main())
