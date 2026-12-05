#!/usr/bin/env python3
"""Shared machinery for the two profiling entrypoints.

Split of responsibilities (the "one core, two entrypoints" layout):

* ``tools/profile/test_dpa4_inference_profile.py`` -- the ONE capture core
  (direct DeepMD inference, single-card LAMMPS, multi-rank LAMMPS). Never
  duplicated; everything below shells out to it.
* ``tools/run_profile_single.py`` -- single-machine entrypoint: direct
  inference (D1-D4) + single-card LAMMPS (L1/L3/L5), water and bcc Fe.
* ``tools/run_profile_multi.py``  -- multi-card entrypoint: multi-rank
  LAMMPS (L2/L4/L6, one rank per ``--gpu-ids`` entry), water and bcc Fe.
* this module -- everything both entrypoints share: .pt2 freeze +
  with-comm verification, the bcc-Fe system generator, resume detection,
  per-scenario execution, per-trace analysis, packaging, manifest
  bookkeeping, and GPU-count degradation.

Run everything from the project root, inside the DTK environment.
"""
from __future__ import annotations

import argparse
import json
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

WATER_DATA = (ROOT.parent / "lammps" / "examples" / "rdf-adf" / "data.spce").resolve()
WATER_TEMPLATE = PROFILE_DIR / "dpa4_water_profile.template"
FE_DATA = PROFILE_DIR / "fe_bcc.data"
FE_NPZ = PROFILE_DIR / "fe_bcc.npz"
FE_TEMPLATE = PROFILE_DIR / "dpa4_fe_profile.template"

DEFAULT_MODEL_DIR = "/root/private_data/lipengfei/model/DPA4-OMol"
PLUS_PT_NAME = "DPA4-Plus-OMol25-100M-v20260820.pt"
AIR_PT_NAME = "DPA4-Air-OMol25-100M-v20260820.pt"
DEFAULT_PT2 = "DPA4-Plus.pt2"
DEFAULT_AIR_PT2 = "DPA4-Air.pt2"
WATER3000_NPZ = PROFILE_DIR / "water_spce_3000.npz"  # generated on demand from WATER_DATA
DEFAULT_WATER3000 = str(WATER3000_NPZ)
DEFAULT_LMP_EXE = "/root/private_data/lipengfei/lammps-install/bin/lmp"
DEFAULT_MPI_EXE = "/opt/mpi/bin/mpirun"

FE_TEMPLATE_TEXT = """\
# DPA4 profiling template for the bcc Fe crystal (tools/profile_runner.py).
# Profiling input only -- OMol25 models are molecular, forces on a metal are
# out-of-distribution and carry no physical meaning. 20 steps x 0.25 fs never
# rely on physical stability.
units real
atom_style atomic
boundary p p p
atom_modify map yes
read_data ${data}
replicate ${rx} ${ry} ${rz}
pair_style deepmd ${model}
pair_coeff * * Fe
velocity all create 300.0 20261113 mom yes rot yes dist gaussian
timestep 0.25
fix integrate all nve
thermo 1
thermo_style custom step atoms temp pe ke etotal
dump trajectory all custom 1 trajectory.lammpstrj id type x y z
dump_modify trajectory sort id
run ${steps}
"""


# --------------------------------------------------------------------------- #
# scenarios


class Scenario:
    def __init__(self, name, mode, *, model, **kw):
        self.name = name
        self.mode = mode          # dpa4 | lammps-single | lammps
        self.model = model
        self.__dict__.update(kw)


def scenario_argv(sc: Scenario, cfg, out_dir: Path) -> list[str]:
    argv = [sys.executable, str(PROFILE_TOOL), sc.mode]
    if sc.mode == "dpa4":
        argv += ["--model-file", str(sc.model), "--input-npz", str(sc.npz),
                 "--fixed-input", "--device", f"cuda:{sc.device}",
                 "--output-dir", str(out_dir)]
        if getattr(sc, "triton_infer", None) is not None:
            argv += ["--triton-infer", str(sc.triton_infer), "--triton-parity"]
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


def direct_status(out_dir: Path):
    """(done, summary) for direct runs: latest summary with return_code 0."""
    for path in reversed(sorted(out_dir.glob("dpa4_*/dpa4_inference_profile_summary.json"))):
        try:
            data = json.loads(path.read_text())
        except json.JSONDecodeError:
            continue
        if data.get("return_code") == 0:
            return True, data
    return False, None


def lammps_status(out_dir: Path, mode: str):
    """(done, run_dir, summary) for LAMMPS runs: latest run with profile_valid."""
    base = out_dir / mode
    if not base.is_dir():
        return False, None, None
    for run in sorted(base.glob("run_*"), reverse=True):
        path = run / "profile_summary.json"
        if not path.exists():
            continue
        try:
            data = json.loads(path.read_text())
        except json.JSONDecodeError:
            continue
        if data.get("return_code") == 0 and data.get("profile_valid"):
            return True, run, data
    return False, None, None


def scenario_status(sc: Scenario, out_dir: Path) -> bool:
    if sc.mode == "dpa4":
        return direct_status(out_dir)[0]
    return lammps_status(out_dir, sc.mode)[0]


def find_traces(sc: Scenario, out_dir: Path) -> list[Path]:
    """Traces to analyze, in rank order; empty when the run is not complete."""
    if sc.mode == "dpa4":
        return sorted(out_dir.glob("dpa4_*/dpa4_inference_trace.json"))[-1:]
    run = lammps_status(out_dir, sc.mode)[1]
    if run is None:
        return []
    traces = [p for p in sorted(run.glob("deepmd_profile_*.json"))
              if not p.name.endswith(".summary.json")]
    if len(sc.gpus) > 1:  # rank files carry _rankN_gpuM; keep rank order
        def rank_no(p: Path) -> int:
            for part in p.stem.split("_"):
                if part.startswith("rank") and part[4:].isdigit():
                    return int(part[4:])
            return 0
        traces.sort(key=rank_no)
    return traces


# --------------------------------------------------------------------------- #
# phases


def preflight(cfg) -> list[int]:
    """Hardware check; degrades cfg.gpu_ids when fewer GPUs are visible.

    Returns the (possibly degraded) gpu id list. Called AFTER --dry-run so
    local dry-runs never need torch.
    """
    import torch

    if not (torch.cuda.is_available() and torch.version.hip):
        raise SystemExit("preflight: torch is not a HIP/DCU build -- run inside "
                         "`source /opt/dtk/env.sh`")
    count = torch.cuda.device_count()
    print(f"preflight: torch {torch.__version__} | hip {torch.version.hip} | "
          f"{count} devices | {torch.cuda.get_device_name(0)}")
    if count < len(cfg.gpu_ids):
        print(f"preflight: {len(cfg.gpu_ids)} GPUs requested but {count} visible; "
              f"degrading multi-rank scenarios to {count} ranks")
        cfg.gpu_ids = list(range(count))
    return cfg.gpu_ids


def with_comm_ok(pt2: Path) -> bool:
    import zipfile

    with zipfile.ZipFile(pt2) as zf:
        return any(n.endswith("model/extra/forward_lower_with_comm.pt2")
                   for n in zf.namelist())


def ensure_pt2(pt: Path, pt2: Path, cfg, log_dir: Path, *, require_with_comm: bool) -> Path:
    """Freeze the .pt checkpoint into a .pt2 (AOTI) and verify with-comm.

    ``require_with_comm`` comes from the entrypoint: multi-rank LAMMPS needs the
    artifact (ranks communicate), single-rank runs continue with a warning.
    """
    label = pt2.stem
    if pt2.exists() and not cfg.force:
        if with_comm_ok(pt2):
            print(f"freeze: {label}: {pt2} exists with with-comm -- skip")
            return pt2
        print(f"freeze: {label}: exists but without with-comm -- re-freezing")
    dp = shutil.which("dp")
    argv = ([dp, "--pt", "freeze", "-m", str(pt), "-o", str(pt2)] if dp else
            [sys.executable, "-m", "deepmd.pt.entrypoints.main",
             "freeze", "-m", str(pt), "-o", str(pt2)])
    if dp is None:
        print("freeze: `dp` not on PATH; using deepmd.pt.entrypoints.main")
    log = log_dir / f"freeze-{label}.log"
    print(f"freeze: {label}: running (log: {log}) -- AOTI takes minutes")
    with log.open("w") as fh:
        rc = subprocess.run(argv, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT).returncode
    if rc != 0 or not pt2.exists():
        sys.stdout.write(log.read_text()[-4000:])
        raise SystemExit(f"freeze failed for {label} (rc={rc})")
    if not with_comm_ok(pt2):
        message = (f"{pt2} has no model/extra/forward_lower_with_comm.pt2; SeZM "
                   f"should auto-export it -- attach freeze-{label}.log")
        if require_with_comm:
            raise SystemExit(message)
        print(f"freeze: {label}: WARNING -- no with-comm artifact; single-rank only")
    return pt2


def _validate_fe_artifacts() -> bool:
    if not all(p.exists() for p in (FE_DATA, FE_NPZ, FE_TEMPLATE)):
        return False
    sys.path.insert(0, str(PROFILE_DIR))
    import numpy as np
    import test_dpa4_inference_profile as tool

    a = tool._read_lammps_system(FE_DATA)
    b = tool._load_npz_system(FE_NPZ)
    if not (np.allclose(a[0], b[0]) and np.allclose(np.asarray(a[2]), np.asarray(b[2]))
            and tool._lammps_atom_count(FE_DATA) == 3456):
        return False
    tool._validate_lammps_template(FE_TEMPLATE.read_text(), (2, 2, 2))
    return True


def generate_fe(cfg) -> None:
    if all(p.exists() for p in (FE_DATA, FE_NPZ, FE_TEMPLATE)) and not cfg.force:
        if _validate_fe_artifacts():
            print("fe-system: data/npz/template present and round-trip OK -- skip")
            return
    import numpy as np

    cells, alat, rcut = 12, 2.8665, 6.0
    axis = np.arange(cells, dtype=np.float64) * alat
    base = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]]) * alat
    coords = np.concatenate([base + np.array([i, j, k])
                             for i in axis for j in axis for k in axis])
    box = cells * alat
    lines = [f"bcc Fe {len(coords)} atoms, a={alat} A (profiling input, no physics)", "",
             f"{len(coords)} atoms", "1 atom types", "",
             f"0.0 {box:.6f} xlo xhi", f"0.0 {box:.6f} ylo yhi", f"0.0 {box:.6f} zlo zhi",
             "", "Masses", "", "1 55.845", "", "Atoms # atomic", ""]
    lines += [f"{n} 1 {x:.6f} {y:.6f} {z:.6f}" for n, (x, y, z) in enumerate(coords, 1)]
    FE_DATA.write_text("\n".join(lines) + "\n")
    np.savez(FE_NPZ, coords=coords[None].astype(np.float64),
             atom_types=np.zeros((1, len(coords)), dtype=np.int32),
             cells=np.array([[box, 0, 0, 0, box, 0, 0, 0, box]], dtype=np.float64),
             type_map=np.asarray(["Fe"], dtype=np.str_))
    FE_TEMPLATE.write_text(FE_TEMPLATE_TEXT)

    n, edges = len(coords), 0
    for s in range(0, n, 512):
        d = coords[None, :, :] - coords[s:s + 512, None, :]
        d -= box * np.round(d / box)
        dist2 = np.einsum("ijk,ijk->ij", d, d)
        edges += int(((dist2 < rcut * rcut) & (dist2 > 1e-8)).sum())
    print(f"fe-system: atoms {n} | box {box:.4f} A | directed edges {edges} "
          f"({edges / n:.1f}/atom, bcc expects 64)")
    assert n == 3456 and edges == 221184, (n, edges)
    if not _validate_fe_artifacts():
        raise SystemExit("fe-system: round-trip validation failed")


def _validate_water_artifacts() -> bool:
    sys.path.insert(0, str(PROFILE_DIR))
    import numpy as np
    import test_dpa4_inference_profile as tool

    coords, types, _ = tool._load_npz_system(WATER3000_NPZ)
    return (coords.shape[1] == 3000
            and set(np.unique(types).tolist()) <= {0, 1})


def generate_water(cfg) -> None:
    """3000-atom SPC/E water npz for the direct scenarios, derived on demand
    from the LAMMPS water data file (whole O-H-H molecules, type_map O,H)."""
    if WATER3000_NPZ.exists() and not cfg.force:
        if _validate_water_artifacts():
            print(f"water-input: {WATER3000_NPZ.name} present and valid -- skip")
            return
        WATER3000_NPZ.unlink(missing_ok=True)
    data_byproduct = WATER3000_NPZ.with_suffix(".data")
    data_byproduct.unlink(missing_ok=True)
    argv = [sys.executable, str(PROFILE_TOOL), "generate-data",
            "--geometry", str(WATER_DATA), "--atoms", "3000",
            "--output-data", str(data_byproduct),
            "--output-npz", str(WATER3000_NPZ),
            "--input-type-map", "O,H"]
    print("+", " ".join(argv))
    done = subprocess.run(argv, check=False)
    if done.returncode != 0:
        raise SystemExit(f"generate-data failed rc={done.returncode} "
                         f"(needs {WATER_DATA})")
    if not _validate_water_artifacts():
        raise SystemExit("water-input: validation failed "
                          f"(expected 3000 atoms, types O/H only)")
    print(f"water-input: 3000 atoms (1000 SPC/E molecules) from {WATER_DATA.name}")


def run_scenario(sc: Scenario, cfg, out_dir: Path, log_path: Path) -> dict:
    argv = scenario_argv(sc, cfg, out_dir)
    print(f"\n=== {sc.name}: {argv[2]} ... (log {log_path})")
    started = time.perf_counter()
    with log_path.open("w") as fh:
        rc = subprocess.run(argv, cwd=ROOT, stdout=fh,
                            stderr=subprocess.STDOUT).returncode
    record = {"command": argv, "return_code": rc,
              "elapsed_seconds": round(time.perf_counter() - started, 1)}
    if sc.mode == "dpa4":
        done, summary = direct_status(out_dir)
        record["complete"] = done
        if done:
            record["backend"] = summary.get("backend")
            record["atom_count"] = summary.get("atom_count")
    else:
        done, run, summary = lammps_status(out_dir, sc.mode)
        record["complete"] = done
        if done:
            record["run_dir"] = str(run)
            record["ranks"] = summary.get("ranks")
    if rc != 0 and not done:
        record["log_tail"] = log_path.read_text()[-1500:]
    return record


def analyze_scenario(sc: Scenario, out_dir: Path) -> dict:
    traces = find_traces(sc, out_dir)
    record = {"traces": [str(t) for t in traces], "analyses": []}
    for i, trace in enumerate(traces):
        # single-rank trace files carry no _rank suffix; keep their old name
        suffix = "analysis.json" if (sc.mode == "dpa4"
                                     or len(trace.name.split("_rank")) == 1) \
            else f"analysis-rank{i}.json"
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
# shared CLI + main loop


def add_common_args(p: argparse.ArgumentParser, *, multi: bool) -> None:
    p.add_argument("--model-file", default=None,
                   help=f".pt checkpoint for both entrypoints (default {DEFAULT_MODEL_DIR}/{PLUS_PT_NAME})")
    p.add_argument("--pt2", default=None,
                   help=f"target .pt2 (default {DEFAULT_MODEL_DIR}/{DEFAULT_PT2}; frozen on demand)")
    p.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    p.add_argument("--water3000", default=DEFAULT_WATER3000,
                   help="3000-atom water NPZ for the direct-inference scenarios")
    p.add_argument("--lammps-exe", default=DEFAULT_LMP_EXE)
    p.add_argument("--replicate", default="2,2,2",
                   help="same replication for single and multi so the global atom count matches")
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
                       help="visible GPU indices; the count IS the rank count (2/4/8...)")


def finalize_cfg(args):
    model_dir = Path(args.model_dir)
    if args.model_file is None:
        args.model_file = str(model_dir / PLUS_PT_NAME)
    if args.pt2 is None:
        args.pt2 = str(model_dir / DEFAULT_PT2)
    args.air_pt = model_dir / AIR_PT_NAME
    args.air_pt2 = model_dir / DEFAULT_AIR_PT2
    args.gpu_ids = [int(x) for x in
                    (args.gpu_ids.split(",") if hasattr(args, "gpu_ids") else "0")
                    if x.strip()]
    args.replicate = tuple(int(x) for x in args.replicate.split(",") if x)
    return args


def _scenario_inputs(scenarios: list[Scenario], cfg) -> list[Path]:
    inputs: set[Path] = set()
    for sc in scenarios:
        inputs.add(Path(sc.model))
        if sc.mode == "dpa4":
            inputs.add(Path(sc.npz))
            if Path(sc.npz) == WATER3000_NPZ:
                inputs.add(WATER_DATA)   # generation source
        else:
            inputs |= {Path(sc.data), Path(sc.template)}
    if any(sc.mode != "dpa4" for sc in scenarios):
        inputs.add(Path(cfg.lammps_exe))
        if any(sc.mode != "dpa4" and len(sc.gpus) > 1 for sc in scenarios):
            inputs.add(Path(cfg.mpi_exe))
    return sorted(inputs)


def run_matrix(build_fn, cfg, *, freeze_targets, need_mpi: bool,
               require_with_comm: bool, default_out: str) -> int:
    """Shared main loop. ``build_fn(cfg) -> list[Scenario]`` is called once
    (dry-run/plan) and again after preflight, so GPU degradation renames the
    multi-rank scenarios coherently."""
    out_dir = Path(cfg.out or default_out).resolve()

    scenarios = build_fn(cfg)

    def print_plan():
        print(f"plan: {len(scenarios)} scenarios -> {out_dir}")
        for sc in scenarios:
            print(f"  - {sc.name:24s} {sc.mode}")
    print_plan()

    if cfg.dry_run:
        for sc in scenarios:
            print("\n" + " ".join(scenario_argv(sc, cfg, out_dir / sc.name)))
        print("\ndry-run: nothing executed")
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.json"
    manifest = {"argv": sys.argv, "started": time.strftime("%Y-%m-%d %H:%M:%S"),
                "scenarios": {}}
    if manifest_path.exists() and not cfg.force:
        try:
            manifest["scenarios"] = json.loads(manifest_path.read_text()).get("scenarios", {})
        except json.JSONDecodeError:
            pass

    def save_manifest():
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")

    before = list(cfg.gpu_ids)
    preflight(cfg)
    if cfg.gpu_ids != before:  # degraded: rebuild so scenario names match ranks
        scenarios = build_fn(cfg)
        print_plan()

    # inputs the run itself produces: .pt2 via the freeze loop below, Fe
    # artifacts via generate_fe(); only the rest must exist up front.
    producible = ({Path(pt2) for _, pt2 in freeze_targets}
                  | {FE_DATA, FE_NPZ, FE_TEMPLATE, WATER3000_NPZ})
    missing = [p for p in _scenario_inputs(scenarios, cfg)
               if not p.exists() and p not in producible]
    if missing:
        raise SystemExit(f"preflight: missing inputs: {[str(m) for m in missing]}")

    for pt, pt2 in freeze_targets:
        pt2 = ensure_pt2(Path(pt), Path(pt2), cfg, out_dir,
                         require_with_comm=require_with_comm)
        manifest[f"pt2::{pt2.name}"] = str(pt2)
    if freeze_targets:
        save_manifest()
    if any((sc.npz == FE_NPZ if sc.mode == "dpa4" else sc.data == FE_DATA)
           for sc in scenarios):
        generate_fe(cfg)
    if any(sc.mode == "dpa4" and sc.npz == WATER3000_NPZ for sc in scenarios):
        generate_water(cfg)

    for sc in scenarios:
        sc_dir = out_dir / sc.name
        sc_dir.mkdir(parents=True, exist_ok=True)
        if not cfg.force and scenario_status(sc, sc_dir):
            print(f"\n=== {sc.name}: already complete on disk -- skip (use --force)")
            continue
        record = run_scenario(sc, cfg, sc_dir, sc_dir / "launch.log")
        manifest["scenarios"][sc.name] = record
        save_manifest()
        print(f"=== {sc.name}: {'OK' if record.get('complete') else 'FAILED'} "
              f"in {record['elapsed_seconds']} s (rc={record['return_code']})")

    if cfg.analysis:
        for sc in scenarios:
            if not scenario_status(sc, out_dir / sc.name):
                continue
            rec = manifest["scenarios"].setdefault(sc.name, {})
            rec["analysis"] = analyze_scenario(sc, out_dir / sc.name)
            save_manifest()

    print("\nsummary")
    for sc in scenarios:
        rec = manifest["scenarios"].get(sc.name, {})
        print(f"  {sc.name:24s} {'OK' if rec.get('complete') else 'failed/absent':12s} "
              f"{rec.get('elapsed_seconds', '-')} s")
    if cfg.pack:
        pack(out_dir)
    print("\nnext: bring back the tar + manifest.json; then check D2 (Fe direct "
          "inference) energy/force finiteness before trusting Fe timings.")
    return 0
