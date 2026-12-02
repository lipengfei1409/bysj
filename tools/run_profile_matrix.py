#!/usr/bin/env python3
"""Executable form of tests/deepmd/profile/RUNBOOK-lammps-plus.md.

Runs the whole profiling matrix on the DCU server, in runbook order:

    preflight -> freeze .pt2 (Plus / Air, with-comm verified) -> generate the
    bcc Fe system + template -> D1/D2 Plus direct inference -> D3/D4 Air
    official-Triton parity direct inference -> L1..L4 LAMMPS
    single-card / 4-rank (Plus) -> L5/L6 Air control -> per-trace analysis
    -> pack everything into one tar.gz.

Launch inside the DTK environment, from the myproject root:

    source /opt/dtk/env.sh
    python3 tools/run_profile_matrix.py                # full matrix, resume-safe
    python3 tools/run_profile_matrix.py --dry-run      # print the plan only
    python3 tools/run_profile_matrix.py --skip-air     # drop L5/L6
    python3 tools/run_profile_matrix.py --force        # rerun everything

Resume-safe: a scenario whose completed output already exists (return_code 0
/ profile_valid true on disk) is skipped unless --force. Progress and per-run
validation land in <out>/manifest.json; each run's subprocess output lands in
<out>/<scenario>/launch.log. Bring back the tar from --pack (default on).

Every command this script builds is the same one the runbook shows; the
runbook stays the reference for acceptance criteria and the decision table.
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

ROOT = Path(__file__).resolve().parents[1]
PROFILE_DIR = ROOT / "tests" / "deepmd" / "profile"
PROFILE_TOOL = PROFILE_DIR / "test_dpa4_inference_profile.py"
ANALYZE_TOOL = PROFILE_DIR / "analyze_trace.py"

# Server defaults (the four knobs the runbook says to adjust per machine).
DEFAULT_MODEL_DIR = "/root/private_data/lipengfei/model/DPA4-OMol"
DEFAULT_OUT = "/root/private_data/lipengfei/test_result/profile-plus"
DEFAULT_WATER3000 = "/root/private_data/lipengfei/test_result/water_spce_3000.npz"
DEFAULT_LMP_EXE = "/opt/lammps/bin/lmp"
DEFAULT_MPI_EXE = "/opt/mpi/bin/mpirun"
PLUS_PT_NAME = "DPA4-Plus-OMol25-100M-v20260820.pt"
AIR_PT_NAME = "DPA4-Air-OMol25-100M-v20260820.pt"
WATER_DATA = (ROOT.parent / "lammps" / "examples" / "rdf-adf" / "data.spce").resolve()

FE_DATA = PROFILE_DIR / "fe_bcc.data"
FE_NPZ = PROFILE_DIR / "fe_bcc.npz"
FE_TEMPLATE = PROFILE_DIR / "dpa4_fe_profile.template"
WATER_TEMPLATE = PROFILE_DIR / "dpa4_water_profile.template"

FE_TEMPLATE_TEXT = """\
# DPA4 profiling template for the bcc Fe crystal (tools/run_profile_matrix.py).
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
# scenario table


class Scenario:
    def __init__(self, name, mode, *, model, **kw):
        self.name = name
        self.mode = mode
        self.model = model
        self.__dict__.update(kw)


def build_scenarios(cfg) -> list[Scenario]:
    scenarios: list[Scenario] = []
    if not cfg.skip_direct:
        scenarios.append(Scenario("D1-plus-water3000", "dpa4",
                                  model=cfg.plus_pt, npz=Path(cfg.water3000), device=0))
        scenarios.append(Scenario("D2-plus-fe3456", "dpa4",
                                  model=cfg.plus_pt, npz=FE_NPZ, device=0))
    if not cfg.skip_triton:
        # Official-Triton runs with the dense parity gate: each summary records
        # triton_parity (energy/force/virial vs DP_TRITON_INFER=0) and
        # triton.trace_evidence (official kernel hits in the trace).
        parity = dict(triton_infer=cfg.triton_level, triton_parity=True)
        scenarios.append(Scenario("D3-air-triton-water3000", "dpa4",
                                  model=cfg.air_pt, npz=Path(cfg.water3000), device=0,
                                  **parity))
        scenarios.append(Scenario("D4-air-triton-fe3456", "dpa4",
                                  model=cfg.air_pt, npz=FE_NPZ, device=0,
                                  **parity))
    if not cfg.skip_lammps:
        common = dict(replicate=cfg.replicate, steps=cfg.steps,
                      skip=cfg.profile_skip, calls=cfg.profile_calls)
        first_gpu = cfg.gpu_ids[0]
        scenarios.append(Scenario("L1-plus-water-single", "lammps-single",
                                  model=cfg.plus_pt2, data=WATER_DATA,
                                  template=WATER_TEMPLATE, gpus=[first_gpu], **common))
        scenarios.append(Scenario("L2-plus-water-4r", "lammps",
                                  model=cfg.plus_pt2, data=WATER_DATA,
                                  template=WATER_TEMPLATE, gpus=list(cfg.gpu_ids),
                                  mpi=cfg.mpi_exe, **common))
        scenarios.append(Scenario("L3-plus-fe-single", "lammps-single",
                                  model=cfg.plus_pt2, data=FE_DATA,
                                  template=FE_TEMPLATE, gpus=[first_gpu], **common))
        scenarios.append(Scenario("L4-plus-fe-4r", "lammps",
                                  model=cfg.plus_pt2, data=FE_DATA,
                                  template=FE_TEMPLATE, gpus=list(cfg.gpu_ids),
                                  mpi=cfg.mpi_exe, **common))
        if not cfg.skip_air:
            scenarios.append(Scenario("L5-air-water-single", "lammps-single",
                                      model=cfg.air_pt2, data=WATER_DATA,
                                      template=WATER_TEMPLATE, gpus=[first_gpu], **common))
            scenarios.append(Scenario("L6-air-water-4r", "lammps",
                                      model=cfg.air_pt2, data=WATER_DATA,
                                      template=WATER_TEMPLATE, gpus=list(cfg.gpu_ids),
                                      mpi=cfg.mpi_exe, **common))
    return scenarios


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
             "--replicate", ",".join(map(str, sc.replicate)),
             "--steps", str(sc.steps), "--profile-skip", str(sc.skip),
             "--profile-calls", str(sc.calls), "--output-dir", str(out_dir)]
    if len(sc.gpus) > 1:
        argv += ["--world-size", str(len(sc.gpus)), "--mpi-exe", str(sc.mpi)]
    return argv


# --------------------------------------------------------------------------- #
# completion detection / output validation


def direct_status(out_dir: Path):
    """(done, summary) for direct runs: latest summary with return_code 0."""
    summaries = sorted(out_dir.glob("dpa4_*/dpa4_inference_profile_summary.json"))
    for path in reversed(summaries):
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


def scenario_status(sc: Scenario, out_dir: Path):
    if sc.mode == "dpa4":
        done, _ = direct_status(out_dir)
        return done
    done, _, _ = lammps_status(out_dir, sc.mode)
    return done


def find_traces(sc: Scenario, out_dir: Path) -> list[Path]:
    """Traces to analyze, in rank order; empty when the run is not complete."""
    if sc.mode == "dpa4":
        return [p for p in sorted(out_dir.glob("dpa4_*/dpa4_inference_trace.json"))][-1:]
    done, run, _ = lammps_status(out_dir, sc.mode)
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


def preflight(cfg) -> None:
    import torch

    if not (torch.cuda.is_available() and torch.version.hip):
        raise SystemExit("preflight: torch is not a HIP/DCU build -- run inside "
                         "`source /opt/dtk/env.sh` (runbook §0)")
    count = torch.cuda.device_count()
    print(f"preflight: torch {torch.__version__} | hip {torch.version.hip} | "
          f"{count} devices | {torch.cuda.get_device_name(0)}")
    if count < len(cfg.gpu_ids):
        print(f"preflight: {len(cfg.gpu_ids)} GPUs requested but {count} visible; "
              f"degrading 4-rank scenarios to {count} ranks")
        cfg.gpu_ids = list(range(count))
    missing = []
    if not cfg.skip_lammps:
        missing += [p for p in [Path(cfg.lammps_exe), WATER_DATA] if not Path(p).exists()]
        if len(cfg.gpu_ids) > 1 and not Path(cfg.mpi_exe).exists():
            raise SystemExit(f"preflight: MPI launcher missing: {cfg.mpi_exe}")
    if not cfg.skip_direct:
        missing += [p for p in [cfg.plus_pt, Path(cfg.water3000)] if not Path(p).exists()]
    if not cfg.skip_triton:
        # D3 uses the water3000 NPZ, D4 the generated Fe system; both need Air.
        missing += [p for p in [cfg.air_pt, Path(cfg.water3000)] if not Path(p).exists()]
    if not (cfg.skip_lammps or cfg.skip_air):
        missing += [p for p in [cfg.air_pt] if not Path(p).exists()]
    if missing:
        raise SystemExit(f"preflight: missing inputs: {[str(m) for m in missing]}")


def with_comm_ok(pt2: Path) -> bool:
    import zipfile

    with zipfile.ZipFile(pt2) as zf:
        names = zf.namelist()
    return any(n.endswith("model/extra/forward_lower_with_comm.pt2") for n in names)


def ensure_pt2(pt: Path, pt2: Path, cfg, log_dir: Path) -> None:
    label = pt2.stem
    if pt2.exists() and not cfg.force:
        if with_comm_ok(pt2):
            print(f"freeze: {label}: {pt2} exists with with-comm artifact -- skip")
            return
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
        # multi-rank scenarios require it; single-rank runs can continue.
        if any(len(sc.gpus) > 1 for sc in build_scenarios(cfg) if hasattr(sc, "gpus")):
            raise SystemExit(
                f"{pt2} has no model/extra/forward_lower_with_comm.pt2; SeZM should "
                f"auto-export it -- attach freeze-{label}.log (runbook §1)")
        print(f"freeze: {label}: WARNING -- no with-comm artifact; single-rank only")


def generate_fe(cfg) -> None:
    files_ok = all(p.exists() for p in (FE_DATA, FE_NPZ, FE_TEMPLATE))
    if files_ok and not cfg.force:
        validated = _validate_fe_artifacts()
        if validated:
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


def run_scenario(sc: Scenario, cfg, out_dir: Path, log_path: Path) -> dict:
    argv = scenario_argv(sc, cfg, out_dir)
    print(f"\n=== {sc.name}: {' '.join(argv[:3])} ... (log {log_path})")
    started = time.perf_counter()
    with log_path.open("w") as fh:
        rc = subprocess.run(argv, cwd=ROOT, stdout=fh,
                            stderr=subprocess.STDOUT).returncode
    elapsed = time.perf_counter() - started
    record = {"command": argv, "return_code": rc, "elapsed_seconds": round(elapsed, 1)}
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
        suffix = "analysis.json" if (sc.mode == "dpa4" or len(trace.name.split("_rank")) == 1) \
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


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    p.add_argument("--out", default=DEFAULT_OUT, help="output root (manifest lives here)")
    p.add_argument("--water3000", default=DEFAULT_WATER3000,
                   help="3000-atom water NPZ used by D1 and D3 (old Air trace input)")
    p.add_argument("--lammps-exe", default=DEFAULT_LMP_EXE)
    p.add_argument("--mpi-exe", default=DEFAULT_MPI_EXE)
    p.add_argument("--gpu-ids", default="0,1,2,3",
                   help="visible GPU indices for the 4-rank scenarios")
    p.add_argument("--replicate", default="2,2,2")
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--profile-skip", dest="profile_skip", type=int, default=5)
    p.add_argument("--profile-calls", dest="profile_calls", type=int, default=10)
    p.add_argument("--skip-direct", action="store_true", help="drop D1/D2")
    p.add_argument("--skip-triton", action="store_true", help="drop D3/D4 official-Triton parity runs")
    p.add_argument("--triton-level", type=int, default=2, choices=(1, 2, 3),
                   help="DP_TRITON_INFER level for D3/D4 (default 2)")
    p.add_argument("--skip-lammps", action="store_true", help="drop L1..L6")
    p.add_argument("--skip-air", action="store_true", help="drop L5/L6 control")
    p.add_argument("--no-analysis", dest="analysis", action="store_false")
    p.add_argument("--no-pack", dest="pack", action="store_false")
    p.add_argument("--force", action="store_true", help="rerun completed runs too")
    p.add_argument("--dry-run", action="store_true",
                   help="print the plan and every command; execute nothing")
    return p


def main() -> int:
    args = build_arg_parser().parse_args()
    cfg = args
    cfg.gpu_ids = [int(x) for x in args.gpu_ids.split(",") if x]
    cfg.replicate = tuple(int(x) for x in args.replicate.split(",") if x)
    model_dir = Path(cfg.model_dir)
    cfg.plus_pt = model_dir / PLUS_PT_NAME
    cfg.air_pt = model_dir / AIR_PT_NAME
    cfg.plus_pt2 = model_dir / "DPA4-Plus.pt2"
    cfg.air_pt2 = model_dir / "DPA4-Air.pt2"

    scenarios = build_scenarios(cfg)
    out_dir = Path(cfg.out).resolve()
    print(f"plan: {len(scenarios)} scenarios -> {out_dir}")
    for sc in scenarios:
        print(f"  - {sc.name:22s} {sc.mode}")

    if args.dry_run:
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
            previous = json.loads(manifest_path.read_text())
            manifest["scenarios"] = previous.get("scenarios", {})
        except json.JSONDecodeError:
            pass

    def save_manifest():
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")

    preflight(cfg)

    # freeze the .pt2 artifacts the matrix needs
    freeze_targets = []
    if not cfg.skip_lammps:
        freeze_targets.append((cfg.plus_pt, cfg.plus_pt2))
        if not cfg.skip_air:
            freeze_targets.append((cfg.air_pt, cfg.air_pt2))
    for pt, pt2 in freeze_targets:
        ensure_pt2(pt, pt2, cfg, out_dir)
        manifest[f"pt2::{pt2.name}"] = str(pt2)
    save_manifest()

    if any(sc.npz == FE_NPZ if sc.mode == "dpa4" else sc.data == FE_DATA
           for sc in scenarios):
        generate_fe(cfg)

    for sc in scenarios:
        sc_dir = out_dir / sc.name
        sc_dir.mkdir(parents=True, exist_ok=True)
        if not cfg.force and scenario_status(sc, sc_dir):
            print(f"\n=== {sc.name}: already complete on disk -- skip (use --force)")
            continue
        record = run_scenario(sc, cfg, sc_dir, sc_dir / "launch.log")
        manifest["scenarios"][sc.name] = record
        save_manifest()
        status = "OK" if record.get("complete") else "FAILED"
        print(f"=== {sc.name}: {status} in {record['elapsed_seconds']} s "
              f"(rc={record['return_code']})")

    if cfg.analysis:
        for sc in scenarios:
            sc_dir = out_dir / sc.name
            if not scenario_status(sc, sc_dir):
                continue
            rec = manifest["scenarios"].setdefault(sc.name, {})
            rec["analysis"] = analyze_scenario(sc, sc_dir)
            save_manifest()

    print("\nsummary")
    for sc in scenarios:
        rec = manifest["scenarios"].get(sc.name, {})
        print(f"  {sc.name:22s} {'OK' if rec.get('complete') else 'failed/absent':14s} "
              f"{rec.get('elapsed_seconds', '-')} s")
    if cfg.pack:
        pack(out_dir)
    print("\nbring back: the tar above, plus the execution list in manifest.json "
          "(one line per scenario). Check runbook §7 for what to keep when traces "
          "are too big, and §3: D2 finiteness of energy/force is a manual gate "
          "before trusting Fe timings.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
