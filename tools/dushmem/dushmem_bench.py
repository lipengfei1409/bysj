"""编译并运行 DTK 26.04 DUSHMEM 通信测试，依赖 HIP 和 MPI。

从项目根目录运行：
    python3 tools/dushmem/dushmem_bench.py --dry-run
    python3 tools/dushmem/dushmem_bench.py --np 2 --dushmem-root /opt/dtk/dushmem
    python3 tools/dushmem/dushmem_bench.py --np 4 --pattern ring

时延包含每轮通信完成和全局屏障；--window 指定每轮消息数。
结果保存为 CSV 和 JSON。设备端编译与性能需在 DCU 服务器上验证。
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
SOURCE = Path(__file__).with_suffix(".cpp")
MODES = (
    "device-put", "device-get", "stream-put", "stream-get",
    "device-barrier", "stream-barrier",
)
DEFAULT_SIZES = "8,64,256,1K,4K,16K,64K,256K,1M,4M,16M"


def parse_size(text: str) -> int:
    """Strict byte count: K/M/G and KiB/MiB/GiB all mean powers of 1024."""
    match = re.fullmatch(r"\s*(\d+)\s*([kmg]?)(?:i?b)?\s*", text, re.IGNORECASE)
    if not match:
        raise argparse.ArgumentTypeError(f"invalid size {text!r}; use e.g. 8, 64K, 1MiB")
    size = int(match[1]) * 1024 ** ("", "k", "m", "g").index(match[2].lower())
    if size < 1 or size > 2**40:
        raise argparse.ArgumentTypeError("size must be between 1 byte and 1 TiB")
    return size


def parse_sizes(text: str) -> list[int]:
    return sorted(set(parse_size(item) for item in text.split(",")))


def positive(text: str) -> int:
    value = int(text)
    if not 0 < value <= 2**31 - 1:
        raise argparse.ArgumentTypeError("must be a positive 32-bit integer")
    return value


def nonnegative(text: str) -> int:
    if text == "0":
        return 0
    return positive(text)


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--np", type=positive, default=2, help="number of MPI processes / DCUs")
    p.add_argument("--pattern", choices=("pair", "ring"), default="pair")
    p.add_argument("--sizes", type=parse_sizes, default=parse_sizes(DEFAULT_SIZES))
    p.add_argument("--modes", default=",".join(MODES), help="comma-separated modes")
    p.add_argument("--iterations", type=positive, default=100, help="rounds per timed sample")
    p.add_argument("--warmup", type=nonnegative, default=10)
    p.add_argument("--repeats", type=positive, default=5)
    p.add_argument("--window", type=positive, default=1, help="disjoint messages per completed round")
    p.add_argument("--threads", type=positive, default=256, help="threads in the single device block")
    p.add_argument("--hipcc", default=os.environ.get("HIPCXX", "hipcc"))
    p.add_argument("--mpi-cxx", default=os.environ.get("MPICXX", "mpicxx"))
    p.add_argument("--mpi-flags", default=None, help="explicit MPI compile/link flags (skips wrapper query)")
    p.add_argument("--arch", default=None, help="optional --offload-arch value, e.g. gfx928")
    p.add_argument("--dushmem-root", type=Path, help="prefix containing include/ and lib/ or lib64/")
    p.add_argument("--binary", type=Path, default=ROOT / "build/dushmem/dushmem_bench")
    p.add_argument("--launcher", default="mpirun", help="launcher executable, e.g. mpirun or mpiexec")
    p.add_argument("--launcher-args", default="", help="extra launcher flags; use --launcher-args='...' ")
    p.add_argument("--timeout", type=positive, default=600, help="whole MPI job timeout, seconds")
    p.add_argument("--build-timeout", type=positive, default=300)
    p.add_argument("--output", type=Path, help="new output directory (defaults to timestamp under test-results/)")
    p.add_argument("--dry-run", action="store_true", help="print commands without building/running")
    p.add_argument("--build-only", action="store_true")
    p.add_argument("--no-build", action="store_true", help="use an existing binary, including on compute-only nodes")
    return p


def validate(args: argparse.Namespace) -> list[str]:
    modes = list(dict.fromkeys(item.strip() for item in args.modes.split(",")))
    if any(m not in MODES for m in modes):
        raise ValueError(f"modes must be selected from {', '.join(MODES)}")
    if args.np < 2 or (args.pattern == "pair" and args.np != 2):
        raise ValueError("pair requires --np 2; ring requires --np >= 2")
    if args.threads > 1024:
        raise ValueError("--threads must be <= 1024")
    if args.build_only and args.no_build:
        raise ValueError("--build-only and --no-build are mutually exclusive")
    if 2 * max(args.sizes) * args.window >= 2**63:
        raise ValueError("symmetric allocation size exceeds supported range")
    return modes


def find_install(explicit: Path | None) -> tuple[Path, Path]:
    roots = [explicit] if explicit else [
        Path(os.environ[name]) for name in ("DUSHMEM_HOME", "DUSHMEM_DIR", "DTK_ROOT", "ROCM_PATH")
        if os.environ.get(name)
    ] + [Path("/opt/dtk/dushmem"), Path("/opt/dtk"), Path("/opt/rocm")]
    for root in roots:
        root = root.expanduser().resolve()
        for prefix in (root, root / "dushmem"):
            inc = prefix / "include"
            if not (inc / "dushmem.h").is_file() or not (inc / "dushmemx.h").is_file():
                continue
            for lib in (prefix / "lib", prefix / "lib64"):
                host = list(lib.glob("libdushmem_host.so*"))
                if host and (lib / "libdushmem_device.a").is_file():
                    return inc, lib
    raise FileNotFoundError(
        "cannot locate dushmem.h, dushmemx.h, libdushmem_host.so and libdushmem_device.a; "
        "source DTK env.sh, then supply --dushmem-root or DUSHMEM_HOME"
    )


def mpi_flags(wrapper: str, explicit: str | None) -> list[str]:
    if explicit is not None:
        return shlex.split(explicit)
    executable = shutil.which(wrapper)
    if not executable:
        raise FileNotFoundError(f"MPI wrapper {wrapper!r} not found; use --mpi-cxx or --mpi-flags")
    # Open MPI exposes separate flags; MPICH and derivatives expose `-show`.
    def query(*flags):
        return subprocess.run([executable, *flags], capture_output=True, text=True, timeout=20)
    compile_result = query("--showme:compile")
    link_result = query("--showme:link")
    if compile_result.returncode == link_result.returncode == 0:
        return shlex.split(compile_result.stdout) + shlex.split(link_result.stdout)
    combined = query("-show")
    if combined.returncode == 0:
        tokens = shlex.split(combined.stdout)
        if len(tokens) > 1:
            return tokens[1:]  # remove wrapper's ordinary host compiler
    raise RuntimeError(f"cannot query MPI flags from {wrapper}; set --mpi-flags explicitly")


def build_command(args, include: Path, lib: Path, flags: list[str]) -> list[str]:
    return [args.hipcc, "-O3", "-std=c++17", "-rdc=true",
            *([f"--offload-arch={args.arch}"] if args.arch else []),
            str(SOURCE), f"-I{include}", *flags, f"-L{lib}", f"-Wl,-rpath,{lib}",
            "-ldushmem_host", "-ldushmem_device", "-o", str(args.binary)]


def run_command(args, modes: list[str]) -> list[str]:
    return [args.launcher, *shlex.split(args.launcher_args), "-n", str(args.np), str(args.binary),
            "--sizes", ",".join(map(str, args.sizes)), "--modes", ",".join(modes),
            "--pattern", args.pattern, "--iterations", str(args.iterations),
            "--warmup", str(args.warmup), "--repeats", str(args.repeats),
            "--window", str(args.window), "--threads", str(args.threads)]


def parse_output(text: str, args, modes: list[str]) -> tuple[list[dict], list[dict]]:
    rows, devices = [], []
    for line in text.splitlines():
        if line.startswith("DUSHMEM_RESULT "):
            rows.append(json.loads(line[len("DUSHMEM_RESULT "):]))
        elif line.startswith("DUSHMEM_DEVICE "):
            devices.append(json.loads(line[len("DUSHMEM_DEVICE "):]))
    expected = {(m, n) for m in modes for n in ([0] if m.endswith("barrier") else args.sizes)}
    keys = [(row["mode"], row["bytes"]) for row in rows]
    if set(keys) != expected or len(keys) != len(expected):
        raise RuntimeError("missing/duplicate result rows; inspect run.log (disable MPI stdout prefixes)")
    if sorted(d["rank"] for d in devices) != list(range(args.np)):
        raise RuntimeError("incomplete device metadata; inspect run.log")
    for row in rows:
        if row.get("correct") is not True:
            raise RuntimeError("a benchmark row did not pass correctness validation")
        if (row.get("npes"), row.get("pattern"), row.get("window"),
            row.get("iterations"), row.get("repeats")) != (
                args.np, args.pattern, args.window, args.iterations, args.repeats):
            raise RuntimeError("result configuration does not match requested benchmark")
        for field in ("round_us", "wall_round_us"):
            if not isinstance(row.get(field), (int, float)) or not math.isfinite(row[field]) or row[field] <= 0:
                raise RuntimeError(f"invalid measurement: {field}")
        for field in ("samples_round_us", "samples_wall_round_us"):
            samples = row.get(field, [])
            if len(samples) != args.repeats or any(
                not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0 for v in samples
            ):
                raise RuntimeError(f"invalid measurement samples: {field}")
    return rows, devices


def run_logged(command: list[str], log: Path, timeout: int, env: dict) -> None:
    """Save output even on error; terminate the launcher process group on timeout."""
    with log.open("w") as output:
        process = subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT,
                                   env=env, start_new_session=True)
        try:
            code = process.wait(timeout=timeout)
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            raise RuntimeError(f"job interrupted/timed out; see {log}") from None
    if code:
        raise RuntimeError(f"command exited {code}; see {log}")


def execute(args) -> int:
    modes = validate(args)
    args.binary = args.binary.expanduser().resolve()
    run = run_command(args, modes)
    allocation = 2 * max(args.sizes) * args.window
    if args.dry_run:
        prefix = args.dushmem_root or Path(os.environ.get("DUSHMEM_HOME", "/opt/dtk/dushmem"))
        # Dry-run intentionally works without a DCU, DTK, MPI, or build directory.
        if not args.no_build:
            print("BUILD (illustrative MPI flags; actual run queries the MPI wrapper):")
            print(shlex.join(build_command(args, prefix / "include", prefix / "lib",
                                           shlex.split(args.mpi_flags or "-I<MPI_INCLUDE> -L<MPI_LIB> -lmpi"))))
        print("RUN:", shlex.join(run))
        print(f"Symmetric payload allocation per PE: {allocation} bytes, plus library headroom")
        return 0
    env = dict(os.environ)
    # MPI init_attr is used explicitly; don't silently force transport or IBGDA.
    env.setdefault("DUSHMEM_BOOTSTRAP", "MPI")
    if "DUSHMEM_SYMMETRIC_SIZE" not in env:
        env["DUSHMEM_SYMMETRIC_SIZE"] = str(max(2**30, allocation + 128 * 2**20))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    out = (args.output or ROOT / "test-results" / f"dushmem-{stamp}").expanduser().resolve()
    out.mkdir(parents=True, exist_ok=False)
    build = None
    if not args.no_build:
        include, lib = find_install(args.dushmem_root)
        if not shutil.which(args.hipcc):
            raise FileNotFoundError(f"HIP compiler {args.hipcc!r} not found")
        flags = mpi_flags(args.mpi_cxx, args.mpi_flags)
        build = build_command(args, include, lib, flags)
        env["LD_LIBRARY_PATH"] = str(lib) + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
        args.binary.parent.mkdir(parents=True, exist_ok=True)
        print("BUILD:", shlex.join(build), flush=True)
        run_logged(build, out / "build.log", args.build_timeout, env)
    if not args.binary.is_file():
        raise FileNotFoundError(f"benchmark executable not found: {args.binary}")
    if args.build_only:
        print(f"Built {args.binary}; build log: {out / 'build.log'}")
        return 0
    if not shutil.which(args.launcher):
        raise FileNotFoundError(f"MPI launcher {args.launcher!r} not found")
    metadata = {
        "schema_version": 1, "utc": stamp, "build_command": build, "run_command": run,
        "source": str(SOURCE), "allocation_bytes_per_pe": allocation,
        "environment": {k: v for k, v in env.items() if k.startswith(("DUSHMEM_", "HIP_", "ROCR_"))},
        "measurement": "median of per-repeat maximum-PE times; completed window + global barrier; no barrier subtraction",
    }
    (out / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print("RUN:", shlex.join(run), flush=True)
    print(f"Log: {out / 'run.log'} (timeout {args.timeout}s)", flush=True)
    t0 = time.monotonic()
    run_logged(run, out / "run.log", args.timeout, env)
    rows, devices = parse_output((out / "run.log").read_text(), args, modes)
    (out / "results.json").write_text(json.dumps(
        dict(metadata, elapsed_seconds=time.monotonic() - t0, devices=devices, results=rows), indent=2) + "\n")
    columns = ["mode", "pattern", "npes", "bytes", "window", "iterations", "repeats",
               "round_us", "wall_round_us", "amortized_message_us", "per_sender_GBps", "aggregate_GBps", "correct"]
    with (out / "results.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(f"{'mode':17} {'bytes':>10} {'round us':>12} {'wall us':>12} {'GB/s/sender':>12}")
    for row in rows:
        print(f"{row['mode']:17} {row['bytes']:10d} {row['round_us']:12.3f} "
              f"{row['wall_round_us']:12.3f} {row['per_sender_GBps']:12.3f}")
    print(f"All byte checks passed. Results: {out}")
    return 0


def main(argv=None) -> int:
    p = parser()
    args = p.parse_args(argv)
    try:
        return execute(args)
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"dushmem benchmark failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
