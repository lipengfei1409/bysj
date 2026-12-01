#!/usr/bin/env python3
"""Benchmark TileLang GEMM against rocBLAS on a DCU (ROCm/HIP) host.

For every shape and dtype this script:
  1. compiles a small grid of TileLang GEMM configurations,
  2. checks each result against torch.mm,
  3. times each with HIP events,
  4. times torch.mm as the rocBLAS baseline,
  5. prints a table and an optional JSON report.

The baseline is torch.mm, PyTorch's HIP GEMM entry point.  On ROCm this
dispatches to rocBLAS (and to hipBLASLt on builds that route some fp16
cases there).  This is the same convention as tools/compare_gemm.py.

Usage on the DCU host:
    source /opt/dtk/env.sh
    pip install -e ../tilelang          # or: export PYTHONPATH=../tilelang:$PYTHONPATH

    # default: 2048^3, fp16, four candidate configs
    python tools/compare_tilelang_gemm.py

    # the model's dense shapes, both dtypes, write JSON
    python tools/compare_tilelang_gemm.py \
        --shape 144000x384x384 \
        --shape 144000x192x192 \
        --shape 3000x192x384 \
        --shape 3000x64x576 \
        --dtype fp16,fp32 \
        --json /tmp/tilelang_gemm.json

    # explicit configs: BMxBNxBKxSTAGESxTHREADS
    python tools/compare_tilelang_gemm.py \
        --shape 2048x2048x2048 --dtype fp32 \
        --config 128x64x16x3x128 \
        --config 64x64x16x2x128

Notes:
  * gfx928 is Hygon's DCU target.  TileLang's ROCm backend emits MFMA
    intrinsics; if the DTK/LLVM toolchain rejects them for this arch, the
    compile error is printed per config and the rocBLAS row is still
    measured.  There is no silent fallback to a different math path.
  * Configs that exceed the 64 KiB LDS budget, use too many accumulator
    registers, or use a non-wavefront thread count are skipped.
  * Shapes do not have to be divisible by the tile; TileLang predicates the
    edges.  The correctness check catches bad tail handling.  For pure
    throughput numbers, prefer shapes divisible by the block sizes.
  * `vs rocBLAS` is rocBLAS_ms / tilelang_ms: > 1 means TileLang is faster.
"""

# Do not add `from __future__ import annotations` here: TileLang's TVMScript
# parser resolves the kernel parameter annotations, and a postponed
# annotation string makes it reject `T.Tensor(...)` with
# "Forward references must evaluate to types".

import argparse
import json
import math
import re
import statistics
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

try:
    import torch
except Exception as exc:  # pragma: no cover - environment error
    raise SystemExit(f"PyTorch is required: {exc}")

try:
    import tilelang
    import tilelang.language as T
except Exception as exc:  # pragma: no cover - environment error
    raise SystemExit(
        "TileLang is required.\n"
        "  source /opt/dtk/env.sh\n"
        "  pip install -e ../tilelang   # or: export PYTHONPATH=../tilelang:$PYTHONPATH\n"
        f"  import error: {exc}"
    )


# ---------------------------------------------------------------------------
# dtype and config tables
# ---------------------------------------------------------------------------

DTYPE_INFO = {
    # name: (TileLang dtype, torch dtype, rtol, atol)
    "fp16": ("float16", torch.float16, 1e-2, 1e-2),
    "bf16": ("bfloat16", torch.bfloat16, 2e-2, 2e-2),
    "fp32": ("float32", torch.float32, 1e-3, 1e-3),
}

DEFAULT_CONFIGS = {
    "fp16": [
        "128x128x32x3x256",
        "128x64x32x3x128",
        "64x128x32x3x128",
        "64x64x32x2x128",
    ],
    "bf16": [
        "128x128x32x3x256",
        "128x64x32x3x128",
        "64x128x32x3x128",
        "64x64x32x2x128",
    ],
    "fp32": [
        "128x64x16x3x128",
        "64x128x16x3x128",
        "64x64x16x2x128",
        "128x128x16x2x256",
    ],
}


@dataclass(frozen=True)
class Config:
    bm: int
    bn: int
    bk: int
    stages: int
    threads: int

    @property
    def label(self) -> str:
        return f"{self.bm}x{self.bn}x{self.bk} s{self.stages} t{self.threads}"


@dataclass
class Row:
    shape: str
    dtype: str
    engine: str
    config: str
    ms: float | None = None
    tflops: float | None = None
    speedup: float | None = None
    max_abs: float | None = None
    max_rel: float | None = None
    status: str = "ok"
    detail: str = ""


# ---------------------------------------------------------------------------
# CLI parsing
# ---------------------------------------------------------------------------

def parse_shape(text: str) -> tuple[int, int, int]:
    text = text.strip().lower().replace(",", "x")
    match = re.fullmatch(r"(\d+)x(\d+)x(\d+)", text)
    if not match:
        raise argparse.ArgumentTypeError(f"expected MxNxK, got {text!r}")
    m, n, k = (int(part) for part in match.groups())
    if min(m, n, k) <= 0:
        raise argparse.ArgumentTypeError("shape dimensions must be positive")
    return m, n, k


def parse_config(text: str) -> Config:
    text = text.strip().lower().replace(",", "x")
    match = re.fullmatch(r"(\d+)x(\d+)x(\d+)x(\d+)x(\d+)", text)
    if not match:
        raise argparse.ArgumentTypeError(
            f"expected BMxBNxBKxSTAGESxTHREADS, got {text!r}"
        )
    bm, bn, bk, stages, threads = (int(part) for part in match.groups())
    return Config(bm, bn, bk, stages, threads)


def parse_dtypes(text: str) -> list[str]:
    parts = [part for part in re.split(r"[,\s]+", text.strip()) if part]
    if "all" in parts:
        return list(DTYPE_INFO)
    result: list[str] = []
    for part in parts:
        if part not in DTYPE_INFO:
            raise SystemExit(
                f"unknown dtype {part!r}; choose from {', '.join(DTYPE_INFO)} or all"
            )
        if part not in result:
            result.append(part)
    if not result:
        raise SystemExit("at least one dtype is required")
    return result


def resolve_configs(args: argparse.Namespace, dtype: str) -> list[Config]:
    raw: list[str] = []
    for item in args.config or []:
        raw.extend(part for part in re.split(r"[,\s]+", item) if part)
    if not raw:
        raw = DEFAULT_CONFIGS[dtype]
    try:
        return [parse_config(item) for item in raw]
    except argparse.ArgumentTypeError as exc:
        raise SystemExit(str(exc)) from exc


def config_problem(cfg: Config, dtype: str) -> str | None:
    """Return a short reason to skip this config, or None if it is plausible."""
    if cfg.threads <= 0 or cfg.threads % 64:
        return "threads must be a positive multiple of 64 (CDNA wavefront)"
    if cfg.stages < 1:
        return "stages must be >= 1"
    if cfg.bm % 16 or cfg.bn % 16:
        return "block M/N must be multiples of 16 (MFMA tile)"
    k_multiple = 16 if dtype in ("fp16", "bf16") else 4
    if cfg.bk % k_multiple:
        return f"block K must be a multiple of {k_multiple} for {dtype}"

    elem_bytes = 4 if dtype == "fp32" else 2
    lds_bytes = (cfg.bm * cfg.bk + cfg.bk * cfg.bn) * elem_bytes * cfg.stages
    if lds_bytes > 60 * 1024:
        return f"LDS estimate {lds_bytes / 1024:.1f} KiB exceeds 60 KiB"

    accum_per_thread = cfg.bm * cfg.bn / cfg.threads
    if accum_per_thread > 128:
        return f"{accum_per_thread:.0f} accumulators/thread is too high"
    return None


# ---------------------------------------------------------------------------
# device / target discovery
# ---------------------------------------------------------------------------

def detect_arch() -> str | None:
    try:
        output = subprocess.check_output(
            ["rocminfo"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=10,
        )
        match = re.search(r"amdgcn-amd-amdhsa--(gfx[0-9a-zA-Z]+)", output)
        if match:
            return match.group(1)
        match = re.search(r"\b(gfx[0-9a-zA-Z]+)\b", output)
        if match:
            return match.group(1)
    except Exception:
        pass

    try:
        arch = torch.cuda.get_device_properties(0).gcnArchName
        return str(arch).split(":")[0]
    except Exception:
        return None


def make_target(arch: str | None):
    """Build a real TVM Target.

    TileLang 0.1.9 on DTK calls ``target.kind`` inside ``compile``; a plain
    dict is not accepted there even though newer releases normalize it.
    """
    if arch in (None, "", "auto"):
        arch = detect_arch()

    from tvm.target import Target

    if not arch:
        return Target("hip")

    attrs = {
        "kind": "hip",
        "mcpu": arch,
        "mtriple": "amdgcn-amd-amdhsa-hcc",
    }
    if arch.startswith("gfx9"):
        # CDNA wavefront is 64 lanes; without this the lowering may assume 32.
        attrs["thread_warp_size"] = 64

    try:
        return Target(attrs)
    except Exception:
        # Older TVM builds may not accept one of the optional attributes.
        return Target({"kind": "hip", "mcpu": arch})


def target_label(target) -> str:
    if isinstance(target, str):
        return target
    try:
        return f"{target.kind.name}(mcpu={target.attrs.get('mcpu', '?')})"
    except Exception:
        return str(target)


# ---------------------------------------------------------------------------
# kernel construction
# ---------------------------------------------------------------------------

def build_prim(M: int, N: int, K: int, cfg: Config, dtype: str):
    bm, bn, bk = cfg.bm, cfg.bn, cfg.bk
    stages, threads = cfg.stages, cfg.threads

    @T.prim_func
    def main(
        A: T.Tensor((M, K), dtype),
        B: T.Tensor((K, N), dtype),
        C: T.Tensor((M, N), dtype),
    ):
        with T.Kernel(
            T.ceildiv(N, bn), T.ceildiv(M, bm), threads=threads
        ) as (bx, by):
            A_shared = T.alloc_shared((bm, bk), dtype)
            B_shared = T.alloc_shared((bk, bn), dtype)
            C_local = T.alloc_fragment((bm, bn), "float32")

            T.clear(C_local)
            for ko in T.Pipelined(T.ceildiv(K, bk), num_stages=stages):
                T.copy(A[by * bm, ko * bk], A_shared)
                T.copy(B[ko * bk, bx * bn], B_shared)
                T.gemm(A_shared, B_shared, C_local)

            T.copy(C_local, C[by * bm, bx * bn])

    return main


# ---------------------------------------------------------------------------
# correctness and timing
# ---------------------------------------------------------------------------

def check_kernel(
    kernel,
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    ref: torch.Tensor,
    rtol: float,
    atol: float,
) -> tuple[bool, float | None, float | None, str]:
    # NaN-fill first: an un-written output element must not silently pass by
    # matching a stale result from the previous configuration.
    c.fill_(float("nan"))
    kernel(a, b, c)
    torch.cuda.synchronize()

    if not bool(torch.isfinite(c).all()):
        return False, None, None, "non-finite output"

    diff = (c.float() - ref.float()).abs()
    max_abs = float(diff.max())
    denom = ref.float().abs().clamp_min(1.0)
    max_rel = float((diff / denom).max())

    if bool(torch.allclose(c, ref, rtol=rtol, atol=atol)):
        return True, max_abs, max_rel, ""

    bad = int((~torch.isclose(c, ref, rtol=rtol, atol=atol)).sum())
    return False, max_abs, max_rel, f"{bad} mismatched elements"


def time_once(fn, warmup: int, iterations: int) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iterations):
        fn()
    end.record()
    end.synchronize()

    ms = start.elapsed_time(end) / iterations
    if not math.isfinite(ms) or ms <= 0:
        raise RuntimeError(f"event timer returned {ms!r} ms; increase --iterations")
    return ms


def brief(text: object, limit: int = 240) -> str:
    line = " ".join(str(text).split())
    return line[:limit] + ("..." if len(line) > limit else "")


def fmt(value: float | None, spec: str) -> str:
    return "-" if value is None else format(value, spec)


# ---------------------------------------------------------------------------
# one shape/dtype group
# ---------------------------------------------------------------------------

def run_group(
    shape: tuple[int, int, int],
    dtype_name: str,
    configs: list[Config],
    args: argparse.Namespace,
    target,
) -> list[Row]:
    m, n, k = shape
    shape_label = f"{m}x{n}x{k}"
    tl_dtype, torch_dtype, rtol, atol = DTYPE_INFO[dtype_name]
    flops = 2 * m * n * k

    print(f"\n{shape_label}  {dtype_name}  ({flops / 1e9:.1f} GFLOP)")

    torch.manual_seed(args.seed)
    a = torch.randn(m, k, device="cuda", dtype=torch_dtype)
    b = torch.randn(k, n, device="cuda", dtype=torch_dtype)

    try:
        ref = torch.mm(a, b)
        c = torch.empty_like(ref)

        def base_fn():
            torch.mm(a, b, out=c)

        base_fn()
        torch.cuda.synchronize()
    except Exception as exc:
        print(f"  rocBLAS baseline failed: {brief(exc)}")
        return []

    try:
        base_samples = [
            time_once(base_fn, args.warmup, args.iterations)
            for _ in range(args.rounds)
        ]
    except Exception as exc:
        print(f"  rocBLAS timing failed: {brief(exc)}")
        return []

    base_ms = statistics.median(base_samples)
    base_tflops = flops / (base_ms * 1e9)
    rows: list[Row] = [
        Row(
            shape=shape_label,
            dtype=dtype_name,
            engine="rocBLAS",
            config="-",
            ms=base_ms,
            tflops=base_tflops,
            speedup=1.0,
        )
    ]

    print(
        f"  rocBLAS: {base_ms:.3f} ms  {base_tflops:.2f} TFLOP/s  "
        f"({args.rounds} rounds)"
    )

    for cfg in configs:
        problem = config_problem(cfg, dtype_name)
        if problem:
            print(f"  {cfg.label:24s} skip: {problem}")
            continue

        print(f"  {cfg.label:24s} compile ...", end="", flush=True)
        try:
            prim = build_prim(m, n, k, cfg, tl_dtype)
            kernel = tilelang.compile(prim, target=target)
        except Exception as exc:
            detail = brief(exc)
            print(f" failed: {detail}")
            rows.append(
                Row(
                    shape=shape_label,
                    dtype=dtype_name,
                    engine="tilelang",
                    config=cfg.label,
                    status="compile-fail",
                    detail=detail,
                )
            )
            continue
        print(" ok")

        if args.check:
            try:
                ok, max_abs, max_rel, detail = check_kernel(
                    kernel, a, b, c, ref, rtol, atol
                )
            except Exception as exc:
                detail = brief(exc)
                print(f"    check failed: {detail}")
                rows.append(
                    Row(
                        shape=shape_label,
                        dtype=dtype_name,
                        engine="tilelang",
                        config=cfg.label,
                        status="runtime-fail",
                        detail=detail,
                    )
                )
                continue
            if not ok:
                print(f"    check failed: {detail}")
                rows.append(
                    Row(
                        shape=shape_label,
                        dtype=dtype_name,
                        engine="tilelang",
                        config=cfg.label,
                        max_abs=max_abs,
                        max_rel=max_rel,
                        status="check-fail",
                        detail=detail,
                    )
                )
                continue
        else:
            try:
                kernel(a, b, c)
                torch.cuda.synchronize()
            except Exception as exc:
                detail = brief(exc)
                print(f"    launch failed: {detail}")
                rows.append(
                    Row(
                        shape=shape_label,
                        dtype=dtype_name,
                        engine="tilelang",
                        config=cfg.label,
                        status="runtime-fail",
                        detail=detail,
                    )
                )
                continue
            max_abs = max_rel = None

        try:
            samples = [
                time_once(
                    lambda: kernel(a, b, c),
                    args.warmup,
                    args.iterations,
                )
                for _ in range(args.rounds)
            ]
        except Exception as exc:
            detail = brief(exc)
            print(f"    timing failed: {detail}")
            rows.append(
                Row(
                    shape=shape_label,
                    dtype=dtype_name,
                    engine="tilelang",
                    config=cfg.label,
                    status="runtime-fail",
                    detail=detail,
                )
            )
            continue

        ms = statistics.median(samples)
        tflops = flops / (ms * 1e9)
        speedup = base_ms / ms
        rows.append(
            Row(
                shape=shape_label,
                dtype=dtype_name,
                engine="tilelang",
                config=cfg.label,
                ms=ms,
                tflops=tflops,
                speedup=speedup,
                max_abs=max_abs,
                max_rel=max_rel,
            )
        )
        print(
            f"    {ms:.3f} ms  {tflops:.2f} TFLOP/s  "
            f"{speedup:.3f}x rocBLAS"
        )

    good = [row for row in rows if row.engine == "tilelang" and row.status == "ok"]
    if good:
        best = min(good, key=lambda row: row.ms)
        print(
            f"  best TileLang: {best.config}  {best.ms:.3f} ms  "
            f"{best.tflops:.2f} TFLOP/s  {best.speedup:.3f}x rocBLAS"
        )
    else:
        print("  no numerically-correct TileLang config in this group")

    del a, b, ref, c
    torch.cuda.empty_cache()
    return rows


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--shape",
        "--shapes",
        dest="shape",
        action="append",
        metavar="MxNxK",
        help="benchmark shape; repeatable (default: 2048x2048x2048)",
    )
    parser.add_argument(
        "--dtype",
        default="fp16",
        help="fp16, bf16, fp32, or a comma-separated list (default: fp16)",
    )
    parser.add_argument(
        "--config",
        "--configs",
        dest="config",
        action="append",
        metavar="BMxBNxBKxSTAGESxTHREADS",
        help="explicit TileLang config; repeatable (default: per-dtype grid)",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=50,
        help="launches per timing sample (default: 50)",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=10,
        help="warmup launches per sample (default: 10)",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=3,
        help="timing samples per engine; the median is reported (default: 3)",
    )
    parser.add_argument(
        "--arch",
        default="auto",
        help="HIP target arch, e.g. gfx928; auto uses rocminfo/torch",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="torch RNG seed (default: 0)",
    )
    parser.add_argument(
        "--no-check",
        action="store_true",
        help="skip the torch.mm correctness check (not recommended)",
    )
    parser.add_argument(
        "--json",
        metavar="PATH",
        help="write all rows and device metadata as JSON",
    )
    args = parser.parse_args(argv)
    args.check = not args.no_check

    if args.iterations < 1:
        parser.error("--iterations must be >= 1")
    if args.warmup < 0:
        parser.error("--warmup must be >= 0")
    if args.rounds < 1:
        parser.error("--rounds must be >= 1")

    dtypes = parse_dtypes(args.dtype)
    try:
        shapes = (
            [parse_shape(item) for item in args.shape]
            if args.shape
            else [(2048, 2048, 2048)]
        )
    except argparse.ArgumentTypeError as exc:
        parser.error(str(exc))

    if not torch.cuda.is_available():
        print(
            "No HIP device is visible.  Run on the DCU host after "
            "`source /opt/dtk/env.sh` and check `rocminfo`.",
            file=sys.stderr,
        )
        return 2
    if getattr(torch.version, "hip", None) is None:
        print(
            "This benchmark compares against rocBLAS and needs a ROCm/HIP "
            "build of PyTorch (torch.version.hip is None).",
            file=sys.stderr,
        )
        return 2

    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
    except Exception:
        pass

    arch = args.arch
    if arch in (None, "", "auto"):
        arch = detect_arch()
    target = make_target(arch)

    props = torch.cuda.get_device_properties(0)
    print(f"device: {torch.cuda.get_device_name(0)}")
    print(
        f"target: {target_label(target)}  "
        f"torch={torch.__version__}  hip={torch.version.hip}"
    )
    print(
        f"compute units: {props.multi_processor_count}  "
        f"memory: {props.total_memory / (1 << 30):.1f} GiB  "
        f"tilelang={getattr(tilelang, '__version__', 'unknown')}"
    )
    print("baseline: torch.mm (rocBLAS/hipBLASLt on ROCm)")

    all_rows: list[Row] = []
    for shape in shapes:
        for dtype_name in dtypes:
            configs = resolve_configs(args, dtype_name)
            all_rows.extend(
                run_group(shape, dtype_name, configs, args, target)
            )

    failed = [row for row in all_rows if row.status != "ok"]
    if failed:
        print("\nfailed configurations:")
        for row in failed:
            print(
                f"  {row.shape} {row.dtype} {row.config}: "
                f"{row.status}: {row.detail}"
            )

    any_ok = any(
        row.engine == "tilelang" and row.status == "ok" for row in all_rows
    )

    if args.json:
        payload = {
            "device": {
                "name": torch.cuda.get_device_name(0),
                "arch": arch,
                "compute_units": props.multi_processor_count,
                "memory_gib": props.total_memory / (1 << 30),
                "torch": torch.__version__,
                "hip": torch.version.hip,
            },
            "target": str(target),
            "baseline": "torch.mm (rocBLAS/hipBLASLt on ROCm)",
            "shapes": [f"{m}x{n}x{k}" for m, n, k in shapes],
            "dtypes": dtypes,
            "iterations": args.iterations,
            "warmup": args.warmup,
            "rounds": args.rounds,
            "results": [asdict(row) for row in all_rows],
        }
        path = Path(args.json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, allow_nan=False))
        print(f"\nwrote {path}")

    print(
        "\nlegend: vs rocBLAS = rocBLAS_ms / tilelang_ms; "
        "> 1 means TileLang is faster."
    )
    return 0 if any_ok else 1


if __name__ == "__main__":
    sys.exit(main())
