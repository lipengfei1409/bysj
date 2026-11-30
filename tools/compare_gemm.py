#!/usr/bin/env python3
"""Time the dense GEMM against rocBLAS on one shape.

    python3 tools/compare_gemm.py --shape 2048x2048x2048 --iterations 20
    python3 tools/compare_gemm.py --preset dpa4 --iterations 20    # the model's own shapes

Two engines, the same operands:

    rocBLAS   torch.matmul -- the vendor library, the number to beat
    dense     kernels/gemm/gemm.cpp: 128x64 block tile, float4 staging, DUMMA m16n16k8

`--with-persistent` adds the two instruction-stream kernels (`scheduled` from
`include/dmk/megakernel.h`).  They are off by
default because the question this answers is "how far is the ordinary kernel from the
library", and the persistent engines measure a different design (16x16 tiles, so a
quarter of the arithmetic intensity).

An engine that is not in the build prints as absent instead of failing the run: the
persistent ones depend on a checkout matching the kernel, and that should not stop a
two-row comparison.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

import torch  # noqa: E402

from dmk import dispatch, emitters, mk  # noqa: E402


#: The dense shapes the DPA4 model actually issues (read off the inference
#: trace's einsums); ``--preset dpa4`` runs the list in one go.  The batched
#: per-degree GEMMs ([B,3000,1152]@[16,1152,64] and friends) belong to the
#: blockdiag track and are not dense 2-D.
DPA4_SHAPES = (
    ("slot-rows-384", 144000, 384, 384),
    ("slot-rows-192", 144000, 192, 192),
    ("node-mix-384", 3000, 192, 384),
    ("node-mix-576", 3000, 64, 576),
)


def _parse_shape(text: str) -> tuple[int, int, int]:
    parts = text.lower().replace(",", "x").split("x")
    if len(parts) != 3:
        raise argparse.ArgumentTypeError("--shape expects MxNxK")
    return tuple(int(part) for part in parts)  # type: ignore[return-value]


def _time(call, iterations: int) -> float:
    for _ in range(5):
        call()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iterations):
        call()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / iterations


def _persistent(m: int, n: int, k: int, cus: int):
    """A callable for the instruction-stream engine, or None when it is absent."""
    if not dispatch.available():
        return None
    globals_ = mk.GemmGlobals.from_shapes(m, n, k, seed=0)
    globals_.attach(emitters.GemmEmitter(m, n, k).queues(cus))

    def call():
        dispatch.launch_gemm(globals_.instructions, globals_.a, globals_.b,
                             globals_.c)

    return call


def _run_preset(args) -> int:
    """Time every DPA4 shape and print one combined table."""
    rows = []
    for name, m, n, k in DPA4_SHAPES:
        torch.manual_seed(0)
        a = torch.randn(m, k, device="cuda")
        b = torch.randn(k, n, device="cuda")
        flops = 2 * m * n * k
        engines: list[tuple[str, object]] = [
            ("rocBLAS", lambda a=a, b=b: a @ b),
        ]
        if getattr(dispatch, "dense_available", lambda: False)():
            engines.append(
                ("dense", lambda a=a, b=b: dispatch.launch_dense(a, b)))
        for engine_name, call in engines:
            ms = _time(call, args.iterations)
            rows.append((name, (m, n, k), engine_name, ms, flops / (ms * 1e9)))
        del a, b

    print(f"\npreset dpa4  ({args.iterations} iterations per shape)")
    print(f"  {'shape':16s} {'engine':10s} {'ms':>9s} {'TFLOP/s':>9s} "
          f"{'vs rocBLAS':>11s}")
    baseline: dict[tuple[str, tuple[int, int, int]], float] = {}
    for name, shape, engine_name, ms, tflops in rows:
        key = (name, shape)
        if engine_name == "rocBLAS":
            baseline[key] = ms
        ratio = baseline.get(key)
        ratio_text = f"{ratio / ms:10.3f}x" if ratio else f"{'-':>11s}"
        print(f"  {name:16s} {engine_name:10s} {ms:9.3f} {tflops:9.2f} "
              f"{ratio_text:>11s}")
    missing = ("dense" not in {engine_name for _, _, engine_name, _, _ in rows})
    if missing:
        print("  (the dense engine is not in this build)")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--shape", type=_parse_shape, default=(2048, 2048, 2048))
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--with-persistent", action="store_true",
                        help="also time the instruction-stream engines")
    parser.add_argument("--cus", type=int, default=4,
                        help="rows for the instruction-stream engines")
    parser.add_argument("--preset", default="", choices=("", "dpa4"),
                        help="run a named shape list instead of --shape")
    args = parser.parse_args(argv)

    if not torch.cuda.is_available():
        print("this needs a DCU", file=sys.stderr)
        return 2

    if args.preset == "dpa4":
        return _run_preset(args)

    m, n, k = args.shape
    torch.manual_seed(0)
    a = torch.randn(m, k, device="cuda")
    b = torch.randn(k, n, device="cuda")
    flops = 2 * m * n * k

    engines: list[tuple[str, object]] = [("rocBLAS", lambda: a @ b)]
    if getattr(dispatch, "dense_available", lambda: False)():
        engines.append(("dense", lambda: dispatch.launch_dense(a, b)))
    if args.with_persistent:
        for name in ("scheduled",):
            call = _persistent(m, n, k, args.cus)
            if call is not None:
                engines.append((name, call))

    baseline = None
    print(f"\n{m}x{n}x{k}  ({flops / 1e9:.2f} GFLOP, {args.iterations} iterations)")
    print(f"  {'engine':10s} {'ms':>9s} {'TFLOP/s':>9s} {'vs rocBLAS':>11s}")
    for name, call in engines:
        milliseconds = _time(call, args.iterations)
        tflops = flops / (milliseconds * 1e9)
        if name == "rocBLAS":
            baseline = milliseconds
        ratio = f"{baseline / milliseconds:10.3f}x" if baseline else f"{'—':>11s}"
        print(f"  {name:10s} {milliseconds:9.3f} {tflops:9.2f} {ratio:>11s}")

    wanted = ["dense"] + (["scheduled"] if args.with_persistent else [])
    missing = [name for name in wanted if name not in {e for e, _ in engines}]
    if missing:
        print(f"  (not in this build: {', '.join(missing)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
