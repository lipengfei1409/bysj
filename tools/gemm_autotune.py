#!/usr/bin/env python3
"""Time the compiled dense GEMM tile against rocBLAS, per shape.

    python3 tools/gemm_autotune.py --shape 144000x384x384 --iterations 20
    python3 tools/gemm_autotune.py --preset dpa4

The tile config is the GEMM_TILE define in kernels/gemm/gemm.cpp (block_m,
block_n, block_k, stages, waves, col_groups); tuning another tile means
editing that define and rebuilding -- this tool then measures the rebuild
against the rocBLAS baseline row.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

import torch  # noqa: E402

from kernels.native import _extension  # noqa: E402

DPA4_SHAPES = (
    ("slot-rows-384", 144000, 384, 384),
    ("slot-rows-192", 144000, 192, 192),
    ("node-mix-384", 3000, 192, 384),
    ("node-mix-576", 3000, 64, 576),
)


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


def _run(shapes, args, gemm) -> int:
    for name, m, n, k in shapes:
        torch.manual_seed(0)
        a = torch.randn(m, k, device="cuda")
        b = torch.randn(k, n, device="cuda")
        c = torch.zeros(m, n, device="cuda")
        d = torch.empty_like(c)
        flops = 2 * m * n * k

        rows = [
            ("rocBLAS", _time(lambda: a @ b, args.iterations)),
            ("gemm", _time(lambda: gemm(a, b, c, d), args.iterations)),
        ]
        baseline = rows[0][1]
        print(f"\n{name}  {m}x{n}x{k}  ({flops / 1e9:.2f} GFLOP, "
              f"{args.iterations} iterations)")
        print(f"  {'engine':12s} {'ms':>9s} {'TFLOP/s':>9s} {'vs rocBLAS':>11s}")
        for label, ms in rows:
            tf = flops / (ms * 1e9)
            print(f"  {label:12s} {ms:9.3f} {tf:9.2f} {baseline / ms:10.3f}x")
        del a, b, c, d
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--shape", type=str, default="144000x384x384",
                        help="MxNxK to time")
    parser.add_argument("--preset", action="store_true",
                        help="run the DPA4 shape list instead of --shape")
    parser.add_argument("--iterations", type=int, default=20)
    args = parser.parse_args(argv)

    if not torch.cuda.is_available():
        print("this needs a DCU", file=sys.stderr)
        return 2
    gemm = _extension("gemm").gemm

    shapes = DPA4_SHAPES if args.preset else [
        ("custom", *(int(x) for x in args.shape.lower().replace(",", "x").split("x")))]
    return _run(shapes, args, gemm)


if __name__ == "__main__":
    sys.exit(main())
