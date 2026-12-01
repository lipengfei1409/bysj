#!/usr/bin/env python3
"""Sweep the dense GEMM's tile parameters from Python and report the winner.

    python3 tools/gemm_autotune.py --shape 144000x384x384 --iterations 20
    python3 tools/gemm_autotune.py --preset dpa4

Every parameter set is timed through the same entry the model calls -- the
gemm op's block_m/block_n/block_k/stages/waves/col_groups arguments -- with
rocBLAS as the baseline row.  The "default" row passes nothing, so its waves
follow the calibrated K-depth rule baked into the entry (k >= 384 -> 8, else
4).  Only parameter sets that have a compiled launch_wrapper instantiation
run; the rest print the rejection the op returned.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

import torch  # noqa: E402

from kernels.native import _extension  # noqa: E402

# (label, tile-parameter dict); {} means "the entry's defaults".
SWEEP = (
    ("default", {}),
    ("waves=8", {"waves": 8}),
    ("waves=4", {"waves": 4}),
)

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

        rows = [("rocBLAS", _time(lambda: a @ b, args.iterations))]
        for label, params in args.sweep:
            try:
                rows.append((label, _time(lambda: gemm(a, b, c, d, **params),
                                          args.iterations)))
            except Exception as error:  # noqa: BLE001 - uncompiled sets skip
                print(f"  {name:16s} {label:12s} skipped: "
                      f"{type(error).__name__}: {error}")

        baseline = rows[0][1]
        print(f"\n{name}  {m}x{n}x{k}  ({flops / 1e9:.2f} GFLOP, "
              f"{args.iterations} iterations)")
        print(f"  {'params':12s} {'ms':>9s} {'TFLOP/s':>9s} {'vs rocBLAS':>11s}")
        for label, ms in rows:
            tf = flops / (ms * 1e9)
            print(f"  {label:12s} {ms:9.3f} {tf:9.2f} {baseline / ms:10.3f}x")
        best_label, best_ms = min(rows[1:], key=lambda row: row[1])
        print(f"  best: {best_label} ({baseline / best_ms:.3f}x rocBLAS)")
        del a, b, c, d
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--shape", type=str, default="144000x384x384",
                        help="MxNxK to sweep")
    parser.add_argument("--preset", action="store_true",
                        help="run the DPA4 shape list instead of --shape")
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--sweep", type=str, default=None,
                        help="comma-separated labels from the SWEEP list "
                             "(default, waves=8, waves=4)")
    args = parser.parse_args(argv)

    if not torch.cuda.is_available():
        print("this needs a DCU", file=sys.stderr)
        return 2
    if args.sweep:
        wanted = {t.strip() for t in args.sweep.split(",") if t.strip()}
        sweep = [row for row in SWEEP if row[0] in wanted]
    else:
        sweep = SWEEP
    gemm = _extension("gemm").gemm

    shapes = DPA4_SHAPES if args.preset else [
        ("custom", *(int(x) for x in args.shape.lower().replace(",", "x").split("x")))]
    args.sweep = sweep
    return _run(shapes, args, gemm)


if __name__ == "__main__":
    sys.exit(main())
