#!/usr/bin/env python3
"""Sweep the dense GEMM's tile configs from Python and report the winner.

    python3 tools/gemm_autotune.py --shape 144000x384x384 --iterations 20
    python3 tools/gemm_autotune.py --preset dpa4

Every tile is timed through the same entry the model calls -- the gemm op's
tile argument (default / w8 / w4) -- with rocBLAS as the baseline row.  The
default row runs the K-depth rule baked into the kernel (k >= 384 -> 8 waves,
else 4), so default vs the explicit tiles is exactly the A/B the rule needs.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

import torch  # noqa: E402

from kernels.native import _extension  # noqa: E402

TILES = ("default", "w8", "w4")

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
        for tile in args.tiles:
            try:
                rows.append((tile, _time(lambda: gemm(a, b, c, d, tile=tile),
                                         args.iterations)))
            except Exception as error:  # noqa: BLE001 - an absent tile skips
                print(f"  {name:16s} {tile:8s} skipped: "
                      f"{type(error).__name__}: {error}")

        baseline = rows[0][1]
        print(f"\n{name}  {m}x{n}x{k}  ({flops / 1e9:.2f} GFLOP, "
              f"{args.iterations} iterations)")
        print(f"  {'tile':8s} {'ms':>9s} {'TFLOP/s':>9s} {'vs rocBLAS':>11s}")
        for tile, ms in rows:
            tf = flops / (ms * 1e9)
            print(f"  {tile:8s} {ms:9.3f} {tf:9.2f} "
                  f"{baseline / ms:10.3f}x")
        best_tile, best_ms = min(rows[1:], key=lambda row: row[1])
        print(f"  best tile: {best_tile} ({baseline / best_ms:.3f}x rocBLAS)")
        del a, b, c, d
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--shape", type=str, default="144000x384x384",
                        help="MxNxK to sweep")
    parser.add_argument("--preset", action="store_true",
                        help="run the DPA4 shape list instead of --shape")
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--tiles", type=str, default=",".join(TILES),
                        help="comma-separated tile names to sweep")
    args = parser.parse_args(argv)

    if not torch.cuda.is_available():
        print("this needs a DCU", file=sys.stderr)
        return 2
    args.tiles = tuple(t.strip() for t in args.tiles.split(",") if t.strip())
    gemm = _extension("gemm").gemm

    shapes = DPA4_SHAPES if args.preset else [
        ("custom", *(int(x) for x in args.shape.lower().replace(",", "x").split("x")))]
    return _run(shapes, args, gemm)


if __name__ == "__main__":
    sys.exit(main())
