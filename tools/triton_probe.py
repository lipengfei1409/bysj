#!/usr/bin/env python3
"""Probe Triton availability on the DCU (gfx928), focused on tl.dot.

Stages, each independent, each with a printed verdict:

  1  import & versions (triton, torch-hip, device)
  2  driver target: does the AMD backend see gfx928
  3  smoke kernel: compile + run + numerics (vector add)
  4  fp32 tl.dot correctness vs torch.mm
  5  fp16 tl.dot correctness (mfma-friendly dtype)
  6  ISA inspection: does the generated amdgcn contain mfma
  7  tl.dot GEMM vs rocBLAS timing (the rocBLAS-parity question)

Exit code 0 when stages 1-4 pass.  Stage 7 needs a shape; pass
--gemm-shape MxNxK (default 2048x2048x2048).

Usage:
    python3 tools/triton_probe.py
    python3 tools/triton_probe.py --gemm-shape 144000x384x384 --iterations 10
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
import tempfile

# The ISA inspection reads the Triton cache, so the directory must be set
# before triton is imported anywhere.
_CACHE_DIR = tempfile.mkdtemp(prefix="triton-probe-")
os.environ["TRITON_CACHE_DIR"] = _CACHE_DIR

_VERDICTS: list[tuple[str, str]] = []


def verdict(stage: str, ok: bool, detail: str) -> None:
    _VERDICTS.append((stage, "pass" if ok else "fail"))
    print(f"[{stage}] {'PASS' if ok else 'FAIL'}: {detail}", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gemm-shape", default="2048x2048x2048",
                        help="MxNxK for the timing stage (the rocBLAS-parity question)")
    parser.add_argument("--iterations", type=int, default=10)
    args = parser.parse_args(argv)

    # ---- stage 1: import & versions -----------------------------------------
    try:
        import torch
    except ImportError as error:
        verdict("1 import", False, f"no torch: {error}")
        return 1
    try:
        import triton
        import triton.language as tl
        triton_version = triton.__version__
        has_triton = True
        verdict("1 import", True,
                f"triton {triton_version}, torch {torch.__version__}, "
                f"hip {torch.version.hip}, device {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'}")
    except ImportError as error:
        has_triton = False
        verdict("1 import", False,
                f"no triton ({error}); the DTK environment usually carries it "
                f"with torch, otherwise install the torch-matched triton build")
        return 1

    if not torch.cuda.is_available():
        verdict("2 device", False, "no visible DCU")
        return 1

    # ---- stage 2: driver target ---------------------------------------------
    try:
        target = triton.runtime.driver.active.get_current_target()
        arch = getattr(target, "arch", None)
        arch = getattr(arch, "name", arch) or str(arch)
        verdict("2 driver", True, f"backend={target.backend} arch={arch}")
        is_amd = target.backend in ("hip", "amd")
    except Exception as error:
        verdict("2 driver", False, f"{type(error).__name__}: {error}")
        is_amd = False

    # ---- stage 3: smoke kernel ----------------------------------------------
    @triton.jit
    def _add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n
        tl.store(out_ptr + offs, tl.load(x_ptr + offs, mask=mask)
                 + tl.load(y_ptr + offs, mask=mask), mask=mask)

    try:
        n = 4096
        x = torch.randn(n, device="cuda")
        y = torch.randn(n, device="cuda")
        out = torch.empty_like(x)
        _add_kernel[(n // 1024,)](x, y, out, n, BLOCK=1024)
        torch.cuda.synchronize()
        ok = bool(torch.equal(out, x + y))
        verdict("3 smoke", ok, "vector add numerics")
    except Exception as error:
        ok = False
        verdict("3 smoke", False, f"{type(error).__name__}: {error}")
    if not (ok and is_amd):
        return 1

    # ---- stage 4/5: tl.dot, fp32 and fp16 -----------------------------------
    @triton.jit
    def _dot_kernel(a_ptr, b_ptr, c_ptr, M, N, K,
                    sam, sak, sbk, sbn, scm, scn,
                    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                    USE_IEEE: tl.constexpr):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        rm = pid_m * BM + tl.arange(0, BM)
        rn = pid_n * BN + tl.arange(0, BN)
        rk = tl.arange(0, BK)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k in range(0, K, BK):
            a = tl.load(a_ptr + rm[:, None] * sam + (k + rk)[None, :] * sak,
                        mask=(rm[:, None] < M) & ((k + rk)[None, :] < K), other=0.0)
            b = tl.load(b_ptr + (k + rk)[:, None] * sbk + rn[None, :] * sbn,
                        mask=((k + rk)[:, None] < K) & (rn[None, :] < N), other=0.0)
            if USE_IEEE:
                acc += tl.dot(a, b, input_precision="ieee")
            else:
                acc += tl.dot(a, b)
        tl.store(c_ptr + rm[:, None] * scm + rn[None, :] * scn, acc,
                 mask=(rm[:, None] < M) & (rn[None, :] < N))

    def run_dot(m, n, k, dtype, use_ieee, iters=1):
        torch.manual_seed(0)
        a = torch.randn(m, k, device="cuda", dtype=dtype)
        b = torch.randn(k, n, device="cuda", dtype=dtype)
        c = torch.empty(m, n, device="cuda", dtype=torch.float32)
        bm, bn, bk = (128, 128, 32) if max(m, n, k) > 512 else (64, 64, 32)
        grid = ((m + bm - 1) // bm, (n + bn - 1) // bn)
        for _ in range(iters):
            _dot_kernel[grid](a, b, c, m, n, k,
                              a.stride(0), a.stride(1), b.stride(0), b.stride(1),
                              c.stride(0), c.stride(1),
                              BM=bm, BN=bn, BK=bk, USE_IEEE=use_ieee)
        torch.cuda.synchronize()
        return a, b, c

    fp32_ok = False
    try:
        a, b, c = run_dot(256, 256, 256, torch.float32, True)
        expected = a.float() @ b.float()
        torch.testing.assert_close(c, expected, rtol=1e-4, atol=1e-4 * expected.abs().max().clamp(min=1.0))
        fp32_ok = True
        verdict("4 fp32 dot", True, "numerics match torch.mm (ieee)")
    except Exception as error:
        verdict("4 fp32 dot", False, f"{type(error).__name__}: {error}")
        # retry without the input_precision kwarg: older triton builds
        try:
            a, b, c = run_dot(256, 256, 256, torch.float32, False)
            expected = a.float() @ b.float()
            torch.testing.assert_close(c, expected, rtol=1e-4, atol=1e-4 * expected.abs().max().clamp(min=1.0))
            fp32_ok = True
            verdict("4 fp32 dot", True, "numerics match torch.mm (no input_precision kwarg)")
        except Exception as error2:
            verdict("4 fp32 dot", False, f"retry without ieee also failed: {type(error2).__name__}: {error2}")

    fp16_ok = False
    try:
        a, b, c = run_dot(256, 256, 256, torch.float16, False)
        expected = a.float() @ b.float()
        torch.testing.assert_close(c, expected, rtol=1e-2, atol=1e-2)
        fp16_ok = True
        verdict("5 fp16 dot", True, "numerics match (fp32 accumulate)")
    except Exception as error:
        verdict("5 fp16 dot", False, f"{type(error).__name__}: {error}")

    # ---- stage 6: ISA inspection --------------------------------------------
    mfma_count = 0
    ds_count = 0
    try:
        files = glob.glob(os.path.join(_CACHE_DIR, "**", "*.amdgcn"), recursive=True)
        for path in files:
            text = open(path, errors="replace").read()
            mfma_count += text.count("mfma")
            ds_count += text.count("ds_read")
        if files:
            verdict("6 isa", True,
                    f"{len(files)} amdgcn dumps: mfma x{mfma_count}, ds_read x{ds_count}"
                    + ("  -> dot lowers to matrix instructions" if mfma_count
                       else "  -> no mfma found (dot lowers to FMA/VALU)"))
        else:
            verdict("6 isa", False, "no .amdgcn dumps in the triton cache")
    except Exception as error:
        verdict("6 isa", False, f"{type(error).__name__}: {error}")

    # ---- stage 7: tl.dot GEMM vs rocBLAS ------------------------------------
    try:
        parts = args.gemm_shape.lower().replace(",", "x").split("x")
        m, n, k = (int(part) for part in parts)
        torch.manual_seed(0)
        a = torch.randn(m, k, device="cuda")
        b = torch.randn(k, n, device="cuda")
        flops = 2 * m * n * k

        for _ in range(3):
            _ = a @ b
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(args.iterations):
            _ = a @ b
        end.record()
        end.synchronize()
        rocblas_ms = start.elapsed_time(end) / args.iterations

        c = torch.empty(m, n, device="cuda")
        bm, bn, bk = (128, 128, 32)
        grid = ((m + bm - 1) // bm, (n + bn - 1) // bn)
        for _ in range(3):
            _dot_kernel[grid](a, b, c, m, n, k,
                              a.stride(0), a.stride(1), b.stride(0), b.stride(1),
                              c.stride(0), c.stride(1),
                              BM=bm, BN=bn, BK=bk, USE_IEEE=False)
        torch.cuda.synchronize()
        start.record()
        for _ in range(args.iterations):
            _dot_kernel[grid](a, b, c, m, n, k,
                              a.stride(0), a.stride(1), b.stride(0), b.stride(1),
                              c.stride(0), c.stride(1),
                              BM=bm, BN=bn, BK=bk, USE_IEEE=False)
        end.record()
        end.synchronize()
        triton_ms = start.elapsed_time(end) / args.iterations

        print(f"\n[7 timing] {m}x{n}x{k}, {args.iterations} iterations")
        print(f"  rocBLAS {rocblas_ms:9.3f} ms  {flops / (rocblas_ms * 1e9):8.2f} TFLOP/s")
        print(f"  triton  {triton_ms:9.3f} ms  {flops / (triton_ms * 1e9):8.2f} TFLOP/s"
              f"  ratio {rocblas_ms / triton_ms:6.3f}x")
        verdict("7 timing", True,
                f"triton {flops / (triton_ms * 1e9):.2f} TF vs rocBLAS "
                f"{flops / (rocblas_ms * 1e9):.2f} TF")
    except Exception as error:
        verdict("7 timing", False, f"{type(error).__name__}: {error}")

    print("\nverdict:")
    for stage, status in _VERDICTS:
        print(f"  {stage:12s} {status}")
    core_ok = all(status == "pass" for stage, status in _VERDICTS[:4])
    print(f"\ntriton usable for tl.dot on this DCU: {'yes' if fp32_ok or fp16_ok else 'no'}"
          f" (fp32 {fp32_ok}, fp16 {fp16_ok}, mfma lowering {mfma_count > 0})")
    return 0 if core_ok else 1


if __name__ == "__main__":
    sys.exit(main())
