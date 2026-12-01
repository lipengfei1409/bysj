#!/usr/bin/env python3
"""Probe Triton availability on the DCU (gfx928), focused on tl.dot.

Stages, each independent, each with a printed verdict:

  1  import & versions (triton, torch-hip, device)
  2  driver target: does the AMD backend see gfx928
  3  smoke kernel: compile + run + numerics (vector add)
  4  fp32 tl.dot correctness vs torch.mm
  5  fp16 tl.dot correctness (mfma-friendly dtype)
  5b bf16 tl.dot correctness (the other 2-byte matrix dtype)
  6  ISA inspection of the correctness kernels: does the generated amdgcn
     contain matrix instructions -- counted as BOTH 'mfma' and 'v_mma',
     because gfx928 spells the instruction family v_mma_* and counting
     only 'mfma' reports zero even when matrix units are in use
  6b the same scan rerun after the timing kernels compiled: stage 6 runs
     before stage 7, so the timing path (EVEN variant, default precision)
     was never inspected -- its lowering can differ from the small
     correctness kernels
  7  tl.dot GEMM vs rocBLAS timing (the rocBLAS-parity question), per
     dtype lane: each selected dtype gets its own rocBLAS baseline and
     triton timing (--dtypes selects, default fp16,fp32); --sweep walks
     tile/warp/stage configs, masks on and off, GROUP_M L2 rasterization
     (the grouped pid swizzle); the fp32 lane re-times the winner under
     input_precision="ieee" -- the fp32-strict path, since the default
     timing may ride tf32 matrix ops (an fp16 dot is exact-accumulate
     already, there is no precision variant)
  8  VALU FFMA chain rate: what a pure FMA-chain kernel sustains -- a
     lower bound on the no-mfma ceiling, and a self-check: if the gemm
     outruns it, the chain kernel (not the machine) is the bottleneck
  9  champion numerics on the timing shape, per dtype lane: the swept
     config re-run against torch.mm with a printed max scaled error --
     parity means nothing for adoption if the number is wrong, and the
     fp32 default-precision variant tells fp32 from tf32 empirically

Exit code 0 when stages 1-4 pass.  Stage 7 needs a shape; pass
--gemm-shape MxNxK (default 2048x2048x2048).

Usage:
    python3 tools/triton_probe.py
    python3 tools/triton_probe.py --gemm-shape 144000x384x384 --iterations 10
    python3 tools/triton_probe.py --sweep                  # config table + roof
    python3 tools/triton_probe.py --dtypes fp16            # one timing lane only
    python3 tools/triton_probe.py --sweep --dump-ir /tmp/tri
           # ^ plus the champion/baseline IR stack: ttir, ttgir, llir, amdgcn,
           #   with an ISA census (v_mma / v_fma / ds_read widths) per kernel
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
    parser.add_argument("--sweep", action="store_true",
                        help="walk tile/warp/stage configs in the timing stage")
    parser.add_argument("--dtypes", default="fp16,fp32",
                        help="dtype lanes for the timing stage: fp16, bf16, "
                             "fp32, or any combination (default: fp16,fp32)")
    parser.add_argument("--dump-ir", metavar="DIR",
                        help="write the champion/baseline kernels' full IR stack "
                             "(ttir/ttgir/llir/amdgcn) to DIR, plus an amdgcn "
                             "instruction census per file")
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
                    USE_IEEE: tl.constexpr, EVEN: tl.constexpr,
                    GROUP_M: tl.constexpr):
        # 1-D launch with grouped rasterization (the tutorial's GROUP_M
        # trick): a group runs GROUP_M m-tiles across all n-tiles, so the
        # concurrent CTAs share B panels in L2 instead of one wave sweeping
        # a single n strip.  GROUP_M=1 degenerates to plain n-fastest order.
        pid = tl.program_id(0)
        num_pid_m = tl.cdiv(M, BM)
        num_pid_n = tl.cdiv(N, BN)
        num_pid_in_group = GROUP_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m
        rm = pid_m * BM + tl.arange(0, BM)
        rn = pid_n * BN + tl.arange(0, BN)
        rk = tl.arange(0, BK)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k in range(0, K, BK):
            if EVEN:
                # a whole-shape run pays no boundary-mask VALU at all
                a = tl.load(a_ptr + rm[:, None] * sam + (k + rk)[None, :] * sak)
                b = tl.load(b_ptr + (k + rk)[:, None] * sbk + rn[None, :] * sbn)
            else:
                a = tl.load(a_ptr + rm[:, None] * sam + (k + rk)[None, :] * sak,
                            mask=(rm[:, None] < M) & ((k + rk)[None, :] < K), other=0.0)
                b = tl.load(b_ptr + (k + rk)[:, None] * sbk + rn[None, :] * sbn,
                            mask=((k + rk)[:, None] < K) & (rn[None, :] < N), other=0.0)
            if USE_IEEE:
                acc += tl.dot(a, b, input_precision="ieee")
            else:
                acc += tl.dot(a, b)
        if EVEN:
            tl.store(c_ptr + rm[:, None] * scm + rn[None, :] * scn, acc)
        else:
            tl.store(c_ptr + rm[:, None] * scm + rn[None, :] * scn, acc,
                     mask=(rm[:, None] < M) & (rn[None, :] < N))

    def run_dot(m, n, k, dtype, use_ieee, iters=1):
        torch.manual_seed(0)
        a = torch.randn(m, k, device="cuda", dtype=dtype)
        b = torch.randn(k, n, device="cuda", dtype=dtype)
        c = torch.empty(m, n, device="cuda", dtype=torch.float32)
        bm, bn, bk = (128, 128, 32) if max(m, n, k) > 512 else (64, 64, 32)
        grid = (((m + bm - 1) // bm) * ((n + bn - 1) // bn),)
        for _ in range(iters):
            _dot_kernel[grid](a, b, c, m, n, k,
                              a.stride(0), a.stride(1), b.stride(0), b.stride(1),
                              c.stride(0), c.stride(1),
                              BM=bm, BN=bn, BK=bk, USE_IEEE=use_ieee, EVEN=False,
                              GROUP_M=1)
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

    bf16_ok = False
    try:
        a, b, c = run_dot(256, 256, 256, torch.bfloat16, False)
        expected = a.float() @ b.float()
        torch.testing.assert_close(c, expected, rtol=2e-2, atol=2e-2)
        bf16_ok = True
        verdict("5b bf16 dot", True, "numerics match (fp32 accumulate)")
    except Exception as error:
        verdict("5b bf16 dot", False, f"{type(error).__name__}: {error}")

    # ---- stage 6: ISA inspection --------------------------------------------
    def scan_cache():
        files = sorted(glob.glob(os.path.join(_CACHE_DIR, "**", "*.amdgcn"),
                                 recursive=True))
        mfma = 0
        v_mma = 0
        ds_read = 0
        for path in files:
            text = open(path, errors="replace").read()
            mfma += text.count("mfma")
            v_mma += text.count("v_mma")
            ds_read += text.count("ds_read")
        return files, mfma, v_mma, ds_read

    mfma_count = 0
    v_mma_count = 0
    ds_count = 0
    try:
        files, mfma_count, v_mma_count, ds_count = scan_cache()
        if files:
            matrix = mfma_count > 0 or v_mma_count > 0
            verdict("6 isa", True,
                    f"{len(files)} amdgcn dumps: mfma x{mfma_count}, v_mma x{v_mma_count}, "
                    f"ds_read x{ds_count}"
                    + ("  -> dot lowers to matrix instructions" if matrix
                       else "  -> no matrix instruction found (dot lowers to FMA/VALU)"))
        else:
            verdict("6 isa", False, "no .amdgcn dumps in the triton cache")
    except Exception as error:
        verdict("6 isa", False, f"{type(error).__name__}: {error}")

    # ---- stage 7: tl.dot GEMM vs rocBLAS, per dtype lane --------------------
    # The record stage was fp32-only; the newer pods run the rocBLAS fp16
    # lane at a different matrix-unit rate (gfx936-class measured ~6x its
    # fp32 lane), so each dtype now gets its own baseline, timing and sweep.
    # The fp16 lane skips the ieee retime: input_precision is an fp32-only
    # knob (tf32 vs strict), an fp16 dot is already exact-accumulate.
    lane_tf = {}
    lane_state = {}
    try:
        parts = args.gemm_shape.lower().replace(",", "x").split("x")
        m, n, k = (int(part) for part in parts)
        flops = 2 * m * n * k
        torch_dtypes = {"fp16": torch.float16, "bf16": torch.bfloat16,
                        "fp32": torch.float32}
        lanes = [lane for lane in args.dtypes.replace(",", " ").split() if lane]

        for lane in lanes:
            if lane not in torch_dtypes:
                verdict(f"7 timing {lane}", False,
                        f"unknown dtype lane {lane!r}; expected fp16, bf16 or fp32")
                continue
            try:
                dtype = torch_dtypes[lane]
                torch.manual_seed(0)
                a = torch.randn(m, k, device="cuda", dtype=dtype)
                b = torch.randn(k, n, device="cuda", dtype=dtype)
                c = torch.empty(m, n, device="cuda", dtype=torch.float32)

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
                rocblas_tf = flops / (rocblas_ms * 1e9)

                def time_dot(bm, bn, bk, warps, stages, even, group_m=1, use_ieee=False):
                    grid = (((m + bm - 1) // bm) * ((n + bn - 1) // bn),)
                    kwargs = dict(BM=bm, BN=bn, BK=bk, USE_IEEE=use_ieee, EVEN=even,
                                  GROUP_M=group_m, num_warps=warps, num_stages=stages)

                    def launch():
                        _dot_kernel[grid](a, b, c, m, n, k,
                                          a.stride(0), a.stride(1), b.stride(0), b.stride(1),
                                          c.stride(0), c.stride(1), **kwargs)

                    for _ in range(3):
                        launch()
                    torch.cuda.synchronize()
                    start.record()
                    for _ in range(args.iterations):
                        launch()
                    end.record()
                    end.synchronize()
                    return start.elapsed_time(end) / args.iterations

                # the recorded baseline: boundary masks on, default warps and stages;
                # rasterization is 1-D n-fastest (GROUP_M=1) -- the old 2-D grid
                # was m-fastest, so this number may move a little against the record
                triton_ms = time_dot(128, 128, 32, 4, 3, False, 1)
                triton_tf = flops / (triton_ms * 1e9)
                lane_tf[lane] = triton_tf

                print(f"\n[7 timing {lane}] {m}x{n}x{k}, {args.iterations} iterations")
                print(f"  rocBLAS {rocblas_ms:9.3f} ms  {rocblas_tf:8.2f} TFLOP/s")
                print(f"  triton  {triton_ms:9.3f} ms  {triton_tf:8.2f} TFLOP/s"
                      f"  ratio {rocblas_ms / triton_ms:6.3f}x")
                verdict(f"7 timing {lane}", True,
                        f"triton {triton_tf:.2f} TF vs rocBLAS {rocblas_tf:.2f} TF")

                rows = []
                if args.sweep:
                    # (BM, BN, BK, num_warps, num_stages, even, GROUP_M) -- the levers
                    # the naive baseline never touched: register pressure (64
                    # accumulators per lane at 128x128/w4), the boundary-mask VALU
                    # tax, BK width, pipeline depth, and the L2 rasterization order.
                    # The same list walks both lanes: fp16 halves the bytes per
                    # element, so rows fp32 cannot stage still fit LDS in fp16.
                    configs = [
                        (128, 128, 32, 4, 3, False, 1),   # the old baseline, masks on
                        (128, 128, 32, 4, 3, True, 1),
                        (128, 128, 32, 8, 3, True, 1),
                        (128, 128, 64, 8, 3, True, 1),
                        (128, 128, 32, 8, 4, True, 1),
                        (128, 256, 64, 8, 3, True, 1),
                        (128, 64, 64, 4, 4, True, 1),
                        (64, 128, 64, 8, 3, True, 1),
                        (64, 128, 64, 4, 4, True, 1),
                        (64, 64, 64, 4, 4, True, 1),
                        (64, 64, 32, 4, 3, True, 1),
                        (64, 256, 64, 8, 4, True, 1),
                        (64, 64, 32, 8, 3, True, 1),
                        (64, 64, 32, 4, 4, True, 1),
                        (64, 64, 32, 4, 2, True, 1),
                        (64, 64, 16, 4, 3, True, 1),
                        (32, 64, 32, 4, 3, True, 1),
                        (64, 32, 32, 4, 3, True, 1),
                        (128, 64, 32, 4, 3, True, 1),
                        # GROUP_M rasterization on the champion and the runner-up:
                        (64, 64, 32, 4, 2, True, 2),
                        (64, 64, 32, 4, 2, True, 4),
                        (64, 64, 32, 4, 2, True, 8),
                        (64, 64, 32, 4, 3, True, 4),
                        (64, 64, 32, 4, 3, True, 8),
                        (128, 128, 32, 8, 3, True, 4),
                        (128, 128, 32, 8, 3, True, 8),
                    ]
                    print(f"\n[7 sweep {lane}] {m}x{n}x{k}")
                    for bm, bn, bk, warps, stages, even, group_m in configs:
                        if even and not (m % bm == 0 and n % bn == 0 and k % bk == 0):
                            print(f"  {bm}x{bn}x{bk} w{warps} s{stages} g{group_m} even: "
                                  f"skipped, shape not divisible")
                            continue
                        try:
                            ms = time_dot(bm, bn, bk, warps, stages, even, group_m)
                        except Exception as error:
                            print(f"  {bm}x{bn}x{bk} w{warps} s{stages} g{group_m} "
                                  f"{'even' if even else 'mask'} failed: {type(error).__name__}")
                            continue
                        rows.append((flops / (ms * 1e9), ms, bm, bn, bk, warps, stages,
                                     even, group_m))
                    for tf, ms, bm, bn, bk, warps, stages, even, group_m in sorted(
                            rows, reverse=True):
                        print(f"  {bm:3d}x{bn:3d}x{bk:2d} w{warps} s{stages} g{group_m} "
                              f"{'even' if even else 'mask'}: {ms:8.3f} ms  {tf:7.2f} TF")
                    if rows:
                        best = max(rows)
                        print(f"  best {best[2]}x{best[3]}x{best[4]} w{best[5]} s{best[6]} "
                              f"g{best[8]}: {best[0]:.2f} TF "
                              f"({best[0] / rocblas_tf:.3f}x rocBLAS; "
                              f"baseline was {triton_tf:.2f} TF)")

                # Champion selection, per lane: the measured sweep winner, else the
                # recorded fallback (64x64x32 w4 s2 GROUP_M=2, the model-shape
                # sweep's top row on the old card); a shape it cannot evenly tile
                # falls back to the masked naive config.  Stage 9 and --dump-ir
                # must validate what we would actually adopt.
                best_cfg = (64, 64, 32, 4, 2, True, 2)
                if (m % best_cfg[0]) or (n % best_cfg[1]) or (k % best_cfg[2]):
                    best_cfg = (128, 128, 32, 4, 3, False, 1)
                if args.sweep and rows:
                    best = max(rows)
                    best_cfg = (best[2], best[3], best[4], best[5], best[6], best[7], best[8])
                lane_state[lane] = {"a": a, "b": b, "c": c, "best_cfg": best_cfg}

                # The default fp32 timing path may ride tf32 matrix ops
                # (input_precision unset); DPA4's contract is strict fp32, which
                # is the ieee variant.  Re-time the best-known config under ieee:
                # whatever it delivers is the number a contract-legal Triton
                # fp32 GEMM would actually get.  (fp32 lane only.)
                if lane == "fp32":
                    try:
                        ieee_ms = time_dot(*best_cfg, use_ieee=True)
                        print(f"  best config under ieee (fp32-strict): {ieee_ms:8.3f} ms  "
                              f"{flops / (ieee_ms * 1e9):7.2f} TF")
                    except Exception as error:
                        print(f"  ieee retime failed: {type(error).__name__}: {error}")

                # The generated code, per config: a launch returns the compiled
                # kernel, whose .asm dict carries the whole lowering stack --
                # ttir (tile level), ttgir (GPU scheduling, where the
                # layout/swizzle decisions live), llir, and amdgcn (the final
                # ISA the DCU executes).  The census line answers "matrix or
                # VALU" for each dumped kernel directly from the ISA text.
                if args.dump_ir:
                    os.makedirs(args.dump_ir, exist_ok=True)
                    dumps = [("baseline", (128, 128, 32, 4, 3, False, 1), False),
                             ("champion", best_cfg, False)]
                    if lane == "fp32":
                        dumps.append(("champion_ieee", best_cfg, True))
                    written = []
                    for tag, cfg, use_ieee in dumps:
                        bm, bn, bk, warps, stages, even, group_m = cfg
                        grid = (((m + bm - 1) // bm) * ((n + bn - 1) // bn),)
                        compiled = _dot_kernel[grid](
                            a, b, c, m, n, k,
                            a.stride(0), a.stride(1), b.stride(0), b.stride(1),
                            c.stride(0), c.stride(1),
                            BM=bm, BN=bn, BK=bk, USE_IEEE=use_ieee, EVEN=even,
                            GROUP_M=group_m, num_warps=warps, num_stages=stages)
                        asm = getattr(compiled, "asm", None)
                        if not isinstance(asm, dict):
                            continue
                        for stage, text in asm.items():
                            if not isinstance(text, str):
                                continue
                            path = os.path.join(args.dump_ir, f"{tag}.{lane}.{stage}")
                            with open(path, "w") as handle:
                                handle.write(text)
                            written.append(path)
                        code = asm.get("amdgcn", "")
                        if isinstance(code, str) and code:
                            tokens = ("v_mma", "mfma", "v_fma", "ds_read_b64",
                                      "ds_read_b32", "ds_read_b128",
                                      "global_load_dwordx4", "global_load_dwordx2",
                                      "s_barrier", "scratch")
                            census = " ".join(f"{t}={code.count(t)}"
                                              for t in tokens if code.count(t))
                            print(f"  {tag} {lane} (ieee={use_ieee}) amdgcn census: "
                                  f"{census or 'no matched tokens'}")
                    if written:
                        print(f"  IR dumps ({lane}): {len(written)} file(s) in {args.dump_ir}")
                    else:
                        stale = sorted(glob.glob(os.path.join(_CACHE_DIR, "**", "*.amdgcn"),
                                                 recursive=True))
                        print(f"  the compiled-kernel API gave no asm; the triton cache "
                              f"holds {len(stale)} amdgcn file(s):")
                        for path in stale[:8]:
                            print(f"    {path}")
            except Exception as error:
                verdict(f"7 timing {lane}", False, f"{type(error).__name__}: {error}")
    except Exception as error:
        verdict("7 timing", False, f"{type(error).__name__}: {error}")

    # ---- stage 6b: rescan after the timing kernels compiled ------------------
    # Stage 6 ran before stage 7 ever compiled a timing kernel, so its dumps
    # are the small correctness kernels only.  The timing path (EVEN variant,
    # default input_precision) can lower differently -- this rescan is what
    # the kernels that produced the TF numbers actually contain.
    try:
        files, mfma_count, v_mma_count, ds_count = scan_cache()
        matrix = mfma_count > 0 or v_mma_count > 0
        verdict("6b isa-timing", bool(files),
                f"{len(files)} dumps after timing: mfma x{mfma_count}, v_mma x{v_mma_count}, "
                f"ds_read x{ds_count}"
                + ("" if not files
                   else ("  -> matrix instructions present in the timing path" if matrix
                         else "  -> timing path also FMA/VALU")))
    except Exception as error:
        verdict("6b isa-timing", False, f"{type(error).__name__}: {error}")

    # ---- stage 8: VALU FFMA roofline (the no-mfma ceiling) ------------------
    # 32 independent FMA chains per lane (BLOCK 8192 / 256 lanes), one masked
    # load and store around a loop-carried chain.  The multiplier comes from
    # memory on purpose: a literal constant let the backend split the chain
    # into mul+add and halve the measured rate.  If even this under-measures,
    # the closing line says so instead of printing a bogus ceiling.
    roof_tf = None
    try:
        @triton.jit
        def _fma_roof(x_ptr, c_ptr, out_ptr, n, iters, BLOCK: tl.constexpr):
            pid = tl.program_id(0)
            offs = pid * BLOCK + tl.arange(0, BLOCK)
            x = tl.load(x_ptr + offs, mask=offs < n, other=0.0)
            c = tl.load(c_ptr)
            acc = x + 0.5
            for _ in range(0, iters):
                acc = acc * c + x
            tl.store(out_ptr + offs, acc, mask=offs < n)

        n_elem = 64 * 1024 * 1024
        x = torch.rand(n_elem, device="cuda")
        out = torch.empty_like(x)
        c = torch.full((), 1.0000001, device="cuda")
        roof_iters = 15000
        grid = ((n_elem + 8192 - 1) // 8192,)
        r_start = torch.cuda.Event(enable_timing=True)
        r_end = torch.cuda.Event(enable_timing=True)
        for _ in range(2):
            _fma_roof[grid](x, c, out, n_elem, roof_iters, BLOCK=8192, num_warps=4)
        torch.cuda.synchronize()
        r_start.record()
        for _ in range(3):
            _fma_roof[grid](x, c, out, n_elem, roof_iters, BLOCK=8192, num_warps=4)
        r_end.record()
        r_end.synchronize()
        roof_ms = r_start.elapsed_time(r_end) / 3
        roof_tf = 2 * n_elem * roof_iters / (roof_ms * 1e9)
        verdict("8 roof", True, f"VALU FFMA chain rate {roof_tf:.2f} TF")
    except Exception as error:
        verdict("8 roof", False, f"{type(error).__name__}: {error}")

    # ---- stage 9: champion numerics on the timing shape, per lane -----------
    # Stage 4/5 checked a 256^3 with the default config; the adoption question
    # is whether the swept champion stays inside the gate on the real shape.
    # The fp32 lane checks both precisions (if the default passes at this
    # tolerance it is genuine fp32; if only ieee does, the timing path was
    # riding tf32); the fp16 lane checks once -- an fp16 dot is
    # exact-accumulate already, there is no precision variant.
    for lane, state in lane_state.items():
        a, b, best_cfg = state["a"], state["b"], state["best_cfg"]
        tol = {"fp16": 1e-2, "bf16": 2e-2, "fp32": 1e-3}[lane]
        try:
            ref = a @ b
            scale = ref.abs().max().clamp(min=1.0)
            precisions = (True, False) if lane == "fp32" else (False,)
            for use_ieee in precisions:
                bm, bn, bk, warps, stages, even, group_m = best_cfg
                out = torch.empty(m, n, device="cuda")
                grid = (((m + bm - 1) // bm) * ((n + bn - 1) // bn),)
                _dot_kernel[grid](a, b, out, m, n, k,
                                  a.stride(0), a.stride(1), b.stride(0), b.stride(1),
                                  out.stride(0), out.stride(1),
                                  BM=bm, BN=bn, BK=bk, USE_IEEE=use_ieee, EVEN=even,
                                  GROUP_M=group_m, num_warps=warps, num_stages=stages)
                torch.cuda.synchronize()
                err = ((out - ref).abs() / scale).max().item()
                detail = f"max scaled err {err:.2e} on {m}x{n}x{k}"
                if lane == "fp32":
                    note = ('fp32' if err < 1e-4 else
                            'suspect tf32' if use_ieee is False else 'fp32-ish')
                    detail = f"{detail} ({note})"
                verdict(f"9 numerics {lane} {'ieee' if use_ieee else 'default'}",
                        err < tol, detail)
        except Exception as error:
            verdict(f"9 numerics {lane}", False, f"{type(error).__name__}: {error}")

    print("\nverdict:")
    for stage, status in _VERDICTS:
        print(f"  {stage:12s} {status}")
    core_ok = all(status == "pass" for stage, status in _VERDICTS[:4])
    print(f"\ntriton usable for tl.dot on this DCU: "
          f"{'yes' if fp32_ok or fp16_ok or bf16_ok else 'no'}"
          f" (fp32 {fp32_ok}, fp16 {fp16_ok}, bf16 {bf16_ok}, "
          f"matrix-instr lowering "
          f"{mfma_count > 0 or v_mma_count > 0}"
          f" [post-timing scan: mfma x{mfma_count}, v_mma x{v_mma_count}])")
    # The roof is an fp32 VALU chain rate: only the fp32 lane compares
    # against it.  An fp16 lane outrunning it proves nothing (it rides the
    # matrix unit), so it just reports its own TF.
    for lane, tf in lane_tf.items():
        if lane == "fp32" and roof_tf is not None:
            if tf > roof_tf:
                # the gemm itself sustains more than the chain kernel: the chain
                # kernel is the flawed one, and the real ceiling is >= the gemm
                print(f"note: the fp32 gemm ({tf:.2f} TF) outruns the chain rate "
                      f"({roof_tf:.2f} TF) -- the roof kernel under-measures; the real "
                      f"no-mfma ceiling is at least {max(tf, roof_tf):.2f} TF")
            else:
                print(f"triton fp32 gemm {tf:.2f} TF vs VALU chain rate {roof_tf:.2f} TF "
                      f"({100.0 * tf / roof_tf:.0f}% of the no-mfma ceiling)")
        else:
            print(f"triton {lane} gemm {tf:.2f} TF (matrix-unit path; the fp32 "
                  f"VALU roof does not bound it)")
    return 0 if core_ok else 1


if __name__ == "__main__":
    sys.exit(main())
