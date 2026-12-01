#!/usr/bin/env python3
"""Probe TileLang's T.gemm on the DCU (gfx928/gfx936), against rocBLAS.

Written to mirror tools/triton_probe.py -- same skeleton, same stage flow,
same CLI (--gemm-shape / --iterations / --sweep / --dtypes), same output
format -- so the two probes' tables line up side by side on the same pod.
The rocBLAS baseline in both probes is torch.mm.

Stages, each independent, each with a printed verdict:

  1  import & versions (tilelang, torch-hip, device)
  2  target: arch detection (rocminfo first, torch fallback) -> a real TVM
     Target object (not a dict -- the DTK tilelang build calls target.kind)
  3  smoke kernel: an elementwise copy compiles, runs, and matches
  4  fp32 T.gemm correctness vs torch.mm (256^3)
  5  fp16 T.gemm correctness vs torch.mm (256^3)
  5b bf16 T.gemm correctness vs torch.mm (256^3)
  6  kernel-source census: matrix instructions in the generated source
     (TileLang's answer to triton_probe's amdgcn cache scan)
  7  T.gemm GEMM vs rocBLAS timing, per dtype lane: every selected dtype
     gets its own rocBLAS baseline (torch.mm) and tilelang timing (--dtypes
     selects, default fp16,fp32); --sweep walks the per-dtype tile configs and
     reports the champion.  No ieee retime here: TileLang has no tf32 knob
     to ride, T.gemm accumulates fp32 by construction in both lanes
  6b source re-census of the champions: the timing kernels are the ones
     that produced the TF numbers, and their lowering is what matters
  8  champion numerics on the timing shape, per dtype lane: the champion
     re-run against torch.mm with a NaN-filled output first -- parity
     means nothing for adoption if the number is wrong

Exit code 0 when stages 1-3 pass and at least one gemm lane checks out
(triton_probe can gate on its stage 4; the gfx936 DTK build rejects the
fp32 lane at compile time, so this probe gates on 1-3 plus either lane).
Stage 7 needs a shape; pass --gemm-shape MxNxK (default 2048x2048x2048).

Usage:
    python3 tools/tilelang_probe.py
    python3 tools/tilelang_probe.py --gemm-shape 144000x384x384 --iterations 10
    python3 tools/tilelang_probe.py --sweep
    python3 tools/tilelang_probe.py --dtypes fp16
    python3 tools/tilelang_probe.py --dump-source /tmp/tl

Pod notes (2026-12, gfx936 / DTK tilelang 0.1.9+das185): the fp32 lane
dies at compile time in the fork's GEMM_MLS arch whitelist (gfx938/
gfx92a/gfx946; gfx936 missing) -- the lane then records the failure and
the fp16 lane still runs.  gfx928 pods are not behind that gate.  Two
environment facts are baked into this file on purpose: the TVM target is
a real Target object, and this file does not use
`from __future__ import annotations` (see the comment below).
"""

# Do not add `from __future__ import annotations` here: TileLang's TVMScript
# parser resolves the kernel parameter annotations, and a postponed
# annotation string makes it reject `T.Tensor(...)` with
# "Forward references must evaluate to types".

import argparse
import os
import re
import subprocess
import sys

_VERDICTS: list[tuple[str, str]] = []


def verdict(stage: str, ok: bool, detail: str) -> None:
    _VERDICTS.append((stage, "pass" if ok else "fail"))
    print(f"[{stage}] {'PASS' if ok else 'FAIL'}: {detail}", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gemm-shape", default="2048x2048x2048",
                        help="MxNxK for the timing lanes (the rocBLAS-parity question)")
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--sweep", action="store_true",
                        help="walk the per-dtype tile configs in the timing lanes")
    parser.add_argument("--dtypes", default="fp16,fp32",
                        help="dtype lanes: fp16, bf16, fp32, or any combination "
                             "(default: fp16,fp32)")
    parser.add_argument("--arch", default="auto",
                        help="override the HIP arch, e.g. gfx936 (default: auto-detect)")
    parser.add_argument("--dump-source", metavar="DIR",
                        help="write the baseline/champion kernel source per lane "
                             "to DIR, with an instruction census")
    args = parser.parse_args(argv)

    # ---- stage 1: import & versions -----------------------------------------
    try:
        import torch
    except ImportError as error:
        verdict("1 import", False, f"no torch: {error}")
        return 1
    try:
        import tilelang
        import tilelang.language as T
        verdict("1 import", True,
                f"tilelang {getattr(tilelang, '__version__', 'unknown')}, "
                f"torch {torch.__version__}, hip {torch.version.hip}, "
                f"device {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'}")
    except ImportError as error:
        verdict("1 import", False,
                f"no tilelang ({error}); source /opt/dtk/env.sh and make it "
                f"importable (pip install -e ../tilelang or PYTHONPATH)")
        return 1

    if not torch.cuda.is_available():
        verdict("2 device", False, "no visible DCU")
        return 1

    # ---- stage 2: target ----------------------------------------------------
    def detect_arch():
        try:
            output = subprocess.check_output(
                ["rocminfo"], text=True, stderr=subprocess.DEVNULL, timeout=10)
            match = re.search(r"amdgcn-amd-amdhsa--(gfx[0-9a-zA-Z]+)", output)
            if match:
                return match.group(1)
            match = re.search(r"\b(gfx[0-9a-zA-Z]+)\b", output)
            if match:
                return match.group(1)
        except Exception:
            pass
        try:
            return str(torch.cuda.get_device_properties(0).gcnArchName).split(":")[0]
        except Exception:
            return None

    def make_target(arch):
        # A real TVM Target, not a dict: TileLang 0.1.9 on DTK calls
        # target.kind inside compile; newer releases normalize dicts.
        from tvm.target import Target

        if not arch:
            return Target("hip")
        attrs = {"kind": "hip", "mcpu": arch, "mtriple": "amdgcn-amd-amdhsa-hcc"}
        if arch.startswith("gfx9"):
            # CDNA wavefront is 64 lanes; without this the lowering may assume 32.
            attrs["thread_warp_size"] = 64
        try:
            return Target(attrs)
        except Exception:
            # Older TVM builds may not accept one of the optional attributes.
            return Target({"kind": "hip", "mcpu": arch})

    def brief(text, limit=240):
        line = " ".join(str(text).split())
        return line[:limit] + ("..." if len(line) > limit else "")

    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
    except Exception:
        pass
    arch = args.arch if args.arch not in (None, "", "auto") else detect_arch()
    target = make_target(arch)
    try:
        label = f"{target.kind.name}(mcpu={target.attrs.get('mcpu', arch)})"
    except Exception:
        label = str(target)
    verdict("2 target", True, f"{label} (rocminfo first, torch gcnArchName fallback)")

    lanes = [lane for lane in args.dtypes.replace(",", " ").split() if lane]
    if not lanes or any(lane not in ("fp16", "bf16", "fp32") for lane in lanes):
        verdict("2 target", False,
                f"bad --dtypes {args.dtypes!r}; expected fp16, bf16, fp32")
        return 1

    # ---- stage 3: smoke kernel ----------------------------------------------
    # The analog of triton_probe's vector add: compile and run the smallest
    # possible TileLang kernel, so "tilelang compiles at all" is separable
    # from "T.gemm lowers correctly".

    def build_copy(n, block):

        @T.prim_func
        def main(A: T.Tensor((n,), "float32"), B: T.Tensor((n,), "float32")):
            with T.Kernel(T.ceildiv(n, block), threads=128) as (bx):
                A_shared = T.alloc_shared((block,), "float32")
                T.copy(A[bx * block], A_shared)
                T.copy(A_shared, B[bx * block])

        return main

    ok = False
    try:
        n = 4096
        a = torch.randn(n, device="cuda")
        b = torch.empty_like(a)
        kernel = tilelang.compile(build_copy(n, 256), target=target)
        kernel(a, b)
        torch.cuda.synchronize()
        ok = bool(torch.equal(b, a))
        verdict("3 smoke", ok, "elementwise copy numerics")
    except Exception as error:
        verdict("3 smoke", False, f"{type(error).__name__}: {brief(error)}")
    if not ok:
        return 1

    # ---- kernel construction, shared by stages 4/5/7/8 -----------------------
    # The prim shape is pod-proven on gfx936 / DTK 0.1.9: three T.Tensor
    # parameters, C written in place, T.gemm on shared operands with an fp32
    # fragment accumulator.  Shapes need not divide evenly by the tile.

    def build_gemm(M, N, K, bm, bn, bk, stages, threads, dtype):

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

    # dtype lane -> (TileLang dtype, torch dtype name, rtol, atol)
    DTYPE_INFO = {
        "fp16": ("float16", "float16", 1e-2, 1e-2),
        "bf16": ("bfloat16", "bfloat16", 2e-2, 2e-2),
        "fp32": ("float32", "float32", 1e-3, 1e-3),
    }

    def run_gemm(m, n, k, lane, bm, bn, bk, stages, threads):
        """Compile one config, run it once, compare against torch.mm.

        The output is NaN-filled first: an un-written tile must not pass
        by matching a stale result from a previous configuration.
        Returns (ok, kernel, a, b, c, detail).
        """
        tl_dtype, torch_name, rtol, atol = DTYPE_INFO[lane]
        torch_dtype = getattr(torch, torch_name)
        torch.manual_seed(0)
        a = torch.randn(m, k, device="cuda", dtype=torch_dtype)
        b = torch.randn(k, n, device="cuda", dtype=torch_dtype)
        c = torch.empty(m, n, device="cuda", dtype=torch_dtype)
        kernel = tilelang.compile(
            build_gemm(m, n, k, bm, bn, bk, stages, threads, tl_dtype),
            target=target)
        c.fill_(float("nan"))
        kernel(a, b, c)
        torch.cuda.synchronize()
        if not bool(torch.isfinite(c).all()):
            return False, kernel, a, b, c, "non-finite output"
        ref = torch.mm(a, b)
        if bool(torch.allclose(c, ref, rtol=rtol, atol=atol)):
            return True, kernel, a, b, c, ""
        bad = int((~torch.isclose(c, ref, rtol=rtol, atol=atol)).sum())
        return False, kernel, a, b, c, f"{bad} mismatched elements"

    # ---- stages 4/5: T.gemm correctness, fp32 then fp16 (256^3) -------------
    # Separate try blocks on purpose: on the gfx936 DTK build the fp32 lane
    # dies at compile time (GEMM_MLS whitelist) and must not stop stage 5.
    stage_kernels = {}
    fp32_ok = False
    try:
        fp32_ok, kernel, _, _, _, detail = run_gemm(
            256, 256, 256, "fp32", 128, 64, 16, 3, 128)
        stage_kernels["fp32"] = kernel
        verdict("4 fp32 gemm", fp32_ok,
                "numerics match torch.mm" if fp32_ok else f"check failed: {detail}")
    except Exception as error:
        verdict("4 fp32 gemm", False, f"{type(error).__name__}: {brief(error)}")

    fp16_ok = False
    try:
        fp16_ok, kernel, _, _, _, detail = run_gemm(
            256, 256, 256, "fp16", 128, 128, 32, 3, 256)
        stage_kernels["fp16"] = kernel
        verdict("5 fp16 gemm", fp16_ok,
                "numerics match torch.mm" if fp16_ok else f"check failed: {detail}")
    except Exception as error:
        verdict("5 fp16 gemm", False, f"{type(error).__name__}: {brief(error)}")

    bf16_ok = False
    try:
        bf16_ok, kernel, _, _, _, detail = run_gemm(
            256, 256, 256, "bf16", 128, 128, 32, 3, 256)
        stage_kernels["bf16"] = kernel
        verdict("5b bf16 gemm", bf16_ok,
                "numerics match torch.mm" if bf16_ok else f"check failed: {detail}")
    except Exception as error:
        verdict("5b bf16 gemm", False, f"{type(error).__name__}: {brief(error)}")

    # ---- stage 6: kernel-source census ---------------------------------------
    # TileLang has no triton-style code cache to scan; the generated source
    # string carries the intrinsics, which answers the same "matrix or VALU"
    # question for the kernels the correctness stages just ran.

    def census_source(src):
        tokens = ("mfma", "v_mma", "du_mma", "wgmma", "v_fma", "ds_read")
        counts = {tok: src.count(tok) for tok in tokens}
        matrix = any(counts[tok] for tok in ("mfma", "v_mma", "du_mma", "wgmma"))
        census = " ".join(f"{tok} x{counts[tok]}" for tok in tokens if counts[tok])
        return census, matrix

    matrix_in_source = None
    try:
        parts = []
        for lane, kernel in stage_kernels.items():
            census, matrix = census_source(kernel.get_kernel_source())
            parts.append(f"{lane}: {census or 'no matched tokens'}"
                         + (" [matrix]" if matrix else " [no matrix instr]"))
            if matrix_in_source is None:
                matrix_in_source = matrix
        verdict("6 source", bool(parts), "; ".join(parts) or "no kernel to census")
    except Exception as error:
        verdict("6 source", False, f"{type(error).__name__}: {brief(error)}")

    # ---- stage 7: T.gemm GEMM vs rocBLAS, per dtype lane ---------------------
    # The mirror of triton_probe's stage 7: per lane a rocBLAS baseline
    # (torch.mm), one naive tilelang config, the ratio, then --sweep over
    # the config list.  A lane whose every config fails to compile records
    # the failure and does not stop the other lane.

    lane_tf = {}
    lane_state = {}
    try:
        parts = args.gemm_shape.lower().replace(",", "x").split("x")
        m, n, k = (int(part) for part in parts)
        flops = 2 * m * n * k

        # (block_M, block_N, block_K, num_stages, threads) per lane; [0] is
        # the naive baseline (the square config from the tilelang examples),
        # the rest walk smaller tiles and deeper pipelines.  fp16 halves the
        # bytes per element, so rows fp32 cannot stage still fit LDS in fp16.
        configs = {
            "fp16": [
                (128, 128, 32, 3, 256),
                (128, 64, 32, 3, 128),
                (64, 128, 32, 3, 128),
                (64, 64, 64, 2, 128),
                (64, 64, 32, 3, 128),
                (64, 64, 32, 2, 128),
            ],
            "bf16": [
                (128, 128, 32, 3, 256),
                (128, 64, 32, 3, 128),
                (64, 128, 32, 3, 128),
                (64, 64, 64, 2, 128),
                (64, 64, 32, 3, 128),
                (64, 64, 32, 2, 128),
            ],
            "fp32": [
                (128, 64, 16, 3, 128),
                (64, 128, 16, 3, 128),
                (64, 64, 16, 2, 128),
                (128, 128, 16, 2, 256),
            ],
        }
        # Champion fallback when --sweep is not given: fp16 is the measured
        # best on gfx936 (52.46 TF, 2026-12-01); fp32 is unmeasured (the DTK
        # build rejects the lane) and takes the analogous small tile.
        champion_fallback = {
            "fp16": (64, 64, 32, 2, 128),
            "bf16": (64, 64, 32, 2, 128),
            "fp32": (64, 64, 16, 2, 128),
        }

        for lane in lanes:
            tl_dtype, torch_name, rtol, atol = DTYPE_INFO[lane]
            torch_dtype = getattr(torch, torch_name)
            try:
                torch.manual_seed(0)
                a = torch.randn(m, k, device="cuda", dtype=torch_dtype)
                b = torch.randn(k, n, device="cuda", dtype=torch_dtype)
                c = torch.empty(m, n, device="cuda", dtype=torch_dtype)

                # rocBLAS baseline: torch.mm, the same number triton_probe times
                for _ in range(3):
                    torch.mm(a, b, out=c)
                torch.cuda.synchronize()
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(args.iterations):
                    torch.mm(a, b, out=c)
                end.record()
                end.synchronize()
                rocblas_ms = start.elapsed_time(end) / args.iterations
                rocblas_tf = flops / (rocblas_ms * 1e9)

                def time_config(cfg):
                    kernel = tilelang.compile(
                        build_gemm(m, n, k, *cfg, tl_dtype), target=target)
                    for _ in range(3):
                        kernel(a, b, c)
                    torch.cuda.synchronize()
                    start.record()
                    for _ in range(args.iterations):
                        kernel(a, b, c)
                    end.record()
                    end.synchronize()
                    return start.elapsed_time(end) / args.iterations

                print(f"\n[7 timing {lane}] {m}x{n}x{k}, {args.iterations} iterations")
                print(f"  rocBLAS  {rocblas_ms:9.3f} ms  {rocblas_tf:8.2f} TFLOP/s")

                baseline_cfg = configs[lane][0]
                tl_ms = time_config(baseline_cfg)
                tl_tf = flops / (tl_ms * 1e9)
                lane_tf[lane] = tl_tf
                print(f"  tilelang {tl_ms:9.3f} ms  {tl_tf:8.2f} TFLOP/s"
                      f"  ratio {rocblas_ms / tl_ms:6.3f}x")
                verdict(f"7 timing {lane}", True,
                        f"tilelang {tl_tf:.2f} TF vs rocBLAS {rocblas_tf:.2f} TF")

                rows = []
                if args.sweep:
                    print(f"\n[7 sweep {lane}] {m}x{n}x{k}")
                    for cfg in configs[lane]:
                        try:
                            ms = time_config(cfg)
                        except Exception as error:
                            bm, bn, bk, stages, threads = cfg
                            print(f"  {bm}x{bn}x{bk} s{stages} t{threads} failed: "
                                  f"{type(error).__name__} {brief(error, 120)}")
                            continue
                        rows.append((flops / (ms * 1e9), ms, cfg))
                    for tf, ms, cfg in sorted(rows, key=lambda r: r[0], reverse=True):
                        bm, bn, bk, stages, threads = cfg
                        print(f"  {bm:3d}x{bn:3d}x{bk:2d} s{stages} t{threads:3d}: "
                              f"{ms:8.3f} ms  {tf:7.2f} TF  "
                              f"{rocblas_ms / ms:6.3f}x rocBLAS")
                    if rows:
                        best = max(rows, key=lambda r: r[0])
                        bm, bn, bk, stages, threads = best[2]
                        print(f"  best {bm}x{bn}x{bk} s{stages} t{threads}: "
                              f"{best[0]:.2f} TF ({rocblas_ms / best[1]:.3f}x "
                              f"rocBLAS; baseline was {tl_tf:.2f} TF)")

                # Champion, per lane: the sweep winner, else the recorded
                # fallback.  Stages 6b and 8 validate what we would adopt.
                champion = (max(rows, key=lambda r: r[0])[2] if rows
                            else champion_fallback[lane])
                lane_state[lane] = {"a": a, "b": b, "c": c, "champion": champion}

                if args.dump_source:
                    os.makedirs(args.dump_source, exist_ok=True)
                    for tag, cfg in (("baseline", baseline_cfg), ("champion", champion)):
                        try:
                            kernel = tilelang.compile(
                                build_gemm(m, n, k, *cfg, tl_dtype), target=target)
                            src = kernel.get_kernel_source()
                        except Exception as error:
                            print(f"  source dump {tag} {lane} failed: "
                                  f"{type(error).__name__}: {brief(error, 120)}")
                            continue
                        path = os.path.join(args.dump_source, f"{tag}.{lane}.hip")
                        with open(path, "w") as handle:
                            handle.write(src)
                        census, _ = census_source(src)
                        print(f"  {tag} {lane} source census: "
                              f"{census or 'no matched tokens'}")
            except Exception as error:
                verdict(f"7 timing {lane}", False, f"{type(error).__name__}: {brief(error)}")
    except Exception as error:
        verdict("7 timing", False, f"{type(error).__name__}: {error}")

    # ---- stage 6b: champion source re-census ---------------------------------
    # Stage 6 censused the small correctness kernels; the timing kernels
    # (the ones that produced the TF numbers) are what actually matters --
    # re-census each lane's champion source.

    try:
        parts = []
        for lane, state in lane_state.items():
            kernel = tilelang.compile(
                build_gemm(m, n, k, *state["champion"], DTYPE_INFO[lane][0]),
                target=target)
            census, matrix = census_source(kernel.get_kernel_source())
            parts.append(f"{lane}: {census or 'no matched tokens'}"
                         + (" [matrix]" if matrix else " [no matrix instr]"))
        verdict("6b source-timing", bool(parts),
                "; ".join(parts) or "no timing kernel compiled")
    except Exception as error:
        verdict("6b source-timing", False, f"{type(error).__name__}: {brief(error)}")

    # ---- stage 8: champion numerics on the timing shape, per lane -----------
    # The adoption question: the champion (swept or fallback) must stay
    # inside the dtype's gate on the real shape.  NaN-filled output first,
    # so an un-written tile cannot pass by luck.

    for lane, state in lane_state.items():
        a, b, c, champion = state["a"], state["b"], state["c"], state["champion"]
        tol = {"fp16": 1e-2, "bf16": 2e-2, "fp32": 1e-3}[lane]
        try:
            kernel = tilelang.compile(
                build_gemm(m, n, k, *champion, DTYPE_INFO[lane][0]), target=target)
            ref = torch.mm(a, b)
            c.fill_(float("nan"))
            kernel(a, b, c)
            torch.cuda.synchronize()
            err = ((c.float() - ref.float()).abs()
                   / ref.float().abs().clamp_min(1.0)).max().item()
            verdict(f"8 numerics {lane}", err < tol,
                    f"max scaled err {err:.2e} vs torch.mm on {m}x{n}x{k}")
        except Exception as error:
            verdict(f"8 numerics {lane}", False,
                    f"{type(error).__name__}: {brief(error)}")

    print("\nverdict:")
    for stage, status in _VERDICTS:
        print(f"  {stage:12s} {status}")
    core_ok = all(status == "pass" for stage, status in _VERDICTS[:3])
    print(f"\ntilelang usable for T.gemm on this DCU: "
          f"{'yes' if fp32_ok or fp16_ok or bf16_ok else 'no'}"
          f" (fp32 {fp32_ok}, fp16 {fp16_ok}, bf16 {bf16_ok}, "
          f"matrix-instr in source {matrix_in_source})")
    for lane, tf in lane_tf.items():
        print(f"tilelang {lane} gemm {tf:.2f} TF "
              f"(see [7 timing {lane}] for the rocBLAS ratio)")
    return 0 if core_ok and (fp32_ok or fp16_ok or bf16_ok) else 1


if __name__ == "__main__":
    sys.exit(main())
