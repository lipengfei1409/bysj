#!/usr/bin/env python3
"""Probe TileLang's T.gemm on the DCU, fp16 and fp32 lanes, against rocBLAS.

Written to mirror tools/triton_probe.py: same stage flow, same CLI
(--gemm-shape / --iterations / --sweep / --dtypes), same output format, so
the two probes' tables line up side by side on the same pod.  The rocBLAS
baseline in both probes is torch.mm.

Stages, each independent, each with a printed verdict:

  1  import & versions (tilelang, torch-hip, device)
  2  target: arch detection (rocminfo first, torch fallback) -> TVM Target
  3  smoke kernel: an elementwise copy compiles, runs, and matches
  4  fp16 T.gemm correctness vs torch.mm (256^3)
  5  fp32 T.gemm correctness vs torch.mm (256^3)
  6  kernel-source census: matrix instructions in the generated source
     (TileLang's answer to triton_probe's amdgcn ISA scan)
  7  T.gemm GEMM vs rocBLAS timing, per dtype lane: rocBLAS baseline,
     tilelang baseline config, ratio; --sweep walks the per-dtype config
     list and reports the champion.  There is no ieee retime lane:
     TileLang has no tf32 knob to ride, T.gemm accumulates fp32 by
     construction in both lanes.
  8  champion numerics on the timing shape, per lane (NaN-filled output,
     checked against torch.mm) -- a fast config that gets the number
     wrong is not a win.

Exit code 0 when stages 1-3 pass and at least one gemm lane checks out.
Stage 7 needs a shape; pass --gemm-shape MxNxK (default 2048x2048x2048).

Usage:
    python3 tools/compare_tilelang_gemm.py
    python3 tools/compare_tilelang_gemm.py --gemm-shape 144000x384x384 --iterations 10
    python3 tools/compare_tilelang_gemm.py --sweep
    python3 tools/compare_tilelang_gemm.py --dtypes fp16
    python3 tools/compare_tilelang_gemm.py --dump-source /tmp/tl

Pod notes (2026-12, gfx936 / DTK tilelang 0.1.9+das185): the fp32 lane dies
at compile time in the fork's GEMM_MLS arch whitelist (gfx938/gfx92a/gfx946;
gfx936 missing) -- the lane then records compile-fail and the fp16 lane
still runs.  gfx928 pods are not behind that gate.  Two environment facts
baked into this file: the TVM target must be a real Target object (not a
dict), and this file must not use `from __future__ import annotations`
(see the comment below).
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

try:
    import torch
    import tilelang
    import tilelang.language as T
except Exception as _error:  # pragma: no cover - environment error
    _IMPORT_ERROR = _error
else:
    _IMPORT_ERROR = None

_VERDICTS: list = []


def verdict(stage, ok, detail):
    _VERDICTS.append((stage, "pass" if ok else "fail"))
    print(f"[{stage}] {'PASS' if ok else 'FAIL'}: {detail}", flush=True)


# ---------------------------------------------------------------------------
# dtype and config tables
# ---------------------------------------------------------------------------

DTYPE_INFO = {
    # name: (TileLang dtype, torch dtype name, rtol, atol)
    "fp16": ("float16", "float16", 1e-2, 1e-2),
    "fp32": ("float32", "float32", 1e-3, 1e-3),
}

# (block_M, block_N, block_K, num_stages, threads) per dtype lane.  The
# list is ordered so [0] is the naive baseline (the square config from the
# tilelang examples) and the rest walk smaller tiles / deeper pipelines;
# --sweep times the whole list, otherwise only the baseline runs.
DEFAULT_CONFIGS = {
    "fp16": [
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

# Champion fallback when --sweep is not given: fp16 is the measured best on
# gfx936 (52.46 TF on the pod, 2026-12-01); fp32 is unmeasured (the DTK
# build rejects the lane) and takes the analogous small tile.
CHAMPION_FALLBACK = {
    "fp16": (64, 64, 32, 2, 128),
    "fp32": (64, 64, 16, 2, 128),
}


def config_label(cfg) -> str:
    bm, bn, bk, stages, threads = cfg
    return f"{bm}x{bn}x{bk} s{stages} t{threads}"


def config_problem(cfg, dtype: str):
    """Return a short reason to skip this config, or None if it is plausible."""
    bm, bn, bk, stages, threads = cfg
    if threads <= 0 or threads % 64:
        return "threads must be a positive multiple of 64 (CDNA wavefront)"
    if stages < 1:
        return "stages must be >= 1"
    if bm % 16 or bn % 16:
        return "block M/N must be multiples of 16 (MFMA tile)"
    k_multiple = 16 if dtype in ("fp16", "bf16") else 4
    if bk % k_multiple:
        return f"block K must be a multiple of {k_multiple} for {dtype}"

    elem_bytes = 4 if dtype == "fp32" else 2
    lds_bytes = (bm * bk + bk * bn) * elem_bytes * stages
    if lds_bytes > 60 * 1024:
        return f"LDS estimate {lds_bytes / 1024:.1f} KiB exceeds 60 KiB"

    accum_per_thread = bm * bn / threads
    if accum_per_thread > 128:
        return f"{accum_per_thread:.0f} accumulators/thread is too high"
    return None


# ---------------------------------------------------------------------------
# device / target discovery
# ---------------------------------------------------------------------------

def detect_arch():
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


def make_target(arch):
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


def brief(text, limit: int = 240) -> str:
    line = " ".join(str(text).split())
    return line[:limit] + ("..." if len(line) > limit else "")


# ---------------------------------------------------------------------------
# kernel construction (the prim shapes are pod-proven on gfx936 / DTK 0.1.9)
# ---------------------------------------------------------------------------

def build_gemm_prim(M: int, N: int, K: int, cfg, dtype: str):
    bm, bn, bk = cfg[0], cfg[1], cfg[2]
    stages, threads = cfg[3], cfg[4]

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


def build_copy_prim(n: int, block: int):
    """The smoke kernel: a plain elementwise copy, no T.gemm at all."""

    @T.prim_func
    def main(A: T.Tensor((n,), "float32"), B: T.Tensor((n,), "float32")):
        with T.Kernel(T.ceildiv(n, block), threads=128) as (bx):
            A_shared = T.alloc_shared((block,), "float32")
            T.copy(A[bx * block], A_shared)
            T.copy(A_shared, B[bx * block])

    return main


# ---------------------------------------------------------------------------
# correctness check (NaN-fill first: an un-written output element must not
# silently pass by matching a stale result from the previous configuration)
# ---------------------------------------------------------------------------

def check_kernel(kernel, a, b, c, ref, rtol, atol):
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


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gemm-shape", default="2048x2048x2048",
                        help="MxNxK for the timing lanes (the rocBLAS-parity question)")
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--sweep", action="store_true",
                        help="walk the per-dtype tile configs in the timing lanes")
    parser.add_argument("--dtypes", default="fp16,fp32",
                        help="dtype lanes: fp16, fp32, or both (default: fp16,fp32)")
    parser.add_argument("--arch", default="auto",
                        help="override the HIP arch, e.g. gfx936 (default: auto-detect)")
    parser.add_argument("--dump-source", metavar="DIR",
                        help="write the baseline/champion kernel source per lane "
                             "to DIR, with an instruction census")
    args = parser.parse_args(argv)

    # ---- stage 1: import & versions ----------------------------------------
    if _IMPORT_ERROR is not None:
        verdict("1 import", False,
                f"{brief(_IMPORT_ERROR)}; source /opt/dtk/env.sh and make tilelang "
                f"importable (pip install -e ../tilelang or PYTHONPATH)")
        return 1
    verdict("1 import", True,
            f"tilelang {getattr(tilelang, '__version__', 'unknown')}, "
            f"torch {torch.__version__}, hip {torch.version.hip}, "
            f"device {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'}")

    if not torch.cuda.is_available():
        verdict("2 device", False, "no visible DCU")
        return 1

    # ---- stage 2: target ----------------------------------------------------
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
    except Exception:
        pass
    arch = args.arch if args.arch not in (None, "", "auto") else detect_arch()
    target = make_target(arch)
    verdict("2 target", True,
            f"{target_label(target)} (rocminfo first, torch gcnArchName fallback)")

    lanes = [lane for lane in args.dtypes.replace(",", " ").split() if lane]
    for lane in lanes:
        if lane not in DTYPE_INFO:
            verdict("2 target", False, f"unknown dtype lane {lane!r}; choose fp16/fp32")
            return 1
    if not lanes:
        verdict("2 target", False, "no dtype lane selected")
        return 1

    # ---- stage 3: smoke kernel ---------------------------------------------
    ok = False
    try:
        n = 4096
        a = torch.randn(n, device="cuda")
        b = torch.empty_like(a)
        kernel = tilelang.compile(build_copy_prim(n, 256), target=target)
        kernel(a, b)
        torch.cuda.synchronize()
        ok = bool(torch.equal(b, a))
        verdict("3 smoke", ok, "elementwise copy numerics")
    except Exception as error:
        verdict("3 smoke", False, f"{type(error).__name__}: {brief(error)}")
    if not ok:
        return 1

    # ---- stages 4/5: T.gemm correctness per dtype, 256^3 --------------------
    m0 = n0 = k0 = 256
    gemm_ok = {}
    lane_kernels = {}
    stage_no = {"fp16": "4", "fp32": "5"}
    for lane in lanes:
        tl_dtype, torch_name, rtol, atol = DTYPE_INFO[lane]
        torch_dtype = getattr(torch, torch_name)
        try:
            torch.manual_seed(0)
            a = torch.randn(m0, k0, device="cuda", dtype=torch_dtype)
            b = torch.randn(k0, n0, device="cuda", dtype=torch_dtype)
            c = torch.empty(m0, n0, device="cuda", dtype=torch_dtype)
            ref = torch.mm(a, b)
            cfg = DEFAULT_CONFIGS[lane][0]
            kernel = tilelang.compile(
                build_gemm_prim(m0, n0, k0, cfg, tl_dtype), target=target)
            okc, _, _, detail = check_kernel(kernel, a, b, c, ref, rtol, atol)
            gemm_ok[lane] = okc
            lane_kernels[lane] = kernel
            verdict(f"{stage_no[lane]} {lane} gemm", okc,
                    "numerics match torch.mm" if okc else f"check failed: {detail}")
        except Exception as error:
            gemm_ok[lane] = False
            verdict(f"{stage_no[lane]} {lane} gemm", False,
                    f"{type(error).__name__}: {brief(error)}")

    # ---- stage 6: kernel-source census --------------------------------------
    # TileLang has no triton-style code cache to scan; the generated source
    # string carries the intrinsics, which answers the same "matrix or VALU"
    # question for the kernels the correctness stage just ran.
    matrix_in_source = None
    try:
        census_lane = next((lane for lane in lanes if lane in lane_kernels), None)
        kernel = lane_kernels[census_lane]
        src = kernel.get_kernel_source()
        tokens = ("mfma", "v_mma", "du_mma", "wgmma", "v_fma", "ds_read")
        counts = {tok: src.count(tok) for tok in tokens}
        matrix_in_source = any(counts[tok] for tok in ("mfma", "v_mma", "du_mma", "wgmma"))
        census = " ".join(f"{tok} x{counts[tok]}" for tok in tokens if counts[tok])
        verdict("6 source", True,
                f"generated source ({census_lane}): {census or 'no matched tokens'}"
                + ("  -> T.gemm lowers to matrix instructions" if matrix_in_source
                   else "  -> no matrix instruction in the generated source"))
    except Exception as error:
        verdict("6 source", False, f"{type(error).__name__}: {brief(error)}")

    # ---- stage 7: T.gemm vs rocBLAS, per dtype lane --------------------------
    # Mirror of triton_probe's stage 7: per lane a rocBLAS baseline (torch.mm),
    # one naive tilelang config, the ratio, then --sweep over the config list.
    # A lane whose every config fails to compile (the DTK fp32 whitelist on
    # gfx936) records the failure and does not stop the other lane.
    lane_tf = {}
    lane_state = {}
    try:
        parts = args.gemm_shape.lower().replace(",", "x").split("x")
        m, n, k = (int(part) for part in parts)
        flops = 2 * m * n * k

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
                        build_gemm_prim(m, n, k, cfg, tl_dtype), target=target)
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

                baseline_cfg = DEFAULT_CONFIGS[lane][0]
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
                    for cfg in DEFAULT_CONFIGS[lane]:
                        problem = config_problem(cfg, lane)
                        if problem:
                            print(f"  {config_label(cfg):24s} skip: {problem}")
                            continue
                        try:
                            ms = time_config(cfg)
                        except Exception as error:
                            print(f"  {config_label(cfg):24s} failed: "
                                  f"{type(error).__name__} {brief(error, 120)}")
                            continue
                        rows.append((flops / (ms * 1e9), ms, cfg))
                    for tf, ms, cfg in sorted(rows, key=lambda r: r[0], reverse=True):
                        print(f"  {config_label(cfg):24s} {ms:9.3f} ms  {tf:7.2f} TF"
                              f"  {rocblas_ms / ms:6.3f}x rocBLAS")
                    if rows:
                        best = max(rows, key=lambda r: r[0])
                        print(f"  best {config_label(best[2])}: {best[0]:.2f} TF "
                              f"({rocblas_ms / best[1]:.3f}x rocBLAS; "
                              f"baseline was {tl_tf:.2f} TF)")

                # Champion, per lane: the sweep winner, else the recorded
                # fallback.  Stage 8 validates what we would actually adopt.
                champion = max(rows, key=lambda r: r[0])[2] if rows else CHAMPION_FALLBACK[lane]
                lane_state[lane] = {"a": a, "b": b, "c": c, "champion": champion}

                if args.dump_source:
                    os.makedirs(args.dump_source, exist_ok=True)
                    for tag, cfg in (("baseline", baseline_cfg), ("champion", champion)):
                        try:
                            kernel = tilelang.compile(
                                build_gemm_prim(m, n, k, cfg, tl_dtype), target=target)
                            src = kernel.get_kernel_source()
                        except Exception as error:
                            print(f"  source dump {tag} {lane} failed: "
                                  f"{type(error).__name__}: {brief(error, 120)}")
                            continue
                        path = os.path.join(args.dump_source, f"{tag}.{lane}.hip")
                        with open(path, "w") as handle:
                            handle.write(src)
                        tokens = ("mfma", "v_mma", "du_mma", "wgmma", "v_fma", "ds_read")
                        counts = {tok: src.count(tok) for tok in tokens}
                        census = " ".join(f"{tok}={counts[tok]}"
                                          for tok in tokens if counts[tok])
                        print(f"  {tag} {lane} source census: "
                              f"{census or 'no matched tokens'}")
            except Exception as error:
                verdict(f"7 timing {lane}", False, f"{type(error).__name__}: {brief(error)}")
    except Exception as error:
        verdict("7 timing", False, f"{type(error).__name__}: {error}")

    # ---- stage 8: champion numerics on the timing shape, per lane ----------
    # The adoption question: the champion (swept or fallback) must stay
    # inside the dtype's gate on the real shape.  A NaN-filled output first,
    # so an un-written tile cannot pass by luck.
    for lane, state in lane_state.items():
        tl_dtype, torch_name, rtol, atol = DTYPE_INFO[lane]
        a, b, c, champion = state["a"], state["b"], state["c"], state["champion"]
        try:
            ref = torch.mm(a, b)
            kernel = tilelang.compile(
                build_gemm_prim(m, n, k, champion, tl_dtype), target=target)
            okc, max_abs, max_rel, detail = check_kernel(
                kernel, a, b, c, ref, rtol, atol)
            verdict(f"8 numerics {lane}", okc,
                    (f"max abs {max_abs:.2e}, max rel {max_rel:.2e} vs torch.mm"
                     if okc else f"check failed: {detail}"))
        except Exception as error:
            verdict(f"8 numerics {lane}", False,
                    f"{type(error).__name__}: {brief(error)}")

    # ---- verdict summary ----------------------------------------------------
    print("\nverdict:")
    for stage, status in _VERDICTS:
        print(f"  {stage:12s} {status}")

    def lane_txt(lane):
        if lane not in lanes:
            return "not run"
        return "pass" if gemm_ok.get(lane) else "fail"

    any_lane = any(gemm_ok.values())
    print(f"\ntilelang usable for T.gemm on this DCU: {'yes' if any_lane else 'no'}"
          f" (fp16 {lane_txt('fp16')}, fp32 {lane_txt('fp32')},"
          f" matrix-instr in source {matrix_in_source})")
    for lane, tf in lane_tf.items():
        print(f"tilelang {lane} gemm {tf:.2f} TF "
              f"(see [7 timing {lane}] for the rocBLAS ratio)")
    core_ok = all(status == "pass" for stage, status in _VERDICTS[:3])
    return 0 if core_ok and any_lane else 1


if __name__ == "__main__":
    sys.exit(main())
