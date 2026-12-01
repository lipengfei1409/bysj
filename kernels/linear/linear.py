"""Device-side Triton linear kernel for supported DCUs: y = x @ W.T (+ bias).

This is the Triton counterpart of the C++ kernel sources under
``kernels/<name>/<name>.cpp``: ``python/kernels/linear.py`` owns validation and
the DCU guard and loads this implementation from here.  setup.py's kernel
discovery only counts directories holding ``<name>.cpp``, so this directory
stays out of the ``kernels._C`` extension build.

The GEMM body is tools/triton_probe.py's DTK-proven ``tl.dot`` kernel (the
pod-measured lowering to ``v_mmac_16x16x8_f32`` matrix instructions), with two
additions: the weight is read as ``W.T`` through strides -- no transpose copy
-- and the bias is fused into the epilogue.  The tile config is the recorded
champion (64x64x32, 4 warps, 2 pipeline stages, GROUP_M=2 rasterization:
31.13 TF on 2048^3 = 1.021x rocBLAS and 31.06 TF on the model's
144000x384x384 shape = 1.024x, measured on the gfx928 pod, docs/gemm.md;
gfx936 re-anchor pending).  Shapes that divide by the tile take the EVEN
specialization (no boundary-mask VALU); the rest take the masked variant.
Accumulation is FP32 in ``tl.dot``; the DTK stack has no tf32 lowering path
(docs/gemm.md: ieee and default dot agree to the bit), so the kernel is
strict-FP32 by construction.
"""

# Do not add `from __future__ import annotations` here: @triton.jit inspects
# the parameter annotations at runtime to pick out tl.constexpr parameters,
# and a postponed annotation string defeats that check.

import torch

try:  # Triton is a DCU-runtime dependency; keep this module importable without it.
    import triton
    import triton.language as tl

    @triton.jit
    def _linear_kernel(
        x_ptr, w_ptr, b_ptr, y_ptr,
        M, N, K,
        sxm, sxk, swn, swk, sym, syn,
        HAS_BIAS: tl.constexpr,
        EVEN: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        GROUP_M: tl.constexpr,
    ):
        # 1-D launch with grouped rasterization (triton_probe's GROUP_M trick):
        # a group runs GROUP_M m-tiles across all n-tiles, so the concurrent
        # CTAs share W panels in L2 instead of one wave sweeping one n strip.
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
                a = tl.load(x_ptr + rm[:, None] * sxm + (k + rk)[None, :] * sxk)
                b = tl.load(w_ptr + (k + rk)[:, None] * swk + rn[None, :] * swn)
            else:
                a = tl.load(
                    x_ptr + rm[:, None] * sxm + (k + rk)[None, :] * sxk,
                    mask=(rm[:, None] < M) & ((k + rk)[None, :] < K),
                    other=0.0,
                )
                # tile[k, n] reads W[n, k]: the weight is consumed as W.T
                # through strides, with no transpose copy.
                b = tl.load(
                    w_ptr + (k + rk)[:, None] * swk + rn[None, :] * swn,
                    mask=((k + rk)[:, None] < K) & (rn[None, :] < N),
                    other=0.0,
                )
            acc += tl.dot(a, b)
        if HAS_BIAS:
            if EVEN:
                bias = tl.load(b_ptr + rn)
            else:
                bias = tl.load(b_ptr + rn, mask=rn < N, other=0.0)
            acc += bias[None, :]
        if EVEN:
            tl.store(y_ptr + rm[:, None] * sym + rn[None, :] * syn, acc)
        else:
            tl.store(
                y_ptr + rm[:, None] * sym + rn[None, :] * syn,
                acc,
                mask=(rm[:, None] < M) & (rn[None, :] < N),
            )

    _TRITON_ERROR = None
except Exception as _error:  # pragma: no cover - CPU host without a DTK triton
    triton = None
    _TRITON_ERROR = _error


#: The recorded champion tile from docs/gemm.md (gfx928 pod): 64x64x32,
#: 4 warps, 2 pipeline stages, GROUP_M=2 rasterization.
_BM, _BN, _BK = 64, 64, 32
_NUM_WARPS, _NUM_STAGES, _GROUP_M = 4, 2, 2


def launch_linear(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
    """Allocate ``y``, launch the kernel, return it.

    The caller (python/kernels/linear.py) has validated the contract and
    guarded the DCU; this function is the device side only.
    """
    if _TRITON_ERROR is not None:
        raise RuntimeError(
            f"the Triton linear kernel needs a usable triton build: {_TRITON_ERROR!r}"
        )
    m, k = x.shape
    n = weight.shape[0]
    y = torch.empty((m, n), device=x.device, dtype=x.dtype)
    even = m % _BM == 0 and n % _BN == 0 and k % _BK == 0
    grid = (triton.cdiv(m, _BM) * triton.cdiv(n, _BN),)
    # b_ptr is never read when HAS_BIAS is False; pass x as the placeholder.
    _linear_kernel[grid](
        x, weight, bias if bias is not None else x, y,
        m, n, k,
        x.stride(0), x.stride(1),
        weight.stride(0), weight.stride(1),
        y.stride(0), y.stride(1),
        HAS_BIAS=bias is not None,
        EVEN=even,
        BM=_BM, BN=_BN, BK=_BK, GROUP_M=_GROUP_M,
        num_warps=_NUM_WARPS, num_stages=_NUM_STAGES,
    )
    return y


__all__ = ["launch_linear"]
