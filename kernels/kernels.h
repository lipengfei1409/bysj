// The torch bindings for the kernels under `kernels/`.
//
// `csrc/bindings_dmk.cpp` includes this header, which is what compiles the definitions
// into the extension; there is no kernel source under `csrc/` any more.  A second
// kernel adds its adapter here (or its own header, included from here).
//
// The dense GEMM `d = a @ b + c` is the only one today: `kernels/gemm/` holds its body
// (`gemm.cuh` types, `gemm_kernel.cpp` the one __global__), which needs neither torch
// nor the ops headers, so that directory also builds standalone with its own Makefile.
// The adapter below is the torch side -- validate the tensors, convert them to
// `gemm::DenseGemm`, launch.
#pragma once

#include "../csrc/checks.h"
#include "../csrc/ops.h"
#include "../csrc/ops/tensor.h"

#include "gemm/gemm.cuh"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>

#ifndef __HIP_DEVICE_COMPILE__
namespace {

//: The kernel takes plain row-major views.  `from_torch` is kept because it validates the
//: tensor (defined, DCU, strided, rank, dtype) and hands back the same row stride the
//: extension has always passed, so the two paths agree on a non-contiguous tensor.
gemm::DenseGemm kernel_view(Tensor a, Tensor b, Tensor c, Tensor d) {
    ops::tensor::Tensor<const float, 2, ops::tensor::MemorySpace::HBM> ta;
    ops::tensor::Tensor<const float, 2, ops::tensor::MemorySpace::HBM> tb;
    ops::tensor::Tensor<const float, 2, ops::tensor::MemorySpace::HBM> tc;
    ops::tensor::Tensor<float, 2, ops::tensor::MemorySpace::HBM> td;
    ops::tensor::from_torch(a, ta);
    ops::tensor::from_torch(b, tb);
    ops::tensor::from_torch(c, tc);
    ops::tensor::from_torch(d, td);
    return gemm::DenseGemm{ta.data,           ta.layout.strides[0],
                           tb.data,           tb.layout.strides[0],
                           tc.data,           tc.layout.strides[0],
                           td.data,           td.layout.strides[0],
                           ta.shape.dims[0],  tb.shape.dims[1], ta.shape.dims[1]};
}

//: A tile geometry and the kernel that runs it.
struct Variant {
    int mt;
    int nt;
    int kt;
    void (*launch)(gemm::DenseGemm);
};

const Variant kVariants[] = {
    {128, 64, 8, &gemm::dense_kernel_128x64},
};

int device_cus() {
    int cus = 0;
    int device = 0;
    if (hipGetDevice(&device) == hipSuccess) {
        hipDeviceProp_t properties{};
        if (hipGetDeviceProperties(&properties, device) == hipSuccess)
            cus = properties.multiProcessorCount;
    }
    return cus;
}

//: Pick the tile from the shape alone: the first geometry whose grid fills the device,
//: descending arithmetic intensity; a shape too small for any of them takes the geometry
//: with the most blocks.  No names, no environment override -- the dimensions are the input.
const Variant& choose_variant(int64_t m, int64_t n) {
    const auto blocks = [&](const Variant& variant) {
        return ((m + variant.mt - 1) / variant.mt) * ((n + variant.nt - 1) / variant.nt);
    };
    const int cus = device_cus();
    if (cus > 0) {
        for (const Variant& variant : kVariants) {
            if (blocks(variant) >= cus) return variant;
        }
    }
    const Variant* best = &kVariants[0];
    for (const Variant& variant : kVariants) {
        if (blocks(variant) > blocks(*best)) best = &variant;
    }
    return *best;
}

}  // namespace

//: One launch: the grid was chosen from the shape, the block size is fixed, and the
//: stream is the ambient CUDA stream.  A macro rather than a helper because the launch
//: target is a kernel symbol (or a pointer to one) and `<<<...>>>` takes no ordinary
//: function argument.
#define DENSE_GEMM_LAUNCH(KERNEL, GRID, G)                               \
    (KERNEL)<<<(GRID), gemm::kThreads, 0,                                \
               at::cuda::getCurrentCUDAStream()>>>(G)

Tensor gemm_dense_hip(Tensor a, Tensor b, Tensor c, Tensor d) {
    f32(a);
    f32(b);
    f32(c);
    f32(d);
    TORCH_CHECK(a.dim() == 2 && b.dim() == 2, "matrices must be 2-D");
    TORCH_CHECK(a.size(1) == b.size(0),
                "expected A (M,K) and B (K,N); got K = ", a.size(1), " and ",
                b.size(0));
    const int64_t m = a.size(0);
    const int64_t n = b.size(1);
    TORCH_CHECK(m > 0 && n > 0 && a.size(1) > 0,
                "the dense GEMM operands are not consistent");
    TORCH_CHECK(c.size(0) == m && c.size(1) == n,
                "expected C (M,N) to match A and B");
    TORCH_CHECK(d.size(0) == m && d.size(1) == n,
                "expected D (M,N) to match A and B");
    same_device(a, {b, c, d});

    const at::cuda::OptionalCUDAGuard guard(a.device());
    const gemm::DenseGemm g = kernel_view(a, b, c, d);

    const Variant* variant = choose_variant(m, n);
    const dim3 grid(static_cast<unsigned>((n + variant->nt - 1) / variant->nt),
                    static_cast<unsigned>((m + variant->mt - 1) / variant->mt));

    // `DPA4_DEBUG_GEMM=1` prints what decides occupancy for this kernel -- the facts a
    // profiler would show first, available without one.
    if (std::getenv("DPA4_DEBUG_GEMM") != nullptr) {
        hipFuncAttributes attributes{};
        if (hipFuncGetAttributes(&attributes,
                                 reinterpret_cast<const void*>(variant->launch)) ==
            hipSuccess) {
            std::printf(
                "dense gemm: tile=%dx%dx%d regs=%d static_lds=%zu B threads=%d "
                "grid=(%u,%u)\n",
                variant->mt, variant->nt, variant->kt, attributes.numRegs,
                static_cast<size_t>(attributes.sharedSizeBytes), gemm::kThreads,
                grid.x, grid.y);
            std::fflush(stdout);
        }
    }

    DENSE_GEMM_LAUNCH(variant->launch, grid, g);
    launch_check();
    return d;
}

#undef DENSE_GEMM_LAUNCH
#endif  // __HIP_DEVICE_COMPILE__
