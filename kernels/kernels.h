// The torch bindings for the kernels under `kernels/`.
//
// `csrc/bindings_dmk.cpp` includes this header, which is what compiles the definitions
// into the extension; there is no kernel source under `csrc/` any more.  A second
// kernel adds its adapter here (or its own header, included from here).
//
// The dense GEMM `d = a @ b + c` is the only one today: `kernels/gemm/gemm.cuh` holds
// the body and the `gemm::launch` host function (which also drives the standalone bench
// in that directory), `gemm_kernel.cpp` is the one __global__.  The adapter below is
// just the torch side: validate the tensors, convert them to `gemm::DenseGemm`, then
// call `gemm::launch`.
#pragma once

#include "../csrc/checks.h"
#include "../csrc/ops.h"
#include "../csrc/ops/tensor.h"

#include "gemm/gemm.cuh"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <cstdint>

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

}  // namespace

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
    gemm::launch(g, at::cuda::getCurrentCUDAStream());
    launch_check();
    return d;
}
#endif  // __HIP_DEVICE_COMPILE__
