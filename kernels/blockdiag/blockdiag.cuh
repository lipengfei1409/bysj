// A standalone block-diagonal mixing GEMM for the DCU (gfx928): the device kernels and
// plain-pointer launch functions, with no torch.  The torch binding lives in
// `kernels/kernels.h`.
//
// The operator contracts an activation `x` of shape `(E, ROW)` with a weight that is
// block diagonal over the `|m|` groups:
//
//   out[e, off_b + o] = sum_k W_b[o, k] * x[e, off_b + k]
//   gx[e, off_b + k]  = sum_o W_b[o, k] * gout[e, off_b + o]
//
// The weight is stored as one contiguous (size_b, size_b) matrix per diagonal block plus
// the column offset it acts on; one thread per (edge, output row).  The block weights are
// small enough to be L2 resident and are re-read by every edge on that block.
#pragma once

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>

namespace blockdiag {

constexpr unsigned int kThreads = 256;

__device__ __forceinline__ void contract(const float* __restrict__ src,
                                         const float* __restrict__ w,
                                         float* __restrict__ dst,
                                         int extent, int lane_extent) {
  // One output row: `extent` multiply-adds, four independent accumulators so the
  // dependent chain does not bound the issue rate.
  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  for (int k = 0; k + 3 < extent; k += 4) {
    acc0 = fmaf(w[k + 0], src[k + 0], acc0);
    acc1 = fmaf(w[k + 1], src[k + 1], acc1);
    acc2 = fmaf(w[k + 2], src[k + 2], acc2);
    acc3 = fmaf(w[k + 3], src[k + 3], acc3);
  }
  for (int k = extent & ~3; k < extent; ++k) {
    acc0 = fmaf(w[k], src[k], acc0);
  }
  (void)lane_extent;
  dst[0] = (acc0 + acc1) + (acc2 + acc3);
}

__global__ void forward_kernel(const float* __restrict__ x,
                               const float* const* weights,
                               const long* __restrict__ offsets,
                               const int* __restrict__ sizes,
                               float* __restrict__ out,
                               long edges, int blocks, int total_rows) {
  const long idx = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= edges * total_rows) {
    return;
  }
  const long edge = idx / total_rows;
  const int row = static_cast<int>(idx - edge * total_rows);
  int b = 0;
  while (b + 1 < blocks && offsets[b + 1] <= row) {
    ++b;
  }
  const int extent = sizes[b];
  const int offset = static_cast<int>(offsets[b]);
  const int local = row - offset;
  if (local >= extent) {
    return;  // padding row: the block does not cover it
  }
  contract(x + edge * total_rows + offset,
           weights[b] + static_cast<long>(local) * extent,
           out + edge * total_rows + row, extent, total_rows);
}

__global__ void backward_kernel(const float* __restrict__ grad_out,
                                const float* const* weights,
                                const long* __restrict__ offsets,
                                const int* __restrict__ sizes,
                                float* __restrict__ grad_x,
                                long edges, int blocks, int total_rows) {
  const long idx = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= edges * total_rows) {
    return;
  }
  const long edge = idx / total_rows;
  const int row = static_cast<int>(idx - edge * total_rows);
  int b = 0;
  while (b + 1 < blocks && offsets[b + 1] <= row) {
    ++b;
  }
  const int extent = sizes[b];
  const int offset = static_cast<int>(offsets[b]);
  const int local = row - offset;
  if (local >= extent) {
    return;
  }
  // gx = W^T gout, i.e. the same contraction with the weight transposed.
  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  const float* go = grad_out + edge * total_rows + offset;
  const float* w = weights[b];
  for (int o = 0; o + 3 < extent; o += 4) {
    acc0 = fmaf(w[static_cast<long>(o + 0) * extent + local], go[o + 0], acc0);
    acc1 = fmaf(w[static_cast<long>(o + 1) * extent + local], go[o + 1], acc1);
    acc2 = fmaf(w[static_cast<long>(o + 2) * extent + local], go[o + 2], acc2);
    acc3 = fmaf(w[static_cast<long>(o + 3) * extent + local], go[o + 3], acc3);
  }
  for (int o = extent & ~3; o < extent; ++o) {
    acc0 = fmaf(w[static_cast<long>(o) * extent + local], go[o], acc0);
  }
  grad_x[edge * total_rows + row] = (acc0 + acc1) + (acc2 + acc3);
}

//: out = W_blockdiag @ x, one thread per (edge, output row).
inline void launch_forward(const float* x, const float* const* weights,
                           const int64_t* offsets, const int* sizes, float* out,
                           int64_t edges, int blocks, int total_rows,
                           hipStream_t stream = 0) {
  const int64_t total = edges * static_cast<int64_t>(total_rows);
  if (total > 0) {
    const unsigned int grid =
        static_cast<unsigned int>((total + kThreads - 1) / kThreads);
    forward_kernel<<<dim3(grid), dim3(kThreads), 0, stream>>>(
        x, weights, offsets, sizes, out, edges, blocks, total_rows);
  }
}

//: Backward pass: gx = W_blockdiag^T @ grad_out.
inline void launch_backward(const float* grad_out, const float* const* weights,
                            const int64_t* offsets, const int* sizes, float* grad_x,
                            int64_t edges, int blocks, int total_rows,
                            hipStream_t stream = 0) {
  const int64_t total = edges * static_cast<int64_t>(total_rows);
  if (total > 0) {
    const unsigned int grid =
        static_cast<unsigned int>((total + kThreads - 1) / kThreads);
    backward_kernel<<<dim3(grid), dim3(kThreads), 0, stream>>>(
        grad_out, weights, offsets, sizes, grad_x, edges, blocks, total_rows);
  }
}

}  // namespace blockdiag
