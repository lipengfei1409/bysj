// A standalone segmented force + per-atom virial assembly for the DCU: the device
// kernel and plain-pointer launch function, with no torch.  The torch binding lives in
// `kernels/kernels.h`.
//
//   F_k = sum_{dst(e)=k} g_e - sum_{src(e)=k} g_e
//   W_k = sum_{src(e)=k} (-g_e (x) edge_vec_e)
//
// One block owns five atoms and walks two CSR segment lists in double-precision
// registers -- the destination order (positive contribution) and the source order
// (negative contribution plus the virial outer product).  No atomics, no materialized
// outer product, deterministic summation order.
//
// Layout contract: the natural edge order is grouped by destination, so `dst_offsets`
// addresses `grad_edge` directly; the source side needs the explicit permutation
// `src_order` whose segment ranges are `src_offsets`.
#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

namespace force_assembly {

constexpr unsigned int kLanesPerAtom = 12;  // 3 force + 9 virial components
// Five atoms fill one 64-lane wavefront (60 active lanes), so a launch owns five atoms
// instead of one and 3000 atoms cost 600 blocks.
constexpr unsigned int kAtomsPerBlock = 5;
constexpr unsigned int kBlockThreads = kAtomsPerBlock * kLanesPerAtom;

__global__ void force_assembly_kernel(
    const float* __restrict__ grad_edge, const float* __restrict__ edge_vec,
    const int64_t* __restrict__ dst_order,
    const int64_t* __restrict__ src_order,
    const int64_t* __restrict__ src_offsets,
    const int64_t* __restrict__ dst_offsets, float* __restrict__ force,
    float* __restrict__ virial, int64_t nodes) {
  const unsigned int lane = threadIdx.x % kLanesPerAtom;
  const int64_t atom = static_cast<int64_t>(blockIdx.x) * kAtomsPerBlock +
                       threadIdx.x / kLanesPerAtom;
  if (atom >= nodes) return;

  if (lane < 3) {
    const int component = static_cast<int>(lane);
    double accumulator = 0.0;
    for (int64_t slot = dst_offsets[atom]; slot < dst_offsets[atom + 1]; ++slot) {
      const int64_t edge = dst_order == nullptr ? slot : dst_order[slot];
      accumulator += grad_edge[edge * 3 + component];
    }
    for (int64_t slot = src_offsets[atom]; slot < src_offsets[atom + 1]; ++slot)
      accumulator -= grad_edge[src_order[slot] * 3 + component];
    force[atom * 3 + component] = static_cast<float>(accumulator);
    return;
  }

  const int component = static_cast<int>(lane) - 3;
  const int row = component / 3;
  const int column = component % 3;
  double accumulator = 0.0;
  for (int64_t slot = src_offsets[atom]; slot < src_offsets[atom + 1]; ++slot) {
    const int64_t edge = src_order[slot];
    accumulator -= static_cast<double>(grad_edge[edge * 3 + row]) *
                   edge_vec[edge * 3 + column];
  }
  virial[atom * 9 + component] = static_cast<float>(accumulator);
}

//: Assemble per-atom force (nodes,3) and virial (nodes,9) from per-edge gradients and
//: edge vectors.  `dst_order` may be null (identity, natural destination-grouped order).
inline void launch_force_assembly(const float* grad_edge, const float* edge_vec,
                                  const int64_t* dst_order, const int64_t* src_order,
                                  const int64_t* src_offsets, const int64_t* dst_offsets,
                                  float* force, float* virial, int64_t nodes,
                                  hipStream_t stream = 0) {
  const unsigned int blocks = static_cast<unsigned int>(
      (nodes + kAtomsPerBlock - 1) / kAtomsPerBlock);
  force_assembly_kernel<<<dim3(blocks), dim3(kBlockThreads), 0, stream>>>(
      grad_edge, edge_vec, dst_order, src_order, src_offsets, dst_offsets, force, virial,
      nodes);
}

}  // namespace force_assembly
