// A standalone fused edge-stream elementwise chain for the DCU (gfx928): the device
// kernels and plain-pointer launch, with no torch.  The torch binding lives in
// `kernels/kernels.h`.
//
//   edge_combine   out[e, r, c] = sum_t coef_t * prod_f factor_{t,f}[e, ...]
//
// Each factor broadcasts over the (E, R, C) output in one of seven modes: full (E, R, C),
// per-row (E, R, 1), per-channel (E, 1, C), per-edge (E, 1, 1), row-constant (1, R, 1),
// channel-constant (1, 1, C), or scalar (1,).  A term with one factor is a linear term; a
// term with two or more is a product (``x * gate``).  All tensors are contiguous float32
// and the channel axis is a multiple of four, so the inner loop is one float4 per thread.
#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

namespace edge_combine {

constexpr int kMaxTerms = 4;
constexpr int kMaxFactors = 8;
constexpr unsigned int kBlockThreads = 256;
constexpr int64_t kMaxGridBlocks = 65535;

// Broadcast mode of one factor relative to the (E, R, C) output.
constexpr int kModeFull = 0;         // (E, R, C)
constexpr int kModePerRow = 1;       // (E, R, 1)
constexpr int kModePerChannel = 2;   // (E, 1, C)
constexpr int kModePerEdge = 3;      // (E, 1, 1)
constexpr int kModeRowConst = 4;     // (1, R, 1)
constexpr int kModeChannelConst = 5; // (1, 1, C)
constexpr int kModeScalar = 6;       // (1,)

struct Params {
  const float* ptr[kMaxFactors];
  int mode[kMaxFactors];
  int term_start[kMaxTerms];
  int term_count[kMaxTerms];
  float coef[kMaxTerms];
  int terms;
  int64_t edges;
  int64_t rows;
  int64_t channels;
  int64_t groups;
};

__device__ __forceinline__ float4 load_factor(const Params& p, int factor,
                                              int64_t edge, int64_t row,
                                              int64_t group) {
  const float* base = p.ptr[factor];
  switch (p.mode[factor]) {
  case kModeFull:
    return reinterpret_cast<const float4*>(
        base + (edge * p.rows + row) * p.channels + group * 4)[0];
  case kModePerRow: {
    const float value = base[edge * p.rows + row];
    return make_float4(value, value, value, value);
  }
  case kModePerChannel:
    return reinterpret_cast<const float4*>(base + edge * p.channels + group * 4)[0];
  case kModePerEdge: {
    const float value = base[edge];
    return make_float4(value, value, value, value);
  }
  case kModeRowConst: {
    const float value = base[row];
    return make_float4(value, value, value, value);
  }
  case kModeChannelConst:
    return reinterpret_cast<const float4*>(base + group * 4)[0];
  default: {
    const float value = base[0];
    return make_float4(value, value, value, value);
  }
  }
}

__global__ void edge_combine_kernel(Params p, float* out) {
  const int64_t work = p.edges * p.rows * p.groups;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < work; index += stride) {
    const int64_t group = index % p.groups;
    const int64_t row = (index / p.groups) % p.rows;
    const int64_t edge = index / (p.groups * p.rows);
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int term = 0; term < p.terms; ++term) {
      float4 product = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
      const int begin = p.term_start[term];
      for (int factor = begin; factor < begin + p.term_count[term]; ++factor) {
        const float4 value = load_factor(p, factor, edge, row, group);
        product.x *= value.x;
        product.y *= value.y;
        product.z *= value.z;
        product.w *= value.w;
      }
      const float coef = p.coef[term];
      acc.x += coef * product.x;
      acc.y += coef * product.y;
      acc.z += coef * product.z;
      acc.w += coef * product.w;
    }
    reinterpret_cast<float4*>(out + (edge * p.rows + row) * p.channels + group * 4)[0] = acc;
  }
}

inline unsigned int grid_for(int64_t work) {
  const int64_t blocks = (work + kBlockThreads - 1) / kBlockThreads;
  const int64_t capped = blocks < kMaxGridBlocks ? blocks : kMaxGridBlocks;
  return static_cast<unsigned int>(capped < 1 ? 1 : capped);
}

//: out[e, r, c] = sum_t coef_t * prod_f factor_{t,f}[e, ...], one float4 per thread over
//: the (edge, row, channel-group) grid.
inline void launch_edge_combine(const Params& params, float* out, hipStream_t stream = 0) {
  const int64_t work = params.edges * params.rows * params.groups;
  const dim3 grid(grid_for(work));
  const dim3 block(kBlockThreads);
  edge_combine_kernel<<<grid, block, 0, stream>>>(params, out);
}

}  // namespace edge_combine
