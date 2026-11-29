// Destination-segmented reduction with fused zero-init and fused scaling.
//
// Standalone DCU device kernels + plain-pointer launch functions, with no torch.
// The torch binding lives in `kernels/kernels.h`.
//
// One block owns one destination segment of a CSR edge list and walks the segment
// once, so the accumulator starts in a register, no atomic is issued and the
// per-node normalization is folded into the store. The traced baseline materialized
// ``out = 0``, scattered with row atomics, then applied the per-node scale in a
// third kernel; this replaces all three with one launch.
//
// Layout contract: ``dst`` is non-decreasing (the edge list is grouped by
// destination) and ``offsets`` is its exclusive prefix sum. The forward kernel only
// needs ``offsets``; the backward needs ``dst`` to map an edge back to its segment.
#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

namespace segment_sum {

constexpr unsigned int kMaxChannelThreads = 256;
constexpr unsigned int kMinChannelThreads = 32;

// One thread per channel keeps the gather over ``src`` coalesced; the block is
// rounded to a wave so no lane sits idle inside a wavefront.
inline unsigned int channel_threads(int64_t channels) {
  int64_t threads = (channels + 63) / 64 * 64;
  if (threads > kMaxChannelThreads) threads = kMaxChannelThreads;
  if (threads < kMinChannelThreads) threads = kMinChannelThreads;
  return static_cast<unsigned int>(threads);
}

template <bool kHasEdgeScale>
__global__ void segment_sum_forward_kernel(
    const float* __restrict__ src, const float* __restrict__ edge_scale,
    const int64_t* __restrict__ offsets, const int64_t* __restrict__ order,
    const float* __restrict__ node_scale, float* __restrict__ out,
    int64_t channels) {
  const int64_t segment = blockIdx.x;
  const int64_t begin = offsets[segment];
  const int64_t end = offsets[segment + 1];
  const float scale = node_scale == nullptr ? 1.0f : node_scale[segment];
  for (int64_t channel = threadIdx.x; channel < channels;
       channel += blockDim.x) {
    float accumulator = 0.0f;
    for (int64_t slot = begin; slot < end; ++slot) {
      // ``order`` maps the grouped position to the natural edge index, so the
      // sorted view costs no materialized gather.
      const int64_t edge = order == nullptr ? slot : order[slot];
      const int64_t index = edge * channels + channel;
      accumulator += kHasEdgeScale ? src[index] * edge_scale[edge]
                                   : src[index];
    }
    out[segment * channels + channel] = accumulator * scale;
  }
}

// 16-byte loads for the common case where the channel count is a multiple of
// four. ``channels % 4 == 0`` also keeps every edge row 16-byte aligned.
template <bool kHasEdgeScale>
__global__ void segment_sum_forward_vec4_kernel(
    const float* __restrict__ src, const float* __restrict__ edge_scale,
    const int64_t* __restrict__ offsets, const int64_t* __restrict__ order,
    const float* __restrict__ node_scale, float* __restrict__ out,
    int64_t channels) {
  const int64_t segment = blockIdx.x;
  const int64_t begin = offsets[segment];
  const int64_t end = offsets[segment + 1];
  const float scale = node_scale == nullptr ? 1.0f : node_scale[segment];
  const int64_t groups = channels / 4;
  for (int64_t group = threadIdx.x; group < groups; group += blockDim.x) {
    float4 accumulator = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int64_t slot = begin; slot < end; ++slot) {
      const int64_t edge = order == nullptr ? slot : order[slot];
      const float4 value =
          reinterpret_cast<const float4*>(src + edge * channels)[group];
      const float weight = kHasEdgeScale ? edge_scale[edge] : 1.0f;
      accumulator.x += value.x * weight;
      accumulator.y += value.y * weight;
      accumulator.z += value.z * weight;
      accumulator.w += value.w * weight;
    }
    float4 scaled = make_float4(accumulator.x * scale, accumulator.y * scale,
                                accumulator.z * scale, accumulator.w * scale);
    reinterpret_cast<float4*>(out + segment * channels)[group] = scaled;
  }
}

// ``grad_src[e, c] = grad_out[dst[e], c] * edge_scale[e] * node_scale[dst[e]]``
// is the exact backward of the forward above; one block owns one edge so the
// destination scalar is loaded once instead of once per channel.
__global__ void segment_sum_grad_src_kernel(
    const float* __restrict__ grad_out, const float* __restrict__ edge_scale,
    const float* __restrict__ node_scale, const int64_t* __restrict__ dst,
    float* __restrict__ grad_src, int64_t channels) {
  const int64_t edge = blockIdx.x;
  const int64_t segment = dst[edge];
  float scale = edge_scale == nullptr ? 1.0f : edge_scale[edge];
  if (node_scale != nullptr) scale *= node_scale[segment];
  const float* source = grad_out + segment * channels;
  float* target = grad_src + edge * channels;
  for (int64_t channel = threadIdx.x; channel < channels;
       channel += blockDim.x)
    target[channel] = source[channel] * scale;
}

// ``d out[n, c] / d node_scale[n] = sum_{e in n} edge_scale[e] * src[e, c]``,
// so the cotangent is ``sum_c grad_out[n, c] * prefix[n, c]``. The prefix is
// recomputed rather than saved, which keeps the forward allocation-free.
__global__ void segment_sum_grad_node_scale_kernel(
    const float* __restrict__ grad_out, const float* __restrict__ src,
    const float* __restrict__ edge_scale, const int64_t* __restrict__ offsets,
    const int64_t* __restrict__ order, float* __restrict__ grad_scale,
    int64_t channels) {
  __shared__ float partial[kMaxChannelThreads];
  const int64_t segment = blockIdx.x;
  const int64_t begin = offsets[segment];
  const int64_t end = offsets[segment + 1];
  const float* upstream = grad_out + segment * channels;
  float local = 0.0f;
  for (int64_t channel = threadIdx.x; channel < channels;
       channel += blockDim.x) {
    float prefix = 0.0f;
    for (int64_t slot = begin; slot < end; ++slot) {
      const int64_t edge = order == nullptr ? slot : order[slot];
      const int64_t index = edge * channels + channel;
      prefix += edge_scale == nullptr ? src[index]
                                      : src[index] * edge_scale[edge];
    }
    local += upstream[channel] * prefix;
  }
  partial[threadIdx.x] = local;
  __syncthreads();
  for (unsigned int stride = blockDim.x / 2; stride; stride >>= 1) {
    if (threadIdx.x < stride)
      partial[threadIdx.x] += partial[threadIdx.x + stride];
    __syncthreads();
  }
  if (threadIdx.x == 0) grad_scale[segment] = partial[0];
}

//: Forward: out[n, c] = node_scale[n] * sum_{slot in n} (edge_scale * src); one
//: block per segment. `order` may be null (identity); `edge_scale`/`node_scale`
//: may be null to skip those scales.
inline void launch_forward(const float* src, const float* edge_scale,
                           const int64_t* offsets, const int64_t* order,
                           const float* node_scale, float* out, int64_t nodes,
                           int64_t channels, hipStream_t stream = 0) {
  const dim3 grid(static_cast<unsigned int>(nodes));
  const dim3 block(channel_threads(channels));
  const bool vectorized = (channels % 4) == 0;
  if (vectorized) {
    if (edge_scale == nullptr) {
      segment_sum_forward_vec4_kernel<false><<<grid, block, 0, stream>>>(
          src, nullptr, offsets, order, node_scale, out, channels);
    } else {
      segment_sum_forward_vec4_kernel<true><<<grid, block, 0, stream>>>(
          src, edge_scale, offsets, order, node_scale, out, channels);
    }
  } else if (edge_scale == nullptr) {
    segment_sum_forward_kernel<false><<<grid, block, 0, stream>>>(
        src, nullptr, offsets, order, node_scale, out, channels);
  } else {
    segment_sum_forward_kernel<true><<<grid, block, 0, stream>>>(
        src, edge_scale, offsets, order, node_scale, out, channels);
  }
}

//: grad_src[e, c] = grad_out[dst[e], c] * edge_scale[e] * node_scale[dst[e]];
//: one block per edge.
inline void launch_grad_src(const float* grad_out, const float* edge_scale,
                            const float* node_scale, const int64_t* dst,
                            float* grad_src, int64_t edges, int64_t channels,
                            hipStream_t stream = 0) {
  const dim3 grid(static_cast<unsigned int>(edges));
  const dim3 block(channel_threads(channels));
  segment_sum_grad_src_kernel<<<grid, block, 0, stream>>>(
      grad_out, edge_scale, node_scale, dst, grad_src, channels);
}

//: grad_node_scale[n] = sum_c grad_out[n, c] * (sum_{e in n} edge_scale[e] * src[e, c]);
//: one block per segment.
inline void launch_grad_node_scale(const float* grad_out, const float* src,
                                   const float* edge_scale,
                                   const int64_t* offsets, const int64_t* order,
                                   float* grad_scale, int64_t nodes,
                                   int64_t channels, hipStream_t stream = 0) {
  const dim3 grid(static_cast<unsigned int>(nodes));
  const dim3 block(channel_threads(channels));
  segment_sum_grad_node_scale_kernel<<<grid, block, 0, stream>>>(
      grad_out, src, edge_scale, offsets, order, grad_scale, channels);
}

}  // namespace segment_sum
