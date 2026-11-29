// Destination-segmented softmax with the cutoff envelope folded into the logit.
//
// Standalone DCU device kernels + plain-pointer launch functions, with no torch.
// The torch binding lives in `kernels/kernels.h`.
//
// One destination segment per block; the segment maximum and denominator are kept
// in registers and the normalized weights are written once. With the effective
// logit ``l_e = logit_e + 2 ln env_e`` (edges with ``env_e <= 0`` carry no mass)
// and the segment's own null logit ``l_0``:
//
//   m = max(l_0, max_e l_e),  w_e = exp(l_e - m),  w_0 = exp(l_0 - m)
//   D = w_0 + sum_e w_e,      alpha_e = w_e / D,   alpha_0 = w_0 / D
//
// The backward of the same normalization runs on the stored weights:
//
//   S = sum_e alpha_e grad_alpha_e + alpha_0 grad_alpha_0
//   grad_logit_e = alpha_e (grad_alpha_e - S)
//   grad_logit_0 = alpha_0 (grad_alpha_0 - S)
//   grad_env_e   = (sum_c grad_logit_e) * 2 / env_e
#pragma once

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>

namespace segment_softmax {

constexpr unsigned int kMaxChannelThreads = 256;
constexpr unsigned int kMinChannelThreads = 32;

inline unsigned int channel_threads(int64_t channels) {
  int64_t threads = (channels + 63) / 64 * 64;
  if (threads > kMaxChannelThreads) threads = kMaxChannelThreads;
  if (threads < kMinChannelThreads) threads = kMinChannelThreads;
  return static_cast<unsigned int>(threads);
}

// ``l_e = logit_e + 2 ln env_e``; a non-positive envelope excludes the edge.
__device__ inline bool effective_logit(float logit_value, float envelope,
                                       float* effective) {
  if (!(envelope > 0.0f)) return false;
  *effective = logit_value + 2.0f * logf(envelope);
  return true;
}

template <bool kHasNull>
__global__ void segment_softmax_forward_kernel(
    const float* __restrict__ logit, const float* __restrict__ env,
    const int64_t* __restrict__ offsets, const int64_t* __restrict__ order,
    const float* __restrict__ null_logit, float* __restrict__ alpha,
    float* __restrict__ null_alpha, int64_t channels) {
  const int64_t segment = blockIdx.x;
  const int64_t begin = offsets[segment];
  const int64_t end = offsets[segment + 1];
  for (int64_t channel = threadIdx.x; channel < channels;
       channel += blockDim.x) {
    float peak = -INFINITY;
    for (int64_t slot = begin; slot < end; ++slot) {
      const int64_t edge = order == nullptr ? slot : order[slot];
      float effective = 0.0f;
      if (!effective_logit(logit[edge * channels + channel], env[edge],
                           &effective))
        continue;
      peak = fmaxf(peak, effective);
    }
    const float null_value =
        kHasNull ? null_logit[segment * channels + channel] : -INFINITY;
    peak = fmaxf(peak, null_value);

    if (peak == -INFINITY) {
      for (int64_t slot = begin; slot < end; ++slot) {
        const int64_t edge = order == nullptr ? slot : order[slot];
        alpha[edge * channels + channel] = 0.0f;
      }
      if (kHasNull) null_alpha[segment * channels + channel] = 0.0f;
      continue;
    }

    float total = 0.0f;
    for (int64_t slot = begin; slot < end; ++slot) {
      const int64_t edge = order == nullptr ? slot : order[slot];
      float effective = 0.0f;
      if (!effective_logit(logit[edge * channels + channel], env[edge],
                           &effective))
        continue;
      total += expf(effective - peak);
    }
    const float null_weight = kHasNull ? expf(null_value - peak) : 0.0f;
    total += null_weight;
    const float inverse = 1.0f / total;

    for (int64_t slot = begin; slot < end; ++slot) {
      const int64_t edge = order == nullptr ? slot : order[slot];
      float effective = 0.0f;
      if (!effective_logit(logit[edge * channels + channel], env[edge],
                           &effective)) {
        alpha[edge * channels + channel] = 0.0f;
        continue;
      }
      alpha[edge * channels + channel] = expf(effective - peak) * inverse;
    }
    if (kHasNull)
      null_alpha[segment * channels + channel] = null_weight * inverse;
  }
}

template <bool kHasNull>
__global__ void segment_softmax_backward_logit_kernel(
    const float* __restrict__ alpha, const float* __restrict__ null_alpha,
    const float* __restrict__ grad_alpha,
    const float* __restrict__ grad_null_alpha,
    const int64_t* __restrict__ offsets, const int64_t* __restrict__ order,
    float* __restrict__ grad_logit, float* __restrict__ grad_null_logit,
    int64_t channels) {
  const int64_t segment = blockIdx.x;
  const int64_t begin = offsets[segment];
  const int64_t end = offsets[segment + 1];
  for (int64_t channel = threadIdx.x; channel < channels;
       channel += blockDim.x) {
    float expectation = 0.0f;
    for (int64_t slot = begin; slot < end; ++slot) {
      const int64_t edge = order == nullptr ? slot : order[slot];
      const int64_t index = edge * channels + channel;
      expectation += alpha[index] * grad_alpha[index];
    }
    if (kHasNull)
      expectation += null_alpha[segment * channels + channel] *
                     grad_null_alpha[segment * channels + channel];
    for (int64_t slot = begin; slot < end; ++slot) {
      const int64_t edge = order == nullptr ? slot : order[slot];
      const int64_t index = edge * channels + channel;
      grad_logit[index] = alpha[index] * (grad_alpha[index] - expectation);
    }
    if (kHasNull)
      grad_null_logit[segment * channels + channel] =
          null_alpha[segment * channels + channel] *
          (grad_null_alpha[segment * channels + channel] - expectation);
  }
}

// One block per edge folds the channel sum, so ``grad_env`` never needs a
// materialized ``(E, C)`` product.
__global__ void segment_softmax_backward_env_kernel(
    const float* __restrict__ grad_logit, const float* __restrict__ env,
    float* __restrict__ grad_env, int64_t channels) {
  __shared__ float partial[kMaxChannelThreads];
  const int64_t edge = blockIdx.x;
  float local = 0.0f;
  for (int64_t channel = threadIdx.x; channel < channels;
       channel += blockDim.x)
    local += grad_logit[edge * channels + channel];
  partial[threadIdx.x] = local;
  __syncthreads();
  for (unsigned int stride = blockDim.x / 2; stride; stride >>= 1) {
    if (threadIdx.x < stride)
      partial[threadIdx.x] += partial[threadIdx.x + stride];
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    const float envelope = env[edge];
    grad_env[edge] = envelope > 0.0f ? partial[0] * 2.0f / envelope : 0.0f;
  }
}

//: Forward: alpha_e = w_e / D, alpha_0 = w_0 / D; one block per segment.
inline void launch_forward(const float* logit, const float* env,
                           const int64_t* offsets, const int64_t* order,
                           const float* null_logit, float* alpha,
                           float* null_alpha, int64_t nodes, int64_t channels,
                           hipStream_t stream = 0) {
  const dim3 grid(static_cast<unsigned int>(nodes));
  const dim3 block(channel_threads(channels));
  if (null_logit == nullptr) {
    segment_softmax_forward_kernel<false><<<grid, block, 0, stream>>>(
        logit, env, offsets, order, nullptr, alpha, nullptr, channels);
  } else {
    segment_softmax_forward_kernel<true><<<grid, block, 0, stream>>>(
        logit, env, offsets, order, null_logit, alpha, null_alpha, channels);
  }
}

//: Backward (logit/null): grad_logit_e = alpha_e (grad_alpha_e - S); one block
//: per segment.
inline void launch_backward_logit(const float* alpha, const float* null_alpha,
                                  const float* grad_alpha,
                                  const float* grad_null_alpha,
                                  const int64_t* offsets, const int64_t* order,
                                  float* grad_logit, float* grad_null_logit,
                                  int64_t nodes, int64_t channels,
                                  hipStream_t stream = 0) {
  const dim3 grid(static_cast<unsigned int>(nodes));
  const dim3 block(channel_threads(channels));
  if (null_alpha == nullptr) {
    segment_softmax_backward_logit_kernel<false><<<grid, block, 0, stream>>>(
        alpha, nullptr, grad_alpha, nullptr, offsets, order, grad_logit,
        nullptr, channels);
  } else {
    segment_softmax_backward_logit_kernel<true><<<grid, block, 0, stream>>>(
        alpha, null_alpha, grad_alpha, grad_null_alpha, offsets, order,
        grad_logit, grad_null_logit, channels);
  }
}

//: Backward (env): grad_env_e = (sum_c grad_logit_e) * 2 / env_e; one block per
//: edge.
inline void launch_backward_env(const float* grad_logit, const float* env,
                                float* grad_env, int64_t edges, int64_t channels,
                                hipStream_t stream = 0) {
  segment_softmax_backward_env_kernel<<<dim3(static_cast<unsigned int>(edges)),
      dim3(channel_threads(channels)), 0, stream>>>(grad_logit, env, grad_env,
                                                    channels);
}

}  // namespace segment_softmax
