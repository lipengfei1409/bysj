// Standalone small-axis operators over the DPA4 "slot" axis for the DCU (gfx928):
// the device kernels and plain-pointer launch functions, with no torch.  The torch
// binding lives in `kernels/kernels.h`.
//
//   slot_pack_scale  out[e, r, c] = slot[r] < 0 ? 0
//                                 : src[e, slot[r], c] * scale[e, r, c]
//   slot_reduce      out[e, c]    = sum_r weight[e, r] * src[e, r, c]
//
// Both are pure gather/scale/reduce: no atomics, no intermediate buffer, and the
// output is written once in the layout the consumer wants.
#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

namespace slot_ops {

constexpr unsigned int kBlockThreads = 256;
constexpr unsigned int kMaxChannelThreads = 256;

inline unsigned int channel_threads(int64_t channels) {
    int64_t threads = (channels + 63) / 64 * 64;
    if (threads > kMaxChannelThreads) threads = kMaxChannelThreads;
    if (threads < 32) threads = 32;
    return static_cast<unsigned int>(threads);
}

// One thread handles one float4 group of one slot row; the index arithmetic is
// two 64-bit div/mods per 16 bytes, which the loads dominate.
template <bool kHasScale>
__global__ void slot_pack_scale_vec4_kernel(
    const float* __restrict__ src, const int64_t* __restrict__ slot,
    const float* __restrict__ scale, float* __restrict__ out,
    int64_t edges, int64_t rows_in, int64_t rows_out, int64_t groups,
    int64_t work_items) {
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < work_items; index += stride) {
        const int64_t group = index % groups;
        const int64_t row = (index / groups) % rows_out;
        const int64_t edge = index / (groups * rows_out);
        float4* target = reinterpret_cast<float4*>(out + (edge * rows_out + row) * (groups * 4));
        const int64_t source_row = slot[row];
        if (source_row < 0) {
            target[group] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            continue;
        }
        const float4 value =
            reinterpret_cast<const float4*>(src + (edge * rows_in + source_row) * (groups * 4))[group];
        if (kHasScale) {
            const float4 factor =
                reinterpret_cast<const float4*>(scale + (edge * rows_out + row) * (groups * 4))[group];
            target[group] = make_float4(value.x * factor.x, value.y * factor.y,
                                        value.z * factor.z, value.w * factor.w);
        } else {
            target[group] = value;
        }
    }
}

template <bool kHasScale>
__global__ void slot_pack_scale_kernel(
    const float* __restrict__ src, const int64_t* __restrict__ slot,
    const float* __restrict__ scale, float* __restrict__ out,
    int64_t rows_in, int64_t rows_out, int64_t channels, int64_t work_items) {
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < work_items; index += stride) {
        const int64_t channel = index % channels;
        const int64_t row = (index / channels) % rows_out;
        const int64_t edge = index / (channels * rows_out);
        const int64_t source_row = slot[row];
        const int64_t target = (edge * rows_out + row) * channels + channel;
        if (source_row < 0) {
            out[target] = 0.0f;
            continue;
        }
        const float value = src[(edge * rows_in + source_row) * channels + channel];
        out[target] = kHasScale
            ? value * scale[(edge * rows_out + row) * channels + channel]
            : value;
    }
}

// One block per edge: the whole slot axis fits in a few registers, so the
// reduction never touches memory twice.
template <bool kHasWeight>
__global__ void slot_reduce_kernel(
    const float* __restrict__ src, const float* __restrict__ weight,
    float* __restrict__ out, int64_t rows, int64_t channels) {
    const int64_t edge = blockIdx.x;
    const float* base = src + edge * rows * channels;
    float* target = out + edge * channels;
    for (int64_t channel = threadIdx.x; channel < channels;
         channel += blockDim.x) {
        float accumulator = 0.0f;
        for (int64_t row = 0; row < rows; ++row) {
            const float value = base[row * channels + channel];
            accumulator += kHasWeight ? weight[edge * rows + row] * value : value;
        }
        target[channel] = accumulator;
    }
}

//: out[e, r, c] = slot[r] < 0 ? 0 : src[e, slot[r], c] * scale[e, r, c].
//: `scale` may be nullptr (then it is a pure gather); `channels % 4 == 0` takes
//: the float4 path, otherwise the scalar path.
inline void launch_slot_pack_scale(const float* src, const int64_t* slot,
                                   const float* scale, float* out,
                                   int64_t edges, int64_t rows_in,
                                   int64_t rows_out, int64_t channels,
                                   hipStream_t stream = 0) {
    const int64_t work_items = edges * rows_out * channels;
    if (work_items == 0) return;
    const bool vectorized = channels % 4 == 0;
    const int64_t items = vectorized ? work_items / 4 : work_items;
    const dim3 grid(
        static_cast<unsigned int>((items + kBlockThreads - 1) / kBlockThreads));
    const dim3 block(kBlockThreads);
    if (vectorized) {
        if (scale == nullptr) {
            slot_pack_scale_vec4_kernel<false><<<grid, block, 0, stream>>>(
                src, slot, nullptr, out, edges, rows_in, rows_out, channels / 4,
                items);
        } else {
            slot_pack_scale_vec4_kernel<true><<<grid, block, 0, stream>>>(
                src, slot, scale, out, edges, rows_in, rows_out, channels / 4,
                items);
        }
    } else if (scale == nullptr) {
        slot_pack_scale_kernel<false><<<grid, block, 0, stream>>>(
            src, slot, nullptr, out, rows_in, rows_out, channels, work_items);
    } else {
        slot_pack_scale_kernel<true><<<grid, block, 0, stream>>>(
            src, slot, scale, out, rows_in, rows_out, channels, work_items);
    }
}

//: out[e, c] = sum_r weight[e, r] * src[e, r, c]; one block per edge.
//: `weight` may be nullptr (then it is a plain row sum).
inline void launch_slot_reduce(const float* src, const float* weight, float* out,
                               int64_t edges, int64_t rows, int64_t channels,
                               hipStream_t stream = 0) {
    if (edges == 0) return;
    const dim3 grid(static_cast<unsigned int>(edges));
    const dim3 block(channel_threads(channels));
    if (weight == nullptr) {
        slot_reduce_kernel<false><<<grid, block, 0, stream>>>(
            src, nullptr, out, rows, channels);
    } else {
        slot_reduce_kernel<true><<<grid, block, 0, stream>>>(
            src, weight, out, rows, channels);
    }
}

}  // namespace slot_ops
