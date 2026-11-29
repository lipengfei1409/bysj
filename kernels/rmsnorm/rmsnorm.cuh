// A standalone RMSNorm for the DCU (gfx928): the device kernels and plain-pointer
// launch functions, with no torch.  The torch binding lives in `kernels/kernels.h`.
//
//   y = x * rsqrt(mean(x^2) + eps) * scale   (per row)
//
// One block per row; `width` is the feature dimension.
#pragma once

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>

namespace rmsnorm {

constexpr unsigned int kBlockSize = 256;

__device__ __forceinline__ float block_sum(float value, float* partial) {
    const unsigned int lane = threadIdx.x;
    partial[lane] = value;
    __syncthreads();
    for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (lane < stride) partial[lane] += partial[lane + stride];
        __syncthreads();
    }
    return partial[0];
}

__global__ void forward_kernel(const float* x, const float* scale, float* output,
                               float* inverse_rms, int64_t rows, int64_t width,
                               float eps, bool has_scale) {
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= rows) return;

    __shared__ float partial[kBlockSize];
    const int64_t offset = row * width;
    float sum_squares = 0.0f;
    for (int64_t col = threadIdx.x; col < width; col += blockDim.x) {
        const float value = x[offset + col];
        sum_squares += value * value;
    }
    const float total = block_sum(sum_squares, partial);
    const float inv = rsqrtf(total / static_cast<float>(width) + eps);
    if (threadIdx.x == 0) inverse_rms[row] = inv;

    for (int64_t col = threadIdx.x; col < width; col += blockDim.x) {
        float value = x[offset + col] * inv;
        if (has_scale) value *= scale[col];
        output[offset + col] = value;
    }
}

__global__ void backward_kernel(const float* grad_output, const float* x,
                                const float* scale, const float* inverse_rms,
                                float* grad_x, float* grad_scale, int64_t rows,
                                int64_t width, bool has_scale,
                                bool compute_scale_grad) {
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= rows) return;

    __shared__ float partial[kBlockSize];
    const int64_t offset = row * width;
    float dot = 0.0f;
    for (int64_t col = threadIdx.x; col < width; col += blockDim.x) {
        const float upstream =
            grad_output[offset + col] * (has_scale ? scale[col] : 1.0f);
        dot += x[offset + col] * upstream;
    }
    const float mean_dot = block_sum(dot, partial) / static_cast<float>(width);
    const float inv = inverse_rms[row];
    const float inv_cubed = inv * inv * inv;

    for (int64_t col = threadIdx.x; col < width; col += blockDim.x) {
        const float upstream =
            grad_output[offset + col] * (has_scale ? scale[col] : 1.0f);
        grad_x[offset + col] = inv * upstream - x[offset + col] * inv_cubed * mean_dot;
        if (compute_scale_grad) {
            const float normalized = x[offset + col] * inv;
            atomicAdd(grad_scale + col, grad_output[offset + col] * normalized);
        }
    }
}

//: y = x * rsqrt(mean(x^2) + eps) * scale, one block per row.
inline void launch_forward(const float* x, const float* scale, float* output,
                           float* inverse_rms, int64_t rows, int64_t width, float eps,
                           bool has_scale, hipStream_t stream = 0) {
    forward_kernel<<<dim3(static_cast<unsigned int>(rows)), dim3(kBlockSize), 0, stream>>>(
        x, scale, output, inverse_rms, rows, width, eps, has_scale);
}

//: Backward pass; `grad_scale` must be pre-zeroed when `compute_scale_grad` (atomics).
inline void launch_backward(const float* grad_output, const float* x, const float* scale,
                            const float* inverse_rms, float* grad_x, float* grad_scale,
                            int64_t rows, int64_t width, bool has_scale,
                            bool compute_scale_grad, hipStream_t stream = 0) {
    backward_kernel<<<dim3(static_cast<unsigned int>(rows)), dim3(kBlockSize), 0, stream>>>(
        grad_output, x, scale, inverse_rms, grad_x, grad_scale, rows, width, has_scale,
        compute_scale_grad);
}

}  // namespace rmsnorm
