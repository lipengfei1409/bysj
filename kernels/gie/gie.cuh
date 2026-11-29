// A standalone GIE zonal scatter for the DCU: the device kernels and plain-pointer
// launch functions, with no torch.  The torch binding lives in `kernels/kernels.h`.
//
//   out[node][row+1][channel] = inv_sqrt_deg[node] *
//       sum_{edge->node} zonal[edge][row] * radial[edge][radial_slot[row]][channel]
//
// Forward scatters into per-node destination slots with atomics and then scales by
// inv_sqrt_deg; backward reconstructs the same unnormalized sum to get the
// inverse-degree gradient.
#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

namespace gie {

constexpr unsigned int kBlockSize = 256;

//: Number of blocks to cover `work_items` items with `kBlockSize` threads each.
inline unsigned int grid_size(int64_t work_items) {
    return static_cast<unsigned int>(work_items / kBlockSize +
                                     (work_items % kBlockSize != 0));
}

__global__ void gie_zonal_scatter_forward_kernel(
    const float* zonal, const float* radial, const int64_t* dst,
    const int64_t* radial_slot, float* output,
    int64_t n_edges, int64_t n_rows, int64_t n_radial, int64_t channels,
    int64_t work_items) {
  const int64_t first = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t index = first; index < work_items; index += stride) {
    const int64_t channel = index % channels;
    const int64_t row = (index / channels) % n_rows;
    const int64_t edge = index / (channels * n_rows);
    const int64_t node = dst[edge];
    const int64_t slot = radial_slot[row];
    const float value = zonal[edge * n_rows + row] *
        radial[(edge * n_radial + slot) * channels + channel];
    const int64_t output_index =
        (node * (n_rows + 1) + row + 1) * channels + channel;
    atomicAdd(output + output_index, value);
  }
}

// DeepMD normalizes the destination sum, not each edge before summation.
__global__ void gie_zonal_scatter_scale_kernel(
    float* output, const float* inverse, int64_t plane, int64_t work_items) {
  const int64_t first = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t index = first; index < work_items; index += stride) {
    output[index] *= inverse[index / plane];
  }
}

__global__ void gie_zonal_scatter_backward_kernel(
    const float* grad_output, const float* zonal, const float* radial,
    const int64_t* dst, const int64_t* radial_slot,
    const float* inv_sqrt_deg, float* grad_zonal, float* grad_radial,
    int64_t n_edges, int64_t n_rows,
    int64_t n_radial, int64_t channels, int64_t work_items) {
  const int64_t first = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t index = first; index < work_items; index += stride) {
    const int64_t channel = index % channels;
    const int64_t row = (index / channels) % n_rows;
    const int64_t edge = index / (channels * n_rows);
    const int64_t node = dst[edge];
    const int64_t slot = radial_slot[row];
    const int64_t radial_index = (edge * n_radial + slot) * channels + channel;
    const int64_t output_index = (node * (n_rows + 1) + row + 1) * channels + channel;
    const float upstream = grad_output[output_index];
    const float zonal_value = zonal[edge * n_rows + row];
    const float radial_value = radial[radial_index];
    const float inverse = inv_sqrt_deg[node];

    const float normalized_upstream = upstream * inverse;
    atomicAdd(grad_zonal + edge * n_rows + row,
              normalized_upstream * radial_value);
    atomicAdd(grad_radial + radial_index,
              normalized_upstream * zonal_value);
  }
}
// The inverse-degree derivative uses the same unnormalized destination sum
// as forward; multiplying each edge by upstream before summation changes FP32.
__global__ void gie_inverse_backward_kernel(
    const float* grad_output, const float* pre_norm, float* grad_inverse,
    int64_t plane) {
  __shared__ float partial[kBlockSize];
  const int64_t offset = static_cast<int64_t>(blockIdx.x) * plane;
  float sum = 0.0f;
  for (int64_t inner = threadIdx.x; inner < plane; inner += blockDim.x) {
    sum += grad_output[offset + inner] * pre_norm[offset + inner];
  }
  partial[threadIdx.x] = sum;
  __syncthreads();
  for (unsigned int stride = blockDim.x / 2; stride; stride >>= 1) {
    if (threadIdx.x < stride) partial[threadIdx.x] += partial[threadIdx.x + stride];
    __syncthreads();
  }
  if (threadIdx.x == 0) grad_inverse[blockIdx.x] = partial[0];
}

//: Forward pass. `output` must be pre-zeroed (the scatter uses atomics); row 0 of
//   every node stays zero and rows 1..n_rows are scaled by inv_sqrt_deg[node].
inline void launch_forward(const float* zonal, const float* radial,
                           const int64_t* dst, const int64_t* radial_slot,
                           const float* inv_sqrt_deg, float* output,
                           int64_t n_edges, int64_t n_rows, int64_t n_radial,
                           int64_t channels, int64_t n_nodes,
                           hipStream_t stream = 0) {
    const int64_t work_items = n_edges * n_rows * channels;
    const int64_t plane = (n_rows + 1) * channels;
    const int64_t output_items = n_nodes * plane;
    gie_zonal_scatter_forward_kernel<<<dim3(grid_size(work_items)), dim3(kBlockSize), 0, stream>>>(
        zonal, radial, dst, radial_slot, output, n_edges, n_rows, n_radial,
        channels, work_items);
    gie_zonal_scatter_scale_kernel<<<dim3(grid_size(output_items)), dim3(kBlockSize), 0, stream>>>(
        output, inv_sqrt_deg, plane, output_items);
}

//: Backward pass. `grad_zonal`, `grad_radial` and `pre_norm` must be pre-zeroed
//   (atomics); `grad_inv_sqrt_deg` is written directly, one block per node.
inline void launch_backward(const float* grad_output, const float* zonal,
                            const float* radial, const int64_t* dst,
                            const int64_t* radial_slot,
                            const float* inv_sqrt_deg, float* grad_zonal,
                            float* grad_radial, float* grad_inv_sqrt_deg,
                            float* pre_norm, int64_t n_edges, int64_t n_rows,
                            int64_t n_radial, int64_t channels, int64_t n_nodes,
                            hipStream_t stream = 0) {
    const int64_t work_items = n_edges * n_rows * channels;
    const int64_t plane = (n_rows + 1) * channels;
    gie_zonal_scatter_backward_kernel<<<dim3(grid_size(work_items)), dim3(kBlockSize), 0, stream>>>(
        grad_output, zonal, radial, dst, radial_slot, inv_sqrt_deg, grad_zonal,
        grad_radial, n_edges, n_rows, n_radial, channels, work_items);
    gie_zonal_scatter_forward_kernel<<<dim3(grid_size(work_items)), dim3(kBlockSize), 0, stream>>>(
        zonal, radial, dst, radial_slot, pre_norm, n_edges, n_rows, n_radial,
        channels, work_items);
    gie_inverse_backward_kernel<<<dim3(static_cast<unsigned int>(n_nodes)), dim3(kBlockSize), 0, stream>>>(
        grad_output, pre_norm, grad_inv_sqrt_deg, plane);
}

}  // namespace gie
