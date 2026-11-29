// The torch bindings for the kernels under `kernels/`.
//
// `csrc/bindings.cpp` (the full registration set) includes this header, which defines
// every `*_hip` entry point; the device kernels themselves live in `kernels/<name>/`
// and also build standalone with each directory's own Makefile.  A second kernel adds
// its `.cuh` include and its `*_hip` wrapper here.
#pragma once

#include "../csrc/checks.h"
#include "../csrc/ops.h"
#include "../csrc/ops/tensor.h"

#include "blockdiag/blockdiag.cuh"
#include "edge_combine/edge_combine.cuh"
#include "force_assembly/force_assembly.cuh"
#include "gie/gie.cuh"
#include "gemm/gemm.cuh"
#include "monomial/monomial.cuh"
#include "rmsnorm/rmsnorm.cuh"
#include "segment_softmax/segment_softmax.cuh"
#include "segment_sum/segment_sum.cuh"
#include "slot_ops/slot_ops.cuh"
#include "so2_conv/so2_conv.cuh"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <tuple>
#include <vector>

#ifndef __HIP_DEVICE_COMPILE__

//: Each kernel's torch-side helpers live in its own namespace: the original files were
//: separate translation units, so several of them reuse names like `check_offsets` and
//: `grid_for`, and a shared unnamed namespace here would collide.
namespace rmsnorm_detail {
void check_rmsnorm_inputs(const Tensor& x, const Tensor& scale) {
  f32(x);
  f32(scale);
  same_device(x, {scale});
  TORCH_CHECK(x.dim() >= 1, "RMSNorm input must have at least one dimension");
  TORCH_CHECK(x.size(-1) > 0, "RMSNorm feature dimension must be positive");
  TORCH_CHECK(scale.dim() == 1 && (scale.size(0) == 0 || scale.size(0) == x.size(-1)),
              "RMSNorm scale must be an empty vector or have shape (feature_dim,)");
}
void check_grid_size(int64_t rows) {
  TORCH_CHECK(rows <= static_cast<int64_t>(std::numeric_limits<unsigned int>::max()),
              "RMSNorm row count exceeds the HIP grid limit");
}
}  // namespace rmsnorm_detail

namespace gie_detail {
constexpr unsigned int kBlockSize = 256;
void check_index_tensor(const Tensor& tensor, int64_t length, const char* name) {
  TORCH_CHECK(tensor.is_cuda() && tensor.scalar_type() == torch::kInt64 &&
                  tensor.is_contiguous(),
              name, " must be a contiguous DCU int64 tensor");
  TORCH_CHECK(tensor.dim() == 1 && tensor.size(0) == length,
              name, " must have shape (", length, ",)");
}
void check_gie_inputs(const Tensor& zonal, const Tensor& radial, const Tensor& dst,
                      const Tensor& radial_slot, const Tensor& inv_sqrt_deg) {
  f32(zonal);
  f32(radial);
  f32(inv_sqrt_deg);
  TORCH_CHECK(zonal.dim() == 2, "GIE zonal must have shape (n_edges, n_rows)");
  TORCH_CHECK(radial.dim() == 3,
              "GIE radial must have shape (n_edges, n_radial, channels)");
  const int64_t n_edges = zonal.size(0);
  const int64_t n_rows = zonal.size(1);
  TORCH_CHECK(radial.size(0) == n_edges, "GIE radial edge dimension must match zonal");
  check_index_tensor(dst, n_edges, "GIE dst");
  check_index_tensor(radial_slot, n_rows, "GIE radial_slot");
  TORCH_CHECK(inv_sqrt_deg.dim() == 1 || inv_sqrt_deg.dim() == 3,
              "GIE inv_sqrt_deg must have shape (n_nodes,) or (n_nodes, 1, 1)");
  TORCH_CHECK(inv_sqrt_deg.dim() != 3 ||
                  (inv_sqrt_deg.size(1) == 1 && inv_sqrt_deg.size(2) == 1),
              "GIE inv_sqrt_deg must have shape (n_nodes, 1, 1)");
  TORCH_CHECK(n_rows == 0 || radial.size(1) > 0,
              "GIE radial slots are required for non-scalar rows");
  TORCH_CHECK(n_edges == 0 || inv_sqrt_deg.size(0) > 0,
              "GIE edges require destination nodes");
  same_device(zonal, {radial, dst, radial_slot, inv_sqrt_deg});
}
int64_t check_work_size(int64_t n_edges, int64_t n_rows, int64_t channels) {
  const int64_t limit = std::numeric_limits<int64_t>::max();
  TORCH_CHECK(n_edges == 0 || n_rows <= limit / n_edges, "GIE scatter work size overflows int64");
  const int64_t edge_rows = n_edges * n_rows;
  TORCH_CHECK(edge_rows == 0 || channels <= limit / edge_rows,
              "GIE scatter work size overflows int64");
  return edge_rows * channels;
}
}  // namespace gie_detail

namespace segment_sum_detail {
constexpr unsigned int kMaxChannelThreads = 256;
constexpr unsigned int kMinChannelThreads = 32;
void check_offsets(const Tensor& offsets, const char* name) {
  TORCH_CHECK(offsets.is_cuda() && offsets.scalar_type() == torch::kInt64 &&
                  offsets.is_contiguous(),
              name, " must be a contiguous DCU int64 tensor");
  TORCH_CHECK(offsets.dim() == 1 && offsets.size(0) >= 1,
              name, " must be a one-dimensional exclusive prefix sum");
}
void check_order(const c10::optional<Tensor>& order, int64_t edges) {
  if (!order.has_value()) return;
  const Tensor& permutation = *order;
  TORCH_CHECK(permutation.is_cuda() && permutation.scalar_type() == torch::kInt64 &&
                  permutation.is_contiguous(),
              "segment sum order must be a contiguous DCU int64 tensor");
  TORCH_CHECK(permutation.dim() == 1 && permutation.size(0) == edges,
              "segment sum order must have shape (n_edges,)");
}
void check_edges(const Tensor& dst, int64_t edges, const char* name) {
  TORCH_CHECK(dst.is_cuda() && dst.scalar_type() == torch::kInt64 && dst.is_contiguous(),
              name, " must be a contiguous DCU int64 tensor");
  TORCH_CHECK(dst.dim() == 1 && dst.size(0) == edges, name, " must have shape (", edges, ",)");
}
unsigned int channel_threads(int64_t channels) {
  int64_t threads = (channels + 63) / 64 * 64;
  if (threads > kMaxChannelThreads) threads = kMaxChannelThreads;
  if (threads < kMinChannelThreads) threads = kMinChannelThreads;
  return static_cast<unsigned int>(threads);
}
void check_segment_sum_inputs(const Tensor& src, const Tensor& offsets,
                              const c10::optional<Tensor>& edge_scale,
                              const c10::optional<Tensor>& node_scale,
                              const c10::optional<Tensor>& order) {
  f32(src);
  TORCH_CHECK(src.dim() == 2, "segment sum src must have shape (n_edges, channels)");
  const int64_t edges = src.size(0);
  const int64_t channels = src.size(1);
  TORCH_CHECK(channels > 0, "segment sum requires at least one channel");
  check_offsets(offsets, "segment sum offsets");
  check_order(order, edges);
  if (edge_scale.has_value()) {
    f32(*edge_scale);
    TORCH_CHECK(edge_scale->dim() == 1 && edge_scale->size(0) == edges,
                "segment sum edge_scale must have shape (n_edges,)");
    same_device(src, {*edge_scale});
  }
  if (node_scale.has_value()) {
    f32(*node_scale);
    TORCH_CHECK(node_scale->dim() == 1 && node_scale->size(0) == offsets.size(0) - 1,
                "segment sum node_scale must have shape (n_nodes,)");
    same_device(src, {*node_scale});
  }
  if (order.has_value()) same_device(src, {*order});
  same_device(src, {offsets});
}
}  // namespace segment_sum_detail

namespace segment_softmax_detail {
constexpr unsigned int kMaxChannelThreads = 256;
constexpr unsigned int kMinChannelThreads = 32;
void check_offsets(const Tensor& offsets, const char* name) {
  TORCH_CHECK(offsets.is_cuda() && offsets.scalar_type() == torch::kInt64 &&
                  offsets.is_contiguous(),
              name, " must be a contiguous DCU int64 tensor");
  TORCH_CHECK(offsets.dim() == 1 && offsets.size(0) >= 1,
              name, " must be a one-dimensional exclusive prefix sum");
}
unsigned int channel_threads(int64_t channels) {
  int64_t threads = (channels + 63) / 64 * 64;
  if (threads > kMaxChannelThreads) threads = kMaxChannelThreads;
  if (threads < kMinChannelThreads) threads = kMinChannelThreads;
  return static_cast<unsigned int>(threads);
}
unsigned int grid_for(int64_t blocks, const char* name) {
  TORCH_CHECK(blocks <= static_cast<int64_t>(std::numeric_limits<unsigned int>::max()),
              name, " exceeds the HIP grid limit");
  return static_cast<unsigned int>(blocks);
}
void check_order(const c10::optional<Tensor>& order, int64_t edges) {
  if (!order.has_value()) return;
  const Tensor& permutation = *order;
  TORCH_CHECK(permutation.is_cuda() && permutation.scalar_type() == torch::kInt64 &&
                  permutation.is_contiguous(),
              "segment softmax order must be a contiguous DCU int64 tensor");
  TORCH_CHECK(permutation.dim() == 1 && permutation.size(0) == edges,
              "segment softmax order must have shape (n_edges,)");
}
void check_softmax_inputs(const Tensor& logit, const Tensor& env, const Tensor& offsets,
                          const c10::optional<Tensor>& order) {
  f32(logit);
  f32(env);
  TORCH_CHECK(logit.dim() == 2, "segment softmax logit must have shape (n_edges, channels)");
  const int64_t edges = logit.size(0);
  const int64_t channels = logit.size(1);
  TORCH_CHECK(channels > 0, "segment softmax requires at least one channel");
  TORCH_CHECK(env.dim() == 1 && env.size(0) == edges,
              "segment softmax env must have shape (n_edges,)");
  check_offsets(offsets, "segment softmax offsets");
  check_order(order, edges);
  if (order.has_value()) same_device(logit, {*order});
  same_device(logit, {env, offsets});
}
void check_null(const c10::optional<Tensor>& null_tensor, int64_t nodes, int64_t channels,
                const char* name) {
  if (!null_tensor.has_value()) return;
  f32(*null_tensor);
  TORCH_CHECK(null_tensor->numel() == nodes * channels, name,
              " must have shape (n_nodes, channels)");
}
}  // namespace segment_softmax_detail

namespace force_assembly_detail {
constexpr unsigned int kLanesPerAtom = 12;
constexpr unsigned int kAtomsPerBlock = 5;
constexpr unsigned int kBlockThreads = kAtomsPerBlock * kLanesPerAtom;
void check_offsets(const Tensor& offsets, const char* name) {
  TORCH_CHECK(offsets.is_cuda() && offsets.scalar_type() == torch::kInt64 &&
                  offsets.is_contiguous(),
              name, " must be a contiguous DCU int64 tensor");
  TORCH_CHECK(offsets.dim() == 1 && offsets.size(0) >= 1,
              name, " must be a one-dimensional exclusive prefix sum");
}
void check_permutation(const c10::optional<Tensor>& order, int64_t edges, const char* name) {
  if (!order.has_value()) return;
  const Tensor& permutation = *order;
  TORCH_CHECK(permutation.is_cuda() && permutation.scalar_type() == torch::kInt64 &&
                  permutation.is_contiguous(),
              name, " must be a contiguous DCU int64 tensor");
  TORCH_CHECK(permutation.dim() == 1 && permutation.size(0) == edges,
              name, " must have shape (n_edges,)");
}
}  // namespace force_assembly_detail

namespace edge_combine_detail {
void check_factor(const Tensor& factor, int mode, int64_t edges, int64_t rows,
                  int64_t channels) {
  f32(factor);
  const bool rank3 = factor.dim() == 3;
  const int64_t numel = factor.numel();
  switch (mode) {
  case edge_combine::kModeFull:
    TORCH_CHECK(rank3 && factor.size(0) == edges && factor.size(1) == rows &&
                    factor.size(2) == channels,
                "edge combine full factor must have shape (E, R, C)");
    break;
  case edge_combine::kModePerRow:
    TORCH_CHECK(rank3 && factor.size(0) == edges && factor.size(1) == rows &&
                    factor.size(2) == 1,
                "edge combine per-row factor must have shape (E, R, 1)");
    break;
  case edge_combine::kModePerChannel:
    TORCH_CHECK(rank3 && factor.size(0) == edges && factor.size(1) == 1 &&
                    factor.size(2) == channels,
                "edge combine per-channel factor must have shape (E, 1, C)");
    break;
  case edge_combine::kModePerEdge:
    TORCH_CHECK(rank3 && factor.size(0) == edges && factor.size(1) == 1 &&
                    factor.size(2) == 1,
                "edge combine per-edge factor must have shape (E, 1, 1)");
    break;
  case edge_combine::kModeRowConst:
    TORCH_CHECK(rank3 && factor.size(0) == 1 && factor.size(1) == rows &&
                    factor.size(2) == 1,
                "edge combine row-constant factor must have shape (1, R, 1)");
    break;
  case edge_combine::kModeChannelConst:
    TORCH_CHECK(rank3 && factor.size(0) == 1 && factor.size(1) == 1 &&
                    factor.size(2) == channels,
                "edge combine channel-constant factor must have shape (1, 1, C)");
    break;
  default:
    TORCH_CHECK(numel == 1, "edge combine scalar factor must have one element");
    break;
  }
}
}  // namespace edge_combine_detail

namespace slot_ops_detail {
constexpr unsigned int kBlockThreads = 256;
constexpr unsigned int kMaxChannelThreads = 256;
unsigned int channel_threads(int64_t channels) {
  int64_t threads = (channels + 63) / 64 * 64;
  if (threads > kMaxChannelThreads) threads = kMaxChannelThreads;
  if (threads < 32) threads = 32;
  return static_cast<unsigned int>(threads);
}
void check_slot(const Tensor& slot, int64_t rows_out) {
  TORCH_CHECK(slot.is_cuda() && slot.scalar_type() == torch::kInt64 && slot.is_contiguous(),
              "slot pack slot must be a contiguous DCU int64 tensor");
  TORCH_CHECK(slot.dim() == 1 && slot.size(0) == rows_out,
              "slot pack slot must have shape (rows_out,)");
}
}  // namespace slot_ops_detail

namespace blockdiag_detail {
struct BlockPlan {
  std::vector<const float*> pointers;
  std::vector<long> offsets;
  std::vector<int> sizes;
  Tensor pointers_t;
  Tensor offsets_t;
  Tensor sizes_t;
  int total_rows;
};
BlockPlan plan(Tensor& weights, const Tensor& offsets, const Tensor& x) {
  TORCH_CHECK(weights.dim() == 3 && weights.size(1) == weights.size(2),
              "each diagonal block must be (size, size)");
  TORCH_CHECK(offsets.scalar_type() == torch::kLong && offsets.dim() == 1,
              "block offsets must be an int64 (blocks + 1) vector");
  TORCH_CHECK(offsets.numel() == weights.size(0) + 1,
              "offsets must hold one more entry than there are blocks");
  const long last_offset = offsets[offsets.numel() - 1].item<long>();
  TORCH_CHECK(x.dim() == 2 && x.size(1) == last_offset,
              "the activation width must match the last offset");
  f32(weights);
  const auto count = weights.size(0);
  BlockPlan p;
  p.total_rows = static_cast<int>(last_offset);
  p.pointers.resize(count);
  p.offsets.resize(count + 1);
  p.sizes.resize(count);
  for (int64_t b = 0; b < count; ++b) {
    p.pointers[b] = weights.data_ptr<float>() + b * weights.size(1) * weights.size(2);
    p.offsets[b] = offsets[b].item<long>();
    p.sizes[b] = static_cast<int>(weights.size(1));
    TORCH_CHECK(weights.size(1) == offsets[b + 1].item<long>() - offsets[b].item<long>(),
                "block ", b, " width does not match its offsets");
  }
  p.offsets[count] = p.total_rows;
  auto device = weights.device();
  p.pointers_t = torch::from_blob(p.pointers.data(), {count},
                                  torch::TensorOptions().dtype(torch::kLong)).to(device);
  p.offsets_t = torch::from_blob(p.offsets.data(), {count + 1},
                                 torch::TensorOptions().dtype(torch::kLong)).to(device);
  p.sizes_t = torch::from_blob(p.sizes.data(), {count},
                               torch::TensorOptions().dtype(torch::kInt)).to(device);
  return p;
}
}  // namespace blockdiag_detail

// --- dense GEMM binding -----------------------------------------------------
namespace {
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
  TORCH_CHECK(a.size(1) == b.size(0), "expected A (M,K) and B (K,N); got K = ",
              a.size(1), " and ", b.size(0));
  const int64_t m = a.size(0);
  const int64_t n = b.size(1);
  TORCH_CHECK(m > 0 && n > 0 && a.size(1) > 0, "the dense GEMM operands are not consistent");
  TORCH_CHECK(c.size(0) == m && c.size(1) == n, "expected C (M,N) to match A and B");
  TORCH_CHECK(d.size(0) == m && d.size(1) == n, "expected D (M,N) to match A and B");
  same_device(a, {b, c, d});
  const at::cuda::OptionalCUDAGuard guard(a.device());
  const gemm::DenseGemm g = kernel_view(a, b, c, d);
  gemm::launch(g, at::cuda::getCurrentCUDAStream());
  launch_check();
  return d;
}

// --- RMSNorm -----------------------------------------------------------------
std::tuple<Tensor, Tensor> rmsnorm_forward_hip(Tensor x, Tensor scale, double eps) {
  rmsnorm_detail::check_rmsnorm_inputs(x, scale);
  TORCH_CHECK(std::isfinite(eps) && eps > 0.0, "RMSNorm eps must be a finite positive number");
  const int64_t width = x.size(-1);
  const int64_t rows = x.numel() / width;
  Tensor output = torch::empty_like(x);
  Tensor inverse_rms = torch::empty({rows}, x.options());
  if (rows == 0) return std::make_tuple(output, inverse_rms);
  rmsnorm_detail::check_grid_size(rows);
  const bool has_scale = scale.numel() != 0;
  c10::cuda::CUDAGuard guard(x.device());
  rmsnorm::launch_forward(x.data_ptr<float>(), scale.data_ptr<float>(),
                          output.data_ptr<float>(), inverse_rms.data_ptr<float>(), rows,
                          width, static_cast<float>(eps), has_scale,
                          at::cuda::getCurrentCUDAStream());
  launch_check();
  return std::make_tuple(output, inverse_rms);
}

std::tuple<Tensor, Tensor> rmsnorm_backward_hip(Tensor grad_output, Tensor x, Tensor scale,
                                                Tensor inverse_rms, bool compute_scale_grad) {
  rmsnorm_detail::check_rmsnorm_inputs(x, scale);
  f32(grad_output);
  f32(inverse_rms);
  same_device(x, {grad_output, inverse_rms});
  TORCH_CHECK(grad_output.sizes() == x.sizes(), "RMSNorm grad_output must have the input shape");
  const int64_t width = x.size(-1);
  const int64_t rows = x.numel() / width;
  TORCH_CHECK(inverse_rms.dim() == 1 && inverse_rms.size(0) == rows,
              "RMSNorm saved inverse_rms has an invalid shape");
  const bool has_scale = scale.numel() != 0;
  TORCH_CHECK(!compute_scale_grad || has_scale,
              "cannot compute a scale gradient when scale is omitted");
  Tensor grad_x = torch::empty_like(x);
  Tensor grad_scale = compute_scale_grad ? torch::zeros({width}, x.options())
                                         : torch::empty({0}, x.options());
  if (rows == 0) return std::make_tuple(grad_x, grad_scale);
  rmsnorm_detail::check_grid_size(rows);
  c10::cuda::CUDAGuard guard(x.device());
  rmsnorm::launch_backward(grad_output.data_ptr<float>(), x.data_ptr<float>(),
                           scale.data_ptr<float>(), inverse_rms.data_ptr<float>(),
                           grad_x.data_ptr<float>(), grad_scale.data_ptr<float>(), rows,
                           width, has_scale, compute_scale_grad,
                           at::cuda::getCurrentCUDAStream());
  launch_check();
  return std::make_tuple(grad_x, grad_scale);
}

// --- GIE zonal scatter -------------------------------------------------------
Tensor gie_zonal_scatter_forward_hip(Tensor zonal, Tensor radial, Tensor dst,
                                     Tensor radial_slot, Tensor inv_sqrt_deg) {
  gie_detail::check_gie_inputs(zonal, radial, dst, radial_slot, inv_sqrt_deg);
  const int64_t n_edges = zonal.size(0);
  const int64_t n_rows = zonal.size(1);
  const int64_t n_radial = radial.size(1);
  const int64_t channels = radial.size(2);
  const int64_t n_nodes = inv_sqrt_deg.size(0);
  Tensor output = torch::zeros({n_nodes, n_rows + 1, channels}, zonal.options());
  const int64_t work_items = gie_detail::check_work_size(n_edges, n_rows, channels);
  if (work_items == 0) return output;
  c10::cuda::CUDAGuard guard(zonal.device());
  gie::launch_forward(zonal.data_ptr<float>(), radial.data_ptr<float>(),
                      dst.data_ptr<int64_t>(), radial_slot.data_ptr<int64_t>(),
                      inv_sqrt_deg.data_ptr<float>(), output.data_ptr<float>(), n_edges,
                      n_rows, n_radial, channels, n_nodes,
                      at::cuda::getCurrentCUDAStream());
  launch_check();
  return output;
}

std::tuple<Tensor, Tensor, Tensor> gie_zonal_scatter_backward_hip(
    Tensor grad_output, Tensor zonal, Tensor radial, Tensor dst, Tensor radial_slot,
    Tensor inv_sqrt_deg) {
  gie_detail::check_gie_inputs(zonal, radial, dst, radial_slot, inv_sqrt_deg);
  f32(grad_output);
  same_device(zonal, {grad_output});
  const int64_t n_edges = zonal.size(0);
  const int64_t n_rows = zonal.size(1);
  const int64_t n_radial = radial.size(1);
  const int64_t channels = radial.size(2);
  const int64_t n_nodes = inv_sqrt_deg.size(0);
  TORCH_CHECK(grad_output.dim() == 3 && grad_output.size(0) == n_nodes &&
                  grad_output.size(1) == n_rows + 1 && grad_output.size(2) == channels,
              "GIE grad_output must have shape (n_nodes, n_rows + 1, channels)");
  Tensor grad_zonal = torch::zeros_like(zonal);
  Tensor grad_radial = torch::zeros_like(radial);
  Tensor grad_inv_sqrt_deg = torch::zeros_like(inv_sqrt_deg);
  const int64_t work_items = gie_detail::check_work_size(n_edges, n_rows, channels);
  if (work_items == 0)
    return std::make_tuple(grad_zonal, grad_radial, grad_inv_sqrt_deg);
  TORCH_CHECK(n_nodes <= static_cast<int64_t>(std::numeric_limits<unsigned int>::max()),
              "GIE node count exceeds the HIP grid limit");
  Tensor pre_norm = torch::zeros_like(grad_output);
  c10::cuda::CUDAGuard guard(zonal.device());
  gie::launch_backward(grad_output.data_ptr<float>(), zonal.data_ptr<float>(),
                       radial.data_ptr<float>(), dst.data_ptr<int64_t>(),
                       radial_slot.data_ptr<int64_t>(), inv_sqrt_deg.data_ptr<float>(),
                       grad_zonal.data_ptr<float>(), grad_radial.data_ptr<float>(),
                       grad_inv_sqrt_deg.data_ptr<float>(), pre_norm.data_ptr<float>(),
                       n_edges, n_rows, n_radial, channels, n_nodes,
                       at::cuda::getCurrentCUDAStream());
  launch_check();
  return std::make_tuple(grad_zonal, grad_radial, grad_inv_sqrt_deg);
}

// --- segment sum -------------------------------------------------------------
Tensor segment_sum_forward_hip(Tensor src, Tensor offsets,
                               c10::optional<Tensor> edge_scale,
                               c10::optional<Tensor> node_scale,
                               c10::optional<Tensor> order) {
  segment_sum_detail::check_segment_sum_inputs(src, offsets, edge_scale, node_scale, order);
  const int64_t edges = src.size(0);
  const int64_t channels = src.size(1);
  const int64_t nodes = offsets.size(0) - 1;
  Tensor out = torch::empty({nodes, channels}, src.options());
  if (nodes == 0) return out;
  if (edges == 0) {
    out.zero_();
    return out;
  }
  const float* edge_scale_ptr = edge_scale.has_value() ? edge_scale->data_ptr<float>() : nullptr;
  const float* node_scale_ptr = node_scale.has_value() ? node_scale->data_ptr<float>() : nullptr;
  const int64_t* order_ptr = order.has_value() ? order->data_ptr<int64_t>() : nullptr;
  c10::cuda::CUDAGuard guard(src.device());
  segment_sum::launch_forward(src.data_ptr<float>(), edge_scale_ptr,
                              offsets.data_ptr<int64_t>(), order_ptr, node_scale_ptr,
                              out.data_ptr<float>(), nodes, channels,
                              at::cuda::getCurrentCUDAStream());
  launch_check();
  return out;
}

std::tuple<Tensor, Tensor> segment_sum_backward_hip(
    Tensor grad_out, Tensor src, Tensor dst, Tensor offsets,
    c10::optional<Tensor> edge_scale, c10::optional<Tensor> node_scale,
    bool want_node_scale_grad, c10::optional<Tensor> order) {
  segment_sum_detail::check_segment_sum_inputs(src, offsets, edge_scale, node_scale, order);
  f32(grad_out);
  const int64_t edges = src.size(0);
  const int64_t channels = src.size(1);
  const int64_t nodes = offsets.size(0) - 1;
  TORCH_CHECK(grad_out.dim() == 2 && grad_out.size(0) == nodes && grad_out.size(1) == channels,
              "segment sum grad_out must have shape (n_nodes, channels)");
  segment_sum_detail::check_edges(dst, edges, "segment sum dst");
  same_device(src, {grad_out, dst});
  Tensor grad_src = torch::empty_like(src);
  if (edges == 0) return std::make_tuple(grad_src, Tensor());
  const float* edge_scale_ptr = edge_scale.has_value() ? edge_scale->data_ptr<float>() : nullptr;
  const float* node_scale_ptr = node_scale.has_value() ? node_scale->data_ptr<float>() : nullptr;
  const int64_t* order_ptr = order.has_value() ? order->data_ptr<int64_t>() : nullptr;
  c10::cuda::CUDAGuard guard(src.device());
  segment_sum::launch_grad_src(grad_out.data_ptr<float>(), edge_scale_ptr, node_scale_ptr,
                               dst.data_ptr<int64_t>(), grad_src.data_ptr<float>(), edges,
                               channels, at::cuda::getCurrentCUDAStream());
  launch_check();
  if (!want_node_scale_grad || node_scale_ptr == nullptr) return std::make_tuple(grad_src, Tensor());
  Tensor grad_node_scale = torch::empty_like(*node_scale);
  segment_sum::launch_grad_node_scale(grad_out.data_ptr<float>(), src.data_ptr<float>(),
                                      edge_scale_ptr, offsets.data_ptr<int64_t>(), order_ptr,
                                      grad_node_scale.data_ptr<float>(), nodes, channels,
                                      at::cuda::getCurrentCUDAStream());
  launch_check();
  return std::make_tuple(grad_src, grad_node_scale);
}

// --- segment softmax ---------------------------------------------------------
std::tuple<Tensor, Tensor> segment_softmax_forward_hip(
    Tensor logit, Tensor env, Tensor offsets, c10::optional<Tensor> null_logit,
    c10::optional<Tensor> order) {
  segment_softmax_detail::check_softmax_inputs(logit, env, offsets, order);
  const int64_t edges = logit.size(0);
  const int64_t channels = logit.size(1);
  const int64_t nodes = offsets.size(0) - 1;
  segment_softmax_detail::check_null(null_logit, nodes, channels, "segment softmax null_logit");
  if (null_logit.has_value()) same_device(logit, {*null_logit});
  Tensor alpha = torch::empty({edges, channels}, logit.options());
  Tensor null_alpha;
  if (null_logit.has_value()) null_alpha = torch::empty({nodes, channels}, logit.options());
  if (nodes == 0) return std::make_tuple(alpha, null_alpha);
  if (edges == 0) {
    if (null_alpha.defined()) null_alpha.zero_();
    return std::make_tuple(alpha, null_alpha);
  }
  c10::cuda::CUDAGuard guard(logit.device());
  const int64_t* order_ptr = order.has_value() ? order->data_ptr<int64_t>() : nullptr;
  const float* null_ptr = null_logit.has_value() ? null_logit->data_ptr<float>() : nullptr;
  segment_softmax::launch_forward(logit.data_ptr<float>(), env.data_ptr<float>(),
                                  offsets.data_ptr<int64_t>(), order_ptr, null_ptr,
                                  alpha.data_ptr<float>(),
                                  null_alpha.defined() ? null_alpha.data_ptr<float>() : nullptr,
                                  nodes, channels, at::cuda::getCurrentCUDAStream());
  launch_check();
  return std::make_tuple(alpha, null_alpha);
}

std::tuple<Tensor, Tensor, Tensor> segment_softmax_backward_hip(
    Tensor alpha, Tensor grad_alpha, Tensor env, Tensor offsets,
    c10::optional<Tensor> null_alpha, c10::optional<Tensor> grad_null_alpha,
    c10::optional<Tensor> order) {
  segment_softmax_detail::check_softmax_inputs(alpha, env, offsets, order);
  f32(grad_alpha);
  const int64_t edges = alpha.size(0);
  const int64_t channels = alpha.size(1);
  const int64_t nodes = offsets.size(0) - 1;
  TORCH_CHECK(grad_alpha.sizes() == alpha.sizes(), "segment softmax grad_alpha must match alpha");
  same_device(alpha, {grad_alpha});
  const bool has_null = null_alpha.has_value();
  TORCH_CHECK(has_null == grad_null_alpha.has_value(),
              "segment softmax requires null_alpha and grad_null_alpha together");
  if (has_null) {
    segment_softmax_detail::check_null(null_alpha, nodes, channels, "segment softmax null_alpha");
    segment_softmax_detail::check_null(grad_null_alpha, nodes, channels,
                                       "segment softmax grad_null_alpha");
    same_device(alpha, {*null_alpha, *grad_null_alpha});
  }
  Tensor grad_logit = torch::empty_like(alpha);
  Tensor grad_null_logit;
  if (has_null) grad_null_logit = torch::empty({nodes, channels}, alpha.options());
  Tensor grad_env = torch::empty({edges}, alpha.options());
  if (nodes == 0) return std::make_tuple(grad_logit, grad_null_logit, grad_env);
  if (edges == 0) {
    if (grad_null_logit.defined()) grad_null_logit.zero_();
    return std::make_tuple(grad_logit, grad_null_logit, grad_env);
  }
  const int64_t* order_ptr = order.has_value() ? order->data_ptr<int64_t>() : nullptr;
  c10::cuda::CUDAGuard guard(alpha.device());
  segment_softmax::launch_backward_logit(
      alpha.data_ptr<float>(), has_null ? null_alpha->data_ptr<float>() : nullptr,
      grad_alpha.data_ptr<float>(), has_null ? grad_null_alpha->data_ptr<float>() : nullptr,
      offsets.data_ptr<int64_t>(), order_ptr, grad_logit.data_ptr<float>(),
      has_null ? grad_null_logit.data_ptr<float>() : nullptr, nodes, channels,
      at::cuda::getCurrentCUDAStream());
  launch_check();
  segment_softmax::launch_backward_env(grad_logit.data_ptr<float>(), env.data_ptr<float>(),
                                       grad_env.data_ptr<float>(), edges, channels,
                                       at::cuda::getCurrentCUDAStream());
  launch_check();
  return std::make_tuple(grad_logit, grad_null_logit, grad_env);
}

// --- force assembly ----------------------------------------------------------
std::tuple<Tensor, Tensor> force_assembly_hip(Tensor grad_edge, Tensor edge_vec,
                                              Tensor dst_offsets, Tensor src_offsets,
                                              Tensor src_order,
                                              c10::optional<Tensor> dst_order) {
  f32(grad_edge);
  f32(edge_vec);
  TORCH_CHECK(grad_edge.dim() == 2 && grad_edge.size(1) == 3,
              "force assembly grad_edge must have shape (n_edges, 3)");
  const int64_t edges = grad_edge.size(0);
  TORCH_CHECK(edge_vec.sizes() == grad_edge.sizes(), "force assembly edge_vec must match grad_edge");
  force_assembly_detail::check_offsets(dst_offsets, "force assembly dst_offsets");
  force_assembly_detail::check_offsets(src_offsets, "force assembly src_offsets");
  force_assembly_detail::check_permutation(src_order, edges, "force assembly src_order");
  force_assembly_detail::check_permutation(dst_order, edges, "force assembly dst_order");
  TORCH_CHECK(dst_offsets.size(0) == src_offsets.size(0),
              "force assembly offsets must describe the same atom count");
  const int64_t nodes = dst_offsets.size(0) - 1;
  TORCH_CHECK(nodes > 0, "force assembly requires at least one atom");
  same_device(grad_edge, {edge_vec, dst_offsets, src_offsets, src_order});
  if (dst_order.has_value()) same_device(grad_edge, {*dst_order});
  Tensor force = torch::empty({nodes, 3}, grad_edge.options());
  Tensor virial = torch::empty({nodes, 9}, grad_edge.options());
  if (edges == 0) {
    force.zero_();
    virial.zero_();
    return std::make_tuple(force, virial);
  }
  c10::cuda::CUDAGuard guard(grad_edge.device());
  force_assembly::launch_force_assembly(
      grad_edge.data_ptr<float>(), edge_vec.data_ptr<float>(),
      dst_order.has_value() ? dst_order->data_ptr<int64_t>() : nullptr,
      src_order.data_ptr<int64_t>(), src_offsets.data_ptr<int64_t>(),
      dst_offsets.data_ptr<int64_t>(), force.data_ptr<float>(), virial.data_ptr<float>(),
      nodes, at::cuda::getCurrentCUDAStream());
  launch_check();
  return std::make_tuple(force, virial);
}

// --- edge combine ------------------------------------------------------------
Tensor edge_combine_hip(std::vector<Tensor> factors, std::vector<int64_t> modes,
                        std::vector<double> coefficients, std::vector<int64_t> term_starts,
                        std::vector<int64_t> term_counts, int64_t edges, int64_t rows,
                        int64_t channels) {
  const size_t terms = coefficients.size();
  TORCH_CHECK(terms > 0, "edge_combine needs at least one term");
  TORCH_CHECK(terms <= edge_combine::kMaxTerms, "edge_combine supports at most ",
              edge_combine::kMaxTerms, " terms");
  TORCH_CHECK(!factors.empty(), "edge_combine needs at least one factor");
  TORCH_CHECK(factors.size() <= edge_combine::kMaxFactors, "edge_combine supports at most ",
              edge_combine::kMaxFactors, " factors");
  TORCH_CHECK(modes.size() == factors.size(), "edge_combine modes must match the factor count");
  TORCH_CHECK(term_starts.size() == terms && term_counts.size() == terms,
              "edge_combine term tables must match the term count");
  TORCH_CHECK(edges > 0 && rows > 0, "edge_combine needs a non-empty edge stream");
  TORCH_CHECK(channels > 0 && channels % 4 == 0,
              "edge_combine channels must be a positive multiple of 4");
  const auto device = factors.front().device();
  edge_combine::Params params{};
  params.terms = static_cast<int>(terms);
  params.edges = edges;
  params.rows = rows;
  params.channels = channels;
  params.groups = channels / 4;
  for (size_t index = 0; index < factors.size(); ++index) {
    const auto& factor = factors[index];
    TORCH_CHECK(factor.device() == device, "edge_combine factors must share a device");
    const int mode = static_cast<int>(modes[index]);
    TORCH_CHECK(mode >= edge_combine::kModeFull && mode <= edge_combine::kModeScalar,
                "edge_combine got an unknown broadcast mode ", mode);
    edge_combine_detail::check_factor(factor, mode, edges, rows, channels);
    params.ptr[index] = factor.data_ptr<float>();
    params.mode[index] = mode;
  }
  for (size_t term = 0; term < terms; ++term) {
    const int64_t start = term_starts[term];
    const int64_t count = term_counts[term];
    TORCH_CHECK(start >= 0 && count > 0 && start + count <= static_cast<int64_t>(factors.size()),
                "edge_combine term ", term, " references missing factors");
    params.term_start[term] = static_cast<int>(start);
    params.term_count[term] = static_cast<int>(count);
    params.coef[term] = static_cast<float>(coefficients[term]);
  }
  Tensor out = torch::empty({edges, rows, channels}, factors.front().options());
  c10::cuda::CUDAGuard guard(device);
  edge_combine::launch_edge_combine(params, out.data_ptr<float>(),
                                    at::cuda::getCurrentCUDAStream());
  launch_check();
  return out;
}

// --- slot ops ----------------------------------------------------------------
Tensor slot_pack_scale_hip(Tensor src, Tensor slot, c10::optional<Tensor> scale) {
  f32(src);
  TORCH_CHECK(src.dim() == 3, "slot pack src must have shape (n_edges, rows_in, channels)");
  const int64_t edges = src.size(0);
  const int64_t rows_in = src.size(1);
  const int64_t channels = src.size(2);
  TORCH_CHECK(channels > 0, "slot pack requires at least one channel");
  const int64_t rows_out = slot.defined() ? slot.size(0) : 0;
  slot_ops_detail::check_slot(slot, rows_out);
  TORCH_CHECK(rows_out > 0, "slot pack requires at least one output row");
  if (scale.has_value()) {
    f32(*scale);
    TORCH_CHECK(scale->dim() == 3 && scale->size(0) == edges && scale->size(1) == rows_out &&
                    scale->size(2) == channels,
                "slot pack scale must have shape (n_edges, rows_out, channels)");
    same_device(src, {*scale});
  }
  same_device(src, {slot});
  Tensor out = torch::empty({edges, rows_out, channels}, src.options());
  const int64_t work_items = edges * rows_out * channels;
  if (work_items == 0) return out;
  const float* scale_ptr = scale.has_value() ? scale->data_ptr<float>() : nullptr;
  c10::cuda::CUDAGuard guard(src.device());
  slot_ops::launch_slot_pack_scale(src.data_ptr<float>(), slot.data_ptr<int64_t>(), scale_ptr,
                                   out.data_ptr<float>(), edges, rows_in, rows_out, channels,
                                   at::cuda::getCurrentCUDAStream());
  launch_check();
  return out;
}

Tensor slot_reduce_hip(Tensor src, c10::optional<Tensor> weight) {
  f32(src);
  TORCH_CHECK(src.dim() == 3, "slot reduce src must have shape (n_edges, rows, channels)");
  const int64_t edges = src.size(0);
  const int64_t rows = src.size(1);
  const int64_t channels = src.size(2);
  TORCH_CHECK(rows > 0, "slot reduce requires at least one row");
  TORCH_CHECK(channels > 0, "slot reduce requires at least one channel");
  if (weight.has_value()) {
    f32(*weight);
    TORCH_CHECK(weight->dim() == 2 && weight->size(0) == edges && weight->size(1) == rows,
                "slot reduce weight must have shape (n_edges, rows)");
    same_device(src, {*weight});
  }
  Tensor out = torch::empty({edges, channels}, src.options());
  if (edges == 0) return out;
  const float* weight_ptr = weight.has_value() ? weight->data_ptr<float>() : nullptr;
  c10::cuda::CUDAGuard guard(src.device());
  slot_ops::launch_slot_reduce(src.data_ptr<float>(), weight_ptr, out.data_ptr<float>(), edges,
                               rows, channels, at::cuda::getCurrentCUDAStream());
  launch_check();
  return out;
}

// --- monomial runs -----------------------------------------------------------
Tensor monomial_runs_hip(Tensor q, Tensor exps, Tensor coeff) {
  f32(q);
  f32(coeff);
  TORCH_CHECK(exps.scalar_type() == torch::kChar && exps.dim() == 2 && exps.size(1) == 4,
              "monomial exponents must be an int8 (M, 4) table");
  TORCH_CHECK(q.dim() == 2 && q.size(1) == 4, "quaternions must be (E, 4)");
  TORCH_CHECK(coeff.dim() == 2 && coeff.size(1) == exps.size(0),
              "the run coefficient table must be (NW, M)");
  TORCH_CHECK(exps.is_contiguous() && coeff.is_contiguous(), "the monomial tables must be contiguous");
  same_device(q, {coeff});
  const at::cuda::OptionalCUDAGuard guard(q.device());
  const int64_t edges = q.size(0);
  const int n_mono = static_cast<int>(exps.size(0));
  const int n_runs = static_cast<int>(coeff.size(0));
  auto runs = torch::empty({edges, n_runs}, q.options());
  monomial::launch_runs(q.data_ptr<float>(), exps.data_ptr<signed char>(),
                        coeff.data_ptr<float>(), runs.data_ptr<float>(), edges, n_mono,
                        n_runs, at::cuda::getCurrentCUDAStream());
  launch_check();
  return runs;
}

Tensor monomial_runs_backward_hip(Tensor grad_runs, Tensor q, Tensor dexp, Tensor dcoeff) {
  f32(grad_runs);
  f32(q);
  f32(dcoeff);
  TORCH_CHECK(dexp.scalar_type() == torch::kChar && dexp.dim() == 2 && dexp.size(1) == 4,
              "derivative exponents must be an int8 (M', 4) table");
  TORCH_CHECK(dcoeff.dim() == 3 && dcoeff.size(0) == grad_runs.size(1) &&
                  dcoeff.size(1) == 4 && dcoeff.size(2) == dexp.size(0),
              "the derivative coefficients must be (NW, 4, M')");
  TORCH_CHECK(grad_runs.size(0) == q.size(0), "one run cotangent row per edge");
  TORCH_CHECK(dexp.is_contiguous() && dcoeff.is_contiguous(),
              "the derivative tables must be contiguous");
  same_device(q, {grad_runs, dcoeff});
  const at::cuda::OptionalCUDAGuard guard(q.device());
  const int64_t edges = q.size(0);
  const int n_runs = static_cast<int>(grad_runs.size(1));
  const int n_mono_d = static_cast<int>(dexp.size(0));
  auto g_quat = torch::empty_like(q);
  monomial::launch_runs_backward(grad_runs.data_ptr<float>(), q.data_ptr<float>(),
                                 dexp.data_ptr<signed char>(), dcoeff.data_ptr<float>(),
                                 g_quat.data_ptr<float>(), edges, n_mono_d, n_runs,
                                 at::cuda::getCurrentCUDAStream());
  launch_check();
  return g_quat;
}

// --- block-diagonal GEMM -----------------------------------------------------
Tensor blockdiag_gemm_hip(Tensor x, Tensor weights, Tensor offsets) {
  f32(x);
  same_device(x, {weights, offsets});
  const at::cuda::OptionalCUDAGuard guard(x.device());
  auto p = blockdiag_detail::plan(weights, offsets, x);
  auto out = torch::zeros_like(x);
  blockdiag::launch_forward(
      x.data_ptr<float>(),
      reinterpret_cast<const float* const*>(p.pointers_t.data_ptr<int64_t>()),
      p.offsets_t.data_ptr<int64_t>(), p.sizes_t.data_ptr<int>(), out.data_ptr<float>(),
      x.size(0), static_cast<int>(p.sizes.size()), p.total_rows,
      at::cuda::getCurrentCUDAStream());
  launch_check();
  return out;
}

Tensor blockdiag_gemm_backward_hip(Tensor grad_out, Tensor weights, Tensor offsets) {
  f32(grad_out);
  same_device(grad_out, {weights, offsets});
  const at::cuda::OptionalCUDAGuard guard(grad_out.device());
  auto p = blockdiag_detail::plan(weights, offsets, grad_out);
  auto grad_x = torch::zeros_like(grad_out);
  blockdiag::launch_backward(
      grad_out.data_ptr<float>(),
      reinterpret_cast<const float* const*>(p.pointers_t.data_ptr<int64_t>()),
      p.offsets_t.data_ptr<int64_t>(), p.sizes_t.data_ptr<int>(), grad_x.data_ptr<float>(),
      grad_out.size(0), static_cast<int>(p.sizes.size()), p.total_rows,
      at::cuda::getCurrentCUDAStream());
  launch_check();
  return grad_x;
}

// --- SO(2) convolution -------------------------------------------------------
Tensor so2_conv_hip(Tensor x, Tensor src, Tensor rot, Tensor rot_t, Tensor kc, Tensor alpha) {
  f32(x);
  f32(rot);
  f32(rot_t);
  f32(kc);
  f32(alpha);
  TORCH_CHECK(src.scalar_type() == torch::kLong && src.is_contiguous(),
              "src must be a contiguous int64 (E,) vector");
  TORCH_CHECK(x.dim() == 3, "x must be (n_node, dim, channels)");
  TORCH_CHECK(rot.dim() == 3 && rot_t.dim() == 3,
              "rot and rot_t must be (E, red, dim) and (E, dim, red)");
  TORCH_CHECK(kc.dim() == 5, "kc must be (E, layers, 2, red, red)");
  const long edges = src.size(0);
  const int dim = static_cast<int>(rot.size(2));
  const int red = static_cast<int>(rot.size(1));
  const int layers = static_cast<int>(kc.size(1));
  const int channels = static_cast<int>(x.size(2));
  TORCH_CHECK(rot_t.size(1) == dim && rot_t.size(2) == red,
              "rot_t must be the transpose of rot");
  TORCH_CHECK(rot.size(0) == edges && rot_t.size(0) == edges && kc.size(0) == edges &&
                  alpha.size(0) == edges,
              "every per-edge tensor must have one row per edge");
  TORCH_CHECK(kc.size(2) == 2 && kc.size(3) == red && kc.size(4) == red,
              "kc must hold a content and a gate kernel of (red, red)");
  TORCH_CHECK(dim <= ops::so2::kMaxDim && red <= ops::so2::kMaxRed,
              "this kernel supports dim, red <= ", ops::so2::kMaxDim);
  TORCH_CHECK(channels <= 64, "one lane per channel requires channels <= 64, got ", channels);
  same_device(x, {rot, rot_t, kc, alpha});
  const at::cuda::OptionalCUDAGuard guard(x.device());
  auto msg = torch::zeros({edges, dim, channels}, x.options());
  if (edges == 0) return msg;
  so2_conv::launch_so2_conv(x.data_ptr<float>(), src.data_ptr<long>(), rot.data_ptr<float>(),
                            rot_t.data_ptr<float>(), kc.data_ptr<float>(),
                            alpha.data_ptr<float>(), msg.data_ptr<float>(), edges, dim, red,
                            layers, channels, at::cuda::getCurrentCUDAStream());
  launch_check();
  return msg;
}

#endif  // __HIP_DEVICE_COMPILE__
