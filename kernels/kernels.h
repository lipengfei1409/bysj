// The torch entry points for the kernels under `kernels/`.
//
// Each kernel's definition lives in `kernels/<name>/<name>.cpp` -- the device kernels,
// the torch entry point and the Python binding together -- and this header only
// declares them, so `csrc/bindings.cpp` can reference the symbols without including the
// kernels.  A new kernel adds its declarations here and its `.cpp` under
// `kernels/<name>/`.
#pragma once

#include <torch/extension.h>
using Tensor = torch::Tensor;

std::tuple<Tensor, Tensor> rmsnorm_forward_hip(Tensor x, Tensor scale, double eps);

std::tuple<Tensor, Tensor> rmsnorm_backward_hip(Tensor grad_output, Tensor x, Tensor scale,
                                                Tensor inverse_rms,
                                                bool compute_scale_grad);

Tensor gie_zonal_scatter_forward_hip(Tensor zonal, Tensor radial, Tensor dst,
                                     Tensor radial_slot, Tensor inv_sqrt_deg);

std::tuple<Tensor, Tensor, Tensor> gie_zonal_scatter_backward_hip(
    Tensor grad_output, Tensor zonal, Tensor radial, Tensor dst, Tensor radial_slot,
    Tensor inv_sqrt_deg);

Tensor segment_sum_forward_hip(Tensor src, Tensor offsets,
                               c10::optional<Tensor> edge_scale,
                               c10::optional<Tensor> node_scale,
                               c10::optional<Tensor> order);

std::tuple<Tensor, Tensor> segment_sum_backward_hip(
    Tensor grad_out, Tensor src, Tensor dst, Tensor offsets,
    c10::optional<Tensor> edge_scale, c10::optional<Tensor> node_scale,
    bool want_node_scale_grad, c10::optional<Tensor> order);

std::tuple<Tensor, Tensor> segment_softmax_forward_hip(
    Tensor logit, Tensor env, Tensor offsets, c10::optional<Tensor> null_logit,
    c10::optional<Tensor> order);

std::tuple<Tensor, Tensor, Tensor> segment_softmax_backward_hip(
    Tensor alpha, Tensor grad_alpha, Tensor env, Tensor offsets,
    c10::optional<Tensor> null_alpha, c10::optional<Tensor> grad_null_alpha,
    c10::optional<Tensor> order);

std::tuple<Tensor, Tensor> force_assembly_hip(Tensor grad_edge, Tensor edge_vec,
                                              Tensor dst_offsets, Tensor src_offsets,
                                              Tensor src_order,
                                              c10::optional<Tensor> dst_order);

Tensor edge_combine_hip(std::vector<Tensor> factors, std::vector<int64_t> modes,
                        std::vector<double> coefficients,
                        std::vector<int64_t> term_starts,
                        std::vector<int64_t> term_counts, int64_t edges, int64_t rows,
                        int64_t channels);

Tensor slot_pack_scale_hip(Tensor src, Tensor slot, c10::optional<Tensor> scale);

Tensor slot_reduce_hip(Tensor src, c10::optional<Tensor> weight);

Tensor monomial_runs_hip(Tensor q, Tensor exps, Tensor coeff);

Tensor monomial_runs_backward_hip(Tensor grad_runs, Tensor q, Tensor dexp,
                                  Tensor dcoeff);

Tensor blockdiag_gemm_hip(Tensor x, Tensor weights, Tensor offsets);

Tensor blockdiag_gemm_backward_hip(Tensor grad_out, Tensor weights, Tensor offsets);

Tensor so2_conv_hip(Tensor x, Tensor src, Tensor rot, Tensor rot_t, Tensor kc,
                    Tensor alpha);

//: The ordinary dense GEMM; defined in `kernels/gemm/gemm.cpp`.
Tensor gemm_dense_hip(Tensor a, Tensor b, Tensor c, Tensor d);

// The Python bindings: every kernel registers its own entry points in its own `.cpp`,
// and this header aggregates them so the extension's single PYBIND11_MODULE
// (`csrc/bindings.cpp`) can call each one.
void rmsnorm_bind(pybind11::module& m);
void gie_bind(pybind11::module& m);
void segment_sum_bind(pybind11::module& m);
void segment_softmax_bind(pybind11::module& m);
void force_assembly_bind(pybind11::module& m);
void slot_ops_bind(pybind11::module& m);
void monomial_bind(pybind11::module& m);
void blockdiag_bind(pybind11::module& m);
void so2_conv_bind(pybind11::module& m);
void edge_combine_bind(pybind11::module& m);
void gemm_bind(pybind11::module& m);
