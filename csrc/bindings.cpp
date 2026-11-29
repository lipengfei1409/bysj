#include "ops.h"
//: The torch bindings for every standalone kernel now live in `kernels/kernels.h`;
//: this module registers them (and the persistent GEMM from ops.h).
#include "../kernels/kernels.h"
#include <pybind11/stl.h>

namespace py = pybind11;

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("rmsnorm_forward", &rmsnorm_forward_hip);
  m.def("rmsnorm_backward", &rmsnorm_backward_hip);
  m.def("gie_zonal_scatter_forward", &gie_zonal_scatter_forward_hip);
  m.def("gie_zonal_scatter_backward", &gie_zonal_scatter_backward_hip);
  m.def("segment_sum_forward", &segment_sum_forward_hip,
        py::arg("src"), py::arg("offsets"), py::arg("edge_scale") = py::none(),
        py::arg("node_scale") = py::none(), py::arg("order") = py::none());
  m.def("segment_sum_backward", &segment_sum_backward_hip,
        py::arg("grad_out"), py::arg("src"), py::arg("dst"),
        py::arg("offsets"), py::arg("edge_scale") = py::none(),
        py::arg("node_scale") = py::none(),
        py::arg("want_node_scale_grad") = false, py::arg("order") = py::none());
  m.def("segment_softmax_forward", &segment_softmax_forward_hip,
        py::arg("logit"), py::arg("env"), py::arg("offsets"),
        py::arg("null_logit") = py::none(), py::arg("order") = py::none());
  m.def("segment_softmax_backward", &segment_softmax_backward_hip,
        py::arg("alpha"), py::arg("grad_alpha"), py::arg("env"),
        py::arg("offsets"), py::arg("null_alpha") = py::none(),
        py::arg("grad_null_alpha") = py::none(), py::arg("order") = py::none());
  m.def("force_assembly", &force_assembly_hip, py::arg("grad_edge"),
        py::arg("edge_vec"), py::arg("dst_offsets"), py::arg("src_offsets"),
        py::arg("src_order"), py::arg("dst_order") = py::none());
  m.def("slot_pack_scale", &slot_pack_scale_hip, py::arg("src"),
        py::arg("slot"), py::arg("scale") = py::none());
  m.def("slot_reduce", &slot_reduce_hip, py::arg("src"),
        py::arg("weight") = py::none());
  m.def("monomial_runs", &monomial_runs_hip, py::arg("q"), py::arg("exps"),
        py::arg("coeff"));
  m.def("monomial_runs_backward", &monomial_runs_backward_hip,
        py::arg("grad_runs"), py::arg("q"), py::arg("dexp"), py::arg("dcoeff"));
  m.def("dmk_gemm", &dmk_gemm_hip, py::arg("instructions"), py::arg("a"),
        py::arg("b"), py::arg("c"));
  m.def("so2_conv", &so2_conv_hip, py::arg("x"), py::arg("src"),
        py::arg("rot"), py::arg("rot_t"), py::arg("kc"), py::arg("alpha"));
  m.def("blockdiag_gemm", &blockdiag_gemm_hip, py::arg("x"),
        py::arg("weights"), py::arg("offsets"));
  m.def("blockdiag_gemm_backward", &blockdiag_gemm_backward_hip,
        py::arg("grad_out"), py::arg("weights"), py::arg("offsets"));
  m.def("edge_combine", &edge_combine_hip, py::arg("factors"),
        py::arg("modes"), py::arg("coefficients"), py::arg("term_starts"),
        py::arg("term_counts"), py::arg("edges"), py::arg("rows"),
        py::arg("channels"));
}
