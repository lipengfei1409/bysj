// The extension's single PYBIND11_MODULE.
//
// Every standalone kernel registers its own Python bindings next to its code in
// `kernels/<name>/<name>.cpp`; this file only calls them, so adding a kernel
// touches its own `.cpp`, its declaration in `kernels/kernels.h`, and this list.
// The persistent GEMM comes from `ops.h` and stays here.
#include "ops.h"
#include "../kernels/kernels.h"

namespace py = pybind11;

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("dmk_gemm", &dmk_gemm_hip, py::arg("instructions"), py::arg("a"),
        py::arg("b"), py::arg("c"));

  rmsnorm_bind(m);
  gie_bind(m);
  segment_sum_bind(m);
  segment_softmax_bind(m);
  force_assembly_bind(m);
  slot_ops_bind(m);
  monomial_bind(m);
  blockdiag_bind(m);
  so2_conv_bind(m);
  edge_combine_bind(m);
  gemm_bind(m);
}
