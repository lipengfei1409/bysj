// Python entry points for the persistent megakernel, and nothing else.
//
// `bindings.cpp` is the full set for this tree; this file exists for builds that
// compile only the framework (`csrc/dmk/`) and none of the standalone kernels, so
// that the pybind module still links.  A registration may only name a symbol whose
// translation unit is in the same build, which is why the narrow build needs its
// own module rather than a flag on the full one.
//
// When the standalone kernels come back into the build, switch `setup.py` back to
// `bindings.cpp` -- the two files register the same `dmk_gemm`, so nothing else
// changes.

#include "ops.h"

// The dense GEMM adapter is a header under `kernels/` now (the kernel there also builds
// standalone), so including it here is what compiles `gemm_dense_hip` into the extension.
#include "../kernels/gemm_adapter.h"

#include <torch/extension.h>

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.doc() = "DPA4 native operators: persistent megakernel only";
  m.def("dmk_gemm", &dmk_gemm_hip, py::arg("instructions"), py::arg("a"),
        py::arg("b"), py::arg("c"));
  m.def("dmk_gemm_flat", &dmk_gemm_flat_hip, py::arg("instructions"),
        py::arg("a"), py::arg("b"), py::arg("c"));
  m.def("gemm_dense", &gemm_dense_hip, py::arg("a"), py::arg("b"), py::arg("c"),
        py::arg("d"));
}
