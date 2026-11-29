#pragma once

// The extension's single PYBIND11_MODULE.
//
// Nothing here names a kernel.  Each `kernels/<name>/<name>.cpp` defines
// `<name>_bind(pybind11::module&)` for itself, and the build writes
// `build/kernel_registry.inc` with one `DPA4_KERNEL(<name>)` line per kernel, so
// adding or removing a kernel touches `kernels/` only -- nothing here, and
// nothing else under `include/`, includes anything from `kernels/`.
//
// This header holds the module and pulls in the framework's two implementations
// (`dmk/megakernel.h`, `dmk/gemm_flat.h`).  It is included by exactly one
// translation unit -- `build/extension.cpp`, which `setup.py` generates -- because
// a module definition may appear only once per binary.
#include "dmk/dmk.h"
#include "dmk/gemm_flat.h"
#include "dmk/megakernel.h"
#include "ops.h"

#define DPA4_KERNEL(name) void name##_bind(pybind11::module& m);
#include "kernel_registry.inc"
#undef DPA4_KERNEL

namespace py = pybind11;

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  // The persistent megakernel, which is framework rather than a standalone kernel.
  m.def("dmk_gemm", &dmk_gemm_hip, py::arg("instructions"), py::arg("a"),
        py::arg("b"), py::arg("c"));
  m.def("dmk_gemm_flat", &dmk_gemm_flat_hip, py::arg("instructions"),
        py::arg("a"), py::arg("b"), py::arg("c"));

  // Every standalone kernel, in the order the build discovered them.
#define DPA4_KERNEL(name) name##_bind(m);
#include "kernel_registry.inc"
#undef DPA4_KERNEL
}
