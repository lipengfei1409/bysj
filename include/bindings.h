#pragma once

// The extension's single PYBIND11_MODULE.
//
// Nothing here names a kernel.  Each `kernels/<name>/<name>.cpp` defines
// `<name>_bind(pybind11::module&)` for itself, and the build writes
// `build/kernel_registry.inc` with one `DPA4_KERNEL(<name>)` line per kernel, so
// adding or removing a kernel touches `kernels/` only -- nothing here, and
// nothing else under `include/`, includes anything from `kernels/`.
//
// This header is included by exactly one translation unit --
// `build/extension.cpp`, which `setup.py` generates -- because a module
// definition may appear only once per binary.
#include "ops.h"

#define DPA4_KERNEL(name) void name##_bind(pybind11::module& m);
#include "kernel_registry.inc"
#undef DPA4_KERNEL

namespace py = pybind11;

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  // Every standalone kernel, in the order the build discovered them.
#define DPA4_KERNEL(name) name##_bind(m);
#include "kernel_registry.inc"
#undef DPA4_KERNEL
}
