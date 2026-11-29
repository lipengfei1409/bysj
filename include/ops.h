// The one thing `kernels/` and `csrc/` agree on: torch, and what a tensor is here.
//
// `include/` holds every header in the tree, in one place: `ops.h`, `checks.h`,
// `ops/**` (the shared operator templates) and `dmk/**` (the persistent
// framework's).  `csrc/` is implementation only -- .cpp files -- and `kernels/`
// is one .cpp per operator.  Kernel entry points are generated into
// `build/kernel_registry.inc`, so `csrc/` never names a kernel.
#pragma once

#include <torch/extension.h>

#include <cstdint>
#include <tuple>
#include <vector>

using Tensor = torch::Tensor;
