// The one header everything agrees on: torch, and what a tensor is here.
//
// `include/` holds every header in the tree, implementations included: `ops.h`,
// `checks.h`, `ops/**` (the shared operator templates), `dmk/**` (the persistent
// framework) and `bindings.h` (the module).  `kernels/` is one `.cpp` per
// operator.  Kernel entry points are generated into `build/kernel_registry.inc`,
// so nothing here names a kernel.
#pragma once

#include <torch/extension.h>

#include <cstdint>
#include <tuple>
#include <vector>

using Tensor = torch::Tensor;
