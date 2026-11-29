// The one thing `kernels/` and `csrc/` agree on: torch, and what a tensor is here.
//
// `include/` is the only directory both sides may depend on.  A kernel includes
// `"ops.h"`, `"checks.h"` and `"ops/..."` from here and nothing from `csrc/`; the
// extension side includes the same.  Framework declarations (`dmk/`) stay with
// their implementation in `csrc/dmk/`, and kernel entry points are generated into
// `build/kernel_registry.inc` -- so neither side has to know the other's names.
#pragma once

#include <torch/extension.h>

#include <cstdint>
#include <tuple>
#include <vector>

using Tensor = torch::Tensor;
