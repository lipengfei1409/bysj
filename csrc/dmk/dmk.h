// The persistent GEMM's torch entry points, declared next to the code that
// defines them (`csrc/dmk/megakernel.cpp`, `csrc/dmk/gemm_flat.cpp`) rather than
// in `include/`: `include/` is what the standalone kernels share, and they have
// no business seeing the megakernel.
#pragma once

#include "ops.h"

// Consumes the instruction rows `python/dmk/shard.py` produces and computes
// `C = A @ B` in 16x16 tiles; M, N, K must be multiples of 16.
Tensor dmk_gemm_hip(Tensor instructions, Tensor matrix_a, Tensor matrix_b,
                    Tensor matrix_c);

// Same schedule, same result, executed without the role split: no loader, storer
// or controller wave, cooperative staging, `__syncthreads()` instead of
// semaphores, and a double-buffered k loop.
Tensor dmk_gemm_flat_hip(Tensor instructions, Tensor matrix_a, Tensor matrix_b,
                         Tensor matrix_c);
