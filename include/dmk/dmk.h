// The persistent GEMM's torch entry points, defined by `dmk/megakernel.h` and
// `dmk/gemm_flat.h`.  The standalone kernels simply never include it: the
// layering here is about who includes what, not about which directory a file
// sits in.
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
