#pragma once
#include <torch/extension.h>
#include <cstdint>
#include <tuple>
#include <vector>

using Tensor = torch::Tensor;

// --- persistent GEMM -------------------------------------------------------
//
// `csrc/dmk/megakernel.cpp`: the one persistent kernel and its launch.  Consumes
// the instruction rows `python/dmk/shard.py` produces and computes
// `C = A @ B` in 16x16 tiles; M, N, K must be multiples of 16.
Tensor dmk_gemm_hip(Tensor instructions, Tensor matrix_a, Tensor matrix_b,
                    Tensor matrix_c);

// Same schedule, same result, executed without the role split: no loader, storer or
// controller wave, cooperative staging, `__syncthreads()` instead of semaphores, and
// a double-buffered k loop (`csrc/dmk/gemm_flat.cpp`).
Tensor dmk_gemm_flat_hip(Tensor instructions, Tensor matrix_a, Tensor matrix_b,
                         Tensor matrix_c);
