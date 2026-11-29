// A standalone fused quaternion monomial basis for the DCU (gfx928): the device
// kernels and plain-pointer launch functions, with no torch.  The torch binding
// lives in `kernels/kernels.h`.
//
//   forward:  runs[e, nw] = sum_m M[e, m] * coeff[nw, m]
//             M[e, m]      = prod_c q[e, c] ^ exps[m, c]    (exponents from a table)
//
//   backward: g_quat[e, i] = sum_m' monomial(qe, dexp[m'])
//                          * sum_nw g_runs[e, nw] * dcoeff[nw, i, m']
//
// No power table, no design matrix, no scan: the exponents are a table the caller
// owns, so a different degree is a different table rather than a different kernel,
// and the monomials are evaluated in registers.  One thread per (edge, nw) forward
// and per (edge, i) backward.
#pragma once

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>

namespace monomial {

constexpr unsigned int kThreads = 256;

__device__ __forceinline__ float monomial(const float* q, const signed char* exps) {
  float value = 1.0f;
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    const int e = exps[c];
    const float base = q[c];
    for (int p = 0; p < e; ++p) {
      value *= base;
    }
  }
  return value;
}

__global__ void runs_kernel(const float* __restrict__ q,
                            const signed char* __restrict__ exps,
                            const float* __restrict__ coeff,
                            float* __restrict__ runs,
                            long edges, int n_mono, int n_runs) {
  const long idx = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= edges * n_runs) {
    return;
  }
  const long edge = idx / n_runs;
  const int nw = static_cast<int>(idx - edge * n_runs);
  const float* qe = q + edge * 4;
  const float* row = coeff + static_cast<long>(nw) * n_mono;
  float acc = 0.0f;
  for (int m = 0; m < n_mono; ++m) {
    acc = fmaf(monomial(qe, exps + m * 4), row[m], acc);
  }
  runs[idx] = acc;
}

__global__ void quat_grad_kernel(const float* __restrict__ g_runs,
                                 const float* __restrict__ q,
                                 const signed char* __restrict__ dexp,
                                 const float* __restrict__ dcoeff,
                                 float* __restrict__ g_quat,
                                 long edges, int n_mono_d, int n_runs) {
  const long idx = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= edges * 4) {
    return;
  }
  const long edge = idx / 4;
  const int i = static_cast<int>(idx - edge * 4);
  const float* qe = q + edge * 4;
  const float* gr = g_runs + edge * n_runs;

  // partial[m'] = sum_nw g_runs[nw] * dcoeff[nw, i, m']
  // computed one m' at a time so the run cotangent is read once per thread.
  float acc = 0.0f;
  for (int m = 0; m < n_mono_d; ++m) {
    // Strided access: dcoeff is (n_runs, 4, n_mono_d), so the runs are the
    // outer axis and the m-contiguous read is per (nw, i).
    const float* col = dcoeff + (static_cast<long>(i) * n_mono_d) + m;
    float partial = 0.0f;
    for (int nw = 0; nw < n_runs; ++nw) {
      partial = fmaf(gr[nw], col[static_cast<long>(nw) * 4 * n_mono_d], partial);
    }
    acc = fmaf(partial, monomial(qe, dexp + m * 4), acc);
  }
  g_quat[idx] = acc;
}

//: runs[e, nw] = sum_m (prod_c q[e,c]^exps[m,c]) * coeff[nw, m], one thread per (e, nw).
inline void launch_runs(const float* q, const signed char* exps, const float* coeff,
                        float* runs, int64_t edges, int n_mono, int n_runs,
                        hipStream_t stream = 0) {
  const int64_t total = edges * n_runs;
  if (total <= 0) return;
  const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
  runs_kernel<<<dim3(blocks), dim3(kThreads), 0, stream>>>(q, exps, coeff, runs, edges,
                                                           n_mono, n_runs);
}

//: g_quat[e, i] = sum_m' monomial(qe, dexp[m']) * sum_nw g_runs[e, nw] * dcoeff[nw, i, m'],
//: one thread per (e, i).
inline void launch_runs_backward(const float* g_runs, const float* q,
                                 const signed char* dexp, const float* dcoeff,
                                 float* g_quat, int64_t edges, int n_mono_d, int n_runs,
                                 hipStream_t stream = 0) {
  const int64_t total = edges * 4;
  if (total <= 0) return;
  const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
  quat_grad_kernel<<<dim3(blocks), dim3(kThreads), 0, stream>>>(g_runs, q, dexp, dcoeff,
                                                                g_quat, edges, n_mono_d,
                                                                n_runs);
}

}  // namespace monomial
