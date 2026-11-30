// The fused grid-pair product behind the grid_net seam (`SO3GridNet._pair_grid` in
// the DeepMD checkout): every grid operator of the model -- the parameter-free node
// product, the single-branch mixer and the polynomial MLP -- evaluates the same
// core expression on coefficient operands:
//
//   lg[n,g,c] = sum_p T[g,p] * left[n,p,c]
//   rg[n,g,c] = sum_p T[g,p] * right[n,p,c]
//   out[n,p,c] = sum_g F[g,p] * lg[n,g,c] * rg[n,g,c]
//
// T is the to-grid projector and F the from-grid one already transposed, so both
// are read row-major by grid point.  The grid field is the reason to fuse: at the
// production shape (G=152, P=48) it is 3.2x the coefficient operands and the eager
// composition materializes it twice plus the pointwise product.  Here it never
// leaves registers: one logical warp owns one (node, 32-channel block) pair, holds
// both coefficient operands and the accumulator in registers, and walks the grid
// points against the two staged projector rows.
//
//   wave split   the hardware wavefront (warpSize = 64 on gfx928) owns one
//                (node, channel block) pair outright: lane = channel, three
//                arrays x P registers per lane, no lane reduction and no shuffle
//                -- correct on any wave width, native on wave64.  A channel
//                block may overrun c_wide (the seam only promises a multiple of
//                32); the overrun lanes load, contribute and store nothing.
//   grid walk    both projectors are staged GB rows at a time (24 KB budget, 64
//                rows at P=48, so 152 rows take three passes); every lane of a
//                wave broadcasts the same staged row, which is conflict-free LDS.
//   numerics     IEEE fp32, the grid sum accumulates in ascending g, matching the
//                upstream CUDA kernel's reproducibility contract.
//
// P is a template parameter; only slot counts whose three P-sized arrays fit the
// register budget are instantiated, and the python shim gates anything else out.

#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdint>

//: Host-only headers, out of the device pass, same as gemm.cpp.
#ifndef __HIP_DEVICE_COMPILE__
#include "ops.h"
#include "checks.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#endif

namespace grid_pair {

constexpr int kWarp = 64;             // hardware wavefront on gfx928 (warpSize):
                                      // one (node, channel block) per warp
constexpr int kThreads = 4 * kWarp;   // four warps per block: one block covers
                                      // all four SIMD units of a CU
constexpr int kWarps = kThreads / kWarp;
constexpr int kRegisterBudget = 150;  // three P-sized arrays must fit
constexpr int kSharedBudget = 24 * 1024;
constexpr int kSlots = 48;            // the one instantiation this build carries

//: Grid rows staged per pass, capped by a fixed shared-memory budget.
constexpr int grid_rows(int p) {
    const int row = p * 2 * static_cast<int>(sizeof(float));
    int rows = 64;
    while (rows > 1 && rows * row > kSharedBudget) {
        rows >>= 1;
    }
    return rows;
}

//: What a launch reads and writes: plain row-major HBM views.
struct GridPairArgs {
    const float* left;    // (n_node, P, c_wide)
    const float* right;   // (n_node, P, c_wide)
    const float* to_grid;    // (n_grid, P)
    const float* from_grid;  // (n_grid, P), the transposed from-grid matrix
    float* out;           // (n_node, P, c_wide)
    int n_node;
    int c_wide;
    int n_grid;
};

//: The whole kernel body, parameterised by the slot count.
//:
//: `__device__`, not `__global__`: a templated *kernel* is registered under a
//: mangled name the runtime failed to resolve at launch, while a plain kernel is
//: registered the way the non-template version always did.  The instantiation is
//: the wrapper below.
template <int P>
__device__ __forceinline__ void grid_pair_body(const GridPairArgs& g) {
    constexpr int SL = P;  // one lane holds all P coefficients of its channel
    constexpr int CPW = kWarp;
    constexpr int GB = grid_rows(P);
    static_assert(3 * SL <= kRegisterBudget,
                  "the P specialization must fit the register budget");
    static_assert(P % 4 == 0, "the projector staging walks float4");

    // Declared as float4 so the staging writes stay 16 B aligned; the dot loop
    // reads the staged rows back through the float view.
    __shared__ float4 sm_t[GB * P / 4];
    __shared__ float4 sm_f[GB * P / 4];

    const int warp = blockIdx.x * kWarps + static_cast<int>(threadIdx.x) / kWarp;
    const int lane = static_cast<int>(threadIdx.x) % kWarp;
    const int chunks = (g.c_wide + CPW - 1) / CPW;
    const bool live = warp < g.n_node * chunks;
    const int node = live ? warp / chunks : 0;
    const int channel = (warp - node * chunks) * CPW + lane;
    // A channel block overruns c_wide when the width is not a multiple of the
    // wavefront (the seam only promises a multiple of 32): the overrun lanes
    // load, contribute and store nothing.
    const bool chan_live = live && channel < g.c_wide;
    const int safe_channel = chan_live ? channel : 0;
    const long base = static_cast<long>(node) * P * g.c_wide + safe_channel;

    // === Step 1. Load this lane's coefficient vectors ===
    float lv[SL];
    float rv[SL];
    float acc[SL];
#pragma unroll
    for (int k = 0; k < SL; ++k) {
        const long at = base + static_cast<long>(k) * g.c_wide;
        lv[k] = chan_live ? g.left[at] : 0.f;
        rv[k] = chan_live ? g.right[at] : 0.f;
        acc[k] = 0.f;
    }

    // === Step 2. Walk the grid one staged block at a time ===
    for (int g0 = 0; g0 < g.n_grid; g0 += GB) {
        const int rows = min(GB, g.n_grid - g0);
        __syncthreads();
        // Stage both projectors, one float4 per slot; every lane of a wave then
        // broadcasts the same row, so the LDS reads are conflict-free.
        for (int i = static_cast<int>(threadIdx.x); i < rows * (P / 4); i += kThreads) {
            const int row = i / (P / 4);
            const int vec = i - row * (P / 4);
            const long src = static_cast<long>(g0 + row) * P + vec * 4;
            sm_t[row * (P / 4) + vec] = *reinterpret_cast<const float4*>(g.to_grid + src);
            sm_f[row * (P / 4) + vec] = *reinterpret_cast<const float4*>(g.from_grid + src);
        }
        __syncthreads();
#pragma unroll 2
        for (int row = 0; row < rows; ++row) {
            const float* t_row = reinterpret_cast<const float*>(sm_t) + row * P;
            const float* f_row = reinterpret_cast<const float*>(sm_f) + row * P;
            float lg = 0.f;
            float rg = 0.f;
#pragma unroll
            for (int k = 0; k < SL; ++k) {
                lg += t_row[k] * lv[k];
                rg += t_row[k] * rv[k];
            }
            const float weight = lg * rg;
#pragma unroll
            for (int k = 0; k < SL; ++k) {
                acc[k] += f_row[k] * weight;
            }
        }
    }

    // === Step 3. Store this lane's slice of the result ===
    if (chan_live) {
#pragma unroll
        for (int k = 0; k < SL; ++k) {
            g.out[base + static_cast<long>(k) * g.c_wide] = acc[k];
        }
    }
}

//: The one kernel.  It is compiled in exactly one translation unit -- this file,
//: by this directory's Makefile or by `setup.py` -- so the symbol is defined once.
__global__ void __launch_bounds__(kThreads)
grid_pair_kernel_48(const GridPairArgs g) {
    grid_pair_body<48>(g);
}

//: The launch function the torch entry point below calls: the grid covers every
//: (node, channel block) pair, four warps per block.
inline void launch(const GridPairArgs& g, hipStream_t stream = 0) {
    const long warps =
        static_cast<long>(g.n_node) * ((g.c_wide + kWarp - 1) / kWarp);
    const dim3 grid(static_cast<unsigned>((warps + kWarps - 1) / kWarps));
    if (std::getenv("DPA4_DEBUG_GRID_PAIR") != nullptr) {
        hipFuncAttributes attributes{};
        if (hipFuncGetAttributes(&attributes,
                                 reinterpret_cast<const void*>(&grid_pair_kernel_48)) ==
            hipSuccess) {
            std::printf(
                "grid pair: P=%d GB=%d regs=%d static_lds=%zu B threads=%d "
                "warps=%ld grid=%u\n",
                kSlots, grid_rows(kSlots), attributes.numRegs,
                static_cast<size_t>(attributes.sharedSizeBytes), kThreads, warps,
                grid.x);
            std::fflush(stdout);
        }
    }
    hipLaunchKernelGGL(grid_pair_kernel_48, grid, kThreads, 0, stream, g);
}

}  // namespace grid_pair

#ifndef __HIP_DEVICE_COMPILE__
Tensor grid_pair_hip(Tensor left, Tensor right, Tensor to_grid, Tensor from_grid) {
  TORCH_CHECK(left.dim() == 3 && right.sizes() == left.sizes(),
              "grid_pair: operands must be (N, P, C) of equal shape");
  // The upstream seam only promises a multiple of 32; the kernel masks the
  // lanes of a channel block that overruns c_wide.
  TORCH_CHECK(left.size(2) % 32 == 0,
              "grid_pair: channel width must be a multiple of 32");
  TORCH_CHECK(to_grid.dim() == 2 && from_grid.dim() == 2 &&
                  to_grid.size(1) == left.size(1) &&
                  from_grid.sizes() == to_grid.sizes(),
              "grid_pair: both projectors must be (G, P)");
  TORCH_CHECK(left.size(1) == grid_pair::kSlots,
              "grid_pair: unsupported coefficient-slot count, built for ",
              grid_pair::kSlots);
  same_device(left, {right, to_grid, from_grid});

  const at::cuda::OptionalCUDAGuard guard(left.device());
  left = left.contiguous();
  right = right.contiguous();
  to_grid = to_grid.contiguous();
  from_grid = from_grid.contiguous();

  auto out = torch::empty_like(left);
  const int n_node = static_cast<int>(left.size(0));
  const int c_wide = static_cast<int>(left.size(2));
  const int n_grid = static_cast<int>(to_grid.size(0));
  if (n_node == 0 || c_wide == 0 || n_grid == 0) {
    return out;
  }
  const grid_pair::GridPairArgs args{left.data_ptr<float>(),
                                     right.data_ptr<float>(),
                                     to_grid.data_ptr<float>(),
                                     from_grid.data_ptr<float>(),
                                     out.data_ptr<float>(),
                                     n_node,
                                     c_wide,
                                     n_grid};
  grid_pair::launch(args, at::cuda::getCurrentCUDAStream());
  launch_check();
  return out;
}

namespace py = pybind11;

// The Python binding for this kernel; see the module in include/bindings.h.
void grid_pair_bind(pybind11::module& m) {
  m.def("grid_pair", &grid_pair_hip, py::arg("left"), py::arg("right"),
        py::arg("to_grid"), py::arg("from_grid"));
}
#endif  // __HIP_DEVICE_COMPILE__
