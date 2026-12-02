// The dense GEMM `d = a @ b + c`: device kernels, torch entry point and Python
// binding (`gemm_bind`) in one file.  It includes the shared headers from
// `include/` and nothing else.

#include <hip/hip_runtime.h>
#include <du_mma.h>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

//: Host-only headers: the device pass needs none of them, which is also what
//: lets tools/analyze_isa.py compile this file without torch.
#ifndef __HIP_DEVICE_COMPILE__
#include "ops.h"
#include "checks.h"
#include "ops/tensor.h"

#include <algorithm>
#include <string>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#endif

// Dense GEMM `d = a @ b + c` for the DCU: DUMMA + HIP only, torch stays out of
// the device pass.  Layers, outer to inner -- CU tile (block_m x block_n x
// block_k), thread tile (waves tile the block; a lane owns thread_m x
// thread_n), fragment (m16n16k8 matrix-core tiles).  The body walks m, then
// n; per pair the addend c loads into the accumulator, the k loop loads its
// slabs (HBM -> LDS, one BLOCK_K at a time) and mma's innermost, then the
// store lands straight in HBM.  K is arbitrary (the stager zero-fills past
// it); m and n must be multiples of the tile -- the host entry guards.



namespace gemm {

namespace native = ::du::dumma;

constexpr int kPad = 4;      //: SMEM row padding in floats
constexpr int kAPad = kPad;  //: A side; 2 is the 8 B bank-spread experiment
constexpr int kKT = 8;       //: m16n16k8: the widest float32 fragment
constexpr int kWaveSize = 64;

// The compiled tiles, identified by block_m x block_n x block_k; waves and
// col_groups are decided in the kTiles table below, not by the caller (the
// binding only takes the block shape).
#define GEMM_TILE_128x64x16 128, 64, 16
#define GEMM_TILE_128x64x32 128, 64, 32
#define GEMM_TILE_64x64x32  64, 64, 32
#define GEMM_TILE_128x128x8 128, 128, 8

//: One row per compiled tile: the block shape comes from the defines above,
//: the rest is this file's internal choice per shape.
struct TileConfig {
    int block_m, block_n, block_k;
    int waves, col_groups;
};
constexpr TileConfig kTiles[] = {
    {GEMM_TILE_128x64x16, 8, 1},  //: the measured default; 14.6 KB stage, 4 blocks/CU
    {GEMM_TILE_128x64x32, 8, 1},  //: deeper k stage, half the barriers; 27.1 KB, 2 blocks/CU
    {GEMM_TILE_64x64x32,  4, 1},  //: the Triton champion shape; 17.9 KB, 3 blocks/CU
    {GEMM_TILE_128x128x8, 8, 2},  //: 4x2 warp grid; 10.3 KB stage
};
constexpr int kTileCount = static_cast<int>(sizeof(kTiles) / sizeof(kTiles[0]));

using AFragment = ::du::dumma::DUFragment<::du::dumma::matrix_a, 16, 16, kKT, float, ::du::dumma::row_major>;
using BFragment = ::du::dumma::DUFragment<::du::dumma::matrix_b, 16, 16, kKT, float, ::du::dumma::row_major>;
using Accumulator = ::du::dumma::DUFragment<::du::dumma::accumulator, 16, 16, kKT, float>;

//: DUMMA wrappers, so this directory stands alone.
template <typename Fragment, typename T>
__device__ inline void fill_fragment(Fragment& dst, const T& value) {
    native::du_fill_fragment(dst, value);
}
template <typename Fragment, typename T>
__device__ inline void ld_matrix(Fragment& dst, const T* src, unsigned ld) {
    native::du_load_matrix_sync(dst, src, ld);
}
template <typename Fragment, typename T, typename NativeLayout>
__device__ inline void ld_matrix(Fragment& dst, const T* src, unsigned ld, NativeLayout layout) {
    native::du_load_matrix_sync(dst, src, ld, layout);
}
template <typename DstFragment, typename AFrag, typename BFrag, typename CFrag>
__device__ inline void mma(DstFragment& dst, const AFrag& a, const BFrag& b, const CFrag& c) {
    native::du_mma_sync(dst, a, b, c);
}
template <typename T, typename Fragment, typename NativeLayout>
__device__ inline void store_matrix(T* dst, const Fragment& src, unsigned ld, NativeLayout layout) {
    native::du_store_matrix_sync(dst, src, ld, layout);
}


struct GemmParams {
    const float* a;
    int a_stride;  // (m, k), row stride
    const float* b;
    int b_stride;  // (k, n)
    const float* c;
    int c_stride;  // (m, n) addend
    float* d;
    int d_stride;  // (m, n) result
    int m, n, k;
    int batch;  // grid.z planes of (a, b, c, d)
    int a_step, b_step, c_step, d_step;  // elements per batch, 0 = shared
};

// du_load_matrix_sync only understands a leading dimension, so the staged tile
// is plain row-major and the rows are padded (never swizzled).
template <int BLOCK_M, int BLOCK_N, int BLOCK_K, int WAVES, int ColGroups>
struct Tile {
    static constexpr int block_m = BLOCK_M;
    static constexpr int block_n = BLOCK_N;
    static constexpr int block_k = BLOCK_K;
    static constexpr int steps = BLOCK_K / kKT;  // k8 fragments per stage

    static constexpr int waves = WAVES;
    static constexpr int threads = WAVES * kWaveSize;
    static constexpr int col_groups = ColGroups;
    static constexpr int cpw = BLOCK_N / ColGroups;
    static constexpr int row_groups = WAVES / ColGroups;
    static constexpr int rows_per_wave = BLOCK_M / row_groups;
    static constexpr int row_halves = rows_per_wave / 16;
    static constexpr int groups = cpw / 16;
    static constexpr int fragments = row_halves * groups;

    // What one lane owns: a thread_m x thread_n span of the block,
    // fragments * 4 accumulated outputs, block_k k-values per stage.
    static constexpr int thread_m = row_halves * 16;
    static constexpr int thread_n = groups * 16;
    static constexpr int thread_k = block_k;

    static constexpr int stride_a = block_k + kAPad;
    static constexpr int stride_b = BLOCK_N + kPad;
    static constexpr int stage_a = BLOCK_M * stride_a;
    static constexpr int stage_b = block_k * stride_b;

    static constexpr int slots_a = BLOCK_M * block_k;
    static constexpr int slots_b = block_k * BLOCK_N;
    static constexpr int vecs_a = slots_a / 4;
    static constexpr int vecs_b = slots_b / 4;
    static constexpr int regs4_a = (vecs_a + threads - 1) / threads;
    static constexpr int regs4_b = (vecs_b + threads - 1) / threads;
    static constexpr int lds_bytes = (stage_a + stage_b) * 4;
    static_assert(lds_bytes <= 64 * 1024, "the tile's SMEM stages exceed the 64 KB CU budget");

    static_assert(WAVES % ColGroups == 0, "the wave grid must tile the width");
    static_assert(row_groups * rows_per_wave == BLOCK_M, "waves must cover the rows");
    static_assert(rows_per_wave % 16 == 0 && cpw % 16 == 0 && BLOCK_N % 16 == 0, "waves own whole 16x16 fragments");
    static_assert(stride_a * 4 % 8 == 0, "A rows stay 8 B aligned for the loader");
    static_assert(stride_b * 4 % 16 == 0, "B rows stay 16 B aligned for the loader");
    static_assert(block_k % kKT == 0, "the k stage must be whole k8 fragments");
    static_assert(slots_a % 4 == 0 && slots_b % 4 == 0 && stage_a % 4 == 0 && stage_b % 4 == 0, "stages must fill the float4 buffers evenly");
    static_assert(regs4_a * threads >= vecs_a && regs4_b * threads >= vecs_b, "the register split must cover the stages");
};

//: The per-element reuse ledger this tiling is judged by: the A stage is read
//: exactly once per byte (each wave loads only its own rows), the B stage is
//: read by every wave (reuse = the wave count), so B is the part of SMEM that
//: earns its keep and A is pure loader constraint (section 9.3).

// All tile parameters are gemm's own template parameters; Tile derives the
// rest (strides, fragment counts, stage sizes) from them.
template <int BLOCK_M, int BLOCK_N, int BLOCK_K, int WAVES, int ColGroups>
__device__ __forceinline__ void gemm(const GemmParams& g) {
    using G = Tile<BLOCK_M, BLOCK_N, BLOCK_K, WAVES, ColGroups>;
    constexpr int kStages = 2;
    static_assert(kStages * G::lds_bytes <= 64 * 1024,
                  "the double-buffered stages exceed the 64 KB CU budget");
    __shared__ float4 stage_a_buffer[kStages][G::stage_a / 4];
    __shared__ float4 stage_b_buffer[kStages][G::stage_b / 4];

    const int wave = static_cast<int>(threadIdx.x / kWaveSize);
    const int rg = wave / G::col_groups;
    const int cg = wave % G::col_groups;
    const int wave_col0 = cg * G::cpw;
    const int m0 = blockIdx.y * G::block_m;
    const int n0 = blockIdx.x * G::block_n;
    const int k_total = g.k;
    const int wave_row0 = m0 + rg * G::rows_per_wave;
    const bool a_aligned = g.a_stride % 4 == 0 &&
                          reinterpret_cast<std::uintptr_t>(g.a) % 16 == 0;
    const bool b_aligned = g.b_stride % 4 == 0 &&
                          reinterpret_cast<std::uintptr_t>(g.b) % 16 == 0;

    Accumulator c_frag[G::fragments];
    AFragment a_fragment[G::row_halves];
    BFragment b_fragment[G::groups];
    float4 regs_a[G::regs4_a];
    float4 regs_b[G::regs4_b];

    // Fetch this thread's slab into registers without touching LDS.
    auto fetch = [&](int rows, int width, const float* src, int src_stride,
                     int first_row, int first_col, int row_limit, int col_limit,
                     auto& regs, bool aligned) {
        const int cols4 = width / 4;
        const int slots4 = rows * cols4;
#pragma unroll
        for (int chunk = 0; chunk < (slots4 + G::threads - 1) / G::threads; ++chunk) {
            const int slot = static_cast<int>(threadIdx.x) + chunk * G::threads;
            if (slot >= slots4) break;
            const int row = first_row + slot / cols4;
            const int col = first_col + (slot % cols4) * 4;
            if (row < row_limit && col + 4 <= col_limit && aligned) {
                regs[chunk] = *reinterpret_cast<const float4*>(src + row * src_stride + col);
            } else {
                float f[4];
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    f[i] = (row < row_limit && col + i < col_limit)
                               ? src[row * src_stride + col + i] : 0.0f;
                regs[chunk] = make_float4(f[0], f[1], f[2], f[3]);
            }
        }
    };

    // Publish prefetched registers to the inactive LDS stage.
    auto publish = [&](int rows, int width, int stride, float* stage,
                       const auto& regs) {
        const int cols4 = width / 4;
        const int slots4 = rows * cols4;
#pragma unroll
        for (int chunk = 0; chunk < (slots4 + G::threads - 1) / G::threads; ++chunk) {
            const int slot = static_cast<int>(threadIdx.x) + chunk * G::threads;
            if (slot >= slots4) break;
            const int row = slot / cols4;
            const int col4 = slot % cols4;
            if (stride % 4 == 0) {
                reinterpret_cast<float4*>(stage)[row * (stride / 4) + col4] = regs[chunk];
            } else {
                float2* halves = reinterpret_cast<float2*>(stage + row * stride + col4 * 4);
                halves[0] = make_float2(regs[chunk].x, regs[chunk].y);
                halves[1] = make_float2(regs[chunk].z, regs[chunk].w);
            }
        }
    };

    // Prologue: use the same fetch/publish path as the steady-state pipeline.
    fetch(G::block_m, G::block_k, g.a, g.a_stride, m0, 0, g.m, g.k, regs_a, a_aligned);
    fetch(G::block_k, G::block_n, g.b, g.b_stride, 0, n0, g.k, g.n, regs_b, b_aligned);
    publish(G::block_m, G::block_k, G::stride_a, reinterpret_cast<float*>(stage_a_buffer[0]), regs_a);
    publish(G::block_k, G::block_n, G::stride_b, reinterpret_cast<float*>(stage_b_buffer[0]), regs_b);
    __syncthreads();

    int read_stage = 0;
    for (int k0 = 0; k0 < k_total; k0 += G::block_k) {
        const int next_k0 = k0 + G::block_k;
        const bool has_next = next_k0 < k_total;
        if (has_next) {
            fetch(G::block_m, G::block_k, g.a, g.a_stride, m0, next_k0, g.m, g.k, regs_a, a_aligned);
            fetch(G::block_k, G::block_n, g.b, g.b_stride, next_k0, n0, g.k, g.n, regs_b, b_aligned);
        }

        // Consume the current slab while the next global reads are in flight.
#pragma unroll
        for (int k = 0; k < G::steps; ++k) {
#pragma unroll
            for (int m = 0; m < G::row_halves; ++m) {
                ld_matrix(a_fragment[m], reinterpret_cast<float*>(stage_a_buffer[read_stage]) + (rg * G::rows_per_wave + m * 16) * G::stride_a + k * kKT, static_cast<unsigned>(G::stride_a));
            }
#pragma unroll
            for (int n = 0; n < G::groups; ++n) {
                ld_matrix(b_fragment[n], reinterpret_cast<float*>(stage_b_buffer[read_stage]) + k * kKT * G::stride_b + wave_col0 + n * 16, static_cast<unsigned>(G::stride_b));
            }
#pragma unroll
            for (int m = 0; m < G::row_halves; ++m) {
#pragma unroll
                for (int n = 0; n < G::groups; ++n) {
                    const int index = m * G::groups + n;
                    if (k0 == 0 && k == 0) {
                        ld_matrix(c_frag[index], g.c + (wave_row0 + m * 16) * g.c_stride + n0 + wave_col0 + n * 16,
                                  static_cast<unsigned>(g.c_stride), native::mem_row_major);
                    }
                    mma(c_frag[index], a_fragment[m], b_fragment[n], c_frag[index]);
                }
            }
        }

        if (has_next) {
            const int write_stage = read_stage ^ 1;
            publish(G::block_m, G::block_k, G::stride_a, reinterpret_cast<float*>(stage_a_buffer[write_stage]), regs_a);
            publish(G::block_k, G::block_n, G::stride_b, reinterpret_cast<float*>(stage_b_buffer[write_stage]), regs_b);
            // Both the old readers and the new writers must finish before swapping.
            __syncthreads();
            read_stage = write_stage;
        }
    }

    // Epilogue: completed accumulators go straight to D.
#pragma unroll
    for (int m = 0; m < G::row_halves; ++m) {
#pragma unroll
        for (int n = 0; n < G::groups; ++n) {
            const int index = m * G::groups + n;
            store_matrix(g.d + (wave_row0 + m * 16) * g.d_stride + n0 + wave_col0 + n * 16,
                         c_frag[index], static_cast<unsigned>(g.d_stride),
                         native::mem_row_major);
        }
    }
}

// The kernel: gemm's tile parameters folded into one launch; grid.z picks the
// batch plane and the pointers step into it before the tile body runs.
template <int BLOCK_M, int BLOCK_N, int BLOCK_K, int WAVES, int ColGroups>
__global__ void __launch_bounds__(WAVES * kWaveSize) launch(const GemmParams g) {
    const int z = static_cast<int>(blockIdx.z);
    const GemmParams s{g.a + z * g.a_step, g.a_stride,
                       g.b + z * g.b_step, g.b_stride,
                       g.c + z * g.c_step, g.c_stride,
                       g.d + z * g.d_step, g.d_stride,
                       g.m, g.n, g.k};
    gemm<BLOCK_M, BLOCK_N, BLOCK_K, WAVES, ColGroups>(s);
}

// The per-config wrapper: instantiates the launch kernel with the same
// parameters; grid, debug print and launch all read the derivation.
template <int BLOCK_M, int BLOCK_N, int BLOCK_K, int WAVES, int ColGroups>
void launch_wrapper(const GemmParams& g, hipStream_t stream) {
    using G = Tile<BLOCK_M, BLOCK_N, BLOCK_K, WAVES, ColGroups>;

    const dim3 grid(static_cast<unsigned>((g.n + G::block_n - 1) / G::block_n),
                    static_cast<unsigned>((g.m + G::block_m - 1) / G::block_m),
                    static_cast<unsigned>(g.batch));
#ifdef DEBUG
    {
        hipFuncAttributes attributes{};
        if (hipFuncGetAttributes(
                &attributes,
                reinterpret_cast<const void*>(
                    &launch<BLOCK_M, BLOCK_N, BLOCK_K, WAVES, ColGroups>)) ==
            hipSuccess) {
            std::printf(
                "dense gemm: block=%dx%dx%d thread=%dx%dx%d waves=%d "
                "grid=%dx2 pad=%d/%d regs=%d lds=%zu B threads=%d grid=(%u,%u,%u)\n",
                G::block_m, G::block_n, G::block_k,
                G::thread_m, G::thread_n,
                G::thread_k, G::waves, G::col_groups,
                kAPad, kPad, attributes.numRegs,
                static_cast<size_t>(attributes.sharedSizeBytes),
                G::threads, grid.x, grid.y, grid.z);
            std::fflush(stdout);
        }
    }
#endif
    //: Launch the kernel symbol itself: a function-pointer launch (constexpr
    //: `auto kernel = &launch<...>`) skips host-side symbol registration and
    //: fails at runtime with "Cannot find Symbol".  The parenthesized
    //: template-id is one macro argument, so the launch macro's comma
    //: splitting cannot touch the template parameter list.
    hipLaunchKernelGGL((launch<BLOCK_M, BLOCK_N, BLOCK_K, WAVES, ColGroups>),
                       grid, G::threads, 0, stream, g);
}
}  // namespace gemm

// One compiled instantiation per kTiles entry, indexed the same way; the
// Python block arguments only pick the slot.  This table must stay OUTSIDE
// the __HIP_DEVICE_COMPILE__ guard: it is the only reference chain that
// instantiates the templated kernels, and a device-only pass that skips the
// guarded host entry would otherwise emit a fatbin without the kernel
// symbols -- the runtime then dies on the first launch with
// "Cannot find Symbol" even though the host pass registered the name.
using Launcher = void (*)(const gemm::GemmParams&, hipStream_t);
#define GEMM_SLOT(i) &gemm::launch_wrapper<gemm::kTiles[i].block_m, \
    gemm::kTiles[i].block_n, gemm::kTiles[i].block_k, gemm::kTiles[i].waves, \
    gemm::kTiles[i].col_groups>
constexpr Launcher kLaunchers[gemm::kTileCount] = {
    GEMM_SLOT(0), GEMM_SLOT(1), GEMM_SLOT(2), GEMM_SLOT(3),
};
#undef GEMM_SLOT

#ifndef __HIP_DEVICE_COMPILE__
Tensor gemm_forward(Tensor a, Tensor b, Tensor c, Tensor d,
            int64_t block_m = -1, int64_t block_n = -1, int64_t block_k = -1) {
    f32(a);
    f32(b);
    f32(c);
    f32(d);
    // Batched GEMM: a/b/c may each be 3-D (one plane per batch entry) or 2-D
    // (shared across the batch); d owns one (M, N) result per batch entry.
    TORCH_CHECK(a.dim() == 2 || a.dim() == 3, "a must be (M, K) or (B, M, K)");
    TORCH_CHECK(b.dim() == 2 || b.dim() == 3, "b must be (K, N) or (B, K, N)");
    TORCH_CHECK(c.dim() == 2 || c.dim() == 3, "c must be (M, N) or (B, M, N)");
    TORCH_CHECK(d.dim() == 2 || d.dim() == 3, "d must be (M, N) or (B, M, N)");
    const int64_t batch = std::max({a.dim() == 3 ? a.size(0) : 1LL,
                                    b.dim() == 3 ? b.size(0) : 1LL,
                                    c.dim() == 3 ? c.size(0) : 1LL});
    TORCH_CHECK((a.dim() == 2 || a.size(0) == batch) &&
                (b.dim() == 2 || b.size(0) == batch) &&
                (c.dim() == 2 || c.size(0) == batch) &&
                (d.dim() == 2 ? batch == 1 : d.size(0) == batch),
                "batched operands must agree on the batch count, and d owns "
                "one (M, N) result per batch");
    const int64_t m = a.size(-2);
    const int64_t k = a.size(-1);
    const int64_t n = b.size(-1);
    TORCH_CHECK(m > 0 && n > 0 && k > 0 && batch > 0,
                "the dense GEMM operands are not consistent");
    TORCH_CHECK(b.size(-2) == k, "expected A (M,K) and B (K,N); got K = ", k, " and ", b.size(-2));
    TORCH_CHECK(c.size(-2) == m && c.size(-1) == n, "expected C (M,N) to match A and B");
    TORCH_CHECK(d.size(-2) == m && d.size(-1) == n, "expected D (M,N) to match A and B");
    same_device(a, {b, c, d});

    // The batch folds into the rows for the staging views: (B*M, K), (B*K, N),
    // (B*M, N); view() keeps them aliasing the caller's storage.
    at::Tensor a2 = a.dim() == 3 ? a.view({-1, k}) : a;
    at::Tensor b2 = b.dim() == 3 ? b.view({-1, n}) : b;
    at::Tensor c2 = c.dim() == 3 ? c.view({-1, n}) : c;
    at::Tensor d2 = d.dim() == 3 ? d.view({-1, n}) : d;

    ops::tensor::Tensor<const float, 2, ops::tensor::MemorySpace::HBM> ta;
    ops::tensor::Tensor<const float, 2, ops::tensor::MemorySpace::HBM> tb;
    ops::tensor::Tensor<const float, 2, ops::tensor::MemorySpace::HBM> tc;
    ops::tensor::Tensor<float, 2, ops::tensor::MemorySpace::HBM> td;
    ops::tensor::from_torch(a2, ta);
    ops::tensor::from_torch(b2, tb);
    ops::tensor::from_torch(c2, tc);
    ops::tensor::from_torch(d2, td);
    // int32 indexing: every DPA4 dense shape is far below 2^31 elements; the
    // guard makes an out-of-range shape fail loudly instead of corrupting.
    constexpr int64_t kIndexLimit = 1LL << 31;
    TORCH_CHECK(ta.shape.dims[0] * ta.layout.strides[0] < kIndexLimit &&
                tb.shape.dims[0] * tb.layout.strides[0] < kIndexLimit &&
                td.shape.dims[0] * td.layout.strides[0] < kIndexLimit,
                "dense GEMM shape exceeds the int32 index range of the fast path");

    const at::cuda::OptionalCUDAGuard guard(a.device());
    const gemm::GemmParams g{ta.data, static_cast<int>(ta.layout.strides[0]),
                            tb.data,  static_cast<int>(tb.layout.strides[0]),
                            tc.data,  static_cast<int>(tc.layout.strides[0]),
                            td.data,  static_cast<int>(td.layout.strides[0]),
                            static_cast<int>(m),
                            static_cast<int>(n),
                            static_cast<int>(k),
                            static_cast<int>(batch),
                            a.dim() == 3 ? static_cast<int>(m * k) : 0,
                            b.dim() == 3 ? static_cast<int>(k * n) : 0,
                            c.dim() == 3 ? static_cast<int>(m * n) : 0,
                            d.dim() == 3 ? static_cast<int>(m * n) : 0};

    hipStream_t stream = at::cuda::getCurrentCUDAStream();
    // A -1 block argument keeps the first kTiles entry's value.
    if (block_m < 0) block_m = gemm::kTiles[0].block_m;
    if (block_n < 0) block_n = gemm::kTiles[0].block_n;
    if (block_k < 0) block_k = gemm::kTiles[0].block_k;
    TORCH_CHECK(block_m > 0 && block_n > 0 && block_k > 0,
                "tile parameters must be positive");
    int which = -1;
    for (int i = 0; i < gemm::kTileCount; ++i)
        if (block_m == gemm::kTiles[i].block_m && block_n == gemm::kTiles[i].block_n && block_k == gemm::kTiles[i].block_k)
            which = i;
    if (which < 0) {
        std::string compiled;
        for (const auto& t : gemm::kTiles)
            compiled += " " + std::to_string(t.block_m) + "x" + std::to_string(t.block_n) + "x" + std::to_string(t.block_k);
        TORCH_CHECK(false, "no compiled dense GEMM tile for block=", block_m,
                    "x", block_n, "x", block_k, "; compiled:", compiled);
    }
    const auto& t = gemm::kTiles[which];
    TORCH_CHECK(m % t.block_m == 0 && n % t.block_n == 0 &&
                td.layout.strides[0] % 4 == 0,
                "the direct store needs m and n to be multiples of the tile "
                "(block=", t.block_m, "x", t.block_n,
                ") and a 4-float aligned d stride; got m=", m, ", n=", n);
    ::kLaunchers[which](g, stream);
    launch_check();
    return d;
}

namespace py = pybind11;

// The Python binding for this kernel; see the module in include/bindings.h.
void gemm_bind(pybind11::module& m) {
  m.def("gemm", &gemm_forward, py::arg("a"), py::arg("b"), py::arg("c"), py::arg("d"),
        py::arg("block_m") = -1, py::arg("block_n") = -1, py::arg("block_k") = -1);
}
#endif  // __HIP_DEVICE_COMPILE__
