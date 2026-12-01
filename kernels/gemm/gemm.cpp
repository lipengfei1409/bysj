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
//: lets tools/gemm_isa.py compile this file without torch.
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

//: Read a k-block into registers (`store == false`) or write it into the padded stage
//: (`store == true`), as float4.
//:
//: The two directions are inverses, so they share one float4 -> (row, col) walk over A
//: and B.  The only scalar work left is an edge float4 that does not fit the tensor or
//: the 16 B row alignment, which falls back element-wise.
template <class G>
__device__ __forceinline__ void stage_block(bool store, const GemmParams& g, int m0,
                                            int n0, int k0, float* a_stage,
                                            float* b_stage,
                                            float4 (&regs_a)[G::regs4_a],
                                            float4 (&regs_b)[G::regs4_b],
                                            bool a_aligned, bool b_aligned) {
    auto walk = [&](int rows, int width, int stride, float* dst, const float* src,
                    int src_stride, int first_row, int first_col,
                    int row_limit, int col_limit, bool aligned, auto& regs) {
        constexpr int kVec = 4;
        const int cols4 = width / kVec;       // float4 per row
        const int slots4 = rows * cols4;      // total float4
        const int stride4 = stride / kVec;    // padded stride in float4
#pragma unroll
        for (int chunk = 0; chunk < (slots4 + G::threads - 1) / G::threads; ++chunk) {
            const int slot = static_cast<int>(threadIdx.x) + chunk * G::threads;
            if (slot >= slots4) break;
            const int row = slot / cols4;
            const int col4 = slot % cols4;
            const int absolute_row = first_row + row;
            const int absolute_col = first_col + col4 * kVec;
            const bool row_ok = absolute_row < row_limit;
            const bool col_ok = absolute_col + kVec <= col_limit;
            if (store) {
                if (stride % 4 == 0) {
                    reinterpret_cast<float4*>(dst)[row * stride4 + col4] =
                        regs[chunk];
                } else {
                    //: An odd-width stride (kAPad = 2) keeps only 8 B row
                    //: alignment, so each staged float4 lands as two 8 B writes.
                    float2* halves = reinterpret_cast<float2*>(
                        dst + row * stride + col4 * kVec);
                    halves[0] = make_float2(regs[chunk].x, regs[chunk].y);
                    halves[1] = make_float2(regs[chunk].z, regs[chunk].w);
                }
            } else if (row_ok && col_ok && aligned) {
                regs[chunk] = *reinterpret_cast<const float4*>(
                    src + absolute_row * src_stride + absolute_col);
            } else {
                float f[kVec];
#pragma unroll
                for (int i = 0; i < kVec; ++i) {
                    const int ac = absolute_col + i;
                    f[i] = (row_ok && ac < col_limit)
                               ? src[absolute_row * src_stride + ac]
                               : 0.0f;
                }
                regs[chunk] = make_float4(f[0], f[1], f[2], f[3]);
            }
        }
    };
    walk(G::block_m, G::block_k, G::stride_a, a_stage, g.a, g.a_stride, m0, k0, g.m, g.k, a_aligned,
         regs_a);
    walk(G::block_k, G::block_n, G::stride_b, b_stage, g.b, g.b_stride, k0, n0, g.k, g.n, b_aligned,
         regs_b);
}

// All tile parameters are gemm's own template parameters; Tile derives the
// rest (strides, fragment counts, stage sizes) from them.
template <int BLOCK_M, int BLOCK_N, int BLOCK_K, int WAVES, int ColGroups>
__device__ __forceinline__ void gemm(const GemmParams& g) {
    using G = Tile<BLOCK_M, BLOCK_N, BLOCK_K, WAVES, ColGroups>;
    // One SMEM stage per operand: load BLOCK_K into it, consume it, restage.
    __shared__ float4 stage_a_buffer[G::stage_a / 4];
    __shared__ float4 stage_b_buffer[G::stage_b / 4];

    const int wave = static_cast<int>(threadIdx.x / kWaveSize);
    const int rg = wave / G::col_groups;
    const int cg = wave % G::col_groups;
    const int wave_col0 = cg * G::cpw;
    const int m0 = blockIdx.y * G::block_m;
    const int n0 = blockIdx.x * G::block_n;
    const int k_total = g.k;
    const int wave_row0 = m0 + rg * G::rows_per_wave;
    //: float4 staging needs a 16 B-aligned row stride; an odd stride falls back to scalar.
    const bool a_aligned = g.a_stride % 4 == 0;
    const bool b_aligned = g.b_stride % 4 == 0;

    // `du_mma_sync` writes a destination other than the one it reads, so each
    // fragment carries a running accumulator `c_frag` and a scratch `d_frag`;
    // `c_frag` starts at the addend, so `d = a*b + c` folds it in as it goes.
    Accumulator c_frag[G::fragments];
    Accumulator d_frag[G::fragments];
    // One fragment pair, reused per k step.
    AFragment a_fragment;
    BFragment b_fragment;

    // The compute: m and n walk the wave's output fragments; per pair the
    // addend loads into the accumulator, the k loop walks K slab by slab --
    // LDS holds one BLOCK_K slab at a time, so the HBM -> LDS load repeats
    // per slab -- mma's innermost, and the store lands when the walk is done.
    float4 regs_a[G::regs4_a];
    float4 regs_b[G::regs4_b];
#pragma unroll
    for (int m = 0; m < G::row_halves; ++m) {
#pragma unroll
        for (int n = 0; n < G::groups; ++n) {
            const int index = m * G::groups + n;
            // the addend starts the accumulator: d = a*b + c.
            ld_matrix(c_frag[index],
                      g.c + (wave_row0 + m * 16) * g.c_stride +
                          n0 + wave_col0 + n * 16,
                      static_cast<unsigned>(g.c_stride), native::mem_row_major);
            // load m, load n: this pair's k walk.
            for (int k0 = 0; k0 < k_total; k0 += G::block_k) {
                stage_block<G>(false, g, m0, n0, k0, nullptr, nullptr,
                               regs_a, regs_b, a_aligned, b_aligned);
                stage_block<G>(true, g, m0, n0, k0,
                               reinterpret_cast<float*>(stage_a_buffer),
                               reinterpret_cast<float*>(stage_b_buffer),
                               regs_a, regs_b, a_aligned, b_aligned);
                __syncthreads();
                // the k loop: the slab's k8 steps, computed innermost.
#pragma unroll
                for (int k = 0; k < G::steps; ++k) {
                    ld_matrix(a_fragment,
                              reinterpret_cast<float*>(stage_a_buffer) +
                                  (rg * G::rows_per_wave + m * 16) * G::stride_a +
                                  k * kKT,
                              static_cast<unsigned>(G::stride_a));
                    ld_matrix(b_fragment,
                              reinterpret_cast<float*>(stage_b_buffer) +
                                  k * kKT * G::stride_b + wave_col0 + n * 16,
                              static_cast<unsigned>(G::stride_b));
                    mma(d_frag[index], a_fragment, b_fragment, c_frag[index]);
                    c_frag[index] = d_frag[index];
                }
                __syncthreads();
            }
            // the store, in the m, n loops: straight from the accumulator to
            // HBM -- the entry guarantees m and n are multiples of the tile.
            store_matrix(g.d + (m0 + rg * G::rows_per_wave + m * 16) * g.d_stride +
                                 n0 + wave_col0 + n * 16,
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

    static constexpr auto kernel = &launch<BLOCK_M, BLOCK_N, BLOCK_K, WAVES, ColGroups>;
    const dim3 grid(static_cast<unsigned>((g.n + G::block_n - 1) / G::block_n),
                    static_cast<unsigned>((g.m + G::block_m - 1) / G::block_m),
                    static_cast<unsigned>(g.batch));
#ifdef DEBUG
    {
        hipFuncAttributes attributes{};
        if (hipFuncGetAttributes(&attributes, reinterpret_cast<const void*>(kernel)) ==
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
    hipLaunchKernelGGL(*kernel, grid, G::threads, 0, stream, g);
}
}  // namespace gemm

#ifndef __HIP_DEVICE_COMPILE__
// One compiled instantiation per kTiles entry, indexed the same way; the
// Python block arguments only pick the slot.
using Launcher = void (*)(const gemm::GemmParams&, hipStream_t);
#define GEMM_SLOT(i) &gemm::launch_wrapper<gemm::kTiles[i].block_m, \
    gemm::kTiles[i].block_n, gemm::kTiles[i].block_k, gemm::kTiles[i].waves, \
    gemm::kTiles[i].col_groups>
constexpr Launcher kLaunchers[gemm::kTileCount] = {
    GEMM_SLOT(0), GEMM_SLOT(1), GEMM_SLOT(2), GEMM_SLOT(3),
};
#undef GEMM_SLOT

Tensor gemm(Tensor a, Tensor b, Tensor c, Tensor d,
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
    gemm::kLaunchers[which](g, stream);
    launch_check();
    return d;
}

namespace py = pybind11;

// The Python binding for this kernel; see the module in include/bindings.h.
void gemm_bind(pybind11::module& m) {
  m.def("gemm", &gemm, py::arg("a"), py::arg("b"), py::arg("c"), py::arg("d"),
        py::arg("block_m") = -1, py::arg("block_n") = -1, py::arg("block_k") = -1);
}
#endif  // __HIP_DEVICE_COMPILE__
