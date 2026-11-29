// An ordinary dense GEMM `d = a @ b + c`: no instruction stream, no pages, no roles.
//
// The persistent kernels in `csrc/dmk/` exist to fuse many short operators.  For one
// dense product they carry bookkeeping that buys nothing, and their 16x16 output tile
// gives an arithmetic intensity of 2 MAC/byte -- a quarter of what a 64x64 block tile
// gets, which is the whole reason a library GEMM is faster.  This file is the plain
// kernel to measure against:
//
//   block tile   128x64 (10.7 MAC/byte)
//   k tile       8     (DUMMA m16n16k8; float32 has no k16 fragment)
//   wave         16 rows of the tile: one 16-row half by four 16-wide column groups,
//                i.e. four accumulators per wave, eight waves covering the 128 rows --
//                which is what gives the scheduler something to hide the fragment loads
//                behind
//   staging      two float4 buffers of A and B, filled one k-block ahead through float4
//                registers, so the global reads overlap the mma instead of preceding it
//   addend       the `c` matrix is loaded straight from HBM into the accumulator, so the
//                mma's own `d = a*b + c` folds it in instead of a second epilogue add
//   epilogue     `d = acc`, stored straight to HBM for an in-bounds tile and through a
//                one-strip C buffer for an edge tile
//
// Eight waves (512 threads): a wave owns whole 16-row fragments, so a tile must be at
// least 8 * 16 = 128 rows tall for eight waves to each hold a fragment; 128x64 is the
// smallest such tile.
//
// Edges are handled by predicate rather than by requiring multiples of the tile: the
// stage zero-fills what is out of bounds and the epilogue skips it, so M, N and K may be
// anything (performance is only claimed for shapes that fill the tile).

#include "ops/config.h"
#include "ops/dumma.h"
#include "ops/tensor.h"

#include "checks.h"
#include "ops.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

// The kernel lives in a *named* namespace on purpose.  Inside an anonymous one it has
// internal linkage, and the HIP runtime resolves a launch by symbol name -- it then fails
// with "Cannot find Symbol with name: _ZN12_GLOBAL__N_1...dense_kernel...", which aborts
// the process rather than reporting an error.
namespace dense_gemm {

// `csrc/gemm.cpp` sits outside the operator headers' namespace (that is the point:
// it is not an op), so the two names this file borrows are aliased here.
namespace config = ops::config;
namespace dumma = ops::dumma;

// Build-time knobs, so the machine can answer "which of these costs what" without a
// profiler: each one changes exactly one decision, and the others stay put.
//
//   DPA4_DENSE_PAD      row padding in floats (0 disables: the conflict hypothesis)
//   DPA4_DENSE_CCHUNK   0 = whole-tile epilogue buffer instead of one 16-row strip
#ifndef DPA4_DENSE_PAD
#define DPA4_DENSE_PAD 4
#endif
#ifndef DPA4_DENSE_CCHUNK
#define DPA4_DENSE_CCHUNK 1
#endif
constexpr int kPad = DPA4_DENSE_PAD;
constexpr int kKT = 8;   // m16n16k8: the widest float32 fragment
constexpr int kWaves = 8;
constexpr int kThreads = kWaves * config::kWaveSize;

using AFragment = ::du::dumma::DUFragment<::du::dumma::matrix_a, 16, 16, kKT, float,
                                          ::du::dumma::row_major>;
using BFragment = ::du::dumma::DUFragment<::du::dumma::matrix_b, 16, 16, kKT, float,
                                          ::du::dumma::row_major>;
using Accumulator =
    ::du::dumma::DUFragment<::du::dumma::accumulator, 16, 16, kKT, float>;

//: What a launch reads and writes.  Plain HBM views, no instruction stream.
struct DenseGemm {
    ops::tensor::Tensor<const float, 2, ops::tensor::MemorySpace::HBM> a;  // (M, K)
    ops::tensor::Tensor<const float, 2, ops::tensor::MemorySpace::HBM> b;  // (K, N)
    ops::tensor::Tensor<const float, 2, ops::tensor::MemorySpace::HBM> c;  // (M, N) addend
    ops::tensor::Tensor<float, 2, ops::tensor::MemorySpace::HBM> d;        // (M, N) result

    DMK_HOST_DEVICE bool valid() const {
        if (a.data == nullptr || b.data == nullptr || c.data == nullptr ||
            d.data == nullptr)
            return false;
        const size_t m = d.shape.dims[0];
        const size_t n = d.shape.dims[1];
        const size_t k = a.shape.dims[1];
        return m != 0 && n != 0 && k != 0 && a.shape.dims[0] == m &&
               b.shape.dims[0] == k && b.shape.dims[1] == n &&
               c.shape.dims[0] == m && c.shape.dims[1] == n;
    }
};

//: Everything about one tile size, derived from (MT, NT) in one place.
//:
//: Row padding, and why it is padding rather than swizzling:
//: `du_load_matrix_sync(fragment&, const T* p, unsigned ldm)` carries no layout except a
//: leading dimension -- it reads `p + row * ldm`, so the tile it consumes must be plain
//: row-major.  `ops/tensor.h` has `ShmemSwizzleLayout` (the XOR-by-row one), but wiring it
//: in means either a DTK loader that takes a swizzle mode or hand-rolled `ds_read`
//: fragment packing; padding keeps the layout the loader understands and only changes the
//: stride, so it cannot be silently wrong.
template <int MT, int NT, int KK = 8>
struct Tile {
    static constexpr int mt = MT;
    static constexpr int nt = NT;
    //: k values staged per buffer (a multiple of kKT, so `steps` k8 fragments).
    static constexpr int kt = KK;
    static constexpr int steps = KK / kKT;
    static constexpr int rows_per_wave = MT / kWaves;
    static constexpr int row_halves = rows_per_wave / 16;
    static constexpr int groups = NT / 16;
    static constexpr int fragments = row_halves * groups;

    //: A row is `kt` k values plus padding; a B row is NT plus padding, which shifts each
    //: row by four banks instead of the whole cycle.
    static constexpr int stride_a = kt + kPad;
    static constexpr int stride_b = NT + kPad;

    static constexpr int stage_a = MT * stride_a;
    static constexpr int stage_b = kt * stride_b;
    //: The epilogue buffer is the largest single allocation at a wide tile (MT*NT floats),
    //: so by default it holds one 16-row strip and every (wave, half) writes it in turn.
    static constexpr int chunk_rows = DPA4_DENSE_CCHUNK ? 16 : MT;
    static constexpr int stage_c = chunk_rows * NT;

    //: Staging is float4: the element counts stay for the index math, and the register
    //: split is in float4 units (one float4 per thread per pass).
    static constexpr int slots_a = MT * kt;
    static constexpr int slots_b = kt * NT;
    static constexpr int vecs_a = slots_a / 4;
    static constexpr int vecs_b = slots_b / 4;
    static constexpr int regs4_a = (vecs_a + kThreads - 1) / kThreads;
    static constexpr int regs4_b = (vecs_b + kThreads - 1) / kThreads;

    static constexpr int lds_bytes = (2 * stage_a + 2 * stage_b + stage_c) * 4;

    static_assert(kWaves * rows_per_wave == MT, "the waves must cover the tile rows");
    static_assert(rows_per_wave % 16 == 0, "a wave owns whole 16-row fragments");
    static_assert(NT % 16 == 0, "the tile width must be whole 16-wide groups");
    static_assert(stride_a * 4 % 16 == 0 && stride_b * 4 % 16 == 0,
                  "a padded row must stay 16 B aligned for the fragment loader");
    static_assert(kt % kKT == 0, "the k stage must be whole k8 fragments");
    static_assert(stage_b == kt * stride_b, "B rows are k values");
    static_assert(slots_a == MT * kt, "A stage is MT rows of kt columns");
    static_assert(slots_b == kt * NT, "B stage is kt rows of NT columns");
    static_assert(slots_a % 4 == 0 && slots_b % 4 == 0,
                  "a stage must be a whole number of float4");
    static_assert(stage_a % 4 == 0 && stage_b % 4 == 0,
                  "a stage must fill the float4 buffer evenly");
    static_assert(regs4_a * kThreads >= vecs_a, "the register split must cover the stage");
    static_assert(regs4_b * kThreads >= vecs_b, "the register split must cover the stage");
};

//: Read a k-block into registers (`store == false`) or write it into the padded stage
//: (`store == true`), as float4.
//:
//: The two directions are inverses of each other, so they share one float4 -> (row, col)
//: walk over A and B.  The register pair is float4 because a whole vector moves per
//: instruction, both off HBM and into LDS; the only scalar work left is an edge float4
//: that does not fit the tensor or the 16 B row alignment, which falls back element-wise.
template <class G>
__device__ __forceinline__ void stage_block(bool store, const DenseGemm& g, size_t m0,
                                            size_t n0, size_t k0, float* a_stage,
                                            float* b_stage,
                                            float4 (&regs_a)[G::regs4_a],
                                            float4 (&regs_b)[G::regs4_b],
                                            bool a_aligned, bool b_aligned) {
    auto walk = [&](int rows, int width, int stride, float* dst, const float* src,
                    size_t src_stride, size_t first_row, size_t first_col,
                    size_t row_limit, size_t col_limit, bool aligned, auto& regs) {
        constexpr int kVec = 4;
        const int cols4 = width / kVec;       // float4 per row
        const int slots4 = rows * cols4;      // total float4
        const int stride4 = stride / kVec;    // padded stride in float4
#pragma unroll
        for (int chunk = 0; chunk < (slots4 + kThreads - 1) / kThreads; ++chunk) {
            const int slot = static_cast<int>(threadIdx.x) + chunk * kThreads;
            if (slot >= slots4) break;
            const int row = slot / cols4;
            const int col4 = slot % cols4;
            const size_t absolute_row = first_row + static_cast<size_t>(row);
            const size_t absolute_col = first_col + static_cast<size_t>(col4 * kVec);
            const bool row_ok = absolute_row < row_limit;
            const bool col_ok = absolute_col + kVec <= col_limit;
            if (store) {
                reinterpret_cast<float4*>(dst)[static_cast<size_t>(row) * stride4 + col4] =
                    regs[chunk];
            } else if (row_ok && col_ok && aligned) {
                regs[chunk] = *reinterpret_cast<const float4*>(
                    src + absolute_row * src_stride + absolute_col);
            } else {
                float f[kVec];
#pragma unroll
                for (int i = 0; i < kVec; ++i) {
                    const size_t ac = absolute_col + static_cast<size_t>(i);
                    f[i] = (row_ok && ac < col_limit)
                               ? src[absolute_row * src_stride + ac]
                               : 0.0f;
                }
                regs[chunk] = make_float4(f[0], f[1], f[2], f[3]);
            }
        }
    };
    walk(G::mt, G::kt, G::stride_a, a_stage, g.a.data, g.a.layout.strides[0], m0, k0,
         g.a.shape.dims[0], g.a.shape.dims[1], a_aligned, regs_a);
    walk(G::kt, G::nt, G::stride_b, b_stage, g.b.data, g.b.layout.strides[0], k0, n0,
         g.b.shape.dims[0], g.b.shape.dims[1], b_aligned, regs_b);
}

//: Store the accumulator strip to HBM as `d = acc`, one thread per element.  The addend
//: was folded into the accumulator up front, so there is no second read of `c` here.
template <class G>
__device__ __forceinline__ void write_chunk(const DenseGemm& g, const float* stage,
                                            size_t m0, size_t n0) {
    const size_t d_stride = g.d.layout.strides[0];
    for (int slot = static_cast<int>(threadIdx.x); slot < G::stage_c;
         slot += kThreads) {
        const int row = slot / G::nt;
        const int col = slot % G::nt;
        const size_t absolute_row = m0 + static_cast<size_t>(row);
        const size_t absolute_col = n0 + static_cast<size_t>(col);
        if (absolute_row < g.d.shape.dims[0] && absolute_col < g.d.shape.dims[1])
            g.d.data[absolute_row * d_stride + absolute_col] = stage[slot];
    }
}

//: The whole kernel body, parameterised by the tile.
//:
//: `__device__`, not `__global__`: a templated *kernel* is registered under a mangled name
//: this runtime failed to resolve at launch ("Cannot find Symbol with name:
//: ...dense_kernel...TileILi128ELi64E..."), while a plain kernel is registered the way the
//: non-template version always was.  The two instantiations are the wrappers below.
template <class G>
__device__ __forceinline__ void dense_body(const DenseGemm& g) {
    // Two of each: the k-block being computed and the one being filled.  With one buffer
    // an iteration needs two barriers (wrote-then-read, read-then-overwrite); with two, a
    // single barrier orders both, and the global reads for k+1 sit in registers while the
    // mma of k runs.  The A/B buffers are float4 so the staging stores whole vectors.
    __shared__ float4 stage_a_buffer[2][G::stage_a / 4];
    __shared__ float4 stage_b_buffer[2][G::stage_b / 4];
    __shared__ float stage_c_buffer[G::stage_c];

    const int wave = static_cast<int>(threadIdx.x / config::kWaveSize);
    const size_t m0 = static_cast<size_t>(blockIdx.y) * G::mt;
    const size_t n0 = static_cast<size_t>(blockIdx.x) * G::nt;
    const size_t k_total = g.a.shape.dims[1];
    //: The whole tile inside the matrix bounds with a 16 B-aligned result stride: the
    //: result store then goes straight from the accumulator to HBM (no LDS round-trip).
    //: An edge or misaligned tile stores through the bounds-checked strip instead.
    const bool direct = (m0 + G::mt <= g.d.shape.dims[0]) &&
                        (n0 + G::nt <= g.d.shape.dims[1]) &&
                        (g.d.layout.strides[0] % 4 == 0);
    //: float4 staging needs a 16 B-aligned row stride; an odd stride falls back to scalar.
    const bool a_aligned = g.a.layout.strides[0] % 4 == 0;
    const bool b_aligned = g.b.layout.strides[0] % 4 == 0;

    // Two accumulator sets, alternating: `du_mma_sync` writes a destination other than
    // the one it reads, and a pair per fragment is what that costs.  `c_frag` starts at
    // the addend, so the mma's `d_frag = a_frag * b_frag + c_frag` folds it in as it
    // accumulates.
    Accumulator c_frag[G::fragments];
    Accumulator d_frag[G::fragments];
    // Every fragment a k-step needs, materialised up front: the B loads and the A loads
    // are independent, so the scheduler issues them together and the first mma starts
    // while the rest are still in flight.  Loading one group at a time inside the mma
    // loop makes each load wait for the one before it.
    AFragment a_fragment[G::row_halves];
    BFragment b_fragment[G::groups];
#pragma unroll
    for (int index = 0; index < G::fragments; ++index)
        dumma::fill_fragment(d_frag[index], 0.0f);  // the first mma overwrites it

    // Load the addend straight from HBM into the accumulator: `du_load_matrix_sync` with
    // an explicit layout, the documented `d = a*b + c` pattern.  An edge tile's fragment
    // load reads a little past the matrix, but the store skips those positions, so the
    // load needs no separate strip.
    const size_t c_stride = g.c.layout.strides[0];
#pragma unroll
    for (int half = 0; half < G::row_halves; ++half) {
#pragma unroll
        for (int group = 0; group < G::groups; ++group)
            dumma::ld_matrix(c_frag[half * G::groups + group],
                             g.c.data +
                                 (m0 + wave * G::rows_per_wave + half * 16) *
                                     c_stride +
                                 n0 + group * 16,
                             static_cast<unsigned>(c_stride),
                             dumma::native::mem_row_major);
    }

    // Prologue: fill buffer 0, then the loop's single barrier is all that is needed.
    float4 regs_a[G::regs4_a];
    float4 regs_b[G::regs4_b];
    stage_block<G>(false, g, m0, n0, 0, nullptr, nullptr, regs_a, regs_b, a_aligned,
                   b_aligned);
    stage_block<G>(true, g, m0, n0, 0, reinterpret_cast<float*>(stage_a_buffer[0]),
                   reinterpret_cast<float*>(stage_b_buffer[0]), regs_a, regs_b,
                   a_aligned, b_aligned);
    __syncthreads();

    for (size_t k0 = 0, buffer = 0; k0 < k_total; k0 += G::kt, buffer ^= 1) {
        const size_t next = k0 + G::kt;
        // Issue the next block's global reads now: their latency overlaps the mma below
        // instead of being paid at the top of the next iteration.  With one buffer those
        // reads cannot land until this buffer is free, so they are stored after the
        // compute and a second barrier publishes them.
        if (next < k_total)
            stage_block<G>(false, g, m0, n0, next, nullptr, nullptr, regs_a, regs_b,
                           a_aligned, b_aligned);

        float* a_stage = reinterpret_cast<float*>(stage_a_buffer[buffer]);
        float* b_stage = reinterpret_cast<float*>(stage_b_buffer[buffer]);
#pragma unroll
        for (int step = 0; step < G::steps; ++step) {
#pragma unroll
            for (int half = 0; half < G::row_halves; ++half) {
                dumma::ld_matrix(a_fragment[half],
                                 a_stage + (wave * G::rows_per_wave + half * 16) *
                                               G::stride_a +
                                     step * kKT,
                                 static_cast<unsigned>(G::stride_a));
            }
#pragma unroll
            for (int group = 0; group < G::groups; ++group) {
                dumma::ld_matrix(b_fragment[group],
                                 b_stage + step * kKT * G::stride_b + group * 16,
                                 static_cast<unsigned>(G::stride_b));
            }
#pragma unroll
            for (int half = 0; half < G::row_halves; ++half) {
#pragma unroll
                for (int group = 0; group < G::groups; ++group) {
                    const int index = half * G::groups + group;
                    dumma::mma(d_frag[index], a_fragment[half], b_fragment[group],
                               c_frag[index]);
                    Accumulator previous = c_frag[index];
                    c_frag[index] = d_frag[index];
                    d_frag[index] = previous;
                }
            }
        }

        // One barrier covers both "I finished reading this buffer" and "the next block is
        // complete", because the write landed in the buffer nobody reads.
        if (next < k_total)
            stage_block<G>(true, g, m0, n0, next,
                           reinterpret_cast<float*>(stage_a_buffer[buffer ^ 1]),
                           reinterpret_cast<float*>(stage_b_buffer[buffer ^ 1]),
                           regs_a, regs_b, a_aligned, b_aligned);
        __syncthreads();
    }

    // Epilogue: `d = acc`, straight to HBM for an aligned in-bounds tile, and through the
    // bounds-checked strip for an edge tile (one 16-row strip at a time so the C buffer
    // stays small and a tall tile keeps its blocks per CU).
    const size_t d_stride = g.d.layout.strides[0];
    if (direct) {
#pragma unroll
        for (int half = 0; half < G::row_halves; ++half) {
#pragma unroll
            for (int group = 0; group < G::groups; ++group)
                dumma::store_matrix(g.d.data +
                                        (m0 + wave * G::rows_per_wave + half * 16) *
                                            d_stride +
                                        n0 + group * 16,
                                    c_frag[half * G::groups + group],
                                    static_cast<unsigned>(d_stride),
                                    dumma::native::mem_row_major);
        }
    } else {
#if DPA4_DENSE_CCHUNK
        constexpr int kPieces = kWaves * G::row_halves;
        for (int piece = 0; piece < kPieces; ++piece) {
            const int owner = piece / G::row_halves;
            const int half = piece % G::row_halves;
            if (wave == owner) {
#pragma unroll
                for (int group = 0; group < G::groups; ++group) {
                    dumma::store_matrix(stage_c_buffer + group * 16,
                                        c_frag[half * G::groups + group],
                                        static_cast<unsigned>(G::nt),
                                        dumma::native::mem_row_major);
                }
            }
            __syncthreads();
            write_chunk<G>(g, stage_c_buffer,
                           m0 + static_cast<size_t>(piece) * 16, n0);
            __syncthreads();
        }
#else
#pragma unroll
        for (int half = 0; half < G::row_halves; ++half) {
#pragma unroll
            for (int group = 0; group < G::groups; ++group) {
                const int index = half * G::groups + group;
                dumma::store_matrix(stage_c_buffer +
                                        (wave * G::rows_per_wave + half * 16) * G::nt +
                                        group * 16,
                                    c_frag[index], static_cast<unsigned>(G::nt),
                                    dumma::native::mem_row_major);
            }
        }
        __syncthreads();
        write_chunk<G>(g, stage_c_buffer, m0, n0);
#endif
    }
}

//: Each geometry gets a plain kernel.
__global__ void __launch_bounds__(kThreads)
dense_kernel_128x64(const DenseGemm g) {
    dense_body<Tile<128, 64, 8>>(g);
}

}  // namespace dense_gemm

#ifndef __HIP_DEVICE_COMPILE__
namespace {

//: A tile geometry and the kernel that runs it.
struct Variant {
    int mt;
    int nt;
    int kt;
    void (*launch)(dense_gemm::DenseGemm);
};

const Variant kVariants[] = {
    {128, 64, 8, &dense_gemm::dense_kernel_128x64},
};

int device_cus() {
    int cus = 0;
    int device = 0;
    if (hipGetDevice(&device) == hipSuccess) {
        hipDeviceProp_t properties{};
        if (hipGetDeviceProperties(&properties, device) == hipSuccess)
            cus = properties.multiProcessorCount;
    }
    return cus;
}

//: Pick the tile from the shape alone: the first geometry whose grid fills the device,
//: descending arithmetic intensity; a shape too small for any of them takes the smallest
//: tile (most blocks).  No names, no environment override -- the dimensions are the input.
const Variant& choose_variant(int64_t m, int64_t n) {
    const auto blocks = [&](const Variant& variant) {
        return ((m + variant.mt - 1) / variant.mt) * ((n + variant.nt - 1) / variant.nt);
    };
    const int cus = device_cus();
    if (cus > 0) {
        for (const Variant& variant : kVariants) {
            if (blocks(variant) >= cus) return variant;
        }
    }
    const Variant* best = &kVariants[0];
    for (const Variant& variant : kVariants) {
        if (blocks(variant) > blocks(*best)) best = &variant;
    }
    return *best;
}

}  // namespace

//: One launch: the grid was chosen from the shape, the block size is fixed, and the
//: stream is the ambient CUDA stream.  A macro rather than a helper because the launch
//: target is a kernel symbol (or a pointer to one) and `<<<...>>>` takes no ordinary
//: function argument.
#define DENSE_GEMM_LAUNCH(KERNEL, GRID, G)                               \
    (KERNEL)<<<(GRID), dense_gemm::kThreads, 0,                          \
               at::cuda::getCurrentCUDAStream()>>>(G)

Tensor gemm_dense_hip(Tensor a, Tensor b, Tensor c, Tensor d) {
    f32(a);
    f32(b);
    f32(c);
    f32(d);
    TORCH_CHECK(a.dim() == 2 && b.dim() == 2, "matrices must be 2-D");
    TORCH_CHECK(a.size(1) == b.size(0),
                "expected A (M,K) and B (K,N); got K = ", a.size(1), " and ",
                b.size(0));
    const int64_t m = a.size(0);
    const int64_t n = b.size(1);
    TORCH_CHECK(c.size(0) == m && c.size(1) == n,
                "expected C (M,N) to match A and B");
    TORCH_CHECK(d.size(0) == m && d.size(1) == n,
                "expected D (M,N) to match A and B");
    same_device(a, {b, c, d});

    const at::cuda::OptionalCUDAGuard guard(a.device());

    dense_gemm::DenseGemm g{};
    ops::tensor::from_torch(a, g.a);
    ops::tensor::from_torch(b, g.b);
    ops::tensor::from_torch(c, g.c);
    ops::tensor::from_torch(d, g.d);
    TORCH_CHECK(g.valid(), "the dense GEMM operands are not consistent");

    const Variant* variant = choose_variant(m, n);
    const dim3 grid(static_cast<unsigned>((n + variant->nt - 1) / variant->nt),
                    static_cast<unsigned>((m + variant->mt - 1) / variant->mt));

    // `DPA4_DEBUG_GEMM=1` prints what decides occupancy for this kernel -- the facts a
    // profiler would show first, available without one.
    if (std::getenv("DPA4_DEBUG_GEMM") != nullptr) {
        hipFuncAttributes attributes{};
        if (hipFuncGetAttributes(&attributes,
                                 reinterpret_cast<const void*>(variant->launch)) ==
            hipSuccess) {
            std::printf(
                "dense gemm: tile=%dx%dx%d regs=%d static_lds=%zu B threads=%d "
                "grid=(%u,%u)\n",
                variant->mt, variant->nt, variant->kt, attributes.numRegs,
                static_cast<size_t>(attributes.sharedSizeBytes), dense_gemm::kThreads,
                grid.x, grid.y);
            std::fflush(stdout);
        }
    }

    DENSE_GEMM_LAUNCH(variant->launch, grid, g);
    launch_check();
    return d;
}
#endif  // __HIP_DEVICE_COMPILE__
