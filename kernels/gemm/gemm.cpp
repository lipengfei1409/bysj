// The dense GEMM `d = a @ b + c`: device kernels, torch entry point and Python
// binding (`gemm_bind`) in one file.  It includes the shared headers from
// `include/` and nothing else.

#include <hip/hip_runtime.h>
#include <du_mma.h>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

//: Host-only headers, kept out of the device pass: the device compilation of
//: this file needs none of them, and torch out of that pass is what lets
//: `tools/gemm_isa.py` compile it without torch's include forest (whose
//: cusparse.h lives wherever the DTK install put it).
#ifndef __HIP_DEVICE_COMPILE__
#include "ops.h"
#include "checks.h"
#include "ops/tensor.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#endif

// A standalone dense GEMM `d = a @ b + c` for the DCU: it needs neither torch
// nor the ops headers, only DUMMA and HIP.  The design reads as five layers,
// outermost first -- `Tile` below is the one place all five meet, and the
// config registry is where a launch picks among them.
//
//   CU tile      what one BLOCK computes: a 128x64 (or 128x128) output tile,
//                staged KT k-values at a time.  Sized so the two SMEM stage
//                pairs fit twice per CU (2 blocks/CU at ~28.5 KB).
//   thread tile  how the block's waves tile the CU block: a 1xW row strip or
//                a 2x2 grid (COL_GROUPS).  Each wave owns rows_per_wave x cpw
//                of the output and re-reads its neighbours' A rows / B
//                columns -- the wave count trades occupancy against the load
//                ratio (synchronous LDS fragment loads per mma).
//   fragment     the wave's tile walks in m16n16k8 matrix-core fragments:
//                row_halves x groups accumulator fragments, each an m16n16
//                fp32 tile held in registers (4 floats per lane).
//   k stages     two SMEM buffers per operand, KT k-values deep, rotated
//                ping/pong.  Per staged block: global -> registers (read one
//                block ahead) -> SMEM -> fragments (the OTHER register set,
//                preloaded one iteration earlier), one barrier per iteration.
//                A rows carry APAD floats of padding, B rows PAD.
//   edges        handled by predicate: the stages zero-fill out-of-bounds
//                values and the epilogue skips them, so M, N, K may be
//                anything.  A wave whose rows all sit past M skips its
//                compute but still stages and hits every barrier.
//
//   addend       `c` is loaded straight from HBM into the accumulator
//                (du_load_matrix_sync with mem_row_major), so the mma's own
//                `d_frag = a*b + c_frag` folds it in.
//   epilogue     `d = acc`, straight to HBM for an in-bounds aligned tile; an
//                edge tile goes through a 16-row strip that reuses the first
//                A stage buffer, so the epilogue adds no SMEM of its own.



namespace gemm {

namespace native = ::du::dumma;

//: Build-time knobs, so the machine can answer "which of these costs what" without a
//: profiler: each one changes exactly one decision, and the others stay put.
//:
//:   DPA4_DENSE_PAD      row padding in floats (0 disables: the conflict hypothesis)
//:   DPA4_DENSE_APAD     A-stage row padding, default = DPA4_DENSE_PAD.  Any 16 B
//:                       aligned A stride structurally leaves the 16 fragment rows
//:                       only 8 distinct bank starts (stride is a multiple of 4
//:                       floats, so the residue gcd with 32 banks is >= 4); an
//:                       even non-multiple-of-4 stride (2: stride kt+2) keeps 8 B
//:                       rows and spreads 16 distinct starts, at the price of the
//:                       8 B (float2-pair) staging write
//:   DPA4_DENSE_KT       k values staged per buffer, default 16 (a multiple of 8)
//:   DPA4_DENSE_WAVES    runtime env: 8 (default) or 2 warps per block; 2 hands each
//:                       wave four times the accumulators (a 64x64 output block per
//:                       wave), halving the LDS fragment loads per mma
#ifndef DPA4_DENSE_PAD
#define DPA4_DENSE_PAD 4
#endif
#ifndef DPA4_DENSE_APAD
#define DPA4_DENSE_APAD DPA4_DENSE_PAD
#endif
#ifndef DPA4_DENSE_KT
#define DPA4_DENSE_KT 16
#endif
constexpr int kPad = DPA4_DENSE_PAD;
constexpr int kAPad = DPA4_DENSE_APAD;
constexpr int kKT = 8;      //: m16n16k8: the widest float32 fragment
constexpr int kWaveSize = 64;

using AFragment = ::du::dumma::DUFragment<::du::dumma::matrix_a, 16, 16, kKT, float,
                                          ::du::dumma::row_major>;
using BFragment = ::du::dumma::DUFragment<::du::dumma::matrix_b, 16, 16, kKT, float,
                                          ::du::dumma::row_major>;
using Accumulator =
    ::du::dumma::DUFragment<::du::dumma::accumulator, 16, 16, kKT, float>;

//: The DUMMA calls the kernel makes -- the same four thin wrappers as
//: `include/ops/dumma.h`, inlined here so this directory stands alone.
template <typename Fragment, typename T>
__device__ inline void fill_fragment(Fragment& dst, const T& value) {
    native::du_fill_fragment(dst, value);
}
template <typename Fragment, typename T>
__device__ inline void ld_matrix(Fragment& dst, const T* src, unsigned ld) {
    native::du_load_matrix_sync(dst, src, ld);
}
template <typename Fragment, typename T, typename NativeLayout>
__device__ inline void ld_matrix(Fragment& dst, const T* src, unsigned ld,
                                 NativeLayout layout) {
    native::du_load_matrix_sync(dst, src, ld, layout);
}
template <typename DstFragment, typename AFrag, typename BFrag, typename CFrag>
__device__ inline void mma(DstFragment& dst, const AFrag& a, const BFrag& b,
                           const CFrag& c) {
    native::du_mma_sync(dst, a, b, c);
}
template <typename T, typename Fragment, typename NativeLayout>
__device__ inline void store_matrix(T* dst, const Fragment& src, unsigned ld,
                                    NativeLayout layout) {
    native::du_store_matrix_sync(dst, src, ld, layout);
}

//: What a launch reads and writes: plain row-major HBM views.  All index
//: arithmetic is int32: every DPA4 dense shape's linear extent is far below
//: 2^31 (the largest is 55.3M elements), and 64-bit VALU address math was
//: the top suspect behind the measured 63% ALU load -- the hipprof gap
//: table's third row.  The torch entry point refuses anything that would
//: overflow, so the narrowing cannot be silent.
struct DenseGemm {
    const float* a;
    int a_stride;  // (m, k), row stride
    const float* b;
    int b_stride;  // (k, n)
    const float* c;
    int c_stride;  // (m, n) addend
    float* d;
    int d_stride;  // (m, n) result
    int m, n, k;
};

//: Everything about one tile size, derived from (MT, NT, wave count) in one place.
//:
//: Padding rather than swizzling: `du_load_matrix_sync(fragment&, const float* p,
//: unsigned ldm)` carries no layout except a leading dimension, so the tile it consumes
//: must be plain row-major.  Padding only changes the stride, which the loader
//: understands, so it cannot be silently wrong.
template <int MT, int NT, int KK = 8, int WAVES = 8, int COL_GROUPS = 1>
struct Tile {
    //: -- CU tile: the block's output footprint and its k-stage depth --
    static constexpr int mt = MT;
    static constexpr int nt = NT;
    static constexpr int kt = KK;          //: k values staged per buffer
    static constexpr int steps = KK / kKT; //: k8 fragments per stage

    //: -- thread tile: how the block's waves tile the CU block --
    static constexpr int waves = WAVES;    //: warps per block (hardware wave64)
    static constexpr int threads = WAVES * kWaveSize;
    static constexpr int col_groups = COL_GROUPS; //: waves across the tile width
    static constexpr int cpw = NT / COL_GROUPS;   //: columns per wave
    static constexpr int row_groups = WAVES / COL_GROUPS;
    static constexpr int rows_per_wave = MT / row_groups;
    static constexpr int row_halves = rows_per_wave / 16;
    static constexpr int groups = cpw / 16;        //: B fragments per wave
    static constexpr int fragments = row_halves * groups;  //: accumulators per wave

    //: -- SMEM stages: two buffers per operand; an A row is k values, a B row
    //: is output columns, each row padded --
    static constexpr int stride_a = kt + kAPad;
    static constexpr int stride_b = NT + kPad;

    static constexpr int stage_a = MT * stride_a;
    static constexpr int stage_b = kt * stride_b;
    //: The epilogue strip is 16 rows x NT; it borrows the dead A stage buffer
    //: when that stage is large enough (128-row stages), and gets a dedicated
    //: float4 array otherwise (the 128x128 tile's stage is only 16 rows deep).
    static constexpr int strip = 16 * NT;
    static constexpr bool strip_reuses_a = stage_a >= strip;

    //: Staging is float4: register counts are in float4 units.
    static constexpr int slots_a = MT * kt;
    static constexpr int slots_b = kt * NT;
    static constexpr int vecs_a = slots_a / 4;
    static constexpr int vecs_b = slots_b / 4;
    static constexpr int regs4_a = (vecs_a + threads - 1) / threads;
    static constexpr int regs4_b = (vecs_b + threads - 1) / threads;

    static constexpr int lds_bytes = (2 * stage_a + 2 * stage_b) * 4;

    static_assert(WAVES % COL_GROUPS == 0, "the wave grid must tile the width");
    static_assert(row_groups * rows_per_wave == MT, "the waves must cover the tile rows");
    static_assert(rows_per_wave % 16 == 0, "a wave owns whole 16-row fragments");
    static_assert(cpw % 16 == 0, "a wave owns whole 16-wide column groups");
    static_assert(NT % 16 == 0, "the tile width must be whole 16-wide groups");
    static_assert(stride_a * 4 % 8 == 0,
                  "an A row must stay 8 B aligned for the fragment loader");
    static_assert(stride_b * 4 % 16 == 0,
                  "a padded B row must stay 16 B aligned for the fragment loader");
    static_assert(kt % kKT == 0, "the k stage must be whole k8 fragments");
    static_assert(stage_b == kt * stride_b, "B rows are k values");
    static_assert(slots_a == MT * kt, "A stage is MT rows of kt columns");
    static_assert(slots_b == kt * NT, "B stage is kt rows of NT columns");
    static_assert(slots_a % 4 == 0 && slots_b % 4 == 0,
                  "a stage must be a whole number of float4");
    static_assert(stage_a % 4 == 0 && stage_b % 4 == 0,
                  "a stage must fill the float4 buffer evenly");
    static_assert(regs4_a * threads >= vecs_a, "the register split must cover the stage");
    static_assert(regs4_b * threads >= vecs_b, "the register split must cover the stage");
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
__device__ __forceinline__ void stage_block(bool store, const DenseGemm& g, int m0,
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
                    //: An odd-width stride (DPA4_DENSE_APAD=2) keeps only 8 B row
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
    walk(G::mt, G::kt, G::stride_a, a_stage, g.a, g.a_stride, m0, k0, g.m, g.k, a_aligned,
         regs_a);
    walk(G::kt, G::nt, G::stride_b, b_stage, g.b, g.b_stride, k0, n0, g.k, g.n, b_aligned,
         regs_b);
}

//: Store the accumulator strip to HBM as `d = acc`, one thread per element.  The addend
//: lives in the accumulator already, so there is no second read of `c` here.
template <class G>
__device__ __forceinline__ void write_chunk(const DenseGemm& g, const float* stage,
                                            int m0, int col0) {
    // One owning wave's strip: 16 rows x G::cpw columns.  The owner stores its
    // fragments with row stride G::nt, so the read side matches that layout.
    for (int slot = static_cast<int>(threadIdx.x); slot < 16 * G::cpw;
         slot += G::threads) {
        const int row = slot / G::cpw;
        const int col = slot % G::cpw;
        const int absolute_row = m0 + row;
        const int absolute_col = col0 + col;
        if (absolute_row < g.m && absolute_col < g.n)
            g.d[absolute_row * g.d_stride + absolute_col] =
                stage[row * G::nt + col];
    }
}

//: The whole kernel body, parameterised by the tile.
//:
//: `__device__`, not `__global__`: a templated *kernel* is registered under a mangled
//: name the runtime failed to resolve at launch, while a plain kernel is registered the
//: way the non-template version always was.  The instantiation is the wrapper below.
template <class G>
__device__ __forceinline__ void dense_body(const DenseGemm& g) {
    //: -- the k-stage pipeline: two SMEM buffers per operand, one barrier per
    //: staged block.  The rotation, one pair of staged blocks at a time:
    //:
    //:   global --(float4 regs, one block ahead)--> SMEM stage 0/1
    //:   SMEM stage 0/1 --(fragment set 0/1, preloaded a block early)--> mma burst
    //:
    //: Entering pair p: set 0 holds block 2p's fragments, buffer 0 stages it,
    //: and the staging registers already hold block 2p+1's global reads.  The
    //: single barrier per iteration orders both the SMEM handoff and the
    //: fragment preloads; the mma burst of block k stalls behind the in-flight
    //: mfma of the previous burst instead of fronting its own loads.
    __shared__ float4 stage_a_buffer[2][G::stage_a / 4];
    __shared__ float4 stage_b_buffer[2][G::stage_b / 4];
    __shared__ float4 strip_buffer[G::strip_reuses_a ? 1 : G::strip / 4];

    const int wave = static_cast<int>(threadIdx.x / kWaveSize);
    // The wave grid tiles the block tile in two dimensions: row_groups down,
    // col_groups across.  A wave's fragment set then covers rows_per_wave rows
    // and cpw columns, and every offset below composes from (rg, cg, half,
    // group, step).
    const int rg = wave / G::col_groups;
    const int cg = wave % G::col_groups;
    const int wave_col0 = cg * G::cpw;
    const int m0 = blockIdx.y * G::mt;
    const int n0 = blockIdx.x * G::nt;
    const int k_total = g.k;
    const int wave_row0 = m0 + rg * G::rows_per_wave;
    //: A wave whose 16 rows all sit past `m` produces nothing: it skips the c load and
    //: the wave-local work below, but still stages and hits every barrier.
    const bool wave_live = wave_row0 < g.m;
    //: The whole tile inside the matrix bounds with a 16 B-aligned result stride: the
    //: result store goes straight from the accumulator to HBM.  An edge or misaligned
    //: tile stores through the bounds-checked strip instead.
    const bool direct = (m0 + G::mt <= g.m) && (n0 + G::nt <= g.n) &&
                        (g.d_stride % 4 == 0);
    //: float4 staging needs a 16 B-aligned row stride; an odd stride falls back to scalar.
    const bool a_aligned = g.a_stride % 4 == 0;
    const bool b_aligned = g.b_stride % 4 == 0;

    // Two accumulator sets, alternating: `du_mma_sync` writes a destination other than
    // the one it reads, and a pair per fragment is what that costs.  `c_frag` starts at
    // the addend, so `d_frag = a_frag * b_frag + c_frag` folds it in as it accumulates.
    Accumulator c_frag[G::fragments];
    Accumulator d_frag[G::fragments];
    // Two fragment sets, same trick one level up: the mma burst of block k runs
    // on the set preloaded one iteration earlier, so the synchronous LDS loads
    // stall the wave behind the in-flight mfma instead of in front of its burst.
    AFragment a_fragment[2][G::steps][G::row_halves];
    BFragment b_fragment[2][G::steps][G::groups];
#pragma unroll
    for (int index = 0; index < G::fragments; ++index)
        fill_fragment(d_frag[index], 0.0f);  // the first mma overwrites it

    // Load the addend straight from HBM into the accumulator: `du_load_matrix_sync` with
    // an explicit layout, the documented `d = a*b + c` pattern.  An edge tile's fragment
    // load reads a little past the matrix, but the store skips those positions.  A wave
    // entirely past `m` skips the load: its result is never stored.
    const int c_stride = g.c_stride;
    if (wave_live) {
#pragma unroll
        for (int half = 0; half < G::row_halves; ++half) {
#pragma unroll
            for (int group = 0; group < G::groups; ++group)
                ld_matrix(c_frag[half * G::groups + group],
                          g.c + (wave_row0 + half * 16) * c_stride + n0 + wave_col0 + group * 16,
                          static_cast<unsigned>(c_stride), native::mem_row_major);
        }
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

    // Preload set 0 (block 0): the loop's mma bursts then always run on
    // fragments that are already resident.
    if (wave_live) {
#pragma unroll
        for (int step = 0; step < G::steps; ++step) {
#pragma unroll
            for (int half = 0; half < G::row_halves; ++half) {
                ld_matrix(a_fragment[0][step][half],
                          reinterpret_cast<float*>(stage_a_buffer[0]) +
                              (rg * G::rows_per_wave + half * 16) * G::stride_a +
                              step * kKT,
                          static_cast<unsigned>(G::stride_a));
            }
#pragma unroll
            for (int group = 0; group < G::groups; ++group) {
                ld_matrix(b_fragment[0][step][group],
                          reinterpret_cast<float*>(stage_b_buffer[0]) +
                              step * kKT * G::stride_b + wave_col0 + group * 16,
                          static_cast<unsigned>(G::stride_b));
            }
        }
    }

    // Staged blocks are processed in pairs, so each fragment set index is a
    // literal: a runtime set index makes the fragment arrays dynamically indexed,
    // which lands them in scratch memory (the second DCU build ran at 0.13x
    // because of exactly that).
    const int n_blocks = static_cast<int>((k_total + G::kt - 1) / G::kt);
    const int n_pairs = n_blocks / 2;

    // Prefetch block 1's global reads: the first pair body stages it into
    // buffer 1 behind the first burst.  Invariant entering a pair: set 0 holds
    // staged block 2p, buffer 0 stages it, and regs_a/regs_b hold block 2p+1's
    // global reads.
    if (n_blocks > 1) {
        stage_block<G>(false, g, m0, n0, G::kt, nullptr, nullptr, regs_a, regs_b,
                       a_aligned, b_aligned);
    }

    for (int pair = 0; pair < n_pairs; ++pair) {
        const int k0 = pair * (2 * G::kt);
        const int k1 = k0 + G::kt;
        const int k2 = k1 + G::kt;
        const bool has1 = k1 < k_total;
        const bool has2 = k2 < k_total;
        const bool has3 = k2 + G::kt < k_total;

        // Burst of block 2p, on the set that entered the pair.
        if (wave_live) {
#pragma unroll
            for (int step = 0; step < G::steps; ++step) {
#pragma unroll
                for (int half = 0; half < G::row_halves; ++half) {
#pragma unroll
                    for (int group = 0; group < G::groups; ++group) {
                        const int index = half * G::groups + group;
                        mma(d_frag[index], a_fragment[0][step][half],
                            b_fragment[0][step][group], c_frag[index]);
                        Accumulator previous = c_frag[index];
                        c_frag[index] = d_frag[index];
                        d_frag[index] = previous;
                    }
                }
            }
        }

        if (has1) {
            // block 2p+1's global reads are already in the staging registers
            stage_block<G>(true, g, m0, n0, k1,
                           reinterpret_cast<float*>(stage_a_buffer[1]),
                           reinterpret_cast<float*>(stage_b_buffer[1]),
                           regs_a, regs_b, a_aligned, b_aligned);
            __syncthreads();
            if (wave_live) {
                // preload set 1 behind the in-flight mfma of block 2p
#pragma unroll
                for (int step = 0; step < G::steps; ++step) {
#pragma unroll
                    for (int half = 0; half < G::row_halves; ++half) {
                        ld_matrix(a_fragment[1][step][half],
                                  reinterpret_cast<float*>(stage_a_buffer[1]) +
                                      (rg * G::rows_per_wave + half * 16) * G::stride_a +
                                      step * kKT,
                                  static_cast<unsigned>(G::stride_a));
                    }
#pragma unroll
                    for (int group = 0; group < G::groups; ++group) {
                        ld_matrix(b_fragment[1][step][group],
                                  reinterpret_cast<float*>(stage_b_buffer[1]) +
                                      step * kKT * G::stride_b + wave_col0 + group * 16,
                                  static_cast<unsigned>(G::stride_b));
                    }
                }
            }
        }

        // Burst of block 2p+1.
        if (has1 && wave_live) {
#pragma unroll
            for (int step = 0; step < G::steps; ++step) {
#pragma unroll
                for (int half = 0; half < G::row_halves; ++half) {
#pragma unroll
                    for (int group = 0; group < G::groups; ++group) {
                        const int index = half * G::groups + group;
                        mma(d_frag[index], a_fragment[1][step][half],
                            b_fragment[1][step][group], c_frag[index]);
                        Accumulator previous = c_frag[index];
                        c_frag[index] = d_frag[index];
                        d_frag[index] = previous;
                    }
                }
            }
        }

        if (has2) {
            // refill the pair: prefetch block 2p+2's global reads, stage them
            // into buffer 0, preload set 0
            stage_block<G>(false, g, m0, n0, k2, nullptr, nullptr, regs_a, regs_b,
                           a_aligned, b_aligned);
            stage_block<G>(true, g, m0, n0, k2,
                           reinterpret_cast<float*>(stage_a_buffer[0]),
                           reinterpret_cast<float*>(stage_b_buffer[0]),
                           regs_a, regs_b, a_aligned, b_aligned);
            __syncthreads();
            if (wave_live) {
#pragma unroll
                for (int step = 0; step < G::steps; ++step) {
#pragma unroll
                    for (int half = 0; half < G::row_halves; ++half) {
                        ld_matrix(a_fragment[0][step][half],
                                  reinterpret_cast<float*>(stage_a_buffer[0]) +
                                      (rg * G::rows_per_wave + half * 16) * G::stride_a +
                                      step * kKT,
                                  static_cast<unsigned>(G::stride_a));
                    }
#pragma unroll
                    for (int group = 0; group < G::groups; ++group) {
                        ld_matrix(b_fragment[0][step][group],
                                  reinterpret_cast<float*>(stage_b_buffer[0]) +
                                      step * kKT * G::stride_b + wave_col0 + group * 16,
                                  static_cast<unsigned>(G::stride_b));
                    }
                }
            }
        }

        if (has3) {
            // block 2p+3's global reads, for the next pair's stage into buffer 1
            stage_block<G>(false, g, m0, n0, k2 + G::kt, nullptr, nullptr,
                           regs_a, regs_b, a_aligned, b_aligned);
        }
    }

    // Odd staged-block count: the last block sits in set 0 / buffer 0.
    if (n_blocks % 2 == 1 && wave_live) {
#pragma unroll
        for (int step = 0; step < G::steps; ++step) {
#pragma unroll
            for (int half = 0; half < G::row_halves; ++half) {
#pragma unroll
                for (int group = 0; group < G::groups; ++group) {
                    const int index = half * G::groups + group;
                    mma(d_frag[index], a_fragment[0][step][half],
                        b_fragment[0][step][group], c_frag[index]);
                    Accumulator previous = c_frag[index];
                    c_frag[index] = d_frag[index];
                    d_frag[index] = previous;
                }
            }
        }
    }

    // Epilogue: `d = acc`, straight to HBM for an aligned in-bounds tile, and through a
    // 16-row strip for an edge tile.  The strip borrows the dead A stage buffer when
    // that stage covers 16 x NT (128-row stages), and uses its own float4 array
    // otherwise (the 128x128 tile's stage is only 16 rows deep).
    const int d_stride = g.d_stride;
    if (direct) {
#pragma unroll
        for (int half = 0; half < G::row_halves; ++half) {
#pragma unroll
            for (int group = 0; group < G::groups; ++group)
                store_matrix(g.d + (m0 + rg * G::rows_per_wave + half * 16) * d_stride +
                                 n0 + group * 16,
                             c_frag[half * G::groups + group],
                             static_cast<unsigned>(d_stride), native::mem_row_major);
        }
    } else {
        float* strip = G::strip_reuses_a
                           ? reinterpret_cast<float*>(stage_a_buffer[0])
                           : reinterpret_cast<float*>(strip_buffer);
        constexpr int kPieces = G::waves * G::row_halves;
        for (int piece = 0; piece < kPieces; ++piece) {
            const int owner = piece / G::row_halves;
            const int half = piece % G::row_halves;
            const int owner_cg = owner % G::col_groups;
            if (wave == owner && wave_live) {
#pragma unroll
                for (int group = 0; group < G::groups; ++group)
                    store_matrix(strip + wave_col0 + group * 16,
                                 c_frag[half * G::groups + group],
                                 static_cast<unsigned>(G::nt), native::mem_row_major);
            }
            __syncthreads();
            write_chunk<G>(g, strip, m0 + piece * 16,
                           n0 + owner_cg * G::cpw);
            __syncthreads();
        }
    }
}

//: Four instantiations over two tile shapes, all compiled: the 128x64 tile in
//: three wave shapes (8 waves x 16 rows = one fragment row per wave; 4 waves x
//: 32 rows; 2 waves x 64 rows = sixteen accumulators per wave), and the
//: CUTLASS-default-shaped 128x128 tile (8 warps in a 4x2 grid, each wave 32
//: rows x 64 cols, KT=8 so the shallow stage holds two blocks per CU -- stage
//: arithmetic intensity 32.8 flop/B against 21.3 for the 128x64 tile).
//: The compiled configuration registry.  One row per instantiation -- the CU
//: tile, the thread-tile grid, what one wave owns, the fragment load ratio
//: (synchronous LDS fragment loads per mma), and the SMEM both stage pairs
//: occupy.  All five compile; the launch picks the first registry row whose
//: rule accepts the shape.
//:
//:   kernel                  CU tile   wave grid   wave tile   ratio   SMEM
//:   dense_kernel_128x64_w8   128x64    8x1 strip   16x64       1.25    28.5 KB
//:   dense_kernel_128x64_w8g2 128x64    2x2 grid    32x32       1.00    28.5 KB
//:   dense_kernel_128x64_w4   128x64    4x1 strip   32x64       0.75    28.5 KB
//:   dense_kernel_128x64_w2   128x64    2x1 strip   64x64       0.375   28.5 KB
//:   dense_kernel_128x128_w8  128x128   4x2 grid    32x64       0.75    28.7 KB
//:
//: The aliases live at namespace scope because `__launch_bounds__` and
//: `hipLaunchKernelGGL` split their arguments on commas -- a `Tile<...>`
//: template argument written inline would break parsing.
using CfgW8 = Tile<128, 64, DPA4_DENSE_KT, 8>;
using CfgW8G2 = Tile<128, 64, DPA4_DENSE_KT, 8, 2>;  //: the Triton champion's
                                                     //: topology on this block
using CfgW4 = Tile<128, 64, DPA4_DENSE_KT, 4>;
using CfgW2 = Tile<128, 64, DPA4_DENSE_KT, 2>;
using Cfg128 = Tile<128, 128, 8, 8, 2>;

__global__ void __launch_bounds__(CfgW8::threads)
dense_kernel_128x64_w8(const DenseGemm g) {
    dense_body<CfgW8>(g);
}

__global__ void __launch_bounds__(CfgW8G2::threads)
dense_kernel_128x64_w8g2(const DenseGemm g) {
    dense_body<CfgW8G2>(g);
}

__global__ void __launch_bounds__(CfgW4::threads)
dense_kernel_128x64_w4(const DenseGemm g) {
    dense_body<CfgW4>(g);
}

__global__ void __launch_bounds__(CfgW2::threads)
dense_kernel_128x64_w2(const DenseGemm g) {
    dense_body<CfgW2>(g);
}

__global__ void __launch_bounds__(Cfg128::threads)
dense_kernel_128x128_w8(const DenseGemm g) {
    dense_body<Cfg128>(g);
}

//: Shape dispatch, calibrated on the preset matrices of both cards (gemm.md §2).
//: The axes that matter and what they measured:
//:
//:   K depth      deep K (>= 384) amortises the load chain over a long k loop,
//:                so occupancy repays the extra waves: 8 waves (16/CU), ratio
//:                1.25 -- slot-rows-384 0.491 vs 0.464 (gfx928).  Shallow K pays
//:                the load chain once per staged block: 4 waves, ratio 0.75 --
//:                K=192 0.435 vs 0.361, K=64 0.275 vs 0.148 (gfx928).
//:   tile         the 128x128 tile never beat 128x64 on the model shapes (they
//:                are compute-bound; its stage-AI win pays only on HBM-bound
//:                shapes) -- env override only.
//:   grid         the 2x2 grid measured +4.5% on gfx928 (0.463 -> 0.484, same
//:                tier); default off pending the gfx936 A/B.
//:   gfx936 note  the wave rule is gfx928-calibrated; the gfx936 A/B battery
//:                is the pending check.
//:
//: No runtime knobs: launch reads nothing but the shape.  The A/B levers that
//: used to be environment variables are compile-time defaults now -- pass
//: -DDPA4_DENSE_GRID2=1 / -DDPA4_DENSE_TILE128=1 to build the other default.
#ifndef DPA4_DENSE_GRID2
#define DPA4_DENSE_GRID2 0
#endif
#ifndef DPA4_DENSE_TILE128
#define DPA4_DENSE_TILE128 0
#endif
#ifndef DPA4_DENSE_W2
#define DPA4_DENSE_W2 0
#endif

//: The launch's only decision is WHICH configuration row accepts the shape;
//: every parameter rides the row's type.  Each row pairs its Tile with the
//: kernel that runs it and an acceptance rule -- a compile-time predicate over
//: K.  The registry's order is priority: the first accepting row launches.
template <class TileT, void (*KernelFn)(const DenseGemm), class Rule>
struct Config {
    using tile = TileT;
    static constexpr bool accepts(int k) { return Rule::test(k); }
};

//: Acceptance rules.  The K-depth split carries the preset calibration (see
//: the table above); the flagged rules are the A/B levers (-D at build time).
struct RuleDeepK {
    static constexpr bool test(int k) { return k >= 384; }
};
struct RuleShallowK {
    static constexpr bool test(int k) { return k < 384; }
};
struct RuleTile128 {
    static constexpr bool test(int) { return DPA4_DENSE_TILE128 != 0; }
};
struct RuleW2 {
    static constexpr bool test(int) { return DPA4_DENSE_W2 != 0; }
};
struct RuleGrid2 {
    static constexpr bool test(int k) {
        return k >= 384 && DPA4_DENSE_GRID2 != 0;
    }
};

//: One launch per accepting row: the grid arithmetic reads the row's Tile
//: constants, the debug print reports them, and the kernel is the row's.
template <class Cfg>
inline void launch_one(const DenseGemm& g, hipStream_t stream) {
    constexpr int tile_m = Cfg::tile::mt;
    constexpr int tile_n = Cfg::tile::nt;
    const dim3 grid(static_cast<unsigned>((g.n + tile_n - 1) / tile_n),
                    static_cast<unsigned>((g.m + tile_m - 1) / tile_m));
#ifdef DEBUG
    {
        hipFuncAttributes attributes{};
        if (hipFuncGetAttributes(&attributes,
                                  reinterpret_cast<const void*>(Cfg::kernel)) ==
            hipSuccess) {
            std::printf(
                "dense gemm: tile=%dx%dx%d waves=%d grid=%dx2 pad=%d/%d regs=%d "
                "static_lds=%zu B threads=%d grid=(%u,%u)\n",
                tile_m, tile_n, Cfg::tile::kt, Cfg::tile::waves,
                Cfg::tile::col_groups, kAPad, kPad, attributes.numRegs,
                static_cast<size_t>(attributes.sharedSizeBytes),
                Cfg::tile::threads, grid.x, grid.y);
            std::fflush(stdout);
        }
    }
#endif
    hipLaunchKernelGGL(*Cfg::kernel, grid, Cfg::tile::threads, 0, stream, g);
}

//: The configuration registry, highest priority first.  W8 and W4 together
//: cover every K, so the fold always launches exactly one kernel.
template <class... Cfgs>
struct Registry {
    template <class Cfg>
    static bool try_launch(const DenseGemm& g, hipStream_t stream) {
        if (!Cfg::accepts(g.k)) {
            return false;
        }
        launch_one<Cfg>(g, stream);
        return true;
    }
    static void run(const DenseGemm& g, hipStream_t stream) {
        // left-to-right fold: the first accepting row launches and the rest
        // short-circuit
        (try_launch<Cfgs>(g, stream) || ...);
    }
};

using DenseConfigs = Registry<
    Config<Cfg128, &dense_kernel_128x128_w8, RuleTile128>,
    Config<CfgW2, &dense_kernel_128x64_w2, RuleW2>,
    Config<CfgW8G2, &dense_kernel_128x64_w8g2, RuleGrid2>,
    Config<CfgW8, &dense_kernel_128x64_w8, RuleDeepK>,
    Config<CfgW4, &dense_kernel_128x64_w4, RuleShallowK>>;

//: The launch function the torch entry point below calls.  `stream` defaults
//: to the null stream; the entry point passes the ambient torch stream.  The
//: debug print (config, registers, SMEM) is compile-time: build with -DDEBUG.
inline void launch(const DenseGemm& g, hipStream_t stream = 0) {
    DenseConfigs::run(g, stream);
}

}  // namespace gemm

#ifndef __HIP_DEVICE_COMPILE__
namespace {
gemm::DenseGemm kernel_view(Tensor a, Tensor b, Tensor c, Tensor d) {
  ops::tensor::Tensor<const float, 2, ops::tensor::MemorySpace::HBM> ta;
  ops::tensor::Tensor<const float, 2, ops::tensor::MemorySpace::HBM> tb;
  ops::tensor::Tensor<const float, 2, ops::tensor::MemorySpace::HBM> tc;
  ops::tensor::Tensor<float, 2, ops::tensor::MemorySpace::HBM> td;
  ops::tensor::from_torch(a, ta);
  ops::tensor::from_torch(b, tb);
  ops::tensor::from_torch(c, tc);
  ops::tensor::from_torch(d, td);
  //: The kernel indexes in int32 (the ALU gap item); the narrowing is
  //: guarded here so a shape beyond the range fails loudly instead of
  //: corrupting.  The linear extents of every DPA4 dense shape sit far
  //: below 2^31 (largest 55.3M elements).
  constexpr int64_t kIndexLimit = 1LL << 31;
  TORCH_CHECK(ta.shape.dims[0] * ta.layout.strides[0] < kIndexLimit &&
                  tb.shape.dims[0] * tb.layout.strides[0] < kIndexLimit &&
                  td.shape.dims[0] * td.layout.strides[0] < kIndexLimit,
              "dense GEMM shape exceeds the int32 index range of the fast path");
  return gemm::DenseGemm{ta.data,           static_cast<int>(ta.layout.strides[0]),
                         tb.data,           static_cast<int>(tb.layout.strides[0]),
                         tc.data,           static_cast<int>(tc.layout.strides[0]),
                         td.data,           static_cast<int>(td.layout.strides[0]),
                         static_cast<int>(ta.shape.dims[0]),
                         static_cast<int>(tb.shape.dims[1]),
                         static_cast<int>(ta.shape.dims[1])};
}
}  // namespace

Tensor gemm_dense_hip(Tensor a, Tensor b, Tensor c, Tensor d) {
  f32(a);
  f32(b);
  f32(c);
  f32(d);
  TORCH_CHECK(a.dim() == 2 && b.dim() == 2, "matrices must be 2-D");
  TORCH_CHECK(a.size(1) == b.size(0), "expected A (M,K) and B (K,N); got K = ",
              a.size(1), " and ", b.size(0));
  const int64_t m = a.size(0);
  const int64_t n = b.size(1);
  TORCH_CHECK(m > 0 && n > 0 && a.size(1) > 0, "the dense GEMM operands are not consistent");
  TORCH_CHECK(c.size(0) == m && c.size(1) == n, "expected C (M,N) to match A and B");
  TORCH_CHECK(d.size(0) == m && d.size(1) == n, "expected D (M,N) to match A and B");
  same_device(a, {b, c, d});

  const at::cuda::OptionalCUDAGuard guard(a.device());
  const gemm::DenseGemm g = kernel_view(a, b, c, d);
  gemm::launch(g, at::cuda::getCurrentCUDAStream());
  launch_check();
  return d;
}

namespace py = pybind11;

// The Python binding for this kernel; see the module in include/bindings.h.
void gemm_bind(pybind11::module& m) {
  m.def("gemm_dense", &gemm_dense_hip, py::arg("a"), py::arg("b"), py::arg("c"),
        py::arg("d"));
}
#endif  // __HIP_DEVICE_COMPILE__
