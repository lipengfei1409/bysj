// The dense GEMM `d = a @ b + c`: device kernels, torch entry point and Python
// binding (`gemm_bind`) in one file.  It includes the shared headers from
// `include/` and nothing else.

#include <hip/hip_runtime.h>
#include <du_mma.h>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>

//: Host-only headers: the device pass needs none of them, which is also what
//: lets tools/gemm_isa.py compile this file without torch.
#ifndef __HIP_DEVICE_COMPILE__
#include "ops.h"
#include "checks.h"
#include "ops/tensor.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#endif

// Dense GEMM `d = a @ b + c` for the DCU: DUMMA + HIP only, torch stays out of
// the device pass.  Layers, outer to inner -- CU tile (block_m x block_n x
// block_k, `stages` SMEM stages deep), thread tile (waves tile the block; a
// lane owns thread_m x thread_n), fragment (m16n16k8 matrix-core tiles), k
// stages (global -> regs -> SMEM -> the other fragment set, one barrier per
// stage).  Edges are predicates, so M, N, K are arbitrary; the addend c folds
// into the accumulator; the epilogue writes d = acc through a 16-row strip on
// edge tiles.



namespace gemm {

namespace native = ::du::dumma;

//: Build-time knobs: PAD/APAD row padding in floats (APAD=2 is the 8 B
//: bank-spread experiment), KT k values per stage (multiple of 8).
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

// Row-major HBM views; int32 indexing (every DPA4 dense shape is < 2^31
// elements, and 64-bit address math was the measured ALU hot spot).  The
// entry point refuses anything that would overflow.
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

// du_load_matrix_sync only understands a leading dimension, so the staged tile
// is plain row-major and the rows are padded (never swizzled).
template <int BlockM, int BlockN, int BlockK, int Stages, int Waves, int ColGroups>
struct Tile {
    static constexpr int block_m = BlockM;
    static constexpr int block_n = BlockN;
    static constexpr int block_k = BlockK;
    static constexpr int stages = Stages;
    static constexpr int steps = BlockK / kKT;  // k8 fragments per stage
    static_assert(stages == 2, "the pipeline is written for two buffers");

    static constexpr int waves = Waves;
    static constexpr int threads = Waves * kWaveSize;
    static constexpr int col_groups = ColGroups;
    static constexpr int cpw = BlockN / ColGroups;
    static constexpr int row_groups = Waves / ColGroups;
    static constexpr int rows_per_wave = BlockM / row_groups;
    static constexpr int row_halves = rows_per_wave / 16;
    static constexpr int groups = cpw / 16;
    static constexpr int fragments = row_halves * groups;

    // What one lane owns: a thread_m x thread_n span of the block,
    // fragments * 4 accumulated outputs, block_k k-values per stage.
    static constexpr int thread_m = row_halves * 16;
    static constexpr int thread_n = groups * 16;
    static constexpr int thread_k = block_k;

    static constexpr int stride_a = block_k + kAPad;
    static constexpr int stride_b = BlockN + kPad;
    static constexpr int stage_a = BlockM * stride_a;
    static constexpr int stage_b = block_k * stride_b;
    static constexpr int strip = 16 * BlockN;
    static constexpr bool strip_reuses_a = stage_a >= strip;

    static constexpr int slots_a = BlockM * block_k;
    static constexpr int slots_b = block_k * BlockN;
    static constexpr int vecs_a = slots_a / 4;
    static constexpr int vecs_b = slots_b / 4;
    static constexpr int regs4_a = (vecs_a + threads - 1) / threads;
    static constexpr int regs4_b = (vecs_b + threads - 1) / threads;
    static constexpr int lds_bytes = (stages * stage_a + stages * stage_b) * 4;

    static_assert(Waves % ColGroups == 0, "the wave grid must tile the width");
    static_assert(row_groups * rows_per_wave == BlockM, "waves must cover the rows");
    static_assert(rows_per_wave % 16 == 0 && cpw % 16 == 0 && BlockN % 16 == 0,
                  "waves own whole 16x16 fragments");
    static_assert(stride_a * 4 % 8 == 0, "A rows stay 8 B aligned for the loader");
    static_assert(stride_b * 4 % 16 == 0, "B rows stay 16 B aligned for the loader");
    static_assert(block_k % kKT == 0, "the k stage must be whole k8 fragments");
    static_assert(slots_a % 4 == 0 && slots_b % 4 == 0 &&
                  stage_a % 4 == 0 && stage_b % 4 == 0,
                  "stages must fill the float4 buffers evenly");
    static_assert(regs4_a * threads >= vecs_a && regs4_b * threads >= vecs_b,
                  "the register split must cover the stages");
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
    walk(G::block_m, G::block_k, G::stride_a, a_stage, g.a, g.a_stride, m0, k0, g.m, g.k, a_aligned,
         regs_a);
    walk(G::block_k, G::block_n, G::stride_b, b_stage, g.b, g.b_stride, k0, n0, g.k, g.n, b_aligned,
         regs_b);
}

//: Store the accumulator strip to HBM as `d = acc`, one thread per element.  The addend
//: lives in the accumulator already, so there is no second read of `c` here.
template <class G>
__device__ __forceinline__ void write_chunk(const DenseGemm& g, const float* stage,
                                            int m0, int col0) {
    // One owning wave's strip: 16 rows x G::cpw columns.  The owner stores its
    // fragments with row stride G::block_n, so the read side matches that layout.
    for (int slot = static_cast<int>(threadIdx.x); slot < 16 * G::cpw;
         slot += G::threads) {
        const int row = slot / G::cpw;
        const int col = slot % G::cpw;
        const int absolute_row = m0 + row;
        const int absolute_col = col0 + col;
        if (absolute_row < g.m && absolute_col < g.n)
            g.d[absolute_row * g.d_stride + absolute_col] =
                stage[row * G::block_n + col];
    }
}

// All tile parameters are gemm's own template parameters; Tile derives the
// rest (strides, fragment counts, stage sizes) from them.
template <int BlockM, int BlockN, int BlockK, int Stages, int Waves, int ColGroups>
__device__ __forceinline__ void gemm(const DenseGemm& g) {
    using G = Tile<BlockM, BlockN, BlockK, Stages, Waves, ColGroups>;
    // k stages: two buffers per operand, one barrier per staged block.
    // global -> regs (one block ahead) -> SMEM -> the other fragment set.
    __shared__ float4 stage_a_buffer[2][G::stage_a / 4];
    __shared__ float4 stage_b_buffer[2][G::stage_b / 4];
    __shared__ float4 strip_buffer[G::strip_reuses_a ? 1 : G::strip / 4];

    const int wave = static_cast<int>(threadIdx.x / kWaveSize);
    const int rg = wave / G::col_groups;
    const int cg = wave % G::col_groups;
    const int wave_col0 = cg * G::cpw;
    const int m0 = blockIdx.y * G::block_m;
    const int n0 = blockIdx.x * G::block_n;
    const int k_total = g.k;
    const int wave_row0 = m0 + rg * G::rows_per_wave;
    //: A wave whose 16 rows all sit past `m` produces nothing: it skips the c load and
    //: the wave-local work below, but still stages and hits every barrier.
    const bool wave_live = wave_row0 < g.m;
    //: The whole tile inside the matrix bounds with a 16 B-aligned result stride: the
    //: result store goes straight from the accumulator to HBM.  An edge or misaligned
    //: tile stores through the bounds-checked strip instead.
    const bool direct = (m0 + G::block_m <= g.m) && (n0 + G::block_n <= g.n) &&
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
    const int n_blocks = static_cast<int>((k_total + G::block_k - 1) / G::block_k);
    const int n_pairs = n_blocks / 2;

    // Prefetch block 1's global reads: the first pair body stages it into
    // buffer 1 behind the first burst.  Invariant entering a pair: set 0 holds
    // staged block 2p, buffer 0 stages it, and regs_a/regs_b hold block 2p+1's
    // global reads.
    if (n_blocks > 1) {
        stage_block<G>(false, g, m0, n0, G::block_k, nullptr, nullptr, regs_a, regs_b,
                       a_aligned, b_aligned);
    }

    for (int pair = 0; pair < n_pairs; ++pair) {
        const int k0 = pair * (2 * G::block_k);
        const int k1 = k0 + G::block_k;
        const int k2 = k1 + G::block_k;
        const bool has1 = k1 < k_total;
        const bool has2 = k2 < k_total;
        const bool has3 = k2 + G::block_k < k_total;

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
            stage_block<G>(false, g, m0, n0, k2 + G::block_k, nullptr, nullptr,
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
                                 static_cast<unsigned>(G::block_n), native::mem_row_major);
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
// Compiled configurations.  Columns: block_m, block_n, block_k, stages,
// waves, col_groups.  The launch picks the first registry row whose rule
// accepts the shape.
using CfgW8   = Tile</*block_m=*/128, /*block_n=*/64,  /*block_k=*/DPA4_DENSE_KT, /*stages=*/2, /*waves=*/8, /*col_groups=*/1>;
using CfgW8G2 = Tile</*block_m=*/128, /*block_n=*/64,  /*block_k=*/DPA4_DENSE_KT, /*stages=*/2, /*waves=*/8, /*col_groups=*/2>;
using CfgW4   = Tile</*block_m=*/128, /*block_n=*/64,  /*block_k=*/DPA4_DENSE_KT, /*stages=*/2, /*waves=*/4, /*col_groups=*/1>;
using CfgW2   = Tile</*block_m=*/128, /*block_n=*/64,  /*block_k=*/DPA4_DENSE_KT, /*stages=*/2, /*waves=*/2, /*col_groups=*/1>;
using Cfg128  = Tile</*block_m=*/128, /*block_n=*/128, /*block_k=*/8,             /*stages=*/2, /*waves=*/8, /*col_groups=*/2>;

__global__ void __launch_bounds__(CfgW8::threads)
dense_kernel_128x64_w8(const DenseGemm g) {
    gemm<CfgW8::block_m, CfgW8::block_n, CfgW8::block_k,
         CfgW8::stages, CfgW8::waves, CfgW8::col_groups>(g);
}

__global__ void __launch_bounds__(CfgW8G2::threads)
dense_kernel_128x64_w8g2(const DenseGemm g) {
    gemm<CfgW8G2::block_m, CfgW8G2::block_n, CfgW8G2::block_k,
         CfgW8G2::stages, CfgW8G2::waves, CfgW8G2::col_groups>(g);
}

__global__ void __launch_bounds__(CfgW4::threads)
dense_kernel_128x64_w4(const DenseGemm g) {
    gemm<CfgW4::block_m, CfgW4::block_n, CfgW4::block_k,
         CfgW4::stages, CfgW4::waves, CfgW4::col_groups>(g);
}

__global__ void __launch_bounds__(CfgW2::threads)
dense_kernel_128x64_w2(const DenseGemm g) {
    gemm<CfgW2::block_m, CfgW2::block_n, CfgW2::block_k,
         CfgW2::stages, CfgW2::waves, CfgW2::col_groups>(g);
}

__global__ void __launch_bounds__(Cfg128::threads)
dense_kernel_128x128_w8(const DenseGemm g) {
    gemm<Cfg128::block_m, Cfg128::block_n, Cfg128::block_k,
         Cfg128::stages, Cfg128::waves, Cfg128::col_groups>(g);
}

// Shape dispatch, calibrated on the preset matrices (gemm.md 2): deep K
// (>= 384) keeps 8 waves -- occupancy repays them over the long k loop;
// shallow K prefers 4 waves at the halved load ratio.  128x128 never beat
// 128x64 on the model shapes; the 2x2 grid measured +4.5% on gfx928 and
// stays -D-gated pending the gfx936 A/B.  No runtime knobs: the A/B levers
// are build-time -D switches.
#ifndef DPA4_DENSE_GRID2
#define DPA4_DENSE_GRID2 0
#endif
#ifndef DPA4_DENSE_TILE128
#define DPA4_DENSE_TILE128 0
#endif
#ifndef DPA4_DENSE_W2
#define DPA4_DENSE_W2 0
#endif

// Grid arithmetic, debug print and kernel pointer all come from the row.
template <class Cfg, void (*KernelFn)(const DenseGemm)>
inline void launch_one(const DenseGemm& g, hipStream_t stream) {
    constexpr int block_m = Cfg::block_m;
    constexpr int block_n = Cfg::block_n;
    const dim3 grid(static_cast<unsigned>((g.n + block_n - 1) / block_n),
                    static_cast<unsigned>((g.m + block_m - 1) / block_m));
#ifdef DEBUG
    {
        hipFuncAttributes attributes{};
        if (hipFuncGetAttributes(&attributes,
                                  reinterpret_cast<const void*>(KernelFn)) ==
            hipSuccess) {
            std::printf(
                "dense gemm: block=%dx%dx%d stages=%d thread=%dx%dx%d waves=%d "
                "grid=%dx2 pad=%d/%d regs=%d lds=%zu B threads=%d grid=(%u,%u)\n",
                Cfg::block_m, Cfg::block_n, Cfg::block_k,
                Cfg::stages, Cfg::thread_m, Cfg::thread_n,
                Cfg::thread_k, Cfg::waves, Cfg::col_groups,
                kAPad, kPad, attributes.numRegs,
                static_cast<size_t>(attributes.sharedSizeBytes),
                Cfg::threads, grid.x, grid.y);
            std::fflush(stdout);
        }
    }
#endif
    hipLaunchKernelGGL(*KernelFn, grid, Cfg::threads, 0, stream, g);
}

// The tile selection map: one row per compiled config, key order = priority.
// The launch walks it and fires the first rule that accepts the shape.
enum class TileId : int { T128 = 0, W2 = 1, W8G2 = 2, W8 = 3, W4 = 4 };

struct TileEntry {
    bool (*accepts)(int k);
    void (*launch)(const DenseGemm& g, hipStream_t stream);
};

inline const std::map<TileId, TileEntry>& tile_map() {
    static const std::map<TileId, TileEntry> map = {
        {TileId::T128,
         {[](int) { return DPA4_DENSE_TILE128 != 0; },
          [](const DenseGemm& g, hipStream_t s) {
              launch_one<Cfg128, &dense_kernel_128x128_w8>(g, s); }}},
        {TileId::W2,
         {[](int) { return DPA4_DENSE_W2 != 0; },
          [](const DenseGemm& g, hipStream_t s) {
              launch_one<CfgW2, &dense_kernel_128x64_w2>(g, s); }}},
        {TileId::W8G2,
         {[](int k) { return k >= 384 && DPA4_DENSE_GRID2 != 0; },
          [](const DenseGemm& g, hipStream_t s) {
              launch_one<CfgW8G2, &dense_kernel_128x64_w8g2>(g, s); }}},
        {TileId::W8,
         {[](int k) { return k >= 384; },
          [](const DenseGemm& g, hipStream_t s) {
              launch_one<CfgW8, &dense_kernel_128x64_w8>(g, s); }}},
        {TileId::W4,
         {[](int k) { return k < 384; },
          [](const DenseGemm& g, hipStream_t s) {
              launch_one<CfgW4, &dense_kernel_128x64_w4>(g, s); }}},
    };
    return map;
}

// The launch function the torch entry point below calls; the debug print is
// compile time (-DDEBUG).
inline void launch(const DenseGemm& g, hipStream_t stream = 0) {
    for (const auto& [id, entry] : tile_map()) {
        if (entry.accepts(g.k)) {
            entry.launch(g, stream);
            return;
        }
    }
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
