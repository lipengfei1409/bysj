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
// block_k, `stages` SMEM stages deep), thread tile (waves tile the block; a
// lane owns thread_m x thread_n), fragment (m16n16k8 matrix-core tiles), k
// stages (global -> regs -> SMEM -> the other fragment set, one barrier per
// stage).  Edges are predicates, so M, N, K are arbitrary; the addend c folds
// into the accumulator; the epilogue writes d = acc through a 16-row strip on
// edge tiles.



namespace gemm {

namespace native = ::du::dumma;

constexpr int kPad = 4;      //: SMEM row padding in floats
constexpr int kAPad = kPad;  //: A side; 2 is the 8 B bank-spread experiment
constexpr int kKT = 8;       //: m16n16k8: the widest float32 fragment
constexpr int kWaveSize = 64;

// The compiled tiles, identified by block_m x block_n x block_k; stages,
// waves and col_groups are decided in the kTiles table below, not by the
// caller (the binding only takes the block shape).
#define GEMM_TILE_128x64x16 128, 64, 16
#define GEMM_TILE_128x64x32 128, 64, 32
#define GEMM_TILE_64x64x32  64, 64, 32
#define GEMM_TILE_128x128x8 128, 128, 8

//: One row per compiled tile: the block shape comes from the defines above,
//: the rest is this file's internal choice per shape.
struct TileConfig {
    int block_m, block_n, block_k;
    int stages, waves, col_groups;
};
constexpr TileConfig kTiles[] = {
    {GEMM_TILE_128x64x16, 2, 8, 1},  //: the measured default; 28.5 KB LDS, 2 blocks/CU
    {GEMM_TILE_128x64x32, 2, 8, 1},  //: deeper k stage, half the barriers; 54 KB, 1 block/CU
    {GEMM_TILE_64x64x32,  2, 4, 1},  //: the Triton champion shape; 33 KB
    {GEMM_TILE_128x128x8, 2, 8, 2},  //: 4x2 warp grid; 29 KB incl. strip, 2 blocks/CU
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
template <int BLOCK_M, int BLOCK_N, int BLOCK_K, int STAGES, int WAVES, int ColGroups>
struct Tile {
    static constexpr int block_m = BLOCK_M;
    static constexpr int block_n = BLOCK_N;
    static constexpr int block_k = BLOCK_K;
    static constexpr int stages = STAGES;
    static constexpr int steps = BLOCK_K / kKT;  // k8 fragments per stage
    static_assert(stages == 2, "the pipeline is written for two buffers");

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
    static constexpr int strip = 16 * BLOCK_N;
    static constexpr bool strip_reuses_a = stage_a >= strip;

    static constexpr int slots_a = BLOCK_M * block_k;
    static constexpr int slots_b = block_k * BLOCK_N;
    static constexpr int vecs_a = slots_a / 4;
    static constexpr int vecs_b = slots_b / 4;
    static constexpr int regs4_a = (vecs_a + threads - 1) / threads;
    static constexpr int regs4_b = (vecs_b + threads - 1) / threads;
    static constexpr int lds_bytes = (stages * stage_a + stages * stage_b) * 4;
    static_assert(lds_bytes + (strip_reuses_a ? 0 : strip * 4) <= 64 * 1024,
                  "the tile's SMEM stages exceed the 64 KB CU budget");

    static_assert(WAVES % ColGroups == 0, "the wave grid must tile the width");
    static_assert(row_groups * rows_per_wave == BLOCK_M, "waves must cover the rows");
    static_assert(rows_per_wave % 16 == 0 && cpw % 16 == 0 && BLOCK_N % 16 == 0,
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

//: Store the accumulator strip to HBM as `d = acc`, one thread per element.  The addend
//: lives in the accumulator already, so there is no second read of `c` here.
template <class G>
__device__ __forceinline__ void write_chunk(const GemmParams& g, const float* stage,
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
template <Tile tile>
__device__ __forceinline__ void gemm(const GemmParams& g) {
    using G = tile;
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

// The kernel: gemm's tile parameters folded into one launch; grid.z picks the
// batch plane and the pointers step into it before the tile body runs.
template <int BLOCK_M, int BLOCK_N, int BLOCK_K, int STAGES, int WAVES, int ColGroups>
__global__ void __launch_bounds__(WAVES * kWaveSize) launch(const GemmParams g) {
    const int z = static_cast<int>(blockIdx.z);
    const GemmParams s{g.a + z * g.a_step, g.a_stride,
                       g.b + z * g.b_step, g.b_stride,
                       g.c + z * g.c_step, g.c_stride,
                       g.d + z * g.d_step, g.d_stride,
                       g.m, g.n, g.k};
    gemm<BLOCK_M, BLOCK_N, BLOCK_K, STAGES, WAVES, ColGroups>(s);
}

// The per-config wrapper: instantiates the launch kernel with the same
// parameters; grid, debug print and launch all read the derivation.
template <int BLOCK_M, int BLOCK_N, int BLOCK_K, int STAGES, int WAVES, int ColGroups>
void launch_wrapper(const GemmParams& g, hipStream_t stream) {
    using G = Tile<BLOCK_M, BLOCK_N, BLOCK_K, STAGES, WAVES, ColGroups>;

    static constexpr auto kernel = &launch<BLOCK_M, BLOCK_N, BLOCK_K, STAGES, WAVES, ColGroups>;
    const dim3 grid(static_cast<unsigned>((g.n + G::block_n - 1) / G::block_n),
                    static_cast<unsigned>((g.m + G::block_m - 1) / G::block_m),
                    static_cast<unsigned>(g.batch));
#ifdef DEBUG
    {
        hipFuncAttributes attributes{};
        if (hipFuncGetAttributes(&attributes, reinterpret_cast<const void*>(kernel)) ==
            hipSuccess) {
            std::printf(
                "dense gemm: block=%dx%dx%d stages=%d thread=%dx%dx%d waves=%d "
                "grid=%dx2 pad=%d/%d regs=%d lds=%zu B threads=%d grid=(%u,%u,%u)\n",
                G::block_m, G::block_n, G::block_k,
                G::stages, G::thread_m, G::thread_n,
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
    gemm::kTiles[i].block_n, gemm::kTiles[i].block_k, gemm::kTiles[i].stages, \
    gemm::kTiles[i].waves, gemm::kTiles[i].col_groups>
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
