// A standalone SO(2) convolution for the DCU (gfx928): the device kernel and a
// plain-pointer launch function, with no torch.  The torch binding lives in
// `kernels/kernels.h`.
//
//   msg[e, d, c] = alpha[e] * (R^T[e] @ stack(R[e] @ x[src[e]][:, c]))
//   stack        = layers of  xl += silu(K_l xl) * sigmoid(G_l xl)
//
// Thread mapping: one wave64 per edge, lane of the wave = channel, so every HBM
// access is a full coalesced row (256 B at C = 64) and the whole span stays in
// registers.  A block carries kEdgeWaves edges in flight and strides by that, so
// any edge count is covered.  The per-edge arithmetic is in so2_conv_math.h,
// shared with the torch reference path.
#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>

#include "so2_conv_math.h"

namespace so2_conv {

//: Edges in flight per block: one wave each.
constexpr int kEdgeWaves = 4;

//: One wave64 per edge.
constexpr int kBlockThreads = kEdgeWaves * 64;

//: Host-side pointers the kernel reads, in the layout the conv consumes.
struct So2ConvPack {
    const float* x;      // (n_node, dim, channels) node features
    const long* src;     // (n_edge,) source node of each edge
    const float* rot;    // (n_edge, red, dim) local-frame rotation R
    const float* rot_t;  // (n_edge, dim, red) its transpose R^T
    const float* kc;     // (n_edge, layers, 2, red, red) content then gate
    const float* alpha;  // (n_edge,) envelope / attention weight
    float* msg;          // (n_edge, dim, channels) per-edge message
};

//: Grid for an edge count, clamped so a huge edge array still launches.
__host__ inline unsigned blocks_for(long edges) {
    const long needed = (edges + kEdgeWaves - 1) / kEdgeWaves;
    const long limit = 65535;
    return static_cast<unsigned>(needed < limit ? needed : limit);
}

__global__ void so2_conv_kernel(const So2ConvPack pack, long edges, int dim,
                                int red, int layers, int channels) {
    const int wave = static_cast<int>(threadIdx.x) / 64;
    const int lane = static_cast<int>(threadIdx.x) % 64;
    const int channel = lane;
    const bool active = channel < channels;
    const long stride = static_cast<long>(gridDim.x) * kEdgeWaves;

    for (long edge = static_cast<long>(blockIdx.x) * kEdgeWaves + wave;
         edge < edges; edge += stride) {
        float y[ops::so2::kMaxDim];
        float xl[ops::so2::kMaxRed];
        float envelope = 0.0f;
        if (active) {
            const float* xrow =
                pack.x + static_cast<size_t>(pack.src[edge]) * dim * channels;
            float xv[ops::so2::kMaxDim];
            for (int d = 0; d < dim; ++d)
                xv[d] = xrow[static_cast<size_t>(d) * channels + channel];
            const long rot_n = static_cast<long>(red) * dim;
            const long block = static_cast<long>(red) * red;
            envelope = pack.alpha[edge];
            ops::so2::edge_span(
                xv, pack.rot + static_cast<size_t>(edge) * rot_n,
                pack.rot_t + static_cast<size_t>(edge) * rot_n,
                pack.kc + static_cast<size_t>(edge) * layers * 2 * block, dim,
                red, layers, y, xl);
        }
        // Idle lanes (channels < 64) write nothing, so a narrow focus cannot
        // touch the next edge's message.
        if (active) {
            float* out = pack.msg + static_cast<size_t>(edge) * dim * channels;
            for (int d = 0; d < dim; ++d)
                out[static_cast<size_t>(d) * channels + channel] = envelope * y[d];
        }
    }
}

//: msg[e, d, c] = alpha[e] * (R^T @ stack(R @ x[src[e]][:, c])).
//
// Every valid output slot is written: one lane per channel covers each of the
// `channels` columns, so `msg` needs no pre-zeroing (the torch wrapper's
// `torch::zeros` is just belt-and-suspenders).
inline void launch_so2_conv(const float* x, const long* src, const float* rot,
                            const float* rot_t, const float* kc, const float* alpha,
                            float* msg, long edges, int dim, int red, int layers,
                            int channels, hipStream_t stream = 0) {
    So2ConvPack pack{x, src, rot, rot_t, kc, alpha, msg};
    so2_conv_kernel<<<blocks_for(edges), kBlockThreads, 0, stream>>>(
        pack, edges, dim, red, layers, channels);
}

}  // namespace so2_conv
