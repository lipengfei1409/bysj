// Standalone destination-segmented reduction: run forward + backward, verify both
// against CPU references, and time the forward pass.
//
//   ./segment_sum_bench [nodes] [channels] [edges] [iterations]
//
// `dst[]` is non-decreasing and `offsets[]` is its exclusive prefix sum (segment n
// owns edges [offsets[n], offsets[n+1]); offsets[nodes] == edges). The timed path
// is the vectorized forward with edge_scale and node_scale present and the natural
// (identity) order; the scalar forward, the no-edge-scale forward and the backward
// are verified on the same CSR.

#include "segment_sum.cuh"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK_HIP(call)                                                       \
    do {                                                                      \
        hipError_t status_ = (call);                                          \
        if (status_ != hipSuccess) {                                          \
            std::fprintf(stderr, "HIP error %s at %s:%d\n",                   \
                         hipGetErrorString(status_), __FILE__, __LINE__);     \
            std::exit(EXIT_FAILURE);                                          \
        }                                                                     \
    } while (0)

namespace {

void fill_random(std::vector<float>& values, unsigned seed) {
    unsigned state = seed * 1664525u + 1013904223u;
    for (float& value : values) {
        state = state * 1664525u + 1013904223u;
        value = static_cast<float>((state >> 8) & 0xFFFFu) / 32768.0f - 1.0f;
    }
}

//: CPU reference for the forward: out[n, c] = node_scale[n] * sum_{dst[e]=n}
//: edge_scale[e] * src[e, c]. Scatter-add over edges (double accumulator, so the
//: reference is essentially exact and order-independent), then apply node_scale.
void reference_forward(const std::vector<int64_t>& dst,
                       const std::vector<float>& src,
                       const std::vector<float>& edge_scale,
                       const std::vector<float>& node_scale,
                       std::vector<float>& out, int64_t nodes, int64_t edges,
                       int64_t channels, bool has_edge_scale, bool has_node_scale) {
    std::vector<double> acc(static_cast<size_t>(nodes) * channels, 0.0);
    for (int64_t e = 0; e < edges; ++e) {
        const double w = has_edge_scale ? static_cast<double>(edge_scale[e]) : 1.0;
        const int64_t base = dst[e] * channels;
        for (int64_t c = 0; c < channels; ++c)
            acc[base + c] += w * static_cast<double>(src[e * channels + c]);
    }
    for (int64_t n = 0; n < nodes; ++n) {
        const double ns = has_node_scale ? static_cast<double>(node_scale[n]) : 1.0;
        for (int64_t c = 0; c < channels; ++c)
            out[n * channels + c] = static_cast<float>(acc[n * channels + c] * ns);
    }
}

//: CPU reference for the src backward: a per-element scale, no summation.
void reference_grad_src(const std::vector<int64_t>& dst,
                        const std::vector<float>& grad_out,
                        const std::vector<float>& edge_scale,
                        const std::vector<float>& node_scale,
                        std::vector<float>& grad_src, int64_t edges, int64_t channels,
                        bool has_edge_scale, bool has_node_scale) {
    for (int64_t e = 0; e < edges; ++e) {
        const int64_t n = dst[e];
        float scale = has_edge_scale ? edge_scale[e] : 1.0f;
        if (has_node_scale) scale *= node_scale[n];
        const int64_t src_base = n * channels, e_base = e * channels;
        for (int64_t c = 0; c < channels; ++c)
            grad_src[e_base + c] = grad_out[src_base + c] * scale;
    }
}

//: CPU reference for the node_scale backward: grad_node_scale[n] = sum_c
//: grad_out[n, c] * (sum_{dst[e]=n} edge_scale[e] * src[e, c]). Double accumulator.
void reference_grad_node_scale(const std::vector<int64_t>& dst,
                               const std::vector<float>& grad_out,
                               const std::vector<float>& src,
                               const std::vector<float>& edge_scale,
                               std::vector<float>& grad_scale, int64_t nodes,
                               int64_t edges, int64_t channels, bool has_edge_scale) {
    std::vector<double> acc(static_cast<size_t>(nodes), 0.0);
    for (int64_t e = 0; e < edges; ++e) {
        const int64_t n = dst[e];
        const double w = has_edge_scale ? static_cast<double>(edge_scale[e]) : 1.0;
        const int64_t src_base = n * channels, e_base = e * channels;
        for (int64_t c = 0; c < channels; ++c)
            acc[n] += static_cast<double>(grad_out[src_base + c]) * w *
                      static_cast<double>(src[e_base + c]);
    }
    for (int64_t n = 0; n < nodes; ++n) grad_scale[n] = static_cast<float>(acc[n]);
}

size_t count_bad(const std::vector<float>& got, const std::vector<float>& ref,
                 double* worst) {
    size_t bad = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double err = std::fabs(static_cast<double>(got[i]) - ref[i]);
        if (err > *worst) *worst = err;
        if (err > 1e-4 * (1.0 + std::fabs(static_cast<double>(ref[i])))) ++bad;
    }
    return bad;
}

struct Check {
    size_t bad;
    double worst;
};

//: Run one forward reduction and verify it (allocates its own buffers so the scalar
//: and no-edge-scale paths can be exercised independently of the timed path).
Check verify_forward(int64_t nodes, int64_t edges, int64_t channels,
                     const std::vector<int64_t>& dst,
                     const std::vector<int64_t>& offsets, bool has_edge_scale,
                     bool has_node_scale, const int64_t* order) {
    std::vector<float> src(edges * channels), edge_scale(edges), node_scale(nodes);
    fill_random(src, 1);
    fill_random(edge_scale, 2);
    fill_random(node_scale, 3);

    float* d_src = nullptr;
    float* d_edge_scale = nullptr;
    float* d_node_scale = nullptr;
    float* d_out = nullptr;
    int64_t* d_offsets = nullptr;
    int64_t* d_order = nullptr;
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_src), src.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_out),
                        static_cast<size_t>(nodes) * channels * sizeof(float)));
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_offsets), offsets.size() * sizeof(int64_t)));
    if (has_edge_scale)
        CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_edge_scale), edge_scale.size() * sizeof(float)));
    if (has_node_scale)
        CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_node_scale), node_scale.size() * sizeof(float)));
    if (order)
        CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_order), static_cast<size_t>(edges) * sizeof(int64_t)));

    CHECK_HIP(hipMemcpy(d_src, src.data(), src.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_offsets, offsets.data(), offsets.size() * sizeof(int64_t), hipMemcpyHostToDevice));
    if (has_edge_scale)
        CHECK_HIP(hipMemcpy(d_edge_scale, edge_scale.data(), edge_scale.size() * sizeof(float), hipMemcpyHostToDevice));
    if (has_node_scale)
        CHECK_HIP(hipMemcpy(d_node_scale, node_scale.data(), node_scale.size() * sizeof(float), hipMemcpyHostToDevice));
    if (order)
        CHECK_HIP(hipMemcpy(d_order, order, static_cast<size_t>(edges) * sizeof(int64_t), hipMemcpyHostToDevice));

    segment_sum::launch_forward(d_src, has_edge_scale ? d_edge_scale : nullptr,
                                d_offsets, d_order, has_node_scale ? d_node_scale : nullptr,
                                d_out, nodes, channels);
    CHECK_HIP(hipDeviceSynchronize());

    std::vector<float> out(nodes * channels), ref(nodes * channels);
    CHECK_HIP(hipMemcpy(out.data(), d_out, out.size() * sizeof(float), hipMemcpyDeviceToHost));
    reference_forward(dst, src, edge_scale, node_scale, ref, nodes, edges, channels,
                      has_edge_scale, has_node_scale);

    Check check{0, 0.0};
    check.bad = count_bad(out, ref, &check.worst);

    CHECK_HIP(hipFree(d_src));
    CHECK_HIP(hipFree(d_out));
    CHECK_HIP(hipFree(d_offsets));
    if (has_edge_scale) CHECK_HIP(hipFree(d_edge_scale));
    if (has_node_scale) CHECK_HIP(hipFree(d_node_scale));
    if (order) CHECK_HIP(hipFree(d_order));
    return check;
}

struct BackwardCheck {
    Check grad_src;
    Check grad_scale;
};

//: Run both backward kernels and verify them against CPU references.
BackwardCheck verify_backward(int64_t nodes, int64_t edges, int64_t channels,
                              const std::vector<int64_t>& dst,
                              const std::vector<int64_t>& offsets, bool has_edge_scale,
                              bool has_node_scale) {
    std::vector<float> src(edges * channels), edge_scale(edges), node_scale(nodes);
    std::vector<float> grad_out(nodes * channels);
    fill_random(src, 1);
    fill_random(edge_scale, 2);
    fill_random(node_scale, 3);
    fill_random(grad_out, 4);

    float *d_src = nullptr, *d_edge_scale = nullptr, *d_node_scale = nullptr;
    float *d_grad_out = nullptr, *d_grad_src = nullptr, *d_grad_scale = nullptr;
    int64_t *d_dst = nullptr, *d_offsets = nullptr;
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_src), src.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_edge_scale), edge_scale.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_node_scale), node_scale.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_grad_out), grad_out.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_grad_src), src.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_grad_scale), node_scale.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_dst), dst.size() * sizeof(int64_t)));
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_offsets), offsets.size() * sizeof(int64_t)));

    CHECK_HIP(hipMemcpy(d_src, src.data(), src.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_edge_scale, edge_scale.data(), edge_scale.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_node_scale, node_scale.data(), node_scale.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_grad_out, grad_out.data(), grad_out.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_dst, dst.data(), dst.size() * sizeof(int64_t), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_offsets, offsets.data(), offsets.size() * sizeof(int64_t), hipMemcpyHostToDevice));

    segment_sum::launch_grad_src(d_grad_out, has_edge_scale ? d_edge_scale : nullptr,
                                 has_node_scale ? d_node_scale : nullptr, d_dst,
                                 d_grad_src, edges, channels);
    segment_sum::launch_grad_node_scale(d_grad_out, d_src, has_edge_scale ? d_edge_scale : nullptr,
                                        d_offsets, nullptr, d_grad_scale, nodes, channels);
    CHECK_HIP(hipDeviceSynchronize());

    std::vector<float> grad_src(edges * channels), grad_scale(nodes);
    CHECK_HIP(hipMemcpy(grad_src.data(), d_grad_src, grad_src.size() * sizeof(float), hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(grad_scale.data(), d_grad_scale, grad_scale.size() * sizeof(float), hipMemcpyDeviceToHost));

    std::vector<float> ref_grad_src(edges * channels), ref_grad_scale(nodes);
    reference_grad_src(dst, grad_out, edge_scale, node_scale, ref_grad_src, edges, channels,
                       has_edge_scale, has_node_scale);
    reference_grad_node_scale(dst, grad_out, src, edge_scale, ref_grad_scale, nodes, edges,
                              channels, has_edge_scale);

    BackwardCheck check{{0, 0.0}, {0, 0.0}};
    check.grad_src.bad = count_bad(grad_src, ref_grad_src, &check.grad_src.worst);
    check.grad_scale.bad = count_bad(grad_scale, ref_grad_scale, &check.grad_scale.worst);

    CHECK_HIP(hipFree(d_src));
    CHECK_HIP(hipFree(d_edge_scale));
    CHECK_HIP(hipFree(d_node_scale));
    CHECK_HIP(hipFree(d_grad_out));
    CHECK_HIP(hipFree(d_grad_src));
    CHECK_HIP(hipFree(d_grad_scale));
    CHECK_HIP(hipFree(d_dst));
    CHECK_HIP(hipFree(d_offsets));
    return check;
}

}  // namespace

int main(int argc, char** argv) {
    int64_t nodes = 1024, channels = 256, edges = 65536;
    int iterations = 20;
    if (argc >= 4) {
        nodes = std::strtoll(argv[1], nullptr, 10);
        channels = std::strtoll(argv[2], nullptr, 10);
        edges = std::strtoll(argv[3], nullptr, 10);
    }
    if (argc >= 5) iterations = std::atoi(argv[4]);

    //: Non-decreasing dst and its exclusive prefix sum; every segment owns at least
    //: one edge when edges >= nodes.
    std::vector<int64_t> h_offsets(nodes + 1);
    for (int64_t n = 0; n <= nodes; ++n) h_offsets[n] = n * edges / nodes;
    std::vector<int64_t> h_dst(edges);
    for (int64_t e = 0; e < edges; ++e) h_dst[e] = e * nodes / edges;
    //: Identity permutation, used to exercise the order != nullptr branch.
    std::vector<int64_t> identity(edges);
    for (int64_t e = 0; e < edges; ++e) identity[e] = e;

    std::printf("segment_sum: %lld nodes x %lld channels x %lld edges\n",
                static_cast<long long>(nodes), static_cast<long long>(channels),
                static_cast<long long>(edges));

    //: Warm-up + time the vectorized forward with edge_scale and node_scale present.
    {
        std::vector<float> src(edges * channels), edge_scale(edges), node_scale(nodes);
        fill_random(src, 1);
        fill_random(edge_scale, 2);
        fill_random(node_scale, 3);

        float *d_src = nullptr, *d_edge_scale = nullptr, *d_node_scale = nullptr, *d_out = nullptr;
        int64_t* d_offsets = nullptr;
        CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_src), src.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_edge_scale), edge_scale.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_node_scale), node_scale.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_out), static_cast<size_t>(nodes) * channels * sizeof(float)));
        CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_offsets), h_offsets.size() * sizeof(int64_t)));
        CHECK_HIP(hipMemcpy(d_src, src.data(), src.size() * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_edge_scale, edge_scale.data(), edge_scale.size() * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_node_scale, node_scale.data(), node_scale.size() * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_offsets, h_offsets.data(), h_offsets.size() * sizeof(int64_t), hipMemcpyHostToDevice));

        segment_sum::launch_forward(d_src, d_edge_scale, d_offsets, nullptr, d_node_scale,
                                    d_out, nodes, channels);
        CHECK_HIP(hipDeviceSynchronize());

        hipEvent_t start = nullptr, stop = nullptr;
        CHECK_HIP(hipEventCreate(&start));
        CHECK_HIP(hipEventCreate(&stop));
        CHECK_HIP(hipEventRecord(start));
        for (int i = 0; i < iterations; ++i)
            segment_sum::launch_forward(d_src, d_edge_scale, d_offsets, nullptr,
                                        d_node_scale, d_out, nodes, channels);
        CHECK_HIP(hipEventRecord(stop));
        CHECK_HIP(hipEventSynchronize(stop));
        float ms = 0.0f;
        CHECK_HIP(hipEventElapsedTime(&ms, start, stop));
        const double bytes = static_cast<double>(edges * channels + edges + nodes * channels) *
                             sizeof(float);
        std::printf("  %.4f ms/iter, %.1f GB/s\n", ms / iterations,
                    bytes * iterations / (ms * 1e6));

        CHECK_HIP(hipEventDestroy(start));
        CHECK_HIP(hipEventDestroy(stop));
        CHECK_HIP(hipFree(d_src));
        CHECK_HIP(hipFree(d_edge_scale));
        CHECK_HIP(hipFree(d_node_scale));
        CHECK_HIP(hipFree(d_out));
        CHECK_HIP(hipFree(d_offsets));
    }

    //: Verify every launch path against CPU references.
    const Check f_vec4 = verify_forward(nodes, edges, channels, h_dst, h_offsets, true, true,
                                        nullptr);
    const Check f_scalar = verify_forward(nodes, edges, channels + 1, h_dst, h_offsets, true,
                                          true, identity.data());
    const Check f_no_scale = verify_forward(nodes, edges, channels, h_dst, h_offsets, false,
                                            true, nullptr);
    const BackwardCheck b = verify_backward(nodes, edges, channels, h_dst, h_offsets, true, true);

    const Check* all[5] = {&f_vec4, &f_scalar, &f_no_scale, &b.grad_src, &b.grad_scale};
    double worst = 0.0;
    size_t bad = 0;
    for (const Check* c : all) {
        if (c->worst > worst) worst = c->worst;
        bad += c->bad;
    }
    const size_t total = static_cast<size_t>(nodes) * channels +         // f_vec4 out
                         static_cast<size_t>(nodes) * (channels + 1) +   // f_scalar out
                         static_cast<size_t>(nodes) * channels +         // f_no_scale out
                         static_cast<size_t>(edges) * channels +         // grad_src
                         static_cast<size_t>(nodes);                     // grad_scale
    std::printf("verify: worst abs err %.3e, %zu/%zu over tolerance\n", worst, bad, total);
    std::printf(bad == 0 ? "PASS\n" : "FAIL\n");
    return bad == 0 ? 0 : 1;
}
