// Standalone force + virial assembly: run the kernel on a deterministic degree-`deg`
// graph, verify against a CPU reference, and time the main path.
//
//   ./force_assembly_bench [nodes] [deg] [iterations]

#include "force_assembly.cuh"

#include <hip/hip_runtime.h>

#include <cmath>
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

//: Deterministic degree-`deg` directed graph.  Edge `e = dst * deg + j` runs from source
//: `(dst + 1 + j * 7919) % nodes` to destination `dst`, so the natural order is already
//: destination-grouped.  For each j the source mapping is a permutation of all atoms, so
//: the graph is deg-regular on both endpoints.
void build_graph(int64_t nodes, int64_t deg, std::vector<int64_t>& dst_of,
                 std::vector<int64_t>& src_of, std::vector<int64_t>& dst_offsets,
                 std::vector<int64_t>& src_offsets, std::vector<int64_t>& src_order) {
    const int64_t n_edges = nodes * deg;
    dst_of.assign(n_edges, 0);
    src_of.assign(n_edges, 0);
    for (int64_t e = 0; e < n_edges; ++e) {
        const int64_t dst = e / deg;
        const int64_t j = e % deg;
        dst_of[e] = dst;
        src_of[e] = (dst + 1 + j * 7919) % nodes;
    }

    // Destination offsets: the natural order is destination-grouped by construction.
    dst_offsets.assign(nodes + 1, 0);
    for (int64_t k = 0; k <= nodes; ++k) dst_offsets[k] = k * deg;

    // Source offsets and the source-grouped permutation (counting sort).
    src_offsets.assign(nodes + 1, 0);
    for (int64_t e = 0; e < n_edges; ++e) src_offsets[src_of[e] + 1]++;
    for (int64_t k = 0; k < nodes; ++k) src_offsets[k + 1] += src_offsets[k];

    std::vector<int64_t> cursor(src_offsets.begin(), src_offsets.end() - 1);
    src_order.assign(n_edges, 0);
    for (int64_t e = 0; e < n_edges; ++e) {
        const int64_t s = src_of[e];
        src_order[cursor[s]++] = e;
    }
}

//: CPU reference, straight from the raw edge list (independent of the CSR arrays).
void reference_force(const std::vector<float>& grad_edge,
                     const std::vector<float>& edge_vec,
                     const std::vector<int64_t>& dst_of,
                     const std::vector<int64_t>& src_of, int64_t nodes,
                     std::vector<float>& force, std::vector<float>& virial) {
    const int64_t n_edges = static_cast<int64_t>(dst_of.size());
    std::vector<double> f(nodes * 3, 0.0);
    std::vector<double> w(nodes * 9, 0.0);
    for (int64_t e = 0; e < n_edges; ++e) {
        const int64_t d = dst_of[e];
        const int64_t s = src_of[e];
        for (int r = 0; r < 3; ++r) {
            const double g = grad_edge[e * 3 + r];
            f[d * 3 + r] += g;
            f[s * 3 + r] -= g;
            for (int c = 0; c < 3; ++c)
                w[s * 9 + r * 3 + c] -= g * edge_vec[e * 3 + c];
        }
    }
    for (int64_t k = 0; k < nodes; ++k) {
        for (int r = 0; r < 3; ++r) force[k * 3 + r] = static_cast<float>(f[k * 3 + r]);
        for (int c9 = 0; c9 < 9; ++c9) virial[k * 9 + c9] = static_cast<float>(w[k * 9 + c9]);
    }
}

}  // namespace

int main(int argc, char** argv) {
    int64_t nodes = 3000, deg = 64;
    int iterations = 20;
    if (argc >= 3) {
        nodes = std::strtoll(argv[1], nullptr, 10);
        deg = std::strtoll(argv[2], nullptr, 10);
    }
    if (argc >= 4) iterations = std::atoi(argv[3]);
    if (nodes < 1) nodes = 1;
    if (deg < 1) deg = 1;
    const int64_t n_edges = nodes * deg;

    // Build the CSR graph and the two per-edge payloads.
    std::vector<int64_t> h_dst_of, h_src_of, h_dst_offsets, h_src_offsets, h_src_order;
    build_graph(nodes, deg, h_dst_of, h_src_of, h_dst_offsets, h_src_offsets, h_src_order);
    std::vector<float> h_grad(n_edges * 3), h_vec(n_edges * 3);
    fill_random(h_grad, 1);
    fill_random(h_vec, 2);

    std::vector<float> h_force(nodes * 3), h_virial(nodes * 9);
    std::vector<float> h_force_ref(nodes * 3), h_virial_ref(nodes * 9);

    float *d_grad = nullptr, *d_vec = nullptr, *d_force = nullptr, *d_virial = nullptr;
    int64_t *d_dst_offsets = nullptr, *d_src_offsets = nullptr, *d_src_order = nullptr;
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_grad), h_grad.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_vec), h_vec.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_force), h_force.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_virial), h_virial.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_dst_offsets),
                        h_dst_offsets.size() * sizeof(int64_t)));
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_src_offsets),
                        h_src_offsets.size() * sizeof(int64_t)));
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_src_order),
                        h_src_order.size() * sizeof(int64_t)));
    CHECK_HIP(hipMemcpy(d_grad, h_grad.data(), h_grad.size() * sizeof(float),
                        hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_vec, h_vec.data(), h_vec.size() * sizeof(float),
                        hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_dst_offsets, h_dst_offsets.data(),
                        h_dst_offsets.size() * sizeof(int64_t), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_src_offsets, h_src_offsets.data(),
                        h_src_offsets.size() * sizeof(int64_t), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_src_order, h_src_order.data(),
                        h_src_order.size() * sizeof(int64_t), hipMemcpyHostToDevice));

    std::printf("force_assembly: %lld nodes, %lld edges (%lld per atom)\n",
                static_cast<long long>(nodes), static_cast<long long>(n_edges),
                static_cast<long long>(deg));

    force_assembly::launch_force_assembly(d_grad, d_vec, nullptr, d_src_order,
                                          d_src_offsets, d_dst_offsets, d_force, d_virial,
                                          nodes);
    CHECK_HIP(hipDeviceSynchronize());

    hipEvent_t start = nullptr, stop = nullptr;
    CHECK_HIP(hipEventCreate(&start));
    CHECK_HIP(hipEventCreate(&stop));
    CHECK_HIP(hipEventRecord(start));
    for (int i = 0; i < iterations; ++i)
        force_assembly::launch_force_assembly(d_grad, d_vec, nullptr, d_src_order,
                                              d_src_offsets, d_dst_offsets, d_force,
                                              d_virial, nodes);
    CHECK_HIP(hipEventRecord(stop));
    CHECK_HIP(hipEventSynchronize(stop));
    float ms = 0.0f;
    CHECK_HIP(hipEventElapsedTime(&ms, start, stop));
    const double medges_per_sec =
        static_cast<double>(n_edges) * iterations / (ms * 1000.0);
    std::printf("time: %.4f ms/iter, %.1f M edges/s\n", ms / iterations, medges_per_sec);

    CHECK_HIP(hipMemcpy(h_force.data(), d_force, h_force.size() * sizeof(float),
                        hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(h_virial.data(), d_virial, h_virial.size() * sizeof(float),
                        hipMemcpyDeviceToHost));
    reference_force(h_grad, h_vec, h_dst_of, h_src_of, nodes, h_force_ref, h_virial_ref);

    size_t bad = 0;
    double worst = 0.0;
    auto check = [&](const std::vector<float>& got, const std::vector<float>& ref) {
        for (size_t i = 0; i < got.size(); ++i) {
            const double err = std::fabs(static_cast<double>(got[i]) - ref[i]);
            if (err > worst) worst = err;
            if (err > 1e-4 * (1.0 + std::fabs(static_cast<double>(ref[i])))) ++bad;
        }
    };
    check(h_force, h_force_ref);
    check(h_virial, h_virial_ref);
    const size_t total = h_force.size() + h_virial.size();
    std::printf("verify: worst abs err %.3e, %zu/%zu over tolerance\n", worst, bad, total);
    std::printf(bad == 0 ? "PASS\n" : "FAIL\n");

    CHECK_HIP(hipFree(d_grad));
    CHECK_HIP(hipFree(d_vec));
    CHECK_HIP(hipFree(d_force));
    CHECK_HIP(hipFree(d_virial));
    CHECK_HIP(hipFree(d_dst_offsets));
    CHECK_HIP(hipFree(d_src_offsets));
    CHECK_HIP(hipFree(d_src_order));
    return bad == 0 ? 0 : 1;
}
