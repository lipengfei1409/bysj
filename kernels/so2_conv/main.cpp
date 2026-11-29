// Standalone SO(2) convolution: fill the per-edge span on the device, verify
// against a CPU reference, and time the kernel.
//
//   ./so2_conv_bench [edges] [dim] [red] [layers] [channels] [n_node] [iterations]
//
// Layouts (row-major):
//   x      (n_node, dim, channels)
//   src    (edges,)  int64 source node of each edge
//   rot    (edges, red, dim)
//   rot_t  (edges, dim, red)   set to the transpose of rot
//   kc     (edges, layers, 2, red, red)  content kernel then gate kernel
//   alpha  (edges,)
//   msg    (edges, dim, channels)

#include "so2_conv.cuh"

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

inline float silu(float z) { return z / (1.0f + std::exp(-z)); }
inline float sigmoid(float g) { return 1.0f / (1.0f + std::exp(-g)); }

//: CPU reference: the same rotate / stack / rotate-back span, one edge-channel
//: at a time, in plain scalar code (no fma, so the two paths are independent).
void reference_conv(const std::vector<float>& x, const std::vector<long>& src,
                    const std::vector<float>& rot, const std::vector<float>& rot_t,
                    const std::vector<float>& kc, const std::vector<float>& alpha,
                    std::vector<float>& out, long edges, int dim, int red, int layers,
                    int channels) {
    for (long e = 0; e < edges; ++e) {
        const long node = src[e];
        for (int c = 0; c < channels; ++c) {
            float xv[ops::so2::kMaxDim];
            for (int d = 0; d < dim; ++d)
                xv[d] = x[node * dim * channels + d * channels + c];

            float xl[ops::so2::kMaxRed];
            for (int r = 0; r < red; ++r) {
                float acc = 0.0f;
                for (int d = 0; d < dim; ++d)
                    acc += rot[(e * red + r) * dim + d] * xv[d];
                xl[r] = acc;
            }

            for (int l = 0; l < layers; ++l) {
                float z[ops::so2::kMaxRed];
                float g[ops::so2::kMaxRed];
                for (int r = 0; r < red; ++r) {
                    float a = 0.0f;
                    float b = 0.0f;
                    for (int s = 0; s < red; ++s) {
                        const float v = xl[s];
                        a += kc[((e * layers + l) * 2 + 0) * red * red + r * red + s] * v;
                        b += kc[((e * layers + l) * 2 + 1) * red * red + r * red + s] * v;
                    }
                    z[r] = a;
                    g[r] = b;
                }
                for (int r = 0; r < red; ++r) xl[r] += silu(z[r]) * sigmoid(g[r]);
            }

            for (int d = 0; d < dim; ++d) {
                float acc = 0.0f;
                for (int r = 0; r < red; ++r)
                    acc += rot_t[(e * dim + d) * red + r] * xl[r];
                out[(e * dim + d) * channels + c] = alpha[e] * acc;
            }
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    long edges = 8192;
    int dim = 4, red = 4, layers = 2, channels = 32;
    long n_node = 256;
    int iterations = 20;
    if (argc >= 2) edges = std::strtoll(argv[1], nullptr, 10);
    if (argc >= 3) dim = std::atoi(argv[2]);
    if (argc >= 4) red = std::atoi(argv[3]);
    if (argc >= 5) layers = std::atoi(argv[4]);
    if (argc >= 6) channels = std::atoi(argv[5]);
    if (argc >= 7) n_node = std::strtoll(argv[6], nullptr, 10);
    if (argc >= 8) iterations = std::atoi(argv[7]);

    std::printf("so2_conv: edges=%lld n_node=%lld dim=%d red=%d layers=%d channels=%d\n",
                static_cast<long long>(edges), static_cast<long long>(n_node), dim, red,
                layers, channels);

    std::vector<float> h_x(n_node * dim * channels);
    std::vector<long> h_src(edges);
    std::vector<float> h_rot(edges * red * dim);
    std::vector<float> h_rot_t(edges * dim * red);
    std::vector<float> h_kc(edges * layers * 2 * red * red);
    std::vector<float> h_alpha(edges);
    std::vector<float> h_msg(edges * dim * channels);
    std::vector<float> h_ref(edges * dim * channels);

    fill_random(h_x, 1);
    fill_random(h_rot, 2);
    fill_random(h_kc, 3);
    fill_random(h_alpha, 4);
    for (long e = 0; e < edges; ++e) h_src[e] = e % n_node;
    // rot_t is the inverse rotation: the transpose of rot.
    for (long e = 0; e < edges; ++e)
        for (int d = 0; d < dim; ++d)
            for (int r = 0; r < red; ++r)
                h_rot_t[(e * dim + d) * red + r] = h_rot[(e * red + r) * dim + d];

    float *d_x = nullptr, *d_rot = nullptr, *d_rot_t = nullptr, *d_kc = nullptr;
    float *d_alpha = nullptr, *d_msg = nullptr;
    long* d_src = nullptr;
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_x), h_x.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_src), h_src.size() * sizeof(long)));
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_rot), h_rot.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_rot_t), h_rot_t.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_kc), h_kc.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_alpha), h_alpha.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_msg), h_msg.size() * sizeof(float)));
    CHECK_HIP(hipMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_src, h_src.data(), h_src.size() * sizeof(long),
                        hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_rot, h_rot.data(), h_rot.size() * sizeof(float),
                        hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_rot_t, h_rot_t.data(), h_rot_t.size() * sizeof(float),
                        hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_kc, h_kc.data(), h_kc.size() * sizeof(float),
                        hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_alpha, h_alpha.data(), h_alpha.size() * sizeof(float),
                        hipMemcpyHostToDevice));

    so2_conv::launch_so2_conv(d_x, d_src, d_rot, d_rot_t, d_kc, d_alpha, d_msg, edges,
                              dim, red, layers, channels);
    CHECK_HIP(hipDeviceSynchronize());

    hipEvent_t start = nullptr, stop = nullptr;
    CHECK_HIP(hipEventCreate(&start));
    CHECK_HIP(hipEventCreate(&stop));
    CHECK_HIP(hipEventRecord(start));
    for (int i = 0; i < iterations; ++i)
        so2_conv::launch_so2_conv(d_x, d_src, d_rot, d_rot_t, d_kc, d_alpha, d_msg, edges,
                                  dim, red, layers, channels);
    CHECK_HIP(hipEventRecord(stop));
    CHECK_HIP(hipEventSynchronize(stop));
    float ms = 0.0f;
    CHECK_HIP(hipEventElapsedTime(&ms, start, stop));
    const double read_bytes =
        (static_cast<double>(n_node) * dim * channels +      // x
         static_cast<double>(edges) * red * dim +            // rot
         static_cast<double>(edges) * dim * red +            // rot_t
         static_cast<double>(edges) * layers * 2 * red * red +  // kc
         static_cast<double>(edges)) *                       // alpha
            sizeof(float) +
        static_cast<double>(edges) * sizeof(long);  // src
    const double write_bytes = static_cast<double>(edges) * dim * channels * sizeof(float);
    const double gb_per_sec = (read_bytes + write_bytes) * iterations / (ms * 1e6);
    const double mega_edges_per_sec =
        static_cast<double>(edges) * iterations * 1000.0 / ms / 1e6;
    std::printf("time: %.4f ms/iter, %.2f MEdges/s, %.1f GB/s\n", ms / iterations,
                mega_edges_per_sec, gb_per_sec);

    CHECK_HIP(hipMemcpy(h_msg.data(), d_msg, h_msg.size() * sizeof(float),
                        hipMemcpyDeviceToHost));
    reference_conv(h_x, h_src, h_rot, h_rot_t, h_kc, h_alpha, h_ref, edges, dim, red,
                   layers, channels);

    size_t bad = 0;
    double worst = 0.0;
    for (size_t i = 0; i < h_msg.size(); ++i) {
        const double err = std::fabs(static_cast<double>(h_msg[i]) - h_ref[i]);
        if (err > worst) worst = err;
        if (err > 1e-4 * (1.0 + std::fabs(static_cast<double>(h_ref[i])))) ++bad;
    }
    std::printf("verify: worst abs err %.3e, %zu/%zu over tolerance\n", worst, bad,
                h_msg.size());
    std::printf(bad == 0 ? "PASS\n" : "FAIL\n");

    CHECK_HIP(hipFree(d_x));
    CHECK_HIP(hipFree(d_src));
    CHECK_HIP(hipFree(d_rot));
    CHECK_HIP(hipFree(d_rot_t));
    CHECK_HIP(hipFree(d_kc));
    CHECK_HIP(hipFree(d_alpha));
    CHECK_HIP(hipFree(d_msg));
    return bad == 0 ? 0 : 1;
}
