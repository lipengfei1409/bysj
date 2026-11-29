// Standalone host for the dense GEMM in gemm.cuh: allocate, run, verify a sample, time.
//
//   ./gemm_bench [m] [n] [k] [iterations]
//
// The default is 512 512 512 and 20 iterations.  A non-tile shape (e.g. `100 100 100`)
// exercises the edge predicate; a tile shape fills the tile and is what the timing is
// meaningful for.

#include "gemm.cuh"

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

//: A cheap deterministic fill, so a run is repeatable without an RNG library.
void fill_random(std::vector<float>& values, unsigned seed) {
    unsigned state = seed * 1664525u + 1013904223u;
    for (float& value : values) {
        state = state * 1664525u + 1013904223u;
        value = static_cast<float>((state >> 8) & 0xFFFFu) / 32768.0f - 1.0f;
    }
}

//: One element of `a @ b`, on the host, row-major.
float dot(const std::vector<float>& a, size_t a_stride, size_t row,
          const std::vector<float>& b, size_t b_stride, size_t col, size_t k) {
    float sum = 0.0f;
    for (size_t t = 0; t < k; ++t) sum += a[row * a_stride + t] * b[t * b_stride + col];
    return sum;
}

}  // namespace

int main(int argc, char** argv) {
    size_t m = 512, n = 512, k = 512;
    int iterations = 20;
    if (argc >= 4) {
        m = std::strtoul(argv[1], nullptr, 10);
        n = std::strtoul(argv[2], nullptr, 10);
        k = std::strtoul(argv[3], nullptr, 10);
    }
    if (argc >= 5) iterations = std::atoi(argv[4]);
    if (m == 0 || n == 0 || k == 0) {
        std::fprintf(stderr, "m, n and k must be non-zero\n");
        return 2;
    }
    constexpr int MT = 128;
    constexpr int NT = 64;
    std::printf("dense GEMM: d(%zux%zu) = a(%zux%zu) @ b(%zux%zu) + c, %d iters\n",
                m, n, m, k, k, n, iterations);

    std::vector<float> h_a(m * k), h_b(k * n), h_c(m * n), h_d(m * n, 0.0f);
    fill_random(h_a, 1);
    fill_random(h_b, 2);
    fill_random(h_c, 3);  //: a non-zero addend exercises the D = A*B + C fold

    float* d_a = nullptr;
    float* d_b = nullptr;
    float* d_c = nullptr;
    float* d_d = nullptr;
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_a), h_a.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_b), h_b.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_c), h_c.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_d), h_d.size() * sizeof(float)));
    CHECK_HIP(hipMemcpy(d_a, h_a.data(), h_a.size() * sizeof(float),
                        hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_b, h_b.data(), h_b.size() * sizeof(float),
                        hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_c, h_c.data(), h_c.size() * sizeof(float),
                        hipMemcpyHostToDevice));

    gemm::DenseGemm g{d_a, k, d_b, n, d_c, n, d_d, n, m, n, k};
    const dim3 grid(static_cast<unsigned>((n + NT - 1) / NT),
                    static_cast<unsigned>((m + MT - 1) / MT));

    // Warm up (also catches a launch that cannot resolve the kernel symbol).
    gemm::dense_kernel_128x64<<<grid, gemm::kThreads>>>(g);
    CHECK_HIP(hipDeviceSynchronize());

    hipEvent_t start = nullptr;
    hipEvent_t stop = nullptr;
    CHECK_HIP(hipEventCreate(&start));
    CHECK_HIP(hipEventCreate(&stop));
    CHECK_HIP(hipEventRecord(start));
    for (int i = 0; i < iterations; ++i)
        gemm::dense_kernel_128x64<<<grid, gemm::kThreads>>>(g);
    CHECK_HIP(hipEventRecord(stop));
    CHECK_HIP(hipEventSynchronize(stop));
    float ms = 0.0f;
    CHECK_HIP(hipEventElapsedTime(&ms, start, stop));
    const double flops = 2.0 * static_cast<double>(m) * n * k * iterations;
    std::printf("time: %.3f ms total, %.4f ms/iter, %.2f TFLOP/s\n", ms,
                ms / iterations, flops / (ms * 1e9));

    CHECK_HIP(hipMemcpy(h_d.data(), d_d, h_d.size() * sizeof(float),
                        hipMemcpyDeviceToHost));

    // Verify a deterministic sample against the host reference.
    const int samples = 64;
    size_t bad = 0;
    double worst = 0.0;
    for (int s = 0; s < samples; ++s) {
        const size_t row = (static_cast<size_t>(s) * 2654435761u) % m;
        const size_t col = (static_cast<size_t>(s) * 40503u) % n;
        const float expected =
            dot(h_a, k, row, h_b, n, col, k) + h_c[row * n + col];
        const double err =
            std::fabs(static_cast<double>(h_d[row * n + col]) - expected);
        if (err > worst) worst = err;
        if (err > 1e-3 * (1.0 + std::fabs(static_cast<double>(expected)))) ++bad;
    }
    std::printf("verify: %d sampled elements, worst abs err %.3e, %zu over tolerance\n",
                samples, worst, bad);
    std::printf(bad == 0 ? "PASS\n" : "FAIL\n");

    CHECK_HIP(hipFree(d_a));
    CHECK_HIP(hipFree(d_b));
    CHECK_HIP(hipFree(d_c));
    CHECK_HIP(hipFree(d_d));
    return bad == 0 ? 0 : 1;
}
