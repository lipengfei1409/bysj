// Standalone host for the dense GEMM in gemm.cuh: allocate, run, verify against
// rocBLAS, and time both.
//
//   ./gemm_bench [m] [n] [k] [iterations]
//
// The default is 512 512 512 and 20 iterations.  A non-tile shape (e.g. `100 100 100`)
// exercises the edge predicate; a tile shape fills the tile and is what the timing is
// meaningful for.  rocBLAS computes the same `d = a @ b + c`, so the two are compared
// element-for-element and raced for TFLOP/s.

#include "gemm.cuh"

#include <hip/hip_runtime.h>
#include <rocblas.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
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

#define CHECK_ROCBLAS(call)                                                   \
    do {                                                                      \
        rocblas_status status_ = (call);                                      \
        if (status_ != rocblas_status_success) {                              \
            std::fprintf(stderr, "rocBLAS error %d at %s:%d\n",               \
                         static_cast<int>(status_), __FILE__, __LINE__);      \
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

//: rocBLAS `c = a @ b + c` for row-major A[M,K], B[K,N], C[M,N], by reinterpreting the
//: storage as the column-major transposes and computing C^T = B^T @ A^T.
void rocblas_gemm(rocblas_handle handle, size_t m, size_t n, size_t k, const float* a,
                  const float* b, float* c) {
    const float alpha = 1.0f;
    const float beta = 1.0f;
    const rocblas_int mm = static_cast<rocblas_int>(m);
    const rocblas_int nn = static_cast<rocblas_int>(n);
    const rocblas_int kk = static_cast<rocblas_int>(k);
    CHECK_ROCBLAS(rocblas_sgemm(handle, rocblas_operation_none, rocblas_operation_none,
                                nn, mm, kk, &alpha, b, nn, a, kk, &beta, c, nn));
}

//: Time one launch path over `iterations` calls; returns milliseconds per call.
float time_calls(const std::function<void()>& call, int iterations) {
    hipEvent_t start = nullptr;
    hipEvent_t stop = nullptr;
    CHECK_HIP(hipEventCreate(&start));
    CHECK_HIP(hipEventCreate(&stop));
    CHECK_HIP(hipEventRecord(start));
    for (int i = 0; i < iterations; ++i) call();
    CHECK_HIP(hipEventRecord(stop));
    CHECK_HIP(hipEventSynchronize(stop));
    float ms = 0.0f;
    CHECK_HIP(hipEventElapsedTime(&ms, start, stop));
    CHECK_HIP(hipEventDestroy(start));
    CHECK_HIP(hipEventDestroy(stop));
    return ms / iterations;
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
    std::printf("dense GEMM: d(%zux%zu) = a(%zux%zu) @ b(%zux%zu) + c, %d iters\n",
                m, n, m, k, k, n, iterations);

    std::vector<float> h_a(m * k), h_b(k * n), h_c(m * n);
    std::vector<float> h_d(m * n, 0.0f), h_ref(m * n, 0.0f);
    fill_random(h_a, 1);
    fill_random(h_b, 2);
    fill_random(h_c, 3);  //: a non-zero addend exercises the D = A*B + C fold

    float* d_a = nullptr;
    float* d_b = nullptr;
    float* d_c = nullptr;
    float* d_d = nullptr;
    float* d_ref = nullptr;
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_a), h_a.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_b), h_b.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_c), h_c.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_d), h_d.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_ref), h_ref.size() * sizeof(float)));
    CHECK_HIP(hipMemcpy(d_a, h_a.data(), h_a.size() * sizeof(float),
                        hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_b, h_b.data(), h_b.size() * sizeof(float),
                        hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_c, h_c.data(), h_c.size() * sizeof(float),
                        hipMemcpyHostToDevice));
    //: rocBLAS computes c = a@b + c in place, so its output starts from the addend.
    CHECK_HIP(hipMemcpy(d_ref, d_c, h_c.size() * sizeof(float),
                        hipMemcpyDeviceToDevice));

    rocblas_handle handle = nullptr;
    CHECK_ROCBLAS(rocblas_create_handle(&handle));

    gemm::DenseGemm g{d_a, k, d_b, n, d_c, n, d_d, n, m, n, k};

    // Warm up (also catches a launch that cannot resolve the kernel symbol).
    gemm::launch(g);
    rocblas_gemm(handle, m, n, k, d_a, d_b, d_ref);
    CHECK_HIP(hipDeviceSynchronize());

    const double flops = 2.0 * static_cast<double>(m) * n * k;
    const float dense_ms = time_calls([&] { gemm::launch(g); }, iterations);
    const float rocblas_ms =
        time_calls([&] { rocblas_gemm(handle, m, n, k, d_a, d_b, d_ref); }, iterations);
    std::printf("dense   : %9.4f ms/iter  %8.2f TFLOP/s\n", dense_ms,
                flops / (dense_ms * 1e9));
    std::printf("rocBLAS : %9.4f ms/iter  %8.2f TFLOP/s  (dense/rocBLAS = %.3fx)\n",
                rocblas_ms, flops / (rocblas_ms * 1e9), dense_ms / rocblas_ms);

    // Compare the dense output against rocBLAS, element for element.
    CHECK_HIP(hipMemcpy(h_d.data(), d_d, h_d.size() * sizeof(float),
                        hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(h_ref.data(), d_ref, h_ref.size() * sizeof(float),
                        hipMemcpyDeviceToHost));
    size_t bad = 0;
    double worst = 0.0;
    for (size_t i = 0; i < h_d.size(); ++i) {
        const double err = std::fabs(static_cast<double>(h_d[i]) - h_ref[i]);
        if (err > worst) worst = err;
        if (err > 1e-3 * (1.0 + std::fabs(static_cast<double>(h_ref[i])))) ++bad;
    }
    std::printf("verify  : %zu elements, worst abs err %.3e, %zu over tolerance\n",
                h_d.size(), worst, bad);
    std::printf(bad == 0 ? "PASS\n" : "FAIL\n");

    CHECK_ROCBLAS(rocblas_destroy_handle(handle));
    CHECK_HIP(hipFree(d_a));
    CHECK_HIP(hipFree(d_b));
    CHECK_HIP(hipFree(d_c));
    CHECK_HIP(hipFree(d_d));
    CHECK_HIP(hipFree(d_ref));
    return bad == 0 ? 0 : 1;
}
