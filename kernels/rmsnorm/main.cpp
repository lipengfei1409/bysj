// Standalone RMSNorm: run forward + backward, verify forward against a CPU reference,
// and time the forward pass.
//
//   ./rmsnorm_bench [rows] [width] [iterations]

#include "rmsnorm.cuh"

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

//: CPU reference for the forward pass.
void reference_forward(const std::vector<float>& x, const std::vector<float>& scale,
                       std::vector<float>& out, int64_t rows, int64_t width, float eps) {
    for (int64_t r = 0; r < rows; ++r) {
        float sum = 0.0f;
        for (int64_t c = 0; c < width; ++c) sum += x[r * width + c] * x[r * width + c];
        const float inv = 1.0f / std::sqrt(sum / width + eps);
        for (int64_t c = 0; c < width; ++c)
            out[r * width + c] = x[r * width + c] * inv * scale[c];
    }
}

}  // namespace

int main(int argc, char** argv) {
    int64_t rows = 4096, width = 1024;
    int iterations = 20;
    if (argc >= 3) {
        rows = std::strtoll(argv[1], nullptr, 10);
        width = std::strtoll(argv[2], nullptr, 10);
    }
    if (argc >= 4) iterations = std::atoi(argv[3]);
    const float eps = 1e-5f;
    const bool has_scale = true;

    std::vector<float> h_x(rows * width), h_scale(width), h_out(rows * width);
    std::vector<float> h_inv(rows), h_ref(rows * width);
    fill_random(h_x, 1);
    fill_random(h_scale, 2);

    float *d_x = nullptr, *d_scale = nullptr, *d_out = nullptr, *d_inv = nullptr;
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_x), h_x.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_scale), h_scale.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_out), h_out.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_inv), h_inv.size() * sizeof(float)));
    CHECK_HIP(hipMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_scale, h_scale.data(), h_scale.size() * sizeof(float),
                        hipMemcpyHostToDevice));

    rmsnorm::launch_forward(d_x, d_scale, d_out, d_inv, rows, width, eps, has_scale);
    CHECK_HIP(hipDeviceSynchronize());

    hipEvent_t start = nullptr, stop = nullptr;
    CHECK_HIP(hipEventCreate(&start));
    CHECK_HIP(hipEventCreate(&stop));
    CHECK_HIP(hipEventRecord(start));
    for (int i = 0; i < iterations; ++i)
        rmsnorm::launch_forward(d_x, d_scale, d_out, d_inv, rows, width, eps, has_scale);
    CHECK_HIP(hipEventRecord(stop));
    CHECK_HIP(hipEventSynchronize(stop));
    float ms = 0.0f;
    CHECK_HIP(hipEventElapsedTime(&ms, start, stop));
    const double bytes = (rows * width + width) * sizeof(float) * 2.0;
    std::printf("rmsnorm: %lld rows x %lld width, %.4f ms/iter, %.1f GB/s\n",
                static_cast<long long>(rows), static_cast<long long>(width),
                ms / iterations, bytes * iterations / (ms * 1e6));

    CHECK_HIP(hipMemcpy(h_out.data(), d_out, h_out.size() * sizeof(float),
                        hipMemcpyDeviceToHost));
    reference_forward(h_x, h_scale, h_ref, rows, width, eps);

    size_t bad = 0;
    double worst = 0.0;
    for (size_t i = 0; i < h_out.size(); ++i) {
        const double err = std::fabs(static_cast<double>(h_out[i]) - h_ref[i]);
        if (err > worst) worst = err;
        if (err > 1e-4 * (1.0 + std::fabs(static_cast<double>(h_ref[i])))) ++bad;
    }
    std::printf("verify: worst abs err %.3e, %zu/%zu over tolerance\n", worst, bad,
                h_out.size());
    std::printf(bad == 0 ? "PASS\n" : "FAIL\n");

    CHECK_HIP(hipFree(d_x));
    CHECK_HIP(hipFree(d_scale));
    CHECK_HIP(hipFree(d_out));
    CHECK_HIP(hipFree(d_inv));
    return bad == 0 ? 0 : 1;
}
