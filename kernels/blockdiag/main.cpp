// Standalone host for the block-diagonal mixing GEMM in blockdiag.cuh: allocate raw
// buffers, run forward + backward, verify both against a plain CPU reference, and time
// the forward pass.
//
//   ./blockdiag_bench [edges] [block0] [block1] [iterations]
//
// Two diagonal blocks (matching the model): block 0 is (block0 x block0) and block 1 is
// (block1 x block1), tiling the activation width so total_rows = block0 + block1.  The
// weight is stored contiguously, block 0 first.  Defaults: 4096 192 64 20.

#include "blockdiag.cuh"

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

//: CPU reference for the forward pass: out[e, off_b + o] = sum_k W_b[o, k] * x[e, off_b + k].
void reference_forward(const std::vector<float>& x, const std::vector<float>& w,
                       const std::vector<int64_t>& offsets, const std::vector<int>& sizes,
                       std::vector<float>& out, int64_t edges, int blocks, int total_rows) {
    int64_t wbase = 0;
    for (int b = 0; b < blocks; ++b) {
        const int size = sizes[b];
        const int off = static_cast<int>(offsets[b]);
        for (int64_t e = 0; e < edges; ++e) {
            for (int o = 0; o < size; ++o) {
                float acc = 0.0f;
                for (int k = 0; k < size; ++k)
                    acc += w[wbase + o * size + k] * x[e * total_rows + off + k];
                out[e * total_rows + off + o] = acc;
            }
        }
        wbase += static_cast<int64_t>(size) * size;
    }
}

//: CPU reference for the backward pass: gx[e, off_b + k] = sum_o W_b[o, k] * gout[e, off_b + o].
void reference_backward(const std::vector<float>& gout, const std::vector<float>& w,
                        const std::vector<int64_t>& offsets, const std::vector<int>& sizes,
                        std::vector<float>& gx, int64_t edges, int blocks, int total_rows) {
    int64_t wbase = 0;
    for (int b = 0; b < blocks; ++b) {
        const int size = sizes[b];
        const int off = static_cast<int>(offsets[b]);
        for (int64_t e = 0; e < edges; ++e) {
            for (int k = 0; k < size; ++k) {
                float acc = 0.0f;
                for (int o = 0; o < size; ++o)
                    acc += w[wbase + o * size + k] * gout[e * total_rows + off + o];
                gx[e * total_rows + off + k] = acc;
            }
        }
        wbase += static_cast<int64_t>(size) * size;
    }
}

}  // namespace

int main(int argc, char** argv) {
    int64_t edges = 4096;
    int b0 = 192, b1 = 64;
    int iterations = 20;
    if (argc >= 4) {
        edges = std::strtoll(argv[1], nullptr, 10);
        b0 = std::atoi(argv[2]);
        b1 = std::atoi(argv[3]);
    }
    if (argc >= 5) iterations = std::atoi(argv[4]);
    if (edges <= 0 || b0 <= 0 || b1 <= 0) {
        std::fprintf(stderr, "edges, block0 and block1 must be positive\n");
        return 2;
    }
    const int blocks = 2;
    const std::vector<int64_t> offsets = {0, static_cast<int64_t>(b0),
                                          static_cast<int64_t>(b0) + b1};
    const std::vector<int> sizes = {b0, b1};
    const int total_rows = b0 + b1;

    std::printf("blockdiag GEMM: %lld edges x %d rows (%d+%d, %d blocks), %d iters\n",
                static_cast<long long>(edges), total_rows, b0, b1, blocks, iterations);

    const int64_t wtotal = static_cast<int64_t>(b0) * b0 + static_cast<int64_t>(b1) * b1;
    std::vector<float> h_x(edges * total_rows);
    std::vector<float> h_w(wtotal);
    std::vector<float> h_out(edges * total_rows, 0.0f);
    std::vector<float> h_gx(edges * total_rows, 0.0f);
    std::vector<float> h_ref(edges * total_rows, 0.0f);
    std::vector<float> h_gref(edges * total_rows, 0.0f);
    fill_random(h_x, 1);
    fill_random(h_w, 2);

    float *d_x = nullptr, *d_w = nullptr, *d_out = nullptr, *d_gx = nullptr;
    float** d_wptr = nullptr;
    int64_t* d_offsets = nullptr;
    int* d_sizes = nullptr;
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_x), h_x.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_w), h_w.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_out), h_out.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_gx), h_gx.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_wptr), blocks * sizeof(float*)));
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_offsets),
                        offsets.size() * sizeof(int64_t)));
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_sizes), sizes.size() * sizeof(int)));

    CHECK_HIP(hipMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float),
                        hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float),
                        hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_offsets, offsets.data(), offsets.size() * sizeof(int64_t),
                        hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_sizes, sizes.data(), sizes.size() * sizeof(int),
                        hipMemcpyHostToDevice));

    //: The per-block weight pointers: one contiguous buffer, sliced at each block.
    std::vector<float*> h_wptr = {d_w, d_w + static_cast<long long>(b0) * b0};
    CHECK_HIP(hipMemcpy(d_wptr, h_wptr.data(), h_wptr.size() * sizeof(float*),
                        hipMemcpyHostToDevice));

    // Warm up (also catches a launch that cannot resolve the kernel symbol).
    blockdiag::launch_forward(d_x, d_wptr, d_offsets, d_sizes, d_out, edges, blocks,
                              total_rows);
    blockdiag::launch_backward(d_out, d_wptr, d_offsets, d_sizes, d_gx, edges, blocks,
                               total_rows);
    CHECK_HIP(hipDeviceSynchronize());

    // Time the forward path.
    hipEvent_t start = nullptr, stop = nullptr;
    CHECK_HIP(hipEventCreate(&start));
    CHECK_HIP(hipEventCreate(&stop));
    CHECK_HIP(hipEventRecord(start));
    for (int i = 0; i < iterations; ++i)
        blockdiag::launch_forward(d_x, d_wptr, d_offsets, d_sizes, d_out, edges, blocks,
                                  total_rows);
    CHECK_HIP(hipEventRecord(stop));
    CHECK_HIP(hipEventSynchronize(stop));
    float ms = 0.0f;
    CHECK_HIP(hipEventElapsedTime(&ms, start, stop));
    const double flops = 2.0 * static_cast<double>(edges) * static_cast<double>(wtotal);
    std::printf("forward : %.4f ms/iter  %.2f GFLOP/s\n", ms / iterations,
                flops / (ms / iterations * 1e6));

    // Copy results back and verify both passes against the CPU references.
    CHECK_HIP(hipMemcpy(h_out.data(), d_out, h_out.size() * sizeof(float),
                        hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(h_gx.data(), d_gx, h_gx.size() * sizeof(float),
                        hipMemcpyDeviceToHost));
    reference_forward(h_x, h_w, offsets, sizes, h_ref, edges, blocks, total_rows);
    reference_backward(h_out, h_w, offsets, sizes, h_gref, edges, blocks, total_rows);

    size_t bad = 0;
    double worst = 0.0;
    for (size_t i = 0; i < h_out.size(); ++i) {
        const double err = std::fabs(static_cast<double>(h_out[i]) - h_ref[i]);
        if (err > worst) worst = err;
        if (err > 1e-4 * (1.0 + std::fabs(static_cast<double>(h_ref[i])))) ++bad;
    }
    for (size_t i = 0; i < h_gx.size(); ++i) {
        const double err = std::fabs(static_cast<double>(h_gx[i]) - h_gref[i]);
        if (err > worst) worst = err;
        if (err > 1e-4 * (1.0 + std::fabs(static_cast<double>(h_gref[i])))) ++bad;
    }
    std::printf("verify: worst abs err %.3e, %zu/%zu over tolerance\n", worst, bad,
                h_out.size() + h_gx.size());
    std::printf(bad == 0 ? "PASS\n" : "FAIL\n");

    CHECK_HIP(hipFree(d_x));
    CHECK_HIP(hipFree(d_w));
    CHECK_HIP(hipFree(d_out));
    CHECK_HIP(hipFree(d_gx));
    CHECK_HIP(hipFree(d_wptr));
    CHECK_HIP(hipFree(d_offsets));
    CHECK_HIP(hipFree(d_sizes));
    return bad == 0 ? 0 : 1;
}
