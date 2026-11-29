// Standalone GIE zonal scatter: run forward + backward, verify both against CPU
// references, and time the forward pass.
//
//   ./gie_bench [n_edges] [n_rows] [n_radial] [channels] [n_nodes] [iterations]

#include "gie.cuh"

#include <hip/hip_runtime.h>

#include <algorithm>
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

//: Deterministic index tensors: dst in [0, n_nodes), radial_slot in [0, n_radial).
void fill_dst(std::vector<int64_t>& dst, int64_t n_nodes) {
    for (size_t e = 0; e < dst.size(); ++e)
        dst[e] = static_cast<int64_t>(e) % n_nodes;
}

void fill_slot(std::vector<int64_t>& slot, int64_t n_radial) {
    for (size_t r = 0; r < slot.size(); ++r)
        slot[r] = static_cast<int64_t>(r) % n_radial;
}

//: CPU reference for the forward pass: scatter zonal*radial into each node's slots,
//   then scale by inv_sqrt_deg.  Row 0 of every node stays zero.
void reference_forward(const std::vector<float>& zonal,
                       const std::vector<float>& radial,
                       const std::vector<int64_t>& dst,
                       const std::vector<int64_t>& radial_slot,
                       const std::vector<float>& inv_sqrt_deg,
                       std::vector<float>& out, int64_t n_edges, int64_t n_rows,
                       int64_t n_radial, int64_t channels, int64_t n_nodes) {
    const int64_t out_rows = n_rows + 1;
    std::fill(out.begin(), out.end(), 0.0f);
    for (int64_t e = 0; e < n_edges; ++e) {
        const int64_t node = dst[e];
        for (int64_t r = 0; r < n_rows; ++r) {
            const int64_t slot = radial_slot[r];
            for (int64_t c = 0; c < channels; ++c)
                out[(node * out_rows + (r + 1)) * channels + c] +=
                    zonal[e * n_rows + r] *
                    radial[(e * n_radial + slot) * channels + c];
        }
    }
    for (int64_t node = 0; node < n_nodes; ++node) {
        const float inv = inv_sqrt_deg[node];
        for (int64_t row = 1; row < out_rows; ++row)
            for (int64_t c = 0; c < channels; ++c)
                out[(node * out_rows + row) * channels + c] *= inv;
    }
}

//: CPU reference for the backward pass (straightforward re-derivation of the chain
//   rule), including the unnormalized destination sum `pre_norm`.
void reference_backward(const std::vector<float>& grad_output,
                        const std::vector<float>& zonal,
                        const std::vector<float>& radial,
                        const std::vector<int64_t>& dst,
                        const std::vector<int64_t>& radial_slot,
                        const std::vector<float>& inv_sqrt_deg,
                        std::vector<float>& grad_zonal,
                        std::vector<float>& grad_radial,
                        std::vector<float>& grad_inverse, int64_t n_edges,
                        int64_t n_rows, int64_t n_radial, int64_t channels,
                        int64_t n_nodes) {
    const int64_t out_rows = n_rows + 1;
    std::vector<float> pre_norm(static_cast<size_t>(n_nodes * out_rows * channels),
                                0.0f);
    for (int64_t e = 0; e < n_edges; ++e) {
        const int64_t node = dst[e];
        for (int64_t r = 0; r < n_rows; ++r) {
            const int64_t slot = radial_slot[r];
            for (int64_t c = 0; c < channels; ++c)
                pre_norm[(node * out_rows + (r + 1)) * channels + c] +=
                    zonal[e * n_rows + r] *
                    radial[(e * n_radial + slot) * channels + c];
        }
    }
    std::fill(grad_zonal.begin(), grad_zonal.end(), 0.0f);
    std::fill(grad_radial.begin(), grad_radial.end(), 0.0f);
    std::fill(grad_inverse.begin(), grad_inverse.end(), 0.0f);
    for (int64_t e = 0; e < n_edges; ++e) {
        const int64_t node = dst[e];
        for (int64_t r = 0; r < n_rows; ++r) {
            const int64_t slot = radial_slot[r];
            for (int64_t c = 0; c < channels; ++c) {
                const float up =
                    grad_output[(node * out_rows + (r + 1)) * channels + c] *
                    inv_sqrt_deg[node];
                grad_zonal[e * n_rows + r] +=
                    up * radial[(e * n_radial + slot) * channels + c];
                grad_radial[(e * n_radial + slot) * channels + c] +=
                    up * zonal[e * n_rows + r];
            }
        }
    }
    for (int64_t node = 0; node < n_nodes; ++node) {
        float s = 0.0f;
        for (int64_t row = 0; row < out_rows; ++row)
            for (int64_t c = 0; c < channels; ++c)
                s += grad_output[(node * out_rows + row) * channels + c] *
                     pre_norm[(node * out_rows + row) * channels + c];
        grad_inverse[node] = s;
    }
}

//: Compare `got` to `ref`; return the number of elements over a 1e-4 relative
//   tolerance and store the worst absolute error.
size_t verify(const std::vector<float>& got, const std::vector<float>& ref,
              const char* name, double* worst_out) {
    double worst = 0.0;
    size_t bad = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double err = std::fabs(static_cast<double>(got[i]) - ref[i]);
        if (err > worst) worst = err;
        if (err > 1e-4 * (1.0 + std::fabs(static_cast<double>(ref[i])))) ++bad;
    }
    std::printf("verify(%s): worst abs err %.3e, %zu/%zu over tolerance\n", name,
                worst, bad, got.size());
    if (worst_out) *worst_out = worst;
    return bad;
}

}  // namespace

int main(int argc, char** argv) {
    int64_t n_edges = 4096, n_rows = 4, n_radial = 8, channels = 32,
            n_nodes = 1024;
    int iterations = 20;
    if (argc >= 6) {
        n_edges = std::strtoll(argv[1], nullptr, 10);
        n_rows = std::strtoll(argv[2], nullptr, 10);
        n_radial = std::strtoll(argv[3], nullptr, 10);
        channels = std::strtoll(argv[4], nullptr, 10);
        n_nodes = std::strtoll(argv[5], nullptr, 10);
    }
    if (argc >= 7) iterations = std::atoi(argv[6]);
    if (n_edges < 1) n_edges = 1;
    if (n_rows < 1) n_rows = 1;
    if (n_radial < 1) n_radial = 1;
    if (channels < 1) channels = 1;
    if (n_nodes < 1) n_nodes = 1;
    const int64_t out_rows = n_rows + 1;

    std::printf("gie zonal scatter: %lld edges x %lld rows, %lld radial, %lld "
                "channels, %lld nodes\n",
                static_cast<long long>(n_edges), static_cast<long long>(n_rows),
                static_cast<long long>(n_radial),
                static_cast<long long>(channels),
                static_cast<long long>(n_nodes));

    // Host buffers.
    std::vector<float> h_zonal(static_cast<size_t>(n_edges * n_rows));
    std::vector<float> h_radial(static_cast<size_t>(n_edges * n_radial * channels));
    std::vector<float> h_inv(static_cast<size_t>(n_nodes));
    std::vector<int64_t> h_dst(static_cast<size_t>(n_edges));
    std::vector<int64_t> h_slot(static_cast<size_t>(n_rows));
    std::vector<float> h_out(static_cast<size_t>(n_nodes * out_rows * channels));
    fill_random(h_zonal, 1);
    fill_random(h_radial, 2);
    fill_random(h_inv, 3);
    for (float& v : h_inv) v = 0.5f + 0.5f * std::fabs(v);  // positive degrees
    fill_dst(h_dst, n_nodes);
    fill_slot(h_slot, n_radial);

    // Device buffers.
    float *d_zonal = nullptr, *d_radial = nullptr, *d_inv = nullptr,
          *d_out = nullptr;
    int64_t *d_dst = nullptr, *d_slot = nullptr;
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_zonal),
                        h_zonal.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_radial),
                        h_radial.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_inv),
                        h_inv.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_dst),
                        h_dst.size() * sizeof(int64_t)));
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_slot),
                        h_slot.size() * sizeof(int64_t)));
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_out),
                        h_out.size() * sizeof(float)));
    CHECK_HIP(hipMemcpy(d_zonal, h_zonal.data(), h_zonal.size() * sizeof(float),
                        hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_radial, h_radial.data(), h_radial.size() * sizeof(float),
                        hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_inv, h_inv.data(), h_inv.size() * sizeof(float),
                        hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_dst, h_dst.data(), h_dst.size() * sizeof(int64_t),
                        hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_slot, h_slot.data(), h_slot.size() * sizeof(int64_t),
                        hipMemcpyHostToDevice));

    // Forward: zero output (atomics), run once, copy back and verify.
    CHECK_HIP(hipMemset(d_out, 0, h_out.size() * sizeof(float)));
    gie::launch_forward(d_zonal, d_radial, d_dst, d_slot, d_inv, d_out, n_edges,
                        n_rows, n_radial, channels, n_nodes);
    CHECK_HIP(hipDeviceSynchronize());
    CHECK_HIP(hipMemcpy(h_out.data(), d_out, h_out.size() * sizeof(float),
                        hipMemcpyDeviceToHost));
    std::vector<float> h_ref(static_cast<size_t>(n_nodes * out_rows * channels));
    reference_forward(h_zonal, h_radial, h_dst, h_slot, h_inv, h_ref, n_edges,
                      n_rows, n_radial, channels, n_nodes);
    double worst = 0.0;
    size_t bad = verify(h_out, h_ref, "forward", &worst);

    // Time the forward scatter (the output accumulates across iterations because of
    // the atomics, but it is not read again).
    hipEvent_t start = nullptr, stop = nullptr;
    CHECK_HIP(hipEventCreate(&start));
    CHECK_HIP(hipEventCreate(&stop));
    CHECK_HIP(hipEventRecord(start));
    for (int i = 0; i < iterations; ++i)
        gie::launch_forward(d_zonal, d_radial, d_dst, d_slot, d_inv, d_out,
                            n_edges, n_rows, n_radial, channels, n_nodes);
    CHECK_HIP(hipEventRecord(stop));
    CHECK_HIP(hipEventSynchronize(stop));
    float ms = 0.0f;
    CHECK_HIP(hipEventElapsedTime(&ms, start, stop));
    const double scatter_elems =
        static_cast<double>(n_edges) * n_rows * channels;
    std::printf("timing: %.4f ms/iter, %.2f Gelem/s (scatter elems)\n",
                ms / iterations,
                scatter_elems * iterations / (ms * 1e-3) / 1e9);

    // Backward: zero the atomic accumulators and pre_norm, run, verify.
    std::vector<float> h_grad_out(static_cast<size_t>(n_nodes * out_rows * channels));
    fill_random(h_grad_out, 4);
    float *d_grad_out = nullptr, *d_grad_zonal = nullptr, *d_grad_radial = nullptr,
          *d_grad_inv = nullptr, *d_pre_norm = nullptr;
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_grad_out),
                        h_grad_out.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_grad_zonal),
                        h_zonal.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_grad_radial),
                        h_radial.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_grad_inv),
                        h_inv.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_pre_norm),
                        h_grad_out.size() * sizeof(float)));
    CHECK_HIP(hipMemcpy(d_grad_out, h_grad_out.data(),
                        h_grad_out.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemset(d_grad_zonal, 0, h_zonal.size() * sizeof(float)));
    CHECK_HIP(hipMemset(d_grad_radial, 0, h_radial.size() * sizeof(float)));
    CHECK_HIP(hipMemset(d_grad_inv, 0, h_inv.size() * sizeof(float)));
    CHECK_HIP(hipMemset(d_pre_norm, 0, h_grad_out.size() * sizeof(float)));
    gie::launch_backward(d_grad_out, d_zonal, d_radial, d_dst, d_slot, d_inv,
                         d_grad_zonal, d_grad_radial, d_grad_inv, d_pre_norm,
                         n_edges, n_rows, n_radial, channels, n_nodes);
    CHECK_HIP(hipDeviceSynchronize());

    std::vector<float> h_grad_zonal(static_cast<size_t>(n_edges * n_rows));
    std::vector<float> h_grad_radial(
        static_cast<size_t>(n_edges * n_radial * channels));
    std::vector<float> h_grad_inv(static_cast<size_t>(n_nodes));
    CHECK_HIP(hipMemcpy(h_grad_zonal.data(), d_grad_zonal,
                        h_grad_zonal.size() * sizeof(float),
                        hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(h_grad_radial.data(), d_grad_radial,
                        h_grad_radial.size() * sizeof(float),
                        hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(h_grad_inv.data(), d_grad_inv,
                        h_grad_inv.size() * sizeof(float), hipMemcpyDeviceToHost));

    std::vector<float> ref_zonal(static_cast<size_t>(n_edges * n_rows));
    std::vector<float> ref_radial(
        static_cast<size_t>(n_edges * n_radial * channels));
    std::vector<float> ref_inv(static_cast<size_t>(n_nodes));
    reference_backward(h_grad_out, h_zonal, h_radial, h_dst, h_slot, h_inv,
                       ref_zonal, ref_radial, ref_inv, n_edges, n_rows, n_radial,
                       channels, n_nodes);
    bad += verify(h_grad_zonal, ref_zonal, "grad_zonal", &worst);
    bad += verify(h_grad_radial, ref_radial, "grad_radial", &worst);
    bad += verify(h_grad_inv, ref_inv, "grad_inv_sqrt_deg", &worst);

    std::printf(bad == 0 ? "PASS\n" : "FAIL\n");

    CHECK_HIP(hipFree(d_zonal));
    CHECK_HIP(hipFree(d_radial));
    CHECK_HIP(hipFree(d_inv));
    CHECK_HIP(hipFree(d_dst));
    CHECK_HIP(hipFree(d_slot));
    CHECK_HIP(hipFree(d_out));
    CHECK_HIP(hipFree(d_grad_out));
    CHECK_HIP(hipFree(d_grad_zonal));
    CHECK_HIP(hipFree(d_grad_radial));
    CHECK_HIP(hipFree(d_grad_inv));
    CHECK_HIP(hipFree(d_pre_norm));
    return bad == 0 ? 0 : 1;
}
