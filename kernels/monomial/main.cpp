// Standalone fused quaternion monomial basis: run forward (monomial design @ run
// table) + backward (quaternion cotangent), verify both against CPU references,
// and time each pass.
//
//   ./monomial_bench [edges] [n_mono] [n_runs] [n_mono_d] [iterations]

#include "monomial.cuh"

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

//: Small non-negative exponents (0..3) so the monomials q^e stay in [-1, 1].
void fill_exps(std::vector<signed char>& exps, unsigned seed) {
    unsigned state = seed * 1664525u + 1013904223u;
    for (signed char& e : exps) {
        state = state * 1664525u + 1013904223u;
        e = static_cast<signed char>((state >> 8) & 0x3u);
    }
}

//: CPU reference for the forward pass: runs[e, nw] = sum_m M[e, m] * coeff[nw, m].
float reference_monomial(const float* q, const signed char* exps) {
    float value = 1.0f;
    for (int c = 0; c < 4; ++c) {
        const int e = exps[c];
        const float base = q[c];
        for (int p = 0; p < e; ++p) value *= base;
    }
    return value;
}

void reference_runs(const float* q, const signed char* exps, const float* coeff,
                    float* runs, int64_t edges, int n_mono, int n_runs) {
    for (int64_t e = 0; e < edges; ++e) {
        const float* qe = q + e * 4;
        for (int nw = 0; nw < n_runs; ++nw) {
            const float* row = coeff + static_cast<int64_t>(nw) * n_mono;
            float acc = 0.0f;
            for (int m = 0; m < n_mono; ++m) {
                acc += reference_monomial(qe, exps + m * 4) * row[m];
            }
            runs[e * n_runs + nw] = acc;
        }
    }
}

//: CPU reference for the backward pass:
//:   g_quat[e, i] = sum_m' monomial(qe, dexp[m']) * sum_nw g_runs[e, nw] * dcoeff[nw, i, m'].
void reference_quat_grad(const float* g_runs, const float* q, const signed char* dexp,
                         const float* dcoeff, float* g_quat, int64_t edges, int n_mono_d,
                         int n_runs) {
    for (int64_t e = 0; e < edges; ++e) {
        const float* qe = q + e * 4;
        const float* gr = g_runs + e * n_runs;
        for (int i = 0; i < 4; ++i) {
            float acc = 0.0f;
            for (int m = 0; m < n_mono_d; ++m) {
                float partial = 0.0f;
                for (int nw = 0; nw < n_runs; ++nw) {
                    partial += gr[nw] * dcoeff[static_cast<int64_t>(nw) * 4 * n_mono_d +
                                               i * n_mono_d + m];
                }
                acc += partial * reference_monomial(qe, dexp + m * 4);
            }
            g_quat[e * 4 + i] = acc;
        }
    }
}

//: Count elements over a mixed abs+rel tolerance; return the worst absolute error.
double verify(const std::vector<float>& got, const std::vector<float>& ref, size_t* bad) {
    double worst = 0.0;
    *bad = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double err = std::fabs(static_cast<double>(got[i]) - ref[i]);
        if (err > worst) worst = err;
        if (err > 1e-4 * (1.0 + std::fabs(static_cast<double>(ref[i])))) ++(*bad);
    }
    return worst;
}

}  // namespace

int main(int argc, char** argv) {
    int64_t edges = 1024;
    int n_mono = 16, n_runs = 8, n_mono_d = 16;
    int iterations = 20;
    if (argc >= 2) edges = std::strtoll(argv[1], nullptr, 10);
    if (argc >= 3) n_mono = std::atoi(argv[2]);
    if (argc >= 4) n_runs = std::atoi(argv[3]);
    if (argc >= 5) n_mono_d = std::atoi(argv[4]);
    if (argc >= 6) iterations = std::atoi(argv[5]);

    const size_t q_n = static_cast<size_t>(edges) * 4;
    const size_t runs_n = static_cast<size_t>(edges) * n_runs;
    const size_t coeff_n = static_cast<size_t>(n_runs) * n_mono;
    const size_t dcoeff_n = static_cast<size_t>(n_runs) * 4 * n_mono_d;

    std::vector<float> h_q(q_n), h_coeff(coeff_n), h_g_runs(runs_n), h_dcoeff(dcoeff_n);
    std::vector<signed char> h_exps(static_cast<size_t>(n_mono) * 4);
    std::vector<signed char> h_dexp(static_cast<size_t>(n_mono_d) * 4);
    std::vector<float> h_runs(runs_n), h_runs_ref(runs_n);
    std::vector<float> h_g_quat(q_n), h_g_quat_ref(q_n);
    fill_random(h_q, 1);
    fill_exps(h_exps, 2);
    fill_random(h_coeff, 3);
    fill_random(h_g_runs, 4);
    fill_exps(h_dexp, 5);
    fill_random(h_dcoeff, 6);

    float *d_q = nullptr, *d_coeff = nullptr, *d_g_runs = nullptr, *d_dcoeff = nullptr;
    float *d_runs = nullptr, *d_g_quat = nullptr;
    signed char *d_exps = nullptr, *d_dexp = nullptr;
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_q), h_q.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_exps), h_exps.size() * sizeof(signed char)));
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_coeff), h_coeff.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_g_runs), h_g_runs.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_dexp), h_dexp.size() * sizeof(signed char)));
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_dcoeff), h_dcoeff.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_runs), h_runs.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_g_quat), h_g_quat.size() * sizeof(float)));
    CHECK_HIP(hipMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_exps, h_exps.data(), h_exps.size() * sizeof(signed char),
                        hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_coeff, h_coeff.data(), h_coeff.size() * sizeof(float),
                        hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_g_runs, h_g_runs.data(), h_g_runs.size() * sizeof(float),
                        hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_dexp, h_dexp.data(), h_dexp.size() * sizeof(signed char),
                        hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_dcoeff, h_dcoeff.data(), h_dcoeff.size() * sizeof(float),
                        hipMemcpyHostToDevice));

    monomial::launch_runs(d_q, d_exps, d_coeff, d_runs, edges, n_mono, n_runs);
    monomial::launch_runs_backward(d_g_runs, d_q, d_dexp, d_dcoeff, d_g_quat, edges,
                                   n_mono_d, n_runs);
    CHECK_HIP(hipDeviceSynchronize());

    hipEvent_t start = nullptr, stop = nullptr;
    CHECK_HIP(hipEventCreate(&start));
    CHECK_HIP(hipEventCreate(&stop));

    CHECK_HIP(hipEventRecord(start));
    for (int i = 0; i < iterations; ++i)
        monomial::launch_runs(d_q, d_exps, d_coeff, d_runs, edges, n_mono, n_runs);
    CHECK_HIP(hipEventRecord(stop));
    CHECK_HIP(hipEventSynchronize(stop));
    float ms_fwd = 0.0f;
    CHECK_HIP(hipEventElapsedTime(&ms_fwd, start, stop));

    CHECK_HIP(hipEventRecord(start));
    for (int i = 0; i < iterations; ++i)
        monomial::launch_runs_backward(d_g_runs, d_q, d_dexp, d_dcoeff, d_g_quat, edges,
                                       n_mono_d, n_runs);
    CHECK_HIP(hipEventRecord(stop));
    CHECK_HIP(hipEventSynchronize(stop));
    float ms_bwd = 0.0f;
    CHECK_HIP(hipEventElapsedTime(&ms_bwd, start, stop));

    CHECK_HIP(hipMemcpy(h_runs.data(), d_runs, h_runs.size() * sizeof(float),
                        hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(h_g_quat.data(), d_g_quat, h_g_quat.size() * sizeof(float),
                        hipMemcpyDeviceToHost));

    reference_runs(h_q.data(), h_exps.data(), h_coeff.data(), h_runs_ref.data(), edges,
                   n_mono, n_runs);
    reference_quat_grad(h_g_runs.data(), h_q.data(), h_dexp.data(), h_dcoeff.data(),
                        h_g_quat_ref.data(), edges, n_mono_d, n_runs);

    size_t bad_fwd = 0, bad_bwd = 0;
    const double worst_fwd = verify(h_runs, h_runs_ref, &bad_fwd);
    const double worst_bwd = verify(h_g_quat, h_g_quat_ref, &bad_bwd);

    std::printf("monomial fused basis: E=%lld M=%d NW=%d M'=%d\n",
                static_cast<long long>(edges), n_mono, n_runs, n_mono_d);
    const double ms_per_iter_fwd = ms_fwd / iterations;
    const double ms_per_iter_bwd = ms_bwd / iterations;
    std::printf("forward:  %.4f ms/iter, %.2f MElem/s\n", ms_per_iter_fwd,
                (static_cast<double>(edges) * n_runs) / (ms_per_iter_fwd * 1e-3) / 1e6);
    std::printf("backward: %.4f ms/iter, %.2f MElem/s\n", ms_per_iter_bwd,
                (static_cast<double>(edges) * 4) / (ms_per_iter_bwd * 1e-3) / 1e6);
    std::printf("verify forward:  worst abs err %.3e, %zu/%zu over tolerance\n",
                worst_fwd, bad_fwd, h_runs.size());
    std::printf("verify backward: worst abs err %.3e, %zu/%zu over tolerance\n",
                worst_bwd, bad_bwd, h_g_quat.size());
    std::printf(bad_fwd == 0 && bad_bwd == 0 ? "PASS\n" : "FAIL\n");

    CHECK_HIP(hipFree(d_q));
    CHECK_HIP(hipFree(d_exps));
    CHECK_HIP(hipFree(d_coeff));
    CHECK_HIP(hipFree(d_g_runs));
    CHECK_HIP(hipFree(d_dexp));
    CHECK_HIP(hipFree(d_dcoeff));
    CHECK_HIP(hipFree(d_runs));
    CHECK_HIP(hipFree(d_g_quat));
    return bad_fwd == 0 && bad_bwd == 0 ? 0 : 1;
}
