// Standalone destination-segmented softmax: run forward + backward, verify both
// against CPU references, and time the forward pass.
//
//   ./segment_softmax_bench [nodes] [channels] [edges] [iterations]
//
// offsets[] is an exclusive prefix sum over edges (offsets[nodes] == edges), so
// segment n owns edges [offsets[n], offsets[n+1]). The harness runs with a null
// logit present (the kHasNull=true path) and order == nullptr (identity).

#include "segment_softmax.cuh"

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

//: CPU reference for the forward pass: per segment per channel, m = max of the
//: effective logits (and the null logit), then alpha = exp(l - m) / sum(exp).
void reference_forward(const std::vector<float>& logit,
                       const std::vector<float>& env,
                       const std::vector<int64_t>& offsets,
                       const std::vector<float>& null_logit,
                       std::vector<float>& alpha,
                       std::vector<float>& null_alpha,
                       int64_t nodes, int64_t channels) {
    for (int64_t n = 0; n < nodes; ++n) {
        const int64_t begin = offsets[n], end = offsets[n + 1];
        for (int64_t c = 0; c < channels; ++c) {
            float peak = -INFINITY;
            for (int64_t e = begin; e < end; ++e) {
                if (env[e] > 0.0f)
                    peak = fmaxf(peak, logit[e * channels + c] + 2.0f * logf(env[e]));
            }
            const float null_value = null_logit[n * channels + c];
            peak = fmaxf(peak, null_value);

            if (peak == -INFINITY) {
                for (int64_t e = begin; e < end; ++e) alpha[e * channels + c] = 0.0f;
                null_alpha[n * channels + c] = 0.0f;
                continue;
            }

            float total = 0.0f;
            for (int64_t e = begin; e < end; ++e) {
                if (env[e] > 0.0f)
                    total += expf(logit[e * channels + c] + 2.0f * logf(env[e]) - peak);
            }
            const float null_weight = expf(null_value - peak);
            total += null_weight;
            const float inverse = 1.0f / total;

            for (int64_t e = begin; e < end; ++e) {
                if (env[e] > 0.0f)
                    alpha[e * channels + c] =
                        expf(logit[e * channels + c] + 2.0f * logf(env[e]) - peak) *
                        inverse;
                else
                    alpha[e * channels + c] = 0.0f;
            }
            null_alpha[n * channels + c] = null_weight * inverse;
        }
    }
}

//: CPU reference for the logit/null backward: grad = alpha * (grad_alpha - S).
void reference_backward_logit(const std::vector<float>& alpha,
                              const std::vector<float>& null_alpha,
                              const std::vector<float>& grad_alpha,
                              const std::vector<float>& grad_null_alpha,
                              const std::vector<int64_t>& offsets,
                              std::vector<float>& grad_logit,
                              std::vector<float>& grad_null_logit,
                              int64_t nodes, int64_t channels) {
    for (int64_t n = 0; n < nodes; ++n) {
        const int64_t begin = offsets[n], end = offsets[n + 1];
        for (int64_t c = 0; c < channels; ++c) {
            float s = 0.0f;
            for (int64_t e = begin; e < end; ++e)
                s += alpha[e * channels + c] * grad_alpha[e * channels + c];
            s += null_alpha[n * channels + c] * grad_null_alpha[n * channels + c];
            for (int64_t e = begin; e < end; ++e) {
                const int64_t i = e * channels + c;
                grad_logit[i] = alpha[i] * (grad_alpha[i] - s);
            }
            grad_null_logit[n * channels + c] =
                null_alpha[n * channels + c] * (grad_null_alpha[n * channels + c] - s);
        }
    }
}

//: CPU reference for the env backward: fold the channel sum, scale by 2 / env.
void reference_backward_env(const std::vector<float>& grad_logit,
                            const std::vector<float>& env,
                            std::vector<float>& grad_env,
                            int64_t edges, int64_t channels) {
    for (int64_t e = 0; e < edges; ++e) {
        float sum = 0.0f;
        for (int64_t c = 0; c < channels; ++c)
            sum += grad_logit[e * channels + c];
        grad_env[e] = env[e] > 0.0f ? sum * 2.0f / env[e] : 0.0f;
    }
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

}  // namespace

int main(int argc, char** argv) {
    int64_t nodes = 64, channels = 256, edges = 1024;
    int iterations = 20;
    if (argc >= 4) {
        nodes = std::strtoll(argv[1], nullptr, 10);
        channels = std::strtoll(argv[2], nullptr, 10);
        edges = std::strtoll(argv[3], nullptr, 10);
    }
    if (argc >= 5) iterations = std::atoi(argv[4]);

    //: Exclusive prefix sum; every segment owns at least one edge when edges >= nodes.
    std::vector<int64_t> h_offsets(nodes + 1);
    for (int64_t n = 0; n <= nodes; ++n) h_offsets[n] = n * edges / nodes;

    std::vector<float> h_logit(edges * channels), h_env(edges);
    std::vector<float> h_null_logit(nodes * channels), h_null_alpha(nodes * channels);
    std::vector<float> h_alpha(edges * channels), h_grad_alpha(edges * channels);
    std::vector<float> h_grad_null_alpha(nodes * channels);
    std::vector<float> h_grad_logit(edges * channels), h_grad_null_logit(nodes * channels);
    std::vector<float> h_grad_env(edges);
    std::vector<float> h_ref_alpha(edges * channels), h_ref_null_alpha(nodes * channels);
    std::vector<float> h_ref_grad_logit(edges * channels), h_ref_grad_null_logit(nodes * channels);
    std::vector<float> h_ref_grad_env(edges);

    fill_random(h_logit, 1);
    fill_random(h_null_logit, 2);
    fill_random(h_grad_alpha, 3);
    fill_random(h_grad_null_alpha, 4);
    //: Envelope bounded away from zero so 2 / env stays tame; 20% of edges excluded.
    fill_random(h_env, 5);
    for (size_t e = 0; e < h_env.size(); ++e) {
        if (e % 5 == 0)
            h_env[e] = -1.0f;
        else
            h_env[e] = 0.25f + 0.875f * (h_env[e] + 1.0f);  // [0.25, 2.0)
    }

    float *d_logit = nullptr, *d_env = nullptr, *d_offsets = nullptr;
    float *d_null_logit = nullptr, *d_alpha = nullptr, *d_null_alpha = nullptr;
    float *d_grad_alpha = nullptr, *d_grad_null_alpha = nullptr;
    float *d_grad_logit = nullptr, *d_grad_null_logit = nullptr, *d_grad_env = nullptr;
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_logit), h_logit.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_env), h_env.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_offsets), h_offsets.size() * sizeof(int64_t)));
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_null_logit), h_null_logit.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_alpha), h_alpha.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_null_alpha), h_null_alpha.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_grad_alpha), h_grad_alpha.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_grad_null_alpha), h_grad_null_alpha.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_grad_logit), h_grad_logit.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_grad_null_logit), h_grad_null_logit.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_grad_env), h_grad_env.size() * sizeof(float)));

    CHECK_HIP(hipMemcpy(d_logit, h_logit.data(), h_logit.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_env, h_env.data(), h_env.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_offsets, h_offsets.data(), h_offsets.size() * sizeof(int64_t), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_null_logit, h_null_logit.data(), h_null_logit.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_grad_alpha, h_grad_alpha.data(), h_grad_alpha.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_grad_null_alpha, h_grad_null_alpha.data(), h_grad_null_alpha.size() * sizeof(float), hipMemcpyHostToDevice));

    //: Warm-up forward, then time it.
    segment_softmax::launch_forward(d_logit, d_env, d_offsets, nullptr, d_null_logit,
                                    d_alpha, d_null_alpha, nodes, channels);
    CHECK_HIP(hipDeviceSynchronize());

    hipEvent_t start = nullptr, stop = nullptr;
    CHECK_HIP(hipEventCreate(&start));
    CHECK_HIP(hipEventCreate(&stop));
    CHECK_HIP(hipEventRecord(start));
    for (int i = 0; i < iterations; ++i)
        segment_softmax::launch_forward(d_logit, d_env, d_offsets, nullptr, d_null_logit,
                                        d_alpha, d_null_alpha, nodes, channels);
    CHECK_HIP(hipEventRecord(stop));
    CHECK_HIP(hipEventSynchronize(stop));
    float ms = 0.0f;
    CHECK_HIP(hipEventElapsedTime(&ms, start, stop));
    const double bytes = static_cast<double>(2 * edges * channels + edges + 2 * nodes * channels) *
                         sizeof(float);
    std::printf("segment_softmax: %lld nodes x %lld channels x %lld edges, %.4f ms/iter, %.1f GB/s\n",
                static_cast<long long>(nodes), static_cast<long long>(channels),
                static_cast<long long>(edges), ms / iterations,
                bytes * iterations / (ms * 1e6));

    //: Backward (logit + env).
    segment_softmax::launch_backward_logit(d_alpha, d_null_alpha, d_grad_alpha,
                                           d_grad_null_alpha, d_offsets, nullptr,
                                           d_grad_logit, d_grad_null_logit, nodes, channels);
    segment_softmax::launch_backward_env(d_grad_logit, d_env, d_grad_env, edges, channels);
    CHECK_HIP(hipDeviceSynchronize());

    //: Copy results back.
    CHECK_HIP(hipMemcpy(h_alpha.data(), d_alpha, h_alpha.size() * sizeof(float), hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(h_null_alpha.data(), d_null_alpha, h_null_alpha.size() * sizeof(float), hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(h_grad_logit.data(), d_grad_logit, h_grad_logit.size() * sizeof(float), hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(h_grad_null_logit.data(), d_grad_null_logit, h_grad_null_logit.size() * sizeof(float), hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(h_grad_env.data(), d_grad_env, h_grad_env.size() * sizeof(float), hipMemcpyDeviceToHost));

    //: CPU references and verification.
    reference_forward(h_logit, h_env, h_offsets, h_null_logit, h_ref_alpha,
                      h_ref_null_alpha, nodes, channels);
    reference_backward_logit(h_alpha, h_null_alpha, h_grad_alpha, h_grad_null_alpha,
                             h_offsets, h_ref_grad_logit, h_ref_grad_null_logit, nodes,
                             channels);
    reference_backward_env(h_ref_grad_logit, h_env, h_ref_grad_env, edges, channels);

    double worst = 0.0;
    size_t bad = 0;
    bad += count_bad(h_alpha, h_ref_alpha, &worst);
    bad += count_bad(h_null_alpha, h_ref_null_alpha, &worst);
    bad += count_bad(h_grad_logit, h_ref_grad_logit, &worst);
    bad += count_bad(h_grad_null_logit, h_ref_grad_null_logit, &worst);
    bad += count_bad(h_grad_env, h_ref_grad_env, &worst);
    const size_t total = h_alpha.size() + h_null_alpha.size() + h_grad_logit.size() +
                         h_grad_null_logit.size() + h_grad_env.size();
    std::printf("verify: worst abs err %.3e, %zu/%zu over tolerance\n", worst, bad, total);
    std::printf(bad == 0 ? "PASS\n" : "FAIL\n");

    CHECK_HIP(hipFree(d_logit));
    CHECK_HIP(hipFree(d_env));
    CHECK_HIP(hipFree(d_offsets));
    CHECK_HIP(hipFree(d_null_logit));
    CHECK_HIP(hipFree(d_alpha));
    CHECK_HIP(hipFree(d_null_alpha));
    CHECK_HIP(hipFree(d_grad_alpha));
    CHECK_HIP(hipFree(d_grad_null_alpha));
    CHECK_HIP(hipFree(d_grad_logit));
    CHECK_HIP(hipFree(d_grad_null_logit));
    CHECK_HIP(hipFree(d_grad_env));
    return bad == 0 ? 0 : 1;
}
