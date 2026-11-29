// Standalone edge_combine: allocate raw buffers, launch, verify against a CPU reference,
// and time the fused pass.
//
//   ./edge_combine_bench [edges] [rows] [channels] [iterations]
//
// The default is 128 64 256 and 20 iterations.  `channels` must be a positive multiple of
// four (the kernel walks one float4 per thread).  The term/factor table is fixed and
// covers every broadcast mode: a linear full term, a per-row*per-channel product, a
// three-factor per-edge*row*channel product, and a channel-constant*scalar product.

#include "edge_combine.cuh"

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

//: The number of elements a factor of the given mode owns, given the output shape.
size_t factor_numel(int mode, int64_t edges, int64_t rows, int64_t channels) {
    switch (mode) {
    case edge_combine::kModeFull:        return static_cast<size_t>(edges * rows * channels);
    case edge_combine::kModePerRow:      return static_cast<size_t>(edges * rows);
    case edge_combine::kModePerChannel:  return static_cast<size_t>(edges * channels);
    case edge_combine::kModePerEdge:     return static_cast<size_t>(edges);
    case edge_combine::kModeRowConst:    return static_cast<size_t>(rows);
    case edge_combine::kModeChannelConst: return static_cast<size_t>(channels);
    default:                             return 1;  //: scalar
    }
}

//: The value of one factor at one output element, after its broadcast.
float factor_value(const std::vector<float>& f, int mode, int64_t e, int64_t r, int64_t c,
                   int64_t edges, int64_t rows, int64_t channels) {
    switch (mode) {
    case edge_combine::kModeFull:        return f[(e * rows + r) * channels + c];
    case edge_combine::kModePerRow:      return f[e * rows + r];
    case edge_combine::kModePerChannel:  return f[e * channels + c];
    case edge_combine::kModePerEdge:     return f[e];
    case edge_combine::kModeRowConst:    return f[r];
    case edge_combine::kModeChannelConst: return f[c];
    default:                             return f[0];  //: scalar
    }
}

//: Straightforward CPU reference: per element, sum over terms of coef * product of factors.
void reference(const std::vector<std::vector<float>>& factors,
               const std::vector<int>& modes, const std::vector<float>& coef,
               const std::vector<int>& term_starts, const std::vector<int>& term_counts,
               int64_t edges, int64_t rows, int64_t channels, std::vector<float>& out) {
    const size_t terms = coef.size();
    for (int64_t e = 0; e < edges; ++e) {
        for (int64_t r = 0; r < rows; ++r) {
            for (int64_t c = 0; c < channels; ++c) {
                float acc = 0.0f;
                for (size_t t = 0; t < terms; ++t) {
                    float prod = 1.0f;
                    for (int f = term_starts[t]; f < term_starts[t] + term_counts[t]; ++f)
                        prod *= factor_value(factors[f], modes[f], e, r, c, edges, rows,
                                             channels);
                    acc += coef[t] * prod;
                }
                out[(e * rows + r) * channels + c] = acc;
            }
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    int64_t edges = 128, rows = 64, channels = 256;
    int iterations = 20;
    if (argc >= 4) {
        edges = std::strtoll(argv[1], nullptr, 10);
        rows = std::strtoll(argv[2], nullptr, 10);
        channels = std::strtoll(argv[3], nullptr, 10);
    }
    if (argc >= 5) iterations = std::atoi(argv[4]);
    if (edges <= 0 || rows <= 0 || channels <= 0 || channels % 4 != 0) {
        std::fprintf(stderr, "edges, rows must be > 0 and channels a positive multiple of 4\n");
        return 2;
    }

    //: Fixed table: seven factors, one per broadcast mode; four terms mixing linear and
    //: product terms.  `term_starts`/`term_counts` index into `factors`.
    const std::vector<int> modes = {
        edge_combine::kModeFull, edge_combine::kModePerRow, edge_combine::kModePerChannel,
        edge_combine::kModePerEdge, edge_combine::kModeRowConst,
        edge_combine::kModeChannelConst, edge_combine::kModeScalar};
    const std::vector<int> term_starts = {0, 1, 3, 5};
    const std::vector<int> term_counts = {1, 2, 3, 2};
    const std::vector<float> coef = {1.0f, 0.5f, -1.0f, 2.0f};
    const int num_factors = static_cast<int>(modes.size());
    const int num_terms = static_cast<int>(coef.size());

    std::printf("edge_combine: %lld edges x %lld rows x %lld channels, %d terms, %d factors\n",
                static_cast<long long>(edges), static_cast<long long>(rows),
                static_cast<long long>(channels), num_terms, num_factors);

    std::vector<std::vector<float>> h_factors(num_factors);
    for (int i = 0; i < num_factors; ++i) {
        h_factors[i].resize(factor_numel(modes[i], edges, rows, channels));
        fill_random(h_factors[i], static_cast<unsigned>(i + 1));
    }
    std::vector<float> h_out(static_cast<size_t>(edges * rows * channels));

    std::vector<float*> d_factors(num_factors, nullptr);
    edge_combine::Params params{};
    params.terms = num_terms;
    params.edges = edges;
    params.rows = rows;
    params.channels = channels;
    params.groups = channels / 4;
    for (int i = 0; i < num_factors; ++i) {
        CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_factors[i]),
                            h_factors[i].size() * sizeof(float)));
        CHECK_HIP(hipMemcpy(d_factors[i], h_factors[i].data(),
                            h_factors[i].size() * sizeof(float), hipMemcpyHostToDevice));
        params.ptr[i] = d_factors[i];
        params.mode[i] = modes[i];
    }
    for (int t = 0; t < num_terms; ++t) {
        params.term_start[t] = term_starts[t];
        params.term_count[t] = term_counts[t];
        params.coef[t] = coef[t];
    }
    float* d_out = nullptr;
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_out), h_out.size() * sizeof(float)));

    edge_combine::launch_edge_combine(params, d_out);
    CHECK_HIP(hipDeviceSynchronize());

    hipEvent_t start = nullptr, stop = nullptr;
    CHECK_HIP(hipEventCreate(&start));
    CHECK_HIP(hipEventCreate(&stop));
    CHECK_HIP(hipEventRecord(start));
    for (int i = 0; i < iterations; ++i)
        edge_combine::launch_edge_combine(params, d_out);
    CHECK_HIP(hipEventRecord(stop));
    CHECK_HIP(hipEventSynchronize(stop));
    float ms = 0.0f;
    CHECK_HIP(hipEventElapsedTime(&ms, start, stop));
    double bytes = static_cast<double>(h_out.size()) * sizeof(float);  //: the output write
    for (int i = 0; i < num_factors; ++i)
        bytes += static_cast<double>(h_factors[i].size()) * sizeof(float);  //: factor reads
    std::printf("time: %.4f ms/iter, %.1f GB/s\n", ms / iterations,
                bytes * iterations / (ms * 1e6));

    CHECK_HIP(hipMemcpy(h_out.data(), d_out, h_out.size() * sizeof(float),
                        hipMemcpyDeviceToHost));
    std::vector<float> h_ref(h_out.size());
    reference(h_factors, modes, coef, term_starts, term_counts, edges, rows, channels,
              h_ref);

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

    for (int i = 0; i < num_factors; ++i) CHECK_HIP(hipFree(d_factors[i]));
    CHECK_HIP(hipFree(d_out));
    return bad == 0 ? 0 : 1;
}
