// Standalone slot-axis operators: run slot_pack_scale and slot_reduce, verify each
// against a CPU reference, and time both.
//
//   ./slot_ops_bench [edges] [rows_in] [rows_out] [channels] [iterations]

#include "slot_ops.cuh"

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

//: CPU reference for slot_pack_scale: the last slot row is reserved (-1 -> zero).
void reference_pack(const std::vector<float>& src, const std::vector<int64_t>& slot,
                    const std::vector<float>& scale, std::vector<float>& out,
                    int64_t edges, int64_t rows_in, int64_t rows_out, int64_t channels,
                    bool has_scale) {
    for (int64_t e = 0; e < edges; ++e) {
        for (int64_t r = 0; r < rows_out; ++r) {
            const int64_t sr = slot[r];
            for (int64_t c = 0; c < channels; ++c) {
                const int64_t o = (e * rows_out + r) * channels + c;
                if (sr < 0) {
                    out[o] = 0.0f;
                } else {
                    const float v = src[(e * rows_in + sr) * channels + c];
                    out[o] = has_scale ? v * scale[o] : v;
                }
            }
        }
    }
}

//: CPU reference for slot_reduce: out[e, c] = sum_r weight[e, r] * src[e, r, c].
void reference_reduce(const std::vector<float>& src, const std::vector<float>& weight,
                      std::vector<float>& out, int64_t edges, int64_t rows,
                      int64_t channels, bool has_weight) {
    for (int64_t e = 0; e < edges; ++e) {
        for (int64_t c = 0; c < channels; ++c) {
            float acc = 0.0f;
            for (int64_t r = 0; r < rows; ++r) {
                const float v = src[(e * rows + r) * channels + c];
                acc += has_weight ? weight[e * rows + r] * v : v;
            }
            out[e * channels + c] = acc;
        }
    }
}

size_t check_against(const std::vector<float>& got, const std::vector<float>& ref,
                     double* worst_out) {
    size_t bad = 0;
    double worst = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double err = std::fabs(static_cast<double>(got[i]) - ref[i]);
        if (err > worst) worst = err;
        if (err > 1e-4 * (1.0 + std::fabs(static_cast<double>(ref[i])))) ++bad;
    }
    *worst_out = worst;
    return bad;
}

}  // namespace

int main(int argc, char** argv) {
    int64_t edges = 4096, rows_in = 3, rows_out = 10, channels = 64;
    int iterations = 20;
    if (argc >= 5) {
        edges = std::strtoll(argv[1], nullptr, 10);
        rows_in = std::strtoll(argv[2], nullptr, 10);
        rows_out = std::strtoll(argv[3], nullptr, 10);
        channels = std::strtoll(argv[4], nullptr, 10);
    }
    if (argc >= 6) iterations = std::atoi(argv[5]);
    const bool has_scale = true;
    const bool has_weight = true;

    // slot[r] maps output row r onto an input row; the last row is reserved (-1 -> zero).
    std::vector<int64_t> h_slot(rows_out);
    for (int64_t r = 0; r < rows_out; ++r)
        h_slot[r] = (r == rows_out - 1 || rows_in <= 0) ? -1 : (r % rows_in);

    // slot_pack_scale inputs: (edges, rows_in, channels) -> (edges, rows_out, channels).
    std::vector<float> h_src(edges * rows_in * channels);
    std::vector<float> h_scale(edges * rows_out * channels);
    std::vector<float> h_pack(edges * rows_out * channels);
    std::vector<float> h_pack_ref(edges * rows_out * channels);
    fill_random(h_src, 1);
    fill_random(h_scale, 2);

    // slot_reduce inputs, independent of the pack path for a clear reference.
    std::vector<float> h_src2(edges * rows_out * channels);
    std::vector<float> h_weight(edges * rows_out);
    std::vector<float> h_reduce(edges * channels);
    std::vector<float> h_reduce_ref(edges * channels);
    fill_random(h_src2, 3);
    fill_random(h_weight, 4);

    float *d_src = nullptr, *d_scale = nullptr, *d_pack = nullptr;
    float *d_src2 = nullptr, *d_weight = nullptr, *d_reduce = nullptr;
    int64_t* d_slot = nullptr;
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_src), h_src.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_scale), h_scale.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_pack), h_pack.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_src2), h_src2.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_weight), h_weight.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_reduce), h_reduce.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_slot), h_slot.size() * sizeof(int64_t)));
    CHECK_HIP(hipMemcpy(d_src, h_src.data(), h_src.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_scale, h_scale.data(), h_scale.size() * sizeof(float),
                        hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_src2, h_src2.data(), h_src2.size() * sizeof(float),
                        hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_weight, h_weight.data(), h_weight.size() * sizeof(float),
                        hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_slot, h_slot.data(), h_slot.size() * sizeof(int64_t),
                        hipMemcpyHostToDevice));

    slot_ops::launch_slot_pack_scale(d_src, d_slot, d_scale, d_pack, edges, rows_in,
                                     rows_out, channels);
    slot_ops::launch_slot_reduce(d_src2, d_weight, d_reduce, edges, rows_out, channels);
    CHECK_HIP(hipDeviceSynchronize());

    hipEvent_t start = nullptr, stop = nullptr;
    CHECK_HIP(hipEventCreate(&start));
    CHECK_HIP(hipEventCreate(&stop));

    CHECK_HIP(hipEventRecord(start));
    for (int i = 0; i < iterations; ++i)
        slot_ops::launch_slot_pack_scale(d_src, d_slot, d_scale, d_pack, edges, rows_in,
                                         rows_out, channels);
    CHECK_HIP(hipEventRecord(stop));
    CHECK_HIP(hipEventSynchronize(stop));
    float ms_pack = 0.0f;
    CHECK_HIP(hipEventElapsedTime(&ms_pack, start, stop));

    CHECK_HIP(hipEventRecord(start));
    for (int i = 0; i < iterations; ++i)
        slot_ops::launch_slot_reduce(d_src2, d_weight, d_reduce, edges, rows_out, channels);
    CHECK_HIP(hipEventRecord(stop));
    CHECK_HIP(hipEventSynchronize(stop));
    float ms_reduce = 0.0f;
    CHECK_HIP(hipEventElapsedTime(&ms_reduce, start, stop));

    // Bytes moved per iteration: reads + writes, float32.
    const double bytes_pack =
        4.0 * edges * channels * (rows_in + 2.0 * rows_out);
    const double bytes_reduce =
        4.0 * (edges * rows_out * channels + edges * rows_out + edges * channels);

    std::printf("slot_ops: pack (E=%lld, rows_in=%lld -> rows_out=%lld, C=%lld) + "
                "reduce (E=%lld, rows=%lld, C=%lld)\n",
                static_cast<long long>(edges), static_cast<long long>(rows_in),
                static_cast<long long>(rows_out), static_cast<long long>(channels),
                static_cast<long long>(edges), static_cast<long long>(rows_out),
                static_cast<long long>(channels));
    std::printf("slot_pack_scale: %.4f ms/iter, %.1f GB/s\n", ms_pack / iterations,
                bytes_pack * iterations / (ms_pack * 1e6));
    std::printf("slot_reduce:     %.4f ms/iter, %.1f GB/s\n", ms_reduce / iterations,
                bytes_reduce * iterations / (ms_reduce * 1e6));

    CHECK_HIP(hipMemcpy(h_pack.data(), d_pack, h_pack.size() * sizeof(float),
                        hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(h_reduce.data(), d_reduce, h_reduce.size() * sizeof(float),
                        hipMemcpyDeviceToHost));
    reference_pack(h_src, h_slot, h_scale, h_pack_ref, edges, rows_in, rows_out,
                   channels, has_scale);
    reference_reduce(h_src2, h_weight, h_reduce_ref, edges, rows_out, channels,
                     has_weight);

    double worst_pack = 0.0, worst_reduce = 0.0;
    const size_t bad_pack = check_against(h_pack, h_pack_ref, &worst_pack);
    const size_t bad_reduce = check_against(h_reduce, h_reduce_ref, &worst_reduce);
    std::printf("verify pack:   worst abs err %.3e, %zu/%zu over tolerance\n",
                worst_pack, bad_pack, h_pack.size());
    std::printf("verify reduce: worst abs err %.3e, %zu/%zu over tolerance\n",
                worst_reduce, bad_reduce, h_reduce.size());
    std::printf(bad_pack == 0 && bad_reduce == 0 ? "PASS\n" : "FAIL\n");

    CHECK_HIP(hipFree(d_src));
    CHECK_HIP(hipFree(d_scale));
    CHECK_HIP(hipFree(d_pack));
    CHECK_HIP(hipFree(d_src2));
    CHECK_HIP(hipFree(d_weight));
    CHECK_HIP(hipFree(d_reduce));
    CHECK_HIP(hipFree(d_slot));
    return (bad_pack == 0 && bad_reduce == 0) ? 0 : 1;
}
