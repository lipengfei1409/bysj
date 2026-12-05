// DTK 26.04 DUSHMEM microbenchmark; driven by dushmem_bench.py.
// No PyTorch, DeepMD, or LAMMPS dependency. One MPI process per DCU.
#include <hip/hip_runtime.h>
#include <mpi.h>
#include <dushmem.h>
#include <dushmemx.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

static int rank_id = -1;
static void fail(const std::string& message) {
    std::cerr << "PE " << rank_id << ": " << message << std::endl;
    MPI_Abort(MPI_COMM_WORLD, 1);
    std::abort();
}
#define HIP_CHECK(expr) do { hipError_t e = (expr); if (e != hipSuccess) \
    fail(std::string(#expr) + ": " + hipGetErrorString(e)); } while (0)
#define MPI_CHECK(expr) do { int e = (expr); if (e != MPI_SUCCESS) \
    fail(std::string(#expr) + ": MPI error " + std::to_string(e)); } while (0)

struct Options {
    std::vector<size_t> sizes;
    std::vector<std::string> modes;
    std::string pattern = "pair";
    int iterations = 100, warmup = 10, repeats = 5, window = 1, threads = 256;
};
static std::vector<std::string> split(const std::string& text) {
    std::vector<std::string> parts;
    std::stringstream stream(text);
    for (std::string item; std::getline(stream, item, ',');) parts.push_back(item);
    return parts;
}
static const std::vector<std::string> valid_modes = {
    "device-put", "device-get", "stream-put", "stream-get",
    "device-barrier", "stream-barrier"};
static Options parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; i += 2) {
        if (i + 1 == argc) throw std::runtime_error("missing flag value");
        const std::string key = argv[i], value = argv[i + 1];
        if (key == "--sizes") {
            for (const auto& item : split(value)) o.sizes.push_back(std::stoull(item));
        } else if (key == "--modes") o.modes = split(value);
        else if (key == "--pattern") o.pattern = value;
        else if (key == "--iterations") o.iterations = std::stoi(value);
        else if (key == "--warmup") o.warmup = std::stoi(value);
        else if (key == "--repeats") o.repeats = std::stoi(value);
        else if (key == "--window") o.window = std::stoi(value);
        else if (key == "--threads") o.threads = std::stoi(value);
        else throw std::runtime_error("unknown option: " + key);
    }
    if (o.sizes.empty() || o.modes.empty() || o.iterations < 1 || o.warmup < 0 ||
        o.repeats < 1 || o.window < 1 || o.threads < 1 || o.threads > 1024 ||
        (o.pattern != "pair" && o.pattern != "ring"))
        throw std::runtime_error("invalid benchmark options");
    for (size_t n : o.sizes) if (!n) throw std::runtime_error("size must be positive");
    for (const auto& m : o.modes)
        if (std::find(valid_modes.begin(), valid_modes.end(), m) == valid_modes.end())
            throw std::runtime_error("unknown mode: " + m);
    return o;
}

// One block only: every thread participates in each _block call. The barrier
// completes remote puts and protects the next round from overwriting its slots.
// A window uses disjoint destination slots, not overlapping in-flight writes.
// operation: 0=put, 1=get, 2=barrier only. Inactive pair PE still participates.
__global__ void transfer(unsigned char* dst, unsigned char* src, size_t bytes,
                         int window, int iterations, int peer, bool active,
                         int operation) {
    for (int i = 0; i < iterations; ++i) {
        if (active && operation != 2) {
            for (int w = 0; w < window; ++w) {
                size_t off = static_cast<size_t>(w) * bytes;
                if (operation == 0)
                    dushmemx_putmem_block(dst + off, src + off, bytes, peer);
                else
                    dushmemx_getmem_block(dst + off, src + off, bytes, peer);
            }
        }
        dushmemx_barrier_all_block();
    }
}

static void submit(const std::string& mode, unsigned char* dst, unsigned char* src,
                   size_t bytes, int count, int peer, bool active,
                   const Options& o, hipStream_t stream) {
    int op = mode.find("barrier") != std::string::npos ? 2 :
             (mode.find("get") != std::string::npos ? 1 : 0);
    if (mode.compare(0, 7, "device-") == 0) {
        int window = o.window;
        void* args[] = {&dst, &src, &bytes, &window, &count, &peer, &active, &op};
        // Manual section 4.2.1: kernels containing synchronization MUST use
        // collective launch, rather than an ordinary <<<...>>> launch.
        int rc = dushmemx_collective_launch(reinterpret_cast<const void*>(transfer),
                     dim3(1), dim3(o.threads), args, 0, stream);
        if (rc) fail("dushmemx_collective_launch returned " + std::to_string(rc));
    } else {
        for (int i = 0; i < count; ++i) {
            if (active && op != 2) {
                for (int w = 0; w < o.window; ++w) {
                    size_t off = static_cast<size_t>(w) * bytes;
                    if (op == 0)
                        dushmemx_putmem_on_stream(dst + off, src + off, bytes, peer, stream);
                    else
                        dushmemx_getmem_on_stream(dst + off, src + off, bytes, peer, stream);
                }
            }
            dushmemx_barrier_all_on_stream(stream);
        }
    }
    HIP_CHECK(hipGetLastError());
}

// A nonzero, rank/epoch/position-dependent pattern distinguishes stale data,
// wrong senders and truncated transfers. Validate ALL bytes, outside timing.
static unsigned char payload(int owner, size_t offset, int epoch) {
    return static_cast<unsigned char>(1 +
        ((static_cast<size_t>(owner) * 53 + offset * 17 + offset / 251 + epoch * 31) % 251));
}
static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return (v[(v.size() - 1) / 2] + v[v.size() / 2]) / 2;
}
static std::string json_string(const std::string& s) {
    std::ostringstream out;
    out << '"';
    for (unsigned char c : s) {
        if (c == '"' || c == '\\') out << '\\' << c;
        else if (c < 32) out << "\\u" << std::hex << std::setw(4) << std::setfill('0') << int(c);
        else out << c;
    }
    out << '"';
    return out.str();
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    MPI_CHECK(MPI_Comm_rank(MPI_COMM_WORLD, &rank_id));
    try {
        Options o = parse(argc, argv);
        int npes;
        MPI_CHECK(MPI_Comm_size(MPI_COMM_WORLD, &npes));
        if (npes < 2 || (o.pattern == "pair" && npes != 2))
            fail("pair requires exactly 2 PEs; ring requires at least 2 PEs");
        MPI_Comm local;
        MPI_CHECK(MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank_id,
                                      MPI_INFO_NULL, &local));
        int local_rank, local_size, devices;
        MPI_CHECK(MPI_Comm_rank(local, &local_rank));
        MPI_CHECK(MPI_Comm_size(local, &local_size));
        HIP_CHECK(hipGetDeviceCount(&devices));
        if (devices < 1 || (devices != 1 && local_size > devices))
            fail("not enough visible DCUs; use one local PE per DCU");
        // Support scheduler per-rank masks as well as one common visibility mask.
        int device = devices == 1 ? 0 : local_rank;
        HIP_CHECK(hipSetDevice(device));
        char bus[64] = {};
        HIP_CHECK(hipDeviceGetPCIBusId(bus, sizeof(bus), device));
        std::vector<char> buses(static_cast<size_t>(local_size) * sizeof(bus));
        MPI_CHECK(MPI_Allgather(bus, sizeof(bus), MPI_CHAR, buses.data(), sizeof(bus), MPI_CHAR, local));
        for (int p = 0; p < local_size; ++p)
            for (int q = p + 1; q < local_size; ++q)
                if (!std::strcmp(buses.data() + p * sizeof(bus), buses.data() + q * sizeof(bus)))
                    fail("two local PEs selected the same DCU PCI bus; fix rank/device masks");
        hipDeviceProp_t props;
        HIP_CHECK(hipGetDeviceProperties(&props, device));
        if (o.threads > props.maxThreadsPerBlock) fail("--threads exceeds device limit");
        bool uses_device = std::any_of(o.modes.begin(), o.modes.end(),
            [](const std::string& m) { return m.compare(0, 7, "device-") == 0; });
        if (uses_device) {
            int supported = 0;
            HIP_CHECK(hipDeviceGetAttribute(&supported, hipDeviceAttributeCooperativeLaunch, device));
            if (!supported) fail("device does not support cooperative launch");
        }
        char host[MPI_MAX_PROCESSOR_NAME] = {};
        int host_len;
        MPI_CHECK(MPI_Get_processor_name(host, &host_len));
        // Initialize the attribute struct before supplying the MPI communicator.
#ifdef DUSHMEMX_INIT_ATTR_INITIALIZER
        dushmemx_init_attr_t attr = DUSHMEMX_INIT_ATTR_INITIALIZER;
#else
        dushmemx_init_attr_t attr = {};
#endif
        MPI_Comm world = MPI_COMM_WORLD;
        attr.mpi_comm = &world;
        int rc = dushmemx_init_attr(DUSHMEMX_INIT_WITH_MPI_COMM, &attr);
        if (rc) fail("DUSHMEM initialization returned " + std::to_string(rc));
        if (dushmem_my_pe() != rank_id || dushmem_n_pes() != npes)
            fail("DUSHMEM PE order does not match supplied MPI communicator");
        if (uses_device) {
            int grid_size = 0, count = 0, peer = 0, op = 2;
            unsigned char* buffer = nullptr;
            size_t bytes = 0;
            bool active = false;
            void* query_args[] = {&buffer, &buffer, &bytes, &o.window, &count, &peer, &active, &op};
            rc = dushmemx_collective_launch_query_gridsize(
                reinterpret_cast<const void*>(transfer), dim3(o.threads), query_args, 0, &grid_size);
            if (rc || grid_size < 1) fail("device kernel cannot occupy one cooperative block");
        }
        for (int p = 0; p < npes; ++p) {
            if (rank_id == p) {
                std::cout << "DUSHMEM_DEVICE {\"rank\":" << rank_id
                    << ",\"local_rank\":" << local_rank << ",\"host\":" << json_string(host)
                    << ",\"device\":" << device << ",\"pci_bus\":" << json_string(bus)
                    << ",\"name\":" << json_string(props.name)
                    << ",\"arch\":" << json_string(props.gcnArchName) << "}" << std::endl;
            }
            MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));
        }
        size_t max_bytes = *std::max_element(o.sizes.begin(), o.sizes.end());
        if (max_bytes > std::numeric_limits<size_t>::max() / o.window)
            fail("allocation size overflow");
        size_t allocation = max_bytes * o.window;
        auto* src = static_cast<unsigned char*>(dushmem_malloc(allocation));
        auto* dst = static_cast<unsigned char*>(dushmem_malloc(allocation));
        if (!src || !dst) fail("symmetric allocation failed; increase DUSHMEM_SYMMETRIC_SIZE");
        hipStream_t stream;
        HIP_CHECK(hipStreamCreate(&stream));
        hipEvent_t start, stop;
        HIP_CHECK(hipEventCreate(&start));
        HIP_CHECK(hipEventCreate(&stop));
        int epoch = 0;
        for (const auto& mode : o.modes) {
            bool barrier = mode.find("barrier") != std::string::npos;
            bool get = mode.find("get") != std::string::npos;
            bool active = o.pattern == "ring" || rank_id == 0;
            int peer = o.pattern == "pair" ? 1 :
                       (get ? (rank_id + npes - 1) % npes : (rank_id + 1) % npes);
            std::vector<size_t> sizes = barrier ? std::vector<size_t>{0} : o.sizes;
            for (size_t bytes : sizes) {
                size_t n = bytes * o.window;
                ++epoch;
                std::vector<unsigned char> host_src(n), host_dst(n);
                for (size_t j = 0; j < n; ++j) host_src[j] = payload(rank_id, j, epoch);
                if (n) {
                    HIP_CHECK(hipMemcpy(src, host_src.data(), n, hipMemcpyHostToDevice));
                    HIP_CHECK(hipMemset(dst, 0, n));
                }
                // Ensure every remote source has been initialized before GET.
                HIP_CHECK(hipDeviceSynchronize());
                dushmem_barrier_all();
                auto validate = [&]() {
                    if (!n) return;
                    HIP_CHECK(hipMemcpy(host_dst.data(), dst, n, hipMemcpyDeviceToHost));
                    bool receiver = o.pattern == "ring" || rank_id == (get ? 0 : 1);
                    int owner = o.pattern == "pair" ? (get ? 1 : 0) : (rank_id + npes - 1) % npes;
                    for (size_t j = 0; j < n; ++j) {
                        unsigned char expected = receiver ? payload(owner, j, epoch) : 0;
                        if (host_dst[j] != expected)
                            fail(mode + " correctness failure at byte " + std::to_string(j));
                    }
                };
                // Always run a correctness preflight, even with --warmup 0.
                submit(mode, dst, src, bytes, 1, peer, active, o, stream);
                HIP_CHECK(hipStreamSynchronize(stream));
                validate();
                MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));
                if (o.warmup) {
                    submit(mode, dst, src, bytes, o.warmup, peer, active, o, stream);
                    HIP_CHECK(hipStreamSynchronize(stream));
                }
                std::vector<double> gpu_us, wall_us;
                for (int r = 0; r < o.repeats; ++r) {
                    if (n) HIP_CHECK(hipMemset(dst, 0, n));
                    HIP_CHECK(hipDeviceSynchronize());
                    MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));
                    auto t0 = std::chrono::steady_clock::now();
                    HIP_CHECK(hipEventRecord(start, stream));
                    submit(mode, dst, src, bytes, o.iterations, peer, active, o, stream);
                    HIP_CHECK(hipEventRecord(stop, stream));
                    HIP_CHECK(hipEventSynchronize(stop));
                    auto t1 = std::chrono::steady_clock::now();
                    float ms;
                    HIP_CHECK(hipEventElapsedTime(&ms, start, stop));
                    double sample[] = {ms * 1000.0 / o.iterations,
                        std::chrono::duration<double, std::micro>(t1 - t0).count() / o.iterations};
                    double worst[2];
                    MPI_CHECK(MPI_Allreduce(sample, worst, 2, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD));
                    validate();
                    if (!(worst[0] > 0) || !std::isfinite(worst[0]) ||
                        !(worst[1] > 0) || !std::isfinite(worst[1])) fail("invalid timer result");
                    gpu_us.push_back(worst[0]); wall_us.push_back(worst[1]);
                }
                if (rank_id == 0) {
                    double round_us = median(gpu_us), wall = median(wall_us);
                    int messages = barrier ? 0 : o.window;
                    int senders = barrier ? 0 : (o.pattern == "pair" ? 1 : npes);
                    double gbps = barrier ? 0 : bytes * static_cast<double>(messages) / round_us / 1000.0;
                    std::cout << std::setprecision(10)
                        << "DUSHMEM_RESULT {\"mode\":" << json_string(mode)
                        << ",\"pattern\":" << json_string(o.pattern) << ",\"npes\":" << npes
                        << ",\"bytes\":" << bytes << ",\"window\":" << o.window
                        << ",\"iterations\":" << o.iterations << ",\"repeats\":" << o.repeats
                        << ",\"round_us\":" << round_us << ",\"wall_round_us\":" << wall
                        << ",\"amortized_message_us\":";
                    if (barrier) std::cout << "null"; else std::cout << round_us / messages;
                    std::cout << ",\"per_sender_GBps\":" << gbps
                        << ",\"aggregate_GBps\":" << gbps * senders
                        << ",\"samples_round_us\":[";
                    for (size_t r = 0; r < gpu_us.size(); ++r)
                        std::cout << (r ? "," : "") << gpu_us[r];
                    std::cout << "],\"samples_wall_round_us\":[";
                    for (size_t r = 0; r < wall_us.size(); ++r)
                        std::cout << (r ? "," : "") << wall_us[r];
                    std::cout << "],\"correct\":true}" << std::endl;
                }
            }
        }
        dushmem_barrier_all();
        HIP_CHECK(hipEventDestroy(start));
        HIP_CHECK(hipEventDestroy(stop));
        HIP_CHECK(hipStreamDestroy(stream));
        dushmem_free(dst);
        dushmem_free(src);
        dushmem_finalize();
        MPI_CHECK(MPI_Comm_free(&local));
        MPI_Finalize();
        return 0;
    } catch (const std::exception& e) { fail(e.what()); }
}
