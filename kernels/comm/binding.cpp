// Python binding carrier for the kernels/comm interface: this TU compiles into
// the shared library that kernels/comm/comm.py loads (dushmem_bench.py builds
// it with the fixed DCU flag set). Every transfer goes through kernels/comm/api.h
// -- comm::send_block / comm::recv_block from a kernel, comm::send_on_stream /
// comm::recv_on_stream from the host -- so the benchmark exercises the operator
// interface instead of the C API directly. Barrier launches keep the C calls:
// collectives are outside comm.h's put/get scope (include/dushmem owns them).
//
// Deliberately NOT named comm.cpp: setup.py discovers kernels/<name>/<name>.cpp
// and compiles it into the torch extension, where the DUSHMEM headers and
// libraries are not on the include/link path. This TU is built only by the
// benchmark driver (and its stub tests).
//
// No benchmark repetitions, timers, correctness fixtures, or reporting here.
#include <hip/hip_runtime.h>
#include <mpi.h>
#include <dushmem.h>
#include <dushmemx.h>

#include "api.h"

#include <cstring>
#include <exception>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
std::string last_error, device_name, arch_name, pci_bus;
const char* fallback_error = nullptr;
hipStream_t stream;
int selected_device = -1, block_threads = 256;
bool initialized = false;

int report_error(const char* text) noexcept {
    try { last_error = text; fallback_error = nullptr; }
    catch (...) { fallback_error = "DUSHMEM interface error (cannot allocate error description)"; }
    return 1;
}
template<class F> int checked(F&& fn) noexcept {
    try { fn(); last_error.clear(); fallback_error = nullptr; return 0; }
    catch (const std::exception& e) { return report_error(e.what()); }
    catch (...) { return report_error("unknown DUSHMEM interface error"); }
}
void hip_check(hipError_t code) {
    if (code != hipSuccess) throw std::runtime_error(hipGetErrorString(code));
}
void mpi_check(int code) {
    if (code != MPI_SUCCESS) throw std::runtime_error("MPI error " + std::to_string(code));
}
void require_init() {
    if (!initialized) throw std::runtime_error("DUSHMEM is not initialized");
}
// One communication operation per launch; Python controls the message window.
__global__ void put_kernel(void* dst, const void* src, size_t bytes, int peer) {
    comm::send_block(dst, src, bytes, peer);
}
__global__ void get_kernel(void* dst, const void* src, size_t bytes, int peer) {
    comm::recv_block(dst, src, bytes, peer);
}
// Grid-parallel transfers (--blocks > 1): one launch puts `blocks` blocks on
// the device together and each moves one slice, testing whether concurrent
// putmem_block/getmem_block calls overlap (multiple CUs copying at once).
__global__ void put_blocks_kernel(void* dst, const void* src, size_t bytes, int peer, size_t slice) {
    size_t offset = static_cast<size_t>(blockIdx.x) * slice;
    if (offset >= bytes) return;
    size_t length = bytes - offset < slice ? bytes - offset : slice;
    comm::send_block(static_cast<char*>(dst) + offset, static_cast<const char*>(src) + offset,
                     length, peer);
}
__global__ void get_blocks_kernel(void* dst, const void* src, size_t bytes, int peer, size_t slice) {
    size_t offset = static_cast<size_t>(blockIdx.x) * slice;
    if (offset >= bytes) return;
    size_t length = bytes - offset < slice ? bytes - offset : slice;
    comm::recv_block(static_cast<char*>(dst) + offset, static_cast<const char*>(src) + offset,
                     length, peer);
}
__global__ void barrier_kernel() { dushmemx_barrier_all_block(); }
}

extern "C" {
const char* ds_error() { return fallback_error ? fallback_error : last_error.c_str(); }
const char* ds_name() { return device_name.c_str(); }
const char* ds_arch() { return arch_name.c_str(); }
const char* ds_bus() { return pci_bus.c_str(); }
int ds_device() { return selected_device; }

int ds_init(int local_rank, int local_size, int threads, int need_device_barrier) {
    return checked([&] {
        int mpi_ready = 0, count = 0;
        mpi_check(MPI_Initialized(&mpi_ready));
        if (!mpi_ready || initialized) throw std::runtime_error("initialize MPI first; DUSHMEM init once");
        hip_check(hipGetDeviceCount(&count));
        if (count < 1 || (count > 1 && count < local_size))
            throw std::runtime_error("not enough visible DCUs for one PE per DCU");
        selected_device = count == 1 ? 0 : local_rank;
        hip_check(hipSetDevice(selected_device));
        char bus[64] = {};
        hip_check(hipDeviceGetPCIBusId(bus, sizeof(bus), selected_device));
        pci_bus = bus;
        MPI_Comm local;
        mpi_check(MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, local_rank,
                                     MPI_INFO_NULL, &local));
        std::vector<char> buses(static_cast<size_t>(local_size) * sizeof(bus));
        mpi_check(MPI_Allgather(bus, sizeof(bus), MPI_CHAR, buses.data(), sizeof(bus), MPI_CHAR, local));
        mpi_check(MPI_Comm_free(&local));
        for (int p = 0; p < local_size; ++p)
            for (int q = p + 1; q < local_size; ++q)
                if (!std::strcmp(buses.data() + p * sizeof(bus), buses.data() + q * sizeof(bus)))
                    throw std::runtime_error("local PEs selected the same DCU; fix device masks");
        hipDeviceProp_t properties;
        hip_check(hipGetDeviceProperties(&properties, selected_device));
        if (threads < 1 || threads > properties.maxThreadsPerBlock)
            throw std::runtime_error("invalid device block size");
        block_threads = threads;
        device_name = properties.name;
        arch_name = properties.gcnArchName;
        if (need_device_barrier) {
            int supported = 0;
            hip_check(hipDeviceGetAttribute(&supported, hipDeviceAttributeCooperativeLaunch, selected_device));
            if (!supported) throw std::runtime_error("cooperative launch is unavailable");
        }
#ifdef DUSHMEMX_INIT_ATTR_INITIALIZER
        dushmemx_init_attr_t attr = DUSHMEMX_INIT_ATTR_INITIALIZER;
#else
        dushmemx_init_attr_t attr = {};
#endif
        MPI_Comm world = MPI_COMM_WORLD;
        attr.mpi_comm = &world;
        int rc = dushmemx_init_attr(DUSHMEMX_INIT_WITH_MPI_COMM, &attr);
        if (rc) throw std::runtime_error("DUSHMEM init failed: " + std::to_string(rc));
        int rank, size;
        mpi_check(MPI_Comm_rank(world, &rank));
        mpi_check(MPI_Comm_size(world, &size));
        if (dushmem_my_pe() != rank || dushmem_n_pes() != size)
            throw std::runtime_error("DUSHMEM and MPI rank order differ");
        if (need_device_barrier) {
            int grid = 0;
            rc = dushmemx_collective_launch_query_gridsize(
                reinterpret_cast<const void*>(barrier_kernel), dim3(block_threads), nullptr, 0, &grid);
            if (rc || grid < 1) throw std::runtime_error("cannot launch one cooperative barrier block");
        }
        hip_check(hipStreamCreate(&stream));
        initialized = true;
    });
}
int ds_alloc(size_t bytes, void** out) {
    return checked([&] {
        require_init();
        *out = dushmem_malloc(bytes);
        if (!*out) throw std::runtime_error("symmetric allocation failed; check DUSHMEM_SYMMETRIC_SIZE");
    });
}
int ds_free(void* ptr) { return checked([&] { require_init(); dushmem_free(ptr); }); }
int ds_copy_in(void* dst, const void* host, size_t bytes) {
    return checked([&] { require_init(); hip_check(hipMemcpy(dst, host, bytes, hipMemcpyHostToDevice)); });
}
int ds_copy_out(void* host, const void* src, size_t bytes) {
    return checked([&] { require_init(); hip_check(hipMemcpy(host, src, bytes, hipMemcpyDeviceToHost)); });
}
int ds_zero(void* dst, size_t bytes) {
    return checked([&] { require_init(); hip_check(hipMemsetAsync(dst, 0, bytes, stream)); });
}
int ds_put(void* dst, const void* src, size_t bytes, int peer, int device_api) {
    return checked([&] {
        require_init();
        if (device_api) put_kernel<<<1, block_threads, 0, stream>>>(dst, src, bytes, peer);
        else comm::send_on_stream(dst, src, bytes, peer, stream);
        hip_check(hipGetLastError());
    });
}
int ds_get(void* dst, const void* src, size_t bytes, int peer, int device_api) {
    return checked([&] {
        require_init();
        if (device_api) get_kernel<<<1, block_threads, 0, stream>>>(dst, src, bytes, peer);
        else comm::recv_on_stream(dst, src, bytes, peer, stream);
        hip_check(hipGetLastError());
    });
}
int ds_put_blocks(void* dst, const void* src, size_t bytes, int peer, int blocks) {
    return checked([&] {
        require_init();
        if (blocks < 1) throw std::runtime_error("ds_put_blocks requires a positive block count");
        const size_t slice = (bytes + static_cast<size_t>(blocks) - 1) / blocks;
        put_blocks_kernel<<<blocks, block_threads, 0, stream>>>(dst, src, bytes, peer, slice);
        hip_check(hipGetLastError());
    });
}
int ds_get_blocks(void* dst, const void* src, size_t bytes, int peer, int blocks) {
    return checked([&] {
        require_init();
        if (blocks < 1) throw std::runtime_error("ds_get_blocks requires a positive block count");
        const size_t slice = (bytes + static_cast<size_t>(blocks) - 1) / blocks;
        get_blocks_kernel<<<blocks, block_threads, 0, stream>>>(dst, src, bytes, peer, slice);
        hip_check(hipGetLastError());
    });
}
int ds_barrier(int device_api) {
    return checked([&] {
        require_init();
        if (device_api) {
            // The kernel contains a DUSHMEM collective, so ordinary launch is invalid.
            int rc = dushmemx_collective_launch(reinterpret_cast<const void*>(barrier_kernel),
                        dim3(1), dim3(block_threads), nullptr, 0, stream);
            if (rc) throw std::runtime_error("collective launch failed: " + std::to_string(rc));
        } else dushmemx_barrier_all_on_stream(stream);
        hip_check(hipGetLastError());
    });
}
int ds_sync() { return checked([&] { require_init(); hip_check(hipStreamSynchronize(stream)); }); }
int ds_close() {
    return checked([&] {
        require_init();
        hip_check(hipStreamSynchronize(stream));
        hip_check(hipStreamDestroy(stream));
        dushmem_finalize();
        initialized = false;
    });
}
}

// ---------------------------------------------------------------------------
// Link calibration primitives for --calibrate-peak (kernels/comm/comm.py).
// Plain HIP calls, independent of ds_init, so a single non-MPI process can
// measure the one-way peer-copy bandwidth of one device pair.  The caller
// must be single-process: hipMemcpyPeerAsync originates from one address
// space that can reach both devices.
// ---------------------------------------------------------------------------
namespace {
// hipError_t is [[nodiscard]] in this DTK; route every ignored call through
// here so the result counts as used.
inline hipError_t ignore(hipError_t err) { return err; }
}  // namespace

extern "C" {
int ds_count_devices() {
    int count = 0;
    return hipGetDeviceCount(&count) == hipSuccess ? count : -1;
}
int ds_peer_access(int src_dev, int dst_dev) {
    int access = 0;
    return hipDeviceCanAccessPeer(&access, src_dev, dst_dev) == hipSuccess ? access : -1;
}
int ds_peer_enable(int dev, int peer) {
    int current = 0;
    ignore(hipGetDevice(&current));
    if (current != dev) ignore(hipSetDevice(dev));
    hipError_t err = hipDeviceEnablePeerAccess(peer, 0);
    if (current != dev) ignore(hipSetDevice(current));
    // Failure (including "already enabled") is harmless; the caller ignores it.
    return err == hipSuccess ? 0 : -1;
}
void* ds_device_malloc(int dev, size_t bytes) {
    int current = 0;
    ignore(hipGetDevice(&current));
    if (current != dev) ignore(hipSetDevice(dev));
    void* ptr = nullptr;
    hipError_t err = hipMalloc(&ptr, bytes);
    if (current != dev) ignore(hipSetDevice(current));
    return err == hipSuccess ? ptr : nullptr;
}
void ds_device_free(int dev, void* ptr) {
    if (!ptr) return;
    int current = 0;
    ignore(hipGetDevice(&current));
    if (current != dev) ignore(hipSetDevice(dev));
    ignore(hipFree(ptr));
    if (current != dev) ignore(hipSetDevice(current));
}
int ds_copy_peer(int dst_dev, void* dst, int src_dev, const void* src, size_t bytes) {
    static hipStream_t calib_stream = nullptr;  // created on first use
    if (!calib_stream && hipStreamCreate(&calib_stream) != hipSuccess) return -1;
    if (hipMemcpyPeerAsync(dst, dst_dev, src, src_dev, bytes, calib_stream) != hipSuccess) return -1;
    return hipStreamSynchronize(calib_stream) == hipSuccess ? 0 : -1;
}
}
