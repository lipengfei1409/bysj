// RCCL (DCU collective communication library) ctypes bridge. Build with:
// hipcc -O3 -std=c++17 -shared -fPIC rccl.cpp -lrccl -o rccl.so
// Python owns payload storage, patterns, timing, warmups and repetitions.
// Exports follow the ds_/bm_ conventions: plain C ABI, int status, rccl_error().
// ncclCommInitRank is collective: every rank calls rccl_init in the same order.
#include <cstddef>
#include <cstdio>
#include <exception>
#include <string>

#if defined(__has_include)
#if __has_include(<rccl.h>)
#include <rccl.h>
#elif __has_include(<nccl.h>)
#include <nccl.h>
#endif
#else
#include <nccl.h>
#endif
#include <hip/hip_runtime.h>

namespace {

thread_local std::string last_error;
thread_local const char *fallback_error = nullptr;

bool ready = false;
ncclComm_t comm = nullptr;
hipStream_t stream = nullptr;
int comm_rank = -1;
int comm_size = -1;

int fail(const char *message) noexcept {
    try {
        last_error.assign(message);
        fallback_error = nullptr;
    } catch (...) {
        fallback_error = "RCCL bridge error (unable to allocate error description)";
    }
    return 1;
}

int nccl_fail(const char *operation, ncclResult_t result) noexcept {
    const char *text = nullptr;
    // ncclGetErrorString covers all documented result codes; stay safe anyway.
    text = ncclGetErrorString(result);
    if (text == nullptr) text = "unknown RCCL result code";
    char message[192] = {};
    std::snprintf(message, sizeof(message), "%s: %s", operation, text);
    return fail(message);
}

int hip_fail(const char *operation, hipError_t error) noexcept {
    const char *text = hipGetErrorString(error);
    if (text == nullptr) text = "unknown HIP error code";
    char message[192] = {};
    std::snprintf(message, sizeof(message), "%s: %s", operation, text);
    return fail(message);
}

// All exported operations are exception barriers, including allocation failures.
template <class Function>
int guarded(Function function) noexcept {
    last_error.clear();
    fallback_error = nullptr;
    try {
        return function();
    } catch (const std::exception &error) {
        return fail(error.what());
    } catch (...) {
        return fail("unknown C++ exception in RCCL bridge");
    }
}

int require_ready() noexcept {
    if (!ready) return fail("rccl_init must succeed before this operation");
    return 0;
}

ncclDataType_t element_type(std::size_t bytes, std::size_t &count) noexcept {
    // 8-byte words halve the element count versus bytes; RCCL moves the same bytes.
    if (bytes >= 8 && bytes % 8 == 0) {
        count = bytes / 8;
        return ncclUint64;
    }
    count = bytes;
    return ncclUint8;
}

int check_peer(int peer) noexcept {
    if (peer < 0 || peer >= comm_size)
        return fail("peer rank is outside the RCCL communicator");
    if (peer == comm_rank)
        return fail("RCCL point-to-point calls cannot target the calling rank");
    return 0;
}

}  // namespace

extern "C" {

const char *rccl_error() noexcept {
    return fallback_error != nullptr ? fallback_error : last_error.c_str();
}

const char *rccl_version() noexcept {
    thread_local char version[32] = {};
    const int status = guarded([&]() {
        int value = 0;
        const ncclResult_t result = ncclGetVersion(&value);
        if (result != ncclSuccess) return nccl_fail("ncclGetVersion", result);
        std::snprintf(version, sizeof(version), "RCCL %d", value);
        return 0;
    });
    return status == 0 ? version : nullptr;
}

int rccl_unique_id(void *out, std::size_t capacity) noexcept {
    return guarded([&]() {
        if (out == nullptr) return fail("unique id requires a non-null buffer");
        if (capacity < sizeof(ncclUniqueId))
            return fail("unique id buffer must hold at least sizeof(ncclUniqueId) bytes");
        const ncclResult_t result = ncclGetUniqueId(static_cast<ncclUniqueId *>(out));
        return result == ncclSuccess ? 0 : nccl_fail("ncclGetUniqueId", result);
    });
}

int rccl_init(int rank, int nranks, const void *unique_id, std::size_t id_bytes,
             int device) noexcept {
    return guarded([&]() {
        if (ready) return fail("communicator is already initialized");
        if (nranks <= 0 || rank < 0 || rank >= nranks)
            return fail("rank/nranks are inconsistent");
        if (unique_id == nullptr || id_bytes < sizeof(ncclUniqueId))
            return fail("unique id buffer must hold at least sizeof(ncclUniqueId) bytes");
        if (device < 0) return fail("device id must be non-negative");

        // Bind the DCU before communicator setup, mirroring the documented flow.
        hipError_t error = hipSetDevice(device);
        if (error != hipSuccess) return hip_fail("hipSetDevice", error);

        ncclUniqueId id = {};
        __builtin_memcpy(&id, unique_id, sizeof(id));
        const ncclResult_t result = ncclCommInitRank(&comm, nranks, id, rank);
        if (result != ncclSuccess) {
            comm = nullptr;
            return nccl_fail("ncclCommInitRank", result);
        }

        error = hipStreamCreate(&stream);
        if (error != hipSuccess) {
            const ncclResult_t destroy = ncclCommDestroy(comm);
            comm = nullptr;
            if (destroy != ncclSuccess) return nccl_fail("ncclCommDestroy", destroy);
            return hip_fail("hipStreamCreate", error);
        }
        comm_rank = rank;
        comm_size = nranks;
        ready = true;
        return 0;
    });
}

int rccl_send(const void *buffer, std::size_t bytes, int peer) noexcept {
    return guarded([&]() {
        if (require_ready()) return 1;
        if (check_peer(peer)) return 1;
        if (bytes == 0) return fail("RCCL transfers require a positive byte count");
        if (buffer == nullptr) return fail("send buffer must be non-null");
        std::size_t count = 0;
        const ncclDataType_t type = element_type(bytes, count);
        const ncclResult_t result = ncclSend(buffer, count, type, peer, comm, stream);
        return result == ncclSuccess ? 0 : nccl_fail("ncclSend", result);
    });
}

int rccl_recv(void *buffer, std::size_t bytes, int peer) noexcept {
    return guarded([&]() {
        if (require_ready()) return 1;
        if (check_peer(peer)) return 1;
        if (bytes == 0) return fail("RCCL transfers require a positive byte count");
        if (buffer == nullptr) return fail("receive buffer must be non-null");
        std::size_t count = 0;
        const ncclDataType_t type = element_type(bytes, count);
        const ncclResult_t result = ncclRecv(buffer, count, type, peer, comm, stream);
        return result == ncclSuccess ? 0 : nccl_fail("ncclRecv", result);
    });
}

int rccl_group_start() noexcept {
    return guarded([&]() {
        if (require_ready()) return 1;
        const ncclResult_t result = ncclGroupStart();
        return result == ncclSuccess ? 0 : nccl_fail("ncclGroupStart", result);
    });
}

int rccl_group_end() noexcept {
    return guarded([&]() {
        if (require_ready()) return 1;
        const ncclResult_t result = ncclGroupEnd();
        return result == ncclSuccess ? 0 : nccl_fail("ncclGroupEnd", result);
    });
}

int rccl_sync() noexcept {
    return guarded([&]() {
        if (require_ready()) return 1;
        const hipError_t error = hipStreamSynchronize(stream);
        return error == hipSuccess ? 0 : hip_fail("hipStreamSynchronize", error);
    });
}

int rccl_close() noexcept {
    return guarded([&]() {
        if (!ready) return 0;
        hipError_t error = hipStreamSynchronize(stream);
        if (error != hipSuccess) return hip_fail("hipStreamSynchronize", error);
        const ncclResult_t result = ncclCommDestroy(comm);
        if (result != ncclSuccess) return nccl_fail("ncclCommDestroy", result);
        comm = nullptr;
        error = hipStreamDestroy(stream);
        if (error != hipSuccess) return hip_fail("hipStreamDestroy", error);
        stream = nullptr;
        ready = false;
        comm_rank = comm_size = -1;
        return 0;
    });
}

}  // extern "C"
