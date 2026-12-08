// Communication-only ctypes bridge. Build with:
// mpicxx -O3 -std=c++17 -shared -fPIC mpi.cpp -o mpi.so
// Python owns payload storage, patterns, timing, warmups and repetitions.
// Calls must be serialized and obey the MPI runtime's threading restrictions.
#include <mpi.h>

#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <string>
#include <vector>

namespace {

thread_local std::string last_error;
thread_local const char *fallback_error = nullptr;

bool owns_mpi = false;
bool runtime_active = false;
bool ready = false;
MPI_Comm local_comm = MPI_COMM_NULL;
MPI_Errhandler previous_handler = MPI_ERRHANDLER_NULL;
bool handler_changed = false;
int world_rank = -1;
int world_size = -1;
int local_rank = -1;
int local_size = -1;
int tag_limit = 0;
std::vector<MPI_Request> requests;
std::size_t batch_capacity = 0;

int fail(const char *message) noexcept {
    try {
        last_error.assign(message);
        fallback_error = nullptr;
    } catch (...) {
        fallback_error = "MPI bridge error (unable to allocate error description)";
    }
    return 1;
}

int mpi_fail(const char *operation, int code) noexcept {
    char detail[MPI_MAX_ERROR_STRING + 1] = {};
    int length = 0;
    // MPI_Error_string is not called following an unsuccessful MPI_Init.
    if (runtime_active && MPI_Error_string(code, detail, &length) == MPI_SUCCESS &&
        length >= 0 && length <= MPI_MAX_ERROR_STRING) {
        detail[length] = '\0';
    } else {
        std::snprintf(detail, sizeof(detail), "MPI error code %d", code);
    }
    char message[MPI_MAX_ERROR_STRING + 160] = {};
    std::snprintf(message, sizeof(message), "%s: %s", operation, detail);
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
        return fail("unknown C++ exception in MPI bridge");
    }
}

int require_ready() noexcept {
    if (!ready) return fail("bm_init must succeed before this operation");
    int finalized = 0;
    const int code = MPI_Finalized(&finalized);
    if (code != MPI_SUCCESS) return mpi_fail("MPI_Finalized", code);
    if (finalized) {
        runtime_active = false;
        ready = false;
        return fail("MPI has already been finalized externally");
    }
    return 0;
}

int validate_message(const void *ptr, std::size_t bytes, int peer, int tag,
                     bool receive) noexcept {
    if (require_ready()) return 1;
    if (bytes > static_cast<std::size_t>(INT_MAX))
        return fail("message byte count exceeds INT_MAX");
    if (bytes != 0 && ptr == nullptr)
        return fail("nonempty message requires a non-null Python-owned buffer");
    if (peer != MPI_PROC_NULL && !(receive && peer == MPI_ANY_SOURCE) &&
        (peer < 0 || peer >= world_size))
        return fail("peer is outside MPI_COMM_WORLD");
    if (!(receive && tag == MPI_ANY_TAG) && (tag < 0 || tag > tag_limit))
        return fail("message tag is outside MPI_TAG_UB");
    if (requests.size() >= batch_capacity)
        return fail("request capacity exhausted; call bm_begin with sufficient capacity");
    return 0;
}

int metadata(int value) noexcept {
    int result = -1;
    const int status = guarded([&]() {
        if (require_ready()) return 1;
        result = value;
        return 0;
    });
    return status == 0 ? result : -1;
}

}  // namespace

extern "C" {

int bm_init() noexcept {
    return guarded([]() {
        int finalized = 0;
        int code = MPI_Finalized(&finalized);
        if (code != MPI_SUCCESS) return mpi_fail("MPI_Finalized", code);
        if (finalized) {
            runtime_active = false;
            return fail("MPI cannot be initialized again after MPI_Finalize");
        }
        if (ready) return 0;

        int initialized = 0;
        code = MPI_Initialized(&initialized);
        if (code != MPI_SUCCESS) return mpi_fail("MPI_Initialized", code);
        if (!initialized) {
            code = MPI_Init(nullptr, nullptr);
            if (code != MPI_SUCCESS) return mpi_fail("MPI_Init", code);
            owns_mpi = true;
        }
        runtime_active = true;

        // Never duplicate WORLD: DUSHMEM and this bridge share its matching domain.
        if (previous_handler == MPI_ERRHANDLER_NULL) {
            code = MPI_Comm_get_errhandler(MPI_COMM_WORLD, &previous_handler);
            if (code != MPI_SUCCESS) return mpi_fail("MPI_Comm_get_errhandler(WORLD)", code);
        }
        if (!handler_changed) {
            code = MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_RETURN);
            if (code != MPI_SUCCESS) return mpi_fail("MPI_Comm_set_errhandler(WORLD)", code);
            handler_changed = true;
        }
        code = MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
        if (code != MPI_SUCCESS) return mpi_fail("MPI_Comm_rank(WORLD)", code);
        code = MPI_Comm_size(MPI_COMM_WORLD, &world_size);
        if (code != MPI_SUCCESS) return mpi_fail("MPI_Comm_size(WORLD)", code);
        if (world_size <= 0 || world_rank < 0 || world_rank >= world_size)
            return fail("MPI returned invalid WORLD rank/size metadata");

        int *upper = nullptr;
        int present = 0;
        code = MPI_Comm_get_attr(MPI_COMM_WORLD, MPI_TAG_UB, &upper, &present);
        if (code != MPI_SUCCESS) return mpi_fail("MPI_Comm_get_attr(MPI_TAG_UB)", code);
        if (!present || upper == nullptr || *upper < 0)
            return fail("MPI_TAG_UB metadata is missing or invalid");
        tag_limit = *upper;

        if (local_comm == MPI_COMM_NULL) {
            code = MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED,
                                       world_rank, MPI_INFO_NULL, &local_comm);
            if (code != MPI_SUCCESS) return mpi_fail("MPI_Comm_split_type(SHARED)", code);
        }
        code = MPI_Comm_set_errhandler(local_comm, MPI_ERRORS_RETURN);
        if (code != MPI_SUCCESS) return mpi_fail("MPI_Comm_set_errhandler(SHARED)", code);
        code = MPI_Comm_rank(local_comm, &local_rank);
        if (code != MPI_SUCCESS) return mpi_fail("MPI_Comm_rank(SHARED)", code);
        code = MPI_Comm_size(local_comm, &local_size);
        if (code != MPI_SUCCESS) return mpi_fail("MPI_Comm_size(SHARED)", code);
        if (local_size <= 0 || local_size > world_size ||
            local_rank < 0 || local_rank >= local_size)
            return fail("MPI returned invalid shared-memory rank/size metadata");
        ready = true;
        return 0;
    });
}

int bm_finalize() noexcept {
    return guarded([]() {
        if (!requests.empty())
            return fail("cannot finalize with pending requests; call bm_wait first");
        int initialized = 0;
        int code = MPI_Initialized(&initialized);
        if (code != MPI_SUCCESS) return mpi_fail("MPI_Initialized", code);
        int finalized = 0;
        code = MPI_Finalized(&finalized);
        if (code != MPI_SUCCESS) return mpi_fail("MPI_Finalized", code);
        if (initialized && !finalized) {
            if (local_comm != MPI_COMM_NULL) {
                code = MPI_Comm_free(&local_comm);
                if (code != MPI_SUCCESS) return mpi_fail("MPI_Comm_free(SHARED)", code);
            }
            if (handler_changed) {
                code = MPI_Comm_set_errhandler(MPI_COMM_WORLD, previous_handler);
                if (code != MPI_SUCCESS) return mpi_fail("restore WORLD error handler", code);
                handler_changed = false;
            }
            if (previous_handler != MPI_ERRHANDLER_NULL) {
                code = MPI_Errhandler_free(&previous_handler);
                if (code != MPI_SUCCESS) return mpi_fail("MPI_Errhandler_free", code);
            }
            if (owns_mpi) {
                code = MPI_Finalize();
                if (code != MPI_SUCCESS) {
                    runtime_active = false;
                    ready = false;
                    return mpi_fail("MPI_Finalize", code);
                }
            }
        }
        owns_mpi = false;
        runtime_active = false;
        ready = false;
        handler_changed = false;
        local_comm = MPI_COMM_NULL;
        previous_handler = MPI_ERRHANDLER_NULL;
        world_rank = world_size = local_rank = local_size = -1;
        batch_capacity = 0;
        requests.clear();
        return 0;
    });
}

// Metadata getters return their value, or -1 on failure (see bm_error).
int bm_rank() noexcept { return metadata(world_rank); }
int bm_size() noexcept { return metadata(world_size); }
int bm_local_rank() noexcept { return metadata(local_rank); }
int bm_local_size() noexcept { return metadata(local_size); }

// Error text remains readable even when initialization fails. Copy it before
// another bridge call on the same thread; that call may replace the text.
const char *bm_error() noexcept {
    return fallback_error != nullptr ? fallback_error : last_error.c_str();
}

const char *bm_version() noexcept {
    thread_local char version[MPI_MAX_LIBRARY_VERSION_STRING + 1] = {};
    const int status = guarded([&]() {
        int length = 0;
        const int code = MPI_Get_library_version(version, &length);
        if (code != MPI_SUCCESS) return mpi_fail("MPI_Get_library_version", code);
        if (length < 0 || length > MPI_MAX_LIBRARY_VERSION_STRING)
            return fail("MPI returned invalid library-version length");
        version[length] = '\0';
        return 0;
    });
    return status == 0 ? version : nullptr;
}

int bm_barrier() noexcept {
    return guarded([]() {
        if (require_ready()) return 1;
        const int code = MPI_Barrier(MPI_COMM_WORLD);
        return code == MPI_SUCCESS ? 0 : mpi_fail("MPI_Barrier(WORLD)", code);
    });
}

int bm_max(double local, double *result) noexcept {
    return guarded([&]() {
        if (require_ready()) return 1;
        if (result == nullptr) return fail("bm_max requires a non-null result pointer");
        const int code = MPI_Allreduce(&local, result, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        return code == MPI_SUCCESS ? 0 : mpi_fail("MPI_Allreduce(MAX)", code);
    });
}

int bm_sum(int local, int *result) noexcept {
    return guarded([&]() {
        if (require_ready()) return 1;
        if (result == nullptr) return fail("bm_sum requires a non-null result pointer");
        const int code = MPI_Allreduce(&local, result, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
        return code == MPI_SUCCESS ? 0 : mpi_fail("MPI_Allreduce(SUM)", code);
    });
}

int bm_bcast(void *buffer, std::size_t bytes, int root) noexcept {
    return guarded([&]() {
        if (require_ready()) return 1;
        if (bytes > static_cast<std::size_t>(INT_MAX))
            return fail("broadcast byte count exceeds INT_MAX");
        if (root < 0 || root >= world_size)
            return fail("root rank is outside MPI_COMM_WORLD");
        const int code = MPI_Bcast(buffer, static_cast<int>(bytes), MPI_BYTE, root,
                                   MPI_COMM_WORLD);
        return code == MPI_SUCCESS ? 0 : mpi_fail("MPI_Bcast(WORLD)", code);
    });
}

// MPI_COMM_WORLD 的 C 句柄值，供宿主代码（例如 deepmd border_op 的
// communicator 张量）把原生 MPI 调用接回同一个通信域。仅要求 MPI 已初始化。
long long bm_comm_world() noexcept {
    int initialized = 0;
    if (MPI_Initialized(&initialized) != MPI_SUCCESS || !initialized) {
        return 0;
    }
    return static_cast<long long>(
        reinterpret_cast<std::intptr_t>(MPI_COMM_WORLD));
}

int bm_abort(int code) noexcept {
    return guarded([&]() {
        // Initialization may fail after MPI_Init but before bridge metadata is
        // ready. Those ranks must still be able to terminate the MPI job.
        int initialized = 0, finalized = 0;
        int status = MPI_Initialized(&initialized);
        if (status != MPI_SUCCESS) return mpi_fail("MPI_Initialized", status);
        status = MPI_Finalized(&finalized);
        if (status != MPI_SUCCESS) return mpi_fail("MPI_Finalized", status);
        if (!initialized || finalized) return fail("MPI is not active; cannot abort WORLD");
        status = MPI_Abort(MPI_COMM_WORLD, code);
        return status == MPI_SUCCESS ? 0 : mpi_fail("MPI_Abort(WORLD)", status);
    });
}

int bm_begin(int capacity) noexcept {
    return guarded([&]() {
        if (require_ready()) return 1;
        if (capacity < 0) return fail("request capacity must be between 0 and INT_MAX");
        if (!requests.empty())
            return fail("cannot begin a batch with pending requests; call bm_wait first");
        requests.reserve(static_cast<std::size_t>(capacity));
        requests.clear();
        batch_capacity = static_cast<std::size_t>(capacity);
        return 0;
    });
}

int bm_irecv(void *ptr, std::size_t bytes, int peer, int tag) noexcept {
    return guarded([&]() {
        if (validate_message(ptr, bytes, peer, tag, true)) return 1;
        // Reserve happened in bm_begin: posting never reallocates request storage.
        requests.push_back(MPI_REQUEST_NULL);
        const int code = MPI_Irecv(ptr, static_cast<int>(bytes), MPI_BYTE, peer, tag,
                                   MPI_COMM_WORLD, &requests.back());
        if (code != MPI_SUCCESS) {
            if (requests.back() == MPI_REQUEST_NULL) requests.pop_back();
            return mpi_fail("MPI_Irecv(WORLD)", code);
        }
        return 0;
    });
}

int bm_isend(const void *ptr, std::size_t bytes, int peer, int tag) noexcept {
    return guarded([&]() {
        if (validate_message(ptr, bytes, peer, tag, false)) return 1;
        requests.push_back(MPI_REQUEST_NULL);
        const int code = MPI_Isend(ptr, static_cast<int>(bytes), MPI_BYTE, peer, tag,
                                   MPI_COMM_WORLD, &requests.back());
        if (code != MPI_SUCCESS) {
            if (requests.back() == MPI_REQUEST_NULL) requests.pop_back();
            return mpi_fail("MPI_Isend(WORLD)", code);
        }
        return 0;
    });
}

int bm_wait() noexcept {
    return guarded([]() {
        if (require_ready()) return 1;
        if (requests.empty()) return 0;
        // Size is bounded by bm_begin's int capacity, so this cast is safe.
        const int code = MPI_Waitall(static_cast<int>(requests.size()), requests.data(),
                                     MPI_STATUSES_IGNORE);
        // On failure MPI may leave requests pending. Keep all handles so a later
        // bm_wait can complete them; never silently release Python's buffers.
        if (code != MPI_SUCCESS) return mpi_fail("MPI_Waitall", code);
        requests.clear();
        return 0;
    });
}

}  // extern "C"
