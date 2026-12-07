#pragma once

// DUSHMEM runtime lifecycle and identity: DUSHMEM API 参考「初始化、退出
// 销毁与信息查询」页 (dushmem_init … dushmemx_cumodule_finalize), one C
// routine per wrapper.
//
// The contract the wrappers keep:
//
//   * init(), init_thread(), finalize() are collective; every PE calls
//     them in the same order.  finalize() must be the last DUSHMEM call
//     in the program's DUSHMEM portion.
//   * dushmem_init exits the process itself on failure, so init() cannot
//     surface an error to the caller.  The routines that do return a code
//     (dushmemx_init_attr, dushmem_init_thread, dushmemx_get_uniqueid)
//     throw std::runtime_error instead.
//   * my_pe(), n_pes(), ptr(), global_exit() have __device__ overloads in
//     dushmem.h, so those wrappers are __host__ __device__ and callable
//     from HIP kernels; the rest are host-only.
//   * ptr() returning null is a valid answer (the address is not reachable
//     with plain loads/stores), so the null is returned, not thrown.
//     Feeding that pointer into a DUSHMEM routine is undefined (手册
//     §4.1.11): it is a local address for ordinary access only.
//   * mc_ptr() mirrors ptr() for a team (multicast address).
//   * the version and vendor queries hand their values back by value
//     instead of through caller-provided storage.
//   * init_status() reports whether the runtime is up; cumodule_init()/
//     cumodule_finalize() register RMA support for a driver-API loaded
//     hipModule_t, paired around the module's use.
//
// MPI mode (手册 §3.3): MPI_Init first, select the DCU device with
// hipSetDevice, then init_with_mpi_comm() on every PE.  That helper is
// compiled only when <mpi.h> was included beforehand, because the
// attribute field it fills is typed MPI_Comm* there.

#include <dushmem.h>
#include <dushmemx.h>

#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>

#ifndef HIP_HOST_DEVICE
#if defined(__HIPCC__)
#define HIP_HOST_DEVICE __host__ __device__
#else
#define HIP_HOST_DEVICE
#endif
#endif

namespace dushmem::utils {

namespace detail {
[[noreturn]] inline void fail(const char* what, long rc) {
    throw std::runtime_error(std::string(what) + " failed with rc " + std::to_string(rc));
}
}  // namespace detail

inline void init() { dushmem_init(); }

inline void finalize() { dushmem_finalize(); }

// Latest reference: DUSHMEMX_SUCCESS (0) means initialized, anything
// else means the runtime has not come up yet.
inline int init_status() { return dushmemx_init_status(); }

// Old-manual API (§4.1.7/§4.1.8); the latest reference no longer lists
// these two, but the wrappers stay for compatibility.
// requested: DUSHMEM_THREAD_SINGLE / _FUNNELED / _SERIALIZED / _MULTIPLE,
// return value is the thread level the library actually provided.
inline int init_thread(int requested) {
    int provided = 0;
    const int rc = dushmem_init_thread(requested, &provided);
    if (rc != 0)
        detail::fail("dushmem_init_thread", rc);
    return provided;
}

inline int query_thread() {
    int provided = 0;
    dushmem_query_thread(&provided);
    return provided;
}

[[noreturn]] HIP_HOST_DEVICE inline void global_exit(int status) {
    dushmem_global_exit(status);
    __builtin_unreachable();  // no return to the caller (手册 §4.1.10)
}

HIP_HOST_DEVICE inline int my_pe() { return dushmem_my_pe(); }

HIP_HOST_DEVICE inline int n_pes() { return dushmem_n_pes(); }

// Library identity and version (host/device callable per the reference).
// The C routines write into caller-provided storage; these wrappers hand
// the values back instead.
inline std::pair<int, int> info_get_version() {
    int major = 0, minor = 0;
    dushmem_info_get_version(&major, &minor);
    return {major, minor};
}

// name must point at enough storage for the library name.
inline void info_get_name(char* name) { dushmem_info_get_name(name); }

inline std::tuple<int, int, int> vendor_get_version_info() {
    int major = 0, minor = 0, patch = 0;
    dushmemx_vendor_get_version_info(&major, &minor, &patch);
    return {major, minor, patch};
}

// Local address of dest on pe, for ordinary loads/stores only.
HIP_HOST_DEVICE inline void* ptr(const void* dest, int pe) { return dushmem_ptr(dest, pe); }

template <typename T>
HIP_HOST_DEVICE inline T* ptr(const T* dest, int pe) {
    return static_cast<T*>(dushmem_ptr(dest, pe));
}

// Local address of dest reachable by every PE in team (multicast
// pointer).  Same caveats as ptr(): null is a valid answer, and never
// feed an mc_ptr into an RMA routine as a target (调试指南).
HIP_HOST_DEVICE inline void* mc_ptr(dushmem_team_t team, const void* dest) {
    return dushmemx_mc_ptr(team, dest);
}

template <typename T>
HIP_HOST_DEVICE inline T* mc_ptr(dushmem_team_t team, const T* dest) {
    return static_cast<T*>(dushmemx_mc_ptr(team, dest));
}

inline void init_attr(unsigned int flags, dushmemx_init_attr_t& attributes) {
    const int rc = dushmemx_init_attr(flags, &attributes);
    if (rc != 0)
        detail::fail("dushmemx_init_attr", rc);
}

inline void init_attr(unsigned int flags) {
    dushmemx_init_attr_t attributes = DUSHMEMX_INIT_ATTR_INITIALIZER;
    init_attr(flags, attributes);
}

#if defined(MPI_COMM_WORLD)
// MPI compatibility mode: initialize MPI and select the DCU device first
// (one PE per DCU, 手册 §3.2).
inline void init_with_mpi_comm(MPI_Comm comm) {
    dushmemx_init_attr_t attributes = DUSHMEMX_INIT_ATTR_INITIALIZER;
    MPI_Comm handle = comm;
    attributes.mpi_comm = &handle;
    init_attr(DUSHMEMX_INIT_WITH_MPI_COMM, attributes);
}
#endif

// Host-library-only lifecycle for dlopen-style users (手册 §4.1.3/§4.1.4).
// Pair hostlib_init_attr() with hostlib_finalize(), never with finalize().
inline void hostlib_finalize() { dushmemx_hostlib_finalize(); }

namespace detail {
// The printed manual lost this prototype (§4.1.3 shows finalize's), so
// accept either a void return or an error code from the real header.
template <typename Flags, typename Attr>
inline void hostlib_init_checked(Flags flags, Attr attributes) {
    if constexpr (std::is_void_v<decltype(dushmemx_hostlib_init_attr(flags, attributes))>) {
        dushmemx_hostlib_init_attr(flags, attributes);
    } else {
        const auto rc = dushmemx_hostlib_init_attr(flags, attributes);
        if (rc != 0)
            fail("dushmemx_hostlib_init_attr", static_cast<long>(rc));
    }
}
}  // namespace detail

inline void hostlib_init_attr(unsigned int flags, dushmemx_init_attr_t& attributes) {
    detail::hostlib_init_checked(flags, &attributes);
}

// RMA support for a driver-API loaded code object (hipModule_t): register
// before launching kernels from the module, unregister before unloading.
inline void cumodule_init(hipModule_t module) {
    const int rc = dushmemx_cumodule_init(module);
    if (rc != 0)
        detail::fail("dushmemx_cumodule_init", rc);
}

inline void cumodule_finalize(hipModule_t module) {
    const int rc = dushmemx_cumodule_finalize(module);
    if (rc != 0)
        detail::fail("dushmemx_cumodule_finalize", rc);
}

// UID bootstrap (手册 §4.1.5/§4.1.6): one PE fetches the id and hands it to
// every PE out of band; each PE then fills it into the attributes before
// calling init_attr() with the UID flag.
inline dushmemx_uniqueid_t get_uniqueid() {
    dushmemx_uniqueid_t id = DUSHMEMX_UNIQUEID_INITIALIZER;
    const int rc = dushmemx_get_uniqueid(&id);
    if (rc != 0)
        detail::fail("dushmemx_get_uniqueid", rc);
    return id;
}

inline void set_attr_uniqueid_args(int rank, int nranks, dushmemx_uniqueid_t& id,
                                  dushmemx_init_attr_t& attributes) {
    dushmemx_set_attr_uniqueid_args(rank, nranks, &id, &attributes);
}

}  // namespace dushmem::utils
