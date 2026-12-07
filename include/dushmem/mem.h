#pragma once

// Symmetric-heap allocation and buffer registration: DUSHMEM API 参考
// 「内存管理」页 (dushmem_malloc / calloc / align / realloc / free 加
// dushmemx_buffer_register 注册族), one C routine per wrapper.
//
// dushmem_malloc / dushmem_calloc / dushmem_align / dushmem_realloc /
// dushmem_free are collective: every PE calls them in the same order with
// the same size, count and alignment, or any later DUSHMEM call is
// undefined (手册 §4.3.1).  malloc and align barrier on exit, free
// barriers on entry, and a zero-size request returns null without a
// barrier.  free() releases anything the other four returned.
//
// On top of that contract the wrappers add what the C API leaves to the
// caller:
//
//   * typed allocation: malloc<T>(count) computes the byte size and
//     rejects a count whose size would overflow size_t, so every PE
//     refuses the call before the collective happens;
//   * a thrown error when a nonzero request comes back null, with the
//     requested size in the message;
//   * an alignment sanity check (power of two, multiple of sizeof(void*))
//     where the C API leaves wrong values undefined;
//   * realloc keeps the C contract (null ptr is a malloc, the old block
//     is gone after success) and throws when a nonzero request fails;
//   * the dushmemx_buffer_register family extends remote Put/Get to plain
//     host/device buffers outside the symmetric heap; a nonzero status
//     becomes an exception;
//   * SymmetricArray<T>, an RAII owner.  Its constructor and destructor
//     are collective too, so create and destroy them symmetrically on
//     every PE.
//
// A null return from a nonzero request usually means heap exhaustion:
// the symmetric heap defaults to 1 GiB per PE (DUSHMEM_SYMMETRIC_SIZE,
// 手册 §5.1.3).

#include "utils.h"

#include <cstddef>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace dushmem::mem {

namespace detail {
[[noreturn]] inline void throw_bad_alloc(const char* what, std::size_t bytes) {
    throw std::runtime_error(std::string(what) + " returned null for " +
                             std::to_string(bytes) +
                             " bytes; the symmetric heap (default 1 GiB per PE) is "
                             "likely exhausted (DUSHMEM_SYMMETRIC_SIZE)");
}

inline void check_count(std::size_t count, std::size_t element) {
    if (count > std::size_t(-1) / element)
        throw std::runtime_error("symmetric allocation size overflows size_t");
}

inline void check_alignment(std::size_t alignment) {
    if (alignment == 0 || alignment % sizeof(void*) != 0 ||
        (alignment & (alignment - 1)) != 0)
        throw std::runtime_error(
            "alignment must be a power of two and a multiple of sizeof(void*)");
}

[[noreturn]] inline void fail(const char* what, long rc) {
    throw std::runtime_error(std::string(what) + " failed with rc " +
                             std::to_string(rc));
}
}  // namespace detail

inline void* malloc(std::size_t bytes) {
    void* block = dushmem_malloc(bytes);
    if (bytes != 0 && block == nullptr)
        detail::throw_bad_alloc("dushmem_malloc", bytes);
    return block;
}

inline void* calloc(std::size_t count, std::size_t bytes) {
    detail::check_count(count, bytes);
    void* block = dushmem_calloc(count, bytes);
    if (count != 0 && bytes != 0 && block == nullptr)
        detail::throw_bad_alloc("dushmem_calloc", count * bytes);
    return block;
}

inline void* align(std::size_t alignment, std::size_t bytes) {
    detail::check_alignment(alignment);
    void* block = dushmem_align(alignment, bytes);
    if (bytes != 0 && block == nullptr)
        detail::throw_bad_alloc("dushmem_align", bytes);
    return block;
}

// Collective reallocation, mirroring the C contract: a null block is a
// plain malloc, a nonzero request that comes back null throws, and the
// old block is gone after a successful call, so drop every alias to it.
inline void* realloc(void* block, std::size_t bytes) {
    void* fresh = dushmem_realloc(block, bytes);
    if (bytes != 0 && fresh == nullptr)
        detail::throw_bad_alloc("dushmem_realloc", bytes);
    return fresh;
}

inline void free(void* block) { dushmem_free(block); }

template <typename T>
inline T* malloc(std::size_t count) {
    detail::check_count(count, sizeof(T));
    return static_cast<T*>(malloc(count * sizeof(T)));
}

template <typename T>
inline T* calloc(std::size_t count) {
    detail::check_count(count, sizeof(T));
    return static_cast<T*>(calloc(count, sizeof(T)));
}

template <typename T>
inline T* align(std::size_t alignment, std::size_t count) {
    detail::check_count(count, sizeof(T));
    return static_cast<T*>(align(alignment, count * sizeof(T)));
}

template <typename T>
inline T* realloc(T* block, std::size_t count) {
    detail::check_count(count, sizeof(T));
    // cast to void* so the byte-level overload wins instead of this
    // template re-matching itself
    return static_cast<T*>(realloc(static_cast<void*>(block), count * sizeof(T)));
}

// Remote access for a buffer that is not symmetric memory: register the
// address and length on the owning PE, and the region supports cross-PE
// Put/Get afterwards.  unregister must pass the exact address registered.
inline void buffer_register(void* addr, std::size_t length) {
    const int rc = dushmemx_buffer_register(addr, length);
    if (rc != 0)
        detail::fail("dushmemx_buffer_register", rc);
}

inline void buffer_unregister(void* addr) {
    const int rc = dushmemx_buffer_unregister(addr);
    if (rc != 0)
        detail::fail("dushmemx_buffer_unregister", rc);
}

// Batch unregister of every buffer this PE registered; typical at exit or
// when resetting memory.
inline void buffer_unregister_all() { dushmemx_buffer_unregister_all(); }

// Collective RAII owner of count symmetric elements.
//
// The constructor allocates and the destructor frees, so both ends run on
// every PE in the same order; a SymmetricArray in a scope the PEs do not
// all leave together is a bug.  Moves keep one owner per allocation.
// Symmetric memory crosses PEs as raw bytes, so T must be trivially
// copyable.
template <typename T>
class SymmetricArray {
    static_assert(std::is_trivially_copyable_v<T>, "symmetric memory is accessed as raw bytes on every PE");

public:
    SymmetricArray() noexcept = default;

    explicit SymmetricArray(std::size_t count) : data_(malloc<T>(count)), count_(count) {}

    SymmetricArray(const SymmetricArray&) = delete;
    SymmetricArray& operator=(const SymmetricArray&) = delete;

    SymmetricArray(SymmetricArray&& other) noexcept
        : data_(other.data_), count_(other.count_) {
        other.data_ = nullptr;
        other.count_ = 0;
    }

    SymmetricArray& operator=(SymmetricArray&& other) noexcept {
        if (this != &other) {
            if (data_ != nullptr)
                free(data_);
            data_ = other.data_;
            count_ = other.count_;
            other.data_ = nullptr;
            other.count_ = 0;
        }
        return *this;
    }

    ~SymmetricArray() {
        if (data_ != nullptr)
            free(data_);
    }

    T* data() noexcept { return data_; }
    const T* data() const noexcept { return data_; }
    std::size_t size() const noexcept { return count_; }
    bool empty() const noexcept { return count_ == 0; }

    HIP_HOST_DEVICE T& operator[](std::size_t index) { return data_[index]; }
    HIP_HOST_DEVICE const T& operator[](std::size_t index) const { return data_[index]; }

    T* begin() noexcept { return data_; }
    T* end() noexcept { return data_ + count_; }
    const T* begin() const noexcept { return data_; }
    const T* end() const noexcept { return data_ + count_; }

private:
    T* data_ = nullptr;
    std::size_t count_ = 0;
};

}  // namespace dushmem::mem
