// kernels/comm/pybind.cpp — pybind11 module `dushmem` over the C ABI in binding.cpp.
//
// binding.cpp (tools/dushmem) and border.cpp (kernels/comm) are compiled with
// hipcc (DUSHMEM device code, RDC) into dushmem.so with the ds_* exports; the
// border kernels follow the include/dushmem template layers. This file is the
// Python-facing half for host code such as deepmd-kit: it compiles with any
// C++17 compiler, needs only pybind11 + Python headers, and links dushmem.so
// directly, so
//
//     sys.path.append("<build>/dushmem"); import dushmem
//
// gives deepmd code send/recv without ctypes and without torch build
// machinery. The C ABI prototypes are repeated here on purpose so the
// compile does not depend on DUSHMEM headers.
//
// DUSHMEM requires both endpoints of a transfer to live in the symmetric
// heap: tensors from other allocators must be staged with copy_in/copy_out
// (see the module docstring below).

#include <pybind11/pybind11.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace py = pybind11;

extern "C" {
int ds_init(int local_rank, int local_size, int threads, int need_device_barrier);
int ds_close(void);
const char* ds_error(void);
int ds_device(void);
const char* ds_name(void);
const char* ds_arch(void);
const char* ds_bus(void);
int ds_put(void* dst, const void* src, size_t bytes, int peer);
int ds_get(void* dst, const void* src, size_t bytes, int peer);
int ds_put_stream(void* dst, const void* src, size_t bytes, int peer);
int ds_get_stream(void* dst, const void* src, size_t bytes, int peer);
int ds_barrier(int device_api);
int ds_sync(void);
int ds_alloc(size_t bytes, void** out);
int ds_free(void* ptr);
int ds_copy_in(void* dst, const void* src, size_t bytes);
int ds_copy_out(void* dst, const void* src, size_t bytes);
int ds_zero(void* dst, size_t bytes);
int ds_border_init(int* rank, int* size, int* local_rank, int* local_size);
int ds_border_forward(float* g1, int cols, int** sendlist, const int* sendproc,
                      const int* recvproc, const int* sendnum, const int* recvnum,
                      int nswap, int nlocal, int nghost);
int ds_border_backward(float* g1, int cols, int** sendlist, const int* sendproc,
                       const int* recvproc, const int* sendnum, const int* recvnum,
                        int nswap, int nlocal, int nghost);
int ds_border_close(void);
const char* ds_border_error(void);
}

namespace {

[[noreturn]] void raise(const char* call) {
    const char* text = ds_error();
    throw std::runtime_error(std::string(call) + ": " + (text ? text : "unknown error"));
}

[[noreturn]] void raise_border(const char* call) {
    const char* text = ds_border_error();
    throw std::runtime_error(std::string(call) + ": " + (text ? text : "unknown error"));
}

void check(int rc, const char* call) {
    if (rc != 0) {
        raise(call);
    }
}

// send_list 的 Python 侧形态是「每 swap 一个整数序列」（sezm 的 comm_dict），
// C ABI 要的是 int** 指向各 swap 的主机数组。这里把嵌套序列摊平到稳定存储，
// 再把指针数组递下去；本次调用期间存储存活即可。
struct BorderTables {
    std::vector<std::vector<int>> swap_rows;
    std::vector<int*> row_ptrs;
    std::vector<int> sendproc, recvproc, sendnum, recvnum;

    BorderTables(py::sequence sendlist, py::sequence proc_send, py::sequence proc_recv,
                 py::sequence num_send, py::sequence num_recv, int nswap) {
        sendproc = py::cast<std::vector<int>>(proc_send);
        recvproc = py::cast<std::vector<int>>(proc_recv);
        sendnum = py::cast<std::vector<int>>(num_send);
        recvnum = py::cast<std::vector<int>>(num_recv);
        if (static_cast<int>(sendproc.size()) != nswap ||
            static_cast<int>(recvproc.size()) != nswap ||
            static_cast<int>(sendnum.size()) != nswap ||
            static_cast<int>(recvnum.size()) != nswap) {
            throw std::runtime_error("border tables: nswap does not match table lengths");
        }
        swap_rows.reserve(nswap);
        for (py::handle item : sendlist) {
            swap_rows.push_back(py::cast<std::vector<int>>(*item.ptr()));
        }
        if (static_cast<int>(swap_rows.size()) != nswap) {
            throw std::runtime_error("border tables: nswap does not match send_list length");
        }
        row_ptrs.reserve(nswap);
        for (int j = 0; j < nswap; ++j) {
            if (static_cast<int>(swap_rows[j].size()) != sendnum[j]) {
                throw std::runtime_error("border tables: send_list length does not match send_num");
            }
            row_ptrs.push_back(swap_rows[j].data());
        }
    }
};

std::string text_or_empty(const char* s) {
    return s ? std::string(s) : std::string();
}

uintptr_t checked_alloc(size_t bytes) {
    void* ptr = nullptr;
    if (ds_alloc(bytes, &ptr) != 0 || ptr == nullptr) {
        raise("ds_alloc");
    }
    return reinterpret_cast<uintptr_t>(ptr);
}

}  // namespace

PYBIND11_MODULE(dushmem, m) {
    m.doc() = R"(DUSHMEM communication binding (kernels/comm).

send/recv mirror api.h: send pushes bytes to the peer from a multi-block
kernel grid, recv pulls bytes back. send_stream/recv_stream are the
host-initiated on-stream variants. The grid block count is decided inside
the library from the message size (one block per 4 MiB, capped at 4096).

Both endpoints of a transfer must be symmetric-heap addresses from
alloc(): DUSHMEM does not accept ordinary device memory (e.g. torch
tensors) directly. Stage through copy_in/copy_out:

    dst = comm.alloc(n)                 # symmetric, allocated collectively
    comm.copy_in(dst, src_ptr, n)       # device-to-device from any buffer
    comm.send(dst, dst, n, peer)       # peer's dst is the same address

init() must run on every rank under mpirun with MPI already initialized
(local_rank/local_size come from MPI), and close() tears the session down.
Addresses are plain ints, so tensor.data_ptr() works directly as a source
for copy_in.

border_init/border_forward/border_backward (from kernels/comm/border.cpp,
compiled into the same dushmem.so) implement the two sezm exchange kernels
on the same DUSHMEM session layout: forward fills ghost rows of g1 in
place, backward index-adds gradients and zeroes the ghost rows. g1 must be
a float32 tensor (nlocal + nghost rows, cols columns); sendlist is one
integer sequence per swap, sendproc/recvproc/sendnum/recvnum are the
per-swap tables.
)";

    m.def("init",
          [](int local_rank, int local_size, int threads, bool need_device_barrier) {
              check(ds_init(local_rank, local_size, threads,
                            need_device_barrier ? 1 : 0), "ds_init");
          },
          py::arg("local_rank"), py::arg("local_size"), py::arg("threads") = 256,
          py::arg("need_device_barrier") = false,
          "bind the local DCU and start the DUSHMEM session (all ranks)");

    m.def("close", []() { check(ds_close(), "ds_close"); },
          py::call_guard<py::gil_scoped_release>(),
          "synchronize, drop the stream and finalize DUSHMEM");

    m.def("send",
          [](uintptr_t dst, uintptr_t src, size_t bytes, int peer) {
              check(ds_put(reinterpret_cast<void*>(dst),
                           reinterpret_cast<const void*>(src), bytes, peer),
                    "ds_put");
          },
          py::arg("dst"), py::arg("src"), py::arg("bytes"), py::arg("peer"),
          py::call_guard<py::gil_scoped_release>(),
          "push bytes to the peer from a multi-block kernel grid");

    m.def("recv",
          [](uintptr_t dst, uintptr_t src, size_t bytes, int peer) {
              check(ds_get(reinterpret_cast<void*>(dst),
                           reinterpret_cast<const void*>(src), bytes, peer),
                    "ds_get");
          },
          py::arg("dst"), py::arg("src"), py::arg("bytes"), py::arg("peer"),
          py::call_guard<py::gil_scoped_release>(),
          "pull bytes from the peer into a multi-block kernel grid");

    m.def("send_stream",
          [](uintptr_t dst, uintptr_t src, size_t bytes, int peer) {
              check(ds_put_stream(reinterpret_cast<void*>(dst),
                                   reinterpret_cast<const void*>(src), bytes, peer),
                    "ds_put_stream");
          },
          py::arg("dst"), py::arg("src"), py::arg("bytes"), py::arg("peer"),
          py::call_guard<py::gil_scoped_release>(),
          "host-initiated push on the internal stream");

    m.def("recv_stream",
          [](uintptr_t dst, uintptr_t src, size_t bytes, int peer) {
              check(ds_get_stream(reinterpret_cast<void*>(dst),
                                   reinterpret_cast<const void*>(src), bytes, peer),
                    "ds_get_stream");
          },
          py::arg("dst"), py::arg("src"), py::arg("bytes"), py::arg("peer"),
          py::call_guard<py::gil_scoped_release>(),
          "host-initiated pull on the internal stream");

    m.def("barrier",
          [](bool device_api) { check(ds_barrier(device_api ? 1 : 0), "ds_barrier"); },
          py::arg("device_api") = true,
          py::call_guard<py::gil_scoped_release>(),
          "all-PE barrier: cooperative kernel or on-stream host call");

    m.def("sync", []() { check(ds_sync(), "ds_sync"); },
          py::call_guard<py::gil_scoped_release>(),
          "synchronize this PE's stream");

    m.def("alloc", &checked_alloc, py::arg("bytes"),
          "allocate symmetric memory; returns the device address as int");

    m.def("free",
          [](uintptr_t ptr) {
              check(ds_free(reinterpret_cast<void*>(ptr)), "ds_free");
          },
          py::arg("ptr"),
          "free a symmetric allocation");

    m.def("copy_in",
          [](uintptr_t dst, uintptr_t src, size_t bytes) {
              check(ds_copy_in(reinterpret_cast<void*>(dst),
                               reinterpret_cast<const void*>(src), bytes),
                    "ds_copy_in");
          },
          py::arg("dst"), py::arg("src"), py::arg("bytes"),
          py::call_guard<py::gil_scoped_release>(),
          "copy bytes from any device/host buffer into symmetric memory");

    m.def("copy_out",
          [](uintptr_t dst, uintptr_t src, size_t bytes) {
              check(ds_copy_out(reinterpret_cast<void*>(dst),
                                reinterpret_cast<const void*>(src), bytes),
                    "ds_copy_out");
          },
          py::arg("dst"), py::arg("src"), py::arg("bytes"),
          py::call_guard<py::gil_scoped_release>(),
          "copy symmetric memory out to any device/host buffer");

    m.def("zero",
          [](uintptr_t dst, size_t bytes) {
              check(ds_zero(reinterpret_cast<void*>(dst), bytes), "ds_zero");
          },
          py::arg("dst"), py::arg("bytes"),
          py::call_guard<py::gil_scoped_release>(),
          "zero symmetric memory asynchronously on the stream");

    m.def("error", []() { return text_or_empty(ds_error()); },
          "last C-side error text; empty when the last call succeeded");
    m.def("device", []() { return ds_device(); },
          "the local DCU index this process bound");
    m.def("name", []() { return text_or_empty(ds_name()); }, "the DCU product name");
    m.def("arch", []() { return text_or_empty(ds_arch()); }, "the DCU architecture string");
    m.def("bus", []() { return text_or_empty(ds_bus()); }, "the DCU PCI bus address");

    m.def("border_init",
          []() {
              int rank = 0, size = 1, local_rank = 0, local_size = 1;
              check(ds_border_init(&rank, &size, &local_rank, &local_size),
                    "ds_border_init");
              return py::make_tuple(rank, size, local_rank, local_size);
          },
          py::call_guard<py::gil_scoped_release>(),
          "start the border session (MPI_COMM_WORLD, own stream and buffers); "
          "returns (rank, size, local_rank, local_size)");

    m.def("border_forward",
          [](uintptr_t g1, int cols, py::sequence sendlist, py::sequence sendproc,
             py::sequence recvproc, py::sequence sendnum, py::sequence recvnum,
             int nswap, int nlocal, int nghost) {
              BorderTables tables(sendlist, sendproc, recvproc, sendnum, recvnum, nswap);
              check(ds_border_forward(reinterpret_cast<float*>(g1), cols,
                                      tables.row_ptrs.data(), tables.sendproc.data(),
                                      tables.recvproc.data(), tables.sendnum.data(),
                                      tables.recvnum.data(), nswap, nlocal, nghost),
                    "ds_border_forward");
          },
          py::arg("g1"), py::arg("cols"), py::arg("sendlist"), py::arg("sendproc"),
          py::arg("recvproc"), py::arg("sendnum"), py::arg("recvnum"), py::arg("nswap"),
          py::arg("nlocal"), py::arg("nghost"),
          py::call_guard<py::gil_scoped_release>(),
          "sezm forward border exchange: fill ghost rows in place (float32 g1)");

    m.def("border_backward",
          [](uintptr_t g1, int cols, py::sequence sendlist, py::sequence sendproc,
             py::sequence recvproc, py::sequence sendnum, py::sequence recvnum,
             int nswap, int nlocal, int nghost) {
              BorderTables tables(sendlist, sendproc, recvproc, sendnum, recvnum, nswap);
              check(ds_border_backward(reinterpret_cast<float*>(g1), cols,
                                       tables.row_ptrs.data(), tables.sendproc.data(),
                                       tables.recvproc.data(), tables.sendnum.data(),
                                       tables.recvnum.data(), nswap, nlocal, nghost),
                    "ds_border_backward");
          },
          py::arg("g1"), py::arg("cols"), py::arg("sendlist"), py::arg("sendproc"),
          py::arg("recvproc"), py::arg("sendnum"), py::arg("recvnum"), py::arg("nswap"),
          py::arg("nlocal"), py::arg("nghost"),
          py::call_guard<py::gil_scoped_release>(),
          "sezm backward border exchange: index-add gradients into owner rows, "
          "then zero the ghost rows (float32 g1)");

    m.def("border_close",
          []() {
              if (ds_border_close() != 0) raise_border("ds_border_close");
          },
          py::call_guard<py::gil_scoped_release>(),
          "free border buffers and finalize the border session");
}
