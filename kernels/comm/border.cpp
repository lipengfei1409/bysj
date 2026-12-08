// sezm 通信用的两个传输 kernel：正向补全与反向累加，border_op 的 DUSHMEM 版。
// 本文件遵循 include/dushmem 的分层模板——分配走 mem.h 的对称堆封装，
// 传输走 api.h 的 send/recv 接口层，会话走 utils.h 的 MPI 互联初始化；
// put/get 之类的基准 kernel 留在 tools/dushmem/binding.cpp，不在这里。
//
// 与 MPI 两两配对（Send/Irecv + tag 0）不同，这里的布局让每个段的位置
// 可以由收发双方各自从自己的交换表推出来，不需要控制消息：
//   buf_send / buf_recv   两块对称暂存，各 npes * stride 行；
//                         buf_send[pe*stride + v] 是我发往 pe 的打包行，
//                         buf_recv[pe*stride + w] 是我从 pe 收到的行；
//   v                     我对 pe 的 sendnum 前缀（第几个 swap 发给它）；
//   w                     我从 pe 收到的 recvnum 前缀；
//   stride                全体 PE 的「对单一对端的行数上限」的全局最大值。
// 第 k 个发往 O 的 swap 与 O 的第 k 个来自我的收配对（行数相等，前缀一致），
// 这与 MPI tag 0 的 FIFO 匹配是同一个假设。对称分配保证各 PE 同一虚地址，
// 所以 put 的目的地直接用本地地址加偏移就能算出来。
// stride 每次调用经 scratch 槽位换一次（一次 put + 一个 barrier），
// 扩容时全体 PE 在同一调用点以同一尺寸 free + malloc。
//
// 两个 kernel 都是三段 barrier（stride 交换、数据 put 后、收尾），
// nswap == 0 也走完同一序列，保证全员进度一致。gather / scatter /
// accumulate kernel 内部没有集合通信，普通 launch 即可。
// 只支持 float32（sezm 的 partials 是 (n_nodes, 2) 的 float 张量）。
// g1 原地改写，语义与 border_op 一致：正向补 ghost 行，反向把梯度
// index_add 回属主行并清零 ghost 行。

#include <hip/hip_runtime.h>
#include <mpi.h>
#include <dushmem.h>
#include <dushmemx.h>

#include "dushmem/api.h"
#include "dushmem/mem.h"
#include "dushmem/utils.h"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <exception>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::string border_error;
const char* border_fallback = nullptr;
bool border_initialized = false;
int border_rank = 0, border_pes = 1;
hipStream_t border_stream = nullptr;
int* border_scratch = nullptr;        // npes 个 int 的对称槽位，init 时一次分配
char* buf_send = nullptr;            // 对称暂存：我发往各 PE 的打包行
char* buf_recv = nullptr;            // 对称暂存：我从各 PE 收到的行
std::size_t stride_rows = 0;          // 当前段容量（行）
std::size_t cap_bytes = 0;            // 两块暂存的分配字节数
std::size_t row_bytes_saved = 0;      // 容量对应的每行字节数
int* dev_idx = nullptr;              // 本地（非对称）设备索引缓冲
std::size_t idx_slots = 0;

int report(const char* text) noexcept {
    try { border_error = text; border_fallback = nullptr; }
    catch (...) { border_fallback = "border kernel error (cannot allocate error text)"; }
    return 1;
}

int fail(const std::exception& error) noexcept {
    try { border_error = error.what(); border_fallback = nullptr; }
    catch (...) { border_fallback = "border kernel error (cannot allocate error text)"; }
    return 1;
}

__global__ void gather_rows(float* dst, const float* src, const int* idx,
                            std::size_t elems, int cols) {
    std::size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= elems) return;
    std::size_t pos = i / cols;
    int col = static_cast<int>(i % cols);
    int row = idx[pos];
    if (row < 0) return;
    dst[pos * cols + col] = src[static_cast<std::size_t>(row) * cols + col];
}

__global__ void scatter_rows(float* dst, const float* src, const int* idx,
                            std::size_t elems, int cols) {
    std::size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= elems) return;
    std::size_t pos = i / cols;
    int col = static_cast<int>(i % cols);
    int row = idx[pos];
    if (row < 0) return;
    dst[pos * cols + col] = src[static_cast<std::size_t>(row) * cols + col];
}

__global__ void accumulate_rows(float* dst, const float* src, const int* idx,
                                std::size_t elems, int cols) {
    std::size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= elems) return;
    std::size_t pos = i / cols;
    int col = static_cast<int>(i % cols);
    int row = idx[pos];
    if (row < 0) return;
    atomicAdd(&dst[static_cast<std::size_t>(row) * cols + col], src[pos * cols + col]);
}

template <typename Kernel>
void launch(Kernel kernel, std::size_t elems) {
    if (elems == 0) return;
    const unsigned threads = 256;
    const std::size_t blocks = (elems + threads - 1) / threads;
    hipLaunchKernelGGL(kernel, dim3(blocks), dim3(threads), 0, border_stream);
}

// 把 idx 数组搬上设备（容量不足时扩本地缓冲，非对称、非集合）。
void upload_idx(const std::vector<int>& idx) {
    if (idx_slots < idx.size()) {
        if (dev_idx) hipFree(dev_idx);
        hipError_t rc = hipMalloc(&dev_idx, idx.size() * sizeof(int));
        if (rc != hipSuccess) throw std::runtime_error("hipMalloc for border indices failed");
        idx_slots = idx.size();
    }
    hipError_t rc = hipMemcpyAsync(dev_idx, idx.data(), idx.size() * sizeof(int),
                                   hipMemcpyHostToDevice, border_stream);
    if (rc != hipSuccess) throw std::runtime_error("index upload failed");
}

// 用 scratch 槽位把「对单一对端的行数上限」聚成全局最大值（全 PE 同步）。
std::size_t exchange_stride(std::size_t pair_max) {
    const int value = static_cast<int>(pair_max);
    hipError_t rc = hipMemcpyAsync(&border_scratch[border_rank], &value, sizeof(int),
                                   hipMemcpyHostToDevice, border_stream);
    if (rc != hipSuccess) throw std::runtime_error("stride slot upload failed");
    for (int pe = 0; pe < border_pes; ++pe) {
        if (pe == border_rank) continue;
        comm::send_on_stream(&border_scratch[border_rank], &border_scratch[border_rank],
                             sizeof(int), pe, border_stream);
    }
    dushmemx_barrier_all_on_stream(border_stream);
    if (hipStreamSynchronize(border_stream) != hipSuccess)
        throw std::runtime_error("stride barrier stream sync failed");
    std::vector<int> values(border_pes);
    rc = hipMemcpy(values.data(), border_scratch, border_pes * sizeof(int),
                   hipMemcpyDeviceToHost);
    if (rc != hipSuccess) throw std::runtime_error("stride slot readback failed");
    std::size_t result = 0;
    for (int v : values) if (v > 0) result = std::max<std::size_t>(result, v);
    return result;
}

// 扩容两块对称暂存（free + malloc 全员同序同尺寸，触发条件来自全局 max）。
void ensure_buffers(std::size_t stride, std::size_t row_bytes) {
    if (stride == 0) return;
    const std::size_t need = static_cast<std::size_t>(border_pes) * stride * row_bytes;
    if (need > cap_bytes) {
        dushmem::mem::free(buf_send);
        dushmem::mem::free(buf_recv);
        cap_bytes = need;
        buf_send = dushmem::mem::malloc<char>(cap_bytes);
        buf_recv = dushmem::mem::malloc<char>(cap_bytes);
    }
    stride_rows = stride;
    row_bytes_saved = row_bytes;
}

// 逐 swap 表 + 每个 PE 的行前缀（v / w 都从自己的表算出）。
struct BorderTables {
    std::vector<int> send_pe, recv_pe;
    std::vector<std::size_t> send_off, recv_off;       // 段内行前缀（v / w）
    std::vector<std::size_t> send_global, recv_global; // 跨全部 swap 的行前缀
    std::vector<std::size_t> send_total_of, recv_total_of;  // 每 PE 的行合计
    std::size_t total_send = 0, total_recv = 0;
};

BorderTables build_tables(const int* sendproc, const int* recvproc, const int* sendnum,
                          const int* recvnum, int nswap) {
    BorderTables t;
    t.send_pe.assign(sendproc, sendproc + nswap);
    t.recv_pe.assign(recvproc, recvproc + nswap);
    t.send_off.assign(nswap, 0);
    t.recv_off.assign(nswap, 0);
    t.send_global.assign(nswap, 0);
    t.recv_global.assign(nswap, 0);
    t.send_total_of.assign(border_pes, 0);
    t.recv_total_of.assign(border_pes, 0);
    for (int j = 0; j < nswap; ++j) {
        t.send_off[j] = t.send_total_of[t.send_pe[j]];
        t.send_global[j] = t.total_send;
        t.send_total_of[t.send_pe[j]] += static_cast<std::size_t>(sendnum[j]);
        t.total_send += static_cast<std::size_t>(sendnum[j]);
    }
    for (int k = 0; k < nswap; ++k) {
        t.recv_off[k] = t.recv_total_of[t.recv_pe[k]];
        t.recv_global[k] = t.total_recv;
        t.recv_total_of[t.recv_pe[k]] += static_cast<std::size_t>(recvnum[k]);
        t.total_recv += static_cast<std::size_t>(recvnum[k]);
    }
    return t;
}

void check_tables(const BorderTables& t, int nswap, int nghost) {
    for (int j = 0; j < nswap; ++j) {
        if (t.send_pe[j] < 0 || t.send_pe[j] >= border_pes)
            throw std::runtime_error("send table entry out of range");
    }
    for (int k = 0; k < nswap; ++k) {
        if (t.recv_pe[k] < 0 || t.recv_pe[k] >= border_pes)
            throw std::runtime_error("recv table entry out of range");
    }
    if (t.total_recv > static_cast<std::size_t>(nghost))
        throw std::runtime_error("border exchange expects more ghost rows than allocated");
}

// 正反向共用的参数检查 + stride 交换 + 暂存容量保证。
std::size_t prepare(const int* sendproc, const int* recvproc, const int* sendnum,
                    const int* recvnum, int nswap, int nghost, int cols,
                    BorderTables& t) {
    if (cols <= 0) throw std::runtime_error("tensor_size must be positive");
    if (nswap < 0) throw std::runtime_error("nswap must be non-negative");
    t = build_tables(sendproc, recvproc, sendnum, recvnum, nswap);
    check_tables(t, nswap, nghost);
    std::size_t pair_max = 0;
    for (int pe = 0; pe < border_pes; ++pe)
        pair_max = std::max(pair_max, std::max(t.send_total_of[pe], t.recv_total_of[pe]));
    const std::size_t stride = exchange_stride(pair_max);
    ensure_buffers(stride, static_cast<std::size_t>(cols) * sizeof(float));
    return stride;
}

}  // namespace

extern "C" {

int ds_border_init(int* rank, int* size, int* local_rank, int* local_size) {
    int flag = 0;
    if (MPI_Initialized(&flag) != MPI_SUCCESS || !flag)
        return report("MPI must be initialized before ds_border_init");
    if (border_initialized) return report("border session already initialized");
    try {
        MPI_Comm_rank(MPI_COMM_WORLD, &border_rank);
        MPI_Comm_size(MPI_COMM_WORLD, &border_pes);
        int lr = 0, ls = 1;
        {
            MPI_Comm local;
            if (MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL,
                                    &local) != MPI_SUCCESS)
                return report("MPI_Comm_split_type failed in ds_border_init");
            MPI_Comm_rank(local, &lr);
            MPI_Comm_size(local, &ls);
            MPI_Comm_free(&local);
        }
        int count = 0;
        hipError_t rc = hipGetDeviceCount(&count);
        if (rc != hipSuccess) return report("hipGetDeviceCount failed in ds_border_init");
        const int device = count == 1 ? 0 : lr;
        rc = hipSetDevice(device);
        if (rc != hipSuccess) return report("hipSetDevice failed in ds_border_init");
        dushmem::utils::init_with_mpi_comm(MPI_COMM_WORLD);
        if (dushmem::utils::my_pe() != border_rank)
            return report("DUSHMEM PE order differs from MPI rank order");
        border_scratch = dushmem::mem::malloc<int>(border_pes);
        if (hipStreamCreate(&border_stream) != hipSuccess)
            return report("hipStreamCreate failed in ds_border_init");
        border_initialized = true;
        if (rank) *rank = border_rank;
        if (size) *size = border_pes;
        if (local_rank) *local_rank = lr;
        if (local_size) *local_size = ls;
        return 0;
    } catch (const std::exception& error) { return fail(error); }
}

int ds_border_forward(float* g1, int cols, int** sendlist, const int* sendproc,
                      const int* recvproc, const int* sendnum, const int* recvnum,
                      int nswap, int nlocal, int nghost) {
    if (!border_initialized) return report("border session not initialized");
    try {
        BorderTables t;
        const std::size_t stride = prepare(sendproc, recvproc, sendnum, recvnum, nswap,
                                           nghost, cols, t);
        const std::size_t row_bytes = static_cast<std::size_t>(cols) * sizeof(float);
        const std::size_t slots = static_cast<std::size_t>(border_pes) * stride;
        const std::size_t elems = slots * static_cast<std::size_t>(cols);

        // 打包索引：pos = 段基址 + v 前缀 → 属主行号；空洞 -1 永不被读。
        std::vector<int> idx(slots, -1);
        for (int j = 0; j < nswap; ++j) {
            const std::size_t base = t.send_pe[j] * stride + t.send_off[j];
            for (int k = 0; k < sendnum[j]; ++k)
                idx[base + k] = sendlist[j][k];
        }
        upload_idx(idx);
        launch(gather_rows, elems);
        hipError_t rc = hipGetLastError();
        if (rc != hipSuccess) throw std::runtime_error("gather launch failed");

        // 自交换段：v 与 w 前缀在自身配对下一致，整段一次搬过去。
        const std::size_t self_rows = t.send_total_of[border_rank];
        if (self_rows > 0) {
            rc = hipMemcpyAsync(buf_recv + border_rank * stride * row_bytes,
                                 buf_send + border_rank * stride * row_bytes,
                                 self_rows * row_bytes, hipMemcpyDeviceToDevice,
                                 border_stream);
            if (rc != hipSuccess) throw std::runtime_error("self-swap copy failed");
        }

        // 每 swap 一次 put：目的地在对端 buf_recv 的我方段（对称同虚地址）。
        for (int j = 0; j < nswap; ++j) {
            const int pe = t.send_pe[j];
            if (pe == border_rank) continue;
            const std::size_t offset = (border_rank * stride + t.send_off[j]) * row_bytes;
            comm::send_on_stream(buf_recv + offset,
                                 buf_send + (t.send_pe[j] * stride + t.send_off[j]) * row_bytes,
                                 static_cast<std::size_t>(sendnum[j]) * row_bytes, pe,
                                 border_stream);
        }
        dushmemx_barrier_all_on_stream(border_stream);
        if (hipStreamSynchronize(border_stream) != hipSuccess)
            throw std::runtime_error("forward barrier stream sync failed");

        // 解包：ghost 区按全局 recv 前缀连续，逐 swap 从对应段拷回。
        for (int k = 0; k < nswap; ++k) {
            const std::size_t rows = static_cast<std::size_t>(recvnum[k]);
            if (rows == 0) continue;
            hipError_t rc2 = hipMemcpyAsync(
                g1 + (nlocal + t.recv_global[k]) * cols,
                reinterpret_cast<const float*>(buf_recv) +
                    (t.recv_pe[k] * stride + t.recv_off[k]) * cols,
                rows * cols, hipMemcpyDeviceToDevice, border_stream);
            if (rc2 != hipSuccess) throw std::runtime_error("ghost unpack copy failed");
        }
        dushmemx_barrier_all_on_stream(border_stream);
        if (hipStreamSynchronize(border_stream) != hipSuccess)
            throw std::runtime_error("forward final stream sync failed");
        return 0;
    } catch (const std::exception& error) { return fail(error); }
}

int ds_border_backward(float* g1, int cols, int** sendlist, const int* sendproc,
                       const int* recvproc, const int* sendnum, const int* recvnum,
                       int nswap, int nlocal, int nghost) {
    if (!border_initialized) return report("border session not initialized");
    try {
        BorderTables t;
        const std::size_t stride = prepare(sendproc, recvproc, sendnum, recvnum, nswap,
                                            nghost, cols, t);
        const std::size_t row_bytes = static_cast<std::size_t>(cols) * sizeof(float);
        const std::size_t slots = static_cast<std::size_t>(border_pes) * stride;
        const std::size_t elems = slots * static_cast<std::size_t>(cols);

        // 打包索引：我方段内按 w 前缀放 ghost 行；scatter 把 ghost 行铺进 buf_recv。
        std::vector<int> pack(slots, -1);
        for (int k = 0; k < nswap; ++k) {
            const std::size_t base = border_rank * stride + t.recv_off[k];
            for (int i = 0; i < recvnum[k]; ++i)
                pack[base + i] = nlocal + static_cast<int>(t.recv_global[k]) + i;
        }
        upload_idx(pack);
        launch(scatter_rows, elems);
        hipError_t rc = hipGetLastError();
        if (rc != hipSuccess) throw std::runtime_error("scatter launch failed");

        // 自交换段同样整段对齐，buf_recv → buf_send（accumulate 的读取源）。
        const std::size_t self_rows = t.recv_total_of[border_rank];
        if (self_rows > 0) {
            rc = hipMemcpyAsync(buf_send + border_rank * stride * row_bytes,
                                buf_recv + border_rank * stride * row_bytes,
                                self_rows * row_bytes, hipMemcpyDeviceToDevice,
                                border_stream);
            if (rc != hipSuccess) throw std::runtime_error("self-swap copy failed");
        }

        // 每 swap 一次 put：目的地是对端 buf_send 的我方段（= 它的 v 前缀）。
        for (int k = 0; k < nswap; ++k) {
            const int pe = t.recv_pe[k];
            if (pe == border_rank) continue;
            const std::size_t offset = (border_rank * stride + t.recv_off[k]) * row_bytes;
            comm::send_on_stream(buf_send + offset, buf_recv + offset,
                                 static_cast<std::size_t>(recvnum[k]) * row_bytes, pe,
                                 border_stream);
        }
        dushmemx_barrier_all_on_stream(border_stream);
        if (hipStreamSynchronize(border_stream) != hipSuccess)
            throw std::runtime_error("backward barrier stream sync failed");

        // accumulate：索引构造与正向 gather 完全相同（属主行号 + 段内 v 前缀）。
        std::vector<int> idx(slots, -1);
        for (int j = 0; j < nswap; ++j) {
            const std::size_t base = t.send_pe[j] * stride + t.send_off[j];
            for (int k = 0; k < sendnum[j]; ++k)
                idx[base + k] = sendlist[j][k];
        }
        upload_idx(idx);
        launch(accumulate_rows, elems);
        rc = hipGetLastError();
        if (rc != hipSuccess) throw std::runtime_error("accumulate launch failed");

        // 与 border_op 一致：有交换才清零 ghost 行。
        if (nswap > 0 && nghost > 0) {
            rc = hipMemsetAsync(g1 + static_cast<std::size_t>(nlocal) * cols, 0,
                                static_cast<std::size_t>(nghost) * cols * sizeof(float),
                                border_stream);
            if (rc != hipSuccess) throw std::runtime_error("ghost zeroing failed");
        }
        dushmemx_barrier_all_on_stream(border_stream);
        if (hipStreamSynchronize(border_stream) != hipSuccess)
            throw std::runtime_error("backward final stream sync failed");
        return 0;
    } catch (const std::exception& error) { return fail(error); }
}

int ds_border_close() {
    if (!border_initialized) return 0;
    try {
        if (border_stream) hipStreamSynchronize(border_stream);
        if (buf_send) dushmem::mem::free(buf_send);
        if (buf_recv) dushmem::mem::free(buf_recv);
        if (border_scratch) dushmem::mem::free(border_scratch);
        buf_send = buf_recv = nullptr;
        border_scratch = nullptr;
        cap_bytes = stride_rows = row_bytes_saved = 0;
        if (dev_idx) { hipFree(dev_idx); dev_idx = nullptr; idx_slots = 0; }
        if (border_stream) { hipStreamDestroy(border_stream); border_stream = nullptr; }
        border_initialized = false;
        dushmem::utils::finalize();
        return 0;
    } catch (const std::exception& error) { return fail(error); }
}

const char* ds_border_error() {
    return border_fallback ? border_fallback : border_error.c_str();
}

}  // extern "C"
