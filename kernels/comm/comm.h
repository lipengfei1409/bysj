#pragma once

// DUSHMEM 单向 RMA 算子：put（把本地数据推到对端 PE）与 get（把对端数据拉回本地）。
// 本头是算子层，与 C API 一一对应；对外名字（send/recv）在同目录 api.h。
//
//   comm::put / get                dushmem_putmem / dushmem_getmem        阻塞，主机/设备端可调
//   comm::put_block / get_block     dushmemx_putmem_block / getmem_block   设备端，块协同
//   comm::put_on_stream / ...      dushmemx_putmem_on_stream / ...        主机端，stream 异步
//
// 方向约定（「RMA 阻塞接口」页）：
//   put：dest 在目标 PE 上，source 在本地；
//   get：dest 在本地，source 在目标 PE 上。
// 远端地址必须来自 dushmem_malloc 的对称堆（或 dushmemx_buffer_register 注册的缓冲区），
// 否则远端访问非法（对应 RMA 一侧返回 protection error 的调试条目）。
//
// 完成语义（「内存序保证」页）：
//   put 返回只代表本地 source 已可覆写，对端可见性要 dushmem_quiet() 或 barrier 兜底；
//   get 返回即数据已落入本地 dest；
//   *_on_stream 的完成点是 dushmemx_quiet_on_stream(stream) 或该流自身的同步。
//
// put_block / get_block 是设备端块协同调用：块内所有线程必须以相同参数调用
// （「线程块并行远端写」示例页的规则），由整块线程并行搬运；大批量在 kernel 内
// 传输走这对，吞吐远高于单线程发起的 put/get。

#include <dushmem.h>
#include <dushmemx.h>

#include <cstddef>

#ifndef HIP_HOST_DEVICE
#if defined(__HIPCC__)
#define HIP_HOST_DEVICE __host__ __device__
#else
#define HIP_HOST_DEVICE
#endif
#endif

// 设备端专用函数：非 hipcc 下为空，让本头在纯主机编译器里也能被解析（桩测试）。
#ifndef HIP_DEVICE
#if defined(__HIPCC__)
#define HIP_DEVICE __device__
#else
#define HIP_DEVICE
#endif
#endif

namespace comm {

// 单线程发起的整段 put：本地 source 的 bytes 字节推到 pe 的对称地址 dest。
HIP_HOST_DEVICE inline void put(void* dest, const void* source, std::size_t bytes, int pe) {
    dushmem_putmem(dest, source, bytes, pe);
}

// 单线程发起的整段 get：pe 的对称地址 source 的 bytes 字节拉回本地 dest。
HIP_HOST_DEVICE inline void get(void* dest, const void* source, std::size_t bytes, int pe) {
    dushmem_getmem(dest, source, bytes, pe);
}

// 设备端块协同 put：块内全部线程以同一参数调用，整块线程并行搬运。
HIP_DEVICE inline void put_block(void* dest, const void* source, std::size_t bytes, int pe) {
    dushmemx_putmem_block(dest, source, bytes, pe);
}

// 设备端块协同 get：同一规则，整块并行读取。
HIP_DEVICE inline void get_block(void* dest, const void* source, std::size_t bytes, int pe) {
    dushmemx_getmem_block(dest, source, bytes, pe);
}

// 主机端 stream 异步 put：操作排入 stream，完成点用 quiet_on_stream 或流同步。
inline void put_on_stream(void* dest, const void* source, std::size_t bytes, int pe,
                          hipStream_t stream) {
    dushmemx_putmem_on_stream(dest, source, bytes, pe, stream);
}

// 主机端 stream 异步 get。
inline void get_on_stream(void* dest, const void* source, std::size_t bytes, int pe,
                          hipStream_t stream) {
    dushmemx_getmem_on_stream(dest, source, bytes, pe, stream);
}

}  // namespace comm
