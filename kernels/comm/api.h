#pragma once

// 通信算子的公共接口：DUSHMEM 的 put/get 以 send/recv 的名字对外。
// send 是推，数据从本地流出，写进对端 PE 的对称地址；
// recv 是拉，数据从对端 PE 的对称地址流回，落进本地缓冲区。
//
// 三种发起上下文各一对函数：
//   send / recv               单线程发起，阻塞，主机端或设备端均可调用；
//   send_block / recv_block   设备端 kernel 内调用，块内全部线程同参协同搬运（吞吐首选）；
//   send_on_stream / recv_on_stream   主机端在 HIP stream 上异步发起。
//
// 参数方向与完成语义沿用算子层 comm.h：
//   send 的 dest 在对端 PE 上，source 在本地；返回后 source 可覆写，
//   对端可见性要 dushmem_quiet() 或 barrier 兜底；
//   recv 的 source 在对端 PE 上，dest 在本地；返回即数据已落入本地。
// 远端地址必须来自对称堆（dushmem_malloc / dushmem::mem 的分配）或注册缓冲区。

#include "comm.h"

namespace comm {

// 推：本地 source 的 bytes 字节写入 pe 的对称地址 dest。
HIP_HOST_DEVICE inline void send(void* dest, const void* source, std::size_t bytes, int pe) {
    put(dest, source, bytes, pe);
}

// 拉：pe 的对称地址 source 的 bytes 字节读回本地 dest。
HIP_HOST_DEVICE inline void recv(void* dest, const void* source, std::size_t bytes, int pe) {
    get(dest, source, bytes, pe);
}

// 设备端块协同推：kernel 内大批量传输用它，整块线程并行搬运；
// 块内所有线程必须以相同参数调用。
HIP_DEVICE inline void send_block(void* dest, const void* source, std::size_t bytes, int pe) {
    put_block(dest, source, bytes, pe);
}

// 设备端块协同拉。
HIP_DEVICE inline void recv_block(void* dest, const void* source, std::size_t bytes, int pe) {
    get_block(dest, source, bytes, pe);
}

// 主机端异步推：排入 stream 执行，完成点靠 dushmemx_quiet_on_stream(stream) 或流同步。
inline void send_on_stream(void* dest, const void* source, std::size_t bytes, int pe,
                           hipStream_t stream) {
    put_on_stream(dest, source, bytes, pe, stream);
}

// 主机端异步拉。
inline void recv_on_stream(void* dest, const void* source, std::size_t bytes, int pe,
                           hipStream_t stream) {
    get_on_stream(dest, source, bytes, pe, stream);
}

}  // namespace comm
