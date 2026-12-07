"""Python 管理 DUSHMEM/MPI 的预热、计时、校验和结果对比。

    python3 tools/dushmem/dushmem_bench.py --dry-run
    python3 tools/dushmem/dushmem_bench.py --calibrate-peak
    python3 tools/dushmem/dushmem_bench.py --np 2 --peak-gbps "$PEAK_GBPS" --dushmem-root /opt/dtk/dushmem
    python3 tools/dushmem/dushmem_bench.py --plot-only path/to/results.json --peak-gbps "$PEAK_GBPS"
    python3 tools/dushmem/dushmem_bench.py --mpi-only --np 4 --pattern ring
    python3 tools/dushmem/dushmem_bench.py --np 2 --modes device-put,rccl-put --peak-gbps "$PEAK_GBPS"

C++ 只提供共享库通信接口。所有计时使用 Python perf_counter_ns，包含
Python/ctypes 调度、kernel 启动和每轮完成屏障，不能视为纯互连延迟。
MPI 基线使用主机内存，pair 与 DUSHMEM 同为单向发送，get 对照反向发送。
RCCL 测量 ncclSend/ncclRecv 点对点带宽（--modes rccl-put,rccl-get）：
pair 下推/拉方向与 DUSHMEM 相同，ring 下每个 rank 在同一 group 内
向下一 rank 发送并从上一 rank 接收；unique id 由 rank 0 生成后经 MPI 广播。
默认数据量为 128MiB、256MiB、512MiB、1GiB（默认上限 1GiB，更大可用 --sizes 手动指定）。
--chunk-bytes 默认 256MiB，两种通信均按此分块，速率按完整数据量计算。
--blocks 默认 80（DCU 单卡 CU 数，一次 grid 启动全部并发）；设为 1 即回到单块逐 chunk 传输，
大于 1 时每个 block 搬一个等分切片，测试 dushmemx_putmem_block 多块并发能否重叠。
默认最大数据量 1GiB、window=1 时，每 PE 需要 2GiB 主机缓冲和 2GiB 设备对称缓冲。
临时数据生成和校验按 1MiB 分块，均在计时外。
默认生成 comparison.png 和 comparison.svg：横轴数据量、左轴利用率%、右轴 GB/s，
MPI 与 DUSHMEM 各一条线。--peak-gbps 必须填写实际参考峰值；--no-plot 可跳过绘图。
--calibrate-peak 单进程实测一对卡的单向可达带宽并打印建议 --peak-gbps：
设备对用 --calibrate-devices（默认 0,1），单次拷贝量用 --calibrate-bytes（默认 1GiB）。
RDC 编译标志默认按手册用 -rdc=true；编译器拒绝时自动依次尝试 -fgpu-rdc、--rdc=true、-rdc
和无标志，也可用 --hip-rdc-flag 直接指定。
"""
from __future__ import annotations

import argparse
import csv
import ctypes as C
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
MODES = ("device-put", "device-get", "stream-put", "stream-get", "device-barrier", "stream-barrier",
         "rccl-put", "rccl-get")
MPI_MODES = ("mpi-host-put", "mpi-host-get", "mpi-barrier")
RCCL_ID_BYTES = 128  # NCCL_UNIQUE_ID_BYTES; rccl_unique_id validates the real sizeof.
DEFAULT_SIZES = "128MiB,256MiB,512MiB,1GiB"
CHECK_BLOCK = 1 << 20  # Keep payload generation and validation temporary storage bounded.
RDC_FALLBACKS = ("-fgpu-rdc", "--rdc=true", "-rdc", "")  # hipcc/dcc dialects differ; manual documents -rdc=true.
CODE_OBJECT_FLAG = "-mcode-object-version=4"  # DUSHMEM libraries ship v4 objects; dcc's default is v5 (user guide).


def parse_size(text):
    match = re.fullmatch(r"\s*(\d+)\s*([kmg]?)(?:i?b)?\s*", text, re.I)
    if not match:
        raise argparse.ArgumentTypeError("size must be e.g. 8, 64K or 1MiB")
    value = int(match[1]) * 1024 ** ("", "k", "m", "g").index(match[2].lower())
    if not 1 <= value <= 2**40:
        raise argparse.ArgumentTypeError("logical message size must be between 1 byte and 1 TiB")
    return value


def positive(text):
    value = int(text)
    if not 1 <= value <= 2**31 - 1:
        raise argparse.ArgumentTypeError("expected a positive 32-bit integer")
    return value


def warmup_count(text):
    return 0 if text == "0" else positive(text)


def positive_float(text):
    value = float(text)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("expected a finite positive number")
    return value


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--np", type=positive, default=2)
    p.add_argument("--pattern", choices=("pair", "ring"), default="pair")
    p.add_argument("--sizes", type=lambda s: sorted(set(parse_size(x) for x in s.split(","))), default=DEFAULT_SIZES)
    p.add_argument("--modes", default="device-put", help="comma-separated modes incl. rccl-put,rccl-get")
    p.add_argument("--iterations", type=positive, default=10)
    p.add_argument("--warmup", type=warmup_count, default=2)
    p.add_argument("--repeats", type=positive, default=3)
    p.add_argument("--chunk-bytes", type=parse_size, default=parse_size("256MiB"),
                   help="same transfer chunk limit for MPI and DUSHMEM; at most INT_MAX")
    p.add_argument("--window", type=positive, default=1)
    p.add_argument("--threads", type=positive, default=256)
    p.add_argument("--blocks", type=positive, default=80,
                   help="device-side grid blocks per message; each block moves one slice in parallel")
    p.add_argument("--peak-gbps", type=positive_float, help="reference one-way GB/s per sender, required for utilization plot")
    p.add_argument("--calibrate-peak", action="store_true",
                   help="measure one-way peer-copy bandwidth (hipMemcpyPeerAsync) and print a suggested --peak-gbps")
    p.add_argument("--calibrate-devices", default="0,1", help="two distinct device ids for --calibrate-peak")
    p.add_argument("--calibrate-bytes", type=parse_size, default=parse_size("1GiB"),
                   help="bytes per timed copy for --calibrate-peak")
    p.add_argument("--plot", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--plot-mode", choices=[m for m in MODES if not m.endswith("barrier")], default="device-put")
    p.add_argument("--plot-only", type=Path, help="plot an existing results.json without MPI/HIP")
    p.add_argument("--mpi-baseline", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--mpi-only", action="store_true")
    p.add_argument("--hipcc", default=os.environ.get("HIPCXX", "hipcc"))
    p.add_argument("--hip-rdc-flag", default="-rdc=true",
                   help="RDC flag for the dushmem build (manual: -rdc=true); rejected spellings fall back automatically")
    p.add_argument("--mpi-cxx", default=os.environ.get("MPICXX", "mpicxx"))
    p.add_argument("--mpi-flags", help="explicit MPI compiler/linker flags for hipcc")
    p.add_argument("--arch", help="optional offload architecture")
    p.add_argument("--dushmem-root", type=Path)
    p.add_argument("--dushmem-lib", type=Path, default=ROOT / "build/dushmem/dushmem.so")
    p.add_argument("--rccl-root", type=Path)
    p.add_argument("--rccl-lib", type=Path, default=ROOT / "build/dushmem/rccl.so")
    p.add_argument("--mpi-lib", type=Path, default=ROOT / "build/dushmem/mpi.so")
    p.add_argument("--launcher", default="mpirun")
    p.add_argument("--launcher-args", default="")
    p.add_argument("--python", default=sys.executable, help="Python executable available on every MPI node")
    p.add_argument("--timeout", type=positive, default=1800)
    p.add_argument("--build-timeout", type=positive, default=300)
    p.add_argument("--output", type=Path)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--build-only", action="store_true")
    p.add_argument("--no-build", action="store_true")
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    return p


def validate(args):
    modes = list(dict.fromkeys(x.strip() for x in args.modes.split(",")))
    if any(x not in MODES for x in modes):
        raise ValueError("invalid DUSHMEM mode")
    if args.np < 2 or (args.pattern == "pair" and args.np != 2):
        raise ValueError("pair requires --np 2; ring requires at least two ranks")
    if args.window > 32768 or args.threads > 1024:
        raise ValueError("window must be <= 32768 and threads <= 1024")
    if args.blocks > 2**31 - 1:
        raise ValueError("blocks must fit the grid dimension (at most 2147483647)")
    if args.mpi_only and not args.mpi_baseline:
        raise ValueError("--mpi-only requires --mpi-baseline")
    if args.plot_only and (not args.plot or args.worker):
        raise ValueError("--plot-only conflicts with --no-plot or --worker")
    if args.no_build and args.build_only:
        raise ValueError("--no-build conflicts with --build-only")
    if 2 * max(args.sizes) * args.window >= 2**63:
        raise ValueError("buffer size overflow")
    if args.chunk_bytes > 2**31 - 1:
        raise ValueError("--chunk-bytes must fit MPI's int count (at most 2147483647)")
    if 2 * args.window * ((max(args.sizes) + args.chunk_bytes - 1) // args.chunk_bytes) > 2**31 - 1:
        raise ValueError("too many outstanding MPI requests; increase chunk size or reduce window")
    if args.plot and not args.plot_only and not args.mpi_only and args.mpi_baseline:
        if args.plot_mode not in modes:
            raise ValueError("--plot-mode must be included in --modes")
        if args.peak_gbps is None and not (args.dry_run or args.build_only or args.worker):
            raise ValueError("utilization plot requires --peak-gbps; use --no-plot to measure without a reference")
    args.modes = ",".join(modes)
    return modes


def bind(lib, name, result, *arguments):
    function = getattr(lib, name)
    function.argtypes, function.restype = list(arguments), result
    return function


class MPI:
    def __init__(self, path):
        self.lib = C.CDLL(str(path), mode=C.RTLD_GLOBAL)
        for name in ("init", "finalize", "rank", "size", "local_rank", "local_size", "barrier", "wait"):
            bind(self.lib, "bm_" + name, C.c_int)
        bind(self.lib, "bm_error", C.c_char_p)
        bind(self.lib, "bm_version", C.c_char_p)
        bind(self.lib, "bm_abort", C.c_int, C.c_int)
        bind(self.lib, "bm_begin", C.c_int, C.c_int)
        bind(self.lib, "bm_max", C.c_int, C.c_double, C.POINTER(C.c_double))
        bind(self.lib, "bm_sum", C.c_int, C.c_int, C.POINTER(C.c_int))
        bind(self.lib, "bm_bcast", C.c_int, C.c_void_p, C.c_size_t, C.c_int)
        for name in ("isend", "irecv"):
            bind(self.lib, "bm_" + name, C.c_int, C.c_void_p, C.c_size_t, C.c_int, C.c_int)

    def initialize(self):
        self.call("init")
        self.rank, self.size = self.lib.bm_rank(), self.lib.bm_size()
        self.local_rank, self.local_size = self.lib.bm_local_rank(), self.lib.bm_local_size()
        if min(self.rank, self.local_rank) < 0 or min(self.size, self.local_size) < 1:
            raise RuntimeError("MPI rank metadata is invalid")

    def call(self, name, *args):
        if getattr(self.lib, "bm_" + name)(*args):
            raise RuntimeError(self.lib.bm_error().decode(errors="replace"))

    def maximum(self, value):
        result = C.c_double()
        self.call("max", value, C.byref(result))
        return result.value


class DUSHMEM:
    def __init__(self, path, mpi, args):
        self.lib = C.CDLL(str(path), mode=C.RTLD_GLOBAL)
        bind(self.lib, "ds_error", C.c_char_p)
        bind(self.lib, "ds_init", C.c_int, C.c_int, C.c_int, C.c_int, C.c_int)
        bind(self.lib, "ds_alloc", C.c_int, C.c_size_t, C.POINTER(C.c_void_p))
        bind(self.lib, "ds_free", C.c_int, C.c_void_p)
        for name in ("copy_in", "copy_out"):
            bind(self.lib, "ds_" + name, C.c_int, C.c_void_p, C.c_void_p, C.c_size_t)
        bind(self.lib, "ds_zero", C.c_int, C.c_void_p, C.c_size_t)
        for name in ("put", "get"):
            bind(self.lib, "ds_" + name, C.c_int, C.c_void_p, C.c_void_p, C.c_size_t, C.c_int, C.c_int)
        for name in ("put_blocks", "get_blocks"):
            bind(self.lib, "ds_" + name, C.c_int, C.c_void_p, C.c_void_p, C.c_size_t, C.c_int, C.c_int)
        bind(self.lib, "ds_barrier", C.c_int, C.c_int)
        for name in ("sync", "close", "device"):
            bind(self.lib, "ds_" + name, C.c_int)
        for name in ("name", "arch", "bus"):
            bind(self.lib, "ds_" + name, C.c_char_p)
        self.call("init", mpi.local_rank, mpi.local_size, args.threads,
                  int(any(x.startswith("device-") for x in args.modes.split(","))))

    def call(self, name, *args):
        if getattr(self.lib, "ds_" + name)(*args):
            raise RuntimeError(self.lib.ds_error().decode(errors="replace"))

    def allocate(self, size):
        ptr = C.c_void_p()
        self.call("alloc", size, C.byref(ptr))
        return ptr.value


class RCCL:
    def __init__(self, path):
        self.lib = C.CDLL(str(path), mode=C.RTLD_GLOBAL)
        bind(self.lib, "rccl_error", C.c_char_p)
        bind(self.lib, "rccl_version", C.c_char_p)
        bind(self.lib, "rccl_unique_id", C.c_int, C.c_void_p, C.c_size_t)
        bind(self.lib, "rccl_init", C.c_int, C.c_int, C.c_int, C.c_void_p, C.c_size_t, C.c_int)
        bind(self.lib, "rccl_send", C.c_int, C.c_void_p, C.c_size_t, C.c_int)
        bind(self.lib, "rccl_recv", C.c_int, C.c_void_p, C.c_size_t, C.c_int)
        for name in ("group_start", "group_end", "sync", "close"):
            bind(self.lib, "rccl_" + name, C.c_int)

    def call(self, name, *args):
        if getattr(self.lib, "rccl_" + name)(*args):
            raise RuntimeError(self.lib.rccl_error().decode(errors="replace"))


def chunks(size, limit):
    for offset in range(0, size, limit):
        yield offset, min(limit, size - offset)


def payload(owner, epoch, size, offset=0):
    # Independent position-labelled blocks permit bounded-memory generation of
    # arbitrary slices while still detecting permutations of message chunks.
    parts = []
    end = offset + size
    while offset < end:
        index, inside = divmod(offset, CHECK_BLOCK)
        length = min(end - offset, CHECK_BLOCK - inside)
        block = hashlib.shake_256(f"{owner}:{epoch}:{index}".encode()).digest(inside + length)
        parts.append(block[inside:])
        offset += length
    return b"".join(parts)


def endpoints(mode, rank, size, pattern):
    if pattern == "ring":
        return True, True, (rank + 1) % size, (rank - 1) % size
    sender = 1 if mode.endswith("get") else 0
    return rank == sender, rank == 1 - sender, 1 - rank, 1 - rank


def measure(args, mpi, dus, rcc, mode, size, host_src, host_dst, dev_src, dev_dst, case):
    """All benchmark loops and timing live here, not in any shared library."""
    is_mpi, barrier = mode.startswith("mpi-"), mode.endswith("barrier")
    n = size * args.window
    transfer_chunks = list(chunks(size, args.chunk_bytes))
    send, receive, dest, owner = endpoints(mode, mpi.rank, mpi.size, args.pattern)
    host_s, host_d = C.addressof(host_src), C.addressof(host_dst)
    device_api = int(mode.startswith("device-"))
    active = args.pattern == "ring" or mpi.rank == 0
    peer = 1 if args.pattern == "pair" else ((mpi.rank - 1) % mpi.size if mode.endswith("get") else (mpi.rank + 1) % mpi.size)

    def prepare(epoch):
        if n:
            for offset, length in chunks(n, CHECK_BLOCK):
                data = payload(mpi.rank, epoch, length, offset)
                C.memmove(host_s + offset, data, length)
            C.memset(host_d, 0, n)
            if not is_mpi:
                dus.call("copy_in", dev_src, host_s, n)
                dus.call("zero", dev_dst, n)
                dus.call("sync")
        mpi.call("barrier")

    def one_round():
        if is_mpi:
            if not barrier:
                mpi.call("begin", args.window * len(transfer_chunks) * 2)
                for slot in range(args.window):
                    for chunk_offset, length in transfer_chunks:
                        offset = size * slot + chunk_offset
                        # Same-tag messages from one sender preserve posting order;
                        # chunking therefore does not exhaust MPI_TAG_UB.
                        if receive:
                            mpi.call("irecv", host_d + offset, length, owner, slot)
                        if send:
                            mpi.call("isend", host_s + offset, length, dest, slot)
                mpi.call("wait")
            mpi.call("barrier")
        elif mode.startswith("rccl-"):
            if not barrier:
                # Both endpoints participate: senders call ncclSend and receivers
                # ncclRecv. One group per rank per round lets the batch progress.
                rcc.call("group_start")
                for slot in range(args.window):
                    for chunk_offset, length in transfer_chunks:
                        offset = size * slot + chunk_offset
                        if send:
                            rcc.call("send", dev_src + offset, length, dest)
                        if receive:
                            rcc.call("recv", dev_dst + offset, length, owner)
                rcc.call("group_end")
            rcc.call("sync")
            mpi.call("barrier")
        else:
            if not barrier and active:
                if args.blocks > 1 and device_api:
                    # One grid launch: every block moves one slice of the whole
                    # message, so concurrent putmem_block calls can overlap.
                    for slot in range(args.window):
                        offset = size * slot
                        dus.call("get_blocks" if mode.endswith("get") else "put_blocks",
                                 dev_dst + offset, dev_src + offset, size, peer, args.blocks)
                else:
                    for slot in range(args.window):
                        for chunk_offset, length in transfer_chunks:
                            offset = size * slot + chunk_offset
                            dus.call("get" if mode.endswith("get") else "put",
                                     dev_dst + offset, dev_src + offset, length, peer, device_api)
            dus.call("barrier", device_api)
            dus.call("sync")  # completed round, matching MPI Waitall + Barrier

    def check(epoch):
        if n:
            if not is_mpi:
                dus.call("copy_out", host_d, dev_dst, n)
            expected_owner = owner
            receiver = receive
            if not is_mpi and args.pattern == "pair":
                receiver = mpi.rank == (0 if mode.endswith("get") else 1)
                expected_owner = 1 if mode.endswith("get") else 0
            bad = 0
            for offset, length in chunks(n, CHECK_BLOCK):
                expected = payload(expected_owner, epoch, length, offset) if receiver else bytes(length)
                if C.string_at(host_d + offset, length) != expected:
                    bad = 1
                    break
            total = C.c_int()
            mpi.call("sum", bad, C.byref(total))
            if total.value:
                raise RuntimeError(f"{mode}/{size}: byte validation failed on {total.value} ranks")
        mpi.call("barrier")

    epoch = case * (args.repeats + 1)
    prepare(epoch)
    one_round()  # correctness preflight, including --warmup 0
    for _ in range(args.warmup):
        one_round()
    check(epoch)
    samples = []
    for repeat in range(args.repeats):
        epoch += 1
        prepare(epoch)
        start = time.perf_counter_ns()
        for _ in range(args.iterations):
            one_round()
        elapsed_us = (time.perf_counter_ns() - start) / 1000 / args.iterations
        samples.append(mpi.maximum(elapsed_us))
        check(epoch)
    elapsed = statistics.median(samples)
    if not math.isfinite(elapsed) or elapsed <= 0:
        raise RuntimeError("invalid timer result")
    gbps = size * args.window / elapsed / 1000 if not barrier else 0.0
    # Rows record the slicing actually used: the multi-block path covers the
    # message with args.blocks slices; every other mode follows --chunk-bytes.
    if args.blocks > 1 and device_api and not barrier:
        chunk_record, chunks_record = (size + args.blocks - 1) // args.blocks, args.blocks
    else:
        chunk_record, chunks_record = args.chunk_bytes, len(transfer_chunks)
    return dict(mode=mode, pattern=args.pattern, npes=mpi.size, bytes=size, window=args.window,
                chunk_bytes=chunk_record, chunks_per_message=chunks_record, blocks=args.blocks,
                iterations=args.iterations, repeats=args.repeats, round_us=elapsed,
                amortized_message_us=None if barrier else elapsed / args.window,
                per_sender_GBps=gbps, aggregate_GBps=gbps * (1 if args.pattern == "pair" else mpi.size),
                utilization_pct=None if barrier or args.peak_gbps is None else 100 * gbps / args.peak_gbps,
                samples_round_us=samples, correct=True)


def worker(args, modes):
    mpi = None
    try:
        mpi = MPI(args.mpi_lib)
        mpi.initialize()
        if mpi.size != args.np:
            raise RuntimeError("launched MPI rank count differs from --np")
        dus = None if args.mpi_only else DUSHMEM(args.dushmem_lib, mpi, args)
        selected = ([] if args.mpi_only else modes) + (list(MPI_MODES) if args.mpi_baseline else [])
        rcc = RCCL(args.rccl_lib) if any(m.startswith("rccl-") for m in selected) else None
        if rcc:
            ident = C.create_string_buffer(RCCL_ID_BYTES)
            if mpi.rank == 0:
                rcc.call("unique_id", ident, RCCL_ID_BYTES)
            mpi.call("bcast", ident, RCCL_ID_BYTES, 0)
            # Collective: every rank enters rccl_init with the same broadcast id.
            rcc.call("init", mpi.rank, mpi.size, ident, RCCL_ID_BYTES, mpi.local_rank)
        metadata = dict(rank=mpi.rank, local_rank=mpi.local_rank, host=socket.gethostname(),
                        mpi_version=mpi.lib.bm_version().decode(errors="replace"))
        if dus:
            metadata.update(device=dus.lib.ds_device(), name=dus.lib.ds_name().decode(),
                            arch=dus.lib.ds_arch().decode(), pci_bus=dus.lib.ds_bus().decode())
        if rcc:
            metadata.update(rccl_version=rcc.lib.rccl_version().decode(errors="replace"))
        for rank in range(mpi.size):
            if rank == mpi.rank:
                print("BENCH_DEVICE " + json.dumps(metadata), flush=True)
            mpi.call("barrier")
        capacity = max(args.sizes) * args.window
        host_src, host_dst = C.create_string_buffer(capacity), C.create_string_buffer(capacity)
        dev_src = dus.allocate(capacity) if dus else None
        dev_dst = dus.allocate(capacity) if dus else None
        case = 0
        for mode in selected:
            for size in ([0] if mode.endswith("barrier") else args.sizes):
                case += 1
                row = measure(args, mpi, dus, rcc, mode, size, host_src, host_dst, dev_src, dev_dst, case)
                if mpi.rank == 0:
                    print("BENCH_RESULT " + json.dumps(row), flush=True)
        if rcc:
            rcc.call("close")
        if dus:
            dus.call("free", dev_dst)
            dus.call("free", dev_src)
            dus.call("close")
        mpi.call("finalize")
        return 0
    except BaseException as exc:
        print(f"worker failed: {exc}", file=sys.stderr, flush=True)
        if mpi:
            mpi.lib.bm_abort(1)
        return 1


def find_install(explicit):
    roots = [explicit] if explicit else [Path(os.environ[k]) for k in
            ("DUSHMEM_HOME", "DUSHMEM_DIR", "DTK_ROOT", "ROCM_PATH") if os.environ.get(k)] + [Path("/opt/dtk/dushmem"), Path("/opt/dtk"), Path("/opt/rocm")]
    for root in roots:
        for prefix in (root.expanduser().resolve(), root.expanduser().resolve() / "dushmem"):
            inc = prefix / "include"
            for lib in (prefix / "lib", prefix / "lib64"):
                if all((inc / x).is_file() for x in ("dushmem.h", "dushmemx.h")) and (lib / "libdushmem_host.so").is_file() and (lib / "libdushmem_device.a").is_file():
                    return inc, lib
    raise FileNotFoundError("DUSHMEM install not found; pass --dushmem-root")


def find_rccl(explicit):
    """Locate rccl.h/nccl.h and librccl.so; returns (include, lib) with None entries allowed."""
    roots = [explicit] if explicit else [Path(os.environ[k]) for k in
             ("RCCL_ROOT", "DTK_ROOT", "ROCM_PATH") if os.environ.get(k)] + [Path("/opt/dtk"), Path("/opt/rocm")]
    include = lib = None
    for root in roots:
        base = root.expanduser().resolve()
        for prefix in (base, base / "rccl"):
            for name in ("rccl.h", "nccl.h"):
                if include is None and (prefix / "include" / name).is_file():
                    include = prefix / "include"
            for directory in ("lib", "lib64"):
                if lib is None and (prefix / directory / "librccl.so").is_file():
                    lib = prefix / directory
        if include and lib:
            break
    return include, lib


def mpi_flags(wrapper, explicit):
    if explicit is not None:
        return shlex.split(explicit)
    def query(flag):
        return subprocess.run([wrapper, flag], capture_output=True, text=True, timeout=20)
    compile_flags, link_flags = query("--showme:compile"), query("--showme:link")
    if compile_flags.returncode == link_flags.returncode == 0:
        return shlex.split(compile_flags.stdout) + shlex.split(link_flags.stdout)
    result = query("-show")
    if result.returncode == 0 and len(shlex.split(result.stdout)) > 1:
        return shlex.split(result.stdout)[1:]
    raise RuntimeError("cannot query MPI wrapper; supply --mpi-flags")


def build_commands(args, include=None, lib=None, flags=(), rdc_flag="-rdc=true",
                   rccl_include=None, rccl_lib_dir=None):
    # The MPI wrapper already provides its own flags; no duplicate host compiler flags.
    commands = [[args.mpi_cxx, "-O3", "-std=c++17", "-shared", "-fPIC", str(HERE / "mpi.cpp"), "-o", str(args.mpi_lib)]]
    if not args.mpi_only:
        # -DHIP_ENABLE_WARP_SYNC_BUILTINS: the DUSHMEM device headers call warp
        # intrinsics (__shfl_sync, __activemask, __match_all_sync, __all_sync)
        # that HIP only exposes with this define (user guide's compile line).
        commands.append([args.hipcc, "-O3", "-std=c++17", "-shared", "-fPIC",
                         "-DHIP_ENABLE_WARP_SYNC_BUILTINS",
                         *([rdc_flag] if rdc_flag else []),
                         *([f"--offload-arch={args.arch}"] if args.arch else []),
                         str(HERE / "dushmem.cpp"), f"-I{include}", *flags,
                         f"-L{lib}", f"-Wl,-rpath,{lib}", "-ldushmem_host", "-ldushmem_device",
                         "-o", str(args.dushmem_lib)])
        # rccl.cpp holds no kernels, so the RDC flag is deliberately absent.
        commands.append([args.hipcc, "-O3", "-std=c++17", "-shared", "-fPIC",
                         str(HERE / "rccl.cpp"),
                         *([f"-I{rccl_include}"] if rccl_include else []),
                         *([f"-L{rccl_lib_dir}", f"-Wl,-rpath,{rccl_lib_dir}"] if rccl_lib_dir else []),
                         "-lrccl", "-o", str(args.rccl_lib)])
    return commands


def run_command(args, modes):
    launcher_args = shlex.split(args.launcher_args)
    # Open MPI >= 5 (prterun) refuses to launch as root; DCU containers usually
    # run as root, so pass the override automatically.
    if os.geteuid() == 0 and Path(args.launcher).name in ("mpirun", "mpiexec", "prterun") \
            and "--allow-run-as-root" not in launcher_args:
        launcher_args.append("--allow-run-as-root")
    command = [args.launcher, *launcher_args, "-n", str(args.np),
               args.python, str(Path(__file__).resolve()), "--worker", "--np", str(args.np),
               "--mpi-lib", str(args.mpi_lib), "--dushmem-lib", str(args.dushmem_lib),
               "--rccl-lib", str(args.rccl_lib),
               "--pattern", args.pattern, "--sizes", ",".join(map(str, args.sizes)), "--modes", ",".join(modes),
               "--iterations", str(args.iterations), "--warmup", str(args.warmup), "--repeats", str(args.repeats),
               "--window", str(args.window), "--threads", str(args.threads), "--blocks", str(args.blocks),
               "--chunk-bytes", str(args.chunk_bytes), "--no-plot"]
    if args.mpi_only:
        command.append("--mpi-only")
    if not args.mpi_baseline:
        command.append("--no-mpi-baseline")
    if args.peak_gbps is not None:
        command += ["--peak-gbps", str(args.peak_gbps)]
    return command


def run_logged(command, path, timeout, env):
    with path.open("w") as log:
        proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        try:
            code = proc.wait(timeout=timeout)
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            raise RuntimeError(f"job timed out/interrupted; see {path}") from None
    if code:
        raise RuntimeError(f"command exited {code}; see {path}")


def build_with_fallback(args, out, env, commands, rdc_candidates, inc, lib, flags, only_dushmem=False):
    """Run the build commands, retrying two documented dcc quirks: an RDC flag
    spelling the compiler rejects outright, and the amdgcn-link failure caused
    by the code-object version mismatch between our objects and the v4 DUSHMEM
    libraries (fix: -mcode-object-version=4, per the user guide).

    Returns the commands that were actually run successfully."""
    used = []
    for index, build in enumerate(commands):
        if only_dushmem and not any(str(part).endswith("dushmem.cpp") for part in build):
            continue
        Path(build[-1]).parent.mkdir(parents=True, exist_ok=True)
        log_path = out / f"build-{index}.log"
        is_dushmem = any(str(part).endswith("dushmem.cpp") for part in build)
        attempts = []
        for rdc in (rdc_candidates if is_dushmem else [rdc_candidates[0]]):
            command = build if rdc == rdc_candidates[0] else build_commands(args, inc, lib, flags, rdc)[index]
            attempts.append((command, rdc))
        while attempts:
            command, rdc = attempts.pop(0)
            print("BUILD:", shlex.join(command), flush=True)
            try:
                run_logged(command, log_path, args.build_timeout, env)
            except RuntimeError:
                text = log_path.read_text()
                rejected = rdc and any(m in text for m in ("unknown argument", "unknown option", "unrecognized")) and rdc in text
                if rejected:
                    print(f"compiler rejected '{rdc}'; trying the next RDC flag spelling", flush=True)
                    continue
                conflict = CODE_OBJECT_FLAG not in command and any(
                    m in text for m in ("amdgcn-link", "code_object_version", "code object version", "conflicting"))
                if conflict:
                    print(f"amdgcn-link failed; retrying with {CODE_OBJECT_FLAG} "
                          "(DUSHMEM libraries ship v4 code objects)", flush=True)
                    attempts.insert(0, (command + [CODE_OBJECT_FLAG], rdc))
                    continue
                raise
            used.append(command)
            break
        else:
            raise RuntimeError(f"every RDC flag spelling was rejected; inspect {log_path}")
    return used


def parse_results(text, args, modes):
    rows, devices = [], []
    for line in text.splitlines():
        if line.startswith("BENCH_RESULT "):
            rows.append(json.loads(line[len("BENCH_RESULT "):]))
        elif line.startswith("BENCH_DEVICE "):
            devices.append(json.loads(line[len("BENCH_DEVICE "):]))
    selected = ([] if args.mpi_only else modes) + (list(MPI_MODES) if args.mpi_baseline else [])
    expected = {(m, n) for m in selected for n in ([0] if m.endswith("barrier") else args.sizes)}
    keys = [(r["mode"], r["bytes"]) for r in rows]
    if set(keys) != expected or len(keys) != len(expected):
        raise RuntimeError("incomplete/duplicate benchmark rows; inspect run.log and disable MPI line prefixes")
    if sorted(d["rank"] for d in devices) != list(range(args.np)):
        raise RuntimeError("missing rank metadata")
    for r in rows:
        if (r.get("npes"), r.get("pattern"), r.get("window"), r.get("iterations"), r.get("repeats"),
                r.get("blocks", 1)) != (args.np, args.pattern, args.window, args.iterations, args.repeats, args.blocks) \
                or r.get("correct") is not True:
            raise RuntimeError("result configuration/correctness mismatch")
        if args.blocks > 1 and r["mode"] in ("device-put", "device-get"):
            expected_chunk = (r["bytes"] + args.blocks - 1) // args.blocks
            expected_chunks = args.blocks
        else:
            expected_chunk = args.chunk_bytes
            expected_chunks = (r["bytes"] + args.chunk_bytes - 1) // args.chunk_bytes
        if r.get("chunk_bytes") != expected_chunk or r.get("chunks_per_message") != expected_chunks:
            raise RuntimeError("result chunk configuration mismatch")
        samples = r.get("samples_round_us", [])
        if len(samples) != args.repeats or any(not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0 for v in samples):
            raise RuntimeError("invalid timing samples")
        if not isinstance(r.get("round_us"), (int, float)) or not math.isfinite(r["round_us"]) or r["round_us"] <= 0:
            raise RuntimeError("invalid round time")
    return rows, devices


def compare_rows(rows):
    reference = {(r["mode"], r["bytes"]): r for r in rows if r["mode"].startswith("mpi-")}
    compared = []
    for row in rows:
        if row["mode"].startswith("mpi-"):
            continue
        base_mode = "mpi-barrier" if row["mode"].endswith("barrier") else ("mpi-host-get" if row["mode"].endswith("get") else "mpi-host-put")
        base = reference.get((base_mode, row["bytes"]))
        if base is None:
            continue
        # Field names are protocol-neutral: the row's mode names DUSHMEM or RCCL.
        compared.append(dict(mode=row["mode"], baseline=base_mode, bytes=row["bytes"], window=row["window"],
                             protocol_us=row["round_us"], mpi_us=base["round_us"],
                             latency_ratio=row["round_us"] / base["round_us"],
                             protocol_GBps=row["per_sender_GBps"], mpi_GBps=base["per_sender_GBps"],
                             bandwidth_ratio=None if base["per_sender_GBps"] == 0 else row["per_sender_GBps"] / base["per_sender_GBps"],
                             protocol_utilization_pct=row["utilization_pct"], mpi_utilization_pct=base["utilization_pct"]))
    return compared


def write_csv(path, rows):
    if rows:
        columns = [k for k in rows[0] if k != "samples_round_us"]
        with path.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)


def plot_series(rows, mode):
    baseline = "mpi-host-get" if mode.endswith("get") else "mpi-host-put"
    # When the plotted mode is RCCL itself, it already is the RCCL curve.
    rccl_mode = None if mode.startswith("rccl-") else ("rccl-get" if mode.endswith("get") else "rccl-put")
    indexed = {}
    for row in rows:
        if row.get("mode") not in (mode, baseline, rccl_mode) or row.get("bytes", 0) <= 0:
            continue
        key = row["mode"], row["bytes"]
        if key in indexed:
            raise ValueError("duplicate plot data points")
        value = row.get("per_sender_GBps")
        if row.get("correct") is not True or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError("plot requires validated, finite positive throughput data")
        indexed[key] = row
    sizes = sorted(n for m, n in indexed if m == mode)
    if not sizes or set(sizes) != {n for m, n in indexed if m == baseline}:
        raise ValueError(f"plot requires matching {mode} and {baseline} payload sizes")
    # RCCL is an optional third curve: absent is fine, partial data is not.
    rccl_sizes = {n for m, n in indexed if m == rccl_mode}
    if rccl_sizes and rccl_sizes != set(sizes):
        raise ValueError(f"plot requires matching {mode} and {rccl_mode} payload sizes")
    selected = [indexed[m, n] for n in sizes for m in (mode, baseline)]
    # --blocks governs device-side slicing (blocks>1 records per-block slices);
    # with blocks=1 all rows share --chunk-bytes, checked per row in parse_results.
    contexts = {(r.get("pattern"), r.get("npes"), r.get("window"), r.get("blocks", 1)) for r in selected}
    if len(contexts) != 1:
        raise ValueError("plot data have mismatched patterns, rank counts, windows or block counts")
    rccl = [indexed[rccl_mode, n]["per_sender_GBps"] for n in sizes] if rccl_sizes else None
    return sizes, [indexed[mode, n]["per_sender_GBps"] for n in sizes], [indexed[baseline, n]["per_sender_GBps"] for n in sizes], rccl, selected[0]


def plot_backend():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError("plotting needs matplotlib: python3 -m pip install matplotlib; or use --no-plot") from exc
    return plt


def size_label(size):
    for unit, scale in (("GiB", 2**30), ("MiB", 2**20), ("KiB", 2**10)):
        if size >= scale:
            return f"{size / scale:g} {unit}"
    return f"{size} B"


def plot_results(rows, mode, peak_gbps, output):
    if peak_gbps is None or not math.isfinite(peak_gbps) or peak_gbps <= 0:
        raise ValueError("--peak-gbps (or a saved reference peak) is required for the utilization axis")
    sizes, dus, mpi, rccl, context = plot_series(rows, mode)
    plt = plot_backend()
    label = "RCCL" if mode.startswith("rccl-") else "DUSHMEM"
    with plt.rc_context({"font.size": 11, "axes.spines.top": False, "figure.facecolor": "white"}):
        fig, left = plt.subplots(figsize=(10.5, 5.8))
        try:
            # Each curve has two equivalent units. A secondary-axis transform
            # prevents inconsistent auto-scaling or drawing duplicate curves.
            left.plot(sizes, [100 * v / peak_gbps for v in mpi], "s-", color="#e58b24", linewidth=2.2,
                      markersize=6, label="MPI (host memory)")
            left.plot(sizes, [100 * v / peak_gbps for v in dus], "o-", color="#2878b5", linewidth=2.2,
                      markersize=6, label=f"{label} ({mode})")
            if rccl:
                left.plot(sizes, [100 * v / peak_gbps for v in rccl], "^-", color="#59a14f", linewidth=2.2,
                          markersize=6, label="RCCL (point-to-point)")
            left.set_xscale("log", base=2)
            left.set_xticks(sizes)
            left.set_xticklabels([size_label(n) for n in sizes])
            left.minorticks_off()
            left.set_xlabel("Transfer data size per message")
            left.set_ylabel("Bandwidth utilization (%)")
            peaks = [max(dus + mpi) / peak_gbps] + ([max(rccl) / peak_gbps] if rccl else [])
            left.set_ylim(0, max(105, max(peaks) * 115))
            left.grid(axis="both", alpha=0.22)
            right = left.secondary_yaxis("right", functions=(lambda u: u * peak_gbps / 100,
                                                            lambda speed: speed * 100 / peak_gbps))
            right.set_ylabel("Transfer speed (GB/s per sender)")
            left.legend(loc="best", frameon=False)
            protocols = "MPI vs " + label + (" vs RCCL" if rccl and label != "RCCL" else "")
            left.set_title(f"{protocols} | {context.get('pattern')} | {context.get('npes')} ranks")
            fig.text(0.5, 0.025, f"Reference: {peak_gbps:g} GB/s/sender; window={context.get('window')}. "
                     "Python wall-clock timing includes completion barrier.", ha="center", fontsize=9, color="#555555")
            fig.tight_layout(rect=(0, 0.06, 1, 1))
            output = Path(output)
            output.mkdir(parents=True, exist_ok=True)
            paths = [output / "comparison.png", output / "comparison.svg"]
            for path in paths:
                fig.savefig(path, dpi=180, bbox_inches="tight")
        finally:
            plt.close(fig)
    return paths


def calibrate_peak(args):
    """Single-process hipMemcpyPeerAsync measurement of one-way link bandwidth."""
    if args.worker or args.plot_only or args.build_only or args.dry_run or args.mpi_only:
        raise RuntimeError("--calibrate-peak runs standalone; drop --worker/--plot-only/--build-only/--dry-run/--mpi-only")
    lib_path = args.dushmem_lib.expanduser().resolve()
    if not lib_path.is_file():
        if args.no_build:
            raise FileNotFoundError(f"shared library not found: {lib_path}")
        if not shutil.which(args.hipcc):
            raise FileNotFoundError("hipcc not found")
        inc, lib = find_install(args.dushmem_root)
        flags = mpi_flags(args.mpi_cxx, args.mpi_flags)
        rdc_candidates = [args.hip_rdc_flag] + [f for f in RDC_FALLBACKS if f != args.hip_rdc_flag]
        commands = build_commands(args, inc, lib, flags, rdc_candidates[0])
        if not any(any(str(p).endswith("dushmem.cpp") for p in c) for c in commands):
            raise RuntimeError("dushmem build command missing")
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        out = (ROOT / "test-results" / f"dushmem-calib-{stamp}").expanduser().resolve()
        out.mkdir(parents=True, exist_ok=False)
        build_with_fallback(args, out, dict(os.environ), commands, rdc_candidates, inc, lib, flags, only_dushmem=True)
        print(f"Calibration build log: {out}")
    devices = [int(x) for x in str(args.calibrate_devices).split(",")]
    if len(devices) != 2 or devices[0] == devices[1]:
        raise ValueError("--calibrate-devices needs two distinct device ids, e.g. 0,1")
    count = bind(C.CDLL(str(lib_path)), "ds_count_devices", C.c_int)()
    if count < 2:
        raise RuntimeError(f"calibration needs at least 2 devices, found {count}")
    if not all(0 <= d < count for d in devices):
        raise ValueError(f"device ids must be within 0..{count - 1}")
    lib = C.CDLL(str(lib_path))
    peer_access = bind(lib, "ds_peer_access", C.c_int, C.c_int, C.c_int)
    enable = bind(lib, "ds_peer_enable", C.c_int, C.c_int, C.c_int)
    malloc = bind(lib, "ds_device_malloc", C.c_void_p, C.c_int, C.c_size_t)
    free = bind(lib, "ds_device_free", None, C.c_int, C.c_void_p)
    copy = bind(lib, "ds_copy_peer", C.c_int, C.c_int, C.c_void_p, C.c_int, C.c_void_p, C.c_size_t)
    for src, dst in ((devices[0], devices[1]), (devices[1], devices[0])):
        enable(src, dst)
    buffers = {d: malloc(d, args.calibrate_bytes) for d in devices}
    if not all(buffers.values()):
        for d, ptr in buffers.items():
            if ptr:
                free(d, ptr)
        raise MemoryError(f"device allocation of {args.calibrate_bytes} bytes failed")

    def direction(src, dst):
        for _ in range(args.warmup):
            if copy(dst, buffers[dst], src, buffers[src], args.calibrate_bytes):
                raise RuntimeError("peer copy failed")
        samples = []
        for _ in range(args.iterations):
            start = time.perf_counter_ns()
            if copy(dst, buffers[dst], src, buffers[src], args.calibrate_bytes):
                raise RuntimeError("peer copy failed")
            samples.append(args.calibrate_bytes / (time.perf_counter_ns() - start))  # bytes/ns == GB/s
        return samples

    results = {(src, dst): direction(src, dst)
               for src, dst in ((devices[0], devices[1]), (devices[1], devices[0]))}
    for d, ptr in buffers.items():
        free(d, ptr)
    direct = peer_access(devices[0], devices[1]) == 1 and peer_access(devices[1], devices[0]) == 1
    print(f"CALIBRATION hipMemcpyPeerAsync {args.calibrate_bytes} bytes per copy, "
          f"warmup {args.warmup} + {args.iterations} timed copies, per-copy GB/s")
    for (src, dst), samples in results.items():
        print(f"  device {src} -> device {dst}: median {statistics.median(samples):.1f} GB/s "
              f"(min {min(samples):.1f}, max {max(samples):.1f})")
    if direct:
        print("Link form: direct peer access.")
    elif 0 in (peer_access(devices[0], devices[1]), peer_access(devices[1], devices[0])):
        print("Link form: no direct peer access; copies stage through host memory.")
    else:
        print("Link form: unknown (peer access query failed).")
    suggestion = max(statistics.median(s) for s in results.values())
    print(f"Suggested --peak-gbps {suggestion:.1f}")
    print(f"Then run: python3 {Path(__file__).name} --np <N> --pattern ring "
          f"--modes device-put,device-get --peak-gbps {suggestion:.1f}")
    return 0


def execute(args, modes):
    if args.plot_only:
        saved = args.plot_only.expanduser().resolve()
        document = json.loads(saved.read_text())
        peak = args.peak_gbps if args.peak_gbps is not None else document.get("peak_GBps_per_sender")
        paths = plot_results(document["results"], args.plot_mode, peak, args.output or saved.parent)
        print("Plots:", ", ".join(map(str, paths)))
        return 0
    args.mpi_lib = args.mpi_lib.expanduser().resolve()
    args.dushmem_lib = args.dushmem_lib.expanduser().resolve()
    args.rccl_lib = args.rccl_lib.expanduser().resolve()
    if args.worker:
        return worker(args, modes)
    command = run_command(args, modes)
    if args.dry_run:
        prefix = args.dushmem_root or Path("/opt/dtk/dushmem")
        rccl_inc, rccl_dir = find_rccl(args.rccl_root)
        for build in build_commands(args, prefix / "include", prefix / "lib", shlex.split(args.mpi_flags or "-I<MPI_INCLUDE> -L<MPI_LIB> -lmpi"), args.hip_rdc_flag,
                                     rccl_include=rccl_inc, rccl_lib_dir=rccl_dir) if not args.no_build else []:
            print("BUILD (illustrative MPI flags):", shlex.join(build))
        if not args.no_build and not args.mpi_only:
            print("RDC flag:", args.hip_rdc_flag or "(none)",
                  "; if rejected, retries:", ", ".join(x or "(none)" for x in RDC_FALLBACKS))
            print(f"Link retry: {CODE_OBJECT_FLAG} if amdgcn-link reports a code-object version conflict.")
        if not args.build_only:
            print("RUN:", shlex.join(command))
        capacity = 2 * max(args.sizes) * args.window
        print(f"Per PE: {capacity / 2**30:g} GiB host buffers; "
              f"{0 if args.mpi_only else capacity / 2**30:g} GiB symmetric buffers (+ library headroom).")
        if args.plot and not args.mpi_only and args.mpi_baseline:
            print("PLOT: comparison.png / comparison.svg; x=payload, left=utilization %, right=GB/s; "
                  "one curve per protocol (MPI, DUSHMEM, RCCL when measured). Requires --peak-gbps.")
            print("PEAK: run --calibrate-peak first to measure the per-link reference bandwidth.")
        return 0
    want_plot = args.plot and not args.mpi_only and args.mpi_baseline
    if want_plot and not args.build_only:
        plot_backend()  # Fail before expensive measurement if matplotlib is absent.
    env = dict(os.environ)
    env.setdefault("DUSHMEM_BOOTSTRAP", "MPI")
    env.setdefault("DUSHMEM_SYMMETRIC_SIZE", str(max(2**30, 2 * max(args.sizes) * args.window + 128 * 2**20)))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    out = (args.output or ROOT / "test-results" / f"dushmem-{stamp}").expanduser().resolve()
    out.mkdir(parents=True, exist_ok=False)
    commands = []
    if not args.no_build:
        if not shutil.which(args.mpi_cxx):
            raise FileNotFoundError("MPI C++ compiler not found")
        inc = lib = None
        flags = []
        rccl_inc = rccl_dir = None
        if not args.mpi_only:
            if not shutil.which(args.hipcc):
                raise FileNotFoundError("hipcc not found")
            inc, lib = find_install(args.dushmem_root)
            flags = mpi_flags(args.mpi_cxx, args.mpi_flags)
            env["LD_LIBRARY_PATH"] = str(lib) + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
            rccl_inc, rccl_dir = find_rccl(args.rccl_root)
            if rccl_dir:
                env["LD_LIBRARY_PATH"] = str(rccl_dir) + ":" + env["LD_LIBRARY_PATH"]
        rdc_candidates = [args.hip_rdc_flag] + [f for f in RDC_FALLBACKS if f != args.hip_rdc_flag]
        commands = build_with_fallback(args, out, env, build_commands(args, inc, lib, flags, rdc_candidates[0],
                                                                      rccl_include=rccl_inc, rccl_lib_dir=rccl_dir),
                                       rdc_candidates, inc, lib, flags)
    rccl_needed = any(m.startswith("rccl-") for m in modes)
    paths = [args.mpi_lib] if args.mpi_only else [args.mpi_lib, args.dushmem_lib]
    if rccl_needed and not args.mpi_only:
        paths.append(args.rccl_lib)
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"shared library not found: {path}")
    if args.build_only:
        print(f"Built shared libraries; logs: {out}")
        return 0
    if not shutil.which(args.launcher):
        raise FileNotFoundError("MPI launcher not found")
    metadata = dict(schema_version=2, utc=stamp, build_commands=commands, run_command=command,
                    measurement="Python perf_counter_ns; per-repeat maximum rank then median; completed window + global barrier; includes Python/ctypes and launch overhead",
                    baseline_memory="host", peak_GBps_per_sender=args.peak_gbps,
                    sizes_bytes=args.sizes, chunk_bytes=args.chunk_bytes, blocks=args.blocks, window=args.window,
                    plot_mode=args.plot_mode if want_plot else None,
                    environment={k: v for k, v in env.items() if k.startswith(("DUSHMEM_", "HIP_", "ROCR_"))})
    (out / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print("RUN:", shlex.join(command), flush=True)
    run_logged(command, out / "run.log", args.timeout, env)
    rows, devices = parse_results((out / "run.log").read_text(), args, modes)
    comparison = compare_rows(rows)
    (out / "results.json").write_text(json.dumps(dict(metadata, devices=devices, results=rows, comparison=comparison), indent=2) + "\n")
    write_csv(out / "results.csv", rows)
    write_csv(out / "comparison.csv", comparison)
    print(f"{'mode':18} {'bytes':>10} {'round us':>12} {'GB/s/sender':>12} {'util %':>10}")
    for r in rows:
        util = "n/a" if r["utilization_pct"] is None else f"{r['utilization_pct']:.2f}"
        print(f"{r['mode']:18} {r['bytes']:10d} {r['round_us']:12.3f} {r['per_sender_GBps']:12.3f} {util:>10}")
    if comparison:
        print("\nDUSHMEM/RCCL vs MPI ratios (same direction, payload and completed-round wall-clock timing):")
        for r in comparison:
            bandwidth = "n/a" if r["bandwidth_ratio"] is None else f"{r['bandwidth_ratio']:.3f}"
            print(f"{r['mode']:18} {r['bytes']:10d} bytes  latency={r['latency_ratio']:.3f}  bandwidth={bandwidth}")
    if want_plot:
        paths = plot_results(rows, args.plot_mode, args.peak_gbps, out)
        print("Plots:", ", ".join(map(str, paths)))
    print(f"Results: {out}")
    return 0


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.calibrate_peak:
            return calibrate_peak(args)
        return execute(args, validate(args))
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"benchmark failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
