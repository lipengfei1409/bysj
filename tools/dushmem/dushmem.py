"""Python binding for the tools/dushmem communication interface.

The transfer surface mirrors include/dushmem/api.h and stays small:

    send(dst, src, size, peer)          # device kernel, multi-block grid
    recv(dst, src, size, peer)          # device kernel, multi-block grid
    send_stream(dst, src, size, peer)   # host-initiated put on the stream
    recv_stream(dst, src, size, peer)    # host-initiated get on the stream

The grid block count is decided inside binding.cpp from the message size
(one block per 4 MiB, capped at 4096); callers never see it. The remaining
functions are the minimum lifecycle the driver needs: load(), init(), close(),
alloc()/free(), staging copies, barrier(), sync() and the --calibrate-peak
primitives. C-side failures raise DushmemError carrying ds_error() text.
"""
from __future__ import annotations

import ctypes as C


class DushmemError(RuntimeError):
    """A tools/dushmem C call reported a nonzero status."""


_lib = None  # the loaded library; one per process


def _bind(name, res, *args):
    fn = getattr(_lib, name)
    fn.restype = res
    fn.argtypes = list(args)
    return fn


def _raise(call):
    text = _lib.ds_error()
    raise DushmemError(f"{call}: {text.decode() if text else 'unknown error'}")


def load(path):
    """dlopen binding.cpp's shared library and bind its exports (once)."""
    global _lib
    if _lib is not None:
        return
    _lib = C.CDLL(path, mode=C.RTLD_GLOBAL)
    _bind("ds_error", C.c_char_p)
    for name in ("name", "arch", "bus"):
        _bind("ds_" + name, C.c_char_p)
    for name in ("device", "sync", "close", "count_devices"):
        _bind("ds_" + name, C.c_int)
    _bind("ds_init", C.c_int, C.c_int, C.c_int, C.c_int, C.c_int)
    _bind("ds_alloc", C.c_int, C.c_size_t, C.POINTER(C.c_void_p))
    _bind("ds_free", C.c_int, C.c_void_p)
    for name in ("copy_in", "copy_out"):
        _bind("ds_" + name, C.c_int, C.c_void_p, C.c_void_p, C.c_size_t)
    _bind("ds_zero", C.c_int, C.c_void_p, C.c_size_t)
    for name in ("put", "get", "put_stream", "get_stream"):
        _bind("ds_" + name, C.c_int, C.c_void_p, C.c_void_p, C.c_size_t, C.c_int)
    _bind("ds_barrier", C.c_int, C.c_int)
    # Link-calibration primitives (--calibrate-peak): plain HIP calls that
    # need no DUSHMEM session, usable from a single non-MPI process.
    _bind("ds_peer_access", C.c_int, C.c_int, C.c_int)
    _bind("ds_peer_enable", C.c_int, C.c_int, C.c_int)
    _bind("ds_device_malloc", C.c_void_p, C.c_int, C.c_size_t)
    _bind("ds_device_free", None, C.c_int, C.c_void_p)
    _bind("ds_copy_peer", C.c_int, C.c_int, C.c_void_p, C.c_int, C.c_void_p, C.c_size_t)


# -- session -----------------------------------------------------------------
def init(local_rank, local_size, threads, need_device_barrier):
    """Bind the local DCU and start the DUSHMEM session (requires MPI)."""
    if _lib.ds_init(int(local_rank), int(local_size), int(threads),
                    int(bool(need_device_barrier))):
        _raise("ds_init")


def close():
    """Synchronize, drop the stream, and finalize DUSHMEM."""
    if _lib.ds_close():
        _raise("ds_close")


# -- transfers: the send/recv surface ------------------------------------------
def send(dst, src, size, peer):
    """Push bytes to the peer from a multi-block kernel grid."""
    if _lib.ds_put(C.c_void_p(dst), C.c_void_p(src), size, int(peer)):
        _raise("ds_put")


def recv(dst, src, size, peer):
    """Pull bytes from the peer into a multi-block kernel grid."""
    if _lib.ds_get(C.c_void_p(dst), C.c_void_p(src), size, int(peer)):
        _raise("ds_get")


def send_stream(dst, src, size, peer):
    """Push bytes to the peer with the host-initiated on-stream API."""
    if _lib.ds_put_stream(C.c_void_p(dst), C.c_void_p(src), size, int(peer)):
        _raise("ds_put_stream")


def recv_stream(dst, src, size, peer):
    """Pull bytes from the peer with the host-initiated on-stream API."""
    if _lib.ds_get_stream(C.c_void_p(dst), C.c_void_p(src), size, int(peer)):
        _raise("ds_get_stream")


def barrier(device_api):
    """All-PE barrier: cooperative kernel or on-stream host call."""
    if _lib.ds_barrier(int(device_api)):
        _raise("ds_barrier")


def sync():
    """Synchronize this PE's stream (completed round)."""
    if _lib.ds_sync():
        _raise("ds_sync")


# -- symmetric memory and staging ----------------------------------------------
def alloc(size):
    """Allocate symmetric memory; returns the device pointer as int."""
    ptr = C.c_void_p()
    if _lib.ds_alloc(size, C.byref(ptr)) or not ptr.value:
        _raise("ds_alloc")
    return ptr.value


def free(ptr):
    """Free a symmetric allocation."""
    if _lib.ds_free(C.c_void_p(ptr)):
        _raise("ds_free")


def copy_in(dst, src, size):
    """Copy host bytes into device symmetric memory (hipMemcpy)."""
    if _lib.ds_copy_in(C.c_void_p(dst), C.c_void_p(src), size):
        _raise("ds_copy_in")


def copy_out(host, src, size):
    """Copy device symmetric memory out to host bytes (hipMemcpy)."""
    if _lib.ds_copy_out(C.c_void_p(host), C.c_void_p(src), size):
        _raise("ds_copy_out")


def zero(dst, size):
    """Zero device symmetric memory asynchronously on the stream."""
    if _lib.ds_zero(C.c_void_p(dst), size):
        _raise("ds_zero")


# -- metadata (valid after init) --------------------------------------------------
def error():
    """Last C-side error text; empty when the last call succeeded."""
    text = _lib.ds_error()
    return text.decode() if text else ""


def device():
    """The local DCU index this process bound."""
    return _lib.ds_device()


def name():
    """The DCU product name."""
    return _lib.ds_name().decode()


def arch():
    """The DCU architecture string."""
    return _lib.ds_arch().decode()


def bus():
    """The DCU PCI bus address."""
    return _lib.ds_bus().decode()


# -- link calibration (--calibrate-peak) ---------------------------------------
def count_devices():
    """Number of visible DCUs, or -1."""
    return _lib.ds_count_devices()


def peer_access(src, dst):
    """1 when src can directly access dst's memory, else 0/-1."""
    return _lib.ds_peer_access(int(src), int(dst))


def peer_enable(dev, peer):
    """Enable peer access; 0 on success, -1 otherwise (caller ignores)."""
    return _lib.ds_peer_enable(int(dev), int(peer))


def device_malloc(dev, size):
    """Plain per-device allocation for calibration; pointer or None."""
    return _lib.ds_device_malloc(int(dev), size)


def device_free(dev, ptr):
    """Free a calibration allocation."""
    _lib.ds_device_free(int(dev), C.c_void_p(ptr))


def copy_peer(dst_dev, dst, src_dev, src, size):
    """Synchronous hipMemcpyPeerAsync of one buffer pair."""
    if _lib.ds_copy_peer(int(dst_dev), C.c_void_p(dst), int(src_dev), C.c_void_p(src), size):
        _raise("ds_copy_peer")
