"""Python binding for the kernels/comm communication interface.

dushmem_bench.py compiles kernels/comm/binding.cpp into a shared library and
loads it here: one active ``Dushmem`` instance per process owns the PE's
device, its stream, and the DUSHMEM session.  Transfers run through
kernels/comm/api.h (comm::send_block/recv_block and comm::send_on_stream/
recv_on_stream), so Python benchmarks exercise the operator interface.

Construction only dlopens the library and binds the C exports; call
:meth:`initialize` next, after MPI exists, and :meth:`close` at the end.
C-side failures raise :class:`CommError`, whose message is ds_error() text.
"""
from __future__ import annotations

import ctypes as C


class CommError(RuntimeError):
    """A kernels/comm C call reported a nonzero status."""


def _bind(lib, name, res, *args):
    fn = getattr(lib, name)
    fn.restype = res
    fn.argtypes = list(args)
    return fn


class Dushmem:
    """One PE's DUSHMEM session driven through the kernels/comm interface."""

    #: ctypes library handle, kept for direct low-level access from callers.
    lib: C.CDLL

    def __init__(self, path):
        self.lib = C.CDLL(path, mode=C.RTLD_GLOBAL)
        self._error = _bind(self.lib, "ds_error", C.c_char_p)
        self._name = _bind(self.lib, "ds_name", C.c_char_p)
        self._arch = _bind(self.lib, "ds_arch", C.c_char_p)
        self._bus = _bind(self.lib, "ds_bus", C.c_char_p)
        self._device = _bind(self.lib, "ds_device", C.c_int)
        self._init = _bind(self.lib, "ds_init", C.c_int,
                           C.c_int, C.c_int, C.c_int, C.c_int)
        self._alloc = _bind(self.lib, "ds_alloc", C.c_int,
                            C.c_size_t, C.POINTER(C.c_void_p))
        self._free = _bind(self.lib, "ds_free", C.c_int, C.c_void_p)
        self._copy_in = _bind(self.lib, "ds_copy_in", C.c_int,
                              C.c_void_p, C.c_void_p, C.c_size_t)
        self._copy_out = _bind(self.lib, "ds_copy_out", C.c_int,
                               C.c_void_p, C.c_void_p, C.c_size_t)
        self._zero = _bind(self.lib, "ds_zero", C.c_int,
                           C.c_void_p, C.c_size_t)
        self._put = _bind(self.lib, "ds_put", C.c_int,
                          C.c_void_p, C.c_void_p, C.c_size_t, C.c_int, C.c_int)
        self._get = _bind(self.lib, "ds_get", C.c_int,
                          C.c_void_p, C.c_void_p, C.c_size_t, C.c_int, C.c_int)
        self._put_blocks = _bind(self.lib, "ds_put_blocks", C.c_int,
                                 C.c_void_p, C.c_void_p, C.c_size_t, C.c_int, C.c_int)
        self._get_blocks = _bind(self.lib, "ds_get_blocks", C.c_int,
                                 C.c_void_p, C.c_void_p, C.c_size_t, C.c_int, C.c_int)
        self._barrier = _bind(self.lib, "ds_barrier", C.c_int, C.c_int)
        self._sync = _bind(self.lib, "ds_sync", C.c_int)
        self._close = _bind(self.lib, "ds_close", C.c_int)
        # Link-calibration primitives (--calibrate-peak): plain HIP calls that
        # need no DUSHMEM session, so a single non-MPI process can use them.
        self._count_devices = _bind(self.lib, "ds_count_devices", C.c_int)
        self._peer_access = _bind(self.lib, "ds_peer_access", C.c_int,
                                  C.c_int, C.c_int)
        self._peer_enable = _bind(self.lib, "ds_peer_enable", C.c_int,
                                  C.c_int, C.c_int)
        self._device_malloc = _bind(self.lib, "ds_device_malloc", C.c_void_p,
                                    C.c_int, C.c_size_t)
        self._device_free = _bind(self.lib, "ds_device_free", None,
                                  C.c_int, C.c_void_p)
        self._copy_peer = _bind(self.lib, "ds_copy_peer", C.c_int,
                                C.c_int, C.c_void_p, C.c_int, C.c_void_p, C.c_size_t)
        self.initialized = False

    def _raise(self, call):
        text = self._error()
        raise CommError(f"{call}: {text.decode() if text else 'unknown error'}")

    # -- session ------------------------------------------------------------
    def initialize(self, local_rank, local_size, threads, need_device_barrier):
        """Bind the local DCU and start the DUSHMEM session (requires MPI)."""
        if self._init(int(local_rank), int(local_size), int(threads),
                      int(bool(need_device_barrier))):
            self._raise("ds_init")
        self.initialized = True

    def close(self):
        """Synchronize, drop the stream, and finalize DUSHMEM."""
        if self._close():
            self._raise("ds_close")
        self.initialized = False

    def call(self, op, *args):
        """Route one op through the C interface; see binding.cpp for the set."""
        if op == "alloc":
            ref = C.c_void_p()
            if self._alloc(args[0], C.byref(ref)) or not ref.value:
                self._raise("ds_alloc")
            return ref
        if op == "free":
            if self._free(args[0]):
                self._raise("ds_free")
            return None
        if op == "copy_in":
            fn, dst, src, size = self._copy_in, args[0], args[1], args[2]
        elif op == "copy_out":
            fn, dst, src, size = self._copy_out, args[0], args[1], args[2]
        elif op == "zero":
            fn, dst, src, size = self._zero, args[0], None, args[1]
        elif op == "put":
            fn, dst, src, size = self._put, args[0], args[1], args[2], args[3], args[4]
        elif op == "get":
            fn, dst, src, size = self._get, args[0], args[1], args[2], args[3], args[4]
        elif op == "put_blocks":
            fn, dst, src, size = self._put_blocks, args[0], args[1], args[2], args[3], args[4]
        elif op == "get_blocks":
            fn, dst, src, size = self._get_blocks, args[0], args[1], args[2], args[3], args[4]
        elif op == "barrier":
            fn, dst, src, size = self._barrier, args[0], None, None
        elif op == "sync":
            if self._sync():
                self._raise("ds_sync")
            return None
        elif op == "close":
            self.close()
            return None
        else:
            raise ValueError(f"unknown DUSHMEM op: {op}")
        if fn(dst, src, size):
            self._raise(op)

    def allocate(self, bytes_):
        ref = C.c_void_p()
        if self._alloc(bytes_, C.byref(ref)) or not ref.value:
            self._raise("ds_alloc")
        return ref

    # -- metadata (valid after initialize) ----------------------------------
    @property
    def device(self): return self._device()
    @property
    def device_name(self):
        return self._name().decode()
    @property
    def arch(self):
        return self._arch().decode()
    @property
    def bus(self):
        return self._bus().decode()

    # -- link calibration (--calibrate-peak) ---------------------------------
    def count_devices(self):
        return self._count_devices()
    def peer_access(self, src, dst):
        return self._peer_access(int(src), int(dst))
    def peer_enable(self, dev, peer):
        return self._peer_enable(int(dev), int(peer))
    def device_malloc(self, dev, bytes_):
        return self._device_malloc(int(dev), bytes_)
    def device_free(self, dev, ptr):
        self._device_free(int(dev), C.c_void_p(ptr))
    def copy_peer(self, dst_dev, dst, src_dev, src, bytes_):
        if self._copy_peer(int(dst_dev), C.c_void_p(dst), int(src_dev),
                           C.c_void_p(src), bytes_):
            self._raise("ds_copy_peer")
