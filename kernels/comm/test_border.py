#!/usr/bin/env python3
# kernels/comm/test_border.py — border 算子对拍测试：kernels/comm/border.cpp 的
# ds_border_forward/ds_border_backward 对照 deepmd-kit 官方 border_op（以及本文件内
# 对官方算法的逐行移植）做精度与延迟对比。
#
# border 算子做的事（见 deepmd-kit source/op/pt/comm.cc）：把每个 rank 本地行按
# 交换表打包发给邻居 rank，收到的行顺序填进本 rank 的 ghost 区（前向）；反向把
# ghost 区的梯度行原路发回属主 rank 并 index_add 进属主行、清零 ghost 区（反向）。
# 这就是 LAMMPS 式 halo 交换，sezm 描述符并行推理时靠它同步边界原子的 partials。
#
# 运行（DCU，需先构建三个库）：
#   cd <repo>
#   python3 tools/dushmem/dushmem_bench.py --dry-run          # 或任一基准运行，构建
#       build/dushmem/{mpi.so,dushmem.so}
#   python3 tools/dushmem/dushmem_bench.py --build-pybind --dry-run  # 构建
#       build/dushmem/dushmem<EXT>.so（pybind 模块）
#   mpirun -n 4 python3 kernels/comm/test_border.py
#
# 可选参数：--build-dir build/dushmem --rows-max 64,1024,16384 --cols 2
#           --trials 2 --iters 20 --seed 7 --tol 1e-3
# --plan-only 只打印生成的交换计划（本机可用，不加载 MPI/DUSHMEM）。
#
# 三条实现：
#   dushmem   dushmem.border_forward/border_backward（本仓库 border.cpp，DUSHMEM 路径）
#   port      本文件对 comm.cc forward_t/backward_t 的逐行移植，经 mpi.so 的
#             bm_isend/bm_irecv/bm_wait 驱动（官方算法 + 官方 MPI 原语）
#   official  torch.ops.deepmd_export.border_op / border_op_backward（deepmd-kit
#             原生算子；装了 deepmd 且能注册 deepmd_export 算子时自动启用）
#
# 计划生成保证的不变量（border 正确性的前提，LAMMPS 交换表同款约束）：
#   rank A 发往 B 的各 swap 行数序列（按 A 的 swap 顺序）与 rank B 收自 A 的各
#   swap 行数序列（按 B 的 swap 顺序）逐元素相等——等价于 MPI (source, tag 0)
#   FIFO 匹配成立。

from __future__ import annotations

import argparse
import ctypes as C
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "build" / "dushmem"


def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description="border 算子对拍测试：对照 deepmd-kit 官方 border_op 做精度与延迟对比")
    ap.add_argument("--build-dir", default=str(BUILD))
    ap.add_argument("--rows-max", default="64,1024,16384",
                    help="comma-separated per-trial max rows per swap")
    ap.add_argument("--cols", type=int, default=2)
    ap.add_argument("--trials", type=int, default=2, help="trials per size")
    ap.add_argument("--iters", type=int, default=20, help="timing iterations")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--tol", type=float, default=1e-3,
                    help="backward max-abs-diff tolerance (float32)")
    ap.add_argument("--plan-only", action="store_true",
                    help="print the generated exchange plan and exit")
    ap.add_argument("--skip-latency", action="store_true")
    args = ap.parse_args(argv)
    args.rows_list = [int(x) for x in args.rows_max.split(",") if x.strip()]
    args.cols = max(1, args.cols)
    args.trials = max(1, args.trials)
    args.iters = max(1, args.iters)
    return args


# ---------------------------------------------------------------------------
# Exchange-plan generation (identical invariants on every rank, built rank 0
# and broadcast, so every rank sees the whole plan).
# ---------------------------------------------------------------------------

def make_plan(rng, npes, rows_max):
    """One plan dict for all ranks; np arrays are plain lists for JSON."""
    sends = {r: [] for r in range(npes)}   # (peer, rows) swaps
    recvs = {r: [] for r in range(npes)}
    for a in range(npes):
        for b in range(npes):
            for _ in range(int(rng.randint(1, 3))):   # 1..2 swaps per pair
                count = int(rng.randint(0, rows_max + 1))
                sends[a].append([b, count])
                recvs[b].append([a, count])
    plan = {"npes": npes, "ranks": []}
    for r in range(npes):
        nlocal = int(rng.randint(rows_max + 1, 3 * rows_max + 2))
        nghost = sum(count for _, count in recvs[r]) + int(rng.randint(0, 4))
        plan["ranks"].append({
            "nlocal": nlocal,
            "nghost": nghost,
            "send": [[peer, [int(x) % max(1, nlocal)
                             for x in rng.randint(0, nlocal, size=count)]]
                     for peer, count in sends[r]],
            "recv": [[peer, count] for peer, count in recvs[r]],
        })
    # Invariant self-check (cross-rank, the FIFO pairing precondition):
    # A's per-swap send counts toward B, in order, equal B's per-swap recv
    # counts from A, in order, for every ordered pair (A, B).
    for a in range(npes):
        for b in range(npes):
            out_seq = [c for p, c in sends[a] if p == b]
            in_seq = [c for p, c in recvs[b] if p == a]
            assert out_seq == in_seq, "plan violates FIFO pairing"
    return plan


def plan_stats(plan):
    r = plan["ranks"][0]
    total_rows = sum(len(rows) for _, rows in r["send"])
    return (f"npes={plan['npes']} nswap={len(r['send'])} "
            f"nlocal={r['nlocal']} nghost={r['nghost']} rows={total_rows}")


# ---------------------------------------------------------------------------
# MPI bridge over build/dushmem/mpi.so (ctypes).
# ---------------------------------------------------------------------------

class Mpi:
    def __init__(self, path):
        self.lib = C.CDLL(str(path), mode=C.RTLD_GLOBAL)
        self.lib.bm_init.restype = C.c_int
        self.lib.bm_rank.restype = C.c_int
        self.lib.bm_size.restype = C.c_int
        self.lib.bm_local_rank.restype = C.c_int
        self.lib.bm_local_size.restype = C.c_int
        self.lib.bm_barrier.restype = C.c_int
        self.lib.bm_bcast.argtypes = [C.c_void_p, C.c_size_t, C.c_int]
        self.lib.bm_bcast.restype = C.c_int
        self.lib.bm_abort.restype = C.c_int
        self.lib.bm_finalize.restype = C.c_int
        self.lib.bm_isend.argtypes = [C.c_void_p, C.c_size_t, C.c_int, C.c_int]
        self.lib.bm_isend.restype = C.c_int
        self.lib.bm_irecv.argtypes = [C.c_void_p, C.c_size_t, C.c_int, C.c_int]
        self.lib.bm_irecv.restype = C.c_int
        self.lib.bm_wait.restype = C.c_int
        self.lib.bm_begin.argtypes = [C.c_int]
        self.lib.bm_begin.restype = C.c_int
        self.lib.bm_error.restype = C.c_char_p
        self.lib.bm_max.argtypes = [C.c_double, C.POINTER(C.c_double)]
        self.lib.bm_max.restype = C.c_int
        # Optional: added to mpi.cpp for this test; skip the official-op arm
        # when an older build without it is loaded.
        self.lib.bm_comm_world = getattr(self.lib, "bm_comm_world", None)
        if self.lib.bm_comm_world is not None:
            self.lib.bm_comm_world.restype = C.c_longlong
        rc = self.lib.bm_init()
        if rc != 0:
            raise RuntimeError(f"bm_init failed: {self.error()}")
        self.rank = self.lib.bm_rank()
        self.size = self.lib.bm_size()
        self.local_rank = self.lib.bm_local_rank()
        self.local_size = self.lib.bm_local_size()

    def error(self):
        text = self.lib.bm_error()
        return text.decode() if text else "unknown MPI bridge error"

    def check(self, rc, call):
        if rc != 0:
            raise RuntimeError(f"{call} failed: {self.error()}")

    def barrier(self):
        self.check(self.lib.bm_barrier(), "bm_barrier")

    def bcast(self, data: bytes, root: int) -> bytes:
        # Two-phase: length first, payload with a full-size buffer on every
        # rank (a zero-count Bcast would truncate the receive side).
        length = C.c_int(len(data))
        self.check(self.lib.bm_bcast(length, 4, root), "bm_bcast")
        n = length.value
        if n == 0:
            return b""
        buf = (C.create_string_buffer(data, n) if self.rank == root
               else C.create_string_buffer(n))
        self.check(self.lib.bm_bcast(buf, n, root), "bm_bcast")
        return bytes(buf)

    def comm_world(self):
        if self.lib.bm_comm_world is None:
            return None
        handle = self.lib.bm_comm_world()
        return handle if handle != 0 else None

    def send(self, ptr, nbytes, peer, tag):
        self.check(self.lib.bm_isend(ptr, nbytes, peer, tag), "bm_isend")

    def recv(self, ptr, nbytes, peer, tag):
        self.check(self.lib.bm_irecv(ptr, nbytes, peer, tag), "bm_irecv")

    def wait(self):
        self.check(self.lib.bm_wait(), "bm_wait")

    def finalize(self):
        self.lib.bm_finalize()

    def any_failed(self, ok):
        """Allreduce-OR a boolean across ranks (1.0 = this rank failed)."""
        local = C.c_double(0.0 if ok else 1.0)
        result = C.c_double(0.0)
        self.check(self.lib.bm_max(local, C.byref(result)), "bm_max")
        return result.value != 0.0


# ---------------------------------------------------------------------------
# Reference port of deepmd-kit source/op/pt/comm.cc (forward_t / backward_t),
# driven through the bm_* MPI primitives. Mirrors the official control flow
# including the send-side device fences; float32 only.
# ---------------------------------------------------------------------------

def port_forward(g1, nlocal, send_rows, sendproc, recvproc, sendnum, recvnum, mpi, torch):
    """g1 modified in place; send_rows is a list of int64 torch index tensors."""
    cols = g1.shape[1]
    me = mpi.rank
    flat = g1.reshape(-1)
    recv_off = nlocal * cols
    nswap = len(sendproc)
    mpi.check(mpi.lib.bm_begin(2 * nswap + 2), "bm_begin")
    torch.cuda.synchronize()          # the official pre-loop device fence
    for iswap in range(nswap):
        nrecv, nsend = recvnum[iswap], sendnum[iswap]
        send_t = g1.index_select(0, send_rows[iswap]) if nsend else None
        if sendproc[iswap] != me:
            if nrecv:
                mpi.recv(flat[recv_off].data_ptr(), nrecv * cols * 4,
                         recvproc[iswap], 0)
            if nsend:
                torch.cuda.synchronize()   # official fence before MPI_Send
                mpi.send(send_t.data_ptr(), nsend * cols * 4, sendproc[iswap], 0)
            if nrecv:
                mpi.wait()
        elif nsend:
            flat[recv_off:recv_off + nsend * cols].copy_(
                send_t.reshape(-1))
        recv_off += nrecv * cols
    mpi.barrier()


def port_backward(grad, nlocal, nghost, send_rows, sendproc, recvproc,
                  sendnum, recvnum, mpi, torch):
    """Returns the input-gradient tensor (ghost rows zeroed when swaps ran)."""
    d = grad.contiguous()
    cols = d.shape[1]
    me = mpi.rank
    nswap = len(sendproc)
    ntotal = nlocal + nghost
    mpi.check(mpi.lib.bm_begin(2 * nswap + 2), "bm_begin")
    # Roles swap exactly as comm.cc backward_t does.
    b_recvnum, b_sendnum = sendnum, recvnum
    b_recvproc, b_sendproc = sendproc, recvproc
    if nswap:
        max_recvnum = max(b_recvnum)
        recv_buf = torch.empty((max_recvnum, cols), dtype=d.dtype,
                               device=d.device)
    send_off = ntotal * cols
    for iswap in range(nswap - 1, -1, -1):
        nrecv, nsend = b_recvnum[iswap], b_sendnum[iswap]
        if nsend:
            send_off -= nsend * cols
        flat = d.reshape(-1)
        if b_sendproc[iswap] != me:
            if nrecv:
                mpi.recv(recv_buf.data_ptr(), nrecv * cols * 4,
                         b_recvproc[iswap], 0)
            if nsend:
                torch.cuda.synchronize()
                mpi.send(flat[send_off].data_ptr(), nsend * cols * 4,
                         b_sendproc[iswap], 0)
            if nrecv:
                mpi.wait()
        elif nrecv:
            recv_buf[:nrecv].copy_(flat[send_off:send_off + nrecv * cols]
                                   .view(nrecv, cols))
        if nrecv:
            d.index_add_(0, send_rows[iswap], recv_buf[:nrecv])
    if nswap > 0 and nghost > 0:
        d[nlocal:ntotal].zero_()
    mpi.barrier()
    return d


# ---------------------------------------------------------------------------
# Official deepmd-kit op arm (optional).
# ---------------------------------------------------------------------------

def load_official(torch, comm_handle):
    """Return (border_op, border_op_backward) or None."""
    if comm_handle is None:
        return None
    try:
        from deepmd.pt_expt.utils.comm import ensure_comm_registered
        ensure_comm_registered()
        ops = torch.ops.deepmd_export
        border = getattr(ops, "border_op", None)
        backward = getattr(ops, "border_op_backward", None)
        if border is None or backward is None:
            return None
        return border, backward
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Trial driver.
# ---------------------------------------------------------------------------

def run_trial(spec, torch, mpi, dushmem, official, args, trial_id, log):
    rank = mpi.rank
    cols = args.cols
    nlocal, nghost = spec["nlocal"], spec["nghost"]
    send = spec["send"]                    # [[peer, [rows...]], ...]
    nswap = len(send)
    sendproc = [peer for peer, _ in send]
    sendnum = [len(rows) for _, rows in send]
    recv = spec["recv"]                    # [[peer, count], ...]
    recvproc = [peer for peer, _ in recv]
    recvnum = [count for _, count in recv]

    gen = torch.Generator(device="cuda")
    gen.manual_seed(args.seed * 1000003 + trial_id * 1009 + rank)
    g1 = torch.randn(nlocal + nghost, cols, dtype=torch.float32,
                     device="cuda", generator=gen)

    # int64 index tensors for the port arm (index_add_ wants LongTensor).
    send_rows = [torch.tensor(rows, dtype=torch.int64, device="cuda")
                 for _, rows in send]

    # dushmem arm works on its own copy, in place.
    dus = g1.clone()
    dushmem.border_forward(dus.data_ptr(), cols, [rows for _, rows in send],
                           sendproc, recvproc, sendnum, recvnum,
                           nswap, nlocal, nghost)

    # Port arm.
    ref = g1.clone()
    port_forward(ref, nlocal, send_rows, sendproc, recvproc, sendnum, recvnum,
                 mpi, torch)

    # Official arm (keepalive: the int32 host arrays whose addresses go into
    # send_list must outlive both calls).
    off_out = None
    send_list = comm_t = tables = nlocal_t = nghost_t = None
    if official is not None:
        border, border_backward = official
        keepalive = [np.ascontiguousarray(rows, dtype=np.int32)
                     for _, rows in send]
        send_list = torch.tensor(
            [arr.ctypes.data_as(C.c_void_p).value for arr in keepalive],
            dtype=torch.int64)
        comm_t = torch.tensor([args.comm_handle], dtype=torch.int64)
        tables = [torch.tensor(v, dtype=torch.int32)
                  for v in (sendproc, recvproc, sendnum, recvnum)]
        nlocal_t = torch.tensor(nlocal, dtype=torch.int32)
        nghost_t = torch.tensor(nghost, dtype=torch.int32)
        off_in = g1.clone()
        out = border(send_list, *tables, off_in, comm_t, nlocal_t, nghost_t)
        off_out = out[0] if isinstance(out, (list, tuple)) else out

    torch.cuda.synchronize()
    mpi.barrier()

    # --- forward precision ---
    f_dup = (dus - ref).abs().max().item()
    f_off = ((off_out - ref).abs().max().item()
             if off_out is not None else float("nan"))
    owner_ok = bool(torch.equal(dus[:nlocal], g1[:nlocal]))
    stale = nlocal + sum(recvnum)
    stale_ok = bool(torch.equal(dus[stale:], g1[stale:])) if nghost > sum(recvnum) else True

    # --- backward ---
    grad = torch.randn(nlocal + nghost, cols, dtype=torch.float32,
                       device="cuda", generator=gen)
    dus_g, ref_g = grad.clone(), grad.clone()
    dushmem.border_backward(dus_g.data_ptr(), cols, [rows for _, rows in send],
                            sendproc, recvproc, sendnum, recvnum,
                            nswap, nlocal, nghost)
    ref_g = port_backward(ref_g, nlocal, nghost, send_rows, sendproc,
                          recvproc, sendnum, recvnum, mpi, torch)
    b_dup = (dus_g - ref_g).abs().max().item()
    b_off = None
    if official is not None:
        off_g = grad.clone()
        out = border_backward(send_list, *tables, off_g, comm_t,
                              nlocal_t, nghost_t)
        out = out[0] if isinstance(out, (list, tuple)) else out
        b_off = (out - ref_g).abs().max().item()
    torch.cuda.synchronize()
    mpi.barrier()

    # --- latency ---
    lat = {}
    if not args.skip_latency:
        def time_arm(name, fwd, bwd):
            torch.cuda.synchronize()
            mpi.barrier()
            t0 = time.perf_counter()
            for _ in range(args.iters):
                fwd()
                bwd()
            torch.cuda.synchronize()
            mpi.barrier()
            lat[name] = (time.perf_counter() - t0) / args.iters * 1e6

        base = [rows for _, rows in send]
        time_arm("dushmem",
                 lambda: dushmem.border_forward(dus.data_ptr(), cols, base,
                                                sendproc, recvproc, sendnum,
                                                recvnum, nswap, nlocal, nghost),
                 lambda: dushmem.border_backward(dus_g.data_ptr(), cols, base,
                                                 sendproc, recvproc, sendnum,
                                                 recvnum, nswap, nlocal, nghost))
        time_arm("port",
                 lambda: port_forward(dus, nlocal, send_rows, sendproc,
                                       recvproc, sendnum, recvnum, mpi, torch),
                 lambda: port_backward(dus_g, nlocal, nghost, send_rows,
                                       sendproc, recvproc, sendnum, recvnum,
                                       mpi, torch))
        if official is not None:
            time_arm("official",
                     lambda: border(send_list, *tables, off_in, comm_t,
                                    nlocal_t, nghost_t),
                     lambda: border_backward(send_list, *tables, off_g, comm_t,
                                             nlocal_t, nghost_t))

    if rank == 0:
        log(f"  trial {trial_id}: rows/cell={nlocal}x{cols} "
            f"ghost={nghost} nswap={nswap} "
            f"swaps_send={sum(sendnum)} swaps_recv={sum(recvnum)}")
        log(f"    forward  |dushmem-port|max={f_dup:g} "
            f"|official-port|max={f_off:g} owner_untouched={owner_ok} "
            f"stale_untouched={stale_ok}")
        log(f"    backward |dushmem-port|max={b_dup:g} "
            + (f"|official-port|max={b_off:g}" if b_off is not None else ""))
        if lat:
            parts = " ".join(f"{k}={v:.0f}us" for k, v in lat.items())
            log(f"    latency (fwd+bwd, {args.iters} iters): {parts}")
            if "dushmem" in lat and "port" in lat:
                log(f"    dushmem/port = {lat['dushmem'] / lat['port']:.2f}x")

    ok = f_dup == 0.0 and owner_ok and stale_ok and b_dup <= args.tol
    if f_off == f_off:  # not NaN -> official arm ran
        ok = ok and f_off == 0.0
        if b_off is not None:
            ok = ok and b_off <= args.tol
    return ok


def main(argv=None):
    args = parse_args(argv)

    # --plan-only: local, no MPI/DUSHMEM needed.
    if args.plan_only:
        rng = np.random.RandomState(args.seed)
        plan = make_plan(rng, 4, args.rows_list[0])
        print(plan_stats(plan))
        for r, rank in enumerate(plan["ranks"]):
            print(f"  rank {r}: send swaps "
                  + " ".join(f"->{p}:{len(rows)}" for p, rows in rank["send"])
                  + f" | nlocal={rank['nlocal']} nghost={rank['nghost']}")
        print("PLAN-ONLY OK")
        return 0

    import torch

    # Load order mirrors the bench worker: mpi.so (RTLD_GLOBAL, runs
    # MPI_Init) first so dushmem.so's libmpi dependency resolves against the
    # already-loaded MPI before the pybind import dlopens it.
    build_dir = Path(args.build_dir).resolve()
    mpi = None
    try:
        mpi = Mpi(build_dir / "mpi.so")
        sys.path.insert(0, str(build_dir))
        try:
            import dushmem  # the pybind module built by --build-pybind
        except ImportError as exc:
            raise RuntimeError(
                f"cannot import the pybind dushmem module from {build_dir}: "
                f"{exc}; build it with: python3 tools/dushmem/"
                f"dushmem_bench.py --build-pybind --dry-run") from exc
        if mpi.rank == 0:
            print(f"border 对拍测试: npes={mpi.size} cols={args.cols} "
                  f"trials={args.trials} iters={args.iters}")
        args.comm_handle = mpi.comm_world()
        official = load_official(torch, args.comm_handle)
        if mpi.rank == 0:
            arm = "on" if official else "off (deepmd_export op unavailable)"
            print(f"official deepmd border_op arm: {arm}")
            if args.comm_handle is None:
                print("note: mpi.so predates bm_comm_world; rebuild it via any "
                      "bench run to enable the official arm")

        r, sz, lr, ls = dushmem.border_init()
        torch.cuda.set_device(lr)
        if mpi.rank == 0:
            print(f"border session: rank={r} size={sz} local_rank={lr} "
                  f"local_size={ls}")

        all_ok = True
        trial_id = 0
        for rows_max in args.rows_list:
            for t in range(args.trials):
                if mpi.rank == 0:
                    rng = np.random.RandomState(
                        args.seed + 1000 * trial_id)
                    plan = make_plan(rng, mpi.size, rows_max)
                    data = json.dumps(plan).encode()
                else:
                    data = None
                blob = mpi.bcast(data or b"", 0)
                if mpi.rank != 0:
                    plan = json.loads(blob)
                if mpi.rank == 0:
                    print(f"[size rows_max={rows_max}] {plan_stats(plan)}")
                spec = plan["ranks"][mpi.rank]
                ok = run_trial(spec, torch, mpi, dushmem, official, args,
                               trial_id, print)
                if mpi.any_failed(ok):
                    all_ok = False
                    ok = False
                trial_id += 1

        dushmem.border_close()
        mpi.barrier()
        mpi.finalize()
        if mpi.rank == 0:
            print("BORDER TEST " + ("PASS" if all_ok else "FAIL"))
        return 0 if all_ok else 1
    except Exception as exc:  # noqa: BLE001 - report, then abort the job
        print(f"rank error: {exc}", file=sys.stderr)
        if mpi is not None:
            mpi.lib.bm_abort(1)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
