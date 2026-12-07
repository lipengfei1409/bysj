"""Plot dushmem_bench results.json as comparison.png / comparison.svg.

    python3 tools/dushmem/dushmem_plot.py test-results/dushmem-<stamp>/results.json
    python3 tools/dushmem/dushmem_plot.py results.json --plot-mode device-get --peak-gbps 176.5
    python3 tools/dushmem/dushmem_plot.py results.json --plot-mode rccl-put --output plots/

横轴数据量、左轴利用率 %、右轴 GB/s：MPI 与被测协议各一条线，
结果里存在同方向 RCCL 行时补第三条。--peak-gbps 缺省读 manifest 里保存的
peak_GBps_per_sender（跑基准时的 --peak-gbps）。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dushmem_bench import MODES, MPI_MODES, positive_float  # noqa: E402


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
        raise RuntimeError("plotting needs matplotlib: python3 -m pip install matplotlib") from exc
    return plt


def size_label(size):
    for unit, scale in (("GiB", 2**30), ("MiB", 2**20), ("KiB", 2**10)):
        if size >= scale:
            return f"{size / scale:g} {unit}"
    return f"{size} B"


def plot_results(rows, mode, peak_gbps, output):
    if peak_gbps is None or not math.isfinite(peak_gbps) or peak_gbps <= 0:
        raise ValueError("--peak-gbps (or a saved reference peak) is required for the utilization axis")
    sizes, protocol, mpi, rccl, context = plot_series(rows, mode)
    plt = plot_backend()
    # A plotted MPI mode is its own baseline: one curve, no duplicate line.
    single = mode.startswith("mpi-")
    label = "RCCL" if mode.startswith("rccl-") else ("MPI" if single else "DUSHMEM")
    with plt.rc_context({"font.size": 11, "axes.spines.top": False, "figure.facecolor": "white"}):
        fig, left = plt.subplots(figsize=(10.5, 5.8))
        try:
            # Each curve has two equivalent units. A secondary-axis transform
            # prevents inconsistent auto-scaling or drawing duplicate curves.
            left.plot(sizes, [100 * v / peak_gbps for v in mpi], "s-", color="#e58b24", linewidth=2.2,
                      markersize=6, label="MPI (host memory)")
            if not single:
                left.plot(sizes, [100 * v / peak_gbps for v in protocol], "o-", color="#2878b5", linewidth=2.2,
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
            peaks = [max(mpi + protocol)] + ([max(rccl) / peak_gbps] if rccl else [])
            left.set_ylim(0, max(105, max(peaks) * 115))
            left.grid(axis="both", alpha=0.22)
            right = left.secondary_yaxis("right", functions=(lambda u: u * peak_gbps / 100,
                                                              lambda speed: speed * 100 / peak_gbps))
            right.set_ylabel("Transfer speed (GB/s per sender)")
            left.legend(loc="best", frameon=False)
            protocols = label if single else "MPI vs " + label + (" vs RCCL" if rccl else "")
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


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("results", type=Path, help="results.json written by dushmem_bench.py")
    p.add_argument("--plot-mode", default="device-put",
                   choices=[m for m in (*MODES, *MPI_MODES) if not m.endswith("barrier")])
    p.add_argument("--peak-gbps", type=positive_float, help="overrides the manifest reference peak")
    p.add_argument("--output", type=Path, help="output directory (default: alongside results.json)")
    args = p.parse_args(argv)
    try:
        document = json.loads(args.results.expanduser().read_text())
        peak = args.peak_gbps if args.peak_gbps is not None else document.get("peak_GBps_per_sender")
        paths = plot_results(document["results"], args.plot_mode, peak, args.output or args.results.parent)
        print("Plots:", ", ".join(map(str, paths)))
        return 0
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"plot failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
