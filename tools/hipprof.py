#!/usr/bin/env python3
"""Wrap DTK hipprof to run a launch command and capture per-kernel PMC values.

hipprof (DTK 26.04) collects per-kernel hardware counters for a HIP
application.  With --pmc it reports, per kernel dispatch: kernel time,
processed ALU instructions (%), performance (Gflops), shared memory
operations and bank conflicts (%), L1 stall/active (%), L2 hit rate,
plus the static resources per dispatch (vgpr, sgpr, scratch, shared
memory size).  --pmc-read / --pmc-write add the L2 read/write request
groups.  The records land in pmc_results_<PID>.txt (text, or CSV with
--pmc-type 3).

This tool builds the hipprof command, runs the given launch command,
finds and parses the pmc result files, aggregates them per kernel
name, and prints the table the gemm tuner needs (calls, avg time,
performance, ALU load, LDS ops, bank conflicts, vgpr, scratch) plus a
JSON dump for records.  It also flags scratch spills and bank
conflicts when hipprof reports them.

Usage:
  python3 tools/hipprof.py -- python3 tools/compare_gemm.py --preset dpa4 --iterations 5
  python3 tools/hipprof.py --pmc --kernel-name dense_kernel -- python3 bench.py
  python3 tools/hipprof.py --pmc-read -- python3 bench.py
  python3 tools/hipprof.py --stats -- python3 bench.py
  python3 tools/hipprof.py --pmc --json /tmp/dense_pmc.json -- python3 bench.py
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys

_TOOL_DIRS = [
    "/opt/dtk/bin",
    "/opt/dtk/llvm/bin",
    "/opt/rocm/bin",
]

_MODE_FLAGS = {
    "pmc": "--pmc",
    "pmc-read": "--pmc-read",
    "pmc-write": "--pmc-write",
    "stats": "--stats",
    "hip-trace": "--hip-trace",
}

_RECORD_KEYS = [
    "kernel time",
    "processed ALU instructions",
    "performance",
    "shared memory operation",
    "shared memory bank conflict",
    "L1 cache unit is active",
    "L1 cache unit is stalled",
    "L2 cache write unit is stalled",
    "L2 cache hit rate",
    "number of L2 cache read requests",
    "size of L2 cache read",
    "number of L2 cache write requests",
    "size of L2 cache write",
    "vgpr count",
    "sgpr count",
    "scratch size",
    "shared memory size",
    "grid size",
    "work group size",
]


def find_hipprof() -> str | None:
    for directory in _TOOL_DIRS:
        candidate = os.path.join(directory, "hipprof")
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return shutil.which("hipprof")


def demangle(name: str, cxxfilt: str | None) -> str:
    if cxxfilt and name.startswith("_Z"):
        result = subprocess.run([cxxfilt, name], capture_output=True, text=True)
        if result.returncode == 0:
            return result.stdout.strip()
    return name


def parse_text_records(path: str) -> list[dict]:
    """Parse the documented pmc_results layout: one record per
    kernel-name: line, key/value pairs separated by runs of spaces."""
    key_re = re.compile(
        r"^\s*([" + r" A-Za-z0-9_" + r"\-\.\(\)/]+?)\s{2,}(-?[\d\.eE+]+)(\([a-zA-Z%]+\))?\s*$")
    records: list[dict] = []
    current: dict | None = None
    with open(path, errors="replace") as handle:
        for raw in handle:
            line = raw.rstrip("\n")
            if line.startswith("kernel-name:"):
                if current:
                    records.append(current)
                name = line.split("kernel-name:", 1)[1].strip().strip('"')
                current = {"kernel-name": name}
                continue
            if current is None:
                continue
            match = key_re.match(line)
            if not match:
                continue
            key = match.group(1).strip()
            raw_value = match.group(2)
            try:
                value: float | str = float(raw_value)
            except ValueError:
                value = raw_value
            current[key] = value
    if current:
        records.append(current)
    return records


def parse_csv_records(path: str) -> list[dict]:
    """--pmc-type 3 CSV: first row is the header; find the kernel-name
    column and read the numeric columns named in _RECORD_KEYS."""
    import csv
    records: list[dict] = []
    with open(path, errors="replace") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            record = {key.strip(): value for key, value in row.items()}
            for key in list(record):
                stripped = key.strip()
                if stripped != key:
                    record[stripped] = record.pop(key)
            name_key = next((key for key in record
                             if key.lower().replace(" ", "-") in
                             ("kernel-name", "kernel name", "kernelname")), None)
            if name_key is None:
                continue
            record["kernel-name"] = str(record.pop(name_key)).strip().strip('"')
            for key in _RECORD_KEYS:
                if key in record:
                    try:
                        record[key] = float(str(record[key]).split("(")[0])
                    except ValueError:
                        pass
            records.append(record)
    return records


def parse_result_file(path: str) -> list[dict]:
    records = parse_text_records(path)
    if not records:
        try:
            records = parse_csv_records(path)
        except Exception:
            records = []
    return records


def aggregate(records: list[dict], cxxfilt: str | None) -> list[dict]:
    by_name: dict[str, list[dict]] = {}
    for record in records:
        raw_name = str(record.get("kernel-name", "?"))
        name = demangle(raw_name, cxxfilt)
        by_name.setdefault(name, []).append(record)
    out = []
    for name, group in sorted(by_name.items()):
        entry: dict = {"kernel": name, "calls": len(group)}
        for key in _RECORD_KEYS:
            values = [record[key] for record in group
                      if key in record and isinstance(record[key], (int, float))]
            if not values:
                continue
            entry[key] = {
                "avg": sum(values) / len(values),
                "max": max(values),
                "min": min(values),
            }
        out.append(entry)
    return out


def fmt(entry: dict, key: str, unit: str = "", scale: float = 1.0) -> str:
    data = entry.get(key)
    if not data:
        return "-"
    return f"{data['avg'] * scale:9.4f}{unit}"


def print_table(entries: list[dict]) -> None:
    print(f"\n{'kernel (demangled)':52s} {'calls':>5s} {'time ms':>9s} "
          f"{'Gflops':>9s} {'ALU%':>7s} {'LDS ops':>12s} {'conf%':>7s} "
          f"{'L2 hit%':>8s} {'vgpr':>5s} {'scratch':>8s}")
    for entry in entries:
        time_data = entry.get("kernel time")
        time_ms = time_data["avg"] * 1000 if time_data else 0.0
        perf = entry.get("performance")
        alu = entry.get("processed ALU instructions")
        lds = entry.get("shared memory operation")
        conflict = entry.get("shared memory bank conflict")
        l2 = entry.get("L2 cache hit rate")
        vgpr = entry.get("vgpr count")
        scratch = entry.get("scratch size")
        print(f"{entry['kernel'][:52]:52s} {entry['calls']:5d} {time_ms:9.4f} "
              f"{(perf['avg'] if perf else 0):9.2f} "
              f"{(alu['avg'] if alu else 0):7.2f} "
              f"{(lds['avg'] if lds else 0):12.0f} "
              f"{(conflict['avg'] if conflict else 0):7.2f} "
              f"{(l2['avg'] if l2 else 0):8.2f} "
              f"{(int(vgpr['avg']) if vgpr else 0):5d} "
              f"{(int(scratch['avg']) if scratch else 0):8d}")


def notes(entries: list[dict]) -> None:
    spilled = [entry["kernel"] for entry in entries
               if entry.get("scratch size", {}).get("avg", 0) not in (0, None)]
    conflicts = [entry["kernel"] for entry in entries
                 if entry.get("shared memory bank conflict", {}).get("avg", 0) > 1.0]
    if spilled:
        print("\nSCRATCH > 0 (register spill): " + ", ".join(spilled[:6]))
    else:
        print("\nno scratch spill reported")
    if conflicts:
        print("LDS bank conflicts > 1%: " + ", ".join(conflicts[:6]))


def main(argv: list[str]) -> int:
    if "--" in argv:
        split = argv.index("--")
        tool_args, app_command = argv[:split], argv[split + 1:]
    else:
        tool_args, app_command = argv[:], []
    parser = argparse.ArgumentParser(prog="tools/hipprof.py",
                                     description=__doc__.splitlines()[0],
                                     allow_abbrev=False)
    # Explicit mode flags: argparse's prefix matching turns a bare "--pmc"
    # into "--pmc-type" and then demands the missing argument.
    parser.add_argument("--pmc", dest="mode", action="store_const", const="pmc",
                        help="collect the default PMC group (default)")
    parser.add_argument("--pmc-read", dest="mode", action="store_const",
                        const="pmc-read", help="collect the L2 read-request group")
    parser.add_argument("--pmc-write", dest="mode", action="store_const",
                        const="pmc-write", help="collect the L2 write-request group")
    parser.add_argument("--stats", dest="mode", action="store_const", const="stats",
                        help="print and export statistics only")
    parser.add_argument("--hip-trace", dest="mode", action="store_const",
                        const="hip-trace", help="HIP API / kernel timeline trace")
    parser.set_defaults(mode="pmc")
    parser.add_argument("--kernel-name", default=None,
                        help="limit PMC collection to kernels matching this name")
    parser.add_argument("--pmc-type", type=int, default=0, choices=(0, 1, 2, 3),
                        help="hipprof PMC output format (0 text, 3 csv)")
    parser.add_argument("-o", "--output-dir", default=None,
                        help="directory for hipprof output files")
    parser.add_argument("--json", metavar="PATH",
                        help="write the aggregated per-kernel values as JSON")
    args = parser.parse_args(tool_args)

    if not app_command:
        parser.error("no launch command: put it after '--' "
                     "(e.g. -- python3 tools/compare_gemm.py --preset dpa4)")

    hipprof = find_hipprof()
    if not hipprof:
        print("hipprof not found (looked in /opt/dtk/bin, /opt/rocm/bin, PATH); "
              "source the DTK environment or check the DTK install")
        return 2
    print(f"hipprof: {hipprof}")

    command = [hipprof, _MODE_FLAGS[args.mode]]
    if args.mode.startswith("pmc"):
        command += ["--pmc-type", str(args.pmc_type)]
        if args.kernel_name:
            command += ["--kernel-name", args.kernel_name]
    if args.output_dir:
        command += ["-o", args.output_dir]
    command += app_command
    print("hipprof command:")
    print("  " + " ".join(command) + "\n", flush=True)

    before = set(glob.glob("pmc_results_*.txt"))
    if args.output_dir:
        before |= set(glob.glob(os.path.join(args.output_dir, "pmc_results_*.txt")))
    result = subprocess.run(command)
    if result.returncode != 0:
        print(f"\nthe launch command exited {result.returncode}; "
              f"parsing whatever hipprof still produced")
    after = set(glob.glob("pmc_results_*.txt"))
    if args.output_dir:
        after |= set(glob.glob(os.path.join(args.output_dir, "pmc_results_*.txt")))
    new_files = sorted(after - before)
    if not new_files:
        # No file this run produced: the launch command died before reaching
        # the DCU (a missing module, a bad path) and hipprof could not merge
        # PMC data.  Parsing the stale files left in the tree by earlier runs
        # would print *their* numbers as if they were this run's -- the exact
        # trap this guard closes.
        print("no new pmc_results file from this run -- the launch command "
              "never reached the DCU, or hipprof failed to merge the counters.")
        if after:
            print(f"refusing to parse {len(after)} stale file(s) from earlier runs: "
                  + ", ".join(os.path.basename(p) for p in sorted(after)))
        return 2

    records: list[dict] = []
    for path in new_files:
        records.extend(parse_result_file(path))
    if not records:
        print(f"no PMC records parsed from {new_files or 'any pmc_results file'}; "
              f"the launch may not have reached the DCU, or the mode produced "
              f"trace files only")
        return 2
    print(f"parsed {len(records)} dispatch record(s) from {len(new_files)} file(s)")

    cxxfilt = shutil.which("c++filt")
    entries = aggregate(records, cxxfilt)
    print_table(entries)
    notes(entries)

    if args.json:
        with open(args.json, "w") as handle:
            json.dump({"records": records, "aggregated": entries}, handle, indent=1)
        print(f"aggregated values: {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
