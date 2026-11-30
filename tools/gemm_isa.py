#!/usr/bin/env python3
"""Disassemble the gfx928 ISA of our gemm / grid_pair kernels, statically.

Answers the inner-loop questions without a profiler: how many mfma the
compiler emitted, how many synchronous LDS reads (ds_read) each burst
carries, how many barriers, and whether anything spilled to scratch.
The measured theory under test: the wave stalls ~10 sync loads per
staged block against 8-16 mma, so the ds_read/mfma ratio and a scratch
count are the two numbers to check.

Stages:
  1  locate the toolchain (hipcc / clang++, llvm-objdump, llvm-nm under
     /opt/dtk* /opt/rocm* or PATH)
  2  produce a device-only object for the chosen source:
       a. hipcc --cuda-device-only -c
       b. clang++ --cuda-device-only --cuda-gpu-arch=gfx928 -c
  3  disassemble with llvm-objdump, slice per kernel symbol
  4  instruction-mix stats per kernel

Usage:
  python3 tools/gemm_isa.py                       # gemm.cpp, stats table
  python3 tools/gemm_isa.py --source grid_pair
  python3 tools/gemm_isa.py --dump /tmp/gemm.isa  # full disassembly to a file
"""

from __future__ import annotations

import argparse
import glob
import os
import re
import shutil
import subprocess
import sys
import tempfile

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SOURCES = {
    "gemm": os.path.join(_ROOT, "kernels", "gemm", "gemm.cpp"),
    "grid_pair": os.path.join(_ROOT, "kernels", "grid_pair", "grid_pair.cpp"),
}

_TOOL_DIRS = [
    "/opt/dtk/bin",
    "/opt/dtk/llvm/bin",
    "/opt/dtk/lib/llvm/bin",
    "/opt/rocm/bin",
    "/opt/rocm/llvm/bin",
]

_KERNEL_RE = re.compile(r"dense_kernel_\w+|grid_pair_kernel_\w+")

# instruction buckets by mnemonic substring, in report order
_BUCKETS = [
    ("mfma", "mfma"),
    ("ds_read", "lds read"),
    ("ds_write", "lds write"),
    ("global_load", "global load"),
    ("buffer_load", "buffer load"),
    ("s_barrier", "barrier"),
    ("scratch", "scratch (spill!)"),
]


def find_tool(names: list[str]) -> str | None:
    for directory in _TOOL_DIRS:
        for name in names:
            candidate = os.path.join(directory, name)
            if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
                return candidate
    for name in names:
        path = shutil.which(name)
        if path:
            return path
    return None


def python_include_flags() -> list[str]:
    code = ("import sysconfig; v = sysconfig.get_paths(); "
            "print(' '.join('-I' + p for p in (v['include'], v['platinclude'])))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    return out.stdout.split()


def torch_include_flags() -> list[str]:
    code = ("import torch.utils.cpp_extension as c; "
            "ps = (c.include_paths('cuda') if getattr(c, 'IS_HIP_EXTENSION', False) "
            "else c.include_paths()); "
            "print(' '.join('-I' + p for p in ps))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    return out.stdout.split()


def cusparse_include_dirs() -> list[str]:
    """torch's CUDAContextLight.h includes <cusparse.h>; the header lives in
    a DTK subdirectory that include_paths('cuda') does not carry."""
    found = []
    for pattern in ("/opt/dtk*/include", "/opt/rocm*/include"):
        for directory in sorted(glob.glob(pattern)):
            if os.path.exists(os.path.join(directory, "cusparse.h")):
                found.append(f"-I{directory}")
    return found[:1]


def hip_compat_dir() -> list[str]:
    script = os.path.join(_ROOT, "tools", "hip_compat.py")
    if not os.path.exists(script):
        return []
    out = subprocess.run([sys.executable, script], capture_output=True, text=True)
    directory = out.stdout.strip()
    return [f"-I{directory}"] if directory else []


def build_device_object(source: str, out_obj: str, toolchain: dict[str, str]) -> str | None:
    """Compile a device-only object; try hipcc first, then bare clang++."""
    includes = ([f"-I{_ROOT}/include"]
                + python_include_flags() + torch_include_flags()
                + hip_compat_dir() + cusparse_include_dirs()
                + [f"-I{d}/include" for d in _TOOL_DIRS
                   if os.path.isdir(f"{d}/include")])
    base = ["-O3", "-std=c++17"] + includes

    attempts = []
    if toolchain.get("hipcc"):
        attempts.append([toolchain["hipcc"], "--cuda-device-only", "-x", "hip",
                         "--offload-arch=gfx928", "-c", source, "-o", out_obj] + base)
    if toolchain.get("clangpp"):
        attempts.append([toolchain["clangpp"], "--cuda-device-only",
                         "--cuda-gpu-arch=gfx928", "-x", "hip", "-c", source,
                         "-o", out_obj, "-D__HIP_PLATFORM_AMD__"] + base)

    for command in attempts:
        print(f"  compiling device-only via {os.path.basename(command[0])} "
              f"(torch headers make this slow)...", flush=True)
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode == 0 and os.path.exists(out_obj):
            return command[0]
        lines = [line.strip() for line in (result.stderr or result.stdout).splitlines()
                 if "error" in line.lower()]
        print(f"  ({os.path.basename(command[0])} failed: "
              f"{' | '.join(lines[-3:]) or 'no output'})", flush=True)
    return None


def unbundle_artifact(toolchain: dict[str, str], workdir: str) -> str | None:
    """Extract a gfx928 device object from an existing build artifact.

    Preferred over a fresh compile: it analyses exactly what the last
    build produced, and it is fast."""
    bundler = toolchain.get("bundler")
    if not bundler:
        return None
    artifacts = sorted(glob.glob(os.path.join(_ROOT, "build", "temp*",
                                              "kernels", "gemm", "*.o")))
    artifacts += sorted(glob.glob(os.path.join(_ROOT, "kernels", "gemm", "*.o")))
    artifacts += sorted(glob.glob(os.path.join(_ROOT, "python", "kernels", "_C*.so")))
    print(f"  unbundler trying {len(artifacts)} artifact(s): "
          f"{', '.join(os.path.basename(a) for a in artifacts) or 'none found'}",
          flush=True)
    for artifact in artifacts:
        for targets in ("hipv4-gfx928", "hipgfx928"):
            for bundle_type in ("io", "o"):
                out = os.path.join(workdir, "unbundled.o")
                result = subprocess.run([bundler, f"-type={bundle_type}",
                                         f"-inputs={artifact}",
                                         f"-outputs={out}",
                                         f"-targets={targets}"],
                                        capture_output=True, text=True)
                if result.returncode == 0 and os.path.exists(out) and os.path.getsize(out) > 0:
                    print(f"  unbundled {os.path.basename(artifact)} "
                          f"({targets}, -type={bundle_type})", flush=True)
                    return out
                detail = (result.stderr or result.stdout).strip().splitlines()
                print(f"  ({targets}/{bundle_type} failed: "
                      f"{detail[-1] if detail else 'no output'})", flush=True)
    return None


def kernel_symbols(obj: str, nm: str | None) -> list[str]:
    nm = nm or shutil.which("nm") or ""
    if nm:
        result = subprocess.run([nm, obj], capture_output=True, text=True)
        names = [line.split()[-1] for line in result.stdout.splitlines() if line.strip()]
    else:
        # objdump -t fallback
        result = subprocess.run([sys.executable, "-c", "pass"], capture_output=True, text=True)
        names = []
    return sorted({name for name in names if _KERNEL_RE.search(name)})


def slice_disassembly(text: str, symbol: str) -> str:
    """The objdump region from `<symbol>:` up to the next symbol header."""
    start = text.find(f"<{symbol}>:")
    if start < 0:
        return ""
    next_at = text.find("\n\n", start)
    return text[start:next_at if next_at >= 0 else len(text)]


def stats(region: str) -> dict[str, int]:
    lower = region.lower()
    out = {label: lower.count(token) for token, label in _BUCKETS}
    out["instructions"] = len(re.findall(r"^\s+[a-z][a-z0-9_.]*\s", region, re.M))
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", default="gemm", choices=sorted(SOURCES),
                        help="which kernel source to disassemble")
    parser.add_argument("--dump", metavar="PATH",
                        help="write the full per-kernel disassembly to a file")
    args = parser.parse_args(argv)

    source = SOURCES[args.source]
    toolchain = {
        "hipcc": find_tool(["hipcc"]),
        "clangpp": find_tool(["clang++"]),
        "objdump": find_tool(["llvm-objdump", "amdgpu-objdump", "objdump"]),
        "nm": find_tool(["llvm-nm", "nm"]),
        "bundler": find_tool(["clang-offload-bundler"]),
    }
    print("toolchain:")
    for name, path in toolchain.items():
        print(f"  {name:10s} {path or 'not found'}")

    if not toolchain["objdump"]:
        print("no llvm-objdump found; install/copy one from the DTK llvm dir")
        return 2

    with tempfile.TemporaryDirectory(prefix="gemm-isa-") as workdir:
        dev_obj = unbundle_artifact(toolchain, workdir)
        compiler = "clang-offload-bundler"
        if dev_obj is None:
            dev_obj = os.path.join(workdir, "device.o")
            compiler = build_device_object(source, dev_obj, toolchain)
        if dev_obj is None:
            print("device-only compilation failed on every strategy")
            return 2
        print(f"device object: {dev_obj} (via {os.path.basename(compiler)})")

        result = subprocess.run([toolchain["objdump"], "-d", dev_obj],
                                capture_output=True, text=True)
        text = result.stdout
        symbols = kernel_symbols(dev_obj, toolchain["nm"]) or \
            sorted(set(re.findall(r"<(\S*(?:dense_kernel|grid_pair_kernel)\S*)>:", text)))
        if not symbols:
            print("no kernel symbols found in the object")
            return 2

        dump_handle = open(args.dump, "w") if args.dump else None
        print(f"\n{args.source}: {len(symbols)} kernel(s)")
        header = f"  {'kernel':40s} {'insns':>7s} " + \
            " ".join(f"{label:>12s}" for _, label in _BUCKETS)
        print(header)
        for symbol in symbols:
            region = slice_disassembly(text, symbol)
            if not region:
                continue
            numbers = stats(region)
            short = symbol.replace("_ZN5gemm", "").replace("_ZN10grid_pair", "")[:40]
            print(f"  {short:40s} {numbers['instructions']:7d} "
                  + " ".join(f"{numbers[token]:12d}" for token, _ in _BUCKETS))
            if dump_handle:
                dump_handle.write(f"=== {symbol} ===\n{region}\n\n")
        if dump_handle:
            dump_handle.close()
            print(f"\nfull disassembly: {args.dump}")

        spilled = [symbol for symbol in symbols
                   if "scratch" in slice_disassembly(text, symbol).lower()]
        if spilled:
            print(f"\nSCRATCH (register spill) in: {', '.join(spilled)}")
        else:
            print("\nno scratch spill in any kernel")
    return 0


if __name__ == "__main__":
    sys.exit(main())
