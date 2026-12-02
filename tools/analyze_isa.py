#!/usr/bin/env python3
"""Disassemble the gfx928 ISA of any HIP kernel source, statically.

Answers the inner-loop questions without a profiler: how many mfma the
compiler emitted, how many synchronous LDS reads (ds_read) each burst
carries -- and at what vector width (b128 / b64 / b32), the number the
A-stage layout decision waits on -- how many barriers, and whether
anything spilled to scratch.  The measured theory under test: the wave
stalls ~10 sync loads per staged block against 8-16 mma, so the
ds_read/mfma ratio, the ds_read width mix and a scratch count are the
three numbers to check.

Stages:
  1  locate the toolchain (hipcc / clang++, llvm-objdump, llvm-nm under
     /opt/dtk* /opt/rocm* or PATH)
  2  get the device code as text or objects, in this order of preference:
       a. compile straight to amdgcn assembly (-S): plain .s text with the
          kernel labels and instructions verbatim -- no objdump, no nm, no
          bundle unwrapping.  This is the route that works on a box whose
          GNU binutils cannot read amdgcn ELF objects (exactly what sank
          the object route: GNU objdump/nm found no symbols at all)
       b. unbundle the gfx928 entry out of a built .o -- the bundle IDs
          are read straight out of the artifact header, so the -targets
          string is whatever that build actually used, not a guess
       c. hipcc --cuda-device-only -c / clang++ --cuda-device-only -c
          followed by llvm-objdump
  3  slice per kernel symbol
  4  instruction-mix stats per kernel

Usage:
  python3 tools/analyze_isa.py                     # gemm's four tile kernels
                                                   # compared in one table
  python3 tools/analyze_isa.py --source grid_pair
  python3 tools/analyze_isa.py --source kernels/other/other.cpp   # any HIP source
  python3 tools/analyze_isa.py --source /abs/path/prog.cpp --kernel 'regex'
  python3 tools/analyze_isa.py --dump /tmp/gemm.isa  # full disassembly to a file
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

# A kernel is identified structurally, not by name: in amdgcn .s text an
# entry point ends with s_endpgm, while a plain device function returns
# with s_setpc_b64.  No per-project symbol list can go stale this way.
def is_kernel_region(region: str) -> bool:
    return re.search(r"^\s*s_endpgm\b", region, re.M) is not None


def resolve_source(value: str) -> str | None:
    """A --source value is either one of the shorthands above or the path of
    any readable HIP source file."""
    if value in SOURCES:
        return SOURCES[value]
    return value if os.path.isfile(value) else None

# (key, display label, full mnemonic pattern).  These count static
# instructions, not executed traffic.  Paired LDS accesses have their own
# columns: ds_read2_b32 is not a single ds_read_b32, and st64 is a stride
# variant rather than a different element width.
_BUCKETS = [
    ("mfma", "mfma", r"v_mfma\w*"),
    ("v_mma", "v mma", r"v_mma\w*"),
    ("ds_read", "lds read", r"ds_read\w*"),
    ("ds_read_b128", "rd b128", r"ds_read_b128"),
    ("ds_read_b64", "rd b64", r"ds_read_b64"),
    ("ds_read_b32", "rd b32", r"ds_read_b32"),
    ("ds_read2_b32", "rd2 b32", r"ds_read2(?:st64)?_b32"),
    ("ds_read2_b64", "rd2 b64", r"ds_read2(?:st64)?_b64"),
    ("ds_write", "lds write", r"ds_write\w*"),
    ("ds_write_b128", "wr b128", r"ds_write_b128"),
    ("ds_write_b64", "wr b64", r"ds_write_b64"),
    ("ds_write_b32", "wr b32", r"ds_write_b32"),
    ("ds_write2_b32", "wr2 b32", r"ds_write2(?:st64)?_b32"),
    ("ds_write2_b64", "wr2 b64", r"ds_write2(?:st64)?_b64"),
    ("global_load", "global ld", r"global_load\w*"),
    ("global_load_dwordx4", "gl x4", r"global_load_(?:dwordx4|b128)"),
    ("buffer_load", "buffer load", r"buffer_load\w*"),
    ("s_barrier", "barrier", r"s_barrier"),
    ("scratch", "scratch ops", r"scratch_(?:load|store)\w*"),
]

_OPCODE_RE = re.compile(
    r"((?:s|v|ds|global|flat|buffer|tbuffer|scratch|image)_[a-z0-9_]+|exp)"
    r"(?=\s|$)")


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


def target_arch() -> str:
    """The gfx target to compile for, detected dynamically: the first arch
    in PYTORCH_ROCM_ARCH wins, then rocminfo's first agent (the card the
    pod actually carries -- pods have moved between gfx928 and gfx936
    mid-project), then gfx928 as the historical default.  Never hardcoded:
    the ISA of the wrong arch is worse than no ISA."""
    env = os.environ.get("PYTORCH_ROCM_ARCH", "")
    for arch in re.split(r"[,;\s]+", env):
        if arch.startswith("gfx"):
            return arch
    try:
        listed = subprocess.run(["rocminfo"], capture_output=True, text=True,
                                timeout=30, check=False).stdout
        match = (re.search(r"amdgcn-amd-amdhsa--(gfx[0-9a-f]+)", listed)
                 or re.search(r"\b(gfx[0-9a-f]+)\b", listed))
        if match:
            return match.group(1)
    except Exception:  # noqa: BLE001 - rocminfo missing or slow
        pass
    return "gfx928"


def build_device_object(source: str, out_obj: str, toolchain: dict[str, str],
                        arch: str) -> str | None:
    """Compile a device-only object; try hipcc first, then bare clang++.

    The kernel sources gate their host-only includes behind
    __HIP_DEVICE_COMPILE__, so the device pass needs neither torch nor
    python -- only this tree's headers and the DTK include carrying
    du_mma.h."""
    includes = ([f"-I{_ROOT}/include"]
                + [f"-I{d}/include" for d in _TOOL_DIRS
                   if os.path.isdir(f"{d}/include")])
    base = ["-O3", "-std=c++17"] + includes

    attempts = []
    if toolchain.get("hipcc"):
        attempts.append([toolchain["hipcc"], "--cuda-device-only", "-x", "hip",
                         f"--offload-arch={arch}", "-c", source, "-o", out_obj] + base)
    if toolchain.get("clangpp"):
        attempts.append([toolchain["clangpp"], "--cuda-device-only",
                         f"--cuda-gpu-arch={arch}", "-x", "hip", "-c", source,
                         "-o", out_obj, "-D__HIP_PLATFORM_AMD__"] + base)

    for command in attempts:
        print(f"  compiling device-only via {os.path.basename(command[0])} "
              f"(torch is out of the device pass; this is quick)...", flush=True)
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode == 0 and os.path.exists(out_obj):
            return command[0]
        lines = [line.strip() for line in (result.stderr or result.stdout).splitlines()
                 if "error" in line.lower()]
        print(f"  ({os.path.basename(command[0])} failed: "
              f"{' | '.join(lines[-3:]) or 'no output'})", flush=True)
    return None


def bundle_ids(artifact: str) -> list[str]:
    """Entry IDs straight out of a clang-offload-bundle archive header.

    The bundle keeps each entry's ID (``host-x86_64-unknown-linux``,
    ``hipv4-amdgcn-amd-amdhsa--gfx928``, ...) as plain ASCII after the
    magic and the binary length fields, so a printable-run scan of the
    first kilobyte recovers the IDs that artifact was *actually built
    with* -- which is the only -targets value the unbundler accepts.
    Guessing them is what failed before: 'hipv4-gfx928' is not a parseable
    target, the real one carries the full triple."""
    try:
        with open(artifact, "rb") as handle:
            head = handle.read(1024)
    except OSError:
        return []
    ids = []
    for raw in re.findall(rb"[ -~]{8,}", head):
        text = raw.decode("ascii", "ignore")
        if "gfx" in text or "amdgcn" in text or text.startswith("host-"):
            ids.append(text)
    return ids


def unbundle_one(bundler: str, artifact: str, workdir: str, targets: str,
                 bundle_type: str) -> str | None:
    """One extraction attempt; prints its own failure line."""
    out = os.path.join(workdir, "unbundled.o")
    result = subprocess.run([bundler, f"-type={bundle_type}",
                             f"-inputs={artifact}", f"-outputs={out}",
                             f"-targets={targets}"],
                            capture_output=True, text=True)
    if result.returncode == 0 and os.path.exists(out) and os.path.getsize(out) > 0:
        print(f"  unbundled {os.path.basename(artifact)} "
              f"({targets}, -type={bundle_type})", flush=True)
        return out
    detail = (result.stderr or result.stdout).strip().splitlines()
    print(f"  ({os.path.basename(artifact)} {targets}/{bundle_type} failed: "
          f"{detail[-1] if detail else 'no output'})", flush=True)
    return None


def build_device_asm(source: str, out_asm: str, toolchain: dict[str, str],
                     arch: str) -> str | None:
    """Compile straight to amdgcn assembly text (-S).

    The .s text carries the kernel labels and instructions verbatim, so this
    route needs neither objdump nor nm nor bundle unwrapping -- the portable
    fallback when the box has no llvm-objdump and its GNU binutils cannot
    read amdgcn ELF objects."""
    includes = ([f"-I{_ROOT}/include"]
                + [f"-I{d}/include" for d in _TOOL_DIRS
                   if os.path.isdir(f"{d}/include")])
    base = ["-O3", "-std=c++17"] + includes
    attempts = []
    if toolchain.get("hipcc"):
        attempts.append([toolchain["hipcc"], "--cuda-device-only", "-x", "hip",
                         f"--offload-arch={arch}", "-S", source, "-o", out_asm] + base)
    if toolchain.get("clangpp"):
        attempts.append([toolchain["clangpp"], "--cuda-device-only", "-S",
                         f"--cuda-gpu-arch={arch}", "-x", "hip", source,
                         "-o", out_asm, "-D__HIP_PLATFORM_AMD__"] + base)

    for command in attempts:
        print(f"  compiling to assembly via {os.path.basename(command[0])} (quick)...",
              flush=True)
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode == 0 and os.path.exists(out_asm) and os.path.getsize(out_asm):
            return command[0]
        lines = [line.strip() for line in (result.stderr or result.stdout).splitlines()
                 if "error" in line.lower()]
        print(f"  ({os.path.basename(command[0])} -S failed: "
              f"{' | '.join(lines[-3:]) or 'no output'})", flush=True)
    return None


def asm_symbols(text: str) -> list[str]:
    """Function symbols out of a .s text: the .globl declarations.  This
    includes device helpers that survived inlining; is_kernel_region
    filters them afterwards."""
    names = re.findall(r"(?:\.globl|\.global|\.weak)\s+([_a-zA-Z][\w.]*)", text)
    return sorted(set(names))


def asm_symbol_spans(text: str, symbols: list[str]) -> list[tuple[str, str]]:
    """Kernel regions out of a clang -S assembly: from each kernel's
    column-0 label to the NEXT KERNEL's label.

    The naive "next column-0 line" cut empties every region on amdgcn:
    LLVM writes basic-block markers (`; %bb.0:`) and block labels
    (`.LBB0_2:`) at column 0 as well, so the first cut produced the
    all-zero ISA table.  Between-kernel-label slicing is the only cut
    that holds."""
    marks: list[tuple[int, str]] = []
    for symbol in symbols:
        match = re.search(rf"^{re.escape(symbol)}:", text, re.M)
        if match:
            marks.append((match.start(), symbol))
    marks.sort()
    spans: list[tuple[str, str]] = []
    for index, (pos, symbol) in enumerate(marks):
        end = marks[index + 1][0] if index + 1 < len(marks) else len(text)
        spans.append((symbol, text[pos:end]))
    return spans


def unbundle_artifact(toolchain: dict[str, str], workdir: str,
                      artifacts: list[str] | None = None,
                      source: str | None = None,
                      arch: str = "gfx928") -> str | None:
    """Extract a gfx device object out of an existing build artifact.

    Preferred over a fresh compile: it analyses exactly what the last
    build produced, and it is fast.  The -targets string comes from the
    artifact's own header (bundle_ids); the two literal guesses only run
    when the header scan found nothing, and they follow `arch`.  With
    `source` given, an artifact that predates it draws a warning: that
    disassembly is of the old code."""
    bundler = toolchain.get("bundler")
    if not bundler:
        return None
    if artifacts is None:
        folder = os.path.dirname(source) if source else ""
        patterns = [os.path.join(folder, "*.o")] if folder else []
        try:
            rel = os.path.relpath(folder, _ROOT)
        except ValueError:
            rel = ""
        if rel and not rel.startswith(".."):
            patterns.insert(0, os.path.join(_ROOT, "build", "temp*", rel, "*.o"))
        artifacts = []
        for pattern in patterns:
            artifacts += sorted(glob.glob(pattern))
    print(f"  unbundler trying {len(artifacts)} artifact(s): "
          f"{', '.join(os.path.basename(a) for a in artifacts) or 'none found'}",
          flush=True)
    guesses = (f"hipv4-amdgcn-amd-amdhsa--{arch}", f"hip-amdgcn-amd-amdhsa--{arch}")
    for artifact in artifacts:
        ids = [i for i in bundle_ids(artifact) if "gfx" in i]
        tries = ids + [g for g in guesses if g not in ids]
        for targets in tries:
            for bundle_type in ("o", "io"):
                out = unbundle_one(bundler, artifact, workdir, targets, bundle_type)
                if out:
                    if source:
                        try:
                            if os.path.getmtime(artifact) < os.path.getmtime(source):
                                print(f"  note: {os.path.basename(artifact)} predates "
                                      f"{os.path.basename(source)}; this is a disassembly "
                                      f"of the OLD code -- rebuild first for the new one",
                                      flush=True)
                        except OSError:
                            pass
                    return out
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
    return sorted(set(names))


def slice_disassembly(text: str, symbol: str) -> str:
    """The objdump region from `<symbol>:` up to the next symbol header."""
    start = text.find(f"<{symbol}>:")
    if start < 0:
        return ""
    next_at = text.find("\n\n", start)
    return text[start:next_at if next_at >= 0 else len(text)]


def stats(region: str) -> dict[str, int]:
    """Opcode-level counts over one kernel's asm text.

    The old substring counts over the whole region matched the word
    "scratch" inside metadata (the 4-per-kernel ScratchSize lines) and
    could not tell ds_read2 pairs from single b32 reads.  Now every line
    is stripped of its comment, skipped unless it starts with a real
    opcode, and bucketed by full-mnemonic match -- a count in the total
    AND its width bucket, the way the table is meant to be read.  Keys
    are bucket keys; labels are display-only."""
    counts = {key: 0 for key, _label, _pattern in _BUCKETS}
    counts["instructions"] = 0
    for raw in region.splitlines():
        line = raw.split(";", 1)[0].strip()
        if not line or line.startswith(".") or line.endswith(":"):
            continue
        match = _OPCODE_RE.match(line)
        if not match:
            continue
        opcode = match.group(1)
        counts["instructions"] += 1
        for key, _label, pattern in _BUCKETS:
            if re.fullmatch(pattern, opcode):
                counts[key] += 1
    return counts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", default="gemm",
                        help="kernel shorthand (%s) or the path of any HIP "
                             "source file" % ", ".join(sorted(SOURCES)))
    parser.add_argument("--kernel", default=None, metavar="REGEX",
                        help="only analyze kernel symbols matching this regex "
                             "(default: every kernel)")
    parser.add_argument("--dump", metavar="PATH",
                        help="write the full per-kernel disassembly to a file")
    args = parser.parse_args(argv)

    source = resolve_source(args.source)
    if source is None:
        print(f"unknown --source {args.source!r}: not one of "
              f"{', '.join(sorted(SOURCES))} and not a readable file")
        return 2
    arch = target_arch()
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
    print(f"  {'arch':10s} {arch} "
          f"({'PYTORCH_ROCM_ARCH' if os.environ.get('PYTORCH_ROCM_ARCH') else 'detected'})")

    if not toolchain["objdump"]:
        print("no llvm-objdump found; install/copy one from the DTK llvm dir")
        return 2

    with tempfile.TemporaryDirectory(prefix="gemm-isa-") as workdir:
        text = ""
        symbols: list[str] = []
        from_asm = False

        # Route 1: straight to amdgcn assembly.  No objdump, no nm, no
        # unbundling -- this is the route that works on a box whose GNU
        # binutils cannot read amdgcn ELF objects.
        asm_path = os.path.join(workdir, "device.s")
        asm_compiler = build_device_asm(source, asm_path, toolchain, arch)
        if asm_compiler:
            text = open(asm_path, errors="replace").read()
            symbols = asm_symbols(text)
            if symbols:
                from_asm = True
                print(f"device assembly via {os.path.basename(asm_compiler)}: "
                      f"{len(symbols)} symbol label(s)")

        if not symbols:
            # Route 2: object route -- unbundle a built artifact or compile
            # -c, then disassemble with llvm-objdump.
            dev_obj = unbundle_artifact(toolchain, workdir, source=source, arch=arch)
            via = "clang-offload-bundler"
            if dev_obj is None:
                candidate = os.path.join(workdir, "device.o")
                compiler = build_device_object(source, candidate, toolchain, arch)
                if compiler is None:
                    print("device-only compilation failed on every strategy")
                    return 2
                via = compiler
                #: A device-only compile can itself come out as a bundle; unwrap
                #: that with the same ID discovery before disassembling.
                dev_obj = unbundle_artifact(toolchain, workdir,
                                            artifacts=[candidate],
                                            arch=arch) or candidate
            print(f"device object: {dev_obj} (via {os.path.basename(via)})")
            if "llvm" not in toolchain["objdump"]:
                print("note: only the system GNU objdump was found; it cannot "
                      "disassemble amdgcn -- route 1 (-S) is the one that works here")
            result = subprocess.run([toolchain["objdump"], "-d", dev_obj],
                                    capture_output=True, text=True)
            text = result.stdout
            symbols = kernel_symbols(dev_obj, toolchain["nm"]) or \
                sorted(set(re.findall(r"<([_a-zA-Z][\w.]*)>:", text)))

        if not symbols:
            print("no symbols found on any route")
            return 2

        if from_asm:
            regions = dict(asm_symbol_spans(text, symbols))
        else:
            regions = {symbol: slice_disassembly(text, symbol)
                       for symbol in symbols}
        # Structural kernel filter first (s_endpgm), then the optional
        # --kernel regex.  Name lists went stale once already.
        selected = [symbol for symbol in symbols
                    if is_kernel_region(regions.get(symbol, ""))]
        if args.kernel:
            pattern = re.compile(args.kernel)
            selected = [symbol for symbol in selected if pattern.search(symbol)]
        if not selected:
            print("no kernel entry points found "
                  "(no symbol region ends with s_endpgm)")
            return 2

        dump_handle = open(args.dump, "w") if args.dump else None
        print(f"\n{args.source}: {len(selected)} kernel(s)")
        header = f"  {'kernel':40s} {'insns':>7s} " + \
            " ".join(f"{label:>12s}" for _key, label, _pattern in _BUCKETS)
        print(header)
        for symbol in selected:
            region = regions.get(symbol, "")
            if not region:
                continue
            numbers = stats(region)
            short = symbol.replace("_ZN4gemm", "").replace("_ZN9grid_pair", "")[:40]
            print(f"  {short:40s} {numbers['instructions']:7d} "
                  + " ".join(f"{numbers[token]:12d}"
                             for token, _label, _pattern in _BUCKETS))
            if dump_handle:
                dump_handle.write(f"=== {symbol} ===\n{region}\n\n")
        if dump_handle:
            dump_handle.close()
            print(f"\nfull disassembly: {args.dump}")

        #: Spills are real scratch_(load|store) instructions; the region text
        #: also carries ScratchSize metadata that substring matching misread
        #: as a spill in every kernel (the 4-per-kernel false alarm).
        spilled = [symbol for symbol in selected
                   if stats(regions.get(symbol, ""))["scratch"] > 0]
        if spilled:
            print(f"\nSCRATCH (register spill) in: {', '.join(spilled)}")
        else:
            print("\nno scratch spill in any kernel")
    return 0


if __name__ == "__main__":
    sys.exit(main())
