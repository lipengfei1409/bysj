"""Structural tests for the ops/ + dmk/ split.

``include/ops/`` owns the operator templates and the factory; ``include/dmk/`` owns
what persistent scheduling needs.  The split is only worth anything if it holds:
an op must not reach into the runtime, the runtime must not own op templates, and
every pair that shares arithmetic must share it through a header rather than by
duplicating it.
"""

from __future__ import annotations

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
#: Every header, and every implementation, lives under `include/`.
OPS = ROOT / "include" / "ops"
DMK = ROOT / "include" / "dmk"
DMK_HDR = DMK
#: The dense GEMM kernel lives in kernels/gemm/gemm.cpp, which also builds standalone
#: with that directory's Makefile.  It carries its own Python binding; nothing under
#: `include/` names a kernel -- the build generates `build/kernel_registry.inc`.
GEMM_KERNEL = ROOT / "kernels" / "gemm" / "gemm.cpp"
GEMM_ADAPTER = ROOT / "kernels" / "gemm" / "gemm.cpp"


def _headers(directory: Path) -> list[Path]:
    """Source headers of a directory, excluding torch's hipified copies.

    hipify writes `<name>_hip.h` / `<name>_hip.cpp` next to the sources before
    compiling them, so a built tree contains build output that looks like source.  It
    is in `.gitignore`, and these checks are about the files we write.
    """
    return sorted(p for p in directory.glob("*.h") if not p.name.endswith("_hip.h"))


class NamespaceTests(unittest.TestCase):
    """Which namespace each shared name lives in -- the mistake that cost two builds."""

    def test_the_launcher_qualifies_every_shared_name(self) -> None:
        launcher = (DMK / "megakernel.h").read_text()
        # `tensor` and `config` are aliases inside dmk::mk, not members of dmk;
        # kLaunchBytes is in ops, not in ops::config.
        for wrong in ("dmk::tensor::", "dmk::config::", "dmk::mk::config::kLaunchBytes"):
            self.assertNotIn(wrong, launcher, wrong)
        self.assertIn("ops::tensor::from_torch", launcher)
        self.assertIn("ops::config::kInstructionWidth", launcher)
        # the launch mechanics live further down in this same header, which is
        # where the LDS request and the grid size now are
        shared = (DMK_HDR / "megakernel.h").read_text()
        self.assertIn("config::kThreads", shared)
        self.assertIn("kLaunchBytes", shared)

    def test_k_launch_bytes_is_defined_in_ops_not_config(self) -> None:
        config = (OPS / "config.h").read_text()
        marker = config.index("kLaunchBytes =")
        before = config[:marker]
        # the nearest preceding namespace close tells which namespace we are in
        self.assertGreater(before.rindex("}  // namespace ops::config"),
                           before.rfind("namespace ops::config {"),
                           "kLaunchBytes unexpectedly moved inside ops::config")
        self.assertIn("using ops::kLaunchBytes;", (DMK_HDR / "megakernel.h").read_text())


class TwoPhaseLookupTests(unittest.TestCase):
    """Names used inside dmk templates must be visible at the definition site."""

    def test_every_ops_name_used_in_the_runtime_is_imported(self) -> None:
        # `make_op<Globals, Ops...>` is a template-id with explicit arguments: it
        # resolves at the definition site and never through ADL, so a missing
        # `using` is a hard error rather than a fallback.
        for header in ("state.h", "controller.h"):
            text = (DMK_HDR / header).read_text()
            for name in ("make_op", "BaseOp", "InstructionState"):
                if f"{name}<" in text:
                    self.assertIn(f"using ops::{name};", text, f"{header}: {name}")

    def test_the_runtime_does_not_use_unqualified_op_names(self) -> None:
        # Everything in ops/ is reached through a `using` or a qualified name.
        for header in ("state.h", "controller.h", "megakernel.h", "gemm_flat.h"):
            text = (DMK_HDR / header).read_text()
            self.assertNotIn("dmk::tensor::", text)
            self.assertNotIn("dmk::config::", text)


class StandaloneKernelNamespaceTests(unittest.TestCase):
    """A kernel outside `ops/` must import the names it borrows."""

    def test_the_dense_kernel_names_dumma_itself(self) -> None:
        # kernels/gemm/ sits outside `ops/` and has no `config`/`dumma` alias, so it
        # reaches the native DUMMA namespace through one `native` alias of its own.
        kernel = GEMM_KERNEL.read_text()
        self.assertIn("namespace native = ::du::dumma;", kernel)
        self.assertIn("::du::dumma::DUFragment", kernel)

    def test_the_flat_kernel_inherits_the_runtime_aliases(self) -> None:
        # It lives in dmk::mk, where megakernel.h already aliases config/lds/tensor.
        flat = (DMK / "gemm_flat.h").read_text()
        self.assertIn("namespace dmk::mk {", flat)
        # config comes from megakernel.h; the fragment API does not, because only a
        # kernel uses it -- and using it without the alias was this file's first build
        self.assertNotIn("namespace config =", flat)
        self.assertIn("namespace dumma = ops::dumma;", flat)


class LdsStrideTests(unittest.TestCase):
    """The dense kernel's LDS rows are padded, and why that is not a swizzle."""

    def test_the_stage_strides_are_padded(self) -> None:
        kernel = GEMM_KERNEL.read_text()
        self.assertIn("static constexpr int stride_a = kt + kPad;", kernel)
        self.assertIn("static constexpr int stride_b = NT + kPad;", kernel)
        # `kt` counts k values per stage; it is a whole number of k8 fragments
        self.assertNotIn("kt * kKT", kernel)
        # the fragment loader is told the padded stride, which is the whole point
        self.assertIn("static_cast<unsigned>(G::stride_a)", kernel)
        self.assertIn("static_cast<unsigned>(G::stride_b)", kernel)

    def test_the_k_loop_pays_one_barrier_per_block(self) -> None:
        # A single stage buffer needs two (wrote-then-read, read-then-overwrite); the
        # ping-pong pair needs one, and that is where the second barrier went.
        kernel = GEMM_KERNEL.read_text()
        loop = kernel[kernel.index("for (size_t k0 = 0, buffer = 0;"):
                      kernel.index("    // Epilogue")]
        # one barrier per k-block: the write went to the buffer nobody reads
        self.assertEqual(loop.count("__syncthreads()"), 1)
        self.assertIn("stage_a_buffer[2]", kernel)
        self.assertIn("stage_b_buffer[2]", kernel)
        # the next block's global reads are issued before the mma of the current one
        self.assertLess(loop.index("stage_block<G>(false"), loop.index("ld_matrix"))
        self.assertLess(loop.index("ld_matrix"), loop.index("stage_block<G>(true"))

    def test_the_padding_is_explained_as_a_loader_constraint(self) -> None:
        # A swizzled stage would disagree with `ld_matrix`, which only takes a leading
        # dimension -- that must be written down or the next reader will "fix" it.
        kernel = GEMM_KERNEL.read_text()
        self.assertIn("du_load_matrix_sync", kernel)
        self.assertIn("row-major", kernel)
        self.assertIn("padding", kernel)


class StageIndexMathTests(unittest.TestCase):
    """The staging index math, as the kernel computes it.

    Staging walks the stage in float4: a stage is `rows` x `columns` floats, so `columns /
    4` vectors per row, and each thread's slot covers four consecutive floats.  Treating
    the k count as a *tile* width instead made each thread address a 64-wide row inside an
    8-wide stage, which wrote past its row and read the wrong element -- 96% of the output
    wrong, with no compilation error.  This models the same arithmetic and asserts the two
    properties that failure broke: every stage element is visited exactly once, and no
    visit leaves its row.
    """

    #: Mirrors the defaults in kernels/gemm/gemm.cpp (eight waves x 64 lanes).
    MT, NT, KT, PAD, THREADS, STEPS = 128, 64, 8, 4, 512, 1

    def _visit(self, rows: int, columns: int, stride: int) -> set[tuple[int, int]]:
        cols4 = columns // 4                  # float4 per row
        slots4 = rows * cols4                 # total float4
        regs = -(-slots4 // self.THREADS)
        visited: set[tuple[int, int]] = set()
        for tid in range(self.THREADS):
            for chunk in range(regs):
                slot = tid + chunk * self.THREADS
                if slot >= slots4:
                    break
                row, col4 = slot // cols4, slot % cols4
                self.assertLess(row, rows)
                for i in range(4):
                    visited.add((row, col4 * 4 + i))
        return visited

    def test_the_a_stage_is_covered_exactly_once(self) -> None:
        columns = self.KT * self.STEPS          # k values == A columns
        visited = self._visit(self.MT, columns, columns + self.PAD)
        self.assertEqual(len(visited), self.MT * columns)

    def test_the_b_stage_is_covered_exactly_once(self) -> None:
        rows = self.KT * self.STEPS             # k values == B rows
        visited = self._visit(rows, self.NT, self.NT + self.PAD)
        self.assertEqual(len(visited), rows * self.NT)

    def test_the_source_names_the_k_value_count_as_the_column_count(self) -> None:
        kernel = GEMM_KERNEL.read_text()
        self.assertIn("const int row = slot / cols4;", kernel)
        self.assertIn("const int col4 = slot % cols4;", kernel)
        self.assertNotIn("kt * kKT", kernel)
        # A passes its k count as the row width, B passes n: one float4 walk, two meanings
        self.assertIn("walk(G::mt, G::kt, G::stride_a", kernel)
        self.assertIn("walk(G::kt, G::nt, G::stride_b", kernel)
        for bound in ("stride_a * 4 % 16 == 0",
                      "slots_a == MT * kt",
                      "slots_b == kt * NT",
                      "regs4_a * kThreads >= vecs_a"):
            self.assertIn(bound, kernel)


class TileShapeTests(unittest.TestCase):
    """One tile (eight waves need a 128-row minimum), and the epilogue strip that keeps it small."""

    def test_the_single_tile_launch_lives_in_the_kernel_header(self) -> None:
        # The launch function is in gemm.cpp (shared by the bench and the adapter);
        # the adapter only converts tensors and calls it.
        kernel = GEMM_KERNEL.read_text()
        self.assertIn("inline void launch(const DenseGemm& g, hipStream_t stream = 0)",
                      kernel)
        self.assertIn(
            "hipLaunchKernelGGL(dense_kernel_128x64, grid, kThreads, 0, stream, g)",
            kernel)
        self.assertNotIn("dense_kernel_64x64", kernel)
        adapter = GEMM_ADAPTER.read_text()
        self.assertIn("gemm::launch(g, at::cuda::getCurrentCUDAStream())", adapter)

    def test_the_tile_geometry_is_derived_from_the_pair(self) -> None:
        kernel = GEMM_KERNEL.read_text()
        for line in ("static constexpr int rows_per_wave = MT / kWaves;",
                     "static constexpr int fragments = row_halves * groups;",
                     "static constexpr int stride_a = kt + kPad;",
                     "static constexpr int kt = KK;",
                     "static constexpr int stride_b = NT + kPad;",
                     "static constexpr int chunk_rows = DPA4_DENSE_CCHUNK ? 16 : MT;"):
            self.assertIn(line, kernel)

    def test_all_fragments_are_loaded_before_any_mma(self) -> None:
        # Four independent accumulator chains per wave are the point of the wide tile;
        # they only help if the loads are issued together instead of one per mma.
        kernel = GEMM_KERNEL.read_text()
        loop = kernel[kernel.index("for (int step = 0; step < G::steps; ++step)"):
                      kernel.index("// One barrier covers both")]
        first_mma = loop.index("mma(")
        self.assertLess(loop.index("a_fragment[half]"), first_mma)
        self.assertLess(loop.index("b_fragment[group]"), first_mma)
        self.assertNotIn("ld_matrix", loop[first_mma:])

    def test_the_epilogue_defaults_to_one_strip_of_rows(self) -> None:
        # A whole-tile C buffer at 128 rows is 32 KiB, which costs a block per CU; one
        # 16-row strip keeps even the 128x64 tile at more blocks per CU.
        kernel = GEMM_KERNEL.read_text()
        self.assertIn("static constexpr int chunk_rows = DPA4_DENSE_CCHUNK ? 16 : MT;",
                      kernel)


class KernelLinkageTests(unittest.TestCase):
    """A `__global__` in an anonymous namespace cannot be launched by name.

    The runtime resolves a launch through the symbol table, and an internal-linkage kernel
    mangles as `_ZN12_GLOBAL__N_1...`: the lookup fails and the process aborts with
    "Cannot find Symbol with name", which reads like a device driver problem.  Every kernel
    here therefore sits in a named namespace.
    """

    #: file -> the named namespace its kernel is declared in
    KERNELS = {
        "kernels/gemm/gemm.cpp": "namespace gemm {",
        "include/dmk/gemm_flat.h": "namespace dmk::mk {",
        "include/dmk/megakernel.h": "namespace dmk::mk {",
    }

    def test_every_device_kernel_has_external_linkage(self) -> None:
        for name, namespace in self.KERNELS.items():
            lines = (ROOT / name).read_text().splitlines()
            # the first *declaration* of a kernel, not a mention in a comment
            kernel_line = next(
                (index for index, line in enumerate(lines)
                 if re.match(r"^\s*__global__", line)),
                None,
            )
            self.assertIsNotNone(kernel_line, name)
            before = "\n".join(lines[:kernel_line])
            self.assertIn(namespace, before, f"{name}: kernel needs a named namespace")
            # the innermost namespace *definition* before the kernel must be the named
            # one (namespace aliases like `namespace config = ops::config;` are not it)
            definitions = [
                line.strip() for line in before.splitlines()
                if re.match(r"^namespace [\w:]+ \{$", line.strip())
            ]
            self.assertTrue(definitions, f"{name}: no namespace definition")
            self.assertEqual(definitions[-1], namespace,
                             f"{name}: the innermost namespace is not the named one")

    def test_the_dense_kernels_are_not_templates(self) -> None:
        # A templated `__global__` is registered under a mangled name this runtime failed
        # to resolve at launch, so the kernels are plain functions over a templated body.
        kernel = GEMM_KERNEL.read_text()
        self.assertIn("}  // namespace gemm", kernel)
        self.assertIn("__device__ __forceinline__ void dense_body(const DenseGemm& g)",
                      kernel)
        self.assertNotIn("dense_kernel_64x64", kernel)
        # the one definition lives in the header (self-contained), over the templated body
        self.assertIn("dense_body<Tile<128, 64, 8>>(g)", kernel)
        # the adapter calls the shared launch, so the kernel is launched in one place
        adapter = GEMM_ADAPTER.read_text()
        self.assertIn("gemm::launch(g, at::cuda::getCurrentCUDAStream())", adapter)
        self.assertNotIn("DENSE_GEMM_LAUNCH", adapter)
        # no `__global__` may be templated
        for text in (kernel,):
            for line in text.splitlines():
                if (line.strip().startswith("template")
                        or line.strip().startswith("__global__")):
                    self.assertFalse(
                        line.strip().startswith("__global__") and "<" in line.split("(")[0],
                        line,
                    )


class BlockOrderTests(unittest.TestCase):
    """The L2-friendly block remap must be a bijection over the tile grid."""

    GROUP = 8

    def _map(self, tiles_m: int, tiles_n: int, group: int) -> list[tuple[int, int]]:
        order = []
        for by in range(tiles_m):
            for bx in range(tiles_n):
                pid = bx + by * tiles_n
                per_group = group * tiles_n
                first_m = (pid // per_group) * group
                rows = min(group, tiles_m - first_m)
                order.append((first_m + (pid % per_group) % rows,
                              (pid % per_group) // rows))
        return order

    def test_every_tile_is_visited_exactly_once(self) -> None:
        for tiles_m, tiles_n in ((16, 32), (4, 8), (1, 32), (33, 7), (5, 5)):
            for group in (1, 2, 4, 8):
                order = self._map(tiles_m, tiles_n, group)
                self.assertEqual(len(set(order)), tiles_m * tiles_n)
                for m, n in order:
                    self.assertTrue(0 <= m < tiles_m and 0 <= n < tiles_n)

    def test_the_remap_is_gone_because_it_measured_nothing(self) -> None:
        kernel = GEMM_KERNEL.read_text()
        self.assertNotIn("DPA4_DENSE_SWIZZLE", kernel)


class StageBufferTests(unittest.TestCase):
    """The stage is two buffers, always: one barrier per k-block, one write target."""

    def test_two_buffers_and_one_barrier(self) -> None:
        kernel = GEMM_KERNEL.read_text()
        self.assertIn("stage_a_buffer[2]", kernel)
        self.assertIn("stage_b_buffer[2]", kernel)
        loop = kernel[kernel.index("for (size_t k0 = 0, buffer = 0;"):
                      kernel.index("    // Epilogue")]
        self.assertEqual(loop.count("__syncthreads()"), 1)

    def test_the_one_buffer_forms_are_gone(self) -> None:
        kernel = GEMM_KERNEL.read_text()
        for gone in ("STAGES", "kOneBuffer", "dense_kernel_128x64_1", "wide1", "square1"):
            self.assertNotIn(gone, kernel)


class SingleTranslationUnitTests(unittest.TestCase):
    """The whole framework is one TU now, so a file-local duplicate is a redefinition.

    Two anonymous namespaces inside one translation unit are the *same* namespace:
    a helper defined in two headers that a single `build/extension.cpp` includes
    fails to compile, which is how `tileable` was caught.
    """

    def test_the_shared_shape_predicate_is_defined_once(self) -> None:
        holders = [p.name for p in DMK_HDR.glob("*.h")
                   if "bool tileable(" in p.read_text()]
        self.assertEqual(holders, ["megakernel.h"])


class HipifyDisabledTests(unittest.TestCase):
    """The build must not hipify: this tree is HIP already.

    torch's `CUDAExtension` hipifies every HIP build and writes `<name>_hip.h`
    copies next to the sources.  Nothing here needs rewriting, and the copies are
    what the compiler ends up reporting errors against.
    """

    def test_the_build_turns_hipify_off(self) -> None:
        setup_py = (ROOT / "setup.py").read_text()
        self.assertIn("def _disable_hipify()", setup_py)
        self.assertIn("hipify_python.hipify = lambda *args, **kwargs: {}", setup_py)
        # and it is applied before the compiler runs
        build = setup_py.split("class QuietBuildExt", 1)[1]
        self.assertIn("_disable_hipify()", build.split("BUILD_LOG", 1)[0])


class NoCudaSyntaxTests(unittest.TestCase):
    """The tree is HIP-native, so torch's hipify step has nothing to rewrite.

    `<<< >>>` is the one CUDA-only construct hipify still changes here.  Writing
    `hipLaunchKernelGGL` instead keeps every source identical to its hipified
    copy, which is what keeps the `_hip.h` twins harmless.
    """

    def test_no_chevron_launches(self) -> None:
        sources = [
            *sorted((ROOT / "include").rglob("*.h")),
            *sorted((ROOT / "kernels").rglob("*.cpp")),
        ]
        for path in sources:
            if path.name.endswith("_hip.h") or path.name.endswith("_hip.cpp"):
                continue  # hipify's own copies, which may legitimately contain it
            self.assertNotIn("<<<", path.read_text(), str(path.relative_to(ROOT)))


class PreprocessorBalanceTests(unittest.TestCase):
    """Every `#if` in a kernel source needs its `#endif`.

    A removed `#endif` is a syntax error the compiler reports at the *end* of the file,
    three hunks away from where it was lost -- and on this project that is a round trip
    to another machine.
    """

    def test_kernel_sources_have_balanced_conditionals(self) -> None:
        for name in ("kernels/gemm/gemm.cpp", "include/bindings.h",
                     "include/dmk/dmk.h", "include/dmk/gemm_flat.h",
                     "include/dmk/megakernel.h"):
            text = (ROOT / name).read_text()
            opens = len(re.findall(r"^\s*#if", text, re.MULTILINE))
            closes = len(re.findall(r"^\s*#endif", text, re.MULTILINE))
            self.assertEqual(opens, closes, f"{name}: {opens} #if, {closes} #endif")

    def test_the_build_does_not_pass_unknown_extension_options(self) -> None:
        # setuptools warns "Unknown Extension options" for names CUDAExtension does
        # not take, and the warning arrives in the middle of a build log.
        setup_py = (ROOT / "setup.py").read_text()
        for unknown in ("extra_ldflags", "extra_link_args=["):
            self.assertNotIn(unknown, setup_py, unknown)


class BuildIncludePathTests(unittest.TestCase):
    """A cwd-relative include dir breaks every header include from a subdirectory."""

    def test_the_include_dirs_are_absolute(self) -> None:
        # torch's ninja backend runs the compiler from the build temp directory,
        # so a relative `-Iinclude` points at nothing there and no header can be
        # found.  Every include dir must be absolute.
        setup_py = (ROOT / "setup.py").read_text()
        self.assertIn("ROOT = pathlib.Path(__file__).resolve().parent", setup_py)
        self.assertIn("INCLUDE = ROOT / \"include\"", setup_py)
        self.assertIn("str(INCLUDE)", setup_py)
        self.assertNotIn('include_dirs=["include"]', setup_py)

    def test_the_launcher_reaches_the_operator_headers(self) -> None:
        launcher = (DMK / "megakernel.h").read_text()
        for used in ('#include "ops/gemm.h"', '#include "ops/noop.h"'):
            self.assertIn(used, launcher)
        # `#include "ops.h"` resolves only through the include dir, which is the
        # path the build above guarantees.
        self.assertIn('#include "checks.h"', launcher)
        # the launch itself is shared, not re-implemented here: `launch_kernel`
        # and the LDS reservation sit in this header, above the entry point.
        self.assertIn("inline bool launch_kernel(", launcher)
        self.assertNotIn('hipFuncSetAttribute', launcher.split(
            "inline bool launch_kernel(")[1])
        self.assertIn("launch_kernel(mk_all, g, blocks", launcher)
        self.assertIn("bool launch(const MkGlobals& g", launcher)


class GemmWaveContractTests(unittest.TestCase):
    """The host and the kernel must agree on how many tiles one instruction covers."""

    def test_the_block_shape(self) -> None:
        header = (OPS / "config.h").read_text()
        consumers = int(re.search(r"kConsumerWaves\s*=\s*(\d+)", header).group(1))
        service = int(re.search(r"kServiceWaves\s*=\s*(\d+)", header).group(1))
        wave = int(re.search(r"kWaveSize\s*=\s*(\d+)", header).group(1))
        self.assertEqual(consumers, 1)
        self.assertEqual((consumers + service) * wave, 256)
        # one C page per consumer wave, plus the A and B pages
        pages = int(re.search(r"kNumPages\s*=\s*(\d+)", header).group(1))
        self.assertGreaterEqual(pages, 2 + consumers)

    def test_the_tile_run_length_matches_the_consumer_wave_count(self) -> None:
        from dmk.model_types import GEMM_TILES_PER_INSTRUCTION

        header = (OPS / "config.h").read_text()
        match = re.search(r"kConsumerWaves\s*=\s*(\d+)", header)
        self.assertIsNotNone(match, "config.h no longer defines kConsumerWaves")
        self.assertEqual(int(match.group(1)), GEMM_TILES_PER_INSTRUCTION,
                         "host GEMM_TILES_PER_INSTRUCTION drifted from config.h")

    def test_the_kernel_stages_one_slice_per_wave(self) -> None:
        gemm = (OPS / "gemm.h").read_text()
        self.assertIn("kTilesPerInstruction = config::kConsumerWaves", gemm)
        self.assertIn("wave * kSliceElements", gemm)
        # every consumer wave computes, so run() must not gate on `wave == 0`
        self.assertNotIn("if (wave == 0) {", gemm.split("__device__ void store")[0])

    def test_the_kernel_declares_its_block_size(self) -> None:
        # A kernel compiled without `__launch_bounds__` gets hipcc's default, and the
        # three service waves beyond it are silently dropped at launch: correct for a
        # single-tile shape, wrong for everything else.
        kernel = (DMK / "megakernel.h").read_text()
        self.assertIn("__launch_bounds__(config::kThreads) mk_all", kernel)
        # the role-free kernel declares its own block: it is not the scheduler's
        flat = (DMK / "gemm_flat.h").read_text()
        self.assertIn("__launch_bounds__(kFlatThreads)", flat)
        self.assertNotIn("config::kThreads", flat)
        self.assertIn("kFlatWaves = 4", flat)
        # ...and a clamped launch is refused instead of run: the driver would
        # otherwise drop the service waves without a word.
        shared = (DMK_HDR / "megakernel.h").read_text()
        self.assertIn("maxThreadsPerBlock", shared)
        self.assertIn("__launch_bounds__(<block size>) to the kernel", shared)
        self.assertIn("uint32_t threads = config::kThreads", shared)
        self.assertIn("kThreads = kTotalWaves * kWaveSize", (OPS / "config.h").read_text())

    def test_the_k_loop_is_unrolled(self) -> None:
        gemm = (OPS / "gemm.h").read_text()
        self.assertIn("#pragma unroll", gemm.split("__device__ void run")[1])


class LayoutTests(unittest.TestCase):
    def test_ops_holds_the_templates_and_the_factory(self) -> None:
        names = {p.name for p in _headers(OPS)}
        for expected in ("op.h", "config.h", "elementwise.h", "gemm.h", "tile.h",
                         "lds.h", "state.h"):
            self.assertIn(expected, names)

    def test_dmk_is_headers_only(self) -> None:
        # Nothing in the tree is compiled on its own any more: `include/dmk/` is
        # six headers, and the extension is built from one generated unit.
        self.assertEqual({p.name for p in DMK.glob("*.cpp")}, set())
        self.assertEqual({p.name for p in DMK.glob("*.h")},
                         {"dmk.h", "megakernel.h", "gemm_flat.h", "state.h",
                          "controller.h"})

    def test_ops_never_include_anything_under_dmk(self) -> None:
        # The rule, no exceptions: an operator header may not depend on the
        # runtime.  The shared-memory contract it *is* written against lives in
        # ops/state.h, so `ops` stays self-contained.
        for header in _headers(OPS):
            text = header.read_text()
            self.assertNotIn('#include "dmk/', text, header.name)

    def test_the_runtime_may_include_ops(self) -> None:
        # The VM drives ops, so the dependency points this way only.
        text = (DMK_HDR / "megakernel.h").read_text()
        self.assertIn('#include "ops/', text)

    def test_ops_live_in_the_ops_namespace(self) -> None:
        # Everything under include/ops/ is declared in ops:: -- the operator
        # templates, the config contract, the LDS and tensor helpers.  The one
        # exception is the forward declaration of the runtime's per-wave State,
        # which has to name its real home (dmk::mk).
        for header in _headers(OPS):
            text = header.read_text()
            # No dmk:: namespace may be opened here, not even for the State
            # forward declaration: that lives in ops/state.h now.
            self.assertEqual(
                re.findall(r"\nnamespace (dmk::[A-Za-z_:]+) \{", text), [], header.name
            )

    def test_the_state_contract_lives_with_the_ops(self) -> None:
        # `State` is the interface between runtime and operator, so it is
        # declared in ops/state.h and hooks take a bare `State&`.
        template = (OPS / "op.h").read_text()
        self.assertIn("struct State;", template)
        self.assertNotIn("dmk::", template)
        self.assertIn("State& state", template)
        contract = (OPS / "state.h").read_text()
        self.assertIn("struct State {", contract)
        for header in _headers(OPS):
            self.assertNotIn("dmk::", header.read_text(), header.name)

    def test_the_runtime_aliases_the_ops_namespace(self) -> None:
        for path in (DMK_HDR / "state.h", DMK_HDR / "megakernel.h",
                     DMK_HDR / "controller.h"):
            text = path.read_text()
            self.assertIn("namespace config = ops::config;", text, path.name)
            self.assertIn('namespace dmk::mk {', text, path.name)

    def test_the_runtime_builds_on_the_ops_contract(self) -> None:
        text = (DMK_HDR / "state.h").read_text()
        self.assertIn('#include "ops/state.h"', text)
        self.assertIn("using ops::State;", text)

    def test_includes_name_their_folder(self) -> None:
        # A bare `#include "op.h"` would resolve only by luck once the files are
        # in two directories; every cross-folder include is spelled out.
        known = {p.name for p in _headers(OPS)} | {p.name for p in _headers(DMK_HDR)}
        # `"ops/..."` and `"dmk/..."` both resolve against `include/`, which is
        # the only include directory this tree has.
        roots = (ROOT / "include",)
        for directory in (OPS, DMK_HDR, DMK):
            for path in [*_headers(directory),
                         *(p for p in sorted(directory.glob("*.cpp"))
                           if not p.name.endswith("_hip.cpp"))]:
                for match in re.finditer(r'#include "([A-Za-z0-9_./-]+)"', path.read_text()):
                    target = match.group(1)
                    if "/" not in target:
                        self.assertNotIn(target, known, f"{path.name}: bare {target}")
                    else:
                        self.assertTrue(
                            any((root / target).is_file() for root in roots),
                            f"{path.name}: {target}",
                        )


ORDINARY = ROOT / "kernels" / "so2_conv" / "so2_conv.cpp"


class SpecificOptimisationTests(unittest.TestCase):
    """`include/ops/` is for generic persistent ops; specific work is in `kernels/`."""

    def test_the_specific_optimisations_live_in_kernels(self) -> None:
        self.assertTrue((ROOT / "kernels" / "so2_conv" / "so2_conv.cpp").is_file())
        self.assertTrue((ROOT / "kernels" / "so2_conv" / "so2_conv_math.h").is_file())
        self.assertTrue((ROOT / "kernels" / "gie" / "gie.cpp").is_file())  # GIE / zonal scatter
        for gone in ("so2_conv_op.h", "so2_conv_math.h", "mode.h"):
            self.assertFalse((OPS / gone).exists(), gone)

    def test_ops_holds_only_the_generic_operators(self) -> None:
        ops = {p.name for p in _headers(OPS)}
        self.assertEqual(
            ops,
            {
                "op.h", "state.h", "config.h", "lds.h", "copy.h", "tensor.h",
                "tile.h", "dtype.h", "dumma.h", "utils.h",
                "noop.h", "elementwise.h", "embedding.h", "gemm.h", "attention.h",
            },
        )

    def test_gemm_has_one_class_and_runs_on_dumma(self) -> None:
        # One class, and the arithmetic is the matrix unit -- a second standalone
        # GEMM would be two implementations again, whichever one it wraps.
        gemm = (OPS / "gemm.h").read_text()
        self.assertIn("class GemmOp final : public BaseOp<Globals>", gemm)
        self.assertEqual(gemm.count("class "), 1)
        for gone in ("GemmWaveT", "GemmSharedT", "GemmParamsT", "run_gemm_wave"):
            self.assertNotIn(gone, gemm, gone)
        for used in ("dumma::ld_matrix", "dumma::mma", "dumma::store_matrix",
                     "dumma::fill_fragment", "DFragment"):
            self.assertIn(used.replace("DFragment", "DUFragment"), gemm.replace(
                "DFragment", "DUFragment"), used)

    def test_opcodes_are_declared_once_in_config(self) -> None:
        # words[0] is a wire format shared by the runtime, the host encoder and
        # the op pack, so it has exactly one definition site.
        config = (OPS / "config.h").read_text()
        for name, value in (("kOpNoop", 0), ("kOpElementwise", 1), ("kOpGemm", 2),
                            ("kOpEmbedding", 3), ("kOpAttention", 5)):
            self.assertIn(f"{name} = {value}", config, name)
        self.assertIn("kOpcodeUnused = 4", config)
        self.assertIn("kMaxOpcode = 5", config)
        self.assertIn("constexpr bool opcode_known(int opcode)", config)

        # Every operator reads its opcode instead of repeating a literal.
        for header in _headers(OPS):
            text = header.read_text()
            for line in text.splitlines():
                stripped = line.strip()
                if stripped.startswith("static constexpr int opcode"):
                    self.assertIn("config::kOp", stripped, header.name)
                    self.assertNotRegex(stripped, r"=\s*\d", header.name)

    def test_the_host_encoder_agrees_with_the_cpp_table(self) -> None:
        # python/kernels/mk_stream.py builds the same instruction words; a drift
        # there would dispatch the wrong operator at runtime.
        config = (OPS / "config.h").read_text()
        stream = (ROOT / "python" / "kernels" / "mk_stream.py").read_text()
        for name, value, host in (
            ("kOpNoop", 0, "OPCODE_NOOP"),
            ("kOpElementwise", 1, "OPCODE_ELEMENTWISE"),
            ("kOpGemm", 2, "OPCODE_GEMM"),
            ("kOpEmbedding", 3, "OPCODE_EMBEDDING"),
            ("kOpAttention", 5, "OPCODE_ATTENTION"),
        ):
            self.assertIn(f"{name} = {value}", config, name)
            self.assertIn(f"{host} = {value}", stream, host)

    def test_no_operator_carries_a_mode_switch_any_more(self) -> None:
        for header in _headers(OPS):
            text = header.read_text()
            self.assertNotIn("OPS_MODE", text, header.name)

    def test_the_conv_kernel_is_a_plain_launch(self) -> None:
        kernel = (ROOT / "kernels" / "so2_conv" / "so2_conv.cpp").read_text()
        self.assertIn("__global__ void so2_conv_kernel", kernel)
        self.assertIn("hipLaunchKernelGGL(so2_conv_kernel, blocks_for(edges), "
                      "kBlockThreads", kernel)
        self.assertIn('#include "so2_conv_math.h"', kernel)
        # No pages, no semaphores, no BaseOp: it is not a persistent op.
        for forbidden in ("State&", "semaphores()", "BaseOp"):
            self.assertNotIn(forbidden, kernel)

    def test_the_conv_arithmetic_exists_once(self) -> None:
        kernel = (ROOT / "kernels" / "so2_conv" / "so2_conv.cpp").read_text()
        math = (ROOT / "kernels" / "so2_conv" / "so2_conv_math.h").read_text()
        self.assertIn("sigmoid_content", math)
        self.assertNotIn("__expf", kernel)  # the gate expression lives in the math


