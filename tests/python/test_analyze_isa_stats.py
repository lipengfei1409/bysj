"""Host test pinning the ISA instruction-mix counter.

The counter's two historical misreads are pinned here against synthetic
asm: the word "scratch" inside kernel metadata (ScratchSize) counted as
a register spill, and paired LDS accesses (ds_read2_b32) invisible
because the b32 substring matched them as single reads.  A future edit
to the bucket table or the parser cannot quietly bring either back.
"""


from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "tools" / "analyze_isa.py"


def _tool():
    spec = importlib.util.spec_from_file_location("analyze_isa_under_test", TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_ASM = """
_ZN4gemm6launchILi128ELi64ELi16ELi8ELi1EEEvNS_10GemmParamsE:
; %bb.0:
        s_load_dwordx2 s[0:1], s[0:1], 0x0
        s_waitcnt vmcnt(0)
        global_load_dwordx4 v[0:3], v4, off
        ds_write_b128 v1, v[2:5]
        ds_read_b32 v0, v1
        ds_read2_b32 v[0:1], v2 offset:16
        ds_read2st64_b32 v[0:1], v2 offset:16
        ds_write2_b64 v[0:3], v4, v5 offset0:0 offset1:16
        v_mma_f32_16x16x8_f32 v[0:3], v[4:5], v[6:7], v[0:3]
        s_barrier
; ScratchSize: 4
.vgpr_spill_count 0
"""


class GemmIsaStatsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tool = _tool()

    def test_metadata_scratch_is_not_a_spill(self):
        self.assertEqual(self.tool.stats(_ASM)["scratch"], 0)

    def test_pair_reads_get_their_own_columns(self):
        numbers = self.tool.stats(_ASM)
        self.assertEqual(numbers["ds_read"], 3)
        self.assertEqual(numbers["ds_read_b32"], 1)
        self.assertEqual(numbers["ds_read2_b32"], 2)
        self.assertEqual(numbers["ds_read_b64"], 0)

    def test_totals_and_widths(self):
        numbers = self.tool.stats(_ASM)
        self.assertEqual(numbers["ds_write"], 2)
        self.assertEqual(numbers["ds_write_b128"], 1)
        self.assertEqual(numbers["ds_write2_b64"], 1)
        self.assertEqual(numbers["global_load"], 1)
        self.assertEqual(numbers["global_load_dwordx4"], 1)
        self.assertEqual(numbers["v_mma"], 1)
        self.assertEqual(numbers["mfma"], 0)
        self.assertEqual(numbers["s_barrier"], 1)

    def test_instruction_count_skips_labels_directives_comments(self):
        self.assertEqual(self.tool.stats(_ASM)["instructions"], 10)

    def test_real_scratch_ops_count(self):
        spilled = "\n".join([
            "_Z6spillv:",
            "        scratch_store_dword v0, v1, off",
            "        scratch_load_dwordx4 v[0:3], v2, off",
            "; ScratchSize: 8",
        ])
        self.assertEqual(self.tool.stats(spilled)["scratch"], 2)
        self.assertEqual(self.tool.stats(spilled)["instructions"], 2)


_MULTI = """
	.globl	kernel_a
kernel_a:
        v_mma_f32_16x16x8_f32 v[0:3], v[4:5], v[6:7], v[0:3]
        s_endpgm
	.globl	helper_b
helper_b:
        v_add_f32 v0, v1, v2
        s_setpc_b64 s[30:31]
"""


class GemmIsaKernelDetectionTests(unittest.TestCase):
    """The tool is source-agnostic now: kernels are told apart from plain
    device functions structurally (s_endpgm vs a return), never by a
    hand-maintained symbol list."""

    @classmethod
    def setUpClass(cls):
        cls.tool = _tool()

    def test_kernel_detection_is_structural(self):
        symbols = self.tool.asm_symbols(_MULTI)
        self.assertEqual(symbols, ["helper_b", "kernel_a"])
        spans = dict(self.tool.asm_symbol_spans(_MULTI, symbols))
        kernels = [s for s in symbols if self.tool.is_kernel_region(spans[s])]
        self.assertEqual(kernels, ["kernel_a"])

    def test_is_kernel_region_needs_endpgm(self):
        self.assertTrue(self.tool.is_kernel_region("s_endpgm"))
        self.assertTrue(self.tool.is_kernel_region("\ts_endpgm\n"))
        self.assertFalse(self.tool.is_kernel_region("\ts_setpc_b64 s[30:31]\n"))
        self.assertFalse(self.tool.is_kernel_region("v_mad_f32 v0, v1, v2, v0"))

    def test_source_resolution_takes_any_file(self):
        self.assertTrue(self.tool.resolve_source("gemm").endswith("gemm.cpp"))
        self.assertTrue(self.tool.resolve_source("grid_pair")
                        .endswith("grid_pair.cpp"))
        self.assertEqual(self.tool.resolve_source(str(Path(__file__).absolute())),
                         str(Path(__file__).absolute()))
        self.assertIsNone(self.tool.resolve_source("no/such/file.cpp"))


if __name__ == "__main__":
    unittest.main()
