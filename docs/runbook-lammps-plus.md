# RUNBOOK：LAMMPS+DeepMD 单机/单机多卡 profiling（DPA4-Plus，水 + bcc Fe 双体系）

**本文档自包含**：Fe 体系与模板由 §2 的内嵌脚本当场生成，其余只依赖服务器上已有的东西（myproject checkout、相邻 lammps 仓库、DPA4-OMol 模型、`/opt` 下二进制）。从头到尾按节执行即可。所有命令从服务器上 **myproject 项目根目录**发出（与 `tools/profile/README.md` 其余场景同约定）。

回答两个问题：**SO(2) 卷积的 megakernel 应该怎么做（span 边界、驻留预算、要不要 launch 合并与通信重叠），以及适不适合做**。

## 实验矩阵

| # | 模型 | 体系 | 场景 | 全局规模 | 目的 |
| --- | --- | --- | --- | --- | --- |
| D1 | Plus | 水 | 直推（单卡） | 3 000 原子 / 181 838 边 | 与已有 Air 直推 trace 完全同形 → 变体轴对照 |
| D2 | Plus | bcc Fe | 直推（单卡） | 3 456 原子 / 221 184 边 | 体系轴基线；Fe 进 LAMMPS 前的有限性门 |
| D3 | Air | 水 | 直推 + 官方 Triton + parity | 同 D1 | 官方 Triton kernel 的数值校验与 trace 命中证据（level 2） |
| D4 | Air | bcc Fe | 直推 + 官方 Triton + parity | 同 D2 | 同上，金属体系；Fe 进 LAMMPS 前的 Triton 有限性门 |
| L1 | Plus | 水 | LAMMPS 单卡 | 4 500×8 = 36 000 | 单卡 MD 语境热点 |
| L2 | Plus | 水 | LAMMPS 4 rank | 36 000（9 000/rank） | 多卡收缩：E/4、launch 份额、with-comm 通信 |
| L3 | Plus | bcc Fe | LAMMPS 单卡 | 3 456×8 = 27 648 | 金属体系热点 |
| L4 | Plus | bcc Fe | LAMMPS 4 rank | 27 648（6 912/rank） | 金属体系多卡 |
| L5/L6 | Air | 水 | LAMMPS 单卡 / 4 rank | 同 L1/L2 | 变体轴在**同一 LAMMPS 语境**下对照（Air 已有单卡直推数据） |

设计依据：

- **边密度对齐**：水 60.6 边/原子 vs bcc Fe（6 Å 截止）64.0 边/原子——体系轴对比不被边数差异污染；差异只剩元素嵌入与类型相关 gather。
- **变体两端**：Plus 是上游融合判定的最不利端（CF=64、lmax=4、n_blocks=4、radial_so2_rank=2 → ROW=832，每层 per-edge FMA 远超 Air 的 225.3 k）；Air 居中（hipify 实测 0.80× 判负）。两端都测，结论落在边界内。
- **同一全局规模**：单卡与 4 rank 用相同 `--replicate`（README 的可比性约定）。

## 0. 变量与预检

本 runbook 的**可执行版**是 `tools/profile/run_profile.sh`，它调用 `run_profile.py` 的三种模式：`direct`（单卡 DeepMD 直推）、`single`（单卡 LAMMPS）、`multi-rank`（多卡 LAMMPS，rank 数 = `--gpu-ids` 个数）。每个模式两个 case：`fe-plus`（bcc Fe + Plus）与 `water-air`（SPC/E 水 3000 原子 + Air）。冻结（缺 `.pt2` 时）/ 输入生成（Fe 晶体、水 3000 原子）/ 断点续跑（已完成的 case 自动跳过）/ 分析 / 打包都由这一个脚本完成，逐 case 写 `<OUT>/manifest.json`。用法：

```bash
bash tools/profile/run_profile.sh direct                 # 单卡直推（Triton 默认开）
bash tools/profile/run_profile.sh single                 # 单卡 LAMMPS
bash tools/profile/run_profile.sh multi-rank --gpu-ids 0,1   # 多卡：2/4/8 改卡列表
bash tools/profile/run_profile.sh single --dry-run       # 只打印计划与命令
```

命令参数（`--model-dir/--out/--water3000/--lammps-exe/--mpi-exe/--gpu-ids/--replicate` 等）与下面的变量一一对应；手动逐节执行时仍按本文档走。

```bash
source /opt/dtk/env.sh

# ==== 按机器改这四个 ====
PROJ=<服务器上 myproject 的根目录>                       # 其余路径都相对它
MODEL_DIR=/root/private_data/lipengfei/model/DPA4-OMol
OUT=/root/private_data/lipengfei/test_result/profile-plus
WATER3000=tools/profile/water_spce_3000.npz   # 缺失时由 runner 从 data.spce 即时生成（3000 原子 = 1000 个整水分子）
cd "$PROJ"

# ==== 预检（每条都应成功）====
python3 - <<'PY'
import torch, deepmd
assert torch.cuda.is_available() and torch.version.hip, "HIP/DCU torch 不可用"
print("torch", torch.__version__, "| hip", torch.version.hip,
      "| devices", torch.cuda.device_count(), "|", torch.cuda.get_device_name(0))
print("deepmd", deepmd.__version__, deepmd.__file__)
PY
/root/private_data/lipengfei/lammps-install/bin/lmp -h | grep -E 'PLUGIN' | head -2          # LAMMPS 须含 PLUGIN（deepmd 插件）
command -v dp || echo "dp 不在 PATH：§1 有备选写法"
ls /opt/mpi/bin/mpirun
ls ../lammps/examples/rdf-adf/data.spce
# tools/profile/dpa4_water_profile.template 由 run_profile.py 首次运行时生成
ls "$WATER3000" "$MODEL_DIR/DPA4-Plus-OMol25-100M-v20260820.pt" \
   "$MODEL_DIR/DPA4-Air-OMol25-100M-v20260820.pt"
```

预检不过的处置：直推模式若报 `Failed to load libcuda.so` 见 `tools/profile/README.md` 的排查节（不阻塞 LAMMPS 场景）；`device_count()` 不足 4 时把 4-rank 场景的 `--gpu-ids/--world-size` 降成实际卡数。

## 1. 冻结 .pt2（Plus 与 Air）并验证 with-comm artifact

LAMMPS 场景必须用 `.pt2`（AOTInductor 导出）；4 rank 还要求包内含 `model/extra/forward_lower_with_comm.pt2`——`freeze` 对支持 edge-parallel 的 SeZM/DPA4 模型**自动**生成，无需额外开关。AOTI 编译要几分钟。

```bash
dp --pt freeze -m "$MODEL_DIR/DPA4-Plus-OMol25-100M-v20260820.pt" -o "$MODEL_DIR/DPA4-Plus.pt2"
dp --pt freeze -m "$MODEL_DIR/DPA4-Air-OMol25-100M-v20260820.pt"   -o "$MODEL_DIR/DPA4-Air.pt2"

# 验收：两个 .pt2 都必须列出 with-comm（多 rank 场景的硬前提）
python3 -m zipfile -l "$MODEL_DIR/DPA4-Plus.pt2" | grep -E 'forward_lower_with_comm|metadata.json'
python3 -m zipfile -l "$MODEL_DIR/DPA4-Air.pt2"   | grep -E 'forward_lower_with_comm|metadata.json'
```

`dp` 不可用时改用 `python3 -m deepmd.pt.entrypoints.main freeze -m ... -o ...`；仍不行贴 `dp --pt freeze --help` 的参数表回来。若 freeze 出的 `.pt2` 里没有 `forward_lower_with_comm` 属异常（SeZM 应支持 edge-parallel）——贴 freeze 全日志回来。

## 2. Fe 体系与模板（本节生成，只依赖 numpy）

以下两段在项目根目录执行；生成物落在 `tools/profile/`（与其它 profiling 输入同处）。bcc 参数取 α-Fe 室温晶格常数 2.8665 Å，12×12×12 惯用胞 = 3 456 原子。生成脚本（含用 profile 工具自带解析器的往返自检）已在 macOS+CPU torch 2.8 上验证通过。

```bash
# 2a. 生成 fe_bcc.data（LAMMPS 输入）+ fe_bcc.npz（直推输入，内嵌 type_map=['Fe']）
python3 - <<'PY'
import sys
from pathlib import Path
import numpy as np

PROFILE = Path("tools/profile")
CELLS, ALAT, RCUT = 12, 2.8665, 6.0          # 12^3 惯用胞 × 2 原子；模型 rcut=6 Å

axis = np.arange(CELLS, dtype=np.float64) * ALAT
base = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]]) * ALAT
coords = np.concatenate([base + np.array([i, j, k]) for i in axis for j in axis for k in axis])
box = CELLS * ALAT

lines = [f"bcc Fe {len(coords)} atoms, a={ALAT} A (profiling input, no physics)", "",
         f"{len(coords)} atoms", "1 atom types", "",
         f"0.0 {box:.6f} xlo xhi", f"0.0 {box:.6f} ylo yhi", f"0.0 {box:.6f} zlo zhi",
         "", "Masses", "", "1 55.845", "", "Atoms # atomic", ""]
lines += [f"{n} 1 {x:.6f} {y:.6f} {z:.6f}" for n, (x, y, z) in enumerate(coords, 1)]
(PROFILE / "fe_bcc.data").write_text("\n".join(lines) + "\n")

np.savez(PROFILE / "fe_bcc.npz",
         coords=coords[None].astype(np.float64),
         atom_types=np.zeros((1, len(coords)), dtype=np.int32),
         cells=np.array([[box, 0, 0, 0, box, 0, 0, 0, box]], dtype=np.float64),
         type_map=np.asarray(["Fe"], dtype=np.str_))

n = len(coords); edges = 0
for s in range(0, n, 512):
    d = coords[None, :, :] - coords[s:s + 512, None, :]
    d -= box * np.round(d / box)
    edges += int(((np.einsum("ijk,ijk->ij", d, d) < RCUT * RCUT) & (np.einsum("ijk,ijk->ij", d, d) > 1e-8)).sum())
print(f"atoms: {n}  box: {box:.4f} A  directed edges < {RCUT} A: {edges} ({edges / n:.1f}/atom, bcc 预期 64)")
assert n == 3456 and edges == 221184, (n, edges)

sys.path.insert(0, str(PROFILE))
import test_dpa4_inference_profile as tool
a = tool._read_lammps_system(PROFILE / "fe_bcc.data")
b = tool._load_npz_system(PROFILE / "fe_bcc.npz")
assert np.allclose(a[0], b[0]) and np.allclose(np.asarray(a[2]), np.asarray(b[2]))
assert tool._lammps_atom_count(PROFILE / "fe_bcc.data") == 3456
print("round-trip: data/npz 双解析一致 OK")
PY

# 2b. Fe 的 LAMMPS 模板（金属体系：无键角项，DeepMD pair 是唯一相互作用）
cat > tools/profile/dpa4_fe_profile.template <<'EOF'
# DPA4 profiling template for the bcc Fe crystal (runbook §2a).
# Profiling input only -- OMol25 models are molecular, forces on a metal are
# out-of-distribution and carry no physical meaning. 20 steps x 0.25 fs never
# rely on physical stability.
units real
atom_style atomic
boundary p p p
atom_modify map yes
read_data ${data}
replicate ${rx} ${ry} ${rz}
pair_style deepmd ${model}
pair_coeff * * Fe
velocity all create 300.0 20261113 mom yes rot yes dist gaussian
timestep 0.25
fix integrate all nve
thermo 1
thermo_style custom step atoms temp pe ke etotal
dump trajectory all custom 1 trajectory.lammpstrj id type x y z
dump_modify trajectory sort id
run ${steps}
EOF

# 验收：模板必须过工具合约（这是 2b 段的可执行检查）
python3 - <<'PY'
import sys; from pathlib import Path
sys.path.insert(0, "tools/profile")
import test_dpa4_inference_profile as tool
tool._validate_lammps_template(Path("tools/profile/dpa4_fe_profile.template").read_text(), (2, 2, 2))
print("template contract: PASS")
PY
```

期望输出：`atoms: 3456 ... (64.0/atom, bcc 预期 64)`、`round-trip ... OK`、`template contract: PASS`。
Fe 是 OMol25 的**分布外**体系：力无物理意义，本轮只测时间；20 步 × 0.25 fs 也不依赖物理稳定性。

## 3. 直推基线（D1、D2）

```bash
# D1: Plus + 水 3000（与旧 Air trace 完全同形）
python3 tools/profile/test_dpa4_inference_profile.py dpa4 \
  --model-file "$MODEL_DIR/DPA4-Plus-OMol25-100M-v20260820.pt" \
  --input-npz "$WATER3000" --fixed-input --device cuda:0 \
  --output-dir "$OUT/D1-plus-water3000"

# D2: Plus + Fe 3456 —— 先跑它：能量/力有限是 Fe 进 LAMMPS 的门
python3 tools/profile/test_dpa4_inference_profile.py dpa4 \
  --model-file "$MODEL_DIR/DPA4-Plus-OMol25-100M-v20260820.pt" \
  --input-npz tools/profile/fe_bcc.npz --fixed-input --device cuda:0 \
  --output-dir "$OUT/D2-plus-fe3456"
```

验收：各产出 `dpa4_inference_<ns>/dpa4_inference_trace.json` + `dpa4_inference_profile_summary.json`；summary 的 `backend` 字段记录实际后端（旧 trace 为 `pt`）；D2 后检查 summary 的 outputs：能量/力为有限值再进 §4/§5。直推失败（`libcuda` / vesin）**不阻塞** LAMMPS 场景——LAMMPS 走 `.pt2` 的 C++ 路径，不经过 Python 邻居搜索。

## 3b. 官方 Triton 直推 + parity 门（D3、D4）

`run_profile.py direct` 自动把这两个 case（Air + 官方 Triton + parity）和 `fe-plus`/`water-air` 一起跑（`--skip-triton` 可去掉，`--triton-level` 选级别，默认 2），case 目录是 `profile-direct/water-air/` 与 `profile-direct/fe-plus/`。手动执行时在 §3 的命令上加 `--triton-infer 2 --triton-parity`，模型换 Air（D3/D4 只是本文档手动小节编号，工具输出里不出现）：

```bash
# D3: Air + 水 3000（与旧 Air trace 同形，但走官方 Triton kernel）
python3 tools/profile/test_dpa4_inference_profile.py dpa4 \
  --model-file "$MODEL_DIR/DPA4-Air-OMol25-100M-v20260820.pt" \
  --input-npz "$WATER3000" --fixed-input --device cuda:0 \
  --triton-infer 2 --triton-parity \
  --output-dir "$OUT/D3-air-triton-water3000"

# D4: Air + Fe 3456 —— parity 通过 + 能量/力有限才进 LAMMPS 的 Triton 语境
python3 tools/profile/test_dpa4_inference_profile.py dpa4 \
  --model-file "$MODEL_DIR/DPA4-Air-OMol25-100M-v20260820.pt" \
  --input-npz tools/profile/fe_bcc.npz --fixed-input --device cuda:0 \
  --triton-infer 2 --triton-parity \
  --output-dir "$OUT/D4-air-triton-fe3456"
```

验收（在 D1/D2 的基础上加两条）：

1. **数值门**：summary 的 `triton_parity.passed == true`。它先按 `DP_TRITON_INFER=0` 跑稠密基线，再按 level 2 重跑同一输入，逐输出对比能量/力/virial。判定失败时 summary 写 `return_code: 2`、进程退出非零，矩阵标 FAILED。gfx936 上 level 2 是 fp32 路径，容差 1e-4/1e-2 足够；若换 `--triton-level 3`（fp16x3），放宽到 `--triton-parity-atol 1e-3 --triton-parity-rtol 2e-2` 重新判定。
2. **路径证据**：summary 的 `triton.trace_evidence.matched_kernel_count > 0`（命中的是已安装 DeepMD 的 sezm/dpa1/env_mat Triton kernel 名）。为 0 时说明该次跑的是稠密参考路径——此时 `triton_parity` 必然通过（两边是同一实现），但不能据此对 Triton 下任何性能结论。

`--triton-parity` 的基线腿会多吃一次模型构造 + warmup + 推理的显存与时间，D3/D4 每个比 D1/D2 慢约一倍属正常。

## 4. LAMMPS 单卡（L1 水、L3 Fe）

```bash
# L1: Plus + 水 36 000
python3 tools/profile/test_dpa4_inference_profile.py lammps-single \
  --model-file "$MODEL_DIR/DPA4-Plus.pt2" \
  --data-file ../lammps/examples/rdf-adf/data.spce \
  --lammps-input tools/profile/dpa4_water_profile.template \
  --lammps-exe /root/private_data/lipengfei/lammps-install/bin/lmp --gpu-ids 0 \
  --replicate 2,2,2 --steps 20 --profile-skip 5 --profile-calls 10 \
  --output-dir "$OUT/L1-plus-water-single"

# L3: Plus + Fe 27 648
python3 tools/profile/test_dpa4_inference_profile.py lammps-single \
  --model-file "$MODEL_DIR/DPA4-Plus.pt2" \
  --data-file tools/profile/fe_bcc.data \
  --lammps-input tools/profile/dpa4_fe_profile.template \
  --lammps-exe /root/private_data/lipengfei/lammps-install/bin/lmp --gpu-ids 0 \
  --replicate 2,2,2 --steps 20 --profile-skip 5 --profile-calls 10 \
  --output-dir "$OUT/L3-plus-fe-single"
```

预计时长（按 Air@3000 直推 1.22 s 外推 × 规模 × Plus ~1.7 系数，含加载与预热）：L1 约 10–15 分钟、L3 约 7–10 分钟。嫌慢可把 `--replicate` 降为 `1,2,2`，但**单卡与 4 rank 必须同步改、保持同一全局规模**。

每个 LAMMPS 场景的验收（四条全要过；`profile_summary.json` 里都有）：

1. `return_code == 0` 且 `profile_valid == true`（窗口完整：期望 10 次模型调用、实际采集齐）；
2. `rank_profiles` 每个 rank 都有 GPU kernel 事件（单卡即 rank 0）；
3. `lammps_stdout.log` 里有 `Loop time of ... for 20 steps` 与 `MPI task timing breakdown`（判据 D 要用）；
4. `work/trajectory.lammpstrj` 原子在动、温度非 nan/inf（Fe 分布外，物理量无意义，只要不是 nan）。

## 5. LAMMPS 4 rank（L2 水、L4 Fe）

```bash
# L2: Plus + 水 36 000，4 rank
python3 tools/profile/test_dpa4_inference_profile.py lammps \
  --model-file "$MODEL_DIR/DPA4-Plus.pt2" \
  --data-file ../lammps/examples/rdf-adf/data.spce \
  --lammps-input tools/profile/dpa4_water_profile.template \
  --lammps-exe /opt/lammps/bin/lmp --mpi-exe /opt/mpi/bin/mpirun \
  --gpu-ids 0,1,2,3 --world-size 4 --replicate 2,2,2 \
  --steps 20 --profile-skip 5 --profile-calls 10 \
  --output-dir "$OUT/L2-plus-water-4r"

# L4: Plus + Fe 27 648，4 rank
python3 tools/profile/test_dpa4_inference_profile.py lammps \
  --model-file "$MODEL_DIR/DPA4-Plus.pt2" \
  --data-file tools/profile/fe_bcc.data \
  --lammps-input tools/profile/dpa4_fe_profile.template \
  --lammps-exe /opt/lammps/bin/lmp --mpi-exe /opt/mpi/bin/mpirun \
  --gpu-ids 0,1,2,3 --world-size 4 --replicate 2,2,2 \
  --steps 20 --profile-skip 5 --profile-calls 10 \
  --output-dir "$OUT/L4-plus-fe-4r"
```

验收同 §4 四条，另加：每 rank 的 trace（`deepmd_profile_*_rank*_gpu*.json`）齐且有配对 `.summary.json`；4 份 `lammps_rank*.log` 均无 lost atoms / nan；`profile_summary.json` 的 `child_visible_devices` 表明 4 个 rank 落在 4 张不同卡。

## 6. Air 对照组（L5/L6，建议跑，约 15 分钟）

与 L1/L2 命令逐字相同，只换两处：`--model-file "$MODEL_DIR/DPA4-Air.pt2"`、输出目录 `$OUT/L5-air-water-single` / `$OUT/L6-air-water-4r`。变体轴（Plus↔Air）直接决定「怎么做」里的驻留预算（lmax=4 ⇒ 每边槽 16→20、约 5 KB/边）与 span 边界。

## 7. 服务器侧分析与打包回传

```bash
# 家族/roofline 归因（对 LAMMPS trace 同样适用，不依赖 Python 栈）。
# 注意必须挑掉 .summary.json（工具一次只吃一份 trace）：

# 直推（产出目录形如 $OUT/D1-plus-water3000/dpa4_<ns>/）：
python3 tools/profile/analysis/analyze_trace.py \
  $(ls "$OUT/D1-plus-water3000"/dpa4_*/dpa4_inference_trace.json) \
  --json "$OUT/D1-plus-water3000/analysis.json"

# LAMMPS 单卡（单 rank 的 trace 不带 rank 后缀）：
python3 tools/profile/analysis/analyze_trace.py \
  $(ls "$OUT/L1-plus-water-single"/lammps-single/run_*/deepmd_profile_*.json \
    | grep -v '\.summary\.json$' | head -1) \
  --json "$OUT/L1-plus-water-single/analysis-rank0.json"

# LAMMPS 4 rank（每 rank 一份；对 rank0 示例，其余 rank 换 _rank0_ 为 _rank1_ 等）：
python3 tools/profile/analysis/analyze_trace.py \
  $(ls "$OUT/L2-plus-water-4r"/lammps/run_*/deepmd_profile_*.json \
    | grep -v '\.summary\.json$' | grep _rank0_ | head -1) \
  --json "$OUT/L2-plus-water-4r/analysis-rank0.json"

# 三个模式对每个场景（D1/D2、L1–L4、L5/L6）重复一遍。

du -sh "$OUT"/*                                    # 大小心里有数
tar czf "$OUT-results.tar.gz" -C "$(dirname "$OUT")" "$(basename "$OUT")"
```

**要带回来的东西**（决定后续分析能不能做）：

- 每个 run 目录**完整**保留：`profile_summary.json`（LAMMPS）／直推的 `dpa4_inference_profile_summary.json` + `dpa4_inference_trace.json`、每 rank 的 `deepmd_profile_*rank*.json`（及 `.summary.json`）、`lammps_stdout.log`、`lammps_rank*.log`、`work/profile.in`；
- trace 太大时可以只留 L1、L2 的 rank0+rank1 trace + 其余场景的 summary/log，但 §7 每场景的 `analysis.json` 必须齐；
- 一份执行清单：8 个场景各一行「成功/失败+原因」。

## 8. 判据表：回传后按这张表出结论（执行时也可当场对数）

| 判据 | 从哪读 | 阈值含义 |
| --- | --- | --- |
| **A. 卷积段份额** | 每 rank trace：SO(2) 卷积跨度的 kernel 时间 / 该次 eval 设备时间 | ≥40% ⇒ 段级 megakernel 成立；<25% ⇒ 转向 persistent 单算子 |
| **B. 设备空隙率** | eval 窗口内「窗口时长 − Σkernel 时长」占比（单卡直推基准 96.9% busy，即 3.1% 空隙） | >10% ⇒ 多卡下「省 launch」重新有收益，页式持久调度权重↑；<5% ⇒ 维持单 span kernel 路线（so2_conv.cpp 路线） |
| **C. with-comm 通信** | trace 中 border/comm 类 kernel 与前后空隙 | >15% ⇒ megakernel 必须把通信嵌进装载流水；<5% ⇒ 先不管 |
| **D. 墙钟天花板** | `lammps_stdout.log` 的 `MPI task timing breakdown`：Pair（DeepMD）占比 | 模型内一切优化的端到端上限（Amdahl）；答辩口径用它折算 |
| **E. 变体轴** | L5/L6 vs L1/L2 同场景对比 | 决定 span 内驻留预算（lmax=4 ⇒ 每边槽 16→20、~5 KB/边）与「值不值得」的边界位置 |
| **F. 体系轴** | L3/L4 vs L1/L2 | 边密度几乎相同（60.6 vs 64/原子）⇒ 差异主要来自元素嵌入/gather；<5 pp ⇒ 结论体系不敏感、可外推 |

判据 A、B、C 决定**怎么做**（span 边界、要不要页式持久调度、要不要通信重叠）；D、E、F 决定**适不适合做**（端到端上限、模型/体系外推性）。基线参照：单卡直推 Air 的旧 trace——设备忙 96.9%、G2 段（SO(2) 卷积跨）580 ms / 47.6%、launch 非瓶颈。

## 9. 故障速查

| 症状 | 处置 |
| --- | --- |
| 直推报 `Failed to load libcuda.so` | 见 `tools/profile/README.md` 的排查节；不阻塞 LAMMPS 场景（走 `.pt2` C++ 路径） |
| `dp freeze` 找不到命令/参数名 | `python3 -m deepmd.pt.entrypoints.main freeze -c ... -o ...` |
| freeze 出的 .pt2 无 with-comm | SeZM 应自动生成；贴 freeze 全日志回来 |
| LAMMPS lost atoms / nan（Fe） | 分布外所致：把 Fe 模板 `velocity ... 300.0` 降到 `1.0`，或先确认 D2 有限性；只影响物理不影响计时 |
| 4 rank GPU 绑定报错 | 预检 `device_count`；`HIP_VISIBLE_DEVICES` 与 `CUDA_VISIBLE_DEVICES` 冲突时工具会明确报错，对齐后再跑 |
| 单卡/多卡结果不可比 | 确认两边 `--replicate`、`--steps/--profile-skip/--profile-calls` 完全一致 |
| `§2` 自检断言失败 | 不要手工改 data；贴报错回来，多半是 numpy/换行差异 |
