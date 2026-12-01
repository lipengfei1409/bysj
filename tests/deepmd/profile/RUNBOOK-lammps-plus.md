# RUNBOOK：LAMMPS+DeepMD 单机/单机多卡 profiling（DPA4-Plus，水 + bcc Fe 双体系）

回答两个问题：**SO(2) 卷积的 megakernel 应该怎么做（形态、驻留预算、要不要通信/launch 合并），以及适不适合做**。
全部命令从服务器上 myproject 的**项目根目录**执行（与 `README.md` 的其余场景同约定）。

## 实验矩阵

| # | 模型 | 体系 | 场景 | 全局规模 | 目的 |
| --- | --- | --- | --- | --- | --- |
| D1 | Plus | 水 | 直推（单卡） | 3 000 原子 / 181 838 边 | 与已有 Air 直推 trace 同形，变体轴对照 |
| D2 | Plus | bcc Fe | 直推（单卡） | 3 456 原子 / 221 184 边 | 体系轴基线；也是 Fe 进 LAMMPS 前的有限性门 |
| L1 | Plus | 水 | LAMMPS 单卡 | 4 500×8 = 36 000 | 单卡 MD 语境热点 |
| L2 | Plus | 水 | LAMMPS 4 rank | 36 000（9 000/rank） | 多卡收缩效应：E/4、launch 份额、with-comm |
| L3 | Plus | bcc Fe | LAMMPS 单卡 | 3 456×8 = 27 648 | 金属体系热点 |
| L4 | Plus | bcc Fe | LAMMPS 4 rank | 27 648（6 912/rank） | 金属体系多卡 |
| L5/L6 | Air | 水 | LAMMPS 单卡 / 4 rank | 同 L1/L2 | 变体轴在**同一 LAMMPS 语境**下的对照（Air 已有单卡直推数据） |

两条轴的设计依据：
- 边密度水 60.6/原子 vs Fe 64/原子（bcc + 6 Å 截断），几乎相同——体系轴对比不会被边数差异污染。
- Plus 是上游融合判定的最不利端（CF=64、lmax=4、n_blocks=4、rank-2 radial → ROW=832、每层 FMA 远超 Air 的 225.3 k），Air 居中（已有数据 0.80× 判负）。两端都测，结论落在边界内。

## 0. 变量与预检

```bash
source /opt/dtk/env.sh

# ==== 按机器改这三处 ====
PROJ=<服务器上 myproject 的根目录>                       # 其余路径都相对它
MODEL_DIR=/root/private_data/lipengfei/model/DPA4-OMol
OUT=/root/private_data/lipengfei/test_result/profile-plus
WATER3000=/root/private_data/lipengfei/test_result/water_spce_3000.npz   # 旧 trace 同一输入
cd "$PROJ"

# ==== 预检（每条都应成功打印）====
python3 - <<'PY'
import torch, deepmd
assert torch.cuda.is_available() and torch.version.hip, "HIP/DCU torch 不可用"
print("torch", torch.__version__, "| hip", torch.version.hip,
      "| devices", torch.cuda.device_count(), "|", torch.cuda.get_device_name(0))
print("deepmd", deepmd.__version__, deepmd.__file__)
PY
/opt/lammps/bin/lmp -h | grep -E '^Installed packages|^PLUGIN' | head -3
command -v dp mpirun || ls /opt/mpi/bin/mpirun
ls ../lammps/examples/rdf-adf/data.spce tests/deepmd/profile/water_spce_4500.npz
ls "$WATER3000" "$MODEL_DIR/DPA4-Plus-OMol25-100M-v20260820.pt" \
   "$MODEL_DIR/DPA4-Air-OMol25-100M-v20260820.pt"
```

预检不过的处置：`Failed to load libcuda.so`／直推模式报错见 `TROUBLESHOOTING.md`；设备名不是 `K500SM_AI`（pod 换过）时直推命令加 `--expected-dcu-name ''`；`torch.cuda.device_count()` < 4 时把 4-rank 场景降成实际卡数。

**先把本轮新增文件同步到服务器**（`gen_fe_bcc.py`、`dpa4_fe_profile.template`、`fe_bcc.data`、`fe_bcc.npz` 都在 `tests/deepmd/profile/`），或直接在服务器上重新生成（§2）。

## 1. 冻结 .pt2（Plus 与 Air）并验证 with-comm artifact

LAMMPS 场景必须用 `.pt2`（AOTI 导出）；4 rank 还要求包内含 `model/extra/forward_lower_with_comm.pt2`（`freeze` 对支持 edge-parallel 的 SeZM 模型**自动**生成，无需额外开关）。

```bash
dp --pt freeze -m "$MODEL_DIR/DPA4-Plus-OMol25-100M-v20260820.pt" -o "$MODEL_DIR/DPA4-Plus.pt2"
dp --pt freeze -m "$MODEL_DIR/DPA4-Air-OMol25-100M-v20260820.pt"   -o "$MODEL_DIR/DPA4-Air.pt2"

# 验收：两个 .pt2 都要列出 with-comm（多 rank 场景的硬前提）
unzip -l "$MODEL_DIR/DPA4-Plus.pt2" | grep -E 'forward_lower_with_comm|metadata.json'
unzip -l "$MODEL_DIR/DPA4-Air.pt2"   | grep -E 'forward_lower_with_comm|metadata.json'
```

若 `dp` 不可用：`python3 -m deepmd.pt.entrypoints.main freeze -m ... -o ...`；再不行查 `dp --pt freeze --help` 对应的参数名。AOTI 编译要几分钟。

## 2. Fe 体系生成（若已同步生成物则跳过，跑自检即可）

```bash
python3 tests/deepmd/profile/gen_fe_bcc.py \
  --cells 12 --out-data tests/deepmd/profile/fe_bcc.data \
  --out-npz tests/deepmd/profile/fe_bcc.npz
```

期望输出：`atoms: 3456 box: 34.3980 A`、`directed edges within rcut 6.0 A: 221184 (64.0 per atom)`、self-check 两行 OK。
Fe 是 OMol25 的**分布外**体系：力无物理意义，本 runbook 只测时间不测物理；20 步 × 0.25 fs 也不依赖物理稳定性。

## 3. 直推基线（D1、D2）

```bash
# D1: Plus + 水 3000（与旧 Air trace 完全同形）
python3 tests/deepmd/profile/test_dpa4_inference_profile.py dpa4 \
  --model-file "$MODEL_DIR/DPA4-Plus-OMol25-100M-v20260820.pt" \
  --input-npz "$WATER3000" --fixed-input --device cuda:0 \
  --output-dir "$OUT/D1-plus-water3000"

# D2: Plus + Fe 3456 —— 先跑它：能量/力有限是 Fe 进 LAMMPS 的门
python3 tests/deepmd/profile/test_dpa4_inference_profile.py dpa4 \
  --model-file "$MODEL_DIR/DPA4-Plus-OMol25-100M-v20260820.pt" \
  --input-npz tests/deepmd/profile/fe_bcc.npz --fixed-input --device cuda:0 \
  --output-dir "$OUT/D2-plus-fe3456"
```

验收：各产出 `dpa4_inference_profile_summary.json` + `dpa4_inference_trace.json`；summary 里 `backend` 字段记录实际后端（旧 trace 为 `pt`）；D2 之后检查能量/力为有限值（summary 的 outputs 或日志）。直推失败（如 `libcuda` / vesin）**不阻塞** LAMMPS 场景——LAMMPS 走 `.pt2` 的 C++ 路径，不经过 Python 邻居搜索。

## 4. LAMMPS 单卡（L1 水、L3 Fe）

```bash
# L1: Plus + 水 36 000
python3 tests/deepmd/profile/test_dpa4_inference_profile.py lammps-single \
  --model-file "$MODEL_DIR/DPA4-Plus.pt2" \
  --data-file ../lammps/examples/rdf-adf/data.spce \
  --lammps-input tests/deepmd/profile/dpa4_water_profile.template \
  --lammps-exe /opt/lammps/bin/lmp --gpu-ids 0 \
  --replicate 2,2,2 --steps 20 --profile-skip 5 --profile-calls 10 \
  --output-dir "$OUT/L1-plus-water-single"

# L3: Plus + Fe 27 648
python3 tests/deepmd/profile/test_dpa4_inference_profile.py lammps-single \
  --model-file "$MODEL_DIR/DPA4-Plus.pt2" \
  --data-file tests/deepmd/profile/fe_bcc.data \
  --lammps-input tests/deepmd/profile/dpa4_fe_profile.template \
  --lammps-exe /opt/lammps/bin/lmp --gpu-ids 0 \
  --replicate 2,2,2 --steps 20 --profile-skip 5 --profile-calls 10 \
  --output-dir "$OUT/L3-plus-fe-single"
```

预计时长（按 Air@3000 直推 1.22 s 外推 × 规模 × Plus 系数 ~1.7，含加载与预热）：L1 约 10–15 分钟、L3 约 7–10 分钟。嫌慢可把 `--replicate` 降为 `1,2,2`，但**单卡与 4 rank 必须用同一全局规模**，改就一起改。

每个场景的验收（四条全要过，工具打印的 `profile_summary.json` 里都有）：
1. `return_code == 0` 且 `profile_valid == true`（窗口完整：期望 10 次模型调用、实际采集齐）；
2. `rank_profiles` 每个 rank 都有 GPU kernel 事件（单卡即 rank 0）；
3. `lammps_stdout.log` 里有 `Loop time of ... for 20 steps` 和 `MPI task timing breakdown`（判据 D 要用）；
4. `work/trajectory.lammpstrj` 原子确实在动；温度没爆（Fe 分布外，`temp` 只要不是 nan/inf 即可）。

## 5. LAMMPS 4 rank（L2 水、L4 Fe）

```bash
# L2: Plus + 水 36 000，4 rank
python3 tests/deepmd/profile/test_dpa4_inference_profile.py lammps \
  --model-file "$MODEL_DIR/DPA4-Plus.pt2" \
  --data-file ../lammps/examples/rdf-adf/data.spce \
  --lammps-input tests/deepmd/profile/dpa4_water_profile.template \
  --lammps-exe /opt/lammps/bin/lmp --mpi-exe /opt/mpi/bin/mpirun \
  --gpu-ids 0,1,2,3 --world-size 4 --replicate 2,2,2 \
  --steps 20 --profile-skip 5 --profile-calls 10 \
  --output-dir "$OUT/L2-plus-water-4r"

# L4: Plus + Fe 27 648，4 rank
python3 tests/deepmd/profile/test_dpa4_inference_profile.py lammps \
  --model-file "$MODEL_DIR/DPA4-Plus.pt2" \
  --data-file tests/deepmd/profile/fe_bcc.data \
  --lammps-input tests/deepmd/profile/dpa4_fe_profile.template \
  --lammps-exe /opt/lammps/bin/lmp --mpi-exe /opt/mpi/bin/mpirun \
  --gpu-ids 0,1,2,3 --world-size 4 --replicate 2,2,2 \
  --steps 20 --profile-skip 5 --profile-calls 10 \
  --output-dir "$OUT/L4-plus-fe-4r"
```

验收同 §4，另加：每个 rank 的 trace（`deepmd_profile_*_rank*_gpu*.json`）各有一份且带 `.summary.json`；4 个 `lammps_rank*.log` 均无 lost atoms / nan；`profile_summary.json` 的 `child_visible_devices` 表明 4 个 rank 分别落在 4 张不同卡上。

## 6. Air 对照组（L5/L6，建议跑）

与 L1/L2 命令完全相同，只换模型为 `$MODEL_DIR/DPA4-Air.pt2`、输出目录 `$OUT/L5-air-water-single`、`$OUT/L6-air-water-4r`。变体轴（Plus↔Air）是"怎么做"里驻留预算与 span 边界的设计输入，只多花约 15 分钟。

## 7. 服务器侧分析与打包回传

```bash
# 对每份 trace 跑家族/roofline 归因（对 LAMMPS trace 同样适用，不依赖 Python 栈）。
# trace 文件必须挑掉 .summary.json（工具一次只吃一份 trace）：

# 直推（产出目录形如 $OUT/D1-plus-water3000/dpa4_<ns>/）：
python3 tests/deepmd/profile/analyze_trace.py \
  $(ls "$OUT/D1-plus-water3000"/dpa4_*/dpa4_inference_trace.json) \
  --json "$OUT/D1-plus-water3000/analysis.json"

# LAMMPS 单卡（单 rank 的 trace 不带 rank 后缀）：
python3 tests/deepmd/profile/analyze_trace.py \
  $(ls "$OUT/L1-plus-water-single"/lammps-single/run_*/deepmd_profile_*.json \
    | grep -v '\.summary\.json$' | head -1) \
  --json "$OUT/L1-plus-water-single/analysis-rank0.json"

# LAMMPS 4 rank（每 rank 一份；对 rank0 做示例，其余 rank 重复换 _rank0_ 为 _rank1_ 等）：
python3 tests/deepmd/profile/analyze_trace.py \
  $(ls "$OUT/L2-plus-water-4r"/lammps/run_*/deepmd_profile_*.json \
    | grep -v '\.summary\.json$' | grep _rank0_ | head -1) \
  --json "$OUT/L2-plus-water-4r/analysis-rank0.json"
# 上面三个模式对每个场景（D1/D2、L1–L4、L5/L6）重复


du -sh "$OUT"/*            # 大小心里有数
tar czf "$OUT/../lammps_plus_results.tar.gz" -C "$OUT" .
```

**要带回来的东西**（决定后续分析能不能做）：
- 每个 run 目录**完整**保留：`profile_summary.json`／直推两件套、每 rank 的 `deepmd_profile_*rank*.json`（及 `.summary.json`）、`lammps_stdout.log`、`lammps_rank*.log`、`work/profile.in`（小文件务必带上）；
- trace 太大时可只保留：L1、L2 的 rank0+rank1 trace + 其余 run 的 summary/log，但 `analyze_trace.py` 的 json 每个场景都要有；
- 一份执行清单：8 个场景各自「成功/失败+原因」一行即可。

## 8. 判据表：这些数字分别回答什么

回传后我按这张表出结论；执行时你也可以当场对数。

| 判据 | 从哪读 | 阈值含义 |
| --- | --- | --- |
| A. 卷积段份额 | 每 rank trace：SO(2) 卷积跨度的 kernel 时间 / 该次 eval 设备时间 | ≥40% 段级 megakernel 成立；<25% 转向 persistent 单算子 |
| B. 设备空隙率 | eval 窗口内「窗口时长 − Σkernel 时长」占比（单卡直推基准 3.1%） | >10% ⇒ 多卡下「省 launch」重新有收益，页式持久调度权重↑；<5% ⇒ 维持单 span kernel 路线 |
| C. with-comm 通信 | trace 中 border/comm 类 kernel 与前后空隙 | >15% ⇒ megakernel 须把通信嵌进装载流水；<5% ⇒ 先不管 |
| D. 墙钟天花板 | `lammps_stdout.log` 的 MPI task timing breakdown：Pair(DeepMD) 占比 | 模型内一切优化的端到端上限（Amdahl）；答辩口径用它折算 |
| E. 变体轴 | L5/L6 vs L1/L2 同场景对比 | 决定 span 内驻留预算（lmax=4 ⇒ 每边槽 16→20、~5 KB/边）与「值不值得」的边界在哪 |
| F. 体系轴 | L3/L4 vs L1/L2 | 边密度几乎相同 ⇒ 差异主要来自元素嵌入/gather；<5 pp ⇒ 结论体系不敏感、可外推 |

判据 A、B、C 决定**怎么做**（span 边界、要不要页式持久调度、要不要通信重叠）；D、E、F 决定**适不适合做**（端到端上限、模型/体系外推性）。

## 9. 故障速查

| 症状 | 处置 |
| --- | --- |
| 直推报 `Failed to load libcuda.so` | 见 `TROUBLESHOOTING.md`；不阻塞 LAMMPS 场景（走 `.pt2` C++ 路径） |
| 设备名不是 K500SM_AI | 直推命令加 `--expected-dcu-name ''` |
| `dp freeze` 找不到命令/参数名 | `python3 -m deepmd.pt.entrypoints.main freeze -m ... -o ...` |
| freeze 出的 .pt2 无 with-comm | 模型不支持 edge-parallel 属异常（SeZM 应支持）；贴 `dp freeze` 全日志回来 |
| LAMMPS lost atoms / nan（Fe） | 分布外所致：把 Fe 模板 `velocity ... 300.0` 降到 `1.0`（或先确认 D2 有限性）；只影响物理不影响计时 |
| 4 rank GPU 绑定报错 | 检查预检 `device_count`；`HIP_VISIBLE_DEVICES` 与 `CUDA_VISIBLE_DEVICES` 冲突时工具会明确报错 |
| 单卡/多卡结果不可比 | 确认两边 `--replicate` 与 `--steps/--profile-skip/--profile-calls` 完全一致 |
