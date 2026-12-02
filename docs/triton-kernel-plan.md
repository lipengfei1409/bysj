# DCU 上测试并 profile 现有 Triton kernel 的方案

对象是两套 kernel：

1. **本仓库的**：`kernels/linear/linear.py`（冠军配置 64×64×32 w4 s2 g2，gfx928 pod 实测
   1.02–1.03× rocBLAS，**gfx936 未重锚**）。
2. **deepmd 自带的**：`deepmd/pt_expt/kernels/` 四层实现（Triton / CUDA 扩展 / cuTile /
   CuTe-DSL），DPA4 能用到的部分见 §1。关键事实：`tile_configs.py` 按 **CUDA GPU 名**
   建内置表，DCU（`BW`/`K500SM_AI`）没有条目 → 每个 key 都落到"正确但未调优"的保守默认。

测量纪律（gemm.md 的教训，全程适用）：同 pod 的 rocBLAS 有 30/15 两档状态，
**每轮以 rocBLAS 行为 canary，绝对 TF 只同档可比，比值是唯一跨轮通货**。

## 1. DPA4 能用到的 kernel 全景

DPA4（SeZM）在 deepmd 里有四套后端，**互相排斥**（`so2.py` 显式检查
`DP_TRITON_INFER` / `DP_CUTE_INFER` / `DP_CUTILE_INFER` 只能开一个）。
**DCU 上只有 Triton 层（§1.2）可运行**，其余三层需要 NVIDIA 工具链/硬件。

### 1.1 门控系统

| 环境变量 | 取值 | 作用 |
| --- | --- | --- |
| `DP_TRITON_INFER` | 0–3 | 推理 Triton 层：0=eager，1=无表通用 kernel，2=查表融合栈，3=fp16x3 拆偿 GEMM |
| `DP_TRITON_TRAIN` | 0–1 | 训练 Triton 层（逐 kernel 开关） |
| `DP_CUDA_INFER` | 0–2 | C++/CUDA 扩展层：1=radial/wigner/scatter，2=整条 SO2 卷积 mega-kernel |
| `DP_CUDA_TRAIN` | 0/1 | CUDA 训练形 value path |
| `DP_CUTE_INFER` | 0/1 | CuTe-DSL value path（与 Triton/cuTile 互斥） |
| `DP_CUTILE_INFER` | 0/1 | cuTile SeZM kernel（与 Triton/CuTe 互斥） |

### 1.2 Triton 层（DCU 唯一可用；本方案的主要对象）

| 级别 | kernel（`triton/sezm/`） | 对应模型部件 | gfx936 状态 |
| --- | --- | --- | --- |
| 1 | `so2_rotation` | 块对角 Wigner 旋转（rotate-to-local / back） | 已接线，**DCU 未验证** |
| 1 | `radial_mix` | 径向 degree mixer | 已接线，未验证 |
| 1 | `so2_block_gemm` | **SO2Linear** 块对角 GEMM（BN=64、ieee） | 已接线，未验证 |
| 1 | `wigner_monomials` | Wigner-D 块单阶基 | 已接线，未验证 |
| 1 | `flash_atten` | SO(2) attention 的 edge→node 聚合 | 已接线，未验证 |
| 1 | `force_assembly` | 分段力/维里 assemble（`transform_output.py`） | 已接线，未验证 |
| 1 | `segment_softmax` | 目标分段 softmax（fp32 且 attention 宽度 ≤16） | 已接线，未验证 |
| 1 | `gated_activation` + `second_order` | gated SO(2) 激活及其二阶导 | 已接线，未验证 |
| 1 | `grid_pair`（训练形） | grid pair product（≥75 slots 才绑） | 已接线，未验证 |
| 2 | `so2_value_path` | 整条 value path 融合（rotate+mix+栈+competition） | 已接线，未验证 |
| 3 | `so2_stack_fp16x3` | 拆偿 fp16 混合栈 GEMM（有界精度扰动） | 已接线，未验证 |
| — | `indexing` | 布局辅助（非 kernel） | — |

### 1.3 五个线性模块 → kernel 映射

| 模型部件（`deepmd/pt/model/descriptor/sezm_nn/`） | einsum / 结构 | deepmd 现有 kernel | 本仓库方案 |
| --- | --- | --- | --- |
| **ChannelLinear** | `"...i,io->...o"`，W (Cin,Cout) 自然布局 | 无（einsum→rocBLAS） | **复用 `kernels/linear` kernel**（换 stride 方向的 launch 变体，零新 kernel） |
| **FocusLinear** | `"bfi,ifo->bfo"`，W (Cin,F,Cout) | 无 | F 次 launch 包装（F=1 时即 ChannelLinear 情形）；F 大时 kernel 体加 focus 维 |
| **SO2Linear** | \|m\| 块对角，m=0 无约束 + \|m\|>0 复数乘法形式 | **有**：`so2_block_gemm`（Triton）+ CUDA `so2_conv(_train)` | 直接用/移植 deepmd 实现 |
| **SO3Linear** | per-l 权重经 `expand_index` 展开到 (l,m) | 无 | 按 l 分 4 次 launch（copy 展平）；grouped kernel 第二步 |
| **SO3GridProjector** | 固定 Wigner-D 投影矩阵 to_grid/from_grid | 无 | **复用 `kernels/linear` kernel**（固定矩阵、两个方向） |

### 1.4 NVIDIA 专用层（DCU 不可用）

- **CUDA 扩展层**（`cuda/dpa4/`）：`edge_radial`（envelope+radial basis 融合）、
  `wigner_dense`（dense Wigner-D，省 5 趟全尺寸扫描）、`zonal_scatter`（几何初始
  embedding）、`grid_pair`（CUDA 训练形）、`so2_conv`（level ≥2 推理 mega-kernel）、
  `so2_conv_train`（`DP_CUDA_TRAIN=1`）。DPA1 graph 算子（`cuda/dpa1/*`）与 DPA4C
  （`dpa4c/*`）不服务标准 DPA4。
- **cuTile 层**（`cutile/sezm/`，`DP_CUTILE_INFER`）：`flash_atten`、`force_assembly`、
  `wigner_monomials`、`so2_rotate_mix`、`so2_mixing_stack`、`so2_value_path`、`indexing`。
- **CuTe-DSL 层**（`cute/sezm/`，`DP_CUTE_INFER`）：整条 SO2 value path 的
  forward/backward/operator（Hopper+）。

不属于 DPA4 的：`triton/env_mat`（se-family 通用环境矩阵，DPA4 走自己的
`edge_radial` 路径）、`triton/dpa1/*`、`cuda/dpa1/*`、`dpa4c/*`、经典 `source/lib`
（TF/老 C++ 路径）。

## 2. 已完成的工作

### 2.1 本仓库 Triton 线性算子（已提交）

- `kernels/linear/linear.py`：Triton `tl.dot` GEMM（triton_probe 的 DTK 验证 kernel 体）
  + W 按 `W.T` stride 读（无转置拷贝）+ bias epilogue + EVEN/masked 双变体 + GROUP_M。
- `python/kernels/linear.py`：契约包装（contiguous fp32、`(M,K)×(N,K)[(N,)]`、校验先于
  DCU 门、缺 triton 显式报错无静默回退），文件路径加载 `kernels/linear/linear.py`。
- `python/reference/linear.py`：torch oracle（`F.linear`），同款校验。
- `tests/python/test_linear.py`（CPU 契约：校验错误、oracle 数值、triton 缺失路径）；
  `tests/dcu/test_triton_linear.py`（DCU 数值：2048³ EVEN、模型形状 144000×384×384、
  masked 变体、带/不带 bias）。
- 包导出 + README + 固定清单测试同步；本地全量契约套件 **209 项全绿**。
- 提交：`2b43043`（算子）、`fd2cdbc`（实现移入 `kernels/`）。

### 2.2 探针（已提交）

- `tools/triton_probe.py`：stage 7 计时改为**逐 dtype 通道**（fp16/fp32 各带
  rocBLAS 基线 + 比率 + sweep），新增 **bf16 通道**（stage 5b 正确性 + 计时/容差）；
  阶段流保持原骨架：1 导入→2 目标→3 冒烟→4/5 正确性→5b bf16→6 ISA→7 逐通道计时→
  6b 复扫→8 roofline→9 冠军数值。
- `tools/tilelang_probe.py`：按 triton_probe 骨架重写（模块层只剩
  imports/`_VERDICTS`/`verdict()`/`main()`，全部构造器与阶段嵌进 main；stage 4=fp32、
  5=fp16、6 源码 census、6b 冠军复扫、8 数值）。保留 pod 验证过的三处坑（无
  `from __future__ import annotations`、真 TVM `Target` 对象、三张量 kernel 调用）。
- 提交：`5997e70`、`fa3f96e`、`a0658fc`、`9935670`（改名）。

### 2.3 gfx936 已测数据（pod：BW / gfx936 / 80 CU / 64 GiB，DTK 26.04）

- rocBLAS 2048³：**fp16 0.058 ms = 293.81 TF**（3 轮中位）；**fp32 0.364 ms =
  47.23 TF**；fp16:fp32 = **6.22×**。比照旧卡（gfx928/120 CU）fp32 快速档
  30.56 TF（0.255 TF/CU）→ 本卡 0.59 TF/CU，约 2.3×——旧卡基线不可迁移。
- TileLang fp16 通道 4 配置全部数值通过；最佳 `64x64x32 s2 t128` = **52.46 TF
  （0.179× rocBLAS）**；fp32 通道被 DTK `GEMM_MLS` 白名单挡住
  （只收 gfx938/gfx92a/gfx946，不含 gfx936）。
- 结论：rocBLAS fp16 的 294 TF 是真实 GEMM 时长（TileLang 独立 lowering 交叉校验了
  数值；fp32 对照点排除了"测量虚高"的解释）；gfx936 的 tile 表/冠军配置均待重锚。

### 2.4 deepmd 侧调查

- 四层 kernel 清单与门控（§1）；DPA4 可用 Triton kernel 11 个（level 1/2/3 见 §1.2）。
- `tile_configs.py` 按 CUDA 设备名建表 → **DCU 没有条目**，所有 shape key 走保守默认。
- 调优基础设施现成：`sweep_tile_configs`（CLI + freeze 自动补扫）、`merge_tile_configs`
  （带读回校验的合并）、`autotune.py`。
- SO2Linear 已有 Triton kernel（`so2_block_gemm`，含 backward、`triton_op` 可进
  AOTInductor），其余四个线性模块无独立 kernel。

## 3. 测试：三级数值门

### L0 单元级（我们的 linear）

已有 `tests/dcu/test_triton_linear.py`（EVEN/masked/bias/模型形状 144000×384×384）。
补两类：非整除 K 的模型形状与 F>1 通道（FocusLinear 包装出现前的预演）。

```bash
export PYTHONPATH="$PWD/python"
python -m unittest tests.dcu.test_triton_linear -v
```

### L1 逐 kernel 级（deepmd 自带测试，在 DCU 上跑）

deepmd 仓库自带两层数值对照（Triton 路径 vs eager 参考，fp64 基准）：

```bash
cd <deepmd-kit checkout>
python -m pytest source/tests/pt/model/test_descriptor_sezm_triton.py -v -x
python -m pytest source/tests/pt_expt/descriptor/test_dpa4_ckpt_triton.py -v -x
```

覆盖 rotate/radial_mix/so2_block_gemm/value_path 各自的 forward+backward+make_fx。
在 DCU 上第一次跑就是"这些 kernel 在 gfx936 上数值是否成立"的答案。

### L2 模型级（整个 DPA4-Air 前向，按 level 逐档）

`DP_TRITON_INFER` 在**模块构造时**读取（为了 trace 时成为编译期常量），所以
**每个 level 必须单独进程跑**，不能同进程改 env：

```bash
for lvl in 0 1 2 3; do
    DP_TRITON_INFER=$lvl python /tmp/dp_level_check.py
done
```

`/tmp/dp_level_check.py`：加载 `DPA4-Air-OMol25-100M-v20260820.pt`，对同一帧
`eval` 出 energy/force，与 level 0（纯 eager）比对：energy 相对误差、force
逐分量最大误差，门限先放 fp32 合同量级（rel 1e-5 / force 1e-6 量级起步，按实测收紧）。
level 3（fp16x3）单独记一栏——它是"有界、已验证的精度扰动换速度"，门限要宽
一档并单独判定。

失败时的二分法：`DP_TRITON_INFER` 是累计式，失败时按 kernel family 逐个关
（patch 各模块的 `*_AVAILABLE` 常量后重建模型），把坏 kernel 定位到单个 family。

### 覆盖与一致性

- 形状用真实模型档：lmax=3/mmax=1/Cf=64、E≈1.4e5、N=3000、F=1（Air 配置）；
  另取 F>1 / cf=96 的配置过一遍（level 2 的表 key 会变）。
- 每档至少重复两次（一致性 + canary 检查）。

## 4. Profile：三层

### P1 微基准（kernel 级）

- **我们的**：`tools/triton_probe.py --sweep --dtypes fp32,fp16`——gfx936 重锚
  冠军配置；`tests/dcu/test_triton_gemm_compare.py` 出三臂（triton/rocblas/aten）
  形状扫描。
- **deepmd 的**：`sweep_tile_configs` 既是调优器也是微基准——按 shape key
  （`focus_dim/C_wide × lmax`）在生产边数下计时全部候选配置并按各族 win 规则
  （3% 噪声边际）出赢家：

```bash
cd <deepmd-kit checkout>
python -m deepmd.pt_expt.kernels.triton.sezm.sweep_tile_configs \
    --model <path>/DPA4-Air-OMol25-100M-v20260820.pt --device cuda:0
# 或逐族手扫：--cf 64 --lmax 3 [--kernels fp32,rotate_fwd,...] [--edges 144000]
```

输出是可直接 merge 进 `tile_config_data.py` 的 Python 片段。

### P2 指令级（单 kernel 归因，`docs/dmk-profiling.md` 的模式）

```bash
# kernel trace：Duration / Grid_Size / Workgroup_Size / VGPR / LDS / 占用
rocprofv3 --kernel-trace -f csv -o /tmp/tk -- python <单 kernel 循环脚本>
# PMC：VALU/LDS 指令数、bank conflict、L2 命中
rocprofv3 --pmc SQ_INSTS_VALU,SQ_INSTS_LDS,SQ_LDS_BANK_CONFLICT,\
GRBM_GUI_ACTIVE,TCP_TCC_REQ -f csv -o /tmp/tp -- python <同上>
```

Triton kernel 名带 `sezm_triton::` 前缀，可直接按行归因。losers 的判读口径
沿用 gemm.md §3：ALU% 偏高查 64 位地址算术、bank conflict 查 swizzle、
L2 hit 查栅格化。

### P3 端到端（模型归因）

同帧前向，`DP_TRITON_INFER=0/1/2` 各跑一次 + rocprofv3（或 torch.profiler），
出 per-kernel 时间表 diff；总时长变化按 kernel family 拆账。

## 5. 可修改的地方（按预期收益排序）

| # | 位置 | 改什么 | 为什么 | 状态 |
| --- | --- | --- | --- | --- |
| 1 | deepmd `tile_config_data.py` | **给 DCU 建表**：DCU 上跑 sweep，`merge_tile_configs.py` 按设备名并入 | 现在全走保守默认；level 2 的前提 | 待做 |
| 2 | deepmd level 3 | gfx936 上验证/启用 **fp16x3** 拆偿 GEMM | 本机 fp16:fp32 矩阵吞吐 ≈ 6.2×，收益量级最大 | 待做 |
| 3 | `kernels/linear/linear.py` | tile 重锚 gfx936（BK=64/深流水） | 冠军是 gfx928 测的 | 待做 |
| 4 | 同上 | B 操作数读法 A/B：W^T stride vs 自然 NN（ChannelLinear 变体） | 转置读法在 gfx936 的代价未测 | 待做 |
| 5 | 同上 | masked 尾块拆分：EVEN 主体 + 仅尾块 masked | 长条形形状的 ~12% VALU 税 | 待做 |
| 6 | 同上 | grid projector 输出 `(N,C,G)→(N,G,C)` 转置融进 epilogue | 省一次独立 kernel | 待做 |
| 7 | deepmd `so2_block_gemm.py` | BN=64 constexpr（N=192 的 pow2 ~25% 浪费），扫 BN=48/96 | 建表后的下一层 | 待做 |
| 8 | 通用 | GROUP_M 栅格化 gfx936 复测（gfx928 上 ≤0.5%） | 80CU/更大 L2 下可能翻正 | 待做 |

## 6. 顺序

1. L1 + L2 数值门先通（DCU 上 deepmd kernel 是否成立是一切前提）；
2. P1 sweep + P3 归因，确定钱在哪个 family；
3. 按 §5 表落改动，每项以 canary 纪律复测比值；
4. 表建好（#1）后再碰 #5/#7 这类 kernel 体改动。
