# DCU 上测试并 profile Triton kernel 的方案

两套 kernel。本仓库的 `kernels/linear/linear.py`：冠军配置 64×64×32 w4 s2 g2，gfx928 pod
上 1.02 至 1.03× rocBLAS，gfx936 未重测。deepmd 自带的 `deepmd/pt_expt/kernels/`：四层
实现（Triton、CUDA 扩展、cuTile、CuTe-DSL），DPA4 能用到的只有 Triton 层（§1.2）。

`tile_configs.py` 的内置表按 CUDA GPU 名建立，DCU（`BW`/`K500SM_AI`）没有条目，每个
shape key 都落到保守默认：数值正确，没有调优。

测量纪律：同 pod 的 rocBLAS 有 30/15 两档状态。每轮先测 rocBLAS 当 canary，绝对 TF
同档内比，跨轮只比比值。

## 1. 算子清单

DPA4（SeZM）的四套后端互斥。`so2.py` 检查 `DP_TRITON_INFER`、`DP_CUTE_INFER`、
`DP_CUTILE_INFER` 只能开一个。

### 1.1 门控

| 环境变量 | 取值 | 作用 |
| --- | --- | --- |
| `DP_TRITON_INFER` | 0 到 3 | 推理 Triton 层：0=eager，1=无表通用 kernel，2=查表融合栈，3=fp16x3 拆偿 GEMM |
| `DP_TRITON_TRAIN` | 0 到 1 | 训练 Triton 层（逐 kernel 开关） |
| `DP_CUDA_INFER` | 0 到 2 | C++/CUDA 扩展层：1=radial/wigner/scatter，2=整条 SO2 卷积 mega-kernel |
| `DP_CUDA_TRAIN` | 0/1 | CUDA 训练形 value path |
| `DP_CUTE_INFER` | 0/1 | CuTe-DSL value path（与 Triton/cuTile 互斥） |
| `DP_CUTILE_INFER` | 0/1 | cuTile SeZM kernel（与 Triton/CuTe 互斥） |

### 1.2 Triton 层（DCU 唯一可用）

| 级别 | kernel | 对应部件 | gfx936 |
| --- | --- | --- | --- |
| 1 | `so2_rotation` | 块对角 Wigner 旋转（rotate-to-local / back） | 已接线，未验证 |
| 1 | `radial_mix` | 径向 degree mixer | 已接线，未验证 |
| 1 | `so2_block_gemm` | SO2Linear 块对角 GEMM（BN=64、ieee） | 已接线，未验证 |
| 1 | `wigner_monomials` | Wigner-D 块单阶基 | 已接线，未验证 |
| 1 | `flash_atten` | SO(2) attention 的 edge 到 node 聚合 | 已接线，未验证 |
| 1 | `force_assembly` | 分段力/维里 assemble（`transform_output.py`） | 已接线，未验证 |
| 1 | `segment_softmax` | 目标分段 softmax（fp32 且 attention 宽度 ≤16） | 已接线，未验证 |
| 1 | `gated_activation` + `second_order` | gated SO(2) 激活及其二阶导 | 已接线，未验证 |
| 1 | `grid_pair`（训练形） | grid pair product（≥75 slots 才绑） | 已接线，未验证 |
| 2 | `so2_value_path` | 整条 value path 融合 | 已接线，未验证 |
| 3 | `so2_stack_fp16x3` | 拆偿 fp16 混合栈 GEMM（有界精度扰动） | 已接线，未验证 |

### 1.3 五个线性模块

| 部件（`sezm_nn/`） | 结构 | deepmd kernel | 方案 |
| --- | --- | --- | --- |
| ChannelLinear | `"...i,io->...o"`，W (Cin,Cout) 自然布局 | 无（einsum 走 rocBLAS） | 复用 `kernels/linear`，换 stride 方向，零新 kernel |
| FocusLinear | `"bfi,ifo->bfo"`，W (Cin,F,Cout) | 无 | F 次 launch 包装（F=1 即 ChannelLinear 情形），F 大时 kernel 加 focus 维 |
| SO2Linear | \|m\| 块对角，m=0 无约束，\|m\|>0 复数乘法形式 | 有 `so2_block_gemm`，CUDA 侧 `so2_conv(_train)` | 直接用或移植 deepmd 实现 |
| SO3Linear | per-l 权重经 `expand_index` 展开到 (l,m) | 无 | 按 l 分 4 次 launch（copy 展平），grouped kernel 第二步 |
| SO3GridProjector | 固定 Wigner-D 投影矩阵 to_grid/from_grid | 无 | 复用 `kernels/linear`（固定矩阵、两个方向） |

### 1.4 NVIDIA 专用层

- CUDA 扩展（`cuda/dpa4/`）：`edge_radial`、`wigner_dense`（省 5 趟全尺寸扫描）、
  `zonal_scatter`、`grid_pair`、`so2_conv`（level ≥2）、`so2_conv_train`（`DP_CUDA_TRAIN=1`）。
- cuTile（`DP_CUTILE_INFER`）：`flash_atten`、`force_assembly`、`wigner_monomials`、
  `so2_rotate_mix`、`so2_mixing_stack`、`so2_value_path`。
- CuTe-DSL（`DP_CUTE_INFER`）：value path 的 forward/backward/operator，Hopper 及以上。

不是 DPA4 的：`triton/env_mat`、`triton/dpa1/*`、`cuda/dpa1/*`、`dpa4c/*`、`source/lib`。

## 2. 已完成

- 线性算子：`kernels/linear/linear.py`（Triton GEMM，W 按 stride 读，bias 融进 epilogue，
  EVEN/masked 双变体，GROUP_M）、`python/kernels/linear.py`（契约包装，文件路径加载
  实现，缺 triton 显式报错）、`python/reference/linear.py`（oracle）、两个测试文件。
  本地契约套件 209 项全绿。提交 `2b43043`、`fd2cdbc`。
- 探针：`triton_probe` 三个 dtype 通道（fp16/fp32/bf16），`tilelang_probe` 同构重写。
  提交 `5997e70`、`fa3f96e`、`a0658fc`、`9935670`。
- gfx936 已测：rocBLAS fp16 0.058 ms = 293.81 TF，fp32 0.364 ms = 47.23 TF（6.22×）；
  TileLang 最佳 52.46 TF（0.179×），fp32 被 DTK `GEMM_MLS` 白名单挡（只收 gfx938、
  gfx92a、gfx946）。旧卡 fp32 基线 30.56 TF（0.255 TF/CU）不能直接搬，本卡 0.59 TF/CU。
- deepmd 侧：11 个 Triton kernel 已接线（§1.2），DCU 没有 tile 表；`sweep_tile_configs`、
  `merge_tile_configs`、`autotune.py` 现成；SO2Linear 有 `so2_block_gemm`，其余四个线性
  模块没有独立 kernel。

## 3. 测试

L0 单元级：`tests/dcu/test_triton_linear.py` 覆盖 EVEN、masked、bias 和 144000×384×384。
要补非整除 K 的模型形状和 F>1 通道。

```bash
export PYTHONPATH="$PWD/python"
python -m unittest tests.dcu.test_triton_linear -v
```

L1 逐 kernel 级（deepmd 自带，fp64 参考）：

```bash
cd <deepmd-kit checkout>
python -m pytest source/tests/pt/model/test_descriptor_sezm_triton.py -v -x
python -m pytest source/tests/pt_expt/descriptor/test_dpa4_ckpt_triton.py -v -x
```

L2 模型级。`DP_TRITON_INFER` 在模块构造时读取，每个 level 单独进程跑：

```bash
for lvl in 0 1 2 3; do
    DP_TRITON_INFER=$lvl python /tmp/dp_level_check.py
done
```

`/tmp/dp_level_check.py` 加载 `DPA4-Air-OMol25-100M-v20260820.pt`，同帧 eval 出
energy 和 force，与 level 0 比对。门限先放 rel 1e-5、force 1e-6 量级，按实测收紧；
level 3（fp16x3）单独一栏，门限放宽一档。失败按 kernel family 二分（patch 各模块的
`*_AVAILABLE` 后重建模型）。形状用 Air 档：lmax=3、mmax=1、Cf=64、E≈1.4e5、N=3000、
F=1；另过 F>1、cf=96 的配置。每档跑两次查一致性。

## 4. Profile

P1 微基准。本仓库：`triton_probe --sweep --dtypes fp32,fp16` 在 gfx936 上重锚；
`test_triton_gemm_compare.py` 出三臂（triton、rocblas、aten）的形状扫描。deepmd：
`sweep_tile_configs` 按 shape key（`focus_dim/C_wide × lmax`）在生产边数下计时全部候选，
按各族 win 规则（3% 噪声边际）出赢家：

```bash
cd <deepmd-kit checkout>
python -m deepmd.pt_expt.kernels.triton.sezm.sweep_tile_configs \
    --model <path>/DPA4-Air-OMol25-100M-v20260820.pt --device cuda:0
```

P2 指令级（`docs/dmk-profiling.md` 的模式）。Triton kernel 名带 `sezm_triton::` 前缀，
可按行归因：

```bash
rocprofv3 --kernel-trace -f csv -o /tmp/tk -- python <单 kernel 循环脚本>
rocprofv3 --pmc SQ_INSTS_VALU,SQ_INSTS_LDS,SQ_LDS_BANK_CONFLICT,\
GRBM_GUI_ACTIVE,TCP_TCC_REQ -f csv -o /tmp/tp -- python <同上>
```

判读沿用 gemm.md §3：ALU% 偏高查 64 位地址算术，bank conflict 查 swizzle，L2 hit 查栅格化。

P3 端到端：同帧跑 `DP_TRITON_INFER=0/1/2`，各配 rocprofv3 或 torch.profiler，per-kernel
时间表 diff，总时长变化按 kernel family 拆账。

## 5. 可修改点

| # | 位置 | 改什么 | 为什么 |
| --- | --- | --- | --- |
| 1 | deepmd `tile_config_data.py` | 给 DCU 建表：跑 sweep，`merge_tile_configs.py` 按设备名并入 | 现在全走保守默认；level 2 的前提 |
| 2 | deepmd level 3 | gfx936 上验证、启用 fp16x3 拆偿 GEMM | fp16:fp32 吞吐约 6.2×，收益最大的一块 |
| 3 | `kernels/linear/linear.py` | tile 重锚 gfx936（BK=64、深流水） | 冠军是 gfx928 测的 |
| 4 | 同上 | B 读法 A/B：W^T stride 对自然 NN | 转置读法在 gfx936 的代价未测 |
| 5 | 同上 | masked 尾块拆分：EVEN 主体加仅尾块 masked | 长条形形状约 12% 的 VALU 税 |
| 6 | 同上 | grid projector 的转置融进 epilogue | 省一次独立 kernel |
| 7 | deepmd `so2_block_gemm.py` | BN=64 constexpr（N=192 的 pow2 浪费约 25%），扫 BN=48/96 | 建表后的下一层 |
| 8 | 通用 | GROUP_M 栅格化 gfx936 复测（gfx928 上 ≤0.5%） | 80CU、更大 L2 下可能翻正 |

## 6. 下一步计划

### 6.1 先做哪块

1. 数值门（先做，不依赖调优）。跑 L1 和 L2，产出每个 kernel 在 gfx936 上是否成立的
   结论和不成立的 family 名单。
2. DCU tile 表（数值门之后）。DCU 上跑 `sweep_tile_configs --model`，用
   `merge_tile_configs` 按 `BW` 设备名并入。验收：`DP_TRITON_INFER=2` 能开且端到端
   不慢于 level 1。
3. fp16x3（收益最大，可与 2 并行）。先把 level-3 数值跑通（fp64 参考，放宽门限），
   再计时。验收：误差在门限内，mixing stack 时间下降。
4. linear 重锚（独立）。`triton_probe --sweep --dtypes fp16,fp32` 在 gfx936 上重扫，
   更新冠军 tile，同时 A/B 两种 B 读法。验收：2048³ 和 144000×384×384 达到 rocBLAS
   的 0.9× 以上。
5. ChannelLinear/FocusLinear 包装（依赖 4）。launch 变体和 F 次 launch。验收：对 einsum
   1e-5 内。

### 6.2 LAMMPS + DeepMD 的多卡：通信、计算与融合

具体设计、下一步、收益模型和工期统一见 [DPA4 多卡细粒度通算融合方案](dpa4-multigpu-overlap-plan.md)。以下为源码核对后的简要口径，替代此前“无 collective、固定约 8 次同步、必然延迟主导”的表述。

- LAMMPS 按 MPI 子域划分 owned/ghost 原子；需要通信的 DPA4 block 在 SO(2) 卷积入口刷新 ghost 特征，求力时反向返回特征梯度。首 block 是否需要交换取决于初始化配置。
- ghost 特征为共享全局帧下的 SO(3) 系数，可按行复制。路由复用 LAMMPS 的 border 元数据，可能经过多方向或多跳转发，不是直接对全部几何邻居逐个收发。
- 当前 `border_op` 每轮使用收发与等待，前向、反向末尾都有 MPI Barrier；设备直通分支还有整设备同步，非直通分支可能整表 CPU staging。LAMMPS 邻居表判定等也可包含 collective。
- 同步、消息和字节数须逐 rank、block、swap 实测。4 KiB 只是某个 Air 配置的一行特征，不是一条消息，不能套用到当前 Plus。
- 模型内特征梯度交换与最终 ghost 力回传不同；普通 pair 和定制 Kokkos 路径的力回传调用位置也不同，不能用 `comm_reverse` 的模型偏差配置解释全部主力回传。

先做两卡基线与 I/B/S 依赖统计，再做单层 begin/finish 和完整目标集合拆分；前向验证后补齐反向及 with-comm 导出。消息分块、DUSHMEM 和生产/发送融合按收益逐步投入，不先重写整个 MD 调度。
