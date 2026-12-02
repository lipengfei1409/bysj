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

多卡是 LAMMPS 的 MPI 域分解，每个 rank 拿一个子域加 ghost 原子，跑一份完整的 DPA4
推理。DPA4 的 descriptor 是消息传递的，SO(2) 卷积要读源原子的特征，所以除了 ghost
坐标和力，模型内部还要交换 ghost 特征。模型里没有 collective，只有点对点。

每步的计算：LAMMPS 做积分和近邻列表。pair style 在 host 侧组装 local 加 ghost 的坐标、
类型，并把 LAMMPS 的 border 元数据做成 `comm_dict`（`send_list`、`send_proc`、
`recv_proc`、`communicator`、`nlocal`、`nghost`）。模型在每个 interaction block 的
SO(2) 卷积输入处刷新 ghost 行（`exchange_ghost_features`，落到
`torch.ops.deepmd_export.border_op`），最后算能量和所有原子的力。
`comm_reverse = numb_models * 3` 让 LAMMPS 把 ghost 力汇总回 owner。

每步的通信：
- LAMMPS host 侧：forward comm 发 ghost 坐标，同步等待；reverse comm 汇总 ghost 力；
  近邻表重建时 border 和 exchange；thermo 偶尔一次全局能量 Allreduce。
- 模型侧：每个 interaction block 一次 ghost 特征 border 交换，反向一次对应的梯度交换。
  n_blocks=3 时每步前向 3 次、反向 3 次点对点交换。
- 单 rank 时 ghost 特征通过 LAMMPS atom map 从本地 owner 行 gather，没有 MPI；多 rank
  要用带 comm 的 artifact（with-comm build），否则多 rank 会显式报错，不会静默跳过
  ghost 交换。

出发点：
- 节点特征是全局坐标系下的 SO(3) 系数，ghost 和 owner 的表示相同，按行拷贝就是精确的，
  不需要旋转对齐。
- 交换放在 SO(2) 卷积输入，也就是 descriptor 里唯一的跨节点操作，消息读取处 ghost 行
  一定正确，交换次数压到每 block 一次；attention/residual 的历史可以在本地重建。
- 反向的梯度交换让 `autograd.grad` 的力能跨 rank 累加，不用另写力的归约。
- `comm_dict` 直接复用 LAMMPS 已有的 border 元数据，deepmd 不重建邻居表。

通信特点：

- 点对点，没有 collective（只有 thermo 的全局能量 Allreduce）。邻居图是域分解的 stencil，
  不是全连接。
- 同步点多且固定。每步有 forward comm、每个 block 一次特征交换、reverse comm、每个
  block 一次梯度交换；n_blocks=3 时每步约 8 次同步。
- 延迟主导。单次交换是 ghost 数乘特征行大小（Air 配置每行 16×64×4 B = 4 KB），消息小、
  次数多；每 rank 计算在亚毫秒到毫秒级，几次同步的延迟和它同阶。
- 消息随切分和边界变化。切得越细，邻居 rank 越多、单条消息越小，ghost 占比按表面体积
  比上升；原子迁移和近邻表重建时交换量波动。
- host 和 device 两条路径。坐标和力在 host 组装，ghost 行在设备上交换。
- 交换不做变换。全局帧系数按行拷贝，数值精确。

融合切入点，按收益排：

1. 非阻塞的 block 内交换。卷积的目标原子里，邻域全在本地的那部分不依赖 ghost 行，可以
   先算，等 ghost 行到达再算边界原子。
2. 反向梯度交换与力回填、反传的局部部分重叠，摊薄交换延迟。
3. 设备缓冲直通和 GPU-aware MPI。ghost 行交换现在要先 `contiguous`；坐标和力仍在 host
   组装。
4. 消息合并。单 rank 的 map gather 和多 rank 的 `send_list` 各自合并，减少点对点消息数。

验收：rocprofv3 加 MPI 计时，看每步 comm 占比和重叠率；强扩展扫 1、2、4、8 卡，每 rank
原子数取几档。
