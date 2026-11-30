# DPA4 算子融合与接入计划

范围：把 `edge_combine` 接进 DPA4 的模型图，再把 grid pair（`from_grid(to_grid(l)·to_grid(r))`）
做成 DCU 上的算子并接入。两个算子的收益口径不同，排在后面的第 4 节里对照。

## 1. edge_combine 的作用

DPA4 的前向与反向在 E-major 张量上有大量逐元素 pass，形状是 `[1, E, R, C]`（E 是边，
R 是行，C 是通道）。一次卷积下来，同一条链往往被拆成三到四趟跑：

1. 残差加：`x = x + residual`
2. 门控乘：`x = x * gate`，gate 可以按通道 `(E,1,C)`、按行 `(E,R,1)`、按边 `(E,1,1)` 或为标量
3. 初值与偏置：先 `zero_()` 再 scatter，或者最后 `x = x + bias`

每一趟都在读写同一批字节，而且都已经跑到访存 roofline，所以能省下的只有趟数。

`edge_combine` 把这三类趟合成一趟，一个核、一次写：

```
out[e, r, c] = Σ_t coef_t · Π_f factor_{t,f}[e, …]
```

一个项是单个张量（线性项），或者一个元组（乘积项）。因子按七种方式广播：

| 形状 | 含义 |
| --- | --- |
| `(E,R,C)` | 全尺寸 |
| `(E,R,1)` | 按行 |
| `(E,1,C)` | 按通道 |
| `(E,1,1)` | 按边 |
| `(1,R,1)` | 行常数 |
| `(1,1,C)` | 通道常数 |
| `(1,)` | 标量 |

于是 `(x + residual) * gate + bias` 是一次调用：

```python
edge_combine(x, residual, (gate,), bias, coefficients=(1, 1, 1, 1))
```

`x * gate` 是一次调用：`edge_combine((x, gate))`。上限是 4 项、8 因子，写在
`python/kernels/combine.py`。

反向也跟着融合：每个输入的梯度等于「系数 × 该项其它因子的乘积 × 上游梯度」，再按它广播出去的轴
求和。这样反向不必把中间乘积物化。

它针对的池子在 profile 里是 488.1 ms（占 40.1%），但 `docs/c6-elementwise-audit.md` 实测后判定
这笔钱拿不到：池子里是孤立单点 op，两侧被 GEMM、gather、scatter 隔开，长度 ≥3 的同形链只有
16.2 ms，理论上限 20 到 25 ms。所以下面按 20 到 25 ms 排，不按 488 ms 排。

算子已经完成，缺的是模型级接缝：`kernels/edge_combine/edge_combine.cpp` 带 autograd，
DCU 精度、延迟、算子级 e2e 都有（`tests/csrc/e2e/test_edge_combine_e2e.py`，全尺寸 181838 边，
覆盖前向链、反向、下游消费与非连续因子）。本仓库里没有任何模型代码调用它，
`python/model/` 零处引用，调用它的只有测试与验证脚本。

接缝在 `deepmd-kit` 里定位到三处候选：

| 位置 | 原表达式 | 融合后 |
| --- | --- | --- |
| `pt/model/descriptor/sezm_nn/so2.py:2653-2666` | 先存 `residual = x_local`，再 `x_local = residual + scale * x_local` | 一次 `edge_combine((residual,), (scale, x_local))` |
| `pt/model/descriptor/sezm_nn/norm.py:244` | `x * weight + bias` | 一次 `edge_combine((x, weight), bias)`，trace 里 mul 1.25 ms、add 0.61 ms |
| `pt/model/descriptor/sezm_nn/activation.py:294-301` | `index_select` 展开 gate，再 `x[1:] * gates` 写进 `x.new_empty` 的两段 | 一次 `edge_combine(x0, (x[1:], gates))` |

第三处已经有 `slot_pack_scale` 占着（`operators.md` 记的 `activation.py:213` 就是同一个
`GatedActivation.forward`），两个算子在这一处重叠，要先决定留哪个：`slot_pack_scale` 已经在用，
`edge_combine` 覆盖面更宽，但多一层项表调度。

三处都在同一条栈上：`so2.py` 的 `# === Step 1. Multi-layer SO(2) mixing (pre-norm + residual) ===`
里那个循环，依次是 `inter_norm`（`norm.py` 的 `EquivariantRMSNorm`）、`so2_linear`、`non_linear`
（`GatedActivation`）、残差。也就是说这全是 SO(2) 消息传递（conv）侧，没有一处落在 FFN 上。

FFN 侧不值得接：本 trace 里 `fitting` 覆盖 1.8 ms，`descriptor` 99.1 ms（其中 so2 51.9 ms、
grid_net 24.4 ms）。FFN 的逐元素链是 GEMM 的 epilogue（bias、激活、残差），紧邻矩阵乘，
一个独立的逐元素核没有想象空间。上游对这段的做法是 C2 `graph_fitting`，把 epilogue 吸进 GEMM，
不属于 `edge_combine` 的形态。

trace 里反向的 `aten::mul` 有 10.49 ms 挂在 `MulBackward0` 下面，说明这些链的钱主要在反向上，
接缝必须走带 autograd 的那个入口，只换前向不会有效果。

## 2. edge_combine 的规格与工期

### 2.1 形状与片上账

本 checkpoint 的尺寸：E=181838，C=64，R 由调用点决定（profile 里是 1 到 16）。每个因子每边
`R·C·4`，R=16 时是 4 KB。

没有收缩轴，也没有中间量。一条 wave 处理一条边的一行 `(r, c)`，部分和留在寄存器，因子按需读。
单边全部因子加输出按 R=16 算是 4 KB 量级，不需要 LDS 分块，也不需要跨 wave 同步。

结论：能在片上做完，代价只跟读的字节数有关。

### 2.2 是不是 GEMM 类

不是 GEMM。逐元素 FMAD，没有矩阵收缩，省下来的是 pass 数（k 趟合 1 趟）。

### 2.3 工期

| 步 | 产物 | 天数 |
| --- | --- | ---: |
| 1 | 确认三处候选的实际链长与布局，选出要接的一到两处（尤其是 `activation.py` 与 `slot_pack_scale` 的重叠） | 0.5 |
| 2 | 在命中的模块里加 `edge_combine` 分支与回退条件（dtype、形状、链长 ≥3 才走） | 1 |
| 3 | L3 parity：与 DeepMD 原实现逐元素对照 | 0.5 |
| 4 | L4 端到端 A/B：`--fused on/off` 两次运行对比 | 0.5 |

2.5 到 3 天。一周有余。

### 2.4 风险

审计给的 20 到 25 ms 是上限，落到端到端可能只有十几毫秒，要接受这个量级再排期。
如果第 3 天的 A/B 显示没有收益，转替代路线：C1b 35.3 ms（`copy_`/`cat`，`edge_combine` 覆盖不到）、
`fill_` 审计 75.4 ms、C5 55.4 ms。
同形链在 profile 里散布在多个模块，接缝可能要开两处以上，第 1 天的定位结果决定工作量。

## 3. grid_net pair

### 3.1 它算什么

上游把每个 grid 算子都写成同一个核心表达式（`source/op/pt/dpa4/grid_pair.cu` 头部注释）：

```
lg[n,g,c] = Σ_p T[g,p] · left[n,p,c]
rg[n,g,c] = Σ_p T[g,p] · right[n,p,c]
out[n,p,c] = Σ_g F[g,p] · lg[n,g,c] · rg[n,g,c]
```

`T` 是 to_grid 矩阵，`F` 是 from_grid 矩阵，两者都是常数（`projector` 的 buffer，没有参数梯度）。

本 checkpoint（`dpa4-air.txt`：`lmax=3, mmax=1, channels=64`）的具体尺寸：

| 符号 | 含义 | 本 checkpoint 取值 | 怎么来的 |
| --- | --- | ---: | --- |
| E | 边数，即 `n` | 181838 | trace 与 `operators.md` 的生产尺寸 |
| P | 系数槽数，`coeff_dim · n_frames` | 48 | `3·(lmax+1)² = 3·16`，与 `SUPPORTED_SLOTS` 里的 48 对上 |
| coeff_dim | packed SO(3) 系数维度 | 16 | `(lmax+1)²` |
| n_frames | 帧数，frame_set `[0,-1,+1]` | 3 | `kmax=1` 决定 |
| C | 通道数 | 64 | 配置里的 `channels` |
| G | grid 点数 | 152 | Lebedev 9 精度 38 点 × gamma 采样 4 |
| F | focus 维 | 运行期读 `coeff.shape[2]` | kernel 必须按运行期值分档 |

`G = 152` 的推导在 `deepmd/dpmodel/descriptor/dpa4_nn/projection.py`：`required_precision = 3·lmax = 9`
命中 `LEBEDEV_PRECISION_TO_NPOINTS[9] = 38`，`n_gamma = 3·kmax + 1 = 4`，两者相乘。

张量形状（F 记为 f）：

| 名字 | shape | 每边字节（f=1） |
| --- | --- | ---: |
| left, right | `(E, P, f, C)` | 12.3 KB |
| grid 中间量 lg, rg | `(E, G, f, C)` | 38.9 KB |
| out | `(E, P, f, C)` | 12.3 KB |
| T | `(G, P)` | 共 29 KB，常数 |
| F | `(P, G)` | 共 29 KB，常数 |

### 3.2 不融合时多做了什么

grid field 每边 38.9 KB，是系数操作数 12.3 KB 的 3.2 倍。稠密组合要写一次、读两次（逐点乘读、
反向投影读），再叠加 einsum 跨非相邻轴带来的全尺寸 layout copy。

`deepmd/pt_expt/kernels/cuda/dpa4/grid_pair.py` 的注释写 39 倍，`grid_pair.cu` 写 6 到 10 倍，
两个口径对不上。按本 checkpoint 的 (152, 48) 算是 3.2 倍，计划只用这个数。

### 3.3 片上账

寄存器（forward，一条 wave 负责一条边）：

| 数组 | 元素 | 说明 |
| --- | ---: | --- |
| left | P·C = 3072 float | 12.3 KB |
| right | P·C = 3072 float | 12.3 KB |
| out | P·C = 3072 float | 12.3 KB |
| 合计 | 9216 float = 36.9 KB | 除 64 lane 得 144 float/lane |

144 与上游的 `kRegisterBudget = 150` 对得上，说明这套切分在我们这边同样成立。DCU 上
wave64、一个 CU 64 KB 寄存器堆，一条 wave 吃 144 reg/lane 还剩余量给 staging 与地址。

LDS（两张投影表）：`2 · G · P · 4 = 2 · 152 · 48 · 4 = 58.4 KB`。dtk 的 LDS 是 64 KB/CU，
放下两个张量就没有空间给设备栈和其他用途，所以按行分块：
一行需要 `T[g,:]` 与 `F[g,:]`，`(48+48)·4 = 384 B`，24 KB 预算可放 64 行，152 行分 3 块。

结论：能在片上做完。grid 轴不落 HBM，系数操作数常驻寄存器，与上游同一套二维切分
（`CPW` 通道 × `GROUP` 系数切片）。DCU 上一个 block 4 条 wave 就是 4 条边并行，prologue 各一次
LDS 分块。

### 3.4 是不是 GEMM 类

是。核心是两次 `(G×P) @ (P×C)` 收缩夹一次逐点乘，grid 轴充当序列轴，结构与 flash attention 相同。
按 DUMMA 看，单边前向是 `M=G=152, N=C=64, K=P=48` 的两个 GEMM，K 只有 6 个 k8。

建议第一版不走 DUMMA：P=48 太窄，中间量又不落 HBM，收益主要在访存，FFMA 版先把结构跑对
（上游 CUDA 版也是寄存器驻留的 FFMA 走法）。第二版再把投影换 m16n16k8，量一次再决定。

### 3.5 现状与阻塞

| 来源 | 位置 | DCU 可用性 |
| --- | --- | --- |
| 上游 native inference | `source/op/pt/dpa4/grid_pair.cu`，`P ∈ {12,27,48,75,108}` | 否，native 只在 `USE_CUDA_TOOLKIT AND DEEPMD_TORCH_HAS_CUDA` 下构建 |
| 上游 Triton training | `deepmd/pt_expt/kernels/triton/sezm/grid_pair.py`，含一阶与二阶 | 否，本机 LLVM 17 编不了 Triton 3.5 的 IR |
| 本仓库 | 无 | 要自己写 |

接缝有三处调用同一个核心表达式：`GridProduct`（无参节点积）、`GridMLP`（多项式 grid MLP）、
`GridBranch`（单分支 mixer，softmax 在这里恒为 1）。第一版只接 `GridProduct`。

### 3.6 开发步骤与工期

| 步 | 产物 | 天数 |
| --- | --- | ---: |
| 1 | 读 `grid_pair.cu` 与 `projection.py`，把 P、G、f、C 从 checkpoint 里读出来固定成模板参数 | 0.5 |
| 2 | `python/reference/grid_pair.py` 参考实现 + `tests/python` 主机契约测试（对 einsum 稠密组合） | 0.5 |
| 3 | `kernels/grid_pair/grid_pair.cpp` forward：warp per edge，LDS 按 24 KB 分 3 块走 grid | 2 |
| 4 | binding（`grid_pair_bind`）+ DCU 精度测试，对 torch 稠密组合 rtol 1e-5，累加顺序按 g 递增 | 1 |
| 5 | 接缝：`GridProduct.call` 里按 `P in SUPPORTED` 与 dtype 判定，命中走算子，否则回退 | 1 |
| 6 | backward：`ggo`、`g2_l`、`g2_r` 共享同一次 walk（trilinear） | 2 |

forward 到接缝 5 天，加 backward 7 天。一周做 forward 加接缝是可行的，前提是第 4 天就在 DCU 上
跑通第一个形状，不能等 kernel 全写完再上机。

风险项：

`P` 有 7 个取值，第一版只支持 48，其余全部回退，接缝里要写清楚。
`F` 与 widened operand（`n_branches·C`）会让 C 变成运行期量，kernel 要按 C 分档，否则要重编。
二阶（力损失的曲率）是另一套 kernel，本周不做，autograd 阶段先用稠密组合兜底。
数值要按 IEEE fp32、g 递增顺序累加，和上游一致，否则 DCU 上的逐位对照过不了。

## 4. 一页结论

| 项 | grid_net pair | edge_combine |
| --- | --- | --- |
| 计算类型 | 两个投影收缩夹一个逐点乘 | 项表驱动的逐元素 FMAD |
| 是否 GEMM 类 | 是，`(G×P)@(P×C)` 两次，grid 轴即 flash attention 的序列轴 | 否，没有收缩轴 |
| 能否片上做完 | 能。边粒度驻留寄存器，grid 轴按行分块过 LDS | 能。单边 4 KB 级别，一趟流式，不需要 LDS 分块 |
| 算子现状 | 本仓库没有；上游 CUDA 与 Triton 两版在 DCU 上都不可用 | 已完成，DCU 精度/延迟/算子级 e2e 都有 |
| 剩余工作量 | forward 5 天，加 backward 7 天 | 接缝 2.5 到 3 天 |
| 一周能否做完 | forward 加接缝能；forward 加 backward 很紧 | 能，且建议先做 |
| 要省的资源 | grid field 的物化与三次读写 | pass 数（k 趟合 1 趟） |

## 5. 排期

先做 edge_combine，它的算子已经完成，第 3 天就能拿到端到端数字。grid_net 排在其后。

| 天 | 工作 | 产出 |
| --- | --- | --- |
| 1 | edge_combine 接缝定位 | 命中的 Python 行，每条链的长度 |
| 2 | edge_combine 接线与回退条件 | 分支合进模型，默认关闭 |
| 3 | parity 与端到端 A/B | 第一个 L4 数字，决定这条路继续还是停在算子级 |
| 4 | grid_net 读上游，定 shape | P、G、f、C 固定成模板参数 |
| 5 | grid_net 参考实现与主机契约测试 | L0 通过 |
| 6 | grid_net forward kernel | 单个形状跑通 |
| 7 | 缓冲 | DCU 数值调试通常吃满 |
| 8 | binding、精度测试、接缝 | L1 与 L3 |

按 5 个工作日算，第 3 天 edge_combine 到 L4，第 5 天 grid_net 到参考实现。两周可以让 grid_net 的
forward 接缝也落地。

## 6. 前置条件

构建要能跑。上一轮 `setup.py` 卡在 `tileable` 重定义，已经修掉，但还没在 DCU 上重新编过，
这是所有排期的第 0 天。

验证梯子沿用 `operators.md` 的五级（L0 主机契约、L1 精度、L2 延迟、L3 接缝 parity、L4 端到端）。

需要的输入：DPA4-Air checkpoint，`dpa4_inference_trace.json`（181838 边、3000 原子），
以及上游 `deepmd-kit` checkout（`/…/bysj/deepmd-kit`，本计划引用的行号都来自它）。

DCU 上没有 `torch.ops.deepmd.*`，上游 native 融合一个都用不上，所以两个算子都要在本仓库里写。

## 7. 目标如果只是端到端提速

两个算子加起来，端到端大概在 −20 到 −50 ms（1.02 到 1.04 倍）。真正的大头是
`execution-model.md` 里的 G2 槽位段，580.0 ms / 47.6%，对应 C7 那条线。两条接缝打通之后，
G2 可以照抄这里的算子骨架、测试和接缝写法。
