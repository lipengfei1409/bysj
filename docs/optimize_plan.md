# DPA4 算子融合与接入计划

范围：把 `edge_combine` 接进 DPA4 的模型图，再把 grid pair（`from_grid(to_grid(l)·to_grid(r))`，
节点级）做成 DCU 上的算子并接入。两个算子的收益口径不同，第 5 节里对照。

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
里那个循环，依次是 norm、`so2_linear`、`non_linear`（`GatedActivation`）、残差。这份 checkpoint 的
`so2_inter_norms` 全是 `Identity`，真正跑 `EquivariantRMSNorm` 的是 block 级的 `post_so2_norm`
（`norm.py:244`），所以第二处候选是它。三处都在 SO(2) 消息传递（conv）侧，没有一处落在 FFN 上。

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
| 4 | 端到端 A/B：profile 已移除 `--fused`（只测 stock DeepMD），改自写脚本对照 `DPA4Model(..., fused=...)` 与 stock 两次计时，或直接对照 D1–D4 基线 | 0.5 |

2.5 到 3 天。一周有余。

### 2.4 风险

审计给的 20 到 25 ms 是上限，落到端到端可能只有十几毫秒，要接受这个量级再排期。
如果第 3 天的 A/B 显示没有收益，转替代路线：C1b 35.3 ms（`copy_`/`cat`，`edge_combine` 覆盖不到）、
`fill_` 审计 75.4 ms、C5 55.4 ms。
同形链在 profile 里散布在多个模块，接缝可能要开两处以上，第 1 天的定位结果决定工作量。

## 3. grid_net 融合算子设计与计划

### 3.1 它算什么

上游把每个 grid 算子都写成同一个核心表达式（`source/op/pt/dpa4/grid_pair.cu` 头部注释）：

```
lg[n,g,c] = Σ_p T[g,p] · left[n,p,c]
rg[n,g,c] = Σ_p T[g,p] · right[n,p,c]
out[n,p,c] = Σ_g F[g,p] · lg[n,g,c] · rg[n,g,c]
```

`T` 是 to_grid 矩阵，`F` 是 from_grid 矩阵，两者都是常数（`projector` 的 buffer，没有参数梯度）。
接缝传给算子的 `F` 是转置好的 `_from_grid_t`（`grid_net.py:753` 的 register_buffer），两个投影表
在 kernel 里都按 grid 点行主序读。

n 是节点，不是边。`message_node_grid_product` 的调用点 `so2.py:1817` 在注意力归约之后，`out`
已经是 `(N, D, C_wide)`；FFN 的两处也在节点张量上。trace 里 to_grid einsum 的 batch 维是 3000，
旧版把 n 写成 181838 条边，按 trace 改正。

三处调用同一个表达式，共用一个接缝入口 `pair_grid`。left、right 从哪里来：三个实例的张量都源自
同一条节点特征流：嵌入给出 `(N,16,1,64)` 的 packed SO(3) 系数（D=16 是 `(lmax+1)²`，l=0 到 3；
K=3 个 Wigner-D 帧），经三个 block 的 conv 与 FFN 逐级精化，最后由 output_ffn 交出 l=0 给
fitting。每个实例的 left/right 是这条流上不同位置的两次取样：

| 实例 | left | right | 乘积的语义 |
| --- | --- | --- | --- |
| `message_node_grid_product` ×3 | 注意力归约后的节点消息：`forward_attention` 输出 `out`（(N,16,1,64)）→ FrameExpand → (N,16,1,192) | 本 block 的残差流节点特征 `x`（pre_focus_mix 之后，(N,16,1,64)）→ FrameExpand | 邻居聚合的消息 × 节点自身：无参二次耦合，`out = out + product` |
| `ffns[0].act`（GridBranch）×3 | `so3_linear_1` 把 C=64 升到 2·K·192=1152，chunk 的前半 (N,16,1,576) → left_proj（per-degree 192→192） | 同一条的后半 → right_proj | 自分支二次非线性：同一向量的两个可学分支在网格上相乘，替代 gated activation |
| `output_ffn.act`（GridMLP）×1 | `so3_linear_1` 前半 (…,576) → 自拼接 (…,1152) → left_proj（per-frame 384→384） | 后半 → right_proj | 可学二次特征：两条 MLP 支路在网格上做多项式积；本 checkpoint 推理只取 l=0，走解析 scalar 路径 |

为什么乘在网格上：left/right 是 SO(3) 系数域张量，两个系数场的乘积在球面上是逐点乘
（O(G·P·C)），在系数域则是一次 CG 耦合。把两边投到 152 个网格点、逐点乘、投回来，就是用 O(G)
的换基替代 CG 求积。这是这段存在的原因，也是 T、F 能做成常数矩阵的原因。FFN 子块内部没有
残差（`ffn.py:279` 是 `so3_linear_2(act(so3_linear_1(x)))`），残差在 block 的 unit 级加回。

GridBranch 在 `n_branches == 1` 时也走 `pair_grid`（`grid_net.py:492` 的判定，本 checkpoint 的
router einsum 轴就是 1），GridMLP 在自身两个通道投影之后走。接缝写一处，六个全量实例全部命中。

### 3.2 尺寸与字节

本 checkpoint（`dpa4-air.txt`：`lmax=3, mmax=1, channels=64`）的具体尺寸：

| 符号 | 含义 | 本 checkpoint 取值 | 怎么来的 |
| --- | --- | ---: | --- |
| N | 节点数，即 `n` | 3000 | trace 里 to_grid einsum 的 batch 维 |
| P | 系数槽数，`coeff_dim · n_frames` | 48 | `3·(lmax+1)² = 3·16` |
| coeff_dim | packed SO(3) 系数维度 | 16 | `(lmax+1)²` |
| n_frames | 帧数，frame_set `[0,-1,+1]` | 3 | `kmax=1` 决定 |
| C | 进接缝的通道宽 | 64 或 192 | message node 64；GridBranch 192，router einsum 与 `so3_linear_1` 的 1152 输出都指向 `C_h=192` |
| G | grid 点数 | 152 | Lebedev 9 精度 38 点 × gamma 采样 4 |
| F | focus 维 | 1 | trace 的 `(N,D,F,K,C)` 视图里 n_focus 轴是 1 |

`G = 152` 的推导在 `deepmd/dpmodel/descriptor/dpa4_nn/projection.py`：`required_precision = 3·lmax = 9`
命中 `LEBEDEV_PRECISION_TO_NPOINTS[9] = 38`，`n_gamma = 3·kmax + 1 = 4`，两者相乘。

张量与每步字节（fp32，F=1）：

| 张量 | shape | message node（×3） | GridBranch（×3） |
| --- | --- | ---: | ---: |
| left, right | `(N, P, C)` | 36.9 MB 每个 | 110.6 MB 每个 |
| lg, rg（只有 eager 物化） | `(N, G, C)` | 116.7 MB 每个 | 350.1 MB 每个 |
| 逐点乘积（只有 eager 物化） | `(N, G, C)` | 116.7 MB | 350.1 MB |
| out | `(N, P, C)` | 36.9 MB | 110.6 MB |
| T, F_t | `(G, P)`，29 KB 每个 | 常数 | 常数 |

eager 每步在 grid 路径上写约 5.7 GB、读约 3.3 GB，合计 9 GB 上下：message 每实例写 lg、rg、
乘积三份 116.7 MB，branch 每实例写四份 350.1 MB（多出的一份是 `n_branches=1` 时 router einsum
对乘积的复制），einsum 的布局 copy 另算。融合后每步只读写操作数与输出，约 1.3 GB。
计算量不变：每 `(n,c)` 约 `6·G·P` flop，全步约 10^11 FLOP，收益全部来自少搬的字节。

`deepmd/pt_expt/kernels/cuda/dpa4/grid_pair.py` 的注释写 39 倍，`grid_pair.cu` 写 6 到 10 倍，
两个口径对不上。按本 checkpoint 的 `(152, 48)` 算是 3.2 倍，计划只用这个数。

### 3.3 算子接口

```cpp
// kernels/grid_pair/grid_pair.cpp，第二个入口迟一版
torch::Tensor grid_pair(Tensor left, Tensor right, Tensor to_grid, Tensor from_grid_t);
std::tuple<Tensor, Tensor> grid_pair_backward(Tensor grad_out, Tensor left, Tensor right,
                                              Tensor to_grid, Tensor from_grid_t);
```

| 量 | 约束 | 本 checkpoint |
| --- | --- | --- |
| left, right | `(N, P, C)`，fp32，连续，同 shape | P=48；C=64 或 192 |
| to_grid, from_grid_t | `(G, P)`，fp32，连续 | 都是 152×48，转置 buffer 上游已备好 |
| out | `(N, P, C)` | 同 left |
| G, C | 运行期参数，`C % 32 == 0` | 152；64 / 192 |
| P | 模板参数 | 48 |

输入从 `(N, D, 1, K·C)` 来：张量连续时把 `(D, K)` 合并成 p 就是 `(N, P, C)`，reshape 免费；
`fndc` 布局先过 `_to_ndfc` 的 permute，那份 copy 在系数侧，量级小。判定上游已经写好：
`_pair_grid`（`grid_net.py:1034`）检查 fp32 projector、`c_wide % 32`、两操作数同 shape、非训练、
`F == 1`、`_grid_pair_fn` 非空，算子侧只补 `P in SUPPORTED_SLOTS` 一档。

P=48 的编译期常量（照上游 `group_for` / `block_rows` 推）：

| 常量 | forward | backward |
| --- | --- | --- |
| GROUP（lane 分片） | 1，3 数组 × 48 = 144 ≤ 150 | 2，5 数组、slice 24，5×24 = 120 ≤ 150 |
| CPW（每 warp 通道数） | 32 | 16 |
| SL（每 lane 系数数） | 48 | 24 |
| GB（每趟 LDS 行数） | 64 行，64×384 B = 24 KB 整 | 64 行 |

wave 宽度：上游按 warp32 写（`kWarp = 32`、`__shfl_xor_sync`），DCU 的 wavefront 是 64
（warpSize=64）。核直接用硬件 warp 拥有一个 (node, channel block)：lane = 通道，GROUP=1 下每
lane 三组 48 个系数，前向没有任何 shuffle，正确性与 wave 宽度无关。channel block 允许超出
c_wide（接缝只承诺 32 的倍数），超出的 lane 不读不算不写。backward 的 GROUP=2 把每 lane 系数
砍到 24，唯一的规约步长是 32，在 wave64 里就是一条普通的全波 shuffle。`__syncthreads()` 按
128 线程改成 256 线程、一个 block 四个 warp，正好占满一个 CU 的四个 SIMD，一份 24 KB LDS；
LDS 允许 2 块/CU，第二块把四个 SIMD 再填一遍。

### 3.4 片上账

寄存器（每个 lane，forward）：

| 数组 | 元素 | 说明 |
| --- | ---: | --- |
| left | SL = 48 float | 该 lane 负责的那一个通道 |
| right | SL = 48 float | |
| acc | SL = 48 float | 输出累加 |
| 合计 | 144 float/lane | `kRegisterBudget = 150` 之内 |

backward 是 5 个数组（left、right、grad_out、g_left、g_right），GROUP=2 切半后 5×24 = 120，
同样在预算内。LDS 每块 24 KB，放 T 与 F 各 64 行，152 行分 64+64+24 三趟。

结论：能在片上做完。grid 轴不落 HBM，每个 `(node, channel block)` 对读一次操作数、写一次输出，
lg、rg、乘积全在寄存器与 shuffle 里。并行度：N=3000，一个 warp（64 通道）管一个 channel
block，message node 每实例 3000 个 warp（C=64 一块），GridBranch 每实例 9000 个（C=192 三块），
按 4 warp 一块是 750 到 2250 块，填充足够。

### 3.5 是不是 GEMM 类

是。核心是两次 `(G×P) @ (P×C)` 收缩夹一次逐点乘，grid 轴充当序列轴，结构与 flash attention 相同。
按 DUMMA 看，单节点前向是 `M=G=152, N=C, K=P=48` 的两个 GEMM，K 只有 6 个 k8。

第一版不走 DUMMA：P=48 太窄，中间量又不落 HBM，收益主要在访存，FFMA 版先把结构跑对
（上游 CUDA 版也是寄存器驻留的 FFMA 走法）。第二版再把投影换 m16n16k8，量一次再决定。

### 3.6 上游现状与接缝

| 来源 | 位置 | DCU 可用性 |
| --- | --- | --- |
| 上游 native inference | `source/op/pt/dpa4/grid_pair.cu`，`P ∈ {9,12,27,48,75,108,147}` 七档 | 否，native 只在 CUDA toolkit 下构建 |
| 上游 Triton training | `deepmd/pt_expt/kernels/triton/sezm/grid_pair.py`，`P ≥ 75` 才绑，含一阶与二阶 | 否，本机 LLVM 17 编不了 Triton 3.5 的 IR |
| 本仓库 | 无 | 要自己写 |

接缝上游已经留好。推理时 `SO3GridNet._forward` 把 `self._pair_grid` 作为 `pair_grid` 传进
grid_op（三个 op 的用法见 3.1），`_pair_grid` 的推理分支调 `self._grid_pair_fn`。绑定点在
`BaseGridNet.__init__`（`grid_net.py:716-731`，条件是 `cuda_infer_level() >= 1`、`op_available()`、
slots 命中、fp32 projector）；pt_expt 侧等价入口是 `_bind_grid_pair`。

我们的接法：不改 deepmd 源码。`model/fused_deepmd.deepmd_patch` 在加载后的模型上找 SO3GridNet
实例（duck-type：有 `_pair_grid`、`_grid_pair_fn`、projector buffer 与 `op_type`），把
`_grid_pair_fn` 设成 `kernels.grid_pair` 的 shim；stock `_pair_grid` 保留它自己的全部门槛与
reshape，绑定的 callable 在 shim 拒绝时落回稠密 einsum 组合，绑上之后不可能变成崩溃。每个实例的
绑定条件：`op_type != "mlp"`（`forward_scalar` 在 `_grid_pair_fn` 非空时会切到全量 grid 路径，
output_ffn.act 在本 checkpoint 走解析 scalar 路径，先不惊动它）、P=48、fp32 projector；
`uninstall` 把 `_grid_pair_fn` 恢复成 None。

口径修正：`SUPPORTED_SLOTS` 在上游是 `{9,12,27,48,75,108,147}` 七个值
（`DPA4_GRID_FOR_EACH_P`）；v1 只编 48，shim 的 `SUPPORTED_SLOTS` 就是 `{48}`。

### 3.7 开发步骤与工期

| 步 | 产物 | 天数 |
| --- | --- | ---: |
| 1 | 读 `grid_pair.cu` 与 `projection.py`，P=48 固定成模板参数，G、C 走运行期 | 0.5 |
| 2 | `python/reference/grid_pair.py` 参考实现 + `tests/python` 主机契约测试（对 einsum 稠密组合） | 0.5 |
| 3 | `kernels/grid_pair/grid_pair.cpp` forward：warp 管一个 (node, channel 块)，LDS 24 KB 分 3 趟走 grid | 2 |
| 4 | binding（`grid_pair_bind`）+ DCU 精度测试，对 torch 稠密组合 rtol 1e-5，g 递增累加 | 1 |
| 5 | 接缝：`fused_deepmd` 绑 `_grid_pair_fn`，六个实例命中，`--fused grid_pair` A/B | 1 |
| 6 | backward：`g_left`、`g_right` 与上游梯度共享同一次 walk，GROUP=2 | 2 |

forward 到接缝 5 天，加 backward 7 天。一周做 forward 加接缝是可行的，前提是第 4 天就在 DCU 上
跑通第一个形状，不能等 kernel 全写完再上机。

风险项：

`P` 七档里 v1 只编 48，其余在 shim 里返回 None，接缝自然落回稠密组合。
`C` 是运行期量（64、192，output_ffn 将来放开还有 384），kernel 按 32 的倍数循环，不按 C 重编。
二阶（力损失的曲率）是另一套 kernel，本周不做，训练图先用稠密组合兜底。
数值按 IEEE fp32、g 递增顺序累加，与上游 CUDA 版一致，主机契约测试按同一顺序对齐。

### 3.8 三种 grid_op 的不同点与各位置的加速空间

三个 grid_op 的实现差异（决定它们各自的优化点）：

| | GridProduct | GridBranch | GridMLP |
| --- | --- | --- | --- |
| 参数 | 无 | left_proj / right_proj / router / out_proj | left_proj / right_proj / out_proj（self 模式输入是 2C） |
| 进接缝前 | 无投影，FrameExpand 备料 | 各过一次 per-degree C_h→Nb·C_h | 自拼接后各过一次 2C→2C 的 MLP |
| 进接缝宽度 | 64 | 192 | 384 |
| router | 无 | softmax，Nb=1 恒为 1，融合路径直接跳过 | 无 |
| 出接缝后 | FrameContract + scalar 门 | out_proj + scalar 门 | out_proj + scalar 门（或解析 scalar） |
| 本 checkpoint 路径 | pair_grid 融合 | pair_grid 融合 | 解析 scalar，不碰网格 |
| 优化点 | 接缝已做；residual 进 epilogue；两次 FrameExpand 并 batch | 接缝已做；三个 per-degree 投影接 blockdiag_gemm | 不绑接缝；per-degree 384×384 MLP 接 blockdiag |

接缝只替掉「投到网格 → 逐点乘 → 投回」这一段，三个位置的差别在接缝外面还包着什么。每实例
计算量按 N=3000 生产尺寸算：接缝是 `6·G·P` 每 (n,c)，通道投影是 `2·N·D·K·C_in·C_out`。

| 实例 | mode | 接缝外的包覆 | 接缝宽度 | 接缝 GF | 接缝外 GF | 融合收益 | 还能加速什么 |
| --- | --- | --- | ---: | ---: | ---: | --- | --- |
| message ×3 | cross | FrameExpand ×2 + FrameContract + scalar 路径 | 64 | 8.4 | 3.5 | 少物化 350 MB 写读 | expand/contract 是 3 次 launch 的小 GEMM；调用点的 `out = out + …` 可折成算子的加法项，省一次 74 MB 往返 |
| GridBranch ×3 | self | left/right/out_proj，各 10.6 | 192 | 25.2 | 31.9 | 少物化 1.4 GB 写读，六个实例里最大 | 三次投影都是 per-degree 192×192 GEMM，正是 blockdiag_gemm（C7b 已建未接）的形状 |
| GridMLP ×1 | self + forward_scalar | left/right 通道 MLP 各 42.5、out_proj 21.2 | (384) | 50.4 | 106 | 不绑：解析 scalar 路径连网格都不碰，绑上净增 50 GF 与网格流量 | 钱在两次 384×384 的 per-degree MLP，同属 blockdiag 形状 |

按位置三条结论：

1. message node：接缝是主要收益，接缝外只剩小钱；residual 折进 epilogue 和合并两次
   FrameExpand 都排后。
2. GridBranch：接缝之外，投影占它一半的计算。blockdiag_gemm 按存储原样吃 per-degree 权重，
   FFN 的三个投影就是它的形状，也是 C7b 在 FFN 侧的第一次真实用武之地。
3. GridMLP：维持 `op_type == "mlp"` 不绑。绑了接缝，`forward_scalar` 会从解析 scalar 路径切到
   全量 grid 路径，计算翻倍还添网格流量；它要加速，动的是通道 MLP。

接缝本身的账不变：六个全量实例合计 100 GF 接缝计算，融合后 1.33 GB 流量对 eager 约 9 GB。

## 4. conv 与 grid_net 的调用图

模型是 DPA4-Air-OMol25-100M（`dpa4-air.txt`），`lmax=3, mmax=1, channels=64, n_blocks=3`，
118 种元素，生产尺寸 E = 181838 条边、3000 原子。行号取自 `/…/bysj/deepmd-kit` 的
`deepmd/pt/model/descriptor/sezm_nn/`，耗时取自 `dpa4_inference_trace.json`（单步窗口 1291.8 ms），
按源码行聚合区间覆盖。父区间包含子区间，同一个函数在多个调用点各算一次，这些数不能相加。

### 4.1 谁调谁

```
SeZMInteractionBlock._run_so2_unit_impl        block.py:810
└── SO2Convolution.forward                     so2.py:1778          50.6 ms
    ├── forward_attention     （注意力路径）    so2.py:1876          37.8 ms
    │   ├── so2_message（逐边 SO(2) 混合栈，调用点 2012）   so2.py:2402   24.5 ms
    │   │   ├── edge_message（gather + 局部旋转 + radial mixer，调用点 2084） so2.py:2303
    │   │   └── _so2_mixing_layers（norm → 线性 → 门控 → 残差） so2.py:2571   19.5 ms
    │   ├── attention_qk                                     so2.py:2141    2.9 ms
    │   ├── attention_weights （分段门控 softmax）            so2.py:2160   10.0 ms
    │   ├── forward_attention_dense（加权 + dst 归约）        so2.py:2049   37.6 ms
    │   └── attention_head_gate                              so2.py:2259    2.0 ms
    ├── message_node_grid_product（grid_net，GridProduct）    so2.py:1817
    └── _so2_rotate_back    （逆旋转）                       so2.py:2709    0.8 ms
```

旧树把 `edge_message`、`so2_message`、`message_node_grid_product` 的嵌套写错了：`so2_message`
在 `forward_attention` 里调用（`so2.py:2012`），`edge_message` 在 `so2_message` 里调用
（`so2.py:2084`），`message_node_grid_product` 是 `SO2Convolution.forward` 的第 3 步
（`so2.py:1817`），与 aggregate 平级。

```
SO3GridNet.forward                            grid_net.py:805      21.8 ms
└── _forward                                  grid_net.py:845      24.4 ms
    ├── FrameExpand.forward                   grid_net.py:622       1.8 ms
    ├── _to_grid                              grid_net.py:1100      4.0 ms
    ├── _project_pair                         grid_net.py:165       4.0 ms
    ├── GridProduct / GridBranch / GridMLP.forward         3.3 / 8.9 / 1.4 ms
    ├── _from_grid                            grid_net.py:1115      2.1 ms
    └── FrameContract.forward                 grid_net.py:560       0.9 ms
```

descriptor 整体 99.1 ms，其中 SO(2) 相关 51.9 ms、grid_net 24.4 ms。fitting net 1.8 ms。

### 4.2 模块树里挂在哪

```
descriptor: DescrptSeZM
  3 × SeZMInteractionBlock
    post_so2_norm: EquivariantRMSNorm
    so2_conv: SO2Convolution
      so2_linears     4 × SO2Linear，每个 weight_m 192×384
      so2_inter_norms 4 × Identity（本 checkpoint 全部关掉）
      non_linearities 3 × GatedActivation + 1 × Identity
      attn_qk_norm / attn_q_proj / attn_k_proj / attn_output_gate_norm
      radial_degree_mixer: DynamicRadialDegreeMixer
      message_node_grid_product: SO3GridNet(grid_op=GridProduct)
      pre_focus_mix / post_focus_mix: SO3Linear
    ffns[0]: EquivariantFFN(so3_linear_1, act=SO3GridNet(grid_op=GridBranch), so3_linear_2)
      （单分支，C_h=192）
  output_ffn: EquivariantFFN(so3_linear_1, act=SO3GridNet(grid_op=GridMLP), so3_linear_2)
      （推理 trace 走 forward_scalar 的解析 scalar 路径，不出网格）
  fitting_net: SeZMEnergyFittingNet(GLUFittingNet)
```

grid_net 一共 7 个 `SO3GridNet` 实例：3 个 block 各一个 `GridProduct` 和一个 `GridBranch`，再加顶层一个 `GridMLP`。
三处都用同一个 `SO3GridProjector`（`lmax=3, kmax=1`），所以 P、G 相同，只差 `grid_op` 与进网格的通道宽。

### 4.3 conv 每一步做什么

| 步 | 位置 | 操作 | shape | trace |
| --- | --- | --- | --- | ---: |
| 输入 | `block.py:808` | 取相关分量后 reshape | `(N, 16, 64)` | |
| 逐边展开 | `edge_message` `so2.py:2303` | `x[src]` gather，乘 `D_to_m` 转到局部坐标系，radial 度数混合 | `(N,16,64)` → `(E,10,64)` | 24.5 ms |
| 混合栈 | `_so2_mixing_layers` `so2.py:2571` | 3 层，每层 norm → `SO2Linear` → `GatedActivation` → 残差；第 4 层是 identity | `(F, E, 10, 64)` | 19.5 ms |
| 块对角乘 | `SO2Linear.forward` `so2.py:401` | 压成 `(F, E, in_dim)`，`_block_diagonal_matmul`（548）按 \|m\| 分块套 `weight_m` | 权重 `192×384` | 10.6 ms |
| 门控 | `GatedActivation.forward` `activation.py:213` | `sigmoid(gate)` reshape 到 `(F,N,3,64)`，`index_select` 展开到 9 行，再 `x[1:] * gates` | gate `(F,N,9,64)` | 7.4 ms |
| 残差 | `so2.py:2653-2666` | `residual + scale * x`，`scale` 是 LayerScale | 同 `(F,E,10,64)` | 含在混合栈那一行 |
| 网格积 | `message_node_grid_product` | 把归约后的节点特征投到网格、逐点乘、投回 | 见 3.1 | 24.4 ms |
| 注意力 logits | `attention_qk` `so2.py:2141` | `(q·k).sum(-1)` | `(E, 1)` 每通道 | 2.9 ms |
| 门控 softmax | `attention_weights` `so2.py:2160` | 段 max、段和、`exp`、`2·ln env` 折进 logit | `(E, 64)` | 10.0 ms |
| 加权与归约 | `forward_attention_dense` `so2.py:2049` | `weighted_value` 按 dst 归约，`inv_sqrt_deg` 缩放 | `(E,R)` → `(N,R)` | 37.6 ms |
| 输出门 | `attention_head_gate` `so2.py:2259` | 逐通道 gate | `(N, 64)` | 2.0 ms |
| 逆旋转 | `_so2_rotate_back` `so2.py:2709` | 局部坐标系转回全局 | `(E,10,64)` → `(E,16,64)` | 0.8 ms |

几个尺寸的来源：

`lmax=3, mmax=1` 时每边的 SO(2) 行数是 10：`l=0` 一行，`l=1,2,3` 各三行（`m=-1,0,+1`）。乘 `C=64` 就是 `ROW=640`。
`SO2Linear` 的 `weight_m` 是 `(192, 384)`：输入 3 个 `l` × 64 = 192，输出 2×3 个 `(l, sign)` × 64 = 384。
`_build_so2_weight`（`so2.py:505`）把它拆成 `w_u` 与 `w_v`，拼出 2×2 的负正耦合块；
`m=0` 那块是单独的 `weight_m0`（4×64 → 4×64）。
`GatedActivation` 的 gate 从 3 个 `l` 展开到 9 行，加上 `l=0` 那一直通行，正好是 10 行。

`so2_inter_norms` 在这份 checkpoint 里是 `Identity`，真正跑 `EquivariantRMSNorm` 的是 block 级的
`post_so2_norm`（`norm.py:244` 的 `forward`，7.8 ms），第 1 节的第二处候选就是它。

### 4.4 grid_net 的三种 grid_op 与内部链路

三个 `grid_op` 的差别只在内层：

| 实例 | 位置 | `grid_op` | 内层做什么 |
| --- | --- | --- | --- |
| `message_node_grid_product` | 每个 block 的 `so2_conv` 内 | `GridProduct` | 两个操作数各投到网格，逐点相乘，投回 |
| `ffns[0].act` | 每个 block 的 `EquivariantFFN` | `GridBranch` | 左边过 `left_proj`、右边过 `right_proj`，`router` 出一个 softmax 权重取单支，再相乘，`out_proj` 回来 |
| `output_ffn.act` | descriptor 顶层 | `GridMLP` | `left_proj`、`right_proj` 各是一次通道 MLP，相乘后 `out_proj` |

内部链路（以 `GridProduct` 为例）：

| 步 | 位置 | 操作 | shape | trace |
| --- | --- | --- | --- | ---: |
| 帧展开 | `FrameExpand.forward` `grid_net.py:622` | `(N,D,F,C)` 乘 frame 权重 | `(N,16,1,64)` → `(N,16,1,192)` | 1.8 ms |
| 配对 | `_prepare_pair` `grid_net.py:892` | cross 模式把 query、context 各自帧展开后作 left、right | | 3.4 ms |
| 投影 | `_project_pair` `165` → `_to_grid` `1100` | `(G,P)@(P,N·F·C)`，left、right 各一次 | → `(N,152,1,64)` | 4.0 + 4.0 ms |
| 网格积 | `GridProduct.forward` `grid_net.py:184` | 逐点相乘 | `(N,152,1,64)` | 3.3 ms |
| 反投影 | `_from_grid` `1115` | `(P,G)@(G,N·F·C)` | → `(N,16,1,192)` | 2.1 ms |
| 帧收缩 | `_contract_frames` `936`、`FrameContract.forward` `560` | | → `(N,16,1,64)` | 1.0 + 0.9 ms |

尺寸与字节数见 3.2。三个实例共用同一个 projector，所以 P 与 G 相同，只差 `grid_op` 与通道宽。
表中 shape 以 message node（C=64）为例；GridBranch 的同一步是 192 通道。

`GridBranch` 的 8.9 ms 比 `GridProduct` 的 3.3 ms 贵，主要因为通道宽是 192，是 message node 64
的三倍，网格场张量也是它的 3 倍；`n_branches=1` 时 router einsum 还要再写一份网格场。
`GridMLP` 只有 1.4 ms，因为它在本 checkpoint 的推理里走 `forward_scalar` 的解析 scalar 路径
（`grid_net.py:841` 的判定），不接触网格。

### 4.5 与 kernels 的对应

| 上游步骤 | 我们的算子 | 状态 |
| --- | --- | --- |
| `SO2Linear` 块对角乘（`so2.py:401`） | `blockdiag_gemm` | 算子完成（C7b），未接 |
| `GatedActivation` 的 gate 展开与乘（`activation.py:294`） | `slot_pack_scale` | 已接，53.4 ms / 4.4% |
| 门控分段 softmax（`so2.py:2160`） | `segment_softmax` | 已接，算子里 9.09×，L4 约等于 0 |
| 加权与 dst 归约（`so2.py:2049`） | `segment_sum` | 已接，11.4 ms / 0.9% |
| 残差与缩放（`so2.py:2653`） | `edge_combine` | 算子完成，候选接缝 |
| block 级 `post_so2_norm`（`norm.py:244`） | `edge_combine` | 算子完成，候选接缝 |
| grid pair（`_pair_grid` 接缝） | `grid_pair` | forward 已落，L1 精度 DCU 全绿（2026-11-30，含掩码与逐位稳定）；待 composition 重跑与 L4 A/B |
| 力与维里装配（`transform_output.py:450`） | `force_assembly` | 已接，5.53× |
| 初嵌入散射（`embedding.py:327`） | `gie_zonal_scatter` | 算子完成，无 dispatcher |
| `GridBranch` 的 router、`GridMLP` 的三层通道线性 | 无 | 未做 |

注意 `monomial_runs`（C7a）不在这张图里：它替的是 Wigner 旋转前的单项式基，属于 `wigner_calc` 那段，
不属于 conv 主体，本 trace 里也没有单独的时间行。

### 4.6 复现这些数字

trace 是同一次运行导出的，按源码行聚合的脚本很短：

```python
import json, collections, re
d = json.load(open("dpa4_inference_trace.json"))
ev = [e for e in d["traceEvents"] if e.get("ph") == "X" and "dur" in e]
per = collections.defaultdict(list)
for e in ev:
    m = re.match(r".*so2\.py\((\d+)\): (\w+)", str(e.get("name", "")))
    if m:
        per[m.groups()].append((float(e["ts"]), float(e["ts"]) + float(e["dur"])))
for key, spans in per.items():
    spans.sort()
    merged = []
    for a, b in spans:
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    print(key, round(sum(b - a for a, b in merged) / 1000, 2), "ms")
```

区间要先合并再求和，否则嵌套的父子区间会重复计数。

模块树来自 `dpa4-air.txt`（`/tmp/dpa4_model.txt` 的拷贝），用 `torch.load` 之后
`print(model)` 就能重新生成。

## 5. 一页结论

| 项 | grid_net pair | edge_combine |
| --- | --- | --- |
| 计算类型 | 两个投影收缩夹一个逐点乘 | 项表驱动的逐元素 FMAD |
| 是否 GEMM 类 | 是，`(G×P)@(P×C)` 两次，grid 轴即 flash attention 的序列轴 | 否，没有收缩轴 |
| 能否片上做完 | 能。节点粒度驻留寄存器，grid 轴按行分块过 LDS | 能。单边 4 KB 级别，一趟流式，不需要 LDS 分块 |
| 算子现状 | 本仓库没有；上游 CUDA 与 Triton 两版在 DCU 上都不可用 | 已完成，DCU 精度/延迟/算子级 e2e 都有 |
| 剩余工作量 | forward 5 天，加 backward 7 天 | 接缝 2.5 到 3 天 |
| 一周能否做完 | forward 加接缝能；forward 加 backward 很紧 | 能，且建议先做 |
| 要省的资源 | 网格场的物化：eager 每步写读约 9 GB，融合后 1.3 GB | pass 数（k 趟合 1 趟） |

## 6. 排期

先做 edge_combine，它的算子已经完成，第 3 天就能拿到端到端数字。grid_net 排在其后。

| 天 | 工作 | 产出 |
| --- | --- | --- |
| 1 | edge_combine 接缝定位 | 命中的 Python 行，每条链的长度 |
| 2 | edge_combine 接线与回退条件 | 分支合进模型，默认关闭 |
| 3 | parity 与端到端 A/B | 第一个 L4 数字，决定这条路继续还是停在算子级 |
| 4 | grid_net 读上游，定 shape | P=48 固定成模板参数，G、C 走运行期 |
| 5 | grid_net 参考实现与主机契约测试 | L0 通过 |
| 6 | grid_net forward kernel | 单个形状跑通 |
| 7 | 缓冲 | DCU 数值调试通常吃满 |
| 8 | binding、精度测试、接缝 | L1 与 L3 |

按 5 个工作日算，第 3 天 edge_combine 到 L4，第 5 天 grid_net 到参考实现。两周可以让 grid_net 的
forward 接缝也落地。

## 7. 前置条件

构建要能跑。上一轮 `setup.py` 卡在 `tileable` 重定义，已经修掉，但还没在 DCU 上重新编过，
这是所有排期的第 0 天。

验证梯子沿用 `operators.md` 的五级（L0 主机契约、L1 精度、L2 延迟、L3 接缝 parity、L4 端到端）。

需要的输入：DPA4-Air checkpoint，`dpa4_inference_trace.json`（181838 边、3000 原子），
以及上游 `deepmd-kit` checkout（`/…/bysj/deepmd-kit`，行号以它为准）。

DCU 上没有 `torch.ops.deepmd.*`，上游 native 融合一个都用不上，所以两个算子都要在本仓库里写。

## 8. 目标如果只是端到端提速

两个算子加起来，端到端大概在 −20 到 −50 ms（1.02 到 1.04 倍）。真正的大头是
`execution-model.md` 里的 G2 槽位段，580.0 ms / 47.6%，对应 C7 那条线。两条接缝打通之后，
G2 可以照抄这里的算子骨架、测试和接缝写法。

## 9. dense gemm 的优化

本节的实测矩阵、资源账与剩余优化点的完整版整理在 `docs/gemm.md`，随 DCU 实测更新。

对象是 `kernels/gemm/gemm.cpp` 的稠密 `d = a @ b + c`：tile 128×64×8（DUMMA m16n16k8，
fp32 没有 k16 fragment），512 线程 = 8 wave × 每波 16 行 × 4 个 16 列组，寄存器双缓冲
stage，`c` 直接从 HBM 进累加器，满 tile 直接 `store_matrix` 落 HBM、edge tile 走 16 行
strip。这一节只排 kernel 侧的改法；计时的口径（三引擎与 rocBLAS 同形状）与计数器命令
沿用 `dmk-profiling.md` 的「定位 dense GEMM 的瓶颈」一节，不重复抄。

### 9.1 现状的三个数

| 资源 | 数值 | 怎么来的 |
| --- | --- | --- |
| LDS | 20.25 KB/block | `(2·128·12 + 2·8·68 + 16·64)·4`，pad=4、C 用 16 行 strip |
| 寄存器 | 实测 57/lane | 构成与估计一致：累加器 4 fragment × 2 份 × 4 float/lane = 32，A/B fragment 10，staging 2 个 float4 = 8，其余是地址与循环 |
| 计算强度 | 21.3 flop/B | 每 k8 块从 HBM 拿 6 KB（A 4 KB + B 2 KB），做 131072 flop |

对照点：rocBLAS 在这张卡上 2048³ 实测 13.7 TFLOP/s。本核的基线与判读在 9.4 节。

### 9.2 聚焦 DPA4 典型形状

2048³ 只当效率量尺。模型的 gemm 族在 trace 里是 344.1 ms / 28.2%（289 次 mm/bmm，合计
2.78 TFLOP，族均值 8.08 TF）；族均值推到 13 TF 一档，每步省约 130 ms，是本节所有杠杆里
最大的一笔可兑现收益。但族均值混着小形状与 batched 调用，逐形状归因用 profile 脚本的
`--bmm-attribution`（`tests/deepmd/profile/test_dpa4_inference_profile.py dpa4
--bmm-attribution`），可兑现份额以归因为准。

族里的 2-D 稠密成员（trace einsum 实测，`tools/compare_gemm.py --preset dpa4` 一条命令）：

| 形状 (M×N×K) | 出处 | 单次 flop |
| --- | --- | ---: |
| 144000×384×384 | 槽位系数行 × 通道混合 | 42.5 G |
| 144000×192×192 | 另一组槽位系数行 | 10.6 G |
| 3000×192×384 | 节点级通道混合 | 0.88 G |
| 3000×64×576 | 节点级升宽 | 0.22 G |

要点三条：

1. 144000 行族是主体（单次 42.5 G）：AI=64 flop/B，compute-bound，TFLOP/s 就是口径；
   M/128、N/64、K/8 全整除，满 tile；N=384 即 6 个 x 块，B 片（98 KB）被 1125 个 y 块
   重读、A 面板（197 KB）被 6 个 x 块重读，都由 L2 承担：HBM 663 MB 对 3.1 ms 的计算
   下限，不是瓶颈。
2. 3000 行族单次 flop 只有零点几 G，launch 与占用主导，不作为调优对象。
3. per-degree 批量族（[16,3000,1152]@[16,1152,64] 一类）是 batched GEMM，归
   blockdiag_gemm 那条线，不进本节的 dense 形状集。

存储层次逐元素的链（KT=16、WAVES=8，每个 a[m,k] 与 b[k,n] 被读的次数）：

| 元素 | HBM | L2 | SMEM | 寄存器 | mfma |
| --- | ---: | ---: | ---: | ---: | ---: |
| a[m,k] | 1 | 6（x 块数） | 6（每块 stage 一次） | 1（自己的波） | 1 |
| b[k,n] | 1 | 1125（y 块数） | 1125 | 8（波数） | 8 |

A 链全程零放大；B 的 1125× 是 y-grid 固有（L2 扛，B 片合计 588 KB 常驻）、8× 是波切分
固有。注意 A stage 的 SMEM 复用虽然只有 1×，却不等于过路费：SMEM 层还有第二重职责，
把 global 侧的跨步读变成 float4 合并读、并把长延迟解耦成 LDS 短延迟。删掉这层（fragment
直读 global）会把合并读换成按 fragment 形状散布的 global 读，每条装载都吃 global/L2
长延迟，只会更慢（2026-11-30 判定，见 9.4 第 3 条）。

VM 侧的 `64×64×32` 一族一个 block 装下、成本在 launch，同样不作为调优对象。

### 9.3 候选改法

| # | 改法 | 动什么 | 预期 | 代价与风险 |
| --- | --- | --- | --- | --- |
| 1 | `kKT` 8 → 16 / 32（做成模板旋钮） | 屏障数 ÷2 或 ÷4；A 行装载 32 B → 64/128 B，一个事务吃整行 | 长消 barrier 与分批开销 | 先删 `stage_c`（改法 4）再上 KT=16：LDS 28.5 KB，仍 2 块/CU；KT=32 是 53 KB，1 块/CU，默认不取；寄存器 staging 只多 4 到 8 个 |
| 2 | `NT` 64 → 128（宏 tile） | 每 k8 的 HBM 从 6 KB 变 8 KB、flop 翻倍，AI 21.3 → 32.0 flop/B；每 mma 的 LDS 读 640 → 576 B | 算力约束形状的直接收益 | 累加器寄存器 32 → 64，估 110 到 130 regs，occupancy 可能掉到 1 block/CU；必须实测 |
| 3 | `c` 允许 nullptr | 纯乘路径跳过 `c` 的 HBM 读（`fill_fragment(0)` 代替 `du_load_matrix_sync`） | K 小的形状直接省 `M·N·4` 字节读；算力约束的大形状不动时间 | 一行分支，无风险 |
| 4 | per-wave 边界策略 | 行方向落在界内且 stride 对齐的 wave 直接 `store_matrix` 落 HBM；整片越界的 wave 跳过 mma 与 stage | M=64 一类形状省一半 mma；顺手修掉 edge tile fragment 读越界（现在靠 allocator 兜底，是隐患） | epilogue 分支重写，精度测试里的 5 个 partial 形状就是回归集 |
| 5 | L2 raster（block 分组重排） | `blockIdx` 重排成 4×4 组，一组共享 A 面板与 B 面板 | `TCC_HIT` 低时有效；`144000×384×384` 的 grid 是 6×1125，A 面板重读 6 次、B 片重读 1125 次，目前靠 L2 兜 | 十行索引算术；计数器说不缺就不用做 |
| 6 | DTK 的 swizzle 取片变体 | 若 `grep -i swizzle /opt/dtk/include/du_mma.h` 有，替换 pad 方案 | 省下 pad 的几百字节，bank 偏移由 padding 变成 XOR | pad 已经把冲突修掉，这条只在做了 1、2 之后 LDS 重新吃紧时考虑 |
| 7 | wave 形状：每波 16 个累加器（64×64 输出/波，2 warp/块） | 每 mma 的 LDS fragment 读 1.25 → 0.5；每波 16 条独立 mma 链喂矩阵单元 | 直接打内层瓶颈，Tensile 类内核的标配结构 | 寄存器 ~190/lane（8 波形状是 57），occupancy 16 波/CU → 4 波/CU；`DPA4_DENSE_WAVES` 运行时切换，一次构建跑两侧 |

### 9.4 顺序与判读

先把目标说准：eager 模型的稠密 GEMM 本来就走 rocBLAS（`torch.mm`/`torch.bmm`），这个核的战场是
megakernel/DMK 槽位段和 fused addend 形态：对齐 rocBLAS 是让 megakernel 里的 GEMM 不拖后腿，
不是替换 eager 路径。

基线（2026-11-30 实测，KT=8 + stage_c 版本，`tools/compare_gemm.py`，20 次平均；`DPA4_DEBUG_GEMM=1`
读出 regs=57、static_lds=20736 B）：

| 形状 | rocBLAS | dense | 比值 | 说明 |
| --- | --- | --- | --- | --- |
| 512³ | 4.19 TF | 1.55 TF | 0.369× | grid=(4,4)，16 块装不满机器，不为它动手 |
| 1024³ | 8.35 | 4.47 | 0.536× | |
| 2048³ | 13.70 | 8.81 | 0.643× | 已过 0.6 的线，约束改成不回退 |
| 2048×512×2048 | 11.61 | 4.94 | 0.425× | grid=(8,16)=128 块，机器没装满 |
| 144000×384×384 | 15.28 | 7.56 | 0.495× | 模型侧主力形状；rocBLAS 在这族跑得比它自己的 2048³ 还快，我们的差距也最大 |

regs=57 把 occupancy 算实了：每 wave 57×64×4 B = 14.6 KB，CU 寄存器堆按 gfx908 类的 256 KB
算容 16 wave = 2 块（LDS 允许 3 块，寄存器先卡住）。目标移到模型形状：`144000×384×384`
从 0.495× 提到 ≥0.6×（≥9.2 TFLOP/s），2048³ 不回退。512³ 与 2048×512×2048 的差距主要是
block 数装不满机器，dense kernel 不为它们动手。

实测记录（2026-11-30，2048³，`DPA4_DEBUG_GEMM=1`）：

| 配置 | 比值 | regs | LDS | 结论 |
| --- | --- | --- | --- | --- |
| (KT=8, WAVES=8) 基线 | 0.643× | 57 | 20736 B | 记录基线 |
| (KT=16, WAVES=8) | 0.646× | 53 | 29184 B | 噪声：屏障数不是瓶颈 |
| (KT=16, WAVES=2) | 0.383× | 144 | 29184 B | 判负：4 波/CU（每 SIMD 1 波），同步 LDS 装载把 SIMD 打空；LDS 流量占用率本来就只有约 1.3%，等待才是瓶颈 |

模型形状 144000×384×384 的实测（fragment 双缓冲版，单次迭代，20 次均值待 preset 确认）：
0.470×（7.04 TF，6.032 ms），对交错版的 0.495×（7.56 TF）约 -5%，与「等价重构 + 37 个寄存器
开销」的预判一致；占用不变（16 波/CU，4 波/SIMD）。优化主攻见下。

顺序（按这组数重排）：

1. 改法 4：per-wave 边界 + 删 `stage_c`。（已落）
2. 改法 1 的 KT=16。（已落，默认；对 0.643× 是噪声，保留因为屏障减半在别的形状上无害）
3. 改法 7 的 WAVES=2：判负（见上表），默认保持 8，核保留两种形状随时复验。
4. 改法 8（新）：fragment 寄存器双缓冲，mma 突发跑在上一迭代预载的 fragment 上，装载链与
   在飞 mfma 重叠；约 +30 寄存器（53 → 约 83），占用不变。已落，待重测。
5. 改法 2 的 NT=128：视 4 的结果再排。
6. 计数器判读（下次反直觉时先跑再改，本轮已付学费）：`SQ_INSTS_MFMA×4096/duration` 对峰值的
   百分比、`SQ_INSTS_LDS`、`SQ_WAVES`。
7. 终测记回本表；0.85 到 0.95× 是现实目标，1.0× 需要 DirectToLds 级的流水，另立一节。

144000×384×384 的主攻顺序（hipprof 实测：bank conflict 15.67%、ALU 63%、mfma
利用率约一半）：

1. 确认双缓冲的 -5% 是否真实：已确认是噪声（preset 20 次均值 0.491× ≈ 交错版
   0.495×），不回退。
2. WAVES=4 中间点：已实测（preset 全表），浅 K 形状 +20% 到 +86%，深 K 形状 -6%；
   K 深度分派规则已按此实现（waves = k>=384 ? 8 : 4）。
3. fragment 直读 global：判负。SMEM 层有两重职责（数据复用 + 访问质量），直读丢掉
   访问质量这重：合并读变散布读、长延迟换不回来。
4. A stage 转置 + col_major fragment（2026-11-30 解锁）：`du_mma.h` 确认存在
   `DUFragment<matrix_a, 16, 16, 8, float, col_major>` 及对应装载重载。A stage 改
   (KT, MT) 转置布局后，装载的 bank 模式从「16 行 8 个起点、2-way 冲突」变为
   「(k·(MT+pad) + m) mod 32 连续铺满、零冲突」，直击 hipprof 量出的 15.67% 冲突。
   代价：staging 的 A 写入从 float4 连续写变成拆散的转置写。
5. 计数器：hipprof 已就位（`tools/hipprof.py`，指标与判读见 gemm.md 第 6 节）；
   静态指令混合用 `tools/analyze_isa.py`。

改法 4 与 KT 旋钮已落进 `gemm.cpp`：`stage_c` 删掉，edge tile 的 strip 复用第一块 A stage
（LDS 20.25 → 16.25 KB @KT=8）；整段越界的 wave 跳过 c 加载、fragment 装载与 mma，仍参与
staging 与屏障。KT=16（现在是 `GEMM_TILE` 的第三个实参），KT=8 改 define 重编译可回退
A/B。KT=16 的 LDS 是 28.5 KB，按 57 regs 的账仍是 2 块/CU。待重跑五形状记录。

### 9.5 工期

| 步 | 产物 | 天数 |
| --- | --- | ---: |
| 1 | 基线：五形状比值 + regs/LDS 读数 | 0.5 |
| 2 | c 可选 + per-wave 边界，partial 回归过 | 1 |
| 3 | KT/NT 旋钮矩阵，选出并固定一档 | 1.5 |
| 4 | （视计数器）L2 raster 或 swizzle 变体 | 1 |
| 5 | 终测：五形状 + 两个融合轨的形状不回退 | 0.5 |

4 到 5 天，与第 6 节的两个融合轨并行：那边在主机侧接缝，这条全在 kernel 文件里，
互不阻塞。
