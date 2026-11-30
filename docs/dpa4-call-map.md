# DPA4 的 conv 与 grid_net 调用图

模型：DPA4-Air-OMol25-100M（`dpa4-air.txt`），`lmax=3, mmax=1, channels=64, n_blocks=3`，118 种元素。
生产尺寸：E = 181838 边，3000 原子。
行号来自 `/…/bysj/deepmd-kit` 的 `deepmd/pt/model/descriptor/sezm_nn/`，也就是这份 trace 实际跑的路径。
耗时来自 `/…/bysj/dpa4_inference_trace.json`，按源码行聚合区间覆盖，单步窗口 1291.8 ms。

父区间包含子区间，所以下表的时间不能相加。同一个函数出现多行，是不同调用点各算了一次。

## 0. 谁调谁

```
SeZMInteractionBlock._run_so2_unit_impl        block.py:810
└── SO2Convolution.forward                     so2.py:1778          50.6 ms
    ├── edge_message   （gather + 局部旋转 + radial mixer）  so2.py:2303   24.5 ms
    ├── so2_message    （逐边 SO(2) 混合栈）                so2.py:2402   24.5 ms
    │   ├── _so2_mixing_layers  （norm → 线性 → 门控 → 残差）so2.py:2571   19.5 ms
    │   └── message_node_grid_product（grid_net，GridProduct）
    ├── forward_attention     （注意力路径）                 so2.py:1876   37.8 ms
    │   ├── attention_qk                                     so2.py:2141    2.9 ms
    │   ├── attention_weights （分段门控 softmax）            so2.py:2160   10.0 ms
    │   ├── forward_attention_dense（加权 + dst 归约）        so2.py:2049   37.6 ms
    │   └── attention_head_gate                              so2.py:2259    2.0 ms
    └── _so2_rotate_back    （逆旋转）                       so2.py:2709    0.8 ms

SO3GridNet.forward                            grid_net.py:805      21.8 ms
└── _forward                                  grid_net.py:845      24.4 ms
    ├── FrameExpand.forward                   grid_net.py:622       1.8 ms
    ├── _to_grid                              grid_net.py:1100      4.0 ms
    ├── _project_pair                         grid_net.py:165       4.0 ms
    ├── GridProduct / GridBranch / GridMLP.forward         3.3 / 8.9 / 1.4 ms
    ├── _from_grid                            grid_net.py:1115      2.1 ms
    └── FrameContract.forward                 grid_net.py:560       0.6 ms
```

descriptor 整体 99.1 ms，其中 SO(2) 相关 51.9 ms、grid_net 24.4 ms。fitting net 1.8 ms。

## 1. 模块树里各自挂在哪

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
  output_ffn: EquivariantFFN(so3_linear_1, act=SO3GridNet(grid_op=GridMLP), so3_linear_2)
  fitting_net: SeZMEnergyFittingNet(GLUFittingNet)
```

grid_net 一共 7 个 `SO3GridNet` 实例：3 个 block 各一个 `GridProduct` 和一个 `GridBranch`，再加顶层一个 `GridMLP`。
三处都用同一个 `SO3GridProjector`（`lmax=3, kmax=1`），所以 P、G 相同，只有 `grid_op` 不同。

## 2. conv 每一步做什么，shape 是什么

| 步 | 位置 | 操作 | shape | trace |
| --- | --- | --- | --- | ---: |
| 输入 | `block.py:808` | 取相关分量后 reshape | `(N, 16, 64)` | |
| 逐边展开 | `edge_message` `so2.py:2303` | `x[src]` gather，乘 `D_to_m` 转到局部坐标系，radial 度数混合 | `(N,16,64)` → `(E,10,64)` | 24.5 ms |
| 混合栈 | `_so2_mixing_layers` `so2.py:2571` | 3 层，每层 norm → `SO2Linear` → `GatedActivation` → 残差；第 4 层是 identity | `(F, E, 10, 64)` | 19.5 ms |
| 块对角乘 | `SO2Linear.forward` `so2.py:401` | 压成 `(F, E, in_dim)`，`_block_diagonal_matmul`（548）按 \|m\| 分块套 `weight_m` | 权重 `192×384` | 10.6 ms |
| 门控 | `GatedActivation.forward` `activation.py:213` | `sigmoid(gate)` reshape 到 `(F,N,3,64)`，`index_select` 展开到 9 行，再 `x[1:] * gates` | gate `(F,N,9,64)` | 7.4 ms |
| 残差 | `so2.py:2653-2666` | `residual + scale * x`，`scale` 是 LayerScale | 同 `(F,E,10,64)` | 含在上一行 |
| 网格积 | `message_node_grid_product` | 把边消息投到网格、逐点乘、投回 | 见第 3 节 | 24.4 ms |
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
`post_so2_norm`（`norm.py:244` 的 `forward`，7.8 ms）。这一点和 `optimize_plan.md` 里把
`inter_norm` 写成接缝候选的说法要按实际模型对齐：候选应该记成 block 级的 `post_so2_norm`。

## 3. grid_net 的调用与 shape

三个 `grid_op` 的差别只在内层：

| 实例 | 位置 | `grid_op` | 内层做什么 |
| --- | --- | --- | --- |
| `message_node_grid_product` | 每个 block 的 `so2_conv` 内 | `GridProduct` | 两个操作数各投到网格，逐点相乘，投回 |
| `ffns[0].act` | 每个 block 的 `EquivariantFFN` | `GridBranch` | 左边过 `left_proj`、右边过 `right_proj`，`router` 出一个 softmax 权重取单支，再相乘，`out_proj` 回来 |
| `output_ffn.act` | descriptor 顶层 | `GridMLP` | `left_proj`、`right_proj` 各是一次通道 MLP，相乘后 `out_proj` |

内部链路（以 `GridProduct` 为例）：

| 步 | 位置 | 操作 | shape | trace |
| --- | --- | --- | --- | ---: |
| 帧展开 | `FrameExpand.forward` `grid_net.py:622` | `(E,D,F,K·C)` 拆成 `(E,D,F,K,C)` | `(E,16,F,192)` → `(E,16,F,3,64)` | 1.8 ms |
| 配对 | `_prepare_pair` `grid_net.py:892` | 把 left、right 拼成一个操作数，一次投影 | | 3.4 ms |
| 投影 | `_project_pair` `165` → `_to_grid` `1100` | `(G,P)@(P,F·C)` | → `(E,152,F,64)` | 4.0 + 4.0 ms |
| 网格积 | `GridProduct.forward` `grid_net.py:184` | 逐点相乘 | `(E,152,F,64)` | 3.3 ms |
| 反投影 | `_from_grid` `1115` | `(P,G)@(G,F·C)` | → `(E,16,F,3,64)` | 2.1 ms |
| 帧收缩 | `_contract_frames` `936`、`FrameContract.forward` `560` | | → `(E,16,F,192)` | 1.0 + 0.9 ms |

尺寸：`P = coeff_dim × n_frames = 16 × 3 = 48`；`G = 152`（Lebedev 精度 9 的 38 点乘 4 个 gamma 采样）；`C = 64`。
`F`（focus）由调用点决定，实现时从 `coeff.shape[2]` 读。
grid field 每边 `152·64·4 = 38.9 KB`，系数操作数 `48·64·4 = 12.3 KB`，比值 3.2。

`GridBranch` 的 8.9 ms 比 `GridProduct` 的 3.3 ms 贵，因为它多了 `router` 的一次线性与 softmax，且只取单支。
`GridMLP` 只有 1.4 ms，因为它只在 `output_ffn` 里调用一次，而前两者每个 block 各调用一次。

## 4. 和本仓库 kernels 的对应

| 上游步骤 | 我们的算子 | 状态 |
| --- | --- | --- |
| `SO2Linear` 块对角乘（`so2.py:401`） | `blockdiag_gemm` | 算子完成（C7b），未接 |
| `GatedActivation` 的 gate 展开与乘（`activation.py:294`） | `slot_pack_scale` | 已接，53.4 ms / 4.4% |
| 门控分段 softmax（`so2.py:2160`） | `segment_softmax` | 已接，算子里 9.09×，L4 约等于 0 |
| 加权与 dst 归约（`so2.py:2049`） | `segment_sum` | 已接，11.4 ms / 0.9% |
| 残差与缩放（`so2.py:2653`） | `edge_combine` | 算子完成，候选接缝 |
| block 级 `post_so2_norm`（`norm.py:244`） | `edge_combine` | 算子完成，候选接缝 |
| grid pair（`_project_pair`） | 无 | 要新写，见 `optimize_plan.md` 第 3 节 |
| 力与维里装配（`transform_output.py:450`） | `force_assembly` | 已接，5.53× |
| 初嵌入散射（`embedding.py:327`） | `gie_zonal_scatter` | 算子完成，无 dispatcher |
| `GridBranch` 的 router、`GridMLP` 的三层通道线性 | 无 | 未做 |

注意 `monomial_runs`（C7a）不在这张图里：它替的是 Wigner 旋转前的单项式基，属于 `wigner_calc` 那段，
不属于 conv 主体，本 trace 里也没有单独的时间行。

## 5. 怎么复现这些数字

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
