# `SO2Convolution` 的执行顺序

源码：`deepmd/pt/model/descriptor/sezm_nn/so2.py`（`class SO2Convolution`，898 行起，
`forward` 在 1778 行）。本文按 `DPA4-Air-OMol25` 的实际配置给出**真正会执行的顺序**：

```
n_atten_head=1   mixing_layers=4   lmax=3  mmax=1   n_focus=1   n_blocks=3
so2_attn_res=none   layer_scale=False   edge_cartesian=False   node_cartesian=none
message_node_so3=True   grid_branch=[0,0,1]   mlp_bias=False
```

## 顶层：`SO2Convolution.forward`（1778）

| # | 调用 | 形状 | 行 |
| --- | --- | --- | --- |
| 1 | `pre_focus_mix(x[:, :, None, :]).squeeze(2)` | `(N,D,C) → (N,D,C_wide) → (N,D,C)` | 1804 |
| 2 | `forward_attention(x, edge_cache, radial_feat)` | → `(N,D,C_wide)` | 1809 |
| 3 | *可选* `out += message_node_grid_product(out, x)` | 仅 block 2（`grid_branch=[0,0,1]`）| 1816 |
| 4 | *可选* `node_cartesian_tp(out, x)` | **跳过**（`node_cartesian="none"`）| 1823 |
| 5 | `post_focus_mix(out[:, :, None, :]).squeeze(2)` | `(N,D,C_wide) → (N,D,C)` | 1828 |

## 步 2 展开：`forward_attention_dense`（2049）

| # | 调用 | 说明 |
| --- | --- | --- |
| 2.1 | `edge_message(x, cache, radial_feat)` | → `x_message (E,D,C_wide)`，见下文 |
| 2.2 | `attention_weights(x_l0_node)` | 见 2.2 细节 |
| 2.3 | `attention_head_gate(x_l0_node)` | `attn_output_gate_norm` → gate |
| 2.4 | value 投影：`attn_v_proj`（若配置） | `(E, D, F, Cf)` |
| 2.5 | 按 head 加权 + `index_add_` 到目标原子 | `(E,…) → (N,…)` |
| 2.6 | 输出侧 head gate | 乘回 |
| 2.7 | `attn_o_proj`（若配置）→ reshape `(N,D,C)` | 合并 head |

### 2.2 `attention_weights`（2160）

| # | 调用 | 说明 |
| --- | --- | --- |
| a | `attn_qk_norm(x_l0_node)` → `attn_q_proj` / `attn_k_proj` | 两个 `FocusLinear`，64→64 |
| b | `q_edge · k_edge · head_dim^-0.5` | 每条边的 logits |
| c | 径向 logit 偏置（`adamw_attn_logit_w`） | 逐 head |
| d | envelope 门控的**分段 softmax**（含 null mass，`adamw_attn_z_bias_raw`） | 每目标原子的邻居内归一化 |

## 步 2.1 展开：`edge_message`（2303）→ `so2_message`

`needs_local_frame=True`（`mixing_layers>0` 且 `radial_so2_mode="degree_channel"`），所以走局部系路径：

| # | 调用 | 说明 |
| --- | --- | --- |
| A | `_rotate_to_local_fn` | 把 `(N,D,C_wide)` 旋到边对齐系 → `(F,E,D_m,D) → (F,E,D_m,Cf)` |
| B | `radial_feat[:, degree_index_m]`（+ `radial_hidden_proj`） | 取约化布局的 m 分量 |
| C | **`radial_degree_mixer(x_local, rad_feat)`** | `DynamicRadialDegreeMixer`：按 degree 的边条件缩放 |
| D | **`_so2_mixing_layers(...)`** | 4 层 SO(2) 混合，见下 |
| E | `_so2_rotate_back` | 旋回全局系 `(E,F,D_m,Cf) → (E,D,C_wide)` |

### D 展开：4 层混合（`_so2_mixing_layers`）

对 `layer_idx = 0,1,2,3` 依次（`zip(so2_linears, so2_inter_norms, non_linearities)`）：

```
residual = x_local
x_local  = so2_inter_norms[layer_idx](x_local)      # 本模型全是 Identity
x_local  = so2_linears[layer_idx](x_local)          # ← 两条 bmm：256×256 与 384×384
           apply_bias_correction(...)               # 仅 layer 0 且 mlp_bias=True（本模型 False）
x_local  = non_linearities[layer_idx](x_local)      # GatedActivation（scalar_act + gate_linear）
x_local  = residual + x_local                       # layer_scale=False
```

其中 `GatedActivation` 内部：`gate_linear` 产出 `(E,192) → (E,64)` 的门，
再与 `scalar_act` 的输出逐元素相乘 —— 就是 profile 里那条 `(181838,192)@(192,64)`。

## 步 3 展开：`message_node_grid_product`（`SO3GridNet`，cross 模式）

`grid_net.py`：`_forward` 在 894 行附近，`_prepare_cross_pair` / `_apply_scalar_path` 见下。

| # | 调用 | 说明 |
| --- | --- | --- |
| 3.1 | `SO3GridProjector` → `_to_ndfc(query/context)` | 统一到 `(N,D,F,C)` |
| 3.2 | `frame_expand(query)`、`frame_expand(context)` | 子模块 `FrameExpand`，展开 Wigner-D 帧 |
| 3.3 | `scalar_pair = cat(query[:,0], context[:,0], -1)` | `l=0` 标量配对 |
| 3.4 | `grid_op(left, right, ..., to_grid, from_grid)` | `GridProduct`：投影到 Lebedev 网格、逐点积、投射回系数 |
| 3.5 | `scalar_act(scalar_pair)` + `sigmoid(scalar_gate(scalar_pair))` | `SwiGLU` 与 `FocusLinear`，门控 + 偏置 |
| 3.6 | `_contract_frames` → `frame_contract` | `FrameContract`，收缩 Wigner-D 帧 |
| 3.7 | `_apply_residual_scale`（`residual_scale`） | 缩放残差 |
| 3.8 | `_restore_layout` | 回到调用方布局 |

## 哪些模块**看起来在、其实不跑**

| 模块 | 状态 |
| --- | --- |
| `so2_inter_norms`（4 个） | 全是 `Identity()`，调用但无计算 |
| `non_linearities[3]` | `Identity()`（`s2_activation=[False, True]`，最后一层留空） |
| `node_cartesian_tp` | `None`（`node_cartesian="none"`）|
| `so2_layer_attn_res` | 未建（`so2_attn_res="none"`）|
| `_focus_alpha` / cross-focus softmax | 未跑（`n_focus=1`）|
| `so2_inter_norms` 的 norm 计算 | `so2_norm=False` |
| `bias0` 修正 | 跳过（`mlp_bias=False`）|

## 一句话顺序

```
pre_focus_mix
  → [edge_message] rotate_to_local → radial_degree_mixer
        → 4 × ( so2_linear → gated_activation )  + 残差
        → rotate_back
  → attention_weights (qk_norm → q/k proj → dot → 径向偏置 → 分段 softmax)
  → head_gate → value 投影 → index_add_(dst) → 输出 gate → 合并 head
  → [grid] frame_expand ×2 → grid_op → scalar 门控 → frame_contract → 残差
  → post_focus_mix
```
