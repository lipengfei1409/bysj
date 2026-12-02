# 优化项状态表

本表是"做了哪些优化、解决了什么、到哪一步、值多少"的唯一索引。每完成一项就更新对应行；
收益一律区分**实测**（真机 A/B 跑出来的数）与**估算**（按 trace 的池子 / roofline 折算的区间）。

口径与来源：

- 池子、候选排序、收益预算： [`task2-hip-fusion-plan.md`](task2-hip-fusion-plan.md)
- 逐算子的作用、调用点、时间占比、有效性： [`operators.md`](operators.md)
- 接缝、前置条件、回退规则与验证阶梯： [`operators.md`](operators.md) §3/§4
- 前向 + 反向的算子时间占比、每个融合各吃了哪几行： [`op-time-share.md`](op-time-share.md)
- persistent 调度 vs megakernel 的选择依据与分档计划： [`execution-model.md`](execution-model.md)
- 数据基线：3000 原子 / 181838 边，2614 launch。**两个数要分开看**：仓库内 trace
  （`dpa4_inference_trace.json`）设备合计 1218.58 ms（前向 436.21 / 反向 780.38），
  真机 A/B 的基线是 964.4 ms（同一个 launch 数，机器状态不同）；占比用 trace，倍数用真机 A/B

状态图例： ⬜ 未做 · 🟡 已实现待真机验证 · ✅ 已实现且真机验证过 · ❌ 已验证无效（保留结论）

---

## 1. 判定与工具

| # | 优化项 | 解决的问题 | 方案 | 状态 | 收益 |
| --- | --- | --- | --- | --- | --- |
| A1 | Triton 可行性判定（D0） | 不确定是否该在 Triton 上调优 | 冒烟 + IR 分析：前端 LLVM 22 发 `getelementptr inbounds nuw`，gcvm（LLVM 17）解析失败并 SIGSEGV | ✅ 完成（旧环境判负；本盒定案：**tl.dot 走 v_mma 矩阵指令且达 rocBLAS 平价**，见 §7 末行） | 避免整周投入不可用路线 |
| A2 | trace 归因工具 | 不知道时间花在哪 | `analyze_trace.py`、`scan_fusion_patterns.py`（launch → aten op → 形状） | ✅ 完成 | 得出"64% 在反向、74.9% edge-major" |
| A3 | A/B 对比工具 | 融合后没有可信的端到端判据 | profile CLI `--fused` + `compare_fused_runs.py`（设备时间 / launch 数 / 逐 kernel 增量） | ✅ 完成 → **2026-12-02 移除**：profile 回归纯 DeepMD（只测 stock 模型），`--fused` 与两对比脚本删除；模型级判据改由 D1–D4 矩阵承担 | 使"接缝是否生效"可观测（历史；其结论记入 §7 日志） |
| A4 | 融合接缝框架 | 算子写好但 DeepMD 不调用 | `deepmd_patch()`：绑 DeepMD 自己的接缝，逐调用前置检查 + 回退 + 命中计数 | ✅ 完成 | 端到端接入的载体 |

## 2. 已实现的融合算子

| # | 优化项 | 解决的问题 | 方案 | 状态 | 收益 |
| --- | --- | --- | --- | --- | --- |
| B1 | `segment_sum`（分段归约） | `fill_`+`index_add_`+`mul_` 三次 launch；行原子只有 177 GB/s | 一 block 一段，CSR 遍历，累加器在寄存器；权重/归一作为 `edge_scale`/`node_scale` 进核 | 🟡 算子完成；接 `envelope`（本模型不走）与 `aggregate`（本模型走） | 算子级实测 **2.42×**（C=64，0.303 → 0.125 ms）/ **2.57×**（C=256）/ **1.99×**（C=640，2026-11-23 真机）；trace 池 = 前向 E→N 散射 11.2 ms（3×3.7）+ 零初始化/度归一 0.2 = 11.4 ms，630 GB/s 下 fusion 约 1.2 ms → **−10 ms**（原估 −15…−25 偏乐观） |
| B2 | `segment_softmax`（门控分段 softmax） | max + exp + 2 次散射 + 除，共 6 次 launch | 段内 max 与分母留寄存器；反向只读已存的 `α` | ✅ 完成并接入；端到端已测 | 算子级实测 **11.93×**（C=64，7.975 → 0.669 ms）/ **6.79×**（C=256，2026-11-23 真机）；端到端 **≈0**（964.4 → 963.8 ms，−150 launch）。trace 佐证：本 trace 里根本没有 `_softmax` 行 |
| B3 | `force_assembly`（力/维里装配） | 2 次原子散射 + `(E,9)` 物化；源端维里外积 | 两次只读 CSR 遍历，double 累加，5 原子/block 填满 wave64 | 🟡 算子完成并接上上游 `edge_force_assembly`；**端到端价值已判负** | 算子级实测 **3.35×**（1.394 → 0.416 ms，2026-11-23 真机；此前 5.53× 是另一组尺寸）；本模型的 `g` 是 float64、float32 kernel 接不了，e2e 上只能回退（`errors.force` 会写 dtype）；但 trace 里真实池只有 **1.7 ms**（`index_add [3000,3]`×2 + `[3000,9]` + 外积）→ 端到端 **−1.5 ms**，原估 −60…−85 是把 gate/槽位 gather 的反向误算进来了 |
| B4 | CSR 置换 `order` 支持 | DeepMD 边表不按位置有序，否则每个算子前要先物化排序结果 | kernel 内 `edge = order[slot]`，输出仍写自然序；`force_assembly` 另加 `dst_order` | 🟡 已实现（三算子 + 主机测试） | 省掉每步 2 趟 gather（约 1.2 ms/步） |

**注**：B1–B4 在上游都有同名实现 —— `aggregate`/`segment_sum`（Python）、
`triton/sezm/segment_softmax`、`triton/sezm/force_assembly` + `cuda/edge_force_virial`、
`triton/sezm/gated_activation`、以及 `edge_csr`。它们只在 CUDA-only 构建或 Triton 里可用，
所以我们的增量是"把它们接到 legacy `pt` 后端、跑在 HIP 上"，不是新算法。
上游全清单见 [`execution-model.md`](execution-model.md) §4.5。

## 3. 前向 / 反向热点（未实现）

| # | 优化项 | 解决的问题 | 方案 | 状态 | 收益（估算） |
| --- | --- | --- | --- | --- | --- |
| C1 | 槽打包 + 缩放（`slot_pack_scale`） | `GatedActivation.forward`（`activation.py:213`）里 `index_select`+`mul`+`copy_` 三次 E-major 遍历：`index_select [1,E,3,64] idx[9]` 20.5 ms、`mul [1,E,9,64]` 17.3 ms、`copy_` 15.6 ms（各 9 次） | 映射已确认：`gates = gating_scalars.index_select(2, expand_index)`，随后 `out[:,1:] = x[:,1:] * gates`。`slot_pack_scale(gating_scalars, expand_index, scale=x[:,1:])` 一趟完成"按 gate 组展开 + 逐元素乘" | 🟡 **已接线**（`fused=("pack",)`）：只替换 `fndc` 布局那一条分支（本模型就是它），另两条 layout 与非 fp32 直接回退原方法 | 算子级实测 **4.36×**（C=64，7.267 → 1.667 ms，2026-11-23 真机）；但 **e2e 实测净亏**（1269.5 → 1297.1 未 dispatch 那轮、1280.6 → 1382.3 dispatch 那轮）：`narrow` 后 reshape 必须 dense 化，反向又回到 torch 的 `index_select`/`where`/`index_add_`，周边开销吃掉甚至超过融合收益 → 移出 `--fused on` 推荐集，需能读 strided scale / 写 strided 输出、且带 native 反向的 op 版本（C1b） |
| C1b | 同一条链的**反向** | `index_select` 的反向：`index_add_ [1,E,3,64] ⬅ [1,E,9,64]` 32.7 ms（9 次）+ `fill_ [1,E,3,64]` 2.6 ms，跑成行原子 | 逐边独立、无竞争：一个 kernel 里按 9 个 slot→group 的映射把 `grad_gates` 累加进 `grad_gating_scalars` | 🟡 autograd 已接通（`torch.autograd.Function`，Python 反向走 `index_select`/`index_add_`，CPU 与参考逐位对照）；**native 反向 kernel 待做** | 估算 **−20…−25 ms**（35.3 → 约 1.0 ms/次的读+写） |
| C2′ | 10 槽加权归约（`slot_reduce`） | `SO2Linear.forward`（`so2.py:812`）`rank>0` 分支的 `sum(dim=2)`：`(mixed * channel_basis).sum(dim=2)`，权重依赖 `(o, r, c)` | 原以为可映射成 `Σ_r w[e,r]·src[e,r,c]`；实际是 `Σ_r kernel[e,o,r]·x[e,r,c]·channel_basis[o,r,c]`，**权重依赖输出槽 o** | 🟡 算子完成，但**与真实调用点不匹配**（需要 rank-K 收缩 + 逐通道基底的 epilogue） | 本行不再计收益；算子级实测 **3.76×**（C=64，5.809 → 1.544 ms，2026-11-23 真机），真实可做的是把它归入 C7 的"rank-K 收缩 + epilogue"（见 C7） |
| C3 | GEMM + 残差 epilogue | 两个 E-major GEMM 仅 8.1 TFLOP/s（roofline 13.7），残差 `add [E,10,64]` 又是一趟 | DMK 分块 GEMM，epilogue 吸收残差 | ⬜ 未做（属 megakernel 线） | −30…−35 ms |
| C4 | 小轴归约重写 | `sum [E,10,1,64]` 有效带宽 56 GB/s（约 10× 浪费），单行 24.9 ms、该组合计 36.5 ms | 小轴映射到 lane，`__shfl` 归约，或并进 C2 | ⬜ 未做 | −20…−22 ms |
| C5 | readout 瘦 GEMM | readout 组 5 个 bmm 合计 63.9 ms，其中 `[1,152,48]×[1,48,576000]` 24.2 ms（K=48 算力空转） | `float4` 向量化 + 融合 scale/add epilogue | ⬜ 未做 | −6…−10 ms |
| C6 | 边流逐元素链融合 | E-major 逐元素/memcpy/init/cat 合计 **488.1 ms（40.1%）**，同一条 3–4 核链重复 9 次 | 项表驱动的多输入 FMAD，k 趟合 1 趟 | 🟡 **算子完成（v2）**：`edge_combine(terms, coefficients)`，项 = 系数 × 若干因子的**乘积**，因子可广播 full / per-row / per-channel / per-edge / row-constant / channel-constant / scalar，rank>3 的 singleton 轴自动 squeeze；一趟 pass、一次写；autograd 按因子求导（coef × 同项其它因子 × 上游，再按广播轴归约）；覆盖 `add*` 135.2 + `mul` 134.4 + 链内 `fill_` 最多 69.7 ≈ **270–340 ms / 488 ms**，`copy_`(104)/`cat`(23)/激活(18) 仍缺；主机 9 项 + DCU accuracy/latency/**算子级 e2e**（全尺寸边流的前向链、反向、下游消费、非连续因子，均对 eager 链）已接进梯子（新增 `ope2e` 级）；**模型级接缝下一步** | 池 488.1 ms → 目标 **−180…−220 ms**；待真机 A/B（判据是 pass 数 k→1） |
| C7 | SO(2) 消息链段级融合（含 rank-K 收缩） | **`G2 槽位段` 580.0 ms / 47.6%**：`[E,3/4/9/10/15/16,64]` 的展开、残差、gate，加 6 个 per-edge 小 `bmm` 与 `sum(dim=2)`；中间量全部落 HBM | **上游已有等价实现**：`deepmd::dpa4_so2_conv`（`source/op/pt/dpa4/so2_conv_{fwd,bwd}_c{32,64}_l{1..6}.cu`），寄存器驻留 activation、`__shfl` 广播、权重 LDS staging、在线 softmax；legacy `pt` 的 dispatch 也已就位（`sezm_nn/so2.py` Step 14，`DP_CUDA_INFER=2`） | ❌ **移植后实测判负，代码已删除**：tile 扫完最好 863.5 ms vs 稠密 ~690 ms（**0.80×**），与上游在 H20 上的 0.79× 一致；`--so2-conv hip` 与 `csrc/so2_conv_hip/` 一起移除，`--so2-conv` 只接受 `off` | **未定**：本 checkpoint 由 trace 反解为 `CF=64, lmax=3`（`ROW=640`、`M0=256`、`M1=384`、`GATE=192` 四处吻合），per-edge FMA = 225.3 k，正是上游标定里 `air` 那个点，那里 fused 比 Triton 组合**慢 9%** |
| C7a | 单项式基 + run 收缩融合（`monomial_runs`） | 稠密链四趟：幂表 `(4,P+1,E)` → gather/prod 出 `(E,M)` 设计矩阵 → `bmm`；反向还要 `cumprod` 扫描对 | 指数表作 int8 输入、单项式在寄存器里展开乘积，与 run 系数一趟收缩；反向按 `M'` 直接收缩，无扫描 | 🟡 算子完成（`csrc/monomial.cpp`，fwd+bwd）；**尚未接进 DeepMD** | 算子级未测（`tests/csrc/latency/test_monomial_latency.py` 可直接跑） |
| C8 | SO(2) 卷积的 megakernel 算子（64-lane 重写） | hipified 版沿用上游 32-lane 单元 + 每 warp 13.7 KB staging，DCU 上 2 块驻留、0.80× | 按 `dmk::mk::BaseOp` 模板手写：lane=channel，表按 wave 存页，中间量不落盘 | 🟡 按新分工改为 `csrc/` 下的**普通 kernel**（特定优化不做持久化调度），算术在 `csrc/so2_conv_math.h`，已接进构建与 binding；数学/布局测试通过，DCU 数值待跑 | 待测 |
| C7b | 块对角混合 GEMM（`blockdiag_gemm`） | 稠密形式逐块切 + `torch.bmm` + `cat`：跨步权重每块先连续化、192 宽块按 256 补齐浪费 1/4 算力、输出再拼一次 | 每块按存储原样吃权重、真实块宽、一次写出；反向只给激活梯度 | 🟡 算子完成（`csrc/blockdiag.cpp`，fwd+dgrad）；**尚未接进 DeepMD** | 算子级未测；基线是 rocBLAS 15.3 TFLOP/s，预期收益有限 |

## 4. 工程与质量

| # | 优化项 | 解决的问题 | 方案 | 状态 | 收益 |
| --- | --- | --- | --- | --- | --- |
| D1 | 仓库去冗余 | TileLang 21 模块、`so2_reduce` 全家、`kernels.gemm`、不可达 C++ 文件 | 删除 + 旧参数显式报错，`kernels.__all__` 收敛到 11 项 | ✅ 完成（约 −1800 行） | 维护成本，非性能 |
| D2 | 真机 bug 与守卫 | 6 个只在 DCU 暴露的 bug | 每个补主机可拦的测试；新增"DCU 测试陈旧 API 守卫" | ✅ 完成（主机 94 项） | 减少"只能在集群发现"的返工 |

---

## 5. 收益汇总

按 trace 口径（1218.58 ms 设备时间）逐项加总，**不是**各估算的简单相加：

| 阶段 | 内容 | 覆盖池子 | 收益 | 状态 |
| --- | --- | ---: | --- | --- |
| 已实测 | B2 `softmax` 接缝 | ~1 ms（0.1%） | **≈0**（−150 launch，时间不变） | ❌ 已证明在本 checkpoint 无效 |
| 待实测 | B3 `force` | 1.7 ms（0.1%） | **−1.5 ms**（原估 −60…−85 作废） | 🟡 代码已接，端到端价值已判负 |
| 待实测 | B1 `aggregate` | 11.4 ms（0.9%） | **−10 ms** | 🟡 算子级已测 2.4×，端到端 A/B 待跑 |
| 待实测 | C1 `slot_pack_scale`（前向） | 53.4 ms（4.4%） | **−20…−25 ms** | 🟡 算子级已测 4.36×，端到端 A/B 待跑 |
| 未实现 | C1b 同一条链的反向 | 35.3 ms（2.9%） | −20…−25 ms | ⬜ 映射已有，可直接写 |
| 待重新设计 | C2′ `slot_reduce` | 0 | 0（不匹配真实调用点） | 🟡 并入 C7 的 rank-K 收缩 epilogue |
| 未实现 | C3 + C5 | 407 ms（33.4%） | −36…−45 ms | ⬜ 需 DMK GEMM |
| 未实现 | C6 ∪ C7（E-major 主体；两者都含逐元素链，**不能相加**） | 913.2 ms（74.9%） | −240…−300 ms | ⬜ 设计阶段 |

**已接线的四个接缝合计覆盖 66 ms / 5.4%，可实现 −32…−37 ms（约 1.03×）**；
把 C1b 补上到 −52…−62 ms（约 1.05×）。这正是"为什么端到端只看得到 1.0x"的原因：
真正的大头（40.1% 的 E-major 逐元素链 + 28.2% 的 GEMM）还在 C6/C7/C3 里。

## 6. 待验证清单（填 🟡 → ✅）

一键跑：`python3 tools/verify_fused.py --stage all`
（判据与原始命令见 [`operators.md`](operators.md) §4）。这里只留"看什么数"：

| 步骤 | 命令（详见 operators.md §4） | 期望 |
| --- | --- | --- |
| L0 主机 | `PYTHONPATH=python python3 -m unittest discover -s tests/python` | 109 passed / 1 skipped |
| L2 单算子 | `DPA4_RUN_SEGMENT_LATENCY=1`、`DPA4_RUN_SLOT_LATENCY=1` 各跑一次 | ✅ 2026-11-23 已拿到：`segment_sum` 2.42×/2.57×/1.99×、`slot_pack_scale` 4.36×、`slot_reduce` 3.76×、`segment_softmax` 11.93×/6.79×、`force_assembly` 3.35× |
| ~~L4 端到端~~ | ~~`--fused off` / `--fused on` + `compare_fused_runs.py`~~ | **2026-12-02 移除**：profile 只测 stock DeepMD；模型级快慢由 D1–D4 矩阵（官方 Triton + `--triton-parity`）判定，算子级证据止于 L0–L3 + ope2e/par |

## 7. 更新日志

| 日期 | 变更 |
| --- | --- |
| 2026-11-19 | 建表。A1–A4、B2（算子 + 接缝）、D1、D2 标记完成；B2 端到端实测 ≈0 并标注为"本 checkpoint 无效"；B1/B3/B4 标 🟡 待真机；C1–C7 为未实现或设计阶段 |
| 2026-11-19 | C1 落地为 `slot_pack_scale`、C2 修正归因后拆为 C2′（`slot_reduce`，已实现）+ 10 槽小矩阵乘（并入 C7）。原 C2 把 `bmm [E,10,10]` 归给 attention 是错的：它来自 `so2.py:848` 的 `einsum("eoic,eic->eoc")`，属 SO(2) mixing；attention 的 logits 是 `(q_edge*k_edge).sum(-1)`，本来就是 elementwise |
| 2026-11-19 | C1 接线完成：`deepmd_patch(pack=True)` 替换 `GatedActivation.forward`（只接管 `fndc` 布局），`fused=("pack",)` 可单独开关；主机侧用 `fndc` 假模块与 stock 方法逐位对照（3 个用例），另有 layout 不匹配与非 fp32 的回退用例 |
| 2026-11-19 | 用 launch→region 归因钉死两个真实站点：C1 的 `index_select`+`mul`+`copy_` 全在 **`GatedActivation.forward`**（`activation.py:213`，映射 `gates = gating_scalars.index_select(2, expand_index)`），不是 `so2_message`；C2′ 的 `sum [E,10,1,64]` 在 **`SO2Linear.forward`**（`so2.py:812`）的 `(mixed * channel_basis).sum(dim=2)`，权重依赖输出槽 → `slot_reduce` 不匹配。C1 估算由 −45…−55 下调到 −20…−25，C2′ 收益归零并并入 C7 |
| 2026-11-27 | `csrc/dmk` 拆成 `csrc/ops`（通用算子与工厂，全部持久化调度）与 `csrc/dmk`（持久化调度）；conv/gie/zonal_scatter 这类特定优化留在 `csrc/` 做普通 kernel；SO(2) 卷积归入 `csrc/` 的特定优化（普通 kernel），`ops/` 只留通用算子 |
| 2026-11-26 | C8：按 megakernel `BaseOp` 模板手写 SO(2) 卷积（64-lane，lane=channel，页存表），前向完整、反向与目标归约留给后续；契约测试 10 项通过 |
| 2026-11-24 | C7 拆为 C7a（`monomial_runs`，幂表/设计矩阵/`cumprod` 扫描 → 一趟寄存器展开 + 收缩）与 C7b（`blockdiag_gemm`，逐块 `bmm` + 补齐浪费 → 按存储吃的块对角 GEMM）；两者算子完成、带精度与延迟测试，但**尚未接进 DeepMD** |
| 2026-11-24 | C6 审计：新增 `chain_runs.py`，实测同形逐元素 run 合计 100.7 ms（≥3 长度仅 16.2 ms）、`fill_→accumulate` 配对 0 → **C6 按原设计判负**，−180…−220 ms 估算作废；替代路线 C1b（35.3 ms）/ `fill_` 审计（75.4 ms）/ C5（55.4 ms） |
| 2026-11-24 | `dpa4_so2_conv` 的 HIP 移植走完全程：编译/注册/接线成功，上游 10 项 55 subtest 数值全过；端到端最好 863.5 ms vs 稠密 ~690 ms（0.80×），tile 四组扫尽仍是负收益 → 判负封存，默认关闭 |
| 2026-11-23 | 查清上游已有实现：`pt_expt/kernels` 下五套融合（native CUDA / CuTe / cuTile / Triton / Python），native 一律只编 `USE_CUDA_TOOLKIT AND DEEPMD_TORCH_HAS_CUDA`，DCU 构建里 `dpa4_so2_conv` 不存在 → 静默回退稠密路径；legacy `pt` 的 dispatch 反而已就位。由 trace 反解本 checkpoint 为 `CF=64/lmax=3`，正好是上游 `air` 标定点（225.3 kFMA），故 C7 的收益改为"待单特化 A/B 实测" |
| 2026-11-23 | 修 `test_slot_ops_accuracy` 的 autograd 用例：`slot_pack_scale` / `slot_reduce` 的 native 入口只有前向，补了 `torch.autograd.Function` 包装（前向仍走 native kernel，反向用 torch 算子，主机侧与参考逐位对照）；C1b 的 native 反向 kernel 仍是优化项 |
| 2026-11-23 | e2e 第二轮（全接缝）：1280.6 → 1382.3 ms（0.926×）。`pack` 终于 dispatch（54 次）但**净亏**：`slot_pack_scale_vec4_kernel` 13.3 ms，同时 dense copy / where / index / 反向的 index_add 合计约 +70 ms（`narrow` 后的 reshape 必须 dense 化，且反向仍走 torch）；`aggregate`/`force` 仍回退，新 `errors` 给出具体项：aggregate 的 `x` 非连续（已放宽——x 只透传给 block 自己的方法，连续与否不影响数学）、force 的 `g` 在本模型是 float64（float32 kernel 接不了）。据此 `--fused on` 改为**推荐集** `softmax+aggregate`，`--fused all` 才装全部，force/pack 按名单独开 |
| 2026-11-23 | e2e 首轮 A/B（全接缝）：1269.5 → 1297.1 ms（0.979×，−71 launch），只有 `softmax` 真 dispatch（18 次）；`aggregate`(18)/`force`(6)/`pack`(54) 全回退，且 `pack` 报 "inputs must be contiguous"（`narrow` 后的 reshape 不是 dense）。修：`slot_pack_scale` 前显式 dense 化；`FusedStats` 增加按接缝的 `errors`，guard 拒绝也记原因（原来只有一个 `last_error`，被 pack 覆盖，看不到别的）；launch 判据改用 `trace_analysis.device_kernel_calls`（原先用 `device_event_count`，那是**去重后的事件名数**，融合后反而变多，判据天然误报） |
| 2026-11-23 | e2e 首次带 `pack` 接缝跑真模型时崩在 `SO3Linear.forward() takes 2 positional arguments but 3 were given`：pack 的选择器只看 `expand_index`，而 `SO3Linear`/norm 层也注册了这个 buffer，回落时又用 `original(x, None)` 调只有 `(x)` 的 forward。改为按 `GatedActivation` 自身属性（`layout` ∈ nfdc/ndfc/fndc、`gate_linear`、`scalar_act`）选，并按原方法声明的位置参数个数回落 |
| 2026-11-23 | 跑通 `verify_fused.py --stage all` 的 host/build/acc/lat：L2 单算子拿到真机数（见 §2/§3）；`par` 的 envelope 用例暴露陈旧 fixture（`SimpleNamespace` 假 block 缺 `forward_envelope`，`_blocks()` 认不出 → `bound_envelope=False`），补上绑定的 stock 方法并先断言 `stats.blocks` |
| 2026-11-23 | 新增 [`execution-model.md`](execution-model.md)：按张量家族把 1218.6 ms 分成 G1–G9，只有 `G2 槽位段`（580.0 ms / 47.6%）值得做段级 megakernel（4 KB/边驻留、无跨 block 依赖），全模型 megakernel 不做；C7 的池子由 66 ms 修正为 580 ms |
| 2026-11-23 | 新增 `op_time_share.py` 与 [`op-time-share.md`](op-time-share.md)：按 `nn.Module: ModelWrapper_0` 作用域（用 **launch 时间**过滤）给出前向 + 反向全部算子的时间占比，2614/2614 kernel、1218.58 ms 全部在作用域内。**据此修正两处估算**：B3 的真实池只有 1.7 ms（原 −60…−85 ms 作废，那 95 ms 里是 gate/槽位 gather 的反向），B1 上限 −10 ms。同时新增 C1b（同一 gate 链的反向，35.3 ms 池） |
| 2026-11-23 | 推荐集（`softmax+aggregate`）首轮 e2e：seam 全 dispatch（softmax 18、aggregate 18）、0 回退、launch **2614 → 2464（−150）**，但 device **1268.8 → 1277.3 ms（0.993×，+8.5 ms）**，与基线自身的跑间抖动（1268.8 vs 1280.6，12 ms）同量级。kernel 明细：被替换的 aten 行 −19.5 ms（`indexFuncLargeIndex` −11.7、`scatter_gather` −7.9），新增的 `segment_sum` 前向/反向与 `segment_softmax_backward_env` 共 +14.3 ms，top-8 之外还有约 +25 ms 未归类——`compare_fused_runs` 现在会打印「top-N 之和 / 列表外」|
| 2026-11-23 | 新增算子级端到端测试 `tests/csrc/e2e/test_edge_combine_e2e.py`（DCU，默认 181838 边）：前向链 `x + x*gate + residual` 对 eager、反向梯度对 eager、融合输出接下游 reduction 后梯度穿透、非连续因子（slice）仍能回传梯度；`verify_fused.py` 新增 `ope2e` 级，`--stage all` 会跑 |
| 2026-11-23 | `edge_combine` 扩到 v2：项改为「系数 × 因子乘积」，因子新增 row-constant `(1,R,1)` / channel-constant `(1,1,C)`，rank>3 的 singleton 轴自动 squeeze `[E,16,1,1,64]→(E,16,64)`；autograd 按因子求导（同项其它因子 + 广播轴归约）。据此 C6 覆盖从 ~205 ms 提到 **270–340 ms / 488 ms**（`copy_` 104 / `cat` 23 / 激活 18 仍缺）|
| 2026-11-23 | C6 落地为 `edge_combine`（`csrc/edge_combine.cpp` + `kernels.combine`）：`out = Σ_t coef_t·term_t`，每项可对 channel / row / 两者广播或为标量，一趟 pass 替代 `add`/`mul`/`copy_`/`fill_` 链；autograd 按广播轴求和；新增主机 5 项、DCU accuracy 与 latency 用例（181838 边 / 9 行 / C=64），并接入验证梯子的 acc/lat 两级；接缝待做 |
| 2026-11-30 | A1 复测（新 pod，K500SM_AI）：`tools/triton_probe.py` 七级全过——triton 3.5.0 导入/驱动/冒烟/fp32 ieee dot/fp16 dot 数值全 PASS，但 ISA dump `mfma x0`：**DTK Triton 后端不把 `tl.dot` 降到 mfma**，走 VALU FMA。2048³ 计时：triton 20.23 TF vs rocBLAS 30.56 TF（0.662×）。判定：旧 A1 的 SIGSEGV 判负是旧环境特有，本盒 Triton **可用**；但作为稠密 GEMM 快路径**判负**（天花板是 SIMT），只当 elementwise/融合 codegen 的备选。另：本 pod rocBLAS 2048³ 30.56 TF 对旧盒记录 13.1–13.7 TF——**pod 换过，旧盒全部 TF/比值基线要在本盒重锚**（见 gemm.md §2） |
| 2026-11-30 | Triton sweep（`triton_probe.py --sweep`，2048³）：基线 128×128 w4（每 lane 64 累加器）20.03 TF → **64×64×32 w4 s3 even 26.40 TF（0.864× rocBLAS，+32%）**；BK=64 全 OutOfResources（stages×tile 超 LDS）；mask 税仅 ~3%。判定修正：SIMT 路径离 rocBLAS 只差 14%，Triton 升格为「可用的 SIMT/融合 codegen 底座」；纯 GEMM 仍判负。同轮发现 roofline 核自测翻车（10.07 TF < gemm 实测）——乘数为字面常数时后端拆 mul/add、链未饱和，已改 runtime 标量 + 防反转自检；真向量上限 ≥ 26.4 TF。K500 实测：rocBLAS(矩阵) 30.55 vs best-SIMT 26.4 TF，比值 1.16:1，远平于 CDNA1 的 2:1 |
| 2026-11-30 | Triton 判定第三次修正（**定案**）：6b 计时后重扫 v_mma x3080/x2440——**tl.dot 走矩阵单元**，此前两次「无矩阵指令」判负全部是探针自身 bug 的假阴性（gfx928 助记符 `v_mma_*` 不含子串 `mfma`；首轮扫描又发生在计时核编译之前）。sweep 定案：**64×64×32 w4 s2**，2048³ 31.13 TF（1.021× rocBLAS）、模型主形状 31.06 TF（1.024×），**ieee fp32-strict 同速 31.03**；GROUP_M 栅格化两形状 ≤0.5% 判负；深流水 s4<s3<s2；mask 税长条形 ~12%。战略影响：稠密 GEMM 手写追赶目标（0.85–0.95×）被 Triton 直接越过（1.02×，契约内），DUMMA 手核剩余价值收敛到融合形态（gemm.md §5.2 #2 epilogue 吸收）与 megakernel/DMK 线，APAD/转置降级为 megakernel 线 LDS 诊断；探针补 stage 9（champion 数值门）与 `--dump-ir`（TTIR/TTGIR/LLIR/amdgcn 全栈导出 + ISA 普查） |
| 2026-11-30 | Triton 线证据链闭合（stage 9 + `--dump-ir`）：冠军 64×64×32 w4 s2 g2 在 144000×384×384 上对 `torch.mm` **逐位一致**（ieee/default 双零误差，default 也是真 fp32，无 tf32 降低路径），ieee 31.06 TF 复现。census 结构性发现（**次日修正，见下条**）：「冠军内核无 ds_read」——朴素 128×128 为 SMEM 派（16 b128 LDS 读 + 192 v_mma，23.6 TF）。另修：无 `--sweep` 时 stage 9/census 的回退配置改为实测冠军（此前回退到朴素默认，验证错了对象） |
| 2026-12-01 | Triton champion 逆向（TTGIR/amdgcn）：**撤回「无 SMEM 直供」声称**——TTGIR 明确 `local_alloc` A/B 的 SMEM 流水缓冲，A stage 走 **XOR swizzle**（vec=2, perPhase=1, maxPhase=16）、B 不 swizzle；warp 网格 **2×2**（每波 32×32、4 累加器）；per-lane dwordx4 装载（A 取 4 连续 k）；指令 `v_mmac_16x16x8_f32`（A/B 各 2 vgpr、4 vgpr 累加器）。bank conflict 的工业解法是 swizzle 不是 padding（对上 gemm.md §5.2 #5 猜想）；结构对照表落 gemm.md §5.4 作 megakernel/DMK slot 内层蓝图；census 的 ds_read token 集不全（漏 ds_read2 等变体）。另：同 pod 观测 30/15 两档机器状态（rocBLAS canary 30.3→15.3 同比折半而 census 不变），绝对 TF 只同档可比、比值是跨轮通货 |
| 2026-12-01 | 逆向四问落定（gemm.md §5.4）：①champion SMEM 读 = 40 条 `ds_read2_b32` 双偏移、零冲突——swizzle 代价是指令数（2×b32/操作数 vs 我们 1×b64+15.67% 冲突）；②**路线 A 绿灯**：`DUFragmentBase.x[]` public + `__align__(8)`，fragment 是裸寄存器数组（操作数 float x[2]、累加器 x[4]，与 v_mmac 2/4 vgpr 实证吻合），可绕过 du_load_matrix_sync 自排装载；③**厂家 swizzle 变体不存在**（grep 无匹配），§5.2 #5 关闭；④装载地址数学全解：A 每 lane 两条 dwordx4（4 连续 k）落 m 与 m+16、B 每 lane dwordx4（4 连续 n），线程网格 [8,8]/[4,16]，全 16B 合并——自写 loader 规格齐备。gemm_isa.py（现 analyze_isa.py）的 `-S` 路线在盒上跑通（4 个 kernel label 直出），修掉 stats 键位错（label/token）的隐性 bug 后即可出本核同口径 census 对照 |
| 2026-12-01 | 构建目标动态化 + 删除 dmk gemm：①gfx 架构不再硬编码——setup.py 按 env > 实测卡（torch/rocminfo）> gfx928 兜底选目标并打印来源，gemm_isa.py（现 analyze_isa.py）的 target_arch() 同链贯穿编译旗标与 bundle 猜测（pod 在 gfx928/gfx936 间漂移，两卡都自动适配；gfx936 的 DUMMA m16n16k8 在手册表 3.1 支持列内）；②**持久化 GEMM 整线删除**（`include/dmk/` 四头文件、`python/dmk/` 全包、`kernels/mk_stream.py`、6 个 persistent/dmk 测试 + 5 个 dmk C++ 测试；bindings/setup/compare_gemm/test_dense_gemm 的引用同步摘除，dense 助手就地重写为 `kernels.native._extension` 直调）——gfx936 上 `dmk_gemm` launch 失败，手核追赶线已被 Triton 越过、融合位另有载体，维持成本高于残余价值；dense 核与 `ops/state.h` 页/槽契约保留 |
| 2026-12-01 | gfx936 全量测试首轮的三处定案：①**blockdiag 补齐到其 docstring 声明的合同**——变宽块按存储吃（flat 1-D 逐块行主存储），kernel `plan()` 指针按累计 size²、wrapper 校验 numel==Σwidth²、reference 与两个测试同步；旧 (blocks,S,S) stack 合同与 `plan()` 的等宽 TORCH_CHECK 互相矛盾，测试的 stack() 先于 op 崩溃把这个欠账藏住了（accuracy/latency 两处）。容差 2e-6→2e-5：fp32 FMA 对 float64 参考的重排噪声实测 8.1e-6（K=192），2e-6 低于算术下限；②**edge_combine 的 C%4 门改为广播回退**——per_row/per_edge 单独出现时通道宽塌缩到 1，kernel 的 float4 向量化喂不了，旧实现直接 raise；回退逐 op 复刻 reference 的运算序列（位相等、autograd 走 torch 算子），C%4==0 仍走 kernel（路由测试验证）；③build_log 三个源码钉桩更新到动态 arch / 双引擎现实。全部修因为**首次全量跑**（此前只 `-k dense`），非 gfx936 特有 |
| 2026-12-02 | profile 回归纯 DeepMD：`test_dpa4_inference_profile.py` 删除 `--fused`（不再把本仓 `model.fused_deepmd` monkey-patch 进被测模型）与 `--so2-conv` 死旗标、summary 去掉 `fused` 字段；A/B 对比工具 `compare_fused_runs.py`/`ab_report.py` 及其测试删除；`verify_fused.py` 摘掉 `e2e` 级（阶梯 `host → build → acc → lat → ope2e → par`，任何机器 `--stage all` 可 dry-run）。A3 标移除；模型级快慢结论改由 D1–D4 矩阵（官方 Triton + `--triton-parity` 数值门 + trace kernel 证据）给出，历史 e2e 数字保留在本表各条 |

## 8. 边界说明

1. **B1/B3 的端到端收益已按 trace 重新标定**：`segment_sum` 的算子级延迟至今没有测到（首次 latency 运行被校验器 bug 中断，
   之后未重跑），它的池子是 11.4 ms，所以上限是 −10 ms；`force_assembly` 的算子级 5.53× 是真的，
   但池子只有 1.7 ms，端到端最多 −1.5 ms —— **继续在它上面投入端到端验证不划算**，算子保留作 CSR 基建。
2. **B2 的 ≈0 不是 bug**：该 checkpoint `n_atten_head=1`，被替换的是 `[3000,C]` 量级小张量，成本由 launch 主导；
   这条接缝的价值要在 attention 宽度更大的模型上才体现。trace 侧佐证：整张 trace 没有一行 `_softmax`。
3. **C6/C7 的收益是"池子"不是"承诺"**：按 trace 元素池子折算，落地后要减去融合核的新成本，因此一律给区间。
4. **C1 的映射已确认、接缝不在方法边界上**：`GatedActivation.forward` 里 `gates = gating_scalars.index_select(2, expand_index)`
   之后紧跟 `out.narrow(...).copy_(x.narrow(...) * gates)`，`slot_pack_scale(gating_scalars, expand_index, scale=x[:,1:])`
   语义完全对应；但该方法内部有 3 条 layout 分支（`fndc` / `ndfc` / `nfdc`），接线只能 fork，约 35 行 DeepMD 逻辑，
   换 **−20…−25 ms**（2.6%）。更划算的做法是让上游加一行 `self._gate_expand_fn` 钩子（类似 `_segment_softmax_fn`），
   我们只绑定——那需要 DeepMD 侧 2 行改动，已记录为待决。
   同一条链的**反向**（C1b，35.3 ms）比前向还便宜可做：每个边的 9 个 slot 互不冲突，不需要原子。
5. **C2′ 的 `slot_reduce` 没有对应站点**：真实调用是 `Σ_r kernel[e,o,r]·x[e,r,c]·channel_basis[o,r,c]`，
   权重随输出槽 `o` 变化，不是按 `(e, r)` 的加权和。要么把它重写成 rank-K 收缩（并入 C7），要么删掉这个算子。
6. **两份数的关系**：trace 1218.58 ms 与真机 A/B 基线 964.4 ms 是同一份计算（都是 2614 launch），
   差在机器状态/时钟。**占比一律用 trace，倍数一律用真机 A/B**，不要互相折算。

