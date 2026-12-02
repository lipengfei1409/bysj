# dense gemm 调优记录（DCU gfx928）

对象是 `kernels/gemm/gemm.cpp` 的稠密核 `d = a @ b + c`（DUMMA m16n16k8，fp32）。
a/b/c 各自可为 2-D（全 batch 共享）或 3-D（每 batch 一份），d 按 batch 产出
(B, M, N)：同一调用在 `blockIdx.z` 的每个平面上各算一个 GEMM。
本文汇总四轮 DCU 构建的实测、判负结论、存储层次账，以及从实测与 CUTLASS
参考（`cutlass/examples/05_batched_gemm` 经 `default_gemm_configuration.h` 的默认
SIMT 配置）推导出的剩余优化点。模型侧的背景与逐元素链在 `optimize_plan.md` 第 9 节。

## 1. 现状：核结构与旋钮

五级切分：矩阵 → block tile → K stage（SMEM 单缓冲）→ wave tile（寄存器）→
fragment（DUMMA）。编译集由 kTiles 表定义：每项用 block_m x block_n x block_k
的 define 标识（`GEMM_TILE_128x64x16` / `GEMM_TILE_128x64x32` /
`GEMM_TILE_64x64x32` / `GEMM_TILE_128x128x8`），waves/col_groups 由表
内部确定；binding 只暴露 block_m/block_n/block_k（-1 取第一项），未编译的
block 组合被拒绝并打印已编译集合；加新 tile = 加一个 define + 一行表项重编译
（Tile 的 static_assert 会拦下超 64 KB LDS 预算的形状）。历史实测过的
tile 菜单（装载比与 SMEM 数字仍作选型参考）：

| 实例 | tile | KT | 波网格 | 每波累加器 | 装载比 | SMEM |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| `128x64_w8`（默认） | 128×64 | 16 | 8×1 行条带 | 4 fragment | 1.25 | 28.5 KB |
| `128x64_w4` | 128×64 | 16 | 4×1 条带 | 8 | 0.75 | 28.5 KB |
| `128x64_w2` | 128×64 | 16 | 2×1 条带 | 16 | 0.375 | 28.5 KB |
| `128x128_w8` | 128×128 | 8 | 4×2 二维 | 8 | 0.75 | 28.7 KB（含独立 strip） |

- 装载比 = 每条 mma 摊到的同步 LDS fragment 装载次数 = (rh+g)/(rh·g)。
- 旋钮：kTiles 表（每 tile 一行：define 的 block 三元组 + 内定的
  waves/col_groups，加行即加实例）与文件顶部的 pad 常量（`kPad`/`kAPad`，
  SMEM 行以 float 计）；debug 打印 `-DDEBUG`。
- 已落地的结构性改动：`stage_c` 删除（strip 复用 A stage 或独立缓冲）、128×128 tile
  的二维波网格（col_groups 内定）。fragment 寄存器双缓冲（配对流水线）与 wave_live
  越界波跳过在 12-02 的重写中拆除。循环序现为 m → n → k：c 装载、A/B 装载与 store 全在
  m、n 循环内（c 起累加器 d=a*b+c、k 走完即落盘），k 最内层计算、沿 K 逐 slab 走（LDS
  一次装不下整条 K）。代价是每个 (m,n) 各自重装整块 slab——装载流量与 barrier 数
  ×(row_halves×groups)（128×64 tile 4×、128×128 tile 8×），这是《CUDA 指南》阶梯里
  共享内存分块的直排档；k 外层共享装载（原 blk 结构，装一次全 (m,n) 用）是高一级，
  要吞吐时升回去。store 只留 direct（12-02）：边缘谓词、out_slab、strip 全删，入口守卫
  m/n 必须是所选 tile 的倍数、d 行距 4 float 对齐——3000 行族（3000 非 128 倍数）从此
  被拒，要跑它们需恢复边缘路径或换 tile；k 仍任意（stager 补零）。顺带修掉直存地址漏
  `wave_col0` 的潜伏 bug（cg=1 时恒为 0 无影响；128×128（cg=2）此前会写错列，该路径
  从未被精度测试覆盖）。

## 2. 实测矩阵（2026-11-30，DCU）

> **2026-11-30 pod 变更警示**：本节与第 3 节的数字全部测自旧 pod
> （`crdnotebook-211966…-12555`）；当前 pod 为 `crdnotebook-212740…-10583`、
> 设备名 K500SM_AI，rocBLAS 2048³ 实测 30.56 TF，对旧盒记录的 13.1–13.7 TF
> 是 2.3×——pod（或卡型）换过，**旧 pod 的 TF 绝对值与 hipprof 计数不可跨盒比**；
> 比值结论同盒内自比仍可迁移。preset 四形状需在本盒重锚后再判 APAD 等新实验。

> **2026-12-01 状态补充（修正上方归因）**：同一 pod 后续观测到 rocBLAS 掉回
> ~15.3 TF——同轮 champion ieee 13.99、chain roof 4.51、基线 10.95，全部同比
> ~45–50%；census 与逐位数值不变（非代码回归）。这说明「2.3× = pod 换过」的
> 归因过强：30/15 两档可能只是同一张卡的时钟/功耗状态（热/功耗节流）或同卡
> 他租户（容器内不可见），旧盒 13.1–13.7 TF 与本轮 15.27 几乎重合。**测量纪律：
> 每轮以 rocBLAS 行为 canary（30 档 / 15 档），绝对 TF 只在同状态内比，比值是
> 唯一跨轮通货**——champion/rocBLAS 两状态下分别为 1.02× / 0.92×，平价结论在
> 两个状态下都成立。

2048×2048×2048（rocBLAS 13.1 到 13.7 TF，旧 pod）：

### 本盒（K500SM_AI）重锚，2026-11-30，20 次均值

| 形状 | rocBLAS TF（旧盒） | dense TF（旧盒） | 比值 | 旧盒比值 |
| --- | ---: | ---: | ---: | ---: |
| slot-rows-384 | 28.27（15.28） | 12.89（7.56） | 0.456× | 0.491× |
| slot-rows-192 | 19.56（11.61） | 8.78 | 0.449× | 0.435× |
| node-mix-384 | 15.58（7.94） | 4.29 | 0.275× | 0.372× |
| node-mix-576 | 7.72（4.10） | 2.15 | 0.278× | 0.275× |

### 本盒（gfx936，mistral pod）重锚，2026-12-01，20 次均值

> rocBLAS canary 48.88 TF——gfx936 档（≈gfx928 快态的 1.7×）。**主形状比值掉到
> 0.312×**：核 12.89→15.24 TF（+18%）而机器 +73%——结构税（LDS 冲突/装载停顿）
> 是吞吐无关的固定税，机器越快它占比越重。这把 P2（swizzle + route-A loader）的
> 预期收益按比例放大了；node-mix-384 反例（0.275→0.394）是占用受限形状，新卡
> 的调度余量喂饱了它。

| 形状 | rocBLAS TF | dense TF | 比值 | gfx928 快态比值 |
| --- | ---: | ---: | ---: | ---: |
| slot-rows-384 | 48.88 | 15.24 | 0.312× | 0.456× |
| slot-rows-192 | 39.04 | 10.34 | 0.265× | 0.449× |
| node-mix-384 | 21.01 | 8.27 | 0.394× | 0.275× |
| node-mix-576 | 10.80 | 3.20 | 0.297× | 0.278× |

P1（2×2 网格，`DPA4_DENSE_GRID=2`）首测（12-01，15-TF 档，同轮同状态对比）：

| 网格 | TF | 比值 | regs | LDS |
| --- | ---: | ---: | ---: | ---: |
| 1×8（默认） | 7.08 | 0.463× | 90 | 29184 B |
| **2×2（g2）** | 7.39 | **0.484×** | 90 | 29184 B |

**+4.5%**，regs/LDS 不变——champion 拓扑方向验证，但量级说明大头在 P2（swizzle +
loader）；g2 保持默认关闭，待 P2 后一并定去留。

判读：机器整体 ~1.8×；dense 绝对值 1.6–1.7×，跟机器走但增幅略输 rocBLAS。三条动作含义：
一是主形状 0.456×（构建版本以 `-DDEBUG` 打印的 `pad=` 为准，APAD A/B 改 `kAPad` 背靠背补）；
二是 w8/w4 两档在新盒需复核一次（改 kTiles 表重编译）；三是 **3000 行族掉到 0.275×**——
更多 CU 的机器上 144 块的 grid 更吃不饱，§5.2 #3 的 split-K 优先级上调。附带坑：本盒首轮
hipprof 的内层命令报 `ModuleNotFoundError: dmk`（未装），且旧版 hipprof.py 把陈年 pmc 文件
当本轮数据打表——两个都已在 §6 修正；本轮贴出的 conf 9.28% 那张表是旧文件产物，弃用。

同日 Triton 参照（本盒，`tools/triton_probe.py --sweep`）定案：**tl.dot 实际走矩阵单元**
（6b 计时后重扫 v_mma x3080/x2440；早先「无矩阵指令」两次判负全是探针自身 bug——
gfx928 助记符拼 `v_mma_*` 不含子串 `mfma`，且首轮扫描发生在计时核编译之前，两个
bug 叠加出了假阴性）。2048³ 最佳 64×64×32 w4 s2：**31.13 TF（1.021× rocBLAS）**；
模型主形状 144000×384×384 同配置 **31.06 TF（1.024× rocBLAS）**，且
`input_precision=ieee`（fp32-strict）同速（31.03 TF）。GROUP_M 栅格化两形状 ≤0.5%
（噪声内，B panel 本就驻 L2，判负）；深流水 s4<s3<s2 单调负（无 cp.async，纯负担）；
mask 税长条形 ~12%。推论两条：一是 **Triton 矩阵路径（31 TF）≈ 本 DUMMA 核
（12.89 TF）的 2.4 倍**——rocBLAS 与 Triton 用同一矩阵单元都拿 30+，差距在本核内
的 LDS 装载/占用结构，与机器无关；二是 Triton 在契约内（fp32-ieee）已达 rocBLAS
平价，稠密 GEMM 的「手写追赶 0.85–0.95×」目标被 Triton 直接越过——手核剩余价值
收敛到融合形态（§5.2 #2 epilogue 吸收）与 megakernel/DMK 线，APAD/转置实验降级
为 megakernel 线的 LDS 结构诊断。

数值门同日闭合（stage 9，冠军配置、真实形状）：对 `torch.mm` **逐位一致**（ieee
与 default 双零误差——default 也是真 fp32，本后端无 tf32 降低路径，`input_precision`
是无操作旋钮）；champion ieee 31.06 TF 复现。TTGIR/amdgcn 逆向（12-01）**修正一处
早先过度声称**：census 无 ds_read_b* ≠ 无 SMEM——TTGIR 明确 `local_alloc` 64×32
（A）与 32×64（B）的 SMEM 流水缓冲，且 **A stage 用 XOR swizzle**
（`swizzled_shared<{vec=2, perPhase=1, maxPhase=16}>`，B 为 maxPhase=1 不
swizzle）。Triton 对 bank conflict 的解法是 **swizzle 不是 padding**，正对上
§5.2 #5 的猜想；ds_read 的具体指令形态待全量 grep（census token 漏了 ds_read2
等变体）。结构对照与 slot 内层蓝图见 §5.4。

| 配置 | 比值 | TFLOP/s | regs | 结论 |
| --- | ---: | ---: | ---: | --- |
| (KT=8, WAVES=8) 交错版基线 | 0.643× | 8.81 | 57 | 记录基线 |
| (KT=16, WAVES=8) 交错版 | 0.646× | 8.57 | 53 | 噪声：屏障数不是瓶颈 |
| (KT=16, WAVES=2) | 0.383× | 5.06 | 144 | 判负：每 SIMD 1 波，同步装载打空 SIMD |
| (KT=16, WAVES=8) 动态索引版 | 0.129× | 1.76 | 62 | 判负：运行期 set 索引把 fragment 数组赶进 scratch |
| (KT=16, WAVES=8) 配对+双缓冲 | 0.646× | 8.45 | 90 | 恢复基线，双缓冲无增益 |

144000×384×384（模型主形状，rocBLAS 15.0 到 15.3 TF）：

| 配置 | 比值 | TFLOP/s | regs | 结论 |
| --- | ---: | ---: | ---: | --- |
| 交错版 | 0.495× | 7.56 | 未读 | 双缓冲要打败的数 |
| 配对+双缓冲 | 0.470× | 7.04 | 90 | 单次迭代读数；20 次均值 0.491×，与交错版持平，双缓冲的 -5% 是噪声，不回退 |

preset dpa4 全表（2026-11-30，20 次均值，tile 128×64）：

| 形状 | rocBLAS | WAVES=8 | WAVES=4 | 赢家 |
| --- | ---: | ---: | ---: | --- |
| slot-rows-384（144000×384×384，K=384） | 15.28 TF | 0.491× | 0.464× | 8 波 |
| slot-rows-192（144000×192×192，K=192） | 11.61 TF | 0.361× | 0.435× | 4 波 |
| node-mix-384（3000×192×384，K=192） | 7.94 TF | 0.217× | 0.372× | 4 波 |
| node-mix-576（3000×64×576，K=64） | 4.10 TF | 0.148× | 0.275× | 4 波 |

最优波数随 K 深度分裂：浅 K（每块的装载链占总时间比例大）用装载比 0.75 的 4 波，
深 K（循环长，占用重新占优）用 16 波/CU 的 8 波。规则曾内建于入口
（`waves = k >= 384 ? 8 : 4`），随 tile 实参的撤回一并移除：waves 现由
kTiles 表按 tile 内部确定，换档 = 改表重编译。

2026-11-30 二次全表（分派规则生效 + 128×128 tile 首测）：

| 形状 | 默认（K 分派） | TILE=128 | 结论 |
| --- | ---: | ---: | --- |
| slot-rows-384 | 0.462× | 0.490× | 分派给 8 波，回到 0.49 档（±6% 运行间噪声）；128×128 持平 |
| slot-rows-192 | 0.424× | 0.361× | 分派给 4 波，对 8 波 +17% |
| node-mix-384 | 0.372× | 0.218× | 分派给 4 波，+71% |
| node-mix-576 | 0.274× | 0.149× | 分派给 4 波，+86% |

128×128 tile 在全部四个形状上与 128×64 打平或更差。解释：这四个形状 compute-bound
（HBM 下限 1.3 ms 远小于实测 6 ms），stage AI 的 +54% 只有在 HBM 受限时才兑现；
瓶颈在装载等待与屏障（mfma 利用率约一半），tile 加宽不解耦任何等待。结论：tile
保持 128×64 默认，128×128 实例保留作 HBM-bound 形状的备选；hipprof 的 --pmc 前缀
被 argparse 劫持成 --pmc-type 的解析 bug 已修（allow_abbrev=False + 显式 mode 旗标）。

其余形状（交错版）：512³ 0.369×、1024³ 0.536×、2048×512×2048 0.425×，块数装不满
机器（16、128 块），不作为调优口径。模型 gemm 族合计 344.1 ms / 28.2%（289 次
mm/bmm，2.78 TFLOP，族均值 8.08 TF）；逐形状归因用 profile 脚本的 `--bmm-attribution`
（`tests/deepmd/profile/test_dpa4_inference_profile.py dpa4 --bmm-attribution`，归因进 summary）。

## 3. 资源账

hipprof 实测（2026-11-30，`tools/hipprof.py`，144000×384×384、10 次迭代、w8）：
Gflops（hipprof 口径）2034、**ALU% 62.99**、LDS ops 14850000、**bank conflict
15.67%**、L2 hit 78.37%、vgpr 90、scratch 0。三条判读：一是 ALU 62.99% 偏高，
64 位地址算术（每条 global/LDS 访问的 long 乘加）是主要嫌疑，DPA4 全部 dense
形状的元素数都小于 2^31（最大 55.3M），索引算术可换 int32——**2026-12-01 已落地**
（DenseGemm/stage_block/write_chunk/dense_body 全 int32，入口显式 2^31 范围门）；
二是 bank conflict
15.67% 实锤，且 16B 对齐（stride 必须是 4 的倍数）使 A stage 的 16 行最多只能
得到 8 个不同 bank 起点，2-way 冲突是结构性的，缓解有两条候选路：
du_mma 的 col_major A fragment（`grep -n "col_major" /opt/dtk/include/du_mma.h`，
已见 k4 特化，k8 待核）与本轮落地的 A 侧 stride 18（`DPA4_DENSE_APAD=2`，
行起点 16 个 bank 全不同，行仍 8B 对齐，staging 写退化为两个 float2）；
三是 L2 hit 78% 低于预期 90%，次要。DUMMA 手册表 3.1 另给出一个吞吐杠杆：
gfx928 支持 **tf32 m16n16k8**（精度契约外，需精度评估后另立决策）。注意
hipprof 的开销：node-mix 小形状在采样下慢 10 倍（0.15 → 1.5 ms），小形状的
采样数字只看比值不看绝对值。preset 混合采样下 w4 的 bank conflict 7.45%、
w8 7.66%，与单形状的 15.67% 都是 w8 的 A 装载冲突方向。

### 3.1 存储层次逐元素链

每个元素被读的次数（144000×384×384，KT=16、WAVES=8）：

| 元素 | HBM | L2 | SMEM | 寄存器 | mfma |
| --- | ---: | ---: | ---: | ---: | ---: |
| a[m,k] | 1 | 6（x 块数） | 6（每块 stage 一次） | 1（自己的波） | 1 |
| b[k,n] | 1 | 1125（y 块数） | 1125 | 8（波数） | 8 |

A 链全程零放大；B 的 1125× 是 y-grid 固有（B 片合计 588 KB 在 L2 常驻扛住）、8× 是
波切分固有。该形状 HBM 663 MB 对 3.1 ms 计算下限有 1.3 ms 余量，瓶颈在矩阵单元利用率
（约一半）。

### 3.2 SMEM 复用账，以及一重更正

| stage | 占 LDS | 复用倍数 | 判定 |
| --- | ---: | ---: | --- |
| A stage（2 缓冲 20.5 KB，70%） | 1× | 每字节只被自己的波读一次 | 见下 |
| B stage（2 缓冲 8.7 KB，30%） | 8× | 每字节被 8 波各读一次 | 健康：复用 = 波数 |

更正一处早先的结论：A stage 复用 1× 曾经被当作「纯过路费，可以直读 global 删掉」，
这是错的。SMEM 层承担两重职责：数据复用之外还有访问质量，它把 global 侧的跨步读
变成 float4 合并读、把 global/L2 长延迟解耦成 LDS 短延迟。fragment 直读 global 保留
A 侧那一点复用收益，丢掉整个访问质量：每条装载吃 global/L2 长延迟，且 fragment 形状
的 global 读按 16 行 × 8 列散布（行距 lda），合并度远低于 staging 的打包读。实测前
已从机制上判负并撤回。

推论：「SMEM tile 是寄存器 tile 的几倍才算好利用」这个问题要分操作数回答。B 侧
复用 8×（等于波数）达标；A 侧 1× 不达标，但解法是让 loader 的约束消失（见 5.3），
而不是删掉这一层。

### 3.3 寄存器账

每 lane：累加器 8 fragment × 4 = 32、fragment 双缓冲 2 set × 2 step × (1 A + 4 B)
× 2 = 40、staging 8、其余为地址与循环（实测 w8 90、w2 144、交错版 53）。gfx928 每
SIMD 64 KB，4 波/SIMD 在 90 regs 下成立（23 KB ≤ 64 KB）。

## 4. 判负与撤回的路线（含机制，防止复发）

| 路线 | 机制 | 结果 |
| --- | --- | --- |
| WAVES=2（每波 64×64） | 占用 16 → 4 波/CU，每 SIMD 1 波，同步装载打空 SIMD；装载比 0.375 的收益盖不住 | 0.383×，判负 |
| fragment 直读 global | 丢掉 SMEM 的访问质量职责（合并 + 延迟解耦），换 1× 复用的微小收益 | 机制判负，未实测 |
| KT=32 | LDS 53 KB → 1 块/CU，占用减半 | 未实测，先判负（KT=16 已证明屏障不敏感） |
| bf16 / tf32 | 换矩阵单元吞吐 | fp32 checkpoint 契约外，不做 |
| Triton `tl.dot` 当稠密 GEMM 引擎 | ~~不降 mfma~~ **修正定案：走 v_mma 矩阵指令**（6b 重扫 v_mma x3080/x2440；早先判负是探针拼写 bug + 扫描时机 bug 的叠加假阴性）；64×64×32 w4 s2 在 2048³（31.13 TF）与模型主形状（31.06 TF）均 **≈1.02× rocBLAS**，ieee（fp32-strict）同速 31.03 TF；BK=64 全军 OutOfResources；GROUP_M ≤0.5% 判负；s4<s3<s2 | **判定翻转为「可用且达平价」**。独立 GEMM 由 rocBLAS/Triton 承担；手核收敛到融合形态（§5.2 #2）与 megakernel/DMK；纯替换 rocBLAS 收益 ~2% 不值，真收益在融合（吸收 37–74 MB 缩放往返） |

编译陷阱两记，防止复发：`__launch_bounds__` 与 `hipLaunchKernelGGL` 都按逗号切参，
模板实参必须写成命名空间级常量；fragment 数组被运行期值索引会进 scratch（寄存器
数值不涨但每条 mma 过内存），set 索引必须是字面量。

## 5. 剩余优化点（推导，按先验排序）

### 5.1 已实现待测

| 点 | 机制 | 预期 |
| --- | --- | --- |
| A 侧 stride 18（`kAPad = 2`，改源码重编译） | 行起点 16 个 bank 全不同（gcd(18,32)=2）vs 现在的 8 个；A 行仍 8B 对齐，du_load 的 b64 装载不破；代价是 A staging 写从 1×float4 变 2×float2 | bank conflict 15.67% 显著回落；比值赢则留、平则弃（精度门 14 项兜底） |
| 128×128 tile（kTiles 第 4 项 {128,128,8,8,2}，已编入） | stage AI 21.3 → 32.8 flop/B；8 波 4×2 二维网格（CUTLASS 默认 WarpShape 32×64 的直译）；SMEM 28.7 KB → 2 块/CU 不变 | 主形状 0.495× → 0.6 到 0.7×，若利用率持平 |
| 128x64 的 waves=4（改 kTiles 表重编译） | 装载比 1.25 → 0.75，占用 16 → 8 波/CU | 两端已测，中间点补全曲线 |

### 5.2 未实现，推导出的新点

| # | 点 | 机制 | 前提与代价 |
| --- | --- | --- | --- |
| 1 | 形状分派启发式 | launch 内按 (M, N, K) 选 tile 与波形状。K 深度规则实现过（waves = k>=384 ? 8 : 4），已收敛为 kTiles 表内定 waves/col_groups（分派 = 改表重编译）；tile 维度（128×128 对哪些形状赢）待 128×128 的 preset 数据 | tile 维度待测 |
| 2 | epilogue 融合进 slot 段 | 累加器落地前附加逐通道 scale / bias / 残差（CUTLASS epilogue visitor 的思路）：slot GEMM 后的缩放 pass（每块 37 到 74 MB 往返）被吸收 | DPA4 槽位段确认融合形态后做；需要 kernel 加一个 epilogue 参数 |
| 3 | 3000 行族的 split-K | M=3000、N=384 时 grid 只有 144 块，装不满机器；K=384 分 4 份到 2288 块，用部分和归约（原子加或二阶段）换占用 | 归约的正确性成本；这些调用单次 0.06 到 0.2 ms，收益取决于归因 |
| 4 | 128×128 tile 的 3-stage SMEM 流水 | KT=8 时 20.7 KB/2 stages，3 stages 31 KB 仍 2 块/CU；全局预取加深一拍 | 只在该 tile 上有意义 |
| 5 | DTK du_mma 的 swizzle 取片变体 | `grep -i swizzle /opt/dtk/include/du_mma.h`，若厂家提供带 swizzle 的装载，pad 可换成 XOR | 一条命令核查；pad 已修冲突，收益有限 |
| 6 | launch 热路径的 getenv 缓存 | 每次 launch 两个 getenv，约 0.2 μs；292 次调用合计 60 μs/步 | 微优化，顺手做 |
| 7 | megakernel 兑现 | gemm 族的 megakernel 份额用本核跑；融合省下的 pass 数与 GEMM 半速的净账在 C7 线结算 | **已删（2026-12-01）**：持久化 GEMM（`include/dmk` + `python/dmk` + 全部测试）在 gfx936 上 launch 失败，维持成本高于残余价值；megakernel 线的 GEMM 内层由本核与 Triton 底座承担，`ops/state.h` 的页/槽契约保留 |

### 5.3 明确不做

fragment 直读 global（见 4）；bf16/tf32（契约外）；3000 行族之外的占用调优；
K=384 的 split-K（块数已够）。

### 5.4 Triton champion 结构逆向（TTGIR/amdgcn，2026-12-01）

`--dump-ir` 的 champion dump 反推出的结构，是 megakernel/DMK GEMM slot 内层的
写法蓝图（对照对象：本核默认实例）：

| 维度 | 本核 128×64_w8 | Triton champion 64×64 | 判读 |
| --- | --- | --- | --- |
| warp 网格 | 1×8（每波 16×64 条带，4 累加器） | **2×2（warpsPerCTA=[2,2]，每波 32×32，4 累加器）** | A 行/B 列在 warp 对间共享，每波操作数流量减半；本核 128x128 实例的 COL_GROUPS=2 已有此形态，默认实例没有 |
| SMEM 布局 | 行 padding（PAD=4） | **XOR swizzle**（vec=2, perPhase=1, maxPhase=16，A；B 不 swizzle） | 工业解法是 swizzle；本核受限于 du_load_matrix_sync 只收裸 ldm，§5.2 #5 的厂家 swizzle 变体 grep 升为必查项 |
| k 深度 | KT=16 | BK=32 | 同量级 |
| 流水 | SMEM 双缓冲 + regs 预取 | num_stages=2 浅双缓冲，7 barrier | 同思想 |
| 装载 | du_load_matrix_sync（DTK 固定映射） | per-lane dwordx4（sizePerThread=[1,4]：A 取 4 连续 k、B 取 4 连续 n） | 全并合 16B；路线 A（直写 fragment 寄存器）需按 amdgcn 地址式重排 |
| 指令 | du_mma_sync（m16n16k8 fp32） | v_mmac_16x16x8_f32，A/B 各 2 vgpr、4 vgpr 累加器 | 同指令族；k8 片的 DUFragmentBase 应为 `<float, 2>` |

逆向产物三件：swizzle 参数（可手排）、2×2 warp 网格、per-lane dwordx4 装载模式。

### 5.5 路线 A 实施顺序（champion 蓝图落地，2026-12-01 定）

目标不是独立 GEMM 追 Triton（已定案由 rocBLAS/Triton 承担），是把 champion 的
结构证据移植进手核与 megakernel/DMK slot 内层。关键认知：`v_mmac` 操作数 lane
映射硬件固定，champion 的 `ds_read2` 与本核 `du_load` dump 是**同一映射的两个独立
解码器**；本核 stage 无 swizzle，故本核 ISA 表直接给出干净的 lane→元素逻辑映射，
无需反推 Triton 的 XOR 公式——swizzle 两侧自排，公式自推导。

| 阶段 | 内容 | 判据 |
| --- | --- | --- |
| P0 | analyze_isa `-S` 表：census + du_load 的 ds_read 宽度与 lane 映射解码 | 拿到 vendor 映射（P2 的输入）。工具侧终通：5 个 kernel label 直出；切片改为「kernel 标签之间」——列 0 还有 `; %bb.` 与 `.LBB` 标记，「下一列 0 行」切法会清空全部区间 |
| P1 | 2×2 网格（col_groups 由 kTiles 内定；128x64 上单独 g2 需改表重编译）：装载比 1.25→1.00，同 fragment/LDS | **已测：+4.5%（0.463→0.484×，同 15-TF 档），regs/LDS 不变**；待 P2 后定去留 |
| P2 | 路线 A loader：绕过 du_load_matrix_sync，per-lane 写 `frag.x[]` + 自推导 swizzle（staging 写与 fragment 读两侧，编译期开关） | 精度门 14 项；冲突率 → ~0；主形状比值 |
| P3 | B 侧按需：champion 的 B 不 swizzle（[4,16] 读 4 连续 n 天然无冲突），先核对本核 B 形态再决定 | 仅当 P2 后 B 侧仍见冲突 |
| P4 | KT=32 / 流水深度复评（champion BK=32 s2），然后 slot 移植（持久化框架的 GEMM 内层） | LDS 预算与占用复核 |

成功判据：主形状同机器状态 ≥20 TF（现 12.89，champion 同态 31）；测量纪律照旧
（rocBLAS canary 分档，比值跨轮）。
四项待办 12-01 已全部落定：

1. **ds_read 全量**：champion 共 40 条，全部 `ds_read2_b32` 双偏移形态（同一基址
   {+0,+32} 与 {+64,+96} 成对），零 b64/b128 fragment 读。swizzle 的代价即在此：
   每 2 元素操作数两条 b32（我们 b64×1 + 15.67% 冲突 vs Triton 两条 b32 + 0 冲突）。
2. **DUFragmentBase（路线 A 绿灯）**：`storage_element_type x[num_storage_elements]`
   **public 成员**、`__align__(8)`——fragment 就是裸寄存器数组，可直接写
   `frag.x[0..1]`；操作数宽度由 `v_mmac` 实证为 2 vgpr（A、B 各 2 float/lane），
   累加器 4 vgpr（float x[4]）。`du_mma_sync` 吃的正是这些寄存器，谁装进去无所谓。
3. **厂家 swizzle 变体：不存在**（`grep -i swizzle /opt/dtk/include/du_mma.h` 无
   匹配）——§5.2 #5 关闭：pad 是 du_load 体系内唯一手段，swizzle 必须走路线 A 自排
   （staging 写与 fragment 读两侧都自己排）。
4. **装载地址数学全解**（champion.amdgcn 150-230 窗口）：A 装载线程网格 [8,8]
   （8 m 行 × 8 个 k 四元组），每 lane 两条 dwordx4（各 4 个连续 k），分别落在
   m 与 m+16（16 行间隔，8 行/波 × 2 × 4 波 = 64 行 ✓，A stage 行距 = BK=32）；
   B 装载网格 [4,16]（4 k 行 × 16 个 n 四元组），每 lane dwordx4（4 个连续 n），
   第二条在 +4 k 行（4 行/波 × 2 × 4 波 = 32 行 ✓，B stage 行宽 64，基址 s23<<6）。
   全部 16B 合并，无跨步。这份映射就是自写 loader 的完整规格。

## 6. 与 rocBLAS 的差距定位方法

计数器先于改动（本轮两个判负都是无计数器推的学费）。DTK 26.04 的计数器工具是
**hipprof**（`hipprof --pmc <launch command>`，DTK 26.04 hipprof 使用手册 2.4 节），
`tools/hipprof.py` 包装了它：运行启动命令、找并解析 `pmc_results_<PID>.txt`、
按核聚合后打印调优所需的全部数字。

```bash
python3 tools/hipprof.py -- python3 tools/compare_gemm.py --preset dpa4 --iterations 5
python3 tools/hipprof.py --pmc --kernel-name launch -- \
  python3 tools/compare_gemm.py --shape 144000x384x384 --iterations 5
python3 tools/hipprof.py --pmc --json /tmp/dense_pmc.json -- \
  python3 tools/compare_gemm.py --shape 144000x384x384 --iterations 5
```

（`dmk.scripts.bench_gemm` 的旧形式在当前盒上报 `ModuleNotFoundError: dmk`——那个包没装；内层命令一律用
`tools/compare_gemm.py`，同参数同形状。2026-11-30 另修 hipprof.py 一个坑：被测命令秒挂、无新
pmc 产物时，旧版会把目录里陈年 `pmc_results_*.txt` 当本轮数据打表——现在明确拒绝并点名旧文件。）

hipprof --pmc 的逐 kernel 指标（手册表 2.1/2.2）与判读：

| 指标 | 判读 |
| --- | --- |
| kernel time (s) | 分母；与 compare_gemm 的 ms 对照 |
| performance (Gflops) | **逐 kernel 实测吞吐**，对 rocBLAS 的比值就是剩余差距 |
| processed ALU instructions (%) | VALU 负载；高而 Gflops 低 → 内层走了标量路径 |
| shared memory operation | LDS 操作量，对照装载链设计值 |
| shared memory bank conflict (%) | 大于 1% → padding 方案失效 |
| L2 cache hit rate (%) | 144000×384×384 应在 90% 上下（B 片 588 KB 常驻） |
| vgpr count / scratch size | 静态寄存器与溢出；scratch > 0 即溢出，解释静默变慢 |
| --pmc-read / --pmc-write | 追加 L2 读/写请求数与字节（B 片直读实验的 L2 账用） |

`--kernel-name launch` 滤掉 rocBLAS 等无关核（按 mangled 名子串匹配 gemm::launch<...>）；`--pmc-type 3` 出 CSV。
静态侧的指令混合（mfma/ds_read/scratch 计数）用 `tools/analyze_isa.py`（原名
gemm_isa.py，2026-12-03 改名并泛化），与这里的
动态数字互补：静态回答发了什么指令，动态回答实际等在哪。2026-11-30 修通三处：
其一，unbundler 的 `-targets` 不再猜（`hipv4-gfx928` 这类短串被 bundler 判
unknown target triple），改为从产物头部直接读出真实 bundle ID（如
`hipv4-amdgcn-amd-amdhsa--gfx928`）再解包；其二，gemm.cpp / grid_pair.cpp 把
host-only 头（torch 全家 + cusparse.h 依赖）挡在 `__HIP_DEVICE_COMPILE__` 外，
device-only 编译不再需要 torch 头树；其三，统计表加宽度列——ds_read / ds_write
的 b128/b64/b32 分桶与 global x4，正是 A 装载质量要看的数字。顺带修了编译
全失败时 `basename(None)` 的崩溃。unbundle 出的产物比源码旧时会警告（分析
的是旧代码）。2026-12-02 再修两处计数器误读：`scratch` 改为只数真实
scratch_(load|store) 指令（旧子串匹配把每核 metadata 里的 ScratchSize 行当成
了 4 条/核的假溢出，与 hipprof 的 scratch=0 矛盾）；统计改逐行取操作码全名
匹配，成对 LDS 访问（ds_read2_b32、ds_write2_b64 及 st64 变体）单列成
rd2/wr2 桶，不再混进单个 b32 的宽度计数——回归钉在
tests/python/test_analyze_isa_stats.py。2026-12-03 工具泛化：`--source` 从两个
固定枚举改为「shorthand 或任意 HIP 源文件路径」，kernel 识别改结构判据——
.s 里入口以 `s_endpgm` 收尾、普通设备函数以 `s_setpc_b64` 返回，任何程序
无需再维护符号名单（`dense_kernel` 那次名单过期教训的根治）；`--kernel REGEX`
可选过滤；unbundler 的产物搜索按源文件相对路径推导。

## 7. 复现

```bash
python3 setup.py build_ext --inplace
python3 tests/run_python_tests.py --dcu -k dense          # 精度门（14 项）
python3 tools/compare_gemm.py --preset dpa4 --iterations 20   # 模型四形状
python3 tools/gemm_autotune.py --preset dpa4 --iterations 20  # tile 扫描（block 形状）
python3 tools/compare_gemm.py --shape 144000x384x384 --iterations 1  # regs/LDS/pad 打印需 -DDEBUG 构建
```

目标线：144000×384×384 从 0.495× 起步，0.85 到 0.95× 为现实上限；1.0× 需要
Tensile 级的手调内层，预期收益折算后另立决策。eager 模型路径的稠密 GEMM 本来
就是 rocBLAS，本核的兑现点在 megakernel/DMK 槽位段与 fused addend 形态。

## 8. 对照《CUDA 矩阵乘法终极优化指南》的阶梯

MegEngine 的 SGEMM 指南（zhihu p/410278370）给出六级阶梯，逐级对照本核：

| 指南阶段 | 本核状态 |
| --- | --- |
| 每线程 4×4 微 tile + SMEM | 对应每波 4 个 m16n16 fragment（矩阵单元版微 tile），从第一版就有 |
| 128×128 分块 + 占用调优（block 256 线程、≤128 regs、SMEM ≤32K、16 warps） | 128×128 tile 已实现：w8 4×2 网格、约 110 regs、28.7 KB、16 波/CU，与指南建议的资源分配一致 |
| LDS.128 向量化 SMEM 读 + A 转置进 SMEM | staging 写是 float4；fragment 读走 du_load_matrix_sync，向量化宽度未验证。待做：`analyze_isa.py --dump` 数 ds_read_b64 与 b32 的比例，偏低则 A stage 转置是一条新杠杆 |
| 双缓冲预取（global→reg→smem ping-pong + fragment 双缓冲 + micro-benchmark 探延迟） | 全部实现：stage 双缓冲、regs 预取、set 0/1、配对流水线。micro-benchmark（量 LDS 与 global 的实际拍数）未做，流水深度决策还靠假设 |
| 成绩线 | 指南 80% → 97.5% cublas；本核 0.49 到 0.65× rocBLAS |
| LDGSTS（cp.async） | CDNA1 无 async copy，寄存器中转是本架构的正确做法，未漏 |
| SASS 调优（maxas：寄存器 bank 排布 + reuse cache） | CDNA 无成熟汇编器；mfma 的操作数 vgpr bank 排布是真实调优点，DUMMA 手册可查，列为极限手段 |

差距定位：指南 1 到 4 阶段的手段在本核全部落地，其成绩线是 97.5% cublas，本核只有
0.49 到 0.65×。两个解释：一是指南的核是 SIMT FFMA（每线程微 tile 的 FMA 链），本核
用矩阵单元，同步的 LDS fragment 装载（每 mma 摊 1.25 或 0.75 次）是 mfma 形态特有的
税；二是指南第 4 阶段最后的 prefetch 结构（128×128 加双缓冲）在本核尚未实测。动作
按序：先跑 128×128 的 preset 与 analyze_isa 的 ds_read 宽度检查，再决定是否做 A stage
转置。
