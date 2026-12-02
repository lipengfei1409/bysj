# DCU 上测试并 profile 现有 Triton kernel 的方案

对象是两套 Triton kernel：

1. **本仓库的**：`kernels/linear/linear.py`（冠军配置 64×64×32 w4 s2 g2，gfx928 pod 实测
   1.02–1.03× rocBLAS，**gfx936 未重锚**）。
2. **deepmd 自带的**：`deepmd/pt_expt/kernels/triton/sezm/` 全家，由 `DP_TRITON_INFER`
   分级启用（0=纯 eager，1=无表通用 kernel，2=查表融合栈，3=fp16x3 拆偿 GEMM）。
   关键事实：`tile_configs.py` 按 **CUDA GPU 名**建内置表，DCU（`BW`/`K500SM_AI`）
   没有条目 → 每个 key 都落到"正确但未调优"的保守默认。

测量纪律（gemm.md 的教训，全程适用）：同 pod 的 rocBLAS 有 30/15 两档状态，
**每轮以 rocBLAS 行为 canary，绝对 TF 只同档可比，比值是唯一跨轮通货**。

## 1. 测试：三级数值门

### L0 单元级（我们的 linear）

已有 `tests/dcu/test_triton_linear.py`（EVEN/masked/bias/模型形状 144000×384×384）。
补两类：非整除 K 的模型形状（如 3000×192×383 之类的人为边角）与 F>1 通道（FocusLinear
包装出现前的预演）。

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

## 2. Profile：三层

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

Triton kernel 名带 `sezm_triton::` 前缀，可直接按行归因。 losers 的判读口径
沿用 gemm.md §3：ALU% 偏高查 64 位地址算术、bank conflict 查 swizzle、
L2 hit 查栅格化。

### P3 端到端（模型归因）

同帧前向，`DP_TRITON_INFER=0/1/2` 各跑一次 + rocprofv3（或 torch.profiler），
出 per-kernel 时间表 diff；总时长变化按 kernel family 拆账。

## 3. 可修改的地方（按预期收益排序）

| # | 位置 | 改什么 | 为什么 |
| --- | --- | --- | --- |
| 1 | deepmd `tile_config_data.py` | **给 DCU 建表**：在 DCU 上跑 sweep（§P1），`merge_tile_configs.py` 把赢家按 `torch.cuda.get_device_name()`（`BW`/`K500SM_AI`）并入 | DCU 现在每个 key 都走保守默认；这是 level 2 的前提，也是最高价值单项 |
| 2 | deepmd level 3（fp16x3） | gfx936 上跑数值+计时：mixing-stack GEMM 换 fp16x3 拆偿 | 本机 fp16:fp32 矩阵吞吐 ≈ 6×（rocBLAS 实测 6.22×），若 fp64 验证过，收益量级最大 |
| 3 | `kernels/linear/linear.py` | tile 重锚 gfx936：BK=64 / 深流水候选（fp16 lane 双倍字节红利） | 冠军是 gfx928 的；gfx936 矩阵单元吞吐翻倍档 |
| 4 | 同上 | B 读法 A/B 测：W^T stride vs 自然 NN（ChannelLinear 变体天然给 NN） | 转置读法在 gfx936 的代价未测 |
| 5 | 同上 | masked 尾块：EVEN 主体 + 仅尾块 masked（长条形 ~12% VALU 税，gemm.md） | 144000×384×384 这类整除形状已走 EVEN；非整除形状吃全 masked |
| 6 | 同上 | grid projector 的 `(N,C,G)→(N,G,C)` 输出转置融进 epilogue | 省一次独立 kernel |
| 7 | deepmd `so2_block_gemm.py` | BN=64 constexpr（docstring 自注 N=192 的 pow2 ~25% 浪费）；扫 BN=48/96 候选 | 表键覆盖后这是下一层 |
| 8 | our linear / sezm 通用 | GROUP_M 栅格化在 gfx936 复测（gfx928 上 ≤0.5%，噪声内） | 80CU/更大 L2 下可能翻正 |

## 4. 顺序

1. L1 + L2 数值门先跑通（DCU 上 deepmd kernel 是否成立是一切的前提）；
2. P1 sweep + P3 归因，确定钱在哪个 family；
3. 按 §3 表落改动，每项以 canary 纪律复测比值；
4. 表建好（#1）后再碰 BN/尾块这类 kernel 体改动（#5/#7）。
