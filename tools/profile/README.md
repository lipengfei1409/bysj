# DPA4 热点分析：三种场景 + 体系轴 + 经典势参照

> 注：入口是 [run_profile.py](run_profile.py)，一个脚本四种模式：`direct`（单卡 DeepMD 直推）、`single`（单卡 LAMMPS）、`multi-rank`（多卡 LAMMPS）、`baseline`（经典势物理参照），每模式最多四个 case（`fe-plus`、`w-plus`、`ni-plus`、`water-plus`），`--systems fe,w,ni,water` 选择子集。[run_profile.sh](run_profile.sh) 一键启动并配好环境：`bash tools/profile/run_profile.sh {direct|single|multi-rank|baseline}`。

所有体系走同一个模型，默认 Plus（融合最不利变体：CF=64/lmax=4/rank-2 径向），换模型用 `--model-file`/`--pt2`；三金属同是 3000 原子但邻居密度拉开体系轴：Fe BCC 64 条定向边/原子、W BCC 58、Ni FCC 78、水 60.6——覆盖 58–78 的边密度带宽，供 megakernel 判断的 F 轴（体系可迁移性）使用。Fe 用 `10×10×15` 个 BCC 晶胞（2.8665 Å），W 用 `10×10×15` 个 BCC 晶胞（3.165 Å），Ni 用 `5×10×15` 个 FCC 晶胞（3.52 Å，每胞 4 原子）；三者各 3000 原子。water 使用 1000 个完整水分子。单 rank 默认 `--replicate 1,1,1`。多 rank 采用弱扩展，自动扩胞使全局原子数为 `3000 × rank 数`，即每 rank 平均拥有 3000 原子，不含额外的 ghost 原子；LAMMPS 域分解后的实际 owned 数量可能有差异。

默认 2/4/8 rank 分别使用 `--replicate 1,1,2`、`1,2,2`、`2,2,2`，全局各为 6000/12000/24000 原子。多 rank 手动指定 `--replicate` 时，其乘积必须等于 rank 数；可见 GPU 不足时直接报错，不再自动降低 rank 数。

Fe 数据按基础原子数命名，旧 3456 原子的文件不会被默认配置复用；已有运行结果也须匹配当前全局原子数才跳过，因此旧的全局 3000 原子多 rank 结果会重跑。`--fe-cells 8` 会把 Fe 基础输入改为 1024 原子，此时 Fe 的名义每 rank 规模也相应改变。W/Ni 的晶胞数固定为上述默认值，`--fe-cells` 只影响 Fe。

w/ni 的 `.data`/`.npz`/模板由 `run_profile.py` 首次运行时生成（`w_bcc_3000.*`、`ni_fcc_3000.*`），与 fe 的生成路径相同：直推和 LAMMPS 共用同一几何。

从项目根目录执行下面命令。三种场景均测试原始 DeepMD：直接模式调用 `deepmd.infer.DeepPot`，由 DeepMD 自动选择 `pt` 或 `pt_expt` 等后端；LAMMPS 使用 DeepMD 导出模型及 C++ 后端。测试入口不导入本仓库模型适配器，也不加载本仓库 HIP 算子扩展。这里分析热点，不计算加速比；采集墙钟耗时包含 profiler 开销。

## MPI 构建：单卡与多 rank 共用

多 rank 必须使用 MPI 版 LAMMPS，并让 DeePMD 的 Python 算子库、C++ 后端和插件使用同一套 MPI。串行 LAMMPS 被 `mpirun -np 8` 启动时，会变成八个独立的 rank 0，可能全部挤到 GPU 0；设置 `LOCAL_RANK` 不能修复串行构建。

在已加载 DTK、激活原 DCU PyTorch 环境的服务器项目根目录执行：

```bash
MPI_PREFIX=/opt/mpi bash tools/build-dcu.sh clean lammps python cxx plugin env
source /root/private_data/lipengfei/deepmd-rocm-env.sh
```

[构建脚本](../build-dcu.sh) 默认启用 MPI，所有组件明确指定同一前缀的 `mpicc`、`mpicxx` 和 `mpirun`，缺少 MPI 时直接失败，不退回 STUBS。构建目录分别带 `build-deepmd-mpi`、`build-python-rocm-mpi`、`build-cxx-rocm-mpi`。每次 `lammps`、`python`、`cxx` 构建前自动清理对应类型的旧 build；`clean` 阶段额外清理源码根目录通用 `build` 和 DeePMD 的 `source/build`。清理先校验整组绝对路径，只允许源码根目录或 DeePMD `source` 下的 `build/build-*`，拒绝符号链接、安装目录、源码和模型目录。不要并发运行 clean/build。单独执行 `clean` 后，editable Python 包需要重新执行 `python` 阶段才能恢复构建产物。

默认 `MPI_CHECK_RANKS=1`，直接启动 LAMMPS 做 `processors 1 1 1` 检查，不要求双 rank slots，适合单卡容器。单 rank 检查不证明多 rank 通信；需要时显式运行 `MPI_CHECK_RANKS=2 bash tools/build-dcu.sh plugin`，它会用同一套 MPI 启动双 rank 并要求 `processors 2 1 1`。这两种启动检查都不加载模型、不使用 GPU，失败即停止，不自动降级。安装路径保持不变，同一套 MPI 版安装支持 `single` 与 `multi-rank`。PyTorch 和目标 GPU 未变时，本次 MPI 重建本身不要求重新 freeze 模型。

构建和运行环境均不再强行设置 GPU 可见性；未指定掩码时使用系统默认设备，已指定时保留原值，兼容单卡容器。八卡 profile 前确认现有 shell 没有遗留单卡掩码：

```bash
export HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
bash tools/profile/run_profile.sh multi-rank --gpu-ids 0,1,2,3,4,5,6,7 --systems fe,w,ni
```

## 附带的水体系输入

已提供 [water_spce_4500.npz](water_spce_4500.npz)，由相邻 LAMMPS 仓库的 `examples/rdf-adf/data.spce` 转换而来。包含 **4,500 个原子／1,500 个水分子**，输入文件的类型顺序为 `O,H`（O=0，H=1）；直接推理可用 `--input-type-map O,H` 显式声明（或使用 generate-data 产物内嵌的 `type_map`），按实际模型类型顺序重映射，因此也可用于包含 O/H 的多元素 OMol 模型。它是自动扩胞的基础输入，不限制最终 profiling 原子数。

| 数组 | 形状 | 类型 |
| --- | --- | --- |
| `coords` | `(1, 4500, 3)` | float64 |
| `atom_types` | `(1, 4500)` | int32 |
| `cells` | `(1, 9)` | float64 |

周期盒边长为 `35.50635 × 35.50635 × 35.44719 Å`。转换使用 full-style 的真实 xyz 列，忽略尾部 image flags；平移盒原点到零并周期折回，不改变周期几何。来源 `lammps/examples/rdf-adf/data.spce`（sha256 `8d29107…490101`，转换后 NPZ sha256 `f703c41…ca0f9d`）；最小像 O–H 键长 0.99992–1.00002 Å，与 SPC/E 平衡键长一致。NPZ 只保存模型需要的几何与类型，不含键角拓扑、电荷和速度；LAMMPS 仍直接读取原始 `data.spce`。

如需固定 36,000 原子的 NPZ，可从项目根目录生成：

```bash
python3 tools/profile/test_dpa4_inference_profile.py generate-data \
  --input-npz tools/profile/water_spce_4500.npz --replicate 2,2,2 \
  --output-npz /tmp/water_spce_36000.npz
```

扩胞生成的新 NPZ 会保留原类型编号，并将源输入的元素顺序写入 `type_map` 数组，因此生成文件单独复制后也可按模型顺序重映射。源输入没有元素信息时，可在生成或推理时传 `--input-type-map O,H`。

### 按原子数生成直接推理与 LAMMPS 共用的水体系

OOM 后可从原始 SPC/E data 中保留指定数量的完整水分子，同时生成 LAMMPS data 和直接推理 NPZ：

```bash
python3 tools/profile/test_dpa4_inference_profile.py generate-data \
  --geometry ../lammps/examples/rdf-adf/data.spce --atoms 300 \
  --output-data /tmp/water_spce_300.data --output-npz /tmp/water_spce_300.npz
```

`--atoms` 必须是 3 的倍数，范围为 3 到原始数据的 4500 个原子；两个输出文件均不会覆盖已有文件。生成的 NPZ 内嵌 `O,H` 类型顺序，LAMMPS data 保留水分子的电荷、键、角及原周期盒。原盒不随删减缩小，因此小体系变得稀疏，适合功能与 OOM 排查，不适合与原体系直接比较性能。

直接推理使用 `--input-npz /tmp/water_spce_300.npz --fixed-input`，以避免重新自动扩胞；LAMMPS 命令使用 `--data-file /tmp/water_spce_300.data --replicate 1,1,1`。LAMMPS 仍须使用冻结后的 `.pt2` 模型和匹配的水模板。

下面的 LAMMPS 命令以相邻仓库 `../lammps` 为数据路径；`--lammps-exe` 仍需填写目标机器上编译出的可执行文件。

### 判断值不值得移植上游 fused SO(2) 卷积

```bash
python3 tests/dcu/fma_probe.py          # DCU：测 ffma 吞吐，折算成融合版的毫秒数
```

它把 `225.3 kFMA × E × layers × blocks` 折成时间，与稠密路径的 163.8 / 416.2 ms 比：
投影低于稠密才值得动上游那 24 个 `.cu`。见 [docs/execution-model.md](../../docs/execution-model.md) §5。

### 本 checkout 的 DCU 路径

```bash
source tools/profile/dcu_paths.env   # MODEL / NPZ / OUT
```

`dcu_paths.env` 不进 git（节点本地绝对路径，属部署状态）；新克隆需自建，字段见
`run_profile.py` 的默认值。`MODEL` 是 DPA4-Air-OMol25-100M；`NPZ` 是 3000 原子 SPC/E 水盒（181838 条边），
与 `docs/op-time-share.md` 的 trace 同形；`OUT` 是验证产物目录。

## 1. 单卡 DeepMD 单次推理

```bash
source /opt/dtk/env.sh && python3 tools/profile/test_dpa4_inference_profile.py dpa4 \
  --model-file /models/water.pt --input-npz tools/profile/water_spce_4500.npz \
  --device cuda:0 --memory-fraction 0.70 --output-dir /root/private_data/lipengfei/test_result/profile-direct
```

- 默认根据实际可用显存自动周期扩胞，适用于单卡 64 GB；使用 70% 可用显存作为增量预算，为 profiler 保留余量。探测超预算或 OOM 时回退，只接受预算内的候选；这不是全局最大原子数的保证。
- 没有周期盒时保持输入规模。`--max-atoms N` 设置上限，基础输入已超限会报错。`--fixed-input` 禁用自动扩容。
- 选定规模后额外预热 5 次、同步，再采集一次完整 eval（包括能量、力、virial 和接口中的数据转换）。`--warmup` 可调整预热次数。
- `dpa4` 默认开启 profiler 和 Python stack capture，会把可采集的 `python_function` 调用路径及文件、行号写入 Chrome trace，供 Perfetto 展开查看。C++ 内部函数和设备 kernel 不会变成 Python 调用树。
- 编译推理默认关闭；仅对直接 `dpa4` 命令添加 `--compile`，即可在 `DeepPot` 初始化期间设置 `DP_COMPILE_INFER=1`。关闭时会显式设置为 `0`，并在模型构造后恢复原环境变量。编译可能在预热/扩容探测调用中产生额外耗时，这些调用不计入最终测时；比较延迟时建议使用同一模型、`--fixed-input` 和 `--no-profile`。DeepMD 文档目前注明该路径需要 `torch==2.11` / CUDA ≥ 12.6，而本脚本是 HIP/DCU runner，因此启用前需确认当前 DeepMD/设备组合支持；开关只请求编译路径，不保证加速；LAMMPS 子命令不受影响。
- 需要测不带 profiler 的推理时间时，在 `dpa4` 命令后添加 `--no-profile`。程序仍执行预热，然后同步测量 `DeepPot.eval`；默认测 10 次，可用 `--iterations N` 调整。输出 `dpa4_inference_summary.json`，报告均值、中位数、p95、最小值和最大值，不生成 Chrome trace。建议搭配 `--fixed-input` 做可重复比较。
- 始终使用原始 `DeepPot.eval`，支持当前 DeepMD 安装可读取的 `.pt/.pth/.pt2/.pte` 等模型；不要求 eager `pt_expt`，不需要编译本仓库扩展，也没有 `--native-ops` 参数。
- NPZ 包含 `coords`、`atom_types` 和可选 `cells`，只使用第一帧。geometry 支持显式标注 `Atoms # atomic/charge/molecular/full` 的正交 LAMMPS 数据，正确跳过 image flags。`--input-type-map O,H` 可显式指定输入编号对应的元素，优先于 NPZ 内嵌的 `type_map` 和旁边同名 `.metadata.json` 的 `type_map`（依次读取）；都没有时，按模型自身编号解释并检查范围。报告保存模型类型顺序和重映射表。

### 选择 Triton 推理路径（`--triton-infer` / `--triton-train`）

DPA4/SeZM 的 Triton 算子按 `DP_TRITON_INFER` 分级启用，而默认值 `0` 会走稠密参考实现；不显式设置时，profile 结果无法说明测的是哪条路径。

```bash
python3 tools/profile/test_dpa4_inference_profile.py dpa4 \
  --model-file /models/water.pt --input-npz tools/profile/water_spce_4500.npz \
  --fixed-input --no-profile --iterations 10 --triton-infer 2 \
  --device cuda:0 --output-dir /root/private_data/lipengfei/test_result/profile-triton2
```

- `--triton-infer {0,1,2,3}` 与 `--triton-train {0,1}` 在构造模型之前设置对应环境变量，结束后恢复原值；不传则完全不干预环境，summary 的 `triton` 字段记录生效级别、来源（`cli`/`environment`/`unset`）以及 `TRITON_AVAILABLE`。
- `DP_TRITON_CONFIG_LOG=1` 让每次 launch 配置解析打印一行 `[dp-triton-config]`（含设备表名、来源与最终配置）。设备名没有内置表时会静默回落到保守默认，这一行是唯一能把"没调优"和"调优过"分开的证据。
- LAMMPS 子命令不接受这两个开关：它们只影响直接推理路径。

### 官方 kernel 的数值校验与 trace 证据（`--triton-parity`）

`--triton-infer` 只是请求一条 kernel 路径，两件事它证明不了：结果和稠密参考一致、trace 里的 kernel 真的来自官方 DeepMD Triton 模块。`--triton-parity` 补上这两条硬证据：

```bash
python3 tools/profile/test_dpa4_inference_profile.py dpa4 \
  --model-file /root/private_data/lipengfei/model/DPA4-OMol/DPA4-Plus-OMol25-100M-v20260820.pt --input-npz tools/profile/water_spce_4500.npz \
  --fixed-input --triton-infer 2 --triton-parity \
  --device cuda:0 --output-dir /root/private_data/lipengfei/test_result/triton2-parity
```

执行顺序：先用 `DP_TRITON_INFER=0` 构造同一模型，完成类型重映射、autosizing 与 warmup，跑一次基线并记录能量/力/virial，然后关闭基线模型、清空缓存；再按 `--triton-infer` 构造测量模型，复用同一个已备好的系统做 warmup 与计时。两条腿吃完全相同的输入，数值差异只来自 kernel 路径本身。

summary 新增两块内容：

- `triton_parity`：逐输出 `max_abs_diff` / `max_rel_diff` 与判定。容差 `atol` 默认 1e-4、`rtol` 默认 1e-2（`--triton-parity-atol/--triton-parity-rtol` 可改）；level 3 的 fp16x3 路径需要放宽，比如 `--triton-parity-atol 1e-3 --triton-parity-rtol 2e-2`。判定不等价于 `np.allclose` 的逐元素布尔：每个输出都给出最大偏差，方便定位问题在力还是 virial。
- `triton.trace_evidence`（带 `--profile` 时）：从**已安装的 DeepMD** 的 sezm/dpa1/env_mat Triton 模块收集 JIT kernel 名（不从 trace 里猜，ATen 也有 `*_kernel` 符号），与 Chrome trace 的 device kernel 事件对表，给出命中 kernel 的调用次数与设备耗时。`matched_kernel_count == 0` 且注册表非空时，note 明确写"该次跑的是稠密参考路径"，调优结论作废。
- `bmm_attribution`（`--bmm-attribution`，需 `--profile`）：把 `aten::bmm/mm/matmul/addmm` 按"op + 输入形状 + DeepMD 栈帧"分组计数。栈帧取含 `deepmd/pt/` 或 `deepmd/pt_expt/` 的第一个 frame；找不到记 `?`，不推断。计数含 ATen 嵌套包装（不是设备 launch 数）。用于把"gemm 族均值"拆成逐形状站点（配套 [docs/gemm.md](../../docs/gemm.md) 的归因入口）。

不一致时 summary 写 `return_code: 2` 并抛错退出；`run_profile.py direct` 据此把该 case 标为 FAILED，rerun 会重跑而不是跳过。直推模式两个 case 都带 `--triton-infer 2`（`--triton-level` 选级别，`--skip-triton` 可去掉），但只有 `water-air` 带 `--triton-parity`：Fe 对 OMol25 是分布外输入，力/能量在 1e5–1e10 量级本身就是无意义的垃圾值，灾难性抵消会把 fp32 求和顺序差异放大到 O(1) 相对误差——在 Fe 上跑 parity 只测出抵消噪声（gfx928 实测：water 三输出全过、force 相对差 1.9e-3，同一 kernel 在 Fe 上 rel 差 2.0）。Fe case 只计时不设数值门。

### 已移除：融合接缝 A/B（`--fused`）

`dpa4` 子命令曾带 `--fused`，在 warmup 前把本仓库的融合算子 monkey-patch 进被测模型，
再用 `compare_fused_runs.py` 对比两份 summary（设备总时间、launch 数、逐 kernel 增量）。
为守住"profile 只测 stock DeepMD"（见开头声明），该旗标连同 `compare_fused_runs.py` /
`ab_report.py` 一起移除。融合算子及其验证阶梯（`verify_fused.py` 与 `tests/csrc` 的
acc/lat/e2e 套件）也已随 kernel 一并删除，算子级验证只剩 `tests/csrc/accuracy/test_dense_gemm.py`
与 `tests/python/test_linear.py`；模型级快慢结论改由矩阵 D1–D4（官方 Triton +
`--triton-parity` 数值门）给出。

### 辅助脚本：trace 归因、相邻算子链与作用域内占比

分析 **trace 文件**的工具放在本目录的 `analysis/` 子目录（`tools/profile/analysis/`），均只依赖已安装的 DeepMD；`tools/` 仍留 `fx_graph.py`（打印模块 FX 图，不走 trace）以及与 profile 无关的构建、GEMM 与探针脚本：

```bash
# 1) 把一次 trace 归因到 kernel 家族、roofline 等价量与 cast 分组
python3 tools/profile/analysis/analyze_trace.py /tmp/profile/dpa4_*/dpa4_inference_trace.json \
  --json /tmp/lv2.json

# 2) 找可融合的相邻算子链（n-gram），并核对前向/反向分区与总时长
python3 tools/profile/analysis/scan_fusion_patterns.py \
  --trace /path/to/dpa4_inference_trace.json --top 25 --max-len 5 \
  --json docs/fusion-patterns.json

# 3) 只看模型自己的时间：按 nn.Module 作用域统计前向 + 反向的算子占比
python3 tools/profile/analysis/op_time_share.py \
  /path/to/dpa4_inference_trace.json --module 'nn.Module: ModelWrapper_0' \
  --top 30 --json /tmp/share.json
```

- `analyze_trace.py` 按 `triton` / `aten` / `gemm` / `other` 分类统计设备时间，并给每个 kernel 一个 roofline 等价量（访存型按等效字节、GEMM 按等效 GFLOP）。**如果 trace 里没有 triton kernel，脚本会明确提示：该次测的是稠密参考路径，不能据此下调优结论。** `cast_report` 按"输入 dtype + 维度"分组 cast/copy；注意 CPU op 的耗时包含等待设备，单次远高于同组的调用是同步点而非拷贝成本。
- `scan_fusion_patterns.py` 用 `cuda_runtime` 的 `correlation` 把每次 launch 对回 `cpu_op`，得到"算子名 + 形状"的 launch 序列；它先打印与 summary 的自动比对（总数、前向/反向分区），再给出按时间排序的签名、2–5 元相邻链与形状分类。链上的 `saving_ms` 是"每项 3 路流 × 最大 numel"的粗估，只用于排序。
- `fx_graph.py` **打印某个模块的 FX 图**（唯一的 FX 图脚本）：`--target model|so2_conv`，
  `--list-targets` 列出可打印对象；`--trace-device cpu|cuda` 决定在哪追踪；新增目标只需在
  `TARGETS` 里加一行。
- 两份已生成的图在 [`docs/artifacts/`](../../docs/artifacts/)：`dpa4_air_cpu.fx.txt`（整模型）、
  `dpa4_air_so2_conv.fx.txt`（一个 `SO2Convolution`），都是纯文本、带形状。

- `op_time_share.py` 回答"模型内部的时间分给哪些算子"：家族汇总、算子汇总、算子+形状站点，各带前向/反向拆分。作用域用 `nn.Module` 事件选，且必须用 **launch 时间**判定（整张图在模块调用里入队，设备要晚得多才排空；按设备时间戳过滤会把反向整段丢掉）。逐站点的融合归属见 [docs/op-time-share.md](../../docs/op-time-share.md)。

### 确认 `.pt` 实际使用的推理后端

直接模式由 DeepMD 根据模型内容选择 `pt` 或 `pt_expt`，不能仅凭 `.pt` 后缀判断。profiling 脚本加载模型后会立即打印 `DeepMD backend` 和 `lower_input_kind`，即使后续推理在生成 summary 前失败也能看到。也可在同一容器及 Python 环境中单独加载模型检查；下面的命令不执行 `eval`：

```bash
source /opt/dtk/env.sh
DEVICE=cuda LOCAL_RANK=0 PYTHONPATH=python python3 - <<'PY'
import deepmd
from deepmd.infer import DeepPot

model_file = "/root/private_data/lipengfei/model/DPA4-OMol/DPA4-Plus-OMol25-100M-v20260820.pt"
model = DeepPot(model_file, auto_batch_size=False)
backend = model.deep_eval
print("deepmd package:", deepmd.__file__, flush=True)
print("backend:", type(backend).__module__, flush=True)
print("lower_input_kind:", getattr(backend, "metadata", {}).get("lower_input_kind"), flush=True)
model.close()
PY
```

`backend` 为 `deepmd.pt.infer.deep_eval` 时使用旧 `pt` 路径；为 `deepmd.pt_expt.infer.deep_eval` 时使用 `pt_expt` 路径。`pt_expt` 的 `lower_input_kind=graph` 对应 `neighbor_graph_method` 构图配置，`nlist` 对应 `nlist_backend`；旧 `pt` 路径可能不提供这个元数据。上面的 `deepmd package` 用来核对当前进程导入的安装位置。成功完成 profiling 后，summary 的 `backend` 字段也会记录实际后端。若遇到 `Failed to load libcuda.so`，参见下文"排查"。

## 2. 单卡 LAMMPS 稳态模拟

```bash
source /opt/dtk/env.sh && python3 tools/profile/test_dpa4_inference_profile.py lammps-single \
  --model-file /models/water.pt2 --data-file ../lammps/examples/rdf-adf/data.spce \
  --lammps-input tools/profile/dpa4_water_profile.template \
  --lammps-exe /root/private_data/lipengfei/lammps-install/bin/lmp --gpu-ids 0 --world-size 1 \
  --replicate 2,2,2 --steps 20 --profile-skip 5 --profile-calls 10 \
  --output-dir /tmp/profile-single
```

## 3. 单机多卡 LAMMPS 稳态模拟

```bash
source /opt/dtk/env.sh && python3 tools/profile/test_dpa4_inference_profile.py lammps \
  --model-file /models/water-with-comm.pt2 --data-file ../lammps/examples/rdf-adf/data.spce \
  --lammps-input tools/profile/dpa4_water_profile.template \
  --lammps-exe /opt/lammps/bin/lmp --mpi-exe /opt/mpi/bin/mpirun \
  --gpu-ids 0,1,2,3 --world-size 4 --replicate 2,2,2 \
  --steps 20 --profile-skip 5 --profile-calls 10 \
  --output-dir /tmp/profile-multi
```

`world_size` 必须等于 GPU ID 数量，一个 rank 对应一张卡；省略时从 GPU 数量推导。`lammps-mpi4` 是固定四卡别名。GPU ID 指当前可见列表的下标，已有 HIP/CUDA mask 会保留映射；两种 mask 冲突时明确报错。单卡和多卡若需比较热点，应使用相同模型配置、全局原子数与复制倍数。

LAMMPS 默认运行 20 步，跳过前 5 次**后端模型调用**，采集随后 10 次；初始化力计算包含在跳过次数中。调用次数不是 MD 步数，窗口不会包含所有 LAMMPS 初始化。采集窗口内的邻居表更新、rank 内 PyTorch 活动以及可见的通信事件可在 trace 中检查；Kineto 并非整个 MPI 程序的系统级追踪器。

水模板由 `tools/profile/run_profile.py` 首次运行时写入 `tools/profile/`（内容在采集核心的 `WATER_TEMPLATE_TEXT`），单独调用采集核心前用下面这行补出该文件，或先跑一次 `bash tools/profile/run_profile.sh single`。

```bash
python3 -c "import sys; sys.path.insert(0, 'tools/profile'); import test_dpa4_inference_profile as t; open('tools/profile/dpa4_water_profile.template', 'w').write(t.WATER_TEMPLATE_TEXT)"
```

水模板的 `pair_coeff * * O H` 按元素名映射 data 中的类型，模型须包含 O 和 H，并配合匹配的 full-style data；使用固定种子生成 300 K 初速、0.25 fs、NVE 积分。保留原 SPC/E harmonic bond/angle 项并叠加 DeepMD pair，作为现有样例的 profiling 配置，不代表纯 DeepMD 水模型。输出 `trajectory.lammpstrj` 可用于检查原子确实移动。其他体系应提供匹配的 MD 模板和积分设置。

LAMMPS 扩胞使用 `--replicate`，不自动试跑最大体系；可先在单卡确定能运行的规模，然后固定该规模做单卡/多卡分析。当前工具仅支持单机多卡。

## 4. 经典势物理参照（baseline）

```bash
bash tools/profile/run_profile.sh baseline [--systems fe,w,ni,water] [--potentials-dir DIR]
```

对每个选中体系，在同一 t=0 几何上跑两组：LAMMPS 经典势 `run 0`（Fe 用 `Fe_mm.eam.fs`，W 用 `W_zhou.eam.alloy`，Ni 用 `Ni_u3.eam`，water 用 stock SPC/E：`lj/cut/coul/long` + pppm + harmonic 键角 + 1e-100 special_bonds，与 DPA4 水模板同一约定），`write_dump` 落逐原子力；DPA4 直推同一 NPZ 一次（`--no-profile --iterations 1`，不带 Triton 路径，eager 最干净）。[analysis/compare_baseline.py](analysis/compare_baseline.py) 把两边换到 eV/eV·Å 后算力的相关系数/RMSD/max、per-atom 能量差、压强（baseline 取 thermo，DPA4 侧直接由力算 P = Σr·f / 3V），结果写 `profile-baseline/<case>/comparison.json`。

用途是信息性参照，不是 pass/fail 门：water 检验 in-distribution 合理性（力应同量级、高相关）；Fe/W/Ni 是 OMol25 分布外体系，DPA4 的力/能量本身无物理意义，这一步量化的是与经典势的偏离量级，同时给单卡/多卡 profile 提供一套**不含神经网络的同规模 LAMMPS 参照**。EAM 势文件按序查找 `--potentials-dir`、`/root/private_data/lipengfei/lammps-install/share/lammps/potentials`、`/opt/lammps/potentials`、`/opt/lammps/share/lammps/potentials`、`tools/profile/potentials`；找不到会列出已搜目录并报错——从本 checkout 的 `lammps/potentials` 拷过去即可（每个几百 KB）。数据文件无速度项，run 0 的压强纯来自位形项，与 DPA4 侧力算公式同口径。

## DeepMD 后端构建要求

直接 Python profiling 可使用原始 DeepMD 安装，不需要以下 C++ 修改。LAMMPS `.pt2` 的有限窗口采集需重新构建包含以下 profiler 支持的 `deepmd-kit`，并让 LAMMPS 加载新库；这些修改只添加采集功能，不替换模型计算算子：

- `source/api_cc/include/PTExptProfiler.h`
- `source/api_cc/include/DeepPotPTExpt.h`
- `source/api_cc/src/DeepPotPTExpt.cc`

使用已有的 HIP/DTK、libtorch 与 MPI 构建配置，重新编译并安装 PTExpt backend。MPI 还要求模型含 with-comm artifact，并且 DeepMD 构建支持相应通信路径。旧版本仅在 TorchScript 后端支持 `DP_PROFILER`，不能替代本次 PTExpt 修改。

新增配置由 launcher 自动传入：`DP_PROFILER` 是 trace 文件名前缀，`DP_PROFILER_SKIP=5` 和 `DP_PROFILER_ACTIVE=10` 控制调用窗口。多卡前缀带 rank，后端再添加 `_gpuN.json`。每个 trace 同时写出 `.json.summary.json`，记录期望/实际采集次数、是否完整和异常状态。未设置 `DP_PROFILER` 时不启用采集；不要在同一推理线程叠加其他 profiler。

## 查看结果与验证

直接模式输出 `dpa4_inference_trace.json`、`dpa4_inference_profile_summary.json`；LAMMPS 输出每 rank 的 trace、窗口状态、rank 日志及 `profile_summary.json`。summary 提供 device kernel、CPU op、通信事件热点。Chrome trace 可用 Perfetto 查看。

直接模式报告 `model_implementation=deepmd.infer.DeepPot`、实际 `backend`、`operator_source=original DeepMD` 以及输入类型映射。通信识别基于事件名称；未观察到不代表没有通信。各事件可能重叠，耗时相加不是推理延迟；多卡报告分别保留，不相加成整体延迟。任一 rank 缺 trace、缺 GPU kernel 或窗口不完整都会判失败并保存原因。

主机测试与 CPU Kineto 生命周期检查：

```bash
python3 -m unittest discover -s tools/profile -p 'test*.py' -v
```

CPU 检查不证明 HIP、实际模型或 MPI 已通过。设备验收需运行上述三个命令，确认每个 rank 使用不同 GPU、窗口有 10 个模型范围、无非有限能量/力或 lost atoms，并检查轨迹移动。

## 排查：HIP/DCU 推理报 `Failed to load libcuda.so`

直接 profiling 出现 `RuntimeError: failed to compute neighbors: Failed to load libcuda.so` 时，日志和源码指向 **vesin 的 NVIDIA CUDA 邻居搜索被用于 HIP/DCU tensor**：这里的 `libcuda.so` 是 NVIDIA Driver API，不是 DTK 的 HIP 动态库。调 `--memory-fraction` 无效；不要把 HIP 库软链成 `libcuda.so`，也不要拿 CUDA stub 库充当驱动。

源码证据（相邻 deepmd-kit）：

- `pt_expt/utils/vesin_neighbor_list.py::is_vesin_torch_available` 只检查 `import vesin.torch`，不验证 HIP 执行能力；`vesin_graph_builder.py::vesin_search_ijs` 把 HIP 设备上的 `positions`、`box` 直接传给 `vesin.torch.NeighborList.compute`。
- `pt_expt/utils/graph_builder.py::resolve_auto_graph_builder` 在 `device.type == 'cuda'` 且 nvalchemiops 可导入时选 `nv`，否则单帧且 vesin 可导入时选 `vesin`；HIP tensor 的设备名同样是 `cuda`。两个选择器都只看导入成功，不看设备执行能力。
- 旧 `pt` 路径 `sezm_model.py::_select_neighbor_builder` 同样会选 nv 或 vesin；其 `use_self_built_nlist()` 返回 True，外层 `nlist_backend` 被忽略。
- vesin 官方绑定把 `device.is_cuda()` 映射为 CUDA 实现，依赖的 gpu-lite 标注 CUDA 支持、HIP 仅在计划中。

### 服务器最小验证（先脱离 DeepMD 和模型）

在出错容器、同一 Python 环境执行；两个设备各起一个进程，避免一次原生崩溃影响另一个测试：

```bash
source /opt/dtk/env.sh
for probe_device in cpu cuda:0; do
  PROBE_DEVICE="$probe_device" python3 -X faulthandler - <<'PY'
import importlib.metadata, os, torch
device = os.environ['PROBE_DEVICE']
print('torch:', torch.__version__, 'hip:', torch.version.hip, 'device:', device, flush=True)
for package in ('deepmd-kit', 'vesin', 'vesin-torch', 'nvalchemi-toolkit-ops'):
    try:
        print(package, importlib.metadata.version(package), flush=True)
    except importlib.metadata.PackageNotFoundError:
        print(package, 'not installed', flush=True)
points = torch.tensor([[0., 0., 0.], [1., 0., 0.]], dtype=torch.float64, device=device)
if device != 'cpu':
    print('device name:', torch.cuda.get_device_name(points.device), flush=True)
import vesin.torch
nl = vesin.torch.NeighborList(cutoff=2.0, full_list=True)
i, j, shifts = nl.compute(points=points,
                          box=10 * torch.eye(3, dtype=torch.float64, device=device),
                          periodic=True, quantities='ijS')
print('neighbors:', i.cpu().tolist(), j.cpu().tolist(), flush=True)
PY
done
```

预期：CPU 的有向邻居为 0→1、1→0；HIP 上普通 tensor 运算成功而 vesin.compute 复现 libcuda 报错，即隔离到 vesin 的设备实现。CPU 也失败时先查 vesin/torch ABI，不套用此结论。

### 按模型路径处理

| 实际路径 | 可行处理 | 注意事项 |
| --- | --- | --- |
| `pt_expt`，`lower_input_kind=graph` | 构造时传 `neighbor_graph_method='ase'`；已编译相应 DeepMD CPU op 时也可 `'cell'` | CPU 构图、图传回 HIP，模型仍在 DCU 执行；ASE 必须已安装 |
| `pt_expt`，nlist 路径 | 构造时传 `nlist_backend='native'` | dense 邻居搜索可能耗用大量主机内存，先固定基础输入规模 |
| 旧 `pt` SeZM 自建邻居 | profiling 在 eval 期间临时接入普通 `vesin` 的 CPU 搜索 | 不改 DeepMD 源文件；外层 `nlist_backend='native'` 仍会被 SeZM 忽略 |

手动验证第一种路径时改 `_construct_deepmd_model` 的构造（`neighbor_graph_method='ase'`），随后原命令加 `--fixed-input` 先验证 4500 原子完整推理。CLI 没有 `--neighbor-graph-method` / `--nlist-backend` 参数；不要给 graph 模型同时传 `nlist_backend='native'`（DeepMD 会拒绝）。长期修复落点是 DeepMD 共享的 `vesin_search_ijs`：无 HIP 实现时明确把坐标/盒移到 CPU 搜索、`i,j,S` 返回原设备，且选择器按设备执行能力筛 `nv`；该方案含 CPU 搜索与传输，不能宣称全程 GPU 构图。

HIP 的旧 `pt` SeZM 直推由 profiling 脚本临时适配，不再修改 deepmd-kit 源文件。脚本在 eval 期间选择原有 `VesinNeighborList`，只把原始 `(i,j,S)` 搜索切到普通 `vesin` 的 NumPy/CPU 接口。DeepMD 仍在原设备上构造边向量、执行模型和求导；正常结束或异常退出都会恢复原函数。Triton parity 的 baseline 和被测阶段使用同一适配。

只需在已有 HIP PyTorch 环境中补装 `python3 -m pip install vesin`，无需 `vesin[torch]` 或重装 torch。summary 的 `neighbor_search` 会记录 CPU 搜索、运行时适配和计时范围。CPU 搜索及主机/设备传输都计入 eval 时间，不能把整次 eval 称为纯 GPU 推理，也不能预先承诺搜索只需几毫秒。LAMMPS 的邻居表和 `.pt2` 导出不走该适配；`pt_expt` graph 路径仍按上表单独配置。

### Segmentation fault 判断

Python 打印 `profile failed` 之后才收到 SIGSEGV 时：UCX 的 `ucs_handle_error` 是信号处理栈，不能证明 UCX 致因。先看上面的无 DeepMD 最小实验是否同样崩溃：同样崩溃则围绕 vesin/其运行库取 native 栈（gdb `run` + `thread apply all bt full`；`faulthandler` 只补 Python 栈）；只完整模型进程崩溃再查 DeepMD 引入的其他库。不要以关 UCX 信号处理、屏蔽异常或 `os._exit()` 当修复。设备验收要求完整 eval 成功、能量/力有限、边集与 CPU 参考一致。
