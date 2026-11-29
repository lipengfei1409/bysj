# 在 DCU 上测持久化 GEMM：完整顺序

从"这张卡能不能用矩阵单元"开始，每一步只验一件事，失败时就知道停在哪一层。
仓库根目录以 `$REPO` 表示（DCU 上是 `~/private_data/lipengfei/bysj`）。

## 0. 先定架构——它决定这次能编哪条路径

```bash
export REPO=~/private_data/lipengfei/bysj
cd "$REPO"
source /opt/dtk/env.sh

rocminfo | grep -o "gfx[0-9]*" | sort -u
```

**默认目标架构是 `gfx928`**（部署卡），不是"编译机是什么就编什么"：

```python
DEFAULT_ARCH = "gfx928"
ARCH = os.environ.get("PYTORCH_ROCM_ARCH") or DEFAULT_ARCH
```

于是三种情形：

| 情形 | 行为 |
| --- | --- |
| 编译机就是 gfx928 | 直接用，DUMMA 路径可用 |
| 编译机是别的卡（如 gfx906） | 照 `gfx928` 编，并打印 `note: building for gfx928; this device is gfx906 ... will not run here`；**产物只能在 928 上跑** |
| 想在本机跑 | `export PYTORCH_ROCM_ARCH=gfx906`，但 gfx906 没有矩阵单元 → 必须再加 `DPA4_GEMM_SCALAR=1` |

`gfx906` 上还有一个重要事实：**rocBLAS 的 SGEMM 在 gfx906 上同样是 VALU/FFMA 实现**（这张卡没有
MFMA/DUMMA）。所以那边的对比是"同样用标量单元，谁的调度更好"，不是"标量 vs 矩阵单元"——差距会落在
2–4 倍的量级，而不是 10 倍以上。

本机到底是哪张卡，以 `rocminfo` 为准：

```bash
rocminfo | grep -m1 amdgcn-amd-amdhsa         # → amdgcn-amd-amdhsa--gfx928:...
```

`torch.cuda.get_device_properties(0).gcnArchName` **不可靠**：在 gfx928 的机器上曾报成 `gfx906`，
把 DUMMA 路径误排除了。`setup.py` 现在两者都问，冲突时以 `rocminfo` 为准并打印一句说明。

**为什么只编一个架构**：`PYTORCH_ROCM_ARCH` 没设时，torch 会按套件默认编**全部**已知架构（早先那次
就是 gfx906+gfx926+gfx928 三个一起编），每个架构都要完整跑一遍 device 编译；而且只要其中有一个不受支持
的架构，整个构建就失败。`setup.py` 因此在未显式设置时取**本卡架构**这一个。想编多个（要在多张不同卡上
跑）就显式给：

```bash
export PYTORCH_ROCM_ARCH="gfx906;gfx928"     # 逗号或空格分隔也认
```

显式值永远优先于自动探测；但开 DUMMA 时列表里**每个**架构都必须是 gfx926/928/936/938 之一。

`PYTORCH_ROCM_ARCH` 必须设：DTK 的 `du_mma.h` 把每个 fragment 偏特化和每个 load/mma/store 都按架构
gate，torch 默认还会编 gfx906，那会触发 `#error`，并在错误里漂出
`undefined template DUFragment<...>`（看着像代码 bug，其实是目标不支持）。`setup.py` 现在会在
架构列表不合法时直接退出并说明出两条路。

## 1. 编译

`setup.py` **编全部**，一个模块 `kernels._C`：

```
include/                   全树的头文件，连实现也在里面
├── ops.h / checks.h
├── ops/**                 共享算子模板
├── dmk/**                 常驻框架：dmk.h（入口声明）、megakernel.h（实现）、
│                          gemm_flat.h（实现）、state.h / controller.h
└── bindings.h             唯一的 PYBIND11_MODULE

kernels/<name>/<name>.cpp  11 个算子，各自带 Python binding（<name>_bind）
                           （+ 私有头 so2_conv/so2_conv_math.h）
build/extension.cpp        setup.py 生成的唯一一个翻译单元：#include "bindings.h"
build/kernel_registry.inc  setup.py 扫 kernels/ 生成的 kernel 清单（X-macro）
```

**树里没有实现目录了**：`csrc/` 已删。常驻 megakernel 和模块都做成 header-only，`setup.py` 生成
`build/extension.cpp` 把这一个 `.h` 编进去——`PYBIND11_MODULE` 每个二进制只能有一份，所以只能有
一个翻译单元 include 它。

关键是 `include/` 里**不出现任何 kernel 名字**：`setup.py` 扫 `kernels/<name>/<name>.cpp`，生成
`build/kernel_registry.inc`，`bindings.h` 用 X-macro 把这份清单展开成声明和调用。所以加一个
算子只需在 `kernels/` 下放一个目录。

**构建会跑 hipify，`_hip` 副本是正常的**。torch 的 `CUDAExtension` 在 HIP 环境下对每个扩展跑
一遍 `hipify_python.hipify`，而且（`is_pytorch_extension=True`）把结果写回**源文件旁边**、名字加
`_hip` 后缀。所以报错里出现 `include/dmk/gemm_flat_hip.h` 不要去找这个文件：它是上次构建生成的，
`python3 tools/clean_build.py` 会清掉，下次构建再生成。

它只对**内容真的变了**的文件写副本。对当前这棵树实测（把 `include/` 拷到临时目录、按扩展的方式跑
一遍）：

| 文件 | 结果 |
|---|---|
| `ops.h`、`checks.h`、`ops/**`、`dmk/state.h`、`dmk/controller.h` | `[skipped, no changes]`，不生成副本 |
| `dmk/dmk.h`、`dmk/megakernel.h`、`dmk/gemm_flat.h`、`bindings.h` | 生成 `_hip.h` |

被改的内容有三类：torch 的 CUDA 拼写换成 HIP 拼写（`<ATen/cuda/CUDAContext.h>` →
`<ATen/hip/HIPContext.h>`、`at::cuda::OptionalCUDAGuard` →
`at::hip::OptionalHIPGuardMasqueradingAsCUDA`）、`#include "x.h"` 改指 `x_hip.h`、给含 device 代码
的文件补 `#include "hip/hip_runtime.h"` 和一行生成标记。

副本与原文**同名不同文**，所以同一份头会以两个文件名各编一次。这正是下面两条规则存在的原因。

**头文件之间不能有循环 include**。`launch.h` 曾经和 `megakernel.h` 互相包含，现在它整个
并进了 `megakernel.h`（两个消费者都 include 那个头）。原因不是洁癖：上面那些 `_hip` 副本让同一个
头以两个文件名出现，而 `#pragma once` 是按文件名生效的，循环一旦跨在这两份副本之间就不再闭合，
定义会晚到，报 `use of undeclared identifier 'launch_kernel'`。

**同一个翻译单元里不能有重复定义**。整个框架（`dmk/**` + `bindings.h`）现在编进同一个
`build/extension.cpp`，而两个匿名 namespace 在同一个 TU 里是同一个 namespace——所以一个只该有一份的
helper（`tileable`）在两个头里各定义一次，就是 `redefinition of 'tileable'`。

include 路径顺序是固定的，不能调换：patched DTK 头 → CUDA 拼写转发头 → `include/` → `build/`。

DTK 里没有 `cuda_runtime_api.h`（它叫 `hip/hip_runtime_api.h`），而 torch 装好的 ATen 头
（`ATen/cuda/CUDAContextLight.h`）里还是 CUDA 拼写，于是报
`fatal error: 'cuda_runtime_api.h' file not found`——错误落在 torch 的目录里，改不了。
`tools/hip_compat.py` 检查这几个头在 DTK/ROCm 的 include 下是否存在，缺了就在
`build/hip-compat/` 生成一行转发头，`setup.py` 和每个 kernel 的 Makefile 都会把它加进
include 路径；装了真头就不生成。单独看它的判断：

```bash
python3 tools/hip_compat.py     # 打印需要的目录，或空行表示不需要
```

```bash
MAX_JOBS=8 python3 setup.py build_ext --inplace
```

**换架构、改头文件、或"报的错和上次一模一样"时，先清干净**：

```bash
python3 tools/clean_build.py --dry-run   # 先看会删什么
python3 tools/clean_build.py             # build/ + hipify 产物 + 就地扩展
MAX_JOBS=8 python3 setup.py build_ext --inplace
```

> 清理是**独立脚本**而不是 `setup.py clean` 的子类：在 `setup.py` 里继承 distutils 的
> `clean` 会在 import 阶段把 setuptools 自带的 distutils 拉进来，某台机器上直接让 `setup()`
> 挂在 `MinimalDistribution has no attribute set_defaults`。构建工具进不去，比多一条命令更糟。

它会删三类残余，各有各的坑：

| 残余 | 为什么必须删 |
| --- | --- |
| `build/`（ninja 对象、临时目录） | 换架构后旧对象不会自动失效 |
| `csrc/**/*_hip.cpp` / `*_hip.h` | **torch 的 hipify 把产物写在源码目录里**，陈旧的副本会被当成真实头文件编译 |
| `python/kernels/_C*.so` | `--inplace` 会覆盖它，但 `clean` 原本不管 |

编译器的完整输出写到 **`build/build.log`**，终端只打印错误行和日志路径：

```
build failed: 3 error line(s)
  /…/csrc/ops/gemm.h:190:21: error: implicit instantiation of undefined template …
  /…/csrc/dmk/state.h:51:31: error: call to function 'make_op' that is neither …

full output: /…/build/build.log
```

成功的构建只打印一行 `build ok -- compiler output: …/build/build.log`。
一次构建会有 800+ 条警告（几乎全来自 torch / pybind 头），所以把错误挑出来是省时的关键——尤其
每轮修复都要上卡的时候。

要过的门：
`ops/gemm.h` 的 fragment 声明、`dmk/megakernel.h` 的 LDS 预留、`ops/dumma.h` 的名字解析。
报 `unsupported DUMMA (dtype, K) pair` 或 `has no DUMMA` 就回第 0 步。

## 2. 主机侧回归 + 设备套件（一条命令）

```bash
python3 tests/run_python_tests.py                # 主机 287 项（不需要卡）
python3 tests/run_python_tests.py --dcu          # + 精度套件（主机上自动 skip）
python3 tests/run_python_tests.py --dcu --latency  # + 与 rocBLAS 的计时
python3 tests/run_python_tests.py --dcu -k dense   # 只跑名字含 dense 的
```

三个引擎现在各有一套精度测试，`--dcu` 会一起跑：

| 套件 | 引擎 | 形状 |
| --- | --- | --- |
| `tests/csrc/accuracy/test_persistent_gemm.py` | 分角色 `dmk_gemm` + 无角色 `dmk_gemm_flat` | 11 形状 × CU{1,4,32}，且两者**逐位一致** |
| `tests/csrc/accuracy/test_dense_gemm.py` | 普通 `gemm_dense` | 9 个满 tile + 5 个 partial（含 `1×1×1`） |
| `tests/csrc/accuracy/test_persistent_gemm_smoke.py` | 冒烟六形状 | 单 tile / 两 tile / 四 tile / 短 run / 深 K |

## 3. 冒烟：五个形状，各隔离一个机制（**最先跑的卡上测试**）

```bash
PYTHONPATH=python python3 -m unittest tests.csrc.accuracy.test_persistent_gemm_smoke -v
```

| 形状 | 隔离的机制 |
| --- | --- |
| 16³ | 单 tile、单 k-step、只有 wave 0：页 / stage / fragment / 尾声 |
| 16×32 | 一条指令两个 tile：wave 0 与 1 |
| 16×64 | 四条指令各覆盖一个 tile：consumer 波连续工作四次，storer 多次写回 |
| 16×48 | 最后一个 run 只有三个 tile：**wave 3 必须完全不动**（越界裁剪） |
| 64×256 | 四行 tile，每行一个满 run |
| 128³ | 深 K：每波跨 8 个 k-tile 累加 |

失败时的分流：

| 失败在 | 说明 |
| --- | --- |
| `16³` | `ld_matrix` / `store_matrix` 的参数（`ld`、`mem_row_major`）或累加器交替 |
| `16³` 过、`16×32` 错 | 指令覆盖两个 tile 的 `n0` 计算（主机 `GemmEmitter.emit`） |
| 小形状过、`16×64` 错 | 多波并行：`pid(2 + wave)` 的 C 页分配或 `tile_column` |
| `16×48` 错 | 越界 wave 写了不该写的 C 页（`column < 0` 分支） |
| 全过、`128³` 错 | k 循环：每 k-tile 重新 stage 的位置（`wave * kSliceElements`） |
| **全 0** | `store()` 没执行——它是 storer 波，不能按 `wave == 0` 判断 |

## 4. 完整精度（11 形状 × {1,4,32} CU）

```bash
PYTHONPATH=python python3 -m unittest tests.csrc.accuracy.test_persistent_gemm -v
```

补上冒烟没覆盖的：512³ / 1024³ / 2048³、2048×512×2048、512×2048×512、CU 多于 tile、
重复 launch 不累加、非 16 倍数被拒。

## 5. 与 rocBLAS 比时间

```bash
DPA4_RUN_PERSISTENT_GEMM_LATENCY=1 \
DPA4_PERSISTENT_GEMM_JSON=/tmp/gemm_latency.json \
DPA4_PERSISTENT_GEMM_ITERATIONS=20 \
DPA4_PERSISTENT_GEMM_REPEATS=5 \
DPA4_PERSISTENT_GEMM_WARMUP=5 \
PYTHONPATH=python python3 -m unittest tests.csrc.latency.test_persistent_gemm_latency -v
```

形状 512³…4096³ 与三种矩形，CU ∈ {4, 32, 120}。每行：

```
cus  32: persistent  12.345 ms (  9.87 TFLOP/s) | rocBLAS   8.765 ms ( 13.90 TFLOP/s) | 0.710x
```

`ratio = rocblas_ms / persistent_ms`，> 1 是我们更快。只看自己加 `DPA4_ROCBLAS=0`；
rocBLAS 包装编不过时用 `DPA4_ROCBLAS_CPP_VERBOSE=1` 看原因（它不会让测试变红）。

## 6. Profile（可选）

`docs/dmk-profiling.md`。关键提醒不变：持久化 GEMM **只有一次 kernel launch**，rocBLAS 是一串。

## 7. 一键 1→5

```bash
set -e
cd ~/private_data/lipengfei/bysj && source /opt/dtk/env.sh
export PYTORCH_ROCM_ARCH=gfx928          # 或 DPA4_GEMM_SCALAR=1
MAX_JOBS=8 python3 setup.py build_ext --inplace
python3 tests/run_python_tests.py
PYTHONPATH=python python3 -m unittest tests.csrc.accuracy.test_persistent_gemm_smoke -v
PYTHONPATH=python python3 -m unittest tests.csrc.accuracy.test_persistent_gemm -v
DPA4_RUN_PERSISTENT_GEMM_LATENCY=1 PYTHONPATH=python \
  python3 -m unittest tests.csrc.latency.test_persistent_gemm_latency -v
```

## 判读：性能数字说明什么

| 观测 | 含义 | 下一步 |
| --- | --- | --- |
| 标量分支只有 1–3 TFLOP/s | 就是标量上限（`fma_probe` 18.1 是理论峰值） | 要么换卡，要么接受 |
| DUMMA 分支低于 rocBLAS 的 0.3× | 单波 A 复制 4 份、无 L2 分块、无宏 tile | 宏 tile + 共享 A 页 |
| 大形状反而更差 | 访存放大（A 被重读 `N/16` 次） | 改 tile 顺序 / 加 L2 分块 |
| 小形状（512³）特别差、大形状追近 | launch 与页开销占比高 | 一条指令覆盖更多 tile |
