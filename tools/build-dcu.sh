#!/usr/bin/env bash
# 先加载 DTK/ROCm，并激活带 DCU PyTorch 的 Python 环境。
# 各阶段单独调用；只有 mirrors/all 会修改全局 Git 和 pip 镜像。
set -Eeuo pipefail
trap 'printf "失败：第 %s 行：%s\n" "$LINENO" "$BASH_COMMAND" >&2' ERR

BASE="${BASE:-$HOME/private_data/lipengfei}"
DP_SRC="${DP_SRC:-$BASE/deepmd-kit}"
BYSJ_SRC="${BYSJ_SRC:-$BASE/bysj}"
LMP_SRC="${LMP_SRC:-$BASE/lammps}"
DP_PREFIX="${DP_PREFIX:-$BASE/deepmd-rocm}"
LMP_PREFIX="${LMP_PREFIX:-$BASE/lammps-install}"
LMP_BUILD="${LMP_BUILD:-$LMP_SRC/build-deepmd-mpi}"
MPI_PREFIX="${MPI_PREFIX:-/opt/mpi}"
MPI_CHECK_RANKS="${MPI_CHECK_RANKS:-1}"
JOBS="${JOBS:-8}"
PYTHON="${PYTHON:-python}"
TEST_DIR="${TEST_DIR:-}"
EXAMPLE="$DP_SRC/examples/water/dpa4/lmp"
LMP="$LMP_PREFIX/bin/lmp"
PLUGIN="$DP_PREFIX/lib/libdeepmd_lmp.so"

GITHUB_MIRROR="${GITHUB_MIRROR:-https://gh-proxy.com/https://github.com/}"
PIP_INDEX_URL="${PIP_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}"
PIP_TRUSTED_HOST="${PIP_TRUSTED_HOST:-pypi.tuna.tsinghua.edu.cn}"
HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
MODEL_DIR="${MODEL_DIR:-$BASE/model/DPA4-OMol}"
LMP_TAG="${LMP_TAG:-stable_22Jul2025_update2}"
export PIP_INDEX_URL PIP_TRUSTED_HOST HF_ENDPOINT

usage() {
  printf '%s\n' \
    '用法：bash tools/build-dcu.sh 阶段 [阶段 ...]' \
    '' \
    '  mirrors  设置 GitHub、pip 镜像（修改当前用户全局配置）' \
    '  clone    下载源码，已有目录不更新' \
    '  deps     安装构建依赖和 e3nn，保留当前 Torch，固定 NumPy 1.x' \
    '  check    检查 DCU、NumPy、AOTInductor 和源码的 Torch 版本要求' \
    '  clean    删除源码树内旧 LAMMPS/DeePMD build，不删安装和模型' \
    '  python   清理 Python build，重建并安装 DeePMD Python 包' \
    '  lammps   清理 LAMMPS build，编译 MPI 版；默认验证单 rank' \
    '  cxx      编译并安装 DeePMD C++ 后端和插件' \
    '  plugin   单独检查插件注册' \
    '  freeze   冻结自带水模型，记住测试目录' \
    '  run      在该目录运行 20 步，只保存 run.log' \
    '  smoke    freeze + run，不下载、不重编' \
    '  model    下载 DPA4-OMol 权重，不参与水模型测试' \
    '  env      保存后续运行所需的环境设置' \
    '  all      按顺序执行以上阶段（DOWNLOAD_OMOL=0 可跳过模型下载）' \
    '' \
    '示例：bash tools/build-dcu.sh clean lammps python cxx plugin env' \
    '      bash tools/build-dcu.sh freeze' \
    '      bash tools/build-dcu.sh run' \
    '      TEST_DIR=/已有测试目录 bash tools/build-dcu.sh run' \
    '' \
    'BASE、DP_SRC、LMP_SRC、DP_PREFIX、LMP_PREFIX、JOBS、PYTHON 可覆盖默认值。' \
    'MPI_PREFIX 默认 /opt/mpi，所有组件统一使用其中的 mpicc/mpicxx/mpirun。' \
    'MPI_CHECK_RANKS 默认 1；显式设为 2 可验证双 rank，失败直接停止，不降级。' \
    'LMP_BUILD、PY_BUILD、DP_BUILD 仅允许源码根目录或 DeePMD source 下的 build/build-*。' \
    '每次构建先清理对应 build；clean 还会清理通用 build 和 source/build。' \
    '旧安装缺少版本记录时，先运行 cxx；旧模型目录先运行 freeze。' \
    'TRACE=1 显示命令和行号。不带参数只显示帮助。'
}

fail() { printf '%s\n' "$*" >&2; exit 1; }
need() { command -v "$1" >/dev/null || fail "缺少命令：$1"; }

# 固定一套 MPI，缺少时直接失败，禁止静默退回 LAMMPS 的串行 STUBS。
init_mpi() {
  [[ "$MPI_PREFIX" == /* ]] || fail 'MPI_PREFIX 请使用绝对路径'
  MPI_CC="$MPI_PREFIX/bin/mpicc"
  MPI_CXX="$MPI_PREFIX/bin/mpicxx"
  MPI_RUN="$MPI_PREFIX/bin/mpirun"
  local tool
  for tool in "$MPI_CC" "$MPI_CXX" "$MPI_RUN"; do
    [[ -x "$tool" ]] || fail "缺少 MPI 工具：$tool"
  done
  case ":$PATH:" in
    *":$MPI_PREFIX/bin:"*) ;;
    *) export PATH="$MPI_PREFIX/bin:$PATH" ;;
  esac
  case ":${LD_LIBRARY_PATH:-}:" in
    *":$MPI_PREFIX/lib:$MPI_PREFIX/lib64:"*) ;;
    *) export LD_LIBRARY_PATH="$MPI_PREFIX/lib:$MPI_PREFIX/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ;;
  esac
}

# 先解析、校验整组绝对路径，再执行删除。拒绝源码、安装、模型和符号链接。
clean_build_dirs() {
  need "$PYTHON"
  local clean_python
  clean_python="$(command -v "$PYTHON")"
  "$clean_python" - "$LMP_SRC" "$DP_SRC" "$LMP_PREFIX" "$DP_PREFIX" "$MODEL_DIR" "$@" <<'PY'
import shutil
import sys
from pathlib import Path

lmp, dp, lmp_install, dp_install, models = [Path(p).resolve() for p in sys.argv[1:6]]
parents = {lmp, dp, dp / "source"}
protected = parents | {lmp_install, dp_install, models}
plan = []
for raw in sys.argv[6:]:
    if not raw:
        continue
    original = Path(raw)
    if not original.is_absolute() or original.is_symlink():
        raise SystemExit(f"拒绝清理非绝对路径或符号链接：{raw}")
    target = original.resolve()
    if target.parent not in parents or not (
        target.name == "build" or target.name.startswith("build-")
    ):
        raise SystemExit(f"拒绝清理源码树 build/build-* 之外的路径：{target}")
    if any(target == p or target in p.parents for p in protected):
        raise SystemExit(f"拒绝清理受保护目录：{target}")
    if target.exists():
        if not target.is_dir() or (target / ".git").exists():
            raise SystemExit(f"拒绝清理非构建目录：{target}")
        if target not in plan:
            plan.append(target)
for target in plan:
    print(f"清理 build：{target}", flush=True)
    shutil.rmtree(target)
PY
}

clean_lammps_build() {
  clean_build_dirs "$LMP_SRC/build-deepmd-single" "$LMP_BUILD"
}

clean_python_build() {
  clean_build_dirs "$DP_SRC"/build-python-rocm-* "${PY_BUILD:-}"
}

clean_cxx_build() {
  clean_build_dirs "$DP_SRC"/build-cxx-rocm-* "${DP_BUILD:-}"
}

step_clean() {
  clean_build_dirs \
    "$LMP_SRC/build" "$LMP_SRC"/build-deepmd-* "$LMP_BUILD" \
    "$DP_SRC/build" "$DP_SRC/source/build" \
    "$DP_SRC"/build-python-rocm-* "$DP_SRC"/build-cxx-rocm-* \
    "${PY_BUILD:-}" "${DP_BUILD:-}"
}

init_python() {
  need "$PYTHON"
  PYTHON_BIN="$(command -v "$PYTHON")"
}

# 每次都读取当前环境，避免升级 Torch 后仍引用旧版本。
init_torch() {
  init_python
  TORCH_VERSION="$("$PYTHON_BIN" -c 'from importlib.metadata import version; print(version("torch"))')"
  PYTORCH_ROOT="$("$PYTHON_BIN" -c 'import torch; print(torch.__path__[0])')"
  TORCH_KEY="$("$PYTHON_BIN" - <<'PY'
import hashlib
import sys
import torch
from importlib.metadata import version
s = (version("torch"), sys.executable, torch.__file__, torch.compiled_with_cxx11_abi())
print(hashlib.sha256(repr(s).encode()).hexdigest()[:12])
PY
)"
  TORCH_DIR="$PYTORCH_ROOT/share/cmake/Torch"
  export PYTORCH_ROOT
}

init_rocm() {
  if [[ -z "${ROCM_ROOT:-}" ]]; then
    need hipconfig
    ROCM_ROOT="$(hipconfig --rocmpath)"
  fi
  [[ -d "$ROCM_ROOT" ]] || fail "ROCm 目录不存在：$ROCM_ROOT"
  export ROCM_ROOT
  # 构建阶段不修改 GPU 可见性；否则后续 runtime/env 会继承单卡掩码。
}

write_constraints() {
  init_python
  local version
  version="$("$PYTHON_BIN" -c 'from importlib.metadata import version; print(version("torch"))')"
  CONSTRAINT="$BASE/deepmd-build-constraints.txt"
  printf 'numpy>=1.26,<2\ntorch==%s\n' "$version" > "$CONSTRAINT"
}

check_compile_version() {
  [[ -f "$DP_SRC/deepmd/pt/utils/compile_compat.py" ]] || fail "缺少 DeePMD 源码，请先运行 clone"
  "$PYTHON_BIN" - "$DP_SRC" <<'PY'
import runpy
import sys
from pathlib import Path
module = runpy.run_path(str(Path(sys.argv[1]) / "deepmd/pt/utils/compile_compat.py"))
module["check_compile_torch_version"]()
PY
}

init_build() {
  init_mpi
  init_torch
  init_rocm
  check_compile_version
  [[ -f "$TORCH_DIR/TorchConfig.cmake" ]] || fail "找不到当前 Torch 的 CMake 配置：$TORCH_DIR"
  export DP_VARIANT=rocm DP_ENABLE_TENSORFLOW=0 DP_ENABLE_PYTORCH=1
  export DP_ENABLE_IPI=0 DP_LAMMPS_VERSION=""
  export CMAKE_ARGS="-DCMAKE_DISABLE_FIND_PACKAGE_MPI=OFF -DCMAKE_REQUIRE_FIND_PACKAGE_MPI=ON"
  # 路径通过 CMake 参数单独传入；MPI 目录与旧串行构建隔离。
  PY_BUILD="${PY_BUILD:-$DP_SRC/build-python-rocm-mpi-$TORCH_KEY}"
  DP_BUILD="${DP_BUILD:-$DP_SRC/build-cxx-rocm-mpi-$TORCH_KEY}"
}

init_runtime() {
  init_mpi
  init_torch
  init_rocm
  export LD_LIBRARY_PATH="$DP_PREFIX/lib:$LMP_PREFIX/lib:$PYTORCH_ROOT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  # 不假定机器有八张卡；未显式指定掩码时沿用 ROCm 的设备可见性。
  export DP_TRITON_INFER="${DP_TRITON_INFER:-2}"
  export DP_CUDA_INFER="${DP_CUDA_INFER:-1}"
  export DP_TF32_INFER="${DP_TF32_INFER:-0}"
  export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
  export DP_INTRA_OP_PARALLELISM_THREADS="${DP_INTRA_OP_PARALLELISM_THREADS:-$OMP_NUM_THREADS}"
  export DP_INTER_OP_PARALLELISM_THREADS="${DP_INTER_OP_PARALLELISM_THREADS:-1}"
}

check_cpp_version() {
  [[ -s "$DP_PREFIX/.deepmd-torch-key" ]] || fail 'C++ 库没有版本记录，请先运行 cxx'
  local key
  IFS= read -r key < "$DP_PREFIX/.deepmd-torch-key"
  [[ "$key" == "$TORCH_KEY" ]] || fail 'C++ 库来自其他 Torch/Python 环境，请先运行 cxx'
}

get_test_dir() {
  if [[ -z "$TEST_DIR" ]]; then
    [[ -s "$BASE/.dpa4-last-test" ]] || fail '没有测试目录，请先运行 freeze，或用 TEST_DIR 指定已有目录'
    IFS= read -r TEST_DIR < "$BASE/.dpa4-last-test"
  fi
  [[ -d "$TEST_DIR" ]] || fail "测试目录不存在：$TEST_DIR"
  TEST_DIR="$(cd "$TEST_DIR" && pwd -P)"
}

step_mirrors() {
  need git
  init_python
  git config --global url."$GITHUB_MIRROR".insteadOf 'https://github.com/'
  "$PYTHON_BIN" -m pip config set global.index-url "$PIP_INDEX_URL"
  "$PYTHON_BIN" -m pip config set global.trusted-host "$PIP_TRUSTED_HOST"
}

step_clone() {
  need git
  if [[ ! -d "$DP_SRC" ]]; then
    git clone https://github.com/lipengfei1409/deepmd-kit.git "$DP_SRC"
  fi
  if [[ ! -d "$BYSJ_SRC" ]]; then
    git clone https://github.com/lipengfei1409/bysj.git "$BYSJ_SRC"
  fi
  if [[ ! -d "$LMP_SRC" ]]; then
    git clone --depth 1 --branch "$LMP_TAG" https://github.com/lammps/lammps.git "$LMP_SRC"
  fi
  test -f "$DP_SRC/source/lmp/plugin/CMakeLists.txt"
  test -f "$LMP_SRC/cmake/CMakeLists.txt"
}

step_deps() {
  # 只装构建链与 pyproject 管不到的：--no-build-isolation 下 [build-system].requires
  # （scikit-build-core、packaging、tomli、dependency_groups）与 hatch_fancy_pypi_readme
  # 不会自动安装；e3nn 只在 dpa-adapt extra 里。deepmd 主依赖由 python 阶段
  # pip install -e 解析安装，numpy 版本由约束文件钉在 <2。
  write_constraints
  "$PYTHON_BIN" -m pip install -c "$CONSTRAINT" -U pip 'setuptools<82' wheel \
    'cmake>=3.25.2' ninja 'scikit-build-core>=1' packaging dependency_groups \
    tomli hatch_fancy_pypi_readme vesin[torch]
  # DCU 必须用厂商 Triton（海光 hcu 后端；上游版只有 amd/nvidia 后端，
  # driver 初始化即报 libamdhip64 0.0.-1）。版本与 torch 代际强配套：
  # 此处钉 torch 2.10 构建，换 torch 时同步改（2.13 →
  # 3.7.0+dtk2604.torch2130.2610150048.ge5c63a）。
  init_torch
  case "$TORCH_VERSION" in
    2.10.*)
      "$PYTHON_BIN" -m pip install --no-deps \
        'triton==3.6.0+dtk2604.torch2100.2606181426.ge87f7a' \
        --index-url https://pypi.sourcefind.cn/release/dtk2604/
      ;;
    *)
      fail "Triton 钉配 torch 2.10，当前是 $TORCH_VERSION；请同步改 deps 阶段的 triton 版本"
      ;;
  esac
}

step_check() {
  init_torch
  init_rocm
  "$PYTHON_BIN" - <<'PY'
from pathlib import Path
import numpy as np
import torch
from torch._inductor import aoti_compile_and_package
print("NumPy:", np.__version__)
print("Torch:", torch.__version__, torch.__file__)
print("HIP:", torch.version.hip)
assert torch.version.hip and torch.cuda.is_available(), "DCU 不可用"
a = np.ones(3, dtype=np.float32)
assert np.array_equal(torch.from_numpy(a).to("cuda").cpu().numpy(), a)
print("设备:", torch.cuda.get_device_name(0))
header = Path(torch.__file__).parent / "include/torch/csrc/inductor/aoti_package/model_package_loader.h"
assert header.is_file(), f"缺少 AOTInductor 头文件：{header}"
PY
  check_compile_version
}

step_python() {
  init_build
  clean_python_build
  # editable 安装：deepmd 本体指向源码，依赖由 pip 解析安装；
  # 约束文件钉住 torch==当前版本 和 numpy<2，防止依赖解析动掉厂商 torch。
  write_constraints
  "$PYTHON_BIN" -m pip install -v --no-build-isolation \
    -c "$CONSTRAINT" \
    --config-settings="build-dir=$PY_BUILD" \
    --config-settings="cmake.define.Torch_DIR=$TORCH_DIR" \
    --config-settings="cmake.define.MPI_C_COMPILER=$MPI_CC" \
    --config-settings="cmake.define.MPI_CXX_COMPILER=$MPI_CXX" \
    --config-settings="cmake.define.MPIEXEC_EXECUTABLE=$MPI_RUN" -e "$DP_SRC"
  (
    cd "$BASE"
    "$PYTHON_BIN" -c 'import deepmd.pt; import deepmd.pt.model.descriptor.sezm; print("DeePMD 算子库和 DPA4 导入通过")'
  )
}

step_lammps() {
  need cmake
  init_mpi
  test -f "$LMP_SRC/cmake/CMakeLists.txt"
  clean_lammps_build
  cmake -S "$LMP_SRC/cmake" -B "$LMP_BUILD" \
    -DCMAKE_BUILD_TYPE=Release -DBUILD_MPI=ON -DBUILD_SHARED_LIBS=ON \
    -DCMAKE_DISABLE_FIND_PACKAGE_MPI=OFF -DCMAKE_REQUIRE_FIND_PACKAGE_MPI=ON \
    -DMPI_C_COMPILER="$MPI_CC" -DMPI_CXX_COMPILER="$MPI_CXX" \
    -DMPIEXEC_EXECUTABLE="$MPI_RUN" \
    -DPKG_PLUGIN=ON -DPKG_KOKKOS=OFF -DLAMMPS_INSTALL_RPATH=ON \
    -DPKG_MOLECULE=ON -DPKG_KSPACE=ON \
    -DCMAKE_INSTALL_LIBDIR=lib -DCMAKE_INSTALL_PREFIX="$LMP_PREFIX"
  cmake --build "$LMP_BUILD" --parallel "$JOBS"
  cmake --install "$LMP_BUILD"
  check_lammps_mpi
}

check_lammps_mpi() {
  init_mpi
  [[ -x "$LMP" ]] || fail "找不到 LAMMPS：$LMP"
  [[ "$MPI_CHECK_RANKS" == 1 || "$MPI_CHECK_RANKS" == 2 ]] || fail 'MPI_CHECK_RANKS 只能为 1 或 2'
  # 默认直接验证单进程，不要求额外 MPI slots。双 rank 检查显式开启，
  # processors 2 1 1 可识别被 mpirun 启动的串行 STUBS；两种检查均不加载 GPU 模型。
  local probe
  probe="$(mktemp -d "$BASE/.lammps-mpi-check.XXXXXX")"
  printf '%s\n' \
    'clear' 'units metal' 'atom_style atomic' "processors $MPI_CHECK_RANKS 1 1" \
    'region mpi_check block 0 10 0 10 0 10' 'create_box 1 mpi_check' \
    "print \"LAMMPS $MPI_CHECK_RANKS rank 检查通过\"" > "$probe/check.in"
  if [[ "$MPI_CHECK_RANKS" == 1 ]]; then
    env LAMMPS_PLUGIN_PATH= "$LMP" -in "$probe/check.in" -log none
  else
    env LAMMPS_PLUGIN_PATH= "$MPI_RUN" --allow-run-as-root -np 2 \
      "$LMP" -in "$probe/check.in" -log none
  fi
}

step_cxx() {
  need cmake
  init_build
  test -f "$LMP_SRC/cmake/CMakeLists.txt"
  clean_cxx_build
  cmake -S "$DP_SRC/source" -B "$DP_BUILD" \
    -DCMAKE_BUILD_TYPE=Release -DBUILD_CPP_IF=ON -DBUILD_PY_IF=OFF \
    -DENABLE_TENSORFLOW=OFF -DUSE_TF_PYTHON_LIBS=OFF \
    -DENABLE_PYTORCH=ON -DUSE_PT_PYTHON_LIBS=ON \
    -DENABLE_JAX=OFF -DENABLE_PADDLE=OFF \
    -DUSE_CUDA_TOOLKIT=OFF -DUSE_ROCM_TOOLKIT=ON \
    -DCMAKE_HIP_COMPILER_ROCM_ROOT="$ROCM_ROOT" \
    -DPython_EXECUTABLE="$PYTHON_BIN" -DTorch_DIR="$TORCH_DIR" \
    -DLAMMPS_SOURCE_ROOT="$LMP_SRC" -DDP_USING_C_API=ON \
    -DDEEPMD_LAMMPS_KOKKOS=OFF \
    -DCMAKE_DISABLE_FIND_PACKAGE_MPI=OFF -DCMAKE_REQUIRE_FIND_PACKAGE_MPI=ON \
    -DMPI_C_COMPILER="$MPI_CC" -DMPI_CXX_COMPILER="$MPI_CXX" \
    -DMPIEXEC_EXECUTABLE="$MPI_RUN" \
    -DCMAKE_INSTALL_PREFIX="$DP_PREFIX"
  cmake --build "$DP_BUILD" --parallel "$JOBS"
  mkdir -p "$DP_PREFIX"
  printf 'pending\n' > "$DP_PREFIX/.deepmd-torch-key"
  cmake --install "$DP_BUILD"
  printf '%s\n' "$TORCH_KEY" > "$DP_PREFIX/.deepmd-torch-key"
}

step_plugin() {
  init_runtime
  check_cpp_version
  test -x "$LMP"
  test -s "$PLUGIN"
  check_lammps_mpi
  local output
  output="$(printf 'plugin load %s\nplugin list\n' "$PLUGIN" |
    env LAMMPS_PLUGIN_PATH= "$LMP" -in /dev/stdin -log none)"
  printf '%s\n' "$output"
  [[ "$output" == *'pair style plugin deepmd'* ]] || fail '没有找到 deepmd 插件'
}

step_freeze() {
  init_runtime
  check_compile_version
  # 用当前 Python 启动 DeePMD，避免 PATH 中的 dp 来自另一个环境。
  "$PYTHON_BIN" -c 'import deepmd.pt; import deepmd.pt.model.descriptor.sezm'
  if [[ -z "$TEST_DIR" ]]; then
    TEST_DIR="$(mktemp -d "$BASE/dpa4-lmp-test.XXXXXX")"
  else
    mkdir -p "$TEST_DIR"
  fi
  get_test_dir
  printf '%s\n' "$TEST_DIR" > "$BASE/.dpa4-last-test"
  printf 'pending\n' > "$TEST_DIR/.freeze-state"
  printf '测试目录：%s\n' "$TEST_DIR"
  cp "$EXAMPLE/in.lammps" "$EXAMPLE/water.lmp" "$EXAMPLE/pretrained.pt" "$TEST_DIR/"
  local staging
  staging="$(mktemp -d "$TEST_DIR/.freeze.XXXXXX")"
  # 新模型单独生成，失败时旧文件不会被当作本次结果。
  [[ "$staging" == "$TEST_DIR"/.freeze.* && -d "$staging" && ! -L "$staging" ]] || fail '冻结临时目录异常'
  (
    cd "$TEST_DIR"
    "$PYTHON_BIN" -m deepmd --pt freeze -c pretrained.pt -o "$staging/frozen_model"
    test -s "$staging/frozen_model.pt2"
  )
  [[ ! -L "$staging/frozen_model.pt2" && ! -d "$TEST_DIR/frozen_model.pt2" ]] || fail '模型输出路径异常'
  mv -- "$staging/frozen_model.pt2" "$TEST_DIR/frozen_model.pt2"
  rmdir -- "$staging" 2>/dev/null || :
  printf 'ready %s\n' "$TORCH_KEY" > "$TEST_DIR/.freeze-state"
}

step_run() {
  init_runtime
  check_cpp_version
  get_test_dir
  test -x "$LMP"
  test -s "$PLUGIN"
  test -s "$TEST_DIR/frozen_model.pt2"
  [[ -s "$TEST_DIR/.freeze-state" ]] || fail '模型没有冻结版本记录，请先运行 freeze'
  local state
  IFS= read -r state < "$TEST_DIR/.freeze-state"
  [[ "$state" == "ready $TORCH_KEY" ]] || fail '冻结未完成或 Torch 环境已变，请重新运行 freeze'
  (
    cd "$TEST_DIR"
    printf 'plugin load %s\ninclude in.lammps\n' "$PLUGIN" > smoke.in
    # 只保留这一份日志，用它检查 GPU、步数和数值；不再生成 log.lammps。
    env LAMMPS_PLUGIN_PATH= "$LMP" -in smoke.in -log none 2>&1 | tee run.log
    grep -E 'load model from: .* to gpu [0-9]+' run.log
    grep -E 'Loop time of .* for 20 steps' run.log
    "$PYTHON_BIN" - <<'PY'
import math
from pathlib import Path
rows = []
for line in Path("run.log").read_text().splitlines():
    fields = line.split()
    if len(fields) == 7 and fields[0].isdigit():
        try:
            rows.append([float(x) for x in fields])
        except ValueError:
            pass
assert any(row[0] == 20 for row in rows), "没有第 20 步 thermo 输出"
assert all(math.isfinite(x) for row in rows for x in row), "thermo 出现 NaN/Inf"
PY
  )
  printf '20 步测试通过：%s\n' "$TEST_DIR"
}

step_smoke() { step_freeze; step_run; }

step_model() {
  write_constraints
  "$PYTHON_BIN" -m pip install -c "$CONSTRAINT" -U huggingface_hub
  mkdir -p "$MODEL_DIR"
  # 和冻结阶段一样，CLI 使用当前 Python 环境里的安装。
  local hf
  hf="$("$PYTHON_BIN" -c 'import sysconfig; print(sysconfig.get_path("scripts") + "/hf")')"
  test -x "$hf"
  "$PYTHON_BIN" "$hf" download deepmodelingcommunity/DPA4-OMol --local-dir "$MODEL_DIR"
}

step_env() {
  init_runtime
  local file="$BASE/deepmd-rocm-env.sh"
  {
    printf '# 先加载 DTK/ROCm，并激活编译时的 Python 环境。\n'
    local name
    for name in BASE DP_SRC LMP_SRC DP_PREFIX LMP_PREFIX LMP ROCM_ROOT MPI_PREFIX MPI_RUN; do
      printf 'export %s=%q\n' "$name" "${!name}"
    done
    # 保留变量表达式，供用户 source 生成文件时展开。
    # shellcheck disable=SC2016
    printf 'export PATH=%q:"$PATH"\n' "$MPI_PREFIX/bin:$LMP_PREFIX/bin"
    # shellcheck disable=SC2016
    printf 'export LD_LIBRARY_PATH=%q"${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"\n' \
      "$DP_PREFIX/lib:$LMP_PREFIX/lib:$PYTORCH_ROOT/lib:$MPI_PREFIX/lib:$MPI_PREFIX/lib64"
    printf 'export LAMMPS_PLUGIN_PATH=%q\n' "$DP_PREFIX/lib/deepmd_lmp"
    for name in HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES DP_TRITON_INFER DP_CUDA_INFER DP_TF32_INFER \
      OMP_NUM_THREADS DP_INTRA_OP_PARALLELISM_THREADS DP_INTER_OP_PARALLELISM_THREADS; do
      [[ -n "${!name+x}" ]] || continue
      printf 'export %s=%q\n' "$name" "${!name}"
    done
  } > "$file"
  printf '后续使用：source %q\n' "$file"
}

step_all() {
  step_mirrors
  step_clone
  step_clean
  step_deps
  step_check
  step_python
  step_lammps
  step_cxx
  step_plugin
  step_smoke
  if [[ "${DOWNLOAD_OMOL:-1}" == 1 ]]; then step_model; fi
  step_env
}

main() {
  if [[ $# == 0 || "${1:-}" == --help || "${1:-}" == -h || "${1:-}" == help ]]; then
    usage
    return
  fi
  local stage
  # 先检查所有参数，避免输错后已经执行了前几个阶段。
  for stage in "$@"; do
    case "$stage" in
      mirrors|clone|deps|check|clean|python|lammps|cxx|plugin|freeze|run|smoke|model|env|all) ;;
      *) fail "未知阶段：${stage}；运行 --help 查看用法" ;;
    esac
    [[ "$stage" != all || $# == 1 ]] || fail 'all 请单独运行'
  done
  [[ "$(uname -s)" == Linux ]] || fail '构建和测试需要 Linux DCU/ROCm 服务器'
  [[ "$BASE" == /* ]] || fail 'BASE 请使用绝对路径'
  [[ "$MPI_CHECK_RANKS" == 1 || "$MPI_CHECK_RANKS" == 2 ]] || fail 'MPI_CHECK_RANKS 只能为 1 或 2'
  mkdir -p "$BASE"
  if [[ "${TRACE:-0}" == 1 ]]; then
    PS4='+ 第${LINENO}行: '
    set -x
  fi
  for stage in "$@"; do
    printf '\n[%s]\n' "$stage"
    "step_$stage"
  done
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  main "$@"
fi
