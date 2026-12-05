#!/bin/bash
# 一键启动 profiling（在 myproject 项目根目录或任意位置执行均可）：
#   bash tools/run_profile.sh                      # all：先单机后两卡
#   bash tools/run_profile.sh single               # 单机：直推 D1-D4 + 单卡 L1/L3/L5
#   bash tools/run_profile.sh multi --gpu-ids 0,1  # 多卡：L2/L4/L6（rank 数 = 卡数）
#   bash tools/run_profile.sh single --skip-air --dry-run   # 参数原样透传给入口
set -euo pipefail
cd "$(dirname "$0")/../.."   # myproject 项目根目录
if ! command -v dp >/dev/null 2>&1 && [ -f /opt/dtk/env.sh ]; then
  source /opt/dtk/env.sh
fi
# lmp（build-dcu.sh 产物）依赖的运行环境：插件目录与动态库路径，已设置则不覆盖
LMP_PREFIX=/root/private_data/lipengfei/lammps-install
DP_PREFIX=/root/private_data/lipengfei/deepmd-rocm
if [ -d "$DP_PREFIX/lib/deepmd_lmp" ] && [ -z "${LAMMPS_PLUGIN_PATH:-}" ]; then
  export LAMMPS_PLUGIN_PATH="$DP_PREFIX/lib/deepmd_lmp"
fi
if [ -d "$DP_PREFIX/lib" ]; then
  export LD_LIBRARY_PATH="$DP_PREFIX/lib:$LMP_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
mode=${1:-all}
if [ "$#" -gt 0 ]; then shift; fi
case $mode in
  single) exec python3 tools/profile/run_profile_single.py "$@" ;;
  multi)  exec python3 tools/profile/run_profile_multi.py  "$@" ;;
  all)    python3 tools/profile/run_profile_single.py "$@"
          exec python3 tools/profile/run_profile_multi.py  "$@" ;;
  *) echo "usage: bash tools/run_profile.sh [single|multi|all] [入口参数...]" >&2; exit 1 ;;
esac
