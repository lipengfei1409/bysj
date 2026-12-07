#!/usr/bin/env bash
# Launch the profile: bash tools/profile/run_profile.sh {direct|single|multi-rank} [options]
#
# The environment is set up here (DTK, the deepmd LAMMPS plugin, LD_LIBRARY_PATH),
# so a bare terminal works. Options after the mode are passed to
# tools/profile/run_profile.py (e.g. multi-rank --gpu-ids 0,1,2,3).
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."

if ! command -v dp >/dev/null 2>&1 && [ -f /opt/dtk/env.sh ]; then
    source /opt/dtk/env.sh
fi

DP_PREFIX="${DP_PREFIX:-/root/private_data/lipengfei/deepmd-rocm}"
LMP_DIR="${LMP_DIR:-/root/private_data/lipengfei/lammps-install}"
if [ -z "${LAMMPS_PLUGIN_PATH:-}" ] && [ -d "$DP_PREFIX/lib/deepmd_lmp" ]; then
    export LAMMPS_PLUGIN_PATH="$DP_PREFIX/lib/deepmd_lmp"
fi
if [ -d "$DP_PREFIX/lib" ]; then
    export LD_LIBRARY_PATH="$DP_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
if [ -d "$LMP_DIR/lib" ]; then
    export LD_LIBRARY_PATH="$LMP_DIR/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

mode="${1:-}"
case "$mode" in
    single|multi-rank|direct|baseline)
        shift
        exec python3 tools/profile/run_profile.py "$mode" "$@"
        ;;
    *)
        echo "usage: $0 {direct|single|multi-rank|baseline} [options]" >&2
        echo "options and defaults: python3 tools/profile/run_profile.py -h" >&2
        exit 2
        ;;
esac
