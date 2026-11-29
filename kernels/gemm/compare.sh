#!/usr/bin/env bash
# Build the standalone dense GEMM and race it against rocBLAS on a few shapes.
#
#   ./compare.sh
#
set -euo pipefail

cd "$(dirname "$0")"
make

echo "==== dense GEMM vs rocBLAS (d = a @ b + c) ===="

for shape in \
    "2048 2048 2048" \
    "1024 1024 1024" \
    "512 512 512" \
    "256 512 256" \
    "512 2048 512"; do
    echo
    # shellcheck disable=SC2086
    ./gemm_bench $shape 20
done

echo
echo "==== edge shape (the predicate path) ===="
./gemm_bench 100 100 100 1
