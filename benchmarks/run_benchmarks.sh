#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

echo "=== Lattice Benchmark Suite ==="
echo "CPU:  $(lscpu | awk -F: '/Model name/{gsub(/^[ \t]+/,"",$2); print $2; exit}')"
if command -v nvidia-smi >/dev/null 2>&1; then
  echo "GPU:  $(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1)"
fi
echo "Load: $(cat /proc/loadavg)"
echo ""

make -j4 >/dev/null

dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT

echo "--- Compile + Run Unified .lats Suite ---"
./lattice compile benchmarks/suite.lats -o "$dir/lattice_bench_suite"
"$dir/lattice_bench_suite"

echo ""
echo "--- Self-Hosting .lats Bootstrap (3-stage fixed point) ---"
make bootstrap-lats
