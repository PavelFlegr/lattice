#!/usr/bin/env bash
# Full correctness + regression + performance gate for Lattice optimization iterations.
# Usage:
#   bench/gate.sh               # build + all correctness/regression tests + perf check vs baseline
#   bench/gate.sh --lock        # same, and lock improved numbers into bench/baseline.json + history.jsonl
set -euo pipefail
cd "$(dirname "$0")/.."

LOCK=0
if [[ "${1:-}" == "--lock" ]]; then
    LOCK=1
fi

echo "==> [1/6] Build (gcc -Wall -Wextra -Werror)"
make -j4

echo "==> [2/6] Core test suite (make test)"
make test >/dev/null
echo "    PASS"

echo "==> [3/6] 3-stage self-hosting bootstrap (make bootstrap + make bootstrap-lats)"
make bootstrap >/dev/null
make bootstrap-lats >/dev/null
echo "    PASS"

echo "==> [4/6] Plane-0 optimizer regression suite (examples/p0_opt_bugs_test.lat)"
if [[ -f examples/p0_opt_bugs_test.lat ]]; then
    ./lattice compile examples/p0_opt_bugs_test.lat -o /tmp/lat_gate_p0_reg >/dev/null
    /tmp/lat_gate_p0_reg
    rm -f /tmp/lat_gate_p0_reg
fi

echo "==> [5/6] GPU PTX + dkernel RFC crypto/lib suites"
if command -v nvidia-smi >/dev/null 2>&1 && [[ -f examples/llm_gpu_ptx.lats ]]; then
    ./lattice compile examples/llm_gpu_ptx.lats -o /tmp/lat_gate_gpu >/dev/null
    timeout 30 /tmp/lat_gate_gpu >/dev/null
    rm -f /tmp/lat_gate_gpu
    echo "    PASS llm_gpu_ptx.lats"
fi
if [[ -d /home/pavel/Projects/dkernel/lattice/lib ]]; then
    for f in waveA_crypto_test.lats crypto_net_test.lats waveA_sec_test.lats waveB_lib_test.lats waveC_lib_test.lats; do
        ./lattice compile "/home/pavel/Projects/dkernel/lattice/lib/$f" -o "/tmp/lat_gate_${f%.lats}" >/dev/null
        "/tmp/lat_gate_${f%.lats}"
        rm -f "/tmp/lat_gate_${f%.lats}"
    done
fi

echo "==> [6/6] Performance benchmark & regression check vs Clang/GCC -O3"
if [[ "$LOCK" -eq 1 ]]; then
    python3 bench/perf_loop.py --runs 5 --update-baseline
else
    python3 bench/perf_loop.py --runs 3 --check
fi
