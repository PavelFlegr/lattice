#!/usr/bin/env bash
# Full correctness + regression + performance gate for Lattice optimization iterations.
# Usage:
#   bench/gate.sh [--no-gpu] [--no-dkernel]          # build, all tests, perf + victim checks
#   bench/gate.sh --lock [--no-gpu] [--no-dkernel]   # same, then lock bench/baseline.json + history.jsonl
#
# Every step that cannot run fails the gate: missing inputs are errors, not skips. The only way
# to leave a step out is an explicit flag, and the summary then says SKIPPED:
#   --no-gpu       no CUDA GPU here: skip the GPU PTX suite and the GPU victims (07, 08a, 08b)
#   --no-dkernel   no dkernel checkout: skip its library test suites (set DKERNEL_LIB to relocate)
# --lock refuses to overwrite the baseline when the perf check fails (perf_loop.py
# --accept-regression is the deliberate override).
set -euo pipefail
cd "$(dirname "$0")/.."

LOCK=0
NO_GPU=0
NO_DKERNEL=0
for arg in "$@"; do
    case "$arg" in
        --lock) LOCK=1 ;;
        --no-gpu) NO_GPU=1 ;;
        --no-dkernel) NO_DKERNEL=1 ;;
        *) echo "usage: $0 [--lock] [--no-gpu] [--no-dkernel]" >&2; exit 1 ;;
    esac
done
DKERNEL_LIB="${DKERNEL_LIB:-$HOME/Projects/dkernel/lattice/lib}"
SKIPPED=()

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

echo "==> [1/7] Build (gcc -Wall -Wextra -Werror)"
make -j"$(nproc)"

echo "==> [2/7] Core test suite (make test, includes examples/p0_opt_bugs_test.lat)"
make test >"$tmp/make_test.log" 2>&1 || { tail -40 "$tmp/make_test.log"; echo "make test FAILED" >&2; exit 1; }
echo "    PASS"

echo "==> [3/7] 3-stage self-hosting bootstrap (make bootstrap + make bootstrap-lats)"
make bootstrap >/dev/null
make bootstrap-lats >/dev/null
echo "    PASS"

echo "==> [4/7] GPU examples (make test-gpu: PTX, @gpu primitives, codec, pinned DMA, triad)"
if [[ "$NO_GPU" -eq 1 ]]; then
    SKIPPED+=("GPU examples")
else
    command -v nvidia-smi >/dev/null 2>&1 || { echo "no nvidia-smi: pass --no-gpu to skip GPU steps" >&2; exit 1; }
    make test-gpu >"$tmp/make_test_gpu.log" 2>&1 || { tail -40 "$tmp/make_test_gpu.log"; echo "make test-gpu FAILED" >&2; exit 1; }
    echo "    PASS"
fi

echo "==> [5/7] dkernel RFC crypto/lib suites ($DKERNEL_LIB)"
if [[ "$NO_DKERNEL" -eq 1 ]]; then
    SKIPPED+=("dkernel suites")
else
    for f in waveA_crypto_test.lats crypto_net_test.lats waveA_sec_test.lats waveB_lib_test.lats waveC_lib_test.lats; do
        [[ -f "$DKERNEL_LIB/$f" ]] || { echo "missing $DKERNEL_LIB/$f (set DKERNEL_LIB or pass --no-dkernel)" >&2; exit 1; }
        ./lattice compile "$DKERNEL_LIB/$f" -o "$tmp/${f%.lats}" >/dev/null
        "$tmp/${f%.lats}"
    done
    echo "    PASS"
fi

echo "==> [6/7] Victim suite (outputs vs C reference; CPU timings vs bench/victims/baseline.json)"
victim_flags=(--check)
[[ "$LOCK" -eq 1 ]] && victim_flags+=(--update-baseline)
[[ "$NO_GPU" -eq 1 ]] && victim_flags+=(--no-gpu) && SKIPPED+=("GPU victims")
python3 bench/victims/run_victims.py "${victim_flags[@]}"

echo "==> [7/7] Performance benchmark (outputs exact + regression vs bench/baseline.json)"
if [[ "$LOCK" -eq 1 ]]; then
    python3 bench/perf_loop.py --check --update-baseline
else
    python3 bench/perf_loop.py --check
fi

if [[ ${#SKIPPED[@]} -gt 0 ]]; then
    echo "GATE: PASS with SKIPPED steps: ${SKIPPED[*]}"
else
    echo "GATE: PASS"
fi
