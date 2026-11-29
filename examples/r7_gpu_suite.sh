#!/bin/bash
# Review-7 GPU regression tests. Run from the repository root after `make`:
#   bash examples/r7_gpu_suite.sh
# Needs an NVIDIA GPU with libcuda.so.1. Exits nonzero on any failure.
set -u
LATTICE=./lattice
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
fail=0

# F4: gpu_launch targets and argument counts are checked at compile time
expect_compile_error() {
    local name=$1 message=$2 source=$3
    printf '%s\n' "$source" > "$WORK/$name.lats"
    if "$LATTICE" compile "$WORK/$name.lats" -o "$WORK/$name" > "$WORK/$name.out" 2>&1; then
        echo "FAIL $name: compiled, expected error '$message'"; fail=1
    elif ! grep -qF "$message" "$WORK/$name.out"; then
        echo "FAIL $name: expected error '$message', got:"; cat "$WORK/$name.out"; fail=1
    fi
}
KERNEL='(fn @gpu k (o v n) (store32 o v))'
expect_compile_error launch_too_few "gpu_launch passes 2 argument(s) to @gpu fn 'k', which takes 3" \
    "$KERNEL
(fn main () (gpu_launch k 1 1 1 1 1 1 0 0 5) (return 0))"
expect_compile_error launch_too_many "gpu_launch passes 4 argument(s) to @gpu fn 'k', which takes 3" \
    "(fn main () (gpu_launch k 1 1 1 1 1 1 0 0 5 6 7) (return 0))
$KERNEL"
expect_compile_error launch_not_gpu "gpu_launch target 'helper' is not a @gpu fn" \
    "(fn helper (o) (store32 o 1))
(fn main () (gpu_launch helper 1 1 1 1 1 1 0 0) (return 0))"
expect_compile_error launch_unknown "gpu_launch target 'nope' is not a @gpu fn" \
    "(fn main () (gpu_launch nope 1 1 1 1 1 1 0) (return 0))"
expect_compile_error launch_no_dims "needs gx, gy, gz, bx, by, bz and smem" \
    "$KERNEL
(fn main () (gpu_launch k 1 1) (return 0))"
expect_compile_error call_gpu_fn "'k' is a @gpu fn: launch it with gpu_launch" \
    "$KERNEL
(fn main () (k 0 1 2) (return 0))"

cc -O2 -c examples/r7_gpu_suite_driver.c -o "$WORK/r7_gpu_driver.o" || exit 1
"$LATTICE" compile examples/r7_gpu_suite.lats -o "$WORK/r7_gpu_suite" --ldflags "$WORK/r7_gpu_driver.o -lm" > /dev/null || exit 1
"$WORK/r7_gpu_suite" || fail=1
exit $fail
