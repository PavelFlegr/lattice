#!/bin/bash
# sm_120a FP8 / NVFP4 GEMM contracts: numerical tests (examples/gemm_sm120_test.lats,
# examples/gemm_sm120_epilogue_test.lats) plus the compile-time and run-time errors. Run from the repository root after `make`:
#   bash examples/gemm_sm120_test.sh
# Needs an RTX 50xx (sm_120) GPU with libcuda.so.1. Exits nonzero on any failure.
set -u
LATTICE=./lattice
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
fail=0

expect_compile_error() {
    local name=$1 message=$2 source=$3
    printf '%s\n' "$source" > "$WORK/$name.lats"
    if "$LATTICE" compile "$WORK/$name.lats" -o "$WORK/$name" > "$WORK/$name.out" 2>&1; then
        echo "FAIL $name: compiled, expected error '$message'"; fail=1
    elif ! grep -qF "$message" "$WORK/$name.out"; then
        echo "FAIL $name: expected error '$message', got:"; cat "$WORK/$name.out"; fail=1
    fi
}
expect_compile_error arity "wrong argument count in function call" \
    "(contract g8 (C A B) (sum mul) ptx_tc_fp8)
(fn main () (g8 1 2 3) (return 0))"
expect_compile_error semiring "requires (sum, mul) semiring" \
    "(contract g4 (C A B) (min add) ptx_tc_fp4)
(fn main () (return 0))"
expect_compile_error clash "GEMM contract 'g8' clashes with a function of the same name" \
    "(fn g8 () (return 0))
(contract g8 (C A B) (sum mul) ptx_tc_fp8)
(fn main () (return 0))"
expect_compile_error duplicate "duplicate GEMM contract 'g8'" \
    "(contract g8 (C A B) (sum mul) ptx_tc_fp8)
(contract g8 (C A B) (sum mul) ptx_tc_fp8)
(fn main () (return 0))"
expect_compile_error malformed "after the semiring a contract takes a target name and/or (epilogue clause...)" \
    "(contract g8 (C A B) (sum mul) ptx_tc_fp8 extra)
(fn main () (return 0))"
expect_compile_error epilogue_expr "epilogue: unknown operator 'bogus'" \
    "(contract g8 (C A B) (sum mul) ptx_tc_fp8 (epilogue (out y f32 (bogus x))))
(fn main () (return 0))"
expect_compile_error epilogue_arity "wrong argument count in function call" \
    "(contract g8 (C A B) (sum mul) ptx_tc_fp8 (epilogue (out y f32 x)))
(fn main () (g8 1 2 3 4 5 6 7 8) (return 0))"

# Shapes and flags the kernels cannot honour stop the program with a message instead of
# reading or writing out of bounds
expect_runtime_error() {
    local name=$1 message=$2 call=$3
    printf '%s\n' "(extern gpu_alloc (bytes))
(contract g8 (C A B) (sum mul) ptx_tc_fp8)
(contract g4 (C A B) (sum mul) ptx_tc_fp4)
(contract g8e (C A B) (sum mul) ptx_tc_fp8 (epilogue (out y f32 x)))
(contract g4e (C A B) (sum mul) ptx_tc_fp4 (epilogue (colvec bias f32) (out y f32 (+ x bias))))
(fn main ()
    (let d (gpu_alloc 1048576))
    $call
    (return 0))" > "$WORK/$name.lats"
    if ! "$LATTICE" compile "$WORK/$name.lats" -o "$WORK/$name" > "$WORK/$name.out" 2>&1; then
        echo "FAIL $name: did not compile:"; cat "$WORK/$name.out"; fail=1; return
    fi
    if timeout 60 "$WORK/$name" > "$WORK/$name.run" 2>&1; then
        echo "FAIL $name: ran, expected error '$message'"; fail=1
    elif ! grep -qF "$message" "$WORK/$name.run"; then
        echo "FAIL $name: expected error '$message', got:"; cat "$WORK/$name.run"; fail=1
    fi
}
expect_runtime_error fp4_k "g4: K must be a multiple of 64" "(g4 d d d d d d d 16 16 96 0)"
expect_runtime_error fp8_k "g8: K must be a multiple of 16" "(g8 d d d d d 16 16 40 0)"
expect_runtime_error transpose_flag "g8: unsupported flags" "(g8 d d d d d 16 16 32 1)"
expect_runtime_error fp4_scalar_flag "g4: unsupported flags" "(g4 d d d d d d d 16 16 64 16)"
expect_runtime_error misaligned "g8: A and B must be 16-byte aligned" "(g8 d (+ d 8) d d d 16 16 32 0)"
expect_runtime_error bf16_split "g8: split-K needs f32 output" "(g8 d d d d d 16 16 4096 (| 4 (<< 4 8)))"
expect_runtime_error epilogue_flags "g8e: unsupported flags (allowed: 16 = per-tensor scales)" "(g8e d d d d 16 16 32 8 d)"
expect_runtime_error epilogue_null "input 'bias' is a null pointer" "(g4e d d d d d d 16 16 64 0 0 d)"
expect_runtime_error negative "g4: size -1 out of range" "(g4 d d d d d d d (- 0 1) 16 64 0)"

"$LATTICE" compile examples/gemm_sm120_test.lats -o "$WORK/gemm_sm120_test" > /dev/null || fail=1
timeout 300 "$WORK/gemm_sm120_test" || fail=1

"$LATTICE" compile examples/gemm_sm120_epilogue_test.lats -o "$WORK/gemm_sm120_epilogue_test" > /dev/null || fail=1
timeout 300 "$WORK/gemm_sm120_epilogue_test" || fail=1

if [ "$fail" -ne 0 ]; then echo "gemm_sm120_test.sh: FAIL"; exit 1; fi
echo "gemm_sm120_test.sh: PASS"
