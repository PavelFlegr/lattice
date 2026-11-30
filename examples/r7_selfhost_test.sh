#!/bin/sh
# Regression checks for the self-hosted compilers (review 7, G10). Exits non-zero on failure.
# cmd: sh examples/r7_selfhost_test.sh ./lattice
#   - bootstrap/compiler.lats rejects 30k nesting levels with a diagnostic (it segfaulted)
#   - it rejects a duplicate `fn main` and a bare `0x`
#   (the .lat bootstrap compiler and build-sys, which this also covered, are gone)
set -eu
LATTICE=${1:-./lattice}
CC=${CC:-cc}
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
fail() { echo "r7_selfhost_test FAIL: $*" >&2; exit 1; }

"$LATTICE" compile bootstrap/compiler.lats -o "$dir/lats" >/dev/null

# expect_error <compiler> <source> <message fragment>: compile must fail with a diagnostic
expect_error() {
    status=0
    "$1" "$2" -o "$dir/out.o" >"$dir/log" 2>&1 || status=$?
    [ "$status" -ne 0 ] || fail "$2 compiled with $(basename "$1"): $(cat "$dir/log")"
    [ "$status" -lt 128 ] || fail "$(basename "$1") crashed (status $status) on $2"
    grep -q "$3" "$dir/log" || fail "$(basename "$1") on $2: expected '$3' in: $(cat "$dir/log")"
}

python3 - "$dir/deep.lats" <<'EOF'
import sys
depth = 30000
open(sys.argv[1], "w").write("(fn main () (return " + "(+ 1 " * depth + "1" + ")" * depth + "))\n")
EOF
expect_error "$dir/lats" "$dir/deep.lats" "nesting depth limit"

printf '(fn main () (return 0))\n(fn main () (return 1))\n' > "$dir/dup.lats"
expect_error "$dir/lats" "$dir/dup.lats" "duplicate definition of function 'main'"

printf '(fn main () (return 0x))\n' > "$dir/hex.lats"
expect_error "$dir/lats" "$dir/hex.lats" "invalid integer literal"

# Valid programs still compile (calls before definitions and externs are not duplicates)
printf '(extern puts (s))\n(fn main () (return (helper)))\n(fn helper () (return 0))\n' > "$dir/ok.lats"
"$dir/lats" "$dir/ok.lats" -o "$dir/ok.o" >/dev/null || fail "forward call rejected by compiler.lats"
$CC -no-pie "$dir/ok.o" -o "$dir/ok" && "$dir/ok" || fail "compiler.lats output returned nonzero"

echo "r7_selfhost_test: PASS"
