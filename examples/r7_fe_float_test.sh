#!/bin/sh
# Review-7 front-end regressions on the direct (non-IR) path. regress/run/r7_fe_float.lats and
# regress/reject/r7_fe_*.lats run on the optimizing IR path in regress/run.sh; here the same
# programs are compiled with --no-red-zone, which takes the direct path, and the self-hosted
# bootstrap/compiler.lats must reject an oversized literal and an unknown escape too.
# Usage: sh examples/r7_fe_float_test.sh <lattice>
set -eu
L=$(realpath "$1"); R=$(pwd); T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
"$L" compile regress/run/r7_fe_float.lats -o "$T/direct" --no-red-zone >/dev/null
"$T/direct" >/dev/null
for f in regress/reject/r7_fe_*.lats; do
    want=$(head -n 1 "$f" | sed -n 's/^; expect-error: //p')
    if "$L" compile "$f" -o "$T/out" --no-red-zone >"$T/log" 2>&1; then
        echo "FAIL $f: compiled on the direct path"; exit 1
    fi
    grep -qF -- "$want" "$T/log" || { echo "FAIL $f: expected '$want', got:"; cat "$T/log"; exit 1; }
done
cd "$T"
"$L" compile "$R/bootstrap/compiler.lats" -o lats_s1 >/dev/null
printf '(fn main () (return 18446744073709551616))\n' > ov.lats
printf '(extern puts (s))\n(fn main () (puts "a\\q") (return 0))\n' > esc.lats
for f in ov.lats esc.lats; do
    if ./lats_s1 $f -o x.o >/dev/null 2>&1; then echo "FAIL: compiler.lats accepted $f"; exit 1; fi
done
echo "r7_fe_float (direct path + self-hosted rejects): PASS"
