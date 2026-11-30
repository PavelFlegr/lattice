#!/bin/sh
# Regression tests. Each file is one test:
#   regress/run/*.lats     must compile, run and exit 0 (return non-zero when a result is wrong).
#   regress/gpu/*.lats     same, but need a CUDA GPU; run only with --gpu.
#   regress/reject/*.lats  must fail to compile, with stderr containing the text after
#                          "; expect-error: " on the file's first line.
#   regress/abort/*.lats   must compile, then exit non-zero (a runtime check fired) with
#                          output containing the text after "; expect-abort: " on line 1.
# A line "; lattice-flags: ..." in the first five lines adds compile options (e.g. --safe-default).
# Usage: regress/run.sh [--gpu] [path/to/lattice]
set -u
dirs="run reject abort"
if [ "${1:-}" = "--gpu" ]; then dirs="gpu"; shift; fi
lattice=${1:-./lattice}
here=$(dirname "$0")
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
pass=0; fail=0
for d in $dirs; do
    for t in "$here/$d"/*.lats; do
        [ -e "$t" ] || continue
        name=$d/$(basename "$t" .lats)
        flags=$(head -n 5 "$t" | sed -n 's/^; lattice-flags: //p')
        if [ "$d" = reject ]; then
            want=$(head -n 1 "$t" | sed -n 's/^; expect-error: //p')
            if [ -z "$want" ]; then echo "FAIL $name: first line lacks '; expect-error: '"; fail=$((fail+1)); continue; fi
            if "$lattice" compile "$t" -o "$tmp/bin" $flags >"$tmp/out" 2>&1; then
                echo "FAIL $name: compiled, expected error: $want"; fail=$((fail+1))
            elif grep -qF -- "$want" "$tmp/out"; then pass=$((pass+1))
            else echo "FAIL $name: error lacks '$want':"; sed 's/^/    /' "$tmp/out"; fail=$((fail+1)); fi
        elif [ "$d" = abort ]; then
            want=$(head -n 1 "$t" | sed -n 's/^; expect-abort: //p')
            if [ -z "$want" ]; then echo "FAIL $name: first line lacks '; expect-abort: '"; fail=$((fail+1)); continue; fi
            if ! "$lattice" compile "$t" -o "$tmp/bin" $flags >"$tmp/out" 2>&1; then
                echo "FAIL $name: compile failed:"; sed 's/^/    /' "$tmp/out"; fail=$((fail+1))
            elif timeout 60 "$tmp/bin" >"$tmp/out" 2>&1; then
                echo "FAIL $name: exited 0, expected abort: $want"; fail=$((fail+1))
            elif grep -qF -- "$want" "$tmp/out"; then pass=$((pass+1))
            else echo "FAIL $name: abort output lacks '$want':"; sed 's/^/    /' "$tmp/out"; fail=$((fail+1)); fi
        else
            if ! "$lattice" compile "$t" -o "$tmp/bin" $flags >"$tmp/out" 2>&1; then
                echo "FAIL $name: compile failed:"; sed 's/^/    /' "$tmp/out"; fail=$((fail+1))
            else
                timeout 60 "$tmp/bin" >"$tmp/out" 2>&1; status=$?
                if [ "$status" -ne 0 ]; then
                    echo "FAIL $name: exit $status:"; sed 's/^/    /' "$tmp/out"; fail=$((fail+1))
                else pass=$((pass+1)); fi
            fi
        fi
    done
done
echo "regress: $pass passed, $fail failed"
[ "$fail" -eq 0 ]
