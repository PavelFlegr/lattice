#!/bin/sh
# Every program here must fail to compile with the error named on its `; expect-error:` line
# (extra compile flags on an optional `; flags:` line). Usage: run.sh <lattice> <tmpdir>
lattice=$1; tmp=$2
for f in examples/r7_lower_flags_reject/*.lats; do
    exp=$(sed -n 's/^; expect-error: //p' "$f")
    flags=$(sed -n 's/^; flags: //p' "$f")
    # shellcheck disable=SC2086 # flags are deliberately word-split
    if "$lattice" compile "$f" -o "$tmp/reject_out" $flags >"$tmp/reject.log" 2>&1; then
        echo "FAIL $f: compiled, expected error: $exp"; exit 1
    fi
    grep -qF -e "$exp" "$tmp/reject.log" || { echo "FAIL $f: expected error: $exp"; cat "$tmp/reject.log"; exit 1; }
done
echo "r7_lower_flags_reject: all rejected"
