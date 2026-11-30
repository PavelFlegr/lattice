#!/bin/sh
# cmd: sh examples/r7_bootstrap_unwind_test.sh $LATTICE "$R7_TMP"
# Objects from the self-hosted compiler (bootstrap/compiler.lats) carry .eh_frame, so a C
# callback can unwind through their frames (r7_bootstrap_unwind.c). build-sys and
# bootstrap/compiler.lat, which this test also covered, are gone. (`lattice compile` inlines
# r7_lats_inner, so its object would not show both frames.)
set -eu
L=$1; T=$2
CC=${CC:-cc}
$L compile bootstrap/compiler.lats -o "$T/lats_s1" >/dev/null

"$T/lats_s1" examples/r7_bootstrap_unwind.lats -o "$T/lats1.o" >/dev/null
for o in lats1; do
    if readelf --debug-dump=frames "$T/$o.o" 2>&1 >/dev/null | grep -q .; then
        echo "readelf reported problems in $o.o .eh_frame"; exit 1
    fi
    $CC -no-pie -rdynamic examples/r7_bootstrap_unwind.c "$T/$o.o" -o "$T/unwind_$o"
    "$T/unwind_$o" lats
done
echo "r7_bootstrap_unwind: PASS"
