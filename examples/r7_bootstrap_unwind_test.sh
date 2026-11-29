#!/bin/sh
# cmd: sh examples/r7_bootstrap_unwind_test.sh $LATTICE "$R7_TMP"
# Objects from build-sys and from the self-hosted compilers (bootstrap/compiler.lat and
# compiler.lats) carry .eh_frame, so a C callback can unwind through their frames
# (r7_bootstrap_unwind.c). build-sys and compiler.lat write the same bytes, which
# `make bootstrap` checks.
set -eu
L=$1; T=$2
CC=${CC:-cc}
$L build-sys bootstrap/compiler.lat -o "$T/lat_s1.o" >/dev/null
$CC -no-pie "$T/lat_s1.o" -o "$T/lat_s1"
$L compile bootstrap/compiler.lats -o "$T/lats_s1" >/dev/null

$L build-sys examples/r7_bootstrap_unwind.lat -o "$T/sys0.o" >/dev/null
"$T/lat_s1" examples/r7_bootstrap_unwind.lat -o "$T/sys1.o" >/dev/null
"$T/lats_s1" examples/r7_bootstrap_unwind.lats -o "$T/lats1.o" >/dev/null
cmp "$T/sys0.o" "$T/sys1.o"
for o in sys0 sys1 lats1; do
    if readelf --debug-dump=frames "$T/$o.o" 2>&1 >/dev/null | grep -q .; then
        echo "readelf reported problems in $o.o .eh_frame"; exit 1
    fi
done
$CC -no-pie -rdynamic examples/r7_bootstrap_unwind.c "$T/sys0.o" -o "$T/unwind_sys"
"$T/unwind_sys" sys
$CC -no-pie -rdynamic examples/r7_bootstrap_unwind.c "$T/lats1.o" -o "$T/unwind_lats"
"$T/unwind_lats" lats
echo "r7_bootstrap_unwind: PASS"
