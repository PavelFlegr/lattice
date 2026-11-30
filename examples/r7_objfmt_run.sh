#!/bin/sh
# Review-7 section E object-format checks (commands documented in r7_objfmt_test.lat).
# Usage: r7_objfmt_run.sh <lattice> <tmpdir>. The Win64 (mingw + wine) and Mach-O (ld64.lld)
# steps are skipped with a notice when those tools are not installed.
set -eu
L=$1; T=$2
$L compile examples/r7_objfmt_test.lats -o "$T/objfmt.o"
$L compile examples/r7_objfmt_plan_test.lats -o "$T/objfmt_plan.o"
if readelf --debug-dump=frames "$T/objfmt.o" "$T/objfmt_plan.o" 2>&1 >/dev/null | grep -q .; then
    echo "readelf reported problems in .eh_frame"; exit 1
fi
gcc -rdynamic examples/r7_objfmt_unwind.c "$T/objfmt.o" "$T/objfmt_plan.o" -o "$T/unwind"
"$T/unwind"
# The same through the direct (non-IR) code generator, which --no-red-zone forces
$L compile examples/r7_objfmt_test.lats -o "$T/objfmt_direct.o" --no-red-zone
gcc -rdynamic examples/r7_objfmt_unwind.c "$T/objfmt_direct.o" "$T/objfmt_plan.o" -o "$T/unwind_direct"
"$T/unwind_direct"
g++ -O2 examples/r7_objfmt_unwind_cxx.cpp "$T/objfmt.o" -o "$T/unwind_cxx"
"$T/unwind_cxx"
gcc -shared "$T/objfmt.o" -o "$T/libobjfmt.so"
"$T/unwind" --dlopen "$T/libobjfmt.so"
if command -v ld.lld >/dev/null; then
    gcc -shared -fuse-ld=lld "$T/objfmt.o" -o "$T/libobjfmt_lld.so"
    "$T/unwind" --dlopen "$T/libobjfmt_lld.so"
fi
if command -v x86_64-w64-mingw32-gcc >/dev/null && command -v wine >/dev/null; then
    $L compile examples/r7_objfmt_test.lats -o "$T/objfmt.obj" --target=win64
    x86_64-w64-mingw32-gcc examples/r7_objfmt_win64.c "$T/objfmt.obj" -o "$T/objfmt.exe"
    WINEDEBUG=-all wine "$T/objfmt.exe"
else
    echo "r7_objfmt: SKIP Win64 unwind check (needs x86_64-w64-mingw32-gcc and wine)"
fi
if command -v ld64.lld >/dev/null; then
    $L compile examples/r7_objfmt_test.lats -o "$T/objfmt_macho.o" --target=macos
    ld64.lld -arch x86_64 -platform_version macos 11.0 11.0 -dylib -undefined dynamic_lookup \
        -o "$T/libobjfmt.dylib" "$T/objfmt_macho.o"
else
    echo "r7_objfmt: SKIP Mach-O link check (needs ld64.lld)"
fi
$L compile examples/r7_objfmt_direct_test.lats -o "$T/direct" --direct-elf
"$T/direct"
if readelf -lW "$T/direct" | grep -q ' RWE '; then echo "--direct-elf output has an RWX segment"; exit 1; fi
echo "r7_objfmt: PASS"
