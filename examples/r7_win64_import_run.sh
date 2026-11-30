#!/bin/sh
# Checks for examples/r7_win64_import_test.lats. Usage: r7_win64_import_run.sh <lattice> <tmpdir>.
# The mingw + wine steps are skipped with a notice when those tools are not installed.
set -eu
L=$1; T=$2
# Other targets ignore dllimport: the ELF object refers to the plain symbol (through the GOT)
$L compile examples/r7_win64_import_test.lats -o "$T/import.o" >/dev/null
nm -u "$T/import.o" | grep -q ' r7_dll_counter$' || { echo "ELF object lacks r7_dll_counter"; exit 1; }
if nm -u "$T/import.o" | grep -q '__imp_'; then echo "ELF object refers to __imp_ symbols"; exit 1; fi

if ! command -v x86_64-w64-mingw32-gcc >/dev/null || ! command -v wine >/dev/null; then
    echo "r7_win64_import: SKIP Win64 DLL check (needs x86_64-w64-mingw32-gcc and wine)"
    exit 0
fi
$L compile examples/r7_win64_import_test.lats -o "$T/import.obj" --target=win64 >/dev/null
$L compile examples/r7_win64_import_lats.lats -o "$T/import_lats.obj" --target=win64 >/dev/null
x86_64-w64-mingw32-nm -u "$T/import.obj" | grep -q ' __imp_r7_dll_counter$' \
    || { echo "COFF object does not use __imp_r7_dll_counter"; exit 1; }
x86_64-w64-mingw32-gcc -shared examples/r7_win64_import_dll.c -o "$T/r7_win64_import_dll.dll" \
    -Wl,--out-implib,"$T/libr7_win64_import_dll.a"
x86_64-w64-mingw32-gcc examples/r7_win64_import.c "$T/import.obj" "$T/import_lats.obj" \
    -L"$T" -lr7_win64_import_dll -o "$T/import.exe"
x86_64-w64-mingw32-gcc examples/r7_win64_import.c "$T/import.obj" "$T/import_lats.obj" \
    -L"$T" -lr7_win64_import_dll -Wl,--disable-auto-import -o "$T/import_noauto.exe"
# wine finds the DLL next to the executable
WINEDEBUG=-all wine "$T/import.exe"
WINEDEBUG=-all wine "$T/import_noauto.exe"
echo "r7_win64_import: PASS"
