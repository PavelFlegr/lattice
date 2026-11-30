#!/bin/sh
# AArch64 unwind-table checks for examples/r7_arm64_unwind_test.lats.
# Usage: r7_arm64_unwind_run.sh <lattice> <tmpdir>.
#   1. ELF: .eh_frame parses cleanly, has the AArch64 CIE (return address column 30) and an
#      FDE for the plan, relocated with R_AARCH64_PREL32.
#   2. ELF, run: an aarch64 static musl binary (zig cc = clang + lld + musl + LLVM
#      libunwind) under qemu-aarch64-static faults inside the plan and unwinds from the
#      SIGSEGV handler into main (r7_arm64_unwind.c). Skipped without zig/qemu.
#   3. Mach-O: __eh_frame parses cleanly and ld64.lld turns the FDE into a DWARF-mode
#      compact unwind entry (encoding 0x03xxxxxx) for the plan. Skipped without ld64.lld.
set -eu
L=$1; T=$2
$L build examples/r7_arm64_unwind_test.lats arm64_unwind_neon -o "$T/plan.o" >/dev/null
$L build examples/r7_arm64_unwind_test.lats arm64_unwind_macos -o "$T/plan_macho.o" >/dev/null

check_eh_frame() { # <object> <what>
    llvm-dwarfdump --eh-frame "$1" >"$T/eh.txt" 2>"$T/eh.err"
    if [ -s "$T/eh.err" ]; then cat "$T/eh.err"; echo "llvm-dwarfdump reported problems in $2"; exit 1; fi
    grep -q 'Return address column: 30' "$T/eh.txt" || { echo "$2: no AArch64 CIE"; exit 1; }
    grep -q ' FDE ' "$T/eh.txt" || { echo "$2: no FDE"; exit 1; }
}
check_eh_frame "$T/plan.o" "ELF .eh_frame"
llvm-readelf -r "$T/plan.o" | grep -q 'R_AARCH64_PREL32' || { echo ".rela.eh_frame lacks R_AARCH64_PREL32"; exit 1; }
check_eh_frame "$T/plan_macho.o" "Mach-O __eh_frame"

if command -v zig >/dev/null && command -v qemu-aarch64-static >/dev/null; then
    zig cc -target aarch64-linux-musl -static -O1 examples/r7_arm64_unwind.c "$T/plan.o" \
        -o "$T/unwind" -lunwind
    qemu-aarch64-static "$T/unwind"
else
    echo "r7_arm64_unwind: SKIP run under qemu (needs zig and qemu-aarch64-static)"
fi

if command -v ld64.lld >/dev/null; then
    ld64.lld -arch arm64 -platform_version macos 14.0 14.0 -dylib -undefined dynamic_lookup \
        -o "$T/plan.dylib" "$T/plan_macho.o"
    llvm-objdump --unwind-info "$T/plan.dylib" | grep -q 'encoding\[0\]: 0x03' \
        || { echo "ld64.lld produced no DWARF-mode unwind entry for the plan"; exit 1; }
else
    echo "r7_arm64_unwind: SKIP Mach-O link check (needs ld64.lld)"
fi
echo "r7_arm64_unwind: PASS"
