#!/bin/sh
# AArch64 regression tests, run under qemu-aarch64 (-cpu max: NEON, SVE, SME).
# Each regress/arm64/NAME.c is a freestanding harness (see a64rt.h) that exits non-zero on a
# wrong result. Directives in its comments say what to build from regress/arm64/NAME.lats:
#   // build: PLAN    `lattice build NAME.lats PLAN`, linked in (symbol lat_<kernel>_<PLAN>)
#   // blobs          compile NAME.lats for the host and run it: its main writes each embedded
#                     AArch64 blob (contract/scan) to BLOB.bin, linked in as _binary_BLOB_bin_start
#   // sve-lengths    run once per SVE and SME vector length (128, 256, 512 and 2048 bits)
# Skips (exit 0) when clang, ld.lld, llvm-objcopy or qemu-aarch64 is missing.
# Usage: regress/arm64.sh [path/to/lattice]   (A64_KEEP=dir keeps the built harnesses there)
set -u
lattice=$(realpath "${1:-./lattice}")
here=$(cd "$(dirname "$0")" && pwd)
qemu=$(command -v qemu-aarch64-static || command -v qemu-aarch64 || true)
for tool in clang ld.lld llvm-objcopy; do
    command -v $tool >/dev/null 2>&1 || { echo "regress arm64: skipped ($tool not found)"; exit 0; }
done
[ -n "$qemu" ] || { echo "regress arm64: skipped (qemu-aarch64 not found)"; exit 0; }
tmp=${A64_KEEP:-$(mktemp -d)}; [ -n "${A64_KEEP:-}" ] || trap 'rm -rf "$tmp"' EXIT
pass=0; fail=0
for harness in "$here"/arm64/*.c; do
    [ -e "$harness" ] || continue
    name=$(basename "$harness" .c)
    src="$here/arm64/$name.lats"
    work="$tmp/$name"; mkdir -p "$work"
    objs=""; ok=1
    for plan in $(sed -n 's|^// build: *||p' "$harness"); do
        if ! "$lattice" build "$src" "$plan" -o "$work/$plan.o" >"$work/log" 2>&1; then ok=0; break; fi
        objs="$objs $work/$plan.o"
    done
    if [ $ok = 1 ] && grep -q '^// blobs' "$harness"; then
        if "$lattice" compile "$src" -o "$work/dump" >"$work/log" 2>&1 && (cd "$work" && ./dump >log 2>&1); then
            for bin in "$work"/*.bin; do
                [ -e "$bin" ] || continue
                b=$(basename "$bin" .bin)
                (cd "$work" && llvm-objcopy -I binary -O elf64-littleaarch64 \
                    --rename-section=.data=.text,alloc,load,readonly,code "$b.bin" "$b.blob.o") || ok=0
                objs="$objs $work/$b.blob.o"
            done
        else ok=0; fi
    fi
    if [ $ok = 0 ]; then echo "FAIL arm64/$name: lattice failed:"; sed 's/^/    /' "$work/log"; fail=$((fail+1)); continue; fi
    if ! clang --target=aarch64-linux-gnu -march=armv8-a -O1 -ffreestanding -fno-builtin -nostdlib -static \
            -fno-stack-protector -fuse-ld=lld -I"$here/arm64" "$harness" $objs -o "$work/t" >"$work/log" 2>&1; then
        echo "FAIL arm64/$name: harness build failed:"; sed 's/^/    /' "$work/log"; fail=$((fail+1)); continue
    fi
    lengths=128
    grep -q '^// sve-lengths' "$harness" && lengths="128 256 512 2048"
    for bits in $lengths; do
        timeout 60 "$qemu" -cpu "max,sve-default-vector-length=$((bits / 8)),sme-default-vector-length=$((bits / 8))" "$work/t" >"$work/out" 2>&1
        rc=$?
        if [ $rc -ne 0 ]; then
            echo "FAIL arm64/$name (SVE $bits-bit): exit $rc:"; sed 's/^/    /' "$work/out"; fail=$((fail+1)); continue 2
        fi
    done
    pass=$((pass+1))
done
echo "regress arm64: $pass passed, $fail failed"
[ "$fail" -eq 0 ]
