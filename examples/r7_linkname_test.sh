#!/bin/sh
# Extern link names and bindgen target ABIs. Exits non-zero on the first failure.
# cmd: sh examples/r7_linkname_test.sh ./lattice
#   - `extern fn/global ... link "sym"` (.lat) and (link "sym") (.lats) call a C symbol under
#     another Lattice name, on ELF, COFF and Mach-O; conflicting declarations are errors
#   - build-sys and the bootstrap compilers reject link names clearly
#   - bindgen binds __asm__-labelled functions under their C name: strtol("0b101") == 5 as in C
#   - bindgen --target=win64: long is 32 bits, wchar_t 16, checked against mingw C under wine
set -eu
LATTICE=${1:-./lattice}
case "$LATTICE" in /*) ;; *) LATTICE="$PWD/$LATTICE" ;; esac
CC=${CC:-cc}
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT

fail() { echo "r7_linkname_test FAIL: $*" >&2; exit 1; }
expect_line() { grep -qxF "$1" "$2" || fail "expected line '$1' in $2:
$(cat "$2")"; }
# expect_error <file> <message part> [compile flags]: compiling file fails with that message
expect_error() {
    f=$1; msg=$2; shift 2
    if "$LATTICE" compile "$f" -o "$dir/err_out" "$@" >"$dir/err.txt" 2>&1; then fail "$f compiled"; fi
    grep -qF "$msg" "$dir/err.txt" || fail "$f: expected '$msg', got: $(cat "$dir/err.txt")"
}

# --- Link names in .lat -------------------------------------------------------------------
# strtol is declared in an import that follows the call; c_strtol_old links to the pre-C23
# strtol; __isoc23_strtol is also called directly (one symbol for both names).
cat > "$dir/decls.lat" <<'EOF'
extern fn strtol(s: ptr, end: ptr, base: i64) -> i64 link "__isoc23_strtol"
EOF
cat > "$dir/link.lat" <<'EOF'
extern fn printf(fmt: ptr, ...) -> i32
extern fn c_strtol_old(s: ptr, end: ptr, base: i64) -> i64 link "strtol"
extern global env_ptr link "environ"
fn main() {
    printf("%ld %ld %ld %d\n", strtol("0b101", 0, 0), c_strtol_old("0b101", 0, 0),
           __isoc23_strtol("0b11", 0, 0), load64(env_ptr) != 0)
    return 0
}
import "decls.lat"
EOF
"$LATTICE" compile "$dir/link.lat" -o "$dir/link" >/dev/null
[ "$("$dir/link")" = "5 0 3 1" ] || fail "link names: got '$("$dir/link")', want '5 0 3 1'"
nm "$dir/link" | grep -q ' U __isoc23_strtol' || fail "ELF: no __isoc23_strtol reference"

"$LATTICE" compile "$dir/link.lat" -o "$dir/link.obj" --target=win64 >/dev/null
objdump -t "$dir/link.obj" > "$dir/coff_syms.txt"
for sym in __isoc23_strtol strtol environ; do
    grep -q " $sym\$" "$dir/coff_syms.txt" || fail "COFF: no symbol $sym"
done
if grep -q ' c_strtol_old$\| env_ptr$' "$dir/coff_syms.txt"; then fail "COFF: Lattice names leaked as symbols"; fi

"$LATTICE" compile "$dir/link.lat" -o "$dir/link_macos.o" --target=macos >/dev/null
llvm-nm "$dir/link_macos.o" > "$dir/macho_syms.txt"
for sym in ___isoc23_strtol _strtol _environ; do
    grep -q " $sym\$" "$dir/macho_syms.txt" || fail "Mach-O: no symbol $sym"
done

# --- Link names in .lats ------------------------------------------------------------------
cat > "$dir/link.lats" <<'EOF'
(extern printf ((fmt ptr) ...) -> i32)
(extern strtol ((s ptr) (end ptr) (base i64)) -> i64 (link "__isoc23_strtol"))
(extern c_abs (x) (link "labs"))
(extern-global env_ptr (link "environ"))
(fn main ()
  (printf "%ld %ld %d\n" (strtol "0b101" 0 0) (c_abs -7) (!= (load64 env_ptr) 0))
  (return 0))
EOF
"$LATTICE" compile "$dir/link.lats" -o "$dir/link_lats" >/dev/null
[ "$("$dir/link_lats")" = "5 7 1" ] || fail ".lats link names: got '$("$dir/link_lats")'"

# --- Conflicts and malformed link names ---------------------------------------------------
printf 'import "decls.lat"\nextern fn strtol(s: ptr, end: ptr, base: i64) -> i64\nfn main() { return 0 }\n' > "$dir/e1.lat"
expect_error "$dir/e1.lat" "redeclared with a different link name"
printf 'import "decls.lat"\nfn strtol(a, b, c) { return 0 }\nfn main() { return 0 }\n' > "$dir/e2.lat"
expect_error "$dir/e2.lat" "cannot also be defined"
printf 'fn strtol(a, b, c) { return 0 }\nimport "decls.lat"\nfn main() { return 0 }\n' > "$dir/e3.lat"
expect_error "$dir/e3.lat" "is defined in this program"
printf 'extern fn f() link "a b"\nfn main() { return 0 }\n' > "$dir/e4.lat"
expect_error "$dir/e4.lat" "not allowed in a symbol"
printf 'extern fn f() link g\nfn main() { return 0 }\n' > "$dir/e5.lat"
expect_error "$dir/e5.lat" "expected a string symbol name after 'link'"
printf 'extern global g link "x"\nextern global g link "y"\nfn main() { return 0 }\n' > "$dir/e6.lat"
expect_error "$dir/e6.lat" "redeclared with a different link name"
printf '(extern f () (link sym))\n(fn main () (return 0))\n' > "$dir/e7.lats"
expect_error "$dir/e7.lats" '(link "symbol")'

# --- build-sys and the bootstrap compilers reject link names ------------------------------
printf 'extern fn strtol(s, e, b) link "__isoc23_strtol"\nfn main() { return 0 }\n' > "$dir/bs.lat"
if "$LATTICE" build-sys "$dir/bs.lat" -o "$dir/bs.o" 2>"$dir/bs.err"; then fail "build-sys accepted a link name"; fi
grep -qF "link names on extern fn are not supported by build-sys" "$dir/bs.err" || fail "build-sys: $(cat "$dir/bs.err")"
"$LATTICE" build-sys bootstrap/compiler.lat -o "$dir/stage1.o" >/dev/null
$CC -no-pie "$dir/stage1.o" -o "$dir/stage1"
if "$dir/stage1" "$dir/bs.lat" -o "$dir/bs1.o" >"$dir/bs1.err" 2>&1; then fail "bootstrap .lat accepted a link name"; fi
grep -qF "link names on extern fn are not supported by the bootstrap compiler" "$dir/bs1.err" || fail "bootstrap .lat: $(cat "$dir/bs1.err")"
"$LATTICE" compile bootstrap/compiler.lats -o "$dir/lats_stage1" >/dev/null
printf '(extern strtol (s e b) (link "__isoc23_strtol"))\n(fn main () (return 0))\n' > "$dir/bs.lats"
if "$dir/lats_stage1" "$dir/bs.lats" -o "$dir/bs2.o" >"$dir/bs2.err" 2>&1; then fail "bootstrap .lats accepted a link name"; fi
grep -qF "(link ...) on extern is not supported by the bootstrap compiler" "$dir/bs2.err" || fail "bootstrap .lats: $(cat "$dir/bs2.err")"

# --- bindgen: __asm__ labels become link names --------------------------------------------
"$LATTICE" bindgen /usr/include/stdlib.h -o "$dir/stdlib_bind.lat" 2>/dev/null
strtol_line='extern fn strtol(a0: ptr, a1: ptr, a2: i64) -> i64 link "__isoc23_strtol"'
expect_line "$strtol_line" "$dir/stdlib_bind.lat"
# Import only that binding: linking all of stdlib.h's would drag in mktemp's link warning
grep -xF "$strtol_line" "$dir/stdlib_bind.lat" > "$dir/strtol_bind.lat"
cat > "$dir/strtol_test.lat" <<'EOF'
import "strtol_bind.lat"
extern fn printf(fmt: ptr, ...) -> i32
fn main() {
    printf("%ld\n", strtol("0b101", 0, 0))
    return 0
}
EOF
"$LATTICE" compile "$dir/strtol_test.lat" -o "$dir/strtol_test" >/dev/null
printf '#include <stdio.h>\n#include <stdlib.h>\nint main(void) { printf("%%ld\\n", strtol("0b101", 0, 0)); return 0; }\n' > "$dir/strtol_c.c"
$CC "$dir/strtol_c.c" -o "$dir/strtol_c"
[ "$("$dir/strtol_test")" = "$("$dir/strtol_c")" ] || fail "strtol: Lattice $("$dir/strtol_test") vs C $("$dir/strtol_c")"
[ "$("$dir/strtol_test")" = 5 ] || fail "strtol(\"0b101\") = $("$dir/strtol_test"), want 5 (C23)"

# Darwin asm labels are raw Mach-O symbols: one '_' is removed for the link name
printf 'typedef struct DIR DIR;\nDIR *opendir(const char *) __asm("_" "opendir" "$INODE64");\n' > "$dir/darwin.h"
"$LATTICE" bindgen "$dir/darwin.h" --no-cpp --target=macos -o "$dir/darwin.lat" 2>/dev/null
expect_line 'extern fn opendir(a0: ptr) -> ptr link "opendir$INODE64"' "$dir/darwin.lat"

# --- bindgen --target=win64 ---------------------------------------------------------------
cat > "$dir/win_abi.h" <<'EOF'
#include <stddef.h>
long ret_long_garbage(void);
unsigned long ret_ulong_garbage(void);
wchar_t ret_wchar_garbage(void);
size_t ret_size_big(void);
long add_long(long a, long b);
unsigned long add_ulong(unsigned long a, unsigned long b);
size_t size_add(size_t a, size_t b);
long long add_llong(long long a, long long b);
EOF
"$LATTICE" bindgen "$dir/win_abi.h" -o "$dir/lin_abi.lat" 2>/dev/null
expect_line 'extern fn add_long(a0: i64, a1: i64) -> i64' "$dir/lin_abi.lat"
expect_line 'extern fn ret_wchar_garbage() -> i32' "$dir/lin_abi.lat"
# Without a preprocessor the win64 widths come from bindgen's own tables
printf 'long f(void);\nunsigned long g(void);\nwchar_t h(void);\nlong long k(void);\n' > "$dir/raw.h"
"$LATTICE" bindgen "$dir/raw.h" --no-cpp --target=win64 -o "$dir/raw.lat" 2>/dev/null
expect_line 'extern fn f() -> i32' "$dir/raw.lat"
expect_line 'extern fn g() -> u32' "$dir/raw.lat"
expect_line 'extern fn h() -> u16' "$dir/raw.lat"
expect_line 'extern fn k() -> i64' "$dir/raw.lat"

if ! command -v x86_64-w64-mingw32-gcc >/dev/null || ! command -v wine >/dev/null; then
    echo "r7_linkname_test: SKIP win64 run (needs x86_64-w64-mingw32-gcc and wine)"
    # link "sym" together with dllimport: Win64 code loads the IAT entry of the link name
printf 'extern global env link "environ" dllimport\nfn main() { return load64(env) }\n' > "$dir/imp.lat"
printf '(extern-global env2 dllimport (link "environ"))\n(fn main () (return (load64 env2)))\n' > "$dir/imp.lats"
for src in imp.lat imp.lats; do
    "$LATTICE" compile "$dir/$src" -o "$dir/$src.obj" --target=win64 --freestanding >/dev/null \
        || fail "$src: link + dllimport did not compile"
    objdump -t "$dir/$src.obj" | grep -q ' __imp_environ$' || fail "$src: no __imp_environ symbol"
done

echo "r7_linkname_test: PASS"
    exit 0
fi
"$LATTICE" bindgen "$dir/win_abi.h" --target=win64 -o "$dir/win_abi.lat" 2>"$dir/win.err" || fail "bindgen win64: $(cat "$dir/win.err")"
expect_line '# Target ABI: x86-64 Windows (LLP64), for compile --target=win64' "$dir/win_abi.lat"
expect_line 'extern fn ret_long_garbage() -> i32' "$dir/win_abi.lat"
expect_line 'extern fn ret_ulong_garbage() -> u32' "$dir/win_abi.lat"
expect_line 'extern fn ret_wchar_garbage() -> u16' "$dir/win_abi.lat"
expect_line 'extern fn ret_size_big() -> i64' "$dir/win_abi.lat"
expect_line 'extern fn add_llong(a0: i64, a1: i64) -> i64' "$dir/win_abi.lat"

# The *_garbage functions leave junk above the C return type in rax, as the ABI allows
cat > "$dir/win_abi.c" <<'EOF'
#include "win_abi.h"
__asm__(".text\n"
        ".globl ret_long_garbage\nret_long_garbage:\n\tmovabsq $0x12345678FFFFFFFF, %rax\n\tret\n"
        ".globl ret_ulong_garbage\nret_ulong_garbage:\n\tmovabsq $0x1234567880000000, %rax\n\tret\n"
        ".globl ret_wchar_garbage\nret_wchar_garbage:\n\tmovabsq $0x12345678ABCDFFFF, %rax\n\tret\n");
size_t ret_size_big(void) { return (size_t)0x123456789ull; }
long add_long(long a, long b) { return a + b; }
unsigned long add_ulong(unsigned long a, unsigned long b) { return a + b; }
size_t size_add(size_t a, size_t b) { return a + b; }
long long add_llong(long long a, long long b) { return a + b; }
EOF
cat > "$dir/win_main.lat" <<'EOF'
import "win_abi.lat"
extern fn c_add32(a: i64, b: i64) -> i32 link "add_long"
fn main() {
    if ret_long_garbage() != -1 { return 1 }
    if ret_ulong_garbage() != 2147483648 { return 2 }
    if ret_wchar_garbage() != 65535 { return 3 }
    if ret_size_big() != 4886718345 { return 4 }
    if add_long(2147483646, 1) != 2147483647 { return 5 }
    if add_long(-2147483647, -1) != -2147483648 { return 6 }
    if add_ulong(4294967295, 1) != 0 { return 7 }
    if size_add(4294967295, 1) != 4294967296 { return 8 }
    if add_llong(4294967295, 1) != 4294967296 { return 9 }
    if c_add32(-2, 1) != -1 { return 10 }
    return 0
}
EOF
"$LATTICE" compile "$dir/win_main.lat" -o "$dir/win_main.obj" --target=win64 >/dev/null
x86_64-w64-mingw32-gcc "$dir/win_main.obj" "$dir/win_abi.c" -I"$dir" -o "$dir/win_main.exe"
status=0
WINEDEBUG=-all wine "$dir/win_main.exe" >/dev/null 2>&1 || status=$?
[ "$status" = 0 ] || fail "win64 ABI check failed with exit code $status"

echo "r7_linkname_test: PASS"
