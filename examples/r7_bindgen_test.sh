#!/bin/sh
# Regression checks for `lattice bindgen` (review 7, G9). Exits non-zero on the first failure.
# cmd: sh examples/r7_bindgen_test.sh ./lattice
#   - C23 [[attributes]] do not turn int returns into ptr
#   - enum returns use the enum's real underlying type, checked against the C compiler
#   - __asm__("sym") redirects bind the C name with link "sym" (glibc C23 strtol parses "0b101")
#   - functions returning function pointers bind as ptr; sizeof in an initializer is no function
#   - a failed preprocessor run is an error
set -eu
LATTICE=${1:-./lattice}
case "$LATTICE" in /*) ;; *) LATTICE="$PWD/$LATTICE" ;; esac
CC=${CC:-cc}
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT

fail() { echo "r7_bindgen_test FAIL: $*" >&2; exit 1; }
expect_line() { grep -qxF "$1" "$2" || fail "expected line '$1' in $2:
$(cat "$2")"; }

cat > "$dir/t.h" <<'EOF'
#include <stdint.h>
[[nodiscard]] int attr_ret(int x);
[[gnu::const, nodiscard]] unsigned attr_ret2([[maybe_unused]] int x);
enum Small { S_A, S_B };
enum Neg { N_A = -1, N_B = 2 };
enum Big { B_A = 0x80000000 };
enum Huge { H_A = 0x100000000 };
enum __attribute__((packed)) Packed { P_A = 1, P_B = 200 };
enum Packed2 { P2_A = -3 } __attribute__((packed));
enum Fixed : uint8_t { F_A = 1 };
enum Fixed2 : long long { F2_A = 1 };
typedef enum { T_A = 1 << 3, T_B = T_A | 1, T_C = 'x' } TEnum;
typedef enum Neg NegT;
enum Neg2 { M_A = (int)0xFFFFFFFF, M_B = N_B * 2 };
enum Small ret_small(void);
enum Neg ret_neg(void);
enum Big ret_big(void);
enum Huge ret_huge(void);
enum Packed ret_packed(void);
enum Packed2 ret_packed2(void);
enum Fixed ret_fixed(void);
enum Fixed2 ret_fixed2(void);
TEnum ret_tenum(void);
NegT ret_negt(void);
enum Neg2 ret_neg2(void);
long my_strtol(const char *s, char **e, int b) __asm__("__isoc23_strtol");
void (*get_handler(int sig))(int);
int (*const get_cmp(void))(const void *, const void *);
int sized[sizeof(int)];
static const int K = sizeof(int);
EOF

"$LATTICE" bindgen "$dir/t.h" -o "$dir/t.lats" 2>"$dir/t.err" || fail "bindgen t.h: $(cat "$dir/t.err")"
expect_line '(extern attr_ret ((a0 i64)) -> i32)' "$dir/t.lats"
expect_line '(extern attr_ret2 ((a0 i64)) -> u32)' "$dir/t.lats"
expect_line '(extern my_strtol ((a0 ptr) (a1 ptr) (a2 i64)) -> i64 (link "__isoc23_strtol"))' "$dir/t.lats"
expect_line '(extern get_handler ((a0 i64)) -> ptr)' "$dir/t.lats"
expect_line '(extern get_cmp () -> ptr)' "$dir/t.lats"
if grep -q 'sizeof\|extern __isoc23_strtol' "$dir/t.lats"; then fail "variables or the asm label as a name were bound: $(cat "$dir/t.lats")"; fi

# Enum return types: ask the C compiler for each enum's size and signedness
cat > "$dir/enum_types.c" <<'EOF'
#include <stdio.h>
#include "t.h"
#define SHOW(fn, T) printf("(extern %s () -> %s%d)\n", fn, (T)-1 < 0 ? "i" : "u", (int)sizeof(T) * 8)
int main(void) {
    SHOW("ret_small", enum Small);   SHOW("ret_neg", enum Neg);       SHOW("ret_big", enum Big);
    SHOW("ret_huge", enum Huge);     SHOW("ret_packed", enum Packed); SHOW("ret_packed2", enum Packed2);
    SHOW("ret_fixed", enum Fixed);   SHOW("ret_fixed2", enum Fixed2); SHOW("ret_tenum", TEnum);
    SHOW("ret_negt", NegT);          SHOW("ret_neg2", enum Neg2);
    return 0;
}
EOF
$CC -std=gnu23 -I"$dir" "$dir/enum_types.c" -o "$dir/enum_types"
# Lattice has no u64 return; 64-bit values are i64 either way
"$dir/enum_types" | sed 's/-> u64)$/-> i64)/' > "$dir/enum_expected.txt"
while IFS= read -r line; do expect_line "$line" "$dir/t.lats"; done < "$dir/enum_expected.txt"

# glibc's C23 strtol redirect, end to end: the pre-C23 strtol parses "0b101" as 0
"$LATTICE" bindgen /usr/include/stdlib.h -o "$dir/stdlib_bind.lats" 2>/dev/null
strtol_line='(extern strtol ((a0 ptr) (a1 ptr) (a2 i64)) -> i64 (link "__isoc23_strtol"))'
expect_line "$strtol_line" "$dir/stdlib_bind.lats"
# Import only that binding: linking all of stdlib.h's would drag in mktemp's link warning
grep -xF "$strtol_line" "$dir/stdlib_bind.lats" > "$dir/strtol_bind.lats"
cat > "$dir/strtol_test.lats" <<'EOF'
(import "strtol_bind.lats")
(fn main ()
    (if (!= (strtol "0b101" 0 0) 5) (return 1))
    (return 0))
EOF
"$LATTICE" compile "$dir/strtol_test.lats" -o "$dir/strtol_test" >/dev/null
"$dir/strtol_test" || fail "strtol(\"0b101\") != 5"

# A header the preprocessor cannot handle is an error, not a raw-text fallback
printf '#include "r7_no_such_header.h"\nint f(void);\n' > "$dir/bad.h"
if "$LATTICE" bindgen "$dir/bad.h" -o "$dir/bad.lats" 2>/dev/null; then fail "failed cpp run was accepted"; fi
"$LATTICE" bindgen "$dir/bad.h" --no-cpp -o "$dir/bad.lats" 2>/dev/null || fail "--no-cpp should scan the raw header"
expect_line '(extern f () -> i32)' "$dir/bad.lats"

echo "r7_bindgen_test: PASS"
