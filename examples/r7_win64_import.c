/*
 * Executable side of examples/r7_win64_import_test.lat (runs under wine): the Lattice
 * functions reach r7_dll_counter / r7_dll_table, which live in r7_win64_import_dll.dll,
 * through __imp_ import slots. Exits nonzero on a failed check.
 */
#include <stdio.h>

__declspec(dllimport) long long r7_dll_counter;
__declspec(dllimport) long long r7_dll_get_counter(void);
__declspec(dllimport) void r7_dll_set_counter(long long v);
__declspec(dllimport) long long r7_dll_get_table(int i);

long long r7_import_bump(void);
long long r7_import_read(void);
long long r7_import_addr(void);
long long r7_import_fill_table(long long k);
long long r7_import_lats_read(void);

static int failures;
static void check(int ok, const char *what) {
    printf("%s: %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) failures++;
}

int main(void) {
    check(r7_import_read() == 41, "Lattice reads the DLL's initial value");
    check(r7_import_bump() == 42 && r7_dll_get_counter() == 42, "a Lattice write is seen by the DLL");
    r7_dll_set_counter(1000);
    check(r7_import_read() == 1000, "a DLL write is seen by Lattice");
    check(r7_import_lats_read() == 1000, "the .lats (extern-global NAME dllimport) form reads it too");
    check((void *)(long long)r7_import_addr() == (void *)&r7_dll_counter, "the address is the DLL's variable");
    check(r7_import_fill_table(5) == 15 && r7_dll_get_table(1) == 5 && r7_dll_get_table(2) == 10,
          "Lattice stores into the DLL's array");
    printf("r7_win64_import: %s\n", failures ? "FAIL" : "PASS");
    return failures ? 1 : 0;
}
