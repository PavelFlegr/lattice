/* Harness for examples/r7_lower_flags_thunk_test.lat: a __x86_return_thunk that counts
 * the returns routed through it (it is jumped to with the return address on the stack). */
#include <stdint.h>

uint64_t lat_thunk_count;

__asm__(".text\n"
        ".globl __x86_return_thunk\n"
        "__x86_return_thunk:\n"
        "    incq lat_thunk_count(%rip)\n"
        "    ret\n");
