/*
 * Review-7 E2, Win64: .pdata/.xdata for examples/r7_objfmt_test.lat compiled with
 * --target=win64 (commands in its header; runs under wine). Exits nonzero on failure.
 *
 *  1. RtlVirtualUnwind from a C callback walks every Lattice frame back into an asm
 *     caller and recovers the rbx/r12-r15 values it pinned there.
 *  2. longjmp out of the callback: msvcrt's longjmp unwinds the Lattice frames with
 *     RtlUnwindEx, which needs the same tables.
 */
#include <windows.h>
#include <setjmp.h>
#include <stdio.h>

long long objfmt_outer(long long n);
long long objfmt_mid_p0(long long n);
long long objfmt_mid_direct(long long n);
long long objfmt_data[2] = { 7, 0 };

static int failures;
static void check(int ok, const char *what) {
    printf("%s: %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) failures++;
}

static const DWORD64 MAGIC[5] = {
    0x1111111111111111ull, 0x2222222222222222ull, 0x3333333333333333ull,
    0x4444444444444444ull, 0x5555555555555555ull,
};

/* Calls objfmt_outer(n) with MAGIC in rbx and r12-r15 */
long long objfmt_call_with_magic(long long n);
__asm__(
    ".text\n"
    ".globl objfmt_call_with_magic\n"
    ".def objfmt_call_with_magic; .scl 2; .type 32; .endef\n"
    ".seh_proc objfmt_call_with_magic\n"
    "objfmt_call_with_magic:\n"
    "  push %rbx\n  .seh_pushreg %rbx\n"
    "  push %r12\n  .seh_pushreg %r12\n"
    "  push %r13\n  .seh_pushreg %r13\n"
    "  push %r14\n  .seh_pushreg %r14\n"
    "  push %r15\n  .seh_pushreg %r15\n"
    "  sub $32, %rsp\n  .seh_stackalloc 32\n"
    "  .seh_endprologue\n"
    "  movabs $0x1111111111111111, %rbx\n"
    "  movabs $0x2222222222222222, %r12\n"
    "  movabs $0x3333333333333333, %r13\n"
    "  movabs $0x4444444444444444, %r14\n"
    "  movabs $0x5555555555555555, %r15\n"
    "  call objfmt_outer\n"
    ".globl objfmt_magic_ret\n"
    "objfmt_magic_ret:\n"
    "  add $32, %rsp\n"
    "  pop %r15\n  pop %r14\n  pop %r13\n  pop %r12\n  pop %rbx\n"
    "  ret\n"
    ".seh_endproc\n");
extern char objfmt_magic_ret[];

/* Is ip inside the function that starts at fn (per its .pdata entry)? */
static int ip_in_function(DWORD64 ip, void *fn) {
    DWORD64 base = 0;
    PRUNTIME_FUNCTION rf = RtlLookupFunctionEntry(ip, &base, NULL);
    return rf && base + rf->BeginAddress == (DWORD64)fn;
}

static int saw_mid_p0, saw_mid_direct, saw_outer, saw_magic, regs_ok;
static jmp_buf jump_out;
static int do_longjmp;

long long objfmt_cb(long long x) {
    CONTEXT ctx;
    RtlCaptureContext(&ctx);
    for (int depth = 0; depth < 16; depth++) {
        DWORD64 base = 0;
        PRUNTIME_FUNCTION rf = RtlLookupFunctionEntry(ctx.Rip, &base, NULL);
        if (!rf) {
            ctx.Rip = *(DWORD64 *)ctx.Rsp; /* leaf without unwind data */
            ctx.Rsp += 8;
        } else {
            void *handler_data;
            DWORD64 establisher;
            RtlVirtualUnwind(UNW_FLAG_NHANDLER, base, ctx.Rip, rf, &ctx, &handler_data, &establisher, NULL);
        }
        saw_mid_p0 |= ip_in_function(ctx.Rip, (void *)objfmt_mid_p0);
        saw_mid_direct |= ip_in_function(ctx.Rip, (void *)objfmt_mid_direct);
        saw_outer |= ip_in_function(ctx.Rip, (void *)objfmt_outer);
        if (ctx.Rip == (DWORD64)objfmt_magic_ret) {
            saw_magic = 1;
            regs_ok = ctx.Rbx == MAGIC[0] && ctx.R12 == MAGIC[1] && ctx.R13 == MAGIC[2] &&
                      ctx.R14 == MAGIC[3] && ctx.R15 == MAGIC[4];
            break;
        }
    }
    if (do_longjmp) longjmp(jump_out, 1);
    return x;
}

int main(void) {
    objfmt_call_with_magic(1);
    check(saw_mid_direct && saw_outer, "RtlVirtualUnwind walks the direct-path Lattice frames");
    check(saw_magic, "unwinding reaches the asm caller's call site");
    check(regs_ok, "rbx and r12-r15 are restored from the Lattice frames");

    volatile int jumped = 0;
    do_longjmp = 1;
    if (setjmp(jump_out) == 0) {
        objfmt_outer(2);
    } else {
        jumped = 1;
    }
    check(jumped, "longjmp (RtlUnwindEx) out through the Lattice frames");
    return failures ? 1 : 0;
}
