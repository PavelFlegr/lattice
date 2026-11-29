/*
 * Review-7 E2/E3 harness for examples/r7_objfmt_test.lat and r7_objfmt_plan_test.lat
 * (build and run commands are in the header of r7_objfmt_test.lat).
 *
 *   unwind                 E2: unwind through Lattice frames from a C callback, from a
 *                          SIGSEGV in a frameless Lattice leaf and from one in a plan
 *   unwind --dlopen LIB    E3: the objects linked into a shared library still reach
 *                          extern data and functions (through the GOT)
 *
 * Exits nonzero on the first failed check.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <execinfo.h>
#include <setjmp.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unwind.h>

long objfmt_outer(long n);
long objfmt_poke(long p);
long objfmt_run_plan(float **streams, const float *scalars, long n);

/* Read through the GOT by the Lattice code (E3); exported by -rdynamic for the dlopen test */
long objfmt_data[2] = { 0x0B1F4A7DA7A, 0 };

static int failures;

static void check(int ok, const char *what) {
    printf("%s: %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) failures++;
}

/* ---- walking the stack with the unwinder ---- */

#define MAX_FRAMES 64
static char frame_names[MAX_FRAMES][64];
static int frame_count;

/* Values the asm caller below pins in rbx and r12-r15, and what the unwinder recovered
 * for them at its call site */
static const unsigned long MAGIC[5] = {
    0x1111111111111111ul, 0x2222222222222222ul, 0x3333333333333333ul,
    0x4444444444444444ul, 0x5555555555555555ul,
};
static const int MAGIC_DWARF_REGS[5] = { 3, 12, 13, 14, 15 }; /* rbx, r12-r15 */
static unsigned long unwound_magic[5];
static int saw_magic_frame;
extern char objfmt_magic_ret[];

static _Unwind_Reason_Code record_frame(struct _Unwind_Context *ctx, void *arg) {
    (void)arg;
    unsigned long ip = (unsigned long)_Unwind_GetIP(ctx);
    if (ip == (unsigned long)objfmt_magic_ret) {
        saw_magic_frame = 1;
        for (int i = 0; i < 5; i++) unwound_magic[i] = (unsigned long)_Unwind_GetGR(ctx, MAGIC_DWARF_REGS[i]);
    }
    if (frame_count < MAX_FRAMES) {
        Dl_info info;
        const char *name = (dladdr((void *)(ip - 1), &info) && info.dli_sname) ? info.dli_sname : "?";
        snprintf(frame_names[frame_count++], sizeof(frame_names[0]), "%s", name);
    }
    return _URC_NO_REASON;
}

static void walk_stack(void) {
    frame_count = 0;
    saw_magic_frame = 0;
    _Unwind_Backtrace(record_frame, NULL);
}

/* Index of the first frame named `name` at or after `from`, or -1 */
static int find_frame(const char *name, int from) {
    for (int i = from; i < frame_count; i++) {
        if (strcmp(frame_names[i], name) == 0) return i;
    }
    return -1;
}

/* Every name must appear, in this order, between the innermost frame and main */
static int frames_in_order(const char *const *names, int n) {
    int at = 0;
    for (int i = 0; i < n; i++) {
        at = find_frame(names[i], at);
        if (at < 0) {
            printf("      missing frame '%s'; stack:", names[i]);
            for (int j = 0; j < frame_count; j++) printf(" %s", frame_names[j]);
            printf("\n");
            return 0;
        }
        at++;
    }
    return 1;
}

/* glibc's backtrace() uses the same tables; it must get past the Lattice frames to main */
static int backtrace_reaches_main(void) {
    void *ips[MAX_FRAMES];
    int n = backtrace(ips, MAX_FRAMES);
    for (int i = 0; i < n; i++) {
        Dl_info info;
        if (dladdr((char *)ips[i] - 1, &info) && info.dli_sname && strcmp(info.dli_sname, "main") == 0) return 1;
    }
    return 0;
}

/* Calls objfmt_outer(n) with MAGIC in rbx and r12-r15, so the unwinder must restore them
 * from the Lattice frames' save slots to report them at objfmt_magic_ret */
long objfmt_call_with_magic(long n);
__asm__(
    ".text\n"
    ".globl objfmt_call_with_magic\n"
    ".type objfmt_call_with_magic, @function\n"
    "objfmt_call_with_magic:\n"
    "  .cfi_startproc\n"
    "  push %rbx\n  .cfi_adjust_cfa_offset 8\n  .cfi_rel_offset %rbx, 0\n"
    "  push %r12\n  .cfi_adjust_cfa_offset 8\n  .cfi_rel_offset %r12, 0\n"
    "  push %r13\n  .cfi_adjust_cfa_offset 8\n  .cfi_rel_offset %r13, 0\n"
    "  push %r14\n  .cfi_adjust_cfa_offset 8\n  .cfi_rel_offset %r14, 0\n"
    "  push %r15\n  .cfi_adjust_cfa_offset 8\n  .cfi_rel_offset %r15, 0\n"
    "  movabs $0x1111111111111111, %rbx\n"
    "  movabs $0x2222222222222222, %r12\n"
    "  movabs $0x3333333333333333, %r13\n"
    "  movabs $0x4444444444444444, %r14\n"
    "  movabs $0x5555555555555555, %r15\n"
    "  call objfmt_outer\n"
    ".globl objfmt_magic_ret\n"
    "objfmt_magic_ret:\n"
    "  pop %r15\n  .cfi_adjust_cfa_offset -8\n  .cfi_restore %r15\n"
    "  pop %r14\n  .cfi_adjust_cfa_offset -8\n  .cfi_restore %r14\n"
    "  pop %r13\n  .cfi_adjust_cfa_offset -8\n  .cfi_restore %r13\n"
    "  pop %r12\n  .cfi_adjust_cfa_offset -8\n  .cfi_restore %r12\n"
    "  pop %rbx\n  .cfi_adjust_cfa_offset -8\n  .cfi_restore %rbx\n"
    "  ret\n"
    "  .cfi_endproc\n"
    "  .size objfmt_call_with_magic, .-objfmt_call_with_magic\n");

/* ---- callback and fault handling ---- */

enum { MODE_WALK, MODE_RETURN } cb_mode;
static int callback_walked, callback_backtrace_ok;

long objfmt_cb(long x) {
    if (cb_mode == MODE_WALK) {
        walk_stack();
        static const char *const chain[] = {
            "objfmt_cb", "objfmt_mid_p0", "objfmt_mid_direct", "objfmt_outer", "objfmt_call_with_magic", "main",
        };
        callback_walked = frames_in_order(chain, 6);
        callback_backtrace_ok = backtrace_reaches_main();
    }
    return x;
}

static sigjmp_buf fault_jmp;
static int fault_walked;
static const char *const *fault_chain;
static int fault_chain_len;

static void on_segv(int sig) {
    (void)sig;
    walk_stack();
    fault_walked = frames_in_order(fault_chain, fault_chain_len) && backtrace_reaches_main();
    siglongjmp(fault_jmp, 1);
}

/* Runs fn() expecting it to fault; reports whether the handler could unwind the chain.
 * The functions named in chains are not static, so dladdr can name them. */
int fault_unwinds(void (*fn)(void), const char *const *chain, int n);
int fault_unwinds(void (*fn)(void), const char *const *chain, int n) {
    fault_chain = chain;
    fault_chain_len = n;
    fault_walked = 0;
    if (sigsetjmp(fault_jmp, 1) == 0) {
        fn();
        return 0; /* no fault */
    }
    return fault_walked;
}

void poke_null(void);
void poke_null(void) { objfmt_poke(0); }

void run_plan_on_null_stream(void);
void run_plan_on_null_stream(void) {
    float *streams[2] = { NULL, NULL };
    float k = 2.0f;
    objfmt_run_plan(streams, &k, 64);
}

static int run_dlopen_test(const char *lib) {
    void *h = dlopen(lib, RTLD_NOW | RTLD_LOCAL);
    check(h != NULL, "dlopen the shared library built from the Lattice object");
    if (!h) { printf("      %s\n", dlerror()); return 1; }
    long (*read_data)(void) = (long (*)(void))dlsym(h, "objfmt_read_data");
    long (*data_addr)(void) = (long (*)(void))dlsym(h, "objfmt_data_addr");
    long (*abs_addr)(void) = (long (*)(void))dlsym(h, "objfmt_abs_addr");
    long (*outer_addr)(void) = (long (*)(void))dlsym(h, "objfmt_outer_addr");
    long (*outer)(long) = (long (*)(long))dlsym(h, "objfmt_outer");
    check(read_data && data_addr && abs_addr && outer_addr && outer, "dlsym the Lattice functions");
    if (failures) return 1;
    check(data_addr() == (long)objfmt_data, "extern global resolves to the executable's objfmt_data");
    check(read_data() == objfmt_data[0], "load64 of the extern global reads its value");
    check(abs_addr() == (long)dlsym(RTLD_DEFAULT, "abs"), "fn_addr of an extern fn");
    /* The executable exports its own objfmt_outer (-rdynamic) and interposes on the
     * library's, so the GOT entry must hold the globally resolved definition */
    check(outer_addr() == (long)dlsym(RTLD_DEFAULT, "objfmt_outer"), "fn_addr of a Lattice function");
    cb_mode = MODE_RETURN;
    check(((long (*)(long))outer_addr())(1) == outer(1), "call through the fn_addr pointer");
    return failures ? 1 : 0;
}

int main(int argc, char **argv) {
    if (argc == 3 && strcmp(argv[1], "--dlopen") == 0) return run_dlopen_test(argv[2]);

    cb_mode = MODE_WALK;
    objfmt_call_with_magic(1);
    check(callback_walked, "_Unwind_Backtrace from a C callback walks every Lattice frame to main");
    check(callback_backtrace_ok, "backtrace() from a C callback reaches main");
    check(saw_magic_frame, "unwinding reaches the asm caller's call site");
    int regs_ok = saw_magic_frame;
    for (int i = 0; i < 5; i++) regs_ok = regs_ok && unwound_magic[i] == MAGIC[i];
    check(regs_ok, "callee-saved registers (rbx, r12-r15) are restored from the Lattice frames");

    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = on_segv;
    sa.sa_flags = SA_NODEFER;
    sigaction(SIGSEGV, &sa, NULL);

    cb_mode = MODE_RETURN;
    static const char *const poke_chain[] = { "objfmt_poke", "poke_null", "fault_unwinds", "main" };
    check(fault_unwinds(poke_null, poke_chain, 4), "unwind from a SIGSEGV inside a frameless Lattice function");
    static const char *const plan_chain[] = {
        "objfmt_scale_avx2", "objfmt_run_plan", "run_plan_on_null_stream", "fault_unwinds", "main",
    };
    check(fault_unwinds(run_plan_on_null_stream, plan_chain, 5), "unwind from a SIGSEGV inside a plan kernel");

    return failures ? 1 : 0;
}
