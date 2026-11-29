/*
 * Harness for examples/r7_arm64_unwind_test.lat (AArch64 Linux, run under qemu-aarch64).
 *
 * Calls the NEON plan with a NULL x stream so the kernel faults on its first load. The
 * SIGSEGV handler walks the stack with _Unwind_Backtrace and checks that the unwinder
 * gets from the signal frame through the plan (described only by its .eh_frame FDE) into
 * call_plan and from there into main. Exits nonzero on a failed check.
 */
#define _GNU_SOURCE
#include <setjmp.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <ucontext.h>
#include <unwind.h>

void lat_arm64_unwind_scale_arm64_unwind_neon(float **streams, const float *scalars, float *reductions, int64_t count);

#define MAX_FRAMES 64
static uintptr_t frame_ips[MAX_FRAMES];
static int frame_count;
static uintptr_t fault_pc, fault_lr; /* pc and x30 when the plan faulted */
static uintptr_t main_return;        /* where call_plan returns to in main */
static sigjmp_buf recover;

static _Unwind_Reason_Code record_frame(struct _Unwind_Context *ctx, void *arg) {
    (void)arg;
    if (frame_count < MAX_FRAMES) frame_ips[frame_count++] = (uintptr_t)_Unwind_GetIP(ctx);
    return _URC_NO_REASON;
}

static void on_segv(int sig, siginfo_t *info, void *uctx) {
    (void)sig; (void)info;
    const ucontext_t *uc = (const ucontext_t *)uctx;
    fault_pc = (uintptr_t)uc->uc_mcontext.pc;
    fault_lr = (uintptr_t)uc->uc_mcontext.regs[30];
    frame_count = 0;
    _Unwind_Backtrace(record_frame, NULL);
    siglongjmp(recover, 1);
}

/* musl's __restore_rt has no CFI and starts right after another function, so an unwinder
 * that looks up return address - 1 finds that function's FDE instead of recognising the
 * sigreturn stub. This restorer is preceded by a nop outside every FDE, the way the
 * kernel's vDSO trampoline is, so the unwinder falls back to matching its two
 * instructions (mov x8, #139; svc #0) and restores the registers from the sigcontext. */
__asm__(".text\n"
        ".balign 16\n"
        "nop\n"
        "r7_sigreturn:\n"
        "  mov x8, #139\n"
        "  svc #0\n");
extern char r7_sigreturn[];

struct kernel_sigaction {
    void (*handler)(int, siginfo_t *, void *);
    unsigned long flags;
    void (*restorer)(void);
    uint64_t mask;
};
#define R7_SA_RESTORER 0x04000000ul

static void install_segv_handler(void) {
    struct kernel_sigaction ksa;
    memset(&ksa, 0, sizeof(ksa));
    ksa.handler = on_segv;
    ksa.flags = SA_SIGINFO | R7_SA_RESTORER;
    ksa.restorer = (void (*)(void))r7_sigreturn;
    syscall(SYS_rt_sigaction, SIGSEGV, &ksa, NULL, sizeof(ksa.mask));
}

static int find_ip(uintptr_t ip, int from) {
    for (int i = from; i < frame_count; i++) {
        if (frame_ips[i] == ip) return i;
    }
    return -1;
}

__attribute__((noinline)) static void call_plan(void) {
    main_return = (uintptr_t)__builtin_extract_return_addr(__builtin_return_address(0));
    float *streams[2] = { NULL, NULL };
    float scale = 2.0f;
    lat_arm64_unwind_scale_arm64_unwind_neon(streams, &scale, NULL, 16);
    __asm__ volatile("" ::: "memory"); /* keep the call from becoming a tail call */
}

static int failures;

static void check(int ok, const char *what) {
    printf("%s: %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) failures++;
}

int main(void) {
    install_segv_handler();

    if (sigsetjmp(recover, 1) == 0) {
        call_plan();
        check(0, "the plan faults on a NULL stream");
        return 1;
    }
    uintptr_t plan = (uintptr_t)lat_arm64_unwind_scale_arm64_unwind_neon;
    check(fault_pc >= plan && fault_pc < plan + 4096, "fault is inside the plan");
    int at_plan = find_ip(fault_pc, 0);
    check(at_plan >= 0, "the backtrace reaches the plan frame");
    check(at_plan >= 0 && at_plan + 1 < frame_count && frame_ips[at_plan + 1] == fault_lr,
          "the unwinder steps from the plan to its caller (return address in x30)");
    check(find_ip(main_return, at_plan < 0 ? 0 : at_plan) >= 0, "the backtrace reaches main");
    if (failures) {
        for (int i = 0; i < frame_count; i++) printf("  frame %d: %#lx\n", i, (unsigned long)frame_ips[i]);
        printf("  plan %#lx pc %#lx lr %#lx main_return %#lx\n", (unsigned long)plan,
               (unsigned long)fault_pc, (unsigned long)fault_lr, (unsigned long)main_return);
    }
    printf("r7_arm64_unwind: %s\n", failures ? "FAIL" : "PASS");
    return failures ? 1 : 0;
}
