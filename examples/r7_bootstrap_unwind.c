/*
 * Harness for examples/r7_bootstrap_unwind_test.sh: objects from build-sys and from the
 * self-hosted compilers carry .eh_frame. The callback walks the stack with
 * _Unwind_Backtrace and checks it passes the inner and outer Lattice frames and reaches
 * main. Usage: unwind sys|lats. Exits nonzero on failure.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <string.h>
#include <unwind.h>

long r7_sys_outer(long x) __attribute__((weak));
long r7_lats_outer(long x) __attribute__((weak));

#define MAX_FRAMES 64
static char frame_names[MAX_FRAMES][64];
static int frame_count;

static _Unwind_Reason_Code record_frame(struct _Unwind_Context *ctx, void *arg) {
    (void)arg;
    if (frame_count < MAX_FRAMES) {
        Dl_info info;
        void *ip = (void *)(_Unwind_GetIP(ctx) - 1);
        const char *name = (dladdr(ip, &info) && info.dli_sname) ? info.dli_sname : "?";
        snprintf(frame_names[frame_count++], sizeof(frame_names[0]), "%s", name);
    }
    return _URC_NO_REASON;
}

long r7_unwind_cb(long x) {
    frame_count = 0;
    _Unwind_Backtrace(record_frame, NULL);
    return x * 10;
}

static int find_frame(const char *name, int from) {
    for (int i = from; i < frame_count; i++) {
        if (strcmp(frame_names[i], name) == 0) return i;
    }
    return -1;
}

int main(int argc, char **argv) {
    int lats = argc > 1 && strcmp(argv[1], "lats") == 0;
    const char *inner = lats ? "r7_lats_inner" : "r7_sys_inner";
    const char *outer = lats ? "r7_lats_outer" : "r7_sys_outer";
    long r = lats ? r7_lats_outer(4) : r7_sys_outer(4);
    int at_inner = find_frame(inner, 0);
    int at_outer = at_inner < 0 ? -1 : find_frame(outer, at_inner + 1);
    int at_main = at_outer < 0 ? -1 : find_frame("main", at_outer + 1);
    int ok = r == 51 && at_inner >= 0 && at_outer >= 0 && at_main >= 0;
    if (!ok) {
        printf("FAIL (%s): result %ld, frames:", lats ? "lats" : "sys", r);
        for (int i = 0; i < frame_count; i++) printf(" %s", frame_names[i]);
        printf("\n");
        return 1;
    }
    return 0;
}
