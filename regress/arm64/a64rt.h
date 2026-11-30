/* Freestanding AArch64 Linux runtime for the regress/arm64 harnesses: no libc, so the
 * tests need only clang + lld for the target, not an aarch64 sysroot. */
#ifndef A64RT_H
#define A64RT_H
typedef unsigned long u64;
typedef long i64;

static long a64_sys_write(int fd, const void *buf, u64 n) {
    register long x0 __asm__("x0") = fd;
    register const void *x1 __asm__("x1") = buf;
    register u64 x2 __asm__("x2") = n;
    register long x8 __asm__("x8") = 64;
    __asm__ volatile("svc 0" : "+r"(x0) : "r"(x1), "r"(x2), "r"(x8) : "memory");
    return x0;
}
static void a64_sys_exit(int code) {
    register long x0 __asm__("x0") = code;
    register long x8 __asm__("x8") = 93;
    __asm__ volatile("svc 0" : : "r"(x0), "r"(x8));
    for (;;) {}
}
static void put_str(const char *s) { u64 n = 0; while (s[n]) n++; a64_sys_write(1, s, n); }
static void put_int(i64 v) {
    char b[24]; int i = 23; b[i] = 0;
    int neg = v < 0; if (neg) v = -v;
    do { b[--i] = (char)('0' + v % 10); v /= 10; } while (v);
    if (neg) b[--i] = '-';
    put_str(b + i);
}
/* clang may lower struct copies and loops to these */
void *memset(void *d, int c, u64 n) { unsigned char *p = d; while (n--) *p++ = (unsigned char)c; return d; }
void *memcpy(void *d, const void *s, u64 n) { unsigned char *p = d; const unsigned char *q = s; while (n--) *p++ = *q++; return d; }

int main(void);
void _start(void) { a64_sys_exit(main()); }
#endif
