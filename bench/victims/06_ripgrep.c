#define _GNU_SOURCE
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000000000LL + (int64_t)ts.tv_nsec;
}

static inline uint64_t load64(const uint8_t *p) { uint64_t v; memcpy(&v, p, 8); return v; }
static inline void store64(uint8_t *p, uint64_t v) { memcpy(p, &v, 8); }

static void gen_log(uint8_t *buf, int64_t n) {
    for (int64_t i = 0; i < n; i++) {
        uint8_t c = (uint8_t)(97 + ((i + (i >> 6)) & 15));
        if ((i & 63) == 63) c = '\n';
        buf[i] = c;
    }
    uint64_t pat = 0x32345F524F525245ULL;
    for (int64_t pos = 17; pos + 8 < n; pos += 4096) store64(buf + pos, pat);
}

static int64_t swar_search(const uint8_t *buf, int64_t n, uint64_t pat) {
    uint64_t b0 = pat & 255ULL;
    uint64_t mask_b0 = b0 * 0x0101010101010101ULL;
    uint64_t lo = 0x0101010101010101ULL;
    uint64_t hi = 0x8080808080808080ULL;
    int64_t end = n - 8;
    int64_t cnt = 0, off_sum = 0;
    for (int64_t p = 0; p <= end; p += 8) {
        uint64_t w = load64(buf + p);
        uint64_t x = w ^ mask_b0;
        uint64_t has_zero = (x - lo) & (~x & hi);
        if (has_zero) {
            while (has_zero) {
                int64_t lane = __builtin_ctzll(has_zero) >> 3;
                int64_t cand = p + lane;
                if (cand <= end && load64(buf + cand) == pat) {
                    cnt++;
                    off_sum += cand;
                }
                has_zero &= has_zero - 1;
            }
        }
    }
    return cnt * 1000000000LL + (off_sum & 0xFFFFFFFLL);
}

int main(void) {
    int64_t n = 33554432;
    uint8_t *buf = malloc((size_t)n + 16);
    gen_log(buf, n);
    uint64_t pat = 0x32345F524F525245ULL;

    int64_t chk = swar_search(buf, n, pat);
    int iters = 20;
    int64_t t0 = now_ns();
    for (int it = 0; it < iters; it++) chk = swar_search(buf, n, pat);
    int64_t t1 = now_ns();
    printf("RESULT name=06_ripgrep us=%lld checksum=%lld bytes=%lld\n",
           (long long)((t1 - t0) / 1000), (long long)chk, (long long)(n * iters));
    free(buf);
    return 0;
}
