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

/* Same reduction shape as the Lattice plan (`vectorize avx2`): one accumulator per AVX2 lane, so
 * row i goes to lane i % 8, rows failing the filter add 0.0, and the lanes are folded
 * (0+4,1+5,2+6,3+7), then (01+23 pairs), then the last pair, exactly as the Lattice codegen does.
 * With -ffp-contract=off the sum is bit-identical to Lattice, and clang is free to vectorize this
 * loop the same way. (A strict serial `rev += ...` loop would be a different, unvectorizable sum.)
 * n must be a multiple of 32 here: Lattice has a scalar tail loop, which this does not model. */
#define LANES 8
static float tpch_q6(const float *restrict sd, const float *restrict disc,
                     const float *restrict qty, const float *restrict price, int64_t n) {
    float acc[LANES] = {0};
    for (int64_t i = 0; i < n; i += LANES) {
        for (int l = 0; l < LANES; l++) {
            float d = sd[i + l], dc = disc[i + l], q = qty[i + l], p = price[i + l];
            int keep = d >= 100.0f && d < 465.0f && dc >= 0.05f && dc <= 0.07f && q < 24.0f;
            acc[l] += keep ? p * dc : 0.0f;
        }
    }
    float a0 = acc[0] + acc[4], a1 = acc[1] + acc[5], a2 = acc[2] + acc[6], a3 = acc[3] + acc[7];
    float b0 = a0 + a2, b1 = a1 + a3;
    return b0 + b1;
}

int main(void) {
    int64_t n = 10000000;
    float *sd = malloc((size_t)n * 4);
    float *disc = malloc((size_t)n * 4);
    float *qty = malloc((size_t)n * 4);
    float *price = malloc((size_t)n * 4);
    for (int64_t i = 0; i < n; i++) {
        sd[i] = (float)((i * 37) % 1000);
        disc[i] = (float)(1 + ((i * 13) % 10)) * 0.01f;
        qty[i] = (float)(1 + ((i * 17) % 50));
        price[i] = (float)(10 + ((i * 29) % 100));
    }

    volatile float sink = tpch_q6(sd, disc, qty, price, n);
    (void)sink;

    int iters = 20;
    int64_t t0 = now_ns();
    uint32_t last_rev = 0;
    for (int it = 0; it < iters; it++) {
        /* Escape the columns and clobber memory: without this clang computes the loop-invariant
         * query once for all 20 iterations. */
        __asm__ volatile("" : : "r"(sd), "r"(disc), "r"(qty), "r"(price) : "memory");
        float r = tpch_q6(sd, disc, qty, price, n);
        memcpy(&last_rev, &r, 4); /* exact f32 bits */
    }
    int64_t t1 = now_ns();
    printf("RESULT name=04_duckdb_tpch us=%lld checksum=%lld rows=%lld\n",
           (long long)((t1 - t0) / 1000), (long long)last_rev, (long long)n);
    free(sd); free(disc); free(qty); free(price);
    return 0;
}
