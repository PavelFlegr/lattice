#define _GNU_SOURCE
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static int64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000000000LL + (int64_t)ts.tv_nsec;
}

static float tpch_q6(const float *restrict sd, const float *restrict disc,
                     const float *restrict qty, const float *restrict price, int64_t n) {
    float rev = 0.0f;
    for (int64_t i = 0; i < n; i++) {
        float d = sd[i], dc = disc[i], q = qty[i], p = price[i];
        if (d >= 100.0f && d < 465.0f && dc >= 0.05f && dc <= 0.07f && q < 24.0f) {
            rev += p * dc;
        }
    }
    return rev;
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
    int64_t last_rev = 0;
    for (int it = 0; it < iters; it++) {
        float r = tpch_q6(sd, disc, qty, price, n);
        last_rev = (int64_t)r;
    }
    int64_t t1 = now_ns();
    printf("RESULT name=04_duckdb_tpch us=%lld checksum=%lld rows=%lld\n",
           (long long)((t1 - t0) / 1000), (long long)last_rev, (long long)n);
    free(sd); free(disc); free(qty); free(price);
    return 0;
}
