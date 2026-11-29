#define _GNU_SOURCE
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static int64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000000000LL + (int64_t)ts.tv_nsec;
}

static void llm_layer_cpu(float *out, const float *x, const float *w, const float *W, float *norm, int M, int D) {
    for (int r = 0; r < M; r++) {
        float ss = 0.0f;
        for (int j = 0; j < D; j++) ss += x[r * D + j] * x[r * D + j];
        float inv = 1.0f / sqrtf(ss / (float)D + 1e-6f);
        for (int j = 0; j < D; j++) norm[r * D + j] = x[r * D + j] * inv * w[j];
    }
    for (int m = 0; m < M; m++) {
        for (int n = 0; n < D; n++) {
            float acc = x[m * D + n];
            const float *ar = norm + m * D;
            const float *br = W + n * D;
            for (int k = 0; k < D; k++) acc += ar[k] * br[k];
            out[m * D + n] = acc;
        }
    }
}

int main(void) {
    int M = 256, D = 256, total = M * D;
    float *x = calloc((size_t)total, 4);
    float *w = calloc((size_t)D, 4);
    float *W = calloc((size_t)(D * D), 4);
    float *norm = calloc((size_t)total, 4);
    float *out = calloc((size_t)total, 4);
    for (int i = 0; i < D; i++) w[i] = 1.0f;
    for (int i = 0; i < total; i++) x[i] = (float)(1 + (i % 7)) * 0.25f;
    for (int i = 0; i < D * D; i++) W[i] = ((i & 1) == 0) ? 0.0625f : 0.125f;

    llm_layer_cpu(out, x, w, W, norm, M, D);
    int iters = 100;
    int64_t t0 = now_ns();
    for (int it = 0; it < iters; it++) llm_layer_cpu(out, x, w, W, norm, M, D);
    int64_t t1 = now_ns();
    float sum = 0.0f;
    for (int i = 0; i < total; i++) sum += out[i];
    printf("RESULT name=08a_llm_layer us=%lld checksum=%lld iters=%d\n",
           (long long)((t1 - t0) / 1000), (long long)sum, iters);
    free(x); free(w); free(W); free(norm); free(out);
    return 0;
}
