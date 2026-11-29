#define _GNU_SOURCE
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Writes the output buffer to the file named by environment variable env_name, if it is set.
 * run_victims.py uses this to compare the full output with the Lattice build. */
static void dump_output(const char *env_name, const void *buf, size_t bytes) {
    const char *path = getenv(env_name);
    if (!path) return;
    FILE *f = fopen(path, "wb");
    if (!f || fwrite(buf, 1, bytes, f) != bytes) { perror(path); exit(1); }
    fclose(f);
}

static int64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000000000LL + (int64_t)ts.tv_nsec;
}

/* Round to bf16 (nearest even), as cvt.rn.bf16.f32 on the GPU, and widen back to f32. */
static float round_bf16(float v) {
    uint32_t bits;
    memcpy(&bits, &v, 4);
    bits = (bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u;
    memcpy(&v, &bits, 4);
    return v;
}

/* Pseudo-random 10-bit value for element i (same formula as mix10 in the .lats). */
static int mix10(int64_t i) { return (int)(((uint64_t)(i * 2654435761LL) >> 13) & 1023); }

/* Single-threaded scalar reference for the GPU kernels: the normalised activations are rounded
 * to bf16 like the GPU's tensor-core input; W is already exact in bf16. */
static void llm_layer_cpu(float *out, const float *x, const float *w, const float *W, float *norm, int M, int D) {
    for (int r = 0; r < M; r++) {
        float ss = 0.0f;
        for (int j = 0; j < D; j++) ss += x[r * D + j] * x[r * D + j];
        float inv = 1.0f / sqrtf(ss / (float)D + 1e-6f);
        for (int j = 0; j < D; j++) norm[r * D + j] = round_bf16(x[r * D + j] * inv * w[j]);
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
    for (int i = 0; i < D; i++) w[i] = (float)(64 + (mix10(i + 31) & 63)) * 0.015625f;
    for (int i = 0; i < total; i++) x[i] = (float)(mix10(i) - 512) * 0.00390625f;
    for (int i = 0; i < D * D; i++) W[i] = (float)((mix10(i + 7777) & 255) - 128) * 0.0009765625f;

    llm_layer_cpu(out, x, w, W, norm, M, D);
    int iters = 100;
    int64_t t0 = now_ns();
    for (int it = 0; it < iters; it++) llm_layer_cpu(out, x, w, W, norm, M, D);
    int64_t t1 = now_ns();
    float sum = 0.0f;
    for (int i = 0; i < total; i++) sum += out[i];
    dump_output("VICTIM_DUMP", out, (size_t)total * 4);
    printf("RESULT name=08a_llm_layer us=%lld checksum=%lld iters=%d\n",
           (long long)((t1 - t0) / 1000), (long long)sum, iters);
    free(x); free(w); free(W); free(norm); free(out);
    return 0;
}
