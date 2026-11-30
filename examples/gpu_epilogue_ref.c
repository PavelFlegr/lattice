/* Host-side references for examples/gpu_epilogue_fusion_test.lats: tolerance comparisons and a
 * double-precision softcapped cross-entropy (no hand-written kernel computes softcap). Each
 * function returns the number of values out of tolerance and prints the first few. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static float f32_of_bits(int64_t bits) {
    uint32_t u = (uint32_t)bits;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static float f32_of_bf16(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static int64_t report(const char *what, int64_t i, double got, double want, int64_t bad) {
    if (bad < 3) fprintf(stderr, "  %s[%lld]: got %.9g, want %.9g\n", what, (long long)i, got, want);
    return bad + 1;
}

/* |a - b| <= rel * |b| + abs for n f32 values */
int64_t epi_ref_close_f32(const float *a, const float *b, int64_t n, int64_t rel_bits, int64_t abs_bits) {
    double rel = f32_of_bits(rel_bits), abs_tol = f32_of_bits(abs_bits);
    int64_t bad = 0;
    for (int64_t i = 0; i < n; i++) {
        if (!(fabs((double)a[i] - b[i]) <= rel * fabs((double)b[i]) + abs_tol)) bad = report("value", i, a[i], b[i], bad);
    }
    return bad;
}

/* z = cap * tanh(logit / cap); loss[r] = logsumexp(z) - z[tgt];
 * grad[r, c] = (softmax(z)[c] - onehot) * (1 - tanh^2) * gscale (stored as bf16) */
int64_t epi_ref_softcap_ce(const float *logits, const int32_t *tgt, int64_t rows, int64_t cols, int64_t cap_bits,
                           int64_t gscale_bits, const float *loss, const uint16_t *grad) {
    double cap = f32_of_bits(cap_bits), gscale = f32_of_bits(gscale_bits);
    int64_t bad = 0;
    for (int64_t r = 0; r < rows; r++) {
        const float *x = logits + r * cols;
        double m = -INFINITY;
        for (int64_t c = 0; c < cols; c++) m = fmax(m, cap * tanh(x[c] / cap));
        double se = 0;
        for (int64_t c = 0; c < cols; c++) se += exp(cap * tanh(x[c] / cap) - m);
        double lse = m + log(se);
        double want = lse - cap * tanh(x[tgt[r]] / cap);
        if (!(fabs(loss[r] - want) <= 1e-5 * fabs(want) + 1e-5)) bad = report("loss", r, loss[r], want, bad);
        for (int64_t c = 0; c < cols; c++) {
            double t = tanh(x[c] / cap);
            double g = (exp(cap * t - lse) - (c == tgt[r] ? 1.0 : 0.0)) * (1 - t * t) * gscale;
            double got = f32_of_bf16(grad[r * cols + c]);
            /* bf16 rounding (2^-8 relative) plus approximate exp/tanh */
            if (!(fabs(got - g) <= 6e-3 * fabs(g) + 2e-7)) bad = report("grad", r * cols + c, got, g, bad);
        }
    }
    return bad;
}
