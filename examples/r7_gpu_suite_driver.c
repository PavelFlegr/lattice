/*
 * C half of examples/r7_gpu_suite.lats: checks the built-in GPU ops of a Lattice executable
 * against double-precision CPU references. See that file for the build command.
 * Shapes are small (largest allocation ~110 MB) because the GPU may be shared.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

/* Runtime of the Lattice executable */
uint64_t gpu_alloc(size_t bytes);
void gpu_free(uint64_t p);
void gpu_h2d(uint64_t dst, const void *src, size_t bytes);
void gpu_d2h(void *dst, uint64_t src, size_t bytes);
void gpu_sync(void);
void *gpu_stream_create(void);
void gpu_stream_destroy(void *s);
void gpu_stream_sync(void *s);
void gpu_set_stream(void *s);
void gpu_graph_begin(void *s);
void *gpu_graph_end(void *s);
void gpu_graph_launch(void *g, void *s);
void gpu_graph_destroy(void *g);

void gpu_gemm_bf16_ex(uint64_t, uint64_t, uint64_t, int64_t, int64_t, int64_t, int64_t);
void gpu_gemm_fp8_ex(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, int64_t, int64_t);
void gpu_flash_attn_bf16(uint64_t, uint64_t, uint64_t, uint64_t, int64_t, int64_t);
void gpu_linear_ce_f32(uint64_t, uint64_t, uint64_t, int64_t, int64_t, int64_t);
void gpu_rmsnorm_f32(uint64_t, uint64_t, uint64_t, int64_t, int64_t, int64_t);
void gpu_softmax_f32(uint64_t, uint64_t, int64_t, int64_t);
void gpu_f32_to_fp8_rowwise(uint64_t, uint64_t, uint64_t, int64_t, int64_t);
void gpu_relu2_bwd_fp8(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, int64_t, int64_t);
void gpu_f32_to_fp8_dual(uint64_t, uint64_t, uint64_t, uint64_t, int64_t, int64_t);
void gpu_emb_fwd_f32(uint64_t, uint64_t, uint64_t, int64_t, int64_t);
void gpu_emb_bwd_f32(uint64_t, uint64_t, uint64_t, int64_t, int64_t);
void gpu_axpby_f32(uint64_t, uint64_t, uint64_t, int64_t, int64_t, int64_t);
void gpu_scale_f32(uint64_t, int64_t, int64_t);
void gpu_sumsq_f32(uint64_t, uint64_t, int64_t);
void gpu_adamw_update_f32(uint64_t, uint64_t, uint64_t, uint64_t, int64_t, int64_t, int64_t, int64_t);
void gpu_qkv_prep_bf16(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, int64_t);
void gpu_attn_tr_f32(uint64_t, uint64_t, int64_t, int64_t);
void gpu_flash_attn_bwd_bf16(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, int64_t);
void gpu_q_bwd_f32(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, int64_t);
void gpu_kv_bwd_f32(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, int64_t);
void gpu_f32_to_bf16(uint64_t, uint64_t, int64_t);
void gpu_relu2_fwd_f32(uint64_t, uint64_t, int64_t);
void gpu_relu2_bwd_f32(uint64_t, uint64_t, uint64_t, int64_t);
void gpu_add_f32(uint64_t, uint64_t, uint64_t, int64_t);
void gpu_rmsnorm_bwd_f32(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, int64_t);
void gpu_rmsnorm_bwd_eps_f32(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, int64_t, int64_t);
void gpu_sgd_update_f32(uint64_t, uint64_t, int64_t, int64_t);
void gpu_zero_f32(uint64_t, int64_t);

/* Lattice side (r7_gpu_suite.lats) */
void r7_launch_fill(uint64_t o, int64_t v, int64_t n);
void r7_launch_fill_grid(int64_t gx, uint64_t o);

static int g_failures;

static void check(int ok, const char *what, const char *detail) {
    if (ok) return;
    g_failures++;
    printf("FAIL %s%s%s\n", what, detail ? ": " : "", detail ? detail : "");
}

/* ---------------------------------------------------------------- helpers */

static uint64_t g_rng = 88172645463325252ULL;
static uint64_t rnd(void) { g_rng ^= g_rng << 13; g_rng ^= g_rng >> 7; g_rng ^= g_rng << 17; return g_rng; }
static float frand(void) { return (float)((double)(rnd() >> 11) * (1.0 / 9007199254740992.0)) * 2.0f - 1.0f; }

static uint32_t f32_bits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static int64_t bits_arg(float f) { return (int64_t)f32_bits(f); }
static int64_t pack2(float hi, float lo) { return (int64_t)(((uint64_t)f32_bits(hi) << 32) | f32_bits(lo)); }

static uint16_t f32_to_bf16(float f) {
    uint32_t u = f32_bits(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0;
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
static float bf16_to_f32(uint16_t h) { uint32_t u = (uint32_t)h << 16; float f; memcpy(&f, &u, 4); return f; }

static float fp8_to_f32(uint8_t b) {
    int s = b >> 7, e = (b >> 3) & 15, m = b & 7;
    if (e == 15 && m == 7) return NAN;
    float v = e == 0 ? ldexpf((float)m, -9) : ldexpf(1.0f + m / 8.0f, e - 7);
    return s ? -v : v;
}
/* e4m3 code nearest to x, ties to even, saturating at +-448 */
static uint8_t f32_to_fp8(float x) {
    if (fabsf(x) > 448.0f) return x > 0 ? 0x7e : 0xfe;
    uint8_t best = 0; float best_d = INFINITY;
    for (int b = 0; b < 256; b++) {
        if ((b & 0x7f) == 0x7f) continue;
        float d = fabsf(fp8_to_f32((uint8_t)b) - x);
        if (d < best_d || (d == best_d && (b & 1) == 0)) { best_d = d; best = (uint8_t)b; }
    }
    return best;
}
/* The fp8 kernels multiply by an approximate reciprocal of the scale: accept the neighbouring code */
static int fp8_close(uint8_t got, double ref) {
    uint8_t want = f32_to_fp8((float)ref);
    if (got == want) return 1;
    double ulp = fabs(fp8_to_f32(want)) / 8 + ldexp(1, -9);
    return fabs(fp8_to_f32(got) - ref) <= ulp * 1.01;
}

static uint64_t dev_upload(const void *host, size_t bytes) {
    uint64_t d = gpu_alloc(bytes);
    gpu_h2d(d, host, bytes);
    return d;
}
static uint64_t dev_zeros(size_t bytes) {
    void *z = calloc(1, bytes);
    uint64_t d = dev_upload(z, bytes);
    free(z);
    return d;
}
static float *download_f32(uint64_t d, size_t n) {
    float *h = malloc(n * 4);
    gpu_sync();
    gpu_d2h(h, d, n * 4);
    return h;
}

/* Worst |got - ref| over n values, reported when above tol_abs + tol_rel * |ref| */
static void check_close(const char *what, const float *got, const double *ref, size_t n, double tol_abs, double tol_rel) {
    size_t bad = 0, worst_i = 0; double worst = 0;
    for (size_t i = 0; i < n; i++) {
        double err = fabs((double)got[i] - ref[i]);
        if (!(err <= tol_abs + tol_rel * fabs(ref[i]))) {
            if (bad == 0 || err > worst || isnan(err)) { worst = err; worst_i = i; }
            bad++;
        }
    }
    char detail[160];
    snprintf(detail, sizeof(detail), "%zu of %zu off, e.g. [%zu] = %.9g, reference %.9g", bad, n, worst_i,
             bad ? (double)got[worst_i] : 0.0, bad ? ref[worst_i] : 0.0);
    check(bad == 0, what, detail);
}

/* ---------------------------------------------------------------- F1: the 11 LLM ops */

static void test_embedding(void) {
    enum { V = 37, D = 70, M = 300 };
    float *w = malloc(V * D * 4), *dy = malloc(M * D * 4);
    int32_t toks[M];
    for (int i = 0; i < V * D; i++) w[i] = frand();
    for (int i = 0; i < M * D; i++) dy[i] = frand();
    for (int m = 0; m < M; m++) toks[m] = (int32_t)(rnd() % V); /* repeats exercise the atomic add */
    uint64_t dw = dev_upload(w, V * D * 4), dt = dev_upload(toks, sizeof(toks)), dout = dev_zeros(M * D * 4);
    uint64_t ddy = dev_upload(dy, M * D * 4), dgw = dev_zeros(V * D * 4);

    gpu_emb_fwd_f32(dout, dw, dt, M, D);
    float *out = download_f32(dout, M * D);
    double *ref = calloc(V * D > M * D ? V * D : M * D, sizeof(double));
    for (int m = 0; m < M; m++) for (int j = 0; j < D; j++) ref[m * D + j] = w[toks[m] * D + j];
    check_close("gpu_emb_fwd_f32", out, ref, M * D, 0, 0);

    gpu_emb_bwd_f32(dgw, ddy, dt, M, D);
    float *gw = download_f32(dgw, V * D);
    memset(ref, 0, V * D * sizeof(double));
    for (int m = 0; m < M; m++) for (int j = 0; j < D; j++) ref[toks[m] * D + j] += dy[m * D + j];
    check_close("gpu_emb_bwd_f32", gw, ref, V * D, 1e-5, 1e-5);

    gpu_free(dw); gpu_free(dt); gpu_free(dout); gpu_free(ddy); gpu_free(dgw);
    free(w); free(dy); free(out); free(gw); free(ref);
}

static void test_elementwise(void) {
    enum { N = 100003 }; /* several blocks plus a partial one */
    float *a = malloc(N * 4), *b = malloc(N * 4);
    double *ref = malloc(N * sizeof(double));
    for (int i = 0; i < N; i++) { a[i] = frand() * 3; b[i] = frand(); }
    uint64_t da = dev_upload(a, N * 4), db = dev_upload(b, N * 4), dout = dev_zeros(N * 4);

    gpu_axpby_f32(dout, da, db, bits_arg(0.75f), bits_arg(-1.5f), N);
    float *got = download_f32(dout, N);
    for (int i = 0; i < N; i++) ref[i] = 0.75 * a[i] - 1.5 * b[i];
    check_close("gpu_axpby_f32", got, ref, N, 1e-6, 1e-6);
    free(got);

    gpu_scale_f32(da, bits_arg(-2.5f), N);
    got = download_f32(da, N);
    for (int i = 0; i < N; i++) ref[i] = -2.5 * a[i];
    check_close("gpu_scale_f32", got, ref, N, 0, 1e-7);
    free(got);

    uint64_t dsum = dev_zeros(4);
    gpu_sumsq_f32(dsum, db, N);
    got = download_f32(dsum, 1);
    double ss = 0;
    for (int i = 0; i < N; i++) ss += (double)b[i] * b[i];
    check_close("gpu_sumsq_f32", got, &ss, 1, 0, 1e-5);
    free(got);

    gpu_add_f32(dout, da, db, N);
    got = download_f32(dout, N);
    for (int i = 0; i < N; i++) ref[i] = (double)(-2.5f * a[i]) + b[i];
    check_close("gpu_add_f32", got, ref, N, 1e-6, 1e-6);
    free(got);

    gpu_relu2_fwd_f32(dout, db, N);
    got = download_f32(dout, N);
    for (int i = 0; i < N; i++) ref[i] = b[i] > 0 ? (double)b[i] * b[i] : 0;
    check_close("gpu_relu2_fwd_f32", got, ref, N, 0, 1e-6);
    free(got);

    gpu_zero_f32(dout, N);
    got = download_f32(dout, N);
    for (int i = 0; i < N; i++) ref[i] = 0;
    check_close("gpu_zero_f32", got, ref, N, 0, 0);
    free(got);

    gpu_free(da); gpu_free(db); gpu_free(dout); gpu_free(dsum);
    free(a); free(b); free(ref);
}

static void test_adamw(void) {
    enum { N = 5000 };
    float *w = malloc(N * 4), *g = malloc(N * 4), *m = malloc(N * 4), *v = malloc(N * 4);
    for (int i = 0; i < N; i++) { w[i] = frand(); g[i] = frand() * 0.1f; m[i] = frand() * 0.05f; v[i] = fabsf(frand()) * 0.01f; }
    const float lr = 1e-2f, wd = 0.1f, b1 = 0.9f, b2 = 0.999f, ibc1 = 1.0f / (1.0f - 0.9f * 0.9f), ibc2 = 1.0f / (1.0f - 0.999f * 0.999f);
    uint64_t dw = dev_upload(w, N * 4), dg = dev_upload(g, N * 4), dm = dev_upload(m, N * 4), dv = dev_upload(v, N * 4);
    gpu_adamw_update_f32(dw, dg, dm, dv, pack2(lr, wd), pack2(b1, b2), pack2(ibc1, ibc2), N);
    float *gw = download_f32(dw, N), *gm = download_f32(dm, N), *gv = download_f32(dv, N);
    double *rw = malloc(N * 8), *rm = malloc(N * 8), *rv = malloc(N * 8);
    for (int i = 0; i < N; i++) {
        rm[i] = (double)b1 * m[i] + (1.0 - b1) * g[i];
        rv[i] = (double)b2 * v[i] + (1.0 - b2) * (double)g[i] * g[i];
        rw[i] = w[i] * (1.0 - (double)lr * wd) - lr * (rm[i] * ibc1) / (sqrt(rv[i] * ibc2) + 1e-8);
    }
    check_close("gpu_adamw_update_f32 m", gm, rm, N, 1e-8, 1e-6);
    check_close("gpu_adamw_update_f32 v", gv, rv, N, 1e-10, 1e-6);
    check_close("gpu_adamw_update_f32 w", gw, rw, N, 1e-6, 1e-6); /* the update is lr-sized, the tolerance a tenth of it */
    gpu_free(dw); gpu_free(dg); gpu_free(dm); gpu_free(dv);
    free(w); free(g); free(m); free(v); free(gw); free(gm); free(gv); free(rw); free(rm); free(rv);
}

static void test_attn_transpose(void) {
    enum { B = 3, S = 5, H = 4, HD = 64, N = B * S * H * HD };
    float *x = malloc(N * 4);
    double *ref = malloc(N * 8);
    for (int i = 0; i < N; i++) x[i] = frand();
    uint64_t din = dev_upload(x, N * 4), dout = dev_zeros(N * 4);
    int64_t b_s = ((int64_t)B << 32) | S;
    for (int dir = 0; dir < 2; dir++) {
        gpu_attn_tr_f32(dout, din, b_s, ((int64_t)H << 32) | dir);
        float *got = download_f32(dout, N);
        for (int b = 0; b < B; b++) for (int h = 0; h < H; h++) for (int s = 0; s < S; s++) for (int d = 0; d < HD; d++) {
            size_t bhsd = (((size_t)b * H + h) * S + s) * HD + d, bshd = (((size_t)b * S + s) * H + h) * HD + d;
            if (dir == 0) ref[bshd] = x[bhsd]; else ref[bhsd] = x[bshd];
        }
        check_close(dir == 0 ? "gpu_attn_tr_f32 dir 0" : "gpu_attn_tr_f32 dir 1", got, ref, N, 0, 0);
        free(got);
    }
    gpu_free(din); gpu_free(dout); free(x); free(ref);
}

/* Attention prep shared by qkv_prep / q_bwd / kv_bwd: per head of 64 dims, RMSNorm (eps 1e-6) with
 * weight w, then RoPE with cos = cs[s * 32 + l], sin = cs[S * 32 + s * 32 + l] on pairs (l, l + 32). */
enum { AB = 2, AS = 5, ANH = 4, ANKV = 2, AQKV = (ANH + 2 * ANKV) * 64 };
static void attn_prep_ref(const double *x, const float *w, const float *cs, int s, double *y) {
    double ss = 0;
    for (int t = 0; t < 64; t++) ss += x[t] * x[t];
    double r = 1 / sqrt(ss / 64 + 1e-6);
    for (int l = 0; l < 32; l++) {
        double a = x[l] * r * w[l], b = x[l + 32] * r * w[l + 32];
        double c = cs[s * 32 + l], sn = cs[AS * 32 + s * 32 + l];
        y[l] = a * c - b * sn;
        y[l + 32] = a * sn + b * c;
    }
}
static int64_t attn_dims(void) { return ((int64_t)AB << 44) | ((int64_t)AS << 24) | ((int64_t)ANH << 12) | ANKV; }

static void test_qkv_prep(const float *qkv, const float *cs, const float *qnw, const float *knw) {
    enum { NO = AB * ANH * AS * 64 };
    uint64_t dqkv = dev_upload(qkv, AB * AS * AQKV * 4), dcs = dev_upload(cs, AS * 64 * 4);
    uint64_t dqn = dev_upload(qnw, 256), dkn = dev_upload(knw, 256);
    uint64_t dq = dev_zeros(NO * 2), dk = dev_zeros(NO * 2), dv = dev_zeros(NO * 2);
    gpu_qkv_prep_bf16(dq, dk, dv, dqkv, dqn, dkn, dcs, attn_dims());
    uint16_t *hq = malloc(NO * 2), *hk = malloc(NO * 2), *hv = malloc(NO * 2);
    gpu_sync();
    gpu_d2h(hq, dq, NO * 2); gpu_d2h(hk, dk, NO * 2); gpu_d2h(hv, dv, NO * 2);
    float *got[3]; double *ref[3];
    for (int p = 0; p < 3; p++) { got[p] = malloc(NO * 4); ref[p] = malloc(NO * 8); }
    const int n_rep = ANH / ANKV;
    for (int b = 0; b < AB; b++) for (int s = 0; s < AS; s++) for (int h = 0; h < ANH; h++) {
        const float *row = &qkv[(b * AS + s) * AQKV];
        int kh = h / n_rep;
        double xq[64], xk[64], yq[64], yk[64];
        for (int t = 0; t < 64; t++) { xq[t] = row[h * 64 + t]; xk[t] = row[(ANH + kh) * 64 + t]; }
        attn_prep_ref(xq, qnw, cs, s, yq);
        attn_prep_ref(xk, knw, cs, s, yk);
        size_t o = (((size_t)b * ANH + h) * AS + s) * 64;
        for (int t = 0; t < 64; t++) {
            ref[0][o + t] = yq[t]; ref[1][o + t] = yk[t];
            ref[2][o + t] = bf16_to_f32(f32_to_bf16(row[(ANH + ANKV + kh) * 64 + t])); /* V is copied */
            got[0][o + t] = bf16_to_f32(hq[o + t]); got[1][o + t] = bf16_to_f32(hk[o + t]); got[2][o + t] = bf16_to_f32(hv[o + t]);
        }
    }
    /* bf16 keeps 8 bits: half an ulp is 2^-9 relative, plus rsqrt.approx */
    check_close("gpu_qkv_prep_bf16 Q", got[0], ref[0], NO, 1e-3, 1.0 / 128);
    check_close("gpu_qkv_prep_bf16 K", got[1], ref[1], NO, 1e-3, 1.0 / 128);
    check_close("gpu_qkv_prep_bf16 V", got[2], ref[2], NO, 0, 0);
    for (int p = 0; p < 3; p++) { free(got[p]); free(ref[p]); }
    gpu_free(dqkv); gpu_free(dcs); gpu_free(dqn); gpu_free(dkn); gpu_free(dq); gpu_free(dk); gpu_free(dv);
    free(hq); free(hk); free(hv);
}

/* d/dx and d/dw of sum(g . attn_prep(x, w)) by central differences in double */
static void prep_grads(const double *x0, const float *w, const float *cs, int s, const double *g,
                       double *dx, double *dw) {
    double x[64], y[64];
    memcpy(x, x0, sizeof(x));
    for (int t = 0; t < 64; t++) {
        const double e = 1e-5;
        double lp = 0, lm = 0, keep = x[t];
        x[t] = keep + e; attn_prep_ref(x, w, cs, s, y); for (int u = 0; u < 64; u++) lp += g[u] * y[u];
        x[t] = keep - e; attn_prep_ref(x, w, cs, s, y); for (int u = 0; u < 64; u++) lm += g[u] * y[u];
        x[t] = keep;
        dx[t] = (lp - lm) / (2 * e);
    }
    float w2[64];
    memcpy(w2, w, sizeof(w2));
    for (int t = 0; t < 64; t++) {
        const double e = 1e-3;
        double lp = 0, lm = 0; float keep = w2[t];
        w2[t] = (float)(keep + e); attn_prep_ref(x, w2, cs, s, y); for (int u = 0; u < 64; u++) lp += g[u] * y[u];
        w2[t] = (float)(keep - e); attn_prep_ref(x, w2, cs, s, y); for (int u = 0; u < 64; u++) lm += g[u] * y[u];
        w2[t] = keep;
        dw[t] += (lp - lm) / ((double)(float)(keep + e) - (double)(float)(keep - e));
    }
}

static void test_qk_backward(const float *qkv, const float *cs, const float *qnw, const float *knw) {
    enum { NQ = AB * AS * AQKV, NO = AB * ANH * AS * 64 };
    float *gq = malloc(NO * 4), *gk = malloc(NO * 4), *gv = malloc(NO * 4);
    for (int i = 0; i < NO; i++) { gq[i] = frand(); gk[i] = frand(); gv[i] = frand(); }
    double *rdqkv = calloc(NQ, 8), rgq[64] = {0}, rgk[64] = {0};
    const int n_rep = ANH / ANKV;
    for (int b = 0; b < AB; b++) for (int s = 0; s < AS; s++) {
        const float *row = &qkv[(b * AS + s) * AQKV];
        double *drow = &rdqkv[(b * AS + s) * AQKV];
        for (int h = 0; h < ANH; h++) {
            double x[64], g[64];
            for (int t = 0; t < 64; t++) { x[t] = row[h * 64 + t]; g[t] = gq[(((size_t)b * ANH + h) * AS + s) * 64 + t]; }
            prep_grads(x, qnw, cs, s, g, &drow[h * 64], rgq);
        }
        for (int kh = 0; kh < ANKV; kh++) {
            double x[64], g[64] = {0};
            for (int t = 0; t < 64; t++) x[t] = row[(ANH + kh) * 64 + t];
            for (int r = 0; r < n_rep; r++) {
                size_t o = (((size_t)b * ANH + kh * n_rep + r) * AS + s) * 64;
                for (int t = 0; t < 64; t++) { g[t] += gk[o + t]; drow[(ANH + ANKV + kh) * 64 + t] += gv[o + t]; }
            }
            prep_grads(x, knw, cs, s, g, &drow[(ANH + kh) * 64], rgk);
        }
    }
    uint64_t dqkv = dev_upload(qkv, NQ * 4), dcs = dev_upload(cs, AS * 64 * 4);
    uint64_t dqn = dev_upload(qnw, 256), dkn = dev_upload(knw, 256);
    uint64_t dgq = dev_upload(gq, NO * 4), dgk = dev_upload(gk, NO * 4), dgv = dev_upload(gv, NO * 4);
    uint64_t dout = dev_zeros(NQ * 4), dgqn = dev_zeros(256), dgkn = dev_zeros(256);
    gpu_q_bwd_f32(dout, dgqn, dgq, dqkv, dqn, dcs, attn_dims());
    gpu_kv_bwd_f32(dout, dgkn, dgk, dgv, dqkv, dkn, dcs, attn_dims());
    float *got = download_f32(dout, NQ), *ggq = download_f32(dgqn, 64), *ggk = download_f32(dgkn, 64);
    check_close("gpu_q_bwd_f32 / gpu_kv_bwd_f32 dqkv", got, rdqkv, NQ, 2e-4, 2e-3);
    check_close("gpu_q_bwd_f32 dqnw", ggq, rgq, 64, 2e-3, 2e-3);
    check_close("gpu_kv_bwd_f32 dknw", ggk, rgk, 64, 2e-3, 2e-3);
    gpu_free(dqkv); gpu_free(dcs); gpu_free(dqn); gpu_free(dkn); gpu_free(dgq); gpu_free(dgk); gpu_free(dgv);
    gpu_free(dout); gpu_free(dgqn); gpu_free(dgkn);
    free(gq); free(gk); free(gv); free(rdqkv); free(got); free(ggq); free(ggk);
}

static void test_attention_prep(void) {
    float *qkv = malloc(AB * AS * AQKV * 4), cs[AS * 64], qnw[64], knw[64];
    for (int i = 0; i < AB * AS * AQKV; i++) qkv[i] = frand();
    for (int i = 0; i < AS * 32; i++) { double th = frand() * 3; cs[i] = (float)cos(th); cs[AS * 32 + i] = (float)sin(th); }
    for (int i = 0; i < 64; i++) { qnw[i] = 1 + frand() * 0.3f; knw[i] = 1 + frand() * 0.3f; }
    test_qkv_prep(qkv, cs, qnw, knw);
    test_qk_backward(qkv, cs, qnw, knw);
    free(qkv);
}

/* Causal attention backward, head dim 64, scale 1/8. bh heads of length S. */
static void flash_bwd_case(int BH, int S) {
    const int D = 64;
    size_t N = (size_t)BH * S * D;
    uint16_t *q = malloc(N * 2), *k = malloc(N * 2), *v = malloc(N * 2);
    float *o = calloc(N, 4), *dO = malloc(N * 4);
    double *rdq = calloc(N, 8), *rdk = calloc(N, 8), *rdv = calloc(N, 8);
    for (size_t i = 0; i < N; i++) { q[i] = f32_to_bf16(frand() * 2); k[i] = f32_to_bf16(frand() * 2); v[i] = f32_to_bf16(frand()); dO[i] = frand(); }
    double *P = malloc(sizeof(double) * S * S);
    for (int b = 0; b < BH; b++) {
        size_t base = (size_t)b * S * D;
#define QV(i, t) ((double)bf16_to_f32(q[base + (size_t)(i) * D + (t)]))
#define KV(j, t) ((double)bf16_to_f32(k[base + (size_t)(j) * D + (t)]))
#define VV(j, t) ((double)bf16_to_f32(v[base + (size_t)(j) * D + (t)]))
        for (int i = 0; i < S; i++) {
            double mx = -1e300, l = 0;
            for (int j = 0; j <= i; j++) {
                double a = 0;
                for (int t = 0; t < D; t++) a += QV(i, t) * KV(j, t);
                P[i * S + j] = a / 8;
                if (P[i * S + j] > mx) mx = P[i * S + j];
            }
            for (int j = 0; j <= i; j++) { P[i * S + j] = exp(P[i * S + j] - mx); l += P[i * S + j]; }
            for (int j = 0; j <= i; j++) P[i * S + j] /= l;
            for (int t = 0; t < D; t++) {
                double a = 0;
                for (int j = 0; j <= i; j++) a += P[i * S + j] * VV(j, t);
                o[base + (size_t)i * D + t] = (float)a;
            }
        }
        for (int i = 0; i < S; i++) {
            double Di = 0;
            for (int t = 0; t < D; t++) Di += (double)dO[base + (size_t)i * D + t] * o[base + (size_t)i * D + t];
            for (int j = 0; j <= i; j++) {
                double dp = 0;
                for (int t = 0; t < D; t++) dp += dO[base + (size_t)i * D + t] * VV(j, t);
                double ds = P[i * S + j] * (dp - Di) / 8;
                for (int t = 0; t < D; t++) {
                    rdq[base + (size_t)i * D + t] += ds * KV(j, t);
                    rdk[base + (size_t)j * D + t] += ds * QV(i, t);
                    rdv[base + (size_t)j * D + t] += P[i * S + j] * dO[base + (size_t)i * D + t];
                }
            }
        }
#undef QV
#undef KV
#undef VV
    }
    uint64_t dq = dev_zeros(N * 4), dk = dev_zeros(N * 4), dv = dev_zeros(N * 4);
    uint64_t Q = dev_upload(q, N * 2), K = dev_upload(k, N * 2), V = dev_upload(v, N * 2);
    uint64_t od[2] = { dev_upload(o, N * 4), dev_upload(dO, N * 4) };
    gpu_flash_attn_bwd_bf16(dq, dk, dv, Q, K, V, (uint64_t)(uintptr_t)od, ((int64_t)BH << 32) | S);
    const char *names[3] = { "gpu_flash_attn_bwd_bf16 dq", "gpu_flash_attn_bwd_bf16 dk", "gpu_flash_attn_bwd_bf16 dv" };
    uint64_t outs[3] = { dq, dk, dv };
    double *refs[3] = { rdq, rdk, rdv };
    for (int w = 0; w < 3; w++) {
        float *got = download_f32(outs[w], N);
        /* The kernels use ex2/rcp approximations: allow 1e-3 of the largest gradient */
        double mx = 0;
        for (size_t i = 0; i < N; i++) if (fabs(refs[w][i]) > mx) mx = fabs(refs[w][i]);
        char what[96];
        snprintf(what, sizeof(what), "%s (BH %d, S %d)", names[w], BH, S);
        check_close(what, got, refs[w], N, 1e-3 * mx + 1e-6, 2e-3);
        free(got);
    }
    gpu_free(dq); gpu_free(dk); gpu_free(dv); gpu_free(Q); gpu_free(K); gpu_free(V); gpu_free(od[0]); gpu_free(od[1]);
    free(q); free(k); free(v); free(o); free(dO); free(rdq); free(rdk); free(rdv); free(P);
}

static void test_flash_attn_bwd(void) {
    flash_bwd_case(2, 13);
    flash_bwd_case(3, 70);
    flash_bwd_case(65535 + 3, 2); /* more heads than grid y allows: launched in slices */
}

/* ---------------------------------------------------------------- F2: fp8 / bf16 GEMM flags */

/* C[M,N] = A[M,K] B[N,K]^T; flags: 1 A transposed, 2 B stored [K,N], 4 bf16 out, 8 accumulate, 16 scalar scale */
static int gemm_case(int fp8, int flags, int M, int N, int K) {
    int ta = flags & 1, tb = flags & 2, bf16_out = flags & 4, acc = flags & 8, scalar = flags & 16;
    size_t es = fp8 ? 1 : 2, na = (size_t)M * K, nb = (size_t)N * K, nc = (size_t)M * N;
    float *Al = malloc(na * 4), *Bl = malloc(nb * 4);
    uint8_t *Ah = malloc(na * es + 16), *Bh = malloc(nb * es + 16);
    for (size_t i = 0; i < na; i++) Al[i] = fp8 ? fp8_to_f32(f32_to_fp8(frand() * 4)) : bf16_to_f32(f32_to_bf16(frand()));
    for (size_t i = 0; i < nb; i++) Bl[i] = fp8 ? fp8_to_f32(f32_to_fp8(frand() * 4)) : bf16_to_f32(f32_to_bf16(frand()));
    for (int m = 0; m < M; m++) for (int kk = 0; kk < K; kk++) {
        size_t at = ta ? (size_t)kk * M + m : (size_t)m * K + kk;
        float x = Al[(size_t)m * K + kk];
        if (fp8) Ah[at] = f32_to_fp8(x); else { uint16_t h = f32_to_bf16(x); memcpy(Ah + at * 2, &h, 2); }
    }
    for (int n = 0; n < N; n++) for (int kk = 0; kk < K; kk++) {
        size_t at = tb ? (size_t)kk * N + n : (size_t)n * K + kk;
        float x = Bl[(size_t)n * K + kk];
        if (fp8) Bh[at] = f32_to_fp8(x); else { uint16_t h = f32_to_bf16(x); memcpy(Bh + at * 2, &h, 2); }
    }
    float *sa = malloc((M + 1) * 4), *sb = malloc((N + 1) * 4);
    for (int i = 0; i < M; i++) sa[i] = 0.5f + (float)(rnd() % 100) / 100;
    for (int i = 0; i < N; i++) sb[i] = 0.5f + (float)(rnd() % 100) / 100;
    if (scalar) { sa[0] = 1.75f; sb[0] = 0.625f; }
    size_t cbytes = nc * (bf16_out ? 2 : 4);
    uint8_t *C0 = malloc(cbytes + 4), *C = malloc(cbytes + 4);
    float *C0f = malloc(nc * 4);
    for (size_t i = 0; i < nc; i++) {
        float x = frand();
        if (bf16_out) { uint16_t h = f32_to_bf16(x); memcpy(C0 + i * 2, &h, 2); C0f[i] = bf16_to_f32(h); }
        else { memcpy(C0 + i * 4, &x, 4); C0f[i] = x; }
    }
    uint64_t dA = dev_upload(Ah, na * es + 16), dB = dev_upload(Bh, nb * es + 16), dC = dev_upload(C0, cbytes);
    uint64_t dsa = dev_upload(sa, M * 4), dsb = dev_upload(sb, N * 4);
    if (fp8) gpu_gemm_fp8_ex(dC, dA, dB, dsa, dsb, ((int64_t)M << 32) | (uint32_t)N, ((int64_t)flags << 32) | (uint32_t)K);
    else gpu_gemm_bf16_ex(dC, dA, dB, M, N, K, flags);
    gpu_sync();
    gpu_d2h(C, dC, cbytes);
    int bad = 0;
    for (int m = 0; m < M; m++) for (int n = 0; n < N; n++) {
        double s = 0, sabs = 0;
        for (int kk = 0; kk < K; kk++) { double p = (double)Al[(size_t)m * K + kk] * Bl[(size_t)n * K + kk]; s += p; sabs += fabs(p); }
        double sc = fp8 ? (scalar ? (double)sa[0] * sb[0] : (double)sa[m] * sb[n]) : 1.0;
        s *= sc; sabs *= sc;
        if (acc) { s += C0f[(size_t)m * N + n]; sabs += fabs(C0f[(size_t)m * N + n]); }
        double got;
        if (bf16_out) { uint16_t h; memcpy(&h, C + ((size_t)m * N + n) * 2, 2); got = bf16_to_f32(h); }
        else { float g; memcpy(&g, C + ((size_t)m * N + n) * 4, 4); got = g; }
        double tol = (bf16_out ? 1.0 / 128 : 2e-6) * sabs + 1e-6 + (bf16_out ? fabs(s) / 128 : 0);
        if (!(fabs(got - s) <= tol)) bad++;
    }
    gpu_free(dA); gpu_free(dB); gpu_free(dC); gpu_free(dsa); gpu_free(dsb);
    free(Al); free(Bl); free(Ah); free(Bh); free(sa); free(sb); free(C0); free(C); free(C0f);
    return bad;
}

static void test_gemm_flags(void) {
    static const int shapes[][3] = { { 130, 129, 64 }, { 17, 33, 48 }, { 128, 128, 64 } };
    for (int s = 0; s < 3; s++) {
        const int M = shapes[s][0], N = shapes[s][1], K = shapes[s][2];
        for (int fl = 0; fl < 32; fl++) {
            char what[96];
            snprintf(what, sizeof(what), "gpu_gemm_fp8_ex flags %d (%dx%dx%d)", fl, M, N, K);
            int bad = gemm_case(1, fl, M, N, K);
            char detail[32]; snprintf(detail, sizeof(detail), "%d wrong", bad);
            check(bad == 0, what, detail);
        }
        for (int fl = 0; fl < 16; fl++) {
            char what[96];
            snprintf(what, sizeof(what), "gpu_gemm_bf16_ex flags %d (%dx%dx%d)", fl, M, N, K);
            int bad = gemm_case(0, fl, M, N, K);
            char detail[32]; snprintf(detail, sizeof(detail), "%d wrong", bad);
            check(bad == 0, what, detail);
        }
    }
}

/* ---------------------------------------------------------------- GPU #5: fp8 dual over grid-y limit */

static void fp8_dual_case(int R, int C, int with_pre, int dual_entry) {
    size_t n = (size_t)R * C;
    float *src = malloc(n * 4), *pre = malloc(n * 4), scale = 0.0125f;
    for (size_t i = 0; i < n; i++) { src[i] = frand() * 3; pre[i] = frand(); }
    uint64_t ds = dev_upload(src, n * 4), dp = dev_upload(pre, n * 4), dsc = dev_upload(&scale, 4);
    uint64_t dq = dev_zeros(n), dqt = dev_zeros(n);
    if (dual_entry) gpu_f32_to_fp8_dual(dq, dqt, dsc, ds, R, C);
    else gpu_relu2_bwd_fp8(dq, dqt, dsc, ds, with_pre ? dp : 0, R, C);
    uint8_t *q = malloc(n), *qt = malloc(n);
    gpu_sync();
    gpu_d2h(q, dq, n); gpu_d2h(qt, dqt, n);
    size_t bad = 0, first_bad = 0;
    for (size_t r = 0; r < (size_t)R; r++) for (size_t c = 0; c < (size_t)C; c++) {
        size_t i = r * C + c;
        double x = src[i];
        if (with_pre && !dual_entry) x *= pre[i] > 0 ? 2.0 * pre[i] : 0.0;
        double ref = x / scale;
        if (!fp8_close(q[i], ref) || !fp8_close(qt[c * R + r], ref)) { if (!bad) first_bad = i; bad++; }
    }
    char what[96], detail[96];
    snprintf(what, sizeof(what), "%s %dx%d%s", dual_entry ? "gpu_f32_to_fp8_dual" : "gpu_relu2_bwd_fp8", R, C,
             with_pre ? " with pre" : "");
    snprintf(detail, sizeof(detail), "%zu of %zu wrong, first at %zu", bad, n, first_bad);
    check(bad == 0, what, detail);
    gpu_free(ds); gpu_free(dp); gpu_free(dsc); gpu_free(dq); gpu_free(dqt);
    free(src); free(pre); free(q); free(qt);
}

static void test_fp8_dual(void) {
    fp8_dual_case(33, 70, 1, 0);
    fp8_dual_case(33, 70, 0, 1);
    /* rows > 65535 * 32 = 2,097,120 need more than one launch */
    fp8_dual_case(2097120 + 77, 3, 1, 0);
    fp8_dual_case(2097120 + 77, 3, 0, 1);
}

/* ---------------------------------------------------------------- GPU #7: cross-entropy mean */

static void ce_case(int rows, int vocab, const int32_t *targets, int explicit_scale) {
    size_t n = (size_t)rows * vocab;
    float *logits = malloc(n * 4);
    for (size_t i = 0; i < n; i++) logits[i] = frand() * 4;
    int valid = 0;
    for (int r = 0; r < rows; r++) valid += targets[r] >= 0 && targets[r] < vocab;
    double scale = explicit_scale ? 0.25 : (valid ? 1.0 / valid : 0.0);
    double loss = 0, *grad = calloc(n, 8);
    for (int r = 0; r < rows; r++) {
        int t = targets[r];
        if (t < 0 || t >= vocab) continue; /* ignored row: no loss, zero gradient */
        const float *x = &logits[(size_t)r * vocab];
        double mx = -1e300, sum = 0;
        for (int j = 0; j < vocab; j++) if (x[j] > mx) mx = x[j];
        for (int j = 0; j < vocab; j++) sum += exp(x[j] - mx);
        loss += (log(sum) + mx - x[t]) * scale;
        for (int j = 0; j < vocab; j++) grad[(size_t)r * vocab + j] = (exp(x[j] - mx) / sum - (j == t)) * scale;
    }
    uint64_t dl = dev_zeros(4), dx = dev_upload(logits, n * 4), dt = dev_upload(targets, rows * 4);
    gpu_linear_ce_f32(dl, dx, dt, rows, vocab, explicit_scale ? bits_arg(0.25f) : 0);
    float *gl = download_f32(dl, 1), *gg = download_f32(dx, n);
    char what[96];
    snprintf(what, sizeof(what), "gpu_linear_ce_f32 loss (%d of %d rows valid%s)", valid, rows, explicit_scale ? ", scale 0.25" : "");
    check_close(what, gl, &loss, 1, 1e-5, 1e-4);
    snprintf(what, sizeof(what), "gpu_linear_ce_f32 grad (%d of %d rows valid%s)", valid, rows, explicit_scale ? ", scale 0.25" : "");
    check_close(what, gg, grad, n, 1e-6, 1e-4);
    gpu_free(dl); gpu_free(dx); gpu_free(dt);
    free(logits); free(grad); free(gl); free(gg);
}

static void test_cross_entropy(void) {
    /* Any target outside [0, vocab) is ignored, including PyTorch's ignore_index -100 */
    const int32_t mixed[7] = { 3, -100, 49, 50, 0, -1, 17 };
    const int32_t none[3] = { -100, -100, 1000 };
    int32_t many[600];
    for (int i = 0; i < 600; i++) many[i] = (i % 3 == 0) ? -100 : (int32_t)(rnd() % 50);
    ce_case(7, 50, mixed, 0);
    ce_case(7, 50, mixed, 1);
    ce_case(3, 50, none, 0);
    ce_case(600, 50, many, 0);
}

/* ---------------------------------------------------------------- rmsnorm backward eps */

static void rmsnorm_bwd_case(int use_eps_op, float eps) {
    enum { R = 9, C = 300 };
    float *x = malloc(R * C * 4), *dy = malloc(R * C * 4), w[C];
    for (int i = 0; i < R * C; i++) { x[i] = frand() * 0.2f; dy[i] = frand(); } /* small x so eps matters */
    for (int j = 0; j < C; j++) w[j] = 1 + frand() * 0.3f;
    double *rdx = malloc(R * C * 8), rdw[C] = {0};
    for (int r = 0; r < R; r++) {
        const float *xr = &x[r * C], *gr = &dy[r * C];
        double ss = 0, dot = 0;
        for (int j = 0; j < C; j++) ss += (double)xr[j] * xr[j];
        double rs = 1 / sqrt(ss / C + eps);
        for (int j = 0; j < C; j++) dot += (double)gr[j] * w[j] * xr[j];
        for (int j = 0; j < C; j++) {
            rdx[r * C + j] = rs * w[j] * gr[j] - xr[j] * rs * rs * rs * dot / C;
            rdw[j] += (double)gr[j] * xr[j] * rs;
        }
    }
    uint64_t dxin = dev_upload(x, R * C * 4), ddy = dev_upload(dy, R * C * 4), dw = dev_upload(w, C * 4);
    uint64_t ddx = dev_zeros(R * C * 4), ddw = dev_zeros(C * 4);
    int64_t rows_cols = ((int64_t)R << 32) | C;
    if (use_eps_op) gpu_rmsnorm_bwd_eps_f32(ddx, ddw, ddy, dxin, dw, rows_cols, bits_arg(eps));
    else gpu_rmsnorm_bwd_f32(ddx, ddw, ddy, dxin, dw, rows_cols);
    float *gdx = download_f32(ddx, R * C), *gdw = download_f32(ddw, C);
    char what[96];
    snprintf(what, sizeof(what), "%s dx (eps %g)", use_eps_op ? "gpu_rmsnorm_bwd_eps_f32" : "gpu_rmsnorm_bwd_f32", eps);
    check_close(what, gdx, rdx, R * C, 1e-4, 1e-3);
    snprintf(what, sizeof(what), "%s dw (eps %g)", use_eps_op ? "gpu_rmsnorm_bwd_eps_f32" : "gpu_rmsnorm_bwd_f32", eps);
    check_close(what, gdw, rdw, C, 1e-4, 1e-3);
    gpu_free(dxin); gpu_free(ddy); gpu_free(dw); gpu_free(ddx); gpu_free(ddw);
    free(x); free(dy); free(rdx); free(gdx); free(gdw);
}

/* ---------------------------------------------------------------- the other modules (smoke + simple refs) */

static void test_other_modules(void) {
    enum { R = 4, C = 96, N = R * C };
    float x[N], w[C];
    for (int i = 0; i < N; i++) x[i] = frand();
    for (int j = 0; j < C; j++) w[j] = 1 + frand() * 0.1f;
    uint64_t dx = dev_upload(x, sizeof(x)), dw = dev_upload(w, sizeof(w)), dout = dev_zeros(sizeof(x));
    double ref[N];

    gpu_softmax_f32(dout, dx, R, C);
    float *got = download_f32(dout, N);
    for (int r = 0; r < R; r++) {
        double mx = -1e300, sum = 0;
        for (int j = 0; j < C; j++) if (x[r * C + j] > mx) mx = x[r * C + j];
        for (int j = 0; j < C; j++) sum += exp(x[r * C + j] - mx);
        for (int j = 0; j < C; j++) ref[r * C + j] = exp(x[r * C + j] - mx) / sum;
    }
    check_close("gpu_softmax_f32", got, ref, N, 1e-6, 1e-4);
    free(got);

    gpu_rmsnorm_f32(dout, dx, dw, R, C, bits_arg(1e-5f));
    got = download_f32(dout, N);
    for (int r = 0; r < R; r++) {
        double ss = 0;
        for (int j = 0; j < C; j++) ss += (double)x[r * C + j] * x[r * C + j];
        double rs = 1 / sqrt(ss / C + 1e-5);
        for (int j = 0; j < C; j++) ref[r * C + j] = x[r * C + j] * rs * w[j];
    }
    check_close("gpu_rmsnorm_f32", got, ref, N, 1e-5, 1e-4);
    free(got);

    uint64_t dy = dev_upload(x, sizeof(x));
    gpu_relu2_bwd_f32(dout, dy, dx, N);
    got = download_f32(dout, N);
    for (int i = 0; i < N; i++) ref[i] = x[i] > 0 ? 2.0 * x[i] * x[i] : 0.0;
    check_close("gpu_relu2_bwd_f32", got, ref, N, 0, 1e-6);
    free(got);

    gpu_sgd_update_f32(dy, dx, bits_arg(0.5f), N); /* y = x - 0.5 x */
    got = download_f32(dy, N);
    for (int i = 0; i < N; i++) ref[i] = x[i] - 0.5 * x[i];
    check_close("gpu_sgd_update_f32", got, ref, N, 0, 1e-6);
    free(got);

    uint64_t dbf = dev_zeros(N * 2);
    gpu_f32_to_bf16(dbf, dx, N);
    uint16_t hb[N];
    gpu_sync();
    gpu_d2h(hb, dbf, sizeof(hb));
    int bad = 0;
    for (int i = 0; i < N; i++) bad += hb[i] != f32_to_bf16(x[i]);
    check(bad == 0, "gpu_f32_to_bf16", "values differ from round-to-nearest-even");

    uint64_t dq8 = dev_zeros(N), dsc = dev_zeros(R * 4);
    gpu_f32_to_fp8_rowwise(dq8, dsc, dx, R, C);
    uint8_t q8[N]; float sc[R];
    gpu_sync();
    gpu_d2h(q8, dq8, N); gpu_d2h(sc, dsc, sizeof(sc));
    bad = 0;
    for (int r = 0; r < R; r++) {
        double am = 0;
        for (int j = 0; j < C; j++) am = fmax(am, fabs(x[r * C + j]));
        double want = fmax(am / 448, 1e-12);
        if (fabs(sc[r] - want) > want * 1e-6) bad++;
        for (int j = 0; j < C; j++) bad += !fp8_close(q8[r * C + j], x[r * C + j] / sc[r]);
    }
    check(bad == 0, "gpu_f32_to_fp8_rowwise", "scales or codes differ");

    /* FlashAttention forward: S = 1 reduces to O = V */
    uint16_t qkv[3 * 64];
    for (int i = 0; i < 3 * 64; i++) qkv[i] = f32_to_bf16(frand());
    uint64_t dq = dev_upload(qkv, 128), dk = dev_upload(qkv + 64, 128), dv = dev_upload(qkv + 128, 128), dof = dev_zeros(256);
    gpu_flash_attn_bf16(dof, dq, dk, dv, ((int64_t)1 << 32) | 1, ((int64_t)2 << 32) | 64); /* flags 2: f32 out */
    got = download_f32(dof, 64);
    for (int t = 0; t < 64; t++) ref[t] = bf16_to_f32(qkv[128 + t]);
    check_close("gpu_flash_attn_bf16 (S = 1)", got, ref, 64, 1e-6, 1e-5);
    free(got);

    gpu_free(dx); gpu_free(dw); gpu_free(dout); gpu_free(dy); gpu_free(dbf); gpu_free(dq8); gpu_free(dsc);
    gpu_free(dq); gpu_free(dk); gpu_free(dv); gpu_free(dof);
}

/* ---------------------------------------------------------------- F7: graphs, gpu_alloc(0) */

static void test_graph_capture(void) {
    enum { N = 1000 };
    void *s = gpu_stream_create();
    uint64_t a = gpu_alloc(N * 4), b = gpu_alloc(N * 4), c = gpu_alloc(N * 4);
    float h[N];
    for (int i = 0; i < N; i++) h[i] = (float)i;
    gpu_h2d(a, h, sizeof(h));
    for (int i = 0; i < N; i++) h[i] = 1;
    gpu_h2d(b, h, sizeof(h));
    /* No gpu_set_stream: gpu_graph_begin makes s current for the capture */
    gpu_graph_begin(s);
    gpu_add_f32(c, a, b, N);   /* c = a + b */
    gpu_add_f32(a, c, b, N);   /* a = c + b */
    r7_launch_fill(b, 0, 1);   /* @gpu fn: b[0] = 0.0f */
    void *g = gpu_graph_end(s);
    for (int r = 0; r < 5; r++) gpu_graph_launch(g, s);
    gpu_stream_sync(s);
    gpu_d2h(h, a, sizeof(h));
    /* replay 1 adds 2 everywhere and zeroes b[0]; replays 2-5 add 2 except at 0 */
    check(h[5] == 15.0f && h[0] == 2.0f, "gpu_graph capture without gpu_set_stream", "wrong replay result");
    /* gpu_graph_end restored the default stream: this runs and syncs normally */
    gpu_add_f32(c, a, a, N);
    gpu_sync();
    gpu_d2h(h, c, sizeof(h));
    check(h[5] == 30.0f, "gpu_graph_end restores the current stream", NULL);
    gpu_graph_destroy(g);
    gpu_stream_destroy(s);
    gpu_free(a); gpu_free(b); gpu_free(c);

    uint64_t z = gpu_alloc(0);
    check(z == 0, "gpu_alloc(0) returns a null handle", NULL);
    gpu_free(z);
}

/* ---------------------------------------------------------------- F4: grid dims beyond 32 bits */

static void test_launch_range(void) {
    uint64_t d = dev_zeros(4);
    int err_pipe[2];
    if (pipe(err_pipe) != 0) { check(0, "pipe", NULL); return; }
    fflush(stdout);
    pid_t pid = fork();
    if (pid == 0) {
        /* 2^32 + 1 blocks used to wrap to 1 block. The range check runs before any CUDA call,
         * which a forked child could not make anyway. */
        dup2(err_pipe[1], 2);
        r7_launch_fill_grid((int64_t)((1ULL << 32) + 1), d);
        _exit(0);
    }
    close(err_pipe[1]);
    char msg[512] = {0};
    size_t len = 0;
    ssize_t got;
    while (len + 1 < sizeof(msg) && (got = read(err_pipe[0], msg + len, sizeof(msg) - 1 - len)) > 0) len += (size_t)got;
    close(err_pipe[0]);
    int status = 0;
    waitpid(pid, &status, 0);
    check(WIFEXITED(status) && WEXITSTATUS(status) == 1 && strstr(msg, "out of 32-bit range"),
          "gpu_launch with grid 2^32 + 1 stops with a range error", msg);
    uint32_t v = 1234;
    gpu_d2h(&v, d, 4);
    check(v == 0, "gpu_launch with grid 2^32 + 1 launched nothing", NULL);
    gpu_free(d);
}

int r7_gpu_driver_main(void) {
    test_embedding();
    test_elementwise();
    test_adamw();
    test_attn_transpose();
    test_attention_prep();
    test_flash_attn_bwd();
    test_gemm_flags();
    test_fp8_dual();
    test_cross_entropy();
    rmsnorm_bwd_case(0, 1e-6f);
    rmsnorm_bwd_case(1, 0.05f);
    test_other_modules();
    test_graph_capture();
    test_launch_range();
    return g_failures;
}
