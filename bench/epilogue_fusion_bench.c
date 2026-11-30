/* Fused epilogue / row kernels vs the existing kernel sequences they replace (CUDA events, median
 * of 50 timed runs after 5 warm-up runs). GB/s counts the bytes the fused operation must move
 * (each input read once, each output written once) for both columns, so the ratio of the two is
 * the speedup. Build and run with `make bench-epilogue` (needs libcuda.so.1). */
#define _GNU_SOURCE
#include "../src/lattice.h"
#include "../src/ptx_epilogue.h"

#include <dlfcn.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int (*cuInit_)(unsigned);
static int (*cuDeviceGet_)(int *, int);
static int (*cuCtxCreate_)(void **, unsigned, int);
static int (*cuModuleLoadData_)(void **, const void *);
static int (*cuModuleGetFunction_)(void **, void *, const char *);
static int (*cuMemAlloc_)(uint64_t *, size_t);
static int (*cuMemFree_)(uint64_t);
static int (*cuMemsetD8_)(uint64_t, unsigned char, size_t);
static int (*cuLaunchKernel_)(void *, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void *, void **, void **);
static int (*cuCtxSynchronize_)(void);
static int (*cuFuncSetAttribute_)(void *, int, int);
static int (*cuEventCreate_)(void **, unsigned);
static int (*cuEventRecord_)(void *, void *);
static int (*cuEventSynchronize_)(void *);
static int (*cuEventElapsedTime_)(float *, void *, void *);

#define CK(x) do { int rc_ = (x); if (rc_) { fprintf(stderr, "%s:%d: %s failed (%d)\n", __FILE__, __LINE__, #x, rc_); exit(1); } } while (0)

static void cuda_init(void) {
    void *lib = dlopen("libcuda.so.1", RTLD_NOW);
    if (!lib) { fprintf(stderr, "libcuda.so.1 not found\n"); exit(1); }
#define SYM(v, n) do { *(void **)&v = dlsym(lib, n); if (!v) { fprintf(stderr, "missing %s\n", n); exit(1); } } while (0)
    SYM(cuInit_, "cuInit"); SYM(cuDeviceGet_, "cuDeviceGet"); SYM(cuCtxCreate_, "cuCtxCreate_v2");
    SYM(cuModuleLoadData_, "cuModuleLoadData"); SYM(cuModuleGetFunction_, "cuModuleGetFunction");
    SYM(cuMemAlloc_, "cuMemAlloc_v2"); SYM(cuMemFree_, "cuMemFree_v2"); SYM(cuMemsetD8_, "cuMemsetD8_v2");
    SYM(cuLaunchKernel_, "cuLaunchKernel"); SYM(cuCtxSynchronize_, "cuCtxSynchronize");
    SYM(cuFuncSetAttribute_, "cuFuncSetAttribute"); SYM(cuEventCreate_, "cuEventCreate");
    SYM(cuEventRecord_, "cuEventRecord"); SYM(cuEventSynchronize_, "cuEventSynchronize");
    SYM(cuEventElapsedTime_, "cuEventElapsedTime");
    int dev;
    void *ctx;
    CK(cuInit_(0)); CK(cuDeviceGet_(&dev, 0)); CK(cuCtxCreate_(&ctx, 0, dev));
}

static void *get_fn(const char *ptx, const char *entry) {
    void *mod, *fn;
    CK(cuModuleLoadData_(&mod, ptx));
    CK(cuModuleGetFunction_(&fn, mod, entry));
    return fn;
}

/* A pseudo-random fill keeps NVFP4/FP8 paths realistic (no all-zero blocks) */
static uint64_t dev_buf(size_t bytes) {
    uint64_t p;
    CK(cuMemAlloc_(&p, bytes ? bytes : 1));
    CK(cuMemsetD8_(p, 0x3C, bytes ? bytes : 1)); /* f32 0x3C3C3C3C = 0.0115, bf16 0x3C3C = 0.0115 */
    return p;
}

typedef struct {
    void *fn;
    unsigned gx, gy, bx, by, smem;
    void *args[32];
} Launch;

static Launch launch(void *fn, unsigned gx, unsigned gy, unsigned bx, unsigned by, unsigned smem, int nargs, ...) {
    Launch l = { fn, gx, gy, bx, by, smem, { 0 } };
    va_list ap;
    va_start(ap, nargs);
    for (int i = 0; i < nargs; i++) l.args[i] = va_arg(ap, void *);
    va_end(ap);
    if (smem > 49152) CK(cuFuncSetAttribute_(fn, 8, (int)smem));
    return l;
}

static int cmp_float(const void *a, const void *b) {
    float x = *(const float *)a, y = *(const float *)b;
    return (x > y) - (x < y);
}

/* Median microseconds of running the launches back to back */
static double time_us(Launch *seq, int n) {
    enum { WARMUP = 5, RUNS = 50 };
    void *e0, *e1;
    CK(cuEventCreate_(&e0, 0));
    CK(cuEventCreate_(&e1, 0));
    float ms[RUNS];
    for (int r = -WARMUP; r < RUNS; r++) {
        CK(cuEventRecord_(e0, NULL));
        for (int i = 0; i < n; i++)
            CK(cuLaunchKernel_(seq[i].fn, seq[i].gx, seq[i].gy, 1, seq[i].bx, seq[i].by, 1, seq[i].smem, NULL, seq[i].args, NULL));
        CK(cuEventRecord_(e1, NULL));
        CK(cuEventSynchronize_(e1));
        if (r >= 0) CK(cuEventElapsedTime_(&ms[r], e0, e1));
    }
    qsort(ms, RUNS, sizeof(float), cmp_float);
    return 1000.0 * (ms[RUNS / 2 - 1] + ms[RUNS / 2]) / 2;
}

static void report(const char *what, unsigned rows, unsigned cols, double bytes, double fused_us, double base_us, const char *base) {
    printf("| %-34s | %5u x %-6u | %8.1f | %7.0f | %8.1f | %7.0f | %5.2fx | %s\n", what, rows, cols, fused_us, bytes / fused_us / 1e3,
           base_us, bytes / base_us / 1e3, base_us / fused_us, base);
    fflush(stdout);
}

static EpilogueSpec *spec(const char *text, EpiContext ctx) {
    char err[256];
    int line;
    EpilogueSpec *s = lat_epi_parse(text, ctx, err, sizeof(err), &line);
    if (!s) { fprintf(stderr, "spec error (line %d): %s\n", line, err); exit(1); }
    return s;
}

static void *rows_kernel(const char *text, unsigned cols, unsigned *smem) {
    EpilogueSpec *s = spec(text, EPI_CTX_ROWS);
    char *ptx;
    size_t len;
    if (!lat_epi_emit_rows_module(s, "fused", &ptx, &len)) exit(1);
    *smem = (unsigned)lat_epi_rows_smem_bytes(s, cols);
    void *fn = get_fn(ptx, "fused");
    lat_epi_free(s);
    return fn;
}

static char *g_nvfp4, *g_fp8, *g_llm, *g_ce;

static const char *RMSNORM_NVFP4 =
    "(in x bf16) (in r bf16) (colvec w f32) (scalar eps f32) (scalar rht u32)"
    "(let h (+ x r)) (out xout bf16 h) (rowreduce ss sumsq h)"
    "(let y (* (* (bf16 h) (rsqrt (fma ss (rcp ncols) eps))) w))"
    "(out yb bf16 y) (out yq nvfp4 y (rht16 rht))";
static const char *RMSNORM_FP8 =
    "(in x bf16) (in r bf16) (colvec w f32) (scalar eps f32)"
    "(let h (+ x r)) (out xout bf16 h) (rowreduce ss sumsq h)"
    "(let y (* (* (bf16 h) (rsqrt (fma ss (rcp ncols) eps))) w))"
    "(out yb bf16 y) (out y8 fp8 (bf16 y) rowwise (amax y))";
static const char *RELU2_NVFP4 =
    "(in u bf16) (scalar rht u32) (let a (sq (relu u))) (out ab bf16 a) (out aq nvfp4 a (dscale 0.75) (rht16 rht))";
static const char *RELU2_NVFP4_FP8 =
    "(in u bf16) (scalar rht u32) (let a (sq (relu u))) (out ab bf16 a) (out aq nvfp4 a (dscale 0.75) (rht16 rht))"
    "(out a8 fp8 (bf16 a) rowwise (amax a))";
#define ADAMW_CORE \
    "(in w f32) (in g f32) (in m f32) (in v f32)" \
    "(scalar lr f32) (scalar wd f32) (scalar b1 f32) (scalar b2 f32) (scalar ibc1 f32) (scalar ibc2 f32)" \
    "(let m2 (fma (- 1 b1) g (* b1 m))) (let v2 (fma (- 1 b2) (* g g) (* b2 v)))" \
    "(let w2 (fma (neg lr) (div_fast (* m2 ibc1) (+ (sqrt (* v2 ibc2)) 1e-8)) (* w (- 1 (* lr wd)))))" \
    "(out wo f32 w2) (out mo f32 m2) (out vo f32 v2)"
static const char *ADAMW_FP8 = ADAMW_CORE "(out w8 fp8 w2 rowwise)";
static const char *ADAMW_NVFP4 = ADAMW_CORE "(out w4 nvfp4 w2 (dscale tensor))";
static const char *CE =
    "(in z f32) (rowvec tgt i32) (scalar gscale f32) (rowreduce l lse z)"
    "(let onehot (select (== col tgt) 1 0)) (rowreduce zt sum (* onehot z))"
    "(rowout loss (- l zt)) (out dz f32 (* (- (exp (- z l)) onehot) gscale))";
static const char *SOFTCAP_CE =
    "(in logit f32) (rowvec tgt i32) (scalar cap f32) (scalar gscale f32)"
    "(let t (tanh (* logit (rcp cap)))) (let z (* cap t)) (rowreduce l lse z)"
    "(let onehot (select (== col tgt) 1 0)) (rowreduce zt sum (* onehot z))"
    "(rowout loss (- l zt)) (out dlogit bf16 (* (* (- (exp (- z l)) onehot) (- 1 (* t t))) gscale))";

static void bench_rows(unsigned M, unsigned D) {
    size_t n = (size_t)M * D;
    uint64_t x = dev_buf(n * 2), r = dev_buf(n * 2), w = dev_buf(D * 4);
    uint64_t xo = dev_buf(n * 2), yb = dev_buf(n * 2), q = dev_buf(n / 2), s = dev_buf(n / 16), sc = dev_buf(4), y8 = dev_buf(n), rs = dev_buf(M * 4);
    uint64_t c8 = dev_buf(n), cb = dev_buf(n * 2), crs = dev_buf(M * 4);
    float eps = 1e-6f;
    uint32_t rht = 1, nv4 = (uint32_t)(n / 4);
    unsigned smem;

    void *f = rows_kernel(RMSNORM_NVFP4, D, &smem);
    Launch a = launch(f, M, 1, 256, 1, smem, 12, &x, &r, &w, &eps, &rht, &xo, &yb, &q, &s, &sc, &M, &D);
    Launch b = launch(get_fn(g_nvfp4, "lat_rmsnorm_nvfp4_bf16"), M, 1, 256, 1, 0, 11, &xo, &yb, &q, &s, &sc, &x, &r, &w, &D, &eps, &rht);
    report("add+RMSNorm -> bf16 + NVFP4 (RHT)", M, D, (8 + 9.0 / 16) * n, time_us(&a, 1), time_us(&b, 1), "lat_rmsnorm_nvfp4_bf16");

    f = rows_kernel(RMSNORM_FP8, D, &smem);
    a = launch(f, M, 1, 256, 1, smem, 10, &x, &r, &w, &eps, &xo, &yb, &y8, &rs, &M, &D);
    b = launch(get_fn(g_fp8, "lat_rmsnorm_fp8_bf16"), M, 1, 256, 1, 0, 9, &xo, &yb, &y8, &rs, &x, &r, &w, &D, &eps);
    report("add+RMSNorm -> bf16 + FP8 rowwise", M, D, 9.0 * n, time_us(&a, 1), time_us(&b, 1), "lat_rmsnorm_fp8_bf16");

    f = rows_kernel(RELU2_NVFP4, D, &smem);
    a = launch(f, M, 1, 256, 1, smem, 8, &x, &rht, &yb, &q, &s, &sc, &M, &D);
    b = launch(get_fn(g_nvfp4, "lat_relu2_nvfp4_bf16"), (nv4 + 255) / 256, 1, 256, 1, 0, 7, &yb, &q, &s, &sc, &x, &nv4, &rht);
    report("ReLU^2 -> bf16 + NVFP4 (RHT)", M, D, (4 + 9.0 / 16) * n, time_us(&a, 1), time_us(&b, 1), "lat_relu2_nvfp4_bf16");

    f = rows_kernel(RELU2_NVFP4_FP8, D, &smem);
    a = launch(f, M, 1, 256, 1, smem, 10, &x, &rht, &yb, &q, &s, &sc, &y8, &rs, &M, &D);
    Launch seq[2] = {
        launch(get_fn(g_nvfp4, "lat_relu2_nvfp4_bf16"), (nv4 + 255) / 256, 1, 256, 1, 0, 7, &yb, &q, &s, &sc, &x, &nv4, &rht),
        launch(get_fn(g_fp8, "lat_relu2_fp8_bf16"), M, 1, 256, 1, 0, 5, &cb, &c8, &crs, &x, &D),
    };
    report("ReLU^2 -> bf16 + NVFP4 + FP8 rowwise", M, D, (5 + 9.0 / 16) * n, time_us(&a, 1), time_us(seq, 2), "relu2_nvfp4_bf16 + relu2_fp8_bf16");

    uint64_t list[] = { x, r, w, xo, yb, q, s, sc, y8, rs, c8, cb, crs };
    for (size_t i = 0; i < sizeof(list) / sizeof(list[0]); i++) CK(cuMemFree_(list[i]));
}

static void bench_adamw(unsigned M, unsigned D) {
    size_t n = (size_t)M * D;
    uint64_t w = dev_buf(n * 4), g = dev_buf(n * 4), m = dev_buf(n * 4), v = dev_buf(n * 4);
    uint64_t w8 = dev_buf(n), rs = dev_buf(M * 4), q = dev_buf(n / 2), s = dev_buf(n / 16), ts = dev_buf(4);
    float lr = 0, wd = 0, b1 = 0.9f, b2 = 0.95f, c1 = 1, c2 = 1; /* lr 0 keeps the weights stable over the runs */
    uint32_t n32 = (uint32_t)n, nv4 = n32 / 4, seed = 0;
    unsigned smem;
    void *f = rows_kernel(ADAMW_FP8, D, &smem);
    Launch a = launch(f, M, 1, 256, 1, smem, 17, &w, &g, &m, &v, &lr, &wd, &b1, &b2, &c1, &c2, &w, &m, &v, &w8, &rs, &M, &D);
    Launch seq[2] = {
        launch(get_fn(g_llm, "lat_adamw_update_f32"), (n32 + 255) / 256, 1, 256, 1, 0, 11, &w, &g, &m, &v, &lr, &wd, &b1, &b2, &c1, &c2, &n32),
        launch(get_fn(g_fp8, "lat_f32_to_fp8_rowwise"), M, 1, 256, 1, 0, 4, &w8, &rs, &w, &D),
    };
    report("AdamW + FP8 rowwise weight copy", M, D, 29.0 * n, time_us(&a, 1), time_us(seq, 2), "adamw_update_f32 + f32_to_fp8_rowwise");
    f = rows_kernel(ADAMW_NVFP4, D, &smem);
    a = launch(f, M, 1, 256, 1, smem, 18, &w, &g, &m, &v, &lr, &wd, &b1, &b2, &c1, &c2, &w, &m, &v, &q, &s, &ts, &M, &D);
    seq[1] = launch(get_fn(g_nvfp4, "lat_quant_nvfp4"), (nv4 + 255) / 256, 1, 256, 1, 0, 6, &q, &s, &ts, &w, &nv4, &seed);
    report("AdamW + NVFP4 weight copy", M, D, (28 + 9.0 / 16) * n, time_us(&a, 1), time_us(seq, 2), "adamw_update_f32 + quant_nvfp4");
    uint64_t list[] = { w, g, m, v, w8, rs, q, s, ts };
    for (size_t i = 0; i < sizeof(list) / sizeof(list[0]); i++) CK(cuMemFree_(list[i]));
}

static void bench_ce(unsigned M, unsigned V) {
    size_t n = (size_t)M * V;
    uint64_t z = dev_buf(n * 4), z2 = dev_buf(n * 4), tgt = dev_buf(M * 4), loss = dev_buf(M * 4), g16 = dev_buf(n * 2), l1 = dev_buf(4);
    CK(cuMemsetD8_(tgt, 0, M * 4));
    float gs = 1.0f / M, cap = 30.0f;
    uint64_t null_ptr = 0;
    unsigned smem;
    /* in place, as gpu_linear_ce_f32 */
    void *f = rows_kernel(CE, V, &smem);
    Launch a = launch(f, M, 1, 256, 1, smem, 7, &z, &tgt, &gs, &loss, &z, &M, &V);
    Launch b = launch(get_fn(g_ce, "lat_linear_ce_f32"), M, 1, 256, 1, 0, 6, &l1, &z2, &tgt, &V, &gs, &null_ptr);
    report("cross-entropy fwd+bwd (in place)", M, V, 8.0 * n, time_us(&a, 1), time_us(&b, 1), "lat_linear_ce_f32");
    f = rows_kernel(SOFTCAP_CE, V, &smem);
    a = launch(f, M, 1, 256, 1, smem, 8, &z, &tgt, &cap, &gs, &loss, &g16, &M, &V);
    report("softcap + CE fwd+bwd -> bf16 grad", M, V, 6.0 * n, time_us(&a, 1), time_us(&b, 1), "lat_linear_ce_f32 (no softcap)");
    uint64_t list[] = { z, z2, tgt, loss, g16, l1 };
    for (size_t i = 0; i < sizeof(list) / sizeof(list[0]); i++) CK(cuMemFree_(list[i]));
}

/* The @ptx (FP32 SIMT, 16x16 tile) contraction: epilogue cost inside the GEMM vs separate passes */
static void bench_contract(unsigned M, unsigned N, unsigned K) {
    EpilogueSpec *epi = spec("(out cb bf16 x) (out act nvfp4 (sq (relu x)) (dscale 0.75))", EPI_CTX_GEMM);
    char *p1 = NULL, *p2 = NULL;
    size_t l1 = 0, l2 = 0;
    FILE *f = open_memstream(&p1, &l1);
    lat_emit_ptx_semiring_contract(f, "mm", 0, 0, NULL);
    fclose(f);
    f = open_memstream(&p2, &l2);
    lat_emit_ptx_semiring_contract(f, "mm_epi", 0, 0, epi);
    fclose(f);
    size_t n = (size_t)M * N;
    uint64_t A = dev_buf((size_t)M * K * 4), B = dev_buf((size_t)K * N * 4), C = dev_buf(n * 4), cb = dev_buf(n * 2);
    uint64_t act = dev_buf(n * 4), q = dev_buf(n / 2), s = dev_buf(n / 16), sc = dev_buf(4);
    uint64_t m64 = M, n64 = N, k64 = K;
    uint32_t n32 = (uint32_t)n, nv4 = n32 / 4;
    Launch a = launch(get_fn(p2, "mm_epi"), (N + 15) / 16, (M + 15) / 16, 16, 16, 0, 9, &A, &B, &m64, &n64, &k64, &cb, &q, &s, &sc);
    Launch seq[3] = {
        launch(get_fn(p1, "mm"), (N + 15) / 16, (M + 15) / 16, 16, 16, 0, 6, &C, &A, &B, &m64, &n64, &k64),
        launch(get_fn(g_llm, "lat_f32_to_bf16"), (n32 + 255) / 256, 1, 256, 1, 0, 3, &cb, &C, &n32),
        launch(get_fn(g_nvfp4, "lat_relu2_nvfp4"), (nv4 + 255) / 256, 1, 256, 1, 0, 6, &act, &q, &s, &sc, &C, &nv4),
    };
    double t_plain = time_us(seq, 1);
    printf("| %-34s | %5u x %-6u | %8.1f |         | %8.1f |         | %5.2fx | @ptx GEMM + f32_to_bf16 + relu2_nvfp4 (GEMM alone %.1f us, K=%u)\n",
           "@ptx GEMM + epilogue bf16 + NVFP4", M, N, time_us(&a, 1), time_us(seq, 3), time_us(seq, 3) / time_us(&a, 1), t_plain, K);
    uint64_t list[] = { A, B, C, cb, act, q, s, sc };
    for (size_t i = 0; i < sizeof(list) / sizeof(list[0]); i++) CK(cuMemFree_(list[i]));
    lat_epi_free(epi);
    free(p1);
    free(p2);
}

int main(void) {
    cuda_init();
    size_t len;
    if (!lat_emit_ptx_nvfp4(&g_nvfp4, &len) || !lat_emit_ptx_fp8_ops(&g_fp8, &len) || !lat_emit_ptx_llm_ops(&g_llm, &len) ||
        !lat_emit_ptx_linear_ce(&g_ce, &len))
        return 1;
    printf("| %-34s | %-14s | fused us | GB/s    | base us  | GB/s    | speed  | baseline\n", "operation", "rows x cols");
    printf("|------------------------------------|----------------|----------|---------|----------|---------|--------|---------\n");
    unsigned dims[3] = { 1024, 3072, 4096 };
    for (int i = 0; i < 3; i++) bench_rows(8192, dims[i]);
    for (int i = 0; i < 3; i++) bench_adamw(8192, dims[i]);
    bench_ce(8192, 32768);
    bench_ce(2048, 131072);
    bench_contract(4096, 1024, 1024);
    bench_contract(4096, 4096, 1024);
    return 0;
}
