// blobs
// sve-lengths
/* Checks every AArch64 contract kernel (SVE and NEON in all six semirings, SME (sum, mul)) against a scalar
 * reference over shapes that leave partial vectors and include K = 0. */
#include "a64rt.h"
extern char _binary_sve_sum_mul_bin_start[];
extern char _binary_sve_sum_add_bin_start[];
extern char _binary_sve_min_mul_bin_start[];
extern char _binary_sve_min_add_bin_start[];
extern char _binary_sve_max_mul_bin_start[];
extern char _binary_sve_max_add_bin_start[];
extern char _binary_neon_sum_mul_bin_start[];
extern char _binary_neon_sum_add_bin_start[];
extern char _binary_neon_min_mul_bin_start[];
extern char _binary_neon_min_add_bin_start[];
extern char _binary_neon_max_mul_bin_start[];
extern char _binary_neon_max_add_bin_start[];
extern char _binary_sme_sum_mul_bin_start[];
typedef void contract_fn(float *C, const float *A, const float *B, i64 M, i64 N, i64 K);
static const struct { const char *name; char *code; int add_op, mul_op; } k_kernels[] = {
    { "sve_sum_mul", _binary_sve_sum_mul_bin_start, 0, 0 },
    { "sve_sum_add", _binary_sve_sum_add_bin_start, 0, 1 },
    { "sve_min_mul", _binary_sve_min_mul_bin_start, 1, 0 },
    { "sve_min_add", _binary_sve_min_add_bin_start, 1, 1 },
    { "sve_max_mul", _binary_sve_max_mul_bin_start, 2, 0 },
    { "sve_max_add", _binary_sve_max_add_bin_start, 2, 1 },
    { "neon_sum_mul", _binary_neon_sum_mul_bin_start, 0, 0 },
    { "neon_sum_add", _binary_neon_sum_add_bin_start, 0, 1 },
    { "neon_min_mul", _binary_neon_min_mul_bin_start, 1, 0 },
    { "neon_min_add", _binary_neon_min_add_bin_start, 1, 1 },
    { "neon_max_mul", _binary_neon_max_mul_bin_start, 2, 0 },
    { "neon_max_add", _binary_neon_max_add_bin_start, 2, 1 },
    { "sme_sum_mul", _binary_sme_sum_mul_bin_start, 0, 0 }
};

static float combine(int add_op, float acc, float v) {
    if (add_op == 0) return acc + v;
    if (add_op == 1) return v < acc ? v : acc;
    return v > acc ? v : acc;
}

int main(void) {
    static float A[64 * 64], B[64 * 64], C[64 * 64];
    static const i64 shapes[][3] = { {1, 1, 1}, {3, 5, 7}, {4, 17, 3}, {2, 70, 5}, {5, 9, 0}, {7, 64, 13} };
    int bad = 0;
    for (u64 s = 0; s < sizeof(shapes) / sizeof(shapes[0]); s++) {
        i64 M = shapes[s][0], N = shapes[s][1], K = shapes[s][2];
        for (i64 i = 0; i < M * K; i++) A[i] = (float)((i * 7) % 11) - 5.0f;
        for (i64 i = 0; i < K * N; i++) B[i] = (float)((i * 5) % 13) - 6.0f;
        for (u64 t = 0; t < sizeof(k_kernels) / sizeof(k_kernels[0]); t++) {
            int add_op = k_kernels[t].add_op, mul_op = k_kernels[t].mul_op;
            for (i64 i = 0; i < 64 * 64; i++) C[i] = 12345.0f;
            ((contract_fn *)(void *)k_kernels[t].code)(C, A, B, M, N, K);
            for (i64 i = 0; i < M; i++) for (i64 j = 0; j < N; j++) {
                union { unsigned u; float f; } zero = { add_op == 0 ? 0u : add_op == 1 ? 0x7F800000u : 0xFF800000u };
                float want = zero.f;
                for (i64 k = 0; k < K; k++) {
                    float a = A[i * K + k], b = B[k * N + j];
                    want = combine(add_op, want, mul_op == 0 ? a * b : a + b);
                }
                if (C[i * N + j] != want) {
                    if (bad++ < 8) {
                        put_str(k_kernels[t].name); put_str(" M="); put_int(M); put_str(" N="); put_int(N);
                        put_str(" K="); put_int(K); put_str(": C["); put_int(i); put_str(","); put_int(j);
                        put_str("] = "); put_int((i64)C[i * N + j]); put_str(", want "); put_int((i64)want); put_str("\n");
                    }
                }
            }
            if (C[M * N] != 12345.0f) { put_str(k_kernels[t].name); put_str(": wrote past C\n"); bad++; }
        }
    }
    return bad != 0;
}
