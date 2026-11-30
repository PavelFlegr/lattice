/* Blackwell sm_120a (RTX 50xx) block-scaled GEMMs: C = A * B^T with A [M, K] and B [N, K] row-major
 * (both K-contiguous, the orientation of gpu_gemm_nvfp4_ex and gpu_gemm_fp8_ex without transpose
 * flags), C [M, N] row-major f32 or bf16.
 *
 *   FP8:   A, B e4m3 bytes; sA [M] / sB [N] f32 dequantisation scales (gpu_f32_to_fp8_rowwise), or
 *          per-tensor sA[0] / sB[0] with LAT_SM120_GEMM_SCALAR_SCALE. C = (A.B^T) * sA[m] * sB[n].
 *   NVFP4: Aq [M, K/2], Bq [N, K/2] e2m1 pairs (low nibble = even k), SA [M, K/16], SB [N, K/16]
 *          ue4m3 1x16 block scales, stA / stB device f32 tensor scales, exactly as written by
 *          gpu_quant_nvfp4 / gpu_quant_dual_nvfp4_bf16. C = (A.B^T) * stA * stB / 36.
 *
 * Kernel shape: a 128x128 CTA tile, one producer warp that streams A/B tiles with TMA
 * (cp.async.bulk.tensor, swizzled) into a ring of shared-memory stages guarded by full/empty
 * mbarriers, and eight consumer warps that ldmatrix + mma.sync out of the ring. The kernel and its
 * host-side C launcher are generated per `(contract ...)` so each one can carry its own epilogue. */
#ifndef LAT_PTX_GEMM_SM120_H
#define LAT_PTX_GEMM_SM120_H

#include <stdbool.h>
#include <stddef.h>
#include <stdio.h>

#include "ptx_epilogue.h"

typedef enum {
    LAT_SM120_GEMM_FP8,   /* e4m3 x e4m3, mma.sync m16n8k32 */
    LAT_SM120_GEMM_NVFP4, /* e2m1 x e2m1 with ue4m3 1x16 scales, mma.sync m16n8k64 mxf4nvf4 */
} LatSm120GemmKind;

/* Bits of the host function's `flags` argument. The low byte uses the same values as
 * gpu_gemm_fp8_ex so call sites port over unchanged; transpose bits (1, 2) are rejected. */
#define LAT_SM120_GEMM_BF16_OUT     4u  /* C is bf16 instead of f32 */
#define LAT_SM120_GEMM_ACCUMULATE   8u  /* C += A.B^T instead of C = A.B^T */
#define LAT_SM120_GEMM_SCALAR_SCALE 16u /* FP8: sA / sB hold one per-tensor scale each */
#define LAT_SM120_GEMM_SPLIT_SHIFT  8   /* bits 8..15: split-K count to force (0 = automatic, 1 = off) */

typedef struct {
    LatSm120GemmKind kind;
    const char *name;             /* PTX entry and host function name */
    const EpilogueSpec *epilogue; /* NULL: f32/bf16 stores straight from the mma fragments */
} LatSm120Gemm;

/* The PTX module (one .entry named g->name). Returns a malloc'd NUL-terminated string. */
bool lat_sm120_gemm_emit_ptx(const LatSm120Gemm *g, char **out_buf, size_t *out_len);

/* Number of parameters of the generated host function (operands, shapes, flags, epilogue args). */
int lat_sm120_gemm_host_param_count(const LatSm120Gemm *g);

/* C runtime support shared by every sm_120 GEMM launcher (tensor-map cache, split-K choice).
 * Emit once, after the CUDA runtime core and before any launcher. */
void lat_sm120_gemm_emit_runtime_helpers(FILE *rf);

/* The host function `g->name(...)` that validates shapes, builds the tensor maps and launches the
 * kernel stored in the C string `ptx_symbol`. */
void lat_sm120_gemm_emit_host_wrapper(FILE *rf, const LatSm120Gemm *g, const char *ptx_symbol);

#endif
