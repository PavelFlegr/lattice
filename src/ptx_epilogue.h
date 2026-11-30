/* Row-tile epilogue pipeline for generated PTX kernels.
 *
 * One emitter serves two producers:
 *   - the sm_120 GEMM (ptx_gemm_sm120.c): after the main loop the CTA stages its f32 accumulator
 *     tile into shared memory and hands it here, so a trailing map / row reduction / quantize runs
 *     before anything reaches HBM;
 *   - standalone fused row kernels (residual add + RMSNorm + dual quant, AdamW + weight refresh),
 *     which load their f32 rows into the same shared tile layout and reuse the same output writers.
 *
 * Why a shared-memory hand-off instead of working on mma fragments directly: NVFP4 1x16 blocks,
 * RHT-16 and row reductions all need row-contiguous data, which the m16n8 fragment layout spreads
 * across a lane quad and two n8 tiles. Staging through shared memory (free after the main loop)
 * keeps the GEMM ignorant of the epilogue and gives coalesced stores.
 *
 * Ownership: the GEMM emitter owns everything up to a filled tile; this module owns everything
 * after it (kernel params it needs, the math, every global store). */
#ifndef LAT_PTX_EPILOGUE_H
#define LAT_PTX_EPILOGUE_H

#include <stdbool.h>
#include <stdio.h>

/* Opaque: built by the frontend from an (epilogue ...) clause, see ptx_epilogue.c. */
typedef struct EpilogueSpec EpilogueSpec;

/* Where the filled tile is and which part of the output it covers. All register names are PTX
 * registers already declared and loaded by the caller. */
typedef struct {
    const char *tile_smem;      /* .u32 shared address of tile element (0,0) */
    int tile_rows, tile_cols;   /* BM x BN, compile-time */
    int row_stride_bytes;       /* bytes between tile rows (BN*4 plus padding against bank conflicts) */
    const char *row0, *col0;    /* .u32 global row/col of tile element (0,0) */
    const char *rows, *cols;    /* .u32 problem bounds M, N: elements outside are not stored */
    const char *tid;            /* .u32 thread index within the threads running the epilogue */
    int nthreads;               /* how many threads run the epilogue (compile-time) */
    const char *label_prefix;   /* unique per call site, keeps PTX labels distinct */
} EpiTileCtx;

/* Appends the epilogue's own kernel parameters (output pointers, bias/residual inputs, scalars)
 * to an .entry parameter list. Prints ",\n    .param ..." for each; prints nothing if none. */
void lat_epi_emit_param_decls(FILE *f, const EpilogueSpec *spec);

/* Declares the registers the epilogue uses and loads its parameters. Emit once, at kernel entry. */
void lat_epi_emit_prologue(FILE *f, const EpilogueSpec *spec);

/* Emits the epilogue for one filled tile. The caller must bar.sync before this, and must not
 * overwrite the tile until after it. */
void lat_epi_emit_tile(FILE *f, const EpilogueSpec *spec, const EpiTileCtx *ctx);

/* A non-linear epilogue cannot run on split-K partial sums: the GEMM must not split K (or must
 * reduce the partials before the epilogue) when this returns false. */
bool lat_epi_is_linear(const EpilogueSpec *spec);

/* Number of extra kernel arguments lat_epi_emit_param_decls adds, for the host launch wrapper. */
int lat_epi_param_count(const EpilogueSpec *spec);

#endif
