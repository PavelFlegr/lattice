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
 * reduce the partials before the epilogue) when this returns false. True only when every output is
 * an accumulating f32 store (red.global.add) of a value linear in x (x scaled by factors without x,
 * sums of such terms); see ptx_epilogue.c. */
bool lat_epi_is_linear(const EpilogueSpec *spec);

/* Number of extra kernel arguments lat_epi_emit_param_decls adds, for the host launch wrapper. */
int lat_epi_param_count(const EpilogueSpec *spec);

/* ===================================================================================== *
 * Everything below extends the interface above; the functions above keep their meaning.  *
 * ===================================================================================== */

/* Tile requirements for lat_epi_emit_tile (checked; a violation emits invalid PTX that names the
 * problem, so ptxas fails loudly instead of the kernel storing garbage):
 *   - tile_cols is 16, 32, 64 or a multiple of 128; col0 is a multiple of 16 (NVFP4 1x16 blocks
 *     and RHT-16 groups must not straddle tiles);
 *   - nthreads is a multiple of 32 and every thread in [0, nthreads) runs the epilogue (it uses
 *     full-warp shuffles, so no lane may branch around it);
 *   - tile_smem is 16-byte aligned; row_stride_bytes a multiple of 4 (16 enables v4 loads).
 * Thread mapping: up to 32 lanes cover one tile row, 4 consecutive columns per lane, so each row
 * reduction stays inside a warp and each 16-column NVFP4 block inside a lane quad. */

/* ---- What an epilogue is made of ---------------------------------------------------- */

/* Where a spec runs. GEMM: one tile of the GEMM output per call, `x` is the accumulator, row
 * reductions become per-tile partials. ROWS: a standalone fused row kernel that sees whole rows, so
 * row reductions are final and later expressions may use them. */
typedef enum { EPI_CTX_GEMM, EPI_CTX_ROWS } EpiContext;

typedef enum { EPI_DT_F32, EPI_DT_BF16, EPI_DT_U32, EPI_DT_I32 } EpiDtype;

typedef enum {
    EPI_IN_SCALAR, /* kernel scalar: f32 (usable in expressions) or u32 (seeds, flags) */
    EPI_IN_COLVEC, /* [N] vector indexed by column: bias, per-channel scale, RMSNorm weight */
    EPI_IN_ROWVEC, /* [M] vector indexed by row (i32 rowvecs are column indices for `pick`) */
    EPI_IN_MATRIX, /* [M x N] row-major, same shape as the output: residual, fused-row inputs */
} EpiInputKind;

typedef enum {
    EPI_OP_ADD, EPI_OP_SUB, EPI_OP_MUL,
    EPI_OP_DIV,      /* div.rn (IEEE) */
    EPI_OP_DIV_FAST, /* div.approx, as lat_adamw_update_f32 */
    EPI_OP_MAX, EPI_OP_MIN,
    EPI_OP_FMA,      /* fma.rn a*b+c, one rounding */
    EPI_OP_NEG, EPI_OP_ABS,
    EPI_OP_SQRT,     /* sqrt.approx */
    EPI_OP_RSQRT,    /* rsqrt.approx.ftz */
    EPI_OP_RCP,      /* rcp.approx.ftz */
    EPI_OP_EXP,      /* ex2.approx.ftz(x * log2 e) */
    EPI_OP_LOG,      /* lg2.approx.ftz(x) * ln 2 */
    EPI_OP_TANH,     /* 1 - 2 / (e^2x + 1), ~1e-7 absolute error */
    EPI_OP_TANH_APPROX, /* tanh.approx (MUFU, 2^-11 relative error) */
    EPI_OP_BF16,     /* round to the nearest bf16 and back: what a bf16 store/reload would see */
    /* select: (cmp a b) ? c : d */
    EPI_OP_SEL_LT, EPI_OP_SEL_LE, EPI_OP_SEL_GT, EPI_OP_SEL_GE, EPI_OP_SEL_EQ, EPI_OP_SEL_NE,
} EpiOp;

typedef enum {
    EPI_FMT_F32,
    EPI_FMT_BF16,
    EPI_FMT_FP8,     /* e4m3, see EpiScaleMode */
    EPI_FMT_NVFP4,   /* e2m1 pairs + one ue4m3 scale per 1x16 block (needs N % 16 == 0) */
    EPI_FMT_ROW,     /* ROWS only: one f32 per row from a row-uniform expression (e.g. rstd, loss) */
    EPI_FMT_PICK,    /* one f32 per row: the value at column idx[row] (softcap + CE target logit) */
} EpiFormat;

typedef enum {
    EPI_SCALE_FIXED,   /* compile-time scale */
    EPI_SCALE_TENSOR,  /* one f32 scale read from a pointer parameter */
    EPI_SCALE_ROWWISE, /* fp8, ROWS only: scale[row] = max(amax(row)/448, 1e-12), written out */
} EpiScaleMode;

typedef struct {
    bool accumulate;          /* out += value. f32: red.global.add (atomic, split-K safe);
                               * bf16: read-modify-write, one writer per element */
    EpiScaleMode scale_mode;  /* fp8 and nvfp4 */
    float fixed_scale;        /* fp8 FIXED: stored = value / fixed_scale.
                               * nvfp4 FIXED: the d_scale (= 6 * S_tensor) of the hand-written
                               * kernels, e.g. 0.375 (RMSNorm) or 0.75 (ReLU^2); also written to the
                               * _scale pointer (when non-null) for the consuming GEMM */
    int amax_node;            /* fp8 ROWWISE: row absmax taken over this node instead of the value
                               * (-1 = the value); lets a bf16-rounded value use the unrounded amax */
    bool rht16;               /* nvfp4: random Hadamard transform over each 16-block, always */
    int rht_flag_input;       /* nvfp4: u32 scalar input, RHT-16 when nonzero (-1 = none) */
    int sr_seed_input;        /* nvfp4: u32 scalar input, SplitMix32 stochastic rounding when
                               * (seed & 0x7FFFFFFF) != 0, same stream as lat_quant_nvfp4 (-1 = RTN) */
    int index_input;          /* PICK: i32 rowvec input holding the column per row */
} EpiOutOpts;

typedef enum {
    EPI_RED_SUM,
    EPI_RED_SUMSQ,  /* fma(v, v, acc) */
    EPI_RED_MAX,
    EPI_RED_ABSMAX,
    EPI_RED_LSE,    /* online (max, sum exp(v - max)); the row value is max + log(sum) */
} EpiReduceOp;

typedef enum { EPI_PARAM_PTR, EPI_PARAM_F32, EPI_PARAM_U32 } EpiParamType;

typedef struct {
    const char *name;     /* PTX parameter name (epi_<clause name>[_q|_s|_scale]) */
    EpiParamType type;
    const char *role;     /* short human description for wrappers and docs */
} EpiParamInfo;

/* ---- C builder API ---------------------------------------------------------------------- *
 * Builders return a node / input / output index >= 0, or -1 after recording an error (the first
 * error is kept, see lat_epi_error). Operands must already exist, so node order is topological. */
EpilogueSpec *lat_epi_new(EpiContext ctx);
void lat_epi_free(EpilogueSpec *spec);
const char *lat_epi_error(const EpilogueSpec *spec); /* NULL if none */
EpiContext lat_epi_context(const EpilogueSpec *spec);

int lat_epi_acc(EpilogueSpec *spec);                 /* GEMM: the accumulator element x */
int lat_epi_const(EpilogueSpec *spec, float value);
int lat_epi_ncols(EpilogueSpec *spec);               /* (float)N, the row length */
int lat_epi_col(EpilogueSpec *spec);                 /* (float) column index of the element */
/* Declares a kernel input. For f32 scalars, colvecs, rowvecs and matrices returns the node that
 * reads it; for u32 scalars and i32 rowvecs returns the input index (u32 scalars are not values;
 * an i32 rowvec is also readable as a float value through its node, e.g. (== col tgt)). */
int lat_epi_input(EpilogueSpec *spec, const char *name, EpiInputKind kind, EpiDtype dtype);
int lat_epi_op(EpilogueSpec *spec, EpiOp op, int a, int b, int c, int d);
/* Declares an output; opts may be NULL (f32/bf16 plain store, fp8/nvfp4 fixed defaults). */
int lat_epi_out(EpilogueSpec *spec, const char *name, EpiFormat fmt, int node, const EpiOutOpts *opts);
void lat_epi_out_opts_init(EpiOutOpts *opts); /* defaults: plain, FIXED 1.0 / d_scale 0.375, no RHT/SR */
/* Row reduction of `node`. ROWS: returns a node holding the reduced row value, usable by later
 * expressions. GEMM: writes per-tile partials (see below) and returns the reduction index. */
int lat_epi_rowreduce(EpilogueSpec *spec, const char *name, EpiReduceOp op, int node);

/* Parses the S-expression form (the text inside (epilogue ...) or (fused_rows name ...), as a
 * sequence of clauses). On error returns NULL, writes a message to err, and sets *err_line to the
 * 0-based line within `src` (callers add the line where the text starts). */
EpilogueSpec *lat_epi_parse(const char *src, EpiContext ctx, char *err, size_t err_len, int *err_line);

/* ---- Facts for host wrappers ---------------------------------------------------------- */
EpiParamInfo lat_epi_param(const EpilogueSpec *spec, int index);
/* N must be a multiple of this (16 with an NVFP4 output, else 1); wrappers must check it. */
int lat_epi_col_multiple(const EpilogueSpec *spec);
int lat_epi_reduce_count(const EpilogueSpec *spec);
/* GEMM row reduction r writes partial[row * n_col_tiles + col0 / tile_cols] (f32), with
 * n_col_tiles = ceil(N / tile_cols); LSE writes (max, sumexp) float pairs, so 2 floats per slot.
 * Finish with the combine kernels (gpu_epi_combine_{sum,max,lse}). */
int lat_epi_reduce_floats_per_slot(const EpilogueSpec *spec, int r);
EpiReduceOp lat_epi_reduce_op(const EpilogueSpec *spec, int r);

/* ---- Standalone fused row kernels (EPI_CTX_ROWS) --------------------------------------- *
 * One CTA of 256 threads per row; passes over the row in 1024-column chunks, one pass per level
 * of row-reduction dependency; values a later pass needs are staged in dynamic shared memory
 * (4 * N bytes each). Kernel parameters: lat_epi_param(...) in order, then .u32 rows, .u32 cols. */
bool lat_epi_emit_rows_module(const EpilogueSpec *spec, const char *entry, char **out_ptx, size_t *out_len);
/* Dynamic shared memory the row kernel needs for N columns. */
size_t lat_epi_rows_smem_bytes(const EpilogueSpec *spec, unsigned ncols);
/* C source of the host launcher for the generated runtime:
 *   void <entry>(<one 64-bit argument per lat_epi_param>, int64_t rows, int64_t cols)
 * f32 scalars arrive as their IEEE bits in the low 32 bits (Lattice passes floats as bits).
 * It validates shapes and fails with a message instead of dropping tails. */
void lat_epi_emit_rows_launcher(FILE *f, const EpilogueSpec *spec, const char *entry, const char *ptx_symbol);

/* Pieces of a C launcher for any kernel carrying an epilogue. Its 64-bit arguments a0..a<n-1> (in
 * lat_epi_param order) become v0..v<n-1> of the kernel's parameter types; the checks reject null
 * inputs, a missing tensor/rowwise scale pointer, and N (C variable `ncols_var`) that is not a
 * multiple of 16 when there is an nvfp4 output. They call the runtime's lat_cu_bad_args. */
void lat_epi_emit_launcher_checks(FILE *f, const EpilogueSpec *spec, const char *entry, const char *ncols_var);
void lat_epi_emit_launcher_unpack(FILE *f, const EpilogueSpec *spec);

/* PTX module with the row-reduction combine kernels for GEMM partials:
 *   lat_epi_combine_{sum,max,lse}(.u64 out[M], .u64 partials, .u32 rows, .u32 n_col_tiles)
 * (sum also finishes sumsq/absmax partials: use max for absmax). LSE outputs max + log(sumexp). */
bool lat_epi_emit_combine_module(char **out_ptx, size_t *out_len);

#endif
