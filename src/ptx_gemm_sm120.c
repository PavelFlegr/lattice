/* PTX generator and host launcher for the sm_120a FP8 / NVFP4 GEMMs (see ptx_gemm_sm120.h).
 *
 * Pipeline, per CTA (128x128 output tile, 288 threads):
 *   warp 8 (producer)     for each K tile: wait empty[s] -> arrive.expect_tx full[s] -> TMA A and B
 *                         tiles into stage s (NVFP4: plus cp.async of the ue4m3 scale bytes, which
 *                         arrive on full[s] when they land)
 *   warps 0-7 (consumers) for each K tile: wait full[s] -> ldmatrix + mma.sync over the stage ->
 *                         arrive empty[s]
 * then the consumers scale the accumulators and either store them straight from the fragments or,
 * with an EpilogueSpec, stage them in shared memory and hand the tile to ptx_epilogue.c.
 *
 * Shared-memory layout (dynamic, base rounded up to 1024 B as the TMA swizzle patterns require):
 *   stage s at s * stage_bytes: [A tile bm x row_bytes][B tile bn x row_bytes][SA bm x 8][SB bn x 8]
 *   then full[stages] and empty[stages] mbarriers (8 B each).
 * The A/B tiles are written by TMA with the 128B (FP8) or 64B (NVFP4) swizzle: 16-byte chunk c of
 * tile row r lands at chunk c ^ (r & 7) (128B rows) or c ^ ((r >> 1) & 3) (64B rows), which keeps
 * the eight row addresses of every ldmatrix phase in distinct bank groups. */
#define _GNU_SOURCE /* open_memstream */
#include "ptx_gemm_sm120.h"

#include <stdint.h>
#include <stdlib.h>

typedef struct {
    LatSm120GemmKind kind;
    int bm, bn;            /* CTA tile: rows of A and rows of B (= columns of C) */
    int row_bytes;         /* bytes of K per tile row and stage; also the TMA box inner extent */
    int k_per_stage;       /* K elements per stage */
    int ksteps;            /* mma k-steps per stage; each consumes 32 bytes of every tile row */
    int stages;
    int warps_n;           /* consumer warps along N (the rest go along M) */
    int consumer_warps, consumer_threads, threads;
    int warp_rows, warp_cols;
    int mt, nt;            /* m16 / n8 mma tiles per consumer warp */
    int swizzle_xor_mask;  /* smem offset o is swizzled as o ^ ((o >> 3) & mask) */
    int tma_swizzle;       /* CUtensorMapSwizzle: 2 = 64B, 3 = 128B */
    int scale_row_bytes;   /* NVFP4: ue4m3 scale bytes per tile row and stage (0 for FP8) */
    int a_bytes, b_bytes, sa_bytes, sb_bytes, stage_bytes;
    int bar_offset;        /* mbarriers, after the stages */
    int smem_bytes;        /* dynamic shared memory to request, including 1024 B alignment slack */
    int full_arrivals;     /* arrivals that complete a full barrier phase */
    int epi_row_stride;    /* staged epilogue tile: f32 row stride, padded against bank conflicts */
} GemmGeom;

/* `staged`: the kernel has an epilogue, which stages the f32 tile in the same shared memory */
static GemmGeom gemm_geom(LatSm120GemmKind kind, bool staged) {
    GemmGeom g = {0};
    g.kind = kind;
    g.bm = 128;
    g.bn = 128;
    g.warps_n = 2;
    g.consumer_warps = 8;
    g.consumer_threads = g.consumer_warps * 32;
    g.threads = g.consumer_threads + 32;
    g.warp_rows = g.bm / (g.consumer_warps / g.warps_n);
    g.warp_cols = g.bn / g.warps_n;
    g.mt = g.warp_rows / 16;
    g.nt = g.warp_cols / 8;
    if (kind == LAT_SM120_GEMM_FP8) {
        /* 128 e4m3 per row = 128 B rows, the widest the 128B swizzle allows. 32 KB stages: three fit
         * the 99 KB a CTA may use on sm_120. */
        g.row_bytes = 128;
        g.k_per_stage = 128;
        g.stages = 3;
        g.swizzle_xor_mask = 0x70;
        g.tma_swizzle = 3;
        g.scale_row_bytes = 0;
    } else {
        /* 128 e2m1 per row = 64 B rows, hence the 64B swizzle (256 elements for 128 B rows would make
         * a stage 36 KB and leave room for only two stages). Three stages beat four or five by ~25%
         * at large K: the smaller carve-out leaves more L1 for the scale bytes, whose copies the
         * producer waits on every stage (see emit_producer_scale_copies). */
        g.row_bytes = 64;
        g.k_per_stage = 128;
        g.stages = 3;
        g.swizzle_xor_mask = 0x30;
        g.tma_swizzle = 2;
        g.scale_row_bytes = 8;
    }
    g.ksteps = g.row_bytes / 32;
    g.a_bytes = g.bm * g.row_bytes;
    g.b_bytes = g.bn * g.row_bytes;
    g.sa_bytes = g.bm * g.scale_row_bytes;
    g.sb_bytes = g.bn * g.scale_row_bytes;
    g.stage_bytes = g.a_bytes + g.b_bytes + g.sa_bytes + g.sb_bytes;
    /* The staged tile reuses the ring (idle once the main loop ends); the barriers go after both */
    g.epi_row_stride = (g.bn + 4) * 4;
    g.bar_offset = g.stages * g.stage_bytes;
    if (staged && g.bm * g.epi_row_stride > g.bar_offset) g.bar_offset = g.bm * g.epi_row_stride;
    g.smem_bytes = g.bar_offset + 2 * g.stages * 8 + 1024;
    /* The producer's arrive.expect_tx, plus (NVFP4) one arrival per lane once its scale copies landed */
    g.full_arrivals = 1 + (g.scale_row_bytes ? 32 : 0);
    return g;
}

/* Scale-copy jobs per producer lane and stage: (bm + bn) rows of 8 scale bytes, moved as 4-byte
 * words (K only has to be a multiple of 64, so a row's 8 bytes may be half past the end of K). */
static int scale_words_per_lane(const GemmGeom *g) {
    return (g->bm + g->bn) * (g->scale_row_bytes / 4) / 32;
}

/* ---------------------------------------------------------------- kernel: entry and setup */

static void emit_entry_header(FILE *f, const LatSm120Gemm *gemm, const GemmGeom *g) {
    fprintf(f,
        "// Generated by Lattice: sm_120a %s GEMM (TMA + mbarrier ring + warp-specialized mma.sync)\n"
        ".version 8.7\n"
        ".target sm_120a\n"
        ".address_size 64\n"
        ".extern .shared .align 1024 .b8 lat_gemm_smem[];\n\n"
        ".visible .entry %s(\n"
        "    .param .align 64 .b8 p_tmap_a[128],\n"
        "    .param .align 64 .b8 p_tmap_b[128],\n"
        "    .param .u64 p_c,\n"
        "    .param .u64 p_scale_a,\n"
        "    .param .u64 p_scale_b,\n",
        g->kind == LAT_SM120_GEMM_FP8 ? "FP8 e4m3" : "NVFP4", gemm->name);
    if (g->kind == LAT_SM120_GEMM_NVFP4) {
        fputs("    .param .u64 p_tensor_scale_a,\n    .param .u64 p_tensor_scale_b,\n", f);
    }
    fputs("    .param .u32 p_m,\n    .param .u32 p_n,\n    .param .u32 p_k,\n    .param .u32 p_flags", f);
    if (gemm->epilogue) lat_epi_emit_param_decls(f, gemm->epilogue);
    fprintf(f, "\n)\n.reqntid %d, 1, 1\n{\n", g->threads);

    int frags_a = g->mt * 4, frags_b = g->nt * 2, accs = g->mt * g->nt * 4;
    fprintf(f,
        "    .reg .pred %%p<8>;\n"
        "    .reg .b32  %%r<16>;\n"
        "    .reg .b64  %%rd<8>;\n"
        "    .reg .b32  %%thread, %%warp, %%lane, %%gid, %%tid4, %%m, %%n, %%k, %%flags;\n"
        "    .reg .b32  %%smem, %%bars, %%full, %%empty, %%stage, %%phase, %%iter;\n"
        "    .reg .b32  %%kt_begin, %%kt_count, %%tile_m0, %%tile_n0, %%warp_row0, %%warp_col0;\n"
        "    .reg .b32  %%unit, %%units, %%splits, %%k_tiles, %%tiles_m, %%tiles_n;\n"
        "    .reg .b64  %%c_ptr, %%scale_a, %%scale_b, %%tmap_a, %%tmap_b;\n"
        "    .reg .b32  %%a_off<%d>, %%b_off<%d>;\n"
        "    .reg .b32  %%fa<%d>, %%fb<%d>;\n"
        "    .reg .f32  %%acc<%d>;\n",
        g->ksteps, g->ksteps, frags_a, frags_b, accs);
    if (g->kind == LAT_SM120_GEMM_NVFP4) {
        fprintf(f,
            "    .reg .b64  %%tensor_scale_a, %%tensor_scale_b;\n"
            "    .reg .b32  %%sa_off, %%sb_off, %%sfa<%d>, %%sfb<%d>;\n",
            g->mt, g->nt / 4);
    }
}

static void emit_setup(FILE *f, const LatSm120Gemm *gemm, const GemmGeom *g) {
    fputs(
        "    mov.u32 %thread, %tid.x;\n"
        "    shr.u32 %warp, %thread, 5;\n"
        "    and.b32 %lane, %thread, 31;\n"
        "    ld.param.u64 %c_ptr, [p_c];\n"
        "    ld.param.u64 %scale_a, [p_scale_a];\n"
        "    ld.param.u64 %scale_b, [p_scale_b];\n"
        "    ld.param.u32 %m, [p_m];\n"
        "    ld.param.u32 %n, [p_n];\n"
        "    ld.param.u32 %k, [p_k];\n"
        "    ld.param.u32 %flags, [p_flags];\n"
        /* TMA takes the tensor map by generic address; the maps live in the kernel's param space */
        "    mov.u64 %tmap_a, p_tmap_a;\n"
        "    cvta.param.u64 %tmap_a, %tmap_a;\n"
        "    mov.u64 %tmap_b, p_tmap_b;\n"
        "    cvta.param.u64 %tmap_b, %tmap_b;\n",
        f);
    if (g->kind == LAT_SM120_GEMM_NVFP4) {
        fputs("    ld.param.u64 %tensor_scale_a, [p_tensor_scale_a];\n"
              "    ld.param.u64 %tensor_scale_b, [p_tensor_scale_b];\n", f);
    }
    if (gemm->epilogue) lat_epi_emit_prologue(f, gemm->epilogue);

    /* Dynamic shared memory is only guaranteed 16-byte aligned; the swizzle needs 1024 */
    fprintf(f,
        "    mov.u64 %%rd0, lat_gemm_smem;\n"
        "    cvt.u32.u64 %%smem, %%rd0;\n"
        "    add.u32 %%smem, %%smem, 1023;\n"
        "    and.b32 %%smem, %%smem, 0xFFFFFC00;\n"
        "    add.u32 %%bars, %%smem, %d;\n"
        "    setp.ne.u32 %%p0, %%thread, 0;\n"
        "    @%%p0 bra L_INIT_DONE;\n",
        g->bar_offset);
    for (int s = 0; s < g->stages; s++) {
        fprintf(f, "    mbarrier.init.shared::cta.b64 [%%bars+%d], %d;\n", s * 8, g->full_arrivals);
        fprintf(f, "    mbarrier.init.shared::cta.b64 [%%bars+%d], %d;\n", (g->stages + s) * 8, g->consumer_threads);
    }
    fputs(
        /* Make the initialised barriers visible to the async proxy (TMA complete_tx) */
        "    fence.mbarrier_init.release.cluster;\n"
        "L_INIT_DONE:\n"
        "    bar.sync 0;\n",
        f);

    /* Work units: every (output tile, K split) pair; the CTAs (about one per SM) take units
     * ctaid.x, ctaid.x + nctaid.x, ... so the producer streams the next unit's tiles while the
     * consumers are still in the previous unit's epilogue. */
    fprintf(f,
        "    add.u32 %%tiles_m, %%m, %d;\n"
        "    div.u32 %%tiles_m, %%tiles_m, %d;\n"
        "    add.u32 %%tiles_n, %%n, %d;\n"
        "    div.u32 %%tiles_n, %%tiles_n, %d;\n"
        "    add.u32 %%k_tiles, %%k, %d;\n"
        "    shr.u32 %%k_tiles, %%k_tiles, %d;\n"
        "    shr.u32 %%splits, %%flags, %d;\n"
        "    and.b32 %%splits, %%splits, 255;\n"
        "    max.u32 %%splits, %%splits, 1;\n"
        "    mul.lo.u32 %%units, %%tiles_m, %%tiles_n;\n"
        "    mul.lo.u32 %%units, %%units, %%splits;\n"
        "    setp.eq.u32 %%p0, %%warp, %d;\n"
        "    @%%p0 bra L_PRODUCER;\n",
        g->bm - 1, g->bm, g->bn - 1, g->bn, g->k_per_stage - 1, __builtin_ctz((unsigned)g->k_per_stage),
        LAT_SM120_GEMM_SPLIT_SHIFT, g->consumer_warps);
}

/* %unit -> %tile_m0, %tile_n0 (first output row/column) and the K tiles [%kt_begin, + %kt_count).
 * Tiles go in groups of 8 M-tiles so the units in flight together share B tiles in L2 (the raster
 * of the cp.async GEMMs); a split takes a contiguous share of the K tiles, the first
 * k_tiles % splits one extra. The host never makes more splits than K tiles. */
static void emit_unit_decode(FILE *f, const GemmGeom *g) {
    fprintf(f,
        "    div.u32 %%r4, %%unit, %%splits;\n"        /* linear tile */
        "    rem.u32 %%r10, %%unit, %%splits;\n"       /* split */
        "    shl.b32 %%r5, %%tiles_n, 3;\n"            /* tiles per group of 8 M-tiles */
        "    div.u32 %%r6, %%r4, %%r5;\n"
        "    shl.b32 %%r6, %%r6, 3;\n"                 /* first M-tile of the group */
        "    sub.u32 %%r7, %%tiles_m, %%r6;\n"
        "    min.u32 %%r7, %%r7, 8;\n"                 /* M-tiles in this group */
        "    rem.u32 %%r8, %%r4, %%r5;\n"
        "    rem.u32 %%r9, %%r8, %%r7;\n"
        "    add.u32 %%r9, %%r9, %%r6;\n"
        "    div.u32 %%r8, %%r8, %%r7;\n"
        "    mul.lo.u32 %%tile_m0, %%r9, %d;\n"
        "    mul.lo.u32 %%tile_n0, %%r8, %d;\n"
        "    div.u32 %%r3, %%k_tiles, %%splits;\n"
        "    rem.u32 %%r4, %%k_tiles, %%splits;\n"
        "    mul.lo.u32 %%kt_begin, %%r10, %%r3;\n"
        "    min.u32 %%r5, %%r10, %%r4;\n"
        "    add.u32 %%kt_begin, %%kt_begin, %%r5;\n"
        "    setp.lt.u32 %%p0, %%r10, %%r4;\n"
        "    selp.u32 %%r5, 1, 0, %%p0;\n"
        "    add.u32 %%kt_count, %%r3, %%r5;\n",
        g->bm, g->bn);
}

/* Advance (stage, phase) around the ring: the phase bit flips each time the ring wraps */
static void emit_ring_advance(FILE *f, const GemmGeom *g) {
    fprintf(f,
        "    add.u32 %%iter, %%iter, 1;\n"
        "    add.u32 %%stage, %%stage, 1;\n"
        "    setp.eq.u32 %%p0, %%stage, %d;\n"
        "    @%%p0 mov.u32 %%stage, 0;\n"
        "    @%%p0 xor.b32 %%phase, %%phase, 1;\n",
        g->stages);
}

/* ---------------------------------------------------------------- kernel: producer warp */

/* NVFP4 scale bytes for one stage. Each tile row has scale_row_bytes = k_per_stage / 16 bytes,
 * moved as 4-byte words (one word = 64 K elements; K only has to be a multiple of 64, so the last
 * tile may end mid-row). Lane L copies word L % W of tile rows L / W + (32 / W) j, A rows first,
 * then B rows (W = words per row). Rows past M/N and words past K are zero-filled (src-size 0) so
 * the mma never sees stale scales. Expects %r5 = stage base, %r6 = K tile index. */
static void emit_producer_scale_copies(FILE *f, const GemmGeom *g) {
    int words_per_row = g->scale_row_bytes / 4;
    int rows_per_job = 32 / words_per_row;
    int jobs_a = g->bm / rows_per_job, jobs = scale_words_per_lane(g);
    fprintf(f,
        "    mul.lo.u32 %%r8, %%r6, %d;\n"             /* first K element of the tile */
        "    rem.u32 %%r9, %%lane, %d;\n"              /* word within the row */
        "    shl.b32 %%r10, %%r9, 6;\n"
        "    add.u32 %%r8, %%r8, %%r10;\n"             /* first K element of this lane's word */
        "    setp.lt.u32 %%p3, %%r8, %%k;\n"           /* word inside K */
        "    shl.b32 %%r9, %%r9, 2;\n"
        "    mul.lo.u32 %%r10, %%r6, %d;\n"
        "    add.u32 %%r10, %%r10, %%r9;\n"            /* byte offset of the word in a global scale row */
        "    div.u32 %%r11, %%lane, %d;\n"             /* tile row for j = 0 */
        "    mul.lo.u32 %%r12, %%r11, %d;\n"
        "    add.u32 %%r12, %%r12, %%r9;\n"            /* smem offset of the word for j = 0 */
        "    shr.u32 %%r13, %%k, 4;\n",                /* global scale row stride in bytes */
        g->k_per_stage, words_per_row, g->scale_row_bytes, words_per_row, g->scale_row_bytes);
    for (int j = 0; j < jobs; j++) {
        bool is_a = j < jobs_a;
        int row_in_tile = (is_a ? j : j - jobs_a) * rows_per_job;
        int smem_off = g->a_bytes + g->b_bytes + (is_a ? 0 : g->sa_bytes) + row_in_tile * g->scale_row_bytes;
        fprintf(f,
            "    add.u32 %%r14, %%r11, %d;\n"
            "    add.u32 %%r14, %%r14, %s;\n"           /* global row */
            "    setp.lt.u32 %%p4, %%r14, %s;\n"
            "    and.pred %%p4, %%p4, %%p3;\n"
            "    selp.u32 %%r15, 4, 0, %%p4;\n"
            "    mul.wide.u32 %%rd1, %%r14, %%r13;\n"
            "    cvt.u64.u32 %%rd2, %%r10;\n"
            "    add.u64 %%rd1, %%rd1, %%rd2;\n"
            "    add.u64 %%rd1, %%rd1, %s;\n"
            "    selp.b64 %%rd1, %%rd1, %s, %%p4;\n"    /* never form an address past the array */
            "    add.u32 %%r14, %%r5, %%r12;\n"
            "    cp.async.ca.shared.global [%%r14+%d], [%%rd1], 4, %%r15;\n",
            row_in_tile, is_a ? "%tile_m0" : "%tile_n0", is_a ? "%m" : "%n",
            is_a ? "%scale_a" : "%scale_b", is_a ? "%scale_a" : "%scale_b", smem_off);
    }
    /* Each lane arrives on full[s] once its copies have landed. The producer waits for them before
     * moving on: letting the scale copies of consecutive stages overlap (an asynchronous
     * cp.async.mbarrier.arrive.noinc, or arriving one stage late after cp.async.wait_group 1) gave
     * intermittently wrong scales on sm_120 once each CTA ran many K tiles, while every variant
     * that drained the copies first was exact. The TMA loads already issued for this stage keep
     * the tensor cores fed during the wait; measured cost is within noise. */
    fputs("    cp.async.wait_all;\n"
          "    mbarrier.arrive.shared::cta.b64 _, [%full];\n", f);
}

static void emit_producer(FILE *f, const LatSm120Gemm *gemm, const GemmGeom *g) {
    int tx_bytes = g->a_bytes + g->b_bytes;
    fputs("L_PRODUCER:\n"
          "    setp.eq.u32 %p2, %lane, 0;\n"
          "    mov.u32 %stage, 0;\n"
          "    mov.u32 %phase, 0;\n"
          "    mov.u32 %unit, %ctaid.x;\n"
          "L_PRODUCER_UNIT:\n"
          "    setp.ge.u32 %p0, %unit, %units;\n"
          "    @%p0 bra L_PRODUCER_EXIT;\n", f);
    emit_unit_decode(f, g);
    fputs("    mov.u32 %iter, 0;\n"
          "L_PRODUCER_LOOP:\n"
          "    setp.ge.u32 %p0, %iter, %kt_count;\n"
          "    @%p0 bra L_PRODUCER_DONE;\n", f);
    fprintf(f,
        "    mad.lo.u32 %%full, %%stage, 8, %%bars;\n"
        "    add.u32 %%empty, %%full, %d;\n"
        /* Fresh barriers are in phase 0, so waiting for parity 1 passes until the consumers have
         * released the slot once: the first lap fills every stage without waiting. */
        "    xor.b32 %%r7, %%phase, 1;\n"
        "L_PRODUCER_WAIT:\n"
        "    mbarrier.try_wait.parity.shared::cta.b64 %%p1, [%%empty], %%r7;\n"
        "    @!%%p1 bra L_PRODUCER_WAIT;\n"
        "    mad.lo.u32 %%r5, %%stage, %d, %%smem;\n"   /* stage base = A tile */
        "    add.u32 %%r6, %%kt_begin, %%iter;\n"       /* K tile index */
        "    mul.lo.u32 %%r4, %%r6, %d;\n"              /* its first byte within a row */
        "    @%%p2 mbarrier.arrive.expect_tx.shared::cta.b64 _, [%%full], %d;\n"
        "    @%%p2 cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
        " [%%r5], [%%tmap_a, {%%r4, %%tile_m0}], [%%full];\n"
        "    add.u32 %%r3, %%r5, %d;\n"
        "    @%%p2 cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
        " [%%r3], [%%tmap_b, {%%r4, %%tile_n0}], [%%full];\n",
        g->stages * 8, g->stage_bytes, g->row_bytes, tx_bytes, g->a_bytes);
    if (g->kind == LAT_SM120_GEMM_NVFP4) emit_producer_scale_copies(f, g);
    emit_ring_advance(f, g);
    fputs("    bra L_PRODUCER_LOOP;\n"
          "L_PRODUCER_DONE:\n", f);
    /* With a staged epilogue the producer warp joins the consumers for the tile stores (and so
     * only refills the ring once the staged tile is no longer needed) */
    if (gemm->epilogue) fputs("    bra L_EPILOGUE_STAGED;\n", f);
    fputs("L_PRODUCER_NEXT:\n"
          "    mov.u32 %r0, %nctaid.x;\n"
          "    add.u32 %unit, %unit, %r0;\n"
          "    bra L_PRODUCER_UNIT;\n"
          "L_PRODUCER_EXIT:\n"
          "    ret;\n", f);
}

/* ---------------------------------------------------------------- kernel: consumer warps */

/* %dst = swizzled tile offset of 16-byte chunk %chunk (register) of tile row %row (register) */
static void emit_swizzled_offset(FILE *f, const GemmGeom *g, const char *dst, const char *row, const char *chunk) {
    fprintf(f,
        "    mul.lo.u32 %s, %s, %d;\n"
        "    shl.b32 %%r15, %s, 4;\n"
        "    add.u32 %s, %s, %%r15;\n"
        "    shr.u32 %%r15, %s, 3;\n"
        "    and.b32 %%r15, %%r15, %d;\n"
        "    xor.b32 %s, %s, %%r15;\n",
        dst, row, g->row_bytes, chunk, dst, dst, dst, g->swizzle_xor_mask, dst, dst);
}

static void emit_scale_factors(FILE *f, const GemmGeom *g);

static void emit_consumer_setup(FILE *f, const GemmGeom *g) {
    fprintf(f,
        "    shr.u32 %%gid, %%lane, 2;\n"
        "    and.b32 %%tid4, %%lane, 3;\n"
        "    div.u32 %%r0, %%warp, %d;\n"
        "    mul.lo.u32 %%warp_row0, %%r0, %d;\n"
        "    rem.u32 %%r0, %%warp, %d;\n"
        "    mul.lo.u32 %%warp_col0, %%r0, %d;\n",
        g->warps_n, g->warp_rows, g->warps_n, g->warp_cols);
    /* ldmatrix.x4 lane addresses. A (16 rows x 32 B per k-step): matrices are (rows 0-7, bytes 0-15),
     * (rows 8-15, bytes 0-15), (rows 0-7, bytes 16-31), (rows 8-15, bytes 16-31) = a0..a3 of
     * m16n8k32 / m16n8k64. B (two n8 tiles): (n 0-7, bytes 0-15), (n 0-7, bytes 16-31), (n 8-15, ..)
     * = b0, b1 of the first tile, then of the second. Lane L addresses row L & 7 of matrix L >> 3. */
    fputs("    and.b32 %r1, %lane, 15;\n"
          "    add.u32 %r1, %r1, %warp_row0;\n"   /* A row */
          "    shr.u32 %r2, %lane, 4;\n"          /* A chunk within the k-step */
          "    shr.u32 %r3, %lane, 3;\n"
          "    and.b32 %r4, %lane, 7;\n"
          "    shr.u32 %r5, %r3, 1;\n"
          "    shl.b32 %r5, %r5, 3;\n"
          "    add.u32 %r4, %r4, %r5;\n"
          "    add.u32 %r4, %r4, %warp_col0;\n"   /* B row */
          "    and.b32 %r5, %r3, 1;\n", f);       /* B chunk within the k-step */
    for (int ks = 0; ks < g->ksteps; ks++) {
        char dst[32];
        fprintf(f, "    add.u32 %%r6, %%r2, %d;\n", ks * 2);
        snprintf(dst, sizeof(dst), "%%a_off%d", ks);
        emit_swizzled_offset(f, g, dst, "%r1", "%r6");
        fprintf(f, "    add.u32 %%r6, %%r5, %d;\n", ks * 2);
        snprintf(dst, sizeof(dst), "%%b_off%d", ks);
        emit_swizzled_offset(f, g, dst, "%r4", "%r6");
    }
    if (g->kind == LAT_SM120_GEMM_NVFP4) {
        /* Scale operands of mma ...block_scale.scale_vec::4X: lane L holds the 4 ue4m3 scales (one
         * per 16 K) of A row gid + 8 (L & 1) (read with thread selector 0), and of B row
         * 8 (L & 3) + gid, i.e. column gid of n8 tile (L & 3) within each group of four tiles
         * (read with thread selector = tile index & 3). */
        fprintf(f,
            "    and.b32 %%r0, %%lane, 1;\n"
            "    shl.b32 %%r0, %%r0, 3;\n"
            "    add.u32 %%r0, %%r0, %%gid;\n"
            "    add.u32 %%r0, %%r0, %%warp_row0;\n"
            "    mul.lo.u32 %%sa_off, %%r0, %d;\n"
            "    shl.b32 %%r0, %%tid4, 3;\n"
            "    add.u32 %%r0, %%r0, %%gid;\n"
            "    add.u32 %%r0, %%r0, %%warp_col0;\n"
            "    mul.lo.u32 %%sb_off, %%r0, %d;\n",
            g->scale_row_bytes, g->scale_row_bytes);
    }
}

/* Per unit: output coordinates of the thread's first accumulator and the dequantisation factors
 * (loaded before the main loop so their latency hides behind it), and zeroed accumulators */
static void emit_consumer_unit_start(FILE *f, const GemmGeom *g) {
    fputs("    add.u32 %row0, %tile_m0, %warp_row0;\n"
          "    add.u32 %row0, %row0, %gid;\n"
          "    add.u32 %col0, %tile_n0, %warp_col0;\n"
          "    shl.b32 %r0, %tid4, 1;\n"
          "    add.u32 %col0, %col0, %r0;\n", f);
    emit_scale_factors(f, g);
    for (int i = 0; i < g->mt * g->nt * 4; i++) fprintf(f, "    mov.f32 %%acc%d, 0f00000000;\n", i);
}

static void emit_consumer_kstep(FILE *f, const GemmGeom *g, int ks) {
    fprintf(f, "    add.u32 %%r1, %%r0, %%a_off%d;\n", ks);
    for (int tm = 0; tm < g->mt; tm++) {
        fprintf(f, "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%fa%d, %%fa%d, %%fa%d, %%fa%d}, [%%r1+%d];\n",
                tm * 4, tm * 4 + 1, tm * 4 + 2, tm * 4 + 3, tm * 16 * g->row_bytes);
    }
    fprintf(f, "    add.u32 %%r2, %%r0, %%b_off%d;\n", ks);
    for (int pair = 0; pair < g->nt / 2; pair++) {
        fprintf(f, "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%fb%d, %%fb%d, %%fb%d, %%fb%d}, [%%r2+%d];\n",
                pair * 4, pair * 4 + 1, pair * 4 + 2, pair * 4 + 3, g->a_bytes + pair * 16 * g->row_bytes);
    }
    bool fp4 = g->kind == LAT_SM120_GEMM_NVFP4;
    if (fp4) {
        int sa_base = g->a_bytes + g->b_bytes, sb_base = sa_base + g->sa_bytes;
        fputs("    add.u32 %r3, %r0, %sa_off;\n    add.u32 %r4, %r0, %sb_off;\n", f);
        for (int tm = 0; tm < g->mt; tm++) {
            fprintf(f, "    ld.shared.b32 %%sfa%d, [%%r3+%d];\n", tm, sa_base + ks * 4 + tm * 16 * g->scale_row_bytes);
        }
        for (int grp = 0; grp < g->nt / 4; grp++) {
            fprintf(f, "    ld.shared.b32 %%sfb%d, [%%r4+%d];\n", grp, sb_base + ks * 4 + grp * 32 * g->scale_row_bytes);
        }
    }
    for (int tm = 0; tm < g->mt; tm++) {
        for (int tn = 0; tn < g->nt; tn++) {
            int d = (tm * g->nt + tn) * 4;
            if (fp4) {
                fprintf(f,
                    "    mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3"
                    " {%%acc%d, %%acc%d, %%acc%d, %%acc%d}, {%%fa%d, %%fa%d, %%fa%d, %%fa%d}, {%%fb%d, %%fb%d},"
                    " {%%acc%d, %%acc%d, %%acc%d, %%acc%d}, %%sfa%d, {0, 0}, %%sfb%d, {0, %d};\n",
                    d, d + 1, d + 2, d + 3, tm * 4, tm * 4 + 1, tm * 4 + 2, tm * 4 + 3, tn * 2, tn * 2 + 1,
                    d, d + 1, d + 2, d + 3, tm, tn / 4, tn % 4);
            } else {
                fprintf(f,
                    "    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32"
                    " {%%acc%d, %%acc%d, %%acc%d, %%acc%d}, {%%fa%d, %%fa%d, %%fa%d, %%fa%d}, {%%fb%d, %%fb%d},"
                    " {%%acc%d, %%acc%d, %%acc%d, %%acc%d};\n",
                    d, d + 1, d + 2, d + 3, tm * 4, tm * 4 + 1, tm * 4 + 2, tm * 4 + 3, tn * 2, tn * 2 + 1,
                    d, d + 1, d + 2, d + 3);
            }
        }
    }
}

static void emit_consumer_mainloop(FILE *f, const GemmGeom *g) {
    emit_consumer_setup(f, g);
    fputs("    mov.u32 %stage, 0;\n"
          "    mov.u32 %phase, 0;\n"
          "    mov.u32 %unit, %ctaid.x;\n"
          "L_CONSUMER_UNIT:\n"
          "    setp.ge.u32 %p0, %unit, %units;\n"
          "    @%p0 bra L_CONSUMER_EXIT;\n", f);
    emit_unit_decode(f, g);
    emit_consumer_unit_start(f, g);
    fputs("    mov.u32 %iter, 0;\n"
          "L_CONSUMER_LOOP:\n"
          "    setp.ge.u32 %p0, %iter, %kt_count;\n"
          "    @%p0 bra L_CONSUMER_DONE;\n"
          "    mad.lo.u32 %full, %stage, 8, %bars;\n"
          "L_CONSUMER_WAIT:\n"
          "    mbarrier.try_wait.parity.shared::cta.b64 %p1, [%full], %phase;\n"
          "    @!%p1 bra L_CONSUMER_WAIT;\n", f);
    fprintf(f, "    mad.lo.u32 %%r0, %%stage, %d, %%smem;\n", g->stage_bytes);
    for (int ks = 0; ks < g->ksteps; ks++) emit_consumer_kstep(f, g, ks);
    /* Every consumer thread arrives (the empty barrier counts all of them), so the slot is only
     * handed back once no lane can still be reading it. */
    fprintf(f,
        "    add.u32 %%empty, %%full, %d;\n"
        "    mbarrier.arrive.shared::cta.b64 _, [%%empty];\n",
        g->stages * 8);
    emit_ring_advance(f, g);
    fputs("    bra L_CONSUMER_LOOP;\n"
          "L_CONSUMER_DONE:\n", f);
}

/* ---------------------------------------------------------------- kernel: epilogues */

/* Dequantisation factors. FP8: %srow<i> = sA[row0 + 16 (i / 2) + 8 (i % 2)] for the thread's 2 mt rows,
 * %scol<j> = sB[col0 + 8 (j / 2) + j % 2] for its 2 nt columns, or sA[0] / sB[0] everywhere with the
 * per-tensor flag (out-of-range rows/columns get 0; they are never stored). NVFP4: one %alpha. */
static void emit_scale_factors(FILE *f, const GemmGeom *g) {
    if (g->kind == LAT_SM120_GEMM_NVFP4) {
        /* stA, stB are absmax / 448 = 6 * (per-tensor scale): undo the 6 of each */
        fputs("    ld.global.nc.f32 %alpha, [%tensor_scale_a];\n"
              "    ld.global.nc.f32 %fx0, [%tensor_scale_b];\n"
              "    mul.f32 %alpha, %alpha, %fx0;\n"
              "    mul.f32 %alpha, %alpha, 0f3CE38E39;\n", f);
        return;
    }
    fputs("    and.b32 %r0, %flags, 16;\n"
          "    setp.ne.u32 %p6, %r0, 0;\n", f);       /* per-tensor scales */
    for (int i = 0; i < g->mt * 2; i++) {
        fprintf(f,
            "    add.u32 %%r1, %%row0, %d;\n"
            "    setp.lt.u32 %%p0, %%r1, %%m;\n"
            "    selp.u32 %%r1, 0, %%r1, %%p6;\n"
            "    mul.wide.u32 %%rd1, %%r1, 4;\n"
            "    add.u64 %%rd1, %%scale_a, %%rd1;\n"
            "    mov.f32 %%srow%d, 0f00000000;\n"
            "    @%%p0 ld.global.nc.f32 %%srow%d, [%%rd1];\n",
            (i / 2) * 16 + (i % 2) * 8, i, i);
    }
    for (int j = 0; j < g->nt * 2; j++) {
        fprintf(f,
            "    add.u32 %%r1, %%col0, %d;\n"
            "    setp.lt.u32 %%p0, %%r1, %%n;\n"
            "    selp.u32 %%r1, 0, %%r1, %%p6;\n"
            "    mul.wide.u32 %%rd1, %%r1, 4;\n"
            "    add.u64 %%rd1, %%scale_b, %%rd1;\n"
            "    mov.f32 %%scol%d, 0f00000000;\n"
            "    @%%p0 ld.global.nc.f32 %%scol%d, [%%rd1];\n",
            (j / 2) * 8 + (j % 2), j, j);
    }
}

/* %fx0 = scaled accumulator acc<d> of row slot i (0..2mt-1) and column slot j (0..2nt-1) */
static void emit_scaled_value(FILE *f, const GemmGeom *g, const char *dst, int d, int i, int j) {
    if (g->kind == LAT_SM120_GEMM_NVFP4) {
        fprintf(f, "    mul.f32 %s, %%acc%d, %%alpha;\n", dst, d);
    } else {
        fprintf(f, "    mul.f32 %s, %%acc%d, %%srow%d;\n    mul.f32 %s, %s, %%scol%d;\n", dst, d, i, dst, dst, j);
    }
}

/* Element (row slot i, column pair tn) of this thread: accumulators d, d+1 at (row, col) and
 * (row, col + 1). Sets %p0 / %p1 = element 0 / 1 in bounds, %p2 = both in bounds and the pair is
 * vector-aligned, %rd1 = address of element 0 for element size esize. */
static void emit_pair_address(FILE *f, int row_off, int col_off, int esize) {
    fprintf(f,
        "    add.u32 %%r1, %%row0, %d;\n"
        "    add.u32 %%r2, %%col0, %d;\n"
        "    setp.lt.u32 %%p0, %%r1, %%m;\n"
        "    add.u32 %%r3, %%r2, 1;\n"
        "    setp.lt.u32 %%p1, %%r3, %%n;\n"
        "    and.pred %%p1, %%p1, %%p0;\n"
        "    setp.lt.u32 %%p3, %%r2, %%n;\n"
        "    and.pred %%p0, %%p0, %%p3;\n"
        "    and.pred %%p2, %%p1, %%p7;\n"
        "    mul.wide.u32 %%rd1, %%r1, %%n;\n"
        "    cvt.u64.u32 %%rd2, %%r2;\n"
        "    add.u64 %%rd1, %%rd1, %%rd2;\n"
        "    shl.b64 %%rd1, %%rd1, %d;\n"
        "    add.u64 %%rd1, %%c_ptr, %%rd1;\n",
        row_off, col_off, esize == 4 ? 2 : 1);
}

/* Stores straight from the mma fragments: f32 (st.v2 when the pair is aligned), f32 atomically
 * added (accumulate flag or split-K partials), or bf16 (optionally added to the old value). */
static void emit_fragment_epilogue(FILE *f, const GemmGeom *g) {
    /* %p7: (col, col + 1) pairs are 8-byte (f32) / 4-byte (bf16) aligned: N even, C aligned */
    fputs("    and.b32 %r0, %n, 1;\n"
          "    setp.eq.u32 %p7, %r0, 0;\n"
          "    and.b32 %r0, %flags, 4;\n"
          "    setp.ne.u32 %p5, %r0, 0;\n"              /* bf16 output */
          "    selp.u64 %rd3, 3, 7, %p5;\n"
          "    and.b64 %rd3, %c_ptr, %rd3;\n"
          "    setp.eq.u64 %p3, %rd3, 0;\n"
          "    and.pred %p7, %p7, %p3;\n"
          "    and.b32 %r0, %flags, 8;\n"
          "    setp.ne.u32 %p6, %r0, 0;\n"              /* accumulate */
          "    @%p5 bra L_STORE_BF16;\n"
          "    setp.gt.u32 %p3, %splits, 1;\n"
          "    or.pred %p3, %p3, %p6;\n"
          "    @%p3 bra L_STORE_F32_ADD;\n", f);
    int label_id = 0;
    for (int mode = 0; mode < 3; mode++) {
        static const char *const labels[3] = { NULL, "L_STORE_F32_ADD", "L_STORE_BF16" };
        if (labels[mode]) fprintf(f, "%s:\n", labels[mode]);
        for (int tm = 0; tm < g->mt; tm++) {
            for (int half = 0; half < 2; half++) {
                for (int tn = 0; tn < g->nt; tn++) {
                    int d = (tm * g->nt + tn) * 4 + half * 2;
                    int i = tm * 2 + half;
                    emit_pair_address(f, tm * 16 + half * 8, tn * 8, mode == 2 ? 2 : 4);
                    emit_scaled_value(f, g, "%fx0", d, i, tn * 2);
                    emit_scaled_value(f, g, "%fx1", d + 1, i, tn * 2 + 1);
                    int skip = label_id++;
                    if (mode == 0) {
                        fprintf(f, "    @%%p2 st.global.v2.f32 [%%rd1], {%%fx0, %%fx1};\n"
                                   "    @%%p2 bra L_PAIR_DONE_%d;\n"
                                   "    @%%p0 st.global.f32 [%%rd1], %%fx0;\n"
                                   "    @%%p1 st.global.f32 [%%rd1+4], %%fx1;\n"
                                   "L_PAIR_DONE_%d:\n", skip, skip);
                    } else if (mode == 1) {
                        fputs("    @%p0 red.global.add.f32 [%rd1], %fx0;\n"
                              "    @%p1 red.global.add.f32 [%rd1+4], %fx1;\n", f);
                    } else {
                        /* bf16 widens to f32 exactly by moving it into the high half */
                        fputs("    and.pred %p3, %p0, %p6;\n"
                              "    @%p3 ld.global.u16 %hx0, [%rd1];\n"
                              "    @%p3 cvt.u32.u16 %r4, %hx0;\n"
                              "    @%p3 shl.b32 %r4, %r4, 16;\n"
                              "    @%p3 mov.b32 %fx2, %r4;\n"
                              "    @%p3 add.f32 %fx0, %fx0, %fx2;\n"
                              "    and.pred %p3, %p1, %p6;\n"
                              "    @%p3 ld.global.u16 %hx0, [%rd1+2];\n"
                              "    @%p3 cvt.u32.u16 %r4, %hx0;\n"
                              "    @%p3 shl.b32 %r4, %r4, 16;\n"
                              "    @%p3 mov.b32 %fx2, %r4;\n"
                              "    @%p3 add.f32 %fx1, %fx1, %fx2;\n"
                              "    cvt.rn.bf16x2.f32 %r4, %fx1, %fx0;\n", f);
                        fprintf(f, "    @%%p2 st.global.b32 [%%rd1], %%r4;\n"
                                   "    @%%p2 bra L_PAIR_DONE_%d;\n"
                                   "    mov.b32 {%%hx0, %%hx1}, %%r4;\n"
                                   "    @%%p0 st.global.b16 [%%rd1], %%hx0;\n"
                                   "    @%%p1 st.global.b16 [%%rd1+2], %%hx1;\n"
                                   "L_PAIR_DONE_%d:\n", skip, skip);
                    }
                }
            }
        }
        fputs("    bra L_CONSUMER_NEXT;\n", f);
    }
}

/* With an EpilogueSpec: the consumers write their scaled accumulators into a bm x bn f32 tile in
 * the (now idle) pipeline shared memory, then all warps run the spec's epilogue on it. */
static void emit_staged_epilogue(FILE *f, const LatSm120Gemm *gemm, const GemmGeom *g) {
    /* Other consumer warps may still be reading the last stage with ldmatrix */
    fprintf(f,
        "    bar.sync 1, %d;\n"
        "    sub.u32 %%r1, %%row0, %%tile_m0;\n"     /* tile-local row/col of the thread's first element */
        "    mad.lo.u32 %%r0, %%r1, %d, %%smem;\n"
        "    sub.u32 %%r1, %%col0, %%tile_n0;\n"
        "    shl.b32 %%r1, %%r1, 2;\n"
        "    add.u32 %%r0, %%r0, %%r1;\n",
        g->consumer_threads, g->epi_row_stride);
    for (int tm = 0; tm < g->mt; tm++) {
        for (int half = 0; half < 2; half++) {
            for (int tn = 0; tn < g->nt; tn++) {
                int d = (tm * g->nt + tn) * 4 + half * 2;
                int off = (tm * 16 + half * 8) * g->epi_row_stride + tn * 8 * 4;
                emit_scaled_value(f, g, "%fx0", d, tm * 2 + half, tn * 2);
                emit_scaled_value(f, g, "%fx1", d + 1, tm * 2 + half, tn * 2 + 1);
                fprintf(f, "    st.shared.v2.f32 [%%r0+%d], {%%fx0, %%fx1};\n", off);
            }
        }
    }
    fputs("L_EPILOGUE_STAGED:\n"
          "    bar.sync 0;\n", f);
    EpiTileCtx ctx = {
        .tile_smem = "%smem",
        .tile_rows = g->bm,
        .tile_cols = g->bn,
        .row_stride_bytes = g->epi_row_stride,
        .row0 = "%tile_m0",
        .col0 = "%tile_n0",
        .rows = "%m",
        .cols = "%n",
        .tid = "%thread",
        .nthreads = g->threads,
        .label_prefix = "L_GEMM_EPI",
    };
    lat_epi_emit_tile(f, gemm->epilogue, &ctx);
    /* The next unit's TMA loads overwrite the staged tile */
    fprintf(f,
        "    bar.sync 0;\n"
        "    setp.eq.u32 %%p0, %%warp, %d;\n"
        "    @%%p0 bra L_PRODUCER_NEXT;\n",
        g->consumer_warps);
}

static void emit_epilogue_regs(FILE *f, const GemmGeom *g) {
    fputs("    .reg .b32  %row0, %col0;\n"
          "    .reg .b16  %hx0, %hx1;\n"
          "    .reg .f32  %fx<3>, %alpha;\n", f);
    if (g->kind == LAT_SM120_GEMM_FP8) {
        fprintf(f, "    .reg .f32  %%srow<%d>, %%scol<%d>;\n", g->mt * 2, g->nt * 2);
    }
}

bool lat_sm120_gemm_emit_ptx(const LatSm120Gemm *gemm, char **out_buf, size_t *out_len) {
    *out_buf = NULL;
    *out_len = 0;
    GemmGeom g = gemm_geom(gemm->kind, gemm->epilogue != NULL);
    FILE *f = open_memstream(out_buf, out_len);
    if (!f) return false;
    emit_entry_header(f, gemm, &g);
    emit_epilogue_regs(f, &g);
    emit_setup(f, gemm, &g);
    emit_consumer_mainloop(f, &g);
    if (gemm->epilogue) emit_staged_epilogue(f, gemm, &g);
    else emit_fragment_epilogue(f, &g);
    fputs("L_CONSUMER_NEXT:\n"
          "    mov.u32 %r0, %nctaid.x;\n"
          "    add.u32 %unit, %unit, %r0;\n"
          "    bra L_CONSUMER_UNIT;\n"
          "L_CONSUMER_EXIT:\n"
          "    ret;\n", f);
    emit_producer(f, gemm, &g);
    fputs("}\n", f);
    if (fclose(f) != 0) {
        free(*out_buf);
        *out_buf = NULL;
        return false;
    }
    return true;
}

/* ---------------------------------------------------------------- host side (generated C) */

int lat_sm120_gemm_host_param_count(const LatSm120Gemm *gemm) {
    int operands = gemm->kind == LAT_SM120_GEMM_FP8 ? 9 : 11;
    /* With an epilogue the outputs are the epilogue's, so C goes away */
    return gemm->epilogue ? operands - 1 + lat_epi_param_count(gemm->epilogue) : operands;
}

void lat_sm120_gemm_emit_runtime_helpers(FILE *rf) {
    fputs(
        "/* ---- sm_120 TMA GEMM support ---- */\n"
        "typedef struct { _Alignas(64) uint64_t words[16]; } LatTensorMap; /* CUtensorMap */\n"
        "typedef int (*fn_tmap_encode)(void *map, int dtype, uint32_t rank, void *addr, const uint64_t *dims,\n"
        "                              const uint64_t *strides, const uint32_t *box, const uint32_t *elem_strides,\n"
        "                              int interleave, int swizzle, int l2_promotion, int oob_fill);\n"
        "typedef struct { uint64_t ptr, row_bytes, rows; uint32_t box_bytes, box_rows; int swizzle; LatTensorMap map; } LatTensorMapEntry;\n"
        "#define LAT_TMAP_CACHE 64\n"
        "static LatTensorMapEntry g_tmap_cache[LAT_TMAP_CACHE];\n"
        "static int g_tmap_n, g_tmap_next;\n"
        "static pthread_mutex_t g_tmap_mu = PTHREAD_MUTEX_INITIALIZER;\n"
        "/* TMA descriptor for a row-major byte matrix [rows][row_bytes], read in boxes of box_rows x box_bytes\n"
        " * with the given CUtensorMapSwizzle. Out-of-bounds box elements read as zero. Encoded maps are cached\n"
        " * per (pointer, shape), so steady-state launches skip cuTensorMapEncodeTiled. */\n"
        "static void lat_cu_tensor_map(LatTensorMap *out, const char *op, uint64_t ptr, uint64_t row_bytes, uint64_t rows,\n"
        "                              uint32_t box_bytes, uint32_t box_rows, int swizzle) {\n"
        "    pthread_mutex_lock(&g_tmap_mu);\n"
        "    for (int i = 0; i < g_tmap_n; i++) {\n"
        "        LatTensorMapEntry *e = &g_tmap_cache[i];\n"
        "        if (e->ptr == ptr && e->row_bytes == row_bytes && e->rows == rows && e->box_bytes == box_bytes &&\n"
        "            e->box_rows == box_rows && e->swizzle == swizzle) {\n"
        "            *out = e->map;\n"
        "            pthread_mutex_unlock(&g_tmap_mu);\n"
        "            return;\n"
        "        }\n"
        "    }\n"
        "    static fn_tmap_encode encode;\n"
        "    if (!encode) encode = (fn_tmap_encode)dlsym(g_lib, \"cuTensorMapEncodeTiled\");\n"
        "    if (!encode) { pthread_mutex_unlock(&g_tmap_mu); lat_cu_bad_args(op, \"the CUDA driver has no cuTensorMapEncodeTiled (needs CUDA 12)\"); }\n"
        "    LatTensorMapEntry e = { ptr, row_bytes, rows, box_bytes, box_rows, swizzle, { { 0 } } };\n"
        "    uint64_t dims[2] = { row_bytes, rows }, strides[1] = { row_bytes };\n"
        "    uint32_t box[2] = { box_bytes, box_rows }, elem_strides[2] = { 1, 1 };\n"
        "    /* dtype 0 = UINT8, interleave 0 = none, L2 promotion 2 = 128B, OOB fill 0 = zeros */\n"
        "    int rc = encode(&e.map, 0, 2, (void *)(uintptr_t)ptr, dims, strides, box, elem_strides, 0, swizzle, 2, 0);\n"
        "    if (rc) {\n"
        "        pthread_mutex_unlock(&g_tmap_mu);\n"
        "        fprintf(stderr, \"lattice gpu: %s: cuTensorMapEncodeTiled failed (%d)\\n\", op, rc); exit(1);\n"
        "    }\n"
        "    g_tmap_cache[g_tmap_next] = e;\n"
        "    g_tmap_next = (g_tmap_next + 1) % LAT_TMAP_CACHE;\n"
        "    if (g_tmap_n < LAT_TMAP_CACHE) g_tmap_n++;\n"
        "    *out = e.map;\n"
        "    pthread_mutex_unlock(&g_tmap_mu);\n"
        "}\n"
        "static uint32_t lat_cu_sm_count(void) {\n"
        "    static uint32_t count;\n"
        "    if (!count) {\n"
        "        int (*get_attr)(int *, int, int) = (int (*)(int *, int, int))dlsym(g_lib, \"cuDeviceGetAttribute\");\n"
        "        int v = 0;\n"
        "        /* 16 = CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT; the runtime uses device 0 */\n"
        "        count = (get_attr && get_attr(&v, 16, 0) == 0 && v > 0) ? (uint32_t)v : 1u;\n"
        "    }\n"
        "    return count;\n"
        "}\n"
        "static void lat_cu_zero_f32(const char *op, uint64_t ptr, uint64_t count) {\n"
        "    static int (*memset32)(uint64_t, uint32_t, size_t, void *);\n"
        "    if (!memset32) memset32 = (int (*)(uint64_t, uint32_t, size_t, void *))dlsym(g_lib, \"cuMemsetD32Async\");\n"
        "    if (!memset32) lat_cu_bad_args(op, \"the CUDA driver has no cuMemsetD32Async\");\n"
        "    LAT_CU_CHK(memset32(ptr, 0u, (size_t)count, g_cur_stream), \"cuMemsetD32Async\");\n"
        "}\n"
        "/* Split K across blockIdx.z when the output tiles alone cannot fill the GPU (one CTA per SM), keeping\n"
        " * at least 4 K tiles per split. `forced` (flags bits 8..15) overrides the choice; 1 disables it. */\n"
        "static uint32_t lat_sm120_split_k(uint32_t tiles, uint32_t k_tiles, uint32_t forced) {\n"
        "    if (k_tiles == 0) return 1;\n"
        "    if (forced) return forced < k_tiles ? forced : k_tiles;\n"
        "    uint32_t sms = lat_cu_sm_count();\n"
        "    if (tiles >= sms || k_tiles < 8) return 1;\n"
        "    uint32_t split = sms / tiles;\n"
        "    if (split > k_tiles / 4) split = k_tiles / 4;\n"
        "    if (split > 16) split = 16;\n"
        "    return split ? split : 1;\n"
        "}\n",
        rf);
}

void lat_sm120_gemm_emit_host_wrapper(FILE *rf, const LatSm120Gemm *gemm, const char *ptx_symbol) {
    GemmGeom g = gemm_geom(gemm->kind, gemm->epilogue != NULL);
    bool fp8 = gemm->kind == LAT_SM120_GEMM_FP8;
    const EpilogueSpec *epi = gemm->epilogue;
    int epi_args = epi ? lat_epi_param_count(epi) : 0;
    /* Split-K adds partial sums into the output, so with an epilogue only when every output is an
     * atomically accumulated f32 value linear in the accumulator (lat_epi_is_linear); a bias or
     * residual term would otherwise be added once per split. bf16 output cannot take it either. */
    bool split_ok = !epi || lat_epi_is_linear(epi);
    unsigned allowed = (fp8 ? LAT_SM120_GEMM_SCALAR_SCALE : 0u) |
                       (epi ? 0u : LAT_SM120_GEMM_BF16_OUT | LAT_SM120_GEMM_ACCUMULATE) |
                       (split_ok ? 0xFFu << LAT_SM120_GEMM_SPLIT_SHIFT : 0u);
    char allowed_text[128];
    snprintf(allowed_text, sizeof(allowed_text), "%s%s%s%s",
             epi ? "" : "4 = bf16 output, 8 = accumulate, ",
             fp8 ? "16 = per-tensor scales" : "",
             fp8 && split_ok ? ", " : "",
             split_ok ? "split-K count << 8" : "");

    fprintf(rf, "int64_t %s(%s", gemm->name, epi ? "" : "uint64_t d_C, ");
    if (fp8) fputs("uint64_t d_A, uint64_t d_B, uint64_t d_sA, uint64_t d_sB,\n", rf);
    else fputs("uint64_t d_A, uint64_t d_B, uint64_t d_SA, uint64_t d_SB, uint64_t d_stA, uint64_t d_stB,\n", rf);
    fputs("        int64_t M, int64_t N, int64_t K, int64_t flags", rf);
    for (int i = 0; i < epi_args; i++) fprintf(rf, ", int64_t a%d", i);
    fprintf(rf, ") {\n"
                "    static const char op[] = \"%s\";\n"
                "    uint32_t m32 = lat_cu_dim(op, M), n32 = lat_cu_dim(op, N), k32 = lat_cu_dim(op, K);\n"
                "    if ((uint64_t)flags & ~(uint64_t)0x%xu) lat_cu_bad_args(op, \"unsupported flags (allowed: %s)\");\n"
                "    uint32_t fl = (uint32_t)flags, forced_split = (fl >> %d) & 0xFFu;\n",
            gemm->name, allowed, allowed_text[0] ? allowed_text : "none", LAT_SM120_GEMM_SPLIT_SHIFT);
    if (fp8) fputs("    if (k32 % 16u) lat_cu_bad_args(op, \"K must be a multiple of 16 (TMA row stride)\");\n", rf);
    else fputs("    if (k32 % 64u) lat_cu_bad_args(op, \"K must be a multiple of 64 (NVFP4 mma k64 / 1x16 scale blocks)\");\n", rf);
    fprintf(rf,
        "    if (k32 > 0x7FFFFFFFu) lat_cu_bad_args(op, \"K must be below 2^31\");\n"
        "    if ((uint64_t)lat_cu_blocks(m32, %d) * lat_cu_blocks(n32, %d) * 255u > 0xFFFFFFFFu) lat_cu_bad_args(op, \"M and N too large (tile count)\");\n"
        "    if (m32 == 0 || n32 == 0) return 0;\n"
        "    if ((d_A | d_B) & 15u) lat_cu_bad_args(op, \"A and B must be 16-byte aligned (TMA)\");\n",
        g.bm, g.bn);
    if (!fp8) fputs("    if ((d_SA | d_SB) & 3u) lat_cu_bad_args(op, \"SA and SB must be 4-byte aligned\");\n", rf);
    if (epi) {
        lat_epi_emit_launcher_checks(rf, epi, gemm->name, "n32");
        lat_epi_emit_launcher_unpack(rf, epi);
        fputs("    uint64_t d_C = 0; /* the epilogue writes the outputs */\n", rf);
    } else {
        fputs("    if (d_C & ((fl & 4u) ? 1u : 3u)) lat_cu_bad_args(op, \"C must be aligned to its element size\");\n"
              "    if (forced_split > 1u && (fl & 4u)) lat_cu_bad_args(op, \"split-K needs f32 output\");\n", rf);
    }
    fprintf(rf,
        "    void *fn = lat_cuda_get_fn(%s, op);\n"
        "    LatTensorMap tmap_a, tmap_b;\n"
        "    lat_cu_tensor_map(&tmap_a, op, d_A, %s, m32, %d, %d, %d);\n"
        "    lat_cu_tensor_map(&tmap_b, op, d_B, %s, n32, %d, %d, %d);\n"
        "    unsigned gx = lat_cu_blocks(n32, %d), gy = lat_cu_blocks(m32, %d);\n"
        "    uint32_t k_tiles = lat_cu_blocks(k32, %d);\n"
        "    uint32_t split = %s;\n"
        "%s"
        "    uint32_t kernel_flags = (fl & 0xFFu) | (split << %d);\n"
        "    /* Persistent: about one CTA per SM (the shared memory allows no more), looping over units */\n"
        "    uint32_t units = gx * gy * split, sms = lat_cu_sm_count();\n"
        "    unsigned grid = units < sms ? units : sms;\n",
        ptx_symbol,
        fp8 ? "(uint64_t)k32" : "(uint64_t)k32 / 2u", g.row_bytes, g.bm, g.tma_swizzle,
        fp8 ? "(uint64_t)k32" : "(uint64_t)k32 / 2u", g.row_bytes, g.bn, g.tma_swizzle,
        g.bn, g.bm, g.k_per_stage,
        split_ok ? "(fl & 4u) ? 1u : lat_sm120_split_k(gx * gy, k_tiles, forced_split)" : "1u",
        /* Plain C is zeroed for the partial sums; accumulating outputs (flag 8, a linear epilogue)
         * already add into what the caller put there */
        epi ? "" : "    if (split > 1u && !(fl & 8u)) lat_cu_zero_f32(op, d_C, (uint64_t)m32 * n32);\n",
        LAT_SM120_GEMM_SPLIT_SHIFT);
    if (!split_ok) fputs("    (void)forced_split; (void)k_tiles;\n", rf);
    fprintf(rf, "    void *args[] = { &tmap_a, &tmap_b, &d_C, %s, &m32, &n32, &k32, &kernel_flags",
            fp8 ? "&d_sA, &d_sB" : "&d_SA, &d_SB, &d_stA, &d_stB");
    for (int i = 0; i < epi_args; i++) fprintf(rf, ", &v%d", i);
    fprintf(rf, " };\n"
                "    lat_cu_launch_z_smem(op, fn, grid, 1, 1, %d, 1, %du, args);\n"
                "    return 0;\n"
                "}\n",
            g.threads, g.smem_bytes);
}
