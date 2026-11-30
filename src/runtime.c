#define _GNU_SOURCE
#include "lattice.h"

#include <float.h>
#include <inttypes.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static uint32_t xorshift32(uint32_t *state) {
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

static float rand_pos_f32(uint32_t *state) {
    return 0.25f + (float)(xorshift32(state) & 0xFFFF) * (10.0f / 65535.0f);
}

/* diff-test inputs: moderate values of both signs, plus 1 in 16 scaled up by 1e6, so negative
 * inputs and the saturating paths of narrow stores get exercised. */
static float rand_test_f32(uint32_t *state) {
    uint32_t r = xorshift32(state);
    float mag = 0.25f + (float)(r & 0xFFFF) * (10.0f / 65535.0f);
    if (((r >> 16) & 15) == 0) mag *= 1.0e6f;
    return ((r >> 20) & 1) ? -mag : mag;
}

/* diff-test inputs for a field: integer fields span their whole range */
static float rand_test_field_value(uint32_t *state, LatScalarType t) {
    uint32_t r = xorshift32(state);
    switch (t) {
        case LAT_TYPE_U8:  return (float)(r & 0xFF);
        case LAT_TYPE_U16: return (float)(r & 0xFFFF);
        case LAT_TYPE_I16: return (float)((int32_t)(r & 0xFFFF) - 32768);
        case LAT_TYPE_I32: return (float)((int32_t)r >> 4); /* +-2^27; the f32 column and i32 buffer hold the same integer */
        case LAT_TYPE_F32: break;
    }
    return rand_test_f32(state);
}

/* Diff-test scalars: small, alternating sign */
static float test_scalar_value(int slot) {
    float v = 0.01f + (float)(slot + 1) * 0.137f;
    return (slot & 1) ? -v : v;
}

/* What storing v to a field of type t and reading it back yields: NaN -> 0, saturate to the
 * type's range, round to nearest-even. This is true saturation: an i32 store of anything >= 2^31
 * holds INT32_MAX, which reads back as 2^31 (the top of lat_field_type_range), so clamping in f32
 * is exact. Matches the x64 (float-domain clamp + vcvtps2dq + overflow-lane fixup), NEON
 * (fcvtn[su] + saturating narrow) and GPU narrowing stores bit for bit. */
static float round_saturate_to_field_type(float v, LatScalarType t) {
    if (t == LAT_TYPE_F32) return v;
    if (isnan(v)) return 0.0f;
    float lo, hi;
    lat_field_type_range(t, &lo, &hi);
    float r = rintf(fminf(fmaxf(v, lo), hi));
    return (r == 0.0f) ? 0.0f : r;  /* an integer 0 reads back as +0, never rintf's -0 */
}

static float reduce_identity(LatReduceOp op) {
    if (op == LAT_RED_MIN) return FLT_MAX;
    if (op == LAT_RED_MAX) return -FLT_MAX;
    return 0.0f;
}

static float reduce_combine(LatReduceOp op, float a, float b) {
    if (op == LAT_RED_MIN) return fminf(a, b);
    if (op == LAT_RED_MAX) return fmaxf(a, b);
    return a + b;
}

static bool eval_cmp(LatCmpOp op, float a, float b) {
    switch (op) {
        case LAT_CMP_LT: return a < b;
        case LAT_CMP_LE: return a <= b;
        case LAT_CMP_GT: return a > b;
        case LAT_CMP_GE: return a >= b;
    }
    return false;
}

/*
 * Pure logical reference interpreter (operates on canonical SoA streams).
 * Serves as the ground-truth oracle for differential equivalence testing.
 *
 * sum_magnitude (optional) receives, per `reduce sum` slot, the sum of |value| over the emitted
 * values: the scale of the rounding error an f32 sum taken in another order may legitimately have.
 */
static void eval_reference_with_magnitude(const LatModule *mod, int kernel_idx,
                                          float **soa_streams, const float *scalars,
                                          float *reductions, double *sum_magnitude, int64_t count) {
    const LatKernel *k = &mod->kernels[kernel_idx];
    int base[LAT_MAX_PARAMS];
    int s = 0;
    for (int p = 0; p < k->param_count; p++) {
        if (k->params[p].kind == LAT_PARAM_TABLE) {
            base[p] = s;
            s += mod->tables[k->params[p].table_idx].field_count;
        } else if (k->params[p].kind == LAT_PARAM_REDUCE && reductions) {
            reductions[k->params[p].reduce_slot] = reduce_identity(k->params[p].reduce_op);
        }
    }

    float vals[LAT_MAX_INSTS];
    bool masks[LAT_MAX_INSTS];

    for (int64_t idx = 0; idx < count; idx++) {
        for (int i = 0; i < k->inst_count; i++) {
            const LatInst *in = &k->insts[i];
            switch (in->op) {
                case LAT_OP_CONST_F32:   vals[i] = in->imm_f32; break;
                case LAT_OP_LOAD_SCALAR: vals[i] = scalars[in->arg0]; break;
                case LAT_OP_LOAD_FIELD:  vals[i] = soa_streams[base[in->arg0] + in->arg1][idx]; break;
                case LAT_OP_CMP:         masks[i] = eval_cmp((LatCmpOp)in->arg2, vals[in->arg0], vals[in->arg1]); break;
                case LAT_OP_MASK_AND:    masks[i] = masks[in->arg0] && masks[in->arg1]; break;
                case LAT_OP_MASK_OR:     masks[i] = masks[in->arg0] || masks[in->arg1]; break;
                case LAT_OP_ADD:         vals[i] = vals[in->arg0] + vals[in->arg1]; break;
                case LAT_OP_SUB:         vals[i] = vals[in->arg0] - vals[in->arg1]; break;
                case LAT_OP_MUL:         vals[i] = vals[in->arg0] * vals[in->arg1]; break;
                case LAT_OP_DIV:         vals[i] = vals[in->arg0] / vals[in->arg1]; break;
                case LAT_OP_MIN:         vals[i] = fminf(vals[in->arg0], vals[in->arg1]); break;
                case LAT_OP_MAX:         vals[i] = fmaxf(vals[in->arg0], vals[in->arg1]); break;
                case LAT_OP_NEG:         vals[i] = -vals[in->arg0]; break;
                case LAT_OP_ABS:         vals[i] = fabsf(vals[in->arg0]); break;
                case LAT_OP_SQRT:        vals[i] = sqrtf(vals[in->arg0]); break;
                case LAT_OP_FMA:         vals[i] = fmaf(vals[in->arg0], vals[in->arg1], vals[in->arg2]); break;
                case LAT_OP_SELECT:      { uint32_t mb; memcpy(&mb, &vals[in->arg0], 4); vals[i] = (mb & 0x80000000u) ? vals[in->arg1] : vals[in->arg2]; break; }
                case LAT_OP_ROUND_SAT:   vals[i] = round_saturate_to_field_type(vals[in->arg0], (LatScalarType)in->arg1); break;
                case LAT_OP_SIN:         vals[i] = sinf(vals[in->arg0]); break;
                case LAT_OP_COS:         vals[i] = cosf(vals[in->arg0]); break;
                case LAT_OP_FLOOR:       vals[i] = floorf(vals[in->arg0]); break;
                case LAT_OP_FRACT:       vals[i] = vals[in->arg0] - floorf(vals[in->arg0]); break;
                case LAT_OP_EXP:         vals[i] = expf(vals[in->arg0]); break;
                case LAT_OP_POW:         vals[i] = powf(vals[in->arg0], vals[in->arg1]); break;
                case LAT_OP_STORE_FIELD:
                case LAT_OP_EMIT_REDUCE: break;
                /* No host-side value: kernels using these only build for SPIR-V, and the CPU
                 * backends refuse them, so diff-test never gets this far with one */
                case LAT_OP_LOAD_UBO:
                case LAT_OP_LOAD_PUSH_CONST:
                case LAT_OP_SAMPLE2D_CH:
                case LAT_OP_SAMPLE2D_SHAD:
                case LAT_OP_SAMPLE2D_LOD_CH:
                case LAT_OP_DPDX:
                case LAT_OP_DPDY:
                case LAT_OP_LOAD_SSBO:
                case LAT_OP_STORE_SSBO:
                case LAT_OP_SHARED_LOAD:
                case LAT_OP_SHARED_STORE:
                case LAT_OP_BARRIER:
                case LAT_OP_SAMPLE_CUBE_CH:
                case LAT_OP_SAMPLE_ARRAY_CH:
                case LAT_OP_IMAGE_LOAD_CH:
                case LAT_OP_IMAGE_STORE:
                case LAT_OP_BIT_AND:
                case LAT_OP_BIT_OR:
                case LAT_OP_BIT_XOR:
                case LAT_OP_BIT_SHL:
                case LAT_OP_BIT_SHR:
                case LAT_OP_DISCARD:     vals[i] = NAN; break;
            }
        }
        bool active = (k->where_inst >= 0) ? masks[k->where_inst] : true;
        if (!active) continue;
        for (int i = 0; i < k->inst_count; i++) {
            const LatInst *in = &k->insts[i];
            if (in->dead) continue;
            if (in->op == LAT_OP_STORE_FIELD) {
                soa_streams[base[in->arg0] + in->arg1][idx] = vals[in->arg2];
            } else if (in->op == LAT_OP_EMIT_REDUCE && reductions) {
                reductions[in->arg0] = reduce_combine((LatReduceOp)in->arg1,
                                                      reductions[in->arg0], vals[in->arg2]);
                if (sum_magnitude && in->arg1 == LAT_RED_SUM) {
                    sum_magnitude[in->arg0] += fabs((double)vals[in->arg2]);
                }
            }
        }
    }
}

void lat_eval_reference(const LatModule *mod, int kernel_idx,
                        float **soa_streams, const float *scalars,
                        float *reductions, int64_t count) {
    eval_reference_with_magnitude(mod, kernel_idx, soa_streams, scalars, reductions, NULL, count);
}

typedef struct {
    LatKernelFn fn;
    float **streams;
    const float *scalars;
    float local_red[LAT_MAX_REDUCTIONS];
    int64_t count;
} WorkerArgs;

static void run_worker_job(WorkerArgs *w) {
    w->fn(w->streams, w->scalars, w->local_red, w->count);
}

/*
 * Persistent worker pool for parallel plans run by `lattice bench` / `diff-test`, so a timed
 * loop of N calls does not create and join threads N times. Threads are started on first use
 * (up to BENCH_POOL_MAX) and then wait on a condition variable for the next batch of jobs. The
 * calling thread also takes jobs, so a batch completes even if no thread could be started.
 * This is the compiler's own pool, not the futex pool that compiled programs use.
 */
#define BENCH_POOL_MAX 63

typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t work_ready;  /* a new batch was published (generation changed) */
    pthread_cond_t work_done;   /* jobs_left reached 0 */
    pthread_t threads[BENCH_POOL_MAX];
    int thread_count;
    WorkerArgs *jobs;
    int job_count;
    int next_job;               /* index of the next unclaimed job */
    int jobs_left;              /* jobs not yet finished */
    uint64_t generation;
} BenchPool;

static BenchPool bench_pool = {
    .mu = PTHREAD_MUTEX_INITIALIZER,
    .work_ready = PTHREAD_COND_INITIALIZER,
    .work_done = PTHREAD_COND_INITIALIZER,
};
/* lat_exec_plan calls are serialised: the pool runs one batch at a time */
static pthread_mutex_t bench_pool_batch_mu = PTHREAD_MUTEX_INITIALIZER;

/* With bench_pool.mu held: claim and run jobs until none are left unclaimed */
static void bench_pool_drain_locked(BenchPool *pool) {
    while (pool->next_job < pool->job_count) {
        WorkerArgs *job = &pool->jobs[pool->next_job++];
        pthread_mutex_unlock(&pool->mu);
        run_worker_job(job);
        pthread_mutex_lock(&pool->mu);
        if (--pool->jobs_left == 0) pthread_cond_signal(&pool->work_done);
    }
}

static void *bench_pool_thread(void *arg) {
    BenchPool *pool = (BenchPool *)arg;
    pthread_mutex_lock(&pool->mu);
    /* Start at 0 so newly spawned workers participate in the in-flight batch even if
     * pool->generation was already incremented before this thread acquired pool->mu. */
    uint64_t seen = 0;
    for (;;) {
        while (pool->generation == seen) pthread_cond_wait(&pool->work_ready, &pool->mu);
        seen = pool->generation;
        bench_pool_drain_locked(pool);
    }
    return NULL;
}

/* Run jobs[0..job_count) on the pool (at most `threads` threads busy, caller included) */
static void bench_pool_run(WorkerArgs *jobs, int job_count, int threads) {
    BenchPool *pool = &bench_pool;
    pthread_mutex_lock(&bench_pool_batch_mu);
    pthread_mutex_lock(&pool->mu);
    while (pool->thread_count < threads - 1 && pool->thread_count < BENCH_POOL_MAX) {
        if (pthread_create(&pool->threads[pool->thread_count], NULL, bench_pool_thread, pool) != 0) break;
        pthread_detach(pool->threads[pool->thread_count]);
        pool->thread_count++;
    }
    pool->jobs = jobs;
    pool->job_count = job_count;
    pool->next_job = 0;
    pool->jobs_left = job_count;
    pool->generation++;
    pthread_cond_broadcast(&pool->work_ready);
    bench_pool_drain_locked(pool);
    while (pool->jobs_left > 0) pthread_cond_wait(&pool->work_done, &pool->mu);
    pool->jobs = NULL;
    pool->job_count = 0;
    pthread_mutex_unlock(&pool->mu);
    pthread_mutex_unlock(&bench_pool_batch_mu);
}

static size_t field_elem_bytes(LatScalarType t) {
    if (t == LAT_TYPE_U8) return 1;
    if (t == LAT_TYPE_U16 || t == LAT_TYPE_I16) return 2;
    return 4;
}

/* Bytes of one AoS row: the fields packed in declaration order */
static size_t table_row_bytes(const LatTable *tbl) {
    size_t row_bytes = 0;
    for (int f = 0; f < tbl->field_count; f++) row_bytes += field_elem_bytes(tbl->fields[f].type);
    return row_bytes;
}

/* 32-byte aligned, zeroed; NULL when out of memory or when rounding nbytes up would overflow */
static void *alloc_aligned_bytes(size_t nbytes) {
    if (nbytes > SIZE_MAX - 31) return NULL;
    size_t bytes = (nbytes + 31) & ~(size_t)31;
    if (bytes == 0) bytes = 32;
    void *p = NULL;
    if (posix_memalign(&p, 32, bytes) != 0) return NULL;
    memset(p, 0, bytes);
    return p;
}

/* Execute a compiled plan, fanning out over the persistent bench pool when plan.parallel > 1 */
void lat_exec_plan(const LatModule *mod, const LatLowered *low, const LatCompiled *comp,
                   float **streams, const float *scalars, float *reductions, int64_t count) {
    const LatKernel *k = &mod->kernels[low->kernel_idx];
    const LatPlan *pl = &mod->plans[low->plan_idx];

    int nthreads = pl->parallel;
    if (nthreads <= 1 || count < 1024) {
        comp->fn(streams, scalars, reductions, count);
        return;
    }

    if (nthreads > 64) nthreads = 64;
    WorkerArgs wargs[64];
    int stride_streams = low->total_streams > 0 ? low->total_streams : 1;
    float **sliced_streams = (float **)malloc((size_t)nthreads * (size_t)stride_streams * sizeof(float *));
    if (!sliced_streams) {
        comp->fn(streams, scalars, reductions, count);
        return;
    }

    /* Align chunk boundaries to 8 elements so AVX2 slices stay aligned, without signed overflow */
    int64_t chunk = count / nthreads + (count % nthreads != 0 ? 1 : 0);
    int64_t rem = chunk & 7;
    if (rem != 0) {
        int64_t pad = 8 - rem;
        chunk = (chunk <= INT64_MAX - pad) ? (chunk + pad) : chunk;
    }
    int launched = 0;

    int64_t start = 0;
    for (int t = 0; t < nthreads && start < count; t++) {
        int64_t len = count - start;
        if (len > chunk) len = chunk;
        float **tstreams = sliced_streams + (size_t)t * (size_t)stride_streams;

        for (int p = 0; p < k->param_count; p++) {
            if (k->params[p].kind != LAT_PARAM_TABLE) continue;
            const LatTable *tbl = &mod->tables[k->params[p].table_idx];
            int nf = tbl->field_count;
            int sbase = low->table_stream_base[p];
            if (pl->layouts[p] == LAT_LAYOUT_SOA) {
                for (int f = 0; f < nf; f++) {
                    size_t esz = field_elem_bytes(tbl->fields[f].type);
                    tstreams[sbase + f] = (float *)((uint8_t *)streams[sbase + f] + (size_t)start * esz);
                }
            } else {
                size_t row_bytes = 0;
                for (int f = 0; f < nf; f++) row_bytes += field_elem_bytes(tbl->fields[f].type);
                tstreams[sbase] = (float *)((uint8_t *)streams[sbase] + (size_t)start * row_bytes);
            }
        }

        wargs[t].fn = comp->fn;
        wargs[t].streams = tstreams;
        wargs[t].scalars = scalars;
        wargs[t].count = len;
        launched++;
        if (count - start <= chunk) break;
        start += chunk;
    }
    bench_pool_run(wargs, launched, nthreads);
    free(sliced_streams);

    /* Combine partial reductions from all worker threads */
    if (reductions && k->reduce_param_count > 0) {
        for (int p = 0; p < k->param_count; p++) {
            if (k->params[p].kind != LAT_PARAM_REDUCE) continue;
            int rslot = k->params[p].reduce_slot;
            LatReduceOp rop = k->params[p].reduce_op;
            float acc = reduce_identity(rop);
            for (int t = 0; t < launched; t++) {
                acc = reduce_combine(rop, acc, wargs[t].local_red[rslot]);
            }
            reductions[rslot] = acc;
        }
    }
}

/* 32-byte aligned, uninitialised; NULL when out of memory or when n floats overflow size_t */
static float *alloc_f32(size_t n) {
    if (n > (SIZE_MAX - 31) / sizeof(float)) return NULL;
    size_t bytes = ((n * sizeof(float)) + 31) & ~(size_t)31;
    if (bytes == 0) bytes = 32;
    void *p = NULL;
    if (posix_memalign(&p, 32, bytes) != 0) return NULL;
    return (float *)p;
}

/* NaN matches NaN and infinities must match exactly; finite values pass when either the
 * absolute or the relative error is within tol. */
static bool values_match(float expected, float actual, double tol) {
    if (isnan(expected) || isnan(actual)) return isnan(expected) && isnan(actual);
    if (isinf(expected) || isinf(actual)) return expected == actual;
    double abs_err = fabs((double)expected - (double)actual);
    double rel_err = abs_err / (fabs((double)expected) + 1e-12);
    return abs_err <= tol || rel_err <= tol;
}

static void track_error(LatDiffResult *out, float expected, float actual) {
    if (!isfinite(expected) || !isfinite(actual)) return;
    double abs_err = fabs((double)expected - (double)actual);
    double rel_err = abs_err / (fabs((double)expected) + 1e-12);
    if (abs_err > out->max_abs_err) out->max_abs_err = abs_err;
    if (rel_err > out->max_rel_err) out->max_rel_err = rel_err;
}

/*
 * Ground truth for a pipeline: run each stage kernel over all elements in turn, as separate
 * plans would, narrowing integer-typed fields after every stage exactly as memory does. This
 * checks the fused kernel (store-to-load forwarding, dead-store elimination) rather than
 * comparing it against itself. cols are the pipeline's SoA columns in parameter order.
 */
static void eval_pipeline_sequential(const LatModule *mod, int kernel_idx, float **cols,
                                     const float *scalars, float *reductions, double *sum_magnitude,
                                     int64_t count) {
    const LatKernel *pk = &mod->kernels[kernel_idx];
    int col_base[LAT_MAX_PARAMS];
    int ncols = 0;
    for (int p = 0; p < pk->param_count; p++) {
        col_base[p] = ncols;
        if (pk->params[p].kind == LAT_PARAM_TABLE) {
            ncols += mod->tables[pk->params[p].table_idx].field_count;
        } else if (pk->params[p].kind == LAT_PARAM_REDUCE) {
            reductions[pk->params[p].reduce_slot] = reduce_identity(pk->params[p].reduce_op);
        }
    }

    for (int st = 0; st < pk->stage_count; st++) {
        const LatPipelineStage *stage = &pk->stages[st];
        const LatKernel *sk = &mod->kernels[stage->kernel_idx];
        float *stage_cols[LAT_MAX_PARAMS * LAT_MAX_TABLE_FIELDS];
        float stage_scalars[LAT_MAX_PARAMS];
        float stage_red[LAT_MAX_REDUCTIONS];
        int nstage_cols = 0;
        for (int a = 0; a < sk->param_count; a++) {
            const LatParam *formal = &sk->params[a];
            const LatParam *actual = &pk->params[stage->arg_map[a]];
            if (formal->kind == LAT_PARAM_TABLE) {
                int nf = mod->tables[formal->table_idx].field_count;
                for (int f = 0; f < nf; f++) stage_cols[nstage_cols++] = cols[col_base[stage->arg_map[a]] + f];
            } else if (formal->kind == LAT_PARAM_SCALAR) {
                stage_scalars[formal->scalar_slot] = scalars[actual->scalar_slot];
            }
        }
        double stage_magnitude[LAT_MAX_REDUCTIONS] = {0};
        eval_reference_with_magnitude(mod, stage->kernel_idx, stage_cols, stage_scalars, stage_red,
                                      stage_magnitude, count);
        for (int a = 0; a < sk->param_count; a++) {
            const LatParam *formal = &sk->params[a];
            if (formal->kind != LAT_PARAM_REDUCE) continue;
            int rslot = pk->params[stage->arg_map[a]].reduce_slot;
            reductions[rslot] = reduce_combine(formal->reduce_op, reductions[rslot], stage_red[formal->reduce_slot]);
            sum_magnitude[rslot] += stage_magnitude[formal->reduce_slot];
        }
        for (int p = 0; p < pk->param_count; p++) {
            if (pk->params[p].kind != LAT_PARAM_TABLE) continue;
            const LatTable *tbl = &mod->tables[pk->params[p].table_idx];
            for (int f = 0; f < tbl->field_count; f++) {
                if (tbl->fields[f].type == LAT_TYPE_F32) continue;
                float *col = cols[col_base[p] + f];
                for (int64_t idx = 0; idx < count; idx++) {
                    col[idx] = round_saturate_to_field_type(col[idx], tbl->fields[f].type);
                }
            }
        }
    }
}

typedef void (*LatBlockKernelFn)(const float *src, float *dst, const float *scalars,
                                 int64_t src_stride, int64_t dst_stride);

/*
 * Block plans (block = 4x4 / 8x8) use the (src, dst, scalars, src_stride, dst_stride) ABI: field
 * r of the single table is row r of the tile and the bs columns are the elements. Reference:
 * evaluate the kernel over the bs columns; rows it does not store keep their old value (dst for
 * plain blocks; with transpose the whole tile is rebuilt from src, then transposed into dst).
 */
static void run_block_diff_test(const LatModule *mod, int kernel_idx, int plan_idx,
                                const LatCompiled *comp, LatDiffResult *out) {
    enum { MAX_BS = 8, STRIDE_PAD = 3, TRIALS = 64 };
    const LatKernel *k = &mod->kernels[kernel_idx];
    const LatPlan *pl = &mod->plans[plan_idx];
    int bs = pl->block_size;
    int stride = bs + STRIDE_PAD; /* not bs, so row-stride bugs show up */
    int tparam = 0;
    while (k->params[tparam].kind != LAT_PARAM_TABLE) tparam++;
    int nf = mod->tables[k->params[tparam].table_idx].field_count;
    double tol = (pl->fma || pl->fast_math) ? 1e-5 : 1e-6;
    LatBlockKernelFn fn = (LatBlockKernelFn)(void *)comp->fn;

    uint32_t rng = 0xB10C5EEDu;
    out->passed = true;
    for (int trial = 0; trial < TRIALS && out->passed; trial++) {
        float src[MAX_BS * (MAX_BS + STRIDE_PAD)], dst[MAX_BS * (MAX_BS + STRIDE_PAD)];
        float expected[MAX_BS * (MAX_BS + STRIDE_PAD)];
        for (int i = 0; i < bs * stride; i++) {
            src[i] = rand_test_f32(&rng);
            dst[i] = expected[i] = rand_test_f32(&rng);
        }
        float scalars[LAT_MAX_PARAMS];
        for (int sl = 0; sl < k->scalar_param_count; sl++) scalars[sl] = test_scalar_value(sl) * (float)(trial + 1);

        float tile[MAX_BS][MAX_BS];
        float *rows[MAX_BS];
        for (int r = 0; r < bs; r++) {
            memcpy(tile[r], &src[r * stride], (size_t)bs * sizeof(float));
            rows[r] = tile[r];
        }
        lat_eval_reference(mod, kernel_idx, rows, scalars, NULL, bs);

        for (int r = 0; r < bs; r++) {
            bool row_stored = r < nf && (k->writes_mask[tparam] & (1u << r));
            for (int c = 0; c < bs; c++) {
                if (pl->transpose) expected[r * stride + c] = tile[c][r];
                else if (row_stored) expected[r * stride + c] = tile[r][c];
            }
        }

        fn(src, dst, scalars, stride, stride);
        out->count += bs * bs;

        for (int i = 0; i < bs * stride; i++) {
            track_error(out, expected[i], dst[i]);
            if (!values_match(expected[i], dst[i], tol)) {
                out->passed = false;
                out->fail_table = tparam;
                out->fail_field = i / stride; /* row */
                out->fail_index = i % stride; /* column (>= bs means padding was overwritten) */
                out->expected = expected[i];
                out->actual = dst[i];
                break;
            }
        }
    }
}

/* A zeroed table of n column pointers (never a NULL success for n == 0) */
static float **alloc_column_table(int n) {
    return (float **)calloc((size_t)(n > 0 ? n : 1), sizeof(float *));
}

static void free_column_table(float **cols, int n) {
    if (!cols) return;
    for (int c = 0; c < n; c++) free(cols[c]);
    free(cols);
}

/* Random reference inputs, one f32 column per table field (integer fields hold integers) */
static bool fill_reference_columns(const LatModule *mod, const LatKernel *k, float **ref_cols,
                                   int64_t count, uint32_t *rng) {
    int col_i = 0;
    for (int p = 0; p < k->param_count; p++) {
        if (k->params[p].kind != LAT_PARAM_TABLE) continue;
        const LatTable *tbl = &mod->tables[k->params[p].table_idx];
        for (int f = 0; f < tbl->field_count; f++) {
            LatScalarType ft = tbl->fields[f].type;
            ref_cols[col_i] = alloc_f32((size_t)count);
            if (!ref_cols[col_i]) return false;
            for (int64_t idx = 0; idx < count; idx++) {
                ref_cols[col_i][idx] = rand_test_field_value(rng, ft);
            }
            col_i++;
        }
    }
    return true;
}

/* Store a reference value (already an in-range integer for integer fields) as field type ft */
static size_t store_field_value(uint8_t *dst, float v, LatScalarType ft) {
    switch (ft) {
        case LAT_TYPE_U8:  { uint8_t x = (uint8_t)v; memcpy(dst, &x, 1); return 1; }
        case LAT_TYPE_U16: { uint16_t x = (uint16_t)v; memcpy(dst, &x, 2); return 2; }
        case LAT_TYPE_I16: { int16_t x = (int16_t)v; memcpy(dst, &x, 2); return 2; }
        case LAT_TYPE_I32: { int32_t x = (int32_t)v; memcpy(dst, &x, 4); return 4; }
        case LAT_TYPE_F32: break;
    }
    memcpy(dst, &v, 4);
    return 4;
}

/* The plan's input buffers in its own layout (SoA columns or AoS rows of the real field sizes) */
static bool fill_plan_streams(const LatModule *mod, const LatKernel *k, const LatPlan *pl,
                              const LatLowered *low, float **ref_cols, int64_t count,
                              float **plan_streams) {
    int ref_col_off = 0;
    for (int p = 0; p < k->param_count; p++) {
        if (k->params[p].kind != LAT_PARAM_TABLE) continue;
        const LatTable *tbl = &mod->tables[k->params[p].table_idx];
        int nf = tbl->field_count;
        int sbase = low->table_stream_base[p];
        if (pl->layouts[p] == LAT_LAYOUT_SOA) {
            for (int f = 0; f < nf; f++) {
                LatScalarType ft = tbl->fields[f].type;
                size_t esz = field_elem_bytes(ft);
                uint8_t *buf = (uint8_t *)alloc_aligned_bytes((size_t)count * esz);
                if (!buf) return false;
                for (int64_t idx = 0; idx < count; idx++) {
                    store_field_value(buf + (size_t)idx * esz, ref_cols[ref_col_off + f][idx], ft);
                }
                plan_streams[sbase + f] = (float *)buf;
            }
        } else {
            size_t row_bytes = table_row_bytes(tbl);
            uint8_t *aos = (uint8_t *)alloc_aligned_bytes((size_t)count * row_bytes);
            if (!aos) return false;
            for (int64_t idx = 0; idx < count; idx++) {
                size_t off = (size_t)idx * row_bytes;
                for (int f = 0; f < nf; f++) {
                    off += store_field_value(aos + off, ref_cols[ref_col_off + f][idx], tbl->fields[f].type);
                }
            }
            plan_streams[sbase] = (float *)aos;
        }
        ref_col_off += nf;
    }
    return true;
}

/*
 * Integer outputs must hold exactly round_saturate_to_field_type's value of the reference, except
 * when the plan may fuse a*b+c (fma = on): the reference never fuses, so the plan's pre-rounding
 * f32 value can differ from it by up to the f32 tolerance tol (relative, or absolute near zero),
 * exactly as f32 outputs may. Rounding each side to an integer adds at most 1/2, and saturation
 * never widens a gap, so the integers can differ by at most 1 + tol * max(|value|, 1). That bound
 * is a full step for values near a .5 tie and grows with the f32 ulp for large i32 values.
 */
static bool int_field_matches(float expected, float actual, bool plan_fuses, double tol) {
    if (expected == actual) return true;
    if (!plan_fuses) return false;
    double allowed = 1.0 + tol * fmax(fabs((double)expected), 1.0);
    return fabs((double)expected - (double)actual) <= allowed;
}

bool lat_run_diff_test(const LatModule *mod, int kernel_idx, int plan_idx,
                       LatDiffResult *out) {
    memset(out, 0, sizeof(*out));
    const LatKernel *k = &mod->kernels[kernel_idx];
    const LatPlan *pl = &mod->plans[plan_idx];
    if (k->is_2d) {
        fprintf(stderr, "diff-test error: 2D stencil kernel '%s' uses 2D (w,h,stride) ABI and is not supported by 1D diff-test\n", k->name);
        return false;
    }

    LatLowered low;
    if (!lat_lower_plan(mod, kernel_idx, plan_idx, &low)) return false;

    LatCompiled comp;
    if (!lat_compile_x64(&low, &comp)) return false;
    out->compile_us = comp.compile_us;

    if (pl->block_size > 0) {
        run_block_diff_test(mod, kernel_idx, plan_idx, &comp, out);
        lat_free_compiled(&comp);
        return true;
    }

    /* Includes >1024 size (4099) so parallel plans are also diff-tested across threads */
    const int64_t sizes[] = {0, 1, 7, 8, 9, 15, 31, 33, 1029, 4099};
    const int num_sizes = (int)(sizeof(sizes) / sizeof(sizes[0]));

    int total_soa_cols = 0;
    for (int p = 0; p < k->param_count; p++) {
        if (k->params[p].kind == LAT_PARAM_TABLE) {
            total_soa_cols += mod->tables[k->params[p].table_idx].field_count;
        }
    }

    out->passed = true;
    uint32_t rng = 0x1337BEEFu;

    for (int si = 0; si < num_sizes && out->passed; si++) {
        int64_t count = sizes[si];
        out->count += count;

        float scalars[LAT_MAX_PARAMS];
        for (int s = 0; s < k->scalar_param_count; s++) scalars[s] = test_scalar_value(s);

        float **ref_cols = alloc_column_table(total_soa_cols);
        float **plan_streams = alloc_column_table(low.total_streams);
        bool allocated = ref_cols && plan_streams &&
                         fill_reference_columns(mod, k, ref_cols, count, &rng) &&
                         fill_plan_streams(mod, k, pl, &low, ref_cols, count, plan_streams);
        if (!allocated) {
            fprintf(stderr, "diff-test error: out of memory for %" PRId64 " elements of plan '%s'\n", count, pl->name);
            free_column_table(ref_cols, total_soa_cols);
            free_column_table(plan_streams, low.total_streams);
            lat_free_compiled(&comp);
            return false;
        }

        float ref_red[LAT_MAX_REDUCTIONS] = {0};
        float plan_red[LAT_MAX_REDUCTIONS] = {0};

        double sum_magnitude[LAT_MAX_REDUCTIONS] = {0};
        if (k->stage_count > 0) eval_pipeline_sequential(mod, kernel_idx, ref_cols, scalars, ref_red, sum_magnitude, count);
        else eval_reference_with_magnitude(mod, kernel_idx, ref_cols, scalars, ref_red, sum_magnitude, count);
        lat_exec_plan(mod, &low, &comp, plan_streams, scalars, plan_red, count);

        /* Verify table outputs */
        double tol = (pl->fma || pl->fast_math) ? 1e-5 : 1e-6;
        int ref_col_off = 0;
        for (int p = 0; p < k->param_count && out->passed; p++) {
            if (k->params[p].kind != LAT_PARAM_TABLE) continue;
            const LatTable *tbl = &mod->tables[k->params[p].table_idx];
            int nf = tbl->field_count;
            int sbase = low.table_stream_base[p];
            for (int f = 0; f < nf && out->passed; f++) {
                LatScalarType ft = tbl->fields[f].type;
                for (int64_t idx = 0; idx < count; idx++) {
                    float exp = round_saturate_to_field_type(ref_cols[ref_col_off + f][idx], ft);
                    float act;
                    if (pl->layouts[p] == LAT_LAYOUT_SOA) {
                        if (ft == LAT_TYPE_U8) act = (float)((uint8_t *)plan_streams[sbase + f])[idx];
                        else if (ft == LAT_TYPE_U16) act = (float)((uint16_t *)plan_streams[sbase + f])[idx];
                        else if (ft == LAT_TYPE_I16) act = (float)((int16_t *)plan_streams[sbase + f])[idx];
                        else if (ft == LAT_TYPE_I32) act = (float)((int32_t *)plan_streams[sbase + f])[idx];
                        else act = plan_streams[sbase + f][idx];
                    } else {
                        size_t row_bytes = table_row_bytes(tbl), foff = 0;
                        for (int ff = 0; ff < f; ff++) foff += field_elem_bytes(tbl->fields[ff].type);
                        const uint8_t *pbyte = (const uint8_t *)plan_streams[sbase] + (size_t)idx * row_bytes + foff;
                        if (ft == LAT_TYPE_U8) { uint8_t x; memcpy(&x, pbyte, 1); act = (float)x; }
                        else if (ft == LAT_TYPE_U16) { uint16_t x; memcpy(&x, pbyte, 2); act = (float)x; }
                        else if (ft == LAT_TYPE_I16) { int16_t x; memcpy(&x, pbyte, 2); act = (float)x; }
                        else if (ft == LAT_TYPE_I32) { int32_t x; memcpy(&x, pbyte, 4); act = (float)x; }
                        else { memcpy(&act, pbyte, 4); }
                    }
                    track_error(out, exp, act);
                    /* Every backend saturates i32 at +-2^31 the same way (see int_field_matches) */
                    bool ok = (ft != LAT_TYPE_F32) ? int_field_matches(exp, act, pl->fma || pl->fast_math, tol)
                                                   : values_match(exp, act, tol);
                    if (!ok) {
                        out->passed = false;
                        out->fail_table = p;
                        out->fail_field = f;
                        out->fail_index = idx;
                        out->expected = exp;
                        out->actual = act;
                        break;
                    }
                }
            }
            ref_col_off += nf;
        }

        /* Verify reduction outputs. A sum taken in SIMD, parallel or fused-pipeline order (stages
         * interleaved per element) rounds differently. The worst case is about
         * terms * FLT_EPSILON * sum|value|: it scales with what was added, not with the result,
         * which cancellation can leave far smaller. */
        int64_t terms = count * (k->stage_count > 0 ? k->stage_count : 1);
        for (int r = 0; r < k->reduce_param_count && out->passed; r++) {
            float exp = ref_red[r];
            float act = plan_red[r];
            track_error(out, exp, act);
            double rounding_bound = (double)terms * FLT_EPSILON * sum_magnitude[r];
            bool order_rounding_only = isfinite(exp) && isfinite(act) &&
                                       fabs((double)exp - (double)act) <= rounding_bound;
            if (!order_rounding_only && !values_match(exp, act, 1e-4)) {
                out->passed = false;
                out->fail_table = -1;
                out->fail_field = r;
                out->fail_index = count;
                out->expected = exp;
                out->actual = act;
            }
        }

        free_column_table(ref_cols, total_soa_cols);
        free_column_table(plan_streams, low.total_streams);
    }

    lat_free_compiled(&comp);
    return true;
}

static int count_flops_per_elem(const LatKernel *k) {
    int flops = 0;
    for (int i = 0; i < k->inst_count; i++) {
        switch (k->insts[i].op) {
            case LAT_OP_ADD: case LAT_OP_SUB: case LAT_OP_MUL:
            case LAT_OP_DIV: case LAT_OP_MIN: case LAT_OP_MAX:
            case LAT_OP_SQRT: case LAT_OP_CMP: case LAT_OP_EMIT_REDUCE:
                flops += 1;
                break;
            case LAT_OP_FMA:
                flops += 2;
                break;
            default:
                break;
        }
    }
    return flops;
}

static int count_mem_bytes_per_elem(const LatModule *mod, int kernel_idx, int plan_idx) {
    const LatKernel *k = &mod->kernels[kernel_idx];
    const LatPlan *pl = &mod->plans[plan_idx];
    int bytes = 0;
    for (int p = 0; p < k->param_count; p++) {
        if (k->params[p].kind != LAT_PARAM_TABLE) continue;
        const LatTable *tbl = &mod->tables[k->params[p].table_idx];
        if (pl->layouts[p] == LAT_LAYOUT_SOA) {
            /* SoA touches only the columns it reads or writes, each at its own element size */
            for (int f = 0; f < tbl->field_count; f++) {
                int esz = (int)field_elem_bytes(tbl->fields[f].type);
                if (k->reads_mask[p] & (1u << f)) bytes += esz;
                if (k->writes_mask[p] & (1u << f)) bytes += esz;
            }
        } else {
            /* AoS moves whole rows through the cache whichever fields are used */
            int row_bytes = (int)table_row_bytes(tbl);
            if (k->reads_mask[p] != 0) bytes += row_bytes;
            if (k->writes_mask[p] != 0) bytes += row_bytes;
        }
    }
    return bytes;
}

/* Positive random inputs for every stream, sized as f32 per field (enough for any field type) */
static bool fill_bench_streams(const LatModule *mod, const LatKernel *k, const LatPlan *pl,
                               const LatLowered *low, int64_t count, float **streams) {
    uint32_t rng = 0xCAFEBABEu;
    for (int p = 0; p < k->param_count; p++) {
        if (k->params[p].kind != LAT_PARAM_TABLE) continue;
        int nf = mod->tables[k->params[p].table_idx].field_count;
        int sbase = low->table_stream_base[p];
        bool soa = (pl->layouts[p] == LAT_LAYOUT_SOA);
        int buffers = soa ? nf : 1;
        size_t floats_per_elem = soa ? 1 : (size_t)nf;
        if ((uint64_t)count > SIZE_MAX / sizeof(float) / floats_per_elem) return false;
        size_t n = (size_t)count * floats_per_elem;
        for (int b = 0; b < buffers; b++) {
            float *buf = alloc_f32(n);
            if (!buf) return false;
            for (size_t idx = 0; idx < n; idx++) buf[idx] = rand_pos_f32(&rng);
            streams[sbase + b] = buf;
        }
    }
    return true;
}

bool lat_run_bench(const LatModule *mod, int kernel_idx, int plan_idx,
                   int64_t count, int iters, LatBenchResult *out) {
    memset(out, 0, sizeof(*out));
    out->plan_idx = plan_idx;
    out->count = count;
    out->iters = iters;

    const LatKernel *k = &mod->kernels[kernel_idx];
    const LatPlan *pl = &mod->plans[plan_idx];
    /* best/avg/ns-per-element divide by these, so both must be at least 1 */
    if (count < 1 || iters < 1) {
        fprintf(stderr, "bench error: count (%" PRId64 ") and iters (%d) must be at least 1\n", count, iters);
        return false;
    }
    if (k->is_2d || pl->block_size > 0) {
        fprintf(stderr, "bench error: plan '%s' uses the %s ABI; bench only runs 1D stream plans\n",
                pl->name, k->is_2d ? "2D stencil (w, h, stride)" : "block (src, dst, strides)");
        return false;
    }

    LatLowered low;
    if (!lat_lower_plan(mod, kernel_idx, plan_idx, &low)) return false;

    LatCompiled comp;
    if (!lat_compile_x64(&low, &comp)) return false;

    out->compile_us = comp.compile_us;
    out->code_bytes = comp.code_size;
    out->threads = pl->parallel;
    out->hoisted_vals = low.hoisted_reg_count;
    out->hoisted_ptrs = low.hoisted_stream_count;

    float scalars[LAT_MAX_PARAMS];
    for (int s = 0; s < k->scalar_param_count; s++) {
        scalars[s] = 0.016f + (float)s * 0.05f;
    }

    float **streams = alloc_column_table(low.total_streams);
    if (!streams || !fill_bench_streams(mod, k, pl, &low, count, streams)) {
        fprintf(stderr, "bench error: cannot allocate %" PRId64 " elements for plan '%s'\n", count, pl->name);
        free_column_table(streams, low.total_streams);
        lat_free_compiled(&comp);
        return false;
    }

    float reductions[LAT_MAX_REDUCTIONS] = {0};

    /* Warmup */
    lat_exec_plan(mod, &low, &comp, streams, scalars, reductions, count);

    double best_ms = 1e30;
    double sum_ms = 0.0;
    for (int it = 0; it < iters; it++) {
        double t0 = now_ms();
        lat_exec_plan(mod, &low, &comp, streams, scalars, reductions, count);
        double dt = now_ms() - t0;
        if (dt < best_ms) best_ms = dt;
        sum_ms += dt;
    }

    out->best_ms = best_ms;
    out->avg_ms = sum_ms / (double)iters;
    out->ns_per_elem = (best_ms * 1e6) / (double)count;

    int bytes_per_elem = count_mem_bytes_per_elem(mod, kernel_idx, plan_idx);
    int flops_per_elem = count_flops_per_elem(k);
    double best_sec = best_ms * 1e-3;
    out->gb_per_sec = ((double)count * (double)bytes_per_elem) / (best_sec * 1e9);
    out->gflops = ((double)count * (double)flops_per_elem) / (best_sec * 1e9);

    free_column_table(streams, low.total_streams);
    lat_free_compiled(&comp);
    return true;
}
