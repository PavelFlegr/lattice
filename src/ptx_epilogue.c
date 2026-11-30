#define _GNU_SOURCE
/* Row-tile epilogue pipeline: see ptx_epilogue.h for the contract with the GEMM generators.
 *
 * Model. A spec is a small expression DAG plus the things that consume it:
 *   - nodes: the accumulator x, constants, kernel inputs (scalar, per-column, per-row, matrix),
 *     row statistics (results of row reductions, fused row kernels only) and f32 operations;
 *   - outputs: f32 / bf16 / fp8 e4m3 / NVFP4 / one-per-row stores of a node;
 *   - row reductions (sum, sumsq, max, absmax, online logsumexp) of a node.
 * Nodes are either "varying" (one value per element: anything touching x, a matrix or a column
 * vector) or "uniform" (one value per row: scalars, row vectors, row statistics). Uniform nodes
 * are evaluated once per row, varying ones on fragments of 4 consecutive elements of one row.
 *
 * Every producer feeds the same fragment code: a thread holds 4 consecutive columns of one row
 * and 4 consecutive lanes hold one aligned 16-column block (the layout of the hand-written NVFP4
 * kernels, so their RHT-16 / block-scale / stochastic-rounding code is reused verbatim and the
 * results match bit for bit). The GEMM path gets fragments from the shared tile; the fused row
 * kernel gets them from global memory, one pass per level of row-reduction dependency.
 *
 * Register names all start with %ep so they cannot collide with the host kernel's.
 *
 * .lats forms (clause syntax: see the S-expression front end at the end of this file):
 *
 *   (contract mm (C A B) (sum mul) ptx
 *       (epilogue (colvec bias f32) (rowvec tgt i32) (scalar cap f32)
 *                 (let y (+ x bias))
 *                 (out pre bf16 y)                                ; pre-activation
 *                 (out act nvfp4 (sq (relu y)) (dscale 0.75) rht16)
 *                 (rowreduce lse lse (softcap cap y))             ; per-tile partials
 *                 (pick zt (softcap cap y) tgt)))
 *   -> mm(A, B, M, N, K, bias, tgt, cap, pre, act_q, act_s, act_scale, lse, zt)
 *      (epilogue parameters in declaration order; C is not passed). Finish lse with
 *      gpu_epi_combine_lse(out, lse, M, ceil(N / 16)) - 16 being the @ptx tile width.
 *
 *   (fused_rows add_rmsnorm
 *       (in x bf16) (in r bf16) (colvec w f32) (scalar eps f32)
 *       (let h (+ x r)) (out xout bf16 h)
 *       (rowreduce ss sumsq h)
 *       (let y (* (* (bf16 h) (rsqrt (fma ss (rcp ncols) eps))) w))
 *       (out yb bf16 y) (out yq nvfp4 y rht16))
 *   -> add_rmsnorm(x, r, w, eps, xout, yb, yq_q, yq_s, yq_scale, rows, cols)
 *
 * Kernel arguments are 64-bit: pointers, u32 scalars, and f32 scalars as their IEEE bits (as the
 * built-in gpu_* ops take eps). A null output pointer skips that output.
 *
 * Fused row kernels run one pass per level of row-reduction dependency: above, pass 1 stores
 * xout and sums h*h, pass 2 needs ss and stores yb/yq; an fp8 rowwise output adds a pass for its
 * absmax. A later pass recomputes earlier values from the inputs, or, once some output has been
 * stored (it might alias an input), reloads them from shared memory where the earlier pass
 * staged them (4 * cols bytes per value; the launcher rejects rows that do not fit).
 *
 * Numerics follow the hand-written kernels: + - * without rounding modifiers (ptxas may contract
 * them as it does there), fma.rn, approximate sqrt/rsqrt/rcp/exp/log, div.rn for / and
 * div.approx for div_fast, tanh as 1 - 2/(e^2x + 1). Reductions use the hand-written kernels'
 * orders (per-thread fma over columns, warp butterfly, warps folded pairwise), which is why the
 * generated RMSNorm/ReLU^2/AdamW kernels match theirs bit for bit. */
#include "ptx_epilogue.h"
#include "lattice.h"

#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum {
    EPI_MAX_NODES = 256,
    EPI_MAX_INPUTS = 32,
    EPI_MAX_OUTPUTS = 16,
    EPI_MAX_REDUCE = 8,
    EPI_MAX_PARAMS = 64,
    EPI_MAX_PASSES = 8,
    EPI_NAME_LEN = 32,
    ROWS_THREADS = 256,          /* fused row kernel: one CTA per row */
    ROWS_CHUNK = ROWS_THREADS * 4,
    SMEM_LIMIT_SM120 = 101376,   /* opt-in dynamic shared memory per block on sm_120 */
};

typedef enum { NODE_ACC, NODE_CONST, NODE_NCOLS, NODE_COL, NODE_INPUT, NODE_ROWSTAT, NODE_OP } NodeKind;

typedef struct {
    NodeKind kind;
    EpiOp op;
    int arg[4];
    float value;   /* NODE_CONST */
    int input;     /* NODE_INPUT */
    int reduce;    /* NODE_ROWSTAT */
    bool varying;
    bool reads_data; /* depends on x or a matrix input (not only on columns and row values) */
    int phase;     /* ROWS: pass in which the value first exists (1 + reductions it depends on) */
} EpiNode;

typedef struct {
    char name[EPI_NAME_LEN];
    EpiInputKind kind;
    EpiDtype dtype;
    int param;
    int node; /* -1 for u32 scalars and i32 rowvecs */
} EpiInput;

typedef struct {
    char name[EPI_NAME_LEN];
    EpiFormat fmt;
    int node;
    EpiOutOpts o;
    int param;        /* first of its pointer parameters */
    int amax_reduce;  /* fp8 ROWWISE: the hidden absmax reduction */
} EpiOutput;

typedef struct {
    char name[EPI_NAME_LEN];
    EpiReduceOp op;
    int node;
    int param;     /* GEMM: partials pointer */
    int stat_node; /* ROWS: the row value */
} EpiReduce;

typedef struct {
    char name[48];
    EpiParamType type;
    const char *role;
} EpiParamDecl;

struct EpilogueSpec {
    EpiContext ctx;
    EpiNode nodes[EPI_MAX_NODES];
    int n_nodes;
    EpiInput inputs[EPI_MAX_INPUTS];
    int n_inputs;
    EpiOutput outs[EPI_MAX_OUTPUTS];
    int n_outs;
    EpiReduce reds[EPI_MAX_REDUCE];
    int n_reds;
    EpiParamDecl params[EPI_MAX_PARAMS];
    int n_params;
    int acc_node, ncols_node, col_node;
    char err[256];
};

/* What to evaluate where; derived from a spec before emitting. */
typedef struct {
    int n_passes;
    bool eval[EPI_MAX_PASSES + 1][EPI_MAX_NODES];       /* varying node computed in pass p */
    bool from_stash[EPI_MAX_PASSES + 1][EPI_MAX_NODES]; /* varying node reloaded in pass p */
    bool uniform_needed[EPI_MAX_NODES];
    int stash_slot[EPI_MAX_NODES];
    int n_stash;
    int out_pass[EPI_MAX_OUTPUTS];
    int red_pass[EPI_MAX_REDUCE];
    bool stores_before[EPI_MAX_PASSES + 1]; /* some output is stored in a pass before p */
    bool varying_used[EPI_MAX_NODES]; /* computed in some pass: needs its 4 registers */
} EpiPlan;

/* ------------------------------------------------------------------------------------- */
/* Builder                                                                                */
/* ------------------------------------------------------------------------------------- */

static int epi_fail(EpilogueSpec *s, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
static int epi_fail(EpilogueSpec *s, const char *fmt, ...) {
    if (!s->err[0]) {
        va_list ap;
        va_start(ap, fmt);
        vsnprintf(s->err, sizeof(s->err), fmt, ap);
        va_end(ap);
    }
    return -1;
}

EpilogueSpec *lat_epi_new(EpiContext ctx) {
    EpilogueSpec *s = (EpilogueSpec *)calloc(1, sizeof(EpilogueSpec));
    if (!s) return NULL;
    s->ctx = ctx;
    s->acc_node = -1;
    s->ncols_node = -1;
    s->col_node = -1;
    return s;
}

void lat_epi_free(EpilogueSpec *spec) { free(spec); }

const char *lat_epi_error(const EpilogueSpec *spec) { return spec->err[0] ? spec->err : NULL; }

EpiContext lat_epi_context(const EpilogueSpec *spec) { return spec->ctx; }

static int add_node(EpilogueSpec *s, EpiNode n) {
    if (s->n_nodes >= EPI_MAX_NODES) return epi_fail(s, "epilogue has more than %d expression nodes", EPI_MAX_NODES);
    if (n.phase < 1) n.phase = 1;
    s->nodes[s->n_nodes] = n;
    return s->n_nodes++;
}

static int add_param(EpilogueSpec *s, const char *base, const char *suffix, EpiParamType type, const char *role) {
    if (s->n_params >= EPI_MAX_PARAMS) return epi_fail(s, "epilogue has more than %d kernel parameters", EPI_MAX_PARAMS);
    EpiParamDecl *p = &s->params[s->n_params];
    snprintf(p->name, sizeof(p->name), "epi_%s%s", base, suffix);
    p->type = type;
    p->role = role;
    return s->n_params++;
}

static bool valid_name(const char *name) {
    if (!name || !name[0] || strlen(name) >= EPI_NAME_LEN) return false;
    for (const char *p = name; *p; p++) {
        if (!(((*p | 32) >= 'a' && (*p | 32) <= 'z') || *p == '_' || (p != name && *p >= '0' && *p <= '9'))) return false;
    }
    return true;
}

/* Every input, output and reduction contributes a PTX parameter named after it */
static bool name_taken(const EpilogueSpec *s, const char *name) {
    for (int i = 0; i < s->n_inputs; i++) if (strcmp(s->inputs[i].name, name) == 0) return true;
    for (int i = 0; i < s->n_outs; i++) if (strcmp(s->outs[i].name, name) == 0) return true;
    for (int i = 0; i < s->n_reds; i++) if (strcmp(s->reds[i].name, name) == 0) return true;
    return false;
}

int lat_epi_acc(EpilogueSpec *s) {
    if (s->ctx != EPI_CTX_GEMM) return epi_fail(s, "the accumulator x only exists in a GEMM epilogue");
    if (s->acc_node < 0) {
        EpiNode n = { .kind = NODE_ACC, .varying = true, .reads_data = true };
        s->acc_node = add_node(s, n);
    }
    return s->acc_node;
}

int lat_epi_const(EpilogueSpec *s, float value) {
    for (int i = 0; i < s->n_nodes; i++) {
        if (s->nodes[i].kind == NODE_CONST && memcmp(&s->nodes[i].value, &value, sizeof(float)) == 0) return i;
    }
    EpiNode n = { .kind = NODE_CONST, .value = value };
    return add_node(s, n);
}

int lat_epi_ncols(EpilogueSpec *s) {
    if (s->ncols_node < 0) {
        EpiNode n = { .kind = NODE_NCOLS };
        s->ncols_node = add_node(s, n);
    }
    return s->ncols_node;
}

int lat_epi_col(EpilogueSpec *s) {
    if (s->col_node < 0) {
        EpiNode n = { .kind = NODE_COL, .varying = true };
        s->col_node = add_node(s, n);
    }
    return s->col_node;
}

int lat_epi_input(EpilogueSpec *s, const char *name, EpiInputKind kind, EpiDtype dtype) {
    if (!valid_name(name)) return epi_fail(s, "invalid input name '%s'", name ? name : "");
    if (name_taken(s, name)) return epi_fail(s, "name '%s' is declared twice", name);
    if (s->n_inputs >= EPI_MAX_INPUTS) return epi_fail(s, "epilogue has more than %d inputs", EPI_MAX_INPUTS);
    bool ok_dtype = false;
    switch (kind) {
    case EPI_IN_SCALAR: ok_dtype = dtype == EPI_DT_F32 || dtype == EPI_DT_U32; break;
    case EPI_IN_ROWVEC: ok_dtype = dtype == EPI_DT_F32 || dtype == EPI_DT_BF16 || dtype == EPI_DT_I32; break;
    case EPI_IN_COLVEC:
    case EPI_IN_MATRIX: ok_dtype = dtype == EPI_DT_F32 || dtype == EPI_DT_BF16; break;
    }
    if (!ok_dtype) return epi_fail(s, "input '%s': unsupported element type for this kind of input", name);
    EpiInput *in = &s->inputs[s->n_inputs];
    memset(in, 0, sizeof(*in));
    snprintf(in->name, sizeof(in->name), "%s", name);
    in->kind = kind;
    in->dtype = dtype;
    in->node = -1;
    in->param = add_param(s, name, "", kind == EPI_IN_SCALAR ? (dtype == EPI_DT_U32 ? EPI_PARAM_U32 : EPI_PARAM_F32) : EPI_PARAM_PTR,
                          kind == EPI_IN_SCALAR ? "scalar" : kind == EPI_IN_COLVEC ? "per-column vector [N]" :
                          kind == EPI_IN_ROWVEC ? "per-row vector [M]" : "matrix [M x N]");
    if (in->param < 0) return -1;
    int index = s->n_inputs++;
    if (dtype == EPI_DT_U32) return index;
    /* i32 rowvecs are column indices for pick, and also usable as (float) values, e.g. (== col tgt) */
    EpiNode n = { .kind = NODE_INPUT, .input = index, .varying = kind == EPI_IN_COLVEC || kind == EPI_IN_MATRIX,
                  .reads_data = kind == EPI_IN_MATRIX };
    in->node = add_node(s, n);
    if (in->node < 0) return -1;
    return dtype == EPI_DT_I32 ? index : in->node;
}

static int op_arity(EpiOp op) {
    switch (op) {
    case EPI_OP_NEG: case EPI_OP_ABS: case EPI_OP_SQRT: case EPI_OP_RSQRT: case EPI_OP_RCP:
    case EPI_OP_EXP: case EPI_OP_LOG: case EPI_OP_TANH: case EPI_OP_TANH_APPROX: case EPI_OP_BF16:
        return 1;
    case EPI_OP_FMA:
        return 3;
    case EPI_OP_SEL_LT: case EPI_OP_SEL_LE: case EPI_OP_SEL_GT: case EPI_OP_SEL_GE:
    case EPI_OP_SEL_EQ: case EPI_OP_SEL_NE:
        return 4;
    default:
        return 2;
    }
}

int lat_epi_op(EpilogueSpec *s, EpiOp op, int a, int b, int c, int d) {
    int args[4] = { a, b, c, d };
    int arity = op_arity(op);
    EpiNode n = { .kind = NODE_OP, .op = op, .arg = { -1, -1, -1, -1 } };
    for (int i = 0; i < arity; i++) {
        if (args[i] < 0 || args[i] >= s->n_nodes) return epi_fail(s, "operation operand %d is not a value", i + 1);
        n.arg[i] = args[i];
        n.varying |= s->nodes[args[i]].varying;
        n.reads_data |= s->nodes[args[i]].reads_data;
        if (s->nodes[args[i]].phase > n.phase) n.phase = s->nodes[args[i]].phase;
    }
    return add_node(s, n);
}

void lat_epi_out_opts_init(EpiOutOpts *o) {
    memset(o, 0, sizeof(*o));
    o->scale_mode = EPI_SCALE_FIXED;
    o->fixed_scale = 1.0f;
    o->amax_node = -1;
    o->rht_flag_input = -1;
    o->sr_seed_input = -1;
    o->index_input = -1;
}

static bool is_u32_scalar(const EpilogueSpec *s, int input) {
    return input >= 0 && input < s->n_inputs && s->inputs[input].kind == EPI_IN_SCALAR && s->inputs[input].dtype == EPI_DT_U32;
}

int lat_epi_rowreduce(EpilogueSpec *s, const char *name, EpiReduceOp op, int node);

int lat_epi_out(EpilogueSpec *s, const char *name, EpiFormat fmt, int node, const EpiOutOpts *opts) {
    if (!valid_name(name)) return epi_fail(s, "invalid output name '%s'", name ? name : "");
    if (name_taken(s, name)) return epi_fail(s, "name '%s' is declared twice", name);
    if (s->n_outs >= EPI_MAX_OUTPUTS) return epi_fail(s, "epilogue has more than %d outputs", EPI_MAX_OUTPUTS);
    if (node < 0 || node >= s->n_nodes) return epi_fail(s, "output '%s' has no value", name);
    EpiOutOpts o;
    if (opts) o = *opts;
    else {
        lat_epi_out_opts_init(&o);
        if (fmt == EPI_FMT_NVFP4) o.fixed_scale = 0.375f;
    }
    const EpiNode *n = &s->nodes[node];
    if (fmt == EPI_FMT_ROW) {
        if (s->ctx != EPI_CTX_ROWS) return epi_fail(s, "output '%s': per-row outputs need a fused row kernel (a GEMM tile sees part of a row)", name);
        if (n->varying) return epi_fail(s, "output '%s': a per-row output needs a per-row value (use a row reduction)", name);
    }
    if (o.accumulate && fmt != EPI_FMT_F32 && fmt != EPI_FMT_BF16) return epi_fail(s, "output '%s': accumulate works for f32 and bf16 outputs", name);
    if (fmt == EPI_FMT_FP8 || fmt == EPI_FMT_NVFP4) {
        if (o.scale_mode == EPI_SCALE_FIXED && !(o.fixed_scale > 0.0f && isfinite(o.fixed_scale)))
            return epi_fail(s, "output '%s': the fixed scale must be a positive number", name);
        if (o.scale_mode == EPI_SCALE_ROWWISE && fmt != EPI_FMT_FP8) return epi_fail(s, "output '%s': rowwise scaling is for fp8 outputs", name);
        if (o.scale_mode == EPI_SCALE_ROWWISE && s->ctx != EPI_CTX_ROWS)
            return epi_fail(s, "output '%s': a rowwise fp8 scale needs the whole row's absmax, which a GEMM tile does not see; use (scale tensor) or a fused row kernel", name);
    }
    if (fmt == EPI_FMT_NVFP4) {
        if (o.rht_flag_input >= 0 && !is_u32_scalar(s, o.rht_flag_input)) return epi_fail(s, "output '%s': the RHT flag must be a u32 scalar", name);
        if (o.sr_seed_input >= 0 && !is_u32_scalar(s, o.sr_seed_input)) return epi_fail(s, "output '%s': the SR seed must be a u32 scalar", name);
    }
    if (fmt == EPI_FMT_PICK) {
        int ix = o.index_input;
        if (ix < 0 || ix >= s->n_inputs || s->inputs[ix].kind != EPI_IN_ROWVEC || s->inputs[ix].dtype != EPI_DT_I32)
            return epi_fail(s, "output '%s': pick needs an i32 rowvec of column indices", name);
    }
    if ((fmt == EPI_FMT_FP8 || fmt == EPI_FMT_NVFP4 || fmt == EPI_FMT_F32 || fmt == EPI_FMT_BF16 || fmt == EPI_FMT_PICK) &&
        !n->varying && s->ctx == EPI_CTX_ROWS)
        return epi_fail(s, "output '%s': value is the same for the whole row; use (rowout ...)", name);

    EpiOutput *out = &s->outs[s->n_outs];
    memset(out, 0, sizeof(*out));
    snprintf(out->name, sizeof(out->name), "%s", name);
    out->fmt = fmt;
    out->node = node;
    out->o = o;
    out->amax_reduce = -1;
    switch (fmt) {
    case EPI_FMT_NVFP4:
        out->param = add_param(s, name, "_q", EPI_PARAM_PTR, "nvfp4 e2m1 pairs [M x N/2] bytes");
        add_param(s, name, "_s", EPI_PARAM_PTR, "nvfp4 ue4m3 block scales [M x N/16] bytes");
        add_param(s, name, "_scale", EPI_PARAM_PTR, o.scale_mode == EPI_SCALE_TENSOR ? "nvfp4 tensor d_scale (read)" : "nvfp4 d_scale (written if non-null)");
        break;
    case EPI_FMT_FP8:
        out->param = add_param(s, name, "", EPI_PARAM_PTR, "fp8 e4m3 [M x N] bytes");
        if (o.scale_mode != EPI_SCALE_FIXED)
            add_param(s, name, "_scale", EPI_PARAM_PTR, o.scale_mode == EPI_SCALE_TENSOR ? "fp8 tensor scale (read)" : "fp8 row scales [M] (written)");
        break;
    case EPI_FMT_F32: out->param = add_param(s, name, "", EPI_PARAM_PTR, "f32 [M x N]"); break;
    case EPI_FMT_BF16: out->param = add_param(s, name, "", EPI_PARAM_PTR, "bf16 [M x N]"); break;
    case EPI_FMT_ROW: out->param = add_param(s, name, "", EPI_PARAM_PTR, "f32 per row [M]"); break;
    case EPI_FMT_PICK: out->param = add_param(s, name, "", EPI_PARAM_PTR, "f32 per row [M] at column idx[row]"); break;
    }
    if (s->err[0]) return -1;
    int index = s->n_outs++;
    if (fmt == EPI_FMT_FP8 && o.scale_mode == EPI_SCALE_ROWWISE) {
        /* The scale needs the row absmax first: a hidden reduction one pass earlier */
        char hidden[EPI_NAME_LEN];
        snprintf(hidden, sizeof(hidden), "_amax%d", index);
        int amax_of = o.amax_node >= 0 ? o.amax_node : node;
        int stat = lat_epi_rowreduce(s, hidden, EPI_RED_ABSMAX, amax_of);
        if (stat < 0) return -1;
        s->outs[index].amax_reduce = s->nodes[stat].reduce;
    }
    return index;
}

int lat_epi_rowreduce(EpilogueSpec *s, const char *name, EpiReduceOp op, int node) {
    bool hidden = name && name[0] == '_';
    if (!hidden && !valid_name(name)) return epi_fail(s, "invalid reduction name '%s'", name ? name : "");
    if (name_taken(s, name)) return epi_fail(s, "name '%s' is declared twice", name);
    if (s->n_reds >= EPI_MAX_REDUCE) return epi_fail(s, "epilogue has more than %d row reductions", EPI_MAX_REDUCE);
    if (node < 0 || node >= s->n_nodes) return epi_fail(s, "reduction '%s' has no value", name);
    if (!s->nodes[node].varying) return epi_fail(s, "reduction '%s': the value is the same for every column of a row", name);
    EpiReduce *r = &s->reds[s->n_reds];
    memset(r, 0, sizeof(*r));
    snprintf(r->name, sizeof(r->name), "%s", name);
    r->op = op;
    r->node = node;
    r->param = -1;
    r->stat_node = -1;
    int index = s->n_reds++;
    if (s->ctx == EPI_CTX_GEMM) {
        r->param = add_param(s, name, "", EPI_PARAM_PTR, op == EPI_RED_LSE ? "row partials (max, sumexp) [M x n_col_tiles x 2]" : "row partials [M x n_col_tiles]");
        return r->param < 0 ? -1 : index;
    }
    EpiNode n = { .kind = NODE_ROWSTAT, .reduce = index, .phase = s->nodes[node].phase + 1 };
    if (n.phase > EPI_MAX_PASSES) return epi_fail(s, "reduction '%s': more than %d levels of dependent row reductions", name, EPI_MAX_PASSES - 1);
    r->stat_node = add_node(s, n);
    return r->stat_node;
}

/* ------------------------------------------------------------------------------------- */
/* Facts                                                                                  */
/* ------------------------------------------------------------------------------------- */

int lat_epi_param_count(const EpilogueSpec *spec) { return spec->n_params; }

EpiParamInfo lat_epi_param(const EpilogueSpec *spec, int index) {
    EpiParamInfo info = { 0 };
    if (index < 0 || index >= spec->n_params) return info;
    info.name = spec->params[index].name;
    info.type = spec->params[index].type;
    info.role = spec->params[index].role;
    return info;
}

int lat_epi_col_multiple(const EpilogueSpec *spec) {
    for (int i = 0; i < spec->n_outs; i++) if (spec->outs[i].fmt == EPI_FMT_NVFP4) return 16;
    return 1;
}

int lat_epi_reduce_count(const EpilogueSpec *spec) { return spec->n_reds; }
int lat_epi_reduce_floats_per_slot(const EpilogueSpec *spec, int r) { return spec->reds[r].op == EPI_RED_LSE ? 2 : 1; }
EpiReduceOp lat_epi_reduce_op(const EpilogueSpec *spec, int r) { return spec->reds[r].op; }

static bool node_uses_acc(const EpilogueSpec *s, int n) {
    const EpiNode *nd = &s->nodes[n];
    if (nd->kind == NODE_ACC) return true;
    if (nd->kind != NODE_OP) return false;
    for (int i = 0; i < 4; i++) if (nd->arg[i] >= 0 && node_uses_acc(s, nd->arg[i])) return true;
    return false;
}

/* f(x) with f(a + b) = f(a) + f(b): x, sums and differences of such terms, and products with (or
 * quotients by) factors that do not involve x, such as a column or row scale. */
static bool node_linear_in_acc(const EpilogueSpec *s, int n) {
    const EpiNode *nd = &s->nodes[n];
    if (nd->kind == NODE_ACC) return true;
    if (nd->kind != NODE_OP) return false;
    int a = nd->arg[0], b = nd->arg[1];
    switch (nd->op) {
    case EPI_OP_NEG: return node_linear_in_acc(s, a);
    case EPI_OP_ADD: case EPI_OP_SUB: return node_linear_in_acc(s, a) && node_linear_in_acc(s, b);
    case EPI_OP_MUL:
        return (node_linear_in_acc(s, a) && !node_uses_acc(s, b)) || (node_linear_in_acc(s, b) && !node_uses_acc(s, a));
    case EPI_OP_DIV: case EPI_OP_DIV_FAST: return node_linear_in_acc(s, a) && !node_uses_acc(s, b);
    default: return false;
    }
}

/* Split-K runs the epilogue once per K slice on partial sums, so every output must add up across
 * slices: f32 with accumulate (red.global.add, as the existing split-K GEMMs) of a value linear in
 * x. Plain stores (the last slice wins), narrow formats (rounding is not additive), a bias (added
 * once per slice) and row reductions are not. */
bool lat_epi_is_linear(const EpilogueSpec *spec) {
    if (spec->n_reds > 0 || spec->n_outs == 0) return false;
    for (int i = 0; i < spec->n_outs; i++) {
        const EpiOutput *o = &spec->outs[i];
        if (o->fmt != EPI_FMT_F32 || !o->o.accumulate || !node_linear_in_acc(spec, o->node)) return false;
    }
    return true;
}

/* ------------------------------------------------------------------------------------- */
/* Planning                                                                               */
/* ------------------------------------------------------------------------------------- */

/* Whether pass p reloads a value computed in an earlier pass from shared memory (staged there by
 * that pass) or recomputes it from the inputs. Values built only from column indices, column
 * vectors and row values (a one-hot mask, a bias) are always recomputed. Values that read row data
 * are recomputed only while no output has been stored yet: an output may overwrite its own input
 * (AdamW updates w in place), and a re-read after that store would see the new value. Recomputing
 * needs no shared memory, so cross-entropy over a 128K-column vocabulary works. */
static bool staged_in_pass(const EpilogueSpec *s, const EpiPlan *pl, int n, int pass) {
    return s->nodes[n].reads_data && pl->stores_before[pass];
}

static void mark_uniform(const EpilogueSpec *s, EpiPlan *pl, int n) {
    if (pl->uniform_needed[n]) return;
    pl->uniform_needed[n] = true;
    for (int i = 0; i < 4; i++) if (s->nodes[n].kind == NODE_OP && s->nodes[n].arg[i] >= 0) mark_uniform(s, pl, s->nodes[n].arg[i]);
}

static void mark_needed(const EpilogueSpec *s, EpiPlan *pl, int n, int pass) {
    const EpiNode *nd = &s->nodes[n];
    if (!nd->varying) { mark_uniform(s, pl, n); return; }
    if (nd->phase < pass && staged_in_pass(s, pl, n, pass)) {
        pl->from_stash[pass][n] = true;
        if (pl->stash_slot[n] < 0) pl->stash_slot[n] = pl->n_stash++;
        return;
    }
    if (pl->eval[pass][n]) return;
    pl->eval[pass][n] = true;
    pl->varying_used[n] = true;
    if (nd->kind == NODE_OP) {
        for (int i = 0; i < 4; i++) if (nd->arg[i] >= 0) mark_needed(s, pl, nd->arg[i], pass);
    }
}

static void plan_spec(const EpilogueSpec *s, EpiPlan *pl) {
    memset(pl, 0, sizeof(*pl));
    for (int i = 0; i < EPI_MAX_NODES; i++) pl->stash_slot[i] = -1;
    pl->n_passes = 1;
    for (int r = 0; r < s->n_reds; r++) {
        pl->red_pass[r] = s->ctx == EPI_CTX_ROWS ? s->nodes[s->reds[r].node].phase : 1;
        if (pl->red_pass[r] > pl->n_passes) pl->n_passes = pl->red_pass[r];
    }
    for (int o = 0; o < s->n_outs; o++) {
        int pass = s->ctx == EPI_CTX_ROWS ? s->nodes[s->outs[o].node].phase : 1;
        if (s->outs[o].amax_reduce >= 0) {
            int scale_phase = s->nodes[s->reds[s->outs[o].amax_reduce].stat_node].phase;
            if (scale_phase > pass) pass = scale_phase;
        }
        pl->out_pass[o] = pass;
        if (pass > pl->n_passes) pl->n_passes = pass;
    }
    for (int p = 1; p <= pl->n_passes; p++) {
        for (int o = 0; o < s->n_outs; o++) pl->stores_before[p] |= pl->out_pass[o] < p;
    }
    /* Later passes first: a value they reload from the stash must be computed (and stored) in its
     * own, earlier pass, which is then planned with that extra root. */
    for (int p = pl->n_passes; p >= 1; p--) {
        for (int o = 0; o < s->n_outs; o++) {
            if (pl->out_pass[o] != p) continue;
            mark_needed(s, pl, s->outs[o].node, p);
        }
        for (int r = 0; r < s->n_reds; r++) if (pl->red_pass[r] == p) mark_needed(s, pl, s->reds[r].node, p);
        for (int n = 0; n < s->n_nodes; n++) {
            if (pl->stash_slot[n] >= 0 && s->nodes[n].phase == p) mark_needed(s, pl, n, p);
        }
    }
}

/* ------------------------------------------------------------------------------------- */
/* PTX helpers                                                                            */
/* ------------------------------------------------------------------------------------- */

#define P(...) fprintf(f, __VA_ARGS__)

static const char *f32_imm(float v, char buf[16]) {
    uint32_t bits;
    memcpy(&bits, &v, 4);
    snprintf(buf, 16, "0f%08X", bits);
    return buf;
}

/* Register (or immediate) holding node n for element k of the fragment */
static const char *nreg(const EpilogueSpec *s, int n, int k, char buf[24]) {
    if (s->nodes[n].varying) snprintf(buf, 24, "%%epv%d_%d", n, k);
    else snprintf(buf, 24, "%%epu%d", n);
    return buf;
}

static const char *preg(const EpilogueSpec *s, int param, char buf[24]) {
    const char *pfx = s->params[param].type == EPI_PARAM_PTR ? "epp" : s->params[param].type == EPI_PARAM_F32 ? "epf" : "epw";
    snprintf(buf, 24, "%%%s%d", pfx, param);
    return buf;
}

static int dtype_size(EpiDtype dt) { return dt == EPI_DT_BF16 ? 2 : 4; }

static void emit_op(FILE *f, const EpilogueSpec *s, int n, int k) {
    const EpiNode *nd = &s->nodes[n];
    char d[24], a[24], b[24], c[24], e[24];
    nreg(s, n, k, d);
    if (nd->arg[0] >= 0) nreg(s, nd->arg[0], k, a);
    if (nd->arg[1] >= 0) nreg(s, nd->arg[1], k, b);
    if (nd->arg[2] >= 0) nreg(s, nd->arg[2], k, c);
    if (nd->arg[3] >= 0) nreg(s, nd->arg[3], k, e);
    static const char *const cmp[] = { "lt", "le", "gt", "ge", "eq", "ne" };
    /* add/sub/mul are written without a rounding modifier, as in the hand-written kernels, so ptxas
     * applies the same mul+add contraction and the outputs match them bit for bit; spell (fma ...)
     * for an explicit single rounding. */
    switch (nd->op) {
    case EPI_OP_ADD: P("    add.f32 %s, %s, %s;\n", d, a, b); break;
    case EPI_OP_SUB: P("    sub.f32 %s, %s, %s;\n", d, a, b); break;
    case EPI_OP_MUL: P("    mul.f32 %s, %s, %s;\n", d, a, b); break;
    case EPI_OP_DIV: P("    div.rn.f32 %s, %s, %s;\n", d, a, b); break;
    case EPI_OP_DIV_FAST: P("    div.approx.f32 %s, %s, %s;\n", d, a, b); break;
    case EPI_OP_MAX: P("    max.f32 %s, %s, %s;\n", d, a, b); break;
    case EPI_OP_MIN: P("    min.f32 %s, %s, %s;\n", d, a, b); break;
    case EPI_OP_FMA: P("    fma.rn.f32 %s, %s, %s, %s;\n", d, a, b, c); break;
    case EPI_OP_NEG: P("    neg.f32 %s, %s;\n", d, a); break;
    case EPI_OP_ABS: P("    abs.f32 %s, %s;\n", d, a); break;
    case EPI_OP_SQRT: P("    sqrt.approx.f32 %s, %s;\n", d, a); break;
    case EPI_OP_RSQRT: P("    rsqrt.approx.ftz.f32 %s, %s;\n", d, a); break;
    case EPI_OP_RCP: P("    rcp.approx.ftz.f32 %s, %s;\n", d, a); break;
    case EPI_OP_EXP: P("    mul.f32 %s, %s, 0f3FB8AA3B; ex2.approx.ftz.f32 %s, %s;\n", d, a, d, d); break;
    case EPI_OP_LOG: P("    lg2.approx.ftz.f32 %s, %s; mul.f32 %s, %s, 0f3F317218;\n", d, a, d, d); break;
    case EPI_OP_TANH:
        /* 1 - 2 / (e^2x + 1): ~1e-7 absolute error, where tanh.approx has 2^-11 relative error,
         * which a softcap of 30 turns into 1e-2 on the logits. e^2x = inf gives 1, 0 gives -1. */
        P("    mul.f32 %s, %s, 0f4038AA3B; ex2.approx.ftz.f32 %s, %s; add.f32 %s, %s, 0f3F800000;\n"
          "    rcp.approx.ftz.f32 %s, %s; fma.rn.f32 %s, %s, 0fC0000000, 0f3F800000;\n", d, a, d, d, d, d, d, d, d, d);
        break;
    case EPI_OP_TANH_APPROX: P("    tanh.approx.f32 %s, %s;\n", d, a); break;
    case EPI_OP_BF16: P("    { .reg .b16 h; cvt.rn.bf16.f32 h, %s; cvt.f32.bf16 %s, h; }\n", a, d); break;
    case EPI_OP_SEL_LT: case EPI_OP_SEL_LE: case EPI_OP_SEL_GT:
    case EPI_OP_SEL_GE: case EPI_OP_SEL_EQ: case EPI_OP_SEL_NE:
        P("    { .reg .pred q; setp.%s.f32 q, %s, %s; selp.f32 %s, %s, %s, q; }\n",
          cmp[nd->op - EPI_OP_SEL_LT], a, b, d, c, e);
        break;
    }
}

/* ------------------------------------------------------------------------------------- */
/* Declarations and prologue                                                              */
/* ------------------------------------------------------------------------------------- */

static void emit_param_list(FILE *f, const EpilogueSpec *s, bool leading_comma) {
    for (int i = 0; i < s->n_params; i++) {
        const char *ty = s->params[i].type == EPI_PARAM_PTR ? ".u64" : s->params[i].type == EPI_PARAM_F32 ? ".f32" : ".u32";
        P("%s\n    .param %s %s", (i > 0 || leading_comma) ? "," : "", ty, s->params[i].name);
    }
}

void lat_epi_emit_param_decls(FILE *f, const EpilogueSpec *spec) { emit_param_list(f, spec, true); }

static void emit_first_thread_pred(FILE *f, const char *pred) {
    P("    {\n"
      "        .reg .u32 t, u;\n"
      "        mov.u32 t, %%ctaid.x; mov.u32 u, %%ctaid.y; or.b32 t, t, u; mov.u32 u, %%ctaid.z; or.b32 t, t, u;\n"
      "        mov.u32 u, %%tid.x; or.b32 t, t, u; mov.u32 u, %%tid.y; or.b32 t, t, u; mov.u32 u, %%tid.z; or.b32 t, t, u;\n"
      "        setp.eq.u32 %s, t, 0;\n"
      "    }\n", pred);
}

static void emit_decls_and_prologue(FILE *f, const EpilogueSpec *s, const EpiPlan *pl) {
    char buf[24], imm[16];
    P("    // ---- epilogue prologue ----\n");
    for (int i = 0; i < s->n_params; i++) {
        const char *ty = s->params[i].type == EPI_PARAM_PTR ? ".u64" : s->params[i].type == EPI_PARAM_F32 ? ".f32" : ".u32";
        P("    .reg %s %s;\n", ty, preg(s, i, buf));
    }
    for (int n = 0; n < s->n_nodes; n++) {
        if (s->nodes[n].varying) {
            if (pl->varying_used[n] || pl->stash_slot[n] >= 0) P("    .reg .f32 %%epv%d_<4>;\n", n);
        } else if (pl->uniform_needed[n]) {
            P("    .reg .f32 %%epu%d;\n", n);
        }
    }
    P("    .reg .pred %%epk<4>, %%epkr, %%epkv, %%epkt, %%epkq;\n"
      "    .reg .u32 %%epr<12>;\n"
      "    .reg .u64 %%epa<6>, %%epo;\n"
      "    .reg .f32 %%ept<16>;\n"
      "    .reg .b16 %%eph<6>;\n"
      "    .reg .b32 %%epb<6>;\n"
      "    .reg .b8 %%epc<2>;\n");
    for (int r = 0; r < s->n_reds; r++) P("    .reg .f32 %%epacc%d, %%epacs%d, %%epred%d, %%epres%d;\n", r, r, r, r);
    for (int o = 0; o < s->n_outs; o++) {
        const EpiOutput *out = &s->outs[o];
        if (out->fmt == EPI_FMT_NVFP4) P("    .reg .f32 %%epnvi%d, %%epnvs%d;\n", o, o);
        if (out->fmt == EPI_FMT_FP8) P("    .reg .f32 %%ep8i%d;\n", o);
        if (out->fmt == EPI_FMT_PICK) P("    .reg .u32 %%eppk%d;\n", o);
        P("    .reg .pred %%epnz%d;\n", o);
    }
    for (int i = 0; i < s->n_params; i++) {
        const char *ty = s->params[i].type == EPI_PARAM_PTR ? ".u64" : s->params[i].type == EPI_PARAM_F32 ? ".f32" : ".u32";
        P("    ld.param%s %s, [%s];\n", ty, preg(s, i, buf), s->params[i].name);
    }
    for (int n = 0; n < s->n_nodes; n++) {
        const EpiNode *nd = &s->nodes[n];
        if (!pl->uniform_needed[n]) continue;
        if (nd->kind == NODE_CONST) P("    mov.f32 %%epu%d, %s;\n", n, f32_imm(nd->value, imm));
        if (nd->kind == NODE_INPUT && s->inputs[nd->input].kind == EPI_IN_SCALAR)
            P("    mov.f32 %%epu%d, %s;\n", n, preg(s, s->inputs[nd->input].param, buf));
    }
    for (int o = 0; o < s->n_outs; o++) {
        const EpiOutput *out = &s->outs[o];
        int ptr = out->param;
        P("    setp.ne.u64 %%epnz%d, %s, 0;\n", o, preg(s, ptr, buf));
        if (out->fmt == EPI_FMT_NVFP4) {
            char sp[24];
            preg(s, ptr + 2, sp);
            if (out->o.scale_mode == EPI_SCALE_TENSOR) {
                /* Same arithmetic as lat_quant_nvfp4: block scale = amax / scale, S_tensor = scale / 6 */
                P("    ld.global.nc.f32 %%ept0, [%s];\n"
                  "    max.f32 %%ept0, %%ept0, 0f2B8CBCCC;\n"
                  "    mul.f32 %%epnvs%d, %%ept0, 0f3E2AAAAB;\n"
                  "    rcp.approx.ftz.f32 %%epnvi%d, %%ept0;\n", sp, o, o);
            } else {
                /* Fixed d_scale = 6 * S_tensor, the convention of lat_rmsnorm_nvfp4 (0.375) and
                 * lat_relu2_nvfp4 (0.75); the consuming GEMM reads it back from _scale. */
                float dsc = out->o.fixed_scale;
                char i1[16], i2[16], i3[16];
                P("    mov.f32 %%epnvi%d, %s;\n", o, f32_imm((float)(1.0 / (double)dsc), i1));
                P("    mov.f32 %%epnvs%d, %s;\n", o, f32_imm((float)((double)dsc / 6.0), i2));
                emit_first_thread_pred(f, "%epkt");
                P("    setp.ne.u64 %%epkq, %s, 0; and.pred %%epkt, %%epkt, %%epkq;\n"
                  "    @%%epkt st.global.f32 [%s], %s;\n", sp, sp, f32_imm(dsc, i3));
            }
        } else if (out->fmt == EPI_FMT_FP8) {
            if (out->o.scale_mode == EPI_SCALE_TENSOR) {
                /* Same as lat_f32_to_fp8_scaled */
                P("    ld.global.nc.f32 %%ept0, [%s];\n"
                  "    max.f32 %%ept0, %%ept0, 0f2B8CBCCC;\n"
                  "    rcp.approx.f32 %%ep8i%d, %%ept0;\n", preg(s, ptr + 1, buf), o);
            } else if (out->o.scale_mode == EPI_SCALE_FIXED) {
                P("    mov.f32 %%ep8i%d, %s;\n", o, f32_imm((float)(1.0 / (double)out->o.fixed_scale), imm));
            }
        }
    }
    for (int r = 0; r < s->n_reds; r++) P("    mov.f32 %%epred%d, 0f00000000; mov.f32 %%epres%d, 0f00000000;\n", r, r);
    P("    // ---- end epilogue prologue ----\n");
}

void lat_epi_emit_prologue(FILE *f, const EpilogueSpec *spec) {
    EpiPlan *pl = (EpiPlan *)malloc(sizeof(EpiPlan));
    if (!pl) return;
    plan_spec(spec, pl);
    emit_decls_and_prologue(f, spec, pl);
    free(pl);
}

/* ------------------------------------------------------------------------------------- */
/* Per-row (uniform) evaluation                                                           */
/* ------------------------------------------------------------------------------------- */

typedef struct {
    const char *row;      /* u32: global row */
    const char *row_ok;   /* pred: row is real (in bounds and in the tile) */
    const char *ncols;    /* u32: N */
    const char *tid0;     /* pred: this thread writes per-row results (ROWS) */
    int pass;             /* ROWS: evaluate uniform nodes of this phase; GEMM: 1 */
} RowCtx;

static void emit_rowstat(FILE *f, const EpilogueSpec *s, int n) {
    int r = s->nodes[n].reduce;
    if (s->reds[r].op == EPI_RED_LSE)
        P("    lg2.approx.ftz.f32 %%ept0, %%epres%d; fma.rn.f32 %%epu%d, %%ept0, 0f3F317218, %%epred%d;\n", r, n, r);
    else
        P("    mov.f32 %%epu%d, %%epred%d;\n", n, r);
}

static void emit_uniform_nodes(FILE *f, const EpilogueSpec *s, const EpiPlan *pl, const RowCtx *rc) {
    char buf[24];
    for (int n = 0; n < s->n_nodes; n++) {
        const EpiNode *nd = &s->nodes[n];
        if (nd->varying || !pl->uniform_needed[n]) continue;
        if (s->ctx == EPI_CTX_ROWS && nd->phase != rc->pass) continue;
        switch (nd->kind) {
        case NODE_CONST:
        case NODE_ACC:
        case NODE_COL:
            break;
        case NODE_NCOLS:
            P("    cvt.rn.f32.u32 %%epu%d, %s;\n", n, rc->ncols);
            break;
        case NODE_ROWSTAT:
            emit_rowstat(f, s, n);
            break;
        case NODE_INPUT: {
            const EpiInput *in = &s->inputs[nd->input];
            if (in->kind != EPI_IN_ROWVEC) break; /* scalars are loaded by the prologue */
            P("    mov.f32 %%epu%d, 0f00000000;\n", n);
            P("    mul.wide.u32 %%epa0, %s, %d; add.u64 %%epa0, %s, %%epa0;\n", rc->row, dtype_size(in->dtype), preg(s, in->param, buf));
            if (in->dtype == EPI_DT_BF16)
                P("    @%s ld.global.nc.b16 %%eph0, [%%epa0]; @%s cvt.f32.bf16 %%epu%d, %%eph0;\n", rc->row_ok, rc->row_ok, n);
            else if (in->dtype == EPI_DT_I32)
                P("    @%s ld.global.nc.s32 %%epr1, [%%epa0]; @%s cvt.rn.f32.s32 %%epu%d, %%epr1;\n", rc->row_ok, rc->row_ok, n);
            else
                P("    @%s ld.global.nc.f32 %%epu%d, [%%epa0];\n", rc->row_ok, n);
            break;
        }
        case NODE_OP:
            emit_op(f, s, n, 0);
            break;
        }
    }
    /* Per-row setup of outputs stored in this pass */
    for (int o = 0; o < s->n_outs; o++) {
        const EpiOutput *out = &s->outs[o];
        if (s->ctx == EPI_CTX_ROWS && pl->out_pass[o] != rc->pass) continue;
        if (out->fmt == EPI_FMT_PICK) {
            const EpiInput *ix = &s->inputs[out->o.index_input];
            P("    mov.u32 %%eppk%d, 0xFFFFFFFF;\n"
              "    mul.wide.u32 %%epa0, %s, 4; add.u64 %%epa0, %s, %%epa0;\n"
              "    @%s ld.global.nc.u32 %%eppk%d, [%%epa0];\n", o, rc->row, preg(s, ix->param, buf), rc->row_ok, o);
        } else if (out->fmt == EPI_FMT_FP8 && out->o.scale_mode == EPI_SCALE_ROWWISE) {
            /* As lat_rmsnorm_fp8_bf16: scale = max(amax / 448, 1e-12), stored per row */
            int r = out->amax_reduce;
            P("    mul.f32 %%ept0, %%epred%d, 0f3B124925; max.f32 %%ept0, %%ept0, 0f2B8CBCCC;\n", r);
            P("    mul.wide.u32 %%epa0, %s, 4; add.u64 %%epa0, %s, %%epa0;\n", rc->row, preg(s, out->param + 1, buf));
            P("    and.pred %%epkt, %s, %s;\n"
              "    @%%epkt st.global.f32 [%%epa0], %%ept0;\n"
              "    rcp.approx.ftz.f32 %%ep8i%d, %%ept0;\n", rc->tid0, rc->row_ok, o);
        } else if (out->fmt == EPI_FMT_ROW) {
            char v[24];
            P("    mul.wide.u32 %%epa0, %s, 4; add.u64 %%epa0, %s, %%epa0;\n", rc->row, preg(s, out->param, buf));
            P("    and.pred %%epkt, %s, %s; and.pred %%epkt, %%epkt, %%epnz%d;\n"
              "    @%%epkt st.global.f32 [%%epa0], %s;\n", rc->tid0, rc->row_ok, o, nreg(s, out->node, 0, v));
        }
    }
}

/* ------------------------------------------------------------------------------------- */
/* Fragment: 4 consecutive columns of one row                                             */
/* ------------------------------------------------------------------------------------- */

typedef struct {
    const char *row, *col;      /* u32 */
    const char *nrows, *ncols;  /* u32 */
    const char *row_in_tile;    /* pred or NULL: the tile row exists (GEMM tiles smaller than a pass) */
    const char *acc[4];         /* GEMM: f32 accumulator values */
    const char *stash;          /* ROWS: u32 shared address of the stash */
    int pass;
    const char *lbl;
} FragCtx;

/* Branches to `scalar_lbl` unless all 4 elements are in bounds and N % 4 == 0 (aligned vectors) */
static void emit_vec_branch(FILE *f, const char *scalar_lbl) { P("    @!%%epkv bra %s;\n", scalar_lbl); }

static void emit_matrix_load(FILE *f, const EpilogueSpec *s, int n, const FragCtx *fc, int idx) {
    const EpiInput *in = &s->inputs[s->nodes[n].input];
    char base[24], r[4][24];
    preg(s, in->param, base);
    for (int k = 0; k < 4; k++) nreg(s, n, k, r[k]);
    bool colvec = in->kind == EPI_IN_COLVEC;
    int esz = dtype_size(in->dtype);
    /* colvec: index col; matrix: index row * N + col. Plain ld.global for matrices: an output may
     * alias the input (in-place update), which rules out the non-coherent path. */
    const char *ld = colvec ? "ld.global.nc" : "ld.global";
    if (colvec) P("    cvt.u64.u32 %%epa1, %s; mul.lo.u64 %%epa1, %%epa1, %d; add.u64 %%epa1, %s, %%epa1;\n", fc->col, esz, base);
    else P("    mul.lo.u64 %%epa1, %%epo, %d; add.u64 %%epa1, %s, %%epa1;\n", esz, base);
    char sl[64], dl[64];
    snprintf(sl, sizeof(sl), "%s_ld%d_s", fc->lbl, idx);
    snprintf(dl, sizeof(dl), "%s_ld%d_d", fc->lbl, idx);
    emit_vec_branch(f, sl);
    if (in->dtype == EPI_DT_F32) {
        P("    %s.v4.f32 {%s, %s, %s, %s}, [%%epa1];\n", ld, r[0], r[1], r[2], r[3]);
    } else {
        P("    %s.v2.b32 {%%epb0, %%epb1}, [%%epa1];\n"
          "    mov.b32 {%%eph0, %%eph1}, %%epb0; mov.b32 {%%eph2, %%eph3}, %%epb1;\n"
          "    cvt.f32.bf16 %s, %%eph0; cvt.f32.bf16 %s, %%eph1; cvt.f32.bf16 %s, %%eph2; cvt.f32.bf16 %s, %%eph3;\n",
          ld, r[0], r[1], r[2], r[3]);
    }
    P("    bra %s;\n%s:\n", dl, sl);
    for (int k = 0; k < 4; k++) {
        P("    mov.f32 %s, 0f00000000;\n", r[k]);
        if (in->dtype == EPI_DT_F32) P("    @%%epk%d %s.f32 %s, [%%epa1+%d];\n", k, ld, r[k], 4 * k);
        else P("    @%%epk%d %s.b16 %%eph0, [%%epa1+%d]; @%%epk%d cvt.f32.bf16 %s, %%eph0;\n", k, ld, 2 * k, k, r[k]);
    }
    P("%s:\n", dl);
}

static void emit_stash_addr(FILE *f, const FragCtx *fc, int slot) {
    /* stash + (slot * N + col) * 4; ROWS requires N % 4 == 0, so v4 accesses are aligned */
    P("    mad.lo.u32 %%epr0, %s, %d, %s; shl.b32 %%epr0, %%epr0, 2; add.u32 %%epr0, %%epr0, %s;\n",
      fc->ncols, slot, fc->col, fc->stash);
}

static void emit_reduce_accumulate(FILE *f, const EpilogueSpec *s, int r) {
    const EpiReduce *rd = &s->reds[r];
    char v[4][24];
    for (int k = 0; k < 4; k++) nreg(s, rd->node, k, v[k]);
    switch (rd->op) {
    case EPI_RED_SUM:
        for (int k = 0; k < 4; k++) P("    @%%epk%d add.f32 %%epacc%d, %%epacc%d, %s;\n", k, r, r, v[k]);
        break;
    case EPI_RED_SUMSQ: /* fma order of lat_rmsnorm_nvfp4: element 0..3 into the running sum */
        for (int k = 0; k < 4; k++) P("    @%%epk%d fma.rn.f32 %%epacc%d, %s, %s, %%epacc%d;\n", k, r, v[k], v[k], r);
        break;
    case EPI_RED_MAX:
        for (int k = 0; k < 4; k++) P("    @%%epk%d max.f32 %%epacc%d, %%epacc%d, %s;\n", k, r, r, v[k]);
        break;
    case EPI_RED_ABSMAX:
        for (int k = 0; k < 4; k++) P("    abs.f32 %%ept%d, %s;\n", k, v[k]);
        P("    @!%%epk1 mov.f32 %%ept1, 0f00000000; @!%%epk2 mov.f32 %%ept2, 0f00000000; @!%%epk3 mov.f32 %%ept3, 0f00000000;\n"
          "    @!%%epk0 mov.f32 %%ept0, 0f00000000;\n"
          "    max.f32 %%ept0, %%ept0, %%ept1; max.f32 %%ept2, %%ept2, %%ept3; max.f32 %%ept0, %%ept0, %%ept2;\n"
          "    max.f32 %%epacc%d, %%epacc%d, %%ept0;\n", r, r);
        break;
    case EPI_RED_LSE:
        /* online: m' = max(m, max_k v_k); s' = s * e^(m - m') + sum_k e^(v_k - m') */
        for (int k = 0; k < 4; k++) P("    selp.f32 %%ept%d, %s, 0fFF7FFFFF, %%epk%d;\n", k, v[k], k);
        P("    max.f32 %%ept4, %%ept0, %%ept1; max.f32 %%ept5, %%ept2, %%ept3; max.f32 %%ept4, %%ept4, %%ept5;\n"
          "    max.f32 %%ept4, %%ept4, %%epacc%d;\n"
          "    sub.f32 %%ept5, %%epacc%d, %%ept4; mul.f32 %%ept5, %%ept5, 0f3FB8AA3B; ex2.approx.ftz.f32 %%ept5, %%ept5;\n"
          "    mul.f32 %%epacs%d, %%epacs%d, %%ept5;\n", r, r, r, r);
        for (int k = 0; k < 4; k++)
            P("    sub.f32 %%ept5, %%ept%d, %%ept4; mul.f32 %%ept5, %%ept5, 0f3FB8AA3B; ex2.approx.ftz.f32 %%ept5, %%ept5;\n"
              "    @%%epk%d add.f32 %%epacs%d, %%epacs%d, %%ept5;\n", k, k, r, r);
        P("    mov.f32 %%epacc%d, %%ept4;\n", r);
        break;
    }
}

static void emit_reduce_init(FILE *f, const EpilogueSpec *s, int r) {
    switch (s->reds[r].op) {
    case EPI_RED_SUM: case EPI_RED_SUMSQ: case EPI_RED_ABSMAX:
        P("    mov.f32 %%epacc%d, 0f00000000;\n", r); break;
    case EPI_RED_MAX:
        P("    mov.f32 %%epacc%d, 0fFF800000;\n", r); break;
    case EPI_RED_LSE:
        P("    mov.f32 %%epacc%d, 0fFF7FFFFF; mov.f32 %%epacs%d, 0f00000000;\n", r, r); break;
    }
}

/* Combine (acc, acs) with (o_m, o_s) into (acc, acs). Registers %ept12..15 are scratch. */
static void emit_reduce_combine(FILE *f, EpiReduceOp op, const char *acc, const char *acs, const char *om, const char *os) {
    switch (op) {
    case EPI_RED_SUM: case EPI_RED_SUMSQ: P("    add.f32 %s, %s, %s;\n", acc, acc, om); break;
    case EPI_RED_MAX: case EPI_RED_ABSMAX: P("    max.f32 %s, %s, %s;\n", acc, acc, om); break;
    case EPI_RED_LSE:
        P("    max.f32 %%ept12, %s, %s;\n"
          "    sub.f32 %%ept13, %s, %%ept12; mul.f32 %%ept13, %%ept13, 0f3FB8AA3B; ex2.approx.ftz.f32 %%ept13, %%ept13;\n"
          "    sub.f32 %%ept14, %s, %%ept12; mul.f32 %%ept14, %%ept14, 0f3FB8AA3B; ex2.approx.ftz.f32 %%ept14, %%ept14;\n"
          "    mul.f32 %%ept15, %s, %%ept14; fma.rn.f32 %s, %s, %%ept13, %%ept15; mov.f32 %s, %%ept12;\n",
          acc, om, acc, om, os, acs, acs, acc);
        break;
    }
}

/* Butterfly over lanes xor (width/2 .. 1) */
static void emit_reduce_lanes(FILE *f, const EpilogueSpec *s, int r, int width) {
    char acc[24], acs[24];
    snprintf(acc, sizeof(acc), "%%epacc%d", r);
    snprintf(acs, sizeof(acs), "%%epacs%d", r);
    for (int off = width / 2; off >= 1; off /= 2) {
        P("    shfl.sync.bfly.b32 %%ept10, %s, %d, 0x1f, 0xffffffff;\n", acc, off);
        if (s->reds[r].op == EPI_RED_LSE) P("    shfl.sync.bfly.b32 %%ept11, %s, %d, 0x1f, 0xffffffff;\n", acs, off);
        emit_reduce_combine(f, s->reds[r].op, acc, acs, "%ept10", "%ept11");
    }
}

static void emit_store_f32_bf16(FILE *f, const EpilogueSpec *s, int o, const FragCtx *fc) {
    const EpiOutput *out = &s->outs[o];
    char base[24], v[4][24];
    preg(s, out->param, base);
    for (int k = 0; k < 4; k++) nreg(s, out->node, k, v[k]);
    bool bf = out->fmt == EPI_FMT_BF16;
    char sl[64], dl[64];
    snprintf(sl, sizeof(sl), "%s_o%d_s", fc->lbl, o);
    snprintf(dl, sizeof(dl), "%s_o%d_d", fc->lbl, o);
    P("    @!%%epnz%d bra %s;\n", o, dl);
    P("    mul.lo.u64 %%epa2, %%epo, %d; add.u64 %%epa2, %s, %%epa2;\n", bf ? 2 : 4, base);
    for (int k = 0; k < 4; k++) P("    mov.f32 %%ept%d, %s;\n", k, v[k]);
    emit_vec_branch(f, sl);
    if (!bf) {
        /* f32 accumulate is atomic, so split-K slices (or other kernels) may add concurrently */
        if (out->o.accumulate) P("    red.global.add.v4.f32 [%%epa2], {%%ept0, %%ept1, %%ept2, %%ept3};\n");
        else P("    st.global.v4.f32 [%%epa2], {%%ept0, %%ept1, %%ept2, %%ept3};\n");
    } else {
        if (out->o.accumulate)
            P("    ld.global.v2.b32 {%%epb0, %%epb1}, [%%epa2];\n"
              "    mov.b32 {%%eph0, %%eph1}, %%epb0; mov.b32 {%%eph2, %%eph3}, %%epb1;\n"
              "    cvt.f32.bf16 %%ept4, %%eph0; cvt.f32.bf16 %%ept5, %%eph1; cvt.f32.bf16 %%ept6, %%eph2; cvt.f32.bf16 %%ept7, %%eph3;\n"
              "    add.f32 %%ept0, %%ept4, %%ept0; add.f32 %%ept1, %%ept5, %%ept1; add.f32 %%ept2, %%ept6, %%ept2; add.f32 %%ept3, %%ept7, %%ept3;\n");
        P("    cvt.rn.bf16x2.f32 %%epb0, %%ept1, %%ept0; cvt.rn.bf16x2.f32 %%epb1, %%ept3, %%ept2;\n"
          "    st.global.v2.b32 [%%epa2], {%%epb0, %%epb1};\n");
    }
    P("    bra %s;\n%s:\n", dl, sl);
    for (int k = 0; k < 4; k++) {
        if (!bf) {
            if (out->o.accumulate) P("    @%%epk%d red.global.add.f32 [%%epa2+%d], %%ept%d;\n", k, 4 * k, k);
            else P("    @%%epk%d st.global.f32 [%%epa2+%d], %%ept%d;\n", k, 4 * k, k);
        } else {
            if (out->o.accumulate)
                P("    @%%epk%d ld.global.b16 %%eph0, [%%epa2+%d]; cvt.f32.bf16 %%ept4, %%eph0; add.f32 %%ept%d, %%ept4, %%ept%d;\n", k, 2 * k, k, k);
            P("    cvt.rn.bf16.f32 %%eph1, %%ept%d; @%%epk%d st.global.b16 [%%epa2+%d], %%eph1;\n", k, k, 2 * k);
        }
    }
    P("%s:\n", dl);
}

static void emit_store_fp8(FILE *f, const EpilogueSpec *s, int o, const FragCtx *fc) {
    const EpiOutput *out = &s->outs[o];
    char base[24], v[4][24];
    preg(s, out->param, base);
    for (int k = 0; k < 4; k++) nreg(s, out->node, k, v[k]);
    char sl[64], dl[64];
    snprintf(sl, sizeof(sl), "%s_o%d_s", fc->lbl, o);
    snprintf(dl, sizeof(dl), "%s_o%d_d", fc->lbl, o);
    P("    @!%%epnz%d bra %s;\n", o, dl);
    P("    add.u64 %%epa2, %s, %%epo;\n", base);
    for (int k = 0; k < 4; k++) P("    mul.f32 %%ept%d, %s, %%ep8i%d;\n", k, v[k], o);
    emit_vec_branch(f, sl);
    P("    cvt.rn.satfinite.e4m3x2.f32 %%eph0, %%ept1, %%ept0; cvt.rn.satfinite.e4m3x2.f32 %%eph1, %%ept3, %%ept2;\n"
      "    mov.b32 %%epb0, {%%eph0, %%eph1};\n"
      "    st.global.b32 [%%epa2], %%epb0;\n"
      "    bra %s;\n%s:\n", dl, sl);
    P("    mov.f32 %%ept8, 0f00000000;\n");
    for (int k = 0; k < 4; k++)
        P("    cvt.rn.satfinite.e4m3x2.f32 %%eph0, %%ept8, %%ept%d; @%%epk%d st.global.u8 [%%epa2+%d], %%eph0;\n", k, k, k);
    P("%s:\n", dl);
}

/* Same instruction sequence as lat_quant_nvfp4 / lat_rmsnorm_nvfp4_bf16 (see gpu_emit.c). */
static void emit_store_nvfp4(FILE *f, const EpilogueSpec *s, int o, const FragCtx *fc) {
    const EpiOutput *out = &s->outs[o];
    char q[24], sc[24], v[4][24], buf[24];
    preg(s, out->param, q);
    preg(s, out->param + 1, sc);
    for (int k = 0; k < 4; k++) nreg(s, out->node, k, v[k]);
    char dl[64], rl[64], pl[64];
    snprintf(dl, sizeof(dl), "%s_o%d_d", fc->lbl, o);
    snprintf(rl, sizeof(rl), "%s_o%d_rht", fc->lbl, o);
    snprintf(pl, sizeof(pl), "%s_o%d_pack", fc->lbl, o);
    /* Uniform branch: a null output pointer skips the whole store for every lane */
    P("    @!%%epnz%d bra %s;\n", o, dl);
    for (int k = 0; k < 4; k++) P("    mov.f32 %%ept%d, %s;\n", k, v[k]);
    /* vec4 index; RHT uses its low 2 bits (lane in the quad), SR hashes all of it */
    P("    shr.u64 %%epa3, %%epo, 2; cvt.u32.u64 %%epr4, %%epa3;\n");
    if (out->o.rht16 || out->o.rht_flag_input >= 0) {
        if (out->o.rht16) P("    mov.u32 %%epr5, 1;\n");
        else P("    mov.u32 %%epr5, %s;\n", preg(s, s->inputs[out->o.rht_flag_input].param, buf));
        lat_emit_nvfp4_rht16_4lane(f, "%ept0", "%ept1", "%ept2", "%ept3", "%epr4", "%epr5", rl);
    }
    P("    abs.f32 %%ept8, %%ept0; abs.f32 %%ept9, %%ept1; abs.f32 %%ept10, %%ept2; abs.f32 %%ept11, %%ept3;\n"
      "    max.f32 %%ept8, %%ept8, %%ept9; max.f32 %%ept10, %%ept10, %%ept11; max.f32 %%ept8, %%ept8, %%ept10;\n"
      "    shfl.sync.bfly.b32 %%ept9, %%ept8, 1, 0x1f, 0xffffffff; max.f32 %%ept8, %%ept8, %%ept9;\n"
      "    shfl.sync.bfly.b32 %%ept9, %%ept8, 2, 0x1f, 0xffffffff; max.f32 %%ept8, %%ept8, %%ept9;\n"
      "    mul.f32 %%ept10, %%ept8, %%epnvi%d;\n"
      "    cvt.rn.satfinite.e4m3x2.f32 %%eph0, %%ept10, %%ept10; and.b16 %%eph1, %%eph0, 0x00FF;\n"
      "    cvt.rn.f16x2.e4m3x2 %%epb0, %%eph0; mov.b32 {%%eph2, %%eph3}, %%epb0; cvt.f32.f16 %%ept11, %%eph2;\n", o);
    /* Block scale: lane 0 of the quad; row * N/16 + col/16 = off / 16 */
    P("    and.b32 %%epr6, %%epr4, 3; setp.eq.u32 %%epkt, %%epr6, 0; and.pred %%epkt, %%epkt, %%epk0;\n"
      "    shr.u64 %%epa4, %%epo, 4; add.u64 %%epa4, %s, %%epa4;\n"
      "    cvt.u32.u16 %%epr7, %%eph1; @%%epkt st.global.u8 [%%epa4], %%epr7;\n", sc);
    P("    mul.f32 %%ept12, %%ept11, %%epnvs%d; setp.gt.f32 %%epkq, %%ept12, 0f00000000;\n"
      "    rcp.approx.ftz.f32 %%ept13, %%ept12; selp.f32 %%ept13, %%ept13, 0f00000000, %%epkq;\n"
      "    mul.f32 %%ept0, %%ept0, %%ept13; mul.f32 %%ept1, %%ept1, %%ept13;\n"
      "    mul.f32 %%ept2, %%ept2, %%ept13; mul.f32 %%ept3, %%ept3, %%ept13;\n", o);
    if (out->o.sr_seed_input >= 0) {
        const char *seed = preg(s, s->inputs[out->o.sr_seed_input].param, buf);
        /* SplitMix32 of (vec4 index ^ seed): 4 x 16-bit uniforms, exactly as lat_quant_nvfp4 */
        P("    and.b32 %%epr8, %s, 0x7FFFFFFF; setp.ne.u32 %%epkq, %%epr8, 0; @!%%epkq bra %s;\n"
          "    xor.b32 %%epr8, %%epr4, %s; add.u32 %%epr8, %%epr8, 0x9E3779B9;\n"
          "    shr.u32 %%epr9, %%epr8, 16; xor.b32 %%epr8, %%epr8, %%epr9; mul.lo.u32 %%epr8, %%epr8, 0x85EBCA6B;\n"
          "    shr.u32 %%epr9, %%epr8, 13; xor.b32 %%epr8, %%epr8, %%epr9; mul.lo.u32 %%epr8, %%epr8, 0xC2B2AE35;\n"
          "    shr.u32 %%epr9, %%epr8, 16; xor.b32 %%epr8, %%epr8, %%epr9;\n"
          "    and.b32 %%epr10, %%epr8, 0xFFFF; cvt.rn.f32.u32 %%ept4, %%epr10; mul.f32 %%ept4, %%ept4, 0f37800000;\n"
          "    shr.u32 %%epr10, %%epr8, 16;     cvt.rn.f32.u32 %%ept5, %%epr10; mul.f32 %%ept5, %%ept5, 0f37800000;\n"
          "    add.u32 %%epr8, %%epr8, 0x9E3779B9;\n"
          "    shr.u32 %%epr9, %%epr8, 16; xor.b32 %%epr8, %%epr8, %%epr9; mul.lo.u32 %%epr8, %%epr8, 0x85EBCA6B;\n"
          "    shr.u32 %%epr9, %%epr8, 13; xor.b32 %%epr8, %%epr8, %%epr9;\n"
          "    and.b32 %%epr10, %%epr8, 0xFFFF; cvt.rn.f32.u32 %%ept6, %%epr10; mul.f32 %%ept6, %%ept6, 0f37800000;\n"
          "    shr.u32 %%epr10, %%epr8, 16;     cvt.rn.f32.u32 %%ept7, %%epr10; mul.f32 %%ept7, %%ept7, 0f37800000;\n",
          seed, pl, seed);
        for (int k = 0; k < 4; k++) {
            char fr[16], ur[16];
            snprintf(fr, sizeof(fr), "%%ept%d", k);
            snprintf(ur, sizeof(ur), "%%ept%d", 4 + k);
            lat_emit_nvfp4_sr_elem(f, fr, ur);
        }
        P("%s:\n", pl);
    }
    P("    cvt.rn.satfinite.e2m1x2.f32 %%epc0, %%ept1, %%ept0;\n"
      "    cvt.rn.satfinite.e2m1x2.f32 %%epc1, %%ept3, %%ept2;\n"
      "    mov.b16 %%eph4, {%%epc0, %%epc1};\n"
      "    shr.u64 %%epa4, %%epo, 1; add.u64 %%epa4, %s, %%epa4;\n"
      "    @%%epk0 st.global.u16 [%%epa4], %%eph4;\n"
      "%s:\n", q, dl);
}

static void emit_store_pick(FILE *f, const EpilogueSpec *s, int o, const FragCtx *fc) {
    const EpiOutput *out = &s->outs[o];
    char base[24], v[24];
    preg(s, out->param, base);
    P("    mul.wide.u32 %%epa2, %s, 4; add.u64 %%epa2, %s, %%epa2;\n", fc->row, base);
    for (int k = 0; k < 4; k++) {
        P("    add.u32 %%epr1, %s, %d; setp.eq.u32 %%epkt, %%epr1, %%eppk%d; and.pred %%epkt, %%epkt, %%epk%d; and.pred %%epkt, %%epkt, %%epnz%d;\n"
          "    @%%epkt st.global.f32 [%%epa2], %s;\n", fc->col, k, o, k, o, nreg(s, out->node, k, v));
    }
}

static void emit_fragment(FILE *f, const EpilogueSpec *s, const EpiPlan *pl, const FragCtx *fc) {
    int p = fc->pass;
    /* Bounds: element k exists iff row < M (and the row is in the tile) and col + k < N */
    P("    setp.lt.u32 %%epkr, %s, %s;\n", fc->row, fc->nrows);
    if (fc->row_in_tile) P("    and.pred %%epkr, %%epkr, %s;\n", fc->row_in_tile);
    for (int k = 0; k < 4; k++)
        P("    add.u32 %%epr1, %s, %d; setp.lt.u32 %%epk%d, %%epr1, %s; and.pred %%epk%d, %%epk%d, %%epkr;\n",
          fc->col, k, k, fc->ncols, k, k);
    P("    and.b32 %%epr1, %s, 3; setp.eq.u32 %%epkv, %%epr1, 0; and.pred %%epkv, %%epkv, %%epk3;\n", fc->ncols);
    P("    mul.wide.u32 %%epo, %s, %s; cvt.u64.u32 %%epa0, %s; add.u64 %%epo, %%epo, %%epa0;\n", fc->row, fc->ncols, fc->col);

    int loads = 0;
    for (int n = 0; n < s->n_nodes; n++) {
        const EpiNode *nd = &s->nodes[n];
        if (!nd->varying) continue;
        char r[4][24];
        for (int k = 0; k < 4; k++) nreg(s, n, k, r[k]);
        if (pl->from_stash[p][n]) {
            emit_stash_addr(f, fc, pl->stash_slot[n]);
            /* Columns past N were never staged and lie past the allocation */
            for (int k = 0; k < 4; k++) P("    mov.f32 %s, 0f00000000;\n", r[k]);
            P("    @%%epk0 ld.shared.v4.f32 {%s, %s, %s, %s}, [%%epr0];\n", r[0], r[1], r[2], r[3]);
            continue;
        }
        if (!pl->eval[p][n]) continue;
        switch (nd->kind) {
        case NODE_ACC:
            for (int k = 0; k < 4; k++) P("    mov.f32 %s, %s;\n", r[k], fc->acc[k]);
            break;
        case NODE_COL:
            for (int k = 0; k < 4; k++) P("    add.u32 %%epr1, %s, %d; cvt.rn.f32.u32 %s, %%epr1;\n", fc->col, k, r[k]);
            break;
        case NODE_INPUT:
            emit_matrix_load(f, s, n, fc, loads++);
            break;
        case NODE_OP:
            for (int k = 0; k < 4; k++) emit_op(f, s, n, k);
            break;
        default:
            break;
        }
    }
    for (int r = 0; r < s->n_reds; r++) if (pl->red_pass[r] == p) emit_reduce_accumulate(f, s, r);
    for (int o = 0; o < s->n_outs; o++) {
        if (pl->out_pass[o] != p) continue;
        switch (s->outs[o].fmt) {
        case EPI_FMT_F32: case EPI_FMT_BF16: emit_store_f32_bf16(f, s, o, fc); break;
        case EPI_FMT_FP8: emit_store_fp8(f, s, o, fc); break;
        case EPI_FMT_NVFP4: emit_store_nvfp4(f, s, o, fc); break;
        case EPI_FMT_PICK: emit_store_pick(f, s, o, fc); break;
        case EPI_FMT_ROW: break; /* stored once per row */
        }
    }
    if (fc->stash) {
        for (int n = 0; n < s->n_nodes; n++) {
            if (pl->stash_slot[n] < 0 || s->nodes[n].phase != p) continue;
            char r[4][24];
            for (int k = 0; k < 4; k++) nreg(s, n, k, r[k]);
            emit_stash_addr(f, fc, pl->stash_slot[n]);
            P("    @%%epk0 st.shared.v4.f32 [%%epr0], {%s, %s, %s, %s};\n", r[0], r[1], r[2], r[3]);
        }
    }
}

/* ------------------------------------------------------------------------------------- */
/* GEMM tile                                                                              */
/* ------------------------------------------------------------------------------------- */

void lat_epi_emit_tile(FILE *f, const EpilogueSpec *spec, const EpiTileCtx *ctx) {
    const EpilogueSpec *s = spec;
    int bm = ctx->tile_rows, bn = ctx->tile_cols;
    /* Invalid geometry: emit a line ptxas rejects, naming the problem */
    if (s->ctx != EPI_CTX_GEMM) { P("    lat_epi_error_spec_is_not_a_gemm_epilogue;\n"); return; }
    if (bn <= 0 || bn % 16 != 0 || (bn > 64 && bn % 128 != 0)) { P("    lat_epi_error_tile_cols_must_be_16_32_64_or_a_multiple_of_128;\n"); return; }
    if (bm <= 0) { P("    lat_epi_error_tile_rows_must_be_positive;\n"); return; }
    if (ctx->nthreads <= 0 || ctx->nthreads % 32 != 0) { P("    lat_epi_error_nthreads_must_be_a_multiple_of_32;\n"); return; }
    if (ctx->row_stride_bytes % 4 != 0) { P("    lat_epi_error_row_stride_must_be_a_multiple_of_4;\n"); return; }

    EpiPlan *pl = (EpiPlan *)malloc(sizeof(EpiPlan));
    if (!pl) return;
    plan_spec(s, pl);
    int tpr = bn / 4 < 32 ? bn / 4 : 32;          /* lanes per tile row */
    int chunk_cols = 4 * tpr;
    int nchunks = bn / chunk_cols;
    int rows_per_pass = ctx->nthreads / tpr;
    int npass = (bm + rows_per_pass - 1) / rows_per_pass;
    int lane_shift = 0;
    while ((1 << lane_shift) < tpr) lane_shift++;
    const char *L = ctx->label_prefix;

    P("    // ---- epilogue tile %dx%d: %d lanes per row, %d rows per pass, %d passes, %d chunks ----\n",
      bm, bn, tpr, rows_per_pass, npass, nchunks);
    P("    {\n"
      "    .reg .u32 %%eplane, %%eprip, %%eprp, %%epch, %%eplrow, %%eplcol, %%eprow, %%epcol, %%epntl, %%eptix;\n"
      "    .reg .pred %%epkl, %%epk0r;\n"
      "    .reg .f32 %%epx<4>;\n");
    P("    and.b32 %%eplane, %s, %d; shr.u32 %%eprip, %s, %d;\n", ctx->tid, tpr - 1, ctx->tid, lane_shift);
    P("    add.u32 %%epntl, %s, %d; div.u32 %%epntl, %%epntl, %d; div.u32 %%eptix, %s, %d;\n", ctx->cols, bn - 1, bn, ctx->col0, bn);
    P("    setp.eq.u32 %%epk0r, %%eplane, 0;\n");
    P("    mov.u32 %%eprp, 0;\n%s_rp:\n", L);
    P("    mad.lo.u32 %%eplrow, %%eprp, %d, %%eprip; setp.lt.u32 %%epkl, %%eplrow, %d;\n", rows_per_pass, bm);
    P("    add.u32 %%eprow, %s, %%eplrow;\n", ctx->row0);
    P("    setp.lt.u32 %%epkr, %%eprow, %s; and.pred %%epkr, %%epkr, %%epkl;\n", ctx->rows);
    RowCtx rc = { .row = "%eprow", .row_ok = "%epkr", .ncols = ctx->cols, .tid0 = "%epk0r", .pass = 1 };
    emit_uniform_nodes(f, s, pl, &rc);
    for (int r = 0; r < s->n_reds; r++) emit_reduce_init(f, s, r);
    P("    mov.u32 %%epch, 0;\n%s_ch:\n", L);
    P("    mul.lo.u32 %%eplcol, %%epch, %d; mad.lo.u32 %%eplcol, %%eplane, 4, %%eplcol;\n", chunk_cols);
    P("    add.u32 %%epcol, %s, %%eplcol;\n", ctx->col0);
    /* Shared tile address of (lrow, lcol); rows past the tile read nothing */
    P("    mad.lo.u32 %%epr0, %%eplrow, %d, %s; mad.lo.u32 %%epr0, %%eplcol, 4, %%epr0;\n", ctx->row_stride_bytes, ctx->tile_smem);
    P("    mov.f32 %%epx0, 0f00000000; mov.f32 %%epx1, 0f00000000; mov.f32 %%epx2, 0f00000000; mov.f32 %%epx3, 0f00000000;\n");
    if (ctx->row_stride_bytes % 16 == 0) {
        P("    @%%epkl ld.shared.v4.f32 {%%epx0, %%epx1, %%epx2, %%epx3}, [%%epr0];\n");
    } else {
        for (int k = 0; k < 4; k++) P("    @%%epkl ld.shared.f32 %%epx%d, [%%epr0+%d];\n", k, 4 * k);
    }
    char frag_lbl[96];
    snprintf(frag_lbl, sizeof(frag_lbl), "%s_f", L);
    FragCtx fc = { .row = "%eprow", .col = "%epcol", .nrows = ctx->rows, .ncols = ctx->cols, .row_in_tile = "%epkl",
                   .acc = { "%epx0", "%epx1", "%epx2", "%epx3" }, .stash = NULL, .pass = 1, .lbl = frag_lbl };
    emit_fragment(f, s, pl, &fc);
    if (nchunks > 1) P("    add.u32 %%epch, %%epch, 1; setp.lt.u32 %%epkt, %%epch, %d; @%%epkt bra %s_ch;\n", nchunks, L);
    /* Row partials: reduce over the row's lanes, lane 0 writes slot (row, tile column index) */
    for (int r = 0; r < s->n_reds; r++) {
        char buf[24];
        emit_reduce_lanes(f, s, r, tpr);
        /* recompute row validity: emit_fragment overwrote %epkr only with the same value */
        P("    setp.lt.u32 %%epkr, %%eprow, %s; and.pred %%epkr, %%epkr, %%epkl; and.pred %%epkt, %%epkr, %%epk0r;\n", ctx->rows);
        P("    mad.lo.u32 %%epr1, %%eprow, %%epntl, %%eptix; mul.wide.u32 %%epa0, %%epr1, %d; add.u64 %%epa0, %s, %%epa0;\n",
          s->reds[r].op == EPI_RED_LSE ? 8 : 4, preg(s, s->reds[r].param, buf));
        if (s->reds[r].op == EPI_RED_LSE) P("    @%%epkt st.global.v2.f32 [%%epa0], {%%epacc%d, %%epacs%d};\n", r, r);
        else P("    @%%epkt st.global.f32 [%%epa0], %%epacc%d;\n", r);
    }
    if (npass > 1) P("    add.u32 %%eprp, %%eprp, 1; setp.lt.u32 %%epkt, %%eprp, %d; @%%epkt bra %s_rp;\n", npass, L);
    P("    }\n    // ---- end epilogue tile ----\n");
    free(pl);
}

/* ------------------------------------------------------------------------------------- */
/* Fused row kernel                                                                       */
/* ------------------------------------------------------------------------------------- */

size_t lat_epi_rows_smem_bytes(const EpilogueSpec *spec, unsigned ncols) {
    EpiPlan *pl = (EpiPlan *)malloc(sizeof(EpiPlan));
    if (!pl) return 0;
    plan_spec(spec, pl);
    size_t bytes = (size_t)pl->n_stash * ncols * 4;
    free(pl);
    return bytes;
}

/* Block-wide reduction of every reduction finished in pass p: warp butterfly, one slot per warp
 * in shared memory, then every thread folds the 8 warp values in the order of the hand-written
 * kernels ((w0+w1)+(w2+w3)) + (w4+w5) + (w6+w7), so sums match them bit for bit. */
static void emit_rows_block_reduce(FILE *f, const EpilogueSpec *s, const EpiPlan *pl, int p) {
    bool any = false;
    for (int r = 0; r < s->n_reds; r++) {
        if (pl->red_pass[r] != p) continue;
        any = true;
        emit_reduce_lanes(f, s, r, 32);
        P("    mov.u32 %%epr1, epi_red; add.u32 %%epr1, %%epr1, %d; mad.lo.u32 %%epr1, %%epwid, 4, %%epr1;\n", r * 64);
        P("    @%%eplz st.shared.f32 [%%epr1], %%epacc%d;\n", r);
        if (s->reds[r].op == EPI_RED_LSE) P("    @%%eplz st.shared.f32 [%%epr1+32], %%epacs%d;\n", r);
    }
    if (!any) return;
    P("    bar.sync 0;\n");
    for (int r = 0; r < s->n_reds; r++) {
        if (pl->red_pass[r] != p) continue;
        EpiReduceOp op = s->reds[r].op;
        P("    mov.u32 %%epr1, epi_red; add.u32 %%epr1, %%epr1, %d;\n", r * 64);
        if (op != EPI_RED_LSE) {
            for (int w = 0; w < 8; w++) P("    ld.shared.f32 %%ept%d, [%%epr1+%d];\n", w, 4 * w);
            const char *c = (op == EPI_RED_SUM || op == EPI_RED_SUMSQ) ? "add" : "max";
            P("    %s.f32 %%ept0, %%ept0, %%ept1; %s.f32 %%ept2, %%ept2, %%ept3; %s.f32 %%ept0, %%ept0, %%ept2;\n"
              "    %s.f32 %%ept4, %%ept4, %%ept5; %s.f32 %%ept0, %%ept0, %%ept4;\n"
              "    %s.f32 %%ept6, %%ept6, %%ept7; %s.f32 %%epred%d, %%ept0, %%ept6;\n", c, c, c, c, c, c, c, r);
        } else {
            /* fold the warps' (max, sumexp) pairs one at a time */
            char acc[24], acs[24];
            snprintf(acc, sizeof(acc), "%%epacc%d", r);
            snprintf(acs, sizeof(acs), "%%epacs%d", r);
            P("    ld.shared.f32 %s, [%%epr1]; ld.shared.f32 %s, [%%epr1+32];\n", acc, acs);
            for (int w = 1; w < 8; w++) {
                P("    ld.shared.f32 %%ept10, [%%epr1+%d]; ld.shared.f32 %%ept11, [%%epr1+%d];\n", 4 * w, 32 + 4 * w);
                emit_reduce_combine(f, op, acc, acs, "%ept10", "%ept11");
            }
            P("    mov.f32 %%epred%d, %%epacc%d; mov.f32 %%epres%d, %%epacs%d;\n", r, r, r, r);
        }
    }
}

bool lat_epi_emit_rows_module(const EpilogueSpec *s, const char *entry, char **out_ptx, size_t *out_len) {
    *out_ptx = NULL;
    *out_len = 0;
    if (s->ctx != EPI_CTX_ROWS || s->err[0]) return false;
    EpiPlan *pl = (EpiPlan *)malloc(sizeof(EpiPlan));
    if (!pl) return false;
    plan_spec(s, pl);
    FILE *f = open_memstream(out_ptx, out_len);
    if (!f) { free(pl); return false; }

    P("// Generated by Lattice: fused row kernel %s (%d pass%s, %d staged value%s)\n"
      ".version 8.7\n.target sm_120a\n.address_size 64\n",
      entry, pl->n_passes, pl->n_passes == 1 ? "" : "es", pl->n_stash, pl->n_stash == 1 ? "" : "s");
    if (pl->n_stash > 0) P(".extern .shared .align 16 .b8 epi_stash[];\n");
    P("\n.visible .entry %s(", entry);
    emit_param_list(f, s, false);
    P("%s\n    .param .u32 epi_rows, .param .u32 epi_cols\n)\n.reqntid %d, 1, 1\n{\n", s->n_params ? "," : "", ROWS_THREADS);
    P("    .shared .align 16 .f32 epi_red[%d];\n", s->n_reds > 0 ? s->n_reds * 16 : 1);
    emit_decls_and_prologue(f, s, pl);
    P("    .reg .u32 %%eprow, %%epcol, %%eptid, %%epM, %%epN, %%epch, %%epnch, %%epstash, %%epwid;\n"
      "    .reg .pred %%epk0r, %%eplz;\n"
      "    ld.param.u32 %%epM, [epi_rows]; ld.param.u32 %%epN, [epi_cols];\n"
      "    mov.u32 %%eprow, %%ctaid.x; mov.u32 %%eptid, %%tid.x;\n"
      "    setp.ge.u32 %%epkt, %%eprow, %%epM; @%%epkt bra %s_exit;\n"
      "    setp.eq.u32 %%epk0r, %%eptid, 0;\n"
      "    and.b32 %%epr2, %%eptid, 31; shr.u32 %%epwid, %%eptid, 5; setp.eq.u32 %%eplz, %%epr2, 0;\n"
      "    add.u32 %%epnch, %%epN, %d; shr.u32 %%epnch, %%epnch, %d;\n",
      entry, ROWS_CHUNK - 1, 10);
    if (pl->n_stash > 0) P("    mov.u32 %%epstash, epi_stash;\n");
    else P("    mov.u32 %%epstash, 0;\n");
    for (int p = 1; p <= pl->n_passes; p++) {
        char L[96];
        snprintf(L, sizeof(L), "%s_p%d", entry, p);
        P("    // ---- pass %d ----\n", p);
        RowCtx rc = { .row = "%eprow", .row_ok = "%epkr", .ncols = "%epN", .tid0 = "%epk0r", .pass = p };
        P("    setp.lt.u32 %%epkr, %%eprow, %%epM;\n"); /* always true here; rowvec loads test it */
        emit_uniform_nodes(f, s, pl, &rc);
        for (int r = 0; r < s->n_reds; r++) if (pl->red_pass[r] == p) emit_reduce_init(f, s, r);
        P("    mov.u32 %%epch, 0;\n%s_ch:\n", L);
        P("    shl.b32 %%epcol, %%epch, 10; mad.lo.u32 %%epcol, %%eptid, 4, %%epcol;\n");
        FragCtx fc = { .row = "%eprow", .col = "%epcol", .nrows = "%epM", .ncols = "%epN", .row_in_tile = NULL,
                       .stash = "%epstash", .pass = p, .lbl = L };
        emit_fragment(f, s, pl, &fc);
        P("    add.u32 %%epch, %%epch, 1; setp.lt.u32 %%epkt, %%epch, %%epnch; @%%epkt bra %s_ch;\n", L);
        /* No barrier for the stash: every pass maps columns to threads the same way, so each
         * thread only reloads what it staged itself. */
        emit_rows_block_reduce(f, s, pl, p);
    }
    P("%s_exit:\n    ret;\n}\n", entry);
    free(pl);
    if (fclose(f) != 0) { free(*out_ptx); *out_ptx = NULL; return false; }
    return true;
}

void lat_epi_emit_launcher_checks(FILE *f, const EpilogueSpec *s, const char *entry, const char *ncols_var) {
    for (int o = 0; o < s->n_outs; o++) {
        const EpiOutput *out = &s->outs[o];
        if (out->fmt == EPI_FMT_NVFP4)
            P("    if (%s %% 16u) lat_cu_bad_args(\"%s\", \"cols must be a multiple of 16 for the nvfp4 output '%s' (1x16 blocks)\");\n",
              ncols_var, entry, out->name);
        if (out->fmt == EPI_FMT_NVFP4 && out->o.scale_mode == EPI_SCALE_TENSOR)
            P("    if (a%d != 0 && a%d == 0) lat_cu_bad_args(\"%s\", \"the nvfp4 output '%s' reads its tensor scale: pass a non-null scale pointer\");\n",
              out->param, out->param + 2, entry, out->name);
        if (out->fmt == EPI_FMT_FP8 && out->o.scale_mode != EPI_SCALE_FIXED)
            P("    if (a%d != 0 && a%d == 0) lat_cu_bad_args(\"%s\", \"the fp8 output '%s' needs its scale pointer\");\n",
              out->param, out->param + 1, entry, out->name);
    }
    for (int i = 0; i < s->n_inputs; i++) {
        if (s->inputs[i].kind != EPI_IN_SCALAR)
            P("    if (a%d == 0) lat_cu_bad_args(\"%s\", \"input '%s' is a null pointer\");\n", s->inputs[i].param, entry, s->inputs[i].name);
    }
}

void lat_epi_emit_launcher_unpack(FILE *f, const EpilogueSpec *s) {
    for (int i = 0; i < s->n_params; i++) {
        if (s->params[i].type == EPI_PARAM_PTR) P("    uint64_t v%d = (uint64_t)a%d;\n", i, i);
        else if (s->params[i].type == EPI_PARAM_U32) P("    uint32_t v%d = (uint32_t)a%d;\n", i, i);
        else P("    uint32_t b%d = (uint32_t)a%d; float v%d; __builtin_memcpy(&v%d, &b%d, 4);\n", i, i, i, i, i);
    }
}

void lat_epi_emit_rows_launcher(FILE *f, const EpilogueSpec *s, const char *entry, const char *ptx_symbol) {
    EpiPlan *pl = (EpiPlan *)malloc(sizeof(EpiPlan));
    if (!pl) return;
    plan_spec(s, pl);
    P("void %s(", entry);
    for (int i = 0; i < s->n_params; i++) P("%sint64_t a%d", i ? ", " : "", i);
    P("%sint64_t rows, int64_t cols) {\n", s->n_params ? ", " : "");
    P("    uint32_t r32 = lat_cu_dim(\"%s\", rows), c32 = lat_cu_dim(\"%s\", cols);\n"
      "    if (r32 == 0 || c32 == 0) return;\n"
      "    if (r32 > 0x7FFFFFFFu) lat_cu_bad_args(\"%s\", \"more than 2^31-1 rows\");\n"
      "    if (c32 %% 4u) lat_cu_bad_args(\"%s\", \"cols must be a multiple of 4\");\n", entry, entry, entry, entry);
    lat_epi_emit_launcher_checks(f, s, entry, "c32");
    P("    size_t smem = (size_t)%d * c32 * 4u;\n", pl->n_stash);
    P("    if (smem > %du) lat_cu_bad_args(\"%s\", \"rows too long: the kernel stages %d value(s) of 4*cols bytes in shared memory (max %d bytes)\");\n",
      SMEM_LIMIT_SM120, entry, pl->n_stash, SMEM_LIMIT_SM120);
    lat_epi_emit_launcher_unpack(f, s);
    P("    void *args[%d] = { ", s->n_params + 2);
    for (int i = 0; i < s->n_params; i++) P("&v%d, ", i);
    P("&r32, &c32 };\n");
    P("    void *fn = lat_cuda_get_fn(%s, \"%s\");\n"
      "    lat_cu_launch_z_smem(\"cuLaunchKernel(%s)\", fn, r32, 1, 1, %d, 1, (unsigned)smem, args);\n"
      "}\n", ptx_symbol, entry, entry, ROWS_THREADS);
    free(pl);
}

/* ------------------------------------------------------------------------------------- */
/* Combine kernels for GEMM row partials                                                  */
/* ------------------------------------------------------------------------------------- */

bool lat_epi_emit_combine_module(char **out_ptx, size_t *out_len) {
    *out_ptx = NULL;
    *out_len = 0;
    FILE *f = open_memstream(out_ptx, out_len);
    if (!f) return false;
    P("// Generated by Lattice: combine per-tile row partials of GEMM epilogue reductions\n"
      ".version 8.7\n.target sm_80\n.address_size 64\n");
    static const char *const names[3] = { "sum", "max", "lse" };
    for (int kind = 0; kind < 3; kind++) {
        /* One warp per row: lanes stride over the tiles, then a butterfly */
        P("\n.visible .entry lat_epi_combine_%s(.param .u64 p_out, .param .u64 p_part, .param .u32 p_rows, .param .u32 p_ntiles)\n{\n"
          "    .reg .pred %%p<3>;\n    .reg .u32 %%r<8>;\n    .reg .u64 %%rd<6>;\n    .reg .f32 %%f<16>;\n"
          "    ld.param.u64 %%rd0, [p_out]; ld.param.u64 %%rd1, [p_part];\n"
          "    ld.param.u32 %%r0, [p_rows]; ld.param.u32 %%r1, [p_ntiles];\n"
          "    mov.u32 %%r2, %%ctaid.x; mov.u32 %%r3, %%tid.x; shr.u32 %%r4, %%r3, 5; and.b32 %%r3, %%r3, 31;\n"
          "    mad.lo.u32 %%r2, %%r2, 8, %%r4;\n" /* row: 8 warps per block */
          "    setp.ge.u32 %%p0, %%r2, %%r0; @%%p0 bra L_C%d_RET;\n", names[kind], kind);
        if (kind == 0) P("    mov.f32 %%f0, 0f00000000;\n");
        else if (kind == 1) P("    mov.f32 %%f0, 0fFF800000;\n");
        else P("    mov.f32 %%f0, 0fFF7FFFFF; mov.f32 %%f1, 0f00000000;\n");
        P("    mov.u32 %%r5, %%r3;\n"
          "L_C%d_LP:\n"
          "    setp.ge.u32 %%p1, %%r5, %%r1; @%%p1 bra L_C%d_RED;\n"
          "    mad.lo.u32 %%r6, %%r2, %%r1, %%r5;\n", kind, kind);
        if (kind == 2) {
            P("    mul.wide.u32 %%rd2, %%r6, 8; add.u64 %%rd2, %%rd1, %%rd2; ld.global.v2.f32 {%%f2, %%f3}, [%%rd2];\n"
              "    max.f32 %%f4, %%f0, %%f2;\n"
              "    sub.f32 %%f5, %%f0, %%f4; mul.f32 %%f5, %%f5, 0f3FB8AA3B; ex2.approx.ftz.f32 %%f5, %%f5;\n"
              "    sub.f32 %%f6, %%f2, %%f4; mul.f32 %%f6, %%f6, 0f3FB8AA3B; ex2.approx.ftz.f32 %%f6, %%f6;\n"
              "    mul.f32 %%f7, %%f3, %%f6; fma.rn.f32 %%f1, %%f1, %%f5, %%f7; mov.f32 %%f0, %%f4;\n");
        } else {
            P("    mul.wide.u32 %%rd2, %%r6, 4; add.u64 %%rd2, %%rd1, %%rd2; ld.global.f32 %%f2, [%%rd2];\n"
              "    %s.f32 %%f0, %%f0, %%f2;\n", kind == 0 ? "add" : "max");
        }
        P("    add.u32 %%r5, %%r5, 32; bra L_C%d_LP;\nL_C%d_RED:\n", kind, kind);
        for (int off = 16; off >= 1; off /= 2) {
            P("    shfl.sync.bfly.b32 %%f2, %%f0, %d, 0x1f, 0xffffffff;\n", off);
            if (kind == 2) {
                P("    shfl.sync.bfly.b32 %%f3, %%f1, %d, 0x1f, 0xffffffff;\n"
                  "    max.f32 %%f4, %%f0, %%f2;\n"
                  "    sub.f32 %%f5, %%f0, %%f4; mul.f32 %%f5, %%f5, 0f3FB8AA3B; ex2.approx.ftz.f32 %%f5, %%f5;\n"
                  "    sub.f32 %%f6, %%f2, %%f4; mul.f32 %%f6, %%f6, 0f3FB8AA3B; ex2.approx.ftz.f32 %%f6, %%f6;\n"
                  "    mul.f32 %%f7, %%f3, %%f6; fma.rn.f32 %%f1, %%f1, %%f5, %%f7; mov.f32 %%f0, %%f4;\n", off);
            } else {
                P("    %s.f32 %%f0, %%f0, %%f2;\n", kind == 0 ? "add" : "max");
            }
        }
        if (kind == 2) P("    lg2.approx.ftz.f32 %%f8, %%f1; fma.rn.f32 %%f0, %%f8, 0f3F317218, %%f0;\n");
        P("    setp.eq.u32 %%p2, %%r3, 0;\n"
          "    mul.wide.u32 %%rd3, %%r2, 4; add.u64 %%rd3, %%rd0, %%rd3; @%%p2 st.global.f32 [%%rd3], %%f0;\n"
          "L_C%d_RET:\n    ret;\n}\n", kind);
    }
    return fclose(f) == 0;
}

/* ------------------------------------------------------------------------------------- */
/* S-expression front end                                                                 */
/* ------------------------------------------------------------------------------------- */
/* Clauses (see ptx_epilogue.h and docs in lats_frontend.c):
 *   (scalar name f32|u32) (colvec name f32|bf16) (rowvec name f32|bf16|i32)
 *   (matrix name f32|bf16) = (in name f32|bf16)
 *   (let name expr)
 *   (out name f32|bf16|fp8|nvfp4 expr option...)
 *       f32/bf16: accum      fp8: (scale <num>|tensor) | rowwise [(amax expr)]
 *       nvfp4: (dscale <num>|tensor) rht16 | (rht16 flag) (sr seed)
 *   (rowout name expr) (pick name expr idx)
 *   (rowreduce name sum|sumsq|max|absmax|lse expr)
 * Expressions: numbers, x (GEMM accumulator), ncols, col (column index), declared names, and
 *   (+ a b ...) (- a b) (- a) (* a b ...) (/ a b) (div_fast a b) (max a b ...) (min a b ...)
 *   (fma a b c) (neg a) (abs a) (sqrt a) (rsqrt a) (rcp a) (exp a) (log a) (tanh a) (tanh_approx a) (bf16 a)
 *   (relu a) (sq a) (softcap c a) (select (< a b) then else) with < <= > >= == != */

typedef struct SNode {
    bool is_list;
    char atom[64];
    int line;
    struct SNode **items;
    int count;
} SNode;

typedef struct {
    const char *src;
    size_t pos;
    int line;
    char *err;
    size_t err_len;
    int *err_line;
    bool failed;
} SParse;

static void sfree(SNode *n) {
    if (!n) return;
    for (int i = 0; i < n->count; i++) sfree(n->items[i]);
    free(n->items);
    free(n);
}

static void sfail(SParse *p, int line, const char *fmt, ...) __attribute__((format(printf, 3, 4)));
static void sfail(SParse *p, int line, const char *fmt, ...) {
    if (p->failed) return;
    p->failed = true;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(p->err, p->err_len, fmt, ap);
    va_end(ap);
    if (p->err_line) *p->err_line = line;
}

static void sskip(SParse *p) {
    for (;;) {
        char c = p->src[p->pos];
        if (c == '\n') { p->line++; p->pos++; }
        else if (c == ' ' || c == '\t' || c == '\r') p->pos++;
        else if (c == ';') { while (p->src[p->pos] && p->src[p->pos] != '\n') p->pos++; }
        else break;
    }
}

static SNode *sparse_one(SParse *p, int depth) {
    sskip(p);
    char c = p->src[p->pos];
    if (!c) return NULL;
    SNode *n = (SNode *)calloc(1, sizeof(SNode));
    if (!n) { sfail(p, p->line, "out of memory"); return NULL; }
    n->line = p->line;
    if (c == ')') { sfail(p, p->line, "unexpected ')'"); free(n); return NULL; }
    if (c == '(') {
        if (depth > 64) { sfail(p, p->line, "expression nested too deeply"); free(n); return NULL; }
        n->is_list = true;
        p->pos++;
        for (;;) {
            sskip(p);
            if (!p->src[p->pos]) { sfail(p, n->line, "missing ')'"); sfree(n); return NULL; }
            if (p->src[p->pos] == ')') { p->pos++; return n; }
            SNode *child = sparse_one(p, depth + 1);
            if (!child) { sfree(n); return NULL; }
            SNode **items = (SNode **)realloc(n->items, (size_t)(n->count + 1) * sizeof(SNode *));
            if (!items) { sfree(child); sfree(n); sfail(p, p->line, "out of memory"); return NULL; }
            n->items = items;
            n->items[n->count++] = child;
        }
    }
    size_t len = 0;
    while (p->src[p->pos] && !strchr(" \t\r\n();", p->src[p->pos])) {
        if (len + 1 < sizeof(n->atom)) n->atom[len++] = p->src[p->pos];
        p->pos++;
    }
    n->atom[len] = '\0';
    return n;
}

typedef enum { NAME_VALUE, NAME_U32, NAME_INDEX, NAME_GEMM_REDUCE } NameKind;
typedef struct { char name[EPI_NAME_LEN]; NameKind kind; int id; } NameEntry;

typedef struct {
    EpilogueSpec *spec;
    SParse *p;
    NameEntry names[EPI_MAX_NODES];
    int n_names;
} Scope;

static const NameEntry *scope_find(const Scope *sc, const char *name) {
    for (int i = sc->n_names - 1; i >= 0; i--) if (strcmp(sc->names[i].name, name) == 0) return &sc->names[i];
    return NULL;
}

static bool scope_add(Scope *sc, const SNode *at, const char *name, NameKind kind, int id) {
    if (scope_find(sc, name) || strcmp(name, "ncols") == 0 || strcmp(name, "col") == 0 || (sc->spec->ctx == EPI_CTX_GEMM && strcmp(name, "x") == 0)) {
        sfail(sc->p, at->line, "'%s' is already defined", name);
        return false;
    }
    if (sc->n_names >= EPI_MAX_NODES) { sfail(sc->p, at->line, "too many names"); return false; }
    NameEntry *e = &sc->names[sc->n_names++];
    snprintf(e->name, sizeof(e->name), "%s", name);
    e->kind = kind;
    e->id = id;
    return true;
}

static bool parse_number(const char *s, float *out) {
    char *end = NULL;
    double v = strtod(s, &end);
    if (end == s || *end) return false;
    *out = (float)v;
    return true;
}

/* Spec builder errors carry no line: attach the clause's line */
static int check_spec(Scope *sc, const SNode *at, int id) {
    if (id < 0 && !sc->p->failed) {
        const char *e = lat_epi_error(sc->spec);
        sfail(sc->p, at->line, "%s", e ? e : "invalid epilogue");
    }
    return id;
}

static int parse_expr(Scope *sc, const SNode *n);

static int fold_binary(Scope *sc, const SNode *n, EpiOp op) {
    if (n->count < 3) { sfail(sc->p, n->line, "'%s' needs at least two operands", n->items[0]->atom); return -1; }
    int acc = parse_expr(sc, n->items[1]);
    for (int i = 2; i < n->count && acc >= 0; i++) {
        int rhs = parse_expr(sc, n->items[i]);
        if (rhs < 0) return -1;
        acc = check_spec(sc, n, lat_epi_op(sc->spec, op, acc, rhs, -1, -1));
    }
    return acc;
}

static int parse_expr(Scope *sc, const SNode *n) {
    EpilogueSpec *s = sc->spec;
    if (sc->p->failed) return -1;
    if (!n->is_list) {
        float v;
        if (parse_number(n->atom, &v)) return check_spec(sc, n, lat_epi_const(s, v));
        const NameEntry *e = scope_find(sc, n->atom);
        if (e) {
            if (e->kind == NAME_VALUE) return e->id;
            if (e->kind == NAME_INDEX) return s->inputs[e->id].node;
            if (e->kind == NAME_GEMM_REDUCE)
                sfail(sc->p, n->line, "'%s' is a row reduction of a GEMM epilogue: it spans several CTAs, so its value only exists after the combine step", n->atom);
            else
                sfail(sc->p, n->line, "'%s' is an integer input (seed, flag or column index), not a value", n->atom);
            return -1;
        }
        if (strcmp(n->atom, "x") == 0 && s->ctx == EPI_CTX_GEMM) return check_spec(sc, n, lat_epi_acc(s));
        if (strcmp(n->atom, "ncols") == 0) return check_spec(sc, n, lat_epi_ncols(s));
        if (strcmp(n->atom, "col") == 0) return check_spec(sc, n, lat_epi_col(s));
        sfail(sc->p, n->line, "unknown name '%s'%s", n->atom,
              s->ctx == EPI_CTX_ROWS && strcmp(n->atom, "x") == 0 ? " (fused row kernels have no accumulator: declare (in x ...))" : "");
        return -1;
    }
    if (n->count == 0 || n->items[0]->is_list) { sfail(sc->p, n->line, "an expression list must start with an operator"); return -1; }
    const char *op = n->items[0]->atom;
    int argc = n->count - 1;
    if (strcmp(op, "+") == 0) return fold_binary(sc, n, EPI_OP_ADD);
    if (strcmp(op, "*") == 0) return fold_binary(sc, n, EPI_OP_MUL);
    if (strcmp(op, "max") == 0) return fold_binary(sc, n, EPI_OP_MAX);
    if (strcmp(op, "min") == 0) return fold_binary(sc, n, EPI_OP_MIN);
    if (strcmp(op, "-") == 0) {
        if (argc == 1) {
            int a = parse_expr(sc, n->items[1]);
            return a < 0 ? -1 : check_spec(sc, n, lat_epi_op(s, EPI_OP_NEG, a, -1, -1, -1));
        }
        if (argc != 2) { sfail(sc->p, n->line, "'-' takes one or two operands"); return -1; }
        return fold_binary(sc, n, EPI_OP_SUB);
    }
    static const struct { const char *name; EpiOp op; int argc; } table[] = {
        { "/", EPI_OP_DIV, 2 }, { "div_fast", EPI_OP_DIV_FAST, 2 }, { "fma", EPI_OP_FMA, 3 },
        { "neg", EPI_OP_NEG, 1 }, { "abs", EPI_OP_ABS, 1 }, { "sqrt", EPI_OP_SQRT, 1 },
        { "rsqrt", EPI_OP_RSQRT, 1 }, { "rcp", EPI_OP_RCP, 1 }, { "exp", EPI_OP_EXP, 1 },
        { "log", EPI_OP_LOG, 1 }, { "tanh", EPI_OP_TANH, 1 }, { "tanh_approx", EPI_OP_TANH_APPROX, 1 },
        { "bf16", EPI_OP_BF16, 1 },
    };
    for (size_t i = 0; i < sizeof(table) / sizeof(table[0]); i++) {
        if (strcmp(op, table[i].name) != 0) continue;
        if (argc != table[i].argc) { sfail(sc->p, n->line, "'%s' takes %d operand%s", op, table[i].argc, table[i].argc == 1 ? "" : "s"); return -1; }
        int a[3] = { -1, -1, -1 };
        for (int k = 0; k < argc; k++) if ((a[k] = parse_expr(sc, n->items[k + 1])) < 0) return -1;
        return check_spec(sc, n, lat_epi_op(s, table[i].op, a[0], a[1], a[2], -1));
    }
    if (strcmp(op, "relu") == 0 || strcmp(op, "sq") == 0) {
        if (argc != 1) { sfail(sc->p, n->line, "'%s' takes 1 operand", op); return -1; }
        int a = parse_expr(sc, n->items[1]);
        if (a < 0) return -1;
        if (op[0] == 'r') return check_spec(sc, n, lat_epi_op(s, EPI_OP_MAX, a, check_spec(sc, n, lat_epi_const(s, 0.0f)), -1, -1));
        return check_spec(sc, n, lat_epi_op(s, EPI_OP_MUL, a, a, -1, -1));
    }
    if (strcmp(op, "softcap") == 0) {
        /* c * tanh(x / c); a constant cap folds 1/c at compile time */
        if (argc != 2) { sfail(sc->p, n->line, "'softcap' takes a cap and a value: (softcap c x)"); return -1; }
        int c = parse_expr(sc, n->items[1]), x = parse_expr(sc, n->items[2]);
        if (c < 0 || x < 0) return -1;
        int inv;
        if (s->nodes[c].kind == NODE_CONST) {
            if (!(s->nodes[c].value > 0.0f)) { sfail(sc->p, n->line, "softcap: the cap must be positive"); return -1; }
            inv = lat_epi_const(s, (float)(1.0 / (double)s->nodes[c].value));
        } else {
            inv = lat_epi_op(s, EPI_OP_RCP, c, -1, -1, -1);
        }
        int t = lat_epi_op(s, EPI_OP_MUL, x, inv, -1, -1);
        t = lat_epi_op(s, EPI_OP_TANH, t, -1, -1, -1);
        return check_spec(sc, n, lat_epi_op(s, EPI_OP_MUL, c, t, -1, -1));
    }
    if (strcmp(op, "select") == 0) {
        static const char *const cmps[] = { "<", "<=", ">", ">=", "==", "!=" };
        if (argc != 3 || !n->items[1]->is_list || n->items[1]->count != 3 || n->items[1]->items[0]->is_list) {
            sfail(sc->p, n->line, "select is (select (cmp a b) then else) with cmp one of < <= > >= == !=");
            return -1;
        }
        const SNode *cond = n->items[1];
        int which = -1;
        for (int k = 0; k < 6; k++) if (strcmp(cond->items[0]->atom, cmps[k]) == 0) which = k;
        if (which < 0) { sfail(sc->p, cond->line, "unknown comparison '%s' in select", cond->items[0]->atom); return -1; }
        int a = parse_expr(sc, cond->items[1]), b = parse_expr(sc, cond->items[2]);
        int t = parse_expr(sc, n->items[2]), e = parse_expr(sc, n->items[3]);
        if (a < 0 || b < 0 || t < 0 || e < 0) return -1;
        return check_spec(sc, n, lat_epi_op(s, (EpiOp)(EPI_OP_SEL_LT + which), a, b, t, e));
    }
    sfail(sc->p, n->line, "unknown operator '%s' in an epilogue expression", op);
    return -1;
}

static bool parse_dtype(const char *s, EpiDtype *dt) {
    if (strcmp(s, "f32") == 0) *dt = EPI_DT_F32;
    else if (strcmp(s, "bf16") == 0) *dt = EPI_DT_BF16;
    else if (strcmp(s, "u32") == 0) *dt = EPI_DT_U32;
    else if (strcmp(s, "i32") == 0) *dt = EPI_DT_I32;
    else return false;
    return true;
}

static const char *clause_atom(Scope *sc, const SNode *cl, int i, const char *what) {
    if (i >= cl->count || cl->items[i]->is_list) {
        sfail(sc->p, cl->line, "'%s' clause: expected %s", cl->items[0]->atom, what);
        return NULL;
    }
    return cl->items[i]->atom;
}

static int scalar_input_index(Scope *sc, const SNode *at, const char *name, const char *what) {
    const NameEntry *e = scope_find(sc, name);
    if (!e || e->kind != NAME_U32) { sfail(sc->p, at->line, "%s '%s' must be declared as (scalar %s u32)", what, name, name); return -1; }
    return e->id;
}

static void parse_out_clause(Scope *sc, const SNode *cl) {
    EpilogueSpec *s = sc->spec;
    const char *name = clause_atom(sc, cl, 1, "an output name");
    const char *fmt = clause_atom(sc, cl, 2, "a format (f32, bf16, fp8 or nvfp4)");
    if (!name || !fmt) return;
    if (cl->count < 4) { sfail(sc->p, cl->line, "(out %s %s ...) needs a value expression", name, fmt); return; }
    EpiFormat f;
    if (strcmp(fmt, "f32") == 0) f = EPI_FMT_F32;
    else if (strcmp(fmt, "bf16") == 0) f = EPI_FMT_BF16;
    else if (strcmp(fmt, "fp8") == 0) f = EPI_FMT_FP8;
    else if (strcmp(fmt, "nvfp4") == 0) f = EPI_FMT_NVFP4;
    else { sfail(sc->p, cl->line, "unknown output format '%s' (expected f32, bf16, fp8 or nvfp4)", fmt); return; }
    int value = parse_expr(sc, cl->items[3]);
    if (value < 0) return;
    EpiOutOpts o;
    lat_epi_out_opts_init(&o);
    if (f == EPI_FMT_NVFP4) o.fixed_scale = 0.375f;
    for (int i = 4; i < cl->count && !sc->p->failed; i++) {
        const SNode *opt = cl->items[i];
        const char *key = opt->is_list ? (opt->count > 0 && !opt->items[0]->is_list ? opt->items[0]->atom : "") : opt->atom;
        bool ok = false;
        if (!opt->is_list && strcmp(key, "accum") == 0 && (f == EPI_FMT_F32 || f == EPI_FMT_BF16)) { o.accumulate = true; ok = true; }
        else if (!opt->is_list && strcmp(key, "rowwise") == 0 && f == EPI_FMT_FP8) { o.scale_mode = EPI_SCALE_ROWWISE; ok = true; }
        else if (!opt->is_list && strcmp(key, "rht16") == 0 && f == EPI_FMT_NVFP4) { o.rht16 = true; ok = true; }
        else if (opt->is_list && opt->count == 2 && !opt->items[1]->is_list &&
                 ((strcmp(key, "scale") == 0 && f == EPI_FMT_FP8) || (strcmp(key, "dscale") == 0 && f == EPI_FMT_NVFP4))) {
            ok = true;
            if (strcmp(opt->items[1]->atom, "tensor") == 0) o.scale_mode = EPI_SCALE_TENSOR;
            else if (!parse_number(opt->items[1]->atom, &o.fixed_scale)) {
                sfail(sc->p, opt->line, "(%s ...) takes a positive number or 'tensor'", key);
                return;
            }
        } else if (opt->is_list && opt->count == 2 && strcmp(key, "amax") == 0 && f == EPI_FMT_FP8) {
            o.amax_node = parse_expr(sc, opt->items[1]);
            ok = o.amax_node >= 0;
            if (!ok) return;
        } else if (opt->is_list && opt->count == 2 && !opt->items[1]->is_list && strcmp(key, "rht16") == 0 && f == EPI_FMT_NVFP4) {
            o.rht_flag_input = scalar_input_index(sc, opt, opt->items[1]->atom, "the RHT flag");
            ok = o.rht_flag_input >= 0;
            if (!ok) return;
        } else if (opt->is_list && opt->count == 2 && !opt->items[1]->is_list && strcmp(key, "sr") == 0 && f == EPI_FMT_NVFP4) {
            o.sr_seed_input = scalar_input_index(sc, opt, opt->items[1]->atom, "the SR seed");
            ok = o.sr_seed_input >= 0;
            if (!ok) return;
        }
        if (!ok) {
            sfail(sc->p, opt->line, "unknown option '%s' for a %s output (f32/bf16: accum; fp8: (scale <num>|tensor), rowwise, (amax expr); nvfp4: (dscale <num>|tensor), rht16, (rht16 flag), (sr seed))",
                  key[0] ? key : "(...)", fmt);
            return;
        }
    }
    if (o.amax_node >= 0 && o.scale_mode != EPI_SCALE_ROWWISE) { sfail(sc->p, cl->line, "(amax ...) only applies to rowwise fp8 outputs"); return; }
    check_spec(sc, cl, lat_epi_out(s, name, f, value, &o));
}

static void parse_clause(Scope *sc, const SNode *cl) {
    EpilogueSpec *s = sc->spec;
    if (!cl->is_list || cl->count == 0 || cl->items[0]->is_list) {
        sfail(sc->p, cl->line, "expected a clause like (out name fmt expr), got '%s'", cl->is_list ? "(...)" : cl->atom);
        return;
    }
    const char *head = cl->items[0]->atom;
    static const struct { const char *head; EpiInputKind kind; } inputs[] = {
        { "scalar", EPI_IN_SCALAR }, { "colvec", EPI_IN_COLVEC }, { "rowvec", EPI_IN_ROWVEC },
        { "matrix", EPI_IN_MATRIX }, { "in", EPI_IN_MATRIX },
    };
    for (size_t i = 0; i < sizeof(inputs) / sizeof(inputs[0]); i++) {
        if (strcmp(head, inputs[i].head) != 0) continue;
        const char *name = clause_atom(sc, cl, 1, "a name");
        const char *ty = clause_atom(sc, cl, 2, "an element type");
        if (!name || !ty) return;
        if (cl->count != 3) { sfail(sc->p, cl->line, "(%s name type) takes exactly a name and a type", head); return; }
        EpiDtype dt;
        if (!parse_dtype(ty, &dt)) { sfail(sc->p, cl->line, "unknown element type '%s' (f32, bf16, u32 or i32)", ty); return; }
        if (scope_find(sc, name)) { sfail(sc->p, cl->line, "'%s' is already defined", name); return; }
        int id = check_spec(sc, cl, lat_epi_input(s, name, inputs[i].kind, dt));
        if (id < 0) return;
        NameKind k = dt == EPI_DT_U32 ? NAME_U32 : dt == EPI_DT_I32 ? NAME_INDEX : NAME_VALUE;
        scope_add(sc, cl, name, k, id);
        return;
    }
    if (strcmp(head, "let") == 0) {
        const char *name = clause_atom(sc, cl, 1, "a name");
        if (!name) return;
        if (cl->count != 3) { sfail(sc->p, cl->line, "(let name expr) takes a name and one expression"); return; }
        int v = parse_expr(sc, cl->items[2]);
        if (v >= 0) scope_add(sc, cl, name, NAME_VALUE, v);
        return;
    }
    if (strcmp(head, "out") == 0) { parse_out_clause(sc, cl); return; }
    if (strcmp(head, "rowout") == 0) {
        const char *name = clause_atom(sc, cl, 1, "an output name");
        if (!name) return;
        if (cl->count != 3) { sfail(sc->p, cl->line, "(rowout name expr) takes a name and one expression"); return; }
        int v = parse_expr(sc, cl->items[2]);
        if (v >= 0) check_spec(sc, cl, lat_epi_out(s, name, EPI_FMT_ROW, v, NULL));
        return;
    }
    if (strcmp(head, "pick") == 0) {
        const char *name = clause_atom(sc, cl, 1, "an output name");
        if (!name) return;
        if (cl->count != 4 || cl->items[3]->is_list) { sfail(sc->p, cl->line, "(pick name expr idx) takes a name, a value and an i32 rowvec of columns"); return; }
        int v = parse_expr(sc, cl->items[2]);
        if (v < 0) return;
        const NameEntry *e = scope_find(sc, cl->items[3]->atom);
        if (!e || e->kind != NAME_INDEX) { sfail(sc->p, cl->line, "pick: '%s' must be declared as (rowvec %s i32)", cl->items[3]->atom, cl->items[3]->atom); return; }
        EpiOutOpts o;
        lat_epi_out_opts_init(&o);
        o.index_input = e->id;
        check_spec(sc, cl, lat_epi_out(s, name, EPI_FMT_PICK, v, &o));
        return;
    }
    if (strcmp(head, "rowreduce") == 0) {
        const char *name = clause_atom(sc, cl, 1, "a name");
        const char *opn = clause_atom(sc, cl, 2, "a reduction (sum, sumsq, max, absmax or lse)");
        if (!name || !opn) return;
        if (cl->count != 4) { sfail(sc->p, cl->line, "(rowreduce name op expr) takes a name, an op and one expression"); return; }
        static const char *const ops[] = { "sum", "sumsq", "max", "absmax", "lse" };
        int op = -1;
        for (int k = 0; k < 5; k++) if (strcmp(opn, ops[k]) == 0) op = k;
        if (op < 0) { sfail(sc->p, cl->line, "unknown row reduction '%s' (sum, sumsq, max, absmax or lse)", opn); return; }
        if (scope_find(sc, name)) { sfail(sc->p, cl->line, "'%s' is already defined", name); return; }
        int v = parse_expr(sc, cl->items[3]);
        if (v < 0) return;
        int id = check_spec(sc, cl, lat_epi_rowreduce(s, name, (EpiReduceOp)op, v));
        if (id < 0) return;
        scope_add(sc, cl, name, s->ctx == EPI_CTX_GEMM ? NAME_GEMM_REDUCE : NAME_VALUE, id);
        return;
    }
    sfail(sc->p, cl->line, "unknown epilogue clause '%s' (expected scalar, colvec, rowvec, matrix, in, let, out, rowout, pick or rowreduce)", head);
}

EpilogueSpec *lat_epi_parse(const char *src, EpiContext ctx, char *err, size_t err_len, int *err_line) {
    if (err_len) err[0] = '\0';
    if (err_line) *err_line = 0;
    SParse p = { .src = src, .line = 0, .err = err, .err_len = err_len, .err_line = err_line };
    EpilogueSpec *s = lat_epi_new(ctx);
    Scope *sc = (Scope *)calloc(1, sizeof(Scope));
    if (!s || !sc) {
        free(sc);
        lat_epi_free(s);
        snprintf(err, err_len, "out of memory");
        return NULL;
    }
    sc->spec = s;
    sc->p = &p;
    while (!p.failed) {
        SNode *cl = sparse_one(&p, 0);
        if (!cl) break;
        parse_clause(sc, cl);
        sfree(cl);
    }
    if (!p.failed && s->n_outs == 0 && s->n_reds == 0) sfail(&p, 0, "an epilogue needs at least one (out ...), (rowout ...), (pick ...) or (rowreduce ...)");
    free(sc);
    if (p.failed) {
        lat_epi_free(s);
        return NULL;
    }
    return s;
}
