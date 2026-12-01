#include "p0_ir.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ============================================================================
 * IR Construction Helpers
 * ============================================================================ */

P0Func *p0_func_new(const char *name, int fidx, int param_count, bool is_safe) {
    P0Func *fn = (P0Func *)calloc(1, sizeof(P0Func));
    if (!fn) return NULL;
    snprintf(fn->name, sizeof(fn->name), "%.63s", name);
    fn->fidx = fidx;
    fn->param_count = param_count;
    fn->is_safe = is_safe;
    return fn;
}

void p0_func_free(P0Func *fn) {
    if (!fn) return;
    free(fn->insts);
    free(fn->vreg_reg);
    free(fn->vreg_spill);
    free(fn->vreg_is_local);
    free(fn);
}

int32_t p0_new_vreg(P0Func *fn, bool is_local) {
    int32_t id = fn->vreg_count++;
    fn->vreg_is_local = (bool *)realloc(fn->vreg_is_local, (size_t)fn->vreg_count * sizeof(bool));
    fn->vreg_is_local[id] = is_local;
    return id;
}

int32_t p0_new_label(P0Func *fn) {
    return fn->label_count++;
}

int p0_emit(P0Func *fn, P0Inst in) {
    if (fn->inst_count >= fn->inst_cap) {
        fn->inst_cap = fn->inst_cap ? fn->inst_cap * 2 : 128;
        fn->insts = (P0Inst *)realloc(fn->insts, (size_t)fn->inst_cap * sizeof(P0Inst));
    }
    in.dead = false;
    if (in.src_line == 0) {
        in.src_line = fn->cur_src_line;
        in.src_file = fn->cur_src_file;
    }
    fn->insts[fn->inst_count] = in;
    return fn->inst_count++;
}

void p0_mod_init(P0Module *m) {
    memset(m, 0, sizeof(*m));
}

void p0_mod_add(P0Module *m, P0Func *fn) {
    if (m->func_count >= m->func_cap) {
        m->func_cap = m->func_cap ? m->func_cap * 2 : 32;
        m->funcs = (P0Func **)realloc(m->funcs, (size_t)m->func_cap * sizeof(P0Func *));
    }
    m->funcs[m->func_count++] = fn;
}

#include "p0_op_names.inc"
static int32_t p0_branch_label(const P0Inst *in);
_Static_assert(P0_OP_NAME_COUNT == P0_GPU_F64 + 1, "regenerate src/p0_op_names.inc (tools/gen_p0_op_names.py)");

void p0_dump(const P0Func *fn, const char *when) {
    fprintf(stderr, "== %s (%s): %d vregs, %d labels\n", fn->name, when, fn->vreg_count, fn->label_count);
    for (int i = 0; i < fn->inst_count; i++) {
        const P0Inst *in = &fn->insts[i];
        if (in->dead) continue;
        const char *name = (unsigned)in->op < P0_OP_NAME_COUNT ? P0_OP_NAMES[in->op] : "?";
        if (in->op == P0_LABEL) { fprintf(stderr, "L%d:\n", in->aux); continue; }
        fprintf(stderr, "  %4d %-14s", i, name);
        if (in->dst >= 0) fprintf(stderr, " v%d =", in->dst);
        if (in->src0 >= 0) fprintf(stderr, " v%d", in->src0);
        if (in->src1 >= 0) fprintf(stderr, " v%d", in->src1);
        if (in->src2 >= 0) fprintf(stderr, " v%d", in->src2);
        if (in->op == P0_CALL) {
            P0Intrin k = p0_intrinsic_of(in->aux);
            fprintf(stderr, " %s%d(", k ? "intrinsic#" : "f", k ? (int)k : in->aux);
            for (int a = 0; a < (int)in->imm && a < P0_MAX_CALL_ARGS; a++) fprintf(stderr, "%sv%d", a ? ", " : "", in->call_args[a]);
            fprintf(stderr, ")\n");
            continue;
        }
        int32_t lbl = p0_branch_label(in);
        if (lbl >= 0) fprintf(stderr, " -> L%d", lbl);
        if (in->op == P0_CBR_CMP || in->op == P0_CBR_CMP_IMM) fprintf(stderr, " cc=%d", (int)p0_cbr_cc(in->aux));
        fprintf(stderr, " imm=%lld aux=%d\n", (long long)in->imm, in->aux);
    }
}

int p0_intrinsic_fidx(P0Intrin k) { return -1000 - (int)k; }

P0Intrin p0_intrinsic_of(int fidx) {
    int k = -1000 - fidx;
    return (fidx <= -1001 && k <= (int)P0_INTRIN_LAST) ? (P0Intrin)k : P0_INTRIN_NONE;
}

uint16_t p0_intrinsic_clobbers(P0Intrin k) {
    /* bit numbers are the x86 register numbers: rax 0, rcx 1, rdx 2 */
    switch (k) {
        case P0_INTRIN_AND64: case P0_INTRIN_OR64: return (1u << 0) | (1u << 2);
        case P0_INTRIN_UDIV: case P0_INTRIN_UREM: return (1u << 0) | (1u << 2);
        /* syscall writes rcx and r11; the kernel-ABI shuffle writes r10 */
        case P0_INTRIN_SYSCALL: return (1u << 0) | (1u << 1) | (1u << 2) | (1u << 10) | (1u << 11);
        /* a real call: every caller-saved register */
        case P0_INTRIN_CALL_PTR: return (1u << 0) | (1u << 1) | (1u << 2) | (1u << 6) | (1u << 7) |
                                        (1u << 8) | (1u << 9) | (1u << 10) | (1u << 11);
        case P0_INTRIN_MFENCE: case P0_INTRIN_PAUSE: case P0_INTRIN_COMPILER_FENCE:
        case P0_INTRIN_PREFETCH: return 1u << 0; /* the call's result register */
        default: return 1u << 0;
    }
}

P0Func *p0_mod_find(const P0Module *cm, int fidx) {
    if (fidx < 0) return NULL;
    /* the index is a cache: rebuilt (linear) whenever functions were added since */
    P0Module *m = (P0Module *)cm;
    if (m->indexed_funcs != m->func_count) {
        int maxf = -1;
        for (int i = 0; i < m->func_count; i++) if (m->funcs[i]->fidx > maxf) maxf = m->funcs[i]->fidx;
        free(m->by_fidx);
        m->by_fidx_len = maxf + 1;
        m->by_fidx = (P0Func **)calloc((size_t)(m->by_fidx_len > 0 ? m->by_fidx_len : 1), sizeof(P0Func *));
        for (int i = 0; i < m->func_count; i++) {
            /* the first function with an index wins, as the linear search did */
            if (m->funcs[i]->fidx >= 0 && !m->by_fidx[m->funcs[i]->fidx]) m->by_fidx[m->funcs[i]->fidx] = m->funcs[i];
        }
        m->indexed_funcs = m->func_count;
    }
    return fidx < m->by_fidx_len ? m->by_fidx[fidx] : NULL;
}

void p0_mod_free(P0Module *m) {
    for (int i = 0; i < m->func_count; i++) p0_func_free(m->funcs[i]);
    free(m->funcs);
    free(m->by_fidx);
    free(m->site_counts);
    memset(m, 0, sizeof(*m));
}

/* No side effect and cannot trap, so the instruction may run speculatively (if-conversion,
 * eager select arms). Divisions by a register, memory access, calls and branches are not. */
bool p0_op_is_pure(P0Op op) {
    switch (op) {
        case P0_CONST: case P0_MOV:
        case P0_ADD: case P0_SUB: case P0_ADD32: case P0_SUB32: case P0_MUL: case P0_UMULH64: case P0_SMULH64:
        case P0_AND: case P0_ANDN: case P0_OR: case P0_XOR:
        case P0_SHL: case P0_ASHR: case P0_LSHR:
        case P0_ADD_IMM: case P0_ADD3_IMM: case P0_SUB_IMM: case P0_MUL_IMM: case P0_SDIV_IMM: case P0_SREM_IMM:
        case P0_AND_IMM: case P0_OR_IMM: case P0_XOR_IMM:
        case P0_SHL_IMM: case P0_ASHR_IMM: case P0_LSHR_IMM:
        case P0_ROL32: case P0_ROR32: case P0_ROL64: case P0_ROR64:
        case P0_NEG: case P0_NOT: case P0_NOT32: case P0_LNOT: case P0_SELECT: case P0_SELECT_CMP_IMM:
        case P0_CLZ64: case P0_CTZ64: case P0_POPCNT64:
        case P0_BSWAP16: case P0_BSWAP32: case P0_BSWAP64: case P0_CRC32Q:
        case P0_CMP: case P0_CMP_IMM:
        case P0_F32_ADD: case P0_F32_SUB: case P0_F32_MUL: case P0_F32_DIV:
        case P0_F32_MIN: case P0_F32_MAX:
        case P0_F32_LT: case P0_F32_GT: case P0_F32_NEG: case P0_F32_ABS: case P0_F32_SQRT:
        case P0_F32_FROM_INT: case P0_F32_TO_INT:
        case P0_GPU_SREG: case P0_GPU_FMA: case P0_GPU_MATH: case P0_GPU_CVT: case P0_GPU_F64:
        case P0_VF32_SPLAT: case P0_VF32_ADD: case P0_VF32_SUB: case P0_VF32_MUL: case P0_VF32_FMADD: case P0_VF32_DIV:
        case P0_VF32_MIN: case P0_VF32_MAX: case P0_VF32_SQRT: case P0_VF32_CMP: case P0_VF32_BLENDV:
        case P0_VF32_HSUM: case P0_VF32_MOVEMASK:
        case P0_VAES_ENC: case P0_VAES_ENCLAST: case P0_VAES_DEC: case P0_VAES_DECLAST: case P0_VPCLMUL:
        case P0_VI32_ALU: case P0_VI32_SPLAT: case P0_VI32_SHIFT_IMM:
        case P0_VF64_ALU: case P0_VF64_SPLAT: case P0_VF64_FMADD: case P0_VF64_SQRT:
        case P0_VCVT_UNARY: case P0_VSHA256:
        case P0_VF32X2_PACK: case P0_VF32X2_SPLAT: case P0_VF32X2_ADD: case P0_VF32X2_SUB:
        case P0_VF32X2_MUL: case P0_VF32X2_DIV: case P0_VF32X2_HADD:
        case P0_VI64_SPLAT: case P0_VI64_ADD: case P0_VI64_SUB: case P0_VI64_MUL:
        case P0_VI64_AND: case P0_VI64_OR: case P0_VI64_XOR:
        case P0_VI64_ASHR_IMM: case P0_VI64_LSHR_IMM: case P0_VI64_SHL_IMM:
        case P0_VI64_ROR_IMM: case P0_VI64_PERMQ: case P0_VI64_PSHUFB: case P0_VI64_ROR_MASK:
        case P0_VI64_PACK2: case P0_VI64_COMBINE2:
        case P0_VI64_PMULUDQ: case P0_VI64_CMPGT: case P0_VI64_BLENDV:
        case P0_VU32_ADD: case P0_VU32_SUB: case P0_VU32_XOR: case P0_VU32_AND: case P0_VU32_OR:
        case P0_VU32_ROL_IMM: case P0_VU32_SHUFD: case P0_VU32_PSHUFB: case P0_VU32_ROL_MASK:
        case P0_LEA_SYM: case P0_LEA_FRAME: case P0_LEA_GOT: case P0_LEA_TLS:
            return true;
        default:
            return false;
    }
}

static bool p0_op_is_store(P0Op op) {
    switch (op) {
        case P0_STORE8: case P0_STORE16: case P0_STORE32: case P0_STORE64: case P0_STORE_IDX:
        case P0_VF32_STORE_IDX: case P0_VF32X2_STORE: case P0_VI64_STORE_IDX: case P0_VU32_STORE:
        case P0_SIMD_COPY:
        case P0_GPU_SMEM_ST: case P0_GPU_V4_ST: case P0_GPU_CP_ASYNC: case P0_GPU_ATOMIC:
            return true;
        default:
            return false;
    }
}

static bool p0_op_is_load(P0Op op) {
    switch (op) {
        case P0_LOAD8: case P0_LOAD16: case P0_LOAD32: case P0_LOAD64: case P0_LOAD_IDX:
        case P0_VF32_LOAD_IDX: case P0_VF32_ADD_MEM: case P0_VF32_MUL_MEM: case P0_VF32X2_LOAD:
        case P0_VI64_LOAD_IDX: case P0_VI64_BROADCAST_IDX: case P0_VI64_ADD_MEM: case P0_VI64_PACK2_IDX:
        case P0_VU32_LOAD:
        case P0_SIMD_COPY: case P0_SIMD_CMPEQ_U8X32: case P0_SIMD_CMPEQ_MEM_U8X32:
        case P0_GPU_SMEM_LD: case P0_GPU_V4_LD: case P0_GPU_LDMATRIX: case P0_GPU_ATOMIC:
            return true;
        default:
            return false;
    }
}

static bool p0_out_ensure(P0Inst **buf, int *cap, int need) {
    if (need <= *cap) return true;
    int next = (*cap > 0) ? *cap : 256;
    while (next < need) {
        if (next > INT32_MAX / 2) { next = need; break; }
        next *= 2;
    }
    P0Inst *nb = (P0Inst *)realloc(*buf, (size_t)next * sizeof(P0Inst));
    if (!nb) return false;
    *buf = nb;
    *cap = next;
    return true;
}

static bool p0_out_push(P0Inst **buf, int *len, int *cap, P0Inst in) {
    if (!p0_out_ensure(buf, cap, *len + 1)) return false;
    (*buf)[(*len)++] = in;
    return true;
}

static P0CmpOp p0_invert_cc(P0CmpOp cc) {
    switch (cc) {
        case P0_CC_EQ:  return P0_CC_NE;
        case P0_CC_NE:  return P0_CC_EQ;
        case P0_CC_LT:  return P0_CC_GE;
        case P0_CC_LE:  return P0_CC_GT;
        case P0_CC_GT:  return P0_CC_LE;
        case P0_CC_GE:  return P0_CC_LT;
        case P0_CC_ULT: return P0_CC_UGE;
        case P0_CC_ULE: return P0_CC_UGT;
        case P0_CC_UGT: return P0_CC_ULE;
        case P0_CC_UGE: return P0_CC_ULT;
    }
    return P0_CC_NE;
}

static bool is_pow2_i64(int64_t v, int *out_shift) {
    if (v <= 0 || (v & (v - 1)) != 0) return false;
    int s = 0;
    while ((v >> s) > 1) s++;
    *out_shift = s;
    return true;
}

static bool fits_i32(int64_t v) {
    return v >= -2147483648LL && v <= 2147483647LL;
}

int32_t p0_cbr_aux(P0CmpOp cc, int32_t label) {
    if (!p0_cbr_label_fits(label)) {
        /* A truncated label would jump to an unrelated block, so stop instead of miscompiling. */
        fprintf(stderr, "internal error: CBR_CMP label %d exceeds the 16-bit label field\n", (int)label);
        abort();
    }
    return ((int32_t)cc << 16) | label;
}

/* Label targeted by a branch instruction, or -1 if the instruction does not branch. */
static int32_t p0_branch_label(const P0Inst *in) {
    switch (in->op) {
        case P0_BR: case P0_CBR_ZERO: case P0_CBR_NONZERO: return in->aux;
        case P0_CBR_BITMASK: return (in->aux < 0) ? -(in->aux + 1) : in->aux;
        case P0_CBR_CMP: case P0_CBR_CMP_IMM: case P0_CBR_F32: return p0_cbr_label(in->aux);
        default:                                           return -1;
    }
}

static void p0_set_branch_label(P0Inst *in, int32_t lbl) {
    switch (in->op) {
        case P0_BR: case P0_CBR_ZERO: case P0_CBR_NONZERO:
            in->aux = lbl;
            break;
        case P0_CBR_BITMASK:
            in->aux = (in->aux < 0) ? -(lbl + 1) : lbl;
            break;
        case P0_CBR_CMP: case P0_CBR_CMP_IMM: case P0_CBR_F32:
            in->aux = p0_cbr_aux(p0_cbr_cc(in->aux), lbl);
            break;
        default:
            break;
    }
}

/* Map label id -> index of its LABEL instruction (-1 if absent). Caller frees. */
static int *p0_label_positions(const P0Func *fn) {
    int nl = fn->label_count;
    int *lbl_pos = (int *)malloc((size_t)(nl > 0 ? nl : 1) * sizeof(int));
    for (int l = 0; l < nl; l++) lbl_pos[l] = -1;
    for (int i = 0; i < fn->inst_count; i++) {
        const P0Inst *in = &fn->insts[i];
        if (!in->dead && in->op == P0_LABEL && in->aux >= 0 && in->aux < nl) lbl_pos[in->aux] = i;
    }
    return lbl_pos;
}

/*
 * Is the unconditional BR at back_idx the back edge of a natural loop? Returns the
 * index of the header LABEL, or -1. A backward BR alone is not enough: switch
 * lowering jumps back to a `default` that sits in skipped-over code. We require:
 *   - the header is entered by falling through from the preceding instruction,
 *     so code placed right before the header runs once on loop entry;
 *   - no branch outside [hdr, back_idx] targets a label inside it, so the region
 *     has a single entry and back_idx is the last back edge to the header.
 */
static int p0_natural_loop_header(const P0Func *fn, const int *lbl_pos, int back_idx) {
    const P0Inst *br = &fn->insts[back_idx];
    if (br->dead || br->op != P0_BR || br->aux < 0 || br->aux >= fn->label_count) return -1;
    int hdr = lbl_pos[br->aux];
    if (hdr < 0 || hdr >= back_idx) return -1;

    for (int k = hdr - 1; k >= 0; k--) {
        const P0Inst *prev = &fn->insts[k];
        if (prev->dead) continue;
        if (prev->op == P0_BR || prev->op == P0_RET) return -1;
        break;
    }

    for (int j = 0; j < fn->inst_count; j++) {
        if (j >= hdr && j <= back_idx) continue;
        const P0Inst *in = &fn->insts[j];
        if (in->dead) continue;
        int32_t lbl = p0_branch_label(in);
        if (lbl < 0 || lbl >= fn->label_count) continue;
        int pos = lbl_pos[lbl];
        if (pos >= hdr && pos <= back_idx) return -1;
    }
    return hdr;
}

/*
 * Set of vregs written since the last block boundary. The per-block passes keep
 * per-vreg facts (known constant, defining instruction, copy alias) that become
 * invalid at every LABEL. Resetting all vreg_count entries per label made the
 * passes O(labels * vregs); resetting just the touched entries keeps them linear.
 */
typedef struct {
    int32_t *vregs;
    bool    *in_set;
    int      count;
} P0TouchedSet;

static void touched_init(P0TouchedSet *ts, int nv) {
    ts->vregs = (int32_t *)malloc((size_t)nv * sizeof(int32_t));
    ts->in_set = (bool *)calloc((size_t)nv, sizeof(bool));
    ts->count = 0;
}

static void touched_add(P0TouchedSet *ts, int32_t v) {
    if (ts->in_set[v]) return;
    ts->in_set[v] = true;
    ts->vregs[ts->count++] = v;
}

/* Forget the set's contents; the caller resets its own per-vreg arrays first. */
static void touched_clear(P0TouchedSet *ts) {
    for (int j = 0; j < ts->count; j++) ts->in_set[ts->vregs[j]] = false;
    ts->count = 0;
}

static void touched_free(P0TouchedSet *ts) {
    free(ts->vregs);
    free(ts->in_set);
}

/* Give a synthesized instruction the source position of the one it stands in for */
static P0Inst p0_at_src_of(P0Inst in, const P0Inst *origin) {
    in.src_line = origin->src_line;
    in.src_file = origin->src_file;
    return in;
}

/* ============================================================================
 * Pass 1: IR-Level Function Inlining
 * ============================================================================ */

static void remap_inst_vregs(P0Inst *in, int32_t vbase, int32_t lbase) {
    if (in->dst >= 0)  in->dst += vbase;
    if (in->src0 >= 0) in->src0 += vbase;
    if (in->src1 >= 0) in->src1 += vbase;
    if (in->src2 >= 0) in->src2 += vbase;
    if (in->op == P0_CALL || in->op == P0_GPU_MMA) {
        for (int a = 0; a < (int)in->imm && a < P0_MAX_CALL_ARGS; a++) {
            if (in->call_args[a] >= 0) in->call_args[a] += vbase;
        }
    } else if (in->op == P0_LABEL || in->op == P0_BR ||
               in->op == P0_CBR_ZERO || in->op == P0_CBR_NONZERO) {
        in->aux += lbase;
    } else if (in->op == P0_CBR_BITMASK) {
        in->aux = (in->aux < 0) ? -(-(in->aux + 1) + lbase + 1) : (in->aux + lbase);
    } else if (in->op == P0_CBR_CMP || in->op == P0_CBR_CMP_IMM || in->op == P0_CBR_F32) {
        in->aux = p0_cbr_aux(p0_cbr_cc(in->aux), p0_cbr_label(in->aux) + lbase);
    }
}

static bool p0_func_has_loop(const P0Func *fn) {
    if (!fn || fn->label_count <= 0) return false;
    int *lbl_pos = p0_label_positions(fn);
    bool has_loop = false;
    for (int i = 0; i < fn->inst_count; i++) {
        if (fn->insts[i].dead) continue;
        int32_t lbl = p0_branch_label(&fn->insts[i]);
        if (lbl >= 0 && lbl < fn->label_count && lbl_pos[lbl] >= 0 && lbl_pos[lbl] < i) {
            has_loop = true;
            break;
        }
    }
    free(lbl_pos);
    return has_loop;
}

static int p0_count_call_sites_slow(const P0Module *mod, int fidx) {
    int cnt = 0;
    for (int f = 0; f < mod->func_count; f++) {
        const P0Func *fn = mod->funcs[f];
        for (int i = 0; i < fn->inst_count; i++) {
            if (!fn->insts[i].dead && fn->insts[i].op == P0_CALL && fn->insts[i].aux == fidx) cnt++;
        }
    }
    return cnt;
}

/* Live call sites of fidx across the module. Counted once (the scan per call used to make
 * inlining quadratic in module size); p0_inline_calls keeps the counts current. */
static int p0_count_call_sites(P0Module *mod, int fidx) {
    if (!mod->site_counts) {
        int maxf = 0;
        for (int f = 0; f < mod->func_count; f++) {
            const P0Func *fn = mod->funcs[f];
            if (fn->fidx > maxf) maxf = fn->fidx;
            for (int i = 0; i < fn->inst_count; i++)
                if (!fn->insts[i].dead && fn->insts[i].op == P0_CALL && fn->insts[i].aux > maxf) maxf = fn->insts[i].aux;
        }
        mod->site_counts_len = maxf + 1;
        mod->site_counts = (int *)calloc((size_t)mod->site_counts_len, sizeof(int));
        for (int f = 0; f < mod->func_count; f++) {
            const P0Func *fn = mod->funcs[f];
            for (int i = 0; i < fn->inst_count; i++) {
                const P0Inst *in = &fn->insts[i];
                if (!in->dead && in->op == P0_CALL && in->aux >= 0) mod->site_counts[in->aux]++;
            }
        }
    }
    if (fidx < 0) return 0;
    if (fidx >= mod->site_counts_len) return p0_count_call_sites_slow(mod, fidx); /* added later (rare) */
    return mod->site_counts[fidx];
}

static void p0_site_count_add(P0Module *mod, int fidx, int delta) {
    if (mod->site_counts && fidx >= 0 && fidx < mod->site_counts_len) mod->site_counts[fidx] += delta;
}

/* Explain why a call survived inlining in a @gpu fn; the PTX backend then rejects the fn. */
static void p0_report_gpu_call_left(const P0Module *mod, const P0Func *fn, const P0Inst *call) {
    const P0Func *cal = p0_mod_find(mod, call->aux);
    const char *why;
    if (!cal) why = "it is not a Lattice fn (extern calls are not available on the GPU)";
    else if (cal->is_gpu) why = "it is itself a @gpu kernel; launch it with gpu_launch instead";
    else if ((int)call->imm != cal->param_count) why = "the argument count does not match its parameters";
    else if (call->imm > P0_MAX_CALL_ARGS) why = "it takes too many arguments";
    else why = "it is recursive or nested too deeply (or too large) to inline";
    const char *callee = cal ? cal->name : mod->func_name ? mod->func_name(mod->func_name_ctx, call->aux) : NULL;
    fprintf(stderr, "error: @gpu fn '%s' calls '%s', which cannot be inlined: %s\n",
            fn->name, callee ? callee : "?", why);
}

/* PTX has no calls, so @gpu fns inline helpers regardless of the CPU size heuristics. The
 * round limit (each round inlines one more level of nesting) also stops on recursion. */
#define P0_GPU_INLINE_ROUNDS 32
#define P0_GPU_INLINE_MAX_INSTS 65536

void p0_inline_calls(P0Module *mod, P0Func *fn) {
    bool must_inline = fn->is_gpu;
    int rounds = must_inline ? P0_GPU_INLINE_ROUNDS : 3;
    for (int round = 0; round < rounds; round++) {
        bool changed = false;
        P0Inst *out = NULL;
        int out_cnt = 0, out_cap = fn->inst_count + 64;
        out = (P0Inst *)malloc((size_t)out_cap * sizeof(P0Inst));

        #define PUSH_OUT(inst_val) do { \
            if (out_cnt >= out_cap) { \
                out_cap *= 2; \
                out = (P0Inst *)realloc(out, (size_t)out_cap * sizeof(P0Inst)); \
            } \
            out[out_cnt++] = (inst_val); \
        } while (0)

        for (int i = 0; i < fn->inst_count; i++) {
            P0Inst in = fn->insts[i];
            if (in.dead) continue;
            if (in.op == P0_CALL) {
                P0Func *cal = p0_mod_find(mod, in.aux);
                /* Callee labels are renumbered from lbase; together with the return label they
                 * must stay encodable in a CBR_CMP label field. */
                bool labels_fit = cal && p0_cbr_label_fits(fn->label_count + cal->label_count);
                int cal_live = 0;
                if (cal) {
                    for (int k = 0; k < cal->inst_count; k++)
                        if (!cal->insts[k].dead) cal_live++;
                }
                int sites = cal ? p0_count_call_sites(mod, cal->fidx) : 0;
                bool cal_loop = cal ? p0_func_has_loop(cal) : false;
                /* Avoid bloating cold loop helpers called at many sites (e.g. varint slow paths),
                 * and never inline large loop-containing kernels into callers with calls (e.g. main),
                 * which destroys register allocation by mixing hot loop vregs with call-crossing vregs. */
                int max_live = (cal_loop && sites >= 3) ? 30 :
                               (cal_loop && fn->has_calls && cal_live > 50) ? 50 :
                               (sites <= 2 ? 750 : 160);
                bool within_budget = cal && (must_inline
                    ? out_cnt + cal_live < P0_GPU_INLINE_MAX_INSTS
                    : (cal_live <= max_live && fn->stack_buf_bytes + cal->stack_buf_bytes <= 2048 &&
                       out_cnt + cal_live < 8192));
                if (cal && !cal->is_gpu && cal != fn && within_budget &&
                    (int)in.imm == cal->param_count && in.imm <= P0_MAX_CALL_ARGS && labels_fit) {
                    /* the call goes away; the callee's own calls are copied in */
                    p0_site_count_add(mod, cal->fidx, -1);
                    for (int j = 0; j < cal->inst_count; j++)
                        if (!cal->insts[j].dead && cal->insts[j].op == P0_CALL) p0_site_count_add(mod, cal->insts[j].aux, +1);
                    int32_t frame_base = 0;
                    if (cal->stack_buf_bytes > 0) {
                        fn->stack_buf_bytes = (fn->stack_buf_bytes + 7) & ~7;
                        frame_base = fn->stack_buf_bytes;
                        fn->stack_buf_bytes += cal->stack_buf_bytes;
                    }
                    int32_t vbase = fn->vreg_count;
                    for (int v = 0; v < cal->vreg_count; v++) {
                        p0_new_vreg(fn, cal->vreg_is_local[v]);
                    }
                    int32_t lbase = fn->label_count;
                    fn->label_count += cal->label_count;
                    int32_t ret_lbl = p0_new_label(fn);
                    bool need_ret_lbl = false;

                    for (int j = 0; j < cal->inst_count; j++) {
                        P0Inst ci = cal->insts[j];
                        if (ci.dead) continue;
                        remap_inst_vregs(&ci, vbase, lbase);
                        if (ci.op == P0_LEA_FRAME && frame_base > 0) ci.imm += frame_base;
                        if (ci.op == P0_PARAM) {
                            int p = (int)ci.imm;
                            P0Inst mv = {0};
                            mv.op = P0_MOV; mv.dst = ci.dst; mv.src0 = in.call_args[p];
                            mv.src1 = -1; mv.src2 = -1;
                            /* Argument moves happen at the call site */
                            PUSH_OUT(p0_at_src_of(mv, &in));
                        } else if (ci.op == P0_RET) {
                            if (in.dst >= 0) {
                                P0Inst mv = {0};
                                mv.src1 = -1; mv.src2 = -1;
                                if (ci.src0 >= 0) {
                                    mv.op = P0_MOV; mv.dst = in.dst; mv.src0 = ci.src0;
                                } else {
                                    mv.op = P0_CONST; mv.dst = in.dst; mv.src0 = -1; mv.imm = 0;
                                }
                                PUSH_OUT(p0_at_src_of(mv, &ci));
                            }
                            /* Skip trailing jump if this is the very last instruction of callee */
                            bool is_last = true;
                            for (int k = j + 1; k < cal->inst_count; k++) {
                                if (!cal->insts[k].dead) { is_last = false; break; }
                            }
                            if (!is_last) {
                                P0Inst br = {0};
                                br.op = P0_BR; br.dst = -1; br.src0 = -1; br.src1 = -1; br.src2 = -1;
                                br.aux = ret_lbl;
                                PUSH_OUT(p0_at_src_of(br, &ci));
                                need_ret_lbl = true;
                            }
                        } else {
                            PUSH_OUT(ci);
                        }
                    }
                    int last_live = -1;
                    for (int k = cal->inst_count - 1; k >= 0; k--) {
                        if (!cal->insts[k].dead) { last_live = k; break; }
                    }
                    bool falls_off = (last_live < 0 || cal->insts[last_live].op != P0_RET);
                    if (falls_off && in.dst >= 0) {
                        P0Inst z = {0};
                        z.op = P0_CONST; z.dst = in.dst; z.src0 = -1; z.src1 = -1; z.src2 = -1; z.imm = 0;
                        PUSH_OUT(p0_at_src_of(z, &in));
                    }
                    if (need_ret_lbl) {
                        P0Inst lb = {0};
                        lb.op = P0_LABEL; lb.dst = -1; lb.src0 = -1; lb.src1 = -1; lb.src2 = -1;
                        lb.aux = ret_lbl;
                        PUSH_OUT(p0_at_src_of(lb, &in));
                    }
                    changed = true;
                    continue;
                }
            }
            PUSH_OUT(in);
        }
        #undef PUSH_OUT

        free(fn->insts);
        fn->insts = out;
        fn->inst_count = out_cnt;
        fn->inst_cap = out_cap;
        if (!changed) break;
    }

    /* Recompute has_calls */
    fn->has_calls = false;
    for (int i = 0; i < fn->inst_count; i++) {
        const P0Inst *in = &fn->insts[i];
        P0Intrin k = in->dead || in->op != P0_CALL ? P0_INTRIN_NONE : p0_intrinsic_of(in->aux);
        if (in->dead || in->op != P0_CALL || (k != P0_INTRIN_NONE && k != P0_INTRIN_CALL_PTR)) continue;
        fn->has_calls = true;
        if (must_inline) p0_report_gpu_call_left(mod, fn, in);
    }
}

/* ============================================================================
 * Pass 1b: Promote Immutable Single-Def Locals to SSA Vregs
 * ============================================================================ */

static void p0_pass_promote_single_def(P0Func *fn) {
    int nv = fn->vreg_count;
    if (nv <= 0 || fn->inst_count <= 0) return;

    int *def_cnt = (int *)calloc((size_t)nv, sizeof(int));
    int *def_pos = (int *)malloc((size_t)nv * sizeof(int));
    int *min_use = (int *)malloc((size_t)nv * sizeof(int));
    int *max_use = (int *)malloc((size_t)nv * sizeof(int));
    for (int v = 0; v < nv; v++) {
        def_pos[v] = -1;
        min_use[v] = fn->inst_count;
        max_use[v] = -1;
    }

    int nl = fn->label_count;
    int *lbl_pos = nl > 0 ? (int *)malloc((size_t)nl * sizeof(int)) : NULL;
    for (int l = 0; l < nl; l++) lbl_pos[l] = -1;

    for (int i = 0; i < fn->inst_count; i++) {
        const P0Inst *in = &fn->insts[i];
        if (in->dead) continue;
        if (in->op == P0_LABEL && in->aux >= 0 && in->aux < nl) lbl_pos[in->aux] = i;
        if (in->dst >= 0 && in->dst < nv) {
            def_cnt[in->dst]++;
            def_pos[in->dst] = i;
        }
        int32_t srcs[3] = { in->src0, in->src1, in->src2 };
        for (int s = 0; s < 3; s++) {
            int32_t v = srcs[s];
            if (v >= 0 && v < nv) {
                if (i < min_use[v]) min_use[v] = i;
                if (i > max_use[v]) max_use[v] = i;
            }
        }
        if (in->op == P0_CALL || in->op == P0_GPU_MMA) {
            for (int a = 0; a < (int)in->imm && a < P0_MAX_CALL_ARGS; a++) {
                int32_t v = in->call_args[a];
                if (v >= 0 && v < nv) {
                    if (i < min_use[v]) min_use[v] = i;
                    if (i > max_use[v]) max_use[v] = i;
                }
            }
        }
    }

    /* Collect all backedges (hdr < back) so we never promote a vreg defined inside a loop
     * that is used outside that loop (unroll4 clones non-local vregs inside loops). */
    int be_hdr[64], be_back[64], nbe = 0;
    for (int i = 0; i < fn->inst_count && nbe < 64; i++) {
        const P0Inst *in = &fn->insts[i];
        if (in->dead) continue;
        int32_t lbl = p0_branch_label(in);
        if (lbl >= 0 && lbl < nl && lbl_pos[lbl] >= 0 && lbl_pos[lbl] < i) {
            be_hdr[nbe] = lbl_pos[lbl];
            be_back[nbe] = i;
            nbe++;
        }
    }

    for (int v = 0; v < nv; v++) {
        if (!fn->vreg_is_local[v] || def_cnt[v] != 1) continue;
        int dp = def_pos[v];
        if (max_use[v] >= 0 && min_use[v] <= dp) continue;
        bool escapes_loop = false;
        for (int b = 0; b < nbe; b++) {
            if (dp >= be_hdr[b] && dp <= be_back[b]) {
                if (max_use[v] > be_back[b] || min_use[v] < be_hdr[b]) {
                    escapes_loop = true;
                    break;
                }
            }
        }
        if (!escapes_loop) fn->vreg_is_local[v] = false;
    }

    free(lbl_pos);
    free(def_cnt);
    free(def_pos);
    free(min_use);
    free(max_use);
}

/* ============================================================================
 * Pass 2: Constant Folding, Algebraic Simplification & Addressing-Mode Folding
 * ============================================================================ */

static int64_t eval_cmp(P0CmpOp cc, int64_t a, int64_t b) {
    switch (cc) {
        case P0_CC_EQ:  return a == b;
        case P0_CC_NE:  return a != b;
        case P0_CC_LT:  return a < b;
        case P0_CC_LE:  return a <= b;
        case P0_CC_GT:  return a > b;
        case P0_CC_GE:  return a >= b;
        case P0_CC_ULT: return (uint64_t)a < (uint64_t)b;
        case P0_CC_ULE: return (uint64_t)a <= (uint64_t)b;
        case P0_CC_UGT: return (uint64_t)a > (uint64_t)b;
        case P0_CC_UGE: return (uint64_t)a >= (uint64_t)b;
    }
    return 0;
}

/*
 * Does local vreg v hold the same value at position to as at position from (from < to)?
 * A write in between breaks that, and so does a write after `to` in a loop whose back edge
 * re-enters (from, to]: on the next iteration `to` sees the new value but `from` did not run.
 */
static bool p0_local_unchanged_between(const P0Func *fn, int32_t v, int from, int to) {
    for (int k = from + 1; k < to; k++) {
        if (!fn->insts[k].dead && fn->insts[k].dst == v) return false;
    }
    int *lbl_pos = p0_label_positions(fn);
    bool written = false, ok = true;
    for (int b = to; b < fn->inst_count && ok; b++) {
        const P0Inst *bi = &fn->insts[b];
        if (bi->dead) continue;
        if (bi->dst == v) written = true;
        int32_t lbl = p0_branch_label(bi);
        if (!written || lbl < 0 || lbl >= fn->label_count) continue;
        if (lbl_pos[lbl] > from && lbl_pos[lbl] <= to) ok = false;
    }
    free(lbl_pos);
    return ok;
}

static bool p0_pass_constfold(P0Func *fn) {
    int nv = fn->vreg_count;
    if (nv <= 0) return false;
    bool *has_k = (bool *)calloc((size_t)nv, sizeof(bool));
    bool *global_k = (bool *)calloc((size_t)nv, sizeof(bool));
    int64_t *kval = (int64_t *)calloc((size_t)nv, sizeof(int64_t));
    int *def_idx = (int *)malloc((size_t)nv * sizeof(int));
    int *gdef = (int *)malloc((size_t)nv * sizeof(int));
    int *def_cnt = (int *)calloc((size_t)nv, sizeof(int));
    for (int i = 0; i < nv; i++) { def_idx[i] = -1; gdef[i] = -1; }
    for (int i = 0; i < fn->inst_count; i++) {
        const P0Inst *in = &fn->insts[i];
        if (in->dead || in->dst < 0 || in->dst >= nv) continue;
        def_cnt[in->dst]++;
        def_idx[in->dst] = i;
    }
    for (int v = 0; v < nv; v++) {
        if (def_cnt[v] == 1 && !fn->vreg_is_local[v] && def_idx[v] >= 0) {
            gdef[v] = def_idx[v];
            if (fn->insts[def_idx[v]].op == P0_CONST) {
                global_k[v] = true;
                has_k[v] = true;
                kval[v] = fn->insts[def_idx[v]].imm;
            }
        }
        def_idx[v] = -1;
    }
    free(def_cnt);
    P0TouchedSet touched;
    touched_init(&touched, nv);

    bool changed = false;

    for (int i = 0; i < fn->inst_count; i++) {
        P0Inst *in = &fn->insts[i];
        if (in->dead) continue;

        if (in->op == P0_LABEL) {
            for (int j = 0; j < touched.count; j++) {
                int32_t v = touched.vregs[j];
                if (!global_k[v]) has_k[v] = false;
                def_idx[v] = -1;
            }
            touched_clear(&touched);
            continue;
        }

        /* Fold constants on binary/unary ops */
        bool k0 = (in->src0 >= 0 && has_k[in->src0]);
        bool k1 = (in->src1 >= 0 && has_k[in->src1]);
        int64_t v0 = k0 ? kval[in->src0] : 0;
        int64_t v1 = k1 ? kval[in->src1] : 0;

        if (k0 && k1) {
            bool folded = true;
            int64_t res = 0;
            switch (in->op) {
                case P0_ADD:   res = (int64_t)((uint64_t)v0 + (uint64_t)v1); break;
                case P0_SUB:   res = (int64_t)((uint64_t)v0 - (uint64_t)v1); break;
                case P0_ADD32: res = (int64_t)(uint32_t)((uint32_t)v0 + (uint32_t)v1); break;
                case P0_SUB32: res = (int64_t)(uint32_t)((uint32_t)v0 - (uint32_t)v1); break;
                case P0_MUL:   res = (int64_t)((uint64_t)v0 * (uint64_t)v1); break;
                case P0_SDIV: if (v1 != 0 && !(v0 == INT64_MIN && v1 == -1)) res = v0 / v1; else folded = false; break;
                case P0_SREM: if (v1 != 0 && !(v0 == INT64_MIN && v1 == -1)) res = v0 % v1; else folded = false; break;
                case P0_AND:  res = v0 & v1; break;
                case P0_OR:   res = v0 | v1; break;
                case P0_XOR:  res = v0 ^ v1; break;
                case P0_SHL:  res = (int64_t)((uint64_t)v0 << (v1 & 63)); break;
                case P0_ASHR: res = v0 >> (v1 & 63); break;
                case P0_LSHR: res = (int64_t)((uint64_t)v0 >> (v1 & 63)); break;
                case P0_CMP:  res = eval_cmp((P0CmpOp)in->aux, v0, v1); break;
                default: folded = false; break;
            }
            if (folded) {
                in->op = P0_CONST; in->src0 = -1; in->src1 = -1; in->imm = res;
                changed = true;
            }
        } else if (k0 && in->src1 < 0) {
            bool folded = true;
            int64_t res = 0;
            switch (in->op) {
                case P0_MOV:      res = v0; break;
                case P0_NEG:      res = (int64_t)(0ULL - (uint64_t)v0); break;
                case P0_NOT:      res = ~v0; break;
                case P0_NOT32:    res = (int64_t)(uint32_t)(~(uint32_t)v0); break;
                case P0_LNOT:     res = !v0; break;
                case P0_ADD_IMM:  res = (int64_t)((uint64_t)v0 + (uint64_t)in->imm); break;
                case P0_SUB_IMM:  res = (int64_t)((uint64_t)v0 - (uint64_t)in->imm); break;
                case P0_MUL_IMM:  res = (int64_t)((uint64_t)v0 * (uint64_t)in->imm); break;
                case P0_SDIV_IMM: res = v0 / in->imm; break;
                case P0_SREM_IMM: res = v0 % in->imm; break;
                case P0_AND_IMM:  res = v0 & in->imm; break;
                case P0_OR_IMM:   res = v0 | in->imm; break;
                case P0_XOR_IMM:  res = v0 ^ in->imm; break;
                case P0_SHL_IMM:  res = (int64_t)((uint64_t)v0 << (in->imm & 63)); break;
                case P0_ASHR_IMM: res = v0 >> (in->imm & 63); break;
                case P0_LSHR_IMM: res = (int64_t)((uint64_t)v0 >> (in->imm & 63)); break;
                case P0_CMP_IMM:  res = eval_cmp((P0CmpOp)in->aux, v0, in->imm); break;
                default: folded = false; break;
            }
            if (folded) {
                in->op = P0_CONST; in->src0 = -1; in->src1 = -1; in->imm = res;
                changed = true;
            }
        }

        /* Simplify (v >>> k) == 0 / != 0 (1 <= k <= 30) -> unsigned v <= (1<<k)-1 / > (1<<k)-1 */
        if ((in->op == P0_CMP_IMM || in->op == P0_CBR_CMP_IMM) && in->imm == 0 &&
            in->src0 >= 0 && def_idx[in->src0] >= 0) {
            P0CmpOp cc = (in->op == P0_CMP_IMM) ? (P0CmpOp)in->aux : p0_cbr_cc(in->aux);
            if (cc == P0_CC_EQ || cc == P0_CC_NE) {
                int spos = def_idx[in->src0];
                const P0Inst *si = &fn->insts[spos];
                if (si->op == P0_LSHR_IMM && si->src0 >= 0 && si->imm >= 1 && si->imm <= 30 &&
                    (!fn->vreg_is_local[si->src0] || def_idx[si->src0] < spos)) {
                    P0CmpOp ncc = (cc == P0_CC_EQ) ? P0_CC_ULE : P0_CC_UGT;
                    in->src0 = si->src0;
                    in->imm = (1LL << si->imm) - 1;
                    if (in->op == P0_CMP_IMM) in->aux = (int32_t)ncc;
                    else in->aux = p0_cbr_aux(ncc, p0_cbr_label(in->aux));
                    changed = true;
                }
            }
        }

        /* Fold constant conditional branches into unconditional P0_BR or dead */
        if (k0 && (in->op == P0_CBR_ZERO || in->op == P0_CBR_NONZERO)) {
            bool taken = (in->op == P0_CBR_ZERO) ? (v0 == 0) : (v0 != 0);
            if (taken) { in->op = P0_BR; in->src0 = -1; }
            else       { in->dead = true; }
            changed = true;
            continue;
        } else if (k0 && k1 && in->op == P0_CBR_CMP) {
            if (eval_cmp(p0_cbr_cc(in->aux), v0, v1)) {
                in->op = P0_BR; in->src0 = -1; in->src1 = -1; in->aux = p0_cbr_label(in->aux);
            } else {
                in->dead = true;
            }
            changed = true;
            continue;
        } else if (k0 && in->op == P0_CBR_CMP_IMM) {
            if (eval_cmp(p0_cbr_cc(in->aux), v0, in->imm)) {
                in->op = P0_BR; in->src0 = -1; in->imm = 0; in->aux = p0_cbr_label(in->aux);
            } else {
                in->dead = true;
            }
            changed = true;
            continue;
        }

        /* Algebraic simplifications & immediate folding */
        if (k1 && in->op == P0_AND && v1 == 0xFFFFFFFFLL) {
            in->op = P0_AND_IMM; in->src1 = -1; in->imm = 0xFFFFFFFFLL;
            changed = true;
        } else if (k0 && in->op == P0_AND && v0 == 0xFFFFFFFFLL) {
            in->op = P0_AND_IMM; in->src0 = in->src1; in->src1 = -1; in->imm = 0xFFFFFFFFLL;
            changed = true;
        } else if (k1 && fits_i32(v1)) {
            int sh = 0;
            if (in->op == P0_ADD) {
                if (v1 == 0) { in->op = P0_MOV; in->src1 = -1; }
                else { in->op = P0_ADD_IMM; in->src1 = -1; in->imm = v1; }
                changed = true;
            } else if (in->op == P0_SUB) {
                if (v1 == 0) { in->op = P0_MOV; in->src1 = -1; }
                else { in->op = P0_SUB_IMM; in->src1 = -1; in->imm = v1; }
                changed = true;
            } else if (in->op == P0_MUL) {
                if (v1 == 0) { in->op = P0_CONST; in->src0 = -1; in->src1 = -1; in->imm = 0; changed = true; }
                else if (v1 == 1) { in->op = P0_MOV; in->src1 = -1; changed = true; }
                else if (is_pow2_i64(v1, &sh)) { in->op = P0_SHL_IMM; in->src1 = -1; in->imm = sh; changed = true; }
                else { in->op = P0_MUL_IMM; in->src1 = -1; in->imm = v1; changed = true; }
            } else if (in->op == P0_SDIV && v1 >= 1) {
                if (v1 == 1) { in->op = P0_MOV; in->src1 = -1; }
                else { in->op = P0_SDIV_IMM; in->src1 = -1; in->imm = v1; }
                changed = true;
            } else if (in->op == P0_SREM && v1 >= 1) {
                if (v1 == 1) { in->op = P0_CONST; in->src0 = -1; in->src1 = -1; in->imm = 0; }
                else { in->op = P0_SREM_IMM; in->src1 = -1; in->imm = v1; }
                changed = true;
            } else if (in->op == P0_AND) {
                if (v1 == 0) { in->op = P0_CONST; in->src0 = -1; in->src1 = -1; in->imm = 0; }
                else if (v1 == -1) { in->op = P0_MOV; in->src1 = -1; }
                else { in->op = P0_AND_IMM; in->src1 = -1; in->imm = v1; }
                changed = true;
            } else if (in->op == P0_OR) {
                if (v1 == 0) { in->op = P0_MOV; in->src1 = -1; }
                else { in->op = P0_OR_IMM; in->src1 = -1; in->imm = v1; }
                changed = true;
            } else if (in->op == P0_XOR) {
                if (v1 == 0) { in->op = P0_MOV; in->src1 = -1; }
                else { in->op = P0_XOR_IMM; in->src1 = -1; in->imm = v1; }
                changed = true;
            } else if (in->op == P0_SHL) {
                in->op = P0_SHL_IMM; in->src1 = -1; in->imm = v1 & 63; changed = true;
            } else if (in->op == P0_ASHR) {
                in->op = P0_ASHR_IMM; in->src1 = -1; in->imm = v1 & 63; changed = true;
            } else if (in->op == P0_LSHR) {
                in->op = P0_LSHR_IMM; in->src1 = -1; in->imm = v1 & 63; changed = true;
            } else if (in->op == P0_ROL32 || in->op == P0_ROR32) {
                in->src1 = -1; in->imm = v1 & 31; changed = true;
            } else if (in->op == P0_ROL64 || in->op == P0_ROR64) {
                in->src1 = -1; in->imm = v1 & 63; changed = true;
            } else if (in->op == P0_CMP) {
                in->op = P0_CMP_IMM; in->src1 = -1; in->imm = v1; changed = true;
            } else if (in->op == P0_CBR_CMP) {
                in->op = P0_CBR_CMP_IMM; in->src1 = -1; in->imm = v1; changed = true;
            }
        } else if (k0 && fits_i32(v0) &&
                   (in->op == P0_ADD || in->op == P0_MUL || in->op == P0_AND || in->op == P0_OR || in->op == P0_XOR)) {
            int sh = 0;
            int32_t other = in->src1;
            in->src0 = other; in->src1 = -1; in->imm = v0;
            if (in->op == P0_ADD) in->op = (v0 == 0) ? P0_MOV : P0_ADD_IMM;
            else if (in->op == P0_MUL) {
                if (v0 == 0) { in->op = P0_CONST; in->src0 = -1; in->imm = 0; }
                else if (v0 == 1) { in->op = P0_MOV; }
                else if (is_pow2_i64(v0, &sh)) { in->op = P0_SHL_IMM; in->imm = sh; }
                else { in->op = P0_MUL_IMM; }
            }
            else if (in->op == P0_AND) in->op = (v0 == -1) ? P0_MOV : P0_AND_IMM;
            else if (in->op == P0_OR) in->op = (v0 == 0) ? P0_MOV : P0_OR_IMM;
            else if (in->op == P0_XOR) in->op = (v0 == 0) ? P0_MOV : P0_XOR_IMM;
            changed = true;
        }

        if (in->op == P0_XOR && in->src0 == in->src1) {
            in->op = P0_CONST; in->src0 = -1; in->src1 = -1; in->imm = 0; changed = true;
        } else if (in->op == P0_SUB && in->src0 == in->src1) {
            in->op = P0_CONST; in->src0 = -1; in->src1 = -1; in->imm = 0; changed = true;
        } else if ((in->op == P0_ADD_IMM || in->op == P0_SUB_IMM || in->op == P0_OR_IMM || in->op == P0_XOR_IMM ||
                    in->op == P0_SHL_IMM || in->op == P0_LSHR_IMM || in->op == P0_ASHR_IMM) && in->imm == 0) {
            in->op = P0_MOV; in->src1 = -1; changed = true;
        }

        /* Fold constant BOUNDS_CHK when 0 <= const < limit */
        if (in->op == P0_BOUNDS_CHK && k0 && (uint64_t)v0 < (uint64_t)in->imm) {
            in->dead = true;
            changed = true;
            continue;
        }

        /* Fold constant-index P0_LOAD_IDX / P0_STORE_IDX into base+disp P0_LOAD/P0_STORE */
        if (in->op == P0_LOAD_IDX && k1) {
            bool bsc = (in->aux >= 256);
            int raw = bsc ? (in->aux & 0xFF) : in->aux;
            int esz = raw < 0 ? -raw : raw;
            int stride = bsc ? 1 : esz;
            int64_t disp = in->imm + v1 * (int64_t)stride;
            if (fits_i32(disp)) {
                in->op = (esz == 1) ? P0_LOAD8 : (esz == 2) ? P0_LOAD16 : (esz == 4) ? P0_LOAD32 : P0_LOAD64;
                in->src1 = -1;
                in->imm = disp;
                in->aux = (raw < 0) ? 1 : 0;
                changed = true;
            }
        } else if (in->op == P0_STORE_IDX && k1) {
            bool bsc = (in->aux >= 256);
            int raw = bsc ? (in->aux & 0xFF) : in->aux;
            int esz = raw < 0 ? -raw : raw;
            int stride = bsc ? 1 : esz;
            int64_t disp = in->imm + v1 * (int64_t)stride;
            if (fits_i32(disp)) {
                in->op = (esz == 1) ? P0_STORE8 : (esz == 2) ? P0_STORE16 : (esz == 4) ? P0_STORE32 : P0_STORE64;
                in->src1 = in->src2;
                in->src2 = -1;
                in->imm = disp;
                in->aux = 0;
                changed = true;
            }
        }

        /* Fold [base + imm] into load/store displacement (including cross-BB single-def base pointers) */
        if ((in->op == P0_LOAD8 || in->op == P0_LOAD16 || in->op == P0_LOAD32 || in->op == P0_LOAD64 ||
             in->op == P0_STORE8 || in->op == P0_STORE16 || in->op == P0_STORE32 || in->op == P0_STORE64 ||
             in->op == P0_LOAD_IDX || in->op == P0_STORE_IDX) &&
            in->src0 >= 0) {
            int dpos = (def_idx[in->src0] >= 0) ? def_idx[in->src0] : gdef[in->src0];
            P0Inst *di = (dpos >= 0 && dpos < i) ? &fn->insts[dpos] : NULL;
            if (di && di->op == P0_ADD_IMM && di->src0 >= 0 && fits_i32(in->imm + di->imm)) {
                bool base_ok = (dpos == def_idx[in->src0])
                    ? (!fn->vreg_is_local[di->src0] || def_idx[di->src0] < dpos)
                    : (!fn->vreg_is_local[di->src0] && gdef[di->src0] >= 0 && gdef[di->src0] < dpos);
                if (base_ok) {
                    in->src0 = di->src0;
                    in->imm += di->imm;
                    changed = true;
                }
            }
        }

        /* Fold P0_LOAD_IDX / P0_STORE_IDX with index = ADD_IMM/SUB_IMM(x, c) into disp +/- c*esz */
        if ((in->op == P0_LOAD_IDX || in->op == P0_STORE_IDX) &&
            in->src1 >= 0 && def_idx[in->src1] >= 0) {
            int dpos = def_idx[in->src1];
            const P0Inst *di = &fn->insts[dpos];
            if ((di->op == P0_ADD_IMM || di->op == P0_SUB_IMM) &&
                di->src0 >= 0 && di->src0 != in->src1 &&
                def_idx[di->src0] < dpos) {
                int stride = (in->aux >= 256) ? 1 : (in->aux < 0 ? -in->aux : in->aux);
                int64_t delta = (di->op == P0_ADD_IMM) ? di->imm : -di->imm;
                int64_t ndisp = in->imm + delta * (int64_t)stride;
                if (fits_i32(ndisp)) {
                    in->src1 = di->src0;
                    in->imm = ndisp;
                    changed = true;
                }
            }
        }

        /* Fold base + (idx << k) into P0_LOAD_IDX / P0_STORE_IDX */
        if ((in->op == P0_LOAD8 || in->op == P0_LOAD16 || in->op == P0_LOAD32 || in->op == P0_LOAD64 ||
             in->op == P0_STORE8 || in->op == P0_STORE16 || in->op == P0_STORE32 || in->op == P0_STORE64) &&
            in->src0 >= 0 && def_idx[in->src0] >= 0) {
            int add_pos = def_idx[in->src0];
            P0Inst *di = &fn->insts[add_pos];
            if (di->op == P0_ADD && di->src0 >= 0 && di->src1 >= 0) {
                bool is_ld = (in->op == P0_LOAD8 || in->op == P0_LOAD16 || in->op == P0_LOAD32 || in->op == P0_LOAD64);
                int esz = (in->op == P0_LOAD8 || in->op == P0_STORE8) ? 1 :
                          (in->op == P0_LOAD16 || in->op == P0_STORE16) ? 2 :
                          (in->op == P0_LOAD32 || in->op == P0_STORE32) ? 4 : 8;
                int want_sh = (esz == 1) ? 0 : (esz == 2) ? 1 : (esz == 4) ? 2 : 3;
                for (int side = 0; side < 2; side++) {
                    int32_t base = (side == 0) ? di->src0 : di->src1;
                    int32_t sh_v = (side == 0) ? di->src1 : di->src0;
                    if (fn->vreg_is_local[base] && def_idx[base] >= add_pos) continue;
                    int spos = (def_idx[sh_v] >= 0) ? def_idx[sh_v] : gdef[sh_v];
                    if (spos >= 0 && spos < add_pos && fn->insts[spos].op == P0_SHL_IMM &&
                        fn->insts[spos].imm == want_sh && fn->insts[spos].src0 >= 0) {
                        int32_t idx = fn->insts[spos].src0;
                        bool idx_ok = false;
                        if (spos == def_idx[sh_v]) {
                            idx_ok = (!fn->vreg_is_local[idx] || def_idx[idx] < spos);
                        } else if (!fn->vreg_is_local[idx]) {
                            idx_ok = true;
                        } else if (i - spos < 512) {
                            idx_ok = p0_local_unchanged_between(fn, idx, spos, i);
                        }
                        if (idx_ok) {
                            if (is_ld) {
                                bool is_signed = (in->aux != 0);
                                in->op = P0_LOAD_IDX;
                                in->src0 = base;
                                in->src1 = idx;
                                in->aux = is_signed ? -esz : esz;
                            } else {
                                in->op = P0_STORE_IDX;
                                in->src2 = in->src1;
                                in->src0 = base;
                                in->src1 = idx;
                                in->aux = esz;
                            }
                            changed = true;
                            break;
                        }
                    }
                }
            }
        }

        /* Algebraic identity: v - ((v >> k) << k) == v & ((1 << k) - 1) for 1 <= k <= 30 */
        if (in->op == P0_SUB && in->src0 >= 0 && in->src1 >= 0 && def_idx[in->src1] >= 0) {
            int pos_shl = def_idx[in->src1];
            const P0Inst *shl = &fn->insts[pos_shl];
            if (shl->op == P0_SHL_IMM && shl->imm >= 1 && shl->imm <= 30 &&
                shl->src0 >= 0 && def_idx[shl->src0] >= 0) {
                int pos_shr = def_idx[shl->src0];
                const P0Inst *shr = &fn->insts[pos_shr];
                if ((shr->op == P0_ASHR_IMM || shr->op == P0_LSHR_IMM) &&
                    shr->imm == shl->imm && shr->src0 == in->src0 &&
                    pos_shr < pos_shl && def_idx[in->src0] < pos_shr) {
                    in->op = P0_AND_IMM;
                    in->src1 = -1;
                    in->imm = (1LL << shl->imm) - 1;
                    changed = true;
                }
            }
        }

        /* Algebraic identity: (x + C) & M == x & M when (C & M) == 0 (for non-negative low-bit mask M) */
        if (in->op == P0_AND_IMM && in->src0 >= 0 && in->imm > 0 && def_idx[in->src0] >= 0) {
            int pos_add = def_idx[in->src0];
            const P0Inst *ai = &fn->insts[pos_add];
            if ((ai->op == P0_ADD_IMM || ai->op == P0_SUB_IMM) &&
                ai->src0 >= 0 && def_idx[ai->src0] < pos_add &&
                (((uint64_t)ai->imm & (uint64_t)in->imm) == 0)) {
                /* Verify M is a contiguous low-bit mask (M & (M+1)) == 0 so carries from lower bits cannot exist */
                uint64_t m = (uint64_t)in->imm;
                if ((m & (m + 1)) == 0) {
                    in->src0 = ai->src0;
                    changed = true;
                }
            }
        }

        /* Update tracking for dst */
        if (in->dst >= 0) {
            if (in->op == P0_CONST) {
                has_k[in->dst] = true;
                kval[in->dst] = in->imm;
            } else {
                has_k[in->dst] = false;
            }
            def_idx[in->dst] = i;
            touched_add(&touched, in->dst);
        }
    }

    touched_free(&touched);
    free(has_k);
    free(global_k);
    free(kval);
    free(def_idx);
    free(gdef);
    return changed;
}

/* ============================================================================
 * Pass 3: Rotate Idiom Selection ((x << k) | (x >>> (W - k)) -> rol/ror)
 * ============================================================================ */

static bool p0_pass_rotates(P0Func *fn) {
    int nv = fn->vreg_count;
    if (nv <= 0) return false;
    int *def_idx = (int *)malloc((size_t)nv * sizeof(int));
    for (int i = 0; i < nv; i++) def_idx[i] = -1;
    P0TouchedSet touched;
    touched_init(&touched, nv);
    bool changed = false;

    for (int i = 0; i < fn->inst_count; i++) {
        P0Inst *in = &fn->insts[i];
        if (in->dead) continue;
        if (in->op == P0_LABEL) {
            for (int j = 0; j < touched.count; j++) def_idx[touched.vregs[j]] = -1;
            touched_clear(&touched);
            continue;
        }

        if ((in->op == P0_OR || in->op == P0_XOR) &&
            in->src0 >= 0 && in->src1 >= 0 &&
            def_idx[in->src0] >= 0 && def_idx[in->src1] >= 0) {
            int pos_a = def_idx[in->src0], pos_b = def_idx[in->src1];
            P0Inst *a = &fn->insts[pos_a];
            P0Inst *b = &fn->insts[pos_b];
            bool a_masked32 = false, b_masked32 = false;
            if (a->op == P0_AND_IMM && (uint64_t)a->imm == 0xFFFFFFFFULL && a->src0 >= 0 && def_idx[a->src0] >= 0) {
                pos_a = def_idx[a->src0]; a = &fn->insts[pos_a];
                a_masked32 = true;
            }
            if (b->op == P0_AND_IMM && (uint64_t)b->imm == 0xFFFFFFFFULL && b->src0 >= 0 && def_idx[b->src0] >= 0) {
                pos_b = def_idx[b->src0]; b = &fn->insts[pos_b];
                b_masked32 = true;
            }
            P0Inst *shl = NULL, *shr = NULL;
            int pos_shl = -1, pos_shr = -1;
            bool shl_out_masked32 = false;
            if (a->op == P0_SHL_IMM && b->op == P0_LSHR_IMM) {
                shl = a; shr = b; pos_shl = pos_a; pos_shr = pos_b; shl_out_masked32 = a_masked32;
            } else if (b->op == P0_SHL_IMM && a->op == P0_LSHR_IMM) {
                shl = b; shr = a; pos_shl = pos_b; pos_shr = pos_a; shl_out_masked32 = b_masked32;
            }

            if (shl && shr) {
                int32_t x1 = shl->src0;
                int32_t x2 = shr->src0;
                bool shr_in_masked32 = false;
                /* Where the right shift's operand actually reads x (the mask, if any, reads it earlier) */
                int pos_shr_reads_x = pos_shr;
                if (x2 >= 0 && def_idx[x2] >= 0) {
                    P0Inst *m2 = &fn->insts[def_idx[x2]];
                    if (m2->op == P0_AND_IMM && (uint64_t)m2->imm == 0xFFFFFFFFULL) {
                        pos_shr_reads_x = def_idx[x2];
                        x2 = m2->src0;
                        shr_in_masked32 = true;
                    }
                }
                if (x1 == x2 && x1 >= 0) {
                    /* Both shifts must see the same x, and the rotate (placed here) must see it too:
                     * x must not be redefined anywhere between its earliest read and this OR/XOR. */
                    int first_pos = (pos_shl < pos_shr_reads_x) ? pos_shl : pos_shr_reads_x;
                    bool clobbered = false;
                    for (int k = first_pos + 1; k < i; k++) {
                        if (!fn->insts[k].dead && fn->insts[k].dst == x1) { clobbered = true; break; }
                    }
                    if (!clobbered) {
                        if (shl->imm + shr->imm == 64 && !a_masked32 && !b_masked32 && !shr_in_masked32) {
                            in->op = P0_ROL64;
                            in->src0 = x1; in->src1 = -1; in->imm = shl->imm;
                            changed = true;
                        } else if (shl->imm + shr->imm == 32 && shl_out_masked32 && shr_in_masked32) {
                            in->op = P0_ROL32;
                            in->src0 = x1; in->src1 = -1; in->imm = shl->imm;
                            changed = true;
                        }
                    }
                }
            }
        }

        if (in->dst >= 0) {
            def_idx[in->dst] = i;
            touched_add(&touched, in->dst);
        }
    }

    touched_free(&touched);
    free(def_idx);
    return changed;
}

/* ============================================================================
 * Pass 3b: Two-Address Temp Coalescing (`tmp = OP(...); dst = MOV(tmp)` -> `dst = OP(...)`)
 * ============================================================================ */
static bool p0_pass_coalesce_moves(P0Func *fn) {
    int nv = fn->vreg_count;
    if (nv <= 0) return false;
    int *uses = (int *)calloc((size_t)nv, sizeof(int));
    int *def_at = (int *)malloc((size_t)nv * sizeof(int));
    int *def_cnt = (int *)calloc((size_t)nv, sizeof(int));
    for (int v = 0; v < nv; v++) def_at[v] = -1;

    for (int i = 0; i < fn->inst_count; i++) {
        const P0Inst *in = &fn->insts[i];
        if (in->dead) continue;
        if (in->src0 >= 0) uses[in->src0]++;
        if (in->src1 >= 0) uses[in->src1]++;
        if (in->src2 >= 0) uses[in->src2]++;
        if (in->op == P0_CALL || in->op == P0_GPU_MMA) {
            for (int a = 0; a < (int)in->imm && a < P0_MAX_CALL_ARGS; a++) {
                if (in->call_args[a] >= 0) uses[in->call_args[a]]++;
            }
        }
        if (in->dst >= 0) {
            def_at[in->dst] = i;
            def_cnt[in->dst]++;
        }
    }

    bool changed = false;
    for (int i = 0; i < fn->inst_count; i++) {
        P0Inst *in = &fn->insts[i];
        if (in->dead) continue;
        /* No VF32_MUL + VF32_ADD -> VF32_FMADD contraction: Lattice has no fast-math mode, and a
         * fused body would round differently from the scalar tail and the unvectorized path. */
        /* Fuse single-use VF32_LOAD_IDX + VF32_ADD/MUL -> VF32_ADD_MEM/MUL_MEM */
        if ((in->op == P0_VF32_ADD || in->op == P0_VF32_MUL) && in->src0 >= 0 && in->src1 >= 0 && in->dst >= 0) {
            int32_t cands[2] = { in->src0, in->src1 };
            bool fused = false;
            for (int s = 0; s < 2; s++) {
                int32_t cv = cands[s];
                if (uses[cv] != 1 || def_cnt[cv] != 1) continue;
                int dp = def_at[cv];
                if (dp < 0 || dp >= i || fn->insts[dp].dead || fn->insts[dp].op != P0_VF32_LOAD_IDX) continue;
                int32_t b = fn->insts[dp].src0, ix = fn->insts[dp].src1;
                bool safe = true;
                for (int q = dp + 1; q < i; q++) {
                    const P0Inst *qi = &fn->insts[q];
                    if (qi->dead) continue;
                    if (!p0_op_is_pure(qi->op) && qi->op != P0_BOUNDS_CHK &&
                        qi->op != P0_LOAD8 && qi->op != P0_LOAD16 && qi->op != P0_LOAD32 &&
                        qi->op != P0_LOAD64 && qi->op != P0_LOAD_IDX && qi->op != P0_VF32_LOAD_IDX &&
                        qi->op != P0_VF32_ADD_MEM && qi->op != P0_VF32_MUL_MEM) {
                        safe = false; break;
                    }
                    if (qi->dst >= 0 && (qi->dst == b || (ix >= 0 && qi->dst == ix))) {
                        safe = false; break;
                    }
                }
                if (safe) {
                    P0Inst *ld = &fn->insts[dp];
                    in->op = (in->op == P0_VF32_ADD) ? P0_VF32_ADD_MEM : P0_VF32_MUL_MEM;
                    in->src0 = ld->src0;
                    in->src1 = ld->src1;
                    in->src2 = cands[1 - s];
                    in->imm = ld->imm;
                    in->aux = 0;
                    ld->dead = true;
                    changed = true;
                    fused = true;
                    break;
                }
            }
            if (fused) continue;
        }
        /* Fuse single-use VI64_LOAD_IDX + VI64_ADD -> VI64_ADD_MEM (vpaddq ymm, ymm, m256) */
        if (in->op == P0_VI64_ADD && in->src0 >= 0 && in->src1 >= 0 && in->dst >= 0) {
            int32_t cands[2] = { in->src0, in->src1 };
            for (int s = 0; s < 2; s++) {
                int32_t cv = cands[s];
                if (uses[cv] != 1 || def_cnt[cv] != 1) continue;
                int dp = def_at[cv];
                if (dp < 0 || dp >= i || fn->insts[dp].dead || fn->insts[dp].op != P0_VI64_LOAD_IDX) continue;
                int32_t b = fn->insts[dp].src0, ix = fn->insts[dp].src1;
                bool safe = true;
                for (int q = dp + 1; q < i; q++) {
                    const P0Inst *qi = &fn->insts[q];
                    if (qi->dead) continue;
                    if (!p0_op_is_pure(qi->op) && qi->op != P0_BOUNDS_CHK &&
                        qi->op != P0_LOAD8 && qi->op != P0_LOAD16 && qi->op != P0_LOAD32 &&
                        qi->op != P0_LOAD64 && qi->op != P0_LOAD_IDX && qi->op != P0_VI64_LOAD_IDX &&
                        qi->op != P0_VI64_BROADCAST_IDX) {
                        safe = false; break;
                    }
                    if (qi->dst >= 0 && (qi->dst == b || (ix >= 0 && qi->dst == ix))) {
                        safe = false; break;
                    }
                }
                if (safe) {
                    P0Inst *ld = &fn->insts[dp];
                    in->op = P0_VI64_ADD_MEM;
                    in->src0 = ld->src0;
                    in->src1 = ld->src1;
                    in->src2 = cands[1 - s];
                    in->imm = ld->imm;
                    in->aux = 0;
                    ld->dead = true;
                    changed = true;
                    break;
                }
            }
            continue;
        }
        /* Fuse single-use LOAD_IDX(base, idx0, d, ±8) + LOAD_IDX(base, idx1, d, ±8) + VI64_PACK2 -> VI64_PACK2_IDX */
        if (in->op == P0_VI64_PACK2 && in->src0 >= 0 && in->src1 >= 0 && in->dst >= 0 &&
            uses[in->src0] == 1 && uses[in->src1] == 1 &&
            def_cnt[in->src0] == 1 && def_cnt[in->src1] == 1) {
            int p0 = def_at[in->src0], p1 = def_at[in->src1];
            if (p0 >= 0 && p0 < i && p1 >= 0 && p1 < i &&
                !fn->insts[p0].dead && !fn->insts[p1].dead &&
                fn->insts[p0].op == P0_LOAD_IDX && fn->insts[p1].op == P0_LOAD_IDX &&
                (fn->insts[p0].aux == 8 || fn->insts[p0].aux == -8) &&
                (fn->insts[p1].aux == 8 || fn->insts[p1].aux == -8) &&
                fn->insts[p0].src0 == fn->insts[p1].src0 && fn->insts[p0].imm == fn->insts[p1].imm) {
                int earliest = p0 < p1 ? p0 : p1;
                int32_t base = fn->insts[p0].src0, i0 = fn->insts[p0].src1, i1 = fn->insts[p1].src1;
                bool safe = true;
                for (int q = earliest + 1; q < i; q++) {
                    const P0Inst *qi = &fn->insts[q];
                    if (qi->dead) continue;
                    if (!p0_op_is_pure(qi->op) && qi->op != P0_BOUNDS_CHK &&
                        qi->op != P0_LOAD8 && qi->op != P0_LOAD16 && qi->op != P0_LOAD32 &&
                        qi->op != P0_LOAD64 && qi->op != P0_LOAD_IDX && qi->op != P0_VI64_LOAD_IDX &&
                        qi->op != P0_VI64_PACK2_IDX && qi->op != P0_VI64_BROADCAST_IDX) {
                        safe = false; break;
                    }
                    if (qi->dst >= 0 && (qi->dst == base ||
                        (q > p0 && qi->dst == i0) || (q > p1 && qi->dst == i1))) {
                        safe = false; break;
                    }
                }
                if (safe) {
                    in->op = P0_VI64_PACK2_IDX;
                    in->src0 = base;
                    in->src1 = i0;
                    in->src2 = i1;
                    in->imm = fn->insts[p0].imm;
                    fn->insts[p0].dead = true;
                    fn->insts[p1].dead = true;
                    changed = true;
                }
            }
            continue;
        }
        /* Fuse single-use ADD_IMM/SUB_IMM + ADD -> ADD3_IMM (lea imm(a, b, 1), dst) */
        if (in->op == P0_ADD && in->src0 >= 0 && in->src1 >= 0 && in->dst >= 0) {
            int32_t cands[2] = { in->src0, in->src1 };
            for (int s = 0; s < 2; s++) {
                int32_t cv = cands[s];
                if (uses[cv] != 1 || def_cnt[cv] != 1) continue;
                int dp = def_at[cv];
                if (dp < 0 || dp >= i || fn->insts[dp].dead) continue;
                P0Inst *di = &fn->insts[dp];
                if ((di->op == P0_ADD_IMM || di->op == P0_SUB_IMM) && di->src0 >= 0) {
                    int64_t off = (di->op == P0_ADD_IMM) ? di->imm : -di->imm;
                    if (!fits_i32(off)) continue;
                    bool safe = true;
                    for (int q = dp + 1; q < i; q++) {
                        const P0Inst *qi = &fn->insts[q];
                        if (qi->dead) continue;
                        if (qi->op == P0_LABEL || qi->dst == di->src0) { safe = false; break; }
                    }
                    if (safe) {
                        in->op = P0_ADD3_IMM;
                        in->src0 = cands[1 - s];
                        in->src1 = di->src0;
                        in->imm = off;
                        di->dead = true;
                        changed = true;
                        break;
                    }
                }
            }
            continue;
        }
        if (in->op != P0_MOV || in->dst < 0 || in->src0 < 0) continue;
        int32_t tmp = in->src0;
        int32_t tgt = in->dst;
        if (tmp == tgt) { in->dead = true; changed = true; continue; }
        if (fn->vreg_is_local[tmp] || uses[tmp] != 1 || def_cnt[tmp] != 1) continue;
        int p = def_at[tmp];
        if (p < 0 || p >= i) continue;
        P0Inst *pi = &fn->insts[p];
        if (pi->dead || pi->op == P0_PARAM) continue;
        bool ok = true;
        for (int k = p + 1; k < i; k++) {
            const P0Inst *m = &fn->insts[k];
            if (m->dead) continue;
            if (m->op == P0_LABEL || m->op == P0_BR || m->op == P0_CBR_ZERO || m->op == P0_CBR_NONZERO ||
                m->op == P0_CBR_CMP || m->op == P0_CBR_CMP_IMM || m->op == P0_CBR_F32 || m->op == P0_RET) { ok = false; break; }
            if (m->dst == tgt || m->src0 == tgt || m->src1 == tgt || m->src2 == tgt) { ok = false; break; }
            if (m->op == P0_CALL) {
                for (int a = 0; a < (int)m->imm && a < P0_MAX_CALL_ARGS; a++) {
                    if (m->call_args[a] == tgt) { ok = false; break; }
                }
                if (!ok) break;
            }
        }
        if (!ok) continue;
        pi->dst = tgt;
        in->dead = true;
        def_cnt[tgt]++;
        changed = true;
    }

    free(uses);
    free(def_at);
    free(def_cnt);
    return changed;
}

/* ============================================================================
 * Pass 3c: Basic-Block Stack-Frame Store-to-Load Forwarding & Dead Store Elim
 * ============================================================================ */
static bool p0_op_zero_extends_32(P0Op op, int32_t aux) {
    return op == P0_ADD32 || op == P0_SUB32 || op == P0_ROL32 || op == P0_ROR32 ||
           (op == P0_LOAD32 && aux == 0) || (op == P0_LOAD16 && aux == 0) || (op == P0_LOAD8 && aux == 0);
}

/*
 * Shared stack-frame pointer & escape analysis.
 * Tracks which vregs point to a known constant offset from a P0_LEA_FRAME root,
 * and marks an entire frame root escaped if any derived pointer is used in any
 * way other than fixed-offset scalar load/store or single-def MOV/ADD_IMM.
 */
static void p0_analyze_frame_ptrs(const P0Func *fn, bool *is_frame, int64_t *frame_off, bool *escaped) {
    int nv = fn->vreg_count;
    int *def_cnt = (int *)calloc((size_t)nv, sizeof(int));
    int64_t *frame_root = (int64_t *)calloc((size_t)nv, sizeof(int64_t));

    for (int i = 0; i < fn->inst_count; i++) {
        const P0Inst *in = &fn->insts[i];
        if (!in->dead && in->dst >= 0) def_cnt[in->dst]++;
    }

    bool progress = true;
    while (progress) {
        progress = false;
        for (int i = 0; i < fn->inst_count; i++) {
            const P0Inst *in = &fn->insts[i];
            if (in->dead || in->dst < 0 || def_cnt[in->dst] != 1 || is_frame[in->dst]) continue;
            if (in->op == P0_LEA_FRAME) {
                is_frame[in->dst] = true;
                frame_off[in->dst] = in->imm;
                frame_root[in->dst] = in->imm;
                progress = true;
            } else if (in->op == P0_MOV && in->src0 >= 0 && is_frame[in->src0]) {
                is_frame[in->dst] = true;
                frame_off[in->dst] = frame_off[in->src0];
                frame_root[in->dst] = frame_root[in->src0];
                progress = true;
            } else if (in->op == P0_ADD_IMM && in->src0 >= 0 && is_frame[in->src0]) {
                is_frame[in->dst] = true;
                frame_off[in->dst] = frame_off[in->src0] - in->imm;
                frame_root[in->dst] = frame_root[in->src0];
                progress = true;
            }
        }
    }

    for (int i = 0; i < fn->inst_count; i++) {
        const P0Inst *in = &fn->insts[i];
        if (in->dead) continue;
        bool is_fixed_mem = (in->op == P0_LOAD8 || in->op == P0_LOAD16 ||
                             in->op == P0_LOAD32 || in->op == P0_LOAD64 ||
                             in->op == P0_STORE8 || in->op == P0_STORE16 ||
                             in->op == P0_STORE32 || in->op == P0_STORE64);
        bool is_safe_derive = ((in->op == P0_MOV || in->op == P0_ADD_IMM) &&
                               in->dst >= 0 && is_frame[in->dst]);
        if (in->src0 >= 0 && is_frame[in->src0] && !is_fixed_mem && !is_safe_derive) {
            escaped[in->src0] = true;
        }
        if (in->src1 >= 0 && is_frame[in->src1]) escaped[in->src1] = true;
        if (in->src2 >= 0 && is_frame[in->src2]) escaped[in->src2] = true;
        if (in->op == P0_CALL) {
            for (int a = 0; a < (int)in->imm && a < P0_MAX_CALL_ARGS; a++) {
                if (in->call_args[a] >= 0 && is_frame[in->call_args[a]]) escaped[in->call_args[a]] = true;
            }
        }
    }

    /* Propagate escape across all vregs derived from the same frame object root */
    for (int v = 0; v < nv; v++) {
        if (!is_frame[v] || !escaped[v]) continue;
        int64_t root = frame_root[v];
        for (int u = 0; u < nv; u++) {
            if (is_frame[u] && frame_root[u] == root) escaped[u] = true;
        }
    }

    free(def_cnt);
    free(frame_root);
}

static bool p0_pass_frame_forward(P0Func *fn) {
    int nv = fn->vreg_count;
    if (nv <= 0 || fn->stack_buf_bytes <= 0) return false;

    bool *is_frame = (bool *)calloc((size_t)nv, sizeof(bool));
    int64_t *frame_off = (int64_t *)calloc((size_t)nv, sizeof(int64_t));
    bool *escaped = (bool *)calloc((size_t)nv, sizeof(bool));
    bool *zext32 = (bool *)calloc((size_t)nv, sizeof(bool));
    int *def_cnt = (int *)calloc((size_t)nv, sizeof(int));

    p0_analyze_frame_ptrs(fn, is_frame, frame_off, escaped);

    for (int i = 0; i < fn->inst_count; i++) {
        const P0Inst *in = &fn->insts[i];
        if (!in->dead && in->dst >= 0) def_cnt[in->dst]++;
    }
    for (int i = 0; i < fn->inst_count; i++) {
        const P0Inst *in = &fn->insts[i];
        if (!in->dead && in->dst >= 0 && p0_op_zero_extends_32(in->op, in->aux) && def_cnt[in->dst] == 1) {
            zext32[in->dst] = true;
        }
    }

    typedef struct { int64_t off; int sz; int32_t val; int store_idx; bool active; } FSlot;
    FSlot slots[64];
    int nslots = 0;
    bool changed = false;

    for (int i = 0; i < fn->inst_count; i++) {
        P0Inst *in = &fn->insts[i];
        if (in->dead) continue;
        if (in->op == P0_LABEL || in->op == P0_CALL || in->op == P0_BR ||
            in->op == P0_CBR_ZERO || in->op == P0_CBR_NONZERO ||
            in->op == P0_CBR_CMP || in->op == P0_CBR_CMP_IMM || in->op == P0_CBR_F32 || in->op == P0_RET) {
            nslots = 0;
            continue;
        }

        if (in->dst >= 0) {
            for (int s = 0; s < nslots; s++) {
                if (slots[s].active && slots[s].val == in->dst) slots[s].active = false;
            }
        }

        if (in->op == P0_STORE8 || in->op == P0_STORE16 || in->op == P0_STORE32 || in->op == P0_STORE64) {
            int sz = (in->op == P0_STORE8) ? 1 : (in->op == P0_STORE16) ? 2 : (in->op == P0_STORE32) ? 4 : 8;
            if (in->src0 >= 0 && is_frame[in->src0] && !escaped[in->src0]) {
                int64_t off = -frame_off[in->src0] + in->imm;
                int found = -1;
                for (int s = 0; s < nslots; s++) {
                    if (slots[s].off == off && slots[s].sz == sz) {
                        found = s;
                        if (slots[s].store_idx >= 0) {
                            fn->insts[slots[s].store_idx].dead = true;
                            changed = true;
                        }
                    } else if (slots[s].off < off + sz && off < slots[s].off + slots[s].sz) {
                        slots[s].active = false;
                        slots[s].store_idx = -1;
                    }
                }
                if (found < 0 && nslots < 64) found = nslots++;
                if (found >= 0) {
                    slots[found].off = off;
                    slots[found].sz = sz;
                    slots[found].val = in->src1;
                    slots[found].store_idx = i;
                    slots[found].active = true;
                }
            } else {
                nslots = 0;
            }
        } else if (in->op == P0_STORE_IDX || in->op == P0_VF32_STORE_IDX) {
            nslots = 0;
        } else if (in->op == P0_LOAD8 || in->op == P0_LOAD16 || in->op == P0_LOAD32 || in->op == P0_LOAD64) {
            int sz = (in->op == P0_LOAD8) ? 1 : (in->op == P0_LOAD16) ? 2 : (in->op == P0_LOAD32) ? 4 : 8;
            if (in->src0 >= 0 && is_frame[in->src0] && !escaped[in->src0]) {
                int64_t off = -frame_off[in->src0] + in->imm;
                for (int s = 0; s < nslots; s++) {
                    if (slots[s].off == off && slots[s].sz == sz && slots[s].active && slots[s].val >= 0 &&
                        (i - slots[s].store_idx) <= 24) {
                        bool forwarded = false;
                        if (sz == 8 || (sz == 4 && in->aux == 0 && zext32[slots[s].val])) {
                            in->op = P0_MOV;
                            in->src0 = slots[s].val;
                            in->src1 = -1;
                            in->imm = 0;
                            in->aux = 0;
                            forwarded = true;
                            changed = true;
                        } else if (sz == 4 && in->aux == 0) {
                            in->op = P0_AND_IMM;
                            in->src0 = slots[s].val;
                            in->src1 = -1;
                            in->imm = 0xFFFFFFFFLL;
                            in->aux = 0;
                            forwarded = true;
                            changed = true;
                        }
                        if (!forwarded) slots[s].store_idx = -1;
                        break;
                    } else if (slots[s].off < off + sz && off < slots[s].off + slots[s].sz) {
                        slots[s].store_idx = -1;
                    }
                }
            } else {
                for (int s = 0; s < nslots; s++) slots[s].store_idx = -1;
            }
        } else if (in->op == P0_LOAD_IDX || in->op == P0_VF32_LOAD_IDX) {
            for (int s = 0; s < nslots; s++) slots[s].store_idx = -1;
        }
    }

    free(is_frame);
    free(frame_off);
    free(escaped);
    free(zext32);
    free(def_cnt);
    return changed;
}

/* ============================================================================
 * Pass 4: Copy Propagation, Local CSE, and Fused Compare+Branch
 * ============================================================================ */

static bool p0_pass_copyprop_and_fuse(P0Func *fn) {
    int nv = fn->vreg_count;
    if (nv <= 0) return false;
    int32_t *alias = (int32_t *)malloc((size_t)nv * sizeof(int32_t));
    int32_t *global_alias = (int32_t *)malloc((size_t)nv * sizeof(int32_t));
    bool *aliased_tgt = (bool *)calloc((size_t)nv, sizeof(bool));
    int *def_idx = (int *)malloc((size_t)nv * sizeof(int));
    int *gdef = (int *)malloc((size_t)nv * sizeof(int));
    int *gdef_cnt = (int *)calloc((size_t)nv, sizeof(int));
    for (int i = 0; i < nv; i++) { alias[i] = i; global_alias[i] = i; def_idx[i] = -1; gdef[i] = -1; }
    for (int i = 0; i < fn->inst_count; i++) {
        const P0Inst *in = &fn->insts[i];
        if (in->dead || in->dst < 0 || in->dst >= nv) continue;
        gdef_cnt[in->dst]++;
        gdef[in->dst] = i;
    }
    for (int v = 0; v < nv; v++) {
        if (gdef_cnt[v] == 1 && !fn->vreg_is_local[v] && gdef[v] >= 0 &&
            fn->insts[gdef[v]].op == P0_MOV && fn->insts[gdef[v]].src0 >= 0) {
            int32_t cur = fn->insts[gdef[v]].src0;
            int cur_pos = gdef[v];
            for (int depth = 0; depth < 8 && cur >= 0 && cur < nv; depth++) {
                if (gdef_cnt[cur] != 1 || fn->vreg_is_local[cur] || gdef[cur] < 0 || gdef[cur] >= cur_pos) {
                    cur = -1;
                    break;
                }
                if (fn->insts[gdef[cur]].op == P0_MOV && fn->insts[gdef[cur]].src0 >= 0) {
                    int32_t nxt = fn->insts[gdef[cur]].src0;
                    if (gdef_cnt[nxt] == 1 && !fn->vreg_is_local[nxt] && gdef[nxt] >= 0 && gdef[nxt] < gdef[cur]) {
                        cur_pos = gdef[cur];
                        cur = nxt;
                        continue;
                    }
                }
                break;
            }
            if (cur >= 0 && cur != v) {
                global_alias[v] = cur;
                alias[v] = cur;
            }
        }
    }
    free(gdef);
    free(gdef_cnt);
    /* Every vreg with alias[v] != global_alias[v], def_idx[v] >= 0 or aliased_tgt[v] is in this set. */
    P0TouchedSet touched;
    touched_init(&touched, nv);
    bool changed = false;

    for (int i = 0; i < fn->inst_count; i++) {
        P0Inst *in = &fn->insts[i];
        if (in->dead) continue;
        if (in->op == P0_LABEL) {
            for (int j = 0; j < touched.count; j++) {
                int32_t v = touched.vregs[j];
                alias[v] = global_alias[v]; def_idx[v] = -1; aliased_tgt[v] = false;
            }
            touched_clear(&touched);
            continue;
        }

        /* Substitute aliased source operands */
        if (in->src0 >= 0 && alias[in->src0] != in->src0) { in->src0 = alias[in->src0]; changed = true; }
        if (in->src1 >= 0 && alias[in->src1] != in->src1) { in->src1 = alias[in->src1]; changed = true; }
        if (in->src2 >= 0 && alias[in->src2] != in->src2) { in->src2 = alias[in->src2]; changed = true; }
        if (in->op == P0_CALL || in->op == P0_GPU_MMA) {
            for (int a = 0; a < (int)in->imm && a < P0_MAX_CALL_ARGS; a++) {
                if (in->call_args[a] >= 0 && alias[in->call_args[a]] != in->call_args[a]) {
                    in->call_args[a] = alias[in->call_args[a]];
                    changed = true;
                }
            }
        }

        /* Simplify redundant bool != 0 to MOV so F32_GT/CMP can fuse across short-circuit &&/|| */
        if (in->op == P0_CMP_IMM && in->imm == 0 && (P0CmpOp)in->aux == P0_CC_NE &&
            in->src0 >= 0 && def_idx[in->src0] >= 0) {
            P0Op sop = fn->insts[def_idx[in->src0]].op;
            if (sop == P0_CMP || sop == P0_CMP_IMM || sop == P0_F32_LT || sop == P0_F32_GT || sop == P0_LNOT) {
                in->op = P0_MOV;
                in->src1 = -1;
                in->imm = 0;
                in->aux = 0;
                changed = true;
            }
        }

        /* Fuse CMP + CBR_ZERO/NONZERO into CBR_CMP[_IMM] (only if CMP operands are not redefined in between) */
        if ((in->op == P0_CBR_ZERO || in->op == P0_CBR_NONZERO) &&
            in->src0 >= 0 && def_idx[in->src0] >= 0) {
            int cpos = def_idx[in->src0];
            P0Inst *ci = &fn->insts[cpos];
            if (ci->op == P0_CMP || ci->op == P0_CMP_IMM) {
                bool clobbered = false;
                for (int k = cpos + 1; k < i; k++) {
                    P0Inst *mid = &fn->insts[k];
                    if (mid->dead || mid->dst < 0) continue;
                    if (mid->dst == ci->src0 || (ci->op == P0_CMP && mid->dst == ci->src1)) {
                        clobbered = true;
                        break;
                    }
                }
                /* Labels too large for the fused form stay as CBR_ZERO/NONZERO (full-width label). */
                if (!clobbered && p0_cbr_label_fits(in->aux)) {
                    P0CmpOp cc = (P0CmpOp)ci->aux;
                    if (in->op == P0_CBR_ZERO) cc = p0_invert_cc(cc);
                    int32_t lbl = in->aux;
                    in->op = (ci->op == P0_CMP) ? P0_CBR_CMP : P0_CBR_CMP_IMM;
                    in->src0 = ci->src0;
                    in->src1 = ci->src1;
                    in->imm = ci->imm;
                    in->aux = p0_cbr_aux(cc, lbl);
                    changed = true;
                }
            } else if (ci->op == P0_F32_LT || ci->op == P0_F32_GT) {
                bool clobbered = false;
                for (int k = cpos + 1; k < i; k++) {
                    P0Inst *mid = &fn->insts[k];
                    if (mid->dead || mid->dst < 0) continue;
                    if (mid->dst == ci->src0 || mid->dst == ci->src1) {
                        clobbered = true;
                        break;
                    }
                }
                if (!clobbered && p0_cbr_label_fits(in->aux)) {
                    P0CmpOp cc = (in->op == P0_CBR_NONZERO) ? P0_CC_UGT : P0_CC_ULE;
                    int32_t lbl = in->aux;
                    int32_t xa = (ci->op == P0_F32_LT) ? ci->src1 : ci->src0;
                    int32_t xb = (ci->op == P0_F32_LT) ? ci->src0 : ci->src1;
                    in->op = P0_CBR_F32;
                    in->src0 = xa;
                    in->src1 = xb;
                    in->imm = 0;
                    in->aux = p0_cbr_aux(cc, lbl);
                    changed = true;
                }
            }
        }

        /* Invalidate aliases pointing to in->dst ONLY if in->dst was actually aliased */
        if (in->dst >= 0) {
            if (aliased_tgt[in->dst]) {
                /* Only touched vregs can hold an alias, so scanning the set suffices. */
                for (int j = 0; j < touched.count; j++) {
                    int32_t v = touched.vregs[j];
                    if (alias[v] == in->dst) alias[v] = v;
                }
                aliased_tgt[in->dst] = false;
            }
            if (in->op == P0_MOV && in->src0 >= 0) {
                int32_t root = alias[in->src0];
                alias[in->dst] = root;
                if (root != in->dst) {
                    aliased_tgt[root] = true;
                    touched_add(&touched, root);
                }
            } else {
                alias[in->dst] = in->dst;
            }
            def_idx[in->dst] = i;
            touched_add(&touched, in->dst);
        }
    }

    touched_free(&touched);
    free(alias);
    free(global_alias);
    free(aliased_tgt);
    free(def_idx);
    return changed;
}

/* ============================================================================
 * Counted-Loop Recognition (shared by loop BCE and unrolling)
 * ============================================================================ */

/* The lowered shape of `while iv < limit { body }` after CMP+CBR fusion and DCE:
 *   hdr:  LABEL L
 *   cond: CBR_CMP[_IMM] iv, GE, limit -> exit
 *         body...
 *   back: BR L
 */
typedef struct {
    int     hdr;
    int     cond;
    int     back;
    int32_t iv;
} P0CountedLoop;

static int p0_next_live(const P0Func *fn, int idx) {
    for (int k = idx + 1; k < fn->inst_count; k++) {
        if (!fn->insts[k].dead) return k;
    }
    return -1;
}

static bool p0_match_counted_loop(const P0Func *fn, const int *lbl_pos, int back_idx, P0CountedLoop *out) {
    int hdr = p0_natural_loop_header(fn, lbl_pos, back_idx);
    if (hdr < 0) return false;
    int cond = p0_next_live(fn, hdr);
    if (cond < 0 || cond >= back_idx) return false;
    const P0Inst *ci = &fn->insts[cond];
    if ((ci->op != P0_CBR_CMP && ci->op != P0_CBR_CMP_IMM) || p0_cbr_cc(ci->aux) != P0_CC_GE) return false;
    if (ci->src0 < 0) return false;
    out->hdr = hdr;
    out->cond = cond;
    out->back = back_idx;
    out->iv = ci->src0;
    return true;
}

/*
 * Does the write to iv at index w only add a positive constant to it? Accepts
 * `iv = ADD_IMM iv, k` and the form the lowerer emits for `iv = iv + k`:
 * `t = ADD_IMM iv, k; iv = MOV t` with no other write to iv in between.
 */
static bool p0_is_iv_increment(const P0Func *fn, int w, int32_t iv) {
    const P0Inst *wi = &fn->insts[w];
    if (wi->op == P0_ADD_IMM) return wi->src0 == iv && wi->imm > 0;
    if (wi->op != P0_MOV || wi->src0 < 0) return false;
    for (int k = w - 1; k >= 0; k--) {
        const P0Inst *pi = &fn->insts[k];
        if (pi->dead) continue;
        if (pi->op == P0_LABEL || pi->dst == iv) return false;
        if (pi->dst == wi->src0) return pi->op == P0_ADD_IMM && pi->src0 == iv && pi->imm > 0;
    }
    return false;
}

/* Is iv set to a non-negative constant on the straight-line path into the loop header? */
static bool p0_iv_init_const(const P0Func *fn, int hdr, int32_t iv, int64_t *out_val) {
    for (int k = hdr - 1; k >= 0; k--) {
        const P0Inst *pi = &fn->insts[k];
        if (pi->dead) continue;
        if (pi->op == P0_LABEL) return false;
        if (pi->dst == iv) {
            if (pi->op == P0_CONST && pi->imm >= 0) {
                if (out_val) *out_val = pi->imm;
                return true;
            }
            return false;
        }
    }
    return false;
}

static void p0_range_step(const P0Inst *bi, int nv, bool *has_rng, int64_t *rlo, int64_t *rhi) {
    if (bi->dst < 0 || bi->dst >= nv) return;
    has_rng[bi->dst] = false;
    if (bi->op == P0_MOV && bi->src0 >= 0 && bi->src0 < nv && has_rng[bi->src0]) {
        has_rng[bi->dst] = true; rlo[bi->dst] = rlo[bi->src0]; rhi[bi->dst] = rhi[bi->src0];
    } else if (bi->op == P0_ADD && bi->src0 >= 0 && bi->src1 >= 0 &&
               bi->src0 < nv && bi->src1 < nv && has_rng[bi->src0] && has_rng[bi->src1]) {
        int64_t lo = rlo[bi->src0] + rlo[bi->src1], hi = rhi[bi->src0] + rhi[bi->src1];
        if (lo >= 0 && hi >= lo && hi < (1LL << 30)) {
            has_rng[bi->dst] = true; rlo[bi->dst] = lo; rhi[bi->dst] = hi;
        }
    } else if ((bi->op == P0_ADD_IMM || bi->op == P0_SUB_IMM) &&
               bi->src0 >= 0 && bi->src0 < nv && has_rng[bi->src0]) {
        int64_t delta = (bi->op == P0_ADD_IMM) ? bi->imm : -bi->imm;
        int64_t lo = rlo[bi->src0] + delta, hi = rhi[bi->src0] + delta;
        if (lo >= 0 && hi >= lo && hi < (1LL << 30)) {
            has_rng[bi->dst] = true; rlo[bi->dst] = lo; rhi[bi->dst] = hi;
        }
    } else if (bi->op == P0_SHL_IMM && bi->src0 >= 0 && bi->src0 < nv && has_rng[bi->src0] &&
               bi->imm >= 0 && bi->imm <= 16 && rlo[bi->src0] >= 0 && rhi[bi->src0] < (1LL << 24)) {
        has_rng[bi->dst] = true;
        rlo[bi->dst] = rlo[bi->src0] << bi->imm;
        rhi[bi->dst] = rhi[bi->src0] << bi->imm;
    }
}

/* ============================================================================
 * Pass 5: Bounds-Check Elimination (BCE)
 * ============================================================================ */

/*
 * Prove init_lo <= iv < limit at the top of each iteration of `while iv < limit` (limit an
 * imm32 > 0): iv starts at a constant >= 0, every write to it in the body adds a
 * positive imm32, and the body has no inner loop, so one iteration adds a bounded
 * amount to a value below limit and iv cannot wrap negative.
 */
static void p0_bce_counted_loop(const P0Module *mod, P0Func *fn, const int *lbl_pos, const P0CountedLoop *loop,
                                const bool *outer_rng, const int64_t *outer_lo, const int64_t *outer_hi) {
    const P0Inst *ci = &fn->insts[loop->cond];
    if (ci->op != P0_CBR_CMP_IMM || ci->imm <= 0) return;
    int64_t limit = ci->imm;
    int32_t iv = loop->iv;
    int64_t init_lo = 0;
    if (!p0_iv_init_const(fn, loop->hdr, iv, &init_lo)) return;

    for (int k = loop->cond + 1; k < loop->back; k++) {
        const P0Inst *bi = &fn->insts[k];
        if (bi->dead) continue;
        if (bi->dst == iv && !p0_is_iv_increment(fn, k, iv)) return;
        int32_t lbl = p0_branch_label(bi);
        bool is_back_edge = lbl >= 0 && lbl < fn->label_count && lbl_pos[lbl] >= 0 && lbl_pos[lbl] <= k;
        if (is_back_edge && lbl_pos[lbl] != loop->hdr) return; /* inner loop */
    }

    /* Track affine bounds [lo, hi] for vregs derived from iv (init_lo <= iv <= limit - 1) and outer IVs */
    int nv = fn->vreg_count;
    bool *has_rng = (bool *)calloc((size_t)nv, sizeof(bool));
    int64_t *rlo = (int64_t *)calloc((size_t)nv, sizeof(int64_t));
    int64_t *rhi = (int64_t *)calloc((size_t)nv, sizeof(int64_t));
    if (outer_rng) {
        memcpy(has_rng, outer_rng, (size_t)nv * sizeof(bool));
        memcpy(rlo, outer_lo, (size_t)nv * sizeof(int64_t));
        memcpy(rhi, outer_hi, (size_t)nv * sizeof(int64_t));
    }
    if (iv >= 0 && iv < nv) { has_rng[iv] = true; rlo[iv] = init_lo; rhi[iv] = limit - 1; }

    /* Track .rodata LEA_SYM offsets for compile-time lookup table range analysis */
    int64_t *ro_off = (int64_t *)malloc((size_t)nv * sizeof(int64_t));
    for (int v = 0; v < nv; v++) ro_off[v] = -1;
    if (mod && mod->rodata && mod->rodata_len > 0) {
        int *dc = (int *)calloc((size_t)nv, sizeof(int));
        for (int k = 0; k < fn->inst_count; k++) {
            const P0Inst *in = &fn->insts[k];
            if (!in->dead && in->dst >= 0 && in->dst < nv) dc[in->dst]++;
        }
        for (int k = 0; k < loop->back; k++) {
            const P0Inst *in = &fn->insts[k];
            if (!in->dead && in->op == P0_LEA_SYM && in->aux == -1 &&
                in->dst >= 0 && in->dst < nv && dc[in->dst] == 1 && in->imm >= 0) {
                ro_off[in->dst] = in->imm;
            }
        }
        free(dc);
    }

    for (int k = loop->cond + 1; k < loop->back; k++) {
        P0Inst *bi = &fn->insts[k];
        if (bi->dead) continue;
        if (bi->dst == iv) break;
        if (bi->op == P0_LABEL) {
            /* Restore loop-invariant outer + iv bounds; clear derived vregs across control-flow merge */
            memset(has_rng, 0, (size_t)nv * sizeof(bool));
            if (outer_rng) {
                memcpy(has_rng, outer_rng, (size_t)nv * sizeof(bool));
                memcpy(rlo, outer_lo, (size_t)nv * sizeof(int64_t));
                memcpy(rhi, outer_hi, (size_t)nv * sizeof(int64_t));
            }
            if (iv >= 0 && iv < nv) { has_rng[iv] = true; rlo[iv] = init_lo; rhi[iv] = limit - 1; }
            continue;
        }
        if (bi->op == P0_CBR_CMP_IMM && bi->src0 >= 0 && bi->src0 < nv && has_rng[bi->src0]) {
            P0CmpOp cc = p0_cbr_cc(bi->aux);
            if (cc == P0_CC_GE && bi->imm - 1 < rhi[bi->src0]) {
                rhi[bi->src0] = bi->imm - 1;
            } else if (cc == P0_CC_GT && bi->imm < rhi[bi->src0]) {
                rhi[bi->src0] = bi->imm;
            }
            continue;
        }
        if (bi->op == P0_BOUNDS_CHK && bi->src0 >= 0 && bi->src0 < nv && has_rng[bi->src0]) {
            if (rlo[bi->src0] >= 0 && rhi[bi->src0] < bi->imm) bi->dead = true;
            continue;
        }
        /* .rodata constant u8 lookup table range analysis: LOAD_IDX(rodata_sym, idx, disp, 1) */
        if (bi->op == P0_LOAD_IDX && bi->aux == 1 && bi->dst >= 0 && bi->dst < nv &&
            bi->src0 >= 0 && bi->src0 < nv && ro_off[bi->src0] >= 0 &&
            bi->src1 >= 0 && bi->src1 < nv && has_rng[bi->src1] &&
            mod && mod->rodata && mod->rodata_len > 0) {
            int64_t lo_i = ro_off[bi->src0] + rlo[bi->src1] + bi->imm;
            int64_t hi_i = ro_off[bi->src0] + rhi[bi->src1] + bi->imm;
            if (lo_i >= 0 && hi_i >= lo_i && (size_t)hi_i < mod->rodata_len && (hi_i - lo_i) <= 4096) {
                int64_t mn = 255, mx = 0;
                for (int64_t idx = lo_i; idx <= hi_i; idx++) {
                    int64_t bv = mod->rodata[idx];
                    if (bv < mn) mn = bv;
                    if (bv > mx) mx = bv;
                }
                has_rng[bi->dst] = true;
                rlo[bi->dst] = mn;
                rhi[bi->dst] = mx;
                continue;
            }
        }
        p0_range_step(bi, nv, has_rng, rlo, rhi);
    }
    free(ro_off);
    free(has_rng);
    free(rlo);
    free(rhi);
}

static void p0_pass_bce(const P0Module *mod, P0Func *fn) {
    int nv = fn->vreg_count;
    if (nv <= 0) return;

    /* 1. Eliminate statically safe bounds checks (const or bitmask < arr_len) */
    int *def_idx = (int *)malloc((size_t)nv * sizeof(int));
    for (int i = 0; i < nv; i++) def_idx[i] = -1;
    P0TouchedSet touched;
    touched_init(&touched, nv);
    for (int i = 0; i < fn->inst_count; i++) {
        P0Inst *in = &fn->insts[i];
        if (in->dead) continue;
        if (in->op == P0_LABEL) {
            for (int j = 0; j < touched.count; j++) def_idx[touched.vregs[j]] = -1;
            touched_clear(&touched);
            continue;
        }
        if (in->op == P0_BOUNDS_CHK && in->src0 >= 0 && def_idx[in->src0] >= 0) {
            P0Inst *di = &fn->insts[def_idx[in->src0]];
            if (di->op == P0_CONST && di->imm >= 0 && di->imm < in->imm) {
                in->dead = true;
                continue;
            }
            if (di->op == P0_AND_IMM && di->imm >= 0 && di->imm < in->imm) {
                in->dead = true;
                continue;
            }
        }
        if (in->dst >= 0) {
            def_idx[in->dst] = i;
            touched_add(&touched, in->dst);
        }
    }
    touched_free(&touched);
    free(def_idx);

    /* 2. Loop-based BCE for counted loops (including nested loop IV bounds) */
    if (fn->label_count <= 0) return;
    int *lbl_pos = p0_label_positions(fn);
    P0CountedLoop loops[64];
    int nloops = 0;
    for (int i = 0; i < fn->inst_count && nloops < 64; i++) {
        if (p0_match_counted_loop(fn, lbl_pos, i, &loops[nloops])) nloops++;
    }
    if (nloops > 0 && fn->vreg_count > 0) {
        int nv = fn->vreg_count;
        bool *orng = (bool *)calloc((size_t)nv, sizeof(bool));
        int64_t *olo = (int64_t *)calloc((size_t)nv, sizeof(int64_t));
        int64_t *ohi = (int64_t *)calloc((size_t)nv, sizeof(int64_t));
        for (int li = 0; li < nloops; li++) {
            const P0CountedLoop *inner = &loops[li];
            memset(orng, 0, (size_t)nv * sizeof(bool));
            for (int oi = 0; oi < nloops; oi++) {
                if (oi == li) continue;
                const P0CountedLoop *outer = &loops[oi];
                if (!(outer->cond < inner->hdr && inner->back < outer->back)) continue;
                const P0Inst *oci = &fn->insts[outer->cond];
                if (oci->op != P0_CBR_CMP_IMM || oci->imm <= 0) continue;
                int64_t o_init = 0;
                if (!p0_iv_init_const(fn, outer->hdr, outer->iv, &o_init)) continue;
                bool ok = true;
                for (int k = outer->cond + 1; k < outer->back; k++) {
                    const P0Inst *bi = &fn->insts[k];
                    if (bi->dead) continue;
                    if (bi->dst == outer->iv) {
                        if (k >= inner->hdr && k <= inner->back) { ok = false; break; }
                        if (!p0_is_iv_increment(fn, k, outer->iv)) { ok = false; break; }
                    }
                }
                if (ok && outer->iv >= 0 && outer->iv < nv) {
                    orng[outer->iv] = true;
                    olo[outer->iv] = o_init;
                    ohi[outer->iv] = oci->imm - 1;
                    /* Propagate straight-line affine expressions (including increments of
                     * outer->iv itself) from the top of the outer body to inner->hdr */
                    int k = outer->cond + 1;
                    for (; k < inner->hdr; k++) {
                        const P0Inst *bi = &fn->insts[k];
                        if (bi->dead) continue;
                        if (bi->op == P0_LABEL) break;
                        p0_range_step(bi, nv, orng, olo, ohi);
                    }
                    /* Past a merge point the straight-line ranges no longer hold for vregs written
                     * from there on, and any vreg overwritten inside inner varies within it */
                    for (; k <= inner->back; k++) {
                        const P0Inst *bi = &fn->insts[k];
                        if (!bi->dead && bi->dst >= 0 && bi->dst < nv) orng[bi->dst] = false;
                    }
                }
            }
            p0_bce_counted_loop(mod, fn, lbl_pos, inner, orng, olo, ohi);
        }
        free(orng);
        free(olo);
        free(ohi);
    }
    free(lbl_pos);
}

/* ============================================================================
 * Pass 5b: Loop-Invariant Code Motion (hoist pure CONST / LEA_SYM out of loops)
 * ============================================================================ */

static void p0_resolve_base(const P0Func *fn, int before_pos, int32_t v, int32_t *out_root, int64_t *out_off);
static bool p0_vreg_is_op_before(const P0Func *fn, int before_pos, int32_t v, P0Op op);

static void p0_pass_licm(P0Func *fn) {
    int nl = fn->label_count;
    int nv = fn->vreg_count;
    if (nl <= 0 || nv <= 0 || fn->inst_count <= 4) return;
    int *lbl_pos = p0_label_positions(fn);
    int *def_cnt = (int *)calloc((size_t)nv, sizeof(int));
    for (int i = 0; i < fn->inst_count; i++) {
        const P0Inst *in = &fn->insts[i];
        if (!in->dead && in->dst >= 0 && in->dst < nv) def_cnt[in->dst]++;
    }

    /* hoist_to[k]: header index instruction k moves in front of (-1 = stays).
     * loop_end[h]: back-edge index of the loop headed at h, bounding where its hoisted insts live. */
    int *hoist_to = (int *)malloc((size_t)fn->inst_count * sizeof(int));
    int *loop_end = (int *)malloc((size_t)fn->inst_count * sizeof(int));
    for (int i = 0; i < fn->inst_count; i++) { hoist_to[i] = -1; loop_end[i] = -1; }
    bool any = false;

    bool *written_in_loop = (bool *)calloc((size_t)nv, sizeof(bool));
    for (int i = 0; i < fn->inst_count; i++) {
        int hdr = p0_natural_loop_header(fn, lbl_pos, i);
        if (hdr < 0) continue;
        memset(written_in_loop, 0, (size_t)nv * sizeof(bool));
        for (int k = hdr + 1; k < i; k++) {
            const P0Inst *bi = &fn->insts[k];
            if (!bi->dead && bi->dst >= 0 && bi->dst < nv) written_in_loop[bi->dst] = true;
        }
        /* Count loop size and allow hoisting up to 3 non-zero float P0_CONSTs in small loops */
        int loop_live = 0;
        for (int k = hdr + 1; k < i; k++) if (!fn->insts[k].dead) loop_live++;
        int f32_const_hoisted = 0;

        /* Check if the loop has no calls and all stores target local stack frames (P0_LEA_FRAME) */
        bool loop_stores_frame_only = true;
        for (int k = hdr + 1; k < i; k++) {
            const P0Inst *bi = &fn->insts[k];
            if (bi->dead) continue;
            if (bi->op == P0_CALL || bi->op == P0_GPU_BAR || bi->op == P0_GPU_CP_ASYNC ||
                bi->op == P0_GPU_ATOMIC || bi->op == P0_GPU_SHFL || bi->op == P0_GPU_BALLOT) {
                loop_stores_frame_only = false; break;
            }
            if (p0_op_is_store(bi->op)) {
                int32_t root = -1; int64_t off = 0;
                p0_resolve_base(fn, hdr, bi->src0, &root, &off);
                if (!p0_vreg_is_op_before(fn, hdr, root, P0_LEA_FRAME)) {
                    loop_stores_frame_only = false;
                    break;
                }
            }
        }
        /* Determine where unconditional execution on loop entry begins so we never
         * speculatively hoist loads (P0_VI64_LOAD_IDX) above a 0-trip or conditional guard. */
        int uncond_start = hdr;
        P0CountedLoop cl;
        int64_t cl_init = 0;
        if (p0_match_counted_loop(fn, lbl_pos, i, &cl) &&
            fn->insts[cl.cond].op == P0_CBR_CMP_IMM &&
            p0_iv_init_const(fn, hdr, cl.iv, &cl_init) &&
            cl_init < fn->insts[cl.cond].imm) {
            int32_t hdr_lbl = fn->insts[hdr].aux;
            int hdr_refs = 0;
            for (int m = 0; m < fn->inst_count; m++) {
                if (!fn->insts[m].dead && p0_branch_label(&fn->insts[m]) == hdr_lbl) hdr_refs++;
            }
            if (hdr_refs == 1) uncond_start = cl.cond;
        }
        bool always_exec = true;
        int extra_hoisted = 0;
        int vi64_hoisted = 0;
        int hoisted_idx[32];
        int nhoisted = 0;
        for (int k = hdr + 1; k < i; k++) {
            P0Inst *in = &fn->insts[k];
            if (in->dead) continue;
            if (k != uncond_start &&
                (in->op == P0_LABEL || in->op == P0_BR || in->op == P0_CBR_ZERO ||
                 in->op == P0_CBR_NONZERO || in->op == P0_CBR_CMP || in->op == P0_CBR_CMP_IMM ||
                 in->op == P0_CBR_F32 || in->op == P0_CBR_BITMASK || in->op == P0_CALL ||
                 in->op == P0_RET || in->op == P0_BOUNDS_CHK || in->op == P0_SDIV || in->op == P0_SREM ||
                 in->op == P0_GPU_BAR || in->op == P0_GPU_CP_ASYNC || in->op == P0_GPU_ATOMIC)) {
                always_exec = false;
            }
            if (hoist_to[k] >= 0) continue;
            if (in->dst < 0 || in->dst >= nv || fn->vreg_is_local[in->dst] || def_cnt[in->dst] != 1)
                continue;
            bool base_hoist = (in->op == P0_LEA_SYM ||
                               (in->op == P0_GPU_SREG && in->aux != P0_GPU_SREG_ACTIVEMASK) ||
                               (in->op == P0_CONST && !fits_i32(in->imm) && (uint64_t)in->imm > 0xFFFFFFFFULL));
            bool inv_addr = (in->op == P0_ADD_IMM && in->src0 >= 0 && in->src0 < nv &&
                             !written_in_loop[in->src0]);
            bool inv_f32 = (((in->op == P0_F32_ADD || in->op == P0_F32_SUB ||
                              in->op == P0_F32_MUL || in->op == P0_F32_DIV ||
                              in->op == P0_VF32X2_PACK) &&
                             in->src0 >= 0 && in->src0 < nv && !written_in_loop[in->src0] &&
                             in->src1 >= 0 && in->src1 < nv && !written_in_loop[in->src1]) ||
                            (in->op == P0_VF32X2_SPLAT &&
                             in->src0 >= 0 && in->src0 < nv && !written_in_loop[in->src0]));
            bool inv_vi64_ld = (always_exec && k > uncond_start &&
                                loop_stores_frame_only && in->op == P0_VI64_LOAD_IDX &&
                                in->src1 < 0 && in->src0 >= 0 && in->src0 < nv &&
                                !written_in_loop[in->src0] &&
                                p0_vreg_is_op_before(fn, hdr, in->src0, P0_PARAM) &&
                                vi64_hoisted < 10);
            bool inv_vi64_sh = (in->op == P0_VI64_LSHR_IMM && in->src0 >= 0 && in->src0 < nv &&
                                !written_in_loop[in->src0] && vi64_hoisted < 10);
            bool inv_vi64_sp = (in->op == P0_VI64_SPLAT && in->src0 >= 0 && in->src0 < nv &&
                                !written_in_loop[in->src0] && vi64_hoisted < 10);
            bool inv_vi64_ck = (in->op == P0_CONST && k + 1 < i && !fn->insts[k + 1].dead &&
                                fn->insts[k + 1].op == P0_VI64_SPLAT && fn->insts[k + 1].src0 == in->dst &&
                                vi64_hoisted < 10);
            bool inv_f32_k = false;
            if (loop_live <= 80 && f32_const_hoisted < 4 && in->op == P0_CONST &&
                in->imm > 0 && in->imm <= 0xFFFFFFFFLL) {
                bool is_f32_use = false, is_gp_use = false;
                for (int u = hdr + 1; u < i; u++) {
                    const P0Inst *ui = &fn->insts[u];
                    if (ui->dead) continue;
                    if (ui->src0 == in->dst || ui->src1 == in->dst || ui->src2 == in->dst) {
                        if (ui->op == P0_F32_ADD || ui->op == P0_F32_SUB || ui->op == P0_F32_MUL ||
                            ui->op == P0_F32_DIV || ui->op == P0_F32_MIN || ui->op == P0_F32_MAX ||
                            ui->op == P0_CBR_F32 || ui->op == P0_F32_LT || ui->op == P0_F32_GT) {
                            is_f32_use = true;
                        } else {
                            is_gp_use = true;
                        }
                    }
                }
                if (is_f32_use && !is_gp_use) inv_f32_k = true;
            }
            if (base_hoist || inv_f32_k || inv_vi64_ld || inv_vi64_sh || inv_vi64_sp || inv_vi64_ck ||
                ((inv_addr || inv_f32) && extra_hoisted < 4)) {
                /* Deduplicate identical hoisted instructions within the same loop */
                int32_t dup_dst = -1;
                for (int h = 0; h < nhoisted; h++) {
                    const P0Inst *hi = &fn->insts[hoisted_idx[h]];
                    if (hi->op == in->op && hi->src0 == in->src0 && hi->src1 == in->src1 &&
                        hi->imm == in->imm && hi->aux == in->aux) {
                        dup_dst = hi->dst;
                        break;
                    }
                }
                if (dup_dst >= 0) {
                    int32_t old_dst = in->dst;
                    in->dead = true;
                    for (int m = hdr + 1; m < fn->inst_count; m++) {
                        P0Inst *mi = &fn->insts[m];
                        if (mi->dead) continue;
                        if (mi->src0 == old_dst) mi->src0 = dup_dst;
                        if (mi->src1 == old_dst) mi->src1 = dup_dst;
                        if (mi->src2 == old_dst) mi->src2 = dup_dst;
                        if (mi->op == P0_CALL) {
                            for (int a = 0; a < (int)mi->imm && a < P0_MAX_CALL_ARGS; a++)
                                if (mi->call_args[a] == old_dst) mi->call_args[a] = dup_dst;
                        }
                    }
                    continue;
                }
                hoist_to[k] = hdr;
                loop_end[hdr] = i;
                written_in_loop[in->dst] = false;
                any = true;
                if (nhoisted < 32) hoisted_idx[nhoisted++] = k;
                if (inv_vi64_ld || inv_vi64_sh || inv_vi64_sp || inv_vi64_ck) vi64_hoisted++;
                else if (inv_f32_k) f32_const_hoisted++;
                else if (!base_hoist) extra_hoisted++;
            }
        }
    }
    free(written_in_loop);

    if (any) {
        P0Inst *out = (P0Inst *)malloc((size_t)(fn->inst_count + 16) * sizeof(P0Inst));
        int oc = 0;
        for (int i = 0; i < fn->inst_count; i++) {
            for (int k = i + 1; k < loop_end[i]; k++) {
                if (hoist_to[k] == i) out[oc++] = fn->insts[k];
            }
            if (hoist_to[i] < 0) out[oc++] = fn->insts[i];
        }
        free(fn->insts);
        fn->insts = out;
        fn->inst_count = oc;
        fn->inst_cap = fn->inst_count + 16;
    }
    free(def_cnt);
    free(hoist_to);
    free(loop_end);
    free(lbl_pos);
}

/* ============================================================================
 * Pass 6: 4x Unrolling for Simple Counted Loops
 * ============================================================================ */

/*
 * Is the loop body (cond, back) straight-line code whose only write to iv is a
 * final `iv = iv + 1`, with a loop-invariant limit? Then four consecutive
 * iterations can run back to back once iv + 3 < limit is known.
 */
static bool p0_unrollable_body(const P0Func *fn, const P0CountedLoop *loop) {
    const P0Inst *ci = &fn->insts[loop->cond];
    int32_t iv = loop->iv;
    int32_t lim_v = (ci->op == P0_CBR_CMP) ? ci->src1 : -1;
    int body_len = 0, iv_writes = 0, last_live = -1;

    for (int k = loop->cond + 1; k < loop->back; k++) {
        const P0Inst *bi = &fn->insts[k];
        if (bi->dead) continue;
        body_len++;
        last_live = k;
        if (bi->op == P0_LABEL || p0_branch_label(bi) >= 0 || bi->op == P0_RET || bi->op == P0_CALL) return false;
        if (bi->op >= P0_VF32_LOAD_IDX && bi->op <= P0_VI64_BLENDV) return false;
        if (lim_v >= 0 && bi->dst == lim_v) return false;
        if (bi->dst == iv) iv_writes++;
    }
    if (body_len < 2 || body_len > 36 || iv_writes != 1 || last_live < 0) return false;

    const P0Inst *upd = &fn->insts[last_live];
    if (upd->dst != iv || !p0_is_iv_increment(fn, last_live, iv)) return false;
    if (upd->op == P0_ADD_IMM) return upd->imm == 1;
    for (int k = last_live - 1; k > loop->cond; k--) {
        const P0Inst *pi = &fn->insts[k];
        if (!pi->dead && pi->dst == upd->src0) return pi->imm == 1;
    }
    return false;
}

static P0Inst p0_make_inst(P0Op op, int32_t dst, int32_t src0, int32_t src1, int64_t imm, int32_t aux) {
    P0Inst in = {0};
    in.op = op; in.dst = dst; in.src0 = src0; in.src1 = src1; in.src2 = -1;
    in.imm = imm; in.aux = aux;
    return in;
}

/*
 * A pass that replaces a counted loop by straight-line code drops the exit test, so control
 * falls through past loop.back. The exit label is often elsewhere (jump threading points it at
 * an outer header or an if/else join), so append `BR exit` unless the exit label comes next.
 */
static void p0_emit_branch_to_loop_exit(const P0Func *fn, int back, int32_t exit_lbl, P0Inst *out, int *oc) {
    int next = p0_next_live(fn, back);
    if (next >= 0 && fn->insts[next].op == P0_LABEL && fn->insts[next].aux == exit_lbl) return;
    out[(*oc)++] = p0_at_src_of(p0_make_inst(P0_BR, -1, -1, -1, 0, exit_lbl), &fn->insts[back]);
}

/*
 * Unroll the first simple counted loop 4x. The original loop is kept as the
 * scalar tail; in front of it we emit
 *       if (limit < 3) goto tail          ; keeps limit - 3 from wrapping
 *       lim_m3 = limit - 3
 *   u4: if (iv >= lim_m3) goto tail
 *       body x4                           ; fresh temps per copy
 *       goto u4
 *   tail: <original loop>
 */
static bool p0_pass_loop_sroa(P0Func *fn) {
    int nv = fn->vreg_count;
    if (nv <= 0 || fn->stack_buf_bytes <= 0 || fn->label_count <= 0) return false;

    bool *is_frame = (bool *)calloc((size_t)nv, sizeof(bool));
    int64_t *frame_off = (int64_t *)calloc((size_t)nv, sizeof(int64_t));
    bool *escaped = (bool *)calloc((size_t)nv, sizeof(bool));
    p0_analyze_frame_ptrs(fn, is_frame, frame_off, escaped);

    int *lbl_pos = p0_label_positions(fn);
    bool changed = false;

    for (int back = 0; back < fn->inst_count; back++) {
        P0CountedLoop loop;
        if (!p0_match_counted_loop(fn, lbl_pos, back, &loop)) continue;
        bool ok = true;
        typedef struct { int32_t base_v; int64_t foff; int64_t disp; int sz; int32_t aux; bool stored; int32_t vreg; } LSlot;
        LSlot slots[24];
        int nslots = 0;
        for (int k = loop.cond + 1; k < loop.back; k++) {
            const P0Inst *in = &fn->insts[k];
            if (in->dead) continue;
            if (in->op == P0_LABEL || in->op == P0_BR || in->op == P0_CBR_ZERO || in->op == P0_CBR_NONZERO ||
                in->op == P0_CBR_CMP || in->op == P0_CBR_CMP_IMM || in->op == P0_CBR_F32 || in->op == P0_CALL || in->op == P0_RET ||
                in->op == P0_STORE_IDX || in->op == P0_LOAD_IDX) {
                ok = false; break;
            }
            bool is_ld = (in->op == P0_LOAD8 || in->op == P0_LOAD16 || in->op == P0_LOAD32 || in->op == P0_LOAD64);
            bool is_st = (in->op == P0_STORE8 || in->op == P0_STORE16 || in->op == P0_STORE32 || in->op == P0_STORE64);
            if (!is_ld && !is_st) continue;
            if (in->src0 < 0 || !is_frame[in->src0] || escaped[in->src0]) { ok = false; break; }
            /* base_v is hoisted before loop.hdr and written back after loop.back; it must be
             * defined strictly before loop.hdr and not redefined inside the loop. */
            bool base_before_hdr = false;
            for (int m = 0; m < loop.hdr; m++) {
                if (!fn->insts[m].dead && fn->insts[m].dst == in->src0) { base_before_hdr = true; break; }
            }
            if (base_before_hdr) {
                for (int m = loop.hdr; m <= loop.back; m++) {
                    if (!fn->insts[m].dead && fn->insts[m].dst == in->src0) { base_before_hdr = false; break; }
                }
            }
            if (!base_before_hdr) { ok = false; break; }
            int sz = (in->op == P0_LOAD8 || in->op == P0_STORE8) ? 1 :
                     (in->op == P0_LOAD16 || in->op == P0_STORE16) ? 2 :
                     (in->op == P0_LOAD32 || in->op == P0_STORE32) ? 4 : 8;
            /* Only promote 64-bit slots: narrower stores/loads require truncation & zero/sign-extension. */
            if (sz != 8) { ok = false; break; }
            int64_t foff = -frame_off[in->src0] + in->imm;
            int found = -1;
            for (int s = 0; s < nslots; s++) {
                if (slots[s].foff == foff && slots[s].sz == sz && (!is_ld || slots[s].aux == in->aux)) {
                    found = s;
                    if (is_st) slots[s].stored = true;
                    break;
                } else if (slots[s].foff < foff + sz && foff < slots[s].foff + slots[s].sz) {
                    ok = false; break;
                }
            }
            if (!ok) break;
            if (found < 0) {
                if (nslots >= 6) { ok = false; break; }
                slots[nslots].base_v = in->src0;
                slots[nslots].foff = foff;
                slots[nslots].disp = in->imm;
                slots[nslots].sz = sz;
                slots[nslots].aux = is_ld ? in->aux : 0;
                slots[nslots].stored = is_st;
                slots[nslots].vreg = -1;
                nslots++;
            }
        }
        int stored_cnt = 0;
        for (int s = 0; s < nslots; s++) if (slots[s].stored) stored_cnt++;
        if (!ok || stored_cnt == 0) continue;

        /* Write the slots back on the loop's own exit edge: the exit label may also be
         * reached from paths that never ran the loop (an else branch falling into it). */
        int32_t writeback_lbl = p0_new_label(fn);
        if (!p0_cbr_label_fits(writeback_lbl)) continue;
        P0Inst *cond = &fn->insts[loop.cond];
        int32_t exit_lbl = p0_cbr_label(cond->aux);
        cond->aux = p0_cbr_aux(p0_cbr_cc(cond->aux), writeback_lbl);

        for (int s = 0; s < nslots; s++) slots[s].vreg = p0_new_vreg(fn, true);

        for (int k = loop.cond + 1; k < loop.back; k++) {
            P0Inst *in = &fn->insts[k];
            if (in->dead) continue;
            bool is_ld = (in->op == P0_LOAD8 || in->op == P0_LOAD16 || in->op == P0_LOAD32 || in->op == P0_LOAD64);
            bool is_st = (in->op == P0_STORE8 || in->op == P0_STORE16 || in->op == P0_STORE32 || in->op == P0_STORE64);
            if (!is_ld && !is_st) continue;
            int64_t foff = -frame_off[in->src0] + in->imm;
            for (int s = 0; s < nslots; s++) {
                if (slots[s].foff == foff) {
                    if (is_ld) {
                        in->op = P0_MOV; in->src0 = slots[s].vreg; in->src1 = -1; in->imm = 0; in->aux = 0;
                    } else {
                        in->op = P0_MOV; in->dst = slots[s].vreg; in->src0 = in->src1; in->src1 = -1; in->imm = 0; in->aux = 0;
                    }
                    break;
                }
            }
        }

        P0Inst *out = (P0Inst *)malloc((size_t)(fn->inst_count + nslots * 2 + 10) * sizeof(P0Inst));
        int oc = 0;
        P0Inst hdr_ref = fn->insts[loop.hdr];
        for (int i = 0; i < fn->inst_count; i++) {
            if (i == loop.hdr) {
                for (int s = 0; s < nslots; s++) {
                    P0Op lop = (slots[s].sz == 1) ? P0_LOAD8 : (slots[s].sz == 2) ? P0_LOAD16 :
                               (slots[s].sz == 4) ? P0_LOAD32 : P0_LOAD64;
                    out[oc++] = p0_at_src_of(p0_make_inst(lop, slots[s].vreg, slots[s].base_v, -1, slots[s].disp, slots[s].aux), &hdr_ref);
                }
            }
            out[oc++] = fn->insts[i];
            if (i == loop.back) {
                out[oc++] = p0_at_src_of(p0_make_inst(P0_LABEL, -1, -1, -1, 0, writeback_lbl), &hdr_ref);
                for (int s = 0; s < nslots; s++) {
                    if (!slots[s].stored) continue;
                    P0Op sop = (slots[s].sz == 1) ? P0_STORE8 : (slots[s].sz == 2) ? P0_STORE16 :
                               (slots[s].sz == 4) ? P0_STORE32 : P0_STORE64;
                    out[oc++] = p0_at_src_of(p0_make_inst(sop, -1, slots[s].base_v, slots[s].vreg, slots[s].disp, 0), &hdr_ref);
                }
                p0_emit_branch_to_loop_exit(fn, loop.back, exit_lbl, out, &oc);
            }
        }
        free(fn->insts);
        fn->insts = out;
        fn->inst_count = oc;
        fn->inst_cap = oc + 8;
        changed = true;
        break;
    }

    free(lbl_pos);
    free(is_frame);
    free(frame_off);
    free(escaped);
    return changed;
}

/* ============================================================================
 * Pass 6a: AVX2 8-wide Auto-Vectorization for Unit-Stride f32 Loops
 * ============================================================================ */

static void p0_resolve_base(const P0Func *fn, int before_pos, int32_t v, int32_t *out_root, int64_t *out_off) {
    *out_root = v;
    *out_off = 0;
    for (int hop = 0; hop < 4; hop++) {
        int def = -1;
        int cnt = 0;
        for (int i = 0; i < before_pos; i++) {
            const P0Inst *in = &fn->insts[i];
            if (!in->dead && in->dst == *out_root) { def = i; cnt++; }
        }
        if (cnt != 1 || def < 0) break;
        const P0Inst *di = &fn->insts[def];
        if (di->op == P0_ADD_IMM && di->src0 >= 0) {
            *out_off += di->imm;
            *out_root = di->src0;
        } else if (di->op == P0_MOV && di->src0 >= 0) {
            *out_root = di->src0;
        } else {
            break;
        }
    }
}

/*
 * The vectorizers drop the per-element BOUNDS_CHK on iv after proving iv + width - 1 < len
 * from the loop limit. That proves only the upper bound, so when checks were present a
 * negative start must take the scalar tail, where the checks still trap.
 */
static void p0_emit_bounds_start_guard(int32_t iv, int64_t min_bchk, int32_t tail_lbl, const P0Inst *origin,
                                       P0Inst *out, int *oc) {
    if (min_bchk >= (1LL << 60)) return; /* no bounds checks in the body */
    out[(*oc)++] = p0_at_src_of(p0_make_inst(P0_CBR_CMP_IMM, -1, iv, -1, 0, p0_cbr_aux(P0_CC_LT, tail_lbl)), origin);
}

static void p0_pass_autovec_f32(P0Func *fn) {
    if (fn->label_count <= 0 || fn->inst_count > 1024 || fn->vreg_count <= 0) return;
    int min_pos = 0;
    for (int round = 0; round < 2; round++) {
        int *lbl_pos = p0_label_positions(fn);
        P0CountedLoop loop;
        bool found = false;
        for (int i = min_pos; i < fn->inst_count && !found; i++) {
            if (!p0_match_counted_loop(fn, lbl_pos, i, &loop)) continue;
            if (!p0_unrollable_body(fn, &loop)) continue;

            int nv = fn->vreg_count;
            int last_live = -1;
            for (int k = loop.cond + 1; k < loop.back; k++) {
                if (!fn->insts[k].dead) last_live = k;
            }
            if (last_live < 0 || fn->insts[last_live].op != P0_ADD_IMM ||
                fn->insts[last_live].dst != loop.iv || fn->insts[last_live].src0 != loop.iv ||
                fn->insts[last_live].imm != 1) continue;

            /* Check every body instruction is vectorizable f32 or unit-stride load/store/bounds_chk */
            bool *in_loop_def = (bool *)calloc((size_t)nv, sizeof(bool));
            bool *vec_vreg = (bool *)calloc((size_t)nv, sizeof(bool));
            bool ok = true;
            int n_f32 = 0, n_stores = 0;
            int64_t min_bchk = (1LL << 60);

            int32_t mem_root[32];
            int64_t mem_off[32];
            bool mem_is_store[32];
            int nmem = 0;

            for (int k = loop.cond + 1; k < loop.back; k++) {
                const P0Inst *bi = &fn->insts[k];
                if (bi->dead || k == last_live) continue;
                if (bi->dst >= 0 && bi->dst < nv) in_loop_def[bi->dst] = true;
            }
            /* Reject if any in-loop-defined vreg (other than iv) is used outside the loop */
            for (int k = 0; k < fn->inst_count && ok; k++) {
                if (k > loop.cond && k < loop.back) continue;
                const P0Inst *oi = &fn->insts[k];
                if (oi->dead) continue;
                if (oi->src0 >= 0 && oi->src0 != loop.iv && in_loop_def[oi->src0]) ok = false;
                if (oi->src1 >= 0 && oi->src1 != loop.iv && in_loop_def[oi->src1]) ok = false;
                if (oi->src2 >= 0 && oi->src2 != loop.iv && in_loop_def[oi->src2]) ok = false;
                if (oi->op == P0_CALL) {
                    for (int a = 0; a < (int)oi->imm && a < P0_MAX_CALL_ARGS; a++) {
                        int32_t av = oi->call_args[a];
                        if (av >= 0 && av != loop.iv && in_loop_def[av]) ok = false;
                    }
                }
            }
            /* Also reject if any in-loop-defined vreg is read BEFORE its first write in the loop (loop-carried) */
            bool *seen_def = (bool *)calloc((size_t)nv, sizeof(bool));
            for (int k = loop.cond + 1; k < loop.back && ok; k++) {
                const P0Inst *bi = &fn->insts[k];
                if (bi->dead || k == last_live) continue;
                if (bi->src0 >= 0 && bi->src0 != loop.iv && in_loop_def[bi->src0] && !seen_def[bi->src0]) ok = false;
                if (bi->src1 >= 0 && bi->src1 != loop.iv && in_loop_def[bi->src1] && !seen_def[bi->src1]) ok = false;
                if (bi->src2 >= 0 && bi->src2 != loop.iv && in_loop_def[bi->src2] && !seen_def[bi->src2]) ok = false;
                if (bi->dst >= 0 && bi->dst < nv) seen_def[bi->dst] = true;
            }
            free(seen_def);

            for (int k = loop.cond + 1; k < loop.back && ok; k++) {
                const P0Inst *bi = &fn->insts[k];
                if (bi->dead || k == last_live) continue;
                if (bi->op == P0_BOUNDS_CHK) {
                    if (bi->src0 != loop.iv || bi->imm < 8) { ok = false; break; }
                    if (bi->imm < min_bchk) min_bchk = bi->imm;
                } else if (bi->op == P0_ADD_IMM) {
                    /* Loop-invariant address calc (base + field_off) */
                    if (bi->src0 < 0 || bi->src0 == loop.iv || in_loop_def[bi->src0]) { ok = false; break; }
                } else if (bi->op == P0_LOAD_IDX) {
                    if (bi->aux != 4 || bi->src1 != loop.iv || bi->src0 < 0 || bi->src0 == loop.iv || bi->dst < 0) {
                        ok = false; break;
                    }
                    int32_t r; int64_t off;
                    p0_resolve_base(fn, loop.hdr, bi->src0, &r, &off);
                    /* Also resolve in-loop ADD_IMM(inv_base, c) */
                    if (in_loop_def[bi->src0]) {
                        int dpos = -1;
                        for (int j = loop.cond + 1; j < k; j++)
                            if (!fn->insts[j].dead && fn->insts[j].dst == bi->src0) dpos = j;
                        if (dpos < 0 || fn->insts[dpos].op != P0_ADD_IMM) { ok = false; break; }
                        p0_resolve_base(fn, loop.hdr, fn->insts[dpos].src0, &r, &off);
                        off += fn->insts[dpos].imm;
                    }
                    if (nmem >= 32) { ok = false; break; }
                    mem_root[nmem] = r; mem_off[nmem] = off + bi->imm; mem_is_store[nmem] = false; nmem++;
                    vec_vreg[bi->dst] = true;
                } else if (bi->op == P0_STORE_IDX) {
                    if (bi->aux != 4 || bi->src1 != loop.iv || bi->src0 < 0 || bi->src0 == loop.iv ||
                        bi->src2 < 0 || !vec_vreg[bi->src2]) {
                        ok = false; break;
                    }
                    int32_t r; int64_t off;
                    p0_resolve_base(fn, loop.hdr, bi->src0, &r, &off);
                    if (in_loop_def[bi->src0]) {
                        int dpos = -1;
                        for (int j = loop.cond + 1; j < k; j++)
                            if (!fn->insts[j].dead && fn->insts[j].dst == bi->src0) dpos = j;
                        if (dpos < 0 || fn->insts[dpos].op != P0_ADD_IMM) { ok = false; break; }
                        p0_resolve_base(fn, loop.hdr, fn->insts[dpos].src0, &r, &off);
                        off += fn->insts[dpos].imm;
                    }
                    if (nmem >= 32) { ok = false; break; }
                    mem_root[nmem] = r; mem_off[nmem] = off + bi->imm; mem_is_store[nmem] = true; nmem++;
                    n_stores++;
                } else if (bi->op == P0_F32_ADD || bi->op == P0_F32_SUB ||
                           bi->op == P0_F32_MUL || bi->op == P0_F32_DIV) {
                    if (bi->dst < 0 || bi->src0 < 0 || bi->src1 < 0) { ok = false; break; }
                    /* iv differs per lane, so it must not be splatted like an invariant */
                    if (bi->src0 == loop.iv || bi->src1 == loop.iv) { ok = false; break; }
                    if ((in_loop_def[bi->src0] && !vec_vreg[bi->src0]) ||
                        (in_loop_def[bi->src1] && !vec_vreg[bi->src1])) { ok = false; break; }
                    vec_vreg[bi->dst] = true;
                    n_f32++;
                } else if (bi->op == P0_MOV && bi->dst >= 0 && bi->src0 >= 0) {
                    if (vec_vreg[bi->src0]) vec_vreg[bi->dst] = true;
                    else if (in_loop_def[bi->src0]) { ok = false; break; }
                } else {
                    ok = false; break;
                }
            }

            /* Alias safety: every store must either have exact same (root, off) or |off_a - off_b| >= 32 */
            if (ok && n_f32 > 0 && n_stores > 0) {
                for (int a = 0; a < nmem && ok; a++) {
                    if (!mem_is_store[a]) continue;
                    for (int b = 0; b < nmem && ok; b++) {
                        if (a == b) continue;
                        if (mem_root[a] != mem_root[b]) { ok = false; break; }
                        int64_t diff = mem_off[a] - mem_off[b];
                        if (diff < 0) diff = -diff;
                        if (diff != 0 && diff < 32) { ok = false; break; }
                    }
                }
            } else {
                ok = false;
            }

            if (!ok) {
                free(in_loop_def);
                free(vec_vreg);
                continue;
            }

            /* Check vector loop fits in 16-bit label encoding */
            int32_t tail_lbl = fn->insts[loop.hdr].aux;
            if (!p0_cbr_label_fits(tail_lbl)) {
                free(in_loop_def); free(vec_vreg);
                break;
            }
            int32_t vec_lbl = p0_new_label(fn);
            P0Inst cond = fn->insts[loop.cond];
            int32_t lim_m7 = p0_new_vreg(fn, false);

            /* Allocate splat vregs for any loop-invariant f32 operands */
            int old_nv = fn->vreg_count;
            int32_t *splat_v = (int32_t *)malloc((size_t)old_nv * sizeof(int32_t));
            int32_t *vmap = (int32_t *)malloc((size_t)old_nv * sizeof(int32_t));
            for (int v = 0; v < old_nv; v++) { splat_v[v] = -1; vmap[v] = v; }

            P0Inst *out = (P0Inst *)malloc((size_t)(fn->inst_count + 400) * sizeof(P0Inst));
            int oc = 0;
            for (int j = 0; j < loop.hdr; j++) out[oc++] = fn->insts[j];

            /* Unroll 8-wide f32 vector loop 4x (32 floats/iter) or 2x (16 floats/iter) when alias separation allows */
            int64_t min_sep = (1LL << 60);
            for (int a = 0; a < nmem; a++) {
                if (!mem_is_store[a]) continue;
                for (int b = 0; b < nmem; b++) {
                    if (a == b) continue;
                    int64_t diff = mem_off[a] - mem_off[b];
                    if (diff < 0) diff = -diff;
                    if (diff != 0 && diff < min_sep) min_sep = diff;
                }
            }
            int n_u = (min_sep >= 128) ? 4 : (min_sep >= 64) ? 2 : 1;
            int vec_step = n_u * 8;
            int vec_guard = vec_step - 1;

            /* Vector loop entry guards (exact bounds-check & limit preservation) */
            p0_emit_bounds_start_guard(loop.iv, min_bchk, tail_lbl, &cond, out, &oc);
            if (cond.op == P0_CBR_CMP_IMM) {
                int64_t eff = cond.imm;
                if (min_bchk < eff) eff = min_bchk;
                out[oc++] = p0_at_src_of(p0_make_inst(P0_CONST, lim_m7, -1, -1, eff - vec_guard, 0), &cond);
            } else {
                if (min_bchk < (1LL << 60)) {
                    out[oc++] = p0_at_src_of(p0_make_inst(P0_CBR_CMP_IMM, -1, cond.src1, -1, min_bchk,
                                                          p0_cbr_aux(P0_CC_GT, tail_lbl)), &cond);
                }
                out[oc++] = p0_at_src_of(p0_make_inst(P0_CBR_CMP_IMM, -1, cond.src1, -1, vec_guard,
                                                      p0_cbr_aux(P0_CC_LT, tail_lbl)), &cond);
                out[oc++] = p0_at_src_of(p0_make_inst(P0_SUB_IMM, lim_m7, cond.src1, -1, vec_guard, 0), &cond);
            }

            /* Emit splats & hoisted invariant ADD_IMM before the vector loop */
            for (int k = loop.cond + 1; k < loop.back; k++) {
                const P0Inst *bi = &fn->insts[k];
                if (bi->dead || k == last_live) continue;
                if (bi->op == P0_ADD_IMM && bi->dst >= 0) {
                    int32_t fresh = p0_new_vreg(fn, false);
                    vmap[bi->dst] = fresh;
                    out[oc++] = p0_at_src_of(p0_make_inst(P0_ADD_IMM, fresh, bi->src0, -1, bi->imm, 0), bi);
                } else if (bi->op == P0_F32_ADD || bi->op == P0_F32_SUB ||
                           bi->op == P0_F32_MUL || bi->op == P0_F32_DIV) {
                    int32_t srcs[2] = { bi->src0, bi->src1 };
                    for (int s = 0; s < 2; s++) {
                        int32_t sv = srcs[s];
                        if (sv >= 0 && !in_loop_def[sv] && splat_v[sv] < 0) {
                            int32_t sp = p0_new_vreg(fn, false);
                            splat_v[sv] = sp;
                            out[oc++] = p0_at_src_of(p0_make_inst(P0_VF32_SPLAT, sp, sv, -1, 0, 0), bi);
                        }
                    }
                }
            }

            /* Emit rotated 8-wide AVX2 main loop (1 branch per iteration) */
            bool rot_vec = p0_cbr_label_fits(vec_lbl);
            if (rot_vec) {
                out[oc++] = p0_at_src_of(p0_make_inst(P0_CBR_CMP, -1, loop.iv, lim_m7, 0,
                                                      p0_cbr_aux(P0_CC_GE, tail_lbl)), &cond);
                out[oc++] = p0_at_src_of(p0_make_inst(P0_LABEL, -1, -1, -1, 0, vec_lbl), &cond);
            } else {
                out[oc++] = p0_at_src_of(p0_make_inst(P0_LABEL, -1, -1, -1, 0, vec_lbl), &cond);
                out[oc++] = p0_at_src_of(p0_make_inst(P0_CBR_CMP, -1, loop.iv, lim_m7, 0,
                                                      p0_cbr_aux(P0_CC_GE, tail_lbl)), &cond);
            }

            int32_t *vmap_base = (int32_t *)malloc((size_t)old_nv * sizeof(int32_t));
            memcpy(vmap_base, vmap, (size_t)old_nv * sizeof(int32_t));
            for (int u = 0; u < n_u; u++) {
                memcpy(vmap, vmap_base, (size_t)old_nv * sizeof(int32_t));
                for (int k = loop.cond + 1; k < loop.back; k++) {
                    P0Inst bi = fn->insts[k];
                    if (bi.dead || k == last_live || bi.op == P0_BOUNDS_CHK || bi.op == P0_ADD_IMM) continue;
                    int32_t orig_dst = bi.dst;
                    int32_t s0 = (bi.src0 >= 0 && bi.src0 < old_nv) ? (splat_v[bi.src0] >= 0 ? splat_v[bi.src0] : vmap[bi.src0]) : -1;
                    int32_t s1 = (bi.src1 >= 0 && bi.src1 < old_nv) ? (splat_v[bi.src1] >= 0 ? splat_v[bi.src1] : vmap[bi.src1]) : -1;
                    int32_t s2 = (bi.src2 >= 0 && bi.src2 < old_nv) ? (splat_v[bi.src2] >= 0 ? splat_v[bi.src2] : vmap[bi.src2]) : -1;
                    int32_t dst = orig_dst;
                    if (orig_dst >= 0 && orig_dst < old_nv) {
                        dst = p0_new_vreg(fn, false);
                        vmap[orig_dst] = dst;
                    }
                    if (bi.op == P0_LOAD_IDX) {
                        bi.op = P0_VF32_LOAD_IDX; bi.dst = dst; bi.src0 = s0; bi.src1 = loop.iv;
                        bi.imm += (int64_t)u * 32;
                    } else if (bi.op == P0_STORE_IDX) {
                        bi.op = P0_VF32_STORE_IDX; bi.src0 = s0; bi.src1 = loop.iv; bi.src2 = s2;
                        bi.imm += (int64_t)u * 32;
                    } else if (bi.op == P0_F32_ADD) {
                        bi.op = P0_VF32_ADD; bi.dst = dst; bi.src0 = s0; bi.src1 = s1;
                    } else if (bi.op == P0_F32_SUB) {
                        bi.op = P0_VF32_SUB; bi.dst = dst; bi.src0 = s0; bi.src1 = s1;
                    } else if (bi.op == P0_F32_MUL) {
                        bi.op = P0_VF32_MUL; bi.dst = dst; bi.src0 = s0; bi.src1 = s1;
                    } else if (bi.op == P0_F32_DIV) {
                        bi.op = P0_VF32_DIV; bi.dst = dst; bi.src0 = s0; bi.src1 = s1;
                    } else if (bi.op == P0_MOV) {
                        bi.dst = dst; bi.src0 = s0;
                    }
                    out[oc++] = bi;
                }
            }
            free(vmap_base);
            out[oc++] = p0_at_src_of(p0_make_inst(P0_ADD_IMM, loop.iv, loop.iv, -1, vec_step, 0), &fn->insts[last_live]);
            if (rot_vec) {
                out[oc++] = p0_at_src_of(p0_make_inst(P0_CBR_CMP, -1, loop.iv, lim_m7, 0,
                                                      p0_cbr_aux(P0_CC_LT, vec_lbl)), &fn->insts[loop.back]);
            } else {
                out[oc++] = p0_at_src_of(p0_make_inst(P0_BR, -1, -1, -1, 0, vec_lbl), &fn->insts[loop.back]);
            }

            int new_after_tail = oc + (loop.back - loop.hdr) + 1;
            for (int j = loop.hdr; j < fn->inst_count; j++) out[oc++] = fn->insts[j];

            free(fn->insts);
            fn->insts = out;
            fn->inst_count = oc;
            fn->inst_cap = oc + 16;
            min_pos = new_after_tail;
            found = true;

            free(splat_v);
            free(vmap);
            free(in_loop_def);
            free(vec_vreg);
        }
        free(lbl_pos);
        if (!found) break;
    }
}

/* ============================================================================
 * Pass 6a-ii: AVX2 4-wide Auto-Vectorization for Unit-Stride i64 Loops
 * ============================================================================ */

static bool p0_vreg_is_op_before(const P0Func *fn, int before_pos, int32_t v, P0Op op) {
    int cnt = 0;
    bool match = false;
    for (int i = 0; i < before_pos; i++) {
        const P0Inst *in = &fn->insts[i];
        if (!in->dead && in->dst == v) { cnt++; match = (in->op == op); }
    }
    return cnt == 1 && match;
}

static void p0_pass_autovec_i64(P0Func *fn) {
    if (fn->label_count <= 0 || fn->inst_count > 1024 || fn->vreg_count <= 0) return;
    int min_pos = 0;
    for (int round = 0; round < 4; round++) {
        int *lbl_pos = p0_label_positions(fn);
        P0CountedLoop loop;
        bool found = false;
        for (int i = min_pos; i < fn->inst_count && !found; i++) {
            if (!p0_match_counted_loop(fn, lbl_pos, i, &loop)) continue;
            if (!p0_unrollable_body(fn, &loop)) continue;

            int nv = fn->vreg_count;
            int last_live = -1;
            for (int k = loop.cond + 1; k < loop.back; k++) {
                if (!fn->insts[k].dead) last_live = k;
            }
            if (last_live < 0 || fn->insts[last_live].op != P0_ADD_IMM ||
                fn->insts[last_live].dst != loop.iv || fn->insts[last_live].src0 != loop.iv ||
                fn->insts[last_live].imm != 1) continue;

            bool *in_loop_def = (bool *)calloc((size_t)nv, sizeof(bool));
            bool *vec_vreg = (bool *)calloc((size_t)nv, sizeof(bool));
            bool *is_idx_add = (bool *)calloc((size_t)nv, sizeof(bool));
            bool *is_const_v = (bool *)calloc((size_t)nv, sizeof(bool));
            int32_t *idx_inv = (int32_t *)malloc((size_t)nv * sizeof(int32_t));
            int64_t *const_val = (int64_t *)calloc((size_t)nv, sizeof(int64_t));
            for (int v = 0; v < nv; v++) idx_inv[v] = -1;

            bool ok = true;
            int n_alu = 0, n_stores = 0;
            (void)n_alu;
            int64_t min_bchk = (1LL << 60);

            int32_t mem_root[32], mem_idx_inv[32];
            int64_t mem_off[32];
            bool mem_is_store[32];
            int nmem = 0;

            for (int k = loop.cond + 1; k < loop.back; k++) {
                const P0Inst *bi = &fn->insts[k];
                if (bi->dead || k == last_live) continue;
                if (bi->dst >= 0 && bi->dst < nv) in_loop_def[bi->dst] = true;
            }
            /* Reject if any in-loop-defined vreg (other than iv) is used outside the loop */
            for (int k = 0; k < fn->inst_count && ok; k++) {
                if (k > loop.cond && k < loop.back) continue;
                const P0Inst *oi = &fn->insts[k];
                if (oi->dead) continue;
                if (oi->src0 >= 0 && oi->src0 != loop.iv && in_loop_def[oi->src0]) ok = false;
                if (oi->src1 >= 0 && oi->src1 != loop.iv && in_loop_def[oi->src1]) ok = false;
                if (oi->src2 >= 0 && oi->src2 != loop.iv && in_loop_def[oi->src2]) ok = false;
                if (oi->op == P0_CALL) {
                    for (int a = 0; a < (int)oi->imm && a < P0_MAX_CALL_ARGS; a++) {
                        int32_t av = oi->call_args[a];
                        if (av >= 0 && av != loop.iv && in_loop_def[av]) ok = false;
                    }
                }
            }
            /* Reject loop-carried scalars (read before first write in loop) */
            bool *seen_def = (bool *)calloc((size_t)nv, sizeof(bool));
            for (int k = loop.cond + 1; k < loop.back && ok; k++) {
                const P0Inst *bi = &fn->insts[k];
                if (bi->dead || k == last_live) continue;
                if (bi->src0 >= 0 && bi->src0 != loop.iv && in_loop_def[bi->src0] && !seen_def[bi->src0]) ok = false;
                if (bi->src1 >= 0 && bi->src1 != loop.iv && in_loop_def[bi->src1] && !seen_def[bi->src1]) ok = false;
                if (bi->src2 >= 0 && bi->src2 != loop.iv && in_loop_def[bi->src2] && !seen_def[bi->src2]) ok = false;
                if (bi->dst >= 0 && bi->dst < nv) seen_def[bi->dst] = true;
            }
            free(seen_def);

            for (int k = loop.cond + 1; k < loop.back && ok; k++) {
                const P0Inst *bi = &fn->insts[k];
                if (bi->dead || k == last_live) continue;
                if (bi->op == P0_BOUNDS_CHK) {
                    if (bi->src0 != loop.iv || bi->imm < 4) { ok = false; break; }
                    if (bi->imm < min_bchk) min_bchk = bi->imm;
                } else if (bi->op == P0_ADD && ((bi->src0 == loop.iv) ^ (bi->src1 == loop.iv)) && bi->dst >= 0) {
                    /* Index expression: idx = inv + iv (unit stride in iv!) */
                    int32_t other = (bi->src0 == loop.iv) ? bi->src1 : bi->src0;
                    if (other < 0 || in_loop_def[other]) { ok = false; break; }
                    is_idx_add[bi->dst] = true;
                    idx_inv[bi->dst] = other;
                } else if (bi->op == P0_LOAD_IDX) {
                    if ((bi->aux != 8 && bi->aux != -8) || bi->src0 < 0 || bi->src1 < 0 || bi->dst < 0) { ok = false; break; }
                    if (bi->src1 != loop.iv && !is_idx_add[bi->src1]) { ok = false; break; }
                    if (in_loop_def[bi->src0]) { ok = false; break; }
                    int32_t r; int64_t off;
                    p0_resolve_base(fn, loop.hdr, bi->src0, &r, &off);
                    if (nmem >= 32) { ok = false; break; }
                    mem_root[nmem] = r; mem_off[nmem] = off + bi->imm;
                    mem_idx_inv[nmem] = (bi->src1 == loop.iv) ? -1 : idx_inv[bi->src1];
                    mem_is_store[nmem] = false; nmem++;
                    vec_vreg[bi->dst] = true;
                } else if (bi->op == P0_STORE_IDX) {
                    if ((bi->aux != 8 && bi->aux != -8) || bi->src0 < 0 || bi->src1 < 0 || bi->src2 < 0) { ok = false; break; }
                    if (bi->src1 != loop.iv && !is_idx_add[bi->src1]) { ok = false; break; }
                    if (in_loop_def[bi->src0]) { ok = false; break; }
                    if (bi->src2 == loop.iv || (!vec_vreg[bi->src2] && in_loop_def[bi->src2])) { ok = false; break; }
                    int32_t r; int64_t off;
                    p0_resolve_base(fn, loop.hdr, bi->src0, &r, &off);
                    if (nmem >= 32) { ok = false; break; }
                    mem_root[nmem] = r; mem_off[nmem] = off + bi->imm;
                    mem_idx_inv[nmem] = (bi->src1 == loop.iv) ? -1 : idx_inv[bi->src1];
                    mem_is_store[nmem] = true; nmem++;
                    n_stores++;
                } else if (bi->op == P0_ADD || bi->op == P0_SUB || bi->op == P0_MUL ||
                           bi->op == P0_AND || bi->op == P0_OR || bi->op == P0_XOR) {
                    if (bi->dst < 0 || bi->src0 < 0 || bi->src1 < 0) { ok = false; break; }
                    if (bi->src0 == loop.iv || bi->src1 == loop.iv) { ok = false; break; }
                    if ((in_loop_def[bi->src0] && !vec_vreg[bi->src0]) ||
                        (in_loop_def[bi->src1] && !vec_vreg[bi->src1])) { ok = false; break; }
                    vec_vreg[bi->dst] = true;
                    n_alu++;
                } else if (bi->op == P0_ASHR_IMM && bi->dst >= 0 && bi->src0 >= 0 &&
                           vec_vreg[bi->src0] && bi->imm >= 1 && bi->imm <= 31) {
                    vec_vreg[bi->dst] = true;
                    n_alu++;
                } else if ((bi->op == P0_ADD_IMM || bi->op == P0_SUB_IMM || bi->op == P0_MUL_IMM) &&
                           bi->dst >= 0 && bi->src0 >= 0) {
                    if (vec_vreg[bi->src0]) { vec_vreg[bi->dst] = true; n_alu++; }
                    else { ok = false; break; }
                } else if (bi->op == P0_SELECT_CMP_IMM && (P0CmpOp)bi->aux == P0_CC_GT &&
                           bi->dst >= 0 && bi->src0 >= 0 && bi->src1 >= 0 && bi->src2 >= 0 &&
                           vec_vreg[bi->src0] && vec_vreg[bi->src1] && vec_vreg[bi->src2]) {
                    vec_vreg[bi->dst] = true;
                    n_alu++;
                } else if (bi->op == P0_CONST && bi->dst >= 0) {
                    is_const_v[bi->dst] = true;
                    const_val[bi->dst] = bi->imm;
                    vec_vreg[bi->dst] = true;
                } else if (bi->op == P0_MOV && bi->dst >= 0 && bi->src0 >= 0) {
                    if (vec_vreg[bi->src0]) {
                        vec_vreg[bi->dst] = true;
                    } else if (is_idx_add[bi->src0]) {
                        is_idx_add[bi->dst] = true;
                        idx_inv[bi->dst] = idx_inv[bi->src0];
                    } else {
                        ok = false; break;
                    }
                } else {
                    ok = false; break;
                }
            }

            /* Alias safety: every store must not partially overlap any other mem op.
             * Distinct P0_PARAM pointers are allowed via a runtime non-overlap guard (p == q || |p - q| >= 32). */
            int32_t alias_p[8], alias_q[8];
            int nalias = 0;
            if (ok && n_stores > 0) {
                for (int a = 0; a < nmem && ok; a++) {
                    if (!mem_is_store[a]) continue;
                    bool a_frame = p0_vreg_is_op_before(fn, loop.hdr, mem_root[a], P0_LEA_FRAME);
                    bool a_param = p0_vreg_is_op_before(fn, loop.hdr, mem_root[a], P0_PARAM);
                    for (int b = 0; b < nmem && ok; b++) {
                        if (a == b) continue;
                        if (mem_root[a] == mem_root[b]) {
                            if (mem_idx_inv[a] != mem_idx_inv[b]) { ok = false; break; }
                            int64_t diff = mem_off[a] - mem_off[b];
                            if (diff < 0) diff = -diff;
                            if (diff != 0 && diff < 32) { ok = false; break; }
                        } else {
                            bool b_frame = p0_vreg_is_op_before(fn, loop.hdr, mem_root[b], P0_LEA_FRAME);
                            bool b_param = p0_vreg_is_op_before(fn, loop.hdr, mem_root[b], P0_PARAM);
                            if ((a_frame && b_param) || (a_param && b_frame)) continue;
                            if (a_param && b_param && mem_off[a] == 0 && mem_off[b] == 0 &&
                                mem_idx_inv[a] == mem_idx_inv[b]) {
                                int32_t pa = mem_root[a], pb = mem_root[b];
                                if (pa > pb) { int32_t t = pa; pa = pb; pb = t; }
                                bool dup = false;
                                for (int e = 0; e < nalias; e++)
                                    if (alias_p[e] == pa && alias_q[e] == pb) dup = true;
                                if (!dup) {
                                    if (nalias >= 8) { ok = false; break; }
                                    alias_p[nalias] = pa; alias_q[nalias] = pb; nalias++;
                                }
                                continue;
                            }
                            ok = false; break;
                        }
                    }
                }
            } else {
                ok = false;
            }

            if (!ok) {
                free(in_loop_def); free(vec_vreg); free(is_idx_add); free(is_const_v);
                free(idx_inv); free(const_val);
                continue;
            }

            int32_t tail_lbl = fn->insts[loop.hdr].aux;
            if (!p0_cbr_label_fits(tail_lbl)) {
                free(in_loop_def); free(vec_vreg); free(is_idx_add); free(is_const_v);
                free(idx_inv); free(const_val);
                break;
            }

            P0Inst cond = fn->insts[loop.cond];
            int64_t init_v = 0;
            bool exact_mul4 = false;
            bool full_unroll4 = false;
            int full_vec_iters = 0;
            int full_rem_iters = 0;
            int loop_unroll = 1;
            int body_live = 0;
            for (int k = loop.cond + 1; k < loop.back; k++) {
                if (!fn->insts[k].dead && k != last_live && fn->insts[k].op != P0_BOUNDS_CHK) body_live++;
            }
            if (cond.op == P0_CBR_CMP_IMM && p0_iv_init_const(fn, loop.hdr, loop.iv, &init_v) &&
                cond.imm > init_v && cond.imm <= min_bchk) {
                int64_t trip = cond.imm - init_v;
                int refs = 0;
                for (int j = 0; j < fn->inst_count; j++)
                    if (!fn->insts[j].dead && p0_branch_label(&fn->insts[j]) == tail_lbl) refs++;
                if (refs == 1) {
                    if (nalias == 0 && (trip % 4 == 0)) exact_mul4 = true;
                    if (trip == 16 && body_live <= 12) {
                        full_unroll4 = true;
                        full_vec_iters = 4;
                        full_rem_iters = 0;
                    } else if (nalias == 0 && trip >= 4 && trip <= 32 && body_live <= 8) {
                        full_unroll4 = true;
                        exact_mul4 = true;
                        full_vec_iters = (int)(trip / 4);
                        full_rem_iters = (int)(trip % 4);
                    } else if (exact_mul4 && !full_unroll4 && nalias == 0) {
                        int64_t min_sep = (1LL << 60);
                        for (int a = 0; a < nmem; a++) {
                            if (!mem_is_store[a]) continue;
                            for (int b = 0; b < nmem; b++) {
                                if (a == b || mem_root[a] != mem_root[b]) continue;
                                int64_t d = mem_off[a] - mem_off[b];
                                if (d < 0) d = -d;
                                if (d != 0 && d < min_sep) min_sep = d;
                            }
                        }
                        if ((trip % 16 == 0) && body_live <= 6 && min_sep >= 128) loop_unroll = 4;
                        else if ((trip % 8 == 0) && body_live <= 14 && min_sep >= 64) loop_unroll = 2;
                    }
                }
            }

            /* P0_CBR_CMP_IMM encodes imm as int32; ensure eff - 3 fits without overflow. */
            if (!exact_mul4 && !full_unroll4 && cond.op == P0_CBR_CMP_IMM) {
                int64_t eff = (min_bchk < cond.imm) ? min_bchk : cond.imm;
                if (eff < (int64_t)INT32_MIN + 3 || eff > (int64_t)INT32_MAX) {
                    free(in_loop_def); free(vec_vreg); free(is_idx_add); free(is_const_v);
                    free(idx_inv); free(const_val);
                    continue;
                }
            }

            int32_t vec_lbl = exact_mul4 ? tail_lbl : p0_new_label(fn);
            int old_nv = fn->vreg_count;
            int32_t *splat_v = (int32_t *)malloc((size_t)old_nv * sizeof(int32_t));
            int32_t *vmap = (int32_t *)malloc((size_t)old_nv * sizeof(int32_t));
            if (!splat_v || !vmap) {
                free(splat_v); free(vmap);
                free(in_loop_def); free(vec_vreg); free(is_idx_add); free(is_const_v);
                free(idx_inv); free(const_val);
                free(lbl_pos);
                return;
            }
            for (int v = 0; v < old_nv; v++) { splat_v[v] = -1; vmap[v] = v; }

            /* Track splatted immediate constants for ADD_IMM/SUB_IMM/MUL_IMM/CONST on vectors.
             * Every body instruction contributes at most one, and p0_unrollable_body caps the
             * body at 36, so the table never fills (a full table would leave operands unset). */
            int64_t imm_vals[40];
            int32_t imm_splats[40];
            int nimm = 0;

            /* Growable output buffer: unrolled P0_MUL expands 8x per op, so a fixed slack can overflow. */
            int out_cap = fn->inst_count + 256;
            P0Inst *out = (P0Inst *)malloc((size_t)out_cap * sizeof(P0Inst));
            int oc = 0;
            if (!out) goto av64_oom;
#define AV64_PUSH(inst_expr) do { if (!p0_out_push(&out, &oc, &out_cap, (inst_expr))) goto av64_oom; } while (0)
            for (int j = 0; j < loop.hdr; j++) AV64_PUSH(fn->insts[j]);

            /* Runtime alias guard for distinct P0_PARAM pointers: allow p == q || |p - q| >= 32 */
            for (int e = 0; e < nalias; e++) {
                int32_t ok_lbl = p0_new_label(fn);
                int32_t d1 = p0_new_vreg(fn, false);
                int32_t d2 = p0_new_vreg(fn, false);
                AV64_PUSH(p0_at_src_of(p0_make_inst(P0_SUB, d1, alias_p[e], alias_q[e], 0, 0), &cond));
                AV64_PUSH(p0_at_src_of(p0_make_inst(P0_CBR_ZERO, -1, d1, -1, 0, ok_lbl), &cond));
                AV64_PUSH(p0_at_src_of(p0_make_inst(P0_ADD_IMM, d2, d1, -1, 31, 0), &cond));
                AV64_PUSH(p0_at_src_of(p0_make_inst(P0_CBR_CMP_IMM, -1, d2, -1, 63,
                                                    p0_cbr_aux(P0_CC_ULT, tail_lbl)), &cond));
                AV64_PUSH(p0_at_src_of(p0_make_inst(P0_LABEL, -1, -1, -1, 0, ok_lbl), &cond));
            }

            /* Entry guard for non-exact loops (skipped when full_unroll4) */
            int32_t lim_m3 = -1;
            if (!exact_mul4 && !full_unroll4) {
                if (!p0_out_ensure(&out, &out_cap, oc + 4)) goto av64_oom;
                p0_emit_bounds_start_guard(loop.iv, min_bchk, tail_lbl, &cond, out, &oc);
                if (cond.op == P0_CBR_CMP_IMM) {
                    int64_t eff = cond.imm;
                    if (min_bchk < eff) eff = min_bchk;
                    lim_m3 = -2; /* use immediate eff - 3 */
                    (void)eff;
                } else {
                    lim_m3 = p0_new_vreg(fn, false);
                    if (min_bchk < (1LL << 60)) {
                        AV64_PUSH(p0_at_src_of(p0_make_inst(P0_CBR_CMP_IMM, -1, cond.src1, -1, min_bchk,
                                                            p0_cbr_aux(P0_CC_GT, tail_lbl)), &cond));
                    }
                    AV64_PUSH(p0_at_src_of(p0_make_inst(P0_CBR_CMP_IMM, -1, cond.src1, -1, 3,
                                                        p0_cbr_aux(P0_CC_LT, tail_lbl)), &cond));
                    AV64_PUSH(p0_at_src_of(p0_make_inst(P0_SUB_IMM, lim_m3, cond.src1, -1, 3, 0), &cond));
                }
            }

            /* Emit splats before the vector loop */
            for (int k = loop.cond + 1; k < loop.back; k++) {
                const P0Inst *bi = &fn->insts[k];
                if (bi->dead || k == last_live) continue;
                if ((bi->op == P0_ADD || bi->op == P0_SUB || bi->op == P0_MUL ||
                     bi->op == P0_AND || bi->op == P0_OR || bi->op == P0_XOR) &&
                    !(bi->dst >= 0 && is_idx_add[bi->dst])) {
                    int32_t srcs[2] = { bi->src0, bi->src1 };
                    for (int s = 0; s < 2; s++) {
                        int32_t sv = srcs[s];
                        if (sv >= 0 && !in_loop_def[sv] && splat_v[sv] < 0) {
                            int32_t sp = p0_new_vreg(fn, false);
                            splat_v[sv] = sp;
                            /* Try to fuse LOAD_IDX(base, idx, disp, ±8) + VI64_SPLAT -> VI64_BROADCAST_IDX */
                            int fuse_ld = -1;
                            bool sv_used_outside = false;
                            for (int m = 0; m < fn->inst_count; m++) {
                                if (m > loop.cond && m < loop.back) continue;
                                const P0Inst *mi = &fn->insts[m];
                                if (mi->dead) continue;
                                if (mi->src0 == sv || mi->src1 == sv || mi->src2 == sv) { sv_used_outside = true; break; }
                                if (mi->op == P0_CALL) {
                                    for (int a = 0; a < (int)mi->imm && a < P0_MAX_CALL_ARGS; a++)
                                        if (mi->call_args[a] == sv) { sv_used_outside = true; break; }
                                }
                            }
                            if (!sv_used_outside) {
                                for (int m = loop.hdr - 1; m >= 0; m--) {
                                    const P0Inst *mi = &fn->insts[m];
                                    if (mi->dead) continue;
                                    if (mi->op == P0_LABEL || mi->op == P0_CALL ||
                                        mi->op == P0_STORE8 || mi->op == P0_STORE16 || mi->op == P0_STORE32 ||
                                        mi->op == P0_STORE64 || mi->op == P0_STORE_IDX ||
                                        mi->op == P0_VF32_STORE_IDX || mi->op == P0_VI64_STORE_IDX) break;
                                    if (mi->dst == sv) {
                                        if (mi->op == P0_LOAD_IDX && (mi->aux == 8 || mi->aux == -8)) {
                                            bool clob = false;
                                            for (int q = m + 1; q < loop.hdr; q++) {
                                                if (!fn->insts[q].dead && fn->insts[q].dst >= 0 &&
                                                    (fn->insts[q].dst == mi->src0 || fn->insts[q].dst == mi->src1)) {
                                                    clob = true; break;
                                                }
                                            }
                                            if (!clob) fuse_ld = m;
                                        }
                                        break;
                                    }
                                }
                            }
                            if (fuse_ld >= 0) {
                                /* Keep the scalar load: the scalar tail or remainder copies of the body
                                 * may still read sv. DCE drops it when nothing does. */
                                AV64_PUSH(p0_at_src_of(p0_make_inst(P0_VI64_BROADCAST_IDX, sp,
                                                                    fn->insts[fuse_ld].src0,
                                                                    fn->insts[fuse_ld].src1,
                                                                    fn->insts[fuse_ld].imm, 0), bi));
                            } else {
                                AV64_PUSH(p0_at_src_of(p0_make_inst(P0_VI64_SPLAT, sp, sv, -1, 0, 0), bi));
                            }
                        }
                    }
                } else if (bi->op == P0_STORE_IDX && bi->src2 >= 0 && !in_loop_def[bi->src2] && splat_v[bi->src2] < 0) {
                    int32_t sp = p0_new_vreg(fn, false);
                    splat_v[bi->src2] = sp;
                    AV64_PUSH(p0_at_src_of(p0_make_inst(P0_VI64_SPLAT, sp, bi->src2, -1, 0, 0), bi));
                } else if (((bi->op == P0_ADD_IMM || bi->op == P0_SUB_IMM || bi->op == P0_MUL_IMM) && vec_vreg[bi->src0]) ||
                           (bi->op == P0_SELECT_CMP_IMM && vec_vreg[bi->src0]) ||
                           (bi->op == P0_CONST && bi->dst >= 0 && is_const_v[bi->dst])) {
                    bool have = false;
                    for (int m = 0; m < nimm; m++) if (imm_vals[m] == bi->imm) have = true;
                    if (!have && nimm < 40) {
                        int32_t cv = p0_new_vreg(fn, false);
                        int32_t sp = p0_new_vreg(fn, false);
                        AV64_PUSH(p0_at_src_of(p0_make_inst(P0_CONST, cv, -1, -1, bi->imm, 0), bi));
                        AV64_PUSH(p0_at_src_of(p0_make_inst(P0_VI64_SPLAT, sp, cv, -1, 0, 0), bi));
                        imm_vals[nimm] = bi->imm; imm_splats[nimm] = sp; nimm++;
                    }
                }
            }

            /* Emit 4-wide AVX2 i64 main loop (or 4x straight-line full unroll for exact 16-element loops) */
            if (!full_unroll4) {
                if (exact_mul4) {
                    AV64_PUSH(fn->insts[loop.hdr]);
                    AV64_PUSH(cond);
                } else if (cond.op == P0_CBR_CMP_IMM) {
                    int64_t eff = cond.imm;
                    if (min_bchk < eff) eff = min_bchk;
                    AV64_PUSH(p0_at_src_of(p0_make_inst(P0_LABEL, -1, -1, -1, 0, vec_lbl), &cond));
                    AV64_PUSH(p0_at_src_of(p0_make_inst(P0_CBR_CMP_IMM, -1, loop.iv, -1, eff - 3,
                                                        p0_cbr_aux(P0_CC_GE, tail_lbl)), &cond));
                } else {
                    AV64_PUSH(p0_at_src_of(p0_make_inst(P0_LABEL, -1, -1, -1, 0, vec_lbl), &cond));
                    AV64_PUSH(p0_at_src_of(p0_make_inst(P0_CBR_CMP, -1, loop.iv, lim_m3, 0,
                                                        p0_cbr_aux(P0_CC_GE, tail_lbl)), &cond));
                }
            }

            int n_unroll = full_unroll4 ? full_vec_iters : loop_unroll;
            for (int u = 0; u < n_unroll; u++) {
                for (int v = 0; v < old_nv; v++) vmap[v] = v;
                int64_t disp_add = full_unroll4 ? (init_v + (int64_t)u * 4) * 8 : (int64_t)u * 32;
                for (int k = loop.cond + 1; k < loop.back; k++) {
                    P0Inst bi = fn->insts[k];
                    if (bi.dead || k == last_live || bi.op == P0_BOUNDS_CHK) continue;
                    int32_t orig_dst = bi.dst;
                    if (orig_dst >= 0 && is_idx_add[orig_dst]) {
                        if (full_unroll4) continue;
                        if (bi.op == P0_MOV) {
                            vmap[orig_dst] = vmap[bi.src0];
                            continue;
                        }
                        int32_t fresh = p0_new_vreg(fn, false);
                        vmap[orig_dst] = fresh;
                        bi.dst = fresh;
                        AV64_PUSH(bi);
                        continue;
                    }
                    if (bi.op == P0_CONST && orig_dst >= 0 && is_const_v[orig_dst]) {
                        int32_t sp = -1;
                        for (int m = 0; m < nimm; m++) if (imm_vals[m] == bi.imm) { sp = imm_splats[m]; break; }
                        vmap[orig_dst] = sp;
                        continue;
                    }
                    int32_t s0 = (bi.src0 >= 0 && bi.src0 < old_nv) ? (splat_v[bi.src0] >= 0 ? splat_v[bi.src0] : vmap[bi.src0]) : -1;
                    int32_t s1 = (bi.src1 >= 0 && bi.src1 < old_nv) ? (splat_v[bi.src1] >= 0 ? splat_v[bi.src1] : vmap[bi.src1]) : -1;
                    int32_t s2 = (bi.src2 >= 0 && bi.src2 < old_nv) ? (splat_v[bi.src2] >= 0 ? splat_v[bi.src2] : vmap[bi.src2]) : -1;
                    if (bi.op == P0_MOV && orig_dst >= 0 && orig_dst < old_nv) {
                        vmap[orig_dst] = s0;
                        continue;
                    }
                    int32_t dst = orig_dst;
                    if (orig_dst >= 0 && orig_dst < old_nv) {
                        dst = p0_new_vreg(fn, false);
                        vmap[orig_dst] = dst;
                    }
                    if (bi.op == P0_LOAD_IDX) {
                        bi.op = P0_VI64_LOAD_IDX; bi.dst = dst; bi.src0 = bi.src0;
                        if (full_unroll4) {
                            bi.src1 = (bi.src1 == loop.iv) ? -1 : idx_inv[bi.src1];
                            bi.imm += disp_add;
                        } else {
                            bi.src1 = vmap[bi.src1];
                            bi.imm += disp_add;
                        }
                    } else if (bi.op == P0_STORE_IDX) {
                        bi.op = P0_VI64_STORE_IDX; bi.src0 = bi.src0; bi.src2 = s2;
                        if (full_unroll4) {
                            bi.src1 = (bi.src1 == loop.iv) ? -1 : idx_inv[bi.src1];
                            bi.imm += disp_add;
                        } else {
                            bi.src1 = vmap[bi.src1];
                            bi.imm += disp_add;
                        }
                    } else if (bi.op == P0_ADD) {
                        bi.op = P0_VI64_ADD; bi.dst = dst; bi.src0 = s0; bi.src1 = s1;
                    } else if (bi.op == P0_SUB) {
                        bi.op = P0_VI64_SUB; bi.dst = dst; bi.src0 = s0; bi.src1 = s1;
                    } else if (bi.op == P0_MUL) {
                        int32_t hi0 = p0_new_vreg(fn, false);
                        int32_t hi1 = p0_new_vreg(fn, false);
                        int32_t m1  = p0_new_vreg(fn, false);
                        int32_t m2  = p0_new_vreg(fn, false);
                        int32_t m3  = p0_new_vreg(fn, false);
                        int32_t m4  = p0_new_vreg(fn, false);
                        int32_t lo  = p0_new_vreg(fn, false);
                        AV64_PUSH(p0_at_src_of(p0_make_inst(P0_VI64_LSHR_IMM, hi0, s0, -1, 32, 0), &bi));
                        AV64_PUSH(p0_at_src_of(p0_make_inst(P0_VI64_LSHR_IMM, hi1, s1, -1, 32, 0), &bi));
                        AV64_PUSH(p0_at_src_of(p0_make_inst(P0_VI64_PMULUDQ, m1, s0, hi1, 0, 0), &bi));
                        AV64_PUSH(p0_at_src_of(p0_make_inst(P0_VI64_PMULUDQ, m2, hi0, s1, 0, 0), &bi));
                        AV64_PUSH(p0_at_src_of(p0_make_inst(P0_VI64_ADD, m3, m1, m2, 0, 0), &bi));
                        AV64_PUSH(p0_at_src_of(p0_make_inst(P0_VI64_SHL_IMM, m4, m3, -1, 32, 0), &bi));
                        AV64_PUSH(p0_at_src_of(p0_make_inst(P0_VI64_PMULUDQ, lo, s0, s1, 0, 0), &bi));
                        bi = p0_at_src_of(p0_make_inst(P0_VI64_ADD, dst, lo, m4, 0, 0), &bi);
                    } else if (bi.op == P0_AND) {
                        bi.op = P0_VI64_AND; bi.dst = dst; bi.src0 = s0; bi.src1 = s1;
                    } else if (bi.op == P0_OR) {
                        bi.op = P0_VI64_OR; bi.dst = dst; bi.src0 = s0; bi.src1 = s1;
                    } else if (bi.op == P0_XOR) {
                        bi.op = P0_VI64_XOR; bi.dst = dst; bi.src0 = s0; bi.src1 = s1;
                    } else if (bi.op == P0_ASHR_IMM) {
                        bi.op = P0_VI64_ASHR_IMM; bi.dst = dst; bi.src0 = s0;
                    } else if (bi.op == P0_ADD_IMM || bi.op == P0_SUB_IMM || bi.op == P0_MUL_IMM) {
                        int32_t sp = -1;
                        for (int m = 0; m < nimm; m++) if (imm_vals[m] == bi.imm) { sp = imm_splats[m]; break; }
                        if (bi.op == P0_MUL_IMM && bi.imm >= 0 && bi.imm <= 0xFFFFFFFFLL) {
                            int32_t hi0 = p0_new_vreg(fn, false);
                            int32_t m1  = p0_new_vreg(fn, false);
                            int32_t m2  = p0_new_vreg(fn, false);
                            int32_t lo  = p0_new_vreg(fn, false);
                            AV64_PUSH(p0_at_src_of(p0_make_inst(P0_VI64_LSHR_IMM, hi0, s0, -1, 32, 0), &bi));
                            AV64_PUSH(p0_at_src_of(p0_make_inst(P0_VI64_PMULUDQ, m1, hi0, sp, 0, 0), &bi));
                            AV64_PUSH(p0_at_src_of(p0_make_inst(P0_VI64_SHL_IMM, m2, m1, -1, 32, 0), &bi));
                            AV64_PUSH(p0_at_src_of(p0_make_inst(P0_VI64_PMULUDQ, lo, s0, sp, 0, 0), &bi));
                            bi = p0_at_src_of(p0_make_inst(P0_VI64_ADD, dst, lo, m2, 0, 0), &bi);
                        } else {
                            bi.op = (bi.op == P0_ADD_IMM) ? P0_VI64_ADD : (bi.op == P0_SUB_IMM) ? P0_VI64_SUB : P0_VI64_MUL;
                            bi.dst = dst; bi.src0 = s0; bi.src1 = sp; bi.imm = 0;
                        }
                    } else if (bi.op == P0_SELECT_CMP_IMM) {
                        int32_t sp = -1;
                        for (int m = 0; m < nimm; m++) if (imm_vals[m] == bi.imm) { sp = imm_splats[m]; break; }
                        int32_t mask_v = p0_new_vreg(fn, false);
                        AV64_PUSH(p0_at_src_of(p0_make_inst(P0_VI64_CMPGT, mask_v, s0, sp, 0, 0), &bi));
                        P0Inst bl = p0_make_inst(P0_VI64_BLENDV, dst, mask_v, s1, 0, 0);
                        bl.src2 = s2;
                        bi = p0_at_src_of(bl, &bi);
                    }
                    AV64_PUSH(bi);
                }
            }

            int new_after_tail;
            if (full_unroll4) {
                /* Emit straight-line scalar remainder iterations when trip % 4 != 0 */
                for (int r = 0; r < full_rem_iters; r++) {
                    int64_t r_iv = init_v + (int64_t)full_vec_iters * 4 + r;
                    int64_t r_disp = r_iv * 8;
                    for (int v = 0; v < old_nv; v++) vmap[v] = v;
                    for (int k = loop.cond + 1; k < loop.back; k++) {
                        P0Inst bi = fn->insts[k];
                        if (bi.dead || k == last_live || bi.op == P0_BOUNDS_CHK) continue;
                        int32_t orig_dst = bi.dst;
                        if (orig_dst >= 0 && is_idx_add[orig_dst]) continue;
                        if (bi.src0 >= 0 && bi.src0 < old_nv) bi.src0 = vmap[bi.src0];
                        if (bi.src1 >= 0 && bi.src1 < old_nv) bi.src1 = vmap[bi.src1];
                        if (bi.src2 >= 0 && bi.src2 < old_nv) bi.src2 = vmap[bi.src2];
                        if (orig_dst >= 0 && orig_dst < old_nv) {
                            int32_t fresh = p0_new_vreg(fn, false);
                            vmap[orig_dst] = fresh;
                            bi.dst = fresh;
                        }
                        if (bi.op == P0_LOAD_IDX) {
                            if (fn->insts[k].src1 == loop.iv) {
                                bi.op = P0_LOAD64; bi.src1 = -1; bi.imm += r_disp; bi.aux = 0;
                            } else {
                                bi.src1 = idx_inv[fn->insts[k].src1]; bi.imm += r_disp;
                            }
                        } else if (bi.op == P0_STORE_IDX) {
                            if (fn->insts[k].src1 == loop.iv) {
                                bi.op = P0_STORE64; bi.src1 = bi.src2; bi.src2 = -1; bi.imm += r_disp; bi.aux = 0;
                            } else {
                                bi.src1 = idx_inv[fn->insts[k].src1]; bi.imm += r_disp;
                            }
                        }
                        AV64_PUSH(bi);
                    }
                }
                /* The straight-line copy leaves iv where the loop would have: at the limit. */
                AV64_PUSH(p0_at_src_of(p0_make_inst(P0_CONST, loop.iv, -1, -1, cond.imm, 0), &fn->insts[last_live]));
                if (exact_mul4) {
                    if (!p0_out_ensure(&out, &out_cap, oc + 2)) goto av64_oom;
                    p0_emit_branch_to_loop_exit(fn, loop.back, p0_cbr_label(cond.aux), out, &oc);
                } else {
                    /* The original loop stays behind for the alias guard; it exits on its own. */
                    AV64_PUSH(p0_at_src_of(p0_make_inst(P0_BR, -1, -1, -1, 0, p0_cbr_label(cond.aux)),
                                           &fn->insts[loop.back]));
                    for (int j = loop.hdr; j <= loop.back; j++) AV64_PUSH(fn->insts[j]);
                }
                new_after_tail = oc;
                for (int j = loop.back + 1; j < fn->inst_count; j++) AV64_PUSH(fn->insts[j]);
            } else {
                AV64_PUSH(p0_at_src_of(p0_make_inst(P0_ADD_IMM, loop.iv, loop.iv, -1, 4 * loop_unroll, 0), &fn->insts[last_live]));
                AV64_PUSH(p0_at_src_of(p0_make_inst(P0_BR, -1, -1, -1, 0, vec_lbl), &fn->insts[loop.back]));
                new_after_tail = exact_mul4 ? oc : oc + (loop.back - loop.hdr) + 1;
                int resume_from = exact_mul4 ? (loop.back + 1) : loop.hdr;
                for (int j = resume_from; j < fn->inst_count; j++) AV64_PUSH(fn->insts[j]);
            }
#undef AV64_PUSH

            free(fn->insts);
            fn->insts = out;
            fn->inst_count = oc;
            fn->inst_cap = out_cap;
            min_pos = new_after_tail;
            found = true;

            free(splat_v); free(vmap);
            free(in_loop_def); free(vec_vreg); free(is_idx_add); free(is_const_v);
            free(idx_inv); free(const_val);
            continue;

av64_oom:
            free(out); free(splat_v); free(vmap);
            free(in_loop_def); free(vec_vreg); free(is_idx_add); free(is_const_v);
            free(idx_inv); free(const_val);
            free(lbl_pos);
            return;
        }
        free(lbl_pos);
        if (!found) break;
    }
}

/* ============================================================================
 * Pass 5d: 4-Lane AVX2 i64 SLP Vectorization for 4x4 Matrix ARX Loops
 *          (e.g. BLAKE2b 4-column + 4-diagonal G() rounds on 16x i64 state)
 * ============================================================================ */

typedef struct {
    P0Op op;
    int  s0, s1;    /* >= 0: node index; < 0: -(ext_idx + 1) */
    int64_t imm;
} P0SlpOp;

typedef struct {
    int start_pos, end_pos;
    int slot[4];            /* 0..15 state word indices */
    int out_node[4];        /* node index written back to slot[0..3] */
    int32_t ext_vreg[4];    /* external scalar vregs (up to 4) */
    int ext_first_read[4];  /* instruction index of the first read of ext_vreg[e] */
    int n_ext;
    P0SlpOp ops[32];
    int n_ops;
} P0SlpBlock;

static bool p0_slp_op_supported(P0Op op, int elem_sz) {
    if (elem_sz == 8) {
        return op == P0_ADD || op == P0_SUB || op == P0_XOR || op == P0_AND || op == P0_OR ||
               op == P0_ROR64 || op == P0_ROL64 || op == P0_MOV;
    }
    return op == P0_ADD32 || op == P0_SUB32 || op == P0_XOR || op == P0_AND || op == P0_OR ||
           op == P0_ROL32 || op == P0_ROR32 || op == P0_MOV;
}

static void p0_pass_slp_4x4_i64(P0Func *fn) {
    int nv = fn->vreg_count;
    if (fn->label_count <= 0 || nv <= 0 || fn->inst_count < 40) return;

    int *lbl_pos = p0_label_positions(fn);
    P0CountedLoop loop;
    bool transformed = false;

    for (int bi_idx = 0; bi_idx < fn->inst_count && !transformed; bi_idx++) {
        if (!p0_match_counted_loop(fn, lbl_pos, bi_idx, &loop)) continue;
        const P0Inst *ci = &fn->insts[loop.cond];
        int32_t exit_lbl = p0_cbr_label(ci->aux);
        if (exit_lbl < 0 || exit_lbl >= fn->label_count) continue;
        int exit_pos = lbl_pos[exit_lbl];
        if (exit_pos != p0_next_live(fn, loop.back)) continue;

        /* Loop body must be a single basic block with no calls */
        bool straight = true;
        for (int k = loop.cond + 1; k < loop.back; k++) {
            const P0Inst *in = &fn->insts[k];
            if (in->dead) continue;
            if (in->op == P0_LABEL || in->op == P0_BR || in->op == P0_CALL || in->op == P0_RET ||
                in->op == P0_CBR_ZERO || in->op == P0_CBR_NONZERO ||
                in->op == P0_CBR_CMP || in->op == P0_CBR_CMP_IMM || in->op == P0_CBR_F32) {
                straight = false; break;
            }
        }
        if (!straight) continue;

        /* Find a P0_LEA_FRAME base_v accessed ONLY via LOAD64/STORE64 (elem_sz=8, 0..120)
         * or LOAD32/STORE32 (elem_sz=4, 0..60) */
        int32_t base_v = -1;
        int elem_sz = 0;
        int store_cnt = 0;
        for (int k = loop.cond + 1; k < loop.back; k++) {
            const P0Inst *in = &fn->insts[k];
            if (in->dead) continue;
            if ((in->op == P0_STORE64 || in->op == P0_STORE32) && in->src0 >= 0 &&
                p0_vreg_is_op_before(fn, loop.hdr, in->src0, P0_LEA_FRAME)) {
                int esz = (in->op == P0_STORE64) ? 8 : 4;
                if (in->imm >= 0 && in->imm <= 15 * esz && (in->imm & (esz - 1)) == 0) {
                    if (base_v < 0) { base_v = in->src0; elem_sz = esz; }
                    if (in->src0 == base_v && esz == elem_sz) store_cnt++;
                }
            }
        }
        if (base_v < 0 || store_cnt < 16 || (store_cnt % 16) != 0) continue;

        P0Op ld_op = (elem_sz == 8) ? P0_LOAD64 : P0_LOAD32;
        P0Op st_op = (elem_sz == 8) ? P0_STORE64 : P0_STORE32;
        int max_off = 15 * elem_sz;

        /* Verify base_v is unmodified in the loop and ONLY used as src0 of ld_op/st_op in 0..max_off */
        bool base_ok = true;
        for (int k = loop.cond + 1; k < loop.back; k++) {
            const P0Inst *in = &fn->insts[k];
            if (in->dead) continue;
            if (in->dst == base_v || in->src1 == base_v || in->src2 == base_v) { base_ok = false; break; }
            if (in->src0 == base_v) {
                if ((in->op != ld_op && in->op != st_op) ||
                    in->imm < 0 || in->imm > max_off || (in->imm & (elem_sz - 1)) != 0 ||
                    (in->op == P0_LOAD32 && in->aux != 0)) {
                    base_ok = false; break;
                }
            }
        }
        if (!base_ok) continue;

        int n_blocks = store_cnt / 4;
        if (n_blocks > 16 || (n_blocks % 4) != 0) continue;

        /* Partition [loop.cond+1, loop.back-1] into n_blocks 4-store ARX blocks */
        P0SlpBlock blks[16];
        bool *in_slp = (bool *)calloc((size_t)fn->inst_count, sizeof(bool));
        int *vreg_node = (int *)malloc((size_t)nv * sizeof(int));
        bool parse_ok = true;
        int cur = loop.cond + 1;

        for (int b = 0; b < n_blocks && parse_ok; b++) {
            memset(&blks[b], 0, sizeof(P0SlpBlock));
            for (int v = 0; v < nv; v++) vreg_node[v] = -9999;

            /* Find the 4th st_op(base_v) starting from cur */
            int st_seen = 0, st_end = -1;
            for (int k = cur; k < loop.back; k++) {
                const P0Inst *in = &fn->insts[k];
                if (!in->dead && in->op == st_op && in->src0 == base_v) {
                    if (++st_seen == 4) { st_end = k; break; }
                }
            }
            if (st_end < 0) { parse_ok = false; break; }

            blks[b].start_pos = cur;
            blks[b].end_pos = st_end;
            int ld_cnt = 0, st_cnt = 0;
            unsigned slot_stored = 0; /* bit p: slot[p] already stored in this block */
            int next_node = 4; /* 0..3 are the 4 loaded state words */

            for (int k = cur; k <= st_end && parse_ok; k++) {
                const P0Inst *in = &fn->insts[k];
                if (in->dead) continue;
                if (in->op == ld_op && in->src0 == base_v) {
                    if (ld_cnt >= 4 || in->dst < 0) { parse_ok = false; break; }
                    int sl = (int)(in->imm / elem_sz);
                    for (int p = 0; p < ld_cnt; p++) if (blks[b].slot[p] == sl) { parse_ok = false; break; }
                    if (!parse_ok) break;
                    blks[b].slot[ld_cnt] = sl;
                    vreg_node[in->dst] = ld_cnt;
                    in_slp[k] = true;
                    ld_cnt++;
                } else if (in->op == st_op && in->src0 == base_v) {
                    if (ld_cnt != 4 || st_cnt >= 4 || in->src1 < 0 || vreg_node[in->src1] < 0) {
                        parse_ok = false; break;
                    }
                    int sl = (int)(in->imm / elem_sz);
                    int match = -1;
                    for (int p = 0; p < 4; p++) if (blks[b].slot[p] == sl) { match = p; break; }
                    /* Each loaded slot must be stored exactly once: a repeated slot would leave
                     * another slot's out_node unset, writing back a wrong value. */
                    if (match < 0 || (slot_stored & (1u << match))) { parse_ok = false; break; }
                    slot_stored |= 1u << match;
                    blks[b].out_node[match] = vreg_node[in->src1];
                    in_slp[k] = true;
                    st_cnt++;
                } else {
                    bool uses_cone = (in->src0 >= 0 && vreg_node[in->src0] >= 0) ||
                                     (in->src1 >= 0 && vreg_node[in->src1] >= 0) ||
                                     (in->src2 >= 0 && vreg_node[in->src2] >= 0);
                    if (uses_cone) {
                        if (!p0_slp_op_supported(in->op, elem_sz) || in->dst < 0 || blks[b].n_ops >= 32) {
                            parse_ok = false; break;
                        }
                        if (in->op == P0_MOV) {
                            vreg_node[in->dst] = vreg_node[in->src0];
                            in_slp[k] = true;
                            continue;
                        }
                        int ref[2] = { -9999, -9999 };
                        int32_t srcs[2] = { in->src0, in->src1 };
                        bool is_rotate = (in->op == P0_ROR64 || in->op == P0_ROL64 ||
                                          in->op == P0_ROR32 || in->op == P0_ROL32);
                        /* Only constant rotate amounts (imm) are vectorized; a variable amount is in src1. */
                        if (is_rotate && in->src1 >= 0) { parse_ok = false; break; }
                        int nsrc = is_rotate ? 1 : 2;
                        for (int s = 0; s < nsrc; s++) {
                            int32_t sv = srcs[s];
                            if (sv < 0) { parse_ok = false; break; }
                            if (vreg_node[sv] >= 0) {
                                ref[s] = vreg_node[sv];
                            } else {
                                if (elem_sz != 8) { parse_ok = false; break; }
                                int eidx = -1;
                                for (int e = 0; e < blks[b].n_ext; e++)
                                    if (blks[b].ext_vreg[e] == sv) { eidx = e; break; }
                                if (eidx < 0) {
                                    if (blks[b].n_ext >= 4) { parse_ok = false; break; }
                                    eidx = blks[b].n_ext++;
                                    blks[b].ext_vreg[eidx] = sv;
                                    blks[b].ext_first_read[eidx] = k;
                                }
                                ref[s] = -(eidx + 1);
                            }
                        }
                        if (!parse_ok) break;
                        P0SlpOp *op = &blks[b].ops[blks[b].n_ops++];
                        op->op = in->op; op->s0 = ref[0]; op->s1 = ref[1]; op->imm = in->imm;
                        vreg_node[in->dst] = next_node++;
                        in_slp[k] = true;
                    } else if (in->dst >= 0) {
                        if (vreg_node[in->dst] >= 0) vreg_node[in->dst] = -9999;
                    }
                }
            }
            if (ld_cnt != 4 || st_cnt != 4) { parse_ok = false; break; }

            /* Verify no in-block vreg is read outside [cur, st_end] */
            for (int k = 0; k < fn->inst_count && parse_ok; k++) {
                if (k >= cur && k <= st_end) continue;
                const P0Inst *oi = &fn->insts[k];
                if (oi->dead) continue;
                if ((oi->src0 >= 0 && vreg_node[oi->src0] >= 0) ||
                    (oi->src1 >= 0 && vreg_node[oi->src1] >= 0) ||
                    (oi->src2 >= 0 && vreg_node[oi->src2] >= 0)) {
                    parse_ok = false; break;
                }
                if (oi->op == P0_CALL) {
                    for (int a = 0; a < (int)oi->imm && a < P0_MAX_CALL_ARGS; a++)
                        if (oi->call_args[a] >= 0 && vreg_node[oi->call_args[a]] >= 0) { parse_ok = false; break; }
                }
            }
            cur = st_end + 1;
        }
        free(vreg_node);

        /* Verify every group of 4 blocks is an isomorphic column or diagonal 4x4 ARX group */
        bool is_diag[4] = { false, false, false, false };
        int n_groups = n_blocks / 4;
        for (int g = 0; g < n_groups && parse_ok; g++) {
            const P0SlpBlock *b0 = &blks[g * 4];
            bool col_ok = true, diag_ok = true;
            for (int L = 0; L < 4; L++) {
                const P0SlpBlock *bL = &blks[g * 4 + L];
                if (bL->slot[0] != L || bL->slot[1] != 4 + L || bL->slot[2] != 8 + L || bL->slot[3] != 12 + L)
                    col_ok = false;
                if (bL->slot[0] != L || bL->slot[1] != 4 + ((L + 1) & 3) ||
                    bL->slot[2] != 8 + ((L + 2) & 3) || bL->slot[3] != 12 + ((L + 3) & 3))
                    diag_ok = false;
                if (bL->n_ops != b0->n_ops || bL->n_ext != b0->n_ext) { parse_ok = false; break; }
                for (int p = 0; p < 4; p++) if (bL->out_node[p] != b0->out_node[p]) { parse_ok = false; break; }
                for (int o = 0; o < b0->n_ops && parse_ok; o++) {
                    if (bL->ops[o].op != b0->ops[o].op || bL->ops[o].s0 != b0->ops[o].s0 ||
                        bL->ops[o].s1 != b0->ops[o].s1 || bL->ops[o].imm != b0->ops[o].imm) {
                        parse_ok = false; break;
                    }
                }
            }
            if (!col_ok && !diag_ok) { parse_ok = false; break; }
            is_diag[g] = diag_ok;
            /* The group's side insts are all emitted before its lanes' external inputs are packed,
             * so a side inst that reassigns lane L's external input after lane L first reads it
             * would be hoisted ahead of that read. Defs before the read are fine. */
            int g_end   = blks[g * 4 + 3].end_pos;
            for (int L = 0; L < 4 && parse_ok; L++) {
                const P0SlpBlock *bL = &blks[g * 4 + L];
                for (int e = 0; e < bL->n_ext && parse_ok; e++) {
                    int32_t ev = bL->ext_vreg[e];
                    for (int k = bL->ext_first_read[e] + 1; k <= g_end; k++) {
                        if (!fn->insts[k].dead && !in_slp[k] && fn->insts[k].dst == ev) {
                            parse_ok = false; break;
                        }
                    }
                }
            }
        }

        if (!parse_ok) { free(in_slp); continue; }

        /* Emit 4-lane AVX2 SROA + SLP vectorized loop! */
        int32_t r[4];
        for (int row = 0; row < 4; row++) r[row] = p0_new_vreg(fn, true);

        P0Inst *out = (P0Inst *)malloc((size_t)(fn->inst_count + 256) * sizeof(P0Inst));
        int oc = 0;
        const P0Inst *ref_in = &fn->insts[loop.cond];

        /* 1. Before loop.hdr: load 4 rows of base_v into r[0..3] + hoist byte-rotate shuffle masks */
        for (int j = 0; j < loop.hdr; j++) out[oc++] = fn->insts[j];
        int64_t row_bytes = (elem_sz == 8) ? 32 : 16;
        P0Op vld_op   = (elem_sz == 8) ? P0_VI64_LOAD_IDX : P0_VU32_LOAD;
        P0Op vst_op   = (elem_sz == 8) ? P0_VI64_STORE_IDX : P0_VU32_STORE;
        P0Op vperm_op = (elem_sz == 8) ? P0_VI64_PERMQ : P0_VU32_SHUFD;
        P0Op vpshufb  = (elem_sz == 8) ? P0_VI64_PSHUFB : P0_VU32_PSHUFB;
        for (int row = 0; row < 4; row++) {
            out[oc++] = p0_at_src_of(p0_make_inst(vld_op, r[row], base_v, -1, (int64_t)row * row_bytes, 0), ref_in);
        }
        bool need_m1 = false, need_m2 = false;
        for (int g = 0; g < n_groups; g++) {
            const P0SlpBlock *bg = &blks[g * 4];
            for (int o = 0; o < bg->n_ops; o++) {
                if (elem_sz == 8) {
                    int sh = -1;
                    if (bg->ops[o].op == P0_ROR64) sh = (int)(bg->ops[o].imm & 63);
                    else if (bg->ops[o].op == P0_ROL64) sh = (int)((64 - (bg->ops[o].imm & 63)) & 63);
                    if (sh == 16) need_m1 = true;
                    if (sh == 24) need_m2 = true;
                } else {
                    int sh = -1;
                    if (bg->ops[o].op == P0_ROL32) sh = (int)(bg->ops[o].imm & 31);
                    else if (bg->ops[o].op == P0_ROR32) sh = (int)((32 - (bg->ops[o].imm & 31)) & 31);
                    if (sh == 16) need_m1 = true;
                    if (sh == 8)  need_m2 = true;
                }
            }
        }
        int32_t m1_v = -1, m2_v = -1;
        if (need_m1) {
            m1_v = p0_new_vreg(fn, false);
            out[oc++] = p0_at_src_of(p0_make_inst(elem_sz == 8 ? P0_VI64_ROR_MASK : P0_VU32_ROL_MASK,
                                                  m1_v, -1, -1, 16, 0), ref_in);
        }
        if (need_m2) {
            m2_v = p0_new_vreg(fn, false);
            out[oc++] = p0_at_src_of(p0_make_inst(elem_sz == 8 ? P0_VI64_ROR_MASK : P0_VU32_ROL_MASK,
                                                  m2_v, -1, -1, elem_sz == 8 ? 24 : 8, 0), ref_in);
        }
        for (int j = loop.hdr; j <= loop.cond; j++) out[oc++] = fn->insts[j];

        /* 2. Inside loop body: emit side insts + 4-lane AVX2 groups (interleave L=0,1 pack before L=2,3 to halve GP pressure) */
        int pos = loop.cond + 1;
        for (int g = 0; g < n_groups; g++) {
            int g_start = blks[g * 4].start_pos;
            int g_mid   = blks[g * 4 + 1].end_pos;
            int g_end   = blks[g * 4 + 3].end_pos;
            while (pos < g_start) out[oc++] = fn->insts[pos++];

            const P0SlpBlock *b0 = &blks[g * 4];
            /* Check if L=0,1 ext_vregs are all ready by g_mid (not defined in [g_mid+1, g_end]) */
            bool can_interleave = true;
            for (int L = 0; L < 2 && can_interleave; L++) {
                for (int e = 0; e < b0->n_ext; e++) {
                    int32_t ev = blks[g * 4 + L].ext_vreg[e];
                    for (int k = g_mid + 1; k <= g_end; k++) {
                        if (!fn->insts[k].dead && !in_slp[k] && fn->insts[k].dst == ev) {
                            can_interleave = false; break;
                        }
                    }
                }
            }

            int32_t ext_vec[4];
            if (can_interleave) {
                for (int k = g_start; k <= g_mid; k++) {
                    if (!in_slp[k]) out[oc++] = fn->insts[k];
                }
                int32_t lo_v[4];
                for (int e = 0; e < b0->n_ext; e++) {
                    lo_v[e] = p0_new_vreg(fn, false);
                    out[oc++] = p0_at_src_of(p0_make_inst(P0_VI64_PACK2, lo_v[e], blks[g*4+0].ext_vreg[e], blks[g*4+1].ext_vreg[e], 0, 0), ref_in);
                }
                for (int k = g_mid + 1; k <= g_end; k++) {
                    if (!in_slp[k]) out[oc++] = fn->insts[k];
                }
                for (int e = 0; e < b0->n_ext; e++) {
                    int32_t hi = p0_new_vreg(fn, false);
                    int32_t vv = p0_new_vreg(fn, false);
                    out[oc++] = p0_at_src_of(p0_make_inst(P0_VI64_PACK2, hi, blks[g*4+2].ext_vreg[e], blks[g*4+3].ext_vreg[e], 0, 0), ref_in);
                    out[oc++] = p0_at_src_of(p0_make_inst(P0_VI64_COMBINE2, vv, lo_v[e], hi, 0, 0), ref_in);
                    ext_vec[e] = vv;
                }
            } else {
                for (int k = g_start; k <= g_end; k++) {
                    if (!in_slp[k]) out[oc++] = fn->insts[k];
                }
                for (int e = 0; e < b0->n_ext; e++) {
                    int32_t lo = p0_new_vreg(fn, false);
                    int32_t hi = p0_new_vreg(fn, false);
                    int32_t vv = p0_new_vreg(fn, false);
                    out[oc++] = p0_at_src_of(p0_make_inst(P0_VI64_PACK2, lo, blks[g*4+0].ext_vreg[e], blks[g*4+1].ext_vreg[e], 0, 0), ref_in);
                    out[oc++] = p0_at_src_of(p0_make_inst(P0_VI64_PACK2, hi, blks[g*4+2].ext_vreg[e], blks[g*4+3].ext_vreg[e], 0, 0), ref_in);
                    out[oc++] = p0_at_src_of(p0_make_inst(P0_VI64_COMBINE2, vv, lo, hi, 0, 0), ref_in);
                    ext_vec[e] = vv;
                }
            }
            pos = g_end + 1;

            int32_t vnode[40];
            vnode[0] = r[0];
            if (is_diag[g]) {
                vnode[1] = p0_new_vreg(fn, false);
                vnode[2] = p0_new_vreg(fn, false);
                vnode[3] = p0_new_vreg(fn, false);
                out[oc++] = p0_at_src_of(p0_make_inst(vperm_op, vnode[1], r[1], -1, 0x39, 0), ref_in);
                out[oc++] = p0_at_src_of(p0_make_inst(vperm_op, vnode[2], r[2], -1, 0x4E, 0), ref_in);
                out[oc++] = p0_at_src_of(p0_make_inst(vperm_op, vnode[3], r[3], -1, 0x93, 0), ref_in);
            } else {
                vnode[1] = r[1]; vnode[2] = r[2]; vnode[3] = r[3];
            }

            for (int o = 0; o < b0->n_ops; o++) {
                const P0SlpOp *op = &b0->ops[o];
                /* Reassociate (older + newer) + ext -> (older + ext) + newer to shorten critical latency path */
                if (elem_sz == 8 && op->op == P0_ADD && op->s0 >= 0 && op->s1 >= 0 && o + 1 < b0->n_ops) {
                    const P0SlpOp *nx = &b0->ops[o + 1];
                    int cur_id = 4 + o;
                    int ext_id = -9999;
                    if (nx->op == P0_ADD && nx->s0 == cur_id && nx->s1 < 0 && nx->s1 > -9999) ext_id = nx->s1;
                    else if (nx->op == P0_ADD && nx->s1 == cur_id && nx->s0 < 0 && nx->s0 > -9999) ext_id = nx->s0;
                    if (ext_id > -9999) {
                        bool only_nx = true;
                        for (int p = 0; p < 4; p++) if (b0->out_node[p] == cur_id) only_nx = false;
                        for (int q = o + 2; q < b0->n_ops; q++)
                            if (b0->ops[q].s0 == cur_id || b0->ops[q].s1 == cur_id) only_nx = false;
                        if (only_nx) {
                            int older = (op->s0 < op->s1) ? op->s0 : op->s1;
                            int newer = (op->s0 < op->s1) ? op->s1 : op->s0;
                            int32_t t0 = p0_new_vreg(fn, false);
                            int32_t d1 = p0_new_vreg(fn, false);
                            vnode[cur_id] = t0;
                            vnode[cur_id + 1] = d1;
                            out[oc++] = p0_at_src_of(p0_make_inst(P0_VI64_ADD, t0, vnode[older], ext_vec[-(ext_id + 1)], 0, 0), ref_in);
                            out[oc++] = p0_at_src_of(p0_make_inst(P0_VI64_ADD, d1, t0, vnode[newer], 0, 0), ref_in);
                            o++;
                            continue;
                        }
                    }
                }
                int32_t s0 = (op->s0 >= 0) ? vnode[op->s0] : ext_vec[-(op->s0 + 1)];
                int32_t s1 = (op->s1 >= 0) ? vnode[op->s1] : (op->s1 > -9999 ? ext_vec[-(op->s1 + 1)] : -1);
                int32_t dst = p0_new_vreg(fn, false);
                vnode[4 + o] = dst;
                if (elem_sz == 8) {
                    if (op->op == P0_ADD)
                        out[oc++] = p0_at_src_of(p0_make_inst(P0_VI64_ADD, dst, s0, s1, 0, 0), ref_in);
                    else if (op->op == P0_SUB)
                        out[oc++] = p0_at_src_of(p0_make_inst(P0_VI64_SUB, dst, s0, s1, 0, 0), ref_in);
                    else if (op->op == P0_XOR)
                        out[oc++] = p0_at_src_of(p0_make_inst(P0_VI64_XOR, dst, s0, s1, 0, 0), ref_in);
                    else if (op->op == P0_AND)
                        out[oc++] = p0_at_src_of(p0_make_inst(P0_VI64_AND, dst, s0, s1, 0, 0), ref_in);
                    else if (op->op == P0_OR)
                        out[oc++] = p0_at_src_of(p0_make_inst(P0_VI64_OR, dst, s0, s1, 0, 0), ref_in);
                    else if (op->op == P0_ROR64 || op->op == P0_ROL64) {
                        int sh = (op->op == P0_ROR64) ? (int)(op->imm & 63) : (int)((64 - (op->imm & 63)) & 63);
                        if (sh == 16 && m1_v >= 0)
                            out[oc++] = p0_at_src_of(p0_make_inst(vpshufb, dst, s0, m1_v, 0, 0), ref_in);
                        else if (sh == 24 && m2_v >= 0)
                            out[oc++] = p0_at_src_of(p0_make_inst(vpshufb, dst, s0, m2_v, 0, 0), ref_in);
                        else
                            out[oc++] = p0_at_src_of(p0_make_inst(P0_VI64_ROR_IMM, dst, s0, -1, sh, 0), ref_in);
                    }
                } else {
                    if (op->op == P0_ADD32)
                        out[oc++] = p0_at_src_of(p0_make_inst(P0_VU32_ADD, dst, s0, s1, 0, 0), ref_in);
                    else if (op->op == P0_SUB32)
                        out[oc++] = p0_at_src_of(p0_make_inst(P0_VU32_SUB, dst, s0, s1, 0, 0), ref_in);
                    else if (op->op == P0_XOR)
                        out[oc++] = p0_at_src_of(p0_make_inst(P0_VU32_XOR, dst, s0, s1, 0, 0), ref_in);
                    else if (op->op == P0_AND)
                        out[oc++] = p0_at_src_of(p0_make_inst(P0_VU32_AND, dst, s0, s1, 0, 0), ref_in);
                    else if (op->op == P0_OR)
                        out[oc++] = p0_at_src_of(p0_make_inst(P0_VU32_OR, dst, s0, s1, 0, 0), ref_in);
                    else if (op->op == P0_ROL32 || op->op == P0_ROR32) {
                        int sh = (op->op == P0_ROL32) ? (int)(op->imm & 31) : (int)((32 - (op->imm & 31)) & 31);
                        if (sh == 16 && m1_v >= 0)
                            out[oc++] = p0_at_src_of(p0_make_inst(vpshufb, dst, s0, m1_v, 0, 0), ref_in);
                        else if (sh == 8 && m2_v >= 0)
                            out[oc++] = p0_at_src_of(p0_make_inst(vpshufb, dst, s0, m2_v, 0, 0), ref_in);
                        else
                            out[oc++] = p0_at_src_of(p0_make_inst(P0_VU32_ROL_IMM, dst, s0, -1, sh, 0), ref_in);
                    }
                }
            }

            /* The row write-back is a parallel copy: a row that another row's write-back still
             * reads as a loaded node (e.g. slot 0 <- old b, slot 4 <- old a) must be copied first. */
            for (int j = 0; j < 4; j++) {
                if (vnode[j] != r[j]) continue;
                bool read_by_other_row = false;
                for (int row = 0; row < 4; row++)
                    if (row != j && b0->out_node[row] == j) read_by_other_row = true;
                if (!read_by_other_row) continue;
                int32_t snapshot = p0_new_vreg(fn, false);
                out[oc++] = p0_at_src_of(p0_make_inst(P0_MOV, snapshot, r[j], -1, 0, 0), ref_in);
                vnode[j] = snapshot;
            }
            if (is_diag[g]) {
                out[oc++] = p0_at_src_of(p0_make_inst(P0_MOV, r[0], vnode[b0->out_node[0]], -1, 0, 0), ref_in);
                out[oc++] = p0_at_src_of(p0_make_inst(vperm_op, r[1], vnode[b0->out_node[1]], -1, 0x93, 0), ref_in);
                out[oc++] = p0_at_src_of(p0_make_inst(vperm_op, r[2], vnode[b0->out_node[2]], -1, 0x4E, 0), ref_in);
                out[oc++] = p0_at_src_of(p0_make_inst(vperm_op, r[3], vnode[b0->out_node[3]], -1, 0x39, 0), ref_in);
            } else {
                for (int row = 0; row < 4; row++) {
                    out[oc++] = p0_at_src_of(p0_make_inst(P0_MOV, r[row], vnode[b0->out_node[row]], -1, 0, 0), ref_in);
                }
            }
        }
        while (pos <= exit_pos) out[oc++] = fn->insts[pos++];

        /* 3. After exit_lbl: store r[0..3] back to base_v */
        for (int row = 0; row < 4; row++) {
            P0Inst st = p0_make_inst(vst_op, -1, base_v, -1, (int64_t)row * row_bytes, 0);
            st.src2 = r[row];
            out[oc++] = p0_at_src_of(st, ref_in);
        }
        for (int j = exit_pos + 1; j < fn->inst_count; j++) out[oc++] = fn->insts[j];

        free(fn->insts);
        fn->insts = out;
        fn->inst_count = oc;
        fn->inst_cap = oc + 16;
        free(in_slp);
        transformed = true;
    }
    free(lbl_pos);
}

/* ============================================================================
 * Pass 6a2: Last-Iteration Loop Peeling (split `if (iv < N - 1) { A } else { B }`
 *           inside `while (iv < N)` into straight-line `while (iv < N - 1) { A }`
 *           followed by a peeled final iteration `B`)
 * ============================================================================ */

static void p0_pass_peel_last_iter(P0Func *fn) {
    int min_pos = 0;
    for (int round = 0; round < 4; round++) {
        if (fn->label_count <= 0 || fn->inst_count > 1024) return;
        int *lbl_pos = p0_label_positions(fn);
        P0CountedLoop loop;
        bool found = false;
        int cbr_pos = -1, br_pos = -1, else_pos = -1, join_pos = -1, exit_pos = -1;

        for (int i = min_pos; i < fn->inst_count && !found; i++) {
            if (!p0_match_counted_loop(fn, lbl_pos, i, &loop)) continue;
            const P0Inst *ci = &fn->insts[loop.cond];
            if (ci->op != P0_CBR_CMP_IMM || ci->imm < 2) continue;
            int64_t N = ci->imm;
            int64_t init_v = 0;
            if (!p0_iv_init_const(fn, loop.hdr, loop.iv, &init_v) || init_v >= N - 1) continue;

            int32_t exit_lbl = p0_cbr_label(ci->aux);
            if (exit_lbl < 0 || exit_lbl >= fn->label_count) continue;
            int ep = lbl_pos[exit_lbl];
            if (ep <= loop.back) continue;
            /* Exit label must be the very next live instruction after loop.back and only jumped to by loop.cond */
            int next_after_back = p0_next_live(fn, loop.back);
            if (next_after_back != ep) continue;
            int exit_refs = 0;
            for (int j = 0; j < fn->inst_count; j++) {
                if (!fn->insts[j].dead && p0_branch_label(&fn->insts[j]) == exit_lbl) exit_refs++;
            }
            if (exit_refs != 1) continue;

            /* Find last live inst in loop body: must be iv = ADD_IMM(iv, 1) with no other writes to iv */
            int ll = -1;
            bool iv_ok = true;
            for (int k = loop.cond + 1; k < loop.back; k++) {
                if (!fn->insts[k].dead) ll = k;
            }
            if (ll < 0 || fn->insts[ll].op != P0_ADD_IMM || fn->insts[ll].dst != loop.iv ||
                fn->insts[ll].src0 != loop.iv || fn->insts[ll].imm != 1) continue;
            for (int k = loop.cond + 1; k < ll; k++) {
                if (!fn->insts[k].dead && fn->insts[k].dst == loop.iv) { iv_ok = false; break; }
            }
            if (!iv_ok) continue;

            /* Match single diamond `if (iv < N - 1) { then } else { else }` inside loop body */
            int cp = -1, bp = -1, elp = -1, jp = -1;
            int n_ctrl = 0;
            bool body_ok = true;
            for (int k = loop.cond + 1; k < ll; k++) {
                const P0Inst *bi = &fn->insts[k];
                if (bi->dead) continue;
                if (bi->op == P0_CALL || bi->op == P0_RET) { body_ok = false; break; }
                if (bi->op == P0_CBR_CMP_IMM && bi->src0 == loop.iv &&
                    p0_cbr_cc(bi->aux) == P0_CC_GE && bi->imm == N - 1 && cp < 0) {
                    cp = k;
                    int32_t el = p0_cbr_label(bi->aux);
                    if (el < 0 || el >= fn->label_count) { body_ok = false; break; }
                    elp = lbl_pos[el];
                    n_ctrl++;
                } else if (bi->op == P0_BR && cp >= 0 && bp < 0 && k < elp) {
                    bp = k;
                    int32_t jl = bi->aux;
                    if (jl < 0 || jl >= fn->label_count) { body_ok = false; break; }
                    jp = lbl_pos[jl];
                    n_ctrl++;
                } else if (bi->op == P0_LABEL) {
                    if (k != elp && k != jp) { body_ok = false; break; }
                } else if (bi->op == P0_CBR_ZERO || bi->op == P0_CBR_NONZERO ||
                           bi->op == P0_CBR_CMP || bi->op == P0_CBR_CMP_IMM || bi->op == P0_CBR_F32 || bi->op == P0_BR) {
                    body_ok = false; break;
                }
            }
            if (!body_ok || n_ctrl != 2 || cp < 0 || bp < 0 || elp <= bp || jp <= elp || jp >= ll) continue;
            if (p0_next_live(fn, bp) != elp) continue;

            /* Verify else_lbl and join_lbl are only targeted by cp and bp */
            int32_t el = fn->insts[elp].aux, jl = fn->insts[jp].aux;
            int er = 0, jr = 0;
            for (int j = 0; j < fn->inst_count; j++) {
                if (fn->insts[j].dead) continue;
                int32_t bl = p0_branch_label(&fn->insts[j]);
                if (bl == el) er++;
                if (bl == jl) jr++;
            }
            if (er != 1 || jr != 1) continue;

            found = true;
            cbr_pos = cp; br_pos = bp; else_pos = elp; join_pos = jp; exit_pos = ep;
        }
        free(lbl_pos);
        if (!found) return;

        /* Rewrite loop bound from N to N - 1 and drop the in-loop diamond (keep only the `then` path) */
        fn->insts[loop.cond].imm -= 1;

        int old_nv = fn->vreg_count;
        int32_t *vmap = (int32_t *)malloc((size_t)old_nv * sizeof(int32_t));
        for (int v = 0; v < old_nv; v++) vmap[v] = v;

        P0Inst *out = (P0Inst *)malloc((size_t)(fn->inst_count + (loop.back - loop.cond) + 16) * sizeof(P0Inst));
        int oc = 0;
        for (int i = 0; i <= exit_pos; i++) {
            P0Inst inst = fn->insts[i];
            if (i == cbr_pos || i == br_pos || (i >= else_pos && i <= join_pos)) {
                inst.dead = true;
            }
            out[oc++] = inst;
        }
        /* Emit peeled final iteration (iv == N - 1) taking the `else` path right after exit_lbl */
        for (int k = loop.cond + 1; k < loop.back; k++) {
            if (k >= cbr_pos && k <= else_pos) continue; /* skip cbr, then-branch, br, else_lbl */
            if (k == join_pos) continue;                  /* skip join_lbl */
            P0Inst bi = fn->insts[k];
            if (bi.dead) continue;
            if (bi.src0 >= 0 && bi.src0 < old_nv) bi.src0 = vmap[bi.src0];
            if (bi.src1 >= 0 && bi.src1 < old_nv) bi.src1 = vmap[bi.src1];
            if (bi.src2 >= 0 && bi.src2 < old_nv) bi.src2 = vmap[bi.src2];
            if (bi.dst >= 0 && bi.dst < old_nv && !fn->vreg_is_local[bi.dst] && bi.dst != loop.iv) {
                int32_t fresh = p0_new_vreg(fn, false);
                vmap[bi.dst] = fresh;
                bi.dst = fresh;
            }
            out[oc++] = bi;
        }
        free(vmap);
        int new_min = oc;
        for (int i = exit_pos + 1; i < fn->inst_count; i++) out[oc++] = fn->insts[i];

        free(fn->insts);
        fn->insts = out;
        fn->inst_count = oc;
        fn->inst_cap = oc + 16;
        min_pos = new_min;
    }
}

static void p0_pass_unroll4(P0Func *fn) {
    /* Unroll up to 4 simple counted loops per function (skip already-unrolled loops via min_pos) */
    int min_pos = 0;
    for (int round = 0; round < 4; round++) {
        if (fn->label_count <= 0 || fn->inst_count > 2048) return;
        int *lbl_pos = p0_label_positions(fn);
        P0CountedLoop loop;
        bool found = false;
        for (int i = min_pos; i < fn->inst_count && !found; i++) {
            found = p0_match_counted_loop(fn, lbl_pos, i, &loop) && p0_unrollable_body(fn, &loop);
        }
        free(lbl_pos);
        if (!found) return;

        int32_t tail_lbl = fn->insts[loop.hdr].aux;
        if (!p0_cbr_label_fits(tail_lbl)) return;

        /* Detect trailing iv = ADD_IMM(iv, 1) so we can unroll with IV offsets */
        int last_live = -1;
        int body_live = 0;
        for (int k = loop.cond + 1; k < loop.back; k++) {
            if (!fn->insts[k].dead) { last_live = k; body_live++; }
        }
        bool offset_unroll = (last_live >= 0 && fn->insts[last_live].op == P0_ADD_IMM &&
                              fn->insts[last_live].dst == loop.iv &&
                              fn->insts[last_live].src0 == loop.iv &&
                              fn->insts[last_live].imm == 1);

        P0Inst cond = fn->insts[loop.cond];
        int64_t init_v = 0;
        bool exact_mul4 = false;
        bool full_unroll = false;
        int unroll_n = 4;
        if (cond.op == P0_CBR_CMP_IMM && p0_iv_init_const(fn, loop.hdr, loop.iv, &init_v) &&
            cond.imm > init_v) {
            int64_t trip = cond.imm - init_v;
            /* Verify tail_lbl is jumped to ONLY by loop.back */
            int refs = 0;
            for (int i = 0; i < fn->inst_count; i++) {
                if (!fn->insts[i].dead && p0_branch_label(&fn->insts[i]) == tail_lbl) refs++;
            }
            if (refs == 1) {
                if (offset_unroll && trip >= 2 && trip <= 16 && body_live <= 18) {
                    full_unroll = true;
                    exact_mul4 = true;
                    unroll_n = (int)trip;
                } else if (trip % 4 == 0) {
                    exact_mul4 = true;
                }
            }
        }

        /* P0_CBR_CMP_IMM encodes imm as int32; ensure cond.imm - 3 fits without overflow. */
        if (!full_unroll && !exact_mul4 && cond.op == P0_CBR_CMP_IMM &&
            (cond.imm < (int64_t)INT32_MIN + 3 || cond.imm > (int64_t)INT32_MAX)) {
            min_pos = loop.back + 1;
            continue;
        }

        int32_t u4_lbl = exact_mul4 ? tail_lbl : p0_new_label(fn);
        size_t extra = (size_t)unroll_n * (size_t)(loop.back - loop.cond + 4) + 64;
        P0Inst *out = (P0Inst *)malloc(((size_t)fn->inst_count + extra) * sizeof(P0Inst));
        int oc = 0;

        for (int i = 0; i < loop.hdr; i++) out[oc++] = fn->insts[i];

        if (!full_unroll) {
            if (exact_mul4) {
                out[oc++] = fn->insts[loop.hdr];
                out[oc++] = cond;
            } else if (cond.op == P0_CBR_CMP_IMM) {
                out[oc++] = p0_at_src_of(p0_make_inst(P0_LABEL, -1, -1, -1, 0, u4_lbl), &cond);
                out[oc++] = p0_at_src_of(p0_make_inst(P0_CBR_CMP_IMM, -1, loop.iv, -1, cond.imm - 3,
                                                      p0_cbr_aux(P0_CC_GE, tail_lbl)), &cond);
            } else {
                int32_t lim_m3 = p0_new_vreg(fn, false);
                out[oc++] = p0_at_src_of(p0_make_inst(P0_CBR_CMP_IMM, -1, cond.src1, -1, 3,
                                                      p0_cbr_aux(P0_CC_LT, tail_lbl)), &cond);
                out[oc++] = p0_at_src_of(p0_make_inst(P0_SUB_IMM, lim_m3, cond.src1, -1, 3, 0), &cond);
                out[oc++] = p0_at_src_of(p0_make_inst(P0_LABEL, -1, -1, -1, 0, u4_lbl), &cond);
                out[oc++] = p0_at_src_of(p0_make_inst(P0_CBR_CMP, -1, loop.iv, lim_m3, 0,
                                                      p0_cbr_aux(P0_CC_GE, tail_lbl)), &cond);
            }
        }

        int old_nv = fn->vreg_count;
        int32_t *vmap = (int32_t *)malloc((size_t)old_nv * sizeof(int32_t));
        for (int u = 0; u < unroll_n; u++) {
            for (int v = 0; v < old_nv; v++) vmap[v] = v;
            int32_t iv_u = -1;
            for (int k = loop.cond + 1; k < loop.back; k++) {
                P0Inst bi = fn->insts[k];
                if (bi.dead) continue;
                if (offset_unroll && k == last_live) continue;
                if (bi.src0 >= 0 && bi.src0 < old_nv) bi.src0 = vmap[bi.src0];
                if (bi.src1 >= 0 && bi.src1 < old_nv) bi.src1 = vmap[bi.src1];
                if (bi.src2 >= 0 && bi.src2 < old_nv) bi.src2 = vmap[bi.src2];
                if (bi.dst >= 0 && bi.dst < old_nv && !fn->vreg_is_local[bi.dst]) {
                    int32_t fresh = p0_new_vreg(fn, false);
                    vmap[bi.dst] = fresh;
                    bi.dst = fresh;
                }
                if (offset_unroll && u > 0) {
                    /* Fold u*esz into LOAD_IDX/STORE_IDX when index is loop.iv */
                    if ((bi.op == P0_LOAD_IDX || bi.op == P0_STORE_IDX) &&
                        bi.src1 == loop.iv && bi.src0 != loop.iv && bi.src2 != loop.iv) {
                        int esz = bi.aux < 0 ? -bi.aux : bi.aux;
                        if (fits_i32(bi.imm + (int64_t)u * esz)) {
                            bi.imm += (int64_t)u * esz;
                            out[oc++] = bi;
                            continue;
                        }
                    }
                    /* Reassociate ADD(other, iv+u) -> tmp=ADD(other, iv); dst=ADD_IMM(tmp, u) so CSE+disp-fold kicks in */
                    if (bi.op == P0_ADD && ((bi.src0 == loop.iv) ^ (bi.src1 == loop.iv)) &&
                        bi.dst >= 0 && bi.dst != loop.iv) {
                        int32_t other = (bi.src0 == loop.iv) ? bi.src1 : bi.src0;
                        int32_t tmp = p0_new_vreg(fn, false);
                        out[oc++] = p0_at_src_of(p0_make_inst(P0_ADD, tmp, other, loop.iv, 0, 0), &bi);
                        out[oc++] = p0_at_src_of(p0_make_inst(P0_ADD_IMM, bi.dst, tmp, -1, u, 0), &bi);
                        continue;
                    }
                    /* Fallback: materialize iv_u = iv + u lazily */
                    if (bi.src0 == loop.iv || bi.src1 == loop.iv || bi.src2 == loop.iv) {
                        if (iv_u < 0) {
                            iv_u = p0_new_vreg(fn, false);
                            out[oc++] = p0_at_src_of(p0_make_inst(P0_ADD_IMM, iv_u, loop.iv, -1, u, 0), &bi);
                        }
                        if (bi.src0 == loop.iv) bi.src0 = iv_u;
                        if (bi.src1 == loop.iv) bi.src1 = iv_u;
                        if (bi.src2 == loop.iv) bi.src2 = iv_u;
                    }
                }
                out[oc++] = bi;
            }
        }
        if (full_unroll) {
            out[oc++] = p0_at_src_of(p0_make_inst(P0_CONST, loop.iv, -1, -1, cond.imm, 0), &fn->insts[last_live]);
            p0_emit_branch_to_loop_exit(fn, loop.back, p0_cbr_label(cond.aux), out, &oc);
        } else if (offset_unroll) {
            out[oc++] = p0_at_src_of(p0_make_inst(P0_ADD_IMM, loop.iv, loop.iv, -1, 4, 0), &fn->insts[last_live]);
        }
        free(vmap);

        if (!full_unroll) {
            out[oc++] = p0_at_src_of(p0_make_inst(P0_BR, -1, -1, -1, 0, u4_lbl), &fn->insts[loop.back]);
        }
        int new_after_tail = exact_mul4 ? oc : oc + (loop.back - loop.hdr) + 1;
        int resume_from = exact_mul4 ? (loop.back + 1) : loop.hdr;

        for (int i = resume_from; i < fn->inst_count; i++) out[oc++] = fn->insts[i];

        free(fn->insts);
        fn->insts = out;
        fn->inst_count = oc;
        fn->inst_cap = oc + 16;
        min_pos = new_after_tail;
    }
}

/* ============================================================================
 * Pass 6b: Basic-Block CSE + Immediate Indexed Store-to-Load Forwarding
 * ============================================================================ */

typedef struct {
    P0Op op;
    int32_t src0, src1;
    int64_t imm;
    int32_t aux;
    int32_t dst;
    int pos;
} P0CseEntry;

static bool p0_cse_is_load(P0Op op) {
    return op == P0_LOAD8 || op == P0_LOAD16 || op == P0_LOAD32 || op == P0_LOAD64 || op == P0_LOAD_IDX;
}

static bool p0_cse_eligible(P0Op op) {
    switch (op) {
        case P0_ADD: case P0_SUB: case P0_ADD32: case P0_SUB32: case P0_MUL: case P0_UMULH64: case P0_SMULH64:
        case P0_AND: case P0_ANDN: case P0_OR: case P0_XOR: case P0_SHL: case P0_LSHR: case P0_ASHR:
        case P0_ADD_IMM: case P0_SUB_IMM: case P0_MUL_IMM: case P0_SHL_IMM: case P0_LSHR_IMM: case P0_ASHR_IMM:
        case P0_AND_IMM: case P0_OR_IMM: case P0_XOR_IMM: case P0_LEA_FRAME:
        case P0_VI64_LSHR_IMM:
        case P0_GPU_SREG:
        case P0_LOAD8: case P0_LOAD16: case P0_LOAD32: case P0_LOAD64: case P0_LOAD_IDX:
            return true;
        default:
            return false;
    }
}

static bool p0_cse_commutative(P0Op op) {
    return op == P0_ADD || op == P0_ADD32 || op == P0_MUL ||
           op == P0_AND || op == P0_OR || op == P0_XOR;
}

typedef struct {
    int32_t base, idx, val;
    int64_t disp;
    int pos;
    bool can_dse;
} P0StoreFwd;

static bool p0_pass_bb_cse(P0Func *fn) {
    bool changed = false;
    P0CseEntry tbl[64];
    int ntbl = 0;

    /* 4-entry alias-safe indexed/direct 64-bit store->load forwarding + DSE cache */
    P0StoreFwd st_tbl[4];
    int nst = 0;

    /* Per-block redundant bounds-check elimination */
    int32_t bchk_v[16];
    int64_t bchk_lim[16];
    int nbchk = 0;

    for (int i = 0; i < fn->inst_count; i++) {
        P0Inst *in = &fn->insts[i];
        if (in->dead) continue;

        /* Control-flow merge/call/GPU-barrier resets tables; conditional branches preserve dominator CSE into fallthrough */
        if (in->op == P0_LABEL || in->op == P0_BR || in->op == P0_CALL || in->op == P0_RET ||
            in->op == P0_GPU_BAR || in->op == P0_GPU_CP_ASYNC || in->op == P0_GPU_ATOMIC) {
            ntbl = 0;
            nst = 0;
            nbchk = 0;
            continue;
        }
        if (in->op == P0_CBR_ZERO || in->op == P0_CBR_NONZERO ||
            in->op == P0_CBR_CMP || in->op == P0_CBR_CMP_IMM || in->op == P0_CBR_F32) {
            for (int s = 0; s < nst; s++) st_tbl[s].can_dse = false;
            continue;
        }

        if (in->op == P0_BOUNDS_CHK && in->src0 >= 0) {
            for (int s = 0; s < nst; s++) st_tbl[s].can_dse = false;
            bool redundant = false;
            int found = -1;
            for (int e = 0; e < nbchk; e++) {
                if (bchk_v[e] == in->src0) {
                    found = e;
                    if (bchk_lim[e] <= in->imm) redundant = true;
                    break;
                }
            }
            if (redundant) {
                in->dead = true;
                changed = true;
            } else if (found >= 0) {
                bchk_lim[found] = in->imm;
            } else if (nbchk < 16) {
                bchk_v[nbchk] = in->src0;
                bchk_lim[nbchk] = in->imm;
                nbchk++;
            }
            continue;
        }

        /* Indexed & direct 64-bit store -> load forwarding + dead-store elimination (also invalidates cached loads in tbl[]) */
        if (in->op == P0_STORE_IDX || in->op == P0_STORE64) {
            int w = 0;
            for (int e = 0; e < ntbl; e++) {
                if (!p0_cse_is_load(tbl[e].op)) tbl[w++] = tbl[e];
            }
            ntbl = w;
            if (in->op == P0_STORE64 || in->aux == 8 || in->aux == -8) {
                int32_t s_base = in->src0;
                int32_t s_idx  = (in->op == P0_STORE64) ? -1 : in->src1;
                int32_t s_val  = (in->op == P0_STORE64) ? in->src1 : in->src2;
                int64_t s_disp = in->imm;
                int sw = 0;
                bool updated = false;
                for (int s = 0; s < nst; s++) {
                    if (st_tbl[s].base == s_base && st_tbl[s].idx == s_idx) {
                        int64_t diff = st_tbl[s].disp - s_disp;
                        if (diff < 0) diff = -diff;
                        if (diff == 0) {
                            if (st_tbl[s].can_dse && st_tbl[s].pos >= 0) {
                                fn->insts[st_tbl[s].pos].dead = true;
                                changed = true;
                            }
                            st_tbl[s].val = s_val;
                            st_tbl[s].pos = i;
                            st_tbl[s].can_dse = true;
                            st_tbl[sw++] = st_tbl[s];
                            updated = true;
                        } else if (diff >= 8) {
                            st_tbl[sw++] = st_tbl[s];
                        }
                    }
                }
                nst = sw;
                if (!updated) {
                    if (nst == 4) {
                        memmove(&st_tbl[0], &st_tbl[1], 3 * sizeof(P0StoreFwd));
                        nst = 3;
                    }
                    st_tbl[nst++] = (P0StoreFwd){ s_base, s_idx, s_val, s_disp, i, true };
                }
            } else {
                nst = 0;
            }
            continue;
        }
        bool fwd_hit = false;
        if ((in->op == P0_LOAD64 || (in->op == P0_LOAD_IDX && (in->aux == 8 || in->aux == -8))) && in->dst >= 0) {
            int32_t l_idx = (in->op == P0_LOAD64) ? -1 : in->src1;
            for (int s = nst - 1; s >= 0; s--) {
                if (st_tbl[s].base == in->src0 && st_tbl[s].idx == l_idx && st_tbl[s].disp == in->imm) {
                    in->op = P0_MOV;
                    in->src0 = st_tbl[s].val;
                    in->src1 = -1;
                    in->src2 = -1;
                    in->imm = 0;
                    in->aux = 0;
                    changed = true;
                    fwd_hit = true;
                    break;
                }
            }
        }
        if (!fwd_hit && p0_cse_is_load(in->op)) {
            /* Any non-forwarded load might read an earlier store unless provably disjoint */
            int32_t l_idx = (in->op == P0_LOAD64) ? -1 : in->src1;
            bool is_ld64 = (in->op == P0_LOAD64 || (in->op == P0_LOAD_IDX && (in->aux == 8 || in->aux == -8)));
            for (int s = 0; s < nst; s++) {
                if (!(is_ld64 && st_tbl[s].base == in->src0 && st_tbl[s].idx == l_idx &&
                      (st_tbl[s].disp - in->imm >= 8 || in->imm - st_tbl[s].disp >= 8))) {
                    st_tbl[s].can_dse = false;
                }
            }
        } else if (!fwd_hit && !p0_op_is_pure(in->op) && in->op != P0_BOUNDS_CHK) {
            /* Must NOT continue here: fall through so writes to in->dst invalidate tbl[] and bchk_v[]. */
            nst = 0;
            int w = 0;
            for (int e = 0; e < ntbl; e++) {
                if (!p0_cse_is_load(tbl[e].op)) tbl[w++] = tbl[e];
            }
            ntbl = w;
        }

        /* Pure-expression CSE within a short window */
        if (p0_cse_eligible(in->op) && in->dst >= 0 &&
            !(in->op == P0_GPU_SREG && in->aux == P0_GPU_SREG_ACTIVEMASK)) {
            int32_t s0 = in->src0, s1 = in->src1;
            if (p0_cse_commutative(in->op) && s0 > s1) { int32_t t = s0; s0 = s1; s1 = t; }
            int max_dist = (in->op == P0_VI64_LSHR_IMM || in->op == P0_ADD_IMM || in->op == P0_LEA_FRAME) ? 64 : 24;
            int hit = -1;
            for (int e = ntbl - 1; e >= 0; e--) {
                if (i - tbl[e].pos > max_dist) continue;
                if (tbl[e].op == in->op && tbl[e].src0 == s0 && tbl[e].src1 == s1 &&
                    tbl[e].imm == in->imm && tbl[e].aux == in->aux) {
                    hit = e;
                    break;
                }
            }
            if (hit >= 0) {
                int32_t prev_dst = tbl[hit].dst;
                in->op = P0_MOV;
                in->src0 = prev_dst;
                in->src1 = -1;
                in->src2 = -1;
                in->imm = 0;
                in->aux = 0;
                changed = true;
            }
        }

        /* Invalidate any cached entry killed by writing in->dst */
        if (in->dst >= 0) {
            int sw = 0;
            for (int s = 0; s < nst; s++) {
                if (st_tbl[s].base != in->dst && st_tbl[s].idx != in->dst && st_tbl[s].val != in->dst) {
                    st_tbl[sw++] = st_tbl[s];
                }
            }
            nst = sw;
            int bw = 0;
            for (int e = 0; e < nbchk; e++) {
                if (bchk_v[e] != in->dst) {
                    bchk_v[bw] = bchk_v[e];
                    bchk_lim[bw] = bchk_lim[e];
                    bw++;
                }
            }
            nbchk = bw;
            int w = 0;
            for (int e = 0; e < ntbl; e++) {
                if (tbl[e].dst != in->dst && tbl[e].src0 != in->dst && tbl[e].src1 != in->dst) {
                    tbl[w++] = tbl[e];
                }
            }
            ntbl = w;
            if (p0_cse_eligible(in->op) && in->dst != in->src0 && in->dst != in->src1) {
                int32_t s0 = in->src0, s1 = in->src1;
                if (p0_cse_commutative(in->op) && s0 > s1) { int32_t t = s0; s0 = s1; s1 = t; }
                if (ntbl == 64) {
                    memmove(&tbl[0], &tbl[1], 63 * sizeof(P0CseEntry));
                    ntbl = 63;
                }
                tbl[ntbl++] = (P0CseEntry){ in->op, s0, s1, in->imm, in->aux, in->dst, i };
            }
        }
    }
    return changed;
}

/* ============================================================================
 * Pass 4c: If-Conversion (1-sided pure conditional update -> P0_SELECT / cmov)
 * ============================================================================ */

/* True if `v <cc> imm` holds (64-bit compare) */
static bool p0_cc_holds(P0CmpOp cc, int64_t v, int64_t imm) {
    uint64_t uv = (uint64_t)v, ui = (uint64_t)imm;
    switch (cc) {
        case P0_CC_EQ: return v == imm;   case P0_CC_NE: return v != imm;
        case P0_CC_LT: return v < imm;    case P0_CC_LE: return v <= imm;
        case P0_CC_GT: return v > imm;    case P0_CC_GE: return v >= imm;
        case P0_CC_ULT: return uv < ui;   case P0_CC_ULE: return uv <= ui;
        case P0_CC_UGT: return uv > ui;   case P0_CC_UGE: return uv >= ui;
    }
    return false;
}

/* Index of the instruction in `idx`'s block that last defines v before idx, or -1 if the
 * block start (a label or the previous block's terminator) comes first */
static int p0_last_def_in_block(const P0Func *fn, int idx, int32_t v) {
    for (int j = idx - 1; j >= 0; j--) {
        const P0Inst *in = &fn->insts[j];
        if (in->dead) continue;
        if (in->op == P0_LABEL || in->op == P0_RET || p0_branch_label(in) >= 0) return -1;
        if (in->dst == v) return j;
    }
    return -1;
}

/* Constant-flag jump threading. Inlined helpers that return a status code produce
 *     ...; CONST v, 1; BR L     ...; CONST v, 0;     L: CBR v <cc> imm -> T; (fallthrough F)
 * Every edge into L whose block sets v to a constant knows which way the test goes, so
 * it is sent straight to T or F (L's test then only runs on the other edges, or never).
 * The constants die when the test was v's only use. */
static bool p0_pass_thread_const_flags(P0Func *fn) {
    int nv = fn->vreg_count;
    if (nv <= 0 || fn->label_count <= 0 || fn->inst_count < 4) return false;
    bool changed = false;
    int *uses = (int *)calloc((size_t)nv, sizeof(int));
    for (int i = 0; i < fn->inst_count; i++) {
        const P0Inst *in = &fn->insts[i];
        if (in->dead) continue;
        if (in->src0 >= 0 && in->src0 < nv) uses[in->src0]++;
        if (in->src1 >= 0 && in->src1 < nv) uses[in->src1]++;
        if (in->src2 >= 0 && in->src2 < nv) uses[in->src2]++;
        if (in->op == P0_CALL) for (int a = 0; a < (int)in->imm && a < P0_MAX_CALL_ARGS; a++)
            if (in->call_args[a] >= 0 && in->call_args[a] < nv) uses[in->call_args[a]]++;
    }
    for (int li = 0; li < fn->inst_count; li++) {
        P0Inst *lab = &fn->insts[li];
        if (lab->dead || lab->op != P0_LABEL) continue;
        int32_t L = lab->aux;
        int ci = p0_next_live(fn, li);
        if (ci < 0) continue;
        P0Inst *cbr = &fn->insts[ci];
        P0CmpOp cc; int64_t cimm;
        if (cbr->op == P0_CBR_ZERO) { cc = P0_CC_EQ; cimm = 0; }
        else if (cbr->op == P0_CBR_NONZERO) { cc = P0_CC_NE; cimm = 0; }
        else if (cbr->op == P0_CBR_CMP_IMM) { cc = p0_cbr_cc(cbr->aux); cimm = cbr->imm; }
        else continue;
        int32_t v = cbr->src0;
        if (v < 0 || v >= nv) continue;
        int32_t T = p0_branch_label(cbr);
        if (T == L) continue;
        /* the fallthrough target needs a label: an existing one right after the test, a
         * dead slot there, or (when every edge is threaded) the test's own slot */
        int fi = p0_next_live(fn, ci);
        int32_t F = (fi >= 0 && fn->insts[fi].op == P0_LABEL) ? fn->insts[fi].aux : -1;
        bool slot_after = ci + 1 < fn->inst_count && fn->insts[ci + 1].dead;

        /* the edges into L and the constant reaching each */
        int edges = 0, known = 0;
        int edge_at[64]; int edge_def[64];
        bool too_many = false;
        for (int j = 0; j < fn->inst_count && !too_many; j++) {
            const P0Inst *in = &fn->insts[j];
            if (in->dead || p0_branch_label(in) != L) continue;
            if (edges == 64) { too_many = true; break; }
            int d = (in->op == P0_BR || in->op == P0_CBR_ZERO || in->op == P0_CBR_NONZERO ||
                     in->op == P0_CBR_CMP || in->op == P0_CBR_CMP_IMM) ? p0_last_def_in_block(fn, j, v) : -1;
            /* a conditional branch on v itself would make the constant depend on the test */
            if (d >= 0 && (in->src0 == v || in->src1 == v)) d = -1;
            edge_at[edges] = j;
            edge_def[edges] = (d >= 0 && fn->insts[d].op == P0_CONST) ? d : -1;
            if (edge_def[edges] >= 0) known++;
            edges++;
        }
        if (too_many || known == 0) continue;
        /* fallthrough into L from the previous instruction */
        int pi = -1;
        for (int j = li - 1; j >= 0; j--) if (!fn->insts[j].dead) { pi = j; break; }
        bool falls_in = pi >= 0 && fn->insts[pi].op != P0_BR && fn->insts[pi].op != P0_RET;
        int fall_def = -1, fall_slot = -1;
        if (falls_in) {
            int d = p0_last_def_in_block(fn, li, v);
            if (d >= 0 && fn->insts[d].op == P0_CONST) {
                fall_def = d;
                /* where its new BR goes: the CONST itself when it is the block's last
                 * instruction and v has no other use, else a dead slot before L */
                if (d == pi && uses[v] == 1) fall_slot = d;
                else for (int j = li - 1; j > pi; j--) if (fn->insts[j].dead) { fall_slot = j; break; }
                /* no free slot: a new instruction is inserted before L (see below) */
            }
        }
        bool all = (known == edges) && (!falls_in || fall_def >= 0);
        if (F < 0) {
            if (!all && !slot_after) continue;
            F = p0_new_label(fn);
            if (!p0_cbr_label_fits(F)) { fn->label_count--; continue; }
            P0Inst nl = {0};
            nl.op = P0_LABEL; nl.aux = F; nl.dst = nl.src0 = nl.src1 = nl.src2 = -1;
            nl.src_line = cbr->src_line; nl.src_file = cbr->src_file;
            if (all) {
                /* L becomes unreachable: its test's slot holds F (fallthrough continues after it) */
                *cbr = nl;
                lab->dead = true;
                ci = -1;
            } else {
                fn->insts[ci + 1] = nl;
            }
        }
        if (!p0_cbr_label_fits(T) || !p0_cbr_label_fits(F)) continue;
        for (int e = 0; e < edges; e++) {
            if (edge_def[e] < 0) continue;
            bool taken = p0_cc_holds(cc, fn->insts[edge_def[e]].imm, cimm);
            p0_set_branch_label(&fn->insts[edge_at[e]], taken ? T : F);
            changed = true;
        }
        if (fall_def >= 0) {
            bool taken = p0_cc_holds(cc, fn->insts[fall_def].imm, cimm);
            P0Inst br = {0};
            br.op = P0_BR; br.aux = taken ? T : F; br.dst = br.src0 = br.src1 = br.src2 = -1;
            br.src_line = fn->insts[fall_def].src_line; br.src_file = fn->insts[fall_def].src_file;
            if (fall_slot >= 0) {
                fn->insts[fall_slot] = br;
            } else {
                /* insert the BR right before L (shifting the rest; rare) */
                if (fn->inst_count >= fn->inst_cap) {
                    fn->inst_cap = fn->inst_cap ? fn->inst_cap * 2 : 128;
                    fn->insts = (P0Inst *)realloc(fn->insts, (size_t)fn->inst_cap * sizeof(P0Inst));
                }
                memmove(&fn->insts[li + 1], &fn->insts[li], (size_t)(fn->inst_count - li) * sizeof(P0Inst));
                fn->inst_count++;
                fn->insts[li] = br;
                /* everything from L on moved one slot */
                for (int e = 0; e < edges; e++) {
                    if (edge_at[e] >= li) edge_at[e]++;
                    if (edge_def[e] >= li) edge_def[e]++;
                }
                if (fall_def >= li) fall_def++;
                li++;
            }
            changed = true;
        }
        if (all && ci < 0 && uses[v] == 1) {
            /* the test is gone, so are the constants it read (unless reused as the BR slot) */
            for (int e = 0; e < edges; e++) if (edge_def[e] >= 0 && fn->insts[edge_def[e]].op == P0_CONST) fn->insts[edge_def[e]].dead = true;
            if (fall_def >= 0 && fall_slot != fall_def && fn->insts[fall_def].op == P0_CONST) fn->insts[fall_def].dead = true;
            uses[v] = 0;
        }
    }
    free(uses);
    return changed;
}

static bool p0_pass_thread_jumps(P0Func *fn) {
    int nl = fn->label_count;
    int nv = fn->vreg_count;
    if (nl <= 0 || nv <= 0 || fn->inst_count < 4) return false;

    int *uses = (int *)calloc((size_t)nv, sizeof(int));
    int *lbl_refs = (int *)calloc((size_t)nl, sizeof(int));
    for (int i = 0; i < fn->inst_count; i++) {
        const P0Inst *in = &fn->insts[i];
        if (in->dead) continue;
        if (in->src0 >= 0 && in->src0 < nv) uses[in->src0]++;
        if (in->src1 >= 0 && in->src1 < nv) uses[in->src1]++;
        if (in->src2 >= 0 && in->src2 < nv) uses[in->src2]++;
        if (in->op == P0_CALL) {
            for (int a = 0; a < (int)in->imm && a < P0_MAX_CALL_ARGS; a++) {
                if (in->call_args[a] >= 0 && in->call_args[a] < nv) uses[in->call_args[a]]++;
            }
        }
        int32_t lbl = p0_branch_label(in);
        if (lbl >= 0 && lbl < nl) lbl_refs[lbl]++;
    }

    bool changed = false;

    /* 0. Eliminate fallthrough branches: BR L immediately followed by LABEL L */
    for (int i = 0; i < fn->inst_count; i++) {
        if (fn->insts[i].dead || fn->insts[i].op != P0_BR) continue;
        int nxt = p0_next_live(fn, i);
        if (nxt >= 0 && fn->insts[nxt].op == P0_LABEL && fn->insts[nxt].aux == fn->insts[i].aux) {
            int32_t lbl = fn->insts[i].aux;
            fn->insts[i].dead = true;
            if (lbl >= 0 && lbl < nl) lbl_refs[lbl]--;
            changed = true;
        }
    }

    /* 1. Collapse jump-to-jump chains: LABEL L1; BR L2 -> rewrite all branches to L1 to target L2 */
    int32_t *fwd = (int32_t *)malloc((size_t)nl * sizeof(int32_t));
    for (int l = 0; l < nl; l++) fwd[l] = -1;
    for (int i = 0; i < fn->inst_count; i++) {
        const P0Inst *in = &fn->insts[i];
        if (in->dead || in->op != P0_LABEL || in->aux < 0 || in->aux >= nl) continue;
        int i1 = p0_next_live(fn, i);
        if (i1 >= 0 && fn->insts[i1].op == P0_BR && fn->insts[i1].aux >= 0 && fn->insts[i1].aux < nl &&
            fn->insts[i1].aux != in->aux) {
            fwd[in->aux] = fn->insts[i1].aux;
        }
    }
    for (int i = 0; i < fn->inst_count; i++) {
        P0Inst *in = &fn->insts[i];
        if (in->dead) continue;
        int32_t tgt = p0_branch_label(in);
        if (tgt >= 0 && tgt < nl && fwd[tgt] >= 0) {
            int32_t cur = tgt;
            for (int hop = 0; hop < 16 && cur >= 0 && cur < nl && fwd[cur] >= 0 && fwd[cur] != tgt; hop++) {
                cur = fwd[cur];
            }
            if (cur != tgt && p0_cbr_label_fits(cur)) {
                p0_set_branch_label(in, cur);
                lbl_refs[tgt]--;
                lbl_refs[cur]++;
                changed = true;
            }
        }
    }
    free(fwd);

    int prev_live = -1;
    for (int i = 0; i < fn->inst_count; i++) {
        P0Inst *in = &fn->insts[i];
        if (in->dead) continue;

        /* Pattern: [BR L_end]; LABEL L_false; CONST t, K; LABEL L_end; CBR_ZERO/NONZERO t, L_skip */
        if (in->op == P0_LABEL && in->aux >= 0 && in->aux < nl) {
            int32_t l_false = in->aux;
            int i1 = p0_next_live(fn, i);
            int i2 = (i1 >= 0) ? p0_next_live(fn, i1) : -1;
            int i3 = (i2 >= 0) ? p0_next_live(fn, i2) : -1;
            if (i1 >= 0 && i2 >= 0 && i3 >= 0 &&
                fn->insts[i1].op == P0_CONST && fn->insts[i1].dst >= 0 &&
                fn->insts[i2].op == P0_LABEL && fn->insts[i2].aux >= 0 && fn->insts[i2].aux < nl &&
                (fn->insts[i3].op == P0_CBR_ZERO || fn->insts[i3].op == P0_CBR_NONZERO) &&
                fn->insts[i3].src0 == fn->insts[i1].dst &&
                uses[fn->insts[i1].dst] == 1) {
                int32_t l_end = fn->insts[i2].aux;
                int32_t l_skip = fn->insts[i3].aux;
                bool takes = (fn->insts[i3].op == P0_CBR_ZERO) ? (fn->insts[i1].imm == 0) : (fn->insts[i1].imm != 0);
                if (takes && l_skip >= 0 && l_skip < nl && l_skip != l_false && p0_cbr_label_fits(l_skip)) {
                    int redirected = 0;
                    for (int j = 0; j < fn->inst_count; j++) {
                        if (fn->insts[j].dead) continue;
                        if (p0_branch_label(&fn->insts[j]) == l_false) {
                            p0_set_branch_label(&fn->insts[j], l_skip);
                            lbl_refs[l_false]--;
                            lbl_refs[l_skip]++;
                            redirected++;
                        }
                    }
                    if (redirected > 0) changed = true;
                    /* If preceded by BR L_end and L_false is now unreferenced, drop the dead join block */
                    if (lbl_refs[l_false] == 0 && prev_live >= 0 &&
                        fn->insts[prev_live].op == P0_BR && fn->insts[prev_live].aux == l_end) {
                        fn->insts[prev_live].dead = true;
                        lbl_refs[l_end]--;
                        fn->insts[i].dead = true;
                        fn->insts[i1].dead = true;
                        if (lbl_refs[l_end] == 0) fn->insts[i2].dead = true;
                        changed = true;
                    }
                } else if (!takes && prev_live >= 0 &&
                           fn->insts[prev_live].op == P0_BR && fn->insts[prev_live].aux == l_end &&
                           lbl_refs[l_end] == 1) {
                    /* Short-circuit ||: BR L_end; LABEL L_true; CONST t, 1; LABEL L_end; CBR_ZERO t, L_skip
                     * -> CBR_ZERO t, L_skip; LABEL L_true (in-place, zero allocation!) */
                    P0Inst cbr = fn->insts[i3];
                    P0Inst lbl_true = fn->insts[i];
                    fn->insts[prev_live].dead = true;
                    lbl_refs[l_end]--;
                    fn->insts[i].dead = true;
                    fn->insts[i1].dead = true;
                    fn->insts[i2] = cbr;
                    fn->insts[i3] = lbl_true;
                    changed = true;
                }
            }
        }
        /* Pattern 2: LABEL L_ret; CBR_ZERO/NONZERO ret, L_skip; BR L_fall (uses[ret] == 1)
         * Tail-duplicate into predecessors ending with `ret = CMP/CMP_IMM/CONST; BR L_ret`! */
        if (in->op == P0_LABEL && in->aux >= 0 && in->aux < nl) {
            int32_t l_ret = in->aux;
            int i1 = p0_next_live(fn, i);
            int i2 = (i1 >= 0) ? p0_next_live(fn, i1) : -1;
            if (i1 >= 0 && i2 >= 0 &&
                (fn->insts[i1].op == P0_CBR_ZERO || fn->insts[i1].op == P0_CBR_NONZERO) &&
                fn->insts[i1].src0 >= 0 && fn->insts[i1].src0 < nv && uses[fn->insts[i1].src0] == 1 &&
                fn->insts[i2].op == P0_BR && fn->insts[i2].aux >= 0 && fn->insts[i2].aux < nl) {
                int32_t ret_v = fn->insts[i1].src0;
                int32_t l_skip = fn->insts[i1].aux;
                int32_t l_fall = fn->insts[i2].aux;
                bool is_z = (fn->insts[i1].op == P0_CBR_ZERO);
                if (l_skip >= 0 && l_skip < nl && p0_cbr_label_fits(l_skip)) {
                    int prev_k = -1;
                    for (int k = 0; k < fn->inst_count; k++) {
                        if (fn->insts[k].dead) continue;
                        if (fn->insts[k].op == P0_BR && fn->insts[k].aux == l_ret && prev_k >= 0) {
                            P0Inst *pk = &fn->insts[prev_k];
                            if (pk->dst == ret_v && (pk->op == P0_CMP || pk->op == P0_CMP_IMM)) {
                                P0CmpOp cc = (P0CmpOp)pk->aux;
                                if (is_z) cc = p0_invert_cc(cc);
                                pk->op = (pk->op == P0_CMP) ? P0_CBR_CMP : P0_CBR_CMP_IMM;
                                pk->dst = -1;
                                pk->aux = p0_cbr_aux(cc, l_skip);
                                fn->insts[k].aux = l_fall;
                                lbl_refs[l_ret]--;
                                lbl_refs[l_skip]++;
                                lbl_refs[l_fall]++;
                                changed = true;
                            } else if (pk->dst == ret_v && pk->op == P0_CONST) {
                                bool takes = is_z ? (pk->imm == 0) : (pk->imm != 0);
                                pk->dead = true;
                                fn->insts[k].aux = takes ? l_skip : l_fall;
                                lbl_refs[l_ret]--;
                                lbl_refs[takes ? l_skip : l_fall]++;
                                changed = true;
                            }
                        }
                        if (!fn->insts[k].dead) prev_k = k;
                    }
                }
            }
        }
        if (!in->dead) prev_live = i;
    }

    free(uses);
    free(lbl_refs);
    return changed;
}

static bool p0_pass_if_convert(P0Func *fn) {
    int nl = fn->label_count;
    int nv = fn->vreg_count;
    if (nl <= 0 || fn->inst_count < 4) return false;

    int *lbl_refs = (int *)calloc((size_t)nl, sizeof(int));
    bool *is_k = nv > 0 ? (bool *)calloc((size_t)nv, sizeof(bool)) : NULL;
    int64_t *kval = nv > 0 ? (int64_t *)calloc((size_t)nv, sizeof(int64_t)) : NULL;
    int *dcnt = nv > 0 ? (int *)calloc((size_t)nv, sizeof(int)) : NULL;
    for (int i = 0; i < fn->inst_count; i++) {
        const P0Inst *in = &fn->insts[i];
        if (in->dead) continue;
        int32_t lbl = p0_branch_label(in);
        if (lbl >= 0 && lbl < nl) lbl_refs[lbl]++;
        if (in->dst >= 0 && in->dst < nv) {
            dcnt[in->dst]++;
            if (in->op == P0_CONST) { is_k[in->dst] = true; kval[in->dst] = in->imm; }
            else { is_k[in->dst] = false; }
        }
    }
    for (int v = 0; v < nv; v++) {
        if (dcnt[v] != 1) is_k[v] = false;
    }
    free(dcnt);

    bool any = false;
    P0Inst *out = (P0Inst *)malloc((size_t)(fn->inst_count + 64) * sizeof(P0Inst));
    int cap = fn->inst_count + 64;
    int oc = 0;

    for (int i = 0; i < fn->inst_count; i++) {
        P0Inst *in = &fn->insts[i];
        if (in->dead) continue;

        if (in->op == P0_CBR_F32 && in->src0 >= 0 && in->src1 >= 0) {
            P0CmpOp cc = p0_cbr_cc(in->aux);
            int32_t else_lbl = p0_cbr_label(in->aux);
            if ((cc == P0_CC_ULE || cc == P0_CC_UGT) &&
                else_lbl >= 0 && else_lbl < nl && lbl_refs[else_lbl] == 1) {
                int i1 = p0_next_live(fn, i);
                /* Empty true branch: CBR_F32(x, y, ULE, L_else); BR L_join; LABEL L_else; MOV/CONST dst, fval; LABEL L_join */
                if (cc == P0_CC_ULE && i1 >= 0 && fn->insts[i1].op == P0_BR) {
                    int32_t join_lbl = fn->insts[i1].aux;
                    int i2 = p0_next_live(fn, i1);
                    int i3 = (i2 >= 0) ? p0_next_live(fn, i2) : -1;
                    int i4 = (i3 >= 0) ? p0_next_live(fn, i3) : -1;
                    if (i2 >= 0 && fn->insts[i2].op == P0_LABEL && fn->insts[i2].aux == else_lbl &&
                        i3 >= 0 && (fn->insts[i3].op == P0_MOV || fn->insts[i3].op == P0_CONST) &&
                        fn->insts[i3].dst >= 0 &&
                        i4 >= 0 && fn->insts[i4].op == P0_LABEL && fn->insts[i4].aux == join_lbl) {
                        int32_t dst = fn->insts[i3].dst;
                        bool f_is_y = (fn->insts[i3].op == P0_MOV && fn->insts[i3].src0 == in->src1) ||
                                      (fn->insts[i3].op == P0_CONST && is_k && is_k[in->src1] && kval[in->src1] == fn->insts[i3].imm);
                        bool f_is_x = (fn->insts[i3].op == P0_MOV && fn->insts[i3].src0 == in->src0) ||
                                      (fn->insts[i3].op == P0_CONST && is_k && is_k[in->src0] && kval[in->src0] == fn->insts[i3].imm);
                        P0Op mop = P0_NOP;
                        int32_t a = -1, b = -1;
                        if (dst == in->src0 && f_is_y) { mop = P0_F32_MAX; a = in->src0; b = in->src1; }
                        else if (dst == in->src1 && f_is_x) { mop = P0_F32_MIN; a = in->src1; b = in->src0; }
                        if (mop != P0_NOP) {
                            if (oc + 3 >= cap) { cap *= 2; out = (P0Inst *)realloc(out, (size_t)cap * sizeof(P0Inst)); }
                            out[oc++] = p0_at_src_of(p0_make_inst(mop, dst, a, b, 0, 0), in);
                            if (join_lbl >= 0 && join_lbl < nl && lbl_refs[join_lbl] > 1) {
                                out[oc++] = fn->insts[i4];
                            }
                            i = i4;
                            any = true;
                            continue;
                        }
                    }
                }
                if (i1 >= 0 && (fn->insts[i1].op == P0_MOV || fn->insts[i1].op == P0_CONST) && fn->insts[i1].dst >= 0) {
                    int32_t dst = fn->insts[i1].dst;
                    bool t_is_x = (fn->insts[i1].op == P0_MOV && fn->insts[i1].src0 == in->src0) ||
                                  (fn->insts[i1].op == P0_CONST && is_k && is_k[in->src0] && kval[in->src0] == fn->insts[i1].imm);
                    bool t_is_y = (fn->insts[i1].op == P0_MOV && fn->insts[i1].src0 == in->src1) ||
                                  (fn->insts[i1].op == P0_CONST && is_k && is_k[in->src1] && kval[in->src1] == fn->insts[i1].imm);
                    int i2 = p0_next_live(fn, i1);
                    /* 1-sided: CBR_F32(x, y, ULE, L_skip); MOV/CONST dst, tval; LABEL L_skip */
                    if (cc == P0_CC_ULE && i2 >= 0 && fn->insts[i2].op == P0_LABEL && fn->insts[i2].aux == else_lbl) {
                        P0Op mop = P0_NOP;
                        int32_t a = -1, b = -1;
                        if (t_is_x && dst == in->src1) { mop = P0_F32_MAX; a = in->src0; b = in->src1; }
                        else if (t_is_y && dst == in->src0) { mop = P0_F32_MIN; a = in->src1; b = in->src0; }
                        if (mop != P0_NOP) {
                            if (oc + 2 >= cap) { cap *= 2; out = (P0Inst *)realloc(out, (size_t)cap * sizeof(P0Inst)); }
                            out[oc++] = p0_at_src_of(p0_make_inst(mop, dst, a, b, 0, 0), in);
                            i = i2;
                            any = true;
                            continue;
                        }
                    }
                    /* Diamond: CBR_F32(x, y, cc, L_else); MOV/CONST dst, tval; BR L_join; LABEL L_else; MOV/CONST dst, fval; LABEL L_join */
                    if (i2 >= 0 && fn->insts[i2].op == P0_BR) {
                        int32_t join_lbl = fn->insts[i2].aux;
                        int i3 = p0_next_live(fn, i2);
                        int i4 = (i3 >= 0) ? p0_next_live(fn, i3) : -1;
                        int i5 = (i4 >= 0) ? p0_next_live(fn, i4) : -1;
                        if (i3 >= 0 && fn->insts[i3].op == P0_LABEL && fn->insts[i3].aux == else_lbl &&
                            i4 >= 0 && (fn->insts[i4].op == P0_MOV || fn->insts[i4].op == P0_CONST) && fn->insts[i4].dst == dst &&
                            i5 >= 0 && fn->insts[i5].op == P0_LABEL && fn->insts[i5].aux == join_lbl) {
                            bool f_is_x = (fn->insts[i4].op == P0_MOV && fn->insts[i4].src0 == in->src0) ||
                                          (fn->insts[i4].op == P0_CONST && is_k && is_k[in->src0] && kval[in->src0] == fn->insts[i4].imm);
                            bool f_is_y = (fn->insts[i4].op == P0_MOV && fn->insts[i4].src0 == in->src1) ||
                                          (fn->insts[i4].op == P0_CONST && is_k && is_k[in->src1] && kval[in->src1] == fn->insts[i4].imm);
                            P0Op mop = P0_NOP;
                            int32_t a = -1, b = -1;
                            if (cc == P0_CC_ULE) {
                                if (t_is_x && f_is_y) { mop = P0_F32_MAX; a = in->src0; b = in->src1; }
                                else if (t_is_y && f_is_x) { mop = P0_F32_MIN; a = in->src1; b = in->src0; }
                            } else {
                                if (f_is_x && t_is_y) { mop = P0_F32_MAX; a = in->src0; b = in->src1; }
                                else if (f_is_y && t_is_x) { mop = P0_F32_MIN; a = in->src1; b = in->src0; }
                            }
                            if (mop != P0_NOP) {
                                if (oc + 3 >= cap) { cap *= 2; out = (P0Inst *)realloc(out, (size_t)cap * sizeof(P0Inst)); }
                                out[oc++] = p0_at_src_of(p0_make_inst(mop, dst, a, b, 0, 0), in);
                                if (join_lbl >= 0 && join_lbl < nl && lbl_refs[join_lbl] > 1) {
                                    out[oc++] = fn->insts[i5];
                                }
                                i = i5;
                                any = true;
                                continue;
                            }
                        }
                    }
                }
            }
        }

        if ((in->op == P0_CBR_CMP || in->op == P0_CBR_CMP_IMM) && in->src0 >= 0) {
            int32_t skip_lbl = p0_cbr_label(in->aux);
            if (skip_lbl >= 0 && skip_lbl < nl && lbl_refs[skip_lbl] == 1) {
                /* Collect live instructions up to LABEL(skip_lbl) (at most 2 pure ALU insts) */
                int body[3], nb = 0;
                int lbl_idx = -1;
                bool ok = true;
                for (int k = i + 1; k < fn->inst_count; k++) {
                    const P0Inst *bi = &fn->insts[k];
                    if (bi->dead) continue;
                    if (bi->op == P0_LABEL) {
                        if (bi->aux == skip_lbl) lbl_idx = k;
                        else ok = false;
                        break;
                    }
                    if (!p0_op_is_pure(bi->op) || bi->dst < 0) {
                        ok = false;
                        break;
                    }
                    if (bi->op == P0_MOV) {
                        if (nb == 0 && bi->src0 >= 0) {
                            body[nb++] = k;
                            continue;
                        }
                        /* Allow MOV as second inst copying body[0].dst -> target */
                        if (nb == 1 && fn->insts[body[0]].op != P0_MOV &&
                            bi->src0 == fn->insts[body[0]].dst &&
                            !fn->vreg_is_local[fn->insts[body[0]].dst]) {
                            body[nb++] = k;
                            continue;
                        }
                        ok = false;
                        break;
                    }
                    if (nb >= 1) { ok = false; break; }
                    body[nb++] = k;
                }
                /* Match either: (1) single pure inst/MOV writing `target`, or (2) pure inst -> temp; target = MOV(temp) */
                if (ok && lbl_idx > i && (nb == 1 || (nb == 2 && fn->insts[body[1]].op == P0_MOV))) {
                    P0Inst op_inst = fn->insts[body[0]];
                    int32_t target = (nb == 1) ? op_inst.dst : fn->insts[body[1]].dst;
                    /* Avoid if-converting rare equality-guarded induction increments (e.g. `if (c == '\\') p++`),
                     * which turns a 1-cycle loop-carried IV into a 3-cycle cmov dependency chain. */
                    bool rare_iv_bump = (in->op == P0_CBR_CMP_IMM && p0_cbr_cc(in->aux) == P0_CC_NE &&
                                         op_inst.op == P0_ADD_IMM && op_inst.src0 == target);
                    /* Ensure op_inst doesn't clobber anything else and target is a valid vreg */
                    if (!rare_iv_bump && target >= 0 && target < fn->vreg_count) {
                        if (oc + 4 >= cap) {
                            cap *= 2;
                            out = (P0Inst *)realloc(out, (size_t)cap * sizeof(P0Inst));
                        }
                        bool is_pure_mov = (nb == 1 && op_inst.op == P0_MOV && op_inst.src0 >= 0);
                        int32_t alt_v = is_pure_mov ? op_inst.src0 : p0_new_vreg(fn, false);
                        P0CmpOp true_cc = p0_invert_cc(p0_cbr_cc(in->aux));
                        if (in->op == P0_CBR_CMP_IMM) {
                            if (!is_pure_mov) {
                                op_inst.dst = alt_v;
                                out[oc++] = op_inst;
                            }
                            P0Inst sel = p0_make_inst(P0_SELECT_CMP_IMM, target, in->src0, alt_v, in->imm, (int32_t)true_cc);
                            sel.src2 = target;
                            out[oc++] = p0_at_src_of(sel, &fn->insts[body[nb - 1]]);
                        } else {
                            int32_t cond_v = p0_new_vreg(fn, false);
                            out[oc++] = p0_at_src_of(p0_make_inst(P0_CMP, cond_v, in->src0, in->src1, 0, (int32_t)true_cc), in);
                            if (!is_pure_mov) {
                                op_inst.dst = alt_v;
                                out[oc++] = op_inst;
                            }
                            P0Inst sel = p0_make_inst(P0_SELECT, target, cond_v, alt_v, 0, 0);
                            sel.src2 = target;
                            out[oc++] = p0_at_src_of(sel, &fn->insts[body[nb - 1]]);
                        }
                        i = lbl_idx; /* skip body and skip_lbl */
                        any = true;
                        continue;
                    }
                }
            }
        }
        if (oc + 1 >= cap) {
            cap *= 2;
            out = (P0Inst *)realloc(out, (size_t)cap * sizeof(P0Inst));
        }
        out[oc++] = *in;
    }

    free(lbl_refs);
    free(is_k);
    free(kval);
    if (any) {
        free(fn->insts);
        fn->insts = out;
        fn->inst_count = oc;
        fn->inst_cap = cap;
    } else {
        free(out);
    }
    return any;
}

/* ============================================================================
 * Pass 4d: Little-Endian 32-bit / 64-bit Load & Store Idiom Recognition
 * ============================================================================ */

/* def_idx[] holds each vreg's latest definition in the current block, so it only
 * describes the value a use at use_pos read if that definition precedes use_pos.
 * Returns the defining instruction index, -1 if v is defined outside the block,
 * or -2 if v was redefined at/after use_pos (its value there is unknown). */
static int p0_le_def_at(const int *def_idx, int32_t v, int use_pos) {
    if (v < 0) return -2;
    int d = def_idx[v];
    if (d >= use_pos) return -2;
    return d;
}

/* Look through MOV / AND_IMM(mask) copies of the value v read at use_pos.
 * Returns the underlying vreg, or -1 if a source was reassigned after it was copied. */
static int p0_strip_mask(const P0Func *fn, const int *def_idx, int32_t v, int64_t mask, int use_pos) {
    for (int step = 0; step < 3; step++) {
        int d = p0_le_def_at(def_idx, v, use_pos);
        if (d == -2) return -1;
        if (d < 0) break;
        const P0Inst *di = &fn->insts[d];
        bool is_copy = (di->op == P0_MOV) || (di->op == P0_AND_IMM && di->imm == mask);
        if (!is_copy || di->src0 < 0) break;
        v = di->src0;
        use_pos = d;
    }
    if (p0_le_def_at(def_idx, v, use_pos) == -2) return -1;
    return v;
}

static bool p0_match_le32_byte(const P0Func *fn, const int *def_idx, int32_t v, int use_pos,
                               int want_sh, int32_t *out_ld_idx) {
    int pos = p0_le_def_at(def_idx, v, use_pos);
    if (pos < 0) return false;
    if (want_sh > 0) {
        const P0Inst *sh = &fn->insts[pos];
        if (sh->op != P0_SHL_IMM || sh->imm != want_sh) return false;
        pos = p0_le_def_at(def_idx, sh->src0, pos);
        if (pos < 0) return false;
    }
    const P0Inst *ld = &fn->insts[pos];
    if ((ld->op == P0_LOAD8 && ld->aux == 0) || (ld->op == P0_LOAD_IDX && ld->aux == 1)) {
        *out_ld_idx = pos;
        return true;
    }
    return false;
}

static bool p0_match_le32_or(const P0Func *fn, const int *def_idx, int32_t v, int use_pos,
                             int32_t *out_ld0, int32_t *out_ld1, int32_t *out_ld2, int32_t *out_ld3) {
    int p3 = p0_le_def_at(def_idx, v, use_pos);
    if (p3 < 0) return false;
    const P0Inst *o3 = &fn->insts[p3];
    if (o3->op != P0_OR || o3->src0 < 0 || o3->src1 < 0) return false;
    int32_t ld3 = -1, rem2 = -1;
    if (p0_match_le32_byte(fn, def_idx, o3->src1, p3, 24, &ld3)) rem2 = o3->src0;
    else if (p0_match_le32_byte(fn, def_idx, o3->src0, p3, 24, &ld3)) rem2 = o3->src1;
    else return false;

    int p2 = p0_le_def_at(def_idx, rem2, p3);
    if (p2 < 0) return false;
    const P0Inst *o2 = &fn->insts[p2];
    if (o2->op != P0_OR || o2->src0 < 0 || o2->src1 < 0) return false;
    int32_t ld2 = -1, rem1 = -1;
    if (p0_match_le32_byte(fn, def_idx, o2->src1, p2, 16, &ld2)) rem1 = o2->src0;
    else if (p0_match_le32_byte(fn, def_idx, o2->src0, p2, 16, &ld2)) rem1 = o2->src1;
    else return false;

    int p1 = p0_le_def_at(def_idx, rem1, p2);
    if (p1 < 0) return false;
    const P0Inst *o1 = &fn->insts[p1];
    if (o1->op != P0_OR || o1->src0 < 0 || o1->src1 < 0) return false;
    int32_t ld1 = -1, ld0 = -1;
    if (p0_match_le32_byte(fn, def_idx, o1->src1, p1, 8, &ld1) && p0_match_le32_byte(fn, def_idx, o1->src0, p1, 0, &ld0)) {
        /* matched */
    } else if (p0_match_le32_byte(fn, def_idx, o1->src0, p1, 8, &ld1) && p0_match_le32_byte(fn, def_idx, o1->src1, p1, 0, &ld0)) {
        /* matched */
    } else return false;

    const P0Inst *l0 = &fn->insts[ld0], *l1 = &fn->insts[ld1], *l2 = &fn->insts[ld2], *l3 = &fn->insts[ld3];
    if (l0->op != l1->op || l0->op != l2->op || l0->op != l3->op) return false;
    if (l0->src0 != l1->src0 || l0->src0 != l2->src0 || l0->src0 != l3->src0) return false;
    if (l0->op == P0_LOAD_IDX && (l0->src1 != l1->src1 || l0->src1 != l2->src1 || l0->src1 != l3->src1)) return false;
    if (l1->imm != l0->imm + 1 || l2->imm != l0->imm + 2 || l3->imm != l0->imm + 3) return false;

    *out_ld0 = ld0; *out_ld1 = ld1; *out_ld2 = ld2; *out_ld3 = ld3;
    return true;
}

static bool p0_pass_le_idioms(P0Func *fn) {
    int nv = fn->vreg_count;
    if (nv <= 0 || fn->inst_count < 6) return false;

    int *def_idx = (int *)malloc((size_t)nv * sizeof(int));
    for (int v = 0; v < nv; v++) def_idx[v] = -1;
    P0TouchedSet touched;
    touched_init(&touched, nv);

    bool changed = false;
    bool *replaced_ld = (bool *)calloc((size_t)fn->inst_count, sizeof(bool));
    int last_mem_mod = -1;

    /* Track recent 1-byte stores for LE32 store combining */
    int st_pos[4];
    int nst = 0;

    for (int i = 0; i < fn->inst_count; i++) {
        P0Inst *in = &fn->insts[i];
        if (in->dead) continue;

        if (in->op == P0_LABEL || in->op == P0_BR || in->op == P0_CBR_ZERO ||
            in->op == P0_CBR_NONZERO || in->op == P0_CBR_CMP || in->op == P0_CBR_CMP_IMM ||
            in->op == P0_CBR_F32 || in->op == P0_CALL || in->op == P0_RET) {
            for (int j = 0; j < touched.count; j++) def_idx[touched.vregs[j]] = -1;
            touched_clear(&touched);
            last_mem_mod = i;
            nst = 0;
            continue;
        }

        /* 1. LE64 load: OR(SHL_IMM(hi_le32 [& 0xffffffff], 32), lo_le32 [& 0xffffffff]) */
        if (in->op == P0_OR && in->dst >= 0 && in->src0 >= 0 && in->src1 >= 0) {
            int32_t hi_sh = -1, lo_v = -1;
            int hi_sh_pos = -1; /* position of the SHL_IMM 32, where hi_sh is read */
            if (def_idx[in->src0] >= 0 && fn->insts[def_idx[in->src0]].op == P0_SHL_IMM &&
                fn->insts[def_idx[in->src0]].imm == 32) {
                hi_sh_pos = def_idx[in->src0];
                hi_sh = fn->insts[hi_sh_pos].src0; lo_v = in->src1;
            } else if (def_idx[in->src1] >= 0 && fn->insts[def_idx[in->src1]].op == P0_SHL_IMM &&
                       fn->insts[def_idx[in->src1]].imm == 32) {
                hi_sh_pos = def_idx[in->src1];
                hi_sh = fn->insts[hi_sh_pos].src0; lo_v = in->src0;
            }
            if (hi_sh >= 0 && lo_v >= 0) {
                int32_t hi_base = p0_strip_mask(fn, def_idx, hi_sh, 0xFFFFFFFFLL, hi_sh_pos);
                int32_t lo_base = p0_strip_mask(fn, def_idx, lo_v, 0xFFFFFFFFLL, i);
                int32_t a0, a1, a2, a3, b0, b1, b2, b3;
                if (hi_base >= 0 && lo_base >= 0 &&
                    p0_match_le32_or(fn, def_idx, lo_base, i, &a0, &a1, &a2, &a3) &&
                    p0_match_le32_or(fn, def_idx, hi_base, i, &b0, &b1, &b2, &b3)) {
                    int all_loads[8] = { a0, a1, a2, a3, b0, b1, b2, b3 };
                    int earliest = a0;
                    for (int k = 1; k < 8; k++)
                        if (all_loads[k] < earliest) earliest = all_loads[k];
                    const P0Inst *la = &fn->insts[a0], *lb = &fn->insts[b0];
                    if (earliest > last_mem_mod && la->op == lb->op && la->src0 == lb->src0 &&
                        lb->imm == la->imm + 4 && (la->op == P0_LOAD8 || la->src1 == lb->src1)) {
                        if (la->op == P0_LOAD8 && def_idx[la->src0] < earliest) {
                            in->op = P0_LOAD64; in->src0 = la->src0; in->src1 = -1;
                            in->imm = la->imm; in->aux = 0;
                            replaced_ld[a0] = replaced_ld[a1] = replaced_ld[a2] = replaced_ld[a3] = true;
                            replaced_ld[b0] = replaced_ld[b1] = replaced_ld[b2] = replaced_ld[b3] = true;
                            changed = true;
                        } else if (la->op == P0_LOAD_IDX && la->src1 >= 0 && def_idx[la->src1] >= 0 &&
                                   def_idx[la->src0] < earliest && def_idx[la->src1] < earliest) {
                            const P0Inst *si = &fn->insts[def_idx[la->src1]];
                            if (si->op == P0_SHL_IMM && si->imm == 3 && si->src0 >= 0 &&
                                def_idx[si->src0] < def_idx[la->src1]) {
                                in->op = P0_LOAD_IDX; in->src0 = la->src0; in->src1 = si->src0;
                                in->imm = la->imm; in->aux = 8;
                                replaced_ld[a0] = replaced_ld[a1] = replaced_ld[a2] = replaced_ld[a3] = true;
                                replaced_ld[b0] = replaced_ld[b1] = replaced_ld[b2] = replaced_ld[b3] = true;
                                changed = true;
                            }
                        }
                    }
                }
            }
        }

        /* 2. LE32 load: OR(OR(OR(b0, b1<<8), b2<<16), b3<<24) */
        if (in->op == P0_OR && in->dst >= 0) {
            int32_t ld0, ld1, ld2, ld3;
            int prev_d = def_idx[in->dst];
            def_idx[in->dst] = i;
            if (p0_match_le32_or(fn, def_idx, in->dst, i + 1, &ld0, &ld1, &ld2, &ld3)) {
                int earliest = ld0;
                if (ld1 < earliest) earliest = ld1;
                if (ld2 < earliest) earliest = ld2;
                if (ld3 < earliest) earliest = ld3;
                const P0Inst *l0 = &fn->insts[ld0];
                if (earliest > last_mem_mod && def_idx[l0->src0] < earliest) {
                    if (l0->op == P0_LOAD8) {
                        in->op = P0_LOAD32; in->src0 = l0->src0; in->src1 = -1;
                        in->imm = l0->imm; in->aux = 0;
                        replaced_ld[ld0] = replaced_ld[ld1] = replaced_ld[ld2] = replaced_ld[ld3] = true;
                        changed = true;
                    } else if (l0->op == P0_LOAD_IDX && l0->src1 >= 0 && def_idx[l0->src1] >= 0 &&
                               def_idx[l0->src1] < earliest) {
                        const P0Inst *si = &fn->insts[def_idx[l0->src1]];
                        if (si->op == P0_SHL_IMM && si->imm == 2 && si->src0 >= 0 &&
                            def_idx[si->src0] < def_idx[l0->src1]) {
                            in->op = P0_LOAD_IDX; in->src0 = l0->src0; in->src1 = si->src0;
                            in->imm = l0->imm; in->aux = 4;
                            replaced_ld[ld0] = replaced_ld[ld1] = replaced_ld[ld2] = replaced_ld[ld3] = true;
                            changed = true;
                        }
                    }
                }
            }
            def_idx[in->dst] = prev_d;
        }

        /* 3. LE32 store: 4 consecutive 1-byte stores of v, v>>8, v>>16, v>>24 */
        if (in->op == P0_STORE8 || (in->op == P0_STORE_IDX && in->aux == 1)) {
            last_mem_mod = i;
            if (nst < 4) st_pos[nst++] = i;
            else { st_pos[0] = st_pos[1]; st_pos[1] = st_pos[2]; st_pos[2] = st_pos[3]; st_pos[3] = i; }
            if (nst == 4) {
                P0Inst *s0 = &fn->insts[st_pos[0]], *s1 = &fn->insts[st_pos[1]];
                P0Inst *s2 = &fn->insts[st_pos[2]], *s3 = &fn->insts[st_pos[3]];
                if (s0->op == s1->op && s0->op == s2->op && s0->op == s3->op &&
                    s0->src0 == s1->src0 && s0->src0 == s2->src0 && s0->src0 == s3->src0 &&
                    (s0->op == P0_STORE8 || (s0->src1 == s1->src1 && s0->src1 == s2->src1 && s0->src1 == s3->src1)) &&
                    s1->imm == s0->imm + 1 && s2->imm == s0->imm + 2 && s3->imm == s0->imm + 3) {
                    int32_t v0 = p0_strip_mask(fn, def_idx, (s0->op == P0_STORE8) ? s0->src1 : s0->src2, 255, st_pos[0]);
                    int32_t v1 = p0_strip_mask(fn, def_idx, (s1->op == P0_STORE8) ? s1->src1 : s1->src2, 255, st_pos[1]);
                    int32_t v2 = p0_strip_mask(fn, def_idx, (s2->op == P0_STORE8) ? s2->src1 : s2->src2, 255, st_pos[2]);
                    int32_t v3 = p0_strip_mask(fn, def_idx, (s3->op == P0_STORE8) ? s3->src1 : s3->src2, 255, st_pos[3]);
                    /* The shifts must read the same v0 that byte 0 stores: v0 not reassigned after them. */
                    bool v_ok = (v0 >= 0 && v1 >= 0 && v2 >= 0 && v3 >= 0 &&
                                 def_idx[v1] >= 0 && def_idx[v2] >= 0 && def_idx[v3] >= 0 &&
                                 def_idx[v0] < def_idx[v1] && def_idx[v0] < def_idx[v2] && def_idx[v0] < def_idx[v3]);
                    if (v_ok) {
                        const P0Inst *d1 = &fn->insts[def_idx[v1]];
                        const P0Inst *d2 = &fn->insts[def_idx[v2]];
                        const P0Inst *d3 = &fn->insts[def_idx[v3]];
                        bool sh_ok = ((d1->op == P0_LSHR_IMM || d1->op == P0_ASHR_IMM) && d1->imm == 8  && d1->src0 == v0 &&
                                      (d2->op == P0_LSHR_IMM || d2->op == P0_ASHR_IMM) && d2->imm == 16 && d2->src0 == v0 &&
                                      (d3->op == P0_LSHR_IMM || d3->op == P0_ASHR_IMM) && d3->imm == 24 && d3->src0 == v0);
                        if (sh_ok && def_idx[v0] < st_pos[0] && def_idx[s0->src0] < st_pos[0]) {
                            if (s0->op == P0_STORE8) {
                                s0->dead = true; s1->dead = true; s2->dead = true;
                                s3->op = P0_STORE32; s3->src1 = v0; s3->imm = s0->imm; s3->aux = 0;
                                nst = 0;
                                changed = true;
                            } else if (s0->src1 >= 0 && def_idx[s0->src1] >= 0 && def_idx[s0->src1] < st_pos[0]) {
                                const P0Inst *si = &fn->insts[def_idx[s0->src1]];
                                if (si->op == P0_SHL_IMM && si->imm == 2 && si->src0 >= 0 &&
                                    def_idx[si->src0] < def_idx[s0->src1]) {
                                    s0->dead = true; s1->dead = true; s2->dead = true;
                                    s3->src1 = si->src0; s3->src2 = v0; s3->imm = s0->imm; s3->aux = 4;
                                    nst = 0;
                                    changed = true;
                                }
                            }
                        }
                    }
                }
            }
        } else if (!p0_op_is_pure(in->op) && in->op != P0_BOUNDS_CHK &&
                   in->op != P0_LOAD8 && in->op != P0_LOAD16 && in->op != P0_LOAD32 &&
                   in->op != P0_LOAD64 && in->op != P0_LOAD_IDX) {
            last_mem_mod = i;
            nst = 0;
        }

        if (in->dst >= 0) {
            def_idx[in->dst] = i;
            touched_add(&touched, in->dst);
        }
    }

    touched_free(&touched);
    free(def_idx);
    if (changed) {
        /* First kill dead shift/or chains, then drop any now-unused replaced byte loads */
        int *uses = (int *)calloc((size_t)nv, sizeof(int));
        for (int iter = 0; iter < 12; iter++) {
            memset(uses, 0, (size_t)nv * sizeof(int));
            for (int i = 0; i < fn->inst_count; i++) {
                const P0Inst *in = &fn->insts[i];
                if (in->dead) continue;
                if (in->src0 >= 0) uses[in->src0]++;
                if (in->src1 >= 0) uses[in->src1]++;
                if (in->src2 >= 0) uses[in->src2]++;
                if (in->op == P0_CALL) {
                    for (int a = 0; a < (int)in->imm && a < P0_MAX_CALL_ARGS; a++)
                        if (in->call_args[a] >= 0) uses[in->call_args[a]]++;
                }
            }
            bool killed = false;
            for (int i = 0; i < fn->inst_count; i++) {
                P0Inst *in = &fn->insts[i];
                if (in->dead || in->dst < 0 || uses[in->dst] != 0) continue;
                if (p0_op_is_pure(in->op) || replaced_ld[i]) {
                    in->dead = true;
                    killed = true;
                }
            }
            if (!killed) break;
        }
        free(uses);
    }
    free(replaced_ld);
    return changed;
}

/* ============================================================================
 * Pass 7: Dead Code Elimination (DCE)
 * ============================================================================ */

static void p0_pass_dce(P0Func *fn) {
    /* 0. Eliminate unreachable basic blocks (e.g. dead branches after constant branch folding) */
    if (fn->inst_count > 0) {
        int nl = fn->label_count;
        int *lbl_pos = p0_label_positions(fn);
        bool *reach = (bool *)calloc((size_t)fn->inst_count, sizeof(bool));
        int *q = (int *)malloc((size_t)fn->inst_count * sizeof(int));
        int qh = 0, qt = 0;
        int first = 0;
        while (first < fn->inst_count && fn->insts[first].dead) first++;
        if (first < fn->inst_count) { reach[first] = true; q[qt++] = first; }
        while (qh < qt) {
            int pos = q[qh++];
            for (int i = pos; i < fn->inst_count; i++) {
                const P0Inst *in = &fn->insts[i];
                if (in->dead) continue;
                if (i != pos && reach[i]) break;
                reach[i] = true;
                int32_t bl = p0_branch_label(in);
                if (bl >= 0 && bl < nl && lbl_pos[bl] >= 0 && !reach[lbl_pos[bl]]) {
                    reach[lbl_pos[bl]] = true;
                    q[qt++] = lbl_pos[bl];
                }
                if (in->op == P0_BR || in->op == P0_RET) break;
            }
        }
        for (int i = 0; i < fn->inst_count; i++) {
            if (!fn->insts[i].dead && !reach[i]) fn->insts[i].dead = true;
        }
        free(q);
        free(reach);
        free(lbl_pos);
    }

    int nv = fn->vreg_count;
    if (nv <= 0) return;
    int *uses = (int *)calloc((size_t)nv, sizeof(int));

    for (int iter = 0; iter < 6; iter++) {
        memset(uses, 0, (size_t)nv * sizeof(int));
        for (int i = 0; i < fn->inst_count; i++) {
            const P0Inst *in = &fn->insts[i];
            if (in->dead) continue;
            if (in->src0 >= 0) uses[in->src0]++;
            if (in->src1 >= 0) uses[in->src1]++;
            if (in->src2 >= 0) uses[in->src2]++;
            if (in->op == P0_CALL || in->op == P0_GPU_MMA) {
                for (int a = 0; a < (int)in->imm && a < P0_MAX_CALL_ARGS; a++) {
                    if (in->call_args[a] >= 0) uses[in->call_args[a]]++;
                }
            }
        }
        bool killed = false;
        for (int i = 0; i < fn->inst_count; i++) {
            P0Inst *in = &fn->insts[i];
            if (in->dead) continue;
            if (p0_op_is_pure(in->op) && in->dst >= 0 && uses[in->dst] == 0) {
                in->dead = true;
                killed = true;
            }
        }
        if (!killed) break;
    }
    free(uses);
    /* Eliminate unreferenced P0_LABELs so basic-block passes merge across eliminated loops/branches */
    if (fn->label_count > 0) {
        bool *lbl_used = (bool *)calloc((size_t)fn->label_count, sizeof(bool));
        for (int i = 0; i < fn->inst_count; i++) {
            const P0Inst *in = &fn->insts[i];
            if (in->dead) continue;
            int32_t bl = p0_branch_label(in);
            if (bl >= 0 && bl < fn->label_count) lbl_used[bl] = true;
        }
        for (int i = 0; i < fn->inst_count; i++) {
            P0Inst *in = &fn->insts[i];
            if (!in->dead && in->op == P0_LABEL && in->aux >= 0 && in->aux < fn->label_count && !lbl_used[in->aux]) {
                in->dead = true;
            }
        }
        free(lbl_used);
    }
}

/* ============================================================================
 * Pass 7b: Loop Rotation (turn `hdr: cmp iv, N; jge exit; body; jmp hdr; exit:`
 *          into `hdr: body; cmp iv, N; jl hdr; exit:` when init_v < N is known)
 * ============================================================================ */

static void p0_pass_rotate_loops(P0Func *fn) {
    if (fn->label_count <= 0 || fn->inst_count <= 4) return;
    int *lbl_pos = p0_label_positions(fn);
    for (int i = 0; i < fn->inst_count; i++) {
        if (fn->insts[i].dead || fn->insts[i].op != P0_BR) continue;
        int hdr = p0_natural_loop_header(fn, lbl_pos, i);
        if (hdr < 0) continue;
        int cond = p0_next_live(fn, hdr);
        if (cond < 0 || cond >= i) continue;
        P0Inst *ci = &fn->insts[cond];
        if (ci->op != P0_CBR_CMP && ci->op != P0_CBR_CMP_IMM) continue;

        int32_t hdr_lbl = fn->insts[hdr].aux;
        int32_t exit_lbl = p0_cbr_label(ci->aux);
        if (!p0_cbr_label_fits(hdr_lbl) || exit_lbl < 0 || exit_lbl >= fn->label_count) continue;
        if (p0_next_live(fn, i) != lbl_pos[exit_lbl]) continue;

        /* Verify hdr_lbl is targeted ONLY by back-edge `i` (straight-line entry, no continue to hdr) */
        int hdr_refs = 0;
        for (int j = 0; j < fn->inst_count; j++) {
            if (!fn->insts[j].dead && p0_branch_label(&fn->insts[j]) == hdr_lbl) hdr_refs++;
        }
        if (hdr_refs != 1) continue;

        /* Check for 2-guard loop header: hdr: CBR c1 -> exit; CBR c2 -> exit; body; BR hdr; exit: */
        int cond2 = p0_next_live(fn, cond);
        bool two_guard = (cond2 >= 0 && cond2 < i &&
                          (fn->insts[cond2].op == P0_CBR_CMP || fn->insts[cond2].op == P0_CBR_CMP_IMM) &&
                          p0_cbr_label(fn->insts[cond2].aux) == exit_lbl);
        if (two_guard) {
            /* Rotate 2-guard loop: move hdr after cond2; replace BR hdr with [c1 -> exit; invert(c2) -> hdr] */
            P0Inst c1 = *ci;
            P0Inst c2 = fn->insts[cond2];
            P0Inst lbl_inst = fn->insts[hdr];
            fn->insts[hdr] = c1;
            fn->insts[cond] = c2;
            fn->insts[cond2] = lbl_inst;
            lbl_pos[hdr_lbl] = cond2;
            P0Inst back2 = c2;
            back2.aux = p0_cbr_aux(p0_invert_cc(p0_cbr_cc(c2.aux)), hdr_lbl);
            /* Insert c1 before back2 at index i */
            if (fn->inst_count + 1 >= fn->inst_cap) {
                fn->inst_cap = fn->inst_cap ? fn->inst_cap * 2 : 128;
                fn->insts = (P0Inst *)realloc(fn->insts, (size_t)fn->inst_cap * sizeof(P0Inst));
            }
            memmove(&fn->insts[i + 2], &fn->insts[i + 1], (size_t)(fn->inst_count - (i + 1)) * sizeof(P0Inst));
            fn->inst_count++;
            fn->insts[i] = c1;
            fn->insts[i + 1] = back2;
            /* Refresh lbl_pos after shift */
            free(lbl_pos);
            lbl_pos = p0_label_positions(fn);
            i++;
            continue;
        }

        P0CmpOp back_cc = p0_invert_cc(p0_cbr_cc(ci->aux));
        P0Inst back_cond = *ci;
        back_cond.aux = p0_cbr_aux(back_cc, hdr_lbl);

        /* If statically known to execute >= 1 time (counted loop with init_v < N), drop the entry guard */
        int64_t init_v = 0;
        if (ci->op == P0_CBR_CMP_IMM && p0_cbr_cc(ci->aux) == P0_CC_GE &&
            p0_iv_init_const(fn, hdr, ci->src0, &init_v) && init_v < ci->imm) {
            ci->dead = true;
            fn->insts[i] = back_cond;
        } else {
            /* General loop rotation: guard before hdr, conditional back-edge at bottom */
            P0Inst lbl_inst = fn->insts[hdr];
            fn->insts[hdr] = *ci;
            fn->insts[cond] = lbl_inst;
            fn->insts[i] = back_cond;
            lbl_pos[hdr_lbl] = cond;
        }
    }
    free(lbl_pos);
}

/* ============================================================================
 * Pass 7c: 2-Lane f32 SLP Vectorization (vmovsd / vaddps / vsubps / vmulps / vmovlps)
 * ============================================================================ */

/* True if a live instruction strictly between positions from and to writes v. */
static bool p0_redefined_between(const P0Func *fn, int32_t v, int from, int to) {
    for (int k = from + 1; k < to; k++) {
        const P0Inst *in = &fn->insts[k];
        if (!in->dead && in->dst == v) return true;
    }
    return false;
}

static int p0_scalar_store_width(P0Op op) {
    switch (op) {
        case P0_STORE8:  return 1;
        case P0_STORE16: return 2;
        case P0_STORE32: return 4;
        case P0_STORE64: return 8;
        default:         return 0;
    }
}

/* Can the STORE32 `first` (at index i) be delayed to index j, where it is merged with its
 * lane-1 partner into one 8-byte store?  Every memory access in between must provably not
 * touch the 4 bytes `first` writes: loads block it, as do stores through a different base.
 * An intervening store may itself be merged with a neighbour, so its range is widened by
 * 4 bytes each way. */
static bool p0_slp_store_can_sink(const P0Func *fn, int i, int j) {
    const P0Inst *first = &fn->insts[i];
    for (int k = i + 1; k < j; k++) {
        const P0Inst *x = &fn->insts[k];
        if (x->dead) continue;
        if (x->dst == first->src0) return false;
        if (p0_op_is_pure(x->op)) continue;
        int width = p0_scalar_store_width(x->op);
        if (width == 0 || x->src0 != first->src0) return false;
        int64_t x_lo = x->imm - 4, x_hi = x->imm + width + 4;
        if (x_lo < first->imm + 4 && first->imm < x_hi) return false;
    }
    return true;
}

static void p0_pass_slp_2xf32(P0Func *fn) {
    int nv = fn->vreg_count;
    if (nv <= 0 || fn->inst_count < 10) return;

    int *def_cnt = (int *)calloc((size_t)nv, sizeof(int));
    int *uses = (int *)calloc((size_t)nv, sizeof(int));
    for (int i = 0; i < fn->inst_count; i++) {
        const P0Inst *in = &fn->insts[i];
        if (in->dead) continue;
        if (in->dst >= 0 && in->dst < nv) def_cnt[in->dst]++;
        if (in->src0 >= 0 && in->src0 < nv) uses[in->src0]++;
        if (in->src1 >= 0 && in->src1 < nv) uses[in->src1]++;
        if (in->src2 >= 0 && in->src2 < nv) uses[in->src2]++;
        if (in->op == P0_CALL) {
            for (int a = 0; a < (int)in->imm && a < P0_MAX_CALL_ARGS; a++)
                if (in->call_args[a] >= 0 && in->call_args[a] < nv) uses[in->call_args[a]]++;
        }
    }

    typedef struct {
        int kind; /* 0 = LOAD, 1 = ALU */
        int i0, i1;
        int32_t v0, v1;
        int32_t vec_v;
        P0Op vop;
        int op0_pair; /* >=0: pair idx; -1: splat; -2: pack */
        int op1_pair;
        int32_t op0_a, op0_b;
        int32_t op1_a, op1_b;
    } SlpPair;

    typedef struct {
        int st0, st1;
        int pair_idx;
        int32_t base;
        int64_t disp;
    } SlpStore;

    typedef struct {
        int idx;
        int pair_idx;
    } SlpHadd;

    bool any_changed = false;
    P0Inst *out = (P0Inst *)malloc((size_t)(fn->inst_count + 128) * sizeof(P0Inst));
    int cap = fn->inst_count + 128;
    int oc = 0;

    int bb_start = 0;
    while (bb_start < fn->inst_count) {
        int bb_end = bb_start;
        while (bb_end < fn->inst_count) {
            const P0Inst *in = &fn->insts[bb_end];
            if (!in->dead && bb_end > bb_start &&
                (in->op == P0_LABEL || in->op == P0_BR || in->op == P0_CALL || in->op == P0_RET ||
                 in->op == P0_CBR_ZERO || in->op == P0_CBR_NONZERO ||
                 in->op == P0_CBR_CMP || in->op == P0_CBR_CMP_IMM || in->op == P0_CBR_F32)) {
                break;
            }
            bb_end++;
            if (!in->dead &&
                (in->op == P0_BR || in->op == P0_CALL || in->op == P0_RET ||
                 in->op == P0_CBR_ZERO || in->op == P0_CBR_NONZERO ||
                 in->op == P0_CBR_CMP || in->op == P0_CBR_CMP_IMM || in->op == P0_CBR_F32)) {
                break;
            }
        }

        int bb_len = bb_end - bb_start;
        bool did_bb = false;
        if (bb_len >= 8 && bb_len <= 256) {
            /* Split BB-local reassigned vregs (all defs & uses strictly inside [bb_start, bb_end)) into SSA */
            int32_t bb_vregs[256];
            int bb_nv = 0;
            int bb_d[256], bb_u[256];
            for (int i = bb_start; i < bb_end; i++) {
                const P0Inst *in = &fn->insts[i];
                if (in->dead) continue;
                int32_t vs[4] = { in->dst, in->src0, in->src1, in->src2 };
                for (int k = 0; k < 4; k++) {
                    int32_t v = vs[k];
                    if (v < 0 || v >= nv || def_cnt[v] <= 1) continue;
                    int f = -1;
                    for (int m = 0; m < bb_nv; m++) if (bb_vregs[m] == v) { f = m; break; }
                    if (f < 0 && bb_nv < 256) { f = bb_nv++; bb_vregs[f] = v; bb_d[f] = 0; bb_u[f] = 0; }
                    if (f >= 0) { if (k == 0) bb_d[f]++; else bb_u[f]++; }
                }
            }
            for (int m = 0; m < bb_nv; m++) {
                int32_t v = bb_vregs[m];
                if (bb_d[m] == def_cnt[v] && bb_u[m] == uses[v]) {
                    /* Ensure v is defined before its first use in this BB: in a single-BB loop,
                     * a use before the first def reads the value carried from the previous iteration. */
                    bool use_before_def = false;
                    for (int i = bb_start; i < bb_end; i++) {
                        const P0Inst *in = &fn->insts[i];
                        if (in->dead) continue;
                        if (in->src0 == v || in->src1 == v || in->src2 == v) {
                            use_before_def = true;
                            break;
                        }
                        if (in->op == P0_CALL) {
                            for (int a = 0; a < (int)in->imm && a < P0_MAX_CALL_ARGS; a++)
                                if (in->call_args[a] == v) { use_before_def = true; break; }
                            if (use_before_def) break;
                        }
                        if (in->dst == v) break;
                    }
                    if (use_before_def) continue;
                    int old_nv = nv;
                    int32_t cur = v;
                    bool seen_def = false;
                    for (int i = bb_start; i < bb_end; i++) {
                        P0Inst *in = &fn->insts[i];
                        if (in->dead) continue;
                        if (seen_def) {
                            if (in->src0 == v) in->src0 = cur;
                            if (in->src1 == v) in->src1 = cur;
                            if (in->src2 == v) in->src2 = cur;
                        }
                        if (in->dst == v) {
                            if (seen_def) {
                                cur = p0_new_vreg(fn, false);
                                in->dst = cur;
                            } else {
                                seen_def = true;
                            }
                        }
                    }
                    if (fn->vreg_count > nv) {
                        def_cnt = (int *)realloc(def_cnt, (size_t)fn->vreg_count * sizeof(int));
                        uses = (int *)realloc(uses, (size_t)fn->vreg_count * sizeof(int));
                        for (int x = nv; x < fn->vreg_count; x++) { def_cnt[x] = 0; uses[x] = 0; }
                        nv = fn->vreg_count;
                    }
                    def_cnt[v] = 0; uses[v] = 0;
                    for (int i = bb_start; i < bb_end; i++) {
                        const P0Inst *in = &fn->insts[i];
                        if (in->dead) continue;
                        if (in->dst == v || in->dst >= old_nv) def_cnt[in->dst]++;
                        if (in->src0 == v || in->src0 >= old_nv) uses[in->src0]++;
                        if (in->src1 == v || in->src1 >= old_nv) uses[in->src1]++;
                        if (in->src2 == v || in->src2 >= old_nv) uses[in->src2]++;
                    }
                }
            }

            SlpPair pairs[32];
            int np = 0;
            bool inst_paired[256];
            memset(inst_paired, 0, sizeof(inst_paired));

            /* Step A: Seed adjacent LOAD32(base, disp) + LOAD32(base, disp+4) pairs */
            for (int i = bb_start; i < bb_end && np < 32; i++) {
                const P0Inst *a = &fn->insts[i];
                if (a->dead || inst_paired[i - bb_start]) continue;
                if (a->op != P0_LOAD32 || a->aux != 0 || a->dst < 0 || a->src0 < 0) continue;
                if (def_cnt[a->dst] != 1) continue;
                for (int j = i + 1; j < bb_end; j++) {
                    const P0Inst *b = &fn->insts[j];
                    if (b->dead) continue;
                    if (p0_op_is_store(b->op)) break;
                    if (b->dst == a->src0) break; /* base reassigned: lane 1 reads a different address */
                    if (inst_paired[j - bb_start]) continue;
                    if (b->op == P0_LOAD32 && b->aux == 0 && b->dst >= 0 && b->src0 == a->src0 &&
                        b->imm == a->imm + 4 && def_cnt[b->dst] == 1 && b->dst != a->dst) {
                        /* Only pair two adjacent loads if they share a float consumer opcode (avoids false pairs like (spd, tx)) */
                        bool share_op = false;
                        for (int u0 = i + 1; u0 < bb_end && !share_op; u0++) {
                            const P0Inst *c0 = &fn->insts[u0];
                            if (c0->dead) continue;
                            if (c0->op != P0_F32_ADD && c0->op != P0_F32_SUB && c0->op != P0_F32_MUL && c0->op != P0_F32_DIV) continue;
                            if (c0->src0 != a->dst && c0->src1 != a->dst) continue;
                            for (int u1 = i + 1; u1 < bb_end; u1++) {
                                const P0Inst *c1 = &fn->insts[u1];
                                if (c1->dead || u1 == u0 || c1->op != c0->op) continue;
                                if (c1->src0 == b->dst || c1->src1 == b->dst) { share_op = true; break; }
                            }
                        }
                        if (!share_op) continue;
                        pairs[np].kind = 0;
                        pairs[np].i0 = i; pairs[np].i1 = j;
                        pairs[np].v0 = a->dst; pairs[np].v1 = b->dst;
                        pairs[np].vec_v = -1;
                        pairs[np].vop = P0_VF32X2_LOAD;
                        pairs[np].op0_pair = -3; pairs[np].op1_pair = -3;
                        inst_paired[i - bb_start] = true;
                        inst_paired[j - bb_start] = true;
                        np++;
                        break;
                    }
                }
            }

            /* Step B: Propagate pairs through F32_ADD / SUB / MUL / DIV */
            int n_alu = 0;
            for (int round = 0; round < 16 && np > 0 && np < 32; round++) {
                bool added = false;
                for (int i = bb_start; i < bb_end && np < 32; i++) {
                    const P0Inst *a = &fn->insts[i];
                    if (a->dead || inst_paired[i - bb_start]) continue;
                    if (a->op != P0_F32_ADD && a->op != P0_F32_SUB && a->op != P0_F32_MUL && a->op != P0_F32_DIV) continue;
                    if (a->dst < 0 || a->src0 < 0 || a->src1 < 0 || def_cnt[a->dst] != 1) continue;
                    for (int j = i + 1; j < bb_end; j++) {
                        const P0Inst *b = &fn->insts[j];
                        if (b->dead || inst_paired[j - bb_start] || b->op != a->op) continue;
                        if (b->dst < 0 || b->src0 < 0 || b->src1 < 0 || def_cnt[b->dst] != 1 || b->dst == a->dst) continue;
                        /* Check operand pairing (normal or swapped for commutative ADD/MUL) */
                        int p0 = -3, p1 = -3;
                        int32_t a0 = a->src0, b0 = b->src0, a1 = a->src1, b1 = b->src1;
                        for (int sw = 0; sw < ((a->op == P0_F32_ADD || a->op == P0_F32_MUL) ? 2 : 1); sw++) {
                            int32_t ta0 = a->src0, tb0 = (sw == 0) ? b->src0 : b->src1;
                            int32_t ta1 = a->src1, tb1 = (sw == 0) ? b->src1 : b->src0;
                            int tp0 = -2, tp1 = -2;
                            if (ta0 == tb0) tp0 = -1;
                            else {
                                for (int q = 0; q < np; q++) {
                                    if (pairs[q].v0 == ta0 && pairs[q].v1 == tb0) { tp0 = q; break; }
                                }
                            }
                            if (ta1 == tb1) tp1 = -1;
                            else {
                                for (int q = 0; q < np; q++) {
                                    if (pairs[q].v0 == ta1 && pairs[q].v1 == tb1) { tp1 = q; break; }
                                }
                            }
                            if (tp0 >= 0 || tp1 >= 0) {
                                p0 = tp0; p1 = tp1;
                                a0 = ta0; b0 = tb0; a1 = ta1; b1 = tb1;
                                break;
                            }
                        }
                        if (p0 == -3) continue;
                        /* The vector op is emitted at lane 1 (j), so lane 0's splat/packed scalar
                         * operands are read there too; they must still hold lane 0's values. */
                        if ((p0 < 0 && p0_redefined_between(fn, a0, i, j)) ||
                            (p1 < 0 && p0_redefined_between(fn, a1, i, j))) continue;
                        /* Ensure no paired operand is itself a single-lane scalar from another pair */
                        bool conflict = false;
                        if (p0 == -2) {
                            for (int q = 0; q < np; q++)
                                if (pairs[q].v0 == a0 || pairs[q].v1 == a0 || pairs[q].v0 == b0 || pairs[q].v1 == b0) conflict = true;
                        }
                        if (p1 == -2) {
                            for (int q = 0; q < np; q++)
                                if (pairs[q].v0 == a1 || pairs[q].v1 == a1 || pairs[q].v0 == b1 || pairs[q].v1 == b1) conflict = true;
                        }
                        if (conflict) continue;

                        pairs[np].kind = 1;
                        pairs[np].i0 = i; pairs[np].i1 = j;
                        pairs[np].v0 = a->dst; pairs[np].v1 = b->dst;
                        pairs[np].vec_v = -1;
                        pairs[np].vop = (a->op == P0_F32_ADD) ? P0_VF32X2_ADD :
                                        (a->op == P0_F32_SUB) ? P0_VF32X2_SUB :
                                        (a->op == P0_F32_MUL) ? P0_VF32X2_MUL : P0_VF32X2_DIV;
                        pairs[np].op0_pair = p0; pairs[np].op1_pair = p1;
                        pairs[np].op0_a = a0; pairs[np].op0_b = b0;
                        pairs[np].op1_a = a1; pairs[np].op1_b = b1;
                        inst_paired[i - bb_start] = true;
                        inst_paired[j - bb_start] = true;
                        np++;
                        n_alu++;
                        added = true;
                        break;
                    }
                }
                if (!added) break;
            }

            if (n_alu >= 3) {
                /* Match HADD (F32_ADD of a pair's two lanes) and adjacent STORE32 pairs */
                SlpHadd hadds[16];
                int nhadd = 0;
                SlpStore stores[16];
                int nst = 0;
                bool st_used[256];
                memset(st_used, 0, sizeof(st_used));
                int v_consumed[32][2];
                memset(v_consumed, 0, sizeof(v_consumed));

                /* Count uses consumed by paired ALU ops */
                for (int q = 0; q < np; q++) {
                    if (pairs[q].kind != 1) continue;
                    if (pairs[q].op0_pair >= 0) { v_consumed[pairs[q].op0_pair][0]++; v_consumed[pairs[q].op0_pair][1]++; }
                    if (pairs[q].op1_pair >= 0) { v_consumed[pairs[q].op1_pair][0]++; v_consumed[pairs[q].op1_pair][1]++; }
                }
                /* Match HADD */
                for (int i = bb_start; i < bb_end && nhadd < 16; i++) {
                    const P0Inst *in = &fn->insts[i];
                    if (in->dead || inst_paired[i - bb_start] || in->op != P0_F32_ADD) continue;
                    for (int q = 0; q < np; q++) {
                        if ((in->src0 == pairs[q].v0 && in->src1 == pairs[q].v1) ||
                            (in->src0 == pairs[q].v1 && in->src1 == pairs[q].v0)) {
                            hadds[nhadd].idx = i;
                            hadds[nhadd].pair_idx = q;
                            nhadd++;
                            v_consumed[q][0]++;
                            v_consumed[q][1]++;
                            break;
                        }
                    }
                }
                /* Match adjacent STORE32 pairs */
                for (int i = bb_start; i < bb_end && nst < 16; i++) {
                    const P0Inst *a = &fn->insts[i];
                    if (a->dead || st_used[i - bb_start] || a->op != P0_STORE32 || a->src0 < 0 || a->src1 < 0) continue;
                    for (int j = i + 1; j < bb_end; j++) {
                        const P0Inst *b = &fn->insts[j];
                        if (b->dead) continue;
                        if (p0_op_is_load(b->op)) break;
                        if (st_used[j - bb_start]) continue;
                        if (b->op == P0_STORE32 && b->src0 == a->src0 && b->imm == a->imm + 4 &&
                            p0_slp_store_can_sink(fn, i, j)) {
                            for (int q = 0; q < np; q++) {
                                if (a->src1 == pairs[q].v0 && b->src1 == pairs[q].v1) {
                                    stores[nst].st0 = i; stores[nst].st1 = j;
                                    stores[nst].pair_idx = q;
                                    stores[nst].base = a->src0; stores[nst].disp = a->imm;
                                    nst++;
                                    st_used[i - bb_start] = true;
                                    st_used[j - bb_start] = true;
                                    v_consumed[q][0]++;
                                    v_consumed[q][1]++;
                                    break;
                                }
                            }
                            if (st_used[i - bb_start]) break;
                        }
                    }
                }

                /* Verify every paired scalar vreg has ZERO unconsumed scalar uses */
                bool all_consumed = true;
                for (int q = 0; q < np; q++) {
                    if (uses[pairs[q].v0] != v_consumed[q][0] || uses[pairs[q].v1] != v_consumed[q][1]) {
                        all_consumed = false;
                        break;
                    }
                }

                if (all_consumed) {
                    for (int q = 0; q < np; q++) pairs[q].vec_v = p0_new_vreg(fn, false);
                    int32_t splat_src[16], splat_vec[16];
                    int nsplat = 0;

                    for (int i = bb_start; i < bb_end; i++) {
                        const P0Inst *in = &fn->insts[i];
                        if (in->dead) continue;

                        /* A cached splat of a vreg is stale once that vreg is reassigned. */
                        for (int s = 0; s < nsplat; s++) {
                            if (in->dst >= 0 && splat_src[s] == in->dst) {
                                splat_src[s] = splat_src[--nsplat];
                                splat_vec[s] = splat_vec[nsplat];
                                break;
                            }
                        }

                        /* Check if `i` is a paired instruction */
                        int pidx = -1;
                        bool is_second = false;
                        for (int q = 0; q < np; q++) {
                            if (pairs[q].i0 == i) { pidx = q; is_second = false; break; }
                            if (pairs[q].i1 == i) { pidx = q; is_second = true; break; }
                        }
                        if (pidx >= 0) {
                            if (!is_second) continue; /* drop first scalar inst; emit vector at second */
                            if (oc + 6 >= cap) { cap *= 2; out = (P0Inst *)realloc(out, (size_t)cap * sizeof(P0Inst)); }
                            SlpPair *p = &pairs[pidx];
                            if (p->kind == 0) {
                                out[oc++] = p0_at_src_of(p0_make_inst(P0_VF32X2_LOAD, p->vec_v,
                                                                      fn->insts[p->i0].src0, -1,
                                                                      fn->insts[p->i0].imm, 0), in);
                            } else {
                                int32_t s0_v = -1, s1_v = -1;
                                if (p->op0_pair >= 0) {
                                    s0_v = pairs[p->op0_pair].vec_v;
                                } else if (p->op0_pair == -1) {
                                    for (int s = 0; s < nsplat; s++)
                                        if (splat_src[s] == p->op0_a) { s0_v = splat_vec[s]; break; }
                                    if (s0_v < 0) {
                                        s0_v = p0_new_vreg(fn, false);
                                        out[oc++] = p0_at_src_of(p0_make_inst(P0_VF32X2_SPLAT, s0_v, p->op0_a, -1, 0, 0), in);
                                        if (nsplat < 16) { splat_src[nsplat] = p->op0_a; splat_vec[nsplat] = s0_v; nsplat++; }
                                    }
                                } else {
                                    s0_v = p0_new_vreg(fn, false);
                                    out[oc++] = p0_at_src_of(p0_make_inst(P0_VF32X2_PACK, s0_v, p->op0_a, p->op0_b, 0, 0), in);
                                }
                                if (p->op1_pair >= 0) {
                                    s1_v = pairs[p->op1_pair].vec_v;
                                } else if (p->op1_pair == -1) {
                                    for (int s = 0; s < nsplat; s++)
                                        if (splat_src[s] == p->op1_a) { s1_v = splat_vec[s]; break; }
                                    if (s1_v < 0) {
                                        s1_v = p0_new_vreg(fn, false);
                                        out[oc++] = p0_at_src_of(p0_make_inst(P0_VF32X2_SPLAT, s1_v, p->op1_a, -1, 0, 0), in);
                                        if (nsplat < 16) { splat_src[nsplat] = p->op1_a; splat_vec[nsplat] = s1_v; nsplat++; }
                                    }
                                } else {
                                    s1_v = p0_new_vreg(fn, false);
                                    out[oc++] = p0_at_src_of(p0_make_inst(P0_VF32X2_PACK, s1_v, p->op1_a, p->op1_b, 0, 0), in);
                                }
                                out[oc++] = p0_at_src_of(p0_make_inst(p->vop, p->vec_v, s0_v, s1_v, 0, 0), in);
                            }
                            continue;
                        }

                        /* Check HADD */
                        int hidx = -1;
                        for (int h = 0; h < nhadd; h++) if (hadds[h].idx == i) { hidx = h; break; }
                        if (hidx >= 0) {
                            if (oc + 2 >= cap) { cap *= 2; out = (P0Inst *)realloc(out, (size_t)cap * sizeof(P0Inst)); }
                            out[oc++] = p0_at_src_of(p0_make_inst(P0_VF32X2_HADD, in->dst,
                                                                  pairs[hadds[hidx].pair_idx].vec_v, -1, 0, 0), in);
                            continue;
                        }

                        /* Check paired STORE32 */
                        int sidx = -1;
                        bool st_second = false;
                        for (int s = 0; s < nst; s++) {
                            if (stores[s].st0 == i) { sidx = s; st_second = false; break; }
                            if (stores[s].st1 == i) { sidx = s; st_second = true; break; }
                        }
                        if (sidx >= 0) {
                            if (!st_second) continue;
                            if (oc + 2 >= cap) { cap *= 2; out = (P0Inst *)realloc(out, (size_t)cap * sizeof(P0Inst)); }
                            out[oc++] = p0_at_src_of(p0_make_inst(P0_VF32X2_STORE, -1,
                                                                  stores[sidx].base,
                                                                  pairs[stores[sidx].pair_idx].vec_v,
                                                                  stores[sidx].disp, 0), in);
                            continue;
                        }

                        if (oc + 2 >= cap) { cap *= 2; out = (P0Inst *)realloc(out, (size_t)cap * sizeof(P0Inst)); }
                        out[oc++] = *in;
                    }
                    did_bb = true;
                    any_changed = true;
                }
            }
        }

        if (!did_bb) {
            for (int i = bb_start; i < bb_end; i++) {
                if (fn->insts[i].dead) continue;
                if (oc + 2 >= cap) { cap *= 2; out = (P0Inst *)realloc(out, (size_t)cap * sizeof(P0Inst)); }
                out[oc++] = fn->insts[i];
            }
        }
        bb_start = bb_end;
    }

    free(def_cnt);
    free(uses);
    if (any_changed) {
        free(fn->insts);
        fn->insts = out;
        fn->inst_count = oc;
        fn->inst_cap = cap;
    } else {
        free(out);
    }
}

/* ============================================================================
 * Pass 7d: Induction-Variable Pointer Strength Reduction
 *   Turns `p = base + i * C` inside `i = 0; while i < N { ...; i += 1 }` into
 *   `p = base; while i < N { ...; p += C; i += 1 }` (eliminates imul + add!).
 * ============================================================================ */

static void p0_pass_iv_sr(P0Func *fn) {
    int nv = fn->vreg_count;
    int nl = fn->label_count;
    if (nv <= 0 || nl <= 0 || fn->inst_count < 8) return;

    int *lbl_pos = p0_label_positions(fn);
    int *def_cnt = (int *)calloc((size_t)nv, sizeof(int));
    int *uses = (int *)calloc((size_t)nv, sizeof(int));
    for (int i = 0; i < fn->inst_count; i++) {
        const P0Inst *in = &fn->insts[i];
        if (in->dead) continue;
        if (in->dst >= 0 && in->dst < nv) def_cnt[in->dst]++;
        if (in->src0 >= 0 && in->src0 < nv) uses[in->src0]++;
        if (in->src1 >= 0 && in->src1 < nv) uses[in->src1]++;
        if (in->src2 >= 0 && in->src2 < nv) uses[in->src2]++;
        if (in->op == P0_CALL) {
            for (int a = 0; a < (int)in->imm && a < P0_MAX_CALL_ARGS; a++)
                if (in->call_args[a] >= 0 && in->call_args[a] < nv) uses[in->call_args[a]]++;
        }
    }

    for (int i = 0; i < fn->inst_count; i++) {
        P0CountedLoop loop;
        if (!p0_match_counted_loop(fn, lbl_pos, i, &loop)) continue;
        int64_t init_v = 0;
        if (!p0_iv_init_const(fn, loop.hdr, loop.iv, &init_v) || init_v != 0) continue;

        /* Verify hdr_lbl is targeted ONLY by loop.back and no inner continue skips step */
        int32_t hdr_lbl = fn->insts[loop.hdr].aux;
        int hdr_refs = 0;
        for (int j = 0; j < fn->inst_count; j++) {
            if (!fn->insts[j].dead && p0_branch_label(&fn->insts[j]) == hdr_lbl) hdr_refs++;
        }
        if (hdr_refs != 1) continue;

        /* Find trailing `iv = ADD_IMM(iv, 1)` right before loop.back, and verify it's the only write to iv */
        int step = -1;
        for (int k = loop.back - 1; k > loop.cond; k--) {
            if (!fn->insts[k].dead) { step = k; break; }
        }
        if (step < 0 || fn->insts[step].op != P0_ADD_IMM ||
            fn->insts[step].dst != loop.iv || fn->insts[step].src0 != loop.iv || fn->insts[step].imm != 1) continue;
        bool iv_ok = true;
        for (int k = loop.hdr; k < loop.back; k++) {
            if (!fn->insts[k].dead && k != step && fn->insts[k].dst == loop.iv) { iv_ok = false; break; }
        }
        if (!iv_ok) continue;

        /* Find `t = MUL_IMM(iv, C)` (single-def, single-use) + `p = ADD(base, t)` (single-def, base loop-invariant) */
        for (int k = loop.cond + 1; k < step; k++) {
            P0Inst *mi = &fn->insts[k];
            if (mi->dead || mi->op != P0_MUL_IMM || mi->src0 != loop.iv || mi->dst < 0) continue;
            if (def_cnt[mi->dst] != 1 || uses[mi->dst] != 1) continue;
            int64_t stride = mi->imm;
            if (stride <= 0 || !fits_i32(stride)) continue;

            /* Find the sole user `p = ADD(base, t)` right in the same loop before step */
            int add_pos = -1;
            int32_t base_v = -1;
            for (int m = k + 1; m < step; m++) {
                P0Inst *ai = &fn->insts[m];
                if (ai->dead || ai->op != P0_ADD || ai->dst < 0) continue;
                if (ai->src0 == mi->dst || ai->src1 == mi->dst) {
                    int32_t bv = (ai->src0 == mi->dst) ? ai->src1 : ai->src0;
                    if (def_cnt[ai->dst] == 1 && bv >= 0 && bv < nv) {
                        bool bv_inv = true;
                        for (int q = loop.hdr; q < loop.back; q++) {
                            if (!fn->insts[q].dead && fn->insts[q].dst == bv) { bv_inv = false; break; }
                        }
                        if (bv_inv) { add_pos = m; base_v = bv; }
                    }
                    break;
                }
            }
            if (add_pos < 0) continue;
            int32_t ptr_v = fn->insts[add_pos].dst;
            /* Ensure ptr_v is not used outside [loop.hdr, loop.back] */
            bool ptr_local = true;
            for (int q = 0; q < fn->inst_count; q++) {
                if (q >= loop.hdr && q <= loop.back) continue;
                const P0Inst *qi = &fn->insts[q];
                if (qi->dead) continue;
                if (qi->src0 == ptr_v || qi->src1 == ptr_v || qi->src2 == ptr_v) { ptr_local = false; break; }
                if (qi->op == P0_CALL) {
                    for (int a = 0; a < (int)qi->imm && a < P0_MAX_CALL_ARGS; a++)
                        if (qi->call_args[a] == ptr_v) { ptr_local = false; break; }
                }
            }
            if (!ptr_local) continue;

            /* Ensure no branch inside [loop.cond+1, loop.step) jumps past loop.step (all paths hit step) */
            /* Actually: if a branch jumps to loop.step's label, that's fine; we insert ptr += stride right before loop.step! */
            mi->dead = true;
            fn->insts[add_pos].dead = true;
            fn->vreg_is_local[ptr_v] = true;

            /* Insert `ptr_v = MOV(base_v)` before loop.hdr and `ptr_v = ADD_IMM(ptr_v, stride)` after loop.step */
            if (fn->inst_count + 2 >= fn->inst_cap) {
                fn->inst_cap = fn->inst_cap ? fn->inst_cap * 2 : 128;
                fn->insts = (P0Inst *)realloc(fn->insts, (size_t)fn->inst_cap * sizeof(P0Inst));
            }
            /* First insert `ptr_v += stride` right after step */
            int ins2 = step + 1;
            memmove(&fn->insts[ins2 + 1], &fn->insts[ins2], (size_t)(fn->inst_count - ins2) * sizeof(P0Inst));
            fn->inst_count++;
            fn->insts[ins2] = p0_at_src_of(p0_make_inst(P0_ADD_IMM, ptr_v, ptr_v, -1, stride, 0), &fn->insts[step]);

            /* Then insert `ptr_v = MOV(base_v)` right before loop.hdr */
            int ins1 = loop.hdr;
            memmove(&fn->insts[ins1 + 1], &fn->insts[ins1], (size_t)(fn->inst_count - ins1) * sizeof(P0Inst));
            fn->inst_count++;
            fn->insts[ins1] = p0_at_src_of(p0_make_inst(P0_MOV, ptr_v, base_v, -1, 0, 0), &fn->insts[ins1 + 1]);

            free(lbl_pos);
            lbl_pos = p0_label_positions(fn);
            i += 2;
            break; /* one SR per loop per pass is plenty */
        }
    }

    free(def_cnt);
    free(uses);
    free(lbl_pos);
}

/* ============================================================================
 * Branch Simplification (branch-over-BR inversion, range-test folding, bitmask)
 * & Indexed Load/Store Addressing Folding
 * ============================================================================ */

static void p0_pass_branch_simplify(P0Func *fn) {
    /* 1. Invert branch-over-BR: CBR(cc, L_next); BR(L_tgt); LABEL(L_next) -> CBR(!cc, L_tgt) */
    for (int i = 0; i < fn->inst_count; i++) {
        P0Inst *in = &fn->insts[i];
        if (in->dead) continue;
        int j = p0_next_live(fn, i);
        if (j < 0 || fn->insts[j].op != P0_BR) continue;
        int k = p0_next_live(fn, j);
        if (k < 0 || fn->insts[k].op != P0_LABEL) continue;
        int32_t l_skip = fn->insts[k].aux;
        int32_t l_tgt = fn->insts[j].aux;
        if ((in->op == P0_CBR_CMP || in->op == P0_CBR_CMP_IMM) && p0_cbr_label(in->aux) == l_skip) {
            if (p0_cbr_label_fits(l_tgt)) {
                in->aux = p0_cbr_aux(p0_invert_cc(p0_cbr_cc(in->aux)), l_tgt);
                fn->insts[j].dead = true;
            }
        } else if ((in->op == P0_CBR_ZERO || in->op == P0_CBR_NONZERO) && in->aux == l_skip) {
            in->op = (in->op == P0_CBR_ZERO) ? P0_CBR_NONZERO : P0_CBR_ZERO;
            in->aux = l_tgt;
            fn->insts[j].dead = true;
        }
    }

    /* 2. Range-test folding: CBR_CMP_IMM(x < lo, L_f); CBR_CMP_IMM(x > hi, L_f)
     *    -> tmp = ADD_IMM(x, -lo); CBR_CMP_IMM(tmp UGT (hi - lo), L_f) */
    for (int i = 0; i < fn->inst_count; i++) {
        P0Inst *a = &fn->insts[i];
        if (a->dead || a->op != P0_CBR_CMP_IMM) continue;
        int j = p0_next_live(fn, i);
        if (j < 0 || fn->insts[j].op != P0_CBR_CMP_IMM) continue;
        P0Inst *b = &fn->insts[j];
        if (a->src0 != b->src0 || p0_cbr_label(a->aux) != p0_cbr_label(b->aux)) continue;
        P0CmpOp cca = p0_cbr_cc(a->aux), ccb = p0_cbr_cc(b->aux);
        bool a_lo = (cca == P0_CC_LT || cca == P0_CC_LE);
        bool b_hi = (ccb == P0_CC_GT || ccb == P0_CC_GE);
        if (!a_lo || !b_hi) continue;
        int64_t lo = (cca == P0_CC_LT) ? a->imm : (a->imm + 1);
        int64_t hi = (ccb == P0_CC_GT) ? b->imm : (b->imm - 1);
        if (lo <= hi && lo >= -1000000 && hi <= 1000000 && (hi - lo) <= 0x7FFFFFFF) {
            int32_t tmp = p0_new_vreg(fn, false);
            int32_t lf = p0_cbr_label(a->aux);
            int32_t x = a->src0;
            fn->insts[i] = p0_at_src_of(p0_make_inst(P0_ADD_IMM, tmp, x, -1, -lo, 0), &fn->insts[i]);
            fn->insts[j] = p0_at_src_of(p0_make_inst(P0_CBR_CMP_IMM, -1, tmp, -1, hi - lo,
                                                     p0_cbr_aux(P0_CC_UGT, lf)), &fn->insts[j]);
        }
    }

    /* 3. Small-set bitmask folding: 3+ CBR_CMP_IMM(x == c_k, L_t) with 0 <= c_k < 64
     *    -> single P0_CBR_BITMASK(x, mask, L_t) */
    for (int i = 0; i < fn->inst_count; i++) {
        P0Inst *first = &fn->insts[i];
        if (first->dead || first->op != P0_CBR_CMP_IMM) continue;
        if (p0_cbr_cc(first->aux) != P0_CC_EQ || first->imm < 0 || first->imm >= 64) continue;
        int32_t x = first->src0;
        int32_t lt = p0_cbr_label(first->aux);
        uint64_t mask = 1ULL << (unsigned)first->imm;
        int run[64];
        int rcnt = 0;
        run[rcnt++] = i;
        int cur = i;
        while (rcnt < 64) {
            int nxt = p0_next_live(fn, cur);
            if (nxt < 0) break;
            P0Inst *ni = &fn->insts[nxt];
            if (ni->op == P0_CBR_CMP_IMM && ni->src0 == x &&
                p0_cbr_cc(ni->aux) == P0_CC_EQ && p0_cbr_label(ni->aux) == lt &&
                ni->imm >= 0 && ni->imm < 64) {
                mask |= (1ULL << (unsigned)ni->imm);
                run[rcnt++] = nxt;
                cur = nxt;
            } else {
                break;
            }
        }
        /* Check if followed by CBR_CMP_IMM(x != c_last, L_f); LABEL(L_t) */
        int tail = p0_next_live(fn, cur);
        bool absorbed_tail = false;
        int32_t inv_lf = -1;
        if (rcnt >= 2 && tail >= 0 && fn->insts[tail].op == P0_CBR_CMP_IMM &&
            fn->insts[tail].src0 == x && p0_cbr_cc(fn->insts[tail].aux) == P0_CC_NE &&
            fn->insts[tail].imm >= 0 && fn->insts[tail].imm < 64) {
            int after = p0_next_live(fn, tail);
            if (after >= 0 && fn->insts[after].op == P0_LABEL && fn->insts[after].aux == lt) {
                mask |= (1ULL << (unsigned)fn->insts[tail].imm);
                inv_lf = p0_cbr_label(fn->insts[tail].aux);
                fn->insts[tail].dead = true;
                absorbed_tail = true;
            }
        }
        if (rcnt >= 3 || absorbed_tail) {
            int32_t baux = absorbed_tail ? -(inv_lf + 1) : lt;
            int32_t mask_v = p0_new_vreg(fn, false);
            fn->insts[i] = p0_at_src_of(p0_make_inst(P0_CBR_BITMASK, -1, x, mask_v, (int64_t)mask, baux), first);
            for (int r = 1; r < rcnt; r++) fn->insts[run[r]].dead = true;
            /* Hoist the 64-bit bitmask constant before the first label so it stays in a register across loops */
            int ins = 0;
            while (ins < i && (fn->insts[ins].dead || fn->insts[ins].op == P0_PARAM)) ins++;
            if (fn->inst_count + 1 >= fn->inst_cap) {
                fn->inst_cap = fn->inst_cap ? fn->inst_cap * 2 : 128;
                fn->insts = (P0Inst *)realloc(fn->insts, (size_t)fn->inst_cap * sizeof(P0Inst));
            }
            memmove(&fn->insts[ins + 1], &fn->insts[ins], (size_t)(fn->inst_count - ins) * sizeof(P0Inst));
            fn->inst_count++;
            fn->insts[ins] = p0_at_src_of(p0_make_inst(P0_CONST, mask_v, -1, -1, (int64_t)mask, 0), &fn->insts[ins + 1]);
            i = cur + 1;
        }
    }
    /* Fuse `t = P0_NOT(x); d = P0_AND(t, y)` (or P0_AND(y, t)) into `d = P0_ANDN(x, y)` */
    int nv = fn->vreg_count;
    if (nv > 0) {
        int *not_def = (int *)malloc((size_t)nv * sizeof(int));
        int *uses = (int *)calloc((size_t)nv, sizeof(int));
        for (int v = 0; v < nv; v++) not_def[v] = -1;
        for (int i = 0; i < fn->inst_count; i++) {
            const P0Inst *in = &fn->insts[i];
            if (in->dead) continue;
            if (in->src0 >= 0 && in->src0 < nv) uses[in->src0]++;
            if (in->src1 >= 0 && in->src1 < nv) uses[in->src1]++;
            if (in->src2 >= 0 && in->src2 < nv) uses[in->src2]++;
            if (in->op == P0_CALL || in->op == P0_GPU_MMA) {
                for (int a = 0; a < (int)in->imm && a < P0_MAX_CALL_ARGS; a++)
                    if (in->call_args[a] >= 0 && in->call_args[a] < nv) uses[in->call_args[a]]++;
            }
            if (in->op == P0_NOT && in->dst >= 0 && in->dst < nv) not_def[in->dst] = i;
        }
        for (int i = 0; i < fn->inst_count; i++) {
            P0Inst *in = &fn->insts[i];
            if (in->dead || in->op != P0_AND || in->src0 < 0 || in->src1 < 0) continue;
            if (not_def[in->src0] >= 0 && uses[in->src0] == 1 && not_def[in->src0] == i - 1) {
                int32_t x = fn->insts[not_def[in->src0]].src0;
                fn->insts[not_def[in->src0]].dead = true;
                in->op = P0_ANDN;
                in->src0 = x;
            } else if (not_def[in->src1] >= 0 && uses[in->src1] == 1 && not_def[in->src1] == i - 1) {
                int32_t x = fn->insts[not_def[in->src1]].src0;
                int32_t y = in->src0;
                fn->insts[not_def[in->src1]].dead = true;
                in->op = P0_ANDN;
                in->src0 = x;
                in->src1 = y;
            }
        }
        free(not_def);
        free(uses);
    }
}

/* Outline cold forward-skipped blocks inside rotated loops (e.g. `if (rare) { ... }` inside
 * a hot loop where the fast path skips over the cold block with a taken forward branch).
 * Moving the cold block past the end of the function inverts the hot-path branch to NOT-TAKEN
 * and keeps the hot loop compact and straight-line. */
static void p0_pass_cold_outline(P0Func *fn) {
    if (fn->label_count <= 0 || fn->inst_count < 8 || fn->inst_count > 180) return;
    /* Only outline past the end if the function already terminates with an explicit P0_RET,
     * so control can never fall off the end of the function into an outlined cold block. */
    int last_live = fn->inst_count - 1;
    while (last_live >= 0 && fn->insts[last_live].dead) last_live--;
    if (last_live < 0 || fn->insts[last_live].op != P0_RET) return;
    for (int round = 0; round < 6; round++) {
        int nl = fn->label_count;
        int *lbl_pos = p0_label_positions(fn);
        int *lbl_refs = (int *)calloc((size_t)nl, sizeof(int));
        for (int i = 0; i < fn->inst_count; i++) {
            if (fn->insts[i].dead) continue;
            int32_t bl = p0_branch_label(&fn->insts[i]);
            if (bl >= 0 && bl < nl) lbl_refs[bl]++;
        }
        bool changed = false;
        /* Find a rotated loop (L_top ... back-branch to L_top) containing a forward skip
         * `CBR(cond, L_join); <cold_body>; LABEL(L_join)` where cold_body is unlikely
         * (either equality check `NE` or `EQ 0` skip over a multi-inst block). */
        for (int back = 0; back < fn->inst_count && !changed; back++) {
            const P0Inst *bi = &fn->insts[back];
            if (bi->dead) continue;
            int32_t top_lbl = p0_branch_label(bi);
            if (top_lbl < 0 || top_lbl >= nl) continue;
            int hdr = lbl_pos[top_lbl];
            if (hdr < 0 || hdr >= back) continue;

            for (int i = hdr + 1; i < back && !changed; i++) {
                P0Inst *br = &fn->insts[i];
                if (br->dead) continue;
                int32_t join_lbl = -1;
                bool can_invert = false;
                if (br->op == P0_CBR_CMP_IMM) {
                    P0CmpOp cc = p0_cbr_cc(br->aux);
                    if (cc == P0_CC_EQ || cc == P0_CC_NE) {
                        join_lbl = p0_cbr_label(br->aux);
                        can_invert = true;
                    }
                } else if (br->op == P0_CBR_ZERO) {
                    join_lbl = br->aux;
                    can_invert = true;
                }
                if (!can_invert || join_lbl < 0 || join_lbl >= nl) continue;
                int join_pos = lbl_pos[join_lbl];
                if (join_pos <= i + 1 || join_pos >= back) continue;
                /* Only outline cold guards that rejoin right at the loop tail (step + backedge),
                 * avoiding mid-loop hot branches in state machines like QOI / LZ4. */
                int tail_live = 0;
                for (int t = join_pos + 1; t <= back; t++) {
                    if (!fn->insts[t].dead) tail_live++;
                }
                if (tail_live > 4) continue;

                /* Check cold block [i+1 .. join_pos-1]: must be self-contained (no external labels
                 * jumped to from outside, no RET), and live_cnt >= 1 && <= 40. */
                int cold_live = 0;
                bool ok = true;
                for (int k = i + 1; k < join_pos; k++) {
                    const P0Inst *ci = &fn->insts[k];
                    if (ci->dead) continue;
                    cold_live++;
                    if (ci->op == P0_RET) { ok = false; break; }
                    if (ci->op == P0_LABEL) {
                        /* Internal label is only safe if ALL branches to it are inside [i+1 .. join_pos-1] */
                        int32_t il = ci->aux;
                        for (int q = 0; q < fn->inst_count; q++) {
                            if (q > i && q < join_pos) continue;
                            if (!fn->insts[q].dead && p0_branch_label(&fn->insts[q]) == il) { ok = false; break; }
                        }
                        if (!ok) break;
                    }
                }
                /* Check no inner loop exists between hdr and i (only outline innermost-loop guards) */
                bool has_inner_loop = false;
                for (int q = hdr + 1; q < i; q++) {
                    if (fn->insts[q].dead) continue;
                    int32_t ql = p0_branch_label(&fn->insts[q]);
                    if (ql >= 0 && ql < nl && lbl_pos[ql] >= 0 && lbl_pos[ql] < q) {
                        has_inner_loop = true;
                        break;
                    }
                }
                if (has_inner_loop) continue;
                if (!ok || cold_live < 1 || cold_live > 22) continue;
                /* Must be followed by a fallthrough or step to back-branch */
                if (!p0_cbr_label_fits(fn->label_count)) continue;

                /* Outline [i+1 .. join_pos-1] to the end of fn->insts! */
                int32_t cold_lbl = p0_new_label(fn);
                if (br->op == P0_CBR_CMP_IMM) {
                    br->aux = p0_cbr_aux(p0_invert_cc(p0_cbr_cc(br->aux)), cold_lbl);
                } else {
                    br->op = P0_CBR_NONZERO;
                    br->aux = cold_lbl;
                }
                int need = cold_live + 2;
                if (fn->inst_count + need >= fn->inst_cap) {
                    fn->inst_cap = (fn->inst_count + need) * 2;
                    fn->insts = (P0Inst *)realloc(fn->insts, (size_t)fn->inst_cap * sizeof(P0Inst));
                }
                fn->insts[fn->inst_count++] = p0_make_inst(P0_LABEL, -1, -1, -1, 0, cold_lbl);
                for (int k = i + 1; k < join_pos; k++) {
                    if (fn->insts[k].dead) continue;
                    fn->insts[fn->inst_count++] = fn->insts[k];
                    fn->insts[k].dead = true;
                }
                fn->insts[fn->inst_count++] = p0_make_inst(P0_BR, -1, -1, -1, 1, join_lbl); /* imm=1: cold return, not loop backedge */
                changed = true;
            }
        }
        free(lbl_pos);
        free(lbl_refs);
        if (!changed) break;
    }

    /* 2x-unroll compact outlined fast-path search loops:
     *   L_top: <body <= 10 live insts, 1 cold CBR(..., L_cold)>; L_join: iv += stride; CBR_CMP(iv <=/< end, L_top)
     * Both halves share the exact same L_cold block (which returns to L_join). */
    {
        int nl = fn->label_count;
        int *lbl_pos = p0_label_positions(fn);
        for (int back = 0; back < fn->inst_count; back++) {
            const P0Inst *bi = &fn->insts[back];
            if (bi->dead || bi->op != P0_CBR_CMP) continue;
            P0CmpOp bcc = p0_cbr_cc(bi->aux);
            if (bcc != P0_CC_LE && bcc != P0_CC_LT) continue;
            int32_t top_lbl = p0_cbr_label(bi->aux);
            if (top_lbl < 0 || top_lbl >= nl) continue;
            int hdr = lbl_pos[top_lbl];
            if (hdr < 0 || hdr >= back) continue;

            /* Find step right before back: iv = ADD_IMM(iv, stride) */
            int step = back - 1;
            while (step > hdr && fn->insts[step].dead) step--;
            if (step <= hdr) continue;
            const P0Inst *si = &fn->insts[step];
            if (si->op != P0_ADD_IMM || si->dst != bi->src0 || si->src0 != bi->src0 ||
                si->imm < 4 || si->imm > (int64_t)INT32_MAX) continue;
            int32_t iv = si->dst, end_v = bi->src1;
            int64_t stride = si->imm;

            /* Find L_join right before step */
            int jpos = step - 1;
            while (jpos > hdr && fn->insts[jpos].dead) jpos--;
            if (jpos <= hdr || fn->insts[jpos].op != P0_LABEL) continue;
            int32_t join_lbl_chk = fn->insts[jpos].aux;

            /* Collect body [hdr+1 .. jpos-1]: must be <= 10 live insts, no internal labels,
             * no calls, no stores, and exactly 1 cold branch pointing to an outlined cold block
             * (which ends with P0_BR(join_lbl, imm=1)). */
            int body[12], nb = 0;
            bool ok = true;
            int cold_brs = 0;
            for (int k = hdr + 1; k < jpos; k++) {
                const P0Inst *ki = &fn->insts[k];
                if (ki->dead) continue;
                if (nb >= 10 || ki->op == P0_LABEL || ki->op == P0_CALL || ki->op == P0_RET ||
                    ki->op == P0_STORE8 || ki->op == P0_STORE16 || ki->op == P0_STORE32 ||
                    ki->op == P0_STORE64 || ki->op == P0_STORE_IDX) { ok = false; break; }
                int32_t kl = p0_branch_label(ki);
                if (kl >= 0) {
                    if (kl < nl && lbl_pos[kl] > back) {
                        /* Verify kl is an outlined cold block returning to join_lbl_chk */
                        bool returns_to_join = false;
                        for (int q = lbl_pos[kl] + 1; q < fn->inst_count; q++) {
                            if (fn->insts[q].dead) continue;
                            if (fn->insts[q].op == P0_BR && fn->insts[q].imm == 1 && fn->insts[q].aux == join_lbl_chk) {
                                returns_to_join = true;
                                break;
                            }
                            if (fn->insts[q].op == P0_BR && fn->insts[q].imm == 1) break;
                        }
                        if (returns_to_join) cold_brs++;
                        else { ok = false; break; }
                    } else { ok = false; break; }
                }
                if (ki->dst == iv || ki->dst == end_v) { ok = false; break; }
                body[nb++] = k;
            }
            if (!ok || nb < 3 || cold_brs != 1) continue;
            if (!p0_cbr_label_fits(fn->label_count + 3)) continue;

            /* Emit 2x unrolled loop right before hdr:
             *   end2 = SUB_IMM(end_v, stride)
             *   CBR_CMP(iv > end2, L_tail)
             *   L_top2: <body1>; iv += stride; <body2>; L_join2: iv += stride; CBR_CMP(iv <= end2, L_top2)
             *   L_tail: CBR_CMP(iv > end_v, L_done); L_top: ...
             * Wait: L_cold returns to jpos (L_join)! So redirect L_cold's return?
             * Even simpler: keep L_join INSIDE the 2x loop (at L_join2) and put the 1x tail AFTER L_join2
             * with its own exit, so L_cold ALWAYS returns to L_join2 -> `iv += stride; if (iv <= end2) goto L_top2;
             * if (iv <= end_v) goto L_top_1x;`! */
            int32_t end2 = p0_new_vreg(fn, false);
            int32_t l_top2 = p0_new_label(fn);
            int32_t l_tail_chk = p0_new_label(fn);
            int32_t l_done = p0_new_label(fn);
            int32_t join_lbl = fn->insts[jpos].aux;
            P0CmpOp inv_bcc = p0_invert_cc(bcc);

            /* Build replacement sequence for [hdr .. back] */
            P0Inst rep[64];
            int nr = 0;
            /* Guard against signed underflow of end_v - stride when end_v is near INT64_MIN. */
            int32_t min_end = p0_new_vreg(fn, false);
            rep[nr++] = p0_make_inst(P0_CONST, min_end, -1, -1, INT64_MIN + stride, 0);
            rep[nr++] = p0_make_inst(P0_CBR_CMP, -1, end_v, min_end, 0, p0_cbr_aux(P0_CC_LT, l_tail_chk));
            rep[nr++] = p0_make_inst(P0_SUB_IMM, end2, end_v, -1, stride, 0);
            rep[nr++] = p0_make_inst(P0_CBR_CMP, -1, iv, end2, 0, p0_cbr_aux(inv_bcc, l_tail_chk));
            rep[nr++] = p0_make_inst(P0_LABEL, -1, -1, -1, 0, l_top2);
            for (int m = 0; m < nb; m++) rep[nr++] = fn->insts[body[m]];
            rep[nr++] = p0_make_inst(P0_ADD_IMM, iv, iv, -1, stride, 0);
            for (int m = 0; m < nb; m++) rep[nr++] = fn->insts[body[m]];
            rep[nr++] = p0_make_inst(P0_LABEL, -1, -1, -1, 0, join_lbl);
            rep[nr++] = p0_make_inst(P0_ADD_IMM, iv, iv, -1, stride, 0);
            rep[nr++] = p0_make_inst(P0_CBR_CMP, -1, iv, end2, 0, p0_cbr_aux(bcc, l_top2));
            rep[nr++] = p0_make_inst(P0_LABEL, -1, -1, -1, 0, l_tail_chk);
            rep[nr++] = p0_make_inst(P0_CBR_CMP, -1, iv, end_v, 0, p0_cbr_aux(inv_bcc, l_done));
            rep[nr++] = p0_make_inst(P0_LABEL, -1, -1, -1, 0, top_lbl);
            for (int m = 0; m < nb; m++) rep[nr++] = fn->insts[body[m]];
            rep[nr++] = p0_make_inst(P0_ADD_IMM, iv, iv, -1, stride, 0);
            rep[nr++] = p0_make_inst(P0_CBR_CMP, -1, iv, end_v, 0, p0_cbr_aux(bcc, top_lbl));
            rep[nr++] = p0_make_inst(P0_LABEL, -1, -1, -1, 0, l_done);

            /* Splice rep[0..nr-1] in place of [hdr..back] */
            int old_len = back - hdr + 1;
            int delta = nr - old_len;
            if (fn->inst_count + delta >= fn->inst_cap) {
                fn->inst_cap = (fn->inst_count + delta) * 2;
                fn->insts = (P0Inst *)realloc(fn->insts, (size_t)fn->inst_cap * sizeof(P0Inst));
            }
            memmove(&fn->insts[hdr + nr], &fn->insts[back + 1], (size_t)(fn->inst_count - back - 1) * sizeof(P0Inst));
            memcpy(&fn->insts[hdr], rep, (size_t)nr * sizeof(P0Inst));
            fn->inst_count += delta;
            break; /* one 2x unroll per function */
        }
        free(lbl_pos);
    }
}

/* Split live ranges of vregs defined before an entry-block call (e.g. memset/init before
 * a hot call-free loop) so the hot loop can allocate all 12 GPRs instead of only 5 callee-saved regs. */
static void p0_pass_split_after_cold_calls(P0Func *fn) {
    if (!fn->has_calls || fn->inst_count < 8) return;
    int last_entry_call = -1;
    int total_calls = 0;
    bool left_entry = false;
    for (int i = 0; i < fn->inst_count; i++) {
        const P0Inst *in = &fn->insts[i];
        if (in->dead) continue;
        if (in->op == P0_CALL) {
            total_calls++;
            if (!left_entry) last_entry_call = i;
        }
        if (in->op == P0_LABEL || p0_branch_label(in) >= 0 || in->op == P0_RET) {
            left_entry = true;
        }
    }
    /* Only split when ALL calls in the function are in the entry block before the first branch/label */
    if (last_entry_call < 0 || total_calls == 0) return;
    for (int i = last_entry_call + 1; i < fn->inst_count; i++) {
        if (!fn->insts[i].dead && fn->insts[i].op == P0_CALL) return;
    }

    int nv = fn->vreg_count;
    if (nv <= 0) return;
    bool *def_before = (bool *)calloc((size_t)nv, sizeof(bool));
    bool *used_after = (bool *)calloc((size_t)nv, sizeof(bool));
    for (int i = 0; i <= last_entry_call; i++) {
        const P0Inst *in = &fn->insts[i];
        if (!in->dead && in->dst >= 0 && in->dst < nv) def_before[in->dst] = true;
    }
    for (int i = last_entry_call + 1; i < fn->inst_count; i++) {
        const P0Inst *in = &fn->insts[i];
        if (in->dead) continue;
        if (in->src0 >= 0 && in->src0 < nv) used_after[in->src0] = true;
        if (in->src1 >= 0 && in->src1 < nv) used_after[in->src1] = true;
        if (in->src2 >= 0 && in->src2 < nv) used_after[in->src2] = true;
    }

    int32_t *remap = (int32_t *)malloc((size_t)nv * sizeof(int32_t));
    int nsplit = 0;
    for (int v = 0; v < nv; v++) {
        if (def_before[v] && used_after[v]) {
            remap[v] = p0_new_vreg(fn, fn->vreg_is_local[v]);
            nsplit++;
        } else {
            remap[v] = -1;
        }
    }
    if (nsplit > 0) {
        /* Rewrite all uses & defs after last_entry_call to the split vregs */
        for (int i = last_entry_call + 1; i < fn->inst_count; i++) {
            P0Inst *in = &fn->insts[i];
            if (in->dead) continue;
            if (in->dst >= 0 && in->dst < nv && remap[in->dst] >= 0) in->dst = remap[in->dst];
            if (in->src0 >= 0 && in->src0 < nv && remap[in->src0] >= 0) in->src0 = remap[in->src0];
            if (in->src1 >= 0 && in->src1 < nv && remap[in->src1] >= 0) in->src1 = remap[in->src1];
            if (in->src2 >= 0 && in->src2 < nv && remap[in->src2] >= 0) in->src2 = remap[in->src2];
        }
        /* Insert P0_MOV(remap[v], v) right after last_entry_call */
        if (fn->inst_count + nsplit >= fn->inst_cap) {
            fn->inst_cap = (fn->inst_count + nsplit) * 2;
            fn->insts = (P0Inst *)realloc(fn->insts, (size_t)fn->inst_cap * sizeof(P0Inst));
        }
        int ins = last_entry_call + 1;
        memmove(&fn->insts[ins + nsplit], &fn->insts[ins], (size_t)(fn->inst_count - ins) * sizeof(P0Inst));
        fn->inst_count += nsplit;
        int k = 0;
        for (int v = 0; v < nv; v++) {
            if (remap[v] >= 0) {
                fn->insts[ins + k++] = p0_at_src_of(p0_make_inst(P0_MOV, remap[v], v, -1, 0, 0), &fn->insts[last_entry_call]);
            }
        }
    }
    free(def_before); free(used_after); free(remap);
}

static void p0_pass_addr_fold(P0Func *fn) {
    int nv = fn->vreg_count;
    if (nv <= 0) return;
    int *add_pos = (int *)malloc((size_t)nv * sizeof(int));
    int *shl_pos = (int *)malloc((size_t)nv * sizeof(int));
    int *ver = (int *)calloc((size_t)nv, sizeof(int));
    int *add_v0 = (int *)malloc((size_t)nv * sizeof(int));
    int *add_v1 = (int *)malloc((size_t)nv * sizeof(int));
    int *shl_v0 = (int *)malloc((size_t)nv * sizeof(int));
    for (int v = 0; v < nv; v++) { add_pos[v] = -1; shl_pos[v] = -1; }

    for (int i = 0; i < fn->inst_count; i++) {
        P0Inst *in = &fn->insts[i];
        if (in->dead) continue;
        if (in->op == P0_LABEL) {
            for (int v = 0; v < nv; v++) { add_pos[v] = -1; shl_pos[v] = -1; }
            continue;
        }
        if (in->op == P0_LOAD8 || in->op == P0_LOAD16 || in->op == P0_LOAD32 || in->op == P0_LOAD64 ||
            in->op == P0_STORE8 || in->op == P0_STORE16 || in->op == P0_STORE32 || in->op == P0_STORE64) {
            bool is_ld = (in->op == P0_LOAD8 || in->op == P0_LOAD16 || in->op == P0_LOAD32 || in->op == P0_LOAD64);
            int32_t addr = in->src0;
            if (!(is_ld && in->aux != 0) && addr >= 0 && addr < nv && add_pos[addr] >= 0) {
                const P0Inst *ai = &fn->insts[add_pos[addr]];
                if (ai->src0 >= 0 && ai->src1 >= 0 &&
                    ver[ai->src0] == add_v0[addr] && ver[ai->src1] == add_v1[addr]) {
                    int esz = (in->op == P0_LOAD8 || in->op == P0_STORE8) ? 1 :
                              (in->op == P0_LOAD16 || in->op == P0_STORE16) ? 2 :
                              (in->op == P0_LOAD32 || in->op == P0_STORE32) ? 4 : 8;
                    int32_t base = ai->src0, idx = ai->src1;
                    int aux = (esz == 1) ? 1 : (esz | 0x100);
                    int want_shl = (esz == 2) ? 1 : (esz == 4) ? 2 : (esz == 8) ? 3 : 0;
                    if (want_shl > 0) {
                        if (shl_pos[idx] >= 0 && fn->insts[shl_pos[idx]].imm == want_shl &&
                            ver[fn->insts[shl_pos[idx]].src0] == shl_v0[idx]) {
                            idx = fn->insts[shl_pos[idx]].src0;
                            aux = esz;
                        } else if (shl_pos[base] >= 0 && fn->insts[shl_pos[base]].imm == want_shl &&
                                   ver[fn->insts[shl_pos[base]].src0] == shl_v0[base]) {
                            int32_t nb = idx;
                            idx = fn->insts[shl_pos[base]].src0;
                            base = nb;
                            aux = esz;
                        }
                    }
                    if (is_ld) {
                        in->op = P0_LOAD_IDX;
                        in->src0 = base;
                        in->src1 = idx;
                        in->aux = aux;
                    } else {
                        int32_t val = in->src1;
                        in->op = P0_STORE_IDX;
                        in->src0 = base;
                        in->src1 = idx;
                        in->src2 = val;
                        in->aux = aux;
                    }
                }
            }
        }
        if (in->dst >= 0 && in->dst < nv) {
            ver[in->dst]++;
            add_pos[in->dst] = -1;
            shl_pos[in->dst] = -1;
            if (in->op == P0_ADD && in->src0 >= 0 && in->src1 >= 0 &&
                in->src0 != in->dst && in->src1 != in->dst) {
                add_pos[in->dst] = i;
                add_v0[in->dst] = ver[in->src0];
                add_v1[in->dst] = ver[in->src1];
            } else if (in->op == P0_SHL_IMM && in->src0 >= 0 && in->src0 != in->dst &&
                       in->imm >= 1 && in->imm <= 3) {
                shl_pos[in->dst] = i;
                shl_v0[in->dst] = ver[in->src0];
            }
        }
    }
    free(add_pos); free(shl_pos); free(ver);
    free(add_v0); free(add_v1); free(shl_v0);
}

/* ============================================================================
 * Full Plane-0 Optimization Pipeline
 * ============================================================================ */

/* Unified Algebraic Pass for Plane-0 SSA (CPU + @gpu):
 *   1. Algebraic identities (x^x->0, x-x->0, x&x->x, x|x->x)
 *   2. Balanced associative reduction trees for single-use ADD/ADD32/MUL/XOR/AND/OR chains
 *   3. Hoist matching P0_UMULH64(hi, a, b) immediately after P0_MUL(lo, a, b) for 1-insn BMI2 mulx fusion! */
static bool p0_is_assoc_binop(P0Op op) {
    return op == P0_ADD || op == P0_ADD32 || op == P0_MUL ||
           op == P0_XOR || op == P0_AND   || op == P0_OR;
}

static bool p0_is_bb_boundary(P0Op op) {
    return op == P0_LABEL || op == P0_BR || op == P0_CBR_CMP || op == P0_CBR_CMP_IMM ||
           op == P0_CBR_F32 || op == P0_CBR_ZERO || op == P0_CBR_NONZERO ||
           op == P0_CBR_BITMASK || op == P0_RET || op == P0_CALL;
}

static bool p0_inst_uses_vreg(const P0Inst *in, int32_t v) {
    if (v < 0 || in->dead) return false;
    if (in->src0 == v || in->src1 == v || in->src2 == v) return true;
    if (in->op == P0_CALL) {
        for (int a = 0; a < (int)in->imm && a < P0_MAX_CALL_ARGS; a++)
            if (in->call_args[a] == v) return true;
    }
    return false;
}

/* An associative reduction tree inside one basic block: `nodes` are the instructions
 * (sorted by position, the last one is the root), `leaf_vreg` the operands that are not
 * themselves tree nodes, and `leaf_reader` the node that originally read each leaf. */
#define P0_TREE_MAX_NODES  128
#define P0_TREE_MAX_LEAVES (P0_TREE_MAX_NODES + 1)
typedef struct {
    int     nodes[P0_TREE_MAX_NODES];
    int     nn;
    int32_t leaf_vreg[P0_TREE_MAX_LEAVES];
    int     leaf_reader[P0_TREE_MAX_LEAVES];
    int     nl;
} P0AssocTree;

static bool p0_tree_add_leaf(P0AssocTree *t, int32_t vreg, int reader) {
    if (t->nl >= P0_TREE_MAX_LEAVES) return false;
    t->leaf_vreg[t->nl] = vreg;
    t->leaf_reader[t->nl] = reader;
    t->nl++;
    return true;
}

/* An operand can be folded into the tree when it is the single-def, single-use, non-local
 * result of an earlier `op` instruction in the same block that no other tree has claimed. */
static int p0_tree_child_inst(const P0Func *fn, int32_t v, int reader, P0Op op, int bb_start,
                              const int *defs, const int *uses, const int *def_at, const bool *visited) {
    if (defs[v] != 1 || uses[v] != 1 || fn->vreg_is_local[v]) return -1;
    int d = def_at[v];
    if (d < bb_start || d >= reader || fn->insts[d].op != op || visited[d - bb_start]) return -1;
    return d;
}

/* Collect the maximal `op` tree rooted at instruction `root`. Fails (returns false) for trees
 * that are too large or too small to be worth rebalancing. */
static bool p0_tree_collect(const P0Func *fn, int root, P0Op op, int bb_start, int bb_end,
                            const int *defs, const int *uses, const int *def_at,
                            const bool *visited, P0AssocTree *t) {
    int nv = fn->vreg_count;
    /* Every pushed instruction becomes a node, so the work list never holds more than
     * P0_TREE_MAX_NODES entries once the node limit is enforced at push time. */
    int work[P0_TREE_MAX_NODES];
    int sp = 0;
    t->nn = 0; t->nl = 0;
    work[sp++] = root;
    while (sp > 0) {
        int cur = work[--sp];
        if (cur < bb_start || cur >= bb_end || fn->insts[cur].dead) return false;
        t->nodes[t->nn++] = cur;
        int32_t srcs[2] = { fn->insts[cur].src0, fn->insts[cur].src1 };
        for (int k = 0; k < 2; k++) {
            int32_t v = srcs[k];
            if (v < 0 || v >= nv) return false;
            int child = p0_tree_child_inst(fn, v, cur, op, bb_start, defs, uses, def_at, visited);
            if (child >= 0) {
                if (t->nn + sp >= P0_TREE_MAX_NODES) return false;
                work[sp++] = child;
            } else if (!p0_tree_add_leaf(t, v, cur)) {
                return false;
            }
        }
    }
    if (t->nl < 4 || t->nn != t->nl - 1) return false;
    /* Insertion sort: the rebuild assigns operands in program order. */
    for (int i = 1; i < t->nn; i++) {
        int key = t->nodes[i], j = i - 1;
        while (j >= 0 && t->nodes[j] > key) { t->nodes[j + 1] = t->nodes[j]; j--; }
        t->nodes[j + 1] = key;
    }
    return true;
}

/* The rebuild may read a leaf at any node position between the first node and the root.
 * That is only correct if the leaf holds the same value over that whole span. A leaf with a
 * single definition placed before its original reader is fine (the rebuild never reads it
 * before that definition); any other write inside the span (a loop-carried variable updated
 * in place, a re-assigned local) would make an earlier or later read see a different value. */
static bool p0_tree_leaves_stable(const P0Func *fn, const P0AssocTree *t, const int *defs) {
    int first = t->nodes[0], root = t->nodes[t->nn - 1];
    for (int l = 0; l < t->nl; l++) {
        int32_t v = t->leaf_vreg[l];
        for (int i = first; i < root; i++) {
            const P0Inst *in = &fn->insts[i];
            if (in->dead || in->dst != v) continue;
            if (defs[v] == 1 && i < t->leaf_reader[l]) continue;
            return false;
        }
    }
    return true;
}

/* Re-pair the tree's operands into a balanced shape: each node, in program order, combines
 * the two shallowest values already available at its position. The new operands are planned
 * first and written only if every node got two, so a failed plan leaves the code untouched. */
static bool p0_tree_rebuild_balanced(P0Func *fn, const P0AssocTree *t, const int *defs,
                                     const int *def_at, int bb_start, int bb_end) {
    enum { MAX_VALUES = P0_TREE_MAX_LEAVES + P0_TREE_MAX_NODES };
    int32_t val_vreg[MAX_VALUES];
    int     val_ready_at[MAX_VALUES];   /* position of the defining instruction, -1 = block entry */
    int     val_height[MAX_VALUES];
    bool    val_used[MAX_VALUES];
    int32_t new_src0[P0_TREE_MAX_NODES], new_src1[P0_TREE_MAX_NODES];
    int nvals = t->nl;
    for (int i = 0; i < t->nl; i++) {
        int32_t v = t->leaf_vreg[i];
        bool defined_here = defs[v] == 1 && def_at[v] >= bb_start && def_at[v] < bb_end;
        val_vreg[i] = v;
        val_ready_at[i] = defined_here ? def_at[v] : -1;
        val_height[i] = 0;
        val_used[i] = false;
    }
    for (int ni = 0; ni < t->nn; ni++) {
        int pos = t->nodes[ni];
        int b1 = -1, b2 = -1;
        for (int a = 0; a < nvals; a++) {
            if (val_used[a] || val_ready_at[a] >= pos) continue;
            if (b1 < 0 || val_height[a] < val_height[b1]) { b2 = b1; b1 = a; }
            else if (b2 < 0 || val_height[a] < val_height[b2]) { b2 = a; }
        }
        if (b1 < 0 || b2 < 0) return false;
        val_used[b1] = true; val_used[b2] = true;
        new_src0[ni] = val_vreg[b1];
        new_src1[ni] = val_vreg[b2];
        val_vreg[nvals] = fn->insts[pos].dst;
        val_ready_at[nvals] = pos;
        val_height[nvals] = (val_height[b1] > val_height[b2] ? val_height[b1] : val_height[b2]) + 1;
        val_used[nvals] = false;
        nvals++;
    }
    for (int ni = 0; ni < t->nn; ni++) {
        fn->insts[t->nodes[ni]].src0 = new_src0[ni];
        fn->insts[t->nodes[ni]].src1 = new_src1[ni];
    }
    return true;
}

static void p0_pass_algebraic_and_mulx(P0Func *fn) {
    int n = fn->inst_count;
    int nv = fn->vreg_count;
    if (n <= 1 || nv <= 0) return;

    /* 1. Algebraic identities */
    for (int i = 0; i < n; i++) {
        P0Inst *in = &fn->insts[i];
        if (in->dead || in->src0 < 0 || in->src0 != in->src1) continue;
        if (in->op == P0_XOR || in->op == P0_SUB || in->op == P0_SUB32) {
            in->op = P0_CONST; in->src0 = -1; in->src1 = -1; in->imm = 0;
        } else if (in->op == P0_AND || in->op == P0_OR) {
            in->op = P0_MOV; in->src1 = -1;
        }
    }

    /* 2. Count def/use per vreg for safe intra-BB tree balancing */
    int *defs = (int *)calloc((size_t)nv, sizeof(int));
    int *uses = (int *)calloc((size_t)nv, sizeof(int));
    int *def_at = (int *)malloc((size_t)nv * sizeof(int));
    if (!defs || !uses || !def_at) { free(defs); free(uses); free(def_at); return; }
    for (int v = 0; v < nv; v++) def_at[v] = -1;
    for (int i = 0; i < n; i++) {
        const P0Inst *in = &fn->insts[i];
        if (in->dead) continue;
        if (in->dst >= 0 && in->dst < nv) { defs[in->dst]++; def_at[in->dst] = i; }
        if (in->src0 >= 0 && in->src0 < nv) uses[in->src0]++;
        if (in->src1 >= 0 && in->src1 < nv) uses[in->src1]++;
        if (in->src2 >= 0 && in->src2 < nv) uses[in->src2]++;
        if (in->op == P0_CALL) {
            for (int a = 0; a < (int)in->imm && a < P0_MAX_CALL_ARGS; a++)
                if (in->call_args[a] >= 0 && in->call_args[a] < nv) uses[in->call_args[a]]++;
        }
    }

    /* Process basic block by basic block */
    int bb_start = 0;
    while (bb_start < n) {
        int bb_end = bb_start;
        while (bb_end < n && (bb_end == bb_start || !p0_is_bb_boundary(fn->insts[bb_end].op))) {
            bb_end++;
            if (bb_end > bb_start && p0_is_bb_boundary(fn->insts[bb_end - 1].op)) break;
        }

        /* 2a. Intra-BB balanced associative reduction trees */
        bool visited[512];
        int bb_len = bb_end - bb_start;
        if (bb_len >= 4 && bb_len <= 512) {
            memset(visited, 0, (size_t)bb_len * sizeof(bool));
            for (int r = bb_end - 1; r >= bb_start; r--) {
                if (fn->insts[r].dead || visited[r - bb_start]) continue;
                P0Op op = fn->insts[r].op;
                if (!p0_is_assoc_binop(op)) continue;
                P0AssocTree tree;
                if (!p0_tree_collect(fn, r, op, bb_start, bb_end, defs, uses, def_at, visited, &tree)) continue;
                if (!p0_tree_leaves_stable(fn, &tree, defs)) continue;
                if (!p0_tree_rebuild_balanced(fn, &tree, defs, def_at, bb_start, bb_end)) continue;
                for (int i = 0; i < tree.nn; i++) visited[tree.nodes[i] - bb_start] = true;
            }
        }

        /* 2b. Pair-hoist matching P0_UMULH64(hi, a, b) immediately after P0_MUL(lo, a, b) for BMI2 mulx fusion */
        for (int i = bb_start; i < bb_end; i++) {
            if (fn->insts[i].dead || fn->insts[i].op != P0_MUL) continue;
            int32_t a = fn->insts[i].src0, b = fn->insts[i].src1, lo = fn->insts[i].dst;
            if (a < 0 || b < 0 || lo == a || lo == b) continue;
            for (int j = i + 1; j < bb_end; j++) {
                if (fn->insts[j].dead) continue;
                P0Inst *mj = &fn->insts[j];
                if (mj->op == P0_UMULH64 &&
                    ((mj->src0 == a && mj->src1 == b) || (mj->src0 == b && mj->src1 == a)) &&
                    mj->dst != lo && mj->dst != a && mj->dst != b) {
                    /* Safe to hoist mj to i+1 if mj->dst is not used in (i..j) */
                    bool blocked = false;
                    for (int k = i + 1; k < j; k++) {
                        if (p0_inst_uses_vreg(&fn->insts[k], mj->dst) ||
                            fn->insts[k].dst == mj->dst) { blocked = true; break; }
                    }
                    if (!blocked && j > i + 1) {
                        P0Inst tmp = *mj;
                        for (int k = j; k > i + 1; k--) fn->insts[k] = fn->insts[k - 1];
                        fn->insts[i + 1] = tmp;
                    }
                    break;
                }
                /* Stop scanning if a or b is redefined */
                if (mj->dst == a || mj->dst == b) break;
            }
        }
        bb_start = bb_end;
    }
    free(defs); free(uses); free(def_at);
}

/* Eliminate redundant (x & 0xFFFFFFFF) after 32-bit zero-extending ops and dead intra-BB P0_MOV
 * writes to local/loop-carried vregs that are unconditionally overwritten before being read. */
static void p0_pass_dead_local_mov_and_zext32(P0Func *fn) {
    int nv = fn->vreg_count;
    int ni = fn->inst_count;
    if (nv <= 0 || ni <= 0) return;

    /* 1. Redundant P0_AND_IMM(0xFFFFFFFF) -> P0_MOV when src0 is already 32-bit zero-extended */
    int *def_cnt = (int *)calloc((size_t)nv, sizeof(int));
    int *def_at  = (int *)malloc((size_t)nv * sizeof(int));
    if (def_cnt && def_at) {
        for (int v = 0; v < nv; v++) def_at[v] = -1;
        for (int i = 0; i < ni; i++) {
            const P0Inst *in = &fn->insts[i];
            if (in->dead || in->dst < 0 || in->dst >= nv) continue;
            def_cnt[in->dst]++;
            def_at[in->dst] = i;
        }
        bool any_zext = false;
        for (int i = 0; i < ni; i++) {
            P0Inst *in = &fn->insts[i];
            if (in->dead || in->op != P0_AND_IMM || in->imm != 0xFFFFFFFFLL ||
                in->src0 < 0 || in->src0 >= nv) continue;
            if (def_cnt[in->src0] != 1 || def_at[in->src0] < 0) continue;
            const P0Inst *d = &fn->insts[def_at[in->src0]];
            bool is_zext32 =
                (d->op == P0_LOAD32 && d->aux == 0) ||
                (d->op == P0_LOAD16 && d->aux == 0) ||
                (d->op == P0_LOAD8  && d->aux == 0) ||
                (d->op == P0_LOAD_IDX && (d->aux == 1 || d->aux == 2 || d->aux == 4)) ||
                d->op == P0_ADD32 || d->op == P0_SUB32 ||
                d->op == P0_ROL32 || d->op == P0_ROR32 ||
                (d->op == P0_CONST && d->imm >= 0 && d->imm <= 0xFFFFFFFFLL) ||
                (d->op == P0_AND_IMM && d->imm >= 0 && d->imm <= 0xFFFFFFFFLL) ||
                (d->op == P0_LSHR_IMM && d->imm >= 32);
            if (is_zext32) {
                in->op = P0_MOV;
                in->imm = 0;
                any_zext = true;
            }
        }
        if (any_zext) p0_pass_copyprop_and_fuse(fn);
    }
    free(def_cnt);
    free(def_at);

    /* 2. Intra-BB dead P0_MOV elimination (backward liveness within each basic block) */
    bool *overwritten = (bool *)calloc((size_t)nv, sizeof(bool));
    if (!overwritten) return;
    for (int i = ni - 1; i >= 0; i--) {
        P0Inst *in = &fn->insts[i];
        if (in->dead) continue;
        if (in->op == P0_LABEL || in->op == P0_BR || in->op == P0_CBR_ZERO ||
            in->op == P0_CBR_NONZERO || in->op == P0_CBR_CMP || in->op == P0_CBR_CMP_IMM ||
            in->op == P0_CBR_F32 || in->op == P0_CBR_BITMASK ||
            in->op == P0_RET || in->op == P0_BOUNDS_CHK) {
            memset(overwritten, 0, (size_t)nv * sizeof(bool));
            continue;
        }
        if (in->op == P0_MOV && in->dst >= 0 && in->dst < nv && overwritten[in->dst]) {
            in->dead = true;
            continue;
        }
        if (in->dst >= 0 && in->dst < nv) overwritten[in->dst] = true;
        if (in->src0 >= 0 && in->src0 < nv) overwritten[in->src0] = false;
        if (in->src1 >= 0 && in->src1 < nv) overwritten[in->src1] = false;
        if (in->src2 >= 0 && in->src2 < nv) overwritten[in->src2] = false;
        if (in->op == P0_CALL) {
            int na = (int)in->imm;
            if (na > 8) na = 8;
            for (int a = 0; a < na; a++) {
                if (in->call_args[a] >= 0 && in->call_args[a] < nv) overwritten[in->call_args[a]] = false;
            }
        }
    }
    free(overwritten);
}

void p0_optimize_func(P0Module *mod, P0Func *fn) {
    if (fn->is_gpu) {
        if (mod) p0_inline_calls(mod, fn);
        p0_pass_promote_single_def(fn);
        for (int p = 0; p < 4; p++) {
            bool c1 = p0_pass_constfold(fn);
            bool c2 = p0_pass_copyprop_and_fuse(fn);
            bool c3 = p0_pass_coalesce_moves(fn);
            bool c4 = p0_pass_bb_cse(fn);
            if (!c1 && !c2 && !c3 && !c4) break;
        }
        p0_pass_dce(fn);
        if (p0_pass_thread_jumps(fn)) {
            p0_pass_copyprop_and_fuse(fn);
            p0_pass_dce(fn);
        }
        p0_pass_if_convert(fn);
        p0_pass_licm(fn);
        for (int p = 0; p < 3; p++) {
            bool c1 = p0_pass_constfold(fn);
            bool c2 = p0_pass_copyprop_and_fuse(fn);
            bool c3 = p0_pass_coalesce_moves(fn);
            bool c4 = p0_pass_bb_cse(fn);
            if (!c1 && !c2 && !c3 && !c4) break;
        }
        p0_pass_dce(fn);
        return;
    }
    if (mod) p0_inline_calls(mod, fn);
    p0_pass_promote_single_def(fn);
    for (int p = 0; p < 2; p++) {
        bool c1 = p0_pass_constfold(fn);
        bool c2 = p0_pass_rotates(fn);
        bool c3 = p0_pass_copyprop_and_fuse(fn);
        bool c4 = p0_pass_coalesce_moves(fn);
        if (!c1 && !c2 && !c3 && !c4) break;
    }
    p0_pass_dce(fn);
    bool simd_allowed = !(mod && mod->no_simd);
    if (simd_allowed) p0_pass_slp_4x4_i64(fn);
    for (int p = 0; p < 4; p++) {
        bool c1 = p0_pass_constfold(fn);
        bool c2 = p0_pass_rotates(fn);
        bool c3 = p0_pass_copyprop_and_fuse(fn);
        bool c4 = p0_pass_coalesce_moves(fn);
        bool c5 = p0_pass_frame_forward(fn);
        bool c6 = p0_pass_bb_cse(fn);
        if (!c1 && !c2 && !c3 && !c4 && !c5 && !c6) break;
    }
    /* The loop passes match `LABEL; CBR_CMP` headers, so first drop the CMPs left dead by fusion. */
    p0_pass_dce(fn);
    if (p0_pass_thread_const_flags(fn)) p0_pass_dce(fn);
    if (p0_pass_thread_jumps(fn)) {
        p0_pass_copyprop_and_fuse(fn);
        p0_pass_dce(fn);
    }
    p0_pass_if_convert(fn);
    p0_pass_bce(mod, fn);
    p0_pass_bb_cse(fn);
    p0_pass_copyprop_and_fuse(fn);
    p0_pass_if_convert(fn);
    p0_pass_le_idioms(fn);
    p0_pass_dce(fn);
    if (simd_allowed) p0_pass_slp_2xf32(fn);
    p0_pass_licm(fn);
    for (int p = 0; p < 3; p++) {
        if (!p0_pass_loop_sroa(fn)) break;
    }
    if (simd_allowed) {
        p0_pass_autovec_f32(fn);
        p0_pass_autovec_i64(fn);
    }
    p0_pass_bce(mod, fn);
    p0_pass_licm(fn);
    p0_pass_iv_sr(fn);
    p0_pass_peel_last_iter(fn);
    p0_pass_unroll4(fn);
    p0_pass_dce(fn);
    for (int p = 0; p < 3; p++) {
        bool c1 = p0_pass_constfold(fn);
        bool c2 = p0_pass_rotates(fn);
        bool c3 = p0_pass_copyprop_and_fuse(fn);
        bool c4 = p0_pass_coalesce_moves(fn);
        bool c5 = p0_pass_frame_forward(fn);
        bool c6 = p0_pass_bb_cse(fn);
        if (!c1 && !c2 && !c3 && !c4 && !c5 && !c6) break;
    }
    p0_pass_dce(fn);
    if (p0_pass_thread_const_flags(fn)) p0_pass_dce(fn);
    p0_pass_thread_jumps(fn);
    p0_pass_rotate_loops(fn);
    p0_pass_branch_simplify(fn);
    p0_pass_addr_fold(fn);
    p0_pass_algebraic_and_mulx(fn);
    p0_pass_dead_local_mov_and_zext32(fn);
    p0_pass_dce(fn);
    p0_pass_cold_outline(fn);
    p0_pass_split_after_cold_calls(fn);
    p0_pass_dce(fn);
}

