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

P0Func *p0_mod_find(const P0Module *m, int fidx) {
    for (int i = 0; i < m->func_count; i++) {
        if (m->funcs[i]->fidx == fidx) return m->funcs[i];
    }
    return NULL;
}

void p0_mod_free(P0Module *m) {
    for (int i = 0; i < m->func_count; i++) p0_func_free(m->funcs[i]);
    free(m->funcs);
    memset(m, 0, sizeof(*m));
}

static bool p0_op_is_pure(P0Op op) {
    switch (op) {
        case P0_CONST: case P0_MOV:
        case P0_ADD: case P0_SUB: case P0_ADD32: case P0_SUB32: case P0_MUL:
        case P0_AND: case P0_OR: case P0_XOR:
        case P0_SHL: case P0_ASHR: case P0_LSHR:
        case P0_ADD_IMM: case P0_ADD3_IMM: case P0_SUB_IMM: case P0_MUL_IMM: case P0_AND_IMM: case P0_OR_IMM: case P0_XOR_IMM:
        case P0_SHL_IMM: case P0_ASHR_IMM: case P0_LSHR_IMM:
        case P0_ROL32: case P0_ROR32: case P0_ROL64: case P0_ROR64:
        case P0_NEG: case P0_NOT: case P0_NOT32: case P0_LNOT: case P0_SELECT: case P0_SELECT_CMP_IMM:
        case P0_CLZ64: case P0_CTZ64: case P0_POPCNT64:
        case P0_BSWAP32: case P0_BSWAP64: case P0_CRC32Q:
        case P0_CMP: case P0_CMP_IMM:
        case P0_F32_ADD: case P0_F32_SUB: case P0_F32_MUL: case P0_F32_DIV:
        case P0_F32_LT: case P0_F32_GT: case P0_F32_NEG:
        case P0_F32_FROM_INT: case P0_F32_TO_INT:
        case P0_VF32_SPLAT: case P0_VF32_ADD: case P0_VF32_SUB: case P0_VF32_MUL: case P0_VF32_DIV:
        case P0_VI64_SPLAT: case P0_VI64_ADD: case P0_VI64_SUB: case P0_VI64_MUL:
        case P0_VI64_AND: case P0_VI64_OR: case P0_VI64_XOR:
        case P0_VI64_ASHR_IMM: case P0_VI64_LSHR_IMM: case P0_VI64_SHL_IMM:
        case P0_VI64_PMULUDQ: case P0_VI64_CMPGT: case P0_VI64_BLENDV:
        case P0_LEA_SYM: case P0_LEA_FRAME:
            return true;
        default:
            return false;
    }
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
        case P0_CBR_CMP: case P0_CBR_CMP_IMM:              return p0_cbr_label(in->aux);
        default:                                           return -1;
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
    if (in->op == P0_CALL) {
        for (int a = 0; a < (int)in->imm && a < 8; a++) {
            if (in->call_args[a] >= 0) in->call_args[a] += vbase;
        }
    } else if (in->op == P0_LABEL || in->op == P0_BR ||
               in->op == P0_CBR_ZERO || in->op == P0_CBR_NONZERO) {
        in->aux += lbase;
    } else if (in->op == P0_CBR_CMP || in->op == P0_CBR_CMP_IMM) {
        in->aux = p0_cbr_aux(p0_cbr_cc(in->aux), p0_cbr_label(in->aux) + lbase);
    }
}

void p0_inline_calls(P0Module *mod, P0Func *fn) {
    for (int round = 0; round < 3; round++) {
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
                if (cal && cal != fn && cal_live <= 160 && cal->stack_buf_bytes == 0 &&
                    (int)in.imm == cal->param_count && in.imm <= 8 &&
                    out_cnt + cal_live < 4096 && labels_fit) {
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
        if (!fn->insts[i].dead && fn->insts[i].op == P0_CALL) {
            fn->has_calls = true;
            break;
        }
    }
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

static bool p0_pass_constfold(P0Func *fn) {
    int nv = fn->vreg_count;
    if (nv <= 0) return false;
    bool *has_k = (bool *)calloc((size_t)nv, sizeof(bool));
    int64_t *kval = (int64_t *)calloc((size_t)nv, sizeof(int64_t));
    int *def_idx = (int *)malloc((size_t)nv * sizeof(int));
    for (int i = 0; i < nv; i++) def_idx[i] = -1;
    P0TouchedSet touched;
    touched_init(&touched, nv);

    bool changed = false;

    for (int i = 0; i < fn->inst_count; i++) {
        P0Inst *in = &fn->insts[i];
        if (in->dead) continue;

        if (in->op == P0_LABEL) {
            for (int j = 0; j < touched.count; j++) {
                has_k[touched.vregs[j]] = false;
                def_idx[touched.vregs[j]] = -1;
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
            int esz = in->aux < 0 ? -in->aux : in->aux;
            int64_t disp = in->imm + v1 * (int64_t)esz;
            if (fits_i32(disp)) {
                in->op = (esz == 1) ? P0_LOAD8 : (esz == 2) ? P0_LOAD16 : (esz == 4) ? P0_LOAD32 : P0_LOAD64;
                in->src1 = -1;
                in->imm = disp;
                in->aux = (in->aux < 0) ? 1 : 0;
                changed = true;
            }
        } else if (in->op == P0_STORE_IDX && k1) {
            int esz = in->aux < 0 ? -in->aux : in->aux;
            int64_t disp = in->imm + v1 * (int64_t)esz;
            if (fits_i32(disp)) {
                in->op = (esz == 1) ? P0_STORE8 : (esz == 2) ? P0_STORE16 : (esz == 4) ? P0_STORE32 : P0_STORE64;
                in->src1 = in->src2;
                in->src2 = -1;
                in->imm = disp;
                in->aux = 0;
                changed = true;
            }
        }

        /* Fold [base + imm] into load/store displacement */
        if ((in->op == P0_LOAD8 || in->op == P0_LOAD16 || in->op == P0_LOAD32 || in->op == P0_LOAD64 ||
             in->op == P0_STORE8 || in->op == P0_STORE16 || in->op == P0_STORE32 || in->op == P0_STORE64) &&
            in->src0 >= 0 && def_idx[in->src0] >= 0) {
            P0Inst *di = &fn->insts[def_idx[in->src0]];
            if (di->op == P0_ADD_IMM && fits_i32(in->imm + di->imm) &&
                (!fn->vreg_is_local[di->src0] || def_idx[di->src0] < def_idx[in->src0])) {
                in->src0 = di->src0;
                in->imm += di->imm;
                changed = true;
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
                int esz = in->aux < 0 ? -in->aux : in->aux;
                int64_t delta = (di->op == P0_ADD_IMM) ? di->imm : -di->imm;
                int64_t ndisp = in->imm + delta * (int64_t)esz;
                if (fits_i32(ndisp)) {
                    in->src1 = di->src0;
                    in->imm = ndisp;
                    changed = true;
                }
            }
        }

        /* Fold base + (idx << k) into P0_LOAD_IDX / P0_STORE_IDX */
        if ((in->op == P0_LOAD8 || in->op == P0_LOAD16 || in->op == P0_LOAD32 || in->op == P0_LOAD64) &&
            in->src0 >= 0 && def_idx[in->src0] >= 0) {
            P0Inst *di = &fn->insts[def_idx[in->src0]];
            if (di->op == P0_ADD && di->src1 >= 0 && def_idx[di->src1] >= 0) {
                P0Inst *si = &fn->insts[def_idx[di->src1]];
                int esz = (in->op == P0_LOAD8) ? 1 : (in->op == P0_LOAD16) ? 2 : (in->op == P0_LOAD32) ? 4 : 8;
                int want_sh = (esz == 1) ? 0 : (esz == 2) ? 1 : (esz == 4) ? 2 : 3;
                if (si->op == P0_SHL_IMM && si->imm == want_sh && !fn->vreg_is_local[di->src0] && !fn->vreg_is_local[si->src0]) {
                    bool is_signed = (in->aux != 0);
                    in->op = P0_LOAD_IDX;
                    in->src0 = di->src0;
                    in->src1 = si->src0;
                    in->aux = is_signed ? -esz : esz;
                    changed = true;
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
    free(kval);
    free(def_idx);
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
        if (in->op == P0_CALL) {
            for (int a = 0; a < (int)in->imm && a < 8; a++) {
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
                m->op == P0_CBR_CMP || m->op == P0_CBR_CMP_IMM || m->op == P0_RET) { ok = false; break; }
            if (m->dst == tgt || m->src0 == tgt || m->src1 == tgt || m->src2 == tgt) { ok = false; break; }
            if (m->op == P0_CALL) {
                for (int a = 0; a < (int)m->imm && a < 8; a++) {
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
            for (int a = 0; a < (int)in->imm && a < 8; a++) {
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
            in->op == P0_CBR_CMP || in->op == P0_CBR_CMP_IMM || in->op == P0_RET) {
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
    bool *aliased_tgt = (bool *)calloc((size_t)nv, sizeof(bool));
    int *def_idx = (int *)malloc((size_t)nv * sizeof(int));
    for (int i = 0; i < nv; i++) { alias[i] = i; def_idx[i] = -1; }
    /* Every vreg with alias[v] != v, def_idx[v] >= 0 or aliased_tgt[v] is in this set. */
    P0TouchedSet touched;
    touched_init(&touched, nv);
    bool changed = false;

    for (int i = 0; i < fn->inst_count; i++) {
        P0Inst *in = &fn->insts[i];
        if (in->dead) continue;
        if (in->op == P0_LABEL) {
            for (int j = 0; j < touched.count; j++) {
                int32_t v = touched.vregs[j];
                alias[v] = v; def_idx[v] = -1; aliased_tgt[v] = false;
            }
            touched_clear(&touched);
            continue;
        }

        /* Substitute aliased source operands */
        if (in->src0 >= 0 && alias[in->src0] != in->src0) { in->src0 = alias[in->src0]; changed = true; }
        if (in->src1 >= 0 && alias[in->src1] != in->src1) { in->src1 = alias[in->src1]; changed = true; }
        if (in->src2 >= 0 && alias[in->src2] != in->src2) { in->src2 = alias[in->src2]; changed = true; }
        if (in->op == P0_CALL) {
            for (int a = 0; a < (int)in->imm && a < 8; a++) {
                if (in->call_args[a] >= 0 && alias[in->call_args[a]] != in->call_args[a]) {
                    in->call_args[a] = alias[in->call_args[a]];
                    changed = true;
                }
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
static void p0_bce_counted_loop(P0Func *fn, const int *lbl_pos, const P0CountedLoop *loop,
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
        p0_range_step(bi, nv, has_rng, rlo, rhi);
    }
    free(has_rng);
    free(rlo);
    free(rhi);
}

static void p0_pass_bce(P0Func *fn) {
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
                    /* Propagate straight-line affine expressions derived from outer->iv before inner->hdr */
                    for (int k = outer->cond + 1; k < inner->hdr; k++) {
                        const P0Inst *bi = &fn->insts[k];
                        if (bi->dead) continue;
                        if (bi->op == P0_LABEL || bi->dst == outer->iv) break;
                        p0_range_step(bi, nv, orng, olo, ohi);
                    }
                    /* Clear any vreg that gets overwritten inside inner */
                    for (int k = inner->hdr; k <= inner->back; k++) {
                        const P0Inst *bi = &fn->insts[k];
                        if (!bi->dead && bi->dst >= 0 && bi->dst < nv) orng[bi->dst] = false;
                    }
                }
            }
            p0_bce_counted_loop(fn, lbl_pos, inner, orng, olo, ohi);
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
        /* Check if the loop has no calls and all stores target local stack frames (P0_LEA_FRAME) */
        bool loop_stores_frame_only = true;
        for (int k = hdr + 1; k < i; k++) {
            const P0Inst *bi = &fn->insts[k];
            if (bi->dead) continue;
            if (bi->op == P0_CALL) { loop_stores_frame_only = false; break; }
            if (bi->op == P0_STORE8 || bi->op == P0_STORE16 || bi->op == P0_STORE32 ||
                bi->op == P0_STORE64 || bi->op == P0_STORE_IDX ||
                bi->op == P0_VF32_STORE_IDX || bi->op == P0_VI64_STORE_IDX) {
                int32_t root = -1; int64_t off = 0;
                p0_resolve_base(fn, hdr, bi->src0, &root, &off);
                if (!p0_vreg_is_op_before(fn, hdr, root, P0_LEA_FRAME)) {
                    loop_stores_frame_only = false;
                    break;
                }
            }
        }
        int extra_hoisted = 0;
        int vi64_hoisted = 0;
        int hoisted_idx[32];
        int nhoisted = 0;
        for (int k = hdr + 1; k < i; k++) {
            P0Inst *in = &fn->insts[k];
            if (in->dead || hoist_to[k] >= 0) continue;
            if (in->dst < 0 || in->dst >= nv || fn->vreg_is_local[in->dst] || def_cnt[in->dst] != 1)
                continue;
            bool base_hoist = (in->op == P0_LEA_SYM || (in->op == P0_CONST && !fits_i32(in->imm)));
            bool inv_addr = (in->op == P0_ADD_IMM && in->src0 >= 0 && in->src0 < nv &&
                             !written_in_loop[in->src0]);
            bool inv_f32 = ((in->op == P0_F32_ADD || in->op == P0_F32_SUB ||
                             in->op == P0_F32_MUL || in->op == P0_F32_DIV) &&
                            in->src0 >= 0 && in->src0 < nv && !written_in_loop[in->src0] &&
                            in->src1 >= 0 && in->src1 < nv && !written_in_loop[in->src1]);
            bool inv_vi64_ld = (loop_stores_frame_only && in->op == P0_VI64_LOAD_IDX &&
                                in->src1 < 0 && in->src0 >= 0 && in->src0 < nv &&
                                !written_in_loop[in->src0] &&
                                p0_vreg_is_op_before(fn, hdr, in->src0, P0_PARAM) &&
                                vi64_hoisted < 10);
            bool inv_vi64_sh = (in->op == P0_VI64_LSHR_IMM && in->src0 >= 0 && in->src0 < nv &&
                                !written_in_loop[in->src0] && vi64_hoisted < 10);
            if (base_hoist || inv_vi64_ld || inv_vi64_sh || ((inv_addr || inv_f32) && extra_hoisted < 4)) {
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
                            for (int a = 0; a < (int)mi->imm && a < 8; a++)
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
                if (inv_vi64_ld || inv_vi64_sh) vi64_hoisted++;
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
        int32_t exit_lbl = p0_cbr_label(fn->insts[loop.cond].aux);
        int exit_pos = (exit_lbl >= 0 && exit_lbl < fn->label_count) ? lbl_pos[exit_lbl] : -1;
        if (exit_pos <= loop.back) continue;

        bool ok = true;
        typedef struct { int32_t base_v; int64_t foff; int64_t disp; int sz; int32_t aux; bool stored; int32_t vreg; } LSlot;
        LSlot slots[24];
        int nslots = 0;
        for (int k = loop.cond + 1; k < loop.back; k++) {
            const P0Inst *in = &fn->insts[k];
            if (in->dead) continue;
            if (in->op == P0_LABEL || in->op == P0_BR || in->op == P0_CBR_ZERO || in->op == P0_CBR_NONZERO ||
                in->op == P0_CBR_CMP || in->op == P0_CBR_CMP_IMM || in->op == P0_CALL || in->op == P0_RET ||
                in->op == P0_STORE_IDX || in->op == P0_LOAD_IDX) {
                ok = false; break;
            }
            bool is_ld = (in->op == P0_LOAD8 || in->op == P0_LOAD16 || in->op == P0_LOAD32 || in->op == P0_LOAD64);
            bool is_st = (in->op == P0_STORE8 || in->op == P0_STORE16 || in->op == P0_STORE32 || in->op == P0_STORE64);
            if (!is_ld && !is_st) continue;
            if (in->src0 < 0 || !is_frame[in->src0] || escaped[in->src0]) { ok = false; break; }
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

        int exit_refs = 0;
        for (int k = 0; k < fn->inst_count; k++) {
            if (fn->insts[k].dead) continue;
            if (p0_branch_label(&fn->insts[k]) == exit_lbl) exit_refs++;
        }
        if (exit_refs != 1) continue;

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

        P0Inst *out = (P0Inst *)malloc((size_t)(fn->inst_count + nslots * 2 + 8) * sizeof(P0Inst));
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
            if (i == exit_pos) {
                for (int s = 0; s < nslots; s++) {
                    if (!slots[s].stored) continue;
                    P0Op sop = (slots[s].sz == 1) ? P0_STORE8 : (slots[s].sz == 2) ? P0_STORE16 :
                               (slots[s].sz == 4) ? P0_STORE32 : P0_STORE64;
                    out[oc++] = p0_at_src_of(p0_make_inst(sop, -1, slots[s].base_v, slots[s].vreg, slots[s].disp, 0), &hdr_ref);
                }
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
                    for (int a = 0; a < (int)oi->imm && a < 8; a++) {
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
                    if (bi->aux != 4 || bi->src1 != loop.iv || bi->src0 < 0 || bi->dst < 0) { ok = false; break; }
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
                    if (bi->aux != 4 || bi->src1 != loop.iv || bi->src0 < 0 || bi->src2 < 0 || !vec_vreg[bi->src2]) {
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

            P0Inst *out = (P0Inst *)malloc((size_t)(fn->inst_count + 128) * sizeof(P0Inst));
            int oc = 0;
            for (int j = 0; j < loop.hdr; j++) out[oc++] = fn->insts[j];

            /* Vector loop entry guards (exact bounds-check & limit preservation) */
            if (cond.op == P0_CBR_CMP_IMM) {
                int64_t eff = cond.imm;
                if (min_bchk < eff) eff = min_bchk;
                out[oc++] = p0_at_src_of(p0_make_inst(P0_CONST, lim_m7, -1, -1, eff - 7, 0), &cond);
            } else {
                if (min_bchk < (1LL << 60)) {
                    out[oc++] = p0_at_src_of(p0_make_inst(P0_CBR_CMP_IMM, -1, cond.src1, -1, min_bchk,
                                                          p0_cbr_aux(P0_CC_GT, tail_lbl)), &cond);
                }
                out[oc++] = p0_at_src_of(p0_make_inst(P0_CBR_CMP_IMM, -1, cond.src1, -1, 7,
                                                      p0_cbr_aux(P0_CC_LT, tail_lbl)), &cond);
                out[oc++] = p0_at_src_of(p0_make_inst(P0_SUB_IMM, lim_m7, cond.src1, -1, 7, 0), &cond);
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

            /* Emit 8-wide AVX2 main loop */
            out[oc++] = p0_at_src_of(p0_make_inst(P0_LABEL, -1, -1, -1, 0, vec_lbl), &cond);
            out[oc++] = p0_at_src_of(p0_make_inst(P0_CBR_CMP, -1, loop.iv, lim_m7, 0,
                                                  p0_cbr_aux(P0_CC_GE, tail_lbl)), &cond);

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
                } else if (bi.op == P0_STORE_IDX) {
                    bi.op = P0_VF32_STORE_IDX; bi.src0 = s0; bi.src1 = loop.iv; bi.src2 = s2;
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
            out[oc++] = p0_at_src_of(p0_make_inst(P0_ADD_IMM, loop.iv, loop.iv, -1, 8, 0), &fn->insts[last_live]);
            out[oc++] = p0_at_src_of(p0_make_inst(P0_BR, -1, -1, -1, 0, vec_lbl), &fn->insts[loop.back]);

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
                    for (int a = 0; a < (int)oi->imm && a < 8; a++) {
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
                    if (!vec_vreg[bi->src2] && in_loop_def[bi->src2]) { ok = false; break; }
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
                    }
                }
            }

            int32_t vec_lbl = exact_mul4 ? tail_lbl : p0_new_label(fn);
            int32_t done_lbl = (full_unroll4 && !exact_mul4) ? p0_new_label(fn) : -1;
            int old_nv = fn->vreg_count;
            int32_t *splat_v = (int32_t *)malloc((size_t)old_nv * sizeof(int32_t));
            int32_t *vmap = (int32_t *)malloc((size_t)old_nv * sizeof(int32_t));
            for (int v = 0; v < old_nv; v++) { splat_v[v] = -1; vmap[v] = v; }

            /* Track splatted immediate constants for ADD_IMM/SUB_IMM/MUL_IMM/CONST on vectors */
            int64_t imm_vals[16];
            int32_t imm_splats[16];
            int nimm = 0;

            P0Inst *out = (P0Inst *)malloc((size_t)(fn->inst_count + 400) * sizeof(P0Inst));
            int oc = 0;
            for (int j = 0; j < loop.hdr; j++) out[oc++] = fn->insts[j];

            /* Runtime alias guard for distinct P0_PARAM pointers: allow p == q || |p - q| >= 32 */
            for (int e = 0; e < nalias; e++) {
                int32_t ok_lbl = p0_new_label(fn);
                int32_t d1 = p0_new_vreg(fn, false);
                int32_t d2 = p0_new_vreg(fn, false);
                out[oc++] = p0_at_src_of(p0_make_inst(P0_SUB, d1, alias_p[e], alias_q[e], 0, 0), &cond);
                out[oc++] = p0_at_src_of(p0_make_inst(P0_CBR_ZERO, -1, d1, -1, 0, ok_lbl), &cond);
                out[oc++] = p0_at_src_of(p0_make_inst(P0_ADD_IMM, d2, d1, -1, 31, 0), &cond);
                out[oc++] = p0_at_src_of(p0_make_inst(P0_CBR_CMP_IMM, -1, d2, -1, 63,
                                                      p0_cbr_aux(P0_CC_ULT, tail_lbl)), &cond);
                out[oc++] = p0_at_src_of(p0_make_inst(P0_LABEL, -1, -1, -1, 0, ok_lbl), &cond);
            }

            /* Entry guard for non-exact loops (skipped when full_unroll4) */
            int32_t lim_m3 = -1;
            if (!exact_mul4 && !full_unroll4) {
                if (cond.op == P0_CBR_CMP_IMM) {
                    int64_t eff = cond.imm;
                    if (min_bchk < eff) eff = min_bchk;
                    lim_m3 = -2; /* use immediate eff - 3 */
                    (void)eff;
                } else {
                    lim_m3 = p0_new_vreg(fn, false);
                    if (min_bchk < (1LL << 60)) {
                        out[oc++] = p0_at_src_of(p0_make_inst(P0_CBR_CMP_IMM, -1, cond.src1, -1, min_bchk,
                                                              p0_cbr_aux(P0_CC_GT, tail_lbl)), &cond);
                    }
                    out[oc++] = p0_at_src_of(p0_make_inst(P0_CBR_CMP_IMM, -1, cond.src1, -1, 3,
                                                          p0_cbr_aux(P0_CC_LT, tail_lbl)), &cond);
                    out[oc++] = p0_at_src_of(p0_make_inst(P0_SUB_IMM, lim_m3, cond.src1, -1, 3, 0), &cond);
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
                                    for (int a = 0; a < (int)mi->imm && a < 8; a++)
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
                                out[fuse_ld].dead = true;
                                out[oc++] = p0_at_src_of(p0_make_inst(P0_VI64_BROADCAST_IDX, sp,
                                                                      fn->insts[fuse_ld].src0,
                                                                      fn->insts[fuse_ld].src1,
                                                                      fn->insts[fuse_ld].imm, 0), bi);
                            } else {
                                out[oc++] = p0_at_src_of(p0_make_inst(P0_VI64_SPLAT, sp, sv, -1, 0, 0), bi);
                            }
                        }
                    }
                } else if (bi->op == P0_STORE_IDX && bi->src2 >= 0 && !in_loop_def[bi->src2] && splat_v[bi->src2] < 0) {
                    int32_t sp = p0_new_vreg(fn, false);
                    splat_v[bi->src2] = sp;
                    out[oc++] = p0_at_src_of(p0_make_inst(P0_VI64_SPLAT, sp, bi->src2, -1, 0, 0), bi);
                } else if (((bi->op == P0_ADD_IMM || bi->op == P0_SUB_IMM || bi->op == P0_MUL_IMM) && vec_vreg[bi->src0]) ||
                           (bi->op == P0_SELECT_CMP_IMM && vec_vreg[bi->src0]) ||
                           (bi->op == P0_CONST && bi->dst >= 0 && is_const_v[bi->dst])) {
                    bool have = false;
                    for (int m = 0; m < nimm; m++) if (imm_vals[m] == bi->imm) have = true;
                    if (!have && nimm < 16) {
                        int32_t cv = p0_new_vreg(fn, false);
                        int32_t sp = p0_new_vreg(fn, false);
                        out[oc++] = p0_at_src_of(p0_make_inst(P0_CONST, cv, -1, -1, bi->imm, 0), bi);
                        out[oc++] = p0_at_src_of(p0_make_inst(P0_VI64_SPLAT, sp, cv, -1, 0, 0), bi);
                        imm_vals[nimm] = bi->imm; imm_splats[nimm] = sp; nimm++;
                    }
                }
            }

            /* Emit 4-wide AVX2 i64 main loop (or 4x straight-line full unroll for exact 16-element loops) */
            if (!full_unroll4) {
                if (exact_mul4) {
                    out[oc++] = fn->insts[loop.hdr];
                    out[oc++] = cond;
                } else if (cond.op == P0_CBR_CMP_IMM) {
                    int64_t eff = cond.imm;
                    if (min_bchk < eff) eff = min_bchk;
                    out[oc++] = p0_at_src_of(p0_make_inst(P0_LABEL, -1, -1, -1, 0, vec_lbl), &cond);
                    out[oc++] = p0_at_src_of(p0_make_inst(P0_CBR_CMP_IMM, -1, loop.iv, -1, eff - 3,
                                                          p0_cbr_aux(P0_CC_GE, tail_lbl)), &cond);
                } else {
                    out[oc++] = p0_at_src_of(p0_make_inst(P0_LABEL, -1, -1, -1, 0, vec_lbl), &cond);
                    out[oc++] = p0_at_src_of(p0_make_inst(P0_CBR_CMP, -1, loop.iv, lim_m3, 0,
                                                          p0_cbr_aux(P0_CC_GE, tail_lbl)), &cond);
                }
            }

            int n_unroll = full_unroll4 ? full_vec_iters : 1;
            for (int u = 0; u < n_unroll; u++) {
                for (int v = 0; v < old_nv; v++) vmap[v] = v;
                int64_t disp_add = full_unroll4 ? (init_v + (int64_t)u * 4) * 8 : 0;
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
                        out[oc++] = bi;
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
                        }
                    } else if (bi.op == P0_STORE_IDX) {
                        bi.op = P0_VI64_STORE_IDX; bi.src0 = bi.src0; bi.src2 = s2;
                        if (full_unroll4) {
                            bi.src1 = (bi.src1 == loop.iv) ? -1 : idx_inv[bi.src1];
                            bi.imm += disp_add;
                        } else {
                            bi.src1 = vmap[bi.src1];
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
                        out[oc++] = p0_at_src_of(p0_make_inst(P0_VI64_LSHR_IMM, hi0, s0, -1, 32, 0), &bi);
                        out[oc++] = p0_at_src_of(p0_make_inst(P0_VI64_LSHR_IMM, hi1, s1, -1, 32, 0), &bi);
                        out[oc++] = p0_at_src_of(p0_make_inst(P0_VI64_PMULUDQ, m1, s0, hi1, 0, 0), &bi);
                        out[oc++] = p0_at_src_of(p0_make_inst(P0_VI64_PMULUDQ, m2, hi0, s1, 0, 0), &bi);
                        out[oc++] = p0_at_src_of(p0_make_inst(P0_VI64_ADD, m3, m1, m2, 0, 0), &bi);
                        out[oc++] = p0_at_src_of(p0_make_inst(P0_VI64_SHL_IMM, m4, m3, -1, 32, 0), &bi);
                        out[oc++] = p0_at_src_of(p0_make_inst(P0_VI64_PMULUDQ, lo, s0, s1, 0, 0), &bi);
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
                            out[oc++] = p0_at_src_of(p0_make_inst(P0_VI64_LSHR_IMM, hi0, s0, -1, 32, 0), &bi);
                            out[oc++] = p0_at_src_of(p0_make_inst(P0_VI64_PMULUDQ, m1, hi0, sp, 0, 0), &bi);
                            out[oc++] = p0_at_src_of(p0_make_inst(P0_VI64_SHL_IMM, m2, m1, -1, 32, 0), &bi);
                            out[oc++] = p0_at_src_of(p0_make_inst(P0_VI64_PMULUDQ, lo, s0, sp, 0, 0), &bi);
                            bi = p0_at_src_of(p0_make_inst(P0_VI64_ADD, dst, lo, m2, 0, 0), &bi);
                        } else {
                            bi.op = (bi.op == P0_ADD_IMM) ? P0_VI64_ADD : (bi.op == P0_SUB_IMM) ? P0_VI64_SUB : P0_VI64_MUL;
                            bi.dst = dst; bi.src0 = s0; bi.src1 = sp; bi.imm = 0;
                        }
                    } else if (bi.op == P0_SELECT_CMP_IMM) {
                        int32_t sp = -1;
                        for (int m = 0; m < nimm; m++) if (imm_vals[m] == bi.imm) { sp = imm_splats[m]; break; }
                        int32_t mask_v = p0_new_vreg(fn, false);
                        out[oc++] = p0_at_src_of(p0_make_inst(P0_VI64_CMPGT, mask_v, s0, sp, 0, 0), &bi);
                        P0Inst bl = p0_make_inst(P0_VI64_BLENDV, dst, mask_v, s1, 0, 0);
                        bl.src2 = s2;
                        bi = p0_at_src_of(bl, &bi);
                    }
                    out[oc++] = bi;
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
                        out[oc++] = bi;
                    }
                }
                if (exact_mul4) {
                    new_after_tail = oc;
                    for (int j = loop.back + 1; j < fn->inst_count; j++) out[oc++] = fn->insts[j];
                } else {
                    out[oc++] = p0_at_src_of(p0_make_inst(P0_BR, -1, -1, -1, 0, done_lbl), &fn->insts[loop.back]);
                    for (int j = loop.hdr; j <= loop.back; j++) out[oc++] = fn->insts[j];
                    out[oc++] = p0_at_src_of(p0_make_inst(P0_LABEL, -1, -1, -1, 0, done_lbl), &fn->insts[loop.back]);
                    new_after_tail = oc;
                    for (int j = loop.back + 1; j < fn->inst_count; j++) out[oc++] = fn->insts[j];
                }
            } else {
                out[oc++] = p0_at_src_of(p0_make_inst(P0_ADD_IMM, loop.iv, loop.iv, -1, 4, 0), &fn->insts[last_live]);
                out[oc++] = p0_at_src_of(p0_make_inst(P0_BR, -1, -1, -1, 0, vec_lbl), &fn->insts[loop.back]);
                new_after_tail = exact_mul4 ? oc : oc + (loop.back - loop.hdr) + 1;
                int resume_from = exact_mul4 ? (loop.back + 1) : loop.hdr;
                for (int j = resume_from; j < fn->inst_count; j++) out[oc++] = fn->insts[j];
            }

            free(fn->insts);
            fn->insts = out;
            fn->inst_count = oc;
            fn->inst_cap = oc + 16;
            min_pos = new_after_tail;
            found = true;

            free(splat_v); free(vmap);
            free(in_loop_def); free(vec_vreg); free(is_idx_add); free(is_const_v);
            free(idx_inv); free(const_val);
        }
        free(lbl_pos);
        if (!found) break;
    }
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
                           bi->op == P0_CBR_CMP || bi->op == P0_CBR_CMP_IMM || bi->op == P0_BR) {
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
        case P0_ADD: case P0_SUB: case P0_ADD32: case P0_SUB32: case P0_MUL:
        case P0_AND: case P0_OR: case P0_XOR: case P0_SHL: case P0_LSHR: case P0_ASHR:
        case P0_ADD_IMM: case P0_SUB_IMM: case P0_MUL_IMM: case P0_SHL_IMM: case P0_LSHR_IMM: case P0_ASHR_IMM:
        case P0_AND_IMM: case P0_OR_IMM: case P0_XOR_IMM: case P0_LEA_FRAME:
        case P0_VI64_LSHR_IMM:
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

        /* Basic-block boundary resets tables */
        if (in->op == P0_LABEL || in->op == P0_BR || in->op == P0_CBR_ZERO ||
            in->op == P0_CBR_NONZERO || in->op == P0_CBR_CMP || in->op == P0_CBR_CMP_IMM ||
            in->op == P0_CALL || in->op == P0_RET) {
            ntbl = 0;
            nst = 0;
            nbchk = 0;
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
        if (p0_cse_eligible(in->op) && in->dst >= 0) {
            int32_t s0 = in->src0, s1 = in->src1;
            if (p0_cse_commutative(in->op) && s0 > s1) { int32_t t = s0; s0 = s1; s1 = t; }
            int max_dist = (in->op == P0_VI64_LSHR_IMM) ? 48 : 24;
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

static bool p0_pass_if_convert(P0Func *fn) {
    int nl = fn->label_count;
    if (nl <= 0 || fn->inst_count < 4) return false;

    int *lbl_refs = (int *)calloc((size_t)nl, sizeof(int));
    for (int i = 0; i < fn->inst_count; i++) {
        const P0Inst *in = &fn->insts[i];
        if (in->dead) continue;
        int32_t lbl = p0_branch_label(in);
        if (lbl >= 0 && lbl < nl) lbl_refs[lbl]++;
    }

    bool any = false;
    P0Inst *out = (P0Inst *)malloc((size_t)(fn->inst_count + 64) * sizeof(P0Inst));
    int cap = fn->inst_count + 64;
    int oc = 0;

    for (int i = 0; i < fn->inst_count; i++) {
        P0Inst *in = &fn->insts[i];
        if (in->dead) continue;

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
                    if (!p0_op_is_pure(bi->op) || bi->op == P0_MOV || bi->dst < 0) {
                        /* Allow MOV only as second inst copying body[0].dst -> target */
                        if (bi->op == P0_MOV && nb == 1 && bi->src0 == fn->insts[body[0]].dst &&
                            bi->dst >= 0 && !fn->vreg_is_local[fn->insts[body[0]].dst]) {
                            body[nb++] = k;
                            continue;
                        }
                        ok = false;
                        break;
                    }
                    if (nb >= 2) { ok = false; break; }
                    body[nb++] = k;
                }
                /* Match either: (1) single pure inst writing `target`, or (2) pure inst -> temp; target = MOV(temp) */
                if (ok && lbl_idx > i && (nb == 1 || (nb == 2 && fn->insts[body[1]].op == P0_MOV))) {
                    P0Inst op_inst = fn->insts[body[0]];
                    int32_t target = (nb == 1) ? op_inst.dst : fn->insts[body[1]].dst;
                    /* Ensure op_inst doesn't clobber anything else and target is a valid vreg */
                    if (target >= 0 && target < fn->vreg_count) {
                        if (oc + 4 >= cap) {
                            cap *= 2;
                            out = (P0Inst *)realloc(out, (size_t)cap * sizeof(P0Inst));
                        }
                        int32_t alt_v  = p0_new_vreg(fn, false);
                        P0CmpOp true_cc = p0_invert_cc(p0_cbr_cc(in->aux));
                        if (in->op == P0_CBR_CMP_IMM) {
                            op_inst.dst = alt_v;
                            out[oc++] = op_inst;
                            P0Inst sel = p0_make_inst(P0_SELECT_CMP_IMM, target, in->src0, alt_v, in->imm, (int32_t)true_cc);
                            sel.src2 = target;
                            out[oc++] = p0_at_src_of(sel, &fn->insts[body[nb - 1]]);
                        } else {
                            int32_t cond_v = p0_new_vreg(fn, false);
                            out[oc++] = p0_at_src_of(p0_make_inst(P0_CMP, cond_v, in->src0, in->src1, 0, (int32_t)true_cc), in);
                            op_inst.dst = alt_v;
                            out[oc++] = op_inst;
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

static int p0_strip_mask(const P0Func *fn, const int *def_idx, int32_t v, int64_t mask) {
    if (v >= 0 && def_idx[v] >= 0) {
        const P0Inst *di = &fn->insts[def_idx[v]];
        if (di->op == P0_AND_IMM && di->imm == mask && di->src0 >= 0) return di->src0;
    }
    return v;
}

static bool p0_match_le32_byte(const P0Func *fn, const int *def_idx, int32_t v, int want_sh, int32_t *out_ld_idx) {
    if (v < 0 || def_idx[v] < 0) return false;
    int pos = def_idx[v];
    if (want_sh > 0) {
        const P0Inst *sh = &fn->insts[pos];
        if (sh->op != P0_SHL_IMM || sh->imm != want_sh || sh->src0 < 0 || def_idx[sh->src0] < 0) return false;
        pos = def_idx[sh->src0];
    }
    const P0Inst *ld = &fn->insts[pos];
    if ((ld->op == P0_LOAD8 && ld->aux == 0) || (ld->op == P0_LOAD_IDX && ld->aux == 1)) {
        *out_ld_idx = pos;
        return true;
    }
    return false;
}

static bool p0_match_le32_or(const P0Func *fn, const int *def_idx, int32_t v,
                             int32_t *out_ld0, int32_t *out_ld1, int32_t *out_ld2, int32_t *out_ld3) {
    if (v < 0 || def_idx[v] < 0) return false;
    const P0Inst *o3 = &fn->insts[def_idx[v]];
    if (o3->op != P0_OR || o3->src0 < 0 || o3->src1 < 0) return false;
    int32_t ld3 = -1, rem2 = -1;
    if (p0_match_le32_byte(fn, def_idx, o3->src1, 24, &ld3)) rem2 = o3->src0;
    else if (p0_match_le32_byte(fn, def_idx, o3->src0, 24, &ld3)) rem2 = o3->src1;
    else return false;

    if (rem2 < 0 || def_idx[rem2] < 0) return false;
    const P0Inst *o2 = &fn->insts[def_idx[rem2]];
    if (o2->op != P0_OR || o2->src0 < 0 || o2->src1 < 0) return false;
    int32_t ld2 = -1, rem1 = -1;
    if (p0_match_le32_byte(fn, def_idx, o2->src1, 16, &ld2)) rem1 = o2->src0;
    else if (p0_match_le32_byte(fn, def_idx, o2->src0, 16, &ld2)) rem1 = o2->src1;
    else return false;

    if (rem1 < 0 || def_idx[rem1] < 0) return false;
    const P0Inst *o1 = &fn->insts[def_idx[rem1]];
    if (o1->op != P0_OR || o1->src0 < 0 || o1->src1 < 0) return false;
    int32_t ld1 = -1, ld0 = -1;
    if (p0_match_le32_byte(fn, def_idx, o1->src1, 8, &ld1) && p0_match_le32_byte(fn, def_idx, o1->src0, 0, &ld0)) {
        /* matched */
    } else if (p0_match_le32_byte(fn, def_idx, o1->src0, 8, &ld1) && p0_match_le32_byte(fn, def_idx, o1->src1, 0, &ld0)) {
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
            in->op == P0_CALL || in->op == P0_RET) {
            for (int j = 0; j < touched.count; j++) def_idx[touched.vregs[j]] = -1;
            touched_clear(&touched);
            last_mem_mod = i;
            nst = 0;
            continue;
        }

        /* 1. LE64 load: OR(SHL_IMM(hi_le32 [& 0xffffffff], 32), lo_le32 [& 0xffffffff]) */
        if (in->op == P0_OR && in->dst >= 0 && in->src0 >= 0 && in->src1 >= 0) {
            int32_t hi_sh = -1, lo_v = -1;
            if (def_idx[in->src0] >= 0 && fn->insts[def_idx[in->src0]].op == P0_SHL_IMM &&
                fn->insts[def_idx[in->src0]].imm == 32) {
                hi_sh = fn->insts[def_idx[in->src0]].src0; lo_v = in->src1;
            } else if (def_idx[in->src1] >= 0 && fn->insts[def_idx[in->src1]].op == P0_SHL_IMM &&
                       fn->insts[def_idx[in->src1]].imm == 32) {
                hi_sh = fn->insts[def_idx[in->src1]].src0; lo_v = in->src0;
            }
            if (hi_sh >= 0 && lo_v >= 0) {
                int32_t hi_base = p0_strip_mask(fn, def_idx, hi_sh, 0xFFFFFFFFLL);
                int32_t lo_base = p0_strip_mask(fn, def_idx, lo_v, 0xFFFFFFFFLL);
                int32_t a0, a1, a2, a3, b0, b1, b2, b3;
                if (p0_match_le32_or(fn, def_idx, lo_base, &a0, &a1, &a2, &a3) &&
                    p0_match_le32_or(fn, def_idx, hi_base, &b0, &b1, &b2, &b3)) {
                    int earliest = a0 < b0 ? a0 : b0;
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
            if (p0_match_le32_or(fn, def_idx, in->dst, &ld0, &ld1, &ld2, &ld3)) {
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
                    int32_t v0 = p0_strip_mask(fn, def_idx, (s0->op == P0_STORE8) ? s0->src1 : s0->src2, 255);
                    int32_t v1 = p0_strip_mask(fn, def_idx, (s1->op == P0_STORE8) ? s1->src1 : s1->src2, 255);
                    int32_t v2 = p0_strip_mask(fn, def_idx, (s2->op == P0_STORE8) ? s2->src1 : s2->src2, 255);
                    int32_t v3 = p0_strip_mask(fn, def_idx, (s3->op == P0_STORE8) ? s3->src1 : s3->src2, 255);
                    bool v_ok = (v0 >= 0 && v1 >= 0 && v2 >= 0 && v3 >= 0 &&
                                 def_idx[v1] >= 0 && def_idx[v2] >= 0 && def_idx[v3] >= 0);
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
        for (int iter = 0; iter < 5; iter++) {
            memset(uses, 0, (size_t)nv * sizeof(int));
            for (int i = 0; i < fn->inst_count; i++) {
                const P0Inst *in = &fn->insts[i];
                if (in->dead) continue;
                if (in->src0 >= 0) uses[in->src0]++;
                if (in->src1 >= 0) uses[in->src1]++;
                if (in->src2 >= 0) uses[in->src2]++;
                if (in->op == P0_CALL) {
                    for (int a = 0; a < (int)in->imm && a < 8; a++)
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
            if (in->op == P0_CALL) {
                for (int a = 0; a < (int)in->imm && a < 8; a++) {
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
        P0CountedLoop loop;
        if (!p0_match_counted_loop(fn, lbl_pos, i, &loop)) continue;
        P0Inst *ci = &fn->insts[loop.cond];
        if (ci->op != P0_CBR_CMP_IMM) continue;
        int64_t init_v = 0;
        if (!p0_iv_init_const(fn, loop.hdr, loop.iv, &init_v) || init_v >= ci->imm) continue;

        int32_t hdr_lbl = fn->insts[loop.hdr].aux;
        int32_t exit_lbl = p0_cbr_label(ci->aux);
        if (!p0_cbr_label_fits(hdr_lbl) || exit_lbl < 0 || exit_lbl >= fn->label_count) continue;
        if (p0_next_live(fn, loop.back) != lbl_pos[exit_lbl]) continue;

        /* Verify hdr_lbl is targeted ONLY by loop.back (so entry is strictly straight-line fallthrough) */
        int hdr_refs = 0;
        for (int j = 0; j < fn->inst_count; j++) {
            if (!fn->insts[j].dead && p0_branch_label(&fn->insts[j]) == hdr_lbl) hdr_refs++;
        }
        if (hdr_refs != 1) continue;

        /* Rotate: drop top condition, turn back-edge into conditional `if iv < N goto hdr_lbl` */
        P0Inst back_cond = *ci;
        back_cond.aux = p0_cbr_aux(P0_CC_LT, hdr_lbl);
        ci->dead = true;
        fn->insts[loop.back] = back_cond;
    }
    free(lbl_pos);
}

/* ============================================================================
 * Full Plane-0 Optimization Pipeline
 * ============================================================================ */

void p0_optimize_func(P0Module *mod, P0Func *fn) {
    if (mod) p0_inline_calls(mod, fn);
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
    p0_pass_if_convert(fn);
    p0_pass_bce(fn);
    p0_pass_le_idioms(fn);
    p0_pass_dce(fn);
    p0_pass_licm(fn);
    for (int p = 0; p < 3; p++) {
        if (!p0_pass_loop_sroa(fn)) break;
    }
    p0_pass_autovec_f32(fn);
    p0_pass_autovec_i64(fn);
    p0_pass_bce(fn);
    p0_pass_licm(fn);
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
    p0_pass_rotate_loops(fn);
}
