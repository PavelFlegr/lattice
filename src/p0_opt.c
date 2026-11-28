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
        case P0_ADD_IMM: case P0_SUB_IMM: case P0_AND_IMM: case P0_OR_IMM: case P0_XOR_IMM:
        case P0_SHL_IMM: case P0_ASHR_IMM: case P0_LSHR_IMM:
        case P0_ROL32: case P0_ROR32: case P0_ROL64: case P0_ROR64:
        case P0_NEG: case P0_NOT: case P0_NOT32: case P0_LNOT: case P0_SELECT:
        case P0_CLZ64: case P0_CTZ64: case P0_POPCNT64:
        case P0_BSWAP32: case P0_BSWAP64: case P0_CRC32Q:
        case P0_CMP: case P0_CMP_IMM:
        case P0_F32_ADD: case P0_F32_SUB: case P0_F32_MUL: case P0_F32_DIV:
        case P0_F32_LT: case P0_F32_GT: case P0_F32_NEG:
        case P0_F32_FROM_INT: case P0_F32_TO_INT:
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
        int cc = in->aux >> 16;
        int lbl = (in->aux & 0xFFFF) + lbase;
        in->aux = (cc << 16) | (lbl & 0xFFFF);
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
                if (cal && cal != fn && cal->inst_count <= 160 && cal->stack_buf_bytes == 0 &&
                    (int)in.imm == cal->param_count && in.imm <= 8 &&
                    out_cnt + cal->inst_count < 4096) {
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
                            PUSH_OUT(mv);
                        } else if (ci.op == P0_RET) {
                            if (in.dst >= 0) {
                                P0Inst mv = {0};
                                mv.src1 = -1; mv.src2 = -1;
                                if (ci.src0 >= 0) {
                                    mv.op = P0_MOV; mv.dst = in.dst; mv.src0 = ci.src0;
                                } else {
                                    mv.op = P0_CONST; mv.dst = in.dst; mv.src0 = -1; mv.imm = 0;
                                }
                                PUSH_OUT(mv);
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
                                PUSH_OUT(br);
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
                        PUSH_OUT(z);
                    }
                    if (need_ret_lbl) {
                        P0Inst lb = {0};
                        lb.op = P0_LABEL; lb.dst = -1; lb.src0 = -1; lb.src1 = -1; lb.src2 = -1;
                        lb.aux = ret_lbl;
                        PUSH_OUT(lb);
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

    bool changed = false;

    for (int i = 0; i < fn->inst_count; i++) {
        P0Inst *in = &fn->insts[i];
        if (in->dead) continue;

        if (in->op == P0_LABEL) {
            memset(has_k, 0, (size_t)nv * sizeof(bool));
            for (int v = 0; v < nv; v++) def_idx[v] = -1;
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
                   (in->op == P0_ADD || in->op == P0_AND || in->op == P0_OR || in->op == P0_XOR)) {
            int32_t other = in->src1;
            in->src0 = other; in->src1 = -1; in->imm = v0;
            if (in->op == P0_ADD) in->op = (v0 == 0) ? P0_MOV : P0_ADD_IMM;
            else if (in->op == P0_AND) in->op = (v0 == -1) ? P0_MOV : P0_AND_IMM;
            else if (in->op == P0_OR) in->op = (v0 == 0) ? P0_MOV : P0_OR_IMM;
            else if (in->op == P0_XOR) in->op = (v0 == 0) ? P0_MOV : P0_XOR_IMM;
            changed = true;
        }

        if (in->op == P0_XOR && in->src0 == in->src1) {
            in->op = P0_CONST; in->src0 = -1; in->src1 = -1; in->imm = 0; changed = true;
        } else if (in->op == P0_SUB && in->src0 == in->src1) {
            in->op = P0_CONST; in->src0 = -1; in->src1 = -1; in->imm = 0; changed = true;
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

        /* Update tracking for dst */
        if (in->dst >= 0) {
            if (in->op == P0_CONST) {
                has_k[in->dst] = true;
                kval[in->dst] = in->imm;
            } else {
                has_k[in->dst] = false;
            }
            def_idx[in->dst] = i;
        }
    }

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
    bool changed = false;

    for (int i = 0; i < fn->inst_count; i++) {
        P0Inst *in = &fn->insts[i];
        if (in->dead) continue;
        if (in->op == P0_LABEL) {
            for (int v = 0; v < nv; v++) def_idx[v] = -1;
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
                if (x2 >= 0 && def_idx[x2] >= 0) {
                    P0Inst *m2 = &fn->insts[def_idx[x2]];
                    if (m2->op == P0_AND_IMM && (uint64_t)m2->imm == 0xFFFFFFFFULL) {
                        x2 = m2->src0;
                        shr_in_masked32 = true;
                    }
                }
                if (x1 == x2 && x1 >= 0) {
                    /* Ensure x1 was not redefined between the earlier shift and this OR/XOR */
                    int first_pos = (pos_shl < pos_shr) ? pos_shl : pos_shr;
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

        if (in->dst >= 0) def_idx[in->dst] = i;
    }

    free(def_idx);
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
    bool changed = false;

    for (int i = 0; i < fn->inst_count; i++) {
        P0Inst *in = &fn->insts[i];
        if (in->dead) continue;
        if (in->op == P0_LABEL) {
            for (int v = 0; v < nv; v++) { alias[v] = v; def_idx[v] = -1; }
            memset(aliased_tgt, 0, (size_t)nv * sizeof(bool));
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
                if (!clobbered) {
                    P0CmpOp cc = (P0CmpOp)ci->aux;
                    if (in->op == P0_CBR_ZERO) cc = p0_invert_cc(cc);
                    int lbl = in->aux;
                    in->op = (ci->op == P0_CMP) ? P0_CBR_CMP : P0_CBR_CMP_IMM;
                    in->src0 = ci->src0;
                    in->src1 = ci->src1;
                    in->imm = ci->imm;
                    in->aux = ((int)cc << 16) | (lbl & 0xFFFF);
                    changed = true;
                }
            }
        }

        /* Invalidate aliases pointing to in->dst ONLY if in->dst was actually aliased */
        if (in->dst >= 0) {
            if (aliased_tgt[in->dst]) {
                for (int v = 0; v < nv; v++) {
                    if (alias[v] == in->dst) alias[v] = v;
                }
                aliased_tgt[in->dst] = false;
            }
            if (in->op == P0_MOV && in->src0 >= 0) {
                int32_t root = alias[in->src0];
                alias[in->dst] = root;
                if (root != in->dst) aliased_tgt[root] = true;
            } else {
                alias[in->dst] = in->dst;
            }
            def_idx[in->dst] = i;
        }
    }

    free(alias);
    free(aliased_tgt);
    free(def_idx);
    return changed;
}

/* ============================================================================
 * Pass 5: Bounds-Check Elimination (BCE)
 * ============================================================================ */

static void p0_pass_bce(P0Func *fn) {
    int nv = fn->vreg_count;
    if (nv <= 0) return;

    /* 1. Eliminate statically safe bounds checks (const or bitmask < arr_len) */
    int *def_idx = (int *)malloc((size_t)nv * sizeof(int));
    for (int i = 0; i < nv; i++) def_idx[i] = -1;
    for (int i = 0; i < fn->inst_count; i++) {
        P0Inst *in = &fn->insts[i];
        if (in->dead) continue;
        if (in->op == P0_LABEL) {
            for (int v = 0; v < nv; v++) def_idx[v] = -1;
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
        if (in->dst >= 0) def_idx[in->dst] = i;
    }
    free(def_idx);

    /* 2. Loop-based BCE: while iv < limit (where iv starts >= 0 and only increments by +1) */
    int nl = fn->label_count;
    if (nl <= 0) return;
    int *lbl_pos = (int *)malloc((size_t)nl * sizeof(int));
    for (int l = 0; l < nl; l++) lbl_pos[l] = -1;
    for (int i = 0; i < fn->inst_count; i++) {
        if (!fn->insts[i].dead && fn->insts[i].op == P0_LABEL) lbl_pos[fn->insts[i].aux] = i;
    }

    for (int i = 0; i < fn->inst_count; i++) {
        P0Inst *br = &fn->insts[i];
        if (br->dead || br->op != P0_BR) continue;
        int hdr = lbl_pos[br->aux];
        if (hdr < 0 || hdr >= i) continue;

        /* Find header condition right after hdr: CBR_CMP_IMM(iv, GE, limit, exit_lbl) */
        int cond_idx = -1;
        for (int k = hdr + 1; k < i && k <= hdr + 3; k++) {
            if (fn->insts[k].dead) continue;
            if (fn->insts[k].op == P0_CBR_CMP_IMM && (fn->insts[k].aux >> 16) == P0_CC_GE) {
                cond_idx = k;
                break;
            }
            break;
        }
        if (cond_idx < 0) continue;
        int32_t iv = fn->insts[cond_idx].src0;
        int64_t limit = fn->insts[cond_idx].imm;
        if (iv < 0 || limit <= 0) continue;

        /* Verify iv was initialized to a non-negative constant before hdr */
        bool init_nonneg = false;
        for (int k = hdr - 1; k >= 0; k--) {
            P0Inst *pi = &fn->insts[k];
            if (pi->dead) continue;
            if (pi->op == P0_LABEL) break;
            if (pi->dst == iv) {
                if (pi->op == P0_CONST && pi->imm >= 0) init_nonneg = true;
                break;
            }
        }
        if (!init_nonneg) continue;

        /* Verify inside loop [hdr..i] iv is only modified by iv = iv + k (k > 0) */
        bool iv_monotonic = true;
        for (int k = hdr + 1; k < i; k++) {
            P0Inst *bi = &fn->insts[k];
            if (bi->dead || bi->dst != iv) continue;
            if (!(bi->op == P0_ADD_IMM && bi->src0 == iv && bi->imm > 0)) {
                iv_monotonic = false;
                break;
            }
        }
        if (!iv_monotonic) continue;

        /* Eliminate all P0_BOUNDS_CHK(iv, arr_len) with limit <= arr_len! */
        for (int k = cond_idx + 1; k < i; k++) {
            P0Inst *bi = &fn->insts[k];
            if (!bi->dead && bi->op == P0_BOUNDS_CHK && bi->src0 == iv && limit <= bi->imm) {
                bi->dead = true;
            }
        }
    }

    free(lbl_pos);
}

/* ============================================================================
 * Pass 5b: Loop-Invariant Code Motion (hoist pure CONST / LEA_SYM out of loops)
 * ============================================================================ */

static void p0_pass_licm(P0Func *fn) {
    int nl = fn->label_count;
    int nv = fn->vreg_count;
    if (nl <= 0 || nv <= 0 || fn->inst_count <= 4) return;
    int *lbl_pos = (int *)malloc((size_t)nl * sizeof(int));
    for (int l = 0; l < nl; l++) lbl_pos[l] = -1;
    int *def_cnt = (int *)calloc((size_t)nv, sizeof(int));
    for (int i = 0; i < fn->inst_count; i++) {
        const P0Inst *in = &fn->insts[i];
        if (in->dead) continue;
        if (in->op == P0_LABEL) lbl_pos[in->aux] = i;
        if (in->dst >= 0 && in->dst < nv) def_cnt[in->dst]++;
    }

    bool *hoist = (bool *)calloc((size_t)fn->inst_count, sizeof(bool));
    int *hoist_to = (int *)malloc((size_t)fn->inst_count * sizeof(int));
    for (int i = 0; i < fn->inst_count; i++) hoist_to[i] = -1;
    bool any = false;

    for (int i = 0; i < fn->inst_count; i++) {
        P0Inst *br = &fn->insts[i];
        if (br->dead || br->op != P0_BR) continue;
        int hdr = lbl_pos[br->aux];
        if (hdr < 0 || hdr >= i) continue;
        for (int k = hdr + 1; k < i; k++) {
            P0Inst *in = &fn->insts[k];
            if (in->dead || hoist[k]) continue;
            if ((in->op == P0_LEA_SYM || (in->op == P0_CONST && !fits_i32(in->imm))) &&
                in->dst >= 0 && in->dst < nv &&
                !fn->vreg_is_local[in->dst] && def_cnt[in->dst] == 1) {
                hoist[k] = true;
                hoist_to[k] = hdr;
                any = true;
            }
        }
    }

    if (any) {
        P0Inst *out = (P0Inst *)malloc((size_t)(fn->inst_count + 16) * sizeof(P0Inst));
        int oc = 0;
        for (int i = 0; i < fn->inst_count; i++) {
            for (int k = 0; k < fn->inst_count; k++) {
                if (hoist[k] && hoist_to[k] == i) out[oc++] = fn->insts[k];
            }
            if (!hoist[i]) out[oc++] = fn->insts[i];
        }
        free(fn->insts);
        fn->insts = out;
        fn->inst_count = oc;
        fn->inst_cap = fn->inst_count + 16;
    }
    free(def_cnt);
    free(hoist);
    free(hoist_to);
    free(lbl_pos);
}

/* ============================================================================
 * Pass 6: 4x Unrolling for Simple Counted Loops
 * ============================================================================ */

static void p0_pass_unroll4(P0Func *fn) {
    int nl = fn->label_count;
    if (nl <= 0 || fn->inst_count > 1024) return;
    int *lbl_pos = (int *)malloc((size_t)nl * sizeof(int));
    for (int l = 0; l < nl; l++) lbl_pos[l] = -1;
    for (int i = 0; i < fn->inst_count; i++) {
        if (!fn->insts[i].dead && fn->insts[i].op == P0_LABEL) lbl_pos[fn->insts[i].aux] = i;
    }

    /* Find innermost simple counted loop */
    int target_hdr = -1, target_cond = -1, target_back = -1;
    int32_t target_iv = -1;
    for (int i = 0; i < fn->inst_count; i++) {
        P0Inst *br = &fn->insts[i];
        if (br->dead || br->op != P0_BR) continue;
        int hdr = lbl_pos[br->aux];
        if (hdr < 0 || hdr >= i) continue;

        /* Check header exit branch: CBR_CMP or CBR_CMP_IMM with CC_GE */
        int cond_idx = -1;
        for (int k = hdr + 1; k < i; k++) {
            if (fn->insts[k].dead) continue;
            if ((fn->insts[k].op == P0_CBR_CMP || fn->insts[k].op == P0_CBR_CMP_IMM) &&
                (fn->insts[k].aux >> 16) == P0_CC_GE) {
                cond_idx = k;
            }
            break;
        }
        if (cond_idx < 0) continue;
        int body_len = 0;
        bool simple = true;
        int32_t iv = fn->insts[cond_idx].src0;
        int32_t lim_v = (fn->insts[cond_idx].op == P0_CBR_CMP) ? fn->insts[cond_idx].src1 : -1;
        int iv_updates = 0;
        int last_iv_idx = -1;

        for (int k = cond_idx + 1; k < i; k++) {
            P0Inst *bi = &fn->insts[k];
            if (bi->dead) continue;
            body_len++;
            if (bi->op == P0_LABEL || bi->op == P0_BR || bi->op == P0_CBR_CMP ||
                bi->op == P0_CBR_CMP_IMM || bi->op == P0_CBR_ZERO || bi->op == P0_CBR_NONZERO ||
                bi->op == P0_RET || bi->op == P0_CALL) {
                simple = false; break;
            }
            if (lim_v >= 0 && bi->dst == lim_v) { simple = false; break; }
            if (bi->dst == iv) {
                if (bi->op == P0_ADD_IMM && bi->src0 == iv && bi->imm == 1) {
                    iv_updates++;
                    last_iv_idx = k;
                } else {
                    simple = false; break;
                }
            }
        }
        if (simple && body_len >= 2 && body_len <= 36 && iv_updates == 1 && last_iv_idx == i - 1) {
            target_hdr = hdr;
            target_cond = cond_idx;
            target_back = i;
            target_iv = iv;
            break;
        }
    }
    free(lbl_pos);
    if (target_hdr < 0) return;

    /* Emit 4x unrolled pre-loop right before target_hdr, keeping original loop as scalar tail! */
    P0Inst cond = fn->insts[target_cond];
    int32_t u4_lbl = p0_new_label(fn);
    int32_t tail_lbl = fn->insts[target_hdr].aux;
    int32_t lim_m3 = p0_new_vreg(fn, false);

    P0Inst *out = (P0Inst *)malloc((size_t)(fn->inst_count + 200) * sizeof(P0Inst));
    int oc = 0;

    /* Prefix before loop */
    for (int i = 0; i < target_hdr; i++) out[oc++] = fn->insts[i];

    /* Compute limit - 3 once in preheader (handles both imm and vreg limit) */
    if (cond.op == P0_CBR_CMP_IMM) {
        P0Inst c_in = {0};
        c_in.op = P0_CONST; c_in.dst = lim_m3; c_in.src0 = -1; c_in.src1 = -1; c_in.src2 = -1;
        c_in.imm = cond.imm - 3;
        out[oc++] = c_in;
    } else {
        P0Inst s_in = {0};
        s_in.op = P0_SUB_IMM; s_in.dst = lim_m3; s_in.src0 = cond.src1; s_in.src1 = -1; s_in.src2 = -1;
        s_in.imm = 3;
        out[oc++] = s_in;
    }

    /* L_u4: if (iv >= limit - 3) goto tail_lbl */
    P0Inst lb = {0};
    lb.op = P0_LABEL; lb.dst = -1; lb.src0 = -1; lb.src1 = -1; lb.src2 = -1; lb.aux = u4_lbl;
    out[oc++] = lb;

    P0Inst chk = {0};
    chk.op = P0_CBR_CMP; chk.dst = -1; chk.src0 = target_iv; chk.src1 = lim_m3; chk.src2 = -1;
    chk.aux = (P0_CC_GE << 16) | (tail_lbl & 0xFFFF);
    out[oc++] = chk;

    /* 4 copies of body, remapping non-local temp vregs cleanly per copy */
    int old_nv = fn->vreg_count;
    int32_t *vmap = (int32_t *)malloc((size_t)old_nv * sizeof(int32_t));
    for (int u = 0; u < 4; u++) {
        for (int v = 0; v < old_nv; v++) vmap[v] = v;
        for (int k = target_cond + 1; k < target_back; k++) {
            P0Inst bi = fn->insts[k];
            if (bi.dead) continue;
            if (bi.src0 >= 0 && bi.src0 < old_nv) bi.src0 = vmap[bi.src0];
            if (bi.src1 >= 0 && bi.src1 < old_nv) bi.src1 = vmap[bi.src1];
            if (bi.src2 >= 0 && bi.src2 < old_nv) bi.src2 = vmap[bi.src2];
            if (bi.dst >= 0 && bi.dst < old_nv && !fn->vreg_is_local[bi.dst]) {
                int32_t nv = p0_new_vreg(fn, false);
                vmap[bi.dst] = nv;
                bi.dst = nv;
            }
            out[oc++] = bi;
        }
    }
    free(vmap);

    P0Inst br_u4 = {0};
    br_u4.op = P0_BR; br_u4.dst = -1; br_u4.src0 = -1; br_u4.src1 = -1; br_u4.src2 = -1;
    br_u4.aux = u4_lbl;
    out[oc++] = br_u4;

    /* Original scalar tail loop + rest of function */
    for (int i = target_hdr; i < fn->inst_count; i++) out[oc++] = fn->insts[i];

    free(fn->insts);
    fn->insts = out;
    fn->inst_count = oc;
    fn->inst_cap = oc + 16;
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
}

/* ============================================================================
 * Full Plane-0 Optimization Pipeline
 * ============================================================================ */

void p0_optimize_func(P0Module *mod, P0Func *fn) {
    if (mod) p0_inline_calls(mod, fn);
    for (int p = 0; p < 3; p++) {
        bool c1 = p0_pass_constfold(fn);
        bool c2 = p0_pass_rotates(fn);
        bool c3 = p0_pass_copyprop_and_fuse(fn);
        if (!c1 && !c2 && !c3) break;
    }
    p0_pass_bce(fn);
    p0_pass_licm(fn);
    p0_pass_unroll4(fn);
    for (int p = 0; p < 2; p++) {
        bool c1 = p0_pass_constfold(fn);
        bool c2 = p0_pass_rotates(fn);
        bool c3 = p0_pass_copyprop_and_fuse(fn);
        if (!c1 && !c2 && !c3) break;
    }
    p0_pass_dce(fn);
}
