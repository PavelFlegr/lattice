#include "p0_ir.h"

#include <elf.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* x86-64 GPR numbers */
enum {
    G_RAX = 0, G_RCX = 1, G_RDX = 2, G_RBX = 3,
    G_RSP = 4, G_RBP = 5, G_RSI = 6, G_RDI = 7,
    G_R8  = 8, G_R9  = 9, G_R10 = 10, G_R11 = 11,
    G_R12 = 12, G_R13 = 13, G_R14 = 14, G_R15 = 15
};

/* Allocatable GPRs: 6-8 caller-saved + 5 callee-saved (RAX scratch; RDX/RCX allocated when safe) */
static const int CALLER_REGS[8] = { G_R10, G_R11, G_R8, G_R9, G_RDI, G_RSI, G_RDX, G_RCX };
static const int CALLEE_REGS[5] = { G_RBX, G_R12, G_R13, G_R14, G_R15 };
static const int SYSV_ARGS[6]   = { G_RDI, G_RSI, G_RDX, G_RCX, G_R8, G_R9 };

static bool is_callee_saved(int r) {
    return r == G_RBX || r == G_R12 || r == G_R13 || r == G_R14 || r == G_R15;
}

/* ============================================================================
 * Global Linear-Scan Register Allocator
 * ============================================================================ */

typedef struct {
    int32_t  vreg;
    int      start;
    int      end;
    int64_t  weight;
    bool     crosses_call;
    uint16_t clobber_mask;
} LiveInt;

static int cmp_live_start(const void *a, const void *b) {
    const LiveInt *la = (const LiveInt *)a;
    const LiveInt *lb = (const LiveInt *)b;
    if (la->start != lb->start) return la->start - lb->start;
    return la->vreg - lb->vreg;
}

/*
 * Vregs holding a 128- or 256-bit vector (VF32/VI64/VU32 values; the 8-byte VF32X2 values
 * use the f32 slot paths). They live in xmm/ymm registers and need 32-byte spill slots.
 * Caller frees.
 */
static bool *p0_vector_vregs(const P0Func *fn) {
    int nv = fn->vreg_count;
    bool *is_vec = (bool *)calloc((size_t)(nv > 0 ? nv : 1), sizeof(bool));
    for (int i = 0; i < fn->inst_count; i++) {
        const P0Inst *in = &fn->insts[i];
        if (in->dead || in->dst < 0 || in->dst >= nv) continue;
        bool vec_op = in->op >= P0_VF32_LOAD_IDX && in->op <= P0_VSHA256 &&
                      !(in->op >= P0_VF32X2_LOAD && in->op <= P0_VF32X2_HADD);
        if (vec_op) is_vec[in->dst] = true;
    }
    /* A MOV of a vector is a vector (the optimizer leaves some in vectorized bodies) */
    for (bool changed = true; changed;) {
        changed = false;
        for (int i = 0; i < fn->inst_count; i++) {
            const P0Inst *in = &fn->insts[i];
            if (in->dead || in->op != P0_MOV || in->dst < 0 || in->src0 < 0) continue;
            if (is_vec[in->dst] != is_vec[in->src0]) {
                is_vec[in->dst] = is_vec[in->src0] = true;
                changed = true;
            }
        }
    }
    return is_vec;
}

/* Registers ymm13..ymm15 are kept free for reloading spilled vector operands
 * (src0/dst, src1, src2) whenever the allocator spills a vector vreg. */
enum { VEC_RELOAD_FIRST = 13, VEC_SLOT_WORDS = 4 };

/* Spill an XMM-class vreg: vectors get a 32-byte (4-slot) area, scalars one 8-byte slot.
 * vreg_spill names the lowest-addressed slot of the area. */
static void spill_xmm_vreg(P0Func *fn, int32_t v, bool is_vec) {
    fn->vreg_reg[v] = -2;
    fn->spill_count += is_vec ? VEC_SLOT_WORDS : 1;
    fn->vreg_spill[v] = fn->spill_count;
}

/* After XMM allocation: true if an instruction reloads a spilled f32 src1 through the xmm1
 * scratch register. F32_LT/F32_GT and VF32X2_PACK always load src1 into a register (the other
 * f32 binops and CBR_F32 read a spilled src1 straight from memory). */
static bool p0_spilled_src1_reloads_via_xmm1(const P0Func *fn) {
    for (int i = 0; i < fn->inst_count; i++) {
        const P0Inst *in = &fn->insts[i];
        if (in->dead || in->src1 < 0) continue;
        if (in->op != P0_F32_LT && in->op != P0_F32_GT && in->op != P0_VF32X2_PACK) continue;
        if (fn->vreg_reg[in->src1] < 16) return true;
    }
    return false;
}

/* All incoming parameter moves are emitted together in the prologue (possibly
 * reordered to resolve register permutations), not at each P0_PARAM's position.
 * So every parameter must be live from entry through the last P0_PARAM: otherwise
 * an unused parameter's one-instruction range would let a later parameter share
 * its register, and the reordered entry moves would clobber the live one. */
static void extend_param_live_ranges(const P0Func *fn, int *st, int *en, int nv) {
    int last_param_pos = -1;
    for (int i = 0; i < fn->inst_count; i++) {
        const P0Inst *in = &fn->insts[i];
        if (!in->dead && in->op == P0_PARAM) last_param_pos = i;
    }
    for (int i = 0; i <= last_param_pos; i++) {
        const P0Inst *in = &fn->insts[i];
        if (in->dead || in->op != P0_PARAM || in->dst < 0 || in->dst >= nv) continue;
        st[in->dst] = 0;
        if (en[in->dst] < last_param_pos) en[in->dst] = last_param_pos;
    }
}

void p0_regalloc(const P0Module *mod, P0Func *fn) {
    int nv = fn->vreg_count;
    free(fn->vreg_reg);
    free(fn->vreg_spill);
    fn->vreg_reg = (int *)malloc((size_t)(nv > 0 ? nv : 1) * sizeof(int));
    fn->vreg_spill = (int *)calloc((size_t)(nv > 0 ? nv : 1), sizeof(int));
    fn->spill_count = 0;
    fn->used_callee_mask = 0;
    for (int v = 0; v < nv; v++) fn->vreg_reg[v] = -1;
    if (nv <= 0) return;

    int *st = (int *)malloc((size_t)nv * sizeof(int));
    int *en = (int *)malloc((size_t)nv * sizeof(int));
    for (int v = 0; v < nv; v++) { st[v] = -1; en[v] = -1; }

    #define TOUCH(v, pos) do { \
        if ((v) >= 0 && (v) < nv) { \
            if (st[(v)] < 0) st[(v)] = (pos); \
            if ((pos) > en[(v)]) en[(v)] = (pos); \
        } \
    } while (0)

    int nl = fn->label_count;
    int *lbl_pos = (int *)malloc((size_t)(nl > 0 ? nl : 1) * sizeof(int));
    for (int l = 0; l < nl; l++) lbl_pos[l] = -1;

    for (int i = 0; i < fn->inst_count; i++) {
        const P0Inst *in = &fn->insts[i];
        if (in->dead) continue;
        if (in->op == P0_LABEL && in->aux >= 0 && in->aux < nl) lbl_pos[in->aux] = i;
        TOUCH(in->dst, i);
        TOUCH(in->src0, i);
        TOUCH(in->src1, i);
        TOUCH(in->src2, i);
        if (in->op == P0_CALL) {
            for (int a = 0; a < (int)in->imm && a < P0_MAX_CALL_ARGS; a++) TOUCH(in->call_args[a], i);
        }
    }
    #undef TOUCH
    extend_param_live_ranges(fn, st, en, nv);

    /* Extend live ranges across all backward branches (loops).
     * A vreg whose first appearance in the loop is an unconditional pure DEF
     * (no intervening label/branch from loop header, and not also read by that inst)
     * is loop-local and MUST NOT be extended across the whole loop. */
    bool *first_is_pure_def = (bool *)calloc((size_t)nv, sizeof(bool));
    for (int v = 0; v < nv; v++) {
        int s = st[v];
        if (s >= 0 && s < fn->inst_count) {
            const P0Inst *si = &fn->insts[s];
            if (si->dst == v && si->src0 != v && si->src1 != v && si->src2 != v) {
                bool in_call = false;
                if (si->op == P0_CALL) {
                    for (int a = 0; a < (int)si->imm && a < P0_MAX_CALL_ARGS; a++)
                        if (si->call_args[a] == v) in_call = true;
                }
                if (!in_call) first_is_pure_def[v] = true;
            }
        }
    }
    for (int pass = 0; pass < 2; pass++) {
        for (int i = 0; i < fn->inst_count; i++) {
            const P0Inst *in = &fn->insts[i];
            if (in->dead) continue;
            int target = -1;
            if (in->op == P0_BR || in->op == P0_CBR_ZERO || in->op == P0_CBR_NONZERO) {
                target = in->aux;
            } else if (in->op == P0_CBR_BITMASK) {
                target = (in->aux < 0) ? -(in->aux + 1) : in->aux;
            } else if (in->op == P0_CBR_CMP || in->op == P0_CBR_CMP_IMM || in->op == P0_CBR_F32) {
                target = p0_cbr_label(in->aux);
            }
            if (target >= 0 && target < nl) {
                int hdr = lbl_pos[target];
                if (hdr >= 0 && hdr < i) {
                    /* Find first internal label or non-header branch inside the loop */
                    int first_cf = i;
                    int hdr_cond = hdr + 1;
                    while (hdr_cond < i && fn->insts[hdr_cond].dead) hdr_cond++;
                    int scan_from = hdr_cond;
                    if (scan_from < i && (fn->insts[scan_from].op == P0_CBR_CMP ||
                                          fn->insts[scan_from].op == P0_CBR_CMP_IMM ||
                                          fn->insts[scan_from].op == P0_CBR_F32 ||
                                          fn->insts[scan_from].op == P0_CBR_ZERO ||
                                          fn->insts[scan_from].op == P0_CBR_NONZERO)) {
                        scan_from++;
                    }
                    for (int k = scan_from; k < i; k++) {
                        const P0Inst *mk = &fn->insts[k];
                        if (mk->dead) continue;
                        if (mk->op == P0_LABEL || mk->op == P0_BR || mk->op == P0_CBR_ZERO ||
                            mk->op == P0_CBR_NONZERO || mk->op == P0_CBR_CMP || mk->op == P0_CBR_CMP_IMM ||
                            mk->op == P0_CBR_F32 || mk->op == P0_CBR_BITMASK) {
                            first_cf = k;
                            break;
                        }
                    }
                    for (int v = 0; v < nv; v++) {
                        if (st[v] < 0 || en[v] < hdr) continue;
                        if (st[v] < hdr) {
                            /* Defined before the loop and used inside/after it: must span the loop */
                            if (en[v] < i) en[v] = i;
                        } else if (fn->vreg_is_local[v] && st[v] <= i) {
                            /* Defined inside the loop: skip extension if unconditionally defined
                             * before any internal control flow and not used after the loop */
                            if (first_is_pure_def[v] && st[v] < first_cf && en[v] <= i) continue;
                            if (en[v] < i) en[v] = i;
                            if (st[v] > hdr) st[v] = hdr;
                        }
                    }
                }
            }
        }
    }
    free(first_is_pure_def);
    /* Compute loop depth per instruction and use-weighted priority per vreg */
    int *loop_depth = (int *)calloc((size_t)(fn->inst_count + 1), sizeof(int));
    for (int i = 0; i < fn->inst_count; i++) {
        const P0Inst *in = &fn->insts[i];
        if (in->dead) continue;
        int target = -1;
        if ((in->op == P0_BR && in->imm == 0) || in->op == P0_CBR_ZERO || in->op == P0_CBR_NONZERO) {
            target = in->aux;
        } else if (in->op == P0_CBR_BITMASK) {
            target = (in->aux < 0) ? -(in->aux + 1) : in->aux;
        } else if (in->op == P0_CBR_CMP || in->op == P0_CBR_CMP_IMM || in->op == P0_CBR_F32) {
            target = p0_cbr_label(in->aux);
        }
        if (target >= 0 && target < nl) {
            int hdr = lbl_pos[target];
            if (hdr >= 0 && hdr < i) {
                for (int k = hdr; k <= i; k++) loop_depth[k]++;
            }
        }
    }
    int64_t *vweight = (int64_t *)calloc((size_t)nv, sizeof(int64_t));
    for (int i = 0; i < fn->inst_count; i++) {
        const P0Inst *in = &fn->insts[i];
        if (in->dead) continue;
        int d = loop_depth[i] > 3 ? 3 : loop_depth[i];
        int64_t w = (int64_t)1 << (d * 2); /* 1, 4, 16, 64 */
        if (in->dst >= 0 && in->dst < nv) vweight[in->dst] += w;
        if (in->src0 >= 0 && in->src0 < nv) vweight[in->src0] += w;
        if (in->src1 >= 0 && in->src1 < nv) vweight[in->src1] += w;
        if (in->src2 >= 0 && in->src2 < nv) vweight[in->src2] += w;
        if (in->op == P0_CALL) {
            for (int a = 0; a < (int)in->imm && a < P0_MAX_CALL_ARGS; a++) {
                if (in->call_args[a] >= 0 && in->call_args[a] < nv) vweight[in->call_args[a]] += w;
            }
        }
    }
    /* P0_LEA_FRAME / P0_LEA_SYM are cheap to reload; don't let cold call-arg frame pointers hog callee-saved regs */
    for (int i = 0; i < fn->inst_count; i++) {
        const P0Inst *in = &fn->insts[i];
        if (!in->dead && (in->op == P0_LEA_FRAME || in->op == P0_LEA_SYM) && in->dst >= 0 && in->dst < nv) {
            if (vweight[in->dst] > 4) vweight[in->dst] = (vweight[in->dst] + 3) / 4;
        }
    }
    free(loop_depth);
    free(lbl_pos);

    /* Collect call positions and IPRA clobber masks */
    const uint16_t ALL_CALLER_MASK = (uint16_t)((1u << G_RAX) | (1u << G_RCX) | (1u << G_RDX) |
        (1u << G_RSI) | (1u << G_RDI) | (1u << G_R8) | (1u << G_R9) | (1u << G_R10) | (1u << G_R11));
    int *call_pos = (int *)malloc((size_t)(fn->inst_count + 1) * sizeof(int));
    uint16_t *call_clobber = (uint16_t *)malloc((size_t)(fn->inst_count + 1) * sizeof(uint16_t));
    int call_cnt = 0;
    for (int i = 0; i < fn->inst_count; i++) {
        const P0Inst *in = &fn->insts[i];
        if (!in->dead && in->op == P0_CALL) {
            call_pos[call_cnt] = i;
            const P0Func *cal = mod ? p0_mod_find(mod, in->aux) : NULL;
            P0Intrin intrin = p0_intrinsic_of(in->aux);
            if (intrin != P0_INTRIN_NONE) {
                uint16_t cm = p0_intrinsic_clobbers(intrin);
                for (int a = 0; a < (int)in->imm && a < 6; a++) cm |= (uint16_t)(1u << SYSV_ARGS[a]);
                call_clobber[call_cnt] = cm;
            } else if (cal && cal->has_regalloc && !cal->has_calls) {
                uint16_t cm = cal->clobber_mask;
                for (int a = 0; a < (int)in->imm && a < 6; a++) cm |= (uint16_t)(1u << SYSV_ARGS[a]);
                call_clobber[call_cnt] = cm;
            } else {
                call_clobber[call_cnt] = ALL_CALLER_MASK;
            }
            call_cnt++;
        }
    }

    LiveInt *ivs = (LiveInt *)malloc((size_t)nv * sizeof(LiveInt));
    int iv_cnt = 0;
    for (int v = 0; v < nv; v++) {
        if (st[v] < 0) continue;
        bool xcall = false;
        uint16_t cmask = 0;
        for (int c = 0; c < call_cnt; c++) {
            if (st[v] < call_pos[c] && en[v] > call_pos[c]) {
                xcall = true;
                cmask |= call_clobber[c];
            }
        }
        ivs[iv_cnt].vreg = v;
        ivs[iv_cnt].start = st[v];
        ivs[iv_cnt].end = en[v];
        ivs[iv_cnt].weight = vweight[v];
        ivs[iv_cnt].crosses_call = xcall;
        ivs[iv_cnt].clobber_mask = cmask;
        iv_cnt++;
    }
    free(vweight);
    free(st);
    free(en);
    free(call_pos);
    free(call_clobber);

    /* Identify pure-f32 vregs that never cross a P0_CALL and allocate them to xmm2..xmm15 (encoded as 18..31) */
    bool *has_f32 = (bool *)calloc((size_t)nv, sizeof(bool));
    bool *non_f32 = (bool *)calloc((size_t)nv, sizeof(bool));
    for (int i = 0; i < fn->inst_count; i++) {
        const P0Inst *in = &fn->insts[i];
        if (in->dead) continue;
        switch (in->op) {
            case P0_F32_ADD: case P0_F32_SUB: case P0_F32_MUL: case P0_F32_DIV:
            case P0_F32_MIN: case P0_F32_MAX:
                if (in->dst >= 0) has_f32[in->dst] = true;
                if (in->src0 >= 0) has_f32[in->src0] = true;
                if (in->src1 >= 0) has_f32[in->src1] = true;
                break;
            case P0_F32_NEG:
            case P0_F32_ABS:
            case P0_F32_SQRT:
                if (in->dst >= 0) has_f32[in->dst] = true;
                if (in->src0 >= 0) has_f32[in->src0] = true;
                break;
            case P0_F32_LT: case P0_F32_GT:
                if (in->src0 >= 0) has_f32[in->src0] = true;
                if (in->src1 >= 0) has_f32[in->src1] = true;
                if (in->dst >= 0) non_f32[in->dst] = true;
                break;
            case P0_CBR_F32:
                if (in->src0 >= 0) has_f32[in->src0] = true;
                if (in->src1 >= 0) has_f32[in->src1] = true;
                break;
            case P0_F32_FROM_INT:
                if (in->src0 >= 0) non_f32[in->src0] = true;
                if (in->dst >= 0) has_f32[in->dst] = true;
                break;
            case P0_F32_TO_INT:
                if (in->src0 >= 0) has_f32[in->src0] = true;
                if (in->dst >= 0) non_f32[in->dst] = true;
                break;
            case P0_VF32_LOAD_IDX:
                if (in->src0 >= 0) non_f32[in->src0] = true;
                if (in->src1 >= 0) non_f32[in->src1] = true;
                if (in->dst >= 0) has_f32[in->dst] = true;
                break;
            case P0_VF32_STORE_IDX:
                if (in->src0 >= 0) non_f32[in->src0] = true;
                if (in->src1 >= 0) non_f32[in->src1] = true;
                if (in->src2 >= 0) has_f32[in->src2] = true;
                break;
            case P0_VF32_SPLAT:
                if (in->dst >= 0) has_f32[in->dst] = true;
                if (in->src0 >= 0) has_f32[in->src0] = true;
                break;
            case P0_VF32_ADD: case P0_VF32_SUB: case P0_VF32_MUL: case P0_VF32_DIV:
            case P0_VF32_MIN: case P0_VF32_MAX: case P0_VF32_CMP:
            case P0_VF32X2_PACK: case P0_VF32X2_ADD: case P0_VF32X2_SUB: case P0_VF32X2_MUL: case P0_VF32X2_DIV:
            case P0_VAES_ENC: case P0_VAES_ENCLAST: case P0_VPCLMUL:
                if (in->dst >= 0) has_f32[in->dst] = true;
                if (in->src0 >= 0) has_f32[in->src0] = true;
                if (in->src1 >= 0) has_f32[in->src1] = true;
                break;
            case P0_VF32_SQRT:
            case P0_VF32_HSUM:
                if (in->dst >= 0) has_f32[in->dst] = true;
                if (in->src0 >= 0) has_f32[in->src0] = true;
                break;
            case P0_VF32X2_LOAD:
                if (in->src0 >= 0) non_f32[in->src0] = true;
                if (in->dst >= 0) has_f32[in->dst] = true;
                break;
            case P0_VF32X2_STORE:
                if (in->src0 >= 0) non_f32[in->src0] = true;
                if (in->src1 >= 0) has_f32[in->src1] = true;
                break;
            case P0_VF32X2_SPLAT:
            case P0_VF32X2_HADD:
                if (in->dst >= 0) has_f32[in->dst] = true;
                if (in->src0 >= 0) has_f32[in->src0] = true;
                break;
            case P0_VI64_LOAD_IDX:
                if (in->src0 >= 0) non_f32[in->src0] = true;
                if (in->src1 >= 0) non_f32[in->src1] = true;
                if (in->dst >= 0) has_f32[in->dst] = true;
                break;
            case P0_VI64_STORE_IDX:
                if (in->src0 >= 0) non_f32[in->src0] = true;
                if (in->src1 >= 0) non_f32[in->src1] = true;
                if (in->src2 >= 0) has_f32[in->src2] = true;
                break;
            case P0_VI64_SPLAT:
                if (in->src0 >= 0) non_f32[in->src0] = true;
                if (in->dst >= 0) has_f32[in->dst] = true;
                break;
            case P0_VI64_BROADCAST_IDX:
                if (in->src0 >= 0) non_f32[in->src0] = true;
                if (in->src1 >= 0) non_f32[in->src1] = true;
                if (in->dst >= 0) has_f32[in->dst] = true;
                break;
            case P0_VF32_ADD_MEM:
            case P0_VF32_MUL_MEM:
            case P0_VI64_ADD_MEM:
                if (in->src0 >= 0) non_f32[in->src0] = true;
                if (in->src1 >= 0) non_f32[in->src1] = true;
                if (in->src2 >= 0) has_f32[in->src2] = true;
                if (in->dst >= 0) has_f32[in->dst] = true;
                break;
            case P0_VI64_PACK2:
                if (in->src0 >= 0) non_f32[in->src0] = true;
                if (in->src1 >= 0) non_f32[in->src1] = true;
                if (in->dst >= 0) has_f32[in->dst] = true;
                break;
            case P0_VI64_PACK2_IDX:
                if (in->src0 >= 0) non_f32[in->src0] = true;
                if (in->src1 >= 0) non_f32[in->src1] = true;
                if (in->src2 >= 0) non_f32[in->src2] = true;
                if (in->dst >= 0) has_f32[in->dst] = true;
                break;
            case P0_VI64_ADD: case P0_VI64_SUB: case P0_VI64_MUL:
            case P0_VI64_AND: case P0_VI64_OR: case P0_VI64_XOR:
            case P0_VI64_COMBINE2: case P0_VI64_PSHUFB: case P0_VI64_PMULUDQ: case P0_VI64_CMPGT:
                if (in->dst >= 0) has_f32[in->dst] = true;
                if (in->src0 >= 0) has_f32[in->src0] = true;
                if (in->src1 >= 0) has_f32[in->src1] = true;
                break;
            case P0_VI64_ROR_MASK:
            case P0_VU32_ROL_MASK:
                if (in->dst >= 0) has_f32[in->dst] = true;
                break;
            case P0_VU32_LOAD:
                if (in->src0 >= 0) non_f32[in->src0] = true;
                if (in->dst >= 0) has_f32[in->dst] = true;
                break;
            case P0_VU32_STORE:
                if (in->src0 >= 0) non_f32[in->src0] = true;
                if (in->src2 >= 0) has_f32[in->src2] = true;
                break;
            case P0_VU32_ADD: case P0_VU32_SUB: case P0_VU32_XOR:
            case P0_VU32_AND: case P0_VU32_OR: case P0_VU32_PSHUFB:
                if (in->dst >= 0) has_f32[in->dst] = true;
                if (in->src0 >= 0) has_f32[in->src0] = true;
                if (in->src1 >= 0) has_f32[in->src1] = true;
                break;
            case P0_VU32_ROL_IMM: case P0_VU32_SHUFD:
                if (in->dst >= 0) has_f32[in->dst] = true;
                if (in->src0 >= 0) has_f32[in->src0] = true;
                break;
            case P0_VI64_ASHR_IMM: case P0_VI64_LSHR_IMM: case P0_VI64_SHL_IMM:
            case P0_VI64_ROR_IMM: case P0_VI64_PERMQ:
                if (in->dst >= 0) has_f32[in->dst] = true;
                if (in->src0 >= 0) has_f32[in->src0] = true;
                break;
            case P0_VF32_FMADD:
            case P0_VF32_BLENDV:
            case P0_VI64_BLENDV:
                if (in->dst >= 0) has_f32[in->dst] = true;
                if (in->src0 >= 0) has_f32[in->src0] = true;
                if (in->src1 >= 0) has_f32[in->src1] = true;
                if (in->src2 >= 0) has_f32[in->src2] = true;
                break;
            case P0_MOV:
            case P0_PARAM:
                break;
            case P0_CONST:
                if (in->dst >= 0 && (in->imm < 0 || in->imm > 0xFFFFFFFFLL)) non_f32[in->dst] = true;
                break;
            case P0_LOAD32:
                if (in->src0 >= 0) non_f32[in->src0] = true;
                if (in->aux != 0 && in->dst >= 0) non_f32[in->dst] = true;
                break;
            case P0_LOAD_IDX:
                if (in->src0 >= 0) non_f32[in->src0] = true;
                if (in->src1 >= 0) non_f32[in->src1] = true;
                if ((in->aux & 0xFF) != 4 && in->dst >= 0) non_f32[in->dst] = true;
                break;
            case P0_STORE32:
                if (in->src0 >= 0) non_f32[in->src0] = true;
                break;
            case P0_STORE_IDX:
                if (in->src0 >= 0) non_f32[in->src0] = true;
                if (in->src1 >= 0) non_f32[in->src1] = true;
                if ((in->aux & 0xFF) != 4 && in->src2 >= 0) non_f32[in->src2] = true;
                break;
            default:
                if (in->dst >= 0) non_f32[in->dst] = true;
                if (in->src0 >= 0) non_f32[in->src0] = true;
                if (in->src1 >= 0) non_f32[in->src1] = true;
                if (in->src2 >= 0) non_f32[in->src2] = true;
                if (in->op == P0_CALL) {
                    for (int a = 0; a < (int)in->imm && a < P0_MAX_CALL_ARGS; a++)
                        if (in->call_args[a] >= 0) non_f32[in->call_args[a]] = true;
                }
                break;
        }
    }
    /* Propagate has_f32 across P0_MOV */
    for (int pass = 0; pass < 3; pass++) {
        for (int i = 0; i < fn->inst_count; i++) {
            const P0Inst *in = &fn->insts[i];
            if (!in->dead && in->op == P0_MOV && in->dst >= 0 && in->src0 >= 0) {
                if (has_f32[in->src0]) has_f32[in->dst] = true;
                if (has_f32[in->dst]) has_f32[in->src0] = true;
            }
        }
    }

    bool *is_xmm_class = (bool *)calloc((size_t)nv, sizeof(bool));
    bool *is_vec = p0_vector_vregs(fn);
    LiveInt *xivs = (LiveInt *)malloc((size_t)nv * sizeof(LiveInt));
    int xiv_cnt = 0;
    for (int i = 0; i < iv_cnt; i++) {
        int v = ivs[i].vreg;
        /* Vectors always live in xmm/ymm or a vector spill slot, even across calls */
        if (is_vec[v] || (has_f32[v] && !non_f32[v] && !ivs[i].crosses_call)) {
            is_xmm_class[v] = true;
            xivs[xiv_cnt++] = ivs[i];
        }
    }
    if (xiv_cnt > 0) {
        qsort(xivs, (size_t)xiv_cnt, sizeof(LiveInt), cmp_live_start);
        /* Try 15 XMM regs (xmm1..xmm15) first; keep it if zero XMM spills and no op needs xmm1 scratch */
        bool need_xmm1_scratch = false;
        for (int i = 0; i < fn->inst_count; i++) {
            const P0Inst *in = &fn->insts[i];
            if (in->dead) continue;
            if (in->op == P0_F32_NEG || in->op == P0_F32_ABS || in->op == P0_VI64_MUL || in->op == P0_VI64_ASHR_IMM ||
                in->op == P0_VF32X2_ADD || in->op == P0_VF32X2_SUB ||
                in->op == P0_VF32X2_MUL || in->op == P0_VF32X2_DIV ||
                in->op == P0_VF32_HSUM || in->op == P0_SIMD_CMPEQ_U8X32 || in->op == P0_VSHA256) {
                need_xmm1_scratch = true; break;
            }
            if ((in->op == P0_F32_ADD || in->op == P0_F32_SUB || in->op == P0_F32_MUL ||
                 in->op == P0_F32_DIV || in->op == P0_F32_MIN || in->op == P0_F32_MAX ||
                 in->op == P0_F32_LT  || in->op == P0_F32_GT  || in->op == P0_CBR_F32 ||
                 in->op == P0_VF32X2_PACK) &&
                in->src1 >= 0 && !is_xmm_class[in->src1]) {
                need_xmm1_scratch = true; break;
            }
        }
        int x_min_start = need_xmm1_scratch ? 2 : 1;
        /* Attempt 0: xmm1..15 (only kept without spills); 1: xmm2..15; 2: xmm(x_min_start)..12, taken
         * when attempt 1 spilled a vector, so ymm13..15 are free for reloading it. Attempt 2 can
         * spill f32s too, so it is repeated from xmm2 if one of them needs the xmm1 scratch. */
        bool vec_spilled = false;
        for (int xatt = 0; xatt < 3; xatt++) {
            int xmin = (xatt == 0 || xatt == 2) ? x_min_start : 2;
            int xmax = (xatt == 2) ? VEC_RELOAD_FIRST : 16;
            if (xatt == 0 && xmin == 2) continue;
            vec_spilled = false;
            for (int i = 0; i < xiv_cnt; i++) { fn->vreg_reg[xivs[i].vreg] = -1; fn->vreg_spill[xivs[i].vreg] = 0; }
            fn->spill_count = 0;
            LiveInt xact[16];
            int xact_cnt = 0;
            bool xused[16];
            memset(xused, 0, sizeof(xused));
            for (int i = 0; i < xiv_cnt; i++) {
                LiveInt cur = xivs[i];
                int w = 0;
                for (int a = 0; a < xact_cnt; a++) {
                    if (xact[a].end <= cur.start) {
                        int xr = fn->vreg_reg[xact[a].vreg] - 16;
                        if (xr >= 0 && xr < 16) xused[xr] = false;
                    } else {
                        xact[w++] = xact[a];
                    }
                }
                xact_cnt = w;
                if (cur.crosses_call) {
                    /* Only vectors get here; every ymm register is caller-saved */
                    spill_xmm_vreg(fn, cur.vreg, true);
                    vec_spilled = true;
                    continue;
                }
                int chosen = -1;
                if (cur.start >= 0 && cur.start < fn->inst_count) {
                    const P0Inst *di = &fn->insts[cur.start];
                    if (di->dst == cur.vreg && di->src0 >= 0 && di->src0 < nv) {
                        int hr = fn->vreg_reg[di->src0];
                        if (hr >= 16 + xmin && hr < 16 + xmax && !xused[hr - 16]) chosen = hr - 16;
                    }
                }
                if (chosen < 0) {
                    for (int xr = xmin; xr < xmax; xr++) {
                        if (!xused[xr]) { chosen = xr; break; }
                    }
                }
                if (chosen >= 0) {
                    fn->vreg_reg[cur.vreg] = 16 + chosen;
                    xused[chosen] = true;
                    xact[xact_cnt++] = cur;
                } else {
                    /* Evict active XMM interval with lowest weight (or <=2x weight if much longer-lived) */
                    int victim = -1;
                    for (int a = 0; a < xact_cnt; a++) {
                        bool better = (xact[a].weight < cur.weight) ||
                                      (xact[a].weight == cur.weight && xact[a].end > cur.end) ||
                                      (xact[a].weight <= 64 && xact[a].weight <= cur.weight * 2 && xact[a].end > cur.end + 32);
                        if (better) {
                            if (victim < 0 || xact[a].weight < xact[victim].weight ||
                                (xact[a].weight == xact[victim].weight && xact[a].end > xact[victim].end)) {
                                victim = a;
                            }
                        }
                    }
                    int32_t spilled = (victim >= 0) ? xact[victim].vreg : cur.vreg;
                    if (victim >= 0) {
                        fn->vreg_reg[cur.vreg] = fn->vreg_reg[spilled];
                        xact[victim] = cur;
                    }
                    spill_xmm_vreg(fn, spilled, is_vec[spilled]);
                    if (is_vec[spilled]) vec_spilled = true;
                }
            }
            if (xatt == 0 && fn->spill_count == 0) break;
            if (xatt == 1 && !vec_spilled) break;
            if (xatt == 2 && xmin == 1 && p0_spilled_src1_reloads_via_xmm1(fn)) {
                /* This attempt handed out xmm1 but also spilled an f32 operand that is reloaded
                 * through xmm1, which would clobber whatever lives there: redo it without xmm1. */
                x_min_start = 2;
                xatt = 1;
            }
        }
    }
    int xmm_spills = fn->spill_count;
    free(is_vec);
    free(xivs);
    free(has_f32);
    free(non_f32);

    /* Filter out XMM-class intervals from GP linear scan (spilled f32s use direct movss, not GP movd) */
    int gp_iv_cnt = 0;
    for (int i = 0; i < iv_cnt; i++) {
        if (!is_xmm_class[ivs[i].vreg]) ivs[gp_iv_cnt++] = ivs[i];
    }
    iv_cnt = gp_iv_cnt;

    qsort(ivs, (size_t)iv_cnt, sizeof(LiveInt), cmp_live_start);

    /* Check if G_RDX (12th GP reg) and G_RCX (13th GP reg, zero-spill leaf only) can be allocated */
    bool can_alloc_rdx = true;
    bool can_alloc_rcx = true;
    for (int i = 0; i < fn->inst_count; i++) {
        const P0Inst *in = &fn->insts[i];
        if (in->dead) continue;
        if (in->op == P0_SDIV || in->op == P0_SREM || in->op == P0_UDIV || in->op == P0_UREM ||
            in->op == P0_SDIV_IMM || in->op == P0_SREM_IMM ||
            in->op == P0_SELECT || in->op == P0_SELECT_CMP_IMM ||
            in->op == P0_UMULH64 || in->op == P0_SMULH64) {
            can_alloc_rdx = false;
            can_alloc_rcx = false;
        }
        if (in->op == P0_SHL || in->op == P0_LSHR || in->op == P0_ASHR ||
            in->op == P0_SUB || in->op == P0_SUB32 || in->op == P0_CRC32Q || in->op == P0_CALL) {
            can_alloc_rcx = false;
        }
        /* Variable-count rotates take their count in CL, so they clobber RCX like variable shifts. */
        bool is_rotate = (in->op == P0_ROL32 || in->op == P0_ROR32 || in->op == P0_ROL64 || in->op == P0_ROR64);
        if (is_rotate && in->src1 >= 0) can_alloc_rcx = false;
    }

    for (int attempt = 0; attempt < 2; attempt++) {
        bool try_rcx = (attempt == 0 && can_alloc_rcx);
        if (attempt == 0 && !can_alloc_rcx) continue;
        int n_caller = try_rcx ? 8 : (can_alloc_rdx ? 7 : 6);
        /* Reset GP allocations (preserve XMM-class allocations and XMM spills) */
        for (int v = 0; v < nv; v++) {
            if (!is_xmm_class[v]) { fn->vreg_reg[v] = -1; fn->vreg_spill[v] = 0; }
        }
        fn->spill_count = xmm_spills;
        fn->used_callee_mask = 0;

    /* Linear scan over 11-13 physical registers with loop-weighted spill victim selection */
    LiveInt active[16];
    int act_cnt = 0;
    bool reg_used[16];
    memset(reg_used, 0, sizeof(reg_used));

    for (int i = 0; i < iv_cnt; i++) {
        LiveInt cur = ivs[i];
        /* Expire old intervals (end <= cur.start is safe since sources are read before dst is written) */
        int w = 0;
        for (int a = 0; a < act_cnt; a++) {
            if (active[a].end <= cur.start) {
                int r = fn->vreg_reg[active[a].vreg];
                if (r >= 0 && r < 16) reg_used[r] = false;
            } else {
                active[w++] = active[a];
            }
        }
        act_cnt = w;

        /* Leaf functions allocate ABI arg regs (RDI, RSI) first so R8..R11 stay unclobbered for IPRA! */
        static const int LEAF_CALLER_REGS[8] = { G_RDI, G_RSI, G_R8, G_R9, G_R10, G_R11, G_RDX, G_RCX };
        const int *cregs = fn->has_calls ? CALLER_REGS : LEAF_CALLER_REGS;
        /* Two-address register hint: reuse src0's (or src1's for commutative ops) register if now free! */
        int chosen = -1;
        if (cur.start >= 0 && cur.start < fn->inst_count) {
            const P0Inst *di = &fn->insts[cur.start];
            if (di->dst == cur.vreg && di->src0 >= 0 && di->src0 < nv) {
                int hr = fn->vreg_reg[di->src0];
                if (hr >= 0 && hr < 16 && !reg_used[hr] && !(cur.clobber_mask & (1u << hr))) {
                    chosen = hr;
                }
            }
            if (chosen < 0 && di->dst == cur.vreg && di->src1 >= 0 && di->src1 < nv &&
                (di->op == P0_ADD || di->op == P0_ADD32 || di->op == P0_MUL ||
                 di->op == P0_XOR || di->op == P0_AND   || di->op == P0_OR)) {
                int hr = fn->vreg_reg[di->src1];
                if (hr >= 0 && hr < 16 && !reg_used[hr] && !(cur.clobber_mask & (1u << hr))) {
                    chosen = hr;
                }
            }
        }
        if (chosen < 0) {
            for (int k = 0; k < n_caller; k++) {
                int r = cregs[k];
                if (!reg_used[r] && !(cur.clobber_mask & (1u << r))) { chosen = r; break; }
            }
        }
        if (chosen < 0) {
            for (int k = 0; k < 5; k++) {
                if (!reg_used[CALLEE_REGS[k]]) { chosen = CALLEE_REGS[k]; break; }
            }
        }

        if (chosen >= 0) {
            fn->vreg_reg[cur.vreg] = chosen;
            reg_used[chosen] = true;
            if (is_callee_saved(chosen)) fn->used_callee_mask |= (uint16_t)(1u << chosen);
            active[act_cnt++] = cur;
        } else {
            /* Spill the active interval with the LOWEST loop-weighted use count (or <=2x weight if much longer-lived) */
            int victim = -1;
            for (int a = 0; a < act_cnt; a++) {
                int ar = fn->vreg_reg[active[a].vreg];
                if (cur.clobber_mask & (1u << ar)) continue;
                bool better = (active[a].weight < cur.weight) ||
                              (active[a].weight == cur.weight && active[a].end > cur.end) ||
                              (active[a].weight <= 64 && active[a].weight <= cur.weight * 2 && active[a].end > cur.end + 32);
                if (better) {
                    if (victim < 0 || active[a].weight < active[victim].weight ||
                        (active[a].weight == active[victim].weight && active[a].end > active[victim].end)) {
                        victim = a;
                    }
                }
            }
            if (victim >= 0) {
                int r = fn->vreg_reg[active[victim].vreg];
                fn->vreg_reg[active[victim].vreg] = -1;
                fn->vreg_spill[active[victim].vreg] = ++fn->spill_count;
                fn->vreg_reg[cur.vreg] = r;
                if (is_callee_saved(r)) fn->used_callee_mask |= (uint16_t)(1u << r);
                active[victim] = cur;
            } else {
                fn->vreg_reg[cur.vreg] = -1;
                fn->vreg_spill[cur.vreg] = ++fn->spill_count;
            }
        }
    }
        /* Keep the 13-reg G_RCX allocation ONLY if it achieved zero GP spills (so G_RCX scratch is never needed) */
        if (try_rcx && fn->spill_count == xmm_spills) break;
    }

    /* Spill-slot coloring / reuse: pack non-overlapping spilled GP vregs into the minimum
     * number of stack slots so frames stay tiny and reloads use 1-byte [rbp - disp8]! */
    if (fn->spill_count > xmm_spills) {
        int max_gp_slots = fn->spill_count - xmm_spills;
        int *slot_end = (int *)malloc((size_t)max_gp_slots * sizeof(int));
        if (slot_end) {
            int used_slots = 0;
            for (int i = 0; i < iv_cnt; i++) {
                int v = ivs[i].vreg;
                if (fn->vreg_reg[v] != -1 || fn->vreg_spill[v] <= xmm_spills) continue;
                int chosen_s = -1;
                for (int s = 0; s < used_slots; s++) {
                    if (slot_end[s] <= ivs[i].start) { chosen_s = s; break; }
                }
                if (chosen_s < 0) chosen_s = used_slots++;
                slot_end[chosen_s] = ivs[i].end;
                fn->vreg_spill[v] = xmm_spills + chosen_s + 1;
            }
            fn->spill_count = xmm_spills + used_slots;
            free(slot_end);
        }
    }

    /* Record IPRA clobber mask for leaf functions */
    if (!fn->has_calls) {
        uint16_t cm = (uint16_t)((1u << G_RAX) | (1u << G_RCX) | (1u << G_RDX));
        for (int p = 0; p < fn->param_count && p < 6; p++) cm |= (uint16_t)(1u << SYSV_ARGS[p]);
        for (int v = 0; v < nv; v++) {
            int r = fn->vreg_reg[v];
            if (r >= 0 && r < 16 && !is_callee_saved(r)) cm |= (uint16_t)(1u << r);
        }
        /* inline intrinsic expansions (the only calls a leaf can have) write their
         * argument registers and scratch registers too */
        for (int i = 0; i < fn->inst_count; i++) {
            const P0Inst *in = &fn->insts[i];
            if (in->dead || in->op != P0_CALL) continue;
            P0Intrin k = p0_intrinsic_of(in->aux);
            if (k == P0_INTRIN_NONE) continue;
            cm |= p0_intrinsic_clobbers(k);
            for (int a = 0; a < (int)in->imm && a < 6; a++) cm |= (uint16_t)(1u << SYSV_ARGS[a]);
        }
        fn->clobber_mask = cm;
    } else {
        fn->clobber_mask = ALL_CALLER_MASK;
    }
    fn->has_regalloc = true;

    free(is_xmm_class);
    free(ivs);
}

/* ============================================================================
 * Direct x86-64 Machine Code Emitter
 * ============================================================================ */

static void eb(P0EmitTarget *t, uint8_t b) {
    if (*t->text_len + 1 > *t->text_cap) {
        *t->text_cap = *t->text_cap ? *t->text_cap * 2 : 16384;
        *t->text = (uint8_t *)realloc(*t->text, *t->text_cap);
    }
    (*t->text)[(*t->text_len)++] = b;
}

static void e32(P0EmitTarget *t, uint32_t v) {
    eb(t, (uint8_t)(v & 0xFF));
    eb(t, (uint8_t)((v >> 8) & 0xFF));
    eb(t, (uint8_t)((v >> 16) & 0xFF));
    eb(t, (uint8_t)((v >> 24) & 0xFF));
}

static void e64(P0EmitTarget *t, uint64_t v) {
    e32(t, (uint32_t)(v & 0xFFFFFFFFu));
    e32(t, (uint32_t)(v >> 32));
}

static void p32(P0EmitTarget *t, size_t off, int32_t v) {
    memcpy(*t->text + off, &v, 4);
}

static void erex(P0EmitTarget *t, int w, int r, int x, int b) {
    uint8_t rex = (uint8_t)(0x40 | ((w & 1) << 3) | ((r & 1) << 2) | ((x & 1) << 1) | (b & 1));
    if (rex != 0x40) eb(t, rex);
}

static void erex_force(P0EmitTarget *t, int w, int r, int x, int b) {
    uint8_t rex = (uint8_t)(0x40 | ((w & 1) << 3) | ((r & 1) << 2) | ((x & 1) << 1) | (b & 1));
    eb(t, rex);
}

static void emov_rr(P0EmitTarget *t, int dst, int src) {
    if (dst == src) return;
    erex(t, 1, src >> 3, 0, dst >> 3);
    eb(t, 0x89);
    eb(t, (uint8_t)(0xC0 | ((src & 7) << 3) | (dst & 7)));
}

static void emov_ri64(P0EmitTarget *t, int dst, int64_t v) {
    if (v == 0) {
        /* xor r32, r32 (zero-extends to 64-bit, 2-3 bytes) */
        if (dst >= 8) erex(t, 0, 1, 0, 1);
        eb(t, 0x31);
        eb(t, (uint8_t)(0xC0 | ((dst & 7) << 3) | (dst & 7)));
    } else if (v > 0 && v <= 0x7FFFFFFFLL) {
        /* mov r32, imm32 (zero-extends to 64-bit, 5-6 bytes) */
        if (dst >= 8) erex(t, 0, 0, 0, 1);
        eb(t, (uint8_t)(0xB8 + (dst & 7)));
        e32(t, (uint32_t)v);
    } else if (v >= -2147483648LL && v <= 2147483647LL) {
        /* mov r64, sign-extended imm32 (7 bytes) */
        erex(t, 1, 0, 0, dst >> 3);
        eb(t, 0xC7);
        eb(t, (uint8_t)(0xC0 | (dst & 7)));
        e32(t, (uint32_t)(int32_t)v);
    } else {
        /* movabs r64, imm64 (10 bytes) */
        erex(t, 1, 0, 0, dst >> 3);
        eb(t, (uint8_t)(0xB8 + (dst & 7)));
        e64(t, (uint64_t)v);
    }
}

static void emodrm_base_disp(P0EmitTarget *t, int reg, int base, int32_t disp) {
    int bl = base & 7;
    if (disp == 0 && bl != G_RBP) {
        eb(t, (uint8_t)(((reg & 7) << 3) | bl));
        if (bl == G_RSP) eb(t, 0x24);
    } else if (disp >= -128 && disp <= 127) {
        eb(t, (uint8_t)(0x40 | ((reg & 7) << 3) | bl));
        if (bl == G_RSP) eb(t, 0x24);
        eb(t, (uint8_t)(int8_t)disp);
    } else {
        eb(t, (uint8_t)(0x80 | ((reg & 7) << 3) | bl));
        if (bl == G_RSP) eb(t, 0x24);
        e32(t, (uint32_t)disp);
    }
}

static void emodrm_sib_disp(P0EmitTarget *t, int reg, int base, int idx, int scale_bits, int32_t disp) {
    int bl = base & 7;
    uint8_t sib = (uint8_t)(((scale_bits & 3) << 6) | ((idx & 7) << 3) | bl);
    if (disp == 0 && bl != G_RBP) {
        eb(t, (uint8_t)(((reg & 7) << 3) | 4));
        eb(t, sib);
    } else if (disp >= -128 && disp <= 127) {
        eb(t, (uint8_t)(0x40 | ((reg & 7) << 3) | 4));
        eb(t, sib);
        eb(t, (uint8_t)(int8_t)disp);
    } else {
        eb(t, (uint8_t)(0x80 | ((reg & 7) << 3) | 4));
        eb(t, sib);
        e32(t, (uint32_t)disp);
    }
}

static int32_t spill_off(int callee_cnt, int slot) {
    return -(callee_cnt * 8 + slot * 8);
}

static int load_vreg(P0EmitTarget *t, const P0Func *fn, int callee_cnt, int32_t v, int scratch) {
    int r = fn->vreg_reg[v];
    if (r >= 0) return r;
    int32_t off = spill_off(callee_cnt, fn->vreg_spill[v]);
    erex(t, 1, scratch >> 3, 0, 0);
    eb(t, 0x8B);
    emodrm_base_disp(t, scratch, G_RBP, off);
    return scratch;
}

/* Moves a call's register arguments into rdi, rsi, rdx, rcx, r8, r9 as a parallel move:
 * register sources first, ordered so no source is overwritten before it is read (cycles go
 * through a free scratch register), then spilled sources straight into their argument
 * register. Returns false (caller falls back to push/pop) for sources that are not plain GPRs. */
static bool emit_call_arg_moves(P0EmitTarget *t, const P0Func *fn, int callee_cnt, const P0Inst *in, int reg_args) {
    int src[6];
    for (int a = 0; a < reg_args; a++) {
        int32_t v = in->call_args[a];
        if (v < 0) return false;
        int r = fn->vreg_reg[v];
        if (r >= 16 || r == -2 || (r == -1 && fn->vreg_spill[v] <= 0)) return false;
        src[a] = r; /* -1: spilled */
    }
    /* scratch for cycles: a caller-saved register that is no source (destinations are argument registers) */
    int scratch = -1;
    const int cand[3] = { G_RAX, G_R11, G_R10 };
    for (int c = 0; c < 3 && scratch < 0; c++) {
        bool used = false;
        for (int a = 0; a < reg_args; a++) if (src[a] == cand[c]) used = true;
        if (!used) scratch = cand[c];
    }
    if (scratch < 0) return false;
    bool done[6] = {false};
    for (int a = 0; a < reg_args; a++) if (src[a] < 0 || src[a] == SYSV_ARGS[a]) done[a] = true;
    for (;;) {
        bool progress = false, pending = false;
        for (int a = 0; a < reg_args; a++) {
            if (done[a]) continue;
            pending = true;
            /* safe when no pending move still reads this argument's register */
            bool blocked = false;
            for (int b = 0; b < reg_args; b++) if (b != a && !done[b] && src[b] == SYSV_ARGS[a]) blocked = true;
            if (blocked) continue;
            emov_rr(t, SYSV_ARGS[a], src[a]);
            done[a] = true;
            progress = true;
        }
        if (!pending) break;
        if (!progress) {
            /* a cycle: park one destination's current value in the scratch register */
            for (int a = 0; a < reg_args; a++) {
                if (done[a]) continue;
                int d = SYSV_ARGS[a];
                emov_rr(t, scratch, d);
                for (int b = 0; b < reg_args; b++) if (!done[b] && src[b] == d) src[b] = scratch;
                break;
            }
        }
    }
    for (int a = 0; a < reg_args; a++) {
        if (src[a] >= 0) continue;
        load_vreg(t, fn, callee_cnt, in->call_args[a], SYSV_ARGS[a]);
    }
    return true;
}

static void store_vreg(P0EmitTarget *t, const P0Func *fn, int callee_cnt, int32_t v, int src) {
    if (v < 0) return;
    int r = fn->vreg_reg[v];
    if (r >= 0) {
        emov_rr(t, r, src);
    } else {
        int32_t off = spill_off(callee_cnt, fn->vreg_spill[v]);
        erex(t, 1, src >> 3, 0, 0);
        eb(t, 0x89);
        emodrm_base_disp(t, src, G_RBP, off);
    }
}

static void emit_alu_mem_src(P0EmitTarget *t, int is64, uint8_t op_rm, int dst, int32_t disp) {
    /* op dst, [rbp + disp] (op_rm = 0x03 add, 0x2B sub, 0x23 and, 0x0B or, 0x33 xor) */
    erex(t, is64, dst >> 3, 0, 0);
    eb(t, op_rm);
    emodrm_base_disp(t, dst, G_RBP, disp);
}

static int load_vreg_cached(P0EmitTarget *t, const P0Func *fn, int callee_cnt, int32_t v, int scratch, int *rax_vreg) {
    if (v < 0) return scratch;
    if (fn->vreg_reg[v] >= 0) return fn->vreg_reg[v];
    if (scratch == G_RAX && *rax_vreg == v) return G_RAX;
    if (scratch == G_RAX) *rax_vreg = v;
    int32_t off = spill_off(callee_cnt, fn->vreg_spill[v]);
    erex(t, 1, scratch >> 3, 0, 0);
    eb(t, 0x8B);
    emodrm_base_disp(t, scratch, G_RBP, off);
    return scratch;
}

static void store_vreg_cached(P0EmitTarget *t, const P0Func *fn, int callee_cnt, int32_t v, int src, int *rax_vreg) {
    if (v < 0) return;
    if (fn->vreg_reg[v] >= 0) {
        emov_rr(t, fn->vreg_reg[v], src);
        return;
    }
    int32_t off = spill_off(callee_cnt, fn->vreg_spill[v]);
    erex(t, 1, src >> 3, 0, 0);
    eb(t, 0x89);
    emodrm_base_disp(t, src, G_RBP, off);
    if (src == G_RAX) *rax_vreg = v;
    else if (*rax_vreg == v) *rax_vreg = -1;
}

static int dst_reg(const P0Func *fn, int32_t v, int scratch) {
    if (v >= 0 && fn->vreg_reg[v] >= 0 && fn->vreg_reg[v] < 16) return fn->vreg_reg[v];
    return scratch;
}

static inline bool vreg_is_xmm(const P0Func *fn, int32_t v) {
    return v >= 0 && fn->vreg_reg[v] >= 16;
}

static inline int vreg_xmm(const P0Func *fn, int32_t v) {
    return fn->vreg_reg[v] - 16;
}

static void evex3(P0EmitTarget *t, int r, int x, int b, int mmmmm, int w, int vvvv, int l, int pp);

static void emovss_rr(P0EmitTarget *t, int xd, int xs) {
    if (xd == xs) return;
    /* vmovaps xd, xs: VEX-128 full move (0-cycle rename, zero legacy/VEX mix!) */
    evex3(t, xd >> 3, 0, xs >> 3, 1, 0, 0, 0, 0);
    eb(t, 0x28);
    eb(t, (uint8_t)(0xC0 | ((xd & 7) << 3) | (xs & 7)));
}

static void emovd_xr(P0EmitTarget *t, int xd, int gp) {
    /* vmovd xd, gp32 */
    evex3(t, xd >> 3, 0, gp >> 3, 1, 0, 0, 0, 1);
    eb(t, 0x6E);
    eb(t, (uint8_t)(0xC0 | ((xd & 7) << 3) | (gp & 7)));
}

static void emovd_rx(P0EmitTarget *t, int gp, int xs) {
    /* vmovd gp32, xs */
    evex3(t, xs >> 3, 0, gp >> 3, 1, 0, 0, 0, 1);
    eb(t, 0x7E);
    eb(t, (uint8_t)(0xC0 | ((xs & 7) << 3) | (gp & 7)));
}

static int load_f32_xmm(P0EmitTarget *t, const P0Func *fn, int callee_cnt, int32_t v, int scratch_x) {
    if (vreg_is_xmm(fn, v)) return vreg_xmm(fn, v);
    if (v >= 0 && fn->vreg_reg[v] < 0) {
        int32_t off = -(callee_cnt * 8 + fn->vreg_spill[v] * 8);
        evex3(t, scratch_x >> 3, 0, 0, 1, 0, 0, 0, 2); eb(t, 0x10);
        emodrm_base_disp(t, scratch_x, G_RBP, off);
        return scratch_x;
    }
    int g = load_vreg(t, fn, callee_cnt, v, G_RAX);
    emovd_xr(t, scratch_x, g);
    return scratch_x;
}

static int load_vf32x2_xmm(P0EmitTarget *t, const P0Func *fn, int callee_cnt, int32_t v, int scratch_x) {
    if (vreg_is_xmm(fn, v)) return vreg_xmm(fn, v);
    if (v >= 0 && fn->vreg_reg[v] < 0) {
        int32_t off = -(callee_cnt * 8 + fn->vreg_spill[v] * 8);
        evex3(t, scratch_x >> 3, 0, 0, 1, 0, 0, 0, 3); eb(t, 0x10); /* vmovsd scratch_x, [rbp+off] */
        emodrm_base_disp(t, scratch_x, G_RBP, off);
        return scratch_x;
    }
    return scratch_x;
}

static void store_vf32x2_xmm(P0EmitTarget *t, const P0Func *fn, int callee_cnt, int32_t v, int src_x) {
    if (v < 0 || vreg_is_xmm(fn, v)) return;
    if (fn->vreg_reg[v] < 0) {
        int32_t off = -(callee_cnt * 8 + fn->vreg_spill[v] * 8);
        evex3(t, src_x >> 3, 0, 0, 1, 0, 0, 0, 3); eb(t, 0x11); /* vmovsd [rbp+off], src_x */
        emodrm_base_disp(t, src_x, G_RBP, off);
    }
}

/* Operand roles for vector reloads: each gets its own reserved register, and the
 * destination shares src0's (every vector sequence reads its sources before the final write). */
enum { VEC_SRC0 = 0, VEC_SRC1 = 1, VEC_SRC2 = 2, VEC_DST = 0 };

static void vec_spill_mov(P0EmitTarget *t, const P0Func *fn, int callee_cnt, int32_t v, int y, bool store) {
    int32_t off = spill_off(callee_cnt, fn->vreg_spill[v]);
    /* vmovdqu ymm, [rbp+off] / vmovdqu [rbp+off], ymm (spill areas are only 8-byte aligned) */
    evex3(t, y >> 3, 0, 0, 1, 0, 0, 1, 2);
    eb(t, store ? 0x7F : 0x6F);
    emodrm_base_disp(t, y, G_RBP, off);
}

static void vec_not_allocated(const P0Func *fn, int32_t v) {
    fprintf(stderr, "internal error: %s: vector vreg %d has neither a ymm register nor a spill slot\n",
            fn->name, v);
    abort();
}

/* ymm register holding vector operand v, reloading it from its spill slot if needed. */
static int load_vec(P0EmitTarget *t, const P0Func *fn, int callee_cnt, int32_t v, int role) {
    if (vreg_is_xmm(fn, v)) return vreg_xmm(fn, v);
    if (v < 0 || fn->vreg_reg[v] != -2 || fn->vreg_spill[v] <= 0) vec_not_allocated(fn, v);
    int y = VEC_RELOAD_FIRST + role;
    vec_spill_mov(t, fn, callee_cnt, v, y, false);
    return y;
}

/* ymm register to compute vector result v into; pair with store_vec afterwards. */
static int vec_dst(const P0Func *fn, int32_t v) {
    if (vreg_is_xmm(fn, v)) return vreg_xmm(fn, v);
    if (v < 0 || fn->vreg_reg[v] != -2 || fn->vreg_spill[v] <= 0) vec_not_allocated(fn, v);
    return VEC_RELOAD_FIRST + VEC_DST;
}

static void store_vec(P0EmitTarget *t, const P0Func *fn, int callee_cnt, int32_t v, int y) {
    if (!vreg_is_xmm(fn, v)) vec_spill_mov(t, fn, callee_cnt, v, y, true);
}

static void store_f32_xmm(P0EmitTarget *t, const P0Func *fn, int callee_cnt, int32_t v, int src_x) {
    if (v < 0) return;
    if (vreg_is_xmm(fn, v)) {
        emovss_rr(t, vreg_xmm(fn, v), src_x);
        return;
    }
    if (fn->vreg_reg[v] < 0) {
        int32_t off = -(callee_cnt * 8 + fn->vreg_spill[v] * 8);
        evex3(t, src_x >> 3, 0, 0, 1, 0, 0, 0, 2); eb(t, 0x11);
        emodrm_base_disp(t, src_x, G_RBP, off);
        return;
    }
    int d = dst_reg(fn, v, G_RAX);
    emovd_rx(t, d, src_x);
    store_vreg(t, fn, callee_cnt, v, d);
}

static void evex3(P0EmitTarget *t, int r, int x, int b, int mmmmm, int w, int vvvv, int l, int pp) {
    eb(t, 0xC4);
    eb(t, (uint8_t)(((r ? 0 : 1) << 7) | ((x ? 0 : 1) << 6) | ((b ? 0 : 1) << 5) | (mmmmm & 0x1F)));
    eb(t, (uint8_t)(((w & 1) << 7) | (((~vvvv) & 0xF) << 3) | ((l & 1) << 2) | (pp & 3)));
}

static uint8_t cc_to_jcc(P0CmpOp cc) {
    switch (cc) {
        case P0_CC_EQ:  return 0x84;
        case P0_CC_NE:  return 0x85;
        case P0_CC_LT:  return 0x8C;
        case P0_CC_LE:  return 0x8E;
        case P0_CC_GT:  return 0x8F;
        case P0_CC_GE:  return 0x8D;
        case P0_CC_ULT: return 0x82;
        case P0_CC_ULE: return 0x86;
        case P0_CC_UGT: return 0x87;
        case P0_CC_UGE: return 0x83;
    }
    return 0x84;
}

static uint8_t cc_to_setcc(P0CmpOp cc) {
    switch (cc) {
        case P0_CC_EQ:  return 0x94;
        case P0_CC_NE:  return 0x95;
        case P0_CC_LT:  return 0x9C;
        case P0_CC_LE:  return 0x9E;
        case P0_CC_GT:  return 0x9F;
        case P0_CC_GE:  return 0x9D;
        case P0_CC_ULT: return 0x92;
        case P0_CC_ULE: return 0x96;
        case P0_CC_UGT: return 0x97;
        case P0_CC_UGE: return 0x93;
    }
    return 0x94;
}

static void emit_alu_imm(P0EmitTarget *t, uint8_t sub, int dst, int32_t imm) {
    erex(t, 1, 0, 0, dst >> 3);
    if (imm >= -128 && imm <= 127) {
        eb(t, 0x83);
        eb(t, (uint8_t)(0xC0 | ((sub & 7) << 3) | (dst & 7)));
        eb(t, (uint8_t)(int8_t)imm);
    } else {
        eb(t, 0x81);
        eb(t, (uint8_t)(0xC0 | ((sub & 7) << 3) | (dst & 7)));
        e32(t, (uint32_t)imm);
    }
}

/* Report the stack-frame effect of the instruction just emitted (for unwind tables) */
static void note_unwind(P0EmitTarget *t, LatUnwindKind kind, int reg, int32_t value) {
    if (t->add_unwind) t->add_unwind(t->unwind_ctx, *t->text_len, kind, reg, value);
}

static void emit_epilogue_p0(P0EmitTarget *t, bool no_frame, bool align32, const int *saved, int callee_cnt, int32_t frame_sz) {
    if (!no_frame) {
        note_unwind(t, LAT_UNWIND_EPILOGUE_BEGIN, LAT_UNWIND_NO_REG, 0);
        if (align32) {
            if (callee_cnt == 0) {
                eb(t, 0x48); eb(t, 0x89); eb(t, 0xEC); /* mov rsp, rbp */
            } else {
                erex(t, 1, 0, 0, 0);
                eb(t, 0x8D);
                emodrm_base_disp(t, G_RSP, G_RBP, -(callee_cnt * 8));
            }
            note_unwind(t, LAT_UNWIND_SP_FROM_FRAME, G_RSP, -(callee_cnt * 8));
        } else if (frame_sz > 0) {
            eb(t, 0x48); eb(t, 0x81); eb(t, 0xC4); e32(t, (uint32_t)frame_sz);
            note_unwind(t, LAT_UNWIND_FREE, G_RSP, frame_sz);
        }
        for (int i = callee_cnt - 1; i >= 0; i--) {
            int r = saved[i];
            if (r >= 8) eb(t, 0x41);
            eb(t, (uint8_t)(0x58 + (r & 7)));
            note_unwind(t, LAT_UNWIND_POP, r, 0);
        }
        eb(t, 0x5D); /* pop rbp */
        note_unwind(t, LAT_UNWIND_POP, G_RBP, 0);
    }
    eb(t, 0xC3); /* ret */
    if (!no_frame) note_unwind(t, LAT_UNWIND_EPILOGUE_END, LAT_UNWIND_NO_REG, 0);
}

/* Tracks the last (line, file) reported to the line table so only changes are emitted */
typedef struct {
    int line;
    int file;
} P0LinePos;

static void note_src_pos(P0EmitTarget *t, P0LinePos *last, int line, int file) {
    if (!t->add_line || line <= 0) return;
    if (line == last->line && file == last->file) return;
    t->add_line(t->line_ctx, *t->text_len, line, file);
    last->line = line;
    last->file = file;
}

bool p0_emit_x64(P0Func *fn, P0EmitTarget *t, size_t *out_off, size_t *out_size) {
    /* Align function entry to 16 bytes */
    while (*t->text_len & 15) eb(t, 0x90);
    size_t fn_start = *t->text_len;
    /* Prologue and parameter moves belong to the `fn` line (gdb's prologue skip relies on
     * the body starting a new row). */
    P0LinePos last_pos = {0, -1};
    note_src_pos(t, &last_pos, fn->decl_line, fn->decl_file);

    int saved[5];
    int callee_cnt = 0;
    for (int k = 0; k < 5; k++) {
        if (fn->used_callee_mask & (1u << CALLEE_REGS[k])) saved[callee_cnt++] = CALLEE_REGS[k];
    }

    bool no_frame = (!fn->has_calls && fn->spill_count == 0 && fn->stack_buf_bytes == 0 &&
                     callee_cnt == 0 && fn->param_count <= 6);
    bool align32 = (!no_frame && fn->stack_buf_bytes >= 1024);
    int32_t frame_sz = 0;
    if (!no_frame) {
        int32_t raw = fn->spill_count * 8 + fn->stack_buf_bytes;
        if (align32) {
            frame_sz = (raw + 31) & ~31;
        } else {
            int32_t need_mod = (callee_cnt & 1) ? 8 : 0;
            frame_sz = (raw + 15) & ~15;
            if ((frame_sz & 15) != need_mod) frame_sz += 8;
        }

        eb(t, 0x55);                                  /* push rbp */
        note_unwind(t, LAT_UNWIND_PUSH, G_RBP, 0);
        eb(t, 0x48); eb(t, 0x89); eb(t, 0xE5);        /* mov rbp, rsp */
        note_unwind(t, LAT_UNWIND_SET_FRAME, G_RBP, 0);
        for (int i = 0; i < callee_cnt; i++) {
            int r = saved[i];
            if (r >= 8) eb(t, 0x41);
            eb(t, (uint8_t)(0x50 + (r & 7)));
            note_unwind(t, LAT_UNWIND_PUSH, r, 0);
        }
        if (frame_sz > 0) {
            eb(t, 0x48); eb(t, 0x81); eb(t, 0xEC); e32(t, (uint32_t)frame_sz);
            note_unwind(t, LAT_UNWIND_ALLOC, G_RSP, frame_sz);
        }
        if (align32) {
            eb(t, 0x48); eb(t, 0x83); eb(t, 0xE4); eb(t, 0xE0); /* and rsp, -32 */
        }
    }

    /* Emit parallel-safe incoming parameter moves at function entry */
    int32_t param_dsts[16];
    for (int p = 0; p < 16; p++) param_dsts[p] = -1;
    for (int i = 0; i < fn->inst_count; i++) {
        const P0Inst *in = &fn->insts[i];
        if (!in->dead && in->op == P0_PARAM && in->imm >= 0 && in->imm < 16) {
            param_dsts[in->imm] = in->dst;
        }
    }
    /* First move any register param whose destination is a stack slot or non-ABI reg;
     * for register-to-register ABI permutations, save colliding ABI regs via RAX/RCX/RDX. */
    int param_src_reg[6];
    int param_tgt_reg[6];
    bool param_done[6];
    for (int p = 0; p < 6; p++) {
        param_src_reg[p] = SYSV_ARGS[p];
        param_tgt_reg[p] = (param_dsts[p] >= 0) ? fn->vreg_reg[param_dsts[p]] : -1;
        param_done[p] = (param_dsts[p] < 0);
        if (param_dsts[p] >= 0 && param_tgt_reg[p] >= 16) {
            emovd_xr(t, param_tgt_reg[p] - 16, SYSV_ARGS[p]);
            param_done[p] = true;
        } else if (param_dsts[p] >= 0 && param_tgt_reg[p] < 0) {
            store_vreg(t, fn, callee_cnt, param_dsts[p], SYSV_ARGS[p]);
            param_done[p] = true;
        }
    }
    for (int iter = 0; iter < 12; iter++) {
        bool progress = false;
        for (int p = 0; p < 6; p++) {
            if (param_done[p]) continue;
            if (param_tgt_reg[p] == param_src_reg[p]) { param_done[p] = true; progress = true; continue; }
            bool blocked = false;
            for (int q = 0; q < 6; q++) {
                if (!param_done[q] && q != p && param_src_reg[q] == param_tgt_reg[p]) { blocked = true; break; }
            }
            if (!blocked) {
                emov_rr(t, param_tgt_reg[p], param_src_reg[p]);
                param_done[p] = true;
                progress = true;
            }
        }
        if (!progress) {
            /* Break cycle using RAX */
            int cyc = -1;
            for (int p = 0; p < 6; p++) if (!param_done[p]) { cyc = p; break; }
            if (cyc < 0) break;
            emov_rr(t, G_RAX, param_src_reg[cyc]);
            param_src_reg[cyc] = G_RAX;
        }
    }
    /* Stack-passed params 6..15 */
    for (int p = 6; p < fn->param_count && p < 16; p++) {
        if (param_dsts[p] < 0) continue;
        if (vreg_is_xmm(fn, param_dsts[p])) {
            int xd = vreg_xmm(fn, param_dsts[p]);
            eb(t, 0xF3); erex(t, 0, xd >> 3, 0, 0); eb(t, 0x0F); eb(t, 0x10);
            emodrm_base_disp(t, xd, G_RBP, 16 + (p - 6) * 8);
            continue;
        }
        int d = dst_reg(fn, param_dsts[p], G_RAX);
        erex(t, 1, d >> 3, 0, 0);
        eb(t, 0x8B);
        emodrm_base_disp(t, d, G_RBP, 16 + (p - 6) * 8);
        store_vreg(t, fn, callee_cnt, param_dsts[p], d);
    }

    /* Label offset table & branch patch list */
    int nl = fn->label_count > 0 ? fn->label_count : 1;
    size_t *lbl_off = (size_t *)malloc((size_t)nl * sizeof(size_t));
    for (int l = 0; l < nl; l++) lbl_off[l] = SIZE_MAX; /* not placed yet */
    typedef struct { size_t patch_off; int label; } BPatch;
    /* Inverted P0_CBR_BITMASK emits 2 branch patches per instruction. */
    size_t patch_cap = (size_t)fn->inst_count * 2 + 16;
    BPatch *patches = (BPatch *)malloc(patch_cap * sizeof(BPatch));
    if (!patches) {
        free(lbl_off);
        return false;
    }
    int patch_cnt = 0;

    bool last_was_ret = false;
    bool used_avx2 = false;
    int rax_vreg = -1;
    int last_cmp_s0 = -1, last_cmp_s1 = -1;
    int32_t last_zf_vreg = -1;

    /* Mark loop-header labels (targets of backward branches) for 16-byte alignment */
    bool *is_loop_hdr = nl > 0 ? (bool *)calloc((size_t)nl, sizeof(bool)) : NULL;
    bool *is_vec = p0_vector_vregs(fn);
    if (is_loop_hdr) {
        int *lpos = (int *)malloc((size_t)nl * sizeof(int));
        for (int l = 0; l < nl; l++) lpos[l] = -1;
        for (int i = 0; i < fn->inst_count; i++) {
            if (!fn->insts[i].dead && fn->insts[i].op == P0_LABEL && fn->insts[i].aux >= 0 && fn->insts[i].aux < nl)
                lpos[fn->insts[i].aux] = i;
        }
        for (int i = 0; i < fn->inst_count; i++) {
            const P0Inst *bi = &fn->insts[i];
            if (bi->dead) continue;
            int32_t bl = -1;
            if ((bi->op == P0_BR && bi->imm == 0) || bi->op == P0_CBR_ZERO || bi->op == P0_CBR_NONZERO) bl = bi->aux;
            else if (bi->op == P0_CBR_CMP || bi->op == P0_CBR_CMP_IMM || bi->op == P0_CBR_F32) bl = p0_cbr_label(bi->aux);
            if (bl >= 0 && bl < nl && lpos[bl] >= 0 && lpos[bl] < i) is_loop_hdr[bl] = true;
        }
        free(lpos);
    }

    for (int i = 0; i < fn->inst_count; i++) {
        const P0Inst *in = &fn->insts[i];
        if (in->dead || in->op == P0_NOP || in->op == P0_PARAM) continue;
        last_was_ret = false;
        /* Only P0_CBR_CMP_IMM consumes last_zf_vreg (and clears it afterward);
         * P0_CBR_CMP/ZERO/NONZERO emit cmp/test and clobber ZF. */
        if (in->op != P0_CBR_CMP_IMM) {
            last_zf_vreg = -1;
        }
        if (in->op != P0_CBR_CMP) { last_cmp_s0 = -1; last_cmp_s1 = -1; }
        /* Labels emit no bytes; the instruction after them carries the row */
        if (in->op != P0_LABEL) note_src_pos(t, &last_pos, in->src_line, in->src_file);
        if (in->op != P0_CONST && in->op != P0_MOV && in->op != P0_ADD && in->op != P0_SUB &&
            in->op != P0_ADD32 && in->op != P0_AND && in->op != P0_OR && in->op != P0_XOR &&
            in->op != P0_ADD_IMM && in->op != P0_MUL_IMM && in->op != P0_SUB_IMM &&
            in->op != P0_AND_IMM && in->op != P0_OR_IMM && in->op != P0_XOR_IMM &&
            in->op != P0_SHL_IMM && in->op != P0_LSHR_IMM && in->op != P0_ASHR_IMM &&
            in->op != P0_BSWAP16 && in->op != P0_BSWAP32 && in->op != P0_BSWAP64 &&
            in->op != P0_LOAD8 && in->op != P0_LOAD16 && in->op != P0_LOAD32 && in->op != P0_LOAD64 &&
            in->op != P0_LOAD_IDX && in->op != P0_VF32X2_LOAD && in->op != P0_VF32X2_STORE &&
            in->op != P0_STORE8 && in->op != P0_STORE16 && in->op != P0_STORE32 && in->op != P0_STORE64 &&
            in->op != P0_CBR_CMP && in->op != P0_CBR_CMP_IMM) {
            rax_vreg = -1;
        }

        switch (in->op) {
            case P0_LABEL:
                rax_vreg = -1;
                last_zf_vreg = -1;
                if (in->aux >= 0 && in->aux < nl) lbl_off[in->aux] = *t->text_len;
                break;

            case P0_CONST: {
                if (vreg_is_xmm(fn, in->dst)) {
                    int xd = vreg_xmm(fn, in->dst);
                    if (in->imm == 0) {
                        /* vxorps xd, xd, xd */
                        evex3(t, xd >> 3, 0, xd >> 3, 1, 0, xd, 0, 0);
                        eb(t, 0x57);
                        eb(t, (uint8_t)(0xC0 | ((xd & 7) << 3) | (xd & 7)));
                    } else {
                        emov_ri64(t, G_RAX, (uint64_t)(uint32_t)in->imm);
                        emovd_xr(t, xd, G_RAX);
                        rax_vreg = -1;
                    }
                    break;
                }
                if (fn->vreg_reg[in->dst] == -2) {
                    int32_t off = -(callee_cnt * 8 + fn->vreg_spill[in->dst] * 8);
                    /* movl $imm32, [rbp + off] (4-byte store matches movss 4-byte load -> zero STF stall!) */
                    eb(t, 0xC7);
                    emodrm_base_disp(t, 0, G_RBP, off);
                    e32(t, (uint32_t)in->imm);
                    break;
                }
                int d = dst_reg(fn, in->dst, G_RAX);
                if (d == G_RAX) rax_vreg = -1;
                emov_ri64(t, d, in->imm);
                store_vreg_cached(t, fn, callee_cnt, in->dst, d, &rax_vreg);
                break;
            }

            case P0_MOV: {
                if (in->dst >= 0 && in->src0 >= 0 && is_vec[in->dst]) {
                    int ys = load_vec(t, fn, callee_cnt, in->src0, VEC_SRC0);
                    int yd = vec_dst(fn, in->dst);
                    if (yd != ys) {
                        /* vmovdqa yd, ys */
                        evex3(t, yd >> 3, 0, ys >> 3, 1, 0, 0, 1, 1);
                        eb(t, 0x6F);
                        eb(t, (uint8_t)(0xC0 | ((yd & 7) << 3) | (ys & 7)));
                    }
                    store_vec(t, fn, callee_cnt, in->dst, yd);
                    break;
                }
                bool dx = vreg_is_xmm(fn, in->dst);
                bool sx = vreg_is_xmm(fn, in->src0);
                if (dx && sx) {
                    int yd = vreg_xmm(fn, in->dst), ys = vreg_xmm(fn, in->src0);
                    if (yd != ys) {
                        if (used_avx2) {
                            /* vmovdqa yd, ys (256-bit, preserves full ymm/xmm register) */
                            evex3(t, yd >> 3, 0, ys >> 3, 1, 0, 0, 1, 1);
                            eb(t, 0x6F);
                            eb(t, (uint8_t)(0xC0 | ((yd & 7) << 3) | (ys & 7)));
                        } else {
                            emovss_rr(t, yd, ys);
                        }
                    }
                } else if (dx) {
                    if (in->src0 >= 0 && fn->vreg_reg[in->src0] == -2) {
                        /* Spilled XMM/VF32X2 vreg: 64-bit vmovsd preserves both f32 lanes. */
                        load_vf32x2_xmm(t, fn, callee_cnt, in->src0, vreg_xmm(fn, in->dst));
                    } else {
                        int g = load_vreg_cached(t, fn, callee_cnt, in->src0, G_RAX, &rax_vreg);
                        emovd_xr(t, vreg_xmm(fn, in->dst), g);
                    }
                } else if (sx) {
                    if (in->dst >= 0 && fn->vreg_reg[in->dst] == -2) {
                        /* Spilled XMM/VF32X2 vreg: 64-bit vmovsd preserves both f32 lanes. */
                        store_vf32x2_xmm(t, fn, callee_cnt, in->dst, vreg_xmm(fn, in->src0));
                        if (rax_vreg == in->dst) rax_vreg = -1;
                    } else {
                        int d = dst_reg(fn, in->dst, G_RAX);
                        if (d == G_RAX) rax_vreg = -1;
                        emovd_rx(t, d, vreg_xmm(fn, in->src0));
                        store_vreg_cached(t, fn, callee_cnt, in->dst, d, &rax_vreg);
                    }
                } else {
                    int s = load_vreg_cached(t, fn, callee_cnt, in->src0, G_RAX, &rax_vreg);
                    store_vreg_cached(t, fn, callee_cnt, in->dst, s, &rax_vreg);
                }
                break;
            }

            case P0_ADD: {
                if (in->dst >= 0 && fn->vreg_reg[in->dst] < 0) {
                    int reg_op = -1;
                    if (in->src0 == in->dst && in->src1 >= 0 && fn->vreg_reg[in->src1] >= 0 && fn->vreg_reg[in->src1] < 16)
                        reg_op = fn->vreg_reg[in->src1];
                    else if (in->src1 == in->dst && in->src0 >= 0 && fn->vreg_reg[in->src0] >= 0 && fn->vreg_reg[in->src0] < 16)
                        reg_op = fn->vreg_reg[in->src0];
                    if (reg_op >= 0) {
                        /* add [rbp + off], reg_op (1-inst RMW, preserves rax_vreg!) */
                        erex(t, 1, reg_op >> 3, 0, 0);
                        eb(t, 0x01);
                        emodrm_base_disp(t, reg_op, G_RBP, spill_off(callee_cnt, fn->vreg_spill[in->dst]));
                        if (rax_vreg == in->dst) rax_vreg = -1;
                        break;
                    }
                }
                int d = dst_reg(fn, in->dst, G_RAX);
                int s0 = load_vreg_cached(t, fn, callee_cnt, in->src0, G_RAX, &rax_vreg);
                if (fn->vreg_reg[in->src1] < 0) {
                    if (d != s0) { if (d == G_RAX) rax_vreg = -1; emov_rr(t, d, s0); }
                    else if (d == G_RAX) rax_vreg = -1;
                    emit_alu_mem_src(t, 1, 0x03, d, spill_off(callee_cnt, fn->vreg_spill[in->src1]));
                } else {
                    int s1 = fn->vreg_reg[in->src1];
                    if (d == G_RAX) rax_vreg = -1;
                    if (d == s0) {
                        erex(t, 1, s1 >> 3, 0, d >> 3); eb(t, 0x01); eb(t, (uint8_t)(0xC0 | ((s1 & 7) << 3) | (d & 7)));
                    } else if (d == s1) {
                        erex(t, 1, s0 >> 3, 0, d >> 3); eb(t, 0x01); eb(t, (uint8_t)(0xC0 | ((s0 & 7) << 3) | (d & 7)));
                    } else {
                        int breg = s0, ireg = s1;
                        if ((ireg & 7) == G_RSP || (breg & 7) == G_RBP) { int tmp = breg; breg = ireg; ireg = tmp; }
                        if ((ireg & 7) != G_RSP && (breg & 7) != G_RBP) {
                            erex(t, 1, d >> 3, ireg >> 3, breg >> 3); eb(t, 0x8D);
                            emodrm_sib_disp(t, d, breg, ireg, 0, 0);
                        } else {
                            emov_rr(t, d, s0);
                            erex(t, 1, s1 >> 3, 0, d >> 3); eb(t, 0x01); eb(t, (uint8_t)(0xC0 | ((s1 & 7) << 3) | (d & 7)));
                        }
                    }
                }
                store_vreg_cached(t, fn, callee_cnt, in->dst, d, &rax_vreg);
                break;
            }

            case P0_SUB: {
                int d = dst_reg(fn, in->dst, G_RAX);
                int s0 = load_vreg_cached(t, fn, callee_cnt, in->src0, G_RAX, &rax_vreg);
                if (fn->vreg_reg[in->src1] < 0) {
                    if (d != s0) { if (d == G_RAX) rax_vreg = -1; emov_rr(t, d, s0); }
                    else if (d == G_RAX) rax_vreg = -1;
                    emit_alu_mem_src(t, 1, 0x2B, d, spill_off(callee_cnt, fn->vreg_spill[in->src1]));
                } else {
                    int s1 = fn->vreg_reg[in->src1];
                    if (d == G_RAX) rax_vreg = -1;
                    if (d == s1 && d != s0) { emov_rr(t, G_RCX, s1); s1 = G_RCX; }
                    emov_rr(t, d, s0);
                    erex(t, 1, s1 >> 3, 0, d >> 3); eb(t, 0x29); eb(t, (uint8_t)(0xC0 | ((s1 & 7) << 3) | (d & 7)));
                }
                store_vreg_cached(t, fn, callee_cnt, in->dst, d, &rax_vreg);
                break;
            }

            case P0_ADD32: {
                int d = dst_reg(fn, in->dst, G_RAX);
                int s0 = load_vreg_cached(t, fn, callee_cnt, in->src0, G_RAX, &rax_vreg);
                if (fn->vreg_reg[in->src1] < 0) {
                    if (d != s0) {
                        if (d == G_RAX) rax_vreg = -1;
                        erex(t, 0, s0 >> 3, 0, d >> 3); eb(t, 0x89); eb(t, (uint8_t)(0xC0 | ((s0 & 7) << 3) | (d & 7)));
                    } else if (d == G_RAX) rax_vreg = -1;
                    emit_alu_mem_src(t, 0, 0x03, d, spill_off(callee_cnt, fn->vreg_spill[in->src1]));
                } else {
                    int s1 = fn->vreg_reg[in->src1];
                    if (d == G_RAX) rax_vreg = -1;
                    if (d == s0) {
                        erex(t, 0, s1 >> 3, 0, d >> 3); eb(t, 0x01);
                        eb(t, (uint8_t)(0xC0 | ((s1 & 7) << 3) | (d & 7)));
                    } else if (d == s1) {
                        erex(t, 0, s0 >> 3, 0, d >> 3); eb(t, 0x01);
                        eb(t, (uint8_t)(0xC0 | ((s0 & 7) << 3) | (d & 7)));
                    } else {
                        int breg = s0, ireg = s1;
                        if ((ireg & 7) == G_RSP || (breg & 7) == G_RBP) { int tmp = breg; breg = ireg; ireg = tmp; }
                        if ((ireg & 7) != G_RSP && (breg & 7) != G_RBP) {
                            /* 3-address 32-bit lea d, [breg + ireg] (zero-extends to 64b!) */
                            erex(t, 0, d >> 3, ireg >> 3, breg >> 3); eb(t, 0x8D);
                            emodrm_sib_disp(t, d, breg, ireg, 0, 0);
                        } else {
                            erex(t, 0, s0 >> 3, 0, d >> 3); eb(t, 0x89);
                            eb(t, (uint8_t)(0xC0 | ((s0 & 7) << 3) | (d & 7)));
                            erex(t, 0, s1 >> 3, 0, d >> 3); eb(t, 0x01);
                            eb(t, (uint8_t)(0xC0 | ((s1 & 7) << 3) | (d & 7)));
                        }
                    }
                }
                store_vreg_cached(t, fn, callee_cnt, in->dst, d, &rax_vreg);
                break;
            }

            case P0_SUB32: {
                int s0 = load_vreg(t, fn, callee_cnt, in->src0, G_RAX);
                int s1 = load_vreg(t, fn, callee_cnt, in->src1, G_RCX);
                int d = dst_reg(fn, in->dst, G_RAX);
                if (d == s1 && d != s0) {
                    emov_rr(t, G_RCX, s1);
                    s1 = G_RCX;
                }
                if (d != s0) {
                    erex(t, 0, s0 >> 3, 0, d >> 3); eb(t, 0x89);
                    eb(t, (uint8_t)(0xC0 | ((s0 & 7) << 3) | (d & 7)));
                }
                erex(t, 0, s1 >> 3, 0, d >> 3); eb(t, 0x29);
                eb(t, (uint8_t)(0xC0 | ((s1 & 7) << 3) | (d & 7)));
                store_vreg(t, fn, callee_cnt, in->dst, d);
                break;
            }

            case P0_NOT32: {
                int s0 = load_vreg(t, fn, callee_cnt, in->src0, G_RAX);
                int d = dst_reg(fn, in->dst, G_RAX);
                if (d != s0) {
                    erex(t, 0, s0 >> 3, 0, d >> 3); eb(t, 0x89);
                    eb(t, (uint8_t)(0xC0 | ((s0 & 7) << 3) | (d & 7)));
                }
                erex(t, 0, 0, 0, d >> 3); eb(t, 0xF7);
                eb(t, (uint8_t)(0xD0 | (d & 7)));
                store_vreg(t, fn, callee_cnt, in->dst, d);
                break;
            }

            case P0_SELECT_CMP_IMM: {
                int s0 = load_vreg(t, fn, callee_cnt, in->src0, G_RAX);
                int s1 = load_vreg(t, fn, callee_cnt, in->src1, G_RCX);
                int s2 = load_vreg(t, fn, callee_cnt, in->src2, G_RDX);
                int d = dst_reg(fn, in->dst, G_RAX);
                emit_alu_imm(t, 7, s0, (int32_t)in->imm); /* cmp s0, imm32 */
                uint8_t cmov_t = (uint8_t)(cc_to_setcc((P0CmpOp)in->aux) - 0x50);
                uint8_t cmov_f = (uint8_t)(cmov_t ^ 1);
                if (d == s1) {
                    /* cmov<!cc> d, s2 */
                    erex(t, 1, d >> 3, 0, s2 >> 3); eb(t, 0x0F); eb(t, cmov_f);
                    eb(t, (uint8_t)(0xC0 | ((d & 7) << 3) | (s2 & 7)));
                } else {
                    emov_rr(t, d, s2);
                    /* cmov<cc> d, s1 */
                    erex(t, 1, d >> 3, 0, s1 >> 3); eb(t, 0x0F); eb(t, cmov_t);
                    eb(t, (uint8_t)(0xC0 | ((d & 7) << 3) | (s1 & 7)));
                }
                store_vreg(t, fn, callee_cnt, in->dst, d);
                break;
            }

            case P0_SELECT: {
                int s0 = load_vreg(t, fn, callee_cnt, in->src0, G_RAX);
                int s1 = load_vreg(t, fn, callee_cnt, in->src1, G_RCX);
                int s2 = load_vreg(t, fn, callee_cnt, in->src2, G_RDX);
                int d = dst_reg(fn, in->dst, G_RAX);
                /* test s0, s0 (sets ZF without modifying regs); mov does not affect flags */
                erex(t, 1, s0 >> 3, 0, s0 >> 3); eb(t, 0x85);
                eb(t, (uint8_t)(0xC0 | ((s0 & 7) << 3) | (s0 & 7)));
                if (d == s1) {
                    /* cmove d, s2 */
                    erex(t, 1, d >> 3, 0, s2 >> 3); eb(t, 0x0F); eb(t, 0x44);
                    eb(t, (uint8_t)(0xC0 | ((d & 7) << 3) | (s2 & 7)));
                } else {
                    emov_rr(t, d, s2);
                    /* cmovne d, s1 */
                    erex(t, 1, d >> 3, 0, s1 >> 3); eb(t, 0x0F); eb(t, 0x45);
                    eb(t, (uint8_t)(0xC0 | ((d & 7) << 3) | (s1 & 7)));
                }
                store_vreg(t, fn, callee_cnt, in->dst, d);
                break;
            }

            case P0_MUL: {
                /* BMI2 mulx fusion: if next live inst is P0_UMULH64 on the same operands,
                 * emit ONE `mulx rcx, rax, s1` (RCX:RAX = RDX * s1) -> 2x fewer multiplies! */
                int ni = i + 1;
                while (ni < fn->inst_count && fn->insts[ni].dead) ni++;
                if (ni < fn->inst_count && fn->insts[ni].op == P0_UMULH64 &&
                    ((fn->insts[ni].src0 == in->src0 && fn->insts[ni].src1 == in->src1) ||
                     (fn->insts[ni].src0 == in->src1 && fn->insts[ni].src1 == in->src0)) &&
                    in->dst != in->src0 && in->dst != in->src1) {
                    const P0Inst *nx = &fn->insts[ni];
                    int s0 = load_vreg(t, fn, callee_cnt, in->src0, G_RDX);
                    int s1 = load_vreg(t, fn, callee_cnt, in->src1, G_RCX);
                    if (s1 == G_RDX) { emov_rr(t, G_RCX, G_RDX); s1 = G_RCX; }
                    if (s0 != G_RDX) emov_rr(t, G_RDX, s0);
                    /* mulx rcx, rax, s1 (VEX.LZ.F2.0F38.W1 F6 /r: RCX=hi, RAX=lo) */
                    eb(t, 0xC4);
                    eb(t, (s1 >= 8) ? 0xC2 : 0xE2);
                    eb(t, 0xFB);
                    eb(t, 0xF6);
                    eb(t, (uint8_t)(0xC8 | (s1 & 7)));
                    rax_vreg = -1;
                    store_vreg(t, fn, callee_cnt, in->dst, G_RAX);
                    store_vreg(t, fn, callee_cnt, nx->dst, G_RCX);
                    i = ni;
                    break;
                }
                int s0 = load_vreg(t, fn, callee_cnt, in->src0, G_RAX);
                int s1 = load_vreg(t, fn, callee_cnt, in->src1, G_RCX);
                int d = dst_reg(fn, in->dst, G_RAX);
                if (d == s1 && d != s0) { int tmp = s0; s0 = s1; s1 = tmp; }
                emov_rr(t, d, s0);
                erex(t, 1, d >> 3, 0, s1 >> 3); eb(t, 0x0F); eb(t, 0xAF);
                eb(t, (uint8_t)(0xC0 | ((d & 7) << 3) | (s1 & 7)));
                store_vreg(t, fn, callee_cnt, in->dst, d);
                break;
            }

            case P0_SDIV:
            case P0_SREM: {
                int s0 = load_vreg(t, fn, callee_cnt, in->src0, G_RAX);
                int s1 = load_vreg(t, fn, callee_cnt, in->src1, G_RCX);
                emov_rr(t, G_RCX, s1);
                emov_rr(t, G_RAX, s0);
                eb(t, 0x48); eb(t, 0x99); /* cqo */
                eb(t, 0x48); eb(t, 0xF7); eb(t, 0xF9); /* idiv rcx */
                store_vreg(t, fn, callee_cnt, in->dst, in->op == P0_SDIV ? G_RAX : G_RDX);
                break;
            }

            case P0_SDIV_IMM:
            case P0_SREM_IMM: {
                int64_t d = in->imm;
                int s0 = load_vreg(t, fn, callee_cnt, in->src0, G_RAX);
                if (d >= 2 && (d & (d - 1)) == 0) {
                    int k = 0;
                    while ((1LL << k) < d) k++;
                    emov_rr(t, G_RAX, s0);
                    emov_rr(t, G_RDX, G_RAX);
                    eb(t, 0x48); eb(t, 0xC1); eb(t, 0xFA); eb(t, 63);
                    eb(t, 0x48); eb(t, 0xC1); eb(t, 0xEA); eb(t, (uint8_t)(64 - k));
                    eb(t, 0x48); eb(t, 0x01); eb(t, 0xC2);
                    eb(t, 0x48); eb(t, 0xC1); eb(t, 0xFA); eb(t, (uint8_t)k);
                    if (in->op == P0_SREM_IMM) {
                        eb(t, 0x48); eb(t, 0xC1); eb(t, 0xE2); eb(t, (uint8_t)k);
                        eb(t, 0x48); eb(t, 0x29); eb(t, 0xD0);
                        store_vreg(t, fn, callee_cnt, in->dst, G_RAX);
                    } else {
                        store_vreg(t, fn, callee_cnt, in->dst, G_RDX);
                    }
                } else {
                    /* Granlund-Montgomery signed 64-bit magic multiplier for d >= 3 */
                    uint64_t ad = (uint64_t)d;
                    uint64_t two63 = 1ULL << 63;
                    uint64_t anc = two63 - 1 - (two63 % ad);
                    int p = 63;
                    uint64_t q1 = two63 / anc, r1 = two63 - q1 * anc;
                    uint64_t q2 = two63 / ad,  r2 = two63 - q2 * ad;
                    uint64_t delta;
                    do {
                        p++;
                        q1 *= 2; r1 *= 2;
                        if (r1 >= anc) { q1++; r1 -= anc; }
                        q2 *= 2; r2 *= 2;
                        if (r2 >= ad) { q2++; r2 -= ad; }
                        delta = ad - r2;
                    } while (q1 < delta || (q1 == delta && r1 == 0));
                    uint64_t mag = q2 + 1;
                    int sh = p - 64;
                    bool need_add = (mag >= two63);

                    int nreg = s0;
                    if (s0 == G_RAX) { emov_rr(t, G_RCX, G_RAX); nreg = G_RCX; }
                    emov_ri64(t, G_RAX, (int64_t)mag);
                    erex(t, 1, 0, 0, nreg >> 3); eb(t, 0xF7); eb(t, (uint8_t)(0xE8 | (nreg & 7))); /* imul nreg */
                    if (need_add) {
                        erex(t, 1, nreg >> 3, 0, 0); eb(t, 0x01); eb(t, (uint8_t)(0xC0 | ((nreg & 7) << 3) | G_RDX));
                    }
                    if (sh > 0) {
                        eb(t, 0x48); eb(t, 0xC1); eb(t, 0xFA); eb(t, (uint8_t)sh); /* sar rdx, sh */
                    }
                    emov_rr(t, G_RAX, nreg);
                    eb(t, 0x48); eb(t, 0xC1); eb(t, 0xE8); eb(t, 63); /* shr rax, 63 */
                    eb(t, 0x48); eb(t, 0x01); eb(t, 0xC2);            /* add rdx, rax */
                    if (in->op == P0_SREM_IMM) {
                        if (d >= -2147483648LL && d <= 2147483647LL) {
                            eb(t, 0x48); eb(t, 0x69); eb(t, (uint8_t)(0xC0 | (G_RDX << 3) | G_RDX)); e32(t, (uint32_t)(int32_t)d);
                        } else {
                            emov_ri64(t, G_RAX, d);
                            eb(t, 0x48); eb(t, 0x0F); eb(t, 0xAF); eb(t, (uint8_t)(0xC0 | (G_RDX << 3) | G_RAX));
                        }
                        emov_rr(t, G_RAX, nreg);
                        eb(t, 0x48); eb(t, 0x29); eb(t, 0xD0); /* sub rax, rdx */
                        store_vreg(t, fn, callee_cnt, in->dst, G_RAX);
                    } else {
                        store_vreg(t, fn, callee_cnt, in->dst, G_RDX);
                    }
                }
                break;
            }

            case P0_ANDN: {
                /* BMI1 andn dst, src0, src1: dst = (~src0) & src1 (VEX.LZ.0F38.W1 F2 /r) */
                int s0 = load_vreg_cached(t, fn, callee_cnt, in->src0, G_RAX, &rax_vreg);
                int s1 = load_vreg(t, fn, callee_cnt, in->src1, G_RCX);
                int d = dst_reg(fn, in->dst, G_RAX);
                if (d == G_RAX) rax_vreg = -1;
                evex3(t, d >> 3, 0, s1 >> 3, 2, 1, s0, 0, 0);
                eb(t, 0xF2);
                eb(t, (uint8_t)(0xC0 | ((d & 7) << 3) | (s1 & 7)));
                store_vreg_cached(t, fn, callee_cnt, in->dst, d, &rax_vreg);
                if (fn->vreg_reg[in->dst] >= 0) last_zf_vreg = in->dst;
                break;
            }

            case P0_AND:
            case P0_OR:
            case P0_XOR: {
                int d = dst_reg(fn, in->dst, G_RAX);
                int s0 = load_vreg_cached(t, fn, callee_cnt, in->src0, G_RAX, &rax_vreg);
                if (fn->vreg_reg[in->src1] < 0) {
                    if (d != s0) { if (d == G_RAX) rax_vreg = -1; emov_rr(t, d, s0); }
                    else if (d == G_RAX) rax_vreg = -1;
                    uint8_t op_rm = (in->op == P0_AND) ? 0x23 : (in->op == P0_OR) ? 0x0B : 0x33;
                    emit_alu_mem_src(t, 1, op_rm, d, spill_off(callee_cnt, fn->vreg_spill[in->src1]));
                } else {
                    int s1 = fn->vreg_reg[in->src1];
                    if (d == G_RAX) rax_vreg = -1;
                    if (d == s1 && d != s0) { int tmp = s0; s0 = s1; s1 = tmp; }
                    emov_rr(t, d, s0);
                    uint8_t op = (in->op == P0_AND) ? 0x21 : (in->op == P0_OR) ? 0x09 : 0x31;
                    erex(t, 1, s1 >> 3, 0, d >> 3); eb(t, op); eb(t, (uint8_t)(0xC0 | ((s1 & 7) << 3) | (d & 7)));
                }
                store_vreg_cached(t, fn, callee_cnt, in->dst, d, &rax_vreg);
                break;
            }

            case P0_ADD_IMM: {
                if (in->dst >= 0 && in->src0 == in->dst && fn->vreg_reg[in->dst] < 0) {
                    int32_t off = spill_off(callee_cnt, fn->vreg_spill[in->dst]);
                    erex(t, 1, 0, 0, 0);
                    if (in->imm >= -128 && in->imm <= 127) {
                        eb(t, 0x83);
                        emodrm_base_disp(t, 0, G_RBP, off);
                        eb(t, (uint8_t)(int8_t)in->imm);
                    } else {
                        eb(t, 0x81);
                        emodrm_base_disp(t, 0, G_RBP, off);
                        e32(t, (uint32_t)(int32_t)in->imm);
                    }
                    if (rax_vreg == in->dst) rax_vreg = -1;
                    break;
                }
                int s0 = load_vreg_cached(t, fn, callee_cnt, in->src0, G_RAX, &rax_vreg);
                int d = dst_reg(fn, in->dst, G_RAX);
                if (d == s0) {
                    emit_alu_imm(t, 0, d, (int32_t)in->imm);
                } else {
                    /* 3-address lea d, [s0 + imm32] */
                    erex(t, 1, d >> 3, 0, s0 >> 3); eb(t, 0x8D);
                    emodrm_base_disp(t, d, s0, (int32_t)in->imm);
                }
                store_vreg_cached(t, fn, callee_cnt, in->dst, d, &rax_vreg);
                break;
            }

            case P0_MUL_IMM: {
                int s0 = load_vreg_cached(t, fn, callee_cnt, in->src0, G_RAX, &rax_vreg);
                int d = dst_reg(fn, in->dst, G_RAX);
                /* 3-address imul d, s0, imm8/imm32 */
                erex(t, 1, d >> 3, 0, s0 >> 3);
                if (in->imm >= -128 && in->imm <= 127) {
                    eb(t, 0x6B);
                    eb(t, (uint8_t)(0xC0 | ((d & 7) << 3) | (s0 & 7)));
                    eb(t, (uint8_t)(int8_t)in->imm);
                } else {
                    eb(t, 0x69);
                    eb(t, (uint8_t)(0xC0 | ((d & 7) << 3) | (s0 & 7)));
                    e32(t, (uint32_t)(int32_t)in->imm);
                }
                store_vreg_cached(t, fn, callee_cnt, in->dst, d, &rax_vreg);
                break;
            }

            case P0_ADD3_IMM: {
                int s0 = load_vreg(t, fn, callee_cnt, in->src0, G_RAX);
                int s1 = load_vreg(t, fn, callee_cnt, in->src1, G_RCX);
                int d = dst_reg(fn, in->dst, G_RAX);
                /* lea imm32(s0, s1, 1), d — swap if s1 is RSP (4) */
                if (s1 == G_RSP) { int tmp = s0; s0 = s1; s1 = tmp; }
                erex(t, 1, d >> 3, s1 >> 3, s0 >> 3);
                eb(t, 0x8D);
                emodrm_sib_disp(t, d, s0, s1, 0, (int32_t)in->imm);
                store_vreg(t, fn, callee_cnt, in->dst, d);
                break;
            }

            case P0_SUB_IMM:
            case P0_AND_IMM:
            case P0_OR_IMM:
            case P0_XOR_IMM: {
                int s0 = load_vreg_cached(t, fn, callee_cnt, in->src0, G_RAX, &rax_vreg);
                int d = dst_reg(fn, in->dst, G_RAX);
                if (in->op == P0_SUB_IMM && d != s0 && in->imm >= -2147483647LL && in->imm <= 2147483647LL) {
                    /* 3-address lea d, [s0 - imm32] */
                    erex(t, 1, d >> 3, 0, s0 >> 3); eb(t, 0x8D);
                    emodrm_base_disp(t, d, s0, (int32_t)(-in->imm));
                } else if (in->op == P0_AND_IMM && in->imm == 0xFFFFFFFFLL) {
                    /* Zero-extend 32 -> 64 in 2 bytes via mov d32, s0_32 */
                    erex(t, 0, s0 >> 3, 0, d >> 3);
                    eb(t, 0x89);
                    eb(t, (uint8_t)(0xC0 | ((s0 & 7) << 3) | (d & 7)));
                } else {
                    emov_rr(t, d, s0);
                    uint8_t sub = (in->op == P0_SUB_IMM) ? 5 : (in->op == P0_AND_IMM) ? 4 : (in->op == P0_OR_IMM) ? 1 : 6;
                    emit_alu_imm(t, sub, d, (int32_t)in->imm);
                }
                store_vreg_cached(t, fn, callee_cnt, in->dst, d, &rax_vreg);
                break;
            }

            case P0_SHL_IMM:
            case P0_ASHR_IMM:
            case P0_LSHR_IMM: {
                int s0 = load_vreg_cached(t, fn, callee_cnt, in->src0, G_RAX, &rax_vreg);
                int d = dst_reg(fn, in->dst, G_RAX);
                emov_rr(t, d, s0);
                uint8_t sub = (in->op == P0_SHL_IMM) ? 4 : (in->op == P0_LSHR_IMM) ? 5 : 7;
                erex(t, 1, 0, 0, d >> 3);
                eb(t, 0xC1); eb(t, (uint8_t)(0xC0 | (sub << 3) | (d & 7))); eb(t, (uint8_t)(in->imm & 63));
                store_vreg_cached(t, fn, callee_cnt, in->dst, d, &rax_vreg);
                /* Shift by 0 (mod 64) leaves ZF unchanged on x86-64. */
                if ((in->imm & 63) != 0 && fn->vreg_reg[in->dst] >= 0) last_zf_vreg = in->dst;
                break;
            }

            case P0_SHL:
            case P0_ASHR:
            case P0_LSHR: {
                int s0 = load_vreg(t, fn, callee_cnt, in->src0, G_RAX);
                int s1 = load_vreg(t, fn, callee_cnt, in->src1, G_RCX);
                int d = dst_reg(fn, in->dst, G_RAX);
                emov_rr(t, G_RCX, s1);
                emov_rr(t, d, s0);
                uint8_t sub = (in->op == P0_SHL) ? 4 : (in->op == P0_LSHR) ? 5 : 7;
                erex(t, 1, 0, 0, d >> 3);
                eb(t, 0xD3); eb(t, (uint8_t)(0xC0 | (sub << 3) | (d & 7)));
                store_vreg(t, fn, callee_cnt, in->dst, d);
                break;
            }

            case P0_ROL32:
            case P0_ROR32:
            case P0_ROL64:
            case P0_ROR64: {
                bool is64 = (in->op == P0_ROL64 || in->op == P0_ROR64);
                uint8_t sub = (in->op == P0_ROL32 || in->op == P0_ROL64) ? 0 : 1;
                int s0 = load_vreg(t, fn, callee_cnt, in->src0, G_RAX);
                int d = dst_reg(fn, in->dst, G_RAX);
                if (in->src1 >= 0) {
                    int s1 = load_vreg(t, fn, callee_cnt, in->src1, G_RCX);
                    emov_rr(t, G_RCX, s1);
                    emov_rr(t, d, s0);
                    erex(t, is64 ? 1 : 0, 0, 0, d >> 3);
                    eb(t, 0xD3); eb(t, (uint8_t)(0xC0 | (sub << 3) | (d & 7)));
                } else {
                    emov_rr(t, d, s0);
                    erex(t, is64 ? 1 : 0, 0, 0, d >> 3);
                    eb(t, 0xC1); eb(t, (uint8_t)(0xC0 | (sub << 3) | (d & 7)));
                    eb(t, (uint8_t)(in->imm & (is64 ? 63 : 31)));
                }
                store_vreg(t, fn, callee_cnt, in->dst, d);
                break;
            }

            case P0_NEG:
            case P0_NOT: {
                int s0 = load_vreg(t, fn, callee_cnt, in->src0, G_RAX);
                int d = dst_reg(fn, in->dst, G_RAX);
                emov_rr(t, d, s0);
                erex(t, 1, 0, 0, d >> 3);
                eb(t, 0xF7); eb(t, (uint8_t)(0xC0 | ((in->op == P0_NEG ? 3 : 2) << 3) | (d & 7)));
                store_vreg(t, fn, callee_cnt, in->dst, d);
                break;
            }

            case P0_LNOT: {
                int s0 = load_vreg(t, fn, callee_cnt, in->src0, G_RAX);
                erex(t, 1, s0 >> 3, 0, s0 >> 3); eb(t, 0x85); eb(t, (uint8_t)(0xC0 | ((s0 & 7) << 3) | (s0 & 7)));
                eb(t, 0x0F); eb(t, 0x94); eb(t, 0xC0);
                eb(t, 0x48); eb(t, 0x0F); eb(t, 0xB6); eb(t, 0xC0);
                store_vreg(t, fn, callee_cnt, in->dst, G_RAX);
                break;
            }

            case P0_CLZ64:
            case P0_CTZ64:
            case P0_POPCNT64: {
                int s0 = load_vreg(t, fn, callee_cnt, in->src0, G_RAX);
                int d = dst_reg(fn, in->dst, G_RAX);
                eb(t, 0xF3);
                erex(t, 1, d >> 3, 0, s0 >> 3);
                eb(t, 0x0F);
                eb(t, in->op == P0_CLZ64 ? 0xBD : (in->op == P0_CTZ64 ? 0xBC : 0xB8));
                eb(t, (uint8_t)(0xC0 | ((d & 7) << 3) | (s0 & 7)));
                store_vreg(t, fn, callee_cnt, in->dst, d);
                break;
            }

            case P0_BSWAP16: {
                int s0 = load_vreg_cached(t, fn, callee_cnt, in->src0, G_RAX, &rax_vreg);
                int d = dst_reg(fn, in->dst, G_RAX);
                /* movzwl s0, d; rol $8, d16 */
                erex(t, 0, d >> 3, 0, s0 >> 3);
                eb(t, 0x0F); eb(t, 0xB7);
                eb(t, (uint8_t)(0xC0 | ((d & 7) << 3) | (s0 & 7)));
                eb(t, 0x66);
                if (d >= 8) eb(t, 0x41);
                eb(t, 0xC1); eb(t, (uint8_t)(0xC0 | (d & 7))); eb(t, 8);
                store_vreg_cached(t, fn, callee_cnt, in->dst, d, &rax_vreg);
                break;
            }

            case P0_BSWAP32:
            case P0_BSWAP64: {
                int s0 = load_vreg_cached(t, fn, callee_cnt, in->src0, G_RAX, &rax_vreg);
                int d = dst_reg(fn, in->dst, G_RAX);
                emov_rr(t, d, s0);
                erex(t, in->op == P0_BSWAP64 ? 1 : 0, 0, 0, d >> 3);
                eb(t, 0x0F); eb(t, (uint8_t)(0xC8 + (d & 7)));
                store_vreg_cached(t, fn, callee_cnt, in->dst, d, &rax_vreg);
                break;
            }

            case P0_CRC32Q: {
                int s0 = load_vreg(t, fn, callee_cnt, in->src0, G_RAX);
                int s1 = load_vreg(t, fn, callee_cnt, in->src1, G_RCX);
                int d = dst_reg(fn, in->dst, G_RAX);
                if (d == s1 && d != s0) { emov_rr(t, G_RCX, s1); s1 = G_RCX; }
                emov_rr(t, d, s0);
                eb(t, 0xF2); erex(t, 1, d >> 3, 0, s1 >> 3);
                eb(t, 0x0F); eb(t, 0x38); eb(t, 0xF1);
                eb(t, (uint8_t)(0xC0 | ((d & 7) << 3) | (s1 & 7)));
                store_vreg(t, fn, callee_cnt, in->dst, d);
                break;
            }

            case P0_CMP:
            case P0_CMP_IMM: {
                int s0 = load_vreg(t, fn, callee_cnt, in->src0, G_RAX);
                if (in->op == P0_CMP) {
                    int s1 = load_vreg(t, fn, callee_cnt, in->src1, G_RCX);
                    erex(t, 1, s1 >> 3, 0, s0 >> 3); eb(t, 0x39);
                    eb(t, (uint8_t)(0xC0 | ((s1 & 7) << 3) | (s0 & 7)));
                } else {
                    emit_alu_imm(t, 7, s0, (int32_t)in->imm);
                }
                eb(t, 0x0F); eb(t, cc_to_setcc((P0CmpOp)in->aux)); eb(t, 0xC0);
                eb(t, 0x48); eb(t, 0x0F); eb(t, 0xB6); eb(t, 0xC0);
                store_vreg(t, fn, callee_cnt, in->dst, G_RAX);
                break;
            }

            case P0_F32_ADD:
            case P0_F32_SUB:
            case P0_F32_MUL:
            case P0_F32_DIV:
            case P0_F32_MIN:
            case P0_F32_MAX:
            case P0_F32_LT:
            case P0_F32_GT: {
                if (in->op == P0_F32_LT || in->op == P0_F32_GT) {
                    int x0 = load_f32_xmm(t, fn, callee_cnt, in->src0, 0);
                    int x1 = load_f32_xmm(t, fn, callee_cnt, in->src1, 1);
                    int d = dst_reg(fn, in->dst, G_RAX);
                    int xa = (in->op == P0_F32_LT) ? x1 : x0;
                    int xb = (in->op == P0_F32_LT) ? x0 : x1;
                    /* ucomiss xa, xb; seta al; movzx d, al */
                    erex(t, 0, xa >> 3, 0, xb >> 3);
                    eb(t, 0x0F); eb(t, 0x2E);
                    eb(t, (uint8_t)(0xC0 | ((xa & 7) << 3) | (xb & 7)));
                    eb(t, 0x0F); eb(t, 0x97); eb(t, 0xC0);
                    erex(t, 1, d >> 3, 0, 0); eb(t, 0x0F); eb(t, 0xB6);
                    eb(t, (uint8_t)(0xC0 | ((d & 7) << 3) | 0));
                    store_vreg(t, fn, callee_cnt, in->dst, d);
                } else {
                    int xd = vreg_is_xmm(fn, in->dst) ? vreg_xmm(fn, in->dst) : 0;
                    uint8_t fop = (in->op == P0_F32_ADD) ? 0x58 : (in->op == P0_F32_SUB) ? 0x5C :
                                  (in->op == P0_F32_MUL) ? 0x59 : (in->op == P0_F32_DIV) ? 0x5E :
                                  (in->op == P0_F32_MIN) ? 0x5D : 0x5F;
                    bool comm = (in->op == P0_F32_ADD || in->op == P0_F32_MUL);
                    if (in->src1 >= 0 && fn->vreg_reg[in->src1] == -2) {
                        int x0 = load_f32_xmm(t, fn, callee_cnt, in->src0, 0);
                        int32_t off = -(callee_cnt * 8 + fn->vreg_spill[in->src1] * 8);
                        evex3(t, xd >> 3, 0, 0, 1, 0, x0, 0, 2);
                        eb(t, fop);
                        emodrm_base_disp(t, xd, G_RBP, off);
                    } else if (comm && in->src0 >= 0 && fn->vreg_reg[in->src0] == -2) {
                        int x1 = load_f32_xmm(t, fn, callee_cnt, in->src1, 0);
                        int32_t off = -(callee_cnt * 8 + fn->vreg_spill[in->src0] * 8);
                        evex3(t, xd >> 3, 0, 0, 1, 0, x1, 0, 2);
                        eb(t, fop);
                        emodrm_base_disp(t, xd, G_RBP, off);
                    } else {
                        int x0 = load_f32_xmm(t, fn, callee_cnt, in->src0, 0);
                        int x1 = load_f32_xmm(t, fn, callee_cnt, in->src1, 1);
                        evex3(t, xd >> 3, 0, x1 >> 3, 1, 0, x0, 0, 2);
                        eb(t, fop);
                        eb(t, (uint8_t)(0xC0 | ((xd & 7) << 3) | (x1 & 7)));
                    }
                    store_f32_xmm(t, fn, callee_cnt, in->dst, xd);
                }
                break;
            }

            case P0_F32_NEG:
            case P0_F32_ABS: {
                bool is_abs = (in->op == P0_F32_ABS);
                if (vreg_is_xmm(fn, in->dst) || vreg_is_xmm(fn, in->src0)) {
                    int x0 = load_f32_xmm(t, fn, callee_cnt, in->src0, 0);
                    int xd = vreg_is_xmm(fn, in->dst) ? vreg_xmm(fn, in->dst) : 0;
                    emovss_rr(t, xd, x0);
                    eb(t, 0xB8); e32(t, is_abs ? 0x7FFFFFFFu : 0x80000000u);
                    emovd_xr(t, 1, G_RAX);
                    erex(t, 0, xd >> 3, 0, 0);
                    eb(t, 0x0F); eb(t, is_abs ? 0x54 : 0x57); /* andps / xorps */
                    eb(t, (uint8_t)(0xC0 | ((xd & 7) << 3) | 1));
                    store_f32_xmm(t, fn, callee_cnt, in->dst, xd);
                } else {
                    int s0 = load_vreg(t, fn, callee_cnt, in->src0, G_RAX);
                    int d = dst_reg(fn, in->dst, G_RAX);
                    if (d != s0) {
                        erex(t, 0, s0 >> 3, 0, d >> 3); eb(t, 0x89);
                        eb(t, (uint8_t)(0xC0 | ((s0 & 7) << 3) | (d & 7)));
                    }
                    /* and/xor d_32, mask */
                    erex(t, 0, 0, 0, d >> 3); eb(t, 0x81);
                    eb(t, (uint8_t)((is_abs ? 0xE0 : 0xF0) | (d & 7)));
                    e32(t, is_abs ? 0x7FFFFFFFu : 0x80000000u);
                    store_vreg(t, fn, callee_cnt, in->dst, d);
                }
                break;
            }

            case P0_F32_SQRT: {
                int x0 = load_f32_xmm(t, fn, callee_cnt, in->src0, 0);
                int xd = vreg_is_xmm(fn, in->dst) ? vreg_xmm(fn, in->dst) : 0;
                /* vsqrtss xd, x0, x0 (breaks any false dependency on xd!) */
                evex3(t, xd >> 3, 0, x0 >> 3, 1, 0, x0, 0, 2);
                eb(t, 0x51);
                eb(t, (uint8_t)(0xC0 | ((xd & 7) << 3) | (x0 & 7)));
                store_f32_xmm(t, fn, callee_cnt, in->dst, xd);
                break;
            }

            case P0_F32_FROM_INT: {
                int s0 = load_vreg(t, fn, callee_cnt, in->src0, G_RAX);
                int xd = vreg_is_xmm(fn, in->dst) ? vreg_xmm(fn, in->dst) : 0;
                /* cvtsi2ss xd, s0_64 */
                eb(t, 0xF3); erex(t, 1, xd >> 3, 0, s0 >> 3); eb(t, 0x0F); eb(t, 0x2A);
                eb(t, (uint8_t)(0xC0 | ((xd & 7) << 3) | (s0 & 7)));
                store_f32_xmm(t, fn, callee_cnt, in->dst, xd);
                break;
            }

            case P0_F32_TO_INT: {
                int x0 = load_f32_xmm(t, fn, callee_cnt, in->src0, 0);
                int d = dst_reg(fn, in->dst, G_RAX);
                /* cvttss2si d_64, x0 */
                eb(t, 0xF3); erex(t, 1, d >> 3, 0, x0 >> 3); eb(t, 0x0F); eb(t, 0x2C);
                eb(t, (uint8_t)(0xC0 | ((d & 7) << 3) | (x0 & 7)));
                store_vreg(t, fn, callee_cnt, in->dst, d);
                break;
            }

            case P0_VF32_LOAD_IDX: {
                used_avx2 = true;
                int s0 = load_vreg(t, fn, callee_cnt, in->src0, G_RAX);
                int yd = vec_dst(fn, in->dst);
                if (in->src1 < 0) {
                    evex3(t, yd >> 3, 0, s0 >> 3, 1, 0, 0, 1, 0);
                    eb(t, 0x10);
                    emodrm_base_disp(t, yd, s0, (int32_t)in->imm);
                } else {
                    int s1 = load_vreg(t, fn, callee_cnt, in->src1, G_RCX);
                    evex3(t, yd >> 3, s1 >> 3, s0 >> 3, 1, 0, 0, 1, 0);
                    eb(t, 0x10);
                    emodrm_sib_disp(t, yd, s0, s1, 2, (int32_t)in->imm);
                }
                store_vec(t, fn, callee_cnt, in->dst, yd);
                break;
            }

            case P0_VF32_STORE_IDX: {
                used_avx2 = true;
                int s0 = load_vreg(t, fn, callee_cnt, in->src0, G_RAX);
                int ys = load_vec(t, fn, callee_cnt, in->src2, VEC_SRC2);
                if (in->src1 < 0) {
                    evex3(t, ys >> 3, 0, s0 >> 3, 1, 0, 0, 1, 0);
                    eb(t, 0x11);
                    emodrm_base_disp(t, ys, s0, (int32_t)in->imm);
                } else {
                    int s1 = load_vreg(t, fn, callee_cnt, in->src1, G_RCX);
                    evex3(t, ys >> 3, s1 >> 3, s0 >> 3, 1, 0, 0, 1, 0);
                    eb(t, 0x11);
                    emodrm_sib_disp(t, ys, s0, s1, 2, (int32_t)in->imm);
                }
                break;
            }

            case P0_VF32_SPLAT: {
                used_avx2 = true;
                int xs = load_f32_xmm(t, fn, callee_cnt, in->src0, 0);
                int yd = vec_dst(fn, in->dst);
                /* vbroadcastss yd, xs */
                evex3(t, yd >> 3, 0, xs >> 3, 2, 0, 0, 1, 1);
                eb(t, 0x18);
                eb(t, (uint8_t)(0xC0 | ((yd & 7) << 3) | (xs & 7)));
                store_vec(t, fn, callee_cnt, in->dst, yd);
                break;
            }

            case P0_VF32_ADD:
            case P0_VF32_SUB:
            case P0_VF32_MUL:
            case P0_VF32_DIV: {
                used_avx2 = true;
                int y0 = load_vec(t, fn, callee_cnt, in->src0, VEC_SRC0);
                int y1 = load_vec(t, fn, callee_cnt, in->src1, VEC_SRC1);
                int yd = vec_dst(fn, in->dst);
                uint8_t fop = (in->op == P0_VF32_ADD) ? 0x58 : (in->op == P0_VF32_SUB) ? 0x5C :
                              (in->op == P0_VF32_MUL) ? 0x59 : 0x5E;
                evex3(t, yd >> 3, 0, y1 >> 3, 1, 0, y0, 1, 0);
                eb(t, fop);
                eb(t, (uint8_t)(0xC0 | ((yd & 7) << 3) | (y1 & 7)));
                store_vec(t, fn, callee_cnt, in->dst, yd);
                break;
            }

            case P0_VF32X2_LOAD: {
                int s0 = load_vreg_cached(t, fn, callee_cnt, in->src0, G_RAX, &rax_vreg);
                int xd = vreg_is_xmm(fn, in->dst) ? vreg_xmm(fn, in->dst) : 0;
                /* vmovsd xd, [s0 + disp] */
                evex3(t, xd >> 3, 0, s0 >> 3, 1, 0, 0, 0, 3);
                eb(t, 0x10);
                emodrm_base_disp(t, xd, s0, (int32_t)in->imm);
                store_vf32x2_xmm(t, fn, callee_cnt, in->dst, xd);
                break;
            }

            case P0_VF32X2_STORE: {
                int s0 = load_vreg_cached(t, fn, callee_cnt, in->src0, G_RAX, &rax_vreg);
                int xs = load_vf32x2_xmm(t, fn, callee_cnt, in->src1, 0);
                /* vmovlps [s0 + disp], xs */
                evex3(t, xs >> 3, 0, s0 >> 3, 1, 0, 0, 0, 0);
                eb(t, 0x13);
                emodrm_base_disp(t, xs, s0, (int32_t)in->imm);
                break;
            }

            case P0_VF32X2_PACK: {
                int x0 = load_f32_xmm(t, fn, callee_cnt, in->src0, 0);
                int x1 = load_f32_xmm(t, fn, callee_cnt, in->src1, 1);
                int xd = vreg_is_xmm(fn, in->dst) ? vreg_xmm(fn, in->dst) : 0;
                /* vunpcklps xd, x0, x1 */
                evex3(t, xd >> 3, 0, x1 >> 3, 1, 0, x0, 0, 0);
                eb(t, 0x14);
                eb(t, (uint8_t)(0xC0 | ((xd & 7) << 3) | (x1 & 7)));
                store_vf32x2_xmm(t, fn, callee_cnt, in->dst, xd);
                break;
            }

            case P0_VF32X2_SPLAT: {
                int x0 = load_f32_xmm(t, fn, callee_cnt, in->src0, 0);
                int xd = vreg_is_xmm(fn, in->dst) ? vreg_xmm(fn, in->dst) : 0;
                /* vshufps xd, x0, x0, 0 */
                evex3(t, xd >> 3, 0, x0 >> 3, 1, 0, x0, 0, 0);
                eb(t, 0xC6);
                eb(t, (uint8_t)(0xC0 | ((xd & 7) << 3) | (x0 & 7)));
                eb(t, 0x00);
                store_vf32x2_xmm(t, fn, callee_cnt, in->dst, xd);
                break;
            }

            case P0_VF32X2_ADD:
            case P0_VF32X2_SUB:
            case P0_VF32X2_MUL:
            case P0_VF32X2_DIV: {
                int x0 = load_vf32x2_xmm(t, fn, callee_cnt, in->src0, 0);
                int x1 = load_vf32x2_xmm(t, fn, callee_cnt, in->src1, 1);
                int xd = vreg_is_xmm(fn, in->dst) ? vreg_xmm(fn, in->dst) : 0;
                uint8_t fop = (in->op == P0_VF32X2_ADD) ? 0x58 : (in->op == P0_VF32X2_SUB) ? 0x5C :
                              (in->op == P0_VF32X2_MUL) ? 0x59 : 0x5E;
                evex3(t, xd >> 3, 0, x1 >> 3, 1, 0, x0, 0, 0);
                eb(t, fop);
                eb(t, (uint8_t)(0xC0 | ((xd & 7) << 3) | (x1 & 7)));
                store_vf32x2_xmm(t, fn, callee_cnt, in->dst, xd);
                break;
            }

            case P0_VF32X2_HADD: {
                int x0 = load_vf32x2_xmm(t, fn, callee_cnt, in->src0, 0);
                int xd = vreg_is_xmm(fn, in->dst) ? vreg_xmm(fn, in->dst) : 0;
                /* vmovshdup xmm0, x0; vaddss xd, x0, xmm0 */
                evex3(t, 0, 0, x0 >> 3, 1, 0, 0, 0, 2);
                eb(t, 0x16);
                eb(t, (uint8_t)(0xC0 | (x0 & 7)));
                evex3(t, xd >> 3, 0, 0, 1, 0, x0, 0, 2);
                eb(t, 0x58);
                eb(t, (uint8_t)(0xC0 | ((xd & 7) << 3) | 0));
                store_f32_xmm(t, fn, callee_cnt, in->dst, xd);
                break;
            }

            case P0_VF32_ADD_MEM:
            case P0_VF32_MUL_MEM: {
                used_avx2 = true;
                int s0 = load_vreg(t, fn, callee_cnt, in->src0, G_RAX);
                int s1 = load_vreg(t, fn, callee_cnt, in->src1, G_RCX);
                int ys = load_vec(t, fn, callee_cnt, in->src2, VEC_SRC2);
                int yd = vec_dst(fn, in->dst);
                uint8_t op = (in->op == P0_VF32_ADD_MEM) ? 0x58 : 0x59;
                evex3(t, yd >> 3, s1 >> 3, s0 >> 3, 1, 0, ys, 1, 0);
                eb(t, op);
                emodrm_sib_disp(t, yd, s0, s1, 2, (int32_t)in->imm);
                store_vec(t, fn, callee_cnt, in->dst, yd);
                break;
            }

            case P0_VF32_FMADD: {
                used_avx2 = true;
                int y0 = load_vec(t, fn, callee_cnt, in->src0, VEC_SRC0);
                int y1 = load_vec(t, fn, callee_cnt, in->src1, VEC_SRC1);
                int y2 = load_vec(t, fn, callee_cnt, in->src2, VEC_SRC2);
                int yd = vec_dst(fn, in->dst);
                /* yd = y0 + y1 * y2 via vfmadd231ps yd, y1, y2 */
                if (yd == y1 && yd != y0) {
                    evex3(t, 0, 0, y1 >> 3, 1, 0, 0, 1, 0); eb(t, 0x28); eb(t, (uint8_t)(0xC0 | (y1 & 7)));
                    y1 = 0;
                }
                if (yd == y2 && yd != y0) {
                    evex3(t, 0, 0, y2 >> 3, 1, 0, 0, 1, 0); eb(t, 0x28); eb(t, (uint8_t)(0xC0 | (y2 & 7)));
                    y2 = 0;
                }
                if (yd != y0) {
                    evex3(t, yd >> 3, 0, y0 >> 3, 1, 0, 0, 1, 0);
                    eb(t, 0x28);
                    eb(t, (uint8_t)(0xC0 | ((yd & 7) << 3) | (y0 & 7)));
                }
                evex3(t, yd >> 3, 0, y2 >> 3, 2, 0, y1, 1, 1);
                eb(t, 0xB8);
                eb(t, (uint8_t)(0xC0 | ((yd & 7) << 3) | (y2 & 7)));
                store_vec(t, fn, callee_cnt, in->dst, yd);
                break;
            }

            case P0_VI64_LOAD_IDX: {
                used_avx2 = true;
                int s0 = load_vreg(t, fn, callee_cnt, in->src0, G_RAX);
                int yd = vec_dst(fn, in->dst);
                if (in->src1 < 0) {
                    evex3(t, yd >> 3, 0, s0 >> 3, 1, 0, 0, 1, 2);
                    eb(t, 0x6F);
                    emodrm_base_disp(t, yd, s0, (int32_t)in->imm);
                } else {
                    int s1 = load_vreg(t, fn, callee_cnt, in->src1, G_RCX);
                    evex3(t, yd >> 3, s1 >> 3, s0 >> 3, 1, 0, 0, 1, 2);
                    eb(t, 0x6F);
                    emodrm_sib_disp(t, yd, s0, s1, 3, (int32_t)in->imm);
                }
                store_vec(t, fn, callee_cnt, in->dst, yd);
                break;
            }

            case P0_VI64_STORE_IDX: {
                used_avx2 = true;
                int s0 = load_vreg(t, fn, callee_cnt, in->src0, G_RAX);
                int ys = load_vec(t, fn, callee_cnt, in->src2, VEC_SRC2);
                if (in->src1 < 0) {
                    evex3(t, ys >> 3, 0, s0 >> 3, 1, 0, 0, 1, 2);
                    eb(t, 0x7F);
                    emodrm_base_disp(t, ys, s0, (int32_t)in->imm);
                } else {
                    int s1 = load_vreg(t, fn, callee_cnt, in->src1, G_RCX);
                    evex3(t, ys >> 3, s1 >> 3, s0 >> 3, 1, 0, 0, 1, 2);
                    eb(t, 0x7F);
                    emodrm_sib_disp(t, ys, s0, s1, 3, (int32_t)in->imm);
                }
                break;
            }

            case P0_VI64_SPLAT: {
                used_avx2 = true;
                int s0 = load_vreg(t, fn, callee_cnt, in->src0, G_RAX);
                int yd = vec_dst(fn, in->dst);
                /* vmovq xmm0, s0; vpbroadcastq yd, xmm0 */
                evex3(t, 0, 0, s0 >> 3, 1, 1, 0, 0, 1);
                eb(t, 0x6E); eb(t, (uint8_t)(0xC0 | (s0 & 7)));
                evex3(t, yd >> 3, 0, 0, 2, 0, 0, 1, 1);
                eb(t, 0x59); eb(t, (uint8_t)(0xC0 | ((yd & 7) << 3)));
                store_vec(t, fn, callee_cnt, in->dst, yd);
                break;
            }

            case P0_VI64_BROADCAST_IDX: {
                used_avx2 = true;
                int s0 = load_vreg(t, fn, callee_cnt, in->src0, G_RAX);
                int yd = vec_dst(fn, in->dst);
                if (in->src1 < 0) {
                    evex3(t, yd >> 3, 0, s0 >> 3, 2, 0, 0, 1, 1);
                    eb(t, 0x59);
                    emodrm_base_disp(t, yd, s0, (int32_t)in->imm);
                } else {
                    int s1 = load_vreg(t, fn, callee_cnt, in->src1, G_RCX);
                    evex3(t, yd >> 3, s1 >> 3, s0 >> 3, 2, 0, 0, 1, 1);
                    eb(t, 0x59);
                    emodrm_sib_disp(t, yd, s0, s1, 3, (int32_t)in->imm);
                }
                store_vec(t, fn, callee_cnt, in->dst, yd);
                break;
            }

            case P0_VI64_ADD_MEM: {
                used_avx2 = true;
                int s0 = load_vreg(t, fn, callee_cnt, in->src0, G_RAX);
                int ys = load_vec(t, fn, callee_cnt, in->src2, VEC_SRC2);
                int yd = vec_dst(fn, in->dst);
                if (in->src1 < 0) {
                    evex3(t, yd >> 3, 0, s0 >> 3, 1, 0, ys, 1, 1);
                    eb(t, 0xD4);
                    emodrm_base_disp(t, yd, s0, (int32_t)in->imm);
                } else {
                    int s1 = load_vreg(t, fn, callee_cnt, in->src1, G_RCX);
                    evex3(t, yd >> 3, s1 >> 3, s0 >> 3, 1, 0, ys, 1, 1);
                    eb(t, 0xD4);
                    emodrm_sib_disp(t, yd, s0, s1, 3, (int32_t)in->imm);
                }
                store_vec(t, fn, callee_cnt, in->dst, yd);
                break;
            }

            case P0_VI64_ADD:
            case P0_VI64_SUB:
            case P0_VI64_AND:
            case P0_VI64_OR:
            case P0_VI64_XOR:
            case P0_VI64_PMULUDQ: {
                used_avx2 = true;
                int y0 = load_vec(t, fn, callee_cnt, in->src0, VEC_SRC0);
                int yd = vec_dst(fn, in->dst);
                uint8_t op = (in->op == P0_VI64_ADD) ? 0xD4 : (in->op == P0_VI64_SUB) ? 0xFB :
                             (in->op == P0_VI64_AND) ? 0xDB : (in->op == P0_VI64_OR) ? 0xEB :
                             (in->op == P0_VI64_PMULUDQ) ? 0xF4 : 0xEF;
                if (!vreg_is_xmm(fn, in->src1) && in->src1 >= 0 && fn->vreg_reg[in->src1] == -2 && fn->vreg_spill[in->src1] > 0) {
                    evex3(t, yd >> 3, 0, 0, 1, 0, y0, 1, 1);
                    eb(t, op);
                    emodrm_base_disp(t, yd, G_RBP, spill_off(callee_cnt, fn->vreg_spill[in->src1]));
                } else {
                    int y1 = load_vec(t, fn, callee_cnt, in->src1, VEC_SRC1);
                    evex3(t, yd >> 3, 0, y1 >> 3, 1, 0, y0, 1, 1);
                    eb(t, op);
                    eb(t, (uint8_t)(0xC0 | ((yd & 7) << 3) | (y1 & 7)));
                }
                store_vec(t, fn, callee_cnt, in->dst, yd);
                break;
            }

            case P0_VI64_LSHR_IMM:
            case P0_VI64_SHL_IMM: {
                used_avx2 = true;
                int y0 = load_vec(t, fn, callee_cnt, in->src0, VEC_SRC0);
                int yd = vec_dst(fn, in->dst);
                uint8_t reg_ext = (in->op == P0_VI64_LSHR_IMM) ? 2 : 6; /* /2 = vpsrlq, /6 = vpsllq */
                evex3(t, 0, 0, y0 >> 3, 1, 0, yd, 1, 1);
                eb(t, 0x73);
                eb(t, (uint8_t)(0xC0 | (reg_ext << 3) | (y0 & 7)));
                eb(t, (uint8_t)(in->imm & 63));
                store_vec(t, fn, callee_cnt, in->dst, yd);
                break;
            }

            case P0_VI64_ROR_IMM: {
                used_avx2 = true;
                int y0 = load_vec(t, fn, callee_cnt, in->src0, VEC_SRC0);
                int yd = vec_dst(fn, in->dst);
                uint8_t sh = (uint8_t)(in->imm & 63);
                if (sh == 32) {
                    /* vpshufd yd, y0, 0xB1 (1-cycle 32-bit swap within each 64-bit lane!) */
                    evex3(t, yd >> 3, 0, y0 >> 3, 1, 0, 0, 1, 1);
                    eb(t, 0x70);
                    eb(t, (uint8_t)(0xC0 | ((yd & 7) << 3) | (y0 & 7)));
                    eb(t, 0xB1);
                } else if (sh == 63) {
                    /* vpsrlq ymm0, y0, 63; vpaddq yd, y0, y0 (runs in parallel on ALU port!); vpor yd, yd, ymm0 */
                    evex3(t, 0, 0, y0 >> 3, 1, 0, 0, 1, 1);
                    eb(t, 0x73); eb(t, (uint8_t)(0xD0 | (y0 & 7))); eb(t, 63);
                    evex3(t, yd >> 3, 0, y0 >> 3, 1, 0, y0, 1, 1);
                    eb(t, 0xD4); eb(t, (uint8_t)(0xC0 | ((yd & 7) << 3) | (y0 & 7)));
                    evex3(t, yd >> 3, 0, 0, 1, 0, yd, 1, 1);
                    eb(t, 0xEB); eb(t, (uint8_t)(0xC0 | ((yd & 7) << 3) | 0));
                } else if (sh > 0) {
                    /* vpsrlq ymm0, y0, sh; vpsllq yd, y0, 64-sh; vpor yd, yd, ymm0 */
                    evex3(t, 0, 0, y0 >> 3, 1, 0, 0, 1, 1);
                    eb(t, 0x73); eb(t, (uint8_t)(0xD0 | (y0 & 7))); eb(t, sh);
                    evex3(t, 0, 0, y0 >> 3, 1, 0, yd, 1, 1);
                    eb(t, 0x73); eb(t, (uint8_t)(0xF0 | (y0 & 7))); eb(t, (uint8_t)(64 - sh));
                    evex3(t, yd >> 3, 0, 0, 1, 0, yd, 1, 1);
                    eb(t, 0xEB); eb(t, (uint8_t)(0xC0 | ((yd & 7) << 3) | 0));
                }
                store_vec(t, fn, callee_cnt, in->dst, yd);
                break;
            }

            case P0_VI64_PSHUFB: {
                used_avx2 = true;
                int y0 = load_vec(t, fn, callee_cnt, in->src0, VEC_SRC0);
                int yd = vec_dst(fn, in->dst);
                /* vpshufb yd, y0, y1/[rbp+off] */
                if (!vreg_is_xmm(fn, in->src1) && in->src1 >= 0 && fn->vreg_reg[in->src1] == -2 && fn->vreg_spill[in->src1] > 0) {
                    evex3(t, yd >> 3, 0, 0, 2, 0, y0, 1, 1);
                    eb(t, 0x00);
                    emodrm_base_disp(t, yd, G_RBP, spill_off(callee_cnt, fn->vreg_spill[in->src1]));
                } else {
                    int y1 = load_vec(t, fn, callee_cnt, in->src1, VEC_SRC1);
                    evex3(t, yd >> 3, 0, y1 >> 3, 2, 0, y0, 1, 1);
                    eb(t, 0x00);
                    eb(t, (uint8_t)(0xC0 | ((yd & 7) << 3) | (y1 & 7)));
                }
                store_vec(t, fn, callee_cnt, in->dst, yd);
                break;
            }

            case P0_VI64_ROR_MASK: {
                used_avx2 = true;
                int yd = vec_dst(fn, in->dst);
                uint64_t lo = (in->imm == 16) ? 0x0100070605040302ULL : 0x0201000706050403ULL;
                uint64_t hi = lo + 0x0808080808080808ULL;
                /* Only RAX is used as scratch: RCX may hold an allocated vreg.
                 * mov rax, lo; vmovq xd, rax; mov rax, hi; vpinsrq xd, xd, rax, 1; vinserti128 yd, yd, xd, 1 */
                emov_ri64(t, G_RAX, lo);
                evex3(t, yd >> 3, 0, 0, 1, 1, 0, 0, 1);
                eb(t, 0x6E); eb(t, (uint8_t)(0xC0 | ((yd & 7) << 3) | G_RAX));
                emov_ri64(t, G_RAX, hi);
                evex3(t, yd >> 3, 0, 0, 3, 1, yd, 0, 1);
                eb(t, 0x22); eb(t, (uint8_t)(0xC0 | ((yd & 7) << 3) | G_RAX)); eb(t, 1);
                evex3(t, yd >> 3, 0, yd >> 3, 3, 0, yd, 1, 1);
                eb(t, 0x38); eb(t, (uint8_t)(0xC0 | ((yd & 7) << 3) | (yd & 7))); eb(t, 1);
                store_vec(t, fn, callee_cnt, in->dst, yd);
                break;
            }

            case P0_VI64_PERMQ: {
                used_avx2 = true;
                int y0 = load_vec(t, fn, callee_cnt, in->src0, VEC_SRC0);
                int yd = vec_dst(fn, in->dst);
                /* vpermq yd, y0, imm8 */
                evex3(t, yd >> 3, 0, y0 >> 3, 3, 1, 0, 1, 1);
                eb(t, 0x00);
                eb(t, (uint8_t)(0xC0 | ((yd & 7) << 3) | (y0 & 7)));
                eb(t, (uint8_t)(in->imm & 0xFF));
                store_vec(t, fn, callee_cnt, in->dst, yd);
                break;
            }

            case P0_VI64_PACK2: {
                used_avx2 = true;
                int s0 = load_vreg(t, fn, callee_cnt, in->src0, G_RAX);
                int s1 = load_vreg(t, fn, callee_cnt, in->src1, G_RCX);
                int yd = vec_dst(fn, in->dst);
                /* vmovq xd, s0; vpinsrq xd, xd, s1, 1 */
                evex3(t, yd >> 3, 0, s0 >> 3, 1, 1, 0, 0, 1);
                eb(t, 0x6E); eb(t, (uint8_t)(0xC0 | ((yd & 7) << 3) | (s0 & 7)));
                evex3(t, yd >> 3, 0, s1 >> 3, 3, 1, yd, 0, 1);
                eb(t, 0x22); eb(t, (uint8_t)(0xC0 | ((yd & 7) << 3) | (s1 & 7))); eb(t, 1);
                store_vec(t, fn, callee_cnt, in->dst, yd);
                break;
            }

            case P0_VI64_PACK2_IDX: {
                used_avx2 = true;
                int s0 = load_vreg(t, fn, callee_cnt, in->src0, G_RAX);
                if (s0 == G_RCX) { emov_rr(t, G_RAX, G_RCX); s0 = G_RAX; }
                int s1 = load_vreg(t, fn, callee_cnt, in->src1, G_RCX);
                int yd = vec_dst(fn, in->dst);
                /* vmovq xd, [s0 + s1*8] */
                evex3(t, yd >> 3, s1 >> 3, s0 >> 3, 1, 0, 0, 0, 2);
                eb(t, 0x7E);
                emodrm_sib_disp(t, yd, s0, s1, 3, (int32_t)in->imm);
                /* vpinsrq xd, xd, [s0 + s2*8], 1 */
                int s2 = load_vreg(t, fn, callee_cnt, in->src2, G_RCX);
                evex3(t, yd >> 3, s2 >> 3, s0 >> 3, 3, 1, yd, 0, 1);
                eb(t, 0x22);
                emodrm_sib_disp(t, yd, s0, s2, 3, (int32_t)in->imm);
                eb(t, 1);
                store_vec(t, fn, callee_cnt, in->dst, yd);
                break;
            }

            case P0_VI64_COMBINE2: {
                used_avx2 = true;
                int y0 = load_vec(t, fn, callee_cnt, in->src0, VEC_SRC0);
                int y1 = load_vec(t, fn, callee_cnt, in->src1, VEC_SRC1);
                int yd = vec_dst(fn, in->dst);
                /* vinserti128 yd, y0, x1, 1 */
                evex3(t, yd >> 3, 0, y1 >> 3, 3, 0, y0, 1, 1);
                eb(t, 0x38);
                eb(t, (uint8_t)(0xC0 | ((yd & 7) << 3) | (y1 & 7)));
                eb(t, 1);
                store_vec(t, fn, callee_cnt, in->dst, yd);
                break;
            }

            case P0_VU32_LOAD: {
                used_avx2 = true;
                int s0 = load_vreg(t, fn, callee_cnt, in->src0, G_RAX);
                int xd = vec_dst(fn, in->dst);
                evex3(t, xd >> 3, 0, s0 >> 3, 1, 0, 0, 0, 2);
                eb(t, 0x6F);
                emodrm_base_disp(t, xd, s0, (int32_t)in->imm);
                store_vec(t, fn, callee_cnt, in->dst, xd);
                break;
            }

            case P0_VU32_STORE: {
                used_avx2 = true;
                int s0 = load_vreg(t, fn, callee_cnt, in->src0, G_RAX);
                int xs = load_vec(t, fn, callee_cnt, in->src2, VEC_SRC2);
                evex3(t, xs >> 3, 0, s0 >> 3, 1, 0, 0, 0, 2);
                eb(t, 0x7F);
                emodrm_base_disp(t, xs, s0, (int32_t)in->imm);
                break;
            }

            case P0_VU32_ADD:
            case P0_VU32_SUB:
            case P0_VU32_XOR:
            case P0_VU32_AND:
            case P0_VU32_OR: {
                used_avx2 = true;
                int x0 = load_vec(t, fn, callee_cnt, in->src0, VEC_SRC0);
                int x1 = load_vec(t, fn, callee_cnt, in->src1, VEC_SRC1);
                int xd = vec_dst(fn, in->dst);
                uint8_t op = (in->op == P0_VU32_ADD) ? 0xFE : (in->op == P0_VU32_SUB) ? 0xFA :
                             (in->op == P0_VU32_AND) ? 0xDB : (in->op == P0_VU32_OR) ? 0xEB : 0xEF;
                evex3(t, xd >> 3, 0, x1 >> 3, 1, 0, x0, 0, 1);
                eb(t, op);
                eb(t, (uint8_t)(0xC0 | ((xd & 7) << 3) | (x1 & 7)));
                store_vec(t, fn, callee_cnt, in->dst, xd);
                break;
            }

            case P0_VU32_ROL_IMM: {
                used_avx2 = true;
                int x0 = load_vec(t, fn, callee_cnt, in->src0, VEC_SRC0);
                int xd = vec_dst(fn, in->dst);
                uint8_t sh = (uint8_t)(in->imm & 31);
                if (sh > 0) {
                    /* vpslld xmm0, x0, sh; vpsrld xd, x0, 32-sh; vpor xd, xd, xmm0 */
                    evex3(t, 0, 0, x0 >> 3, 1, 0, 0, 0, 1);
                    eb(t, 0x72); eb(t, (uint8_t)(0xF0 | (x0 & 7))); eb(t, sh);
                    evex3(t, 0, 0, x0 >> 3, 1, 0, xd, 0, 1);
                    eb(t, 0x72); eb(t, (uint8_t)(0xD0 | (x0 & 7))); eb(t, (uint8_t)(32 - sh));
                    evex3(t, xd >> 3, 0, 0, 1, 0, xd, 0, 1);
                    eb(t, 0xEB); eb(t, (uint8_t)(0xC0 | ((xd & 7) << 3) | 0));
                }
                store_vec(t, fn, callee_cnt, in->dst, xd);
                break;
            }

            case P0_VU32_SHUFD: {
                used_avx2 = true;
                int x0 = load_vec(t, fn, callee_cnt, in->src0, VEC_SRC0);
                int xd = vec_dst(fn, in->dst);
                evex3(t, xd >> 3, 0, x0 >> 3, 1, 0, 0, 0, 1);
                eb(t, 0x70);
                eb(t, (uint8_t)(0xC0 | ((xd & 7) << 3) | (x0 & 7)));
                eb(t, (uint8_t)(in->imm & 0xFF));
                store_vec(t, fn, callee_cnt, in->dst, xd);
                break;
            }

            case P0_VU32_PSHUFB: {
                used_avx2 = true;
                int x0 = load_vec(t, fn, callee_cnt, in->src0, VEC_SRC0);
                int x1 = load_vec(t, fn, callee_cnt, in->src1, VEC_SRC1);
                int xd = vec_dst(fn, in->dst);
                evex3(t, xd >> 3, 0, x1 >> 3, 2, 0, x0, 0, 1);
                eb(t, 0x00);
                eb(t, (uint8_t)(0xC0 | ((xd & 7) << 3) | (x1 & 7)));
                store_vec(t, fn, callee_cnt, in->dst, xd);
                break;
            }

            case P0_VU32_ROL_MASK: {
                used_avx2 = true;
                int xd = vec_dst(fn, in->dst);
                uint64_t lo = (in->imm == 16) ? 0x0504070601000302ULL : 0x0605040702010003ULL;
                uint64_t hi = lo + 0x0808080808080808ULL;
                /* Only RAX is used as scratch: RCX may hold an allocated vreg. */
                emov_ri64(t, G_RAX, lo);
                evex3(t, xd >> 3, 0, 0, 1, 1, 0, 0, 1);
                eb(t, 0x6E); eb(t, (uint8_t)(0xC0 | ((xd & 7) << 3) | G_RAX));
                emov_ri64(t, G_RAX, hi);
                evex3(t, xd >> 3, 0, 0, 3, 1, xd, 0, 1);
                eb(t, 0x22); eb(t, (uint8_t)(0xC0 | ((xd & 7) << 3) | G_RAX)); eb(t, 1);
                store_vec(t, fn, callee_cnt, in->dst, xd);
                break;
            }

            case P0_VI64_MUL: {
                used_avx2 = true;
                int y0 = load_vec(t, fn, callee_cnt, in->src0, VEC_SRC0);
                int y1 = load_vec(t, fn, callee_cnt, in->src1, VEC_SRC1);
                int yd = vec_dst(fn, in->dst);
                /* vpsrlq ymm0, y1, 32; vpmuludq ymm0, y0, ymm0 */
                evex3(t, 0, 0, y1 >> 3, 1, 0, 0, 1, 1); eb(t, 0x73); eb(t, (uint8_t)(0xD0 | (y1 & 7))); eb(t, 32);
                evex3(t, 0, 0, 0, 1, 0, y0, 1, 1); eb(t, 0xF4); eb(t, 0xC0);
                /* vpsrlq ymm1, y0, 32; vpmuludq ymm1, ymm1, y1 */
                evex3(t, 0, 0, y0 >> 3, 1, 0, 1, 1, 1); eb(t, 0x73); eb(t, (uint8_t)(0xD0 | (y0 & 7))); eb(t, 32);
                evex3(t, 0, 0, y1 >> 3, 1, 0, 1, 1, 1); eb(t, 0xF4); eb(t, (uint8_t)(0xC8 | (y1 & 7)));
                /* vpaddq ymm0, ymm0, ymm1; vpsllq ymm0, ymm0, 32 */
                evex3(t, 0, 0, 0, 1, 0, 0, 1, 1); eb(t, 0xD4); eb(t, 0xC1);
                evex3(t, 0, 0, 0, 1, 0, 0, 1, 1); eb(t, 0x73); eb(t, 0xF0); eb(t, 32);
                /* vpmuludq yd, y0, y1; vpaddq yd, yd, ymm0 */
                evex3(t, yd >> 3, 0, y1 >> 3, 1, 0, y0, 1, 1); eb(t, 0xF4); eb(t, (uint8_t)(0xC0 | ((yd & 7) << 3) | (y1 & 7)));
                evex3(t, yd >> 3, 0, 0, 1, 0, yd, 1, 1); eb(t, 0xD4); eb(t, (uint8_t)(0xC0 | ((yd & 7) << 3) | 0));
                store_vec(t, fn, callee_cnt, in->dst, yd);
                break;
            }

            case P0_VI64_ASHR_IMM: {
                used_avx2 = true;
                int y0 = load_vec(t, fn, callee_cnt, in->src0, VEC_SRC0);
                int yd = vec_dst(fn, in->dst);
                uint8_t sh = (uint8_t)(in->imm & 31);
                /* vpsrad ymm0, y0, sh; vpsrlq yd, y0, sh; vpblendd yd, yd, ymm0, 0xAA */
                evex3(t, 0, 0, y0 >> 3, 1, 0, 0, 1, 1); eb(t, 0x72); eb(t, (uint8_t)(0xE0 | (y0 & 7))); eb(t, sh);
                evex3(t, 0, 0, y0 >> 3, 1, 0, yd, 1, 1); eb(t, 0x73); eb(t, (uint8_t)(0xD0 | (y0 & 7))); eb(t, sh);
                evex3(t, yd >> 3, 0, 0, 3, 0, yd, 1, 1); eb(t, 0x02); eb(t, (uint8_t)(0xC0 | ((yd & 7) << 3) | 0)); eb(t, 0xAA);
                store_vec(t, fn, callee_cnt, in->dst, yd);
                break;
            }

            case P0_VI64_CMPGT: {
                used_avx2 = true;
                int y0 = load_vec(t, fn, callee_cnt, in->src0, VEC_SRC0);
                int y1 = load_vec(t, fn, callee_cnt, in->src1, VEC_SRC1);
                int yd = vec_dst(fn, in->dst);
                evex3(t, yd >> 3, 0, y1 >> 3, 2, 0, y0, 1, 1);
                eb(t, 0x37);
                eb(t, (uint8_t)(0xC0 | ((yd & 7) << 3) | (y1 & 7)));
                store_vec(t, fn, callee_cnt, in->dst, yd);
                break;
            }

            case P0_VI64_BLENDV: {
                used_avx2 = true;
                int ym = load_vec(t, fn, callee_cnt, in->src0, VEC_SRC0);
                int y1 = load_vec(t, fn, callee_cnt, in->src1, VEC_SRC1);
                int y2 = load_vec(t, fn, callee_cnt, in->src2, VEC_SRC2);
                int yd = vec_dst(fn, in->dst);
                /* vpblendvb yd, y2, y1, ym */
                evex3(t, yd >> 3, 0, y1 >> 3, 3, 0, y2, 1, 1);
                eb(t, 0x4C);
                eb(t, (uint8_t)(0xC0 | ((yd & 7) << 3) | (y1 & 7)));
                eb(t, (uint8_t)(ym << 4));
                store_vec(t, fn, callee_cnt, in->dst, yd);
                break;
            }

            case P0_UMULH64:
            case P0_SMULH64: {
                if (in->op == P0_UMULH64) {
                    int ni = i + 1;
                    while (ni < fn->inst_count && fn->insts[ni].dead) ni++;
                    if (ni < fn->inst_count && fn->insts[ni].op == P0_MUL &&
                        ((fn->insts[ni].src0 == in->src0 && fn->insts[ni].src1 == in->src1) ||
                         (fn->insts[ni].src0 == in->src1 && fn->insts[ni].src1 == in->src0)) &&
                        in->dst != in->src0 && in->dst != in->src1) {
                        const P0Inst *nx = &fn->insts[ni];
                        int s0 = load_vreg(t, fn, callee_cnt, in->src0, G_RDX);
                        int s1 = load_vreg(t, fn, callee_cnt, in->src1, G_RCX);
                        if (s1 == G_RDX) { emov_rr(t, G_RCX, G_RDX); s1 = G_RCX; }
                        if (s0 != G_RDX) emov_rr(t, G_RDX, s0);
                        eb(t, 0xC4);
                        eb(t, (s1 >= 8) ? 0xC2 : 0xE2);
                        eb(t, 0xFB);
                        eb(t, 0xF6);
                        eb(t, (uint8_t)(0xC8 | (s1 & 7)));
                        rax_vreg = -1;
                        store_vreg(t, fn, callee_cnt, in->dst, G_RCX);
                        store_vreg(t, fn, callee_cnt, nx->dst, G_RAX);
                        i = ni;
                        break;
                    }
                }
                int s0 = load_vreg(t, fn, callee_cnt, in->src0, G_RAX);
                int s1 = load_vreg(t, fn, callee_cnt, in->src1, G_RCX);
                if (s1 == G_RAX) { emov_rr(t, G_RCX, G_RAX); s1 = G_RCX; }
                if (s0 != G_RAX) emov_rr(t, G_RAX, s0);
                /* mul / imul s1 (RDX:RAX = RAX * s1) */
                erex(t, 1, 0, 0, s1 >> 3);
                eb(t, 0xF7);
                eb(t, (uint8_t)(((in->op == P0_UMULH64) ? 0xE0 : 0xE8) | (s1 & 7)));
                rax_vreg = -1;
                store_vreg(t, fn, callee_cnt, in->dst, G_RDX);
                break;
            }

            case P0_UDIV:
            case P0_UREM: {
                int s0 = load_vreg(t, fn, callee_cnt, in->src0, G_RAX);
                int s1 = load_vreg(t, fn, callee_cnt, in->src1, G_RCX);
                if (s1 == G_RAX) { emov_rr(t, G_RCX, G_RAX); s1 = G_RCX; }
                if (s0 != G_RAX) emov_rr(t, G_RAX, s0);
                /* xor edx, edx; div s1 */
                eb(t, 0x31); eb(t, 0xD2);
                erex(t, 1, 0, 0, s1 >> 3);
                eb(t, 0xF7);
                eb(t, (uint8_t)(0xF0 | (s1 & 7)));
                rax_vreg = -1;
                store_vreg(t, fn, callee_cnt, in->dst, (in->op == P0_UDIV) ? G_RAX : G_RDX);
                break;
            }

            case P0_VF32_MIN:
            case P0_VF32_MAX:
            case P0_VF32_CMP: {
                used_avx2 = true;
                int y0 = load_vec(t, fn, callee_cnt, in->src0, VEC_SRC0);
                int y1 = load_vec(t, fn, callee_cnt, in->src1, VEC_SRC1);
                int yd = vec_dst(fn, in->dst);
                uint8_t fop = (in->op == P0_VF32_MIN) ? 0x5D : (in->op == P0_VF32_MAX) ? 0x5F : 0xC2;
                evex3(t, yd >> 3, 0, y1 >> 3, 1, 0, y0, 1, 0);
                eb(t, fop);
                eb(t, (uint8_t)(0xC0 | ((yd & 7) << 3) | (y1 & 7)));
                if (in->op == P0_VF32_CMP) eb(t, (uint8_t)in->aux);
                store_vec(t, fn, callee_cnt, in->dst, yd);
                break;
            }

            case P0_VF32_SQRT: {
                used_avx2 = true;
                int y0 = load_vec(t, fn, callee_cnt, in->src0, VEC_SRC0);
                int yd = vec_dst(fn, in->dst);
                evex3(t, yd >> 3, 0, y0 >> 3, 1, 0, 0, 1, 0);
                eb(t, 0x51);
                eb(t, (uint8_t)(0xC0 | ((yd & 7) << 3) | (y0 & 7)));
                store_vec(t, fn, callee_cnt, in->dst, yd);
                break;
            }

            case P0_VF32_BLENDV: {
                used_avx2 = true;
                int y0 = load_vec(t, fn, callee_cnt, in->src0, VEC_SRC0);
                int y1 = load_vec(t, fn, callee_cnt, in->src1, VEC_SRC1);
                int y2 = load_vec(t, fn, callee_cnt, in->src2, VEC_SRC2);
                int yd = vec_dst(fn, in->dst);
                /* vblendvps yd, y0, y1, y2 */
                evex3(t, yd >> 3, 0, y1 >> 3, 3, 0, y0, 1, 1);
                eb(t, 0x4A);
                eb(t, (uint8_t)(0xC0 | ((yd & 7) << 3) | (y1 & 7)));
                eb(t, (uint8_t)(y2 << 4));
                store_vec(t, fn, callee_cnt, in->dst, yd);
                break;
            }

            case P0_VF32_HSUM: {
                used_avx2 = true;
                int y0 = load_vec(t, fn, callee_cnt, in->src0, VEC_SRC0);
                /* vextractf128 xmm1, y0, 1 */
                evex3(t, y0 >> 3, 0, 0, 3, 0, 0, 1, 1);
                eb(t, 0x19);
                eb(t, (uint8_t)(0xC0 | ((y0 & 7) << 3) | 1));
                eb(t, 1);
                /* vaddps xmm0, y0_lo, xmm1 */
                evex3(t, 0, 0, 0, 1, 0, y0, 0, 0);
                eb(t, 0x58);
                eb(t, 0xC1);
                /* vmovshdup xmm1, xmm0 */
                evex3(t, 0, 0, 0, 1, 0, 0, 0, 2);
                eb(t, 0x16);
                eb(t, 0xC8);
                /* vaddps xmm0, xmm0, xmm1 */
                evex3(t, 0, 0, 0, 1, 0, 0, 0, 0);
                eb(t, 0x58);
                eb(t, 0xC1);
                /* vmovhlps xmm1, xmm1, xmm0 */
                evex3(t, 0, 0, 0, 1, 0, 1, 0, 0);
                eb(t, 0x12);
                eb(t, 0xC8);
                /* vaddss xmm0, xmm0, xmm1 */
                evex3(t, 0, 0, 0, 1, 0, 0, 0, 2);
                eb(t, 0x58);
                eb(t, 0xC1);
                store_f32_xmm(t, fn, callee_cnt, in->dst, 0);
                break;
            }

            case P0_VAES_ENC:
            case P0_VAES_ENCLAST:
            case P0_VAES_DEC:
            case P0_VAES_DECLAST:
            case P0_VPCLMUL: {
                int x0 = load_vec(t, fn, callee_cnt, in->src0, VEC_SRC0);
                int x1 = load_vec(t, fn, callee_cnt, in->src1, VEC_SRC1);
                int xd = vec_dst(fn, in->dst);
                if (in->op == P0_VPCLMUL) {
                    evex3(t, xd >> 3, 0, x1 >> 3, 3, 0, x0, 0, 1);
                    eb(t, 0x44);
                    eb(t, (uint8_t)(0xC0 | ((xd & 7) << 3) | (x1 & 7)));
                    eb(t, (uint8_t)in->imm);
                } else {
                    uint8_t aop = (in->op == P0_VAES_ENC)     ? 0xDC :
                                  (in->op == P0_VAES_ENCLAST) ? 0xDD :
                                  (in->op == P0_VAES_DEC)     ? 0xDE : 0xDF;
                    evex3(t, xd >> 3, 0, x1 >> 3, 2, 0, x0, 0, 1);
                    eb(t, aop);
                    eb(t, (uint8_t)(0xC0 | ((xd & 7) << 3) | (x1 & 7)));
                }
                store_vec(t, fn, callee_cnt, in->dst, xd);
                break;
            }

            case P0_VI32_ALU: {
                used_avx2 = true;
                int y0 = load_vec(t, fn, callee_cnt, in->src0, VEC_SRC0);
                int yd = vec_dst(fn, in->dst);
                static const uint8_t MAP[12] = { 1, 1, 2, 1, 1, 2, 2, 1, 1, 1, 1, 1 };
                static const uint8_t OPC[12] = {
                    0xFE, 0xFA, 0x40, 0x66, 0x76, 0x39, 0x3D,
                    0xFC, 0xF8, 0xDA, 0xDE, 0xE0
                };
                int k = (in->aux >= 0 && in->aux < 12) ? in->aux : 0;
                if (!vreg_is_xmm(fn, in->src1) && in->src1 >= 0 && fn->vreg_reg[in->src1] == -2 && fn->vreg_spill[in->src1] > 0) {
                    evex3(t, yd >> 3, 0, 0, MAP[k], 0, y0, 1, 1);
                    eb(t, OPC[k]);
                    emodrm_base_disp(t, yd, G_RBP, spill_off(callee_cnt, fn->vreg_spill[in->src1]));
                } else {
                    int y1 = load_vec(t, fn, callee_cnt, in->src1, VEC_SRC1);
                    evex3(t, yd >> 3, 0, y1 >> 3, MAP[k], 0, y0, 1, 1);
                    eb(t, OPC[k]);
                    eb(t, (uint8_t)(0xC0 | ((yd & 7) << 3) | (y1 & 7)));
                }
                store_vec(t, fn, callee_cnt, in->dst, yd);
                break;
            }

            case P0_VI32_SPLAT: {
                used_avx2 = true;
                int s0 = load_vreg(t, fn, callee_cnt, in->src0, G_RAX);
                int yd = vec_dst(fn, in->dst);
                evex3(t, yd >> 3, 0, s0 >> 3, 1, 0, 0, 0, 1);
                eb(t, 0x6E); eb(t, (uint8_t)(0xC0 | ((yd & 7) << 3) | (s0 & 7)));
                evex3(t, yd >> 3, 0, yd >> 3, 2, 0, 0, 1, 1);
                eb(t, 0x58); eb(t, (uint8_t)(0xC0 | ((yd & 7) << 3) | (yd & 7)));
                store_vec(t, fn, callee_cnt, in->dst, yd);
                break;
            }

            case P0_VI32_SHIFT_IMM: {
                used_avx2 = true;
                int y0 = load_vec(t, fn, callee_cnt, in->src0, VEC_SRC0);
                int yd = vec_dst(fn, in->dst);
                uint8_t ext = (in->aux == 0) ? 0xF0 : (in->aux == 1) ? 0xD0 : 0xE0;
                evex3(t, 0, 0, y0 >> 3, 1, 0, yd, 1, 1);
                eb(t, 0x72);
                eb(t, (uint8_t)(ext | (y0 & 7)));
                eb(t, (uint8_t)(in->imm & 31));
                store_vec(t, fn, callee_cnt, in->dst, yd);
                break;
            }

            case P0_VF64_ALU: {
                used_avx2 = true;
                int y0 = load_vec(t, fn, callee_cnt, in->src0, VEC_SRC0);
                int y1 = load_vec(t, fn, callee_cnt, in->src1, VEC_SRC1);
                int yd = vec_dst(fn, in->dst);
                static const uint8_t OPC[6] = { 0x58, 0x5C, 0x59, 0x5E, 0x5D, 0x5F };
                int k = (in->aux >= 0 && in->aux < 6) ? in->aux : 0;
                evex3(t, yd >> 3, 0, y1 >> 3, 1, 0, y0, 1, 1);
                eb(t, OPC[k]);
                eb(t, (uint8_t)(0xC0 | ((yd & 7) << 3) | (y1 & 7)));
                store_vec(t, fn, callee_cnt, in->dst, yd);
                break;
            }

            case P0_VF64_SPLAT: {
                used_avx2 = true;
                int s0 = load_vreg(t, fn, callee_cnt, in->src0, G_RAX);
                int yd = vec_dst(fn, in->dst);
                evex3(t, yd >> 3, 0, s0 >> 3, 1, 1, 0, 0, 1);
                eb(t, 0x6E); eb(t, (uint8_t)(0xC0 | ((yd & 7) << 3) | (s0 & 7)));
                evex3(t, yd >> 3, 0, yd >> 3, 2, 0, 0, 1, 1);
                eb(t, 0x19); eb(t, (uint8_t)(0xC0 | ((yd & 7) << 3) | (yd & 7)));
                store_vec(t, fn, callee_cnt, in->dst, yd);
                break;
            }

            case P0_VF64_FMADD: {
                used_avx2 = true;
                int y0 = load_vec(t, fn, callee_cnt, in->src0, VEC_SRC0);
                int y1 = load_vec(t, fn, callee_cnt, in->src1, VEC_SRC1);
                int y2 = load_vec(t, fn, callee_cnt, in->src2, VEC_SRC2);
                int yd = vec_dst(fn, in->dst);
                if (yd == y1 || yd == y2) yd = 0;
                if (yd != y0) {
                    evex3(t, yd >> 3, 0, y0 >> 3, 1, 0, 0, 1, 1);
                    eb(t, 0x28); eb(t, (uint8_t)(0xC0 | ((yd & 7) << 3) | (y0 & 7)));
                }
                evex3(t, yd >> 3, 0, y2 >> 3, 2, 1, y1, 1, 1);
                eb(t, 0xB8); eb(t, (uint8_t)(0xC0 | ((yd & 7) << 3) | (y2 & 7)));
                store_vec(t, fn, callee_cnt, in->dst, yd);
                break;
            }

            case P0_VF64_SQRT: {
                used_avx2 = true;
                int y0 = load_vec(t, fn, callee_cnt, in->src0, VEC_SRC0);
                int yd = vec_dst(fn, in->dst);
                evex3(t, yd >> 3, 0, y0 >> 3, 1, 0, 0, 1, 1);
                eb(t, 0x51); eb(t, (uint8_t)(0xC0 | ((yd & 7) << 3) | (y0 & 7)));
                store_vec(t, fn, callee_cnt, in->dst, yd);
                break;
            }

            case P0_VCVT_UNARY: {
                int y0 = load_vec(t, fn, callee_cnt, in->src0, VEC_SRC0);
                int yd = vec_dst(fn, in->dst);
                if (in->aux == 0) {
                    used_avx2 = true;
                    evex3(t, yd >> 3, 0, y0 >> 3, 1, 0, 0, 1, 0);
                    eb(t, 0x5B);
                } else if (in->aux == 1) {
                    used_avx2 = true;
                    evex3(t, yd >> 3, 0, y0 >> 3, 1, 0, 0, 1, 2);
                    eb(t, 0x5B);
                } else if (in->aux == 2) {
                    used_avx2 = true;
                    evex3(t, yd >> 3, 0, y0 >> 3, 2, 0, 0, 1, 1);
                    eb(t, 0x30);
                } else {
                    evex3(t, yd >> 3, 0, y0 >> 3, 2, 0, 0, 0, 1);
                    eb(t, 0xDB);
                }
                eb(t, (uint8_t)(0xC0 | ((yd & 7) << 3) | (y0 & 7)));
                store_vec(t, fn, callee_cnt, in->dst, yd);
                break;
            }

            case P0_VSHA256: {
                int y0 = load_vec(t, fn, callee_cnt, in->src0, VEC_SRC0);
                int y1 = load_vec(t, fn, callee_cnt, in->src1, VEC_SRC1);
                int yd = vec_dst(fn, in->dst);
                if (in->aux == 2) {
                    int y2 = load_vec(t, fn, callee_cnt, in->src2, VEC_SRC2);
                    evex3(t, 0, 0, y2 >> 3, 1, 0, 0, 0, 1);
                    eb(t, 0x6F); eb(t, (uint8_t)(0xC0 | (y2 & 7)));
                }
                if (yd == y1) yd = 1;
                if (yd != y0) {
                    evex3(t, yd >> 3, 0, y0 >> 3, 1, 0, 0, 0, 1);
                    eb(t, 0x6F); eb(t, (uint8_t)(0xC0 | ((yd & 7) << 3) | (y0 & 7)));
                }
                uint8_t sop = (in->aux == 0) ? 0xCC : (in->aux == 1) ? 0xCD : 0xCB;
                erex(t, 0, yd >> 3, 0, y1 >> 3);
                eb(t, 0x0F); eb(t, 0x38); eb(t, sop);
                eb(t, (uint8_t)(0xC0 | ((yd & 7) << 3) | (y1 & 7)));
                store_vec(t, fn, callee_cnt, in->dst, yd);
                break;
            }

            case P0_VF32_MOVEMASK: {
                used_avx2 = true;
                int y0 = load_vec(t, fn, callee_cnt, in->src0, VEC_SRC0);
                int d = dst_reg(fn, in->dst, G_RAX);
                if (d == G_RAX) rax_vreg = -1;
                evex3(t, d >> 3, 0, y0 >> 3, 1, 0, 0, 1, 0);
                eb(t, 0x50);
                eb(t, (uint8_t)(0xC0 | ((d & 7) << 3) | (y0 & 7)));
                store_vreg_cached(t, fn, callee_cnt, in->dst, d, &rax_vreg);
                break;
            }

            case P0_SIMD_COPY: {
                int L = (in->aux == 32) ? 1 : 0;
                if (L) used_avx2 = true;
                int s0 = load_vreg(t, fn, callee_cnt, in->src0, G_RAX);
                int s1 = load_vreg(t, fn, callee_cnt, in->src1, G_RCX);
                /* vmovdqu xmm0/ymm0, [s1]; vmovdqu [s0], xmm0/ymm0 */
                evex3(t, 0, 0, s1 >> 3, 1, 0, 0, L, 2);
                eb(t, 0x6F);
                emodrm_base_disp(t, 0, s1, 0);
                evex3(t, 0, 0, s0 >> 3, 1, 0, 0, L, 2);
                eb(t, 0x7F);
                emodrm_base_disp(t, 0, s0, 0);
                break;
            }

            case P0_SIMD_CMPEQ_U8X32: {
                used_avx2 = true;
                int s0 = load_vreg(t, fn, callee_cnt, in->src0, G_RAX);
                int s1 = load_vreg(t, fn, callee_cnt, in->src1, G_RCX);
                int d  = dst_reg(fn, in->dst, G_RAX);
                /* vmovd xmm0, s1d; vpbroadcastb ymm0, xmm0 */
                evex3(t, 0, 0, s1 >> 3, 1, 0, 0, 0, 1);
                eb(t, 0x6E);
                eb(t, (uint8_t)(0xC0 | (s1 & 7)));
                evex3(t, 0, 0, 0, 2, 0, 0, 1, 1);
                eb(t, 0x78);
                eb(t, 0xC0);
                if (in->aux == 1) {
                    /* vmovdqu ymm1, [s0]; vpcmpgtb ymm0, ymm1, ymm0 */
                    evex3(t, 0, 0, s0 >> 3, 1, 0, 0, 1, 2);
                    eb(t, 0x6F);
                    emodrm_base_disp(t, 1, s0, 0);
                    evex3(t, 0, 0, 0, 1, 0, 1, 1, 1);
                    eb(t, 0x64);
                    eb(t, 0xC0);
                } else {
                    /* vpcmpeqb ymm0, ymm0, [s0] */
                    evex3(t, 0, 0, s0 >> 3, 1, 0, 0, 1, 1);
                    eb(t, 0x74);
                    emodrm_base_disp(t, 0, s0, 0);
                }
                /* vpmovmskb d32, ymm0 */
                evex3(t, d >> 3, 0, 0, 1, 0, 0, 1, 1);
                eb(t, 0xD7);
                eb(t, (uint8_t)(0xC0 | ((d & 7) << 3)));
                store_vreg(t, fn, callee_cnt, in->dst, d);
                break;
            }

            case P0_SIMD_CMPEQ_MEM_U8X32: {
                used_avx2 = true;
                int s0 = load_vreg(t, fn, callee_cnt, in->src0, G_RAX);
                int s1 = load_vreg(t, fn, callee_cnt, in->src1, G_RCX);
                int d  = dst_reg(fn, in->dst, G_RAX);
                /* vmovdqu ymm0, [s0]; vpcmpeqb ymm0, ymm0, [s1] */
                evex3(t, 0, 0, s0 >> 3, 1, 0, 0, 1, 2);
                eb(t, 0x6F);
                emodrm_base_disp(t, 0, s0, 0);
                evex3(t, 0, 0, s1 >> 3, 1, 0, 0, 1, 1);
                eb(t, 0x74);
                emodrm_base_disp(t, 0, s1, 0);
                /* vpmovmskb d32, ymm0 */
                evex3(t, d >> 3, 0, 0, 1, 0, 0, 1, 1);
                eb(t, 0xD7);
                eb(t, (uint8_t)(0xC0 | ((d & 7) << 3)));
                if (in->aux == 1) {
                    /* not d32 (32-bit NOT zero-extends inverted 32-bit mask to 64-bit d) */
                    if (d >= 8) erex(t, 0, 0, 0, 1);
                    eb(t, 0xF7);
                    eb(t, (uint8_t)(0xD0 | (d & 7)));
                }
                store_vreg(t, fn, callee_cnt, in->dst, d);
                break;
            }

            case P0_LOAD8:
            case P0_LOAD16:
            case P0_LOAD32:
            case P0_LOAD64: {
                int s0 = load_vreg_cached(t, fn, callee_cnt, in->src0, G_RAX, &rax_vreg);
                if (in->op == P0_LOAD32 && !in->aux && vreg_is_xmm(fn, in->dst)) {
                    int xd = vreg_xmm(fn, in->dst);
                    /* vmovss xd, [s0 + disp] */
                    evex3(t, xd >> 3, 0, s0 >> 3, 1, 0, 0, 0, 2);
                    eb(t, 0x10);
                    emodrm_base_disp(t, xd, s0, (int32_t)in->imm);
                    break;
                }
                int d = dst_reg(fn, in->dst, G_RAX);
                if (in->op == P0_LOAD8) {
                    erex(t, 1, d >> 3, 0, s0 >> 3); eb(t, 0x0F); eb(t, in->aux ? 0xBE : 0xB6);
                } else if (in->op == P0_LOAD16) {
                    erex(t, 1, d >> 3, 0, s0 >> 3); eb(t, 0x0F); eb(t, in->aux ? 0xBF : 0xB7);
                } else if (in->op == P0_LOAD32) {
                    if (in->aux) { erex(t, 1, d >> 3, 0, s0 >> 3); eb(t, 0x63); }
                    else         { erex(t, 0, d >> 3, 0, s0 >> 3); eb(t, 0x8B); }
                } else {
                    erex(t, 1, d >> 3, 0, s0 >> 3); eb(t, 0x8B);
                }
                emodrm_base_disp(t, d, s0, (int32_t)in->imm);
                store_vreg_cached(t, fn, callee_cnt, in->dst, d, &rax_vreg);
                break;
            }

            case P0_LOAD_IDX: {
                int s0 = load_vreg_cached(t, fn, callee_cnt, in->src0, G_RAX, &rax_vreg);
                int s1 = load_vreg(t, fn, callee_cnt, in->src1, G_RCX);
                bool byte_scale = (in->aux >= 256);
                int raw_aux = byte_scale ? (in->aux & 0xFF) : in->aux;
                bool is_signed = (raw_aux < 0);
                int esz = is_signed ? -raw_aux : raw_aux;
                int sc = byte_scale ? 0 : ((esz == 1) ? 0 : (esz == 2) ? 1 : (esz == 4) ? 2 : 3);
                if (esz == 4 && !is_signed && vreg_is_xmm(fn, in->dst)) {
                    int xd = vreg_xmm(fn, in->dst);
                    evex3(t, xd >> 3, s1 >> 3, s0 >> 3, 1, 0, 0, 0, 2); eb(t, 0x10);
                    emodrm_sib_disp(t, xd, s0, s1, sc, (int32_t)in->imm);
                    break;
                }
                int d = dst_reg(fn, in->dst, G_RAX);
                if (esz == 1) { erex(t, 1, d >> 3, s1 >> 3, s0 >> 3); eb(t, 0x0F); eb(t, is_signed ? 0xBE : 0xB6); }
                else if (esz == 2) { erex(t, 1, d >> 3, s1 >> 3, s0 >> 3); eb(t, 0x0F); eb(t, is_signed ? 0xBF : 0xB7); }
                else if (esz == 4) {
                    if (is_signed) { erex(t, 1, d >> 3, s1 >> 3, s0 >> 3); eb(t, 0x63); }
                    else           { erex(t, 0, d >> 3, s1 >> 3, s0 >> 3); eb(t, 0x8B); }
                } else { erex(t, 1, d >> 3, s1 >> 3, s0 >> 3); eb(t, 0x8B); }
                emodrm_sib_disp(t, d, s0, s1, sc, (int32_t)in->imm);
                store_vreg_cached(t, fn, callee_cnt, in->dst, d, &rax_vreg);
                break;
            }

            case P0_STORE8:
            case P0_STORE16:
            case P0_STORE32:
            case P0_STORE64: {
                int s0 = load_vreg_cached(t, fn, callee_cnt, in->src0, G_RAX, &rax_vreg);
                if (in->op == P0_STORE32 && vreg_is_xmm(fn, in->src1)) {
                    int xs = vreg_xmm(fn, in->src1);
                    /* vmovss [s0 + disp], xs */
                    evex3(t, xs >> 3, 0, s0 >> 3, 1, 0, 0, 0, 2);
                    eb(t, 0x11);
                    emodrm_base_disp(t, xs, s0, (int32_t)in->imm);
                    break;
                }
                int s1 = load_vreg(t, fn, callee_cnt, in->src1, G_RCX);
                if (in->op == P0_STORE8) {
                    if (s1 >= 4 || s0 >= 8) erex_force(t, 0, s1 >> 3, 0, s0 >> 3);
                    eb(t, 0x88);
                } else if (in->op == P0_STORE16) {
                    eb(t, 0x66);
                    erex(t, 0, s1 >> 3, 0, s0 >> 3);
                    eb(t, 0x89);
                } else if (in->op == P0_STORE32) {
                    erex(t, 0, s1 >> 3, 0, s0 >> 3);
                    eb(t, 0x89);
                } else {
                    erex(t, 1, s1 >> 3, 0, s0 >> 3);
                    eb(t, 0x89);
                }
                emodrm_base_disp(t, s1, s0, (int32_t)in->imm);
                break;
            }

            case P0_STORE_IDX: {
                int s0 = load_vreg_cached(t, fn, callee_cnt, in->src0, G_RAX, &rax_vreg);
                int s1 = load_vreg(t, fn, callee_cnt, in->src1, G_RCX);
                if (s0 == G_RAX) rax_vreg = -1;
                bool byte_scale = (in->aux >= 256);
                int esz = byte_scale ? (in->aux & 0xFF) : in->aux;
                int sc = byte_scale ? 0 : ((esz == 1) ? 0 : (esz == 2) ? 1 : (esz == 4) ? 2 : 3);
                if (esz == 4 && vreg_is_xmm(fn, in->src2)) {
                    int xs = vreg_xmm(fn, in->src2);
                    evex3(t, xs >> 3, s1 >> 3, s0 >> 3, 1, 0, 0, 0, 2); eb(t, 0x11);
                    emodrm_sib_disp(t, xs, s0, s1, sc, (int32_t)in->imm);
                    break;
                }
                int s2_scratch = (s0 != G_RAX && s1 != G_RAX) ? G_RAX :
                                 (s0 != G_RCX && s1 != G_RCX) ? G_RCX : G_RDX;
                bool saved_rdx = (s2_scratch == G_RDX && fn->vreg_reg[in->src2] < 0);
                if (saved_rdx) eb(t, 0x52); /* push rdx */
                int s2 = load_vreg(t, fn, callee_cnt, in->src2, s2_scratch);
                if (esz == 1) {
                    if (s2 >= 4 || s1 >= 8 || s0 >= 8) erex_force(t, 0, s2 >> 3, s1 >> 3, s0 >> 3);
                    eb(t, 0x88);
                } else if (esz == 2) {
                    eb(t, 0x66);
                    erex(t, 0, s2 >> 3, s1 >> 3, s0 >> 3);
                    eb(t, 0x89);
                } else if (esz == 4) {
                    erex(t, 0, s2 >> 3, s1 >> 3, s0 >> 3);
                    eb(t, 0x89);
                } else {
                    erex(t, 1, s2 >> 3, s1 >> 3, s0 >> 3);
                    eb(t, 0x89);
                }
                emodrm_sib_disp(t, s2, s0, s1, sc, (int32_t)in->imm);
                if (saved_rdx) eb(t, 0x5A); /* pop rdx */
                break;
            }

            case P0_BOUNDS_CHK: {
                int s0 = load_vreg(t, fn, callee_cnt, in->src0, G_RAX);
                emit_alu_imm(t, 7, s0, (int32_t)in->imm);
                eb(t, 0x72); eb(t, 0x02); /* jb +2 (unsigned < len) */
                eb(t, 0x0F); eb(t, 0x0B); /* ud2 */
                break;
            }

            case P0_LEA_SYM: {
                int d = dst_reg(fn, in->dst, G_RAX);
                erex(t, 1, d >> 3, 0, 0);
                eb(t, 0x8D);
                eb(t, (uint8_t)(((d & 7) << 3) | 5));
                t->add_reloc(t->reloc_ctx, *t->text_len, in->aux, R_X86_64_PC32, in->imm - 4);
                e32(t, 0);
                store_vreg(t, fn, callee_cnt, in->dst, d);
                break;
            }

            case P0_LEA_GOT: {
                int d = dst_reg(fn, in->dst, G_RAX);
                erex(t, 1, d >> 3, 0, 0);
                eb(t, 0x8B);                                         /* mov d, [rip + sym@GOTPCREL] */
                eb(t, (uint8_t)(((d & 7) << 3) | 5));
                t->add_reloc(t->reloc_ctx, *t->text_len, in->aux, 42 /* R_X86_64_REX_GOTPCRELX */, -4);
                e32(t, 0);
                store_vreg(t, fn, callee_cnt, in->dst, d);
                break;
            }

            case P0_LEA_TLS: {
                int d = dst_reg(fn, in->dst, G_RAX);
                erex(t, 1, d >> 3, 0, 0);
                eb(t, 0x8B);                                         /* mov d, [rip + sym@GOTTPOFF] */
                eb(t, (uint8_t)(((d & 7) << 3) | 5));
                t->add_reloc(t->reloc_ctx, *t->text_len, in->aux, 22 /* R_X86_64_GOTTPOFF */, -4);
                e32(t, 0);
                eb(t, 0x64);                                         /* add d, fs:[0] */
                erex(t, 1, d >> 3, 0, 0);
                eb(t, 0x03);
                eb(t, (uint8_t)(((d & 7) << 3) | 4));
                eb(t, 0x25);
                e32(t, 0);
                store_vreg(t, fn, callee_cnt, in->dst, d);
                break;
            }

            case P0_LEA_FRAME: {
                int d = dst_reg(fn, in->dst, G_RAX);
                if (align32) {
                    int32_t sp_off = fn->stack_buf_bytes - (int32_t)in->imm;
                    erex(t, 1, d >> 3, 0, 0);
                    eb(t, 0x8D);
                    emodrm_base_disp(t, d, G_RSP, sp_off);
                } else {
                    int32_t off = -(callee_cnt * 8 + fn->spill_count * 8 + (int32_t)in->imm);
                    erex(t, 1, d >> 3, 0, 0);
                    eb(t, 0x8D);
                    emodrm_base_disp(t, d, G_RBP, off);
                }
                store_vreg(t, fn, callee_cnt, in->dst, d);
                break;
            }

            case P0_CALL: {
                int nargs = (int)in->imm;
                int reg_args = nargs < 6 ? nargs : 6;
                int stk_args = nargs - reg_args;
                int pad = (stk_args & 1) ? 8 : 0;
                if (pad) { eb(t, 0x48); eb(t, 0x83); eb(t, 0xEC); eb(t, 0x08); }
                for (int a = nargs - 1; a >= 6; a--) {
                    int r = load_vreg(t, fn, callee_cnt, in->call_args[a], G_RAX);
                    if (r >= 8) eb(t, 0x41);
                    eb(t, (uint8_t)(0x50 + (r & 7)));
                }
                /* Move register args cleanly (push then pop only if any arg lives in an ABI reg) */
                bool simple = true;
                for (int a = 0; a < reg_args; a++) {
                    int ar = fn->vreg_reg[in->call_args[a]];
                    if (ar >= 0 && !is_callee_saved(ar)) { simple = false; break; }
                }
                if (simple) {
                    for (int a = 0; a < reg_args; a++) {
                        int r = load_vreg(t, fn, callee_cnt, in->call_args[a], SYSV_ARGS[a]);
                        emov_rr(t, SYSV_ARGS[a], r);
                    }
                } else if (!emit_call_arg_moves(t, fn, callee_cnt, in, reg_args)) {
                    for (int a = 0; a < reg_args; a++) {
                        int r = load_vreg(t, fn, callee_cnt, in->call_args[a], G_RAX);
                        if (r >= 8) eb(t, 0x41);
                        eb(t, (uint8_t)(0x50 + (r & 7)));
                    }
                    for (int a = reg_args - 1; a >= 0; a--) {
                        int dst = SYSV_ARGS[a];
                        if (dst >= 8) eb(t, 0x41);
                        eb(t, (uint8_t)(0x58 + (dst & 7)));
                    }
                }
                P0Intrin intrin = p0_intrinsic_of(in->aux);
                if (intrin != P0_INTRIN_NONE) {
                    /* inline expansion: arguments are in rdi, rsi, rdx; result in rax */
                    switch (intrin) {
                    case P0_INTRIN_XADD64: case P0_INTRIN_XCHG64:
                        eb(t, 0x48); eb(t, 0x89); eb(t, 0xF0);               /* mov rax, rsi */
                        if (intrin == P0_INTRIN_XADD64) { eb(t, 0xF0); eb(t, 0x48); eb(t, 0x0F); eb(t, 0xC1); eb(t, 0x07); } /* lock xadd [rdi], rax */
                        else { eb(t, 0x48); eb(t, 0x87); eb(t, 0x07); }       /* xchg [rdi], rax */
                        break;
                    case P0_INTRIN_XADD32: case P0_INTRIN_XCHG32:
                        eb(t, 0x89); eb(t, 0xF0);                            /* mov eax, esi */
                        if (intrin == P0_INTRIN_XADD32) { eb(t, 0xF0); eb(t, 0x0F); eb(t, 0xC1); eb(t, 0x07); } /* lock xadd [rdi], eax */
                        else { eb(t, 0x87); eb(t, 0x07); }                    /* xchg [rdi], eax */
                        break;
                    case P0_INTRIN_CAS64:
                        eb(t, 0x48); eb(t, 0x89); eb(t, 0xF0);               /* mov rax, rsi (expected) */
                        eb(t, 0xF0); eb(t, 0x48); eb(t, 0x0F); eb(t, 0xB1); eb(t, 0x17); /* lock cmpxchg [rdi], rdx */
                        break;
                    case P0_INTRIN_CAS32:
                        eb(t, 0x89); eb(t, 0xF0);                            /* mov eax, esi */
                        eb(t, 0xF0); eb(t, 0x0F); eb(t, 0xB1); eb(t, 0x17);  /* lock cmpxchg [rdi], edx */
                        break;
                    case P0_INTRIN_AND64: case P0_INTRIN_OR64: {
                        eb(t, 0x48); eb(t, 0x8B); eb(t, 0x07);               /* mov rax, [rdi] */
                        size_t loop = *t->text_len;
                        eb(t, 0x48); eb(t, 0x89); eb(t, 0xC2);               /* mov rdx, rax */
                        eb(t, 0x48); eb(t, intrin == P0_INTRIN_OR64 ? 0x09 : 0x21); eb(t, 0xF2); /* or/and rdx, rsi */
                        eb(t, 0xF0); eb(t, 0x48); eb(t, 0x0F); eb(t, 0xB1); eb(t, 0x17); /* lock cmpxchg [rdi], rdx */
                        eb(t, 0x75); eb(t, (uint8_t)(int8_t)((int64_t)loop - (int64_t)(*t->text_len + 1))); /* jne loop */
                        break;
                    }
                    case P0_INTRIN_MFENCE: eb(t, 0x0F); eb(t, 0xAE); eb(t, 0xF0); break;
                    case P0_INTRIN_PAUSE:  eb(t, 0xF3); eb(t, 0x90); break;
                    case P0_INTRIN_PREFETCH: eb(t, 0x0F); eb(t, 0x18); eb(t, 0x0F); break; /* prefetcht0 [rdi] */
                    case P0_INTRIN_UDIV: case P0_INTRIN_UREM:
                        eb(t, 0x48); eb(t, 0x89); eb(t, 0xF8);               /* mov rax, rdi */
                        eb(t, 0x31); eb(t, 0xD2);                            /* xor edx, edx */
                        eb(t, 0x48); eb(t, 0xF7); eb(t, 0xF6);               /* div rsi */
                        if (intrin == P0_INTRIN_UREM) { eb(t, 0x48); eb(t, 0x89); eb(t, 0xD0); } /* mov rax, rdx */
                        break;
                    case P0_INTRIN_PEXT: eb(t, 0xC4); eb(t, 0xE2); eb(t, 0xC2); eb(t, 0xF5); eb(t, 0xC6); break; /* pext rax, rdi, rsi */
                    case P0_INTRIN_BZHI: eb(t, 0xC4); eb(t, 0xE2); eb(t, 0xC8); eb(t, 0xF5); eb(t, 0xC7); break; /* bzhi rax, rdi, rsi */
                    case P0_INTRIN_SYSCALL: {
                        /* operands arrive as nr, a0..a5 in rdi, rsi, rdx, rcx, r8, r9, [rsp]; the
                         * kernel wants rax, rdi, rsi, rdx, r10, r8, r9. Each move reads a register
                         * before it is overwritten. */
                        eb(t, 0x48); eb(t, 0x89); eb(t, 0xF8);                       /* mov rax, rdi */
                        if (nargs > 1) { eb(t, 0x48); eb(t, 0x89); eb(t, 0xF7); }    /* mov rdi, rsi */
                        if (nargs > 2) { eb(t, 0x48); eb(t, 0x89); eb(t, 0xD6); }    /* mov rsi, rdx */
                        if (nargs > 3) { eb(t, 0x48); eb(t, 0x89); eb(t, 0xCA); }    /* mov rdx, rcx */
                        if (nargs > 4) { eb(t, 0x4D); eb(t, 0x89); eb(t, 0xC2); }    /* mov r10, r8 */
                        if (nargs > 5) { eb(t, 0x4D); eb(t, 0x89); eb(t, 0xC8); }    /* mov r8, r9 */
                        if (nargs > 6) { eb(t, 0x4C); eb(t, 0x8B); eb(t, 0x0C); eb(t, 0x24); } /* mov r9, [rsp] */
                        eb(t, 0x0F); eb(t, 0x05);                                    /* syscall */
                        break;
                    }
                    case P0_INTRIN_CALL_PTR: {
                        /* operands arrive as fp, a0..a5 in rdi, rsi, rdx, rcx, r8, r9, [rsp] */
                        eb(t, 0x49); eb(t, 0x89); eb(t, 0xFB);                       /* mov r11, rdi */
                        if (nargs > 1) { eb(t, 0x48); eb(t, 0x89); eb(t, 0xF7); }    /* mov rdi, rsi */
                        if (nargs > 2) { eb(t, 0x48); eb(t, 0x89); eb(t, 0xD6); }    /* mov rsi, rdx */
                        if (nargs > 3) { eb(t, 0x48); eb(t, 0x89); eb(t, 0xCA); }    /* mov rdx, rcx */
                        if (nargs > 4) { eb(t, 0x4C); eb(t, 0x89); eb(t, 0xC1); }    /* mov rcx, r8 */
                        if (nargs > 5) { eb(t, 0x4D); eb(t, 0x89); eb(t, 0xC8); }    /* mov r8, r9 */
                        if (nargs > 6) { eb(t, 0x4C); eb(t, 0x8B); eb(t, 0x0C); eb(t, 0x24); } /* mov r9, [rsp] */
                        eb(t, 0x31); eb(t, 0xC0);                                    /* xor eax, eax (al: callee may be variadic) */
                        eb(t, 0x41); eb(t, 0xFF); eb(t, 0xD3);                       /* call r11 */
                        break;
                    }
                    case P0_INTRIN_COMPILER_FENCE: case P0_INTRIN_NONE: break;
                    }
                    if (stk_args * 8 + pad > 0) {
                        eb(t, 0x48); eb(t, 0x81); eb(t, 0xC4); e32(t, (uint32_t)(stk_args * 8 + pad));
                    }
                    store_vreg(t, fn, callee_cnt, in->dst, G_RAX);
                    break;
                }
                if (!in->call_fixed_args) { eb(t, 0x31); eb(t, 0xC0); } /* xor eax, eax: al = 0 vector args */
                eb(t, 0xE8);
                t->add_reloc(t->reloc_ctx, *t->text_len, in->aux, R_X86_64_PLT32, -4);
                e32(t, 0);
                if (stk_args * 8 + pad > 0) {
                    eb(t, 0x48); eb(t, 0x81); eb(t, 0xC4); e32(t, (uint32_t)(stk_args * 8 + pad));
                }
                store_vreg(t, fn, callee_cnt, in->dst, G_RAX);
                break;
            }

            case P0_BR:
                eb(t, 0xE9);
                patches[patch_cnt].patch_off = *t->text_len;
                patches[patch_cnt].label = in->aux;
                patch_cnt++;
                e32(t, 0);
                break;

            case P0_CBR_CMP:
            case P0_CBR_CMP_IMM: {
                if (in->op == P0_CBR_CMP) {
                    bool same_cmp = (in->src0 >= 0 && in->src1 >= 0 &&
                                     in->src0 == last_cmp_s0 && in->src1 == last_cmp_s1 &&
                                     fn->vreg_reg[in->src0] >= 0 && fn->vreg_reg[in->src1] >= 0);
                    if (!same_cmp) {
                        int s0 = load_vreg_cached(t, fn, callee_cnt, in->src0, G_RAX, &rax_vreg);
                        int s1 = load_vreg(t, fn, callee_cnt, in->src1, G_RCX);
                        erex(t, 1, s1 >> 3, 0, s0 >> 3); eb(t, 0x39);
                        eb(t, (uint8_t)(0xC0 | ((s1 & 7) << 3) | (s0 & 7)));
                        last_cmp_s0 = in->src0; last_cmp_s1 = in->src1;
                    }
                } else {
                    P0CmpOp cc = p0_cbr_cc(in->aux);
                    bool zf_ready = (in->imm == 0 && (cc == P0_CC_EQ || cc == P0_CC_NE) &&
                                     in->src0 >= 0 && in->src0 == last_zf_vreg);
                    if (!zf_ready) {
                        int s0 = load_vreg_cached(t, fn, callee_cnt, in->src0, G_RAX, &rax_vreg);
                        if (in->imm == 0 && (cc == P0_CC_EQ || cc == P0_CC_NE || cc == P0_CC_LT ||
                                             cc == P0_CC_LE || cc == P0_CC_GT || cc == P0_CC_GE)) {
                            erex(t, 1, s0 >> 3, 0, s0 >> 3); eb(t, 0x85);
                            eb(t, (uint8_t)(0xC0 | ((s0 & 7) << 3) | (s0 & 7)));
                        } else {
                            emit_alu_imm(t, 7, s0, (int32_t)in->imm);
                        }
                    }
                    last_zf_vreg = -1;
                }
                int32_t bl = p0_cbr_label(in->aux);
                uint8_t jcc = cc_to_jcc(p0_cbr_cc(in->aux));
                if (bl >= 0 && bl < nl && lbl_off[bl] != SIZE_MAX) {
                    int64_t rel = (int64_t)lbl_off[bl] - (int64_t)(*t->text_len + 2);
                    if (rel >= -128 && rel <= 127) {
                        eb(t, (uint8_t)(jcc - 0x10));
                        eb(t, (uint8_t)(int8_t)rel);
                        break;
                    }
                }
                eb(t, 0x0F); eb(t, jcc);
                patches[patch_cnt].patch_off = *t->text_len;
                patches[patch_cnt].label = bl;
                patch_cnt++;
                e32(t, 0);
                break;
            }

            case P0_CBR_F32: {
                int x0 = load_f32_xmm(t, fn, callee_cnt, in->src0, 0);
                if (in->src1 >= 0 && fn->vreg_reg[in->src1] == -2) {
                    int32_t off = -(callee_cnt * 8 + fn->vreg_spill[in->src1] * 8);
                    evex3(t, x0 >> 3, 0, 0, 1, 0, 0, 0, 0);
                    eb(t, 0x2E);
                    emodrm_base_disp(t, x0, G_RBP, off);
                } else {
                    int x1 = load_f32_xmm(t, fn, callee_cnt, in->src1, 1);
                    evex3(t, x0 >> 3, 0, x1 >> 3, 1, 0, 0, 0, 0);
                    eb(t, 0x2E);
                    eb(t, (uint8_t)(0xC0 | ((x0 & 7) << 3) | (x1 & 7)));
                }
                int32_t bl = p0_cbr_label(in->aux);
                uint8_t jcc = cc_to_jcc(p0_cbr_cc(in->aux));
                if (bl >= 0 && bl < nl && lbl_off[bl] != SIZE_MAX) {
                    int64_t rel = (int64_t)lbl_off[bl] - (int64_t)(*t->text_len + 2);
                    if (rel >= -128 && rel <= 127) {
                        eb(t, (uint8_t)(jcc - 0x10));
                        eb(t, (uint8_t)(int8_t)rel);
                        break;
                    }
                }
                eb(t, 0x0F); eb(t, jcc);
                patches[patch_cnt].patch_off = *t->text_len;
                patches[patch_cnt].label = bl;
                patch_cnt++;
                e32(t, 0);
                break;
            }

            case P0_CBR_BITMASK: {
                /* aux >= 0: jump to aux if in mask; aux < 0: jump to -(aux+1) if NOT in mask */
                int s0 = load_vreg(t, fn, callee_cnt, in->src0, G_RCX);
                bool invert = (in->aux < 0);
                int32_t target = invert ? -(in->aux + 1) : in->aux;
                emit_alu_imm(t, 7, s0, 63);
                if (invert) {
                    /* ja target (unsigned >= 64 -> not in mask -> jump to target) */
                    eb(t, 0x0F); eb(t, 0x87);
                    patches[patch_cnt].patch_off = *t->text_len;
                    patches[patch_cnt].label = target;
                    patch_cnt++;
                    e32(t, 0);
                    int mr = (in->src1 >= 0 && fn->vreg_reg[in->src1] >= 0) ? fn->vreg_reg[in->src1] : G_RAX;
                    if (mr == G_RAX) emov_ri64(t, G_RAX, (uint64_t)in->imm);
                    erex(t, 1, s0 >> 3, 0, mr >> 3); eb(t, 0x0F); eb(t, 0xA3);
                    eb(t, (uint8_t)(0xC0 | ((s0 & 7) << 3) | (mr & 7)));
                    eb(t, 0x0F); eb(t, 0x83); /* jae/jnc rel32 (bit == 0 -> jump to target) */
                    patches[patch_cnt].patch_off = *t->text_len;
                    patches[patch_cnt].label = target;
                    patch_cnt++;
                    e32(t, 0);
                    if (mr == G_RAX) rax_vreg = -1;
                } else {
                    eb(t, 0x77); /* ja rel8 (skip if >= 64 unsigned) */
                    size_t skip_patch = *t->text_len;
                    eb(t, 0);
                    int mr = (in->src1 >= 0 && fn->vreg_reg[in->src1] >= 0) ? fn->vreg_reg[in->src1] : G_RAX;
                    if (mr == G_RAX) emov_ri64(t, G_RAX, (uint64_t)in->imm);
                    erex(t, 1, s0 >> 3, 0, mr >> 3); eb(t, 0x0F); eb(t, 0xA3);
                    eb(t, (uint8_t)(0xC0 | ((s0 & 7) << 3) | (mr & 7)));
                    eb(t, 0x0F); eb(t, 0x82); /* jc/jb rel32 */
                    patches[patch_cnt].patch_off = *t->text_len;
                    patches[patch_cnt].label = target;
                    patch_cnt++;
                    e32(t, 0);
                    (*t->text)[skip_patch] = (uint8_t)(*t->text_len - (skip_patch + 1));
                    if (mr == G_RAX) rax_vreg = -1;
                }
                break;
            }

            case P0_CBR_ZERO:
            case P0_CBR_NONZERO: {
                int s0 = load_vreg(t, fn, callee_cnt, in->src0, G_RAX);
                erex(t, 1, s0 >> 3, 0, s0 >> 3); eb(t, 0x85);
                eb(t, (uint8_t)(0xC0 | ((s0 & 7) << 3) | (s0 & 7)));
                eb(t, 0x0F); eb(t, in->op == P0_CBR_ZERO ? 0x84 : 0x85);
                patches[patch_cnt].patch_off = *t->text_len;
                patches[patch_cnt].label = in->aux;
                patch_cnt++;
                e32(t, 0);
                break;
            }

            case P0_RET:
                if (used_avx2) { eb(t, 0xC5); eb(t, 0xF8); eb(t, 0x77); /* vzeroupper */ }
                if (in->src0 >= 0) {
                    int s0 = load_vreg(t, fn, callee_cnt, in->src0, G_RAX);
                    emov_rr(t, G_RAX, s0);
                } else {
                    eb(t, 0x31); eb(t, 0xC0);
                }
                emit_epilogue_p0(t, no_frame, align32, saved, callee_cnt, frame_sz);
                last_was_ret = true;
                break;

            default:
                break;
        }
    }

    if (!last_was_ret) {
        eb(t, 0x31); eb(t, 0xC0);
        emit_epilogue_p0(t, no_frame, align32, saved, callee_cnt, frame_sz);
    }

    for (int p = 0; p < patch_cnt; p++) {
        int lbl = patches[p].label;
        if (lbl < 0 || lbl >= nl || lbl_off[lbl] == SIZE_MAX) {
            /* A branch to a missing label means the IR is corrupt (e.g. a truncated label);
             * stop rather than emit a jump to an arbitrary offset. */
            fprintf(stderr, "internal error: %s: branch to undefined IR label %d\n", fn->name, lbl);
            abort();
        }
        size_t dst_off = lbl_off[lbl];
        int32_t rel = (int32_t)((int64_t)dst_off - (int64_t)(patches[p].patch_off + 4));
        p32(t, patches[p].patch_off, rel);
    }

    free(is_vec);
    free(is_loop_hdr);
    free(lbl_off);
    free(patches);

    if (out_off) *out_off = fn_start;
    if (out_size) *out_size = *t->text_len - fn_start;
    return true;
}
