#define _GNU_SOURCE
#include "ssa_opt.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>

/*
 * Lattice-Native Optimizing SSA Pipeline & Direct x86-64 Codegen
 *
 * Passes:
 *   1. Constant Folding & Algebraic Simplification (x+0, x*1, x*0, x-x, x^x, x*2^k)
 *   2. Global Value Numbering (GVN / CSE) with commutativity normalization
 *   3. Dead Code Elimination (DCE)
 *   4. Linear-Scan Register Allocation over 12 x86-64 GPRs (with stack spills)
 *   5. Direct x86-64 codegen (including branchless `cmovne` for SSA_SELECT!)
 */

enum {
    G_RAX = 0, G_RCX = 1, G_RDX = 2, G_RBX = 3,
    G_RSP = 4, G_RBP = 5, G_RSI = 6, G_RDI = 7,
    G_R8  = 8, G_R9  = 9, G_R10 = 10, G_R11 = 11,
    G_R12 = 12, G_R13 = 13, G_R14 = 14, G_R15 = 15
};

/* Allocatable pool: 11 GPRs (RAX, RCX reserved as scratch/shift; RSP, RBP fixed; R11 scratch) */
static const int ALLOC_REGS[11] = {
    G_RDI, G_RSI, G_RDX, G_R8, G_R9, G_R10, G_RBX, G_R12, G_R13, G_R14, G_R15
};

void ssa_init(SsaFunc *f, int param_count) {
    memset(f, 0, sizeof(*f));
    f->param_count = param_count;
}

void ssa_free(SsaFunc *f) {
    free(f->insts);
    memset(f, 0, sizeof(*f));
}

int32_t ssa_emit(SsaFunc *f, SsaOp op, int32_t a0, int32_t a1, int32_t a2, int64_t imm) {
    if (f->count >= f->cap) {
        int ncap = f->cap ? f->cap * 2 : 64;
        SsaInst *ni = (SsaInst *)realloc(f->insts, (size_t)ncap * sizeof(SsaInst));
        if (!ni) return -1;
        f->insts = ni;
        f->cap = ncap;
    }
    int32_t id = f->count++;
    SsaInst *in = &f->insts[id];
    in->op = op;
    in->arg0 = a0;
    in->arg1 = a1;
    in->arg2 = a2;
    in->imm = imm;
    in->dead = false;
    in->reg = -1;
    in->spill = -1;
    return id;
}

/* Pure reference interpreter (exact x86-64 64-bit two's-complement semantics) */
int64_t ssa_interp(const SsaFunc *f, const int64_t *args) {
    int64_t *vals = (int64_t *)calloc((size_t)(f->count + 1), sizeof(int64_t));
    if (!vals) return 0;
    int64_t ret = 0;
    for (int i = 0; i < f->count; i++) {
        const SsaInst *in = &f->insts[i];
        if (in->dead) continue;
        uint64_t u0 = (in->arg0 >= 0 && in->arg0 < i) ? (uint64_t)vals[in->arg0] : 0;
        uint64_t u1 = (in->arg1 >= 0 && in->arg1 < i) ? (uint64_t)vals[in->arg1] : 0;
        uint64_t u2 = (in->arg2 >= 0 && in->arg2 < i) ? (uint64_t)vals[in->arg2] : 0;
        int64_t s0 = (int64_t)u0;
        int64_t s1 = (int64_t)u1;
        switch (in->op) {
            case SSA_NOP:    break;
            case SSA_CONST:  vals[i] = in->imm; break;
            case SSA_PARAM:  vals[i] = (args && in->arg0 >= 0 && in->arg0 < 4) ? args[in->arg0] : 0; break;
            case SSA_ADD:    vals[i] = (int64_t)(u0 + u1); break;
            case SSA_SUB:    vals[i] = (int64_t)(u0 - u1); break;
            case SSA_MUL:    vals[i] = (int64_t)(u0 * u1); break;
            case SSA_AND:    vals[i] = (int64_t)(u0 & u1); break;
            case SSA_OR:     vals[i] = (int64_t)(u0 | u1); break;
            case SSA_XOR:    vals[i] = (int64_t)(u0 ^ u1); break;
            case SSA_SHL:    vals[i] = (int64_t)(u0 << (u1 & 63u)); break;
            case SSA_SHR:    vals[i] = s0 >> (u1 & 63u); break;
            case SSA_USHR:   vals[i] = (int64_t)(u0 >> (u1 & 63u)); break;
            case SSA_SLT:    vals[i] = (s0 < s1) ? 1 : 0; break;
            case SSA_SEQ:    vals[i] = (s0 == s1) ? 1 : 0; break;
            case SSA_SELECT: vals[i] = (u0 != 0) ? (int64_t)u1 : (int64_t)u2; break;
            case SSA_RET:    ret = (int64_t)u0; goto done;
        }
    }
done:
    free(vals);
    return ret;
}

static bool is_commutative(SsaOp op) {
    return op == SSA_ADD || op == SSA_MUL || op == SSA_AND ||
           op == SSA_OR  || op == SSA_XOR || op == SSA_SEQ;
}

static int op_arity(SsaOp op) {
    switch (op) {
        case SSA_NOP: case SSA_CONST: case SSA_PARAM: return 0;
        case SSA_RET: return 1;
        case SSA_SELECT: return 3;
        default: return 2;
    }
}

static void mark_live(const SsaInst *insts, int32_t id, bool *live) {
    if (id < 0 || live[id]) return;
    live[id] = true;
    int ar = op_arity(insts[id].op);
    if (ar >= 1) mark_live(insts, insts[id].arg0, live);
    if (ar >= 2) mark_live(insts, insts[id].arg1, live);
    if (ar >= 3) mark_live(insts, insts[id].arg2, live);
}

void ssa_optimize(SsaFunc *f) {
    f->insts_before_opt = f->count;
    int32_t *remap = (int32_t *)malloc((size_t)(f->count + 1) * sizeof(int32_t));
    if (!remap) return;
    for (int i = 0; i < f->count; i++) remap[i] = i;

    /* Pass 1 & 2: Constant Folding + Algebraic Simplification + GVN (single forward pass!) */
    for (int i = 0; i < f->count; i++) {
        SsaInst *in = &f->insts[i];
        int ar = op_arity(in->op);
        if (ar >= 1 && in->arg0 >= 0) in->arg0 = remap[in->arg0];
        if (ar >= 2 && in->arg1 >= 0) in->arg1 = remap[in->arg1];
        if (ar >= 3 && in->arg2 >= 0) in->arg2 = remap[in->arg2];

        /* Canonicalize commutative operand order for better GVN hits */
        if (is_commutative(in->op) && in->arg0 > in->arg1) {
            int32_t tmp = in->arg0; in->arg0 = in->arg1; in->arg1 = tmp;
        }

        /* Constant folding */
        if (ar == 2 && f->insts[in->arg0].op == SSA_CONST && f->insts[in->arg1].op == SSA_CONST) {
            uint64_t u0 = (uint64_t)f->insts[in->arg0].imm;
            uint64_t u1 = (uint64_t)f->insts[in->arg1].imm;
            int64_t s0 = (int64_t)u0, s1 = (int64_t)u1, res = 0;
            switch (in->op) {
                case SSA_ADD:  res = (int64_t)(u0 + u1); break;
                case SSA_SUB:  res = (int64_t)(u0 - u1); break;
                case SSA_MUL:  res = (int64_t)(u0 * u1); break;
                case SSA_AND:  res = (int64_t)(u0 & u1); break;
                case SSA_OR:   res = (int64_t)(u0 | u1); break;
                case SSA_XOR:  res = (int64_t)(u0 ^ u1); break;
                case SSA_SHL:  res = (int64_t)(u0 << (u1 & 63u)); break;
                case SSA_SHR:  res = s0 >> (u1 & 63u); break;
                case SSA_USHR: res = (int64_t)(u0 >> (u1 & 63u)); break;
                case SSA_SLT:  res = (s0 < s1) ? 1 : 0; break;
                case SSA_SEQ:  res = (s0 == s1) ? 1 : 0; break;
                default: break;
            }
            in->op = SSA_CONST;
            in->imm = res;
            in->arg0 = in->arg1 = in->arg2 = -1;
        } else if (in->op == SSA_SELECT) {
            if (f->insts[in->arg0].op == SSA_CONST) {
                remap[i] = (f->insts[in->arg0].imm != 0) ? in->arg1 : in->arg2;
                in->op = SSA_NOP;
                continue;
            }
            if (in->arg1 == in->arg2) {
                remap[i] = in->arg1;
                in->op = SSA_NOP;
                continue;
            }
        } else if (ar == 2) {
            /* Algebraic identities */
            bool c0 = (f->insts[in->arg0].op == SSA_CONST);
            bool c1 = (f->insts[in->arg1].op == SSA_CONST);
            int64_t v0 = c0 ? f->insts[in->arg0].imm : 0;
            int64_t v1 = c1 ? f->insts[in->arg1].imm : 0;

            if (in->op == SSA_ADD && c1 && v1 == 0) { remap[i] = in->arg0; in->op = SSA_NOP; continue; }
            if (in->op == SSA_ADD && c0 && v0 == 0) { remap[i] = in->arg1; in->op = SSA_NOP; continue; }
            if (in->op == SSA_SUB && c1 && v1 == 0) { remap[i] = in->arg0; in->op = SSA_NOP; continue; }
            if (in->op == SSA_SUB && in->arg0 == in->arg1) { in->op = SSA_CONST; in->imm = 0; }
            else if (in->op == SSA_XOR && in->arg0 == in->arg1) { in->op = SSA_CONST; in->imm = 0; }
            else if (in->op == SSA_MUL && ((c1 && v1 == 0) || (c0 && v0 == 0))) { in->op = SSA_CONST; in->imm = 0; }
            else if (in->op == SSA_MUL && c1 && v1 == 1) { remap[i] = in->arg0; in->op = SSA_NOP; continue; }
            else if (in->op == SSA_MUL && c0 && v0 == 1) { remap[i] = in->arg1; in->op = SSA_NOP; continue; }
            else if (in->op == SSA_AND && ((c1 && v1 == 0) || (c0 && v0 == 0))) { in->op = SSA_CONST; in->imm = 0; }
            else if (in->op == SSA_AND && in->arg0 == in->arg1) { remap[i] = in->arg0; in->op = SSA_NOP; continue; }
            else if (in->op == SSA_OR  && in->arg0 == in->arg1) { remap[i] = in->arg0; in->op = SSA_NOP; continue; }
            else if (in->op == SSA_SEQ && in->arg0 == in->arg1) { in->op = SSA_CONST; in->imm = 1; }
            else if (in->op == SSA_SLT && in->arg0 == in->arg1) { in->op = SSA_CONST; in->imm = 0; }
        }

        /* GVN / CSE: reuse identical earlier instruction */
        if (in->op != SSA_RET && in->op != SSA_NOP) {
            for (int j = 0; j < i; j++) {
                const SsaInst *prev = &f->insts[j];
                if (prev->op != in->op) continue;
                bool same = false;
                if (in->op == SSA_CONST) same = (prev->imm == in->imm);
                else if (in->op == SSA_PARAM) same = (prev->arg0 == in->arg0);
                else if (ar == 2) same = (prev->arg0 == in->arg0 && prev->arg1 == in->arg1);
                else if (ar == 3) same = (prev->arg0 == in->arg0 && prev->arg1 == in->arg1 && prev->arg2 == in->arg2);
                if (same) {
                    remap[i] = j;
                    in->op = SSA_NOP;
                    break;
                }
            }
        }
    }

    /* Pass 3: Dead Code Elimination */
    bool *live = (bool *)calloc((size_t)(f->count + 1), sizeof(bool));
    if (!live) { free(remap); return; }
    for (int i = 0; i < f->count; i++) {
        if (f->insts[i].op == SSA_RET) mark_live(f->insts, i, live);
    }
    int kept = 0;
    for (int i = 0; i < f->count; i++) {
        f->insts[i].dead = !live[i] || f->insts[i].op == SSA_NOP;
        if (!f->insts[i].dead) kept++;
    }
    f->insts_after_opt = kept;

    free(live);
    free(remap);
}

/* Direct x86-64 Codegen for Optimized SSA */
typedef struct {
    uint8_t *buf;
    size_t len;
    size_t cap;
    bool oom;
} XBuf;

static void xb_b(XBuf *b, uint8_t v) {
    if (b->oom) return;
    if (b->len + 1 > b->cap) {
        size_t ncap = b->cap ? b->cap * 2 : 1024;
        uint8_t *nb = (uint8_t *)realloc(b->buf, ncap);
        if (!nb) { b->oom = true; return; }
        b->buf = nb;
        b->cap = ncap;
    }
    b->buf[b->len++] = v;
}

static void xb_u32(XBuf *b, uint32_t v) {
    xb_b(b, (uint8_t)(v & 0xFF)); xb_b(b, (uint8_t)((v >> 8) & 0xFF));
    xb_b(b, (uint8_t)((v >> 16) & 0xFF)); xb_b(b, (uint8_t)((v >> 24) & 0xFF));
}

static void xb_u64(XBuf *b, uint64_t v) {
    xb_u32(b, (uint32_t)(v & 0xFFFFFFFFu)); xb_u32(b, (uint32_t)(v >> 32));
}

static void xb_rex(XBuf *b, int w, int r, int x, int bb) {
    uint8_t rex = 0x40 | ((w & 1) << 3) | ((r & 1) << 2) | ((x & 1) << 1) | (bb & 1);
    if (rex != 0x40) xb_b(b, rex);
}

static void xb_mov_rr(XBuf *b, int dst, int src) {
    if (dst == src) return;
    xb_rex(b, 1, src >> 3, 0, dst >> 3);
    xb_b(b, 0x89);
    xb_b(b, (uint8_t)(0xC0 | ((src & 7) << 3) | (dst & 7)));
}

static void xb_mov_imm64(XBuf *b, int dst, int64_t imm) {
    if (imm == 0) {
        xb_rex(b, 0, dst >> 3, 0, dst >> 3);
        xb_b(b, 0x31);
        xb_b(b, (uint8_t)(0xC0 | ((dst & 7) << 3) | (dst & 7)));
    } else if (imm > 0 && imm <= 0x7FFFFFFF) {
        if (dst >= 8) xb_b(b, 0x41);
        xb_b(b, (uint8_t)(0xB8 + (dst & 7)));
        xb_u32(b, (uint32_t)imm);
    } else {
        xb_rex(b, 1, 0, 0, dst >> 3);
        xb_b(b, (uint8_t)(0xB8 + (dst & 7)));
        xb_u64(b, (uint64_t)imm);
    }
}

static void xb_load_slot(XBuf *b, int dst, int slot) {
    int32_t off = -(40 + (slot + 1) * 8);
    xb_rex(b, 1, dst >> 3, 0, 0);
    xb_b(b, 0x8B);
    xb_b(b, (uint8_t)(0x85 | ((dst & 7) << 3)));
    xb_u32(b, (uint32_t)off);
}

static void xb_store_slot(XBuf *b, int slot, int src) {
    int32_t off = -(40 + (slot + 1) * 8);
    xb_rex(b, 1, src >> 3, 0, 0);
    xb_b(b, 0x89);
    xb_b(b, (uint8_t)(0x85 | ((src & 7) << 3)));
    xb_u32(b, (uint32_t)off);
}

static int get_val_in_reg(XBuf *b, const SsaFunc *f, int32_t id, int scratch) {
    if (f->insts[id].reg >= 0) return f->insts[id].reg;
    xb_load_slot(b, scratch, f->insts[id].spill);
    return scratch;
}

static double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static void xb_epilogue(XBuf *b) {
    xb_b(b, 0x48); xb_b(b, 0x8D); xb_b(b, 0x65); xb_b(b, (uint8_t)(int8_t)-40);
    xb_b(b, 0x41); xb_b(b, 0x5F); xb_b(b, 0x41); xb_b(b, 0x5E);
    xb_b(b, 0x41); xb_b(b, 0x5D); xb_b(b, 0x41); xb_b(b, 0x5C);
    xb_b(b, 0x5B); xb_b(b, 0x5D); xb_b(b, 0xC3);
}

bool ssa_compile_x64(SsaFunc *f, SsaCompiled *out) {
    double t0 = now_us();
    memset(out, 0, sizeof(*out));

    /* Linear-scan register allocation over ALLOC_REGS[0..10] */
    int *last_use = (int *)malloc((size_t)(f->count + 1) * sizeof(int));
    if (!last_use) return false;
    for (int i = 0; i < f->count; i++) last_use[i] = i;
    for (int i = 0; i < f->count; i++) {
        const SsaInst *in = &f->insts[i];
        if (in->dead) continue;
        int ar = op_arity(in->op);
        if (ar >= 1 && in->arg0 >= 0 && in->arg0 < f->count && i > last_use[in->arg0]) last_use[in->arg0] = i;
        if (ar >= 2 && in->arg1 >= 0 && in->arg1 < f->count && i > last_use[in->arg1]) last_use[in->arg1] = i;
        if (ar >= 3 && in->arg2 >= 0 && in->arg2 < f->count && i > last_use[in->arg2]) last_use[in->arg2] = i;
    }

    int owner[11];
    for (int r = 0; r < 11; r++) owner[r] = -1;
    f->spill_count = 0;

    /* Reserve 4 slots at start for incoming ABI params (rdi, rsi, rdx, rcx) */
    int param_slots[4] = {0, 1, 2, 3};
    f->spill_count = 4;

    for (int i = 0; i < f->count; i++) {
        f->insts[i].reg = -1;
        f->insts[i].spill = -1;
        if (f->insts[i].dead || f->insts[i].op == SSA_RET) continue;

        for (int r = 0; r < 11; r++) {
            if (owner[r] >= 0 && last_use[owner[r]] < i) owner[r] = -1;
        }
        int chosen = -1;
        for (int r = 0; r < 11; r++) {
            if (owner[r] < 0) { chosen = r; break; }
        }
        if (chosen >= 0) {
            owner[chosen] = i;
            f->insts[i].reg = ALLOC_REGS[chosen];
        } else {
            f->insts[i].spill = f->spill_count++;
        }
    }
    free(last_use);

    XBuf b = {0};
    /* Prologue: save rbp + rbx, r12..r15 (40 bytes) + spill frame */
    xb_b(&b, 0x55); xb_b(&b, 0x48); xb_b(&b, 0x89); xb_b(&b, 0xE5);
    xb_b(&b, 0x53);
    xb_b(&b, 0x41); xb_b(&b, 0x54); xb_b(&b, 0x41); xb_b(&b, 0x55);
    xb_b(&b, 0x41); xb_b(&b, 0x56); xb_b(&b, 0x41); xb_b(&b, 0x57);
    int32_t frame = ((f->spill_count * 8 + 15) & ~15) + 8;
    xb_b(&b, 0x48); xb_b(&b, 0x81); xb_b(&b, 0xEC); xb_u32(&b, (uint32_t)frame);

    /* Save incoming ABI params into param_slots[0..3] before regs get overwritten */
    xb_store_slot(&b, param_slots[0], G_RDI);
    xb_store_slot(&b, param_slots[1], G_RSI);
    xb_store_slot(&b, param_slots[2], G_RDX);
    xb_store_slot(&b, param_slots[3], G_RCX);

    bool has_ret = false;
    for (int i = 0; i < f->count; i++) {
        const SsaInst *in = &f->insts[i];
        if (in->dead) continue;
        int dst = (in->reg >= 0) ? in->reg : G_RAX;

        switch (in->op) {
            case SSA_NOP: break;
            case SSA_CONST:
                xb_mov_imm64(&b, dst, in->imm);
                break;
            case SSA_PARAM:
                if (in->arg0 < 0 || in->arg0 >= 4) { free(b.buf); return false; }
                xb_load_slot(&b, dst, param_slots[in->arg0]);
                break;
            case SSA_ADD:
            case SSA_SUB:
            case SSA_AND:
            case SSA_OR:
            case SSA_XOR: {
                int s0 = get_val_in_reg(&b, f, in->arg0, G_RAX);
                int s1 = get_val_in_reg(&b, f, in->arg1, G_R11);
                xb_mov_rr(&b, G_RAX, s0);
                uint8_t op = (in->op == SSA_ADD) ? 0x01 : (in->op == SSA_SUB) ? 0x29 :
                             (in->op == SSA_AND) ? 0x21 : (in->op == SSA_OR) ? 0x09 : 0x31;
                xb_rex(&b, 1, s1 >> 3, 0, 0);
                xb_b(&b, op);
                xb_b(&b, (uint8_t)(0xC0 | ((s1 & 7) << 3) | G_RAX));
                xb_mov_rr(&b, dst, G_RAX);
                break;
            }
            case SSA_MUL: {
                int s0 = get_val_in_reg(&b, f, in->arg0, G_RAX);
                int s1 = get_val_in_reg(&b, f, in->arg1, G_R11);
                xb_mov_rr(&b, G_RAX, s0);
                xb_rex(&b, 1, 0, 0, s1 >> 3);
                xb_b(&b, 0x0F); xb_b(&b, 0xAF);
                xb_b(&b, (uint8_t)(0xC0 | (G_RAX << 3) | (s1 & 7)));
                xb_mov_rr(&b, dst, G_RAX);
                break;
            }
            case SSA_SHL:
            case SSA_SHR:
            case SSA_USHR: {
                int s0 = get_val_in_reg(&b, f, in->arg0, G_RAX);
                int s1 = get_val_in_reg(&b, f, in->arg1, G_R11);
                xb_mov_rr(&b, G_RAX, s0);
                xb_mov_rr(&b, G_RCX, s1);
                xb_b(&b, 0x48); xb_b(&b, 0xD3);
                xb_b(&b, in->op == SSA_SHL ? 0xE0 : (in->op == SSA_USHR ? 0xE8 : 0xF8));
                xb_mov_rr(&b, dst, G_RAX);
                break;
            }
            case SSA_SLT:
            case SSA_SEQ: {
                int s0 = get_val_in_reg(&b, f, in->arg0, G_RAX);
                int s1 = get_val_in_reg(&b, f, in->arg1, G_R11);
                xb_rex(&b, 1, s1 >> 3, 0, s0 >> 3);
                xb_b(&b, 0x39);
                xb_b(&b, (uint8_t)(0xC0 | ((s1 & 7) << 3) | (s0 & 7)));
                xb_b(&b, 0x0F); xb_b(&b, in->op == SSA_SLT ? 0x9C : 0x94); xb_b(&b, 0xC0);
                xb_b(&b, 0x48); xb_b(&b, 0x0F); xb_b(&b, 0xB6); xb_b(&b, 0xC0);
                xb_mov_rr(&b, dst, G_RAX);
                break;
            }
            case SSA_SELECT: {
                int cond = get_val_in_reg(&b, f, in->arg0, G_RCX);
                int vt = get_val_in_reg(&b, f, in->arg1, G_R11);
                int vf = get_val_in_reg(&b, f, in->arg2, G_RAX);
                xb_mov_rr(&b, G_RAX, vf);
                xb_rex(&b, 1, cond >> 3, 0, cond >> 3);
                xb_b(&b, 0x85);
                xb_b(&b, (uint8_t)(0xC0 | ((cond & 7) << 3) | (cond & 7))); /* test cond, cond */
                xb_rex(&b, 1, 0, 0, vt >> 3);
                xb_b(&b, 0x0F); xb_b(&b, 0x45); /* cmovne rax, vt */
                xb_b(&b, (uint8_t)(0xC0 | (G_RAX << 3) | (vt & 7)));
                xb_mov_rr(&b, dst, G_RAX);
                break;
            }
            case SSA_RET: {
                int rv = get_val_in_reg(&b, f, in->arg0, G_RAX);
                xb_mov_rr(&b, G_RAX, rv);
                xb_epilogue(&b);
                has_ret = true;
                break;
            }
        }

        if (in->op != SSA_RET && in->reg < 0 && in->spill >= 0) {
            xb_store_slot(&b, in->spill, G_RAX);
        }
    }

    if (!has_ret) {
        /* Fallback epilogue returning 0 so functions without SSA_RET never fall off into zero-filled mmap */
        xb_mov_imm64(&b, G_RAX, 0);
        xb_epilogue(&b);
    }

    if (b.oom || b.len == 0) { free(b.buf); return false; }
    size_t page = 4096;
    size_t msz = (b.len + page - 1) & ~(page - 1);
    void *mem = mmap(NULL, msz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mem == MAP_FAILED) { free(b.buf); return false; }
    memcpy(mem, b.buf, b.len);
    if (mprotect(mem, msz, PROT_READ | PROT_EXEC) != 0) { munmap(mem, msz); free(b.buf); return false; }

    out->code = (uint8_t *)mem;
    out->code_size = b.len;
    out->mmap_size = msz;
    out->fn = (SsaFn4)mem;
    out->compile_us = now_us() - t0;
    free(b.buf);
    return true;
}

void ssa_free_compiled(SsaCompiled *c) {
    if (c->code) { munmap(c->code, c->mmap_size); c->code = NULL; }
}

static uint64_t rng64(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    *s = x;
    return x;
}

/*
 * Differential Fuzzer: generates `num_progs` random SSA DAGs (including CSE
 * duplicates, dead code, constants, shifts, comparisons, branchless selects),
 * optimizes + compiles each to native x86-64, and verifies bit-exact equivalence
 * against the unoptimized reference interpreter across multiple input vectors.
 */
int ssa_run_fuzzer(int num_progs, uint64_t seed) {
    double t0 = now_us();
    uint64_t rng = seed ? seed : 0x5EEDCAFE12345678ULL;
    int64_t total_before = 0, total_after = 0;
    double total_compile_us = 0.0;

    const SsaOp ops[] = {
        SSA_ADD, SSA_SUB, SSA_MUL, SSA_AND, SSA_OR, SSA_XOR,
        SSA_SHL, SSA_SHR, SSA_USHR, SSA_SLT, SSA_SEQ, SSA_SELECT
    };
    const int n_ops = (int)(sizeof(ops) / sizeof(ops[0]));

    for (int p = 0; p < num_progs; p++) {
        SsaFunc f;
        ssa_init(&f, 4);
        for (int k = 0; k < 4; k++) ssa_emit(&f, SSA_PARAM, k, -1, -1, 0);
        ssa_emit(&f, SSA_CONST, -1, -1, -1, 0);
        ssa_emit(&f, SSA_CONST, -1, -1, -1, 1);
        ssa_emit(&f, SSA_CONST, -1, -1, -1, (int64_t)(rng64(&rng) % 64));

        int body_n = 20 + (int)(rng64(&rng) % 40);
        for (int i = 0; i < body_n; i++) {
            SsaOp op = ops[rng64(&rng) % (uint64_t)n_ops];
            int32_t a0 = (int32_t)(rng64(&rng) % (uint64_t)f.count);
            int32_t a1 = (int32_t)(rng64(&rng) % (uint64_t)f.count);
            int32_t a2 = (int32_t)(rng64(&rng) % (uint64_t)f.count);
            ssa_emit(&f, op, a0, a1, a2, 0);
        }
        ssa_emit(&f, SSA_RET, f.count - 1, -1, -1, 0);

        /* Snapshot unoptimized expected outputs across 4 random input tuples */
        int64_t inputs[4][4];
        int64_t expected[4];
        for (int t = 0; t < 4; t++) {
            for (int k = 0; k < 4; k++) inputs[t][k] = (int64_t)rng64(&rng);
            expected[t] = ssa_interp(&f, inputs[t]);
        }

        ssa_optimize(&f);
        total_before += f.insts_before_opt;
        total_after += f.insts_after_opt;

        SsaCompiled comp;
        if (!ssa_compile_x64(&f, &comp)) {
            fprintf(stderr, "FUZZ FAIL: codegen failed on prog %d\n", p);
            ssa_free(&f);
            return 1;
        }
        total_compile_us += comp.compile_us;

        for (int t = 0; t < 4; t++) {
            int64_t got = comp.fn(inputs[t][0], inputs[t][1], inputs[t][2], inputs[t][3]);
            if (got != expected[t]) {
                fprintf(stderr, "FUZZ MISMATCH on prog %d test %d: expected %" PRId64 " got %" PRId64 "\n",
                        p, t, expected[t], got);
                ssa_free_compiled(&comp);
                ssa_free(&f);
                return 1;
            }
        }

        ssa_free_compiled(&comp);
        ssa_free(&f);
    }

    double total_ms = (now_us() - t0) * 1e-3;
    double reduction = 100.0 * (1.0 - (double)total_after / (double)total_before);
    printf("[Lattice SSA Differential Fuzzer] PASS! %d random programs (%d native runs) in %.1f ms\n"
           "  avg compile=%.1f us/prog  |  SSA insts: %" PRId64 " -> %" PRId64 " (%.1f%% eliminated by ConstFold+GVN+DCE)\n",
           num_progs, num_progs * 4, total_ms,
           total_compile_us / (double)num_progs,
           total_before, total_after, reduction);
    return 0;
}
