#define _GNU_SOURCE
#include "lattice.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/*
 * Direct Zero-Dependency AArch64 + ARM NEON 128-bit SIMD Machine Code Generator
 *
 * Emits raw ARMv8-A / AArch64 machine code (AAPCS64 ABI):
 *   x0 = float **streams
 *   x1 = const float *scalars
 *   x2 = float *reductions
 *   x3 = int64_t count
 *
 * Register plan (100% caller-saved, zero stack spills for <= 14 body regs!):
 *   x4      = loop index i
 *   x5      = vec_end = count & ~3
 *   x6      = constant pool base (via PC-relative ADR)
 *   x7      = address scratch
 *   x8..x15 = up to 8 hoisted stream pointers
 *   v0..v7, v16..v21 = mapped SSA registers 0..13 (all caller-saved!)
 *   v30, v31 = NEON scratch registers
 */

typedef struct {
    uint32_t *words;
    size_t len;
    size_t cap;
    uint32_t consts[1023];
    int const_count;
    bool oom;
} ArmBuf;

static void ab_init(ArmBuf *b) {
    memset(b, 0, sizeof(*b));
    b->cap = 512;
    b->words = (uint32_t *)malloc(b->cap * sizeof(uint32_t));
    if (!b->words) b->oom = true;
}

static void ab_emit(ArmBuf *b, uint32_t insn) {
    if (b->oom) return;
    if (b->len >= b->cap) {
        size_t nc = b->cap * 2;
        uint32_t *nw = (uint32_t *)realloc(b->words, nc * sizeof(uint32_t));
        if (!nw) { b->oom = true; return; }
        b->words = nw;
        b->cap = nc;
    }
    b->words[b->len++] = insn;
}

static int ab_add_f32(ArmBuf *b, float f) {
    uint32_t bits;
    memcpy(&bits, &f, 4);
    for (int i = 0; i < b->const_count; i++) {
        if (b->consts[i] == bits) return i;
    }
    if (b->const_count < 1023) {
        b->consts[b->const_count] = bits;
        return b->const_count++;
    }
    b->oom = true;
    return 0;
}

/* Map sema reg 0..13 -> caller-saved AArch64 NEON reg (v0..v7, v16..v21) */
static int map_vreg(int r) {
    if (r < 0) return 30;
    return (r < 8) ? r : (r + 8);
}

static double arm_now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

/* AArch64 instruction encoders */
static uint32_t a64_ldr_x_uoff(int rt, int rn, int off_bytes) {
    return 0xF9400000u | (((uint32_t)(off_bytes / 8) & 0xFFFu) << 10) | ((uint32_t)rn << 5) | (uint32_t)rt;
}
static uint32_t a64_add_x_imm(int rd, int rn, uint32_t imm12) {
    return 0x91000000u | ((imm12 & 0xFFFu) << 10) | ((uint32_t)rn << 5) | (uint32_t)rd;
}
static uint32_t a64_add_x_lsl(int rd, int rn, int rm, int shift) {
    return 0x8B000000u | ((uint32_t)rm << 16) | (((uint32_t)shift & 0x3Fu) << 10) | ((uint32_t)rn << 5) | (uint32_t)rd;
}
static uint32_t a64_cmp_x(int rn, int rm) {
    return 0xEB00001Fu | ((uint32_t)rm << 16) | ((uint32_t)rn << 5);
}
static uint32_t a64_b_cond(int cond, int32_t rel_words) {
    return 0x54000000u | (((uint32_t)rel_words & 0x7FFFFu) << 5) | ((uint32_t)cond & 0xFu);
}
static uint32_t a64_adr(int rd, int32_t byte_off) {
    uint32_t u = (uint32_t)byte_off;
    return 0x10000000u | ((u & 3u) << 29) | (((u >> 2) & 0x7FFFFu) << 5) | (uint32_t)rd;
}
static uint32_t a64_mov_v16b(int rd, int rn) {
    return 0x4EA01C00u | ((uint32_t)rn << 16) | ((uint32_t)rn << 5) | (uint32_t)rd;
}
static uint32_t a64_ld1r_4s(int rt, int rn) {
    return 0x4D40C800u | ((uint32_t)rn << 5) | (uint32_t)rt;
}

static int get_stream_xreg(ArmBuf *b, int sslot) {
    if (sslot < 8) return 8 + sslot;
    ab_emit(b, a64_ldr_x_uoff(7, 0, sslot * 8));
    return 7;
}

/* where-predicated i32 field store to [x7]: fcvtns(val) in the active lanes, old bits elsewhere.
 * The blend happens on the raw integer bits: loading the old value as f32 and converting it
 * back would corrupt inactive elements with |v| > 2^24. fcvtns saturates and maps NaN to 0,
 * exactly like the unpredicated store. Clobbers v30/v31. */
static void emit_where_store_i32(ArmBuf *b, int val, int mask, bool neon) {
    ab_emit(b, 0x4E21A800u | ((uint32_t)val << 5) | 30u);                 /* fcvtns v30.4s, val.4s */
    if (neon) ab_emit(b, 0x3DC00000u | (7u << 5) | 31u);                  /* ldr q31, [x7] */
    else ab_emit(b, 0xBD400000u | (7u << 5) | 31u);                       /* ldr s31, [x7] */
    ab_emit(b, 0x6EA01C00u | ((uint32_t)mask << 16) | (30u << 5) | 31u);  /* bit v31.16b, v30.16b, mask.16b */
    if (neon) ab_emit(b, 0x3D800000u | (7u << 5) | 31u);                  /* str q31, [x7] */
    else ab_emit(b, 0xBD000000u | (7u << 5) | 31u);                       /* str s31, [x7] */
}

static void emit_arm_inst(ArmBuf *b, const LatLowered *low, int i, bool neon) {
    const LatInst *in = &low->insts[i];
    if (in->dead || in->hoisted) return;

    const LatKernel *k = &low->mod->kernels[low->kernel_idx];
    int rd = map_vreg(low->reg_of[i]);

    switch (in->op) {
        case LAT_OP_CONST_F32: {
            int cidx = ab_add_f32(b, in->imm_f32);
            ab_emit(b, a64_add_x_imm(7, 6, (uint32_t)(cidx * 4)));
            if (neon) ab_emit(b, a64_ld1r_4s(rd, 7));
            else ab_emit(b, 0xBD400000u | (7u << 5) | (uint32_t)rd);
            break;
        }
        case LAT_OP_LOAD_SCALAR: {
            ab_emit(b, a64_add_x_imm(7, 1, (uint32_t)(in->arg0 * 4)));
            if (neon) ab_emit(b, a64_ld1r_4s(rd, 7));
            else ab_emit(b, 0xBD400000u | (7u << 5) | (uint32_t)rd);
            break;
        }
        case LAT_OP_LOAD_FIELD: {
            int pidx = in->arg0, fidx = in->arg1;
            LatScalarType ft = low->mod->tables[k->params[pidx].table_idx].fields[fidx].type;
            int sslot = low->table_stream_base[pidx] + fidx;
            int base = get_stream_xreg(b, sslot);
            int shift = (ft == LAT_TYPE_U8) ? 0 : (ft == LAT_TYPE_U16 || ft == LAT_TYPE_I16) ? 1 : 2;
            ab_emit(b, a64_add_x_lsl(7, base, 4, shift));
            if (ft == LAT_TYPE_U8) {
                if (neon) {
                    /* ldr s_rd, [x7]; uxtl v_rd.8h, v_rd.8b; uxtl v_rd.4s, v_rd.4h; ucvtf v_rd.4s, v_rd.4s */
                    ab_emit(b, 0xBD400000u | (7u << 5) | (uint32_t)rd);
                    ab_emit(b, 0x2F08A400u | ((uint32_t)rd << 5) | (uint32_t)rd);
                    ab_emit(b, 0x2F10A400u | ((uint32_t)rd << 5) | (uint32_t)rd);
                    ab_emit(b, 0x6E21D800u | ((uint32_t)rd << 5) | (uint32_t)rd);
                } else {
                    /* ldrb w7, [x7]; ucvtf s_rd, w7 */
                    ab_emit(b, 0x39400000u | (7u << 5) | 7u);
                    ab_emit(b, 0x1E230000u | (7u << 5) | (uint32_t)rd);
                }
            } else if (ft == LAT_TYPE_U16) {
                if (neon) {
                    /* ldr d_rd, [x7]; uxtl v_rd.4s, v_rd.4h; ucvtf v_rd.4s, v_rd.4s */
                    ab_emit(b, 0xFD400000u | (7u << 5) | (uint32_t)rd);
                    ab_emit(b, 0x2F10A400u | ((uint32_t)rd << 5) | (uint32_t)rd);
                    ab_emit(b, 0x6E21D800u | ((uint32_t)rd << 5) | (uint32_t)rd);
                } else {
                    ab_emit(b, 0x79400000u | (7u << 5) | 7u);
                    ab_emit(b, 0x1E230000u | (7u << 5) | (uint32_t)rd);
                }
            } else if (ft == LAT_TYPE_I16) {
                if (neon) {
                    /* ldr d_rd, [x7]; sxtl v_rd.4s, v_rd.4h; scvtf v_rd.4s, v_rd.4s */
                    ab_emit(b, 0xFD400000u | (7u << 5) | (uint32_t)rd);
                    ab_emit(b, 0x0F10A400u | ((uint32_t)rd << 5) | (uint32_t)rd);
                    ab_emit(b, 0x4E21D800u | ((uint32_t)rd << 5) | (uint32_t)rd);
                } else {
                    ab_emit(b, 0x79C00000u | (7u << 5) | 7u); /* ldrsh w7, [x7] */
                    ab_emit(b, 0x1E220000u | (7u << 5) | (uint32_t)rd); /* scvtf s_rd, w7 */
                }
            } else if (ft == LAT_TYPE_I32) {
                if (neon) {
                    ab_emit(b, 0x3DC00000u | (7u << 5) | (uint32_t)rd);
                    ab_emit(b, 0x4E21D800u | ((uint32_t)rd << 5) | (uint32_t)rd);
                } else {
                    ab_emit(b, 0xB9400000u | (7u << 5) | 7u);
                    ab_emit(b, 0x1E220000u | (7u << 5) | (uint32_t)rd);
                }
            } else {
                if (neon) ab_emit(b, 0x3DC00000u | (7u << 5) | (uint32_t)rd); /* ldr q_rd, [x7] */
                else ab_emit(b, 0xBD400000u | (7u << 5) | (uint32_t)rd);      /* ldr s_rd, [x7] */
            }
            break;
        }
        case LAT_OP_STORE_FIELD: {
            int pidx = in->arg0, fidx = in->arg1;
            LatScalarType ft = low->mod->tables[k->params[pidx].table_idx].fields[fidx].type;
            int val = map_vreg(low->reg_of[in->arg2]);
            int sslot = low->table_stream_base[pidx] + fidx;
            int base = get_stream_xreg(b, sslot);
            int shift = (ft == LAT_TYPE_U8) ? 0 : (ft == LAT_TYPE_U16 || ft == LAT_TYPE_I16) ? 1 : 2;
            ab_emit(b, a64_add_x_lsl(7, base, 4, shift));

            if (low->where_inst >= 0 && ft == LAT_TYPE_I32) {
                emit_where_store_i32(b, val, map_vreg(low->reg_of[low->where_inst]), neon);
                break;
            }
            if (low->where_inst >= 0) {
                int mask = map_vreg(low->reg_of[low->where_inst]);
                ab_emit(b, a64_mov_v16b(31, mask));
                if (ft == LAT_TYPE_U8) {
                    if (neon) {
                        ab_emit(b, 0xBD400000u | (7u << 5) | 30u);
                        ab_emit(b, 0x2F08A400u | (30u << 5) | 30u);
                        ab_emit(b, 0x2F10A400u | (30u << 5) | 30u);
                        ab_emit(b, 0x6E21D800u | (30u << 5) | 30u);
                    } else {
                        ab_emit(b, 0x39400000u | (7u << 5) | 16u);
                        ab_emit(b, 0x1E230000u | (16u << 5) | 30u);
                    }
                } else if (ft == LAT_TYPE_U16) {
                    if (neon) {
                        ab_emit(b, 0xFD400000u | (7u << 5) | 30u);
                        ab_emit(b, 0x2F10A400u | (30u << 5) | 30u);
                        ab_emit(b, 0x6E21D800u | (30u << 5) | 30u);
                    } else {
                        ab_emit(b, 0x79400000u | (7u << 5) | 16u);
                        ab_emit(b, 0x1E230000u | (16u << 5) | 30u);
                    }
                } else if (ft == LAT_TYPE_I16) {
                    if (neon) {
                        ab_emit(b, 0xFD400000u | (7u << 5) | 30u);
                        ab_emit(b, 0x0F10A400u | (30u << 5) | 30u);
                        ab_emit(b, 0x4E21D800u | (30u << 5) | 30u);
                    } else {
                        ab_emit(b, 0x79C00000u | (7u << 5) | 16u);
                        ab_emit(b, 0x1E220000u | (16u << 5) | 30u);
                    }
                } else {
                    if (neon) ab_emit(b, 0x3DC00000u | (7u << 5) | 30u);
                    else ab_emit(b, 0xBD400000u | (7u << 5) | 30u);
                }
                /* bsl v31.16b, val.16b, v30.16b */
                ab_emit(b, 0x6E601C00u | (30u << 16) | ((uint32_t)val << 5) | 31u);
                val = 31;
            }

            if (ft == LAT_TYPE_U8) {
                if (neon) {
                    /* fcvtnu v30.4s, val.4s; uqxtn v30.4h, v30.4s; uqxtn v30.8b, v30.8h; str s30, [x7] */
                    ab_emit(b, 0x6E21A800u | ((uint32_t)val << 5) | 30u);
                    ab_emit(b, 0x2E614800u | (30u << 5) | 30u);
                    ab_emit(b, 0x2E214800u | (30u << 5) | 30u);
                    ab_emit(b, 0xBD000000u | (7u << 5) | 30u);
                } else {
                    /* fcvtnu v30.4s, val.4s; uqxtn v30.4h, v30.4s; uqxtn v30.8b, v30.8h; str b30, [x7] */
                    ab_emit(b, 0x6E21A800u | ((uint32_t)val << 5) | 30u);
                    ab_emit(b, 0x2E614800u | (30u << 5) | 30u);
                    ab_emit(b, 0x2E214800u | (30u << 5) | 30u);
                    ab_emit(b, 0x3D000000u | (7u << 5) | 30u);
                }
            } else if (ft == LAT_TYPE_U16) {
                ab_emit(b, 0x6E21A800u | ((uint32_t)val << 5) | 30u);
                ab_emit(b, 0x2E614800u | (30u << 5) | 30u);
                if (neon) ab_emit(b, 0xFD000000u | (7u << 5) | 30u); /* str d30, [x7] */
                else ab_emit(b, 0x7D000000u | (7u << 5) | 30u);      /* str h30, [x7] */
            } else if (ft == LAT_TYPE_I16) {
                ab_emit(b, 0x4E21A800u | ((uint32_t)val << 5) | 30u); /* fcvtns v30.4s, val.4s */
                ab_emit(b, 0x0E614800u | (30u << 5) | 30u);           /* sqxtn v30.4h, v30.4s */
                if (neon) ab_emit(b, 0xFD000000u | (7u << 5) | 30u);
                else ab_emit(b, 0x7D000000u | (7u << 5) | 30u);
            } else if (ft == LAT_TYPE_I32) {
                ab_emit(b, 0x4E21A800u | ((uint32_t)val << 5) | 30u);
                if (neon) ab_emit(b, 0x3D800000u | (7u << 5) | 30u);
                else ab_emit(b, 0xBD000000u | (7u << 5) | 30u);
            } else {
                if (neon) ab_emit(b, 0x3D800000u | (7u << 5) | (uint32_t)val); /* str q_val, [x7] */
                else ab_emit(b, 0xBD000000u | (7u << 5) | (uint32_t)val);      /* str s_val, [x7] */
            }
            break;
        }
        case LAT_OP_ADD:
        case LAT_OP_SUB:
        case LAT_OP_MUL:
        case LAT_OP_DIV:
        case LAT_OP_MIN:
        case LAT_OP_MAX: {
            int rn = map_vreg(low->reg_of[in->arg0]);
            int rm = map_vreg(low->reg_of[in->arg1]);
            uint32_t op = 0;
            if (neon) {
                if (in->op == LAT_OP_ADD) op = 0x4E20D400u;
                else if (in->op == LAT_OP_SUB) op = 0x4EA0D400u;
                else if (in->op == LAT_OP_MUL) op = 0x6E20DC00u;
                else if (in->op == LAT_OP_DIV) op = 0x6E20FC00u;
                /* fminnm/fmaxnm: a NaN operand yields the other one, like fminf/fmaxf
                 * (plain fmin/fmax would propagate the NaN) */
                else if (in->op == LAT_OP_MIN) op = 0x4EA0C400u;
                else op = 0x4E20C400u;
            } else {
                if (in->op == LAT_OP_ADD) op = 0x1E202800u;
                else if (in->op == LAT_OP_SUB) op = 0x1E203800u;
                else if (in->op == LAT_OP_MUL) op = 0x1E200800u;
                else if (in->op == LAT_OP_DIV) op = 0x1E201800u;
                else if (in->op == LAT_OP_MIN) op = 0x1E207800u; /* fminnm */
                else op = 0x1E206800u;                           /* fmaxnm */
            }
            ab_emit(b, op | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)rd);
            break;
        }
        case LAT_OP_NEG: {
            int rn = map_vreg(low->reg_of[in->arg0]);
            ab_emit(b, (neon ? 0x6EA0F800u : 0x1E214000u) | ((uint32_t)rn << 5) | (uint32_t)rd);
            break;
        }
        case LAT_OP_ABS: {
            int rn = map_vreg(low->reg_of[in->arg0]);
            ab_emit(b, (neon ? 0x4EA0F800u : 0x1E20C000u) | ((uint32_t)rn << 5) | (uint32_t)rd);
            break;
        }
        case LAT_OP_SQRT: {
            int rn = map_vreg(low->reg_of[in->arg0]);
            ab_emit(b, (neon ? 0x6EA1F800u : 0x1E21C000u) | ((uint32_t)rn << 5) | (uint32_t)rd);
            break;
        }
        case LAT_OP_ROUND_SAT: {
            /* Same fcvtn[su] + saturating narrow as the store, then widen back to f32 (4S forms
             * are fine for the scalar tail too: lane 0 carries the value) */
            int rn = map_vreg(low->reg_of[in->arg0]);
            LatScalarType ft = (LatScalarType)in->arg1;
            if (ft == LAT_TYPE_U8 || ft == LAT_TYPE_U16) {
                ab_emit(b, 0x6E21A800u | ((uint32_t)rn << 5) | 30u);     /* fcvtnu v30.4s, vn.4s */
                ab_emit(b, 0x2E614800u | (30u << 5) | 30u);              /* uqxtn v30.4h, v30.4s */
                if (ft == LAT_TYPE_U8) {
                    ab_emit(b, 0x2E214800u | (30u << 5) | 30u);          /* uqxtn v30.8b, v30.8h */
                    ab_emit(b, 0x2F08A400u | (30u << 5) | 30u);          /* uxtl v30.8h, v30.8b */
                }
                ab_emit(b, 0x2F10A400u | (30u << 5) | 30u);              /* uxtl v30.4s, v30.4h */
                ab_emit(b, 0x6E21D800u | (30u << 5) | (uint32_t)rd);     /* ucvtf vd.4s, v30.4s */
            } else if (ft == LAT_TYPE_I16) {
                ab_emit(b, 0x4E21A800u | ((uint32_t)rn << 5) | 30u);     /* fcvtns v30.4s, vn.4s */
                ab_emit(b, 0x0E614800u | (30u << 5) | 30u);              /* sqxtn v30.4h, v30.4s */
                ab_emit(b, 0x0F10A400u | (30u << 5) | 30u);              /* sxtl v30.4s, v30.4h */
                ab_emit(b, 0x4E21D800u | (30u << 5) | (uint32_t)rd);     /* scvtf vd.4s, v30.4s */
            } else if (ft == LAT_TYPE_I32) {
                ab_emit(b, 0x4E21A800u | ((uint32_t)rn << 5) | 30u);     /* fcvtns v30.4s, vn.4s */
                ab_emit(b, 0x4E21D800u | (30u << 5) | (uint32_t)rd);     /* scvtf vd.4s, v30.4s */
            } else if (rd != rn) {
                ab_emit(b, a64_mov_v16b(rd, rn));
            }
            break;
        }
        case LAT_OP_FMA: {
            int ra = map_vreg(low->reg_of[in->arg0]);
            int rb = map_vreg(low->reg_of[in->arg1]);
            int rc = map_vreg(low->reg_of[in->arg2]);
            if (neon) {
                if (rd != rc) ab_emit(b, a64_mov_v16b(rd, rc));
                ab_emit(b, 0x4E20CC00u | ((uint32_t)rb << 16) | ((uint32_t)ra << 5) | (uint32_t)rd);
            } else {
                /* fmadd sd, sa, sb, sc */
                ab_emit(b, 0x1F000000u | ((uint32_t)rb << 16) | ((uint32_t)rc << 10) | ((uint32_t)ra << 5) | (uint32_t)rd);
            }
            break;
        }
        case LAT_OP_CMP: {
            int rn = map_vreg(low->reg_of[in->arg0]);
            int rm = map_vreg(low->reg_of[in->arg1]);
            /* Use 4S vector compare for both neon and scalar (lane 0 holds 32-bit mask!) */
            if (in->arg2 == LAT_CMP_GT) {
                ab_emit(b, 0x6EA0E400u | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)rd);
            } else if (in->arg2 == LAT_CMP_GE) {
                ab_emit(b, 0x6E20E400u | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)rd);
            } else if (in->arg2 == LAT_CMP_LT) {
                ab_emit(b, 0x6EA0E400u | ((uint32_t)rn << 16) | ((uint32_t)rm << 5) | (uint32_t)rd);
            } else { /* LE */
                ab_emit(b, 0x6E20E400u | ((uint32_t)rn << 16) | ((uint32_t)rm << 5) | (uint32_t)rd);
            }
            break;
        }
        case LAT_OP_MASK_AND: {
            int rn = map_vreg(low->reg_of[in->arg0]);
            int rm = map_vreg(low->reg_of[in->arg1]);
            ab_emit(b, 0x4E201C00u | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)rd);
            break;
        }
        case LAT_OP_MASK_OR: {
            int rn = map_vreg(low->reg_of[in->arg0]);
            int rm = map_vreg(low->reg_of[in->arg1]);
            ab_emit(b, 0x4EA01C00u | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)rd);
            break;
        }
        case LAT_OP_SELECT: {
            /* bsl picks bits from its first source where the destination (the mask) is 1. The
             * mask is copied to scratch v31 first because rd may alias either value register.
             * 16B forms serve the scalar tail too: lane 0 carries the value. */
            int rmask = map_vreg(low->reg_of[in->arg0]);
            int rtrue = map_vreg(low->reg_of[in->arg1]);
            int rfalse = map_vreg(low->reg_of[in->arg2]);
            ab_emit(b, a64_mov_v16b(31, rmask));
            ab_emit(b, 0x6E601C00u | ((uint32_t)rfalse << 16) | ((uint32_t)rtrue << 5) | 31u); /* bsl v31.16b, vt, vf */
            ab_emit(b, a64_mov_v16b(rd, 31));
            break;
        }
        default: break;
    }
}

bool lat_compile_arm64(const LatLowered *low, LatCompiled *out) {
    double t0 = arm_now_us();
    memset(out, 0, sizeof(*out));

    const LatKernel *k = &low->mod->kernels[low->kernel_idx];
    const LatPlan *pl = &low->mod->plans[low->plan_idx];
    int gpu_only = lat_find_spirv_only_inst(low);
    if (gpu_only >= 0) {
        /* emit_arm_inst has no code for these; sema rejects them for CPU plans */
        fprintf(stderr, "arm64 backend error: kernel '%s' uses '%s', which only SPIR-V targets support\n",
                k->name, lat_op_name(low->insts[gpu_only].op));
        return false;
    }
    if (k->is_2d) {
        fprintf(stderr, "arm64 backend error: 2D stencil kernels are not yet supported on arm64\n");
        return false;
    }
    if (pl->block_size > 0) {
        fprintf(stderr, "arm64 backend error: block kernels are not yet supported on arm64\n");
        return false;
    }
    if (k->reduce_param_count > 0) {
        fprintf(stderr, "arm64 backend error: reductions are not yet supported on arm64\n");
        return false;
    }
    if (low->spill_count > 0) {
        fprintf(stderr, "arm64 backend error: kernel '%s' requires %d register spills (arm64 supports <= 14 live values)\n",
                k->name, low->spill_count);
        return false;
    }
    for (int p = 0; p < k->param_count; p++) {
        if (k->params[p].kind == LAT_PARAM_TABLE && pl->layouts[p] == LAT_LAYOUT_AOS) {
            fprintf(stderr, "arm64 backend error: AoS layout on parameter '%s' is not yet supported on arm64\n",
                    k->params[p].name);
            return false;
        }
    }
    bool neon = (pl->vec_mode == LAT_VEC_AVX2); /* vectorize = avx2|neon -> 4-wide NEON */

    ArmBuf b;
    ab_init(&b);

    /* adr x6, cpool (patched at end) */
    size_t adr_idx = b.len;
    ab_emit(&b, 0x10000006u);

    /* Hoist up to 8 stream pointers into x8..x15 */
    int n_hoist = low->total_streams < 8 ? low->total_streams : 8;
    for (int s = 0; s < n_hoist; s++) {
        ab_emit(&b, a64_ldr_x_uoff(8 + s, 0, s * 8));
    }

    /* Hoist loop-invariant scalars & constants (ld1r broadcasts to all 4 lanes -> valid in scalar tail too!) */
    for (int i = 0; i < low->inst_count; i++) {
        const LatInst *in = &low->insts[i];
        if (in->dead || !in->hoisted) continue;
        int rd = map_vreg(low->reg_of[i]);
        if (in->op == LAT_OP_LOAD_SCALAR) {
            ab_emit(&b, a64_add_x_imm(7, 1, (uint32_t)(in->arg0 * 4)));
            ab_emit(&b, a64_ld1r_4s(rd, 7));
        } else if (in->op == LAT_OP_CONST_F32) {
            int cidx = ab_add_f32(&b, in->imm_f32);
            ab_emit(&b, a64_add_x_imm(7, 6, (uint32_t)(cidx * 4)));
            ab_emit(&b, a64_ld1r_4s(rd, 7));
        }
    }

    /* x4 = 0 (idx) */
    ab_emit(&b, 0xD2800004u); /* movz x4, #0 */

    if (neon) {
        /* x5 = x3 & ~3 (and x5, x3, #0xfffffffffffffffc: N=1, immr=62, imms=61) */
        ab_emit(&b, 0x927EF465u);
        ab_emit(&b, a64_cmp_x(4, 5));
        size_t skip_vec = b.len;
        ab_emit(&b, 0); /* b.ge tail */

        size_t vec_top = b.len;
        for (int i = 0; i < low->inst_count; i++) emit_arm_inst(&b, low, i, true);
        ab_emit(&b, a64_add_x_imm(4, 4, 4));
        ab_emit(&b, a64_cmp_x(4, 5));
        ab_emit(&b, a64_b_cond(0xB, (int32_t)vec_top - (int32_t)b.len)); /* b.lt vec_top */

        if (b.oom) { free(b.words); return false; }
        b.words[skip_vec] = a64_b_cond(0xA, (int32_t)b.len - (int32_t)skip_vec); /* b.ge */
    }

    /* Scalar tail loop: while x4 < x3 */
    ab_emit(&b, a64_cmp_x(4, 3));
    size_t skip_tail = b.len;
    ab_emit(&b, 0); /* b.ge done */

    size_t tail_top = b.len;
    for (int i = 0; i < low->inst_count; i++) emit_arm_inst(&b, low, i, false);
    ab_emit(&b, a64_add_x_imm(4, 4, 1));
    ab_emit(&b, a64_cmp_x(4, 3));
    ab_emit(&b, a64_b_cond(0xB, (int32_t)tail_top - (int32_t)b.len));

    if (b.oom) { free(b.words); return false; }
    b.words[skip_tail] = a64_b_cond(0xA, (int32_t)b.len - (int32_t)skip_tail);

    /* ret */
    ab_emit(&b, 0xD65F03C0u);

    /* Constant pool right after ret (4-byte aligned naturally!) */
    size_t cpool_idx = b.len;
    if (b.oom) { free(b.words); return false; }
    b.words[adr_idx] = a64_adr(6, (int32_t)((cpool_idx - adr_idx) * 4));
    for (int i = 0; i < b.const_count; i++) ab_emit(&b, b.consts[i]);

    if (b.oom) { free(b.words); return false; }
    out->code_size = b.len * 4;
    out->code = (uint8_t *)malloc(out->code_size);
    if (!out->code) { free(b.words); return false; }
    memcpy(out->code, b.words, out->code_size);
    out->mmap_size = 0; /* heap-allocated, not mmap'd */
    out->fn = NULL;
    out->compile_us = arm_now_us() - t0;
    free(b.words);
    return true;
}

static uint32_t a64_mul_x(int rd, int rn, int rm) {
    return 0x9B007C00u | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)rd;
}
static uint32_t a64_lsl_x_imm(int rd, int rm, int shift) {
    /* orr xd, xzr, xm, lsl #shift */
    return 0xAA0003E0u | ((uint32_t)rm << 16) | (((uint32_t)shift & 0x3Fu) << 10) | (uint32_t)rd;
}
static uint32_t a64_ext_16b(int rd, int rn, int rm, int imm4) {
    return 0x6E000000u | ((uint32_t)rm << 16) | (((uint32_t)imm4 & 0xFu) << 11) | ((uint32_t)rn << 5) | (uint32_t)rd;
}
static void emit_neon_semiring_step(ArmBuf *b, int add_op, int mul_op, bool vec) {
    if (vec) {
        if (add_op == 0 && mul_op == 0) {
            ab_emit(b, 0x4E20CC00u | (2u << 16) | (1u << 5) | 0u); /* fmla v0.4s, v1.4s, v2.4s */
        } else {
            uint32_t mop = (mul_op == 0) ? 0x6E20DC00u : 0x4E20D400u; /* fmul / fadd v3.4s, v1.4s, v2.4s */
            ab_emit(b, mop | (2u << 16) | (1u << 5) | 3u);
            uint32_t aop = (add_op == 0) ? 0x4E20D400u : (add_op == 1) ? 0x4EA0F400u : 0x4E20F400u;
            ab_emit(b, aop | (3u << 16) | (0u << 5) | 0u); /* fadd/fmin/fmax v0.4s, v0.4s, v3.4s */
        }
    } else {
        if (add_op == 0 && mul_op == 0) {
            ab_emit(b, 0x1F000000u | (2u << 16) | (0u << 10) | (1u << 5) | 0u); /* fmadd s0, s1, s2, s0 */
        } else {
            uint32_t mop = (mul_op == 0) ? 0x1E200800u : 0x1E202800u; /* fmul / fadd s3, s1, s2 */
            ab_emit(b, mop | (2u << 16) | (1u << 5) | 3u);
            uint32_t aop = (add_op == 0) ? 0x1E202800u : (add_op == 1) ? 0x1E205800u : 0x1E204800u;
            ab_emit(b, aop | (3u << 16) | (0u << 5) | 0u); /* fadd/fmin/fmax s0, s0, s3 */
        }
    }
}

/* Direct AArch64 + NEON 128-bit semiring contraction:
 * AAPCS64: void fn(float *C [x0], const float *A [x1], const float *B [x2], int64_t M [x3], int64_t N [x4], int64_t K [x5]) */
bool lat_emit_arm64_contract_mem(int add_op, int mul_op, uint8_t **out_buf, size_t *out_bytes) {
    ArmBuf b;
    ab_init(&b);
    if (b.oom) return false;
    uint32_t zbits = (add_op == 0) ? 0x00000000u : (add_op == 1) ? 0x7F800000u : 0xFF800000u;
    float zf; memcpy(&zf, &zbits, 4);
    (void)ab_add_f32(&b, zf);

    size_t adr_idx = b.len;
    ab_emit(&b, 0); /* adr x6, cpool */
    ab_emit(&b, 0x927EF48Au); /* and x10, x4, #~3 */
    ab_emit(&b, a64_lsl_x_imm(14, 4, 2)); /* x14 = N * 4 (B row stride) */
    ab_emit(&b, 0xD2800007u); /* movz x7, #0 (i = 0) */

    /* Row loop: while (i < M) */
    ab_emit(&b, a64_cmp_x(7, 3));
    size_t skip_i = b.len; ab_emit(&b, 0);
    size_t top_i = b.len;

    ab_emit(&b, a64_mul_x(11, 7, 4)); /* x11 = i * N */
    ab_emit(&b, a64_add_x_lsl(11, 0, 11, 2)); /* x11 = C + i*N*4 */
    ab_emit(&b, a64_mul_x(12, 7, 5)); /* x12 = i * K */
    ab_emit(&b, a64_add_x_lsl(12, 1, 12, 2)); /* x12 = A + i*K*4 */

    /* Vector column loop: j = 0; while (j < (N & ~3)) */
    ab_emit(&b, 0xD2800008u); /* movz x8, #0 (j = 0) */
    ab_emit(&b, a64_cmp_x(8, 10));
    size_t skip_jv = b.len; ab_emit(&b, 0);
    size_t top_jv = b.len;

    ab_emit(&b, a64_ld1r_4s(0, 6)); /* v0.4s = semiring zero */
    ab_emit(&b, a64_add_x_lsl(13, 2, 8, 2)); /* x13 = B + j*4 */
    ab_emit(&b, 0xD2800009u); /* movz x9, #0 (k = 0) */
    ab_emit(&b, a64_cmp_x(9, 5));
    size_t skip_kv = b.len; ab_emit(&b, 0);
    size_t top_kv = b.len;
    ab_emit(&b, a64_add_x_lsl(15, 12, 9, 2)); /* x15 = A_row + k*4 */
    ab_emit(&b, a64_ld1r_4s(1, 15)); /* v1.4s = bcast(A[i,k]) */
    ab_emit(&b, 0x3DC00000u | (13u << 5) | 2u); /* ldr q2, [x13] */
    emit_neon_semiring_step(&b, add_op, mul_op, true);
    ab_emit(&b, a64_add_x_lsl(13, 13, 14, 0)); /* x13 += N*4 */
    ab_emit(&b, a64_add_x_imm(9, 9, 1));
    ab_emit(&b, a64_cmp_x(9, 5));
    ab_emit(&b, a64_b_cond(0xB, (int32_t)top_kv - (int32_t)b.len));
    if (!b.oom) b.words[skip_kv] = a64_b_cond(0xA, (int32_t)b.len - (int32_t)skip_kv);

    ab_emit(&b, a64_add_x_lsl(15, 11, 8, 2)); /* x15 = C_row + j*4 */
    ab_emit(&b, 0x3D800000u | (15u << 5) | 0u); /* str q0, [x15] */
    ab_emit(&b, a64_add_x_imm(8, 8, 4));
    ab_emit(&b, a64_cmp_x(8, 10));
    ab_emit(&b, a64_b_cond(0xB, (int32_t)top_jv - (int32_t)b.len));
    if (!b.oom) b.words[skip_jv] = a64_b_cond(0xA, (int32_t)b.len - (int32_t)skip_jv);

    /* Scalar column tail: while (j < N) */
    ab_emit(&b, a64_cmp_x(8, 4));
    size_t skip_js = b.len; ab_emit(&b, 0);
    size_t top_js = b.len;

    ab_emit(&b, 0xBD400000u | (6u << 5) | 0u); /* ldr s0, [x6] */
    ab_emit(&b, a64_add_x_lsl(13, 2, 8, 2)); /* x13 = B + j*4 */
    ab_emit(&b, 0xD2800009u); /* movz x9, #0 (k = 0) */
    ab_emit(&b, a64_cmp_x(9, 5));
    size_t skip_ks = b.len; ab_emit(&b, 0);
    size_t top_ks = b.len;
    ab_emit(&b, a64_add_x_lsl(15, 12, 9, 2));
    ab_emit(&b, 0xBD400000u | (15u << 5) | 1u); /* ldr s1, [x15] */
    ab_emit(&b, 0xBD400000u | (13u << 5) | 2u); /* ldr s2, [x13] */
    emit_neon_semiring_step(&b, add_op, mul_op, false);
    ab_emit(&b, a64_add_x_lsl(13, 13, 14, 0));
    ab_emit(&b, a64_add_x_imm(9, 9, 1));
    ab_emit(&b, a64_cmp_x(9, 5));
    ab_emit(&b, a64_b_cond(0xB, (int32_t)top_ks - (int32_t)b.len));
    if (!b.oom) b.words[skip_ks] = a64_b_cond(0xA, (int32_t)b.len - (int32_t)skip_ks);

    ab_emit(&b, a64_add_x_lsl(15, 11, 8, 2));
    ab_emit(&b, 0xBD000000u | (15u << 5) | 0u); /* str s0, [x15] */
    ab_emit(&b, a64_add_x_imm(8, 8, 1));
    ab_emit(&b, a64_cmp_x(8, 4));
    ab_emit(&b, a64_b_cond(0xB, (int32_t)top_js - (int32_t)b.len));
    if (!b.oom) b.words[skip_js] = a64_b_cond(0xA, (int32_t)b.len - (int32_t)skip_js);

    ab_emit(&b, a64_add_x_imm(7, 7, 1));
    ab_emit(&b, a64_cmp_x(7, 3));
    ab_emit(&b, a64_b_cond(0xB, (int32_t)top_i - (int32_t)b.len));
    if (!b.oom) b.words[skip_i] = a64_b_cond(0xA, (int32_t)b.len - (int32_t)skip_i);

    ab_emit(&b, 0xD65F03C0u); /* ret */
    size_t cpool_idx = b.len;
    if (!b.oom) b.words[adr_idx] = a64_adr(6, (int32_t)((cpool_idx - adr_idx) * 4));
    for (int i = 0; i < b.const_count; i++) ab_emit(&b, b.consts[i]);

    if (b.oom) { free(b.words); return false; }
    *out_bytes = b.len * 4;
    *out_buf = (uint8_t *)malloc(*out_bytes);
    if (!*out_buf) { free(b.words); return false; }
    memcpy(*out_buf, b.words, *out_bytes);
    free(b.words);
    return true;
}


/* Direct AArch64 + NEON 128-bit Hillis-Steele inclusive prefix scan:
 * AAPCS64: void fn(float *out [x0], const float *in [x1], int64_t N [x2]) */
bool lat_emit_arm64_scan_mem(int op, uint8_t **out_buf, size_t *out_bytes) {
    ArmBuf b;
    ab_init(&b);
    if (b.oom) return false;
    uint32_t zbits = (op == 0) ? 0x00000000u : (op == 1) ? 0x7F800000u : 0xFF800000u;
    float zf; memcpy(&zf, &zbits, 4);
    (void)ab_add_f32(&b, zf);

    uint32_t vop = (op == 0) ? 0x4E20D400u : (op == 1) ? 0x4EA0F400u : 0x4E20F400u; /* fadd/fmin/fmax .4s */
    uint32_t sop = (op == 0) ? 0x1E202800u : (op == 1) ? 0x1E205800u : 0x1E204800u; /* fadd/fmin/fmax s */

    size_t adr_idx = b.len;
    ab_emit(&b, 0); /* adr x6, cpool */
    ab_emit(&b, a64_ld1r_4s(0, 6)); /* v0.4s = running carry */
    ab_emit(&b, a64_ld1r_4s(3, 6)); /* v3.4s = monoid identity */
    ab_emit(&b, 0xD2800004u); /* movz x4, #0 (i = 0) */
    ab_emit(&b, 0x927EF445u); /* and x5, x2, #~3 */

    /* 4-wide NEON Hillis-Steele loop */
    ab_emit(&b, a64_cmp_x(4, 5));
    size_t skip_v = b.len; ab_emit(&b, 0);
    size_t top_v = b.len;
    ab_emit(&b, a64_add_x_lsl(7, 1, 4, 2));
    ab_emit(&b, 0x3DC00000u | (7u << 5) | 1u); /* ldr q1, [x7] */
    ab_emit(&b, a64_ext_16b(2, 3, 1, 12));     /* v2 = [id, a0, a1, a2] */
    ab_emit(&b, vop | (2u << 16) | (1u << 5) | 1u);
    ab_emit(&b, a64_ext_16b(2, 3, 1, 8));      /* v2 = [id, id, a0, a0⊕a1] */
    ab_emit(&b, vop | (2u << 16) | (1u << 5) | 1u);
    ab_emit(&b, vop | (0u << 16) | (1u << 5) | 1u); /* v1 = v1 ⊕ carry */
    ab_emit(&b, a64_add_x_lsl(7, 0, 4, 2));
    ab_emit(&b, 0x3D800000u | (7u << 5) | 1u); /* str q1, [x7] */
    ab_emit(&b, 0x4E1C0400u | (1u << 5) | 0u); /* dup v0.4s, v1.s[3] */
    ab_emit(&b, a64_add_x_imm(4, 4, 4));
    ab_emit(&b, a64_cmp_x(4, 5));
    ab_emit(&b, a64_b_cond(0xB, (int32_t)top_v - (int32_t)b.len));
    if (!b.oom) b.words[skip_v] = a64_b_cond(0xA, (int32_t)b.len - (int32_t)skip_v);

    /* Scalar tail loop: while (i < N) */
    ab_emit(&b, a64_cmp_x(4, 2));
    size_t skip_s = b.len; ab_emit(&b, 0);
    size_t top_s = b.len;
    ab_emit(&b, a64_add_x_lsl(7, 1, 4, 2));
    ab_emit(&b, 0xBD400000u | (7u << 5) | 1u); /* ldr s1, [x7] */
    ab_emit(&b, sop | (1u << 16) | (0u << 5) | 0u); /* s0 = s0 ⊕ s1 */
    ab_emit(&b, a64_add_x_lsl(7, 0, 4, 2));
    ab_emit(&b, 0xBD000000u | (7u << 5) | 0u); /* str s0, [x7] */
    ab_emit(&b, a64_add_x_imm(4, 4, 1));
    ab_emit(&b, a64_cmp_x(4, 2));
    ab_emit(&b, a64_b_cond(0xB, (int32_t)top_s - (int32_t)b.len));
    if (!b.oom) b.words[skip_s] = a64_b_cond(0xA, (int32_t)b.len - (int32_t)skip_s);

    ab_emit(&b, 0xD65F03C0u); /* ret */
    size_t cpool_idx = b.len;
    if (!b.oom) b.words[adr_idx] = a64_adr(6, (int32_t)((cpool_idx - adr_idx) * 4));
    for (int i = 0; i < b.const_count; i++) ab_emit(&b, b.consts[i]);

    if (b.oom) { free(b.words); return false; }
    *out_bytes = b.len * 4;
    *out_buf = (uint8_t *)malloc(*out_bytes);
    if (!*out_buf) { free(b.words); return false; }
    memcpy(*out_buf, b.words, *out_bytes);
    free(b.words);
    return true;
}

/* SVE encodings used by the contraction below (checked against llvm-mc -mattr=+sve) */
static uint32_t sve_whilelt_s(int pd, int xn, int xm) {        /* whilelt pd.s, xn, xm */
    return 0x25A01400u | ((uint32_t)xm << 16) | ((uint32_t)xn << 5) | (uint32_t)pd;
}
static uint32_t sve_ld1rw(int zt, int pg, int xn) {            /* ld1rw {zt.s}, pg/z, [xn] */
    return 0x8540C000u | ((uint32_t)pg << 10) | ((uint32_t)xn << 5) | (uint32_t)zt;
}
static uint32_t sve_ld1w(int zt, int pg, int xn) {             /* ld1w {zt.s}, pg/z, [xn] */
    return 0xA540A000u | ((uint32_t)pg << 10) | ((uint32_t)xn << 5) | (uint32_t)zt;
}
static uint32_t sve_st1w_lsl2(int zt, int pg, int xn, int xm) { /* st1w {zt.s}, pg, [xn, xm, lsl #2] */
    return 0xE5404000u | ((uint32_t)xm << 16) | ((uint32_t)pg << 10) | ((uint32_t)xn << 5) | (uint32_t)zt;
}
static uint32_t sve_incw(int xd) { return 0x04B0E3E0u | (uint32_t)xd; } /* incw xd */

/* One k step of the SVE contraction: z0 = z0 (+) (z1 (*) z2) on the lanes of p0 */
static void emit_sve_semiring_step(ArmBuf *b, int add_op, int mul_op) {
    if (add_op == 0 && mul_op == 0) {
        ab_emit(b, 0x65A20020u);                                  /* fmla z0.s, p0/m, z1.s, z2.s */
        return;
    }
    ab_emit(b, mul_op == 0 ? 0x65820823u : 0x65820023u);          /* fmul|fadd z3.s, z1.s, z2.s */
    ab_emit(b, add_op == 0 ? 0x65808060u                          /* fadd z0.s, p0/m, z0.s, z3.s */
             : add_op == 1 ? 0x65878060u                          /* fmin */
             :               0x65868060u);                        /* fmax */
}

/* SVE semiring contraction, vector-length agnostic: whilelt-predicated column blocks, so no
 * scalar tail. Same ABI and semantics as lat_emit_arm64_contract_mem:
 * AAPCS64: void fn(float *C [x0], const float *A [x1], const float *B [x2], int64_t M [x3], int64_t N [x4], int64_t K [x5]) */
bool lat_emit_arm64_sve_contract_mem(int add_op, int mul_op, uint8_t **out_buf, size_t *out_bytes) {
    ArmBuf b;
    ab_init(&b);
    if (b.oom) return false;
    uint32_t zbits = (add_op == 0) ? 0x00000000u : (add_op == 1) ? 0x7F800000u : 0xFF800000u;
    float zf; memcpy(&zf, &zbits, 4);
    (void)ab_add_f32(&b, zf);

    size_t adr_idx = b.len;
    ab_emit(&b, 0);                                   /* adr x6, cpool (semiring zero) */
    ab_emit(&b, 0xD2800007u);                         /* movz x7, #0 (i = 0) */
    size_t top_i = b.len;
    ab_emit(&b, a64_cmp_x(7, 3));
    size_t exit_i = b.len; ab_emit(&b, 0);            /* b.ge done */
    ab_emit(&b, a64_mul_x(11, 7, 4));
    ab_emit(&b, a64_add_x_lsl(11, 0, 11, 2));         /* x11 = C + i*N*4 */
    ab_emit(&b, a64_mul_x(12, 7, 5));
    ab_emit(&b, a64_add_x_lsl(12, 1, 12, 2));         /* x12 = A + i*K*4 */
    ab_emit(&b, 0xD2800008u);                         /* movz x8, #0 (j = 0) */

    size_t top_j = b.len;
    ab_emit(&b, sve_whilelt_s(0, 8, 4));              /* p0 = lanes j .. min(j + VL, N) */
    size_t exit_j = b.len; ab_emit(&b, 0);            /* b.none next_i */
    ab_emit(&b, sve_ld1rw(0, 0, 6));                  /* z0 = semiring zero */
    ab_emit(&b, a64_add_x_lsl(13, 2, 8, 2));          /* x13 = B + j*4 */
    ab_emit(&b, 0xD2800009u);                         /* movz x9, #0 (k = 0) */
    size_t top_k = b.len;
    ab_emit(&b, a64_cmp_x(9, 5));
    size_t exit_k = b.len; ab_emit(&b, 0);            /* b.ge store */
    ab_emit(&b, a64_add_x_lsl(15, 12, 9, 2));
    ab_emit(&b, sve_ld1rw(1, 0, 15));                 /* z1 = broadcast A[i,k] */
    ab_emit(&b, sve_ld1w(2, 0, 13));                  /* z2 = B[k, j ..] */
    emit_sve_semiring_step(&b, add_op, mul_op);
    ab_emit(&b, a64_add_x_lsl(13, 13, 4, 2));         /* x13 += N*4 (next B row) */
    ab_emit(&b, a64_add_x_imm(9, 9, 1));
    ab_emit(&b, 0x14000000u | ((uint32_t)((int32_t)top_k - (int32_t)b.len) & 0x3FFFFFFu)); /* b top_k */
    if (!b.oom) b.words[exit_k] = a64_b_cond(0xA, (int32_t)b.len - (int32_t)exit_k);
    ab_emit(&b, sve_st1w_lsl2(0, 0, 11, 8));          /* C[i, j ..] = z0 */
    ab_emit(&b, sve_incw(8));                         /* j += VL */
    ab_emit(&b, 0x14000000u | ((uint32_t)((int32_t)top_j - (int32_t)b.len) & 0x3FFFFFFu)); /* b top_j */
    if (!b.oom) b.words[exit_j] = a64_b_cond(0x0, (int32_t)b.len - (int32_t)exit_j); /* b.none = b.eq */

    ab_emit(&b, a64_add_x_imm(7, 7, 1));
    ab_emit(&b, 0x14000000u | ((uint32_t)((int32_t)top_i - (int32_t)b.len) & 0x3FFFFFFu)); /* b top_i */
    if (!b.oom) b.words[exit_i] = a64_b_cond(0xA, (int32_t)b.len - (int32_t)exit_i);
    ab_emit(&b, 0xD65F03C0u);                         /* ret */
    size_t cpool_idx = b.len;
    if (!b.oom) b.words[adr_idx] = a64_adr(6, (int32_t)((cpool_idx - adr_idx) * 4));
    for (int i = 0; i < b.const_count; i++) ab_emit(&b, b.consts[i]);

    if (b.oom) { free(b.words); return false; }
    *out_bytes = b.len * 4;
    *out_buf = (uint8_t *)malloc(*out_bytes);
    if (!*out_buf) { free(b.words); return false; }
    memcpy(*out_buf, b.words, *out_bytes);
    free(b.words);
    return true;
}

/*
 * ARMv9 SME (sum, mul) contraction: FMOPA outer products into ZA tile za0, one SVL x SVL tile of C
 * at a time. FMOPA wants a column of A, which is strided, and gathers are not allowed in
 * streaming mode, so each SVL x SVL block of A is loaded row by row into the horizontal slices
 * of za1 and read back a column at a time from its vertical slices. Rows/columns past M, N, K are
 * masked by whilelt predicates (p1 rows, p2 columns of B/C, p3 columns of A); K = 0 stores the
 * zeroed tile. smstart zeroes the vector registers, so the callee-saved d8-d15 are spilled
 * around it. Same ABI as lat_emit_arm64_contract_mem:
 * AAPCS64: void fn(float *C [x0], const float *A [x1], const float *B [x2], int64_t M [x3], int64_t N [x4], int64_t K [x5])
 * Encoded with llvm-mc -mattr=+sme; verified under qemu-aarch64 -cpu max (regress/arm64).
 */
bool lat_emit_arm64_sme_contract_mem(uint8_t **out_buf, size_t *out_bytes) {
    static const uint32_t words[] = {
        0x6DBC27E8u, /*   0: stp d8, d9, [sp, #-0x40]! */
        0x6D012FEAu, /*   4: stp d10, d11, [sp, #0x10] */
        0x6D0237ECu, /*   8: stp d12, d13, [sp, #0x20] */
        0x6D033FEEu, /*   c: stp d14, d15, [sp, #0x30] */
        0xD503477Fu, /*  10: smstart */
        0x04A0E3E6u, /*  14: cntw x6 */
        0xD2800007u, /*  18: mov x7, #0x0 */
        0xEB0300FFu, /*  1c: cmp x7, x3 */
        0x5400066Au, /*  20: b.ge Ldone */
        0x25A314E1u, /*  24: whilelt p1.s, x7, x3 */
        0xCB07006Au, /*  28: sub x10, x3, x7 */
        0xEB06015Fu, /*  2c: cmp x10, x6 */
        0x9A86B14Au, /*  30: csel x10, x10, x6, lt */
        0xD2800008u, /*  34: mov x8, #0x0 */
        0x25A41502u, /*  38: whilelt p2.s, x8, x4 */
        0x54000540u, /*  3c: b.eq Lnext_i */
        0xC0080011u, /*  40: zero {za0.s} */
        0xD2800009u, /*  44: mov x9, #0x0 */
        0xEB05013Fu, /*  48: cmp x9, x5 */
        0x5400036Au, /*  4c: b.ge Lstore */
        0x25A51523u, /*  50: whilelt p3.s, x9, x5 */
        0xCB0900ABu, /*  54: sub x11, x5, x9 */
        0xEB06017Fu, /*  58: cmp x11, x6 */
        0x9A86B16Bu, /*  5c: csel x11, x11, x6, lt */
        0x5280000Cu, /*  60: mov w12, #0x0 */
        0x9B057CEEu, /*  64: mul x14, x7, x5 */
        0x8B0901CEu, /*  68: add x14, x14, x9 */
        0x8B0E082Eu, /*  6c: add x14, x1, x14, lsl #2 */
        0xE09F0DC4u, /*  70: ld1w {za1h.s[w12, 0]}, p3/z, [x14] */
        0x8B0509CEu, /*  74: add x14, x14, x5, lsl #2 */
        0x1100058Cu, /*  78: add w12, w12, #0x1 */
        0xEB0A019Fu, /*  7c: cmp x12, x10 */
        0x54FFFF8Bu, /*  80: b.lt Lload */
        0x5280000Du, /*  84: mov w13, #0x0 */
        0x9B047D2Fu, /*  88: mul x15, x9, x4 */
        0x8B0801EFu, /*  8c: add x15, x15, x8 */
        0x8B0F084Fu, /*  90: add x15, x2, x15, lsl #2 */
        0xC082A480u, /*  94: mov z0.s, p1/m, za1v.s[w13, 0] */
        0xA540A9E1u, /*  98: ld1w { z1.s }, p2/z, [x15] */
        0x80814400u, /*  9c: fmopa za0.s, p1/m, p2/m, z0.s, z1.s */
        0x8B0409EFu, /*  a0: add x15, x15, x4, lsl #2 */
        0x110005ADu, /*  a4: add w13, w13, #0x1 */
        0xEB0B01BFu, /*  a8: cmp x13, x11 */
        0x54FFFF4Bu, /*  ac: b.lt Lkk */
        0x8B060129u, /*  b0: add x9, x9, x6 */
        0x17FFFFE5u, /*  b4: b Lk */
        0x5280000Cu, /*  b8: mov w12, #0x0 */
        0x9B047CEEu, /*  bc: mul x14, x7, x4 */
        0x8B0801CEu, /*  c0: add x14, x14, x8 */
        0x8B0E080Eu, /*  c4: add x14, x0, x14, lsl #2 */
        0xE0BF09C0u, /*  c8: st1w {za0h.s[w12, 0]}, p2, [x14] */
        0x8B0409CEu, /*  cc: add x14, x14, x4, lsl #2 */
        0x1100058Cu, /*  d0: add w12, w12, #0x1 */
        0xEB0A019Fu, /*  d4: cmp x12, x10 */
        0x54FFFF8Bu, /*  d8: b.lt Lst */
        0x8B060108u, /*  dc: add x8, x8, x6 */
        0x17FFFFD6u, /*  e0: b Lj */
        0x8B0600E7u, /*  e4: add x7, x7, x6 */
        0x17FFFFCDu, /*  e8: b Li */
        0xD503467Fu, /*  ec: smstop */
        0x6D433FEEu, /*  f0: ldp d14, d15, [sp, #0x30] */
        0x6D4237ECu, /*  f4: ldp d12, d13, [sp, #0x20] */
        0x6D412FEAu, /*  f8: ldp d10, d11, [sp, #0x10] */
        0x6CC427E8u, /*  fc: ldp d8, d9, [sp], #0x40 */
        0xD65F03C0u, /* 100: ret */
    };
    *out_bytes = sizeof(words);
    *out_buf = (uint8_t *)malloc(*out_bytes);
    if (!*out_buf) return false;
    memcpy(*out_buf, words, *out_bytes);
    return true;
}
