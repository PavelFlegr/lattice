#define _GNU_SOURCE
#include "lattice.h"

#include <float.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>

/*
 * Direct x86-64 Machine Code Emitter (Scalar AVX + 8-wide AVX2 + FMA)
 *
 * Features:
 *   - Loop-invariant code motion (LICM): scalar/const values pinned in ymm0..H-1,
 *     hot stream base pointers pinned in r8, r9, r10, rdi, rsi, rdx.
 *   - Branchless predicated stores & reductions via vcmpps + vblendvps.
 *   - Vectorized reductions (sum/min/max) with horizontal AVX2 fold + scalar tail.
 *   - Register-bank interleaved unrolling (1/2/4) for ILP.
 *
 * Calling convention (System V AMD64):
 *   rdi -> r12        : float **streams
 *   rsi -> r13        : const float *scalars
 *   rdx -> [rbp - 48] : float *reductions
 *   rcx -> r14        : int64_t count
 *   rbx               : loop index (0 .. count)
 *   r15               : main loop limit (count & ~(step - 1))
 *   r11               : pointer to in-code 32-bit float constant pool
 */

enum {
    RAX = 0, RCX = 1, RDX = 2, RBX = 3,
    RSP = 4, RBP = 5, RSI = 6, RDI = 7,
    R8  = 8, R9  = 9, R10 = 10, R11 = 11,
    R12 = 12, R13 = 13, R14 = 14, R15 = 15
};

/* Constant pool reserved slots */
enum {
    CPOOL_SIGN_MASK = 0, /* 0x80000000 (-0.0f) */
    CPOOL_ABS_MASK  = 1, /* 0x7FFFFFFF */
    CPOOL_ZERO      = 2, /* 0.0f (sum identity) */
    CPOOL_POS_INF   = 3, /* +FLT_MAX (min identity) */
    CPOOL_NEG_INF   = 4, /* -FLT_MAX (max identity) */
    CPOOL_FIRST_LIT = 5,
};

typedef struct {
    uint8_t *buf;
    size_t len;
    size_t cap;
    bool oom;

    uint32_t consts[2048];
    int const_count;

    /* Emit vmovntps for f32 SoA stores. Only set while emitting the stream_store main loop that
     * runs after a runtime check that every non-temporal output address is 32-byte aligned. */
    bool nontemporal_stores;

    bool return_thunk;  /* see emit_ret */
    size_t return_thunk_jmps[LAT_MAX_RETURN_THUNK_JMPS];
    int return_thunk_jmp_count;
    /* Prologue/epilogue stack effects, so object writers can describe the frame */
    LatUnwindOp unwind_ops[LAT_MAX_KERNEL_UNWIND_OPS];
    int unwind_op_count;
} CodeBuf;

static uint32_t f32_bits(float f) {
    uint32_t b;
    memcpy(&b, &f, 4);
    return b;
}

static void cb_init(CodeBuf *cb) {
    cb->cap = 4096;
    cb->buf = (uint8_t *)malloc(cb->cap);
    cb->len = 0;
    cb->oom = (cb->buf == NULL);
    cb->consts[CPOOL_SIGN_MASK] = 0x80000000u;
    cb->consts[CPOOL_ABS_MASK]  = 0x7FFFFFFFu;
    cb->consts[CPOOL_ZERO]      = f32_bits(0.0f);
    cb->consts[CPOOL_POS_INF]   = f32_bits(FLT_MAX);
    cb->consts[CPOOL_NEG_INF]   = f32_bits(-FLT_MAX);
    cb->const_count = CPOOL_FIRST_LIT;
    cb->nontemporal_stores = false;
    cb->return_thunk = false;
    cb->return_thunk_jmp_count = 0;
    cb->unwind_op_count = 0;
}

/* Record the frame effect of the instruction just emitted */
static void cb_unwind(CodeBuf *cb, LatUnwindKind kind, int reg, int32_t value) {
    if (cb->unwind_op_count >= LAT_MAX_KERNEL_UNWIND_OPS) { cb->oom = true; return; }
    LatUnwindOp *op = &cb->unwind_ops[cb->unwind_op_count++];
    op->text_offset = cb->len;
    op->kind = (uint8_t)kind;
    op->reg = (uint8_t)reg;
    op->value = value;
}

static void cb_copy_unwind(const CodeBuf *cb, LatCompiled *out) {
    memcpy(out->unwind_ops, cb->unwind_ops, (size_t)cb->unwind_op_count * sizeof(LatUnwindOp));
    out->unwind_op_count = cb->unwind_op_count;
}

static void cb_ensure(CodeBuf *cb, size_t extra) {
    if (cb->oom) return;
    if (cb->len + extra > cb->cap) {
        size_t ncap = cb->cap * 2;
        while (ncap < cb->len + extra) ncap *= 2;
        uint8_t *nb = (uint8_t *)realloc(cb->buf, ncap);
        if (!nb) { cb->oom = true; return; }
        cb->buf = nb;
        cb->cap = ncap;
    }
}

static void emit8(CodeBuf *cb, uint8_t v) {
    cb_ensure(cb, 1);
    if (!cb->oom) cb->buf[cb->len++] = v;
}

static void emit32(CodeBuf *cb, uint32_t v) {
    cb_ensure(cb, 4);
    if (!cb->oom) {
        memcpy(cb->buf + cb->len, &v, 4);
        cb->len += 4;
    }
}

/* `ret`, or for --return-thunk `jmp __x86_return_thunk` with a zero rel32 whose offset is
 * recorded for the caller to relocate */
static void emit_ret(CodeBuf *cb) {
    if (!cb->return_thunk) {
        emit8(cb, 0xC3);
        return;
    }
    emit8(cb, 0xE9);
    if (cb->return_thunk_jmp_count >= LAT_MAX_RETURN_THUNK_JMPS) cb->oom = true;
    else cb->return_thunk_jmps[cb->return_thunk_jmp_count++] = cb->len;
    emit32(cb, 0);
}

/* Hand the recorded return-thunk jumps to the caller */
static void copy_return_thunk_jmps(LatCompiled *out, const CodeBuf *cb) {
    out->return_thunk_jmp_count = cb->return_thunk_jmp_count;
    for (int i = 0; i < cb->return_thunk_jmp_count; i++) out->return_thunk_jmps[i] = cb->return_thunk_jmps[i];
}

static void patch32(CodeBuf *cb, size_t offset, int32_t val) {
    if (!cb->oom && offset + 4 <= cb->len) {
        memcpy(cb->buf + offset, &val, 4);
    }
}

static int add_const_f32(CodeBuf *cb, float f) {
    uint32_t bits = f32_bits(f);
    for (int i = CPOOL_ZERO; i < cb->const_count; i++) {
        if (cb->consts[i] == bits) return i;
    }
    if (cb->const_count < 2048) {
        int idx = cb->const_count++;
        cb->consts[idx] = bits;
        return idx;
    }
    cb->oom = true;
    return CPOOL_ZERO;
}

static void emit_rex(CodeBuf *cb, int w, int r, int x, int b) {
    uint8_t rex = 0x40 | ((w & 1) << 3) | ((r & 1) << 2) | ((x & 1) << 1) | (b & 1);
    if (rex != 0x40) emit8(cb, rex);
}

static void emit_vex3(CodeBuf *cb, int r_reg, int x_reg, int b_reg,
                      int mmmmm, int w, int vvvv, int L, int pp) {
    int R = (r_reg >> 3) & 1;
    int X = (x_reg >> 3) & 1;
    int B = (b_reg >> 3) & 1;
    emit8(cb, 0xC4);
    emit8(cb, (uint8_t)(((R ^ 1) << 7) | ((X ^ 1) << 6) | ((B ^ 1) << 5) | (mmmmm & 0x1F)));
    emit8(cb, (uint8_t)(((w & 1) << 7) | (((vvvv ^ 0xF) & 0xF) << 3) | ((L & 1) << 2) | (pp & 3)));
}

static void emit_modrm_base_disp32(CodeBuf *cb, int reg, int base, int32_t disp) {
    int b_low = base & 7;
    emit8(cb, (uint8_t)(0x80 | ((reg & 7) << 3) | b_low));
    if (b_low == RSP) emit8(cb, 0x24);
    emit32(cb, (uint32_t)disp);
}

static void emit_modrm_sib_disp32(CodeBuf *cb, int reg, int base, int index, int scale_bits, int32_t disp) {
    emit8(cb, (uint8_t)(0x80 | ((reg & 7) << 3) | 4));
    emit8(cb, (uint8_t)(((scale_bits & 3) << 6) | ((index & 7) << 3) | (base & 7)));
    emit32(cb, (uint32_t)disp);
}

/* Basic GPR ops. push/pop only save and restore callee-saved registers in the
 * kernel prologues/epilogues, so they record that for the unwind tables. */
static void emit_push(CodeBuf *cb, int reg) {
    if (reg >= 8) emit8(cb, 0x41);
    emit8(cb, (uint8_t)(0x50 + (reg & 7)));
    cb_unwind(cb, LAT_UNWIND_PUSH, reg, 0);
}

static void emit_pop(CodeBuf *cb, int reg) {
    if (reg >= 8) emit8(cb, 0x41);
    emit8(cb, (uint8_t)(0x58 + (reg & 7)));
    cb_unwind(cb, LAT_UNWIND_POP, reg, 0);
}

static void emit_mov_rr(CodeBuf *cb, int dst, int src) {
    emit_rex(cb, 1, src >> 3, 0, dst >> 3);
    emit8(cb, 0x89);
    emit8(cb, (uint8_t)(0xC0 | ((src & 7) << 3) | (dst & 7)));
}

static void emit_xor_rr32(CodeBuf *cb, int dst, int src) {
    emit_rex(cb, 0, src >> 3, 0, dst >> 3);
    emit8(cb, 0x31);
    emit8(cb, (uint8_t)(0xC0 | ((src & 7) << 3) | (dst & 7)));
}

static void emit_add_ri32(CodeBuf *cb, int dst, int32_t imm) {
    emit_rex(cb, 1, 0, 0, dst >> 3);
    emit8(cb, 0x81);
    emit8(cb, (uint8_t)(0xC0 | (dst & 7)));
    emit32(cb, (uint32_t)imm);
}

static void emit_sub_ri32(CodeBuf *cb, int dst, int32_t imm) {
    emit_rex(cb, 1, 0, 0, dst >> 3);
    emit8(cb, 0x81);
    emit8(cb, (uint8_t)(0xE8 | (dst & 7)));
    emit32(cb, (uint32_t)imm);
}

static void emit_and_ri32(CodeBuf *cb, int dst, int32_t imm) {
    emit_rex(cb, 1, 0, 0, dst >> 3);
    emit8(cb, 0x81);
    emit8(cb, (uint8_t)(0xE0 | (dst & 7)));
    emit32(cb, (uint32_t)imm);
}

static void emit_cmp_rr(CodeBuf *cb, int a, int b) {
    emit_rex(cb, 1, b >> 3, 0, a >> 3);
    emit8(cb, 0x39);
    emit8(cb, (uint8_t)(0xC0 | ((b & 7) << 3) | (a & 7)));
}

static void emit_mov_rm_disp32(CodeBuf *cb, int dst, int base, int32_t disp) {
    emit_rex(cb, 1, dst >> 3, 0, base >> 3);
    emit8(cb, 0x8B);
    emit_modrm_base_disp32(cb, dst, base, disp);
}

static void emit_mov_mr_disp32(CodeBuf *cb, int base, int32_t disp, int src) {
    emit_rex(cb, 1, src >> 3, 0, base >> 3);
    emit8(cb, 0x89);
    emit_modrm_base_disp32(cb, src, base, disp);
}

static void emit_imul_rri32(CodeBuf *cb, int dst, int src, int32_t imm) {
    emit_rex(cb, 1, dst >> 3, 0, src >> 3);
    emit8(cb, 0x69);
    emit8(cb, (uint8_t)(0xC0 | ((dst & 7) << 3) | (src & 7)));
    emit32(cb, (uint32_t)imm);
}

static size_t emit_lea_rip(CodeBuf *cb, int dst) {
    emit_rex(cb, 1, dst >> 3, 0, 0);
    emit8(cb, 0x8D);
    emit8(cb, (uint8_t)(((dst & 7) << 3) | 5));
    size_t disp_off = cb->len;
    emit32(cb, 0);
    return disp_off;
}

static size_t emit_jge_rel32(CodeBuf *cb) {
    emit8(cb, 0x0F);
    emit8(cb, 0x8D);
    size_t off = cb->len;
    emit32(cb, 0);
    return off;
}

static void emit_jl_target(CodeBuf *cb, size_t target) {
    emit8(cb, 0x0F);
    emit8(cb, 0x8C);
    int32_t rel = (int32_t)((int64_t)target - (int64_t)(cb->len + 4));
    emit32(cb, (uint32_t)rel);
}

/* AVX / AVX2 / FMA float ops */
static void emit_vmovaps_rr(CodeBuf *cb, int dst, int src, int L) {
    if (dst == src) return;
    emit_vex3(cb, dst, 0, src, 1, 0, 0, L, 0);
    emit8(cb, 0x28);
    emit8(cb, (uint8_t)(0xC0 | ((dst & 7) << 3) | (src & 7)));
}

static void emit_vload_base_disp32(CodeBuf *cb, int dst, int base, int32_t disp, bool avx2) {
    if (avx2) {
        emit_vex3(cb, dst, 0, base, 1, 0, 0, 1, 0);
        emit8(cb, 0x10);
    } else {
        emit_vex3(cb, dst, 0, base, 1, 0, 0, 0, 2);
        emit8(cb, 0x10);
    }
    emit_modrm_base_disp32(cb, dst, base, disp);
}

static void emit_vstore_base_disp32(CodeBuf *cb, int base, int32_t disp, int src, bool avx2) {
    if (avx2) {
        emit_vex3(cb, src, 0, base, 1, 0, 0, 1, 0);
        emit8(cb, 0x11);
    } else {
        emit_vex3(cb, src, 0, base, 1, 0, 0, 0, 2);
        emit8(cb, 0x11);
    }
    emit_modrm_base_disp32(cb, src, base, disp);
}

static void emit_vload_sib_disp32(CodeBuf *cb, int dst, int base, int index, int scale_bits,
                                  int32_t disp, bool avx2) {
    if (avx2) {
        emit_vex3(cb, dst, index, base, 1, 0, 0, 1, 0);
        emit8(cb, 0x10);
    } else {
        emit_vex3(cb, dst, index, base, 1, 0, 0, 0, 2);
        emit8(cb, 0x10);
    }
    emit_modrm_sib_disp32(cb, dst, base, index, scale_bits, disp);
}

static void emit_vstore_sib_disp32(CodeBuf *cb, int base, int index, int scale_bits,
                                   int32_t disp, int src, bool avx2) {
    if (avx2) {
        emit_vex3(cb, src, index, base, 1, 0, 0, 1, 0);
        emit8(cb, 0x11);
    } else {
        emit_vex3(cb, src, index, base, 1, 0, 0, 0, 2);
        emit8(cb, 0x11);
    }
    emit_modrm_sib_disp32(cb, src, base, index, scale_bits, disp);
}

/* Non-temporal streaming store: vmovntps [base + index*4 + disp], ymm (zero RFO!) */
static void emit_vstore_nt_sib_disp32(CodeBuf *cb, int base, int index, int scale_bits,
                                      int32_t disp, int src) {
    emit_vex3(cb, src, index, base, 1, 0, 0, 1, 0);
    emit8(cb, 0x2B);
    emit_modrm_sib_disp32(cb, src, base, index, scale_bits, disp);
}

/* Widening u8/u16 pixel loads -> f32 lanes in dst (AVX2 8-wide or scalar 1-wide) */
static void emit_vload_u8_f32(CodeBuf *cb, int dst, int base, int index, int32_t disp, bool avx2) {
    if (avx2) {
        /* vpmovzxbd ymm_dst, qword [base + index*1 + disp] (VEX.256.66.0F38.WIG 31) */
        emit_vex3(cb, dst, index, base, 2, 0, 0, 1, 1);
        emit8(cb, 0x31);
        emit_modrm_sib_disp32(cb, dst, base, index, 0, disp);
        /* vcvtdq2ps ymm_dst, ymm_dst (VEX.256.0F.WIG 5B) */
        emit_vex3(cb, dst, 0, dst, 1, 0, 0, 1, 0);
        emit8(cb, 0x5B);
        emit8(cb, (uint8_t)(0xC0 | ((dst & 7) << 3) | (dst & 7)));
    } else {
        /* movzx eax, byte [base + index*1 + disp]; vcvtsi2ss xmm_dst, xmm_dst, eax */
        if (base >= 8 || index >= 8) emit_rex(cb, 0, 0, index >> 3, base >> 3);
        emit8(cb, 0x0F); emit8(cb, 0xB6);
        emit_modrm_sib_disp32(cb, RAX, base, index, 0, disp);
        emit_vex3(cb, dst, 0, RAX, 1, 0, dst, 0, 2);
        emit8(cb, 0x2A);
        emit8(cb, (uint8_t)(0xC0 | ((dst & 7) << 3) | 0));
    }
}

static void emit_vload_u16_f32(CodeBuf *cb, int dst, int base, int index, int32_t disp, bool avx2) {
    if (avx2) {
        /* vpmovzxwd ymm_dst, xmmword [base + index*2 + disp] (VEX.256.66.0F38.WIG 33) */
        emit_vex3(cb, dst, index, base, 2, 0, 0, 1, 1);
        emit8(cb, 0x33);
        emit_modrm_sib_disp32(cb, dst, base, index, 1, disp);
        /* vcvtdq2ps ymm_dst, ymm_dst */
        emit_vex3(cb, dst, 0, dst, 1, 0, 0, 1, 0);
        emit8(cb, 0x5B);
        emit8(cb, (uint8_t)(0xC0 | ((dst & 7) << 3) | (dst & 7)));
    } else {
        if (base >= 8 || index >= 8) emit_rex(cb, 0, 0, index >> 3, base >> 3);
        emit8(cb, 0x0F); emit8(cb, 0xB7);
        emit_modrm_sib_disp32(cb, RAX, base, index, 1, disp);
        emit_vex3(cb, dst, 0, RAX, 1, 0, dst, 0, 2);
        emit8(cb, 0x2A);
        emit8(cb, (uint8_t)(0xC0 | ((dst & 7) << 3) | 0));
    }
}

static void emit_vbitop(CodeBuf *cb, uint8_t opcode, int dst, int src1, int src2, bool avx2);
static void emit_vcmp(CodeBuf *cb, int dst, int src1, int src2, uint8_t pred, bool avx2);

/* 8 consecutive copies of f in the pool, so it can be a 256-bit (or 128/32-bit) memory operand */
static int add_const_splat8_f32(CodeBuf *cb, float f) {
    uint32_t bits = f32_bits(f);
    for (int i = CPOOL_ZERO; i + 7 < cb->const_count; i++) {
        bool match = true;
        for (int j = 0; j < 8 && match; j++) match = (cb->consts[i + j] == bits);
        if (match) return i;
    }
    if (cb->const_count + 8 <= 2048) {
        int idx = cb->const_count;
        for (int j = 0; j < 8; j++) cb->consts[cb->const_count++] = bits;
        return idx;
    }
    cb->oom = true;
    return CPOOL_ZERO;
}

/* dst = src1 <op> [r11 + cidx*4]: packed ps (AVX2) or scalar ss */
static void emit_vbinop_cpool(CodeBuf *cb, uint8_t opcode, int dst, int src1, int cidx, bool avx2) {
    emit_vex3(cb, dst, 0, R11, 1, 0, src1, avx2 ? 1 : 0, avx2 ? 0 : 2);
    emit8(cb, opcode);
    emit_modrm_base_disp32(cb, dst, R11, cidx * 4);
}

/* vcvtps2dq dst, src (round to nearest-even under the default MXCSR); 128-bit form when !avx2 */
static void emit_vcvtps2dq(CodeBuf *cb, int dst, int src, bool avx2) {
    emit_vex3(cb, dst, 0, src, 1, 0, 0, avx2 ? 1 : 0, 1);
    emit8(cb, 0x5B);
    emit8(cb, (uint8_t)(0xC0 | ((dst & 7) << 3) | (src & 7)));
}

/* vcvtdq2ps dst, src; 128-bit form when !avx2 */
static void emit_vcvtdq2ps(CodeBuf *cb, int dst, int src, bool avx2) {
    emit_vex3(cb, dst, 0, src, 1, 0, 0, avx2 ? 1 : 0, 0);
    emit8(cb, 0x5B);
    emit8(cb, (uint8_t)(0xC0 | ((dst & 7) << 3) | (src & 7)));
}

/* dst = src with NaN -> 0 and clamped to the integer field type's range, still as f32 (dst != src).
 * vcvtps2dq turns NaN and anything >= 2^31 into 0x80000000, which the later integer packs would
 * then saturate the wrong way; clamping first matches the NEON fcvtn[su] stores. The i32 range
 * tops out at 2^31 itself, which still overflows: see emit_cvt_saturated_i32. */
static void emit_saturate_to_field_range(CodeBuf *cb, int dst, int src, LatScalarType ftype, bool avx2) {
    float lo, hi;
    lat_field_type_range(ftype, &lo, &hi);
    emit_vcmp(cb, dst, src, src, 7 /* ORD_Q: all-ones unless NaN */, avx2);
    emit_vbitop(cb, 0x54 /* vandps */, dst, dst, src, avx2);
    emit_vbinop_cpool(cb, 0x5F /* vmaxps */, dst, dst, add_const_splat8_f32(cb, lo), avx2);
    emit_vbinop_cpool(cb, 0x5D /* vminps */, dst, dst, add_const_splat8_f32(cb, hi), avx2);
}

/* In place: f32 lanes of reg, already saturated to the i32 range [-2^31, 2^31], -> i32 lanes with
 * true saturation (round to nearest-even). vcvtps2dq gives 0x80000000 for the +2^31 lanes, but
 * those must hold INT32_MAX = 0x7FFFFFFF = 0x80000000 ^ 0xFFFFFFFF, so XOR them with an
 * all-ones compare mask. -2^31 converts exactly. Clobbers tmp (tmp != reg). The 128-bit forms
 * used when !avx2 also serve the scalar paths: lane 0 carries the value. */
static void emit_cvt_saturated_i32(CodeBuf *cb, int reg, int tmp, bool avx2) {
    int c_2p31 = add_const_splat8_f32(cb, 2147483648.0f);
    /* vcmpps tmp, reg, [r11 + c_2p31*4], EQ_OQ (all-ones exactly in the +2^31 lanes) */
    emit_vex3(cb, tmp, 0, R11, 1, 0, reg, avx2 ? 1 : 0, 0);
    emit8(cb, 0xC2);
    emit_modrm_base_disp32(cb, tmp, R11, c_2p31 * 4);
    emit8(cb, 0x00);
    emit_vcvtps2dq(cb, reg, reg, avx2);
    emit_vbitop(cb, 0x57 /* vxorps */, reg, reg, tmp, avx2);
}

/* eax = (int32)round(saturate(xmm_src)) for scalar narrowing stores (clobbers xmm15, and xmm14
 * for i32). Uses the packed conversion rather than vcvtss2si (which also returns 0x80000000 on
 * overflow) so the i32 fixup is shared with the vector stores. */
static void emit_scalar_saturating_cvt_eax(CodeBuf *cb, int src, LatScalarType ftype) {
    emit_saturate_to_field_range(cb, 15, src, ftype, false);
    if (ftype == LAT_TYPE_I32) emit_cvt_saturated_i32(cb, 15, 14, false);
    else emit_vcvtps2dq(cb, 15, 15, false);
    /* vmovd eax, xmm15 (VEX.128.66.0F.W0 7E /r) */
    emit_vex3(cb, 15, 0, RAX, 1, 0, 0, 0, 1);
    emit8(cb, 0x7E); emit8(cb, (uint8_t)(0xC0 | ((15 & 7) << 3) | (RAX & 7)));
}

/* Saturating pack stores: f32 -> clamped u8 [0..255] or u16 [0..65535] (clobbers ymm15/rax/rcx) */
static void emit_vstore_f32_u8(CodeBuf *cb, int base, int index, int32_t disp, int src, bool avx2) {
    if (avx2) {
        /* 1. ymm15 = int32(round(saturate(src))) */
        emit_saturate_to_field_range(cb, 15, src, LAT_TYPE_U8, true);
        emit_vcvtps2dq(cb, 15, 15, true);
        /* 2. vpackssdw ymm15, ymm15, ymm15 (VEX.256.66.0F.WIG 6B) -> signed i16 [-32768..32767] so vpackuswb saturates >=32768 to 255! */
        emit_vex3(cb, 15, 0, 15, 1, 0, 15, 1, 1);
        emit8(cb, 0x6B); emit8(cb, 0xFF);
        /* 3. vpermq ymm15, ymm15, 0xD8 (VEX.256.66.0F3A.W1 00) */
        emit_vex3(cb, 15, 0, 15, 3, 1, 0, 1, 1);
        emit8(cb, 0x00); emit8(cb, 0xFF); emit8(cb, 0xD8);
        /* 4. vpackuswb xmm15, xmm15, xmm15 (VEX.128.66.0F.WIG 67) */
        emit_vex3(cb, 15, 0, 15, 1, 0, 15, 0, 1);
        emit8(cb, 0x67); emit8(cb, 0xFF);
        /* 5. vmovq qword [base + index*1 + disp], xmm15 (VEX.128.66.0F.WIG D6) */
        emit_vex3(cb, 15, index, base, 1, 0, 0, 0, 1);
        emit8(cb, 0xD6);
        emit_modrm_sib_disp32(cb, 15, base, index, 0, disp);
    } else {
        /* lea rcx, [base + index*1 + disp]; eax = saturating cvt(src); mov [rcx], al */
        emit_rex(cb, 1, 0, index >> 3, base >> 3);
        emit8(cb, 0x8D);
        emit_modrm_sib_disp32(cb, RCX, base, index, 0, disp);
        emit_scalar_saturating_cvt_eax(cb, src, LAT_TYPE_U8);
        emit8(cb, 0x88); emit8(cb, 0x01);                   /* mov byte [rcx], al */
    }
}

static void emit_vstore_f32_u16(CodeBuf *cb, int base, int index, int32_t disp, int src, bool avx2) {
    if (avx2) {
        /* ymm15 = int32(round(saturate(src))); vpackusdw ymm15, ymm15, ymm15; vpermq 0xD8 */
        emit_saturate_to_field_range(cb, 15, src, LAT_TYPE_U16, true);
        emit_vcvtps2dq(cb, 15, 15, true);
        emit_vex3(cb, 15, 0, 15, 2, 0, 15, 1, 1);
        emit8(cb, 0x2B); emit8(cb, 0xFF);
        emit_vex3(cb, 15, 0, 15, 3, 1, 0, 1, 1);
        emit8(cb, 0x00); emit8(cb, 0xFF); emit8(cb, 0xD8);
        /* vmovdqu xmmword [base + index*2 + disp], xmm15 (VEX.128.F3.0F.WIG 7F) */
        emit_vex3(cb, 15, index, base, 1, 0, 0, 0, 2);
        emit8(cb, 0x7F);
        emit_modrm_sib_disp32(cb, 15, base, index, 1, disp);
    } else {
        emit_rex(cb, 1, 0, index >> 3, base >> 3);
        emit8(cb, 0x8D);
        emit_modrm_sib_disp32(cb, RCX, base, index, 1, disp);
        emit_scalar_saturating_cvt_eax(cb, src, LAT_TYPE_U16);
        emit8(cb, 0x66); emit8(cb, 0x89); emit8(cb, 0x01);  /* mov word [rcx], ax */
    }
}

/* Signed i16/i32 loads -> f32 lanes (PCM audio / DCT coefficients) */
static void emit_vload_i16_f32(CodeBuf *cb, int dst, int base, int index, int32_t disp, bool avx2) {
    if (avx2) {
        /* vpmovsxwd ymm_dst, xmmword [base + index*2 + disp] (VEX.256.66.0F38.WIG 23) */
        emit_vex3(cb, dst, index, base, 2, 0, 0, 1, 1);
        emit8(cb, 0x23);
        emit_modrm_sib_disp32(cb, dst, base, index, 1, disp);
        /* vcvtdq2ps ymm_dst, ymm_dst */
        emit_vex3(cb, dst, 0, dst, 1, 0, 0, 1, 0);
        emit8(cb, 0x5B);
        emit8(cb, (uint8_t)(0xC0 | ((dst & 7) << 3) | (dst & 7)));
    } else {
        /* movsx eax, word [base + index*2 + disp]; vcvtsi2ss */
        if (base >= 8 || index >= 8) emit_rex(cb, 0, 0, index >> 3, base >> 3);
        emit8(cb, 0x0F); emit8(cb, 0xBF);
        emit_modrm_sib_disp32(cb, RAX, base, index, 1, disp);
        emit_vex3(cb, dst, 0, RAX, 1, 0, dst, 0, 2);
        emit8(cb, 0x2A);
        emit8(cb, (uint8_t)(0xC0 | ((dst & 7) << 3) | 0));
    }
}

static void emit_vload_i32_f32(CodeBuf *cb, int dst, int base, int index, int32_t disp, bool avx2) {
    if (avx2) {
        /* vcvtdq2ps ymm_dst, ymmword [base + index*4 + disp] (VEX.256.0F.WIG 5B) */
        emit_vex3(cb, dst, index, base, 1, 0, 0, 1, 0);
        emit8(cb, 0x5B);
        emit_modrm_sib_disp32(cb, dst, base, index, 2, disp);
    } else {
        /* vcvtsi2ss xmm_dst, xmm_dst, dword [base + index*4 + disp] (VEX.128.F3.0F.W0 2A) */
        emit_vex3(cb, dst, index, base, 1, 0, dst, 0, 2);
        emit8(cb, 0x2A);
        emit_modrm_sib_disp32(cb, dst, base, index, 2, disp);
    }
}

static void emit_vstore_f32_i16(CodeBuf *cb, int base, int index, int32_t disp, int src, bool avx2) {
    if (avx2) {
        /* ymm15 = int32(round(saturate(src))); vpackssdw ymm15, ymm15, ymm15; vpermq 0xD8; vmovdqu [mem], xmm15 */
        emit_saturate_to_field_range(cb, 15, src, LAT_TYPE_I16, true);
        emit_vcvtps2dq(cb, 15, 15, true);
        emit_vex3(cb, 15, 0, 15, 1, 0, 15, 1, 1);
        emit8(cb, 0x6B); emit8(cb, 0xFF);
        emit_vex3(cb, 15, 0, 15, 3, 1, 0, 1, 1);
        emit8(cb, 0x00); emit8(cb, 0xFF); emit8(cb, 0xD8);
        emit_vex3(cb, 15, index, base, 1, 0, 0, 0, 2);
        emit8(cb, 0x7F);
        emit_modrm_sib_disp32(cb, 15, base, index, 1, disp);
    } else {
        emit_rex(cb, 1, 0, index >> 3, base >> 3);
        emit8(cb, 0x8D);
        emit_modrm_sib_disp32(cb, RCX, base, index, 1, disp);
        emit_scalar_saturating_cvt_eax(cb, src, LAT_TYPE_I16);
        emit8(cb, 0x66); emit8(cb, 0x89); emit8(cb, 0x01);  /* mov word [rcx], ax */
    }
}

/* Saturating i32 store (clobbers ymm14/ymm15/rcx; src may be ymm14, it is read first) */
static void emit_vstore_f32_i32(CodeBuf *cb, int base, int index, int32_t disp, int src, bool avx2) {
    if (avx2) {
        emit_saturate_to_field_range(cb, 15, src, LAT_TYPE_I32, true);
        emit_cvt_saturated_i32(cb, 15, 14, true);
        /* vmovdqu ymmword [base + index*4 + disp], ymm15 (VEX.256.F3.0F.WIG 7F) */
        emit_vex3(cb, 15, index, base, 1, 0, 0, 1, 2);
        emit8(cb, 0x7F);
        emit_modrm_sib_disp32(cb, 15, base, index, 2, disp);
    } else {
        emit_rex(cb, 1, 0, index >> 3, base >> 3);
        emit8(cb, 0x8D);
        emit_modrm_sib_disp32(cb, RCX, base, index, 2, disp);
        emit_scalar_saturating_cvt_eax(cb, src, LAT_TYPE_I32);
        emit8(cb, 0x89); emit8(cb, 0x01);                   /* mov dword [rcx], eax */
    }
}

static int add_const_128(CodeBuf *cb, const uint8_t bytes[16]) {
    uint32_t w[4];
    memcpy(w, bytes, 16);
    for (int i = CPOOL_ZERO; i + 3 < cb->const_count; i++) {
        if (cb->consts[i] == w[0] && cb->consts[i+1] == w[1] &&
            cb->consts[i+2] == w[2] && cb->consts[i+3] == w[3]) return i;
    }
    if (cb->const_count + 4 <= 2048) {
        int idx = cb->const_count;
        for (int k = 0; k < 4; k++) cb->consts[cb->const_count++] = w[k];
        return idx;
    }
    cb->oom = true;
    return CPOOL_ZERO;
}

static void emit_vbroadcast_or_vmovss(CodeBuf *cb, int dst, int base, int32_t disp, bool avx2) {
    if (avx2) {
        emit_vex3(cb, dst, 0, base, 2, 0, 0, 1, 1);
        emit8(cb, 0x18);
    } else {
        emit_vex3(cb, dst, 0, base, 1, 0, 0, 0, 2);
        emit8(cb, 0x10);
    }
    emit_modrm_base_disp32(cb, dst, base, disp);
}

static void emit_vbinop(CodeBuf *cb, uint8_t opcode, int dst, int src1, int src2, bool avx2) {
    int L = avx2 ? 1 : 0;
    int pp = avx2 ? 0 : 2;
    emit_vex3(cb, dst, 0, src2, 1, 0, src1, L, pp);
    emit8(cb, opcode);
    emit8(cb, (uint8_t)(0xC0 | ((dst & 7) << 3) | (src2 & 7)));
}

static void emit_vbinop_128ps(CodeBuf *cb, uint8_t opcode, int dst, int src1, int src2) {
    emit_vex3(cb, dst, 0, src2, 1, 0, src1, 0, 0);
    emit8(cb, opcode);
    emit8(cb, (uint8_t)(0xC0 | ((dst & 7) << 3) | (src2 & 7)));
}

static void emit_vbitop(CodeBuf *cb, uint8_t opcode, int dst, int src1, int src2, bool avx2) {
    int L = avx2 ? 1 : 0;
    emit_vex3(cb, dst, 0, src2, 1, 0, src1, L, 0);
    emit8(cb, opcode);
    emit8(cb, (uint8_t)(0xC0 | ((dst & 7) << 3) | (src2 & 7)));
}

static void emit_vcmp(CodeBuf *cb, int dst, int src1, int src2, uint8_t pred, bool avx2) {
    int L = avx2 ? 1 : 0;
    int pp = avx2 ? 0 : 2;
    emit_vex3(cb, dst, 0, src2, 1, 0, src1, L, pp);
    emit8(cb, 0xC2);
    emit8(cb, (uint8_t)(0xC0 | ((dst & 7) << 3) | (src2 & 7)));
    emit8(cb, pred);
}

/* vblendvps dst, false_src, true_src, mask_reg */
static void emit_vblendvps(CodeBuf *cb, int dst, int false_src, int true_src, int mask_reg, bool avx2) {
    int L = avx2 ? 1 : 0;
    emit_vex3(cb, dst, 0, true_src, 3, 0, false_src, L, 1);
    emit8(cb, 0x4A);
    emit8(cb, (uint8_t)(0xC0 | ((dst & 7) << 3) | (true_src & 7)));
    emit8(cb, (uint8_t)((mask_reg & 0xF) << 4));
}

/* vblendvps dst, false_src, [rbp + disp], mask_reg */
static void emit_vblendvps_mem_rbp(CodeBuf *cb, int dst, int false_src, int32_t disp, int mask_reg, bool avx2) {
    int L = avx2 ? 1 : 0;
    emit_vex3(cb, dst, 0, RBP, 3, 0, false_src, L, 1);
    emit8(cb, 0x4A);
    emit_modrm_base_disp32(cb, dst, RBP, disp);
    emit8(cb, (uint8_t)((mask_reg & 0xF) << 4));
}

/* vextractf128 dst_xmm, src_ymm, 1 */
static void emit_vextractf128_hi(CodeBuf *cb, int dst_xmm, int src_ymm) {
    emit_vex3(cb, src_ymm, 0, dst_xmm, 3, 0, 0, 1, 1);
    emit8(cb, 0x19);
    emit8(cb, (uint8_t)(0xC0 | ((src_ymm & 7) << 3) | (dst_xmm & 7)));
    emit8(cb, 1);
}

/* vshufps dst_xmm, src1_xmm, src2_xmm, imm8 */
static void emit_vshufps_128(CodeBuf *cb, int dst, int src1, int src2, uint8_t imm8) {
    emit_vex3(cb, dst, 0, src2, 1, 0, src1, 0, 0);
    emit8(cb, 0xC6);
    emit8(cb, (uint8_t)(0xC0 | ((dst & 7) << 3) | (src2 & 7)));
    emit8(cb, imm8);
}

/* AVX2 256-bit shuffle/permute/blend/shift helpers for vectorized AoS */
static void emit_vshufps_256(CodeBuf *cb, int dst, int src1, int src2, uint8_t imm8) {
    emit_vex3(cb, dst, 0, src2, 1, 0, src1, 1, 0);
    emit8(cb, 0xC6);
    emit8(cb, (uint8_t)(0xC0 | ((dst & 7) << 3) | (src2 & 7)));
    emit8(cb, imm8);
}

static void emit_vpermq_256(CodeBuf *cb, int dst, int src, uint8_t imm8) {
    emit_vex3(cb, dst, 0, src, 3, 1, 0, 1, 1);
    emit8(cb, 0x00);
    emit8(cb, (uint8_t)(0xC0 | ((dst & 7) << 3) | (src & 7)));
    emit8(cb, imm8);
}

static void emit_vperm2f128(CodeBuf *cb, int dst, int src1, int src2, uint8_t imm8) {
    emit_vex3(cb, dst, 0, src2, 3, 0, src1, 1, 1);
    emit8(cb, 0x06);
    emit8(cb, (uint8_t)(0xC0 | ((dst & 7) << 3) | (src2 & 7)));
    emit8(cb, imm8);
}

static void emit_vunpcklps_256(CodeBuf *cb, int dst, int src1, int src2) {
    emit_vex3(cb, dst, 0, src2, 1, 0, src1, 1, 0);
    emit8(cb, 0x14);
    emit8(cb, (uint8_t)(0xC0 | ((dst & 7) << 3) | (src2 & 7)));
}

static void emit_vunpckhps_256(CodeBuf *cb, int dst, int src1, int src2) {
    emit_vex3(cb, dst, 0, src2, 1, 0, src1, 1, 0);
    emit8(cb, 0x15);
    emit8(cb, (uint8_t)(0xC0 | ((dst & 7) << 3) | (src2 & 7)));
}

/* vblendps ymm_dst, ymm_src1, [base + index*scale + disp], imm8 */
static void emit_vblendps_mem_sib(CodeBuf *cb, int dst, int src1, int base, int index,
                                  int scale_bits, int32_t disp, uint8_t imm8) {
    emit_vex3(cb, dst, index, base, 3, 0, src1, 1, 1);
    emit8(cb, 0x0C);
    emit_modrm_sib_disp32(cb, dst, base, index, scale_bits, disp);
    emit8(cb, imm8);
}

static void emit_vpslld_imm_256(CodeBuf *cb, int dst, int src, uint8_t imm8) {
    emit_vex3(cb, 0, 0, src, 1, 0, dst, 1, 1);
    emit8(cb, 0x72);
    emit8(cb, (uint8_t)(0xC0 | (6 << 3) | (src & 7)));
    emit8(cb, imm8);
}

static void emit_vpsrld_imm_256(CodeBuf *cb, int dst, int src, uint8_t imm8) {
    emit_vex3(cb, 0, 0, src, 1, 0, dst, 1, 1);
    emit8(cb, 0x72);
    emit8(cb, (uint8_t)(0xC0 | (2 << 3) | (src & 7)));
    emit8(cb, imm8);
}

static void emit_vpor_256(CodeBuf *cb, int dst, int src1, int src2) {
    emit_vex3(cb, dst, 0, src2, 1, 0, src1, 1, 1);
    emit8(cb, 0xEB);
    emit8(cb, (uint8_t)(0xC0 | ((dst & 7) << 3) | (src2 & 7)));
}

static int add_const_u32(CodeBuf *cb, uint32_t bits) {
    for (int i = CPOOL_ZERO; i < cb->const_count; i++) {
        if (cb->consts[i] == bits) return i;
    }
    if (cb->const_count < 2048) {
        int idx = cb->const_count++;
        cb->consts[idx] = bits;
        return idx;
    }
    cb->oom = true;
    return CPOOL_ZERO;
}

static void emit_vsqrt(CodeBuf *cb, int dst, int src, bool avx2) {
    if (avx2) {
        emit_vex3(cb, dst, 0, src, 1, 0, 0, 1, 0);
        emit8(cb, 0x51);
        emit8(cb, (uint8_t)(0xC0 | ((dst & 7) << 3) | (src & 7)));
    } else {
        emit_vex3(cb, dst, 0, src, 1, 0, src, 0, 2);
        emit8(cb, 0x51);
        emit8(cb, (uint8_t)(0xC0 | ((dst & 7) << 3) | (src & 7)));
    }
}

static void emit_vfma(CodeBuf *cb, int dst, int a, int b, int c, bool avx2) {
    int L = avx2 ? 1 : 0;
    uint8_t op213 = avx2 ? 0xA8 : 0xA9;
    uint8_t op231 = avx2 ? 0xB8 : 0xB9;

    if (dst == c) {
        emit_vex3(cb, dst, 0, b, 2, 0, a, L, 1);
        emit8(cb, op231);
        emit8(cb, (uint8_t)(0xC0 | ((dst & 7) << 3) | (b & 7)));
    } else if (dst == a) {
        emit_vex3(cb, dst, 0, c, 2, 0, b, L, 1);
        emit8(cb, op213);
        emit8(cb, (uint8_t)(0xC0 | ((dst & 7) << 3) | (c & 7)));
    } else if (dst == b) {
        emit_vex3(cb, dst, 0, c, 2, 0, a, L, 1);
        emit8(cb, op213);
        emit8(cb, (uint8_t)(0xC0 | ((dst & 7) << 3) | (c & 7)));
    } else {
        emit_vmovaps_rr(cb, dst, c, L);
        emit_vex3(cb, dst, 0, b, 2, 0, a, L, 1);
        emit8(cb, op231);
        emit8(cb, (uint8_t)(0xC0 | ((dst & 7) << 3) | (b & 7)));
    }
}

/*
 * Stack frame layout below rbp:
 *   [rbp - 40 .. rbp - 8]  : saved rbx, r12, r13, r14, r15 (40 bytes)
 *   [rbp - 48]             : saved float *reductions pointer (8 bytes)
 *   [rbp - 48 - (r+1)*32]  : reduction accumulators (r = 0..reduce_count-1, 32 bytes each)
 *   below reductions       : spill slots (32 bytes each)
 */
enum { RED_PTR_OFF = -48 };

static int32_t red_acc_offset(int rslot) {
    return RED_PTR_OFF - (rslot + 1) * 32;
}

static int32_t spill_offset(int red_count, int slot, int lane, int spills_per_lane) {
    int base = RED_PTR_OFF - red_count * 32;
    int idx = lane * spills_per_lane + slot;
    return base - (idx + 1) * 32;
}

static int reg_for_inst(const LatLowered *low, int inst_idx, int bank_off) {
    if (low->insts[inst_idx].hoisted) return low->reg_of[inst_idx];
    return low->reg_of[inst_idx] + bank_off;
}

static int load_operand(CodeBuf *cb, const LatLowered *low, int inst_idx,
                        int bank_off, int scratch_reg, int lane, bool avx2) {
    if (low->reg_of[inst_idx] >= 0) {
        return reg_for_inst(low, inst_idx, bank_off);
    }
    int red_count = low->mod->kernels[low->kernel_idx].reduce_param_count;
    int32_t off = spill_offset(red_count, low->spill_of[inst_idx], lane, low->spill_count);
    emit_vload_base_disp32(cb, scratch_reg, RBP, off, avx2);
    return scratch_reg;
}

static void store_result(CodeBuf *cb, const LatLowered *low, int inst_idx,
                         int dst_reg, int lane, bool avx2) {
    if (low->reg_of[inst_idx] < 0 && low->spill_of[inst_idx] >= 0) {
        int red_count = low->mod->kernels[low->kernel_idx].reduce_param_count;
        int32_t off = spill_offset(red_count, low->spill_of[inst_idx], lane, low->spill_count);
        emit_vstore_base_disp32(cb, RBP, off, dst_reg, avx2);
    }
}

/* Return GPR holding stream pointer (hoisted GPR or freshly loaded into RAX) */
static int get_stream_base_gpr(CodeBuf *cb, const LatLowered *low, int stream_slot) {
    int gpr = low->stream_gpr[stream_slot];
    if (gpr >= 0) return gpr;
    emit_mov_rm_disp32(cb, RAX, R12, stream_slot * 8);
    return RAX;
}

static uint8_t reduce_opcode(LatReduceOp rop) {
    if (rop == LAT_RED_MIN) return 0x5D;
    if (rop == LAT_RED_MAX) return 0x5F;
    return 0x58; /* LAT_RED_SUM */
}

static int reduce_identity_cpool(LatReduceOp rop) {
    if (rop == LAT_RED_MIN) return CPOOL_POS_INF;
    if (rop == LAT_RED_MAX) return CPOOL_NEG_INF;
    return CPOOL_ZERO;
}

/* Blend reg 14 (false_src) with val_inst (true_src, reg or spill) under mask_reg -> reg 14 */
static void emit_blend_val(CodeBuf *cb, const LatLowered *low, int val_inst,
                           int bank_off, int mask_reg, int lane, bool avx2) {
    if (low->reg_of[val_inst] >= 0) {
        int val = reg_for_inst(low, val_inst, bank_off);
        emit_vblendvps(cb, 14, 14, val, mask_reg, avx2);
    } else {
        int red_count = low->mod->kernels[low->kernel_idx].reduce_param_count;
        int32_t off = spill_offset(red_count, low->spill_of[val_inst], lane, low->spill_count);
        emit_vblendvps_mem_rbp(cb, 14, 14, off, mask_reg, avx2);
    }
}

/* vmaskmovps [base + index<<scale_bits + disp], src under mask_reg (VEX.66.0F38.W0 2E /r).
 * Writes only the dword lanes whose mask sign bit is set (the lanes vblendvps would take
 * from its true source); masked-out lanes are neither written nor faulted on. A plain bit
 * copy, so it stores i32 lanes exactly; AVX1, unlike vpmaskmovd, so scalar plans can use it. */
static void emit_vmaskmovps_store(CodeBuf *cb, int base, int index, int scale_bits, int32_t disp,
                                  int mask_reg, int src, bool avx2) {
    emit_vex3(cb, src, index, base, 2, 0, mask_reg, avx2 ? 1 : 0, 1);
    emit8(cb, 0x2E);
    emit_modrm_sib_disp32(cb, src, base, index, scale_bits, disp);
}

/* where-predicated i32 field store: [base + index<<scale_bits + disp] = saturating_i32(val)
 * in the active lanes, untouched elsewhere. The blend must stay in the integer domain:
 * loading the old value as f32 and converting it back would corrupt inactive elements with
 * |v| > 2^24, so only the active lanes are written (vmaskmovps). The scalar form (!avx2)
 * narrows the mask to lane 0, since the upper lanes of a scalar register are undefined.
 * Clobbers xmm/ymm14 and 15; leaves every GPR (including a base in RAX) intact. */
static void emit_where_store_f32_i32(CodeBuf *cb, const LatLowered *low, int val_inst, int bank_off,
                                     int lane, int base, int index, int scale_bits, int32_t disp,
                                     bool avx2) {
    int val = load_operand(cb, low, val_inst, bank_off, 14, lane, avx2);
    emit_saturate_to_field_range(cb, 15, val, LAT_TYPE_I32, avx2);
    emit_cvt_saturated_i32(cb, 15, 14, avx2);
    int mask = load_operand(cb, low, low->where_inst, bank_off, 14, lane, avx2);
    if (!avx2) {
        /* vinsertps xmm14, xmm_mask, xmm_mask, 0x0E: keep lane 0, zero lanes 1..3 */
        emit_vex3(cb, 14, 0, mask, 3, 0, mask, 0, 1);
        emit8(cb, 0x21);
        emit8(cb, (uint8_t)(0xC0 | ((14 & 7) << 3) | (mask & 7)));
        emit8(cb, 0x0E);
        mask = 14;
    }
    emit_vmaskmovps_store(cb, base, index, scale_bits, disp, mask, 15, avx2);
}

static int aos_elem_bytes(LatScalarType t) {
    if (t == LAT_TYPE_U8) return 1;
    if (t == LAT_TYPE_U16 || t == LAT_TYPE_I16) return 2;
    return 4;
}

static int aos_table_stride(const LatTable *tbl) {
    int s = 0;
    for (int i = 0; i < tbl->field_count; i++) s += aos_elem_bytes(tbl->fields[i].type);
    return s;
}

static int aos_field_byte_off(const LatTable *tbl, int fidx) {
    int off = 0;
    for (int i = 0; i < fidx && i < tbl->field_count; i++) off += aos_elem_bytes(tbl->fields[i].type);
    return off;
}

/* Scalar load from [base + index*1 + disp] (byte-indexed, scale=0) -> xmm_dst as f32 */
static void emit_scalar_load_byte_idx(CodeBuf *cb, int dst, int base, int index, int32_t disp, LatScalarType ftype) {
    if (ftype == LAT_TYPE_U8) {
        if (base >= 8 || index >= 8) emit_rex(cb, 0, 0, index >> 3, base >> 3);
        emit8(cb, 0x0F); emit8(cb, 0xB6);
        emit_modrm_sib_disp32(cb, RAX, base, index, 0, disp);
        emit_vex3(cb, dst, 0, RAX, 1, 0, dst, 0, 2); emit8(cb, 0x2A);
        emit8(cb, (uint8_t)(0xC0 | ((dst & 7) << 3) | 0));
    } else if (ftype == LAT_TYPE_U16) {
        if (base >= 8 || index >= 8) emit_rex(cb, 0, 0, index >> 3, base >> 3);
        emit8(cb, 0x0F); emit8(cb, 0xB7);
        emit_modrm_sib_disp32(cb, RAX, base, index, 0, disp);
        emit_vex3(cb, dst, 0, RAX, 1, 0, dst, 0, 2); emit8(cb, 0x2A);
        emit8(cb, (uint8_t)(0xC0 | ((dst & 7) << 3) | 0));
    } else if (ftype == LAT_TYPE_I16) {
        if (base >= 8 || index >= 8) emit_rex(cb, 0, 0, index >> 3, base >> 3);
        emit8(cb, 0x0F); emit8(cb, 0xBF);
        emit_modrm_sib_disp32(cb, RAX, base, index, 0, disp);
        emit_vex3(cb, dst, 0, RAX, 1, 0, dst, 0, 2); emit8(cb, 0x2A);
        emit8(cb, (uint8_t)(0xC0 | ((dst & 7) << 3) | 0));
    } else if (ftype == LAT_TYPE_I32) {
        emit_vex3(cb, dst, index, base, 1, 0, dst, 0, 2); emit8(cb, 0x2A);
        emit_modrm_sib_disp32(cb, dst, base, index, 0, disp);
    } else {
        emit_vload_sib_disp32(cb, dst, base, index, 0, disp, false);
    }
}

/* Scalar store of xmm_src (f32) to [base + index*1 + disp] (byte-indexed, scale=0) */
static void emit_scalar_store_byte_idx(CodeBuf *cb, int base, int index, int32_t disp, int src, LatScalarType ftype) {
    if (ftype == LAT_TYPE_F32) {
        emit_vstore_sib_disp32(cb, base, index, 0, disp, src, false);
        return;
    }
    /* lea rcx, [base + index*1 + disp] */
    emit_rex(cb, 1, 0, index >> 3, base >> 3);
    emit8(cb, 0x8D);
    emit_modrm_sib_disp32(cb, RCX, base, index, 0, disp);
    emit_scalar_saturating_cvt_eax(cb, src, ftype);
    if (ftype == LAT_TYPE_U8) {
        emit8(cb, 0x88); emit8(cb, 0x01); /* mov byte [rcx], al */
    } else if (ftype == LAT_TYPE_U16 || ftype == LAT_TYPE_I16) {
        emit8(cb, 0x66); emit8(cb, 0x89); emit8(cb, 0x01); /* mov word [rcx], ax */
    } else {
        emit8(cb, 0x89); emit8(cb, 0x01); /* mov dword [rcx], eax */
    }
}

/* Load one AoS field into dst (may clobber xmm/ymm 14, 15, and RCX; preserves base even if base == RAX) */
static void emit_load_aos_field(CodeBuf *cb, int dst, int base, const LatTable *tbl,
                                int fidx, int lane, bool avx2) {
    LatScalarType ftype = tbl->fields[fidx].type;
    int nfields = tbl->field_count;
    int row_stride = aos_table_stride(tbl);
    int foff = aos_field_byte_off(tbl, fidx);
    if (avx2 && ftype == LAT_TYPE_F32 && nfields == 2) {
        int32_t disp = lane * 64;
        emit_vload_sib_disp32(cb, 14, base, RBX, 3, disp, true);
        emit_vload_sib_disp32(cb, 15, base, RBX, 3, disp + 32, true);
        emit_vshufps_256(cb, dst, 14, 15, fidx == 0 ? 0x88 : 0xDD);
        emit_vpermq_256(cb, dst, dst, 0xD8);
    } else if (avx2 && ftype == LAT_TYPE_F32 && nfields == 4) {
        int32_t disp = lane * 128;
        uint8_t imm4 = (uint8_t)(fidx | (fidx << 2) | (fidx << 4) | (fidx << 6));
        emit_imul_rri32(cb, RCX, RBX, 16);
        emit_vload_sib_disp32(cb, 14, base, RCX, 0, disp + 0, true);
        emit_vload_sib_disp32(cb, 15, base, RCX, 0, disp + 32, true);
        if (dst == 14) {
            emit_vshufps_256(cb, 14, 14, 15, imm4);
            emit_vstore_base_disp32(cb, RSP, 0, 14, true);
            emit_vload_sib_disp32(cb, 14, base, RCX, 0, disp + 64, true);
            emit_vload_sib_disp32(cb, 15, base, RCX, 0, disp + 96, true);
            emit_vshufps_256(cb, 15, 14, 15, imm4);
            emit_vload_base_disp32(cb, 14, RSP, 0, true);
            emit_vstore_base_disp32(cb, RSP, 0, 15, true);
            emit_vperm2f128(cb, 15, 14, 15, 0x20);
            emit_vex3(cb, 14, 0, RSP, 3, 0, 14, 1, 1); emit8(cb, 0x06);
            emit_modrm_base_disp32(cb, 14, RSP, 0); emit8(cb, 0x31);
            emit_vshufps_256(cb, 14, 15, 14, 0x88);
            emit_vshufps_256(cb, 14, 14, 14, 0xD8);
        } else {
            emit_vshufps_256(cb, dst, 14, 15, imm4);
            emit_vload_sib_disp32(cb, 14, base, RCX, 0, disp + 64, true);
            emit_vload_sib_disp32(cb, 15, base, RCX, 0, disp + 96, true);
            emit_vshufps_256(cb, 14, 14, 15, imm4);
            emit_vperm2f128(cb, 15, dst, 14, 0x20);
            emit_vperm2f128(cb, 14, dst, 14, 0x31);
            emit_vshufps_256(cb, dst, 15, 14, 0x88);
            emit_vshufps_256(cb, dst, dst, dst, 0xD8);
        }
    } else if (avx2 && ftype == LAT_TYPE_U8 && nfields == 3) {
        int32_t disp = lane * 24;
        uint8_t mlo[16] = { (uint8_t)(0+fidx),0x80,0x80,0x80, (uint8_t)(3+fidx),0x80,0x80,0x80,
                            (uint8_t)(6+fidx),0x80,0x80,0x80, (uint8_t)(9+fidx),0x80,0x80,0x80 };
        uint8_t mhi[16] = { (uint8_t)(4+fidx),0x80,0x80,0x80, (uint8_t)(7+fidx),0x80,0x80,0x80,
                            (uint8_t)(10+fidx),0x80,0x80,0x80,(uint8_t)(13+fidx),0x80,0x80,0x80 };
        int clo = add_const_128(cb, mlo);
        int chi = add_const_128(cb, mhi);
        emit_imul_rri32(cb, RCX, RBX, 3);
        emit_vex3(cb, 14, RCX, base, 1, 0, 0, 0, 2); emit8(cb, 0x6F); emit_modrm_sib_disp32(cb, 14, base, RCX, 0, disp);
        emit_vex3(cb, 15, RCX, base, 1, 0, 0, 0, 2); emit8(cb, 0x6F); emit_modrm_sib_disp32(cb, 15, base, RCX, 0, disp + 8);
        emit_vex3(cb, 14, 0, R11, 2, 0, 14, 0, 1); emit8(cb, 0x00); emit_modrm_base_disp32(cb, 14, R11, clo * 4);
        emit_vex3(cb, 15, 0, R11, 2, 0, 15, 0, 1); emit8(cb, 0x00); emit_modrm_base_disp32(cb, 15, R11, chi * 4);
        emit_vex3(cb, dst, 0, 15, 3, 0, 14, 1, 1); emit8(cb, 0x38);
        emit8(cb, (uint8_t)(0xC0 | ((dst & 7) << 3) | 7)); emit8(cb, 1);
        emit_vex3(cb, dst, 0, dst, 1, 0, 0, 1, 0); emit8(cb, 0x5B);
        emit8(cb, (uint8_t)(0xC0 | ((dst & 7) << 3) | (dst & 7)));
    } else if (avx2 && ftype == LAT_TYPE_U8 && nfields == 4) {
        int32_t disp = lane * 32;
        emit_vload_sib_disp32(cb, dst, base, RBX, 2, disp, true);
        if (fidx < 3) emit_vpslld_imm_256(cb, dst, dst, (uint8_t)((3 - fidx) * 8));
        emit_vpsrld_imm_256(cb, dst, dst, 24);
        emit_vex3(cb, dst, 0, dst, 1, 0, 0, 1, 0);
        emit8(cb, 0x5B);
        emit8(cb, (uint8_t)(0xC0 | ((dst & 7) << 3) | (dst & 7)));
    } else {
        emit_imul_rri32(cb, RCX, RBX, row_stride);
        emit_scalar_load_byte_idx(cb, dst, base, RCX, lane * row_stride + foff, ftype);
    }
}

/* dst = min/max(a, b) with fminf/fmaxf NaN rules (a NaN operand yields the other one), as in the
 * reference interpreter and PTX. vminps/vmaxps alone return b whenever either input is NaN, so
 * lanes where b is NaN are patched back to a. Only ymm14/15 are free as scratch: the raw result
 * goes to 14 and the "b is NaN" mask to 15, so a spilled `a` is re-read from its spill slot. */
static void emit_min_max(CodeBuf *cb, const LatLowered *low, int i, int dst, int lane,
                         int bank_off, bool avx2) {
    const LatInst *in = &low->insts[i];
    int a = load_operand(cb, low, in->arg0, bank_off, 14, lane, avx2);
    int b = load_operand(cb, low, in->arg1, bank_off, 15, lane, avx2);
    emit_vbinop(cb, in->op == LAT_OP_MIN ? 0x5D : 0x5F, 14, a, b, avx2);
    emit_vcmp(cb, 15, b, b, 3 /* UNORD_Q: all-ones where NaN */, avx2);
    if (low->reg_of[in->arg0] >= 0) {
        emit_vblendvps(cb, dst, 14, a, 15, avx2);
    } else {
        int red_count = low->mod->kernels[low->kernel_idx].reduce_param_count;
        int32_t off = spill_offset(red_count, low->spill_of[in->arg0], lane, low->spill_count);
        emit_vblendvps_mem_rbp(cb, dst, 14, off, 15, avx2);
    }
}

static void emit_single_inst(CodeBuf *cb, const LatLowered *low, int i,
                             int lane, int vec_width, int bank_off, bool avx2) {
    const LatInst *in = &low->insts[i];
    if (in->dead || in->hoisted) return;

    const LatKernel *k = &low->mod->kernels[low->kernel_idx];
    const LatPlan *pl = &low->mod->plans[low->plan_idx];

    int dst = (low->reg_of[i] >= 0) ? reg_for_inst(low, i, bank_off) : 14;

    switch (in->op) {
        case LAT_OP_CONST_F32: {
            int cidx = add_const_f32(cb, in->imm_f32);
            emit_vbroadcast_or_vmovss(cb, dst, R11, cidx * 4, avx2);
            store_result(cb, low, i, dst, lane, avx2);
            break;
        }
        case LAT_OP_LOAD_SCALAR: {
            emit_vbroadcast_or_vmovss(cb, dst, R13, in->arg0 * 4, avx2);
            store_result(cb, low, i, dst, lane, avx2);
            break;
        }
        case LAT_OP_LOAD_FIELD: {
            int pidx = in->arg0;
            int fidx = in->arg1;
            LatScalarType ftype = low->mod->tables[k->params[pidx].table_idx].fields[fidx].type;
            if (pl->layouts[pidx] == LAT_LAYOUT_SOA) {
                int sslot = low->table_stream_base[pidx] + fidx;
                int base = get_stream_base_gpr(cb, low, sslot);
                if (ftype == LAT_TYPE_U8) {
                    emit_vload_u8_f32(cb, dst, base, RBX, lane * vec_width, avx2);
                } else if (ftype == LAT_TYPE_U16) {
                    emit_vload_u16_f32(cb, dst, base, RBX, lane * vec_width * 2, avx2);
                } else if (ftype == LAT_TYPE_I16) {
                    emit_vload_i16_f32(cb, dst, base, RBX, lane * vec_width * 2, avx2);
                } else if (ftype == LAT_TYPE_I32) {
                    emit_vload_i32_f32(cb, dst, base, RBX, lane * vec_width * 4, avx2);
                } else {
                    emit_vload_sib_disp32(cb, dst, base, RBX, 2, lane * vec_width * 4, avx2);
                }
            } else {
                int sslot = low->table_stream_base[pidx];
                const LatTable *tbl = &low->mod->tables[k->params[pidx].table_idx];
                int base = get_stream_base_gpr(cb, low, sslot);
                emit_load_aos_field(cb, dst, base, tbl, fidx, lane, avx2);
            }
            store_result(cb, low, i, dst, lane, avx2);
            break;
        }
        case LAT_OP_STORE_FIELD: {
            int pidx = in->arg0;
            int fidx = in->arg1;
            LatScalarType ftype = low->mod->tables[k->params[pidx].table_idx].fields[fidx].type;

            if (pl->layouts[pidx] == LAT_LAYOUT_SOA) {
                int sslot = low->table_stream_base[pidx] + fidx;
                int base = get_stream_base_gpr(cb, low, sslot);
                if (ftype == LAT_TYPE_U8) {
                    int32_t disp = lane * vec_width;
                    if (low->where_inst >= 0) {
                        int mask = load_operand(cb, low, low->where_inst, bank_off, 15, lane, avx2);
                        emit_vload_u8_f32(cb, 14, base, RBX, disp, avx2);
                        emit_blend_val(cb, low, in->arg2, bank_off, mask, lane, avx2);
                        base = get_stream_base_gpr(cb, low, sslot);
                        emit_vstore_f32_u8(cb, base, RBX, disp, 14, avx2);
                    } else {
                        int val = load_operand(cb, low, in->arg2, bank_off, 14, lane, avx2);
                        emit_vstore_f32_u8(cb, base, RBX, disp, val, avx2);
                    }
                } else if (ftype == LAT_TYPE_U16) {
                    int32_t disp = lane * vec_width * 2;
                    if (low->where_inst >= 0) {
                        int mask = load_operand(cb, low, low->where_inst, bank_off, 15, lane, avx2);
                        emit_vload_u16_f32(cb, 14, base, RBX, disp, avx2);
                        emit_blend_val(cb, low, in->arg2, bank_off, mask, lane, avx2);
                        base = get_stream_base_gpr(cb, low, sslot);
                        emit_vstore_f32_u16(cb, base, RBX, disp, 14, avx2);
                    } else {
                        int val = load_operand(cb, low, in->arg2, bank_off, 14, lane, avx2);
                        emit_vstore_f32_u16(cb, base, RBX, disp, val, avx2);
                    }
                } else if (ftype == LAT_TYPE_I16) {
                    int32_t disp = lane * vec_width * 2;
                    if (low->where_inst >= 0) {
                        int mask = load_operand(cb, low, low->where_inst, bank_off, 15, lane, avx2);
                        emit_vload_i16_f32(cb, 14, base, RBX, disp, avx2);
                        emit_blend_val(cb, low, in->arg2, bank_off, mask, lane, avx2);
                        base = get_stream_base_gpr(cb, low, sslot);
                        emit_vstore_f32_i16(cb, base, RBX, disp, 14, avx2);
                    } else {
                        int val = load_operand(cb, low, in->arg2, bank_off, 14, lane, avx2);
                        emit_vstore_f32_i16(cb, base, RBX, disp, val, avx2);
                    }
                } else if (ftype == LAT_TYPE_I32) {
                    int32_t disp = lane * vec_width * 4;
                    if (low->where_inst >= 0) {
                        emit_where_store_f32_i32(cb, low, in->arg2, bank_off, lane, base, RBX, 2, disp, avx2);
                    } else {
                        int val = load_operand(cb, low, in->arg2, bank_off, 14, lane, avx2);
                        emit_vstore_f32_i32(cb, base, RBX, disp, val, avx2);
                    }
                } else {
                    int32_t disp = lane * vec_width * 4;
                    if (low->where_inst >= 0) {
                        /* Branchless predicated store: blend old with new under where mask */
                        int mask = load_operand(cb, low, low->where_inst, bank_off, 15, lane, avx2);
                        emit_vload_sib_disp32(cb, 14, base, RBX, 2, disp, avx2);
                        emit_blend_val(cb, low, in->arg2, bank_off, mask, lane, avx2);
                        if (cb->nontemporal_stores && avx2) emit_vstore_nt_sib_disp32(cb, base, RBX, 2, disp, 14);
                        else emit_vstore_sib_disp32(cb, base, RBX, 2, disp, 14, avx2);
                    } else {
                        int val = load_operand(cb, low, in->arg2, bank_off, 14, lane, avx2);
                        if (cb->nontemporal_stores && avx2) emit_vstore_nt_sib_disp32(cb, base, RBX, 2, disp, val);
                        else emit_vstore_sib_disp32(cb, base, RBX, 2, disp, val, avx2);
                    }
                }
            } else {
                int sslot = low->table_stream_base[pidx];
                const LatTable *tbl = &low->mod->tables[k->params[pidx].table_idx];
                int nfields = tbl->field_count;
                int base = get_stream_base_gpr(cb, low, sslot);
                if (low->where_inst >= 0 && ftype == LAT_TYPE_I32) {
                    /* No vectorized AoS i32 layout: this is the per-element store of the generic
                     * path below, predicated without the lossy f32 blend. */
                    int32_t disp = lane * aos_table_stride(tbl) + aos_field_byte_off(tbl, fidx);
                    emit_imul_rri32(cb, RCX, RBX, aos_table_stride(tbl));
                    emit_where_store_f32_i32(cb, low, in->arg2, bank_off, lane, base, RCX, 0, disp, false);
                    break;
                }
                int val;
                if (low->where_inst >= 0) {
                    /* Predicated AoS store: load existing AoS field into 14, blend with val under where mask */
                    emit_load_aos_field(cb, 14, base, tbl, fidx, lane, avx2);
                    int mask = load_operand(cb, low, low->where_inst, bank_off, 15, lane, avx2);
                    emit_blend_val(cb, low, in->arg2, bank_off, mask, lane, avx2);
                    base = get_stream_base_gpr(cb, low, sslot);
                    val = 14;
                } else {
                    val = load_operand(cb, low, in->arg2, bank_off, 14, lane, avx2);
                }
                if (avx2 && ftype == LAT_TYPE_F32 && nfields == 2) {
                    /* Vectorized 2-channel f32 AoS store: vpermq + vunpck + vblendps + vmovups */
                    int32_t disp = lane * 64;
                    uint8_t inv_mask = (fidx == 0) ? 0xAA : 0x55;
                    emit_vpermq_256(cb, 14, val, 0xD8);
                    emit_vunpcklps_256(cb, 15, 14, 14);
                    emit_vblendps_mem_sib(cb, 15, 15, base, RBX, 3, disp, inv_mask);
                    emit_vstore_sib_disp32(cb, base, RBX, 3, disp, 15, true);
                    emit_vunpckhps_256(cb, 15, 14, 14);
                    emit_vblendps_mem_sib(cb, 15, 15, base, RBX, 3, disp + 32, inv_mask);
                    emit_vstore_sib_disp32(cb, base, RBX, 3, disp + 32, 15, true);
                } else if (avx2 && ftype == LAT_TYPE_F32 && nfields == 4) {
                    /* Vectorized 4-channel f32 AoS store: vunpck + vpermq + vblendps + vmovups */
                    int32_t disp = lane * 128;
                    uint8_t inv_mask = (uint8_t)(~((1u << fidx) | (1u << (fidx + 4))));
                    if (val == 14) emit_vstore_base_disp32(cb, RSP, 0, 14, true);
                    emit_imul_rri32(cb, RCX, RBX, 16);
                    emit_vunpcklps_256(cb, 14, val, val);
                    emit_vpermq_256(cb, 15, 14, 0x50);
                    emit_vblendps_mem_sib(cb, 15, 15, base, RCX, 0, disp + 0, inv_mask);
                    emit_vstore_sib_disp32(cb, base, RCX, 0, disp + 0, 15, true);
                    emit_vpermq_256(cb, 15, 14, 0xFA);
                    emit_vblendps_mem_sib(cb, 15, 15, base, RCX, 0, disp + 64, inv_mask);
                    emit_vstore_sib_disp32(cb, base, RCX, 0, disp + 64, 15, true);
                    if (val == 14) emit_vload_base_disp32(cb, 14, RSP, 0, true);
                    emit_vunpckhps_256(cb, 14, val, val);
                    emit_vpermq_256(cb, 15, 14, 0x50);
                    emit_vblendps_mem_sib(cb, 15, 15, base, RCX, 0, disp + 32, inv_mask);
                    emit_vstore_sib_disp32(cb, base, RCX, 0, disp + 32, 15, true);
                    emit_vpermq_256(cb, 15, 14, 0xFA);
                    emit_vblendps_mem_sib(cb, 15, 15, base, RCX, 0, disp + 96, inv_mask);
                    emit_vstore_sib_disp32(cb, base, RCX, 0, disp + 96, 15, true);
                } else if (avx2 && ftype == LAT_TYPE_U8 && nfields == 3) {
                    /* Vectorized 3-channel u8 AoS (packed RGB24) store: clamp u8 + vpshufb + vpand/vpor */
                    int32_t disp = lane * 24;
                    uint8_t slo[16], shi[16], klo[16], khi[16];
                    memset(slo, 0x80, 16); memset(shi, 0x80, 16);
                    memset(klo, 0xFF, 16); memset(khi, 0xFF, 16);
                    for (int px = 0; px < 4; px++) {
                        slo[px * 3 + fidx] = (uint8_t)px;
                        klo[px * 3 + fidx] = 0x00;
                        shi[4 + px * 3 + fidx] = (uint8_t)(4 + px);
                        khi[4 + px * 3 + fidx] = 0x00;
                    }
                    int c_slo = add_const_128(cb, slo), c_klo = add_const_128(cb, klo);
                    int c_shi = add_const_128(cb, shi), c_khi = add_const_128(cb, khi);
                    /* Pack val (f32x8) -> 8 clamped u8s in low 64 bits of xmm14 (saturate, vpackssdw -> vpackuswb) */
                    emit_saturate_to_field_range(cb, 15, val, LAT_TYPE_U8, true);
                    emit_vcvtps2dq(cb, 14, 15, true);
                    emit_vex3(cb, 14, 0, 14, 1, 0, 14, 1, 1); emit8(cb, 0x6B); emit8(cb, 0xF6);
                    emit_vpermq_256(cb, 14, 14, 0xD8);
                    emit_vex3(cb, 14, 0, 14, 1, 0, 14, 0, 1); emit8(cb, 0x67); emit8(cb, 0xF6);
                    /* Save 8 packed bytes in [rsp+0] scratch slot (preserves base even if base == RAX) */
                    emit_imul_rri32(cb, RCX, RBX, 3);
                    /* vmovq [rsp+0], xmm14 (VEX.128.66.0F.WIG D6 /r) */
                    emit_vex3(cb, 14, 0, RSP, 1, 0, 0, 0, 1); emit8(cb, 0xD6); emit_modrm_base_disp32(cb, 14, RSP, 0);
                    /* Low 16 bytes [disp+0..15] */
                    emit_vex3(cb, 15, 0, R11, 2, 0, 14, 0, 1); emit8(cb, 0x00); emit_modrm_base_disp32(cb, 15, R11, c_slo * 4);
                    emit_vex3(cb, 14, RCX, base, 1, 0, 0, 0, 2); emit8(cb, 0x6F); emit_modrm_sib_disp32(cb, 14, base, RCX, 0, disp);
                    emit_vex3(cb, 14, 0, R11, 1, 0, 14, 0, 1); emit8(cb, 0xDB); emit_modrm_base_disp32(cb, 14, R11, c_klo * 4);
                    emit_vex3(cb, 14, 0, 15, 1, 0, 14, 0, 1); emit8(cb, 0xEB); emit8(cb, 0xF7);
                    emit_vex3(cb, 14, RCX, base, 1, 0, 0, 0, 2); emit8(cb, 0x7F); emit_modrm_sib_disp32(cb, 14, base, RCX, 0, disp);
                    /* High 16 bytes [disp+8..23]: reload xmm14 from [rsp+0] (VEX.128.F3.0F.WIG 7E /r) */
                    emit_vex3(cb, 14, 0, RSP, 1, 0, 0, 0, 2); emit8(cb, 0x7E); emit_modrm_base_disp32(cb, 14, RSP, 0);
                    emit_vex3(cb, 15, 0, R11, 2, 0, 14, 0, 1); emit8(cb, 0x00); emit_modrm_base_disp32(cb, 15, R11, c_shi * 4);
                    emit_vex3(cb, 14, RCX, base, 1, 0, 0, 0, 2); emit8(cb, 0x6F); emit_modrm_sib_disp32(cb, 14, base, RCX, 0, disp + 8);
                    emit_vex3(cb, 14, 0, R11, 1, 0, 14, 0, 1); emit8(cb, 0xDB); emit_modrm_base_disp32(cb, 14, R11, c_khi * 4);
                    emit_vex3(cb, 14, 0, 15, 1, 0, 14, 0, 1); emit8(cb, 0xEB); emit8(cb, 0xF7);
                    emit_vex3(cb, 14, RCX, base, 1, 0, 0, 0, 2); emit8(cb, 0x7F); emit_modrm_sib_disp32(cb, 14, base, RCX, 0, disp + 8);
                } else if (avx2 && ftype == LAT_TYPE_U8 && nfields == 4) {
                    /* Vectorized 4-channel u8 AoS (RGBA8) store: clamp u8 + vpand/vpor */
                    int32_t disp = lane * 32;
                    /* ymm14 = int32(round(saturate(val))) */
                    emit_saturate_to_field_range(cb, 15, val, LAT_TYPE_U8, true);
                    emit_vcvtps2dq(cb, 14, 15, true);
                    /* vpackssdw ymm14, ymm14, ymm14 (signed i16 so vpackuswb saturates >=32768 to 255!) */
                    emit_vex3(cb, 14, 0, 14, 1, 0, 14, 1, 1);
                    emit8(cb, 0x6B); emit8(cb, 0xF6);
                    /* vpermq ymm14, ymm14, 0xD8 */
                    emit_vpermq_256(cb, 14, 14, 0xD8);
                    /* vpackuswb xmm14, xmm14, xmm14 */
                    emit_vex3(cb, 14, 0, 14, 1, 0, 14, 0, 1);
                    emit8(cb, 0x67); emit8(cb, 0xF6);
                    /* vpmovzxbd ymm14, xmm14 */
                    emit_vex3(cb, 14, 0, 14, 2, 0, 0, 1, 1);
                    emit8(cb, 0x31); emit8(cb, 0xF6);
                    if (fidx > 0) emit_vpslld_imm_256(cb, 14, 14, (uint8_t)(fidx * 8));
                    int cidx = add_const_u32(cb, ~(0xFFu << (fidx * 8)));
                    emit_vbroadcast_or_vmovss(cb, 15, R11, cidx * 4, true);
                    /* vpand ymm15, ymm15, [base + rbx*4 + disp] */
                    emit_vex3(cb, 15, RBX, base, 1, 0, 15, 1, 1);
                    emit8(cb, 0xDB);
                    emit_modrm_sib_disp32(cb, 15, base, RBX, 2, disp);
                    emit_vpor_256(cb, 15, 15, 14);
                    emit_vstore_sib_disp32(cb, base, RBX, 2, disp, 15, true);
                } else {
                    int row_stride = aos_table_stride(tbl);
                    int foff = aos_field_byte_off(tbl, fidx);
                    int32_t disp = lane * row_stride + foff;
                    emit_imul_rri32(cb, RCX, RBX, row_stride);
                    emit_scalar_store_byte_idx(cb, base, RCX, disp, val, ftype);
                }
            }
            break;
        }
        case LAT_OP_EMIT_REDUCE: {
            int rslot = in->arg0;
            LatReduceOp rop = (LatReduceOp)in->arg1;
            int32_t acc_off = red_acc_offset(rslot);
            int val;

            if (low->where_inst >= 0) {
                /* Masked reduction: replace inactive lanes with reduction identity */
                int mask = load_operand(cb, low, low->where_inst, bank_off, 15, lane, avx2);
                emit_vbroadcast_or_vmovss(cb, 14, R11, reduce_identity_cpool(rop) * 4, avx2);
                emit_blend_val(cb, low, in->arg2, bank_off, mask, lane, avx2);
                val = 14;
            } else {
                val = load_operand(cb, low, in->arg2, bank_off, 14, lane, avx2);
            }
            emit_vload_base_disp32(cb, 15, RBP, acc_off, avx2);
            /* vminps/vmaxps return their second source when either input is NaN, so the
             * accumulator goes second: a NaN value is ignored (fminf/fmaxf) instead of
             * poisoning it until the next value overwrites it. */
            if (rop == LAT_RED_SUM) emit_vbinop(cb, reduce_opcode(rop), 15, 15, val, avx2);
            else emit_vbinop(cb, reduce_opcode(rop), 15, val, 15, avx2);
            emit_vstore_base_disp32(cb, RBP, acc_off, 15, avx2);
            break;
        }
        case LAT_OP_ADD:
        case LAT_OP_SUB:
        case LAT_OP_MUL:
        case LAT_OP_DIV: {
            int s1 = load_operand(cb, low, in->arg0, bank_off, 14, lane, avx2);
            int s2 = load_operand(cb, low, in->arg1, bank_off, 15, lane, avx2);
            uint8_t op = 0x58;
            if (in->op == LAT_OP_SUB) op = 0x5C;
            else if (in->op == LAT_OP_MUL) op = 0x59;
            else if (in->op == LAT_OP_DIV) op = 0x5E;
            emit_vbinop(cb, op, dst, s1, s2, avx2);
            store_result(cb, low, i, dst, lane, avx2);
            break;
        }
        case LAT_OP_MIN:
        case LAT_OP_MAX:
            emit_min_max(cb, low, i, dst, lane, bank_off, avx2);
            store_result(cb, low, i, dst, lane, avx2);
            break;
        case LAT_OP_CMP: {
            int s1 = load_operand(cb, low, in->arg0, bank_off, 14, lane, avx2);
            int s2 = load_operand(cb, low, in->arg1, bank_off, 15, lane, avx2);
            emit_vcmp(cb, dst, s1, s2, (uint8_t)in->arg2, avx2);
            store_result(cb, low, i, dst, lane, avx2);
            break;
        }
        case LAT_OP_MASK_AND:
        case LAT_OP_MASK_OR: {
            int s1 = load_operand(cb, low, in->arg0, bank_off, 14, lane, avx2);
            int s2 = load_operand(cb, low, in->arg1, bank_off, 15, lane, avx2);
            /* vandps = 0x54, vorps = 0x56 */
            emit_vbitop(cb, in->op == LAT_OP_MASK_AND ? 0x54 : 0x56, dst, s1, s2, avx2);
            store_result(cb, low, i, dst, lane, avx2);
            break;
        }
        case LAT_OP_NEG: {
            int s1 = load_operand(cb, low, in->arg0, bank_off, 14, lane, avx2);
            emit_vbroadcast_or_vmovss(cb, 15, R11, CPOOL_SIGN_MASK * 4, avx2);
            emit_vbitop(cb, 0x57, dst, s1, 15, avx2);
            store_result(cb, low, i, dst, lane, avx2);
            break;
        }
        case LAT_OP_ABS: {
            int s1 = load_operand(cb, low, in->arg0, bank_off, 14, lane, avx2);
            emit_vbroadcast_or_vmovss(cb, 15, R11, CPOOL_ABS_MASK * 4, avx2);
            emit_vbitop(cb, 0x54, dst, s1, 15, avx2);
            store_result(cb, low, i, dst, lane, avx2);
            break;
        }
        case LAT_OP_SQRT: {
            int s1 = load_operand(cb, low, in->arg0, bank_off, 14, lane, avx2);
            emit_vsqrt(cb, dst, s1, avx2);
            store_result(cb, low, i, dst, lane, avx2);
            break;
        }
        case LAT_OP_ROUND_SAT: {
            /* Same saturate + round-to-nearest-even as the narrowing store, then back to f32
             * (an i32 INT32_MAX lane widens to 2^31, matching the reload). work != s1 since
             * the saturate reads s1 after writing work; tmp is whichever of ymm14/15 work is
             * not, and only written once s1 has been consumed (s1 may be ymm14). */
            LatScalarType ft = (LatScalarType)in->arg1;
            int s1 = load_operand(cb, low, in->arg0, bank_off, 14, lane, avx2);
            int work = (dst == s1) ? 15 : dst;
            emit_saturate_to_field_range(cb, work, s1, ft, avx2);
            if (ft == LAT_TYPE_I32) emit_cvt_saturated_i32(cb, work, (work == 14) ? 15 : 14, avx2);
            else emit_vcvtps2dq(cb, work, work, avx2);
            emit_vcvtdq2ps(cb, dst, work, avx2);
            store_result(cb, low, i, dst, lane, avx2);
            break;
        }
        case LAT_OP_FMA: {
            int a = load_operand(cb, low, in->arg0, bank_off, 14, lane, avx2);
            int b = load_operand(cb, low, in->arg1, bank_off, 15, lane, avx2);
            if (low->reg_of[in->arg2] >= 0) {
                int c = reg_for_inst(low, in->arg2, bank_off);
                emit_vfma(cb, dst, a, b, c, avx2);
            } else {
                int red_count = k->reduce_param_count;
                int32_t off = spill_offset(red_count, low->spill_of[in->arg2], lane, low->spill_count);
                if (dst != a && dst != b) {
                    emit_vload_base_disp32(cb, dst, RBP, off, avx2);
                    emit_vfma(cb, dst, a, b, dst, avx2);
                } else {
                    int other = (dst == a) ? b : a;
                    int L = avx2 ? 1 : 0;
                    uint8_t op213 = avx2 ? 0xA8 : 0xA9;
                    emit_vex3(cb, dst, 0, RBP, 2, 0, other, L, 1);
                    emit8(cb, op213);
                    emit_modrm_base_disp32(cb, dst, RBP, off);
                }
            }
            store_result(cb, low, i, dst, lane, avx2);
            break;
        }
        case LAT_OP_SELECT: {
            /* Only xmm14/15 are scratch (13 is allocatable), so a spilled true value is
             * blended straight from its stack slot instead of being reloaded. */
            int m = load_operand(cb, low, in->arg0, bank_off, 14, lane, avx2);
            int f = load_operand(cb, low, in->arg2, bank_off, 15, lane, avx2);
            if (low->reg_of[in->arg1] >= 0) {
                emit_vblendvps(cb, dst, f, reg_for_inst(low, in->arg1, bank_off), m, avx2);
            } else {
                int32_t off = spill_offset(k->reduce_param_count, low->spill_of[in->arg1], lane, low->spill_count);
                emit_vblendvps_mem_rbp(cb, dst, f, off, m, avx2);
            }
            store_result(cb, low, i, dst, lane, avx2);
            break;
        }
        case LAT_OP_LOAD_UBO:
        case LAT_OP_LOAD_PUSH_CONST:
        case LAT_OP_SAMPLE2D_CH:
        case LAT_OP_SAMPLE2D_SHAD:
        case LAT_OP_DISCARD:
        case LAT_OP_SIN:
        case LAT_OP_COS:
        case LAT_OP_FLOOR:
        case LAT_OP_FRACT:
        case LAT_OP_EXP:
        case LAT_OP_POW:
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
            break;
    }
}

static double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static void emit_add_rr(CodeBuf *cb, int dst, int src) {
    emit_rex(cb, 1, src >> 3, 0, dst >> 3);
    emit8(cb, 0x01);
    emit8(cb, (uint8_t)(0xC0 | ((src & 7) << 3) | (dst & 7)));
}

static void emit_sub_rr(CodeBuf *cb, int dst, int src) {
    emit_rex(cb, 1, src >> 3, 0, dst >> 3);
    emit8(cb, 0x29);
    emit8(cb, (uint8_t)(0xC0 | ((src & 7) << 3) | (dst & 7)));
}

static void emit_imul_rr(CodeBuf *cb, int dst, int src) {
    emit_rex(cb, 1, dst >> 3, 0, src >> 3);
    emit8(cb, 0x0F); emit8(cb, 0xAF);
    emit8(cb, (uint8_t)(0xC0 | ((dst & 7) << 3) | (src & 7)));
}

static void emit_test_rr(CodeBuf *cb, int a, int b) {
    emit_rex(cb, 1, b >> 3, 0, a >> 3);
    emit8(cb, 0x85);
    emit8(cb, (uint8_t)(0xC0 | ((b & 7) << 3) | (a & 7)));
}

static void emit_cmovs_rr(CodeBuf *cb, int dst, int src) {
    emit_rex(cb, 1, dst >> 3, 0, src >> 3);
    emit8(cb, 0x0F); emit8(cb, 0x48);
    emit8(cb, (uint8_t)(0xC0 | ((dst & 7) << 3) | (src & 7)));
}

static void emit_cmovg_rr(CodeBuf *cb, int dst, int src) {
    emit_rex(cb, 1, dst >> 3, 0, src >> 3);
    emit8(cb, 0x0F); emit8(cb, 0x4F);
    emit8(cb, (uint8_t)(0xC0 | ((dst & 7) << 3) | (src & 7)));
}

static size_t emit_jmp_rel32(CodeBuf *cb) {
    emit8(cb, 0xE9);
    size_t off = cb->len;
    emit32(cb, 0);
    return off;
}

/* dst = 1.0 when (x + off_x, y + off_y) is inside the width x height grid, else 0.0.
 * The unclamped (interior AVX2) loop only runs where every LOAD_FIELD offset, these included,
 * stays inside the grid, so there the answer is always 1.0. */
static void emit_in_bounds_test_2d(CodeBuf *cb, int dst, int16_t off_x, int16_t off_y, bool clamped) {
    int one = add_const_f32(cb, 1.0f);
    emit_vbroadcast_or_vmovss(cb, dst, R11, one * 4, !clamped);
    if (!clamped) return;
    size_t outside[2];
    /* x + off_x, y + off_y as unsigned: a negative coordinate compares above any size */
    emit_mov_rr(cb, RCX, RBX);
    if (off_x != 0) emit_add_ri32(cb, RCX, off_x);
    emit_mov_rm_disp32(cb, RAX, RSP, 0);                /* width */
    emit_cmp_rr(cb, RCX, RAX);
    emit8(cb, 0x0F); emit8(cb, 0x83); outside[0] = cb->len; emit32(cb, 0); /* jae outside */
    emit_mov_rr(cb, RCX, R14);
    if (off_y != 0) emit_add_ri32(cb, RCX, off_y);
    emit_mov_rm_disp32(cb, RAX, RSP, 8);                /* height */
    emit_cmp_rr(cb, RCX, RAX);
    emit8(cb, 0x0F); emit8(cb, 0x83); outside[1] = cb->len; emit32(cb, 0); /* jae outside */
    size_t done = emit_jmp_rel32(cb);
    for (int j = 0; j < 2; j++) patch32(cb, outside[j], (int32_t)((int64_t)cb->len - (int64_t)(outside[j] + 4)));
    emit_vbitop(cb, 0x57, dst, dst, dst, false);        /* vxorps dst, dst, dst */
    patch32(cb, done, (int32_t)((int64_t)cb->len - (int64_t)(done + 4)));
}

/* Emit one instruction inside a 2D stencil loop.
 * R14 = y, R15 = y*stride, RBX = x.
 * [rsp+0]=width, [rsp+8]=height, [rsp+16]=stride, [rsp+24]=tmp_cy_stride.
 * When clamped == false (interior AVX2): direct sliding-window load at (y+dy)*stride + x + dx.
 * When clamped == true  (border scalar): clamps cx in [0, width-1], cy in [0, height-1]. */
static void emit_single_inst_2d(CodeBuf *cb, const LatLowered *low, int i, bool avx2, bool clamped) {
    const LatInst *in = &low->insts[i];
    if (in->dead || in->hoisted) return;

    const LatKernel *k = &low->mod->kernels[low->kernel_idx];

    if (in->op == LAT_OP_LOAD_FIELD && in->in_bounds_test) {
        int dst = (low->reg_of[i] >= 0) ? low->reg_of[i] : 14;
        emit_in_bounds_test_2d(cb, dst, in->off_x, in->off_y, clamped);
        store_result(cb, low, i, dst, 0, avx2);
        return;
    }
    if (in->op == LAT_OP_LOAD_FIELD) {
        int dst = (low->reg_of[i] >= 0) ? low->reg_of[i] : 14;
        int pidx = in->arg0;
        int fidx = in->arg1;
        LatScalarType ftype = low->mod->tables[k->params[pidx].table_idx].fields[fidx].type;
        int sslot = low->table_stream_base[pidx] + fidx;
        int elem_sz = (ftype == LAT_TYPE_U8) ? 1 : (ftype == LAT_TYPE_U16 || ftype == LAT_TYPE_I16 ? 2 : 4);

        if (!clamped) {
            /* RCX = r15 (y*stride) + rbx (x) + off_y * stride */
            emit_mov_rr(cb, RCX, R15);
            emit_add_rr(cb, RCX, RBX);
            if (in->off_y != 0) {
                emit_mov_rm_disp32(cb, RAX, RSP, 16); /* stride */
                if (in->off_y == 1) {
                    emit_add_rr(cb, RCX, RAX);
                } else if (in->off_y == -1) {
                    emit_sub_rr(cb, RCX, RAX);
                } else {
                    emit_imul_rri32(cb, RAX, RAX, in->off_y);
                    emit_add_rr(cb, RCX, RAX);
                }
            }
            int base = get_stream_base_gpr(cb, low, sslot);
            int32_t disp = (int32_t)in->off_x * elem_sz;
            if (ftype == LAT_TYPE_U8) emit_vload_u8_f32(cb, dst, base, RCX, disp, avx2);
            else if (ftype == LAT_TYPE_U16) emit_vload_u16_f32(cb, dst, base, RCX, disp, avx2);
            else if (ftype == LAT_TYPE_I16) emit_vload_i16_f32(cb, dst, base, RCX, disp, avx2);
            else if (ftype == LAT_TYPE_I32) emit_vload_i32_f32(cb, dst, base, RCX, disp, avx2);
            else emit_vload_sib_disp32(cb, dst, base, RCX, 2, disp, avx2);
        } else {
            /* Clamped cy = clamp(y + off_y, 0, height - 1) */
            emit_mov_rr(cb, RCX, R14);
            if (in->off_y != 0) emit_add_ri32(cb, RCX, in->off_y);
            emit_xor_rr32(cb, RAX, RAX);
            emit_test_rr(cb, RCX, RCX);
            emit_cmovs_rr(cb, RCX, RAX);
            emit_mov_rm_disp32(cb, RAX, RSP, 8); /* height */
            emit_sub_ri32(cb, RAX, 1);
            emit_cmp_rr(cb, RCX, RAX);
            emit_cmovg_rr(cb, RCX, RAX);
            emit_mov_rm_disp32(cb, RAX, RSP, 16); /* stride */
            emit_imul_rr(cb, RCX, RAX);
            emit_mov_mr_disp32(cb, RSP, 24, RCX); /* [rsp+24] = cy * stride */

            /* Clamped cx = clamp(x + off_x, 0, width - 1) */
            emit_mov_rr(cb, RCX, RBX);
            if (in->off_x != 0) emit_add_ri32(cb, RCX, in->off_x);
            emit_xor_rr32(cb, RAX, RAX);
            emit_test_rr(cb, RCX, RCX);
            emit_cmovs_rr(cb, RCX, RAX);
            emit_mov_rm_disp32(cb, RAX, RSP, 0); /* width */
            emit_sub_ri32(cb, RAX, 1);
            emit_cmp_rr(cb, RCX, RAX);
            emit_cmovg_rr(cb, RCX, RAX);
            emit_mov_rm_disp32(cb, RAX, RSP, 24);
            emit_add_rr(cb, RCX, RAX); /* RCX = cy*stride + cx */

            int base = get_stream_base_gpr(cb, low, sslot);
            if (ftype == LAT_TYPE_U8) emit_vload_u8_f32(cb, dst, base, RCX, 0, false);
            else if (ftype == LAT_TYPE_U16) emit_vload_u16_f32(cb, dst, base, RCX, 0, false);
            else if (ftype == LAT_TYPE_I16) emit_vload_i16_f32(cb, dst, base, RCX, 0, false);
            else if (ftype == LAT_TYPE_I32) emit_vload_i32_f32(cb, dst, base, RCX, 0, false);
            else emit_vload_sib_disp32(cb, dst, base, RCX, 2, 0, false);
        }
        store_result(cb, low, i, dst, 0, avx2);
        return;
    }

    if (in->op == LAT_OP_STORE_FIELD) {
        int pidx = in->arg0;
        int fidx = in->arg1;
        LatScalarType ftype = low->mod->tables[k->params[pidx].table_idx].fields[fidx].type;
        int sslot = low->table_stream_base[pidx] + fidx;
        emit_mov_rr(cb, RCX, R15);
        emit_add_rr(cb, RCX, RBX);
        int base = get_stream_base_gpr(cb, low, sslot);
        if (low->where_inst >= 0 && ftype == LAT_TYPE_I32) {
            emit_where_store_f32_i32(cb, low, in->arg2, 0, 0, base, RCX, 2, 0, avx2);
        } else if (low->where_inst >= 0) {
            int mask = load_operand(cb, low, low->where_inst, 0, 15, 0, avx2);
            if (ftype == LAT_TYPE_U8) emit_vload_u8_f32(cb, 14, base, RCX, 0, avx2);
            else if (ftype == LAT_TYPE_U16) emit_vload_u16_f32(cb, 14, base, RCX, 0, avx2);
            else if (ftype == LAT_TYPE_I16) emit_vload_i16_f32(cb, 14, base, RCX, 0, avx2);
            else emit_vload_sib_disp32(cb, 14, base, RCX, 2, 0, avx2);
            emit_blend_val(cb, low, in->arg2, 0, mask, 0, avx2);
            base = get_stream_base_gpr(cb, low, sslot);
            if (ftype == LAT_TYPE_U8) emit_vstore_f32_u8(cb, base, RCX, 0, 14, avx2);
            else if (ftype == LAT_TYPE_U16) emit_vstore_f32_u16(cb, base, RCX, 0, 14, avx2);
            else if (ftype == LAT_TYPE_I16) emit_vstore_f32_i16(cb, base, RCX, 0, 14, avx2);
            else emit_vstore_sib_disp32(cb, base, RCX, 2, 0, 14, avx2);
        } else {
            int val = load_operand(cb, low, in->arg2, 0, 14, 0, avx2);
            if (ftype == LAT_TYPE_U8) emit_vstore_f32_u8(cb, base, RCX, 0, val, avx2);
            else if (ftype == LAT_TYPE_U16) emit_vstore_f32_u16(cb, base, RCX, 0, val, avx2);
            else if (ftype == LAT_TYPE_I16) emit_vstore_f32_i16(cb, base, RCX, 0, val, avx2);
            else if (ftype == LAT_TYPE_I32) emit_vstore_f32_i32(cb, base, RCX, 0, val, avx2);
            else emit_vstore_sib_disp32(cb, base, RCX, 2, 0, val, avx2);
        }
        return;
    }

    emit_single_inst(cb, low, i, 0, avx2 ? 8 : 1, 0, avx2);
}

/* 2D Strided Stencil Kernel Compiler:
 * ABI: void fn(float **streams, const float *scalars, int64_t width, int64_t height, int64_t stride[, uint64_t y_range]) */
static bool lat_compile_x64_2d(const LatLowered *low, LatCompiled *out, bool y_range_from_r9, bool return_thunk) {
    double t0 = now_us();
    memset(out, 0, sizeof(*out));
    const LatKernel *k = &low->mod->kernels[low->kernel_idx];
    const LatPlan *pl = &low->mod->plans[low->plan_idx];
    if (k->reduce_param_count > 0) {
        fprintf(stderr, "x64 2D stencil error: reductions are not supported in 2D stencil kernels\n");
        return false;
    }
    for (int p = 0; p < k->param_count; p++) {
        if (k->params[p].kind == LAT_PARAM_TABLE && pl->layouts[p] == LAT_LAYOUT_AOS) {
            fprintf(stderr, "x64 2D stencil error: AoS layout is not supported in 2D stencil kernels\n");
            return false;
        }
    }
    bool avx2 = (pl->vec_mode == LAT_VEC_AVX2);

    int max_dx = 0, max_dy = 0;
    for (int i = 0; i < low->inst_count; i++) {
        if (low->insts[i].op == LAT_OP_LOAD_FIELD) {
            int ax = low->insts[i].off_x < 0 ? -low->insts[i].off_x : low->insts[i].off_x;
            int ay = low->insts[i].off_y < 0 ? -low->insts[i].off_y : low->insts[i].off_y;
            if (ax > max_dx) max_dx = ax;
            if (ay > max_dy) max_dy = ay;
        }
    }

    CodeBuf cb;
    cb_init(&cb);
    cb.return_thunk = return_thunk;

    emit_push(&cb, RBP);
    emit_mov_rr(&cb, RBP, RSP);
    cb_unwind(&cb, LAT_UNWIND_SET_FRAME, RBP, 0);
    emit_push(&cb, RBX);
    emit_push(&cb, R12);
    emit_push(&cb, R13);
    emit_push(&cb, R14);
    emit_push(&cb, R15);

    int frame_bytes = 56 + low->spill_count * 32;
    frame_bytes = ((frame_bytes + 15) & ~15) + 8;
    emit_sub_ri32(&cb, RSP, frame_bytes);
    cb_unwind(&cb, LAT_UNWIND_ALLOC, RSP, frame_bytes);

    /* Save ABI args BEFORE stream pointer hoisting clobbers rdi/rsi/rdx/r8/r9 */
    emit_mov_rr(&cb, R12, RDI);           /* streams */
    emit_mov_rr(&cb, R13, RSI);           /* scalars */
    emit_mov_mr_disp32(&cb, RSP, 0, RDX); /* width   */
    emit_mov_mr_disp32(&cb, RSP, 8, RCX); /* height  */
    emit_mov_mr_disp32(&cb, RSP, 16, R8); /* stride  */
    if (y_range_from_r9) {
        /* r9 = (uint32_t)y_start | ((uint64_t)y_end << 32) */
        /* mov r14d, r9d (zero-extends 32->64) */
        emit8(&cb, 0x45); emit8(&cb, 0x89); emit8(&cb, 0xCE);
        /* mov rax, r9; shr rax, 32; mov [rsp+40], rax */
        emit_mov_rr(&cb, RAX, R9);
        emit8(&cb, 0x48); emit8(&cb, 0xC1); emit8(&cb, 0xE8); emit8(&cb, 32);
        emit_mov_mr_disp32(&cb, RSP, 40, RAX);
        /* r15 = y_start * stride */
        emit_mov_rr(&cb, R15, R14);
        emit_imul_rr(&cb, R15, R8);
    } else {
        emit_xor_rr32(&cb, R14, R14);
        emit_xor_rr32(&cb, R15, R15);
        emit_mov_mr_disp32(&cb, RSP, 40, RCX); /* y_end = height */
    }

    size_t cpool_disp_off = emit_lea_rip(&cb, R11);

    for (int s = 0; s < low->total_streams; s++) {
        if (low->stream_gpr[s] >= 0) {
            emit_mov_rm_disp32(&cb, low->stream_gpr[s], R12, s * 8);
        }
    }
    for (int i = 0; i < low->inst_count; i++) {
        const LatInst *in = &low->insts[i];
        if (in->dead || !in->hoisted) continue;
        int reg = low->reg_of[i];
        if (in->op == LAT_OP_LOAD_SCALAR) {
            emit_vbroadcast_or_vmovss(&cb, reg, R13, in->arg0 * 4, avx2);
        } else if (in->op == LAT_OP_CONST_F32) {
            int cidx = add_const_f32(&cb, in->imm_f32);
            emit_vbroadcast_or_vmovss(&cb, reg, R11, cidx * 4, avx2);
        }
    }

    /* Precompute x_vec_end: if (width - 2*max_dx) >= 8 then max_dx + ((width - 2*max_dx) & ~7) else 0 */
    emit_mov_rm_disp32(&cb, RAX, RSP, 0); /* width */
    if (max_dx > 0) emit_sub_ri32(&cb, RAX, 2 * max_dx);
    emit_xor_rr32(&cb, RCX, RCX);
    emit_test_rr(&cb, RAX, RAX);
    emit_cmovs_rr(&cb, RAX, RCX);
    emit_and_ri32(&cb, RAX, ~7);
    if (max_dx > 0) {
        emit_mov_rr(&cb, RCX, RAX);
        emit_add_ri32(&cb, RCX, max_dx);
        emit_test_rr(&cb, RAX, RAX);
        emit_rex(&cb, 1, RAX >> 3, 0, RCX >> 3);
        emit8(&cb, 0x0F); emit8(&cb, 0x45); /* cmovnz rax, rcx */
        emit8(&cb, (uint8_t)(0xC0 | ((RAX & 7) << 3) | (RCX & 7)));
    }
    emit_mov_mr_disp32(&cb, RSP, 32, RAX); /* [rsp+32] = x_vec_end */

    /* Outer loop: y = R14 .. [rsp+40] (y_end); R15 = y * stride */
    emit_mov_rm_disp32(&cb, RAX, RSP, 40); /* y_end */
    emit_cmp_rr(&cb, R14, RAX);
    size_t skip_y_jge = emit_jge_rel32(&cb);

    size_t y_loop_top = cb.len;

    /* Check if interior row: y >= max_dy && y < height - max_dy */
    size_t to_border_row1 = 0, to_border_row2 = 0;
    if (avx2) {
        emit_xor_rr32(&cb, RAX, RAX);
        if (max_dy > 0) emit_add_ri32(&cb, RAX, max_dy);
        emit_cmp_rr(&cb, R14, RAX);
        /* jl border_row */
        emit8(&cb, 0x0F); emit8(&cb, 0x8C); to_border_row1 = cb.len; emit32(&cb, 0);

        emit_mov_rm_disp32(&cb, RAX, RSP, 8);
        if (max_dy > 0) emit_sub_ri32(&cb, RAX, max_dy);
        emit_cmp_rr(&cb, R14, RAX);
        to_border_row2 = emit_jge_rel32(&cb);

        /* --- Interior row: [0..max_dx) clamped scalar, [max_dx..x_vec_end) AVX2, [x_vec_end..width) clamped scalar --- */
        emit_xor_rr32(&cb, RBX, RBX);
        if (max_dx > 0) {
            emit_mov_rm_disp32(&cb, RAX, RSP, 0); /* width */
            emit_xor_rr32(&cb, RCX, RCX);
            emit_add_ri32(&cb, RCX, max_dx);
            emit_cmp_rr(&cb, RAX, RCX);
            emit_cmovg_rr(&cb, RAX, RCX); /* min(width, max_dx) */
            emit_cmp_rr(&cb, RBX, RAX);
            size_t skip_left = emit_jge_rel32(&cb);
            size_t left_top = cb.len;
            for (int i = 0; i < low->inst_count; i++) emit_single_inst_2d(&cb, low, i, false, true);
            emit_add_ri32(&cb, RBX, 1);
            emit_mov_rm_disp32(&cb, RAX, RSP, 0);
            emit_xor_rr32(&cb, RCX, RCX); emit_add_ri32(&cb, RCX, max_dx);
            emit_cmp_rr(&cb, RAX, RCX); emit_cmovg_rr(&cb, RAX, RCX);
            emit_cmp_rr(&cb, RBX, RAX);
            emit_jl_target(&cb, left_top);
            patch32(&cb, skip_left, (int32_t)((int64_t)cb.len - (int64_t)(skip_left + 4)));
        }

        /* Fast AVX2 interior loop (8 pixels per iteration, zero clamping!) */
        emit_mov_rm_disp32(&cb, RAX, RSP, 32); /* x_vec_end */
        emit_cmp_rr(&cb, RBX, RAX);
        size_t skip_vec = emit_jge_rel32(&cb);
        size_t vec_top = cb.len;
        for (int i = 0; i < low->inst_count; i++) emit_single_inst_2d(&cb, low, i, true, false);
        emit_add_ri32(&cb, RBX, 8);
        emit_mov_rm_disp32(&cb, RAX, RSP, 32);
        emit_cmp_rr(&cb, RBX, RAX);
        emit_jl_target(&cb, vec_top);
        patch32(&cb, skip_vec, (int32_t)((int64_t)cb.len - (int64_t)(skip_vec + 4)));

        /* Right border / scalar tail [rbx .. width) */
        emit_mov_rm_disp32(&cb, RAX, RSP, 0);
        emit_cmp_rr(&cb, RBX, RAX);
        size_t skip_right = emit_jge_rel32(&cb);
        size_t right_top = cb.len;
        for (int i = 0; i < low->inst_count; i++) emit_single_inst_2d(&cb, low, i, false, true);
        emit_add_ri32(&cb, RBX, 1);
        emit_mov_rm_disp32(&cb, RAX, RSP, 0);
        emit_cmp_rr(&cb, RBX, RAX);
        emit_jl_target(&cb, right_top);
        patch32(&cb, skip_right, (int32_t)((int64_t)cb.len - (int64_t)(skip_right + 4)));

        size_t jmp_row_done = emit_jmp_rel32(&cb);

        /* --- Border row (top/bottom): clamped scalar across full width --- */
        patch32(&cb, to_border_row1, (int32_t)((int64_t)cb.len - (int64_t)(to_border_row1 + 4)));
        patch32(&cb, to_border_row2, (int32_t)((int64_t)cb.len - (int64_t)(to_border_row2 + 4)));
        emit_xor_rr32(&cb, RBX, RBX);
        emit_mov_rm_disp32(&cb, RAX, RSP, 0);
        emit_cmp_rr(&cb, RBX, RAX);
        size_t skip_brow = emit_jge_rel32(&cb);
        size_t brow_top = cb.len;
        for (int i = 0; i < low->inst_count; i++) emit_single_inst_2d(&cb, low, i, false, true);
        emit_add_ri32(&cb, RBX, 1);
        emit_mov_rm_disp32(&cb, RAX, RSP, 0);
        emit_cmp_rr(&cb, RBX, RAX);
        emit_jl_target(&cb, brow_top);
        patch32(&cb, skip_brow, (int32_t)((int64_t)cb.len - (int64_t)(skip_brow + 4)));

        patch32(&cb, jmp_row_done, (int32_t)((int64_t)cb.len - (int64_t)(jmp_row_done + 4)));
    } else {
        emit_xor_rr32(&cb, RBX, RBX);
        emit_mov_rm_disp32(&cb, RAX, RSP, 0);
        emit_cmp_rr(&cb, RBX, RAX);
        size_t skip_srow = emit_jge_rel32(&cb);
        size_t srow_top = cb.len;
        for (int i = 0; i < low->inst_count; i++) emit_single_inst_2d(&cb, low, i, false, true);
        emit_add_ri32(&cb, RBX, 1);
        emit_mov_rm_disp32(&cb, RAX, RSP, 0);
        emit_cmp_rr(&cb, RBX, RAX);
        emit_jl_target(&cb, srow_top);
        patch32(&cb, skip_srow, (int32_t)((int64_t)cb.len - (int64_t)(skip_srow + 4)));
    }

    /* Next row: y++, r15 += stride */
    emit_add_ri32(&cb, R14, 1);
    emit_mov_rm_disp32(&cb, RAX, RSP, 16);
    emit_add_rr(&cb, R15, RAX);
    emit_mov_rm_disp32(&cb, RAX, RSP, 40);
    emit_cmp_rr(&cb, R14, RAX);
    emit_jl_target(&cb, y_loop_top);

    patch32(&cb, skip_y_jge, (int32_t)((int64_t)cb.len - (int64_t)(skip_y_jge + 4)));

    if (avx2) { emit8(&cb, 0xC5); emit8(&cb, 0xF8); emit8(&cb, 0x77); }

    emit_add_ri32(&cb, RSP, frame_bytes);
    cb_unwind(&cb, LAT_UNWIND_FREE, RSP, frame_bytes);
    emit_pop(&cb, R15); emit_pop(&cb, R14); emit_pop(&cb, R13);
    emit_pop(&cb, R12); emit_pop(&cb, RBX); emit_pop(&cb, RBP);
    emit_ret(&cb);

    while (cb.len & 3) emit8(&cb, 0x90);
    size_t cpool_start = cb.len;
    patch32(&cb, cpool_disp_off, (int32_t)((int64_t)cpool_start - (int64_t)(cpool_disp_off + 4)));
    for (int i = 0; i < cb.const_count; i++) emit32(&cb, cb.consts[i]);

    if (cb.oom) { free(cb.buf); return false; }
    size_t page = 4096;
    size_t msz = (cb.len + page - 1) & ~(page - 1);
    void *mem = mmap(NULL, msz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mem == MAP_FAILED) { free(cb.buf); return false; }
    memcpy(mem, cb.buf, cb.len);
    if (mprotect(mem, msz, PROT_READ | PROT_EXEC) != 0) { munmap(mem, msz); free(cb.buf); return false; }
    out->code = (uint8_t *)mem;
    copy_return_thunk_jmps(out, &cb);
    out->code_size = cb.len;
    out->mmap_size = msz;
    out->fn = (LatKernelFn)mem;
    cb_copy_unwind(&cb, out);
    out->compile_us = now_us() - t0;
    free(cb.buf);
    return true;
}

/* Fixed-size 4x4 / 8x8 Register-Resident Block Kernel Compiler (with optional AVX2 transpose)
 * ABI: void fn(float *src, float *dst, const float *scalars, int64_t src_stride, int64_t dst_stride) */
static bool lat_compile_x64_block(const LatLowered *low, LatCompiled *out, bool return_thunk) {
    double t0 = now_us();
    memset(out, 0, sizeof(*out));
    const LatKernel *k = &low->mod->kernels[low->kernel_idx];
    const LatPlan *pl = &low->mod->plans[low->plan_idx];
    if (k->reduce_param_count > 0) {
        fprintf(stderr, "x64 block error: reductions are not supported in block kernels\n");
        return false;
    }
    if (low->where_inst >= 0) {
        fprintf(stderr, "x64 block error: 'where' predicates are not supported in block kernels\n");
        return false;
    }
    int bs = pl->block_size; /* 4 or 8 */
    bool is8 = (bs == 8);
    /* Field index == row index; sema guarantees one f32 table with <= bs fields */
    uint32_t stored_rows = 0;
    for (int i = 0; i < low->inst_count; i++) {
        const LatInst *in = &low->insts[i];
        if (in->dead || (in->op != LAT_OP_LOAD_FIELD && in->op != LAT_OP_STORE_FIELD)) continue;
        if (in->arg1 >= bs) {
            fprintf(stderr, "x64 block error: field %d is outside the %dx%d block\n", in->arg1, bs, bs);
            return false;
        }
        if (in->op == LAT_OP_STORE_FIELD) stored_rows |= 1u << in->arg1;
    }

    CodeBuf cb;
    cb_init(&cb);
    cb.return_thunk = return_thunk;

    emit_push(&cb, RBP);
    emit_mov_rr(&cb, RBP, RSP);
    cb_unwind(&cb, LAT_UNWIND_SET_FRAME, RBP, 0);
    emit_push(&cb, RBX);
    emit_push(&cb, R12);
    emit_push(&cb, R13);
    emit_push(&cb, R14);
    emit_push(&cb, R15);

    /* Stack: [rsp + 0 .. bs*32-1] holds rows before in-register transpose (if pl->transpose) */
    int tr_bytes = pl->transpose ? 256 : 0;
    int frame_bytes = tr_bytes + 8 + low->spill_count * 32;
    frame_bytes = ((frame_bytes + 15) & ~15) + 8;
    emit_sub_ri32(&cb, RSP, frame_bytes);
    cb_unwind(&cb, LAT_UNWIND_ALLOC, RSP, frame_bytes);

    emit_mov_rr(&cb, R12, RDI);          /* src */
    emit_mov_rr(&cb, R14, RSI);          /* dst */
    emit_mov_rr(&cb, R13, RDX);          /* scalars */
    emit_imul_rri32(&cb, RBX, RCX, 4);   /* src_stride * 4 (bytes) */
    emit_imul_rri32(&cb, R15, R8, 4);    /* dst_stride * 4 (bytes) */

    size_t cpool_disp_off = emit_lea_rip(&cb, R11);

    /* Hoist scalars and constants into ymm0..H-1 */
    for (int i = 0; i < low->inst_count; i++) {
        const LatInst *in = &low->insts[i];
        if (in->dead || !in->hoisted) continue;
        int reg = low->reg_of[i];
        if (in->op == LAT_OP_LOAD_SCALAR) {
            emit_vbroadcast_or_vmovss(&cb, reg, R13, in->arg0 * 4, true);
        } else if (in->op == LAT_OP_CONST_F32) {
            int cidx = add_const_f32(&cb, in->imm_f32);
            emit_vbroadcast_or_vmovss(&cb, reg, R11, cidx * 4, true);
        }
    }

    /* The transpose reads all bs rows from the stack buffer. Rows the kernel does not store keep
     * their src value (as an in-place kernel leaves unwritten fields untouched), so copy them in
     * first instead of transposing stale stack bytes into dst. */
    if (pl->transpose) {
        for (int r = 0; r < bs; r++) {
            if (stored_rows & (1u << r)) continue;
            if (r == 0) emit_xor_rr32(&cb, RAX, RAX);
            else if (r == 1) emit_mov_rr(&cb, RAX, RBX);
            else emit_imul_rri32(&cb, RAX, RBX, r);
            /* vmovups ymm14/xmm14, [r12 + rax]; vmovups [rsp + r*32], ymm14/xmm14 */
            emit_vex3(&cb, 14, RAX, R12, 1, 0, 0, is8 ? 1 : 0, 0);
            emit8(&cb, 0x10);
            emit_modrm_sib_disp32(&cb, 14, R12, RAX, 0, 0);
            emit_vex3(&cb, 14, 0, RSP, 1, 0, 0, is8 ? 1 : 0, 0);
            emit8(&cb, 0x11);
            emit_modrm_base_disp32(&cb, 14, RSP, r * 32);
        }
    }

    /* Execute straight-line block SSA body with zero loop overhead */
    for (int i = 0; i < low->inst_count; i++) {
        const LatInst *in = &low->insts[i];
        if (in->dead || in->hoisted) continue;
        if (in->op == LAT_OP_LOAD_FIELD) {
            int dst = (low->reg_of[i] >= 0) ? low->reg_of[i] : 14;
            int row = in->arg1;
            if (row == 0) emit_xor_rr32(&cb, RAX, RAX);
            else if (row == 1) emit_mov_rr(&cb, RAX, RBX);
            else emit_imul_rri32(&cb, RAX, RBX, row);
            /* vmovups ymm/xmm dst, [r12 + rax] */
            emit_vex3(&cb, dst, RAX, R12, 1, 0, 0, is8 ? 1 : 0, 0);
            emit8(&cb, 0x10);
            emit_modrm_sib_disp32(&cb, dst, R12, RAX, 0, 0);
            store_result(&cb, low, i, dst, 0, true);
        } else if (in->op == LAT_OP_STORE_FIELD) {
            int row = in->arg1;
            int val = load_operand(&cb, low, in->arg2, 0, 14, 0, true);
            if (pl->transpose) {
                emit_vex3(&cb, val, 0, RSP, 1, 0, 0, is8 ? 1 : 0, 0);
                emit8(&cb, 0x11);
                emit_modrm_base_disp32(&cb, val, RSP, row * 32);
            } else {
                if (row == 0) emit_xor_rr32(&cb, RAX, RAX);
                else if (row == 1) emit_mov_rr(&cb, RAX, R15);
                else emit_imul_rri32(&cb, RAX, R15, row);
                emit_vex3(&cb, val, RAX, R14, 1, 0, 0, is8 ? 1 : 0, 0);
                emit8(&cb, 0x11);
                emit_modrm_sib_disp32(&cb, val, R14, RAX, 0, 0);
            }
        } else {
            emit_single_inst(&cb, low, i, 0, 8, 0, true);
        }
    }

    /* Optional in-register AVX2 8x8 or 4x4 transpose before storing to dst */
    if (pl->transpose) {
        if (is8) {
            for (int r = 0; r < 8; r++) emit_vload_base_disp32(&cb, r, RSP, r * 32, true);
            /* Stage 1: 2x2 unpacks into ymm8..ymm15 */
            emit_vunpcklps_256(&cb, 8,  0, 1); emit_vunpckhps_256(&cb, 9,  0, 1);
            emit_vunpcklps_256(&cb, 10, 2, 3); emit_vunpckhps_256(&cb, 11, 2, 3);
            emit_vunpcklps_256(&cb, 12, 4, 5); emit_vunpckhps_256(&cb, 13, 4, 5);
            emit_vunpcklps_256(&cb, 14, 6, 7); emit_vunpckhps_256(&cb, 15, 6, 7);
            /* Stage 2: 4x4 shuffles into ymm0..ymm7 */
            emit_vshufps_256(&cb, 0, 8,  10, 0x44); emit_vshufps_256(&cb, 1, 8,  10, 0xEE);
            emit_vshufps_256(&cb, 2, 9,  11, 0x44); emit_vshufps_256(&cb, 3, 9,  11, 0xEE);
            emit_vshufps_256(&cb, 4, 12, 14, 0x44); emit_vshufps_256(&cb, 5, 12, 14, 0xEE);
            emit_vshufps_256(&cb, 6, 13, 15, 0x44); emit_vshufps_256(&cb, 7, 13, 15, 0xEE);
            /* Stage 3: 128-bit lane permutes into ymm8..ymm15 */
            emit_vperm2f128(&cb, 8,  0, 4, 0x20); emit_vperm2f128(&cb, 9,  1, 5, 0x20);
            emit_vperm2f128(&cb, 10, 2, 6, 0x20); emit_vperm2f128(&cb, 11, 3, 7, 0x20);
            emit_vperm2f128(&cb, 12, 0, 4, 0x31); emit_vperm2f128(&cb, 13, 1, 5, 0x31);
            emit_vperm2f128(&cb, 14, 2, 6, 0x31); emit_vperm2f128(&cb, 15, 3, 7, 0x31);
            /* Store transposed 8 rows to [r14 + row * dst_stride_bytes] */
            for (int r = 0; r < 8; r++) {
                if (r == 0) emit_xor_rr32(&cb, RAX, RAX);
                else if (r == 1) emit_mov_rr(&cb, RAX, R15);
                else emit_imul_rri32(&cb, RAX, R15, r);
                emit_vex3(&cb, 8 + r, RAX, R14, 1, 0, 0, 1, 0);
                emit8(&cb, 0x11);
                emit_modrm_sib_disp32(&cb, 8 + r, R14, RAX, 0, 0);
            }
        } else {
            /* 4x4 in-register xmm transpose */
            for (int r = 0; r < 4; r++) {
                emit_vex3(&cb, r, 0, RSP, 1, 0, 0, 0, 0);
                emit8(&cb, 0x10); emit_modrm_base_disp32(&cb, r, RSP, r * 32);
            }
            /* vunpcklps / vunpckhps 128-bit */
            emit_vex3(&cb, 4, 0, 1, 1, 0, 0, 0, 0); emit8(&cb, 0x14); emit8(&cb, 0xE1); /* xmm4 = lo(0,1) */
            emit_vex3(&cb, 5, 0, 1, 1, 0, 0, 0, 0); emit8(&cb, 0x15); emit8(&cb, 0xE9); /* xmm5 = hi(0,1) */
            emit_vex3(&cb, 6, 0, 3, 1, 0, 2, 0, 0); emit8(&cb, 0x14); emit8(&cb, 0xF3); /* xmm6 = lo(2,3) */
            emit_vex3(&cb, 7, 0, 3, 1, 0, 2, 0, 0); emit8(&cb, 0x15); emit8(&cb, 0xFB); /* xmm7 = hi(2,3) */
            emit_vshufps_128(&cb, 0, 4, 6, 0x44); emit_vshufps_128(&cb, 1, 4, 6, 0xEE);
            emit_vshufps_128(&cb, 2, 5, 7, 0x44); emit_vshufps_128(&cb, 3, 5, 7, 0xEE);
            for (int r = 0; r < 4; r++) {
                if (r == 0) emit_xor_rr32(&cb, RAX, RAX);
                else if (r == 1) emit_mov_rr(&cb, RAX, R15);
                else emit_imul_rri32(&cb, RAX, R15, r);
                emit_vex3(&cb, r, RAX, R14, 1, 0, 0, 0, 0);
                emit8(&cb, 0x11);
                emit_modrm_sib_disp32(&cb, r, R14, RAX, 0, 0);
            }
        }
    }

    emit8(&cb, 0xC5); emit8(&cb, 0xF8); emit8(&cb, 0x77); /* vzeroupper */
    emit_add_ri32(&cb, RSP, frame_bytes);
    cb_unwind(&cb, LAT_UNWIND_FREE, RSP, frame_bytes);
    emit_pop(&cb, R15); emit_pop(&cb, R14); emit_pop(&cb, R13);
    emit_pop(&cb, R12); emit_pop(&cb, RBX); emit_pop(&cb, RBP);
    emit_ret(&cb);

    while (cb.len & 3) emit8(&cb, 0x90);
    size_t cpool_start = cb.len;
    patch32(&cb, cpool_disp_off, (int32_t)((int64_t)cpool_start - (int64_t)(cpool_disp_off + 4)));
    for (int i = 0; i < cb.const_count; i++) emit32(&cb, cb.consts[i]);

    if (cb.oom) { free(cb.buf); return false; }
    size_t page = 4096;
    size_t msz = (cb.len + page - 1) & ~(page - 1);
    void *mem = mmap(NULL, msz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mem == MAP_FAILED) { free(cb.buf); return false; }
    memcpy(mem, cb.buf, cb.len);
    if (mprotect(mem, msz, PROT_READ | PROT_EXEC) != 0) { munmap(mem, msz); free(cb.buf); return false; }
    out->code = (uint8_t *)mem;
    copy_return_thunk_jmps(out, &cb);
    out->code_size = cb.len;
    out->mmap_size = msz;
    out->fn = (LatKernelFn)mem;
    cb_copy_unwind(&cb, out);
    out->compile_us = now_us() - t0;
    free(cb.buf);
    return true;
}

/* Main vector loop over rbx < r15 (one or `unroll` interleaved register banks per iteration) */
static void emit_main_loop(CodeBuf *cb, const LatLowered *low, bool interleave, int unroll,
                           int vec_width, int body_regs, bool avx2) {
    size_t loop_top = cb->len;
    if (interleave) {
        for (int i = 0; i < low->inst_count; i++) {
            for (int lane = 0; lane < unroll; lane++) {
                emit_single_inst(cb, low, i, lane, vec_width, lane * body_regs, avx2);
            }
        }
    } else {
        for (int lane = 0; lane < unroll; lane++) {
            for (int i = 0; i < low->inst_count; i++) {
                emit_single_inst(cb, low, i, lane, vec_width, 0, avx2);
            }
        }
    }
    emit_add_ri32(cb, RBX, vec_width * unroll);
    emit_cmp_rr(cb, RBX, R15);
    emit_jl_target(cb, loop_top);
}

/* stream_store only affects f32 SoA stores (narrow and AoS stores go through other paths) */
static bool is_nontemporal_store(const LatLowered *low, const LatInst *in) {
    if (in->dead || in->op != LAT_OP_STORE_FIELD) return false;
    const LatKernel *k = &low->mod->kernels[low->kernel_idx];
    const LatPlan *pl = &low->mod->plans[low->plan_idx];
    LatScalarType ftype = low->mod->tables[k->params[in->arg0].table_idx].fields[in->arg1].type;
    return pl->layouts[in->arg0] == LAT_LAYOUT_SOA && ftype == LAT_TYPE_F32;
}

static bool has_nontemporal_stores(const LatLowered *low) {
    for (int i = 0; i < low->inst_count; i++) {
        if (is_nontemporal_store(low, &low->insts[i])) return true;
    }
    return false;
}

/* Tests (rbx*4 | every non-temporal output base) & 31 and emits a jnz; returns its rel32 offset.
 * Clobbers rax and rcx. */
static size_t emit_nontemporal_alignment_check(CodeBuf *cb, const LatLowered *low) {
    emit_mov_rr(cb, RCX, RBX);
    emit8(cb, 0x48); emit8(cb, 0xC1); emit8(cb, 0xE1); emit8(cb, 0x02); /* shl rcx, 2 */
    for (int i = 0; i < low->inst_count; i++) {
        const LatInst *in = &low->insts[i];
        if (!is_nontemporal_store(low, in)) continue;
        int base = get_stream_base_gpr(cb, low, low->table_stream_base[in->arg0] + in->arg1);
        /* or rcx, base (REX.W 09 /r) */
        emit_rex(cb, 1, base >> 3, 0, RCX >> 3);
        emit8(cb, 0x09);
        emit8(cb, (uint8_t)(0xC0 | ((base & 7) << 3) | (RCX & 7)));
    }
    emit8(cb, 0xF7); emit8(cb, 0xC1); emit32(cb, 31); /* test ecx, 31 */
    emit8(cb, 0x0F); emit8(cb, 0x85);                 /* jnz rel32 */
    size_t off = cb->len;
    emit32(cb, 0);
    return off;
}

bool lat_compile_x64_ex(const LatLowered *low, LatCompiled *out, bool start_from_r8, bool return_thunk) {
    int gpu_only = lat_find_spirv_only_inst(low);
    if (gpu_only >= 0) {
        /* emit_single_inst has no code for these; sema rejects them for CPU plans */
        fprintf(stderr, "x64 backend error: kernel '%s' uses '%s', which only SPIR-V targets support\n",
                low->mod->kernels[low->kernel_idx].name, lat_op_name(low->insts[gpu_only].op));
        return false;
    }
    if (low->mod->plans[low->plan_idx].block_size > 0) {
        return lat_compile_x64_block(low, out, return_thunk);
    }
    if (low->mod->kernels[low->kernel_idx].is_2d) {
        return lat_compile_x64_2d(low, out, start_from_r8, return_thunk);
    }
    double t0 = now_us();
    memset(out, 0, sizeof(*out));

    const LatKernel *k = &low->mod->kernels[low->kernel_idx];
    const LatPlan *pl = &low->mod->plans[low->plan_idx];
    bool avx2 = (pl->vec_mode == LAT_VEC_AVX2);
    if (avx2) {
        /* Defense-in-depth: sema checks this, but reject unsupported AoS layouts here too */
        for (int p = 0; p < k->param_count; p++) {
            if (k->params[p].kind == LAT_PARAM_TABLE && pl->layouts[p] == LAT_LAYOUT_AOS) {
                const LatTable *tbl = &low->mod->tables[k->params[p].table_idx];
                bool all_f32 = true, all_u8 = true;
                for (int f = 0; f < tbl->field_count; f++) {
                    if (tbl->fields[f].type != LAT_TYPE_F32) all_f32 = false;
                    if (tbl->fields[f].type != LAT_TYPE_U8)  all_u8  = false;
                }
                bool aos_ok = (all_f32 && (tbl->field_count == 2 || tbl->field_count == 4)) ||
                              (all_u8  && (tbl->field_count == 3 || tbl->field_count == 4));
                if (!aos_ok) {
                    fprintf(stderr,
                            "x64 backend error: avx2 aos supports 2/4-channel f32 or 3/4-channel u8 (table '%s' has %d fields)\n",
                            k->params[p].name, tbl->field_count);
                    return false;
                }
            }
        }
    }
    int vec_width = avx2 ? 8 : 1;
    int unroll = pl->unroll;
    int step = vec_width * unroll;

    int body_regs = low->body_reg_count;
    bool interleave = (unroll > 1 && low->spill_count == 0 &&
                       low->hoisted_reg_count + body_regs * unroll <= 14);

    CodeBuf cb;
    cb_init(&cb);
    cb.return_thunk = return_thunk;

    /* Prologue */
    emit_push(&cb, RBP);
    emit_mov_rr(&cb, RBP, RSP);
    cb_unwind(&cb, LAT_UNWIND_SET_FRAME, RBP, 0);
    emit_push(&cb, RBX);
    emit_push(&cb, R12);
    emit_push(&cb, R13);
    emit_push(&cb, R14);
    emit_push(&cb, R15);

    int total_spill_slots = low->spill_count * unroll;
    int frame_bytes = 8 + 32 + (k->reduce_param_count + total_spill_slots) * 32;
    /* Keep RSP 16-byte aligned (5 pushes = 40 bytes => frame_bytes % 16 == 8) */
    frame_bytes = ((frame_bytes + 15) & ~15) + 8;
    emit_sub_ri32(&cb, RSP, frame_bytes);
    cb_unwind(&cb, LAT_UNWIND_ALLOC, RSP, frame_bytes);

    /* Save System V AMD64 ABI arguments before hoisting into rdi/rsi/rdx/r8..r10 */
    emit_mov_rr(&cb, R12, RDI);               /* streams    */
    emit_mov_rr(&cb, R13, RSI);               /* scalars    */
    emit_mov_mr_disp32(&cb, RBP, RED_PTR_OFF, RDX); /* reductions */
    emit_mov_rr(&cb, R14, RCX);               /* count / end */
    if (start_from_r8) emit_mov_rr(&cb, RBX, R8); /* start idx */
    else emit_xor_rr32(&cb, RBX, RBX);            /* idx = 0   */

    /* Load constant pool base into r11 */
    size_t cpool_disp_off = emit_lea_rip(&cb, R11);

    /* Hoist hot stream pointers into GPRs once before the loop */
    for (int s = 0; s < low->total_streams; s++) {
        if (low->stream_gpr[s] >= 0) {
            emit_mov_rm_disp32(&cb, low->stream_gpr[s], R12, s * 8);
        }
    }

    /* Hoist loop-invariant scalars & constants once into pinned xmm/ymm0..H-1.
     * Note: vbroadcastss ymm, [mem] also populates lane 0 identically to vmovss,
     * so these hoisted regs remain valid in the scalar tail loop too! */
    for (int i = 0; i < low->inst_count; i++) {
        const LatInst *in = &low->insts[i];
        if (in->dead || !in->hoisted) continue;
        int reg = low->reg_of[i];
        if (in->op == LAT_OP_LOAD_SCALAR) {
            emit_vbroadcast_or_vmovss(&cb, reg, R13, in->arg0 * 4, avx2);
        } else if (in->op == LAT_OP_CONST_F32) {
            int cidx = add_const_f32(&cb, in->imm_f32);
            emit_vbroadcast_or_vmovss(&cb, reg, R11, cidx * 4, avx2);
        }
    }

    /* Initialize reduction accumulators on stack to identity values */
    for (int p = 0; p < k->param_count; p++) {
        if (k->params[p].kind != LAT_PARAM_REDUCE) continue;
        int rslot = k->params[p].reduce_slot;
        int cidx = reduce_identity_cpool(k->params[p].reduce_op);
        emit_vbroadcast_or_vmovss(&cb, 15, R11, cidx * 4, avx2);
        emit_vstore_base_disp32(&cb, RBP, red_acc_offset(rslot), 15, avx2);
    }

    /* Main loop: r15 = start + ((end - start) & ~(step - 1)) */
    emit_mov_rr(&cb, R15, R14);
    if (start_from_r8) emit_sub_rr(&cb, R15, RBX);
    if (step > 1) emit_and_ri32(&cb, R15, ~(step - 1));
    if (start_from_r8) emit_add_rr(&cb, R15, RBX);

    emit_cmp_rr(&cb, RBX, R15);
    size_t skip_main_jge = emit_jge_rel32(&cb);

    /* stream_store: vmovntps faults on addresses that are not 32-byte aligned, so the
     * non-temporal copy of the main loop only runs when every non-temporal output is aligned at
     * the start index (each iteration advances by a multiple of 32 bytes, so it stays aligned);
     * otherwise control falls through to the regular copy with vmovups. */
    bool use_nontemporal = pl->stream_store && avx2 && has_nontemporal_stores(low);
    size_t nontemporal_done_jmp = 0;
    if (use_nontemporal) {
        size_t unaligned_jnz = emit_nontemporal_alignment_check(&cb, low);
        cb.nontemporal_stores = true;
        emit_main_loop(&cb, low, interleave, unroll, vec_width, body_regs, avx2);
        cb.nontemporal_stores = false;
        nontemporal_done_jmp = emit_jmp_rel32(&cb);
        patch32(&cb, unaligned_jnz, (int32_t)((int64_t)cb.len - (int64_t)(unaligned_jnz + 4)));
    }
    emit_main_loop(&cb, low, interleave, unroll, vec_width, body_regs, avx2);
    if (use_nontemporal) {
        patch32(&cb, nontemporal_done_jmp, (int32_t)((int64_t)cb.len - (int64_t)(nontemporal_done_jmp + 4)));
    }

    patch32(&cb, skip_main_jge, (int32_t)((int64_t)cb.len - (int64_t)(skip_main_jge + 4)));

    /* Horizontal fold of 8-wide AVX2 reduction accumulators into lane 0 before scalar tail */
    if (avx2 && k->reduce_param_count > 0) {
        for (int p = 0; p < k->param_count; p++) {
            if (k->params[p].kind != LAT_PARAM_REDUCE) continue;
            int rslot = k->params[p].reduce_slot;
            uint8_t op = reduce_opcode(k->params[p].reduce_op);
            int32_t off = red_acc_offset(rslot);
            emit_vload_base_disp32(&cb, 14, RBP, off, true);       /* ymm14 = [0..7] */
            emit_vextractf128_hi(&cb, 15, 14);                     /* xmm15 = [4..7] */
            emit_vbinop_128ps(&cb, op, 14, 14, 15);                /* xmm14 = [0+4,1+5,2+6,3+7] */
            emit_vshufps_128(&cb, 15, 14, 14, 0x0E);               /* xmm15 = [2+6,3+7,...] */
            emit_vbinop_128ps(&cb, op, 14, 14, 15);                /* xmm14 = [0+2+4+6, 1+3+5+7] */
            emit_vshufps_128(&cb, 15, 14, 14, 0x01);               /* xmm15 = [1+3+5+7,...] */
            emit_vbinop(&cb, op, 14, 14, 15, false);               /* xmm14[0] = full fold */
            emit_vstore_base_disp32(&cb, RBP, off, 14, false);
        }
    }

    /* Scalar tail loop */
    if (step > 1) {
        emit_cmp_rr(&cb, RBX, R14);
        size_t skip_tail_jge = emit_jge_rel32(&cb);
        size_t tail_top = cb.len;
        for (int i = 0; i < low->inst_count; i++) {
            emit_single_inst(&cb, low, i, 0, 1, 0, false);
        }
        emit_add_ri32(&cb, RBX, 1);
        emit_cmp_rr(&cb, RBX, R14);
        emit_jl_target(&cb, tail_top);
        patch32(&cb, skip_tail_jge, (int32_t)((int64_t)cb.len - (int64_t)(skip_tail_jge + 4)));
    }

    /* Write final scalar reduction outputs to caller's reductions[] buffer */
    if (k->reduce_param_count > 0) {
        emit_mov_rm_disp32(&cb, RAX, RBP, RED_PTR_OFF);
        for (int p = 0; p < k->param_count; p++) {
            if (k->params[p].kind != LAT_PARAM_REDUCE) continue;
            int rslot = k->params[p].reduce_slot;
            emit_vload_base_disp32(&cb, 14, RBP, red_acc_offset(rslot), false);
            emit_vstore_base_disp32(&cb, RAX, rslot * 4, 14, false);
        }
    }

    if (pl->stream_store && avx2) {
        emit8(&cb, 0x0F); emit8(&cb, 0xAE); emit8(&cb, 0xF8); /* sfence */
    }
    if (avx2) {
        emit8(&cb, 0xC5);
        emit8(&cb, 0xF8);
        emit8(&cb, 0x77); /* vzeroupper */
    }

    /* Epilogue */
    emit_add_ri32(&cb, RSP, frame_bytes);
    cb_unwind(&cb, LAT_UNWIND_FREE, RSP, frame_bytes);
    emit_pop(&cb, R15);
    emit_pop(&cb, R14);
    emit_pop(&cb, R13);
    emit_pop(&cb, R12);
    emit_pop(&cb, RBX);
    emit_pop(&cb, RBP);
    emit_ret(&cb);

    /* Align and emit constant pool right after ret */
    while (cb.len & 3) emit8(&cb, 0x90);
    size_t cpool_start = cb.len;
    patch32(&cb, cpool_disp_off, (int32_t)((int64_t)cpool_start - (int64_t)(cpool_disp_off + 4)));
    for (int i = 0; i < cb.const_count; i++) {
        emit32(&cb, cb.consts[i]);
    }

    if (cb.oom) {
        free(cb.buf);
        return false;
    }

    size_t page = 4096;
    size_t msz = (cb.len + page - 1) & ~(page - 1);
    void *mem = mmap(NULL, msz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mem == MAP_FAILED) {
        free(cb.buf);
        return false;
    }
    memcpy(mem, cb.buf, cb.len);
    if (mprotect(mem, msz, PROT_READ | PROT_EXEC) != 0) {
        munmap(mem, msz);
        free(cb.buf);
        return false;
    }

    out->code = (uint8_t *)mem;
    copy_return_thunk_jmps(out, &cb);
    out->code_size = cb.len;
    out->mmap_size = msz;
    out->fn = (LatKernelFn)mem;
    cb_copy_unwind(&cb, out);
    out->compile_us = now_us() - t0;

    free(cb.buf);
    return true;
}

bool lat_compile_x64(const LatLowered *low, LatCompiled *out) {
    return lat_compile_x64_ex(low, out, false, false);
}

void lat_free_compiled(LatCompiled *c) {
    if (c->code) {
        if (c->mmap_size > 0) munmap(c->code, c->mmap_size);
        else free(c->code);
        c->code = NULL;
        c->fn = NULL;
    }
}
