#ifndef LATTICE_P0_IR_H
#define LATTICE_P0_IR_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "lattice.h"

/*
 * Lattice Plane-0 Optimizing 3-Address IR, Pass Pipeline, Linear-Scan RegAlloc & x86-64 Emitter
 *
 * Optimization pipeline:
 *   1. IR-level function inlining (remaps vregs & labels; enables cross-call opt)
 *   2. Constant folding & algebraic simplification (x+0, x*2^k -> x<<k, x^x -> 0, ...)
 *   3. Rotate idiom selection ((x << k) | (x >>> (W - k)) -> rol32/ror32/rol64/ror64)
 *   4. Copy propagation & fused compare+branch formation
 *   5. Bounds-check elimination (constant/masked indices; loop-header checks of a counted @safe loop)
 *   6. Loop-Invariant Code Motion (LICM) of large constants/addresses + 4x counted loop unrolling
 *   7. Dead Code Elimination (DCE)
 *   8. Global linear-scan register allocation over 13 x86-64 GPRs (callee-saved aware)
 *   9. Direct x86-64 machine code emission (fused cmp+jcc, lea, rol/ror, minimal prologue)
 */

typedef enum {
    P0_NOP = 0,
    P0_CONST,       /* dst = imm64 */
    P0_PARAM,       /* dst = incoming arg[imm] */
    P0_MOV,         /* dst = src0 */
    P0_ADD,         /* dst = src0 + src1 */
    P0_SUB,         /* dst = src0 - src1 */
    P0_ADD32,       /* dst = (uint32_t)(src0 + src1) (zero-extended to 64-bit) */
    P0_SUB32,       /* dst = (uint32_t)(src0 - src1) (zero-extended to 64-bit) */
    P0_MUL,         /* dst = src0 * src1 */
    P0_UMULH64,     /* dst = ((u128)src0 * (u128)src1) >> 64 */
    P0_SMULH64,     /* dst = ((i128)src0 * (i128)src1) >> 64 */
    P0_SDIV,        /* dst = src0 / src1 */
    P0_SREM,        /* dst = src0 % src1 */
    P0_UDIV,        /* dst = (u64)src0 / (u64)src1 */
    P0_UREM,        /* dst = (u64)src0 % (u64)src1 */
    P0_SDIV_IMM,    /* dst = src0 / imm (imm >= 2) */
    P0_SREM_IMM,    /* dst = src0 % imm (imm >= 2) */
    P0_AND,         /* dst = src0 & src1 */
    P0_ANDN,        /* dst = (~src0) & src1 (BMI1 andn) */
    P0_OR,          /* dst = src0 | src1 */
    P0_XOR,         /* dst = src0 ^ src1 */
    P0_SHL,         /* dst = src0 << src1 */
    P0_ASHR,        /* dst = src0 >> src1 (signed) */
    P0_LSHR,        /* dst = src0 >>> src1 (unsigned) */
    P0_ADD_IMM,     /* dst = src0 + imm32 */
    P0_ADD3_IMM,    /* dst = src0 + src1 + imm32 (x86-64 lea) */
    P0_SUB_IMM,     /* dst = src0 - imm32 */
    P0_MUL_IMM,     /* dst = src0 * imm32 */
    P0_AND_IMM,     /* dst = src0 & imm32 */
    P0_OR_IMM,      /* dst = src0 | imm32 */
    P0_XOR_IMM,     /* dst = src0 ^ imm32 */
    P0_SHL_IMM,     /* dst = src0 << imm */
    P0_ASHR_IMM,    /* dst = src0 >> imm */
    P0_LSHR_IMM,    /* dst = src0 >>> imm */
    P0_ROL32,       /* dst = rol32(src0, src1) or imm if src1 < 0 */
    P0_ROR32,       /* dst = ror32(src0, src1) or imm if src1 < 0 */
    P0_ROL64,       /* dst = rol64(src0, src1) or imm if src1 < 0 */
    P0_ROR64,       /* dst = ror64(src0, src1) or imm if src1 < 0 */
    P0_NEG,         /* dst = -src0 */
    P0_NOT,         /* dst = ~src0 */
    P0_NOT32,       /* dst = (uint32_t)~src0 (zero-extended to 64-bit) */
    P0_LNOT,        /* dst = !src0 */
    P0_SELECT,      /* dst = src0 ? src1 : src2 */
    P0_SELECT_CMP_IMM, /* dst = (src0 <cc> imm32) ? src1 : src2; aux = P0CmpOp */
    P0_CLZ64,       /* dst = lzcnt(src0) */
    P0_CTZ64,       /* dst = tzcnt(src0) */
    P0_POPCNT64,    /* dst = popcnt(src0) */
    P0_BSWAP16,     /* dst = bswap16(src0 & 0xFFFF) */
    P0_BSWAP32,     /* dst = bswap32(src0) */
    P0_BSWAP64,     /* dst = bswap64(src0) */
    P0_CRC32Q,      /* dst = crc32q(src0, src1) */
    P0_CMP,         /* dst = (src0 <cc> src1) ? 1 : 0; aux = P0CmpOp */
    P0_CMP_IMM,     /* dst = (src0 <cc> imm32) ? 1 : 0; aux = P0CmpOp */
    P0_F32_ADD,     /* dst = f32_add(src0, src1) (IEEE-754 bits in low 32b) */
    P0_F32_SUB,     /* dst = f32_sub(src0, src1) */
    P0_F32_MUL,     /* dst = f32_mul(src0, src1) */
    P0_F32_DIV,     /* dst = f32_div(src0, src1) */
    P0_F32_MIN,     /* dst = minss(src0, src1) */
    P0_F32_MAX,     /* dst = maxss(src0, src1) */
    P0_F32_LT,      /* dst = f32_lt(src0, src1) ? 1 : 0 (NaN-safe) */
    P0_F32_GT,      /* dst = f32_gt(src0, src1) ? 1 : 0 (NaN-safe) */
    P0_F32_NEG,     /* dst = src0 ^ 0x80000000 (32-bit zero-extended) */
    P0_F32_ABS,     /* dst = src0 & 0x7FFFFFFF (32-bit zero-extended) */
    P0_F32_SQRT,    /* dst = sqrtss(src0) */
    P0_F32_FROM_INT,/* dst = f32_from_int(src0) */
    P0_F32_TO_INT,  /* dst = f32_to_int(src0) */
    P0_VF32_LOAD_IDX,  /* dst(ymm) = vmovups [src0 + src1*4 + disp] */
    P0_VF32_STORE_IDX, /* vmovups [src0 + src1*4 + disp] = src2(ymm) */
    P0_VF32_SPLAT,     /* dst(ymm) = vbroadcastss(src0) */
    P0_VF32_ADD,       /* dst(ymm) = vaddps(src0, src1) */
    P0_VF32_ADD_MEM,   /* dst(ymm) = vaddps(src2(ymm), [src0 + src1*4 + disp]) */
    P0_VF32_SUB,       /* dst(ymm) = vsubps(src0, src1) */
    P0_VF32_MUL,       /* dst(ymm) = vmulps(src0, src1) */
    P0_VF32_MUL_MEM,   /* dst(ymm) = vmulps(src2(ymm), [src0 + src1*4 + disp]) */
    P0_VF32_FMADD,     /* dst(ymm) = src0 + src1 * src2 (vfmadd231ps) */
    P0_VF32_DIV,       /* dst(ymm) = vdivps(src0, src1) */
    P0_VF32_MIN,       /* dst(ymm) = vminps(src0, src1) */
    P0_VF32_MAX,       /* dst(ymm) = vmaxps(src0, src1) */
    P0_VF32_SQRT,      /* dst(ymm) = vsqrtps(src0) */
    P0_VF32_CMP,       /* dst(ymm) = vcmpps(src0, src1, aux) */
    P0_VF32_BLENDV,    /* dst(ymm) = vblendvps(src0, src1, src2) */
    P0_VF32X2_LOAD,    /* dst(xmm) = vmovsd [src0 + disp] (2 adjacent f32s) */
    P0_VF32X2_STORE,   /* vmovlps [src0 + disp] = src1(xmm) (2 adjacent f32s) */
    P0_VF32X2_PACK,    /* dst(xmm) = vunpcklps(src0, src1) */
    P0_VF32X2_SPLAT,   /* dst(xmm) = vshufps(src0, src0, 0) */
    P0_VF32X2_ADD,     /* dst(xmm) = vaddps(src0, src1) */
    P0_VF32X2_SUB,     /* dst(xmm) = vsubps(src0, src1) */
    P0_VF32X2_MUL,     /* dst(xmm) = vmulps(src0, src1) */
    P0_VF32X2_DIV,     /* dst(xmm) = vdivps(src0, src1) */
    P0_VF32X2_HADD,    /* dst(f32) = lane0(src0) + lane1(src0) */
    P0_VI64_LOAD_IDX,  /* dst(ymm) = vmovdqu [src0 + src1*8 + disp] */
    P0_VI64_STORE_IDX, /* vmovdqu [src0 + src1*8 + disp] = src2(ymm) */
    P0_VI64_SPLAT,     /* dst(ymm) = vpbroadcastq(src0) */
    P0_VI64_BROADCAST_IDX, /* dst(ymm) = vpbroadcastq [src0 + src1*8 + disp] */
    P0_VI64_ADD,       /* dst(ymm) = vpaddq(src0, src1) */
    P0_VI64_ADD_MEM,   /* dst(ymm) = vpaddq(src2(ymm), [src0 + src1*8 + disp]) */
    P0_VI64_SUB,       /* dst(ymm) = vpsubq(src0, src1) */
    P0_VI64_MUL,       /* dst(ymm) = i64x4 mul(src0, src1) via vpmuludq */
    P0_VI64_AND,       /* dst(ymm) = vpand(src0, src1) */
    P0_VI64_OR,        /* dst(ymm) = vpor(src0, src1) */
    P0_VI64_XOR,       /* dst(ymm) = vpxor(src0, src1) */
    P0_VI64_ASHR_IMM,  /* dst(ymm) = i64x4 ashr(src0, imm) */
    P0_VI64_LSHR_IMM,  /* dst(ymm) = vpsrlq(src0, imm) */
    P0_VI64_SHL_IMM,   /* dst(ymm) = vpsllq(src0, imm) */
    P0_VI64_ROR_IMM,   /* dst(ymm) = i64x4 ror(src0, imm) */
    P0_VI64_PERMQ,     /* dst(ymm) = vpermq(src0, imm8) */
    P0_VI64_PSHUFB,    /* dst(ymm) = vpshufb(src0, src1) */
    P0_VI64_ROR_MASK,  /* dst(ymm) = byte-rotate shuffle mask for imm (16 or 24) */
    P0_VI64_PACK2,     /* dst(xmm) = [src0(gp), src1(gp)] via vmovq + vpinsrq */
    P0_VI64_PACK2_IDX, /* dst(xmm) = [*(u64*)(src0+src1*8), *(u64*)(src0+src2*8)] via mem vmovq + vpinsrq */
    P0_VI64_COMBINE2,  /* dst(ymm) = [src0(xmm), src1(xmm)] via vinserti128 */
    P0_VI64_PMULUDQ,   /* dst(ymm) = vpmuludq(src0, src1) */
    P0_VI64_CMPGT,     /* dst(ymm) = vpcmpgtq(src0, src1) */
    P0_VI64_BLENDV,    /* dst(ymm) = vpblendvb(src2, src1, mask=src0) */
    P0_VU32_LOAD,      /* dst(xmm) = vmovdqu [src0 + disp] */
    P0_VU32_STORE,     /* vmovdqu [src0 + disp] = src2(xmm) */
    P0_VU32_ADD,       /* dst(xmm) = vpaddd(src0, src1) */
    P0_VU32_SUB,       /* dst(xmm) = vpsubd(src0, src1) */
    P0_VU32_XOR,       /* dst(xmm) = vpxor(src0, src1) */
    P0_VU32_AND,       /* dst(xmm) = vpand(src0, src1) */
    P0_VU32_OR,        /* dst(xmm) = vpor(src0, src1) */
    P0_VU32_ROL_IMM,   /* dst(xmm) = u32x4 rol(src0, imm) */
    P0_VU32_SHUFD,     /* dst(xmm) = vpshufd(src0, imm8) */
    P0_VU32_PSHUFB,    /* dst(xmm) = vpshufb(src0, src1) */
    P0_VU32_ROL_MASK,  /* dst(xmm) = 128-bit byte-rotate-left mask for imm (8 or 16) */
    P0_VAES_ENC,       /* dst(xmm) = vaesenc(src0, src1) */
    P0_VAES_ENCLAST,   /* dst(xmm) = vaesenclast(src0, src1) */
    P0_VAES_DEC,       /* dst(xmm) = vaesdec(src0, src1) */
    P0_VAES_DECLAST,   /* dst(xmm) = vaesdeclast(src0, src1) */
    P0_VPCLMUL,        /* dst(xmm) = vpclmulqdq(src0, src1, imm) */
    P0_VI32_ALU,       /* dst(ymm) = i32x8/u8x32 binop(src0, src1); aux selects op */
    P0_VI32_SPLAT,     /* dst(ymm) = vpbroadcastd(src0) */
    P0_VI32_SHIFT_IMM, /* dst(ymm) = vpslld/vpsrld/vpsrad(src0, imm); aux=0/1/2 */
    P0_VF64_ALU,       /* dst(ymm) = f64x4 binop(src0, src1); aux=0..5 (add/sub/mul/div/min/max) */
    P0_VF64_SPLAT,     /* dst(ymm) = vbroadcastsd(src0) */
    P0_VF64_FMADD,     /* dst(ymm) = vfmadd231pd(src0, src1, src2) */
    P0_VF64_SQRT,      /* dst(ymm) = vsqrtpd(src0) */
    P0_VCVT_UNARY,     /* dst(ymm/xmm) = unary cvt(src0); aux=0:dq2ps, 1:ttps2dq, 2:zxbw, 3:aesimc */
    P0_VSHA256,        /* dst(xmm) = sha256msg1/msg2/rnds2(src0, src1[, src2]); aux=0/1/2 */
    /* Scalar/mask AVX2 primitives (produce scalar f32 or GP i64, not a YMM vector) */
    P0_VF32_HSUM,            /* dst(f32) = horizontal sum of 8 f32 lanes in src0(ymm) */
    P0_VF32_MOVEMASK,        /* dst(gp)  = vmovmskps(src0(ymm)) */
    P0_SIMD_COPY,            /* vmovdqu [src0], [src1]; aux = 16 or 32 bytes */
    P0_SIMD_CMPEQ_U8X32,     /* dst(gp) = vpmovmskb(cmp([src0], splat(src1))); aux=0:eq, 1:gt_i8 */
    P0_SIMD_CMPEQ_MEM_U8X32, /* dst(gp) = vpmovmskb(vpcmpeqb([src0], [src1])); aux=0:eq, 1:neq */
    P0_LOAD8,       /* dst = *(uint8_t*)(src0 + imm) */
    P0_LOAD16,      /* dst = *(uint16_t*)(src0 + imm) */
    P0_LOAD32,      /* dst = *(uint32_t*)(src0 + imm) */
    P0_LOAD64,      /* dst = *(uint64_t*)(src0 + imm) */
    P0_LOAD_IDX,    /* dst = *(T*)(src0 + src1 * scale + disp); aux = elem_sz (1,2,4,8) */
    P0_STORE8,      /* *(uint8_t*)(src0 + imm) = src1 */
    P0_STORE16,     /* *(uint16_t*)(src0 + imm) = src1 */
    P0_STORE32,     /* *(uint32_t*)(src0 + imm) = src1 */
    P0_STORE64,     /* *(uint64_t*)(src0 + imm) = src1 */
    P0_STORE_IDX,   /* *(T*)(src0 + src1 * scale + disp) = src2; aux = elem_sz (1,2,4,8) */
    P0_BOUNDS_CHK,  /* if ((uint64_t)src0 >= (uint64_t)imm) ud2; */
    P0_LEA_SYM,     /* dst = &sym + imm; aux = sym_idx (-1=.rodata, -2=.bss) */
    P0_LEA_FRAME,   /* dst = rbp + imm (stack array/struct base) */
    P0_LEA_GOT,     /* dst = [rip + sym@GOTPCREL]: a symbol's address from the GOT; aux = sym_idx */
    P0_LEA_TLS,     /* dst = fs:0 + [rip + sym@GOTTPOFF]: this thread's copy of a thread-local; aux = sym_idx */
    P0_CALL,        /* dst = call func_idx (aux = fidx, imm = nargs, args in call_args[]) */
    P0_LABEL,       /* label_id = aux */
    P0_BR,          /* goto label aux */
    P0_CBR_CMP,     /* if (src0 <cc> src1) goto label_true else fallthrough; aux = p0_cbr_aux(cc, label) */
    P0_CBR_CMP_IMM, /* if (src0 <cc> imm32) goto label_true; aux = p0_cbr_aux(cc, label) */
    P0_CBR_F32,     /* if (ucomiss(src0, src1) <cc>) goto label_true; aux = p0_cbr_aux(cc, label) */
    P0_CBR_ZERO,    /* if (src0 == 0) goto label aux */
    P0_CBR_NONZERO, /* if (src0 != 0) goto label aux */
    P0_CBR_BITMASK, /* if ((uint64_t)src0 < 64 && (((uint64_t)imm >> src0) & 1)) goto label aux */
    P0_RET,         /* return src0 (or 0 if src0 < 0) */
    /* GPU / PTX kernel primitives (valid in @gpu fn, lowered by p0_ptx.c) */
    P0_GPU_SREG,    /* dst = special reg (aux = P0GpuSreg) */
    P0_GPU_BAR,     /* aux=0: bar.sync src0; aux=1: bar.warp.sync src0 */
    P0_GPU_SMEM_LD, /* dst = ld.shared.{u8,u16,u32,u64} [src0 + imm]; aux = size */
    P0_GPU_SMEM_ST, /* st.shared.{u8,u16,u32,u64} [src0 + imm], src1; aux = size */
    P0_GPU_V4_LD,   /* aux=0: ld.global.v4.u32, aux=1: ld.shared.v4.u32; src0=dst_local, src1=addr */
    P0_GPU_V4_ST,   /* aux=0: st.global.v4.u32, aux=1: st.shared.v4.u32; src0=addr, src1=src_local */
    P0_GPU_CP_ASYNC,/* aux: 0=ca16,1=cg16,2=cg16z(src2=sz),3=ca4,4=commit,5=wait(imm=n),6=wait_all */
    P0_GPU_SHFL,    /* dst = shfl.sync.{bfly,down,up,idx}.b32(src0, src1); aux = mode */
    P0_GPU_BALLOT,  /* dst = vote.sync.ballot.b32(src0=mask, src1=pred != 0) */
    P0_GPU_ATOMIC,  /* dst = atom.global.{add.f32,add.u32,cas.b32}(src0=ptr, src1, src2); aux=kind */
    P0_GPU_FMA,     /* dst = fma.rn.f32(src0, src1, src2) */
    P0_GPU_MATH,    /* dst = {ex2,lg2,rcp,rsqrt,abs}.f32(src0); aux = kind */
    P0_GPU_CVT,     /* dst = bf16/f16/fp8 conversion(src0, src1); aux = kind */
    P0_GPU_LDMATRIX,/* ldmatrix.sync.aligned.m8n8.{x4,x4.trans,x2,x2.trans}(src0=dst_local, src1=smem) */
    P0_GPU_MMA,     /* mma.sync.aligned.{m16n8k16_bf16,m16n8k16_f16,m16n8k32_fp8}(call_args[0..3]=d,a,b,c) */
    P0_GPU_LD_CACHE,/* dst = ld.global.{nc.u32,nc.u64,ca.u32,cs.u32} [src0]; aux=0..3 */
    P0_GPU_F64,     /* dst = fp64 op(src0[, src1[, src2]]); aux=0..13 */
} P0Op;

typedef enum {
    P0_GPU_SREG_TID_X = 0,
    P0_GPU_SREG_TID_Y = 1,
    P0_GPU_SREG_TID_Z = 2,
    P0_GPU_SREG_NTID_X = 3,
    P0_GPU_SREG_NTID_Y = 4,
    P0_GPU_SREG_NTID_Z = 5,
    P0_GPU_SREG_CTAID_X = 6,
    P0_GPU_SREG_CTAID_Y = 7,
    P0_GPU_SREG_CTAID_Z = 8,
    P0_GPU_SREG_NCTAID_X = 9,
    P0_GPU_SREG_NCTAID_Y = 10,
    P0_GPU_SREG_NCTAID_Z = 11,
    P0_GPU_SREG_LANEID = 12,
    P0_GPU_SREG_WARPID = 13,
    P0_GPU_SREG_ACTIVEMASK = 14,
    P0_GPU_SREG_SMEM_PTR = 15,
} P0GpuSreg;

typedef enum {
    P0_CC_EQ = 0,
    P0_CC_NE = 1,
    P0_CC_LT = 2,
    P0_CC_LE = 3,
    P0_CC_GT = 4,
    P0_CC_GE = 5,
    P0_CC_ULT = 6,
    P0_CC_ULE = 7,
    P0_CC_UGT = 8,
    P0_CC_UGE = 9,
} P0CmpOp;

/*
 * CBR_CMP(_IMM) pack the condition code and the branch label into one aux field:
 * cc in the high bits, label in the low 16 bits. Labels above P0_CBR_LABEL_MAX
 * cannot be encoded, so producers must check p0_cbr_label_fits() first (and fall
 * back to CBR_ZERO/CBR_NONZERO, skip the transform, or give up on IR lowering).
 * p0_cbr_aux() aborts instead of silently truncating the label into a wrong jump.
 */
#define P0_CBR_LABEL_MAX 0xFFFF

static inline bool p0_cbr_label_fits(int32_t label) {
    return label >= 0 && label <= P0_CBR_LABEL_MAX;
}

int32_t p0_cbr_aux(P0CmpOp cc, int32_t label);

static inline int32_t p0_cbr_label(int32_t aux) { return aux & P0_CBR_LABEL_MAX; }
static inline P0CmpOp p0_cbr_cc(int32_t aux)    { return (P0CmpOp)(aux >> 16); }

/* Most arguments a P0_CALL carries (more than 6 go on the stack); larger calls take the
 * direct path. Every IR instruction has room for them, so keep it small. */
#define P0_MAX_CALL_ARGS 12

typedef struct {
    P0Op    op;
    int32_t dst;          /* destination vreg or -1 */
    int32_t src0;         /* operand 0 vreg or -1 */
    int32_t src1;         /* operand 1 vreg or -1 */
    int32_t src2;         /* operand 2 vreg or -1 (for STORE_IDX) */
    int64_t imm;          /* immediate / offset / bounds length / nargs */
    int32_t aux;          /* cc / label / elem_sz / sym_idx / fidx */
    int32_t call_args[P0_MAX_CALL_ARGS]; /* vregs for P0_CALL */
    /* Source position for .debug_line: the statement this instruction was lowered from.
     * src_line == 0 means "no position of its own"; the emitter keeps the previous one. */
    int32_t src_line;
    int32_t src_file;     /* index into the compiler's imported-file table (0 = main file) */
    bool    dead;
    /* P0_CALL: the callee is known not to be C-variadic, so `al` (the vector register
     * count variadic callees read) needn't be zeroed before the call */
    bool    call_fixed_args;
} P0Inst;

typedef struct {
    char    name[64];
    int     fidx;         /* index in UComp->funcs */
    int     param_count;
    int     vreg_count;
    int     label_count;
    int     stack_buf_bytes; /* extra stack space for local arrays/structs */
    bool    is_safe;
    bool    is_gpu;
    bool    has_calls;
    int     decl_line;    /* line of `fn name(`: the prologue is credited to it */
    int     decl_file;
    /* Position p0_emit stamps onto instructions that carry none (set by the lowerer per statement) */
    int     cur_src_line;
    int     cur_src_file;
    bool    emitted;

    P0Inst *insts;
    int     inst_count;
    int     inst_cap;

    /* Per-vreg register allocation results (filled by p0_regalloc) */
    int    *vreg_reg;     /* physical x64 GPR (0..15) or -1 if spilled */
    int    *vreg_spill;   /* 1-based spill slot if vreg_reg < 0 */
    bool   *vreg_is_local;/* true for mutable locals (cannot be blindly copy-propagated across stores/loops) */
    int     spill_count;
    uint16_t used_callee_mask; /* bitmask of callee-saved regs (RBX, R12..R15) used */
    uint16_t clobber_mask;     /* IPRA: bitmask of caller-saved GPRs actually clobbered by this func */
    bool     has_regalloc;     /* true once p0_regalloc has completed */
} P0Func;

typedef struct {
    P0Func **funcs;
    int      func_count;
    int      func_cap;
    const uint8_t *rodata;
    size_t         rodata_len;
    /* --no-sse: skip the passes that turn scalar code into SSE/AVX vector code */
    bool           no_simd;
    /* Name of call target `fidx` (P0_CALL aux) for diagnostics; covers externs, which
     * have no P0Func. May be NULL. */
    const char *(*func_name)(const void *ctx, int fidx);
    const void    *func_name_ctx;
    /* Lookup caches (p0_opt.c): funcs by fidx, rebuilt when funcs are added, and the number
     * of live P0_CALL sites per fidx, counted once and kept up to date by the inliner. */
    P0Func  **by_fidx;
    int       by_fidx_len;
    int       indexed_funcs;
    int      *site_counts;
    int       site_counts_len;
} P0Module;

/* Reloc callback for emitter so p0_x64.c stays decoupled from UComp internals */
typedef void (*P0EmitRelocFn)(void *ctx, size_t text_off, int sym_idx, uint32_t rtype, int64_t addend);
/* Line-table callback: code from text_off onward comes from (line, file). Called with
 * non-decreasing text_off; NULL disables line recording. */
typedef void (*P0EmitLineFn)(void *ctx, size_t text_off, int line, int file);
/* Unwind callback: the instruction ending at text_off has this stack-frame effect */
typedef void (*P0EmitUnwindFn)(void *ctx, size_t text_off, LatUnwindKind kind, int reg, int32_t value);

typedef struct {
    uint8_t      **text;
    size_t        *text_len;
    size_t        *text_cap;
    void          *reloc_ctx;
    P0EmitRelocFn  add_reloc;
    void          *line_ctx;
    P0EmitLineFn   add_line;
    void          *unwind_ctx;
    P0EmitUnwindFn add_unwind;
    bool           return_thunk;
} P0EmitTarget;

/* IR construction */
P0Func *p0_func_new(const char *name, int fidx, int param_count, bool is_safe);
void    p0_func_free(P0Func *fn);
int32_t p0_new_vreg(P0Func *fn, bool is_local);
int32_t p0_new_label(P0Func *fn);
int     p0_emit(P0Func *fn, P0Inst in);
bool    p0_op_is_pure(P0Op op);

void    p0_mod_init(P0Module *m);
void    p0_mod_add(P0Module *m, P0Func *fn);
P0Func *p0_mod_find(const P0Module *m, int fidx);

/* Hardware intrinsics on the IR path: a P0_CALL whose aux is a negative "function"
 * index registered here. To the passes it is an ordinary call, so it is a memory
 * barrier everywhere (nothing is cached, merged or moved across it) and it is never
 * inlined (there is no P0Func); the register allocator gives it the exact clobber mask
 * of the instructions p0_emit_x64 expands it to, inline, instead of a call. Arguments
 * arrive in rdi, rsi, rdx; the result is in rax. */
typedef enum {
    P0_INTRIN_NONE = 0,
    P0_INTRIN_XADD64,    /* atomic_add64(p, v): lock xadd [p], v; old value */
    P0_INTRIN_XCHG64,    /* atomic_xchg64(p, v): xchg [p], v; old value */
    P0_INTRIN_CAS64,     /* cas64 / atomic_cas64(p, expected, desired): lock cmpxchg; old value */
    P0_INTRIN_XADD32,    /* atomic_add32 */
    P0_INTRIN_XCHG32,    /* atomic_xchg32 */
    P0_INTRIN_CAS32,     /* cas32 / atomic_cas32 */
    P0_INTRIN_AND64,     /* atomic_and64(p, mask): cmpxchg loop; old value */
    P0_INTRIN_OR64,      /* atomic_or64 */
    P0_INTRIN_MFENCE,    /* mfence */
    P0_INTRIN_PAUSE,     /* pause */
    P0_INTRIN_PREFETCH,  /* prefetcht0 [p] */
    P0_INTRIN_COMPILER_FENCE, /* no instruction: only stops the optimizer moving memory accesses */
    P0_INTRIN_UDIV,      /* udiv(a, b): unsigned a / b */
    P0_INTRIN_UREM,      /* umod(a, b): unsigned a % b */
    P0_INTRIN_PEXT,      /* pext64(src, mask) (BMI2) */
    P0_INTRIN_BZHI,      /* bzhi64(src, index) (BMI2) */
    P0_INTRIN_SYSCALL,   /* syscallN(nr, a0..aN-1): Linux syscall; up to 7 operands */
    P0_INTRIN_CALL_PTR,  /* call_fn(fp, a0..a5): an indirect call, so a real call (has_calls) */
    P0_INTRIN_LAST = P0_INTRIN_CALL_PTR,
} P0Intrin;
/* The (negative) function index that stands for intrinsic k */
int p0_intrinsic_fidx(P0Intrin k);
/* Prints fn's live instructions to stderr (debugging: LAT_P0_DUMP=<fn name>) */
void p0_dump(const P0Func *fn, const char *when);
/* The intrinsic a P0_CALL aux stands for, or P0_INTRIN_NONE */
P0Intrin p0_intrinsic_of(int fidx);
/* Caller-saved GPRs the expansion of k writes (besides its argument registers) */
uint16_t p0_intrinsic_clobbers(P0Intrin k);
void    p0_mod_free(P0Module *m);

/* Optimization passes (p0_opt.c) */
void p0_inline_calls(P0Module *mod, P0Func *fn);
void p0_optimize_func(P0Module *mod, P0Func *fn);

/* Global linear-scan register allocation & x86-64 emission (p0_x64.c) */
void p0_regalloc(const P0Module *mod, P0Func *fn);
bool p0_emit_x64(P0Func *fn, P0EmitTarget *tgt, size_t *out_off, size_t *out_size);

/* Direct NVIDIA CUDA PTX emission for @gpu functions (p0_ptx.c) */
bool p0_emit_ptx(const P0Func *fn, char **out_buf, size_t *out_len);

#endif /* LATTICE_P0_IR_H */
