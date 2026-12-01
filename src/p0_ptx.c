#define _GNU_SOURCE
#include "p0_ir.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * Direct NVIDIA CUDA PTX 8.0 / 8.4 Backend for Plane-0 `@gpu fn` Kernels
 *
 * Compiles P0Func 3-address SSA/vreg IR directly into zero-dependency PTX
 * supporting:
 *   - Full structured control flow (if/else, while, for, break/continue, return)
 *   - Coordinates: tid, ntid, ctaid, nctaid, laneid, warpid, activemask
 *   - Dynamic .shared memory (smem_ptr, smem_load/store{8,16,32,64,v4}) + bar.sync
 *   - Global memory (load/store{8,16,32,64,v4}), atomics (add.f32/u32, cas.u32)
 *   - Async global->shared copy (cp.async.ca/cg, zero-fill src_size, commit/wait)
 *   - Warp shuffles (shfl.sync.{bfly,down,up,idx}.b32) & ballot (vote.sync.ballot)
 *   - Fast math (fma.rn.f32, ex2/lg2/rcp/rsqrt.approx.ftz.f32, abs.f32)
 *   - Low-precision casts (bf16, bf16x2, f16, f16x2, fp8 e4m3x2)
 *   - Tensor Core ldmatrix (m8n8.x2/x4, normal & trans) & MMA
 *     (m16n8k16 bf16/f16 -> f32, m16n8k32 fp8 e4m3 -> f32)
 *   - Constant-offset .local tracking so local register arrays (acc[64], a[4], b[2])
 *     emit ld.local/st.local at static offsets, which ptxas SROA-promotes into
 *     hardware SASS registers with zero spills.
 */

static const char *ptx_int_cmp(P0CmpOp cc, bool *is_unsigned) {
    *is_unsigned = false;
    switch (cc) {
        case P0_CC_EQ:  return "eq";
        case P0_CC_NE:  return "ne";
        case P0_CC_LT:  return "lt";
        case P0_CC_LE:  return "le";
        case P0_CC_GT:  return "gt";
        case P0_CC_GE:  return "ge";
        case P0_CC_ULT: *is_unsigned = true; return "lt";
        case P0_CC_ULE: *is_unsigned = true; return "le";
        case P0_CC_UGT: *is_unsigned = true; return "gt";
        case P0_CC_UGE: *is_unsigned = true; return "ge";
    }
    return "eq";
}

static const char *ptx_f32_cmp(P0CmpOp cc) {
    /* P0_CBR_F32 carries x86 ucomiss unsigned CCs: ULT/ULE branch on NaN, UGT/UGE do not. */
    switch (cc) {
        case P0_CC_EQ:  return "eq";
        case P0_CC_NE:  return "neu";
        case P0_CC_LT:  return "lt";
        case P0_CC_LE:  return "le";
        case P0_CC_GT:  return "gt";
        case P0_CC_GE:  return "ge";
        case P0_CC_ULT: return "ltu";
        case P0_CC_ULE: return "leu";
        case P0_CC_UGT: return "gt";
        case P0_CC_UGE: return "ge";
        default:        return "lt";
    }
}

/* Rotates, with the x86 count rule (count & 31 for 32-bit, & 63 for 64-bit). A 32-bit rotate
 * zero-extends its result, like `rol r32` does. src1 < 0 means the count is in imm. */
static void emit_ptx_rotate(FILE *f, const P0Inst *in) {
    bool is64 = (in->op == P0_ROL64 || in->op == P0_ROR64);
    bool left = (in->op == P0_ROL32 || in->op == P0_ROL64);
    if (in->src1 >= 0) fprintf(f, "    cvt.u32.u64 %%rt1, %%v%d;\n", in->src1);
    else fprintf(f, "    mov.u32 %%rt1, %u;\n", (unsigned)(in->imm & 63));
    if (!is64) {
        /* shf.wrap uses the count mod 32 */
        fprintf(f, "    cvt.u32.u64 %%rt0, %%v%d; shf.%s.wrap.b32 %%rt0, %%rt0, %%rt0, %%rt1; cvt.u64.u32 %%v%d, %%rt0;\n",
                in->src0, left ? "l" : "r", in->dst);
        return;
    }
    /* x << n | x >> (64 - n), both counts masked: n == 0 gives x | x */
    fprintf(f, "    and.b32 %%rt1, %%rt1, 63; sub.u32 %%rt2, 64, %%rt1; and.b32 %%rt2, %%rt2, 63;\n"
               "    %s.b64 %%rdt1, %%v%d, %%rt1; %s.b64 %%rdt2, %%v%d, %%rt2; or.b64 %%v%d, %%rdt1, %%rdt2;\n",
            left ? "shl" : "shr", in->src0, left ? "shr" : "shl", in->src0, in->dst);
}

/* LOAD_IDX/STORE_IDX aux encoding (shared with p0_x64.c and p0_opt.c): the element size, negated
 * for a sign-extending load; aux >= 256 means the index is already a byte offset (stride 1) and
 * the size is in the low byte. */
typedef struct { int esz, stride; bool is_signed; } P0IdxAccess;

static P0IdxAccess p0_decode_idx_aux(int aux) {
    P0IdxAccess acc;
    bool byte_scale = (aux >= 256);
    int raw = byte_scale ? (aux & 0xFF) : aux;
    acc.is_signed = (raw < 0);
    acc.esz = acc.is_signed ? -raw : raw;
    if (acc.esz != 1 && acc.esz != 2 && acc.esz != 4) acc.esz = 8;
    acc.stride = byte_scale ? 1 : acc.esz;
    return acc;
}

/* PTX type for an integer load of esz (1, 2 or 4) bytes into a 32-bit register */
static const char *ptx_int_load_type(int esz, bool is_signed) {
    if (esz == 1) return is_signed ? "s8" : "u8";
    if (esz == 2) return is_signed ? "s16" : "u16";
    return is_signed ? "s32" : "u32";
}

/* Emit loading a 32-bit word from ptr_v + byte_off into reg_name (e.g. "%rt0" or "%mc0"),
 * promoting static __lat_loc offsets to .reg .b32 %locK when loc_in_regs is enabled. */
static void emit_load_u32_or_f32(FILE *f, const int64_t *loc_off, int32_t ptr_v,
                                 int64_t byte_off, bool has_local, bool loc_in_regs,
                                 const char *type, const char *reg_name) {
    if (ptr_v >= 0 && loc_off[ptr_v] >= 0) {
        int64_t off = loc_off[ptr_v] + byte_off;
        if (loc_in_regs) {
            fprintf(f, "    mov.b32 %s, %%loc%" PRId64 ";\n", reg_name, off >> 2);
        } else {
            fprintf(f, "    ld.local.%s %s, [__lat_loc + %" PRId64 "];\n", type, reg_name, off);
        }
    } else if (byte_off == 0) {
        fprintf(f, "    ld%s.%s %s, [%%v%d];\n", has_local ? "" : ".global", type, reg_name, ptr_v);
    } else {
        fprintf(f, "    ld%s.%s %s, [%%v%d + %" PRId64 "];\n",
                has_local ? "" : ".global", type, reg_name, ptr_v, byte_off);
    }
}

static void emit_store_u32_or_f32(FILE *f, const int64_t *loc_off, int32_t ptr_v,
                                  int64_t byte_off, bool has_local, bool loc_in_regs,
                                  const char *type, const char *reg_name) {
    if (ptr_v >= 0 && loc_off[ptr_v] >= 0) {
        int64_t off = loc_off[ptr_v] + byte_off;
        if (loc_in_regs) {
            fprintf(f, "    mov.b32 %%loc%" PRId64 ", %s;\n", off >> 2, reg_name);
        } else {
            fprintf(f, "    st.local.%s [__lat_loc + %" PRId64 "], %s;\n", type, off, reg_name);
        }
    } else if (byte_off == 0) {
        fprintf(f, "    st%s.%s [%%v%d], %s;\n", has_local ? "" : ".global", type, ptr_v, reg_name);
    } else {
        fprintf(f, "    st%s.%s [%%v%d + %" PRId64 "], %s;\n",
                has_local ? "" : ".global", type, ptr_v, byte_off, reg_name);
    }
}

bool p0_emit_ptx(const P0Func *fn, char **out_buf, size_t *out_len) {
    if (!fn || !out_buf || !out_len) return false;
    *out_buf = NULL;
    *out_len = 0;

    bool needs_sm89 = false;
    bool needs_smem = false;
    for (int i = 0; i < fn->inst_count; i++) {
        const P0Inst *in = &fn->insts[i];
        if (in->dead) continue;
        if ((in->op == P0_GPU_MMA && in->aux == 2) ||
            (in->op == P0_GPU_CVT && in->aux == 3)) {
            needs_sm89 = true;
        }
        if ((in->op == P0_GPU_SREG && in->aux == P0_GPU_SREG_SMEM_PTR) ||
            in->op == P0_GPU_SMEM_LD || in->op == P0_GPU_SMEM_ST ||
            in->op == P0_GPU_CP_ASYNC || in->op == P0_GPU_LDMATRIX ||
            ((in->op == P0_GPU_V4_LD || in->op == P0_GPU_V4_ST) && in->aux == 1)) {
            needs_smem = true;
        }
    }

    int nv = fn->vreg_count > 0 ? fn->vreg_count : 1;
    int64_t loc_bytes = fn->stack_buf_bytes > 0 ? ((int64_t)fn->stack_buf_bytes + 15) & ~15LL : 0;
    bool has_local = (loc_bytes > 0);

    /* Track single-definition vregs holding static offsets into __lat_loc */
    int *def_cnt = (int *)calloc((size_t)nv, sizeof(int));
    int64_t *loc_off = (int64_t *)malloc((size_t)nv * sizeof(int64_t));
    if (!def_cnt || !loc_off) {
        free(def_cnt); free(loc_off);
        return false;
    }
    for (int v = 0; v < nv; v++) loc_off[v] = -1;

    for (int i = 0; i < fn->inst_count; i++) {
        const P0Inst *in = &fn->insts[i];
        if (in->dead) continue;
        if (in->dst >= 0 && in->dst < nv) def_cnt[in->dst]++;
    }
    if (has_local) {
        for (int pass = 0; pass < 3; pass++) {
            for (int i = 0; i < fn->inst_count; i++) {
                const P0Inst *in = &fn->insts[i];
                if (in->dead || in->dst < 0 || in->dst >= nv || def_cnt[in->dst] != 1) continue;
                if (in->op == P0_LEA_FRAME) {
                    int64_t off = loc_bytes - in->imm;
                    if (off >= 0 && off < loc_bytes) loc_off[in->dst] = off;
                } else if (in->op == P0_MOV && in->src0 >= 0 && loc_off[in->src0] >= 0) {
                    loc_off[in->dst] = loc_off[in->src0];
                } else if (in->op == P0_ADD_IMM && in->src0 >= 0 && loc_off[in->src0] >= 0) {
                    int64_t off = loc_off[in->src0] + in->imm;
                    if (off >= 0 && off < loc_bytes) loc_off[in->dst] = off;
                } else if (in->op == P0_SUB_IMM && in->src0 >= 0 && loc_off[in->src0] >= 0) {
                    int64_t off = loc_off[in->src0] - in->imm;
                    if (off >= 0 && off < loc_bytes) loc_off[in->dst] = off;
                }
            }
        }
    }

    /* Check if all __lat_loc accesses are static 4-byte-aligned 32-bit ops -> promote to .reg .b32 %loc<N>! */
    bool loc_in_regs = has_local && ((loc_bytes & 3) == 0);
    if (loc_in_regs) {
        for (int i = 0; i < fn->inst_count && loc_in_regs; i++) {
            const P0Inst *in = &fn->insts[i];
            if (in->dead) continue;
            bool s0l = (in->src0 >= 0 && in->src0 < nv && loc_off[in->src0] >= 0);
            bool s1l = (in->src1 >= 0 && in->src1 < nv && loc_off[in->src1] >= 0);
            bool s2l = (in->src2 >= 0 && in->src2 < nv && loc_off[in->src2] >= 0);
            if (in->op == P0_LEA_FRAME) {
                if (in->dst < 0 || in->dst >= nv || loc_off[in->dst] < 0) loc_in_regs = false;
                continue;
            }
            if (in->op == P0_GPU_MMA) {
                for (int a = 0; a < 4; a++) {
                    int32_t av = in->call_args[a];
                    int64_t need = (a == 2) ? 8 : 16;
                    if (av >= 0 && av < nv && loc_off[av] >= 0) {
                        if ((loc_off[av] & 3) != 0 || loc_off[av] + need > loc_bytes) loc_in_regs = false;
                    }
                }
                continue;
            }
            if (in->op == P0_CALL) {
                for (int a = 0; a < (int)in->imm && a < P0_MAX_CALL_ARGS; a++) {
                    int32_t av = in->call_args[a];
                    if (av >= 0 && av < nv && loc_off[av] >= 0) loc_in_regs = false;
                }
                continue;
            }
            if (!s0l && !s1l && !s2l) continue;
            if (in->op == P0_MOV || in->op == P0_ADD_IMM || in->op == P0_SUB_IMM) {
                if (!s0l || s1l || s2l || in->dst < 0 || in->dst >= nv || loc_off[in->dst] < 0)
                    loc_in_regs = false;
            } else if (in->op == P0_LOAD32 || in->op == P0_STORE32) {
                int64_t off = loc_off[in->src0] + in->imm;
                if (!s0l || s1l || s2l || (off & 3) != 0 || off < 0 || off + 4 > loc_bytes)
                    loc_in_regs = false;
            } else if (in->op == P0_GPU_LDMATRIX || in->op == P0_GPU_V4_LD) {
                /* src0 is the local register dest; src1 is the global/shared address and cannot be local. */
                int64_t need = (in->op == P0_GPU_LDMATRIX && in->aux >= 2) ? 8 : 16;
                if (s1l || s2l) {
                    loc_in_regs = false;
                } else if (s0l && ((loc_off[in->src0] & 3) != 0 || loc_off[in->src0] + need > loc_bytes)) {
                    loc_in_regs = false;
                }
            } else if (in->op == P0_GPU_V4_ST) {
                /* src1 is the local register source; src0 is the global/shared address and cannot be local. */
                if (s0l || s2l) {
                    loc_in_regs = false;
                } else if (s1l && ((loc_off[in->src1] & 3) != 0 || loc_off[in->src1] + 16 > loc_bytes)) {
                    loc_in_regs = false;
                }
            } else {
                loc_in_regs = false;
            }
        }
    }
    if (loc_in_regs) has_local = false;

    FILE *f = open_memstream(out_buf, out_len);
    if (!f) {
        free(def_cnt); free(loc_off);
        return false;
    }

    fprintf(f, "// Generated by Lattice @gpu PTX backend (%s)\n", fn->name);
    if (needs_sm89) {
        fprintf(f, ".version 8.4\n.target sm_89\n.address_size 64\n\n");
    } else {
        fprintf(f, ".version 8.0\n.target sm_80\n.address_size 64\n\n");
    }
    if (needs_smem) {
        fprintf(f, ".extern .shared .align 16 .b8 __lat_smem[];\n\n");
    }

    fprintf(f, ".visible .entry %s(\n", fn->name);
    for (int p = 0; p < fn->param_count; p++) {
        fprintf(f, "    .param .u64 p_%d%s\n", p, (p + 1 < fn->param_count) ? "," : "");
    }
    fprintf(f, ")\n{\n");

    if (loc_in_regs) {
        fprintf(f, "    .reg .b32 %%loc<%" PRId64 ">;\n", loc_bytes >> 2);
    } else if (has_local) {
        fprintf(f, "    .local .align 16 .b8 __lat_loc[%" PRId64 "];\n", loc_bytes);
    }
    fprintf(f, "    .reg .b64 %%v<%d>;\n", nv);
    fprintf(f, "    .reg .b64 %%rdt<4>;\n");
    fprintf(f, "    .reg .b32 %%rt<8>;\n");
    fprintf(f, "    .reg .b16 %%ht<4>;\n");
    fprintf(f, "    .reg .f32 %%ft<8>;\n");
    fprintf(f, "    .reg .f64 %%dt<4>;\n");
    fprintf(f, "    .reg .f32 %%mc<4>;\n");
    fprintf(f, "    .reg .f32 %%md<4>;\n");
    fprintf(f, "    .reg .pred %%p<4>;\n\n");

    /* Zero-initialize all vregs only if needed? No, ptxas allows uninit before def,
     * and params are loaded via P0_PARAM instructions. */
    bool ok = true;
    for (int i = 0; i < fn->inst_count && ok; i++) {
        const P0Inst *in = &fn->insts[i];
        if (in->dead) continue;

        switch (in->op) {
            case P0_NOP:
                break;

            case P0_CONST:
                fprintf(f, "    mov.u64 %%v%d, %" PRIu64 ";\n", in->dst, (uint64_t)in->imm);
                break;

            case P0_PARAM:
                fprintf(f, "    ld.param.u64 %%v%d, [p_%d];\n", in->dst, (int)in->imm);
                break;

            case P0_MOV:
                fprintf(f, "    mov.b64 %%v%d, %%v%d;\n", in->dst, in->src0);
                break;

            case P0_ADD:
                fprintf(f, "    add.s64 %%v%d, %%v%d, %%v%d;\n", in->dst, in->src0, in->src1);
                break;
            case P0_SUB:
                fprintf(f, "    sub.s64 %%v%d, %%v%d, %%v%d;\n", in->dst, in->src0, in->src1);
                break;
            case P0_ADD32:
                fprintf(f, "    cvt.u32.u64 %%rt0, %%v%d; cvt.u32.u64 %%rt1, %%v%d;\n"
                           "    add.u32 %%rt0, %%rt0, %%rt1; cvt.u64.u32 %%v%d, %%rt0;\n",
                        in->src0, in->src1, in->dst);
                break;
            case P0_SUB32:
                fprintf(f, "    cvt.u32.u64 %%rt0, %%v%d; cvt.u32.u64 %%rt1, %%v%d;\n"
                           "    sub.u32 %%rt0, %%rt0, %%rt1; cvt.u64.u32 %%v%d, %%rt0;\n",
                        in->src0, in->src1, in->dst);
                break;
            case P0_MUL:
                fprintf(f, "    mul.lo.s64 %%v%d, %%v%d, %%v%d;\n", in->dst, in->src0, in->src1);
                break;
            case P0_UMULH64:
                fprintf(f, "    mul.hi.u64 %%v%d, %%v%d, %%v%d;\n", in->dst, in->src0, in->src1);
                break;
            case P0_SMULH64:
                fprintf(f, "    mul.hi.s64 %%v%d, %%v%d, %%v%d;\n", in->dst, in->src0, in->src1);
                break;
            case P0_SDIV:
                fprintf(f, "    div.s64 %%v%d, %%v%d, %%v%d;\n", in->dst, in->src0, in->src1);
                break;
            case P0_SREM:
                fprintf(f, "    rem.s64 %%v%d, %%v%d, %%v%d;\n", in->dst, in->src0, in->src1);
                break;
            case P0_UDIV:
                fprintf(f, "    div.u64 %%v%d, %%v%d, %%v%d;\n", in->dst, in->src0, in->src1);
                break;
            case P0_UREM:
                fprintf(f, "    rem.u64 %%v%d, %%v%d, %%v%d;\n", in->dst, in->src0, in->src1);
                break;
            case P0_SDIV_IMM:
                fprintf(f, "    div.s64 %%v%d, %%v%d, %" PRId64 ";\n", in->dst, in->src0, in->imm);
                break;
            case P0_SREM_IMM:
                fprintf(f, "    rem.s64 %%v%d, %%v%d, %" PRId64 ";\n", in->dst, in->src0, in->imm);
                break;
            case P0_AND:
                fprintf(f, "    and.b64 %%v%d, %%v%d, %%v%d;\n", in->dst, in->src0, in->src1);
                break;
            case P0_ANDN:
                fprintf(f, "    not.b64 %%rdt0, %%v%d; and.b64 %%v%d, %%rdt0, %%v%d;\n", in->src0, in->dst, in->src1);
                break;
            case P0_OR:
                fprintf(f, "    or.b64 %%v%d, %%v%d, %%v%d;\n", in->dst, in->src0, in->src1);
                break;
            case P0_XOR:
                fprintf(f, "    xor.b64 %%v%d, %%v%d, %%v%d;\n", in->dst, in->src0, in->src1);
                break;
            /* PTX clamps shift counts >= 64 (shl gives 0); the CPU backends use the x86 rule of
             * count & 63, so mask the count to give the same result on both */
            case P0_SHL:
                fprintf(f, "    cvt.u32.u64 %%rt0, %%v%d; and.b32 %%rt0, %%rt0, 63; shl.b64 %%v%d, %%v%d, %%rt0;\n",
                        in->src1, in->dst, in->src0);
                break;
            case P0_ASHR:
                fprintf(f, "    cvt.u32.u64 %%rt0, %%v%d; and.b32 %%rt0, %%rt0, 63; shr.s64 %%v%d, %%v%d, %%rt0;\n",
                        in->src1, in->dst, in->src0);
                break;
            case P0_LSHR:
                fprintf(f, "    cvt.u32.u64 %%rt0, %%v%d; and.b32 %%rt0, %%rt0, 63; shr.u64 %%v%d, %%v%d, %%rt0;\n",
                        in->src1, in->dst, in->src0);
                break;
            case P0_ROL32:
            case P0_ROR32:
            case P0_ROL64:
            case P0_ROR64:
                emit_ptx_rotate(f, in);
                break;

            case P0_ADD_IMM:
                fprintf(f, "    add.s64 %%v%d, %%v%d, %" PRId64 ";\n", in->dst, in->src0, in->imm);
                break;
            case P0_ADD3_IMM:
                fprintf(f, "    add.s64 %%rdt0, %%v%d, %%v%d; add.s64 %%v%d, %%rdt0, %" PRId64 ";\n",
                        in->src0, in->src1, in->dst, in->imm);
                break;
            case P0_SUB_IMM:
                fprintf(f, "    sub.s64 %%v%d, %%v%d, %" PRId64 ";\n", in->dst, in->src0, in->imm);
                break;
            case P0_MUL_IMM:
                fprintf(f, "    mul.lo.s64 %%v%d, %%v%d, %" PRId64 ";\n", in->dst, in->src0, in->imm);
                break;
            case P0_AND_IMM:
                fprintf(f, "    and.b64 %%v%d, %%v%d, %" PRIu64 ";\n", in->dst, in->src0, (uint64_t)in->imm);
                break;
            case P0_OR_IMM:
                fprintf(f, "    or.b64 %%v%d, %%v%d, %" PRIu64 ";\n", in->dst, in->src0, (uint64_t)in->imm);
                break;
            case P0_XOR_IMM:
                fprintf(f, "    xor.b64 %%v%d, %%v%d, %" PRIu64 ";\n", in->dst, in->src0, (uint64_t)in->imm);
                break;
            case P0_SHL_IMM:
                fprintf(f, "    shl.b64 %%v%d, %%v%d, %u;\n", in->dst, in->src0, (unsigned)(in->imm & 63));
                break;
            case P0_ASHR_IMM:
                fprintf(f, "    shr.s64 %%v%d, %%v%d, %u;\n", in->dst, in->src0, (unsigned)(in->imm & 63));
                break;
            case P0_LSHR_IMM:
                fprintf(f, "    shr.u64 %%v%d, %%v%d, %u;\n", in->dst, in->src0, (unsigned)(in->imm & 63));
                break;

            case P0_NEG:
                fprintf(f, "    neg.s64 %%v%d, %%v%d;\n", in->dst, in->src0);
                break;
            case P0_NOT:
                fprintf(f, "    not.b64 %%v%d, %%v%d;\n", in->dst, in->src0);
                break;
            case P0_NOT32:
                fprintf(f, "    cvt.u32.u64 %%rt0, %%v%d; not.b32 %%rt0, %%rt0; cvt.u64.u32 %%v%d, %%rt0;\n",
                        in->src0, in->dst);
                break;
            case P0_LNOT:
                fprintf(f, "    setp.eq.u64 %%p0, %%v%d, 0; selp.u64 %%v%d, 1, 0, %%p0;\n",
                        in->src0, in->dst);
                break;
            case P0_SELECT:
                fprintf(f, "    setp.ne.u64 %%p0, %%v%d, 0; selp.b64 %%v%d, %%v%d, %%v%d, %%p0;\n",
                        in->src0, in->dst, in->src1, in->src2);
                break;
            case P0_SELECT_CMP_IMM: {
                bool isu = false;
                const char *cc = ptx_int_cmp((P0CmpOp)in->aux, &isu);
                if (isu) {
                    fprintf(f, "    setp.%s.u64 %%p0, %%v%d, %" PRIu64 "; selp.b64 %%v%d, %%v%d, %%v%d, %%p0;\n",
                            cc, in->src0, (uint64_t)in->imm, in->dst, in->src1, in->src2);
                } else {
                    fprintf(f, "    setp.%s.s64 %%p0, %%v%d, %" PRId64 "; selp.b64 %%v%d, %%v%d, %%v%d, %%p0;\n",
                            cc, in->src0, in->imm, in->dst, in->src1, in->src2);
                }
                break;
            }
            case P0_CLZ64:
                fprintf(f, "    clz.b64 %%rt0, %%v%d; cvt.u64.u32 %%v%d, %%rt0;\n", in->src0, in->dst);
                break;
            case P0_POPCNT64:
                fprintf(f, "    popc.b64 %%rt0, %%v%d; cvt.u64.u32 %%v%d, %%rt0;\n", in->src0, in->dst);
                break;
            case P0_CTZ64:
                fprintf(f, "    brev.b64 %%rdt0, %%v%d; clz.b64 %%rt0, %%rdt0; cvt.u64.u32 %%v%d, %%rt0;\n",
                        in->src0, in->dst);
                break;

            case P0_CMP: {
                bool isu = false;
                const char *cc = ptx_int_cmp((P0CmpOp)in->aux, &isu);
                fprintf(f, "    setp.%s.%s %%p0, %%v%d, %%v%d; selp.u64 %%v%d, 1, 0, %%p0;\n",
                        cc, isu ? "u64" : "s64", in->src0, in->src1, in->dst);
                break;
            }
            case P0_CMP_IMM: {
                bool isu = false;
                const char *cc = ptx_int_cmp((P0CmpOp)in->aux, &isu);
                if (isu) {
                    fprintf(f, "    setp.%s.u64 %%p0, %%v%d, %" PRIu64 "; selp.u64 %%v%d, 1, 0, %%p0;\n",
                            cc, in->src0, (uint64_t)in->imm, in->dst);
                } else {
                    fprintf(f, "    setp.%s.s64 %%p0, %%v%d, %" PRId64 "; selp.u64 %%v%d, 1, 0, %%p0;\n",
                            cc, in->src0, in->imm, in->dst);
                }
                break;
            }

            /* Scalar f32 operations (IEEE-754 bits in low 32 bits of vreg). add/sub/mul carry
             * .rn: without a rounding modifier ptxas may fuse a mul and an add into an fma, so
             * results would differ from the CPU; only an explicit f32_fma contracts. */
            case P0_F32_ADD:
            case P0_F32_SUB:
            case P0_F32_MUL:
            case P0_F32_DIV:
            case P0_F32_MIN:
            case P0_F32_MAX: {
                const char *op = (in->op == P0_F32_ADD) ? "add.rn.f32" :
                                 (in->op == P0_F32_SUB) ? "sub.rn.f32" :
                                 (in->op == P0_F32_MUL) ? "mul.rn.f32" :
                                 (in->op == P0_F32_DIV) ? "div.rn.f32" :
                                 (in->op == P0_F32_MIN) ? "min.f32" : "max.f32";
                fprintf(f,
                        "    cvt.u32.u64 %%rt0, %%v%d; mov.b32 %%ft0, %%rt0;\n"
                        "    cvt.u32.u64 %%rt1, %%v%d; mov.b32 %%ft1, %%rt1;\n"
                        "    %s %%ft2, %%ft0, %%ft1;\n"
                        "    mov.b32 %%rt0, %%ft2; cvt.u64.u32 %%v%d, %%rt0;\n",
                        in->src0, in->src1, op, in->dst);
                break;
            }
            case P0_F32_LT:
            case P0_F32_GT:
                fprintf(f,
                        "    cvt.u32.u64 %%rt0, %%v%d; mov.b32 %%ft0, %%rt0;\n"
                        "    cvt.u32.u64 %%rt1, %%v%d; mov.b32 %%ft1, %%rt1;\n"
                        "    setp.%s.f32 %%p0, %%ft0, %%ft1; selp.u64 %%v%d, 1, 0, %%p0;\n",
                        in->src0, in->src1, (in->op == P0_F32_LT) ? "lt" : "gt", in->dst);
                break;
            case P0_F32_NEG:
                fprintf(f, "    cvt.u32.u64 %%rt0, %%v%d; xor.b32 %%rt0, %%rt0, 0x80000000; cvt.u64.u32 %%v%d, %%rt0;\n",
                        in->src0, in->dst);
                break;
            case P0_F32_SQRT:
                fprintf(f,
                        "    cvt.u32.u64 %%rt0, %%v%d; mov.b32 %%ft0, %%rt0;\n"
                        "    sqrt.rn.f32 %%ft1, %%ft0;\n"
                        "    mov.b32 %%rt0, %%ft1; cvt.u64.u32 %%v%d, %%rt0;\n",
                        in->src0, in->dst);
                break;
            case P0_F32_FROM_INT:
                fprintf(f,
                        "    cvt.rn.f32.s64 %%ft0, %%v%d;\n"
                        "    mov.b32 %%rt0, %%ft0; cvt.u64.u32 %%v%d, %%rt0;\n",
                        in->src0, in->dst);
                break;
            case P0_F32_TO_INT:
                fprintf(f,
                        "    cvt.u32.u64 %%rt0, %%v%d; mov.b32 %%ft0, %%rt0;\n"
                        "    cvt.rzi.s64.f32 %%v%d, %%ft0;\n",
                        in->src0, in->dst);
                break;

            /* Local / global memory loads & stores */
            case P0_LEA_FRAME: {
                if (loc_in_regs) break;
                int64_t off = loc_bytes - in->imm;
                fprintf(f, "    cvta.local.u64 %%v%d, __lat_loc;\n", in->dst);
                if (off != 0) {
                    fprintf(f, "    add.u64 %%v%d, %%v%d, %" PRId64 ";\n", in->dst, in->dst, off);
                }
                break;
            }
            case P0_LOAD8:
            case P0_LOAD16:
            case P0_LOAD32:
            case P0_LOAD64: {
                /* aux != 0 asks for sign extension (i8/i16/i32), as in the x64 backend */
                bool is_signed = (in->aux != 0);
                int esz = (in->op == P0_LOAD8) ? 1 : (in->op == P0_LOAD16) ? 2 : (in->op == P0_LOAD32) ? 4 : 8;
                const char *ty = ptx_int_load_type(esz, is_signed);
                const char *widen = is_signed ? "cvt.s64.s32" : "cvt.u64.u32";
                const char *sp = has_local ? "" : ".global";
                bool is_loc = (in->src0 >= 0 && loc_off[in->src0] >= 0);
                int64_t off = is_loc ? (loc_off[in->src0] + in->imm) : in->imm;
                if (in->op == P0_LOAD64) {
                    if (is_loc) fprintf(f, "    ld.local.u64 %%v%d, [__lat_loc + %" PRId64 "];\n", in->dst, off);
                    else if (off == 0) fprintf(f, "    ld%s.u64 %%v%d, [%%v%d];\n", sp, in->dst, in->src0);
                    else fprintf(f, "    ld%s.u64 %%v%d, [%%v%d + %" PRId64 "];\n", sp, in->dst, in->src0, off);
                } else {
                    /* only LOAD32 can reach a register-promoted local word */
                    if (is_loc && loc_in_regs) fprintf(f, "    %s %%v%d, %%loc%" PRId64 ";\n", widen, in->dst, off >> 2);
                    else if (is_loc) fprintf(f, "    ld.local.%s %%rt0, [__lat_loc + %" PRId64 "]; %s %%v%d, %%rt0;\n", ty, off, widen, in->dst);
                    else if (off == 0) fprintf(f, "    ld%s.%s %%rt0, [%%v%d]; %s %%v%d, %%rt0;\n", sp, ty, in->src0, widen, in->dst);
                    else fprintf(f, "    ld%s.%s %%rt0, [%%v%d + %" PRId64 "]; %s %%v%d, %%rt0;\n", sp, ty, in->src0, off, widen, in->dst);
                }
                break;
            }
            case P0_STORE8:
            case P0_STORE16:
            case P0_STORE32:
            case P0_STORE64: {
                const char *ty = (in->op == P0_STORE8) ? "u8" :
                                 (in->op == P0_STORE16) ? "u16" :
                                 (in->op == P0_STORE32) ? "u32" : "u64";
                const char *sp = has_local ? "" : ".global";
                bool is_loc = (in->src0 >= 0 && loc_off[in->src0] >= 0);
                int64_t off = is_loc ? (loc_off[in->src0] + in->imm) : in->imm;
                if (in->op == P0_STORE64) {
                    if (is_loc) fprintf(f, "    st.local.u64 [__lat_loc + %" PRId64 "], %%v%d;\n", off, in->src1);
                    else if (off == 0) fprintf(f, "    st%s.u64 [%%v%d], %%v%d;\n", sp, in->src0, in->src1);
                    else fprintf(f, "    st%s.u64 [%%v%d + %" PRId64 "], %%v%d;\n", sp, in->src0, off, in->src1);
                } else if (is_loc && loc_in_regs) {
                    fprintf(f, "    cvt.u32.u64 %%loc%" PRId64 ", %%v%d;\n", off >> 2, in->src1);
                } else {
                    fprintf(f, "    cvt.u32.u64 %%rt0, %%v%d;\n", in->src1);
                    if (is_loc) fprintf(f, "    st.local.%s [__lat_loc + %" PRId64 "], %%rt0;\n", ty, off);
                    else if (off == 0) fprintf(f, "    st%s.%s [%%v%d], %%rt0;\n", sp, ty, in->src0);
                    else fprintf(f, "    st%s.%s [%%v%d + %" PRId64 "], %%rt0;\n", sp, ty, in->src0, off);
                }
                break;
            }
            case P0_LOAD_IDX: {
                P0IdxAccess acc = p0_decode_idx_aux(in->aux);
                const char *ty = ptx_int_load_type(acc.esz, acc.is_signed);
                const char *sp = has_local ? "" : ".global";
                fprintf(f, "    mul.lo.s64 %%rdt0, %%v%d, %d; add.u64 %%rdt0, %%v%d, %%rdt0;\n",
                        in->src1, acc.stride, in->src0);
                if (in->imm != 0) fprintf(f, "    add.u64 %%rdt0, %%rdt0, %" PRId64 ";\n", in->imm);
                if (acc.esz == 8) {
                    fprintf(f, "    ld%s.u64 %%v%d, [%%rdt0];\n", sp, in->dst);
                } else {
                    fprintf(f, "    ld%s.%s %%rt0, [%%rdt0]; %s %%v%d, %%rt0;\n", sp, ty,
                            acc.is_signed ? "cvt.s64.s32" : "cvt.u64.u32", in->dst);
                }
                break;
            }
            case P0_STORE_IDX: {
                P0IdxAccess acc = p0_decode_idx_aux(in->aux);
                int esz = acc.esz;
                const char *ty = (esz == 1) ? "u8" : (esz == 2) ? "u16" : (esz == 4) ? "u32" : "u64";
                const char *sp = has_local ? "" : ".global";
                fprintf(f, "    mul.lo.s64 %%rdt0, %%v%d, %d; add.u64 %%rdt0, %%v%d, %%rdt0;\n",
                        in->src1, acc.stride, in->src0);
                if (in->imm != 0) fprintf(f, "    add.u64 %%rdt0, %%rdt0, %" PRId64 ";\n", in->imm);
                if (esz == 8) {
                    fprintf(f, "    st%s.u64 [%%rdt0], %%v%d;\n", sp, in->src2);
                } else {
                    fprintf(f, "    cvt.u32.u64 %%rt0, %%v%d; st%s.%s [%%rdt0], %%rt0;\n", in->src2, sp, ty);
                }
                break;
            }

            /* Control flow */
            case P0_LABEL:
                fprintf(f, "L_%d:\n", in->aux);
                break;
            case P0_BR:
                fprintf(f, "    bra L_%d;\n", in->aux);
                break;
            case P0_CBR_ZERO:
                fprintf(f, "    setp.eq.u64 %%p0, %%v%d, 0; @%%p0 bra L_%d;\n", in->src0, in->aux);
                break;
            case P0_CBR_NONZERO:
                fprintf(f, "    setp.ne.u64 %%p0, %%v%d, 0; @%%p0 bra L_%d;\n", in->src0, in->aux);
                break;
            case P0_CBR_CMP: {
                bool isu = false;
                const char *cc = ptx_int_cmp(p0_cbr_cc(in->aux), &isu);
                fprintf(f, "    setp.%s.%s %%p0, %%v%d, %%v%d; @%%p0 bra L_%d;\n",
                        cc, isu ? "u64" : "s64", in->src0, in->src1, p0_cbr_label(in->aux));
                break;
            }
            case P0_CBR_CMP_IMM: {
                bool isu = false;
                const char *cc = ptx_int_cmp(p0_cbr_cc(in->aux), &isu);
                if (isu) {
                    fprintf(f, "    setp.%s.u64 %%p0, %%v%d, %" PRIu64 "; @%%p0 bra L_%d;\n",
                            cc, in->src0, (uint64_t)in->imm, p0_cbr_label(in->aux));
                } else {
                    fprintf(f, "    setp.%s.s64 %%p0, %%v%d, %" PRId64 "; @%%p0 bra L_%d;\n",
                            cc, in->src0, in->imm, p0_cbr_label(in->aux));
                }
                break;
            }
            case P0_CBR_F32: {
                const char *cc = ptx_f32_cmp(p0_cbr_cc(in->aux));
                fprintf(f,
                        "    cvt.u32.u64 %%rt0, %%v%d; mov.b32 %%ft0, %%rt0;\n"
                        "    cvt.u32.u64 %%rt1, %%v%d; mov.b32 %%ft1, %%rt1;\n"
                        "    setp.%s.f32 %%p0, %%ft0, %%ft1; @%%p0 bra L_%d;\n",
                        in->src0, in->src1, cc, p0_cbr_label(in->aux));
                break;
            }
            case P0_RET:
                fprintf(f, "    ret;\n");
                break;

            /* ================================================================
             * GPU / PTX Kernel Primitives
             * ================================================================ */
            case P0_GPU_SREG:
                switch ((P0GpuSreg)in->aux) {
                    case P0_GPU_SREG_TID_X:
                        fprintf(f, "    mov.u32 %%rt0, %%tid.x; cvt.u64.u32 %%v%d, %%rt0;\n", in->dst); break;
                    case P0_GPU_SREG_TID_Y:
                        fprintf(f, "    mov.u32 %%rt0, %%tid.y; cvt.u64.u32 %%v%d, %%rt0;\n", in->dst); break;
                    case P0_GPU_SREG_TID_Z:
                        fprintf(f, "    mov.u32 %%rt0, %%tid.z; cvt.u64.u32 %%v%d, %%rt0;\n", in->dst); break;
                    case P0_GPU_SREG_NTID_X:
                        fprintf(f, "    mov.u32 %%rt0, %%ntid.x; cvt.u64.u32 %%v%d, %%rt0;\n", in->dst); break;
                    case P0_GPU_SREG_NTID_Y:
                        fprintf(f, "    mov.u32 %%rt0, %%ntid.y; cvt.u64.u32 %%v%d, %%rt0;\n", in->dst); break;
                    case P0_GPU_SREG_NTID_Z:
                        fprintf(f, "    mov.u32 %%rt0, %%ntid.z; cvt.u64.u32 %%v%d, %%rt0;\n", in->dst); break;
                    case P0_GPU_SREG_CTAID_X:
                        fprintf(f, "    mov.u32 %%rt0, %%ctaid.x; cvt.u64.u32 %%v%d, %%rt0;\n", in->dst); break;
                    case P0_GPU_SREG_CTAID_Y:
                        fprintf(f, "    mov.u32 %%rt0, %%ctaid.y; cvt.u64.u32 %%v%d, %%rt0;\n", in->dst); break;
                    case P0_GPU_SREG_CTAID_Z:
                        fprintf(f, "    mov.u32 %%rt0, %%ctaid.z; cvt.u64.u32 %%v%d, %%rt0;\n", in->dst); break;
                    case P0_GPU_SREG_NCTAID_X:
                        fprintf(f, "    mov.u32 %%rt0, %%nctaid.x; cvt.u64.u32 %%v%d, %%rt0;\n", in->dst); break;
                    case P0_GPU_SREG_NCTAID_Y:
                        fprintf(f, "    mov.u32 %%rt0, %%nctaid.y; cvt.u64.u32 %%v%d, %%rt0;\n", in->dst); break;
                    case P0_GPU_SREG_NCTAID_Z:
                        fprintf(f, "    mov.u32 %%rt0, %%nctaid.z; cvt.u64.u32 %%v%d, %%rt0;\n", in->dst); break;
                    case P0_GPU_SREG_LANEID:
                        fprintf(f, "    mov.u32 %%rt0, %%laneid; cvt.u64.u32 %%v%d, %%rt0;\n", in->dst); break;
                    case P0_GPU_SREG_WARPID:
                        fprintf(f, "    mov.u32 %%rt0, %%tid.x; shr.u32 %%rt0, %%rt0, 5; cvt.u64.u32 %%v%d, %%rt0;\n", in->dst); break;
                    case P0_GPU_SREG_ACTIVEMASK:
                        fprintf(f, "    activemask.b32 %%rt0; cvt.u64.u32 %%v%d, %%rt0;\n", in->dst); break;
                    case P0_GPU_SREG_SMEM_PTR:
                        fprintf(f, "    mov.u64 %%v%d, __lat_smem;\n", in->dst); break;
                }
                break;

            case P0_GPU_BAR:
                if (in->aux == 0) {
                    if (in->src0 >= 0) {
                        fprintf(f, "    cvt.u32.u64 %%rt0, %%v%d; bar.sync %%rt0;\n", in->src0);
                    } else {
                        fprintf(f, "    bar.sync %" PRId64 ";\n", in->imm);
                    }
                } else if (in->aux == 1) {
                    fprintf(f, "    cvt.u32.u64 %%rt0, %%v%d; bar.warp.sync %%rt0;\n", in->src0);
                } else if (in->aux == 2) {
                    fprintf(f, "    membar.cta;\n");
                } else if (in->aux == 3) {
                    fprintf(f, "    membar.gl;\n");
                } else {
                    fprintf(f, "    membar.sys;\n");
                }
                break;

            case P0_GPU_SMEM_LD: {
                const char *ty = (in->aux == 1) ? "u8" : (in->aux == 2) ? "u16" : (in->aux == 4) ? "u32" : "u64";
                if (in->aux == 8) {
                    if (in->imm == 0) fprintf(f, "    ld.shared.u64 %%v%d, [%%v%d];\n", in->dst, in->src0);
                    else fprintf(f, "    ld.shared.u64 %%v%d, [%%v%d + %" PRId64 "];\n", in->dst, in->src0, in->imm);
                } else {
                    if (in->imm == 0) fprintf(f, "    ld.shared.%s %%rt0, [%%v%d]; cvt.u64.u32 %%v%d, %%rt0;\n", ty, in->src0, in->dst);
                    else fprintf(f, "    ld.shared.%s %%rt0, [%%v%d + %" PRId64 "]; cvt.u64.u32 %%v%d, %%rt0;\n", ty, in->src0, in->imm, in->dst);
                }
                break;
            }
            case P0_GPU_SMEM_ST: {
                const char *ty = (in->aux == 1) ? "u8" : (in->aux == 2) ? "u16" : (in->aux == 4) ? "u32" : "u64";
                if (in->aux == 8) {
                    if (in->imm == 0) fprintf(f, "    st.shared.u64 [%%v%d], %%v%d;\n", in->src0, in->src1);
                    else fprintf(f, "    st.shared.u64 [%%v%d + %" PRId64 "], %%v%d;\n", in->src0, in->imm, in->src1);
                } else {
                    fprintf(f, "    cvt.u32.u64 %%rt0, %%v%d;\n", in->src1);
                    if (in->imm == 0) fprintf(f, "    st.shared.%s [%%v%d], %%rt0;\n", ty, in->src0);
                    else fprintf(f, "    st.shared.%s [%%v%d + %" PRId64 "], %%rt0;\n", ty, in->src0, in->imm);
                }
                break;
            }

            case P0_GPU_V4_LD: {
                const char *sp = (in->aux == 1) ? ".shared" : ".global";
                fprintf(f, "    ld%s.v4.u32 {%%rt0, %%rt1, %%rt2, %%rt3}, [%%v%d];\n", sp, in->src1);
                emit_store_u32_or_f32(f, loc_off, in->src0, 0,  has_local, loc_in_regs, "u32", "%rt0");
                emit_store_u32_or_f32(f, loc_off, in->src0, 4,  has_local, loc_in_regs, "u32", "%rt1");
                emit_store_u32_or_f32(f, loc_off, in->src0, 8,  has_local, loc_in_regs, "u32", "%rt2");
                emit_store_u32_or_f32(f, loc_off, in->src0, 12, has_local, loc_in_regs, "u32", "%rt3");
                break;
            }
            case P0_GPU_V4_ST: {
                const char *sp = (in->aux == 1) ? ".shared" : ".global";
                emit_load_u32_or_f32(f, loc_off, in->src1, 0,  has_local, loc_in_regs, "u32", "%rt0");
                emit_load_u32_or_f32(f, loc_off, in->src1, 4,  has_local, loc_in_regs, "u32", "%rt1");
                emit_load_u32_or_f32(f, loc_off, in->src1, 8,  has_local, loc_in_regs, "u32", "%rt2");
                emit_load_u32_or_f32(f, loc_off, in->src1, 12, has_local, loc_in_regs, "u32", "%rt3");
                fprintf(f, "    st%s.v4.u32 [%%v%d], {%%rt0, %%rt1, %%rt2, %%rt3};\n", sp, in->src0);
                break;
            }

            case P0_GPU_CP_ASYNC:
                switch (in->aux) {
                    case 0: fprintf(f, "    cp.async.ca.shared.global [%%v%d], [%%v%d], 16;\n", in->src0, in->src1); break;
                    case 1: fprintf(f, "    cp.async.cg.shared.global [%%v%d], [%%v%d], 16;\n", in->src0, in->src1); break;
                    case 2:
                        fprintf(f, "    cvt.u32.u64 %%rt0, %%v%d;\n"
                                   "    cp.async.cg.shared.global [%%v%d], [%%v%d], 16, %%rt0;\n",
                                in->src2, in->src0, in->src1);
                        break;
                    case 3: fprintf(f, "    cp.async.ca.shared.global [%%v%d], [%%v%d], 4;\n", in->src0, in->src1); break;
                    case 4: fprintf(f, "    cp.async.commit_group;\n"); break;
                    case 5: fprintf(f, "    cp.async.wait_group %" PRId64 ";\n", in->imm); break;
                    case 6: fprintf(f, "    cp.async.wait_all;\n"); break;
                }
                break;

            case P0_GPU_SHFL: {
                const char *mode = (in->aux == 0) ? "bfly" : (in->aux == 1) ? "down" :
                                   (in->aux == 2) ? "up"   : "idx";
                int clamp = (in->aux == 2) ? 0 : 31;
                fprintf(f,
                        "    cvt.u32.u64 %%rt0, %%v%d; cvt.u32.u64 %%rt1, %%v%d;\n"
                        "    shfl.sync.%s.b32 %%rt2, %%rt0, %%rt1, %d, 0xffffffff;\n"
                        "    cvt.u64.u32 %%v%d, %%rt2;\n",
                        in->src0, in->src1, mode, clamp, in->dst);
                break;
            }
            case P0_GPU_BALLOT:
                if (in->aux == 0) {
                    fprintf(f,
                            "    cvt.u32.u64 %%rt0, %%v%d;\n"
                            "    setp.ne.u64 %%p0, %%v%d, 0;\n"
                            "    vote.sync.ballot.b32 %%rt1, %%p0, %%rt0;\n"
                            "    cvt.u64.u32 %%v%d, %%rt1;\n",
                            in->src0, in->src1, in->dst);
                } else {
                    const char *vop = (in->aux == 1) ? "all" : "any";
                    fprintf(f,
                            "    cvt.u32.u64 %%rt0, %%v%d;\n"
                            "    setp.ne.u64 %%p0, %%v%d, 0;\n"
                            "    vote.sync.%s.pred %%p1, %%p0, %%rt0;\n"
                            "    selp.u64 %%v%d, 1, 0, %%p1;\n",
                            in->src0, in->src1, vop, in->dst);
                }
                break;

            case P0_GPU_ATOMIC:
                if (in->aux == 0 || in->aux == 12) {
                    const char *sp = (in->aux == 12) ? "shared" : "global";
                    fprintf(f,
                            "    cvt.u32.u64 %%rt0, %%v%d; mov.b32 %%ft0, %%rt0;\n"
                            "    atom.%s.add.f32 %%ft1, [%%v%d], %%ft0;\n"
                            "    mov.b32 %%rt0, %%ft1; cvt.u64.u32 %%v%d, %%rt0;\n",
                            in->src1, sp, in->src0, in->dst);
                } else if (in->aux == 1 || in->aux == 3 || in->aux == 4 || in->aux == 5 ||
                           in->aux == 11 || in->aux == 13 || in->aux == 14 || in->aux == 15) {
                    bool is_sh = (in->aux >= 11);
                    const char *sp = is_sh ? "shared" : "global";
                    int k = is_sh ? (in->aux - 10) : in->aux;
                    const char *aop = (k == 1) ? "add.u32" :
                                      (k == 3) ? "min.u32" :
                                      (k == 4) ? "max.u32" : "exch.b32";
                    fprintf(f,
                            "    cvt.u32.u64 %%rt0, %%v%d;\n"
                            "    atom.%s.%s %%rt1, [%%v%d], %%rt0;\n"
                            "    cvt.u64.u32 %%v%d, %%rt1;\n",
                            in->src1, sp, aop, in->src0, in->dst);
                } else if (in->aux == 2 || in->aux == 16) {
                    const char *sp = (in->aux == 16) ? "shared" : "global";
                    fprintf(f,
                            "    cvt.u32.u64 %%rt0, %%v%d; cvt.u32.u64 %%rt1, %%v%d;\n"
                            "    atom.%s.cas.b32 %%rt2, [%%v%d], %%rt0, %%rt1;\n"
                            "    cvt.u64.u32 %%v%d, %%rt2;\n",
                            in->src1, in->src2, sp, in->src0, in->dst);
                } else if (in->aux >= 6 && in->aux <= 9) {
                    const char *aop = (in->aux == 6) ? "add.u64" :
                                      (in->aux == 7) ? "min.u64" :
                                      (in->aux == 8) ? "max.u64" : "exch.b64";
                    fprintf(f, "    atom.global.%s %%v%d, [%%v%d], %%v%d;\n",
                            aop, in->dst, in->src0, in->src1);
                } else {
                    fprintf(f, "    atom.global.cas.b64 %%v%d, [%%v%d], %%v%d, %%v%d;\n",
                            in->dst, in->src0, in->src1, in->src2);
                }
                break;

            case P0_GPU_LD_CACHE:
                if (in->aux == 1) {
                    fprintf(f, "    ld.global.nc.u64 %%v%d, [%%v%d];\n", in->dst, in->src0);
                } else {
                    const char *cop = (in->aux == 0) ? "nc" : (in->aux == 2) ? "ca" : "cs";
                    fprintf(f, "    ld.global.%s.u32 %%rt0, [%%v%d]; cvt.u64.u32 %%v%d, %%rt0;\n",
                            cop, in->src0, in->dst);
                }
                break;

            case P0_GPU_F64:
                if (in->aux <= 5) {
                    const char *op = (in->aux == 0) ? "add.f64" : (in->aux == 1) ? "sub.f64" :
                                     (in->aux == 2) ? "mul.f64" : (in->aux == 3) ? "div.rn.f64" :
                                     (in->aux == 4) ? "min.f64" : "max.f64";
                    fprintf(f,
                            "    mov.b64 %%dt0, %%v%d; mov.b64 %%dt1, %%v%d;\n"
                            "    %s %%dt2, %%dt0, %%dt1;\n"
                            "    mov.b64 %%v%d, %%dt2;\n",
                            in->src0, in->src1, op, in->dst);
                } else if (in->aux == 6) {
                    fprintf(f,
                            "    mov.b64 %%dt0, %%v%d; mov.b64 %%dt1, %%v%d; mov.b64 %%dt2, %%v%d;\n"
                            "    fma.rn.f64 %%dt3, %%dt0, %%dt1, %%dt2;\n"
                            "    mov.b64 %%v%d, %%dt3;\n",
                            in->src0, in->src1, in->src2, in->dst);
                } else if (in->aux >= 7 && in->aux <= 9) {
                    const char *op = (in->aux == 7) ? "sqrt.rn.f64" :
                                     (in->aux == 8) ? "abs.f64" : "neg.f64";
                    fprintf(f,
                            "    mov.b64 %%dt0, %%v%d; %s %%dt1, %%dt0; mov.b64 %%v%d, %%dt1;\n",
                            in->src0, op, in->dst);
                } else if (in->aux == 10) {
                    fprintf(f,
                            "    cvt.u32.u64 %%rt0, %%v%d; mov.b32 %%ft0, %%rt0;\n"
                            "    cvt.f64.f32 %%dt0, %%ft0; mov.b64 %%v%d, %%dt0;\n",
                            in->src0, in->dst);
                } else if (in->aux == 11) {
                    fprintf(f,
                            "    mov.b64 %%dt0, %%v%d; cvt.rn.f32.f64 %%ft0, %%dt0;\n"
                            "    mov.b32 %%rt0, %%ft0; cvt.u64.u32 %%v%d, %%rt0;\n",
                            in->src0, in->dst);
                } else if (in->aux == 12) {
                    fprintf(f, "    cvt.rn.f64.s64 %%dt0, %%v%d; mov.b64 %%v%d, %%dt0;\n",
                            in->src0, in->dst);
                } else {
                    fprintf(f, "    mov.b64 %%dt0, %%v%d; cvt.rzi.s64.f64 %%v%d, %%dt0;\n",
                            in->src0, in->dst);
                }
                break;

            case P0_GPU_FMA:
                fprintf(f,
                        "    cvt.u32.u64 %%rt0, %%v%d; mov.b32 %%ft0, %%rt0;\n"
                        "    cvt.u32.u64 %%rt1, %%v%d; mov.b32 %%ft1, %%rt1;\n"
                        "    cvt.u32.u64 %%rt2, %%v%d; mov.b32 %%ft2, %%rt2;\n"
                        "    fma.rn.f32 %%ft3, %%ft0, %%ft1, %%ft2;\n"
                        "    mov.b32 %%rt0, %%ft3; cvt.u64.u32 %%v%d, %%rt0;\n",
                        in->src0, in->src1, in->src2, in->dst);
                break;

            case P0_GPU_MATH: {
                const char *op = (in->aux == 0) ? "ex2.approx.ftz.f32" :
                                 (in->aux == 1) ? "lg2.approx.ftz.f32" :
                                 (in->aux == 2) ? "rcp.approx.ftz.f32" :
                                 (in->aux == 3) ? "rsqrt.approx.ftz.f32" :
                                 (in->aux == 4) ? "abs.f32" :
                                 (in->aux == 5) ? "sin.approx.ftz.f32" : "cos.approx.ftz.f32";
                fprintf(f,
                        "    cvt.u32.u64 %%rt0, %%v%d; mov.b32 %%ft0, %%rt0;\n"
                        "    %s %%ft1, %%ft0;\n"
                        "    mov.b32 %%rt0, %%ft1; cvt.u64.u32 %%v%d, %%rt0;\n",
                        in->src0, op, in->dst);
                break;
            }

            case P0_GPU_CVT:
                switch (in->aux) {
                    case 0: /* f32 -> bf16 (low 16b) */
                        fprintf(f,
                                "    cvt.u32.u64 %%rt0, %%v%d; mov.b32 %%ft0, %%rt0;\n"
                                "    cvt.rn.bf16.f32 %%ht0, %%ft0;\n"
                                "    cvt.u64.u16 %%v%d, %%ht0;\n",
                                in->src0, in->dst);
                        break;
                    case 1: /* bf16 -> f32 */
                        fprintf(f,
                                "    cvt.u32.u64 %%rt0, %%v%d; shl.b32 %%rt0, %%rt0, 16;\n"
                                "    cvt.u64.u32 %%v%d, %%rt0;\n",
                                in->src0, in->dst);
                        break;
                    case 2: /* (a: f32, b: f32) -> bf16x2 (b in high 16b, a in low 16b) */
                        fprintf(f,
                                "    cvt.u32.u64 %%rt0, %%v%d; mov.b32 %%ft0, %%rt0;\n"
                                "    cvt.u32.u64 %%rt1, %%v%d; mov.b32 %%ft1, %%rt1;\n"
                                "    cvt.rn.bf16x2.f32 %%rt2, %%ft1, %%ft0;\n"
                                "    cvt.u64.u32 %%v%d, %%rt2;\n",
                                in->src0, in->src1, in->dst);
                        break;
                    case 3: /* (a: f32, b: f32) -> fp8 e4m3x2 (b in high 8b, a in low 8b) */
                        fprintf(f,
                                "    cvt.u32.u64 %%rt0, %%v%d; mov.b32 %%ft0, %%rt0;\n"
                                "    cvt.u32.u64 %%rt1, %%v%d; mov.b32 %%ft1, %%rt1;\n"
                                "    cvt.rn.satfinite.e4m3x2.f32 %%ht0, %%ft1, %%ft0;\n"
                                "    cvt.u64.u16 %%v%d, %%ht0;\n",
                                in->src0, in->src1, in->dst);
                        break;
                    case 4: /* f32 -> f16 */
                        fprintf(f,
                                "    cvt.u32.u64 %%rt0, %%v%d; mov.b32 %%ft0, %%rt0;\n"
                                "    cvt.rn.f16.f32 %%ht0, %%ft0;\n"
                                "    cvt.u64.u16 %%v%d, %%ht0;\n",
                                in->src0, in->dst);
                        break;
                    case 5: /* f16 -> f32 */
                        fprintf(f,
                                "    cvt.u16.u64 %%ht0, %%v%d;\n"
                                "    cvt.f32.f16 %%ft0, %%ht0;\n"
                                "    mov.b32 %%rt0, %%ft0; cvt.u64.u32 %%v%d, %%rt0;\n",
                                in->src0, in->dst);
                        break;
                    case 6: /* (a: f32, b: f32) -> f16x2 */
                        fprintf(f,
                                "    cvt.u32.u64 %%rt0, %%v%d; mov.b32 %%ft0, %%rt0;\n"
                                "    cvt.u32.u64 %%rt1, %%v%d; mov.b32 %%ft1, %%rt1;\n"
                                "    cvt.rn.f16x2.f32 %%rt2, %%ft1, %%ft0;\n"
                                "    cvt.u64.u32 %%v%d, %%rt2;\n",
                                in->src0, in->src1, in->dst);
                        break;
                }
                break;

            case P0_GPU_LDMATRIX: {
                int nregs = (in->aux < 2) ? 4 : 2;
                const char *mod = (in->aux == 0) ? "x4" :
                                  (in->aux == 1) ? "x4.trans" :
                                  (in->aux == 2) ? "x2" : "x2.trans";
                if (nregs == 4) {
                    fprintf(f, "    ldmatrix.sync.aligned.m8n8.%s.shared.b16 {%%rt0, %%rt1, %%rt2, %%rt3}, [%%v%d];\n",
                            mod, in->src1);
                    emit_store_u32_or_f32(f, loc_off, in->src0, 0,  has_local, loc_in_regs, "u32", "%rt0");
                    emit_store_u32_or_f32(f, loc_off, in->src0, 4,  has_local, loc_in_regs, "u32", "%rt1");
                    emit_store_u32_or_f32(f, loc_off, in->src0, 8,  has_local, loc_in_regs, "u32", "%rt2");
                    emit_store_u32_or_f32(f, loc_off, in->src0, 12, has_local, loc_in_regs, "u32", "%rt3");
                } else {
                    fprintf(f, "    ldmatrix.sync.aligned.m8n8.%s.shared.b16 {%%rt0, %%rt1}, [%%v%d];\n",
                            mod, in->src1);
                    emit_store_u32_or_f32(f, loc_off, in->src0, 0, has_local, loc_in_regs, "u32", "%rt0");
                    emit_store_u32_or_f32(f, loc_off, in->src0, 4, has_local, loc_in_regs, "u32", "%rt1");
                }
                break;
            }

            case P0_GPU_MMA: {
                int32_t d_ptr = in->call_args[0];
                int32_t a_ptr = in->call_args[1];
                int32_t b_ptr = in->call_args[2];
                int32_t c_ptr = in->call_args[3];
                const char *mma_op = (in->aux == 0)
                    ? "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32"
                    : (in->aux == 1)
                    ? "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32"
                    : "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32";
                emit_load_u32_or_f32(f, loc_off, a_ptr, 0,  has_local, loc_in_regs, "u32", "%rt0");
                emit_load_u32_or_f32(f, loc_off, a_ptr, 4,  has_local, loc_in_regs, "u32", "%rt1");
                emit_load_u32_or_f32(f, loc_off, a_ptr, 8,  has_local, loc_in_regs, "u32", "%rt2");
                emit_load_u32_or_f32(f, loc_off, a_ptr, 12, has_local, loc_in_regs, "u32", "%rt3");
                emit_load_u32_or_f32(f, loc_off, b_ptr, 0,  has_local, loc_in_regs, "u32", "%rt4");
                emit_load_u32_or_f32(f, loc_off, b_ptr, 4,  has_local, loc_in_regs, "u32", "%rt5");
                emit_load_u32_or_f32(f, loc_off, c_ptr, 0,  has_local, loc_in_regs, "f32", "%mc0");
                emit_load_u32_or_f32(f, loc_off, c_ptr, 4,  has_local, loc_in_regs, "f32", "%mc1");
                emit_load_u32_or_f32(f, loc_off, c_ptr, 8,  has_local, loc_in_regs, "f32", "%mc2");
                emit_load_u32_or_f32(f, loc_off, c_ptr, 12, has_local, loc_in_regs, "f32", "%mc3");
                fprintf(f,
                        "    %s {%%md0, %%md1, %%md2, %%md3}, {%%rt0, %%rt1, %%rt2, %%rt3}, "
                        "{%%rt4, %%rt5}, {%%mc0, %%mc1, %%mc2, %%mc3};\n",
                        mma_op);
                emit_store_u32_or_f32(f, loc_off, d_ptr, 0,  has_local, loc_in_regs, "f32", "%md0");
                emit_store_u32_or_f32(f, loc_off, d_ptr, 4,  has_local, loc_in_regs, "f32", "%md1");
                emit_store_u32_or_f32(f, loc_off, d_ptr, 8,  has_local, loc_in_regs, "f32", "%md2");
                emit_store_u32_or_f32(f, loc_off, d_ptr, 12, has_local, loc_in_regs, "f32", "%md3");
                break;
            }

            default:
                fprintf(stderr, "error: @gpu fn '%s': unsupported IR op %d in PTX backend\n",
                        fn->name, (int)in->op);
                ok = false;
                break;
        }
    }

    fprintf(f, "    ret;\n}\n");
    fclose(f);
    free(def_cnt);
    free(loc_off);
    if (!ok) {
        free(*out_buf);
        *out_buf = NULL;
        *out_len = 0;
    }
    return ok;
}
