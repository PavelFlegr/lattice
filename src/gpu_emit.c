#define _GNU_SOURCE
#include "lattice.h"

#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/*
 * Direct Zero-Dependency GPU Codegen Backend
 *
 * Emits:
 *   1. Spec-valid SPIR-V 1.0 binary (`.spv`) for Vulkan / SDL3_gpu / WebGPU:
 *        - Compute Shaders  (`target = spirv_compute`)
 *        - Vertex Shaders   (`target = spirv_vertex`)
 *        - Fragment Shaders (`target = spirv_fragment`)
 *   2. NVIDIA CUDA PTX 7.0 (`.ptx`) for Compute Kernels (`target = ptx`)
 *   3. Built-in SPIR-V binary validator & disassembler (`lattice spirv-dis`)
 *
 * Zero glslang, zero shaderc, zero nvcc, zero LLVM.
 */

static double gpu_now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

/* ============================================================================
 * SPIR-V Binary Emitter Helpers
 * ============================================================================ */
#define SPV_MAGIC       0x07230203u
#define SPV_VERSION_1_0 0x00010000u
#define SPV_GEN_LATTICE 0x4C415430u

/* Opcodes */
enum {
    SPV_OP_EXTENSION         = 10,
    SPV_OP_EXT_INST_IMPORT   = 11,
    SPV_OP_EXT_INST          = 12,
    SPV_OP_MEMORY_MODEL      = 14,
    SPV_OP_ENTRY_POINT       = 15,
    SPV_OP_EXECUTION_MODE    = 16,
    SPV_OP_CAPABILITY        = 17,
    SPV_OP_TYPE_VOID         = 19,
    SPV_OP_TYPE_BOOL         = 20,
    SPV_OP_TYPE_INT          = 21,
    SPV_OP_TYPE_FLOAT        = 22,
    SPV_OP_TYPE_VECTOR       = 23,
    SPV_OP_TYPE_RUNTIME_ARR  = 29,
    SPV_OP_TYPE_STRUCT       = 30,
    SPV_OP_TYPE_POINTER      = 32,
    SPV_OP_TYPE_FUNCTION     = 33,
    SPV_OP_CONSTANT          = 43,
    SPV_OP_FUNCTION          = 54,
    SPV_OP_FUNCTION_END      = 56,
    SPV_OP_VARIABLE          = 59,
    SPV_OP_LOAD              = 61,
    SPV_OP_STORE             = 62,
    SPV_OP_ACCESS_CHAIN      = 65,
    SPV_OP_DECORATE          = 71,
    SPV_OP_MEMBER_DECORATE   = 72,
    SPV_OP_COMPOSITE_CONSTR  = 80,
    SPV_OP_COMPOSITE_EXTRACT = 81,
    SPV_OP_CONVERT_F_TO_U    = 109,
    SPV_OP_CONVERT_F_TO_S    = 110,
    SPV_OP_CONVERT_S_TO_F    = 111,
    SPV_OP_CONVERT_U_TO_F    = 112,
    SPV_OP_UCONVERT          = 113,
    SPV_OP_SCONVERT          = 114,
    SPV_OP_FNEGATE           = 127,
    SPV_OP_IADD              = 128,
    SPV_OP_FADD              = 129,
    SPV_OP_FSUB              = 131,
    SPV_OP_IMUL              = 132,
    SPV_OP_FMUL              = 133,
    SPV_OP_FDIV              = 136,
    SPV_OP_IS_NAN            = 156,
    SPV_OP_LOGICAL_OR        = 166,
    SPV_OP_LOGICAL_AND       = 167,
    SPV_OP_SELECT            = 169,
    SPV_OP_ULESS_THAN        = 176,
    SPV_OP_FORD_LT           = 184,
    SPV_OP_FORD_GT           = 186,
    SPV_OP_FORD_LE           = 188,
    SPV_OP_FORD_GE           = 190,
    SPV_OP_SELECTION_MERGE   = 247,
    SPV_OP_LABEL             = 248,
    SPV_OP_BRANCH            = 249,
    SPV_OP_BRANCH_COND       = 250,
    SPV_OP_RETURN            = 253,
};

/* GLSL.std.450 extended opcodes */
enum {
    GLSL_ROUND_EVEN = 2,
    GLSL_FABS = 4,
    GLSL_SQRT = 31,
    GLSL_FMIN = 37,
    GLSL_FMAX = 40,
    GLSL_FCLAMP = 43,
    GLSL_FMA  = 50,
};

/* Storage classes */
enum {
    SPV_SC_INPUT        = 1,
    SPV_SC_UNIFORM      = 2,
    SPV_SC_OUTPUT       = 3,
    SPV_SC_PUSH_CONST   = 9,
    SPV_SC_STORAGE_BUF  = 12, /* SPV_KHR_storage_buffer_storage_class (core in SPIR-V 1.3) */
};

/* Capabilities */
enum {
    SPV_CAP_SHADER             = 1,
    SPV_CAP_STORAGE_BUF_16BIT  = 4433, /* SPV_KHR_16bit_storage */
    SPV_CAP_STORAGE_BUF_8BIT   = 4448, /* SPV_KHR_8bit_storage */
};

/* Decorations */
enum {
    SPV_DEC_BLOCK          = 2,
    SPV_DEC_BUFFER_BLOCK   = 3,
    SPV_DEC_ARRAY_STRIDE   = 6,
    SPV_DEC_BUILTIN        = 11,
    SPV_DEC_FLAT           = 14,
    SPV_DEC_RESTRICT       = 19,
    SPV_DEC_NON_WRITABLE   = 24,
    SPV_DEC_NON_READABLE   = 25,
    SPV_DEC_LOCATION       = 30,
    SPV_DEC_BINDING        = 33,
    SPV_DEC_DESCRIPTOR_SET = 34,
    SPV_DEC_OFFSET         = 35,
    SPV_DEC_NO_CONTRACTION = 42,
};

typedef struct {
    uint32_t *words;
    size_t len;
    size_t cap;
} SpvBuf;

static void spv_push(SpvBuf *b, uint32_t w) {
    if (b->len >= b->cap) {
        b->cap = b->cap ? b->cap * 2 : 256;
        b->words = (uint32_t *)realloc(b->words, b->cap * sizeof(uint32_t));
    }
    b->words[b->len++] = w;
}

static void spv_op(SpvBuf *b, uint32_t op, uint32_t wc) {
    spv_push(b, (wc << 16) | (op & 0xFFFFu));
}

static uint32_t spv_str_words(const char *s) {
    return (uint32_t)((strlen(s) + 4) / 4);
}

static void spv_push_str(SpvBuf *b, const char *s) {
    size_t len = strlen(s);
    size_t nwords = (len + 4) / 4;
    for (size_t w = 0; w < nwords; w++) {
        uint32_t v = 0;
        for (size_t i = 0; i < 4; i++) {
            size_t idx = w * 4 + i;
            if (idx < len) v |= ((uint32_t)(uint8_t)s[idx]) << (i * 8);
        }
        spv_push(b, v);
    }
}

static void spv_decorate(SpvBuf *b, uint32_t id, uint32_t dec, bool has_arg, uint32_t arg) {
    spv_op(b, SPV_OP_DECORATE, has_arg ? 4 : 3);
    spv_push(b, id);
    spv_push(b, dec);
    if (has_arg) spv_push(b, arg);
}

static void spv_member_decorate(SpvBuf *b, uint32_t st_id, uint32_t mem, uint32_t dec, uint32_t arg) {
    spv_op(b, SPV_OP_MEMBER_DECORATE, 5);
    spv_push(b, st_id);
    spv_push(b, mem);
    spv_push(b, dec);
    spv_push(b, arg);
}

typedef struct {
    uint32_t next_id;
    SpvBuf decos;
    SpvBuf types;
    SpvBuf body;

    uint32_t glsl_ext;
    uint32_t t_void, t_bool, t_u32, t_f32, t_uvec3, t_vec4, t_fn;
    uint32_t t_ptr_in_f32, t_ptr_out_f32, t_ptr_out_vec4, t_ptr_in_uvec3;
    uint32_t t_ptr_unif_f32, t_ptr_pc_f32, t_ptr_pc_u32;
    uint32_t c_u32_0, c_f32_0, c_f32_1;
    uint32_t t_s32;  /* declared on first use (ROUND_SAT) */

    /* Non-f32 table fields (declared on first use): 8/16-bit storage element types, and per
     * field type the SSBO pointer + element pointer types. needs_8bit / needs_16bit pull in
     * the StorageBuffer8BitAccess / StorageBuffer16BitAccess capabilities. */
    uint32_t t_u8, t_u16, t_s16;
    uint32_t t_ptr_ssbo_ty[5], t_ptr_elem_ty[5];
    uint32_t t_ptr_in_int[2], t_ptr_out_int[2];  /* [0] = u32, [1] = s32 */
    bool needs_8bit, needs_16bit;

    /* `fma = off`: decorate float arithmetic NoContraction so drivers can't fuse mul+add */
    bool no_contraction;

    /* Cache for float constants */
    float fconsts[256];
    uint32_t fconst_ids[256];
    int fconst_count;
} SpvGen;

static uint32_t spv_id(SpvGen *g) { return g->next_id++; }

static uint32_t spv_get_fconst(SpvGen *g, float v) {
    uint32_t bits;
    memcpy(&bits, &v, 4);
    for (int i = 0; i < g->fconst_count; i++) {
        uint32_t b2;
        memcpy(&b2, &g->fconsts[i], 4);
        if (b2 == bits) return g->fconst_ids[i];
    }
    uint32_t id = spv_id(g);
    spv_op(&g->types, SPV_OP_CONSTANT, 4);
    spv_push(&g->types, g->t_f32);
    spv_push(&g->types, id);
    spv_push(&g->types, bits);
    if (g->fconst_count < 256) {
        g->fconsts[g->fconst_count] = v;
        g->fconst_ids[g->fconst_count] = id;
        g->fconst_count++;
    }
    return id;
}

static uint32_t spv_get_uconst(SpvGen *g, uint32_t v) {
    uint32_t id = spv_id(g);
    spv_op(&g->types, SPV_OP_CONSTANT, 4);
    spv_push(&g->types, g->t_u32);
    spv_push(&g->types, id);
    spv_push(&g->types, v);
    return id;
}

static uint32_t spv_emit_u32_binop(SpvGen *g, uint32_t op, uint32_t a, uint32_t b) {
    uint32_t id = spv_id(g);
    spv_op(&g->body, op, 5); spv_push(&g->body, g->t_u32); spv_push(&g->body, id); spv_push(&g->body, a); spv_push(&g->body, b);
    return id;
}

static uint32_t spv_emit_uvec3_component(SpvGen *g, uint32_t var, uint32_t comp) {
    uint32_t vec = spv_id(g);
    spv_op(&g->body, SPV_OP_LOAD, 4); spv_push(&g->body, g->t_uvec3); spv_push(&g->body, vec); spv_push(&g->body, var);
    uint32_t id = spv_id(g);
    spv_op(&g->body, SPV_OP_COMPOSITE_EXTRACT, 5); spv_push(&g->body, g->t_u32); spv_push(&g->body, id); spv_push(&g->body, vec); spv_push(&g->body, comp);
    return id;
}

/*
 * Flat element index of a compute invocation: gid.y * (num_workgroups.x * wg_size) + gid.x.
 * One dispatch dimension is capped at 65535 workgroups, so large counts dispatch a 2D grid;
 * a 1D dispatch has gid.y == 0 and reduces to gid.x.
 */
static uint32_t spv_emit_flat_index(SpvGen *g, uint32_t gid_var, uint32_t nwg_var, uint32_t wg_size) {
    uint32_t gid_x = spv_emit_uvec3_component(g, gid_var, 0);
    uint32_t gid_y = spv_emit_uvec3_component(g, gid_var, 1);
    uint32_t groups_x = spv_emit_uvec3_component(g, nwg_var, 0);
    uint32_t row_pitch = spv_emit_u32_binop(g, SPV_OP_IMUL, groups_x, spv_get_uconst(g, wg_size));
    uint32_t row_start = spv_emit_u32_binop(g, SPV_OP_IMUL, gid_y, row_pitch);
    return spv_emit_u32_binop(g, SPV_OP_IADD, row_start, gid_x);
}

/* ---- Non-f32 (u8/u16/i16/i32) table fields --------------------------------------------- */

static uint32_t spv_int_type(SpvGen *g, uint32_t *slot, uint32_t width, uint32_t is_signed) {
    if (!*slot) {
        *slot = spv_id(g);
        spv_op(&g->types, SPV_OP_TYPE_INT, 4); spv_push(&g->types, *slot);
        spv_push(&g->types, width); spv_push(&g->types, is_signed);
    }
    return *slot;
}

static uint32_t spv_s32_type(SpvGen *g) { return spv_int_type(g, &g->t_s32, 32, 1); }

static bool field_type_unsigned(LatScalarType t) { return t == LAT_TYPE_U8 || t == LAT_TYPE_U16; }

/* Element type of a field's storage buffer */
static uint32_t spv_field_elem_type(SpvGen *g, LatScalarType t) {
    switch (t) {
        case LAT_TYPE_U8:  g->needs_8bit = true;  return spv_int_type(g, &g->t_u8, 8, 0);
        case LAT_TYPE_U16: g->needs_16bit = true; return spv_int_type(g, &g->t_u16, 16, 0);
        case LAT_TYPE_I16: g->needs_16bit = true; return spv_int_type(g, &g->t_s16, 16, 1);
        case LAT_TYPE_I32: return spv_s32_type(g);
        case LAT_TYPE_F32: break;
    }
    return g->t_f32;
}

/* 32-bit integer type carrying a non-f32 field through registers and stage interfaces */
static uint32_t spv_field_int_type(SpvGen *g, LatScalarType t) {
    return field_type_unsigned(t) ? g->t_u32 : spv_s32_type(g);
}

static uint32_t spv_ptr_type(SpvGen *g, uint32_t *slot, uint32_t sc, uint32_t pointee) {
    if (!*slot) {
        *slot = spv_id(g);
        spv_op(&g->types, SPV_OP_TYPE_POINTER, 4); spv_push(&g->types, *slot);
        spv_push(&g->types, sc); spv_push(&g->types, pointee);
    }
    return *slot;
}

/*
 * SSBO for a non-f32 field: i32 uses the same Uniform + BufferBlock form as f32; 8/16-bit
 * elements need the StorageBuffer storage class (+ Block), which is what
 * StorageBuffer8BitAccess / StorageBuffer16BitAccess cover. Elements are tightly packed
 * (ArrayStride = element size), i.e. the CPU column layout.
 */
static void spv_nonf32_ssbo_types(SpvGen *g, LatScalarType t, uint32_t *ptr_ssbo, uint32_t *ptr_elem) {
    if (!g->t_ptr_ssbo_ty[t]) {
        uint32_t elem = spv_field_elem_type(g, t);
        bool sb = (t != LAT_TYPE_I32);
        uint32_t esz = (t == LAT_TYPE_U8) ? 1 : (t == LAT_TYPE_I32) ? 4 : 2;
        uint32_t rarr = spv_id(g);
        spv_op(&g->types, SPV_OP_TYPE_RUNTIME_ARR, 3); spv_push(&g->types, rarr); spv_push(&g->types, elem);
        spv_decorate(&g->decos, rarr, SPV_DEC_ARRAY_STRIDE, true, esz);
        uint32_t st = spv_id(g);
        spv_op(&g->types, SPV_OP_TYPE_STRUCT, 3); spv_push(&g->types, st); spv_push(&g->types, rarr);
        spv_decorate(&g->decos, st, sb ? SPV_DEC_BLOCK : SPV_DEC_BUFFER_BLOCK, false, 0);
        spv_member_decorate(&g->decos, st, 0, SPV_DEC_OFFSET, 0);
        uint32_t sc = sb ? SPV_SC_STORAGE_BUF : SPV_SC_UNIFORM;
        spv_ptr_type(g, &g->t_ptr_ssbo_ty[t], sc, st);
        spv_ptr_type(g, &g->t_ptr_elem_ty[t], sc, elem);
    }
    *ptr_ssbo = g->t_ptr_ssbo_ty[t];
    *ptr_elem = g->t_ptr_elem_ty[t];
}

static uint32_t spv_emit_unop(SpvGen *g, uint32_t opcode, uint32_t type, uint32_t a) {
    uint32_t res = spv_id(g);
    spv_op(&g->body, opcode, 4);
    spv_push(&g->body, type); spv_push(&g->body, res); spv_push(&g->body, a);
    return res;
}

/* Widen a loaded field value (storage element, or 32-bit stage input) to f32 */
static uint32_t spv_emit_widen(SpvGen *g, LatScalarType t, uint32_t raw, bool raw_is_32bit) {
    bool u = field_type_unsigned(t);
    if (!raw_is_32bit && (t == LAT_TYPE_U8 || t == LAT_TYPE_U16 || t == LAT_TYPE_I16)) {
        raw = spv_emit_unop(g, u ? SPV_OP_UCONVERT : SPV_OP_SCONVERT, spv_field_int_type(g, t), raw);
    }
    return spv_emit_unop(g, u ? SPV_OP_CONVERT_U_TO_F : SPV_OP_CONVERT_S_TO_F, g->t_f32, raw);
}

/*
 * The integer a store of f32 `v` to a field of type t writes (round_saturate_to_field_type):
 * NaN -> 0 first (FClamp and the conversions are undefined on NaN), clamp to
 * lat_field_type_range in the float domain, RoundEven, convert. The result is u32 for u8/u16
 * and s32 for i16/i32. If the i32 upper bound rounds to 2^31 (not representable), values at
 * or above it are selected to INT32_MAX and the conversion only ever sees in-range inputs.
 */
static uint32_t spv_emit_store_conv(SpvGen *g, LatScalarType t, uint32_t v) {
    float lo, hi;
    lat_field_type_range(t, &lo, &hi);
    uint32_t c_lo = spv_get_fconst(g, lo), c_hi = spv_get_fconst(g, hi);
    uint32_t is_nan = spv_emit_unop(g, SPV_OP_IS_NAN, g->t_bool, v);
    uint32_t nn = spv_id(g), cl = spv_id(g), r = spv_id(g);
    spv_op(&g->body, SPV_OP_SELECT, 6);
    spv_push(&g->body, g->t_f32); spv_push(&g->body, nn);
    spv_push(&g->body, is_nan); spv_push(&g->body, g->c_f32_0); spv_push(&g->body, v);
    spv_op(&g->body, SPV_OP_EXT_INST, 8);
    spv_push(&g->body, g->t_f32); spv_push(&g->body, cl);
    spv_push(&g->body, g->glsl_ext); spv_push(&g->body, GLSL_FCLAMP);
    spv_push(&g->body, nn); spv_push(&g->body, c_lo); spv_push(&g->body, c_hi);
    spv_op(&g->body, SPV_OP_EXT_INST, 6);
    spv_push(&g->body, g->t_f32); spv_push(&g->body, r);
    spv_push(&g->body, g->glsl_ext); spv_push(&g->body, GLSL_ROUND_EVEN);
    spv_push(&g->body, cl);
    if (field_type_unsigned(t)) return spv_emit_unop(g, SPV_OP_CONVERT_F_TO_U, g->t_u32, r);
    uint32_t s32 = spv_s32_type(g);
    if (hi < 2147483648.0f) return spv_emit_unop(g, SPV_OP_CONVERT_F_TO_S, s32, r);
    uint32_t c_safe = spv_get_fconst(g, 2147483520.0f), c_2p31 = spv_get_fconst(g, 2147483648.0f);
    uint32_t c_imax = spv_id(g);
    spv_op(&g->types, SPV_OP_CONSTANT, 4);
    spv_push(&g->types, s32); spv_push(&g->types, c_imax); spv_push(&g->types, 0x7FFFFFFFu);
    uint32_t safe = spv_id(g), big = spv_id(g);
    spv_op(&g->body, SPV_OP_EXT_INST, 7);
    spv_push(&g->body, g->t_f32); spv_push(&g->body, safe);
    spv_push(&g->body, g->glsl_ext); spv_push(&g->body, GLSL_FMIN);
    spv_push(&g->body, r); spv_push(&g->body, c_safe);
    uint32_t conv = spv_emit_unop(g, SPV_OP_CONVERT_F_TO_S, s32, safe);
    spv_op(&g->body, SPV_OP_FORD_GE, 5);
    spv_push(&g->body, g->t_bool); spv_push(&g->body, big); spv_push(&g->body, r); spv_push(&g->body, c_2p31);
    uint32_t out = spv_id(g);
    spv_op(&g->body, SPV_OP_SELECT, 6);
    spv_push(&g->body, s32); spv_push(&g->body, out);
    spv_push(&g->body, big); spv_push(&g->body, c_imax); spv_push(&g->body, conv);
    return out;
}

static uint32_t spv_emit_float_binop(SpvGen *g, uint32_t opcode, uint32_t res,
                                     const LatInst *ins, const uint32_t *val_id) {
    spv_op(&g->body, opcode, 5);
    spv_push(&g->body, g->t_f32); spv_push(&g->body, res);
    spv_push(&g->body, val_id[ins->arg0]); spv_push(&g->body, val_id[ins->arg1]);
    if (g->no_contraction) spv_decorate(&g->decos, res, SPV_DEC_NO_CONTRACTION, false, 0);
    return res;
}

/* Emit pure SSA arithmetic/comparison instruction in SPIR-V */
static uint32_t spv_emit_ssa_op(SpvGen *g, const LatInst *ins, const uint32_t *val_id) {
    uint32_t res = spv_id(g);
    switch (ins->op) {
        case LAT_OP_CONST_F32:
            return spv_get_fconst(g, ins->imm_f32);
        case LAT_OP_ADD: return spv_emit_float_binop(g, SPV_OP_FADD, res, ins, val_id);
        case LAT_OP_SUB: return spv_emit_float_binop(g, SPV_OP_FSUB, res, ins, val_id);
        case LAT_OP_MUL: return spv_emit_float_binop(g, SPV_OP_FMUL, res, ins, val_id);
        case LAT_OP_DIV: return spv_emit_float_binop(g, SPV_OP_FDIV, res, ins, val_id);
        case LAT_OP_NEG:
            spv_op(&g->body, SPV_OP_FNEGATE, 4);
            spv_push(&g->body, g->t_f32); spv_push(&g->body, res);
            spv_push(&g->body, val_id[ins->arg0]);
            return res;
        case LAT_OP_ABS:
            spv_op(&g->body, SPV_OP_EXT_INST, 6);
            spv_push(&g->body, g->t_f32); spv_push(&g->body, res);
            spv_push(&g->body, g->glsl_ext); spv_push(&g->body, GLSL_FABS);
            spv_push(&g->body, val_id[ins->arg0]);
            return res;
        case LAT_OP_SQRT:
            spv_op(&g->body, SPV_OP_EXT_INST, 6);
            spv_push(&g->body, g->t_f32); spv_push(&g->body, res);
            spv_push(&g->body, g->glsl_ext); spv_push(&g->body, GLSL_SQRT);
            spv_push(&g->body, val_id[ins->arg0]);
            return res;
        case LAT_OP_MIN:
            spv_op(&g->body, SPV_OP_EXT_INST, 7);
            spv_push(&g->body, g->t_f32); spv_push(&g->body, res);
            spv_push(&g->body, g->glsl_ext); spv_push(&g->body, GLSL_FMIN);
            spv_push(&g->body, val_id[ins->arg0]); spv_push(&g->body, val_id[ins->arg1]);
            return res;
        case LAT_OP_MAX:
            spv_op(&g->body, SPV_OP_EXT_INST, 7);
            spv_push(&g->body, g->t_f32); spv_push(&g->body, res);
            spv_push(&g->body, g->glsl_ext); spv_push(&g->body, GLSL_FMAX);
            spv_push(&g->body, val_id[ins->arg0]); spv_push(&g->body, val_id[ins->arg1]);
            return res;
        case LAT_OP_FMA:
            spv_op(&g->body, SPV_OP_EXT_INST, 8);
            spv_push(&g->body, g->t_f32); spv_push(&g->body, res);
            spv_push(&g->body, g->glsl_ext); spv_push(&g->body, GLSL_FMA);
            spv_push(&g->body, val_id[ins->arg0]); spv_push(&g->body, val_id[ins->arg1]);
            spv_push(&g->body, val_id[ins->arg2]);
            return res;
        case LAT_OP_ROUND_SAT: {
            /* What a store + reload of the integer field yields (see round_saturate_to_field_type):
             * NaN -> 0 first (FClamp and the int conversion are undefined on NaN), clamp to the
             * field range, RoundEven, then through i32 so the result is +0 like the CPU path.
             * For i32 the range top 2^31 (INT32_MAX's reload) overflows ConvertFToS, so the
             * conversion clamps one ulp lower and a final select restores 2^31 for x >= 2^31. */
            LatScalarType ft = (LatScalarType)ins->arg1;
            if (ft == LAT_TYPE_F32) return val_id[ins->arg0];
            float lo, hi;
            lat_field_type_range(ft, &lo, &hi);
            bool top_overflows = (ft == LAT_TYPE_I32);
            float cvt_hi = top_overflows ? nextafterf(hi, 0.0f) : hi;
            uint32_t c_lo = spv_get_fconst(g, lo), c_hi = spv_get_fconst(g, hi);
            uint32_t c_cvt_hi = spv_get_fconst(g, cvt_hi);
            if (!g->t_s32) {
                g->t_s32 = spv_id(g);
                spv_op(&g->types, SPV_OP_TYPE_INT, 4); spv_push(&g->types, g->t_s32);
                spv_push(&g->types, 32); spv_push(&g->types, 1);
            }
            uint32_t is_nan = res, no_nan = spv_id(g), clamped = spv_id(g), rounded = spv_id(g);
            uint32_t as_int = spv_id(g), out = spv_id(g);
            spv_op(&g->body, SPV_OP_IS_NAN, 4);
            spv_push(&g->body, g->t_bool); spv_push(&g->body, is_nan); spv_push(&g->body, val_id[ins->arg0]);
            spv_op(&g->body, SPV_OP_SELECT, 6);
            spv_push(&g->body, g->t_f32); spv_push(&g->body, no_nan);
            spv_push(&g->body, is_nan); spv_push(&g->body, g->c_f32_0); spv_push(&g->body, val_id[ins->arg0]);
            spv_op(&g->body, SPV_OP_EXT_INST, 8);
            spv_push(&g->body, g->t_f32); spv_push(&g->body, clamped);
            spv_push(&g->body, g->glsl_ext); spv_push(&g->body, GLSL_FCLAMP);
            spv_push(&g->body, no_nan); spv_push(&g->body, c_lo); spv_push(&g->body, c_cvt_hi);
            spv_op(&g->body, SPV_OP_EXT_INST, 6);
            spv_push(&g->body, g->t_f32); spv_push(&g->body, rounded);
            spv_push(&g->body, g->glsl_ext); spv_push(&g->body, GLSL_ROUND_EVEN);
            spv_push(&g->body, clamped);
            spv_op(&g->body, SPV_OP_CONVERT_F_TO_S, 4);
            spv_push(&g->body, g->t_s32); spv_push(&g->body, as_int); spv_push(&g->body, rounded);
            spv_op(&g->body, SPV_OP_CONVERT_S_TO_F, 4);
            spv_push(&g->body, g->t_f32); spv_push(&g->body, out); spv_push(&g->body, as_int);
            if (!top_overflows) return out;
            uint32_t at_top = spv_id(g), sat = spv_id(g);
            spv_op(&g->body, SPV_OP_FORD_GE, 5);
            spv_push(&g->body, g->t_bool); spv_push(&g->body, at_top);
            spv_push(&g->body, no_nan); spv_push(&g->body, c_hi);
            spv_op(&g->body, SPV_OP_SELECT, 6);
            spv_push(&g->body, g->t_f32); spv_push(&g->body, sat);
            spv_push(&g->body, at_top); spv_push(&g->body, c_hi); spv_push(&g->body, out);
            return sat;
        }
        case LAT_OP_CMP: {
            uint32_t cop = SPV_OP_FORD_LT;
            if (ins->arg2 == LAT_CMP_LE) cop = SPV_OP_FORD_LE;
            else if (ins->arg2 == LAT_CMP_GT) cop = SPV_OP_FORD_GT;
            else if (ins->arg2 == LAT_CMP_GE) cop = SPV_OP_FORD_GE;
            spv_op(&g->body, cop, 5);
            spv_push(&g->body, g->t_bool); spv_push(&g->body, res);
            spv_push(&g->body, val_id[ins->arg0]); spv_push(&g->body, val_id[ins->arg1]);
            return res;
        }
        case LAT_OP_MASK_AND:
            spv_op(&g->body, SPV_OP_LOGICAL_AND, 5);
            spv_push(&g->body, g->t_bool); spv_push(&g->body, res);
            spv_push(&g->body, val_id[ins->arg0]); spv_push(&g->body, val_id[ins->arg1]);
            return res;
        case LAT_OP_MASK_OR:
            spv_op(&g->body, SPV_OP_LOGICAL_OR, 5);
            spv_push(&g->body, g->t_bool); spv_push(&g->body, res);
            spv_push(&g->body, val_id[ins->arg0]); spv_push(&g->body, val_id[ins->arg1]);
            return res;
        default:
            return 0;
    }
}

/*
 * Vertex/fragment stages map table fields 0..3 onto gl_Position / the Location-0
 * colour, and every written field >= 4 onto an extra scalar output. A fragment
 * shader's extra outputs are colour attachments 1..N, and every API we target
 * (Vulkan's guaranteed minimum, D3D12 SV_Target0-7, Metal color(0-7)) caps
 * attachments at 8.
 */
#define GPU_MAX_COLOR_TARGETS 8

static int gpu_count_extra_outputs(const LatModule *mod, const LatKernel *k) {
    int n = 0;
    for (int p = 0; p < k->param_count; p++) {
        if (k->params[p].kind != LAT_PARAM_TABLE) continue;
        const LatTable *tbl = &mod->tables[k->params[p].table_idx];
        for (int f = 4; f < tbl->field_count; f++) {
            if (k->writes_mask[p] & (1u << f)) n++;
        }
    }
    return n;
}

/* Shared vertex/fragment restrictions so SPIR-V and the text emitters accept the same kernels */
static bool gpu_check_graphics_stage(const LatModule *mod, const LatKernel *k, const LatLowered *low,
                                     bool is_fragment, const char *backend) {
    if (low->where_inst >= 0) {
        /* A skipped store would leave the stage outputs undefined, not unchanged */
        fprintf(stderr, "%s backend error: 'where' predicates are only supported in compute shaders\n", backend);
        return false;
    }
    if (is_fragment && 1 + gpu_count_extra_outputs(mod, k) > GPU_MAX_COLOR_TARGETS) {
        fprintf(stderr, "%s backend error: fragment kernel '%s' writes %d fields past index 3; "
                "at most %d extra colour outputs are supported\n",
                backend, k->name, gpu_count_extra_outputs(mod, k), GPU_MAX_COLOR_TARGETS - 1);
        return false;
    }
    return true;
}

bool lat_emit_spirv(const LatLowered *low, const char *out_path, size_t *out_bytes, double *out_us) {
    double t0 = gpu_now_us();
    const LatModule *mod = low->mod;
    const LatKernel *k = &mod->kernels[low->kernel_idx];
    const LatPlan *pl = &mod->plans[low->plan_idx];

    if (k->reduce_param_count > 0) {
        fprintf(stderr, "spirv backend error: reductions are not supported on SPIR-V target\n");
        return false;
    }
    if (k->is_2d) {
        fprintf(stderr, "spirv backend error: 2D stencil offsets are not supported on SPIR-V target\n");
        return false;
    }
    if (pl->target != LAT_TARGET_SPIRV_COMP &&
        !gpu_check_graphics_stage(mod, k, low, pl->target == LAT_TARGET_SPIRV_FRAG, "spirv")) {
        return false;
    }

    SpvGen g;
    memset(&g, 0, sizeof(g));
    g.next_id = 1;
    g.no_contraction = !pl->fma;

    g.glsl_ext = spv_id(&g);
    uint32_t fn_main = spv_id(&g);

    /* Core types */
    g.t_void = spv_id(&g);
    spv_op(&g.types, SPV_OP_TYPE_VOID, 2); spv_push(&g.types, g.t_void);
    g.t_bool = spv_id(&g);
    spv_op(&g.types, SPV_OP_TYPE_BOOL, 2); spv_push(&g.types, g.t_bool);
    g.t_u32 = spv_id(&g);
    spv_op(&g.types, SPV_OP_TYPE_INT, 4); spv_push(&g.types, g.t_u32); spv_push(&g.types, 32); spv_push(&g.types, 0);
    g.t_f32 = spv_id(&g);
    spv_op(&g.types, SPV_OP_TYPE_FLOAT, 3); spv_push(&g.types, g.t_f32); spv_push(&g.types, 32);
    g.t_uvec3 = spv_id(&g);
    spv_op(&g.types, SPV_OP_TYPE_VECTOR, 4); spv_push(&g.types, g.t_uvec3); spv_push(&g.types, g.t_u32); spv_push(&g.types, 3);
    g.t_vec4 = spv_id(&g);
    spv_op(&g.types, SPV_OP_TYPE_VECTOR, 4); spv_push(&g.types, g.t_vec4); spv_push(&g.types, g.t_f32); spv_push(&g.types, 4);
    g.t_fn = spv_id(&g);
    spv_op(&g.types, SPV_OP_TYPE_FUNCTION, 3); spv_push(&g.types, g.t_fn); spv_push(&g.types, g.t_void);

    g.c_u32_0 = spv_get_uconst(&g, 0);
    g.c_f32_0 = spv_get_fconst(&g, 0.0f);
    g.c_f32_1 = spv_get_fconst(&g, 1.0f);

    g.t_ptr_pc_f32 = spv_id(&g);
    spv_op(&g.types, SPV_OP_TYPE_POINTER, 4); spv_push(&g.types, g.t_ptr_pc_f32); spv_push(&g.types, SPV_SC_PUSH_CONST); spv_push(&g.types, g.t_f32);
    g.t_ptr_pc_u32 = spv_id(&g);
    spv_op(&g.types, SPV_OP_TYPE_POINTER, 4); spv_push(&g.types, g.t_ptr_pc_u32); spv_push(&g.types, SPV_SC_PUSH_CONST); spv_push(&g.types, g.t_u32);

    /* PushConstant block: [0]=count(u32) (for compute), followed by scalar f32 params */
    bool is_compute = (pl->target == LAT_TARGET_SPIRV_COMP);
    bool is_vertex  = (pl->target == LAT_TARGET_SPIRV_VERT);
    int pc_members = (is_compute ? 1 : 0) + k->scalar_param_count;
    uint32_t pc_var = 0;
    if (pc_members > 0) {
        uint32_t t_pc_st = spv_id(&g);
        spv_op(&g.types, SPV_OP_TYPE_STRUCT, (uint32_t)(2 + pc_members));
        spv_push(&g.types, t_pc_st);
        if (is_compute) spv_push(&g.types, g.t_u32);
        for (int s = 0; s < k->scalar_param_count; s++) spv_push(&g.types, g.t_f32);
        spv_decorate(&g.decos, t_pc_st, SPV_DEC_BLOCK, false, 0);
        for (int m = 0; m < pc_members; m++) {
            spv_member_decorate(&g.decos, t_pc_st, (uint32_t)m, SPV_DEC_OFFSET, (uint32_t)(m * 4));
        }
        uint32_t t_ptr_pc = spv_id(&g);
        spv_op(&g.types, SPV_OP_TYPE_POINTER, 4); spv_push(&g.types, t_ptr_pc); spv_push(&g.types, SPV_SC_PUSH_CONST); spv_push(&g.types, t_pc_st);
        pc_var = spv_id(&g);
        spv_op(&g.types, SPV_OP_VARIABLE, 4); spv_push(&g.types, t_ptr_pc); spv_push(&g.types, pc_var); spv_push(&g.types, SPV_SC_PUSH_CONST);
    }

    uint32_t iface_vars[128];
    int iface_count = 0;
    uint32_t field_vars[LAT_MAX_PARAMS][LAT_MAX_FIELDS];
    uint32_t field_out_vars[LAT_MAX_PARAMS][LAT_MAX_FIELDS];
    uint32_t field_elem_ptr[LAT_MAX_PARAMS][LAT_MAX_FIELDS]; /* compute: pointer-to-element type */
    LatScalarType field_ty[LAT_MAX_PARAMS][LAT_MAX_FIELDS];
    memset(field_vars, 0, sizeof(field_vars));
    memset(field_out_vars, 0, sizeof(field_out_vars));
    memset(field_elem_ptr, 0, sizeof(field_elem_ptr));
    memset(field_ty, 0, sizeof(field_ty));
    for (int p = 0; p < k->param_count; p++) {
        if (k->params[p].kind != LAT_PARAM_TABLE) continue;
        const LatTable *tbl = &mod->tables[k->params[p].table_idx];
        for (int f = 0; f < tbl->field_count; f++) field_ty[p][f] = tbl->fields[f].type;
    }
    uint32_t gl_gid_var = 0, gl_nwg_var = 0;
    uint32_t out_vec4_var = 0; /* gl_Position for vertex, Location 0 fragColor for fragment */

    if (is_compute) {
        /* gl_GlobalInvocationID */
        g.t_ptr_in_uvec3 = spv_id(&g);
        spv_op(&g.types, SPV_OP_TYPE_POINTER, 4); spv_push(&g.types, g.t_ptr_in_uvec3); spv_push(&g.types, SPV_SC_INPUT); spv_push(&g.types, g.t_uvec3);
        gl_gid_var = spv_id(&g);
        spv_op(&g.types, SPV_OP_VARIABLE, 4); spv_push(&g.types, g.t_ptr_in_uvec3); spv_push(&g.types, gl_gid_var); spv_push(&g.types, SPV_SC_INPUT);
        spv_decorate(&g.decos, gl_gid_var, SPV_DEC_BUILTIN, true, 28 /* GlobalInvocationId */);
        iface_vars[iface_count++] = gl_gid_var;
        /* gl_NumWorkGroups: the row pitch of a 2D dispatch (see the flat index in main) */
        gl_nwg_var = spv_id(&g);
        spv_op(&g.types, SPV_OP_VARIABLE, 4); spv_push(&g.types, g.t_ptr_in_uvec3); spv_push(&g.types, gl_nwg_var); spv_push(&g.types, SPV_SC_INPUT);
        spv_decorate(&g.decos, gl_nwg_var, SPV_DEC_BUILTIN, true, 24 /* NumWorkgroups */);
        iface_vars[iface_count++] = gl_nwg_var;

        /* Shared SSBO types: RuntimeArray<f32> inside BufferBlock struct */
        uint32_t t_rarr = spv_id(&g);
        spv_op(&g.types, SPV_OP_TYPE_RUNTIME_ARR, 3); spv_push(&g.types, t_rarr); spv_push(&g.types, g.t_f32);
        spv_decorate(&g.decos, t_rarr, SPV_DEC_ARRAY_STRIDE, true, 4);
        uint32_t t_ssbo = spv_id(&g);
        spv_op(&g.types, SPV_OP_TYPE_STRUCT, 3); spv_push(&g.types, t_ssbo); spv_push(&g.types, t_rarr);
        spv_decorate(&g.decos, t_ssbo, SPV_DEC_BUFFER_BLOCK, false, 0);
        spv_member_decorate(&g.decos, t_ssbo, 0, SPV_DEC_OFFSET, 0);
        uint32_t t_ptr_ssbo = spv_id(&g);
        spv_op(&g.types, SPV_OP_TYPE_POINTER, 4); spv_push(&g.types, t_ptr_ssbo); spv_push(&g.types, SPV_SC_UNIFORM); spv_push(&g.types, t_ssbo);
        g.t_ptr_unif_f32 = spv_id(&g);
        spv_op(&g.types, SPV_OP_TYPE_POINTER, 4); spv_push(&g.types, g.t_ptr_unif_f32); spv_push(&g.types, SPV_SC_UNIFORM); spv_push(&g.types, g.t_f32);

        uint32_t binding = 0;
        for (int p = 0; p < k->param_count; p++) {
            if (k->params[p].kind != LAT_PARAM_TABLE) continue;
            const LatTable *tbl = &mod->tables[k->params[p].table_idx];
            for (int f = 0; f < tbl->field_count; f++) {
                uint32_t bit = 1u << f;
                if (!((k->reads_mask[p] | k->writes_mask[p]) & bit)) continue;
                uint32_t ptr_ssbo = t_ptr_ssbo, sc = SPV_SC_UNIFORM;
                field_elem_ptr[p][f] = g.t_ptr_unif_f32;
                if (field_ty[p][f] != LAT_TYPE_F32) {
                    spv_nonf32_ssbo_types(&g, field_ty[p][f], &ptr_ssbo, &field_elem_ptr[p][f]);
                    if (field_ty[p][f] != LAT_TYPE_I32) sc = SPV_SC_STORAGE_BUF;
                }
                uint32_t v = spv_id(&g);
                spv_op(&g.types, SPV_OP_VARIABLE, 4); spv_push(&g.types, ptr_ssbo); spv_push(&g.types, v); spv_push(&g.types, sc);
                spv_decorate(&g.decos, v, SPV_DEC_DESCRIPTOR_SET, true, 0);
                spv_decorate(&g.decos, v, SPV_DEC_BINDING, true, binding++);
                if (!(k->writes_mask[p] & bit)) spv_decorate(&g.decos, v, SPV_DEC_NON_WRITABLE, false, 0);
                if (!(k->reads_mask[p]  & bit)) spv_decorate(&g.decos, v, SPV_DEC_NON_READABLE, false, 0);
                field_vars[p][f] = v;
            }
        }
    } else {
        /* Vertex or Fragment shader: Input/Output Location variables + vec4 Position/Color */
        g.t_ptr_in_f32 = spv_id(&g);
        spv_op(&g.types, SPV_OP_TYPE_POINTER, 4); spv_push(&g.types, g.t_ptr_in_f32); spv_push(&g.types, SPV_SC_INPUT); spv_push(&g.types, g.t_f32);
        g.t_ptr_out_f32 = spv_id(&g);
        spv_op(&g.types, SPV_OP_TYPE_POINTER, 4); spv_push(&g.types, g.t_ptr_out_f32); spv_push(&g.types, SPV_SC_OUTPUT); spv_push(&g.types, g.t_f32);
        g.t_ptr_out_vec4 = spv_id(&g);
        spv_op(&g.types, SPV_OP_TYPE_POINTER, 4); spv_push(&g.types, g.t_ptr_out_vec4); spv_push(&g.types, SPV_SC_OUTPUT); spv_push(&g.types, g.t_vec4);

        out_vec4_var = spv_id(&g);
        spv_op(&g.types, SPV_OP_VARIABLE, 4); spv_push(&g.types, g.t_ptr_out_vec4); spv_push(&g.types, out_vec4_var); spv_push(&g.types, SPV_SC_OUTPUT);
        if (is_vertex) {
            spv_decorate(&g.decos, out_vec4_var, SPV_DEC_BUILTIN, true, 0 /* Position */);
        } else {
            spv_decorate(&g.decos, out_vec4_var, SPV_DEC_LOCATION, true, 0 /* fragColor */);
        }
        iface_vars[iface_count++] = out_vec4_var;

        uint32_t in_loc = 0, out_loc = is_vertex ? 0 : 1;
        for (int p = 0; p < k->param_count; p++) {
            if (k->params[p].kind != LAT_PARAM_TABLE) continue;
            const LatTable *tbl = &mod->tables[k->params[p].table_idx];
            for (int f = 0; f < tbl->field_count; f++) {
                /* Non-f32 fields cross the stage interface as 32-bit integers (u32 for u8/u16,
                 * s32 for i16/i32): integer vertex attributes / varyings / colour targets. Integer
                 * varyings are Flat (required on fragment inputs, not allowed on vertex inputs). */
                LatScalarType ft = field_ty[p][f];
                bool is_int = (ft != LAT_TYPE_F32);
                uint32_t ii = field_type_unsigned(ft) ? 0 : 1;
                if (k->reads_mask[p] & (1u << f)) {
                    uint32_t ptr_t = is_int ? spv_ptr_type(&g, &g.t_ptr_in_int[ii], SPV_SC_INPUT, spv_field_int_type(&g, ft))
                                            : g.t_ptr_in_f32;
                    uint32_t v = spv_id(&g);
                    spv_op(&g.types, SPV_OP_VARIABLE, 4); spv_push(&g.types, ptr_t); spv_push(&g.types, v); spv_push(&g.types, SPV_SC_INPUT);
                    spv_decorate(&g.decos, v, SPV_DEC_LOCATION, true, in_loc++);
                    if (is_int && !is_vertex) spv_decorate(&g.decos, v, SPV_DEC_FLAT, false, 0);
                    field_vars[p][f] = v;
                    if (iface_count < 128) iface_vars[iface_count++] = v;
                }
                if ((k->writes_mask[p] & (1u << f)) && f >= 4) {
                    /* Fields 0..3 go into out_vec4_var (gl_Position / fragColor); fields 4+ are extra varyings */
                    uint32_t ptr_t = is_int ? spv_ptr_type(&g, &g.t_ptr_out_int[ii], SPV_SC_OUTPUT, spv_field_int_type(&g, ft))
                                            : g.t_ptr_out_f32;
                    uint32_t v = spv_id(&g);
                    spv_op(&g.types, SPV_OP_VARIABLE, 4); spv_push(&g.types, ptr_t); spv_push(&g.types, v); spv_push(&g.types, SPV_SC_OUTPUT);
                    spv_decorate(&g.decos, v, SPV_DEC_LOCATION, true, out_loc++);
                    if (is_int && is_vertex) spv_decorate(&g.decos, v, SPV_DEC_FLAT, false, 0);
                    field_out_vars[p][f] = v;
                    if (iface_count < 128) iface_vars[iface_count++] = v;
                }
            }
        }
    }

    /* Emit main() function body */
    spv_op(&g.body, SPV_OP_FUNCTION, 5);
    spv_push(&g.body, g.t_void); spv_push(&g.body, fn_main); spv_push(&g.body, 0); spv_push(&g.body, g.t_fn);
    uint32_t lbl_entry = spv_id(&g);
    spv_op(&g.body, SPV_OP_LABEL, 2); spv_push(&g.body, lbl_entry);

    uint32_t gid_x = 0;
    uint32_t lbl_end = spv_id(&g);
    if (is_compute) {
        /* gid_x = gl_GlobalInvocationID.y * (gl_NumWorkGroups.x * wg_size) + gl_GlobalInvocationID.x;
         * if (gid_x < count) { body }   (2D dispatch lifts the 65535-workgroup cap of one dimension) */
        gid_x = spv_emit_flat_index(&g, gl_gid_var, gl_nwg_var, (uint32_t)pl->workgroup_size);

        uint32_t p_cnt = spv_id(&g);
        spv_op(&g.body, SPV_OP_ACCESS_CHAIN, 5); spv_push(&g.body, g.t_ptr_pc_u32); spv_push(&g.body, p_cnt); spv_push(&g.body, pc_var); spv_push(&g.body, g.c_u32_0);
        uint32_t cnt = spv_id(&g);
        spv_op(&g.body, SPV_OP_LOAD, 4); spv_push(&g.body, g.t_u32); spv_push(&g.body, cnt); spv_push(&g.body, p_cnt);
        uint32_t in_b = spv_id(&g);
        spv_op(&g.body, SPV_OP_ULESS_THAN, 5); spv_push(&g.body, g.t_bool); spv_push(&g.body, in_b); spv_push(&g.body, gid_x); spv_push(&g.body, cnt);
        uint32_t lbl_work = spv_id(&g);
        spv_op(&g.body, SPV_OP_SELECTION_MERGE, 3); spv_push(&g.body, lbl_end); spv_push(&g.body, 0);
        spv_op(&g.body, SPV_OP_BRANCH_COND, 4); spv_push(&g.body, in_b); spv_push(&g.body, lbl_work); spv_push(&g.body, lbl_end);
        spv_op(&g.body, SPV_OP_LABEL, 2); spv_push(&g.body, lbl_work);
    }

    uint32_t val_id[LAT_MAX_INSTS];
    memset(val_id, 0, sizeof(val_id));
    uint32_t out_comps[4] = { g.c_f32_0, g.c_f32_0, g.c_f32_0, g.c_f32_1 };
    uint32_t lbl_where_end = 0;
    bool in_where = false;

    for (int i = 0; i < low->inst_count; i++) {
        const LatInst *ins = &low->insts[i];
        if (ins->dead) continue;
        if (ins->op == LAT_OP_LOAD_SCALAR) {
            uint32_t mem_idx = spv_get_uconst(&g, (uint32_t)((is_compute ? 1 : 0) + ins->arg0));
            uint32_t ptr = spv_id(&g);
            spv_op(&g.body, SPV_OP_ACCESS_CHAIN, 5); spv_push(&g.body, g.t_ptr_pc_f32); spv_push(&g.body, ptr); spv_push(&g.body, pc_var); spv_push(&g.body, mem_idx);
            uint32_t v = spv_id(&g);
            spv_op(&g.body, SPV_OP_LOAD, 4); spv_push(&g.body, g.t_f32); spv_push(&g.body, v); spv_push(&g.body, ptr);
            val_id[i] = v;
        } else if (ins->op == LAT_OP_LOAD_FIELD) {
            uint32_t var = field_vars[ins->arg0][ins->arg1];
            LatScalarType ft = field_ty[ins->arg0][ins->arg1];
            uint32_t load_t = (ft == LAT_TYPE_F32) ? g.t_f32 :
                              is_compute ? spv_field_elem_type(&g, ft) : spv_field_int_type(&g, ft);
            uint32_t v = spv_id(&g);
            if (is_compute) {
                uint32_t ptr = spv_id(&g);
                spv_op(&g.body, SPV_OP_ACCESS_CHAIN, 6);
                spv_push(&g.body, field_elem_ptr[ins->arg0][ins->arg1]); spv_push(&g.body, ptr);
                spv_push(&g.body, var); spv_push(&g.body, g.c_u32_0); spv_push(&g.body, gid_x);
                spv_op(&g.body, SPV_OP_LOAD, 4); spv_push(&g.body, load_t); spv_push(&g.body, v); spv_push(&g.body, ptr);
            } else {
                spv_op(&g.body, SPV_OP_LOAD, 4); spv_push(&g.body, load_t); spv_push(&g.body, v); spv_push(&g.body, var);
            }
            if (ft != LAT_TYPE_F32) v = spv_emit_widen(&g, ft, v, !is_compute);
            val_id[i] = v;
        } else if (ins->op == LAT_OP_STORE_FIELD) {
            if (low->where_inst >= 0 && !in_where) {
                lbl_where_end = spv_id(&g);
                uint32_t lbl_then = spv_id(&g);
                spv_op(&g.body, SPV_OP_SELECTION_MERGE, 3); spv_push(&g.body, lbl_where_end); spv_push(&g.body, 0);
                spv_op(&g.body, SPV_OP_BRANCH_COND, 4); spv_push(&g.body, val_id[low->where_inst]); spv_push(&g.body, lbl_then); spv_push(&g.body, lbl_where_end);
                spv_op(&g.body, SPV_OP_LABEL, 2); spv_push(&g.body, lbl_then);
                in_where = true;
            }
            LatScalarType ft = field_ty[ins->arg0][ins->arg1];
            uint32_t sv = val_id[ins->arg2];
            uint32_t sv_int = 0; /* u32 (u8/u16) or s32 (i16/i32) */
            if (ft != LAT_TYPE_F32) sv_int = spv_emit_store_conv(&g, ft, sv);
            if (is_compute) {
                if (ft == LAT_TYPE_U8 || ft == LAT_TYPE_U16 || ft == LAT_TYPE_I16) {
                    sv = spv_emit_unop(&g, field_type_unsigned(ft) ? SPV_OP_UCONVERT : SPV_OP_SCONVERT,
                                       spv_field_elem_type(&g, ft), sv_int);
                } else if (ft == LAT_TYPE_I32) {
                    sv = sv_int;
                }
                uint32_t var = field_vars[ins->arg0][ins->arg1];
                uint32_t ptr = spv_id(&g);
                spv_op(&g.body, SPV_OP_ACCESS_CHAIN, 6);
                spv_push(&g.body, field_elem_ptr[ins->arg0][ins->arg1]); spv_push(&g.body, ptr);
                spv_push(&g.body, var); spv_push(&g.body, g.c_u32_0); spv_push(&g.body, gid_x);
                spv_op(&g.body, SPV_OP_STORE, 3); spv_push(&g.body, ptr); spv_push(&g.body, sv);
            } else {
                if (ins->arg1 < 4) {
                    /* gl_Position / colour 0 are float: carry the stored-and-reloaded integer value */
                    if (ft != LAT_TYPE_F32) {
                        sv = spv_emit_unop(&g, field_type_unsigned(ft) ? SPV_OP_CONVERT_U_TO_F : SPV_OP_CONVERT_S_TO_F,
                                           g.t_f32, sv_int);
                    }
                    out_comps[ins->arg1] = sv;
                } else {
                    uint32_t var = field_out_vars[ins->arg0][ins->arg1];
                    if (ft != LAT_TYPE_F32) sv = sv_int;
                    spv_op(&g.body, SPV_OP_STORE, 3); spv_push(&g.body, var); spv_push(&g.body, sv);
                }
            }
        } else if (ins->op != LAT_OP_EMIT_REDUCE) {
            val_id[i] = spv_emit_ssa_op(&g, ins, val_id);
        }
    }

    if (!is_compute) {
        uint32_t v4 = spv_id(&g);
        spv_op(&g.body, SPV_OP_COMPOSITE_CONSTR, 7);
        spv_push(&g.body, g.t_vec4); spv_push(&g.body, v4);
        for (int c = 0; c < 4; c++) spv_push(&g.body, out_comps[c]);
        spv_op(&g.body, SPV_OP_STORE, 3); spv_push(&g.body, out_vec4_var); spv_push(&g.body, v4);
    }

    if (in_where) {
        spv_op(&g.body, SPV_OP_BRANCH, 2); spv_push(&g.body, lbl_where_end);
        spv_op(&g.body, SPV_OP_LABEL, 2); spv_push(&g.body, lbl_where_end);
    }
    if (is_compute) {
        spv_op(&g.body, SPV_OP_BRANCH, 2); spv_push(&g.body, lbl_end);
        spv_op(&g.body, SPV_OP_LABEL, 2); spv_push(&g.body, lbl_end);
    }
    spv_op(&g.body, SPV_OP_RETURN, 1);
    spv_op(&g.body, SPV_OP_FUNCTION_END, 1);

    /* Assemble final SPIR-V binary in strict Khronos section order */
    SpvBuf out;
    memset(&out, 0, sizeof(out));
    spv_push(&out, SPV_MAGIC);
    spv_push(&out, SPV_VERSION_1_0);
    spv_push(&out, SPV_GEN_LATTICE);
    spv_push(&out, g.next_id);
    spv_push(&out, 0);

    /* 1. Capability Shader (+ 8/16-bit storage for u8/u16/i16 fields) and the extensions they need */
    spv_op(&out, SPV_OP_CAPABILITY, 2); spv_push(&out, SPV_CAP_SHADER);
    if (g.needs_16bit) { spv_op(&out, SPV_OP_CAPABILITY, 2); spv_push(&out, SPV_CAP_STORAGE_BUF_16BIT); }
    if (g.needs_8bit)  { spv_op(&out, SPV_OP_CAPABILITY, 2); spv_push(&out, SPV_CAP_STORAGE_BUF_8BIT); }
    const char *exts[3];
    int ext_count = 0;
    if (g.needs_8bit || g.needs_16bit) exts[ext_count++] = "SPV_KHR_storage_buffer_storage_class";
    if (g.needs_16bit) exts[ext_count++] = "SPV_KHR_16bit_storage";
    if (g.needs_8bit)  exts[ext_count++] = "SPV_KHR_8bit_storage";
    for (int e = 0; e < ext_count; e++) {
        spv_op(&out, SPV_OP_EXTENSION, 1 + spv_str_words(exts[e]));
        spv_push_str(&out, exts[e]);
    }
    /* 2. ExtInstImport "GLSL.std.450" */
    spv_op(&out, SPV_OP_EXT_INST_IMPORT, 2 + spv_str_words("GLSL.std.450"));
    spv_push(&out, g.glsl_ext); spv_push_str(&out, "GLSL.std.450");
    /* 3. MemoryModel Logical GLSL450 */
    spv_op(&out, SPV_OP_MEMORY_MODEL, 3); spv_push(&out, 0); spv_push(&out, 1);
    /* 4. EntryPoint */
    uint32_t exec_model = is_compute ? 5u : is_vertex ? 0u : 4u;
    spv_op(&out, SPV_OP_ENTRY_POINT, 3 + spv_str_words("main") + (uint32_t)iface_count);
    spv_push(&out, exec_model); spv_push(&out, fn_main); spv_push_str(&out, "main");
    for (int i = 0; i < iface_count; i++) spv_push(&out, iface_vars[i]);
    /* 5. ExecutionMode */
    if (is_compute) {
        spv_op(&out, SPV_OP_EXECUTION_MODE, 6);
        spv_push(&out, fn_main); spv_push(&out, 17 /* LocalSize */);
        spv_push(&out, (uint32_t)pl->workgroup_size); spv_push(&out, 1); spv_push(&out, 1);
    } else if (!is_vertex) {
        spv_op(&out, SPV_OP_EXECUTION_MODE, 3);
        spv_push(&out, fn_main); spv_push(&out, 7 /* OriginUpperLeft */);
    }
    /* 6. Decorations, 7. Types/Vars, 8. Function */
    for (size_t i = 0; i < g.decos.len; i++) spv_push(&out, g.decos.words[i]);
    for (size_t i = 0; i < g.types.len; i++) spv_push(&out, g.types.words[i]);
    for (size_t i = 0; i < g.body.len;  i++) spv_push(&out, g.body.words[i]);

    FILE *f = fopen(out_path, "wb");
    if (!f) { free(out.words); free(g.decos.words); free(g.types.words); free(g.body.words); return false; }
    bool ok = (fwrite(out.words, sizeof(uint32_t), out.len, f) == out.len);
    fclose(f);

    if (out_bytes) *out_bytes = out.len * sizeof(uint32_t);
    if (out_us) *out_us = gpu_now_us() - t0;

    free(out.words); free(g.decos.words); free(g.types.words); free(g.body.words);
    return ok;
}

/* ============================================================================
 * NVIDIA CUDA PTX 7.0 Compute Emitter (Zero nvcc, Zero LLVM)
 * ============================================================================ */
/*
 * ptxas may contract a mul.f32 + add.f32 pair into an FMA unless the ops carry an
 * explicit rounding modifier, so `fma = off` emits .rn to keep GPU results bit-exact
 * with the CPU reference.
 */
static void ptx_emit_alu_lane(FILE *f, const LatInst *ins, int i, int lane, const LatPlan *pl) {
    char sfx[8];
    if (lane < 0) sfx[0] = '\0';
    else snprintf(sfx, sizeof(sfx), "_%d", lane);
    const char *rnd = pl->fma ? "" : ".rn";
    bool fast_math = pl->fast_math;
    switch (ins->op) {
        case LAT_OP_ADD: fprintf(f, "    add%s.f32 %%f%d%s, %%f%d%s, %%f%d%s;\n", rnd, i, sfx, ins->arg0, sfx, ins->arg1, sfx); break;
        case LAT_OP_SUB: fprintf(f, "    sub%s.f32 %%f%d%s, %%f%d%s, %%f%d%s;\n", rnd, i, sfx, ins->arg0, sfx, ins->arg1, sfx); break;
        case LAT_OP_MUL: fprintf(f, "    mul%s.f32 %%f%d%s, %%f%d%s, %%f%d%s;\n", rnd, i, sfx, ins->arg0, sfx, ins->arg1, sfx); break;
        case LAT_OP_DIV: fprintf(f, "    div.%s.f32 %%f%d%s, %%f%d%s, %%f%d%s;\n", fast_math ? "approx" : "rn", i, sfx, ins->arg0, sfx, ins->arg1, sfx); break;
        case LAT_OP_MIN: fprintf(f, "    min.f32 %%f%d%s, %%f%d%s, %%f%d%s;\n", i, sfx, ins->arg0, sfx, ins->arg1, sfx); break;
        case LAT_OP_MAX: fprintf(f, "    max.f32 %%f%d%s, %%f%d%s, %%f%d%s;\n", i, sfx, ins->arg0, sfx, ins->arg1, sfx); break;
        case LAT_OP_NEG: fprintf(f, "    neg.f32 %%f%d%s, %%f%d%s;\n", i, sfx, ins->arg0, sfx); break;
        case LAT_OP_ABS: fprintf(f, "    abs.f32 %%f%d%s, %%f%d%s;\n", i, sfx, ins->arg0, sfx); break;
        case LAT_OP_SQRT: fprintf(f, "    sqrt.%s.f32 %%f%d%s, %%f%d%s;\n", fast_math ? "approx" : "rn", i, sfx, ins->arg0, sfx); break;
        case LAT_OP_FMA: fprintf(f, "    fma.rn.f32 %%f%d%s, %%f%d%s, %%f%d%s, %%f%d%s;\n", i, sfx, ins->arg0, sfx, ins->arg1, sfx, ins->arg2, sfx); break;
        case LAT_OP_ROUND_SAT: {
            /* What a store + reload of the integer field yields (see round_saturate_to_field_type).
             * NaN -> 0 explicitly (min/max would return the bound instead), clamp to the same range
             * as the CPU backends, then cvt.rni (round to nearest even) through s32 so the result
             * is +0, never -0. PTX float->int cvt saturates, so the i32 top 2^31 becomes INT32_MAX
             * and widens back to 2^31, exactly the reload value. */
            LatScalarType ft = (LatScalarType)ins->arg1;
            if (ft == LAT_TYPE_F32) {
                fprintf(f, "    mov.f32 %%f%d%s, %%f%d%s;\n", i, sfx, ins->arg0, sfx);
                break;
            }
            float lo, hi;
            lat_field_type_range(ft, &lo, &hi);
            uint32_t lo_bits, hi_bits;
            memcpy(&lo_bits, &lo, 4);
            memcpy(&hi_bits, &hi, 4);
            fprintf(f, "    setp.nan.f32 %%prs, %%f%d%s, %%f%d%s;\n", ins->arg0, sfx, ins->arg0, sfx);
            fprintf(f, "    selp.f32 %%f%d%s, 0f00000000, %%f%d%s, %%prs;\n", i, sfx, ins->arg0, sfx);
            fprintf(f, "    max.f32 %%f%d%s, %%f%d%s, 0f%08X;\n", i, sfx, i, sfx, lo_bits);
            fprintf(f, "    min.f32 %%f%d%s, %%f%d%s, 0f%08X;\n", i, sfx, i, sfx, hi_bits);
            fprintf(f, "    cvt.rni.s32.f32 %%s0, %%f%d%s;\n", i, sfx);
            fprintf(f, "    cvt.rn.f32.s32 %%f%d%s, %%s0;\n", i, sfx);
            break;
        }
        default: break;
    }
}

static bool lat_emit_ptx_fp(const LatLowered *low, FILE *f) {
    const LatModule *mod = low->mod;
    const LatKernel *k = &mod->kernels[low->kernel_idx];
    const LatPlan *pl = &mod->plans[low->plan_idx];

    if (k->is_2d) {
        fprintf(stderr, "ptx backend error: 2D stencil offsets are not supported on PTX target\n");
        return false;
    }

    int nred = k->reduce_param_count;
    bool has_red = (nred > 0);
    LatReduceOp red_ops[LAT_MAX_REDUCTIONS];
    for (int r = 0; r < LAT_MAX_REDUCTIONS; r++) red_ops[r] = LAT_RED_SUM;
    for (int p = 0; p < k->param_count; p++) {
        if (k->params[p].kind == LAT_PARAM_REDUCE && k->params[p].reduce_slot < LAT_MAX_REDUCTIONS) {
            red_ops[k->params[p].reduce_slot] = k->params[p].reduce_op;
        }
    }

    fprintf(f, "// Generated by Lattice GPU Backend (zero-dependency PTX 7.0%s)\n",
            has_red ? ", shfl.sync + .shared reductions" : "");
    fprintf(f, ".version 7.0\n.target sm_75\n.address_size 64\n\n");
    fprintf(f, ".visible .entry %s(\n", k->name);

    int buf_idx[LAT_MAX_PARAMS][LAT_MAX_FIELDS];
    bool buf_ro[LAT_MAX_PARAMS * LAT_MAX_FIELDS];
    LatScalarType buf_type[LAT_MAX_PARAMS * LAT_MAX_FIELDS];
    int nbufs = 0;
    bool all_f32 = true;
    for (int p = 0; p < k->param_count; p++) {
        if (k->params[p].kind != LAT_PARAM_TABLE) continue;
        const LatTable *tbl = &mod->tables[k->params[p].table_idx];
        for (int fi = 0; fi < tbl->field_count; fi++) {
            uint32_t bit = 1u << fi;
            buf_idx[p][fi] = nbufs;
            buf_ro[nbufs] = !(k->writes_mask[p] & bit);
            buf_type[nbufs] = tbl->fields[fi].type;
            if (tbl->fields[fi].type != LAT_TYPE_F32) all_f32 = false;
            fprintf(f, "    .param .u64 param_buf%d,\n", nbufs++);
        }
    }
    if (has_red) {
        fprintf(f, "    .param .u64 param_red,\n");
    }
    for (int s = 0; s < k->scalar_param_count; s++) {
        fprintf(f, "    .param .f32 param_s%d,\n", s);
    }
    fprintf(f, "    .param .u32 param_count\n)\n{\n");

    bool use_v4 = (all_f32 && low->where_inst < 0 && !has_red);
    const char *st_hint = pl->stream_store ? ".cs" : "";

    int num_preds = 8;
    for (int i = 0; i < low->inst_count; i++) {
        if (!low->insts[i].dead && (low->insts[i].op == LAT_OP_CMP ||
            low->insts[i].op == LAT_OP_MASK_AND || low->insts[i].op == LAT_OP_MASK_OR)) {
            num_preds++;
        }
    }
    fprintf(f, "    .reg .pred %%p<%d>;\n", num_preds);
    for (int i = 0; i < low->inst_count; i++) {
        if (!low->insts[i].dead && low->insts[i].op == LAT_OP_ROUND_SAT) {
            fprintf(f, "    .reg .pred %%prs;\n");  /* ROUND_SAT NaN test */
            break;
        }
    }
    fprintf(f, "    .reg .b32  %%r<16>;\n");
    fprintf(f, "    .reg .u32  %%u<8>;\n");
    fprintf(f, "    .reg .s32  %%s<8>;\n");
    fprintf(f, "    .reg .b64  %%rd<%d>;\n", nbufs + 16);
    fprintf(f, "    .reg .f32  %%f<%d>;\n", low->inst_count + 16);
    if (has_red) {
        fprintf(f, "    .shared .align 4 .f32 smem_red[32];\n");
        for (int r = 0; r < nred; r++) {
            fprintf(f, "    .reg .f32  %%fred_%d;\n", r);
        }
        fprintf(f, "    .reg .f32  %%ft0;\n");
    }
    if (use_v4) {
        for (int i = 0; i < low->inst_count; i++) {
            if (low->insts[i].dead || low->insts[i].op == LAT_OP_STORE_FIELD) continue;
            fprintf(f, "    .reg .f32  %%f%d_0, %%f%d_1, %%f%d_2, %%f%d_3;\n", i, i, i, i);
        }
    }
    fprintf(f, "\n    mov.u32 %%r1, %%tid.x;\n");
    fprintf(f, "    mov.u32 %%r2, %%ctaid.x;\n");
    fprintf(f, "    mov.u32 %%r3, %%ntid.x;\n");
    fprintf(f, "    mad.lo.s32 %%r4, %%r2, %%r3, %%r1;\n");
    fprintf(f, "    ld.param.u32 %%r5, [param_count];\n");

    for (int b = 0; b < nbufs; b++) {
        fprintf(f, "    ld.param.u64 %%rd%d, [param_buf%d];\n", b + 2, b);
    }

    if (use_v4) {
        /* 128-bit vectorized v4.f32 path: 4 floats per thread + exact scalar tail (64-bit index avoids u32 wrap) */
        fprintf(f, "    mul.wide.u32 %%rd0, %%r4, 4;\n");
        fprintf(f, "    cvt.u64.u32 %%rd1, %%r5;\n");
        fprintf(f, "    setp.ge.u64 %%p0, %%rd0, %%rd1;\n");
        fprintf(f, "    @%%p0 bra L_EXIT;\n");
        fprintf(f, "    add.u64 %%rd1, %%rd0, 4;\n");
        fprintf(f, "    cvt.u64.u32 %%rd0, %%r5;\n");
        fprintf(f, "    setp.gt.u64 %%p1, %%rd1, %%rd0;\n");
        fprintf(f, "    @%%p1 bra L_TAIL;\n");
        fprintf(f, "    mul.wide.u32 %%rd0, %%r4, 16;\n");
        for (int i = 0; i < low->inst_count; i++) {
            const LatInst *ins = &low->insts[i];
            if (ins->dead) continue;
            if (ins->op == LAT_OP_CONST_F32) {
                uint32_t bits; memcpy(&bits, &ins->imm_f32, 4);
                for (int l = 0; l < 4; l++) fprintf(f, "    mov.f32 %%f%d_%d, 0f%08X;\n", i, l, bits);
            } else if (ins->op == LAT_OP_LOAD_SCALAR) {
                fprintf(f, "    ld.param.f32 %%f%d_0, [param_s%d];\n", i, ins->arg0);
                fprintf(f, "    mov.f32 %%f%d_1, %%f%d_0;\n    mov.f32 %%f%d_2, %%f%d_0;\n    mov.f32 %%f%d_3, %%f%d_0;\n",
                        i, i, i, i, i, i);
            } else if (ins->op == LAT_OP_LOAD_FIELD) {
                int b = buf_idx[ins->arg0][ins->arg1];
                fprintf(f, "    add.u64 %%rd1, %%rd%d, %%rd0;\n", b + 2);
                fprintf(f, "    ld.global%s.v4.f32 {%%f%d_0, %%f%d_1, %%f%d_2, %%f%d_3}, [%%rd1];\n",
                        buf_ro[b] ? ".nc" : "", i, i, i, i);
            } else if (ins->op == LAT_OP_STORE_FIELD) {
                int b = buf_idx[ins->arg0][ins->arg1];
                fprintf(f, "    add.u64 %%rd1, %%rd%d, %%rd0;\n", b + 2);
                fprintf(f, "    st.global%s.v4.f32 [%%rd1], {%%f%d_0, %%f%d_1, %%f%d_2, %%f%d_3};\n",
                        st_hint, ins->arg2, ins->arg2, ins->arg2, ins->arg2);
            } else {
                for (int l = 0; l < 4; l++) ptx_emit_alu_lane(f, ins, i, l, pl);
            }
        }
        fprintf(f, "    bra L_EXIT;\nL_TAIL:\n");
        fprintf(f, "    shl.b32 %%r4, %%r4, 2;\n");
        fprintf(f, "L_TAIL_LOOP:\n");
        fprintf(f, "    setp.ge.u32 %%p2, %%r4, %%r5;\n");
        fprintf(f, "    @%%p2 bra L_EXIT;\n");
        fprintf(f, "    mul.wide.u32 %%rd0, %%r4, 4;\n");
        for (int i = 0; i < low->inst_count; i++) {
            const LatInst *ins = &low->insts[i];
            if (ins->dead) continue;
            if (ins->op == LAT_OP_CONST_F32) {
                uint32_t bits; memcpy(&bits, &ins->imm_f32, 4);
                fprintf(f, "    mov.f32 %%f%d, 0f%08X;\n", i, bits);
            } else if (ins->op == LAT_OP_LOAD_SCALAR) {
                fprintf(f, "    ld.param.f32 %%f%d, [param_s%d];\n", i, ins->arg0);
            } else if (ins->op == LAT_OP_LOAD_FIELD) {
                int b = buf_idx[ins->arg0][ins->arg1];
                fprintf(f, "    add.u64 %%rd1, %%rd%d, %%rd0;\n", b + 2);
                fprintf(f, "    ld.global%s.f32 %%f%d, [%%rd1];\n", buf_ro[b] ? ".nc" : "", i);
            } else if (ins->op == LAT_OP_STORE_FIELD) {
                int b = buf_idx[ins->arg0][ins->arg1];
                fprintf(f, "    add.u64 %%rd1, %%rd%d, %%rd0;\n", b + 2);
                fprintf(f, "    st.global%s.f32 [%%rd1], %%f%d;\n", st_hint, ins->arg2);
            } else {
                ptx_emit_alu_lane(f, ins, i, -1, pl);
            }
        }
        fprintf(f, "    add.u32 %%r4, %%r4, 1;\n    bra L_TAIL_LOOP;\n");
        fprintf(f, "L_EXIT:\n    ret;\n}\n");
        return true;
    }

    /* Scalar / packed-pixel (u8/u16/i16/i32) / predicated where-mask / reduction path */
    if (has_red) {
        for (int r = 0; r < nred; r++) {
            const char *id_hex = (red_ops[r] == LAT_RED_MIN) ? "0f7F800000" :
                                 (red_ops[r] == LAT_RED_MAX) ? "0fFF800000" : "0f00000000";
            fprintf(f, "    mov.f32 %%fred_%d, %s;\n", r, id_hex);
        }
    }
    fprintf(f, "    setp.ge.u32 %%p0, %%r4, %%r5;\n");
    fprintf(f, "    @%%p0 bra %s;\n", has_red ? "L_REDUCE" : "L_EXIT");

    int pred_map[LAT_MAX_INSTS];
    memset(pred_map, 0, sizeof(pred_map));
    int next_p = 4;
    bool branched_where = false;

    for (int i = 0; i < low->inst_count; i++) {
        const LatInst *ins = &low->insts[i];
        if (ins->dead) continue;
        switch (ins->op) {
            case LAT_OP_CONST_F32: {
                uint32_t bits;
                memcpy(&bits, &ins->imm_f32, 4);
                fprintf(f, "    mov.f32 %%f%d, 0f%08X;\n", i, bits);
                break;
            }
            case LAT_OP_LOAD_SCALAR:
                fprintf(f, "    ld.param.f32 %%f%d, [param_s%d];\n", i, ins->arg0);
                break;
            case LAT_OP_LOAD_FIELD: {
                int b = buf_idx[ins->arg0][ins->arg1];
                const char *nc = buf_ro[b] ? ".nc" : "";
                LatScalarType ft = buf_type[b];
                int esz = (ft == LAT_TYPE_U8) ? 1 : (ft == LAT_TYPE_U16 || ft == LAT_TYPE_I16) ? 2 : 4;
                fprintf(f, "    mul.wide.u32 %%rd0, %%r4, %d;\n", esz);
                fprintf(f, "    add.u64 %%rd1, %%rd%d, %%rd0;\n", b + 2);
                if (ft == LAT_TYPE_U8) {
                    fprintf(f, "    ld.global%s.u8 %%u0, [%%rd1];\n    cvt.rn.f32.u32 %%f%d, %%u0;\n", nc, i);
                } else if (ft == LAT_TYPE_U16) {
                    fprintf(f, "    ld.global%s.u16 %%u0, [%%rd1];\n    cvt.rn.f32.u32 %%f%d, %%u0;\n", nc, i);
                } else if (ft == LAT_TYPE_I16) {
                    fprintf(f, "    ld.global%s.s16 %%s0, [%%rd1];\n    cvt.rn.f32.s32 %%f%d, %%s0;\n", nc, i);
                } else if (ft == LAT_TYPE_I32) {
                    fprintf(f, "    ld.global%s.s32 %%s0, [%%rd1];\n    cvt.rn.f32.s32 %%f%d, %%s0;\n", nc, i);
                } else {
                    fprintf(f, "    ld.global%s.f32 %%f%d, [%%rd1];\n", nc, i);
                }
                break;
            }
            case LAT_OP_STORE_FIELD: {
                if (low->where_inst >= 0 && !branched_where) {
                    fprintf(f, "    @!%%p%d bra %s;\n", pred_map[low->where_inst], has_red ? "L_REDUCE" : "L_EXIT");
                    branched_where = true;
                }
                int b = buf_idx[ins->arg0][ins->arg1];
                LatScalarType ft = buf_type[b];
                int esz = (ft == LAT_TYPE_U8) ? 1 : (ft == LAT_TYPE_U16 || ft == LAT_TYPE_I16) ? 2 : 4;
                fprintf(f, "    mul.wide.u32 %%rd0, %%r4, %d;\n", esz);
                fprintf(f, "    add.u64 %%rd1, %%rd%d, %%rd0;\n", b + 2);
                if (ft == LAT_TYPE_U8) {
                    fprintf(f, "    cvt.rni.sat.u8.f32 %%u0, %%f%d;\n    st.global%s.u8 [%%rd1], %%u0;\n", ins->arg2, st_hint);
                } else if (ft == LAT_TYPE_U16) {
                    fprintf(f, "    cvt.rni.sat.u16.f32 %%u0, %%f%d;\n    st.global%s.u16 [%%rd1], %%u0;\n", ins->arg2, st_hint);
                } else if (ft == LAT_TYPE_I16) {
                    fprintf(f, "    cvt.rni.sat.s16.f32 %%s0, %%f%d;\n    st.global%s.s16 [%%rd1], %%s0;\n", ins->arg2, st_hint);
                } else if (ft == LAT_TYPE_I32) {
                    fprintf(f, "    cvt.rni.s32.f32 %%s0, %%f%d;\n    st.global%s.s32 [%%rd1], %%s0;\n", ins->arg2, st_hint);
                } else {
                    fprintf(f, "    st.global%s.f32 [%%rd1], %%f%d;\n", st_hint, ins->arg2);
                }
                break;
            }
            case LAT_OP_EMIT_REDUCE: {
                if (low->where_inst >= 0 && !branched_where) {
                    fprintf(f, "    @!%%p%d bra L_REDUCE;\n", pred_map[low->where_inst]);
                    branched_where = true;
                }
                int rslot = ins->arg0;
                const char *rop = (ins->arg1 == LAT_RED_MIN) ? "min.f32" :
                                  (ins->arg1 == LAT_RED_MAX) ? "max.f32" : "add.f32";
                fprintf(f, "    %s %%fred_%d, %%fred_%d, %%f%d;\n", rop, rslot, rslot, ins->arg2);
                break;
            }
            case LAT_OP_CMP: {
                const char *cc = (ins->arg2 == LAT_CMP_LE) ? "le" : (ins->arg2 == LAT_CMP_GT) ? "gt" :
                                 (ins->arg2 == LAT_CMP_GE) ? "ge" : "lt";
                pred_map[i] = next_p++;
                fprintf(f, "    setp.%s.f32 %%p%d, %%f%d, %%f%d;\n", cc, pred_map[i], ins->arg0, ins->arg1);
                break;
            }
            case LAT_OP_MASK_AND:
                pred_map[i] = next_p++;
                fprintf(f, "    and.pred %%p%d, %%p%d, %%p%d;\n", pred_map[i], pred_map[ins->arg0], pred_map[ins->arg1]);
                break;
            case LAT_OP_MASK_OR:
                pred_map[i] = next_p++;
                fprintf(f, "    or.pred %%p%d, %%p%d, %%p%d;\n", pred_map[i], pred_map[ins->arg0], pred_map[ins->arg1]);
                break;
            default:
                ptx_emit_alu_lane(f, ins, i, -1, pl);
                break;
        }
    }

    if (has_red) {
        /* Two-stage warp shfl.sync.bfly.b32 + .shared block reduction (zero float atomic contention) */
        fprintf(f, "L_REDUCE:\n");
        fprintf(f, "    and.b32 %%r6, %%r1, 31;\n");           /* lane = tid & 31 */
        fprintf(f, "    shr.u32 %%r7, %%r1, 5;\n");            /* warp = tid >> 5 */
        fprintf(f, "    add.u32 %%r8, %%r3, 31;\n");
        fprintf(f, "    shr.u32 %%r8, %%r8, 5;\n");            /* nwarps = (ntid.x + 31) >> 5 */
        fprintf(f, "    setp.eq.u32 %%p1, %%r6, 0;\n");        /* lane == 0 */
        fprintf(f, "    setp.eq.u32 %%p2, %%r7, 0;\n");        /* warp == 0 */
        fprintf(f, "    setp.eq.u32 %%p3, %%r1, 0;\n");        /* tid == 0 */
        fprintf(f, "    ld.param.u64 %%rd%d, [param_red];\n", nbufs + 2);
        fprintf(f, "    mul.wide.u32 %%rd%d, %%r2, %d;\n", nbufs + 3, nred * 4);
        fprintf(f, "    add.u64 %%rd%d, %%rd%d, %%rd%d;\n", nbufs + 2, nbufs + 2, nbufs + 3);
        fprintf(f, "    mov.u64 %%rd%d, smem_red;\n", nbufs + 4);
        fprintf(f, "    mul.wide.u32 %%rd%d, %%r7, 4;\n", nbufs + 5);
        fprintf(f, "    add.u64 %%rd%d, %%rd%d, %%rd%d;\n", nbufs + 5, nbufs + 4, nbufs + 5); /* &smem_red[warp] */
        fprintf(f, "    mul.wide.u32 %%rd%d, %%r6, 4;\n", nbufs + 6);
        fprintf(f, "    add.u64 %%rd%d, %%rd%d, %%rd%d;\n", nbufs + 6, nbufs + 4, nbufs + 6); /* &smem_red[lane] */

        for (int r = 0; r < nred; r++) {
            const char *rop = (red_ops[r] == LAT_RED_MIN) ? "min.f32" :
                              (red_ops[r] == LAT_RED_MAX) ? "max.f32" : "add.f32";
            const char *id_hex = (red_ops[r] == LAT_RED_MIN) ? "0f7F800000" :
                                 (red_ops[r] == LAT_RED_MAX) ? "0fFF800000" : "0f00000000";
            /* Stage 1: intra-warp butterfly reduction */
            for (int off = 16; off >= 1; off >>= 1) {
                fprintf(f, "    shfl.sync.bfly.b32 %%ft0, %%fred_%d, %d, 31, 0xffffffff;\n", r, off);
                fprintf(f, "    %s %%fred_%d, %%fred_%d, %%ft0;\n", rop, r, r);
            }
            /* Stage 2: warp leaders write to shared memory, warp 0 reduces across warps */
            fprintf(f, "    @%%p1 st.shared.f32 [%%rd%d], %%fred_%d;\n", nbufs + 5, r);
            fprintf(f, "    bar.sync 0;\n");
            fprintf(f, "    @!%%p2 bra L_RED_DONE_%d;\n", r);
            fprintf(f, "    setp.lt.u32 %%p0, %%r6, %%r8;\n");
            fprintf(f, "    mov.f32 %%fred_%d, %s;\n", r, id_hex);
            fprintf(f, "    @%%p0 ld.shared.f32 %%fred_%d, [%%rd%d];\n", r, nbufs + 6);
            for (int off = 16; off >= 1; off >>= 1) {
                fprintf(f, "    shfl.sync.bfly.b32 %%ft0, %%fred_%d, %d, 31, 0xffffffff;\n", r, off);
                fprintf(f, "    %s %%fred_%d, %%fred_%d, %%ft0;\n", rop, r, r);
            }
            fprintf(f, "    @%%p3 st.global.f32 [%%rd%d + %d], %%fred_%d;\n", nbufs + 2, r * 4, r);
            fprintf(f, "L_RED_DONE_%d:\n", r);
            if (r + 1 < nred) fprintf(f, "    bar.sync 0;\n");
        }
    }

    fprintf(f, "L_EXIT:\n    ret;\n}\n");
    return true;
}

bool lat_emit_ptx(const LatLowered *low, const char *out_path, size_t *out_bytes, double *out_us) {
    double t0 = gpu_now_us();
    FILE *f = fopen(out_path, "wb");
    if (!f) return false;
    bool ok = lat_emit_ptx_fp(low, f);
    long sz = ftell(f);
    fclose(f);
    if (out_bytes) *out_bytes = (size_t)sz;
    if (out_us) *out_us = gpu_now_us() - t0;
    return ok;
}

bool lat_emit_ptx_mem(const LatLowered *low, char **out_buf, size_t *out_len) {
    *out_buf = NULL;
    *out_len = 0;
    FILE *f = open_memstream(out_buf, out_len);
    if (!f) return false;
    bool ok = lat_emit_ptx_fp(low, f);
    fclose(f);
    if (!ok) { free(*out_buf); *out_buf = NULL; *out_len = 0; }
    return ok;
}

/* ============================================================================
 * Zero-SDK LLM PTX Kernels:
 *   - BF16 Tensor Core GEMM (mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32)
 *   - FP8  Tensor Core GEMM (mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32)
 *   - Fused RMSNorm & Softmax (shfl.sync.bfly.b32 + .shared memory)
 * ============================================================================ */

bool lat_emit_ptx_gemm_bf16(char **out_buf, size_t *out_len) {
    *out_buf = NULL;
    *out_len = 0;
    FILE *f = open_memstream(out_buf, out_len);
    if (!f) return false;

    /* C[M, N] (f32) = A[M, K] (bf16 row-major) @ B[N, K]^T (bf16 row-major)
     * Block tile: 64x64, BK=32, 128 threads (2x2 warps, each warp 32x32 = 2x4 m16n8k16 tiles).
     * Shared memory stride = 40 bf16 (80 B) per row to avoid bank conflicts. */
    fprintf(f,
        "// Generated by Lattice GPU Backend (zero-SDK PTX 8.0 BF16 Tensor Core GEMM)\n"
        ".version 8.0\n"
        ".target sm_80\n"
        ".address_size 64\n\n"
        ".visible .entry lat_gemm_bf16(\n"
        "    .param .u64 p_C,\n"
        "    .param .u64 p_A,\n"
        "    .param .u64 p_B,\n"
        "    .param .u32 p_M,\n"
        "    .param .u32 p_N,\n"
        "    .param .u32 p_K\n"
        ")\n{\n"
        "    .shared .align 16 .b16 smem_A[2560];\n" /* 64 * 40 bf16 */
        "    .shared .align 16 .b16 smem_B[2560];\n" /* 64 * 40 bf16 */
        "    .reg .pred %%p<8>;\n"
        "    .reg .b32  %%r<32>;\n"
        "    .reg .b16  %%h<4>;\n"
        "    .reg .b32  %%a<8>;\n"   /* 2 tm * 4 regs */
        "    .reg .b32  %%b<8>;\n"   /* 4 tn * 2 regs */
        "    .reg .b64  %%rd<16>;\n"
        "    .reg .f32  %%d<32>;\n\n" /* 2x4 tiles * 4 f32 */
        "    ld.param.u64 %%rd0, [p_C];\n"
        "    ld.param.u64 %%rd1, [p_A];\n"
        "    ld.param.u64 %%rd2, [p_B];\n"
        "    ld.param.u32 %%r0,  [p_M];\n"
        "    ld.param.u32 %%r1,  [p_N];\n"
        "    ld.param.u32 %%r2,  [p_K];\n"
        "    mov.u32 %%r3, %%tid.x;\n"       /* tid 0..127 */
        "    mov.u32 %%r4, %%ctaid.y;\n"     /* bm */
        "    shl.b32 %%r4, %%r4, 6;\n"       /* block_m = ctaid.y * 64 */
        "    mov.u32 %%r5, %%ctaid.x;\n"     /* bn */
        "    shl.b32 %%r5, %%r5, 6;\n"       /* block_n = ctaid.x * 64 */
        "    shr.u32 %%r6, %%r3, 5;\n"       /* warp 0..3 */
        "    and.b32 %%r7, %%r3, 31;\n"      /* lane 0..31 */
        "    shr.u32 %%r8, %%r6, 1;\n"       /* warp_m 0..1 */
        "    shl.b32 %%r8, %%r8, 5;\n"       /* warp_m * 32 */
        "    and.b32 %%r9, %%r6, 1;\n"       /* warp_n 0..1 */
        "    shl.b32 %%r9, %%r9, 5;\n"       /* warp_n * 32 */
        "    shr.u32 %%r10, %%r7, 2;\n"      /* gid = lane >> 2 (0..7) */
        "    and.b32 %%r11, %%r7, 3;\n"      /* tid4 = lane & 3 (0..3) */
        "    shl.b32 %%r12, %%r11, 1;\n"     /* tid4 * 2 */
        "    shr.u32 %%r13, %%r3, 2;\n"      /* load_row0 = tid >> 2 (0..31) */
        "    and.b32 %%r14, %%r3, 3;\n"
        "    shl.b32 %%r14, %%r14, 3;\n"     /* load_col = (tid & 3) * 8 (0,8,16,24) */
        "    mov.u64 %%rd3, smem_A;\n"
        "    mov.u64 %%rd4, smem_B;\n"
    );

    /* Zero all 32 accumulator registers */
    for (int i = 0; i < 32; i++) fprintf(f, "    mov.f32 %%d%d, 0f00000000;\n", i);

    /* Main K-tile loop: k_base (%r15) = 0; k_base < K; k_base += 32 */
    fprintf(f,
        "    mov.u32 %%r15, 0;\n"
        "L_K_LOOP:\n"
        "    setp.ge.u32 %%p0, %%r15, %%r2;\n"
        "    @%%p0 bra L_EPILOGUE;\n"
    );

    /* Cooperative load of smem_A (2 half-tiles: r_off = 0, 32) and smem_B (2 half-tiles: r_off = 0, 32) */
    for (int mat = 0; mat < 2; mat++) {
        const char *gbase = (mat == 0) ? "%rd1" : "%rd2";
        const char *sbase = (mat == 0) ? "%rd3" : "%rd4";
        const char *blk_r = (mat == 0) ? "%r4"  : "%r5";
        const char *dim_r = (mat == 0) ? "%r0"  : "%r1";
        for (int half = 0; half < 2; half++) {
            int tag = mat * 2 + half;
            fprintf(f,
                "    add.u32 %%r16, %%r13, %d;\n"          /* local_r = load_row0 + half*32 */
                "    add.u32 %%r17, %s, %%r16;\n"          /* global_r = blk_r + local_r */
                "    add.u32 %%r18, %%r15, %%r14;\n"       /* global_k = k_base + load_col */
                "    mul.lo.u32 %%r19, %%r16, 40;\n"
                "    add.u32 %%r19, %%r19, %%r14;\n"
                "    mul.wide.u32 %%rd5, %%r19, 2;\n"
                "    add.u64 %%rd5, %s, %%rd5;\n"          /* &smem[local_r * 40 + load_col] */
                "    add.u32 %%r20, %%r18, 8;\n"
                "    setp.lt.u32 %%p1, %%r17, %s;\n"       /* global_r < dim_r */
                "    setp.le.u32 %%p2, %%r20, %%r2;\n"     /* global_k + 8 <= K */
                "    and.pred %%p3, %%p1, %%p2;\n"
                "    @!%%p3 bra L_LD_SLOW_%d;\n"
                "    mul.wide.u32 %%rd6, %%r17, %%r2;\n"
                "    cvt.u64.u32 %%rd7, %%r18;\n"
                "    add.u64 %%rd6, %%rd6, %%rd7;\n"
                "    shl.b64 %%rd6, %%rd6, 1;\n"
                "    add.u64 %%rd6, %s, %%rd6;\n"
                "    ld.global.nc.v4.u32 {%%r21, %%r22, %%r23, %%r24}, [%%rd6];\n"
                "    st.shared.v4.u32 [%%rd5], {%%r21, %%r22, %%r23, %%r24};\n"
                "    bra L_LD_DONE_%d;\n"
                "L_LD_SLOW_%d:\n"
                "    mov.u32 %%r25, 0;\n"
                "L_LD_SLOOP_%d:\n"
                "    setp.ge.u32 %%p4, %%r25, 8;\n"
                "    @%%p4 bra L_LD_DONE_%d;\n"
                "    add.u32 %%r26, %%r18, %%r25;\n"
                "    setp.lt.u32 %%p5, %%r26, %%r2;\n"
                "    and.pred %%p5, %%p5, %%p1;\n"
                "    mov.b16 %%h0, 0;\n"
                "    @!%%p5 bra L_LD_SZ_%d;\n"
                "    mul.wide.u32 %%rd6, %%r17, %%r2;\n"
                "    cvt.u64.u32 %%rd7, %%r26;\n"
                "    add.u64 %%rd6, %%rd6, %%rd7;\n"
                "    shl.b64 %%rd6, %%rd6, 1;\n"
                "    add.u64 %%rd6, %s, %%rd6;\n"
                "    ld.global.nc.b16 %%h0, [%%rd6];\n"
                "L_LD_SZ_%d:\n"
                "    mul.wide.u32 %%rd7, %%r25, 2;\n"
                "    add.u64 %%rd7, %%rd5, %%rd7;\n"
                "    st.shared.b16 [%%rd7], %%h0;\n"
                "    add.u32 %%r25, %%r25, 1;\n"
                "    bra L_LD_SLOOP_%d;\n"
                "L_LD_DONE_%d:\n",
                half * 32, blk_r, sbase, dim_r, tag, gbase, tag, tag, tag, tag, tag, gbase, tag, tag, tag
            );
        }
    }

    fprintf(f, "    bar.sync 0;\n");

    /* 2 K-substeps (ks = 0, 16), each doing 2x4 = 8 mma.sync.aligned.m16n8k16 */
    for (int ks = 0; ks < 32; ks += 16) {
        /* Load A fragments for tm = 0..1 */
        for (int tm = 0; tm < 2; tm++) {
            fprintf(f,
                "    add.u32 %%r16, %%r8, %d;\n"           /* row0 = warp_m*32 + tm*16 + gid */
                "    add.u32 %%r16, %%r16, %%r10;\n"
                "    mul.lo.u32 %%r17, %%r16, 40;\n"
                "    add.u32 %%r17, %%r17, %%r12;\n"
                "    add.u32 %%r17, %%r17, %d;\n"
                "    mul.wide.u32 %%rd5, %%r17, 2;\n"
                "    add.u64 %%rd5, %%rd3, %%rd5;\n"
                "    ld.shared.b32 %%a%d, [%%rd5];\n"
                "    ld.shared.b32 %%a%d, [%%rd5 + 640];\n"   /* +8 rows * 80 B = 640 B */
                "    ld.shared.b32 %%a%d, [%%rd5 + 16];\n"    /* +8 bf16 = 16 B */
                "    ld.shared.b32 %%a%d, [%%rd5 + 656];\n",  /* +8 rows + 8 bf16 */
                tm * 16, ks, tm * 4 + 0, tm * 4 + 1, tm * 4 + 2, tm * 4 + 3
            );
        }
        /* Load B fragments for tn = 0..3 */
        for (int tn = 0; tn < 4; tn++) {
            fprintf(f,
                "    add.u32 %%r16, %%r9, %d;\n"           /* col = warp_n*32 + tn*8 + gid */
                "    add.u32 %%r16, %%r16, %%r10;\n"
                "    mul.lo.u32 %%r17, %%r16, 40;\n"
                "    add.u32 %%r17, %%r17, %%r12;\n"
                "    add.u32 %%r17, %%r17, %d;\n"
                "    mul.wide.u32 %%rd5, %%r17, 2;\n"
                "    add.u64 %%rd5, %%rd4, %%rd5;\n"
                "    ld.shared.b32 %%b%d, [%%rd5];\n"
                "    ld.shared.b32 %%b%d, [%%rd5 + 16];\n",   /* +8 bf16 = 16 B */
                tn * 8, ks, tn * 2 + 0, tn * 2 + 1
            );
        }
        /* 2 x 4 = 8 Tensor Core MMA instructions */
        for (int tm = 0; tm < 2; tm++) {
            for (int tn = 0; tn < 4; tn++) {
                int d = (tm * 4 + tn) * 4;
                fprintf(f,
                    "    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%%d%d, %%d%d, %%d%d, %%d%d}, {%%a%d, %%a%d, %%a%d, %%a%d}, "
                    "{%%b%d, %%b%d}, {%%d%d, %%d%d, %%d%d, %%d%d};\n",
                    d, d+1, d+2, d+3,
                    tm*4, tm*4+1, tm*4+2, tm*4+3,
                    tn*2, tn*2+1,
                    d, d+1, d+2, d+3
                );
            }
        }
    }

    fprintf(f,
        "    bar.sync 0;\n"
        "    add.u32 %%r15, %%r15, 32;\n"
        "    bra L_K_LOOP;\n\n"
        "L_EPILOGUE:\n"
    );

    /* Store 2x4 tiles (32 f32 accumulators) to C[M, N] with bounds checks */
    for (int tm = 0; tm < 2; tm++) {
        for (int tn = 0; tn < 4; tn++) {
            int d = (tm * 4 + tn) * 4;
            int id = tm * 4 + tn;
            fprintf(f,
                "    add.u32 %%r16, %%r4, %%r8;\n"
                "    add.u32 %%r16, %%r16, %d;\n"
                "    add.u32 %%r16, %%r16, %%r10;\n"       /* r0 */
                "    add.u32 %%r17, %%r16, 8;\n"           /* r1 = r0 + 8 */
                "    add.u32 %%r18, %%r5, %%r9;\n"
                "    add.u32 %%r18, %%r18, %d;\n"
                "    add.u32 %%r18, %%r18, %%r12;\n"       /* c0 */
                "    add.u32 %%r19, %%r18, 1;\n"           /* c1 = c0 + 1 */
                "    setp.lt.u32 %%p1, %%r16, %%r0;\n"     /* r0 < M */
                "    setp.lt.u32 %%p2, %%r17, %%r0;\n"     /* r1 < M */
                "    setp.lt.u32 %%p3, %%r18, %%r1;\n"     /* c0 < N */
                "    setp.lt.u32 %%p4, %%r19, %%r1;\n"     /* c1 < N */
                "    mul.wide.u32 %%rd5, %%r16, %%r1;\n"
                "    cvt.u64.u32 %%rd6, %%r18;\n"
                "    add.u64 %%rd5, %%rd5, %%rd6;\n"
                "    shl.b64 %%rd5, %%rd5, 2;\n"
                "    add.u64 %%rd5, %%rd0, %%rd5;\n"       /* &C[r0, c0] */
                "    and.pred %%p5, %%p1, %%p3;\n"
                "    @%%p5 st.global.f32 [%%rd5], %%d%d;\n"
                "    and.pred %%p5, %%p1, %%p4;\n"
                "    @%%p5 st.global.f32 [%%rd5 + 4], %%d%d;\n"
                "    mul.wide.u32 %%rd5, %%r17, %%r1;\n"
                "    add.u64 %%rd5, %%rd5, %%rd6;\n"
                "    shl.b64 %%rd5, %%rd5, 2;\n"
                "    add.u64 %%rd5, %%rd0, %%rd5;\n"       /* &C[r1, c0] */
                "    and.pred %%p5, %%p2, %%p3;\n"
                "    @%%p5 st.global.f32 [%%rd5], %%d%d;\n"
                "    and.pred %%p5, %%p2, %%p4;\n"
                "    @%%p5 st.global.f32 [%%rd5 + 4], %%d%d;\n"
                "    // end tile %d\n",
                tm * 16, tn * 8, d, d + 1, d + 2, d + 3, id
            );
        }
    }

    fprintf(f, "    ret;\n}\n");
    fclose(f);
    return true;
}

bool lat_emit_ptx_gemm_fp8(char **out_buf, size_t *out_len) {
    *out_buf = NULL;
    *out_len = 0;
    FILE *f = open_memstream(out_buf, out_len);
    if (!f) return false;

    /* C[M, N] (f32) = A[M, K] (FP8 e4m3 row-major) @ B[N, K]^T (FP8 e4m3 row-major)
     * Block tile: 64x64, BK=32, 128 threads (2x2 warps, each warp 32x32 = 2x4 m16n8k32 tiles).
     * Shared memory stride = 48 B per row (+16 B padding avoids bank conflicts). */
    fprintf(f,
        "// Generated by Lattice GPU Backend (zero-SDK PTX 8.4 FP8 e4m3 Tensor Core GEMM)\n"
        ".version 8.4\n"
        ".target sm_89\n"
        ".address_size 64\n\n"
        ".visible .entry lat_gemm_fp8(\n"
        "    .param .u64 p_C,\n"
        "    .param .u64 p_A,\n"
        "    .param .u64 p_B,\n"
        "    .param .u32 p_M,\n"
        "    .param .u32 p_N,\n"
        "    .param .u32 p_K\n"
        ")\n{\n"
        "    .shared .align 16 .b8 smem_A[3072];\n"  /* 64 * 48 bytes */
        "    .shared .align 16 .b8 smem_B[3072];\n"  /* 64 * 48 bytes */
        "    .reg .pred %%p<8>;\n"
        "    .reg .b32  %%r<32>;\n"
        "    .reg .u16  %%h<4>;\n"
        "    .reg .b32  %%a<8>;\n"
        "    .reg .b32  %%b<8>;\n"
        "    .reg .b64  %%rd<16>;\n"
        "    .reg .f32  %%d<32>;\n\n"
        "    ld.param.u64 %%rd0, [p_C];\n"
        "    ld.param.u64 %%rd1, [p_A];\n"
        "    ld.param.u64 %%rd2, [p_B];\n"
        "    ld.param.u32 %%r0,  [p_M];\n"
        "    ld.param.u32 %%r1,  [p_N];\n"
        "    ld.param.u32 %%r2,  [p_K];\n"
        "    mov.u32 %%r3, %%tid.x;\n"
        "    mov.u32 %%r4, %%ctaid.y;\n"
        "    shl.b32 %%r4, %%r4, 6;\n"       /* block_m = ctaid.y * 64 */
        "    mov.u32 %%r5, %%ctaid.x;\n"
        "    shl.b32 %%r5, %%r5, 6;\n"       /* block_n = ctaid.x * 64 */
        "    shr.u32 %%r6, %%r3, 5;\n"       /* warp 0..3 */
        "    and.b32 %%r7, %%r3, 31;\n"      /* lane 0..31 */
        "    shr.u32 %%r8, %%r6, 1;\n"
        "    shl.b32 %%r8, %%r8, 5;\n"       /* warp_m * 32 */
        "    and.b32 %%r9, %%r6, 1;\n"
        "    shl.b32 %%r9, %%r9, 5;\n"       /* warp_n * 32 */
        "    shr.u32 %%r10, %%r7, 2;\n"      /* gid 0..7 */
        "    and.b32 %%r11, %%r7, 3;\n"      /* tid4 0..3 */
        "    shl.b32 %%r12, %%r11, 2;\n"     /* tid4 * 4 (bytes for k) */
        "    shl.b32 %%r27, %%r11, 1;\n"     /* tid4 * 2 (cols for epilogue) */
        "    shr.u32 %%r13, %%r3, 1;\n"      /* load_row = tid >> 1 (0..63) */
        "    and.b32 %%r14, %%r3, 1;\n"
        "    shl.b32 %%r14, %%r14, 4;\n"     /* load_col = (tid & 1) * 16 (0, 16) */
        "    mov.u64 %%rd3, smem_A;\n"
        "    mov.u64 %%rd4, smem_B;\n"
    );

    for (int i = 0; i < 32; i++) fprintf(f, "    mov.f32 %%d%d, 0f00000000;\n", i);

    fprintf(f,
        "    mov.u32 %%r15, 0;\n"
        "L_K_LOOP:\n"
        "    setp.ge.u32 %%p0, %%r15, %%r2;\n"
        "    @%%p0 bra L_EPILOGUE;\n"
    );

    /* Cooperative load: 128 threads * 16 B = 2048 B = 64 x 32 bytes for each of A and B */
    for (int mat = 0; mat < 2; mat++) {
        const char *gbase = (mat == 0) ? "%rd1" : "%rd2";
        const char *sbase = (mat == 0) ? "%rd3" : "%rd4";
        const char *blk_r = (mat == 0) ? "%r4"  : "%r5";
        const char *dim_r = (mat == 0) ? "%r0"  : "%r1";
        fprintf(f,
            "    add.u32 %%r17, %s, %%r13;\n"          /* global_r = blk_r + load_row */
            "    add.u32 %%r18, %%r15, %%r14;\n"       /* global_k = k_base + load_col */
            "    mul.lo.u32 %%r19, %%r13, 48;\n"
            "    add.u32 %%r19, %%r19, %%r14;\n"
            "    cvt.u64.u32 %%rd5, %%r19;\n"
            "    add.u64 %%rd5, %s, %%rd5;\n"          /* &smem[load_row * 48 + load_col] */
            "    add.u32 %%r20, %%r18, 16;\n"
            "    setp.lt.u32 %%p1, %%r17, %s;\n"
            "    setp.le.u32 %%p2, %%r20, %%r2;\n"
            "    and.pred %%p3, %%p1, %%p2;\n"
            "    @!%%p3 bra L_FP8_SLOW_%d;\n"
            "    mul.wide.u32 %%rd6, %%r17, %%r2;\n"
            "    cvt.u64.u32 %%rd7, %%r18;\n"
            "    add.u64 %%rd6, %%rd6, %%rd7;\n"
            "    add.u64 %%rd6, %s, %%rd6;\n"
            "    ld.global.nc.v4.u32 {%%r21, %%r22, %%r23, %%r24}, [%%rd6];\n"
            "    st.shared.v4.u32 [%%rd5], {%%r21, %%r22, %%r23, %%r24};\n"
            "    bra L_FP8_DONE_%d;\n"
            "L_FP8_SLOW_%d:\n"
            "    mov.u32 %%r25, 0;\n"
            "L_FP8_SLOOP_%d:\n"
            "    setp.ge.u32 %%p4, %%r25, 16;\n"
            "    @%%p4 bra L_FP8_DONE_%d;\n"
            "    add.u32 %%r26, %%r18, %%r25;\n"
            "    setp.lt.u32 %%p5, %%r26, %%r2;\n"
            "    and.pred %%p5, %%p5, %%p1;\n"
            "    mov.u16 %%h0, 0;\n"
            "    @!%%p5 bra L_FP8_SZ_%d;\n"
            "    mul.wide.u32 %%rd6, %%r17, %%r2;\n"
            "    cvt.u64.u32 %%rd7, %%r26;\n"
            "    add.u64 %%rd6, %%rd6, %%rd7;\n"
            "    add.u64 %%rd6, %s, %%rd6;\n"
            "    ld.global.nc.u8 %%h0, [%%rd6];\n"
            "L_FP8_SZ_%d:\n"
            "    cvt.u64.u32 %%rd7, %%r25;\n"
            "    add.u64 %%rd7, %%rd5, %%rd7;\n"
            "    st.shared.u8 [%%rd7], %%h0;\n"
            "    add.u32 %%r25, %%r25, 1;\n"
            "    bra L_FP8_SLOOP_%d;\n"
            "L_FP8_DONE_%d:\n",
            blk_r, sbase, dim_r, mat, gbase, mat, mat, mat, mat, mat, gbase, mat, mat, mat
        );
    }

    fprintf(f, "    bar.sync 0;\n");

    for (int tm = 0; tm < 2; tm++) {
        fprintf(f,
            "    add.u32 %%r16, %%r8, %d;\n"
            "    add.u32 %%r16, %%r16, %%r10;\n"
            "    mul.lo.u32 %%r17, %%r16, 48;\n"
            "    add.u32 %%r17, %%r17, %%r12;\n"
            "    cvt.u64.u32 %%rd5, %%r17;\n"
            "    add.u64 %%rd5, %%rd3, %%rd5;\n"
            "    ld.shared.b32 %%a%d, [%%rd5];\n"
            "    ld.shared.b32 %%a%d, [%%rd5 + 384];\n"   /* +8 rows * 48 B */
            "    ld.shared.b32 %%a%d, [%%rd5 + 16];\n"    /* +16 fp8 bytes */
            "    ld.shared.b32 %%a%d, [%%rd5 + 400];\n",  /* +8 rows + 16 bytes */
            tm * 16, tm * 4 + 0, tm * 4 + 1, tm * 4 + 2, tm * 4 + 3
        );
    }
    for (int tn = 0; tn < 4; tn++) {
        fprintf(f,
            "    add.u32 %%r16, %%r9, %d;\n"
            "    add.u32 %%r16, %%r16, %%r10;\n"
            "    mul.lo.u32 %%r17, %%r16, 48;\n"
            "    add.u32 %%r17, %%r17, %%r12;\n"
            "    cvt.u64.u32 %%rd5, %%r17;\n"
            "    add.u64 %%rd5, %%rd4, %%rd5;\n"
            "    ld.shared.b32 %%b%d, [%%rd5];\n"
            "    ld.shared.b32 %%b%d, [%%rd5 + 16];\n",
            tn * 8, tn * 2 + 0, tn * 2 + 1
        );
    }
    for (int tm = 0; tm < 2; tm++) {
        for (int tn = 0; tn < 4; tn++) {
            int d = (tm * 4 + tn) * 4;
            fprintf(f,
                "    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                "{%%d%d, %%d%d, %%d%d, %%d%d}, {%%a%d, %%a%d, %%a%d, %%a%d}, "
                "{%%b%d, %%b%d}, {%%d%d, %%d%d, %%d%d, %%d%d};\n",
                d, d+1, d+2, d+3,
                tm*4, tm*4+1, tm*4+2, tm*4+3,
                tn*2, tn*2+1,
                d, d+1, d+2, d+3
            );
        }
    }

    fprintf(f,
        "    bar.sync 0;\n"
        "    add.u32 %%r15, %%r15, 32;\n"
        "    bra L_K_LOOP;\n\n"
        "L_EPILOGUE:\n"
    );

    for (int tm = 0; tm < 2; tm++) {
        for (int tn = 0; tn < 4; tn++) {
            int d = (tm * 4 + tn) * 4;
            fprintf(f,
                "    add.u32 %%r16, %%r4, %%r8;\n"
                "    add.u32 %%r16, %%r16, %d;\n"
                "    add.u32 %%r16, %%r16, %%r10;\n"
                "    add.u32 %%r17, %%r16, 8;\n"
                "    add.u32 %%r18, %%r5, %%r9;\n"
                "    add.u32 %%r18, %%r18, %d;\n"
                "    add.u32 %%r18, %%r18, %%r27;\n"
                "    add.u32 %%r19, %%r18, 1;\n"
                "    setp.lt.u32 %%p1, %%r16, %%r0;\n"
                "    setp.lt.u32 %%p2, %%r17, %%r0;\n"
                "    setp.lt.u32 %%p3, %%r18, %%r1;\n"
                "    setp.lt.u32 %%p4, %%r19, %%r1;\n"
                "    mul.wide.u32 %%rd5, %%r16, %%r1;\n"
                "    cvt.u64.u32 %%rd6, %%r18;\n"
                "    add.u64 %%rd5, %%rd5, %%rd6;\n"
                "    shl.b64 %%rd5, %%rd5, 2;\n"
                "    add.u64 %%rd5, %%rd0, %%rd5;\n"
                "    and.pred %%p5, %%p1, %%p3;\n"
                "    @%%p5 st.global.f32 [%%rd5], %%d%d;\n"
                "    and.pred %%p5, %%p1, %%p4;\n"
                "    @%%p5 st.global.f32 [%%rd5 + 4], %%d%d;\n"
                "    mul.wide.u32 %%rd5, %%r17, %%r1;\n"
                "    add.u64 %%rd5, %%rd5, %%rd6;\n"
                "    shl.b64 %%rd5, %%rd5, 2;\n"
                "    add.u64 %%rd5, %%rd0, %%rd5;\n"
                "    and.pred %%p5, %%p2, %%p3;\n"
                "    @%%p5 st.global.f32 [%%rd5], %%d%d;\n"
                "    and.pred %%p5, %%p2, %%p4;\n"
                "    @%%p5 st.global.f32 [%%rd5 + 4], %%d%d;\n",
                tm * 16, tn * 8, d, d + 1, d + 2, d + 3
            );
        }
    }

    fprintf(f, "    ret;\n}\n");
    fclose(f);
    return true;
}

bool lat_emit_ptx_rmsnorm(char **out_buf, size_t *out_len) {
    *out_buf = NULL;
    *out_len = 0;
    FILE *f = open_memstream(out_buf, out_len);
    if (!f) return false;

    /* 1 block (256 threads = 8 warps) per row: out[r, c] = in[r, c] * rsqrt(mean(in[r]^2) + eps) * weight[c] */
    fprintf(f,
        "// Generated by Lattice GPU Backend (zero-SDK PTX 7.0 Fused RMSNorm: shfl.sync + .shared)\n"
        ".version 7.0\n"
        ".target sm_75\n"
        ".address_size 64\n\n"
        ".visible .entry lat_rmsnorm_f32(\n"
        "    .param .u64 p_out,\n"
        "    .param .u64 p_in,\n"
        "    .param .u64 p_w,\n"
        "    .param .u32 p_cols,\n"
        "    .param .f32 p_eps\n"
        ")\n{\n"
        "    .shared .align 4 .f32 smem[8];\n"
        "    .reg .pred %%p<4>;\n"
        "    .reg .b32  %%r<12>;\n"
        "    .reg .b64  %%rd<10>;\n"
        "    .reg .f32  %%f<10>;\n\n"
        "    ld.param.u64 %%rd0, [p_out];\n"
        "    ld.param.u64 %%rd1, [p_in];\n"
        "    ld.param.u64 %%rd2, [p_w];\n"
        "    ld.param.u32 %%r0,  [p_cols];\n"
        "    ld.param.f32 %%f0,  [p_eps];\n"
        "    mov.u32 %%r1, %%tid.x;\n"
        "    mov.u32 %%r2, %%ctaid.x;\n"       /* row */
        "    mov.u32 %%r3, %%ntid.x;\n"        /* 256 */
        "    mul.wide.u32 %%rd3, %%r2, %%r0;\n"
        "    shl.b64 %%rd3, %%rd3, 2;\n"       /* row_byte_off */
        "    add.u64 %%rd0, %%rd0, %%rd3;\n"   /* out_row */
        "    add.u64 %%rd1, %%rd1, %%rd3;\n"   /* in_row */
        "    mov.f32 %%f1, 0f00000000;\n"      /* sum_sq */
        "    mov.u32 %%r4, %%r1;\n"
        "L_SUM:\n"
        "    setp.ge.u32 %%p0, %%r4, %%r0;\n"
        "    @%%p0 bra L_RED;\n"
        "    mul.wide.u32 %%rd4, %%r4, 4;\n"
        "    add.u64 %%rd5, %%rd1, %%rd4;\n"
        "    ld.global.nc.f32 %%f2, [%%rd5];\n"
        "    fma.rn.f32 %%f1, %%f2, %%f2, %%f1;\n"
        "    add.u32 %%r4, %%r4, %%r3;\n"
        "    bra L_SUM;\n"
        "L_RED:\n"
        "    shfl.sync.bfly.b32 %%f3, %%f1, 16, 31, 0xffffffff; add.f32 %%f1, %%f1, %%f3;\n"
        "    shfl.sync.bfly.b32 %%f3, %%f1, 8,  31, 0xffffffff; add.f32 %%f1, %%f1, %%f3;\n"
        "    shfl.sync.bfly.b32 %%f3, %%f1, 4,  31, 0xffffffff; add.f32 %%f1, %%f1, %%f3;\n"
        "    shfl.sync.bfly.b32 %%f3, %%f1, 2,  31, 0xffffffff; add.f32 %%f1, %%f1, %%f3;\n"
        "    shfl.sync.bfly.b32 %%f3, %%f1, 1,  31, 0xffffffff; add.f32 %%f1, %%f1, %%f3;\n"
        "    and.b32 %%r5, %%r1, 31;\n"        /* lane */
        "    shr.u32 %%r6, %%r1, 5;\n"         /* warp 0..7 */
        "    mov.u64 %%rd6, smem;\n"
        "    setp.eq.u32 %%p1, %%r5, 0;\n"
        "    mul.wide.u32 %%rd7, %%r6, 4;\n"
        "    add.u64 %%rd7, %%rd6, %%rd7;\n"
        "    @%%p1 st.shared.f32 [%%rd7], %%f1;\n"
        "    bar.sync 0;\n"
        "    setp.eq.u32 %%p2, %%r6, 0;\n"
        "    @!%%p2 bra L_BCAST;\n"
        "    setp.lt.u32 %%p3, %%r5, 8;\n"
        "    mov.f32 %%f1, 0f00000000;\n"
        "    mul.wide.u32 %%rd7, %%r5, 4;\n"
        "    add.u64 %%rd7, %%rd6, %%rd7;\n"
        "    @%%p3 ld.shared.f32 %%f1, [%%rd7];\n"
        "    shfl.sync.bfly.b32 %%f3, %%f1, 4, 31, 0xffffffff; add.f32 %%f1, %%f1, %%f3;\n"
        "    shfl.sync.bfly.b32 %%f3, %%f1, 2, 31, 0xffffffff; add.f32 %%f1, %%f1, %%f3;\n"
        "    shfl.sync.bfly.b32 %%f3, %%f1, 1, 31, 0xffffffff; add.f32 %%f1, %%f1, %%f3;\n"
        "    setp.eq.u32 %%p3, %%r1, 0;\n"
        "    @!%%p3 bra L_BCAST;\n"
        "    cvt.rn.f32.u32 %%f4, %%r0;\n"
        "    div.approx.f32 %%f1, %%f1, %%f4;\n"
        "    add.f32 %%f1, %%f1, %%f0;\n"
        "    rsqrt.approx.f32 %%f1, %%f1;\n"
        "    st.shared.f32 [%%rd6], %%f1;\n"
        "L_BCAST:\n"
        "    bar.sync 0;\n"
        "    ld.shared.f32 %%f5, [%%rd6];\n"   /* inv_rms */
        "    mov.u32 %%r4, %%r1;\n"
        "L_OUT:\n"
        "    setp.ge.u32 %%p0, %%r4, %%r0;\n"
        "    @%%p0 bra L_EXIT;\n"
        "    mul.wide.u32 %%rd4, %%r4, 4;\n"
        "    add.u64 %%rd5, %%rd1, %%rd4;\n"
        "    ld.global.nc.f32 %%f2, [%%rd5];\n"
        "    add.u64 %%rd5, %%rd2, %%rd4;\n"
        "    ld.global.nc.f32 %%f3, [%%rd5];\n"
        "    mul.f32 %%f2, %%f2, %%f5;\n"
        "    mul.f32 %%f2, %%f2, %%f3;\n"
        "    add.u64 %%rd5, %%rd0, %%rd4;\n"
        "    st.global.f32 [%%rd5], %%f2;\n"
        "    add.u32 %%r4, %%r4, %%r3;\n"
        "    bra L_OUT;\n"
        "L_EXIT:\n"
        "    ret;\n}\n"
    );
    fclose(f);
    return true;
}

bool lat_emit_ptx_softmax(char **out_buf, size_t *out_len) {
    *out_buf = NULL;
    *out_len = 0;
    FILE *f = open_memstream(out_buf, out_len);
    if (!f) return false;

    /* 1 block (256 threads = 8 warps) per row: out[r, c] = exp(in[r, c] - max) / sum(exp) */
    fprintf(f,
        "// Generated by Lattice GPU Backend (zero-SDK PTX 7.0 Fused Softmax: shfl.sync + .shared)\n"
        ".version 7.0\n"
        ".target sm_75\n"
        ".address_size 64\n\n"
        ".visible .entry lat_softmax_f32(\n"
        "    .param .u64 p_out,\n"
        "    .param .u64 p_in,\n"
        "    .param .u32 p_cols\n"
        ")\n{\n"
        "    .shared .align 4 .f32 smem[8];\n"
        "    .reg .pred %%p<4>;\n"
        "    .reg .b32  %%r<12>;\n"
        "    .reg .b64  %%rd<10>;\n"
        "    .reg .f32  %%f<10>;\n\n"
        "    ld.param.u64 %%rd0, [p_out];\n"
        "    ld.param.u64 %%rd1, [p_in];\n"
        "    ld.param.u32 %%r0,  [p_cols];\n"
        "    mov.u32 %%r1, %%tid.x;\n"
        "    mov.u32 %%r2, %%ctaid.x;\n"
        "    mov.u32 %%r3, %%ntid.x;\n"
        "    mul.wide.u32 %%rd3, %%r2, %%r0;\n"
        "    shl.b64 %%rd3, %%rd3, 2;\n"
        "    add.u64 %%rd0, %%rd0, %%rd3;\n"
        "    add.u64 %%rd1, %%rd1, %%rd3;\n"
        "    and.b32 %%r5, %%r1, 31;\n"
        "    shr.u32 %%r6, %%r1, 5;\n"
        "    mov.u64 %%rd6, smem;\n"
        "    setp.eq.u32 %%p1, %%r5, 0;\n"
        "    setp.eq.u32 %%p2, %%r6, 0;\n"
        /* Pass 1: row max */
        "    mov.f32 %%f1, 0fFF800000;\n"      /* -inf */
        "    mov.u32 %%r4, %%r1;\n"
        "L_MAX:\n"
        "    setp.ge.u32 %%p0, %%r4, %%r0;\n"
        "    @%%p0 bra L_MAX_RED;\n"
        "    mul.wide.u32 %%rd4, %%r4, 4;\n"
        "    add.u64 %%rd5, %%rd1, %%rd4;\n"
        "    ld.global.nc.f32 %%f2, [%%rd5];\n"
        "    max.f32 %%f1, %%f1, %%f2;\n"
        "    add.u32 %%r4, %%r4, %%r3;\n"
        "    bra L_MAX;\n"
        "L_MAX_RED:\n"
        "    shfl.sync.bfly.b32 %%f3, %%f1, 16, 31, 0xffffffff; max.f32 %%f1, %%f1, %%f3;\n"
        "    shfl.sync.bfly.b32 %%f3, %%f1, 8,  31, 0xffffffff; max.f32 %%f1, %%f1, %%f3;\n"
        "    shfl.sync.bfly.b32 %%f3, %%f1, 4,  31, 0xffffffff; max.f32 %%f1, %%f1, %%f3;\n"
        "    shfl.sync.bfly.b32 %%f3, %%f1, 2,  31, 0xffffffff; max.f32 %%f1, %%f1, %%f3;\n"
        "    shfl.sync.bfly.b32 %%f3, %%f1, 1,  31, 0xffffffff; max.f32 %%f1, %%f1, %%f3;\n"
        "    mul.wide.u32 %%rd7, %%r6, 4;\n"
        "    add.u64 %%rd7, %%rd6, %%rd7;\n"
        "    @%%p1 st.shared.f32 [%%rd7], %%f1;\n"
        "    bar.sync 0;\n"
        "    @!%%p2 bra L_MAX_BC;\n"
        "    setp.lt.u32 %%p3, %%r5, 8;\n"
        "    mov.f32 %%f1, 0fFF800000;\n"
        "    mul.wide.u32 %%rd7, %%r5, 4;\n"
        "    add.u64 %%rd7, %%rd6, %%rd7;\n"
        "    @%%p3 ld.shared.f32 %%f1, [%%rd7];\n"
        "    shfl.sync.bfly.b32 %%f3, %%f1, 4, 31, 0xffffffff; max.f32 %%f1, %%f1, %%f3;\n"
        "    shfl.sync.bfly.b32 %%f3, %%f1, 2, 31, 0xffffffff; max.f32 %%f1, %%f1, %%f3;\n"
        "    shfl.sync.bfly.b32 %%f3, %%f1, 1, 31, 0xffffffff; max.f32 %%f1, %%f1, %%f3;\n"
        "    setp.eq.u32 %%p3, %%r1, 0;\n"
        "    @%%p3 st.shared.f32 [%%rd6], %%f1;\n"
        "L_MAX_BC:\n"
        "    bar.sync 0;\n"
        "    ld.shared.f32 %%f5, [%%rd6];\n"   /* row_max */
        "    bar.sync 0;\n"
        /* Pass 2: sum(exp(x - row_max)) using ex2.approx.f32((x - row_max) * LOG2E) */
        "    mov.f32 %%f6, 0f3FB8AA3B;\n"      /* log2(e) = 1.44269504089 */
        "    mov.f32 %%f1, 0f00000000;\n"
        "    mov.u32 %%r4, %%r1;\n"
        "L_EXP:\n"
        "    setp.ge.u32 %%p0, %%r4, %%r0;\n"
        "    @%%p0 bra L_EXP_RED;\n"
        "    mul.wide.u32 %%rd4, %%r4, 4;\n"
        "    add.u64 %%rd5, %%rd1, %%rd4;\n"
        "    ld.global.nc.f32 %%f2, [%%rd5];\n"
        "    sub.f32 %%f2, %%f2, %%f5;\n"
        "    mul.f32 %%f2, %%f2, %%f6;\n"
        "    ex2.approx.f32 %%f2, %%f2;\n"
        "    add.u64 %%rd5, %%rd0, %%rd4;\n"
        "    st.global.f32 [%%rd5], %%f2;\n"   /* cache exp in out[] */
        "    add.f32 %%f1, %%f1, %%f2;\n"
        "    add.u32 %%r4, %%r4, %%r3;\n"
        "    bra L_EXP;\n"
        "L_EXP_RED:\n"
        "    shfl.sync.bfly.b32 %%f3, %%f1, 16, 31, 0xffffffff; add.f32 %%f1, %%f1, %%f3;\n"
        "    shfl.sync.bfly.b32 %%f3, %%f1, 8,  31, 0xffffffff; add.f32 %%f1, %%f1, %%f3;\n"
        "    shfl.sync.bfly.b32 %%f3, %%f1, 4,  31, 0xffffffff; add.f32 %%f1, %%f1, %%f3;\n"
        "    shfl.sync.bfly.b32 %%f3, %%f1, 2,  31, 0xffffffff; add.f32 %%f1, %%f1, %%f3;\n"
        "    shfl.sync.bfly.b32 %%f3, %%f1, 1,  31, 0xffffffff; add.f32 %%f1, %%f1, %%f3;\n"
        "    mul.wide.u32 %%rd7, %%r6, 4;\n"
        "    add.u64 %%rd7, %%rd6, %%rd7;\n"
        "    @%%p1 st.shared.f32 [%%rd7], %%f1;\n"
        "    bar.sync 0;\n"
        "    @!%%p2 bra L_SUM_BC;\n"
        "    setp.lt.u32 %%p3, %%r5, 8;\n"
        "    mov.f32 %%f1, 0f00000000;\n"
        "    mul.wide.u32 %%rd7, %%r5, 4;\n"
        "    add.u64 %%rd7, %%rd6, %%rd7;\n"
        "    @%%p3 ld.shared.f32 %%f1, [%%rd7];\n"
        "    shfl.sync.bfly.b32 %%f3, %%f1, 4, 31, 0xffffffff; add.f32 %%f1, %%f1, %%f3;\n"
        "    shfl.sync.bfly.b32 %%f3, %%f1, 2, 31, 0xffffffff; add.f32 %%f1, %%f1, %%f3;\n"
        "    shfl.sync.bfly.b32 %%f3, %%f1, 1, 31, 0xffffffff; add.f32 %%f1, %%f1, %%f3;\n"
        "    setp.eq.u32 %%p3, %%r1, 0;\n"
        "    @!%%p3 bra L_SUM_BC;\n"
        "    rcp.approx.f32 %%f1, %%f1;\n"
        "    st.shared.f32 [%%rd6], %%f1;\n"
        "L_SUM_BC:\n"
        "    bar.sync 0;\n"
        "    ld.shared.f32 %%f7, [%%rd6];\n"   /* inv_sum */
        "    mov.u32 %%r4, %%r1;\n"
        "L_NORM:\n"
        "    setp.ge.u32 %%p0, %%r4, %%r0;\n"
        "    @%%p0 bra L_EXIT;\n"
        "    mul.wide.u32 %%rd4, %%r4, 4;\n"
        "    add.u64 %%rd5, %%rd0, %%rd4;\n"
        "    ld.global.f32 %%f2, [%%rd5];\n"
        "    mul.f32 %%f2, %%f2, %%f7;\n"
        "    st.global.f32 [%%rd5], %%f2;\n"
        "    add.u32 %%r4, %%r4, %%r3;\n"
        "    bra L_NORM;\n"
        "L_EXIT:\n"
        "    ret;\n}\n"
    );
    fclose(f);
    return true;
}

/* ============================================================================
 * Multi-Language Shader Emitter: WGSL, GLSL 450, Apple Metal MSL, DirectX HLSL
 * Supports Compute, Vertex, and Fragment stages from the same LatLowered IR.
 * ============================================================================ */
typedef enum { SH_WGSL = 0, SH_GLSL = 1, SH_MSL = 2, SH_HLSL = 3 } ShLang;
typedef enum { ST_COMP = 0, ST_VERT = 1, ST_FRAG = 2 } ShStage;

static void fmt_f32_lit(char *buf, size_t sz, float v, bool suffix_f) {
    snprintf(buf, sz, "%.9g", (double)v);
    if (!strchr(buf, '.') && !strchr(buf, 'e') && !strchr(buf, 'E')) {
        size_t n = strlen(buf);
        if (n + 3 < sz) { buf[n] = '.'; buf[n + 1] = '0'; buf[n + 2] = '\0'; }
    }
    if (suffix_f) {
        size_t n = strlen(buf);
        if (n + 2 < sz) { buf[n] = 'f'; buf[n + 1] = '\0'; }
    }
}

/*
 * Non-finite constants: %g prints "inf"/"nan", which no shading language parses, so
 * rebuild the value from its IEEE-754 bits instead.
 */
static void emit_f32_const_stmt(FILE *f, ShLang lang, float v, int i, const char *ind) {
    if (isfinite(v)) {
        char lit[48];
        fmt_f32_lit(lit, sizeof(lit), v, lang != SH_WGSL);
        if (lang == SH_WGSL) fprintf(f, "%slet v%d: f32 = %s;\n", ind, i, lit);
        else fprintf(f, "%sfloat v%d = %s;\n", ind, i, lit);
        return;
    }
    uint32_t bits;
    memcpy(&bits, &v, 4);
    switch (lang) {
        case SH_WGSL:
            /* A const-expression that evaluates to inf/NaN is a WGSL shader-creation error,
             * so route the bits through a runtime `let` before the bitcast. */
            fprintf(f, "%slet v%d_bits: u32 = 0x%08xu;\n", ind, i, bits);
            fprintf(f, "%slet v%d: f32 = bitcast<f32>(v%d_bits);\n", ind, i, i);
            break;
        case SH_GLSL: fprintf(f, "%sfloat v%d = uintBitsToFloat(0x%08xu);\n", ind, i, bits); break;
        case SH_MSL:  fprintf(f, "%sfloat v%d = as_type<float>(0x%08xu);\n", ind, i, bits); break;
        case SH_HLSL: fprintf(f, "%sfloat v%d = asfloat(0x%08xu);\n", ind, i, bits); break;
    }
}

/*
 * ROUND_SAT: the value a store + reload of the integer field yields (round_saturate_to_field_type).
 * NaN -> 0 is tested on the bits, since WGSL and Metal/fast-math compilers may fold x != x and
 * isnan() away; it happens first because clamp() and float->int conversions are not defined on
 * NaN. Clamp to the field range, round half to even (WGSL round, GLSL roundEven, MSL rint, HLSL
 * round all tie to even), then go through int so the result is +0, never -0. For i32 the range
 * top 2^31 (what INT32_MAX reads back as) does not fit the int conversion, which is undefined out
 * of range in GLSL/MSL/HLSL, so the round trip clamps one ulp lower (2147483520) and a select
 * yields 2^31 for x >= 2^31. No mul/add here, so `precise` is not needed.
 */
static void emit_round_sat_text(FILE *f, ShLang lang, const LatInst *ins, int i, const char *ind) {
    LatScalarType ft = (LatScalarType)ins->arg1;
    int a = ins->arg0;
    if (ft == LAT_TYPE_F32) {
        if (lang == SH_WGSL) fprintf(f, "%slet v%d: f32 = v%d;\n", ind, i, a);
        else fprintf(f, "%sfloat v%d = v%d;\n", ind, i, a);
        return;
    }
    float lo, hi;
    lat_field_type_range(ft, &lo, &hi);
    bool top_overflows = (ft == LAT_TYPE_I32);
    float cvt_hi = top_overflows ? nextafterf(hi, 0.0f) : hi;
    char lo_s[48], hi_s[48], cvt_hi_s[48], rt[256];
    fmt_f32_lit(lo_s, sizeof(lo_s), lo, lang != SH_WGSL);
    fmt_f32_lit(hi_s, sizeof(hi_s), hi, lang != SH_WGSL);
    fmt_f32_lit(cvt_hi_s, sizeof(cvt_hi_s), cvt_hi, lang != SH_WGSL);
    /* v<i>_nn: the input with NaN -> 0; rt: the clamp + round + int round trip of v<i>_nn */
    switch (lang) {
        case SH_WGSL:
            fprintf(f, "%slet v%d_nn: f32 = select(v%d, 0.0, (bitcast<u32>(v%d) & 0x7fffffffu) > 0x7f800000u);\n",
                    ind, i, a, a);
            snprintf(rt, sizeof(rt), "f32(i32(round(clamp(v%d_nn, %s, %s))))", i, lo_s, cvt_hi_s);
            break;
        case SH_GLSL:
            fprintf(f, "%sfloat v%d_nn = ((floatBitsToUint(v%d) & 0x7fffffffu) > 0x7f800000u) ? 0.0f : v%d;\n",
                    ind, i, a, a);
            snprintf(rt, sizeof(rt), "float(int(roundEven(clamp(v%d_nn, %s, %s))))", i, lo_s, cvt_hi_s);
            break;
        case SH_MSL:
            fprintf(f, "%sfloat v%d_nn = ((as_type<uint>(v%d) & 0x7fffffffu) > 0x7f800000u) ? 0.0f : v%d;\n",
                    ind, i, a, a);
            snprintf(rt, sizeof(rt), "float(int(rint(clamp(v%d_nn, %s, %s))))", i, lo_s, cvt_hi_s);
            break;
        case SH_HLSL:
            fprintf(f, "%sfloat v%d_nn = ((asuint(v%d) & 0x7fffffffu) > 0x7f800000u) ? 0.0f : v%d;\n",
                    ind, i, a, a);
            snprintf(rt, sizeof(rt), "(float)(int)round(clamp(v%d_nn, %s, %s))", i, lo_s, cvt_hi_s);
            break;
    }
    if (!top_overflows) {
        if (lang == SH_WGSL) fprintf(f, "%slet v%d: f32 = %s;\n", ind, i, rt);
        else fprintf(f, "%sfloat v%d = %s;\n", ind, i, rt);
    } else if (lang == SH_WGSL) {
        fprintf(f, "%slet v%d: f32 = select(%s, %s, v%d_nn >= %s);\n", ind, i, rt, hi_s, i, hi_s);
    } else {
        fprintf(f, "%sfloat v%d = (v%d_nn >= %s) ? %s : %s;\n", ind, i, i, hi_s, hi_s, rt);
    }
}

/*
 * How a text shader keeps the driver from contracting a*b+c into an FMA under `fma = off`:
 *   SH_CONTRACT_PRECISE  GLSL/HLSL declare arithmetic results `precise`.
 *   SH_CONTRACT_GUARD    WGSL has no such qualifier and naga emits no NoContraction (wgpu on
 *                        NVIDIA Vulkan fuses a*s+b), so every product goes through
 *                        bitcast<f32>(bitcast<u32>(a * b) ^ pc.fma_guard). The host sets
 *                        fma_guard = 0, but no compiler can know a uniform's value, so the add
 *                        sees an opaque integer result instead of a product it could fuse.
 *                        (Measured: a bare bitcast round trip, `var`, private/`select`
 *                        temporaries or `+ 0.0` are all folded away and still fuse.)
 *   SH_CONTRACT_ALLOW    `fma = on`, or MSL (which uses `#pragma METAL fp contract(off)`).
 */
typedef enum { SH_CONTRACT_ALLOW, SH_CONTRACT_PRECISE, SH_CONTRACT_GUARD } ShContract;

static ShContract sh_contract_mode(ShLang lang, const LatPlan *pl) {
    if (pl->fma) return SH_CONTRACT_ALLOW;
    if (lang == SH_GLSL || lang == SH_HLSL) return SH_CONTRACT_PRECISE;
    if (lang == SH_WGSL) return SH_CONTRACT_GUARD;
    return SH_CONTRACT_ALLOW;
}

static void emit_ssa_stmt_text(FILE *f, ShLang lang, const LatInst *ins, int i, const char *ind,
                               ShContract contract) {
    const char *fdecl = (lang == SH_WGSL) ? "let" : "float";
    const char *bdecl = (lang == SH_WGSL) ? "let" : "bool";
    const char *adecl = (contract == SH_CONTRACT_PRECISE) ? "precise float" : fdecl;
    const char *fma_fn = (lang == SH_HLSL) ? "mad" : "fma";
    switch (ins->op) {
        case LAT_OP_CONST_F32:
            emit_f32_const_stmt(f, lang, ins->imm_f32, i, ind);
            break;
        case LAT_OP_LOAD_SCALAR:
            fprintf(f, "%s%s v%d = pc.s%d;\n", ind, fdecl, i, ins->arg0);
            break;
        case LAT_OP_ADD: fprintf(f, "%s%s v%d = v%d + v%d;\n", ind, adecl, i, ins->arg0, ins->arg1); break;
        case LAT_OP_SUB: fprintf(f, "%s%s v%d = v%d - v%d;\n", ind, adecl, i, ins->arg0, ins->arg1); break;
        case LAT_OP_MUL:
            if (contract == SH_CONTRACT_GUARD) {
                fprintf(f, "%slet v%d = bitcast<f32>(bitcast<u32>(v%d * v%d) ^ pc.fma_guard);\n",
                        ind, i, ins->arg0, ins->arg1);
            } else {
                fprintf(f, "%s%s v%d = v%d * v%d;\n", ind, adecl, i, ins->arg0, ins->arg1);
            }
            break;
        case LAT_OP_DIV: fprintf(f, "%s%s v%d = v%d / v%d;\n", ind, adecl, i, ins->arg0, ins->arg1); break;
        case LAT_OP_MIN: fprintf(f, "%s%s v%d = min(v%d, v%d);\n", ind, fdecl, i, ins->arg0, ins->arg1); break;
        case LAT_OP_MAX: fprintf(f, "%s%s v%d = max(v%d, v%d);\n", ind, fdecl, i, ins->arg0, ins->arg1); break;
        case LAT_OP_NEG: fprintf(f, "%s%s v%d = -v%d;\n", ind, fdecl, i, ins->arg0); break;
        case LAT_OP_ABS: fprintf(f, "%s%s v%d = abs(v%d);\n", ind, fdecl, i, ins->arg0); break;
        case LAT_OP_SQRT: fprintf(f, "%s%s v%d = sqrt(v%d);\n", ind, fdecl, i, ins->arg0); break;
        case LAT_OP_FMA: fprintf(f, "%s%s v%d = %s(v%d, v%d, v%d);\n", ind, fdecl, i, fma_fn, ins->arg0, ins->arg1, ins->arg2); break;
        case LAT_OP_CMP: {
            const char *op = (ins->arg2 == LAT_CMP_LE) ? "<=" : (ins->arg2 == LAT_CMP_GT) ? ">" :
                             (ins->arg2 == LAT_CMP_GE) ? ">=" : "<";
            fprintf(f, "%s%s v%d = (v%d %s v%d);\n", ind, bdecl, i, ins->arg0, op, ins->arg1);
            break;
        }
        case LAT_OP_MASK_AND: fprintf(f, "%s%s v%d = (v%d && v%d);\n", ind, bdecl, i, ins->arg0, ins->arg1); break;
        case LAT_OP_MASK_OR:  fprintf(f, "%s%s v%d = (v%d || v%d);\n", ind, bdecl, i, ins->arg0, ins->arg1); break;
        case LAT_OP_ROUND_SAT: emit_round_sat_text(f, lang, ins, i, ind); break;
        default: break;
    }
}

/* ---- Non-f32 (u8/u16/i16/i32) table fields in the text shader languages ----------------
 *
 * Compute buffers: i32 is a plain int array everywhere. u8/u16/i16 keep the CPU column layout
 * (tightly packed, little-endian) but are accessed per language:
 *   GLSL  native uint8_t/uint16_t/int16_t arrays (GL_EXT_shader_8bit/16bit_storage)
 *   MSL   native uchar/ushort/short device pointers
 *   WGSL  array<u32> words (no 8/16-bit storage types); stores are atomicAnd + atomicOr on an
 *         array<atomic<u32>>, so invocations sharing a word never race (each owns its bits)
 *   HLSL  (RW)ByteAddressBuffer words with InterlockedAnd + InterlockedOr stores (no SM 6.2
 *         16-bit types or 8-bit types needed)
 * A packed field that is also written is read with an atomic load (atomicLoad /
 * InterlockedOr(.., 0)) since neighbouring invocations update the same word.
 * Graphics stages pass non-f32 fields as 32-bit integers (uint for u8/u16, int for i16/i32),
 * flat-interpolated.
 */
static bool sh_field_narrow(LatScalarType t) {
    return t == LAT_TYPE_U8 || t == LAT_TYPE_U16 || t == LAT_TYPE_I16;
}

static const char *sh_int_type(ShLang lang, LatScalarType t) {
    bool u = (t == LAT_TYPE_U8 || t == LAT_TYPE_U16);
    if (lang == SH_WGSL) return u ? "u32" : "i32";
    return u ? "uint" : "int";
}

/* Stage-interface / buffer value type name for a field */
static const char *sh_iface_type(ShLang lang, LatScalarType t) {
    if (t == LAT_TYPE_F32) return (lang == SH_WGSL) ? "f32" : "float";
    return sh_int_type(lang, t);
}

/* Integer -> f32 expression */
static void sh_to_float(char *buf, size_t sz, ShLang lang, const char *e) {
    if (lang == SH_WGSL) snprintf(buf, sz, "f32(%s)", e);
    else if (lang == SH_HLSL) snprintf(buf, sz, "(float)(%s)", e);
    else snprintf(buf, sz, "float(%s)", e);
}

/*
 * Declares `st<id>` (i32 / int) = the integer a store of v<src> to a field of type ft writes
 * (round_saturate_to_field_type): NaN -> 0 (tested on the bits, see emit_round_sat_text),
 * clamp to lat_field_type_range in the float domain, round half to even, convert. If the i32
 * upper bound rounds to 2^31 the conversion is guarded so it only sees in-range values.
 */
static void emit_store_conv_text(FILE *f, ShLang lang, LatScalarType ft, int src, int id, const char *ind) {
    float lo, hi;
    lat_field_type_range(ft, &lo, &hi);
    char lo_s[48], hi_s[48];
    fmt_f32_lit(lo_s, sizeof(lo_s), lo, lang != SH_WGSL);
    fmt_f32_lit(hi_s, sizeof(hi_s), hi, lang != SH_WGSL);
    bool guard = (ft == LAT_TYPE_I32 && hi >= 2147483648.0f);
    switch (lang) {
        case SH_WGSL:
            fprintf(f, "%slet st%d_nn: f32 = select(v%d, 0.0, (bitcast<u32>(v%d) & 0x7fffffffu) > 0x7f800000u);\n",
                    ind, id, src, src);
            fprintf(f, "%slet st%d_r: f32 = round(clamp(st%d_nn, %s, %s));\n", ind, id, id, lo_s, hi_s);
            if (guard) fprintf(f, "%slet st%d: i32 = select(i32(min(st%d_r, 2147483520.0)), 2147483647, st%d_r >= 2147483648.0);\n",
                               ind, id, id, id);
            else fprintf(f, "%slet st%d: i32 = i32(st%d_r);\n", ind, id, id);
            break;
        case SH_GLSL:
        case SH_MSL:
        case SH_HLSL: {
            const char *bits = (lang == SH_GLSL) ? "floatBitsToUint" : (lang == SH_MSL) ? "as_type<uint>" : "asuint";
            const char *rnd = (lang == SH_GLSL) ? "roundEven" : (lang == SH_MSL) ? "rint" : "round";
            const char *cvt = (lang == SH_HLSL) ? "(int)" : "int";
            fprintf(f, "%sfloat st%d_nn = ((%s(v%d) & 0x7fffffffu) > 0x7f800000u) ? 0.0f : v%d;\n",
                    ind, id, bits, src, src);
            fprintf(f, "%sfloat st%d_r = %s(clamp(st%d_nn, %s, %s));\n", ind, id, rnd, id, lo_s, hi_s);
            if (guard) fprintf(f, "%sint st%d = (st%d_r >= 2147483648.0f) ? 2147483647 : %s(min(st%d_r, 2147483520.0f));\n",
                               ind, id, id, cvt, id);
            else fprintf(f, "%sint st%d = %s(st%d_r);\n", ind, id, cvt, id);
            break;
        }
    }
}

/* Packed (WGSL / HLSL) word index or byte address, bit shift and mask of element `gid` */
static void sh_packed_access(ShLang lang, LatScalarType ft, char *idx, size_t isz, char *sh, size_t ssz,
                             const char **mask) {
    bool b8 = (ft == LAT_TYPE_U8);
    if (lang == SH_WGSL) snprintf(idx, isz, "gid >> %s", b8 ? "2u" : "1u");
    else snprintf(idx, isz, "%s", b8 ? "gid & ~3u" : "(gid >> 1) << 2");  /* HLSL byte address */
    snprintf(sh, ssz, "%s", b8 ? "(gid & 3u) * 8u" : "(gid & 1u) * 16u");
    *mask = b8 ? "0xffu" : "0xffffu";
}

static void emit_nonf32_load_text(FILE *f, ShLang lang, LatScalarType ft, int b, bool written, int i, const char *ind) {
    char e[160];
    if (!sh_field_narrow(ft) || lang == SH_GLSL || lang == SH_MSL) {
        char src[48];
        if (lang == SH_GLSL) snprintf(src, sizeof(src), "buf%d.data[gid]", b);
        else snprintf(src, sizeof(src), "buf%d[gid]", b);
        /* GLSL 8/16-bit storage types only convert through their 32-bit counterparts */
        if (lang == SH_GLSL && sh_field_narrow(ft)) {
            char wide[64];
            snprintf(wide, sizeof(wide), "%s(%s)", sh_int_type(lang, ft), src);
            sh_to_float(e, sizeof(e), lang, wide);
        } else {
            sh_to_float(e, sizeof(e), lang, src);
        }
        if (lang == SH_WGSL) fprintf(f, "%slet v%d: f32 = %s;\n", ind, i, e);
        else fprintf(f, "%sfloat v%d = %s;\n", ind, i, e);
        return;
    }
    char idx[32], sh[32];
    const char *mask;
    sh_packed_access(lang, ft, idx, sizeof(idx), sh, sizeof(sh), &mask);
    if (lang == SH_WGSL) {
        if (written) fprintf(f, "%slet v%d_w: u32 = atomicLoad(&buf%d[%s]);\n", ind, i, b, idx);
        else fprintf(f, "%slet v%d_w: u32 = buf%d[%s];\n", ind, i, b, idx);
        fprintf(f, "%slet v%d_sh: u32 = %s;\n", ind, i, sh);
        if (ft == LAT_TYPE_I16)
            fprintf(f, "%slet v%d: f32 = f32(bitcast<i32>(v%d_w << (16u - v%d_sh)) >> 16u);\n", ind, i, i, i);
        else
            fprintf(f, "%slet v%d: f32 = f32((v%d_w >> v%d_sh) & %s);\n", ind, i, i, i, mask);
    } else {
        if (written) fprintf(f, "%suint v%d_w;\n%sbuf%d.InterlockedOr(%s, 0u, v%d_w);\n", ind, i, ind, b, idx, i);
        else fprintf(f, "%suint v%d_w = buf%d.Load(%s);\n", ind, i, b, idx);
        fprintf(f, "%suint v%d_sh = %s;\n", ind, i, sh);
        if (ft == LAT_TYPE_I16)
            fprintf(f, "%sfloat v%d = (float)(((int)(v%d_w << (16u - v%d_sh))) >> 16);\n", ind, i, i, i);
        else
            fprintf(f, "%sfloat v%d = (float)((v%d_w >> v%d_sh) & %s);\n", ind, i, i, i, mask);
    }
}

/* Store the converted integer st<id> to element gid of buffer b */
static void emit_nonf32_store_text(FILE *f, ShLang lang, LatScalarType ft, int b, int id, const char *ind) {
    if (ft == LAT_TYPE_I32) {
        if (lang == SH_GLSL) fprintf(f, "%sbuf%d.data[gid] = st%d;\n", ind, b, id);
        else fprintf(f, "%sbuf%d[gid] = st%d;\n", ind, b, id);
        return;
    }
    if (lang == SH_GLSL) {
        const char *t = (ft == LAT_TYPE_U8) ? "uint8_t" : (ft == LAT_TYPE_U16) ? "uint16_t" : "int16_t";
        const char *w = (ft == LAT_TYPE_I16) ? "" : "uint";
        fprintf(f, "%sbuf%d.data[gid] = %s(%s(st%d));\n", ind, b, t, w, id);
        return;
    }
    if (lang == SH_MSL) {
        const char *t = (ft == LAT_TYPE_U8) ? "uchar" : (ft == LAT_TYPE_U16) ? "ushort" : "short";
        fprintf(f, "%sbuf%d[gid] = %s(st%d);\n", ind, b, t, id);
        return;
    }
    char idx[32], sh[32];
    const char *mask;
    sh_packed_access(lang, ft, idx, sizeof(idx), sh, sizeof(sh), &mask);
    if (lang == SH_WGSL) {
        fprintf(f, "%slet st%d_i: u32 = %s;\n%slet st%d_sh: u32 = %s;\n", ind, id, idx, ind, id, sh);
        fprintf(f, "%satomicAnd(&buf%d[st%d_i], ~(%s << st%d_sh));\n", ind, b, id, mask, id);
        fprintf(f, "%satomicOr(&buf%d[st%d_i], (bitcast<u32>(st%d) & %s) << st%d_sh);\n", ind, b, id, id, mask, id);
    } else {
        fprintf(f, "%suint st%d_a = %s;\n%suint st%d_sh = %s;\n", ind, id, idx, ind, id, sh);
        fprintf(f, "%sbuf%d.InterlockedAnd(st%d_a, ~(%s << st%d_sh));\n", ind, b, id, mask, id);
        fprintf(f, "%sbuf%d.InterlockedOr(st%d_a, ((uint)st%d & %s) << st%d_sh);\n", ind, b, id, id, mask, id);
    }
}

bool lat_emit_shader_text(const LatLowered *low, const char *out_path, size_t *out_bytes, double *out_us) {
    double t0 = gpu_now_us();
    const LatModule *mod = low->mod;
    const LatKernel *k = &mod->kernels[low->kernel_idx];
    const LatPlan *pl = &mod->plans[low->plan_idx];

    ShLang lang = (pl->target <= LAT_TARGET_WGSL_FRAG) ? SH_WGSL :
                  (pl->target <= LAT_TARGET_GLSL_FRAG) ? SH_GLSL :
                  (pl->target <= LAT_TARGET_MSL_FRAG)  ? SH_MSL  : SH_HLSL;
    ShStage stage = ((pl->target == LAT_TARGET_WGSL_VERT || pl->target == LAT_TARGET_GLSL_VERT ||
                      pl->target == LAT_TARGET_MSL_VERT  || pl->target == LAT_TARGET_HLSL_VERT) ? ST_VERT :
                     (pl->target == LAT_TARGET_WGSL_FRAG || pl->target == LAT_TARGET_GLSL_FRAG ||
                      pl->target == LAT_TARGET_MSL_FRAG  || pl->target == LAT_TARGET_HLSL_FRAG) ? ST_FRAG : ST_COMP);

    if (k->reduce_param_count > 0) {
        fprintf(stderr, "shader backend error: reductions are not supported on GPU shader targets\n");
        return false;
    }
    if (k->is_2d) {
        fprintf(stderr, "shader backend error: 2D stencil offsets are not supported on GPU shader targets\n");
        return false;
    }
    if (stage != ST_COMP && !gpu_check_graphics_stage(mod, k, low, stage == ST_FRAG, "shader")) {
        return false;
    }

    FILE *f = fopen(out_path, "wb");
    if (!f) return false;

    /* Collect active bindings / input / output fields */
    int buf_id[LAT_MAX_PARAMS][LAT_MAX_FIELDS];
    bool buf_rd[LAT_MAX_PARAMS * LAT_MAX_FIELDS];
    bool buf_wr[LAT_MAX_PARAMS * LAT_MAX_FIELDS];
    int in_loc[LAT_MAX_PARAMS][LAT_MAX_FIELDS];
    int out_loc[LAT_MAX_PARAMS][LAT_MAX_FIELDS];
    LatScalarType buf_ty[LAT_MAX_PARAMS * LAT_MAX_FIELDS];
    LatScalarType in_ty[LAT_MAX_PARAMS * LAT_MAX_FIELDS];
    LatScalarType out_ty[LAT_MAX_PARAMS * LAT_MAX_FIELDS];
    LatScalarType field_ty[LAT_MAX_PARAMS][LAT_MAX_FIELDS];
    bool need8 = false, need16 = false;
    int nbufs = 0, nin = 0, nout_extra = 0;
    for (int p = 0; p < k->param_count; p++) {
        if (k->params[p].kind != LAT_PARAM_TABLE) continue;
        const LatTable *tbl = &mod->tables[k->params[p].table_idx];
        for (int fi = 0; fi < tbl->field_count; fi++) {
            buf_id[p][fi] = -1; in_loc[p][fi] = -1; out_loc[p][fi] = -1;
            uint32_t bit = 1u << fi;
            LatScalarType ft = tbl->fields[fi].type;
            field_ty[p][fi] = ft;
            if (stage == ST_COMP) {
                if ((k->reads_mask[p] | k->writes_mask[p]) & bit) {
                    buf_rd[nbufs] = (k->reads_mask[p] & bit) != 0;
                    buf_wr[nbufs] = (k->writes_mask[p] & bit) != 0;
                    buf_ty[nbufs] = ft;
                    if (ft == LAT_TYPE_U8) need8 = true;
                    if (ft == LAT_TYPE_U16 || ft == LAT_TYPE_I16) need16 = true;
                    buf_id[p][fi] = nbufs++;
                }
            } else {
                if (k->reads_mask[p] & bit) { in_ty[nin] = ft; in_loc[p][fi] = nin++; }
                if ((k->writes_mask[p] & bit) && fi >= 4) { out_ty[nout_extra] = ft; out_loc[p][fi] = nout_extra++; }
            }
        }
    }

    /* Fragment fields >= 4 become colour targets 1..N (matching the SPIR-V path), which
     * needs a struct return in WGSL/MSL/HLSL; GLSL declares them as plain outputs. */
    bool frag_extra_out = (stage == ST_FRAG && nout_extra > 0);
    ShContract contract = sh_contract_mode(lang, pl);
    /* Params holds count (compute), the scalars, and the WGSL contraction guard */
    bool has_params = (stage == ST_COMP || k->scalar_param_count > 0 || contract == SH_CONTRACT_GUARD);

    /* Header & Resource Declarations */
    if (lang == SH_WGSL) {
        fprintf(f, "// Generated by Lattice GPU Backend (WGSL)\n");
        if (has_params) {
            fprintf(f, "struct Params {\n");
            if (stage == ST_COMP) fprintf(f, "    count: u32,\n");
            for (int s = 0; s < k->scalar_param_count; s++) fprintf(f, "    s%d: f32,\n", s);
            if (contract == SH_CONTRACT_GUARD) fprintf(f, "    fma_guard: u32,  // host must set 0 (fma = off)\n");
            fprintf(f, "};\n@group(0) @binding(%d) var<uniform> pc: Params;\n", nbufs);
        }
        if (stage == ST_COMP) {
            for (int b = 0; b < nbufs; b++) {
                /* u8/u16/i16: packed u32 words, atomic when written (see emit_nonf32_store_text) */
                const char *et = sh_field_narrow(buf_ty[b]) ? (buf_wr[b] ? "atomic<u32>" : "u32")
                                                            : sh_iface_type(lang, buf_ty[b]);
                fprintf(f, "@group(0) @binding(%d) var<storage, %s> buf%d: array<%s>;\n",
                        b, buf_wr[b] ? "read_write" : "read", b, et);
            }
            fprintf(f, "\n@compute @workgroup_size(%d, 1, 1)\n"
                       "fn main(@builtin(global_invocation_id) gid3: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {\n",
                    pl->workgroup_size);
            fprintf(f, "    let gid: u32 = gid3.y * (groups.x * %du) + gid3.x;\n    if (gid >= pc.count) { return; }\n",
                    pl->workgroup_size);
        } else {
            /* WGSL forbids empty structs, so a stage with no field reads takes no input */
            if (nin > 0) {
                fprintf(f, "struct StageIn {\n");
                for (int i = 0; i < nin; i++) {
                    bool flat = (in_ty[i] != LAT_TYPE_F32 && stage == ST_FRAG);
                    fprintf(f, "    @location(%d)%s in%d: %s,\n", i, flat ? " @interpolate(flat)" : "", i,
                            sh_iface_type(lang, in_ty[i]));
                }
                fprintf(f, "};\n");
            }
            const char *in_param = (nin > 0) ? "inp: StageIn" : "";
            if (stage == ST_VERT) {
                fprintf(f, "struct StageOut {\n    @builtin(position) pos: vec4<f32>,\n");
                for (int i = 0; i < nout_extra; i++) {
                    fprintf(f, "    @location(%d)%s out%d: %s,\n", i, out_ty[i] != LAT_TYPE_F32 ? " @interpolate(flat)" : "",
                            i, sh_iface_type(lang, out_ty[i]));
                }
                fprintf(f, "};\n\n@vertex\nfn main(%s) -> StageOut {\n    var o: StageOut;\n", in_param);
            } else if (frag_extra_out) {
                fprintf(f, "struct FragOut {\n    @location(0) color: vec4<f32>,\n");
                for (int i = 0; i < nout_extra; i++) fprintf(f, "    @location(%d) out%d: %s,\n", i + 1, i, sh_iface_type(lang, out_ty[i]));
                fprintf(f, "};\n\n@fragment\nfn main(%s) -> FragOut {\n    var o: FragOut;\n", in_param);
            } else {
                fprintf(f, "\n@fragment\nfn main(%s) -> @location(0) vec4<f32> {\n", in_param);
            }
        }
    } else if (lang == SH_GLSL) {
        fprintf(f, "#version 450\n// Generated by Lattice GPU Backend (GLSL 450)\n");
        if (need8) fprintf(f, "#extension GL_EXT_shader_8bit_storage : require\n");
        if (need16) fprintf(f, "#extension GL_EXT_shader_16bit_storage : require\n");
        if (stage == ST_COMP) {
            fprintf(f, "layout(local_size_x = %d, local_size_y = 1, local_size_z = 1) in;\n", pl->workgroup_size);
            for (int b = 0; b < nbufs; b++) {
                const char *qual = !buf_wr[b] ? "readonly restrict " : (!buf_rd[b] ? "writeonly restrict " : "restrict ");
                const char *et = (buf_ty[b] == LAT_TYPE_U8) ? "uint8_t" : (buf_ty[b] == LAT_TYPE_U16) ? "uint16_t" :
                                 (buf_ty[b] == LAT_TYPE_I16) ? "int16_t" : sh_iface_type(lang, buf_ty[b]);
                fprintf(f, "layout(std430, set = 0, binding = %d) %sbuffer Buf%d { %s data[]; } buf%d;\n", b, qual, b, et, b);
            }
        } else {
            for (int i = 0; i < nin; i++) {
                bool flat = (in_ty[i] != LAT_TYPE_F32 && stage == ST_FRAG);
                fprintf(f, "layout(location = %d) %sin %s in%d;\n", i, flat ? "flat " : "", sh_iface_type(lang, in_ty[i]), i);
            }
            if (stage == ST_VERT) {
                for (int i = 0; i < nout_extra; i++) {
                    fprintf(f, "layout(location = %d) %sout %s out%d;\n", i, out_ty[i] != LAT_TYPE_F32 ? "flat " : "",
                            sh_iface_type(lang, out_ty[i]), i);
                }
            } else {
                fprintf(f, "layout(location = 0) out vec4 fragColor;\n");
                for (int i = 0; i < nout_extra; i++) {
                    fprintf(f, "layout(location = %d) out %s out%d;\n", i + 1, sh_iface_type(lang, out_ty[i]), i);
                }
            }
        }
        if (has_params) {
            fprintf(f, "layout(push_constant) uniform Params {\n");
            if (stage == ST_COMP) fprintf(f, "    uint count;\n");
            for (int s = 0; s < k->scalar_param_count; s++) fprintf(f, "    float s%d;\n", s);
            fprintf(f, "} pc;\n");
        }
        fprintf(f, "\nvoid main() {\n");
        if (stage == ST_COMP) {
            fprintf(f, "    uint gid = gl_GlobalInvocationID.y * (gl_NumWorkGroups.x * %du) + gl_GlobalInvocationID.x;\n"
                       "    if (gid >= pc.count) return;\n", pl->workgroup_size);
        }
    } else if (lang == SH_MSL) {
        fprintf(f, "// Generated by Lattice GPU Backend (Apple Metal MSL)\n");
        fprintf(f, "#include <metal_stdlib>\nusing namespace metal;\n\n");
        /* Metal compiles with fast math by default, which lets a*b+c contract into an FMA */
        if (!pl->fma) fprintf(f, "#pragma METAL fp contract(off)\n\n");
        if (has_params) {
            fprintf(f, "struct Params {\n");
            if (stage == ST_COMP) fprintf(f, "    uint count;\n");
            for (int s = 0; s < k->scalar_param_count; s++) fprintf(f, "    float s%d;\n", s);
            fprintf(f, "};\n\n");
        }
        if (stage == ST_COMP) {
            fprintf(f, "kernel void %s(\n", k->name);
            for (int b = 0; b < nbufs; b++) {
                const char *et = (buf_ty[b] == LAT_TYPE_U8) ? "uchar" : (buf_ty[b] == LAT_TYPE_U16) ? "ushort" :
                                 (buf_ty[b] == LAT_TYPE_I16) ? "short" : sh_iface_type(lang, buf_ty[b]);
                fprintf(f, "    device %s%s* buf%d [[buffer(%d)]],\n", buf_wr[b] ? "" : "const ", et, b, b);
            }
            fprintf(f, "    constant Params& pc [[buffer(%d)]],\n"
                       "    uint2 gid2 [[thread_position_in_grid]],\n    uint2 grid [[threads_per_grid]]) {\n", nbufs);
            fprintf(f, "    uint gid = gid2.y * grid.x + gid2.x;\n    if (gid >= pc.count) return;\n");
        } else {
            /* Vertex inputs are vertex attributes; fragment inputs are the interpolated
             * varyings, matched to the vertex StageOut members by their user(locN) name. */
            if (nin > 0) {
                fprintf(f, "struct StageIn {\n");
                for (int i = 0; i < nin; i++) {
                    const char *t = sh_iface_type(lang, in_ty[i]);
                    if (stage == ST_VERT) fprintf(f, "    %s in%d [[attribute(%d)]];\n", t, i, i);
                    else fprintf(f, "    %s in%d [[user(loc%d)%s]];\n", t, i, i, in_ty[i] != LAT_TYPE_F32 ? ", flat" : "");
                }
                fprintf(f, "};\n");
            }
            char params[96];
            snprintf(params, sizeof(params), "%s%s%s",
                     nin > 0 ? "StageIn inp [[stage_in]]" : "",
                     (nin > 0 && k->scalar_param_count > 0) ? ", " : "",
                     k->scalar_param_count > 0 ? "constant Params& pc [[buffer(0)]]" : "");
            if (stage == ST_VERT) {
                fprintf(f, "struct StageOut {\n    float4 pos [[position]];\n");
                for (int i = 0; i < nout_extra; i++) {
                    /* MSL interpolation attributes belong on the fragment input only */
                    fprintf(f, "    %s out%d [[user(loc%d)]];\n", sh_iface_type(lang, out_ty[i]), i, i);
                }
                fprintf(f, "};\n\nvertex StageOut %s(%s) {\n    StageOut o;\n", k->name, params);
            } else if (frag_extra_out) {
                fprintf(f, "struct FragOut {\n    float4 color [[color(0)]];\n");
                for (int i = 0; i < nout_extra; i++) fprintf(f, "    %s out%d [[color(%d)]];\n", sh_iface_type(lang, out_ty[i]), i, i + 1);
                fprintf(f, "};\n\nfragment FragOut %s(%s) {\n    FragOut o;\n", k->name, params);
            } else {
                fprintf(f, "\nfragment float4 %s(%s) {\n", k->name, params);
            }
        }
    } else {
        /* HLSL (DirectX 12): SRV t# for read-only buffers, UAV u# for writable buffers */
        fprintf(f, "// Generated by Lattice GPU Backend (DirectX 12 HLSL)\n");
        if (has_params) {
            fprintf(f, "cbuffer Params : register(b0) {\n");
            if (stage == ST_COMP) fprintf(f, "    uint count;\n");
            for (int s = 0; s < k->scalar_param_count; s++) fprintf(f, "    float s%d;\n", s);
            /* HLSL has no num-workgroups builtin; the host passes the X group count of a 2D dispatch */
            if (stage == ST_COMP) fprintf(f, "    uint groups_x;\n");
            fprintf(f, "};\n");
        }
        if (stage == ST_COMP) {
            int srv_reg = 0, uav_reg = 0;
            for (int b = 0; b < nbufs; b++) {
                if (sh_field_narrow(buf_ty[b])) {
                    /* u8/u16/i16: packed 32-bit words, Interlocked stores (see emit_nonf32_store_text) */
                    if (!buf_wr[b]) fprintf(f, "ByteAddressBuffer buf%d : register(t%d);\n", b, srv_reg++);
                    else fprintf(f, "RWByteAddressBuffer buf%d : register(u%d);\n", b, uav_reg++);
                    continue;
                }
                const char *et = sh_iface_type(lang, buf_ty[b]);
                if (!buf_wr[b]) fprintf(f, "StructuredBuffer<%s> buf%d : register(t%d);\n", et, b, srv_reg++);
                else fprintf(f, "RWStructuredBuffer<%s> buf%d : register(u%d);\n", et, b, uav_reg++);
            }
            fprintf(f, "\n[numthreads(%d, 1, 1)]\nvoid main(uint3 gid3 : SV_DispatchThreadID) {\n", pl->workgroup_size);
            fprintf(f, "    uint gid = gid3.y * (groups_x * %du) + gid3.x;\n    if (gid >= count) return;\n", pl->workgroup_size);
        } else {
            if (nin > 0) {
                fprintf(f, "struct StageIn {\n");
                for (int i = 0; i < nin; i++) {
                    bool flat = (in_ty[i] != LAT_TYPE_F32 && stage == ST_FRAG);
                    fprintf(f, "    %s%s in%d : TEXCOORD%d;\n", flat ? "nointerpolation " : "", sh_iface_type(lang, in_ty[i]), i, i);
                }
                fprintf(f, "};\n");
            }
            const char *in_param = (nin > 0) ? "StageIn inp" : "";
            if (stage == ST_VERT) {
                fprintf(f, "struct StageOut {\n    float4 pos : SV_Position;\n");
                for (int i = 0; i < nout_extra; i++) {
                    fprintf(f, "    %s%s out%d : TEXCOORD%d;\n", out_ty[i] != LAT_TYPE_F32 ? "nointerpolation " : "",
                            sh_iface_type(lang, out_ty[i]), i, i);
                }
                fprintf(f, "};\n\nStageOut main(%s) {\n    StageOut o;\n", in_param);
            } else if (frag_extra_out) {
                fprintf(f, "struct FragOut {\n    float4 color : SV_Target0;\n");
                for (int i = 0; i < nout_extra; i++) fprintf(f, "    %s out%d : SV_Target%d;\n", sh_iface_type(lang, out_ty[i]), i, i + 1);
                fprintf(f, "};\n\nFragOut main(%s) {\n    FragOut o;\n", in_param);
            } else {
                fprintf(f, "\nfloat4 main(%s) : SV_Target0 {\n", in_param);
            }
        }
    }

    /* Emit SSA body */
    const char *fdecl = (lang == SH_WGSL) ? "let" : "float";
    const char *out_c[4] = { "0.0", "0.0", "0.0", "1.0" };
    char out_names[4][32];
    char expr[96];
    bool in_where = false;
    const char *ind = "    ";

    for (int i = 0; i < low->inst_count; i++) {
        const LatInst *ins = &low->insts[i];
        if (ins->dead) continue;
        if (ins->op == LAT_OP_LOAD_SCALAR && lang == SH_HLSL) {
            fprintf(f, "%sfloat v%d = s%d;\n", ind, i, ins->arg0);
        } else if (ins->op == LAT_OP_LOAD_FIELD) {
            LatScalarType ft = field_ty[ins->arg0][ins->arg1];
            if (stage == ST_COMP) {
                int b = buf_id[ins->arg0][ins->arg1];
                if (ft != LAT_TYPE_F32) emit_nonf32_load_text(f, lang, ft, b, buf_wr[b], i, ind);
                else if (lang == SH_GLSL) fprintf(f, "%sfloat v%d = buf%d.data[gid];\n", ind, i, b);
                else fprintf(f, "%s%s v%d = buf%d[gid];\n", ind, fdecl, i, b);
            } else {
                int loc = in_loc[ins->arg0][ins->arg1];
                char src[32];
                snprintf(src, sizeof(src), "%sin%d", lang == SH_GLSL ? "" : "inp.", loc);
                if (ft != LAT_TYPE_F32) sh_to_float(expr, sizeof(expr), lang, src);
                else snprintf(expr, sizeof(expr), "%s", src);
                fprintf(f, "%s%s v%d = %s;\n", ind, fdecl, i, expr);
            }
        } else if (ins->op == LAT_OP_STORE_FIELD) {
            if (low->where_inst >= 0 && !in_where) {
                fprintf(f, "    if (v%d) {\n", low->where_inst);
                ind = "        ";
                in_where = true;
            }
            LatScalarType ft = field_ty[ins->arg0][ins->arg1];
            if (ft != LAT_TYPE_F32) emit_store_conv_text(f, lang, ft, ins->arg2, i, ind);
            if (stage == ST_COMP) {
                int b = buf_id[ins->arg0][ins->arg1];
                if (ft != LAT_TYPE_F32) emit_nonf32_store_text(f, lang, ft, b, i, ind);
                else if (lang == SH_GLSL) fprintf(f, "%sbuf%d.data[gid] = v%d;\n", ind, b, ins->arg2);
                else fprintf(f, "%sbuf%d[gid] = v%d;\n", ind, b, ins->arg2);
            } else {
                if (ins->arg1 < 4) {
                    /* gl_Position / colour 0 are float: the stored-and-reloaded integer value */
                    if (ft != LAT_TYPE_F32) {
                        char sname[24];
                        snprintf(sname, sizeof(sname), "st%d", i);
                        sh_to_float(expr, sizeof(expr), lang, sname);
                        fprintf(f, "%s%s st%d_f = %s;\n", ind, fdecl, i, expr);
                        snprintf(out_names[ins->arg1], sizeof(out_names[0]), "st%d_f", i);
                    } else {
                        snprintf(out_names[ins->arg1], sizeof(out_names[0]), "v%d", ins->arg2);
                    }
                    out_c[ins->arg1] = out_names[ins->arg1];
                } else {
                    int loc = out_loc[ins->arg0][ins->arg1];
                    if (ft != LAT_TYPE_F32 && (ft == LAT_TYPE_U8 || ft == LAT_TYPE_U16)) {
                        /* in-range non-negative int -> uint */
                        if (lang == SH_WGSL) snprintf(expr, sizeof(expr), "u32(st%d)", i);
                        else if (lang == SH_HLSL) snprintf(expr, sizeof(expr), "(uint)st%d", i);
                        else snprintf(expr, sizeof(expr), "uint(st%d)", i);
                    } else if (ft != LAT_TYPE_F32) {
                        snprintf(expr, sizeof(expr), "st%d", i);
                    } else {
                        snprintf(expr, sizeof(expr), "v%d", ins->arg2);
                    }
                    if (lang == SH_GLSL) fprintf(f, "%sout%d = %s;\n", ind, loc, expr);
                    else fprintf(f, "%so.out%d = %s;\n", ind, loc, expr);
                }
            }
        } else if (ins->op != LAT_OP_EMIT_REDUCE) {
            emit_ssa_stmt_text(f, lang, ins, i, ind, contract);
        }
    }

    if (in_where) fprintf(f, "    }\n");

    if (stage == ST_VERT) {
        if (lang == SH_WGSL) fprintf(f, "    o.pos = vec4<f32>(%s, %s, %s, %s);\n    return o;\n", out_c[0], out_c[1], out_c[2], out_c[3]);
        else if (lang == SH_GLSL) fprintf(f, "    gl_Position = vec4(%s, %s, %s, %s);\n", out_c[0], out_c[1], out_c[2], out_c[3]);
        else fprintf(f, "    o.pos = float4(%s, %s, %s, %s);\n    return o;\n", out_c[0], out_c[1], out_c[2], out_c[3]);
    } else if (stage == ST_FRAG && lang == SH_GLSL) {
        fprintf(f, "    fragColor = vec4(%s, %s, %s, %s);\n", out_c[0], out_c[1], out_c[2], out_c[3]);
    } else if (stage == ST_FRAG) {
        const char *vec4_ty = (lang == SH_WGSL) ? "vec4<f32>" : "float4";
        if (frag_extra_out) {
            fprintf(f, "    o.color = %s(%s, %s, %s, %s);\n    return o;\n", vec4_ty, out_c[0], out_c[1], out_c[2], out_c[3]);
        } else {
            fprintf(f, "    return %s(%s, %s, %s, %s);\n", vec4_ty, out_c[0], out_c[1], out_c[2], out_c[3]);
        }
    }
    fprintf(f, "}\n");

    long sz = ftell(f);
    fclose(f);
    if (out_bytes) *out_bytes = (size_t)sz;
    if (out_us) *out_us = gpu_now_us() - t0;
    return true;
}

/* ============================================================================
 * Built-in SPIR-V Validator & Disassembler (`lattice spirv-dis`)
 *
 * Covers what our own emitter can get wrong: instruction framing, opcodes outside
 * the subset Lattice emits, per-opcode operand counts, id bounds / single
 * definition / dangling references, the required Capability + MemoryModel +
 * EntryPoint, and the logical-layout section order. It is not a substitute for
 * spirv-val (no type or control-flow checking).
 * ============================================================================ */

/* Logical layout sections (SPIR-V spec 2.4), in the order they must appear */
typedef enum {
    SPV_SEC_CAPABILITY = 0,
    SPV_SEC_EXTENSION,
    SPV_SEC_EXT_IMPORT,
    SPV_SEC_MEMORY_MODEL,
    SPV_SEC_ENTRY_POINT,
    SPV_SEC_EXEC_MODE,
    SPV_SEC_ANNOTATION,
    SPV_SEC_GLOBAL,     /* types, constants, global variables */
    SPV_SEC_FUNCTION,
} SpvSection;

/*
 * `operands` describes the words after the optional result type / result id:
 *   'i' id, 'l' literal word, 's' nul-terminated literal string;
 *   a '*' after a kind repeats it zero or more times (optional / variadic operands).
 */
typedef struct {
    uint16_t op;
    const char *name;
    bool has_type;
    bool has_result;
    const char *operands;
    SpvSection section;
} SpvOpInfo;

static const SpvOpInfo SPV_OP_TABLE[] = {
    { SPV_OP_CAPABILITY,        "OpCapability",           false, false, "l",    SPV_SEC_CAPABILITY },
    { SPV_OP_EXTENSION,         "OpExtension",            false, false, "s",    SPV_SEC_EXTENSION },
    { SPV_OP_EXT_INST_IMPORT,   "OpExtInstImport",        false, true,  "s",    SPV_SEC_EXT_IMPORT },
    { SPV_OP_MEMORY_MODEL,      "OpMemoryModel",          false, false, "ll",   SPV_SEC_MEMORY_MODEL },
    { SPV_OP_ENTRY_POINT,       "OpEntryPoint",           false, false, "lisi*", SPV_SEC_ENTRY_POINT },
    { SPV_OP_EXECUTION_MODE,    "OpExecutionMode",        false, false, "il*",  SPV_SEC_EXEC_MODE },
    { SPV_OP_DECORATE,          "OpDecorate",             false, false, "il*",  SPV_SEC_ANNOTATION },
    { SPV_OP_MEMBER_DECORATE,   "OpMemberDecorate",       false, false, "ill*", SPV_SEC_ANNOTATION },
    { SPV_OP_TYPE_VOID,         "OpTypeVoid",             false, true,  "",     SPV_SEC_GLOBAL },
    { SPV_OP_TYPE_BOOL,         "OpTypeBool",             false, true,  "",     SPV_SEC_GLOBAL },
    { SPV_OP_TYPE_INT,          "OpTypeInt",              false, true,  "ll",   SPV_SEC_GLOBAL },
    { SPV_OP_TYPE_FLOAT,        "OpTypeFloat",            false, true,  "l",    SPV_SEC_GLOBAL },
    { SPV_OP_TYPE_VECTOR,       "OpTypeVector",           false, true,  "il",   SPV_SEC_GLOBAL },
    { SPV_OP_TYPE_RUNTIME_ARR,  "OpTypeRuntimeArray",     false, true,  "i",    SPV_SEC_GLOBAL },
    { SPV_OP_TYPE_STRUCT,       "OpTypeStruct",           false, true,  "i*",   SPV_SEC_GLOBAL },
    { SPV_OP_TYPE_POINTER,      "OpTypePointer",          false, true,  "li",   SPV_SEC_GLOBAL },
    { SPV_OP_TYPE_FUNCTION,     "OpTypeFunction",         false, true,  "ii*",  SPV_SEC_GLOBAL },
    { SPV_OP_CONSTANT,          "OpConstant",             true,  true,  "ll*",  SPV_SEC_GLOBAL },
    { SPV_OP_VARIABLE,          "OpVariable",             true,  true,  "li*",  SPV_SEC_GLOBAL },
    { SPV_OP_FUNCTION,          "OpFunction",             true,  true,  "li",   SPV_SEC_FUNCTION },
    { SPV_OP_FUNCTION_END,      "OpFunctionEnd",          false, false, "",     SPV_SEC_FUNCTION },
    { SPV_OP_LABEL,             "OpLabel",                false, true,  "",     SPV_SEC_FUNCTION },
    { SPV_OP_LOAD,              "OpLoad",                 true,  true,  "il*",  SPV_SEC_FUNCTION },
    { SPV_OP_STORE,             "OpStore",                false, false, "iil*", SPV_SEC_FUNCTION },
    { SPV_OP_ACCESS_CHAIN,      "OpAccessChain",          true,  true,  "ii*",  SPV_SEC_FUNCTION },
    { SPV_OP_COMPOSITE_CONSTR,  "OpCompositeConstruct",   true,  true,  "i*",   SPV_SEC_FUNCTION },
    { SPV_OP_COMPOSITE_EXTRACT, "OpCompositeExtract",     true,  true,  "il*",  SPV_SEC_FUNCTION },
    { SPV_OP_EXT_INST,          "OpExtInst",              true,  true,  "ili*", SPV_SEC_FUNCTION },
    { SPV_OP_CONVERT_F_TO_U,    "OpConvertFToU",          true,  true,  "i",    SPV_SEC_FUNCTION },
    { SPV_OP_CONVERT_F_TO_S,    "OpConvertFToS",          true,  true,  "i",    SPV_SEC_FUNCTION },
    { SPV_OP_CONVERT_S_TO_F,    "OpConvertSToF",          true,  true,  "i",    SPV_SEC_FUNCTION },
    { SPV_OP_CONVERT_U_TO_F,    "OpConvertUToF",          true,  true,  "i",    SPV_SEC_FUNCTION },
    { SPV_OP_UCONVERT,          "OpUConvert",             true,  true,  "i",    SPV_SEC_FUNCTION },
    { SPV_OP_SCONVERT,          "OpSConvert",             true,  true,  "i",    SPV_SEC_FUNCTION },
    { SPV_OP_FNEGATE,           "OpFNegate",              true,  true,  "i",    SPV_SEC_FUNCTION },
    { SPV_OP_IADD,              "OpIAdd",                 true,  true,  "ii",   SPV_SEC_FUNCTION },
    { SPV_OP_IMUL,              "OpIMul",                 true,  true,  "ii",   SPV_SEC_FUNCTION },
    { SPV_OP_FADD,              "OpFAdd",                 true,  true,  "ii",   SPV_SEC_FUNCTION },
    { SPV_OP_FSUB,              "OpFSub",                 true,  true,  "ii",   SPV_SEC_FUNCTION },
    { SPV_OP_FMUL,              "OpFMul",                 true,  true,  "ii",   SPV_SEC_FUNCTION },
    { SPV_OP_FDIV,              "OpFDiv",                 true,  true,  "ii",   SPV_SEC_FUNCTION },
    { SPV_OP_IS_NAN,            "OpIsNan",                true,  true,  "i",    SPV_SEC_FUNCTION },
    { SPV_OP_LOGICAL_OR,        "OpLogicalOr",            true,  true,  "ii",   SPV_SEC_FUNCTION },
    { SPV_OP_LOGICAL_AND,       "OpLogicalAnd",           true,  true,  "ii",   SPV_SEC_FUNCTION },
    { SPV_OP_SELECT,            "OpSelect",               true,  true,  "iii",  SPV_SEC_FUNCTION },
    { SPV_OP_ULESS_THAN,        "OpULessThan",            true,  true,  "ii",   SPV_SEC_FUNCTION },
    { SPV_OP_FORD_LT,           "OpFOrdLessThan",         true,  true,  "ii",   SPV_SEC_FUNCTION },
    { SPV_OP_FORD_GT,           "OpFOrdGreaterThan",      true,  true,  "ii",   SPV_SEC_FUNCTION },
    { SPV_OP_FORD_LE,           "OpFOrdLessThanEqual",    true,  true,  "ii",   SPV_SEC_FUNCTION },
    { SPV_OP_FORD_GE,           "OpFOrdGreaterThanEqual", true,  true,  "ii",   SPV_SEC_FUNCTION },
    { SPV_OP_SELECTION_MERGE,   "OpSelectionMerge",       false, false, "il",   SPV_SEC_FUNCTION },
    { SPV_OP_BRANCH,            "OpBranch",               false, false, "i",    SPV_SEC_FUNCTION },
    { SPV_OP_BRANCH_COND,       "OpBranchConditional",    false, false, "iiil*", SPV_SEC_FUNCTION },
    { SPV_OP_RETURN,            "OpReturn",               false, false, "",     SPV_SEC_FUNCTION },
};

/* The spec's universal limit on the id bound; also keeps the id tables a sane size */
#define SPV_MAX_BOUND 0x3FFFFFu

static const SpvOpInfo *spv_find_op(uint32_t op) {
    for (size_t i = 0; i < sizeof(SPV_OP_TABLE) / sizeof(SPV_OP_TABLE[0]); i++) {
        if (SPV_OP_TABLE[i].op == op) return &SPV_OP_TABLE[i];
    }
    return NULL;
}

typedef struct {
    uint32_t bound;
    uint8_t *defined;     /* defined[id] != 0 once a result id has been seen */
    uint32_t *refs;       /* every id operand, checked against `defined` at the end */
    size_t ref_count, ref_cap;
    int errors;
} SpvValidator;

static void spv_val_error(SpvValidator *v, size_t pos, const char *opname, const char *msg, uint32_t arg) {
    fprintf(stderr, "spirv-val error: word %zu (%s): ", pos, opname);
    fprintf(stderr, msg, arg);
    fprintf(stderr, "\n");
    v->errors++;
}

static void spv_val_ref(SpvValidator *v, size_t pos, const char *opname, uint32_t id) {
    if (id == 0 || id >= v->bound) {
        spv_val_error(v, pos, opname, "id %u is outside the bound", id);
        return;
    }
    if (v->ref_count >= v->ref_cap) {
        v->ref_cap = v->ref_cap ? v->ref_cap * 2 : 256;
        v->refs = (uint32_t *)realloc(v->refs, v->ref_cap * sizeof(uint32_t));
    }
    v->refs[v->ref_count++] = id;
}

static void spv_val_def(SpvValidator *v, size_t pos, const char *opname, uint32_t id) {
    if (id == 0 || id >= v->bound) {
        spv_val_error(v, pos, opname, "result id %u is outside the bound", id);
        return;
    }
    if (v->defined[id]) spv_val_error(v, pos, opname, "result id %u is defined more than once", id);
    v->defined[id] = 1;
}

/* Walks one instruction's operands against its layout string, recording id defs/uses */
static void spv_val_operands(SpvValidator *v, const SpvOpInfo *info, const uint32_t *w, size_t pos, uint32_t wc) {
    uint32_t k = 1;
    if (info->has_type) {
        if (k >= wc) { spv_val_error(v, pos, info->name, "missing result type", 0); return; }
        spv_val_ref(v, pos, info->name, w[pos + k++]);
    }
    if (info->has_result) {
        if (k >= wc) { spv_val_error(v, pos, info->name, "missing result id", 0); return; }
        spv_val_def(v, pos, info->name, w[pos + k++]);
    }
    for (const char *d = info->operands; *d; d++) {
        bool repeat = (d[1] == '*');
        if (!repeat && k >= wc) {
            spv_val_error(v, pos, info->name, "too few operands (%u words)", wc);
            return;
        }
        while (k < wc) {
            if (*d == 'i') {
                spv_val_ref(v, pos, info->name, w[pos + k++]);
            } else if (*d == 'l') {
                k++;
            } else {
                /* Literal string: runs through the first word containing a nul byte */
                bool terminated = false;
                while (k < wc && !terminated) {
                    uint32_t sw = w[pos + k++];
                    for (int b = 0; b < 4; b++) {
                        if (((sw >> (b * 8)) & 0xFFu) == 0) terminated = true;
                    }
                }
                if (!terminated) spv_val_error(v, pos, info->name, "unterminated literal string", 0);
            }
            if (!repeat) break;
        }
        if (repeat) d++;
    }
    if (k != wc) spv_val_error(v, pos, info->name, "too many operands (%u words)", wc);
}

int lat_spirv_disassemble_and_validate(const char *spv_path) {
    FILE *f = fopen(spv_path, "rb");
    if (!f) { fprintf(stderr, "error: cannot open '%s'\n", spv_path); return 1; }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz < 20 || (sz & 3) != 0) {
        fprintf(stderr, "spirv-val error: invalid file size %ld\n", sz);
        fclose(f); return 1;
    }
    size_t nwords = (size_t)sz / 4;
    uint32_t *w = (uint32_t *)malloc((size_t)sz);
    if (fread(w, 4, nwords, f) != nwords) { free(w); fclose(f); return 1; }
    fclose(f);

    if (w[0] != SPV_MAGIC) {
        fprintf(stderr, "spirv-val error: bad magic 0x%08x\n", w[0]);
        free(w); return 1;
    }
    uint32_t bound = w[3];
    if (bound == 0 || bound > SPV_MAX_BOUND) {
        fprintf(stderr, "spirv-val error: invalid id bound %u\n", bound);
        free(w); return 1;
    }
    if (w[4] != 0) {
        fprintf(stderr, "spirv-val error: reserved header word (schema) must be 0, got %u\n", w[4]);
        free(w); return 1;
    }
    printf("; SPIR-V v%u.%u  bound=%u  words=%zu (%ld B)\n",
           (w[1] >> 16) & 0xFF, (w[1] >> 8) & 0xFF, bound, nwords, sz);

    SpvValidator v;
    memset(&v, 0, sizeof(v));
    v.bound = bound;
    v.defined = (uint8_t *)calloc(bound, 1);

    int capabilities = 0, memory_models = 0, entry_points = 0;
    SpvSection section = SPV_SEC_CAPABILITY;
    bool in_function = false;
    size_t pos = 5;
    int insts = 0;
    while (pos < nwords) {
        uint32_t wc = w[pos] >> 16;
        uint32_t op = w[pos] & 0xFFFFu;
        if (wc == 0 || pos + wc > nwords) {
            fprintf(stderr, "spirv-val error: truncated opcode %u at word %zu\n", op, pos);
            free(w); free(v.defined); free(v.refs); return 1;
        }
        const SpvOpInfo *info = spv_find_op(op);
        printf("  %-24s", info ? info->name : "OpUnknown");
        for (uint32_t k = 1; k < wc; k++) printf(" %u", w[pos + k]);
        printf("\n");

        if (!info) {
            spv_val_error(&v, pos, "OpUnknown", "opcode %u is not part of the subset Lattice emits", op);
        } else {
            spv_val_operands(&v, info, w, pos, wc);
            if (op == SPV_OP_CAPABILITY) capabilities++;
            if (op == SPV_OP_MEMORY_MODEL) memory_models++;
            if (op == SPV_OP_ENTRY_POINT) entry_points++;

            /* Function-local OpVariable is the one global-section opcode allowed in a body */
            bool local_var = (op == SPV_OP_VARIABLE && in_function);
            if (!local_var) {
                if (info->section < section) {
                    spv_val_error(&v, pos, info->name, "out of logical-layout order (section %u)", info->section);
                } else {
                    section = info->section;
                }
            }
            if (op == SPV_OP_FUNCTION) {
                if (in_function) spv_val_error(&v, pos, info->name, "nested OpFunction", 0);
                in_function = true;
            } else if (op == SPV_OP_FUNCTION_END) {
                if (!in_function) spv_val_error(&v, pos, info->name, "OpFunctionEnd without OpFunction", 0);
                in_function = false;
            } else if (info->section == SPV_SEC_FUNCTION && !in_function) {
                spv_val_error(&v, pos, info->name, "instruction outside a function body", 0);
            }
        }
        pos += wc;
        insts++;
    }

    if (in_function) spv_val_error(&v, pos, "module", "missing OpFunctionEnd", 0);
    if (capabilities == 0) spv_val_error(&v, pos, "module", "missing OpCapability", 0);
    if (memory_models != 1) spv_val_error(&v, pos, "module", "expected exactly one OpMemoryModel, found %u", (uint32_t)memory_models);
    if (entry_points == 0) spv_val_error(&v, pos, "module", "missing OpEntryPoint", 0);
    for (size_t r = 0; r < v.ref_count; r++) {
        if (!v.defined[v.refs[r]]) spv_val_error(&v, pos, "module", "id %u is used but never defined", v.refs[r]);
    }

    int errors = v.errors;
    if (errors == 0) printf("; [SPIR-V VALID] %d instructions, 0 errors\n", insts);
    else printf("; [SPIR-V INVALID] %d instructions, %d errors\n", insts, errors);
    free(w); free(v.defined); free(v.refs);
    return errors == 0 ? 0 : 1;
}
