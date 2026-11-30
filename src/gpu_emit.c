#define _GNU_SOURCE
#include "lattice.h"
#include "file_io.h"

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
    SPV_OP_TYPE_IMAGE        = 25,
    SPV_OP_TYPE_SAMPLED_IMAGE= 27,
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
    SPV_OP_IMAGE_SAMPLE_IMPLICIT_LOD      = 87,
    SPV_OP_IMAGE_SAMPLE_EXPLICIT_LOD      = 88,
    SPV_OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD = 89,
    SPV_OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD = 90,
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
    SPV_OP_DPDX              = 207,
    SPV_OP_DPDY              = 208,
    SPV_OP_SELECTION_MERGE   = 247,
    SPV_OP_LABEL             = 248,
    SPV_OP_TYPE_ARRAY        = 28,
    SPV_OP_IMAGE_READ        = 98,
    SPV_OP_IMAGE_WRITE       = 99,
    SPV_OP_SHIFT_RIGHT_LOGICAL = 194,
    SPV_OP_SHIFT_LEFT_LOGICAL  = 196,
    SPV_OP_BITWISE_OR        = 197,
    SPV_OP_BITWISE_XOR       = 198,
    SPV_OP_BITWISE_AND       = 199,
    SPV_OP_CONTROL_BARRIER   = 224,
    SPV_OP_BRANCH            = 249,
    SPV_OP_BRANCH_COND       = 250,
    SPV_OP_KILL              = 252,
    SPV_OP_RETURN            = 253,
};

/* GLSL.std.450 extended opcodes */
enum {
    GLSL_ROUND_EVEN = 2,
    GLSL_FABS  = 4,
    GLSL_FLOOR = 8,
    GLSL_FRACT = 10,
    GLSL_SIN   = 13,
    GLSL_COS   = 14,
    GLSL_POW   = 26,
    GLSL_EXP   = 27,
    GLSL_SQRT  = 31,
    GLSL_FMIN  = 37,
    GLSL_FMAX  = 40,
    GLSL_FCLAMP = 43,
    GLSL_FMA   = 50,
};

/* Storage classes */
enum {
    SPV_SC_UNIFORM_CONST= 0,
    SPV_SC_INPUT        = 1,
    SPV_SC_UNIFORM      = 2,
    SPV_SC_OUTPUT       = 3,
    SPV_SC_WORKGROUP    = 4,
    SPV_SC_PUSH_CONST   = 9,
    SPV_SC_STORAGE_BUF  = 12, /* SPV_KHR_storage_buffer_storage_class (core in SPIR-V 1.3) */
};

/* Capabilities */
enum {
    SPV_CAP_SHADER             = 1,
    SPV_CAP_STORAGE_BUF_16BIT  = 4433, /* SPV_KHR_16bit_storage */
    SPV_CAP_UNIFORM_16BIT      = 4434, /* StorageUniform16 (UniformAndStorageBuffer16BitAccess) */
    SPV_CAP_PUSH_CONST_16BIT   = 4435, /* StoragePushConstant16 */
    SPV_CAP_STORAGE_BUF_8BIT   = 4448, /* SPV_KHR_8bit_storage */
    SPV_CAP_UNIFORM_8BIT       = 4449, /* UniformAndStorageBuffer8BitAccess */
    SPV_CAP_PUSH_CONST_8BIT    = 4450, /* StoragePushConstant8 */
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
    bool oom;
} SpvBuf;

static void spv_push(SpvBuf *b, uint32_t w) {
    if (b->oom) return;
    if (b->len >= b->cap) {
        size_t ncap = b->cap ? b->cap * 2 : 256;
        uint32_t *nw = (uint32_t *)realloc(b->words, ncap * sizeof(uint32_t));
        if (!nw) { b->oom = true; return; }
        b->words = nw;
        b->cap = ncap;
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
    uint32_t t_void, t_bool, t_u32, t_f32, t_vec2, t_uvec3, t_vec4, t_fn;
    uint32_t t_ptr_in_f32, t_ptr_out_f32, t_ptr_out_vec4, t_ptr_in_uvec3;
    uint32_t t_ptr_unif_f32, t_ptr_pc_f32, t_ptr_pc_u32;
    /* Per LatScalarType: pointer to a non-f32 ubo / push_constant member (declared on first use) */
    uint32_t t_ptr_ubo_member[5], t_ptr_pc_member[5];
    uint32_t c_u32_0, c_f32_0, c_f32_1;
    uint32_t t_s32;  /* declared on first use (ROUND_SAT) */

    /* Sampler, storage image, Workgroup shared memory & SSBO types (declared on first use) */
    uint32_t t_vec3, t_uvec2;
    uint32_t t_img_2d, t_sampled_img_2d, t_ptr_sampler2d;
    uint32_t t_img_2d_shadow, t_sampled_img_2d_shadow, t_ptr_sampler2d_shadow;
    uint32_t t_img_cube, t_sampled_img_cube, t_ptr_sampler_cube;
    uint32_t t_img_2d_arr, t_sampled_img_2d_arr, t_ptr_sampler_2d_arr;
    uint32_t t_img_storage_2d, t_ptr_image2d;
    uint32_t t_ptr_ssbo_f32;
    uint32_t t_ptr_wg_f32, wg_shared_var;

    /* Non-f32 table fields (declared on first use): 8/16-bit storage element types, and per
     * field type the SSBO pointer + element pointer types. needs_8bit / needs_16bit pull in
     * the StorageBuffer8BitAccess / StorageBuffer16BitAccess capabilities. */
    uint32_t t_u8, t_u16, t_s16;
    uint32_t t_ptr_ssbo_ty[5], t_ptr_elem_ty[5];
    uint32_t t_ptr_in_int[2], t_ptr_out_int[2];  /* [0] = u32, [1] = s32 */
    bool needs_8bit, needs_16bit;
    /* u8/u16/i16 members of a ubo / push_constant block need their own 8/16-bit capabilities */
    bool needs_ubo_8bit, needs_ubo_16bit, needs_pc_8bit, needs_pc_16bit;

    /* `fma = off`: decorate float arithmetic NoContraction so drivers can't fuse mul+add */
    bool no_contraction;

    /* Cache for float and u32 constants */
    float fconsts[512];
    uint32_t fconst_ids[512];
    int fconst_count;
    uint32_t uconsts[512];
    uint32_t uconst_ids[512];
    int uconst_count;

    /* Cache for sampler2D fetches so sample(tex, u, v).r/.g/.b/.a emits 1 OpImageSample* */
    int sc_param[256];
    uint32_t sc_u[256], sc_v[256], sc_lod[256], sc_vec4[256];
    int sc_count;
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
    if (g->fconst_count < 512) {
        g->fconsts[g->fconst_count] = v;
        g->fconst_ids[g->fconst_count] = id;
        g->fconst_count++;
    }
    return id;
}

static uint32_t spv_get_uconst(SpvGen *g, uint32_t v) {
    for (int i = 0; i < g->uconst_count; i++) {
        if (g->uconsts[i] == v) return g->uconst_ids[i];
    }
    uint32_t id = spv_id(g);
    spv_op(&g->types, SPV_OP_CONSTANT, 4);
    spv_push(&g->types, g->t_u32);
    spv_push(&g->types, id);
    spv_push(&g->types, v);
    if (g->uconst_count < 512) {
        g->uconsts[g->uconst_count] = v;
        g->uconst_ids[g->uconst_count] = id;
        g->uconst_count++;
    }
    return id;
}

static uint32_t spv_vec2_type(SpvGen *g) {
    if (!g->t_vec2) {
        g->t_vec2 = spv_id(g);
        spv_op(&g->types, SPV_OP_TYPE_VECTOR, 4);
        spv_push(&g->types, g->t_vec2);
        spv_push(&g->types, g->t_f32);
        spv_push(&g->types, 2);
    }
    return g->t_vec2;
}

static uint32_t spv_sampler2d_ptr_type(SpvGen *g, bool shadow) {
    uint32_t *img = shadow ? &g->t_img_2d_shadow : &g->t_img_2d;
    uint32_t *si  = shadow ? &g->t_sampled_img_2d_shadow : &g->t_sampled_img_2d;
    uint32_t *ptr = shadow ? &g->t_ptr_sampler2d_shadow : &g->t_ptr_sampler2d;
    if (!*ptr) {
        *img = spv_id(g);
        /* OpTypeImage %id %f32 Dim2D(1) Depth(0|1) Arrayed(0) MS(0) Sampled(1) Unknown(0) */
        spv_op(&g->types, SPV_OP_TYPE_IMAGE, 9);
        spv_push(&g->types, *img);
        spv_push(&g->types, g->t_f32);
        spv_push(&g->types, 1 /* Dim2D */);
        spv_push(&g->types, shadow ? 1u : 0u /* Depth */);
        spv_push(&g->types, 0 /* Arrayed */);
        spv_push(&g->types, 0 /* MS */);
        spv_push(&g->types, 1 /* Sampled */);
        spv_push(&g->types, 0 /* Unknown format */);

        *si = spv_id(g);
        spv_op(&g->types, SPV_OP_TYPE_SAMPLED_IMAGE, 3);
        spv_push(&g->types, *si);
        spv_push(&g->types, *img);

        *ptr = spv_id(g);
        spv_op(&g->types, SPV_OP_TYPE_POINTER, 4);
        spv_push(&g->types, *ptr);
        spv_push(&g->types, SPV_SC_UNIFORM_CONST);
        spv_push(&g->types, *si);
    }
    return *ptr;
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

/* Member type of a ubo (push_const = false) or push_constant block field: the field's own width,
 * so the block matches the host struct byte for byte (see lat_block_field_offsets) */
static uint32_t spv_block_member_type(SpvGen *g, LatScalarType t, bool push_const) {
    switch (t) {
        case LAT_TYPE_U8:
            if (push_const) g->needs_pc_8bit = true; else g->needs_ubo_8bit = true;
            return spv_int_type(g, &g->t_u8, 8, 0);
        case LAT_TYPE_U16:
        case LAT_TYPE_I16:
            if (push_const) g->needs_pc_16bit = true; else g->needs_ubo_16bit = true;
            return (t == LAT_TYPE_U16) ? spv_int_type(g, &g->t_u16, 16, 0) : spv_int_type(g, &g->t_s16, 16, 1);
        case LAT_TYPE_I32: return spv_s32_type(g);
        case LAT_TYPE_F32: break;
    }
    return g->t_f32;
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

/* Loads member `member_idx` of a ubo / push_constant block variable, widened to f32 */
static uint32_t spv_emit_block_member_load(SpvGen *g, uint32_t block_var, uint32_t member_idx,
                                           LatScalarType t, bool push_const) {
    uint32_t sc = push_const ? SPV_SC_PUSH_CONST : SPV_SC_UNIFORM;
    uint32_t member_t = spv_block_member_type(g, t, push_const);
    uint32_t *ptr_slot = (t == LAT_TYPE_F32) ? (push_const ? &g->t_ptr_pc_f32 : &g->t_ptr_unif_f32)
                                             : (push_const ? &g->t_ptr_pc_member[t] : &g->t_ptr_ubo_member[t]);
    uint32_t ptr_t = spv_ptr_type(g, ptr_slot, sc, member_t);
    uint32_t ptr = spv_id(g);
    spv_op(&g->body, SPV_OP_ACCESS_CHAIN, 5);
    spv_push(&g->body, ptr_t); spv_push(&g->body, ptr); spv_push(&g->body, block_var);
    spv_push(&g->body, spv_get_uconst(g, member_idx));
    uint32_t v = spv_id(g);
    spv_op(&g->body, SPV_OP_LOAD, 4);
    spv_push(&g->body, member_t); spv_push(&g->body, v); spv_push(&g->body, ptr);
    return (t == LAT_TYPE_F32) ? v : spv_emit_widen(g, t, v, false);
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
        case LAT_OP_SIN:
        case LAT_OP_COS:
        case LAT_OP_FLOOR:
        case LAT_OP_FRACT:
        case LAT_OP_EXP: {
            uint32_t gop = GLSL_SIN;
            if (ins->op == LAT_OP_COS) gop = GLSL_COS;
            else if (ins->op == LAT_OP_FLOOR) gop = GLSL_FLOOR;
            else if (ins->op == LAT_OP_FRACT) gop = GLSL_FRACT;
            else if (ins->op == LAT_OP_EXP) gop = GLSL_EXP;
            spv_op(&g->body, SPV_OP_EXT_INST, 6);
            spv_push(&g->body, g->t_f32); spv_push(&g->body, res);
            spv_push(&g->body, g->glsl_ext); spv_push(&g->body, gop);
            spv_push(&g->body, val_id[ins->arg0]);
            return res;
        }
        case LAT_OP_POW:
            spv_op(&g->body, SPV_OP_EXT_INST, 7);
            spv_push(&g->body, g->t_f32); spv_push(&g->body, res);
            spv_push(&g->body, g->glsl_ext); spv_push(&g->body, GLSL_POW);
            spv_push(&g->body, val_id[ins->arg0]); spv_push(&g->body, val_id[ins->arg1]);
            return res;
        case LAT_OP_DPDX:
        case LAT_OP_DPDY:
            spv_op(&g->body, (ins->op == LAT_OP_DPDX) ? SPV_OP_DPDX : SPV_OP_DPDY, 4);
            spv_push(&g->body, g->t_f32); spv_push(&g->body, res);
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

/*
 * Vertex/fragment interface Locations. Every backend (SPIR-V, GLSL, HLSL TEXCOORDn, MSL
 * attribute(n)/user(locn)/color(n), WGSL @location(n)) uses this one rule so stages link the same
 * way everywhere:
 *   - The table params a stage reads get consecutive input ranges in declaration order, one
 *     location per field: input location = range start + field index.
 *   - The table params it writes get consecutive output ranges for their fields >= 4 (fields 0..3
 *     are gl_Position / colour 0): output location = range start + field index - 4, where the
 *     first range starts at 0 in a vertex stage and at 1 in a fragment stage.
 * Locations follow field indices, not which fields a stage touches, so a vertex output table and
 * a fragment input table that list the same varyings in the same order always match.
 * Fields with no interface variable get -1.
 */
static void gpu_stage_locations(const LatModule *mod, const LatKernel *k, bool is_vertex,
                                int in_loc[LAT_MAX_PARAMS][LAT_MAX_TABLE_FIELDS],
                                int out_loc[LAT_MAX_PARAMS][LAT_MAX_TABLE_FIELDS]) {
    int in_start = 0, out_start = is_vertex ? 0 : 1;
    for (int p = 0; p < k->param_count; p++) {
        for (int f = 0; f < LAT_MAX_TABLE_FIELDS; f++) in_loc[p][f] = out_loc[p][f] = -1;
        if (k->params[p].kind != LAT_PARAM_TABLE) continue;
        int nfields = mod->tables[k->params[p].table_idx].field_count;
        for (int f = 0; f < nfields; f++) {
            if (k->reads_mask[p] & (1u << f)) in_loc[p][f] = in_start + f;
            if ((k->writes_mask[p] & (1u << f)) && f >= 4) out_loc[p][f] = out_start + f - 4;
        }
        if (k->reads_mask[p] != 0) in_start += nfields;
        if (k->writes_mask[p] != 0 && nfields > 4) out_start += nfields - 4;
    }
}

/* Returns the first set-0 binding >= *next that no param claims with an explicit
 * @binding(0, n), and advances *next past it. Compute SSBOs and then ubo/sampler params without
 * @binding are numbered this way, so they never collide with an explicit binding. */
static uint32_t spv_take_auto_binding(const LatKernel *k, uint32_t *next) {
    for (;;) {
        bool claimed = false;
        for (int q = 0; q < k->param_count; q++) {
            if (k->params[q].binding >= 0 && k->params[q].desc_set == 0 &&
                (uint32_t)k->params[q].binding == *next) {
                claimed = true;
                break;
            }
        }
        if (!claimed) return (*next)++;
        (*next)++;
    }
}

/* Sema already rejects these kernels for non-SPIR-V plans; this keeps a backend from silently
 * emitting nothing for an op it doesn't implement if a kernel gets here anyway. */
static bool gpu_has_spirv_only_ops(const LatLowered *low, const char *backend) {
    int i = lat_find_spirv_only_inst(low);
    if (i < 0) return false;
    fprintf(stderr, "%s backend error: kernel '%s' uses '%s', which only SPIR-V targets support\n",
            backend, low->mod->kernels[low->kernel_idx].name, lat_op_name(low->insts[i].op));
    return true;
}

/*
 * Guarded blocks for compute kernels that use barrier(). OpControlBarrier must be reached in
 * uniform control flow, so such kernels are not wrapped in `if (gid < count)`; instead every
 * memory access of an out-of-range invocation is skipped individually while all invocations
 * still reach every barrier.
 */
typedef struct { uint32_t then_label, else_label, merge_label; } SpvGuard;

/* if (cond) { ...  -- closed by spv_guard_end or spv_guard_end_value */
static SpvGuard spv_guard_begin(SpvGen *g, uint32_t cond) {
    SpvGuard gd = { spv_id(g), spv_id(g), spv_id(g) };
    spv_op(&g->body, SPV_OP_SELECTION_MERGE, 3); spv_push(&g->body, gd.merge_label); spv_push(&g->body, 0);
    spv_op(&g->body, SPV_OP_BRANCH_COND, 4); spv_push(&g->body, cond); spv_push(&g->body, gd.then_label); spv_push(&g->body, gd.else_label);
    spv_op(&g->body, SPV_OP_LABEL, 2); spv_push(&g->body, gd.then_label);
    return gd;
}

static void spv_guard_close(SpvGen *g, SpvGuard gd) {
    spv_op(&g->body, SPV_OP_BRANCH, 2); spv_push(&g->body, gd.merge_label);
    spv_op(&g->body, SPV_OP_LABEL, 2); spv_push(&g->body, gd.else_label);
    spv_op(&g->body, SPV_OP_BRANCH, 2); spv_push(&g->body, gd.merge_label);
    spv_op(&g->body, SPV_OP_LABEL, 2); spv_push(&g->body, gd.merge_label);
}

static void spv_guard_end(SpvGen *g, SpvGuard gd) { spv_guard_close(g, gd); }

/* Closes the guard and returns `cond ? f32 value : undef`; the then-block must be one block. */
static uint32_t spv_guard_end_value(SpvGen *g, SpvGuard gd, uint32_t value) {
    spv_guard_close(g, gd);
    uint32_t undef = spv_id(g);
    spv_op(&g->types, 1 /* OpUndef */, 3); spv_push(&g->types, g->t_f32); spv_push(&g->types, undef);
    uint32_t phi = spv_id(g);
    spv_op(&g->body, 245 /* OpPhi */, 7); spv_push(&g->body, g->t_f32); spv_push(&g->body, phi);
    spv_push(&g->body, value); spv_push(&g->body, gd.then_label);
    spv_push(&g->body, undef); spv_push(&g->body, gd.else_label);
    return phi;
}

static bool lat_lowered_has_barrier(const LatLowered *low) {
    for (int i = 0; i < low->inst_count; i++) {
        if (!low->insts[i].dead && low->insts[i].op == LAT_OP_BARRIER) return true;
    }
    return false;
}

/* Shared vertex/fragment restrictions so SPIR-V and the text emitters accept the same kernels */
static bool gpu_check_graphics_stage(const LatModule *mod, const LatKernel *k, const LatLowered *low,
                                     bool is_fragment, const char *backend) {
    if (low->where_inst >= 0) {
        /* A skipped store would leave the stage outputs undefined, not unchanged */
        fprintf(stderr, "%s backend error: 'where' predicates are only supported in compute shaders\n", backend);
        return false;
    }
    for (int i = 0; i < low->inst_count; i++) {
        LatOp op = low->insts[i].op;
        if (low->insts[i].dead) continue;
        if (op == LAT_OP_BARRIER || op == LAT_OP_SHARED_LOAD || op == LAT_OP_SHARED_STORE) {
            /* Workgroups (and so barriers and Workgroup memory) exist only in compute shaders */
            fprintf(stderr, "%s backend error: kernel '%s' uses '%s', which is only supported in compute shaders\n",
                    backend, k->name, lat_op_name(op));
            return false;
        }
    }
    if (!is_fragment) return true;
    int in_loc[LAT_MAX_PARAMS][LAT_MAX_TABLE_FIELDS], out_loc[LAT_MAX_PARAMS][LAT_MAX_TABLE_FIELDS];
    gpu_stage_locations(mod, k, false, in_loc, out_loc);
    for (int p = 0; p < k->param_count; p++) {
        for (int f = 0; f < LAT_MAX_TABLE_FIELDS; f++) {
            if (out_loc[p][f] < GPU_MAX_COLOR_TARGETS) continue;
            const LatTable *tbl = &mod->tables[k->params[p].table_idx];
            fprintf(stderr, "%s backend error: fragment kernel '%s' writes %s.%s to colour location %d; "
                    "only locations 0..%d exist (colour 0 holds fields 0..3, field n >= 4 of the first "
                    "written table goes to location n - 3)\n",
                    backend, k->name, k->params[p].name, tbl->fields[f].name, out_loc[p][f],
                    GPU_MAX_COLOR_TARGETS - 1);
            return false;
        }
    }
    return true;
}

bool lat_emit_spirv_mem(const LatLowered *low, uint8_t **out_buf, size_t *out_bytes, double *out_us) {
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

    /* PushConstant block: [0]=count(u32) (for compute), scalar f32 params, then the push_constant
     * params' fields at the byte offsets lat_push_constant_layout gives (the host struct layout) */
    bool is_compute = (pl->target == LAT_TARGET_SPIRV_COMP);
    bool is_vertex  = (pl->target == LAT_TARGET_SPIRV_VERT);
    int pc_param_base[LAT_MAX_PARAMS]; /* member index of each push_constant param's field 0 */
    memset(pc_param_base, 0, sizeof(pc_param_base));
    uint32_t pc_field_offset[LAT_MAX_PARAMS][LAT_MAX_FIELDS];
    lat_push_constant_layout(mod, k, is_compute, pc_field_offset);
    int pc_members = (is_compute ? 1 : 0) + k->scalar_param_count;
    for (int p = 0; p < k->param_count; p++) {
        if (k->params[p].kind == LAT_PARAM_PUSH_CONST) {
            pc_param_base[p] = pc_members;
            pc_members += mod->tables[k->params[p].table_idx].field_count;
        }
    }
    uint32_t pc_var = 0;
    if (pc_members > 0) {
        /* Pre-resolve member types so lazy OpTypeInt emissions don't interleave into OpTypeStruct */
        uint32_t *pc_mtypes = (uint32_t *)malloc((size_t)pc_members * sizeof(uint32_t));
        uint32_t *pc_moffsets = (uint32_t *)malloc((size_t)pc_members * sizeof(uint32_t));
        if (!pc_mtypes || !pc_moffsets) {
            free(pc_mtypes);
            free(pc_moffsets);
            free(g.decos.words); free(g.types.words); free(g.body.words);
            return false;
        }
        int mi = 0;
        if (is_compute) { pc_moffsets[mi] = 0; pc_mtypes[mi++] = g.t_u32; }
        for (int s = 0; s < k->scalar_param_count; s++) { pc_moffsets[mi] = (uint32_t)mi * 4; pc_mtypes[mi++] = g.t_f32; }
        for (int p = 0; p < k->param_count; p++) {
            if (k->params[p].kind != LAT_PARAM_PUSH_CONST) continue;
            const LatTable *tbl = &mod->tables[k->params[p].table_idx];
            for (int f = 0; f < tbl->field_count; f++) {
                pc_moffsets[mi] = pc_field_offset[p][f];
                pc_mtypes[mi++] = spv_block_member_type(&g, tbl->fields[f].type, true);
            }
        }
        uint32_t t_pc_st = spv_id(&g);
        spv_op(&g.types, SPV_OP_TYPE_STRUCT, (uint32_t)(2 + pc_members));
        spv_push(&g.types, t_pc_st);
        for (int m = 0; m < pc_members; m++) spv_push(&g.types, pc_mtypes[m]);
        spv_decorate(&g.decos, t_pc_st, SPV_DEC_BLOCK, false, 0);
        for (int m = 0; m < pc_members; m++) {
            spv_member_decorate(&g.decos, t_pc_st, (uint32_t)m, SPV_DEC_OFFSET, pc_moffsets[m]);
        }
        free(pc_mtypes);
        free(pc_moffsets);
        uint32_t t_ptr_pc = spv_id(&g);
        spv_op(&g.types, SPV_OP_TYPE_POINTER, 4); spv_push(&g.types, t_ptr_pc); spv_push(&g.types, SPV_SC_PUSH_CONST); spv_push(&g.types, t_pc_st);
        pc_var = spv_id(&g);
        spv_op(&g.types, SPV_OP_VARIABLE, 4); spv_push(&g.types, t_ptr_pc); spv_push(&g.types, pc_var); spv_push(&g.types, SPV_SC_PUSH_CONST);
    }

    /* Dynamic buffer so shaders with many Input/Output variables never truncate OpEntryPoint */
    SpvBuf iface_vars = {0};
    uint32_t field_vars[LAT_MAX_PARAMS][LAT_MAX_TABLE_FIELDS];
    uint32_t field_out_vars[LAT_MAX_PARAMS][LAT_MAX_TABLE_FIELDS];
    uint32_t field_elem_ptr[LAT_MAX_PARAMS][LAT_MAX_TABLE_FIELDS]; /* compute: pointer-to-element type */
    LatScalarType field_ty[LAT_MAX_PARAMS][LAT_MAX_TABLE_FIELDS];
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
    uint32_t ubo_vars[LAT_MAX_PARAMS];
    uint32_t sampler_vars[LAT_MAX_PARAMS];
    uint32_t ssbo_vars[LAT_MAX_PARAMS];
    memset(ubo_vars, 0, sizeof(ubo_vars));
    memset(sampler_vars, 0, sizeof(sampler_vars));
    memset(ssbo_vars, 0, sizeof(ssbo_vars));
    uint32_t next_auto_binding = 0;

    if (is_compute) {
        /* gl_GlobalInvocationID */
        g.t_ptr_in_uvec3 = spv_id(&g);
        spv_op(&g.types, SPV_OP_TYPE_POINTER, 4); spv_push(&g.types, g.t_ptr_in_uvec3); spv_push(&g.types, SPV_SC_INPUT); spv_push(&g.types, g.t_uvec3);
        gl_gid_var = spv_id(&g);
        spv_op(&g.types, SPV_OP_VARIABLE, 4); spv_push(&g.types, g.t_ptr_in_uvec3); spv_push(&g.types, gl_gid_var); spv_push(&g.types, SPV_SC_INPUT);
        spv_decorate(&g.decos, gl_gid_var, SPV_DEC_BUILTIN, true, 28 /* GlobalInvocationId */);
        spv_push(&iface_vars, gl_gid_var);
        /* gl_NumWorkGroups: the row pitch of a 2D dispatch (see the flat index in main) */
        gl_nwg_var = spv_id(&g);
        spv_op(&g.types, SPV_OP_VARIABLE, 4); spv_push(&g.types, g.t_ptr_in_uvec3); spv_push(&g.types, gl_nwg_var); spv_push(&g.types, SPV_SC_INPUT);
        spv_decorate(&g.decos, gl_nwg_var, SPV_DEC_BUILTIN, true, 24 /* NumWorkgroups */);
        spv_push(&iface_vars, gl_nwg_var);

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
                spv_decorate(&g.decos, v, SPV_DEC_BINDING, true, spv_take_auto_binding(k, &next_auto_binding));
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
        spv_push(&iface_vars, out_vec4_var);

        int in_loc[LAT_MAX_PARAMS][LAT_MAX_TABLE_FIELDS], out_loc[LAT_MAX_PARAMS][LAT_MAX_TABLE_FIELDS];
        gpu_stage_locations(mod, k, is_vertex, in_loc, out_loc);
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
                if (in_loc[p][f] >= 0) {
                    uint32_t ptr_t = is_int ? spv_ptr_type(&g, &g.t_ptr_in_int[ii], SPV_SC_INPUT, spv_field_int_type(&g, ft))
                                            : g.t_ptr_in_f32;
                    uint32_t v = spv_id(&g);
                    spv_op(&g.types, SPV_OP_VARIABLE, 4); spv_push(&g.types, ptr_t); spv_push(&g.types, v); spv_push(&g.types, SPV_SC_INPUT);
                    spv_decorate(&g.decos, v, SPV_DEC_LOCATION, true, (uint32_t)in_loc[p][f]);
                    if (is_int && !is_vertex) spv_decorate(&g.decos, v, SPV_DEC_FLAT, false, 0);
                    field_vars[p][f] = v;
                    spv_push(&iface_vars, v);
                }
                if (out_loc[p][f] >= 0) {
                    /* Fields 0..3 go into out_vec4_var (gl_Position / fragColor); fields 4+ are extra varyings */
                    uint32_t ptr_t = is_int ? spv_ptr_type(&g, &g.t_ptr_out_int[ii], SPV_SC_OUTPUT, spv_field_int_type(&g, ft))
                                            : g.t_ptr_out_f32;
                    uint32_t v = spv_id(&g);
                    spv_op(&g.types, SPV_OP_VARIABLE, 4); spv_push(&g.types, ptr_t); spv_push(&g.types, v); spv_push(&g.types, SPV_SC_OUTPUT);
                    spv_decorate(&g.decos, v, SPV_DEC_LOCATION, true, (uint32_t)out_loc[p][f]);
                    if (is_int && is_vertex) spv_decorate(&g.decos, v, SPV_DEC_FLAT, false, 0);
                    field_out_vars[p][f] = v;
                    spv_push(&iface_vars, v);
                }
            }
        }
    }

    /* Emit UBOs, combined image samplers, storage images, and SSBOs */
    bool ssbo_written[LAT_MAX_PARAMS];
    memset(ssbo_written, 0, sizeof(ssbo_written));
    bool uses_shared = false;
    for (int i = 0; i < low->inst_count; i++) {
        if (low->insts[i].op == LAT_OP_STORE_SSBO && low->insts[i].arg2 >= 0 && low->insts[i].arg2 < LAT_MAX_PARAMS) {
            ssbo_written[low->insts[i].arg2] = true;
        }
        if (low->insts[i].op == LAT_OP_SHARED_LOAD || low->insts[i].op == LAT_OP_SHARED_STORE) {
            uses_shared = true;
        }
    }
    if (uses_shared) {
        uint32_t c_1024 = spv_get_uconst(&g, 1024);
        uint32_t t_arr = spv_id(&g);
        spv_op(&g.types, SPV_OP_TYPE_ARRAY, 4);
        spv_push(&g.types, t_arr); spv_push(&g.types, g.t_f32); spv_push(&g.types, c_1024);
        uint32_t t_ptr_arr = spv_id(&g);
        spv_op(&g.types, SPV_OP_TYPE_POINTER, 4);
        spv_push(&g.types, t_ptr_arr); spv_push(&g.types, SPV_SC_WORKGROUP); spv_push(&g.types, t_arr);
        g.wg_shared_var = spv_id(&g);
        spv_op(&g.types, SPV_OP_VARIABLE, 4);
        spv_push(&g.types, t_ptr_arr); spv_push(&g.types, g.wg_shared_var); spv_push(&g.types, SPV_SC_WORKGROUP);
    }
    for (int p = 0; p < k->param_count; p++) {
        const LatParam *pm = &k->params[p];
        if (pm->kind != LAT_PARAM_UBO && pm->kind != LAT_PARAM_SAMPLER2D &&
            pm->kind != LAT_PARAM_SAMPLER2D_SHADOW && pm->kind != LAT_PARAM_SSBO &&
            pm->kind != LAT_PARAM_SAMPLER_CUBE && pm->kind != LAT_PARAM_SAMPLER_2D_ARRAY &&
            pm->kind != LAT_PARAM_IMAGE2D) {
            continue;
        }
        uint32_t dset = (uint32_t)pm->desc_set;
        uint32_t bind = (pm->binding >= 0) ? (uint32_t)pm->binding
                                           : spv_take_auto_binding(k, &next_auto_binding);

        if (pm->kind == LAT_PARAM_UBO) {
            const LatTable *tbl = &mod->tables[pm->table_idx];
            /* Pre-resolve member types so lazy OpTypeInt emissions don't interleave into OpTypeStruct */
            uint32_t ubo_mtypes[LAT_MAX_FIELDS];
            uint32_t ubo_moffsets[LAT_MAX_FIELDS];
            for (int f = 0; f < tbl->field_count; f++) {
                ubo_mtypes[f] = spv_block_member_type(&g, tbl->fields[f].type, false);
            }
            lat_block_field_offsets(tbl, 0, ubo_moffsets);
            uint32_t t_ubo_st = spv_id(&g);
            spv_op(&g.types, SPV_OP_TYPE_STRUCT, (uint32_t)(2 + tbl->field_count));
            spv_push(&g.types, t_ubo_st);
            for (int f = 0; f < tbl->field_count; f++) spv_push(&g.types, ubo_mtypes[f]);
            spv_decorate(&g.decos, t_ubo_st, SPV_DEC_BLOCK, false, 0);
            for (int f = 0; f < tbl->field_count; f++) {
                spv_member_decorate(&g.decos, t_ubo_st, (uint32_t)f, SPV_DEC_OFFSET, ubo_moffsets[f]);
            }
            uint32_t t_ptr_ubo = spv_id(&g);
            spv_op(&g.types, SPV_OP_TYPE_POINTER, 4);
            spv_push(&g.types, t_ptr_ubo);
            spv_push(&g.types, SPV_SC_UNIFORM);
            spv_push(&g.types, t_ubo_st);
            uint32_t v = spv_id(&g);
            spv_op(&g.types, SPV_OP_VARIABLE, 4);
            spv_push(&g.types, t_ptr_ubo);
            spv_push(&g.types, v);
            spv_push(&g.types, SPV_SC_UNIFORM);
            spv_decorate(&g.decos, v, SPV_DEC_DESCRIPTOR_SET, true, dset);
            spv_decorate(&g.decos, v, SPV_DEC_BINDING, true, bind);
            ubo_vars[p] = v;
        } else if (pm->kind == LAT_PARAM_SSBO) {
            if (!g.t_ptr_ssbo_f32) {
                uint32_t t_rarr = spv_id(&g);
                spv_op(&g.types, SPV_OP_TYPE_RUNTIME_ARR, 3); spv_push(&g.types, t_rarr); spv_push(&g.types, g.t_f32);
                spv_decorate(&g.decos, t_rarr, SPV_DEC_ARRAY_STRIDE, true, 4);
                uint32_t t_ssbo = spv_id(&g);
                spv_op(&g.types, SPV_OP_TYPE_STRUCT, 3); spv_push(&g.types, t_ssbo); spv_push(&g.types, t_rarr);
                spv_decorate(&g.decos, t_ssbo, SPV_DEC_BUFFER_BLOCK, false, 0);
                spv_member_decorate(&g.decos, t_ssbo, 0, SPV_DEC_OFFSET, 0);
                g.t_ptr_ssbo_f32 = spv_id(&g);
                spv_op(&g.types, SPV_OP_TYPE_POINTER, 4);
                spv_push(&g.types, g.t_ptr_ssbo_f32); spv_push(&g.types, SPV_SC_UNIFORM); spv_push(&g.types, t_ssbo);
            }
            uint32_t v = spv_id(&g);
            spv_op(&g.types, SPV_OP_VARIABLE, 4);
            spv_push(&g.types, g.t_ptr_ssbo_f32); spv_push(&g.types, v); spv_push(&g.types, SPV_SC_UNIFORM);
            spv_decorate(&g.decos, v, SPV_DEC_DESCRIPTOR_SET, true, dset);
            spv_decorate(&g.decos, v, SPV_DEC_BINDING, true, bind);
            if (!ssbo_written[p]) spv_decorate(&g.decos, v, SPV_DEC_NON_WRITABLE, false, 0);
            ssbo_vars[p] = v;
        } else if (pm->kind == LAT_PARAM_SAMPLER_CUBE || pm->kind == LAT_PARAM_SAMPLER_2D_ARRAY) {
            bool is_cube = (pm->kind == LAT_PARAM_SAMPLER_CUBE);
            uint32_t *t_img = is_cube ? &g.t_img_cube : &g.t_img_2d_arr;
            uint32_t *t_si  = is_cube ? &g.t_sampled_img_cube : &g.t_sampled_img_2d_arr;
            uint32_t *t_ptr = is_cube ? &g.t_ptr_sampler_cube : &g.t_ptr_sampler_2d_arr;
            if (!*t_ptr) {
                *t_img = spv_id(&g);
                /* OpTypeImage f32 Dim(3=Cube,1=2D) Depth=0 Arrayed(0/1) MS=0 Sampled=1 Format=Unknown(0) */
                spv_op(&g.types, SPV_OP_TYPE_IMAGE, 9);
                spv_push(&g.types, *t_img); spv_push(&g.types, g.t_f32);
                spv_push(&g.types, is_cube ? 3u : 1u); spv_push(&g.types, 0u);
                spv_push(&g.types, is_cube ? 0u : 1u); spv_push(&g.types, 0u);
                spv_push(&g.types, 1u); spv_push(&g.types, 0u);
                *t_si = spv_id(&g);
                spv_op(&g.types, SPV_OP_TYPE_SAMPLED_IMAGE, 3);
                spv_push(&g.types, *t_si); spv_push(&g.types, *t_img);
                *t_ptr = spv_id(&g);
                spv_op(&g.types, SPV_OP_TYPE_POINTER, 4);
                spv_push(&g.types, *t_ptr); spv_push(&g.types, SPV_SC_UNIFORM_CONST); spv_push(&g.types, *t_si);
            }
            uint32_t v = spv_id(&g);
            spv_op(&g.types, SPV_OP_VARIABLE, 4);
            spv_push(&g.types, *t_ptr); spv_push(&g.types, v); spv_push(&g.types, SPV_SC_UNIFORM_CONST);
            spv_decorate(&g.decos, v, SPV_DEC_DESCRIPTOR_SET, true, dset);
            spv_decorate(&g.decos, v, SPV_DEC_BINDING, true, bind);
            sampler_vars[p] = v;
        } else if (pm->kind == LAT_PARAM_IMAGE2D) {
            if (!g.t_ptr_image2d) {
                g.t_img_storage_2d = spv_id(&g);
                /* OpTypeImage f32 2D(1) Depth=0 Arrayed=0 MS=0 Sampled=2(Storage) Format=Rgba32f(1) */
                spv_op(&g.types, SPV_OP_TYPE_IMAGE, 9);
                spv_push(&g.types, g.t_img_storage_2d); spv_push(&g.types, g.t_f32);
                spv_push(&g.types, 1u); spv_push(&g.types, 0u); spv_push(&g.types, 0u);
                spv_push(&g.types, 0u); spv_push(&g.types, 2u); spv_push(&g.types, 1u);
                g.t_ptr_image2d = spv_id(&g);
                spv_op(&g.types, SPV_OP_TYPE_POINTER, 4);
                spv_push(&g.types, g.t_ptr_image2d); spv_push(&g.types, SPV_SC_UNIFORM_CONST); spv_push(&g.types, g.t_img_storage_2d);
            }
            uint32_t v = spv_id(&g);
            spv_op(&g.types, SPV_OP_VARIABLE, 4);
            spv_push(&g.types, g.t_ptr_image2d); spv_push(&g.types, v); spv_push(&g.types, SPV_SC_UNIFORM_CONST);
            spv_decorate(&g.decos, v, SPV_DEC_DESCRIPTOR_SET, true, dset);
            spv_decorate(&g.decos, v, SPV_DEC_BINDING, true, bind);
            sampler_vars[p] = v;
        } else {
            bool is_shadow = (pm->kind == LAT_PARAM_SAMPLER2D_SHADOW);
            uint32_t t_ptr_s = spv_sampler2d_ptr_type(&g, is_shadow);
            uint32_t v = spv_id(&g);
            spv_op(&g.types, SPV_OP_VARIABLE, 4);
            spv_push(&g.types, t_ptr_s);
            spv_push(&g.types, v);
            spv_push(&g.types, SPV_SC_UNIFORM_CONST);
            spv_decorate(&g.decos, v, SPV_DEC_DESCRIPTOR_SET, true, dset);
            spv_decorate(&g.decos, v, SPV_DEC_BINDING, true, bind);
            sampler_vars[p] = v;
        }
    }

    /* Emit main() function body */
    spv_op(&g.body, SPV_OP_FUNCTION, 5);
    spv_push(&g.body, g.t_void); spv_push(&g.body, fn_main); spv_push(&g.body, 0); spv_push(&g.body, g.t_fn);
    uint32_t lbl_entry = spv_id(&g);
    spv_op(&g.body, SPV_OP_LABEL, 2); spv_push(&g.body, lbl_entry);

    uint32_t gid_x = 0;
    uint32_t lbl_end = spv_id(&g);
    /* barrier() must be reached by the whole workgroup: no `if (gid < count)` around the body */
    bool uniform_barriers = is_compute && lat_lowered_has_barrier(low);
    uint32_t in_range = 0;  /* gid < count, when uniform_barriers */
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
        if (uniform_barriers) {
            in_range = in_b;  /* each memory access is guarded instead (see SpvGuard) */
        } else {
            uint32_t lbl_work = spv_id(&g);
            spv_op(&g.body, SPV_OP_SELECTION_MERGE, 3); spv_push(&g.body, lbl_end); spv_push(&g.body, 0);
            spv_op(&g.body, SPV_OP_BRANCH_COND, 4); spv_push(&g.body, in_b); spv_push(&g.body, lbl_work); spv_push(&g.body, lbl_end);
            spv_op(&g.body, SPV_OP_LABEL, 2); spv_push(&g.body, lbl_work);
        }
    }

    uint32_t val_id[LAT_MAX_INSTS];
    memset(val_id, 0, sizeof(val_id));
    uint32_t loaded_field_id[LAT_MAX_PARAMS][LAT_MAX_TABLE_FIELDS];
    memset(loaded_field_id, 0, sizeof(loaded_field_id));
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
            if (ins->arg1 < LAT_MAX_TABLE_FIELDS && loaded_field_id[ins->arg0][ins->arg1]) {
                val_id[i] = loaded_field_id[ins->arg0][ins->arg1];
                continue;
            }
            uint32_t var = field_vars[ins->arg0][ins->arg1];
            LatScalarType ft = field_ty[ins->arg0][ins->arg1];
            uint32_t load_t = (ft == LAT_TYPE_F32) ? g.t_f32 :
                              is_compute ? spv_field_elem_type(&g, ft) : spv_field_int_type(&g, ft);
            uint32_t v = spv_id(&g);
            SpvGuard guard = {0};
            if (uniform_barriers) guard = spv_guard_begin(&g, in_range);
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
            if (uniform_barriers) v = spv_guard_end_value(&g, guard, v);
            if (ins->arg1 < LAT_MAX_TABLE_FIELDS) loaded_field_id[ins->arg0][ins->arg1] = v;
            val_id[i] = v;
        } else if (ins->op == LAT_OP_STORE_FIELD) {
            SpvGuard guard = {0};
            if (uniform_barriers) {
                /* Per-store guard (a selection spanning a later barrier would make it non-uniform) */
                uint32_t cond = in_range;
                if (low->where_inst >= 0) {
                    cond = spv_id(&g);
                    spv_op(&g.body, SPV_OP_LOGICAL_AND, 5); spv_push(&g.body, g.t_bool); spv_push(&g.body, cond);
                    spv_push(&g.body, in_range); spv_push(&g.body, val_id[low->where_inst]);
                }
                guard = spv_guard_begin(&g, cond);
            } else if (low->where_inst >= 0 && !in_where) {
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
                if (uniform_barriers) spv_guard_end(&g, guard);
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
        } else if (ins->op == LAT_OP_LOAD_PUSH_CONST) {
            int pidx = ins->arg0, fidx = ins->arg1;
            LatScalarType ft = mod->tables[k->params[pidx].table_idx].fields[fidx].type;
            val_id[i] = spv_emit_block_member_load(&g, pc_var, (uint32_t)(pc_param_base[pidx] + fidx), ft, true);
        } else if (ins->op == LAT_OP_LOAD_UBO) {
            int pidx = ins->arg0, fidx = ins->arg1;
            LatScalarType ft = mod->tables[k->params[pidx].table_idx].fields[fidx].type;
            val_id[i] = spv_emit_block_member_load(&g, ubo_vars[pidx], (uint32_t)fidx, ft, false);
        } else if (ins->op == LAT_OP_LOAD_SSBO) {
            uint32_t idx_f = val_id[ins->arg0];
            int pidx = ins->arg1;
            SpvGuard guard = {0};
            if (uniform_barriers) guard = spv_guard_begin(&g, in_range);
            uint32_t uidx = spv_id(&g);
            spv_op(&g.body, SPV_OP_CONVERT_F_TO_U, 4);
            spv_push(&g.body, g.t_u32); spv_push(&g.body, uidx); spv_push(&g.body, idx_f);
            uint32_t ptr_t = spv_ptr_type(&g, &g.t_ptr_unif_f32, SPV_SC_UNIFORM, g.t_f32);
            uint32_t ptr = spv_id(&g);
            spv_op(&g.body, SPV_OP_ACCESS_CHAIN, 6);
            spv_push(&g.body, ptr_t); spv_push(&g.body, ptr);
            spv_push(&g.body, ssbo_vars[pidx]); spv_push(&g.body, g.c_u32_0); spv_push(&g.body, uidx);
            uint32_t v = spv_id(&g);
            spv_op(&g.body, SPV_OP_LOAD, 4);
            spv_push(&g.body, g.t_f32); spv_push(&g.body, v); spv_push(&g.body, ptr);
            val_id[i] = uniform_barriers ? spv_guard_end_value(&g, guard, v) : v;
        } else if (ins->op == LAT_OP_STORE_SSBO) {
            uint32_t idx_f = val_id[ins->arg0];
            uint32_t val_f = val_id[ins->arg1];
            int pidx = ins->arg2;
            SpvGuard guard = {0};
            if (uniform_barriers) guard = spv_guard_begin(&g, in_range);
            uint32_t uidx = spv_id(&g);
            spv_op(&g.body, SPV_OP_CONVERT_F_TO_U, 4);
            spv_push(&g.body, g.t_u32); spv_push(&g.body, uidx); spv_push(&g.body, idx_f);
            uint32_t ptr_t = spv_ptr_type(&g, &g.t_ptr_unif_f32, SPV_SC_UNIFORM, g.t_f32);
            uint32_t ptr = spv_id(&g);
            spv_op(&g.body, SPV_OP_ACCESS_CHAIN, 6);
            spv_push(&g.body, ptr_t); spv_push(&g.body, ptr);
            spv_push(&g.body, ssbo_vars[pidx]); spv_push(&g.body, g.c_u32_0); spv_push(&g.body, uidx);
            spv_op(&g.body, SPV_OP_STORE, 3);
            spv_push(&g.body, ptr); spv_push(&g.body, val_f);
            if (uniform_barriers) spv_guard_end(&g, guard);
        } else if (ins->op == LAT_OP_SHARED_LOAD || ins->op == LAT_OP_SHARED_STORE) {
            SpvGuard guard = {0};
            if (uniform_barriers) guard = spv_guard_begin(&g, in_range);
            uint32_t uidx = spv_id(&g);
            spv_op(&g.body, SPV_OP_CONVERT_F_TO_U, 4);
            spv_push(&g.body, g.t_u32); spv_push(&g.body, uidx); spv_push(&g.body, val_id[ins->arg0]);
            uint32_t ptr_t = spv_ptr_type(&g, &g.t_ptr_wg_f32, SPV_SC_WORKGROUP, g.t_f32);
            uint32_t ptr = spv_id(&g);
            spv_op(&g.body, SPV_OP_ACCESS_CHAIN, 5);
            spv_push(&g.body, ptr_t); spv_push(&g.body, ptr);
            spv_push(&g.body, g.wg_shared_var); spv_push(&g.body, uidx);
            if (ins->op == LAT_OP_SHARED_LOAD) {
                uint32_t v = spv_id(&g);
                spv_op(&g.body, SPV_OP_LOAD, 4);
                spv_push(&g.body, g.t_f32); spv_push(&g.body, v); spv_push(&g.body, ptr);
                val_id[i] = uniform_barriers ? spv_guard_end_value(&g, guard, v) : v;
            } else {
                spv_op(&g.body, SPV_OP_STORE, 3);
                spv_push(&g.body, ptr); spv_push(&g.body, val_id[ins->arg1]);
                if (uniform_barriers) spv_guard_end(&g, guard);
            }
        } else if (ins->op == LAT_OP_BARRIER) {
            uint32_t c_wg = spv_get_uconst(&g, 2u);     /* Scope::Workgroup */
            uint32_t c_sem = spv_get_uconst(&g, 0x108u);/* AcquireRelease | WorkgroupMemory */
            spv_op(&g.body, SPV_OP_CONTROL_BARRIER, 4);
            spv_push(&g.body, c_wg); spv_push(&g.body, c_wg); spv_push(&g.body, c_sem);
        } else if (ins->op == LAT_OP_SAMPLE_CUBE_CH || ins->op == LAT_OP_SAMPLE_ARRAY_CH) {
            bool is_cube = (ins->op == LAT_OP_SAMPLE_CUBE_CH);
            int pidx = ins->off_x;
            uint32_t ch = (uint32_t)ins->off_y;
            if (!g.t_vec3) {
                g.t_vec3 = spv_id(&g);
                spv_op(&g.types, SPV_OP_TYPE_VECTOR, 4);
                spv_push(&g.types, g.t_vec3); spv_push(&g.types, g.t_f32); spv_push(&g.types, 3u);
            }
            uint32_t coord = spv_id(&g);
            spv_op(&g.body, SPV_OP_COMPOSITE_CONSTR, 6);
            spv_push(&g.body, g.t_vec3); spv_push(&g.body, coord);
            spv_push(&g.body, val_id[ins->arg0]); spv_push(&g.body, val_id[ins->arg1]); spv_push(&g.body, val_id[ins->arg2]);
            uint32_t simg = spv_id(&g);
            spv_op(&g.body, SPV_OP_LOAD, 4);
            spv_push(&g.body, is_cube ? g.t_sampled_img_cube : g.t_sampled_img_2d_arr);
            spv_push(&g.body, simg); spv_push(&g.body, sampler_vars[pidx]);
            uint32_t rgba = spv_id(&g);
            if (is_vertex || is_compute) {
                spv_op(&g.body, SPV_OP_IMAGE_SAMPLE_EXPLICIT_LOD, 7);
                spv_push(&g.body, g.t_vec4); spv_push(&g.body, rgba);
                spv_push(&g.body, simg); spv_push(&g.body, coord);
                spv_push(&g.body, 2u /* Lod */); spv_push(&g.body, g.c_f32_0);
            } else {
                spv_op(&g.body, SPV_OP_IMAGE_SAMPLE_IMPLICIT_LOD, 5);
                spv_push(&g.body, g.t_vec4); spv_push(&g.body, rgba);
                spv_push(&g.body, simg); spv_push(&g.body, coord);
            }
            uint32_t comp = spv_id(&g);
            spv_op(&g.body, SPV_OP_COMPOSITE_EXTRACT, 5);
            spv_push(&g.body, g.t_f32); spv_push(&g.body, comp); spv_push(&g.body, rgba); spv_push(&g.body, ch);
            val_id[i] = comp;
        } else if (ins->op == LAT_OP_IMAGE_LOAD_CH || ins->op == LAT_OP_IMAGE_STORE) {
            int pidx = ins->off_x;
            if (!g.t_uvec2) {
                g.t_uvec2 = spv_id(&g);
                spv_op(&g.types, SPV_OP_TYPE_VECTOR, 4);
                spv_push(&g.types, g.t_uvec2); spv_push(&g.types, g.t_u32); spv_push(&g.types, 2u);
            }
            uint32_t ux = spv_id(&g), uy = spv_id(&g);
            spv_op(&g.body, SPV_OP_CONVERT_F_TO_U, 4); spv_push(&g.body, g.t_u32); spv_push(&g.body, ux); spv_push(&g.body, val_id[ins->arg0]);
            spv_op(&g.body, SPV_OP_CONVERT_F_TO_U, 4); spv_push(&g.body, g.t_u32); spv_push(&g.body, uy); spv_push(&g.body, val_id[ins->arg1]);
            uint32_t coord = spv_id(&g);
            spv_op(&g.body, SPV_OP_COMPOSITE_CONSTR, 5);
            spv_push(&g.body, g.t_uvec2); spv_push(&g.body, coord); spv_push(&g.body, ux); spv_push(&g.body, uy);
            SpvGuard guard = {0};
            if (uniform_barriers) guard = spv_guard_begin(&g, in_range);
            uint32_t img = spv_id(&g);
            spv_op(&g.body, SPV_OP_LOAD, 4);
            spv_push(&g.body, g.t_img_storage_2d); spv_push(&g.body, img); spv_push(&g.body, sampler_vars[pidx]);
            if (ins->op == LAT_OP_IMAGE_LOAD_CH) {
                uint32_t rgba = spv_id(&g);
                spv_op(&g.body, SPV_OP_IMAGE_READ, 5);
                spv_push(&g.body, g.t_vec4); spv_push(&g.body, rgba); spv_push(&g.body, img); spv_push(&g.body, coord);
                uint32_t comp = spv_id(&g);
                spv_op(&g.body, SPV_OP_COMPOSITE_EXTRACT, 5);
                spv_push(&g.body, g.t_f32); spv_push(&g.body, comp); spv_push(&g.body, rgba); spv_push(&g.body, (uint32_t)ins->arg2);
                val_id[i] = uniform_barriers ? spv_guard_end_value(&g, guard, comp) : comp;
            } else {
                uint32_t v = val_id[ins->arg2];
                uint32_t texel = spv_id(&g);
                spv_op(&g.body, SPV_OP_COMPOSITE_CONSTR, 7);
                spv_push(&g.body, g.t_vec4); spv_push(&g.body, texel);
                spv_push(&g.body, v); spv_push(&g.body, v); spv_push(&g.body, v); spv_push(&g.body, g.c_f32_1);
                spv_op(&g.body, SPV_OP_IMAGE_WRITE, 4);
                spv_push(&g.body, img); spv_push(&g.body, coord); spv_push(&g.body, texel);
                if (uniform_barriers) spv_guard_end(&g, guard);
            }
        } else if (ins->op == LAT_OP_BIT_AND || ins->op == LAT_OP_BIT_OR ||
                   ins->op == LAT_OP_BIT_XOR || ins->op == LAT_OP_BIT_SHL || ins->op == LAT_OP_BIT_SHR) {
            uint32_t ua = spv_id(&g), ub = spv_id(&g);
            spv_op(&g.body, SPV_OP_CONVERT_F_TO_U, 4); spv_push(&g.body, g.t_u32); spv_push(&g.body, ua); spv_push(&g.body, val_id[ins->arg0]);
            spv_op(&g.body, SPV_OP_CONVERT_F_TO_U, 4); spv_push(&g.body, g.t_u32); spv_push(&g.body, ub); spv_push(&g.body, val_id[ins->arg1]);
            uint32_t bop = (ins->op == LAT_OP_BIT_AND) ? SPV_OP_BITWISE_AND :
                           (ins->op == LAT_OP_BIT_OR)  ? SPV_OP_BITWISE_OR  :
                           (ins->op == LAT_OP_BIT_XOR) ? SPV_OP_BITWISE_XOR :
                           (ins->op == LAT_OP_BIT_SHL) ? SPV_OP_SHIFT_LEFT_LOGICAL : SPV_OP_SHIFT_RIGHT_LOGICAL;
            uint32_t ur = spv_emit_u32_binop(&g, bop, ua, ub);
            val_id[i] = spv_emit_unop(&g, SPV_OP_CONVERT_U_TO_F, g.t_f32, ur);
        } else if (ins->op == LAT_OP_SAMPLE2D_CH || ins->op == LAT_OP_SAMPLE2D_LOD_CH) {
            bool has_lod = (ins->op == LAT_OP_SAMPLE2D_LOD_CH);
            int pidx = ins->off_x;
            uint32_t u_id = val_id[ins->arg0];
            uint32_t v_id = val_id[ins->arg1];
            uint32_t lod_id = has_lod ? val_id[ins->arg2] : 0;
            uint32_t ch = has_lod ? (uint32_t)ins->off_y : (uint32_t)ins->arg2;
            uint32_t rgba = 0;
            for (int c = 0; c < g.sc_count; c++) {
                if (g.sc_param[c] == pidx && g.sc_u[c] == u_id && g.sc_v[c] == v_id && g.sc_lod[c] == lod_id) {
                    rgba = g.sc_vec4[c];
                    break;
                }
            }
            if (!rgba) {
                uint32_t t_v2 = spv_vec2_type(&g);
                uint32_t uv = spv_id(&g);
                spv_op(&g.body, SPV_OP_COMPOSITE_CONSTR, 5);
                spv_push(&g.body, t_v2); spv_push(&g.body, uv); spv_push(&g.body, u_id); spv_push(&g.body, v_id);
                uint32_t si = spv_id(&g);
                spv_op(&g.body, SPV_OP_LOAD, 4);
                spv_push(&g.body, g.t_sampled_img_2d); spv_push(&g.body, si); spv_push(&g.body, sampler_vars[pidx]);
                rgba = spv_id(&g);
                if (!has_lod && !is_compute && !is_vertex) {
                    spv_op(&g.body, SPV_OP_IMAGE_SAMPLE_IMPLICIT_LOD, 5);
                    spv_push(&g.body, g.t_vec4); spv_push(&g.body, rgba); spv_push(&g.body, si); spv_push(&g.body, uv);
                } else {
                    spv_op(&g.body, SPV_OP_IMAGE_SAMPLE_EXPLICIT_LOD, 7);
                    spv_push(&g.body, g.t_vec4); spv_push(&g.body, rgba); spv_push(&g.body, si); spv_push(&g.body, uv);
                    spv_push(&g.body, 2 /* ImageOperands::Lod */); spv_push(&g.body, has_lod ? lod_id : g.c_f32_0);
                }
                if (g.sc_count < 256) {
                    g.sc_param[g.sc_count] = pidx;
                    g.sc_u[g.sc_count] = u_id;
                    g.sc_v[g.sc_count] = v_id;
                    g.sc_lod[g.sc_count] = lod_id;
                    g.sc_vec4[g.sc_count] = rgba;
                    g.sc_count++;
                }
            }
            uint32_t comp = spv_id(&g);
            spv_op(&g.body, SPV_OP_COMPOSITE_EXTRACT, 5);
            spv_push(&g.body, g.t_f32); spv_push(&g.body, comp); spv_push(&g.body, rgba); spv_push(&g.body, ch);
            val_id[i] = comp;
        } else if (ins->op == LAT_OP_SAMPLE2D_SHAD) {
            int pidx = ins->off_x;
            uint32_t u_id = val_id[ins->arg0];
            uint32_t v_id = val_id[ins->arg1];
            uint32_t dref_id = val_id[ins->arg2];
            uint32_t t_v2 = spv_vec2_type(&g);
            uint32_t uv = spv_id(&g);
            spv_op(&g.body, SPV_OP_COMPOSITE_CONSTR, 5);
            spv_push(&g.body, t_v2); spv_push(&g.body, uv); spv_push(&g.body, u_id); spv_push(&g.body, v_id);
            uint32_t si = spv_id(&g);
            spv_op(&g.body, SPV_OP_LOAD, 4);
            spv_push(&g.body, g.t_sampled_img_2d_shadow); spv_push(&g.body, si); spv_push(&g.body, sampler_vars[pidx]);
            uint32_t res = spv_id(&g);
            if (!is_compute && !is_vertex) {
                spv_op(&g.body, SPV_OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD, 6);
                spv_push(&g.body, g.t_f32); spv_push(&g.body, res);
                spv_push(&g.body, si); spv_push(&g.body, uv); spv_push(&g.body, dref_id);
            } else {
                spv_op(&g.body, SPV_OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD, 8);
                spv_push(&g.body, g.t_f32); spv_push(&g.body, res);
                spv_push(&g.body, si); spv_push(&g.body, uv); spv_push(&g.body, dref_id);
                spv_push(&g.body, 2 /* ImageOperands::Lod */); spv_push(&g.body, g.c_f32_0);
            }
            val_id[i] = res;
        } else if (ins->op == LAT_OP_DISCARD) {
            uint32_t cond = val_id[ins->arg0];
            uint32_t lbl_kill = spv_id(&g);
            uint32_t lbl_keep = spv_id(&g);
            spv_op(&g.body, SPV_OP_SELECTION_MERGE, 3); spv_push(&g.body, lbl_keep); spv_push(&g.body, 0);
            spv_op(&g.body, SPV_OP_BRANCH_COND, 4); spv_push(&g.body, cond); spv_push(&g.body, lbl_kill); spv_push(&g.body, lbl_keep);
            spv_op(&g.body, SPV_OP_LABEL, 2); spv_push(&g.body, lbl_kill);
            spv_op(&g.body, SPV_OP_KILL, 1);
            spv_op(&g.body, SPV_OP_LABEL, 2); spv_push(&g.body, lbl_keep);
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
    if (is_compute && !uniform_barriers) {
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
    if (g.needs_ubo_16bit) { spv_op(&out, SPV_OP_CAPABILITY, 2); spv_push(&out, SPV_CAP_UNIFORM_16BIT); }
    if (g.needs_ubo_8bit)  { spv_op(&out, SPV_OP_CAPABILITY, 2); spv_push(&out, SPV_CAP_UNIFORM_8BIT); }
    if (g.needs_pc_16bit)  { spv_op(&out, SPV_OP_CAPABILITY, 2); spv_push(&out, SPV_CAP_PUSH_CONST_16BIT); }
    if (g.needs_pc_8bit)   { spv_op(&out, SPV_OP_CAPABILITY, 2); spv_push(&out, SPV_CAP_PUSH_CONST_8BIT); }
    bool any_16bit = g.needs_16bit || g.needs_ubo_16bit || g.needs_pc_16bit;
    bool any_8bit = g.needs_8bit || g.needs_ubo_8bit || g.needs_pc_8bit;
    const char *exts[3];
    int ext_count = 0;
    if (g.needs_8bit || g.needs_16bit) exts[ext_count++] = "SPV_KHR_storage_buffer_storage_class";
    if (any_16bit) exts[ext_count++] = "SPV_KHR_16bit_storage";
    if (any_8bit)  exts[ext_count++] = "SPV_KHR_8bit_storage";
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
    spv_op(&out, SPV_OP_ENTRY_POINT, 3 + spv_str_words("main") + (uint32_t)iface_vars.len);
    spv_push(&out, exec_model); spv_push(&out, fn_main); spv_push_str(&out, "main");
    for (size_t i = 0; i < iface_vars.len; i++) spv_push(&out, iface_vars.words[i]);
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

    bool ok = !(g.decos.oom || g.types.oom || g.body.oom || iface_vars.oom || out.oom);

    if (ok && out_bytes) *out_bytes = out.len * sizeof(uint32_t);
    if (ok && out_us) *out_us = gpu_now_us() - t0;

    free(iface_vars.words);
    free(g.decos.words); free(g.types.words); free(g.body.words);
    if (ok && out_buf) {
        *out_buf = (uint8_t *)out.words;
    } else {
        free(out.words);
        if (out_buf) *out_buf = NULL;
    }
    return ok;
}



bool lat_emit_spirv(const LatLowered *low, const char *out_path, size_t *out_bytes, double *out_us) {
    uint8_t *buf = NULL;
    size_t len = 0;
    if (!lat_emit_spirv_mem(low, &buf, &len, out_us)) return false;
    bool ok = lat_write_output_file(out_path, buf, len);
    free(buf);
    if (ok && out_bytes) *out_bytes = len;
    return ok;
}



/* Emit a standalone SPIR-V 1.0 compute shader (LocalSize 16x16x1) for a Semiring Matrix Contraction:
 *   C[row, col] = OPLUS_{k=0..K-1} (A[row, k] OTIMES B[k, col])
 * Bindings: set=0 binding=0 (C), binding=1 (A), binding=2 (B); PushConstant { u32 M, N, K }. */
bool lat_emit_spirv_contract_mem(int add_op, int mul_op, uint8_t **out_buf, size_t *out_bytes) {
    SpvGen g;
    memset(&g, 0, sizeof(g));
    g.next_id = 1;
    g.glsl_ext = spv_id(&g);

    uint32_t t_void = spv_id(&g); spv_op(&g.types, SPV_OP_TYPE_VOID, 2); spv_push(&g.types, t_void);
    uint32_t t_bool = spv_id(&g); spv_op(&g.types, SPV_OP_TYPE_BOOL, 2); spv_push(&g.types, t_bool);
    uint32_t t_u32  = spv_id(&g); spv_op(&g.types, SPV_OP_TYPE_INT, 4); spv_push(&g.types, t_u32); spv_push(&g.types, 32); spv_push(&g.types, 0);
    uint32_t t_f32  = spv_id(&g); spv_op(&g.types, SPV_OP_TYPE_FLOAT, 3); spv_push(&g.types, t_f32); spv_push(&g.types, 32);
    uint32_t t_uv3  = spv_id(&g); spv_op(&g.types, SPV_OP_TYPE_VECTOR, 4); spv_push(&g.types, t_uv3); spv_push(&g.types, t_u32); spv_push(&g.types, 3);
    uint32_t t_fn   = spv_id(&g); spv_op(&g.types, SPV_OP_TYPE_FUNCTION, 3); spv_push(&g.types, t_fn); spv_push(&g.types, t_void);

    uint32_t c_u0 = spv_id(&g); spv_op(&g.types, SPV_OP_CONSTANT, 4); spv_push(&g.types, t_u32); spv_push(&g.types, c_u0); spv_push(&g.types, 0);
    uint32_t c_u1 = spv_id(&g); spv_op(&g.types, SPV_OP_CONSTANT, 4); spv_push(&g.types, t_u32); spv_push(&g.types, c_u1); spv_push(&g.types, 1);
    uint32_t c_u2 = spv_id(&g); spv_op(&g.types, SPV_OP_CONSTANT, 4); spv_push(&g.types, t_u32); spv_push(&g.types, c_u2); spv_push(&g.types, 2);
    uint32_t zbits = (add_op == 0) ? 0x00000000u : (add_op == 1) ? 0x7F800000u : 0xFF800000u;
    uint32_t c_zero = spv_id(&g); spv_op(&g.types, SPV_OP_CONSTANT, 4); spv_push(&g.types, t_f32); spv_push(&g.types, c_zero); spv_push(&g.types, zbits);

    /* gl_GlobalInvocationID */
    uint32_t t_pin_uv3 = spv_id(&g); spv_op(&g.types, SPV_OP_TYPE_POINTER, 4); spv_push(&g.types, t_pin_uv3); spv_push(&g.types, SPV_SC_INPUT); spv_push(&g.types, t_uv3);
    uint32_t v_gid = spv_id(&g); spv_op(&g.types, SPV_OP_VARIABLE, 4); spv_push(&g.types, t_pin_uv3); spv_push(&g.types, v_gid); spv_push(&g.types, SPV_SC_INPUT);
    spv_decorate(&g.decos, v_gid, SPV_DEC_BUILTIN, true, 28);

    /* PushConstant { u32 M, N, K } */
    uint32_t t_pc = spv_id(&g); spv_op(&g.types, SPV_OP_TYPE_STRUCT, 5);
    spv_push(&g.types, t_pc); spv_push(&g.types, t_u32); spv_push(&g.types, t_u32); spv_push(&g.types, t_u32);
    spv_decorate(&g.decos, t_pc, SPV_DEC_BLOCK, false, 0);
    spv_member_decorate(&g.decos, t_pc, 0, SPV_DEC_OFFSET, 0);
    spv_member_decorate(&g.decos, t_pc, 1, SPV_DEC_OFFSET, 4);
    spv_member_decorate(&g.decos, t_pc, 2, SPV_DEC_OFFSET, 8);
    uint32_t t_ppc = spv_id(&g); spv_op(&g.types, SPV_OP_TYPE_POINTER, 4); spv_push(&g.types, t_ppc); spv_push(&g.types, SPV_SC_PUSH_CONST); spv_push(&g.types, t_pc);
    uint32_t t_ppc_u32 = spv_id(&g); spv_op(&g.types, SPV_OP_TYPE_POINTER, 4); spv_push(&g.types, t_ppc_u32); spv_push(&g.types, SPV_SC_PUSH_CONST); spv_push(&g.types, t_u32);
    uint32_t v_pc = spv_id(&g); spv_op(&g.types, SPV_OP_VARIABLE, 4); spv_push(&g.types, t_ppc); spv_push(&g.types, v_pc); spv_push(&g.types, SPV_SC_PUSH_CONST);

    /* BufferBlock SSBOs: C (binding 0), A (binding 1), B (binding 2) */
    uint32_t t_rarr = spv_id(&g); spv_op(&g.types, SPV_OP_TYPE_RUNTIME_ARR, 3); spv_push(&g.types, t_rarr); spv_push(&g.types, t_f32);
    spv_decorate(&g.decos, t_rarr, SPV_DEC_ARRAY_STRIDE, true, 4);
    uint32_t t_buf = spv_id(&g); spv_op(&g.types, SPV_OP_TYPE_STRUCT, 3); spv_push(&g.types, t_buf); spv_push(&g.types, t_rarr);
    spv_decorate(&g.decos, t_buf, SPV_DEC_BUFFER_BLOCK, false, 0);
    spv_member_decorate(&g.decos, t_buf, 0, SPV_DEC_OFFSET, 0);
    uint32_t t_pbuf = spv_id(&g); spv_op(&g.types, SPV_OP_TYPE_POINTER, 4); spv_push(&g.types, t_pbuf); spv_push(&g.types, SPV_SC_UNIFORM); spv_push(&g.types, t_buf);
    uint32_t t_pf32 = spv_id(&g); spv_op(&g.types, SPV_OP_TYPE_POINTER, 4); spv_push(&g.types, t_pf32); spv_push(&g.types, SPV_SC_UNIFORM); spv_push(&g.types, t_f32);
    uint32_t v_C = spv_id(&g), v_A = spv_id(&g), v_B = spv_id(&g);
    uint32_t bufs[3] = { v_C, v_A, v_B };
    for (int b = 0; b < 3; b++) {
        spv_op(&g.types, SPV_OP_VARIABLE, 4); spv_push(&g.types, t_pbuf); spv_push(&g.types, bufs[b]); spv_push(&g.types, SPV_SC_UNIFORM);
        spv_decorate(&g.decos, bufs[b], SPV_DEC_DESCRIPTOR_SET, true, 0);
        spv_decorate(&g.decos, bufs[b], SPV_DEC_BINDING, true, (uint32_t)b);
        if (b > 0) spv_decorate(&g.decos, bufs[b], SPV_DEC_NON_WRITABLE, false, 0);
    }

    /* Function-local variables for acc (f32) and k (u32) */
    uint32_t t_pfn_f32 = spv_id(&g); spv_op(&g.types, SPV_OP_TYPE_POINTER, 4); spv_push(&g.types, t_pfn_f32); spv_push(&g.types, 7 /* Function */); spv_push(&g.types, t_f32);
    uint32_t t_pfn_u32 = spv_id(&g); spv_op(&g.types, SPV_OP_TYPE_POINTER, 4); spv_push(&g.types, t_pfn_u32); spv_push(&g.types, 7 /* Function */); spv_push(&g.types, t_u32);

    uint32_t fn_main = spv_id(&g);
    spv_op(&g.body, SPV_OP_FUNCTION, 5); spv_push(&g.body, t_void); spv_push(&g.body, fn_main); spv_push(&g.body, 0); spv_push(&g.body, t_fn);
    uint32_t l_entry = spv_id(&g); spv_op(&g.body, SPV_OP_LABEL, 2); spv_push(&g.body, l_entry);

    uint32_t var_acc = spv_id(&g); spv_op(&g.body, SPV_OP_VARIABLE, 4); spv_push(&g.body, t_pfn_f32); spv_push(&g.body, var_acc); spv_push(&g.body, 7);
    uint32_t var_k   = spv_id(&g); spv_op(&g.body, SPV_OP_VARIABLE, 4); spv_push(&g.body, t_pfn_u32); spv_push(&g.body, var_k);   spv_push(&g.body, 7);

    /* Load col = gid.x, row = gid.y */
    uint32_t gid = spv_id(&g); spv_op(&g.body, SPV_OP_LOAD, 4); spv_push(&g.body, t_uv3); spv_push(&g.body, gid); spv_push(&g.body, v_gid);
    uint32_t col = spv_id(&g); spv_op(&g.body, SPV_OP_COMPOSITE_EXTRACT, 5); spv_push(&g.body, t_u32); spv_push(&g.body, col); spv_push(&g.body, gid); spv_push(&g.body, 0);
    uint32_t row = spv_id(&g); spv_op(&g.body, SPV_OP_COMPOSITE_EXTRACT, 5); spv_push(&g.body, t_u32); spv_push(&g.body, row); spv_push(&g.body, gid); spv_push(&g.body, 1);

    /* Load M, N, K from PushConstant */
    uint32_t pM = spv_id(&g), pN = spv_id(&g), pK = spv_id(&g);
    uint32_t M = spv_id(&g), N = spv_id(&g), K = spv_id(&g);
    spv_op(&g.body, SPV_OP_ACCESS_CHAIN, 5); spv_push(&g.body, t_ppc_u32); spv_push(&g.body, pM); spv_push(&g.body, v_pc); spv_push(&g.body, c_u0);
    spv_op(&g.body, SPV_OP_LOAD, 4); spv_push(&g.body, t_u32); spv_push(&g.body, M); spv_push(&g.body, pM);
    spv_op(&g.body, SPV_OP_ACCESS_CHAIN, 5); spv_push(&g.body, t_ppc_u32); spv_push(&g.body, pN); spv_push(&g.body, v_pc); spv_push(&g.body, c_u1);
    spv_op(&g.body, SPV_OP_LOAD, 4); spv_push(&g.body, t_u32); spv_push(&g.body, N); spv_push(&g.body, pN);
    spv_op(&g.body, SPV_OP_ACCESS_CHAIN, 5); spv_push(&g.body, t_ppc_u32); spv_push(&g.body, pK); spv_push(&g.body, v_pc); spv_push(&g.body, c_u2);
    spv_op(&g.body, SPV_OP_LOAD, 4); spv_push(&g.body, t_u32); spv_push(&g.body, K); spv_push(&g.body, pK);

    /* Bounds guard: if (row < M && col < N) */
    uint32_t c_rm = spv_id(&g); spv_op(&g.body, SPV_OP_ULESS_THAN, 5); spv_push(&g.body, t_bool); spv_push(&g.body, c_rm); spv_push(&g.body, row); spv_push(&g.body, M);
    uint32_t c_cn = spv_id(&g); spv_op(&g.body, SPV_OP_ULESS_THAN, 5); spv_push(&g.body, t_bool); spv_push(&g.body, c_cn); spv_push(&g.body, col); spv_push(&g.body, N);
    uint32_t c_in = spv_id(&g); spv_op(&g.body, SPV_OP_LOGICAL_AND, 5); spv_push(&g.body, t_bool); spv_push(&g.body, c_in); spv_push(&g.body, c_rm); spv_push(&g.body, c_cn);

    uint32_t l_in = spv_id(&g), l_ret = spv_id(&g);
    spv_op(&g.body, SPV_OP_SELECTION_MERGE, 3); spv_push(&g.body, l_ret); spv_push(&g.body, 0);
    spv_op(&g.body, SPV_OP_BRANCH_COND, 4); spv_push(&g.body, c_in); spv_push(&g.body, l_in); spv_push(&g.body, l_ret);

    spv_op(&g.body, SPV_OP_LABEL, 2); spv_push(&g.body, l_in);
    spv_op(&g.body, SPV_OP_STORE, 3); spv_push(&g.body, var_acc); spv_push(&g.body, c_zero);
    spv_op(&g.body, SPV_OP_STORE, 3); spv_push(&g.body, var_k);   spv_push(&g.body, c_u0);

    uint32_t l_hdr = spv_id(&g), l_body = spv_id(&g), l_cont = spv_id(&g), l_exit = spv_id(&g);
    spv_op(&g.body, SPV_OP_BRANCH, 2); spv_push(&g.body, l_hdr);

    /* Loop header */
    spv_op(&g.body, SPV_OP_LABEL, 2); spv_push(&g.body, l_hdr);
    uint32_t kv = spv_id(&g); spv_op(&g.body, SPV_OP_LOAD, 4); spv_push(&g.body, t_u32); spv_push(&g.body, kv); spv_push(&g.body, var_k);
    uint32_t c_k = spv_id(&g); spv_op(&g.body, SPV_OP_ULESS_THAN, 5); spv_push(&g.body, t_bool); spv_push(&g.body, c_k); spv_push(&g.body, kv); spv_push(&g.body, K);
    spv_op(&g.body, 246 /* OpLoopMerge */, 4); spv_push(&g.body, l_exit); spv_push(&g.body, l_cont); spv_push(&g.body, 0);
    spv_op(&g.body, SPV_OP_BRANCH_COND, 4); spv_push(&g.body, c_k); spv_push(&g.body, l_body); spv_push(&g.body, l_exit);

    /* Loop body: va = A[row*K + k], vb = B[k*N + col], acc = acc OPLUS (va OTIMES vb) */
    spv_op(&g.body, SPV_OP_LABEL, 2); spv_push(&g.body, l_body);
    uint32_t rK = spv_id(&g); spv_op(&g.body, SPV_OP_IMUL, 5); spv_push(&g.body, t_u32); spv_push(&g.body, rK); spv_push(&g.body, row); spv_push(&g.body, K);
    uint32_t iA = spv_id(&g); spv_op(&g.body, SPV_OP_IADD, 5); spv_push(&g.body, t_u32); spv_push(&g.body, iA); spv_push(&g.body, rK); spv_push(&g.body, kv);
    uint32_t pA = spv_id(&g); spv_op(&g.body, SPV_OP_ACCESS_CHAIN, 6); spv_push(&g.body, t_pf32); spv_push(&g.body, pA); spv_push(&g.body, v_A); spv_push(&g.body, c_u0); spv_push(&g.body, iA);
    uint32_t va = spv_id(&g); spv_op(&g.body, SPV_OP_LOAD, 4); spv_push(&g.body, t_f32); spv_push(&g.body, va); spv_push(&g.body, pA);

    uint32_t kN = spv_id(&g); spv_op(&g.body, SPV_OP_IMUL, 5); spv_push(&g.body, t_u32); spv_push(&g.body, kN); spv_push(&g.body, kv); spv_push(&g.body, N);
    uint32_t iB = spv_id(&g); spv_op(&g.body, SPV_OP_IADD, 5); spv_push(&g.body, t_u32); spv_push(&g.body, iB); spv_push(&g.body, kN); spv_push(&g.body, col);
    uint32_t pB = spv_id(&g); spv_op(&g.body, SPV_OP_ACCESS_CHAIN, 6); spv_push(&g.body, t_pf32); spv_push(&g.body, pB); spv_push(&g.body, v_B); spv_push(&g.body, c_u0); spv_push(&g.body, iB);
    uint32_t vb = spv_id(&g); spv_op(&g.body, SPV_OP_LOAD, 4); spv_push(&g.body, t_f32); spv_push(&g.body, vb); spv_push(&g.body, pB);

    uint32_t acc = spv_id(&g); spv_op(&g.body, SPV_OP_LOAD, 4); spv_push(&g.body, t_f32); spv_push(&g.body, acc); spv_push(&g.body, var_acc);
    uint32_t nacc = spv_id(&g);
    if (add_op == 0 && mul_op == 0) {
        spv_op(&g.body, SPV_OP_EXT_INST, 8);
        spv_push(&g.body, t_f32); spv_push(&g.body, nacc); spv_push(&g.body, g.glsl_ext); spv_push(&g.body, GLSL_FMA);
        spv_push(&g.body, va); spv_push(&g.body, vb); spv_push(&g.body, acc);
    } else {
        uint32_t prod = spv_id(&g);
        spv_op(&g.body, (mul_op == 0) ? SPV_OP_FMUL : SPV_OP_FADD, 5);
        spv_push(&g.body, t_f32); spv_push(&g.body, prod); spv_push(&g.body, va); spv_push(&g.body, vb);
        if (add_op == 0) {
            spv_op(&g.body, SPV_OP_FADD, 5); spv_push(&g.body, t_f32); spv_push(&g.body, nacc); spv_push(&g.body, acc); spv_push(&g.body, prod);
        } else {
            spv_op(&g.body, SPV_OP_EXT_INST, 7);
            spv_push(&g.body, t_f32); spv_push(&g.body, nacc); spv_push(&g.body, g.glsl_ext);
            spv_push(&g.body, (add_op == 1) ? GLSL_FMIN : GLSL_FMAX);
            spv_push(&g.body, acc); spv_push(&g.body, prod);
        }
    }
    spv_op(&g.body, SPV_OP_STORE, 3); spv_push(&g.body, var_acc); spv_push(&g.body, nacc);
    spv_op(&g.body, SPV_OP_BRANCH, 2); spv_push(&g.body, l_cont);

    /* Continue block: k = k + 1 */
    spv_op(&g.body, SPV_OP_LABEL, 2); spv_push(&g.body, l_cont);
    uint32_t k1 = spv_id(&g); spv_op(&g.body, SPV_OP_IADD, 5); spv_push(&g.body, t_u32); spv_push(&g.body, k1); spv_push(&g.body, kv); spv_push(&g.body, c_u1);
    spv_op(&g.body, SPV_OP_STORE, 3); spv_push(&g.body, var_k); spv_push(&g.body, k1);
    spv_op(&g.body, SPV_OP_BRANCH, 2); spv_push(&g.body, l_hdr);

    /* Loop exit: C[row*N + col] = acc */
    spv_op(&g.body, SPV_OP_LABEL, 2); spv_push(&g.body, l_exit);
    uint32_t rN = spv_id(&g); spv_op(&g.body, SPV_OP_IMUL, 5); spv_push(&g.body, t_u32); spv_push(&g.body, rN); spv_push(&g.body, row); spv_push(&g.body, N);
    uint32_t iC = spv_id(&g); spv_op(&g.body, SPV_OP_IADD, 5); spv_push(&g.body, t_u32); spv_push(&g.body, iC); spv_push(&g.body, rN); spv_push(&g.body, col);
    uint32_t pC = spv_id(&g); spv_op(&g.body, SPV_OP_ACCESS_CHAIN, 6); spv_push(&g.body, t_pf32); spv_push(&g.body, pC); spv_push(&g.body, v_C); spv_push(&g.body, c_u0); spv_push(&g.body, iC);
    uint32_t facc = spv_id(&g); spv_op(&g.body, SPV_OP_LOAD, 4); spv_push(&g.body, t_f32); spv_push(&g.body, facc); spv_push(&g.body, var_acc);
    spv_op(&g.body, SPV_OP_STORE, 3); spv_push(&g.body, pC); spv_push(&g.body, facc);
    spv_op(&g.body, SPV_OP_BRANCH, 2); spv_push(&g.body, l_ret);

    spv_op(&g.body, SPV_OP_LABEL, 2); spv_push(&g.body, l_ret);
    spv_op(&g.body, SPV_OP_RETURN, 1);
    spv_op(&g.body, SPV_OP_FUNCTION_END, 1);

    SpvBuf out = {0};
    spv_push(&out, 0x07230203u); spv_push(&out, 0x00010000u); spv_push(&out, 0); spv_push(&out, g.next_id); spv_push(&out, 0);
    spv_op(&out, SPV_OP_CAPABILITY, 2); spv_push(&out, SPV_CAP_SHADER);
    spv_op(&out, SPV_OP_EXT_INST_IMPORT, 2 + spv_str_words("GLSL.std.450"));
    spv_push(&out, g.glsl_ext); spv_push_str(&out, "GLSL.std.450");
    spv_op(&out, SPV_OP_MEMORY_MODEL, 3); spv_push(&out, 0); spv_push(&out, 1);
    spv_op(&out, SPV_OP_ENTRY_POINT, 4 + spv_str_words("main"));
    spv_push(&out, 5 /* GLCompute */); spv_push(&out, fn_main); spv_push_str(&out, "main"); spv_push(&out, v_gid);
    spv_op(&out, SPV_OP_EXECUTION_MODE, 6);
    spv_push(&out, fn_main); spv_push(&out, 17 /* LocalSize */); spv_push(&out, 16); spv_push(&out, 16); spv_push(&out, 1);
    for (size_t i = 0; i < g.decos.len; i++) spv_push(&out, g.decos.words[i]);
    for (size_t i = 0; i < g.types.len; i++) spv_push(&out, g.types.words[i]);
    for (size_t i = 0; i < g.body.len;  i++) spv_push(&out, g.body.words[i]);

    bool ok = !(g.decos.oom || g.types.oom || g.body.oom || out.oom);
    free(g.decos.words); free(g.types.words); free(g.body.words);
    if (ok) {
        *out_buf = (uint8_t *)out.words;
        *out_bytes = out.len * sizeof(uint32_t);
    } else {
        free(out.words);
        *out_buf = NULL;
        *out_bytes = 0;
    }
    return ok;
}

/* Standalone SPIR-V 1.0 compute shader for monoid inclusive prefix scan:
 * out[i] = in[0] OP in[1] OP ... OP in[i], OP in {sum=0, min=1, max=2}.
 * LocalSize 256 1 1, Workgroup f32[256] Hillis-Steele scan with multi-chunk carry.
 * Bindings: set=0 binding=0 (out), binding=1 (in); PushConstant { u32 N }. */
bool lat_emit_spirv_scan_mem(int op, uint8_t **out_buf, size_t *out_bytes) {
    SpvGen g;
    memset(&g, 0, sizeof(g));
    g.next_id = 1;
    g.glsl_ext = spv_id(&g);

    uint32_t t_void = spv_id(&g); spv_op(&g.types, SPV_OP_TYPE_VOID, 2); spv_push(&g.types, t_void);
    uint32_t t_bool = spv_id(&g); spv_op(&g.types, SPV_OP_TYPE_BOOL, 2); spv_push(&g.types, t_bool);
    uint32_t t_u32  = spv_id(&g); spv_op(&g.types, SPV_OP_TYPE_INT, 4); spv_push(&g.types, t_u32); spv_push(&g.types, 32); spv_push(&g.types, 0);
    uint32_t t_f32  = spv_id(&g); spv_op(&g.types, SPV_OP_TYPE_FLOAT, 3); spv_push(&g.types, t_f32); spv_push(&g.types, 32);
    uint32_t t_uv3  = spv_id(&g); spv_op(&g.types, SPV_OP_TYPE_VECTOR, 4); spv_push(&g.types, t_uv3); spv_push(&g.types, t_u32); spv_push(&g.types, 3);
    uint32_t t_fn   = spv_id(&g); spv_op(&g.types, SPV_OP_TYPE_FUNCTION, 3); spv_push(&g.types, t_fn); spv_push(&g.types, t_void);

    uint32_t c_u0   = spv_id(&g); spv_op(&g.types, SPV_OP_CONSTANT, 4); spv_push(&g.types, t_u32); spv_push(&g.types, c_u0);   spv_push(&g.types, 0);
    uint32_t c_u1   = spv_id(&g); spv_op(&g.types, SPV_OP_CONSTANT, 4); spv_push(&g.types, t_u32); spv_push(&g.types, c_u1);   spv_push(&g.types, 1);
    uint32_t c_u2   = spv_id(&g); spv_op(&g.types, SPV_OP_CONSTANT, 4); spv_push(&g.types, t_u32); spv_push(&g.types, c_u2);   spv_push(&g.types, 2);
    uint32_t c_u255 = spv_id(&g); spv_op(&g.types, SPV_OP_CONSTANT, 4); spv_push(&g.types, t_u32); spv_push(&g.types, c_u255); spv_push(&g.types, 255);
    uint32_t c_u256 = spv_id(&g); spv_op(&g.types, SPV_OP_CONSTANT, 4); spv_push(&g.types, t_u32); spv_push(&g.types, c_u256); spv_push(&g.types, 256);
    uint32_t c_sem  = spv_id(&g); spv_op(&g.types, SPV_OP_CONSTANT, 4); spv_push(&g.types, t_u32); spv_push(&g.types, c_sem);  spv_push(&g.types, 0x108u);
    uint32_t zbits  = (op == 0) ? 0x00000000u : (op == 1) ? 0x7F800000u : 0xFF800000u;
    uint32_t c_zero = spv_id(&g); spv_op(&g.types, SPV_OP_CONSTANT, 4); spv_push(&g.types, t_f32); spv_push(&g.types, c_zero); spv_push(&g.types, zbits);

    /* gl_LocalInvocationID (BuiltIn 27) */
    uint32_t t_pin_uv3 = spv_id(&g); spv_op(&g.types, SPV_OP_TYPE_POINTER, 4); spv_push(&g.types, t_pin_uv3); spv_push(&g.types, SPV_SC_INPUT); spv_push(&g.types, t_uv3);
    uint32_t v_lid = spv_id(&g); spv_op(&g.types, SPV_OP_VARIABLE, 4); spv_push(&g.types, t_pin_uv3); spv_push(&g.types, v_lid); spv_push(&g.types, SPV_SC_INPUT);
    spv_decorate(&g.decos, v_lid, SPV_DEC_BUILTIN, true, 27);

    /* Workgroup f32 sh[256] */
    uint32_t t_arr256 = spv_id(&g); spv_op(&g.types, SPV_OP_TYPE_ARRAY, 4); spv_push(&g.types, t_arr256); spv_push(&g.types, t_f32); spv_push(&g.types, c_u256);
    uint32_t t_pwg_arr = spv_id(&g); spv_op(&g.types, SPV_OP_TYPE_POINTER, 4); spv_push(&g.types, t_pwg_arr); spv_push(&g.types, 4 /* Workgroup */); spv_push(&g.types, t_arr256);
    uint32_t t_pwg_f32 = spv_id(&g); spv_op(&g.types, SPV_OP_TYPE_POINTER, 4); spv_push(&g.types, t_pwg_f32); spv_push(&g.types, 4 /* Workgroup */); spv_push(&g.types, t_f32);
    uint32_t v_sh = spv_id(&g); spv_op(&g.types, SPV_OP_VARIABLE, 4); spv_push(&g.types, t_pwg_arr); spv_push(&g.types, v_sh); spv_push(&g.types, 4);

    /* PushConstant { u32 N } */
    uint32_t t_pc = spv_id(&g); spv_op(&g.types, SPV_OP_TYPE_STRUCT, 3); spv_push(&g.types, t_pc); spv_push(&g.types, t_u32);
    spv_decorate(&g.decos, t_pc, SPV_DEC_BLOCK, false, 0);
    spv_member_decorate(&g.decos, t_pc, 0, SPV_DEC_OFFSET, 0);
    uint32_t t_ppc = spv_id(&g); spv_op(&g.types, SPV_OP_TYPE_POINTER, 4); spv_push(&g.types, t_ppc); spv_push(&g.types, SPV_SC_PUSH_CONST); spv_push(&g.types, t_pc);
    uint32_t t_ppc_u32 = spv_id(&g); spv_op(&g.types, SPV_OP_TYPE_POINTER, 4); spv_push(&g.types, t_ppc_u32); spv_push(&g.types, SPV_SC_PUSH_CONST); spv_push(&g.types, t_u32);
    uint32_t v_pc = spv_id(&g); spv_op(&g.types, SPV_OP_VARIABLE, 4); spv_push(&g.types, t_ppc); spv_push(&g.types, v_pc); spv_push(&g.types, SPV_SC_PUSH_CONST);

    /* BufferBlock SSBOs: out (binding 0), in (binding 1) */
    uint32_t t_rarr = spv_id(&g); spv_op(&g.types, SPV_OP_TYPE_RUNTIME_ARR, 3); spv_push(&g.types, t_rarr); spv_push(&g.types, t_f32);
    spv_decorate(&g.decos, t_rarr, SPV_DEC_ARRAY_STRIDE, true, 4);
    uint32_t t_buf = spv_id(&g); spv_op(&g.types, SPV_OP_TYPE_STRUCT, 3); spv_push(&g.types, t_buf); spv_push(&g.types, t_rarr);
    spv_decorate(&g.decos, t_buf, SPV_DEC_BUFFER_BLOCK, false, 0);
    spv_member_decorate(&g.decos, t_buf, 0, SPV_DEC_OFFSET, 0);
    uint32_t t_pbuf = spv_id(&g); spv_op(&g.types, SPV_OP_TYPE_POINTER, 4); spv_push(&g.types, t_pbuf); spv_push(&g.types, SPV_SC_UNIFORM); spv_push(&g.types, t_buf);
    uint32_t t_pf32 = spv_id(&g); spv_op(&g.types, SPV_OP_TYPE_POINTER, 4); spv_push(&g.types, t_pf32); spv_push(&g.types, SPV_SC_UNIFORM); spv_push(&g.types, t_f32);
    uint32_t v_O = spv_id(&g), v_I = spv_id(&g);
    uint32_t bufs[2] = { v_O, v_I };
    for (int b = 0; b < 2; b++) {
        spv_op(&g.types, SPV_OP_VARIABLE, 4); spv_push(&g.types, t_pbuf); spv_push(&g.types, bufs[b]); spv_push(&g.types, SPV_SC_UNIFORM);
        spv_decorate(&g.decos, bufs[b], SPV_DEC_DESCRIPTOR_SET, true, 0);
        spv_decorate(&g.decos, bufs[b], SPV_DEC_BINDING, true, (uint32_t)b);
        if (b > 0) spv_decorate(&g.decos, bufs[b], SPV_DEC_NON_WRITABLE, false, 0);
    }

    uint32_t t_pfn_f32 = spv_id(&g); spv_op(&g.types, SPV_OP_TYPE_POINTER, 4); spv_push(&g.types, t_pfn_f32); spv_push(&g.types, 7); spv_push(&g.types, t_f32);
    uint32_t t_pfn_u32 = spv_id(&g); spv_op(&g.types, SPV_OP_TYPE_POINTER, 4); spv_push(&g.types, t_pfn_u32); spv_push(&g.types, 7); spv_push(&g.types, t_u32);

    uint32_t fn_main = spv_id(&g);
    spv_op(&g.body, SPV_OP_FUNCTION, 5); spv_push(&g.body, t_void); spv_push(&g.body, fn_main); spv_push(&g.body, 0); spv_push(&g.body, t_fn);
    uint32_t l_entry = spv_id(&g); spv_op(&g.body, SPV_OP_LABEL, 2); spv_push(&g.body, l_entry);

    uint32_t var_carry = spv_id(&g); spv_op(&g.body, SPV_OP_VARIABLE, 4); spv_push(&g.body, t_pfn_f32); spv_push(&g.body, var_carry); spv_push(&g.body, 7);
    uint32_t var_tmp   = spv_id(&g); spv_op(&g.body, SPV_OP_VARIABLE, 4); spv_push(&g.body, t_pfn_f32); spv_push(&g.body, var_tmp);   spv_push(&g.body, 7);
    uint32_t var_base  = spv_id(&g); spv_op(&g.body, SPV_OP_VARIABLE, 4); spv_push(&g.body, t_pfn_u32); spv_push(&g.body, var_base);  spv_push(&g.body, 7);
    uint32_t var_off   = spv_id(&g); spv_op(&g.body, SPV_OP_VARIABLE, 4); spv_push(&g.body, t_pfn_u32); spv_push(&g.body, var_off);   spv_push(&g.body, 7);

    uint32_t lid3 = spv_id(&g); spv_op(&g.body, SPV_OP_LOAD, 4); spv_push(&g.body, t_uv3); spv_push(&g.body, lid3); spv_push(&g.body, v_lid);
    uint32_t lid  = spv_id(&g); spv_op(&g.body, SPV_OP_COMPOSITE_EXTRACT, 5); spv_push(&g.body, t_u32); spv_push(&g.body, lid); spv_push(&g.body, lid3); spv_push(&g.body, 0);
    uint32_t pN   = spv_id(&g); spv_op(&g.body, SPV_OP_ACCESS_CHAIN, 5); spv_push(&g.body, t_ppc_u32); spv_push(&g.body, pN); spv_push(&g.body, v_pc); spv_push(&g.body, c_u0);
    uint32_t N    = spv_id(&g); spv_op(&g.body, SPV_OP_LOAD, 4); spv_push(&g.body, t_u32); spv_push(&g.body, N); spv_push(&g.body, pN);

    spv_op(&g.body, SPV_OP_STORE, 3); spv_push(&g.body, var_carry); spv_push(&g.body, c_zero);
    spv_op(&g.body, SPV_OP_STORE, 3); spv_push(&g.body, var_base);  spv_push(&g.body, c_u0);

    uint32_t l_bhdr = spv_id(&g), l_bbody = spv_id(&g), l_bcont = spv_id(&g), l_bexit = spv_id(&g);
    spv_op(&g.body, SPV_OP_BRANCH, 2); spv_push(&g.body, l_bhdr);

    /* Outer chunk loop: while (base < N) */
    spv_op(&g.body, SPV_OP_LABEL, 2); spv_push(&g.body, l_bhdr);
    uint32_t basev = spv_id(&g); spv_op(&g.body, SPV_OP_LOAD, 4); spv_push(&g.body, t_u32); spv_push(&g.body, basev); spv_push(&g.body, var_base);
    uint32_t c_bn  = spv_id(&g); spv_op(&g.body, SPV_OP_ULESS_THAN, 5); spv_push(&g.body, t_bool); spv_push(&g.body, c_bn); spv_push(&g.body, basev); spv_push(&g.body, N);
    spv_op(&g.body, 246 /* OpLoopMerge */, 4); spv_push(&g.body, l_bexit); spv_push(&g.body, l_bcont); spv_push(&g.body, 0);
    spv_op(&g.body, SPV_OP_BRANCH_COND, 4); spv_push(&g.body, c_bn); spv_push(&g.body, l_bbody); spv_push(&g.body, l_bexit);

    /* Load chunk into sh[lid] */
    spv_op(&g.body, SPV_OP_LABEL, 2); spv_push(&g.body, l_bbody);
    uint32_t idx  = spv_id(&g); spv_op(&g.body, SPV_OP_IADD, 5); spv_push(&g.body, t_u32); spv_push(&g.body, idx); spv_push(&g.body, basev); spv_push(&g.body, lid);
    uint32_t c_in = spv_id(&g); spv_op(&g.body, SPV_OP_ULESS_THAN, 5); spv_push(&g.body, t_bool); spv_push(&g.body, c_in); spv_push(&g.body, idx); spv_push(&g.body, N);
    spv_op(&g.body, SPV_OP_STORE, 3); spv_push(&g.body, var_tmp); spv_push(&g.body, c_zero);
    uint32_t l_ld_t = spv_id(&g), l_ld_m = spv_id(&g);
    spv_op(&g.body, SPV_OP_SELECTION_MERGE, 3); spv_push(&g.body, l_ld_m); spv_push(&g.body, 0);
    spv_op(&g.body, SPV_OP_BRANCH_COND, 4); spv_push(&g.body, c_in); spv_push(&g.body, l_ld_t); spv_push(&g.body, l_ld_m);
    spv_op(&g.body, SPV_OP_LABEL, 2); spv_push(&g.body, l_ld_t);
    uint32_t pI = spv_id(&g); spv_op(&g.body, SPV_OP_ACCESS_CHAIN, 6); spv_push(&g.body, t_pf32); spv_push(&g.body, pI); spv_push(&g.body, v_I); spv_push(&g.body, c_u0); spv_push(&g.body, idx);
    uint32_t vI = spv_id(&g); spv_op(&g.body, SPV_OP_LOAD, 4); spv_push(&g.body, t_f32); spv_push(&g.body, vI); spv_push(&g.body, pI);
    spv_op(&g.body, SPV_OP_STORE, 3); spv_push(&g.body, var_tmp); spv_push(&g.body, vI);
    spv_op(&g.body, SPV_OP_BRANCH, 2); spv_push(&g.body, l_ld_m);

    spv_op(&g.body, SPV_OP_LABEL, 2); spv_push(&g.body, l_ld_m);
    uint32_t psh_me = spv_id(&g); spv_op(&g.body, SPV_OP_ACCESS_CHAIN, 5); spv_push(&g.body, t_pwg_f32); spv_push(&g.body, psh_me); spv_push(&g.body, v_sh); spv_push(&g.body, lid);
    uint32_t vinit  = spv_id(&g); spv_op(&g.body, SPV_OP_LOAD, 4); spv_push(&g.body, t_f32); spv_push(&g.body, vinit); spv_push(&g.body, var_tmp);
    spv_op(&g.body, SPV_OP_STORE, 3); spv_push(&g.body, psh_me); spv_push(&g.body, vinit);
    spv_op(&g.body, SPV_OP_CONTROL_BARRIER, 4); spv_push(&g.body, c_u2); spv_push(&g.body, c_u2); spv_push(&g.body, c_sem);

    /* Hillis-Steele inner loop: for (off = 1; off < 256; off <<= 1) */
    spv_op(&g.body, SPV_OP_STORE, 3); spv_push(&g.body, var_off); spv_push(&g.body, c_u1);
    uint32_t l_shdr = spv_id(&g), l_sbody = spv_id(&g), l_scont = spv_id(&g), l_sexit = spv_id(&g);
    spv_op(&g.body, SPV_OP_BRANCH, 2); spv_push(&g.body, l_shdr);

    spv_op(&g.body, SPV_OP_LABEL, 2); spv_push(&g.body, l_shdr);
    uint32_t offv  = spv_id(&g); spv_op(&g.body, SPV_OP_LOAD, 4); spv_push(&g.body, t_u32); spv_push(&g.body, offv); spv_push(&g.body, var_off);
    uint32_t c_off = spv_id(&g); spv_op(&g.body, SPV_OP_ULESS_THAN, 5); spv_push(&g.body, t_bool); spv_push(&g.body, c_off); spv_push(&g.body, offv); spv_push(&g.body, c_u256);
    spv_op(&g.body, 246 /* OpLoopMerge */, 4); spv_push(&g.body, l_sexit); spv_push(&g.body, l_scont); spv_push(&g.body, 0);
    spv_op(&g.body, SPV_OP_BRANCH_COND, 4); spv_push(&g.body, c_off); spv_push(&g.body, l_sbody); spv_push(&g.body, l_sexit);

    spv_op(&g.body, SPV_OP_LABEL, 2); spv_push(&g.body, l_sbody);
    uint32_t cur_v = spv_id(&g); spv_op(&g.body, SPV_OP_LOAD, 4); spv_push(&g.body, t_f32); spv_push(&g.body, cur_v); spv_push(&g.body, psh_me);
    spv_op(&g.body, SPV_OP_STORE, 3); spv_push(&g.body, var_tmp); spv_push(&g.body, cur_v);
    uint32_t c_ge = spv_id(&g); spv_op(&g.body, 175 /* OpUGreaterThanEqual */, 5); spv_push(&g.body, t_bool); spv_push(&g.body, c_ge); spv_push(&g.body, lid); spv_push(&g.body, offv);
    uint32_t l_op_t = spv_id(&g), l_op_m = spv_id(&g);
    spv_op(&g.body, SPV_OP_SELECTION_MERGE, 3); spv_push(&g.body, l_op_m); spv_push(&g.body, 0);
    spv_op(&g.body, SPV_OP_BRANCH_COND, 4); spv_push(&g.body, c_ge); spv_push(&g.body, l_op_t); spv_push(&g.body, l_op_m);

    spv_op(&g.body, SPV_OP_LABEL, 2); spv_push(&g.body, l_op_t);
    uint32_t pidx = spv_id(&g); spv_op(&g.body, 130 /* OpISub */, 5); spv_push(&g.body, t_u32); spv_push(&g.body, pidx); spv_push(&g.body, lid); spv_push(&g.body, offv);
    uint32_t psh_p = spv_id(&g); spv_op(&g.body, SPV_OP_ACCESS_CHAIN, 5); spv_push(&g.body, t_pwg_f32); spv_push(&g.body, psh_p); spv_push(&g.body, v_sh); spv_push(&g.body, pidx);
    uint32_t prev_v = spv_id(&g); spv_op(&g.body, SPV_OP_LOAD, 4); spv_push(&g.body, t_f32); spv_push(&g.body, prev_v); spv_push(&g.body, psh_p);
    uint32_t comb_v = spv_id(&g);
    if (op == 0) {
        spv_op(&g.body, SPV_OP_FADD, 5); spv_push(&g.body, t_f32); spv_push(&g.body, comb_v); spv_push(&g.body, cur_v); spv_push(&g.body, prev_v);
    } else {
        spv_op(&g.body, SPV_OP_EXT_INST, 7); spv_push(&g.body, t_f32); spv_push(&g.body, comb_v); spv_push(&g.body, g.glsl_ext);
        spv_push(&g.body, (op == 1) ? GLSL_FMIN : GLSL_FMAX); spv_push(&g.body, cur_v); spv_push(&g.body, prev_v);
    }
    spv_op(&g.body, SPV_OP_STORE, 3); spv_push(&g.body, var_tmp); spv_push(&g.body, comb_v);
    spv_op(&g.body, SPV_OP_BRANCH, 2); spv_push(&g.body, l_op_m);

    spv_op(&g.body, SPV_OP_LABEL, 2); spv_push(&g.body, l_op_m);
    spv_op(&g.body, SPV_OP_CONTROL_BARRIER, 4); spv_push(&g.body, c_u2); spv_push(&g.body, c_u2); spv_push(&g.body, c_sem);
    uint32_t next_v = spv_id(&g); spv_op(&g.body, SPV_OP_LOAD, 4); spv_push(&g.body, t_f32); spv_push(&g.body, next_v); spv_push(&g.body, var_tmp);
    spv_op(&g.body, SPV_OP_STORE, 3); spv_push(&g.body, psh_me); spv_push(&g.body, next_v);
    spv_op(&g.body, SPV_OP_CONTROL_BARRIER, 4); spv_push(&g.body, c_u2); spv_push(&g.body, c_u2); spv_push(&g.body, c_sem);
    spv_op(&g.body, SPV_OP_BRANCH, 2); spv_push(&g.body, l_scont);

    spv_op(&g.body, SPV_OP_LABEL, 2); spv_push(&g.body, l_scont);
    uint32_t off2 = spv_id(&g); spv_op(&g.body, SPV_OP_SHIFT_LEFT_LOGICAL, 5); spv_push(&g.body, t_u32); spv_push(&g.body, off2); spv_push(&g.body, offv); spv_push(&g.body, c_u1);
    spv_op(&g.body, SPV_OP_STORE, 3); spv_push(&g.body, var_off); spv_push(&g.body, off2);
    spv_op(&g.body, SPV_OP_BRANCH, 2); spv_push(&g.body, l_shdr);

    /* Apply carry and write out[idx] */
    spv_op(&g.body, SPV_OP_LABEL, 2); spv_push(&g.body, l_sexit);
    uint32_t sh_me  = spv_id(&g); spv_op(&g.body, SPV_OP_LOAD, 4); spv_push(&g.body, t_f32); spv_push(&g.body, sh_me); spv_push(&g.body, psh_me);
    uint32_t carryv = spv_id(&g); spv_op(&g.body, SPV_OP_LOAD, 4); spv_push(&g.body, t_f32); spv_push(&g.body, carryv); spv_push(&g.body, var_carry);
    uint32_t out_v  = spv_id(&g);
    if (op == 0) {
        spv_op(&g.body, SPV_OP_FADD, 5); spv_push(&g.body, t_f32); spv_push(&g.body, out_v); spv_push(&g.body, sh_me); spv_push(&g.body, carryv);
    } else {
        spv_op(&g.body, SPV_OP_EXT_INST, 7); spv_push(&g.body, t_f32); spv_push(&g.body, out_v); spv_push(&g.body, g.glsl_ext);
        spv_push(&g.body, (op == 1) ? GLSL_FMIN : GLSL_FMAX); spv_push(&g.body, sh_me); spv_push(&g.body, carryv);
    }
    uint32_t l_st_t = spv_id(&g), l_st_m = spv_id(&g);
    spv_op(&g.body, SPV_OP_SELECTION_MERGE, 3); spv_push(&g.body, l_st_m); spv_push(&g.body, 0);
    spv_op(&g.body, SPV_OP_BRANCH_COND, 4); spv_push(&g.body, c_in); spv_push(&g.body, l_st_t); spv_push(&g.body, l_st_m);
    spv_op(&g.body, SPV_OP_LABEL, 2); spv_push(&g.body, l_st_t);
    uint32_t pO = spv_id(&g); spv_op(&g.body, SPV_OP_ACCESS_CHAIN, 6); spv_push(&g.body, t_pf32); spv_push(&g.body, pO); spv_push(&g.body, v_O); spv_push(&g.body, c_u0); spv_push(&g.body, idx);
    spv_op(&g.body, SPV_OP_STORE, 3); spv_push(&g.body, pO); spv_push(&g.body, out_v);
    spv_op(&g.body, SPV_OP_BRANCH, 2); spv_push(&g.body, l_st_m);

    /* Update carry = carry OP sh[255] */
    spv_op(&g.body, SPV_OP_LABEL, 2); spv_push(&g.body, l_st_m);
    uint32_t psh_last = spv_id(&g); spv_op(&g.body, SPV_OP_ACCESS_CHAIN, 5); spv_push(&g.body, t_pwg_f32); spv_push(&g.body, psh_last); spv_push(&g.body, v_sh); spv_push(&g.body, c_u255);
    uint32_t tot_v = spv_id(&g); spv_op(&g.body, SPV_OP_LOAD, 4); spv_push(&g.body, t_f32); spv_push(&g.body, tot_v); spv_push(&g.body, psh_last);
    uint32_t ncarry = spv_id(&g);
    if (op == 0) {
        spv_op(&g.body, SPV_OP_FADD, 5); spv_push(&g.body, t_f32); spv_push(&g.body, ncarry); spv_push(&g.body, carryv); spv_push(&g.body, tot_v);
    } else {
        spv_op(&g.body, SPV_OP_EXT_INST, 7); spv_push(&g.body, t_f32); spv_push(&g.body, ncarry); spv_push(&g.body, g.glsl_ext);
        spv_push(&g.body, (op == 1) ? GLSL_FMIN : GLSL_FMAX); spv_push(&g.body, carryv); spv_push(&g.body, tot_v);
    }
    spv_op(&g.body, SPV_OP_STORE, 3); spv_push(&g.body, var_carry); spv_push(&g.body, ncarry);
    spv_op(&g.body, SPV_OP_CONTROL_BARRIER, 4); spv_push(&g.body, c_u2); spv_push(&g.body, c_u2); spv_push(&g.body, c_sem);
    spv_op(&g.body, SPV_OP_BRANCH, 2); spv_push(&g.body, l_bcont);

    spv_op(&g.body, SPV_OP_LABEL, 2); spv_push(&g.body, l_bcont);
    uint32_t nbase = spv_id(&g); spv_op(&g.body, SPV_OP_IADD, 5); spv_push(&g.body, t_u32); spv_push(&g.body, nbase); spv_push(&g.body, basev); spv_push(&g.body, c_u256);
    spv_op(&g.body, SPV_OP_STORE, 3); spv_push(&g.body, var_base); spv_push(&g.body, nbase);
    spv_op(&g.body, SPV_OP_BRANCH, 2); spv_push(&g.body, l_bhdr);

    spv_op(&g.body, SPV_OP_LABEL, 2); spv_push(&g.body, l_bexit);
    spv_op(&g.body, SPV_OP_RETURN, 1);
    spv_op(&g.body, SPV_OP_FUNCTION_END, 1);

    SpvBuf out = {0};
    spv_push(&out, 0x07230203u); spv_push(&out, 0x00010000u); spv_push(&out, 0); spv_push(&out, g.next_id); spv_push(&out, 0);
    spv_op(&out, SPV_OP_CAPABILITY, 2); spv_push(&out, SPV_CAP_SHADER);
    spv_op(&out, SPV_OP_EXT_INST_IMPORT, 2 + spv_str_words("GLSL.std.450"));
    spv_push(&out, g.glsl_ext); spv_push_str(&out, "GLSL.std.450");
    spv_op(&out, SPV_OP_MEMORY_MODEL, 3); spv_push(&out, 0); spv_push(&out, 1);
    spv_op(&out, SPV_OP_ENTRY_POINT, 4 + spv_str_words("main"));
    spv_push(&out, 5 /* GLCompute */); spv_push(&out, fn_main); spv_push_str(&out, "main"); spv_push(&out, v_lid);
    spv_op(&out, SPV_OP_EXECUTION_MODE, 6);
    spv_push(&out, fn_main); spv_push(&out, 17 /* LocalSize */); spv_push(&out, 256); spv_push(&out, 1); spv_push(&out, 1);
    for (size_t i = 0; i < g.decos.len; i++) spv_push(&out, g.decos.words[i]);
    for (size_t i = 0; i < g.types.len; i++) spv_push(&out, g.types.words[i]);
    for (size_t i = 0; i < g.body.len;  i++) spv_push(&out, g.body.words[i]);

    bool ok = !(g.decos.oom || g.types.oom || g.body.oom || out.oom);
    free(g.decos.words); free(g.types.words); free(g.body.words);
    if (ok) {
        *out_buf = (uint8_t *)out.words;
        *out_bytes = out.len * sizeof(uint32_t);
    } else {
        free(out.words);
        *out_buf = NULL;
        *out_bytes = 0;
    }
    return ok;
}

/* Standalone WebGPU WGSL compute shader for semiring contraction (16x16 workgroup tiled). */
bool lat_emit_wgsl_contract_mem(int add_op, int mul_op, uint8_t **out_buf, size_t *out_bytes) {
    const char *z = (add_op == 0) ? "0.0" : (add_op == 1) ? "3.40282347e+38" : "-3.40282347e+38";
    const char *comb = (add_op == 0 && mul_op == 0) ? "acc = fma(va, vb, acc);"
                     : (add_op == 0 && mul_op == 1) ? "acc = acc + (va + vb);"
                     : (add_op == 1 && mul_op == 0) ? "acc = min(acc, va * vb);"
                     : (add_op == 1 && mul_op == 1) ? "acc = min(acc, va + vb);"
                     : (add_op == 2 && mul_op == 0) ? "acc = max(acc, va * vb);"
                     :                                "acc = max(acc, va + vb);";
    char buf[2048];
    int n = snprintf(buf, sizeof(buf),
        "struct Dims { M: u32, N: u32, K: u32, _pad: u32 };\n"
        "@group(0) @binding(0) var<storage, read_write> C: array<f32>;\n"
        "@group(0) @binding(1) var<storage, read> A: array<f32>;\n"
        "@group(0) @binding(2) var<storage, read> B: array<f32>;\n"
        "@group(0) @binding(3) var<uniform> dims: Dims;\n"
        "var<workgroup> shA: array<f32, 256>;\n"
        "var<workgroup> shB: array<f32, 256>;\n"
        "@compute @workgroup_size(16, 16, 1)\n"
        "fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {\n"
        "  let col = gid.x; let row = gid.y;\n"
        "  var acc: f32 = %s;\n"
        "  for (var t: u32 = 0u; t < dims.K; t = t + 16u) {\n"
        "    let tkA = t + lid.x; let tkB = t + lid.y;\n"
        "    shA[lid.y * 16u + lid.x] = select(%s, A[row * dims.K + tkA], row < dims.M && tkA < dims.K);\n"
        "    shB[lid.y * 16u + lid.x] = select(%s, B[tkB * dims.N + col], tkB < dims.K && col < dims.N);\n"
        "    workgroupBarrier();\n"
        "    let lim = min(16u, dims.K - t);\n"
        "    for (var kk: u32 = 0u; kk < lim; kk = kk + 1u) {\n"
        "      let va = shA[lid.y * 16u + kk]; let vb = shB[kk * 16u + lid.x];\n"
        "      %s\n"
        "    }\n"
        "    workgroupBarrier();\n"
        "  }\n"
        "  if (row < dims.M && col < dims.N) { C[row * dims.N + col] = acc; }\n"
        "}\n", z, z, z, comb);
    if (n <= 0 || (size_t)n >= sizeof(buf)) return false;
    uint8_t *p = (uint8_t *)malloc((size_t)n + 1);
    if (!p) return false;
    memcpy(p, buf, (size_t)n + 1);
    *out_buf = p; *out_bytes = (size_t)n;
    return true;
}


/* Standalone WebGPU WGSL compute shader for monoid inclusive prefix scan (256-thread workgroup). */
bool lat_emit_wgsl_scan_mem(int op, uint8_t **out_buf, size_t *out_bytes) {
    const char *z = (op == 0) ? "0.0" : (op == 1) ? "3.40282347e+38" : "-3.40282347e+38";
    const char *fn = (op == 0) ? "(a + b)" : (op == 1) ? "min(a, b)" : "max(a, b)";
    char buf[2048];
    int n = snprintf(buf, sizeof(buf),
        "struct Params { N: u32, _p1: u32, _p2: u32, _p3: u32 };\n"
        "@group(0) @binding(0) var<storage, read_write> out_buf: array<f32>;\n"
        "@group(0) @binding(1) var<storage, read> in_buf: array<f32>;\n"
        "@group(0) @binding(2) var<uniform> params: Params;\n"
        "var<workgroup> sh: array<f32, 256>;\n"
        "fn mop(a: f32, b: f32) -> f32 { return %s; }\n"
        "@compute @workgroup_size(256, 1, 1)\n"
        "fn main(@builtin(local_invocation_id) lid3: vec3<u32>) {\n"
        "  let lid = lid3.x;\n"
        "  var carry: f32 = %s;\n"
        "  for (var base: u32 = 0u; base < params.N; base = base + 256u) {\n"
        "    let idx = base + lid;\n"
        "    sh[lid] = select(%s, in_buf[idx], idx < params.N);\n"
        "    workgroupBarrier();\n"
        "    for (var off: u32 = 1u; off < 256u; off = off << 1u) {\n"
        "      var v = sh[lid];\n"
        "      if (lid >= off) { v = mop(v, sh[lid - off]); }\n"
        "      workgroupBarrier();\n"
        "      sh[lid] = v;\n"
        "      workgroupBarrier();\n"
        "    }\n"
        "    if (idx < params.N) { out_buf[idx] = mop(sh[lid], carry); }\n"
        "    carry = mop(carry, sh[255u]);\n"
        "    workgroupBarrier();\n"
        "  }\n"
        "}\n", fn, z, z);
    if (n <= 0 || (size_t)n >= sizeof(buf)) return false;
    uint8_t *p = (uint8_t *)malloc((size_t)n + 1);
    if (!p) return false;
    memcpy(p, buf, (size_t)n + 1);
    *out_buf = p; *out_bytes = (size_t)n;
    return true;
}


/* Standalone Apple Metal MSL compute kernel for semiring contraction (16x16 threadgroup tiled). */
bool lat_emit_metal_contract_mem(int add_op, int mul_op, uint8_t **out_buf, size_t *out_bytes) {
    const char *z = (add_op == 0) ? "0.0f" : (add_op == 1) ? "INFINITY" : "-INFINITY";
    const char *comb = (add_op == 0 && mul_op == 0) ? "acc = fma(va, vb, acc);"
                     : (add_op == 0 && mul_op == 1) ? "acc = acc + (va + vb);"
                     : (add_op == 1 && mul_op == 0) ? "acc = fmin(acc, va * vb);"
                     : (add_op == 1 && mul_op == 1) ? "acc = fmin(acc, va + vb);"
                     : (add_op == 2 && mul_op == 0) ? "acc = fmax(acc, va * vb);"
                     :                                "acc = fmax(acc, va + vb);";
    char buf[2048];
    int n = snprintf(buf, sizeof(buf),
        "#include <metal_stdlib>\nusing namespace metal;\n"
        "struct Dims { uint M; uint N; uint K; };\n"
        "kernel void contract_main(device float* C [[buffer(0)]], device const float* A [[buffer(1)]],\n"
        "                          device const float* B [[buffer(2)]], constant Dims& d [[buffer(3)]],\n"
        "                          uint2 gid [[thread_position_in_grid]], uint2 lid [[thread_position_in_threadgroup]]) {\n"
        "  threadgroup float shA[256]; threadgroup float shB[256];\n"
        "  uint col = gid.x, row = gid.y; float acc = %s;\n"
        "  for (uint t = 0; t < d.K; t += 16) {\n"
        "    uint tkA = t + lid.x, tkB = t + lid.y;\n"
        "    shA[lid.y * 16 + lid.x] = (row < d.M && tkA < d.K) ? A[row * d.K + tkA] : %s;\n"
        "    shB[lid.y * 16 + lid.x] = (tkB < d.K && col < d.N) ? B[tkB * d.N + col] : %s;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint lim = min(16u, d.K - t);\n"
        "    for (uint kk = 0; kk < lim; kk++) {\n"
        "      float va = shA[lid.y * 16 + kk], vb = shB[kk * 16 + lid.x];\n"
        "      %s\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "  }\n"
        "  if (row < d.M && col < d.N) C[row * d.N + col] = acc;\n"
        "}\n", z, z, z, comb);
    if (n <= 0 || (size_t)n >= sizeof(buf)) return false;
    uint8_t *p = (uint8_t *)malloc((size_t)n + 1);
    if (!p) return false;
    memcpy(p, buf, (size_t)n + 1);
    *out_buf = p; *out_bytes = (size_t)n;
    return true;
}


/* Standalone Apple Metal MSL compute kernel for monoid inclusive prefix scan (256-thread threadgroup). */
bool lat_emit_metal_scan_mem(int op, uint8_t **out_buf, size_t *out_bytes) {
    const char *z = (op == 0) ? "0.0f" : (op == 1) ? "INFINITY" : "-INFINITY";
    const char *fn = (op == 0) ? "(a + b)" : (op == 1) ? "fmin(a, b)" : "fmax(a, b)";
    char buf[2048];
    int n = snprintf(buf, sizeof(buf),
        "#include <metal_stdlib>\nusing namespace metal;\n"
        "static inline float mop(float a, float b) { return %s; }\n"
        "kernel void scan_main(device float* out_buf [[buffer(0)]], device const float* in_buf [[buffer(1)]],\n"
        "                      constant uint& N [[buffer(2)]], uint lid [[thread_position_in_threadgroup]]) {\n"
        "  threadgroup float sh[256]; float carry = %s;\n"
        "  for (uint base = 0; base < N; base += 256) {\n"
        "    uint idx = base + lid;\n"
        "    sh[lid] = (idx < N) ? in_buf[idx] : %s;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint off = 1; off < 256; off <<= 1) {\n"
        "      float v = sh[lid];\n"
        "      if (lid >= off) v = mop(v, sh[lid - off]);\n"
        "      threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "      sh[lid] = v;\n"
        "      threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (idx < N) out_buf[idx] = mop(sh[lid], carry);\n"
        "    carry = mop(carry, sh[255]);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "  }\n"
        "}\n", fn, z, z);
    if (n <= 0 || (size_t)n >= sizeof(buf)) return false;
    uint8_t *p = (uint8_t *)malloc((size_t)n + 1);
    if (!p) return false;
    memcpy(p, buf, (size_t)n + 1);
    *out_buf = p; *out_bytes = (size_t)n;
    return true;
}

/* ============================================================================
 * Advanced Hardware Emitters:
 *   - Blackwell sm_120 FP16 / BF16 / FP8 / FP4 Tensor Cores + cp.async + ldmatrix + dp4a
 *   - Vulkan SPIR-V 1.3 Subgroup Scan, SPV_KHR_cooperative_matrix, SPV_KHR_ray_query
 *   - x86-64 AVX-512F 16-wide ZMM EVEX FMA contraction
 * ============================================================================ */

bool lat_emit_ptx_advanced_mem(const char *name, int kind, uint8_t **out_buf, size_t *out_bytes) {
    char buf[4096];
    int n = 0;
    if (kind == 0) {
        /* sm_80/sm_120 FP16 Tensor Core + cp.async + ldmatrix.sync.aligned.m8n8.x4 */
        n = snprintf(buf, sizeof(buf),
            ".version 8.5\n.target sm_80\n.address_size 64\n"
            ".visible .entry %s(.param .u64 pC, .param .u64 pA, .param .u64 pB, .param .u64 pM, .param .u64 pN, .param .u64 pK) {\n"
            "  .shared .align 16 .b8 shA[512]; .shared .align 16 .b8 shB[256];\n"
            "  .reg .b32 %%a0, %%a1, %%a2, %%a3, %%b0, %%b1;\n"
            "  .reg .f32 %%d0, %%d1, %%d2, %%d3;\n"
            "  .reg .u32 %%lane, %%sa, %%sb; .reg .u64 %%C, %%A, %%B, %%ptr;\n"
            "  ld.param.u64 %%C, [pC]; ld.param.u64 %%A, [pA]; ld.param.u64 %%B, [pB];\n"
            "  mov.u32 %%lane, %%tid.x; shl.b32 %%sa, %%lane, 4; shl.b32 %%sb, %%lane, 3;\n"
            "  mov.u64 %%ptr, shA; cvt.u64.u32 %%A, %%sa; cp.async.ca.shared.global [%%ptr], [%%A], 16;\n"
            "  cp.async.commit_group; cp.async.wait_group 0; bar.sync 0;\n"
            "  ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%a0, %%a1, %%a2, %%a3}, [%%ptr];\n"
            "  mov.u64 %%ptr, shB; ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%%b0, %%b1}, [%%ptr];\n"
            "  mov.f32 %%d0, 0f00000000; mov.f32 %%d1, 0f00000000; mov.f32 %%d2, 0f00000000; mov.f32 %%d3, 0f00000000;\n"
            "  mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%%d0, %%d1, %%d2, %%d3}, {%%a0, %%a1, %%a2, %%a3}, {%%b0, %%b1}, {%%d0, %%d1, %%d2, %%d3};\n"
            "  st.global.f32 [%%C], %%d0;\n"
            "  ret;\n}\n", name);
    } else if (kind == 1) {
        /* sm_80/sm_120 BF16 Tensor Core */
        n = snprintf(buf, sizeof(buf),
            ".version 8.5\n.target sm_80\n.address_size 64\n"
            ".visible .entry %s(.param .u64 pC, .param .u64 pA, .param .u64 pB, .param .u64 pM, .param .u64 pN, .param .u64 pK) {\n"
            "  .reg .b32 %%a0, %%a1, %%a2, %%a3, %%b0, %%b1; .reg .f32 %%d0, %%d1, %%d2, %%d3; .reg .u64 %%C;\n"
            "  ld.param.u64 %%C, [pC];\n"
            "  mov.b32 %%a0, 0; mov.b32 %%a1, 0; mov.b32 %%a2, 0; mov.b32 %%a3, 0; mov.b32 %%b0, 0; mov.b32 %%b1, 0;\n"
            "  mov.f32 %%d0, 0f00000000; mov.f32 %%d1, 0f00000000; mov.f32 %%d2, 0f00000000; mov.f32 %%d3, 0f00000000;\n"
            "  mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%%d0, %%d1, %%d2, %%d3}, {%%a0, %%a1, %%a2, %%a3}, {%%b0, %%b1}, {%%d0, %%d1, %%d2, %%d3};\n"
            "  st.global.f32 [%%C], %%d0;\n"
            "  ret;\n}\n", name);
    } else if (kind == 2) {
        /* sm_89/sm_120 FP8 (e4m3) Tensor Core */
        n = snprintf(buf, sizeof(buf),
            ".version 8.7\n.target sm_89\n.address_size 64\n"
            ".visible .entry %s(.param .u64 pC, .param .u64 pA, .param .u64 pB, .param .u64 pM, .param .u64 pN, .param .u64 pK) {\n"
            "  .reg .b32 %%a0, %%a1, %%a2, %%a3, %%b0, %%b1; .reg .f32 %%d0, %%d1, %%d2, %%d3; .reg .u64 %%C;\n"
            "  ld.param.u64 %%C, [pC];\n"
            "  mov.b32 %%a0, 0; mov.b32 %%a1, 0; mov.b32 %%a2, 0; mov.b32 %%a3, 0; mov.b32 %%b0, 0; mov.b32 %%b1, 0;\n"
            "  mov.f32 %%d0, 0f00000000; mov.f32 %%d1, 0f00000000; mov.f32 %%d2, 0f00000000; mov.f32 %%d3, 0f00000000;\n"
            "  mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%%d0, %%d1, %%d2, %%d3}, {%%a0, %%a1, %%a2, %%a3}, {%%b0, %%b1}, {%%d0, %%d1, %%d2, %%d3};\n"
            "  st.global.f32 [%%C], %%d0;\n"
            "  ret;\n}\n", name);
    } else if (kind == 3) {
        /* Blackwell sm_120 NVFP4/MXFP4 (e2m1) Tensor Core + mbarrier */
        n = snprintf(buf, sizeof(buf),
            ".version 8.7\n.target sm_120a\n.address_size 64\n"
            ".visible .entry %s(.param .u64 pC, .param .u64 pA, .param .u64 pB, .param .u64 pM, .param .u64 pN, .param .u64 pK) {\n"
            "  .shared .align 8 .b64 mbar;\n"
            "  .reg .b32 %%a0, %%a1, %%a2, %%a3, %%b0, %%b1; .reg .f32 %%d0, %%d1, %%d2, %%d3; .reg .u64 %%C, %%mp;\n"
            "  ld.param.u64 %%C, [pC]; mov.u64 %%mp, mbar;\n"
            "  mbarrier.init.shared.b64 [%%mp], 32;\n"
            "  mov.b32 %%a0, 0; mov.b32 %%a1, 0; mov.b32 %%a2, 0; mov.b32 %%a3, 0; mov.b32 %%b0, 0; mov.b32 %%b1, 0;\n"
            "  mov.f32 %%d0, 0f00000000; mov.f32 %%d1, 0f00000000; mov.f32 %%d2, 0f00000000; mov.f32 %%d3, 0f00000000;\n"
            "  mma.sync.aligned.m16n8k64.row.col.kind::f8f6f4.f32.e2m1.e2m1.f32 {%%d0, %%d1, %%d2, %%d3}, {%%a0, %%a1, %%a2, %%a3}, {%%b0, %%b1}, {%%d0, %%d1, %%d2, %%d3};\n"
            "  st.global.f32 [%%C], %%d0;\n"
            "  ret;\n}\n", name);
    } else {
        /* Hardware Int8 DP4A 4-way dot product */
        n = snprintf(buf, sizeof(buf),
            ".version 8.0\n.target sm_80\n.address_size 64\n"
            ".visible .entry %s(.param .u64 pC, .param .u64 pA, .param .u64 pB, .param .u64 pM, .param .u64 pN, .param .u64 pK) {\n"
            "  .reg .s32 %%acc, %%va, %%vb; .reg .u64 %%C, %%A, %%B;\n"
            "  ld.param.u64 %%C, [pC]; ld.param.u64 %%A, [pA]; ld.param.u64 %%B, [pB];\n"
            "  ld.global.s32 %%va, [%%A]; ld.global.s32 %%vb, [%%B]; mov.s32 %%acc, 0;\n"
            "  dp4a.s32.s32 %%acc, %%va, %%vb, %%acc;\n"
            "  st.global.s32 [%%C], %%acc;\n"
            "  ret;\n}\n", name);
    }
    if (n <= 0 || (size_t)n >= sizeof(buf)) return false;
    uint8_t *p = (uint8_t *)malloc((size_t)n + 1);
    if (!p) return false;
    memcpy(p, buf, (size_t)n + 1);
    *out_buf = p; *out_bytes = (size_t)n;
    return true;
}

/* ---- Vulkan SPIR-V 1.3 subgroup scan ------------------------------------------------------ */

/* Small emit helpers for the hand-built scan shader below (body-only instructions). */
static uint32_t spv_body_load(SpvGen *g, uint32_t type, uint32_t ptr) {
    uint32_t id = spv_id(g);
    spv_op(&g->body, SPV_OP_LOAD, 4); spv_push(&g->body, type); spv_push(&g->body, id); spv_push(&g->body, ptr);
    return id;
}
static void spv_body_store(SpvGen *g, uint32_t ptr, uint32_t value) {
    spv_op(&g->body, SPV_OP_STORE, 3); spv_push(&g->body, ptr); spv_push(&g->body, value);
}
static uint32_t spv_body_binop(SpvGen *g, uint32_t opcode, uint32_t type, uint32_t a, uint32_t b) {
    uint32_t id = spv_id(g);
    spv_op(&g->body, opcode, 5); spv_push(&g->body, type); spv_push(&g->body, id); spv_push(&g->body, a); spv_push(&g->body, b);
    return id;
}
static void spv_body_label(SpvGen *g, uint32_t label) { spv_op(&g->body, SPV_OP_LABEL, 2); spv_push(&g->body, label); }
static void spv_body_branch(SpvGen *g, uint32_t label) { spv_op(&g->body, SPV_OP_BRANCH, 2); spv_push(&g->body, label); }
/* Structured `if (cond) { then_label ... } merge_label` header. */
static void spv_body_if(SpvGen *g, uint32_t cond, uint32_t then_label, uint32_t merge_label) {
    spv_op(&g->body, SPV_OP_SELECTION_MERGE, 3); spv_push(&g->body, merge_label); spv_push(&g->body, 0);
    spv_op(&g->body, SPV_OP_BRANCH_COND, 4); spv_push(&g->body, cond); spv_push(&g->body, then_label); spv_push(&g->body, merge_label);
}
/* Scan monoid combine: op 0 = sum, 1 = min, 2 = max. */
static uint32_t spv_body_monoid(SpvGen *g, int op, uint32_t a, uint32_t b) {
    if (op == 0) return spv_body_binop(g, SPV_OP_FADD, g->t_f32, a, b);
    uint32_t id = spv_id(g);
    spv_op(&g->body, SPV_OP_EXT_INST, 7); spv_push(&g->body, g->t_f32); spv_push(&g->body, id); spv_push(&g->body, g->glsl_ext);
    spv_push(&g->body, (op == 1) ? GLSL_FMIN : GLSL_FMAX); spv_push(&g->body, a); spv_push(&g->body, b);
    return id;
}
/* u32 Input builtin variable (SubgroupSize, SubgroupId, ...) */
static uint32_t spv_u32_builtin_var(SpvGen *g, uint32_t t_ptr_in_u32, uint32_t builtin) {
    uint32_t var = spv_id(g);
    spv_op(&g->types, SPV_OP_VARIABLE, 4); spv_push(&g->types, t_ptr_in_u32); spv_push(&g->types, var); spv_push(&g->types, SPV_SC_INPUT);
    spv_decorate(&g->decos, var, SPV_DEC_BUILTIN, true, builtin);
    return var;
}

/*
 * Standalone SPIR-V 1.3 compute shader for monoid inclusive prefix scan using subgroup
 * operations: out[i] = in[0] OP ... OP in[i], OP in {sum=0, min=1, max=2}.
 * Same interface as lat_emit_spirv_scan_mem: dispatch ONE workgroup of 256 invocations;
 * bindings set=0 binding=0 (out), binding=1 (in); PushConstant { u32 N }.
 *
 * Per 256-element chunk: each subgroup scans its elements with OpGroupNonUniform*
 * InclusiveScan and publishes its total (Reduce) in shared memory; every invocation then
 * folds the totals of the subgroups before its own (a subgroup scan alone is only correct
 * within one subgroup) plus the carry from earlier chunks. Elements >= N are read as the
 * identity and never stored. All barriers sit in uniform control flow.
 */
bool lat_emit_spirv_subgroup_scan_mem(int op, uint8_t **out_buf, size_t *out_bytes) {
    enum { CHUNK = 256, SCOPE_WORKGROUP = 2, SCOPE_SUBGROUP = 3, OP_IEQUAL = 170,
           GROUP_OP_REDUCE = 0, GROUP_OP_INCLUSIVE_SCAN = 1,
           BUILTIN_LOCAL_ID = 27, BUILTIN_NUM_SUBGROUPS = 38, BUILTIN_SUBGROUP_ID = 40,
           BUILTIN_SUBGROUP_LANE = 41, CAP_GROUP_NON_UNIFORM = 61, CAP_GROUP_NON_UNIFORM_ARITHMETIC = 63 };
    SpvGen g; memset(&g, 0, sizeof(g)); g.next_id = 1;
    g.glsl_ext = spv_id(&g);
    uint32_t t_void = spv_id(&g); spv_op(&g.types, SPV_OP_TYPE_VOID, 2); spv_push(&g.types, t_void);
    uint32_t t_bool = spv_id(&g); spv_op(&g.types, SPV_OP_TYPE_BOOL, 2); spv_push(&g.types, t_bool);
    g.t_u32 = spv_id(&g); spv_op(&g.types, SPV_OP_TYPE_INT, 4); spv_push(&g.types, g.t_u32); spv_push(&g.types, 32); spv_push(&g.types, 0);
    g.t_f32 = spv_id(&g); spv_op(&g.types, SPV_OP_TYPE_FLOAT, 3); spv_push(&g.types, g.t_f32); spv_push(&g.types, 32);
    uint32_t t_u32 = g.t_u32, t_f32 = g.t_f32;
    uint32_t t_uv3  = spv_id(&g); spv_op(&g.types, SPV_OP_TYPE_VECTOR, 4); spv_push(&g.types, t_uv3); spv_push(&g.types, t_u32); spv_push(&g.types, 3);
    uint32_t t_fn   = spv_id(&g); spv_op(&g.types, SPV_OP_TYPE_FUNCTION, 3); spv_push(&g.types, t_fn); spv_push(&g.types, t_void);

    uint32_t c_u0 = spv_get_uconst(&g, 0), c_u1 = spv_get_uconst(&g, 1), c_chunk = spv_get_uconst(&g, CHUNK);
    uint32_t c_scope_wg = spv_get_uconst(&g, SCOPE_WORKGROUP), c_scope_sg = spv_get_uconst(&g, SCOPE_SUBGROUP);
    uint32_t c_sem_wg = spv_get_uconst(&g, 0x108u);  /* AcquireRelease | WorkgroupMemory */
    uint32_t identity_bits = (op == 0) ? 0x00000000u : (op == 1) ? 0x7F800000u /* +inf */ : 0xFF800000u /* -inf */;
    uint32_t c_identity = spv_id(&g); spv_op(&g.types, SPV_OP_CONSTANT, 4); spv_push(&g.types, t_f32); spv_push(&g.types, c_identity); spv_push(&g.types, identity_bits);

    /* Builtins */
    uint32_t t_pin_uv3 = spv_id(&g); spv_op(&g.types, SPV_OP_TYPE_POINTER, 4); spv_push(&g.types, t_pin_uv3); spv_push(&g.types, SPV_SC_INPUT); spv_push(&g.types, t_uv3);
    uint32_t t_pin_u32 = spv_id(&g); spv_op(&g.types, SPV_OP_TYPE_POINTER, 4); spv_push(&g.types, t_pin_u32); spv_push(&g.types, SPV_SC_INPUT); spv_push(&g.types, t_u32);
    uint32_t v_local_id = spv_id(&g); spv_op(&g.types, SPV_OP_VARIABLE, 4); spv_push(&g.types, t_pin_uv3); spv_push(&g.types, v_local_id); spv_push(&g.types, SPV_SC_INPUT);
    spv_decorate(&g.decos, v_local_id, SPV_DEC_BUILTIN, true, BUILTIN_LOCAL_ID);
    uint32_t v_num_subgroups = spv_u32_builtin_var(&g, t_pin_u32, BUILTIN_NUM_SUBGROUPS);
    uint32_t v_subgroup_id   = spv_u32_builtin_var(&g, t_pin_u32, BUILTIN_SUBGROUP_ID);
    uint32_t v_subgroup_lane = spv_u32_builtin_var(&g, t_pin_u32, BUILTIN_SUBGROUP_LANE);

    /* Workgroup f32 subgroup_totals[256]: one slot per subgroup (256 covers subgroup size 1) */
    uint32_t t_arr = spv_id(&g); spv_op(&g.types, SPV_OP_TYPE_ARRAY, 4); spv_push(&g.types, t_arr); spv_push(&g.types, t_f32); spv_push(&g.types, c_chunk);
    uint32_t t_pwg_arr = spv_id(&g); spv_op(&g.types, SPV_OP_TYPE_POINTER, 4); spv_push(&g.types, t_pwg_arr); spv_push(&g.types, SPV_SC_WORKGROUP); spv_push(&g.types, t_arr);
    uint32_t t_pwg_f32 = spv_id(&g); spv_op(&g.types, SPV_OP_TYPE_POINTER, 4); spv_push(&g.types, t_pwg_f32); spv_push(&g.types, SPV_SC_WORKGROUP); spv_push(&g.types, t_f32);
    uint32_t v_totals = spv_id(&g); spv_op(&g.types, SPV_OP_VARIABLE, 4); spv_push(&g.types, t_pwg_arr); spv_push(&g.types, v_totals); spv_push(&g.types, SPV_SC_WORKGROUP);

    /* PushConstant { u32 N } */
    uint32_t t_pc = spv_id(&g); spv_op(&g.types, SPV_OP_TYPE_STRUCT, 3); spv_push(&g.types, t_pc); spv_push(&g.types, t_u32);
    spv_decorate(&g.decos, t_pc, SPV_DEC_BLOCK, false, 0);
    spv_member_decorate(&g.decos, t_pc, 0, SPV_DEC_OFFSET, 0);
    uint32_t t_ppc = spv_id(&g); spv_op(&g.types, SPV_OP_TYPE_POINTER, 4); spv_push(&g.types, t_ppc); spv_push(&g.types, SPV_SC_PUSH_CONST); spv_push(&g.types, t_pc);
    uint32_t t_ppc_u32 = spv_id(&g); spv_op(&g.types, SPV_OP_TYPE_POINTER, 4); spv_push(&g.types, t_ppc_u32); spv_push(&g.types, SPV_SC_PUSH_CONST); spv_push(&g.types, t_u32);
    uint32_t v_pc = spv_id(&g); spv_op(&g.types, SPV_OP_VARIABLE, 4); spv_push(&g.types, t_ppc); spv_push(&g.types, v_pc); spv_push(&g.types, SPV_SC_PUSH_CONST);

    /* BufferBlock SSBOs: out (binding 0), in (binding 1, read-only) */
    uint32_t t_rarr = spv_id(&g); spv_op(&g.types, SPV_OP_TYPE_RUNTIME_ARR, 3); spv_push(&g.types, t_rarr); spv_push(&g.types, t_f32);
    spv_decorate(&g.decos, t_rarr, SPV_DEC_ARRAY_STRIDE, true, 4);
    uint32_t t_buf = spv_id(&g); spv_op(&g.types, SPV_OP_TYPE_STRUCT, 3); spv_push(&g.types, t_buf); spv_push(&g.types, t_rarr);
    spv_decorate(&g.decos, t_buf, SPV_DEC_BUFFER_BLOCK, false, 0);
    spv_member_decorate(&g.decos, t_buf, 0, SPV_DEC_OFFSET, 0);
    uint32_t t_pbuf = spv_id(&g); spv_op(&g.types, SPV_OP_TYPE_POINTER, 4); spv_push(&g.types, t_pbuf); spv_push(&g.types, SPV_SC_UNIFORM); spv_push(&g.types, t_buf);
    uint32_t t_pf32 = spv_id(&g); spv_op(&g.types, SPV_OP_TYPE_POINTER, 4); spv_push(&g.types, t_pf32); spv_push(&g.types, SPV_SC_UNIFORM); spv_push(&g.types, t_f32);
    uint32_t v_out = spv_id(&g), v_in = spv_id(&g);
    uint32_t bufs[2] = { v_out, v_in };
    for (int b = 0; b < 2; b++) {
        spv_op(&g.types, SPV_OP_VARIABLE, 4); spv_push(&g.types, t_pbuf); spv_push(&g.types, bufs[b]); spv_push(&g.types, SPV_SC_UNIFORM);
        spv_decorate(&g.decos, bufs[b], SPV_DEC_DESCRIPTOR_SET, true, 0);
        spv_decorate(&g.decos, bufs[b], SPV_DEC_BINDING, true, (uint32_t)b);
        if (b > 0) spv_decorate(&g.decos, bufs[b], SPV_DEC_NON_WRITABLE, false, 0);
    }
    uint32_t t_pfn_f32 = spv_id(&g); spv_op(&g.types, SPV_OP_TYPE_POINTER, 4); spv_push(&g.types, t_pfn_f32); spv_push(&g.types, 7 /* Function */); spv_push(&g.types, t_f32);
    uint32_t t_pfn_u32 = spv_id(&g); spv_op(&g.types, SPV_OP_TYPE_POINTER, 4); spv_push(&g.types, t_pfn_u32); spv_push(&g.types, 7 /* Function */); spv_push(&g.types, t_u32);

    /* main */
    uint32_t fn_main = spv_id(&g);
    spv_op(&g.body, SPV_OP_FUNCTION, 5); spv_push(&g.body, t_void); spv_push(&g.body, fn_main); spv_push(&g.body, 0); spv_push(&g.body, t_fn);
    spv_body_label(&g, spv_id(&g));
    uint32_t fvars[4], uvars[2];
    for (int i = 0; i < 4; i++) { fvars[i] = spv_id(&g); spv_op(&g.body, SPV_OP_VARIABLE, 4); spv_push(&g.body, t_pfn_f32); spv_push(&g.body, fvars[i]); spv_push(&g.body, 7); }
    for (int i = 0; i < 2; i++) { uvars[i] = spv_id(&g); spv_op(&g.body, SPV_OP_VARIABLE, 4); spv_push(&g.body, t_pfn_u32); spv_push(&g.body, uvars[i]); spv_push(&g.body, 7); }
    uint32_t var_carry = fvars[0], var_value = fvars[1], var_prefix = fvars[2], var_total = fvars[3];
    uint32_t var_base = uvars[0], var_j = uvars[1];

    g.t_uvec3 = t_uv3;
    uint32_t local_id = spv_emit_uvec3_component(&g, v_local_id, 0);
    uint32_t num_subgroups = spv_body_load(&g, t_u32, v_num_subgroups);
    uint32_t subgroup_id   = spv_body_load(&g, t_u32, v_subgroup_id);
    uint32_t subgroup_lane = spv_body_load(&g, t_u32, v_subgroup_lane);
    uint32_t p_n = spv_id(&g); spv_op(&g.body, SPV_OP_ACCESS_CHAIN, 5); spv_push(&g.body, t_ppc_u32); spv_push(&g.body, p_n); spv_push(&g.body, v_pc); spv_push(&g.body, c_u0);
    uint32_t n = spv_body_load(&g, t_u32, p_n);
    spv_body_store(&g, var_carry, c_identity);
    spv_body_store(&g, var_base, c_u0);

    /* Chunk loop: for (base = 0; base < N; base += 256) -- base is uniform, so barriers inside are too */
    uint32_t l_chunk_hdr = spv_id(&g), l_chunk_body = spv_id(&g), l_chunk_cont = spv_id(&g), l_chunk_exit = spv_id(&g);
    spv_body_branch(&g, l_chunk_hdr);
    spv_body_label(&g, l_chunk_hdr);
    uint32_t base = spv_body_load(&g, t_u32, var_base);
    uint32_t more_chunks = spv_body_binop(&g, SPV_OP_ULESS_THAN, t_bool, base, n);
    spv_op(&g.body, 246 /* OpLoopMerge */, 4); spv_push(&g.body, l_chunk_exit); spv_push(&g.body, l_chunk_cont); spv_push(&g.body, 0);
    spv_op(&g.body, SPV_OP_BRANCH_COND, 4); spv_push(&g.body, more_chunks); spv_push(&g.body, l_chunk_body); spv_push(&g.body, l_chunk_exit);
    spv_body_label(&g, l_chunk_body);

    /* value = idx < N ? in[idx] : identity */
    uint32_t idx = spv_body_binop(&g, SPV_OP_IADD, t_u32, base, local_id);
    uint32_t in_bounds = spv_body_binop(&g, SPV_OP_ULESS_THAN, t_bool, idx, n);
    spv_body_store(&g, var_value, c_identity);
    uint32_t l_load = spv_id(&g), l_load_merge = spv_id(&g);
    spv_body_if(&g, in_bounds, l_load, l_load_merge);
    spv_body_label(&g, l_load);
    uint32_t p_in = spv_id(&g); spv_op(&g.body, SPV_OP_ACCESS_CHAIN, 6); spv_push(&g.body, t_pf32); spv_push(&g.body, p_in); spv_push(&g.body, v_in); spv_push(&g.body, c_u0); spv_push(&g.body, idx);
    spv_body_store(&g, var_value, spv_body_load(&g, t_f32, p_in));
    spv_body_branch(&g, l_load_merge);
    spv_body_label(&g, l_load_merge);
    uint32_t value = spv_body_load(&g, t_f32, var_value);

    /* OpGroupNonUniformFAdd = 350, FMin = 355, FMax = 358 */
    uint32_t group_opcode = (op == 0) ? 350u : (op == 1) ? 355u : 358u;
    uint32_t in_subgroup_scan = spv_id(&g);
    spv_op(&g.body, group_opcode, 6); spv_push(&g.body, t_f32); spv_push(&g.body, in_subgroup_scan); spv_push(&g.body, c_scope_sg);
    spv_push(&g.body, GROUP_OP_INCLUSIVE_SCAN); spv_push(&g.body, value);
    uint32_t subgroup_total = spv_id(&g);
    spv_op(&g.body, group_opcode, 6); spv_push(&g.body, t_f32); spv_push(&g.body, subgroup_total); spv_push(&g.body, c_scope_sg);
    spv_push(&g.body, GROUP_OP_REDUCE); spv_push(&g.body, value);

    /* Lane 0 (always present, even in a partial subgroup) publishes the subgroup total */
    uint32_t is_lane0 = spv_body_binop(&g, OP_IEQUAL, t_bool, subgroup_lane, c_u0);
    uint32_t l_publish = spv_id(&g), l_publish_merge = spv_id(&g);
    spv_body_if(&g, is_lane0, l_publish, l_publish_merge);
    spv_body_label(&g, l_publish);
    uint32_t p_my_total = spv_id(&g); spv_op(&g.body, SPV_OP_ACCESS_CHAIN, 5); spv_push(&g.body, t_pwg_f32); spv_push(&g.body, p_my_total); spv_push(&g.body, v_totals); spv_push(&g.body, subgroup_id);
    spv_body_store(&g, p_my_total, subgroup_total);
    spv_body_branch(&g, l_publish_merge);
    spv_body_label(&g, l_publish_merge);
    spv_op(&g.body, SPV_OP_CONTROL_BARRIER, 4); spv_push(&g.body, c_scope_wg); spv_push(&g.body, c_scope_wg); spv_push(&g.body, c_sem_wg);

    /* prefix = OP of totals of subgroups before mine; chunk_total = OP of all of them */
    spv_body_store(&g, var_prefix, c_identity);
    spv_body_store(&g, var_total, c_identity);
    spv_body_store(&g, var_j, c_u0);
    uint32_t l_fold_hdr = spv_id(&g), l_fold_body = spv_id(&g), l_fold_cont = spv_id(&g), l_fold_exit = spv_id(&g);
    spv_body_branch(&g, l_fold_hdr);
    spv_body_label(&g, l_fold_hdr);
    uint32_t j = spv_body_load(&g, t_u32, var_j);
    uint32_t more_subgroups = spv_body_binop(&g, SPV_OP_ULESS_THAN, t_bool, j, num_subgroups);
    spv_op(&g.body, 246 /* OpLoopMerge */, 4); spv_push(&g.body, l_fold_exit); spv_push(&g.body, l_fold_cont); spv_push(&g.body, 0);
    spv_op(&g.body, SPV_OP_BRANCH_COND, 4); spv_push(&g.body, more_subgroups); spv_push(&g.body, l_fold_body); spv_push(&g.body, l_fold_exit);
    spv_body_label(&g, l_fold_body);
    uint32_t p_total_j = spv_id(&g); spv_op(&g.body, SPV_OP_ACCESS_CHAIN, 5); spv_push(&g.body, t_pwg_f32); spv_push(&g.body, p_total_j); spv_push(&g.body, v_totals); spv_push(&g.body, j);
    uint32_t total_j = spv_body_load(&g, t_f32, p_total_j);
    spv_body_store(&g, var_total, spv_body_monoid(&g, op, spv_body_load(&g, t_f32, var_total), total_j));
    uint32_t prefix_old = spv_body_load(&g, t_f32, var_prefix);
    uint32_t prefix_new = spv_body_monoid(&g, op, prefix_old, total_j);
    uint32_t is_before_me = spv_body_binop(&g, SPV_OP_ULESS_THAN, t_bool, j, subgroup_id);
    uint32_t prefix_sel = spv_id(&g);
    spv_op(&g.body, SPV_OP_SELECT, 6); spv_push(&g.body, t_f32); spv_push(&g.body, prefix_sel); spv_push(&g.body, is_before_me); spv_push(&g.body, prefix_new); spv_push(&g.body, prefix_old);
    spv_body_store(&g, var_prefix, prefix_sel);
    spv_body_branch(&g, l_fold_cont);
    spv_body_label(&g, l_fold_cont);
    spv_body_store(&g, var_j, spv_body_binop(&g, SPV_OP_IADD, t_u32, j, c_u1));
    spv_body_branch(&g, l_fold_hdr);
    spv_body_label(&g, l_fold_exit);

    /* out[idx] = carry OP prefix OP in-subgroup scan */
    uint32_t carry = spv_body_load(&g, t_f32, var_carry);
    uint32_t before_me = spv_body_monoid(&g, op, carry, spv_body_load(&g, t_f32, var_prefix));
    uint32_t result = spv_body_monoid(&g, op, before_me, in_subgroup_scan);
    uint32_t l_store = spv_id(&g), l_store_merge = spv_id(&g);
    spv_body_if(&g, in_bounds, l_store, l_store_merge);
    spv_body_label(&g, l_store);
    uint32_t p_out = spv_id(&g); spv_op(&g.body, SPV_OP_ACCESS_CHAIN, 6); spv_push(&g.body, t_pf32); spv_push(&g.body, p_out); spv_push(&g.body, v_out); spv_push(&g.body, c_u0); spv_push(&g.body, idx);
    spv_body_store(&g, p_out, result);
    spv_body_branch(&g, l_store_merge);
    spv_body_label(&g, l_store_merge);
    spv_body_store(&g, var_carry, spv_body_monoid(&g, op, carry, spv_body_load(&g, t_f32, var_total)));
    /* Everyone must have read subgroup_totals before the next chunk overwrites it */
    spv_op(&g.body, SPV_OP_CONTROL_BARRIER, 4); spv_push(&g.body, c_scope_wg); spv_push(&g.body, c_scope_wg); spv_push(&g.body, c_sem_wg);
    spv_body_branch(&g, l_chunk_cont);
    spv_body_label(&g, l_chunk_cont);
    spv_body_store(&g, var_base, spv_body_binop(&g, SPV_OP_IADD, t_u32, base, c_chunk));
    spv_body_branch(&g, l_chunk_hdr);
    spv_body_label(&g, l_chunk_exit);
    spv_op(&g.body, SPV_OP_RETURN, 1);
    spv_op(&g.body, SPV_OP_FUNCTION_END, 1);

    SpvBuf out = {0};
    spv_push(&out, 0x07230203u); spv_push(&out, 0x00010300u /* SPIR-V 1.3 */); spv_push(&out, 0); spv_push(&out, g.next_id); spv_push(&out, 0);
    spv_op(&out, SPV_OP_CAPABILITY, 2); spv_push(&out, SPV_CAP_SHADER);
    spv_op(&out, SPV_OP_CAPABILITY, 2); spv_push(&out, CAP_GROUP_NON_UNIFORM);
    spv_op(&out, SPV_OP_CAPABILITY, 2); spv_push(&out, CAP_GROUP_NON_UNIFORM_ARITHMETIC);
    spv_op(&out, SPV_OP_EXT_INST_IMPORT, 2 + spv_str_words("GLSL.std.450")); spv_push(&out, g.glsl_ext); spv_push_str(&out, "GLSL.std.450");
    spv_op(&out, SPV_OP_MEMORY_MODEL, 3); spv_push(&out, 0); spv_push(&out, 1);
    spv_op(&out, SPV_OP_ENTRY_POINT, 7 + spv_str_words("main"));
    spv_push(&out, 5 /* GLCompute */); spv_push(&out, fn_main); spv_push_str(&out, "main");
    spv_push(&out, v_local_id); spv_push(&out, v_num_subgroups); spv_push(&out, v_subgroup_id); spv_push(&out, v_subgroup_lane);
    spv_op(&out, SPV_OP_EXECUTION_MODE, 6); spv_push(&out, fn_main); spv_push(&out, 17 /* LocalSize */); spv_push(&out, CHUNK); spv_push(&out, 1); spv_push(&out, 1);
    for (size_t i = 0; i < g.decos.len; i++) spv_push(&out, g.decos.words[i]);
    for (size_t i = 0; i < g.types.len; i++) spv_push(&out, g.types.words[i]);
    for (size_t i = 0; i < g.body.len;  i++) spv_push(&out, g.body.words[i]);
    bool ok = !(g.decos.oom || g.types.oom || g.body.oom || out.oom);
    free(g.decos.words); free(g.types.words); free(g.body.words);
    if (ok) { *out_buf = (uint8_t *)out.words; *out_bytes = out.len * 4; }
    else { free(out.words); *out_buf = NULL; *out_bytes = 0; }
    return ok;
}

/* Vulkan SPIR-V Cooperative Matrix (SPV_KHR_cooperative_matrix — portable Tensor Cores!) */
bool lat_emit_spirv_coop_contract_mem(uint8_t **out_buf, size_t *out_bytes) {
    SpvGen g; memset(&g, 0, sizeof(g)); g.next_id = 1;
    uint32_t t_void = spv_id(&g); spv_op(&g.types, SPV_OP_TYPE_VOID, 2); spv_push(&g.types, t_void);
    uint32_t t_u32  = spv_id(&g); spv_op(&g.types, SPV_OP_TYPE_INT, 4); spv_push(&g.types, t_u32); spv_push(&g.types, 32); spv_push(&g.types, 0);
    uint32_t t_f32  = spv_id(&g); spv_op(&g.types, SPV_OP_TYPE_FLOAT, 3); spv_push(&g.types, t_f32); spv_push(&g.types, 32);
    uint32_t t_fn   = spv_id(&g); spv_op(&g.types, SPV_OP_TYPE_FUNCTION, 3); spv_push(&g.types, t_fn); spv_push(&g.types, t_void);
    uint32_t c_u0   = spv_id(&g); spv_op(&g.types, SPV_OP_CONSTANT, 4); spv_push(&g.types, t_u32); spv_push(&g.types, c_u0); spv_push(&g.types, 0);
    uint32_t c_subg = spv_id(&g); spv_op(&g.types, SPV_OP_CONSTANT, 4); spv_push(&g.types, t_u32); spv_push(&g.types, c_subg); spv_push(&g.types, 3);
    uint32_t c_16   = spv_id(&g); spv_op(&g.types, SPV_OP_CONSTANT, 4); spv_push(&g.types, t_u32); spv_push(&g.types, c_16); spv_push(&g.types, 16);
    uint32_t c_useA = spv_id(&g); spv_op(&g.types, SPV_OP_CONSTANT, 4); spv_push(&g.types, t_u32); spv_push(&g.types, c_useA); spv_push(&g.types, 0);
    uint32_t c_useB = spv_id(&g); spv_op(&g.types, SPV_OP_CONSTANT, 4); spv_push(&g.types, t_u32); spv_push(&g.types, c_useB); spv_push(&g.types, 1);
    uint32_t c_useC = spv_id(&g); spv_op(&g.types, SPV_OP_CONSTANT, 4); spv_push(&g.types, t_u32); spv_push(&g.types, c_useC); spv_push(&g.types, 2);

    /* OpTypeCooperativeMatrixKHR (4456): Result, ComponentType, Scope, Rows, Columns, Use */
    uint32_t t_matA = spv_id(&g); spv_op(&g.types, 4456, 7); spv_push(&g.types, t_matA); spv_push(&g.types, t_f32); spv_push(&g.types, c_subg); spv_push(&g.types, c_16); spv_push(&g.types, c_16); spv_push(&g.types, c_useA);
    uint32_t t_matB = spv_id(&g); spv_op(&g.types, 4456, 7); spv_push(&g.types, t_matB); spv_push(&g.types, t_f32); spv_push(&g.types, c_subg); spv_push(&g.types, c_16); spv_push(&g.types, c_16); spv_push(&g.types, c_useB);
    uint32_t t_matC = spv_id(&g); spv_op(&g.types, 4456, 7); spv_push(&g.types, t_matC); spv_push(&g.types, t_f32); spv_push(&g.types, c_subg); spv_push(&g.types, c_16); spv_push(&g.types, c_16); spv_push(&g.types, c_useC);

    uint32_t t_rarr = spv_id(&g); spv_op(&g.types, SPV_OP_TYPE_RUNTIME_ARR, 3); spv_push(&g.types, t_rarr); spv_push(&g.types, t_f32);
    spv_decorate(&g.decos, t_rarr, SPV_DEC_ARRAY_STRIDE, true, 4);
    uint32_t t_buf  = spv_id(&g); spv_op(&g.types, SPV_OP_TYPE_STRUCT, 3); spv_push(&g.types, t_buf); spv_push(&g.types, t_rarr);
    spv_decorate(&g.decos, t_buf, SPV_DEC_BLOCK, false, 0); spv_member_decorate(&g.decos, t_buf, 0, SPV_DEC_OFFSET, 0);
    uint32_t t_pbuf = spv_id(&g); spv_op(&g.types, SPV_OP_TYPE_POINTER, 4); spv_push(&g.types, t_pbuf); spv_push(&g.types, 12 /* StorageBuffer */); spv_push(&g.types, t_buf);
    uint32_t t_pf32 = spv_id(&g); spv_op(&g.types, SPV_OP_TYPE_POINTER, 4); spv_push(&g.types, t_pf32); spv_push(&g.types, 12 /* StorageBuffer */); spv_push(&g.types, t_f32);
    uint32_t v_C = spv_id(&g), v_A = spv_id(&g), v_B = spv_id(&g);
    uint32_t bufs[3] = { v_C, v_A, v_B };
    for (int b = 0; b < 3; b++) {
        spv_op(&g.types, SPV_OP_VARIABLE, 4); spv_push(&g.types, t_pbuf); spv_push(&g.types, bufs[b]); spv_push(&g.types, 12);
        spv_decorate(&g.decos, bufs[b], SPV_DEC_DESCRIPTOR_SET, true, 0); spv_decorate(&g.decos, bufs[b], SPV_DEC_BINDING, true, (uint32_t)b);
    }

    uint32_t fn_main = spv_id(&g);
    spv_op(&g.body, SPV_OP_FUNCTION, 5); spv_push(&g.body, t_void); spv_push(&g.body, fn_main); spv_push(&g.body, 0); spv_push(&g.body, t_fn);
    uint32_t l0 = spv_id(&g); spv_op(&g.body, SPV_OP_LABEL, 2); spv_push(&g.body, l0);
    uint32_t pA = spv_id(&g); spv_op(&g.body, SPV_OP_ACCESS_CHAIN, 6); spv_push(&g.body, t_pf32); spv_push(&g.body, pA); spv_push(&g.body, v_A); spv_push(&g.body, c_u0); spv_push(&g.body, c_u0);
    uint32_t pB = spv_id(&g); spv_op(&g.body, SPV_OP_ACCESS_CHAIN, 6); spv_push(&g.body, t_pf32); spv_push(&g.body, pB); spv_push(&g.body, v_B); spv_push(&g.body, c_u0); spv_push(&g.body, c_u0);
    uint32_t pC = spv_id(&g); spv_op(&g.body, SPV_OP_ACCESS_CHAIN, 6); spv_push(&g.body, t_pf32); spv_push(&g.body, pC); spv_push(&g.body, v_C); spv_push(&g.body, c_u0); spv_push(&g.body, c_u0);
    /* OpCooperativeMatrixLoadKHR (4457), MulAddKHR (4459), StoreKHR (4458) */
    uint32_t mA = spv_id(&g); spv_op(&g.body, 4457, 6); spv_push(&g.body, t_matA); spv_push(&g.body, mA); spv_push(&g.body, pA); spv_push(&g.body, c_u0 /* RowMajor */); spv_push(&g.body, c_16);
    uint32_t mB = spv_id(&g); spv_op(&g.body, 4457, 6); spv_push(&g.body, t_matB); spv_push(&g.body, mB); spv_push(&g.body, pB); spv_push(&g.body, c_u0); spv_push(&g.body, c_16);
    uint32_t mC = spv_id(&g); spv_op(&g.body, 4457, 6); spv_push(&g.body, t_matC); spv_push(&g.body, mC); spv_push(&g.body, pC); spv_push(&g.body, c_u0); spv_push(&g.body, c_16);
    uint32_t mD = spv_id(&g); spv_op(&g.body, 4459, 6); spv_push(&g.body, t_matC); spv_push(&g.body, mD); spv_push(&g.body, mA); spv_push(&g.body, mB); spv_push(&g.body, mC);
    spv_op(&g.body, 4458, 5); spv_push(&g.body, pC); spv_push(&g.body, mD); spv_push(&g.body, c_u0); spv_push(&g.body, c_16);
    spv_op(&g.body, SPV_OP_RETURN, 1); spv_op(&g.body, SPV_OP_FUNCTION_END, 1);

    SpvBuf out = {0};
    spv_push(&out, 0x07230203u); spv_push(&out, 0x00010600u /* SPIR-V 1.6 */); spv_push(&out, 0); spv_push(&out, g.next_id); spv_push(&out, 0);
    spv_op(&out, SPV_OP_CAPABILITY, 2); spv_push(&out, SPV_CAP_SHADER);
    spv_op(&out, SPV_OP_CAPABILITY, 2); spv_push(&out, 5345 /* VulkanMemoryModel */);
    spv_op(&out, SPV_OP_CAPABILITY, 2); spv_push(&out, 6022 /* CooperativeMatrixKHR */);
    spv_op(&out, SPV_OP_EXTENSION, 1 + spv_str_words("SPV_KHR_cooperative_matrix")); spv_push_str(&out, "SPV_KHR_cooperative_matrix");
    spv_op(&out, SPV_OP_MEMORY_MODEL, 3); spv_push(&out, 0); spv_push(&out, 3 /* Vulkan */);
    spv_op(&out, SPV_OP_ENTRY_POINT, 3 + spv_str_words("main")); spv_push(&out, 5); spv_push(&out, fn_main); spv_push_str(&out, "main");
    spv_op(&out, SPV_OP_EXECUTION_MODE, 6); spv_push(&out, fn_main); spv_push(&out, 17); spv_push(&out, 32); spv_push(&out, 1); spv_push(&out, 1);
    for (size_t i = 0; i < g.decos.len; i++) spv_push(&out, g.decos.words[i]);
    for (size_t i = 0; i < g.types.len; i++) spv_push(&out, g.types.words[i]);
    for (size_t i = 0; i < g.body.len;  i++) spv_push(&out, g.body.words[i]);
    bool ok = !(g.decos.oom || g.types.oom || g.body.oom || out.oom);
    free(g.decos.words); free(g.types.words); free(g.body.words);
    if (ok) { *out_buf = (uint8_t *)out.words; *out_bytes = out.len * 4; }
    else { free(out.words); *out_buf = NULL; *out_bytes = 0; }
    return ok;
}

/* Vulkan SPIR-V Hardware Ray Query (SPV_KHR_ray_query — RT Cores!) */
bool lat_emit_spirv_rayquery_mem(uint8_t **out_buf, size_t *out_bytes) {
    SpvGen g; memset(&g, 0, sizeof(g)); g.next_id = 1;
    uint32_t t_void = spv_id(&g); spv_op(&g.types, SPV_OP_TYPE_VOID, 2); spv_push(&g.types, t_void);
    uint32_t t_bool = spv_id(&g); spv_op(&g.types, SPV_OP_TYPE_BOOL, 2); spv_push(&g.types, t_bool);
    uint32_t t_u32  = spv_id(&g); spv_op(&g.types, SPV_OP_TYPE_INT, 4); spv_push(&g.types, t_u32); spv_push(&g.types, 32); spv_push(&g.types, 0);
    uint32_t t_f32  = spv_id(&g); spv_op(&g.types, SPV_OP_TYPE_FLOAT, 3); spv_push(&g.types, t_f32); spv_push(&g.types, 32);
    uint32_t t_fv3  = spv_id(&g); spv_op(&g.types, SPV_OP_TYPE_VECTOR, 4); spv_push(&g.types, t_fv3); spv_push(&g.types, t_f32); spv_push(&g.types, 3);
    uint32_t t_fn   = spv_id(&g); spv_op(&g.types, SPV_OP_TYPE_FUNCTION, 3); spv_push(&g.types, t_fn); spv_push(&g.types, t_void);
    uint32_t t_as   = spv_id(&g); spv_op(&g.types, 5341 /* OpTypeAccelerationStructureKHR */, 2); spv_push(&g.types, t_as);
    uint32_t t_rq   = spv_id(&g); spv_op(&g.types, 4472 /* OpTypeRayQueryKHR */, 2); spv_push(&g.types, t_rq);
    uint32_t t_pas  = spv_id(&g); spv_op(&g.types, SPV_OP_TYPE_POINTER, 4); spv_push(&g.types, t_pas); spv_push(&g.types, 0 /* UniformConstant */); spv_push(&g.types, t_as);
    uint32_t t_prq  = spv_id(&g); spv_op(&g.types, SPV_OP_TYPE_POINTER, 4); spv_push(&g.types, t_prq); spv_push(&g.types, 7 /* Function */); spv_push(&g.types, t_rq);
    uint32_t v_tlas = spv_id(&g); spv_op(&g.types, SPV_OP_VARIABLE, 4); spv_push(&g.types, t_pas); spv_push(&g.types, v_tlas); spv_push(&g.types, 0);
    spv_decorate(&g.decos, v_tlas, SPV_DEC_DESCRIPTOR_SET, true, 0); spv_decorate(&g.decos, v_tlas, SPV_DEC_BINDING, true, 0);
    uint32_t c_u0   = spv_id(&g); spv_op(&g.types, SPV_OP_CONSTANT, 4); spv_push(&g.types, t_u32); spv_push(&g.types, c_u0); spv_push(&g.types, 0);
    uint32_t c_ff   = spv_id(&g); spv_op(&g.types, SPV_OP_CONSTANT, 4); spv_push(&g.types, t_u32); spv_push(&g.types, c_ff); spv_push(&g.types, 0xFFu);
    uint32_t c_f0   = spv_id(&g); spv_op(&g.types, SPV_OP_CONSTANT, 4); spv_push(&g.types, t_f32); spv_push(&g.types, c_f0); spv_push(&g.types, 0);
    uint32_t c_f1   = spv_id(&g); spv_op(&g.types, SPV_OP_CONSTANT, 4); spv_push(&g.types, t_f32); spv_push(&g.types, c_f1); spv_push(&g.types, 0x3F800000u);
    uint32_t c_f1k  = spv_id(&g); spv_op(&g.types, SPV_OP_CONSTANT, 4); spv_push(&g.types, t_f32); spv_push(&g.types, c_f1k); spv_push(&g.types, 0x447A0000u);

    uint32_t fn_main = spv_id(&g);
    spv_op(&g.body, SPV_OP_FUNCTION, 5); spv_push(&g.body, t_void); spv_push(&g.body, fn_main); spv_push(&g.body, 0); spv_push(&g.body, t_fn);
    uint32_t l0 = spv_id(&g); spv_op(&g.body, SPV_OP_LABEL, 2); spv_push(&g.body, l0);
    uint32_t vrq = spv_id(&g); spv_op(&g.body, SPV_OP_VARIABLE, 4); spv_push(&g.body, t_prq); spv_push(&g.body, vrq); spv_push(&g.body, 7);
    uint32_t asv = spv_id(&g); spv_op(&g.body, SPV_OP_LOAD, 4); spv_push(&g.body, t_as); spv_push(&g.body, asv); spv_push(&g.body, v_tlas);
    uint32_t orig = spv_id(&g); spv_op(&g.body, SPV_OP_COMPOSITE_CONSTR, 6); spv_push(&g.body, t_fv3); spv_push(&g.body, orig); spv_push(&g.body, c_f0); spv_push(&g.body, c_f0); spv_push(&g.body, c_f0);
    uint32_t dir  = spv_id(&g); spv_op(&g.body, SPV_OP_COMPOSITE_CONSTR, 6); spv_push(&g.body, t_fv3); spv_push(&g.body, dir); spv_push(&g.body, c_f0); spv_push(&g.body, c_f0); spv_push(&g.body, c_f1);
    /* OpRayQueryInitializeKHR (4473) + OpRayQueryProceedKHR (4477) */
    spv_op(&g.body, 4473, 9); spv_push(&g.body, vrq); spv_push(&g.body, asv); spv_push(&g.body, c_u0); spv_push(&g.body, c_ff); spv_push(&g.body, orig); spv_push(&g.body, c_f0); spv_push(&g.body, dir); spv_push(&g.body, c_f1k);
    uint32_t hit = spv_id(&g); spv_op(&g.body, 4477, 4); spv_push(&g.body, t_bool); spv_push(&g.body, hit); spv_push(&g.body, vrq);
    spv_op(&g.body, SPV_OP_RETURN, 1); spv_op(&g.body, SPV_OP_FUNCTION_END, 1);

    SpvBuf out = {0};
    spv_push(&out, 0x07230203u); spv_push(&out, 0x00010400u /* SPIR-V 1.4 */); spv_push(&out, 0); spv_push(&out, g.next_id); spv_push(&out, 0);
    spv_op(&out, SPV_OP_CAPABILITY, 2); spv_push(&out, SPV_CAP_SHADER);
    spv_op(&out, SPV_OP_CAPABILITY, 2); spv_push(&out, 4472 /* RayQueryKHR */);
    spv_op(&out, SPV_OP_EXTENSION, 1 + spv_str_words("SPV_KHR_ray_query")); spv_push_str(&out, "SPV_KHR_ray_query");
    spv_op(&out, SPV_OP_MEMORY_MODEL, 3); spv_push(&out, 0); spv_push(&out, 1);
    spv_op(&out, SPV_OP_ENTRY_POINT, 3 + spv_str_words("main")); spv_push(&out, 5); spv_push(&out, fn_main); spv_push_str(&out, "main");
    spv_op(&out, SPV_OP_EXECUTION_MODE, 6); spv_push(&out, fn_main); spv_push(&out, 17); spv_push(&out, 8); spv_push(&out, 8); spv_push(&out, 1);
    for (size_t i = 0; i < g.decos.len; i++) spv_push(&out, g.decos.words[i]);
    for (size_t i = 0; i < g.types.len; i++) spv_push(&out, g.types.words[i]);
    for (size_t i = 0; i < g.body.len;  i++) spv_push(&out, g.body.words[i]);
    bool ok = !(g.decos.oom || g.types.oom || g.body.oom || out.oom);
    free(g.decos.words); free(g.types.words); free(g.body.words);
    if (ok) { *out_buf = (uint8_t *)out.words; *out_bytes = out.len * 4; }
    else { free(out.words); *out_buf = NULL; *out_bytes = 0; }
    return ok;
}

/* x86-64 AVX-512F 16-wide ZMM EVEX FMA microkernel (cross-target embedded machine code) */
bool lat_emit_avx512_contract_mem(uint8_t **out_buf, size_t *out_bytes) {
    /* Emits EVEX 512-bit ZMM kernel: vxorps zmm0,zmm0,zmm0; vbroadcastss zmm1,[rsi];
     * vmovups zmm2,[rdx]; vfmadd231ps zmm0,zmm1,zmm2; vmovups [rdi],zmm0; vzeroupper; ret */
    static const uint8_t code[] = {
        0x62, 0xF1, 0x7C, 0x48, 0x57, 0xC0,       /* vxorps zmm0, zmm0, zmm0 */
        0x62, 0xF2, 0x7D, 0x48, 0x18, 0x0E,       /* vbroadcastss zmm1, [rsi] */
        0x62, 0xF1, 0x7C, 0x48, 0x10, 0x12,       /* vmovups zmm2, [rdx] */
        0x62, 0xF2, 0x75, 0x48, 0xB8, 0xC2,       /* vfmadd231ps zmm0, zmm1, zmm2 */
        0x62, 0xF1, 0x7C, 0x48, 0x11, 0x07,       /* vmovups [rdi], zmm0 */
        0xC5, 0xF8, 0x77,                         /* vzeroupper */
        0x31, 0xC0,                               /* xor eax, eax */
        0xC3                                      /* ret */
    };
    uint8_t *p = (uint8_t *)malloc(sizeof(code));
    if (!p) return false;
    memcpy(p, code, sizeof(code));
    *out_buf = p; *out_bytes = sizeof(code);
    return true;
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

/* +-FLT_MAX for min/max, the identities of the reference interpreter and the CPU backends */
static const char *ptx_reduce_identity(LatReduceOp op) {
    if (op == LAT_RED_MIN) return "0f7F7FFFFF";
    if (op == LAT_RED_MAX) return "0fFF7FFFFF";
    return "0f00000000";
}

/* Butterfly reduction of %fred_<r> into lane 0 of each warp, descending offsets so that lane 0 is
 * complete even when the warp is partial. Expects %r6 = lane, %r9 = lanes present, %r10 = their
 * member mask; a value shuffled from an absent lane is undefined and must not be combined. */
static void ptx_emit_warp_reduce(FILE *f, const char *rop, int r) {
    for (int off = 16; off >= 1; off >>= 1) {
        fprintf(f, "    xor.b32 %%r11, %%r6, %d;\n", off);
        fprintf(f, "    setp.lt.u32 %%p4, %%r11, %%r9;\n");
        fprintf(f, "    shfl.sync.bfly.b32 %%ft0, %%fred_%d, %d, 31, %%r10;\n", r, off);
        fprintf(f, "    @%%p4 %s %%fred_%d, %%fred_%d, %%ft0;\n", rop, r, r);
    }
}

static bool lat_emit_ptx_fp(const LatLowered *low, FILE *f) {
    const LatModule *mod = low->mod;
    const LatKernel *k = &mod->kernels[low->kernel_idx];
    const LatPlan *pl = &mod->plans[low->plan_idx];

    if (gpu_has_spirv_only_ops(low, "ptx")) return false;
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
        /* v4 loads and stores trap unless 16-byte aligned; caller-owned device pointers need not be */
        fprintf(f, "    mov.u64 %%rd1, 0;\n");
        for (int b = 0; b < nbufs; b++) fprintf(f, "    or.b64 %%rd1, %%rd1, %%rd%d;\n", b + 2);
        fprintf(f, "    and.b64 %%rd1, %%rd1, 15;\n");
        fprintf(f, "    setp.ne.u64 %%p3, %%rd1, 0;\n");
        fprintf(f, "    @%%p3 bra L_TAIL;\n");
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
        /* this thread's (up to) 4 elements, one at a time: r4 = first, r6 = end */
        fprintf(f, "    shl.b32 %%r4, %%r4, 2;\n");
        fprintf(f, "    sub.u32 %%r6, %%r5, %%r4;\n");
        fprintf(f, "    min.u32 %%r6, %%r6, 4;\n");
        fprintf(f, "    add.u32 %%r6, %%r6, %%r4;\n");
        fprintf(f, "L_TAIL_LOOP:\n");
        fprintf(f, "    setp.ge.u32 %%p2, %%r4, %%r6;\n");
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
            fprintf(f, "    mov.f32 %%fred_%d, %s;\n", r, ptx_reduce_identity(red_ops[r]));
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
        /* A workgroup that is not a multiple of 32 ends in a partial warp: shfl.sync may only name
         * lanes that exist. lanes = min(ntid.x - warp * 32, 32); mask = (1 << lanes) - 1, where a
         * shift by 32 yields 0 and so gives all ones for a full warp. */
        fprintf(f, "    shl.b32 %%r9, %%r7, 5;\n");
        fprintf(f, "    sub.u32 %%r9, %%r3, %%r9;\n");
        fprintf(f, "    min.u32 %%r9, %%r9, 32;\n");
        fprintf(f, "    shl.b32 %%r10, 1, %%r9;\n");
        fprintf(f, "    sub.u32 %%r10, %%r10, 1;\n");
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
            const char *id_hex = ptx_reduce_identity(red_ops[r]);
            /* Stage 1: intra-warp butterfly reduction */
            ptx_emit_warp_reduce(f, rop, r);
            /* Stage 2: warp leaders write to shared memory, warp 0 reduces across warps */
            fprintf(f, "    @%%p1 st.shared.f32 [%%rd%d], %%fred_%d;\n", nbufs + 5, r);
            fprintf(f, "    bar.sync 0;\n");
            fprintf(f, "    @!%%p2 bra L_RED_DONE_%d;\n", r);
            fprintf(f, "    setp.lt.u32 %%p0, %%r6, %%r8;\n");
            fprintf(f, "    mov.f32 %%fred_%d, %s;\n", r, id_hex);
            fprintf(f, "    @%%p0 ld.shared.f32 %%fred_%d, [%%rd%d];\n", r, nbufs + 6);
            ptx_emit_warp_reduce(f, rop, r);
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
    if (!lat_close_output(f, out_path)) ok = false;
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

/* Shared helper: emit a 128x128 Tensor Core GEMM entry point using:
 *   - 256 threads (8 warps: 4x2, each warp 32x64 = 2x8 m16n8 tiles = 64 f32 accumulators)
 *   - 2-stage cp.async.cg.shared.global double-buffering (32 KB SMEM total)
 *   - Bank-conflict-free 64B-row XOR swizzle: chunk ^ ((row >> 1) & 3)
 *   - ldmatrix.sync.aligned.m8n8.x4.shared.b16 for both A and B (zero address math in K-loop)
 *   - Full partial-tile bounds handling for arbitrary M, N, K
 * When is_ex != 0 (BF16 only), accepts 7th param p_flags:
 *   bit 0 (1): transA     (A is [K, M] row-major instead of [M, K])
 *   bit 1 (2): not_transB (B is [K, N] row-major instead of [N, K])
 *   bit 2 (4): bf16_out   (C is BF16 [M, N] instead of FP32)
 *   bit 3 (8): accum_c    (C += A @ B; with bf16_out the sum is taken in f32, then rounded) */
static void emit_ptx_gemm_ldmatrix_mma(FILE *f, const char *mma_op, bool trans_a, bool trans_b) {
    for (int ks = 0; ks < 2; ks++) {
        if (!trans_a) {
            const char *a_off = (ks == 0) ? "%r30" : "%r31";
            fprintf(f,
                "    cvt.u64.u32 %%rd12, %s; add.u64 %%rd12, %%rd10, %%rd12;\n"
                "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%a0, %%a1, %%a2, %%a3}, [%%rd12];\n"
                "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%a4, %%a5, %%a6, %%a7}, [%%rd12 + 1024];\n",
                a_off
            );
        } else {
            int k_off = ks * 4096;
            fprintf(f,
                "    cvt.u64.u32 %%rd12, %%r30; add.u64 %%rd12, %%rd10, %%rd12;\n"
                "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%%a0, %%a1, %%a2, %%a3}, [%%rd12 + %d];\n"
                "    cvt.u64.u32 %%rd12, %%r31; add.u64 %%rd12, %%rd10, %%rd12;\n"
                "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%%a4, %%a5, %%a6, %%a7}, [%%rd12 + %d];\n",
                k_off, k_off
            );
        }
        if (!trans_b) {
            const char *b_off = (ks == 0) ? "%r32" : "%r33";
            fprintf(f,
                "    cvt.u64.u32 %%rd13, %s; add.u64 %%rd13, %%rd11, %%rd13;\n"
                "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%b0, %%b1, %%b2, %%b3}, [%%rd13];\n"
                "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%b4, %%b5, %%b6, %%b7}, [%%rd13 + 1024];\n"
                "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%b8, %%b9, %%b10, %%b11}, [%%rd13 + 2048];\n"
                "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%b12, %%b13, %%b14, %%b15}, [%%rd13 + 3072];\n",
                b_off
            );
        } else {
            int k_off = ks * 4096;
            fprintf(f,
                "    cvt.u64.u32 %%rd13, %%r32; add.u64 %%rd13, %%rd11, %%rd13;\n"
                "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%%b0, %%b1, %%b2, %%b3}, [%%rd13 + %d];\n"
                "    cvt.u64.u32 %%rd13, %%r33; add.u64 %%rd13, %%rd11, %%rd13;\n"
                "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%%b4, %%b5, %%b6, %%b7}, [%%rd13 + %d];\n"
                "    cvt.u64.u32 %%rd13, %%r44; add.u64 %%rd13, %%rd11, %%rd13;\n"
                "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%%b8, %%b9, %%b10, %%b11}, [%%rd13 + %d];\n"
                "    cvt.u64.u32 %%rd13, %%r45; add.u64 %%rd13, %%rd11, %%rd13;\n"
                "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%%b12, %%b13, %%b14, %%b15}, [%%rd13 + %d];\n",
                k_off, k_off, k_off, k_off
            );
        }
        for (int tm = 0; tm < 2; tm++) {
            for (int tn = 0; tn < 8; tn++) {
                int d = (tm * 8 + tn) * 4;
                fprintf(f,
                    "    %s {%%d%d, %%d%d, %%d%d, %%d%d}, {%%a%d, %%a%d, %%a%d, %%a%d}, "
                    "{%%b%d, %%b%d}, {%%d%d, %%d%d, %%d%d, %%d%d};\n",
                    mma_op, d, d+1, d+2, d+3, tm*4, tm*4+1, tm*4+2, tm*4+3, tn*2, tn*2+1, d, d+1, d+2, d+3
                );
            }
        }
    }
}

/* Store accumulator %d<d> as bf16 at [%rd5 + byte_off] if both bounds predicates hold, first adding
 * the old value when accumulating (%p11). bf16 widens to f32 exactly by shifting into the high half. */
static void ptx_emit_gemm_store_bf16(FILE *f, const char *row_ok, const char *col_ok, int byte_off, int d) {
    fprintf(f,
        "    and.pred %%p5, %s, %s; and.pred %%p6, %%p5, %%p11;\n"
        "    @%%p6 ld.global.u16 %%h0, [%%rd5 + %d]; @%%p6 cvt.u32.u16 %%r36, %%h0;\n"
        "    @%%p6 shl.b32 %%r36, %%r36, 16; @%%p6 mov.b32 %%ft0, %%r36; @%%p6 add.f32 %%d%d, %%d%d, %%ft0;\n"
        "    cvt.rn.bf16.f32 %%h0, %%d%d; @%%p5 st.global.b16 [%%rd5 + %d], %%h0;\n",
        row_ok, col_ok, byte_off, d, d, d, byte_off);
}

/* Multiply the 4 accumulators %d<d>..%d<d+3> of tile `id` by the FP8 dequantisation scales: the
 * per-row sA[row] * per-column sB[col] (rows %r16/%r17, cols %r18/%r19, bounds %p1-%p4), or the
 * scalar %fs4 = sA[0] * sB[0] when scalar_scale (%p12) is set. `tag` keeps the labels of the f32
 * and bf16 epilogues apart. */
static void ptx_emit_fp8_tile_scale(FILE *f, const char *pfx, const char *tag, int id, int d) {
    fprintf(f,
        "    @%%p12 bra L_%s_SC%s_SCAL_%d;\n"
        "    mov.f32 %%fs0, 0f00000000; mov.f32 %%fs1, 0f00000000;\n"
        "    mov.f32 %%fs2, 0f00000000; mov.f32 %%fs3, 0f00000000;\n"
        "    mul.wide.u32 %%rd5, %%r16, 4; add.u64 %%rd5, %%rd_sa, %%rd5; @%%p1 ld.global.nc.f32 %%fs0, [%%rd5];\n"
        "    mul.wide.u32 %%rd5, %%r17, 4; add.u64 %%rd5, %%rd_sa, %%rd5; @%%p2 ld.global.nc.f32 %%fs1, [%%rd5];\n"
        "    mul.wide.u32 %%rd5, %%r18, 4; add.u64 %%rd5, %%rd_sb, %%rd5; @%%p3 ld.global.nc.f32 %%fs2, [%%rd5];\n"
        "    mul.wide.u32 %%rd5, %%r19, 4; add.u64 %%rd5, %%rd_sb, %%rd5; @%%p4 ld.global.nc.f32 %%fs3, [%%rd5];\n"
        "    mul.f32 %%fs5, %%fs0, %%fs2; mul.f32 %%d%d, %%d%d, %%fs5;\n"
        "    mul.f32 %%fs5, %%fs0, %%fs3; mul.f32 %%d%d, %%d%d, %%fs5;\n"
        "    mul.f32 %%fs5, %%fs1, %%fs2; mul.f32 %%d%d, %%d%d, %%fs5;\n"
        "    mul.f32 %%fs5, %%fs1, %%fs3; mul.f32 %%d%d, %%d%d, %%fs5;\n"
        "    bra L_%s_SC%s_DONE_%d;\n"
        "L_%s_SC%s_SCAL_%d:\n"
        "    mul.f32 %%d%d, %%d%d, %%fs4; mul.f32 %%d%d, %%d%d, %%fs4;\n"
        "    mul.f32 %%d%d, %%d%d, %%fs4; mul.f32 %%d%d, %%d%d, %%fs4;\n"
        "L_%s_SC%s_DONE_%d:\n",
        pfx, tag, id, d, d, d+1, d+1, d+2, d+2, d+3, d+3, pfx, tag, id,
        pfx, tag, id, d, d, d+1, d+1, d+2, d+2, d+3, d+3, pfx, tag, id);
}

static void emit_ptx_gemm_128x128_entry(FILE *f, const char *entry_name, bool is_fp8, bool is_ex,
                                        bool trans_a, bool trans_b) {
    const int bk = is_fp8 ? 64 : 32;
    const int elems_per_chunk = is_fp8 ? 16 : 8;
    const int elem_shift = is_fp8 ? 0 : 1;
    const char *mma_op = is_fp8
        ? "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32"
        : "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32";
    char pfx[16];
    snprintf(pfx, sizeof(pfx), "%s%d%d", is_fp8 ? "F8" : (is_ex ? "BX" : "B16"), (int)trans_a, (int)trans_b);

    fprintf(f,
        ".visible .entry %s(\n"
        "    .param .u64 p_C,\n"
        "    .param .u64 p_A,\n"
        "    .param .u64 p_B,\n"
        "    .param .u32 p_M,\n"
        "    .param .u32 p_N,\n"
        "    .param .u32 p_K%s\n"
        ")\n.maxntid 256, 1, 1\n{\n"
        "    .shared .align 16 .b8 smem_A[24576];\n" /* 3 stages * 8192 B */
        "    .shared .align 16 .b8 smem_B[24576];\n" /* 3 stages * 8192 B */
        "    .reg .pred %%p<15>;\n"
        "    .reg .b32  %%r<53>;\n"
        "    .reg .b32  %%f8t<24>;\n"
        "    .reg .b16  %%h<4>;\n"
        "    .reg .b32  %%a<8>;\n"
        "    .reg .b32  %%b<16>;\n"
        "    .reg .b64  %%rd<22>;\n"
        "    .reg .f32  %%d<64>;\n"
        "    .reg .f32  %%ft<2>;\n"
        "    .reg .f32  %%fs<6>;\n"
        "    .reg .b64  %%rd_sa, %%rd_sb;\n\n"
        "    ld.param.u64 %%rd0, [p_C];\n"
        "    ld.param.u64 %%rd1, [p_A];\n"
        "    ld.param.u64 %%rd2, [p_B];\n"
        "    ld.param.u32 %%r0,  [p_M];\n"
        "    ld.param.u32 %%r1,  [p_N];\n"
        "    ld.param.u32 %%r2,  [p_K];\n",
        entry_name,
        (is_fp8 && is_ex)
            ? ",\n    .param .u64 p_sA,\n    .param .u64 p_sB,\n    .param .u32 p_flags"
            : (is_ex ? ",\n    .param .u32 p_flags" : "")
    );
    if (is_ex) {
        fprintf(f,
            "    ld.param.u32 %%r28, [p_flags];\n"
            "    and.b32 %%r36, %%r28, 4; setp.ne.u32 %%p10, %%r36, 0;\n" /* bf16_out */
            "    and.b32 %%r36, %%r28, 8; setp.ne.u32 %%p11, %%r36, 0;\n" /* accum_c */
        );
        if (is_fp8) {
            fprintf(f,
                "    ld.param.u64 %%rd_sa, [p_sA];\n"
                "    ld.param.u64 %%rd_sb, [p_sB];\n"
                "    and.b32 %%r36, %%r28, 16; setp.ne.u32 %%p12, %%r36, 0;\n" /* scalar_scale */
                "    and.b32 %%r36, %%r28, 32; setp.eq.u32 %%p0, %%r36, 0; @%%p0 bra L_%s_NOBATCH;\n"
                "    mov.u32 %%r36, %%ctaid.z; setp.eq.u32 %%p0, %%r36, 0; @%%p0 bra L_%s_NOBATCH;\n"
                "    cvt.u64.u32 %%rd5, %%r36;\n"
                "    mul.wide.u32 %%rd6, %%r0, %%r2; mul.lo.u64 %%rd6, %%rd6, %%rd5; add.u64 %%rd1, %%rd1, %%rd6;\n"
                "    mul.wide.u32 %%rd6, %%r1, %%r2; mul.lo.u64 %%rd6, %%rd6, %%rd5; add.u64 %%rd2, %%rd2, %%rd6;\n"
                "    mul.wide.u32 %%rd6, %%r0, %%r1; selp.u32 %%r37, 1, 2, %%p10; shl.b64 %%rd6, %%rd6, %%r37; mul.lo.u64 %%rd6, %%rd6, %%rd5; add.u64 %%rd0, %%rd0, %%rd6;\n"
                /* Each batch has its own scales: one scalar pair (flag 16) at sA[b], sB[b], or
                 * per-row sA[b*M + m] and per-column sB[b*N + n] */
                "    shl.b64 %%rd6, %%rd5, 2;\n"
                "    @%%p12 add.u64 %%rd_sa, %%rd_sa, %%rd6;\n"
                "    @%%p12 add.u64 %%rd_sb, %%rd_sb, %%rd6;\n"
                "    @!%%p12 mul.wide.u32 %%rd6, %%r0, 4; @!%%p12 mul.lo.u64 %%rd6, %%rd6, %%rd5; @!%%p12 add.u64 %%rd_sa, %%rd_sa, %%rd6;\n"
                "    @!%%p12 mul.wide.u32 %%rd6, %%r1, 4; @!%%p12 mul.lo.u64 %%rd6, %%rd6, %%rd5; @!%%p12 add.u64 %%rd_sb, %%rd_sb, %%rd6;\n"
                "L_%s_NOBATCH:\n",
                pfx, pfx, pfx
            );
        } else {
            fprintf(f,
                "    mov.u32 %%r36, %%ctaid.z; setp.eq.u32 %%p0, %%r36, 0; @%%p0 bra L_%s_NOBATCH;\n"
                "    cvt.u64.u32 %%rd5, %%r36;\n"
                "    mul.wide.u32 %%rd6, %%r0, %%r2; shl.b64 %%rd6, %%rd6, 1; mul.lo.u64 %%rd6, %%rd6, %%rd5; add.u64 %%rd1, %%rd1, %%rd6;\n"
                "    mul.wide.u32 %%rd6, %%r1, %%r2; shl.b64 %%rd6, %%rd6, 1; mul.lo.u64 %%rd6, %%rd6, %%rd5; add.u64 %%rd2, %%rd2, %%rd6;\n"
                "    mul.wide.u32 %%rd6, %%r0, %%r1; selp.u32 %%r37, 1, 2, %%p10; shl.b64 %%rd6, %%rd6, %%r37; mul.lo.u64 %%rd6, %%rd6, %%rd5; add.u64 %%rd0, %%rd0, %%rd6;\n"
                "L_%s_NOBATCH:\n",
                pfx, pfx
            );
        }
    }

    fprintf(f,
        "    mov.u32 %%r3, %%tid.x;\n"
        /* CTA L2 swizzle (group_m = 8) when gridDim.y >= 8 */
        "    mov.u32 %%r4, %%ctaid.y; mov.u32 %%r5, %%ctaid.x;\n"
        "    mov.u32 %%r36, %%nctaid.y; mov.u32 %%r37, %%nctaid.x;\n"
        "    setp.ge.u32 %%p0, %%r36, 8; @!%%p0 bra L_%s_NOSWZ;\n"
        "    mul.lo.u32 %%r38, %%r4, %%r37; add.u32 %%r38, %%r38, %%r5;\n"
        "    shl.b32 %%r39, %%r37, 3;\n"
        "    div.u32 %%r40, %%r38, %%r39;\n"
        "    mul.lo.u32 %%r41, %%r40, 8;\n"
        "    sub.u32 %%r42, %%r36, %%r41; min.u32 %%r42, %%r42, 8;\n"
        "    rem.u32 %%r43, %%r38, %%r39;\n"
        "    rem.u32 %%r4,  %%r43, %%r42; add.u32 %%r4, %%r4, %%r41;\n"
        "    div.u32 %%r5,  %%r43, %%r42;\n"
        "L_%s_NOSWZ:\n"
        "    shl.b32 %%r4, %%r4, 7;\n"       /* block_m */
        "    shl.b32 %%r5, %%r5, 7;\n"       /* block_n */
        "    shr.u32 %%r6, %%r3, 5;\n"       /* warp 0..7 */
        "    and.b32 %%r7, %%r3, 31;\n"      /* lane 0..31 */
        "    shr.u32 %%r8, %%r6, 1; shl.b32 %%r8, %%r8, 5;\n"  /* warp_m */
        "    and.b32 %%r9, %%r6, 1; shl.b32 %%r9, %%r9, 6;\n"  /* warp_n */
        "    shr.u32 %%r10, %%r7, 2;\n"      /* gid */
        "    and.b32 %%r11, %%r7, 3;\n"      /* tid4 */
        "    shl.b32 %%r12, %%r11, 1;\n"     /* c_off */
        "    shr.u32 %%r13, %%r3, 2;\n"      /* load_row0 (0..63) for non-trans */
        "    and.b32 %%r14, %%r3, 3;\n"      /* load_chunk (0..3) for non-trans */
        "    shl.b32 %%r27, %%r14, %d;\n"    /* load_k_elem */
        "    shr.u32 %%r24, %%r3, 4;\n"      /* t_krow0 (0..15) for trans */
        "    and.b32 %%r25, %%r3, 15;\n"     /* t_chunk (0..15) for trans */
        "    shl.b32 %%r46, %%r25, 3;\n"     /* t_mn_elem = t_chunk * 8 */
        "    mov.u32 %%r35, 0;\n"
        "    and.b32 %%r36, %%r2, %d; setp.eq.u32 %%p7, %%r36, 0;\n" /* k_aligned */
        /* Non-trans SMEM load offset (%r29): (load_row0<<6) + ((load_chunk ^ ((load_row0>>1)&3))<<4) */
        "    shr.u32 %%r29, %%r13, 1; and.b32 %%r29, %%r29, 3; xor.b32 %%r29, %%r29, %%r14;\n"
        "    shl.b32 %%r29, %%r29, 4; shl.b32 %%r36, %%r13, 6; add.u32 %%r29, %%r29, %%r36;\n"
        /* Trans SMEM load offset (%r26): (t_krow0<<8) + ((t_chunk ^ (t_krow0&7))<<4) */
        "    and.b32 %%r26, %%r24, 7; xor.b32 %%r26, %%r26, %%r25;\n"
        "    shl.b32 %%r26, %%r26, 4; shl.b32 %%r36, %%r24, 8; add.u32 %%r26, %%r26, %%r36;\n"
        "    mov.u64 %%rd3, smem_A;\n"
        "    mov.u64 %%rd4, smem_B;\n"
        /* cp.async.cg needs 16-byte aligned sources: A (%p8) or B (%p9) pointers that are not
         * take the element-wise loads */
        "    and.b64 %%rd5, %%rd1, 15; setp.eq.u64 %%p8, %%rd5, 0;\n"
        "    and.b64 %%rd5, %%rd2, 15; setp.eq.u64 %%p9, %%rd5, 0;\n",
        pfx, pfx, is_fp8 ? 4 : 3, elems_per_chunk - 1
    );

    /* Precompute ldmatrix offsets for A (FP8 transposed operands are transposed in SMEM by prmt.b32) */
    if (!trans_a || is_fp8) {
        fprintf(f,
            "    and.b32 %%r36, %%r7, 15; shr.u32 %%r37, %%r7, 4;\n"
            "    shr.u32 %%r38, %%r36, 1; and.b32 %%r38, %%r38, 3; xor.b32 %%r38, %%r38, %%r37;\n"
            "    add.u32 %%r39, %%r8, %%r36; shl.b32 %%r39, %%r39, 6;\n"
            "    shl.b32 %%r30, %%r38, 4; add.u32 %%r30, %%r30, %%r39;\n"
            "    xor.b32 %%r38, %%r38, 2; shl.b32 %%r31, %%r38, 4; add.u32 %%r31, %%r31, %%r39;\n"
        );
    } else {
        fprintf(f,
            "    and.b32 %%r36, %%r7, 7; shr.u32 %%r37, %%r7, 1; and.b32 %%r37, %%r37, 8; or.b32 %%r36, %%r36, %%r37;\n" /* k_in_sub */
            "    shr.u32 %%r37, %%r7, 3; and.b32 %%r37, %%r37, 1;\n"
            "    shr.u32 %%r38, %%r8, 3; add.u32 %%r38, %%r38, %%r37;\n" /* m_chunk tm=0 */
            "    and.b32 %%r39, %%r36, 7; xor.b32 %%r40, %%r38, %%r39;\n"
            "    shl.b32 %%r41, %%r36, 8;\n"
            "    shl.b32 %%r30, %%r40, 4; add.u32 %%r30, %%r30, %%r41;\n"
            "    add.u32 %%r38, %%r38, 2; xor.b32 %%r40, %%r38, %%r39;\n"
            "    shl.b32 %%r31, %%r40, 4; add.u32 %%r31, %%r31, %%r41;\n"
        );
    }

    /* Precompute ldmatrix offsets for B */
    if (!trans_b || is_fp8) {
        fprintf(f,
            "    and.b32 %%r36, %%r7, 7; shr.u32 %%r37, %%r7, 1; and.b32 %%r37, %%r37, 8; or.b32 %%r36, %%r36, %%r37;\n"
            "    shr.u32 %%r37, %%r7, 3; and.b32 %%r37, %%r37, 1;\n"
            "    shr.u32 %%r38, %%r36, 1; and.b32 %%r38, %%r38, 3; xor.b32 %%r38, %%r38, %%r37;\n"
            "    add.u32 %%r39, %%r9, %%r36; shl.b32 %%r39, %%r39, 6;\n"
            "    shl.b32 %%r32, %%r38, 4; add.u32 %%r32, %%r32, %%r39;\n"
            "    xor.b32 %%r38, %%r38, 2; shl.b32 %%r33, %%r38, 4; add.u32 %%r33, %%r33, %%r39;\n"
        );
    } else {
        fprintf(f,
            "    and.b32 %%r36, %%r7, 15; shr.u32 %%r37, %%r7, 4;\n" /* k_in_sub, n_chunk_in_sub */
            "    shr.u32 %%r38, %%r9, 3; add.u32 %%r38, %%r38, %%r37;\n"
            "    and.b32 %%r39, %%r36, 7; shl.b32 %%r41, %%r36, 8;\n"
            "    xor.b32 %%r40, %%r38, %%r39; shl.b32 %%r32, %%r40, 4; add.u32 %%r32, %%r32, %%r41;\n"
            "    add.u32 %%r38, %%r38, 2; xor.b32 %%r40, %%r38, %%r39; shl.b32 %%r33, %%r40, 4; add.u32 %%r33, %%r33, %%r41;\n"
            "    add.u32 %%r38, %%r38, 2; xor.b32 %%r40, %%r38, %%r39; shl.b32 %%r44, %%r40, 4; add.u32 %%r44, %%r44, %%r41;\n"
            "    add.u32 %%r38, %%r38, 2; xor.b32 %%r40, %%r38, %%r39; shl.b32 %%r45, %%r40, 4; add.u32 %%r45, %%r45, %%r41;\n"
        );
    }

    /* For FP8 transposed operands: precompute 4x4 prmt.b32 SMEM offsets into %r44..%r47 and %r24=k0, %r25=mn0 */
    if (is_fp8 && (trans_a || trans_b)) {
        fprintf(f,
            "    shl.b32 %%r24, %%r6, 2;\n"     /* k0 = warp * 4 (0,4..28) */
            "    shl.b32 %%r25, %%r7, 2;\n"     /* mn0 = lane * 4 (0,4..124) */
            "    shr.u32 %%r36, %%r24, 4;\n"    /* chunk0 (0 or 1) */
            "    and.b32 %%r37, %%r24, 15;\n"   /* sub_byte (0,4,8,12) */
            "    shr.u32 %%r38, %%r25, 1; and.b32 %%r38, %%r38, 3; xor.b32 %%r38, %%r38, %%r36;\n" /* swz0 */
            "    shl.b32 %%r39, %%r25, 6;\n"    /* mn0 * 64 */
            "    shl.b32 %%r40, %%r38, 4; add.u32 %%r44, %%r39, %%r40; add.u32 %%r44, %%r44, %%r37;\n" /* h0_j0 */
            "    xor.b32 %%r41, %%r38, 1; shl.b32 %%r41, %%r41, 4; add.u32 %%r45, %%r39, 128; add.u32 %%r45, %%r45, %%r41; add.u32 %%r45, %%r45, %%r37;\n" /* h0_j2 */
            "    xor.b32 %%r40, %%r38, 2; shl.b32 %%r40, %%r40, 4; add.u32 %%r46, %%r39, %%r40; add.u32 %%r46, %%r46, %%r37;\n" /* h1_j0 */
            "    xor.b32 %%r41, %%r38, 3; shl.b32 %%r41, %%r41, 4; add.u32 %%r47, %%r39, 128; add.u32 %%r47, %%r47, %%r41; add.u32 %%r47, %%r47, %%r37;\n" /* h1_j2 */
        );
    }

    for (int i = 0; i < 64; i++) fprintf(f, "    mov.f32 %%d%d, 0f00000000;\n", i);

    fprintf(f,
        "    setp.eq.u32 %%p0, %%r2, 0;\n"
        "    @%%p0 bra L_%s_EPI;\n",
        pfx
    );

    /* Fast path for ALL modes (including BF16 trans_a/trans_b via ldmatrix.trans,
     * and FP8 trans_a/trans_b via coalesced 4x4 ld.global.u32 + prmt.b32 in-SMEM transpose!): */
    if (!is_fp8 || (!trans_a && !trans_b)) {
        fprintf(f,
            "    add.u32 %%r36, %%r4, 128; setp.le.u32 %%p0, %%r36, %%r0;\n"
            "    add.u32 %%r36, %%r5, 128; setp.le.u32 %%p1, %%r36, %%r1; and.pred %%p0, %%p0, %%p1;\n"
            "    and.b32 %%r36, %%r2, %d;  setp.eq.u32 %%p1, %%r36, 0;    and.pred %%p0, %%p0, %%p1;\n"
            "    and.pred %%p0, %%p0, %%p8; and.pred %%p0, %%p0, %%p9;\n",
            bk - 1
        );
        if (trans_a) fprintf(f, "    and.b32 %%r36, %%r0, 7; setp.eq.u32 %%p1, %%r36, 0; and.pred %%p0, %%p0, %%p1;\n");
        if (trans_b) fprintf(f, "    and.b32 %%r36, %%r1, 7; setp.eq.u32 %%p1, %%r36, 0; and.pred %%p0, %%p0, %%p1;\n");
        fprintf(f, "    @!%%p0 bra L_%s_GEN;\n", pfx);

        /* Split-K support (gridDim.z > 1 on aligned FP8 ex0 accum_c): partition K into [k_start=%r51, k_end=%r52).
         * For BF16 (!is_fp8), gridDim.z > 1 is Batched 3D (already offset above), NOT Split-K! */
        if (is_fp8) {
            fprintf(f,
                "    mov.u32 %%r49, %%ctaid.z; mov.u32 %%r50, %%nctaid.z; setp.gt.u32 %%p13, %%r50, 1;\n"
                "    and.b32 %%r36, %%r28, 32; setp.eq.u32 %%p0, %%r36, 0; and.pred %%p13, %%p13, %%p0;\n"
                "    mov.u32 %%r51, 0; mov.u32 %%r52, %%r2;\n"
                "    @%%p13 div.u32 %%r36, %%r2, %%r50; @%%p13 mul.lo.u32 %%r51, %%r49, %%r36; @%%p13 add.u32 %%r52, %%r51, %%r36;\n"
            );
        } else {
            fprintf(f, "    mov.u32 %%r51, 0; mov.u32 %%r52, %%r2;\n");
        }
        /* Hoist global pointers gA0 (%rd14), gA1 (%rd15), gB0 (%rd16), gB1 (%rd17) and K-strides (%rd20, %rd21) */
        if (!trans_a) {
            fprintf(f,
                "    add.u32 %%r18, %%r4, %%r13; mul.wide.u32 %%rd14, %%r18, %%r2; cvt.u64.u32 %%rd7, %%r27;\n"
                "    add.u64 %%rd14, %%rd14, %%rd7; %s add.u64 %%rd14, %%rd1, %%rd14;\n"
                "    mul.wide.u32 %%rd18, %%r2, %d; add.u64 %%rd15, %%rd14, %%rd18;\n"
                "    mov.u64 %%rd20, 64;\n"
                "    cvt.u64.u32 %%rd18, %%r29; add.u64 %%rd18, %%rd3, %%rd18;\n",
                elem_shift ? "shl.b64 %rd14, %rd14, 1;" : "", is_fp8 ? 64 : 128
            );
        } else {
            fprintf(f,
                "    mul.wide.u32 %%rd14, %%r24, %%r0; add.u32 %%r18, %%r4, %%r46; cvt.u64.u32 %%rd7, %%r18;\n"
                "    add.u64 %%rd14, %%rd14, %%rd7; shl.b64 %%rd14, %%rd14, 1; add.u64 %%rd14, %%rd1, %%rd14;\n"
                "    mul.wide.u32 %%rd20, %%r0, 32; add.u64 %%rd15, %%rd14, %%rd20;\n"
                "    shl.b64 %%rd20, %%rd20, 1;\n"
                "    cvt.u64.u32 %%rd18, %%r26; add.u64 %%rd18, %%rd3, %%rd18;\n"
            );
        }
        if (!trans_b) {
            fprintf(f,
                "    add.u32 %%r18, %%r5, %%r13; mul.wide.u32 %%rd16, %%r18, %%r2; cvt.u64.u32 %%rd7, %%r27;\n"
                "    add.u64 %%rd16, %%rd16, %%rd7; %s add.u64 %%rd16, %%rd2, %%rd16;\n"
                "    mul.wide.u32 %%rd19, %%r2, %d; add.u64 %%rd17, %%rd16, %%rd19;\n"
                "    mov.u64 %%rd21, 64;\n"
                "    cvt.u64.u32 %%rd19, %%r29; add.u64 %%rd19, %%rd4, %%rd19;\n",
                elem_shift ? "shl.b64 %rd16, %rd16, 1;" : "", is_fp8 ? 64 : 128
            );
        } else {
            fprintf(f,
                "    mul.wide.u32 %%rd16, %%r24, %%r1; add.u32 %%r18, %%r5, %%r46; cvt.u64.u32 %%rd7, %%r18;\n"
                "    add.u64 %%rd16, %%rd16, %%rd7; shl.b64 %%rd16, %%rd16, 1; add.u64 %%rd16, %%rd2, %%rd16;\n"
                "    mul.wide.u32 %%rd21, %%r1, 32; add.u64 %%rd17, %%rd16, %%rd21;\n"
                "    shl.b64 %%rd21, %%rd21, 1;\n"
                "    cvt.u64.u32 %%rd19, %%r26; add.u64 %%rd19, %%rd4, %%rd19;\n"
            );
        }

        if (is_fp8 && !trans_a && !trans_b) {
            fprintf(f,
                "    @%%p13 cvt.u64.u32 %%rd7, %%r51;\n"
                "    @%%p13 add.u64 %%rd14, %%rd14, %%rd7; @%%p13 add.u64 %%rd15, %%rd15, %%rd7;\n"
                "    @%%p13 add.u64 %%rd16, %%rd16, %%rd7; @%%p13 add.u64 %%rd17, %%rd17, %%rd7;\n"
            );
        }
        fprintf(f,
            "    cp.async.cg.shared.global [%%rd18],        [%%rd14], 16;\n"
            "    cp.async.cg.shared.global [%%rd18 + 4096], [%%rd15], 16;\n"
            "    cp.async.cg.shared.global [%%rd19],        [%%rd16], 16;\n"
            "    cp.async.cg.shared.global [%%rd19 + 4096], [%%rd17], 16;\n"
            "    cp.async.commit_group;\n"
            "    add.u32 %%r36, %%r51, %d; setp.lt.u32 %%p6, %%r36, %%r52;\n"
            "    @!%%p6 bra L_%s_FPRO_DONE;\n"
            "    add.u64 %%rd14, %%rd14, %%rd20; add.u64 %%rd15, %%rd15, %%rd20;\n"
            "    add.u64 %%rd16, %%rd16, %%rd21; add.u64 %%rd17, %%rd17, %%rd21;\n"
            "    cp.async.cg.shared.global [%%rd18 + 8192],  [%%rd14], 16;\n"
            "    cp.async.cg.shared.global [%%rd18 + 12288], [%%rd15], 16;\n"
            "    cp.async.cg.shared.global [%%rd19 + 8192],  [%%rd16], 16;\n"
            "    cp.async.cg.shared.global [%%rd19 + 12288], [%%rd17], 16;\n"
            "    cp.async.commit_group;\n"
            "L_%s_FPRO_DONE:\n"
            "    mov.u32 %%r15, %%r51; mov.u32 %%r34, 0; mov.u32 %%r48, 2;\n"
            "L_%s_FLOOP:\n"
            "    add.u32 %%r16, %%r15, %d; setp.lt.u32 %%p6, %%r16, %%r52;\n"
            "    @!%%p6 bra L_%s_FWAIT_TAIL;\n"
            "    add.u64 %%rd14, %%rd14, %%rd20; add.u64 %%rd15, %%rd15, %%rd20;\n"
            "    add.u64 %%rd16, %%rd16, %%rd21; add.u64 %%rd17, %%rd17, %%rd21;\n"
            "    shl.b32 %%r17, %%r48, 13; cvt.u64.u32 %%rd8, %%r17;\n"
            "    add.u64 %%rd5, %%rd18, %%rd8; add.u64 %%rd6, %%rd19, %%rd8;\n"
            "    cp.async.cg.shared.global [%%rd5],        [%%rd14], 16;\n"
            "    cp.async.cg.shared.global [%%rd5 + 4096], [%%rd15], 16;\n"
            "    cp.async.cg.shared.global [%%rd6],        [%%rd16], 16;\n"
            "    cp.async.cg.shared.global [%%rd6 + 4096], [%%rd17], 16;\n"
            "    cp.async.commit_group;\n"
            "    add.u32 %%r48, %%r48, 1; setp.eq.u32 %%p7, %%r48, 3; selp.u32 %%r48, 0, %%r48, %%p7;\n"
            "    cp.async.wait_group 2;\n"
            "    bra L_%s_FCOMP;\n"
            "L_%s_FWAIT_TAIL:\n"
            "    add.u32 %%r16, %%r15, %d; setp.lt.u32 %%p6, %%r16, %%r52;\n"
            "    @!%%p6 bra L_%s_FWAIT0;\n"
            "    cp.async.wait_group 1;\n"
            "    bra L_%s_FCOMP;\n"
            "L_%s_FWAIT0:\n"
            "    cp.async.wait_group 0;\n"
            "L_%s_FCOMP:\n"
            "    bar.sync 0;\n"
            "    shl.b32 %%r17, %%r34, 13; cvt.u64.u32 %%rd9, %%r17;\n"
            "    add.u64 %%rd10, %%rd3, %%rd9; add.u64 %%rd11, %%rd4, %%rd9;\n",
            bk, pfx, pfx, pfx, bk * 2, pfx, pfx, pfx, bk, pfx, pfx, pfx, pfx
        );
        emit_ptx_gemm_ldmatrix_mma(f, mma_op, trans_a && !is_fp8, trans_b && !is_fp8);
        fprintf(f,
            "    bar.sync 0;\n"
            "    add.u32 %%r34, %%r34, 1; setp.eq.u32 %%p7, %%r34, 3; selp.u32 %%r34, 0, %%r34, %%p7;\n"
            "    add.u32 %%r15, %%r15, %d;\n"
            "    setp.lt.u32 %%p0, %%r15, %%r52;\n"
            "    @%%p0 bra L_%s_FLOOP;\n"
            "    bra L_%s_EPI;\n"
            "L_%s_GEN:\n",
            bk, pfx, pfx, pfx
        );
    } else if (is_fp8 && trans_a && trans_b) {
        /* Ultra-fast register-pipelined 1-bar.sync path for FP8 transA + not_transB (dW GEMM, flags=27):
         * Overlaps all 16 coalesced ld.global.nc.u32 loads directly with 32 mma.sync.m16n8k32! */
        fprintf(f,
            "    add.u32 %%r36, %%r4, 128; setp.le.u32 %%p0, %%r36, %%r0;\n"
            "    add.u32 %%r36, %%r5, 128; setp.le.u32 %%p1, %%r36, %%r1; and.pred %%p0, %%p0, %%p1;\n"
            "    and.b32 %%r36, %%r2, 63;  setp.eq.u32 %%p1, %%r36, 0;    and.pred %%p0, %%p0, %%p1;\n"
            "    and.b32 %%r36, %%r0, 3;   setp.eq.u32 %%p1, %%r36, 0;    and.pred %%p0, %%p0, %%p1;\n"
            "    and.b32 %%r36, %%r1, 3;   setp.eq.u32 %%p1, %%r36, 0;    and.pred %%p0, %%p0, %%p1;\n"
            "    and.pred %%p0, %%p0, %%p8; and.pred %%p0, %%p0, %%p9;\n"
            "    @!%%p0 bra L_%s_GEN;\n"
            /* Hoist gA0 (%rd14), gA1 (%rd15), gB0 (%rd16), gB1 (%rd17), row strides (%rd18=M, %rd19=N), K-steps (%rd20=64*M, %rd21=64*N) */
            "    cvt.u64.u32 %%rd18, %%r0; cvt.u64.u32 %%rd19, %%r1;\n"
            "    shl.b64 %%rd20, %%rd18, 6; shl.b64 %%rd21, %%rd19, 6;\n"
            "    mul.wide.u32 %%rd14, %%r24, %%r0; add.u32 %%r18, %%r4, %%r25; cvt.u64.u32 %%rd7, %%r18;\n"
            "    add.u64 %%rd14, %%rd14, %%rd7; add.u64 %%rd14, %%rd1, %%rd14;\n"
            "    shl.b64 %%rd7, %%rd18, 5; add.u64 %%rd15, %%rd14, %%rd7;\n"
            "    mul.wide.u32 %%rd16, %%r24, %%r1; add.u32 %%r18, %%r5, %%r25; cvt.u64.u32 %%rd7, %%r18;\n"
            "    add.u64 %%rd16, %%rd16, %%rd7; add.u64 %%rd16, %%rd2, %%rd16;\n"
            "    shl.b64 %%rd7, %%rd19, 5; add.u64 %%rd17, %%rd16, %%rd7;\n",
            pfx
        );
        /* Prologue: load k=0 into stage 0 */
        const char *gregs[4] = {"%rd14", "%rd15", "%rd16", "%rd17"};
        const char *sregs[4] = {"%rd3",  "%rd3",  "%rd4",  "%rd4"};
        const char *st_r[4]  = {"%rd18", "%rd18", "%rd19", "%rd19"};
        const char *o0_r[4]  = {"%r44",  "%r46",  "%r44",  "%r46"};
        const char *o2_r[4]  = {"%r45",  "%r47",  "%r45",  "%r47"};
        for (int q = 0; q < 4; q++) {
            fprintf(f,
                "    mov.u64 %%rd6, %s;\n"
                "    ld.global.nc.u32 %%f8t0, [%%rd6]; add.u64 %%rd6, %%rd6, %s;\n"
                "    ld.global.nc.u32 %%f8t1, [%%rd6]; add.u64 %%rd6, %%rd6, %s;\n"
                "    ld.global.nc.u32 %%f8t2, [%%rd6]; add.u64 %%rd6, %%rd6, %s;\n"
                "    ld.global.nc.u32 %%f8t3, [%%rd6];\n"
                "    cvt.u64.u32 %%rd5, %s; add.u64 %%rd5, %s, %%rd5;\n"
                "    cvt.u64.u32 %%rd7, %s; add.u64 %%rd7, %s, %%rd7;\n"
                "    prmt.b32 %%f8t4, %%f8t0, %%f8t1, 0x5140; prmt.b32 %%f8t5, %%f8t2, %%f8t3, 0x5140;\n"
                "    prmt.b32 %%f8t6, %%f8t0, %%f8t1, 0x7362; prmt.b32 %%f8t7, %%f8t2, %%f8t3, 0x7362;\n"
                "    prmt.b32 %%f8t0, %%f8t4, %%f8t5, 0x5410; st.shared.u32 [%%rd5],      %%f8t0;\n"
                "    prmt.b32 %%f8t1, %%f8t4, %%f8t5, 0x7632; st.shared.u32 [%%rd5 + 64], %%f8t1;\n"
                "    prmt.b32 %%f8t2, %%f8t6, %%f8t7, 0x5410; st.shared.u32 [%%rd7],      %%f8t2;\n"
                "    prmt.b32 %%f8t3, %%f8t6, %%f8t7, 0x7632; st.shared.u32 [%%rd7 + 64], %%f8t3;\n",
                gregs[q], st_r[q], st_r[q], st_r[q], o0_r[q], sregs[q], o2_r[q], sregs[q]
            );
        }
        fprintf(f,
            "    bar.sync 0;\n"
            "    mov.u32 %%r15, 0; mov.u32 %%r34, 0;\n"
            "L_%s_FLOOP:\n"
            "    add.u32 %%r16, %%r15, 64; setp.lt.u32 %%p6, %%r16, %%r2;\n"
            "    @!%%p6 bra L_%s_FLAST;\n"
            "    add.u64 %%rd14, %%rd14, %%rd20; add.u64 %%rd15, %%rd15, %%rd20;\n"
            "    add.u64 %%rd16, %%rd16, %%rd21; add.u64 %%rd17, %%rd17, %%rd21;\n",
            pfx, pfx
        );
        /* Issue all 16 coalesced global loads for k_next into %f8t0..%f8t15 BEFORE MMAs! */
        for (int q = 0; q < 4; q++) {
            int b = q * 4;
            fprintf(f,
                "    mov.u64 %%rd6, %s;\n"
                "    ld.global.nc.u32 %%f8t%d, [%%rd6]; add.u64 %%rd6, %%rd6, %s;\n"
                "    ld.global.nc.u32 %%f8t%d, [%%rd6]; add.u64 %%rd6, %%rd6, %s;\n"
                "    ld.global.nc.u32 %%f8t%d, [%%rd6]; add.u64 %%rd6, %%rd6, %s;\n"
                "    ld.global.nc.u32 %%f8t%d, [%%rd6];\n",
                gregs[q], b, st_r[q], b+1, st_r[q], b+2, st_r[q], b+3
            );
        }
        /* Compute 32 Tensor Core MMAs on cur_stage while all 16 global loads are in flight! */
        fprintf(f,
            "    shl.b32 %%r17, %%r34, 13; cvt.u64.u32 %%rd9, %%r17;\n"
            "    add.u64 %%rd10, %%rd3, %%rd9; add.u64 %%rd11, %%rd4, %%rd9;\n"
        );
        emit_ptx_gemm_ldmatrix_mma(f, mma_op, false, false);
        /* Transpose & store prefetched tile into next_stage = cur_stage ^ 1, then SINGLE bar.sync 0! */
        fprintf(f,
            "    xor.b32 %%r34, %%r34, 1;\n"
            "    shl.b32 %%r17, %%r34, 13; cvt.u64.u32 %%rd8, %%r17;\n"
        );
        for (int q = 0; q < 4; q++) {
            int b = q * 4;
            fprintf(f,
                "    cvt.u64.u32 %%rd5, %s; add.u64 %%rd5, %%rd5, %%rd8; add.u64 %%rd5, %s, %%rd5;\n"
                "    cvt.u64.u32 %%rd7, %s; add.u64 %%rd7, %%rd7, %%rd8; add.u64 %%rd7, %s, %%rd7;\n"
                "    prmt.b32 %%f8t16, %%f8t%d, %%f8t%d, 0x5140; prmt.b32 %%f8t17, %%f8t%d, %%f8t%d, 0x5140;\n"
                "    prmt.b32 %%f8t18, %%f8t%d, %%f8t%d, 0x7362; prmt.b32 %%f8t19, %%f8t%d, %%f8t%d, 0x7362;\n"
                "    prmt.b32 %%f8t20, %%f8t16, %%f8t17, 0x5410; st.shared.u32 [%%rd5],      %%f8t20;\n"
                "    prmt.b32 %%f8t21, %%f8t16, %%f8t17, 0x7632; st.shared.u32 [%%rd5 + 64], %%f8t21;\n"
                "    prmt.b32 %%f8t22, %%f8t18, %%f8t19, 0x5410; st.shared.u32 [%%rd7],      %%f8t22;\n"
                "    prmt.b32 %%f8t23, %%f8t18, %%f8t19, 0x7632; st.shared.u32 [%%rd7 + 64], %%f8t23;\n",
                o0_r[q], sregs[q], o2_r[q], sregs[q],
                b, b+1, b+2, b+3, b, b+1, b+2, b+3
            );
        }
        fprintf(f,
            "    bar.sync 0;\n"
            "    add.u32 %%r15, %%r15, 64; bra L_%s_FLOOP;\n"
            "L_%s_FLAST:\n"
            "    shl.b32 %%r17, %%r34, 13; cvt.u64.u32 %%rd9, %%r17;\n"
            "    add.u64 %%rd10, %%rd3, %%rd9; add.u64 %%rd11, %%rd4, %%rd9;\n",
            pfx, pfx
        );
        emit_ptx_gemm_ldmatrix_mma(f, mma_op, false, false);
        fprintf(f, "    bra L_%s_EPI;\nL_%s_GEN:\n", pfx, pfx);
    }

    /* General partial-tile path (arbitrary M, N, K) */
    for (int phase = 0; phase < 2; phase++) {
        if (phase == 0) {
            fprintf(f, "    mov.u32 %%r16, 0;\n    mov.u64 %%rd8, 0;\n");
        } else {
            fprintf(f,
                "    mov.u32 %%r15, 0;\n"
                "    mov.u32 %%r34, 0;\n"
                "L_%s_KLOOP:\n"
                "    add.u32 %%r16, %%r15, %d;\n"
                "    setp.lt.u32 %%p6, %%r16, %%r2;\n"
                "    @!%%p6 bra L_%s_WAIT0;\n"
                "    xor.b32 %%r17, %%r34, 1; shl.b32 %%r17, %%r17, 13; cvt.u64.u32 %%rd8, %%r17;\n",
                pfx, bk, pfx
            );
        }

        for (int mat = 0; mat < 2; mat++) {
            bool is_tr = (mat == 0) ? trans_a : trans_b;
            const char *gbase = (mat == 0) ? "%rd1" : "%rd2";
            const char *sbase = (mat == 0) ? "%rd3" : "%rd4";
            const char *blk_r = (mat == 0) ? "%r4"  : "%r5";
            const char *dim_r = (mat == 0) ? "%r0"  : "%r1";
            for (int half = 0; half < 2; half++) {
                int id = phase * 4 + mat * 2 + half;
                if (!is_tr) {
                    fprintf(f,
                        "    add.u32 %%r18, %%r13, %d;\n"
                        "    add.u32 %%r19, %s, %%r18;\n"
                        "    add.u32 %%r20, %%r16, %%r27;\n"
                        "    cvt.u64.u32 %%rd5, %%r29; add.u64 %%rd5, %%rd5, %%rd8; add.u64 %%rd5, %%rd5, %s;\n",
                        half * 64, blk_r, sbase
                    );
                    if (half == 1) fprintf(f, "    add.u64 %%rd5, %%rd5, 4096;\n");
                    fprintf(f,
                        "    add.u32 %%r21, %%r20, %d;\n"
                        "    setp.lt.u32 %%p1, %%r19, %s; setp.le.u32 %%p2, %%r21, %%r2;\n"
                        "    and.pred %%p3, %%p1, %%p2; and.pred %%p3, %%p3, %%p7; and.pred %%p3, %%p3, %%p%d;\n"
                        "    @!%%p3 bra L_%s_SL_%d;\n"
                        "    mul.wide.u32 %%rd6, %%r19, %%r2; cvt.u64.u32 %%rd7, %%r20; add.u64 %%rd6, %%rd6, %%rd7;\n"
                        "%s"
                        "    add.u64 %%rd6, %s, %%rd6;\n"
                        "    cp.async.cg.shared.global [%%rd5], [%%rd6], 16;\n"
                        "    bra L_%s_DN_%d;\n"
                        "L_%s_SL_%d:\n"
                        "    setp.lt.u32 %%p4, %%r20, %%r2; and.pred %%p4, %%p4, %%p1;\n"
                        "    @%%p4 bra L_%s_EL_%d;\n"
                        "    st.shared.v4.u32 [%%rd5], {%%r35, %%r35, %%r35, %%r35};\n"
                        "    bra L_%s_DN_%d;\n"
                        "L_%s_EL_%d:\n"
                        "    mov.u32 %%r22, 0;\n"
                        "L_%s_ELOOP_%d:\n"
                        "    setp.ge.u32 %%p4, %%r22, %d; @%%p4 bra L_%s_DN_%d;\n"
                        "    add.u32 %%r23, %%r20, %%r22; setp.lt.u32 %%p5, %%r23, %%r2;\n"
                        "    mov.%s %%h0, 0; @!%%p5 bra L_%s_EZ_%d;\n"
                        "    mul.wide.u32 %%rd6, %%r19, %%r2; cvt.u64.u32 %%rd7, %%r23; add.u64 %%rd6, %%rd6, %%rd7;\n"
                        "%s"
                        "    add.u64 %%rd6, %s, %%rd6; ld.global.nc.%s %%h0, [%%rd6];\n"
                        "L_%s_EZ_%d:\n"
                        "    cvt.u64.u32 %%rd7, %%r22; %s add.u64 %%rd7, %%rd5, %%rd7;\n"
                        "    st.shared.%s [%%rd7], %%h0;\n"
                        "    add.u32 %%r22, %%r22, 1; bra L_%s_ELOOP_%d;\n"
                        "L_%s_DN_%d:\n",
                        elems_per_chunk, dim_r, 8 + mat, pfx, id,
                        elem_shift ? "    shl.b64 %rd6, %rd6, 1;\n" : "",
                        gbase, pfx, id, pfx, id, pfx, id, pfx, id, pfx, id, pfx, id, elems_per_chunk, pfx, id,
                        is_fp8 ? "u16" : "b16", pfx, id,
                        elem_shift ? "    shl.b64 %rd6, %rd6, 1;\n" : "",
                        gbase, is_fp8 ? "u8" : "b16", pfx, id,
                        elem_shift ? "shl.b64 %rd7, %rd7, 1;" : "",
                        is_fp8 ? "u8" : "b16", pfx, id, pfx, id
                    );
                } else if (is_fp8) {
                    /* FP8 transposed matrix [K, dim_r] row-major -> coalesced 4x4 ld.global.u32 + prmt.b32 in-SMEM transpose! */
                    const char *s_o0 = (half == 0) ? "%r44" : "%r46";
                    const char *s_o2 = (half == 0) ? "%r45" : "%r47";
                    fprintf(f,
                        "    add.u32 %%r18, %%r24, %d; add.u32 %%r19, %%r16, %%r18;\n" /* gk0 */
                        "    add.u32 %%r20, %s, %%r25;\n"                             /* gmn0 */
                        "    cvt.u64.u32 %%rd5,  %s; add.u64 %%rd5,  %%rd5,  %%rd8; add.u64 %%rd5,  %%rd5,  %s;\n"
                        "    cvt.u64.u32 %%rd14, %s; add.u64 %%rd14, %%rd14, %%rd8; add.u64 %%rd14, %%rd14, %s;\n"
                        "    add.u32 %%r21, %%r19, 4; setp.le.u32 %%p1, %%r21, %%r2;\n"
                        "    add.u32 %%r21, %%r20, 4; setp.le.u32 %%p2, %%r21, %s;\n"
                        "    and.b32 %%r36, %s, 3; setp.eq.u32 %%p5, %%r36, 0;\n"
                        "    and.pred %%p3, %%p1, %%p2; and.pred %%p3, %%p3, %%p5; and.pred %%p3, %%p3, %%p%d;\n"
                        "    @!%%p3 bra L_%s_SL_%d;\n"
                        "    mul.wide.u32 %%rd6, %%r19, %s; cvt.u64.u32 %%rd7, %%r20; add.u64 %%rd6, %%rd6, %%rd7;\n"
                        "    add.u64 %%rd6, %s, %%rd6; cvt.u64.u32 %%rd7, %s;\n"
                        "    ld.global.nc.u32 %%f8t0, [%%rd6]; add.u64 %%rd6, %%rd6, %%rd7;\n"
                        "    ld.global.nc.u32 %%f8t1, [%%rd6]; add.u64 %%rd6, %%rd6, %%rd7;\n"
                        "    ld.global.nc.u32 %%f8t2, [%%rd6]; add.u64 %%rd6, %%rd6, %%rd7;\n"
                        "    ld.global.nc.u32 %%f8t3, [%%rd6];\n"
                        "    prmt.b32 %%f8t4, %%f8t0, %%f8t1, 0x5140;\n"
                        "    prmt.b32 %%f8t5, %%f8t2, %%f8t3, 0x5140;\n"
                        "    prmt.b32 %%f8t6, %%f8t0, %%f8t1, 0x7362;\n"
                        "    prmt.b32 %%f8t7, %%f8t2, %%f8t3, 0x7362;\n"
                        "    prmt.b32 %%f8t0, %%f8t4, %%f8t5, 0x5410; st.shared.u32 [%%rd5],      %%f8t0;\n"
                        "    prmt.b32 %%f8t1, %%f8t4, %%f8t5, 0x7632; st.shared.u32 [%%rd5 + 64], %%f8t1;\n"
                        "    prmt.b32 %%f8t2, %%f8t6, %%f8t7, 0x5410; st.shared.u32 [%%rd14],     %%f8t2;\n"
                        "    prmt.b32 %%f8t3, %%f8t6, %%f8t7, 0x7632; st.shared.u32 [%%rd14+ 64], %%f8t3;\n"
                        "    bra L_%s_DN_%d;\n"
                        "L_%s_SL_%d:\n"
                        "    setp.lt.u32 %%p1, %%r19, %%r2; setp.lt.u32 %%p2, %%r20, %s; and.pred %%p4, %%p1, %%p2;\n"
                        "    @%%p4 bra L_%s_EL_%d;\n"
                        "    st.shared.u32 [%%rd5], %%r35; st.shared.u32 [%%rd5 + 64], %%r35;\n"
                        "    st.shared.u32 [%%rd14], %%r35; st.shared.u32 [%%rd14 + 64], %%r35;\n"
                        "    bra L_%s_DN_%d;\n"
                        "L_%s_EL_%d:\n"
                        "    mov.u32 %%r22, 0;\n"
                        "L_%s_ELOOP_%d:\n"
                        "    setp.ge.u32 %%p4, %%r22, 4; @%%p4 bra L_%s_DN_%d;\n"
                        "    add.u32 %%r23, %%r19, %%r22; setp.lt.u32 %%p1, %%r23, %%r2;\n"
                        "    mov.u32 %%r36, 0;\n"
                        "L_%s_JLOOP_%d:\n"
                        "    setp.ge.u32 %%p4, %%r36, 4; @%%p4 bra L_%s_ENX_%d;\n"
                        "    add.u32 %%r37, %%r20, %%r36; setp.lt.u32 %%p2, %%r37, %s; and.pred %%p5, %%p1, %%p2;\n"
                        "    mov.u16 %%h0, 0; @!%%p5 bra L_%s_EZ_%d;\n"
                        "    mul.wide.u32 %%rd6, %%r23, %s; cvt.u64.u32 %%rd7, %%r37; add.u64 %%rd6, %%rd6, %%rd7;\n"
                        "    add.u64 %%rd6, %s, %%rd6; ld.global.nc.u8 %%h0, [%%rd6];\n"
                        "L_%s_EZ_%d:\n"
                        "    setp.lt.u32 %%p5, %%r36, 2; selp.u64 %%rd6, %%rd5, %%rd14, %%p5;\n"
                        "    and.b32 %%r38, %%r36, 1; shl.b32 %%r38, %%r38, 6; add.u32 %%r38, %%r38, %%r22;\n"
                        "    cvt.u64.u32 %%rd7, %%r38; add.u64 %%rd6, %%rd6, %%rd7; st.shared.u8 [%%rd6], %%h0;\n"
                        "    add.u32 %%r36, %%r36, 1; bra L_%s_JLOOP_%d;\n"
                        "L_%s_ENX_%d:\n"
                        "    add.u32 %%r22, %%r22, 1; bra L_%s_ELOOP_%d;\n"
                        "L_%s_DN_%d:\n",
                        half * 32, blk_r, s_o0, sbase, s_o2, sbase, dim_r, dim_r, 8 + mat,
                        pfx, id, dim_r, gbase, dim_r, pfx, id, pfx, id, dim_r, pfx, id, pfx, id,
                        pfx, id, pfx, id, pfx, id, pfx, id, pfx, id, dim_r, pfx, id, dim_r, gbase,
                        pfx, id, pfx, id, pfx, id, pfx, id, pfx, id
                    );
                } else {
                    /* Transposed matrix [K, dim_r] row-major -> coalesced along dim_r! */
                    fprintf(f,
                        "    add.u32 %%r18, %%r24, %d; add.u32 %%r19, %%r16, %%r18;\n" /* global_k */
                        "    add.u32 %%r20, %s, %%r46;\n"                             /* global_mn */
                        "    cvt.u64.u32 %%rd5, %%r26; add.u64 %%rd5, %%rd5, %%rd8; add.u64 %%rd5, %%rd5, %s;\n",
                        half * 16, blk_r, sbase
                    );
                    if (half == 1) fprintf(f, "    add.u64 %%rd5, %%rd5, 4096;\n");
                    fprintf(f,
                        "    add.u32 %%r21, %%r20, 8;\n"
                        "    and.b32 %%r36, %s, 7; setp.eq.u32 %%p5, %%r36, 0;\n"
                        "    setp.lt.u32 %%p1, %%r19, %%r2; setp.le.u32 %%p2, %%r21, %s;\n"
                        "    and.pred %%p3, %%p1, %%p2; and.pred %%p3, %%p3, %%p5; and.pred %%p3, %%p3, %%p%d;\n"
                        "    @!%%p3 bra L_%s_SL_%d;\n"
                        "    mul.wide.u32 %%rd6, %%r19, %s; cvt.u64.u32 %%rd7, %%r20; add.u64 %%rd6, %%rd6, %%rd7;\n"
                        "    shl.b64 %%rd6, %%rd6, 1; add.u64 %%rd6, %s, %%rd6;\n"
                        "    cp.async.cg.shared.global [%%rd5], [%%rd6], 16;\n"
                        "    bra L_%s_DN_%d;\n"
                        "L_%s_SL_%d:\n"
                        "    setp.lt.u32 %%p4, %%r20, %s; and.pred %%p4, %%p4, %%p1;\n"
                        "    @%%p4 bra L_%s_EL_%d;\n"
                        "    st.shared.v4.u32 [%%rd5], {%%r35, %%r35, %%r35, %%r35};\n"
                        "    bra L_%s_DN_%d;\n"
                        "L_%s_EL_%d:\n"
                        "    mov.u32 %%r22, 0;\n"
                        "L_%s_ELOOP_%d:\n"
                        "    setp.ge.u32 %%p4, %%r22, 8; @%%p4 bra L_%s_DN_%d;\n"
                        "    add.u32 %%r23, %%r20, %%r22; setp.lt.u32 %%p5, %%r23, %s;\n"
                        "    mov.b16 %%h0, 0; @!%%p5 bra L_%s_EZ_%d;\n"
                        "    mul.wide.u32 %%rd6, %%r19, %s; cvt.u64.u32 %%rd7, %%r23; add.u64 %%rd6, %%rd6, %%rd7;\n"
                        "    shl.b64 %%rd6, %%rd6, 1; add.u64 %%rd6, %s, %%rd6; ld.global.nc.b16 %%h0, [%%rd6];\n"
                        "L_%s_EZ_%d:\n"
                        "    cvt.u64.u32 %%rd7, %%r22; shl.b64 %%rd7, %%rd7, 1; add.u64 %%rd7, %%rd5, %%rd7;\n"
                        "    st.shared.b16 [%%rd7], %%h0;\n"
                        "    add.u32 %%r22, %%r22, 1; bra L_%s_ELOOP_%d;\n"
                        "L_%s_DN_%d:\n",
                        dim_r, dim_r, 8 + mat, pfx, id, dim_r, gbase, pfx, id, pfx, id, dim_r, pfx, id, pfx, id,
                        pfx, id, pfx, id, pfx, id, dim_r, pfx, id, dim_r, gbase, pfx, id, pfx, id, pfx, id
                    );
                }
            }
        }
        fprintf(f, "    cp.async.commit_group;\n");
        if (phase == 1) {
            fprintf(f,
                "    cp.async.wait_group 1;\n"
                "    bra L_%s_COMP;\n"
                "L_%s_WAIT0:\n"
                "    cp.async.wait_group 0;\n"
                "L_%s_COMP:\n"
                "    bar.sync 0;\n"
                "    shl.b32 %%r17, %%r34, 13; cvt.u64.u32 %%rd9, %%r17;\n"
                "    add.u64 %%rd10, %%rd3, %%rd9;\n"
                "    add.u64 %%rd11, %%rd4, %%rd9;\n",
                pfx, pfx, pfx
            );
        }
    }

    emit_ptx_gemm_ldmatrix_mma(f, mma_op, trans_a && !is_fp8, trans_b && !is_fp8);

    fprintf(f,
        "    bar.sync 0;\n"
        "    xor.b32 %%r34, %%r34, 1;\n"
        "    add.u32 %%r15, %%r15, %d;\n"
        "    setp.lt.u32 %%p0, %%r15, %%r2;\n"
        "    @%%p0 bra L_%s_KLOOP;\n\n"
        "L_%s_EPI:\n",
        bk, pfx, pfx
    );

    /* The FP8 scale factors apply to both the f32 and the bf16 epilogue, so the scalar product
     * sA[0] * sB[0] is loaded before the bf16 branch */
    if (is_fp8 && is_ex) {
        fprintf(f,
            "    mov.f32 %%fs4, 0f3F800000;\n"
            "    @%%p12 ld.global.nc.f32 %%fs0, [%%rd_sa];\n"
            "    @%%p12 ld.global.nc.f32 %%fs1, [%%rd_sb];\n"
            "    @%%p12 mul.f32 %%fs4, %%fs0, %%fs1;\n"
        );
    }
    if (is_ex) {
        fprintf(f, "    @%%p10 bra L_%s_EPI_BF16;\n", pfx);
    }

    /* Fast-path Split-K & Aligned Vectorized st.global.v2.f32 Epilogue for FP8 ex0! */
    if (is_fp8 && is_ex && !trans_a && !trans_b) {
        fprintf(f,
            "    mov.u32 %%r50, %%nctaid.z; setp.gt.u32 %%p13, %%r50, 1;\n"
            "    and.b32 %%r36, %%r28, 32; setp.eq.u32 %%p0, %%r36, 0; and.pred %%p13, %%p13, %%p0;\n"
            "    @%%p13 bra L_%s_EPI_SK;\n"
            "    add.u32 %%r36, %%r4, 128; setp.le.u32 %%p0, %%r36, %%r0;\n"
            "    add.u32 %%r36, %%r5, 128; setp.le.u32 %%p1, %%r36, %%r1; and.pred %%p0, %%p0, %%p1;\n"
            "    @!%%p0 bra L_%s_EPI_GEN;\n",
            pfx, pfx
        );
        /* Vectorized aligned FP32 epilogue: ZERO bounds checks, sA loaded ONCE per tm, v2.f32 loads/stores! */
        fprintf(f, "    and.pred %%p5, %%p11, %%p12; @%%p5 bra L_%s_EPI_ACC;\n    @%%p11 bra L_%s_EPI_GEN;\n", pfx, pfx);
        for (int tm = 0; tm < 2; tm++) {
            fprintf(f,
                "    add.u32 %%r16, %%r4, %%r8; add.u32 %%r16, %%r16, %d; add.u32 %%r16, %%r16, %%r10;\n"
                "    add.u32 %%r17, %%r16, 8;\n"
                "    @!%%p12 mul.wide.u32 %%rd5, %%r16, 4; @!%%p12 add.u64 %%rd5, %%rd_sa, %%rd5; @!%%p12 ld.global.nc.f32 %%fs0, [%%rd5];\n"
                "    @!%%p12 mul.wide.u32 %%rd5, %%r17, 4; @!%%p12 add.u64 %%rd5, %%rd_sa, %%rd5; @!%%p12 ld.global.nc.f32 %%fs1, [%%rd5];\n"
                "    mul.wide.u32 %%rd8, %%r16, %%r1; shl.b64 %%rd8, %%rd8, 2; add.u64 %%rd8, %%rd0, %%rd8;\n"
                "    mul.wide.u32 %%rd9, %%r17, %%r1; shl.b64 %%rd9, %%rd9, 2; add.u64 %%rd9, %%rd0, %%rd9;\n",
                tm * 16
            );
            for (int tn = 0; tn < 8; tn++) {
                int d = (tm * 8 + tn) * 4;
                fprintf(f,
                    "    add.u32 %%r18, %%r5, %%r9; add.u32 %%r18, %%r18, %d; add.u32 %%r18, %%r18, %%r12;\n"
                    "    cvt.u64.u32 %%rd6, %%r18; shl.b64 %%rd6, %%rd6, 2;\n"
                    "    @%%p12 bra L_%s_FV_SC_%d;\n"
                    "    add.u64 %%rd5, %%rd_sb, %%rd6; ld.global.nc.v2.f32 {%%fs2, %%fs3}, [%%rd5];\n"
                    "    mul.f32 %%fs5, %%fs0, %%fs2; mul.f32 %%d%d, %%d%d, %%fs5;\n"
                    "    mul.f32 %%fs5, %%fs0, %%fs3; mul.f32 %%d%d, %%d%d, %%fs5;\n"
                    "    mul.f32 %%fs5, %%fs1, %%fs2; mul.f32 %%d%d, %%d%d, %%fs5;\n"
                    "    mul.f32 %%fs5, %%fs1, %%fs3; mul.f32 %%d%d, %%d%d, %%fs5;\n"
                    "    bra L_%s_FV_ST_%d;\n"
                    "L_%s_FV_SC_%d:\n"
                    "    mul.f32 %%d%d, %%d%d, %%fs4; mul.f32 %%d%d, %%d%d, %%fs4;\n"
                    "    mul.f32 %%d%d, %%d%d, %%fs4; mul.f32 %%d%d, %%d%d, %%fs4;\n"
                    "L_%s_FV_ST_%d:\n"
                    "    add.u64 %%rd5, %%rd8, %%rd6; st.global.v2.f32 [%%rd5], {%%d%d, %%d%d};\n"
                    "    add.u64 %%rd5, %%rd9, %%rd6; st.global.v2.f32 [%%rd5], {%%d%d, %%d%d};\n",
                    tn * 8, pfx, tm*8+tn, d, d, d+1, d+1, d+2, d+2, d+3, d+3,
                    pfx, tm*8+tn, pfx, tm*8+tn, d, d, d+1, d+1, d+2, d+2, d+3, d+3,
                    pfx, tm*8+tn, d, d+1, d+2, d+3
                );
            }
        }
        fprintf(f, "    ret;\nL_%s_EPI_ACC:\n", pfx);
        for (int tm = 0; tm < 2; tm++) {
            fprintf(f,
                "    add.u32 %%r16, %%r4, %%r8; add.u32 %%r16, %%r16, %d; add.u32 %%r16, %%r16, %%r10;\n"
                "    add.u32 %%r17, %%r16, 8;\n"
                "    mul.wide.u32 %%rd8, %%r16, %%r1; shl.b64 %%rd8, %%rd8, 2; add.u64 %%rd8, %%rd0, %%rd8;\n"
                "    mul.wide.u32 %%rd9, %%r17, %%r1; shl.b64 %%rd9, %%rd9, 2; add.u64 %%rd9, %%rd0, %%rd9;\n",
                tm * 16
            );
            for (int tn = 0; tn < 8; tn++) {
                int d = (tm * 8 + tn) * 4;
                fprintf(f,
                    "    add.u32 %%r18, %%r5, %%r9; add.u32 %%r18, %%r18, %d; add.u32 %%r18, %%r18, %%r12;\n"
                    "    cvt.u64.u32 %%rd6, %%r18; shl.b64 %%rd6, %%rd6, 2;\n"
                    "    add.u64 %%rd5, %%rd8, %%rd6; ld.global.v2.f32 {%%ft0, %%ft1}, [%%rd5];\n"
                    "    fma.rn.f32 %%d%d, %%d%d, %%fs4, %%ft0; fma.rn.f32 %%d%d, %%d%d, %%fs4, %%ft1;\n"
                    "    st.global.v2.f32 [%%rd5], {%%d%d, %%d%d};\n"
                    "    add.u64 %%rd5, %%rd9, %%rd6; ld.global.v2.f32 {%%ft0, %%ft1}, [%%rd5];\n"
                    "    fma.rn.f32 %%d%d, %%d%d, %%fs4, %%ft0; fma.rn.f32 %%d%d, %%d%d, %%fs4, %%ft1;\n"
                    "    st.global.v2.f32 [%%rd5], {%%d%d, %%d%d};\n",
                    tn * 8, d, d, d+1, d+1, d, d+1, d+2, d+2, d+3, d+3, d+2, d+3
                );
            }
        }
        fprintf(f, "    ret;\nL_%s_EPI_SK:\n", pfx);
        for (int tm = 0; tm < 2; tm++) {
            fprintf(f,
                "    add.u32 %%r16, %%r4, %%r8; add.u32 %%r16, %%r16, %d; add.u32 %%r16, %%r16, %%r10;\n"
                "    add.u32 %%r17, %%r16, 8;\n"
                "    mul.wide.u32 %%rd8, %%r16, %%r1; shl.b64 %%rd8, %%rd8, 2; add.u64 %%rd8, %%rd0, %%rd8;\n"
                "    mul.wide.u32 %%rd9, %%r17, %%r1; shl.b64 %%rd9, %%rd9, 2; add.u64 %%rd9, %%rd0, %%rd9;\n",
                tm * 16
            );
            for (int tn = 0; tn < 8; tn++) {
                int d = (tm * 8 + tn) * 4;
                fprintf(f,
                    "    add.u32 %%r18, %%r5, %%r9; add.u32 %%r18, %%r18, %d; add.u32 %%r18, %%r18, %%r12;\n"
                    "    cvt.u64.u32 %%rd6, %%r18; shl.b64 %%rd6, %%rd6, 2;\n"
                    "    mul.f32 %%d%d, %%d%d, %%fs4; mul.f32 %%d%d, %%d%d, %%fs4;\n"
                    "    mul.f32 %%d%d, %%d%d, %%fs4; mul.f32 %%d%d, %%d%d, %%fs4;\n"
                    "    add.u64 %%rd5, %%rd8, %%rd6; red.global.add.f32 [%%rd5], %%d%d; red.global.add.f32 [%%rd5 + 4], %%d%d;\n"
                    "    add.u64 %%rd5, %%rd9, %%rd6; red.global.add.f32 [%%rd5], %%d%d; red.global.add.f32 [%%rd5 + 4], %%d%d;\n",
                    tn * 8, d, d, d+1, d+1, d+2, d+2, d+3, d+3, d, d+1, d+2, d+3
                );
            }
        }
        fprintf(f, "    ret;\nL_%s_EPI_GEN:\n", pfx);
    }

    /* FP32 Epilogue: store 2x8 tiles (64 f32 accumulators) with bounds checks + optional FP8 fused scaling */
    for (int tm = 0; tm < 2; tm++) {
        for (int tn = 0; tn < 8; tn++) {
            int d = (tm * 8 + tn) * 4;
            int id = tm * 8 + tn;
            fprintf(f,
                "    add.u32 %%r16, %%r4, %%r8; add.u32 %%r16, %%r16, %d; add.u32 %%r16, %%r16, %%r10;\n"
                "    add.u32 %%r17, %%r16, 8;\n"
                "    add.u32 %%r18, %%r5, %%r9; add.u32 %%r18, %%r18, %d; add.u32 %%r18, %%r18, %%r12;\n"
                "    add.u32 %%r19, %%r18, 1;\n"
                "    setp.lt.u32 %%p1, %%r16, %%r0; setp.lt.u32 %%p2, %%r17, %%r0;\n"
                "    setp.lt.u32 %%p3, %%r18, %%r1; setp.lt.u32 %%p4, %%r19, %%r1;\n",
                tm * 16, tn * 8
            );
            if (is_fp8 && is_ex) ptx_emit_fp8_tile_scale(f, pfx, "F", id, d);
            fprintf(f,
                "    mul.wide.u32 %%rd5, %%r16, %%r1; cvt.u64.u32 %%rd6, %%r18; add.u64 %%rd5, %%rd5, %%rd6;\n"
                "    shl.b64 %%rd5, %%rd5, 2; add.u64 %%rd5, %%rd0, %%rd5;\n"
            );
            if (is_ex) {
                fprintf(f,
                    "    and.pred %%p5, %%p1, %%p3; @!%%p5 bra L_%s_S0_%d;\n"
                    "    @%%p11 ld.global.f32 %%ft0, [%%rd5]; @%%p11 add.f32 %%d%d, %%d%d, %%ft0;\n"
                    "    st.global.f32 [%%rd5], %%d%d;\nL_%s_S0_%d:\n"
                    "    and.pred %%p5, %%p1, %%p4; @!%%p5 bra L_%s_S1_%d;\n"
                    "    @%%p11 ld.global.f32 %%ft0, [%%rd5 + 4]; @%%p11 add.f32 %%d%d, %%d%d, %%ft0;\n"
                    "    st.global.f32 [%%rd5 + 4], %%d%d;\nL_%s_S1_%d:\n",
                    pfx, id, d, d, d, pfx, id,
                    pfx, id, d+1, d+1, d+1, pfx, id
                );
            } else {
                fprintf(f,
                    "    and.pred %%p5, %%p1, %%p3; @%%p5 st.global.f32 [%%rd5], %%d%d;\n"
                    "    and.pred %%p5, %%p1, %%p4; @%%p5 st.global.f32 [%%rd5 + 4], %%d%d;\n",
                    d, d+1
                );
            }
            fprintf(f,
                "    mul.wide.u32 %%rd5, %%r17, %%r1; add.u64 %%rd5, %%rd5, %%rd6;\n"
                "    shl.b64 %%rd5, %%rd5, 2; add.u64 %%rd5, %%rd0, %%rd5;\n"
            );
            if (is_ex) {
                fprintf(f,
                    "    and.pred %%p5, %%p2, %%p3; @!%%p5 bra L_%s_S2_%d;\n"
                    "    @%%p11 ld.global.f32 %%ft0, [%%rd5]; @%%p11 add.f32 %%d%d, %%d%d, %%ft0;\n"
                    "    st.global.f32 [%%rd5], %%d%d;\nL_%s_S2_%d:\n"
                    "    and.pred %%p5, %%p2, %%p4; @!%%p5 bra L_%s_S3_%d;\n"
                    "    @%%p11 ld.global.f32 %%ft0, [%%rd5 + 4]; @%%p11 add.f32 %%d%d, %%d%d, %%ft0;\n"
                    "    st.global.f32 [%%rd5 + 4], %%d%d;\nL_%s_S3_%d:\n",
                    pfx, id, d+2, d+2, d+2, pfx, id,
                    pfx, id, d+3, d+3, d+3, pfx, id
                );
            } else {
                fprintf(f,
                    "    and.pred %%p5, %%p2, %%p3; @%%p5 st.global.f32 [%%rd5], %%d%d;\n"
                    "    and.pred %%p5, %%p2, %%p4; @%%p5 st.global.f32 [%%rd5 + 4], %%d%d;\n",
                    d+2, d+3
                );
            }
        }
    }
    fprintf(f, "    ret;\n");

    if (is_ex) {
        fprintf(f, "L_%s_EPI_BF16:\n", pfx);
        if (is_fp8 && !trans_a && !trans_b) {
            fprintf(f,
                "    @%%p11 bra L_%s_EPI_BF16_GEN;\n"
                "    add.u32 %%r36, %%r4, 128; setp.le.u32 %%p0, %%r36, %%r0;\n"
                "    add.u32 %%r36, %%r5, 128; setp.le.u32 %%p1, %%r36, %%r1; and.pred %%p0, %%p0, %%p1;\n"
                "    @!%%p0 bra L_%s_EPI_BF16_GEN;\n",
                pfx, pfx
            );
            for (int tm = 0; tm < 2; tm++) {
                fprintf(f,
                    "    add.u32 %%r16, %%r4, %%r8; add.u32 %%r16, %%r16, %d; add.u32 %%r16, %%r16, %%r10;\n"
                    "    add.u32 %%r17, %%r16, 8;\n"
                    "    @!%%p12 mul.wide.u32 %%rd5, %%r16, 4; @!%%p12 add.u64 %%rd5, %%rd_sa, %%rd5; @!%%p12 ld.global.nc.f32 %%fs0, [%%rd5];\n"
                    "    @!%%p12 mul.wide.u32 %%rd5, %%r17, 4; @!%%p12 add.u64 %%rd5, %%rd_sa, %%rd5; @!%%p12 ld.global.nc.f32 %%fs1, [%%rd5];\n"
                    "    mul.wide.u32 %%rd8, %%r16, %%r1; shl.b64 %%rd8, %%rd8, 1; add.u64 %%rd8, %%rd0, %%rd8;\n"
                    "    mul.wide.u32 %%rd9, %%r17, %%r1; shl.b64 %%rd9, %%rd9, 1; add.u64 %%rd9, %%rd0, %%rd9;\n",
                    tm * 16
                );
                for (int tn = 0; tn < 8; tn++) {
                    int d = (tm * 8 + tn) * 4;
                    fprintf(f,
                        "    add.u32 %%r18, %%r5, %%r9; add.u32 %%r18, %%r18, %d; add.u32 %%r18, %%r18, %%r12;\n"
                        "    cvt.u64.u32 %%rd6, %%r18; shl.b64 %%rd6, %%rd6, 1;\n"
                        "    @%%p12 bra L_%s_BV_SC_%d;\n"
                        "    shl.b64 %%rd5, %%rd6, 1; add.u64 %%rd5, %%rd_sb, %%rd5; ld.global.nc.v2.f32 {%%fs2, %%fs3}, [%%rd5];\n"
                        "    mul.f32 %%fs5, %%fs0, %%fs2; mul.f32 %%d%d, %%d%d, %%fs5;\n"
                        "    mul.f32 %%fs5, %%fs0, %%fs3; mul.f32 %%d%d, %%d%d, %%fs5;\n"
                        "    mul.f32 %%fs5, %%fs1, %%fs2; mul.f32 %%d%d, %%d%d, %%fs5;\n"
                        "    mul.f32 %%fs5, %%fs1, %%fs3; mul.f32 %%d%d, %%d%d, %%fs5;\n"
                        "    bra L_%s_BV_ST_%d;\n"
                        "L_%s_BV_SC_%d:\n"
                        "    mul.f32 %%d%d, %%d%d, %%fs4; mul.f32 %%d%d, %%d%d, %%fs4;\n"
                        "    mul.f32 %%d%d, %%d%d, %%fs4; mul.f32 %%d%d, %%d%d, %%fs4;\n"
                        "L_%s_BV_ST_%d:\n"
                        "    cvt.rn.bf16x2.f32 %%r36, %%d%d, %%d%d; add.u64 %%rd5, %%rd8, %%rd6; st.global.u32 [%%rd5], %%r36;\n"
                        "    cvt.rn.bf16x2.f32 %%r37, %%d%d, %%d%d; add.u64 %%rd5, %%rd9, %%rd6; st.global.u32 [%%rd5], %%r37;\n",
                        tn * 8, pfx, tm*8+tn, d, d, d+1, d+1, d+2, d+2, d+3, d+3,
                        pfx, tm*8+tn, pfx, tm*8+tn, d, d, d+1, d+1, d+2, d+2, d+3, d+3,
                        pfx, tm*8+tn, d+1, d, d+3, d+2
                    );
                }
            }
            fprintf(f, "    ret;\nL_%s_EPI_BF16_GEN:\n", pfx);
        }
        for (int tm = 0; tm < 2; tm++) {
            for (int tn = 0; tn < 8; tn++) {
                int d = (tm * 8 + tn) * 4;
                fprintf(f,
                    "    add.u32 %%r16, %%r4, %%r8; add.u32 %%r16, %%r16, %d; add.u32 %%r16, %%r16, %%r10;\n"
                    "    add.u32 %%r17, %%r16, 8;\n"
                    "    add.u32 %%r18, %%r5, %%r9; add.u32 %%r18, %%r18, %d; add.u32 %%r18, %%r18, %%r12;\n"
                    "    add.u32 %%r19, %%r18, 1;\n"
                    "    setp.lt.u32 %%p1, %%r16, %%r0; setp.lt.u32 %%p2, %%r17, %%r0;\n"
                    "    setp.lt.u32 %%p3, %%r18, %%r1; setp.lt.u32 %%p4, %%r19, %%r1;\n",
                    tm * 16, tn * 8
                );
                if (is_fp8) ptx_emit_fp8_tile_scale(f, pfx, "B", tm * 8 + tn, d);
                fprintf(f,
                    "    mul.wide.u32 %%rd5, %%r16, %%r1; cvt.u64.u32 %%rd6, %%r18; add.u64 %%rd5, %%rd5, %%rd6;\n"
                    "    shl.b64 %%rd5, %%rd5, 1; add.u64 %%rd5, %%rd0, %%rd5;\n"
                );
                ptx_emit_gemm_store_bf16(f, "%p1", "%p3", 0, d);
                ptx_emit_gemm_store_bf16(f, "%p1", "%p4", 2, d + 1);
                fprintf(f,
                    "    mul.wide.u32 %%rd5, %%r17, %%r1; add.u64 %%rd5, %%rd5, %%rd6;\n"
                    "    shl.b64 %%rd5, %%rd5, 1; add.u64 %%rd5, %%rd0, %%rd5;\n"
                );
                ptx_emit_gemm_store_bf16(f, "%p2", "%p3", 0, d + 2);
                ptx_emit_gemm_store_bf16(f, "%p2", "%p4", 2, d + 3);
            }
        }
        fprintf(f, "    ret;\n");
    }
    fprintf(f, "}\n\n");
}

bool lat_emit_ptx_gemm_bf16(char **out_buf, size_t *out_len) {
    *out_buf = NULL;
    *out_len = 0;
    FILE *f = open_memstream(out_buf, out_len);
    if (!f) return false;

    fprintf(f,
        "// Generated by Lattice GPU Backend (zero-SDK PTX 8.0 BF16 128x128 cp.async + ldmatrix.x4[.trans] Tensor Core GEMM)\n"
        ".version 8.0\n"
        ".target sm_80\n"
        ".address_size 64\n\n"
    );
    emit_ptx_gemm_128x128_entry(f, "lat_gemm_bf16",     false, false, false, false);
    emit_ptx_gemm_128x128_entry(f, "lat_gemm_bf16_ex0", false, true,  false, false);
    emit_ptx_gemm_128x128_entry(f, "lat_gemm_bf16_ex1", false, true,  true,  false);
    emit_ptx_gemm_128x128_entry(f, "lat_gemm_bf16_ex2", false, true,  false, true);
    emit_ptx_gemm_128x128_entry(f, "lat_gemm_bf16_ex3", false, true,  true,  true);
    fclose(f);
    return true;
}


bool lat_emit_ptx_gemm_fp8(char **out_buf, size_t *out_len) {
    *out_buf = NULL;
    *out_len = 0;
    FILE *f = open_memstream(out_buf, out_len);
    if (!f) return false;

    fprintf(f,
        "// Generated by Lattice GPU Backend (zero-SDK PTX 8.4 FP8 e4m3 128x128 cp.async + ldmatrix.x4 Tensor Core GEMM)\n"
        ".version 8.4\n"
        ".target sm_89\n"
        ".address_size 64\n\n"
    );
    emit_ptx_gemm_128x128_entry(f, "lat_gemm_fp8",     true, false, false, false);
    emit_ptx_gemm_128x128_entry(f, "lat_gemm_fp8_ex0", true, true,  false, false);
    emit_ptx_gemm_128x128_entry(f, "lat_gemm_fp8_ex1", true, true,  true,  false);
    emit_ptx_gemm_128x128_entry(f, "lat_gemm_fp8_ex2", true, true,  false, true);
    emit_ptx_gemm_128x128_entry(f, "lat_gemm_fp8_ex3", true, true,  true,  true);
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
        ")\n.reqntid 256, 1, 1\n{\n"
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
        ")\n.reqntid 256, 1, 1\n{\n"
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


bool lat_emit_ptx_llm_ops(char **out_buf, size_t *out_len) {
    *out_buf = NULL;
    *out_len = 0;
    FILE *f = open_memstream(out_buf, out_len);
    if (!f) return false;

    fprintf(f,
        "// Generated by Lattice GPU Backend (zero-SDK PTX 7.0 LLM Training Primitives)\n"
        ".version 7.0\n"
        ".target sm_75\n"
        ".address_size 64\n\n"

        /* 1. RNE FP32 -> BF16 cast (NaN-safe) */
        ".visible .entry lat_f32_to_bf16(.param .u64 p_dst, .param .u64 p_src, .param .u32 p_n)\n{\n"
        "    .reg .pred %%p<2>;\n"
        "    .reg .b16  %%rs<2>;\n"
        "    .reg .b32  %%r<7>;\n"
        "    .reg .b64  %%rd<6>;\n"
        "    ld.param.u64 %%rd0, [p_dst];\n"
        "    ld.param.u64 %%rd1, [p_src];\n"
        "    ld.param.u32 %%r0,  [p_n];\n"
        "    mov.u32 %%r1, %%ctaid.x; mov.u32 %%r2, %%ntid.x; mov.u32 %%r3, %%tid.x;\n"
        "    mad.lo.u32 %%r1, %%r1, %%r2, %%r3;\n"
        "    setp.ge.u32 %%p0, %%r1, %%r0; @%%p0 bra L_END_C;\n"
        "    mul.wide.u32 %%rd2, %%r1, 4; add.u64 %%rd3, %%rd1, %%rd2;\n"
        "    ld.global.nc.u32 %%r4, [%%rd3];\n"
        "    and.b32 %%r6, %%r4, 0x7FFFFFFF; setp.gt.u32 %%p1, %%r6, 0x7F800000;\n"
        "    shr.u32 %%r5, %%r4, 16; and.b32 %%r5, %%r5, 1; add.u32 %%r5, %%r5, 0x7FFF;\n"
        "    add.u32 %%r4, %%r4, %%r5; shr.u32 %%r4, %%r4, 16; cvt.u16.u32 %%rs0, %%r4;\n"
        "    mov.b16 %%rs1, 0x7FC0; selp.b16 %%rs0, %%rs1, %%rs0, %%p1;\n"
        "    mul.wide.u32 %%rd4, %%r1, 2; add.u64 %%rd5, %%rd0, %%rd4;\n"
        "    st.global.u16 [%%rd5], %%rs0;\n"
        "L_END_C: ret;\n}\n\n"

        /* 2. Coalesced 16x16 shared-memory tiled Transpose [rows, cols] FP32 -> [cols, rows] BF16 (NaN-safe) */
        ".visible .entry lat_transpose_f32_to_bf16(\n"
        "    .param .u64 p_dst, .param .u64 p_src, .param .u32 p_rows, .param .u32 p_cols, .param .u32 p_dst_stride\n"
        ")\n{\n"
        "    .shared .align 4 .u16 s_tile[272];\n" /* 16 * 17 (+1 pad avoids bank conflicts) */
        "    .reg .pred %%p<4>;\n"
        "    .reg .b16  %%rs<2>;\n"
        "    .reg .b32  %%r<16>;\n"
        "    .reg .b64  %%rd<7>;\n"
        "    ld.param.u64 %%rd0, [p_dst];\n"
        "    ld.param.u64 %%rd1, [p_src];\n"
        "    ld.param.u32 %%r0,  [p_rows];\n"
        "    ld.param.u32 %%r1,  [p_cols];\n"
        "    ld.param.u32 %%r15, [p_dst_stride];\n" /* the wrapper may pass a slice of the rows */
        "    mov.u32 %%r2, %%tid.x; mov.u32 %%r3, %%tid.y;\n"
        "    mov.u32 %%r4, %%ctaid.x; shl.b32 %%r4, %%r4, 4;\n" /* bx = ctaid.x * 16 */
        "    mov.u32 %%r5, %%ctaid.y; shl.b32 %%r5, %%r5, 4;\n" /* by = ctaid.y * 16 */
        "    add.u32 %%r6, %%r4, %%r2;\n" /* in_col = bx + tx */
        "    add.u32 %%r7, %%r5, %%r3;\n" /* in_row = by + ty */
        "    setp.lt.u32 %%p0, %%r7, %%r0; setp.lt.u32 %%p1, %%r6, %%r1;\n"
        "    and.pred %%p0, %%p0, %%p1; @!%%p0 bra L_T_BAR;\n"
        "    mul.wide.u32 %%rd2, %%r7, %%r1; cvt.u64.u32 %%rd3, %%r6; add.u64 %%rd2, %%rd2, %%rd3;\n"
        "    shl.b64 %%rd2, %%rd2, 2; add.u64 %%rd2, %%rd1, %%rd2;\n"
        "    ld.global.nc.u32 %%r8, [%%rd2];\n"
        "    and.b32 %%r10, %%r8, 0x7FFFFFFF; setp.gt.u32 %%p2, %%r10, 0x7F800000;\n"
        "    shr.u32 %%r9, %%r8, 16; and.b32 %%r9, %%r9, 1; add.u32 %%r9, %%r9, 0x7FFF;\n"
        "    add.u32 %%r8, %%r8, %%r9; shr.u32 %%r8, %%r8, 16; cvt.u16.u32 %%rs0, %%r8;\n"
        "    mov.b16 %%rs1, 0x7FC0; selp.b16 %%rs0, %%rs1, %%rs0, %%p2;\n"
        "    mul.lo.u32 %%r11, %%r3, 17; add.u32 %%r11, %%r11, %%r2;\n"
        "    mov.u64 %%rd4, s_tile; mul.wide.u32 %%rd5, %%r11, 2; add.u64 %%rd4, %%rd4, %%rd5;\n"
        "    st.shared.u16 [%%rd4], %%rs0;\n"
        "L_T_BAR:\n"
        "    bar.sync 0;\n"
        "    add.u32 %%r12, %%r4, %%r3;\n" /* out_row = bx + ty */
        "    add.u32 %%r13, %%r5, %%r2;\n" /* out_col = by + tx */
        "    setp.lt.u32 %%p0, %%r12, %%r1; setp.lt.u32 %%p1, %%r13, %%r0;\n"
        "    and.pred %%p0, %%p0, %%p1; @!%%p0 bra L_END_T;\n"
        "    mul.lo.u32 %%r14, %%r2, 17; add.u32 %%r14, %%r14, %%r3;\n"
        "    mov.u64 %%rd4, s_tile; mul.wide.u32 %%rd5, %%r14, 2; add.u64 %%rd4, %%rd4, %%rd5;\n"
        "    ld.shared.u16 %%rs0, [%%rd4];\n"
        "    mul.wide.u32 %%rd4, %%r12, %%r15; cvt.u64.u32 %%rd5, %%r13; add.u64 %%rd4, %%rd4, %%rd5;\n"
        "    shl.b64 %%rd4, %%rd4, 1; add.u64 %%rd4, %%rd0, %%rd4;\n"
        "    st.global.u16 [%%rd4], %%rs0;\n"
        "L_END_T: ret;\n}\n\n"

        /* 3. ReLU^2 forward: out = max(in, 0)^2 */
        ".visible .entry lat_relu2_fwd_f32(.param .u64 p_out, .param .u64 p_in, .param .u32 p_n)\n{\n"
        "    .reg .pred %%p0;\n"
        "    .reg .b32  %%r<4>;\n"
        "    .reg .b64  %%rd<5>;\n"
        "    .reg .f32  %%f<3>;\n"
        "    ld.param.u64 %%rd0, [p_out]; ld.param.u64 %%rd1, [p_in]; ld.param.u32 %%r0, [p_n];\n"
        "    mov.u32 %%r1, %%ctaid.x; mov.u32 %%r2, %%ntid.x; mov.u32 %%r3, %%tid.x;\n"
        "    mad.lo.u32 %%r1, %%r1, %%r2, %%r3;\n"
        "    setp.ge.u32 %%p0, %%r1, %%r0; @%%p0 bra L_END_RF;\n"
        "    mul.wide.u32 %%rd2, %%r1, 4; add.u64 %%rd3, %%rd1, %%rd2; add.u64 %%rd4, %%rd0, %%rd2;\n"
        "    ld.global.nc.f32 %%f0, [%%rd3];\n"
        "    max.f32 %%f0, %%f0, 0f00000000; mul.f32 %%f1, %%f0, %%f0;\n"
        "    st.global.f32 [%%rd4], %%f1;\n"
        "L_END_RF: ret;\n}\n\n"

        /* 4. ReLU^2 backward: dx = (in > 0) ? 2 * in * dy : 0 */
        ".visible .entry lat_relu2_bwd_f32(.param .u64 p_dx, .param .u64 p_dy, .param .u64 p_in, .param .u32 p_n)\n{\n"
        "    .reg .pred %%p0;\n"
        "    .reg .b32  %%r<4>;\n"
        "    .reg .b64  %%rd<7>;\n"
        "    .reg .f32  %%f<4>;\n"
        "    ld.param.u64 %%rd0, [p_dx]; ld.param.u64 %%rd1, [p_dy]; ld.param.u64 %%rd2, [p_in]; ld.param.u32 %%r0, [p_n];\n"
        "    mov.u32 %%r1, %%ctaid.x; mov.u32 %%r2, %%ntid.x; mov.u32 %%r3, %%tid.x;\n"
        "    mad.lo.u32 %%r1, %%r1, %%r2, %%r3;\n"
        "    setp.ge.u32 %%p0, %%r1, %%r0; @%%p0 bra L_END_RB;\n"
        "    mul.wide.u32 %%rd3, %%r1, 4;\n"
        "    add.u64 %%rd4, %%rd1, %%rd3; add.u64 %%rd5, %%rd2, %%rd3; add.u64 %%rd6, %%rd0, %%rd3;\n"
        "    ld.global.nc.f32 %%f0, [%%rd5];\n"  /* in */
        "    ld.global.nc.f32 %%f1, [%%rd4];\n"  /* dy */
        "    max.f32 %%f0, %%f0, 0f00000000;\n"
        "    mul.f32 %%f2, %%f0, 0f40000000;\n"  /* 2 * max(in, 0) */
        "    mul.f32 %%f2, %%f2, %%f1;\n"
        "    st.global.f32 [%%rd6], %%f2;\n"
        "L_END_RB: ret;\n}\n\n"

        /* 5. Elementwise residual add: out = a + b */
        ".visible .entry lat_add_f32(.param .u64 p_out, .param .u64 p_a, .param .u64 p_b, .param .u32 p_n)\n{\n"
        "    .reg .pred %%p0;\n"
        "    .reg .b32  %%r<4>;\n"
        "    .reg .b64  %%rd<7>;\n"
        "    .reg .f32  %%f<3>;\n"
        "    ld.param.u64 %%rd0, [p_out]; ld.param.u64 %%rd1, [p_a]; ld.param.u64 %%rd2, [p_b]; ld.param.u32 %%r0, [p_n];\n"
        "    mov.u32 %%r1, %%ctaid.x; mov.u32 %%r2, %%ntid.x; mov.u32 %%r3, %%tid.x;\n"
        "    mad.lo.u32 %%r1, %%r1, %%r2, %%r3;\n"
        "    setp.ge.u32 %%p0, %%r1, %%r0; @%%p0 bra L_END_A;\n"
        "    mul.wide.u32 %%rd3, %%r1, 4;\n"
        "    add.u64 %%rd4, %%rd1, %%rd3; add.u64 %%rd5, %%rd2, %%rd3; add.u64 %%rd6, %%rd0, %%rd3;\n"
        "    ld.global.nc.f32 %%f0, [%%rd4]; ld.global.nc.f32 %%f1, [%%rd5];\n"
        "    add.f32 %%f2, %%f0, %%f1; st.global.f32 [%%rd6], %%f2;\n"
        "L_END_A: ret;\n}\n\n"

        /* 6. RMSNorm backward: 1 block (256 threads) per row */
        ".visible .entry lat_rmsnorm_bwd_f32(\n"
        "    .param .u64 p_dx, .param .u64 p_dw, .param .u64 p_dy,\n"
        "    .param .u64 p_in, .param .u64 p_w, .param .u32 p_cols, .param .f32 p_eps\n"
        ")\n.reqntid 256, 1, 1\n{\n"
        "    .shared .align 4 .f32 s_sq[8];\n"
        "    .shared .align 4 .f32 s_dot[8];\n"
        "    .reg .pred %%p<4>;\n"
        "    .reg .b32  %%r<8>;\n"
        "    .reg .b64  %%rd<12>;\n"
        "    .reg .f32  %%f<12>;\n"
        "    ld.param.u64 %%rd0, [p_dx]; ld.param.u64 %%rd1, [p_dw]; ld.param.u64 %%rd2, [p_dy];\n"
        "    ld.param.u64 %%rd3, [p_in]; ld.param.u64 %%rd4, [p_w];\n"
        "    ld.param.u32 %%r0, [p_cols]; ld.param.f32 %%f0, [p_eps];\n"
        "    mov.u32 %%r1, %%tid.x; mov.u32 %%r2, %%ctaid.x; mov.u32 %%r3, %%ntid.x;\n"
        "    mul.wide.u32 %%rd5, %%r2, %%r0; shl.b64 %%rd5, %%rd5, 2;\n"
        "    add.u64 %%rd0, %%rd0, %%rd5; add.u64 %%rd2, %%rd2, %%rd5; add.u64 %%rd3, %%rd3, %%rd5;\n"
        "    mov.f32 %%f1, 0f00000000; mov.f32 %%f2, 0f00000000;\n"
        "    mov.u32 %%r4, %%r1;\n"
        "L_RB_P1:\n"
        "    setp.ge.u32 %%p0, %%r4, %%r0; @%%p0 bra L_RB_RED;\n"
        "    mul.wide.u32 %%rd6, %%r4, 4;\n"
        "    add.u64 %%rd7, %%rd3, %%rd6; ld.global.nc.f32 %%f3, [%%rd7];\n"  /* in */
        "    add.u64 %%rd7, %%rd2, %%rd6; ld.global.nc.f32 %%f4, [%%rd7];\n"  /* dy */
        "    add.u64 %%rd7, %%rd4, %%rd6; ld.global.nc.f32 %%f5, [%%rd7];\n"  /* w */
        "    fma.rn.f32 %%f1, %%f3, %%f3, %%f1;\n"
        "    mul.f32 %%f6, %%f4, %%f5; fma.rn.f32 %%f2, %%f6, %%f3, %%f2;\n"
        "    add.u32 %%r4, %%r4, %%r3; bra L_RB_P1;\n"
        "L_RB_RED:\n"
        "    shfl.sync.bfly.b32 %%f7, %%f1, 16, 31, 0xffffffff; add.f32 %%f1, %%f1, %%f7;\n"
        "    shfl.sync.bfly.b32 %%f7, %%f1, 8,  31, 0xffffffff; add.f32 %%f1, %%f1, %%f7;\n"
        "    shfl.sync.bfly.b32 %%f7, %%f1, 4,  31, 0xffffffff; add.f32 %%f1, %%f1, %%f7;\n"
        "    shfl.sync.bfly.b32 %%f7, %%f1, 2,  31, 0xffffffff; add.f32 %%f1, %%f1, %%f7;\n"
        "    shfl.sync.bfly.b32 %%f7, %%f1, 1,  31, 0xffffffff; add.f32 %%f1, %%f1, %%f7;\n"
        "    shfl.sync.bfly.b32 %%f7, %%f2, 16, 31, 0xffffffff; add.f32 %%f2, %%f2, %%f7;\n"
        "    shfl.sync.bfly.b32 %%f7, %%f2, 8,  31, 0xffffffff; add.f32 %%f2, %%f2, %%f7;\n"
        "    shfl.sync.bfly.b32 %%f7, %%f2, 4,  31, 0xffffffff; add.f32 %%f2, %%f2, %%f7;\n"
        "    shfl.sync.bfly.b32 %%f7, %%f2, 2,  31, 0xffffffff; add.f32 %%f2, %%f2, %%f7;\n"
        "    shfl.sync.bfly.b32 %%f7, %%f2, 1,  31, 0xffffffff; add.f32 %%f2, %%f2, %%f7;\n"
        "    and.b32 %%r5, %%r1, 31; shr.u32 %%r6, %%r1, 5;\n"
        "    mov.u64 %%rd8, s_sq; mov.u64 %%rd9, s_dot;\n"
        "    setp.eq.u32 %%p1, %%r5, 0;\n"
        "    mul.wide.u32 %%rd10, %%r6, 4;\n"
        "    add.u64 %%rd11, %%rd8, %%rd10; @%%p1 st.shared.f32 [%%rd11], %%f1;\n"
        "    add.u64 %%rd11, %%rd9, %%rd10; @%%p1 st.shared.f32 [%%rd11], %%f2;\n"
        "    bar.sync 0;\n"
        "    setp.eq.u32 %%p2, %%r6, 0; @!%%p2 bra L_RB_BC;\n"
        "    setp.lt.u32 %%p3, %%r5, 8; mov.f32 %%f1, 0f00000000; mov.f32 %%f2, 0f00000000;\n"
        "    mul.wide.u32 %%rd10, %%r5, 4;\n"
        "    add.u64 %%rd11, %%rd8, %%rd10; @%%p3 ld.shared.f32 %%f1, [%%rd11];\n"
        "    add.u64 %%rd11, %%rd9, %%rd10; @%%p3 ld.shared.f32 %%f2, [%%rd11];\n"
        "    shfl.sync.bfly.b32 %%f7, %%f1, 4, 31, 0xffffffff; add.f32 %%f1, %%f1, %%f7;\n"
        "    shfl.sync.bfly.b32 %%f7, %%f1, 2, 31, 0xffffffff; add.f32 %%f1, %%f1, %%f7;\n"
        "    shfl.sync.bfly.b32 %%f7, %%f1, 1, 31, 0xffffffff; add.f32 %%f1, %%f1, %%f7;\n"
        "    shfl.sync.bfly.b32 %%f7, %%f2, 4, 31, 0xffffffff; add.f32 %%f2, %%f2, %%f7;\n"
        "    shfl.sync.bfly.b32 %%f7, %%f2, 2, 31, 0xffffffff; add.f32 %%f2, %%f2, %%f7;\n"
        "    shfl.sync.bfly.b32 %%f7, %%f2, 1, 31, 0xffffffff; add.f32 %%f2, %%f2, %%f7;\n"
        "    setp.eq.u32 %%p3, %%r1, 0; @!%%p3 bra L_RB_BC;\n"
        "    cvt.rn.f32.u32 %%f8, %%r0;\n"
        "    div.approx.f32 %%f1, %%f1, %%f8; add.f32 %%f1, %%f1, %%f0; rsqrt.approx.f32 %%f9, %%f1;\n" /* rstd */
        "    div.approx.f32 %%f2, %%f2, %%f8; mul.f32 %%f10, %%f9, %%f9; mul.f32 %%f10, %%f10, %%f9; mul.f32 %%f10, %%f10, %%f2;\n"
        "    st.shared.f32 [%%rd8], %%f9; st.shared.f32 [%%rd9], %%f10;\n"
        "L_RB_BC:\n"
        "    bar.sync 0;\n"
        "    ld.shared.f32 %%f9, [%%rd8]; ld.shared.f32 %%f10, [%%rd9];\n"
        "    mov.u32 %%r4, %%r1;\n"
        "L_RB_P2:\n"
        "    setp.ge.u32 %%p0, %%r4, %%r0; @%%p0 bra L_END_RB2;\n"
        "    mul.wide.u32 %%rd6, %%r4, 4;\n"
        "    add.u64 %%rd7, %%rd3, %%rd6; ld.global.nc.f32 %%f3, [%%rd7];\n"  /* in */
        "    add.u64 %%rd7, %%rd2, %%rd6; ld.global.nc.f32 %%f4, [%%rd7];\n"  /* dy */
        "    add.u64 %%rd7, %%rd4, %%rd6; ld.global.nc.f32 %%f5, [%%rd7];\n"  /* w */
        "    mul.f32 %%f6, %%f4, %%f5; mul.f32 %%f6, %%f6, %%f9;\n"
        "    mul.f32 %%f7, %%f3, %%f10; sub.f32 %%f6, %%f6, %%f7;\n"
        "    add.u64 %%rd7, %%rd0, %%rd6; st.global.f32 [%%rd7], %%f6;\n"
        "    mul.f32 %%f8, %%f4, %%f3; mul.f32 %%f8, %%f8, %%f9;\n"
        "    add.u64 %%rd7, %%rd1, %%rd6; atom.global.add.f32 %%f11, [%%rd7], %%f8;\n"
        "    add.u32 %%r4, %%r4, %%r3; bra L_RB_P2;\n"
        "L_END_RB2: ret;\n}\n\n"

        /* 7. SGD update: w[i] -= lr * dw[i] */
        ".visible .entry lat_sgd_update_f32(.param .u64 p_w, .param .u64 p_dw, .param .f32 p_lr, .param .u32 p_n)\n{\n"
        "    .reg .pred %%p0;\n"
        "    .reg .b32  %%r<4>;\n"
        "    .reg .b64  %%rd<5>;\n"
        "    .reg .f32  %%f<4>;\n"
        "    ld.param.u64 %%rd0, [p_w]; ld.param.u64 %%rd1, [p_dw]; ld.param.f32 %%f0, [p_lr]; ld.param.u32 %%r0, [p_n];\n"
        "    mov.u32 %%r1, %%ctaid.x; mov.u32 %%r2, %%ntid.x; mov.u32 %%r3, %%tid.x;\n"
        "    mad.lo.u32 %%r1, %%r1, %%r2, %%r3;\n"
        "    setp.ge.u32 %%p0, %%r1, %%r0; @%%p0 bra L_END_S;\n"
        "    mul.wide.u32 %%rd2, %%r1, 4; add.u64 %%rd3, %%rd0, %%rd2; add.u64 %%rd4, %%rd1, %%rd2;\n"
        "    ld.global.f32 %%f1, [%%rd3]; ld.global.nc.f32 %%f2, [%%rd4];\n"
        "    neg.f32 %%f3, %%f0; fma.rn.f32 %%f1, %%f3, %%f2, %%f1;\n"
        "    st.global.f32 [%%rd3], %%f1;\n"
        "L_END_S: ret;\n}\n\n"

        /* 8. Zero float buffer */
        ".visible .entry lat_zero_f32(.param .u64 p_dst, .param .u32 p_n)\n{\n"
        "    .reg .pred %%p0;\n"
        "    .reg .b32  %%r<4>;\n"
        "    .reg .b64  %%rd<3>;\n"
        "    ld.param.u64 %%rd0, [p_dst]; ld.param.u32 %%r0, [p_n];\n"
        "    mov.u32 %%r1, %%ctaid.x; mov.u32 %%r2, %%ntid.x; mov.u32 %%r3, %%tid.x;\n"
        "    mad.lo.u32 %%r1, %%r1, %%r2, %%r3;\n"
        "    setp.ge.u32 %%p0, %%r1, %%r0; @%%p0 bra L_END_Z;\n"
        "    mul.wide.u32 %%rd1, %%r1, 4; add.u64 %%rd2, %%rd0, %%rd1;\n"
        "    st.global.f32 [%%rd2], 0f00000000;\n"
        "L_END_Z: ret;\n}\n\n"

        /* 9. Token embedding forward: out[m, d] = W[toks[m], d] */
        ".visible .entry lat_emb_fwd_f32(.param .u64 p_out, .param .u64 p_w, .param .u64 p_toks, .param .u32 p_m, .param .u32 p_d)\n{\n"
        "    .reg .pred %%p0;\n"
        "    .reg .b32  %%r<8>;\n"
        "    .reg .b64  %%rd<7>;\n"
        "    .reg .f32  %%f0;\n"
        "    ld.param.u64 %%rd0, [p_out]; ld.param.u64 %%rd1, [p_w]; ld.param.u64 %%rd2, [p_toks];\n"
        "    ld.param.u32 %%r0, [p_m]; ld.param.u32 %%r1, [p_d];\n"
        "    mul.lo.u32 %%r2, %%r0, %%r1;\n"
        "    mov.u32 %%r3, %%ctaid.x; mov.u32 %%r4, %%ntid.x; mov.u32 %%r5, %%tid.x;\n"
        "    mad.lo.u32 %%r3, %%r3, %%r4, %%r5;\n"
        "    setp.ge.u32 %%p0, %%r3, %%r2; @%%p0 bra L_EF_RET;\n"
        "    div.u32 %%r6, %%r3, %%r1; rem.u32 %%r7, %%r3, %%r1;\n"
        "    mul.wide.u32 %%rd3, %%r6, 4; add.u64 %%rd3, %%rd2, %%rd3; ld.global.nc.u32 %%r6, [%%rd3];\n"
        "    mul.wide.u32 %%rd4, %%r6, %%r1; cvt.u64.u32 %%rd5, %%r7; add.u64 %%rd4, %%rd4, %%rd5;\n"
        "    shl.b64 %%rd4, %%rd4, 2; add.u64 %%rd4, %%rd1, %%rd4; ld.global.nc.f32 %%f0, [%%rd4];\n"
        "    mul.wide.u32 %%rd6, %%r3, 4; add.u64 %%rd6, %%rd0, %%rd6; st.global.f32 [%%rd6], %%f0;\n"
        "L_EF_RET: ret;\n}\n\n"

        /* 10. Token embedding backward: atomicAdd(dGW[toks[m], d], dY[m, d]) */
        ".visible .entry lat_emb_bwd_f32(.param .u64 p_gw, .param .u64 p_dy, .param .u64 p_toks, .param .u32 p_m, .param .u32 p_d)\n{\n"
        "    .reg .pred %%p0;\n"
        "    .reg .b32  %%r<8>;\n"
        "    .reg .b64  %%rd<7>;\n"
        "    .reg .f32  %%f<2>;\n"
        "    ld.param.u64 %%rd0, [p_gw]; ld.param.u64 %%rd1, [p_dy]; ld.param.u64 %%rd2, [p_toks];\n"
        "    ld.param.u32 %%r0, [p_m]; ld.param.u32 %%r1, [p_d];\n"
        "    mul.lo.u32 %%r2, %%r0, %%r1;\n"
        "    mov.u32 %%r3, %%ctaid.x; mov.u32 %%r4, %%ntid.x; mov.u32 %%r5, %%tid.x;\n"
        "    mad.lo.u32 %%r3, %%r3, %%r4, %%r5;\n"
        "    setp.ge.u32 %%p0, %%r3, %%r2; @%%p0 bra L_EB_RET;\n"
        "    div.u32 %%r6, %%r3, %%r1; rem.u32 %%r7, %%r3, %%r1;\n"
        "    mul.wide.u32 %%rd3, %%r6, 4; add.u64 %%rd3, %%rd2, %%rd3; ld.global.nc.u32 %%r6, [%%rd3];\n"
        "    mul.wide.u32 %%rd6, %%r3, 4; add.u64 %%rd6, %%rd1, %%rd6; ld.global.nc.f32 %%f0, [%%rd6];\n"
        "    mul.wide.u32 %%rd4, %%r6, %%r1; cvt.u64.u32 %%rd5, %%r7; add.u64 %%rd4, %%rd4, %%rd5;\n"
        "    shl.b64 %%rd4, %%rd4, 2; add.u64 %%rd4, %%rd0, %%rd4; atom.global.add.f32 %%f1, [%%rd4], %%f0;\n"
        "L_EB_RET: ret;\n}\n\n"

        /* 11. Linear combination: out[i] = a * A[i] + b * B[i] (U-Net skip & residual mixing) */
        ".visible .entry lat_axpby_f32(.param .u64 p_out, .param .u64 p_a, .param .u64 p_b, .param .f32 p_sa, .param .f32 p_sb, .param .u32 p_n)\n{\n"
        "    .reg .pred %%p0;\n"
        "    .reg .b32  %%r<4>;\n"
        "    .reg .b64  %%rd<7>;\n"
        "    .reg .f32  %%f<5>;\n"
        "    ld.param.u64 %%rd0, [p_out]; ld.param.u64 %%rd1, [p_a]; ld.param.u64 %%rd2, [p_b];\n"
        "    ld.param.f32 %%f0, [p_sa]; ld.param.f32 %%f1, [p_sb]; ld.param.u32 %%r0, [p_n];\n"
        "    mov.u32 %%r1, %%ctaid.x; mov.u32 %%r2, %%ntid.x; mov.u32 %%r3, %%tid.x;\n"
        "    mad.lo.u32 %%r1, %%r1, %%r2, %%r3;\n"
        "    setp.ge.u32 %%p0, %%r1, %%r0; @%%p0 bra L_AX_RET;\n"
        "    mul.wide.u32 %%rd3, %%r1, 4; add.u64 %%rd4, %%rd1, %%rd3; add.u64 %%rd5, %%rd2, %%rd3; add.u64 %%rd6, %%rd0, %%rd3;\n"
        "    ld.global.nc.f32 %%f2, [%%rd4]; ld.global.nc.f32 %%f3, [%%rd5];\n"
        "    mul.f32 %%f4, %%f0, %%f2; fma.rn.f32 %%f4, %%f1, %%f3, %%f4;\n"
        "    st.global.f32 [%%rd6], %%f4;\n"
        "L_AX_RET: ret;\n}\n\n"

        /* 12. In-place scale: x[i] *= s */
        ".visible .entry lat_scale_f32(.param .u64 p_x, .param .f32 p_s, .param .u32 p_n)\n{\n"
        "    .reg .pred %%p0;\n"
        "    .reg .b32  %%r<4>;\n"
        "    .reg .b64  %%rd<3>;\n"
        "    .reg .f32  %%f<2>;\n"
        "    ld.param.u64 %%rd0, [p_x]; ld.param.f32 %%f0, [p_s]; ld.param.u32 %%r0, [p_n];\n"
        "    mov.u32 %%r1, %%ctaid.x; mov.u32 %%r2, %%ntid.x; mov.u32 %%r3, %%tid.x;\n"
        "    mad.lo.u32 %%r1, %%r1, %%r2, %%r3;\n"
        "    setp.ge.u32 %%p0, %%r1, %%r0; @%%p0 bra L_SC_RET;\n"
        "    mul.wide.u32 %%rd1, %%r1, 4; add.u64 %%rd2, %%rd0, %%rd1;\n"
        "    ld.global.f32 %%f1, [%%rd2]; mul.f32 %%f1, %%f1, %%f0; st.global.f32 [%%rd2], %%f1;\n"
        "L_SC_RET: ret;\n}\n\n"

        /* 13. Sum of squares reduction: atomicAdd(out[0], sum(x^2)) */
        ".visible .entry lat_sumsq_f32(.param .u64 p_out, .param .u64 p_x, .param .u32 p_n)\n.reqntid 256, 1, 1\n{\n"
        "    .shared .align 4 .f32 smem[8];\n"
        "    .reg .pred %%p<4>;\n"
        "    .reg .b32  %%r<8>;\n"
        "    .reg .b64  %%rd<5>;\n"
        "    .reg .f32  %%f<4>;\n"
        "    ld.param.u64 %%rd0, [p_out]; ld.param.u64 %%rd1, [p_x]; ld.param.u32 %%r0, [p_n];\n"
        "    mov.u32 %%r1, %%ctaid.x; mov.u32 %%r2, %%ntid.x; mov.u32 %%r3, %%tid.x;\n"
        "    mad.lo.u32 %%r4, %%r1, %%r2, %%r3;\n"
        "    mov.f32 %%f0, 0f00000000;\n"
        "    setp.lt.u32 %%p0, %%r4, %%r0; @!%%p0 bra L_SS_RED;\n"
        "    mul.wide.u32 %%rd2, %%r4, 4; add.u64 %%rd2, %%rd1, %%rd2;\n"
        "    ld.global.nc.f32 %%f1, [%%rd2]; mul.f32 %%f0, %%f1, %%f1;\n"
        "L_SS_RED:\n"
        "    shfl.sync.bfly.b32 %%f2, %%f0, 16, 31, 0xffffffff; add.f32 %%f0, %%f0, %%f2;\n"
        "    shfl.sync.bfly.b32 %%f2, %%f0, 8,  31, 0xffffffff; add.f32 %%f0, %%f0, %%f2;\n"
        "    shfl.sync.bfly.b32 %%f2, %%f0, 4,  31, 0xffffffff; add.f32 %%f0, %%f0, %%f2;\n"
        "    shfl.sync.bfly.b32 %%f2, %%f0, 2,  31, 0xffffffff; add.f32 %%f0, %%f0, %%f2;\n"
        "    shfl.sync.bfly.b32 %%f2, %%f0, 1,  31, 0xffffffff; add.f32 %%f0, %%f0, %%f2;\n"
        "    and.b32 %%r5, %%r3, 31; shr.u32 %%r6, %%r3, 5; mov.u64 %%rd3, smem;\n"
        "    setp.eq.u32 %%p1, %%r5, 0; mul.wide.u32 %%rd4, %%r6, 4; add.u64 %%rd4, %%rd3, %%rd4;\n"
        "    @%%p1 st.shared.f32 [%%rd4], %%f0;\n"
        "    bar.sync 0;\n"
        "    setp.eq.u32 %%p2, %%r6, 0; @!%%p2 bra L_SS_RET;\n"
        "    setp.lt.u32 %%p3, %%r5, 8; mov.f32 %%f0, 0f00000000;\n"
        "    mul.wide.u32 %%rd4, %%r5, 4; add.u64 %%rd4, %%rd3, %%rd4;\n"
        "    @%%p3 ld.shared.f32 %%f0, [%%rd4];\n"
        "    shfl.sync.bfly.b32 %%f2, %%f0, 4, 31, 0xffffffff; add.f32 %%f0, %%f0, %%f2;\n"
        "    shfl.sync.bfly.b32 %%f2, %%f0, 2, 31, 0xffffffff; add.f32 %%f0, %%f0, %%f2;\n"
        "    shfl.sync.bfly.b32 %%f2, %%f0, 1, 31, 0xffffffff; add.f32 %%f0, %%f0, %%f2;\n"
        "    setp.eq.u32 %%p3, %%r3, 0; @%%p3 atom.global.add.f32 %%f3, [%%rd0], %%f0;\n"
        "L_SS_RET: ret;\n}\n\n"

        /* 14. Production Decoupled AdamW Update (beta1, beta2, bias correction, eps=1e-8) */
        ".visible .entry lat_adamw_update_f32(\n"
        "    .param .u64 p_w, .param .u64 p_g, .param .u64 p_m, .param .u64 p_v,\n"
        "    .param .f32 p_lr, .param .f32 p_wd, .param .f32 p_b1, .param .f32 p_b2,\n"
        "    .param .f32 p_ibc1, .param .f32 p_ibc2, .param .u32 p_n\n"
        ")\n{\n"
        "    .reg .pred %%p0;\n"
        "    .reg .b32  %%r<4>;\n"
        "    .reg .b64  %%rd<9>;\n"
        "    .reg .f32  %%f<16>;\n"
        "    ld.param.u64 %%rd0, [p_w]; ld.param.u64 %%rd1, [p_g];\n"
        "    ld.param.u64 %%rd2, [p_m]; ld.param.u64 %%rd3, [p_v];\n"
        "    ld.param.f32 %%f0, [p_lr]; ld.param.f32 %%f1, [p_wd];\n"
        "    ld.param.f32 %%f2, [p_b1]; ld.param.f32 %%f3, [p_b2];\n"
        "    ld.param.f32 %%f4, [p_ibc1]; ld.param.f32 %%f5, [p_ibc2];\n"
        "    ld.param.u32 %%r0, [p_n];\n"
        "    mov.u32 %%r1, %%ctaid.x; mov.u32 %%r2, %%ntid.x; mov.u32 %%r3, %%tid.x;\n"
        "    mad.lo.u32 %%r1, %%r1, %%r2, %%r3;\n"
        "    setp.ge.u32 %%p0, %%r1, %%r0; @%%p0 bra L_AW_RET;\n"
        "    mul.wide.u32 %%rd4, %%r1, 4;\n"
        "    add.u64 %%rd5, %%rd0, %%rd4; add.u64 %%rd6, %%rd1, %%rd4;\n"
        "    add.u64 %%rd7, %%rd2, %%rd4; add.u64 %%rd8, %%rd3, %%rd4;\n"
        "    ld.global.f32 %%f6, [%%rd5]; ld.global.nc.f32 %%f7, [%%rd6];\n"
        "    ld.global.f32 %%f8, [%%rd7]; ld.global.f32 %%f9, [%%rd8];\n"
        "    /* m = b1*m + (1-b1)*g */\n"
        "    mov.f32 %%f10, 0f3F800000; sub.f32 %%f11, %%f10, %%f2;\n"
        "    mul.f32 %%f8, %%f2, %%f8; fma.rn.f32 %%f8, %%f11, %%f7, %%f8;\n"
        "    st.global.f32 [%%rd7], %%f8;\n"
        "    /* v = b2*v + (1-b2)*g*g */\n"
        "    sub.f32 %%f11, %%f10, %%f3; mul.f32 %%f12, %%f7, %%f7;\n"
        "    mul.f32 %%f9, %%f3, %%f9; fma.rn.f32 %%f9, %%f11, %%f12, %%f9;\n"
        "    st.global.f32 [%%rd8], %%f9;\n"
        "    /* decoupled weight decay: w = w * (1 - lr*wd) */\n"
        "    mul.f32 %%f13, %%f0, %%f1; sub.f32 %%f13, %%f10, %%f13; mul.f32 %%f6, %%f6, %%f13;\n"
        "    /* w -= lr * (m * ibc1) / (sqrt(v * ibc2) + 1e-8) */\n"
        "    mul.f32 %%f14, %%f8, %%f4; mul.f32 %%f15, %%f9, %%f5;\n"
        "    sqrt.approx.f32 %%f15, %%f15; add.f32 %%f15, %%f15, 0f322BCC77;\n"
        "    div.approx.f32 %%f14, %%f14, %%f15;\n"
        "    neg.f32 %%f13, %%f0; fma.rn.f32 %%f6, %%f13, %%f14, %%f6;\n"
        "    st.global.f32 [%%rd5], %%f6;\n"
        "L_AW_RET: ret;\n}\n\n"

        /* 15. Fused GQA Split + QK-RMSNorm + RoPE + [B,S,H,64]->[B*H,S,64] BF16 (hd=64, 1 warp/head) */
        ".visible .entry lat_qkv_prep_bf16(\n"
        "    .param .u64 p_q, .param .u64 p_k, .param .u64 p_v, .param .u64 p_qkv,\n"
        "    .param .u64 p_qnw, .param .u64 p_knw, .param .u64 p_cs,\n"
        "    .param .u32 p_s, .param .u32 p_nh, .param .u32 p_nkv\n"
        ")\n{\n"
        "    .reg .pred %%p0;\n"
        "    .reg .b16  %%rs<4>;\n"
        "    .reg .b32  %%r<20>;\n"
        "    .reg .b64  %%rd<14>;\n"
        "    .reg .f32  %%f<16>;\n"
        "    ld.param.u64 %%rd0, [p_q]; ld.param.u64 %%rd1, [p_k]; ld.param.u64 %%rd2, [p_v];\n"
        "    ld.param.u64 %%rd3, [p_qkv]; ld.param.u64 %%rd4, [p_qnw]; ld.param.u64 %%rd5, [p_knw];\n"
        "    ld.param.u64 %%rd6, [p_cs];\n"
        "    ld.param.u32 %%r0, [p_s]; ld.param.u32 %%r1, [p_nh]; ld.param.u32 %%r2, [p_nkv];\n"
        "    mov.u32 %%r3, %%tid.x;\n"       /* lane 0..31 -> dims lane and lane+32 */
        "    mov.u32 %%r4, %%ctaid.x;\n"     /* bs_idx = b * S + s */
        "    mov.u32 %%r5, %%ctaid.y;\n"     /* h = 0..nh-1 */
        "    div.u32 %%r6, %%r4, %%r0;\n"    /* b */
        "    rem.u32 %%r7, %%r4, %%r0;\n"    /* s */
        "    div.u32 %%r8, %%r1, %%r2;\n"    /* n_rep = nh / nkv */
        "    div.u32 %%r9, %%r5, %%r8;\n"    /* kvh = h / n_rep */
        "    shl.b32 %%r10, %%r2, 1; add.u32 %%r10, %%r10, %%r1; shl.b32 %%r10, %%r10, 6;\n" /* QKV = (nh+2*nkv)*64 */
        "    /* Load cos, sin for (s, lane) from p_cs: cos[S,32] then sin[S,32] */\n"
        "    shl.b32 %%r11, %%r7, 5; add.u32 %%r11, %%r11, %%r3;\n"
        "    mul.wide.u32 %%rd7, %%r11, 4; add.u64 %%rd8, %%rd6, %%rd7; ld.global.nc.f32 %%f14, [%%rd8];\n" /* cos */
        "    shl.b32 %%r12, %%r0, 5; add.u32 %%r11, %%r11, %%r12;\n"
        "    mul.wide.u32 %%rd7, %%r11, 4; add.u64 %%rd8, %%rd6, %%rd7; ld.global.nc.f32 %%f15, [%%rd8];\n" /* sin */
        "    /* Output base offset for [b*nh + h, s, :] in bf16 */\n"
        "    mad.lo.u32 %%r13, %%r6, %%r1, %%r5; mad.lo.u32 %%r13, %%r13, %%r0, %%r7; shl.b32 %%r13, %%r13, 6;\n"
        "    add.u32 %%r14, %%r13, %%r3; mul.wide.u32 %%rd9, %%r14, 2;\n" /* byte off for lane */
        "    /* QKV row base: bs_idx * QKV */\n"
        "    mul.wide.u32 %%rd10, %%r4, %%r10;\n"
        "    /* --- Q: RMSNorm + RoPE -> dQ_b --- */\n"
        "    shl.b32 %%r15, %%r5, 6; add.u32 %%r15, %%r15, %%r3;\n"
        "    cvt.u64.u32 %%rd7, %%r15; add.u64 %%rd7, %%rd10, %%rd7; shl.b64 %%rd7, %%rd7, 2; add.u64 %%rd7, %%rd3, %%rd7;\n"
        "    ld.global.nc.f32 %%f0, [%%rd7]; ld.global.nc.f32 %%f1, [%%rd7 + 128];\n"
        "    mul.f32 %%f2, %%f0, %%f0; fma.rn.f32 %%f2, %%f1, %%f1, %%f2;\n"
        "    shfl.sync.bfly.b32 %%f3, %%f2, 16, 31, 0xffffffff; add.f32 %%f2, %%f2, %%f3;\n"
        "    shfl.sync.bfly.b32 %%f3, %%f2, 8,  31, 0xffffffff; add.f32 %%f2, %%f2, %%f3;\n"
        "    shfl.sync.bfly.b32 %%f3, %%f2, 4,  31, 0xffffffff; add.f32 %%f2, %%f2, %%f3;\n"
        "    shfl.sync.bfly.b32 %%f3, %%f2, 2,  31, 0xffffffff; add.f32 %%f2, %%f2, %%f3;\n"
        "    shfl.sync.bfly.b32 %%f3, %%f2, 1,  31, 0xffffffff; add.f32 %%f2, %%f2, %%f3;\n"
        "    mul.f32 %%f2, %%f2, 0f3C800000; add.f32 %%f2, %%f2, 0f358637BD; rsqrt.approx.f32 %%f2, %%f2;\n"
        "    mul.wide.u32 %%rd8, %%r3, 4; add.u64 %%rd11, %%rd4, %%rd8;\n"
        "    ld.global.nc.f32 %%f4, [%%rd11]; ld.global.nc.f32 %%f5, [%%rd11 + 128];\n"
        "    mul.f32 %%f0, %%f0, %%f2; mul.f32 %%f0, %%f0, %%f4;\n"
        "    mul.f32 %%f1, %%f1, %%f2; mul.f32 %%f1, %%f1, %%f5;\n"
        "    mul.f32 %%f6, %%f0, %%f14; neg.f32 %%f7, %%f15; fma.rn.f32 %%f6, %%f1, %%f7, %%f6;\n" /* q0*c - q1*s */
        "    mul.f32 %%f8, %%f0, %%f15; fma.rn.f32 %%f8, %%f1, %%f14, %%f8;\n"                      /* q0*s + q1*c */
        /* NaN-safe RNE FP32->BF16: force canonical BF16 qNaN (0x7FC0) so NaN payloads like 0x7FFFFFFF cannot round to -0.0 */
        "    mov.b16 %%rs2, 0x7FC0;\n"
        "    mov.b32 %%r16, %%f6; and.b32 %%r18, %%r16, 0x7FFFFFFF; setp.gt.u32 %%p0, %%r18, 0x7F800000;\n"
        "    shr.u32 %%r17, %%r16, 16; and.b32 %%r17, %%r17, 1; add.u32 %%r17, %%r17, 0x7FFF; add.u32 %%r16, %%r16, %%r17; shr.u32 %%r16, %%r16, 16; cvt.u16.u32 %%rs0, %%r16; selp.b16 %%rs0, %%rs2, %%rs0, %%p0;\n"
        "    mov.b32 %%r16, %%f8; and.b32 %%r18, %%r16, 0x7FFFFFFF; setp.gt.u32 %%p0, %%r18, 0x7F800000;\n"
        "    shr.u32 %%r17, %%r16, 16; and.b32 %%r17, %%r17, 1; add.u32 %%r17, %%r17, 0x7FFF; add.u32 %%r16, %%r16, %%r17; shr.u32 %%r16, %%r16, 16; cvt.u16.u32 %%rs1, %%r16; selp.b16 %%rs1, %%rs2, %%rs1, %%p0;\n"
        "    add.u64 %%rd12, %%rd0, %%rd9; st.global.u16 [%%rd12], %%rs0; st.global.u16 [%%rd12 + 64], %%rs1;\n"
        "    /* --- K: RMSNorm + RoPE -> dK_b (replicated across n_rep!) --- */\n"
        "    add.u32 %%r15, %%r1, %%r9; shl.b32 %%r15, %%r15, 6; add.u32 %%r15, %%r15, %%r3;\n"
        "    cvt.u64.u32 %%rd7, %%r15; add.u64 %%rd7, %%rd10, %%rd7; shl.b64 %%rd7, %%rd7, 2; add.u64 %%rd7, %%rd3, %%rd7;\n"
        "    ld.global.nc.f32 %%f0, [%%rd7]; ld.global.nc.f32 %%f1, [%%rd7 + 128];\n"
        "    mul.f32 %%f2, %%f0, %%f0; fma.rn.f32 %%f2, %%f1, %%f1, %%f2;\n"
        "    shfl.sync.bfly.b32 %%f3, %%f2, 16, 31, 0xffffffff; add.f32 %%f2, %%f2, %%f3;\n"
        "    shfl.sync.bfly.b32 %%f3, %%f2, 8,  31, 0xffffffff; add.f32 %%f2, %%f2, %%f3;\n"
        "    shfl.sync.bfly.b32 %%f3, %%f2, 4,  31, 0xffffffff; add.f32 %%f2, %%f2, %%f3;\n"
        "    shfl.sync.bfly.b32 %%f3, %%f2, 2,  31, 0xffffffff; add.f32 %%f2, %%f2, %%f3;\n"
        "    shfl.sync.bfly.b32 %%f3, %%f2, 1,  31, 0xffffffff; add.f32 %%f2, %%f2, %%f3;\n"
        "    mul.f32 %%f2, %%f2, 0f3C800000; add.f32 %%f2, %%f2, 0f358637BD; rsqrt.approx.f32 %%f2, %%f2;\n"
        "    add.u64 %%rd11, %%rd5, %%rd8;\n"
        "    ld.global.nc.f32 %%f4, [%%rd11]; ld.global.nc.f32 %%f5, [%%rd11 + 128];\n"
        "    mul.f32 %%f0, %%f0, %%f2; mul.f32 %%f0, %%f0, %%f4;\n"
        "    mul.f32 %%f1, %%f1, %%f2; mul.f32 %%f1, %%f1, %%f5;\n"
        "    mul.f32 %%f6, %%f0, %%f14; neg.f32 %%f7, %%f15; fma.rn.f32 %%f6, %%f1, %%f7, %%f6;\n"
        "    mul.f32 %%f8, %%f0, %%f15; fma.rn.f32 %%f8, %%f1, %%f14, %%f8;\n"
        "    mov.b32 %%r16, %%f6; and.b32 %%r18, %%r16, 0x7FFFFFFF; setp.gt.u32 %%p0, %%r18, 0x7F800000;\n"
        "    shr.u32 %%r17, %%r16, 16; and.b32 %%r17, %%r17, 1; add.u32 %%r17, %%r17, 0x7FFF; add.u32 %%r16, %%r16, %%r17; shr.u32 %%r16, %%r16, 16; cvt.u16.u32 %%rs0, %%r16; selp.b16 %%rs0, %%rs2, %%rs0, %%p0;\n"
        "    mov.b32 %%r16, %%f8; and.b32 %%r18, %%r16, 0x7FFFFFFF; setp.gt.u32 %%p0, %%r18, 0x7F800000;\n"
        "    shr.u32 %%r17, %%r16, 16; and.b32 %%r17, %%r17, 1; add.u32 %%r17, %%r17, 0x7FFF; add.u32 %%r16, %%r16, %%r17; shr.u32 %%r16, %%r16, 16; cvt.u16.u32 %%rs1, %%r16; selp.b16 %%rs1, %%rs2, %%rs1, %%p0;\n"
        "    add.u64 %%rd12, %%rd1, %%rd9; st.global.u16 [%%rd12], %%rs0; st.global.u16 [%%rd12 + 64], %%rs1;\n"
        "    /* --- V: copy -> dV_b (replicated across n_rep!) --- */\n"
        "    add.u32 %%r15, %%r1, %%r2; add.u32 %%r15, %%r15, %%r9; shl.b32 %%r15, %%r15, 6; add.u32 %%r15, %%r15, %%r3;\n"
        "    cvt.u64.u32 %%rd7, %%r15; add.u64 %%rd7, %%rd10, %%rd7; shl.b64 %%rd7, %%rd7, 2; add.u64 %%rd7, %%rd3, %%rd7;\n"
        "    ld.global.nc.u32 %%r16, [%%rd7]; and.b32 %%r18, %%r16, 0x7FFFFFFF; setp.gt.u32 %%p0, %%r18, 0x7F800000;\n"
        "    shr.u32 %%r17, %%r16, 16; and.b32 %%r17, %%r17, 1; add.u32 %%r17, %%r17, 0x7FFF; add.u32 %%r16, %%r16, %%r17; shr.u32 %%r16, %%r16, 16; cvt.u16.u32 %%rs0, %%r16; selp.b16 %%rs0, %%rs2, %%rs0, %%p0;\n"
        "    ld.global.nc.u32 %%r16, [%%rd7 + 128]; and.b32 %%r18, %%r16, 0x7FFFFFFF; setp.gt.u32 %%p0, %%r18, 0x7F800000;\n"
        "    shr.u32 %%r17, %%r16, 16; and.b32 %%r17, %%r17, 1; add.u32 %%r17, %%r17, 0x7FFF; add.u32 %%r16, %%r16, %%r17; shr.u32 %%r16, %%r16, 16; cvt.u16.u32 %%rs1, %%r16; selp.b16 %%rs1, %%rs2, %%rs1, %%p0;\n"
        "    add.u64 %%rd12, %%rd2, %%rd9; st.global.u16 [%%rd12], %%rs0; st.global.u16 [%%rd12 + 64], %%rs1;\n"
        "    ret;\n}\n\n"

        /* 16. Transpose attention output [B, H, S, 64] <-> [B, S, H, 64] FP32 (dir=0: fwd, dir=1: bwd) */
        ".visible .entry lat_attn_tr_f32(.param .u64 p_out, .param .u64 p_in, .param .u32 p_b, .param .u32 p_s, .param .u32 p_h, .param .u32 p_dir)\n{\n"
        "    .reg .pred %%p<2>;\n"
        "    .reg .b32  %%r<14>;\n"
        "    .reg .b64  %%rd<6>;\n"
        "    .reg .f32  %%f0;\n"
        "    ld.param.u64 %%rd0, [p_out]; ld.param.u64 %%rd1, [p_in];\n"
        "    ld.param.u32 %%r0, [p_b]; ld.param.u32 %%r1, [p_s]; ld.param.u32 %%r2, [p_h]; ld.param.u32 %%r3, [p_dir];\n"
        "    mul.lo.u32 %%r4, %%r0, %%r1; mul.lo.u32 %%r4, %%r4, %%r2; shl.b32 %%r4, %%r4, 6;\n"
        "    mov.u32 %%r5, %%ctaid.x; mov.u32 %%r6, %%ntid.x; mov.u32 %%r7, %%tid.x;\n"
        "    mad.lo.u32 %%r5, %%r5, %%r6, %%r7;\n"
        "    setp.ge.u32 %%p0, %%r5, %%r4; @%%p0 bra L_AT_RET;\n"
        "    and.b32 %%r8, %%r5, 63; shr.u32 %%r9, %%r5, 6;\n" /* d, idx = ((b*h+hi)*s + si) */
        "    rem.u32 %%r10, %%r9, %%r1; div.u32 %%r9, %%r9, %%r1;\n" /* si */
        "    rem.u32 %%r11, %%r9, %%r2; div.u32 %%r12, %%r9, %%r2;\n" /* hi, bi */
        "    /* bshd = ((bi*S + si)*H + hi)*64 + d */\n"
        "    mad.lo.u32 %%r13, %%r12, %%r1, %%r10; mad.lo.u32 %%r13, %%r13, %%r2, %%r11;\n"
        "    shl.b32 %%r13, %%r13, 6; add.u32 %%r13, %%r13, %%r8;\n"
        "    mul.wide.u32 %%rd2, %%r5, 4; mul.wide.u32 %%rd3, %%r13, 4;\n"
        "    setp.eq.u32 %%p1, %%r3, 0;\n"
        "    @!%%p1 bra L_AT_BWD;\n"
        "    add.u64 %%rd4, %%rd1, %%rd2; add.u64 %%rd5, %%rd0, %%rd3;\n"
        "    ld.global.nc.f32 %%f0, [%%rd4]; st.global.f32 [%%rd5], %%f0; ret;\n"
        "L_AT_BWD:\n"
        "    add.u64 %%rd4, %%rd1, %%rd3; add.u64 %%rd5, %%rd0, %%rd2;\n"
        "    ld.global.nc.f32 %%f0, [%%rd4]; st.global.f32 [%%rd5], %%f0;\n"
        "L_AT_RET: ret;\n}\n\n"

        /* 17a. Exact Causal FlashAttention-2 Backward Part 1: dQ + save (m_i, inv_l_i, D_i) (ZERO atomics!) */
        ".visible .entry lat_fab_dq_bf16(\n"
        "    .param .u64 p_dq, .param .u64 p_lse,\n"
        "    .param .u64 p_q,  .param .u64 p_k,  .param .u64 p_v,\n"
        "    .param .u64 p_o,  .param .u64 p_do, .param .u32 p_s\n"
        ")\n{\n"
        "    .reg .pred %%p<2>;\n"
        "    .reg .b16  %%rs<4>;\n"
        "    .reg .b32  %%r<14>;\n"
        "    .reg .b64  %%rd<16>;\n"
        "    .reg .f32  %%f<24>;\n"
        "    ld.param.u64 %%rd0, [p_dq]; ld.param.u64 %%rd1, [p_lse];\n"
        "    ld.param.u64 %%rd3, [p_q];  ld.param.u64 %%rd4, [p_k];  ld.param.u64 %%rd5, [p_v];\n"
        "    ld.param.u64 %%rd6, [p_o];  ld.param.u64 %%rd7, [p_do]; ld.param.u32 %%r0, [p_s];\n"
        "    mov.u32 %%r1, %%tid.x; and.b32 %%r2, %%r1, 31; shr.u32 %%r3, %%r1, 5;\n"
        "    mov.u32 %%r4, %%ctaid.x; shl.b32 %%r4, %%r4, 2; add.u32 %%r4, %%r4, %%r3;\n" /* q_i */
        "    setp.ge.u32 %%p0, %%r4, %%r0; @%%p0 bra L_FDQ_RET;\n"
        "    mov.u32 %%r5, %%ctaid.y;\n" /* bh */
        "    mul.lo.u32 %%r6, %%r5, %%r0; shl.b32 %%r6, %%r6, 6;\n"
        "    mul.wide.u32 %%rd8, %%r6, 2; mul.wide.u32 %%rd9, %%r6, 4;\n"
        "    add.u64 %%rd3, %%rd3, %%rd8; add.u64 %%rd4, %%rd4, %%rd8; add.u64 %%rd5, %%rd5, %%rd8;\n"
        "    add.u64 %%rd0, %%rd0, %%rd9; add.u64 %%rd6, %%rd6, %%rd9; add.u64 %%rd7, %%rd7, %%rd9;\n"
        "    shl.b32 %%r7, %%r4, 6; add.u32 %%r7, %%r7, %%r2;\n"
        "    mul.wide.u32 %%rd10, %%r7, 2; add.u64 %%rd11, %%rd3, %%rd10;\n"
        "    ld.global.nc.u16 %%rs0, [%%rd11]; ld.global.nc.u16 %%rs1, [%%rd11 + 64];\n"
        "    cvt.u32.u16 %%r8, %%rs0; shl.b32 %%r8, %%r8, 16; mov.b32 %%f0, %%r8;\n"
        "    cvt.u32.u16 %%r8, %%rs1; shl.b32 %%r8, %%r8, 16; mov.b32 %%f1, %%r8;\n"
        "    mul.wide.u32 %%rd10, %%r7, 4;\n"
        "    add.u64 %%rd11, %%rd6, %%rd10; ld.global.nc.f32 %%f2, [%%rd11]; ld.global.nc.f32 %%f3, [%%rd11 + 128];\n"
        "    add.u64 %%rd11, %%rd7, %%rd10; ld.global.nc.f32 %%f4, [%%rd11]; ld.global.nc.f32 %%f5, [%%rd11 + 128];\n"
        "    mul.f32 %%f6, %%f2, %%f4; fma.rn.f32 %%f6, %%f3, %%f5, %%f6;\n"
        "    shfl.sync.bfly.b32 %%f7, %%f6, 16, 31, 0xffffffff; add.f32 %%f6, %%f6, %%f7;\n"
        "    shfl.sync.bfly.b32 %%f7, %%f6, 8,  31, 0xffffffff; add.f32 %%f6, %%f6, %%f7;\n"
        "    shfl.sync.bfly.b32 %%f7, %%f6, 4,  31, 0xffffffff; add.f32 %%f6, %%f6, %%f7;\n"
        "    shfl.sync.bfly.b32 %%f7, %%f6, 2,  31, 0xffffffff; add.f32 %%f6, %%f6, %%f7;\n"
        "    shfl.sync.bfly.b32 %%f7, %%f6, 1,  31, 0xffffffff; add.f32 %%f6, %%f6, %%f7;\n"
        "    mov.f32 %%f8, 0fFF7FFFFF; mov.f32 %%f9, 0f00000000; mov.u32 %%r9, 0;\n"
        "L_FDQ_P1:\n"
        "    setp.gt.u32 %%p1, %%r9, %%r4; @%%p1 bra L_FDQ_P2_INIT;\n"
        "    shl.b32 %%r10, %%r9, 6; add.u32 %%r10, %%r10, %%r2; mul.wide.u32 %%rd12, %%r10, 2; add.u64 %%rd12, %%rd4, %%rd12;\n"
        "    ld.global.nc.u16 %%rs0, [%%rd12]; ld.global.nc.u16 %%rs1, [%%rd12 + 64];\n"
        "    cvt.u32.u16 %%r8, %%rs0; shl.b32 %%r8, %%r8, 16; mov.b32 %%f10, %%r8;\n"
        "    cvt.u32.u16 %%r8, %%rs1; shl.b32 %%r8, %%r8, 16; mov.b32 %%f11, %%r8;\n"
        "    mul.f32 %%f12, %%f0, %%f10; fma.rn.f32 %%f12, %%f1, %%f11, %%f12;\n"
        "    shfl.sync.bfly.b32 %%f13, %%f12, 16, 31, 0xffffffff; add.f32 %%f12, %%f12, %%f13;\n"
        "    shfl.sync.bfly.b32 %%f13, %%f12, 8,  31, 0xffffffff; add.f32 %%f12, %%f12, %%f13;\n"
        "    shfl.sync.bfly.b32 %%f13, %%f12, 4,  31, 0xffffffff; add.f32 %%f12, %%f12, %%f13;\n"
        "    shfl.sync.bfly.b32 %%f13, %%f12, 2,  31, 0xffffffff; add.f32 %%f12, %%f12, %%f13;\n"
        "    shfl.sync.bfly.b32 %%f13, %%f12, 1,  31, 0xffffffff; add.f32 %%f12, %%f12, %%f13;\n"
        "    mul.f32 %%f12, %%f12, 0f3E000000; max.f32 %%f14, %%f8, %%f12;\n"
        "    sub.f32 %%f15, %%f8, %%f14; mul.f32 %%f15, %%f15, 0f3FB8AA3B; ex2.approx.f32 %%f15, %%f15;\n"
        "    sub.f32 %%f16, %%f12, %%f14; mul.f32 %%f16, %%f16, 0f3FB8AA3B; ex2.approx.f32 %%f16, %%f16;\n"
        "    fma.rn.f32 %%f9, %%f9, %%f15, %%f16; mov.f32 %%f8, %%f14;\n"
        "    add.u32 %%r9, %%r9, 1; bra L_FDQ_P1;\n"
        "L_FDQ_P2_INIT:\n"
        "    rcp.approx.f32 %%f9, %%f9;\n"
        "    /* Save (m_i, inv_l_i, D_i) to p_lse[(bh*S + q_i)*3 + 0..2] */\n"
        "    setp.eq.u32 %%p1, %%r2, 0; @!%%p1 bra L_FDQ_P2_GO;\n"
        "    mad.lo.u32 %%r11, %%r5, %%r0, %%r4; mul.lo.u32 %%r11, %%r11, 3;\n"
        "    mul.wide.u32 %%rd14, %%r11, 4; add.u64 %%rd14, %%rd1, %%rd14;\n"
        "    st.global.f32 [%%rd14], %%f8; st.global.f32 [%%rd14 + 4], %%f9; st.global.f32 [%%rd14 + 8], %%f6;\n"
        "L_FDQ_P2_GO:\n"
        "    mov.f32 %%f17, 0f00000000; mov.f32 %%f18, 0f00000000; mov.u32 %%r9, 0;\n"
        "L_FDQ_P2:\n"
        "    setp.gt.u32 %%p1, %%r9, %%r4; @%%p1 bra L_FDQ_STQ;\n"
        "    shl.b32 %%r10, %%r9, 6; add.u32 %%r10, %%r10, %%r2; mul.wide.u32 %%rd12, %%r10, 2;\n"
        "    add.u64 %%rd13, %%rd4, %%rd12; ld.global.nc.u16 %%rs0, [%%rd13]; ld.global.nc.u16 %%rs1, [%%rd13 + 64];\n"
        "    cvt.u32.u16 %%r8, %%rs0; shl.b32 %%r8, %%r8, 16; mov.b32 %%f10, %%r8;\n"
        "    cvt.u32.u16 %%r8, %%rs1; shl.b32 %%r8, %%r8, 16; mov.b32 %%f11, %%r8;\n"
        "    add.u64 %%rd13, %%rd5, %%rd12; ld.global.nc.u16 %%rs2, [%%rd13]; ld.global.nc.u16 %%rs3, [%%rd13 + 64];\n"
        "    cvt.u32.u16 %%r8, %%rs2; shl.b32 %%r8, %%r8, 16; mov.b32 %%f19, %%r8;\n"
        "    cvt.u32.u16 %%r8, %%rs3; shl.b32 %%r8, %%r8, 16; mov.b32 %%f20, %%r8;\n"
        "    mul.f32 %%f12, %%f0, %%f10; fma.rn.f32 %%f12, %%f1, %%f11, %%f12;\n"
        "    shfl.sync.bfly.b32 %%f13, %%f12, 16, 31, 0xffffffff; add.f32 %%f12, %%f12, %%f13;\n"
        "    shfl.sync.bfly.b32 %%f13, %%f12, 8,  31, 0xffffffff; add.f32 %%f12, %%f12, %%f13;\n"
        "    shfl.sync.bfly.b32 %%f13, %%f12, 4,  31, 0xffffffff; add.f32 %%f12, %%f12, %%f13;\n"
        "    shfl.sync.bfly.b32 %%f13, %%f12, 2,  31, 0xffffffff; add.f32 %%f12, %%f12, %%f13;\n"
        "    shfl.sync.bfly.b32 %%f13, %%f12, 1,  31, 0xffffffff; add.f32 %%f12, %%f12, %%f13;\n"
        "    mul.f32 %%f12, %%f12, 0f3E000000; sub.f32 %%f12, %%f12, %%f8;\n"
        "    mul.f32 %%f12, %%f12, 0f3FB8AA3B; ex2.approx.f32 %%f12, %%f12; mul.f32 %%f12, %%f12, %%f9;\n"
        "    mul.f32 %%f21, %%f4, %%f19; fma.rn.f32 %%f21, %%f5, %%f20, %%f21;\n"
        "    shfl.sync.bfly.b32 %%f13, %%f21, 16, 31, 0xffffffff; add.f32 %%f21, %%f21, %%f13;\n"
        "    shfl.sync.bfly.b32 %%f13, %%f21, 8,  31, 0xffffffff; add.f32 %%f21, %%f21, %%f13;\n"
        "    shfl.sync.bfly.b32 %%f13, %%f21, 4,  31, 0xffffffff; add.f32 %%f21, %%f21, %%f13;\n"
        "    shfl.sync.bfly.b32 %%f13, %%f21, 2,  31, 0xffffffff; add.f32 %%f21, %%f21, %%f13;\n"
        "    shfl.sync.bfly.b32 %%f13, %%f21, 1,  31, 0xffffffff; add.f32 %%f21, %%f21, %%f13;\n"
        "    sub.f32 %%f22, %%f21, %%f6; mul.f32 %%f22, %%f22, %%f12; mul.f32 %%f22, %%f22, 0f3E000000;\n"
        "    fma.rn.f32 %%f17, %%f22, %%f10, %%f17; fma.rn.f32 %%f18, %%f22, %%f11, %%f18;\n"
        "    add.u32 %%r9, %%r9, 1; bra L_FDQ_P2;\n"
        "L_FDQ_STQ:\n"
        "    add.u64 %%rd11, %%rd0, %%rd10; st.global.f32 [%%rd11], %%f17; st.global.f32 [%%rd11 + 128], %%f18;\n"
        "L_FDQ_RET: ret;\n}\n\n"

        /* 17b. Exact Causal FlashAttention-2 Backward Part 2: dK, dV in registers (1 pass, ZERO atomics!) */
        ".visible .entry lat_fab_dkv_bf16(\n"
        "    .param .u64 p_dk, .param .u64 p_dv, .param .u64 p_lse,\n"
        "    .param .u64 p_q,  .param .u64 p_k,  .param .u64 p_v,\n"
        "    .param .u64 p_do, .param .u32 p_s\n"
        ")\n{\n"
        "    .reg .pred %%p<2>;\n"
        "    .reg .b16  %%rs<4>;\n"
        "    .reg .b32  %%r<14>;\n"
        "    .reg .b64  %%rd<16>;\n"
        "    .reg .f32  %%f<22>;\n"
        "    ld.param.u64 %%rd0, [p_dk]; ld.param.u64 %%rd1, [p_dv]; ld.param.u64 %%rd2, [p_lse];\n"
        "    ld.param.u64 %%rd3, [p_q];  ld.param.u64 %%rd4, [p_k];  ld.param.u64 %%rd5, [p_v];\n"
        "    ld.param.u64 %%rd6, [p_do]; ld.param.u32 %%r0, [p_s];\n"
        "    mov.u32 %%r1, %%tid.x; and.b32 %%r2, %%r1, 31; shr.u32 %%r3, %%r1, 5;\n"
        "    mov.u32 %%r4, %%ctaid.x; shl.b32 %%r4, %%r4, 2; add.u32 %%r4, %%r4, %%r3;\n" /* k_j */
        "    setp.ge.u32 %%p0, %%r4, %%r0; @%%p0 bra L_FDKV_RET;\n"
        "    mov.u32 %%r5, %%ctaid.y;\n" /* bh */
        "    mul.lo.u32 %%r6, %%r5, %%r0;\n" /* bh * S */
        "    mul.lo.u32 %%r11, %%r6, 3; mul.wide.u32 %%rd7, %%r11, 4; add.u64 %%rd2, %%rd2, %%rd7;\n" /* lse[bh] */
        "    shl.b32 %%r6, %%r6, 6;\n"
        "    mul.wide.u32 %%rd8, %%r6, 2; mul.wide.u32 %%rd9, %%r6, 4;\n"
        "    add.u64 %%rd3, %%rd3, %%rd8; add.u64 %%rd4, %%rd4, %%rd8; add.u64 %%rd5, %%rd5, %%rd8;\n"
        "    add.u64 %%rd0, %%rd0, %%rd9; add.u64 %%rd1, %%rd1, %%rd9; add.u64 %%rd6, %%rd6, %%rd9;\n"
        "    /* Load K[k_j] (f0, f1) and V[k_j] (f2, f3) into registers ONCE */\n"
        "    shl.b32 %%r7, %%r4, 6; add.u32 %%r7, %%r7, %%r2; mul.wide.u32 %%rd10, %%r7, 2;\n"
        "    add.u64 %%rd11, %%rd4, %%rd10; ld.global.nc.u16 %%rs0, [%%rd11]; ld.global.nc.u16 %%rs1, [%%rd11 + 64];\n"
        "    cvt.u32.u16 %%r8, %%rs0; shl.b32 %%r8, %%r8, 16; mov.b32 %%f0, %%r8;\n"
        "    cvt.u32.u16 %%r8, %%rs1; shl.b32 %%r8, %%r8, 16; mov.b32 %%f1, %%r8;\n"
        "    add.u64 %%rd11, %%rd5, %%rd10; ld.global.nc.u16 %%rs2, [%%rd11]; ld.global.nc.u16 %%rs3, [%%rd11 + 64];\n"
        "    cvt.u32.u16 %%r8, %%rs2; shl.b32 %%r8, %%r8, 16; mov.b32 %%f2, %%r8;\n"
        "    cvt.u32.u16 %%r8, %%rs3; shl.b32 %%r8, %%r8, 16; mov.b32 %%f3, %%r8;\n"
        "    mov.f32 %%f4, 0f00000000; mov.f32 %%f5, 0f00000000;\n" /* dk0, dk1 */
        "    mov.f32 %%f6, 0f00000000; mov.f32 %%f7, 0f00000000;\n" /* dv0, dv1 */
        "    mov.u32 %%r9, %%r4;\n" /* q_i = k_j .. S-1 */
        "L_FDKV_LOOP:\n"
        "    setp.ge.u32 %%p1, %%r9, %%r0; @%%p1 bra L_FDKV_ST;\n"
        "    shl.b32 %%r10, %%r9, 6; add.u32 %%r10, %%r10, %%r2;\n"
        "    mul.wide.u32 %%rd12, %%r10, 2; add.u64 %%rd13, %%rd3, %%rd12;\n"
        "    ld.global.nc.u16 %%rs0, [%%rd13]; ld.global.nc.u16 %%rs1, [%%rd13 + 64];\n"
        "    cvt.u32.u16 %%r8, %%rs0; shl.b32 %%r8, %%r8, 16; mov.b32 %%f8, %%r8;\n"  /* q0 */
        "    cvt.u32.u16 %%r8, %%rs1; shl.b32 %%r8, %%r8, 16; mov.b32 %%f9, %%r8;\n"  /* q1 */
        "    mul.wide.u32 %%rd12, %%r10, 4; add.u64 %%rd13, %%rd6, %%rd12;\n"
        "    ld.global.nc.f32 %%f10, [%%rd13]; ld.global.nc.f32 %%f11, [%%rd13 + 128];\n" /* do0, do1 */
        "    mul.lo.u32 %%r12, %%r9, 3; mul.wide.u32 %%rd14, %%r12, 4; add.u64 %%rd14, %%rd2, %%rd14;\n"
        "    ld.global.nc.f32 %%f12, [%%rd14]; ld.global.nc.f32 %%f13, [%%rd14 + 4]; ld.global.nc.f32 %%f14, [%%rd14 + 8];\n" /* m, inv_l, D */
        "    mul.f32 %%f15, %%f8, %%f0; fma.rn.f32 %%f15, %%f9, %%f1, %%f15;\n"
        "    shfl.sync.bfly.b32 %%f16, %%f15, 16, 31, 0xffffffff; add.f32 %%f15, %%f15, %%f16;\n"
        "    shfl.sync.bfly.b32 %%f16, %%f15, 8,  31, 0xffffffff; add.f32 %%f15, %%f15, %%f16;\n"
        "    shfl.sync.bfly.b32 %%f16, %%f15, 4,  31, 0xffffffff; add.f32 %%f15, %%f15, %%f16;\n"
        "    shfl.sync.bfly.b32 %%f16, %%f15, 2,  31, 0xffffffff; add.f32 %%f15, %%f15, %%f16;\n"
        "    shfl.sync.bfly.b32 %%f16, %%f15, 1,  31, 0xffffffff; add.f32 %%f15, %%f15, %%f16;\n"
        "    mul.f32 %%f15, %%f15, 0f3E000000; sub.f32 %%f15, %%f15, %%f12;\n"
        "    mul.f32 %%f15, %%f15, 0f3FB8AA3B; ex2.approx.f32 %%f15, %%f15; mul.f32 %%f15, %%f15, %%f13;\n" /* p_ij */
        "    mul.f32 %%f17, %%f10, %%f2; fma.rn.f32 %%f17, %%f11, %%f3, %%f17;\n"
        "    shfl.sync.bfly.b32 %%f16, %%f17, 16, 31, 0xffffffff; add.f32 %%f17, %%f17, %%f16;\n"
        "    shfl.sync.bfly.b32 %%f16, %%f17, 8,  31, 0xffffffff; add.f32 %%f17, %%f17, %%f16;\n"
        "    shfl.sync.bfly.b32 %%f16, %%f17, 4,  31, 0xffffffff; add.f32 %%f17, %%f17, %%f16;\n"
        "    shfl.sync.bfly.b32 %%f16, %%f17, 2,  31, 0xffffffff; add.f32 %%f17, %%f17, %%f16;\n"
        "    shfl.sync.bfly.b32 %%f16, %%f17, 1,  31, 0xffffffff; add.f32 %%f17, %%f17, %%f16;\n"
        "    sub.f32 %%f18, %%f17, %%f14; mul.f32 %%f18, %%f18, %%f15; mul.f32 %%f18, %%f18, 0f3E000000;\n" /* ds_ij */
        "    fma.rn.f32 %%f4, %%f18, %%f8, %%f4;  fma.rn.f32 %%f5, %%f18, %%f9, %%f5;\n"
        "    fma.rn.f32 %%f6, %%f15, %%f10, %%f6; fma.rn.f32 %%f7, %%f15, %%f11, %%f7;\n"
        "    add.u32 %%r9, %%r9, 1; bra L_FDKV_LOOP;\n"
        "L_FDKV_ST:\n"
        "    mul.wide.u32 %%rd10, %%r7, 4;\n"
        "    add.u64 %%rd11, %%rd0, %%rd10; st.global.f32 [%%rd11], %%f4; st.global.f32 [%%rd11 + 128], %%f5;\n"
        "    add.u64 %%rd11, %%rd1, %%rd10; st.global.f32 [%%rd11], %%f6; st.global.f32 [%%rd11 + 128], %%f7;\n"
        "L_FDKV_RET: ret;\n}\n\n"

        /* 18. Fused Q Backward (inverse RoPE + Q-RMSNorm bwd -> dDQKV_Q + dGQnW, hd=64, 1 warp/head) */
        ".visible .entry lat_q_bwd_f32(\n"
        "    .param .u64 p_dqkv, .param .u64 p_gqnw, .param .u64 p_dq,\n"
        "    .param .u64 p_qkv,  .param .u64 p_qnw,  .param .u64 p_cs,\n"
        "    .param .u32 p_s, .param .u32 p_nh, .param .u32 p_qkv_dim\n"
        ")\n{\n"
        "    .reg .b32  %%r<14>;\n"
        "    .reg .b64  %%rd<12>;\n"
        "    .reg .f32  %%f<20>;\n"
        "    ld.param.u64 %%rd0, [p_dqkv]; ld.param.u64 %%rd1, [p_gqnw]; ld.param.u64 %%rd2, [p_dq];\n"
        "    ld.param.u64 %%rd3, [p_qkv];  ld.param.u64 %%rd4, [p_qnw];  ld.param.u64 %%rd5, [p_cs];\n"
        "    ld.param.u32 %%r0, [p_s]; ld.param.u32 %%r1, [p_nh]; ld.param.u32 %%r2, [p_qkv_dim];\n"
        "    mov.u32 %%r3, %%tid.x; mov.u32 %%r4, %%ctaid.x; mov.u32 %%r5, %%ctaid.y;\n"
        "    div.u32 %%r6, %%r4, %%r0; rem.u32 %%r7, %%r4, %%r0;\n" /* b, s */
        "    shl.b32 %%r8, %%r7, 5; add.u32 %%r8, %%r8, %%r3;\n"
        "    mul.wide.u32 %%rd6, %%r8, 4; add.u64 %%rd7, %%rd5, %%rd6; ld.global.nc.f32 %%f14, [%%rd7];\n" /* cos */
        "    shl.b32 %%r9, %%r0, 5; add.u32 %%r8, %%r8, %%r9;\n"
        "    mul.wide.u32 %%rd6, %%r8, 4; add.u64 %%rd7, %%rd5, %%rd6; ld.global.nc.f32 %%f15, [%%rd7];\n" /* sin */
        "    /* Load dQ[b*nh+h, s, lane/lane+32] */\n"
        "    mad.lo.u32 %%r10, %%r6, %%r1, %%r5; mad.lo.u32 %%r10, %%r10, %%r0, %%r7; shl.b32 %%r10, %%r10, 6; add.u32 %%r10, %%r10, %%r3;\n"
        "    mul.wide.u32 %%rd6, %%r10, 4; add.u64 %%rd7, %%rd2, %%rd6;\n"
        "    ld.global.nc.f32 %%f0, [%%rd7]; ld.global.nc.f32 %%f1, [%%rd7 + 128];\n"
        "    /* Inverse RoPE: dy0 = dq0*c + dq1*s, dy1 = -dq0*s + dq1*c */\n"
        "    mul.f32 %%f2, %%f0, %%f14; fma.rn.f32 %%f2, %%f1, %%f15, %%f2;\n"
        "    mul.f32 %%f3, %%f1, %%f14; neg.f32 %%f16, %%f15; fma.rn.f32 %%f3, %%f0, %%f16, %%f3;\n"
        "    /* Load pre-norm Q from p_qkv[bs, h*64 + lane/lane+32] */\n"
        "    mul.wide.u32 %%rd8, %%r4, %%r2; shl.b32 %%r11, %%r5, 6; add.u32 %%r11, %%r11, %%r3;\n"
        "    cvt.u64.u32 %%rd9, %%r11; add.u64 %%rd8, %%rd8, %%rd9; shl.b64 %%rd8, %%rd8, 2;\n"
        "    add.u64 %%rd9, %%rd3, %%rd8; ld.global.nc.f32 %%f4, [%%rd9]; ld.global.nc.f32 %%f5, [%%rd9 + 128];\n"
        "    mul.wide.u32 %%rd10, %%r3, 4; add.u64 %%rd11, %%rd4, %%rd10;\n"
        "    ld.global.nc.f32 %%f6, [%%rd11]; ld.global.nc.f32 %%f7, [%%rd11 + 128];\n" /* w0, w1 */
        "    /* RMSNorm backward */\n"
        "    mul.f32 %%f8, %%f4, %%f4; fma.rn.f32 %%f8, %%f5, %%f5, %%f8;\n"
        "    mul.f32 %%f9, %%f2, %%f6; mul.f32 %%f9, %%f9, %%f4;\n"
        "    mul.f32 %%f10, %%f3, %%f7; fma.rn.f32 %%f9, %%f10, %%f5, %%f9;\n"
        "    shfl.sync.bfly.b32 %%f11, %%f8, 16, 31, 0xffffffff; add.f32 %%f8, %%f8, %%f11;\n"
        "    shfl.sync.bfly.b32 %%f11, %%f8, 8,  31, 0xffffffff; add.f32 %%f8, %%f8, %%f11;\n"
        "    shfl.sync.bfly.b32 %%f11, %%f8, 4,  31, 0xffffffff; add.f32 %%f8, %%f8, %%f11;\n"
        "    shfl.sync.bfly.b32 %%f11, %%f8, 2,  31, 0xffffffff; add.f32 %%f8, %%f8, %%f11;\n"
        "    shfl.sync.bfly.b32 %%f11, %%f8, 1,  31, 0xffffffff; add.f32 %%f8, %%f8, %%f11;\n"
        "    shfl.sync.bfly.b32 %%f11, %%f9, 16, 31, 0xffffffff; add.f32 %%f9, %%f9, %%f11;\n"
        "    shfl.sync.bfly.b32 %%f11, %%f9, 8,  31, 0xffffffff; add.f32 %%f9, %%f9, %%f11;\n"
        "    shfl.sync.bfly.b32 %%f11, %%f9, 4,  31, 0xffffffff; add.f32 %%f9, %%f9, %%f11;\n"
        "    shfl.sync.bfly.b32 %%f11, %%f9, 2,  31, 0xffffffff; add.f32 %%f9, %%f9, %%f11;\n"
        "    shfl.sync.bfly.b32 %%f11, %%f9, 1,  31, 0xffffffff; add.f32 %%f9, %%f9, %%f11;\n"
        "    mul.f32 %%f8, %%f8, 0f3C800000; add.f32 %%f8, %%f8, 0f358637BD; rsqrt.approx.f32 %%f12, %%f8;\n" /* rstd */
        "    mul.f32 %%f13, %%f12, %%f12; mul.f32 %%f13, %%f13, %%f12; mul.f32 %%f13, %%f13, %%f9; mul.f32 %%f13, %%f13, 0f3C800000;\n" /* c_dot */
        "    mul.f32 %%f17, %%f2, %%f6; mul.f32 %%f17, %%f17, %%f12; neg.f32 %%f16, %%f13; fma.rn.f32 %%f17, %%f16, %%f4, %%f17;\n"
        "    mul.f32 %%f18, %%f3, %%f7; mul.f32 %%f18, %%f18, %%f12; fma.rn.f32 %%f18, %%f16, %%f5, %%f18;\n"
        "    add.u64 %%rd9, %%rd0, %%rd8; st.global.f32 [%%rd9], %%f17; st.global.f32 [%%rd9 + 128], %%f18;\n"
        "    mul.f32 %%f17, %%f2, %%f4; mul.f32 %%f17, %%f17, %%f12; add.u64 %%rd11, %%rd1, %%rd10; atom.global.add.f32 %%f19, [%%rd11], %%f17;\n"
        "    mul.f32 %%f18, %%f3, %%f5; mul.f32 %%f18, %%f18, %%f12; atom.global.add.f32 %%f19, [%%rd11 + 128], %%f18;\n"
        "    ret;\n}\n\n"

        /* 19. Fused GQA KV Backward (reduce n_rep heads + inverse RoPE + K-RMSNorm bwd -> dDQKV_KV + dGKnW) */
        ".visible .entry lat_kv_bwd_f32(\n"
        "    .param .u64 p_dqkv, .param .u64 p_gknw, .param .u64 p_dk, .param .u64 p_dv,\n"
        "    .param .u64 p_qkv,  .param .u64 p_knw,  .param .u64 p_cs,\n"
        "    .param .u32 p_s, .param .u32 p_nh, .param .u32 p_nkv\n"
        ")\n{\n"
        "    .reg .pred %%p0;\n"
        "    .reg .b32  %%r<16>;\n"
        "    .reg .b64  %%rd<14>;\n"
        "    .reg .f32  %%f<22>;\n"
        "    ld.param.u64 %%rd0, [p_dqkv]; ld.param.u64 %%rd1, [p_gknw]; ld.param.u64 %%rd2, [p_dk]; ld.param.u64 %%rd3, [p_dv];\n"
        "    ld.param.u64 %%rd4, [p_qkv];  ld.param.u64 %%rd5, [p_knw];  ld.param.u64 %%rd6, [p_cs];\n"
        "    ld.param.u32 %%r0, [p_s]; ld.param.u32 %%r1, [p_nh]; ld.param.u32 %%r2, [p_nkv];\n"
        "    mov.u32 %%r3, %%tid.x; mov.u32 %%r4, %%ctaid.x; mov.u32 %%r5, %%ctaid.y;\n" /* lane, bs, kvh */
        "    div.u32 %%r6, %%r4, %%r0; rem.u32 %%r7, %%r4, %%r0;\n" /* b, s */
        "    div.u32 %%r8, %%r1, %%r2;\n" /* n_rep */
        "    shl.b32 %%r9, %%r2, 1; add.u32 %%r9, %%r9, %%r1; shl.b32 %%r9, %%r9, 6;\n" /* QKV */
        "    /* Sum dK and dV across n_rep heads [kvh*n_rep .. (kvh+1)*n_rep - 1] */\n"
        "    mov.f32 %%f0, 0f00000000; mov.f32 %%f1, 0f00000000;\n" /* dk0, dk1 */
        "    mov.f32 %%f20, 0f00000000; mov.f32 %%f21, 0f00000000;\n" /* dv0, dv1 */
        "    mul.lo.u32 %%r10, %%r5, %%r8; mov.u32 %%r11, 0;\n"
        "L_KVB_SUM:\n"
        "    setp.ge.u32 %%p0, %%r11, %%r8; @%%p0 bra L_KVB_DONE;\n"
        "    add.u32 %%r12, %%r10, %%r11;\n" /* h */
        "    mad.lo.u32 %%r13, %%r6, %%r1, %%r12; mad.lo.u32 %%r13, %%r13, %%r0, %%r7; shl.b32 %%r13, %%r13, 6; add.u32 %%r13, %%r13, %%r3;\n"
        "    mul.wide.u32 %%rd7, %%r13, 4;\n"
        "    add.u64 %%rd8, %%rd2, %%rd7; ld.global.nc.f32 %%f2, [%%rd8]; ld.global.nc.f32 %%f3, [%%rd8 + 128];\n"
        "    add.f32 %%f0, %%f0, %%f2; add.f32 %%f1, %%f1, %%f3;\n"
        "    add.u64 %%rd8, %%rd3, %%rd7; ld.global.nc.f32 %%f2, [%%rd8]; ld.global.nc.f32 %%f3, [%%rd8 + 128];\n"
        "    add.f32 %%f20, %%f20, %%f2; add.f32 %%f21, %%f21, %%f3;\n"
        "    add.u32 %%r11, %%r11, 1; bra L_KVB_SUM;\n"
        "L_KVB_DONE:\n"
        "    /* Store dV directly to dDQKV[bs, (nh + nkv + kvh)*64 + lane/lane+32] */\n"
        "    mul.wide.u32 %%rd9, %%r4, %%r9;\n"
        "    add.u32 %%r14, %%r1, %%r2; add.u32 %%r14, %%r14, %%r5; shl.b32 %%r14, %%r14, 6; add.u32 %%r14, %%r14, %%r3;\n"
        "    cvt.u64.u32 %%rd10, %%r14; add.u64 %%rd10, %%rd9, %%rd10; shl.b64 %%rd10, %%rd10, 2; add.u64 %%rd10, %%rd0, %%rd10;\n"
        "    st.global.f32 [%%rd10], %%f20; st.global.f32 [%%rd10 + 128], %%f21;\n"
        "    /* Inverse RoPE + K-RMSNorm backward */\n"
        "    shl.b32 %%r14, %%r7, 5; add.u32 %%r14, %%r14, %%r3;\n"
        "    mul.wide.u32 %%rd7, %%r14, 4; add.u64 %%rd8, %%rd6, %%rd7; ld.global.nc.f32 %%f14, [%%rd8];\n"
        "    shl.b32 %%r15, %%r0, 5; add.u32 %%r14, %%r14, %%r15;\n"
        "    mul.wide.u32 %%rd7, %%r14, 4; add.u64 %%rd8, %%rd6, %%rd7; ld.global.nc.f32 %%f15, [%%rd8];\n"
        "    mul.f32 %%f2, %%f0, %%f14; fma.rn.f32 %%f2, %%f1, %%f15, %%f2;\n"
        "    mul.f32 %%f3, %%f1, %%f14; neg.f32 %%f16, %%f15; fma.rn.f32 %%f3, %%f0, %%f16, %%f3;\n"
        "    add.u32 %%r14, %%r1, %%r5; shl.b32 %%r14, %%r14, 6; add.u32 %%r14, %%r14, %%r3;\n"
        "    cvt.u64.u32 %%rd10, %%r14; add.u64 %%rd10, %%rd9, %%rd10; shl.b64 %%rd10, %%rd10, 2;\n"
        "    add.u64 %%rd11, %%rd4, %%rd10; ld.global.nc.f32 %%f4, [%%rd11]; ld.global.nc.f32 %%f5, [%%rd11 + 128];\n"
        "    mul.wide.u32 %%rd12, %%r3, 4; add.u64 %%rd13, %%rd5, %%rd12;\n"
        "    ld.global.nc.f32 %%f6, [%%rd13]; ld.global.nc.f32 %%f7, [%%rd13 + 128];\n"
        "    mul.f32 %%f8, %%f4, %%f4; fma.rn.f32 %%f8, %%f5, %%f5, %%f8;\n"
        "    mul.f32 %%f9, %%f2, %%f6; mul.f32 %%f9, %%f9, %%f4;\n"
        "    mul.f32 %%f10, %%f3, %%f7; fma.rn.f32 %%f9, %%f10, %%f5, %%f9;\n"
        "    shfl.sync.bfly.b32 %%f11, %%f8, 16, 31, 0xffffffff; add.f32 %%f8, %%f8, %%f11;\n"
        "    shfl.sync.bfly.b32 %%f11, %%f8, 8,  31, 0xffffffff; add.f32 %%f8, %%f8, %%f11;\n"
        "    shfl.sync.bfly.b32 %%f11, %%f8, 4,  31, 0xffffffff; add.f32 %%f8, %%f8, %%f11;\n"
        "    shfl.sync.bfly.b32 %%f11, %%f8, 2,  31, 0xffffffff; add.f32 %%f8, %%f8, %%f11;\n"
        "    shfl.sync.bfly.b32 %%f11, %%f8, 1,  31, 0xffffffff; add.f32 %%f8, %%f8, %%f11;\n"
        "    shfl.sync.bfly.b32 %%f11, %%f9, 16, 31, 0xffffffff; add.f32 %%f9, %%f9, %%f11;\n"
        "    shfl.sync.bfly.b32 %%f11, %%f9, 8,  31, 0xffffffff; add.f32 %%f9, %%f9, %%f11;\n"
        "    shfl.sync.bfly.b32 %%f11, %%f9, 4,  31, 0xffffffff; add.f32 %%f9, %%f9, %%f11;\n"
        "    shfl.sync.bfly.b32 %%f11, %%f9, 2,  31, 0xffffffff; add.f32 %%f9, %%f9, %%f11;\n"
        "    shfl.sync.bfly.b32 %%f11, %%f9, 1,  31, 0xffffffff; add.f32 %%f9, %%f9, %%f11;\n"
        "    mul.f32 %%f8, %%f8, 0f3C800000; add.f32 %%f8, %%f8, 0f358637BD; rsqrt.approx.f32 %%f12, %%f8;\n"
        "    mul.f32 %%f13, %%f12, %%f12; mul.f32 %%f13, %%f13, %%f12; mul.f32 %%f13, %%f13, %%f9; mul.f32 %%f13, %%f13, 0f3C800000;\n"
        "    mul.f32 %%f17, %%f2, %%f6; mul.f32 %%f17, %%f17, %%f12; neg.f32 %%f16, %%f13; fma.rn.f32 %%f17, %%f16, %%f4, %%f17;\n"
        "    mul.f32 %%f18, %%f3, %%f7; mul.f32 %%f18, %%f18, %%f12; fma.rn.f32 %%f18, %%f16, %%f5, %%f18;\n"
        "    add.u64 %%rd11, %%rd0, %%rd10; st.global.f32 [%%rd11], %%f17; st.global.f32 [%%rd11 + 128], %%f18;\n"
        "    mul.f32 %%f17, %%f2, %%f4; mul.f32 %%f17, %%f17, %%f12; add.u64 %%rd13, %%rd1, %%rd12; atom.global.add.f32 %%f19, [%%rd13], %%f17;\n"
        "    mul.f32 %%f18, %%f3, %%f5; mul.f32 %%f18, %%f18, %%f12; atom.global.add.f32 %%f19, [%%rd13 + 128], %%f18;\n"
        "    ret;\n}\n"
    );
    fclose(f);
    return true;
}


bool lat_emit_ptx_fp8_ops(char **out_buf, size_t *out_len) {
    *out_buf = NULL;
    *out_len = 0;
    FILE *f = open_memstream(out_buf, out_len);
    if (!f) return false;

    fprintf(f,
        "// Generated by Lattice GPU Backend (zero-SDK PTX 8.4 sm_89 FP8 E4M3 Quantization & Scaling Ops)\n"
        ".version 8.4\n"
        ".target sm_89\n"
        ".address_size 64\n\n"

        /* 1. Coalesced rowwise f32 -> fp8 e4m3 (1 block of 256 threads per row) */
        ".visible .entry lat_f32_to_fp8_rowwise(\n"
        "    .param .u64 p_dst, .param .u64 p_scales, .param .u64 p_src, .param .u32 p_cols\n"
        ")\n.reqntid 256, 1, 1\n{\n"
        "    .shared .align 4 .f32 smem[8];\n"
        "    .reg .pred %%p<4>;\n"
        "    .reg .b16  %%rs0;\n"
        "    .reg .b32  %%r<8>;\n"
        "    .reg .b64  %%rd<8>;\n"
        "    .reg .f32  %%f<6>;\n"
        "    ld.param.u64 %%rd0, [p_dst]; ld.param.u64 %%rd1, [p_scales];\n"
        "    ld.param.u64 %%rd2, [p_src]; ld.param.u32 %%r0,  [p_cols];\n"
        "    mov.u32 %%r1, %%tid.x; mov.u32 %%r2, %%ctaid.x; mov.u32 %%r3, %%ntid.x;\n"
        "    mul.wide.u32 %%rd3, %%r2, %%r0;\n"
        "    add.u64 %%rd0, %%rd0, %%rd3;\n"            /* dst_row (1 byte/elem) */
        "    shl.b64 %%rd4, %%rd3, 2; add.u64 %%rd2, %%rd2, %%rd4;\n" /* src_row (4 bytes/elem) */
        "    mov.f32 %%f0, 0f00000000;\n"
        "    mov.u32 %%r4, %%r1;\n"
        "L_FQ_P1:\n"
        "    setp.ge.u32 %%p0, %%r4, %%r0; @%%p0 bra L_FQ_RED;\n"
        "    mul.wide.u32 %%rd5, %%r4, 4; add.u64 %%rd6, %%rd2, %%rd5;\n"
        "    ld.global.nc.f32 %%f1, [%%rd6]; abs.f32 %%f1, %%f1; max.f32 %%f0, %%f0, %%f1;\n"
        "    add.u32 %%r4, %%r4, %%r3; bra L_FQ_P1;\n"
        "L_FQ_RED:\n"
        "    shfl.sync.bfly.b32 %%f2, %%f0, 16, 31, 0xffffffff; max.f32 %%f0, %%f0, %%f2;\n"
        "    shfl.sync.bfly.b32 %%f2, %%f0, 8,  31, 0xffffffff; max.f32 %%f0, %%f0, %%f2;\n"
        "    shfl.sync.bfly.b32 %%f2, %%f0, 4,  31, 0xffffffff; max.f32 %%f0, %%f0, %%f2;\n"
        "    shfl.sync.bfly.b32 %%f2, %%f0, 2,  31, 0xffffffff; max.f32 %%f0, %%f0, %%f2;\n"
        "    shfl.sync.bfly.b32 %%f2, %%f0, 1,  31, 0xffffffff; max.f32 %%f0, %%f0, %%f2;\n"
        "    and.b32 %%r5, %%r1, 31; shr.u32 %%r6, %%r1, 5; mov.u64 %%rd7, smem;\n"
        "    setp.eq.u32 %%p1, %%r5, 0; mul.wide.u32 %%rd5, %%r6, 4; add.u64 %%rd5, %%rd7, %%rd5;\n"
        "    @%%p1 st.shared.f32 [%%rd5], %%f0;\n"
        "    bar.sync 0;\n"
        "    setp.eq.u32 %%p2, %%r6, 0; @!%%p2 bra L_FQ_BC;\n"
        "    setp.lt.u32 %%p3, %%r5, 8; mov.f32 %%f0, 0f00000000;\n"
        "    mul.wide.u32 %%rd5, %%r5, 4; add.u64 %%rd5, %%rd7, %%rd5;\n"
        "    @%%p3 ld.shared.f32 %%f0, [%%rd5];\n"
        "    shfl.sync.bfly.b32 %%f2, %%f0, 4, 31, 0xffffffff; max.f32 %%f0, %%f0, %%f2;\n"
        "    shfl.sync.bfly.b32 %%f2, %%f0, 2, 31, 0xffffffff; max.f32 %%f0, %%f0, %%f2;\n"
        "    shfl.sync.bfly.b32 %%f2, %%f0, 1, 31, 0xffffffff; max.f32 %%f0, %%f0, %%f2;\n"
        "    setp.eq.u32 %%p3, %%r1, 0; @!%%p3 bra L_FQ_BC;\n"
        "    mul.f32 %%f3, %%f0, 0f3B124925;\n"         /* amax / 448.0 = amax * 0.0022321429 */
        "    max.f32 %%f3, %%f3, 0f2B8CBCCC;\n"         /* clamp min 1e-12 */
        "    mul.wide.u32 %%rd5, %%r2, 4; add.u64 %%rd5, %%rd1, %%rd5;\n"
        "    st.global.f32 [%%rd5], %%f3;\n"
        "    rcp.approx.f32 %%f4, %%f3; st.shared.f32 [%%rd7], %%f4;\n"
        "L_FQ_BC:\n"
        "    bar.sync 0;\n"
        "    ld.shared.f32 %%f4, [%%rd7];\n"            /* inv_scale */
        "    mov.f32 %%f5, 0f00000000; mov.u32 %%r4, %%r1;\n"
        "L_FQ_P2:\n"
        "    setp.ge.u32 %%p0, %%r4, %%r0; @%%p0 bra L_FQ_RET;\n"
        "    mul.wide.u32 %%rd5, %%r4, 4; add.u64 %%rd6, %%rd2, %%rd5;\n"
        "    ld.global.nc.f32 %%f1, [%%rd6]; mul.f32 %%f1, %%f1, %%f4;\n"
        "    cvt.rn.satfinite.e4m3x2.f32 %%rs0, %%f5, %%f1;\n"
        "    cvt.u64.u32 %%rd5, %%r4; add.u64 %%rd6, %%rd0, %%rd5;\n"
        "    st.global.u8 [%%rd6], %%rs0;\n"
        "    add.u32 %%r4, %%r4, %%r3; bra L_FQ_P2;\n"
        "L_FQ_RET: ret;\n}\n\n"

        /* 2. Transpose [rows, cols] f32 -> [cols, rows] fp8 e4m3 with per-output-row scaling */
        ".visible .entry lat_transpose_f32_to_fp8_rowwise(\n"
        "    .param .u64 p_dst, .param .u64 p_scales, .param .u64 p_src, .param .u32 p_rows, .param .u32 p_cols\n"
        ")\n.reqntid 256, 1, 1\n{\n"
        "    .shared .align 4 .f32 smem[8];\n"
        "    .reg .pred %%p<4>;\n"
        "    .reg .b16  %%rs0;\n"
        "    .reg .b32  %%r<9>;\n"
        "    .reg .b64  %%rd<8>;\n"
        "    .reg .f32  %%f<6>;\n"
        "    ld.param.u64 %%rd0, [p_dst]; ld.param.u64 %%rd1, [p_scales];\n"
        "    ld.param.u64 %%rd2, [p_src]; ld.param.u32 %%r0, [p_rows]; ld.param.u32 %%r7, [p_cols];\n"
        "    mov.u32 %%r1, %%tid.x; mov.u32 %%r2, %%ctaid.x; mov.u32 %%r3, %%ntid.x;\n" /* r2 = col */
        "    mul.wide.u32 %%rd3, %%r2, %%r0; add.u64 %%rd0, %%rd0, %%rd3;\n" /* dst[col, :] */
        "    mov.f32 %%f0, 0f00000000; mov.u32 %%r4, %%r1;\n"
        "L_TFQ_P1:\n"
        "    setp.ge.u32 %%p0, %%r4, %%r0; @%%p0 bra L_TFQ_RED;\n"
        "    mul.wide.u32 %%rd4, %%r4, %%r7; cvt.u64.u32 %%rd5, %%r2; add.u64 %%rd4, %%rd4, %%rd5;\n"
        "    shl.b64 %%rd4, %%rd4, 2; add.u64 %%rd4, %%rd2, %%rd4;\n"
        "    ld.global.nc.f32 %%f1, [%%rd4]; abs.f32 %%f1, %%f1; max.f32 %%f0, %%f0, %%f1;\n"
        "    add.u32 %%r4, %%r4, %%r3; bra L_TFQ_P1;\n"
        "L_TFQ_RED:\n"
        "    shfl.sync.bfly.b32 %%f2, %%f0, 16, 31, 0xffffffff; max.f32 %%f0, %%f0, %%f2;\n"
        "    shfl.sync.bfly.b32 %%f2, %%f0, 8,  31, 0xffffffff; max.f32 %%f0, %%f0, %%f2;\n"
        "    shfl.sync.bfly.b32 %%f2, %%f0, 4,  31, 0xffffffff; max.f32 %%f0, %%f0, %%f2;\n"
        "    shfl.sync.bfly.b32 %%f2, %%f0, 2,  31, 0xffffffff; max.f32 %%f0, %%f0, %%f2;\n"
        "    shfl.sync.bfly.b32 %%f2, %%f0, 1,  31, 0xffffffff; max.f32 %%f0, %%f0, %%f2;\n"
        "    and.b32 %%r5, %%r1, 31; shr.u32 %%r6, %%r1, 5; mov.u64 %%rd7, smem;\n"
        "    setp.eq.u32 %%p1, %%r5, 0; mul.wide.u32 %%rd5, %%r6, 4; add.u64 %%rd5, %%rd7, %%rd5;\n"
        "    @%%p1 st.shared.f32 [%%rd5], %%f0;\n"
        "    bar.sync 0;\n"
        "    setp.eq.u32 %%p2, %%r6, 0; @!%%p2 bra L_TFQ_BC;\n"
        "    setp.lt.u32 %%p3, %%r5, 8; mov.f32 %%f0, 0f00000000;\n"
        "    mul.wide.u32 %%rd5, %%r5, 4; add.u64 %%rd5, %%rd7, %%rd5;\n"
        "    @%%p3 ld.shared.f32 %%f0, [%%rd5];\n"
        "    shfl.sync.bfly.b32 %%f2, %%f0, 4, 31, 0xffffffff; max.f32 %%f0, %%f0, %%f2;\n"
        "    shfl.sync.bfly.b32 %%f2, %%f0, 2, 31, 0xffffffff; max.f32 %%f0, %%f0, %%f2;\n"
        "    shfl.sync.bfly.b32 %%f2, %%f0, 1, 31, 0xffffffff; max.f32 %%f0, %%f0, %%f2;\n"
        "    setp.eq.u32 %%p3, %%r1, 0; @!%%p3 bra L_TFQ_BC;\n"
        "    mul.f32 %%f3, %%f0, 0f3B124925; max.f32 %%f3, %%f3, 0f2B8CBCCC;\n"
        "    mul.wide.u32 %%rd5, %%r2, 4; add.u64 %%rd5, %%rd1, %%rd5;\n"
        "    st.global.f32 [%%rd5], %%f3;\n"
        "    rcp.approx.f32 %%f4, %%f3; st.shared.f32 [%%rd7], %%f4;\n"
        "L_TFQ_BC:\n"
        "    bar.sync 0;\n"
        "    ld.shared.f32 %%f4, [%%rd7]; mov.f32 %%f5, 0f00000000; mov.u32 %%r4, %%r1;\n"
        "L_TFQ_P2:\n"
        "    setp.ge.u32 %%p0, %%r4, %%r0; @%%p0 bra L_TFQ_RET;\n"
        "    mul.wide.u32 %%rd4, %%r4, %%r7; cvt.u64.u32 %%rd5, %%r2; add.u64 %%rd4, %%rd4, %%rd5;\n"
        "    shl.b64 %%rd4, %%rd4, 2; add.u64 %%rd4, %%rd2, %%rd4;\n"
        "    ld.global.nc.f32 %%f1, [%%rd4]; mul.f32 %%f1, %%f1, %%f4;\n"
        "    cvt.rn.satfinite.e4m3x2.f32 %%rs0, %%f5, %%f1;\n"
        "    cvt.u64.u32 %%rd5, %%r4; add.u64 %%rd6, %%rd0, %%rd5;\n"
        "    st.global.u8 [%%rd6], %%rs0;\n"
        "    add.u32 %%r4, %%r4, %%r3; bra L_TFQ_P2;\n"
        "L_TFQ_RET: ret;\n}\n\n"

        /* 3. Row x Col dequant scale in-place (2D grid: zero div/rem!): C[r, c] *= sA[r] * sB[c] */
        ".visible .entry lat_fp8_scale_rc(.param .u64 p_c, .param .u64 p_sa, .param .u64 p_sb, .param .u32 p_m, .param .u32 p_n)\n{\n"
        "    .reg .pred %%p0;\n"
        "    .reg .b32  %%r<6>;\n"
        "    .reg .b64  %%rd<7>;\n"
        "    .reg .f32  %%f<4>;\n"
        "    ld.param.u64 %%rd0, [p_c]; ld.param.u64 %%rd1, [p_sa]; ld.param.u64 %%rd2, [p_sb];\n"
        "    ld.param.u32 %%r0, [p_m]; ld.param.u32 %%r1, [p_n];\n"
        "    mov.u32 %%r2, %%ctaid.y;\n"                 /* row */
        "    mov.u32 %%r3, %%ctaid.x; mov.u32 %%r4, %%ntid.x; mov.u32 %%r5, %%tid.x;\n"
        "    mad.lo.u32 %%r3, %%r3, %%r4, %%r5;\n"       /* col */
        "    setp.ge.u32 %%p0, %%r3, %%r1; @%%p0 bra L_SR_RET;\n"
        "    mul.wide.u32 %%rd3, %%r2, 4; add.u64 %%rd3, %%rd1, %%rd3; ld.global.nc.f32 %%f0, [%%rd3];\n"
        "    mul.wide.u32 %%rd4, %%r3, 4; add.u64 %%rd4, %%rd2, %%rd4; ld.global.nc.f32 %%f1, [%%rd4];\n"
        "    mul.wide.u32 %%rd5, %%r2, %%r1; cvt.u64.u32 %%rd6, %%r3; add.u64 %%rd5, %%rd5, %%rd6;\n"
        "    shl.b64 %%rd5, %%rd5, 2; add.u64 %%rd5, %%rd0, %%rd5; ld.global.f32 %%f2, [%%rd5];\n"
        "    mul.f32 %%f3, %%f0, %%f1; mul.f32 %%f2, %%f2, %%f3; st.global.f32 [%%rd5], %%f2;\n"
        "L_SR_RET: ret;\n}\n\n"

        /* 4. Per-tensor absmax/448 -> d_scale[0] (must be zeroed before calling) */
        ".visible .entry lat_absmax_scale_f32(.param .u64 p_scale, .param .u64 p_src, .param .u32 p_n)\n{\n"
        "    .reg .pred %%p<2>;\n"
        "    .reg .b32  %%r<8>;\n"
        "    .reg .b64  %%rd<5>;\n"
        "    .reg .f32  %%f<4>;\n"
        "    ld.param.u64 %%rd0, [p_scale]; ld.param.u64 %%rd1, [p_src]; ld.param.u32 %%r0, [p_n];\n"
        "    mov.u32 %%r1, %%ctaid.x; mov.u32 %%r2, %%ntid.x; mov.u32 %%r3, %%tid.x;\n"
        "    mad.lo.u32 %%r4, %%r1, %%r2, %%r3;\n"
        "    mov.u32 %%r5, %%nctaid.x; mul.lo.u32 %%r5, %%r5, %%r2;\n" /* grid stride */
        "    mov.f32 %%f0, 0f00000000;\n"
        "L_AM_LP:\n"
        "    setp.ge.u32 %%p0, %%r4, %%r0; @%%p0 bra L_AM_RED;\n"
        "    mul.wide.u32 %%rd2, %%r4, 4; add.u64 %%rd3, %%rd1, %%rd2;\n"
        "    ld.global.nc.f32 %%f1, [%%rd3]; abs.f32 %%f1, %%f1; max.f32 %%f0, %%f0, %%f1;\n"
        "    add.u32 %%r4, %%r4, %%r5; bra L_AM_LP;\n"
        "L_AM_RED:\n"
        "    shfl.sync.bfly.b32 %%f2, %%f0, 16, 31, 0xffffffff; max.f32 %%f0, %%f0, %%f2;\n"
        "    shfl.sync.bfly.b32 %%f2, %%f0, 8,  31, 0xffffffff; max.f32 %%f0, %%f0, %%f2;\n"
        "    shfl.sync.bfly.b32 %%f2, %%f0, 4,  31, 0xffffffff; max.f32 %%f0, %%f0, %%f2;\n"
        "    shfl.sync.bfly.b32 %%f2, %%f0, 2,  31, 0xffffffff; max.f32 %%f0, %%f0, %%f2;\n"
        "    shfl.sync.bfly.b32 %%f2, %%f0, 1,  31, 0xffffffff; max.f32 %%f0, %%f0, %%f2;\n"
        "    and.b32 %%r6, %%r3, 31; setp.eq.u32 %%p1, %%r6, 0; @!%%p1 bra L_AM_RET;\n"
        "    mul.f32 %%f3, %%f0, 0f3B124925; max.f32 %%f3, %%f3, 0f2B8CBCCC;\n"
        "    mov.b32 %%r7, %%f3; atom.global.max.u32 %%r6, [%%rd0], %%r7;\n"
        "L_AM_RET: ret;\n}\n\n"

        /* 5. Coalesced 32x32 .shared-memory tile transpose f32 [rows, cols] -> fp8 e4m3 [cols, rows] */
        ".visible .entry lat_transpose_f32_to_fp8_scaled(\n"
        "    .param .u64 p_dst, .param .u64 p_src, .param .u64 p_scale, .param .u32 p_rows, .param .u32 p_cols,\n"
        "    .param .u32 p_dst_stride\n"
        ")\n{\n"
        "    .shared .align 4 .u8 tile[1056];\n"        /* 32 x 33 bytes (bank-conflict-free) */
        "    .reg .pred %%p<4>;\n"
        "    .reg .b16  %%rs0;\n"
        "    .reg .b32  %%r<14>;\n"
        "    .reg .b64  %%rd<8>;\n"
        "    .reg .f32  %%f<4>;\n"
        "    ld.param.u64 %%rd0, [p_dst]; ld.param.u64 %%rd1, [p_src]; ld.param.u64 %%rd2, [p_scale];\n"
        "    ld.param.u32 %%r0, [p_rows]; ld.param.u32 %%r1, [p_cols]; ld.param.u32 %%r11, [p_dst_stride];\n"
        "    ld.global.nc.f32 %%f0, [%%rd2]; max.f32 %%f0, %%f0, 0f2B8CBCCC; rcp.approx.f32 %%f1, %%f0;\n"
        "    mov.f32 %%f3, 0f00000000;\n"
        "    mov.u32 %%r2, %%tid.x; mov.u32 %%r3, %%tid.y;\n"   /* tx in 0..31, ty in 0..7 */
        "    mov.u32 %%r4, %%ctaid.x; shl.b32 %%r4, %%r4, 5;\n" /* bx * 32 (col base) */
        "    mov.u32 %%r5, %%ctaid.y; shl.b32 %%r5, %%r5, 5;\n" /* by * 32 (row base) */
        "    mov.u64 %%rd7, tile;\n"
        /* Load 4 rows per thread (32x32 tile, coalesced along col) */
        "    mov.u32 %%r6, 0;\n"
        "L_TT_LD:\n"
        "    setp.ge.u32 %%p0, %%r6, 32; @%%p0 bra L_TT_BAR;\n"
        "    add.u32 %%r7, %%r3, %%r6;\n"               /* ly = ty + k */
        "    add.u32 %%r8, %%r5, %%r7;\n"               /* global row */
        "    add.u32 %%r9, %%r4, %%r2;\n"               /* global col */
        "    setp.lt.u32 %%p1, %%r8, %%r0; setp.lt.u32 %%p2, %%r9, %%r1; and.pred %%p1, %%p1, %%p2;\n"
        "    @!%%p1 bra L_TT_LN;\n"
        "    mul.wide.u32 %%rd3, %%r8, %%r1; cvt.u64.u32 %%rd4, %%r9; add.u64 %%rd3, %%rd3, %%rd4;\n"
        "    shl.b64 %%rd3, %%rd3, 2; add.u64 %%rd3, %%rd1, %%rd3;\n"
        "    ld.global.nc.f32 %%f2, [%%rd3]; mul.f32 %%f2, %%f2, %%f1;\n"
        "    cvt.rn.satfinite.e4m3x2.f32 %%rs0, %%f3, %%f2;\n"
        "    mad.lo.u32 %%r10, %%r7, 33, %%r2; cvt.u64.u32 %%rd5, %%r10; add.u64 %%rd5, %%rd7, %%rd5;\n"
        "    st.shared.u8 [%%rd5], %%rs0;\n"
        "L_TT_LN:\n"
        "    add.u32 %%r6, %%r6, 8; bra L_TT_LD;\n"
        "L_TT_BAR:\n"
        "    bar.sync 0;\n"
        /* Store transposed 32x32 tile (coalesced along row -> dst[col, row]) */
        "    mov.u32 %%r6, 0;\n"
        "L_TT_ST:\n"
        "    setp.ge.u32 %%p0, %%r6, 32; @%%p0 bra L_TT_RET;\n"
        "    add.u32 %%r7, %%r3, %%r6;\n"               /* ly = col offset in tile */
        "    add.u32 %%r8, %%r4, %%r7;\n"               /* global col (dst row) */
        "    add.u32 %%r9, %%r5, %%r2;\n"               /* global row (dst col) */
        "    setp.lt.u32 %%p1, %%r8, %%r1; setp.lt.u32 %%p2, %%r9, %%r0; and.pred %%p1, %%p1, %%p2;\n"
        "    @!%%p1 bra L_TT_SN;\n"
        "    mad.lo.u32 %%r10, %%r2, 33, %%r7; cvt.u64.u32 %%rd5, %%r10; add.u64 %%rd5, %%rd7, %%rd5;\n"
        "    ld.shared.u8 %%rs0, [%%rd5];\n"
        "    mul.wide.u32 %%rd3, %%r8, %%r11; cvt.u64.u32 %%rd4, %%r9; add.u64 %%rd3, %%rd3, %%rd4;\n"
        "    add.u64 %%rd3, %%rd0, %%rd3; st.global.u8 [%%rd3], %%rs0;\n"
        "L_TT_SN:\n"
        "    add.u32 %%r6, %%r6, 8; bra L_TT_ST;\n"
        "L_TT_RET: ret;\n}\n\n"

        /* 6. Scaled FP32 accumulate: dst[i] += src[i] * sA[0] * sB[0] */
        ".visible .entry lat_fp8_accum_scaled(.param .u64 p_dst, .param .u64 p_src, .param .u64 p_sa, .param .u64 p_sb, .param .u32 p_n)\n{\n"
        "    .reg .pred %%p0;\n"
        "    .reg .b32  %%r<4>;\n"
        "    .reg .b64  %%rd<7>;\n"
        "    .reg .f32  %%f<5>;\n"
        "    ld.param.u64 %%rd0, [p_dst]; ld.param.u64 %%rd1, [p_src];\n"
        "    ld.param.u64 %%rd2, [p_sa];  ld.param.u64 %%rd3, [p_sb]; ld.param.u32 %%r0, [p_n];\n"
        "    mov.u32 %%r1, %%ctaid.x; mov.u32 %%r2, %%ntid.x; mov.u32 %%r3, %%tid.x;\n"
        "    mad.lo.u32 %%r1, %%r1, %%r2, %%r3;\n"
        "    setp.ge.u32 %%p0, %%r1, %%r0; @%%p0 bra L_AS_RET;\n"
        "    ld.global.nc.f32 %%f0, [%%rd2]; ld.global.nc.f32 %%f1, [%%rd3]; mul.f32 %%f2, %%f0, %%f1;\n"
        "    mul.wide.u32 %%rd4, %%r1, 4; add.u64 %%rd5, %%rd0, %%rd4; add.u64 %%rd6, %%rd1, %%rd4;\n"
        "    ld.global.f32 %%f3, [%%rd5]; ld.global.nc.f32 %%f4, [%%rd6];\n"
        "    fma.rn.f32 %%f3, %%f4, %%f2, %%f3; st.global.f32 [%%rd5], %%f3;\n"
        "L_AS_RET: ret;\n}\n\n"

        /* 7. 1D coalesced FP32 -> FP8 E4M3 with precomputed scalar scale (zero transpose) */
        ".visible .entry lat_f32_to_fp8_scaled(.param .u64 p_dst, .param .u64 p_src, .param .u64 p_scale, .param .u32 p_n)\n{\n"
        "    .reg .pred %%p0;\n"
        "    .reg .b16  %%rs0;\n"
        "    .reg .b32  %%r<4>;\n"
        "    .reg .b64  %%rd<6>;\n"
        "    .reg .f32  %%f<4>;\n"
        "    ld.param.u64 %%rd0, [p_dst]; ld.param.u64 %%rd1, [p_src];\n"
        "    ld.param.u64 %%rd2, [p_scale]; ld.param.u32 %%r0, [p_n];\n"
        "    mov.u32 %%r1, %%ctaid.x; mov.u32 %%r2, %%ntid.x; mov.u32 %%r3, %%tid.x;\n"
        "    mad.lo.u32 %%r1, %%r1, %%r2, %%r3;\n"
        "    setp.ge.u32 %%p0, %%r1, %%r0; @%%p0 bra L_FS_RET;\n"
        "    ld.global.nc.f32 %%f0, [%%rd2]; max.f32 %%f0, %%f0, 0f2B8CBCCC; rcp.approx.f32 %%f1, %%f0;\n"
        "    mov.f32 %%f3, 0f00000000;\n"
        "    mul.wide.u32 %%rd3, %%r1, 4; add.u64 %%rd4, %%rd1, %%rd3;\n"
        "    ld.global.nc.f32 %%f2, [%%rd4]; mul.f32 %%f2, %%f2, %%f1;\n"
        "    cvt.rn.satfinite.e4m3x2.f32 %%rs0, %%f3, %%f2;\n"
        "    cvt.u64.u32 %%rd5, %%r1; add.u64 %%rd5, %%rd0, %%rd5;\n"
        "    st.global.u8 [%%rd5], %%rs0;\n"
        "L_FS_RET: ret;\n}\n\n"

        /* 8. Fused RMSNorm + Rowwise FP8 E4M3 Quantization (1 block of 256 threads per row):
         *    Computes y = in * rstd * w, optionally writes y to p_out_f32 (if != 0),
         *    computes rowwise absmax in registers, writes scale = max(amax/448, 1e-12), and writes FP8 E4M3. */
        ".visible .entry lat_rmsnorm_fp8(\n"
        "    .param .u64 p_out_f32, .param .u64 p_out_fp8, .param .u64 p_scales,\n"
        "    .param .u64 p_in, .param .u64 p_w, .param .u32 p_cols, .param .f32 p_eps\n"
        ")\n.reqntid 256, 1, 1\n{\n"
        "    .shared .align 4 .f32 smem[8];\n"
        "    .reg .pred %%p<5>;\n"
        "    .reg .b16  %%rs0;\n"
        "    .reg .b32  %%r<8>;\n"
        "    .reg .b64  %%rd<10>;\n"
        "    .reg .f32  %%f<10>;\n"
        "    ld.param.u64 %%rd0, [p_out_f32]; ld.param.u64 %%rd1, [p_out_fp8]; ld.param.u64 %%rd2, [p_scales];\n"
        "    ld.param.u64 %%rd3, [p_in]; ld.param.u64 %%rd4, [p_w];\n"
        "    ld.param.u32 %%r0,  [p_cols]; ld.param.f32 %%f0, [p_eps];\n"
        "    setp.ne.u64 %%p4, %%rd0, 0;\n" /* write_f32 */
        "    mov.u32 %%r1, %%tid.x; mov.u32 %%r2, %%ctaid.x; mov.u32 %%r3, %%ntid.x;\n"
        "    mul.wide.u32 %%rd5, %%r2, %%r0;\n"
        "    add.u64 %%rd1, %%rd1, %%rd5;\n"             /* out_fp8_row */
        "    shl.b64 %%rd6, %%rd5, 2;\n"
        "    add.u64 %%rd3, %%rd3, %%rd6;\n"             /* in_row */
        "    @%%p4 add.u64 %%rd0, %%rd0, %%rd6;\n"       /* out_f32_row */
        "    mov.f32 %%f1, 0f00000000; mov.u32 %%r4, %%r1;\n"
        "L_RF8_P1:\n"
        "    setp.ge.u32 %%p0, %%r4, %%r0; @%%p0 bra L_RF8_R1;\n"
        "    mul.wide.u32 %%rd7, %%r4, 4; add.u64 %%rd8, %%rd3, %%rd7;\n"
        "    ld.global.nc.f32 %%f2, [%%rd8]; fma.rn.f32 %%f1, %%f2, %%f2, %%f1;\n"
        "    add.u32 %%r4, %%r4, %%r3; bra L_RF8_P1;\n"
        "L_RF8_R1:\n"
        "    shfl.sync.bfly.b32 %%f3, %%f1, 16, 31, 0xffffffff; add.f32 %%f1, %%f1, %%f3;\n"
        "    shfl.sync.bfly.b32 %%f3, %%f1, 8,  31, 0xffffffff; add.f32 %%f1, %%f1, %%f3;\n"
        "    shfl.sync.bfly.b32 %%f3, %%f1, 4,  31, 0xffffffff; add.f32 %%f1, %%f1, %%f3;\n"
        "    shfl.sync.bfly.b32 %%f3, %%f1, 2,  31, 0xffffffff; add.f32 %%f1, %%f1, %%f3;\n"
        "    shfl.sync.bfly.b32 %%f3, %%f1, 1,  31, 0xffffffff; add.f32 %%f1, %%f1, %%f3;\n"
        "    and.b32 %%r5, %%r1, 31; shr.u32 %%r6, %%r1, 5; mov.u64 %%rd9, smem;\n"
        "    setp.eq.u32 %%p1, %%r5, 0; mul.wide.u32 %%rd7, %%r6, 4; add.u64 %%rd7, %%rd9, %%rd7;\n"
        "    @%%p1 st.shared.f32 [%%rd7], %%f1;\n"
        "    bar.sync 0;\n"
        "    setp.eq.u32 %%p2, %%r6, 0; @!%%p2 bra L_RF8_BC1;\n"
        "    setp.lt.u32 %%p3, %%r5, 8; mov.f32 %%f1, 0f00000000;\n"
        "    mul.wide.u32 %%rd7, %%r5, 4; add.u64 %%rd7, %%rd9, %%rd7;\n"
        "    @%%p3 ld.shared.f32 %%f1, [%%rd7];\n"
        "    shfl.sync.bfly.b32 %%f3, %%f1, 4, 31, 0xffffffff; add.f32 %%f1, %%f1, %%f3;\n"
        "    shfl.sync.bfly.b32 %%f3, %%f1, 2, 31, 0xffffffff; add.f32 %%f1, %%f1, %%f3;\n"
        "    shfl.sync.bfly.b32 %%f3, %%f1, 1, 31, 0xffffffff; add.f32 %%f1, %%f1, %%f3;\n"
        "    setp.eq.u32 %%p3, %%r1, 0; @!%%p3 bra L_RF8_BC1;\n"
        "    cvt.rn.f32.u32 %%f4, %%r0; div.approx.f32 %%f1, %%f1, %%f4; add.f32 %%f1, %%f1, %%f0;\n"
        "    rsqrt.approx.f32 %%f5, %%f1; st.shared.f32 [%%rd9], %%f5;\n"
        "L_RF8_BC1:\n"
        "    bar.sync 0;\n"
        "    ld.shared.f32 %%f5, [%%rd9];\n" /* rstd */
        "    bar.sync 0;\n" /* prevent warp 0 from overwriting smem[0] with amax before slower warps read rstd */
        /* Pass 2: compute y = in * rstd * w, store f32 (if p4), track rowwise amax */
        "    mov.f32 %%f6, 0f00000000; mov.u32 %%r4, %%r1;\n"
        "L_RF8_P2:\n"
        "    setp.ge.u32 %%p0, %%r4, %%r0; @%%p0 bra L_RF8_R2;\n"
        "    mul.wide.u32 %%rd7, %%r4, 4;\n"
        "    add.u64 %%rd8, %%rd3, %%rd7; ld.global.nc.f32 %%f2, [%%rd8];\n"
        "    add.u64 %%rd8, %%rd4, %%rd7; ld.global.nc.f32 %%f3, [%%rd8];\n"
        "    mul.f32 %%f2, %%f2, %%f5; mul.f32 %%f2, %%f2, %%f3;\n"
        "    add.u64 %%rd8, %%rd0, %%rd7; @%%p4 st.global.f32 [%%rd8], %%f2;\n"
        "    abs.f32 %%f2, %%f2; max.f32 %%f6, %%f6, %%f2;\n"
        "    add.u32 %%r4, %%r4, %%r3; bra L_RF8_P2;\n"
        "L_RF8_R2:\n"
        "    shfl.sync.bfly.b32 %%f3, %%f6, 16, 31, 0xffffffff; max.f32 %%f6, %%f6, %%f3;\n"
        "    shfl.sync.bfly.b32 %%f3, %%f6, 8,  31, 0xffffffff; max.f32 %%f6, %%f6, %%f3;\n"
        "    shfl.sync.bfly.b32 %%f3, %%f6, 4,  31, 0xffffffff; max.f32 %%f6, %%f6, %%f3;\n"
        "    shfl.sync.bfly.b32 %%f3, %%f6, 2,  31, 0xffffffff; max.f32 %%f6, %%f6, %%f3;\n"
        "    shfl.sync.bfly.b32 %%f3, %%f6, 1,  31, 0xffffffff; max.f32 %%f6, %%f6, %%f3;\n"
        "    mul.wide.u32 %%rd7, %%r6, 4; add.u64 %%rd7, %%rd9, %%rd7;\n"
        "    @%%p1 st.shared.f32 [%%rd7], %%f6;\n"
        "    bar.sync 0;\n"
        "    @!%%p2 bra L_RF8_BC2;\n"
        "    setp.lt.u32 %%p3, %%r5, 8; mov.f32 %%f6, 0f00000000;\n"
        "    mul.wide.u32 %%rd7, %%r5, 4; add.u64 %%rd7, %%rd9, %%rd7;\n"
        "    @%%p3 ld.shared.f32 %%f6, [%%rd7];\n"
        "    shfl.sync.bfly.b32 %%f3, %%f6, 4, 31, 0xffffffff; max.f32 %%f6, %%f6, %%f3;\n"
        "    shfl.sync.bfly.b32 %%f3, %%f6, 2, 31, 0xffffffff; max.f32 %%f6, %%f6, %%f3;\n"
        "    shfl.sync.bfly.b32 %%f3, %%f6, 1, 31, 0xffffffff; max.f32 %%f6, %%f6, %%f3;\n"
        "    setp.eq.u32 %%p3, %%r1, 0; @!%%p3 bra L_RF8_BC2;\n"
        "    mul.f32 %%f7, %%f6, 0f3B124925; max.f32 %%f7, %%f7, 0f2B8CBCCC;\n"
        "    mul.wide.u32 %%rd7, %%r2, 4; add.u64 %%rd7, %%rd2, %%rd7; st.global.f32 [%%rd7], %%f7;\n"
        "    rcp.approx.f32 %%f8, %%f7; st.shared.f32 [%%rd9], %%f8;\n"
        "L_RF8_BC2:\n"
        "    bar.sync 0;\n"
        "    ld.shared.f32 %%f8, [%%rd9];\n" /* inv_scale */
        "    mul.f32 %%f5, %%f5, %%f8;\n"    /* rstd * inv_scale */
        "    mov.f32 %%f9, 0f00000000; mov.u32 %%r4, %%r1;\n"
        "L_RF8_P3:\n"
        "    setp.ge.u32 %%p0, %%r4, %%r0; @%%p0 bra L_RF8_RET;\n"
        "    mul.wide.u32 %%rd7, %%r4, 4;\n"
        "    add.u64 %%rd8, %%rd3, %%rd7; ld.global.nc.f32 %%f2, [%%rd8];\n"
        "    add.u64 %%rd8, %%rd4, %%rd7; ld.global.nc.f32 %%f3, [%%rd8];\n"
        "    mul.f32 %%f2, %%f2, %%f5; mul.f32 %%f2, %%f2, %%f3;\n"
        "    cvt.rn.satfinite.e4m3x2.f32 %%rs0, %%f9, %%f2;\n"
        "    cvt.u64.u32 %%rd8, %%r4; add.u64 %%rd8, %%rd1, %%rd8; st.global.u8 [%%rd8], %%rs0;\n"
        "    add.u32 %%r4, %%r4, %%r3; bra L_RF8_P3;\n"
        "L_RF8_RET: ret;\n}\n\n"

        /* 9. Fused ReLU^2 + Rowwise FP8 E4M3 Quantization (1 block of 256 threads per row):
         *    Computes y = max(in, 0)^2, optionally writes y to p_out_f32 (if != 0),
         *    computes rowwise absmax in registers, writes scale, and writes FP8 E4M3. */
        ".visible .entry lat_relu2_fp8(\n"
        "    .param .u64 p_out_f32, .param .u64 p_out_fp8, .param .u64 p_scales,\n"
        "    .param .u64 p_in, .param .u32 p_cols\n"
        ")\n.reqntid 256, 1, 1\n{\n"
        "    .shared .align 4 .f32 smem[8];\n"
        "    .reg .pred %%p<5>;\n"
        "    .reg .b16  %%rs0;\n"
        "    .reg .b32  %%r<8>;\n"
        "    .reg .b64  %%rd<9>;\n"
        "    .reg .f32  %%f<7>;\n"
        "    ld.param.u64 %%rd0, [p_out_f32]; ld.param.u64 %%rd1, [p_out_fp8]; ld.param.u64 %%rd2, [p_scales];\n"
        "    ld.param.u64 %%rd3, [p_in]; ld.param.u32 %%r0, [p_cols];\n"
        "    setp.ne.u64 %%p4, %%rd0, 0;\n"
        "    mov.u32 %%r1, %%tid.x; mov.u32 %%r2, %%ctaid.x; mov.u32 %%r3, %%ntid.x;\n"
        "    mul.wide.u32 %%rd4, %%r2, %%r0;\n"
        "    add.u64 %%rd1, %%rd1, %%rd4;\n"
        "    shl.b64 %%rd5, %%rd4, 2;\n"
        "    add.u64 %%rd3, %%rd3, %%rd5;\n"
        "    @%%p4 add.u64 %%rd0, %%rd0, %%rd5;\n"
        "    mov.f32 %%f0, 0f00000000; mov.u32 %%r4, %%r1;\n"
        "L_RL8_P1:\n"
        "    setp.ge.u32 %%p0, %%r4, %%r0; @%%p0 bra L_RL8_RED;\n"
        "    mul.wide.u32 %%rd6, %%r4, 4; add.u64 %%rd7, %%rd3, %%rd6;\n"
        "    ld.global.nc.f32 %%f1, [%%rd7]; max.f32 %%f1, %%f1, 0f00000000; mul.f32 %%f1, %%f1, %%f1;\n"
        "    add.u64 %%rd7, %%rd0, %%rd6; @%%p4 st.global.f32 [%%rd7], %%f1;\n"
        "    max.f32 %%f0, %%f0, %%f1;\n"
        "    add.u32 %%r4, %%r4, %%r3; bra L_RL8_P1;\n"
        "L_RL8_RED:\n"
        "    shfl.sync.bfly.b32 %%f2, %%f0, 16, 31, 0xffffffff; max.f32 %%f0, %%f0, %%f2;\n"
        "    shfl.sync.bfly.b32 %%f2, %%f0, 8,  31, 0xffffffff; max.f32 %%f0, %%f0, %%f2;\n"
        "    shfl.sync.bfly.b32 %%f2, %%f0, 4,  31, 0xffffffff; max.f32 %%f0, %%f0, %%f2;\n"
        "    shfl.sync.bfly.b32 %%f2, %%f0, 2,  31, 0xffffffff; max.f32 %%f0, %%f0, %%f2;\n"
        "    shfl.sync.bfly.b32 %%f2, %%f0, 1,  31, 0xffffffff; max.f32 %%f0, %%f0, %%f2;\n"
        "    and.b32 %%r5, %%r1, 31; shr.u32 %%r6, %%r1, 5; mov.u64 %%rd8, smem;\n"
        "    setp.eq.u32 %%p1, %%r5, 0; mul.wide.u32 %%rd6, %%r6, 4; add.u64 %%rd6, %%rd8, %%rd6;\n"
        "    @%%p1 st.shared.f32 [%%rd6], %%f0;\n"
        "    bar.sync 0;\n"
        "    setp.eq.u32 %%p2, %%r6, 0; @!%%p2 bra L_RL8_BC;\n"
        "    setp.lt.u32 %%p3, %%r5, 8; mov.f32 %%f0, 0f00000000;\n"
        "    mul.wide.u32 %%rd6, %%r5, 4; add.u64 %%rd6, %%rd8, %%rd6;\n"
        "    @%%p3 ld.shared.f32 %%f0, [%%rd6];\n"
        "    shfl.sync.bfly.b32 %%f2, %%f0, 4, 31, 0xffffffff; max.f32 %%f0, %%f0, %%f2;\n"
        "    shfl.sync.bfly.b32 %%f2, %%f0, 2, 31, 0xffffffff; max.f32 %%f0, %%f0, %%f2;\n"
        "    shfl.sync.bfly.b32 %%f2, %%f0, 1, 31, 0xffffffff; max.f32 %%f0, %%f0, %%f2;\n"
        "    setp.eq.u32 %%p3, %%r1, 0; @!%%p3 bra L_RL8_BC;\n"
        "    mul.f32 %%f3, %%f0, 0f3B124925; max.f32 %%f3, %%f3, 0f2B8CBCCC;\n"
        "    mul.wide.u32 %%rd6, %%r2, 4; add.u64 %%rd6, %%rd2, %%rd6; st.global.f32 [%%rd6], %%f3;\n"
        "    rcp.approx.f32 %%f4, %%f3; st.shared.f32 [%%rd8], %%f4;\n"
        "L_RL8_BC:\n"
        "    bar.sync 0;\n"
        "    ld.shared.f32 %%f4, [%%rd8];\n" /* inv_scale */
        "    mov.f32 %%f5, 0f00000000; mov.u32 %%r4, %%r1;\n"
        "L_RL8_P2:\n"
        "    setp.ge.u32 %%p0, %%r4, %%r0; @%%p0 bra L_RL8_RET;\n"
        "    mul.wide.u32 %%rd6, %%r4, 4; add.u64 %%rd7, %%rd3, %%rd6;\n"
        "    ld.global.nc.f32 %%f1, [%%rd7]; max.f32 %%f1, %%f1, 0f00000000; mul.f32 %%f1, %%f1, %%f1;\n"
        "    mul.f32 %%f1, %%f1, %%f4;\n"
        "    cvt.rn.satfinite.e4m3x2.f32 %%rs0, %%f5, %%f1;\n"
        "    cvt.u64.u32 %%rd7, %%r4; add.u64 %%rd7, %%rd1, %%rd7; st.global.u8 [%%rd7], %%rs0;\n"
        "    add.u32 %%r4, %%r4, %%r3; bra L_RL8_P2;\n"
        "L_RL8_RET: ret;\n}\n\n"

        /* 10. Fused ReLU^2 Backward + Dual-Output FP8 E4M3 Quantize (row-major + transposed) in 1 HBM read:
         *     block=(32, 8, 1), grid=(ceil(cols/32), ceil(rows/32), 1), 32x33 padded SMEM tile.
         *     If p_pre != 0: val = grad_out[r, c] * 2.0f * max(0.0f, pre[r, c])
         *     If p_pre == 0: val = grad_out[r, c] (general f32 -> (fp8, fp8_T) dual quantizer!)
         *     Writes q = e4m3(val / scale[0]) to p_out_fp8[r, c] (if != 0) AND p_out_fp8_T[c, r] (if != 0). */
        ".visible .entry lat_relu2_bwd_fp8(\n"
        "    .param .u64 p_out_fp8, .param .u64 p_out_fp8_t, .param .u64 p_scale,\n"
        "    .param .u64 p_grad_out, .param .u64 p_pre,\n"
        "    .param .u32 p_rows, .param .u32 p_cols, .param .u32 p_t_stride\n" /* row stride of out_fp8_t */
        ")\n{\n"
        "    .shared .align 4 .b8 tile[1152];\n" /* 32 * 36 bytes */
        "    .reg .pred %%p<7>;\n"
        "    .reg .b16  %%rs<3>;\n"
        "    .reg .b32  %%r<20>;\n"
        "    .reg .b64  %%rd<10>;\n"
        "    .reg .f32  %%f<12>;\n"
        "    ld.param.u64 %%rd0, [p_out_fp8]; ld.param.u64 %%rd1, [p_out_fp8_t];\n"
        "    ld.param.u64 %%rd2, [p_scale];   ld.param.u64 %%rd3, [p_grad_out];\n"
        "    ld.param.u64 %%rd4, [p_pre];\n"
        "    ld.param.u32 %%r0,  [p_rows];    ld.param.u32 %%r1,  [p_cols];\n"
        "    ld.param.u32 %%r11, [p_t_stride];\n"
        "    setp.ne.u64 %%p3, %%rd0, 0;\n"  /* write row-major fp8? */
        "    setp.ne.u64 %%p4, %%rd1, 0;\n"  /* write transposed fp8_T? */
        "    setp.ne.u64 %%p5, %%rd4, 0;\n"  /* apply ReLU^2 backward derivative? */
        "    ld.global.nc.f32 %%f0, [%%rd2]; max.f32 %%f0, %%f0, 0f2B8CBCCC; rcp.approx.f32 %%f1, %%f0;\n"
        "    mov.f32 %%f5, 0f00000000;\n"
        "    mov.u32 %%r2, %%tid.x; mov.u32 %%r3, %%tid.y;\n"
        "    mov.u32 %%r4, %%ctaid.x; shl.b32 %%r4, %%r4, 5;\n" /* col0 */
        "    mov.u32 %%r5, %%ctaid.y; shl.b32 %%r5, %%r5, 5;\n" /* row0 */
        "    mov.u64 %%rd9, tile;\n"
        "    /* Fast vectorized 16B-load / 4B-store path for aligned 32x32 tiles */\n"
        "    add.u32 %%r6, %%r5, 32; setp.le.u32 %%p0, %%r6, %%r0;\n"
        "    add.u32 %%r6, %%r4, 32; setp.le.u32 %%p1, %%r6, %%r1; and.pred %%p0, %%p0, %%p1;\n"
        "    or.b32  %%r6, %%r1, %%r11; and.b32 %%r6, %%r6, 3; setp.eq.u32 %%p1, %%r6, 0; and.pred %%p0, %%p0, %%p1;\n"
        "    @!%%p0 bra L_RB8_GEN;\n"
        "    shl.b32 %%r6, %%r3, 5; add.u32 %%r6, %%r6, %%r2;\n"
        "    and.b32 %%r7, %%r6, 7; shl.b32 %%r7, %%r7, 2;\n"
        "    shr.u32 %%r8, %%r6, 3;\n"
        "    add.u32 %%r9, %%r5, %%r8; add.u32 %%r10, %%r4, %%r7;\n"
        "    mul.wide.u32 %%rd5, %%r9, %%r1; cvt.u64.u32 %%rd6, %%r10; add.u64 %%rd5, %%rd5, %%rd6;\n"
        "    shl.b64 %%rd6, %%rd5, 2;\n"
        "    add.u64 %%rd7, %%rd3, %%rd6; ld.global.nc.v4.f32 {%%f2, %%f3, %%f4, %%f6}, [%%rd7];\n"
        "    @!%%p5 bra L_RB8_FQ;\n"
        "    add.u64 %%rd8, %%rd4, %%rd6; ld.global.nc.v4.f32 {%%f7, %%f8, %%f9, %%f10}, [%%rd8];\n"
        "    max.f32 %%f7,  %%f7,  %%f5; add.f32 %%f7,  %%f7,  %%f7;  mul.f32 %%f2, %%f2, %%f7;\n"
        "    max.f32 %%f8,  %%f8,  %%f5; add.f32 %%f8,  %%f8,  %%f8;  mul.f32 %%f3, %%f3, %%f8;\n"
        "    max.f32 %%f9,  %%f9,  %%f5; add.f32 %%f9,  %%f9,  %%f9;  mul.f32 %%f4, %%f4, %%f9;\n"
        "    max.f32 %%f10, %%f10, %%f5; add.f32 %%f10, %%f10, %%f10; mul.f32 %%f6, %%f6, %%f10;\n"
        "L_RB8_FQ:\n"
        "    mul.f32 %%f2, %%f2, %%f1; mul.f32 %%f3, %%f3, %%f1; mul.f32 %%f4, %%f4, %%f1; mul.f32 %%f6, %%f6, %%f1;\n"
        "    cvt.rn.satfinite.e4m3x2.f32 %%rs0, %%f3, %%f2;\n"
        "    cvt.rn.satfinite.e4m3x2.f32 %%rs1, %%f6, %%f4;\n"
        "    mov.b32 %%r14, {%%rs0, %%rs1};\n"
        "    add.u64 %%rd7, %%rd0, %%rd5; @%%p3 st.global.u32 [%%rd7], %%r14;\n"
        "    @!%%p4 bra L_RB8_RET;\n"
        "    mad.lo.u32 %%r12, %%r8, 36, %%r7; cvt.u64.u32 %%rd7, %%r12; add.u64 %%rd7, %%rd9, %%rd7;\n"
        "    st.shared.u32 [%%rd7], %%r14;\n"
        "    bar.sync 0;\n"
        "    mad.lo.u32 %%r12, %%r7, 36, %%r8; cvt.u64.u32 %%rd7, %%r12; add.u64 %%rd7, %%rd9, %%rd7;\n"
        "    ld.shared.u8 %%r15, [%%rd7+0];\n"
        "    ld.shared.u8 %%r16, [%%rd7+36];\n"
        "    ld.shared.u8 %%r17, [%%rd7+72];\n"
        "    ld.shared.u8 %%r18, [%%rd7+108];\n"
        "    shl.b32 %%r16, %%r16, 8;  or.b32 %%r15, %%r15, %%r16;\n"
        "    shl.b32 %%r17, %%r17, 16; or.b32 %%r15, %%r15, %%r17;\n"
        "    shl.b32 %%r18, %%r18, 24; or.b32 %%r15, %%r15, %%r18;\n"
        "    add.u32 %%r9, %%r4, %%r8; add.u32 %%r10, %%r5, %%r7;\n"
        "    mul.wide.u32 %%rd5, %%r9, %%r11; cvt.u64.u32 %%rd6, %%r10; add.u64 %%rd5, %%rd5, %%rd6;\n"
        "    add.u64 %%rd5, %%rd1, %%rd5; st.global.u32 [%%rd5], %%r15;\n"
        "    ret;\n"
        "L_RB8_GEN:\n"
        "    mov.u32 %%r6, 0;\n"
        "L_RB8_LD:\n"
        "    setp.ge.u32 %%p0, %%r6, 32; @%%p0 bra L_RB8_BAR;\n"
        "    add.u32 %%r7, %%r3, %%r6;\n" /* ly */
        "    add.u32 %%r8, %%r5, %%r7;\n" /* global row */
        "    add.u32 %%r9, %%r4, %%r2;\n" /* global col */
        "    setp.lt.u32 %%p1, %%r8, %%r0; setp.lt.u32 %%p2, %%r9, %%r1; and.pred %%p1, %%p1, %%p2;\n"
        "    @!%%p1 bra L_RB8_LN;\n"
        "    mul.wide.u32 %%rd5, %%r8, %%r1; cvt.u64.u32 %%rd6, %%r9; add.u64 %%rd5, %%rd5, %%rd6;\n"
        "    shl.b64 %%rd6, %%rd5, 2;\n"
        "    add.u64 %%rd7, %%rd3, %%rd6; ld.global.nc.f32 %%f2, [%%rd7];\n"
        "    @!%%p5 bra L_RB8_QUANT;\n"
        "    add.u64 %%rd8, %%rd4, %%rd6; ld.global.nc.f32 %%f3, [%%rd8];\n"
        "    max.f32 %%f3, %%f3, %%f5; add.f32 %%f3, %%f3, %%f3; mul.f32 %%f2, %%f2, %%f3;\n"
        "L_RB8_QUANT:\n"
        "    mul.f32 %%f2, %%f2, %%f1;\n"
        "    cvt.rn.satfinite.e4m3x2.f32 %%rs0, %%f5, %%f2;\n"
        "    add.u64 %%rd7, %%rd0, %%rd5; @%%p3 st.global.u8 [%%rd7], %%rs0;\n"
        "    mad.lo.u32 %%r10, %%r7, 33, %%r2; cvt.u64.u32 %%rd7, %%r10; add.u64 %%rd7, %%rd9, %%rd7;\n"
        "    @%%p4 st.shared.u8 [%%rd7], %%rs0;\n"
        "L_RB8_LN:\n"
        "    add.u32 %%r6, %%r6, 8; bra L_RB8_LD;\n"
        "L_RB8_BAR:\n"
        "    @!%%p4 bra L_RB8_RET;\n"
        "    bar.sync 0;\n"
        "    mov.u32 %%r6, 0;\n"
        "L_RB8_ST:\n"
        "    setp.ge.u32 %%p0, %%r6, 32; @%%p0 bra L_RB8_RET;\n"
        "    add.u32 %%r7, %%r3, %%r6;\n" /* ly = col offset in tile */
        "    add.u32 %%r8, %%r4, %%r7;\n" /* global col (dst row) */
        "    add.u32 %%r9, %%r5, %%r2;\n" /* global row (dst col) */
        "    setp.lt.u32 %%p1, %%r8, %%r1; setp.lt.u32 %%p2, %%r9, %%r0; and.pred %%p1, %%p1, %%p2;\n"
        "    @!%%p1 bra L_RB8_SN;\n"
        "    mad.lo.u32 %%r10, %%r2, 33, %%r7; cvt.u64.u32 %%rd7, %%r10; add.u64 %%rd7, %%rd9, %%rd7;\n"
        "    ld.shared.u8 %%rs0, [%%rd7];\n"
        "    mul.wide.u32 %%rd5, %%r8, %%r11; cvt.u64.u32 %%rd6, %%r9; add.u64 %%rd5, %%rd5, %%rd6;\n"
        "    add.u64 %%rd5, %%rd1, %%rd5; st.global.u8 [%%rd5], %%rs0;\n"
        "L_RB8_SN:\n"
        "    add.u32 %%r6, %%r6, 8; bra L_RB8_ST;\n"
        "L_RB8_RET: ret;\n}\n\n"
    );
    /* BF16-input FP8 ops (pure sm_89: dual quant + optional ReLU^2 bwd, fused RMSNorm/ReLU^2 -> BF16+FP8,
     * BF16 RMSNorm bwd + resid add, BF16 absmax scale + optional ReLU^2 bwd). */
    fputs(
        ".visible .entry lat_quant_dual_fp8_bf16(\n"
        "    .param .u64 p_out_fp8, .param .u64 p_out_fp8_t, .param .u64 p_scale,\n"
        "    .param .u64 p_grad_out, .param .u64 p_pre,\n"
        "    .param .u32 p_rows, .param .u32 p_cols, .param .u32 p_t_stride\n"
        ") {\n"
        "    .shared .align 4 .b8 tile[1152];\n"
        "    .reg .pred %p<7>;\n"
        "    .reg .b16  %rs<6>;\n"
        "    .reg .b32  %r<20>;\n"
        "    .reg .b64  %rd<10>;\n"
        "    .reg .f32  %f<10>;\n"
        "    ld.param.u64 %rd0, [p_out_fp8]; ld.param.u64 %rd1, [p_out_fp8_t];\n"
        "    ld.param.u64 %rd2, [p_scale];   ld.param.u64 %rd3, [p_grad_out];\n"
        "    ld.param.u64 %rd4, [p_pre];\n"
        "    ld.param.u32 %r0,  [p_rows];    ld.param.u32 %r1,  [p_cols];\n"
        "    ld.param.u32 %r11, [p_t_stride];\n"
        "    setp.ne.u64 %p3, %rd0, 0;\n"
        "    setp.ne.u64 %p4, %rd1, 0;\n"
        "    setp.ne.u64 %p5, %rd4, 0;\n"
        "    ld.global.nc.f32 %f0, [%rd2]; max.f32 %f0, %f0, 0f2B8CBCCC; rcp.approx.f32 %f1, %f0;\n"
        "    mov.f32 %f5, 0f00000000;\n"
        "    mov.u32 %r2, %tid.x; mov.u32 %r3, %tid.y;\n"
        "    mov.u32 %r4, %ctaid.x; shl.b32 %r4, %r4, 5;\n"
        "    mov.u32 %r5, %ctaid.y; shl.b32 %r5, %r5, 5;\n"
        "    mov.u64 %rd9, tile;\n"
        "    /* Fast vectorized 4-elem path when tile is in-bounds and cols/t_stride are multiples of 4 */\n"
        "    add.u32 %r6, %r5, 32; setp.le.u32 %p0, %r6, %r0;\n"
        "    add.u32 %r6, %r4, 32; setp.le.u32 %p1, %r6, %r1; and.pred %p0, %p0, %p1;\n"
        "    or.b32  %r6, %r1, %r11; and.b32 %r6, %r6, 3; setp.eq.u32 %p1, %r6, 0; and.pred %p0, %p0, %p1;\n"
        "    @!%p0 bra L_QB8_GEN;\n"
        "    shl.b32 %r6, %r3, 5; add.u32 %r6, %r6, %r2;\n"
        "    and.b32 %r7, %r6, 7; shl.b32 %r7, %r7, 2;\n"   /* tx*4 = 0,4..28 */
        "    shr.u32 %r8, %r6, 3;\n"                        /* ty = 0..31 */
        "    add.u32 %r9, %r5, %r8; add.u32 %r10, %r4, %r7;\n"
        "    mul.wide.u32 %rd5, %r9, %r1; cvt.u64.u32 %rd6, %r10; add.u64 %rd5, %rd5, %rd6;\n"
        "    shl.b64 %rd6, %rd5, 1;\n"
        "    add.u64 %rd7, %rd3, %rd6; ld.global.nc.v2.b32 {%r12, %r13}, [%rd7];\n"
        "    mov.b32 {%rs1, %rs2}, %r12; mov.b32 {%rs3, %rs4}, %r13;\n"
        "    cvt.f32.bf16 %f2, %rs1; cvt.f32.bf16 %f3, %rs2; cvt.f32.bf16 %f4, %rs3; cvt.f32.bf16 %f6, %rs4;\n"
        "    @!%p5 bra L_QB8_FQ;\n"
        "    add.u64 %rd8, %rd4, %rd6; ld.global.nc.v2.b32 {%r12, %r13}, [%rd8];\n"
        "    mov.b32 {%rs1, %rs2}, %r12; mov.b32 {%rs3, %rs4}, %r13;\n"
        "    cvt.f32.bf16 %f7, %rs1; max.f32 %f7, %f7, %f5; add.f32 %f7, %f7, %f7; mul.f32 %f2, %f2, %f7;\n"
        "    cvt.f32.bf16 %f8, %rs2; max.f32 %f8, %f8, %f5; add.f32 %f8, %f8, %f8; mul.f32 %f3, %f3, %f8;\n"
        "    cvt.f32.bf16 %f9, %rs3; max.f32 %f9, %f9, %f5; add.f32 %f9, %f9, %f9; mul.f32 %f4, %f4, %f9;\n"
        "    cvt.f32.bf16 %f7, %rs4; max.f32 %f7, %f7, %f5; add.f32 %f7, %f7, %f7; mul.f32 %f6, %f6, %f7;\n"
        "L_QB8_FQ:\n"
        "    mul.f32 %f2, %f2, %f1; mul.f32 %f3, %f3, %f1; mul.f32 %f4, %f4, %f1; mul.f32 %f6, %f6, %f1;\n"
        "    cvt.rn.satfinite.e4m3x2.f32 %rs0, %f3, %f2;\n"
        "    cvt.rn.satfinite.e4m3x2.f32 %rs1, %f6, %f4;\n"
        "    mov.b32 %r14, {%rs0, %rs1};\n"
        "    add.u64 %rd7, %rd0, %rd5; @%p3 st.global.u32 [%rd7], %r14;\n"
        "    @!%p4 bra L_QB8_RET;\n"
        "    mad.lo.u32 %r12, %r8, 36, %r7; cvt.u64.u32 %rd7, %r12; add.u64 %rd7, %rd9, %rd7;\n"
        "    st.shared.u32 [%rd7], %r14;\n"
        "    bar.sync 0;\n"
        "    mad.lo.u32 %r12, %r7, 36, %r8; cvt.u64.u32 %rd7, %r12; add.u64 %rd7, %rd9, %rd7;\n"
        "    ld.shared.u8 %r15, [%rd7+0];\n"
        "    ld.shared.u8 %r16, [%rd7+36];\n"
        "    ld.shared.u8 %r17, [%rd7+72];\n"
        "    ld.shared.u8 %r18, [%rd7+108];\n"
        "    shl.b32 %r16, %r16, 8;  or.b32 %r15, %r15, %r16;\n"
        "    shl.b32 %r17, %r17, 16; or.b32 %r15, %r15, %r17;\n"
        "    shl.b32 %r18, %r18, 24; or.b32 %r15, %r15, %r18;\n"
        "    add.u32 %r9, %r4, %r8; add.u32 %r10, %r5, %r7;\n"
        "    mul.wide.u32 %rd5, %r9, %r11; cvt.u64.u32 %rd6, %r10; add.u64 %rd5, %rd5, %rd6;\n"
        "    add.u64 %rd5, %rd1, %rd5; st.global.u32 [%rd5], %r15;\n"
        "    ret;\n"
        "L_QB8_GEN:\n"
        "    mov.u32 %r6, 0;\n"
        "L_QB8_LD:\n"
        "    setp.ge.u32 %p0, %r6, 32; @%p0 bra L_QB8_BAR;\n"
        "    add.u32 %r7, %r3, %r6; add.u32 %r8, %r5, %r7; add.u32 %r9, %r4, %r2;\n"
        "    setp.lt.u32 %p1, %r8, %r0; setp.lt.u32 %p2, %r9, %r1; and.pred %p1, %p1, %p2;\n"
        "    @!%p1 bra L_QB8_LN;\n"
        "    mul.wide.u32 %rd5, %r8, %r1; cvt.u64.u32 %rd6, %r9; add.u64 %rd5, %rd5, %rd6;\n"
        "    shl.b64 %rd6, %rd5, 1;\n"
        "    add.u64 %rd7, %rd3, %rd6; ld.global.nc.u16 %rs1, [%rd7]; cvt.f32.bf16 %f2, %rs1;\n"
        "    @!%p5 bra L_QB8_Q;\n"
        "    add.u64 %rd8, %rd4, %rd6; ld.global.nc.u16 %rs2, [%rd8]; cvt.f32.bf16 %f3, %rs2;\n"
        "    max.f32 %f3, %f3, %f5; add.f32 %f3, %f3, %f3; mul.f32 %f2, %f2, %f3;\n"
        "L_QB8_Q:\n"
        "    mul.f32 %f2, %f2, %f1;\n"
        "    cvt.rn.satfinite.e4m3x2.f32 %rs0, %f5, %f2;\n"
        "    add.u64 %rd7, %rd0, %rd5; @%p3 st.global.u8 [%rd7], %rs0;\n"
        "    mad.lo.u32 %r10, %r7, 33, %r2; cvt.u64.u32 %rd7, %r10; add.u64 %rd7, %rd9, %rd7;\n"
        "    @%p4 st.shared.u8 [%rd7], %rs0;\n"
        "L_QB8_LN:\n"
        "    add.u32 %r6, %r6, 8; bra L_QB8_LD;\n"
        "L_QB8_BAR:\n"
        "    @!%p4 bra L_QB8_RET;\n"
        "    bar.sync 0;\n"
        "    mov.u32 %r6, 0;\n"
        "L_QB8_ST:\n"
        "    setp.ge.u32 %p0, %r6, 32; @%p0 bra L_QB8_RET;\n"
        "    add.u32 %r7, %r3, %r6; add.u32 %r8, %r4, %r7; add.u32 %r9, %r5, %r2;\n"
        "    setp.lt.u32 %p1, %r8, %r1; setp.lt.u32 %p2, %r9, %r0; and.pred %p1, %p1, %p2;\n"
        "    @!%p1 bra L_QB8_SN;\n"
        "    mad.lo.u32 %r10, %r2, 33, %r7; cvt.u64.u32 %rd7, %r10; add.u64 %rd7, %rd9, %rd7;\n"
        "    ld.shared.u8 %rs0, [%rd7];\n"
        "    mul.wide.u32 %rd5, %r8, %r11; cvt.u64.u32 %rd6, %r9; add.u64 %rd5, %rd5, %rd6;\n"
        "    add.u64 %rd5, %rd1, %rd5; st.global.u8 [%rd5], %rs0;\n"
        "L_QB8_SN:\n"
        "    add.u32 %r6, %r6, 8; bra L_QB8_ST;\n"
        "L_QB8_RET: ret;\n}\n\n"

        ".visible .entry lat_rmsnorm_fp8_bf16(\n"
        "    .param .u64 p_xout, .param .u64 p_out_b, .param .u64 p_out_fp8, .param .u64 p_scales,\n"
        "    .param .u64 p_in, .param .u64 p_add, .param .u64 p_w,\n"
        "    .param .u32 p_cols, .param .f32 p_eps\n"
        ") {\n"
        "    .shared .align 16 .b8 rsm8[64];\n"
        "    .reg .pred %p<5>;\n"
        "    .reg .b16  %h<12>;\n"
        "    .reg .b32  %r<16>;\n"
        "    .reg .f32  %f<18>;\n"
        "    .reg .u64  %rd<16>;\n"
        "    ld.param.u64 %rd12, [p_xout];\n"
        "    ld.param.u64 %rd0,  [p_out_b];\n"
        "    ld.param.u64 %rd1,  [p_out_fp8];\n"
        "    ld.param.u64 %rd2,  [p_scales];\n"
        "    ld.param.u64 %rd3,  [p_in];\n"
        "    ld.param.u64 %rd13, [p_add];\n"
        "    ld.param.u64 %rd4,  [p_w];\n"
        "    ld.param.u32 %r0,   [p_cols];\n"
        "    ld.param.f32 %f0,   [p_eps];\n"
        "    setp.ne.u64 %p4, %rd13, 0;\n"
        "    mov.u32 %r1, %ctaid.x; mov.u32 %r2, %tid.x; shr.u32 %r3, %r0, 2;\n"
        "    mul.wide.u32 %rd5, %r1, %r0; shl.b64 %rd5, %rd5, 1;\n"
        "    add.u64 %rd6, %rd3, %rd5; add.u64 %rd7, %rd0, %rd5;\n"
        "    add.u64 %rd14, %rd13, %rd5; add.u64 %rd15, %rd12, %rd5;\n"
        "    mov.f32 %f1, 0f00000000; mov.u32 %r4, %r2;\n"
        "L_RN8B_SQ:\n"
        "    setp.ge.u32 %p0, %r4, %r3; @%p0 bra L_RN8B_R1;\n"
        "    cvt.u64.u32 %rd8, %r4; shl.b64 %rd8, %rd8, 3;\n"
        "    add.u64 %rd9, %rd6, %rd8; ld.global.nc.v2.b32 {%r10, %r11}, [%rd9];\n"
        "    mov.b32 {%h0, %h1}, %r10; mov.b32 {%h2, %h3}, %r11;\n"
        "    cvt.f32.bf16 %f2, %h0; cvt.f32.bf16 %f3, %h1; cvt.f32.bf16 %f4, %h2; cvt.f32.bf16 %f5, %h3;\n"
        "    @!%p4 bra L_RN8B_NA;\n"
        "    add.u64 %rd9, %rd14, %rd8; ld.global.nc.v2.b32 {%r10, %r11}, [%rd9];\n"
        "    mov.b32 {%h0, %h1}, %r10; mov.b32 {%h2, %h3}, %r11;\n"
        "    cvt.f32.bf16 %f6, %h0; cvt.f32.bf16 %f7, %h1; cvt.f32.bf16 %f8, %h2; cvt.f32.bf16 %f9, %h3;\n"
        "    add.f32 %f2, %f2, %f6; add.f32 %f3, %f3, %f7; add.f32 %f4, %f4, %f8; add.f32 %f5, %f5, %f9;\n"
        "    cvt.rn.bf16x2.f32 %r10, %f3, %f2; cvt.rn.bf16x2.f32 %r11, %f5, %f4;\n"
        "    add.u64 %rd9, %rd15, %rd8; st.global.v2.b32 [%rd9], {%r10, %r11};\n"
        "L_RN8B_NA:\n"
        "    fma.rn.f32 %f1, %f2, %f2, %f1; fma.rn.f32 %f1, %f3, %f3, %f1;\n"
        "    fma.rn.f32 %f1, %f4, %f4, %f1; fma.rn.f32 %f1, %f5, %f5, %f1;\n"
        "    add.u32 %r4, %r4, 256; bra L_RN8B_SQ;\n"
        "L_RN8B_R1:\n"
        "    shfl.sync.bfly.b32 %f2, %f1, 16, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f2;\n"
        "    shfl.sync.bfly.b32 %f2, %f1, 8,  0x1f, 0xffffffff; add.f32 %f1, %f1, %f2;\n"
        "    shfl.sync.bfly.b32 %f2, %f1, 4,  0x1f, 0xffffffff; add.f32 %f1, %f1, %f2;\n"
        "    shfl.sync.bfly.b32 %f2, %f1, 2,  0x1f, 0xffffffff; add.f32 %f1, %f1, %f2;\n"
        "    shfl.sync.bfly.b32 %f2, %f1, 1,  0x1f, 0xffffffff; add.f32 %f1, %f1, %f2;\n"
        "    and.b32 %r5, %r2, 31; shr.u32 %r6, %r2, 5; mov.u64 %rd10, rsm8;\n"
        "    setp.eq.u32 %p0, %r5, 0; @!%p0 bra L_RN8B_B1;\n"
        "    shl.b32 %r7, %r6, 2; cvt.u64.u32 %rd11, %r7; add.u64 %rd11, %rd10, %rd11; st.shared.f32 [%rd11], %f1;\n"
        "L_RN8B_B1:\n"
        "    bar.sync 0;\n"
        "    ld.shared.f32 %f1, [%rd10+0];  ld.shared.f32 %f2, [%rd10+4];  add.f32 %f1, %f1, %f2;\n"
        "    ld.shared.f32 %f2, [%rd10+8];  ld.shared.f32 %f3, [%rd10+12]; add.f32 %f2, %f2, %f3; add.f32 %f1, %f1, %f2;\n"
        "    ld.shared.f32 %f2, [%rd10+16]; ld.shared.f32 %f3, [%rd10+20]; add.f32 %f2, %f2, %f3; add.f32 %f1, %f1, %f2;\n"
        "    ld.shared.f32 %f2, [%rd10+24]; ld.shared.f32 %f3, [%rd10+28]; add.f32 %f2, %f2, %f3; add.f32 %f1, %f1, %f2;\n"
        "    cvt.rn.f32.u32 %f2, %r0; rcp.approx.ftz.f32 %f2, %f2;\n"
        "    fma.rn.f32 %f1, %f1, %f2, %f0; rsqrt.approx.ftz.f32 %f1, %f1;\n" /* inv_rms */
        "    selp.u64 %rd6, %rd15, %rd6, %p4;\n"
        "    mov.f32 %f10, 0f00000000; mov.u32 %r4, %r2;\n"
        "L_RN8B_MX:\n"
        "    setp.ge.u32 %p0, %r4, %r3; @%p0 bra L_RN8B_R2;\n"
        "    cvt.u64.u32 %rd8, %r4; shl.b64 %rd8, %rd8, 3;\n"
        "    add.u64 %rd9, %rd6, %rd8; ld.global.v2.b32 {%r10, %r11}, [%rd9];\n"
        "    mov.b32 {%h0, %h1}, %r10; mov.b32 {%h2, %h3}, %r11;\n"
        "    cvt.f32.bf16 %f2, %h0; cvt.f32.bf16 %f3, %h1; cvt.f32.bf16 %f4, %h2; cvt.f32.bf16 %f5, %h3;\n"
        "    shl.b64 %rd9, %rd8, 1; add.u64 %rd9, %rd4, %rd9; ld.global.nc.v4.f32 {%f6, %f7, %f8, %f9}, [%rd9];\n"
        "    mul.f32 %f2, %f2, %f1; mul.f32 %f2, %f2, %f6;\n"
        "    mul.f32 %f3, %f3, %f1; mul.f32 %f3, %f3, %f7;\n"
        "    mul.f32 %f4, %f4, %f1; mul.f32 %f4, %f4, %f8;\n"
        "    mul.f32 %f5, %f5, %f1; mul.f32 %f5, %f5, %f9;\n"
        "    cvt.rn.bf16x2.f32 %r10, %f3, %f2; cvt.rn.bf16x2.f32 %r11, %f5, %f4;\n"
        "    add.u64 %rd9, %rd7, %rd8; st.global.v2.b32 [%rd9], {%r10, %r11};\n"
        "    abs.f32 %f2, %f2; abs.f32 %f3, %f3; abs.f32 %f4, %f4; abs.f32 %f5, %f5;\n"
        "    max.f32 %f2, %f2, %f3; max.f32 %f4, %f4, %f5; max.f32 %f2, %f2, %f4; max.f32 %f10, %f10, %f2;\n"
        "    add.u32 %r4, %r4, 256; bra L_RN8B_MX;\n"
        "L_RN8B_R2:\n"
        "    shfl.sync.bfly.b32 %f2, %f10, 16, 0x1f, 0xffffffff; max.f32 %f10, %f10, %f2;\n"
        "    shfl.sync.bfly.b32 %f2, %f10, 8,  0x1f, 0xffffffff; max.f32 %f10, %f10, %f2;\n"
        "    shfl.sync.bfly.b32 %f2, %f10, 4,  0x1f, 0xffffffff; max.f32 %f10, %f10, %f2;\n"
        "    shfl.sync.bfly.b32 %f2, %f10, 2,  0x1f, 0xffffffff; max.f32 %f10, %f10, %f2;\n"
        "    shfl.sync.bfly.b32 %f2, %f10, 1,  0x1f, 0xffffffff; max.f32 %f10, %f10, %f2;\n"
        "    setp.eq.u32 %p0, %r5, 0; @!%p0 bra L_RN8B_B2;\n"
        "    shl.b32 %r7, %r6, 2; cvt.u64.u32 %rd11, %r7; add.u64 %rd11, %rd10, %rd11; st.shared.f32 [%rd11+32], %f10;\n"
        "L_RN8B_B2:\n"
        "    bar.sync 0;\n"
        "    ld.shared.f32 %f10, [%rd10+32]; ld.shared.f32 %f2, [%rd10+36]; max.f32 %f10, %f10, %f2;\n"
        "    ld.shared.f32 %f2,  [%rd10+40]; ld.shared.f32 %f3, [%rd10+44]; max.f32 %f2, %f2, %f3; max.f32 %f10, %f10, %f2;\n"
        "    ld.shared.f32 %f2,  [%rd10+48]; ld.shared.f32 %f3, [%rd10+52]; max.f32 %f2, %f2, %f3; max.f32 %f10, %f10, %f2;\n"
        "    ld.shared.f32 %f2,  [%rd10+56]; ld.shared.f32 %f3, [%rd10+60]; max.f32 %f2, %f2, %f3; max.f32 %f10, %f10, %f2;\n"
        "    mul.f32 %f10, %f10, 0f3B124925; max.f32 %f10, %f10, 0f2B8CBCCC;\n"
        "    setp.eq.u32 %p0, %r2, 0; @!%p0 bra L_RN8B_Q0;\n"
        "    cvt.u64.u32 %rd11, %r1; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd2, %rd11; st.global.f32 [%rd11], %f10;\n"
        "L_RN8B_Q0:\n"
        "    rcp.approx.ftz.f32 %f11, %f10;\n"
        "    mul.wide.u32 %rd11, %r1, %r0; add.u64 %rd11, %rd1, %rd11;\n"
        "    mov.u32 %r4, %r2;\n"
        "L_RN8B_QL:\n"
        "    setp.ge.u32 %p0, %r4, %r3; @%p0 bra L_RN8B_DONE;\n"
        "    cvt.u64.u32 %rd8, %r4; shl.b64 %rd8, %rd8, 3;\n"
        "    add.u64 %rd9, %rd7, %rd8; ld.global.v2.b32 {%r10, %r11}, [%rd9];\n"
        "    mov.b32 {%h0, %h1}, %r10; mov.b32 {%h2, %h3}, %r11;\n"
        "    cvt.f32.bf16 %f2, %h0; cvt.f32.bf16 %f3, %h1; cvt.f32.bf16 %f4, %h2; cvt.f32.bf16 %f5, %h3;\n"
        "    mul.f32 %f2, %f2, %f11; mul.f32 %f3, %f3, %f11; mul.f32 %f4, %f4, %f11; mul.f32 %f5, %f5, %f11;\n"
        "    cvt.rn.satfinite.e4m3x2.f32 %h4, %f3, %f2; cvt.rn.satfinite.e4m3x2.f32 %h5, %f5, %f4;\n"
        "    mov.b32 %r12, {%h4, %h5};\n"
        "    cvt.u64.u32 %rd8, %r4; shl.b64 %rd8, %rd8, 2; add.u64 %rd9, %rd11, %rd8; st.global.u32 [%rd9], %r12;\n"
        "    add.u32 %r4, %r4, 256; bra L_RN8B_QL;\n"
        "L_RN8B_DONE:\n    ret;\n}\n\n"

        ".visible .entry lat_relu2_fp8_bf16(\n"
        "    .param .u64 p_out_b, .param .u64 p_out_fp8, .param .u64 p_scales,\n"
        "    .param .u64 p_in, .param .u32 p_cols\n"
        ") {\n"
        "    .shared .align 16 .b8 rlsm[32];\n"
        "    .reg .pred %p<3>;\n"
        "    .reg .b16  %h<8>;\n"
        "    .reg .b32  %r<14>;\n"
        "    .reg .f32  %f<10>;\n"
        "    .reg .u64  %rd<12>;\n"
        "    ld.param.u64 %rd0, [p_out_b];\n"
        "    ld.param.u64 %rd1, [p_out_fp8];\n"
        "    ld.param.u64 %rd2, [p_scales];\n"
        "    ld.param.u64 %rd3, [p_in];\n"
        "    ld.param.u32 %r0,  [p_cols];\n"
        "    mov.u32 %r1, %ctaid.x; mov.u32 %r2, %tid.x; shr.u32 %r3, %r0, 2;\n"
        "    mul.wide.u32 %rd4, %r1, %r0; shl.b64 %rd5, %rd4, 1;\n"
        "    add.u64 %rd6, %rd3, %rd5; add.u64 %rd7, %rd0, %rd5; add.u64 %rd8, %rd1, %rd4;\n"
        "    mov.f32 %f0, 0f00000000; mov.u32 %r4, %r2;\n"
        "L_RL8B_1:\n"
        "    setp.ge.u32 %p0, %r4, %r3; @%p0 bra L_RL8B_R;\n"
        "    cvt.u64.u32 %rd9, %r4; shl.b64 %rd9, %rd9, 3;\n"
        "    add.u64 %rd10, %rd6, %rd9; ld.global.nc.v2.b32 {%r8, %r9}, [%rd10];\n"
        "    mov.b32 {%h0, %h1}, %r8; mov.b32 {%h2, %h3}, %r9;\n"
        "    cvt.f32.bf16 %f1, %h0; max.f32 %f1, %f1, 0f00000000; mul.f32 %f1, %f1, %f1;\n"
        "    cvt.f32.bf16 %f2, %h1; max.f32 %f2, %f2, 0f00000000; mul.f32 %f2, %f2, %f2;\n"
        "    cvt.f32.bf16 %f3, %h2; max.f32 %f3, %f3, 0f00000000; mul.f32 %f3, %f3, %f3;\n"
        "    cvt.f32.bf16 %f4, %h3; max.f32 %f4, %f4, 0f00000000; mul.f32 %f4, %f4, %f4;\n"
        "    cvt.rn.bf16x2.f32 %r8, %f2, %f1; cvt.rn.bf16x2.f32 %r9, %f4, %f3;\n"
        "    add.u64 %rd10, %rd7, %rd9; st.global.v2.b32 [%rd10], {%r8, %r9};\n"
        "    max.f32 %f1, %f1, %f2; max.f32 %f3, %f3, %f4; max.f32 %f1, %f1, %f3; max.f32 %f0, %f0, %f1;\n"
        "    add.u32 %r4, %r4, 256; bra L_RL8B_1;\n"
        "L_RL8B_R:\n"
        "    shfl.sync.bfly.b32 %f1, %f0, 16, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;\n"
        "    shfl.sync.bfly.b32 %f1, %f0, 8,  0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;\n"
        "    shfl.sync.bfly.b32 %f1, %f0, 4,  0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;\n"
        "    shfl.sync.bfly.b32 %f1, %f0, 2,  0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;\n"
        "    shfl.sync.bfly.b32 %f1, %f0, 1,  0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;\n"
        "    and.b32 %r5, %r2, 31; shr.u32 %r6, %r2, 5; mov.u64 %rd11, rlsm;\n"
        "    setp.eq.u32 %p0, %r5, 0; @!%p0 bra L_RL8B_B;\n"
        "    shl.b32 %r7, %r6, 2; cvt.u64.u32 %rd10, %r7; add.u64 %rd10, %rd11, %rd10; st.shared.f32 [%rd10], %f0;\n"
        "L_RL8B_B:\n"
        "    bar.sync 0;\n"
        "    ld.shared.f32 %f0, [%rd11+0];  ld.shared.f32 %f1, [%rd11+4];  max.f32 %f0, %f0, %f1;\n"
        "    ld.shared.f32 %f1, [%rd11+8];  ld.shared.f32 %f2, [%rd11+12]; max.f32 %f1, %f1, %f2; max.f32 %f0, %f0, %f1;\n"
        "    ld.shared.f32 %f1, [%rd11+16]; ld.shared.f32 %f2, [%rd11+20]; max.f32 %f1, %f1, %f2; max.f32 %f0, %f0, %f1;\n"
        "    ld.shared.f32 %f1, [%rd11+24]; ld.shared.f32 %f2, [%rd11+28]; max.f32 %f1, %f1, %f2; max.f32 %f0, %f0, %f1;\n"
        "    mul.f32 %f0, %f0, 0f3B124925; max.f32 %f0, %f0, 0f2B8CBCCC;\n"
        "    setp.eq.u32 %p0, %r2, 0; @!%p0 bra L_RL8B_Q;\n"
        "    cvt.u64.u32 %rd10, %r1; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd2, %rd10; st.global.f32 [%rd10], %f0;\n"
        "L_RL8B_Q:\n"
        "    rcp.approx.ftz.f32 %f5, %f0; mov.u32 %r4, %r2;\n"
        "L_RL8B_2:\n"
        "    setp.ge.u32 %p0, %r4, %r3; @%p0 bra L_RL8B_DONE;\n"
        "    cvt.u64.u32 %rd9, %r4; shl.b64 %rd9, %rd9, 3;\n"
        "    add.u64 %rd10, %rd7, %rd9; ld.global.v2.b32 {%r8, %r9}, [%rd10];\n"
        "    mov.b32 {%h0, %h1}, %r8; mov.b32 {%h2, %h3}, %r9;\n"
        "    cvt.f32.bf16 %f1, %h0; cvt.f32.bf16 %f2, %h1; cvt.f32.bf16 %f3, %h2; cvt.f32.bf16 %f4, %h3;\n"
        "    mul.f32 %f1, %f1, %f5; mul.f32 %f2, %f2, %f5; mul.f32 %f3, %f3, %f5; mul.f32 %f4, %f4, %f5;\n"
        "    cvt.rn.satfinite.e4m3x2.f32 %h4, %f2, %f1; cvt.rn.satfinite.e4m3x2.f32 %h5, %f4, %f3;\n"
        "    mov.b32 %r10, {%h4, %h5};\n"
        "    cvt.u64.u32 %rd9, %r4; shl.b64 %rd9, %rd9, 2; add.u64 %rd10, %rd8, %rd9; st.global.u32 [%rd10], %r10;\n"
        "    add.u32 %r4, %r4, 256; bra L_RL8B_2;\n"
        "L_RL8B_DONE:\n    ret;\n}\n\n"

        ".visible .entry lat_rmsnorm_bwd_bf16_s89(\n"
        "    .param .u64 p_dx, .param .u64 p_dw, .param .u64 p_dy, .param .u64 p_in,\n"
        "    .param .u64 p_w, .param .u64 p_radd, .param .u32 p_cols, .param .u32 p_rows\n"
        ") {\n"
        "    .shared .align 16 .b8 rbsm8[64];\n"
        "    .reg .pred %p<5>;\n"
        "    .reg .b16  %h<12>;\n"
        "    .reg .b32  %r<16>;\n"
        "    .reg .f32  %f<26>;\n"
        "    .reg .u64  %rd<15>;\n"
        "    ld.param.u64 %rd0, [p_dx]; ld.param.u64 %rd1, [p_dw];\n"
        "    ld.param.u64 %rd2, [p_dy]; ld.param.u64 %rd3, [p_in];\n"
        "    ld.param.u64 %rd4, [p_w];  ld.param.u64 %rd5, [p_radd];\n"
        "    ld.param.u32 %r0,  [p_cols]; ld.param.u32 %r14, [p_rows];\n"
        "    setp.ne.u64 %p3, %rd5, 0;\n"
        "    mov.u32 %r1, %ctaid.x; mov.u32 %r2, %tid.x; shr.u32 %r3, %r0, 2;\n"
        "    setp.le.u32 %p4, %r3, 256; @!%p4 bra L_RNB8_GEN;\n"
        "    /* Fast single-pass register-resident path (cols <= 1024): 0 reloads + 32x fewer atomics! */\n"
        "    setp.lt.u32 %p4, %r2, %r3;\n"
        "    cvt.u64.u32 %rd11, %r2; shl.b64 %rd11, %rd11, 3;\n"
        "    mov.f32 %f10, 0f00000000; mov.f32 %f11, 0f00000000; mov.f32 %f12, 0f00000000; mov.f32 %f13, 0f00000000;\n"
        "    @!%p4 bra L_RNB8_FW0;\n"
        "    shl.b64 %rd12, %rd11, 1; add.u64 %rd12, %rd4, %rd12;\n"
        "    ld.global.nc.v4.f32 {%f10, %f11, %f12, %f13}, [%rd12];\n"
        "L_RNB8_FW0:\n"
        "    mov.f32 %f22, 0f00000000; mov.f32 %f23, 0f00000000; mov.f32 %f24, 0f00000000; mov.f32 %f25, 0f00000000;\n"
        "    cvt.rn.f32.u32 %f18, %r0; rcp.approx.ftz.f32 %f18, %f18;\n"
        "    mov.u32 %r15, %nctaid.x; and.b32 %r5, %r2, 31; shr.u32 %r6, %r2, 5; mov.u64 %rd13, rbsm8;\n"
        "L_RNB8_FLOOP:\n"
        "    setp.ge.u32 %p0, %r1, %r14; @%p0 bra L_RNB8_FDONE;\n"
        "    mul.wide.u32 %rd6, %r1, %r0; shl.b64 %rd6, %rd6, 1; add.u64 %rd6, %rd6, %rd11;\n"
        "    mov.f32 %f0, 0f00000000; mov.f32 %f1, 0f00000000;\n"
        "    @!%p4 bra L_RNB8_FRED;\n"
        "    add.u64 %rd12, %rd3, %rd6; ld.global.nc.v2.b32 {%r8, %r9}, [%rd12];\n"
        "    mov.b32 {%h0, %h1}, %r8; mov.b32 {%h2, %h3}, %r9;\n"
        "    cvt.f32.bf16 %f2, %h0; cvt.f32.bf16 %f3, %h1; cvt.f32.bf16 %f4, %h2; cvt.f32.bf16 %f5, %h3;\n"
        "    add.u64 %rd12, %rd2, %rd6; ld.global.nc.v2.b32 {%r8, %r9}, [%rd12];\n"
        "    mov.b32 {%h0, %h1}, %r8; mov.b32 {%h2, %h3}, %r9;\n"
        "    cvt.f32.bf16 %f6, %h0; cvt.f32.bf16 %f7, %h1; cvt.f32.bf16 %f8, %h2; cvt.f32.bf16 %f9, %h3;\n"
        "    fma.rn.f32 %f0, %f2, %f2, %f0; fma.rn.f32 %f0, %f3, %f3, %f0;\n"
        "    fma.rn.f32 %f0, %f4, %f4, %f0; fma.rn.f32 %f0, %f5, %f5, %f0;\n"
        "    mul.f32 %f14, %f6, %f10; fma.rn.f32 %f1, %f14, %f2, %f1;\n"
        "    mul.f32 %f15, %f7, %f11; fma.rn.f32 %f1, %f15, %f3, %f1;\n"
        "    mul.f32 %f16, %f8, %f12; fma.rn.f32 %f1, %f16, %f4, %f1;\n"
        "    mul.f32 %f17, %f9, %f13; fma.rn.f32 %f1, %f17, %f5, %f1;\n"
        "L_RNB8_FRED:\n"
        "    shfl.sync.bfly.b32 %f20, %f0, 16, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f20;\n"
        "    shfl.sync.bfly.b32 %f20, %f0, 8,  0x1f, 0xffffffff; add.f32 %f0, %f0, %f20;\n"
        "    shfl.sync.bfly.b32 %f20, %f0, 4,  0x1f, 0xffffffff; add.f32 %f0, %f0, %f20;\n"
        "    shfl.sync.bfly.b32 %f20, %f0, 2,  0x1f, 0xffffffff; add.f32 %f0, %f0, %f20;\n"
        "    shfl.sync.bfly.b32 %f20, %f0, 1,  0x1f, 0xffffffff; add.f32 %f0, %f0, %f20;\n"
        "    shfl.sync.bfly.b32 %f20, %f1, 16, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f20;\n"
        "    shfl.sync.bfly.b32 %f20, %f1, 8,  0x1f, 0xffffffff; add.f32 %f1, %f1, %f20;\n"
        "    shfl.sync.bfly.b32 %f20, %f1, 4,  0x1f, 0xffffffff; add.f32 %f1, %f1, %f20;\n"
        "    shfl.sync.bfly.b32 %f20, %f1, 2,  0x1f, 0xffffffff; add.f32 %f1, %f1, %f20;\n"
        "    shfl.sync.bfly.b32 %f20, %f1, 1,  0x1f, 0xffffffff; add.f32 %f1, %f1, %f20;\n"
        "    setp.eq.u32 %p0, %r5, 0; @!%p0 bra L_RNB8_FB1;\n"
        "    shl.b32 %r7, %r6, 2; cvt.u64.u32 %rd12, %r7; add.u64 %rd12, %rd13, %rd12;\n"
        "    st.shared.f32 [%rd12], %f0; st.shared.f32 [%rd12+32], %f1;\n"
        "L_RNB8_FB1:\n"
        "    bar.sync 0;\n"
        "    ld.shared.f32 %f0, [%rd13+0];  ld.shared.f32 %f20, [%rd13+4];  add.f32 %f0, %f0, %f20;\n"
        "    ld.shared.f32 %f20, [%rd13+8]; ld.shared.f32 %f21, [%rd13+12]; add.f32 %f20, %f20, %f21; add.f32 %f0, %f0, %f20;\n"
        "    ld.shared.f32 %f20, [%rd13+16]; ld.shared.f32 %f21, [%rd13+20]; add.f32 %f20, %f20, %f21; add.f32 %f0, %f0, %f20;\n"
        "    ld.shared.f32 %f20, [%rd13+24]; ld.shared.f32 %f21, [%rd13+28]; add.f32 %f20, %f20, %f21; add.f32 %f0, %f0, %f20;\n"
        "    ld.shared.f32 %f1, [%rd13+32]; ld.shared.f32 %f20, [%rd13+36]; add.f32 %f1, %f1, %f20;\n"
        "    ld.shared.f32 %f20, [%rd13+40]; ld.shared.f32 %f21, [%rd13+44]; add.f32 %f20, %f20, %f21; add.f32 %f1, %f1, %f20;\n"
        "    ld.shared.f32 %f20, [%rd13+48]; ld.shared.f32 %f21, [%rd13+52]; add.f32 %f20, %f20, %f21; add.f32 %f1, %f1, %f20;\n"
        "    ld.shared.f32 %f20, [%rd13+56]; ld.shared.f32 %f21, [%rd13+60]; add.f32 %f20, %f20, %f21; add.f32 %f1, %f1, %f20;\n"
        "    fma.rn.f32 %f0, %f0, %f18, 0f358637BD; rsqrt.approx.ftz.f32 %f0, %f0;\n"
        "    mul.f32 %f19, %f0, %f0; mul.f32 %f19, %f19, %f1; mul.f32 %f19, %f19, %f18;\n"
        "    @!%p4 bra L_RNB8_FNEXT;\n"
        "    mul.f32 %f20, %f6, %f2; fma.rn.f32 %f22, %f20, %f0, %f22;\n"
        "    mul.f32 %f20, %f7, %f3; fma.rn.f32 %f23, %f20, %f0, %f23;\n"
        "    mul.f32 %f20, %f8, %f4; fma.rn.f32 %f24, %f20, %f0, %f24;\n"
        "    mul.f32 %f20, %f9, %f5; fma.rn.f32 %f25, %f20, %f0, %f25;\n"
        "    mul.f32 %f2, %f2, %f19; sub.f32 %f14, %f14, %f2; mul.f32 %f14, %f14, %f0;\n"
        "    mul.f32 %f3, %f3, %f19; sub.f32 %f15, %f15, %f3; mul.f32 %f15, %f15, %f0;\n"
        "    mul.f32 %f4, %f4, %f19; sub.f32 %f16, %f16, %f4; mul.f32 %f16, %f16, %f0;\n"
        "    mul.f32 %f5, %f5, %f19; sub.f32 %f17, %f17, %f5; mul.f32 %f17, %f17, %f0;\n"
        "    @!%p3 bra L_RNB8_FST;\n"
        "    add.u64 %rd12, %rd5, %rd6; ld.global.nc.v2.b32 {%r8, %r9}, [%rd12];\n"
        "    mov.b32 {%h0, %h1}, %r8; mov.b32 {%h2, %h3}, %r9;\n"
        "    cvt.f32.bf16 %f2, %h0; cvt.f32.bf16 %f3, %h1; cvt.f32.bf16 %f4, %h2; cvt.f32.bf16 %f5, %h3;\n"
        "    add.f32 %f14, %f14, %f2; add.f32 %f15, %f15, %f3; add.f32 %f16, %f16, %f4; add.f32 %f17, %f17, %f5;\n"
        "L_RNB8_FST:\n"
        "    cvt.rn.bf16x2.f32 %r8, %f15, %f14; cvt.rn.bf16x2.f32 %r9, %f17, %f16;\n"
        "    add.u64 %rd12, %rd0, %rd6; st.global.v2.b32 [%rd12], {%r8, %r9};\n"
        "L_RNB8_FNEXT:\n"
        "    bar.sync 0;\n"
        "    add.u32 %r1, %r1, %r15; bra L_RNB8_FLOOP;\n"
        "L_RNB8_FDONE:\n"
        "    @!%p4 bra L_RNB8_DONE;\n"
        "    shl.b64 %rd12, %rd11, 1; add.u64 %rd12, %rd1, %rd12;\n"
        "    red.global.add.f32 [%rd12+0],  %f22; red.global.add.f32 [%rd12+4],  %f23;\n"
        "    red.global.add.f32 [%rd12+8],  %f24; red.global.add.f32 [%rd12+12], %f25;\n"
        "    ret;\n"
        "L_RNB8_GEN:\n"
        "    mul.wide.u32 %rd6, %r1, %r0; shl.b64 %rd6, %rd6, 1;\n"
        "    add.u64 %rd7, %rd2, %rd6; add.u64 %rd8, %rd3, %rd6;\n"
        "    add.u64 %rd9, %rd0, %rd6; add.u64 %rd10, %rd5, %rd6;\n"
        "    mov.f32 %f0, 0f00000000; mov.f32 %f1, 0f00000000; mov.u32 %r4, %r2;\n"
        "L_RNB8_S1:\n"
        "    setp.ge.u32 %p0, %r4, %r3; @%p0 bra L_RNB8_RED;\n"
        "    cvt.u64.u32 %rd11, %r4; shl.b64 %rd11, %rd11, 3;\n"
        "    add.u64 %rd12, %rd8, %rd11; ld.global.nc.v2.b32 {%r8, %r9}, [%rd12];\n"
        "    mov.b32 {%h0, %h1}, %r8; mov.b32 {%h2, %h3}, %r9;\n"
        "    cvt.f32.bf16 %f2, %h0; cvt.f32.bf16 %f3, %h1; cvt.f32.bf16 %f4, %h2; cvt.f32.bf16 %f5, %h3;\n"
        "    add.u64 %rd12, %rd7, %rd11; ld.global.nc.v2.b32 {%r8, %r9}, [%rd12];\n"
        "    mov.b32 {%h0, %h1}, %r8; mov.b32 {%h2, %h3}, %r9;\n"
        "    cvt.f32.bf16 %f6, %h0; cvt.f32.bf16 %f7, %h1; cvt.f32.bf16 %f8, %h2; cvt.f32.bf16 %f9, %h3;\n"
        "    shl.b64 %rd12, %rd11, 1; add.u64 %rd12, %rd4, %rd12; ld.global.nc.v4.f32 {%f10, %f11, %f12, %f13}, [%rd12];\n"
        "    fma.rn.f32 %f0, %f2, %f2, %f0; fma.rn.f32 %f0, %f3, %f3, %f0;\n"
        "    fma.rn.f32 %f0, %f4, %f4, %f0; fma.rn.f32 %f0, %f5, %f5, %f0;\n"
        "    mul.f32 %f6, %f6, %f10; fma.rn.f32 %f1, %f6, %f2, %f1;\n"
        "    mul.f32 %f7, %f7, %f11; fma.rn.f32 %f1, %f7, %f3, %f1;\n"
        "    mul.f32 %f8, %f8, %f12; fma.rn.f32 %f1, %f8, %f4, %f1;\n"
        "    mul.f32 %f9, %f9, %f13; fma.rn.f32 %f1, %f9, %f5, %f1;\n"
        "    add.u32 %r4, %r4, 256; bra L_RNB8_S1;\n"
        "L_RNB8_RED:\n"
        "    shfl.sync.bfly.b32 %f2, %f0, 16, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;\n"
        "    shfl.sync.bfly.b32 %f2, %f0, 8,  0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;\n"
        "    shfl.sync.bfly.b32 %f2, %f0, 4,  0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;\n"
        "    shfl.sync.bfly.b32 %f2, %f0, 2,  0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;\n"
        "    shfl.sync.bfly.b32 %f2, %f0, 1,  0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;\n"
        "    shfl.sync.bfly.b32 %f2, %f1, 16, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f2;\n"
        "    shfl.sync.bfly.b32 %f2, %f1, 8,  0x1f, 0xffffffff; add.f32 %f1, %f1, %f2;\n"
        "    shfl.sync.bfly.b32 %f2, %f1, 4,  0x1f, 0xffffffff; add.f32 %f1, %f1, %f2;\n"
        "    shfl.sync.bfly.b32 %f2, %f1, 2,  0x1f, 0xffffffff; add.f32 %f1, %f1, %f2;\n"
        "    shfl.sync.bfly.b32 %f2, %f1, 1,  0x1f, 0xffffffff; add.f32 %f1, %f1, %f2;\n"
        "    and.b32 %r5, %r2, 31; shr.u32 %r6, %r2, 5; mov.u64 %rd13, rbsm8;\n"
        "    setp.eq.u32 %p0, %r5, 0; @!%p0 bra L_RNB8_B1;\n"
        "    shl.b32 %r7, %r6, 2; cvt.u64.u32 %rd12, %r7; add.u64 %rd12, %rd13, %rd12;\n"
        "    st.shared.f32 [%rd12], %f0; st.shared.f32 [%rd12+32], %f1;\n"
        "L_RNB8_B1:\n"
        "    bar.sync 0;\n"
        "    ld.shared.f32 %f0, [%rd13+0];  ld.shared.f32 %f2, [%rd13+4];  add.f32 %f0, %f0, %f2;\n"
        "    ld.shared.f32 %f2, [%rd13+8];  ld.shared.f32 %f3, [%rd13+12]; add.f32 %f2, %f2, %f3; add.f32 %f0, %f0, %f2;\n"
        "    ld.shared.f32 %f2, [%rd13+16]; ld.shared.f32 %f3, [%rd13+20]; add.f32 %f2, %f2, %f3; add.f32 %f0, %f0, %f2;\n"
        "    ld.shared.f32 %f2, [%rd13+24]; ld.shared.f32 %f3, [%rd13+28]; add.f32 %f2, %f2, %f3; add.f32 %f0, %f0, %f2;\n"
        "    ld.shared.f32 %f1, [%rd13+32]; ld.shared.f32 %f2, [%rd13+36]; add.f32 %f1, %f1, %f2;\n"
        "    ld.shared.f32 %f2, [%rd13+40]; ld.shared.f32 %f3, [%rd13+44]; add.f32 %f2, %f2, %f3; add.f32 %f1, %f1, %f2;\n"
        "    ld.shared.f32 %f2, [%rd13+48]; ld.shared.f32 %f3, [%rd13+52]; add.f32 %f2, %f2, %f3; add.f32 %f1, %f1, %f2;\n"
        "    ld.shared.f32 %f2, [%rd13+56]; ld.shared.f32 %f3, [%rd13+60]; add.f32 %f2, %f2, %f3; add.f32 %f1, %f1, %f2;\n"
        "    cvt.rn.f32.u32 %f18, %r0; rcp.approx.ftz.f32 %f18, %f18;\n"
        "    fma.rn.f32 %f0, %f0, %f18, 0f358637BD; rsqrt.approx.ftz.f32 %f0, %f0;\n"
        "    mul.f32 %f19, %f0, %f0; mul.f32 %f19, %f19, %f1; mul.f32 %f19, %f19, %f18;\n"
        "    mov.u32 %r4, %r2;\n"
        "L_RNB8_WR:\n"
        "    setp.ge.u32 %p0, %r4, %r3; @%p0 bra L_RNB8_DONE;\n"
        "    cvt.u64.u32 %rd11, %r4; shl.b64 %rd11, %rd11, 3;\n"
        "    add.u64 %rd12, %rd8, %rd11; ld.global.nc.v2.b32 {%r8, %r9}, [%rd12];\n"
        "    mov.b32 {%h0, %h1}, %r8; mov.b32 {%h2, %h3}, %r9;\n"
        "    cvt.f32.bf16 %f2, %h0; cvt.f32.bf16 %f3, %h1; cvt.f32.bf16 %f4, %h2; cvt.f32.bf16 %f5, %h3;\n"
        "    add.u64 %rd12, %rd7, %rd11; ld.global.nc.v2.b32 {%r8, %r9}, [%rd12];\n"
        "    mov.b32 {%h0, %h1}, %r8; mov.b32 {%h2, %h3}, %r9;\n"
        "    cvt.f32.bf16 %f6, %h0; cvt.f32.bf16 %f7, %h1; cvt.f32.bf16 %f8, %h2; cvt.f32.bf16 %f9, %h3;\n"
        "    shl.b64 %rd12, %rd11, 1; add.u64 %rd13, %rd4, %rd12; ld.global.nc.v4.f32 {%f10, %f11, %f12, %f13}, [%rd13];\n"
        "    add.u64 %rd13, %rd1, %rd12;\n"
        "    mul.f32 %f14, %f6, %f2; mul.f32 %f14, %f14, %f0; red.global.add.f32 [%rd13+0],  %f14;\n"
        "    mul.f32 %f15, %f7, %f3; mul.f32 %f15, %f15, %f0; red.global.add.f32 [%rd13+4],  %f15;\n"
        "    mul.f32 %f16, %f8, %f4; mul.f32 %f16, %f16, %f0; red.global.add.f32 [%rd13+8],  %f16;\n"
        "    mul.f32 %f17, %f9, %f5; mul.f32 %f17, %f17, %f0; red.global.add.f32 [%rd13+12], %f17;\n"
        "    mul.f32 %f6, %f6, %f10; mul.f32 %f2, %f2, %f19; sub.f32 %f6, %f6, %f2; mul.f32 %f6, %f6, %f0;\n"
        "    mul.f32 %f7, %f7, %f11; mul.f32 %f3, %f3, %f19; sub.f32 %f7, %f7, %f3; mul.f32 %f7, %f7, %f0;\n"
        "    mul.f32 %f8, %f8, %f12; mul.f32 %f4, %f4, %f19; sub.f32 %f8, %f8, %f4; mul.f32 %f8, %f8, %f0;\n"
        "    mul.f32 %f9, %f9, %f13; mul.f32 %f5, %f5, %f19; sub.f32 %f9, %f9, %f5; mul.f32 %f9, %f9, %f0;\n"
        "    @!%p3 bra L_RNB8_ST;\n"
        "    add.u64 %rd12, %rd10, %rd11; ld.global.nc.v2.b32 {%r8, %r9}, [%rd12];\n"
        "    mov.b32 {%h0, %h1}, %r8; mov.b32 {%h2, %h3}, %r9;\n"
        "    cvt.f32.bf16 %f2, %h0; cvt.f32.bf16 %f3, %h1; cvt.f32.bf16 %f4, %h2; cvt.f32.bf16 %f5, %h3;\n"
        "    add.f32 %f6, %f6, %f2; add.f32 %f7, %f7, %f3; add.f32 %f8, %f8, %f4; add.f32 %f9, %f9, %f5;\n"
        "L_RNB8_ST:\n"
        "    cvt.rn.bf16x2.f32 %r8, %f7, %f6; cvt.rn.bf16x2.f32 %r9, %f9, %f8;\n"
        "    add.u64 %rd12, %rd9, %rd11; st.global.v2.b32 [%rd12], {%r8, %r9};\n"
        "    add.u32 %r4, %r4, 256; bra L_RNB8_WR;\n"
        "L_RNB8_DONE:\n    ret;\n}\n\n"

        ".visible .entry lat_absmax_scale_bf16_s89(\n"
        "    .param .u64 p_scale, .param .u64 p_in, .param .u64 p_pre, .param .u32 p_n_vec4\n"
        ") {\n"
        "    .shared .align 16 .b8 asm8[32];\n"
        "    .reg .pred %p<5>;\n"
        "    .reg .b16  %h<8>;\n"
        "    .reg .b32  %r<14>;\n"
        "    .reg .f32  %f<12>;\n"
        "    .reg .u64  %rd<8>;\n"
        "    ld.param.u64 %rd0, [p_scale]; ld.param.u64 %rd1, [p_in];\n"
        "    ld.param.u64 %rd2, [p_pre];   ld.param.u32 %r0,  [p_n_vec4];\n"
        "    setp.ne.u64 %p3, %rd2, 0;\n"
        "    mov.u32 %r1, %tid.x; mov.u32 %r2, %ctaid.x; mov.u32 %r3, %nctaid.x;\n"
        "    shl.b32 %r4, %r3, 8; mad.lo.u32 %r5, %r2, 256, %r1; mov.f32 %f0, 0f00000000;\n"
        "L_AB8_LP:\n"
        "    setp.ge.u32 %p0, %r5, %r0; @%p0 bra L_AB8_RED;\n"
        "    cvt.u64.u32 %rd3, %r5; shl.b64 %rd3, %rd3, 3;\n"
        "    add.u64 %rd4, %rd1, %rd3; ld.global.nc.v2.b32 {%r6, %r7}, [%rd4];\n"
        "    mov.b32 {%h0, %h1}, %r6; mov.b32 {%h2, %h3}, %r7;\n"
        "    cvt.f32.bf16 %f1, %h0; cvt.f32.bf16 %f2, %h1; cvt.f32.bf16 %f3, %h2; cvt.f32.bf16 %f4, %h3;\n"
        "    @!%p3 bra L_AB8_NP;\n"
        "    add.u64 %rd5, %rd2, %rd3; ld.global.nc.v2.b32 {%r6, %r7}, [%rd5];\n"
        "    mov.b32 {%h4, %h5}, %r6; mov.b32 {%h6, %h7}, %r7;\n"
        "    cvt.f32.bf16 %f5, %h4; max.f32 %f5, %f5, 0f00000000; add.f32 %f5, %f5, %f5; mul.f32 %f1, %f1, %f5;\n"
        "    cvt.f32.bf16 %f6, %h5; max.f32 %f6, %f6, 0f00000000; add.f32 %f6, %f6, %f6; mul.f32 %f2, %f2, %f6;\n"
        "    cvt.f32.bf16 %f7, %h6; max.f32 %f7, %f7, 0f00000000; add.f32 %f7, %f7, %f7; mul.f32 %f3, %f3, %f7;\n"
        "    cvt.f32.bf16 %f8, %h7; max.f32 %f8, %f8, 0f00000000; add.f32 %f8, %f8, %f8; mul.f32 %f4, %f4, %f8;\n"
        "L_AB8_NP:\n"
        "    abs.f32 %f1, %f1; abs.f32 %f2, %f2; abs.f32 %f3, %f3; abs.f32 %f4, %f4;\n"
        "    max.f32 %f1, %f1, %f2; max.f32 %f3, %f3, %f4; max.f32 %f1, %f1, %f3; max.f32 %f0, %f0, %f1;\n"
        "    add.u32 %r5, %r5, %r4; bra L_AB8_LP;\n"
        "L_AB8_RED:\n"
        "    shfl.sync.bfly.b32 %f1, %f0, 16, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;\n"
        "    shfl.sync.bfly.b32 %f1, %f0, 8,  0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;\n"
        "    shfl.sync.bfly.b32 %f1, %f0, 4,  0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;\n"
        "    shfl.sync.bfly.b32 %f1, %f0, 2,  0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;\n"
        "    shfl.sync.bfly.b32 %f1, %f0, 1,  0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;\n"
        "    and.b32 %r8, %r1, 31; shr.u32 %r9, %r1, 5; mov.u64 %rd6, asm8;\n"
        "    setp.eq.u32 %p0, %r8, 0; @!%p0 bra L_AB8_B1;\n"
        "    shl.b32 %r10, %r9, 2; cvt.u64.u32 %rd7, %r10; add.u64 %rd7, %rd6, %rd7; st.shared.f32 [%rd7], %f0;\n"
        "L_AB8_B1:\n"
        "    bar.sync 0;\n"
        "    setp.eq.u32 %p0, %r1, 0; @!%p0 bra L_AB8_DONE;\n"
        "    ld.shared.f32 %f0, [%rd6+0];  ld.shared.f32 %f1, [%rd6+4];  max.f32 %f0, %f0, %f1;\n"
        "    ld.shared.f32 %f1, [%rd6+8];  ld.shared.f32 %f2, [%rd6+12]; max.f32 %f1, %f1, %f2; max.f32 %f0, %f0, %f1;\n"
        "    ld.shared.f32 %f1, [%rd6+16]; ld.shared.f32 %f2, [%rd6+20]; max.f32 %f1, %f1, %f2; max.f32 %f0, %f0, %f1;\n"
        "    ld.shared.f32 %f1, [%rd6+24]; ld.shared.f32 %f2, [%rd6+28]; max.f32 %f1, %f1, %f2; max.f32 %f0, %f0, %f1;\n"
        "    mul.f32 %f0, %f0, 0f3B124925; mov.b32 %r11, %f0;\n"
        "    setp.eq.u32 %p1, %r11, 0; @%p1 bra L_AB8_DONE;\n"
        "    ld.global.u32 %r12, [%rd0];\n"
        "L_AB8_CAS:\n"
        "    setp.ge.u32 %p2, %r12, %r11; @%p2 bra L_AB8_DONE;\n"
        "    atom.global.cas.b32 %r13, [%rd0], %r12, %r11;\n"
        "    setp.eq.u32 %p2, %r13, %r12; @%p2 bra L_AB8_DONE;\n"
        "    mov.u32 %r12, %r13; bra L_AB8_CAS;\n"
        "L_AB8_DONE:\n    ret;\n}\n",
        f);
    fclose(f);
    return true;
}

/* Native Blackwell sm_120a NVFP4 (e2m1 + 1x16 ue4m3 block scales + SplitMix32 SR) module:
 *   1. lat_gemm_nvfp4            (128x128x128 3-stage cp.async m16n8k64.kind::mxf4nvf4 + Split-K)
 *   2. lat_quant_nvfp4           (rowwise FP32 -> e2m1x2 + 1x16 ue4m3, RTN or unbiased SR)
 *   3. lat_transpose_quant_nvfp4 (32x33 SMEM transpose + 1x16 NVFP4 quant, RTN or unbiased SR)
 *   4. lat_rmsnorm_nvfp4         (fused RMSNorm -> FP32 + e2m1x2 + 1x16 ue4m3, 0 absmax pass)
 *   5. lat_relu2_nvfp4           (fused ReLU^2 -> FP32 + e2m1x2 + 1x16 ue4m3, 0 absmax pass) */
static void emit_nvfp4_sr_elem(FILE *f, const char *freg, const char *ureg);

/* In-register 16-point Random Hadamard Transform (RHT-16): y = 0.25 * H_16 * diag(s) * x
 * with fixed balanced sign mask s = 0xA693 (1010 0110 1001 0011).
 * Because (0.25 * H_16 * diag(s)) is orthogonal (R^T R = I_16), applying the exact same RHT-16
 * to both A and B along K preserves (A R)(B R)^T = A B^T while crushing 100x outliers by 4x! */
static void emit_nvfp4_rht16_1lane(FILE *f, const char *freg, const char *lane_reg, const char *seed_reg, const char *lbl) {
    fprintf(f,
        "    {\n"
        "        .reg .pred p_rht, p_sg;\n"
        "        .reg .b32  r_t, r_l16;\n"
        "        .reg .f32  f_p, f_a, f_s;\n"
        "        and.b32 r_t, %s, 0x80000000; setp.eq.u32 p_rht, r_t, 0; @p_rht bra %s;\n"
        "        and.b32 r_l16, %s, 15;\n"
        "        shr.u32 r_t, 0xA693, r_l16; and.b32 r_t, r_t, 1; setp.ne.u32 p_sg, r_t, 0;\n"
        "        @p_sg neg.f32 %s, %s;\n"
        "        shfl.sync.bfly.b32 f_p, %s, 1, 0x1f, 0xffffffff;\n"
        "        and.b32 r_t, r_l16, 1; setp.ne.u32 p_sg, r_t, 0;\n"
        "        add.f32 f_a, %s, f_p; sub.f32 f_s, f_p, %s; selp.f32 %s, f_s, f_a, p_sg;\n"
        "        shfl.sync.bfly.b32 f_p, %s, 2, 0x1f, 0xffffffff;\n"
        "        and.b32 r_t, r_l16, 2; setp.ne.u32 p_sg, r_t, 0;\n"
        "        add.f32 f_a, %s, f_p; sub.f32 f_s, f_p, %s; selp.f32 %s, f_s, f_a, p_sg;\n"
        "        shfl.sync.bfly.b32 f_p, %s, 4, 0x1f, 0xffffffff;\n"
        "        and.b32 r_t, r_l16, 4; setp.ne.u32 p_sg, r_t, 0;\n"
        "        add.f32 f_a, %s, f_p; sub.f32 f_s, f_p, %s; selp.f32 %s, f_s, f_a, p_sg;\n"
        "        shfl.sync.bfly.b32 f_p, %s, 8, 0x1f, 0xffffffff;\n"
        "        and.b32 r_t, r_l16, 8; setp.ne.u32 p_sg, r_t, 0;\n"
        "        add.f32 f_a, %s, f_p; sub.f32 f_s, f_p, %s; selp.f32 %s, f_s, f_a, p_sg;\n"
        "        mul.f32 %s, %s, 0f3E800000;\n"
        "%s:\n"
        "    }\n",
        seed_reg, lbl, lane_reg, freg, freg,
        freg, freg, freg, freg,
        freg, freg, freg, freg,
        freg, freg, freg, freg,
        freg, freg, freg, freg,
        freg, freg, lbl);
}

/* Layout B (4 elems per lane across 4 consecutive lanes = 16 elements): exact bit-identical H_16 * diag(s)! */
static void emit_nvfp4_rht16_4lane(FILE *f, const char *v0, const char *v1, const char *v2, const char *v3,
                                   const char *idx_reg, const char *flag_reg, const char *lbl) {
    const char *vs[4] = { v0, v1, v2, v3 };
    fprintf(f,
        "    {\n"
        "        .reg .pred p_rht, p_sg;\n"
        "        .reg .b32  r_t, r_l4, r_sh;\n"
        "        .reg .f32  f_t0, f_t1, f_t2, f_t3, f_p, f_a, f_s;\n"
        "        setp.eq.u32 p_rht, %s, 0; @p_rht bra %s;\n"
        "        and.b32 r_l4, %s, 3; shl.b32 r_sh, r_l4, 2;\n"
        "        shr.u32 r_t, 0xA693, r_sh;\n"
        "        and.b32 r_sh, r_t, 1; setp.ne.u32 p_sg, r_sh, 0; @p_sg neg.f32 %s, %s;\n"
        "        and.b32 r_sh, r_t, 2; setp.ne.u32 p_sg, r_sh, 0; @p_sg neg.f32 %s, %s;\n"
        "        and.b32 r_sh, r_t, 4; setp.ne.u32 p_sg, r_sh, 0; @p_sg neg.f32 %s, %s;\n"
        "        and.b32 r_sh, r_t, 8; setp.ne.u32 p_sg, r_sh, 0; @p_sg neg.f32 %s, %s;\n"
        "        add.f32 f_t0, %s, %s; sub.f32 f_t1, %s, %s;\n"
        "        add.f32 f_t2, %s, %s; sub.f32 f_t3, %s, %s;\n"
        "        add.f32 %s, f_t0, f_t2; add.f32 %s, f_t1, f_t3;\n"
        "        sub.f32 %s, f_t0, f_t2; sub.f32 %s, f_t1, f_t3;\n",
        flag_reg, lbl, idx_reg,
        v0, v0, v1, v1, v2, v2, v3, v3,
        v0, v1, v0, v1, v2, v3, v2, v3,
        v0, v1, v2, v3);
    for (int d = 1; d <= 2; d++) {
        fprintf(f, "        and.b32 r_t, r_l4, %d; setp.ne.u32 p_sg, r_t, 0;\n", d);
        for (int k = 0; k < 4; k++) {
            fprintf(f,
                "        shfl.sync.bfly.b32 f_p, %s, %d, 0x1f, 0xffffffff;\n"
                "        add.f32 f_a, %s, f_p; sub.f32 f_s, f_p, %s; selp.f32 %s, f_s, f_a, p_sg;\n",
                vs[k], d, vs[k], vs[k], vs[k]);
        }
    }
    fprintf(f,
        "        mul.f32 %s, %s, 0f3E800000; mul.f32 %s, %s, 0f3E800000;\n"
        "        mul.f32 %s, %s, 0f3E800000; mul.f32 %s, %s, 0f3E800000;\n"
        "%s:\n"
        "    }\n",
        v0, v0, v1, v1, v2, v2, v3, v3, lbl);
}

static void emit_nvfp4_sr_elem(FILE *f, const char *freg, const char *ureg) {
    fprintf(f,
        "    {\n"
        "        .reg .f32 ax, q0, q1, q2, q;\n"
        "        .reg .b32 sgn, qb;\n"
        "        .reg .pred p_lt2, p_lt4, p_lt6, p_hi6;\n"
        "        mov.b32 sgn, %s; and.b32 sgn, sgn, 0x80000000;\n"
        "        abs.f32 ax, %s;\n"
        "        setp.lt.f32 p_lt2, ax, 0f40000000;\n"
        "        setp.lt.f32 p_lt4, ax, 0f40800000;\n"
        "        setp.lt.f32 p_lt6, ax, 0f40C00000;\n"
        "        fma.rn.f32 q0, ax, 0f40000000, %s; cvt.rmi.f32.f32 q0, q0; mul.f32 q0, q0, 0f3F000000;\n"
        "        add.f32 q1, ax, %s; cvt.rmi.f32.f32 q1, q1;\n"
        "        fma.rn.f32 q2, %s, 0f40000000, ax; setp.ge.f32 p_hi6, q2, 0f40C00000; selp.f32 q2, 0f40C00000, 0f40800000, p_hi6;\n"
        "        selp.f32 q, q2, 0f40C00000, p_lt6;\n"
        "        selp.f32 q, q1, q, p_lt4;\n"
        "        selp.f32 q, q0, q, p_lt2;\n"
        "        mov.b32 qb, q; or.b32 qb, qb, sgn; mov.b32 %s, qb;\n"
        "    }\n",
        freg, freg, ureg, ureg, ureg, freg);
}

static void emit_nvfp4_prefetch(FILE *f, const char *label_skip) {
    fprintf(f,
        "    setp.ge.u32 %%p2, %%r50, %%r49; @%%p2 bra %s;\n"
        "    add.u32 %%r53, %%r31, %%r51;\n"
        "    add.u32 %%r54, %%r53, %%r22; cp.async.cg.shared.global [%%r54], [%%rd5], 16;\n"
        "    add.u32 %%r54, %%r53, %%r23; cp.async.cg.shared.global [%%r54], [%%rd6], 16;\n"
        "    add.u32 %%r54, %%r53, %%r22; add.u32 %%r54, %%r54, 8192; cp.async.cg.shared.global [%%r54], [%%rd8], 16;\n"
        "    add.u32 %%r54, %%r53, %%r23; add.u32 %%r54, %%r54, 8192; cp.async.cg.shared.global [%%r54], [%%rd9], 16;\n"
        "    add.u32 %%r54, %%r53, %%r30; cp.async.ca.shared.global [%%r54], [%%rd10], 8;\n"
        "    add.u64 %%rd5,  %%rd5,  64; add.u64 %%rd6,  %%rd6,  64;\n"
        "    add.u64 %%rd8,  %%rd8,  64; add.u64 %%rd9,  %%rd9,  64;\n"
        "    add.u64 %%rd10, %%rd10, 8;\n"
        "    add.u32 %%r50, %%r50, 1;\n"
        "    add.u32 %%r51, %%r51, 18432; setp.eq.u32 %%p3, %%r51, 55296; selp.u32 %%r51, 0, %%r51, %%p3;\n"
        "%s:\n"
        "    cp.async.commit_group;\n",
        label_skip, label_skip);
}

bool lat_emit_ptx_nvfp4(char **out_buf, size_t *out_len) {
    *out_buf = NULL;
    *out_len = 0;
    FILE *f = open_memstream(out_buf, out_len);
    if (!f) return false;

    fputs(
        ".version 8.7\n"
        ".target sm_120a\n"
        ".address_size 64\n"
        ".extern .shared .align 128 .b8 nv4_smem[];\n\n"
        ".visible .entry lat_gemm_nvfp4(\n"
        "    .param .u64 p_C, .param .u64 p_Aq, .param .u64 p_Bq,\n"
        "    .param .u64 p_SA, .param .u64 p_SB,\n"
        "    .param .u64 p_stA, .param .u64 p_stB,\n"
        "    .param .u32 p_M, .param .u32 p_N, .param .u32 p_K, .param .u32 p_flags\n"
        ") {\n"
        "    .reg .pred %p<12>;\n"
        "    .reg .b32  %r<64>;\n"
        "    .reg .b32  %ra<8>;\n"
        "    .reg .b32  %rb<16>;\n"
        "    .reg .b32  %rsa<2>;\n"
        "    .reg .b32  %rsb<2>;\n"
        "    .reg .b64  %rd<24>;\n"
        "    .reg .f32  %c<64>;\n"
        "    .reg .f32  %f<8>;\n",
        f);
    for (int i = 0; i < 64; i++) fprintf(f, "    mov.f32 %%c%d, 0f00000000;\n", i);
    fputs(
        "    ld.param.u64 %rd0, [p_C];\n"
        "    ld.param.u64 %rd1, [p_Aq];\n"
        "    ld.param.u64 %rd2, [p_Bq];\n"
        "    ld.param.u64 %rd3, [p_SA];\n"
        "    ld.param.u64 %rd4, [p_SB];\n"
        "    ld.param.u64 %rd20, [p_stA];\n"
        "    ld.param.u64 %rd21, [p_stB];\n"
        "    ld.param.u32 %r0,  [p_M];\n"
        "    ld.param.u32 %r1,  [p_N];\n"
        "    ld.param.u32 %r2,  [p_K];\n"
        "    ld.param.u32 %r62, [p_flags];\n"
        "    ld.global.nc.f32 %f1, [%rd20];\n"
        "    ld.global.nc.f32 %f2, [%rd21];\n"
        "    mul.f32 %f0, %f1, %f2;\n"
        "    mul.f32 %f0, %f0, 0f3CE38E39;\n" /* * (1/36.0f) since stA,stB = absmax/448 = 6*S_tensor */
        "    mov.u32 %r3, %tid.x;\n"
        "    shr.u32 %r4, %r3, 5;\n"
        "    and.b32 %r5, %r3, 31;\n"
        "    shr.u32 %r6, %r4, 1;\n"
        "    and.b32 %r7, %r4, 1;\n"
        "    mov.u32 %r8, %ctaid.x; shl.b32 %r8, %r8, 7;\n"
        "    mov.u32 %r9, %ctaid.y; shl.b32 %r9, %r9, 7;\n"
        "    shr.u32 %r10, %r2, 7;\n"
        "    mov.u32 %r11, %nctaid.z;\n"
        "    mov.u32 %r12, %ctaid.z;\n"
        "    setp.gt.u32 %p10, %r11, 1;\n"
        "    and.b32 %r63, %r62, 1;\n"
        "    setp.ne.u32 %p9, %r63, 0;\n"
        "    or.pred %p11, %p10, %p9;\n" /* p11 = accum_c || is_split_k */
        "    div.u32 %r13, %r10, %r11;\n"
        "    mul.lo.u32 %r14, %r12, %r13;\n"
        "    add.u32 %r15, %r14, %r13;\n"
        "    sub.u32 %r16, %r11, 1;\n"
        "    setp.eq.u32 %p0, %r12, %r16;\n"
        "    selp.u32 %r15, %r10, %r15, %p0;\n"
        "    setp.ge.u32 %p0, %r14, %r15; @%p0 bra L_NV4_EXIT;\n"
        "    shr.u32 %r17, %r2, 1;\n"
        "    shr.u32 %r18, %r2, 4;\n"
        "    shr.u32 %r19, %r3, 2;\n"
        "    and.b32 %r20, %r3, 3;\n"
        "    and.b32 %r21, %r19, 3; xor.b32 %r21, %r20, %r21;\n"
        "    shl.b32 %r22, %r19, 6; shl.b32 %r23, %r21, 4; add.u32 %r22, %r22, %r23;\n"
        "    add.u32 %r23, %r22, 4096;\n"
        "    add.u32 %r24, %r9, %r19; mul.wide.u32 %rd5, %r24, %r17;\n"
        "    shl.b32 %r25, %r14, 6; shl.b32 %r26, %r20, 4; add.u32 %r25, %r25, %r26;\n"
        "    cvt.u64.u32 %rd6, %r25; add.u64 %rd5, %rd1, %rd5; add.u64 %rd5, %rd5, %rd6;\n"
        "    mul.wide.u32 %rd7, 64, %r17; add.u64 %rd6, %rd5, %rd7;\n"
        "    add.u32 %r24, %r8, %r19; mul.wide.u32 %rd8, %r24, %r17;\n"
        "    cvt.u64.u32 %rd9, %r25; add.u64 %rd8, %rd2, %rd8; add.u64 %rd8, %rd8, %rd9;\n"
        "    add.u64 %rd9, %rd8, %rd7;\n"
        "    setp.lt.u32 %p1, %r3, 128;\n"
        "    and.b32 %r27, %r3, 127;\n"
        "    selp.u32 %r28, %r9, %r8, %p1; add.u32 %r28, %r28, %r27;\n"
        "    mul.wide.u32 %rd10, %r28, %r18;\n"
        "    shl.b32 %r29, %r14, 3; cvt.u64.u32 %rd11, %r29;\n"
        "    selp.u64 %rd12, %rd3, %rd4, %p1;\n"
        "    add.u64 %rd10, %rd12, %rd10; add.u64 %rd10, %rd10, %rd11;\n"
        "    shl.b32 %r30, %r3, 3; add.u32 %r30, %r30, 16384;\n"
        "    mov.u64 %rd13, nv4_smem; cvt.u32.u64 %r31, %rd13;\n"
        "    and.b32 %r32, %r5, 15; shr.u32 %r33, %r5, 4;\n"
        "    shl.b32 %r34, %r6, 5; add.u32 %r35, %r34, %r32;\n"
        "    and.b32 %r36, %r35, 3; xor.b32 %r36, %r33, %r36;\n"
        "    shl.b32 %r37, %r35, 6; shl.b32 %r36, %r36, 4; add.u32 %r37, %r37, %r36;\n"
        "    xor.b32 %r38, %r37, 32;\n"
        "    and.b32 %r39, %r5, 7; shr.u32 %r40, %r5, 4; shl.b32 %r40, %r40, 3; add.u32 %r39, %r39, %r40;\n"
        "    shr.u32 %r40, %r5, 3; and.b32 %r40, %r40, 1;\n"
        "    shl.b32 %r41, %r7, 6; add.u32 %r41, %r41, %r39;\n"
        "    and.b32 %r42, %r41, 3; xor.b32 %r42, %r40, %r42;\n"
        "    shl.b32 %r43, %r41, 6; shl.b32 %r42, %r42, 4; add.u32 %r43, %r43, %r42; add.u32 %r43, %r43, 8192;\n"
        "    xor.b32 %r44, %r43, 32;\n"
        "    shr.u32 %r45, %r5, 2;\n"
        "    and.b32 %r46, %r5, 1; shl.b32 %r46, %r46, 3; add.u32 %r46, %r45, %r46;\n"
        "    add.u32 %r46, %r34, %r46; shl.b32 %r46, %r46, 3; add.u32 %r46, %r46, 16384;\n"
        "    and.b32 %r47, %r5, 3; shl.b32 %r47, %r47, 3; add.u32 %r47, %r47, %r45;\n"
        "    shl.b32 %r48, %r7, 6; add.u32 %r47, %r48, %r47; shl.b32 %r47, %r47, 3; add.u32 %r47, %r47, 17408;\n"
        "    sub.u32 %r49, %r15, %r14;\n"
        "    mov.u32 %r50, 0; mov.u32 %r51, 0; mov.u32 %r52, 0;\n",
        f);
    emit_nvfp4_prefetch(f, "L_NV4_PRE0");
    emit_nvfp4_prefetch(f, "L_NV4_PRE1");
    fputs("    mov.u32 %r55, 0;\nL_NV4_KLOOP:\n    setp.ge.u32 %p2, %r55, %r49; @%p2 bra L_NV4_KEND;\n", f);
    emit_nvfp4_prefetch(f, "L_NV4_PREM");
    fputs("    cp.async.wait_group 2;\n    bar.sync 0;\n    add.u32 %r56, %r31, %r52;\n", f);
    for (int kh = 0; kh < 2; kh++) {
        const char *a_off = kh == 0 ? "%r37" : "%r38";
        const char *b_off = kh == 0 ? "%r43" : "%r44";
        int s_off = kh == 0 ? 0 : 4;
        fprintf(f,
            "    add.u32 %%r57, %%r56, %s;\n"
            "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%ra0, %%ra1, %%ra2, %%ra3}, [%%r57];\n"
            "    add.u32 %%r57, %%r57, 1024;\n"
            "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%ra4, %%ra5, %%ra6, %%ra7}, [%%r57];\n"
            "    add.u32 %%r57, %%r56, %s;\n"
            "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%rb0, %%rb1, %%rb2, %%rb3}, [%%r57];\n"
            "    add.u32 %%r57, %%r57, 1024;\n"
            "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%rb4, %%rb5, %%rb6, %%rb7}, [%%r57];\n"
            "    add.u32 %%r57, %%r57, 1024;\n"
            "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%rb8, %%rb9, %%rb10, %%rb11}, [%%r57];\n"
            "    add.u32 %%r57, %%r57, 1024;\n"
            "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%rb12, %%rb13, %%rb14, %%rb15}, [%%r57];\n"
            "    add.u32 %%r57, %%r56, %%r46; ld.shared.b32 %%rsa0, [%%r57+%d]; ld.shared.b32 %%rsa1, [%%r57+%d];\n"
            "    add.u32 %%r57, %%r56, %%r47; ld.shared.b32 %%rsb0, [%%r57+%d]; ld.shared.b32 %%rsb1, [%%r57+%d];\n",
            a_off, b_off, s_off, 128 + s_off, s_off, 256 + s_off);
        for (int tm = 0; tm < 2; tm++) {
            for (int tn = 0; tn < 8; tn++) {
                int ci = (tm * 8 + tn) * 4;
                fprintf(f,
                    "    mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3"
                    " {%%c%d, %%c%d, %%c%d, %%c%d}, {%%ra%d, %%ra%d, %%ra%d, %%ra%d}, {%%rb%d, %%rb%d},"
                    " {%%c%d, %%c%d, %%c%d, %%c%d}, %%rsa%d, {0, 0}, %%rsb%d, {0, %d};\n",
                    ci, ci+1, ci+2, ci+3, tm*4, tm*4+1, tm*4+2, tm*4+3, tn*2, tn*2+1,
                    ci, ci+1, ci+2, ci+3, tm, tn >> 2, tn & 3);
            }
        }
    }
    fputs(
        "    bar.sync 0;\n"
        "    add.u32 %r52, %r52, 18432; setp.eq.u32 %p3, %r52, 55296; selp.u32 %r52, 0, %r52, %p3;\n"
        "    add.u32 %r55, %r55, 1; bra L_NV4_KLOOP;\n"
        "L_NV4_KEND:\n"
        "    cp.async.wait_group 0;\n"
        "    add.u32 %r58, %r9, %r34; add.u32 %r58, %r58, %r45;\n"
        "    shl.b32 %r59, %r7, 6; add.u32 %r59, %r8, %r59;\n"
        "    and.b32 %r60, %r5, 3; shl.b32 %r60, %r60, 1; add.u32 %r59, %r59, %r60;\n"
        "    mul.wide.u32 %rd14, %r58, %r1; cvt.u64.u32 %rd15, %r59; add.u64 %rd14, %rd14, %rd15;\n"
        "    shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd0, %rd14;\n"
        "    mul.wide.u32 %rd16, %r1, 32; shl.b64 %rd17, %rd16, 1;\n",
        f);
    for (int i = 0; i < 64; i++) fprintf(f, "    mul.f32 %%c%d, %%c%d, %%f0;\n", i, i);
    fputs("    @%p11 bra L_NV4_EPI_ACC;\n", f);
    fputs("    and.b32 %r63, %r62, 2; setp.ne.u32 %p8, %r63, 0; @%p8 bra L_NV4_EPI_BF16;\n", f);
    for (int tm = 0; tm < 2; tm++) {
        if (tm == 1) fputs("    add.u64 %rd14, %rd14, %rd17;\n", f);
        fputs("    add.u64 %rd18, %rd14, %rd16;\n", f);
        for (int tn = 0; tn < 8; tn++) {
            int ci = (tm * 8 + tn) * 4, off = tn * 32;
            fprintf(f, "    st.global.v2.f32 [%%rd14+%d], {%%c%d, %%c%d};\n", off, ci, ci+1);
            fprintf(f, "    st.global.v2.f32 [%%rd18+%d], {%%c%d, %%c%d};\n", off, ci+2, ci+3);
        }
    }
    fputs("    bra L_NV4_EXIT;\nL_NV4_EPI_BF16:\n", f);
    fputs(
        "    mul.wide.u32 %rd14, %r58, %r1; cvt.u64.u32 %rd15, %r59; add.u64 %rd14, %rd14, %rd15;\n"
        "    shl.b64 %rd14, %rd14, 1; add.u64 %rd14, %rd0, %rd14;\n"
        "    mul.wide.u32 %rd16, %r1, 16; shl.b64 %rd17, %rd16, 1;\n",
        f);
    for (int tm = 0; tm < 2; tm++) {
        if (tm == 1) fputs("    add.u64 %rd14, %rd14, %rd17;\n", f);
        fputs("    add.u64 %rd18, %rd14, %rd16;\n", f);
        for (int tn = 0; tn < 8; tn++) {
            int ci = (tm * 8 + tn) * 4, off = tn * 16;
            fprintf(f, "    cvt.rn.bf16x2.f32 %%r60, %%c%d, %%c%d; st.global.u32 [%%rd14+%d], %%r60;\n", ci+1, ci, off);
            fprintf(f, "    cvt.rn.bf16x2.f32 %%r61, %%c%d, %%c%d; st.global.u32 [%%rd18+%d], %%r61;\n", ci+3, ci+2, off);
        }
    }
    fputs("    bra L_NV4_EXIT;\nL_NV4_EPI_ACC:\n", f);
    for (int tm = 0; tm < 2; tm++) {
        if (tm == 1) fputs("    add.u64 %rd14, %rd14, %rd17;\n", f);
        fputs("    add.u64 %rd18, %rd14, %rd16;\n", f);
        for (int tn = 0; tn < 8; tn++) {
            int ci = (tm * 8 + tn) * 4, off = tn * 32;
            fprintf(f, "    red.global.add.f32 [%%rd14+%d], %%c%d;\n", off, ci);
            fprintf(f, "    red.global.add.f32 [%%rd14+%d], %%c%d;\n", off+4, ci+1);
            fprintf(f, "    red.global.add.f32 [%%rd18+%d], %%c%d;\n", off, ci+2);
            fprintf(f, "    red.global.add.f32 [%%rd18+%d], %%c%d;\n", off+4, ci+3);
        }
    }
    fputs("L_NV4_EXIT:\n    ret;\n}\n\n", f);

    /* 2. Row-wise NVFP4 quantizer (RTN or exact unbiased SplitMix32 SR) */
    fputs(
        ".visible .entry lat_quant_nvfp4(\n"
        "    .param .u64 p_out_q, .param .u64 p_out_s, .param .u64 p_scale,\n"
        "    .param .u64 p_in, .param .u32 p_n_vec4, .param .u32 p_sr_seed\n"
        ") {\n"
        "    .reg .pred %p<6>;\n"
        "    .reg .b8   %b<4>;\n"
        "    .reg .b16  %h<6>;\n"
        "    .reg .b32  %r<16>;\n"
        "    .reg .f32  %f<22>;\n"
        "    .reg .u64  %rd<8>;\n"
        "    ld.param.u64 %rd0, [p_out_q];\n"
        "    ld.param.u64 %rd1, [p_out_s];\n"
        "    ld.param.u64 %rd7, [p_scale];\n"
        "    ld.param.u64 %rd2, [p_in];\n"
        "    ld.param.u32 %r0,  [p_n_vec4];\n"
        "    ld.param.u32 %r2,  [p_sr_seed];\n"
        "    mov.u32 %r3, %ctaid.x; mov.u32 %r4, %tid.x;\n"
        "    mad.lo.u32 %r5, %r3, 256, %r4;\n"
        "    setp.ge.u32 %p0, %r5, %r0; @%p0 bra L_Q4_DONE;\n"
        "    ld.global.nc.f32 %f20, [%rd7];\n"
        "    max.f32 %f20, %f20, 0f2B8CBCCC;\n"       /* max(scale, 1e-12) */
        "    mul.f32 %f0, %f20, 0f3E2AAAAB;\n"        /* s_tensor = scale / 6 */
        "    rcp.approx.ftz.f32 %f1, %f20;\n"         /* inv_6s = 1 / scale */
        "    cvt.u64.u32 %rd3, %r5; shl.b64 %rd4, %rd3, 4; add.u64 %rd4, %rd2, %rd4;\n"
        "    ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd4];\n"
        "    and.b32 %r14, %r2, 0x80000000;\n",
        f);
    emit_nvfp4_rht16_4lane(f, "%f4", "%f5", "%f6", "%f7", "%r5", "%r14", "L_Q4_NORHT");
    fputs(
        "    abs.f32 %f8, %f4; abs.f32 %f9, %f5; abs.f32 %f10, %f6; abs.f32 %f11, %f7;\n"
        "    max.f32 %f8, %f8, %f9; max.f32 %f10, %f10, %f11; max.f32 %f8, %f8, %f10;\n"
        "    shfl.sync.bfly.b32 %f9, %f8, 1, 0x1f, 0xffffffff; max.f32 %f8, %f8, %f9;\n"
        "    shfl.sync.bfly.b32 %f9, %f8, 2, 0x1f, 0xffffffff; max.f32 %f8, %f8, %f9;\n"
        "    mul.f32 %f10, %f8, %f1;\n"
        "    cvt.rn.satfinite.e4m3x2.f32 %h0, %f10, %f10;\n"
        "    and.b16 %h1, %h0, 0x00FF;\n"
        "    cvt.rn.f16x2.e4m3x2 %r6, %h0; mov.b32 {%h2, %h3}, %r6; cvt.f32.f16 %f11, %h2;\n"
        "    and.b32 %r7, %r5, 3; setp.eq.u32 %p1, %r7, 0; @!%p1 bra L_Q4_SKIPS;\n"
        "    shr.u32 %r8, %r5, 2; cvt.u64.u32 %rd5, %r8; add.u64 %rd5, %rd1, %rd5;\n"
        "    cvt.u32.u16 %r9, %h1; st.global.u8 [%rd5], %r9;\n"
        "L_Q4_SKIPS:\n"
        "    mul.f32 %f12, %f11, %f0; setp.gt.f32 %p2, %f12, 0f00000000;\n"
        "    rcp.approx.ftz.f32 %f13, %f12; selp.f32 %f13, %f13, 0f00000000, %p2;\n"
        "    mul.f32 %f4, %f4, %f13; mul.f32 %f5, %f5, %f13;\n"
        "    mul.f32 %f6, %f6, %f13; mul.f32 %f7, %f7, %f13;\n"
        "    and.b32 %r14, %r2, 0x7FFFFFFF; setp.ne.u32 %p3, %r14, 0; @!%p3 bra L_Q4_PACK;\n"
        "    xor.b32 %r10, %r5, %r2; add.u32 %r10, %r10, 0x9E3779B9;\n"
        "    shr.u32 %r11, %r10, 16; xor.b32 %r10, %r10, %r11; mul.lo.u32 %r10, %r10, 0x85EBCA6B;\n"
        "    shr.u32 %r11, %r10, 13; xor.b32 %r10, %r10, %r11; mul.lo.u32 %r10, %r10, 0xC2B2AE35;\n"
        "    shr.u32 %r11, %r10, 16; xor.b32 %r10, %r10, %r11;\n"
        "    and.b32 %r12, %r10, 0xFFFF; cvt.rn.f32.u32 %f16, %r12; mul.f32 %f16, %f16, 0f37800000;\n"
        "    shr.u32 %r12, %r10, 16;     cvt.rn.f32.u32 %f17, %r12; mul.f32 %f17, %f17, 0f37800000;\n"
        "    add.u32 %r10, %r10, 0x9E3779B9;\n"
        "    shr.u32 %r11, %r10, 16; xor.b32 %r10, %r10, %r11; mul.lo.u32 %r10, %r10, 0x85EBCA6B;\n"
        "    shr.u32 %r11, %r10, 13; xor.b32 %r10, %r10, %r11;\n"
        "    and.b32 %r12, %r10, 0xFFFF; cvt.rn.f32.u32 %f18, %r12; mul.f32 %f18, %f18, 0f37800000;\n"
        "    shr.u32 %r12, %r10, 16;     cvt.rn.f32.u32 %f19, %r12; mul.f32 %f19, %f19, 0f37800000;\n",
        f);
    emit_nvfp4_sr_elem(f, "%f4", "%f16");
    emit_nvfp4_sr_elem(f, "%f5", "%f17");
    emit_nvfp4_sr_elem(f, "%f6", "%f18");
    emit_nvfp4_sr_elem(f, "%f7", "%f19");
    fputs(
        "L_Q4_PACK:\n"
        "    cvt.rn.satfinite.e2m1x2.f32 %b0, %f5, %f4;\n"
        "    cvt.rn.satfinite.e2m1x2.f32 %b1, %f7, %f6;\n"
        "    mov.b16 %h4, {%b0, %b1};\n"
        "    shl.b64 %rd6, %rd3, 1; add.u64 %rd6, %rd0, %rd6;\n"
        "    st.global.u16 [%rd6], %h4;\n"
        "L_Q4_DONE:\n    ret;\n}\n\n",
        f);

    /* 3. Transpose + NVFP4 Quantizer: FP32 [rows, cols] -> Q_t [cols, rows/2] + S_t [cols, rows/16]
     *    Grid: (cols/32, rows/32, 1), Block: (256, 1, 1), 32x33 FP32 SMEM (4224 B). */
    fputs(
        ".visible .entry lat_transpose_quant_nvfp4(\n"
        "    .param .u64 p_qt, .param .u64 p_st, .param .u64 p_scale,\n"
        "    .param .u64 p_in, .param .u32 p_rows, .param .u32 p_cols, .param .u32 p_sr_seed\n"
        ") {\n"
        "    .shared .align 16 .b8 ttile[4224];\n"
        "    .reg .pred %p<8>;\n"
        "    .reg .b8   %b<2>;\n"
        "    .reg .b16  %h<5>;\n"
        "    .reg .b32  %r<24>;\n"
        "    .reg .f32  %f<14>;\n"
        "    .reg .u64  %rd<12>;\n"
        "    ld.param.u64 %rd0, [p_qt];\n"
        "    ld.param.u64 %rd1, [p_st];\n"
        "    ld.param.u64 %rd2, [p_scale];\n"
        "    ld.param.u64 %rd3, [p_in];\n"
        "    ld.param.u32 %r0,  [p_rows];\n"
        "    ld.param.u32 %r1,  [p_cols];\n"
        "    ld.param.u32 %r2,  [p_sr_seed];\n"
        "    ld.global.nc.f32 %f0, [%rd2]; max.f32 %f0, %f0, 0f2B8CBCCC;\n"
        "    mul.f32 %f1, %f0, 0f3E2AAAAB; rcp.approx.ftz.f32 %f2, %f0;\n"
        "    mov.u32 %r3, %tid.x; shr.u32 %r4, %r3, 5; and.b32 %r5, %r3, 31;\n" /* wid, lane */
        "    mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 5;\n" /* col0 */
        "    mov.u32 %r7, %ctaid.y; shl.b32 %r7, %r7, 5;\n" /* row0 */
        "    mov.u64 %rd4, ttile;\n"
        "    mov.u32 %r8, 0;\n"
        "L_TQ4_LD:\n"
        "    setp.ge.u32 %p0, %r8, 32; @%p0 bra L_TQ4_BAR;\n"
        "    add.u32 %r9, %r4, %r8;\n"                    /* ly (0..31) */
        "    add.u32 %r10, %r7, %r9; add.u32 %r11, %r6, %r5;\n"
        "    mul.wide.u32 %rd5, %r10, %r1; cvt.u64.u32 %rd6, %r11; add.u64 %rd5, %rd5, %rd6;\n"
        "    shl.b64 %rd5, %rd5, 2; add.u64 %rd5, %rd3, %rd5;\n"
        "    ld.global.nc.f32 %f3, [%rd5];\n"
        "    mad.lo.u32 %r12, %r9, 33, %r5; shl.b32 %r12, %r12, 2; cvt.u64.u32 %rd6, %r12;\n"
        "    add.u64 %rd6, %rd4, %rd6; st.shared.f32 [%rd6], %f3;\n"
        "    add.u32 %r8, %r8, 8; bra L_TQ4_LD;\n"
        "L_TQ4_BAR:\n"
        "    bar.sync 0;\n"
        "    shr.u32 %r13, %r0, 1;\n"                      /* rows/2 */
        "    shr.u32 %r14, %r0, 4;\n"                      /* rows/16 */
        "    mov.u32 %r8, 0;\n"                            /* tr = 0..3 */
        "L_TQ4_ST:\n"
        "    setp.ge.u32 %p0, %r8, 4; @%p0 bra L_TQ4_DONE;\n"
        "    shl.b32 %r9, %r4, 2; add.u32 %r9, %r9, %r8;\n" /* local col (0..31) */
        "    add.u32 %r10, %r6, %r9;\n"                     /* out_row */
        "    mad.lo.u32 %r12, %r5, 33, %r9; shl.b32 %r12, %r12, 2; cvt.u64.u32 %rd6, %r12;\n"
        "    add.u64 %rd6, %rd4, %rd6; ld.shared.f32 %f3, [%rd6];\n",
        f);
    emit_nvfp4_rht16_1lane(f, "%f3", "%r5", "%r2", "L_TQ4_NORHT");
    fputs(
        "    abs.f32 %f4, %f3;\n"
        "    shfl.sync.bfly.b32 %f5, %f4, 1, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;\n"
        "    shfl.sync.bfly.b32 %f5, %f4, 2, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;\n"
        "    shfl.sync.bfly.b32 %f5, %f4, 4, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;\n"
        "    shfl.sync.bfly.b32 %f5, %f4, 8, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;\n"
        "    mul.f32 %f6, %f4, %f2;\n"
        "    cvt.rn.satfinite.e4m3x2.f32 %h0, %f6, %f6; and.b16 %h1, %h0, 0x00FF;\n"
        "    cvt.rn.f16x2.e4m3x2 %r15, %h0; mov.b32 {%h2, %h3}, %r15; cvt.f32.f16 %f7, %h2;\n"
        "    and.b32 %r16, %r5, 15; setp.eq.u32 %p1, %r16, 0; @!%p1 bra L_TQ4_SKIPS;\n"
        "    mul.wide.u32 %rd7, %r10, %r14;\n"
        "    shr.u32 %r17, %r7, 4; shr.u32 %r18, %r5, 4; add.u32 %r17, %r17, %r18;\n"
        "    cvt.u64.u32 %rd8, %r17; add.u64 %rd7, %rd7, %rd8; add.u64 %rd7, %rd1, %rd7;\n"
        "    cvt.u32.u16 %r19, %h1; st.global.u8 [%rd7], %r19;\n"
        "L_TQ4_SKIPS:\n"
        "    mul.f32 %f8, %f7, %f1; setp.gt.f32 %p2, %f8, 0f00000000;\n"
        "    rcp.approx.ftz.f32 %f9, %f8; selp.f32 %f9, %f9, 0f00000000, %p2;\n"
        "    mul.f32 %f3, %f3, %f9;\n"
        "    and.b32 %r20, %r2, 0x7FFFFFFF; setp.ne.u32 %p3, %r20, 0; @!%p3 bra L_TQ4_PACK;\n"
        "    add.u32 %r20, %r7, %r5; mad.lo.u32 %r20, %r10, %r0, %r20; xor.b32 %r20, %r20, %r2;\n"
        "    add.u32 %r20, %r20, 0x9E3779B9;\n"
        "    shr.u32 %r21, %r20, 16; xor.b32 %r20, %r20, %r21; mul.lo.u32 %r20, %r20, 0x85EBCA6B;\n"
        "    shr.u32 %r21, %r20, 13; xor.b32 %r20, %r20, %r21; mul.lo.u32 %r20, %r20, 0xC2B2AE35;\n"
        "    shr.u32 %r21, %r20, 16; xor.b32 %r20, %r20, %r21;\n"
        "    and.b32 %r21, %r20, 0xFFFF; cvt.rn.f32.u32 %f10, %r21; mul.f32 %f10, %f10, 0f37800000;\n",
        f);
    emit_nvfp4_sr_elem(f, "%f3", "%f10");
    fputs(
        "L_TQ4_PACK:\n"
        "    shfl.sync.bfly.b32 %f11, %f3, 1, 0x1f, 0xffffffff;\n"
        "    and.b32 %r22, %r5, 1; setp.eq.u32 %p4, %r22, 0; @!%p4 bra L_TQ4_NEXT;\n"
        "    cvt.rn.satfinite.e2m1x2.f32 %b0, %f11, %f3;\n"
        "    mul.wide.u32 %rd9, %r10, %r13;\n"
        "    shr.u32 %r23, %r7, 1; shr.u32 %r18, %r5, 1; add.u32 %r23, %r23, %r18;\n"
        "    cvt.u64.u32 %rd10, %r23; add.u64 %rd9, %rd9, %rd10; add.u64 %rd9, %rd0, %rd9;\n"
        "    st.global.u8 [%rd9], %b0;\n"
        "L_TQ4_NEXT:\n"
        "    add.u32 %r8, %r8, 1; bra L_TQ4_ST;\n"
        "L_TQ4_DONE:\n    ret;\n}\n\n",
        f);

    /* 4. Fused RMSNorm -> FP32 + NVFP4 (e2m1x2 + 1x16 ue4m3, fixed S_tensor=1/16 -> d_scale=0.375f, 0 absmax pass!)
     *    Grid: (rows, 1, 1), Block: (256, 1, 1), cols % 16 == 0. */
    fputs(
        ".visible .entry lat_rmsnorm_nvfp4(\n"
        "    .param .u64 p_out_f32, .param .u64 p_out_q, .param .u64 p_out_s,\n"
        "    .param .u64 p_scale, .param .u64 p_in, .param .u64 p_w,\n"
        "    .param .u32 p_cols, .param .f32 p_eps\n"
        ") {\n"
        "    .shared .align 16 .b8 rsm[32];\n"
        "    .reg .pred %p<5>;\n"
        "    .reg .b8   %b<2>;\n"
        "    .reg .b16  %h<5>;\n"
        "    .reg .b32  %r<16>;\n"
        "    .reg .f32  %f<20>;\n"
        "    .reg .u64  %rd<12>;\n"
        "    ld.param.u64 %rd0, [p_out_f32];\n"
        "    ld.param.u64 %rd1, [p_out_q];\n"
        "    ld.param.u64 %rd2, [p_out_s];\n"
        "    ld.param.u64 %rd3, [p_scale];\n"
        "    ld.param.u64 %rd4, [p_in];\n"
        "    ld.param.u64 %rd5, [p_w];\n"
        "    ld.param.u32 %r0,  [p_cols];\n"
        "    ld.param.f32 %f0,  [p_eps];\n"
        "    mov.u32 %r1, %ctaid.x; mov.u32 %r2, %tid.x;\n"
        "    setp.eq.u32 %p0, %r1, 0; setp.eq.u32 %p1, %r2, 0; and.pred %p0, %p0, %p1;\n"
        "    @%p0 st.global.f32 [%rd3], 0f3EC00000;\n" /* d_scale = 0.375f -> S_tensor = 1/16 */
        "    shr.u32 %r3, %r0, 2;\n"                  /* cols_vec4 */
        "    mul.wide.u32 %rd6, %r1, %r0; shl.b64 %rd6, %rd6, 2;\n"
        "    add.u64 %rd7, %rd4, %rd6;\n"             /* in_row */
        "    add.u64 %rd8, %rd0, %rd6;\n"             /* out_f32_row */
        "    mov.f32 %f1, 0f00000000;\n"
        "    mov.u32 %r4, %r2;\n"
        "L_RN4_SQ:\n"
        "    setp.ge.u32 %p0, %r4, %r3; @%p0 bra L_RN4_RED;\n"
        "    cvt.u64.u32 %rd9, %r4; shl.b64 %rd9, %rd9, 4; add.u64 %rd9, %rd7, %rd9;\n"
        "    ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd9];\n"
        "    fma.rn.f32 %f1, %f2, %f2, %f1; fma.rn.f32 %f1, %f3, %f3, %f1;\n"
        "    fma.rn.f32 %f1, %f4, %f4, %f1; fma.rn.f32 %f1, %f5, %f5, %f1;\n"
        "    add.u32 %r4, %r4, 256; bra L_RN4_SQ;\n"
        "L_RN4_RED:\n"
        "    shfl.sync.bfly.b32 %f2, %f1, 16, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f2;\n"
        "    shfl.sync.bfly.b32 %f2, %f1, 8,  0x1f, 0xffffffff; add.f32 %f1, %f1, %f2;\n"
        "    shfl.sync.bfly.b32 %f2, %f1, 4,  0x1f, 0xffffffff; add.f32 %f1, %f1, %f2;\n"
        "    shfl.sync.bfly.b32 %f2, %f1, 2,  0x1f, 0xffffffff; add.f32 %f1, %f1, %f2;\n"
        "    shfl.sync.bfly.b32 %f2, %f1, 1,  0x1f, 0xffffffff; add.f32 %f1, %f1, %f2;\n"
        "    and.b32 %r5, %r2, 31; shr.u32 %r6, %r2, 5;\n"
        "    mov.u64 %rd10, rsm;\n"
        "    setp.eq.u32 %p0, %r5, 0; @!%p0 bra L_RN4_B1;\n"
        "    shl.b32 %r7, %r6, 2; cvt.u64.u32 %rd11, %r7; add.u64 %rd11, %rd10, %rd11;\n"
        "    st.shared.f32 [%rd11], %f1;\n"
        "L_RN4_B1:\n"
        "    bar.sync 0;\n"
        "    ld.shared.f32 %f1, [%rd10+0];  ld.shared.f32 %f2, [%rd10+4];  add.f32 %f1, %f1, %f2;\n"
        "    ld.shared.f32 %f2, [%rd10+8];  ld.shared.f32 %f3, [%rd10+12]; add.f32 %f2, %f2, %f3; add.f32 %f1, %f1, %f2;\n"
        "    ld.shared.f32 %f2, [%rd10+16]; ld.shared.f32 %f3, [%rd10+20]; add.f32 %f2, %f2, %f3; add.f32 %f1, %f1, %f2;\n"
        "    ld.shared.f32 %f2, [%rd10+24]; ld.shared.f32 %f3, [%rd10+28]; add.f32 %f2, %f2, %f3; add.f32 %f1, %f1, %f2;\n"
        "    cvt.rn.f32.u32 %f2, %r0; rcp.approx.ftz.f32 %f2, %f2;\n"
        "    fma.rn.f32 %f1, %f1, %f2, %f0; rsqrt.approx.ftz.f32 %f1, %f1;\n" /* inv_rms */
        "    shr.u32 %r8, %r0, 1; mul.wide.u32 %rd10, %r1, %r8; add.u64 %rd10, %rd1, %rd10;\n" /* out_q_row */
        "    shr.u32 %r9, %r0, 4; mul.wide.u32 %rd11, %r1, %r9; add.u64 %rd11, %rd2, %rd11;\n" /* out_s_row */
        "    mov.u32 %r4, %r2;\n"
        "L_RN4_WR:\n"
        "    setp.ge.u32 %p0, %r4, %r3; @%p0 bra L_RN4_DONE;\n"
        "    cvt.u64.u32 %rd9, %r4; shl.b64 %rd9, %rd9, 4;\n"
        "    add.u64 %rd6, %rd7, %rd9; ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd6];\n"
        "    add.u64 %rd6, %rd5, %rd9; ld.global.nc.v4.f32 {%f6, %f7, %f8, %f9}, [%rd6];\n"
        "    mul.f32 %f2, %f2, %f1; mul.f32 %f2, %f2, %f6;\n"
        "    mul.f32 %f3, %f3, %f1; mul.f32 %f3, %f3, %f7;\n"
        "    mul.f32 %f4, %f4, %f1; mul.f32 %f4, %f4, %f8;\n"
        "    mul.f32 %f5, %f5, %f1; mul.f32 %f5, %f5, %f9;\n"
        "    add.u64 %rd6, %rd8, %rd9; st.global.v4.f32 [%rd6], {%f2, %f3, %f4, %f5};\n"
        "    abs.f32 %f10, %f2; abs.f32 %f11, %f3; abs.f32 %f12, %f4; abs.f32 %f13, %f5;\n"
        "    max.f32 %f10, %f10, %f11; max.f32 %f12, %f12, %f13; max.f32 %f10, %f10, %f12;\n"
        "    shfl.sync.bfly.b32 %f11, %f10, 1, 0x1f, 0xffffffff; max.f32 %f10, %f10, %f11;\n"
        "    shfl.sync.bfly.b32 %f11, %f10, 2, 0x1f, 0xffffffff; max.f32 %f10, %f10, %f11;\n"
        "    mul.f32 %f12, %f10, 0f402AAAAB;\n" /* * (1 / 0.375) = 2.6666667 */
        "    cvt.rn.satfinite.e4m3x2.f32 %h0, %f12, %f12; and.b16 %h1, %h0, 0x00FF;\n"
        "    cvt.rn.f16x2.e4m3x2 %r10, %h0; mov.b32 {%h2, %h3}, %r10; cvt.f32.f16 %f13, %h2;\n"
        "    and.b32 %r11, %r4, 3; setp.eq.u32 %p1, %r11, 0; @!%p1 bra L_RN4_SKIPS;\n"
        "    shr.u32 %r12, %r4, 2; cvt.u64.u32 %rd6, %r12; add.u64 %rd6, %rd11, %rd6;\n"
        "    cvt.u32.u16 %r13, %h1; st.global.u8 [%rd6], %r13;\n"
        "L_RN4_SKIPS:\n"
        "    mul.f32 %f14, %f13, 0f3D800000; setp.gt.f32 %p2, %f14, 0f00000000;\n" /* S_tensor = 1/16 = 0.0625 */
        "    rcp.approx.ftz.f32 %f15, %f14; selp.f32 %f15, %f15, 0f00000000, %p2;\n"
        "    mul.f32 %f2, %f2, %f15; mul.f32 %f3, %f3, %f15;\n"
        "    mul.f32 %f4, %f4, %f15; mul.f32 %f5, %f5, %f15;\n"
        "    cvt.rn.satfinite.e2m1x2.f32 %b0, %f3, %f2;\n"
        "    cvt.rn.satfinite.e2m1x2.f32 %b1, %f5, %f4;\n"
        "    mov.b16 %h4, {%b0, %b1};\n"
        "    cvt.u64.u32 %rd6, %r4; shl.b64 %rd6, %rd6, 1; add.u64 %rd6, %rd10, %rd6;\n"
        "    st.global.u16 [%rd6], %h4;\n"
        "    add.u32 %r4, %r4, 256; bra L_RN4_WR;\n"
        "L_RN4_DONE:\n    ret;\n}\n\n",
        f);

    /* 5. Fused ReLU^2 -> FP32 + NVFP4 (e2m1x2 + 1x16 ue4m3, fixed S_tensor=1/8 -> d_scale=0.75f, 0 absmax pass!)
     *    Grid: ((rows*cols/4 + 255)/256, 1, 1), Block: (256, 1, 1). */
    fputs(
        ".visible .entry lat_relu2_nvfp4(\n"
        "    .param .u64 p_out_f32, .param .u64 p_out_q, .param .u64 p_out_s,\n"
        "    .param .u64 p_scale, .param .u64 p_in, .param .u32 p_n_vec4\n"
        ") {\n"
        "    .reg .pred %p<5>;\n"
        "    .reg .b8   %b<2>;\n"
        "    .reg .b16  %h<5>;\n"
        "    .reg .b32  %r<12>;\n"
        "    .reg .f32  %f<16>;\n"
        "    .reg .u64  %rd<10>;\n"
        "    ld.param.u64 %rd0, [p_out_f32];\n"
        "    ld.param.u64 %rd1, [p_out_q];\n"
        "    ld.param.u64 %rd2, [p_out_s];\n"
        "    ld.param.u64 %rd3, [p_scale];\n"
        "    ld.param.u64 %rd4, [p_in];\n"
        "    ld.param.u32 %r0,  [p_n_vec4];\n"
        "    mov.u32 %r1, %ctaid.x; mov.u32 %r2, %tid.x;\n"
        "    mad.lo.u32 %r3, %r1, 256, %r2;\n"
        "    setp.eq.u32 %p0, %r3, 0; @%p0 st.global.f32 [%rd3], 0f3F400000;\n" /* d_scale = 0.75f -> S_tensor = 1/8 */
        "    setp.ge.u32 %p0, %r3, %r0; @%p0 bra L_RL4_DONE;\n"
        "    cvt.u64.u32 %rd5, %r3; shl.b64 %rd6, %rd5, 4;\n"
        "    add.u64 %rd7, %rd4, %rd6; ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd7];\n"
        "    max.f32 %f0, %f0, 0f00000000; mul.f32 %f0, %f0, %f0;\n"
        "    max.f32 %f1, %f1, 0f00000000; mul.f32 %f1, %f1, %f1;\n"
        "    max.f32 %f2, %f2, 0f00000000; mul.f32 %f2, %f2, %f2;\n"
        "    max.f32 %f3, %f3, 0f00000000; mul.f32 %f3, %f3, %f3;\n"
        "    add.u64 %rd7, %rd0, %rd6; st.global.v4.f32 [%rd7], {%f0, %f1, %f2, %f3};\n"
        "    max.f32 %f4, %f0, %f1; max.f32 %f5, %f2, %f3; max.f32 %f4, %f4, %f5;\n"
        "    shfl.sync.bfly.b32 %f5, %f4, 1, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;\n"
        "    shfl.sync.bfly.b32 %f5, %f4, 2, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;\n"
        "    mul.f32 %f6, %f4, 0f3FAAAAAB;\n" /* * (1 / 0.75) = 1.3333334 */
        "    cvt.rn.satfinite.e4m3x2.f32 %h0, %f6, %f6; and.b16 %h1, %h0, 0x00FF;\n"
        "    cvt.rn.f16x2.e4m3x2 %r4, %h0; mov.b32 {%h2, %h3}, %r4; cvt.f32.f16 %f7, %h2;\n"
        "    and.b32 %r5, %r3, 3; setp.eq.u32 %p1, %r5, 0; @!%p1 bra L_RL4_SKIPS;\n"
        "    shr.u32 %r6, %r3, 2; cvt.u64.u32 %rd8, %r6; add.u64 %rd8, %rd2, %rd8;\n"
        "    cvt.u32.u16 %r7, %h1; st.global.u8 [%rd8], %r7;\n"
        "L_RL4_SKIPS:\n"
        "    mul.f32 %f8, %f7, 0f3E000000; setp.gt.f32 %p2, %f8, 0f00000000;\n" /* S_tensor = 1/8 = 0.125 */
        "    rcp.approx.ftz.f32 %f9, %f8; selp.f32 %f9, %f9, 0f00000000, %p2;\n"
        "    mul.f32 %f0, %f0, %f9; mul.f32 %f1, %f1, %f9;\n"
        "    mul.f32 %f2, %f2, %f9; mul.f32 %f3, %f3, %f9;\n"
        "    cvt.rn.satfinite.e2m1x2.f32 %b0, %f1, %f0;\n"
        "    cvt.rn.satfinite.e2m1x2.f32 %b1, %f3, %f2;\n"
        "    mov.b16 %h4, {%b0, %b1};\n"
        "    shl.b64 %rd9, %rd5, 1; add.u64 %rd9, %rd1, %rd9;\n"
        "    st.global.u16 [%rd9], %h4;\n"
        "L_RL4_DONE:\n    ret;\n}\n\n",
        f);

    /* 6. BF16 -> Dual NVFP4 (row-wise Q/S + transposed Qt/St) with optional fused ReLU^2 backward (p_pre != 0)!
     *    Reads BF16 p_in (and optional BF16 p_pre) ONCE, writes d_scale[0] = p_scale_val (zero absmax pass!).
     *    Grid: (cols/32, rows/32, 1), Block: (256, 1, 1), 32x33 FP32 SMEM (4224 B). */
    fputs(
        ".visible .entry lat_quant_dual_nvfp4_bf16(\n"
        "    .param .u64 p_q, .param .u64 p_s, .param .u64 p_qt, .param .u64 p_st,\n"
        "    .param .u64 p_scale, .param .u64 p_in, .param .u64 p_pre,\n"
        "    .param .u32 p_rows, .param .u32 p_cols, .param .f32 p_scale_val, .param .u32 p_sr_seed\n"
        ") {\n"
        "    .shared .align 16 .b8 dtile[4224];\n"
        "    .reg .pred %p<10>;\n"
        "    .reg .b8   %b<2>;\n"
        "    .reg .b16  %h<6>;\n"
        "    .reg .b32  %r<26>;\n"
        "    .reg .f32  %f<16>;\n"
        "    .reg .u64  %rd<14>;\n"
        "    ld.param.u64 %rd0, [p_q];\n"
        "    ld.param.u64 %rd1, [p_s];\n"
        "    ld.param.u64 %rd2, [p_qt];\n"
        "    ld.param.u64 %rd3, [p_st];\n"
        "    ld.param.u64 %rd4, [p_scale];\n"
        "    ld.param.u64 %rd5, [p_in];\n"
        "    ld.param.u64 %rd6, [p_pre];\n"
        "    ld.param.u32 %r0,  [p_rows];\n"
        "    ld.param.u32 %r1,  [p_cols];\n"
        "    ld.param.f32 %f0,  [p_scale_val];\n"
        "    ld.param.u32 %r2,  [p_sr_seed];\n"
        "    mov.u32 %r3, %tid.x; shr.u32 %r4, %r3, 5; and.b32 %r5, %r3, 31;\n"
        "    mov.u32 %r6, %ctaid.x; mov.u32 %r7, %ctaid.y;\n"
        "    or.b32 %r8, %r6, %r7; or.b32 %r8, %r8, %r3; setp.eq.u32 %p0, %r8, 0;\n"
        "    setp.gt.f32 %p8, %f0, 0f00000000;\n"
        "    and.pred %p9, %p0, %p8;\n"
        "    @%p9 st.global.f32 [%rd4], %f0;\n"
        "    @%p8 bra L_DQ4_HAVESC;\n"
        "    ld.global.nc.f32 %f0, [%rd4]; max.f32 %f0, %f0, 0f2B8CBCCC;\n"
        "L_DQ4_HAVESC:\n"
        "    setp.ne.u64 %p5, %rd0, 0;\n"          /* write row-wise q/s? */
        "    setp.ne.u64 %p6, %rd2, 0;\n"          /* write transposed qt/st? */
        "    setp.ne.u64 %p7, %rd6, 0;\n"          /* apply ReLU^2 bwd? */
        "    mul.f32 %f1, %f0, 0f3E2AAAAB; rcp.approx.ftz.f32 %f2, %f0;\n"
        "    shl.b32 %r6, %r6, 5; shl.b32 %r7, %r7, 5;\n" /* col0, row0 */
        "    shr.u32 %r13, %r1, 1; shr.u32 %r14, %r1, 4;\n" /* cols/2, cols/16 */
        "    mov.u64 %rd7, dtile;\n"
        "    mov.u32 %r8, 0;\n"
        "L_DQ4_LD:\n"
        "    setp.ge.u32 %p0, %r8, 32; @%p0 bra L_DQ4_BAR;\n"
        "    add.u32 %r9, %r4, %r8; add.u32 %r10, %r7, %r9; add.u32 %r11, %r6, %r5;\n"
        "    mul.wide.u32 %rd8, %r10, %r1; cvt.u64.u32 %rd9, %r11; add.u64 %rd8, %rd8, %rd9;\n"
        "    shl.b64 %rd9, %rd8, 1; add.u64 %rd10, %rd5, %rd9;\n"
        "    ld.global.nc.u16 %h5, [%rd10]; cvt.f32.bf16 %f3, %h5;\n"
        "    @!%p7 bra L_DQ4_NOPRE;\n"
        "    add.u64 %rd10, %rd6, %rd9; ld.global.nc.u16 %h5, [%rd10]; cvt.f32.bf16 %f12, %h5;\n"
        "    max.f32 %f12, %f12, 0f00000000; add.f32 %f12, %f12, %f12; mul.f32 %f3, %f3, %f12;\n"
        "L_DQ4_NOPRE:\n"
        "    mad.lo.u32 %r12, %r9, 33, %r5; shl.b32 %r12, %r12, 2; cvt.u64.u32 %rd10, %r12;\n"
        "    add.u64 %rd10, %rd7, %rd10; @%p6 st.shared.f32 [%rd10], %f3;\n"
        "    @!%p5 bra L_DQ4_LN;\n",
        f);
    emit_nvfp4_rht16_1lane(f, "%f3", "%r5", "%r2", "L_DQ4_RNORHT");
    fputs(
        "    abs.f32 %f4, %f3;\n"
        "    shfl.sync.bfly.b32 %f5, %f4, 1, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;\n"
        "    shfl.sync.bfly.b32 %f5, %f4, 2, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;\n"
        "    shfl.sync.bfly.b32 %f5, %f4, 4, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;\n"
        "    shfl.sync.bfly.b32 %f5, %f4, 8, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;\n"
        "    mul.f32 %f6, %f4, %f2;\n"
        "    cvt.rn.satfinite.e4m3x2.f32 %h0, %f6, %f6; and.b16 %h1, %h0, 0x00FF;\n"
        "    cvt.rn.f16x2.e4m3x2 %r15, %h0; mov.b32 {%h2, %h3}, %r15; cvt.f32.f16 %f7, %h2;\n"
        "    and.b32 %r16, %r5, 15; setp.eq.u32 %p1, %r16, 0; @!%p1 bra L_DQ4_RS;\n"
        "    mul.wide.u32 %rd10, %r10, %r14;\n"
        "    shr.u32 %r17, %r6, 4; shr.u32 %r18, %r5, 4; add.u32 %r17, %r17, %r18;\n"
        "    cvt.u64.u32 %rd11, %r17; add.u64 %rd10, %rd10, %rd11; add.u64 %rd10, %rd1, %rd10;\n"
        "    cvt.u32.u16 %r19, %h1; st.global.u8 [%rd10], %r19;\n"
        "L_DQ4_RS:\n"
        "    mul.f32 %f8, %f7, %f1; setp.gt.f32 %p2, %f8, 0f00000000;\n"
        "    rcp.approx.ftz.f32 %f9, %f8; selp.f32 %f9, %f9, 0f00000000, %p2;\n"
        "    mul.f32 %f3, %f3, %f9;\n"
        "    and.b32 %r20, %r2, 0x7FFFFFFF; setp.ne.u32 %p3, %r20, 0; @!%p3 bra L_DQ4_RP;\n"
        "    mad.lo.u32 %r20, %r10, %r1, %r11; xor.b32 %r20, %r20, %r2;\n"
        "    add.u32 %r20, %r20, 0x9E3779B9;\n"
        "    shr.u32 %r21, %r20, 16; xor.b32 %r20, %r20, %r21; mul.lo.u32 %r20, %r20, 0x85EBCA6B;\n"
        "    shr.u32 %r21, %r20, 13; xor.b32 %r20, %r20, %r21; mul.lo.u32 %r20, %r20, 0xC2B2AE35;\n"
        "    shr.u32 %r21, %r20, 16; xor.b32 %r20, %r20, %r21;\n"
        "    and.b32 %r21, %r20, 0xFFFF; cvt.rn.f32.u32 %f10, %r21; mul.f32 %f10, %f10, 0f37800000;\n",
        f);
    emit_nvfp4_sr_elem(f, "%f3", "%f10");
    fputs(
        "L_DQ4_RP:\n"
        "    shfl.sync.bfly.b32 %f11, %f3, 1, 0x1f, 0xffffffff;\n"
        "    and.b32 %r22, %r5, 1; setp.eq.u32 %p4, %r22, 0; @!%p4 bra L_DQ4_LN;\n"
        "    cvt.rn.satfinite.e2m1x2.f32 %b0, %f11, %f3;\n"
        "    mul.wide.u32 %rd10, %r10, %r13;\n"
        "    shr.u32 %r23, %r6, 1; shr.u32 %r18, %r5, 1; add.u32 %r23, %r23, %r18;\n"
        "    cvt.u64.u32 %rd11, %r23; add.u64 %rd10, %rd10, %rd11; add.u64 %rd10, %rd0, %rd10;\n"
        "    st.global.u8 [%rd10], %b0;\n"
        "L_DQ4_LN:\n"
        "    add.u32 %r8, %r8, 8; bra L_DQ4_LD;\n"
        "L_DQ4_BAR:\n"
        "    @!%p6 bra L_DQ4_DONE;\n"
        "    bar.sync 0;\n"
        "    shr.u32 %r13, %r0, 1; shr.u32 %r14, %r0, 4;\n"
        "    xor.b32 %r24, %r2, 0x5A5A5A5A;\n"
        "    mov.u32 %r8, 0;\n"
        "L_DQ4_ST:\n"
        "    setp.ge.u32 %p0, %r8, 4; @%p0 bra L_DQ4_DONE;\n"
        "    shl.b32 %r9, %r4, 2; add.u32 %r9, %r9, %r8; add.u32 %r10, %r6, %r9;\n"
        "    mad.lo.u32 %r12, %r5, 33, %r9; shl.b32 %r12, %r12, 2; cvt.u64.u32 %rd10, %r12;\n"
        "    add.u64 %rd10, %rd7, %rd10; ld.shared.f32 %f3, [%rd10];\n",
        f);
    emit_nvfp4_rht16_1lane(f, "%f3", "%r5", "%r2", "L_DQ4_TNORHT");
    fputs(
        "    abs.f32 %f4, %f3;\n"
        "    shfl.sync.bfly.b32 %f5, %f4, 1, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;\n"
        "    shfl.sync.bfly.b32 %f5, %f4, 2, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;\n"
        "    shfl.sync.bfly.b32 %f5, %f4, 4, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;\n"
        "    shfl.sync.bfly.b32 %f5, %f4, 8, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;\n"
        "    mul.f32 %f6, %f4, %f2;\n"
        "    cvt.rn.satfinite.e4m3x2.f32 %h0, %f6, %f6; and.b16 %h1, %h0, 0x00FF;\n"
        "    cvt.rn.f16x2.e4m3x2 %r15, %h0; mov.b32 {%h2, %h3}, %r15; cvt.f32.f16 %f7, %h2;\n"
        "    and.b32 %r16, %r5, 15; setp.eq.u32 %p1, %r16, 0; @!%p1 bra L_DQ4_TS;\n"
        "    mul.wide.u32 %rd10, %r10, %r14;\n"
        "    shr.u32 %r17, %r7, 4; shr.u32 %r18, %r5, 4; add.u32 %r17, %r17, %r18;\n"
        "    cvt.u64.u32 %rd11, %r17; add.u64 %rd10, %rd10, %rd11; add.u64 %rd10, %rd3, %rd10;\n"
        "    cvt.u32.u16 %r19, %h1; st.global.u8 [%rd10], %r19;\n"
        "L_DQ4_TS:\n"
        "    mul.f32 %f8, %f7, %f1; setp.gt.f32 %p2, %f8, 0f00000000;\n"
        "    rcp.approx.ftz.f32 %f9, %f8; selp.f32 %f9, %f9, 0f00000000, %p2;\n"
        "    mul.f32 %f3, %f3, %f9;\n"
        "    and.b32 %r20, %r2, 0x7FFFFFFF; setp.ne.u32 %p3, %r20, 0; @!%p3 bra L_DQ4_TP;\n"
        "    add.u32 %r20, %r7, %r5; mad.lo.u32 %r20, %r10, %r0, %r20; xor.b32 %r20, %r20, %r24;\n"
        "    add.u32 %r20, %r20, 0x9E3779B9;\n"
        "    shr.u32 %r21, %r20, 16; xor.b32 %r20, %r20, %r21; mul.lo.u32 %r20, %r20, 0x85EBCA6B;\n"
        "    shr.u32 %r21, %r20, 13; xor.b32 %r20, %r20, %r21; mul.lo.u32 %r20, %r20, 0xC2B2AE35;\n"
        "    shr.u32 %r21, %r20, 16; xor.b32 %r20, %r20, %r21;\n"
        "    and.b32 %r21, %r20, 0xFFFF; cvt.rn.f32.u32 %f10, %r21; mul.f32 %f10, %f10, 0f37800000;\n",
        f);
    emit_nvfp4_sr_elem(f, "%f3", "%f10");
    fputs(
        "L_DQ4_TP:\n"
        "    shfl.sync.bfly.b32 %f11, %f3, 1, 0x1f, 0xffffffff;\n"
        "    and.b32 %r22, %r5, 1; setp.eq.u32 %p4, %r22, 0; @!%p4 bra L_DQ4_TN;\n"
        "    cvt.rn.satfinite.e2m1x2.f32 %b0, %f11, %f3;\n"
        "    mul.wide.u32 %rd10, %r10, %r13;\n"
        "    shr.u32 %r23, %r7, 1; shr.u32 %r18, %r5, 1; add.u32 %r23, %r23, %r18;\n"
        "    cvt.u64.u32 %rd11, %r23; add.u64 %rd10, %rd10, %rd11; add.u64 %rd10, %rd2, %rd10;\n"
        "    st.global.u8 [%rd10], %b0;\n"
        "L_DQ4_TN:\n"
        "    add.u32 %r8, %r8, 1; bra L_DQ4_ST;\n"
        "L_DQ4_DONE:\n    ret;\n}\n\n",
        f);

    /* 7. Fused [Optional Resid-Add] + BF16 RMSNorm -> BF16 Out + NVFP4 (q, s), d_scale=0.375f!
     *    If p_add != 0: computes x = in + add, writes BF16 x to p_xout, then RMSNorm(x) * w -> BF16 p_out_b + NVFP4! */
    fputs(
        ".visible .entry lat_rmsnorm_nvfp4_bf16(\n"
        "    .param .u64 p_xout, .param .u64 p_out_b, .param .u64 p_out_q, .param .u64 p_out_s,\n"
        "    .param .u64 p_scale, .param .u64 p_in, .param .u64 p_add, .param .u64 p_w,\n"
        "    .param .u32 p_cols, .param .f32 p_eps, .param .u32 p_rht\n"
        ") {\n"
        "    .shared .align 16 .b8 rsm[32];\n"
        "    .reg .pred %p<6>;\n"
        "    .reg .b8   %b<2>;\n"
        "    .reg .b16  %h<12>;\n"
        "    .reg .b32  %r<19>;\n"
        "    .reg .f32  %f<22>;\n"
        "    .reg .u64  %rd<16>;\n"
        "    ld.param.u64 %rd12, [p_xout];\n"
        "    ld.param.u64 %rd0,  [p_out_b];\n"
        "    ld.param.u64 %rd1,  [p_out_q];\n"
        "    ld.param.u64 %rd2,  [p_out_s];\n"
        "    ld.param.u64 %rd3,  [p_scale];\n"
        "    ld.param.u64 %rd4,  [p_in];\n"
        "    ld.param.u64 %rd13, [p_add];\n"
        "    ld.param.u64 %rd5,  [p_w];\n"
        "    ld.param.u32 %r0,   [p_cols];\n"
        "    ld.param.f32 %f0,   [p_eps];\n"
        "    ld.param.u32 %r18,  [p_rht];\n"
        "    setp.ne.u64 %p5, %rd13, 0;\n"
        "    mov.u32 %r1, %ctaid.x; mov.u32 %r2, %tid.x;\n"
        "    setp.eq.u32 %p0, %r1, 0; setp.eq.u32 %p1, %r2, 0; and.pred %p0, %p0, %p1;\n"
        "    @%p0 st.global.f32 [%rd3], 0f3EC00000;\n"
        "    shr.u32 %r3, %r0, 2;\n"
        "    mul.wide.u32 %rd6, %r1, %r0; shl.b64 %rd6, %rd6, 1;\n" /* BF16 row offset */
        "    add.u64 %rd7, %rd4, %rd6;\n"             /* in_row */
        "    add.u64 %rd8, %rd0, %rd6;\n"             /* out_b_row */
        "    add.u64 %rd14, %rd13, %rd6;\n"           /* add_row */
        "    add.u64 %rd15, %rd12, %rd6;\n"           /* xout_row */
        "    mov.f32 %f1, 0f00000000;\n"
        "    mov.u32 %r4, %r2;\n"
        "L_RN4B_SQ:\n"
        "    setp.ge.u32 %p0, %r4, %r3; @%p0 bra L_RN4B_RED;\n"
        "    cvt.u64.u32 %rd9, %r4; shl.b64 %rd9, %rd9, 3;\n" /* 4 bf16 = 8 bytes */
        "    add.u64 %rd6, %rd7, %rd9; ld.global.nc.v2.b32 {%r14, %r15}, [%rd6];\n"
        "    mov.b32 {%h6, %h7}, %r14; mov.b32 {%h8, %h9}, %r15;\n"
        "    cvt.f32.bf16 %f2, %h6; cvt.f32.bf16 %f3, %h7; cvt.f32.bf16 %f4, %h8; cvt.f32.bf16 %f5, %h9;\n"
        "    @!%p5 bra L_RN4B_NOADD;\n"
        "    add.u64 %rd6, %rd14, %rd9; ld.global.nc.v2.b32 {%r14, %r15}, [%rd6];\n"
        "    mov.b32 {%h6, %h7}, %r14; mov.b32 {%h8, %h9}, %r15;\n"
        "    cvt.f32.bf16 %f6, %h6; cvt.f32.bf16 %f7, %h7; cvt.f32.bf16 %f8, %h8; cvt.f32.bf16 %f9, %h9;\n"
        "    add.f32 %f2, %f2, %f6; add.f32 %f3, %f3, %f7; add.f32 %f4, %f4, %f8; add.f32 %f5, %f5, %f9;\n"
        "    cvt.rn.bf16x2.f32 %r14, %f3, %f2; cvt.rn.bf16x2.f32 %r15, %f5, %f4;\n"
        "    add.u64 %rd6, %rd15, %rd9; st.global.v2.b32 [%rd6], {%r14, %r15};\n"
        "L_RN4B_NOADD:\n"
        "    fma.rn.f32 %f1, %f2, %f2, %f1; fma.rn.f32 %f1, %f3, %f3, %f1;\n"
        "    fma.rn.f32 %f1, %f4, %f4, %f1; fma.rn.f32 %f1, %f5, %f5, %f1;\n"
        "    add.u32 %r4, %r4, 256; bra L_RN4B_SQ;\n"
        "L_RN4B_RED:\n"
        "    shfl.sync.bfly.b32 %f2, %f1, 16, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f2;\n"
        "    shfl.sync.bfly.b32 %f2, %f1, 8,  0x1f, 0xffffffff; add.f32 %f1, %f1, %f2;\n"
        "    shfl.sync.bfly.b32 %f2, %f1, 4,  0x1f, 0xffffffff; add.f32 %f1, %f1, %f2;\n"
        "    shfl.sync.bfly.b32 %f2, %f1, 2,  0x1f, 0xffffffff; add.f32 %f1, %f1, %f2;\n"
        "    shfl.sync.bfly.b32 %f2, %f1, 1,  0x1f, 0xffffffff; add.f32 %f1, %f1, %f2;\n"
        "    and.b32 %r5, %r2, 31; shr.u32 %r6, %r2, 5;\n"
        "    mov.u64 %rd10, rsm;\n"
        "    setp.eq.u32 %p0, %r5, 0; @!%p0 bra L_RN4B_B1;\n"
        "    shl.b32 %r7, %r6, 2; cvt.u64.u32 %rd11, %r7; add.u64 %rd11, %rd10, %rd11;\n"
        "    st.shared.f32 [%rd11], %f1;\n"
        "L_RN4B_B1:\n"
        "    bar.sync 0;\n"
        "    ld.shared.f32 %f1, [%rd10+0];  ld.shared.f32 %f2, [%rd10+4];  add.f32 %f1, %f1, %f2;\n"
        "    ld.shared.f32 %f2, [%rd10+8];  ld.shared.f32 %f3, [%rd10+12]; add.f32 %f2, %f2, %f3; add.f32 %f1, %f1, %f2;\n"
        "    ld.shared.f32 %f2, [%rd10+16]; ld.shared.f32 %f3, [%rd10+20]; add.f32 %f2, %f2, %f3; add.f32 %f1, %f1, %f2;\n"
        "    ld.shared.f32 %f2, [%rd10+24]; ld.shared.f32 %f3, [%rd10+28]; add.f32 %f2, %f2, %f3; add.f32 %f1, %f1, %f2;\n"
        "    cvt.rn.f32.u32 %f2, %r0; rcp.approx.ftz.f32 %f2, %f2;\n"
        "    fma.rn.f32 %f1, %f1, %f2, %f0; rsqrt.approx.ftz.f32 %f1, %f1;\n"
        "    selp.u64 %rd7, %rd15, %rd7, %p5;\n"      /* read from xout if fused add, else in_row */
        "    shr.u32 %r8, %r0, 1; mul.wide.u32 %rd10, %r1, %r8; add.u64 %rd10, %rd1, %rd10;\n"
        "    shr.u32 %r9, %r0, 4; mul.wide.u32 %rd11, %r1, %r9; add.u64 %rd11, %rd2, %rd11;\n"
        "    mov.u32 %r4, %r2;\n"
        "L_RN4B_WR:\n"
        "    setp.ge.u32 %p0, %r4, %r3; @%p0 bra L_RN4B_DONE;\n"
        "    cvt.u64.u32 %rd9, %r4; shl.b64 %rd9, %rd9, 3;\n"
        "    add.u64 %rd6, %rd7, %rd9; ld.global.v2.b32 {%r14, %r15}, [%rd6];\n"
        "    mov.b32 {%h6, %h7}, %r14; mov.b32 {%h8, %h9}, %r15;\n"
        "    cvt.f32.bf16 %f2, %h6; cvt.f32.bf16 %f3, %h7; cvt.f32.bf16 %f4, %h8; cvt.f32.bf16 %f5, %h9;\n"
        "    shl.b64 %rd6, %rd9, 1; add.u64 %rd6, %rd5, %rd6; ld.global.nc.v4.f32 {%f6, %f7, %f8, %f9}, [%rd6];\n"
        "    mul.f32 %f2, %f2, %f1; mul.f32 %f2, %f2, %f6;\n"
        "    mul.f32 %f3, %f3, %f1; mul.f32 %f3, %f3, %f7;\n"
        "    mul.f32 %f4, %f4, %f1; mul.f32 %f4, %f4, %f8;\n"
        "    mul.f32 %f5, %f5, %f1; mul.f32 %f5, %f5, %f9;\n"
        "    cvt.rn.bf16x2.f32 %r14, %f3, %f2; cvt.rn.bf16x2.f32 %r15, %f5, %f4;\n"
        "    add.u64 %rd6, %rd8, %rd9; st.global.v2.b32 [%rd6], {%r14, %r15};\n",
        f);
    emit_nvfp4_rht16_4lane(f, "%f2", "%f3", "%f4", "%f5", "%r4", "%r18", "L_RN4B_NORHT");
    fputs(
        "    abs.f32 %f10, %f2; abs.f32 %f11, %f3; abs.f32 %f12, %f4; abs.f32 %f13, %f5;\n"
        "    max.f32 %f10, %f10, %f11; max.f32 %f12, %f12, %f13; max.f32 %f10, %f10, %f12;\n"
        "    shfl.sync.bfly.b32 %f11, %f10, 1, 0x1f, 0xffffffff; max.f32 %f10, %f10, %f11;\n"
        "    shfl.sync.bfly.b32 %f11, %f10, 2, 0x1f, 0xffffffff; max.f32 %f10, %f10, %f11;\n"
        "    mul.f32 %f12, %f10, 0f402AAAAB;\n"
        "    cvt.rn.satfinite.e4m3x2.f32 %h0, %f12, %f12; and.b16 %h1, %h0, 0x00FF;\n"
        "    cvt.rn.f16x2.e4m3x2 %r10, %h0; mov.b32 {%h2, %h3}, %r10; cvt.f32.f16 %f13, %h2;\n"
        "    and.b32 %r11, %r4, 3; setp.eq.u32 %p1, %r11, 0; @!%p1 bra L_RN4B_SKIPS;\n"
        "    shr.u32 %r12, %r4, 2; cvt.u64.u32 %rd6, %r12; add.u64 %rd6, %rd11, %rd6;\n"
        "    cvt.u32.u16 %r13, %h1; st.global.u8 [%rd6], %r13;\n"
        "L_RN4B_SKIPS:\n"
        "    mul.f32 %f14, %f13, 0f3D800000; setp.gt.f32 %p2, %f14, 0f00000000;\n"
        "    rcp.approx.ftz.f32 %f15, %f14; selp.f32 %f15, %f15, 0f00000000, %p2;\n"
        "    mul.f32 %f2, %f2, %f15; mul.f32 %f3, %f3, %f15;\n"
        "    mul.f32 %f4, %f4, %f15; mul.f32 %f5, %f5, %f15;\n"
        "    cvt.rn.satfinite.e2m1x2.f32 %b0, %f3, %f2;\n"
        "    cvt.rn.satfinite.e2m1x2.f32 %b1, %f5, %f4;\n"
        "    mov.b16 %h4, {%b0, %b1};\n"
        "    cvt.u64.u32 %rd6, %r4; shl.b64 %rd6, %rd6, 1; add.u64 %rd6, %rd10, %rd6;\n"
        "    st.global.u16 [%rd6], %h4;\n"
        "    add.u32 %r4, %r4, 256; bra L_RN4B_WR;\n"
        "L_RN4B_DONE:\n    ret;\n}\n\n",
        f);

    /* 8. Fused BF16 ReLU^2 -> BF16 Out + NVFP4 (q, s), d_scale=0.75f (zero absmax pass!) */
    fputs(
        ".visible .entry lat_relu2_nvfp4_bf16(\n"
        "    .param .u64 p_out_b, .param .u64 p_out_q, .param .u64 p_out_s,\n"
        "    .param .u64 p_scale, .param .u64 p_in, .param .u32 p_n_vec4, .param .u32 p_rht\n"
        ") {\n"
        "    .reg .pred %p<5>;\n"
        "    .reg .b8   %b<2>;\n"
        "    .reg .b16  %h<10>;\n"
        "    .reg .b32  %r<13>;\n"
        "    .reg .f32  %f<12>;\n"
        "    .reg .u64  %rd<10>;\n"
        "    ld.param.u64 %rd0, [p_out_b];\n"
        "    ld.param.u64 %rd1, [p_out_q];\n"
        "    ld.param.u64 %rd2, [p_out_s];\n"
        "    ld.param.u64 %rd3, [p_scale];\n"
        "    ld.param.u64 %rd4, [p_in];\n"
        "    ld.param.u32 %r0,  [p_n_vec4];\n"
        "    ld.param.u32 %r12, [p_rht];\n"
        "    mov.u32 %r1, %ctaid.x; mov.u32 %r2, %tid.x;\n"
        "    mad.lo.u32 %r3, %r1, 256, %r2;\n"
        "    setp.eq.u32 %p0, %r3, 0; @%p0 st.global.f32 [%rd3], 0f3F400000;\n"
        "    setp.ge.u32 %p0, %r3, %r0; @%p0 bra L_RL4B_DONE;\n"
        "    cvt.u64.u32 %rd5, %r3; shl.b64 %rd6, %rd5, 3;\n"
        "    add.u64 %rd7, %rd4, %rd6; ld.global.nc.v2.b32 {%r8, %r9}, [%rd7];\n"
        "    mov.b32 {%h5, %h6}, %r8; mov.b32 {%h7, %h8}, %r9;\n"
        "    cvt.f32.bf16 %f0, %h5; cvt.f32.bf16 %f1, %h6; cvt.f32.bf16 %f2, %h7; cvt.f32.bf16 %f3, %h8;\n"
        "    max.f32 %f0, %f0, 0f00000000; mul.f32 %f0, %f0, %f0;\n"
        "    max.f32 %f1, %f1, 0f00000000; mul.f32 %f1, %f1, %f1;\n"
        "    max.f32 %f2, %f2, 0f00000000; mul.f32 %f2, %f2, %f2;\n"
        "    max.f32 %f3, %f3, 0f00000000; mul.f32 %f3, %f3, %f3;\n"
        "    cvt.rn.bf16x2.f32 %r8, %f1, %f0; cvt.rn.bf16x2.f32 %r9, %f3, %f2;\n"
        "    add.u64 %rd7, %rd0, %rd6; st.global.v2.b32 [%rd7], {%r8, %r9};\n",
        f);
    emit_nvfp4_rht16_4lane(f, "%f0", "%f1", "%f2", "%f3", "%r3", "%r12", "L_RL4B_NORHT");
    fputs(
        "    abs.f32 %f4, %f0; abs.f32 %f5, %f1; max.f32 %f4, %f4, %f5;\n"
        "    abs.f32 %f5, %f2; abs.f32 %f6, %f3; max.f32 %f5, %f5, %f6; max.f32 %f4, %f4, %f5;\n"
        "    shfl.sync.bfly.b32 %f5, %f4, 1, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;\n"
        "    shfl.sync.bfly.b32 %f5, %f4, 2, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;\n"
        "    mul.f32 %f6, %f4, 0f3FAAAAAB;\n"
        "    cvt.rn.satfinite.e4m3x2.f32 %h0, %f6, %f6; and.b16 %h1, %h0, 0x00FF;\n"
        "    cvt.rn.f16x2.e4m3x2 %r4, %h0; mov.b32 {%h2, %h3}, %r4; cvt.f32.f16 %f7, %h2;\n"
        "    and.b32 %r5, %r3, 3; setp.eq.u32 %p1, %r5, 0; @!%p1 bra L_RL4B_SKIPS;\n"
        "    shr.u32 %r6, %r3, 2; cvt.u64.u32 %rd8, %r6; add.u64 %rd8, %rd2, %rd8;\n"
        "    cvt.u32.u16 %r7, %h1; st.global.u8 [%rd8], %r7;\n"
        "L_RL4B_SKIPS:\n"
        "    mul.f32 %f8, %f7, 0f3E000000; setp.gt.f32 %p2, %f8, 0f00000000;\n"
        "    rcp.approx.ftz.f32 %f9, %f8; selp.f32 %f9, %f9, 0f00000000, %p2;\n"
        "    mul.f32 %f0, %f0, %f9; mul.f32 %f1, %f1, %f9;\n"
        "    mul.f32 %f2, %f2, %f9; mul.f32 %f3, %f3, %f9;\n"
        "    cvt.rn.satfinite.e2m1x2.f32 %b0, %f1, %f0;\n"
        "    cvt.rn.satfinite.e2m1x2.f32 %b1, %f3, %f2;\n"
        "    mov.b16 %h4, {%b0, %b1};\n"
        "    shl.b64 %rd9, %rd5, 1; add.u64 %rd9, %rd1, %rd9;\n"
        "    st.global.u16 [%rd9], %h4;\n"
        "L_RL4B_DONE:\n    ret;\n}\n\n",
        f);

    /* 9. BF16 RMSNorm Backward (reads BF16 dy & in, writes BF16 dx + optional fused resid add p_radd -> dx += radd! + FP32 dw) */
    fputs(
        ".visible .entry lat_rmsnorm_bwd_bf16(\n"
        "    .param .u64 p_dx, .param .u64 p_dw, .param .u64 p_dy, .param .u64 p_in,\n"
        "    .param .u64 p_w, .param .u64 p_radd, .param .u32 p_cols\n"
        ") {\n"
        "    .shared .align 16 .b8 rbsm[64];\n"
        "    .reg .pred %p<4>;\n"
        "    .reg .b16  %h<12>;\n"
        "    .reg .b32  %r<14>;\n"
        "    .reg .f32  %f<22>;\n"
        "    .reg .u64  %rd<14>;\n"
        "    ld.param.u64 %rd0, [p_dx];\n"
        "    ld.param.u64 %rd1, [p_dw];\n"
        "    ld.param.u64 %rd2, [p_dy];\n"
        "    ld.param.u64 %rd3, [p_in];\n"
        "    ld.param.u64 %rd4, [p_w];\n"
        "    ld.param.u64 %rd5, [p_radd];\n"
        "    ld.param.u32 %r0,  [p_cols];\n"
        "    setp.ne.u64 %p3, %rd5, 0;\n"
        "    mov.u32 %r1, %ctaid.x; mov.u32 %r2, %tid.x;\n"
        "    shr.u32 %r3, %r0, 2;\n"
        "    mul.wide.u32 %rd6, %r1, %r0; shl.b64 %rd6, %rd6, 1;\n"
        "    add.u64 %rd7, %rd2, %rd6; add.u64 %rd8, %rd3, %rd6;\n"
        "    add.u64 %rd9, %rd0, %rd6; add.u64 %rd10, %rd5, %rd6;\n"
        "    mov.f32 %f0, 0f00000000; mov.f32 %f1, 0f00000000;\n" /* sq, dot */
        "    mov.u32 %r4, %r2;\n"
        "L_RNB_S1:\n"
        "    setp.ge.u32 %p0, %r4, %r3; @%p0 bra L_RNB_RED;\n"
        "    cvt.u64.u32 %rd11, %r4; shl.b64 %rd11, %rd11, 3;\n"
        "    add.u64 %rd12, %rd8, %rd11; ld.global.nc.v2.b32 {%r8, %r9}, [%rd12];\n"
        "    mov.b32 {%h0, %h1}, %r8; mov.b32 {%h2, %h3}, %r9;\n"
        "    cvt.f32.bf16 %f2, %h0; cvt.f32.bf16 %f3, %h1; cvt.f32.bf16 %f4, %h2; cvt.f32.bf16 %f5, %h3;\n"
        "    add.u64 %rd12, %rd7, %rd11; ld.global.nc.v2.b32 {%r8, %r9}, [%rd12];\n"
        "    mov.b32 {%h0, %h1}, %r8; mov.b32 {%h2, %h3}, %r9;\n"
        "    cvt.f32.bf16 %f6, %h0; cvt.f32.bf16 %f7, %h1; cvt.f32.bf16 %f8, %h2; cvt.f32.bf16 %f9, %h3;\n"
        "    shl.b64 %rd12, %rd11, 1; add.u64 %rd12, %rd4, %rd12; ld.global.nc.v4.f32 {%f10, %f11, %f12, %f13}, [%rd12];\n"
        "    fma.rn.f32 %f0, %f2, %f2, %f0; fma.rn.f32 %f0, %f3, %f3, %f0;\n"
        "    fma.rn.f32 %f0, %f4, %f4, %f0; fma.rn.f32 %f0, %f5, %f5, %f0;\n"
        "    mul.f32 %f6, %f6, %f10; fma.rn.f32 %f1, %f6, %f2, %f1;\n"
        "    mul.f32 %f7, %f7, %f11; fma.rn.f32 %f1, %f7, %f3, %f1;\n"
        "    mul.f32 %f8, %f8, %f12; fma.rn.f32 %f1, %f8, %f4, %f1;\n"
        "    mul.f32 %f9, %f9, %f13; fma.rn.f32 %f1, %f9, %f5, %f1;\n"
        "    add.u32 %r4, %r4, 256; bra L_RNB_S1;\n"
        "L_RNB_RED:\n"
        "    shfl.sync.bfly.b32 %f2, %f0, 16, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;\n"
        "    shfl.sync.bfly.b32 %f2, %f0, 8,  0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;\n"
        "    shfl.sync.bfly.b32 %f2, %f0, 4,  0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;\n"
        "    shfl.sync.bfly.b32 %f2, %f0, 2,  0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;\n"
        "    shfl.sync.bfly.b32 %f2, %f0, 1,  0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;\n"
        "    shfl.sync.bfly.b32 %f2, %f1, 16, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f2;\n"
        "    shfl.sync.bfly.b32 %f2, %f1, 8,  0x1f, 0xffffffff; add.f32 %f1, %f1, %f2;\n"
        "    shfl.sync.bfly.b32 %f2, %f1, 4,  0x1f, 0xffffffff; add.f32 %f1, %f1, %f2;\n"
        "    shfl.sync.bfly.b32 %f2, %f1, 2,  0x1f, 0xffffffff; add.f32 %f1, %f1, %f2;\n"
        "    shfl.sync.bfly.b32 %f2, %f1, 1,  0x1f, 0xffffffff; add.f32 %f1, %f1, %f2;\n"
        "    and.b32 %r5, %r2, 31; shr.u32 %r6, %r2, 5;\n"
        "    mov.u64 %rd13, rbsm;\n"
        "    setp.eq.u32 %p0, %r5, 0; @!%p0 bra L_RNB_B1;\n"
        "    shl.b32 %r7, %r6, 2; cvt.u64.u32 %rd12, %r7; add.u64 %rd12, %rd13, %rd12;\n"
        "    st.shared.f32 [%rd12], %f0; st.shared.f32 [%rd12+32], %f1;\n"
        "L_RNB_B1:\n"
        "    bar.sync 0;\n"
        "    ld.shared.f32 %f0, [%rd13+0];  ld.shared.f32 %f2, [%rd13+4];  add.f32 %f0, %f0, %f2;\n"
        "    ld.shared.f32 %f2, [%rd13+8];  ld.shared.f32 %f3, [%rd13+12]; add.f32 %f2, %f2, %f3; add.f32 %f0, %f0, %f2;\n"
        "    ld.shared.f32 %f2, [%rd13+16]; ld.shared.f32 %f3, [%rd13+20]; add.f32 %f2, %f2, %f3; add.f32 %f0, %f0, %f2;\n"
        "    ld.shared.f32 %f2, [%rd13+24]; ld.shared.f32 %f3, [%rd13+28]; add.f32 %f2, %f2, %f3; add.f32 %f0, %f0, %f2;\n"
        "    ld.shared.f32 %f1, [%rd13+32]; ld.shared.f32 %f2, [%rd13+36]; add.f32 %f1, %f1, %f2;\n"
        "    ld.shared.f32 %f2, [%rd13+40]; ld.shared.f32 %f3, [%rd13+44]; add.f32 %f2, %f2, %f3; add.f32 %f1, %f1, %f2;\n"
        "    ld.shared.f32 %f2, [%rd13+48]; ld.shared.f32 %f3, [%rd13+52]; add.f32 %f2, %f2, %f3; add.f32 %f1, %f1, %f2;\n"
        "    ld.shared.f32 %f2, [%rd13+56]; ld.shared.f32 %f3, [%rd13+60]; add.f32 %f2, %f2, %f3; add.f32 %f1, %f1, %f2;\n"
        "    cvt.rn.f32.u32 %f18, %r0; rcp.approx.ftz.f32 %f18, %f18;\n"
        "    fma.rn.f32 %f0, %f0, %f18, 0f358637BD; rsqrt.approx.ftz.f32 %f0, %f0;\n" /* inv */
        "    mul.f32 %f19, %f0, %f0; mul.f32 %f19, %f19, %f1; mul.f32 %f19, %f19, %f18;\n" /* coeff */
        "    mov.u32 %r4, %r2;\n"
        "L_RNB_WR:\n"
        "    setp.ge.u32 %p0, %r4, %r3; @%p0 bra L_RNB_DONE;\n"
        "    cvt.u64.u32 %rd11, %r4; shl.b64 %rd11, %rd11, 3;\n"
        "    add.u64 %rd12, %rd8, %rd11; ld.global.nc.v2.b32 {%r8, %r9}, [%rd12];\n"
        "    mov.b32 {%h0, %h1}, %r8; mov.b32 {%h2, %h3}, %r9;\n"
        "    cvt.f32.bf16 %f2, %h0; cvt.f32.bf16 %f3, %h1; cvt.f32.bf16 %f4, %h2; cvt.f32.bf16 %f5, %h3;\n"
        "    add.u64 %rd12, %rd7, %rd11; ld.global.nc.v2.b32 {%r8, %r9}, [%rd12];\n"
        "    mov.b32 {%h0, %h1}, %r8; mov.b32 {%h2, %h3}, %r9;\n"
        "    cvt.f32.bf16 %f6, %h0; cvt.f32.bf16 %f7, %h1; cvt.f32.bf16 %f8, %h2; cvt.f32.bf16 %f9, %h3;\n"
        "    shl.b64 %rd12, %rd11, 1; add.u64 %rd13, %rd4, %rd12; ld.global.nc.v4.f32 {%f10, %f11, %f12, %f13}, [%rd13];\n"
        "    add.u64 %rd13, %rd1, %rd12;\n"
        "    mul.f32 %f14, %f6, %f2; mul.f32 %f14, %f14, %f0; red.global.add.f32 [%rd13+0],  %f14;\n"
        "    mul.f32 %f15, %f7, %f3; mul.f32 %f15, %f15, %f0; red.global.add.f32 [%rd13+4],  %f15;\n"
        "    mul.f32 %f16, %f8, %f4; mul.f32 %f16, %f16, %f0; red.global.add.f32 [%rd13+8],  %f16;\n"
        "    mul.f32 %f17, %f9, %f5; mul.f32 %f17, %f17, %f0; red.global.add.f32 [%rd13+12], %f17;\n"
        "    mul.f32 %f6, %f6, %f10; mul.f32 %f2, %f2, %f19; sub.f32 %f6, %f6, %f2; mul.f32 %f6, %f6, %f0;\n"
        "    mul.f32 %f7, %f7, %f11; mul.f32 %f3, %f3, %f19; sub.f32 %f7, %f7, %f3; mul.f32 %f7, %f7, %f0;\n"
        "    mul.f32 %f8, %f8, %f12; mul.f32 %f4, %f4, %f19; sub.f32 %f8, %f8, %f4; mul.f32 %f8, %f8, %f0;\n"
        "    mul.f32 %f9, %f9, %f13; mul.f32 %f5, %f5, %f19; sub.f32 %f9, %f9, %f5; mul.f32 %f9, %f9, %f0;\n"
        "    @!%p3 bra L_RNB_ST;\n"
        "    add.u64 %rd12, %rd10, %rd11; ld.global.nc.v2.b32 {%r8, %r9}, [%rd12];\n"
        "    mov.b32 {%h0, %h1}, %r8; mov.b32 {%h2, %h3}, %r9;\n"
        "    cvt.f32.bf16 %f2, %h0; cvt.f32.bf16 %f3, %h1; cvt.f32.bf16 %f4, %h2; cvt.f32.bf16 %f5, %h3;\n"
        "    add.f32 %f6, %f6, %f2; add.f32 %f7, %f7, %f3; add.f32 %f8, %f8, %f4; add.f32 %f9, %f9, %f5;\n"
        "L_RNB_ST:\n"
        "    cvt.rn.bf16x2.f32 %r8, %f7, %f6; cvt.rn.bf16x2.f32 %r9, %f9, %f8;\n"
        "    add.u64 %rd12, %rd9, %rd11; st.global.v2.b32 [%rd12], {%r8, %r9};\n"
        "    add.u32 %r4, %r4, 256; bra L_RNB_WR;\n"
        "L_RNB_DONE:\n    ret;\n}\n\n"
        "/* 10. Fast BF16 Absmax Scale (optional fused ReLU^2 bwd if p_pre != 0): d_scale = max(|x|) / 448.0f */\n"
        ".visible .entry lat_absmax_scale_bf16(\n"
        "    .param .u64 p_scale, .param .u64 p_in, .param .u64 p_pre, .param .u32 p_n_vec4\n"
        ") {\n"
        "    .shared .align 16 .b8 asm[32];\n"
        "    .reg .pred %p<5>;\n"
        "    .reg .b16  %h<8>;\n"
        "    .reg .b32  %r<14>;\n"
        "    .reg .f32  %f<12>;\n"
        "    .reg .u64  %rd<8>;\n"
        "    ld.param.u64 %rd0, [p_scale];\n"
        "    ld.param.u64 %rd1, [p_in];\n"
        "    ld.param.u64 %rd2, [p_pre];\n"
        "    ld.param.u32 %r0,  [p_n_vec4];\n"
        "    setp.ne.u64 %p3, %rd2, 0;\n"
        "    mov.u32 %r1, %tid.x; mov.u32 %r2, %ctaid.x; mov.u32 %r3, %nctaid.x;\n"
        "    shl.b32 %r4, %r3, 8; mad.lo.u32 %r5, %r2, 256, %r1;\n"
        "    mov.f32 %f0, 0f00000000;\n"
        "L_AB16_LP:\n"
        "    setp.ge.u32 %p0, %r5, %r0; @%p0 bra L_AB16_RED;\n"
        "    cvt.u64.u32 %rd3, %r5; shl.b64 %rd3, %rd3, 3;\n"
        "    add.u64 %rd4, %rd1, %rd3; ld.global.nc.v2.b32 {%r6, %r7}, [%rd4];\n"
        "    mov.b32 {%h0, %h1}, %r6; mov.b32 {%h2, %h3}, %r7;\n"
        "    cvt.f32.bf16 %f1, %h0; cvt.f32.bf16 %f2, %h1; cvt.f32.bf16 %f3, %h2; cvt.f32.bf16 %f4, %h3;\n"
        "    @!%p3 bra L_AB16_NP;\n"
        "    add.u64 %rd5, %rd2, %rd3; ld.global.nc.v2.b32 {%r6, %r7}, [%rd5];\n"
        "    mov.b32 {%h4, %h5}, %r6; mov.b32 {%h6, %h7}, %r7;\n"
        "    cvt.f32.bf16 %f5, %h4; max.f32 %f5, %f5, 0f00000000; add.f32 %f5, %f5, %f5; mul.f32 %f1, %f1, %f5;\n"
        "    cvt.f32.bf16 %f6, %h5; max.f32 %f6, %f6, 0f00000000; add.f32 %f6, %f6, %f6; mul.f32 %f2, %f2, %f6;\n"
        "    cvt.f32.bf16 %f7, %h6; max.f32 %f7, %f7, 0f00000000; add.f32 %f7, %f7, %f7; mul.f32 %f3, %f3, %f7;\n"
        "    cvt.f32.bf16 %f8, %h7; max.f32 %f8, %f8, 0f00000000; add.f32 %f8, %f8, %f8; mul.f32 %f4, %f4, %f8;\n"
        "L_AB16_NP:\n"
        "    abs.f32 %f1, %f1; abs.f32 %f2, %f2; abs.f32 %f3, %f3; abs.f32 %f4, %f4;\n"
        "    max.f32 %f1, %f1, %f2; max.f32 %f3, %f3, %f4; max.f32 %f1, %f1, %f3; max.f32 %f0, %f0, %f1;\n"
        "    add.u32 %r5, %r5, %r4; bra L_AB16_LP;\n"
        "L_AB16_RED:\n"
        "    shfl.sync.bfly.b32 %f1, %f0, 16, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;\n"
        "    shfl.sync.bfly.b32 %f1, %f0, 8,  0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;\n"
        "    shfl.sync.bfly.b32 %f1, %f0, 4,  0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;\n"
        "    shfl.sync.bfly.b32 %f1, %f0, 2,  0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;\n"
        "    shfl.sync.bfly.b32 %f1, %f0, 1,  0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;\n"
        "    and.b32 %r8, %r1, 31; shr.u32 %r9, %r1, 5;\n"
        "    mov.u64 %rd6, asm;\n"
        "    setp.eq.u32 %p0, %r8, 0; @!%p0 bra L_AB16_B1;\n"
        "    shl.b32 %r10, %r9, 2; cvt.u64.u32 %rd7, %r10; add.u64 %rd7, %rd6, %rd7; st.shared.f32 [%rd7], %f0;\n"
        "L_AB16_B1:\n"
        "    bar.sync 0;\n"
        "    setp.eq.u32 %p0, %r1, 0; @!%p0 bra L_AB16_DONE;\n"
        "    ld.shared.f32 %f0, [%rd6+0];  ld.shared.f32 %f1, [%rd6+4];  max.f32 %f0, %f0, %f1;\n"
        "    ld.shared.f32 %f1, [%rd6+8];  ld.shared.f32 %f2, [%rd6+12]; max.f32 %f1, %f1, %f2; max.f32 %f0, %f0, %f1;\n"
        "    ld.shared.f32 %f1, [%rd6+16]; ld.shared.f32 %f2, [%rd6+20]; max.f32 %f1, %f1, %f2; max.f32 %f0, %f0, %f1;\n"
        "    ld.shared.f32 %f1, [%rd6+24]; ld.shared.f32 %f2, [%rd6+28]; max.f32 %f1, %f1, %f2; max.f32 %f0, %f0, %f1;\n"
        "    mul.f32 %f0, %f0, 0f3B124925;\n" /* / 448.0f */
        "    mov.b32 %r11, %f0;\n"
        "    setp.eq.u32 %p1, %r11, 0; @%p1 bra L_AB16_DONE;\n"
        "    ld.global.u32 %r12, [%rd0];\n"
        "L_AB16_CAS:\n"
        "    setp.ge.u32 %p2, %r12, %r11; @%p2 bra L_AB16_DONE;\n"
        "    atom.global.cas.b32 %r13, [%rd0], %r12, %r11;\n"
        "    setp.eq.u32 %p2, %r13, %r12; @%p2 bra L_AB16_DONE;\n"
        "    mov.u32 %r12, %r13; bra L_AB16_CAS;\n"
        "L_AB16_DONE:\n    ret;\n}\n",
        f);

    fclose(f);
    return true;
}

bool lat_emit_ptx_flash_attn(char **out_buf, size_t *out_len) {
    *out_buf = NULL;
    *out_len = 0;
    FILE *f = open_memstream(out_buf, out_len);
    if (!f) return false;

    /* Tensor Core FlashAttention-2 Forward (PTX 8.0 mma.sync.aligned.m16n8k16 + ldmatrix.x4[.trans])
     *   - BQ=64 query rows per CTA (4 warps = 128 threads, 16 query rows per warp)
     *   - BKV=32 key/value rows per tile, D <= 128 (padded SMEM stride = 136 bf16 = 272 B, 0 bank conflicts)
     *   - Stage 1: S[16,32] = Q[16,D] @ K[32,D]^T via mma.sync.m16n8k16 + ldmatrix.x4
     *   - Stage 2: Register-only online softmax (2 shuffles across 4-thread row groups, 0 SMEM)
     *              + cvt.rn.bf16x2.f32 direct packing into MMA operand A registers
     *   - Stage 3: O[16,D] += P[16,32] @ V[32,D] via mma.sync.m16n8k16 + ldmatrix.x4.trans
     *   - Supports arbitrary S, arbitrary D <= 128, causal mask (flags & 1), fp32 out (flags & 2). */
    fprintf(f,
        "// Generated by Lattice GPU Backend (zero-SDK PTX 8.0 Tensor Core FlashAttention-2)\n"
        ".version 8.0\n"
        ".target sm_80\n"
        ".address_size 64\n\n"
        ".visible .entry lat_flash_attn_bf16(\n"
        "    .param .u64 p_O,\n"
        "    .param .u64 p_Q,\n"
        "    .param .u64 p_K,\n"
        "    .param .u64 p_V,\n"
        "    .param .u32 p_S,\n"
        "    .param .u32 p_D,\n"
        "    .param .u32 p_flags,\n"
        "    .param .f32 p_scale\n"
        ")\n.maxntid 128, 1, 1\n{\n"
        "    .shared .align 16 .b8 s_Q[17408];\n" /* 64 * 272 B (136 bf16/row) */
        "    .shared .align 16 .b8 s_K[8704];\n"  /* 32 * 272 B */
        "    .shared .align 16 .b8 s_V[8704];\n"  /* 32 * 272 B */
        "    .reg .pred %%p<14>;\n"
        "    .reg .b16  %%h<4>;\n"
        "    .reg .b32  %%r<32>;\n"
        "    .reg .b32  %%a<8>;\n"
        "    .reg .b32  %%b<8>;\n"
        "    .reg .b64  %%rd<16>;\n"
        "    .reg .f32  %%s<16>;\n"   /* 1x4 m16n8 score tile */
        "    .reg .f32  %%o<64>;\n"   /* 1x16 m16n8 output tile (D <= 128) */
        "    .reg .f32  %%f<16>;\n\n"
        "    ld.param.u64 %%rd0, [p_O];\n"
        "    ld.param.u64 %%rd1, [p_Q];\n"
        "    ld.param.u64 %%rd2, [p_K];\n"
        "    ld.param.u64 %%rd3, [p_V];\n"
        "    ld.param.u32 %%r0,  [p_S];\n"
        "    ld.param.u32 %%r1,  [p_D];\n"
        "    ld.param.u32 %%r2,  [p_flags];\n"
        "    ld.param.f32 %%f0,  [p_scale];\n"
        "    and.b32 %%r3, %%r2, 1; setp.ne.u32 %%p8, %%r3, 0;\n" /* causal */
        "    and.b32 %%r3, %%r2, 2; setp.ne.u32 %%p9, %%r3, 0;\n" /* fp32_out */
        "    mov.u32 %%r3, %%tid.x;\n"       /* tid 0..127 */
        "    shr.u32 %%r4, %%r3, 5;\n"       /* warp 0..3 */
        "    and.b32 %%r5, %%r3, 31;\n"      /* lane 0..31 */
        "    shr.u32 %%r6, %%r5, 2;\n"       /* gid = lane >> 2 (0..7) */
        "    and.b32 %%r7, %%r5, 3;\n"       /* tid4 = lane & 3 (0..3) */
        "    shl.b32 %%r8, %%r7, 1;\n"       /* tid4 * 2 */
        "    mov.u32 %%r9, %%ctaid.x; shl.b32 %%r9, %%r9, 6;\n" /* q_block = ctaid.x * 64 */
        "    shl.b32 %%r10, %%r4, 4; add.u32 %%r10, %%r9, %%r10;\n" /* q_warp = q_block + warp*16 */
        "    mov.u32 %%r11, %%ctaid.y;\n"    /* bh */
        /* Head base element offset = bh * S * D */
        "    mul.wide.u32 %%rd4, %%r11, %%r0; cvt.u64.u32 %%rd5, %%r1; mul.lo.u64 %%rd4, %%rd4, %%rd5;\n"
        "    shl.b64 %%rd5, %%rd4, 1;\n"
        "    add.u64 %%rd1, %%rd1, %%rd5;\n" /* Q_bh */
        "    add.u64 %%rd2, %%rd2, %%rd5;\n" /* K_bh */
        "    add.u64 %%rd3, %%rd3, %%rd5;\n" /* V_bh */
        "    shl.b64 %%rd6, %%rd4, 2;\n"
        "    selp.u64 %%rd5, %%rd6, %%rd5, %%p9;\n"
        "    add.u64 %%rd0, %%rd0, %%rd5;\n" /* O_bh */
        "    mov.u64 %%rd7, s_Q; mov.u64 %%rd8, s_K; mov.u64 %%rd9, s_V;\n"
        "    and.b32 %%r24, %%r1, 7; setp.eq.u32 %%p10, %%r24, 0;\n" /* d_aligned8 */
        /* the vector loads of Q and cp.async of K/V also need 16-byte aligned addresses */
        "    or.b64 %%rd5, %%rd1, %%rd2; or.b64 %%rd5, %%rd5, %%rd3; and.b64 %%rd5, %%rd5, 15;\n"
        "    setp.eq.u64 %%p0, %%rd5, 0; and.pred %%p10, %%p10, %%p0;\n"
        "    mov.u32 %%r25, 0;\n"            /* zero reg */
        /* Cooperative load of s_Q[64][128] (bf16): 128 threads = 8 rows x 16 chunks of 8 bf16 -> 8 row iters */
        "    shr.u32 %%r12, %%r3, 4;\n"      /* l_row0 = tid >> 4 (0..7) */
        "    and.b32 %%r13, %%r3, 15; shl.b32 %%r13, %%r13, 3;\n" /* l_d = (tid & 15) * 8 (0..120) */
        "    mov.u32 %%r14, 0;\n"
        "L_FA_LDQ:\n"
        "    setp.ge.u32 %%p0, %%r14, 64; @%%p0 bra L_FA_LDQ_DN;\n"
        "    add.u32 %%r15, %%r14, %%r12;\n" /* local_r = iter + l_row0 */
        "    add.u32 %%r16, %%r9, %%r15;\n"  /* global_r = q_block + local_r */
        "    mul.lo.u32 %%r17, %%r15, 272; shl.b32 %%r18, %%r13, 1; add.u32 %%r17, %%r17, %%r18;\n"
        "    cvt.u64.u32 %%rd10, %%r17; add.u64 %%rd10, %%rd7, %%rd10;\n"
        "    add.u32 %%r18, %%r13, 8;\n"
        "    setp.lt.u32 %%p1, %%r16, %%r0; setp.le.u32 %%p2, %%r18, %%r1;\n"
        "    and.pred %%p3, %%p1, %%p2; and.pred %%p3, %%p3, %%p10;\n"
        "    @!%%p3 bra L_FA_LDQ_SL;\n"
        "    mul.wide.u32 %%rd11, %%r16, %%r1; cvt.u64.u32 %%rd12, %%r13; add.u64 %%rd11, %%rd11, %%rd12;\n"
        "    shl.b64 %%rd11, %%rd11, 1; add.u64 %%rd11, %%rd1, %%rd11;\n"
        "    ld.global.nc.v4.u32 {%%r26, %%r27, %%r28, %%r29}, [%%rd11];\n"
        "    st.shared.v4.u32 [%%rd10], {%%r26, %%r27, %%r28, %%r29};\n"
        "    bra L_FA_LDQ_NX;\n"
        "L_FA_LDQ_SL:\n"
        "    setp.lt.u32 %%p4, %%r13, %%r1; and.pred %%p4, %%p4, %%p1;\n"
        "    @%%p4 bra L_FA_LDQ_EL;\n"
        "    st.shared.v4.u32 [%%rd10], {%%r25, %%r25, %%r25, %%r25};\n"
        "    bra L_FA_LDQ_NX;\n"
        "L_FA_LDQ_EL:\n"
        "    mov.u32 %%r19, 0;\n"
        "L_FA_LDQ_ELOOP:\n"
        "    setp.ge.u32 %%p4, %%r19, 8; @%%p4 bra L_FA_LDQ_NX;\n"
        "    add.u32 %%r20, %%r13, %%r19; setp.lt.u32 %%p5, %%r20, %%r1;\n"
        "    mov.b16 %%h0, 0;\n"
        "    @!%%p5 bra L_FA_LDQ_EZ;\n"
        "    mul.wide.u32 %%rd11, %%r16, %%r1; cvt.u64.u32 %%rd12, %%r20; add.u64 %%rd11, %%rd11, %%rd12;\n"
        "    shl.b64 %%rd11, %%rd11, 1; add.u64 %%rd11, %%rd1, %%rd11;\n"
        "    ld.global.nc.b16 %%h0, [%%rd11];\n"
        "L_FA_LDQ_EZ:\n"
        "    cvt.u64.u32 %%rd12, %%r19; shl.b64 %%rd12, %%rd12, 1; add.u64 %%rd12, %%rd10, %%rd12;\n"
        "    st.shared.b16 [%%rd12], %%h0;\n"
        "    add.u32 %%r19, %%r19, 1; bra L_FA_LDQ_ELOOP;\n"
        "L_FA_LDQ_NX:\n"
        "    add.u32 %%r14, %%r14, 8; bra L_FA_LDQ;\n"
        "L_FA_LDQ_DN:\n"
        /* Precompute ldmatrix base offsets for Q, K, and V */
        /* Q ldmatrix.x4: row = warp*16 + (lane & 15), col = ((lane >> 4) & 1) * 8 bf16 */
        "    shl.b32 %%r17, %%r4, 4; and.b32 %%r18, %%r5, 15; add.u32 %%r17, %%r17, %%r18;\n"
        "    mul.lo.u32 %%r21, %%r17, 272; shr.u32 %%r18, %%r5, 4; shl.b32 %%r18, %%r18, 4;\n"
        "    add.u32 %%r21, %%r21, %%r18;\n" /* ldQ_off */
        /* K ldmatrix.x4: row = (lane & 7) | ((lane >> 1) & 8), col = ((lane >> 3) & 1) * 8 bf16 */
        "    and.b32 %%r17, %%r5, 7; shr.u32 %%r18, %%r5, 1; and.b32 %%r18, %%r18, 8; or.b32 %%r17, %%r17, %%r18;\n"
        "    mul.lo.u32 %%r22, %%r17, 272; shr.u32 %%r18, %%r5, 3; and.b32 %%r18, %%r18, 1; shl.b32 %%r18, %%r18, 4;\n"
        "    add.u32 %%r22, %%r22, %%r18;\n" /* ldK_off */
        /* V ldmatrix.x4.trans: row = lane & 15, col = ((lane >> 4) & 1) * 8 bf16 */
        "    and.b32 %%r17, %%r5, 15; mul.lo.u32 %%r23, %%r17, 272;\n"
        "    shr.u32 %%r18, %%r5, 4; shl.b32 %%r18, %%r18, 4;\n"
        "    add.u32 %%r23, %%r23, %%r18;\n" /* ldV_off */
        /* Init online softmax state for row0 (gid) and row1 (gid+8) */
        "    mov.f32 %%f1, 0fFF7FFFFF;\n" /* m0 */
        "    mov.f32 %%f2, 0fFF7FFFFF;\n" /* m1 */
        "    mov.f32 %%f3, 0f00000000;\n" /* l0 */
        "    mov.f32 %%f4, 0f00000000;\n" /* l1 */
    );
    for (int i = 0; i < 64; i++) fprintf(f, "    mov.f32 %%o%d, 0f00000000;\n", i);

    fprintf(f,
        /* kv_limit = causal ? min(S, q_block + 64) : S */
        "    add.u32 %%r30, %%r9, 64; min.u32 %%r30, %%r30, %%r0;\n"
        "    selp.u32 %%r30, %%r30, %%r0, %%p8;\n"
        "    mov.u32 %%r31, 0;\n" /* kv_base = 0 */
        "L_FA_KVLOOP:\n"
        "    setp.ge.u32 %%p0, %%r31, %%r30; @%%p0 bra L_FA_EPI;\n"
        /* Cooperative load of s_K[32][128] and s_V[32][128] (4 iters of 8 rows) */
        "    mov.u32 %%r14, 0;\n"
        "L_FA_LDKV:\n"
        "    setp.ge.u32 %%p0, %%r14, 32; @%%p0 bra L_FA_LDKV_DN;\n"
        "    add.u32 %%r15, %%r14, %%r12;\n" /* local_r 0..31 */
        "    add.u32 %%r16, %%r31, %%r15;\n" /* global_r = kv_base + local_r */
        "    mul.lo.u32 %%r17, %%r15, 272; shl.b32 %%r18, %%r13, 1; add.u32 %%r17, %%r17, %%r18;\n"
        "    cvt.u64.u32 %%rd10, %%r17;\n"
        "    add.u64 %%rd13, %%rd8, %%rd10; add.u64 %%rd14, %%rd9, %%rd10;\n"
        "    add.u32 %%r18, %%r13, 8;\n"
        "    setp.lt.u32 %%p1, %%r16, %%r0; setp.le.u32 %%p2, %%r18, %%r1;\n"
        "    and.pred %%p3, %%p1, %%p2; and.pred %%p3, %%p3, %%p10;\n"
        "    @!%%p3 bra L_FA_LDKV_SL;\n"
        "    mul.wide.u32 %%rd11, %%r16, %%r1; cvt.u64.u32 %%rd12, %%r13; add.u64 %%rd11, %%rd11, %%rd12;\n"
        "    shl.b64 %%rd11, %%rd11, 1;\n"
        "    add.u64 %%rd15, %%rd2, %%rd11; cp.async.cg.shared.global [%%rd13], [%%rd15], 16;\n"
        "    add.u64 %%rd15, %%rd3, %%rd11; cp.async.cg.shared.global [%%rd14], [%%rd15], 16;\n"
        "    bra L_FA_LDKV_NX;\n"
        "L_FA_LDKV_SL:\n"
        "    setp.lt.u32 %%p4, %%r13, %%r1; and.pred %%p4, %%p4, %%p1;\n"
        "    @%%p4 bra L_FA_LDKV_EL;\n"
        "    st.shared.v4.u32 [%%rd13], {%%r25, %%r25, %%r25, %%r25};\n"
        "    st.shared.v4.u32 [%%rd14], {%%r25, %%r25, %%r25, %%r25};\n"
        "    bra L_FA_LDKV_NX;\n"
        "L_FA_LDKV_EL:\n"
        "    mov.u32 %%r19, 0;\n"
        "L_FA_LDKV_ELOOP:\n"
        "    setp.ge.u32 %%p4, %%r19, 8; @%%p4 bra L_FA_LDKV_NX;\n"
        "    add.u32 %%r20, %%r13, %%r19; setp.lt.u32 %%p5, %%r20, %%r1;\n"
        "    mov.b16 %%h0, 0; mov.b16 %%h1, 0;\n"
        "    @!%%p5 bra L_FA_LDKV_EZ;\n"
        "    mul.wide.u32 %%rd11, %%r16, %%r1; cvt.u64.u32 %%rd12, %%r20; add.u64 %%rd11, %%rd11, %%rd12;\n"
        "    shl.b64 %%rd11, %%rd11, 1;\n"
        "    add.u64 %%rd15, %%rd2, %%rd11; ld.global.nc.b16 %%h0, [%%rd15];\n"
        "    add.u64 %%rd15, %%rd3, %%rd11; ld.global.nc.b16 %%h1, [%%rd15];\n"
        "L_FA_LDKV_EZ:\n"
        "    cvt.u64.u32 %%rd12, %%r19; shl.b64 %%rd12, %%rd12, 1;\n"
        "    add.u64 %%rd15, %%rd13, %%rd12; st.shared.b16 [%%rd15], %%h0;\n"
        "    add.u64 %%rd15, %%rd14, %%rd12; st.shared.b16 [%%rd15], %%h1;\n"
        "    add.u32 %%r19, %%r19, 1; bra L_FA_LDKV_ELOOP;\n"
        "L_FA_LDKV_NX:\n"
        "    add.u32 %%r14, %%r14, 8; bra L_FA_LDKV;\n"
        "L_FA_LDKV_DN:\n"
        "    cp.async.commit_group;\n"
        "    cp.async.wait_group 0;\n"
        "    bar.sync 0;\n"
    );

    /* Stage 1: S[16,32] = Q[16,D] @ K[32,D]^T via mma.sync.m16n8k16 */
    for (int i = 0; i < 16; i++) fprintf(f, "    mov.f32 %%s%d, 0f00000000;\n", i);
    fprintf(f,
        "    cvt.u64.u32 %%rd10, %%r21; add.u64 %%rd10, %%rd7, %%rd10;\n"
        "    cvt.u64.u32 %%rd11, %%r22; add.u64 %%rd11, %%rd8, %%rd11;\n"
        "    mov.u32 %%r14, 0;\n"
        "L_FA_QK:\n"
        "    setp.ge.u32 %%p0, %%r14, %%r1; @%%p0 bra L_FA_QK_DN;\n"
        "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%a0, %%a1, %%a2, %%a3}, [%%rd10];\n"
        "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%b0, %%b1, %%b2, %%b3}, [%%rd11];\n"
        "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%b4, %%b5, %%b6, %%b7}, [%%rd11 + 4352];\n" /* +16*272 */
        "    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%%s0,  %%s1,  %%s2,  %%s3},  {%%a0, %%a1, %%a2, %%a3}, {%%b0, %%b1}, {%%s0,  %%s1,  %%s2,  %%s3};\n"
        "    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%%s4,  %%s5,  %%s6,  %%s7},  {%%a0, %%a1, %%a2, %%a3}, {%%b2, %%b3}, {%%s4,  %%s5,  %%s6,  %%s7};\n"
        "    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%%s8,  %%s9,  %%s10, %%s11}, {%%a0, %%a1, %%a2, %%a3}, {%%b4, %%b5}, {%%s8,  %%s9,  %%s10, %%s11};\n"
        "    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%%s12, %%s13, %%s14, %%s15}, {%%a0, %%a1, %%a2, %%a3}, {%%b6, %%b7}, {%%s12, %%s13, %%s14, %%s15};\n"
        "    add.u64 %%rd10, %%rd10, 32; add.u64 %%rd11, %%rd11, 32;\n"
        "    add.u32 %%r14, %%r14, 16; bra L_FA_QK;\n"
        "L_FA_QK_DN:\n"
        /* Scale and apply bounds + causal mask to all 16 scores */
        "    add.u32 %%r15, %%r10, %%r6;\n"  /* q_row0 = q_warp + gid */
        "    add.u32 %%r16, %%r15, 8;\n"     /* q_row1 = q_row0 + 8 */
    );
    for (int tn = 0; tn < 4; tn++) {
        int s = tn * 4;
        fprintf(f,
            "    mul.f32 %%s%d, %%s%d, %%f0; mul.f32 %%s%d, %%s%d, %%f0;\n"
            "    mul.f32 %%s%d, %%s%d, %%f0; mul.f32 %%s%d, %%s%d, %%f0;\n"
            "    add.u32 %%r17, %%r31, %%r8; add.u32 %%r17, %%r17, %d;\n" /* kv0 */
            "    add.u32 %%r18, %%r17, 1;\n"                              /* kv1 */
            "    setp.lt.u32 %%p1, %%r17, %%r0; setp.lt.u32 %%p2, %%r18, %%r0;\n"
            "    mov.pred %%p3, %%p1; mov.pred %%p4, %%p2;\n"
            "    setp.le.u32 %%p5, %%r17, %%r15; @%%p8 and.pred %%p1, %%p1, %%p5;\n"
            "    setp.le.u32 %%p5, %%r18, %%r15; @%%p8 and.pred %%p2, %%p2, %%p5;\n"
            "    setp.le.u32 %%p5, %%r17, %%r16; @%%p8 and.pred %%p3, %%p3, %%p5;\n"
            "    setp.le.u32 %%p5, %%r18, %%r16; @%%p8 and.pred %%p4, %%p4, %%p5;\n"
            "    selp.f32 %%s%d, %%s%d, 0fFF7FFFFF, %%p1;\n"
            "    selp.f32 %%s%d, %%s%d, 0fFF7FFFFF, %%p2;\n"
            "    selp.f32 %%s%d, %%s%d, 0fFF7FFFFF, %%p3;\n"
            "    selp.f32 %%s%d, %%s%d, 0fFF7FFFFF, %%p4;\n",
            s, s, s+1, s+1, s+2, s+2, s+3, s+3,
            tn * 8,
            s, s, s+1, s+1, s+2, s+2, s+3, s+3
        );
    }

    /* Stage 2: Register-only Online Softmax for row0 (even pair) and row1 (odd pair) */
    fprintf(f,
        /* Row 0 local max -> 4-thread butterfly max -> m0_new (%f5) */
        "    max.f32 %%f5, %%s0,  %%s1;  max.f32 %%f6, %%s4,  %%s5;  max.f32 %%f5, %%f5, %%f6;\n"
        "    max.f32 %%f6, %%s8,  %%s9;  max.f32 %%f7, %%s12, %%s13; max.f32 %%f6, %%f6, %%f7;\n"
        "    max.f32 %%f5, %%f5,  %%f6;\n"
        "    shfl.sync.bfly.b32 %%f6, %%f5, 2, 31, 0xffffffff; max.f32 %%f5, %%f5, %%f6;\n"
        "    shfl.sync.bfly.b32 %%f6, %%f5, 1, 31, 0xffffffff; max.f32 %%f5, %%f5, %%f6;\n"
        "    max.f32 %%f5, %%f1, %%f5;\n" /* m0_new */
        /* Row 1 local max -> 4-thread butterfly max -> m1_new (%f6) */
        "    max.f32 %%f6, %%s2,  %%s3;  max.f32 %%f7, %%s6,  %%s7;  max.f32 %%f6, %%f6, %%f7;\n"
        "    max.f32 %%f7, %%s10, %%s11; max.f32 %%f8, %%s14, %%s15; max.f32 %%f7, %%f7, %%f8;\n"
        "    max.f32 %%f6, %%f6,  %%f7;\n"
        "    shfl.sync.bfly.b32 %%f7, %%f6, 2, 31, 0xffffffff; max.f32 %%f6, %%f6, %%f7;\n"
        "    shfl.sync.bfly.b32 %%f7, %%f6, 1, 31, 0xffffffff; max.f32 %%f6, %%f6, %%f7;\n"
        "    max.f32 %%f6, %%f2, %%f6;\n" /* m1_new */
        /* Guard all-masked rows (m_new == -FLT_MAX) */
        "    setp.gt.f32 %%p1, %%f5, 0fFEFFFFFF;\n" /* row0 has valid entry */
        "    setp.gt.f32 %%p2, %%f6, 0fFEFFFFFF;\n" /* row1 has valid entry */
    );
    /* Compute p = ex2((s - m_new) * LOG2E) for all 16 scores */
    const int r0_idx[8] = {0, 1, 4, 5, 8, 9, 12, 13};
    const int r1_idx[8] = {2, 3, 6, 7, 10, 11, 14, 15};
    for (int i = 0; i < 8; i++) {
        fprintf(f,
            "    setp.gt.f32 %%p3, %%s%d, 0fFEFFFFFF;\n"
            "    sub.f32 %%s%d, %%s%d, %%f5; mul.f32 %%s%d, %%s%d, 0f3FB8AA3B; ex2.approx.f32 %%s%d, %%s%d;\n"
            "    selp.f32 %%s%d, %%s%d, 0f00000000, %%p3;\n",
            r0_idx[i], r0_idx[i], r0_idx[i], r0_idx[i], r0_idx[i], r0_idx[i], r0_idx[i], r0_idx[i], r0_idx[i]
        );
    }
    for (int i = 0; i < 8; i++) {
        fprintf(f,
            "    setp.gt.f32 %%p3, %%s%d, 0fFEFFFFFF;\n"
            "    sub.f32 %%s%d, %%s%d, %%f6; mul.f32 %%s%d, %%s%d, 0f3FB8AA3B; ex2.approx.f32 %%s%d, %%s%d;\n"
            "    selp.f32 %%s%d, %%s%d, 0f00000000, %%p3;\n",
            r1_idx[i], r1_idx[i], r1_idx[i], r1_idx[i], r1_idx[i], r1_idx[i], r1_idx[i], r1_idx[i], r1_idx[i]
        );
    }
    fprintf(f,
        /* Row 0 and Row 1 tile sums -> 4-thread butterfly sum */
        "    add.f32 %%f7, %%s0,  %%s1;  add.f32 %%f8, %%s4,  %%s5;  add.f32 %%f7, %%f7, %%f8;\n"
        "    add.f32 %%f8, %%s8,  %%s9;  add.f32 %%f9, %%s12, %%s13; add.f32 %%f8, %%f8, %%f9;\n"
        "    add.f32 %%f7, %%f7,  %%f8;\n"
        "    shfl.sync.bfly.b32 %%f8, %%f7, 2, 31, 0xffffffff; add.f32 %%f7, %%f7, %%f8;\n"
        "    shfl.sync.bfly.b32 %%f8, %%f7, 1, 31, 0xffffffff; add.f32 %%f7, %%f7, %%f8;\n"
        "    add.f32 %%f8, %%s2,  %%s3;  add.f32 %%f9, %%s6,  %%s7;  add.f32 %%f8, %%f8, %%f9;\n"
        "    add.f32 %%f9, %%s10, %%s11; add.f32 %%f10,%%s14, %%s15; add.f32 %%f9, %%f9, %%f10;\n"
        "    add.f32 %%f8, %%f8,  %%f9;\n"
        "    shfl.sync.bfly.b32 %%f9, %%f8, 2, 31, 0xffffffff; add.f32 %%f8, %%f8, %%f9;\n"
        "    shfl.sync.bfly.b32 %%f9, %%f8, 1, 31, 0xffffffff; add.f32 %%f8, %%f8, %%f9;\n"
        /* alpha0 (%f9), alpha1 (%f10) */
        "    setp.gt.f32 %%p3, %%f3, 0f00000000; and.pred %%p3, %%p3, %%p1;\n"
        "    sub.f32 %%f9, %%f1, %%f5; mul.f32 %%f9, %%f9, 0f3FB8AA3B; ex2.approx.f32 %%f9, %%f9;\n"
        "    selp.f32 %%f9, %%f9, 0f00000000, %%p3;\n"
        "    setp.gt.f32 %%p4, %%f4, 0f00000000; and.pred %%p4, %%p4, %%p2;\n"
        "    sub.f32 %%f10, %%f2, %%f6; mul.f32 %%f10, %%f10, 0f3FB8AA3B; ex2.approx.f32 %%f10, %%f10;\n"
        "    selp.f32 %%f10, %%f10, 0f00000000, %%p4;\n"
        "    fma.rn.f32 %%f3, %%f3, %%f9,  %%f7; mov.f32 %%f1, %%f5;\n"
        "    fma.rn.f32 %%f4, %%f4, %%f10, %%f8; mov.f32 %%f2, %%f6;\n"
    );
    /* Rescale O accumulators */
    for (int tn = 0; tn < 16; tn++) {
        int o = tn * 4;
        fprintf(f,
            "    mul.f32 %%o%d, %%o%d, %%f9;  mul.f32 %%o%d, %%o%d, %%f9;\n"
            "    mul.f32 %%o%d, %%o%d, %%f10; mul.f32 %%o%d, %%o%d, %%f10;\n",
            o, o, o+1, o+1, o+2, o+2, o+3, o+3
        );
    }

    /* Pack P[16,32] f32 directly into BF16x2 MMA operand A registers {a0..a3} (kv=0..15) and {a4..a7} (kv=16..31) */
    fprintf(f,
        "    cvt.rn.bf16x2.f32 %%a0, %%s1,  %%s0;\n"
        "    cvt.rn.bf16x2.f32 %%a1, %%s3,  %%s2;\n"
        "    cvt.rn.bf16x2.f32 %%a2, %%s5,  %%s4;\n"
        "    cvt.rn.bf16x2.f32 %%a3, %%s7,  %%s6;\n"
        "    cvt.rn.bf16x2.f32 %%a4, %%s9,  %%s8;\n"
        "    cvt.rn.bf16x2.f32 %%a5, %%s11, %%s10;\n"
        "    cvt.rn.bf16x2.f32 %%a6, %%s13, %%s12;\n"
        "    cvt.rn.bf16x2.f32 %%a7, %%s15, %%s14;\n"
        /* Stage 3: O[16,D] += P[16,32] @ V[32,D] via ldmatrix.x4.trans + mma.sync.m16n8k16 */
        "    cvt.u64.u32 %%rd12, %%r23; add.u64 %%rd12, %%rd9, %%rd12;\n"
    );
    for (int tp = 0; tp < 8; tp++) {
        int o0 = (tp * 2) * 4;
        int o1 = (tp * 2 + 1) * 4;
        int col_off = tp * 32; /* 16 bf16 = 32 B */
        fprintf(f,
            "    setp.le.u32 %%p0, %%r1, %d; @%%p0 bra L_FA_PV_DN;\n"
            "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%%b0, %%b1, %%b2, %%b3}, [%%rd12 + %d];\n"
            "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%%b4, %%b5, %%b6, %%b7}, [%%rd12 + %d];\n"
            "    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%%o%d, %%o%d, %%o%d, %%o%d}, {%%a0, %%a1, %%a2, %%a3}, {%%b0, %%b1}, {%%o%d, %%o%d, %%o%d, %%o%d};\n"
            "    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%%o%d, %%o%d, %%o%d, %%o%d}, {%%a0, %%a1, %%a2, %%a3}, {%%b2, %%b3}, {%%o%d, %%o%d, %%o%d, %%o%d};\n"
            "    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%%o%d, %%o%d, %%o%d, %%o%d}, {%%a4, %%a5, %%a6, %%a7}, {%%b4, %%b5}, {%%o%d, %%o%d, %%o%d, %%o%d};\n"
            "    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%%o%d, %%o%d, %%o%d, %%o%d}, {%%a4, %%a5, %%a6, %%a7}, {%%b6, %%b7}, {%%o%d, %%o%d, %%o%d, %%o%d};\n",
            tp * 16, col_off, col_off + 4352,
            o0, o0+1, o0+2, o0+3, o0, o0+1, o0+2, o0+3,
            o1, o1+1, o1+2, o1+3, o1, o1+1, o1+2, o1+3,
            o0, o0+1, o0+2, o0+3, o0, o0+1, o0+2, o0+3,
            o1, o1+1, o1+2, o1+3, o1, o1+1, o1+2, o1+3
        );
    }

    fprintf(f,
        "L_FA_PV_DN:\n"
        "    bar.sync 0;\n"
        "    add.u32 %%r31, %%r31, 32; bra L_FA_KVLOOP;\n\n"
        "L_FA_EPI:\n"
        "    setp.gt.f32 %%p1, %%f3, 0f00000000; rcp.approx.f32 %%f9,  %%f3; selp.f32 %%f9,  %%f9,  0f00000000, %%p1;\n"
        "    setp.gt.f32 %%p2, %%f4, 0f00000000; rcp.approx.f32 %%f10, %%f4; selp.f32 %%f10, %%f10, 0f00000000, %%p2;\n"
        "    add.u32 %%r15, %%r10, %%r6;\n" /* q_row0 */
        "    add.u32 %%r16, %%r15, 8;\n"    /* q_row1 */
        "    setp.lt.u32 %%p1, %%r15, %%r0; setp.lt.u32 %%p2, %%r16, %%r0;\n"
    );
    for (int tn = 0; tn < 16; tn++) {
        int o = tn * 4;
        fprintf(f,
            "    setp.le.u32 %%p0, %%r1, %d; @%%p0 bra L_FA_RET;\n"
            "    mul.f32 %%o%d, %%o%d, %%f9;  mul.f32 %%o%d, %%o%d, %%f9;\n"
            "    mul.f32 %%o%d, %%o%d, %%f10; mul.f32 %%o%d, %%o%d, %%f10;\n"
            "    add.u32 %%r17, %%r8, %d; add.u32 %%r18, %%r17, 1;\n"
            "    setp.lt.u32 %%p3, %%r17, %%r1; setp.lt.u32 %%p4, %%r18, %%r1;\n"
            "    @%%p9 bra L_FA_EF_%d;\n"
            "    cvt.rn.bf16.f32 %%h0, %%o%d; cvt.rn.bf16.f32 %%h1, %%o%d;\n"
            "    cvt.rn.bf16.f32 %%h2, %%o%d; cvt.rn.bf16.f32 %%h3, %%o%d;\n"
            "    mul.wide.u32 %%rd10, %%r15, %%r1; cvt.u64.u32 %%rd11, %%r17; add.u64 %%rd10, %%rd10, %%rd11;\n"
            "    shl.b64 %%rd10, %%rd10, 1; add.u64 %%rd10, %%rd0, %%rd10;\n"
            "    and.pred %%p5, %%p1, %%p3; @%%p5 st.global.b16 [%%rd10], %%h0;\n"
            "    and.pred %%p5, %%p1, %%p4; @%%p5 st.global.b16 [%%rd10 + 2], %%h1;\n"
            "    mul.wide.u32 %%rd10, %%r16, %%r1; add.u64 %%rd10, %%rd10, %%rd11;\n"
            "    shl.b64 %%rd10, %%rd10, 1; add.u64 %%rd10, %%rd0, %%rd10;\n"
            "    and.pred %%p5, %%p2, %%p3; @%%p5 st.global.b16 [%%rd10], %%h2;\n"
            "    and.pred %%p5, %%p2, %%p4; @%%p5 st.global.b16 [%%rd10 + 2], %%h3;\n"
            "    bra L_FA_ED_%d;\n"
            "L_FA_EF_%d:\n"
            "    mul.wide.u32 %%rd10, %%r15, %%r1; cvt.u64.u32 %%rd11, %%r17; add.u64 %%rd10, %%rd10, %%rd11;\n"
            "    shl.b64 %%rd10, %%rd10, 2; add.u64 %%rd10, %%rd0, %%rd10;\n"
            "    and.pred %%p5, %%p1, %%p3; @%%p5 st.global.f32 [%%rd10], %%o%d;\n"
            "    and.pred %%p5, %%p1, %%p4; @%%p5 st.global.f32 [%%rd10 + 4], %%o%d;\n"
            "    mul.wide.u32 %%rd10, %%r16, %%r1; add.u64 %%rd10, %%rd10, %%rd11;\n"
            "    shl.b64 %%rd10, %%rd10, 2; add.u64 %%rd10, %%rd0, %%rd10;\n"
            "    and.pred %%p5, %%p2, %%p3; @%%p5 st.global.f32 [%%rd10], %%o%d;\n"
            "    and.pred %%p5, %%p2, %%p4; @%%p5 st.global.f32 [%%rd10 + 4], %%o%d;\n"
            "L_FA_ED_%d:\n",
            tn * 8,
            o, o, o+1, o+1, o+2, o+2, o+3, o+3,
            tn * 8, tn,
            o, o+1, o+2, o+3,
            tn, tn,
            o, o+1, o+2, o+3, tn
        );
    }
    fprintf(f, "L_FA_RET: ret;\n}\n");
    fclose(f);
    return true;
}


bool lat_emit_ptx_linear_ce(char **out_buf, size_t *out_len) {
    *out_buf = NULL;
    *out_len = 0;
    FILE *f = open_memstream(out_buf, out_len);
    if (!f) return false;

    /* Fused Cross-Entropy Forward + In-Place Backward:
     *   1 block (256 threads = 8 warps) per row r in 0..rows-1.
     *   Accumulates (logsumexp(logits[r]) - logits[r, target[r]]) * scale into dLoss[0] via atom.global.add.f32.
     *   Overwrites logits[r, j] with (softmax(logits[r, j]) - (j == target[r] ? 1 : 0)) * scale.
     *   If target[r] < 0 or target[r] >= vocab, skips loss and writes 0.0f gradient.
     *   scale is p_scale, or *p_scale_ptr when that is not null (from lat_ce_mean_scale). */
    fprintf(f,
        "// Generated by Lattice GPU Backend (zero-SDK PTX 7.0 Fused Cross-Entropy Fwd+Bwd)\n"
        ".version 7.0\n"
        ".target sm_75\n"
        ".address_size 64\n\n"
        /* Mean-reduction scale: *p_out = 1 / (number of rows whose target is in [0, vocab)), or 0 when
         * every row is ignored. One block of 256 threads; the row index is 64-bit so it cannot wrap. */
        ".visible .entry lat_ce_mean_scale(\n"
        "    .param .u64 p_out,\n"
        "    .param .u64 p_targets,\n"
        "    .param .u32 p_rows,\n"
        "    .param .u32 p_vocab\n"
        ")\n.reqntid 256, 1, 1\n{\n"
        "    .shared .align 4 .u32 s_cnt[8];\n"
        "    .reg .pred %%p<4>;\n"
        "    .reg .b32  %%r<10>;\n"
        "    .reg .b64  %%rd<6>;\n"
        "    .reg .f32  %%f<2>;\n\n"
        "    ld.param.u64 %%rd0, [p_out]; ld.param.u64 %%rd1, [p_targets];\n"
        "    ld.param.u32 %%r0, [p_rows]; ld.param.u32 %%r1, [p_vocab];\n"
        "    mov.u32 %%r2, %%tid.x; mov.u32 %%r3, 0;\n"
        "    cvt.u64.u32 %%rd2, %%r2; cvt.u64.u32 %%rd3, %%r0;\n"
        "L_CEM_LOOP:\n"
        "    setp.ge.u64 %%p0, %%rd2, %%rd3; @%%p0 bra L_CEM_RED;\n"
        "    shl.b64 %%rd4, %%rd2, 2; add.u64 %%rd4, %%rd1, %%rd4; ld.global.nc.u32 %%r4, [%%rd4];\n"
        "    setp.lt.u32 %%p1, %%r4, %%r1; selp.u32 %%r5, 1, 0, %%p1; add.u32 %%r3, %%r3, %%r5;\n" /* unsigned: negative targets fail */
        "    add.u64 %%rd2, %%rd2, 256; bra L_CEM_LOOP;\n"
        "L_CEM_RED:\n"
        "    shfl.sync.bfly.b32 %%r6, %%r3, 16, 31, 0xffffffff; add.u32 %%r3, %%r3, %%r6;\n"
        "    shfl.sync.bfly.b32 %%r6, %%r3, 8,  31, 0xffffffff; add.u32 %%r3, %%r3, %%r6;\n"
        "    shfl.sync.bfly.b32 %%r6, %%r3, 4,  31, 0xffffffff; add.u32 %%r3, %%r3, %%r6;\n"
        "    shfl.sync.bfly.b32 %%r6, %%r3, 2,  31, 0xffffffff; add.u32 %%r3, %%r3, %%r6;\n"
        "    shfl.sync.bfly.b32 %%r6, %%r3, 1,  31, 0xffffffff; add.u32 %%r3, %%r3, %%r6;\n"
        "    and.b32 %%r7, %%r2, 31; shr.u32 %%r8, %%r2, 5;\n"
        "    mov.u64 %%rd5, s_cnt; mul.wide.u32 %%rd4, %%r8, 4; add.u64 %%rd4, %%rd5, %%rd4;\n"
        "    setp.eq.u32 %%p1, %%r7, 0; @%%p1 st.shared.u32 [%%rd4], %%r3;\n"
        "    bar.sync 0;\n"
        "    setp.ne.u32 %%p2, %%r2, 0; @%%p2 bra L_CEM_RET;\n"
        "    mov.u32 %%r3, 0; mov.u32 %%r8, 0;\n"
        "L_CEM_SUM:\n"
        "    mul.wide.u32 %%rd4, %%r8, 4; add.u64 %%rd4, %%rd5, %%rd4; ld.shared.u32 %%r9, [%%rd4]; add.u32 %%r3, %%r3, %%r9;\n"
        "    add.u32 %%r8, %%r8, 1; setp.lt.u32 %%p3, %%r8, 8; @%%p3 bra L_CEM_SUM;\n"
        "    mov.f32 %%f1, 0f00000000;\n"
        "    setp.ne.u32 %%p3, %%r3, 0; cvt.rn.f32.u32 %%f0, %%r3; @%%p3 rcp.rn.f32 %%f1, %%f0;\n"
        "    st.global.f32 [%%rd0], %%f1;\n"
        "L_CEM_RET: ret;\n}\n\n"
        ".visible .entry lat_linear_ce_f32(\n"
        "    .param .u64 p_loss,\n"
        "    .param .u64 p_logits,\n"
        "    .param .u64 p_targets,\n"
        "    .param .u32 p_vocab,\n"
        "    .param .f32 p_scale,\n"
        "    .param .u64 p_scale_ptr\n"
        ")\n.reqntid 256, 1, 1\n{\n"
        "    .shared .align 4 .f32 s_red[8];\n"
        "    .reg .pred %%p<6>;\n"
        "    .reg .b32  %%r<10>;\n"
        "    .reg .s32  %%s0;\n"
        "    .reg .b64  %%rd<9>;\n"
        "    .reg .f32  %%f<12>;\n\n"
        "    ld.param.u64 %%rd0, [p_loss];\n"
        "    ld.param.u64 %%rd1, [p_logits];\n"
        "    ld.param.u64 %%rd2, [p_targets];\n"
        "    ld.param.u32 %%r0,  [p_vocab];\n"
        "    ld.param.f32 %%f0,  [p_scale];\n"
        "    ld.param.u64 %%rd8, [p_scale_ptr];\n"
        "    setp.ne.u64 %%p0, %%rd8, 0; @%%p0 ld.global.f32 %%f0, [%%rd8];\n"
        "    mov.u32 %%r1, %%tid.x; mov.u32 %%r2, %%ctaid.x; mov.u32 %%r3, %%ntid.x;\n"
        "    mul.wide.u32 %%rd3, %%r2, 4; add.u64 %%rd3, %%rd2, %%rd3;\n"
        "    ld.global.nc.s32 %%s0, [%%rd3];\n" /* target[r] */
        "    setp.ge.s32 %%p4, %%s0, 0;\n"
        "    setp.lt.u32 %%p5, %%s0, %%r0; and.pred %%p4, %%p4, %%p5;\n" /* valid_tgt */
        "    mul.wide.u32 %%rd4, %%r2, %%r0; shl.b64 %%rd4, %%rd4, 2;\n"
        "    add.u64 %%rd1, %%rd1, %%rd4;\n" /* &logits[r, 0] */
        "    @!%%p4 bra L_CE_ZERO;\n"
        /* Pass 1: row max */
        "    mov.f32 %%f1, 0fFF7FFFFF;\n"
        "    mov.u32 %%r4, %%r1;\n"
        "L_CE_P1:\n"
        "    setp.ge.u32 %%p0, %%r4, %%r0; @%%p0 bra L_CE_MAXR;\n"
        "    mul.wide.u32 %%rd5, %%r4, 4; add.u64 %%rd5, %%rd1, %%rd5;\n"
        "    ld.global.f32 %%f2, [%%rd5]; max.f32 %%f1, %%f1, %%f2;\n"
        "    add.u32 %%r4, %%r4, %%r3; bra L_CE_P1;\n"
        "L_CE_MAXR:\n"
        "    shfl.sync.bfly.b32 %%f3, %%f1, 16, 31, 0xffffffff; max.f32 %%f1, %%f1, %%f3;\n"
        "    shfl.sync.bfly.b32 %%f3, %%f1, 8,  31, 0xffffffff; max.f32 %%f1, %%f1, %%f3;\n"
        "    shfl.sync.bfly.b32 %%f3, %%f1, 4,  31, 0xffffffff; max.f32 %%f1, %%f1, %%f3;\n"
        "    shfl.sync.bfly.b32 %%f3, %%f1, 2,  31, 0xffffffff; max.f32 %%f1, %%f1, %%f3;\n"
        "    shfl.sync.bfly.b32 %%f3, %%f1, 1,  31, 0xffffffff; max.f32 %%f1, %%f1, %%f3;\n"
        "    and.b32 %%r5, %%r1, 31; shr.u32 %%r6, %%r1, 5;\n"
        "    mov.u64 %%rd6, s_red; mul.wide.u32 %%rd7, %%r6, 4; add.u64 %%rd7, %%rd6, %%rd7;\n"
        "    setp.eq.u32 %%p1, %%r5, 0; @%%p1 st.shared.f32 [%%rd7], %%f1;\n"
        "    bar.sync 0;\n"
        "    setp.eq.u32 %%p2, %%r6, 0; @!%%p2 bra L_CE_MAXBC;\n"
        "    setp.lt.u32 %%p3, %%r5, 8; mov.f32 %%f1, 0fFF7FFFFF;\n"
        "    mul.wide.u32 %%rd7, %%r5, 4; add.u64 %%rd7, %%rd6, %%rd7;\n"
        "    @%%p3 ld.shared.f32 %%f1, [%%rd7];\n"
        "    shfl.sync.bfly.b32 %%f3, %%f1, 4, 31, 0xffffffff; max.f32 %%f1, %%f1, %%f3;\n"
        "    shfl.sync.bfly.b32 %%f3, %%f1, 2, 31, 0xffffffff; max.f32 %%f1, %%f1, %%f3;\n"
        "    shfl.sync.bfly.b32 %%f3, %%f1, 1, 31, 0xffffffff; max.f32 %%f1, %%f1, %%f3;\n"
        "    setp.eq.u32 %%p3, %%r1, 0; @%%p3 st.shared.f32 [%%rd6], %%f1;\n"
        "L_CE_MAXBC:\n"
        "    bar.sync 0;\n"
        "    ld.shared.f32 %%f4, [%%rd6];\n" /* row_max */
        "    bar.sync 0;\n" /* prevent warp 0 from overwriting s_red[0] with sum_exp before slower warps read row_max */
        /* Pass 2: sum(exp(x - row_max)) */
        "    mov.f32 %%f1, 0f00000000;\n"
        "    mov.u32 %%r4, %%r1;\n"
        "L_CE_P2:\n"
        "    setp.ge.u32 %%p0, %%r4, %%r0; @%%p0 bra L_CE_SUMR;\n"
        "    mul.wide.u32 %%rd5, %%r4, 4; add.u64 %%rd5, %%rd1, %%rd5;\n"
        "    ld.global.f32 %%f2, [%%rd5];\n"
        "    sub.f32 %%f2, %%f2, %%f4; mul.f32 %%f2, %%f2, 0f3FB8AA3B; ex2.approx.f32 %%f2, %%f2;\n"
        "    add.f32 %%f1, %%f1, %%f2;\n"
        "    add.u32 %%r4, %%r4, %%r3; bra L_CE_P2;\n"
        "L_CE_SUMR:\n"
        "    shfl.sync.bfly.b32 %%f3, %%f1, 16, 31, 0xffffffff; add.f32 %%f1, %%f1, %%f3;\n"
        "    shfl.sync.bfly.b32 %%f3, %%f1, 8,  31, 0xffffffff; add.f32 %%f1, %%f1, %%f3;\n"
        "    shfl.sync.bfly.b32 %%f3, %%f1, 4,  31, 0xffffffff; add.f32 %%f1, %%f1, %%f3;\n"
        "    shfl.sync.bfly.b32 %%f3, %%f1, 2,  31, 0xffffffff; add.f32 %%f1, %%f1, %%f3;\n"
        "    shfl.sync.bfly.b32 %%f3, %%f1, 1,  31, 0xffffffff; add.f32 %%f1, %%f1, %%f3;\n"
        "    mul.wide.u32 %%rd7, %%r6, 4; add.u64 %%rd7, %%rd6, %%rd7;\n"
        "    @%%p1 st.shared.f32 [%%rd7], %%f1;\n"
        "    bar.sync 0;\n"
        "    @!%%p2 bra L_CE_SUMBC;\n"
        "    setp.lt.u32 %%p3, %%r5, 8; mov.f32 %%f1, 0f00000000;\n"
        "    mul.wide.u32 %%rd7, %%r5, 4; add.u64 %%rd7, %%rd6, %%rd7;\n"
        "    @%%p3 ld.shared.f32 %%f1, [%%rd7];\n"
        "    shfl.sync.bfly.b32 %%f3, %%f1, 4, 31, 0xffffffff; add.f32 %%f1, %%f1, %%f3;\n"
        "    shfl.sync.bfly.b32 %%f3, %%f1, 2, 31, 0xffffffff; add.f32 %%f1, %%f1, %%f3;\n"
        "    shfl.sync.bfly.b32 %%f3, %%f1, 1, 31, 0xffffffff; add.f32 %%f1, %%f1, %%f3;\n"
        "    setp.eq.u32 %%p3, %%r1, 0; @!%%p3 bra L_CE_SUMBC;\n"
        /* Thread 0: accumulate loss and broadcast inv_sum */
        "    mul.wide.u32 %%rd5, %%s0, 4; add.u64 %%rd5, %%rd1, %%rd5;\n"
        "    ld.global.f32 %%f6, [%%rd5];\n" /* logits[r, tgt] */
        "    lg2.approx.f32 %%f7, %%f1; mul.f32 %%f7, %%f7, 0f3F317218;\n" /* ln(row_sum) */
        "    add.f32 %%f7, %%f7, %%f4; sub.f32 %%f7, %%f7, %%f6; mul.f32 %%f7, %%f7, %%f0;\n"
        "    atom.global.add.f32 %%f8, [%%rd0], %%f7;\n"
        "    rcp.approx.f32 %%f5, %%f1; st.shared.f32 [%%rd6], %%f5;\n"
        "L_CE_SUMBC:\n"
        "    bar.sync 0;\n"
        "    ld.shared.f32 %%f5, [%%rd6];\n" /* inv_sum */
        /* Pass 3: write in-place gradient (softmax - one_hot) * scale */
        "    mov.u32 %%r4, %%r1;\n"
        "L_CE_P3:\n"
        "    setp.ge.u32 %%p0, %%r4, %%r0; @%%p0 bra L_CE_RET;\n"
        "    mul.wide.u32 %%rd5, %%r4, 4; add.u64 %%rd5, %%rd1, %%rd5;\n"
        "    ld.global.f32 %%f2, [%%rd5];\n"
        "    sub.f32 %%f2, %%f2, %%f4; mul.f32 %%f2, %%f2, 0f3FB8AA3B; ex2.approx.f32 %%f2, %%f2;\n"
        "    mul.f32 %%f2, %%f2, %%f5;\n"
        "    setp.eq.u32 %%p1, %%r4, %%s0;\n"
        "    @%%p1 sub.f32 %%f2, %%f2, 0f3F800000;\n"
        "    mul.f32 %%f2, %%f2, %%f0;\n"
        "    st.global.f32 [%%rd5], %%f2;\n"
        "    add.u32 %%r4, %%r4, %%r3; bra L_CE_P3;\n"
        "L_CE_ZERO:\n"
        "    mov.u32 %%r4, %%r1;\n"
        "L_CE_ZLOOP:\n"
        "    setp.ge.u32 %%p0, %%r4, %%r0; @%%p0 bra L_CE_RET;\n"
        "    mul.wide.u32 %%rd5, %%r4, 4; add.u64 %%rd5, %%rd1, %%rd5;\n"
        "    st.global.f32 [%%rd5], 0f00000000;\n"
        "    add.u32 %%r4, %%r4, %%r3; bra L_CE_ZLOOP;\n"
        "L_CE_RET: ret;\n}\n"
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

    if (gpu_has_spirv_only_ops(low, "shader")) return false;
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
    int in_var[LAT_MAX_PARAMS][LAT_MAX_FIELDS];  /* field -> index of its in%d interface variable */
    int out_var[LAT_MAX_PARAMS][LAT_MAX_FIELDS]; /* field -> index of its out%d interface variable */
    int in_location[LAT_MAX_PARAMS * LAT_MAX_FIELDS];  /* in%d / out%d -> Location (gpu_stage_locations) */
    int out_location[LAT_MAX_PARAMS * LAT_MAX_FIELDS];
    int field_in_loc[LAT_MAX_PARAMS][LAT_MAX_TABLE_FIELDS], field_out_loc[LAT_MAX_PARAMS][LAT_MAX_TABLE_FIELDS];
    gpu_stage_locations(mod, k, stage == ST_VERT, field_in_loc, field_out_loc);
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
            buf_id[p][fi] = -1; in_var[p][fi] = -1; out_var[p][fi] = -1;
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
                if (field_in_loc[p][fi] >= 0) {
                    in_ty[nin] = ft;
                    in_location[nin] = field_in_loc[p][fi];
                    in_var[p][fi] = nin++;
                }
                if (field_out_loc[p][fi] >= 0) {
                    out_ty[nout_extra] = ft;
                    out_location[nout_extra] = field_out_loc[p][fi];
                    out_var[p][fi] = nout_extra++;
                }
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
                    fprintf(f, "    @location(%d)%s in%d: %s,\n", in_location[i], flat ? " @interpolate(flat)" : "", i,
                            sh_iface_type(lang, in_ty[i]));
                }
                fprintf(f, "};\n");
            }
            const char *in_param = (nin > 0) ? "inp: StageIn" : "";
            if (stage == ST_VERT) {
                fprintf(f, "struct StageOut {\n    @builtin(position) pos: vec4<f32>,\n");
                for (int i = 0; i < nout_extra; i++) {
                    fprintf(f, "    @location(%d)%s out%d: %s,\n", out_location[i], out_ty[i] != LAT_TYPE_F32 ? " @interpolate(flat)" : "",
                            i, sh_iface_type(lang, out_ty[i]));
                }
                fprintf(f, "};\n\n@vertex\nfn main(%s) -> StageOut {\n    var o: StageOut;\n", in_param);
            } else if (frag_extra_out) {
                fprintf(f, "struct FragOut {\n    @location(0) color: vec4<f32>,\n");
                for (int i = 0; i < nout_extra; i++) fprintf(f, "    @location(%d) out%d: %s,\n", out_location[i], i, sh_iface_type(lang, out_ty[i]));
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
                fprintf(f, "layout(location = %d) %sin %s in%d;\n", in_location[i], flat ? "flat " : "", sh_iface_type(lang, in_ty[i]), i);
            }
            if (stage == ST_VERT) {
                for (int i = 0; i < nout_extra; i++) {
                    fprintf(f, "layout(location = %d) %sout %s out%d;\n", out_location[i], out_ty[i] != LAT_TYPE_F32 ? "flat " : "",
                            sh_iface_type(lang, out_ty[i]), i);
                }
            } else {
                fprintf(f, "layout(location = 0) out vec4 fragColor;\n");
                for (int i = 0; i < nout_extra; i++) {
                    fprintf(f, "layout(location = %d) out %s out%d;\n", out_location[i], sh_iface_type(lang, out_ty[i]), i);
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
                    if (stage == ST_VERT) fprintf(f, "    %s in%d [[attribute(%d)]];\n", t, i, in_location[i]);
                    else fprintf(f, "    %s in%d [[user(loc%d)%s]];\n", t, i, in_location[i], in_ty[i] != LAT_TYPE_F32 ? ", flat" : "");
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
                    fprintf(f, "    %s out%d [[user(loc%d)]];\n", sh_iface_type(lang, out_ty[i]), i, out_location[i]);
                }
                fprintf(f, "};\n\nvertex StageOut %s(%s) {\n    StageOut o;\n", k->name, params);
            } else if (frag_extra_out) {
                fprintf(f, "struct FragOut {\n    float4 color [[color(0)]];\n");
                for (int i = 0; i < nout_extra; i++) fprintf(f, "    %s out%d [[color(%d)]];\n", sh_iface_type(lang, out_ty[i]), i, out_location[i]);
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
                    fprintf(f, "    %s%s in%d : TEXCOORD%d;\n", flat ? "nointerpolation " : "", sh_iface_type(lang, in_ty[i]), i, in_location[i]);
                }
                fprintf(f, "};\n");
            }
            const char *in_param = (nin > 0) ? "StageIn inp" : "";
            if (stage == ST_VERT) {
                fprintf(f, "struct StageOut {\n    float4 pos : SV_Position;\n");
                for (int i = 0; i < nout_extra; i++) {
                    fprintf(f, "    %s%s out%d : TEXCOORD%d;\n", out_ty[i] != LAT_TYPE_F32 ? "nointerpolation " : "",
                            sh_iface_type(lang, out_ty[i]), i, out_location[i]);
                }
                fprintf(f, "};\n\nStageOut main(%s) {\n    StageOut o;\n", in_param);
            } else if (frag_extra_out) {
                fprintf(f, "struct FragOut {\n    float4 color : SV_Target0;\n");
                for (int i = 0; i < nout_extra; i++) fprintf(f, "    %s out%d : SV_Target%d;\n", sh_iface_type(lang, out_ty[i]), i, out_location[i]);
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
                int var = in_var[ins->arg0][ins->arg1];
                char src[32];
                snprintf(src, sizeof(src), "%sin%d", lang == SH_GLSL ? "" : "inp.", var);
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
                    int var = out_var[ins->arg0][ins->arg1];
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
                    if (lang == SH_GLSL) fprintf(f, "%sout%d = %s;\n", ind, var, expr);
                    else fprintf(f, "%so.out%d = %s;\n", ind, var, expr);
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
    if (!lat_close_output(f, out_path)) return false;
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
    { SPV_OP_TYPE_IMAGE,        "OpTypeImage",            false, true,  "illllll", SPV_SEC_GLOBAL },
    { SPV_OP_TYPE_SAMPLED_IMAGE,"OpTypeSampledImage",     false, true,  "i",    SPV_SEC_GLOBAL },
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
    { SPV_OP_IMAGE_SAMPLE_IMPLICIT_LOD,      "OpImageSampleImplicitLod",     true, true, "iil*",   SPV_SEC_FUNCTION },
    { SPV_OP_IMAGE_SAMPLE_EXPLICIT_LOD,      "OpImageSampleExplicitLod",     true, true, "iili*",  SPV_SEC_FUNCTION },
    { SPV_OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD, "OpImageSampleDrefImplicitLod", true, true, "iiil*",  SPV_SEC_FUNCTION },
    { SPV_OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD, "OpImageSampleDrefExplicitLod", true, true, "iiili*", SPV_SEC_FUNCTION },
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
    { SPV_OP_DPDX,              "OpDPdx",                 true,  true,  "i",    SPV_SEC_FUNCTION },
    { SPV_OP_DPDY,              "OpDPdy",                 true,  true,  "i",    SPV_SEC_FUNCTION },
    { SPV_OP_SELECTION_MERGE,   "OpSelectionMerge",       false, false, "il",   SPV_SEC_FUNCTION },
    { SPV_OP_BRANCH,            "OpBranch",               false, false, "i",    SPV_SEC_FUNCTION },
    { SPV_OP_BRANCH_COND,       "OpBranchConditional",    false, false, "iiil*", SPV_SEC_FUNCTION },
    { SPV_OP_KILL,              "OpKill",                 false, false, "",     SPV_SEC_FUNCTION },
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
    bool oom;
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
    if (v->oom) return;
    if (v->ref_count >= v->ref_cap) {
        size_t ncap = v->ref_cap ? v->ref_cap * 2 : 256;
        uint32_t *nr = (uint32_t *)realloc(v->refs, ncap * sizeof(uint32_t));
        if (!nr) { v->oom = true; return; }
        v->refs = nr;
        v->ref_cap = ncap;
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
    if (!w) { fprintf(stderr, "spirv-val error: out of memory reading '%s'\n", spv_path); fclose(f); return 1; }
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
    if (!v.defined) {
        fprintf(stderr, "spirv-val error: out of memory allocating id table\n");
        free(w); return 1;
    }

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

    if (v.oom) {
        fprintf(stderr, "spirv-val error: out of memory tracking id references\n");
        free(w); free(v.defined); free(v.refs);
        return 1;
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
