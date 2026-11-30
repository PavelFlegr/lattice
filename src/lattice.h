#ifndef LATTICE_H
#define LATTICE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

/*
 * Lattice: A Two-Plane (Logical Semantics + Physical Realization) Toolchain
 *
 * Logical Plane:  tables, contracts (require), pure SSA dataflow, where masks, reductions
 * Physical Plane: memory layout (aos/soa), vectorization (scalar/avx2), unroll, fma, parallel
 */

#define LAT_MAX_NAME       64
#define LAT_MAX_FIELDS     128
#define LAT_MAX_TABLE_FIELDS 32 /* max fields for table params (uint32_t reads/writes masks) */
#define LAT_MAX_PARAMS     32
#define LAT_MAX_REQUIRES   32
#define LAT_MAX_INSTS      4096
#define LAT_MAX_TABLES     64
#define LAT_MAX_KERNELS    64
#define LAT_MAX_PLANS      128
#define LAT_MAX_DIAGS      128
#define LAT_MAX_LOCALS     1024
#define LAT_MAX_REDUCTIONS 8
#define LAT_MAX_STAGES     16

typedef enum {
    LAT_TYPE_F32 = 0,
    LAT_TYPE_U8  = 1, /* 8-bit unsigned pixel/sample: AVX2 vpmovzxbd + saturating vpackuswb */
    LAT_TYPE_U16 = 2, /* 10/16-bit unsigned pixel/sample: AVX2 vpmovzxwd + saturating vpackusdw */
    LAT_TYPE_I16 = 3, /* 16-bit signed PCM/DCT coeff: AVX2 vpmovsxwd + saturating vpackssdw */
    LAT_TYPE_I32 = 4, /* 32-bit signed integer: AVX2 vcvtdq2ps / vcvtps2dq */
} LatScalarType;

typedef enum {
    LAT_PARAM_TABLE            = 0,
    LAT_PARAM_SCALAR           = 1,
    LAT_PARAM_REDUCE           = 2,
    LAT_PARAM_UBO              = 3, /* Uniform Buffer Object (Block struct, DescriptorSet/Binding) */
    LAT_PARAM_SAMPLER2D        = 4, /* Combined 2D image sampler (sampler2D) */
    LAT_PARAM_SAMPLER2D_SHADOW = 5, /* Combined 2D shadow comparison sampler (sampler2DShadow) */
    LAT_PARAM_PUSH_CONST       = 6, /* PushConstant struct block (packed into SPIR-V PushConstant) */
    LAT_PARAM_SSBO             = 7, /* f32 Storage Buffer (vertex/fragment/compute SSBO) */
    LAT_PARAM_SAMPLER_CUBE     = 8, /* Combined cubemap sampler (samplerCube) */
    LAT_PARAM_SAMPLER_2D_ARRAY = 9, /* Combined 2D array sampler (sampler2DArray) */
    LAT_PARAM_IMAGE2D          = 10,/* Storage 2D image (image2D rgba32f) */
} LatParamKind;

typedef enum {
    LAT_RED_SUM = 0,
    LAT_RED_MIN = 1,
    LAT_RED_MAX = 2,
} LatReduceOp;

typedef enum {
    LAT_CMP_LT = 1,   /* AVX vcmpps imm8: LT_OS */
    LAT_CMP_LE = 2,   /* AVX vcmpps imm8: LE_OS */
    LAT_CMP_GE = 13,  /* AVX vcmpps imm8: GE_OS */
    LAT_CMP_GT = 14,  /* AVX vcmpps imm8: GT_OS */
} LatCmpOp;

typedef enum {
    LAT_REQ_NO_ALIAS = 0,
    LAT_REQ_FINITE   = 1,
    LAT_REQ_COUNT_EQ = 2,
    LAT_REQ_COUNT_GE_ZERO = 3,
} LatRequireKind;

typedef enum {
    LAT_OP_CONST_F32 = 0,
    LAT_OP_LOAD_SCALAR,   /* arg0 = scalar_slot */
    LAT_OP_LOAD_FIELD,    /* arg0 = table_param_idx, arg1 = field_idx */
    LAT_OP_STORE_FIELD,   /* arg0 = table_param_idx, arg1 = field_idx, arg2 = val_inst */
    LAT_OP_EMIT_REDUCE,   /* arg0 = reduce_slot, arg1 = LatReduceOp, arg2 = val_inst */
    LAT_OP_ADD,           /* arg0 = lhs, arg1 = rhs */
    LAT_OP_SUB,
    LAT_OP_MUL,
    LAT_OP_DIV,
    LAT_OP_MIN,
    LAT_OP_MAX,
    LAT_OP_NEG,           /* arg0 = val */
    LAT_OP_ABS,           /* arg0 = val */
    LAT_OP_SQRT,          /* arg0 = val */
    LAT_OP_FMA,           /* arg0 = a, arg1 = b, arg2 = c  =>  a*b + c */
    LAT_OP_SELECT,        /* arg0 = mask, arg1 = true_val, arg2 = false_val */
    LAT_OP_CMP,           /* arg0 = lhs, arg1 = rhs, arg2 = LatCmpOp => mask */
    LAT_OP_MASK_AND,      /* arg0 = mask_a, arg1 = mask_b */
    LAT_OP_MASK_OR,       /* arg0 = mask_a, arg1 = mask_b */
    LAT_OP_ROUND_SAT,     /* arg0 = val, arg1 = LatScalarType: the value a store to that integer
                           * field type followed by a reload yields (round-to-nearest-even,
                           * saturate to the type's range, NaN -> 0). Emitted by pipeline
                           * store-to-load forwarding through non-f32 fields. */
    LAT_OP_LOAD_UBO,      /* arg0 = ubo_param_idx, arg1 = field_idx */
    LAT_OP_LOAD_PUSH_CONST, /* arg0 = push_const_param_idx, arg1 = field_idx */
    LAT_OP_SAMPLE2D_CH,   /* arg0 = u_inst, arg1 = v_inst, arg2 = channel (0..3), off_x = sampler_param_idx */
    LAT_OP_SAMPLE2D_SHAD, /* arg0 = u_inst, arg1 = v_inst, arg2 = dref_inst, off_x = sampler_param_idx */
    LAT_OP_DISCARD,       /* arg0 = cond_bool_inst (fragment shader OpKill when true) */
    LAT_OP_SIN,           /* arg0 = val (GLSL.std.450 Sin) */
    LAT_OP_COS,           /* arg0 = val (GLSL.std.450 Cos) */
    LAT_OP_FLOOR,         /* arg0 = val (GLSL.std.450 Floor) */
    LAT_OP_FRACT,         /* arg0 = val (GLSL.std.450 Fract) */
    LAT_OP_EXP,           /* arg0 = val (GLSL.std.450 Exp) */
    LAT_OP_POW,           /* arg0 = base, arg1 = exp (GLSL.std.450 Pow) */
    LAT_OP_SAMPLE2D_LOD_CH, /* arg0 = u, arg1 = v, arg2 = lod, off_x = sampler_param_idx, off_y = ch (0..3) */
    LAT_OP_DPDX,          /* arg0 = val (SPIR-V OpDPdx, fragment-only) */
    LAT_OP_DPDY,          /* arg0 = val (SPIR-V OpDPdy, fragment-only) */
    LAT_OP_LOAD_SSBO,     /* arg0 = idx_inst, arg1 = ssbo_param_idx */
    LAT_OP_STORE_SSBO,    /* arg0 = idx_inst, arg1 = val_inst, arg2 = ssbo_param_idx */
    LAT_OP_SHARED_LOAD,   /* arg0 = idx_inst (compute Workgroup shared f32[1024]) */
    LAT_OP_SHARED_STORE,  /* arg0 = idx_inst, arg1 = val_inst */
    LAT_OP_BARRIER,       /* compute OpControlBarrier (Workgroup) */
    LAT_OP_SAMPLE_CUBE_CH,/* arg0 = x, arg1 = y, arg2 = z, off_x = param_idx, off_y = ch (0..3) */
    LAT_OP_SAMPLE_ARRAY_CH,/* arg0 = u, arg1 = v, arg2 = layer, off_x = param_idx, off_y = ch (0..3) */
    LAT_OP_IMAGE_LOAD_CH, /* arg0 = x, arg1 = y, arg2 = ch (0..3), off_x = param_idx */
    LAT_OP_IMAGE_STORE,   /* arg0 = x, arg1 = y, arg2 = r_inst (g/b/a in next 3 or off_x=param, val=r) */
    LAT_OP_BIT_AND,       /* arg0 = a, arg1 = b (u32 bitwise and -> f32) */
    LAT_OP_BIT_OR,        /* arg0 = a, arg1 = b (u32 bitwise or -> f32) */
    LAT_OP_BIT_XOR,       /* arg0 = a, arg1 = b (u32 bitwise xor -> f32) */
    LAT_OP_BIT_SHL,       /* arg0 = a, arg1 = b (u32 shift left -> f32) */
    LAT_OP_BIT_SHR,       /* arg0 = a, arg1 = b (u32 shift right -> f32) */
} LatOp;

typedef enum {
    LAT_LAYOUT_AOS = 0,
    LAT_LAYOUT_SOA = 1,
} LatLayout;

typedef enum {
    LAT_VEC_SCALAR = 0,
    LAT_VEC_AVX2   = 1,
} LatVecMode;

typedef enum {
    LAT_TARGET_CPU_X64    = 0,
    LAT_TARGET_SPIRV_COMP = 1, /* Vulkan / WebGPU Compute Shader (.spv) */
    LAT_TARGET_PTX        = 2, /* NVIDIA CUDA PTX (.ptx) */
    LAT_TARGET_SPIRV_VERT = 3, /* Vulkan / SDL3_gpu Vertex Shader (.spv) */
    LAT_TARGET_SPIRV_FRAG = 4, /* Vulkan / SDL3_gpu Fragment Shader (.spv) */
    LAT_TARGET_WGSL_COMP  = 5, /* WebGPU WGSL Compute (.wgsl) */
    LAT_TARGET_WGSL_VERT  = 6, /* WebGPU WGSL Vertex (.wgsl) */
    LAT_TARGET_WGSL_FRAG  = 7, /* WebGPU WGSL Fragment (.wgsl) */
    LAT_TARGET_GLSL_COMP  = 8, /* OpenGL/Vulkan GLSL 450 Compute (.comp) */
    LAT_TARGET_GLSL_VERT  = 9, /* OpenGL/Vulkan GLSL 450 Vertex (.vert) */
    LAT_TARGET_GLSL_FRAG  = 10,/* OpenGL/Vulkan GLSL 450 Fragment (.frag) */
    LAT_TARGET_MSL_COMP   = 11,/* Apple Metal Compute (.metal) */
    LAT_TARGET_MSL_VERT   = 12,/* Apple Metal Vertex (.metal) */
    LAT_TARGET_MSL_FRAG   = 13,/* Apple Metal Fragment (.metal) */
    LAT_TARGET_HLSL_COMP  = 14,/* DirectX 12 HLSL Compute (.hlsl) */
    LAT_TARGET_HLSL_VERT  = 15,/* DirectX 12 HLSL Vertex (.hlsl) */
    LAT_TARGET_HLSL_FRAG  = 16,/* DirectX 12 HLSL Fragment (.hlsl) */
    LAT_TARGET_CPU_ARM64  = 17,/* AArch64 + ARM NEON 128-bit SIMD ELF64 (.o) */
    LAT_TARGET_MACOS_ARM64= 18,/* Apple Silicon macOS Mach-O 64-bit ARM64/NEON (.o) */
    LAT_TARGET_MACOS_X64  = 19,/* Intel macOS Mach-O 64-bit x86-64/AVX2 (.o) */
} LatTarget;

typedef struct {
    int line;
    int col;
    char message[256];
} LatDiag;

typedef struct {
    char name[LAT_MAX_NAME];
    LatScalarType type;
} LatField;

typedef struct {
    char name[LAT_MAX_NAME];
    int line;
    LatField fields[LAT_MAX_FIELDS];
    int field_count;
    uint64_t content_hash;
} LatTable;

typedef struct {
    char name[LAT_MAX_NAME];
    LatParamKind kind;
    int table_idx;        /* for LAT_PARAM_TABLE and LAT_PARAM_UBO */
    int scalar_slot;      /* for LAT_PARAM_SCALAR */
    int reduce_slot;      /* for LAT_PARAM_REDUCE */
    LatReduceOp reduce_op;
    int desc_set;         /* for UBO / sampler: DescriptorSet (default 0) */
    int binding;          /* for UBO / sampler: explicit Binding >= 0, or -1 for auto */
} LatParam;

typedef struct {
    LatRequireKind kind;
    int param_a;
    int param_b;
    int line;
} LatRequire;

typedef struct {
    LatOp op;
    int32_t arg0;
    int32_t arg1;
    int32_t arg2;
    float imm_f32;
    int16_t off_x; /* 2D stencil x-offset (0 for 1D) */
    int16_t off_y; /* 2D stencil y-offset (0 for 1D) */
    int line;
    bool dead;
    bool hoisted; /* loop-invariant value loaded once in prologue */
    /* LOAD_FIELD in a 2D stencil only: instead of the (clamped) field value, yield 1.0 when
     * (x + off_x, y + off_y) lies inside the grid and 0.0 otherwise. Reads no memory; `grad`
     * uses it to undo the forward kernel's edge clamping (see grad_adjoint_of_offset_load). */
    bool in_bounds_test;
} LatInst;

typedef struct {
    int kernel_idx;                /* stage kernel */
    int arg_map[LAT_MAX_PARAMS];   /* stage param index -> pipeline param index */
} LatPipelineStage;

typedef struct {
    char name[LAT_MAX_NAME];
    int line;
    LatParam params[LAT_MAX_PARAMS];
    int param_count;
    int table_param_count;
    int scalar_param_count;
    int reduce_param_count;
    int ubo_param_count;
    int push_const_param_count;
    int sampler_param_count;
    int ssbo_param_count;
    bool has_discard;
    bool has_spirv_math;
    bool has_frag_deriv;

    LatRequire requires[LAT_MAX_REQUIRES];
    int require_count;

    LatInst insts[LAT_MAX_INSTS];
    int inst_count;

    /* Optional where predicate inst index (-1 if unconditional) */
    int32_t where_inst;
    bool is_2d; /* true if any LOAD_FIELD uses 2D stencil [dx, dy] */

    /* Bitmasks of fields read/written per table param */
    uint32_t reads_mask[LAT_MAX_PARAMS];
    uint32_t writes_mask[LAT_MAX_PARAMS];
    uint32_t emitted_reduce_mask;

    /* Pipelines only: the fused stages, kept so diff-test can check the fused kernel against
     * running each stage kernel in sequence (stage_count == 0 for plain kernels). */
    int stage_count;
    LatPipelineStage stages[LAT_MAX_STAGES];

    uint64_t content_hash;
} LatKernel;

typedef struct {
    char name[LAT_MAX_NAME];
    char kernel_name[LAT_MAX_NAME];
    int kernel_idx;
    int line;

    LatLayout layouts[LAT_MAX_PARAMS];
    bool layout_specified[LAT_MAX_PARAMS];
    char layout_param_names[LAT_MAX_PARAMS][LAT_MAX_NAME];
    LatLayout layout_param_vals[LAT_MAX_PARAMS];
    int layout_spec_count;

    LatVecMode vec_mode;
    LatTarget target;
    int workgroup_size; /* GPU compute workgroup/block size (default 64) */
    int unroll;
    bool fma;
    bool fast_math;    /* enables reciprocal div->mul and aggressive algebraic rewrites */
    bool stream_store; /* emits non-temporal vmovntps + sfence to eliminate RFO traffic */
    int block_size;    /* 0 = 1D/2D loop, 4 = 4x4 block kernel, 8 = 8x8 block kernel */
    bool swizzle_xor;  /* true = XOR shared-memory bank-conflict swizzling */
    bool transpose;    /* true = in-register 4x4/8x8 AVX2 transpose before block store */
    int parallel; /* number of worker threads (1 = single-threaded) */

    uint64_t content_hash;
} LatPlan;

typedef struct {
    char source_path[512];

    LatTable tables[LAT_MAX_TABLES];
    int table_count;

    LatKernel kernels[LAT_MAX_KERNELS];
    int kernel_count;

    LatPlan plans[LAT_MAX_PLANS];
    int plan_count;

    LatDiag diags[LAT_MAX_DIAGS];
    int diag_count;
} LatModule;

/* Lowered IR for a specific (Kernel, Plan) pair */
typedef struct {
    const LatModule *mod;
    int kernel_idx;
    int plan_idx;

    LatInst insts[LAT_MAX_INSTS];
    int inst_count;
    int32_t where_inst;

    int table_stream_base[LAT_MAX_PARAMS];
    int total_streams;

    /* Hoisted stream pointers: stream_gpr[stream_slot] = GPR id (or -1 if loaded from r12) */
    int stream_gpr[LAT_MAX_PARAMS * LAT_MAX_TABLE_FIELDS];
    int hoisted_stream_count;

    /* Register allocation results (inst -> xmm/ymm reg or spill slot) */
    int reg_of[LAT_MAX_INSTS];
    int spill_of[LAT_MAX_INSTS];
    int hoisted_reg_count;
    int body_reg_base;
    int body_reg_count;
    int max_reg_used;
    int spill_count;

    uint64_t lowered_hash;
} LatLowered;

/*
 * Native compiled kernel ABI (System V AMD64):
 *   rdi = float **streams     (SoA: 1 ptr per field; AoS: 1 ptr per table)
 *   rsi = const float *scalars
 *   rdx = float *reductions   (may be NULL if kernel has 0 reductions)
 *   rcx = int64_t count
 */
typedef void (*LatKernelFn)(float **streams, const float *scalars,
                            float *reductions, int64_t count);

#define LAT_MAX_RETURN_THUNK_JMPS 8
/*
 * Stack-frame effect of one x86-64 prologue/epilogue instruction, recorded at the text
 * offset just past it. The object writers replay these to describe every function to
 * unwinders: DWARF CFI in .eh_frame (ELF, Mach-O) and Win64 unwind codes (COFF).
 * A function with no ops is frameless: rsp stays at the return address throughout.
 * Registers use the hardware encoding (rax=0 .. r15=15).
 */
typedef enum {
    LAT_UNWIND_PUSH,           /* push reg; reg is LAT_UNWIND_NO_REG for a temporary */
    LAT_UNWIND_POP,            /* pop reg; reg is LAT_UNWIND_NO_REG for a temporary */
    LAT_UNWIND_ALLOC,          /* sub rsp, value */
    LAT_UNWIND_FREE,           /* add rsp, value */
    LAT_UNWIND_SET_FRAME,      /* rbp = rsp + value: the frame pointer now locates the CFA */
    LAT_UNWIND_SP_FROM_FRAME,  /* rsp = rbp + value (mov rsp, rbp / lea rsp, [rbp+value]) */
    LAT_UNWIND_SAVE_REG,       /* mov [rsp + value], reg */
    LAT_UNWIND_RESTORE_REG,    /* mov reg, [rbp + value] */
    LAT_UNWIND_EPILOGUE_BEGIN, /* a return sequence starts; the body state is saved */
    LAT_UNWIND_EPILOGUE_END,   /* past its ret/tail jump: the body state applies again */
} LatUnwindKind;

#define LAT_UNWIND_NO_REG 0xFF

typedef struct {
    size_t text_offset;
    uint8_t kind;  /* LatUnwindKind */
    uint8_t reg;
    int32_t value;
} LatUnwindOp;

/* Upper bound on the ops of one Plane 1/2 kernel (fixed prologue + one epilogue) */
#define LAT_MAX_KERNEL_UNWIND_OPS 24

typedef struct {
    uint8_t *code;
    size_t code_size;
    size_t mmap_size;
    LatKernelFn fn;
    double compile_us;
    /* With return thunks, each return is `jmp __x86_return_thunk` whose rel32 (at these
     * code offsets) is left 0 for the object writer to relocate */
    size_t return_thunk_jmps[LAT_MAX_RETURN_THUNK_JMPS];
    int return_thunk_jmp_count;
    LatUnwindOp unwind_ops[LAT_MAX_KERNEL_UNWIND_OPS]; /* offsets relative to code */
    int unwind_op_count;
} LatCompiled;

/* Diagnostics */
void lat_add_diag(LatModule *mod, int line, int col, const char *fmt, ...);

/* parser.c */
bool lat_parse_file(const char *path, LatModule *out_mod);
bool lat_parse_source(const char *source, const char *path, LatModule *out_mod);
bool lat_parse_source_append(const char *source, const char *path, LatModule *out_mod);

/* sema.c */
bool lat_verify_and_hash(LatModule *mod);
bool lat_lower_plan(const LatModule *mod, int kernel_idx, int plan_idx, LatLowered *out);
const char *lat_op_name(LatOp op);
const char *lat_reduce_name(LatReduceOp op);
/* Byte layout of ubo / push_constant blocks. Every scalar is aligned to its own size (u8: 1,
 * u16/i16: 2, f32/i32: 4), which is the std140 and std430 rule for scalars and also what a C
 * compiler does, so a C struct with the same fields in the same order matches it.
 * lat_block_field_offsets lays out tbl's fields from byte `start` (offsets may be NULL) and returns
 * the end offset. lat_push_constant_layout lays out the whole SPIR-V/GLSL push-constant block --
 * [u32 count (compute only)] [f32 scalar params] [each push_constant param, 4-byte aligned] --
 * and returns its size in bytes. */
#define LAT_VK_MIN_PUSH_CONSTANT_BYTES 128 /* maxPushConstantsSize every Vulkan device supports */
uint32_t lat_block_field_offsets(const LatTable *tbl, uint32_t start, uint32_t *offsets);
uint32_t lat_push_constant_layout(const LatModule *mod, const LatKernel *k, bool with_count,
                                  uint32_t field_offsets[LAT_MAX_PARAMS][LAT_MAX_FIELDS]);
/* Index of the first live instruction only the SPIR-V backend implements (ubo / push_constant
 * loads, texture samples, discard, sin/cos/floor/fract/exp/pow), or -1. The other backends
 * refuse such kernels rather than emit nothing for those ops. */
int lat_find_spirv_only_inst(const LatLowered *low);
/* f32 range a saturating store + reload of the field type can produce (i32: [-2^31, 2^31]) */
void lat_field_type_range(LatScalarType t, float *lo, float *hi);
int lat_find_table(const LatModule *mod, const char *name);
int lat_find_kernel(const LatModule *mod, const char *name);
int lat_find_plan(const LatModule *mod, const char *name);

/* codegen_x64.c & codegen_arm64.c */
bool lat_compile_x64(const LatLowered *low, LatCompiled *out);
/* return_thunk: end the kernel with `jmp __x86_return_thunk` instead of `ret` (object files
 * only: the jump target is filled in by a relocation, see LatCompiled.return_thunk_jmps) */
bool lat_compile_x64_ex(const LatLowered *low, LatCompiled *out, bool start_from_r8, bool return_thunk);
bool lat_compile_arm64(const LatLowered *low, LatCompiled *out);

/* gpu_emit.c (direct zero-dependency SPIR-V, PTX, WGSL, GLSL, MSL, HLSL emitter) */
bool lat_emit_spirv(const LatLowered *low, const char *out_path, size_t *out_bytes, double *out_us);
bool lat_emit_spirv_mem(const LatLowered *low, uint8_t **out_buf, size_t *out_bytes, double *out_us);
bool lat_emit_spirv_contract_mem(int add_op, int mul_op, uint8_t **out_buf, size_t *out_bytes);
bool lat_emit_spirv_scan_mem(int op, uint8_t **out_buf, size_t *out_bytes);
bool lat_emit_wgsl_contract_mem(int add_op, int mul_op, uint8_t **out_buf, size_t *out_bytes);
bool lat_emit_wgsl_scan_mem(int op, uint8_t **out_buf, size_t *out_bytes);
bool lat_emit_metal_contract_mem(int add_op, int mul_op, uint8_t **out_buf, size_t *out_bytes);
bool lat_emit_metal_scan_mem(int op, uint8_t **out_buf, size_t *out_bytes);
bool lat_emit_arm64_contract_mem(int add_op, int mul_op, uint8_t **out_buf, size_t *out_bytes);
bool lat_emit_arm64_scan_mem(int op, uint8_t **out_buf, size_t *out_bytes);
bool lat_emit_ptx_advanced_mem(const char *name, int kind, uint8_t **out_buf, size_t *out_bytes);
bool lat_emit_spirv_subgroup_scan_mem(int op, uint8_t **out_buf, size_t *out_bytes);
bool lat_emit_arm64_sve_contract_mem(int add_op, int mul_op, uint8_t **out_buf, size_t *out_bytes);
bool lat_emit_arm64_sme_contract_mem(uint8_t **out_buf, size_t *out_bytes);
bool lat_emit_ptx(const LatLowered *low, const char *out_path, size_t *out_bytes, double *out_us);
bool lat_emit_ptx_mem(const LatLowered *low, char **out_buf, size_t *out_len);
bool lat_emit_ptx_gemm_bf16(char **out_buf, size_t *out_len);
bool lat_emit_ptx_gemm_fp8(char **out_buf, size_t *out_len);
bool lat_emit_ptx_rmsnorm(char **out_buf, size_t *out_len);
bool lat_emit_ptx_softmax(char **out_buf, size_t *out_len);
bool lat_emit_ptx_llm_ops(char **out_buf, size_t *out_len);
bool lat_emit_ptx_fp8_ops(char **out_buf, size_t *out_len);
bool lat_emit_ptx_nvfp4(char **out_buf, size_t *out_len);
/* NVFP4 building blocks shared with the epilogue pipeline (ptx_epilogue.c): RHT-16 over 4 values in
 * each of 4 consecutive lanes (skipped when flag_reg == 0), and SplitMix32 stochastic rounding of
 * one scaled value onto the e2m1 grid with uniform ureg in [0, 1). */
void lat_emit_nvfp4_rht16_4lane(FILE *f, const char *v0, const char *v1, const char *v2, const char *v3,
                                const char *idx_reg, const char *flag_reg, const char *lbl);
void lat_emit_nvfp4_sr_elem(FILE *f, const char *freg, const char *ureg);
/* The @ptx semiring contraction kernel (alg_emit.inc): C = A (+.*) B with 16x16 threads per 16x16
 * tile. With an epilogue (ptx_epilogue.h) the C parameter is dropped and each staged tile goes
 * through it; add_op 0/1/2 = sum/min/max, mul_op 0/1 = mul/add. */
struct EpilogueSpec;
void lat_emit_ptx_semiring_contract(FILE *f, const char *name, int add_op, int mul_op, const struct EpilogueSpec *epi);
bool lat_emit_ptx_flash_attn(char **out_buf, size_t *out_len);
bool lat_emit_ptx_linear_ce(char **out_buf, size_t *out_len);
bool lat_emit_shader_text(const LatLowered *low, const char *out_path, size_t *out_bytes, double *out_us);
int  lat_spirv_disassemble_and_validate(const char *spv_path);
void lat_free_compiled(LatCompiled *c);

/* elf_emit.c */
/* One compiled x86-64 kernel as a relocatable object, with its unwind table */
bool lat_write_elf64_object(const char *out_path, const char *symbol_name, const LatCompiled *kernel);
bool lat_write_elf64_object_arm64(const char *out_path, const char *symbol_name,
                                  const uint8_t *code, size_t code_size);
bool lat_write_macho64_object(const char *out_path, const char *symbol_name,
                              const LatCompiled *kernel, bool is_arm64);

/* runtime.c */
typedef struct {
    bool passed;
    int64_t count;
    double max_abs_err;
    double max_rel_err;
    int fail_table;
    int fail_field;
    int64_t fail_index;
    float expected;
    float actual;
    double compile_us;
} LatDiffResult;

typedef struct {
    int plan_idx;
    int64_t count;
    int iters;
    double compile_us;
    size_t code_bytes;
    double best_ms;
    double avg_ms;
    double ns_per_elem;
    double gb_per_sec;
    double gflops;
    int threads;
    int hoisted_vals;
    int hoisted_ptrs;
} LatBenchResult;

void lat_eval_reference(const LatModule *mod, int kernel_idx,
                        float **soa_streams, const float *scalars,
                        float *reductions, int64_t count);
void lat_exec_plan(const LatModule *mod, const LatLowered *low, const LatCompiled *comp,
                   float **streams, const float *scalars, float *reductions, int64_t count);
bool lat_run_diff_test(const LatModule *mod, int kernel_idx, int plan_idx,
                       LatDiffResult *out);
bool lat_run_bench(const LatModule *mod, int kernel_idx, int plan_idx,
                   int64_t count, int iters, LatBenchResult *out);

#endif /* LATTICE_H */
