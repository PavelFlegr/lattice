#define _GNU_SOURCE
#include "lattice.h"
#include "lattice_sys.h"
#include "p0_ir.h"
#include "file_io.h"

#include <ctype.h>
#include <errno.h>
#include <elf.h>
#include <libgen.h>
#include <limits.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

/*
 * Lattice Unified Compiler (Plane 0 Systems + Plane 1/2 Dataflow & AVX2)
 *
 * Upgrades over stage0:
 *   1. Unified Plane 0 (fn, struct, const, extern fn, import) + Plane 1/2
 *      (table, kernel, plan) in a single compilation unit and ELF64 output.
 *   2. Register-allocated Plane 0 codegen:
 *        - First 5 locals/params pinned to callee-saved GPRs (rbx, r12..r15)
 *        - Register expression stack (r10, r11, r8, r9) avoids push/pop traffic
 *   3. Typed structs (u8, i32, f32, i64, ptr), sizeof(T), offsetof(T, f),
 *      typed p->field loads/stores, arr[i] indexing, and >6 call arguments.
 *   4. Multi-file `import "rel/path.lat"` with cycle/duplicate deduplication.
 *   5. Direct standalone executable generation via `lattice compile`.
 */

#define U_MAX_SFIELDS 128
#define U_MAX_LOCALS  1024
#define U_MAX_LOOPS   64
#define U_MAX_BREAKS  256
#define U_MAX_IDENT_LEN 63 /* name buffers are char[64] */
#define U_MAX_FRAME_BYTES (INT32_MAX / 2) /* keeps frame size and rbp offsets in int32 */
#define U_MAX_BSS_BYTES ((int64_t)INT32_MAX / 2) /* keeps RIP-relative global addressing in disp32 */
#define U_MAX_STRUCT_BYTES (INT32_MAX / 2) /* struct offsets and sizes are int */

/* x86-64 GPR numbers (GPR_ prefix: glibc <sys/ucontext.h>, pulled in by <sys/wait.h>,
 * already defines REG_RAX etc. as gregset_t indices) */
enum {
    GPR_RAX = 0, GPR_RCX = 1, GPR_RDX = 2, GPR_RBX = 3,
    GPR_RSP = 4, GPR_RBP = 5, GPR_RSI = 6, GPR_RDI = 7,
    GPR_R8  = 8, GPR_R9  = 9, GPR_R10 = 10, GPR_R11 = 11,
    GPR_R12 = 12, GPR_R13 = 13, GPR_R14 = 14, GPR_R15 = 15
};

/* Callee-saved registers assigned to the first 5 locals/params of every function */
static const int PINNED_LOCAL_REGS[5] = { GPR_RBX, GPR_R12, GPR_R13, GPR_R14, GPR_R15 };

typedef enum {
    UTOK_EOF = 0,
    UTOK_IDENT,
    UTOK_INT,
    UTOK_FLOAT,
    UTOK_BAD_NUMBER, /* `0x`, `12abc`: only an error where Plane-0 code consumes it */
    UTOK_STR,
    UTOK_LBRACE, UTOK_RBRACE,
    UTOK_LPAREN, UTOK_RPAREN,
    UTOK_LBRACK, UTOK_RBRACK,
    UTOK_COLON, UTOK_COMMA, UTOK_DOT, UTOK_ARROW,
    UTOK_EQ, UTOK_EQEQ, UTOK_NE,
    UTOK_LT, UTOK_LE, UTOK_GT, UTOK_GE,
    UTOK_PLUS, UTOK_MINUS, UTOK_STAR, UTOK_SLASH, UTOK_MOD,
    UTOK_AMP, UTOK_AMPAMP,
    UTOK_PIPE, UTOK_PIPEPIPE,
    UTOK_CARET, UTOK_SHL, UTOK_SHR, UTOK_USHR,
    UTOK_BANG, UTOK_TILDE, UTOK_AT,
} UTokKind;

/* One table/kernel/plan item copied into the Plane 1/2 buffer: maps buffer lines
 * back to the file and line the item was written at. */
typedef struct {
    int buf_line;   /* 1-based line in plane12_src where the item starts */
    int src_line;   /* line of the item's keyword in its source file */
    char *file;     /* source file path as passed to the compiler / import */
} UPlane12Segment;

typedef struct {
    UTokKind kind;
    char text[256];
    int64_t ival;
    float fval;
    double dval;  /* exact value of a float literal, for f64 parameters */
    bool is_hex;  /* hex integer literals are treated as raw bit patterns */
    int line;
} UToken;

/*
 * Lattice values are untyped 64-bit words. These kinds record only what the source
 * makes evident. They decide where values are converted: arguments for f32/f64
 * parameters (externs, Lattice functions, f32/f64 builtins), and values stored
 * into f32/f64 variables, struct fields and array elements.
 */
typedef enum {
    VK_ZERO = 0, /* literal 0, or no evidence yet: the same bits in every kind */
    VK_INT,
    VK_F32,
    VK_F64,
    VK_RAW,      /* unknown bits: passed through unchanged */
} UValKind;

typedef struct {
    char name[64];
    int size;        /* total byte size (elem_size * count if is_array) */
    int elem_size;   /* single element byte size (1, 2, 4, 8, or sizeof(struct)) */
    int elem_struct; /* >= 0 if element type is a struct */
    int64_t arr_len; /* > 0 if fixed-size array */
    int offset;
    UValKind value_kind; /* evident kind of the member's value (or of one element of an array member) */
    bool is_signed;
    bool is_array;   /* true for fixed-size embedded arrays like data: [4096]u8 or txs: [64]MvccTx */
} UStructField;

typedef struct {
    char name[64];
    size_t offset;
    size_t size;
    int elem_size;   /* 1, 4, 8 for rodata_u8/u32 or 0 */
    int struct_idx;  /* >= 0 if `global NAME: StructName` */
    int extern_sym;  /* >= 0 if `extern global NAME` (linker script symbol) */
    bool dllimport;  /* `extern global NAME dllimport`: data exported by a DLL (Win64) */
    int64_t arr_len; /* > 0 element count for @safe automatic bounds checks */
    bool is_rodata;  /* true = .rodata (-1), false = .bss (-2) */
} UGlobal;

typedef struct {
    char name[64];
    UStructField fields[U_MAX_SFIELDS];
    int field_count;
    int total_size;
    int align;        /* widest member alignment, as C would lay the struct out */
    bool is_complete; /* false while its own field list is still being parsed */
} UStruct;

typedef enum {
    UARG_I64 = 0,
    UARG_F32 = 1,
    UARG_F64 = 2,
    UARG_VAL_F32X2 = 3, /* 8-byte float pair (Vec2) passed by value in 1 XMM */
    UARG_VAL_F32X4 = 4, /* 16-byte float quad (SDL_FRect) passed by value in 2 XMMs */
    UARG_VAL_I64X2 = 5, /* 16-byte int pair passed by value in 2 GPRs */
} UArgKind;

/* Width of an extern's integer return value. SysV/Win64 leave the bits of rax above
 * the C return type undefined, so narrow returns are sign/zero-extended after the call. */
typedef enum {
    URET_FULL = 0, /* i64/u64/ptr: all 64 bits defined */
    URET_I32, URET_U32,
    URET_I16, URET_U16,
    URET_I8,  URET_U8, /* u8 also covers C bool */
} URetWidth;

#define U_MAX_EXTERN_PARAMS 16

typedef struct {
    UArgKind param_kinds[U_MAX_EXTERN_PARAMS];
    int param_count;
    bool has_sig;
    bool is_variadic;
    UArgKind ret_kind;
    URetWidth ret_width;
    bool declared;   /* an `extern fn` declaration has been seen */
    char link_name[64]; /* object-file symbol of an extern (`link "sym"`); "" = its own name */
    bool called;     /* a call was emitted (possibly before any declaration) */
    int safe_call_line; /* > 0: first call from a @safe fn (checked if this turns out to be a plan) */
    int safe_call_file; /* index into imported[] of that call */
    bool can_inline;
    size_t inline_off;
    size_t inline_len;
    int inline_nargs;
} UFuncSig;

typedef struct {
    char name[64];
    int64_t val;
    bool is_bit_pattern; /* written in hex */
} UConst;

/* A function the program defines, known before any body is compiled */
typedef struct {
    char name[64];
    int param_count;
    bool is_gpu; /* declared `@gpu fn`: a kernel for gpu_launch, not callable from host code */
    bool is_system; /* declared `@system fn`: unsafe API, not callable from `@safe fn` */
    UValKind param_kinds[16]; /* VK_F32 / VK_F64 for float-annotated params, else VK_RAW */
    /* Type name of a struct-annotated param, else "". A name, not an index: functions are
     * collected before any struct is parsed. @safe call sites check these arguments. */
    char param_struct[16][64];
} UUserFn;

/* What the current function body says about one variable: a parameter or one `let`
 * (an inner `let` of the same name is a different variable) */
typedef struct {
    char name[64];
    size_t decl_pos;   /* lexer position just after a `let`'s name (0 for parameters) */
    int struct_idx;    /* >= 0 if annotated as a struct, or an array of structs */
    UValKind elem_kind; /* element kind of a `[N]T` stack array */
    bool annotated;    /* has a type annotation, or is a parameter */
    UValKind declared; /* the annotation's kind */
    UValKind assigned; /* join of the kinds of the values assigned to it */
} UVarInfo;

typedef struct {
    char name[64];
    int slot;        /* 1-based stack slot if reg < 0 */
    int reg;         /* callee-saved GPR (0..15) or -1 if stack-allocated */
    int struct_idx;  /* >= 0 if typed struct pointer */
    int arr_elem_sz; /* > 0 if typed stack array (1, 4, 8, or sizeof(struct)) */
    int arr_struct;  /* >= 0 if stack array of structs */
    int64_t arr_len; /* > 0 element count for @safe automatic bounds checks */
    bool arr_signed; /* true if signed integer array element (i16/i32) */
    bool is_aggregate; /* holds the address of its own stack struct or array */
} ULocal;

typedef struct {
    size_t continue_target;
    size_t *break_patches;
    int break_count;
    int break_cap;
} ULoop;

/* Instruction-set extensions beyond baseline x86-64 that the emitted code uses. Hosted
 * executables check them at startup (see write_cpu_check_runtime) so that a CPU without
 * them gets an error message instead of SIGILL, or wrong results from lzcnt/tzcnt, which
 * older CPUs decode as bsr/bsf. */
enum {
    CPU_FEAT_SSE42  = 1u << 0,
    CPU_FEAT_POPCNT = 1u << 1,
    CPU_FEAT_LZCNT  = 1u << 2,
    CPU_FEAT_BMI1   = 1u << 3,
    CPU_FEAT_BMI2   = 1u << 4,
    CPU_FEAT_AVX    = 1u << 5,
    CPU_FEAT_AVX2   = 1u << 6,
    CPU_FEAT_FMA    = 1u << 7,
    CPU_FEAT_AES    = 1u << 8,
    CPU_FEAT_PCLMUL = 1u << 9,
    CPU_FEAT_SHA    = 1u << 10,
};

typedef struct {
    const char *src;
    size_t pos;
    int line;
    char cur_file[512];
    UToken cur;
    bool err;
    bool lex_err; /* err came from the lexer: never cleared by the IR fallback */

    /* Code & rodata buffers */
    uint8_t *text;
    size_t text_len;
    size_t text_cap;

    uint8_t *rodata;
    size_t rodata_len;
    size_t rodata_cap;

    /* Dynamically grown compiler tables (no fixed LoC/function ceilings) */
    LatElfFunc *funcs;
    UFuncSig *func_sigs;
    int func_count;
    int func_cap;

    LatElfReloc *relocs;
    int reloc_count;
    int reloc_cap;

    /* Prologue/epilogue stack effects, sorted by text offset (see LatUnwindOp) */
    LatUnwindOp *unwind_ops;
    int unwind_op_count;
    int unwind_op_cap;

    UConst *consts;
    int const_count;
    int const_cap;

    UStruct *structs;
    int struct_count;
    int struct_cap;

    UGlobal *globals;
    int global_count;
    int global_cap;
    size_t bss_len;
    size_t bss_align;
    bool freestanding;
    bool win64;
    bool macos;
    bool sanitize;
    bool mcmodel_kernel;
    bool no_red_zone;
    bool no_sse;
    bool return_thunk;
    bool safe_default;
    bool fn_is_safe;
    bool fn_is_gpu;
    bool has_gpu_contracts;
    bool fn_is_main;
    unsigned cpu_features; /* CPU_FEAT_* bits of the instructions emitted so far */

    /* DWARF .debug_line table, sorted by text_offset. Direct-path functions append rows
     * while they are parsed; Plane-0 IR functions append theirs when emitted after
     * parsing, at higher offsets, so appending keeps the table sorted. */
    LatLineEntry *lines;
    int line_count;
    int line_cap;
    int cur_file_index;

    /* Collected Plane 1/2 source chunks (table/kernel/plan) compiled into the same .o */
    char *plane12_src;
    size_t plane12_len;
    size_t plane12_cap;
    int plane12_lines;              /* '\n' count in plane12_src */
    UPlane12Segment *plane12_segs;  /* where each chunk came from, for diagnostics */
    int plane12_seg_count;
    int plane12_seg_cap;

    /* Every `fn` of the program and its imports */
    UUserFn *user_fns;
    int user_fn_count;
    int user_fn_cap;

    /* Variable kinds of the function being compiled */
    UVarInfo *vars;
    int var_count;
    int var_cap;
    /* Indices into vars that are in scope at the current token, innermost last. Kept in
     * step with the block scoping of locals by the kind pre-pass and by both lowerings. */
    int *visible_vars;
    int visible_count;
    int visible_cap;

    /* Deduplicated imports */
    char (*imported)[PATH_MAX];
    int import_count;
    int import_cap;

    /* Per-function state */
    ULocal locals[U_MAX_LOCALS];
    int local_count;
    int stack_local_count;
    int push_depth;
    bool fn_is_leaf;
    bool fn_no_frame;
    int  fn_callee_saved;
    int  fn_return_count;
    size_t fn_last_ret_off;

    ULoop loops[U_MAX_LOOPS];
    int loop_depth;
    int parse_depth;

    /* Plane-0 Optimizing IR module (inlining + constfold + rotates + BCE + unroll4 + regalloc) */
    P0Module p0_mod;
} UComp;

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static void u_err(UComp *c, const char *msg) {
    if (!c->err) {
        fprintf(stderr, "%s:%d: error: %s (near '%s')\n",
                c->cur_file, c->line, msg, c->cur.text);
        c->err = true;
    }
}

static void u_errf(UComp *c, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
static void u_errf(UComp *c, const char *fmt, ...) {
    char msg[256];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(msg, sizeof(msg), fmt, ap);
    va_end(ap);
    u_err(c, msg);
}

static void emit_b(UComp *c, uint8_t b) {
    if (c->text_len + 1 > c->text_cap) {
        c->text_cap = c->text_cap ? c->text_cap * 2 : 16384;
        c->text = (uint8_t *)realloc(c->text, c->text_cap);
    }
    c->text[c->text_len++] = b;
}

static void emit_u32(UComp *c, uint32_t v) {
    emit_b(c, (uint8_t)(v & 0xFF));
    emit_b(c, (uint8_t)((v >> 8) & 0xFF));
    emit_b(c, (uint8_t)((v >> 16) & 0xFF));
    emit_b(c, (uint8_t)((v >> 24) & 0xFF));
}

static void emit_u64(UComp *c, uint64_t v) {
    emit_u32(c, (uint32_t)(v & 0xFFFFFFFFu));
    emit_u32(c, (uint32_t)(v >> 32));
}

static void patch_i32(UComp *c, size_t off, int32_t v) {
    c->text[off + 0] = (uint8_t)(v & 0xFF);
    c->text[off + 1] = (uint8_t)((v >> 8) & 0xFF);
    c->text[off + 2] = (uint8_t)((v >> 16) & 0xFF);
    c->text[off + 3] = (uint8_t)((v >> 24) & 0xFF);
}

static void emit_rex(UComp *c, int w, int r, int x, int b) {
    uint8_t rex = 0x40 | ((w & 1) << 3) | ((r & 1) << 2) | ((x & 1) << 1) | (b & 1);
    if (rex != 0x40) emit_b(c, rex);
}

static void emit_mov_rr(UComp *c, int dst, int src) {
    if (dst == src) return;
    emit_rex(c, 1, src >> 3, 0, dst >> 3);
    emit_b(c, 0x89);
    emit_b(c, (uint8_t)(0xC0 | ((src & 7) << 3) | (dst & 7)));
}

/* Record the stack-frame effect of the instruction just emitted; returns its index so
 * a later-known value (the frame size) can be patched in */
static int note_unwind(UComp *c, LatUnwindKind kind, int reg, int32_t value) {
    if (c->unwind_op_count >= c->unwind_op_cap) {
        c->unwind_op_cap = c->unwind_op_cap ? c->unwind_op_cap * 2 : 1024;
        c->unwind_ops = (LatUnwindOp *)realloc(c->unwind_ops, (size_t)c->unwind_op_cap * sizeof(LatUnwindOp));
    }
    LatUnwindOp *op = &c->unwind_ops[c->unwind_op_count];
    op->text_offset = c->text_len;
    op->kind = (uint8_t)kind;
    op->reg = (uint8_t)reg;
    op->value = value;
    return c->unwind_op_count++;
}

/* Drop speculatively emitted code, with the unwind ops that described it */
static void rewind_text(UComp *c, size_t text_len) {
    c->text_len = text_len;
    while (c->unwind_op_count > 0 && c->unwind_ops[c->unwind_op_count - 1].text_offset > text_len) {
        c->unwind_op_count--;
    }
}

/* Expression temporaries. Only a frameless function locates its CFA through rsp, so
 * only there do they change what the unwinder must know. */
static void emit_push_reg(UComp *c, int reg) {
    if (reg >= 8) emit_b(c, 0x41);
    emit_b(c, (uint8_t)(0x50 + (reg & 7)));
    c->push_depth++;
    if (c->fn_no_frame) note_unwind(c, LAT_UNWIND_PUSH, LAT_UNWIND_NO_REG, 0);
}

static void emit_pop_reg(UComp *c, int reg) {
    if (reg >= 8) emit_b(c, 0x41);
    emit_b(c, (uint8_t)(0x58 + (reg & 7)));
    c->push_depth--;
    if (c->fn_no_frame) note_unwind(c, LAT_UNWIND_POP, LAT_UNWIND_NO_REG, 0);
}

static size_t add_rodata_str(UComp *c, const char *s, size_t len) {
    size_t off = c->rodata_len;
    size_t need = len + 1;
    if (c->rodata_len + need > c->rodata_cap) {
        c->rodata_cap = c->rodata_cap ? c->rodata_cap * 2 : 4096;
        while (c->rodata_cap < c->rodata_len + need) c->rodata_cap *= 2;
        c->rodata = (uint8_t *)realloc(c->rodata, c->rodata_cap);
    }
    memcpy(c->rodata + off, s, len);
    c->rodata[off + len] = '\0';
    c->rodata_len += need;
    return off;
}

static void add_reloc(UComp *c, size_t text_off, int sym_idx, uint32_t r_type, int64_t addend) {
    if (c->reloc_count >= c->reloc_cap) {
        c->reloc_cap = c->reloc_cap ? c->reloc_cap * 2 : 1024;
        c->relocs = (LatElfReloc *)realloc(c->relocs, (size_t)c->reloc_cap * sizeof(LatElfReloc));
    }
    LatElfReloc *r = &c->relocs[c->reloc_count++];
    r->text_offset = text_off;
    r->sym_index = sym_idx;
    r->r_type = r_type;
    r->addend = addend;
}

static void copy_str64(char dst[64], const char *src) {
    size_t n = strlen(src);
    if (n > 63) n = 63;
    memcpy(dst, src, n);
    dst[n] = '\0';
}

static int find_or_add_func(UComp *c, const char *name, bool is_extern) {
    for (int i = 0; i < c->func_count; i++) {
        if (strcmp(c->funcs[i].name, name) == 0) return i;
    }
    if (c->func_count >= c->func_cap) {
        int ncap = c->func_cap ? c->func_cap * 2 : 128;
        c->funcs = (LatElfFunc *)realloc(c->funcs, (size_t)ncap * sizeof(LatElfFunc));
        c->func_sigs = (UFuncSig *)realloc(c->func_sigs, (size_t)ncap * sizeof(UFuncSig));
        memset(c->func_sigs + c->func_cap, 0, (size_t)(ncap - c->func_cap) * sizeof(UFuncSig));
        c->func_cap = ncap;
    }
    int idx = c->func_count++;
    memset(&c->funcs[idx], 0, sizeof(LatElfFunc));
    /* The slot may be reused after an IR lowering rollback truncated func_count */
    memset(&c->func_sigs[idx], 0, sizeof(UFuncSig));
    copy_str64(c->funcs[idx].name, name);
    c->funcs[idx].is_extern = is_extern;
    return idx;
}

/* Remember the first call to funcs[fidx] from a @safe fn: plans are only known after every
 * function is compiled, and @safe code may not call those that take buffers */
static void note_call_from_safe_fn(UComp *c, int fidx) {
    UFuncSig *sig = &c->func_sigs[fidx];
    if (sig->safe_call_line > 0) return;
    sig->safe_call_line = c->line;
    sig->safe_call_file = c->cur_file_index;
}

/* Does the program define a function (not just call or declare one) named `name`? */
static bool defines_function(const UComp *c, const char *name) {
    for (int i = 0; i < c->func_count; i++) {
        if (strcmp(c->funcs[i].name, name) == 0) return !c->funcs[i].is_extern;
    }
    return false;
}

static int find_const(const UComp *c, const char *name);
static int find_global(const UComp *c, const char *name);

/* Hosted code may end up in a shared library or PIE, where a global symbol (an extern
 * variable, or any non-static function) can resolve to another module, out of reach of a
 * 32-bit pc-relative displacement. Its address is therefore loaded from the GOT, which
 * the linker relaxes back to a lea when the symbol turns out to be local. Freestanding
 * code is linked statically and keeps the direct lea; COFF has no GOT. */
static bool symbol_addr_via_got(const UComp *c) {
    return !c->freestanding && !c->win64;
}

/* rax = address of symbol funcs[sym_idx] (a function or an `extern global`) */
static void emit_symbol_addr_rax(UComp *c, int sym_idx) {
    if (symbol_addr_via_got(c)) {
        emit_b(c, 0x48); emit_b(c, 0x8B); emit_b(c, 0x05);   /* mov rax, [rip + sym@GOTPCREL] */
        add_reloc(c, c->text_len, sym_idx, R_X86_64_REX_GOTPCRELX, -4);
    } else {
        emit_b(c, 0x48); emit_b(c, 0x8D); emit_b(c, 0x05);   /* lea rax, [rip + sym] */
        add_reloc(c, c->text_len, sym_idx, R_X86_64_PC32, -4);
    }
    emit_u32(c, 0);
}

/* A DLL's data is reached through its import address table: for `extern global NAME
 * dllimport` the loader stores NAME's address in the pointer __imp_NAME, which the import
 * library defines in the executable (MSVC's __declspec(dllimport) model). Other targets
 * reach another module's data through the GOT already, so they ignore dllimport. */
static bool global_uses_import_slot(const UComp *c, const UGlobal *g) {
    return g->dllimport && c->win64;
}

/* rax = address of a global: an extern symbol, or an offset into .rodata (-1) / .bss (-2) */
static void emit_global_addr_rax(UComp *c, int gidx) {
    const UGlobal *g = &c->globals[gidx];
    if (g->extern_sym >= 0 && global_uses_import_slot(c, g)) {
        emit_b(c, 0x48); emit_b(c, 0x8B); emit_b(c, 0x05);   /* mov rax, [rip + __imp_NAME] */
        add_reloc(c, c->text_len, g->extern_sym, R_X86_64_PC32, -4);
        emit_u32(c, 0);
        return;
    }
    if (g->extern_sym >= 0) {
        emit_symbol_addr_rax(c, g->extern_sym);
        return;
    }
    emit_b(c, 0x48); emit_b(c, 0x8D); emit_b(c, 0x05);       /* lea rax, [rip + section + off] */
    add_reloc(c, c->text_len, g->is_rodata ? -1 : -2, R_X86_64_PC32, (int64_t)g->offset - 4);
    emit_u32(c, 0);
}

static void add_const_entry(UComp *c, const char *name, int64_t val, bool is_bit_pattern) {
    if (find_const(c, name) >= 0) { u_errf(c, "duplicate definition of constant '%s'", name); return; }
    if (find_global(c, name) >= 0) { u_errf(c, "constant '%s' has the name of a global", name); return; }
    if (c->const_count >= c->const_cap) {
        c->const_cap = c->const_cap ? c->const_cap * 2 : 256;
        c->consts = (UConst *)realloc(c->consts, (size_t)c->const_cap * sizeof(UConst));
    }
    copy_str64(c->consts[c->const_count].name, name);
    c->consts[c->const_count].val = val;
    c->consts[c->const_count].is_bit_pattern = is_bit_pattern;
    c->const_count++;
}

static void add_global_entry(UComp *c, const char *name, size_t off, size_t sz,
                             bool is_rodata, int elem_size, int struct_idx) {
    if (find_global(c, name) >= 0) { u_errf(c, "duplicate definition of global '%s'", name); return; }
    if (find_const(c, name) >= 0) { u_errf(c, "global '%s' has the name of a constant", name); return; }
    if (c->global_count >= c->global_cap) {
        c->global_cap = c->global_cap ? c->global_cap * 2 : 64;
        c->globals = (UGlobal *)realloc(c->globals, (size_t)c->global_cap * sizeof(UGlobal));
    }
    copy_str64(c->globals[c->global_count].name, name);
    c->globals[c->global_count].offset = off;
    c->globals[c->global_count].size = sz;
    c->globals[c->global_count].elem_size = elem_size;
    c->globals[c->global_count].struct_idx = struct_idx;
    c->globals[c->global_count].extern_sym = -1;
    c->globals[c->global_count].dllimport = false;
    c->globals[c->global_count].arr_len = (elem_size > 0 && struct_idx < 0) ? (int64_t)(sz / (size_t)elem_size) : 0;
    c->globals[c->global_count].is_rodata = is_rodata;
    c->global_count++;
}

static size_t add_rodata_bytes(UComp *c, const void *data, size_t len, size_t align) {
    size_t off = (c->rodata_len + align - 1) & ~(align - 1);
    size_t need = off + len;
    if (need > c->rodata_cap) {
        c->rodata_cap = c->rodata_cap ? c->rodata_cap * 2 : 4096;
        while (c->rodata_cap < need) c->rodata_cap *= 2;
        c->rodata = (uint8_t *)realloc(c->rodata, c->rodata_cap);
    }
    if (off > c->rodata_len) memset(c->rodata + c->rodata_len, 0, off - c->rodata_len);
    if (len > 0) memcpy(c->rodata + off, data, len);
    c->rodata_len = need;
    return off;
}

static int find_const(const UComp *c, const char *name) {
    for (int i = 0; i < c->const_count; i++) {
        if (strcmp(c->consts[i].name, name) == 0) return i;
    }
    return -1;
}

static int find_global(const UComp *c, const char *name) {
    for (int i = 0; i < c->global_count; i++) {
        if (strcmp(c->globals[i].name, name) == 0) return i;
    }
    return -1;
}

static int find_struct(const UComp *c, const char *name) {
    for (int i = 0; i < c->struct_count; i++) {
        if (strcmp(c->structs[i].name, name) == 0) return i;
    }
    return -1;
}

static int find_struct_field(const UStruct *s, const char *fname) {
    for (int i = 0; i < s->field_count; i++) {
        if (strcmp(s->fields[i].name, fname) == 0) return i;
    }
    return -1;
}

static const UUserFn *find_user_fn(const UComp *c, const char *name) {
    for (int i = 0; i < c->user_fn_count; i++) {
        if (strcmp(c->user_fns[i].name, name) == 0) return &c->user_fns[i];
    }
    return NULL;
}

/* Scalar type names a variable or parameter may be annotated with. Narrower integer
 * types are deliberately absent: locals are 64-bit and are never truncated to them. */
static bool scalar_annotation_kind(const char *type_name, UValKind *kind) {
    if (strcmp(type_name, "i64") == 0) *kind = VK_INT;
    else if (strcmp(type_name, "u64") == 0 || strcmp(type_name, "ptr") == 0) *kind = VK_RAW;
    else if (strcmp(type_name, "f32") == 0) *kind = VK_F32;
    else if (strcmp(type_name, "f64") == 0) *kind = VK_F64;
    else return false;
    return true;
}

static int find_local_idx(const UComp *c, const char *name) {
    for (int i = c->local_count - 1; i >= 0; i--) {
        if (strcmp(c->locals[i].name, name) == 0) return i;
    }
    return -1;
}

static const int LEAF_LOCAL_REGS[11] = {
    GPR_RDI, GPR_RSI, GPR_R10, GPR_R11, GPR_R8, GPR_R9,
    GPR_RBX, GPR_R12, GPR_R13, GPR_R14, GPR_R15
};

static int32_t local_rbp_offset(const UComp *c, int slot) {
    return -(c->fn_callee_saved * 8 + slot * 8);
}

static int add_local(UComp *c, const char *name, int struct_idx) {
    if (c->local_count >= U_MAX_LOCALS) { u_err(c, "too many locals"); return 0; }
    int idx = c->local_count++;
    ULocal *l = &c->locals[idx];
    copy_str64(l->name, name);
    l->struct_idx = struct_idx;
    l->arr_elem_sz = (struct_idx >= 0) ? c->structs[struct_idx].total_size : 8;
    l->arr_struct = -1;
    l->arr_len = 0;
    l->arr_signed = false;
    l->is_aggregate = false;
    if (c->fn_is_leaf) {
        int max_reg = 6 + c->fn_callee_saved;
        if (idx < max_reg) {
            l->reg = LEAF_LOCAL_REGS[idx];
            l->slot = -1;
        } else {
            l->reg = -1;
            l->slot = ++c->stack_local_count;
        }
    } else {
        if (idx < c->fn_callee_saved) {
            l->reg = PINNED_LOCAL_REGS[idx];
            l->slot = -1;
        } else {
            l->reg = -1;
            l->slot = ++c->stack_local_count;
        }
    }
    return idx;
}

static void next_tok(UComp *c);
static void expect_tok(UComp *c, UTokKind k, const char *msg);

/* Check a `: Type` annotation (cur is the type name); returns the struct index or -1 */
static int parse_type_annotation(UComp *c) {
    int sidx = find_struct(c, c->cur.text);
    UValKind kind;
    if (sidx < 0 && !scalar_annotation_kind(c->cur.text, &kind)) {
        static const char *const NARROW[] = { "u8", "i8", "u16", "i16", "u32", "i32", "bool" };
        for (size_t i = 0; i < sizeof(NARROW) / sizeof(NARROW[0]); i++) {
            if (strcmp(c->cur.text, NARROW[i]) == 0) {
                u_errf(c, "variables are 64-bit and are not truncated to '%s'; annotate i64 or u64 and mask",
                       NARROW[i]);
                return -1;
            }
        }
        u_errf(c, "unknown type name '%s'", c->cur.text);
        return -1;
    }
    next_tok(c);
    return sidx;
}

/* Values of one `switch`, to reject unreachable duplicate cases */
typedef struct {
    int64_t *vals;
    int count;
    int cap;
} UCaseSet;

static bool case_set_add(UCaseSet *set, int64_t val) {
    for (int i = 0; i < set->count; i++) {
        if (set->vals[i] == val) return false;
    }
    if (set->count >= set->cap) {
        set->cap = set->cap ? set->cap * 2 : 32;
        set->vals = (int64_t *)realloc(set->vals, (size_t)set->cap * sizeof(int64_t));
    }
    set->vals[set->count++] = val;
    return true;
}

/* With cur just past `[`: is this a literal index past the end of a @safe array? */
static bool literal_index_out_of_bounds(UComp *c, bool is_safe, int64_t len) {
    if (!is_safe || len <= 0 || c->cur.kind != UTOK_INT || c->cur.ival < len) return false;
    size_t sp = c->pos; int sl = c->line; UToken st = c->cur;
    next_tok(c);
    bool whole_index = (c->cur.kind == UTOK_RBRACK);
    c->pos = sp; c->line = sl; c->cur = st;
    return whole_index;
}

/* @safe fns may only dereference memory the compiler knows the extent of: typed arrays
 * (bounds-checked) and structs. A struct-typed variable may therefore only receive another
 * variable of the same struct type or a buffer large enough to hold one, never an
 * arbitrary integer. */
static bool token_continues_operand(UTokKind k) {
    return k == UTOK_LPAREN || k == UTOK_LBRACK || k == UTOK_DOT || k == UTOK_ARROW ||
           (k >= UTOK_EQEQ && k <= UTOK_USHR); /* binary operators */
}

/* Can the variable `name` stand for a `sidx` struct: one of that type, or a stack array or
 * (non-extern, writable) global buffer of at least its size? */
static bool var_holds_struct(const UComp *c, const char *name, int sidx) {
    int64_t need = c->structs[sidx].total_size;
    int lidx = find_local_idx(c, name);
    if (lidx >= 0) {
        const ULocal *l = &c->locals[lidx];
        if (l->arr_len > 0) return l->arr_struct < 0 && l->arr_len * l->arr_elem_sz >= need;
        return l->struct_idx == sidx;
    }
    int gidx = find_global(c, name);
    if (gidx < 0) return false;
    const UGlobal *g = &c->globals[gidx];
    if (g->struct_idx >= 0) return g->struct_idx == sidx;
    return g->extern_sym < 0 && !g->is_rodata && (int64_t)g->size >= need;
}

/* At the start of an expression: is it a lone variable or embedded struct field chain
 * (`ep->transcript`) that can stand for a `sidx` struct? */
static bool at_lone_struct_var(UComp *c, int sidx) {
    if (c->cur.kind != UTOK_IDENT) return false;
    size_t sp = c->pos; int sl = c->line; UToken st = c->cur;
    bool ok = false;
    next_tok(c);
    if (c->cur.kind != UTOK_ARROW) {
        ok = var_holds_struct(c, st.text, sidx) && !token_continues_operand(c->cur.kind);
    } else {
        int cur_sidx = -1;
        int lidx = find_local_idx(c, st.text);
        if (lidx >= 0) {
            const ULocal *l = &c->locals[lidx];
            if (l->arr_len == 0 && l->struct_idx >= 0) cur_sidx = l->struct_idx;
        } else {
            int gidx = find_global(c, st.text);
            if (gidx >= 0 && !c->globals[gidx].is_rodata && c->globals[gidx].struct_idx >= 0) {
                cur_sidx = c->globals[gidx].struct_idx;
            }
        }
        int64_t need = c->structs[sidx].total_size;
        while (cur_sidx >= 0 && c->cur.kind == UTOK_ARROW) {
            next_tok(c);
            if (c->cur.kind != UTOK_IDENT) { cur_sidx = -1; break; }
            const UStruct *st_def = &c->structs[cur_sidx];
            const UStructField *fld = NULL;
            for (int fi = 0; fi < st_def->field_count; fi++) {
                if (strcmp(st_def->fields[fi].name, c->cur.text) == 0) {
                    fld = &st_def->fields[fi];
                    break;
                }
            }
            if (!fld) { cur_sidx = -1; break; }
            next_tok(c);
            if (c->cur.kind == UTOK_ARROW) {
                cur_sidx = (fld->elem_struct >= 0 && fld->arr_len == 1) ? fld->elem_struct : -1;
            } else {
                if (!token_continues_operand(c->cur.kind)) {
                    ok = (fld->elem_struct == sidx && fld->arr_len == 1) ||
                         (fld->is_array && fld->elem_struct < 0 && (int64_t)fld->size >= need);
                }
                break;
            }
        }
    }
    c->pos = sp; c->line = sl; c->cur = st;
    return ok;
}

/* @safe: reject storing the expression at the current token into a `sidx`-typed variable
 * unless at_lone_struct_var accepts it */
static void require_safe_struct_value(UComp *c, int sidx, const char *var) {
    if (!c->fn_is_safe || sidx < 0 || at_lone_struct_var(c, sidx)) return;
    u_errf(c, "@safe fn cannot make '%s' a '%s' pointer from an arbitrary value "
              "(assign a '%s' variable or a large enough buffer, or mark the function @trusted)",
           var, c->structs[sidx].name, c->structs[sidx].name);
}

/* @safe: a struct-typed parameter is dereferenced by the callee, so its argument must be
 * something `let p: S = ...` would accept (see require_safe_struct_value) */
static void require_safe_struct_argument(UComp *c, const UUserFn *callee, int index) {
    if (!c->fn_is_safe || index >= 16 || !callee->param_struct[index][0]) return;
    const char *type_name = callee->param_struct[index];
    /* A struct defined after this call cannot be the type of any variable here yet */
    int sidx = find_struct(c, type_name);
    if (sidx >= 0 && at_lone_struct_var(c, sidx)) return;
    u_errf(c, "@safe fn cannot pass an arbitrary value as '%s' argument %d of '%s' "
              "(pass a '%s' variable or a large enough buffer, or mark the function @trusted)",
           type_name, index + 1, callee->name, type_name);
}

/* @safe: indexing needs a known length to bounds-check against */
static void require_safe_index(UComp *c, int64_t arr_len) {
    if (c->fn_is_safe && arr_len <= 0) {
        u_err(c, "indexing a pointer of unknown length is not allowed in @safe fn "
                 "(use a typed array, or mark the function @trusted)");
    }
}

/* Negate in unsigned arithmetic: -INT64_MIN is signed-overflow UB, but the literal
 * 9223372036854775808 lexes to INT64_MIN and "-9223372036854775808" must stay INT64_MIN */
static int64_t apply_literal_sign(int64_t literal, bool negative) {
    return negative ? (int64_t)(0u - (uint64_t)literal) : literal;
}

/* Global (.bss) sizes: negative sizes would wrap to huge size_t values, and every global
 * is reached with RIP-relative disp32 addressing, so the whole .bss must stay well under 2 GB */
static bool global_size_is_valid(UComp *c, int64_t size) {
    if (size < 0 || size > U_MAX_BSS_BYTES || (int64_t)c->bss_len > U_MAX_BSS_BYTES - size) {
        u_err(c, "global too large (total .bss is limited to 1 GB)");
        return false;
    }
    return true;
}

/* Parse a compile-time size expression: int literal, const name, or sizeof(Struct) */
static int64_t parse_const_size(UComp *c) {
    if (c->cur.kind == UTOK_IDENT && strcmp(c->cur.text, "sizeof") == 0) {
        next_tok(c);
        expect_tok(c, UTOK_LPAREN, "expected '(' after sizeof");
        int sidx = find_struct(c, c->cur.text);
        if (sidx < 0) { u_err(c, "unknown struct in sizeof()"); return 8; }
        next_tok(c);
        expect_tok(c, UTOK_RPAREN, "expected ')'");
        return c->structs[sidx].total_size;
    }
    if (c->cur.kind == UTOK_IDENT) {
        int cidx = find_const(c, c->cur.text);
        if (cidx < 0) { u_err(c, "unknown constant in size"); return 8; }
        int64_t v = c->consts[cidx].val;
        next_tok(c);
        return v;
    }
    int64_t v = c->cur.ival;
    expect_tok(c, UTOK_INT, "expected integer size");
    return v;
}

/* Helper: resolve primitive or struct element type size & struct_idx */
static void parse_elem_type(UComp *c, int *out_sz, int *out_align, int *out_sidx,
                            UValKind *out_kind, bool *out_signed) {
    *out_sidx = -1;
    /* Floats, i64 and 1-2 byte ints are evidently what they say; 4-byte ints, u64 and
     * ptr members often carry other bits */
    *out_kind = VK_RAW;
    if (out_signed) *out_signed = false;
    if (strcmp(c->cur.text, "u8") == 0) { *out_sz = 1; *out_align = 1; *out_kind = VK_INT; }
    else if (strcmp(c->cur.text, "i8") == 0) { *out_sz = 1; *out_align = 1; *out_kind = VK_INT; if (out_signed) *out_signed = true; }
    else if (strcmp(c->cur.text, "u16") == 0) { *out_sz = 2; *out_align = 2; *out_kind = VK_INT; }
    else if (strcmp(c->cur.text, "i16") == 0) { *out_sz = 2; *out_align = 2; *out_kind = VK_INT; if (out_signed) *out_signed = true; }
    else if (strcmp(c->cur.text, "u32") == 0) { *out_sz = 4; *out_align = 4; }
    else if (strcmp(c->cur.text, "i32") == 0) { *out_sz = 4; *out_align = 4; if (out_signed) *out_signed = true; }
    else if (strcmp(c->cur.text, "f32") == 0) { *out_sz = 4; *out_align = 4; *out_kind = VK_F32; }
    else if (strcmp(c->cur.text, "f64") == 0) { *out_sz = 8; *out_align = 8; *out_kind = VK_F64; }
    else if (strcmp(c->cur.text, "i64") == 0) { *out_sz = 8; *out_align = 8; *out_kind = VK_INT; }
    else if (strcmp(c->cur.text, "u64") == 0 || strcmp(c->cur.text, "ptr") == 0) { *out_sz = 8; *out_align = 8; }
    else {
        int sidx = find_struct(c, c->cur.text);
        if (sidx >= 0 && !c->structs[sidx].is_complete) {
            /* Its size is not known yet (e.g. `struct Node { next: Node }`), so an
             * embedded copy would get size 0 and writes would land outside it. */
            u_err(c, "struct cannot contain itself by value (use a ptr field)");
            *out_sz = 8; *out_align = 8;
        } else if (sidx >= 0) {
            *out_sidx = sidx;
            *out_sz = c->structs[sidx].total_size;
            *out_align = c->structs[sidx].align;
        } else {
            u_err(c, "unknown type name");
            *out_sz = 8; *out_align = 8;
        }
    }
    next_tok(c);
}

/* Load/store local (from pinned register or [rbp - saved_bytes - slot*8]) */
static void emit_load_local(UComp *c, int lidx) {
    const ULocal *l = &c->locals[lidx];
    if (l->reg >= 0) {
        emit_mov_rr(c, GPR_RAX, l->reg);
    } else {
        int32_t off = local_rbp_offset(c, l->slot);
        emit_b(c, 0x48); emit_b(c, 0x8B); emit_b(c, 0x85);
        emit_u32(c, (uint32_t)off);
    }
}

static void emit_store_local(UComp *c, int lidx) {
    const ULocal *l = &c->locals[lidx];
    if (l->reg >= 0) {
        emit_mov_rr(c, l->reg, GPR_RAX);
    } else {
        int32_t off = local_rbp_offset(c, l->slot);
        emit_b(c, 0x48); emit_b(c, 0x89); emit_b(c, 0x85);
        emit_u32(c, (uint32_t)off);
    }
}

static void emit_mov_rax_imm64(UComp *c, int64_t val) {
    if (val == 0) {
        emit_b(c, 0x31); emit_b(c, 0xC0); /* xor eax, eax */
    } else if (val >= 0 && val <= 0xFFFFFFFFLL) {
        emit_b(c, 0xB8); emit_u32(c, (uint32_t)val); /* mov eax, imm32 (zero-extends to rax) */
    } else {
        emit_b(c, 0x48); emit_b(c, 0xB8); emit_u64(c, (uint64_t)val);
    }
}

static void require_unsafe(UComp *c, const char *op) {
    if (c->fn_is_safe) {
        char msg[128];
        snprintf(msg, sizeof(msg), "unsafe operation '%s' not allowed in @safe fn", op);
        u_err(c, msg);
    }
}

static void require_sse(UComp *c, const char *op) {
    if (c->no_sse) {
        char msg[128];
        snprintf(msg, sizeof(msg), "floating-point/SSE operation '%s' forbidden under --no-sse", op);
        u_err(c, msg);
    }
}

static void emit_ret_or_thunk(UComp *c) {
    if (c->return_thunk) {
        int tidx = find_or_add_func(c, "__x86_return_thunk", true);
        emit_b(c, 0xE9); /* jmp __x86_return_thunk (SRSO / Retbleed Safe RET) */
        add_reloc(c, c->text_len, tidx, R_X86_64_PLT32, -4);
        emit_u32(c, 0);
    } else {
        emit_b(c, 0xC3); /* ret */
    }
}

/* Win64 epilogue in the form the Windows unwinder recognises (lea rsp, [rbp+0]; pop
 * rbp; ret): the callee-saved registers were stored with movs, so they are reloaded
 * with movs before it. */
static void emit_win64_epilogue_tail(UComp *c) {
    for (int i = c->fn_callee_saved - 1; i >= 0; i--) {
        int r = PINNED_LOCAL_REGS[i];
        int32_t off = -8 * (i + 1);
        emit_rex(c, 1, r >> 3, 0, 0);                             /* mov r, [rbp + off] */
        emit_b(c, 0x8B); emit_b(c, (uint8_t)(0x45 | ((r & 7) << 3))); emit_b(c, (uint8_t)(int8_t)off);
        note_unwind(c, LAT_UNWIND_RESTORE_REG, r, off);
    }
    emit_b(c, 0x48); emit_b(c, 0x8D); emit_b(c, 0x65); emit_b(c, 0x00); /* lea rsp, [rbp+0] */
    note_unwind(c, LAT_UNWIND_SP_FROM_FRAME, GPR_RSP, 0);
}

static void emit_epilogue(UComp *c) {
    if (c->fn_no_frame) {
        emit_ret_or_thunk(c);
        return;
    }
    note_unwind(c, LAT_UNWIND_EPILOGUE_BEGIN, LAT_UNWIND_NO_REG, 0);
    if (c->win64) {
        emit_win64_epilogue_tail(c);
    } else {
        int saved_bytes = c->fn_callee_saved * 8;
        if (saved_bytes == 0) {
            emit_b(c, 0x48); emit_b(c, 0x89); emit_b(c, 0xEC); /* mov rsp, rbp */
        } else {
            emit_b(c, 0x48); emit_b(c, 0x8D); emit_b(c, 0x65); emit_b(c, (uint8_t)(int8_t)-saved_bytes);
        }
        note_unwind(c, LAT_UNWIND_SP_FROM_FRAME, GPR_RSP, -saved_bytes);
        for (int i = c->fn_callee_saved - 1; i >= 0; i--) {
            int r = PINNED_LOCAL_REGS[i];
            if (r >= 8) emit_b(c, 0x41);
            emit_b(c, (uint8_t)(0x58 + (r & 7)));
            note_unwind(c, LAT_UNWIND_POP, r, 0);
        }
    }
    emit_b(c, 0x5D); /* pop rbp */
    note_unwind(c, LAT_UNWIND_POP, GPR_RBP, 0);
    emit_ret_or_thunk(c);
    note_unwind(c, LAT_UNWIND_EPILOGUE_END, LAT_UNWIND_NO_REG, 0);
}

static void record_plane12_segment(UComp *c, int src_line) {
    if (c->plane12_seg_count >= c->plane12_seg_cap) {
        c->plane12_seg_cap = c->plane12_seg_cap ? c->plane12_seg_cap * 2 : 16;
        c->plane12_segs = (UPlane12Segment *)realloc(c->plane12_segs,
                                                     (size_t)c->plane12_seg_cap * sizeof(UPlane12Segment));
    }
    UPlane12Segment *seg = &c->plane12_segs[c->plane12_seg_count++];
    seg->buf_line = c->plane12_lines + 1;
    seg->src_line = src_line;
    seg->file = strdup(c->cur_file);
}

/*
 * Append a Plane 1/2 source chunk (table/kernel/plan) for unified lowering.
 * Items from every file land in one buffer parsed after Plane 0, so each chunk is
 * recorded as a segment for mapping diagnostics back, and its first line is indented
 * by the keyword's original column so reported columns match the source too.
 */
static void append_plane12(UComp *c, const char *start, size_t len, int src_line, size_t src_col) {
    record_plane12_segment(c, src_line);
    size_t need = src_col + len + 2;
    if (c->plane12_len + need > c->plane12_cap) {
        c->plane12_cap = c->plane12_cap ? c->plane12_cap * 2 : 4096;
        while (c->plane12_cap < c->plane12_len + need) c->plane12_cap *= 2;
        c->plane12_src = (char *)realloc(c->plane12_src, c->plane12_cap);
    }
    memset(c->plane12_src + c->plane12_len, ' ', src_col);
    c->plane12_len += src_col;
    memcpy(c->plane12_src + c->plane12_len, start, len);
    c->plane12_len += len;
    c->plane12_src[c->plane12_len++] = '\n';
    c->plane12_src[c->plane12_len] = '\0';
    for (size_t i = 0; i < len; i++) {
        if (start[i] == '\n') c->plane12_lines++;
    }
    c->plane12_lines++;
}

/* Report a Plane 1/2 diagnostic at the file and line the offending item came from */
static void report_plane12_diag(const UComp *c, const char *main_path, const LatDiag *d) {
    const UPlane12Segment *seg = NULL;
    for (int i = 0; i < c->plane12_seg_count && c->plane12_segs[i].buf_line <= d->line; i++) {
        seg = &c->plane12_segs[i];
    }
    if (!seg) {
        fprintf(stderr, "%s: error: %s\n", main_path, d->message);
        return;
    }
    fprintf(stderr, "%s:%d:%d: error: %s\n", seg->file,
            seg->src_line + (d->line - seg->buf_line), d->col, d->message);
}

static void free_plane12_segments(UComp *c) {
    for (int i = 0; i < c->plane12_seg_count; i++) free(c->plane12_segs[i].file);
    free(c->plane12_segs);
    c->plane12_segs = NULL;
    c->plane12_seg_count = 0;
}

/* Lexer */

/* Lexical errors do not depend on which backend is lowering the function, so
 * they must survive the IR attempt's error reset (otherwise the direct-path
 * re-parse reports the same error a second time). */
static void u_lex_err(UComp *c, const char *msg) {
    u_err(c, msg);
    c->lex_err = true;
}

static void skip_ws(UComp *c) {
    for (;;) {
        char ch = c->src[c->pos];
        if (ch == ' ' || ch == '\t' || ch == '\r' || ch == ';') {
            c->pos++;
        } else if (ch == '\n') {
            c->pos++;
            c->line++;
        } else if (ch == '#' || (ch == '/' && c->src[c->pos + 1] == '/')) {
            while (c->src[c->pos] && c->src[c->pos] != '\n') c->pos++;
        } else {
            break;
        }
    }
}

static int hex_digit_value(char d) {
    if (d >= '0' && d <= '9') return d - '0';
    if (d >= 'a' && d <= 'f') return d - 'a' + 10;
    if (d >= 'A' && d <= 'F') return d - 'A' + 10;
    return -1;
}

/* After a backslash: \n \t \r \\ \' \", \xHH (two hex digits) and octal \o, \oo, \ooo
 * (so \0 is NUL). Anything else is an error rather than standing for itself. */
static char read_escape(UComp *c) {
    if (!c->src[c->pos]) { u_lex_err(c, "unterminated escape sequence"); return '\0'; }
    char ch = c->src[c->pos++];
    if (ch == 'n') return '\n';
    if (ch == 't') return '\t';
    if (ch == 'r') return '\r';
    if (ch == '\\') return '\\';
    if (ch == '\'') return '\'';
    if (ch == '"') return '"';
    if (ch == 'x') {
        int hi = hex_digit_value(c->src[c->pos]);
        int lo = (hi >= 0) ? hex_digit_value(c->src[c->pos + 1]) : -1;
        if (lo < 0) { u_lex_err(c, "\\x escape needs two hex digits"); return '\0'; }
        c->pos += 2;
        return (char)(hi * 16 + lo);
    }
    if (ch >= '0' && ch <= '7') {
        int val = ch - '0';
        for (int i = 0; i < 2 && c->src[c->pos] >= '0' && c->src[c->pos] <= '7'; i++) {
            val = val * 8 + (c->src[c->pos++] - '0');
        }
        if (val > 255) { u_lex_err(c, "octal escape is larger than \\377"); return '\0'; }
        return (char)val;
    }
    char msg[64];
    snprintf(msg, sizeof(msg), "unknown escape sequence '\\%c'", ch);
    u_lex_err(c, msg);
    return '\0';
}

/* A number running into identifier characters (`12abc`, `0x`, `1_000`) is one malformed
 * token. It is not a lexer error because table/kernel/plan bodies, which this lexer only
 * skips over, accept spellings such as `1e-6`. */
static bool lex_bad_number(UComp *c, size_t start, bool has_digits) {
    if (has_digits && !isalnum((unsigned char)c->src[c->pos]) && c->src[c->pos] != '_') return false;
    while (isalnum((unsigned char)c->src[c->pos]) || c->src[c->pos] == '_') c->pos++;
    size_t len = c->pos - start;
    if (len > sizeof(c->cur.text) - 1) len = sizeof(c->cur.text) - 1;
    memcpy(c->cur.text, c->src + start, len);
    c->cur.text[len] = '\0';
    c->cur.kind = UTOK_BAD_NUMBER;
    return true;
}

static void next_tok(UComp *c) {
    skip_ws(c);
    UToken *t = &c->cur;
    t->text[0] = '\0';
    t->ival = 0;
    t->fval = 0.0f;
    t->is_hex = false;
    t->line = c->line;

    char ch = c->src[c->pos];
    if (ch == '\0') { t->kind = UTOK_EOF; return; }

    if (isalpha((unsigned char)ch) || ch == '_') {
        size_t n = 0;
        while (isalnum((unsigned char)c->src[c->pos]) || c->src[c->pos] == '_') {
            if (n < 255) t->text[n++] = c->src[c->pos];
            c->pos++;
        }
        t->text[n] = '\0';
        t->kind = UTOK_IDENT;
        /* Symbol tables store names in char[64] (copy_str64); a longer name would be
         * silently truncated and could collide with a different identifier. */
        if (n > U_MAX_IDENT_LEN) u_lex_err(c, "identifier longer than 63 characters");
        return;
    }

    if (isdigit((unsigned char)ch)) {
        size_t number_start = c->pos;
        if (ch == '0' && (c->src[c->pos + 1] == 'x' || c->src[c->pos + 1] == 'X')) {
            /* Accumulate unsigned: literals up to 0xFFFFFFFFFFFFFFFF are valid bit patterns */
            uint64_t val = 0;
            int digits = 0;
            c->pos += 2;
            size_t first_digit = c->pos;
            while (isxdigit((unsigned char)c->src[c->pos])) {
                char d = c->src[c->pos++];
                int v = (d >= '0' && d <= '9') ? (d - '0') :
                        (d >= 'a' && d <= 'f') ? (d - 'a' + 10) : (d - 'A' + 10);
                val = (val << 4) | (uint64_t)v;
                if (digits > 0 || v != 0) digits++; /* leading zeros never overflow */
            }
            if (digits > 16) u_lex_err(c, "hex integer literal does not fit in 64 bits");
            t->ival = (int64_t)val;
            t->is_hex = true;
            t->kind = UTOK_INT;
            lex_bad_number(c, number_start, c->pos > first_digit);
            return;
        }
        const char *start = c->src + c->pos;
        size_t p = c->pos;
        bool is_flt = false;
        while (isdigit((unsigned char)c->src[p])) p++;
        if (c->src[p] == '.' && isdigit((unsigned char)c->src[p + 1])) {
            is_flt = true;
            p++;
            while (isdigit((unsigned char)c->src[p])) p++;
        }
        if (is_flt) {
            char *end = NULL;
            t->dval = strtod(start, NULL);
            t->fval = strtof(start, &end);
            uint32_t bits;
            memcpy(&bits, &t->fval, 4);
            t->ival = (int64_t)bits;
            c->pos = (size_t)(end - c->src);
            t->kind = UTOK_FLOAT;
            lex_bad_number(c, number_start, true);
            return;
        }
        uint64_t val = 0;
        bool overflow = false;
        while (isdigit((unsigned char)c->src[c->pos])) {
            uint64_t d = (uint64_t)(c->src[c->pos++] - '0');
            if (val > (UINT64_MAX - d) / 10) overflow = true;
            val = val * 10 + d;
        }
        if (overflow) u_lex_err(c, "integer literal does not fit in 64 bits");
        t->ival = (int64_t)val; /* 2^63..2^64-1 wrap to their two's-complement bit pattern */
        t->kind = UTOK_INT;
        lex_bad_number(c, number_start, true);
        return;
    }

    if (ch == '\'') {
        c->pos++;
        if (!c->src[c->pos]) { u_lex_err(c, "unterminated character literal"); t->kind = UTOK_EOF; return; }
        char v = (c->src[c->pos] == '\\') ? (c->pos++, read_escape(c)) : c->src[c->pos++];
        if (c->src[c->pos] == '\'') c->pos++;
        else u_lex_err(c, "unterminated character literal");
        t->ival = (unsigned char)v;
        t->kind = UTOK_INT;
        return;
    }

    if (ch == '"') {
        c->pos++;
        size_t n = 0;
        bool truncated = false;
        while (c->src[c->pos] && c->src[c->pos] != '"') {
            char v = (c->src[c->pos] == '\\') ? (c->pos++, read_escape(c)) : c->src[c->pos++];
            if (n < 255) t->text[n++] = v;
            else truncated = true;
        }
        if (c->src[c->pos] == '"') c->pos++;
        else u_lex_err(c, "unterminated string literal");
        if (truncated) u_lex_err(c, "string literal exceeds maximum length (255)");
        t->text[n] = '\0';
        t->ival = (int64_t)n;
        t->kind = UTOK_STR;
        return;
    }

    c->pos++;
    char nx = c->src[c->pos];
    switch (ch) {
        case '{': t->kind = UTOK_LBRACE; return;
        case '}': t->kind = UTOK_RBRACE; return;
        case '(': t->kind = UTOK_LPAREN; return;
        case ')': t->kind = UTOK_RPAREN; return;
        case '[': t->kind = UTOK_LBRACK; return;
        case ']': t->kind = UTOK_RBRACK; return;
        case ':': t->kind = UTOK_COLON;  return;
        case ',': t->kind = UTOK_COMMA;  return;
        case '.': t->kind = UTOK_DOT;    return;
        case '+': t->kind = UTOK_PLUS;   return;
        case '*': t->kind = UTOK_STAR;   return;
        case '/': t->kind = UTOK_SLASH;  return;
        case '%': t->kind = UTOK_MOD;    return;
        case '^': t->kind = UTOK_CARET;  return;
        case '~': t->kind = UTOK_TILDE;  return;
        case '@': t->kind = UTOK_AT;     return;
        case '-':
            if (nx == '>') { c->pos++; t->kind = UTOK_ARROW; }
            else t->kind = UTOK_MINUS;
            return;
        case '=':
            if (nx == '=') { c->pos++; t->kind = UTOK_EQEQ; }
            else t->kind = UTOK_EQ;
            return;
        case '!':
            if (nx == '=') { c->pos++; t->kind = UTOK_NE; }
            else t->kind = UTOK_BANG;
            return;
        case '<':
            if (nx == '=') { c->pos++; t->kind = UTOK_LE; }
            else if (nx == '<') { c->pos++; t->kind = UTOK_SHL; }
            else t->kind = UTOK_LT;
            return;
        case '>':
            if (nx == '=') { c->pos++; t->kind = UTOK_GE; }
            else if (nx == '>') {
                c->pos++;
                if (c->src[c->pos] == '>') { c->pos++; t->kind = UTOK_USHR; }
                else t->kind = UTOK_SHR;
            }
            else t->kind = UTOK_GT;
            return;
        case '&':
            if (nx == '&') { c->pos++; t->kind = UTOK_AMPAMP; }
            else t->kind = UTOK_AMP;
            return;
        case '|':
            if (nx == '|') { c->pos++; t->kind = UTOK_PIPEPIPE; }
            else t->kind = UTOK_PIPE;
            return;
        default:
            u_lex_err(c, "unexpected character");
            t->kind = UTOK_EOF;
            return;
    }
}

static bool accept_kw(UComp *c, const char *kw) {
    if (c->cur.kind == UTOK_IDENT && strcmp(c->cur.text, kw) == 0) {
        next_tok(c);
        return true;
    }
    return false;
}

static void expect_tok(UComp *c, UTokKind k, const char *msg) {
    if (c->cur.kind != k) u_err(c, msg);
    else next_tok(c);
}

/* `-> i32` etc. on an extern fn: the width to extend rax from, or URET_FULL */
static URetWidth parse_ret_width(const char *type_name) {
    if (strcmp(type_name, "i32") == 0) return URET_I32;
    if (strcmp(type_name, "u32") == 0) return URET_U32;
    if (strcmp(type_name, "i16") == 0) return URET_I16;
    if (strcmp(type_name, "u16") == 0) return URET_U16;
    if (strcmp(type_name, "i8") == 0) return URET_I8;
    if (strcmp(type_name, "u8") == 0 || strcmp(type_name, "bool") == 0) return URET_U8;
    return URET_FULL;
}

/* Sign/zero-extend a narrow integer return value in rax to 64 bits */
static void emit_extend_ret(UComp *c, URetWidth w) {
    switch (w) {
    case URET_I32: emit_b(c, 0x48); emit_b(c, 0x63); emit_b(c, 0xC0); break;                   /* movsxd rax, eax */
    case URET_U32: emit_b(c, 0x89); emit_b(c, 0xC0); break;                                    /* mov eax, eax */
    case URET_I16: emit_b(c, 0x48); emit_b(c, 0x0F); emit_b(c, 0xBF); emit_b(c, 0xC0); break; /* movsx rax, ax */
    case URET_U16: emit_b(c, 0x0F); emit_b(c, 0xB7); emit_b(c, 0xC0); break;                   /* movzx eax, ax */
    case URET_I8:  emit_b(c, 0x48); emit_b(c, 0x0F); emit_b(c, 0xBE); emit_b(c, 0xC0); break; /* movsx rax, al */
    case URET_U8:  emit_b(c, 0x0F); emit_b(c, 0xB6); emit_b(c, 0xC0); break;                   /* movzx eax, al */
    case URET_FULL: break;
    }
}

static void require_sse(UComp *c, const char *op);
static void emit_call_unextended(UComp *c, const char *name, int nargs, uint32_t double_mask);

/* Emit a call, then normalize a narrow integer return to a full 64-bit value.
 * Bit k of `double_mask` marks variadic argument k as an f64 (passed in XMM). */
static void emit_call(UComp *c, const char *name, int nargs, uint32_t double_mask) {
    emit_call_unextended(c, name, nargs, double_mask);
    int fidx = find_or_add_func(c, name, true);
    emit_extend_ret(c, c->func_sigs[fidx].ret_width);
}

/* Emit a call supporting SysV AMD64 (int + XMM floats + small structs by value + >6 args)
 * AND Win64 ABI (rcx/rdx/r8/r9 + xmm0..xmm3 + 32-byte shadow space). */
static bool call_uses_sse(const UFuncSig *sig, int nargs, uint32_t double_mask) {
    if (double_mask != 0 || sig->ret_kind == UARG_F32 || sig->ret_kind == UARG_F64) return true;
    for (int i = 0; sig->has_sig && i < nargs && i < sig->param_count; i++) {
        if (sig->param_kinds[i] != UARG_I64 && sig->param_kinds[i] != UARG_VAL_I64X2) return true;
    }
    return false;
}

static void emit_call_unextended(UComp *c, const char *name, int nargs, uint32_t double_mask) {
    int fidx = find_or_add_func(c, name, true);
    c->func_sigs[fidx].called = true;
    const UFuncSig *sig = &c->func_sigs[fidx];

    if (sig->has_sig && ((!sig->is_variadic && nargs != sig->param_count) ||
                         (sig->is_variadic && nargs < sig->param_count))) {
        u_err(c, "wrong argument count in function call");
        return;
    }
    if (call_uses_sse(sig, nargs, double_mask)) require_sse(c, name);

    /* Check if this call needs typed float/byval XMM marshaling or Win64 ABI */
    bool needs_typed = c->win64 || sig->ret_kind != UARG_I64 || double_mask != 0;
    if (!needs_typed && sig->has_sig) {
        for (int i = 0; i < nargs && i < sig->param_count; i++) {
            if (sig->param_kinds[i] != UARG_I64) { needs_typed = true; break; }
        }
    }

    if (needs_typed) {
        /* All `nargs` evaluated args sit on stack: arg_k is at [rsp + (nargs - 1 - k)*8] */
        int gpr_i = 0;
        int xmm_i = 0;
        int overflow_args[32];
        int overflow_cnt = 0;
        const int sysv_gprs[6] = { GPR_RDI, GPR_RSI, GPR_RDX, GPR_RCX, GPR_R8, GPR_R9 };
        const int win_gprs[4]  = { GPR_RCX, GPR_RDX, GPR_R8, GPR_R9 };

        for (int k = 0; k < nargs; k++) {
            UArgKind ak = (sig->has_sig && k < sig->param_count) ? sig->param_kinds[k] : UARG_I64;
            bool is_variadic_double = k < 32 && ((double_mask >> k) & 1);
            if (is_variadic_double) ak = UARG_F64;
            int32_t disp = (nargs - 1 - k) * 8;

            if (c->win64) {
                /* Win64: positional slots 0..3 in rcx/rdx/r8/r9 or xmm0..xmm3 */
                if (k < 4) {
                    if (ak == UARG_F32 || ak == UARG_F64) {
                        /* movq xmmK, [rsp + disp32] */
                        emit_b(c, 0xF3); emit_b(c, 0x0F); emit_b(c, 0x7E);
                        emit_b(c, (uint8_t)(0x84 | ((k & 7) << 3))); emit_b(c, 0x24);
                        emit_u32(c, (uint32_t)disp);
                        xmm_i++;
                        if (is_variadic_double) {
                            /* Win64 varargs callees read floats from the GPR too */
                            int reg = win_gprs[k];
                            emit_rex(c, 1, reg >> 3, 0, 0);
                            emit_b(c, 0x8B);
                            emit_b(c, (uint8_t)(0x84 | ((reg & 7) << 3))); emit_b(c, 0x24);
                            emit_u32(c, (uint32_t)disp);
                        }
                    } else if (ak == UARG_VAL_F32X2) {
                        /* 8-byte aggregates travel by value in the GPR: the slot holds a
                         * pointer -> mov rax, [rsp + disp32]; mov reg, [rax] */
                        int reg = win_gprs[k];
                        emit_b(c, 0x48); emit_b(c, 0x8B); emit_b(c, 0x84); emit_b(c, 0x24);
                        emit_u32(c, (uint32_t)disp);
                        emit_rex(c, 1, reg >> 3, 0, 0);
                        emit_b(c, 0x8B); emit_b(c, (uint8_t)((reg & 7) << 3));
                    } else {
                        /* Integers, and 16-byte aggregates (passed by reference on Win64) */
                        int reg = win_gprs[k];
                        emit_rex(c, 1, reg >> 3, 0, 0);
                        emit_b(c, 0x8B);
                        emit_b(c, (uint8_t)(0x84 | ((reg & 7) << 3))); emit_b(c, 0x24);
                        emit_u32(c, (uint32_t)disp);
                    }
                } else if (overflow_cnt < 32) {
                    /* A negative entry pushes the 8 bytes the slot points at (by-value f32x2) */
                    overflow_args[overflow_cnt++] = (ak == UARG_VAL_F32X2) ? -(k + 1) : k;
                } else {
                    u_err(c, "too many stack overflow arguments");
                }
            } else {
                /* System V AMD64: separate GPR (rdi..r9) and XMM (xmm0..xmm7) counters + stack overflow */
                if (ak == UARG_F32 || ak == UARG_F64) {
                    if (xmm_i < 8) {
                        /* movq xmmN, [rsp + disp32] */
                        emit_b(c, 0xF3); emit_b(c, 0x0F); emit_b(c, 0x7E);
                        emit_b(c, (uint8_t)(0x84 | ((xmm_i & 7) << 3))); emit_b(c, 0x24);
                        emit_u32(c, (uint32_t)disp);
                        xmm_i++;
                    } else if (overflow_cnt < 32) {
                        overflow_args[overflow_cnt++] = k;
                    } else {
                        u_err(c, "too many stack overflow arguments");
                    }
                } else if (ak == UARG_VAL_F32X2) {
                    if (xmm_i >= 8) { u_err(c, "too many XMM arguments for val_f32x2"); break; }
                    /* Pointer to 8-byte float pair -> mov rax, [rsp+disp]; movq xmmN, [rax] */
                    emit_b(c, 0x48); emit_b(c, 0x8B); emit_b(c, 0x84); emit_b(c, 0x24);
                    emit_u32(c, (uint32_t)disp);
                    emit_b(c, 0xF3); emit_b(c, 0x0F); emit_b(c, 0x7E);
                    emit_b(c, (uint8_t)((xmm_i & 7) << 3)); /* [rax] */
                    xmm_i++;
                } else if (ak == UARG_VAL_F32X4) {
                    if (xmm_i + 2 > 8) { u_err(c, "too many XMM arguments for val_f32x4"); break; }
                    /* Pointer to 16-byte float quad (SDL_FRect) -> xmmN = [rax], xmmN+1 = [rax+8] */
                    emit_b(c, 0x48); emit_b(c, 0x8B); emit_b(c, 0x84); emit_b(c, 0x24);
                    emit_u32(c, (uint32_t)disp);
                    emit_b(c, 0xF3); emit_b(c, 0x0F); emit_b(c, 0x7E);
                    emit_b(c, (uint8_t)((xmm_i & 7) << 3));
                    xmm_i++;
                    emit_b(c, 0xF3); emit_b(c, 0x0F); emit_b(c, 0x7E);
                    emit_b(c, (uint8_t)(0x40 | ((xmm_i & 7) << 3))); emit_b(c, 0x08);
                    xmm_i++;
                } else if (ak == UARG_VAL_I64X2) {
                    if (gpr_i + 2 <= 6) {
                        /* Pointer to 16-byte int pair -> 2 GPRs */
                        emit_b(c, 0x48); emit_b(c, 0x8B); emit_b(c, 0x84); emit_b(c, 0x24);
                        emit_u32(c, (uint32_t)disp);
                        int r0 = sysv_gprs[gpr_i++], r1 = sysv_gprs[gpr_i++];
                        emit_rex(c, 1, r0 >> 3, 0, 0); emit_b(c, 0x8B); emit_b(c, (uint8_t)((r0 & 7) << 3));
                        emit_rex(c, 1, r1 >> 3, 0, 0); emit_b(c, 0x8B);
                        emit_b(c, (uint8_t)(0x40 | ((r1 & 7) << 3))); emit_b(c, 0x08);
                    } else if (overflow_cnt + 2 <= 32) {
                        /* SysV AMD64: 16-byte aggregate that doesn't fit in remaining GPRs goes entirely on stack */
                        overflow_args[overflow_cnt++] = -(k + 1);
                        overflow_args[overflow_cnt++] = -(k + 1001);
                    } else {
                        u_err(c, "too many stack overflow arguments");
                    }
                } else {
                    if (gpr_i < 6) {
                        int reg = sysv_gprs[gpr_i++];
                        emit_rex(c, 1, reg >> 3, 0, 0);
                        emit_b(c, 0x8B);
                        emit_b(c, (uint8_t)(0x84 | ((reg & 7) << 3))); emit_b(c, 0x24);
                        emit_u32(c, (uint32_t)disp);
                    } else if (overflow_cnt < 32) {
                        overflow_args[overflow_cnt++] = k;
                    } else {
                        u_err(c, "too many stack overflow arguments");
                    }
                }
            }
        }

        int need_pad = ((c->push_depth + overflow_cnt) & 1) ? 1 : 0;
        if (need_pad) {
            emit_b(c, 0x48); emit_b(c, 0x83); emit_b(c, 0xEC); emit_b(c, 0x08);
        }
        /* Push overflow args right-to-left via r10 so 7th+ GPR / 9th+ XMM / spilled aggregates reach callee! */
        for (int m = overflow_cnt - 1; m >= 0; m--) {
            int entry = overflow_args[m];
            int pushed_so_far = (overflow_cnt - 1 - m) + need_pad;
            if (entry >= 0) {
                int k = entry;
                int32_t disp = (nargs - 1 - k + pushed_so_far) * 8;
                emit_rex(c, 1, 1, 0, 0); /* mov r10, [rsp + disp32] */
                emit_b(c, 0x8B); emit_b(c, 0x94); emit_b(c, 0x24); emit_u32(c, (uint32_t)disp);
                emit_b(c, 0x41); emit_b(c, 0x52); /* push r10 */
            } else {
                int is_hi = (entry <= -1001) ? 1 : 0;
                int k = is_hi ? (-entry - 1001) : (-entry - 1);
                int32_t disp = (nargs - 1 - k + pushed_so_far) * 8;
                emit_rex(c, 1, 1, 0, 0); /* mov r10, [rsp + disp32] */
                emit_b(c, 0x8B); emit_b(c, 0x94); emit_b(c, 0x24); emit_u32(c, (uint32_t)disp);
                emit_rex(c, 1, 1, 0, 1); emit_b(c, 0x8B); /* mov r10, [r10 + 0 or 8] */
                if (is_hi) { emit_b(c, 0x52); emit_b(c, 0x08); }
                else { emit_b(c, 0x12); }
                emit_b(c, 0x41); emit_b(c, 0x52); /* push r10 */
            }
        }
        int shadow_sub = c->win64 ? 32 : 0;
        if (shadow_sub > 0) {
            emit_b(c, 0x48); emit_b(c, 0x83); emit_b(c, 0xEC); emit_b(c, (uint8_t)shadow_sub);
        }
        /* Set al = number of XMM args for SysV variadics */
        emit_b(c, 0xB8); emit_u32(c, (uint32_t)xmm_i);
        emit_b(c, 0xE8);
        add_reloc(c, c->text_len, fidx, R_X86_64_PLT32, -4);
        emit_u32(c, 0);

        int32_t total_clean = shadow_sub + (overflow_cnt + need_pad + nargs) * 8;
        if (total_clean > 0) {
            emit_b(c, 0x48); emit_b(c, 0x81); emit_b(c, 0xC4); emit_u32(c, (uint32_t)total_clean);
        }
        c->push_depth -= nargs;

        /* Move float return value from xmm0 into rax */
        if (sig->ret_kind == UARG_F32) {
            emit_b(c, 0x66); emit_b(c, 0x0F); emit_b(c, 0x7E); emit_b(c, 0xC0); /* movd eax, xmm0 */
        } else if (sig->ret_kind == UARG_F64) {
            emit_b(c, 0x66); emit_b(c, 0x48); emit_b(c, 0x0F); emit_b(c, 0x7E); emit_b(c, 0xC0); /* movq rax, xmm0 */
        }
        return;
    }

    int reg_args = nargs < 6 ? nargs : 6;
    int stack_args = nargs - reg_args;

    if (stack_args == 0) {
        for (int i = reg_args - 1; i >= 0; i--) {
            if (i == 0) emit_pop_reg(c, GPR_RDI);
            else if (i == 1) emit_pop_reg(c, GPR_RSI);
            else if (i == 2) emit_pop_reg(c, GPR_RDX);
            else if (i == 3) emit_pop_reg(c, GPR_RCX);
            else if (i == 4) emit_pop_reg(c, GPR_R8);
            else if (i == 5) emit_pop_reg(c, GPR_R9);
        }
        /* Auto-inline tiny pure straight-line leaf functions (zero call/ret/stack-align!) */
        if (!c->fn_is_leaf && !c->win64 && !c->funcs[fidx].is_extern &&
            c->func_sigs[fidx].can_inline && nargs == c->func_sigs[fidx].inline_nargs) {
            size_t ioff = c->func_sigs[fidx].inline_off;
            size_t ilen = c->func_sigs[fidx].inline_len;
            for (size_t b = 0; b < ilen; b++) emit_b(c, c->text[ioff + b]);
            return;
        }
        bool pad = (c->push_depth & 1) != 0;
        if (pad) { emit_b(c, 0x48); emit_b(c, 0x83); emit_b(c, 0xEC); emit_b(c, 0x08); }
        emit_b(c, 0x31); emit_b(c, 0xC0); /* xor eax, eax */
        emit_b(c, 0xE8);
        add_reloc(c, c->text_len, fidx, R_X86_64_PLT32, -4);
        emit_u32(c, 0);
        if (pad) { emit_b(c, 0x48); emit_b(c, 0x83); emit_b(c, 0xC4); emit_b(c, 0x08); }
        return;
    }

    int need_pad = ((c->push_depth + stack_args) & 1) != 0 ? 1 : 0;
    int temp_bytes = (stack_args + need_pad) * 8;
    const int arg_regs[6] = { GPR_RDI, GPR_RSI, GPR_RDX, GPR_RCX, GPR_R8, GPR_R9 };
    for (int i = 0; i < 6; i++) {
        int32_t disp = (nargs - 1 - i) * 8;
        emit_rex(c, 1, arg_regs[i] >> 3, 0, 0);
        emit_b(c, 0x8B);
        emit_b(c, (uint8_t)(0x84 | ((arg_regs[i] & 7) << 3)));
        emit_b(c, 0x24);
        emit_u32(c, (uint32_t)disp);
    }
    if (need_pad) { emit_b(c, 0x48); emit_b(c, 0x83); emit_b(c, 0xEC); emit_b(c, 0x08); }
    for (int k = nargs - 1; k >= 6; k--) {
        int pushed_so_far = (nargs - 1 - k) + need_pad;
        int32_t disp = (nargs - 1 - k + pushed_so_far) * 8;
        emit_rex(c, 1, 1, 0, 0);
        emit_b(c, 0x8B); emit_b(c, 0x94); emit_b(c, 0x24); emit_u32(c, (uint32_t)disp);
        emit_b(c, 0x41); emit_b(c, 0x52);
    }
    emit_b(c, 0x31); emit_b(c, 0xC0);
    emit_b(c, 0xE8);
    add_reloc(c, c->text_len, fidx, R_X86_64_PLT32, -4);
    emit_u32(c, 0);

    int32_t total_clean = temp_bytes + nargs * 8;
    emit_b(c, 0x48); emit_b(c, 0x81); emit_b(c, 0xC4); emit_u32(c, (uint32_t)total_clean);
    c->push_depth -= nargs;
}

static void parse_expr(UComp *c);

/* Fast-path check: can the next primary be evaluated without touching the stack? */
static bool try_eval_simple_into_rcx(UComp *c) {
    if (c->cur.kind == UTOK_INT && c->cur.ival >= 0 && c->cur.ival <= 0xFFFFFFFFLL) {
        emit_b(c, 0xB9); emit_u32(c, (uint32_t)c->cur.ival); /* mov ecx, imm32 (zero-extends to rcx) */
        next_tok(c);
        return true;
    }
    if (c->cur.kind == UTOK_IDENT) {
        /* Peek ahead: only simple if NOT followed by '(', '->', or '[' */
        size_t sp = c->pos;
        int sl = c->line;
        UToken st = c->cur;
        char name[64];
        copy_str64(name, c->cur.text);
        next_tok(c);
        if (c->cur.kind != UTOK_LPAREN && c->cur.kind != UTOK_ARROW && c->cur.kind != UTOK_LBRACK) {
            int lidx = find_local_idx(c, name);
            if (lidx >= 0) {
                if (c->locals[lidx].reg >= 0) {
                    emit_mov_rr(c, GPR_RCX, c->locals[lidx].reg);
                } else {
                    int32_t off = local_rbp_offset(c, c->locals[lidx].slot);
                    emit_b(c, 0x48); emit_b(c, 0x8B); emit_b(c, 0x8D);
                    emit_u32(c, (uint32_t)off); /* mov rcx, [rbp + off] */
                }
                return true;
            }
            int cidx = find_const(c, name);
            if (cidx >= 0 && c->consts[cidx].val >= 0 && c->consts[cidx].val <= 0xFFFFFFFFLL) {
                emit_b(c, 0xB9); emit_u32(c, (uint32_t)c->consts[cidx].val);
                return true;
            }
        }
        c->pos = sp; c->line = sl; c->cur = st;
    }
    return false;
}

/* Map code from text_offset onward to (line, file_index); offsets must not decrease.
 * Line 0 is DWARF's "no source line", used for code that is not Plane-0 source. */
static void append_line_entry(UComp *c, size_t text_offset, int line, int file_index) {
    if (line < 0) return;
    /* A row that covered no bytes (statement without code) is superseded by this one */
    if (c->line_count > 0 && c->lines[c->line_count - 1].text_offset == text_offset) c->line_count--;
    if (c->line_count > 0) {
        const LatLineEntry *prev = &c->lines[c->line_count - 1];
        if (prev->line == line && prev->file_index == file_index) return;
    }
    if (c->line_count >= c->line_cap) {
        c->line_cap = c->line_cap ? c->line_cap * 2 : 256;
        c->lines = (LatLineEntry *)realloc(c->lines, (size_t)c->line_cap * sizeof(LatLineEntry));
    }
    c->lines[c->line_count].text_offset = text_offset;
    c->lines[c->line_count].line = line;
    c->lines[c->line_count].file_index = file_index;
    c->line_count++;
}

/* Direct path: the code emitted next comes from the current source line */
static void record_line(UComp *c) {
    if (c->line > 0) append_line_entry(c, c->text_len, c->line, c->cur_file_index);
}

/* Code appended from here on (Plane 1/2 plans) has no Plane-0 source line; without this
 * row it would be attributed to the last function's last statement. */
static void end_plane0_line_coverage(UComp *c) {
    if (c->line_count > 0) append_line_entry(c, c->text_len, 0, 0);
}

/* Hosted runtime failure path: printf("<what> at <file>:<line>\n"); exit(1).
 * The message is printf's format string, so '%' in the file path is doubled.
 * Goes through emit_call so both SysV and Win64 get their ABI (regs, shadow space,
 * alignment). */
static void emit_report_and_exit(UComp *c, const char *what, int line) {
    char escaped_file[2 * sizeof(c->cur_file)];
    size_t n = 0;
    for (const char *p = c->cur_file; *p; p++) {
        if (*p == '%') escaped_file[n++] = '%';
        escaped_file[n++] = *p;
    }
    escaped_file[n] = '\0';
    char msg[sizeof(escaped_file) + 128];
    snprintf(msg, sizeof(msg), "%s at %s:%d\n", what, escaped_file, line);
    size_t ro = add_rodata_str(c, msg, strlen(msg));
    emit_b(c, 0x48); emit_b(c, 0x8D); emit_b(c, 0x05); /* lea rax, [rip + msg] */
    add_reloc(c, c->text_len, -1, R_X86_64_PC32, (int64_t)ro - 4);
    emit_u32(c, 0);
    emit_push_reg(c, GPR_RAX);
    emit_call(c, "printf", 1, 0);
    emit_mov_rax_imm64(c, 1);
    emit_push_reg(c, GPR_RAX);
    emit_call(c, "exit", 1, 0);
}

/* --sanitize: trap if the address in `reg` (GPR_RAX or GPR_RCX) lies in the first page.
 * Checking the whole page rather than just 0 also catches a field or small index off a
 * null base; callers check the base itself before adding a larger offset. */
#define SANITIZE_NULL_PAGE_SIZE 4096
static void emit_null_check_reg(UComp *c, int reg) {
    if (!c->sanitize) return;
    emit_b(c, 0x48); emit_b(c, 0x81); emit_b(c, (uint8_t)(0xF8 | reg)); /* cmp reg, 4096 */
    emit_u32(c, SANITIZE_NULL_PAGE_SIZE);
    emit_b(c, 0x0F); emit_b(c, 0x83);                  /* jae ok */
    size_t jae_off = c->text_len; emit_u32(c, 0);
    if (c->freestanding) {
        emit_b(c, 0x0F); emit_b(c, 0x0B); /* ud2 */
    } else {
        emit_report_and_exit(c, "SANITIZER: NULL POINTER DEREFERENCE", c->line);
    }
    patch_i32(c, jae_off, (int32_t)(c->text_len - (jae_off + 4)));
}

static void emit_null_check(UComp *c) { emit_null_check_reg(c, GPR_RAX); }

static void emit_load_sized_ext(UComp *c, int sz, bool is_signed) {
    emit_null_check(c);
    if (sz == 1) { emit_b(c, 0x48); emit_b(c, 0x0F); emit_b(c, is_signed ? 0xBE : 0xB6); emit_b(c, 0x00); }
    else if (sz == 2) { emit_b(c, 0x48); emit_b(c, 0x0F); emit_b(c, is_signed ? 0xBF : 0xB7); emit_b(c, 0x00); }
    else if (sz == 4) {
        if (is_signed) { emit_b(c, 0x48); emit_b(c, 0x63); emit_b(c, 0x00); } /* movsxd rax, dword [rax] */
        else { emit_b(c, 0x8B); emit_b(c, 0x00); }                             /* mov eax, dword [rax] */
    } else { emit_b(c, 0x48); emit_b(c, 0x8B); emit_b(c, 0x00); }
}

static void emit_load_sized(UComp *c, int sz) { emit_load_sized_ext(c, sz, false); }

static void emit_store_sized(UComp *c, int sz) {
    /* addr in rcx, val in rax */
    emit_null_check_reg(c, GPR_RCX);
    if (sz == 1) { emit_b(c, 0x88); emit_b(c, 0x01); }
    else if (sz == 2) { emit_b(c, 0x66); emit_b(c, 0x89); emit_b(c, 0x01); }
    else if (sz == 4) { emit_b(c, 0x89); emit_b(c, 0x01); }
    else { emit_b(c, 0x48); emit_b(c, 0x89); emit_b(c, 0x01); }
}

/* Emit `rax = base_in_rcx + idx_in_rax * stride` */
static void emit_index_addr(UComp *c, int stride) {
    if (stride == 1) {
        emit_b(c, 0x48); emit_b(c, 0x01); emit_b(c, 0xC8);
    } else if (stride == 2) {
        emit_b(c, 0x48); emit_b(c, 0x8D); emit_b(c, 0x04); emit_b(c, 0x41);
    } else if (stride == 4) {
        emit_b(c, 0x48); emit_b(c, 0x8D); emit_b(c, 0x04); emit_b(c, 0x81);
    } else if (stride == 8) {
        emit_b(c, 0x48); emit_b(c, 0x8D); emit_b(c, 0x04); emit_b(c, 0xC1);
    } else {
        emit_b(c, 0x48); emit_b(c, 0x69); emit_b(c, 0xC0); emit_u32(c, (uint32_t)stride);
        emit_b(c, 0x48); emit_b(c, 0x01); emit_b(c, 0xC8);
    }
}

/* Emit unconditional release-mode bounds check on idx_reg (rax or rcx) inside @safe fn */
static void emit_safe_bounds_check(UComp *c, int idx_reg, int64_t arr_len) {
    if (!c->fn_is_safe || arr_len <= 0 || arr_len > 0x7FFFFFFF) return;
    /* cmp idx_reg, arr_len; jb ok; ud2 */
    emit_rex(c, 1, 0, 0, idx_reg >> 3);
    emit_b(c, 0x81); emit_b(c, (uint8_t)(0xF8 | (idx_reg & 7))); emit_u32(c, (uint32_t)arr_len);
    emit_b(c, 0x0F); emit_b(c, 0x82); emit_u32(c, 2); /* jb +2 (skip 2-byte ud2) */
    emit_b(c, 0x0F); emit_b(c, 0x0B);                 /* ud2 */
}

/* Chained postfix reads: p->field, p->arr[i], p->arr[i]->sub, arr[i] */
static void parse_postfix_read_len(UComp *c, int cur_struct, int cur_elem_sz, int64_t cur_arr_len, bool cur_signed) {
    for (;;) {
        if (c->cur.kind == UTOK_ARROW) {
            next_tok(c);
            if (cur_struct < 0) { u_err(c, "'->' requires typed struct"); return; }
            int fidx = find_struct_field(&c->structs[cur_struct], c->cur.text);
            if (fidx < 0) { u_err(c, "unknown struct field"); return; }
            next_tok(c);
            const UStructField *fld = &c->structs[cur_struct].fields[fidx];
            if (fld->offset > 0) {
                emit_null_check(c); /* the base, before the offset hides a null pointer */
                emit_b(c, 0x48); emit_b(c, 0x81); emit_b(c, 0xC0); emit_u32(c, (uint32_t)fld->offset);
            }
            if (fld->is_array) {
                cur_struct = fld->elem_struct;
                cur_elem_sz = fld->elem_size;
                cur_arr_len = fld->arr_len;
                cur_signed = fld->is_signed;
                if (c->cur.kind != UTOK_LBRACK && c->cur.kind != UTOK_ARROW) return;
            } else {
                emit_load_sized_ext(c, fld->size, fld->is_signed);
                cur_struct = fld->elem_struct;
                cur_elem_sz = 8;
                cur_arr_len = 0;
                cur_signed = false;
            }
        } else if (c->cur.kind == UTOK_LBRACK) {
            next_tok(c);
            require_safe_index(c, cur_arr_len);
            int stride = (cur_struct >= 0) ? c->structs[cur_struct].total_size
                                           : (cur_elem_sz > 0 ? cur_elem_sz : 8);
            emit_null_check(c); /* the base, before the index moves it */
            size_t sp = c->pos; int sl = c->line; UToken st = c->cur;
            size_t saved_tlen = c->text_len;
            bool fast_idx = false;
            if (literal_index_out_of_bounds(c, c->fn_is_safe, cur_arr_len)) {
                u_err(c, "compile-time out-of-bounds array index in @safe fn");
                return;
            }
            if (c->cur.kind == UTOK_INT) {
                int64_t k = c->cur.ival;
                next_tok(c);
                if (c->cur.kind == UTOK_RBRACK && k >= 0 && stride > 0 && k <= 0x7FFFFFFF / stride) {
                    next_tok(c);
                    int32_t disp = (int32_t)(k * stride);
                    if (disp > 0) {
                        if (disp <= 127) { emit_b(c, 0x48); emit_b(c, 0x83); emit_b(c, 0xC0); emit_b(c, (uint8_t)disp); }
                        else { emit_b(c, 0x48); emit_b(c, 0x05); emit_u32(c, (uint32_t)disp); }
                    }
                    fast_idx = true;
                } else {
                    c->pos = sp; c->line = sl; c->cur = st;
                }
            }
            if (!fast_idx && try_eval_simple_into_rcx(c)) {
                if (c->cur.kind == UTOK_RBRACK) {
                    next_tok(c);
                    emit_safe_bounds_check(c, GPR_RCX, cur_arr_len);
                    /* rax = base + rcx * stride (zero push/pop!) */
                    if (stride == 1) { emit_b(c, 0x48); emit_b(c, 0x01); emit_b(c, 0xC8); }
                    else if (stride == 2) { emit_b(c, 0x48); emit_b(c, 0x8D); emit_b(c, 0x04); emit_b(c, 0x48); }
                    else if (stride == 4) { emit_b(c, 0x48); emit_b(c, 0x8D); emit_b(c, 0x04); emit_b(c, 0x88); }
                    else if (stride == 8) { emit_b(c, 0x48); emit_b(c, 0x8D); emit_b(c, 0x04); emit_b(c, 0xC8); }
                    else {
                        emit_b(c, 0x48); emit_b(c, 0x69); emit_b(c, 0xC9); emit_u32(c, (uint32_t)stride);
                        emit_b(c, 0x48); emit_b(c, 0x01); emit_b(c, 0xC8);
                    }
                    fast_idx = true;
                } else {
                    rewind_text(c, saved_tlen);
                    c->pos = sp; c->line = sl; c->cur = st;
                }
            }
            if (!fast_idx) {
                emit_push_reg(c, GPR_RAX);
                parse_expr(c);
                expect_tok(c, UTOK_RBRACK, "expected ']'");
                emit_safe_bounds_check(c, GPR_RAX, cur_arr_len);
                emit_pop_reg(c, GPR_RCX);
                emit_index_addr(c, stride);
            }
            cur_arr_len = 0;
            if (cur_struct < 0) {
                /* Scalar element: load it; a further `[j]` indexes it as an untyped
                 * i64 pointer, matching the assignment path. */
                emit_load_sized_ext(c, stride, cur_signed);
            }
            cur_elem_sz = 8;
            cur_signed = false;
        } else {
            return;
        }
    }
}

/* `syscall0`..`syscall6` intrinsic: returns the argument count N, or -1 if `name`
 * is not one of them. */
static int syscall_intrinsic_arity(const char *name) {
    if (strncmp(name, "syscall", 7) != 0) return -1;
    if (name[7] < '0' || name[7] > '6' || name[8] != '\0') return -1;
    return name[7] - '0';
}

/* Parse `num, a0, ..., aN-1)` and emit a Linux x86-64 `syscall`.
 * Kernel ABI: rax = number, args in rdi, rsi, rdx, r10, r8, r9 (r10 replaces the
 * C ABI's rcx because `syscall` itself overwrites rcx and r11). Every operand is
 * pushed and popped into place only after all expressions are evaluated, so a
 * later argument's code cannot clobber an earlier one. */
static void emit_raw_syscall(UComp *c, int nargs) {
    static const int syscall_arg_regs[6] = { GPR_RDI, GPR_RSI, GPR_RDX, GPR_R10, GPR_R8, GPR_R9 };
    /* Linux numbers and registers: elsewhere this would run an unrelated kernel service */
    if (c->win64 || c->macos) {
        u_err(c, "syscall0..syscall6 are Linux x86-64 system calls, not available for this target");
        return;
    }
    parse_expr(c); emit_push_reg(c, GPR_RAX); /* syscall number */
    for (int i = 0; i < nargs; i++) {
        expect_tok(c, UTOK_COMMA, "expected ','");
        parse_expr(c); emit_push_reg(c, GPR_RAX);
    }
    expect_tok(c, UTOK_RPAREN, "expected ')'");
    for (int i = nargs - 1; i >= 0; i--) emit_pop_reg(c, syscall_arg_regs[i]);
    emit_pop_reg(c, GPR_RAX);
    emit_b(c, 0x0F); emit_b(c, 0x05); /* syscall (clobbers rcx, r11) */
}

static bool is_float_kind(UValKind kind) { return kind == VK_F32 || kind == VK_F64; }

/* Tokens that extend an expression past the operand before them */
static bool continues_expression(UTokKind k) {
    switch (k) {
        case UTOK_PLUS: case UTOK_MINUS: case UTOK_STAR: case UTOK_SLASH: case UTOK_MOD:
        case UTOK_AMP: case UTOK_AMPAMP: case UTOK_PIPE: case UTOK_PIPEPIPE: case UTOK_CARET:
        case UTOK_SHL: case UTOK_SHR: case UTOK_USHR:
        case UTOK_EQEQ: case UTOK_NE: case UTOK_LT: case UTOK_LE: case UTOK_GT: case UTOK_GE:
        case UTOK_LBRACK: case UTOK_ARROW: case UTOK_DOT: case UTOK_LPAREN:
            return true;
        default:
            return false;
    }
}

/*
 * Float literals are f32 bit patterns, so `sqrt(2.0)` would hand an f64 parameter the
 * f32 bits of 2.0 (a denormal), and converting them would round 0.1 to f32 first. Where
 * an f64 is wanted and a (possibly negated) float literal is the whole expression,
 * consume it and return its exact f64 bits instead.
 */
static bool parse_float_literal_as_f64(UComp *c, int64_t *bits_out) {
    UToken saved_tok = c->cur;
    size_t saved_pos = c->pos;
    int saved_line = c->line;
    bool negative = false;
    if (c->cur.kind == UTOK_MINUS) { negative = true; next_tok(c); }
    if (c->cur.kind == UTOK_FLOAT) {
        double value = negative ? -c->cur.dval : c->cur.dval;
        next_tok(c);
        if (!continues_expression(c->cur.kind)) {
            memcpy(bits_out, &value, sizeof(value));
            return true;
        }
    }
    c->cur = saved_tok;
    c->pos = saved_pos;
    c->line = saved_line;
    return false;
}

/* Convert the value in rax between int, f32 bits and f64 bits. Unknown kinds are
 * left alone. */
static void emit_convert_value(UComp *c, UValKind from, UValKind to) {
    if (from == VK_F32 && to == VK_F64) {
        emit_b(c, 0x66); emit_b(c, 0x0F); emit_b(c, 0x6E); emit_b(c, 0xC0); /* movd xmm0, eax */
        emit_b(c, 0xF3); emit_b(c, 0x0F); emit_b(c, 0x5A); emit_b(c, 0xC0); /* cvtss2sd xmm0, xmm0 */
        emit_b(c, 0x66); emit_b(c, 0x48); emit_b(c, 0x0F); emit_b(c, 0x7E); emit_b(c, 0xC0); /* movq rax, xmm0 */
    } else if (from == VK_F64 && to == VK_F32) {
        emit_b(c, 0x66); emit_b(c, 0x48); emit_b(c, 0x0F); emit_b(c, 0x6E); emit_b(c, 0xC0); /* movq xmm0, rax */
        emit_b(c, 0xF2); emit_b(c, 0x0F); emit_b(c, 0x5A); emit_b(c, 0xC0); /* cvtsd2ss xmm0, xmm0 */
        emit_b(c, 0x66); emit_b(c, 0x0F); emit_b(c, 0x7E); emit_b(c, 0xC0); /* movd eax, xmm0 */
    } else if (from == VK_INT && to == VK_F32) {
        emit_b(c, 0xF3); emit_b(c, 0x48); emit_b(c, 0x0F); emit_b(c, 0x2A); emit_b(c, 0xC0); /* cvtsi2ss xmm0, rax */
        emit_b(c, 0x66); emit_b(c, 0x0F); emit_b(c, 0x7E); emit_b(c, 0xC0); /* movd eax, xmm0 */
    } else if (from == VK_INT && to == VK_F64) {
        emit_b(c, 0xF2); emit_b(c, 0x48); emit_b(c, 0x0F); emit_b(c, 0x2A); emit_b(c, 0xC0); /* cvtsi2sd xmm0, rax */
        emit_b(c, 0x66); emit_b(c, 0x48); emit_b(c, 0x0F); emit_b(c, 0x7E); emit_b(c, 0xC0); /* movq rax, xmm0 */
    }
}

/* ---- Static value kinds: a read-only walk over expression tokens ---- */

static bool is_int_or_zero(UValKind kind) { return kind == VK_INT || kind == VK_ZERO; }

static UValKind join_kinds(UValKind a, UValKind b) {
    if (a == VK_ZERO) return b;
    if (b == VK_ZERO) return a;
    return (a == b) ? a : VK_RAW;
}

/* Index in c->vars of the innermost variable called `name` in scope, or -1 */
static int find_visible_var(const UComp *c, const char *name) {
    for (int i = c->visible_count - 1; i >= 0; i--) {
        if (strcmp(c->vars[c->visible_vars[i]].name, name) == 0) return c->visible_vars[i];
    }
    return -1;
}

static UVarInfo *find_var_info(const UComp *c, const char *name) {
    int idx = find_visible_var(c, name);
    return (idx >= 0) ? &c->vars[idx] : NULL;
}

static void push_visible_var(UComp *c, int var_idx) {
    if (c->visible_count >= c->visible_cap) {
        c->visible_cap = c->visible_cap ? c->visible_cap * 2 : 64;
        c->visible_vars = (int *)realloc(c->visible_vars, (size_t)c->visible_cap * sizeof(int));
    }
    c->visible_vars[c->visible_count++] = var_idx;
}

/* The `let` whose name token ended at lexer position decl_pos, or -1 */
static int find_let_var(const UComp *c, size_t decl_pos) {
    for (int i = 0; i < c->var_count; i++) {
        if (c->vars[i].decl_pos == decl_pos) return i;
    }
    return -1;
}

/* A lowering reached the end of a `let` (cur was its name at decl_pos): bring the
 * variable the kind pre-pass recorded for it into scope */
static void declare_let_var(UComp *c, size_t decl_pos) {
    int idx = find_let_var(c, decl_pos);
    if (idx >= 0) push_visible_var(c, idx);
}

/* The parameters are c->vars[0..param_count): only they are in scope at a body's start */
static void reset_visible_vars(UComp *c, int param_count) {
    c->visible_count = 0;
    for (int i = 0; i < param_count; i++) push_visible_var(c, i);
}

/* Values stored into a float variable are converted to its kind (store_kind_of_var),
 * so its annotation holds. Otherwise an annotation is believed unless an assigned
 * value is evidently of another kind. */
static UValKind var_kind(const UVarInfo *v) {
    if (!v->annotated) return v->assigned;
    if (is_float_kind(v->declared)) return v->declared;
    return (v->assigned == VK_ZERO || v->assigned == v->declared) ? v->declared : VK_RAW;
}

static UValKind int_constant_kind(int64_t v, bool is_bit_pattern) {
    if (v == 0) return VK_ZERO;
    /* Beyond 2^53 a decimal constant is far more likely an f64 bit pattern than a count */
    if (is_bit_pattern || v > (1LL << 53) || v < -(1LL << 53)) return VK_RAW;
    return VK_INT;
}

static UValKind builtin_or_extern_result_kind(const UComp *c, const char *name) {
    static const struct { const char *name; UValKind kind; } BUILTINS[] = {
        { "f32_from_int", VK_F32 }, { "f32_from_f64", VK_F32 }, { "f32_neg", VK_F32 }, { "f32_abs", VK_F32 },
        { "f32_add", VK_F32 }, { "f32_sub", VK_F32 }, { "f32_mul", VK_F32 }, { "f32_div", VK_F32 },
        { "f32_min", VK_F32 }, { "f32_max", VK_F32 }, { "f32_sqrt", VK_F32 }, { "sqrtf", VK_F32 },
        { "f32_fma", VK_F32 }, { "f32_floor", VK_F32 }, { "f32_ceil", VK_F32 }, { "f32_round", VK_F32 },
        { "f64_from_int", VK_F64 }, { "f64_from_f32", VK_F64 },
        { "f64_add", VK_F64 }, { "f64_sub", VK_F64 }, { "f64_mul", VK_F64 }, { "f64_div", VK_F64 },
        { "f64_min", VK_F64 }, { "f64_max", VK_F64 }, { "f64_abs", VK_F64 }, { "f64_neg", VK_F64 },
        { "f64_sqrt", VK_F64 }, { "f64_fma", VK_F64 }, { "f64_floor", VK_F64 }, { "f64_ceil", VK_F64 }, { "f64_round", VK_F64 },
        { "f32_to_int", VK_INT }, { "f64_to_int", VK_INT }, { "f32_lt", VK_INT }, { "f32_gt", VK_INT },
        { "f64_lt", VK_INT }, { "f64_gt", VK_INT }, { "f32x8_hsum", VK_F32 }, { "f32x8_movemask", VK_INT },
        { "umulh64", VK_INT }, { "smulh64", VK_INT }, { "udiv64", VK_INT }, { "urem64", VK_INT }, { "rdtscp", VK_INT },
        { "ult", VK_INT }, { "ule", VK_INT }, { "ugt", VK_INT }, { "uge", VK_INT },
        { "sizeof", VK_INT }, { "offsetof", VK_INT },
        { "spirv_ptr", VK_RAW }, { "spirv_len", VK_INT },
        { "shader_ptr", VK_RAW }, { "shader_len", VK_INT },
        { "clz64", VK_INT }, { "ctz64", VK_INT }, { "popcnt64", VK_INT },
    };
    for (size_t i = 0; i < sizeof(BUILTINS) / sizeof(BUILTINS[0]); i++) {
        if (strcmp(BUILTINS[i].name, name) == 0) return BUILTINS[i].kind;
    }
    for (int i = 0; i < c->func_count; i++) {
        if (strcmp(c->funcs[i].name, name) != 0) continue;
        const UFuncSig *sig = &c->func_sigs[i];
        if (sig->ret_kind == UARG_F32) return VK_F32;
        if (sig->ret_kind == UARG_F64) return VK_F64;
        return (sig->ret_width != URET_FULL) ? VK_INT : VK_RAW;
    }
    return VK_RAW;
}

/* With cur on `(` or `[`, consume through the matching closer */
static void skip_bracketed(UComp *c) {
    int depth = 0;
    do {
        if (c->cur.kind == UTOK_LPAREN || c->cur.kind == UTOK_LBRACK) depth++;
        else if (c->cur.kind == UTOK_RPAREN || c->cur.kind == UTOK_RBRACK) depth--;
        next_tok(c);
    } while (depth > 0 && c->cur.kind != UTOK_EOF);
}

static UValKind scan_expr_kind(UComp *c, int nesting);

/* `->field` / `[i]` chains after an operand of `kind`; element_kind is the kind of its
 * elements if it is a typed array */
static UValKind scan_postfix_kind(UComp *c, int struct_idx, UValKind kind, UValKind element_kind) {
    while (c->cur.kind == UTOK_ARROW || c->cur.kind == UTOK_LBRACK) {
        if (c->cur.kind == UTOK_LBRACK) {
            skip_bracketed(c);
            kind = element_kind;
            element_kind = VK_RAW;
            continue;
        }
        next_tok(c);
        int fidx = (struct_idx >= 0) ? find_struct_field(&c->structs[struct_idx], c->cur.text) : -1;
        next_tok(c);
        kind = element_kind = VK_RAW;
        int struct_idx_before = struct_idx;
        struct_idx = -1;
        if (fidx < 0) continue;
        const UStructField *fld = &c->structs[struct_idx_before].fields[fidx];
        struct_idx = fld->elem_struct;
        UValKind member = fld->value_kind;
        if (fld->is_array) element_kind = member;
        else kind = member;
    }
    return kind;
}

static UValKind scan_primary_kind(UComp *c, int nesting) {
    if (c->cur.kind == UTOK_INT) {
        UValKind kind = int_constant_kind(c->cur.ival, c->cur.is_hex);
        next_tok(c);
        return kind;
    }
    if (c->cur.kind == UTOK_FLOAT) { next_tok(c); return VK_F32; }
    if (c->cur.kind == UTOK_LPAREN) {
        next_tok(c);
        UValKind kind = scan_expr_kind(c, nesting + 1);
        if (c->cur.kind == UTOK_RPAREN) next_tok(c);
        return scan_postfix_kind(c, -1, kind, VK_RAW);
    }
    if (c->cur.kind != UTOK_IDENT) { next_tok(c); return VK_RAW; }

    char name[64];
    copy_str64(name, c->cur.text);
    next_tok(c);
    if (c->cur.kind == UTOK_LPAREN) {
        UValKind kind = VK_RAW;
        if (!find_user_fn(c, name) && strcmp(name, "select") == 0) {
            next_tok(c);
            scan_expr_kind(c, nesting + 1); /* condition */
            if (c->cur.kind == UTOK_COMMA) next_tok(c);
            kind = scan_expr_kind(c, nesting + 1);
            if (c->cur.kind == UTOK_COMMA) next_tok(c);
            kind = join_kinds(kind, scan_expr_kind(c, nesting + 1));
            if (c->cur.kind == UTOK_RPAREN) next_tok(c);
        } else {
            if (!find_user_fn(c, name)) kind = builtin_or_extern_result_kind(c, name);
            skip_bracketed(c);
        }
        return scan_postfix_kind(c, -1, kind, VK_RAW);
    }
    const UVarInfo *var = find_var_info(c, name);
    if (var) return scan_postfix_kind(c, var->struct_idx, var_kind(var), var->elem_kind);
    int cidx = find_const(c, name);
    if (cidx >= 0) return int_constant_kind(c->consts[cidx].val, c->consts[cidx].is_bit_pattern);
    int gidx = find_global(c, name);
    return scan_postfix_kind(c, gidx >= 0 ? c->globals[gidx].struct_idx : -1, VK_RAW, VK_RAW);
}

static UValKind scan_unary_kind(UComp *c, int nesting) {
    if (nesting > 64) { next_tok(c); return VK_RAW; }
    if (c->cur.kind == UTOK_MINUS) {
        next_tok(c);
        if (c->cur.kind == UTOK_FLOAT) { next_tok(c); return VK_F32; }
        UValKind operand = scan_unary_kind(c, nesting + 1);
        return is_int_or_zero(operand) ? operand : VK_RAW; /* integer negation */
    }
    if (c->cur.kind == UTOK_BANG) { next_tok(c); scan_unary_kind(c, nesting + 1); return VK_INT; }
    if (c->cur.kind == UTOK_TILDE || c->cur.kind == UTOK_AMP) {
        next_tok(c);
        scan_unary_kind(c, nesting + 1);
        return VK_RAW;
    }
    return scan_primary_kind(c, nesting);
}

/* Kind of the expression at cur, consuming it. Precedence does not matter for the
 * result: a comparison yields an int, a bit operator leaves the bits unknown, and
 * arithmetic is only evidently an int when every operand is. */
static UValKind scan_expr_kind(UComp *c, int nesting) {
    UValKind first = scan_unary_kind(c, nesting);
    bool all_int = is_int_or_zero(first);
    bool compares = false, bit_ops = false, arithmetic = false;
    for (;;) {
        UTokKind k = c->cur.kind;
        if (k == UTOK_EQEQ || k == UTOK_NE || k == UTOK_LT || k == UTOK_LE || k == UTOK_GT ||
            k == UTOK_GE || k == UTOK_AMPAMP || k == UTOK_PIPEPIPE) compares = true;
        else if (k == UTOK_AMP || k == UTOK_PIPE || k == UTOK_CARET || k == UTOK_SHL ||
                 k == UTOK_SHR || k == UTOK_USHR) bit_ops = true;
        else if (k == UTOK_PLUS || k == UTOK_MINUS || k == UTOK_STAR || k == UTOK_SLASH ||
                 k == UTOK_MOD) arithmetic = true;
        else break;
        next_tok(c);
        UValKind operand = scan_unary_kind(c, nesting);
        all_int = all_int && is_int_or_zero(operand);
    }
    if (compares) return VK_INT;
    if (bit_ops) return VK_RAW;
    if (arithmetic) return all_int ? VK_INT : VK_RAW;
    return first;
}

static UValKind peek_expr_kind(UComp *c) {
    size_t sp = c->pos; int sl = c->line; UToken st = c->cur;
    UValKind kind = scan_expr_kind(c, 0);
    c->pos = sp; c->line = sl; c->cur = st;
    return kind;
}

static int new_var_info(UComp *c, const char *name, size_t decl_pos) {
    if (c->var_count >= c->var_cap) {
        c->var_cap = c->var_cap ? c->var_cap * 2 : 64;
        c->vars = (UVarInfo *)realloc(c->vars, (size_t)c->var_cap * sizeof(UVarInfo));
    }
    UVarInfo *v = &c->vars[c->var_count];
    memset(v, 0, sizeof(*v));
    copy_str64(v->name, name);
    v->decl_pos = decl_pos;
    v->struct_idx = -1;
    v->elem_kind = VK_RAW;
    return c->var_count++;
}

/* Kind of one element of a `[N]T` array (as for struct members, see parse_elem_type) */
static UValKind array_elem_kind(const char *type_name) {
    if (strcmp(type_name, "f32") == 0) return VK_F32;
    if (strcmp(type_name, "f64") == 0) return VK_F64;
    if (strcmp(type_name, "u8") == 0 || strcmp(type_name, "i8") == 0 || strcmp(type_name, "u16") == 0 ||
        strcmp(type_name, "i16") == 0 || strcmp(type_name, "i64") == 0) return VK_INT;
    return VK_RAW;
}

static void annotate_var(UVarInfo *v, int struct_idx, UValKind declared, UValKind elem_kind) {
    v->annotated = true;
    v->declared = declared;
    v->struct_idx = struct_idx;
    v->elem_kind = elem_kind;
}

/* With cur on the type after `let name:`, record the annotation and consume the type */
static void scan_let_annotation(UComp *c, UVarInfo *v) {
    int struct_idx = -1;
    UValKind declared = VK_RAW, elem_kind = VK_RAW;
    if (c->cur.kind == UTOK_LBRACK) {
        skip_bracketed(c);
        struct_idx = find_struct(c, c->cur.text);
        elem_kind = array_elem_kind(c->cur.text);
    } else {
        struct_idx = find_struct(c, c->cur.text);
        if (struct_idx < 0) scalar_annotation_kind(c->cur.text, &declared);
    }
    next_tok(c);
    annotate_var(v, struct_idx, declared, elem_kind);
}

#define U_MAX_SCAN_BRACES 512

/* One pass over a function body, joining every `let` and assignment into its variable's
 * kind. Names resolve with the lowerings' block scoping: a `let` is in scope after its
 * initializer until its block (or `case` arm) ends. Returns true if anything changed. */
static bool join_body_assignments(UComp *c, int param_count) {
    size_t sp = c->pos; int sl = c->line; UToken st = c->cur;
    bool changed = false;
    int scope_starts[U_MAX_SCAN_BRACES]; /* visible_count at each open `{` */
    int depth = 0;
    UTokKind prev = UTOK_EOF;
    reset_visible_vars(c, param_count);
    while (c->cur.kind != UTOK_EOF && !c->err) {
        if (c->cur.kind == UTOK_LBRACE) {
            if (depth >= U_MAX_SCAN_BRACES) break; /* the lowerings reject such nesting */
            scope_starts[depth++] = c->visible_count;
        } else if (c->cur.kind == UTOK_RBRACE) {
            if (--depth == 0) break;
            c->visible_count = scope_starts[depth];
        }
        if (c->cur.kind != UTOK_IDENT || prev == UTOK_ARROW) {
            prev = c->cur.kind;
            next_tok(c);
            continue;
        }
        /* Each switch arm is its own scope */
        if (depth > 0 && (strcmp(c->cur.text, "case") == 0 || strcmp(c->cur.text, "default") == 0)) {
            c->visible_count = scope_starts[depth - 1];
        }
        bool is_let = strcmp(c->cur.text, "let") == 0;
        if (is_let) next_tok(c);
        char name[64];
        copy_str64(name, c->cur.text);
        size_t decl_pos = c->pos;
        prev = c->cur.kind;
        next_tok(c);
        int var = -1;
        if (is_let) {
            var = find_let_var(c, decl_pos);
            if (var < 0) var = new_var_info(c, name, decl_pos);
            if (c->cur.kind == UTOK_COLON) {
                next_tok(c);
                scan_let_annotation(c, &c->vars[var]);
            }
            if (c->cur.kind != UTOK_EQ) { push_visible_var(c, var); continue; }
        } else {
            if (c->cur.kind != UTOK_EQ) continue;
            var = find_visible_var(c, name);
        }
        next_tok(c);
        prev = UTOK_EQ;
        UValKind kind = scan_expr_kind(c, 0);
        if (is_let) push_visible_var(c, var); /* the initializer still sees an outer `name` */
        if (var < 0) continue;
        UVarInfo *v = &c->vars[var];
        /* Unknown bits do not contradict an annotation */
        if (v->annotated && kind == VK_RAW) continue;
        UValKind joined = join_kinds(v->assigned, kind);
        if (joined != v->assigned) { v->assigned = joined; changed = true; }
    }
    c->pos = sp; c->line = sl; c->cur = st;
    return changed;
}

/* Called with cur on the body's `{`, after the parameters are c->vars[0..param_count) */
static void infer_var_kinds(UComp *c, int param_count) {
    /* Kinds only move up a short lattice, so a few passes reach the fixed point */
    for (int pass = 0; pass < 8 && join_body_assignments(c, param_count); pass++) { }
    reset_visible_vars(c, param_count);
}

static void parse_expr(UComp *c);

/* Parse an expression into rax as a value of kind `wanted`. For VK_F32/VK_F64, a float
 * literal is encoded at that width and evident ints and other-width floats are
 * converted; unknown bits pass unchanged. Other kinds are not converted. */
static void parse_expr_as_kind(UComp *c, UValKind wanted) {
    if (!is_float_kind(wanted)) { parse_expr(c); return; }
    int64_t f64_bits;
    if (wanted == VK_F64 && parse_float_literal_as_f64(c, &f64_bits)) {
        emit_mov_rax_imm64(c, f64_bits);
        return;
    }
    UValKind kind = peek_expr_kind(c);
    parse_expr(c);
    if (kind == VK_INT || (is_float_kind(kind) && kind != wanted)) {
        require_sse(c, "int/float conversion");
        emit_convert_value(c, kind, wanted);
    }
}

/*
 * Parse one call argument into rax. For f32/f64 parameters of externs and of the
 * program's own functions, int and other-width float values are converted; variadic
 * floats are promoted to double as C does.
 */
static void parse_call_argument(UComp *c, const UFuncSig *sig, const UUserFn *user_fn, int index,
                                uint32_t *double_mask) {
    if (user_fn) {
        require_safe_struct_argument(c, user_fn, index);
        parse_expr_as_kind(c, index < 16 ? user_fn->param_kinds[index] : VK_RAW);
        return;
    }
    bool variadic_slot = sig->is_variadic && index >= sig->param_count && index < 32;
    if (!variadic_slot) {
        UArgKind param = (sig->has_sig && index < sig->param_count) ? sig->param_kinds[index] : UARG_I64;
        parse_expr_as_kind(c, (param == UARG_F64) ? VK_F64 : (param == UARG_F32) ? VK_F32 : VK_RAW);
        return;
    }
    int64_t f64_bits;
    if (parse_float_literal_as_f64(c, &f64_bits)) {
        emit_mov_rax_imm64(c, f64_bits);
        *double_mask |= 1u << index;
        return;
    }
    UValKind kind = peek_expr_kind(c);
    parse_expr(c);
    if (!is_float_kind(kind)) return;
    emit_convert_value(c, kind, VK_F64);
    *double_mask |= 1u << index;
}

/*
 * gpu_launch(kernel, gx, gy, gz, bx, by, bz, smem, args...) is lowered only by the Plane-0
 * IR path, which hands the call here when it is malformed or the function cannot use that
 * path. With cur just past `(`, report the most specific problem.
 */
static void report_gpu_launch_error(UComp *c) {
    if (c->cur.kind != UTOK_IDENT) {
        u_err(c, "gpu_launch expects the name of a @gpu fn as its first argument");
        return;
    }
    char kname[64];
    copy_str64(kname, c->cur.text);
    next_tok(c);
    int nvals = 0;
    while (c->cur.kind == UTOK_COMMA && !c->err) {
        next_tok(c);
        parse_expr(c);
        nvals++;
    }
    if (c->err) return;
    expect_tok(c, UTOK_RPAREN, "expected ')'");
    const UUserFn *kernel = find_user_fn(c, kname);
    if (!kernel || !kernel->is_gpu) {
        u_errf(c, "gpu_launch target '%s' is not a @gpu fn", kname);
    } else if (nvals < 7) {
        u_errf(c, "gpu_launch(%s, ...) needs gx, gy, gz, bx, by, bz and smem before the kernel arguments", kname);
    } else if (nvals - 7 != kernel->param_count) {
        u_errf(c, "gpu_launch passes %d argument(s) to @gpu fn '%s', which takes %d",
               nvals - 7, kname, kernel->param_count);
    } else {
        u_err(c, "gpu_launch is only supported in functions compiled through the Plane-0 IR "
                 "(hosted Linux x86-64 without --sanitize, --target=win64 or kernel-mode flags)");
    }
}

static void parse_primary_operand(UComp *c) {
    if (c->cur.kind == UTOK_INT || c->cur.kind == UTOK_FLOAT) {
        emit_mov_rax_imm64(c, c->cur.ival);
        next_tok(c);
        return;
    }
    if (c->cur.kind == UTOK_STR) {
        size_t ro_off = add_rodata_str(c, c->cur.text, (size_t)c->cur.ival);
        emit_b(c, 0x48); emit_b(c, 0x8D); emit_b(c, 0x05);
        add_reloc(c, c->text_len, -1, R_X86_64_PC32, (int64_t)ro_off - 4);
        emit_u32(c, 0);
        next_tok(c);
        return;
    }
    if (c->cur.kind == UTOK_LPAREN) {
        next_tok(c);
        parse_expr(c);
        expect_tok(c, UTOK_RPAREN, "expected ')'");
        return;
    }
    if (c->cur.kind == UTOK_IDENT) {
        char name[64];
        copy_str64(name, c->cur.text);
        next_tok(c);

        /* Built-in sizeof(StructName) & offsetof(StructName, field) */
        if (strcmp(name, "sizeof") == 0 && c->cur.kind == UTOK_LPAREN) {
            next_tok(c);
            int sidx = find_struct(c, c->cur.text);
            if (sidx < 0) { u_err(c, "unknown struct in sizeof()"); return; }
            next_tok(c);
            expect_tok(c, UTOK_RPAREN, "expected ')'");
            emit_mov_rax_imm64(c, c->structs[sidx].total_size);
            return;
        }
        if (strcmp(name, "offsetof") == 0 && c->cur.kind == UTOK_LPAREN) {
            next_tok(c);
            int sidx = find_struct(c, c->cur.text);
            if (sidx < 0) { u_err(c, "unknown struct in offsetof()"); return; }
            next_tok(c);
            expect_tok(c, UTOK_COMMA, "expected ','");
            int fidx = find_struct_field(&c->structs[sidx], c->cur.text);
            if (fidx < 0) { u_err(c, "unknown field in offsetof()"); return; }
            next_tok(c);
            expect_tok(c, UTOK_RPAREN, "expected ')'");
            emit_mov_rax_imm64(c, c->structs[sidx].fields[fidx].offset);
            return;
        }
        if ((strcmp(name, "spirv_ptr") == 0 || strcmp(name, "spirv_len") == 0 ||
             strcmp(name, "shader_ptr") == 0 || strcmp(name, "shader_len") == 0) && c->cur.kind == UTOK_LPAREN) {
            bool is_len = (strstr(name, "_len") != NULL);
            next_tok(c);
            if (c->cur.kind != UTOK_IDENT) { u_err(c, "expected plan name in spirv_ptr()/shader_ptr()"); return; }
            char sym[64];
            if (strlen(c->cur.text) + 14 >= sizeof(sym)) { u_err(c, "SPIR-V plan name too long"); return; }
            snprintf(sym, sizeof(sym), "%s%s", is_len ? "__lat_spv_len_" : "__lat_spv_ptr_", c->cur.text);
            next_tok(c);
            expect_tok(c, UTOK_RPAREN, "expected ')'");
            int fidx = find_or_add_func(c, sym, true);
            emit_b(c, 0xE8);
            add_reloc(c, c->text_len, fidx, R_X86_64_PLT32, -4);
            emit_u32(c, 0);
            return;
        }

        if (c->cur.kind == UTOK_LPAREN) {
            next_tok(c);
            /* A function the program defines wins over a builtin of the same name */
            const UUserFn *user_fn = find_user_fn(c, name);
            if (user_fn) goto ordinary_call;
            /* Typed indexed element read/write: at/at_u8/at_u16/at_u32/at_u64/at_f32 and put* */
            if (strcmp(name, "at") == 0 || strcmp(name, "at_f32") == 0 || strcmp(name, "at_u32") == 0 ||
                strcmp(name, "at_u8") == 0 || strcmp(name, "at_u16") == 0 || strcmp(name, "at_u64") == 0) {
                int sz = (strcmp(name, "at_u8") == 0) ? 1 : (strcmp(name, "at_u16") == 0) ? 2 : (strcmp(name, "at_u64") == 0) ? 8 : 4;
                int sh = (sz == 1) ? 0 : (sz == 2) ? 1 : (sz == 4) ? 2 : 3;
                parse_expr(c); emit_push_reg(c, GPR_RAX); /* base */
                expect_tok(c, UTOK_COMMA, "expected ','");
                parse_expr(c); /* idx in rax */
                expect_tok(c, UTOK_RPAREN, "expected ')'");
                emit_pop_reg(c, GPR_RCX); /* base */
                if (sh > 0) { emit_b(c, 0x48); emit_b(c, 0xC1); emit_b(c, 0xE0); emit_b(c, (uint8_t)sh); } /* shl rax, sh */
                emit_b(c, 0x48); emit_b(c, 0x01); emit_b(c, 0xC8); /* add rax, rcx */
                emit_load_sized(c, sz);
                return;
            }
            if (strcmp(name, "put") == 0 || strcmp(name, "put_f32") == 0 || strcmp(name, "put_u32") == 0 ||
                strcmp(name, "put_u8") == 0 || strcmp(name, "put_u16") == 0 || strcmp(name, "put_u64") == 0) {
                int sz = (strcmp(name, "put_u8") == 0) ? 1 : (strcmp(name, "put_u16") == 0) ? 2 : (strcmp(name, "put_u64") == 0) ? 8 : 4;
                int sh = (sz == 1) ? 0 : (sz == 2) ? 1 : (sz == 4) ? 2 : 3;
                parse_expr(c); emit_push_reg(c, GPR_RAX); /* base */
                expect_tok(c, UTOK_COMMA, "expected ','");
                parse_expr(c); emit_push_reg(c, GPR_RAX); /* idx */
                expect_tok(c, UTOK_COMMA, "expected ','");
                parse_expr(c); /* val in rax */
                expect_tok(c, UTOK_RPAREN, "expected ')'");
                emit_pop_reg(c, GPR_RDX); /* idx */
                emit_pop_reg(c, GPR_RCX); /* base */
                if (sh > 0) { emit_b(c, 0x48); emit_b(c, 0xC1); emit_b(c, 0xE2); emit_b(c, (uint8_t)sh); } /* shl rdx, sh */
                emit_b(c, 0x48); emit_b(c, 0x01); emit_b(c, 0xD1); /* add rcx, rdx */
                emit_store_sized(c, sz);
                return;
            }
            /* Branchless select(cond, if_true, if_false) -> cmovne */
            if (strcmp(name, "select") == 0) {
                parse_expr(c); emit_push_reg(c, GPR_RAX); /* cond */
                expect_tok(c, UTOK_COMMA, "expected ','");
                parse_expr(c); emit_push_reg(c, GPR_RAX); /* if_true */
                expect_tok(c, UTOK_COMMA, "expected ','");
                parse_expr(c); /* if_false in rax */
                expect_tok(c, UTOK_RPAREN, "expected ')'");
                emit_pop_reg(c, GPR_RDX); /* if_true */
                emit_pop_reg(c, GPR_RCX); /* cond */
                emit_b(c, 0x48); emit_b(c, 0x85); emit_b(c, 0xC9); /* test rcx, rcx */
                emit_b(c, 0x48); emit_b(c, 0x0F); emit_b(c, 0x45); emit_b(c, 0xC2); /* cmovne rax, rdx */
                return;
            }
            /* f32_neg(x): flip IEEE-754 sign bit */
            if (strcmp(name, "f32_neg") == 0) {
                parse_expr_as_kind(c, VK_F32); expect_tok(c, UTOK_RPAREN, "expected ')'");
                emit_b(c, 0x35); emit_u32(c, 0x80000000u); /* xor eax, 0x80000000 */
                return;
            }
            /* f32 conversion helper: f32_from_int(i64) -> f32 bits in rax */
            if (strcmp(name, "f32_from_int") == 0) {
                require_sse(c, name);
                parse_expr(c);
                expect_tok(c, UTOK_RPAREN, "expected ')'");
                /* cvtsi2ss xmm0, rax; movd eax, xmm0 */
                emit_b(c, 0xF3); emit_b(c, 0x48); emit_b(c, 0x0F); emit_b(c, 0x2A); emit_b(c, 0xC0);
                emit_b(c, 0x66); emit_b(c, 0x0F); emit_b(c, 0x7E); emit_b(c, 0xC0);
                return;
            }
            /* f32_to_int(f32_bits) -> truncated i64 in rax */
            if (strcmp(name, "f32_to_int") == 0) {
                require_sse(c, name);
                parse_expr_as_kind(c, VK_F32);
                expect_tok(c, UTOK_RPAREN, "expected ')'");
                emit_b(c, 0x66); emit_b(c, 0x0F); emit_b(c, 0x6E); emit_b(c, 0xC0);
                emit_b(c, 0xF3); emit_b(c, 0x48); emit_b(c, 0x0F); emit_b(c, 0x2C); emit_b(c, 0xC0);
                return;
            }
            /* Scalar f32 arithmetic: f32_add/sub/mul/div/lt/gt(a, b) */
            if (strcmp(name, "f32_add") == 0 || strcmp(name, "f32_sub") == 0 ||
                strcmp(name, "f32_mul") == 0 || strcmp(name, "f32_div") == 0 ||
                strcmp(name, "f32_lt") == 0  || strcmp(name, "f32_gt") == 0) {
                require_sse(c, name);
                parse_expr_as_kind(c, VK_F32); emit_push_reg(c, GPR_RAX);
                expect_tok(c, UTOK_COMMA, "expected ','");
                parse_expr_as_kind(c, VK_F32); expect_tok(c, UTOK_RPAREN, "expected ')'");
                emit_pop_reg(c, GPR_RCX); /* rcx = a, rax = b */
                /* movd xmm0, ecx; movd xmm1, eax */
                emit_b(c, 0x66); emit_b(c, 0x0F); emit_b(c, 0x6E); emit_b(c, 0xC1);
                emit_b(c, 0x66); emit_b(c, 0x0F); emit_b(c, 0x6E); emit_b(c, 0xC8);
                if (name[4] == 'l' || name[4] == 'g') {
                    /* Ordered NaN-safe float compare:
                     *   f32_lt(a,b): ucomiss xmm1, xmm0; seta al (CF=0 && ZF=0 => false on NaN!)
                     *   f32_gt(a,b): ucomiss xmm0, xmm1; seta al (CF=0 && ZF=0 => false on NaN!) */
                    emit_b(c, 0x0F); emit_b(c, 0x2E); emit_b(c, name[4] == 'l' ? 0xC8 : 0xC1);
                    emit_b(c, 0x0F); emit_b(c, 0x97); emit_b(c, 0xC0);
                    emit_b(c, 0x48); emit_b(c, 0x0F); emit_b(c, 0xB6); emit_b(c, 0xC0);
                } else {
                    uint8_t op = (name[4] == 'a') ? 0x58 : (name[4] == 's') ? 0x5C :
                                 (name[4] == 'm') ? 0x59 : 0x5E;
                    emit_b(c, 0xF3); emit_b(c, 0x0F); emit_b(c, op); emit_b(c, 0xC1);
                    emit_b(c, 0x66); emit_b(c, 0x0F); emit_b(c, 0x7E); emit_b(c, 0xC0); /* movd eax, xmm0 */
                }
                return;
            }
            /* f32_min/f32_max(a, b): minss/maxss a, b, so like the IR path a NaN in either operand
             * (or a pair of zeros) yields b */
            if (strcmp(name, "f32_min") == 0 || strcmp(name, "f32_max") == 0) {
                require_sse(c, name);
                parse_expr_as_kind(c, VK_F32); emit_push_reg(c, GPR_RAX);
                expect_tok(c, UTOK_COMMA, "expected ','");
                parse_expr_as_kind(c, VK_F32); expect_tok(c, UTOK_RPAREN, "expected ')'");
                emit_pop_reg(c, GPR_RCX); /* rcx = a, rax = b */
                emit_b(c, 0x66); emit_b(c, 0x0F); emit_b(c, 0x6E); emit_b(c, 0xC1); /* movd xmm0, ecx */
                emit_b(c, 0x66); emit_b(c, 0x0F); emit_b(c, 0x6E); emit_b(c, 0xC8); /* movd xmm1, eax */
                emit_b(c, 0xF3); emit_b(c, 0x0F); emit_b(c, name[5] == 'i' ? 0x5D : 0x5F); emit_b(c, 0xC1); /* minss/maxss xmm0, xmm1 */
                emit_b(c, 0x66); emit_b(c, 0x0F); emit_b(c, 0x7E); emit_b(c, 0xC0); /* movd eax, xmm0 */
                return;
            }
            if (strcmp(name, "f32_sqrt") == 0 || strcmp(name, "sqrtf") == 0) {
                require_sse(c, name);
                parse_expr_as_kind(c, VK_F32); expect_tok(c, UTOK_RPAREN, "expected ')'");
                emit_b(c, 0x66); emit_b(c, 0x0F); emit_b(c, 0x6E); emit_b(c, 0xC0); /* movd xmm0, eax */
                emit_b(c, 0xF3); emit_b(c, 0x0F); emit_b(c, 0x51); emit_b(c, 0xC0); /* sqrtss xmm0, xmm0 */
                emit_b(c, 0x66); emit_b(c, 0x0F); emit_b(c, 0x7E); emit_b(c, 0xC0); /* movd eax, xmm0 */
                return;
            }
            /* f64 conversions & arithmetic: f64_from_f32, f32_from_f64, f64_from_int, f64_to_int, f64_add/sub/mul/div */
            if (strcmp(name, "f64_from_f32") == 0) {
                require_sse(c, name);
                parse_expr_as_kind(c, VK_F32); expect_tok(c, UTOK_RPAREN, "expected ')'");
                emit_convert_value(c, VK_F32, VK_F64);
                return;
            }
            if (strcmp(name, "f32_from_f64") == 0) {
                require_sse(c, name);
                parse_expr_as_kind(c, VK_F64); expect_tok(c, UTOK_RPAREN, "expected ')'");
                emit_b(c, 0x66); emit_b(c, 0x48); emit_b(c, 0x0F); emit_b(c, 0x6E); emit_b(c, 0xC0);
                emit_b(c, 0xF2); emit_b(c, 0x0F); emit_b(c, 0x5A); emit_b(c, 0xC0); /* cvtsd2ss xmm0, xmm0 */
                emit_b(c, 0x66); emit_b(c, 0x0F); emit_b(c, 0x7E); emit_b(c, 0xC0);
                return;
            }
            if (strcmp(name, "f64_from_int") == 0) {
                require_sse(c, name);
                parse_expr(c); expect_tok(c, UTOK_RPAREN, "expected ')'");
                emit_b(c, 0xF2); emit_b(c, 0x48); emit_b(c, 0x0F); emit_b(c, 0x2A); emit_b(c, 0xC0);
                emit_b(c, 0x66); emit_b(c, 0x48); emit_b(c, 0x0F); emit_b(c, 0x7E); emit_b(c, 0xC0);
                return;
            }
            if (strcmp(name, "f64_to_int") == 0) {
                require_sse(c, name);
                parse_expr_as_kind(c, VK_F64); expect_tok(c, UTOK_RPAREN, "expected ')'");
                emit_b(c, 0x66); emit_b(c, 0x48); emit_b(c, 0x0F); emit_b(c, 0x6E); emit_b(c, 0xC0);
                emit_b(c, 0xF2); emit_b(c, 0x48); emit_b(c, 0x0F); emit_b(c, 0x2C); emit_b(c, 0xC0);
                return;
            }
            if (strcmp(name, "f64_add") == 0 || strcmp(name, "f64_sub") == 0 ||
                strcmp(name, "f64_mul") == 0 || strcmp(name, "f64_div") == 0 ||
                strcmp(name, "f64_min") == 0 || strcmp(name, "f64_max") == 0) {
                require_sse(c, name);
                parse_expr_as_kind(c, VK_F64); emit_push_reg(c, GPR_RAX);
                expect_tok(c, UTOK_COMMA, "expected ','");
                parse_expr_as_kind(c, VK_F64); expect_tok(c, UTOK_RPAREN, "expected ')'");
                emit_pop_reg(c, GPR_RCX);
                emit_b(c, 0x66); emit_b(c, 0x48); emit_b(c, 0x0F); emit_b(c, 0x6E); emit_b(c, 0xC1);
                emit_b(c, 0x66); emit_b(c, 0x48); emit_b(c, 0x0F); emit_b(c, 0x6E); emit_b(c, 0xC8);
                uint8_t op = (name[4] == 'a') ? 0x58 : (name[4] == 's') ? 0x5C :
                             (name[4] == 'd') ? 0x5E : (name[4] == 'm' && name[5] == 'u') ? 0x59 :
                             (name[4] == 'm' && name[5] == 'i') ? 0x5D : 0x5F;
                emit_b(c, 0xF2); emit_b(c, 0x0F); emit_b(c, op); emit_b(c, 0xC1);
                emit_b(c, 0x66); emit_b(c, 0x48); emit_b(c, 0x0F); emit_b(c, 0x7E); emit_b(c, 0xC0);
                return;
            }
            if (strcmp(name, "f64_lt") == 0 || strcmp(name, "f64_gt") == 0) {
                require_sse(c, name);
                parse_expr_as_kind(c, VK_F64); emit_push_reg(c, GPR_RAX);
                expect_tok(c, UTOK_COMMA, "expected ','");
                parse_expr_as_kind(c, VK_F64); expect_tok(c, UTOK_RPAREN, "expected ')'");
                emit_pop_reg(c, GPR_RCX);
                emit_b(c, 0x66); emit_b(c, 0x48); emit_b(c, 0x0F); emit_b(c, 0x6E); emit_b(c, 0xC1);
                emit_b(c, 0x66); emit_b(c, 0x48); emit_b(c, 0x0F); emit_b(c, 0x6E); emit_b(c, 0xC8);
                if (name[4] == 'g') {
                    emit_b(c, 0x66); emit_b(c, 0x0F); emit_b(c, 0x2E); emit_b(c, 0xC1); /* ucomisd xmm0, xmm1 */
                } else {
                    emit_b(c, 0x66); emit_b(c, 0x0F); emit_b(c, 0x2E); emit_b(c, 0xC8); /* ucomisd xmm1, xmm0 */
                }
                emit_b(c, 0x0F); emit_b(c, 0x97); emit_b(c, 0xC0); /* seta al */
                emit_b(c, 0x48); emit_b(c, 0x0F); emit_b(c, 0xB6); emit_b(c, 0xC0); /* movzx rax, al */
                return;
            }
            if (strcmp(name, "f64_sqrt") == 0) {
                require_sse(c, name);
                parse_expr_as_kind(c, VK_F64); expect_tok(c, UTOK_RPAREN, "expected ')'");
                emit_b(c, 0x66); emit_b(c, 0x48); emit_b(c, 0x0F); emit_b(c, 0x6E); emit_b(c, 0xC0); /* movq xmm0, rax */
                emit_b(c, 0xF2); emit_b(c, 0x0F); emit_b(c, 0x51); emit_b(c, 0xC0); /* sqrtsd xmm0, xmm0 */
                emit_b(c, 0x66); emit_b(c, 0x48); emit_b(c, 0x0F); emit_b(c, 0x7E); emit_b(c, 0xC0); /* movq rax, xmm0 */
                return;
            }
            if (strcmp(name, "f64_neg") == 0 || strcmp(name, "f64_abs") == 0) {
                parse_expr_as_kind(c, VK_F64); expect_tok(c, UTOK_RPAREN, "expected ')'");
                emit_b(c, 0x48); emit_b(c, 0xB9); /* movabs rcx, mask */
                if (name[4] == 'n') {
                    emit_u64(c, 0x8000000000000000ULL);
                    emit_b(c, 0x48); emit_b(c, 0x31); emit_b(c, 0xC8); /* xor rax, rcx */
                } else {
                    emit_u64(c, 0x7FFFFFFFFFFFFFFFULL);
                    emit_b(c, 0x48); emit_b(c, 0x21); emit_b(c, 0xC8); /* and rax, rcx */
                }
                return;
            }
            if (strcmp(name, "f32_abs") == 0) {
                parse_expr_as_kind(c, VK_F32); expect_tok(c, UTOK_RPAREN, "expected ')'");
                emit_b(c, 0x25); emit_u32(c, 0x7FFFFFFFu); /* and eax, 0x7FFFFFFF */
                return;
            }
            if (strcmp(name, "f32_floor") == 0 || strcmp(name, "f32_ceil") == 0 || strcmp(name, "f32_round") == 0 ||
                strcmp(name, "f64_floor") == 0 || strcmp(name, "f64_ceil") == 0 || strcmp(name, "f64_round") == 0) {
                require_sse(c, name);
                c->cpu_features |= CPU_FEAT_SSE42;
                bool is_f64 = (name[1] == '6');
                uint8_t mode = (name[4] == 'f') ? 9u : (name[4] == 'c') ? 10u : 8u; /* floor=9, ceil=10, nearest=8 */
                parse_expr_as_kind(c, is_f64 ? VK_F64 : VK_F32);
                expect_tok(c, UTOK_RPAREN, "expected ')'");
                if (is_f64) {
                    emit_b(c, 0x66); emit_b(c, 0x48); emit_b(c, 0x0F); emit_b(c, 0x6E); emit_b(c, 0xC0); /* movq xmm0, rax */
                    emit_b(c, 0x66); emit_b(c, 0x0F); emit_b(c, 0x3A); emit_b(c, 0x0B); emit_b(c, 0xC0); emit_b(c, mode); /* roundsd */
                    emit_b(c, 0x66); emit_b(c, 0x48); emit_b(c, 0x0F); emit_b(c, 0x7E); emit_b(c, 0xC0); /* movq rax, xmm0 */
                } else {
                    emit_b(c, 0x66); emit_b(c, 0x0F); emit_b(c, 0x6E); emit_b(c, 0xC0); /* movd xmm0, eax */
                    emit_b(c, 0x66); emit_b(c, 0x0F); emit_b(c, 0x3A); emit_b(c, 0x0A); emit_b(c, 0xC0); emit_b(c, mode); /* roundss */
                    emit_b(c, 0x66); emit_b(c, 0x0F); emit_b(c, 0x7E); emit_b(c, 0xC0); /* movd eax, xmm0 */
                }
                return;
            }
            if (strcmp(name, "f32_fma") == 0 || strcmp(name, "f64_fma") == 0) {
                require_sse(c, name);
                c->cpu_features |= CPU_FEAT_AVX | CPU_FEAT_FMA;
                bool is_f64 = (name[1] == '6');
                UValKind vk = is_f64 ? VK_F64 : VK_F32;
                parse_expr_as_kind(c, vk); emit_push_reg(c, GPR_RAX); /* a */
                expect_tok(c, UTOK_COMMA, "expected ','");
                parse_expr_as_kind(c, vk); emit_push_reg(c, GPR_RAX); /* b */
                expect_tok(c, UTOK_COMMA, "expected ','");
                parse_expr_as_kind(c, vk); expect_tok(c, UTOK_RPAREN, "expected ')'"); /* c in rax */
                emit_pop_reg(c, GPR_RCX); /* b in rcx */
                emit_pop_reg(c, GPR_RDX); /* a in rdx */
                if (is_f64) {
                    emit_b(c, 0x66); emit_b(c, 0x48); emit_b(c, 0x0F); emit_b(c, 0x6E); emit_b(c, 0xC2); /* movq xmm0, rdx (a) */
                    emit_b(c, 0x66); emit_b(c, 0x48); emit_b(c, 0x0F); emit_b(c, 0x6E); emit_b(c, 0xC9); /* movq xmm1, rcx (b) */
                    emit_b(c, 0x66); emit_b(c, 0x48); emit_b(c, 0x0F); emit_b(c, 0x6E); emit_b(c, 0xD0); /* movq xmm2, rax (c) */
                    emit_b(c, 0xC4); emit_b(c, 0xE2); emit_b(c, 0xF1); emit_b(c, 0xA9); emit_b(c, 0xC2); /* vfmadd213sd xmm0, xmm1, xmm2 */
                    emit_b(c, 0x66); emit_b(c, 0x48); emit_b(c, 0x0F); emit_b(c, 0x7E); emit_b(c, 0xC0); /* movq rax, xmm0 */
                } else {
                    emit_b(c, 0x66); emit_b(c, 0x0F); emit_b(c, 0x6E); emit_b(c, 0xC2); /* movd xmm0, edx (a) */
                    emit_b(c, 0x66); emit_b(c, 0x0F); emit_b(c, 0x6E); emit_b(c, 0xC9); /* movd xmm1, ecx (b) */
                    emit_b(c, 0x66); emit_b(c, 0x0F); emit_b(c, 0x6E); emit_b(c, 0xD0); /* movd xmm2, eax (c) */
                    emit_b(c, 0xC4); emit_b(c, 0xE2); emit_b(c, 0x71); emit_b(c, 0xA9); emit_b(c, 0xC2); /* vfmadd213ss xmm0, xmm1, xmm2 */
                    emit_b(c, 0x66); emit_b(c, 0x0F); emit_b(c, 0x7E); emit_b(c, 0xC0); /* movd eax, xmm0 */
                }
                return;
            }
            /* Linux x86-64 raw syscall: syscallN(num, a0..aN-1) -> rax (zero libc!) */
            int syscall_args = syscall_intrinsic_arity(name);
            if (syscall_args >= 0) {
                require_unsafe(c, name);
                emit_raw_syscall(c, syscall_args);
                return;
            }
            /* Debug bounds_check(idx, len): traps under --sanitize, zero cost in release */
            if (strcmp(name, "bounds_check") == 0) {
                parse_expr(c); emit_push_reg(c, GPR_RAX);
                expect_tok(c, UTOK_COMMA, "expected ','");
                parse_expr(c); expect_tok(c, UTOK_RPAREN, "expected ')'");
                emit_pop_reg(c, GPR_RCX); /* rcx = idx, rax = len */
                if (c->sanitize) {
                    /* unsigned cmp rcx, rax; jb ok */
                    emit_b(c, 0x48); emit_b(c, 0x39); emit_b(c, 0xC1);
                    emit_b(c, 0x0F); emit_b(c, 0x82);
                    size_t jb_off = c->text_len; emit_u32(c, 0);
                    if (c->freestanding) {
                        emit_b(c, 0x0F); emit_b(c, 0x0B);
                    } else {
                        emit_report_and_exit(c, "SANITIZER: OUT OF BOUNDS", c->line);
                    }
                    patch_i32(c, jb_off, (int32_t)(c->text_len - (jb_off + 4)));
                }
                return;
            }
            /* assert(cond) */
            if (strcmp(name, "assert") == 0) {
                int aline = c->line;
                parse_expr(c);
                expect_tok(c, UTOK_RPAREN, "expected ')'");
                emit_b(c, 0x48); emit_b(c, 0x85); emit_b(c, 0xC0); /* test rax, rax */
                emit_b(c, 0x0F); emit_b(c, 0x85);                  /* jnz ok */
                size_t jnz_off = c->text_len; emit_u32(c, 0);
                if (c->freestanding) {
                    emit_b(c, 0x0F); emit_b(c, 0x0B); /* ud2: zero-libc hardware trap */
                } else {
                    emit_report_and_exit(c, "ASSERT FAILED", aline);
                }
                patch_i32(c, jnz_off, (int32_t)(c->text_len - (jnz_off + 4)));
                return;
            }
            /* fn_addr(func_name) -> function pointer in rax */
            if (strcmp(name, "fn_addr") == 0) {
                char fname[64];
                copy_str64(fname, c->cur.text);
                expect_tok(c, UTOK_IDENT, "expected function name in fn_addr()");
                expect_tok(c, UTOK_RPAREN, "expected ')'");
                emit_symbol_addr_rax(c, find_or_add_func(c, fname, true));
                return;
            }
            /* call_fn(fp, a0..a5) -> indirect call via r10 (enables HAL vtables) */
            if (strcmp(name, "call_fn") == 0) {
                require_unsafe(c, name);
                parse_expr(c); /* fp */
                emit_push_reg(c, GPR_RAX);
                int nargs = 0;
                while (c->cur.kind == UTOK_COMMA) {
                    next_tok(c);
                    parse_expr(c);
                    emit_push_reg(c, GPR_RAX);
                    nargs++;
                }
                expect_tok(c, UTOK_RPAREN, "expected ')'");
                if (nargs > 6) { u_err(c, "call_fn supports max 6 arguments"); return; }
                if (c->win64) {
                    /* Win64 ABI: rcx, rdx, r8, r9; args 4..5 on stack above 32-byte shadow space.
                     * Stack currently holds (top to bottom): arg_{nargs-1} .. arg_0, fp. */
                    const int win_gprs[4] = { GPR_RCX, GPR_RDX, GPR_R8, GPR_R9 };
                    int reg_n = nargs < 4 ? nargs : 4;
                    int overflow = nargs > 4 ? nargs - 4 : 0;
                    for (int k = 0; k < reg_n; k++) {
                        int32_t disp = (nargs - 1 - k) * 8;
                        int reg = win_gprs[k];
                        emit_rex(c, 1, reg >> 3, 0, 0);
                        emit_b(c, 0x8B);
                        emit_b(c, (uint8_t)(0x84 | ((reg & 7) << 3))); emit_b(c, 0x24);
                        emit_u32(c, (uint32_t)disp);
                    }
                    /* Load fp into r10 from [rsp + nargs*8] */
                    emit_rex(c, 1, 1, 0, 0);
                    emit_b(c, 0x8B); emit_b(c, 0x94); emit_b(c, 0x24);
                    emit_u32(c, (uint32_t)(nargs * 8));

                    int need_pad = ((c->push_depth + overflow) & 1) ? 1 : 0;
                    if (need_pad) {
                        emit_b(c, 0x48); emit_b(c, 0x83); emit_b(c, 0xEC); emit_b(c, 0x08);
                    }
                    for (int m = overflow - 1; m >= 0; m--) {
                        int k = 4 + m;
                        int pushed_so_far = (overflow - 1 - m) + need_pad;
                        int32_t disp = (nargs - 1 - k + pushed_so_far) * 8;
                        emit_b(c, 0x48); emit_b(c, 0x8B); emit_b(c, 0x84); emit_b(c, 0x24);
                        emit_u32(c, (uint32_t)disp);
                        emit_b(c, 0x50); /* push rax */
                    }
                    emit_b(c, 0x48); emit_b(c, 0x83); emit_b(c, 0xEC); emit_b(c, 32); /* 32B shadow space */
                    emit_b(c, 0x31); emit_b(c, 0xC0); /* xor eax, eax */
                    if (c->return_thunk) {
                        int rt = find_or_add_func(c, "__x86_indirect_thunk_r10", true);
                        emit_b(c, 0xE8);
                        add_reloc(c, c->text_len, rt, R_X86_64_PLT32, -4);
                        emit_u32(c, 0);
                    } else {
                        emit_b(c, 0x41); emit_b(c, 0xFF); emit_b(c, 0xD2); /* call r10 */
                    }
                    int32_t total_clean = 32 + (overflow + need_pad + nargs + 1) * 8;
                    emit_b(c, 0x48); emit_b(c, 0x81); emit_b(c, 0xC4); emit_u32(c, (uint32_t)total_clean);
                    c->push_depth -= (nargs + 1);
                    return;
                }
                for (int i = nargs - 1; i >= 0; i--) {
                    if (i == 0) emit_pop_reg(c, GPR_RDI);
                    else if (i == 1) emit_pop_reg(c, GPR_RSI);
                    else if (i == 2) emit_pop_reg(c, GPR_RDX);
                    else if (i == 3) emit_pop_reg(c, GPR_RCX);
                    else if (i == 4) emit_pop_reg(c, GPR_R8);
                    else if (i == 5) emit_pop_reg(c, GPR_R9);
                }
                emit_pop_reg(c, GPR_R10); /* fp into r10 */
                bool pad = (c->push_depth & 1) != 0;
                if (pad) { emit_b(c, 0x48); emit_b(c, 0x83); emit_b(c, 0xEC); emit_b(c, 0x08); }
                emit_b(c, 0x31); emit_b(c, 0xC0); /* xor eax, eax */
                if (c->return_thunk) {
                    /* Retpoline indirect call via __x86_indirect_thunk_r10 (Spectre v2 safe) */
                    int rt = find_or_add_func(c, "__x86_indirect_thunk_r10", true);
                    emit_b(c, 0xE8);
                    add_reloc(c, c->text_len, rt, R_X86_64_PLT32, -4);
                    emit_u32(c, 0);
                } else {
                    emit_b(c, 0x41); emit_b(c, 0xFF); emit_b(c, 0xD2); /* call r10 */
                }
                if (pad) { emit_b(c, 0x48); emit_b(c, 0x83); emit_b(c, 0xC4); emit_b(c, 0x08); }
                return;
            }
            /* Unsigned comparisons: ult/ule/ugt/uge(a, b) */
            if (strcmp(name, "ult") == 0 || strcmp(name, "ule") == 0 ||
                strcmp(name, "ugt") == 0 || strcmp(name, "uge") == 0) {
                parse_expr(c);
                emit_push_reg(c, GPR_RAX);
                expect_tok(c, UTOK_COMMA, "expected ','");
                parse_expr(c);
                expect_tok(c, UTOK_RPAREN, "expected ')'");
                emit_pop_reg(c, GPR_RCX);
                emit_b(c, 0x48); emit_b(c, 0x39); emit_b(c, 0xC1); /* cmp rcx, rax */
                uint8_t cc = 0x92; /* setb (ult) */
                if (name[1] == 'l' && name[2] == 'e') cc = 0x96; /* setbe */
                else if (name[1] == 'g' && name[2] == 't') cc = 0x97; /* seta */
                else if (name[1] == 'g' && name[2] == 'e') cc = 0x93; /* setae */
                emit_b(c, 0x0F); emit_b(c, cc); emit_b(c, 0xC0);
                emit_b(c, 0x48); emit_b(c, 0x0F); emit_b(c, 0xB6); emit_b(c, 0xC0);
                return;
            }
            /* Unsigned division/modulo: udiv(a, b), umod(a, b) */
            if (strcmp(name, "udiv") == 0 || strcmp(name, "umod") == 0) {
                parse_expr(c);
                emit_push_reg(c, GPR_RAX);
                expect_tok(c, UTOK_COMMA, "expected ','");
                parse_expr(c);
                expect_tok(c, UTOK_RPAREN, "expected ')'");
                emit_pop_reg(c, GPR_RCX);
                emit_b(c, 0x48); emit_b(c, 0x91); /* xchg rax, rcx => rax=a, rcx=b */
                emit_b(c, 0x31); emit_b(c, 0xD2); /* xor edx, edx */
                emit_b(c, 0x48); emit_b(c, 0xF7); emit_b(c, 0xF1); /* div rcx */
                if (name[1] == 'm') { emit_b(c, 0x48); emit_b(c, 0x89); emit_b(c, 0xD0); }
                return;
            }
            /* 32-bit wrapping arithmetic (zero-extends to 64-bit rax; cuts & 0xFFFFFFFF in crypto) */
            if (strcmp(name, "add32") == 0 || strcmp(name, "sub32") == 0) {
                parse_expr(c); emit_push_reg(c, GPR_RAX);
                expect_tok(c, UTOK_COMMA, "expected ','");
                parse_expr(c); expect_tok(c, UTOK_RPAREN, "expected ')'");
                emit_pop_reg(c, GPR_RCX);
                if (name[0] == 'a') {
                    emit_b(c, 0x01); emit_b(c, 0xC8); /* add eax, ecx */
                } else {
                    emit_b(c, 0x29); emit_b(c, 0xC1); /* sub ecx, eax */
                    emit_b(c, 0x89); emit_b(c, 0xC8); /* mov eax, ecx */
                }
                return;
            }
            if (strcmp(name, "not32") == 0) {
                parse_expr(c); expect_tok(c, UTOK_RPAREN, "expected ')'");
                emit_b(c, 0xF7); emit_b(c, 0xD0); /* not eax (zero-extends to rax) */
                return;
            }
            /* Hardware byte-swap intrinsics for wire protocols: bswap16/32/64(x) */
            if (strcmp(name, "bswap64") == 0) {
                parse_expr(c); expect_tok(c, UTOK_RPAREN, "expected ')'");
                emit_b(c, 0x48); emit_b(c, 0x0F); emit_b(c, 0xC8); /* bswap rax */
                return;
            }
            if (strcmp(name, "bswap32") == 0) {
                parse_expr(c); expect_tok(c, UTOK_RPAREN, "expected ')'");
                emit_b(c, 0x0F); emit_b(c, 0xC8); /* bswap eax (zero-extends to rax) */
                return;
            }
            if (strcmp(name, "bswap16") == 0) {
                parse_expr(c); expect_tok(c, UTOK_RPAREN, "expected ')'");
                emit_b(c, 0x0F); emit_b(c, 0xB7); emit_b(c, 0xC0); /* movzx eax, ax */
                emit_b(c, 0x86); emit_b(c, 0xC4);                 /* xchg al, ah */
                return;
            }
            /* Bit-manipulation intrinsics for codecs/bitreaders: clz64, ctz64, popcnt64, pext64, bzhi64 */
            if (strcmp(name, "clz64") == 0 || strcmp(name, "ctz64") == 0 || strcmp(name, "popcnt64") == 0) {
                parse_expr(c); expect_tok(c, UTOK_RPAREN, "expected ')'");
                uint8_t op2 = (name[1] == 'l') ? 0xBD : (name[1] == 't') ? 0xBC : 0xB8;
                c->cpu_features |= (name[1] == 'l') ? CPU_FEAT_LZCNT : (name[1] == 't') ? CPU_FEAT_BMI1 : CPU_FEAT_POPCNT;
                emit_b(c, 0xF3); emit_b(c, 0x48); emit_b(c, 0x0F); emit_b(c, op2); emit_b(c, 0xC0);
                return;
            }
            if (strcmp(name, "pext64") == 0 || strcmp(name, "bzhi64") == 0) {
                parse_expr(c); emit_push_reg(c, GPR_RAX); /* src */
                expect_tok(c, UTOK_COMMA, "expected ','");
                parse_expr(c); expect_tok(c, UTOK_RPAREN, "expected ')'"); /* mask/idx in rax */
                emit_pop_reg(c, GPR_RCX); /* src in rcx */
                c->cpu_features |= CPU_FEAT_BMI2;
                if (name[0] == 'p') {
                    /* pext rax, rcx, rax (BMI2: VEX.LZ.F3.0F38.W1 F5 /r) */
                    emit_b(c, 0xC4); emit_b(c, 0xE2); emit_b(c, 0xF2); emit_b(c, 0xF5); emit_b(c, 0xC0);
                } else {
                    /* bzhi rax, rcx, rax (BMI2: VEX.LZ.0F38.W1 F5 /r) */
                    emit_b(c, 0xC4); emit_b(c, 0xE2); emit_b(c, 0xF8); emit_b(c, 0xF5); emit_b(c, 0xC1);
                }
                return;
            }
            /* 32-bit & 64-bit rotates: ror32/rol32/ror64/rol64 (ChaCha20 / SHA-256 / xxHash) */
            if (strcmp(name, "ror32") == 0 || strcmp(name, "rol32") == 0 ||
                strcmp(name, "ror64") == 0 || strcmp(name, "rol64") == 0) {
                bool is64 = (name[3] == '6');
                parse_expr(c);
                emit_push_reg(c, GPR_RAX);
                expect_tok(c, UTOK_COMMA, "expected ','");
                parse_expr(c);
                expect_tok(c, UTOK_RPAREN, "expected ')'");
                emit_pop_reg(c, GPR_RCX);
                emit_b(c, 0x48); emit_b(c, 0x91); /* xchg rax, rcx => eax/rax=x, cl=n */
                if (is64) emit_b(c, 0x48);
                emit_b(c, 0xD3);
                emit_b(c, name[2] == 'r' ? 0xC8 : 0xC0);
                return;
            }
            /* Atomic 64-bit CAS: atomic_cas64(ptr, expected, desired) -> old value */
            if (strcmp(name, "atomic_cas64") == 0) {
                require_unsafe(c, name);
                parse_expr(c); emit_push_reg(c, GPR_RAX); /* ptr */
                expect_tok(c, UTOK_COMMA, "expected ','");
                parse_expr(c); emit_push_reg(c, GPR_RAX); /* expected */
                expect_tok(c, UTOK_COMMA, "expected ','");
                parse_expr(c); /* desired in rax */
                expect_tok(c, UTOK_RPAREN, "expected ')'");
                emit_mov_rr(c, GPR_RDX, GPR_RAX);         /* rdx = desired */
                emit_pop_reg(c, GPR_RAX);                 /* rax = expected */
                emit_pop_reg(c, GPR_RCX);                 /* rcx = ptr */
                /* lock cmpxchg [rcx], rdx */
                emit_b(c, 0xF0); emit_b(c, 0x48); emit_b(c, 0x0F); emit_b(c, 0xB1); emit_b(c, 0x11);
                return;
            }
            /* Ring-0 / Hardware intrinsics: rdtsc, mfence, pause, cli, sti, hlt, inb/outb/inw/outw/inl/outl */
            if (strcmp(name, "rdtsc") == 0) {
                expect_tok(c, UTOK_RPAREN, "expected ')'");
                emit_b(c, 0x0F); emit_b(c, 0x31);                 /* rdtsc */
                emit_b(c, 0x48); emit_b(c, 0xC1); emit_b(c, 0xE2); emit_b(c, 0x20); /* shl rdx, 32 */
                emit_b(c, 0x48); emit_b(c, 0x09); emit_b(c, 0xD0); /* or rax, rdx */
                return;
            }
            if (strcmp(name, "mfence") == 0 || strcmp(name, "pause") == 0 ||
                strcmp(name, "cli") == 0 || strcmp(name, "sti") == 0 || strcmp(name, "hlt") == 0) {
                if (name[0] != 'p') require_unsafe(c, name);
                expect_tok(c, UTOK_RPAREN, "expected ')'");
                if (name[0] == 'm') { emit_b(c, 0x0F); emit_b(c, 0xAE); emit_b(c, 0xF0); }
                else if (name[0] == 'p') { emit_b(c, 0xF3); emit_b(c, 0x90); }
                else if (name[0] == 'c') emit_b(c, 0xFA);
                else if (name[0] == 's') emit_b(c, 0xFB);
                else emit_b(c, 0xF4);
                return;
            }
            if (strcmp(name, "inb") == 0 || strcmp(name, "inw") == 0 || strcmp(name, "inl") == 0) {
                require_unsafe(c, name);
                parse_expr(c);
                expect_tok(c, UTOK_RPAREN, "expected ')'");
                emit_b(c, 0x89); emit_b(c, 0xC2); /* mov edx, eax */
                emit_b(c, 0x31); emit_b(c, 0xC0); /* xor eax, eax */
                if (name[2] == 'b') emit_b(c, 0xEC);
                else if (name[2] == 'w') { emit_b(c, 0x66); emit_b(c, 0xED); }
                else emit_b(c, 0xED);
                return;
            }
            if (strcmp(name, "outb") == 0 || strcmp(name, "outw") == 0 || strcmp(name, "outl") == 0) {
                require_unsafe(c, name);
                parse_expr(c); emit_push_reg(c, GPR_RAX); /* port */
                expect_tok(c, UTOK_COMMA, "expected ','");
                parse_expr(c); /* val in eax */
                expect_tok(c, UTOK_RPAREN, "expected ')'");
                emit_pop_reg(c, GPR_RDX); /* port in dx */
                if (name[3] == 'b') emit_b(c, 0xEE);
                else if (name[3] == 'w') { emit_b(c, 0x66); emit_b(c, 0xEF); }
                else emit_b(c, 0xEF);
                return;
            }
            /* Privileged Ring-0 x86-64 intrinsics: MSRs, CR0/2/3/4, TLB, GDT/IDT/TSS, SWAPGS, SVM VMRUN */
            if (strcmp(name, "rdmsr") == 0) {
                require_unsafe(c, name);
                parse_expr(c); expect_tok(c, UTOK_RPAREN, "expected ')'");
                emit_b(c, 0x89); emit_b(c, 0xC1);                                   /* mov ecx, eax */
                emit_b(c, 0x0F); emit_b(c, 0x32);                                   /* rdmsr */
                emit_b(c, 0x48); emit_b(c, 0xC1); emit_b(c, 0xE2); emit_b(c, 0x20); /* shl rdx, 32 */
                emit_b(c, 0x48); emit_b(c, 0x09); emit_b(c, 0xD0);                  /* or rax, rdx */
                return;
            }
            if (strcmp(name, "wrmsr") == 0) {
                require_unsafe(c, name);
                parse_expr(c); emit_push_reg(c, GPR_RAX); /* msr */
                expect_tok(c, UTOK_COMMA, "expected ','");
                parse_expr(c); expect_tok(c, UTOK_RPAREN, "expected ')'"); /* val in rax */
                emit_pop_reg(c, GPR_RCX); /* msr in ecx */
                emit_b(c, 0x48); emit_b(c, 0x89); emit_b(c, 0xC2);                  /* mov rdx, rax */
                emit_b(c, 0x48); emit_b(c, 0xC1); emit_b(c, 0xEA); emit_b(c, 0x20); /* shr rdx, 32 */
                emit_b(c, 0x0F); emit_b(c, 0x30);                                   /* wrmsr */
                return;
            }
            if (strcmp(name, "read_cr0") == 0 || strcmp(name, "read_cr2") == 0 ||
                strcmp(name, "read_cr3") == 0 || strcmp(name, "read_cr4") == 0) {
                require_unsafe(c, name);
                expect_tok(c, UTOK_RPAREN, "expected ')'");
                uint8_t mr = (name[7] == '0') ? 0xC0 : (name[7] == '2') ? 0xD0 :
                             (name[7] == '3') ? 0xD8 : 0xE0;
                emit_b(c, 0x0F); emit_b(c, 0x20); emit_b(c, mr); /* mov rax, crN */
                return;
            }
            if (strcmp(name, "write_cr0") == 0 || strcmp(name, "write_cr3") == 0 ||
                strcmp(name, "write_cr4") == 0) {
                require_unsafe(c, name);
                parse_expr(c); expect_tok(c, UTOK_RPAREN, "expected ')'");
                uint8_t mr = (name[8] == '0') ? 0xC0 : (name[8] == '3') ? 0xD8 : 0xE0;
                emit_b(c, 0x0F); emit_b(c, 0x22); emit_b(c, mr); /* mov crN, rax */
                return;
            }
            if (strcmp(name, "invlpg") == 0 || strcmp(name, "lgdt") == 0 ||
                strcmp(name, "lidt") == 0   || strcmp(name, "ltr") == 0  ||
                strcmp(name, "vmrun") == 0) {
                require_unsafe(c, name);
                parse_expr(c); expect_tok(c, UTOK_RPAREN, "expected ')'");
                if (name[0] == 'i') { emit_b(c, 0x0F); emit_b(c, 0x01); emit_b(c, 0x38); }      /* invlpg [rax] */
                else if (name[1] == 'g') { emit_b(c, 0x0F); emit_b(c, 0x01); emit_b(c, 0x10); } /* lgdt [rax] */
                else if (name[1] == 'i') { emit_b(c, 0x0F); emit_b(c, 0x01); emit_b(c, 0x18); } /* lidt [rax] */
                else if (name[1] == 't') { emit_b(c, 0x0F); emit_b(c, 0x00); emit_b(c, 0xD8); } /* ltr ax */
                else { emit_b(c, 0x0F); emit_b(c, 0x01); emit_b(c, 0xD8); }                     /* vmrun */
                return;
            }
            if (strcmp(name, "swapgs") == 0) {
                require_unsafe(c, name);
                expect_tok(c, UTOK_RPAREN, "expected ')'");
                emit_b(c, 0x0F); emit_b(c, 0x01); emit_b(c, 0xF8); /* swapgs */
                return;
            }
            if (strcmp(name, "atomic_add32") == 0 || strcmp(name, "atomic_xchg32") == 0) {
                require_unsafe(c, name);
                parse_expr(c); emit_push_reg(c, GPR_RAX); /* ptr */
                expect_tok(c, UTOK_COMMA, "expected ','");
                parse_expr(c); expect_tok(c, UTOK_RPAREN, "expected ')'"); /* val in eax */
                emit_pop_reg(c, GPR_RCX); /* ptr in rcx */
                if (name[7] == 'a') {
                    emit_b(c, 0xF0); emit_b(c, 0x0F); emit_b(c, 0xC1); emit_b(c, 0x01); /* lock xadd dword ptr [rcx], eax */
                } else {
                    emit_b(c, 0x87); emit_b(c, 0x01); /* xchg dword ptr [rcx], eax */
                }
                return;
            }
            if (strcmp(name, "atomic_cas32") == 0 || strcmp(name, "cas32") == 0) {
                require_unsafe(c, name);
                parse_expr(c); emit_push_reg(c, GPR_RAX); /* ptr */
                expect_tok(c, UTOK_COMMA, "expected ','");
                parse_expr(c); emit_push_reg(c, GPR_RAX); /* expected */
                expect_tok(c, UTOK_COMMA, "expected ','");
                parse_expr(c); expect_tok(c, UTOK_RPAREN, "expected ')'"); /* desired in eax */
                emit_b(c, 0x89); emit_b(c, 0xC2); /* mov edx, eax (desired) */
                emit_pop_reg(c, GPR_RAX);          /* expected in eax */
                emit_pop_reg(c, GPR_RCX);          /* ptr in rcx */
                emit_b(c, 0xF0); emit_b(c, 0x0F); emit_b(c, 0xB1); emit_b(c, 0x11); /* lock cmpxchg dword ptr [rcx], edx */
                return;
            }
            if (strcmp(name, "umulh64") == 0 || strcmp(name, "smulh64") == 0) {
                bool is_signed = (name[0] == 's');
                parse_expr(c); emit_push_reg(c, GPR_RAX); /* a */
                expect_tok(c, UTOK_COMMA, "expected ','");
                parse_expr(c); expect_tok(c, UTOK_RPAREN, "expected ')'"); /* b in rax */
                emit_pop_reg(c, GPR_RCX); /* a in rcx */
                emit_b(c, 0x48); emit_b(c, 0xF7); emit_b(c, is_signed ? 0xE9 : 0xE1); /* imul/mul rcx */
                emit_b(c, 0x48); emit_b(c, 0x89); emit_b(c, 0xD0); /* mov rax, rdx */
                return;
            }
            if (strcmp(name, "udiv64") == 0 || strcmp(name, "urem64") == 0) {
                bool is_rem = (name[1] == 'r');
                parse_expr(c); emit_push_reg(c, GPR_RAX); /* a */
                expect_tok(c, UTOK_COMMA, "expected ','");
                parse_expr(c); expect_tok(c, UTOK_RPAREN, "expected ')'"); /* b in rax */
                emit_b(c, 0x48); emit_b(c, 0x89); emit_b(c, 0xC1); /* mov rcx, rax (b) */
                emit_pop_reg(c, GPR_RAX); /* a in rax */
                emit_b(c, 0x31); emit_b(c, 0xD2); /* xor edx, edx */
                emit_b(c, 0x48); emit_b(c, 0xF7); emit_b(c, 0xF1); /* div rcx */
                if (is_rem) { emit_b(c, 0x48); emit_b(c, 0x89); emit_b(c, 0xD0); } /* mov rax, rdx */
                return;
            }
            if (strcmp(name, "rdtscp") == 0) {
                expect_tok(c, UTOK_RPAREN, "expected ')'");
                emit_b(c, 0x0F); emit_b(c, 0x01); emit_b(c, 0xF9); /* rdtscp */
                emit_b(c, 0x48); emit_b(c, 0xC1); emit_b(c, 0xE2); emit_b(c, 32); /* shl rdx, 32 */
                emit_b(c, 0x48); emit_b(c, 0x09); emit_b(c, 0xD0); /* or rax, rdx */
                return;
            }
            if (strcmp(name, "atomic_and64") == 0 || strcmp(name, "atomic_or64") == 0) {
                require_unsafe(c, name);
                bool is_or = (name[7] == 'o');
                parse_expr(c); emit_push_reg(c, GPR_RAX); /* ptr */
                expect_tok(c, UTOK_COMMA, "expected ','");
                parse_expr(c); expect_tok(c, UTOK_RPAREN, "expected ')'"); /* mask in rax */
                emit_b(c, 0x49); emit_b(c, 0x89); emit_b(c, 0xC0); /* mov r8, rax (mask) */
                emit_pop_reg(c, GPR_RCX); /* ptr in rcx */
                emit_b(c, 0x48); emit_b(c, 0x8B); emit_b(c, 0x01); /* mov rax, [rcx] */
                size_t loop = c->text_len;
                emit_b(c, 0x48); emit_b(c, 0x89); emit_b(c, 0xC2); /* mov rdx, rax */
                emit_b(c, 0x4C); emit_b(c, is_or ? 0x09 : 0x21); emit_b(c, 0xC2); /* or/and rdx, r8 */
                emit_b(c, 0xF0); emit_b(c, 0x48); emit_b(c, 0x0F); emit_b(c, 0xB1); emit_b(c, 0x11); /* lock cmpxchg [rcx], rdx */
                emit_b(c, 0x75); emit_b(c, (uint8_t)(int8_t)(loop - (c->text_len + 1))); /* jne loop */
                return;
            }
            if (strcmp(name, "atomic_add64") == 0 || strcmp(name, "atomic_xchg64") == 0) {
                require_unsafe(c, name);
                parse_expr(c); emit_push_reg(c, GPR_RAX); /* ptr */
                expect_tok(c, UTOK_COMMA, "expected ','");
                parse_expr(c); expect_tok(c, UTOK_RPAREN, "expected ')'"); /* val in rax */
                emit_pop_reg(c, GPR_RCX); /* ptr in rcx */
                if (name[7] == 'a') {
                    emit_b(c, 0xF0); emit_b(c, 0x48); emit_b(c, 0x0F); emit_b(c, 0xC1); emit_b(c, 0x01); /* lock xadd [rcx], rax */
                } else {
                    emit_b(c, 0x48); emit_b(c, 0x87); emit_b(c, 0x01); /* xchg [rcx], rax */
                }
                return;
            }
            if (strcmp(name, "cas64") == 0) {
                require_unsafe(c, name);
                parse_expr(c); emit_push_reg(c, GPR_RAX); /* ptr */
                expect_tok(c, UTOK_COMMA, "expected ','");
                parse_expr(c); emit_push_reg(c, GPR_RAX); /* expected */
                expect_tok(c, UTOK_COMMA, "expected ','");
                parse_expr(c); expect_tok(c, UTOK_RPAREN, "expected ')'"); /* desired in rax */
                emit_b(c, 0x48); emit_b(c, 0x89); emit_b(c, 0xC2); /* mov rdx, rax (desired) */
                emit_pop_reg(c, GPR_RAX);                          /* expected in rax */
                emit_pop_reg(c, GPR_RCX);                          /* ptr in rcx */
                emit_b(c, 0xF0); emit_b(c, 0x48); emit_b(c, 0x0F); emit_b(c, 0xB1); emit_b(c, 0x11); /* lock cmpxchg [rcx], rdx */
                return;
            }
            if (strcmp(name, "crc32q") == 0) {
                parse_expr(c); emit_push_reg(c, GPR_RAX); /* acc */
                expect_tok(c, UTOK_COMMA, "expected ','");
                parse_expr(c); expect_tok(c, UTOK_RPAREN, "expected ')'"); /* val in rax */
                emit_b(c, 0x48); emit_b(c, 0x89); emit_b(c, 0xC1); /* mov rcx, rax (val) */
                emit_pop_reg(c, GPR_RAX);                          /* acc in rax */
                c->cpu_features |= CPU_FEAT_SSE42;
                emit_b(c, 0xF2); emit_b(c, 0x48); emit_b(c, 0x0F); emit_b(c, 0x38); emit_b(c, 0xF1); emit_b(c, 0xC1); /* crc32 rax, rcx */
                return;
            }
            if (strcmp(name, "prefetch") == 0) {
                parse_expr(c); expect_tok(c, UTOK_RPAREN, "expected ')'");
                emit_b(c, 0x0F); emit_b(c, 0x18); emit_b(c, 0x08); /* prefetcht0 [rax] */
                return;
            }
            if (strcmp(name, "mfence") == 0) {
                expect_tok(c, UTOK_RPAREN, "expected ')'");
                emit_b(c, 0x0F); emit_b(c, 0xAE); emit_b(c, 0xF0); /* mfence */
                return;
            }
            if (strcmp(name, "pause") == 0) {
                expect_tok(c, UTOK_RPAREN, "expected ')'");
                emit_b(c, 0xF3); emit_b(c, 0x90); /* pause */
                return;
            }

            if (strcmp(name, "gpu_launch") == 0) {
                if (c->fn_is_safe) {
                    u_err(c, "@safe fn cannot call 'gpu_launch': @gpu kernels take raw device pointers "
                             "(call it from a @trusted fn)");
                    return;
                }
                report_gpu_launch_error(c);
                return;
            }

        ordinary_call:;
            if (user_fn && user_fn->is_gpu) {
                u_errf(c, "'%s' is a @gpu fn: launch it with gpu_launch(%s, gx, gy, gz, bx, by, bz, smem, args...)",
                       name, name);
                return;
            }
            if (c->fn_is_safe && user_fn && user_fn->is_system) {
                u_errf(c, "@safe fn cannot call @system fn '%s' (call it from a @trusted or @system fn)", name);
                return;
            }
            int nargs = 0;
            /* Copy: argument expressions may add funcs and realloc func_sigs. The index is
             * taken first because adding this one can realloc it too. */
            int callee_idx = find_or_add_func(c, name, true);
            if (c->fn_is_safe) note_call_from_safe_fn(c, callee_idx);
            const UFuncSig callee_sig = c->func_sigs[callee_idx];
            uint32_t double_mask = 0;
            while (c->cur.kind != UTOK_RPAREN && c->cur.kind != UTOK_EOF && !c->err) {
                parse_call_argument(c, &callee_sig, user_fn, nargs, &double_mask);
                emit_push_reg(c, GPR_RAX);
                nargs++;
                if (c->cur.kind == UTOK_COMMA) next_tok(c);
                else if (c->cur.kind != UTOK_RPAREN) { u_err(c, "expected ',' or ')' after call argument"); return; }
            }
            expect_tok(c, UTOK_RPAREN, "expected ')'");
            if (user_fn && nargs != user_fn->param_count) {
                u_errf(c, "function '%s' takes %d argument(s), got %d", name, user_fn->param_count, nargs);
                return;
            }
            emit_call(c, name, nargs, double_mask);
            return;
        }

        int lidx = find_local_idx(c, name);
        if (lidx >= 0) {
            emit_load_local(c, lidx);
            if (c->cur.kind == UTOK_ARROW || c->cur.kind == UTOK_LBRACK) {
                int sidx = c->locals[lidx].struct_idx >= 0 ? c->locals[lidx].struct_idx
                                                           : c->locals[lidx].arr_struct;
                parse_postfix_read_len(c, sidx, c->locals[lidx].arr_elem_sz, c->locals[lidx].arr_len,
                                       c->locals[lidx].arr_signed);
            }
            return;
        }

        int cidx = find_const(c, name);
        if (cidx >= 0) { emit_mov_rax_imm64(c, c->consts[cidx].val); return; }

        int gidx = find_global(c, name);
        if (gidx >= 0) {
            emit_global_addr_rax(c, gidx);
            if (c->cur.kind == UTOK_ARROW || c->cur.kind == UTOK_LBRACK) {
                parse_postfix_read_len(c, c->globals[gidx].struct_idx, c->globals[gidx].elem_size,
                                       c->globals[gidx].arr_len, false);
            }
            return;
        }

        u_err(c, "undefined identifier");
        return;
    }
    if (c->cur.kind == UTOK_BAD_NUMBER) { u_errf(c, "malformed number '%s'", c->cur.text); return; }
    u_err(c, "expected expression");
}

static void parse_primary(UComp *c) {
    parse_primary_operand(c);
    /* Typed locals and globals consumed their own `[i]` / `->f` chain. Indexing any other
     * operand (`f(x)[1]`, `(G)[1]`) reads untyped 8-byte elements, as on the IR path. */
    if (!c->err && (c->cur.kind == UTOK_LBRACK || c->cur.kind == UTOK_ARROW)) {
        parse_postfix_read_len(c, -1, 8, 0, false);
    }
}

static void parse_unary(UComp *c);

static void parse_unary_ops(UComp *c) {
    if (c->cur.kind == UTOK_MINUS) {
        next_tok(c);
        if (c->cur.kind == UTOK_FLOAT) {
            /* Flip IEEE-754 f32 sign bit instead of two's-complement integer neg! */
            uint32_t bits = (uint32_t)c->cur.ival ^ 0x80000000u;
            emit_mov_rax_imm64(c, (int64_t)bits);
            next_tok(c);
            return;
        }
        parse_unary(c);
        emit_b(c, 0x48); emit_b(c, 0xF7); emit_b(c, 0xD8);
        return;
    }
    if (c->cur.kind == UTOK_TILDE) {
        next_tok(c);
        parse_unary(c);
        emit_b(c, 0x48); emit_b(c, 0xF7); emit_b(c, 0xD0);
        return;
    }
    if (c->cur.kind == UTOK_BANG) {
        next_tok(c);
        parse_unary(c);
        emit_b(c, 0x48); emit_b(c, 0x85); emit_b(c, 0xC0);
        emit_b(c, 0x0F); emit_b(c, 0x94); emit_b(c, 0xC0);
        emit_b(c, 0x48); emit_b(c, 0x0F); emit_b(c, 0xB6); emit_b(c, 0xC0);
        return;
    }
    parse_primary(c);
}

/* Every nested sub-expression (unary chains, parens, call arguments, index
 * expressions) recurses through here, so this bounds the parser's C stack use. */
static void parse_unary(UComp *c) {
    if (++c->parse_depth > 256) { u_err(c, "maximum nesting depth exceeded"); c->parse_depth--; return; }
    parse_unary_ops(c);
    c->parse_depth--;
}

static int log2_pow2(int64_t v) {
    if (v <= 0 || (v & (v - 1)) != 0) return -1;
    int k = 0;
    while ((v >> k) > 1) k++;
    return k;
}

static void parse_mul(UComp *c) {
    parse_unary(c);
    while (c->cur.kind == UTOK_STAR || c->cur.kind == UTOK_SLASH || c->cur.kind == UTOK_MOD) {
        UTokKind op = c->cur.kind;
        next_tok(c);
        /* Strength reduction: mul by power-of-2 constant -> single shl (signed % uses idiv!) */
        if (c->cur.kind == UTOK_INT) {
            int k = log2_pow2(c->cur.ival);
            if (op == UTOK_STAR && k >= 0 && k < 63) {
                next_tok(c);
                if (k > 0) { emit_b(c, 0x48); emit_b(c, 0xC1); emit_b(c, 0xE0); emit_b(c, (uint8_t)k); }
                continue;
            }
        }
        if (op == UTOK_STAR && try_eval_simple_into_rcx(c)) {
            emit_b(c, 0x48); emit_b(c, 0x0F); emit_b(c, 0xAF); emit_b(c, 0xC1);
            continue;
        }
        emit_push_reg(c, GPR_RAX);
        parse_unary(c);
        emit_pop_reg(c, GPR_RCX);
        if (op == UTOK_STAR) {
            emit_b(c, 0x48); emit_b(c, 0x0F); emit_b(c, 0xAF); emit_b(c, 0xC1);
        } else {
            emit_b(c, 0x48); emit_b(c, 0x91);
            emit_b(c, 0x48); emit_b(c, 0x99);
            emit_b(c, 0x48); emit_b(c, 0xF7); emit_b(c, 0xF9);
            if (op == UTOK_MOD) { emit_b(c, 0x48); emit_b(c, 0x89); emit_b(c, 0xD0); }
        }
    }
}

static bool next_is_higher_prec(UTokKind k, int level) {
    /* Precedence levels: 1=mul, 2=add, 3=shift, 4=bitand, 5=bitxor, 6=bitor, 7=cmp */
    if (k == UTOK_ARROW || k == UTOK_LBRACK || k == UTOK_LPAREN) return true;
    if (level >= 2 && (k == UTOK_STAR || k == UTOK_SLASH || k == UTOK_MOD)) return true;
    if (level >= 3 && (k == UTOK_PLUS || k == UTOK_MINUS)) return true;
    if (level >= 4 && (k == UTOK_SHL || k == UTOK_SHR || k == UTOK_USHR)) return true;
    if (level >= 5 && k == UTOK_AMP) return true;
    if (level >= 6 && k == UTOK_CARET) return true;
    if (level >= 7 && k == UTOK_PIPE) return true;
    return false;
}

/* Speculatively consume a signed 32-bit constant (int literal or `const`) if no tighter op follows. */
static bool try_parse_imm32(UComp *c, int32_t *out, int prec_level) {
    size_t sp = c->pos; int sl = c->line; UToken st = c->cur;
    int64_t val = 0;
    bool ok = false;
    if (c->cur.kind == UTOK_INT) {
        val = c->cur.ival;
        ok = true;
    } else if (c->cur.kind == UTOK_IDENT) {
        if (find_local_idx(c, c->cur.text) < 0) {
            int cidx = find_const(c, c->cur.text);
            if (cidx >= 0) { val = c->consts[cidx].val; ok = true; }
        }
    }
    if (ok && val >= -2147483648LL && val <= 2147483647LL) {
        next_tok(c);
        if (!next_is_higher_prec(c->cur.kind, prec_level)) {
            *out = (int32_t)val;
            return true;
        }
    }
    c->pos = sp; c->line = sl; c->cur = st;
    return false;
}

static bool try_eval_rhs_into_rcx(UComp *c, int prec_level) {
    size_t sp = c->pos; int sl = c->line; UToken st = c->cur;
    size_t saved_tlen = c->text_len;
    if (try_eval_simple_into_rcx(c)) {
        if (!next_is_higher_prec(c->cur.kind, prec_level)) return true;
        rewind_text(c, saved_tlen);
        c->pos = sp; c->line = sl; c->cur = st;
    }
    return false;
}

static void parse_add(UComp *c) {
    parse_mul(c);
    while (c->cur.kind == UTOK_PLUS || c->cur.kind == UTOK_MINUS) {
        UTokKind op = c->cur.kind;
        next_tok(c);
        int32_t imm = 0;
        if (try_parse_imm32(c, &imm, 2)) {
            if (imm != 0) {
                if (op == UTOK_PLUS) {
                    if (imm >= -128 && imm <= 127) { emit_b(c, 0x48); emit_b(c, 0x83); emit_b(c, 0xC0); emit_b(c, (uint8_t)(int8_t)imm); }
                    else { emit_b(c, 0x48); emit_b(c, 0x05); emit_u32(c, (uint32_t)imm); }
                } else {
                    if (imm >= -128 && imm <= 127) { emit_b(c, 0x48); emit_b(c, 0x83); emit_b(c, 0xE8); emit_b(c, (uint8_t)(int8_t)imm); }
                    else { emit_b(c, 0x48); emit_b(c, 0x2D); emit_u32(c, (uint32_t)imm); }
                }
            }
            continue;
        }
        if (try_eval_rhs_into_rcx(c, 2)) {
            if (op == UTOK_PLUS) { emit_b(c, 0x48); emit_b(c, 0x01); emit_b(c, 0xC8); }
            else { emit_b(c, 0x48); emit_b(c, 0x29); emit_b(c, 0xC8); }
            continue;
        }
        emit_push_reg(c, GPR_RAX);
        parse_mul(c);
        emit_pop_reg(c, GPR_RCX);
        if (op == UTOK_PLUS) {
            emit_b(c, 0x48); emit_b(c, 0x01); emit_b(c, 0xC8);
        } else {
            emit_b(c, 0x48); emit_b(c, 0x29); emit_b(c, 0xC1);
            emit_b(c, 0x48); emit_b(c, 0x89); emit_b(c, 0xC8);
        }
    }
}

static void parse_shift(UComp *c) {
    parse_add(c);
    while (c->cur.kind == UTOK_SHL || c->cur.kind == UTOK_SHR || c->cur.kind == UTOK_USHR) {
        UTokKind op = c->cur.kind;
        next_tok(c);
        int32_t imm = 0;
        if (try_parse_imm32(c, &imm, 3)) {
            /* The constant is already consumed, so every value must be handled here.
             * Mask to 0..63 like the hardware `shl rax, cl` and the IR const folder. */
            imm &= 63;
            if (imm > 0) {
                uint8_t sub = (op == UTOK_SHL) ? 0xE0 : (op == UTOK_USHR) ? 0xE8 : 0xF8;
                emit_b(c, 0x48); emit_b(c, 0xC1); emit_b(c, sub); emit_b(c, (uint8_t)imm);
            }
            continue;
        }
        if (try_eval_rhs_into_rcx(c, 3)) {
            uint8_t sub = (op == UTOK_SHL) ? 0xE0 : (op == UTOK_USHR) ? 0xE8 : 0xF8;
            emit_b(c, 0x48); emit_b(c, 0xD3); emit_b(c, sub);
            continue;
        }
        emit_push_reg(c, GPR_RAX);
        parse_add(c);
        emit_pop_reg(c, GPR_RCX);
        emit_b(c, 0x48); emit_b(c, 0x91);
        if (op == UTOK_SHL) { emit_b(c, 0x48); emit_b(c, 0xD3); emit_b(c, 0xE0); }
        else if (op == UTOK_USHR) { emit_b(c, 0x48); emit_b(c, 0xD3); emit_b(c, 0xE8); }
        else { emit_b(c, 0x48); emit_b(c, 0xD3); emit_b(c, 0xF8); }
    }
}

static void parse_bitand(UComp *c) {
    parse_shift(c);
    while (c->cur.kind == UTOK_AMP) {
        next_tok(c);
        int32_t imm = 0;
        if (try_parse_imm32(c, &imm, 4)) {
            if (imm >= -128 && imm <= 127) { emit_b(c, 0x48); emit_b(c, 0x83); emit_b(c, 0xE0); emit_b(c, (uint8_t)(int8_t)imm); }
            else { emit_b(c, 0x48); emit_b(c, 0x25); emit_u32(c, (uint32_t)imm); }
            continue;
        }
        if (try_eval_rhs_into_rcx(c, 4)) {
            emit_b(c, 0x48); emit_b(c, 0x21); emit_b(c, 0xC8);
            continue;
        }
        emit_push_reg(c, GPR_RAX);
        parse_shift(c);
        emit_pop_reg(c, GPR_RCX);
        emit_b(c, 0x48); emit_b(c, 0x21); emit_b(c, 0xC8);
    }
}

static void parse_bitxor(UComp *c) {
    parse_bitand(c);
    while (c->cur.kind == UTOK_CARET) {
        next_tok(c);
        int32_t imm = 0;
        if (try_parse_imm32(c, &imm, 5)) {
            if (imm >= -128 && imm <= 127) { emit_b(c, 0x48); emit_b(c, 0x83); emit_b(c, 0xF0); emit_b(c, (uint8_t)(int8_t)imm); }
            else { emit_b(c, 0x48); emit_b(c, 0x35); emit_u32(c, (uint32_t)imm); }
            continue;
        }
        if (try_eval_rhs_into_rcx(c, 5)) {
            emit_b(c, 0x48); emit_b(c, 0x31); emit_b(c, 0xC8);
            continue;
        }
        emit_push_reg(c, GPR_RAX);
        parse_bitand(c);
        emit_pop_reg(c, GPR_RCX);
        emit_b(c, 0x48); emit_b(c, 0x31); emit_b(c, 0xC8);
    }
}

static void parse_bitor(UComp *c) {
    parse_bitxor(c);
    while (c->cur.kind == UTOK_PIPE) {
        next_tok(c);
        int32_t imm = 0;
        if (try_parse_imm32(c, &imm, 6)) {
            if (imm >= -128 && imm <= 127) { emit_b(c, 0x48); emit_b(c, 0x83); emit_b(c, 0xC8); emit_b(c, (uint8_t)(int8_t)imm); }
            else { emit_b(c, 0x48); emit_b(c, 0x0D); emit_u32(c, (uint32_t)imm); }
            continue;
        }
        if (try_eval_rhs_into_rcx(c, 6)) {
            emit_b(c, 0x48); emit_b(c, 0x09); emit_b(c, 0xC8);
            continue;
        }
        emit_push_reg(c, GPR_RAX);
        parse_bitxor(c);
        emit_pop_reg(c, GPR_RCX);
        emit_b(c, 0x48); emit_b(c, 0x09); emit_b(c, 0xC8);
    }
}

static bool is_cmp_tok(UTokKind k) {
    return k == UTOK_EQEQ || k == UTOK_NE || k == UTOK_LT ||
           k == UTOK_LE || k == UTOK_GT || k == UTOK_GE;
}

static uint8_t tok_to_setcc(UTokKind op) {
    if (op == UTOK_NE) return 0x95;
    if (op == UTOK_LT) return 0x9C;
    if (op == UTOK_LE) return 0x9E;
    if (op == UTOK_GT) return 0x9F;
    if (op == UTOK_GE) return 0x9D;
    return 0x94;
}

static uint8_t tok_to_jcc_false(UTokKind op) {
    if (op == UTOK_NE) return 0x84; /* je */
    if (op == UTOK_LT) return 0x8D; /* jge */
    if (op == UTOK_LE) return 0x8F; /* jg */
    if (op == UTOK_GT) return 0x8E; /* jle */
    if (op == UTOK_GE) return 0x8C; /* jl */
    return 0x85;                    /* jne */
}

/* Emit `cmp lhs_in_rax, rhs` with zero push/pop for imm32 or simple local RHS! */
static void emit_cmp_rax_rhs(UComp *c) {
    int32_t imm = 0;
    if (try_parse_imm32(c, &imm, 7)) {
        if (imm >= -128 && imm <= 127) { emit_b(c, 0x48); emit_b(c, 0x83); emit_b(c, 0xF8); emit_b(c, (uint8_t)(int8_t)imm); }
        else { emit_b(c, 0x48); emit_b(c, 0x3D); emit_u32(c, (uint32_t)imm); }
        return;
    }
    if (try_eval_rhs_into_rcx(c, 7)) {
        emit_b(c, 0x48); emit_b(c, 0x39); emit_b(c, 0xC8); /* cmp rax, rcx */
        return;
    }
    emit_push_reg(c, GPR_RAX);
    parse_bitor(c);
    emit_pop_reg(c, GPR_RCX);
    emit_b(c, 0x48); emit_b(c, 0x39); emit_b(c, 0xC1);     /* cmp rcx, rax (lhs=rcx, rhs=rax) */
}

static void parse_cmp(UComp *c) {
    parse_bitor(c);
    while (c->cur.kind == UTOK_EQEQ || c->cur.kind == UTOK_NE ||
           c->cur.kind == UTOK_LT || c->cur.kind == UTOK_LE ||
           c->cur.kind == UTOK_GT || c->cur.kind == UTOK_GE) {
        UTokKind op = c->cur.kind;
        next_tok(c);
        emit_cmp_rax_rhs(c);
        emit_b(c, 0x0F); emit_b(c, tok_to_setcc(op)); emit_b(c, 0xC0);
        emit_b(c, 0x48); emit_b(c, 0x0F); emit_b(c, 0xB6); emit_b(c, 0xC0);
    }
}

static void parse_logand(UComp *c) {
    parse_cmp(c);
    while (c->cur.kind == UTOK_AMPAMP) {
        next_tok(c);
        emit_b(c, 0x48); emit_b(c, 0x85); emit_b(c, 0xC0);
        emit_b(c, 0x0F); emit_b(c, 0x84);
        size_t jz_off = c->text_len; emit_u32(c, 0);
        parse_cmp(c);
        emit_b(c, 0x48); emit_b(c, 0x85); emit_b(c, 0xC0);
        emit_b(c, 0x0F); emit_b(c, 0x95); emit_b(c, 0xC0);
        emit_b(c, 0x48); emit_b(c, 0x0F); emit_b(c, 0xB6); emit_b(c, 0xC0);
        emit_b(c, 0xE9);
        size_t jmp_off = c->text_len; emit_u32(c, 0);
        patch_i32(c, jz_off, (int32_t)(c->text_len - (jz_off + 4)));
        emit_b(c, 0x31); emit_b(c, 0xC0);
        patch_i32(c, jmp_off, (int32_t)(c->text_len - (jmp_off + 4)));
    }
}

static void parse_expr(UComp *c) {
    parse_logand(c);
    while (c->cur.kind == UTOK_PIPEPIPE) {
        next_tok(c);
        emit_b(c, 0x48); emit_b(c, 0x85); emit_b(c, 0xC0);
        emit_b(c, 0x0F); emit_b(c, 0x85);
        size_t jnz_off = c->text_len; emit_u32(c, 0);
        parse_logand(c);
        emit_b(c, 0x48); emit_b(c, 0x85); emit_b(c, 0xC0);
        emit_b(c, 0x0F); emit_b(c, 0x95); emit_b(c, 0xC0);
        emit_b(c, 0x48); emit_b(c, 0x0F); emit_b(c, 0xB6); emit_b(c, 0xC0);
        emit_b(c, 0xE9);
        size_t jmp_off = c->text_len; emit_u32(c, 0);
        patch_i32(c, jnz_off, (int32_t)(c->text_len - (jnz_off + 4)));
        emit_mov_rax_imm64(c, 1);
        patch_i32(c, jmp_off, (int32_t)(c->text_len - (jmp_off + 4)));
    }
}

static void parse_block(UComp *c);
static void parse_scoped_stmt(UComp *c);

/* Is cur a float literal, possibly negated? */
static bool at_float_literal(UComp *c) {
    size_t sp = c->pos; int sl = c->line; UToken st = c->cur;
    if (c->cur.kind == UTOK_MINUS) next_tok(c);
    bool is_float = (c->cur.kind == UTOK_FLOAT);
    c->pos = sp; c->line = sl; c->cur = st;
    return is_float;
}

/* Fast-path fused compare-and-branch for `while a < b` / `while i + 4 <= n` / `if (x & 1) == 0` */
static size_t emit_cond_jump_false(UComp *c) {
    /* 1. Ultra-fast path: `local <op> imm32/reg/simple` directly into 1-insn cmp + jcc! */
    if (c->cur.kind == UTOK_IDENT) {
        size_t sp = c->pos; int sl = c->line; UToken st = c->cur;
        int lidx = find_local_idx(c, c->cur.text);
        if (lidx >= 0) {
            next_tok(c);
            UTokKind op = c->cur.kind;
            if (op == UTOK_LT || op == UTOK_LE || op == UTOK_GT ||
                op == UTOK_GE || op == UTOK_EQEQ || op == UTOK_NE) {
                next_tok(c);
                size_t saved_tlen = c->text_len;
                /* 1a. Direct reg-vs-imm32: `cmp $imm, lreg; jcc` (2 insns total!) */
                if (c->locals[lidx].reg >= 0) {
                    int lreg = c->locals[lidx].reg;
                    int32_t imm = 0;
                    if (try_parse_imm32(c, &imm, 7) && c->cur.kind == UTOK_LBRACE) {
                        emit_rex(c, 1, 0, 0, lreg >> 3);
                        if (imm >= -128 && imm <= 127) {
                            emit_b(c, 0x83); emit_b(c, (uint8_t)(0xF8 | (lreg & 7)));
                            emit_b(c, (uint8_t)(int8_t)imm);
                        } else {
                            emit_b(c, 0x81); emit_b(c, (uint8_t)(0xF8 | (lreg & 7)));
                            emit_u32(c, (uint32_t)imm);
                        }
                        emit_b(c, 0x0F); emit_b(c, tok_to_jcc_false(op));
                        size_t patch = c->text_len; emit_u32(c, 0);
                        return patch;
                    }
                    /* 1b. Direct reg-vs-reg: `cmp rreg, lreg; jcc` (2 insns total!) */
                    if (c->cur.kind == UTOK_IDENT) {
                        size_t sp2 = c->pos; int sl2 = c->line; UToken st2 = c->cur;
                        int ridx = find_local_idx(c, c->cur.text);
                        if (ridx >= 0 && c->locals[ridx].reg >= 0) {
                            int rreg = c->locals[ridx].reg;
                            next_tok(c);
                            if (c->cur.kind == UTOK_LBRACE) {
                                emit_rex(c, 1, rreg >> 3, 0, lreg >> 3);
                                emit_b(c, 0x39);
                                emit_b(c, (uint8_t)(0xC0 | ((rreg & 7) << 3) | (lreg & 7)));
                                emit_b(c, 0x0F); emit_b(c, tok_to_jcc_false(op));
                                size_t patch = c->text_len; emit_u32(c, 0);
                                return patch;
                            }
                        }
                        c->pos = sp2; c->line = sl2; c->cur = st2;
                    }
                }
                if (try_eval_simple_into_rcx(c) && c->cur.kind == UTOK_LBRACE) {
                    if (c->locals[lidx].reg >= 0) {
                        int lreg = c->locals[lidx].reg;
                        emit_rex(c, 1, 0, 0, lreg >> 3);
                        emit_b(c, 0x39);
                        emit_b(c, (uint8_t)(0xC0 | (1 << 3) | (lreg & 7))); /* cmp lreg, rcx */
                    } else {
                        int32_t off = local_rbp_offset(c, c->locals[lidx].slot);
                        emit_b(c, 0x48); emit_b(c, 0x39); emit_b(c, 0x8D);
                        emit_u32(c, (uint32_t)off);
                    }
                    emit_b(c, 0x0F); emit_b(c, tok_to_jcc_false(op));
                    size_t patch = c->text_len; emit_u32(c, 0);
                    return patch;
                }
                rewind_text(c, saved_tlen);
            }
        }
        c->pos = sp; c->line = sl; c->cur = st;
    }

    /* 2. General compare-to-branch fusion: `any_expr <op> any_expr {` -> cmp + jcc (no setcc/test!) */
    parse_bitor(c);
    if (c->cur.kind == UTOK_EQEQ || c->cur.kind == UTOK_NE ||
        c->cur.kind == UTOK_LT || c->cur.kind == UTOK_LE ||
        c->cur.kind == UTOK_GT || c->cur.kind == UTOK_GE) {
        UTokKind op = c->cur.kind;
        next_tok(c);
        emit_cmp_rax_rhs(c);
        if (c->cur.kind == UTOK_LBRACE) {
            emit_b(c, 0x0F); emit_b(c, tok_to_jcc_false(op));
            size_t patch = c->text_len; emit_u32(c, 0);
            return patch;
        }
        /* Followed by && / || / chained cmp: materialize boolean and finish expr */
        emit_b(c, 0x0F); emit_b(c, tok_to_setcc(op)); emit_b(c, 0xC0);
        emit_b(c, 0x48); emit_b(c, 0x0F); emit_b(c, 0xB6); emit_b(c, 0xC0);
        /* Chained comparisons (`n < 3 == 1`) are left-associative, as in parse_cmp */
        while (is_cmp_tok(c->cur.kind)) {
            UTokKind chained_op = c->cur.kind;
            next_tok(c);
            emit_cmp_rax_rhs(c);
            emit_b(c, 0x0F); emit_b(c, tok_to_setcc(chained_op)); emit_b(c, 0xC0);
            emit_b(c, 0x48); emit_b(c, 0x0F); emit_b(c, 0xB6); emit_b(c, 0xC0);
        }
    }
    /* Finish any trailing && / || */
    while (c->cur.kind == UTOK_AMPAMP) {
        next_tok(c);
        emit_b(c, 0x48); emit_b(c, 0x85); emit_b(c, 0xC0);
        emit_b(c, 0x0F); emit_b(c, 0x84);
        size_t jz_off = c->text_len; emit_u32(c, 0);
        parse_cmp(c);
        emit_b(c, 0x48); emit_b(c, 0x85); emit_b(c, 0xC0);
        emit_b(c, 0x0F); emit_b(c, 0x95); emit_b(c, 0xC0);
        emit_b(c, 0x48); emit_b(c, 0x0F); emit_b(c, 0xB6); emit_b(c, 0xC0);
        emit_b(c, 0xE9);
        size_t jmp_off = c->text_len; emit_u32(c, 0);
        patch_i32(c, jz_off, (int32_t)(c->text_len - (jz_off + 4)));
        emit_b(c, 0x31); emit_b(c, 0xC0);
        patch_i32(c, jmp_off, (int32_t)(c->text_len - (jmp_off + 4)));
    }
    while (c->cur.kind == UTOK_PIPEPIPE) {
        next_tok(c);
        emit_b(c, 0x48); emit_b(c, 0x85); emit_b(c, 0xC0);
        emit_b(c, 0x0F); emit_b(c, 0x85);
        size_t jnz_off = c->text_len; emit_u32(c, 0);
        parse_logand(c);
        emit_b(c, 0x48); emit_b(c, 0x85); emit_b(c, 0xC0);
        emit_b(c, 0x0F); emit_b(c, 0x95); emit_b(c, 0xC0);
        emit_b(c, 0x48); emit_b(c, 0x0F); emit_b(c, 0xB6); emit_b(c, 0xC0);
        emit_b(c, 0xE9);
        size_t jmp_off = c->text_len; emit_u32(c, 0);
        patch_i32(c, jnz_off, (int32_t)(c->text_len - (jnz_off + 4)));
        emit_mov_rax_imm64(c, 1);
        patch_i32(c, jmp_off, (int32_t)(c->text_len - (jmp_off + 4)));
    }
    emit_b(c, 0x48); emit_b(c, 0x85); emit_b(c, 0xC0);
    emit_b(c, 0x0F); emit_b(c, 0x84);
    size_t patch = c->text_len; emit_u32(c, 0);
    return patch;
}

/* Grow the frame by `slots` 8-byte slots (at least one) for a stack buffer. Frame
 * size and rbp offsets are 32-bit, so oversized frames are a compile error. */
static bool reserve_stack_slots(UComp *c, int64_t slots) {
    if (slots < 1) slots = 1;
    if (slots > U_MAX_FRAME_BYTES / 8 - c->stack_local_count) {
        u_err(c, "stack frame too large");
        return false;
    }
    c->stack_local_count += (int)slots;
    return true;
}

static void parse_stmt(UComp *c) {
    if (c->parse_depth >= 256) { u_err(c, "maximum nesting depth exceeded"); return; }
    record_line(c);
    if (accept_kw(c, "let")) {
        char name[64];
        copy_str64(name, c->cur.text);
        size_t decl_pos = c->pos;
        expect_tok(c, UTOK_IDENT, "expected variable name");
        int struct_idx = -1;
        UValKind declared = VK_RAW;
        if (c->cur.kind == UTOK_COLON) {
            next_tok(c);
            /* Stack-allocated fixed buffer: let buf: [N]u8 | [sizeof(T)]u8 | [64]u32 | [16]MyStruct */
            if (c->cur.kind == UTOK_LBRACK) {
                next_tok(c);
                int64_t count = parse_const_size(c);
                expect_tok(c, UTOK_RBRACK, "expected ']'");
                int elem_sz = 1, elem_align = 1, elem_sidx = -1;
                UValKind elem_kind = VK_RAW;
                bool elem_signed = false;
                parse_elem_type(c, &elem_sz, &elem_align, &elem_sidx, &elem_kind, &elem_signed);
                (void)elem_align; (void)elem_kind; /* the kind pre-pass records it */
                if (count < 0 || (elem_sz > 0 && count > U_MAX_FRAME_BYTES / elem_sz)) {
                    u_err(c, "stack array too large");
                    return;
                }
                if (!reserve_stack_slots(c, (count * elem_sz + 7) / 8)) return;
                int32_t base_off = local_rbp_offset(c, c->stack_local_count);
                emit_b(c, 0x48); emit_b(c, 0x8D); emit_b(c, 0x85); emit_u32(c, (uint32_t)base_off);
                int lidx = add_local(c, name, -1);
                c->locals[lidx].arr_elem_sz = elem_sz;
                c->locals[lidx].arr_struct = elem_sidx;
                c->locals[lidx].arr_len = count;
                c->locals[lidx].arr_signed = elem_signed;
                c->locals[lidx].is_aggregate = true;
                emit_store_local(c, lidx);
                declare_let_var(c, decl_pos);
                return;
            }
            scalar_annotation_kind(c->cur.text, &declared);
            struct_idx = parse_type_annotation(c);
            /* Stack-allocated struct without `= expr`: `let eng: StrataEngine`! */
            if (c->cur.kind != UTOK_EQ && struct_idx >= 0) {
                if (!reserve_stack_slots(c, (c->structs[struct_idx].total_size + 7) / 8)) return;
                int32_t base_off = local_rbp_offset(c, c->stack_local_count);
                emit_b(c, 0x48); emit_b(c, 0x8D); emit_b(c, 0x85); emit_u32(c, (uint32_t)base_off);
                int lidx = add_local(c, name, struct_idx);
                c->locals[lidx].is_aggregate = true;
                emit_store_local(c, lidx);
                declare_let_var(c, decl_pos);
                return;
            }
        }
        expect_tok(c, UTOK_EQ, "expected '='");
        require_safe_struct_value(c, struct_idx, name);
        parse_expr_as_kind(c, declared);
        int lidx = add_local(c, name, struct_idx);
        emit_store_local(c, lidx);
        declare_let_var(c, decl_pos);
        return;
    }
    if (accept_kw(c, "return")) {
        if (c->fn_is_main && at_float_literal(c)) {
            u_err(c, "main returns an integer exit status, not a float");
            return;
        }
        if (c->cur.kind != UTOK_RBRACE) parse_expr(c);
        else { emit_b(c, 0x31); emit_b(c, 0xC0); }
        c->fn_return_count++;
        emit_epilogue(c);
        c->fn_last_ret_off = c->text_len - 1;
        return;
    }
    if (accept_kw(c, "switch")) {
        parse_expr(c);
        /* Save switch discriminant in a temporary stack slot */
        int disc_slot = add_local(c, "__switch_disc", -1);
        emit_store_local(c, disc_slot);
        expect_tok(c, UTOK_LBRACE, "expected '{'");
        size_t *end_jmps = NULL;
        int end_cnt = 0, end_cap = 0;
        UCaseSet seen_cases = { NULL, 0, 0 };
        bool has_default = false;
        size_t def_pos = 0;
        while (c->cur.kind != UTOK_RBRACE && c->cur.kind != UTOK_EOF && !c->err) {
            if (accept_kw(c, "case")) {
                int64_t val = 0;
                if (c->cur.kind == UTOK_IDENT) {
                    int cidx = find_const(c, c->cur.text);
                    if (cidx < 0) { u_err(c, "unknown constant in case"); break; }
                    val = c->consts[cidx].val;
                    next_tok(c);
                } else {
                    bool neg = false;
                    if (c->cur.kind == UTOK_MINUS) { neg = true; next_tok(c); }
                    val = apply_literal_sign(c->cur.ival, neg);
                    expect_tok(c, UTOK_INT, "expected int or enum constant in case");
                }
                expect_tok(c, UTOK_COLON, "expected ':' after case value");
                if (!case_set_add(&seen_cases, val)) { u_errf(c, "duplicate case %lld in switch", (long long)val); break; }
                emit_load_local(c, disc_slot);
                emit_push_reg(c, GPR_RAX);
                emit_mov_rax_imm64(c, val);
                emit_pop_reg(c, GPR_RCX);
                emit_b(c, 0x48); emit_b(c, 0x39); emit_b(c, 0xC1); /* cmp rcx, rax */
                emit_b(c, 0x0F); emit_b(c, 0x85);                  /* jne next_case */
                size_t jne_off = c->text_len; emit_u32(c, 0);
                c->parse_depth++;
                parse_scoped_stmt(c);
                c->parse_depth--;
                emit_b(c, 0xE9);
                if (end_cnt >= end_cap) {
                    end_cap = end_cap ? end_cap * 2 : 64;
                    end_jmps = (size_t *)realloc(end_jmps, (size_t)end_cap * sizeof(size_t));
                }
                end_jmps[end_cnt++] = c->text_len;
                emit_u32(c, 0);
                patch_i32(c, jne_off, (int32_t)(c->text_len - (jne_off + 4)));
            } else if (accept_kw(c, "default")) {
                expect_tok(c, UTOK_COLON, "expected ':' after default");
                if (has_default) { u_err(c, "duplicate 'default' in switch"); break; }
                /* Jump over default body so subsequent cases still get tested first */
                emit_b(c, 0xE9);
                size_t skip_def = c->text_len; emit_u32(c, 0);
                has_default = true;
                def_pos = c->text_len;
                c->parse_depth++;
                parse_scoped_stmt(c);
                c->parse_depth--;
                emit_b(c, 0xE9);
                if (end_cnt >= end_cap) {
                    end_cap = end_cap ? end_cap * 2 : 64;
                    end_jmps = (size_t *)realloc(end_jmps, (size_t)end_cap * sizeof(size_t));
                }
                end_jmps[end_cnt++] = c->text_len;
                emit_u32(c, 0);
                patch_i32(c, skip_def, (int32_t)(c->text_len - (skip_def + 4)));
            } else {
                u_err(c, "expected 'case' or 'default' in switch");
                break;
            }
        }
        expect_tok(c, UTOK_RBRACE, "expected '}'");
        if (has_default) {
            emit_b(c, 0xE9);
            int32_t rel = (int32_t)((int64_t)def_pos - (int64_t)(c->text_len + 4));
            emit_u32(c, (uint32_t)rel);
        }
        for (int i = 0; i < end_cnt; i++) {
            patch_i32(c, end_jmps[i], (int32_t)(c->text_len - (end_jmps[i] + 4)));
        }
        free(end_jmps);
        free(seen_cases.vals);
        return;
    }
    if (accept_kw(c, "if")) {
        size_t jz_off = emit_cond_jump_false(c);
        c->parse_depth++;
        parse_block(c);
        if (accept_kw(c, "else")) {
            emit_b(c, 0xE9);
            size_t jmp_off = c->text_len; emit_u32(c, 0);
            patch_i32(c, jz_off, (int32_t)(c->text_len - (jz_off + 4)));
            parse_scoped_stmt(c); /* a block, `else if`, or any single statement */
            patch_i32(c, jmp_off, (int32_t)(c->text_len - (jmp_off + 4)));
        } else {
            patch_i32(c, jz_off, (int32_t)(c->text_len - (jz_off + 4)));
        }
        c->parse_depth--;
        return;
    }
    if (accept_kw(c, "iterate")) {
        if (c->cur.kind != UTOK_IDENT) { u_err(c, "expected loop index name in iterate"); return; }
        char iname[64]; copy_str64(iname, c->cur.text);
        next_tok(c);
        if (!accept_kw(c, "in")) { u_err(c, "expected 'in' in iterate"); return; }
        parse_expr(c);
        int lim_idx = add_local(c, "__lat_iter_lim", -1);
        emit_store_local(c, lim_idx);
        int idx_loc = add_local(c, iname, -1);
        emit_b(c, 0x31); emit_b(c, 0xC0);
        emit_store_local(c, idx_loc);
        size_t top = c->text_len;
        emit_load_local(c, idx_loc);
        emit_b(c, 0x48); emit_b(c, 0x89); emit_b(c, 0xC1);
        emit_load_local(c, lim_idx);
        emit_b(c, 0x48); emit_b(c, 0x39); emit_b(c, 0xC1);
        emit_b(c, 0x0F); emit_b(c, 0x8D); size_t j_end = c->text_len; emit_u32(c, 0);
        c->parse_depth++;
        parse_block(c);
        c->parse_depth--;
        emit_load_local(c, idx_loc);
        emit_b(c, 0x48); emit_b(c, 0xFF); emit_b(c, 0xC0);
        emit_store_local(c, idx_loc);
        emit_b(c, 0xE9); emit_u32(c, (uint32_t)(int32_t)((int64_t)top - (int64_t)(c->text_len + 4)));
        patch_i32(c, j_end, (int32_t)(c->text_len - (j_end + 4)));
        return;
    }
    if (accept_kw(c, "fix")) {
        /* Bounded fixed-point convergence combinator: fix step in max_steps until (cond) { body } */
        if (c->cur.kind != UTOK_IDENT) { u_err(c, "expected step name in fix"); return; }
        char iname[64]; copy_str64(iname, c->cur.text);
        next_tok(c);
        if (!accept_kw(c, "in")) { u_err(c, "expected 'in' in fix"); return; }
        parse_expr(c);
        int lim_idx = add_local(c, "__lat_fix_lim", -1);
        emit_store_local(c, lim_idx);
        if (!accept_kw(c, "until")) { u_err(c, "expected 'until' in fix"); return; }
        int idx_loc = add_local(c, iname, -1);
        emit_b(c, 0x31); emit_b(c, 0xC0);
        emit_store_local(c, idx_loc);
        size_t top = c->text_len;
        emit_load_local(c, idx_loc);
        emit_b(c, 0x48); emit_b(c, 0x89); emit_b(c, 0xC1);
        emit_load_local(c, lim_idx);
        emit_b(c, 0x48); emit_b(c, 0x39); emit_b(c, 0xC1);
        emit_b(c, 0x0F); emit_b(c, 0x8D); size_t j_end = c->text_len; emit_u32(c, 0);
        /* Exit early if `until` condition is true (non-zero) */
        parse_expr(c);
        emit_b(c, 0x48); emit_b(c, 0x85); emit_b(c, 0xC0); /* test rax, rax */
        emit_b(c, 0x0F); emit_b(c, 0x85); size_t j_conv = c->text_len; emit_u32(c, 0); /* jnz done */
        c->parse_depth++;
        parse_block(c);
        c->parse_depth--;
        emit_load_local(c, idx_loc);
        emit_b(c, 0x48); emit_b(c, 0xFF); emit_b(c, 0xC0);
        emit_store_local(c, idx_loc);
        emit_b(c, 0xE9); emit_u32(c, (uint32_t)(int32_t)((int64_t)top - (int64_t)(c->text_len + 4)));
        size_t end_p = c->text_len;
        patch_i32(c, j_end, (int32_t)(end_p - (j_end + 4)));
        patch_i32(c, j_conv, (int32_t)(end_p - (j_conv + 4)));
        return;
    }

    /* Stream-array initialization for lifted map: arr[i] = expr */
    if (c->cur.kind == UTOK_IDENT) {
        size_t saved_pos = c->pos;
        int saved_line = c->line;
        UToken saved_tok = c->cur;
        char name[64];
        copy_str64(name, c->cur.text);
        next_tok(c);

        if (c->cur.kind == UTOK_ARROW || c->cur.kind == UTOK_LBRACK) {
            int lidx = find_local_idx(c, name);
            int gidx = (lidx < 0) ? find_global(c, name) : -1;
            if (lidx >= 0 || gidx >= 0) {
                /* Snapshot everything the speculative lvalue walk can append, so the
                 * rewind below also drops relocations/line rows pointing into the
                 * discarded code. */
                size_t saved_tlen = c->text_len;
                int saved_reloc_count = c->reloc_count;
                int saved_line_count = c->line_count;
                int cur_struct, cur_elem_sz;
                int64_t cur_arr_len = 0;
                if (lidx >= 0) {
                    emit_load_local(c, lidx);
                    cur_struct = c->locals[lidx].struct_idx >= 0 ? c->locals[lidx].struct_idx
                                                                 : c->locals[lidx].arr_struct;
                    cur_elem_sz = c->locals[lidx].arr_elem_sz;
                    cur_arr_len = c->locals[lidx].arr_len;
                } else {
                    emit_global_addr_rax(c, gidx);
                    cur_struct = c->globals[gidx].struct_idx;
                    cur_elem_sz = c->globals[gidx].elem_size;
                    cur_arr_len = c->globals[gidx].arr_len;
                }
                int store_sz = 8;
                bool target_is_aggregate = false; /* a whole struct or embedded array */
                /* Until the walk loads a pointer, the target lies in the global itself */
                bool target_is_rodata = gidx >= 0 && c->globals[gidx].is_rodata;
                /* Float targets convert the stored value: store_kind is the target's,
                 * elem_kind that of the elements of the array indexed next */
                UValKind store_kind = VK_RAW;
                UValKind elem_kind = VK_RAW;
                if (lidx >= 0) {
                    const UVarInfo *var = find_var_info(c, name);
                    if (var) elem_kind = var->elem_kind;
                }
                while (c->cur.kind == UTOK_ARROW || c->cur.kind == UTOK_LBRACK) {
                    if (c->cur.kind == UTOK_ARROW) {
                        next_tok(c);
                        if (cur_struct < 0) { u_err(c, "'->' requires typed struct"); return; }
                        int fidx = find_struct_field(&c->structs[cur_struct], c->cur.text);
                        if (fidx < 0) { u_err(c, "unknown struct field"); return; }
                        next_tok(c);
                        const UStructField *fld = &c->structs[cur_struct].fields[fidx];
                        if (fld->offset > 0) {
                            emit_null_check(c); /* the base, before the offset hides a null pointer */
                            emit_b(c, 0x48); emit_b(c, 0x81); emit_b(c, 0xC0); emit_u32(c, (uint32_t)fld->offset);
                        }
                        target_is_aggregate = fld->is_array;
                        store_kind = fld->is_array ? VK_RAW : fld->value_kind;
                        elem_kind = fld->is_array ? fld->value_kind : VK_RAW;
                        if (fld->is_array) {
                            cur_struct = fld->elem_struct;
                            cur_elem_sz = fld->elem_size;
                            cur_arr_len = fld->arr_len;
                            store_sz = fld->elem_size;
                        } else {
                            store_sz = fld->size;
                            if (c->cur.kind == UTOK_ARROW || c->cur.kind == UTOK_LBRACK) {
                                emit_load_sized(c, fld->size);
                                target_is_rodata = false;
                                cur_struct = fld->elem_struct;
                                cur_elem_sz = (cur_struct >= 0) ? c->structs[cur_struct].total_size : 8;
                                cur_arr_len = 0;
                            }
                        }
                    } else {
                        next_tok(c);
                        require_safe_index(c, cur_arr_len);
                        if (literal_index_out_of_bounds(c, c->fn_is_safe, cur_arr_len)) {
                            u_err(c, "compile-time out-of-bounds array index in @safe fn");
                            return;
                        }
                        emit_null_check(c); /* the base, before the index moves it */
                        emit_push_reg(c, GPR_RAX);
                        parse_expr(c);
                        expect_tok(c, UTOK_RBRACK, "expected ']'");
                        emit_safe_bounds_check(c, GPR_RAX, cur_arr_len);
                        emit_pop_reg(c, GPR_RCX);
                        int stride = (cur_struct >= 0) ? c->structs[cur_struct].total_size
                                                       : (cur_elem_sz > 0 ? cur_elem_sz : 8);
                        emit_index_addr(c, stride);
                        store_sz = stride;
                        target_is_aggregate = (cur_struct >= 0);
                        store_kind = elem_kind;
                        elem_kind = VK_RAW;
                        cur_arr_len = 0;
                        if (cur_struct >= 0) {
                            cur_elem_sz = 8;
                        } else if (c->cur.kind == UTOK_LBRACK || c->cur.kind == UTOK_ARROW) {
                            emit_load_sized(c, stride);
                            target_is_rodata = false;
                            cur_elem_sz = 8;
                        }
                    }
                }
                if (c->cur.kind == UTOK_EQ) {
                    if (target_is_aggregate) {
                        u_err(c, "cannot assign a whole struct or array; assign its members or use memcpy");
                        return;
                    }
                    if (target_is_rodata) {
                        u_errf(c, "cannot assign to read-only rodata array '%s'", name);
                        return;
                    }
                    next_tok(c);
                    emit_push_reg(c, GPR_RAX); /* save target lvalue address */
                    parse_expr_as_kind(c, store_kind); /* rhs value in rax */
                    emit_pop_reg(c, GPR_RCX);  /* target addr in rcx */
                    emit_store_sized(c, store_sz);
                    return;
                }
                /* Not an assignment: rewind and parse as expression */
                rewind_text(c, saved_tlen);
                c->reloc_count = saved_reloc_count;
                c->line_count = saved_line_count;
            }
        }
        c->pos = saved_pos;
        c->line = saved_line;
        c->cur = saved_tok;
    }
    parse_expr(c);
}

/* Names declared in a block end with it. Their stack slots and buffers stay reserved,
 * so pointers into an inner-block buffer remain valid. */
static void parse_block(UComp *c) {
    expect_tok(c, UTOK_LBRACE, "expected '{'");
    int outer_local_count = c->local_count;
    int outer_visible_count = c->visible_count;
    while (c->cur.kind != UTOK_RBRACE && c->cur.kind != UTOK_EOF && !c->err) {
        parse_stmt(c);
    }
    expect_tok(c, UTOK_RBRACE, "expected '}'");
    c->local_count = outer_local_count;
    c->visible_count = outer_visible_count;
}

/* A `case` or `else` body is a scope even when it is a single statement without braces */
static void parse_scoped_stmt(UComp *c) {
    if (c->cur.kind == UTOK_LBRACE) { parse_block(c); return; }
    int outer_local_count = c->local_count;
    int outer_visible_count = c->visible_count;
    parse_stmt(c);
    c->local_count = outer_local_count;
    c->visible_count = outer_visible_count;
}

static void parse_struct_def(UComp *c) {
    if (find_struct(c, c->cur.text) >= 0) { u_errf(c, "duplicate definition of struct '%s'", c->cur.text); return; }
    if (c->struct_count >= c->struct_cap) {
        c->struct_cap = c->struct_cap ? c->struct_cap * 2 : 32;
        c->structs = (UStruct *)realloc(c->structs, (size_t)c->struct_cap * sizeof(UStruct));
    }
    UStruct *s = &c->structs[c->struct_count++];
    memset(s, 0, sizeof(*s));
    copy_str64(s->name, c->cur.text);
    expect_tok(c, UTOK_IDENT, "expected struct name");
    expect_tok(c, UTOK_LBRACE, "expected '{'");
    int off = 0;
    int max_align = 1;
    while (c->cur.kind != UTOK_RBRACE && c->cur.kind != UTOK_EOF && !c->err) {
        if (s->field_count >= U_MAX_SFIELDS) {
            u_err(c, "struct exceeds maximum field count (128)");
            return;
        }
        if (find_struct_field(s, c->cur.text) >= 0) {
            u_errf(c, "duplicate field '%s' in struct '%s'", c->cur.text, s->name);
            return;
        }
        UStructField *f = &s->fields[s->field_count++];
        copy_str64(f->name, c->cur.text);
        expect_tok(c, UTOK_IDENT, "expected field name");
        expect_tok(c, UTOK_COLON, "expected ':'");
        int align_sz = 8, total_sz = 8, elem_sz = 8, elem_sidx = -1;
        UValKind value_kind = VK_RAW;
        bool is_arr = false, is_signed = false;
        if (c->cur.kind == UTOK_LBRACK) {
            /* Fixed-size embedded array: [N]u8 | [N]u32 | [N]i64 | [N]MyStruct */
            is_arr = true;
            next_tok(c);
            int64_t arr_n = parse_const_size(c);
            expect_tok(c, UTOK_RBRACK, "expected ']'");
            parse_elem_type(c, &elem_sz, &align_sz, &elem_sidx, &value_kind, &is_signed);
            if (arr_n < 0 || (elem_sz > 0 && arr_n > U_MAX_STRUCT_BYTES / elem_sz)) {
                u_err(c, "struct array field too large");
                return;
            }
            total_sz = (int)(arr_n * elem_sz);
            f->arr_len = arr_n;
        } else {
            parse_elem_type(c, &elem_sz, &align_sz, &elem_sidx, &value_kind, &is_signed);
            total_sz = elem_sz;
            if (elem_sidx >= 0) {
                /* Embedded sub-struct field: behaves like pointer-yielding interior struct,
                 * bounds-checked as an array of one in @safe fns */
                is_arr = true;
                f->arr_len = 1;
            }
        }
        off = (off + align_sz - 1) & ~(align_sz - 1);
        if (total_sz > U_MAX_STRUCT_BYTES - off) {
            u_err(c, "struct too large");
            return;
        }
        f->offset = off;
        f->size = total_sz;
        f->elem_size = elem_sz;
        f->elem_struct = elem_sidx;
        f->value_kind = value_kind;
        f->is_signed = is_signed;
        f->is_array = is_arr;
        off += total_sz;
        if (align_sz > max_align) max_align = align_sz;
        if (c->cur.kind == UTOK_COMMA) next_tok(c);
    }
    s->align = max_align;
    s->total_size = (off + max_align - 1) & ~(max_align - 1);
    s->is_complete = true;
    expect_tok(c, UTOK_RBRACE, "expected '}'");
}

static bool is_pure_leaf_builtin(const char *name) {
    return strcmp(name, "if") == 0 || strcmp(name, "iterate") == 0 ||
           strcmp(name, "return") == 0 ||
           strcmp(name, "select") == 0 || strcmp(name, "sizeof") == 0 ||
           strcmp(name, "offsetof") == 0 || strcmp(name, "add32") == 0 ||
           strcmp(name, "sub32") == 0 || strcmp(name, "not32") == 0 ||
           strcmp(name, "bswap16") == 0 || strcmp(name, "bswap32") == 0 || strcmp(name, "bswap64") == 0 ||
           strcmp(name, "clz64") == 0 || strcmp(name, "ctz64") == 0 || strcmp(name, "popcnt64") == 0 ||
           strcmp(name, "crc32q") == 0 || strcmp(name, "cas64") == 0 || strcmp(name, "prefetch") == 0 ||
           strcmp(name, "mfence") == 0 || strcmp(name, "pause") == 0 ||
           strcmp(name, "pext64") == 0 || strcmp(name, "bzhi64") == 0 ||
           strcmp(name, "f32_neg") == 0 ||
           strcmp(name, "f32_from_int") == 0 || strcmp(name, "f32_to_int") == 0 ||
           strcmp(name, "f32_add") == 0 || strcmp(name, "f32_sub") == 0 ||
           strcmp(name, "f32_mul") == 0 || strcmp(name, "f32_div") == 0 ||
           strcmp(name, "f32_lt") == 0  || strcmp(name, "f32_gt") == 0 ||
           strcmp(name, "f32_min") == 0 || strcmp(name, "f32_max") == 0 || strcmp(name, "f32_sqrt") == 0 ||
           strcmp(name, "f64_from_f32") == 0 || strcmp(name, "f32_from_f64") == 0 ||
           strcmp(name, "f64_from_int") == 0 || strcmp(name, "f64_to_int") == 0 ||
           strcmp(name, "f64_add") == 0 || strcmp(name, "f64_sub") == 0 ||
           strcmp(name, "f64_mul") == 0 || strcmp(name, "f64_div") == 0 ||
           strcmp(name, "f64_min") == 0 || strcmp(name, "f64_max") == 0 ||
           strcmp(name, "f64_lt") == 0  || strcmp(name, "f64_gt") == 0 ||
           strcmp(name, "f64_abs") == 0 || strcmp(name, "f64_neg") == 0 ||
           strcmp(name, "f64_sqrt") == 0;
}

/* Fast single-pass token pre-scan of `{ ... }` to determine leaf status, control flow & local count */
static void prescan_fn_body(UComp *c, bool *out_leaf, int *out_let_count,
                            bool *out_stack_buf, bool *out_has_cf) {
    size_t sp = c->pos; int sl = c->line; UToken st = c->cur;
    bool leaf = (!c->win64 && !c->sanitize);
    int lets = 0;
    bool sbuf = false;
    bool cf = false;

    if (c->cur.kind == UTOK_LBRACE) {
        int depth = 1;
        next_tok(c);
        while (depth > 0 && c->cur.kind != UTOK_EOF) {
            if (c->cur.kind == UTOK_LBRACE) { depth++; next_tok(c); continue; }
            if (c->cur.kind == UTOK_RBRACE) { depth--; next_tok(c); continue; }
            if (c->cur.kind == UTOK_IDENT) {
                char id[64];
                copy_str64(id, c->cur.text);
                next_tok(c);
                if (strcmp(id, "if") == 0 || strcmp(id, "iterate") == 0) {
                    cf = true;
                    continue;
                }
                if (strcmp(id, "switch") == 0) {
                    lets++;
                    cf = true;
                    continue;
                }
                if (strcmp(id, "let") == 0) {
                    lets++;
                    /* Check for stack buffer `let x: [N]...` or `let x: Struct` (no `=`) */
                    if (c->cur.kind == UTOK_IDENT) {
                        next_tok(c);
                        if (c->cur.kind == UTOK_COLON) {
                            next_tok(c);
                            if (c->cur.kind == UTOK_LBRACK) sbuf = true;
                            else if (c->cur.kind == UTOK_IDENT) {
                                int sidx = find_struct(c, c->cur.text);
                                next_tok(c);
                                if (sidx >= 0 && c->cur.kind != UTOK_EQ) sbuf = true;
                            }
                        }
                    }
                    continue;
                }
                /* No `continue`: `match(...)` is an ordinary call to a user fn and must
                 * still clear `leaf` below. */
                if (strcmp(id, "match") == 0) { lets++; cf = true; }
                if (c->cur.kind == UTOK_LPAREN && (!is_pure_leaf_builtin(id) || find_user_fn(c, id))) {
                    leaf = false;
                }
                continue;
            }
            next_tok(c);
        }
    }

    c->pos = sp; c->line = sl; c->cur = st;
    *out_leaf = leaf;
    *out_let_count = lets;
    *out_stack_buf = sbuf;
    *out_has_cf = cf;
}

/* ============================================================================
 * Plane-0 Token-to-Optimizing-IR Lowerer (feeds p0_opt.c + p0_x64.c)
 * ============================================================================ */

typedef struct {
    char    name[64];
    int32_t vreg;
    int     struct_idx;
    int     arr_elem_sz;
    int64_t arr_len;
    bool    arr_signed;
    bool    is_aggregate; /* as ULocal.is_aggregate */
} P0Loc;

typedef struct {
    UComp  *c;
    P0Func *fn;
    P0Loc   locs[U_MAX_LOCALS];
    int     loc_cnt;
    int32_t loop_cont[32];
    int32_t loop_brk[32];
    int     loop_depth;
    int     depth;
    bool    abort;
} P0Build;

static int p0b_find_loc(const P0Build *b, const char *name) {
    for (int i = b->loc_cnt - 1; i >= 0; i--) {
        if (strcmp(b->locs[i].name, name) == 0) return i;
    }
    return -1;
}

static int p0b_add_loc(P0Build *b, const char *name, int sidx, int elem_sz, int64_t arr_len) {
    if (b->loc_cnt >= U_MAX_LOCALS) { b->abort = true; return 0; }
    int idx = b->loc_cnt++;
    copy_str64(b->locs[idx].name, name);
    b->locs[idx].vreg = p0_new_vreg(b->fn, true);
    b->locs[idx].struct_idx = sidx;
    b->locs[idx].arr_elem_sz = elem_sz;
    b->locs[idx].arr_len = arr_len;
    b->locs[idx].arr_signed = false;
    b->locs[idx].is_aggregate = false;
    return idx;
}

/* IR subset of at_lone_struct_var: is the expression at cur just a local of struct type
 * `struct_name` (not an array of them)? */
static bool p0b_at_lone_struct_loc(P0Build *b, const char *struct_name) {
    UComp *c = b->c;
    int sidx = find_struct(c, struct_name);
    if (sidx < 0 || c->cur.kind != UTOK_IDENT) return false;
    int lidx = p0b_find_loc(b, c->cur.text);
    if (lidx < 0 || b->locs[lidx].struct_idx != sidx || b->locs[lidx].arr_len > 0) return false;
    size_t sp = c->pos; int sl = c->line; UToken st = c->cur;
    next_tok(c);
    bool lone = !token_continues_operand(c->cur.kind);
    c->pos = sp; c->line = sl; c->cur = st;
    return lone;
}

static P0Inst p0_mk(P0Op op, int32_t dst, int32_t s0, int32_t s1, int64_t imm, int32_t aux) {
    P0Inst in;
    memset(&in, 0, sizeof(in));
    in.op = op; in.dst = dst; in.src0 = s0; in.src1 = s1; in.src2 = -1;
    in.imm = imm; in.aux = aux;
    return in;
}

static int32_t p0b_expr(P0Build *b);

/* Calls the IR lowers itself: every argument and the return travel in GPRs as
 * plain integers. Float/by-value signatures need the direct path's marshaling. */
static bool p0b_sig_is_plain_int(const UFuncSig *sig) {
    if (!sig->has_sig) return true;
    if (sig->ret_kind != UARG_I64) return false;
    for (int i = 0; i < sig->param_count; i++) {
        if (sig->param_kinds[i] != UARG_I64) return false;
    }
    return true;
}

/* Sign/zero-extend a narrow integer call result (IR twin of emit_extend_ret) */
static int32_t p0b_extend_ret(P0Build *b, int32_t v, URetWidth w) {
    int bits = (w == URET_I32 || w == URET_U32) ? 32 :
               (w == URET_I16 || w == URET_U16) ? 16 :
               (w == URET_I8 || w == URET_U8) ? 8 : 64;
    if (bits == 64) return v;
    bool is_signed = (w == URET_I32 || w == URET_I16 || w == URET_I8);
    int32_t hi = p0_new_vreg(b->fn, false);
    p0_emit(b->fn, p0_mk(P0_SHL_IMM, hi, v, -1, 64 - bits, 0));
    int32_t ext = p0_new_vreg(b->fn, false);
    p0_emit(b->fn, p0_mk(is_signed ? P0_ASHR_IMM : P0_LSHR_IMM, ext, hi, -1, 64 - bits, 0));
    return ext;
}

/* IR twin of parse_expr_as_kind. The IR has no f64 conversions, so those (and any
 * conversion under --no-sse) fall back to the direct path. */
static int32_t p0b_expr_as_kind(P0Build *b, UValKind wanted) {
    UComp *c = b->c;
    if (!is_float_kind(wanted)) return p0b_expr(b);
    int64_t f64_bits;
    if (wanted == VK_F64 && parse_float_literal_as_f64(c, &f64_bits)) {
        int32_t lit = p0_new_vreg(b->fn, false);
        p0_emit(b->fn, p0_mk(P0_CONST, lit, -1, -1, f64_bits, 0));
        return lit;
    }
    UValKind kind = peek_expr_kind(c);
    int32_t val = p0b_expr(b);
    if (b->abort || !(kind == VK_INT || (is_float_kind(kind) && kind != wanted))) return val;
    if (kind != VK_INT || wanted != VK_F32 || (c->no_sse && !b->fn->is_gpu)) {
        b->abort = true;
        return val;
    }
    int32_t converted = p0_new_vreg(b->fn, false);
    p0_emit(b->fn, p0_mk(P0_F32_FROM_INT, converted, val, -1, 0, 0));
    return converted;
}

static int p0b_find_user_func(const UComp *c, const char *name) {
    for (int i = 0; i < c->func_count; i++) {
        if (strcmp(c->funcs[i].name, name) == 0 && !c->funcs[i].is_extern) return i;
    }
    return -1;
}

static bool p0b_reserve_stack(P0Build *b, int64_t bytes);

static int32_t p0b_primary(P0Build *b) {
    UComp *c = b->c;
    if (b->abort || ++b->depth > 128) { b->abort = true; return -1; }
    int32_t res = -1;
    int cur_sidx = -1, cur_esz = 8;
    int64_t cur_alen = 0;
    bool cur_signed = false;

    if (c->cur.kind == UTOK_INT || c->cur.kind == UTOK_FLOAT) {
        res = p0_new_vreg(b->fn, false);
        p0_emit(b->fn, p0_mk(P0_CONST, res, -1, -1, c->cur.ival, 0));
        next_tok(c);
    } else if (c->cur.kind == UTOK_STR) {
        size_t ro = add_rodata_str(c, c->cur.text, (size_t)c->cur.ival);
        res = p0_new_vreg(b->fn, false);
        p0_emit(b->fn, p0_mk(P0_LEA_SYM, res, -1, -1, (int64_t)ro, -1));
        next_tok(c);
    } else if (c->cur.kind == UTOK_LPAREN) {
        next_tok(c);
        res = p0b_expr(b);
        if (c->cur.kind != UTOK_RPAREN) { b->abort = true; b->depth--; return -1; }
        next_tok(c);
    } else if (c->cur.kind == UTOK_IDENT) {
        char name[64];
        copy_str64(name, c->cur.text);
        next_tok(c);
        if (c->cur.kind == UTOK_LPAREN) {
            next_tok(c);
            /* A function the program defines wins over a builtin of the same name */
            const UUserFn *user_fn = find_user_fn(c, name);
            if (user_fn) goto ordinary_call;
            /* Builtins supported directly in Plane-0 IR (CPU x86-64 AND @gpu PTX!) */
            if (strcmp(name, "at") == 0 || strcmp(name, "at_f32") == 0 || strcmp(name, "at_u32") == 0 ||
                strcmp(name, "at_u8") == 0 || strcmp(name, "at_u16") == 0 || strcmp(name, "at_u64") == 0) {
                int sz = (strcmp(name, "at_u8") == 0) ? 1 : (strcmp(name, "at_u16") == 0) ? 2 : (strcmp(name, "at_u64") == 0) ? 8 : 4;
                int sh = (sz == 1) ? 0 : (sz == 2) ? 1 : (sz == 4) ? 2 : 3;
                int32_t base = p0b_expr(b);
                if (c->cur.kind != UTOK_COMMA) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                int32_t idx = p0b_expr(b);
                if (c->cur.kind != UTOK_RPAREN) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                int32_t off = idx;
                if (sh > 0) {
                    int32_t sv = p0_new_vreg(b->fn, false);
                    p0_emit(b->fn, p0_mk(P0_CONST, sv, -1, -1, sh, 0));
                    off = p0_new_vreg(b->fn, false);
                    p0_emit(b->fn, p0_mk(P0_SHL, off, idx, sv, 0, 0));
                }
                int32_t addr = p0_new_vreg(b->fn, false);
                p0_emit(b->fn, p0_mk(P0_ADD, addr, base, off, 0, 0));
                P0Op op = (sz == 1) ? P0_LOAD8 : (sz == 2) ? P0_LOAD16 : (sz == 4) ? P0_LOAD32 : P0_LOAD64;
                res = p0_new_vreg(b->fn, false);
                p0_emit(b->fn, p0_mk(op, res, addr, -1, 0, 0));
            } else if (strcmp(name, "put") == 0 || strcmp(name, "put_f32") == 0 || strcmp(name, "put_u32") == 0 ||
                       strcmp(name, "put_u8") == 0 || strcmp(name, "put_u16") == 0 || strcmp(name, "put_u64") == 0) {
                int sz = (strcmp(name, "put_u8") == 0) ? 1 : (strcmp(name, "put_u16") == 0) ? 2 : (strcmp(name, "put_u64") == 0) ? 8 : 4;
                int sh = (sz == 1) ? 0 : (sz == 2) ? 1 : (sz == 4) ? 2 : 3;
                int32_t base = p0b_expr(b);
                if (c->cur.kind != UTOK_COMMA) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                int32_t idx = p0b_expr(b);
                if (c->cur.kind != UTOK_COMMA) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                int32_t val = p0b_expr(b);
                if (c->cur.kind != UTOK_RPAREN) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                int32_t off = idx;
                if (sh > 0) {
                    int32_t sv = p0_new_vreg(b->fn, false);
                    p0_emit(b->fn, p0_mk(P0_CONST, sv, -1, -1, sh, 0));
                    off = p0_new_vreg(b->fn, false);
                    p0_emit(b->fn, p0_mk(P0_SHL, off, idx, sv, 0, 0));
                }
                int32_t addr = p0_new_vreg(b->fn, false);
                p0_emit(b->fn, p0_mk(P0_ADD, addr, base, off, 0, 0));
                P0Op op = (sz == 1) ? P0_STORE8 : (sz == 2) ? P0_STORE16 : (sz == 4) ? P0_STORE32 : P0_STORE64;
                p0_emit(b->fn, p0_mk(op, -1, addr, val, 0, 0));
                res = val;
            } else if (strcmp(name, "rol32") == 0 || strcmp(name, "ror32") == 0 ||
                       strcmp(name, "rol64") == 0 || strcmp(name, "ror64") == 0 ||
                       strcmp(name, "crc32q") == 0) {
                int32_t a0 = p0b_expr(b);
                if (c->cur.kind != UTOK_COMMA) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                int32_t a1 = p0b_expr(b);
                if (c->cur.kind != UTOK_RPAREN) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                P0Op op = (strcmp(name, "rol32") == 0) ? P0_ROL32 :
                          (strcmp(name, "ror32") == 0) ? P0_ROR32 :
                          (strcmp(name, "rol64") == 0) ? P0_ROL64 :
                          (strcmp(name, "ror64") == 0) ? P0_ROR64 : P0_CRC32Q;
                res = p0_new_vreg(b->fn, false);
                p0_emit(b->fn, p0_mk(op, res, a0, a1, 0, 0));
            } else if (strcmp(name, "clz64") == 0 || strcmp(name, "ctz64") == 0 ||
                       strcmp(name, "popcnt64") == 0 || strcmp(name, "bswap32") == 0 ||
                       strcmp(name, "bswap64") == 0) {
                int32_t a0 = p0b_expr(b);
                if (c->cur.kind != UTOK_RPAREN) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                P0Op op = (strcmp(name, "clz64") == 0) ? P0_CLZ64 :
                          (strcmp(name, "ctz64") == 0) ? P0_CTZ64 :
                          (strcmp(name, "popcnt64") == 0) ? P0_POPCNT64 :
                          (strcmp(name, "bswap32") == 0) ? P0_BSWAP32 : P0_BSWAP64;
                res = p0_new_vreg(b->fn, false);
                p0_emit(b->fn, p0_mk(op, res, a0, -1, 0, 0));
            } else if (strcmp(name, "add32") == 0 || strcmp(name, "sub32") == 0) {
                int32_t a0 = p0b_expr(b);
                if (c->cur.kind != UTOK_COMMA) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                int32_t a1 = p0b_expr(b);
                if (c->cur.kind != UTOK_RPAREN) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                res = p0_new_vreg(b->fn, false);
                p0_emit(b->fn, p0_mk(name[0] == 'a' ? P0_ADD32 : P0_SUB32, res, a0, a1, 0, 0));
            } else if (strcmp(name, "not32") == 0) {
                int32_t a0 = p0b_expr(b);
                if (c->cur.kind != UTOK_RPAREN) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                res = p0_new_vreg(b->fn, false);
                p0_emit(b->fn, p0_mk(P0_NOT32, res, a0, -1, 0, 0));
            } else if (strcmp(name, "ult") == 0 || strcmp(name, "ule") == 0 ||
                       strcmp(name, "ugt") == 0 || strcmp(name, "uge") == 0) {
                int32_t a0 = p0b_expr(b);
                if (c->cur.kind != UTOK_COMMA) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                int32_t a1 = p0b_expr(b);
                if (c->cur.kind != UTOK_RPAREN) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                P0CmpOp cc = (name[1] == 'l' && name[2] == 't') ? P0_CC_ULT :
                             (name[1] == 'l' && name[2] == 'e') ? P0_CC_ULE :
                             (name[1] == 'g' && name[2] == 't') ? P0_CC_UGT : P0_CC_UGE;
                res = p0_new_vreg(b->fn, false);
                p0_emit(b->fn, p0_mk(P0_CMP, res, a0, a1, 0, (int32_t)cc));
            } else if (strcmp(name, "select") == 0) {
                int32_t cond = p0b_expr(b);
                if (c->cur.kind != UTOK_COMMA) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                int32_t vt = p0b_expr(b);
                if (c->cur.kind != UTOK_COMMA) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                int32_t vf = p0b_expr(b);
                if (c->cur.kind != UTOK_RPAREN) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                res = p0_new_vreg(b->fn, false);
                P0Inst sel = p0_mk(P0_SELECT, res, cond, vt, 0, 0);
                sel.src2 = vf;
                p0_emit(b->fn, sel);
            } else if (strcmp(name, "f32_add") == 0 || strcmp(name, "f32_sub") == 0 ||
                       strcmp(name, "f32_mul") == 0 || strcmp(name, "f32_div") == 0 ||
                       strcmp(name, "f32_min") == 0 || strcmp(name, "f32_max") == 0 ||
                       strcmp(name, "f32_lt") == 0  || strcmp(name, "f32_gt") == 0) {
                if (c->no_sse && !b->fn->is_gpu) { b->abort = true; b->depth--; return -1; }
                int32_t a0 = p0b_expr_as_kind(b, VK_F32);
                if (c->cur.kind != UTOK_COMMA) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                int32_t a1 = p0b_expr_as_kind(b, VK_F32);
                if (c->cur.kind != UTOK_RPAREN) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                P0Op op = (strcmp(name, "f32_add") == 0) ? P0_F32_ADD :
                          (strcmp(name, "f32_sub") == 0) ? P0_F32_SUB :
                          (strcmp(name, "f32_mul") == 0) ? P0_F32_MUL :
                          (strcmp(name, "f32_div") == 0) ? P0_F32_DIV :
                          (strcmp(name, "f32_min") == 0) ? P0_F32_MIN :
                          (strcmp(name, "f32_max") == 0) ? P0_F32_MAX :
                          (strcmp(name, "f32_lt") == 0)  ? P0_F32_LT  : P0_F32_GT;
                res = p0_new_vreg(b->fn, false);
                p0_emit(b->fn, p0_mk(op, res, a0, a1, 0, 0));
            } else if (strcmp(name, "gpu_launch") == 0) {
                /* Host-side launch of a @gpu fn:
                 *   gpu_launch(kernel_name, gx, gy, gz, bx, by, bz, smem, arg0, ...) */
                /* @safe cannot launch @gpu kernels (raw device pointers); the direct path reports it */
                if (b->fn->is_safe) { b->abort = true; b->depth--; return -1; }
                if (c->cur.kind != UTOK_IDENT) { b->abort = true; b->depth--; return -1; }
                char kname[64];
                copy_str64(kname, c->cur.text);
                next_tok(c);
                /* A wrong target or argument count is reported by the direct path */
                const UUserFn *kernel = find_user_fn(c, kname);
                if (!kernel || !kernel->is_gpu) { b->abort = true; b->depth--; return -1; }
                int kfidx = find_or_add_func(c, kname, true);
                int32_t packed_v[23]; /* 7 dims/smem + up to 16 kernel args */
                int nvals = 0;
                while (c->cur.kind == UTOK_COMMA && !b->abort) {
                    next_tok(c);
                    if (nvals >= 23) { b->abort = true; b->depth--; return -1; }
                    UValKind wanted = (nvals >= 7 && nvals - 7 < 16) ? kernel->param_kinds[nvals - 7] : VK_RAW;
                    packed_v[nvals++] = p0b_expr_as_kind(b, wanted);
                }
                if (c->cur.kind != UTOK_RPAREN || nvals < 7 || nvals - 7 != kernel->param_count) {
                    b->abort = true; b->depth--; return -1;
                }
                next_tok(c);
                int nargs = nvals - 7;
                if (!p0b_reserve_stack(b, (int64_t)nvals * 8)) { b->abort = true; b->depth--; return -1; }
                int32_t base_v = p0_new_vreg(b->fn, false);
                p0_emit(b->fn, p0_mk(P0_LEA_FRAME, base_v, -1, -1, b->fn->stack_buf_bytes, 0));
                for (int k = 0; k < nvals; k++) {
                    p0_emit(b->fn, p0_mk(P0_STORE64, -1, base_v, packed_v[k], (int64_t)k * 8, 0));
                }
                int32_t nargs_v = p0_new_vreg(b->fn, false);
                p0_emit(b->fn, p0_mk(P0_CONST, nargs_v, -1, -1, nargs, 0));
                P0Inst call = p0_mk(P0_CALL, -1, -1, -1, 2, kfidx);
                call.call_args[0] = base_v;
                call.call_args[1] = nargs_v;
                res = p0_new_vreg(b->fn, false);
                call.dst = res;
                p0_emit(b->fn, call);
                b->fn->has_calls = true;
            } else if (b->fn->is_gpu && (
                       strcmp(name, "gpu_tid_x") == 0 || strcmp(name, "gpu_tid_y") == 0 || strcmp(name, "gpu_tid_z") == 0 ||
                       strcmp(name, "gpu_ntid_x") == 0 || strcmp(name, "gpu_ntid_y") == 0 || strcmp(name, "gpu_ntid_z") == 0 ||
                       strcmp(name, "gpu_ctaid_x") == 0 || strcmp(name, "gpu_ctaid_y") == 0 || strcmp(name, "gpu_ctaid_z") == 0 ||
                       strcmp(name, "gpu_nctaid_x") == 0 || strcmp(name, "gpu_nctaid_y") == 0 || strcmp(name, "gpu_nctaid_z") == 0 ||
                       strcmp(name, "gpu_laneid") == 0 || strcmp(name, "gpu_warpid") == 0 ||
                       strcmp(name, "gpu_activemask") == 0 || strcmp(name, "gpu_smem_ptr") == 0)) {
                if (c->cur.kind != UTOK_RPAREN) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                P0GpuSreg sr = (strcmp(name, "gpu_tid_x") == 0) ? P0_GPU_SREG_TID_X :
                               (strcmp(name, "gpu_tid_y") == 0) ? P0_GPU_SREG_TID_Y :
                               (strcmp(name, "gpu_tid_z") == 0) ? P0_GPU_SREG_TID_Z :
                               (strcmp(name, "gpu_ntid_x") == 0) ? P0_GPU_SREG_NTID_X :
                               (strcmp(name, "gpu_ntid_y") == 0) ? P0_GPU_SREG_NTID_Y :
                               (strcmp(name, "gpu_ntid_z") == 0) ? P0_GPU_SREG_NTID_Z :
                               (strcmp(name, "gpu_ctaid_x") == 0) ? P0_GPU_SREG_CTAID_X :
                               (strcmp(name, "gpu_ctaid_y") == 0) ? P0_GPU_SREG_CTAID_Y :
                               (strcmp(name, "gpu_ctaid_z") == 0) ? P0_GPU_SREG_CTAID_Z :
                               (strcmp(name, "gpu_nctaid_x") == 0) ? P0_GPU_SREG_NCTAID_X :
                               (strcmp(name, "gpu_nctaid_y") == 0) ? P0_GPU_SREG_NCTAID_Y :
                               (strcmp(name, "gpu_nctaid_z") == 0) ? P0_GPU_SREG_NCTAID_Z :
                               (strcmp(name, "gpu_laneid") == 0) ? P0_GPU_SREG_LANEID :
                               (strcmp(name, "gpu_warpid") == 0) ? P0_GPU_SREG_WARPID :
                               (strcmp(name, "gpu_activemask") == 0) ? P0_GPU_SREG_ACTIVEMASK : P0_GPU_SREG_SMEM_PTR;
                res = p0_new_vreg(b->fn, false);
                p0_emit(b->fn, p0_mk(P0_GPU_SREG, res, -1, -1, 0, (int32_t)sr));
            } else if (b->fn->is_gpu && (strcmp(name, "cp_async_commit") == 0 || strcmp(name, "cp_async_wait_all") == 0)) {
                if (c->cur.kind != UTOK_RPAREN) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                p0_emit(b->fn, p0_mk(P0_GPU_CP_ASYNC, -1, -1, -1, 0, (name[9] == 'c') ? 4 : 6));
                res = p0_new_vreg(b->fn, false);
                p0_emit(b->fn, p0_mk(P0_CONST, res, -1, -1, 0, 0));
            } else if (b->fn->is_gpu && strcmp(name, "cp_async_wait") == 0) {
                if (c->cur.kind != UTOK_INT) { b->abort = true; b->depth--; return -1; }
                int64_t nwait = c->cur.ival;
                next_tok(c);
                if (c->cur.kind != UTOK_RPAREN) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                p0_emit(b->fn, p0_mk(P0_GPU_CP_ASYNC, -1, -1, -1, nwait, 5));
                res = p0_new_vreg(b->fn, false);
                p0_emit(b->fn, p0_mk(P0_CONST, res, -1, -1, 0, 0));
            } else if (b->fn->is_gpu && (strcmp(name, "bar_sync") == 0 || strcmp(name, "bar_warp_sync") == 0)) {
                int32_t a0 = p0b_expr(b);
                if (c->cur.kind != UTOK_RPAREN) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                p0_emit(b->fn, p0_mk(P0_GPU_BAR, -1, a0, -1, 0, (name[4] == 'w') ? 1 : 0));
                res = p0_new_vreg(b->fn, false);
                p0_emit(b->fn, p0_mk(P0_CONST, res, -1, -1, 0, 0));
            } else if (b->fn->is_gpu && (
                       strcmp(name, "smem_load8") == 0 || strcmp(name, "smem_load16") == 0 ||
                       strcmp(name, "smem_load32") == 0 || strcmp(name, "smem_load64") == 0)) {
                int32_t a0 = p0b_expr(b);
                if (c->cur.kind != UTOK_RPAREN) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                int sz = (name[9] == '8') ? 1 : (name[9] == '1') ? 2 : (name[9] == '3') ? 4 : 8;
                res = p0_new_vreg(b->fn, false);
                p0_emit(b->fn, p0_mk(P0_GPU_SMEM_LD, res, a0, -1, 0, sz));
            } else if (b->fn->is_gpu && (
                       strcmp(name, "smem_store8") == 0 || strcmp(name, "smem_store16") == 0 ||
                       strcmp(name, "smem_store32") == 0 || strcmp(name, "smem_store64") == 0)) {
                int32_t a0 = p0b_expr(b);
                if (c->cur.kind != UTOK_COMMA) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                int32_t a1 = p0b_expr(b);
                if (c->cur.kind != UTOK_RPAREN) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                int sz = (name[10] == '8') ? 1 : (name[10] == '1') ? 2 : (name[10] == '3') ? 4 : 8;
                p0_emit(b->fn, p0_mk(P0_GPU_SMEM_ST, -1, a0, a1, 0, sz));
                res = p0_new_vreg(b->fn, false);
                p0_emit(b->fn, p0_mk(P0_CONST, res, -1, -1, 0, 0));
            } else if (b->fn->is_gpu && (
                       strcmp(name, "ld_global_v4") == 0 || strcmp(name, "smem_load_v4") == 0 ||
                       strcmp(name, "st_global_v4") == 0 || strcmp(name, "smem_store_v4") == 0)) {
                int32_t a0 = p0b_expr(b);
                if (c->cur.kind != UTOK_COMMA) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                int32_t a1 = p0b_expr(b);
                if (c->cur.kind != UTOK_RPAREN) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                bool is_ld = (strcmp(name, "ld_global_v4") == 0 || strcmp(name, "smem_load_v4") == 0);
                int is_smem = (name[0] == 's' && name[1] == 'm') ? 1 : 0;
                p0_emit(b->fn, p0_mk(is_ld ? P0_GPU_V4_LD : P0_GPU_V4_ST, -1, a0, a1, 0, is_smem));
                res = p0_new_vreg(b->fn, false);
                p0_emit(b->fn, p0_mk(P0_CONST, res, -1, -1, 0, 0));
            } else if (b->fn->is_gpu && (
                       strcmp(name, "cp_async_ca_16") == 0 || strcmp(name, "cp_async_cg_16") == 0 ||
                       strcmp(name, "cp_async_ca_4") == 0)) {
                int32_t a0 = p0b_expr(b);
                if (c->cur.kind != UTOK_COMMA) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                int32_t a1 = p0b_expr(b);
                if (c->cur.kind != UTOK_RPAREN) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                int mode = (strcmp(name, "cp_async_ca_16") == 0) ? 0 : (strcmp(name, "cp_async_cg_16") == 0) ? 1 : 3;
                p0_emit(b->fn, p0_mk(P0_GPU_CP_ASYNC, -1, a0, a1, 0, mode));
                res = p0_new_vreg(b->fn, false);
                p0_emit(b->fn, p0_mk(P0_CONST, res, -1, -1, 0, 0));
            } else if (b->fn->is_gpu && strcmp(name, "cp_async_cg_16_z") == 0) {
                int32_t a0 = p0b_expr(b);
                if (c->cur.kind != UTOK_COMMA) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                int32_t a1 = p0b_expr(b);
                if (c->cur.kind != UTOK_COMMA) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                int32_t a2 = p0b_expr(b);
                if (c->cur.kind != UTOK_RPAREN) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                P0Inst ci = p0_mk(P0_GPU_CP_ASYNC, -1, a0, a1, 0, 2);
                ci.src2 = a2;
                p0_emit(b->fn, ci);
                res = p0_new_vreg(b->fn, false);
                p0_emit(b->fn, p0_mk(P0_CONST, res, -1, -1, 0, 0));
            } else if (b->fn->is_gpu && (
                       strcmp(name, "shfl_bfly_f32") == 0 || strcmp(name, "shfl_bfly_u32") == 0 ||
                       strcmp(name, "shfl_down_f32") == 0 || strcmp(name, "shfl_down_u32") == 0 ||
                       strcmp(name, "shfl_up_f32") == 0   || strcmp(name, "shfl_up_u32") == 0   ||
                       strcmp(name, "shfl_idx_f32") == 0  || strcmp(name, "shfl_idx_u32") == 0)) {
                int32_t a0 = p0b_expr(b);
                if (c->cur.kind != UTOK_COMMA) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                int32_t a1 = p0b_expr(b);
                if (c->cur.kind != UTOK_RPAREN) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                int mode = (name[5] == 'b') ? 0 : (name[5] == 'd') ? 1 : (name[5] == 'u') ? 2 : 3;
                res = p0_new_vreg(b->fn, false);
                p0_emit(b->fn, p0_mk(P0_GPU_SHFL, res, a0, a1, 0, mode));
            } else if (b->fn->is_gpu && (
                       strcmp(name, "ballot_sync") == 0 ||
                       strcmp(name, "warp_vote_all") == 0 || strcmp(name, "warp_vote_any") == 0)) {
                int32_t a0 = p0b_expr(b);
                if (c->cur.kind != UTOK_COMMA) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                int32_t a1 = p0b_expr(b);
                if (c->cur.kind != UTOK_RPAREN) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                int vmode = (strcmp(name, "ballot_sync") == 0) ? 0 :
                            (strcmp(name, "warp_vote_all") == 0) ? 1 : 2;
                res = p0_new_vreg(b->fn, false);
                p0_emit(b->fn, p0_mk(P0_GPU_BALLOT, res, a0, a1, 0, vmode));
            } else if (b->fn->is_gpu && (
                       strcmp(name, "membar_cta") == 0 || strcmp(name, "membar_gl") == 0 ||
                       strcmp(name, "membar_sys") == 0)) {
                if (c->cur.kind != UTOK_RPAREN) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                int mm = (name[7] == 'c') ? 2 : (name[7] == 'g') ? 3 : 4;
                p0_emit(b->fn, p0_mk(P0_GPU_BAR, -1, -1, -1, 0, mm));
                res = p0_new_vreg(b->fn, false);
                p0_emit(b->fn, p0_mk(P0_CONST, res, -1, -1, 0, 0));
            } else if (b->fn->is_gpu && (
                       strcmp(name, "ld_global_nc_u32") == 0 || strcmp(name, "ld_global_nc_u64") == 0 ||
                       strcmp(name, "ld_global_ca_u32") == 0 || strcmp(name, "ld_global_cs_u32") == 0)) {
                int32_t a0 = p0b_expr(b);
                if (c->cur.kind != UTOK_RPAREN) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                int cm = (strcmp(name, "ld_global_nc_u32") == 0) ? 0 :
                         (strcmp(name, "ld_global_nc_u64") == 0) ? 1 :
                         (strcmp(name, "ld_global_ca_u32") == 0) ? 2 : 3;
                res = p0_new_vreg(b->fn, false);
                p0_emit(b->fn, p0_mk(P0_GPU_LD_CACHE, res, a0, -1, 0, cm));
            } else if (b->fn->is_gpu && (
                       strcmp(name, "f64_add") == 0 || strcmp(name, "f64_sub") == 0 ||
                       strcmp(name, "f64_mul") == 0 || strcmp(name, "f64_div") == 0 ||
                       strcmp(name, "f64_min") == 0 || strcmp(name, "f64_max") == 0)) {
                int32_t a0 = p0b_expr(b);
                if (c->cur.kind != UTOK_COMMA) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                int32_t a1 = p0b_expr(b);
                if (c->cur.kind != UTOK_RPAREN) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                int fk = (strcmp(name, "f64_add") == 0) ? 0 : (strcmp(name, "f64_sub") == 0) ? 1 :
                         (strcmp(name, "f64_mul") == 0) ? 2 : (strcmp(name, "f64_div") == 0) ? 3 :
                         (strcmp(name, "f64_min") == 0) ? 4 : 5;
                res = p0_new_vreg(b->fn, false);
                p0_emit(b->fn, p0_mk(P0_GPU_F64, res, a0, a1, 0, fk));
            } else if (b->fn->is_gpu && strcmp(name, "f64_fma") == 0) {
                int32_t a0 = p0b_expr(b);
                if (c->cur.kind != UTOK_COMMA) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                int32_t a1 = p0b_expr(b);
                if (c->cur.kind != UTOK_COMMA) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                int32_t a2 = p0b_expr(b);
                if (c->cur.kind != UTOK_RPAREN) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                res = p0_new_vreg(b->fn, false);
                P0Inst fi = p0_mk(P0_GPU_F64, res, a0, a1, 0, 6);
                fi.src2 = a2;
                p0_emit(b->fn, fi);
            } else if (b->fn->is_gpu && (
                       strcmp(name, "f64_sqrt") == 0 || strcmp(name, "f64_abs") == 0 ||
                       strcmp(name, "f64_neg") == 0 || strcmp(name, "f64_from_f32") == 0 ||
                       strcmp(name, "f32_from_f64") == 0 || strcmp(name, "f64_from_int") == 0 ||
                       strcmp(name, "f64_to_int") == 0)) {
                int32_t a0 = p0b_expr(b);
                if (c->cur.kind != UTOK_RPAREN) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                int fk = (strcmp(name, "f64_sqrt") == 0) ? 7 : (strcmp(name, "f64_abs") == 0) ? 8 :
                         (strcmp(name, "f64_neg") == 0)  ? 9 : (strcmp(name, "f64_from_f32") == 0) ? 10 :
                         (strcmp(name, "f32_from_f64") == 0) ? 11 : (strcmp(name, "f64_from_int") == 0) ? 12 : 13;
                res = p0_new_vreg(b->fn, false);
                p0_emit(b->fn, p0_mk(P0_GPU_F64, res, a0, -1, 0, fk));
            } else if (b->fn->is_gpu && (
                       strcmp(name, "atomic_add_f32") == 0 || strcmp(name, "atomic_add_u32") == 0 ||
                       strcmp(name, "atomic_min_u32") == 0 || strcmp(name, "atomic_max_u32") == 0 ||
                       strcmp(name, "atomic_exch_u32") == 0 ||
                       strcmp(name, "atomic_add_u64") == 0 || strcmp(name, "atomic_min_u64") == 0 ||
                       strcmp(name, "atomic_max_u64") == 0 || strcmp(name, "atomic_exch_u64") == 0 ||
                       strcmp(name, "smem_atomic_add_u32") == 0 || strcmp(name, "smem_atomic_add_f32") == 0 ||
                       strcmp(name, "smem_atomic_min_u32") == 0 || strcmp(name, "smem_atomic_max_u32") == 0 ||
                       strcmp(name, "smem_atomic_exch_u32") == 0)) {
                int32_t a0 = p0b_expr(b);
                if (c->cur.kind != UTOK_COMMA) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                int32_t a1 = p0b_expr(b);
                if (c->cur.kind != UTOK_RPAREN) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                int ak = (strcmp(name, "atomic_add_f32") == 0) ? 0 :
                         (strcmp(name, "atomic_add_u32") == 0) ? 1 :
                         (strcmp(name, "atomic_min_u32") == 0) ? 3 :
                         (strcmp(name, "atomic_max_u32") == 0) ? 4 :
                         (strcmp(name, "atomic_exch_u32") == 0) ? 5 :
                         (strcmp(name, "atomic_add_u64") == 0) ? 6 :
                         (strcmp(name, "atomic_min_u64") == 0) ? 7 :
                         (strcmp(name, "atomic_max_u64") == 0) ? 8 :
                         (strcmp(name, "atomic_exch_u64") == 0) ? 9 :
                         (strcmp(name, "smem_atomic_add_u32") == 0) ? 11 :
                         (strcmp(name, "smem_atomic_add_f32") == 0) ? 12 :
                         (strcmp(name, "smem_atomic_min_u32") == 0) ? 13 :
                         (strcmp(name, "smem_atomic_max_u32") == 0) ? 14 : 15;
                res = p0_new_vreg(b->fn, false);
                p0_emit(b->fn, p0_mk(P0_GPU_ATOMIC, res, a0, a1, 0, ak));
            } else if (b->fn->is_gpu && (
                       strcmp(name, "atomic_cas_u32") == 0 || strcmp(name, "atomic_cas_u64") == 0 ||
                       strcmp(name, "smem_atomic_cas_u32") == 0)) {
                int32_t a0 = p0b_expr(b);
                if (c->cur.kind != UTOK_COMMA) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                int32_t a1 = p0b_expr(b);
                if (c->cur.kind != UTOK_COMMA) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                int32_t a2 = p0b_expr(b);
                if (c->cur.kind != UTOK_RPAREN) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                int ck = (strcmp(name, "atomic_cas_u32") == 0) ? 2 :
                         (strcmp(name, "atomic_cas_u64") == 0) ? 10 : 16;
                res = p0_new_vreg(b->fn, false);
                P0Inst ai = p0_mk(P0_GPU_ATOMIC, res, a0, a1, 0, ck);
                ai.src2 = a2;
                p0_emit(b->fn, ai);
            } else if (b->fn->is_gpu && strcmp(name, "f32_fma") == 0) {
                int32_t a0 = p0b_expr(b);
                if (c->cur.kind != UTOK_COMMA) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                int32_t a1 = p0b_expr(b);
                if (c->cur.kind != UTOK_COMMA) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                int32_t a2 = p0b_expr(b);
                if (c->cur.kind != UTOK_RPAREN) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                res = p0_new_vreg(b->fn, false);
                P0Inst fi = p0_mk(P0_GPU_FMA, res, a0, a1, 0, 0);
                fi.src2 = a2;
                p0_emit(b->fn, fi);
            } else if (b->fn->is_gpu && (
                       strcmp(name, "f32_ex2_approx") == 0 || strcmp(name, "f32_lg2_approx") == 0 ||
                       strcmp(name, "f32_rcp_approx") == 0 || strcmp(name, "f32_rsqrt_approx") == 0 ||
                       strcmp(name, "f32_abs") == 0 ||
                       strcmp(name, "f32_sin_approx") == 0 || strcmp(name, "f32_cos_approx") == 0)) {
                int32_t a0 = p0b_expr(b);
                if (c->cur.kind != UTOK_RPAREN) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                int kind = (strcmp(name, "f32_ex2_approx") == 0) ? 0 :
                           (strcmp(name, "f32_lg2_approx") == 0) ? 1 :
                           (strcmp(name, "f32_rcp_approx") == 0) ? 2 :
                           (strcmp(name, "f32_rsqrt_approx") == 0) ? 3 :
                           (strcmp(name, "f32_abs") == 0) ? 4 :
                           (strcmp(name, "f32_sin_approx") == 0) ? 5 : 6;
                res = p0_new_vreg(b->fn, false);
                p0_emit(b->fn, p0_mk(P0_GPU_MATH, res, a0, -1, 0, kind));
            } else if (b->fn->is_gpu && (
                       strcmp(name, "cvt_f32_to_bf16") == 0 || strcmp(name, "cvt_bf16_to_f32") == 0 ||
                       strcmp(name, "cvt_f32_to_f16") == 0  || strcmp(name, "cvt_f16_to_f32") == 0)) {
                int32_t a0 = p0b_expr(b);
                if (c->cur.kind != UTOK_RPAREN) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                int kind = (strcmp(name, "cvt_f32_to_bf16") == 0) ? 0 :
                           (strcmp(name, "cvt_bf16_to_f32") == 0) ? 1 :
                           (strcmp(name, "cvt_f32_to_f16") == 0)  ? 4 : 5;
                res = p0_new_vreg(b->fn, false);
                p0_emit(b->fn, p0_mk(P0_GPU_CVT, res, a0, -1, 0, kind));
            } else if (b->fn->is_gpu && (
                       strcmp(name, "cvt_f32x2_to_bf16x2") == 0 ||
                       strcmp(name, "cvt_f32x2_to_fp8x2") == 0  ||
                       strcmp(name, "cvt_f32x2_to_f16x2") == 0)) {
                int32_t a0 = p0b_expr(b);
                if (c->cur.kind != UTOK_COMMA) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                int32_t a1 = p0b_expr(b);
                if (c->cur.kind != UTOK_RPAREN) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                int kind = (strcmp(name, "cvt_f32x2_to_bf16x2") == 0) ? 2 :
                           (strcmp(name, "cvt_f32x2_to_fp8x2") == 0)  ? 3 : 6;
                res = p0_new_vreg(b->fn, false);
                p0_emit(b->fn, p0_mk(P0_GPU_CVT, res, a0, a1, 0, kind));
            } else if (b->fn->is_gpu && (
                       strcmp(name, "ldmatrix_x4") == 0 || strcmp(name, "ldmatrix_x4_trans") == 0 ||
                       strcmp(name, "ldmatrix_x2") == 0 || strcmp(name, "ldmatrix_x2_trans") == 0)) {
                int32_t a0 = p0b_expr(b);
                if (c->cur.kind != UTOK_COMMA) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                int32_t a1 = p0b_expr(b);
                if (c->cur.kind != UTOK_RPAREN) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                int mode = (strcmp(name, "ldmatrix_x4") == 0) ? 0 :
                           (strcmp(name, "ldmatrix_x4_trans") == 0) ? 1 :
                           (strcmp(name, "ldmatrix_x2") == 0) ? 2 : 3;
                p0_emit(b->fn, p0_mk(P0_GPU_LDMATRIX, -1, a0, a1, 0, mode));
                res = p0_new_vreg(b->fn, false);
                p0_emit(b->fn, p0_mk(P0_CONST, res, -1, -1, 0, 0));
            } else if (b->fn->is_gpu && (
                       strcmp(name, "mma_m16n8k16_bf16_f32") == 0 ||
                       strcmp(name, "mma_m16n8k16_f16_f32") == 0  ||
                       strcmp(name, "mma_m16n8k32_fp8_f32") == 0)) {
                int32_t args4[4];
                for (int k = 0; k < 4; k++) {
                    if (k > 0) {
                        if (c->cur.kind != UTOK_COMMA) { b->abort = true; b->depth--; return -1; }
                        next_tok(c);
                    }
                    args4[k] = p0b_expr(b);
                }
                if (c->cur.kind != UTOK_RPAREN) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                int mode = (strcmp(name, "mma_m16n8k16_bf16_f32") == 0) ? 0 :
                           (strcmp(name, "mma_m16n8k16_f16_f32") == 0)  ? 1 : 2;
                P0Inst mi = p0_mk(P0_GPU_MMA, -1, -1, -1, 4, mode);
                for (int k = 0; k < 4; k++) mi.call_args[k] = args4[k];
                p0_emit(b->fn, mi);
                res = p0_new_vreg(b->fn, false);
                p0_emit(b->fn, p0_mk(P0_CONST, res, -1, -1, 0, 0));
            } else if (strcmp(name, "umulh64") == 0 || strcmp(name, "smulh64") == 0 ||
                       strcmp(name, "udiv64") == 0 || strcmp(name, "urem64") == 0) {
                int32_t a0 = p0b_expr(b);
                if (c->cur.kind != UTOK_COMMA) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                int32_t a1 = p0b_expr(b);
                if (c->cur.kind != UTOK_RPAREN) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                P0Op op = (strcmp(name, "umulh64") == 0) ? P0_UMULH64 :
                          (strcmp(name, "smulh64") == 0) ? P0_SMULH64 :
                          (strcmp(name, "udiv64") == 0)  ? P0_UDIV : P0_UREM;
                res = p0_new_vreg(b->fn, false);
                p0_emit(b->fn, p0_mk(op, res, a0, a1, 0, 0));
            } else if (!b->fn->is_gpu && strcmp(name, "f32_abs") == 0) {
                int32_t a0 = p0b_expr_as_kind(b, VK_F32);
                if (c->cur.kind != UTOK_RPAREN) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                res = p0_new_vreg(b->fn, false);
                p0_emit(b->fn, p0_mk(P0_F32_ABS, res, a0, -1, 0, 0));
            } else if (!b->fn->is_gpu && !c->no_sse && (
                       strcmp(name, "f32x8_sqrt") == 0 || strcmp(name, "f32x8_hsum") == 0 ||
                       strcmp(name, "f32x8_movemask") == 0 || strcmp(name, "f64x4_sqrt") == 0 ||
                       strcmp(name, "f32x8_from_i32x8") == 0 || strcmp(name, "i32x8_from_f32x8") == 0 ||
                       strcmp(name, "u8x16_to_i16x16") == 0 || strcmp(name, "aesimc") == 0)) {
                int32_t a0 = p0b_expr(b);
                if (c->cur.kind != UTOK_RPAREN) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                P0Op op = P0_VF32_SQRT;
                int aux = 0;
                if (strcmp(name, "f32x8_hsum") == 0) op = P0_VF32_HSUM;
                else if (strcmp(name, "f32x8_movemask") == 0) op = P0_VF32_MOVEMASK;
                else if (strcmp(name, "f64x4_sqrt") == 0) op = P0_VF64_SQRT;
                else if (strcmp(name, "f32x8_from_i32x8") == 0) { op = P0_VCVT_UNARY; aux = 0; }
                else if (strcmp(name, "i32x8_from_f32x8") == 0) { op = P0_VCVT_UNARY; aux = 1; }
                else if (strcmp(name, "u8x16_to_i16x16") == 0) { op = P0_VCVT_UNARY; aux = 2; }
                else if (strcmp(name, "aesimc") == 0) { op = P0_VCVT_UNARY; aux = 3; }
                res = p0_new_vreg(b->fn, false);
                p0_emit(b->fn, p0_mk(op, res, a0, -1, 0, aux));
            } else if (!b->fn->is_gpu && !c->no_sse && (
                       strcmp(name, "f32x8_min") == 0 || strcmp(name, "f32x8_max") == 0 ||
                       strcmp(name, "f32x8_cmplt") == 0 || strcmp(name, "f32x8_cmpgt") == 0 ||
                       strcmp(name, "u8x32_pshufb") == 0 || strcmp(name, "u8x16_pshufb") == 0 ||
                       strcmp(name, "aesenc") == 0 || strcmp(name, "aesenclast") == 0 ||
                       strcmp(name, "aesdec") == 0 || strcmp(name, "aesdeclast") == 0 ||
                       strcmp(name, "sha256msg1") == 0 || strcmp(name, "sha256msg2") == 0 ||
                       strcmp(name, "i32x8_add") == 0 || strcmp(name, "i32x8_sub") == 0 ||
                       strcmp(name, "i32x8_mul") == 0 || strcmp(name, "i32x8_cmpgt") == 0 ||
                       strcmp(name, "i32x8_cmpeq") == 0 || strcmp(name, "i32x8_min") == 0 ||
                       strcmp(name, "i32x8_max") == 0 || strcmp(name, "i32x8_and") == 0 ||
                       strcmp(name, "i32x8_or") == 0 || strcmp(name, "i32x8_xor") == 0 ||
                       strcmp(name, "u8x32_add") == 0 || strcmp(name, "u8x32_sub") == 0 ||
                       strcmp(name, "u8x32_min") == 0 || strcmp(name, "u8x32_max") == 0 ||
                       strcmp(name, "u8x32_avg") == 0 ||
                       strcmp(name, "f64x4_add") == 0 || strcmp(name, "f64x4_sub") == 0 ||
                       strcmp(name, "f64x4_mul") == 0 || strcmp(name, "f64x4_div") == 0 ||
                       strcmp(name, "f64x4_min") == 0 || strcmp(name, "f64x4_max") == 0)) {
                int32_t a0 = p0b_expr(b);
                if (c->cur.kind != UTOK_COMMA) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                int32_t a1 = p0b_expr(b);
                if (c->cur.kind != UTOK_RPAREN) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                P0Op op = P0_VF32_MIN;
                int aux = 0;
                if (strcmp(name, "f32x8_max") == 0) op = P0_VF32_MAX;
                else if (strcmp(name, "f32x8_cmplt") == 0) { op = P0_VF32_CMP; aux = 1; }
                else if (strcmp(name, "f32x8_cmpgt") == 0) { op = P0_VF32_CMP; aux = 14; }
                else if (strcmp(name, "u8x32_pshufb") == 0) op = P0_VI64_PSHUFB;
                else if (strcmp(name, "u8x16_pshufb") == 0) op = P0_VU32_PSHUFB;
                else if (strcmp(name, "aesenc") == 0) op = P0_VAES_ENC;
                else if (strcmp(name, "aesenclast") == 0) op = P0_VAES_ENCLAST;
                else if (strcmp(name, "aesdec") == 0) op = P0_VAES_DEC;
                else if (strcmp(name, "aesdeclast") == 0) op = P0_VAES_DECLAST;
                else if (strcmp(name, "sha256msg1") == 0) { op = P0_VSHA256; aux = 0; }
                else if (strcmp(name, "sha256msg2") == 0) { op = P0_VSHA256; aux = 1; }
                else if (strcmp(name, "i32x8_add") == 0) { op = P0_VI32_ALU; aux = 0; }
                else if (strcmp(name, "i32x8_sub") == 0) { op = P0_VI32_ALU; aux = 1; }
                else if (strcmp(name, "i32x8_mul") == 0) { op = P0_VI32_ALU; aux = 2; }
                else if (strcmp(name, "i32x8_cmpgt") == 0) { op = P0_VI32_ALU; aux = 3; }
                else if (strcmp(name, "i32x8_cmpeq") == 0) { op = P0_VI32_ALU; aux = 4; }
                else if (strcmp(name, "i32x8_min") == 0) { op = P0_VI32_ALU; aux = 5; }
                else if (strcmp(name, "i32x8_max") == 0) { op = P0_VI32_ALU; aux = 6; }
                else if (strcmp(name, "u8x32_add") == 0) { op = P0_VI32_ALU; aux = 7; }
                else if (strcmp(name, "u8x32_sub") == 0) { op = P0_VI32_ALU; aux = 8; }
                else if (strcmp(name, "u8x32_min") == 0) { op = P0_VI32_ALU; aux = 9; }
                else if (strcmp(name, "u8x32_max") == 0) { op = P0_VI32_ALU; aux = 10; }
                else if (strcmp(name, "u8x32_avg") == 0) { op = P0_VI32_ALU; aux = 11; }
                else if (strcmp(name, "i32x8_and") == 0) op = P0_VI64_AND;
                else if (strcmp(name, "i32x8_or") == 0)  op = P0_VI64_OR;
                else if (strcmp(name, "i32x8_xor") == 0) op = P0_VI64_XOR;
                else if (strcmp(name, "f64x4_add") == 0) { op = P0_VF64_ALU; aux = 0; }
                else if (strcmp(name, "f64x4_sub") == 0) { op = P0_VF64_ALU; aux = 1; }
                else if (strcmp(name, "f64x4_mul") == 0) { op = P0_VF64_ALU; aux = 2; }
                else if (strcmp(name, "f64x4_div") == 0) { op = P0_VF64_ALU; aux = 3; }
                else if (strcmp(name, "f64x4_min") == 0) { op = P0_VF64_ALU; aux = 4; }
                else if (strcmp(name, "f64x4_max") == 0) { op = P0_VF64_ALU; aux = 5; }
                res = p0_new_vreg(b->fn, false);
                p0_emit(b->fn, p0_mk(op, res, a0, a1, 0, aux));
            } else if (!b->fn->is_gpu && !c->no_sse && (
                       strcmp(name, "i32x8_shl") == 0 || strcmp(name, "i32x8_lshr") == 0 ||
                       strcmp(name, "i32x8_ashr") == 0)) {
                int32_t a0 = p0b_expr(b);
                if (c->cur.kind != UTOK_COMMA) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                if (c->cur.kind != UTOK_INT) { b->abort = true; b->depth--; return -1; }
                int64_t imm = c->cur.ival;
                next_tok(c);
                if (c->cur.kind != UTOK_RPAREN) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                int aux = (name[6] == 's') ? 0 : (name[6] == 'l') ? 1 : 2;
                res = p0_new_vreg(b->fn, false);
                p0_emit(b->fn, p0_mk(P0_VI32_SHIFT_IMM, res, a0, -1, imm, aux));
            } else if (!b->fn->is_gpu && !c->no_sse && (
                       strcmp(name, "f32x8_blendv") == 0 || strcmp(name, "f64x4_fma") == 0 ||
                       strcmp(name, "sha256rnds2") == 0)) {
                int32_t a0 = p0b_expr(b);
                if (c->cur.kind != UTOK_COMMA) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                int32_t a1 = p0b_expr(b);
                if (c->cur.kind != UTOK_COMMA) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                int32_t a2 = p0b_expr(b);
                if (c->cur.kind != UTOK_RPAREN) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                res = p0_new_vreg(b->fn, false);
                P0Inst bi = (strcmp(name, "f32x8_blendv") == 0) ? p0_mk(P0_VF32_BLENDV, res, a0, a1, 0, 0) :
                            (strcmp(name, "f64x4_fma") == 0)    ? p0_mk(P0_VF64_FMADD, res, a2, a0, 0, 0) :
                                                                  p0_mk(P0_VSHA256, res, a0, a1, 0, 2);
                bi.src2 = (strcmp(name, "f64x4_fma") == 0) ? a1 : a2;
                p0_emit(b->fn, bi);
            } else if (!b->fn->is_gpu && !c->no_sse && strcmp(name, "pclmulqdq") == 0) {
                int32_t a0 = p0b_expr(b);
                if (c->cur.kind != UTOK_COMMA) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                int32_t a1 = p0b_expr(b);
                if (c->cur.kind != UTOK_COMMA) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                if (c->cur.kind != UTOK_INT) { b->abort = true; b->depth--; return -1; }
                int64_t imm = c->cur.ival;
                next_tok(c);
                if (c->cur.kind != UTOK_RPAREN) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                res = p0_new_vreg(b->fn, false);
                p0_emit(b->fn, p0_mk(P0_VPCLMUL, res, a0, a1, imm, 0));
            } else if (!b->fn->is_gpu && !c->no_sse && (
                       strcmp(name, "simd_copy16") == 0 || strcmp(name, "simd_copy32") == 0 ||
                       strcmp(name, "simd_cmpeq_u8x32_mask") == 0 || strcmp(name, "simd_cmpgt_i8x32_mask") == 0 ||
                       strcmp(name, "simd_cmpeq_u8x32_mem_mask") == 0 || strcmp(name, "simd_cmpneq_u8x32_mask") == 0)) {
                if (b->fn->is_safe) { b->abort = true; b->depth--; return -1; }
                int32_t a0 = p0b_expr(b);
                if (c->cur.kind != UTOK_COMMA) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                int32_t a1 = p0b_expr(b);
                if (c->cur.kind != UTOK_RPAREN) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                if (strcmp(name, "simd_copy16") == 0 || strcmp(name, "simd_copy32") == 0) {
                    int sz = (strcmp(name, "simd_copy32") == 0) ? 32 : 16;
                    p0_emit(b->fn, p0_mk(P0_SIMD_COPY, -1, a0, a1, 0, sz));
                    res = p0_new_vreg(b->fn, false);
                    p0_emit(b->fn, p0_mk(P0_CONST, res, -1, -1, 0, 0));
                } else {
                    P0Op op = (strcmp(name, "simd_cmpeq_u8x32_mask") == 0 || strcmp(name, "simd_cmpgt_i8x32_mask") == 0)
                        ? P0_SIMD_CMPEQ_U8X32 : P0_SIMD_CMPEQ_MEM_U8X32;
                    int aux = (strcmp(name, "simd_cmpgt_i8x32_mask") == 0 || strcmp(name, "simd_cmpneq_u8x32_mask") == 0) ? 1 : 0;
                    res = p0_new_vreg(b->fn, false);
                    p0_emit(b->fn, p0_mk(op, res, a0, a1, 0, aux));
                }
            } else if (!b->fn->is_gpu && !c->no_sse && (
                       strcmp(name, "f32x8_load") == 0 || strcmp(name, "i64x4_load") == 0 ||
                       strcmp(name, "i32x8_load") == 0 || strcmp(name, "u8x32_load") == 0 ||
                       strcmp(name, "f64x4_load") == 0 || strcmp(name, "u32x4_load") == 0 ||
                       strcmp(name, "f32x8_splat") == 0 || strcmp(name, "i64x4_splat") == 0 ||
                       strcmp(name, "i32x8_splat") == 0 || strcmp(name, "f64x4_splat") == 0)) {
                bool is_ld = (name[6] == 'l');
                if (is_ld && b->fn->is_safe) { b->abort = true; b->depth--; return -1; }
                int32_t a0 = (strcmp(name, "f32x8_splat") == 0) ? p0b_expr_as_kind(b, VK_F32) :
                             (strcmp(name, "f64x4_splat") == 0) ? p0b_expr_as_kind(b, VK_F64) : p0b_expr(b);
                if (c->cur.kind != UTOK_RPAREN) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                P0Op op = (strcmp(name, "f32x8_load") == 0)  ? P0_VF32_LOAD_IDX :
                          (strcmp(name, "u32x4_load") == 0)  ? P0_VU32_LOAD :
                          (strcmp(name, "f32x8_splat") == 0) ? P0_VF32_SPLAT :
                          (strcmp(name, "i64x4_splat") == 0) ? P0_VI64_SPLAT :
                          (strcmp(name, "i32x8_splat") == 0) ? P0_VI32_SPLAT :
                          (strcmp(name, "f64x4_splat") == 0) ? P0_VF64_SPLAT : P0_VI64_LOAD_IDX;
                res = p0_new_vreg(b->fn, false);
                p0_emit(b->fn, p0_mk(op, res, a0, -1, 0, 0));
            } else if (!b->fn->is_gpu && !c->no_sse && (
                       strcmp(name, "f32x8_store") == 0 || strcmp(name, "i64x4_store") == 0 ||
                       strcmp(name, "i32x8_store") == 0 || strcmp(name, "u8x32_store") == 0 ||
                       strcmp(name, "f64x4_store") == 0 || strcmp(name, "u32x4_store") == 0)) {
                if (b->fn->is_safe) { b->abort = true; b->depth--; return -1; }
                int32_t ptr = p0b_expr(b);
                if (c->cur.kind != UTOK_COMMA) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                int32_t val = p0b_expr(b);
                if (c->cur.kind != UTOK_RPAREN) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                P0Op op = (strcmp(name, "f32x8_store") == 0) ? P0_VF32_STORE_IDX :
                          (strcmp(name, "u32x4_store") == 0) ? P0_VU32_STORE : P0_VI64_STORE_IDX;
                P0Inst st = p0_mk(op, -1, ptr, -1, 0, 0);
                st.src2 = val;
                p0_emit(b->fn, st);
                res = p0_new_vreg(b->fn, false);
                p0_emit(b->fn, p0_mk(P0_CONST, res, -1, -1, 0, 0));
            } else if (!b->fn->is_gpu && !c->no_sse && (
                       strcmp(name, "f32x8_add") == 0 || strcmp(name, "f32x8_sub") == 0 ||
                       strcmp(name, "f32x8_mul") == 0 || strcmp(name, "f32x8_div") == 0 ||
                       strcmp(name, "i64x4_add") == 0 || strcmp(name, "i64x4_sub") == 0 ||
                       strcmp(name, "i64x4_mul") == 0 || strcmp(name, "i64x4_and") == 0 ||
                       strcmp(name, "i64x4_or") == 0  || strcmp(name, "i64x4_xor") == 0 ||
                       strcmp(name, "u32x4_add") == 0 || strcmp(name, "u32x4_sub") == 0 ||
                       strcmp(name, "u32x4_xor") == 0 || strcmp(name, "u32x4_and") == 0 ||
                       strcmp(name, "u32x4_or") == 0)) {
                int32_t a0 = p0b_expr(b);
                if (c->cur.kind != UTOK_COMMA) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                int32_t a1 = p0b_expr(b);
                if (c->cur.kind != UTOK_RPAREN) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                P0Op op = P0_VF32_ADD;
                if (strcmp(name, "f32x8_sub") == 0) op = P0_VF32_SUB;
                else if (strcmp(name, "f32x8_mul") == 0) op = P0_VF32_MUL;
                else if (strcmp(name, "f32x8_div") == 0) op = P0_VF32_DIV;
                else if (strcmp(name, "i64x4_add") == 0) op = P0_VI64_ADD;
                else if (strcmp(name, "i64x4_sub") == 0) op = P0_VI64_SUB;
                else if (strcmp(name, "i64x4_mul") == 0) op = P0_VI64_MUL;
                else if (strcmp(name, "i64x4_and") == 0) op = P0_VI64_AND;
                else if (strcmp(name, "i64x4_or") == 0)  op = P0_VI64_OR;
                else if (strcmp(name, "i64x4_xor") == 0) op = P0_VI64_XOR;
                else if (strcmp(name, "u32x4_add") == 0) op = P0_VU32_ADD;
                else if (strcmp(name, "u32x4_sub") == 0) op = P0_VU32_SUB;
                else if (strcmp(name, "u32x4_xor") == 0) op = P0_VU32_XOR;
                else if (strcmp(name, "u32x4_and") == 0) op = P0_VU32_AND;
                else if (strcmp(name, "u32x4_or") == 0)  op = P0_VU32_OR;
                res = p0_new_vreg(b->fn, false);
                p0_emit(b->fn, p0_mk(op, res, a0, a1, 0, 0));
            } else if (!b->fn->is_gpu && !c->no_sse && strcmp(name, "f32x8_fma") == 0) {
                int32_t a0 = p0b_expr(b);
                if (c->cur.kind != UTOK_COMMA) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                int32_t a1 = p0b_expr(b);
                if (c->cur.kind != UTOK_COMMA) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                int32_t a2 = p0b_expr(b);
                if (c->cur.kind != UTOK_RPAREN) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                res = p0_new_vreg(b->fn, false);
                /* P0_VF32_FMADD computes src0 + src1 * src2; f32x8_fma(a, b, c) = a*b + c */
                P0Inst fi = p0_mk(P0_VF32_FMADD, res, a2, a0, 0, 0);
                fi.src2 = a1;
                p0_emit(b->fn, fi);
            } else if (!b->fn->is_gpu && !c->no_sse && (
                       strcmp(name, "i64x4_shl") == 0 || strcmp(name, "i64x4_lshr") == 0 ||
                       strcmp(name, "i64x4_ashr") == 0 || strcmp(name, "i64x4_ror") == 0 ||
                       strcmp(name, "u32x4_rol") == 0 || strcmp(name, "u32x4_shuf") == 0)) {
                int32_t a0 = p0b_expr(b);
                if (c->cur.kind != UTOK_COMMA) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                if (c->cur.kind != UTOK_INT) { b->abort = true; b->depth--; return -1; }
                int64_t imm = c->cur.ival;
                next_tok(c);
                if (c->cur.kind != UTOK_RPAREN) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                P0Op op = (strcmp(name, "i64x4_shl") == 0)  ? P0_VI64_SHL_IMM :
                          (strcmp(name, "i64x4_lshr") == 0) ? P0_VI64_LSHR_IMM :
                          (strcmp(name, "i64x4_ashr") == 0) ? P0_VI64_ASHR_IMM :
                          (strcmp(name, "i64x4_ror") == 0)  ? P0_VI64_ROR_IMM :
                          (strcmp(name, "u32x4_rol") == 0)  ? P0_VU32_ROL_IMM : P0_VU32_SHUFD;
                res = p0_new_vreg(b->fn, false);
                p0_emit(b->fn, p0_mk(op, res, a0, -1, imm, 0));
            } else if (strcmp(name, "f32_neg") == 0 || strcmp(name, "f32_from_int") == 0 ||
                       strcmp(name, "f32_to_int") == 0 || strcmp(name, "f32_sqrt") == 0 ||
                       strcmp(name, "sqrtf") == 0) {
                if (c->no_sse && !b->fn->is_gpu && name[4] != 'n') { b->abort = true; b->depth--; return -1; }
                bool takes_int = strcmp(name, "f32_from_int") == 0;
                int32_t a0 = takes_int ? p0b_expr(b) : p0b_expr_as_kind(b, VK_F32);
                if (c->cur.kind != UTOK_RPAREN) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                P0Op op = (strcmp(name, "f32_neg") == 0) ? P0_F32_NEG :
                          (strcmp(name, "f32_from_int") == 0) ? P0_F32_FROM_INT :
                          (strcmp(name, "f32_to_int") == 0) ? P0_F32_TO_INT : P0_F32_SQRT;
                res = p0_new_vreg(b->fn, false);
                p0_emit(b->fn, p0_mk(op, res, a0, -1, 0, 0));
            } else if (strcmp(name, "bswap16") == 0) {
                int32_t a0 = p0b_expr(b);
                if (c->cur.kind != UTOK_RPAREN) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                res = p0_new_vreg(b->fn, false);
                p0_emit(b->fn, p0_mk(P0_BSWAP16, res, a0, -1, 0, 0));
            } else if (strcmp(name, "sizeof") == 0) {
                if (c->cur.kind != UTOK_IDENT) { b->abort = true; b->depth--; return -1; }
                int sidx = find_struct(c, c->cur.text);
                if (sidx < 0) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                if (c->cur.kind != UTOK_RPAREN) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                res = p0_new_vreg(b->fn, false);
                p0_emit(b->fn, p0_mk(P0_CONST, res, -1, -1, c->structs[sidx].total_size, 0));
            } else if (strcmp(name, "offsetof") == 0) {
                if (c->cur.kind != UTOK_IDENT) { b->abort = true; b->depth--; return -1; }
                int sidx = find_struct(c, c->cur.text);
                if (sidx < 0) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                if (c->cur.kind != UTOK_COMMA) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                if (c->cur.kind != UTOK_IDENT) { b->abort = true; b->depth--; return -1; }
                int fidx = find_struct_field(&c->structs[sidx], c->cur.text);
                if (fidx < 0) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                if (c->cur.kind != UTOK_RPAREN) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                res = p0_new_vreg(b->fn, false);
                p0_emit(b->fn, p0_mk(P0_CONST, res, -1, -1, c->structs[sidx].fields[fidx].offset, 0));
            } else if (strcmp(name, "spirv_ptr") == 0 || strcmp(name, "spirv_len") == 0 ||
                       strcmp(name, "shader_ptr") == 0 || strcmp(name, "shader_len") == 0) {
                bool is_len = (strstr(name, "_len") != NULL);
                if (c->cur.kind != UTOK_IDENT) { b->abort = true; b->depth--; return -1; }
                char sym[64];
                if (strlen(c->cur.text) + 14 >= sizeof(sym)) { b->abort = true; b->depth--; return -1; }
                snprintf(sym, sizeof(sym), "%s%s", is_len ? "__lat_spv_len_" : "__lat_spv_ptr_", c->cur.text);
                next_tok(c);
                if (c->cur.kind != UTOK_RPAREN) { b->abort = true; b->depth--; return -1; }
                next_tok(c);
                int fidx = find_or_add_func(c, sym, true);
                P0Inst call = p0_mk(P0_CALL, -1, -1, -1, 0, fidx);
                res = p0_new_vreg(b->fn, false);
                call.dst = res;
                p0_emit(b->fn, call);
                b->fn->has_calls = true;
            } else if (strcmp(name, "assert") == 0 || strcmp(name, "call_fn") == 0 ||
                       strcmp(name, "fn_addr") == 0 || strcmp(name, "va_arg") == 0 ||
                       strcmp(name, "udiv") == 0 || strcmp(name, "umod") == 0 ||
                       strncmp(name, "syscall", 7) == 0 ||
                       (strncmp(name, "f32_", 4) == 0 && p0b_find_user_func(c, name) < 0) ||
                       (strncmp(name, "f64_", 4) == 0 && p0b_find_user_func(c, name) < 0) ||
                       strncmp(name, "atomic_", 7) == 0 ||
                       strcmp(name, "cas64") == 0 || strcmp(name, "prefetch") == 0 ||
                       strcmp(name, "mfence") == 0 || strcmp(name, "pause") == 0 ||
                       strcmp(name, "pext64") == 0 || strcmp(name, "bzhi64") == 0 ||
                       strcmp(name, "bounds_check") == 0 ||
                       strcmp(name, "inb") == 0 || strcmp(name, "inw") == 0 || strcmp(name, "inl") == 0 ||
                       strcmp(name, "outb") == 0 || strcmp(name, "outw") == 0 || strcmp(name, "outl") == 0 ||
                       strcmp(name, "rdmsr") == 0 || strcmp(name, "wrmsr") == 0 ||
                       strcmp(name, "rdtsc") == 0 || strncmp(name, "read_cr", 7) == 0 ||
                       strncmp(name, "write_cr", 8) == 0 || strcmp(name, "cli") == 0 ||
                       strcmp(name, "sti") == 0 || strcmp(name, "hlt") == 0 ||
                       strcmp(name, "invlpg") == 0 || strcmp(name, "lgdt") == 0 ||
                       strcmp(name, "lidt") == 0 || strcmp(name, "ltr") == 0 ||
                       strcmp(name, "swapgs") == 0 || strcmp(name, "vmrun") == 0) {
                b->abort = true; b->depth--; return -1;
            } else {
            ordinary_call:;
                /* Host code reaches a @gpu fn only through gpu_launch; the direct path reports it */
                if (user_fn && user_fn->is_gpu && !b->fn->is_gpu) { b->abort = true; b->depth--; return -1; }
                /* @safe cannot call @system; the direct path reports it */
                if (b->fn->is_safe && user_fn && user_fn->is_system) { b->abort = true; b->depth--; return -1; }
                /* Direct function call (up to 8 i64 args) */
                int fidx = find_or_add_func(c, name, true);
                c->func_sigs[fidx].called = true;
                if (b->fn->is_safe) note_call_from_safe_fn(c, fidx);
                /* Copy: argument expressions may add funcs and realloc func_sigs */
                const UFuncSig sig_copy = c->func_sigs[fidx];
                const UFuncSig *sig = &sig_copy;
                if (!p0b_sig_is_plain_int(sig)) { b->abort = true; b->depth--; return -1; }
                P0Inst call = p0_mk(P0_CALL, -1, -1, -1, 0, fidx);
                int na = 0;
                while (c->cur.kind != UTOK_RPAREN && c->cur.kind != UTOK_EOF && !b->abort) {
                    if (na >= 8) { b->abort = true; b->depth--; return -1; }
                    /* Only the direct path passes a variadic float in XMM */
                    if (sig->is_variadic && na >= sig->param_count) {
                        UValKind kind = peek_expr_kind(c);
                        if (kind == VK_F32 || kind == VK_F64) { b->abort = true; b->depth--; return -1; }
                    }
                    /* @safe struct arguments: the direct path accepts more forms and reports errors */
                    if (b->fn->is_safe && user_fn && na < 16 && user_fn->param_struct[na][0] &&
                        !p0b_at_lone_struct_loc(b, user_fn->param_struct[na])) {
                        b->abort = true; b->depth--; return -1;
                    }
                    UValKind wanted = (user_fn && na < 16) ? user_fn->param_kinds[na] : VK_RAW;
                    call.call_args[na++] = p0b_expr_as_kind(b, wanted);
                    if (c->cur.kind == UTOK_COMMA) next_tok(c);
                    else if (c->cur.kind != UTOK_RPAREN) b->abort = true; /* the direct path reports it */
                }
                if (c->cur.kind != UTOK_RPAREN) { b->abort = true; b->depth--; return -1; }
                /* Let the direct path report the arity error */
                if ((sig->has_sig && ((!sig->is_variadic && na != sig->param_count) ||
                                      (sig->is_variadic && na < sig->param_count))) ||
                    (user_fn && na != user_fn->param_count)) {
                    b->abort = true; b->depth--; return -1;
                }
                next_tok(c);
                call.imm = na;
                res = p0_new_vreg(b->fn, false);
                call.dst = res;
                p0_emit(b->fn, call);
                b->fn->has_calls = true;
                res = p0b_extend_ret(b, res, sig->ret_width);
            }
        } else {
            int lidx = p0b_find_loc(b, name);
            if (lidx >= 0) {
                res = b->locs[lidx].vreg;
                cur_sidx = b->locs[lidx].struct_idx;
                cur_esz = b->locs[lidx].arr_elem_sz;
                cur_alen = b->locs[lidx].arr_len;
                cur_signed = b->locs[lidx].arr_signed;
            } else {
                int cidx = find_const(c, name);
                if (cidx >= 0) {
                    res = p0_new_vreg(b->fn, false);
                    p0_emit(b->fn, p0_mk(P0_CONST, res, -1, -1, c->consts[cidx].val, 0));
                } else {
                    int gidx = find_global(c, name);
                    if (gidx >= 0 && c->globals[gidx].extern_sym < 0) {
                        res = p0_new_vreg(b->fn, false);
                        p0_emit(b->fn, p0_mk(P0_LEA_SYM, res, -1, -1, (int64_t)c->globals[gidx].offset,
                                             c->globals[gidx].is_rodata ? -1 : -2));
                        cur_sidx = c->globals[gidx].struct_idx;
                        cur_esz = c->globals[gidx].elem_size > 0 ? c->globals[gidx].elem_size : 8;
                        cur_alen = c->globals[gidx].arr_len;
                    } else {
                        b->abort = true; b->depth--; return -1;
                    }
                }
            }
        }
    } else {
        b->abort = true; b->depth--; return -1;
    }

    /* Postfix: ->field and [idx] */
    while (!b->abort && (c->cur.kind == UTOK_ARROW || c->cur.kind == UTOK_LBRACK)) {
        if (c->cur.kind == UTOK_ARROW) {
            next_tok(c);
            if (cur_sidx < 0 || c->cur.kind != UTOK_IDENT) { b->abort = true; break; }
            int fidx = find_struct_field(&c->structs[cur_sidx], c->cur.text);
            if (fidx < 0) { b->abort = true; break; }
            const UStructField *sf = &c->structs[cur_sidx].fields[fidx];
            next_tok(c);
            if (sf->is_array) {
                int32_t ptr = p0_new_vreg(b->fn, false);
                p0_emit(b->fn, p0_mk(P0_ADD_IMM, ptr, res, -1, sf->offset, 0));
                res = ptr;
                cur_sidx = sf->elem_struct;
                cur_esz = sf->elem_size;
                cur_alen = sf->elem_size > 0 ? (int64_t)(sf->size / sf->elem_size) : 0;
                cur_signed = sf->is_signed;
            } else {
                int32_t out = p0_new_vreg(b->fn, false);
                P0Op op = (sf->size == 1) ? P0_LOAD8 : (sf->size == 2) ? P0_LOAD16 : (sf->size == 4) ? P0_LOAD32 : P0_LOAD64;
                p0_emit(b->fn, p0_mk(op, out, res, -1, sf->offset, sf->is_signed ? 1 : 0));
                res = out;
                cur_sidx = sf->elem_struct;
                cur_esz = 8; cur_alen = 0; cur_signed = false;
            }
        } else {
            next_tok(c);
            /* @safe needs a length to check against; the direct path reports the error */
            if (b->fn->is_safe && cur_alen <= 0) { b->abort = true; break; }
            if (literal_index_out_of_bounds(c, b->fn->is_safe, cur_alen)) { b->abort = true; break; }
            int32_t idx = p0b_expr(b);
            if (c->cur.kind != UTOK_RBRACK) { b->abort = true; break; }
            next_tok(c);
            if (b->fn->is_safe && cur_alen > 0) {
                p0_emit(b->fn, p0_mk(P0_BOUNDS_CHK, -1, idx, -1, cur_alen, 0));
            }
            if (cur_sidx >= 0) {
                /* Struct-array / struct-pointer element address: res + idx * sizeof(struct) */
                int64_t stride_sz = c->structs[cur_sidx].total_size;
                int32_t stride_v = p0_new_vreg(b->fn, false);
                p0_emit(b->fn, p0_mk(P0_CONST, stride_v, -1, -1, stride_sz, 0));
                int32_t off = p0_new_vreg(b->fn, false);
                p0_emit(b->fn, p0_mk(P0_MUL, off, idx, stride_v, 0, 0));
                int32_t eptr = p0_new_vreg(b->fn, false);
                p0_emit(b->fn, p0_mk(P0_ADD, eptr, res, off, 0, 0));
                res = eptr;
                cur_esz = 8; cur_alen = 0; cur_signed = false;
            } else {
                if (cur_esz != 1 && cur_esz != 2 && cur_esz != 4 && cur_esz != 8) { b->abort = true; break; }
                int32_t out = p0_new_vreg(b->fn, false);
                p0_emit(b->fn, p0_mk(P0_LOAD_IDX, out, res, idx, 0, cur_signed ? -cur_esz : cur_esz));
                res = out;
                cur_sidx = -1; cur_esz = 8; cur_alen = 0; cur_signed = false;
            }
        }
    }

    b->depth--;
    return res;
}

static int32_t p0b_unary(P0Build *b) {
    UComp *c = b->c;
    if (b->abort || ++b->depth > 128) { b->abort = true; return -1; }
    int32_t res = -1;
    if (c->cur.kind == UTOK_MINUS) {
        next_tok(c);
        if (c->cur.kind == UTOK_FLOAT) {
            /* Float literals are f32 bit patterns: negate by flipping the IEEE-754 sign
             * bit (integer P0_NEG would two's-complement the bits). Matches parse_unary. */
            uint32_t bits = (uint32_t)c->cur.ival ^ 0x80000000u;
            next_tok(c);
            res = p0_new_vreg(b->fn, false);
            p0_emit(b->fn, p0_mk(P0_CONST, res, -1, -1, (int64_t)bits, 0));
            b->depth--;
            return res;
        }
        int32_t v = p0b_unary(b);
        res = p0_new_vreg(b->fn, false);
        p0_emit(b->fn, p0_mk(P0_NEG, res, v, -1, 0, 0));
    } else if (c->cur.kind == UTOK_TILDE) {
        next_tok(c);
        int32_t v = p0b_unary(b);
        res = p0_new_vreg(b->fn, false);
        p0_emit(b->fn, p0_mk(P0_NOT, res, v, -1, 0, 0));
    } else if (c->cur.kind == UTOK_BANG) {
        next_tok(c);
        int32_t v = p0b_unary(b);
        res = p0_new_vreg(b->fn, false);
        p0_emit(b->fn, p0_mk(P0_LNOT, res, v, -1, 0, 0));
    } else if (c->cur.kind == UTOK_AMP) {
        b->abort = true;
    } else {
        res = p0b_primary(b);
    }
    b->depth--;
    return res;
}

static int32_t p0b_mul(P0Build *b) {
    int32_t lhs = p0b_unary(b);
    while (!b->abort && (b->c->cur.kind == UTOK_STAR || b->c->cur.kind == UTOK_SLASH || b->c->cur.kind == UTOK_MOD)) {
        UTokKind k = b->c->cur.kind; next_tok(b->c);
        int32_t rhs = p0b_unary(b);
        int32_t d = p0_new_vreg(b->fn, false);
        p0_emit(b->fn, p0_mk(k == UTOK_STAR ? P0_MUL : k == UTOK_SLASH ? P0_SDIV : P0_SREM, d, lhs, rhs, 0, 0));
        lhs = d;
    }
    return lhs;
}

static int32_t p0b_add(P0Build *b) {
    int32_t lhs = p0b_mul(b);
    while (!b->abort && (b->c->cur.kind == UTOK_PLUS || b->c->cur.kind == UTOK_MINUS)) {
        UTokKind k = b->c->cur.kind; next_tok(b->c);
        int32_t rhs = p0b_mul(b);
        int32_t d = p0_new_vreg(b->fn, false);
        p0_emit(b->fn, p0_mk(k == UTOK_PLUS ? P0_ADD : P0_SUB, d, lhs, rhs, 0, 0));
        lhs = d;
    }
    return lhs;
}

static int32_t p0b_shift(P0Build *b) {
    int32_t lhs = p0b_add(b);
    while (!b->abort && (b->c->cur.kind == UTOK_SHL || b->c->cur.kind == UTOK_SHR || b->c->cur.kind == UTOK_USHR)) {
        UTokKind k = b->c->cur.kind; next_tok(b->c);
        int32_t rhs = p0b_add(b);
        int32_t d = p0_new_vreg(b->fn, false);
        p0_emit(b->fn, p0_mk(k == UTOK_SHL ? P0_SHL : k == UTOK_USHR ? P0_LSHR : P0_ASHR, d, lhs, rhs, 0, 0));
        lhs = d;
    }
    return lhs;
}

static int32_t p0b_bitand(P0Build *b) {
    int32_t lhs = p0b_shift(b);
    while (!b->abort && b->c->cur.kind == UTOK_AMP) {
        next_tok(b->c);
        int32_t rhs = p0b_shift(b);
        int32_t d = p0_new_vreg(b->fn, false);
        p0_emit(b->fn, p0_mk(P0_AND, d, lhs, rhs, 0, 0));
        lhs = d;
    }
    return lhs;
}

static int32_t p0b_bitxor(P0Build *b) {
    int32_t lhs = p0b_bitand(b);
    while (!b->abort && b->c->cur.kind == UTOK_CARET) {
        next_tok(b->c);
        int32_t rhs = p0b_bitand(b);
        int32_t d = p0_new_vreg(b->fn, false);
        p0_emit(b->fn, p0_mk(P0_XOR, d, lhs, rhs, 0, 0));
        lhs = d;
    }
    return lhs;
}

static int32_t p0b_bitor(P0Build *b) {
    int32_t lhs = p0b_bitxor(b);
    while (!b->abort && b->c->cur.kind == UTOK_PIPE) {
        next_tok(b->c);
        int32_t rhs = p0b_bitxor(b);
        int32_t d = p0_new_vreg(b->fn, false);
        p0_emit(b->fn, p0_mk(P0_OR, d, lhs, rhs, 0, 0));
        lhs = d;
    }
    return lhs;
}

static int32_t p0b_cmp(P0Build *b) {
    int32_t lhs = p0b_bitor(b);
    while (!b->abort && (b->c->cur.kind == UTOK_EQEQ || b->c->cur.kind == UTOK_NE ||
                         b->c->cur.kind == UTOK_LT || b->c->cur.kind == UTOK_LE ||
                         b->c->cur.kind == UTOK_GT || b->c->cur.kind == UTOK_GE)) {
        UTokKind k = b->c->cur.kind; next_tok(b->c);
        int32_t rhs = p0b_bitor(b);
        P0CmpOp cc = (k == UTOK_EQEQ) ? P0_CC_EQ : (k == UTOK_NE) ? P0_CC_NE :
                     (k == UTOK_LT) ? P0_CC_LT : (k == UTOK_LE) ? P0_CC_LE :
                     (k == UTOK_GT) ? P0_CC_GT : P0_CC_GE;
        int32_t d = p0_new_vreg(b->fn, false);
        p0_emit(b->fn, p0_mk(P0_CMP, d, lhs, rhs, 0, (int32_t)cc));
        lhs = d;
    }
    return lhs;
}

static int32_t p0b_logand(P0Build *b) {
    int32_t lhs = p0b_cmp(b);
    while (!b->abort && b->c->cur.kind == UTOK_AMPAMP) {
        next_tok(b->c);
        int32_t res = p0_new_vreg(b->fn, true);
        int32_t lf = p0_new_label(b->fn), le = p0_new_label(b->fn);
        p0_emit(b->fn, p0_mk(P0_CBR_ZERO, -1, lhs, -1, 0, lf));
        int32_t rhs = p0b_cmp(b);
        int32_t nz = p0_new_vreg(b->fn, false);
        p0_emit(b->fn, p0_mk(P0_CMP_IMM, nz, rhs, -1, 0, P0_CC_NE));
        p0_emit(b->fn, p0_mk(P0_MOV, res, nz, -1, 0, 0));
        p0_emit(b->fn, p0_mk(P0_BR, -1, -1, -1, 0, le));
        p0_emit(b->fn, p0_mk(P0_LABEL, -1, -1, -1, 0, lf));
        p0_emit(b->fn, p0_mk(P0_CONST, res, -1, -1, 0, 0));
        p0_emit(b->fn, p0_mk(P0_LABEL, -1, -1, -1, 0, le));
        lhs = res;
    }
    return lhs;
}

static int32_t p0b_expr(P0Build *b) {
    int32_t lhs = p0b_logand(b);
    while (!b->abort && b->c->cur.kind == UTOK_PIPEPIPE) {
        next_tok(b->c);
        int32_t res = p0_new_vreg(b->fn, true);
        int32_t lt = p0_new_label(b->fn), le = p0_new_label(b->fn);
        p0_emit(b->fn, p0_mk(P0_CBR_NONZERO, -1, lhs, -1, 0, lt));
        int32_t rhs = p0b_logand(b);
        int32_t nz = p0_new_vreg(b->fn, false);
        p0_emit(b->fn, p0_mk(P0_CMP_IMM, nz, rhs, -1, 0, P0_CC_NE));
        p0_emit(b->fn, p0_mk(P0_MOV, res, nz, -1, 0, 0));
        p0_emit(b->fn, p0_mk(P0_BR, -1, -1, -1, 0, le));
        p0_emit(b->fn, p0_mk(P0_LABEL, -1, -1, -1, 0, lt));
        p0_emit(b->fn, p0_mk(P0_CONST, res, -1, -1, 1, 0));
        p0_emit(b->fn, p0_mk(P0_LABEL, -1, -1, -1, 0, le));
        lhs = res;
    }
    return lhs;
}

/* Check if a leading '(' in a boolean condition wraps the entire sub-condition
 * (i.e., the matching ')' is followed by a condition terminator: '{', '&&', '||', or ')'). */
static bool p0b_can_unwrap_cond_paren(UComp *c, bool stop_at_rparen) {
    if (c->cur.kind != UTOK_LPAREN) return false;
    size_t sp = c->pos; int sl = c->line; UToken st = c->cur;
    bool prev_err = c->err, prev_lerr = c->lex_err;
    int depth = 0;
    bool can = false;
    while (c->cur.kind != UTOK_EOF) {
        if (c->cur.kind == UTOK_LPAREN) depth++;
        else if (c->cur.kind == UTOK_RPAREN) {
            depth--;
            if (depth == 0) {
                next_tok(c);
                UTokKind nk = c->cur.kind;
                can = (nk == UTOK_LBRACE || nk == UTOK_AMPAMP || nk == UTOK_PIPEPIPE ||
                       (stop_at_rparen && nk == UTOK_RPAREN));
                break;
            }
        }
        next_tok(c);
    }
    c->pos = sp; c->line = sl; c->cur = st;
    c->err = prev_err; c->lex_err = prev_lerr;
    return can;
}

/* Scan ahead at paren depth 0 to check whether `op` (UTOK_PIPEPIPE or UTOK_AMPAMP)
 * appears before the condition ends ('{' or, if stop_at_rparen, ')'). */
static bool p0b_has_top_logop(UComp *c, UTokKind op, bool stop_at_rparen) {
    size_t sp = c->pos; int sl = c->line; UToken st = c->cur;
    bool prev_err = c->err, prev_lerr = c->lex_err;
    int depth = 0;
    bool found = false;
    while (c->cur.kind != UTOK_EOF) {
        if (c->cur.kind == UTOK_LPAREN) depth++;
        else if (c->cur.kind == UTOK_RPAREN) {
            if (depth == 0) {
                if (stop_at_rparen) break;
                break;
            }
            depth--;
        } else if (depth == 0) {
            if (c->cur.kind == UTOK_LBRACE) break;
            if (c->cur.kind == op) { found = true; break; }
            if (op == UTOK_AMPAMP && c->cur.kind == UTOK_PIPEPIPE) break;
        }
        next_tok(c);
    }
    c->pos = sp; c->line = sl; c->cur = st;
    c->err = prev_err; c->lex_err = prev_lerr;
    return found;
}

static void p0b_cond_or(P0Build *b, int32_t l_true, int32_t l_false, bool fall_true, bool stop_at_rparen);

static void p0b_cond_atom(P0Build *b, int32_t l_true, int32_t l_false, bool fall_true, bool stop_at_rparen) {
    UComp *c = b->c;
    if (b->abort || ++b->depth > 128) { b->abort = true; return; }
    if (p0b_can_unwrap_cond_paren(c, stop_at_rparen)) {
        next_tok(c); /* '(' */
        p0b_cond_or(b, l_true, l_false, fall_true, true);
        if (c->cur.kind != UTOK_RPAREN) { b->abort = true; b->depth--; return; }
        next_tok(c); /* ')' */
        b->depth--;
        return;
    }
    if (c->cur.kind == UTOK_BANG) {
        next_tok(c);
        p0b_cond_atom(b, l_false, l_true, !fall_true, stop_at_rparen);
        b->depth--;
        return;
    }
    int32_t cond = p0b_cmp(b);
    if (!b->abort) {
        if (fall_true) p0_emit(b->fn, p0_mk(P0_CBR_ZERO, -1, cond, -1, 0, l_false));
        else           p0_emit(b->fn, p0_mk(P0_CBR_NONZERO, -1, cond, -1, 0, l_true));
    }
    b->depth--;
}

static void p0b_cond_and(P0Build *b, int32_t l_true, int32_t l_false, bool fall_true, bool stop_at_rparen) {
    UComp *c = b->c;
    if (b->abort) return;
    if (!p0b_has_top_logop(c, UTOK_AMPAMP, stop_at_rparen)) {
        p0b_cond_atom(b, l_true, l_false, fall_true, stop_at_rparen);
        return;
    }
    for (;;) {
        int32_t l_next = p0_new_label(b->fn);
        p0b_cond_atom(b, l_next, l_false, true, stop_at_rparen);
        if (b->abort) return;
        p0_emit(b->fn, p0_mk(P0_LABEL, -1, -1, -1, 0, l_next));
        if (c->cur.kind != UTOK_AMPAMP) break;
        next_tok(c);
        if (!p0b_has_top_logop(c, UTOK_AMPAMP, stop_at_rparen)) {
            p0b_cond_atom(b, l_true, l_false, fall_true, stop_at_rparen);
            break;
        }
    }
}

static void p0b_cond_or(P0Build *b, int32_t l_true, int32_t l_false, bool fall_true, bool stop_at_rparen) {
    UComp *c = b->c;
    if (b->abort) return;
    if (!p0b_has_top_logop(c, UTOK_PIPEPIPE, stop_at_rparen)) {
        p0b_cond_and(b, l_true, l_false, fall_true, stop_at_rparen);
        return;
    }
    for (;;) {
        int32_t l_next = p0_new_label(b->fn);
        p0b_cond_and(b, l_true, l_next, false, stop_at_rparen);
        if (b->abort) return;
        p0_emit(b->fn, p0_mk(P0_LABEL, -1, -1, -1, 0, l_next));
        if (c->cur.kind != UTOK_PIPEPIPE) break;
        next_tok(c);
        if (!p0b_has_top_logop(c, UTOK_PIPEPIPE, stop_at_rparen)) {
            p0b_cond_and(b, l_true, l_false, fall_true, stop_at_rparen);
            break;
        }
    }
}

static void p0b_cond_branch(P0Build *b, int32_t l_true, int32_t l_false, bool fall_true, bool stop_at_rparen) {
    p0b_cond_or(b, l_true, l_false, fall_true, stop_at_rparen);
}

static void p0b_block(P0Build *b);

static void p0b_stmt(P0Build *b);
static void p0b_scoped_stmt(P0Build *b);

/* Grow the IR frame; oversized frames go to the direct path, which reports them */
static bool p0b_reserve_stack(P0Build *b, int64_t bytes) {
    int64_t align = (bytes >= 32) ? 32 : (bytes >= 16) ? 16 : 8;
    int64_t rounded = (bytes + align - 1) & ~(align - 1);
    if (b->fn->stack_buf_bytes & (align - 1)) {
        rounded += align - (b->fn->stack_buf_bytes & (align - 1));
    }
    if (rounded > U_MAX_FRAME_BYTES - b->fn->stack_buf_bytes) { b->abort = true; return false; }
    b->fn->stack_buf_bytes += (int32_t)rounded;
    return true;
}

static void p0b_stmt_inner(P0Build *b) {
    UComp *c = b->c;
    if (b->abort || ++b->depth > 128) { b->abort = true; return; }

    if (accept_kw(c, "let")) {
        if (c->cur.kind != UTOK_IDENT) { b->abort = true; b->depth--; return; }
        char name[64]; copy_str64(name, c->cur.text);
        size_t decl_pos = c->pos;
        next_tok(c);
        int sidx = -1;
        UValKind annotated_kind = VK_RAW;
        if (c->cur.kind == UTOK_COLON) {
            next_tok(c);
            if (c->cur.kind == UTOK_LBRACK) {
                /* Stack array: let arr: [N]T */
                next_tok(c);
                int64_t cnt = parse_const_size(c);
                if (c->err || c->cur.kind != UTOK_RBRACK || cnt <= 0 || cnt > 65536) { b->abort = true; b->depth--; return; }
                next_tok(c);
                int esz = 8;
                int elem_sidx = -1;
                bool esigned = false;
                if (c->cur.kind != UTOK_IDENT) { b->abort = true; b->depth--; return; }
                if (strcmp(c->cur.text, "u8") == 0) esz = 1;
                else if (strcmp(c->cur.text, "i8") == 0) { esz = 1; esigned = true; }
                else if (strcmp(c->cur.text, "u16") == 0) esz = 2;
                else if (strcmp(c->cur.text, "i16") == 0) { esz = 2; esigned = true; }
                else if (strcmp(c->cur.text, "u32") == 0) esz = 4;
                else if (strcmp(c->cur.text, "i32") == 0) { esz = 4; esigned = true; }
                else if (strcmp(c->cur.text, "f32") == 0) esz = 4;
                else if (strcmp(c->cur.text, "i64") == 0 || strcmp(c->cur.text, "u64") == 0 ||
                         strcmp(c->cur.text, "f64") == 0 || strcmp(c->cur.text, "ptr") == 0) esz = 8;
                else {
                    elem_sidx = find_struct(c, c->cur.text);
                    if (elem_sidx < 0) { b->abort = true; b->depth--; return; }
                    esz = c->structs[elem_sidx].total_size;
                }
                next_tok(c);
                if (!p0b_reserve_stack(b, cnt * esz)) { b->depth--; return; }
                int lidx = p0b_add_loc(b, name, elem_sidx, esz, cnt);
                b->locs[lidx].arr_signed = esigned;
                b->locs[lidx].is_aggregate = true;
                p0_emit(b->fn, p0_mk(P0_LEA_FRAME, b->locs[lidx].vreg, -1, -1, b->fn->stack_buf_bytes, 0));
                declare_let_var(c, decl_pos);
                b->depth--;
                return;
            }
            sidx = find_struct(c, c->cur.text);
            if (sidx < 0 && !scalar_annotation_kind(c->cur.text, &annotated_kind)) {
                b->abort = true; b->depth--; return; /* the direct path reports it */
            }
            next_tok(c);
            if (c->cur.kind != UTOK_EQ && sidx >= 0) {
                int64_t size = c->structs[sidx].total_size;
                if (!p0b_reserve_stack(b, size < 8 ? 8 : size)) { b->depth--; return; }
                int lidx = p0b_add_loc(b, name, sidx, 8, 0);
                b->locs[lidx].is_aggregate = true;
                p0_emit(b->fn, p0_mk(P0_LEA_FRAME, b->locs[lidx].vreg, -1, -1, b->fn->stack_buf_bytes, 0));
                declare_let_var(c, decl_pos);
                b->depth--;
                return;
            }
        }
        if (c->cur.kind != UTOK_EQ) { b->abort = true; b->depth--; return; }
        /* @safe limits what a struct pointer may be set to; the direct path checks it */
        if (b->fn->is_safe && sidx >= 0) { b->abort = true; b->depth--; return; }
        next_tok(c);
        int32_t val = p0b_expr_as_kind(b, annotated_kind);
        int lidx = p0b_add_loc(b, name, sidx, 8, 0);
        p0_emit(b->fn, p0_mk(P0_MOV, b->locs[lidx].vreg, val, -1, 0, 0));
        declare_let_var(c, decl_pos);
        b->depth--;
        return;
    }

    if (accept_kw(c, "return")) {
        int32_t val = -1;
        if (c->fn_is_main && at_float_literal(c)) { b->abort = true; b->depth--; return; }
        if (c->cur.kind != UTOK_RBRACE) val = p0b_expr(b);
        p0_emit(b->fn, p0_mk(P0_RET, -1, val, -1, 0, 0));
        b->depth--;
        return;
    }

    if (accept_kw(c, "if")) {
        int32_t l_true = p0_new_label(b->fn);
        int32_t l_else = p0_new_label(b->fn);
        p0b_cond_branch(b, l_true, l_else, true, false);
        p0_emit(b->fn, p0_mk(P0_LABEL, -1, -1, -1, 0, l_true));
        p0b_block(b);
        if (accept_kw(c, "else")) {
            int32_t l_end = p0_new_label(b->fn);
            p0_emit(b->fn, p0_mk(P0_BR, -1, -1, -1, 0, l_end));
            p0_emit(b->fn, p0_mk(P0_LABEL, -1, -1, -1, 0, l_else));
            p0b_scoped_stmt(b);
            p0_emit(b->fn, p0_mk(P0_LABEL, -1, -1, -1, 0, l_end));
        } else {
            p0_emit(b->fn, p0_mk(P0_LABEL, -1, -1, -1, 0, l_else));
        }
        b->depth--;
        return;
    }

    if (accept_kw(c, "iterate")) {
        if (b->loop_depth >= 32 || c->cur.kind != UTOK_IDENT) { b->abort = true; b->depth--; return; }
        char iname[64]; copy_str64(iname, c->cur.text);
        next_tok(c);
        if (!accept_kw(c, "in")) { b->abort = true; b->depth--; return; }
        int32_t lim = p0b_expr(b);
        if (b->abort) { b->depth--; return; }
        if (b->loc_cnt >= U_MAX_LOCALS) { b->abort = true; b->depth--; return; }
        int saved_loc_cnt = b->loc_cnt;
        int32_t iv = p0_new_vreg(b->fn, true);
        int lidx = b->loc_cnt++;
        memset(&b->locs[lidx], 0, sizeof(b->locs[lidx]));
        copy_str64(b->locs[lidx].name, iname);
        b->locs[lidx].vreg = iv;
        b->locs[lidx].struct_idx = -1;
        int32_t z = p0_new_vreg(b->fn, false);
        p0_emit(b->fn, p0_mk(P0_CONST, z, -1, -1, 0, 0));
        p0_emit(b->fn, p0_mk(P0_MOV, iv, z, -1, 0, 0));
        int32_t l_top = p0_new_label(b->fn);
        int32_t l_body = p0_new_label(b->fn);
        int32_t l_exit = p0_new_label(b->fn);
        b->loop_cont[b->loop_depth] = l_top;
        b->loop_brk[b->loop_depth] = l_exit;
        b->loop_depth++;
        p0_emit(b->fn, p0_mk(P0_LABEL, -1, -1, -1, 0, l_top));
        p0_emit(b->fn, p0_mk(P0_CBR_CMP, -1, iv, lim, 0, p0_cbr_aux(P0_CC_GE, l_exit)));
        p0_emit(b->fn, p0_mk(P0_LABEL, -1, -1, -1, 0, l_body));
        p0b_block(b);
        int32_t one = p0_new_vreg(b->fn, false);
        int32_t next_i = p0_new_vreg(b->fn, false);
        p0_emit(b->fn, p0_mk(P0_CONST, one, -1, -1, 1, 0));
        p0_emit(b->fn, p0_mk(P0_ADD, next_i, iv, one, 0, 0));
        p0_emit(b->fn, p0_mk(P0_MOV, iv, next_i, -1, 0, 0));
        p0_emit(b->fn, p0_mk(P0_BR, -1, -1, -1, 0, l_top));
        p0_emit(b->fn, p0_mk(P0_LABEL, -1, -1, -1, 0, l_exit));
        b->loop_depth--;
        b->loc_cnt = saved_loc_cnt;
        b->depth--;
        return;
    }

    if (accept_kw(c, "fix")) {
        if (b->loop_depth >= 32 || c->cur.kind != UTOK_IDENT) { b->abort = true; b->depth--; return; }
        char iname[64]; copy_str64(iname, c->cur.text);
        next_tok(c);
        if (!accept_kw(c, "in")) { b->abort = true; b->depth--; return; }
        int32_t lim = p0b_expr(b);
        if (b->abort || !accept_kw(c, "until")) { b->abort = true; b->depth--; return; }
        if (b->loc_cnt >= U_MAX_LOCALS) { b->abort = true; b->depth--; return; }
        int saved_loc_cnt = b->loc_cnt;
        int32_t iv = p0_new_vreg(b->fn, true);
        int lidx = b->loc_cnt++;
        memset(&b->locs[lidx], 0, sizeof(b->locs[lidx]));
        copy_str64(b->locs[lidx].name, iname);
        b->locs[lidx].vreg = iv;
        b->locs[lidx].struct_idx = -1;
        int32_t z = p0_new_vreg(b->fn, false);
        p0_emit(b->fn, p0_mk(P0_CONST, z, -1, -1, 0, 0));
        p0_emit(b->fn, p0_mk(P0_MOV, iv, z, -1, 0, 0));
        int32_t l_top = p0_new_label(b->fn);
        int32_t l_exit = p0_new_label(b->fn);
        b->loop_cont[b->loop_depth] = l_top;
        b->loop_brk[b->loop_depth] = l_exit;
        b->loop_depth++;
        p0_emit(b->fn, p0_mk(P0_LABEL, -1, -1, -1, 0, l_top));
        p0_emit(b->fn, p0_mk(P0_CBR_CMP, -1, iv, lim, 0, p0_cbr_aux(P0_CC_GE, l_exit)));
        int32_t cond = p0b_expr(b);
        if (b->abort) { b->loop_depth--; b->loc_cnt = saved_loc_cnt; b->depth--; return; }
        p0_emit(b->fn, p0_mk(P0_CBR_NONZERO, -1, cond, -1, 0, l_exit));
        p0b_block(b);
        int32_t one = p0_new_vreg(b->fn, false);
        int32_t next_i = p0_new_vreg(b->fn, false);
        p0_emit(b->fn, p0_mk(P0_CONST, one, -1, -1, 1, 0));
        p0_emit(b->fn, p0_mk(P0_ADD, next_i, iv, one, 0, 0));
        p0_emit(b->fn, p0_mk(P0_MOV, iv, next_i, -1, 0, 0));
        p0_emit(b->fn, p0_mk(P0_BR, -1, -1, -1, 0, l_top));
        p0_emit(b->fn, p0_mk(P0_LABEL, -1, -1, -1, 0, l_exit));
        b->loop_depth--;
        b->loc_cnt = saved_loc_cnt;
        b->depth--;
        return;
    }

    if (accept_kw(c, "switch")) {
        int32_t disc = p0b_expr(b);
        if (b->abort || c->cur.kind != UTOK_LBRACE) { b->abort = true; b->depth--; return; }
        next_tok(c);
        int32_t l_end = p0_new_label(b->fn);
        bool has_default = false;
        int32_t l_def = -1;
        UCaseSet seen_cases = { NULL, 0, 0 };
        while (!b->abort && c->cur.kind != UTOK_RBRACE && c->cur.kind != UTOK_EOF) {
            if (accept_kw(c, "case")) {
                int64_t val = 0;
                if (c->cur.kind == UTOK_IDENT) {
                    int cidx = find_const(c, c->cur.text);
                    if (cidx < 0) { b->abort = true; break; }
                    val = c->consts[cidx].val;
                    next_tok(c);
                } else {
                    bool neg = false;
                    if (c->cur.kind == UTOK_MINUS) { neg = true; next_tok(c); }
                    if (c->cur.kind != UTOK_INT) { b->abort = true; break; }
                    val = apply_literal_sign(c->cur.ival, neg);
                    next_tok(c);
                }
                if (c->cur.kind != UTOK_COLON || !case_set_add(&seen_cases, val)) { b->abort = true; break; }
                next_tok(c);
                int32_t l_next = p0_new_label(b->fn);
                /* Fused compare+branch packs the label into 16 bits; fall back to the direct path rather than abort. */
                if (!p0_cbr_label_fits(l_next)) { b->abort = true; break; }
                if (val >= -2147483648LL && val <= 2147483647LL) {
                    p0_emit(b->fn, p0_mk(P0_CBR_CMP_IMM, -1, disc, -1, val,
                                         p0_cbr_aux(P0_CC_NE, l_next)));
                } else {
                    int32_t kv = p0_new_vreg(b->fn, false);
                    p0_emit(b->fn, p0_mk(P0_CONST, kv, -1, -1, val, 0));
                    p0_emit(b->fn, p0_mk(P0_CBR_CMP, -1, disc, kv, 0,
                                         p0_cbr_aux(P0_CC_NE, l_next)));
                }
                p0b_scoped_stmt(b);
                p0_emit(b->fn, p0_mk(P0_BR, -1, -1, -1, 0, l_end));
                p0_emit(b->fn, p0_mk(P0_LABEL, -1, -1, -1, 0, l_next));
            } else if (accept_kw(c, "default")) {
                if (c->cur.kind != UTOK_COLON || has_default) { b->abort = true; break; }
                next_tok(c);
                int32_t l_after_def = p0_new_label(b->fn);
                l_def = p0_new_label(b->fn);
                has_default = true;
                p0_emit(b->fn, p0_mk(P0_BR, -1, -1, -1, 0, l_after_def));
                p0_emit(b->fn, p0_mk(P0_LABEL, -1, -1, -1, 0, l_def));
                p0b_scoped_stmt(b);
                p0_emit(b->fn, p0_mk(P0_BR, -1, -1, -1, 0, l_end));
                p0_emit(b->fn, p0_mk(P0_LABEL, -1, -1, -1, 0, l_after_def));
            } else {
                b->abort = true;
                break;
            }
        }
        free(seen_cases.vals);
        if (b->abort || c->cur.kind != UTOK_RBRACE) { b->abort = true; b->depth--; return; }
        next_tok(c);
        if (has_default) {
            p0_emit(b->fn, p0_mk(P0_BR, -1, -1, -1, 0, l_def));
        }
        p0_emit(b->fn, p0_mk(P0_LABEL, -1, -1, -1, 0, l_end));
        b->depth--;
        return;
    }

    if (c->cur.kind == UTOK_IDENT && strcmp(c->cur.text, "match") == 0 && p0b_find_loc(b, "match") < 0) {
        b->abort = true; b->depth--; return;
    }

    /* Stream-array initialization for lifted map: arr[i] = expr */
    if (c->cur.kind == UTOK_IDENT) {
        size_t sp = c->pos; int sl = c->line; UToken st = c->cur;
        char name[64]; copy_str64(name, c->cur.text); next_tok(c);

        if (c->cur.kind == UTOK_LBRACK || c->cur.kind == UTOK_ARROW) {
            int lidx = p0b_find_loc(b, name);
            int gidx = (lidx < 0) ? find_global(c, name) : -1;
            int32_t base = -1; int esz = 8; int64_t alen = 0; int sidx = -1;
            UValKind elem_kind = VK_RAW; /* of the elements of the array indexed next */
            if (lidx >= 0) {
                base = b->locs[lidx].vreg; esz = b->locs[lidx].arr_elem_sz;
                alen = b->locs[lidx].arr_len; sidx = b->locs[lidx].struct_idx;
                const UVarInfo *var = find_var_info(c, name);
                if (var) elem_kind = var->elem_kind;
            } else if (gidx >= 0 && c->globals[gidx].extern_sym < 0 && !c->globals[gidx].is_rodata) {
                base = p0_new_vreg(b->fn, false);
                p0_emit(b->fn, p0_mk(P0_LEA_SYM, base, -1, -1, (int64_t)c->globals[gidx].offset, -2));
                esz = c->globals[gidx].elem_size > 0 ? c->globals[gidx].elem_size : 8;
                alen = c->globals[gidx].arr_len; sidx = c->globals[gidx].struct_idx;
            }
            if (base >= 0) {
                while (!b->abort && (c->cur.kind == UTOK_ARROW || c->cur.kind == UTOK_LBRACK)) {
                    if (c->cur.kind == UTOK_ARROW) {
                        next_tok(c);
                        if (sidx < 0 || c->cur.kind != UTOK_IDENT) { b->abort = true; break; }
                        int fidx = find_struct_field(&c->structs[sidx], c->cur.text);
                        if (fidx < 0) { b->abort = true; break; }
                        const UStructField *sf = &c->structs[sidx].fields[fidx];
                        next_tok(c);
                        elem_kind = VK_RAW;
                        if (sf->is_array) {
                            int32_t ptr = p0_new_vreg(b->fn, false);
                            p0_emit(b->fn, p0_mk(P0_ADD_IMM, ptr, base, -1, sf->offset, 0));
                            base = ptr;
                            sidx = sf->elem_struct;
                            esz = sf->elem_size;
                            alen = sf->elem_size > 0 ? (int64_t)(sf->size / sf->elem_size) : 0;
                            elem_kind = sf->value_kind;
                        } else if (c->cur.kind == UTOK_EQ) {
                            next_tok(c);
                            int32_t val = p0b_expr_as_kind(b, sf->value_kind);
                            P0Op op = (sf->size == 1) ? P0_STORE8 : (sf->size == 2) ? P0_STORE16 :
                                      (sf->size == 4) ? P0_STORE32 : P0_STORE64;
                            p0_emit(b->fn, p0_mk(op, -1, base, val, sf->offset, 0));
                            b->depth--;
                            return;
                        } else if (c->cur.kind == UTOK_ARROW || c->cur.kind == UTOK_LBRACK) {
                            int32_t ptr = p0_new_vreg(b->fn, false);
                            /* Load only the field's width, like the direct path */
                            P0Op load = (sf->size == 1) ? P0_LOAD8 : (sf->size == 2) ? P0_LOAD16 :
                                        (sf->size == 4) ? P0_LOAD32 : P0_LOAD64;
                            p0_emit(b->fn, p0_mk(load, ptr, base, -1, sf->offset, 0));
                            base = ptr;
                            sidx = sf->elem_struct;
                            esz = 8; alen = 0;
                        } else {
                            b->abort = true; break;
                        }
                    } else {
                        next_tok(c);
                        if (b->fn->is_safe && alen <= 0) { b->abort = true; break; } /* as in p0b_primary */
                        if (literal_index_out_of_bounds(c, b->fn->is_safe, alen)) { b->abort = true; break; }
                        int32_t idx = p0b_expr(b);
                        if (c->cur.kind != UTOK_RBRACK) { b->abort = true; break; }
                        next_tok(c);
                        if (b->fn->is_safe && alen > 0) {
                            p0_emit(b->fn, p0_mk(P0_BOUNDS_CHK, -1, idx, -1, alen, 0));
                        }
                        if (sidx >= 0) {
                            int64_t stride_sz = c->structs[sidx].total_size;
                            int32_t stride_v = p0_new_vreg(b->fn, false);
                            p0_emit(b->fn, p0_mk(P0_CONST, stride_v, -1, -1, stride_sz, 0));
                            int32_t off = p0_new_vreg(b->fn, false);
                            p0_emit(b->fn, p0_mk(P0_MUL, off, idx, stride_v, 0, 0));
                            int32_t eptr = p0_new_vreg(b->fn, false);
                            p0_emit(b->fn, p0_mk(P0_ADD, eptr, base, off, 0, 0));
                            base = eptr;
                            esz = 8; alen = 0;
                        } else if (c->cur.kind == UTOK_EQ && (esz == 1 || esz == 2 || esz == 4 || esz == 8)) {
                            next_tok(c);
                            int32_t val = p0b_expr_as_kind(b, elem_kind);
                            P0Inst si = p0_mk(P0_STORE_IDX, -1, base, idx, 0, esz);
                            si.src2 = val;
                            p0_emit(b->fn, si);
                            b->depth--;
                            return;
                        } else {
                            b->abort = true; break;
                        }
                    }
                }
            }
            c->pos = sp; c->line = sl; c->cur = st;
            b->abort = true; b->depth--; return;
        }

        c->pos = sp; c->line = sl; c->cur = st;
    }

    p0b_expr(b);
    b->depth--;
}

/*
 * Lower one statement with its instructions stamped with the statement's source line.
 * The enclosing statement's line is restored afterwards so code an outer statement
 * emits after a nested block (loop back-edges, join labels) is credited to the outer
 * statement, not to the last nested one.
 */
static void p0b_stmt(P0Build *b) {
    int outer_line = b->fn->cur_src_line;
    int outer_file = b->fn->cur_src_file;
    b->fn->cur_src_line = b->c->cur.line;
    b->fn->cur_src_file = b->c->cur_file_index;
    p0b_stmt_inner(b);
    b->fn->cur_src_line = outer_line;
    b->fn->cur_src_file = outer_file;
}

static void p0b_block(P0Build *b) {
    UComp *c = b->c;
    if (b->abort || c->cur.kind != UTOK_LBRACE) { b->abort = true; return; }
    next_tok(c);
    int outer_loc_cnt = b->loc_cnt; /* block scope, as in parse_block */
    int outer_visible_count = c->visible_count;
    while (!b->abort && c->cur.kind != UTOK_RBRACE && c->cur.kind != UTOK_EOF) {
        p0b_stmt(b);
    }
    b->loc_cnt = outer_loc_cnt;
    c->visible_count = outer_visible_count;
    if (c->cur.kind != UTOK_RBRACE) { b->abort = true; return; }
    next_tok(c);
}

/* IR twin of parse_scoped_stmt */
static void p0b_scoped_stmt(P0Build *b) {
    if (b->c->cur.kind == UTOK_LBRACE) { p0b_block(b); return; }
    int outer_loc_cnt = b->loc_cnt;
    int outer_visible_count = b->c->visible_count;
    p0b_stmt(b);
    b->loc_cnt = outer_loc_cnt;
    b->c->visible_count = outer_visible_count;
}

/* P0_CBR_CMP(_IMM) packs its target label into the low 16 bits of `aux` (condition
 * code in the high bits), so every label of an IR function must fit in 0..0xFFFF.
 * The inliner later appends callee labels on top of the caller's count (at most a
 * few thousand: <4096 inlined instructions per round, 3 rounds), so leave headroom
 * for it; larger functions take the direct path, which has no such limit. */
#define P0_MAX_LOWERED_LABELS (0xFFFF - 16384)

static P0Func *try_lower_fn_to_p0(UComp *c, const char *name, int fidx, int decl_line,
                                  char param_names[][64], const int *param_structs, int param_count) {
    if (c->win64 || c->sanitize || c->return_thunk || c->no_red_zone || c->mcmodel_kernel || param_count > 16) {
        return NULL;
    }
    size_t sp = c->pos; int sl = c->line; UToken st = c->cur;
    int saved_fcnt = c->func_count;
    P0Func *fn = p0_func_new(name, fidx, param_count, c->fn_is_safe);
    if (!fn) return NULL;
    fn->is_gpu = c->fn_is_gpu;
    fn->decl_line = decl_line;
    fn->decl_file = c->cur_file_index;
    fn->cur_src_line = decl_line;
    fn->cur_src_file = c->cur_file_index;

    P0Build b;
    memset(&b, 0, sizeof(b));
    b.c = c;
    b.fn = fn;

    for (int i = 0; i < param_count; i++) {
        int lidx = p0b_add_loc(&b, param_names[i], param_structs[i], 8, 0);
        p0_emit(fn, p0_mk(P0_PARAM, b.locs[lidx].vreg, -1, -1, i, 0));
    }
    reset_visible_vars(c, param_count);

    p0b_block(&b);
    if (fn->label_count > P0_MAX_LOWERED_LABELS) b.abort = true;
    if (b.abort || c->err) {
        p0_func_free(fn);
        c->pos = sp; c->line = sl; c->cur = st;
        c->func_count = saved_fcnt;
        c->err = c->lex_err;
        return NULL;
    }
    return fn;
}

/* CPU_FEAT_* bits of the instructions p0_emit_x64 will use for this (optimized) function.
 * Every scalar f32 op is VEX-encoded there, so it needs AVX. */
static unsigned p0_func_cpu_features(const P0Func *fn) {
    unsigned feats = 0;
    for (int i = 0; i < fn->inst_count; i++) {
        const P0Inst *in = &fn->insts[i];
        if (in->dead) continue;
        P0Op op = in->op;
        if (op == P0_ANDN || op == P0_CTZ64) feats |= CPU_FEAT_BMI1;
        else if (op == P0_CLZ64) feats |= CPU_FEAT_LZCNT;
        else if (op == P0_POPCNT64) feats |= CPU_FEAT_POPCNT;
        else if (op == P0_CRC32Q) feats |= CPU_FEAT_SSE42;
        else if (op == P0_VF32_FMADD || op == P0_VF64_FMADD) feats |= CPU_FEAT_AVX | CPU_FEAT_FMA;
        else if (op == P0_VAES_ENC || op == P0_VAES_ENCLAST || op == P0_VAES_DEC || op == P0_VAES_DECLAST ||
                 (op == P0_VCVT_UNARY && in->aux == 3)) feats |= CPU_FEAT_AVX | CPU_FEAT_AES;
        else if (op == P0_VPCLMUL) feats |= CPU_FEAT_AVX | CPU_FEAT_PCLMUL;
        else if (op == P0_VSHA256) feats |= CPU_FEAT_AVX | CPU_FEAT_SHA;
        else if (op == P0_VF32_SPLAT || op == P0_VF32_HSUM || op == P0_VF32_MOVEMASK ||
                 (op >= P0_VI64_LOAD_IDX && op <= P0_VI64_BLENDV) ||
                 (op >= P0_VI32_ALU && op <= P0_VCVT_UNARY) ||
                 op == P0_SIMD_COPY || op == P0_SIMD_CMPEQ_U8X32 || op == P0_SIMD_CMPEQ_MEM_U8X32) {
            feats |= CPU_FEAT_AVX | CPU_FEAT_AVX2;
        }
        else if ((op >= P0_F32_ADD && op <= P0_VU32_ROL_MASK) || op == P0_CBR_F32) feats |= CPU_FEAT_AVX;
    }
    return feats;
}

static void p0_reloc_cb(void *ctx, size_t text_off, int sym_idx, uint32_t rtype, int64_t addend) {
    add_reloc((UComp *)ctx, text_off, sym_idx, rtype, addend);
}

static void p0_line_cb(void *ctx, size_t text_off, int line, int file) {
    append_line_entry((UComp *)ctx, text_off, line, file);
}

static void p0_unwind_cb(void *ctx, size_t text_off, LatUnwindKind kind, int reg, int32_t value) {
    UComp *c = (UComp *)ctx;
    note_unwind(c, kind, reg, value);
    c->unwind_ops[c->unwind_op_count - 1].text_offset = text_off;
}

/* Append a Plane 1/2 kernel's code at the current text offset, with its unwind ops */
/* Windows commits stack memory one guard page at a time, so a frame larger than a page must
 * be allocated page by page, touching each, or the first access past the guard page faults.
 * This is __chkstk inlined (freestanding images have no CRT to provide it). It runs before
 * the parameters are spilled and only clobbers rax, which carries no Win64 argument.
 * Returns the offset of the frame-size immediate to patch. */
static size_t emit_win64_probed_frame_alloc(UComp *c) {
    emit_b(c, 0xB8);                                    /* mov eax, frame_size */
    size_t frame_patch = c->text_len;
    emit_u32(c, 0);
    static const uint8_t probe[] = {
        /* loop: */
        0x48, 0x3D, 0x00, 0x10, 0x00, 0x00,             /* cmp rax, 4096 */
        0x72, 0x13,                                     /* jb tail */
        0x48, 0x81, 0xEC, 0x00, 0x10, 0x00, 0x00,       /* sub rsp, 4096 */
        0x48, 0x85, 0x04, 0x24,                         /* test [rsp], rax  (touch the page) */
        0x48, 0x2D, 0x00, 0x10, 0x00, 0x00,             /* sub rax, 4096 */
        0xEB, 0xE5,                                     /* jmp loop */
        /* tail: */
        0x48, 0x29, 0xC4,                               /* sub rsp, rax */
        0x48, 0x85, 0x04, 0x24,                         /* test [rsp], rax */
    };
    for (size_t i = 0; i < sizeof(probe); i++) emit_b(c, probe[i]);
    return frame_patch;
}

/* Win64 prologue in the shape its unwind codes can describe: the callee-saved registers
 * are stored with movs before rbp is set, because the Windows unwinder reads pushes made
 * after the frame register relative to rsp, which the body moves. The layout matches the
 * SysV prologue (rbp = entry rsp - 8, saved registers just below rbp), so locals and stack
 * parameters keep their rbp offsets:
 *     push rbp; [sub rsp, S; mov [rsp + S-8], rbx; ...]; lea rbp, [rsp + S]; <probed alloc>
 * Returns the frame-size patch offset; *alloc_op receives the unwind op to patch with it. */
static size_t emit_win64_prologue(UComp *c, int *alloc_op) {
    int32_t saved_area = (c->fn_callee_saved * 8 + 15) & ~15;
    emit_b(c, 0x55);                                              /* push rbp */
    note_unwind(c, LAT_UNWIND_PUSH, GPR_RBP, 0);
    if (saved_area > 0) {
        emit_b(c, 0x48); emit_b(c, 0x83); emit_b(c, 0xEC); emit_b(c, (uint8_t)saved_area); /* sub rsp, S */
        note_unwind(c, LAT_UNWIND_ALLOC, GPR_RSP, saved_area);
        for (int i = 0; i < c->fn_callee_saved; i++) {
            int r = PINNED_LOCAL_REGS[i];
            int32_t off = saved_area - 8 * (i + 1);
            emit_rex(c, 1, r >> 3, 0, 0);                         /* mov [rsp + off], r */
            emit_b(c, 0x89); emit_b(c, (uint8_t)(0x44 | ((r & 7) << 3))); emit_b(c, 0x24);
            emit_b(c, (uint8_t)off);
            note_unwind(c, LAT_UNWIND_SAVE_REG, r, off);
        }
        emit_b(c, 0x48); emit_b(c, 0x8D); emit_b(c, 0x6C); emit_b(c, 0x24); /* lea rbp, [rsp + S] */
        emit_b(c, (uint8_t)saved_area);
    } else {
        emit_b(c, 0x48); emit_b(c, 0x89); emit_b(c, 0xE5);        /* mov rbp, rsp */
    }
    note_unwind(c, LAT_UNWIND_SET_FRAME, GPR_RBP, saved_area);
    size_t frame_patch = emit_win64_probed_frame_alloc(c);
    *alloc_op = note_unwind(c, LAT_UNWIND_ALLOC, GPR_RSP, 0);
    return frame_patch;
}

static void emit_embedded_blob_accessors(UComp *c, const char *name, const uint8_t *buf, size_t len, size_t align, bool nul_term) {
    if (strlen(name) + 14 >= 64) { u_err(c, "embedded shader/kernel name too long"); return; }
    size_t ro = add_rodata_bytes(c, buf, nul_term ? len + 1 : len, align);
    char sym_ptr[64], sym_len[64];
    snprintf(sym_ptr, sizeof(sym_ptr), "__lat_spv_ptr_%s", name);
    snprintf(sym_len, sizeof(sym_len), "__lat_spv_len_%s", name);
    while (c->text_len & 15) emit_b(c, 0x90);
    int fp = find_or_add_func(c, sym_ptr, false);
    size_t op_off = c->text_len;
    c->funcs[fp].is_extern = false; c->funcs[fp].offset = op_off;
    emit_b(c, 0x48); emit_b(c, 0x8D); emit_b(c, 0x05);
    add_reloc(c, c->text_len, -1, R_X86_64_PC32, (int64_t)ro - 4);
    emit_u32(c, 0);
    emit_ret_or_thunk(c);
    c->funcs[fp].size = c->text_len - op_off;

    while (c->text_len & 15) emit_b(c, 0x90);
    int fl = find_or_add_func(c, sym_len, false);
    size_t ol_off = c->text_len;
    c->funcs[fl].is_extern = false; c->funcs[fl].offset = ol_off;
    emit_mov_rax_imm64(c, (int64_t)len);
    emit_ret_or_thunk(c);
    c->funcs[fl].size = c->text_len - ol_off;
}

/* Native AVX2 / PTX / SPIR-V / WGSL / Metal / ARM64 Semiring Matrix Contraction emitter:
 *   contract name(C, A, B) : (sum|min|max, mul|add) [@ptx|@spirv|@wgsl|@metal|@arm64]
 * Emits a callable x86-64 AVX2 function (or GPU/ARM64 kernel):
 *   name(C: ptr, A: ptr, B: ptr, M: i64, N: i64, K: i64) -> i64
 * Computes C[i,j] = OPLUS_{k=0..K-1} (A[i,k] OTIMES B[k,j]) with 8-wide YMM inner loop + scalar tail. */
static void parse_contract(UComp *c) {
    char name[64], oplus[32], otimes[32];
    if (c->cur.kind != UTOK_IDENT) { u_err(c, "expected contract name"); return; }
    copy_str64(name, c->cur.text);
    next_tok(c);
    expect_tok(c, UTOK_LPAREN, "expected '('");
    for (int p = 0; p < 3; p++) {
        if (c->cur.kind != UTOK_IDENT) { u_err(c, "expected matrix parameter name"); return; }
        next_tok(c);
        if (p < 2) expect_tok(c, UTOK_COMMA, "expected ','");
    }
    expect_tok(c, UTOK_RPAREN, "expected ')'");
    expect_tok(c, UTOK_COLON, "expected ':'");
    expect_tok(c, UTOK_LPAREN, "expected '('");
    if (c->cur.kind != UTOK_IDENT) { u_err(c, "expected semiring add op (sum|min|max)"); return; }
    snprintf(oplus, sizeof(oplus), "%s", c->cur.text);
    next_tok(c);
    expect_tok(c, UTOK_COMMA, "expected ','");
    if (c->cur.kind != UTOK_IDENT) { u_err(c, "expected semiring mul op (mul|add)"); return; }
    snprintf(otimes, sizeof(otimes), "%s", c->cur.text);
    next_tok(c);
    expect_tok(c, UTOK_RPAREN, "expected ')'");

    /* Target: 0=x64, 1=ptx, 2=spirv, 3=wgsl, 4=metal, 5=arm64, 6=ptx_tc,
     *         7..11=ptx_tc_{fp16,bf16,fp8,fp4}/ptx_dp4a, 12=spirv_coop, 13=spirv_rt,
     *         14=avx512, 15=arm64_sve, 16=arm64_dotprod, 17=arm64_sme */
    int target = 0;
    if (c->cur.kind == UTOK_AT) {
        next_tok(c);
        if (accept_kw(c, "ptx")) target = 1;
        else if (accept_kw(c, "spirv")) target = 2;
        else if (accept_kw(c, "wgsl")) target = 3;
        else if (accept_kw(c, "metal")) target = 4;
        else if (accept_kw(c, "arm64")) target = 5;
        else if (accept_kw(c, "ptx_tc")) target = 6;
        else if (accept_kw(c, "ptx_tc_fp16")) target = 7;
        else if (accept_kw(c, "ptx_tc_bf16")) target = 8;
        else if (accept_kw(c, "ptx_tc_fp8")) target = 9;
        else if (accept_kw(c, "ptx_tc_fp4")) target = 10;
        else if (accept_kw(c, "ptx_dp4a")) target = 11;
        else if (accept_kw(c, "spirv_coop")) target = 12;
        else if (accept_kw(c, "spirv_rt")) target = 13;
        else if (accept_kw(c, "avx512")) target = 14;
        else if (accept_kw(c, "arm64_sve")) target = 15;
        else if (accept_kw(c, "arm64_dotprod")) target = 16;
        else if (accept_kw(c, "arm64_sme")) target = 17;
        else { u_err(c, "unknown contract target after '@'"); return; }
    }

    int add_op = (strcmp(oplus, "sum") == 0) ? 0 : (strcmp(oplus, "min") == 0) ? 1 : (strcmp(oplus, "max") == 0) ? 2 : -1;
    int mul_op = (strcmp(otimes, "mul") == 0) ? 0 : (strcmp(otimes, "add") == 0) ? 1 : -1;
    if (add_op < 0 || mul_op < 0) {
        u_err(c, "unsupported semiring (expected sum|min|max and mul|add)");
        return;
    }

    if ((target >= 2 && target <= 5) || target >= 9) {
        uint8_t *buf = NULL;
        size_t len = 0;
        bool ok = false;
        bool is_txt = (target == 3 || target == 4 || (target >= 9 && target <= 11));
        if (target == 2) ok = lat_emit_spirv_contract_mem(add_op, mul_op, &buf, &len);
        else if (target == 3) ok = lat_emit_wgsl_contract_mem(add_op, mul_op, &buf, &len);
        else if (target == 4) ok = lat_emit_metal_contract_mem(add_op, mul_op, &buf, &len);
        else if (target == 5) ok = lat_emit_arm64_contract_mem(add_op, mul_op, &buf, &len);
        else if (target >= 9 && target <= 11) ok = lat_emit_ptx_advanced_mem(name, target - 7, &buf, &len);
        else if (target == 12) ok = lat_emit_spirv_coop_contract_mem(&buf, &len);
        else if (target == 13) ok = lat_emit_spirv_rayquery_mem(&buf, &len);
        else if (target == 14) ok = lat_emit_avx512_contract_mem(&buf, &len);
        else if (target == 15) ok = lat_emit_arm64_sve_contract_mem(&buf, &len);
        else if (target == 16) ok = lat_emit_arm64_dotprod_contract_mem(&buf, &len);
        else if (target == 17) ok = lat_emit_arm64_sme_contract_mem(&buf, &len);
        if (!ok) { u_err(c, "failed to emit contract target"); return; }
        emit_embedded_blob_accessors(c, name, buf, len, is_txt ? 1 : 4, is_txt);
        free(buf);
        return;
    }

    if (target == 7 || target == 8) {
        if (add_op != 0 || mul_op != 0) {
            u_err(c, "@ptx_tc_fp16/@ptx_tc_bf16 Tensor Core lowering requires (sum, mul) semiring");
            return;
        }
        /* Real full-grid, bounds-checked FP16/BF16 Tensor Core GEMM:
         * mma.sync.aligned.m16n8k16.row.col.f32.{f16,bf16}.{f16,bf16}.f32
         * 1 warp (32 threads) per 16x8 tile, looping K in steps of 16. */
        const char *ty  = (target == 7) ? "f16"   : "bf16";
        const char *cvt = (target == 7) ? "cvt.rn.f16x2.f32" : "cvt.rn.bf16x2.f32";
        char ptx[8192];
        int plen = snprintf(ptx, sizeof(ptx),
            ".version 8.0\n.target sm_80\n.address_size 64\n"
            ".visible .entry %s(.param .u64 pC, .param .u64 pA, .param .u64 pB, .param .u64 pM, .param .u64 pN, .param .u64 pK) {\n"
            "  .reg .u32 %%lane, %%gid, %%t4, %%bx, %%by, %%r0, %%r1, %%c0, %%c1, %%k0, %%k1, %%t;\n"
            "  .reg .b32 %%a0, %%a1, %%a2, %%a3, %%b0, %%b1;\n"
            "  .reg .u64 %%C, %%A, %%B, %%M, %%N, %%K, %%rr, %%cc, %%kk, %%off, %%ptr;\n"
            "  .reg .f32 %%d0, %%d1, %%d2, %%d3, %%f0, %%f1;\n"
            "  .reg .pred %%p0, %%p1, %%p2;\n"
            "  ld.param.u64 %%C, [pC]; ld.param.u64 %%A, [pA]; ld.param.u64 %%B, [pB];\n"
            "  ld.param.u64 %%M, [pM]; ld.param.u64 %%N, [pN]; ld.param.u64 %%K, [pK];\n"
            "  mov.u32 %%lane, %%tid.x; shr.u32 %%gid, %%lane, 2; and.b32 %%t4, %%lane, 3;\n"
            "  mov.u32 %%bx, %%ctaid.x; mov.u32 %%by, %%ctaid.y;\n"
            "  mad.lo.u32 %%r0, %%by, 16, %%gid; add.u32 %%r1, %%r0, 8;\n"
            "  shl.b32 %%c0, %%bx, 3; add.u32 %%c1, %%c0, %%gid;\n"
            "  mov.f32 %%d0, 0f00000000; mov.f32 %%d1, 0f00000000; mov.f32 %%d2, 0f00000000; mov.f32 %%d3, 0f00000000;\n"
            "  mov.u32 %%t, 0;\n"
            "L_K:\n"
            "  cvt.u64.u32 %%kk, %%t; setp.ge.u64 %%p0, %%kk, %%K; @%%p0 bra L_STORE;\n"
            "  mad.lo.u32 %%k0, %%t4, 2, %%t; add.u32 %%k1, %%k0, 8;\n"
            /* a0 = pack(A[r0,k0+1], A[r0,k0]) */
            "  cvt.u64.u32 %%rr, %%r0; cvt.u64.u32 %%kk, %%k0; setp.lt.u64 %%p0, %%rr, %%M; setp.lt.u64 %%p1, %%kk, %%K; and.pred %%p2, %%p0, %%p1;\n"
            "  mov.f32 %%f0, 0f00000000; @!%%p2 bra L_A0L; mul.lo.u64 %%off, %%rr, %%K; add.u64 %%off, %%off, %%kk; shl.b64 %%off, %%off, 2; add.u64 %%ptr, %%A, %%off; ld.global.f32 %%f0, [%%ptr];\n"
            "L_A0L: add.u64 %%kk, %%kk, 1; setp.lt.u64 %%p1, %%kk, %%K; and.pred %%p2, %%p0, %%p1;\n"
            "  mov.f32 %%f1, 0f00000000; @!%%p2 bra L_A0H; mul.lo.u64 %%off, %%rr, %%K; add.u64 %%off, %%off, %%kk; shl.b64 %%off, %%off, 2; add.u64 %%ptr, %%A, %%off; ld.global.f32 %%f1, [%%ptr];\n"
            "L_A0H: %s %%a0, %%f1, %%f0;\n"
            /* a1 = pack(A[r1,k0+1], A[r1,k0]) */
            "  cvt.u64.u32 %%rr, %%r1; cvt.u64.u32 %%kk, %%k0; setp.lt.u64 %%p0, %%rr, %%M; setp.lt.u64 %%p1, %%kk, %%K; and.pred %%p2, %%p0, %%p1;\n"
            "  mov.f32 %%f0, 0f00000000; @!%%p2 bra L_A1L; mul.lo.u64 %%off, %%rr, %%K; add.u64 %%off, %%off, %%kk; shl.b64 %%off, %%off, 2; add.u64 %%ptr, %%A, %%off; ld.global.f32 %%f0, [%%ptr];\n"
            "L_A1L: add.u64 %%kk, %%kk, 1; setp.lt.u64 %%p1, %%kk, %%K; and.pred %%p2, %%p0, %%p1;\n"
            "  mov.f32 %%f1, 0f00000000; @!%%p2 bra L_A1H; mul.lo.u64 %%off, %%rr, %%K; add.u64 %%off, %%off, %%kk; shl.b64 %%off, %%off, 2; add.u64 %%ptr, %%A, %%off; ld.global.f32 %%f1, [%%ptr];\n"
            "L_A1H: %s %%a1, %%f1, %%f0;\n"
            /* a2 = pack(A[r0,k1+1], A[r0,k1]) */
            "  cvt.u64.u32 %%rr, %%r0; cvt.u64.u32 %%kk, %%k1; setp.lt.u64 %%p0, %%rr, %%M; setp.lt.u64 %%p1, %%kk, %%K; and.pred %%p2, %%p0, %%p1;\n"
            "  mov.f32 %%f0, 0f00000000; @!%%p2 bra L_A2L; mul.lo.u64 %%off, %%rr, %%K; add.u64 %%off, %%off, %%kk; shl.b64 %%off, %%off, 2; add.u64 %%ptr, %%A, %%off; ld.global.f32 %%f0, [%%ptr];\n"
            "L_A2L: add.u64 %%kk, %%kk, 1; setp.lt.u64 %%p1, %%kk, %%K; and.pred %%p2, %%p0, %%p1;\n"
            "  mov.f32 %%f1, 0f00000000; @!%%p2 bra L_A2H; mul.lo.u64 %%off, %%rr, %%K; add.u64 %%off, %%off, %%kk; shl.b64 %%off, %%off, 2; add.u64 %%ptr, %%A, %%off; ld.global.f32 %%f1, [%%ptr];\n"
            "L_A2H: %s %%a2, %%f1, %%f0;\n"
            /* a3 = pack(A[r1,k1+1], A[r1,k1]) */
            "  cvt.u64.u32 %%rr, %%r1; cvt.u64.u32 %%kk, %%k1; setp.lt.u64 %%p0, %%rr, %%M; setp.lt.u64 %%p1, %%kk, %%K; and.pred %%p2, %%p0, %%p1;\n"
            "  mov.f32 %%f0, 0f00000000; @!%%p2 bra L_A3L; mul.lo.u64 %%off, %%rr, %%K; add.u64 %%off, %%off, %%kk; shl.b64 %%off, %%off, 2; add.u64 %%ptr, %%A, %%off; ld.global.f32 %%f0, [%%ptr];\n"
            "L_A3L: add.u64 %%kk, %%kk, 1; setp.lt.u64 %%p1, %%kk, %%K; and.pred %%p2, %%p0, %%p1;\n"
            "  mov.f32 %%f1, 0f00000000; @!%%p2 bra L_A3H; mul.lo.u64 %%off, %%rr, %%K; add.u64 %%off, %%off, %%kk; shl.b64 %%off, %%off, 2; add.u64 %%ptr, %%A, %%off; ld.global.f32 %%f1, [%%ptr];\n"
            "L_A3H: %s %%a3, %%f1, %%f0;\n"
            /* b0 = pack(B[k0+1,c1], B[k0,c1]), b1 = pack(B[k1+1,c1], B[k1,c1]) */
            "  cvt.u64.u32 %%cc, %%c1; cvt.u64.u32 %%kk, %%k0; setp.lt.u64 %%p0, %%kk, %%K; setp.lt.u64 %%p1, %%cc, %%N; and.pred %%p2, %%p0, %%p1;\n"
            "  mov.f32 %%f0, 0f00000000; @!%%p2 bra L_B0L; mul.lo.u64 %%off, %%kk, %%N; add.u64 %%off, %%off, %%cc; shl.b64 %%off, %%off, 2; add.u64 %%ptr, %%B, %%off; ld.global.f32 %%f0, [%%ptr];\n"
            "L_B0L: add.u64 %%kk, %%kk, 1; setp.lt.u64 %%p0, %%kk, %%K; and.pred %%p2, %%p0, %%p1;\n"
            "  mov.f32 %%f1, 0f00000000; @!%%p2 bra L_B0H; mul.lo.u64 %%off, %%kk, %%N; add.u64 %%off, %%off, %%cc; shl.b64 %%off, %%off, 2; add.u64 %%ptr, %%B, %%off; ld.global.f32 %%f1, [%%ptr];\n"
            "L_B0H: %s %%b0, %%f1, %%f0;\n"
            "  cvt.u64.u32 %%kk, %%k1; setp.lt.u64 %%p0, %%kk, %%K; and.pred %%p2, %%p0, %%p1;\n"
            "  mov.f32 %%f0, 0f00000000; @!%%p2 bra L_B1L; mul.lo.u64 %%off, %%kk, %%N; add.u64 %%off, %%off, %%cc; shl.b64 %%off, %%off, 2; add.u64 %%ptr, %%B, %%off; ld.global.f32 %%f0, [%%ptr];\n"
            "L_B1L: add.u64 %%kk, %%kk, 1; setp.lt.u64 %%p0, %%kk, %%K; and.pred %%p2, %%p0, %%p1;\n"
            "  mov.f32 %%f1, 0f00000000; @!%%p2 bra L_B1H; mul.lo.u64 %%off, %%kk, %%N; add.u64 %%off, %%off, %%cc; shl.b64 %%off, %%off, 2; add.u64 %%ptr, %%B, %%off; ld.global.f32 %%f1, [%%ptr];\n"
            "L_B1H: %s %%b1, %%f1, %%f0;\n"
            "  mma.sync.aligned.m16n8k16.row.col.f32.%s.%s.f32 {%%d0, %%d1, %%d2, %%d3}, {%%a0, %%a1, %%a2, %%a3}, {%%b0, %%b1}, {%%d0, %%d1, %%d2, %%d3};\n"
            "  add.u32 %%t, %%t, 16; bra L_K;\n"
            "L_STORE:\n"
            "  mad.lo.u32 %%c1, %%t4, 2, %%c0;\n"
            "  cvt.u64.u32 %%rr, %%r0; cvt.u64.u32 %%cc, %%c1; setp.lt.u64 %%p0, %%rr, %%M; setp.lt.u64 %%p1, %%cc, %%N; and.pred %%p2, %%p0, %%p1;\n"
            "  @!%%p2 bra L_S1; mul.lo.u64 %%off, %%rr, %%N; add.u64 %%off, %%off, %%cc; shl.b64 %%off, %%off, 2; add.u64 %%ptr, %%C, %%off; st.global.f32 [%%ptr], %%d0;\n"
            "L_S1: add.u64 %%cc, %%cc, 1; setp.lt.u64 %%p1, %%cc, %%N; and.pred %%p2, %%p0, %%p1;\n"
            "  @!%%p2 bra L_S2; mul.lo.u64 %%off, %%rr, %%N; add.u64 %%off, %%off, %%cc; shl.b64 %%off, %%off, 2; add.u64 %%ptr, %%C, %%off; st.global.f32 [%%ptr], %%d1;\n"
            "L_S2: cvt.u64.u32 %%rr, %%r1; cvt.u64.u32 %%cc, %%c1; setp.lt.u64 %%p0, %%rr, %%M; setp.lt.u64 %%p1, %%cc, %%N; and.pred %%p2, %%p0, %%p1;\n"
            "  @!%%p2 bra L_S3; mul.lo.u64 %%off, %%rr, %%N; add.u64 %%off, %%off, %%cc; shl.b64 %%off, %%off, 2; add.u64 %%ptr, %%C, %%off; st.global.f32 [%%ptr], %%d2;\n"
            "L_S3: add.u64 %%cc, %%cc, 1; setp.lt.u64 %%p1, %%cc, %%N; and.pred %%p2, %%p0, %%p1;\n"
            "  @!%%p2 bra L_RET; mul.lo.u64 %%off, %%rr, %%N; add.u64 %%off, %%off, %%cc; shl.b64 %%off, %%off, 2; add.u64 %%ptr, %%C, %%off; st.global.f32 [%%ptr], %%d3;\n"
            "L_RET: ret;\n}\n", name, cvt, cvt, cvt, cvt, cvt, cvt, ty, ty);
        size_t ptx_ro = add_rodata_str(c, ptx, (size_t)plen);
        size_t ent_ro = add_rodata_str(c, name, strlen(name));
        while (c->text_len & 15) emit_b(c, 0x90);
        int fidx = find_or_add_func(c, name, false);
        size_t fstart = c->text_len;
        c->funcs[fidx].is_extern = false; c->funcs[fidx].offset = fstart;
        int fn_raw = find_or_add_func(c, "__lat_gpu_launch_packed", true);
        emit_b(c, 0x48); emit_b(c, 0x83); emit_b(c, 0xEC); emit_b(c, 120);
        emit_b(c, 0x49); emit_b(c, 0x8D); emit_b(c, 0x40); emit_b(c, 7);
        emit_b(c, 0x48); emit_b(c, 0xC1); emit_b(c, 0xE8); emit_b(c, 3);
        emit_b(c, 0x48); emit_b(c, 0x89); emit_b(c, 0x04); emit_b(c, 0x24);
        emit_b(c, 0x48); emit_b(c, 0x8D); emit_b(c, 0x41); emit_b(c, 15);
        emit_b(c, 0x48); emit_b(c, 0xC1); emit_b(c, 0xE8); emit_b(c, 4);
        emit_b(c, 0x48); emit_b(c, 0x89); emit_b(c, 0x44); emit_b(c, 0x24); emit_b(c, 8);
        emit_b(c, 0x48); emit_b(c, 0xC7); emit_b(c, 0x44); emit_b(c, 0x24); emit_b(c, 16); emit_u32(c, 1);
        emit_b(c, 0x48); emit_b(c, 0xC7); emit_b(c, 0x44); emit_b(c, 0x24); emit_b(c, 24); emit_u32(c, 32);
        emit_b(c, 0x48); emit_b(c, 0xC7); emit_b(c, 0x44); emit_b(c, 0x24); emit_b(c, 32); emit_u32(c, 1);
        emit_b(c, 0x48); emit_b(c, 0xC7); emit_b(c, 0x44); emit_b(c, 0x24); emit_b(c, 40); emit_u32(c, 1);
        emit_b(c, 0x48); emit_b(c, 0xC7); emit_b(c, 0x44); emit_b(c, 0x24); emit_b(c, 48); emit_u32(c, 0);
        emit_b(c, 0x48); emit_b(c, 0x89); emit_b(c, 0x7C); emit_b(c, 0x24); emit_b(c, 56);
        emit_b(c, 0x48); emit_b(c, 0x89); emit_b(c, 0x74); emit_b(c, 0x24); emit_b(c, 64);
        emit_b(c, 0x48); emit_b(c, 0x89); emit_b(c, 0x54); emit_b(c, 0x24); emit_b(c, 72);
        emit_b(c, 0x48); emit_b(c, 0x89); emit_b(c, 0x4C); emit_b(c, 0x24); emit_b(c, 80);
        emit_b(c, 0x4C); emit_b(c, 0x89); emit_b(c, 0x44); emit_b(c, 0x24); emit_b(c, 88);
        emit_b(c, 0x4C); emit_b(c, 0x89); emit_b(c, 0x4C); emit_b(c, 0x24); emit_b(c, 96);
        emit_b(c, 0x48); emit_b(c, 0x89); emit_b(c, 0xE2);
        emit_b(c, 0xB9); emit_u32(c, 6);
        emit_b(c, 0x48); emit_b(c, 0x8D); emit_b(c, 0x35);
        add_reloc(c, c->text_len, -1, R_X86_64_PC32, (int64_t)ent_ro - 4);
        emit_u32(c, 0);
        emit_b(c, 0x48); emit_b(c, 0x8D); emit_b(c, 0x3D);
        add_reloc(c, c->text_len, -1, R_X86_64_PC32, (int64_t)ptx_ro - 4);
        emit_u32(c, 0);
        emit_b(c, 0xE8);
        add_reloc(c, c->text_len, fn_raw, R_X86_64_PLT32, -4);
        emit_u32(c, 0);
        emit_b(c, 0x48); emit_b(c, 0x83); emit_b(c, 0xC4); emit_b(c, 120);
        emit_b(c, 0x31); emit_b(c, 0xC0);
        emit_ret_or_thunk(c);
        c->funcs[fidx].size = c->text_len - fstart;
        c->has_gpu_contracts = true;
        return;
    }

    if (target == 6) {
        if (add_op != 0 || mul_op != 0) {
            u_err(c, "@ptx_tc Tensor Core lowering requires (sum, mul) semiring");
            return;
        }
        /* Hardware RTX Tensor Core (sm_80 TF32): mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32
         * 1 warp (32 threads) computes a 16x8 output tile of C = A * B. */
        char ptx[6144];
        int plen = snprintf(ptx, sizeof(ptx),
            ".version 8.0\n.target sm_80\n.address_size 64\n"
            ".visible .entry %s(.param .u64 pC, .param .u64 pA, .param .u64 pB, .param .u64 pM, .param .u64 pN, .param .u64 pK) {\n"
            "  .reg .u32 %%lane, %%gid, %%t4, %%bx, %%by, %%r0, %%r1, %%c0, %%c1, %%k0, %%k1, %%t;\n"
            "  .reg .b32 %%a0, %%a1, %%a2, %%a3, %%b0, %%b1;\n"
            "  .reg .u64 %%C, %%A, %%B, %%M, %%N, %%K, %%rr, %%cc, %%kk, %%off, %%ptr;\n"
            "  .reg .f32 %%d0, %%d1, %%d2, %%d3, %%fv;\n"
            "  .reg .pred %%p0, %%p1, %%p2;\n"
            "  ld.param.u64 %%C, [pC]; ld.param.u64 %%A, [pA]; ld.param.u64 %%B, [pB];\n"
            "  ld.param.u64 %%M, [pM]; ld.param.u64 %%N, [pN]; ld.param.u64 %%K, [pK];\n"
            "  mov.u32 %%lane, %%tid.x; shr.u32 %%gid, %%lane, 2; and.b32 %%t4, %%lane, 3;\n"
            "  mov.u32 %%bx, %%ctaid.x; mov.u32 %%by, %%ctaid.y;\n"
            "  mad.lo.u32 %%r0, %%by, 16, %%gid; add.u32 %%r1, %%r0, 8;\n"
            "  shl.b32 %%c0, %%bx, 3; add.u32 %%c1, %%c0, %%gid;\n"
            "  mov.f32 %%d0, 0f00000000; mov.f32 %%d1, 0f00000000; mov.f32 %%d2, 0f00000000; mov.f32 %%d3, 0f00000000;\n"
            "  mov.u32 %%t, 0;\n"
            "L_K:\n"
            "  cvt.u64.u32 %%kk, %%t; setp.ge.u64 %%p0, %%kk, %%K; @%%p0 bra L_STORE;\n"
            "  add.u32 %%k0, %%t, %%t4; add.u32 %%k1, %%k0, 4;\n"
            /* Load a0 = A[r0, k0] */
            "  cvt.u64.u32 %%rr, %%r0; cvt.u64.u32 %%kk, %%k0;\n"
            "  setp.lt.u64 %%p0, %%rr, %%M; setp.lt.u64 %%p1, %%kk, %%K; and.pred %%p2, %%p0, %%p1;\n"
            "  mov.f32 %%fv, 0f00000000; @!%%p2 bra L_A0; mul.lo.u64 %%off, %%rr, %%K; add.u64 %%off, %%off, %%kk; shl.b64 %%off, %%off, 2; add.u64 %%ptr, %%A, %%off; ld.global.f32 %%fv, [%%ptr];\n"
            "L_A0: cvt.rna.tf32.f32 %%a0, %%fv;\n"
            /* Load a1 = A[r1, k0] */
            "  cvt.u64.u32 %%rr, %%r1; setp.lt.u64 %%p0, %%rr, %%M; and.pred %%p2, %%p0, %%p1;\n"
            "  mov.f32 %%fv, 0f00000000; @!%%p2 bra L_A1; mul.lo.u64 %%off, %%rr, %%K; add.u64 %%off, %%off, %%kk; shl.b64 %%off, %%off, 2; add.u64 %%ptr, %%A, %%off; ld.global.f32 %%fv, [%%ptr];\n"
            "L_A1: cvt.rna.tf32.f32 %%a1, %%fv;\n"
            /* Load a2 = A[r0, k1] */
            "  cvt.u64.u32 %%rr, %%r0; cvt.u64.u32 %%kk, %%k1;\n"
            "  setp.lt.u64 %%p0, %%rr, %%M; setp.lt.u64 %%p1, %%kk, %%K; and.pred %%p2, %%p0, %%p1;\n"
            "  mov.f32 %%fv, 0f00000000; @!%%p2 bra L_A2; mul.lo.u64 %%off, %%rr, %%K; add.u64 %%off, %%off, %%kk; shl.b64 %%off, %%off, 2; add.u64 %%ptr, %%A, %%off; ld.global.f32 %%fv, [%%ptr];\n"
            "L_A2: cvt.rna.tf32.f32 %%a2, %%fv;\n"
            /* Load a3 = A[r1, k1] */
            "  cvt.u64.u32 %%rr, %%r1; setp.lt.u64 %%p0, %%rr, %%M; and.pred %%p2, %%p0, %%p1;\n"
            "  mov.f32 %%fv, 0f00000000; @!%%p2 bra L_A3; mul.lo.u64 %%off, %%rr, %%K; add.u64 %%off, %%off, %%kk; shl.b64 %%off, %%off, 2; add.u64 %%ptr, %%A, %%off; ld.global.f32 %%fv, [%%ptr];\n"
            "L_A3: cvt.rna.tf32.f32 %%a3, %%fv;\n"
            /* Load b0 = B[k0, c1] and b1 = B[k1, c1] */
            "  cvt.u64.u32 %%cc, %%c1; cvt.u64.u32 %%kk, %%k0;\n"
            "  setp.lt.u64 %%p0, %%kk, %%K; setp.lt.u64 %%p1, %%cc, %%N; and.pred %%p2, %%p0, %%p1;\n"
            "  mov.f32 %%fv, 0f00000000; @!%%p2 bra L_B0; mul.lo.u64 %%off, %%kk, %%N; add.u64 %%off, %%off, %%cc; shl.b64 %%off, %%off, 2; add.u64 %%ptr, %%B, %%off; ld.global.f32 %%fv, [%%ptr];\n"
            "L_B0: cvt.rna.tf32.f32 %%b0, %%fv;\n"
            "  cvt.u64.u32 %%kk, %%k1; setp.lt.u64 %%p0, %%kk, %%K; and.pred %%p2, %%p0, %%p1;\n"
            "  mov.f32 %%fv, 0f00000000; @!%%p2 bra L_B1; mul.lo.u64 %%off, %%kk, %%N; add.u64 %%off, %%off, %%cc; shl.b64 %%off, %%off, 2; add.u64 %%ptr, %%B, %%off; ld.global.f32 %%fv, [%%ptr];\n"
            "L_B1: cvt.rna.tf32.f32 %%b1, %%fv;\n"
            /* Hardware Tensor Core MMA! */
            "  mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%%d0, %%d1, %%d2, %%d3}, {%%a0, %%a1, %%a2, %%a3}, {%%b0, %%b1}, {%%d0, %%d1, %%d2, %%d3};\n"
            "  add.u32 %%t, %%t, 8; bra L_K;\n"
            "L_STORE:\n"
            "  mad.lo.u32 %%c1, %%t4, 2, %%c0;\n"
            /* d0 -> C[r0, c1], d1 -> C[r0, c1+1], d2 -> C[r1, c1], d3 -> C[r1, c1+1] */
            "  cvt.u64.u32 %%rr, %%r0; cvt.u64.u32 %%cc, %%c1;\n"
            "  setp.lt.u64 %%p0, %%rr, %%M; setp.lt.u64 %%p1, %%cc, %%N; and.pred %%p2, %%p0, %%p1;\n"
            "  @!%%p2 bra L_S1; mul.lo.u64 %%off, %%rr, %%N; add.u64 %%off, %%off, %%cc; shl.b64 %%off, %%off, 2; add.u64 %%ptr, %%C, %%off; st.global.f32 [%%ptr], %%d0;\n"
            "L_S1: add.u64 %%cc, %%cc, 1; setp.lt.u64 %%p1, %%cc, %%N; and.pred %%p2, %%p0, %%p1;\n"
            "  @!%%p2 bra L_S2; mul.lo.u64 %%off, %%rr, %%N; add.u64 %%off, %%off, %%cc; shl.b64 %%off, %%off, 2; add.u64 %%ptr, %%C, %%off; st.global.f32 [%%ptr], %%d1;\n"
            "L_S2: cvt.u64.u32 %%rr, %%r1; cvt.u64.u32 %%cc, %%c1;\n"
            "  setp.lt.u64 %%p0, %%rr, %%M; setp.lt.u64 %%p1, %%cc, %%N; and.pred %%p2, %%p0, %%p1;\n"
            "  @!%%p2 bra L_S3; mul.lo.u64 %%off, %%rr, %%N; add.u64 %%off, %%off, %%cc; shl.b64 %%off, %%off, 2; add.u64 %%ptr, %%C, %%off; st.global.f32 [%%ptr], %%d2;\n"
            "L_S3: add.u64 %%cc, %%cc, 1; setp.lt.u64 %%p1, %%cc, %%N; and.pred %%p2, %%p0, %%p1;\n"
            "  @!%%p2 bra L_RET; mul.lo.u64 %%off, %%rr, %%N; add.u64 %%off, %%off, %%cc; shl.b64 %%off, %%off, 2; add.u64 %%ptr, %%C, %%off; st.global.f32 [%%ptr], %%d3;\n"
            "L_RET: ret;\n}\n", name);
        size_t ptx_ro = add_rodata_str(c, ptx, (size_t)plen);
        size_t ent_ro = add_rodata_str(c, name, strlen(name));

        while (c->text_len & 15) emit_b(c, 0x90);
        int fidx = find_or_add_func(c, name, false);
        size_t fstart = c->text_len;
        c->funcs[fidx].is_extern = false;
        c->funcs[fidx].offset = fstart;
        int fn_raw = find_or_add_func(c, "__lat_gpu_launch_packed", true);

        emit_b(c, 0x48); emit_b(c, 0x83); emit_b(c, 0xEC); emit_b(c, 120);
        /* gx = (N + 7) >> 3 -> [rsp+0] */
        emit_b(c, 0x49); emit_b(c, 0x8D); emit_b(c, 0x40); emit_b(c, 7);
        emit_b(c, 0x48); emit_b(c, 0xC1); emit_b(c, 0xE8); emit_b(c, 3);
        emit_b(c, 0x48); emit_b(c, 0x89); emit_b(c, 0x04); emit_b(c, 0x24);
        /* gy = (M + 15) >> 4 -> [rsp+8] */
        emit_b(c, 0x48); emit_b(c, 0x8D); emit_b(c, 0x41); emit_b(c, 15);
        emit_b(c, 0x48); emit_b(c, 0xC1); emit_b(c, 0xE8); emit_b(c, 4);
        emit_b(c, 0x48); emit_b(c, 0x89); emit_b(c, 0x44); emit_b(c, 0x24); emit_b(c, 8);
        /* gz=1, bx=32, by=1, bz=1, smem=0 */
        emit_b(c, 0x48); emit_b(c, 0xC7); emit_b(c, 0x44); emit_b(c, 0x24); emit_b(c, 16); emit_u32(c, 1);
        emit_b(c, 0x48); emit_b(c, 0xC7); emit_b(c, 0x44); emit_b(c, 0x24); emit_b(c, 24); emit_u32(c, 32);
        emit_b(c, 0x48); emit_b(c, 0xC7); emit_b(c, 0x44); emit_b(c, 0x24); emit_b(c, 32); emit_u32(c, 1);
        emit_b(c, 0x48); emit_b(c, 0xC7); emit_b(c, 0x44); emit_b(c, 0x24); emit_b(c, 40); emit_u32(c, 1);
        emit_b(c, 0x48); emit_b(c, 0xC7); emit_b(c, 0x44); emit_b(c, 0x24); emit_b(c, 48); emit_u32(c, 0);
        emit_b(c, 0x48); emit_b(c, 0x89); emit_b(c, 0x7C); emit_b(c, 0x24); emit_b(c, 56);
        emit_b(c, 0x48); emit_b(c, 0x89); emit_b(c, 0x74); emit_b(c, 0x24); emit_b(c, 64);
        emit_b(c, 0x48); emit_b(c, 0x89); emit_b(c, 0x54); emit_b(c, 0x24); emit_b(c, 72);
        emit_b(c, 0x48); emit_b(c, 0x89); emit_b(c, 0x4C); emit_b(c, 0x24); emit_b(c, 80);
        emit_b(c, 0x4C); emit_b(c, 0x89); emit_b(c, 0x44); emit_b(c, 0x24); emit_b(c, 88);
        emit_b(c, 0x4C); emit_b(c, 0x89); emit_b(c, 0x4C); emit_b(c, 0x24); emit_b(c, 96);
        emit_b(c, 0x48); emit_b(c, 0x89); emit_b(c, 0xE2);
        emit_b(c, 0xB9); emit_u32(c, 6);
        emit_b(c, 0x48); emit_b(c, 0x8D); emit_b(c, 0x35);
        add_reloc(c, c->text_len, -1, R_X86_64_PC32, (int64_t)ent_ro - 4);
        emit_u32(c, 0);
        emit_b(c, 0x48); emit_b(c, 0x8D); emit_b(c, 0x3D);
        add_reloc(c, c->text_len, -1, R_X86_64_PC32, (int64_t)ptx_ro - 4);
        emit_u32(c, 0);
        emit_b(c, 0xE8);
        add_reloc(c, c->text_len, fn_raw, R_X86_64_PLT32, -4);
        emit_u32(c, 0);
        emit_b(c, 0x48); emit_b(c, 0x83); emit_b(c, 0xC4); emit_b(c, 120);
        emit_b(c, 0x31); emit_b(c, 0xC0);
        emit_ret_or_thunk(c);
        c->funcs[fidx].size = c->text_len - fstart;
        c->has_gpu_contracts = true;
        return;
    }

    if (target == 1) {
        /* Emit 16x16 shared-memory-tiled NVIDIA PTX 8.0 semiring contraction kernel! */
        const char *zero_lit = (add_op == 0) ? "0f00000000" :
                               (add_op == 1) ? "0f7F800000" : "0fFF800000";
        const char *combine_ptx =
            (add_op == 0 && mul_op == 0) ? "fma.rn.f32 %facc, %fa, %fb, %facc;" :
            (add_op == 1 && mul_op == 1) ? "add.f32 %ft, %fa, %fb; min.f32 %facc, %facc, %ft;" :
            (add_op == 2 && mul_op == 1) ? "add.f32 %ft, %fa, %fb; max.f32 %facc, %facc, %ft;" :
            (add_op == 2 && mul_op == 0) ? "mul.f32 %ft, %fa, %fb; max.f32 %facc, %facc, %ft;" :
            (add_op == 1 && mul_op == 0) ? "mul.f32 %ft, %fa, %fb; min.f32 %facc, %facc, %ft;" :
                                           "add.f32 %ft, %fa, %fb; add.f32 %facc, %facc, %ft;";
        char ptx[4096];
        int plen = snprintf(ptx, sizeof(ptx),
            ".version 8.0\n.target sm_80\n.address_size 64\n"
            ".visible .entry %s(\n"
            "  .param .u64 pC, .param .u64 pA, .param .u64 pB,\n"
            "  .param .u64 pM, .param .u64 pN, .param .u64 pK\n"
            ") {\n"
            "  .shared .align 16 .f32 shA[256];\n"
            "  .shared .align 16 .f32 shB[256];\n"
            "  .reg .u32 %%tx, %%ty, %%bx, %%by, %%r, %%c, %%t, %%kk, %%idx, %%sidx;\n"
            "  .reg .u64 %%C, %%A, %%B, %%M, %%N, %%K, %%off, %%ptr, %%row, %%col, %%tk;\n"
            "  .reg .f32 %%facc, %%fa, %%fb, %%ft;\n"
            "  .reg .pred %%p0, %%p1, %%p2;\n"
            "  ld.param.u64 %%C, [pC]; ld.param.u64 %%A, [pA]; ld.param.u64 %%B, [pB];\n"
            "  ld.param.u64 %%M, [pM]; ld.param.u64 %%N, [pN]; ld.param.u64 %%K, [pK];\n"
            "  mov.u32 %%tx, %%tid.x; mov.u32 %%ty, %%tid.y;\n"
            "  mov.u32 %%bx, %%ctaid.x; mov.u32 %%by, %%ctaid.y;\n"
            "  mad.lo.u32 %%r, %%by, 16, %%ty;\n"
            "  mad.lo.u32 %%c, %%bx, 16, %%tx;\n"
            "  cvt.u64.u32 %%row, %%r; cvt.u64.u32 %%col, %%c;\n"
            "  mov.f32 %%facc, %s;\n"
            "  mov.u32 %%t, 0;\n"
            "L_TILE:\n"
            "  cvt.u64.u32 %%tk, %%t;\n"
            "  setp.ge.u64 %%p0, %%tk, %%K;\n"
            "  @%%p0 bra L_DONE;\n"
            "  xor.b32 %%idx, %%tx, %%ty;\n"
            "  mad.lo.u32 %%sidx, %%ty, 16, %%idx;\n"
            "  shl.b32 %%sidx, %%sidx, 2;\n"
            "  add.u32 %%idx, %%t, %%tx; cvt.u64.u32 %%tk, %%idx;\n"
            "  setp.lt.u64 %%p0, %%row, %%M; setp.lt.u64 %%p1, %%tk, %%K; and.pred %%p2, %%p0, %%p1;\n"
            "  mov.f32 %%fa, %s;\n"
            "  @!%%p2 bra L_SA;\n"
            "  mul.lo.u64 %%off, %%row, %%K; add.u64 %%off, %%off, %%tk; shl.b64 %%off, %%off, 2;\n"
            "  add.u64 %%ptr, %%A, %%off; ld.global.f32 %%fa, [%%ptr];\n"
            "L_SA:\n"
            "  mov.u64 %%ptr, shA; cvt.u64.u32 %%off, %%sidx; add.u64 %%ptr, %%ptr, %%off;\n"
            "  st.shared.f32 [%%ptr], %%fa;\n"
            "  add.u32 %%idx, %%t, %%ty; cvt.u64.u32 %%tk, %%idx;\n"
            "  setp.lt.u64 %%p0, %%tk, %%K; setp.lt.u64 %%p1, %%col, %%N; and.pred %%p2, %%p0, %%p1;\n"
            "  mov.f32 %%fb, %s;\n"
            "  @!%%p2 bra L_SB;\n"
            "  mul.lo.u64 %%off, %%tk, %%N; add.u64 %%off, %%off, %%col; shl.b64 %%off, %%off, 2;\n"
            "  add.u64 %%ptr, %%B, %%off; ld.global.f32 %%fb, [%%ptr];\n"
            "L_SB:\n"
            "  mov.u64 %%ptr, shB; cvt.u64.u32 %%off, %%sidx; add.u64 %%ptr, %%ptr, %%off;\n"
            "  st.shared.f32 [%%ptr], %%fb;\n"
            "  bar.sync 0;\n"
            "  mov.u32 %%kk, 0;\n"
            "L_KK:\n"
            "  add.u32 %%idx, %%t, %%kk; cvt.u64.u32 %%tk, %%idx;\n"
            "  setp.ge.u64 %%p0, %%tk, %%K;\n"
            "  @%%p0 bra L_KK_END;\n"
            "  xor.b32 %%idx, %%kk, %%ty; mad.lo.u32 %%idx, %%ty, 16, %%idx; shl.b32 %%idx, %%idx, 2;\n"
            "  mov.u64 %%ptr, shA; cvt.u64.u32 %%off, %%idx; add.u64 %%ptr, %%ptr, %%off; ld.shared.f32 %%fa, [%%ptr];\n"
            "  xor.b32 %%idx, %%tx, %%kk; mad.lo.u32 %%idx, %%kk, 16, %%idx; shl.b32 %%idx, %%idx, 2;\n"
            "  mov.u64 %%ptr, shB; cvt.u64.u32 %%off, %%idx; add.u64 %%ptr, %%ptr, %%off; ld.shared.f32 %%fb, [%%ptr];\n"
            "  %s\n"
            "  add.u32 %%kk, %%kk, 1;\n"
            "  setp.lt.u32 %%p0, %%kk, 16;\n"
            "  @%%p0 bra L_KK;\n"
            "L_KK_END:\n"
            "  bar.sync 0;\n"
            "  add.u32 %%t, %%t, 16;\n"
            "  bra L_TILE;\n"
            "L_DONE:\n"
            "  setp.lt.u64 %%p0, %%row, %%M; setp.lt.u64 %%p1, %%col, %%N; and.pred %%p2, %%p0, %%p1;\n"
            "  @!%%p2 bra L_RET;\n"
            "  mul.lo.u64 %%off, %%row, %%N; add.u64 %%off, %%off, %%col; shl.b64 %%off, %%off, 2;\n"
            "  add.u64 %%ptr, %%C, %%off; st.global.f32 [%%ptr], %%facc;\n"
            "L_RET:\n"
            "  ret;\n"
            "}\n",
            name, zero_lit, zero_lit, zero_lit, combine_ptx);
        size_t ptx_ro = add_rodata_str(c, ptx, (size_t)plen);
        size_t ent_ro = add_rodata_str(c, name, strlen(name));

        while (c->text_len & 15) emit_b(c, 0x90);
        int fidx = find_or_add_func(c, name, false);
        size_t fstart = c->text_len;
        c->funcs[fidx].is_extern = false;
        c->funcs[fidx].offset = fstart;
        int fn_raw = find_or_add_func(c, "__lat_gpu_launch_packed", true);

        /* sub rsp, 120 (16B aligned); fill packed[0..12] = {gx,gy,1,16,16,1,0, C,A,B,M,N,K} */
        emit_b(c, 0x48); emit_b(c, 0x83); emit_b(c, 0xEC); emit_b(c, 120);
        /* gx = (N + 15) >> 4 -> [rsp+0] */
        emit_b(c, 0x49); emit_b(c, 0x8D); emit_b(c, 0x40); emit_b(c, 15); /* lea rax, [r8+15] */
        emit_b(c, 0x48); emit_b(c, 0xC1); emit_b(c, 0xE8); emit_b(c, 4);  /* shr rax, 4 */
        emit_b(c, 0x48); emit_b(c, 0x89); emit_b(c, 0x04); emit_b(c, 0x24); /* mov [rsp], rax */
        /* gy = (M + 15) >> 4 -> [rsp+8] */
        emit_b(c, 0x48); emit_b(c, 0x8D); emit_b(c, 0x41); emit_b(c, 15); /* lea rax, [rcx+15] */
        emit_b(c, 0x48); emit_b(c, 0xC1); emit_b(c, 0xE8); emit_b(c, 4);
        emit_b(c, 0x48); emit_b(c, 0x89); emit_b(c, 0x44); emit_b(c, 0x24); emit_b(c, 8);
        /* gz=1, bx=16, by=16, bz=1, smem=0 */
        emit_b(c, 0x48); emit_b(c, 0xC7); emit_b(c, 0x44); emit_b(c, 0x24); emit_b(c, 16); emit_u32(c, 1);
        emit_b(c, 0x48); emit_b(c, 0xC7); emit_b(c, 0x44); emit_b(c, 0x24); emit_b(c, 24); emit_u32(c, 16);
        emit_b(c, 0x48); emit_b(c, 0xC7); emit_b(c, 0x44); emit_b(c, 0x24); emit_b(c, 32); emit_u32(c, 16);
        emit_b(c, 0x48); emit_b(c, 0xC7); emit_b(c, 0x44); emit_b(c, 0x24); emit_b(c, 40); emit_u32(c, 1);
        emit_b(c, 0x48); emit_b(c, 0xC7); emit_b(c, 0x44); emit_b(c, 0x24); emit_b(c, 48); emit_u32(c, 0);
        /* args: C=rdi, A=rsi, B=rdx, M=rcx, N=r8, K=r9 */
        emit_b(c, 0x48); emit_b(c, 0x89); emit_b(c, 0x7C); emit_b(c, 0x24); emit_b(c, 56);
        emit_b(c, 0x48); emit_b(c, 0x89); emit_b(c, 0x74); emit_b(c, 0x24); emit_b(c, 64);
        emit_b(c, 0x48); emit_b(c, 0x89); emit_b(c, 0x54); emit_b(c, 0x24); emit_b(c, 72);
        emit_b(c, 0x48); emit_b(c, 0x89); emit_b(c, 0x4C); emit_b(c, 0x24); emit_b(c, 80);
        emit_b(c, 0x4C); emit_b(c, 0x89); emit_b(c, 0x44); emit_b(c, 0x24); emit_b(c, 88);
        emit_b(c, 0x4C); emit_b(c, 0x89); emit_b(c, 0x4C); emit_b(c, 0x24); emit_b(c, 96);
        /* call __lat_gpu_launch_packed(rdi=ptx_ro, rsi=ent_ro, rdx=rsp, rcx=6) */
        emit_b(c, 0x48); emit_b(c, 0x89); emit_b(c, 0xE2); /* mov rdx, rsp */
        emit_b(c, 0xB9); emit_u32(c, 6);                   /* mov ecx, 6 */
        emit_b(c, 0x48); emit_b(c, 0x8D); emit_b(c, 0x35); /* lea rsi, [rip+ent_ro] */
        add_reloc(c, c->text_len, -1, R_X86_64_PC32, (int64_t)ent_ro - 4);
        emit_u32(c, 0);
        emit_b(c, 0x48); emit_b(c, 0x8D); emit_b(c, 0x3D); /* lea rdi, [rip+ptx_ro] */
        add_reloc(c, c->text_len, -1, R_X86_64_PC32, (int64_t)ptx_ro - 4);
        emit_u32(c, 0);
        emit_b(c, 0xE8);                                   /* call __lat_gpu_launch_packed */
        add_reloc(c, c->text_len, fn_raw, R_X86_64_PLT32, -4);
        emit_u32(c, 0);
        emit_b(c, 0x48); emit_b(c, 0x83); emit_b(c, 0xC4); emit_b(c, 120); /* add rsp, 120 */
        emit_ret_or_thunk(c);
        c->funcs[fidx].size = c->text_len - fstart;
        c->has_gpu_contracts = true;
        return;
    }
    if (c->no_sse || c->win64) {
        u_err(c, "contract requires AVX2 SysV x86-64");
        return;
    }

    c->cpu_features |= CPU_FEAT_AVX | CPU_FEAT_AVX2;
    if (add_op == 0 && mul_op == 0) c->cpu_features |= CPU_FEAT_FMA;

    while (c->text_len & 15) emit_b(c, 0x90);
    int fidx = find_or_add_func(c, name, false);
    size_t fstart = c->text_len;
    c->funcs[fidx].is_extern = false;
    c->funcs[fidx].offset = fstart;

    /* Prologue: push rbx, r12, r13, r14, r15 */
    emit_b(c, 0x53);
    emit_b(c, 0x41); emit_b(c, 0x54);
    emit_b(c, 0x41); emit_b(c, 0x55);
    emit_b(c, 0x41); emit_b(c, 0x56);
    emit_b(c, 0x41); emit_b(c, 0x57);

    /* Guard: if M <= 0 || N <= 0 || K <= 0 -> done */
    emit_b(c, 0x48); emit_b(c, 0x85); emit_b(c, 0xC9); /* test rcx, rcx */
    emit_b(c, 0x0F); emit_b(c, 0x8E); size_t j_done1 = c->text_len; emit_u32(c, 0);
    emit_b(c, 0x4D); emit_b(c, 0x85); emit_b(c, 0xC0); /* test r8, r8 */
    emit_b(c, 0x0F); emit_b(c, 0x8E); size_t j_done2 = c->text_len; emit_u32(c, 0);
    emit_b(c, 0x4D); emit_b(c, 0x85); emit_b(c, 0xC9); /* test r9, r9 */
    emit_b(c, 0x0F); emit_b(c, 0x8E); size_t j_done3 = c->text_len; emit_u32(c, 0);

    /* Semiring zero in ymm4 */
    if (add_op == 0) {
        emit_b(c, 0xC5); emit_b(c, 0xDC); emit_b(c, 0x57); emit_b(c, 0xE4); /* vxorps ymm4, ymm4, ymm4 */
    } else {
        uint32_t zbits = (add_op == 1) ? 0x7F800000u : 0xFF800000u; /* +INF / -INF */
        emit_b(c, 0xB8); emit_u32(c, zbits); /* mov eax, zbits */
        emit_b(c, 0xC5); emit_b(c, 0xF9); emit_b(c, 0x6E); emit_b(c, 0xE0); /* vmovd xmm4, eax */
        emit_b(c, 0xC4); emit_b(c, 0xE2); emit_b(c, 0x7D); emit_b(c, 0x18); emit_b(c, 0xE4); /* vbroadcastss ymm4, xmm4 */
    }

    /* r15 = N * 4; r12 = A (rsi); r13 = C (rdi); rbx = 0 (i) */
    emit_b(c, 0x4D); emit_b(c, 0x89); emit_b(c, 0xC7); /* mov r15, r8 */
    emit_b(c, 0x49); emit_b(c, 0xC1); emit_b(c, 0xE7); emit_b(c, 2); /* shl r15, 2 */
    emit_b(c, 0x49); emit_b(c, 0x89); emit_b(c, 0xF4); /* mov r12, rsi */
    emit_b(c, 0x49); emit_b(c, 0x89); emit_b(c, 0xFD); /* mov r13, rdi */
    emit_b(c, 0x31); emit_b(c, 0xDB); /* xor ebx, ebx */

    /* i_loop: */
    size_t i_loop = c->text_len;
    emit_b(c, 0x45); emit_b(c, 0x31); emit_b(c, 0xD2); /* xor r10d, r10d (j = 0) */

    /* j_vec_loop: while (j + 8 <= N) */
    size_t j_vec_loop = c->text_len;
    emit_b(c, 0x49); emit_b(c, 0x8D); emit_b(c, 0x42); emit_b(c, 8); /* lea rax, [r10 + 8] */
    emit_b(c, 0x4C); emit_b(c, 0x39); emit_b(c, 0xC0); /* cmp rax, r8 */
    emit_b(c, 0x0F); emit_b(c, 0x8F); size_t j_to_tail = c->text_len; emit_u32(c, 0); /* jg j_tail */

    emit_b(c, 0xC5); emit_b(c, 0xFC); emit_b(c, 0x28); emit_b(c, 0xC4); /* vmovaps ymm0, ymm4 */
    emit_b(c, 0x4C); emit_b(c, 0x89); emit_b(c, 0xE0); /* mov rax, r12 (A_ptr) */
    emit_b(c, 0x4D); emit_b(c, 0x89); emit_b(c, 0xD6); /* mov r14, r10 (j) */
    emit_b(c, 0x49); emit_b(c, 0xC1); emit_b(c, 0xE6); emit_b(c, 2); /* shl r14, 2 */
    emit_b(c, 0x49); emit_b(c, 0x01); emit_b(c, 0xD6); /* add r14, rdx (B_ptr = B + j*4) */
    emit_b(c, 0x4D); emit_b(c, 0x89); emit_b(c, 0xCB); /* mov r11, r9 (k_rem = K) */

    size_t k_vec_loop = c->text_len;
    emit_b(c, 0xC4); emit_b(c, 0xE2); emit_b(c, 0x7D); emit_b(c, 0x18); emit_b(c, 0x08); /* vbroadcastss ymm1, [rax] */
    emit_b(c, 0xC4); emit_b(c, 0xC1); emit_b(c, 0x7C); emit_b(c, 0x10); emit_b(c, 0x16); /* vmovups ymm2, [r14] */
    if (add_op == 0 && mul_op == 0) {
        emit_b(c, 0xC4); emit_b(c, 0xE2); emit_b(c, 0x75); emit_b(c, 0xB8); emit_b(c, 0xC2); /* vfmadd231ps ymm0, ymm1, ymm2 */
    } else {
        emit_b(c, 0xC5); emit_b(c, 0xF4); emit_b(c, (mul_op == 0) ? 0x59 : 0x58); emit_b(c, 0xDA); /* vmulps/vaddps ymm3, ymm1, ymm2 */
        emit_b(c, 0xC5); emit_b(c, 0xFC); emit_b(c, (add_op == 0) ? 0x58 : (add_op == 1) ? 0x5D : 0x5F); emit_b(c, 0xC3); /* vaddps/vminps/vmaxps ymm0, ymm0, ymm3 */
    }
    emit_b(c, 0x48); emit_b(c, 0x83); emit_b(c, 0xC0); emit_b(c, 4); /* add rax, 4 */
    emit_b(c, 0x4D); emit_b(c, 0x01); emit_b(c, 0xFE); /* add r14, r15 */
    emit_b(c, 0x49); emit_b(c, 0xFF); emit_b(c, 0xCB); /* dec r11 */
    emit_b(c, 0x75); emit_b(c, (uint8_t)(int8_t)(k_vec_loop - (c->text_len + 1))); /* jnz k_vec_loop */

    emit_b(c, 0x4C); emit_b(c, 0x89); emit_b(c, 0xD0); /* mov rax, r10 */
    emit_b(c, 0x48); emit_b(c, 0xC1); emit_b(c, 0xE0); emit_b(c, 2); /* shl rax, 2 */
    emit_b(c, 0x4C); emit_b(c, 0x01); emit_b(c, 0xE8); /* add rax, r13 */
    emit_b(c, 0xC5); emit_b(c, 0xFC); emit_b(c, 0x11); emit_b(c, 0x00); /* vmovups [rax], ymm0 */
    emit_b(c, 0x49); emit_b(c, 0x83); emit_b(c, 0xC2); emit_b(c, 8); /* add r10, 8 */
    emit_b(c, 0xE9); emit_u32(c, (uint32_t)(int32_t)(j_vec_loop - (c->text_len + 4))); /* jmp j_vec_loop */

    /* j_tail_loop: while (j < N) */
    size_t j_tail_loop = c->text_len;
    patch_i32(c, j_to_tail, (int32_t)(j_tail_loop - (j_to_tail + 4)));
    emit_b(c, 0x4D); emit_b(c, 0x39); emit_b(c, 0xC2); /* cmp r10, r8 */
    emit_b(c, 0x0F); emit_b(c, 0x8D); size_t j_next_i = c->text_len; emit_u32(c, 0); /* jge next_i */

    emit_b(c, 0xC5); emit_b(c, 0xFA); emit_b(c, 0x10); emit_b(c, 0xC4); /* vmovss xmm0, xmm4 */
    emit_b(c, 0x4C); emit_b(c, 0x89); emit_b(c, 0xE0); /* mov rax, r12 */
    emit_b(c, 0x4D); emit_b(c, 0x89); emit_b(c, 0xD6); /* mov r14, r10 */
    emit_b(c, 0x49); emit_b(c, 0xC1); emit_b(c, 0xE6); emit_b(c, 2); /* shl r14, 2 */
    emit_b(c, 0x49); emit_b(c, 0x01); emit_b(c, 0xD6); /* add r14, rdx */
    emit_b(c, 0x4D); emit_b(c, 0x89); emit_b(c, 0xCB); /* mov r11, r9 */

    size_t k_tail_loop = c->text_len;
    emit_b(c, 0xC5); emit_b(c, 0xFA); emit_b(c, 0x10); emit_b(c, 0x08); /* vmovss xmm1, [rax] */
    emit_b(c, 0xC4); emit_b(c, 0xC1); emit_b(c, 0x7A); emit_b(c, 0x10); emit_b(c, 0x16); /* vmovss xmm2, [r14] */
    if (add_op == 0 && mul_op == 0) {
        emit_b(c, 0xC4); emit_b(c, 0xE2); emit_b(c, 0x71); emit_b(c, 0xB9); emit_b(c, 0xC2); /* vfmadd231ss xmm0, xmm1, xmm2 */
    } else {
        emit_b(c, 0xC5); emit_b(c, 0xF2); emit_b(c, (mul_op == 0) ? 0x59 : 0x58); emit_b(c, 0xDA); /* vmulss/vaddss xmm3, xmm1, xmm2 */
        emit_b(c, 0xC5); emit_b(c, 0xFA); emit_b(c, (add_op == 0) ? 0x58 : (add_op == 1) ? 0x5D : 0x5F); emit_b(c, 0xC3); /* vaddss/vminss/vmaxss xmm0, xmm0, xmm3 */
    }
    emit_b(c, 0x48); emit_b(c, 0x83); emit_b(c, 0xC0); emit_b(c, 4);
    emit_b(c, 0x4D); emit_b(c, 0x01); emit_b(c, 0xFE);
    emit_b(c, 0x49); emit_b(c, 0xFF); emit_b(c, 0xCB);
    emit_b(c, 0x75); emit_b(c, (uint8_t)(int8_t)(k_tail_loop - (c->text_len + 1)));

    emit_b(c, 0x4C); emit_b(c, 0x89); emit_b(c, 0xD0);
    emit_b(c, 0x48); emit_b(c, 0xC1); emit_b(c, 0xE0); emit_b(c, 2);
    emit_b(c, 0x4C); emit_b(c, 0x01); emit_b(c, 0xE8);
    emit_b(c, 0xC5); emit_b(c, 0xFA); emit_b(c, 0x11); emit_b(c, 0x00); /* vmovss [rax], xmm0 */
    emit_b(c, 0x49); emit_b(c, 0xFF); emit_b(c, 0xC2); /* inc r10 */
    emit_b(c, 0xE9); emit_u32(c, (uint32_t)(int32_t)(j_tail_loop - (c->text_len + 4)));

    /* next_i: r12 += K*4; r13 += N*4; i++ */
    size_t next_i = c->text_len;
    patch_i32(c, j_next_i, (int32_t)(next_i - (j_next_i + 4)));
    emit_b(c, 0x4C); emit_b(c, 0x89); emit_b(c, 0xC8); /* mov rax, r9 (K) */
    emit_b(c, 0x48); emit_b(c, 0xC1); emit_b(c, 0xE0); emit_b(c, 2); /* shl rax, 2 */
    emit_b(c, 0x49); emit_b(c, 0x01); emit_b(c, 0xC4); /* add r12, rax */
    emit_b(c, 0x4D); emit_b(c, 0x01); emit_b(c, 0xFD); /* add r13, r15 */
    emit_b(c, 0x48); emit_b(c, 0xFF); emit_b(c, 0xC3); /* inc rbx */
    emit_b(c, 0x48); emit_b(c, 0x39); emit_b(c, 0xCB); /* cmp rbx, rcx */
    emit_b(c, 0x0F); emit_b(c, 0x8C); emit_u32(c, (uint32_t)(int32_t)(i_loop - (c->text_len + 4))); /* jl i_loop */

    /* done: */
    size_t done = c->text_len;
    patch_i32(c, j_done1, (int32_t)(done - (j_done1 + 4)));
    patch_i32(c, j_done2, (int32_t)(done - (j_done2 + 4)));
    patch_i32(c, j_done3, (int32_t)(done - (j_done3 + 4)));
    emit_b(c, 0xC5); emit_b(c, 0xF8); emit_b(c, 0x77); /* vzeroupper */
    emit_b(c, 0x41); emit_b(c, 0x5F);
    emit_b(c, 0x41); emit_b(c, 0x5E);
    emit_b(c, 0x41); emit_b(c, 0x5D);
    emit_b(c, 0x41); emit_b(c, 0x5C);
    emit_b(c, 0x5B);
    emit_b(c, 0x31); emit_b(c, 0xC0); /* xor eax, eax */
    emit_ret_or_thunk(c);
    c->funcs[fidx].size = c->text_len - fstart;
}


/* Native AVX2 Monoid Prefix-Scan emitter (8-wide Hillis-Steele intra-register scan + carry):
 *   scan name(out, in) : sum|min|max
 * Emits: name(out: ptr, in: ptr, N: i64) -> i64
 * Computes inclusive prefix scan: out[i] = in[0] OPLUS in[1] OPLUS ... OPLUS in[i]. */
static void parse_scan(UComp *c) {
    char name[64], op_name[32];
    if (c->cur.kind != UTOK_IDENT) { u_err(c, "expected scan name"); return; }
    copy_str64(name, c->cur.text);
    next_tok(c);
    expect_tok(c, UTOK_LPAREN, "expected '('");
    if (c->cur.kind != UTOK_IDENT) { u_err(c, "expected out param"); return; }
    next_tok(c);
    expect_tok(c, UTOK_COMMA, "expected ','");
    if (c->cur.kind != UTOK_IDENT) { u_err(c, "expected in param"); return; }
    next_tok(c);
    expect_tok(c, UTOK_RPAREN, "expected ')'");
    expect_tok(c, UTOK_COLON, "expected ':'");
    if (c->cur.kind != UTOK_IDENT) { u_err(c, "expected monoid op (sum|min|max)"); return; }
    snprintf(op_name, sizeof(op_name), "%s", c->cur.text);
    next_tok(c);

    /* Target: 0=x64, 1=ptx, 2=spirv, 3=wgsl, 4=metal, 5=arm64, 6=spirv_subgrp */
    int target = 0;
    if (c->cur.kind == UTOK_AT) {
        next_tok(c);
        if (accept_kw(c, "ptx")) target = 1;
        else if (accept_kw(c, "spirv")) target = 2;
        else if (accept_kw(c, "wgsl")) target = 3;
        else if (accept_kw(c, "metal")) target = 4;
        else if (accept_kw(c, "arm64")) target = 5;
        else if (accept_kw(c, "spirv_subgrp")) target = 6;
        else { u_err(c, "unknown scan target after '@'"); return; }
    }

    int op = (strcmp(op_name, "sum") == 0) ? 0 : (strcmp(op_name, "min") == 0) ? 1 : (strcmp(op_name, "max") == 0) ? 2 : -1;
    if (op < 0) { u_err(c, "unsupported scan monoid (expected sum|min|max)"); return; }

    if (target >= 2) {
        uint8_t *buf = NULL;
        size_t len = 0;
        bool ok = (target == 2) ? lat_emit_spirv_scan_mem(op, &buf, &len)
                : (target == 3) ? lat_emit_wgsl_scan_mem(op, &buf, &len)
                : (target == 4) ? lat_emit_metal_scan_mem(op, &buf, &len)
                : (target == 5) ? lat_emit_arm64_scan_mem(op, &buf, &len)
                :                 lat_emit_spirv_subgroup_scan_mem(op, &buf, &len);
        if (!ok) { u_err(c, "failed to emit scan target"); return; }
        emit_embedded_blob_accessors(c, name, buf, len, (target == 2 || target == 5 || target == 6) ? 4 : 1, (target == 3 || target == 4));
        free(buf);
        return;
    }

    if (target == 1) {
        const char *zero_lit = (op == 0) ? "0f00000000" : (op == 1) ? "0f7F800000" : "0fFF800000";
        const char *fop = (op == 0) ? "add.f32" : (op == 1) ? "min.f32" : "max.f32";
        char ptx[4096];
        int plen = snprintf(ptx, sizeof(ptx),
            ".version 8.0\n.target sm_80\n.address_size 64\n"
            ".visible .entry %s(.param .u64 pO, .param .u64 pI, .param .u64 pN) {\n"
            "  .shared .align 16 .f32 shW[8];\n"
            "  .reg .u32 %%t, %%lane, %%warp, %%r0, %%r1;\n"
            "  .reg .u64 %%O, %%I, %%N, %%base, %%idx, %%off, %%ptr;\n"
            "  .reg .f32 %%val, %%shf, %%carry, %%wprev, %%wtot;\n"
            "  .reg .pred %%p0, %%p1;\n"
            "  ld.param.u64 %%O, [pO]; ld.param.u64 %%I, [pI]; ld.param.u64 %%N, [pN];\n"
            "  mov.u32 %%t, %%tid.x;\n"
            "  and.b32 %%lane, %%t, 31;\n"
            "  shr.u32 %%warp, %%t, 5;\n"
            "  mov.f32 %%carry, %s;\n"
            "  mov.u64 %%base, 0;\n"
            "L_BLK:\n"
            "  setp.ge.u64 %%p0, %%base, %%N;\n"
            "  @%%p0 bra L_DONE;\n"
            "  cvt.u64.u32 %%idx, %%t; add.u64 %%idx, %%base, %%idx;\n"
            "  setp.lt.u64 %%p0, %%idx, %%N;\n"
            "  mov.f32 %%val, %s;\n"
            "  @!%%p0 bra L_WSCAN;\n"
            "  shl.b64 %%off, %%idx, 2; add.u64 %%ptr, %%I, %%off;\n"
            "  ld.global.f32 %%val, [%%ptr];\n"
            "L_WSCAN:\n"
            "  mov.b32 %%r0, %%val; shfl.sync.up.b32 %%r1, %%r0, 1, 0, 0xffffffff; mov.b32 %%shf, %%r1;\n"
            "  setp.ge.u32 %%p1, %%lane, 1; @%%p1 %s %%val, %%val, %%shf;\n"
            "  mov.b32 %%r0, %%val; shfl.sync.up.b32 %%r1, %%r0, 2, 0, 0xffffffff; mov.b32 %%shf, %%r1;\n"
            "  setp.ge.u32 %%p1, %%lane, 2; @%%p1 %s %%val, %%val, %%shf;\n"
            "  mov.b32 %%r0, %%val; shfl.sync.up.b32 %%r1, %%r0, 4, 0, 0xffffffff; mov.b32 %%shf, %%r1;\n"
            "  setp.ge.u32 %%p1, %%lane, 4; @%%p1 %s %%val, %%val, %%shf;\n"
            "  mov.b32 %%r0, %%val; shfl.sync.up.b32 %%r1, %%r0, 8, 0, 0xffffffff; mov.b32 %%shf, %%r1;\n"
            "  setp.ge.u32 %%p1, %%lane, 8; @%%p1 %s %%val, %%val, %%shf;\n"
            "  mov.b32 %%r0, %%val; shfl.sync.up.b32 %%r1, %%r0, 16, 0, 0xffffffff; mov.b32 %%shf, %%r1;\n"
            "  setp.ge.u32 %%p1, %%lane, 16; @%%p1 %s %%val, %%val, %%shf;\n"
            "  setp.eq.u32 %%p1, %%lane, 31;\n"
            "  @!%%p1 bra L_B1;\n"
            "  mov.u64 %%ptr, shW; cvt.u64.u32 %%off, %%warp; shl.b64 %%off, %%off, 2; add.u64 %%ptr, %%ptr, %%off;\n"
            "  st.shared.f32 [%%ptr], %%val;\n"
            "L_B1:\n"
            "  bar.sync 0;\n"
            "  setp.lt.u32 %%p1, %%t, 32;\n"
            "  @!%%p1 bra L_B2;\n"
            "  mov.f32 %%wtot, %s;\n"
            "  setp.lt.u32 %%p1, %%lane, 8;\n"
            "  @!%%p1 bra L_WS2;\n"
            "  mov.u64 %%ptr, shW; cvt.u64.u32 %%off, %%lane; shl.b64 %%off, %%off, 2; add.u64 %%ptr, %%ptr, %%off;\n"
            "  ld.shared.f32 %%wtot, [%%ptr];\n"
            "L_WS2:\n"
            "  mov.b32 %%r0, %%wtot; shfl.sync.up.b32 %%r1, %%r0, 1, 0, 0xffffffff; mov.b32 %%shf, %%r1;\n"
            "  setp.ge.u32 %%p1, %%lane, 1; @%%p1 %s %%wtot, %%wtot, %%shf;\n"
            "  mov.b32 %%r0, %%wtot; shfl.sync.up.b32 %%r1, %%r0, 2, 0, 0xffffffff; mov.b32 %%shf, %%r1;\n"
            "  setp.ge.u32 %%p1, %%lane, 2; @%%p1 %s %%wtot, %%wtot, %%shf;\n"
            "  mov.b32 %%r0, %%wtot; shfl.sync.up.b32 %%r1, %%r0, 4, 0, 0xffffffff; mov.b32 %%shf, %%r1;\n"
            "  setp.ge.u32 %%p1, %%lane, 4; @%%p1 %s %%wtot, %%wtot, %%shf;\n"
            "  setp.lt.u32 %%p1, %%lane, 8;\n"
            "  @!%%p1 bra L_B2;\n"
            "  mov.u64 %%ptr, shW; cvt.u64.u32 %%off, %%lane; shl.b64 %%off, %%off, 2; add.u64 %%ptr, %%ptr, %%off;\n"
            "  st.shared.f32 [%%ptr], %%wtot;\n"
            "L_B2:\n"
            "  bar.sync 0;\n"
            "  setp.gt.u32 %%p1, %%warp, 0;\n"
            "  @!%%p1 bra L_CARRY;\n"
            "  sub.u32 %%r0, %%warp, 1;\n"
            "  mov.u64 %%ptr, shW; cvt.u64.u32 %%off, %%r0; shl.b64 %%off, %%off, 2; add.u64 %%ptr, %%ptr, %%off;\n"
            "  ld.shared.f32 %%wprev, [%%ptr];\n"
            "  %s %%val, %%val, %%wprev;\n"
            "L_CARRY:\n"
            "  %s %%val, %%val, %%carry;\n"
            "  @!%%p0 bra L_NEXT;\n"
            "  shl.b64 %%off, %%idx, 2; add.u64 %%ptr, %%O, %%off;\n"
            "  st.global.f32 [%%ptr], %%val;\n"
            "L_NEXT:\n"
            "  mov.u64 %%ptr, shW; add.u64 %%ptr, %%ptr, 28; ld.shared.f32 %%wtot, [%%ptr];\n"
            "  %s %%carry, %%carry, %%wtot;\n"
            "  bar.sync 0;\n"
            "  add.u64 %%base, %%base, 256;\n"
            "  bra L_BLK;\n"
            "L_DONE:\n"
            "  ret;\n"
            "}\n",
            name, zero_lit, zero_lit, fop, fop, fop, fop, fop,
            zero_lit, fop, fop, fop, fop, fop, fop);

        size_t ptx_ro = add_rodata_str(c, ptx, (size_t)plen);
        size_t ent_ro = add_rodata_str(c, name, strlen(name));

        while (c->text_len & 15) emit_b(c, 0x90);
        int fidx = find_or_add_func(c, name, false);
        size_t fstart = c->text_len;
        c->funcs[fidx].is_extern = false;
        c->funcs[fidx].offset = fstart;
        int fn_raw = find_or_add_func(c, "__lat_gpu_launch_packed", true);

        /* sub rsp, 88 (16B aligned); packed[0..9] = {1,1,1, 256,1,1, 0, out,in,N} */
        emit_b(c, 0x48); emit_b(c, 0x83); emit_b(c, 0xEC); emit_b(c, 88);
        emit_b(c, 0x48); emit_b(c, 0xC7); emit_b(c, 0x04); emit_b(c, 0x24); emit_u32(c, 1);
        emit_b(c, 0x48); emit_b(c, 0xC7); emit_b(c, 0x44); emit_b(c, 0x24); emit_b(c, 8);  emit_u32(c, 1);
        emit_b(c, 0x48); emit_b(c, 0xC7); emit_b(c, 0x44); emit_b(c, 0x24); emit_b(c, 16); emit_u32(c, 1);
        emit_b(c, 0x48); emit_b(c, 0xC7); emit_b(c, 0x44); emit_b(c, 0x24); emit_b(c, 24); emit_u32(c, 256);
        emit_b(c, 0x48); emit_b(c, 0xC7); emit_b(c, 0x44); emit_b(c, 0x24); emit_b(c, 32); emit_u32(c, 1);
        emit_b(c, 0x48); emit_b(c, 0xC7); emit_b(c, 0x44); emit_b(c, 0x24); emit_b(c, 40); emit_u32(c, 1);
        emit_b(c, 0x48); emit_b(c, 0xC7); emit_b(c, 0x44); emit_b(c, 0x24); emit_b(c, 48); emit_u32(c, 0);
        emit_b(c, 0x48); emit_b(c, 0x89); emit_b(c, 0x7C); emit_b(c, 0x24); emit_b(c, 56); /* out */
        emit_b(c, 0x48); emit_b(c, 0x89); emit_b(c, 0x74); emit_b(c, 0x24); emit_b(c, 64); /* in */
        emit_b(c, 0x48); emit_b(c, 0x89); emit_b(c, 0x54); emit_b(c, 0x24); emit_b(c, 72); /* N */
        emit_b(c, 0x48); emit_b(c, 0x89); emit_b(c, 0xE2); /* mov rdx, rsp */
        emit_b(c, 0xB9); emit_u32(c, 3);                   /* mov ecx, 3 */
        emit_b(c, 0x48); emit_b(c, 0x8D); emit_b(c, 0x35); /* lea rsi, [rip+ent_ro] */
        add_reloc(c, c->text_len, -1, R_X86_64_PC32, (int64_t)ent_ro - 4);
        emit_u32(c, 0);
        emit_b(c, 0x48); emit_b(c, 0x8D); emit_b(c, 0x3D); /* lea rdi, [rip+ptx_ro] */
        add_reloc(c, c->text_len, -1, R_X86_64_PC32, (int64_t)ptx_ro - 4);
        emit_u32(c, 0);
        emit_b(c, 0xE8);
        add_reloc(c, c->text_len, fn_raw, R_X86_64_PLT32, -4);
        emit_u32(c, 0);
        emit_b(c, 0x48); emit_b(c, 0x83); emit_b(c, 0xC4); emit_b(c, 88);
        emit_ret_or_thunk(c);
        c->funcs[fidx].size = c->text_len - fstart;
        c->has_gpu_contracts = true;
        return;
    }
    if (c->no_sse || c->win64) { u_err(c, "scan requires AVX2 SysV x86-64"); return; }

    c->cpu_features |= CPU_FEAT_AVX | CPU_FEAT_AVX2;
    uint8_t vopc = (op == 0) ? 0x58 : (op == 1) ? 0x5D : 0x5F; /* add/min/max */

    while (c->text_len & 15) emit_b(c, 0x90);
    int fidx = find_or_add_func(c, name, false);
    size_t fstart = c->text_len;
    c->funcs[fidx].is_extern = false;
    c->funcs[fidx].offset = fstart;

    /* rdi = out, rsi = in, rdx = N */
    emit_b(c, 0x48); emit_b(c, 0x85); emit_b(c, 0xD2); /* test rdx, rdx */
    emit_b(c, 0x0F); emit_b(c, 0x8E); size_t j_done = c->text_len; emit_u32(c, 0);

    /* ymm4 = monoid identity, ymm5 = running carry (initially identity) */
    if (op == 0) {
        emit_b(c, 0xC5); emit_b(c, 0xDC); emit_b(c, 0x57); emit_b(c, 0xE4); /* vxorps ymm4, ymm4, ymm4 */
    } else {
        uint32_t zbits = (op == 1) ? 0x7F800000u : 0xFF800000u;
        emit_b(c, 0xB8); emit_u32(c, zbits);
        emit_b(c, 0xC5); emit_b(c, 0xF9); emit_b(c, 0x6E); emit_b(c, 0xE0); /* vmovd xmm4, eax */
        emit_b(c, 0xC4); emit_b(c, 0xE2); emit_b(c, 0x7D); emit_b(c, 0x18); emit_b(c, 0xE4); /* vbroadcastss ymm4, xmm4 */
    }
    emit_b(c, 0xC5); emit_b(c, 0xFC); emit_b(c, 0x28); emit_b(c, 0xEC); /* vmovaps ymm5, ymm4 */

    /* 8-wide AVX2 Hillis-Steele loop: while (rdx >= 8) */
    size_t vec_loop = c->text_len;
    emit_b(c, 0x48); emit_b(c, 0x83); emit_b(c, 0xFA); emit_b(c, 8); /* cmp rdx, 8 */
    emit_b(c, 0x0F); emit_b(c, 0x8C); size_t j_tail = c->text_len; emit_u32(c, 0); /* jl tail */

    emit_b(c, 0xC5); emit_b(c, 0xFC); emit_b(c, 0x10); emit_b(c, 0x06); /* vmovups ymm0, [rsi] */
    /* Step 1: shift left by 1 lane within each 128b half */
    emit_b(c, 0xC4); emit_b(c, 0xE3); emit_b(c, 0x7D); emit_b(c, 0x04); emit_b(c, 0xC8); emit_b(c, 0x90);
    emit_b(c, 0xC4); emit_b(c, 0xE3); emit_b(c, 0x75); emit_b(c, 0x0C); emit_b(c, 0xCC); emit_b(c, 0x11);
    emit_b(c, 0xC5); emit_b(c, 0xFC); emit_b(c, vopc); emit_b(c, 0xC1); /* ymm0 = ymm0 op ymm1 */
    /* Step 2: shift left by 2 lanes within each 128b half */
    emit_b(c, 0xC4); emit_b(c, 0xE3); emit_b(c, 0x7D); emit_b(c, 0x04); emit_b(c, 0xC8); emit_b(c, 0x40);
    emit_b(c, 0xC4); emit_b(c, 0xE3); emit_b(c, 0x75); emit_b(c, 0x0C); emit_b(c, 0xCC); emit_b(c, 0x33);
    emit_b(c, 0xC5); emit_b(c, 0xFC); emit_b(c, vopc); emit_b(c, 0xC1); /* ymm0 = ymm0 op ymm1 */
    /* Step 3: cross-128b lane carry (broadcast lane 3 to high 128b, identity in low 128b) */
    emit_b(c, 0xC4); emit_b(c, 0xE3); emit_b(c, 0x7D); emit_b(c, 0x06); emit_b(c, 0xCC); emit_b(c, 0x02);
    emit_b(c, 0xC4); emit_b(c, 0xE3); emit_b(c, 0x7D); emit_b(c, 0x04); emit_b(c, 0xC9); emit_b(c, 0xFF);
    emit_b(c, 0xC5); emit_b(c, 0xFC); emit_b(c, vopc); emit_b(c, 0xC1); /* ymm0 = ymm0 op ymm1 */
    /* Step 4: combine with running carry ymm5 & store */
    emit_b(c, 0xC5); emit_b(c, 0xFC); emit_b(c, vopc); emit_b(c, 0xC5); /* ymm0 = ymm0 op ymm5 */
    emit_b(c, 0xC5); emit_b(c, 0xFC); emit_b(c, 0x11); emit_b(c, 0x07); /* vmovups [rdi], ymm0 */
    /* Step 5: update carry ymm5 = broadcast(lane 7 of ymm0) */
    emit_b(c, 0xC4); emit_b(c, 0xE3); emit_b(c, 0x7D); emit_b(c, 0x19); emit_b(c, 0xC5); emit_b(c, 0x01);
    emit_b(c, 0xC4); emit_b(c, 0xE3); emit_b(c, 0x79); emit_b(c, 0x04); emit_b(c, 0xED); emit_b(c, 0xFF);
    emit_b(c, 0xC4); emit_b(c, 0xE2); emit_b(c, 0x7D); emit_b(c, 0x18); emit_b(c, 0xED);

    emit_b(c, 0x48); emit_b(c, 0x83); emit_b(c, 0xC6); emit_b(c, 32); /* add rsi, 32 */
    emit_b(c, 0x48); emit_b(c, 0x83); emit_b(c, 0xC7); emit_b(c, 32); /* add rdi, 32 */
    emit_b(c, 0x48); emit_b(c, 0x83); emit_b(c, 0xEA); emit_b(c, 8);  /* sub rdx, 8 */
    emit_b(c, 0xE9); emit_u32(c, (uint32_t)(int32_t)(vec_loop - (c->text_len + 4)));

    /* Scalar tail: while (rdx > 0) */
    size_t tail_loop = c->text_len;
    patch_i32(c, j_tail, (int32_t)(tail_loop - (j_tail + 4)));
    emit_b(c, 0x48); emit_b(c, 0x85); emit_b(c, 0xD2); /* test rdx, rdx */
    emit_b(c, 0x7E); size_t j_end = c->text_len; emit_b(c, 0); /* jle done */

    emit_b(c, 0xC5); emit_b(c, 0xFA); emit_b(c, 0x10); emit_b(c, 0x06); /* vmovss xmm0, [rsi] */
    emit_b(c, 0xC5); emit_b(c, 0xFA); emit_b(c, vopc); emit_b(c, 0xC5); /* xmm0 = xmm0 op xmm5 */
    emit_b(c, 0xC5); emit_b(c, 0xFA); emit_b(c, 0x11); emit_b(c, 0x07); /* vmovss [rdi], xmm0 */
    emit_b(c, 0xC5); emit_b(c, 0xFA); emit_b(c, 0x10); emit_b(c, 0xE8); /* vmovss xmm5, xmm0 */
    emit_b(c, 0x48); emit_b(c, 0x83); emit_b(c, 0xC6); emit_b(c, 4);
    emit_b(c, 0x48); emit_b(c, 0x83); emit_b(c, 0xC7); emit_b(c, 4);
    emit_b(c, 0x48); emit_b(c, 0xFF); emit_b(c, 0xCA); /* dec rdx */
    emit_b(c, 0x75); emit_b(c, (uint8_t)(int8_t)(tail_loop - (c->text_len + 1)));

    size_t done = c->text_len;
    patch_i32(c, j_done, (int32_t)(done - (j_done + 4)));
    c->text[j_end] = (uint8_t)(int8_t)(done - (j_end + 1));
    emit_b(c, 0xC5); emit_b(c, 0xF8); emit_b(c, 0x77); /* vzeroupper */
    emit_b(c, 0x31); emit_b(c, 0xC0); /* xor eax, eax */
    emit_ret_or_thunk(c);
    c->funcs[fidx].size = c->text_len - fstart;
}

/* Native Symmetric / Antisymmetric Pairwise Kernel emitter (exact 2x FLOP reduction):
 *   pairwise name(M, A) : sym|antisym (dot|sqdist|diff)
 * Emits callable x86-64 function:
 *   name(M: ptr, A: ptr, N: i64, D: i64) -> i64
 * Computes ONLY the upper triangle (j >= i or j > i) and mirrors M[j,i] = +/-M[i,j]. */
static void parse_pairwise(UComp *c) {
    char name[64], sym_kw[32], op_kw[32];
    if (c->cur.kind != UTOK_IDENT) { u_err(c, "expected pairwise name"); return; }
    copy_str64(name, c->cur.text);
    next_tok(c);
    expect_tok(c, UTOK_LPAREN, "expected '('");
    if (c->cur.kind != UTOK_IDENT) { u_err(c, "expected out matrix param"); return; }
    next_tok(c);
    expect_tok(c, UTOK_COMMA, "expected ','");
    if (c->cur.kind != UTOK_IDENT) { u_err(c, "expected input matrix param"); return; }
    next_tok(c);
    expect_tok(c, UTOK_RPAREN, "expected ')'");
    expect_tok(c, UTOK_COLON, "expected ':'");
    if (c->cur.kind != UTOK_IDENT) { u_err(c, "expected sym or antisym"); return; }
    snprintf(sym_kw, sizeof(sym_kw), "%s", c->cur.text);
    next_tok(c);
    expect_tok(c, UTOK_LPAREN, "expected '('");
    if (c->cur.kind != UTOK_IDENT) { u_err(c, "expected pairwise op (dot|sqdist|diff)"); return; }
    snprintf(op_kw, sizeof(op_kw), "%s", c->cur.text);
    next_tok(c);
    expect_tok(c, UTOK_RPAREN, "expected ')'");

    bool antisym = (strcmp(sym_kw, "antisym") == 0);
    if (!antisym && strcmp(sym_kw, "sym") != 0) {
        u_err(c, "expected 'sym' or 'antisym' in pairwise"); return;
    }
    int kind = (strcmp(op_kw, "dot") == 0) ? 0 : (strcmp(op_kw, "sqdist") == 0) ? 1 : (strcmp(op_kw, "diff") == 0) ? 2 : -1;
    if (kind < 0) { u_err(c, "unsupported pairwise op (expected dot|sqdist|diff)"); return; }

    while (c->text_len & 15) emit_b(c, 0x90);
    int fidx = find_or_add_func(c, name, false);
    if (fidx < 0) { u_err(c, "too many functions"); return; }
    size_t fstart = c->text_len;
    c->funcs[fidx].is_extern = false;
    c->funcs[fidx].offset = fstart;

    /* push rbx, r12, r13, r14, r15 */
    emit_b(c, 0x53);
    emit_b(c, 0x41); emit_b(c, 0x54);
    emit_b(c, 0x41); emit_b(c, 0x55);
    emit_b(c, 0x41); emit_b(c, 0x56);
    emit_b(c, 0x41); emit_b(c, 0x57);

    /* rbx=M, r12=A, r13=N, r14=D */
    emit_b(c, 0x48); emit_b(c, 0x89); emit_b(c, 0xFB);
    emit_b(c, 0x49); emit_b(c, 0x89); emit_b(c, 0xF4);
    emit_b(c, 0x49); emit_b(c, 0x89); emit_b(c, 0xD5);
    emit_b(c, 0x49); emit_b(c, 0x89); emit_b(c, 0xCE);

    if (antisym) {
        emit_b(c, 0xB8); emit_u32(c, 0x80000000u); /* mov eax, 0x80000000 */
        emit_b(c, 0xC5); emit_b(c, 0xF9); emit_b(c, 0x6E); emit_b(c, 0xD8); /* vmovd xmm3, eax */
    }
    emit_b(c, 0x45); emit_b(c, 0x31); emit_b(c, 0xFF); /* xor r15d, r15d (i = 0) */

    size_t i_loop = c->text_len;
    emit_b(c, 0x4D); emit_b(c, 0x39); emit_b(c, 0xEF); /* cmp r15, r13 */
    emit_b(c, 0x0F); emit_b(c, 0x8D); size_t j_done = c->text_len; emit_u32(c, 0);

    /* r10 = A + i * D * 4 */
    emit_b(c, 0x4D); emit_b(c, 0x89); emit_b(c, 0xFA);
    emit_b(c, 0x4D); emit_b(c, 0x0F); emit_b(c, 0xAF); emit_b(c, 0xD6);
    emit_b(c, 0x49); emit_b(c, 0xC1); emit_b(c, 0xE2); emit_b(c, 0x02);
    emit_b(c, 0x4D); emit_b(c, 0x01); emit_b(c, 0xE2);

    if (kind != 0 || antisym) {
        /* Diagonal M[i*N + i] = 0.0f; j = i + 1 */
        emit_b(c, 0x4C); emit_b(c, 0x89); emit_b(c, 0xF8);
        emit_b(c, 0x49); emit_b(c, 0x0F); emit_b(c, 0xAF); emit_b(c, 0xC5);
        emit_b(c, 0x4C); emit_b(c, 0x01); emit_b(c, 0xF8);
        emit_b(c, 0xC7); emit_b(c, 0x04); emit_b(c, 0x83); emit_u32(c, 0);
        emit_b(c, 0x4D); emit_b(c, 0x8D); emit_b(c, 0x47); emit_b(c, 0x01); /* lea r8, [r15+1] */
    } else {
        emit_b(c, 0x4D); emit_b(c, 0x89); emit_b(c, 0xF8); /* mov r8, r15 (j = i) */
    }

    size_t j_loop = c->text_len;
    emit_b(c, 0x4D); emit_b(c, 0x39); emit_b(c, 0xE8); /* cmp r8, r13 */
    emit_b(c, 0x0F); emit_b(c, 0x8D); size_t j_next_i = c->text_len; emit_u32(c, 0);

    /* r11 = A + j * D * 4 */
    emit_b(c, 0x4D); emit_b(c, 0x89); emit_b(c, 0xC3);
    emit_b(c, 0x4D); emit_b(c, 0x0F); emit_b(c, 0xAF); emit_b(c, 0xDE);
    emit_b(c, 0x49); emit_b(c, 0xC1); emit_b(c, 0xE3); emit_b(c, 0x02);
    emit_b(c, 0x4D); emit_b(c, 0x01); emit_b(c, 0xE3);

    emit_b(c, 0xC5); emit_b(c, 0xF8); emit_b(c, 0x57); emit_b(c, 0xC0); /* vxorps xmm0, xmm0, xmm0 */
    emit_b(c, 0x45); emit_b(c, 0x31); emit_b(c, 0xC9); /* xor r9d, r9d (d = 0) */

    size_t d_loop = c->text_len;
    emit_b(c, 0x4D); emit_b(c, 0x39); emit_b(c, 0xF1); /* cmp r9, r14 */
    emit_b(c, 0x0F); emit_b(c, 0x8D); size_t j_d_done = c->text_len; emit_u32(c, 0);

    emit_b(c, 0xC4); emit_b(c, 0x81); emit_b(c, 0x7A); emit_b(c, 0x10); emit_b(c, 0x0C); emit_b(c, 0x8A); /* vmovss xmm1, [r10+r9*4] */
    emit_b(c, 0xC4); emit_b(c, 0x81); emit_b(c, 0x7A); emit_b(c, 0x10); emit_b(c, 0x14); emit_b(c, 0x8B); /* vmovss xmm2, [r11+r9*4] */
    if (kind == 0) {
        emit_b(c, 0xC4); emit_b(c, 0xE2); emit_b(c, 0x71); emit_b(c, 0xB9); emit_b(c, 0xC2); /* vfmadd231ss xmm0, xmm1, xmm2 */
    } else if (kind == 1) {
        emit_b(c, 0xC5); emit_b(c, 0xF2); emit_b(c, 0x5C); emit_b(c, 0xCA); /* vsubss xmm1, xmm1, xmm2 */
        emit_b(c, 0xC4); emit_b(c, 0xE2); emit_b(c, 0x71); emit_b(c, 0xB9); emit_b(c, 0xC1); /* vfmadd231ss xmm0, xmm1, xmm1 */
    } else {
        emit_b(c, 0xC5); emit_b(c, 0xF2); emit_b(c, 0x5C); emit_b(c, 0xCA); /* vsubss xmm1, xmm1, xmm2 */
        emit_b(c, 0xC5); emit_b(c, 0xFA); emit_b(c, 0x58); emit_b(c, 0xC1); /* vaddss xmm0, xmm0, xmm1 */
    }
    emit_b(c, 0x49); emit_b(c, 0xFF); emit_b(c, 0xC1); /* inc r9 */
    emit_b(c, 0xE9); emit_u32(c, (uint32_t)(int32_t)(d_loop - (c->text_len + 4)));

    patch_i32(c, j_d_done, (int32_t)(c->text_len - (j_d_done + 4)));
    /* M[i*N + j] = xmm0 */
    emit_b(c, 0x4C); emit_b(c, 0x89); emit_b(c, 0xF8);
    emit_b(c, 0x49); emit_b(c, 0x0F); emit_b(c, 0xAF); emit_b(c, 0xC5);
    emit_b(c, 0x4C); emit_b(c, 0x01); emit_b(c, 0xC0);
    emit_b(c, 0xC5); emit_b(c, 0xFA); emit_b(c, 0x11); emit_b(c, 0x04); emit_b(c, 0x83);
    /* Mirror M[j*N + i] = +/-xmm0 */
    if (antisym) {
        emit_b(c, 0xC5); emit_b(c, 0xF8); emit_b(c, 0x57); emit_b(c, 0xC3); /* vxorps xmm0, xmm0, xmm3 */
    }
    emit_b(c, 0x4C); emit_b(c, 0x89); emit_b(c, 0xC0);
    emit_b(c, 0x49); emit_b(c, 0x0F); emit_b(c, 0xAF); emit_b(c, 0xC5);
    emit_b(c, 0x4C); emit_b(c, 0x01); emit_b(c, 0xF8);
    emit_b(c, 0xC5); emit_b(c, 0xFA); emit_b(c, 0x11); emit_b(c, 0x04); emit_b(c, 0x83);

    emit_b(c, 0x49); emit_b(c, 0xFF); emit_b(c, 0xC0); /* inc r8 */
    emit_b(c, 0xE9); emit_u32(c, (uint32_t)(int32_t)(j_loop - (c->text_len + 4)));

    patch_i32(c, j_next_i, (int32_t)(c->text_len - (j_next_i + 4)));
    emit_b(c, 0x49); emit_b(c, 0xFF); emit_b(c, 0xC7); /* inc r15 */
    emit_b(c, 0xE9); emit_u32(c, (uint32_t)(int32_t)(i_loop - (c->text_len + 4)));

    patch_i32(c, j_done, (int32_t)(c->text_len - (j_done + 4)));
    emit_b(c, 0x31); emit_b(c, 0xC0);
    emit_b(c, 0x41); emit_b(c, 0x5F);
    emit_b(c, 0x41); emit_b(c, 0x5E);
    emit_b(c, 0x41); emit_b(c, 0x5D);
    emit_b(c, 0x41); emit_b(c, 0x5C);
    emit_b(c, 0x5B);
    emit_ret_or_thunk(c);
    c->funcs[fidx].size = c->text_len - fstart;
}

/* Native Differentiable Semiring Contraction (Reverse-Mode Adjoint):
 *   contract_grad name(dA, dB, dC, A, B) : (sum|min|max, mul|add)
 * Callable as: name(dA, dB, dC, A, B, M, N, K) -> i64
 *   (sum, mul): exact dA = dC @ B^T, dB = A^T @ dC via FMA
 *   (min, add) / (max, add): exact tropical argmin/argmax subgradient routing! */
static void parse_contract_grad(UComp *c) {
    char name[64], oplus[32], otimes[32];
    if (c->cur.kind != UTOK_IDENT) { u_err(c, "expected contract_grad name"); return; }
    copy_str64(name, c->cur.text);
    next_tok(c);
    expect_tok(c, UTOK_LPAREN, "expected '('");
    for (int p = 0; p < 5; p++) {
        if (c->cur.kind != UTOK_IDENT) { u_err(c, "expected parameter name in contract_grad"); return; }
        next_tok(c);
        if (p < 4) expect_tok(c, UTOK_COMMA, "expected ','");
    }
    expect_tok(c, UTOK_RPAREN, "expected ')'");
    expect_tok(c, UTOK_COLON, "expected ':'");
    expect_tok(c, UTOK_LPAREN, "expected '('");
    if (c->cur.kind != UTOK_IDENT) { u_err(c, "expected semiring add op"); return; }
    snprintf(oplus, sizeof(oplus), "%s", c->cur.text);
    next_tok(c);
    expect_tok(c, UTOK_COMMA, "expected ','");
    if (c->cur.kind != UTOK_IDENT) { u_err(c, "expected semiring mul op"); return; }
    snprintf(otimes, sizeof(otimes), "%s", c->cur.text);
    next_tok(c);
    expect_tok(c, UTOK_RPAREN, "expected ')'");

    int add_op = (strcmp(oplus, "sum") == 0) ? 0 : (strcmp(oplus, "min") == 0) ? 1 : (strcmp(oplus, "max") == 0) ? 2 : -1;
    int mul_op = (strcmp(otimes, "mul") == 0) ? 0 : (strcmp(otimes, "add") == 0) ? 1 : -1;
    if (add_op < 0 || mul_op < 0 || (add_op == 0 && mul_op != 0) || (add_op > 0 && mul_op != 1)) {
        u_err(c, "contract_grad supports (sum, mul), (min, add), and (max, add)");
        return;
    }

    while (c->text_len & 15) emit_b(c, 0x90);
    int fidx = find_or_add_func(c, name, false);
    if (fidx < 0) { u_err(c, "too many functions"); return; }
    size_t fstart = c->text_len;
    c->funcs[fidx].is_extern = false;
    c->funcs[fidx].offset = fstart;

    /* push rbp, rbx, r12, r13, r14, r15 (48B); sub rsp, 64 -> total 112B before ret addr */
    emit_b(c, 0x55); emit_b(c, 0x53);
    emit_b(c, 0x41); emit_b(c, 0x54); emit_b(c, 0x41); emit_b(c, 0x55);
    emit_b(c, 0x41); emit_b(c, 0x56); emit_b(c, 0x41); emit_b(c, 0x57);
    emit_b(c, 0x48); emit_b(c, 0x83); emit_b(c, 0xEC); emit_b(c, 64);

    /* Save args into [rsp+0..56]: dA=0, dB=8, dC=16, A=24, B=32, M=40, N=48, K=56 */
    emit_b(c, 0x48); emit_b(c, 0x89); emit_b(c, 0x7C); emit_b(c, 0x24); emit_b(c, 0);
    emit_b(c, 0x48); emit_b(c, 0x89); emit_b(c, 0x74); emit_b(c, 0x24); emit_b(c, 8);
    emit_b(c, 0x48); emit_b(c, 0x89); emit_b(c, 0x54); emit_b(c, 0x24); emit_b(c, 16);
    emit_b(c, 0x48); emit_b(c, 0x89); emit_b(c, 0x4C); emit_b(c, 0x24); emit_b(c, 24);
    emit_b(c, 0x4C); emit_b(c, 0x89); emit_b(c, 0x44); emit_b(c, 0x24); emit_b(c, 32);
    emit_b(c, 0x4C); emit_b(c, 0x89); emit_b(c, 0x4C); emit_b(c, 0x24); emit_b(c, 40);
    /* N = [rsp+120] -> [rsp+48]; K = [rsp+128] -> [rsp+56] */
    emit_b(c, 0x48); emit_b(c, 0x8B); emit_b(c, 0x44); emit_b(c, 0x24); emit_b(c, 120);
    emit_b(c, 0x48); emit_b(c, 0x89); emit_b(c, 0x44); emit_b(c, 0x24); emit_b(c, 48);
    emit_b(c, 0x48); emit_b(c, 0x8B); emit_b(c, 0x84); emit_b(c, 0x24); emit_u32(c, 128);
    emit_b(c, 0x48); emit_b(c, 0x89); emit_b(c, 0x44); emit_b(c, 0x24); emit_b(c, 56);

    /* Zero dA (M*K floats) */
    emit_b(c, 0x48); emit_b(c, 0x8B); emit_b(c, 0x44); emit_b(c, 0x24); emit_b(c, 40); /* rax = M */
    emit_b(c, 0x48); emit_b(c, 0x0F); emit_b(c, 0xAF); emit_b(c, 0x44); emit_b(c, 0x24); emit_b(c, 56); /* imul rax, K */
    emit_b(c, 0x48); emit_b(c, 0x8B); emit_b(c, 0x7C); emit_b(c, 0x24); emit_b(c, 0);  /* rdi = dA */
    emit_b(c, 0x31); emit_b(c, 0xC9); /* xor ecx, ecx */
    size_t za_l = c->text_len;
    emit_b(c, 0x48); emit_b(c, 0x39); emit_b(c, 0xC1); /* cmp rcx, rax */
    emit_b(c, 0x7D); size_t za_e = c->text_len; emit_b(c, 0);
    emit_b(c, 0xC7); emit_b(c, 0x04); emit_b(c, 0x8F); emit_u32(c, 0); /* mov dword [rdi+rcx*4], 0 */
    emit_b(c, 0x48); emit_b(c, 0xFF); emit_b(c, 0xC1);
    emit_b(c, 0xEB); emit_b(c, (uint8_t)(int8_t)(za_l - (c->text_len + 1)));
    c->text[za_e] = (uint8_t)(int8_t)(c->text_len - (za_e + 1));

    /* Zero dB (K*N floats) */
    emit_b(c, 0x48); emit_b(c, 0x8B); emit_b(c, 0x44); emit_b(c, 0x24); emit_b(c, 56); /* rax = K */
    emit_b(c, 0x48); emit_b(c, 0x0F); emit_b(c, 0xAF); emit_b(c, 0x44); emit_b(c, 0x24); emit_b(c, 48); /* imul rax, N */
    emit_b(c, 0x48); emit_b(c, 0x8B); emit_b(c, 0x7C); emit_b(c, 0x24); emit_b(c, 8);  /* rdi = dB */
    emit_b(c, 0x31); emit_b(c, 0xC9);
    size_t zb_l = c->text_len;
    emit_b(c, 0x48); emit_b(c, 0x39); emit_b(c, 0xC1);
    emit_b(c, 0x7D); size_t zb_e = c->text_len; emit_b(c, 0);
    emit_b(c, 0xC7); emit_b(c, 0x04); emit_b(c, 0x8F); emit_u32(c, 0);
    emit_b(c, 0x48); emit_b(c, 0xFF); emit_b(c, 0xC1);
    emit_b(c, 0xEB); emit_b(c, (uint8_t)(int8_t)(zb_l - (c->text_len + 1)));
    c->text[zb_e] = (uint8_t)(int8_t)(c->text_len - (zb_e + 1));

    /* Keep M=[rsp+40], rbx=N, rbp=K, r12=i, r13=j, r14=k */
    emit_b(c, 0x48); emit_b(c, 0x8B); emit_b(c, 0x5C); emit_b(c, 0x24); emit_b(c, 48); /* rbx = N */
    emit_b(c, 0x48); emit_b(c, 0x8B); emit_b(c, 0x6C); emit_b(c, 0x24); emit_b(c, 56); /* rbp = K */
    emit_b(c, 0x45); emit_b(c, 0x31); emit_b(c, 0xE4); /* xor r12d, r12d (i = 0) */

    size_t i_loop = c->text_len;
    emit_b(c, 0x4C); emit_b(c, 0x3B); emit_b(c, 0x64); emit_b(c, 0x24); emit_b(c, 40); /* cmp r12, M */
    emit_b(c, 0x0F); emit_b(c, 0x8D); size_t j_done = c->text_len; emit_u32(c, 0);

    emit_b(c, 0x45); emit_b(c, 0x31); emit_b(c, 0xED); /* xor r13d, r13d (j = 0) */
    size_t j_loop = c->text_len;
    emit_b(c, 0x49); emit_b(c, 0x39); emit_b(c, 0xDD); /* cmp r13, rbx (N) */
    emit_b(c, 0x0F); emit_b(c, 0x8D); size_t j_next_i = c->text_len; emit_u32(c, 0);

    /* Load dc = dC[i*N + j] into xmm0 */
    emit_b(c, 0x4C); emit_b(c, 0x89); emit_b(c, 0xE0); /* mov rax, r12 */
    emit_b(c, 0x48); emit_b(c, 0x0F); emit_b(c, 0xAF); emit_b(c, 0xC3); /* imul rax, rbx */
    emit_b(c, 0x4C); emit_b(c, 0x01); emit_b(c, 0xE8); /* add rax, r13 */
    emit_b(c, 0x48); emit_b(c, 0x8B); emit_b(c, 0x54); emit_b(c, 0x24); emit_b(c, 16); /* rdx = dC */
    emit_b(c, 0xC5); emit_b(c, 0xFA); emit_b(c, 0x10); emit_b(c, 0x04); emit_b(c, 0x82); /* vmovss xmm0, [rdx+rax*4] */

    if (add_op == 0) {
        /* (sum, mul): for k = 0..K-1: dA[i,k] += dc*B[k,j]; dB[k,j] += A[i,k]*dc */
        emit_b(c, 0x45); emit_b(c, 0x31); emit_b(c, 0xF6); /* xor r14d, r14d (k = 0) */
        size_t k_loop = c->text_len;
        emit_b(c, 0x49); emit_b(c, 0x39); emit_b(c, 0xEE); /* cmp r14, rbp (K) */
        emit_b(c, 0x0F); emit_b(c, 0x8D); size_t j_next_j = c->text_len; emit_u32(c, 0);

        /* r8 = i*K + k, r9 = k*N + j */
        emit_b(c, 0x4D); emit_b(c, 0x89); emit_b(c, 0xE0); /* mov r8, r12 */
        emit_b(c, 0x4C); emit_b(c, 0x0F); emit_b(c, 0xAF); emit_b(c, 0xC5); /* imul r8, rbp */
        emit_b(c, 0x4D); emit_b(c, 0x01); emit_b(c, 0xF0); /* add r8, r14 */
        emit_b(c, 0x4D); emit_b(c, 0x89); emit_b(c, 0xF1); /* mov r9, r14 */
        emit_b(c, 0x4C); emit_b(c, 0x0F); emit_b(c, 0xAF); emit_b(c, 0xCB); /* imul r9, rbx */
        emit_b(c, 0x4D); emit_b(c, 0x01); emit_b(c, 0xE9); /* add r9, r13 */

        /* dA[r8] += dc * B[r9] */
        emit_b(c, 0x48); emit_b(c, 0x8B); emit_b(c, 0x74); emit_b(c, 0x24); emit_b(c, 32); /* rsi = B */
        emit_b(c, 0x48); emit_b(c, 0x8B); emit_b(c, 0x7C); emit_b(c, 0x24); emit_b(c, 0);  /* rdi = dA */
        emit_b(c, 0xC4); emit_b(c, 0xA1); emit_b(c, 0x7A); emit_b(c, 0x10); emit_b(c, 0x0C); emit_b(c, 0x8E); /* vmovss xmm1, [rsi+r9*4] */
        emit_b(c, 0xC4); emit_b(c, 0xA1); emit_b(c, 0x7A); emit_b(c, 0x10); emit_b(c, 0x14); emit_b(c, 0x87); /* vmovss xmm2, [rdi+r8*4] */
        emit_b(c, 0xC4); emit_b(c, 0xE2); emit_b(c, 0x79); emit_b(c, 0xB9); emit_b(c, 0xD1); /* vfmadd231ss xmm2, xmm0, xmm1 */
        emit_b(c, 0xC4); emit_b(c, 0xA1); emit_b(c, 0x7A); emit_b(c, 0x11); emit_b(c, 0x14); emit_b(c, 0x87); /* vmovss [rdi+r8*4], xmm2 */

        /* dB[r9] += A[r8] * dc */
        emit_b(c, 0x48); emit_b(c, 0x8B); emit_b(c, 0x74); emit_b(c, 0x24); emit_b(c, 24); /* rsi = A */
        emit_b(c, 0x48); emit_b(c, 0x8B); emit_b(c, 0x7C); emit_b(c, 0x24); emit_b(c, 8);  /* rdi = dB */
        emit_b(c, 0xC4); emit_b(c, 0xA1); emit_b(c, 0x7A); emit_b(c, 0x10); emit_b(c, 0x0C); emit_b(c, 0x86); /* vmovss xmm1, [rsi+r8*4] */
        emit_b(c, 0xC4); emit_b(c, 0xA1); emit_b(c, 0x7A); emit_b(c, 0x10); emit_b(c, 0x14); emit_b(c, 0x8F); /* vmovss xmm2, [rdi+r9*4] */
        emit_b(c, 0xC4); emit_b(c, 0xE2); emit_b(c, 0x79); emit_b(c, 0xB9); emit_b(c, 0xD1); /* vfmadd231ss xmm2, xmm0, xmm1 */
        emit_b(c, 0xC4); emit_b(c, 0xA1); emit_b(c, 0x7A); emit_b(c, 0x11); emit_b(c, 0x14); emit_b(c, 0x8F); /* vmovss [rdi+r9*4], xmm2 */

        emit_b(c, 0x49); emit_b(c, 0xFF); emit_b(c, 0xC6); /* inc r14 */
        emit_b(c, 0xE9); emit_u32(c, (uint32_t)(int32_t)(k_loop - (c->text_len + 4)));
        patch_i32(c, j_next_j, (int32_t)(c->text_len - (j_next_j + 4)));
    } else {
        /* (min, add) / (max, add): find winning k* = argmin/argmax_k (A[i,k] + B[k,j]),
         * then route dA[i, k*] += dc and dB[k*, j] += dc! */
        uint32_t zbits = (add_op == 1) ? 0x7F800000u : 0xFF800000u;
        emit_b(c, 0xB8); emit_u32(c, zbits);
        emit_b(c, 0xC5); emit_b(c, 0xF9); emit_b(c, 0x6E); emit_b(c, 0xD8); /* vmovd xmm3, eax (best_val) */
        emit_b(c, 0x45); emit_b(c, 0x31); emit_b(c, 0xFF); /* xor r15d, r15d (best_k = 0) */
        emit_b(c, 0x45); emit_b(c, 0x31); emit_b(c, 0xF6); /* xor r14d, r14d (k = 0) */
        size_t k_loop = c->text_len;
        emit_b(c, 0x49); emit_b(c, 0x39); emit_b(c, 0xEE); /* cmp r14, rbp (K) */
        emit_b(c, 0x0F); emit_b(c, 0x8D); size_t j_k_done = c->text_len; emit_u32(c, 0);

        emit_b(c, 0x4D); emit_b(c, 0x89); emit_b(c, 0xE0);
        emit_b(c, 0x4C); emit_b(c, 0x0F); emit_b(c, 0xAF); emit_b(c, 0xC5);
        emit_b(c, 0x4D); emit_b(c, 0x01); emit_b(c, 0xF0); /* r8 = i*K + k */
        emit_b(c, 0x4D); emit_b(c, 0x89); emit_b(c, 0xF1);
        emit_b(c, 0x4C); emit_b(c, 0x0F); emit_b(c, 0xAF); emit_b(c, 0xCB);
        emit_b(c, 0x4D); emit_b(c, 0x01); emit_b(c, 0xE9); /* r9 = k*N + j */

        emit_b(c, 0x48); emit_b(c, 0x8B); emit_b(c, 0x74); emit_b(c, 0x24); emit_b(c, 24); /* rsi = A */
        emit_b(c, 0x48); emit_b(c, 0x8B); emit_b(c, 0x7C); emit_b(c, 0x24); emit_b(c, 32); /* rdi = B */
        emit_b(c, 0xC4); emit_b(c, 0xA1); emit_b(c, 0x7A); emit_b(c, 0x10); emit_b(c, 0x0C); emit_b(c, 0x86); /* xmm1 = A[r8] */
        emit_b(c, 0xC4); emit_b(c, 0xA1); emit_b(c, 0x7A); emit_b(c, 0x10); emit_b(c, 0x14); emit_b(c, 0x8F); /* xmm2 = B[r9] */
        emit_b(c, 0xC5); emit_b(c, 0xF2); emit_b(c, 0x58); emit_b(c, 0xCA); /* vaddss xmm1, xmm1, xmm2 */
        if (add_op == 1) {
            /* min: if (xmm3 <= xmm1) skip */
            emit_b(c, 0xC5); emit_b(c, 0xF8); emit_b(c, 0x2E); emit_b(c, 0xD9); /* vucomiss xmm3, xmm1 */
        } else {
            /* max: if (xmm1 <= xmm3) skip */
            emit_b(c, 0xC5); emit_b(c, 0xF8); emit_b(c, 0x2E); emit_b(c, 0xCB); /* vucomiss xmm1, xmm3 */
        }
        emit_b(c, 0x76); size_t j_skip = c->text_len; emit_b(c, 0); /* jbe skip */
        emit_b(c, 0xC5); emit_b(c, 0xF8); emit_b(c, 0x28); emit_b(c, 0xD9); /* vmovaps xmm3, xmm1 */
        emit_b(c, 0x4D); emit_b(c, 0x89); emit_b(c, 0xF7); /* mov r15, r14 (best_k = k) */
        c->text[j_skip] = (uint8_t)(int8_t)(c->text_len - (j_skip + 1));

        emit_b(c, 0x49); emit_b(c, 0xFF); emit_b(c, 0xC6); /* inc r14 */
        emit_b(c, 0xE9); emit_u32(c, (uint32_t)(int32_t)(k_loop - (c->text_len + 4)));
        patch_i32(c, j_k_done, (int32_t)(c->text_len - (j_k_done + 4)));

        /* Route dc (xmm0) to dA[i*K + best_k] and dB[best_k*N + j] */
        emit_b(c, 0x4D); emit_b(c, 0x89); emit_b(c, 0xE0);
        emit_b(c, 0x4C); emit_b(c, 0x0F); emit_b(c, 0xAF); emit_b(c, 0xC5);
        emit_b(c, 0x4D); emit_b(c, 0x01); emit_b(c, 0xF8); /* r8 = i*K + r15 */
        emit_b(c, 0x4D); emit_b(c, 0x89); emit_b(c, 0xF9);
        emit_b(c, 0x4C); emit_b(c, 0x0F); emit_b(c, 0xAF); emit_b(c, 0xCB);
        emit_b(c, 0x4D); emit_b(c, 0x01); emit_b(c, 0xE9); /* r9 = r15*N + j */

        emit_b(c, 0x48); emit_b(c, 0x8B); emit_b(c, 0x7C); emit_b(c, 0x24); emit_b(c, 0); /* rdi = dA */
        emit_b(c, 0xC4); emit_b(c, 0xA1); emit_b(c, 0x7A); emit_b(c, 0x10); emit_b(c, 0x14); emit_b(c, 0x87);
        emit_b(c, 0xC5); emit_b(c, 0xEA); emit_b(c, 0x58); emit_b(c, 0xD0); /* vaddss xmm2, xmm2, xmm0 */
        emit_b(c, 0xC4); emit_b(c, 0xA1); emit_b(c, 0x7A); emit_b(c, 0x11); emit_b(c, 0x14); emit_b(c, 0x87);

        emit_b(c, 0x48); emit_b(c, 0x8B); emit_b(c, 0x7C); emit_b(c, 0x24); emit_b(c, 8); /* rdi = dB */
        emit_b(c, 0xC4); emit_b(c, 0xA1); emit_b(c, 0x7A); emit_b(c, 0x10); emit_b(c, 0x14); emit_b(c, 0x8F);
        emit_b(c, 0xC5); emit_b(c, 0xEA); emit_b(c, 0x58); emit_b(c, 0xD0);
        emit_b(c, 0xC4); emit_b(c, 0xA1); emit_b(c, 0x7A); emit_b(c, 0x11); emit_b(c, 0x14); emit_b(c, 0x8F);
    }

    emit_b(c, 0x49); emit_b(c, 0xFF); emit_b(c, 0xC5); /* inc r13 (j++) */
    emit_b(c, 0xE9); emit_u32(c, (uint32_t)(int32_t)(j_loop - (c->text_len + 4)));

    patch_i32(c, j_next_i, (int32_t)(c->text_len - (j_next_i + 4)));
    emit_b(c, 0x49); emit_b(c, 0xFF); emit_b(c, 0xC4); /* inc r12 (i++) */
    emit_b(c, 0xE9); emit_u32(c, (uint32_t)(int32_t)(i_loop - (c->text_len + 4)));

    patch_i32(c, j_done, (int32_t)(c->text_len - (j_done + 4)));
    emit_b(c, 0x31); emit_b(c, 0xC0);
    emit_b(c, 0x48); emit_b(c, 0x83); emit_b(c, 0xC4); emit_b(c, 64);
    emit_b(c, 0x41); emit_b(c, 0x5F); emit_b(c, 0x41); emit_b(c, 0x5E);
    emit_b(c, 0x41); emit_b(c, 0x5D); emit_b(c, 0x41); emit_b(c, 0x5C);
    emit_b(c, 0x5B); emit_b(c, 0x5D);
    emit_ret_or_thunk(c);
    c->funcs[fidx].size = c->text_len - fstart;
}

static void parse_fn(UComp *c) {
    char name[64];
    int decl_line = c->cur.line;
    copy_str64(name, c->cur.text);
    /* sizeof/offsetof/spirv_ptr/spirv_len take type/plan names, so a function cannot stand in for them */
    if (strcmp(name, "sizeof") == 0 || strcmp(name, "offsetof") == 0 ||
        strcmp(name, "spirv_ptr") == 0 || strcmp(name, "spirv_len") == 0 ||
        strcmp(name, "shader_ptr") == 0 || strcmp(name, "shader_len") == 0) {
        u_errf(c, "'%s' is reserved and cannot name a function", name);
        return;
    }
    /* The compiler's own symbols (plan workers, runtime entry points) use this prefix */
    if (strncmp(name, "__lat_", 6) == 0) {
        u_errf(c, "function names starting with '__lat_' are reserved for the compiler ('%s')", name);
        return;
    }
    expect_tok(c, UTOK_IDENT, "expected function name");
    expect_tok(c, UTOK_LPAREN, "expected '('");

    /* Entries made by earlier calls or `extern fn` stay is_extern until a body is seen */
    int fidx = find_or_add_func(c, name, true);
    if (!c->funcs[fidx].is_extern) { u_errf(c, "duplicate definition of function '%s'", name); return; }
    if (c->func_sigs[fidx].declared) {
        if (c->func_sigs[fidx].link_name[0]) {
            u_errf(c, "function '%s' is declared extern with link name '%s' and cannot also be defined",
                   name, c->func_sigs[fidx].link_name);
        } else {
            u_errf(c, "function '%s' is declared extern and cannot also be defined", name);
        }
        return;
    }
    c->funcs[fidx].is_extern = false;
    c->funcs[fidx].offset = c->text_len;

    c->local_count = 0;
    c->stack_local_count = 0;
    c->push_depth = 0;
    c->fn_is_main = (strcmp(name, "main") == 0);

    char param_names[16][64];
    int param_structs[16];
    int param_count = 0;
    c->var_count = 0;
    c->visible_count = 0;
    while (c->cur.kind != UTOK_RPAREN && c->cur.kind != UTOK_EOF && !c->err) {
        if (param_count >= 16) { u_err(c, "function exceeds maximum parameter count (16)"); return; }
        copy_str64(param_names[param_count], c->cur.text);
        expect_tok(c, UTOK_IDENT, "expected param name");
        for (int i = 0; i < param_count; i++) {
            if (strcmp(param_names[i], param_names[param_count]) == 0) {
                u_errf(c, "duplicate parameter '%s' in function '%s'", param_names[i], name);
            }
        }
        int sidx = -1;
        UValKind declared = VK_RAW; /* an untyped parameter holds whatever the caller passed */
        if (c->cur.kind == UTOK_COLON) {
            next_tok(c);
            scalar_annotation_kind(c->cur.text, &declared);
            sidx = parse_type_annotation(c);
        }
        int var = new_var_info(c, param_names[param_count], 0);
        annotate_var(&c->vars[var], sidx, declared, VK_RAW);
        push_visible_var(c, var);
        param_structs[param_count] = sidx;
        param_count++;
        if (c->cur.kind == UTOK_COMMA) next_tok(c);
        else if (c->cur.kind != UTOK_RPAREN) { u_err(c, "expected ',' or ')' after parameter"); return; }
    }
    expect_tok(c, UTOK_RPAREN, "expected ')'");
    /* The IR attempt below resets c->err, so header errors must stop here */
    if (c->err) return;

    infer_var_kinds(c, param_count);

    /* Route eligible Plane-0 functions through the optimizing IR + linear-scan regalloc backend */
    P0Func *p0_fn = try_lower_fn_to_p0(c, name, fidx, decl_line, param_names, param_structs, param_count);
    if (p0_fn) {
        p0_mod_add(&c->p0_mod, p0_fn);
        return;
    }
    if (c->fn_is_gpu) {
        u_errf(c, "@gpu fn '%s' contains an expression or statement not supported by PTX IR", name);
        return;
    }

    /* Credit the prologue to this function's line, not the previous function's last statement. */
    append_line_entry(c, c->text_len, decl_line, c->cur_file_index);

    /* Pre-scan body to pick optimal register pool & minimal prologue! */
    bool is_leaf = false, has_stack_buf = false, has_cf = false;
    int let_count = 0;
    prescan_fn_body(c, &is_leaf, &let_count, &has_stack_buf, &has_cf);
    c->fn_return_count = 0;
    c->fn_last_ret_off = 0;
    int reloc_start = c->reloc_count;
    int est_locals = param_count + let_count;
    c->fn_is_leaf = is_leaf;
    if (is_leaf) {
        int need = est_locals > 6 ? (est_locals - 6) : 0;
        if (need > 5) need = 5;
        c->fn_callee_saved = need;
        c->fn_no_frame = (need == 0 && !has_stack_buf && est_locals <= 6 && param_count <= 6);
    } else {
        int need = est_locals > 5 ? 5 : est_locals;
        c->fn_callee_saved = need;
        c->fn_no_frame = false;
    }

    for (int i = 0; i < param_count; i++) {
        add_local(c, param_names[i], param_structs[i]);
    }
    reset_visible_vars(c, param_count);

    /* Emit minimal prologue: pure leaf with <=6 locals gets ZERO prologue instructions! */
    size_t frame_patch = 0;
    int frame_alloc_op = -1;
    if (c->fn_no_frame) {
        /* nothing: rsp stays at the return address */
    } else if (c->win64) {
        frame_patch = emit_win64_prologue(c, &frame_alloc_op);
    } else {
        emit_b(c, 0x55);                                  /* push rbp */
        note_unwind(c, LAT_UNWIND_PUSH, GPR_RBP, 0);
        emit_b(c, 0x48); emit_b(c, 0x89); emit_b(c, 0xE5);/* mov rbp, rsp */
        note_unwind(c, LAT_UNWIND_SET_FRAME, GPR_RBP, 0);
        for (int i = 0; i < c->fn_callee_saved; i++) {
            int r = PINNED_LOCAL_REGS[i];
            if (r >= 8) emit_b(c, 0x41);
            emit_b(c, (uint8_t)(0x50 + (r & 7)));
            note_unwind(c, LAT_UNWIND_PUSH, r, 0);
        }
        emit_b(c, 0x48); emit_b(c, 0x81); emit_b(c, 0xEC);/* sub rsp, frame_size */
        frame_patch = c->text_len;
        emit_u32(c, 0);
        frame_alloc_op = note_unwind(c, LAT_UNWIND_ALLOC, GPR_RSP, 0);
    }

    /* Move incoming parameters into their assigned regs or stack slots
     * (in leaf mode, params 0,1,4,5 are ALREADY in rdi,rsi,r8,r9 -> emit_mov_rr is a no-op!) */
    const int sysv_arg_regs[6] = { GPR_RDI, GPR_RSI, GPR_RDX, GPR_RCX, GPR_R8, GPR_R9 };
    const int win_arg_regs[4]  = { GPR_RCX, GPR_RDX, GPR_R8, GPR_R9 };
    int reg_limit = c->win64 ? 4 : 6;
    for (int i = 0; i < param_count; i++) {
        if (i < reg_limit) {
            int areg = c->win64 ? win_arg_regs[i] : sysv_arg_regs[i];
            if (c->locals[i].reg >= 0) {
                emit_mov_rr(c, c->locals[i].reg, areg);
            } else {
                int32_t off = local_rbp_offset(c, c->locals[i].slot);
                emit_rex(c, 1, areg >> 3, 0, 0);
                emit_b(c, 0x89);
                emit_b(c, (uint8_t)(0x85 | ((areg & 7) << 3)));
                emit_u32(c, (uint32_t)off);
            }
        } else {
            int32_t src_off = c->win64 ? (48 + (i - 4) * 8) : (16 + (i - 6) * 8);
            emit_b(c, 0x48); emit_b(c, 0x8B); emit_b(c, 0x85); emit_u32(c, (uint32_t)src_off);
            emit_store_local(c, i);
        }
    }

    parse_block(c);

    size_t body_end = c->text_len;
    if (c->fn_no_frame && !c->return_thunk && !has_cf && param_count <= 4 && c->reloc_count == reloc_start &&
        c->fn_return_count == 1 && c->fn_last_ret_off == body_end - 1 &&
        (body_end - 1 - c->funcs[fidx].offset) <= 64) {
        c->func_sigs[fidx].can_inline = true;
        c->func_sigs[fidx].inline_off = c->funcs[fidx].offset;
        c->func_sigs[fidx].inline_len = (body_end - 1) - c->funcs[fidx].offset;
        c->func_sigs[fidx].inline_nargs = param_count;
    }

    emit_b(c, 0x31); emit_b(c, 0xC0);
    emit_epilogue(c);

    if (!c->fn_no_frame) {
        int32_t raw_bytes = c->stack_local_count * 8;
        int32_t frame_sz = (raw_bytes + 15) & ~15;
        /* SysV pushed the callee-saved registers, so an odd count needs 8 bytes of padding
         * to keep rsp 16-byte aligned; the Win64 prologue reserves them 16-byte rounded. */
        int32_t need_mod = (!c->win64 && (c->fn_callee_saved & 1)) ? 8 : 0;
        if ((frame_sz & 15) != need_mod) frame_sz += 8;
        patch_i32(c, frame_patch, frame_sz);
        c->unwind_ops[frame_alloc_op].value = frame_sz;
    }

    c->funcs[fidx].size = c->text_len - c->funcs[fidx].offset;
}

/* Capture raw balanced-brace block for Plane 1/2 (`table`, `kernel`, `plan`) */
static void capture_plane12_item(UComp *c, size_t kw_start, int kw_line) {
    /* Advance until matching '}' */
    while (c->cur.kind != UTOK_LBRACE && c->cur.kind != UTOK_EOF) next_tok(c);
    if (c->cur.kind == UTOK_LBRACE) {
        int depth = 1;
        next_tok(c);
        while (depth > 0 && c->cur.kind != UTOK_EOF) {
            if (c->cur.kind == UTOK_LBRACE) depth++;
            else if (c->cur.kind == UTOK_RBRACE) depth--;
            next_tok(c);
        }
    }
    /* c->pos is now just past the token AFTER '}'; find the closing '}' before c->pos */
    size_t end = c->pos;
    /* Trim back to the last '}' */
    while (end > kw_start && c->src[end - 1] != '}') end--;
    size_t line_start = kw_start;
    while (line_start > 0 && c->src[line_start - 1] != '\n') line_start--;
    append_plane12(c, c->src + kw_start, end - kw_start, kw_line, kw_start - line_start);
}

/* Do two declarations of one extern fn disagree on anything a call depends on? */
static bool extern_sigs_conflict(const UFuncSig *a, const UFuncSig *b) {
    if (a->param_count != b->param_count || a->is_variadic != b->is_variadic ||
        a->ret_kind != b->ret_kind || a->ret_width != b->ret_width) {
        return true;
    }
    return memcmp(a->param_kinds, b->param_kinds, (size_t)a->param_count * sizeof(UArgKind)) != 0;
}

/* Would a call compiled without this signature (plain i64 args/return) be wrong? */
static bool sig_changes_call_abi(const UFuncSig *sig) {
    if (sig->ret_kind != UARG_I64 || sig->ret_width != URET_FULL) return true;
    for (int i = 0; i < sig->param_count; i++) {
        if (sig->param_kinds[i] != UARG_I64) return true;
    }
    return false;
}

/* An unrecognised type would silently be passed as a plain i64. During prescan,
 * structs from imports or later in the file are not registered yet; defer unknown
 * identifier validation to the main pass (struct params still pass as plain i64 ptrs). */
static void require_extern_type_name(UComp *c, bool prescan) {
    static const char *const NAMES[] = {
        "i8", "u8", "i16", "u16", "i32", "u32", "i64", "u64", "bool", "ptr", "void",
        "f32", "f64", "val_f32x2", "val_f32x4", "val_i64x2",
    };
    for (size_t i = 0; i < sizeof(NAMES) / sizeof(NAMES[0]); i++) {
        if (strcmp(c->cur.text, NAMES[i]) == 0) return;
    }
    if (find_struct(c, c->cur.text) >= 0) return;
    if (prescan && c->cur.kind == UTOK_IDENT) return;
    u_errf(c, "unknown type name '%s' in extern fn declaration", c->cur.text);
}

/* Parse the string after `link`: the object-file symbol an extern binds to (C's
 * `__asm__("sym")`). Only symbol characters are accepted, since the name goes verbatim
 * into ELF/COFF/Mach-O symbol tables. */
static void parse_link_name(UComp *c, const char *decl_name, char out[64]) {
    if (c->cur.kind != UTOK_STR) { u_errf(c, "expected a string symbol name after 'link' on '%s'", decl_name); return; }
    const char *sym = c->cur.text;
    size_t len = strlen(sym);
    if (len == 0 || len > 63) {
        u_errf(c, "link name of '%s' must be 1 to 63 characters", decl_name);
        return;
    }
    for (size_t i = 0; i < len; i++) {
        unsigned char ch = (unsigned char)sym[i];
        if (!isalnum(ch) && ch != '_' && ch != '.' && ch != '$' && ch != '@') {
            u_errf(c, "link name '%s' of '%s' contains a character that is not allowed in a symbol", sym, decl_name);
            return;
        }
    }
    memcpy(out, sym, len + 1);
    next_tok(c);
}

/* Record the link name of extern entry funcs[fidx], or report a conflicting earlier declaration */
static void set_extern_link_name(UComp *c, int fidx, const char *link_name, bool first_declaration) {
    UFuncSig *sig = &c->func_sigs[fidx];
    if (!first_declaration) {
        if (strcmp(sig->link_name, link_name) != 0) {
            u_errf(c, "extern '%s' redeclared with a different link name ('%s' vs '%s')",
                   c->funcs[fidx].name, sig->link_name[0] ? sig->link_name : c->funcs[fidx].name,
                   link_name[0] ? link_name : c->funcs[fidx].name);
        }
        return;
    }
    if (link_name[0] && !c->funcs[fidx].is_extern) {
        u_errf(c, "'%s' is defined in this program and cannot also be an extern with link name '%s'",
               c->funcs[fidx].name, link_name);
        return;
    }
    copy_str64(sig->link_name, link_name);
}

/* Parse `NAME(params) [-> type] [link "sym"]` after `extern fn` and record the signature.
 * Runs twice per declaration (prescan_extern_fn_decls, then the main pass); the
 * second run validates deferred struct names and re-checks that the declaration agrees. */
static void parse_extern_fn_decl(UComp *c, bool prescan) {
    char name[64];
    copy_str64(name, c->cur.text);
    expect_tok(c, UTOK_IDENT, "expected extern fn name");
    expect_tok(c, UTOK_LPAREN, "expected '('");
    UFuncSig sig;
    memset(&sig, 0, sizeof(sig));
    bool saw_types = false;
    int declared_params = 0;
    while (c->cur.kind != UTOK_RPAREN && c->cur.kind != UTOK_EOF) {
        if (c->cur.kind == UTOK_DOT) {
            /* Variadic '...' */
            while (c->cur.kind == UTOK_DOT) next_tok(c);
            sig.is_variadic = true;
            break;
        }
        next_tok(c); /* param name */
        UArgKind ak = UARG_I64;
        if (c->cur.kind == UTOK_COLON) {
            saw_types = true;
            next_tok(c);
            require_extern_type_name(c, prescan);
            if (strcmp(c->cur.text, "f32") == 0) ak = UARG_F32;
            else if (strcmp(c->cur.text, "f64") == 0) ak = UARG_F64;
            else if (strcmp(c->cur.text, "val_f32x2") == 0) ak = UARG_VAL_F32X2;
            else if (strcmp(c->cur.text, "val_f32x4") == 0) ak = UARG_VAL_F32X4;
            else if (strcmp(c->cur.text, "val_i64x2") == 0) ak = UARG_VAL_I64X2;
            next_tok(c);
        }
        if (declared_params < U_MAX_EXTERN_PARAMS) sig.param_kinds[declared_params] = ak;
        declared_params++;
        if (c->cur.kind == UTOK_COMMA) next_tok(c);
        else if (c->cur.kind != UTOK_RPAREN) { u_err(c, "expected ',' or ')' after parameter"); return; }
    }
    expect_tok(c, UTOK_RPAREN, "expected ')'");
    if (c->cur.kind == UTOK_ARROW) {
        saw_types = true;
        next_tok(c);
        require_extern_type_name(c, prescan);
        if (strcmp(c->cur.text, "val_f32x2") == 0 || strcmp(c->cur.text, "val_f32x4") == 0 ||
            strcmp(c->cur.text, "val_i64x2") == 0 || find_struct(c, c->cur.text) >= 0) {
            u_errf(c, "aggregate return type '%s' is not supported in extern fn declaration", c->cur.text);
        } else if (strcmp(c->cur.text, "f32") == 0) sig.ret_kind = UARG_F32;
        else if (strcmp(c->cur.text, "f64") == 0) sig.ret_kind = UARG_F64;
        else sig.ret_width = parse_ret_width(c->cur.text);
        next_tok(c);
    }
    char link_name[64] = "";
    if (accept_kw(c, "link")) parse_link_name(c, name, link_name);
    if (c->err) return;
    /* Typed signatures drive the arity check and per-slot marshaling, so they cannot
     * be truncated; untyped ones only ever pass plain i64s. */
    if (saw_types && declared_params > U_MAX_EXTERN_PARAMS) {
        u_errf(c, "typed extern fn '%s' has more than %d parameters", name, U_MAX_EXTERN_PARAMS);
        return;
    }
    sig.param_count = declared_params < U_MAX_EXTERN_PARAMS ? declared_params : U_MAX_EXTERN_PARAMS;
    sig.has_sig = saw_types;

    int fidx = find_or_add_func(c, name, true);
    if (!c->funcs[fidx].is_extern) {
        u_errf(c, "function '%s' is defined in this program and cannot also be declared extern", name);
        return;
    }
    UFuncSig *known = &c->func_sigs[fidx];
    set_extern_link_name(c, fidx, link_name, !known->declared);
    if (known->declared) {
        if (extern_sigs_conflict(known, &sig)) {
            u_errf(c, "extern fn '%s' redeclared with a different signature", name);
        }
        return;
    }
    /* Only reachable when the call sits in an earlier file than the declaration */
    if (known->called && sig_changes_call_abi(&sig)) {
        u_errf(c, "extern fn '%s' declared after its first call; declare (or import) it before use", name);
        return;
    }
    memcpy(known->param_kinds, sig.param_kinds, sizeof(sig.param_kinds));
    known->param_count = sig.param_count;
    known->has_sig = sig.has_sig;
    known->is_variadic = sig.is_variadic;
    known->ret_kind = sig.ret_kind;
    known->ret_width = sig.ret_width;
    known->declared = true;
}

/* Register every top-level `extern fn` of the current file before any of its
 * functions is compiled, so a call that precedes the declaration in the file still
 * gets the declared ABI. */
static void prescan_extern_fn_decls(UComp *c) {
    size_t sp = c->pos; int sl = c->line; UToken st = c->cur;
    int depth = 0;
    while (c->cur.kind != UTOK_EOF && !c->err) {
        if (c->cur.kind == UTOK_LBRACE) {
            depth++;
        } else if (c->cur.kind == UTOK_RBRACE) {
            depth--;
        } else if (depth == 0 && c->cur.kind == UTOK_IDENT && strcmp(c->cur.text, "extern") == 0) {
            next_tok(c);
            if (accept_kw(c, "fn")) parse_extern_fn_decl(c, true);
            continue;
        }
        next_tok(c);
    }
    c->pos = sp; c->line = sl; c->cur = st;
}

/* Record `path` as imported; false if it already was */
static bool remember_import(UComp *c, const char *path) {
    char resolved[PATH_MAX];
    if (!realpath(path, resolved)) {
        snprintf(resolved, sizeof(resolved), "%s", path);
    }
    for (int i = 0; i < c->import_count; i++) {
        if (strcmp(c->imported[i], resolved) == 0) return false;
    }
    if (c->import_count >= c->import_cap) {
        c->import_cap = c->import_cap ? c->import_cap * 2 : 32;
        c->imported = (char (*)[PATH_MAX])realloc(c->imported, (size_t)c->import_cap * PATH_MAX);
    }
    snprintf(c->imported[c->import_count++], PATH_MAX, "%s", resolved);
    return true;
}

/* Relative imports resolve against the importing file's directory; absolute ones are
 * used as given. */
static void resolve_import_path(const char *importer, const char *rel, char *out, size_t cap) {
    char dir_copy[PATH_MAX];
    snprintf(dir_copy, sizeof(dir_copy), "%s", importer);
    if (rel[0] == '/') snprintf(out, cap, "%s", rel);
    else snprintf(out, cap, "%s/%s", dirname(dir_copy), rel);
}

/* The file's text in .lat syntax (.lats is lowered), or NULL after reporting why */
static char *load_lat_source(const char *path) {
    char *src = lat_read_source_file(path);
    if (!src) return NULL;


    /* Unified .lats S-expression frontend (Plane 0 + Plane 1/2 + compile-time defmacro) */
    size_t plen = strlen(path);
    if (plen >= 5 && strcmp(path + plen - 5, ".lats") == 0) {
        char *lat_src = NULL;
        if (!lat_lower_lats_source(src, path, &lat_src)) {
            free(src);
            return NULL;
        }
        free(src);
        src = lat_src;
    }

    return src;
}

static UUserFn *add_user_fn(UComp *c, const char *name, bool is_gpu, bool is_system) {
    if (c->user_fn_count >= c->user_fn_cap) {
        c->user_fn_cap = c->user_fn_cap ? c->user_fn_cap * 2 : 128;
        c->user_fns = (UUserFn *)realloc(c->user_fns, (size_t)c->user_fn_cap * sizeof(UUserFn));
    }
    UUserFn *fn = &c->user_fns[c->user_fn_count++];
    memset(fn, 0, sizeof(*fn));
    copy_str64(fn->name, name);
    fn->is_gpu = is_gpu;
    fn->is_system = is_system;
    return fn;
}

/*
 * Collect every `fn` of a file and its imports before compiling anything, so that a call
 * placed before the definition is still arity-checked and still prefers the program's
 * function over a builtin of the same name.
 */
static bool collect_user_fns(UComp *c, const char *path) {
    if (!remember_import(c, path)) return true;
    char *src = load_lat_source(path);
    if (!src) return false;

    const char *prev_src = c->src;
    size_t prev_pos = c->pos;
    int prev_line = c->line;
    UToken prev_tok = c->cur;
    char prev_file[512];
    memcpy(prev_file, c->cur_file, sizeof(prev_file));
    c->src = src;
    c->pos = 0;
    c->line = 1;
    snprintf(c->cur_file, sizeof(c->cur_file), "%s", path);
    next_tok(c);

    int depth = 0;
    bool ok = true;
    bool after_gpu_attr = false; /* the previous tokens were `@gpu` */
    bool after_system_attr = false; /* the previous tokens were `@system` */
    while (ok && c->cur.kind != UTOK_EOF && !c->err) {
        if (depth == 0 && c->cur.kind == UTOK_AT) {
            next_tok(c);
            after_gpu_attr = accept_kw(c, "gpu");
            after_system_attr = !after_gpu_attr && accept_kw(c, "system");
            continue;
        }
        bool is_gpu = after_gpu_attr;
        bool is_system = after_system_attr;
        after_gpu_attr = false;
        after_system_attr = false;
        if (c->cur.kind == UTOK_LBRACE) depth++;
        else if (c->cur.kind == UTOK_RBRACE) depth--;
        else if (depth == 0 && accept_kw(c, "import")) {
            if (c->cur.kind == UTOK_STR) {
                char full[PATH_MAX];
                resolve_import_path(path, c->cur.text, full, sizeof(full));
                next_tok(c);
                ok = collect_user_fns(c, full);
            }
            continue;
        } else if (depth == 0 && accept_kw(c, "extern")) {
            if (accept_kw(c, "fn")) next_tok(c); /* a declaration, not a definition */
            continue;
        } else if (depth == 0 && accept_kw(c, "fn")) {
            char name[64];
            copy_str64(name, c->cur.text);
            next_tok(c);
            if (c->cur.kind == UTOK_LPAREN) next_tok(c);
            UUserFn *fn = add_user_fn(c, name, is_gpu, is_system);
            while (c->cur.kind != UTOK_RPAREN && c->cur.kind != UTOK_LBRACE && c->cur.kind != UTOK_EOF) {
                next_tok(c); /* name */
                /* Call sites convert arguments for f32/f64 parameters */
                UValKind kind = VK_RAW;
                if (c->cur.kind == UTOK_COLON) {
                    next_tok(c);
                    if (scalar_annotation_kind(c->cur.text, &kind)) {
                        if (!is_float_kind(kind)) kind = VK_RAW;
                    } else if (fn->param_count < 16) {
                        copy_str64(fn->param_struct[fn->param_count], c->cur.text);
                    }
                    next_tok(c);
                }
                if (fn->param_count < 16) fn->param_kinds[fn->param_count] = kind;
                if (c->cur.kind == UTOK_COMMA) next_tok(c);
                fn->param_count++;
            }
            continue;
        }
        next_tok(c);
    }

    ok = ok && !c->err;
    free(src);
    c->src = prev_src;
    c->pos = prev_pos;
    c->line = prev_line;
    c->cur = prev_tok;
    memcpy(c->cur_file, prev_file, sizeof(prev_file));
    return ok;
}

static bool parse_file_into(UComp *c, const char *path) {
    if (!remember_import(c, path)) return true; /* already imported */
    char *src = load_lat_source(path);
    if (!src) return false;

    /* Save outer parser state for nested imports */
    const char *prev_src = c->src;
    size_t prev_pos = c->pos;
    int prev_line = c->line;
    UToken prev_tok = c->cur;
    char prev_file[512];
    memcpy(prev_file, c->cur_file, sizeof(prev_file));
    int prev_file_index = c->cur_file_index;
    c->cur_file_index = c->import_count - 1;

    c->src = src;
    c->pos = 0;
    c->line = 1;
    snprintf(c->cur_file, sizeof(c->cur_file), "%s", path);
    next_tok(c);
    prescan_extern_fn_decls(c);

    while (c->cur.kind != UTOK_EOF && !c->err) {
        size_t item_start = c->pos;
        int item_line = c->cur.line;
        if (c->cur.kind == UTOK_IDENT) {
            /* Walk back to the start of the current identifier in src */
            size_t tlen = strlen(c->cur.text);
            if (item_start >= tlen) item_start -= tlen;
        }

        if (accept_kw(c, "import")) {
            if (c->cur.kind != UTOK_STR) { u_err(c, "expected string path after import"); break; }
            char rel[256];
            snprintf(rel, sizeof(rel), "%s", c->cur.text);
            next_tok(c);

            char full[PATH_MAX];
            resolve_import_path(path, rel, full, sizeof(full));
            if (!parse_file_into(c, full)) { c->err = true; break; }
        } else if (accept_kw(c, "const")) {
            char cname[64];
            copy_str64(cname, c->cur.text);
            expect_tok(c, UTOK_IDENT, "expected const name");
            expect_tok(c, UTOK_EQ, "expected '='");
            bool neg = false;
            if (c->cur.kind == UTOK_MINUS) { neg = true; next_tok(c); }
            int64_t val = apply_literal_sign(c->cur.ival, neg);
            bool is_hex = c->cur.is_hex;
            expect_tok(c, UTOK_INT, "expected int constant");
            add_const_entry(c, cname, val, is_hex);
        } else if (accept_kw(c, "struct")) {
            parse_struct_def(c);
        } else if (accept_kw(c, "global")) {
            char gname[64];
            copy_str64(gname, c->cur.text);
            expect_tok(c, UTOK_IDENT, "expected global name");
            size_t gsz = 8;
            int g_sidx = -1, g_esz = 8;
            if (c->cur.kind == UTOK_COLON) {
                /* Typed global struct: `global SRV_ENG: StrataEngine`! */
                next_tok(c);
                g_sidx = find_struct(c, c->cur.text);
                if (g_sidx < 0) { u_err(c, "unknown struct in global declaration"); break; }
                if (!global_size_is_valid(c, c->structs[g_sidx].total_size)) break;
                gsz = (size_t)c->structs[g_sidx].total_size;
                next_tok(c);
            } else {
                expect_tok(c, UTOK_LBRACK, "expected '[' or ':'");
                int64_t declared_size = parse_const_size(c);
                if (!global_size_is_valid(c, declared_size)) break;
                gsz = (size_t)declared_size;
                expect_tok(c, UTOK_RBRACK, "expected ']'");
            }
            c->bss_len = (c->bss_len + 15) & ~(size_t)15;
            add_global_entry(c, gname, c->bss_len, gsz, false, g_esz, g_sidx);
            c->bss_len += gsz;
        } else if (accept_kw(c, "rodata_u32") || accept_kw(c, "rodata_u8")) {
            bool is_u32 = (c->src[item_start + 7] == 'u' && c->src[item_start + 8] == '3');
            char rname[64];
            copy_str64(rname, c->cur.text);
            expect_tok(c, UTOK_IDENT, "expected rodata array name");
            expect_tok(c, UTOK_EQ, "expected '='");
            expect_tok(c, UTOK_LBRACK, "expected '['");
            uint8_t *tmp = NULL;
            size_t tlen = 0, tcap = 0;
            while (c->cur.kind != UTOK_RBRACK && c->cur.kind != UTOK_EOF && !c->err) {
                bool neg = false;
                if (c->cur.kind == UTOK_MINUS) { neg = true; next_tok(c); }
                int64_t v = apply_literal_sign(c->cur.ival, neg);
                expect_tok(c, UTOK_INT, "expected int element in rodata array");
                int64_t max = is_u32 ? 0xFFFFFFFFLL : 0xFF;
                if (v < 0 || v > max) {
                    u_errf(c, "rodata_%s element %lld out of range (0..%lld)", is_u32 ? "u32" : "u8",
                           (long long)v, (long long)max);
                    break;
                }
                size_t esz = is_u32 ? 4 : 1;
                if (tlen + esz > tcap) {
                    tcap = tcap ? tcap * 2 : 256;
                    tmp = (uint8_t *)realloc(tmp, tcap);
                }
                if (is_u32) {
                    uint32_t u = (uint32_t)v;
                    memcpy(tmp + tlen, &u, 4);
                } else {
                    tmp[tlen] = (uint8_t)v;
                }
                tlen += esz;
                if (c->cur.kind == UTOK_COMMA) next_tok(c);
            }
            expect_tok(c, UTOK_RBRACK, "expected ']'");
            size_t ro_off = add_rodata_bytes(c, tmp, tlen, 16);
            add_global_entry(c, rname, ro_off, tlen, true, is_u32 ? 4 : 1, -1);
            free(tmp);
        } else if (accept_kw(c, "enum")) {
            /* enum Name { A = 0, B, C } -> registers integer constants */
            expect_tok(c, UTOK_IDENT, "expected enum name");
            expect_tok(c, UTOK_LBRACE, "expected '{'");
            int64_t next_val = 0;
            bool next_overflows = false; /* the previous member was INT64_MAX */
            while (c->cur.kind != UTOK_RBRACE && c->cur.kind != UTOK_EOF && !c->err) {
                char ename[64];
                copy_str64(ename, c->cur.text);
                expect_tok(c, UTOK_IDENT, "expected enum member name");
                bool is_hex = false;
                if (c->cur.kind == UTOK_EQ) {
                    next_tok(c);
                    bool neg = false;
                    if (c->cur.kind == UTOK_MINUS) { neg = true; next_tok(c); }
                    next_val = apply_literal_sign(c->cur.ival, neg);
                    is_hex = c->cur.is_hex;
                    expect_tok(c, UTOK_INT, "expected enum integer value");
                } else if (next_overflows) {
                    u_errf(c, "enum member '%s' would be past the largest i64 value", ename);
                    break;
                }
                add_const_entry(c, ename, next_val, is_hex);
                next_overflows = (next_val == INT64_MAX);
                if (!next_overflows) next_val++;
                if (c->cur.kind == UTOK_COMMA) next_tok(c);
            }
            expect_tok(c, UTOK_RBRACE, "expected '}'");
        } else if (accept_kw(c, "extern")) {
            if (accept_kw(c, "global")) {
                /* Symbol defined elsewhere: `extern global kernelTextStart` (another object
                 * or a linker script), `extern global name dllimport` (data a DLL exports) */
                char gname[64];
                copy_str64(gname, c->cur.text);
                expect_tok(c, UTOK_IDENT, "expected extern global name");
                /* Optional `link "sym"` and `dllimport`, in either order */
                char link_name[64] = "";
                bool dllimport = false;
                for (;;) {
                    if (accept_kw(c, "link")) parse_link_name(c, gname, link_name);
                    else if (accept_kw(c, "dllimport")) dllimport = true;
                    else break;
                    if (c->err) break;
                }
                if (c->err) break;
                /* Win64 code reaches DLL data through the import address table entry __imp_<sym> */
                char sym_name[64];
                char import_link_name[64] = "";
                if (dllimport && c->win64) {
                    size_t longest = strlen(gname) > strlen(link_name) ? strlen(gname) : strlen(link_name);
                    if (longest + strlen("__imp_") >= sizeof(sym_name)) {
                        u_errf(c, "dllimport global name '%s' is too long", link_name[0] ? link_name : gname);
                        break;
                    }
                    /* Lengths checked above (57 = 63 - strlen("__imp_")) */
                    snprintf(sym_name, sizeof(sym_name), "__imp_%.57s", gname);
                    if (link_name[0]) snprintf(import_link_name, sizeof(import_link_name), "__imp_%.57s", link_name);
                } else {
                    copy_str64(sym_name, gname);
                    copy_str64(import_link_name, link_name);
                }
                /* Several files may declare the same linker symbol */
                int known = find_global(c, gname);
                if (known >= 0 && c->globals[known].extern_sym >= 0) {
                    if (c->globals[known].dllimport != dllimport) {
                        u_errf(c, "extern global '%s' is declared both with and without dllimport", gname);
                        break;
                    }
                    set_extern_link_name(c, c->globals[known].extern_sym, import_link_name, false);
                    if (c->err) break;
                    continue;
                }
                int sym_idx = find_or_add_func(c, sym_name, true);
                add_global_entry(c, gname, 0, 8, false, 8, -1);
                set_extern_link_name(c, sym_idx, import_link_name, true);
                if (c->err) break;
                c->globals[c->global_count - 1].extern_sym = sym_idx;
                c->globals[c->global_count - 1].dllimport = dllimport;
                /* Unknown size / possibly read-only or linker-script symbol: @safe must not index it */
                c->globals[c->global_count - 1].arr_len = 0;
                continue;
            }
            if (!accept_kw(c, "fn")) { u_err(c, "expected 'fn' or 'global' after 'extern'"); break; }
            parse_extern_fn_decl(c, false);
        } else if (c->cur.kind == UTOK_AT) {
            next_tok(c);
            if (accept_kw(c, "align")) {
                expect_tok(c, UTOK_LPAREN, "expected '(' after @align");
                int64_t galign_raw = parse_const_size(c);
                expect_tok(c, UTOK_RPAREN, "expected ')'");
                if (galign_raw <= 0 || (galign_raw & (galign_raw - 1)) != 0 || galign_raw > 65536) {
                    u_err(c, "@align(N) requires a power-of-two alignment (1..65536)");
                    break;
                }
                size_t galign = (size_t)galign_raw;
                if (galign < 16) galign = 16;
                if (!accept_kw(c, "global")) { u_err(c, "expected 'global' after @align(N)"); break; }
                char gname[64];
                copy_str64(gname, c->cur.text);
                expect_tok(c, UTOK_IDENT, "expected global name");
                size_t gsz = 8;
                int g_sidx = -1, g_esz = 8;
                if (c->cur.kind == UTOK_COLON) {
                    next_tok(c);
                    g_sidx = find_struct(c, c->cur.text);
                    if (g_sidx < 0) { u_err(c, "unknown struct in global declaration"); break; }
                    if (!global_size_is_valid(c, c->structs[g_sidx].total_size)) break;
                    gsz = (size_t)c->structs[g_sidx].total_size;
                    next_tok(c);
                } else {
                    expect_tok(c, UTOK_LBRACK, "expected '[' or ':'");
                    int64_t declared_size = parse_const_size(c);
                    if (!global_size_is_valid(c, declared_size)) break;
                    gsz = (size_t)declared_size;
                    expect_tok(c, UTOK_RBRACK, "expected ']'");
                }
                c->bss_len = (c->bss_len + galign - 1) & ~(galign - 1);
                if (galign > c->bss_align) c->bss_align = galign;
                add_global_entry(c, gname, c->bss_len, gsz, false, g_esz, g_sidx);
                c->bss_len += gsz;
                continue;
            }
            bool is_safe = c->safe_default;
            bool is_gpu = false;
            if (accept_kw(c, "safe")) is_safe = true;
            else if (accept_kw(c, "trusted") || accept_kw(c, "system")) is_safe = false;
            else if (accept_kw(c, "gpu")) { is_safe = false; is_gpu = true; }
            else { u_err(c, "expected @safe, @trusted, @system, @gpu, or @align attribute"); break; }
            if (!accept_kw(c, "fn")) { u_err(c, "expected 'fn' after function attribute"); break; }
            c->fn_is_safe = is_safe;
            c->fn_is_gpu = is_gpu;
            parse_fn(c);
            c->fn_is_safe = false;
            c->fn_is_gpu = false;
        } else if (accept_kw(c, "fn")) {
            c->fn_is_safe = c->safe_default;
            parse_fn(c);
            c->fn_is_safe = false;
        } else if (accept_kw(c, "contract")) {
            parse_contract(c);
        } else if (accept_kw(c, "scan")) {
            parse_scan(c);
        } else if (accept_kw(c, "pairwise")) {
            parse_pairwise(c);
        } else if (accept_kw(c, "contract_grad")) {
            parse_contract_grad(c);
        } else if (accept_kw(c, "table") || accept_kw(c, "kernel") ||
                   accept_kw(c, "pipeline") || accept_kw(c, "plan") || accept_kw(c, "grad")) {
            capture_plane12_item(c, item_start, item_line);
        } else {
            u_err(c, "expected import, const, struct, extern fn, @safe/@trusted/@system fn, fn, table, kernel, pipeline, or plan");
            break;
        }
    }

    free(src);
    c->src = prev_src;
    c->pos = prev_pos;
    c->line = prev_line;
    c->cur = prev_tok;
    memcpy(c->cur_file, prev_file, sizeof(prev_file));
    c->cur_file_index = prev_file_index;
    return !c->err;
}

/* `lea rdi, [rip + func]` with a relocation against the function's symbol rather
 * than a baked-in displacement: Mach-O objects are marked subsections-via-symbols,
 * so the linker may move or dead-strip functions independently of each other. */
static void emit_lea_rdi_func(UComp *c, int fidx) {
    emit_b(c, 0x48); emit_b(c, 0x8D); emit_b(c, 0x3D);
    add_reloc(c, c->text_len, fidx, R_X86_64_PC32, -4);
    emit_u32(c, 0);
}

/* A plan's table (and reduce) arguments are raw buffer pointers plus a count the compiler
 * cannot check against them, so @safe fns may only call plans whose kernel takes scalars */
static bool check_safe_plan_calls(const UComp *c, const LatPlan *pl, const LatKernel *k) {
    int fidx = -1;
    for (int i = 0; i < c->func_count && fidx < 0; i++) {
        if (strcmp(c->funcs[i].name, pl->name) == 0) fidx = i;
    }
    if (fidx < 0 || c->func_sigs[fidx].safe_call_line <= 0) return true;
    if (k->param_count == k->scalar_param_count) return true;
    const UFuncSig *sig = &c->func_sigs[fidx];
    fprintf(stderr, "%s:%d: error: @safe fn cannot call plan '%s': its buffer arguments are raw "
            "pointers (call it from a @trusted fn)\n",
            c->imported[sig->safe_call_file], sig->safe_call_line, pl->name);
    return false;
}

/* Append a compiled CPU plan to .text, relocating its return-thunk jumps */
static void emit_compiled_plan(UComp *c, const LatCompiled *comp) {
    size_t base = c->text_len;
    for (size_t b = 0; b < comp->code_size; b++) emit_b(c, comp->code[b]);
    for (int i = 0; i < comp->unwind_op_count; i++) {
        const LatUnwindOp *op = &comp->unwind_ops[i];
        note_unwind(c, (LatUnwindKind)op->kind, op->reg, op->value);
        c->unwind_ops[c->unwind_op_count - 1].text_offset = base + op->text_offset;
    }
    if (comp->return_thunk_jmp_count == 0) return;
    int thunk = find_or_add_func(c, "__x86_return_thunk", true);
    for (int i = 0; i < comp->return_thunk_jmp_count; i++) {
        add_reloc(c, base + comp->return_thunk_jmps[i], thunk, R_X86_64_PLT32, -4);
    }
}

/* Create a fresh 0600 file "<tmpdir>/<prefix>XXXXXX<suffix>" and open it for writing.
 * mkstemps uses O_EXCL, so a file or symlink pre-planted by another user under a
 * guessable name can never be followed. The suffix is kept because gcc picks the
 * input language from it. Returns NULL (after printing why) on failure. */
static FILE *open_private_temp_file(char *path, size_t cap, const char *prefix, const char *suffix) {
    const char *dir = getenv("TMPDIR");
    if (!dir || !dir[0]) dir = "/tmp";
    int n = snprintf(path, cap, "%s/%sXXXXXX%s", dir, prefix, suffix);
    if (n < 0 || (size_t)n >= cap) {
        fprintf(stderr, "error: temporary directory path too long: %s\n", dir);
        path[0] = '\0';
        return NULL;
    }
    int fd = mkstemps(path, (int)strlen(suffix));
    if (fd < 0) {
        fprintf(stderr, "error: cannot create temporary file %s: %s\n", path, strerror(errno));
        path[0] = '\0';
        return NULL;
    }
    FILE *f = fdopen(fd, "wb");
    if (!f) {
        fprintf(stderr, "error: cannot open temporary file %s: %s\n", path, strerror(errno));
        close(fd);
        unlink(path);
        path[0] = '\0';
    }
    return f;
}

/* Run argv[0] with PATH lookup and wait for it; true if it exited with status 0.
 * No shell is involved, so paths containing quotes, `$(...)` or spaces are passed
 * through verbatim. */
static bool run_program(char *const argv[]) {
    pid_t pid = fork();
    if (pid < 0) {
        fprintf(stderr, "error: fork failed: %s\n", strerror(errno));
        return false;
    }
    if (pid == 0) {
        execvp(argv[0], argv);
        fprintf(stderr, "error: cannot run %s: %s\n", argv[0], strerror(errno));
        _exit(127);
    }
    int status = 0;
    while (waitpid(pid, &status, 0) < 0) {
        if (errno != EINTR) return false;
    }
    return WIFEXITED(status) && WEXITSTATUS(status) == 0;
}

static void emit_c_str_literal(FILE *rf, const char *sym, const char *s) {
    fprintf(rf, "static const char %s[] =\n\"", sym);
    for (const char *p = s; *p; p++) {
        if (*p == '\\') fputs("\\\\", rf);
        else if (*p == '"') fputs("\\\"", rf);
        else if (*p == '\n') fputs("\\n\"\n\"", rf);
        else fputc(*p, rf);
    }
    fputs("\";\n", rf);
}

/* Built-in LLM GPU ops (`extern gpu_*`). Each op is a C wrapper in the generated runtime around an
 * entry point of one of these PTX modules. */
typedef enum {
    GPU_MOD_GEMM_BF16,
    GPU_MOD_GEMM_FP8,
    GPU_MOD_FLASH_ATTN,
    GPU_MOD_LINEAR_CE,
    GPU_MOD_RMSNORM,
    GPU_MOD_SOFTMAX,
    GPU_MOD_LLM_OPS,
    GPU_MOD_FP8_OPS,
    GPU_MOD_NVFP4,
    GPU_MOD_COUNT,
} GpuModuleId;

static const struct {
    bool (*emit_ptx)(char **out_buf, size_t *out_len);
    const char *ptx_symbol;
} k_gpu_modules[GPU_MOD_COUNT] = {
    [GPU_MOD_GEMM_BF16] = { lat_emit_ptx_gemm_bf16, "k_ptx_gemm_bf16" },
    [GPU_MOD_GEMM_FP8] = { lat_emit_ptx_gemm_fp8, "k_ptx_gemm_fp8" },
    [GPU_MOD_FLASH_ATTN] = { lat_emit_ptx_flash_attn, "k_ptx_flash_attn" },
    [GPU_MOD_LINEAR_CE] = { lat_emit_ptx_linear_ce, "k_ptx_linear_ce" },
    [GPU_MOD_RMSNORM] = { lat_emit_ptx_rmsnorm, "k_ptx_rmsnorm" },
    [GPU_MOD_SOFTMAX] = { lat_emit_ptx_softmax, "k_ptx_softmax" },
    [GPU_MOD_LLM_OPS] = { lat_emit_ptx_llm_ops, "k_ptx_llm_ops" },
    [GPU_MOD_FP8_OPS] = { lat_emit_ptx_fp8_ops, "k_ptx_fp8_ops" },
    [GPU_MOD_NVFP4] = { lat_emit_ptx_nvfp4, "k_ptx_nvfp4" },
};

static const struct {
    const char *name;
    GpuModuleId module;
    const char *wrapper;
} k_gpu_ops[] = {
    { "gpu_gemm_bf16", GPU_MOD_GEMM_BF16,
      "void gpu_gemm_bf16(uint64_t d_C, uint64_t d_A, uint64_t d_B, int64_t M, int64_t N, int64_t K) {\n"
      "    uint32_t m32 = lat_cu_dim(\"gpu_gemm_bf16\", M), n32 = lat_cu_dim(\"gpu_gemm_bf16\", N), k32 = lat_cu_dim(\"gpu_gemm_bf16\", K);\n"
      "    if (m32 == 0 || n32 == 0) return; /* K == 0 still runs: C = 0 */\n"
      "    void *fn = lat_cuda_get_fn(k_ptx_gemm_bf16, \"lat_gemm_bf16\");\n"
      "    void *args[6] = { &d_C, &d_A, &d_B, &m32, &n32, &k32 };\n"
      "    lat_cu_launch(\"cuLaunchKernel(gemm_bf16)\", fn, lat_cu_blocks(n32, 128), lat_cu_blocks(m32, 128), 256, 1, args);\n"
      "}\n" },
    { "gpu_gemm_fp8", GPU_MOD_GEMM_FP8,
      "void gpu_gemm_fp8(uint64_t d_C, uint64_t d_A, uint64_t d_B, int64_t M, int64_t N, int64_t K) {\n"
      "    uint32_t m32 = lat_cu_dim(\"gpu_gemm_fp8\", M), n32 = lat_cu_dim(\"gpu_gemm_fp8\", N), k32 = lat_cu_dim(\"gpu_gemm_fp8\", K);\n"
      "    if (m32 == 0 || n32 == 0) return; /* K == 0 still runs: C = 0 */\n"
      "    void *fn = lat_cuda_get_fn(k_ptx_gemm_fp8, \"lat_gemm_fp8\");\n"
      "    void *args[6] = { &d_C, &d_A, &d_B, &m32, &n32, &k32 };\n"
      "    lat_cu_launch(\"cuLaunchKernel(gemm_fp8)\", fn, lat_cu_blocks(n32, 128), lat_cu_blocks(m32, 128), 256, 1, args);\n"
      "}\n" },
    { "gpu_gemm_fp8_ex", GPU_MOD_GEMM_FP8,
      "void gpu_gemm_fp8_ex(uint64_t d_C, uint64_t d_A, uint64_t d_B, uint64_t d_sA, uint64_t d_sB, int64_t m_n, int64_t k_flags) {\n"
      "    uint32_t m32 = (uint32_t)((uint64_t)m_n >> 32), n32 = (uint32_t)m_n;\n"
      "    uint32_t fl  = (uint32_t)((uint64_t)k_flags >> 32), k32 = (uint32_t)k_flags;\n"
      "    if (m32 == 0 || n32 == 0) return;\n"
      "    static const char *const k_en[4] = { \"lat_gemm_fp8_ex0\", \"lat_gemm_fp8_ex1\", \"lat_gemm_fp8_ex2\", \"lat_gemm_fp8_ex3\" };\n"
      "    void *fn = lat_cuda_get_fn(k_ptx_gemm_fp8, k_en[fl & 3]);\n"
      "    void *args[9] = { &d_C, &d_A, &d_B, &m32, &n32, &k32, &d_sA, &d_sB, &fl };\n"
      "    unsigned gx = lat_cu_blocks(n32, 128), gy = lat_cu_blocks(m32, 128), gz = 1;\n"
      "    if ((fl & 31u) == 24u && (m32 & 127u) == 0 && (n32 & 127u) == 0 && k32 >= 4096u && (k32 & 63u) == 0) {\n"
      "        uint32_t tiles = gx * gy;\n"
      "        if (tiles < 512u) {\n"
      "            uint32_t target = (tiles <= 64u) ? 512u : 384u;\n"
      "            uint32_t sk = (target + tiles - 1u) / tiles;\n"
      "            uint32_t k64 = k32 >> 6, best = 1u;\n"
      "            for (uint32_t c = 2u; c <= 16u && c <= sk; c <<= 1) {\n"
      "                if ((k64 & (c - 1u)) == 0 && (k32 / c) >= 1024u) best = c;\n"
      "            }\n"
      "            gz = best;\n"
      "        }\n"
      "    }\n"
      "    lat_cu_launch_z(\"cuLaunchKernel(gemm_fp8_ex)\", fn, gx, gy, gz, 256, 1, args);\n"
      "}\n" },
    { "gpu_gemm_fp8_batched", GPU_MOD_GEMM_FP8,
      "void gpu_gemm_fp8_batched(uint64_t d_C, uint64_t d_A, uint64_t d_B, uint64_t d_sA, uint64_t d_sB, int64_t m_n, int64_t k_b, int64_t flags) {\n"
      "    uint32_t m32 = (uint32_t)((uint64_t)m_n >> 32), n32 = (uint32_t)m_n;\n"
      "    uint32_t k32 = (uint32_t)((uint64_t)k_b >> 32), b32 = (uint32_t)k_b;\n"
      "    uint32_t fl  = (uint32_t)flags | 32u;\n"
      "    if (m32 == 0 || n32 == 0 || b32 == 0) return;\n"
      "    static const char *const k_en[4] = { \"lat_gemm_fp8_ex0\", \"lat_gemm_fp8_ex1\", \"lat_gemm_fp8_ex2\", \"lat_gemm_fp8_ex3\" };\n"
      "    void *fn = lat_cuda_get_fn(k_ptx_gemm_fp8, k_en[fl & 3]);\n"
      "    void *args[9] = { &d_C, &d_A, &d_B, &m32, &n32, &k32, &d_sA, &d_sB, &fl };\n"
      "    lat_cu_launch_z(\"cuLaunchKernel(gemm_fp8_batched)\", fn, lat_cu_blocks(n32, 128), lat_cu_blocks(m32, 128), b32, 256, 1, args);\n"
      "}\n" },
    { "gpu_gemm_bf16_ex", GPU_MOD_GEMM_BF16,
      "void gpu_gemm_bf16_ex(uint64_t d_C, uint64_t d_A, uint64_t d_B, int64_t M, int64_t N, int64_t K, int64_t flags) {\n"
      "    uint32_t m32 = lat_cu_dim(\"gpu_gemm_bf16_ex\", M), n32 = lat_cu_dim(\"gpu_gemm_bf16_ex\", N), k32 = lat_cu_dim(\"gpu_gemm_bf16_ex\", K);\n"
      "    if (flags < 0 || flags > 15) lat_cu_bad_args(\"gpu_gemm_bf16_ex\", \"flags must be in 0..15\");\n"
      "    if (m32 == 0 || n32 == 0) return; /* K == 0 still runs: C = 0, or unchanged when accumulating */\n"
      "    static const char *const k_en[4] = { \"lat_gemm_bf16_ex0\", \"lat_gemm_bf16_ex1\", \"lat_gemm_bf16_ex2\", \"lat_gemm_bf16_ex3\" };\n"
      "    void *fn = lat_cuda_get_fn(k_ptx_gemm_bf16, k_en[flags & 3]);\n"
      "    uint32_t f32 = (uint32_t)flags;\n"
      "    void *args[7] = { &d_C, &d_A, &d_B, &m32, &n32, &k32, &f32 };\n"
      "    lat_cu_launch(\"cuLaunchKernel(gemm_bf16_ex)\", fn, lat_cu_blocks(n32, 128), lat_cu_blocks(m32, 128), 256, 1, args);\n"
      "}\n" },
    { "gpu_gemm_bf16_batched", GPU_MOD_GEMM_BF16,
      "void gpu_gemm_bf16_batched(uint64_t d_C, uint64_t d_A, uint64_t d_B, int64_t m_n, int64_t k_b, int64_t flags) {\n"
      "    uint32_t m32 = (uint32_t)((uint64_t)m_n >> 32), n32 = (uint32_t)m_n;\n"
      "    uint32_t k32 = (uint32_t)((uint64_t)k_b >> 32), b32 = (uint32_t)k_b;\n"
      "    if (flags < 0 || flags > 15) lat_cu_bad_args(\"gpu_gemm_bf16_batched\", \"flags must be in 0..15\");\n"
      "    if (m32 == 0 || n32 == 0 || b32 == 0) return;\n"
      "    static const char *const k_en[4] = { \"lat_gemm_bf16_ex0\", \"lat_gemm_bf16_ex1\", \"lat_gemm_bf16_ex2\", \"lat_gemm_bf16_ex3\" };\n"
      "    void *fn = lat_cuda_get_fn(k_ptx_gemm_bf16, k_en[flags & 3]);\n"
      "    uint32_t f32 = (uint32_t)flags;\n"
      "    void *args[7] = { &d_C, &d_A, &d_B, &m32, &n32, &k32, &f32 };\n"
      "    lat_cu_launch_z(\"cuLaunchKernel(gemm_bf16_batched)\", fn, lat_cu_blocks(n32, 128), lat_cu_blocks(m32, 128), b32, 256, 1, args);\n"
      "}\n" },
    { "gpu_flash_attn_bf16", GPU_MOD_FLASH_ATTN,
      "void gpu_flash_attn_bf16(uint64_t d_O, uint64_t d_Q, uint64_t d_K, uint64_t d_V, int64_t bh_s, int64_t d_flags) {\n"
      "    uint32_t bh = (uint32_t)((uint64_t)bh_s >> 32), s32 = (uint32_t)bh_s;\n"
      "    uint32_t fl = (uint32_t)((uint64_t)d_flags >> 32), d32 = (uint32_t)d_flags;\n"
      "    if (s32 == 0) return;\n"
      "    if (bh == 0) lat_cu_bad_args(\"gpu_flash_attn_bf16\", \"bh_s must be (batch * heads << 32) | S\");\n"
      "    if (d32 == 0 || d32 > 128 || fl > 3) lat_cu_bad_args(\"gpu_flash_attn_bf16\", \"d_flags must be (flags << 32) | D with D in 1..128 and flags in 0..3\");\n"
      "    void *fn = lat_cuda_get_fn(k_ptx_flash_attn, \"lat_flash_attn_bf16\");\n"
      "    float sc = 1.0f / __builtin_sqrtf((float)d32);\n"
      "    uint64_t head_elems = (uint64_t)s32 * d32, out_size = (fl & 2u) ? 4 : 2;\n"
      "    for (uint32_t h0 = 0; h0 < bh; ) {\n"
      "        uint32_t nh = bh - h0 < LAT_CU_MAX_GRID_Y ? bh - h0 : LAT_CU_MAX_GRID_Y;\n"
      "        uint64_t first = (uint64_t)h0 * head_elems;\n"
      "        uint64_t o = d_O + first * out_size, q = d_Q + first * 2, k = d_K + first * 2, v = d_V + first * 2;\n"
      "        void *args[8] = { &o, &q, &k, &v, &s32, &d32, &fl, &sc };\n"
      "        lat_cu_launch(\"cuLaunchKernel(flash_attn)\", fn, lat_cu_blocks(s32, 64), nh, 128, 1, args);\n"
      "        h0 += nh;\n"
      "    }\n"
      "}\n" },
    { "gpu_linear_ce_f32", GPU_MOD_LINEAR_CE,
      "void gpu_linear_ce_f32(uint64_t d_loss, uint64_t d_logits, uint64_t d_targets, int64_t rows, int64_t vocab, int64_t scale_bits) {\n"
      "    uint32_t r32 = lat_cu_dim(\"gpu_linear_ce_f32\", rows), v32 = lat_cu_dim(\"gpu_linear_ce_f32\", vocab);\n"
      "    if (r32 == 0 || v32 == 0) return;\n"
      "    void *fn = lat_cuda_get_fn(k_ptx_linear_ce, \"lat_linear_ce_f32\");\n"
      "    float sc = 0.0f;\n"
      "    uint64_t d_scale = 0;\n"
      "    if (scale_bits == 0) {\n"
      "        /* Mean over the rows that are not ignored, like PyTorch's reduction='mean'. The count depends\n"
      "         * on device data, so a kernel computes 1/count into stream scratch read by the CE kernel. */\n"
      "        void *mean_fn = lat_cuda_get_fn(k_ptx_linear_ce, \"lat_ce_mean_scale\");\n"
      "        d_scale = lat_cu_scratch(LAT_CU_SCRATCH_CE_SCALE, 4);\n"
      "        void *margs[4] = { &d_scale, &d_targets, &r32, &v32 };\n"
      "        lat_cu_launch(\"cuLaunchKernel(ce_mean_scale)\", mean_fn, 1, 1, 256, 1, margs);\n"
      "    } else { uint32_t sb = (uint32_t)scale_bits; __builtin_memcpy(&sc, &sb, 4); }\n"
      "    void *args[6] = { &d_loss, &d_logits, &d_targets, &v32, &sc, &d_scale };\n"
      "    lat_cu_launch(\"cuLaunchKernel(linear_ce)\", fn, r32, 1, 256, 1, args);\n"
      "}\n" },
    { "gpu_rmsnorm_f32", GPU_MOD_RMSNORM,
      "void gpu_rmsnorm_f32(uint64_t d_out, uint64_t d_in, uint64_t d_w, int64_t rows, int64_t cols, int64_t eps_bits) {\n"
      "    uint32_t r32 = lat_cu_dim(\"gpu_rmsnorm_f32\", rows), c32 = lat_cu_dim(\"gpu_rmsnorm_f32\", cols);\n"
      "    if (r32 == 0 || c32 == 0) return;\n"
      "    void *fn = lat_cuda_get_fn(k_ptx_rmsnorm, \"lat_rmsnorm_f32\");\n"
      "    uint32_t eb = (uint32_t)eps_bits;\n"
      "    float eps; __builtin_memcpy(&eps, &eb, 4);\n"
      "    void *args[5] = { &d_out, &d_in, &d_w, &c32, &eps };\n"
      "    lat_cu_launch(\"cuLaunchKernel(rmsnorm)\", fn, r32, 1, 256, 1, args);\n"
      "}\n" },
    { "gpu_softmax_f32", GPU_MOD_SOFTMAX,
      "void gpu_softmax_f32(uint64_t d_out, uint64_t d_in, int64_t rows, int64_t cols) {\n"
      "    uint32_t r32 = lat_cu_dim(\"gpu_softmax_f32\", rows), c32 = lat_cu_dim(\"gpu_softmax_f32\", cols);\n"
      "    if (r32 == 0 || c32 == 0) return;\n"
      "    void *fn = lat_cuda_get_fn(k_ptx_softmax, \"lat_softmax_f32\");\n"
      "    void *args[3] = { &d_out, &d_in, &c32 };\n"
      "    lat_cu_launch(\"cuLaunchKernel(softmax)\", fn, r32, 1, 256, 1, args);\n"
      "}\n" },
    { "gpu_f32_to_bf16", GPU_MOD_LLM_OPS,
      "void gpu_f32_to_bf16(uint64_t dst, uint64_t src, int64_t n) {\n"
      "    uint32_t n32 = lat_cu_dim(\"gpu_f32_to_bf16\", n);\n"
      "    if (n32 == 0) return;\n"
      "    void *fn = lat_cuda_get_fn(k_ptx_llm_ops, \"lat_f32_to_bf16\");\n"
      "    void *args[] = { &dst, &src, &n32 };\n"
      "    lat_cu_launch(\"cuLaunchKernel(f32_to_bf16)\", fn, lat_cu_blocks(n32, 256), 1, 256, 1, args);\n"
      "}\n" },
    { "gpu_transpose_f32_to_bf16", GPU_MOD_LLM_OPS,
      "void gpu_transpose_f32_to_bf16(uint64_t dst, uint64_t src, int64_t rows, int64_t cols) {\n"
      "    uint32_t r32 = lat_cu_dim(\"gpu_transpose_f32_to_bf16\", rows), c32 = lat_cu_dim(\"gpu_transpose_f32_to_bf16\", cols);\n"
      "    if (r32 == 0 || c32 == 0) return;\n"
      "    void *fn = lat_cuda_get_fn(k_ptx_llm_ops, \"lat_transpose_f32_to_bf16\");\n"
      "    for (uint32_t r0 = 0; r0 < r32; ) {\n"
      "        uint32_t nr = r32 - r0 < LAT_CU_MAX_GRID_Y * 16u ? r32 - r0 : LAT_CU_MAX_GRID_Y * 16u;\n"
      "        uint64_t d = dst + (uint64_t)r0 * 2, s = src + (uint64_t)r0 * c32 * 4;\n"
      "        void *args[5] = { &d, &s, &nr, &c32, &r32 }; /* r32 = row stride of dst */\n"
      "        lat_cu_launch(\"cuLaunchKernel(transpose)\", fn, lat_cu_blocks(c32, 16), lat_cu_blocks(nr, 16), 16, 16, args);\n"
      "        r0 += nr;\n"
      "    }\n"
      "}\n" },
    { "gpu_relu2_fwd_f32", GPU_MOD_LLM_OPS,
      "void gpu_relu2_fwd_f32(uint64_t out, uint64_t in, int64_t n) {\n"
      "    uint32_t n32 = lat_cu_dim(\"gpu_relu2_fwd_f32\", n);\n"
      "    if (n32 == 0) return;\n"
      "    void *fn = lat_cuda_get_fn(k_ptx_llm_ops, \"lat_relu2_fwd_f32\");\n"
      "    void *args[] = { &out, &in, &n32 };\n"
      "    lat_cu_launch(\"cuLaunchKernel(relu2_fwd)\", fn, lat_cu_blocks(n32, 256), 1, 256, 1, args);\n"
      "}\n" },
    { "gpu_relu2_bwd_f32", GPU_MOD_LLM_OPS,
      "void gpu_relu2_bwd_f32(uint64_t dx, uint64_t dy, uint64_t in, int64_t n) {\n"
      "    uint32_t n32 = lat_cu_dim(\"gpu_relu2_bwd_f32\", n);\n"
      "    if (n32 == 0) return;\n"
      "    void *fn = lat_cuda_get_fn(k_ptx_llm_ops, \"lat_relu2_bwd_f32\");\n"
      "    void *args[] = { &dx, &dy, &in, &n32 };\n"
      "    lat_cu_launch(\"cuLaunchKernel(relu2_bwd)\", fn, lat_cu_blocks(n32, 256), 1, 256, 1, args);\n"
      "}\n" },
    { "gpu_add_f32", GPU_MOD_LLM_OPS,
      "void gpu_add_f32(uint64_t out, uint64_t a, uint64_t b, int64_t n) {\n"
      "    uint32_t n32 = lat_cu_dim(\"gpu_add_f32\", n);\n"
      "    if (n32 == 0) return;\n"
      "    void *fn = lat_cuda_get_fn(k_ptx_llm_ops, \"lat_add_f32\");\n"
      "    void *args[] = { &out, &a, &b, &n32 };\n"
      "    lat_cu_launch(\"cuLaunchKernel(add)\", fn, lat_cu_blocks(n32, 256), 1, 256, 1, args);\n"
      "}\n" },
    { "gpu_rmsnorm_bwd_f32", GPU_MOD_LLM_OPS,
      "/* Deprecated: assumes the forward pass used eps = 1e-6; use gpu_rmsnorm_bwd_eps_f32 */\n"
      "void gpu_rmsnorm_bwd_f32(uint64_t dx, uint64_t dw, uint64_t dy, uint64_t in, uint64_t w, int64_t rows_cols) {\n"
      "    void *fn = lat_cuda_get_fn(k_ptx_llm_ops, \"lat_rmsnorm_bwd_f32\");\n"
      "    lat_rmsnorm_bwd(fn, \"gpu_rmsnorm_bwd_f32\", dx, dw, dy, in, w, rows_cols, 1e-6f);\n"
      "}\n" },
    { "gpu_rmsnorm_bwd_eps_f32", GPU_MOD_LLM_OPS,
      "/* For a forward pass run with another eps: the backward pass must use the same one */\n"
      "void gpu_rmsnorm_bwd_eps_f32(uint64_t dx, uint64_t dw, uint64_t dy, uint64_t in, uint64_t w, int64_t rows_cols, int64_t eps_bits) {\n"
      "    uint32_t eb = (uint32_t)eps_bits;\n"
      "    float eps; __builtin_memcpy(&eps, &eb, 4);\n"
      "    void *fn = lat_cuda_get_fn(k_ptx_llm_ops, \"lat_rmsnorm_bwd_f32\");\n"
      "    lat_rmsnorm_bwd(fn, \"gpu_rmsnorm_bwd_eps_f32\", dx, dw, dy, in, w, rows_cols, eps);\n"
      "}\n" },
    { "gpu_sgd_update_f32", GPU_MOD_LLM_OPS,
      "void gpu_sgd_update_f32(uint64_t w, uint64_t dw, int64_t lr_bits, int64_t n) {\n"
      "    uint32_t n32 = lat_cu_dim(\"gpu_sgd_update_f32\", n);\n"
      "    if (n32 == 0) return;\n"
      "    void *fn = lat_cuda_get_fn(k_ptx_llm_ops, \"lat_sgd_update_f32\");\n"
      "    uint32_t lb = (uint32_t)lr_bits;\n"
      "    float lr; __builtin_memcpy(&lr, &lb, 4);\n"
      "    void *args[4] = { &w, &dw, &lr, &n32 };\n"
      "    lat_cu_launch(\"cuLaunchKernel(sgd)\", fn, lat_cu_blocks(n32, 256), 1, 256, 1, args);\n"
      "}\n" },
    { "gpu_zero_f32", GPU_MOD_LLM_OPS,
      "void gpu_zero_f32(uint64_t dst, int64_t n) {\n"
      "    uint32_t n32 = lat_cu_dim(\"gpu_zero_f32\", n);\n"
      "    if (n32 == 0) return;\n"
      "    void *fn = lat_cuda_get_fn(k_ptx_llm_ops, \"lat_zero_f32\");\n"
      "    void *args[] = { &dst, &n32 };\n"
      "    lat_cu_launch(\"cuLaunchKernel(zero)\", fn, lat_cu_blocks(n32, 256), 1, 256, 1, args);\n"
      "}\n" },
    { "gpu_emb_fwd_f32", GPU_MOD_LLM_OPS,
      "void gpu_emb_fwd_f32(uint64_t out, uint64_t w, uint64_t toks, int64_t m, int64_t d) {\n"
      "    uint32_t m32 = lat_cu_dim(\"gpu_emb_fwd_f32\", m), d32 = lat_cu_dim(\"gpu_emb_fwd_f32\", d);\n"
      "    if (m32 == 0 || d32 == 0) return;\n"
      "    if ((uint64_t)m32 * d32 > 0xFFFFFFFFu) lat_cu_bad_args(\"gpu_emb_fwd_f32\", \"m * d must fit in 32 bits\");\n"
      "    uint32_t n32 = m32 * d32;\n"
      "    void *fn = lat_cuda_get_fn(k_ptx_llm_ops, \"lat_emb_fwd_f32\");\n"
      "    void *args[5] = { &out, &w, &toks, &m32, &d32 };\n"
      "    lat_cu_launch(\"cuLaunchKernel(emb_fwd)\", fn, lat_cu_blocks(n32, 256), 1, 256, 1, args);\n"
      "}\n" },
    { "gpu_emb_bwd_f32", GPU_MOD_LLM_OPS,
      "void gpu_emb_bwd_f32(uint64_t gw, uint64_t dy, uint64_t toks, int64_t m, int64_t d) {\n"
      "    uint32_t m32 = lat_cu_dim(\"gpu_emb_bwd_f32\", m), d32 = lat_cu_dim(\"gpu_emb_bwd_f32\", d);\n"
      "    if (m32 == 0 || d32 == 0) return;\n"
      "    if ((uint64_t)m32 * d32 > 0xFFFFFFFFu) lat_cu_bad_args(\"gpu_emb_bwd_f32\", \"m * d must fit in 32 bits\");\n"
      "    uint32_t n32 = m32 * d32;\n"
      "    void *fn = lat_cuda_get_fn(k_ptx_llm_ops, \"lat_emb_bwd_f32\");\n"
      "    void *args[5] = { &gw, &dy, &toks, &m32, &d32 };\n"
      "    lat_cu_launch(\"cuLaunchKernel(emb_bwd)\", fn, lat_cu_blocks(n32, 256), 1, 256, 1, args);\n"
      "}\n" },
    { "gpu_axpby_f32", GPU_MOD_LLM_OPS,
      "void gpu_axpby_f32(uint64_t out, uint64_t a, uint64_t b, int64_t sa_bits, int64_t sb_bits, int64_t n) {\n"
      "    uint32_t n32 = lat_cu_dim(\"gpu_axpby_f32\", n);\n"
      "    if (n32 == 0) return;\n"
      "    void *fn = lat_cuda_get_fn(k_ptx_llm_ops, \"lat_axpby_f32\");\n"
      "    uint32_t ab = (uint32_t)sa_bits, bb = (uint32_t)sb_bits;\n"
      "    float sa, sb; __builtin_memcpy(&sa, &ab, 4); __builtin_memcpy(&sb, &bb, 4);\n"
      "    void *args[6] = { &out, &a, &b, &sa, &sb, &n32 };\n"
      "    lat_cu_launch(\"cuLaunchKernel(axpby)\", fn, lat_cu_blocks(n32, 256), 1, 256, 1, args);\n"
      "}\n" },
    { "gpu_scale_f32", GPU_MOD_LLM_OPS,
      "void gpu_scale_f32(uint64_t x, int64_t s_bits, int64_t n) {\n"
      "    uint32_t n32 = lat_cu_dim(\"gpu_scale_f32\", n);\n"
      "    if (n32 == 0) return;\n"
      "    void *fn = lat_cuda_get_fn(k_ptx_llm_ops, \"lat_scale_f32\");\n"
      "    uint32_t sb = (uint32_t)s_bits;\n"
      "    float s; __builtin_memcpy(&s, &sb, 4);\n"
      "    void *args[3] = { &x, &s, &n32 };\n"
      "    lat_cu_launch(\"cuLaunchKernel(scale)\", fn, lat_cu_blocks(n32, 256), 1, 256, 1, args);\n"
      "}\n" },
    { "gpu_sumsq_f32", GPU_MOD_LLM_OPS,
      "/* Adds sum(x[i]^2) to out[0] (atomically, so zero out[0] first) */\n"
      "void gpu_sumsq_f32(uint64_t out, uint64_t x, int64_t n) {\n"
      "    uint32_t n32 = lat_cu_dim(\"gpu_sumsq_f32\", n);\n"
      "    if (n32 == 0) return;\n"
      "    void *fn = lat_cuda_get_fn(k_ptx_llm_ops, \"lat_sumsq_f32\");\n"
      "    void *args[3] = { &out, &x, &n32 };\n"
      "    lat_cu_launch(\"cuLaunchKernel(sumsq)\", fn, lat_cu_blocks(n32, 256), 1, 256, 1, args);\n"
      "}\n" },
    { "gpu_adamw_update_f32", GPU_MOD_LLM_OPS,
      "void gpu_adamw_update_f32(uint64_t w, uint64_t g, uint64_t m, uint64_t v, int64_t lr_wd, int64_t b1_b2, int64_t ibc, int64_t n) {\n"
      "    uint32_t n32 = lat_cu_dim(\"gpu_adamw_update_f32\", n);\n"
      "    if (n32 == 0) return;\n"
      "    void *fn = lat_cuda_get_fn(k_ptx_llm_ops, \"lat_adamw_update_f32\");\n"
      "    uint32_t u_lr = (uint32_t)((uint64_t)lr_wd >> 32), u_wd = (uint32_t)lr_wd;\n"
      "    uint32_t u_b1 = (uint32_t)((uint64_t)b1_b2 >> 32), u_b2 = (uint32_t)b1_b2;\n"
      "    uint32_t u_c1 = (uint32_t)((uint64_t)ibc >> 32),   u_c2 = (uint32_t)ibc;\n"
      "    float lr, wd, b1, b2, c1, c2;\n"
      "    __builtin_memcpy(&lr, &u_lr, 4); __builtin_memcpy(&wd, &u_wd, 4);\n"
      "    __builtin_memcpy(&b1, &u_b1, 4); __builtin_memcpy(&b2, &u_b2, 4);\n"
      "    __builtin_memcpy(&c1, &u_c1, 4); __builtin_memcpy(&c2, &u_c2, 4);\n"
      "    void *args[11] = { &w, &g, &m, &v, &lr, &wd, &b1, &b2, &c1, &c2, &n32 };\n"
      "    lat_cu_launch(\"cuLaunchKernel(adamw)\", fn, lat_cu_blocks(n32, 256), 1, 256, 1, args);\n"
      "}\n" },
    { "gpu_qkv_prep_bf16", GPU_MOD_LLM_OPS,
      "void gpu_qkv_prep_bf16(uint64_t q, uint64_t k, uint64_t v, uint64_t qkv, uint64_t qnw, uint64_t knw, uint64_t cs, int64_t bs_nh_nkv) {\n"
      "    LatAttnDims d;\n"
      "    if (!lat_attn_dims(\"gpu_qkv_prep_bf16\", bs_nh_nkv, &d)) return;\n"
      "    void *fn = lat_cuda_get_fn(k_ptx_llm_ops, \"lat_qkv_prep_bf16\");\n"
      "    void *args[10] = { &q, &k, &v, &qkv, &qnw, &knw, &cs, &d.S, &d.nh, &d.nkv };\n"
      "    lat_cu_launch(\"cuLaunchKernel(qkv_prep)\", fn, d.B * d.S, d.nh, 32, 1, args);\n"
      "}\n" },
    { "gpu_attn_tr_f32", GPU_MOD_LLM_OPS,
      "void gpu_attn_tr_f32(uint64_t out, uint64_t in, int64_t b_s, int64_t h_dir) {\n"
      "    uint32_t B = (uint32_t)((uint64_t)b_s >> 32), S = (uint32_t)b_s;\n"
      "    uint32_t H = (uint32_t)((uint64_t)h_dir >> 32), dir = (uint32_t)h_dir;\n"
      "    if (dir > 1) lat_cu_bad_args(\"gpu_attn_tr_f32\", \"h_dir must be (H << 32) | dir with dir 0 ([B,H,S,64] -> [B,S,H,64]) or 1 (back)\");\n"
      "    uint64_t tot = (uint64_t)B * S * H * 64u;\n"
      "    if (tot == 0) return;\n"
      "    if (tot > 0xFFFFFFFFu) lat_cu_bad_args(\"gpu_attn_tr_f32\", \"B * S * H * 64 must fit in 32 bits\");\n"
      "    uint32_t tot32 = (uint32_t)tot;\n"
      "    void *fn = lat_cuda_get_fn(k_ptx_llm_ops, \"lat_attn_tr_f32\");\n"
      "    void *args[6] = { &out, &in, &B, &S, &H, &dir };\n"
      "    lat_cu_launch(\"cuLaunchKernel(attn_tr)\", fn, lat_cu_blocks(tot32, 256), 1, 256, 1, args);\n"
      "}\n" },
    { "gpu_flash_attn_bwd_bf16", GPU_MOD_LLM_OPS,
      "void gpu_flash_attn_bwd_bf16(uint64_t dq, uint64_t dk, uint64_t dv, uint64_t q, uint64_t k, uint64_t v, uint64_t o_do_ptr, int64_t bh_s) {\n"
      "    uint32_t BH = (uint32_t)((uint64_t)bh_s >> 32), S = (uint32_t)bh_s;\n"
      "    if (BH == 0 || S == 0) return;\n"
      "    /* The kernels index heads by grid y and form element offsets in 32 bits, so launch in slices of\n"
      "     * at most 65535 heads whose (heads * S * 64) elements fit in u32 */\n"
      "    uint64_t head_elems = (uint64_t)S * 64u;\n"
      "    uint64_t fit = 0xFFFFFFFFu / head_elems;\n"
      "    if (fit == 0) lat_cu_bad_args(\"gpu_flash_attn_bwd_bf16\", \"S * 64 must fit in 32 bits\");\n"
      "    uint32_t max_heads = fit < LAT_CU_MAX_GRID_Y ? (uint32_t)fit : LAT_CU_MAX_GRID_Y;\n"
      "    uint64_t *od = (uint64_t *)(uintptr_t)o_do_ptr;\n"
      "    void *fn1 = lat_cuda_get_fn(k_ptx_llm_ops, \"lat_fab_dq_bf16\");\n"
      "    void *fn2 = lat_cuda_get_fn(k_ptx_llm_ops, \"lat_fab_dkv_bf16\");\n"
      "    /* (row max, 1 / row sum, D) per query row, passed from the dQ kernel to the dK/dV kernel */\n"
      "    uint64_t lse = lat_cu_scratch(LAT_CU_SCRATCH_FAB_LSE, (size_t)(max_heads < BH ? max_heads : BH) * S * 12u);\n"
      "    for (uint32_t h0 = 0; h0 < BH; ) {\n"
      "        uint32_t nh = BH - h0 < max_heads ? BH - h0 : max_heads;\n"
      "        uint64_t first = (uint64_t)h0 * head_elems;\n"
      "        uint64_t q0 = q + first * 2, k0 = k + first * 2, v0 = v + first * 2;\n"
      "        uint64_t o0 = od[0] + first * 4, do0 = od[1] + first * 4;\n"
      "        uint64_t dq0 = dq + first * 4, dk0 = dk + first * 4, dv0 = dv + first * 4;\n"
      "        void *a1[8] = { &dq0, &lse, &q0, &k0, &v0, &o0, &do0, &S };\n"
      "        lat_cu_launch(\"cuLaunchKernel(fab_dq)\", fn1, lat_cu_blocks(S, 4), nh, 128, 1, a1);\n"
      "        void *a2[8] = { &dk0, &dv0, &lse, &q0, &k0, &v0, &do0, &S };\n"
      "        lat_cu_launch(\"cuLaunchKernel(fab_dkv)\", fn2, lat_cu_blocks(S, 4), nh, 128, 1, a2);\n"
      "        h0 += nh;\n"
      "    }\n"
      "}\n" },
    { "gpu_q_bwd_f32", GPU_MOD_LLM_OPS,
      "void gpu_q_bwd_f32(uint64_t dqkv, uint64_t gqnw, uint64_t dq, uint64_t qkv, uint64_t qnw, uint64_t cs, int64_t bs_nh_nkv) {\n"
      "    LatAttnDims d;\n"
      "    if (!lat_attn_dims(\"gpu_q_bwd_f32\", bs_nh_nkv, &d)) return;\n"
      "    uint32_t qkv_dim = (d.nh + 2u * d.nkv) * 64u;\n"
      "    void *fn = lat_cuda_get_fn(k_ptx_llm_ops, \"lat_q_bwd_f32\");\n"
      "    void *args[9] = { &dqkv, &gqnw, &dq, &qkv, &qnw, &cs, &d.S, &d.nh, &qkv_dim };\n"
      "    lat_cu_launch(\"cuLaunchKernel(q_bwd)\", fn, d.B * d.S, d.nh, 32, 1, args);\n"
      "}\n" },
    { "gpu_kv_bwd_f32", GPU_MOD_LLM_OPS,
      "void gpu_kv_bwd_f32(uint64_t dqkv, uint64_t gknw, uint64_t dk, uint64_t dv, uint64_t qkv, uint64_t knw, uint64_t cs, int64_t bs_nh_nkv) {\n"
      "    LatAttnDims d;\n"
      "    if (!lat_attn_dims(\"gpu_kv_bwd_f32\", bs_nh_nkv, &d)) return;\n"
      "    void *fn = lat_cuda_get_fn(k_ptx_llm_ops, \"lat_kv_bwd_f32\");\n"
      "    void *args[10] = { &dqkv, &gknw, &dk, &dv, &qkv, &knw, &cs, &d.S, &d.nh, &d.nkv };\n"
      "    lat_cu_launch(\"cuLaunchKernel(kv_bwd)\", fn, d.B * d.S, d.nkv, 32, 1, args);\n"
      "}\n" },
    { "gpu_f32_to_fp8_rowwise", GPU_MOD_FP8_OPS,
      "void gpu_f32_to_fp8_rowwise(uint64_t dst, uint64_t scales, uint64_t src, int64_t rows, int64_t cols) {\n"
      "    uint32_t r32 = lat_cu_dim(\"gpu_f32_to_fp8_rowwise\", rows), c32 = lat_cu_dim(\"gpu_f32_to_fp8_rowwise\", cols);\n"
      "    if (r32 == 0 || c32 == 0) return;\n"
      "    void *fn = lat_cuda_get_fn(k_ptx_fp8_ops, \"lat_f32_to_fp8_rowwise\");\n"
      "    void *args[4] = { &dst, &scales, &src, &c32 };\n"
      "    lat_cu_launch(\"cuLaunchKernel(f32_to_fp8_rw)\", fn, r32, 1, 256, 1, args);\n"
      "}\n" },
    { "gpu_transpose_f32_to_fp8_rowwise", GPU_MOD_FP8_OPS,
      "void gpu_transpose_f32_to_fp8_rowwise(uint64_t dst, uint64_t scales, uint64_t src, int64_t rows, int64_t cols) {\n"
      "    uint32_t r32 = lat_cu_dim(\"gpu_transpose_f32_to_fp8_rowwise\", rows), c32 = lat_cu_dim(\"gpu_transpose_f32_to_fp8_rowwise\", cols);\n"
      "    if (r32 == 0 || c32 == 0) return;\n"
      "    void *fn = lat_cuda_get_fn(k_ptx_fp8_ops, \"lat_transpose_f32_to_fp8_rowwise\");\n"
      "    void *args[5] = { &dst, &scales, &src, &r32, &c32 };\n"
      "    lat_cu_launch(\"cuLaunchKernel(tr_f32_to_fp8_rw)\", fn, c32, 1, 256, 1, args);\n"
      "}\n" },
    { "gpu_fp8_scale_rc", GPU_MOD_FP8_OPS,
      "void gpu_fp8_scale_rc(uint64_t c, uint64_t sa, uint64_t sb, int64_t m, int64_t n) {\n"
      "    uint32_t m32 = lat_cu_dim(\"gpu_fp8_scale_rc\", m), n32 = lat_cu_dim(\"gpu_fp8_scale_rc\", n);\n"
      "    if (m32 == 0 || n32 == 0) return;\n"
      "    void *fn = lat_cuda_get_fn(k_ptx_fp8_ops, \"lat_fp8_scale_rc\");\n"
      "    for (uint32_t m0 = 0; m0 < m32; ) {\n"
      "        uint32_t nm = m32 - m0 < LAT_CU_MAX_GRID_Y ? m32 - m0 : LAT_CU_MAX_GRID_Y;\n"
      "        uint64_t c0 = c + (uint64_t)m0 * n32 * 4, sa0 = sa + (uint64_t)m0 * 4;\n"
      "        void *args[5] = { &c0, &sa0, &sb, &nm, &n32 };\n"
      "        lat_cu_launch(\"cuLaunchKernel(fp8_scale_rc)\", fn, lat_cu_blocks(n32, 256), nm, 256, 1, args);\n"
      "        m0 += nm;\n"
      "    }\n"
      "}\n" },
    { "gpu_absmax_scale_f32", GPU_MOD_FP8_OPS,
      "void gpu_absmax_scale_f32(uint64_t scale, uint64_t src, int64_t n) {\n"
      "    uint32_t n32 = lat_cu_dim(\"gpu_absmax_scale_f32\", n);\n"
      "    if (n32 == 0) return;\n"
      "    void *fn = lat_cuda_get_fn(k_ptx_fp8_ops, \"lat_absmax_scale_f32\");\n"
      "    void *args[3] = { &scale, &src, &n32 };\n"
      "    unsigned grid = lat_cu_blocks(n32, 256); if (grid > 1024u) grid = 1024u;\n"
      "    lat_cu_launch(\"cuLaunchKernel(absmax_scale)\", fn, grid, 1, 256, 1, args);\n"
      "}\n" },
    { "gpu_transpose_f32_to_fp8_scaled", GPU_MOD_FP8_OPS,
      "void gpu_transpose_f32_to_fp8_scaled(uint64_t dst, uint64_t src, uint64_t scale, int64_t rows, int64_t cols) {\n"
      "    uint32_t r32 = lat_cu_dim(\"gpu_transpose_f32_to_fp8_scaled\", rows), c32 = lat_cu_dim(\"gpu_transpose_f32_to_fp8_scaled\", cols);\n"
      "    if (r32 == 0 || c32 == 0) return;\n"
      "    void *fn = lat_cuda_get_fn(k_ptx_fp8_ops, \"lat_transpose_f32_to_fp8_scaled\");\n"
      "    for (uint32_t r0 = 0; r0 < r32; ) {\n"
      "        uint32_t nr = r32 - r0 < LAT_CU_MAX_GRID_Y * 32u ? r32 - r0 : LAT_CU_MAX_GRID_Y * 32u;\n"
      "        uint64_t d = dst + r0, s = src + (uint64_t)r0 * c32 * 4;\n"
      "        void *args[6] = { &d, &s, &scale, &nr, &c32, &r32 }; /* r32 = row stride of dst */\n"
      "        lat_cu_launch(\"cuLaunchKernel(tr_f32_to_fp8_sc)\", fn, lat_cu_blocks(c32, 32), lat_cu_blocks(nr, 32), 32, 8, args);\n"
      "        r0 += nr;\n"
      "    }\n"
      "}\n" },
    { "gpu_fp8_accum_scaled", GPU_MOD_FP8_OPS,
      "void gpu_fp8_accum_scaled(uint64_t dst, uint64_t src, uint64_t sa, uint64_t sb, int64_t n) {\n"
      "    uint32_t n32 = lat_cu_dim(\"gpu_fp8_accum_scaled\", n);\n"
      "    if (n32 == 0) return;\n"
      "    void *fn = lat_cuda_get_fn(k_ptx_fp8_ops, \"lat_fp8_accum_scaled\");\n"
      "    void *args[5] = { &dst, &src, &sa, &sb, &n32 };\n"
      "    lat_cu_launch(\"cuLaunchKernel(fp8_accum_sc)\", fn, lat_cu_blocks(n32, 256), 1, 256, 1, args);\n"
      "}\n" },
    { "gpu_f32_to_fp8_scaled", GPU_MOD_FP8_OPS,
      "void gpu_f32_to_fp8_scaled(uint64_t dst, uint64_t src, uint64_t scale, int64_t n) {\n"
      "    uint32_t n32 = lat_cu_dim(\"gpu_f32_to_fp8_scaled\", n);\n"
      "    if (n32 == 0) return;\n"
      "    void *fn = lat_cuda_get_fn(k_ptx_fp8_ops, \"lat_f32_to_fp8_scaled\");\n"
      "    void *args[4] = { &dst, &src, &scale, &n32 };\n"
      "    lat_cu_launch(\"cuLaunchKernel(f32_to_fp8_sc)\", fn, lat_cu_blocks(n32, 256), 1, 256, 1, args);\n"
      "}\n" },
    { "gpu_rmsnorm_fp8", GPU_MOD_FP8_OPS,
      "void gpu_rmsnorm_fp8(uint64_t d_out_f32, uint64_t d_out_fp8, uint64_t d_scales, uint64_t d_in, uint64_t d_w, int64_t rows_cols, int64_t eps_bits) {\n"
      "    uint32_t r32 = (uint32_t)((uint64_t)rows_cols >> 32), c32 = (uint32_t)rows_cols;\n"
      "    if (r32 == 0 || c32 == 0) return;\n"
      "    void *fn = lat_cuda_get_fn(k_ptx_fp8_ops, \"lat_rmsnorm_fp8\");\n"
      "    uint32_t eb = (uint32_t)eps_bits;\n"
      "    float eps; __builtin_memcpy(&eps, &eb, 4);\n"
      "    void *args[7] = { &d_out_f32, &d_out_fp8, &d_scales, &d_in, &d_w, &c32, &eps };\n"
      "    lat_cu_launch(\"cuLaunchKernel(rmsnorm_fp8)\", fn, r32, 1, 256, 1, args);\n"
      "}\n" },
    { "gpu_relu2_fp8", GPU_MOD_FP8_OPS,
      "void gpu_relu2_fp8(uint64_t d_out_f32, uint64_t d_out_fp8, uint64_t d_scales, uint64_t d_in, int64_t rows, int64_t cols) {\n"
      "    uint32_t r32 = lat_cu_dim(\"gpu_relu2_fp8\", rows), c32 = lat_cu_dim(\"gpu_relu2_fp8\", cols);\n"
      "    if (r32 == 0 || c32 == 0) return;\n"
      "    void *fn = lat_cuda_get_fn(k_ptx_fp8_ops, \"lat_relu2_fp8\");\n"
      "    void *args[5] = { &d_out_f32, &d_out_fp8, &d_scales, &d_in, &c32 };\n"
      "    lat_cu_launch(\"cuLaunchKernel(relu2_fp8)\", fn, r32, 1, 256, 1, args);\n"
      "}\n" },
    { "gpu_relu2_bwd_fp8", GPU_MOD_FP8_OPS,
      "void gpu_relu2_bwd_fp8(uint64_t d_out_fp8, uint64_t d_out_fp8_t, uint64_t d_scale, uint64_t d_grad_out, uint64_t d_pre, int64_t rows, int64_t cols) {\n"
      "    uint32_t r32 = lat_cu_dim(\"gpu_relu2_bwd_fp8\", rows), c32 = lat_cu_dim(\"gpu_relu2_bwd_fp8\", cols);\n"
      "    void *fn = lat_cuda_get_fn(k_ptx_fp8_ops, \"lat_relu2_bwd_fp8\");\n"
      "    lat_fp8_dual(fn, \"cuLaunchKernel(relu2_bwd_fp8)\", d_out_fp8, d_out_fp8_t, d_scale, d_grad_out, d_pre, r32, c32);\n"
      "}\n" },
    { "gpu_f32_to_fp8_dual", GPU_MOD_FP8_OPS,
      "void gpu_f32_to_fp8_dual(uint64_t d_out_fp8, uint64_t d_out_fp8_t, uint64_t d_scale, uint64_t d_src, int64_t rows, int64_t cols) {\n"
      "    uint32_t r32 = lat_cu_dim(\"gpu_f32_to_fp8_dual\", rows), c32 = lat_cu_dim(\"gpu_f32_to_fp8_dual\", cols);\n"
      "    void *fn = lat_cuda_get_fn(k_ptx_fp8_ops, \"lat_relu2_bwd_fp8\");\n"
      "    lat_fp8_dual(fn, \"cuLaunchKernel(f32_to_fp8_dual)\", d_out_fp8, d_out_fp8_t, d_scale, d_src, 0, r32, c32);\n"
      "}\n" },
    { "gpu_quant_dual_fp8_bf16", GPU_MOD_FP8_OPS,
      "void gpu_quant_dual_fp8_bf16(uint64_t d_out_fp8, uint64_t d_out_fp8_t, uint64_t d_scale, uint64_t d_src, uint64_t d_pre, int64_t rows, int64_t cols) {\n"
      "    uint32_t r32 = lat_cu_dim(\"gpu_quant_dual_fp8_bf16\", rows), c32 = lat_cu_dim(\"gpu_quant_dual_fp8_bf16\", cols);\n"
      "    if (r32 == 0 || c32 == 0) return;\n"
      "    void *fn = lat_cuda_get_fn(k_ptx_fp8_ops, \"lat_quant_dual_fp8_bf16\");\n"
      "    void *args[8] = { &d_out_fp8, &d_out_fp8_t, &d_scale, &d_src, &d_pre, &r32, &c32, &r32 };\n"
      "    lat_cu_launch(\"cuLaunchKernel(quant_dual_fp8_bf16)\", fn, lat_cu_blocks(c32, 32), lat_cu_blocks(r32, 32), 32, 8, args);\n"
      "}\n" },
    { "gpu_rmsnorm_fp8_bf16", GPU_MOD_FP8_OPS,
      "void gpu_rmsnorm_fp8_bf16(uint64_t d_xout, uint64_t d_out_b, uint64_t d_out_fp8, uint64_t d_scales,\n"
      "                          uint64_t d_in, uint64_t d_add, uint64_t d_w, int64_t r_c, int64_t eps_bits) {\n"
      "    uint32_t r32 = (uint32_t)((uint64_t)r_c >> 32), c32 = (uint32_t)r_c;\n"
      "    if (r32 == 0 || c32 == 0) return;\n"
      "    void *fn = lat_cuda_get_fn(k_ptx_fp8_ops, \"lat_rmsnorm_fp8_bf16\");\n"
      "    uint32_t eb = (uint32_t)eps_bits; float eps; __builtin_memcpy(&eps, &eb, 4);\n"
      "    void *args[9] = { &d_xout, &d_out_b, &d_out_fp8, &d_scales, &d_in, &d_add, &d_w, &c32, &eps };\n"
      "    lat_cu_launch(\"cuLaunchKernel(rmsnorm_fp8_bf16)\", fn, r32, 1, 256, 1, args);\n"
      "}\n" },
    { "gpu_relu2_fp8_bf16", GPU_MOD_FP8_OPS,
      "void gpu_relu2_fp8_bf16(uint64_t d_out_b, uint64_t d_out_fp8, uint64_t d_scales, uint64_t d_in, int64_t rows, int64_t cols) {\n"
      "    uint32_t r32 = lat_cu_dim(\"gpu_relu2_fp8_bf16\", rows), c32 = lat_cu_dim(\"gpu_relu2_fp8_bf16\", cols);\n"
      "    if (r32 == 0 || c32 == 0) return;\n"
      "    void *fn = lat_cuda_get_fn(k_ptx_fp8_ops, \"lat_relu2_fp8_bf16\");\n"
      "    void *args[5] = { &d_out_b, &d_out_fp8, &d_scales, &d_in, &c32 };\n"
      "    lat_cu_launch(\"cuLaunchKernel(relu2_fp8_bf16)\", fn, r32, 1, 256, 1, args);\n"
      "}\n" },
    { "gpu_gemm_nvfp4_ex", GPU_MOD_NVFP4,
      "void gpu_gemm_nvfp4_ex(uint64_t d_C, uint64_t d_Aq, uint64_t d_Bq, uint64_t d_SA, uint64_t d_SB,\n"
      "                       uint64_t d_stA, uint64_t d_stB, int64_t m_n, int64_t k_flags) {\n"
      "    uint32_t m32 = (uint32_t)((uint64_t)m_n >> 32), n32 = (uint32_t)m_n;\n"
      "    uint32_t k32 = (uint32_t)((uint64_t)k_flags >> 32), fl = (uint32_t)k_flags;\n"
      "    if (m32 == 0 || n32 == 0 || k32 == 0) return;\n"
      "    void *fn = lat_cuda_get_fn(k_ptx_nvfp4, \"lat_gemm_nvfp4\");\n"
      "    void *args[11] = { &d_C, &d_Aq, &d_Bq, &d_SA, &d_SB, &d_stA, &d_stB, &m32, &n32, &k32, &fl };\n"
      "    unsigned gx = lat_cu_blocks(n32, 128), gy = lat_cu_blocks(m32, 128), gz = 1;\n"
      "    if ((fl & 1u) != 0 && (m32 & 127u) == 0 && (n32 & 127u) == 0 && k32 >= 4096u && (k32 & 127u) == 0) {\n"
      "        uint32_t tiles = gx * gy;\n"
      "        if (tiles < 512u) {\n"
      "            uint32_t target = (tiles <= 64u) ? 512u : 384u;\n"
      "            uint32_t sk = (target + tiles - 1u) / tiles;\n"
      "            uint32_t k128 = k32 >> 7, best = 1u;\n"
      "            for (uint32_t c = 2u; c <= 16u && c <= sk; c <<= 1) {\n"
      "                if ((k128 & (c - 1u)) == 0 && (k32 / c) >= 1024u) best = c;\n"
      "            }\n"
      "            gz = best;\n"
      "        }\n"
      "    }\n"
      "    lat_cu_launch_z_smem(\"cuLaunchKernel(gemm_nvfp4)\", fn, gx, gy, gz, 256, 1, 55296u, args);\n"
      "}\n" },
    { "gpu_quant_nvfp4", GPU_MOD_NVFP4,
      "void gpu_quant_nvfp4(uint64_t d_q, uint64_t d_s, uint64_t d_scale, uint64_t d_in, int64_t rows, int64_t cols, int64_t sr_seed) {\n"
      "    uint32_t r32 = lat_cu_dim(\"gpu_quant_nvfp4\", rows), c32 = lat_cu_dim(\"gpu_quant_nvfp4\", cols);\n"
      "    if (r32 == 0 || c32 == 0) return;\n"
      "    uint32_t n_vec4 = (uint32_t)(((uint64_t)r32 * c32) >> 2);\n"
      "    uint32_t seed32 = (uint32_t)sr_seed;\n"
      "    void *fn = lat_cuda_get_fn(k_ptx_nvfp4, \"lat_quant_nvfp4\");\n"
      "    void *args[6] = { &d_q, &d_s, &d_scale, &d_in, &n_vec4, &seed32 };\n"
      "    lat_cu_launch(\"cuLaunchKernel(quant_nvfp4)\", fn, lat_cu_blocks(n_vec4, 256), 1, 256, 1, args);\n"
      "}\n" },
    { "gpu_transpose_quant_nvfp4", GPU_MOD_NVFP4,
      "void gpu_transpose_quant_nvfp4(uint64_t d_qt, uint64_t d_st, uint64_t d_scale, uint64_t d_in, int64_t rows, int64_t cols, int64_t sr_seed) {\n"
      "    uint32_t r32 = lat_cu_dim(\"gpu_transpose_quant_nvfp4\", rows), c32 = lat_cu_dim(\"gpu_transpose_quant_nvfp4\", cols);\n"
      "    if (r32 == 0 || c32 == 0) return;\n"
      "    uint32_t seed32 = (uint32_t)sr_seed;\n"
      "    void *fn = lat_cuda_get_fn(k_ptx_nvfp4, \"lat_transpose_quant_nvfp4\");\n"
      "    void *args[7] = { &d_qt, &d_st, &d_scale, &d_in, &r32, &c32, &seed32 };\n"
      "    lat_cu_launch(\"cuLaunchKernel(tr_quant_nvfp4)\", fn, lat_cu_blocks(c32, 32), lat_cu_blocks(r32, 32), 256, 1, args);\n"
      "}\n" },
    { "gpu_rmsnorm_nvfp4", GPU_MOD_NVFP4,
      "void gpu_rmsnorm_nvfp4(uint64_t d_out_f32, uint64_t d_out_q, uint64_t d_out_s, uint64_t d_scale,\n"
      "                       uint64_t d_in, uint64_t d_w, int64_t rows_cols, int64_t eps_bits) {\n"
      "    uint32_t r32 = (uint32_t)((uint64_t)rows_cols >> 32), c32 = (uint32_t)rows_cols;\n"
      "    if (r32 == 0 || c32 == 0) return;\n"
      "    void *fn = lat_cuda_get_fn(k_ptx_nvfp4, \"lat_rmsnorm_nvfp4\");\n"
      "    uint32_t eb = (uint32_t)eps_bits; float eps; __builtin_memcpy(&eps, &eb, 4);\n"
      "    void *args[8] = { &d_out_f32, &d_out_q, &d_out_s, &d_scale, &d_in, &d_w, &c32, &eps };\n"
      "    lat_cu_launch(\"cuLaunchKernel(rmsnorm_nvfp4)\", fn, r32, 1, 256, 1, args);\n"
      "}\n" },
    { "gpu_relu2_nvfp4", GPU_MOD_NVFP4,
      "void gpu_relu2_nvfp4(uint64_t d_out_f32, uint64_t d_out_q, uint64_t d_out_s, uint64_t d_scale,\n"
      "                     uint64_t d_in, int64_t rows, int64_t cols) {\n"
      "    uint32_t r32 = lat_cu_dim(\"gpu_relu2_nvfp4\", rows), c32 = lat_cu_dim(\"gpu_relu2_nvfp4\", cols);\n"
      "    if (r32 == 0 || c32 == 0) return;\n"
      "    uint32_t n_vec4 = (uint32_t)(((uint64_t)r32 * c32) >> 2);\n"
      "    void *fn = lat_cuda_get_fn(k_ptx_nvfp4, \"lat_relu2_nvfp4\");\n"
      "    void *args[6] = { &d_out_f32, &d_out_q, &d_out_s, &d_scale, &d_in, &n_vec4 };\n"
      "    lat_cu_launch(\"cuLaunchKernel(relu2_nvfp4)\", fn, lat_cu_blocks(n_vec4, 256), 1, 256, 1, args);\n"
      "}\n" },
    { "gpu_quant_dual_nvfp4_bf16", GPU_MOD_NVFP4,
      "void gpu_quant_dual_nvfp4_bf16(uint64_t d_q, uint64_t d_s, uint64_t d_qt, uint64_t d_st,\n"
      "                               uint64_t d_scale, uint64_t d_in, uint64_t d_pre, int64_t r_c, int64_t sc_sr) {\n"
      "    uint32_t r32 = (uint32_t)((uint64_t)r_c >> 32), c32 = (uint32_t)r_c;\n"
      "    uint32_t scb = (uint32_t)((uint64_t)sc_sr >> 32), sr = (uint32_t)sc_sr;\n"
      "    if (r32 == 0 || c32 == 0) return;\n"
      "    float scv; __builtin_memcpy(&scv, &scb, 4);\n"
      "    void *fn = lat_cuda_get_fn(k_ptx_nvfp4, \"lat_quant_dual_nvfp4_bf16\");\n"
      "    void *args[11] = { &d_q, &d_s, &d_qt, &d_st, &d_scale, &d_in, &d_pre, &r32, &c32, &scv, &sr };\n"
      "    lat_cu_launch(\"cuLaunchKernel(quant_dual_nvfp4_bf16)\", fn, lat_cu_blocks(c32, 32), lat_cu_blocks(r32, 32), 256, 1, args);\n"
      "}\n" },
    { "gpu_rmsnorm_nvfp4_bf16", GPU_MOD_NVFP4,
      "void gpu_rmsnorm_nvfp4_bf16(uint64_t d_xout, uint64_t d_out_b, uint64_t d_out_q, uint64_t d_out_s,\n"
      "                            uint64_t d_scale, uint64_t d_in, uint64_t d_add, uint64_t d_w, int64_t r_c, int64_t eps_bits) {\n"
      "    uint32_t r32 = (uint32_t)((uint64_t)r_c >> 32), c32 = (uint32_t)r_c;\n"
      "    if (r32 == 0 || c32 == 0) return;\n"
      "    void *fn = lat_cuda_get_fn(k_ptx_nvfp4, \"lat_rmsnorm_nvfp4_bf16\");\n"
      "    uint32_t eb = (uint32_t)eps_bits, rht = (uint32_t)((uint64_t)eps_bits >> 32);\n"
      "    float eps; __builtin_memcpy(&eps, &eb, 4);\n"
      "    void *args[11] = { &d_xout, &d_out_b, &d_out_q, &d_out_s, &d_scale, &d_in, &d_add, &d_w, &c32, &eps, &rht };\n"
      "    lat_cu_launch(\"cuLaunchKernel(rmsnorm_nvfp4_bf16)\", fn, r32, 1, 256, 1, args);\n"
      "}\n" },
    { "gpu_relu2_nvfp4_bf16", GPU_MOD_NVFP4,
      "void gpu_relu2_nvfp4_bf16(uint64_t d_out_b, uint64_t d_out_q, uint64_t d_out_s, uint64_t d_scale,\n"
      "                          uint64_t d_in, int64_t rows, int64_t cols) {\n"
      "    uint32_t r32 = lat_cu_dim(\"gpu_relu2_nvfp4_bf16\", rows);\n"
      "    uint32_t rht = (uint32_t)((uint64_t)cols >> 32), c32 = (uint32_t)cols;\n"
      "    if (r32 == 0 || c32 == 0) return;\n"
      "    uint32_t n_vec4 = (uint32_t)(((uint64_t)r32 * c32) >> 2);\n"
      "    void *fn = lat_cuda_get_fn(k_ptx_nvfp4, \"lat_relu2_nvfp4_bf16\");\n"
      "    void *args[7] = { &d_out_b, &d_out_q, &d_out_s, &d_scale, &d_in, &n_vec4, &rht };\n"
      "    lat_cu_launch(\"cuLaunchKernel(relu2_nvfp4_bf16)\", fn, lat_cu_blocks(n_vec4, 256), 1, 256, 1, args);\n"
      "}\n" },
    { "gpu_rmsnorm_bwd_bf16", GPU_MOD_FP8_OPS,
      "void gpu_rmsnorm_bwd_bf16(uint64_t d_dx, uint64_t d_dw, uint64_t d_dy, uint64_t d_in,\n"
      "                          uint64_t d_w, uint64_t d_radd, int64_t r_c) {\n"
      "    uint32_t r32 = (uint32_t)((uint64_t)r_c >> 32), c32 = (uint32_t)r_c;\n"
      "    if (r32 == 0 || c32 == 0) return;\n"
      "    void *fn = lat_cuda_get_fn(k_ptx_fp8_ops, \"lat_rmsnorm_bwd_bf16_s89\");\n"
      "    void *args[8] = { &d_dx, &d_dw, &d_dy, &d_in, &d_w, &d_radd, &c32, &r32 };\n"
      "    uint32_t grid = (c32 <= 1024 && r32 > 384) ? 384 : r32;\n"
      "    lat_cu_launch(\"cuLaunchKernel(rmsnorm_bwd_bf16)\", fn, grid, 1, 256, 1, args);\n"
      "}\n" },
    { "gpu_absmax_scale_bf16", GPU_MOD_FP8_OPS,
      "void gpu_absmax_scale_bf16(uint64_t d_scale, uint64_t d_in, uint64_t d_pre, int64_t n) {\n"
      "    uint32_t n32 = lat_cu_dim(\"gpu_absmax_scale_bf16\", n);\n"
      "    if (n32 == 0) return;\n"
      "    uint32_t n_vec4 = n32 >> 2;\n"
      "    void *fn = lat_cuda_get_fn(k_ptx_fp8_ops, \"lat_absmax_scale_bf16_s89\");\n"
      "    void *args[4] = { &d_scale, &d_in, &d_pre, &n_vec4 };\n"
      "    unsigned grid = lat_cu_blocks(n_vec4, 256); if (grid > 512u) grid = 512u;\n"
      "    lat_cu_launch(\"cuLaunchKernel(absmax_bf16)\", fn, grid, 1, 256, 1, args);\n"
      "}\n" },
};

static bool calls_extern(const UComp *c, const char *name) {
    for (int i = 0; i < c->func_count; i++) {
        if (c->funcs[i].is_extern && strcmp(c->funcs[i].name, name) == 0) return true;
    }
    return false;
}

/* Does the PTX module define `.entry name(`? */
static bool ptx_defines_entry(const char *ptx, const char *name, size_t name_len) {
    for (const char *p = strstr(ptx, ".entry "); p; p = strstr(p + 1, ".entry ")) {
        const char *q = p + strlen(".entry ");
        if (strncmp(q, name, name_len) == 0 && q[name_len] == '(') return true;
    }
    return false;
}

/*
 * Every kernel a wrapper launches appears in its C source as a string literal "lat_..." (passed
 * to lat_cuda_get_fn). Check each one against the generated module, so that a wrapper whose
 * kernel is missing fails the build instead of dying with cuModuleGetFunction at run time.
 */
static bool gpu_wrapper_entries_exist(const char *op_name, const char *wrapper, const char *ptx) {
    for (const char *p = strstr(wrapper, "\"lat_"); p; p = strstr(p + 1, "\"lat_")) {
        const char *name = p + 1;
        size_t len = strcspn(name, "\"");
        if (!ptx_defines_entry(ptx, name, len)) {
            fprintf(stderr, "internal error: built-in GPU op %s launches kernel '%.*s', which its PTX module does not define\n",
                    op_name, (int)len, name);
            return false;
        }
    }
    return true;
}

/* Write only the wrappers the program declares as extern (so it may define the other gpu_* names
 * itself), each preceded once by the PTX module it launches. */
static bool emit_gpu_llm_wrappers(const UComp *c, FILE *rf) {
    for (int m = 0; m < GPU_MOD_COUNT; m++) {
        bool module_written = false;
        for (size_t op = 0; op < sizeof(k_gpu_ops) / sizeof(k_gpu_ops[0]); op++) {
            if ((int)k_gpu_ops[op].module != m || !calls_extern(c, k_gpu_ops[op].name)) continue;
            if (!module_written) {
                char *ptx = NULL;
                size_t len = 0;
                if (!k_gpu_modules[m].emit_ptx(&ptx, &len)) {
                    fprintf(stderr, "error: failed to emit PTX for %s\n", k_gpu_ops[op].name);
                    return false;
                }
                /* Check all the module's wrappers, not only the ones used, so any program that uses
                 * the module catches a stale wrapper */
                for (size_t other = 0; other < sizeof(k_gpu_ops) / sizeof(k_gpu_ops[0]); other++) {
                    if ((int)k_gpu_ops[other].module == m &&
                        !gpu_wrapper_entries_exist(k_gpu_ops[other].name, k_gpu_ops[other].wrapper, ptx)) {
                        free(ptx);
                        return false;
                    }
                }
                emit_c_str_literal(rf, k_gpu_modules[m].ptx_symbol, ptx);
                free(ptx);
                module_written = true;
            }
            fputs(k_gpu_ops[op].wrapper, rf);
        }
    }
    return true;
}

/* A constructor for the generated runtime that exits with a message naming the missing
 * extensions when the CPU (or, for AVX, the OS) lacks one the program's code uses. */
static void write_cpu_check_runtime(FILE *rf, unsigned needed) {
    fprintf(rf, "static const unsigned lat_cpu_needed = 0x%xu;\n", needed);
    static const char k_cpu_check_rt[] =
        "#include <cpuid.h>\n"
        "#include <stdio.h>\n"
        "#include <unistd.h>\n"
        "/* Same bit order as CPU_FEAT_* in unified_compiler.c */\n"
        "static const char *const lat_cpu_feat_names[] = { \"SSE4.2\", \"POPCNT\", \"LZCNT\", \"BMI1\", \"BMI2\", \"AVX\", \"AVX2\", \"FMA\", \"AES\", \"PCLMULQDQ\", \"SHA\" };\n"
        "__attribute__((constructor)) static void lat_check_cpu(void) {\n"
        "    unsigned a, b, c, d, have = 0;\n"
        "    if (__get_cpuid(1, &a, &b, &c, &d)) {\n"
        "        if (c & (1u << 20)) have |= 1u << 0;            /* SSE4.2 */\n"
        "        if (c & (1u << 23)) have |= 1u << 1;            /* POPCNT */\n"
        "        if (c & (1u << 25)) have |= 1u << 8;            /* AES */\n"
        "        if (c & (1u << 1))  have |= 1u << 9;            /* PCLMULQDQ */\n"
        "        /* AVX state must also be enabled by the OS (OSXSAVE + XCR0 bits 1-2) */\n"
        "        int os_avx = 0;\n"
        "        if ((c & (1u << 27)) && (c & (1u << 28))) {\n"
        "            unsigned xlo, xhi;\n"
        "            __asm__ volatile(\"xgetbv\" : \"=a\"(xlo), \"=d\"(xhi) : \"c\"(0));\n"
        "            os_avx = (xlo & 6u) == 6u;\n"
        "        }\n"
        "        if (os_avx) have |= 1u << 5;                    /* AVX */\n"
        "        if (os_avx && (c & (1u << 12))) have |= 1u << 7; /* FMA */\n"
        "        if (__get_cpuid_count(7, 0, &a, &b, &c, &d)) {\n"
        "            if (b & (1u << 3)) have |= 1u << 3;          /* BMI1 */\n"
        "            if (b & (1u << 8)) have |= 1u << 4;          /* BMI2 */\n"
        "            if (os_avx && (b & (1u << 5))) have |= 1u << 6; /* AVX2 */\n"
        "            if (b & (1u << 29)) have |= 1u << 10;         /* SHA */\n"
        "        }\n"
        "    }\n"
        "    if (__get_cpuid(0x80000001u, &a, &b, &c, &d) && (c & (1u << 5))) have |= 1u << 2; /* LZCNT (ABM) */\n"
        "    unsigned missing = lat_cpu_needed & ~have;\n"
        "    if (!missing) return;\n"
        "    fputs(\"error: this program was compiled for a CPU with\", stderr);\n"
        "    for (unsigned i = 0; i < sizeof(lat_cpu_feat_names) / sizeof(lat_cpu_feat_names[0]); i++) {\n"
        "        if (missing & (1u << i)) fprintf(stderr, \" %s\", lat_cpu_feat_names[i]);\n"
        "    }\n"
        "    fputs(\", which this CPU does not support\\n\", stderr);\n"
        "    _exit(1);\n"
        "}\n";
    fwrite(k_cpu_check_rt, 1, sizeof(k_cpu_check_rt) - 1, rf);
}

/* Link the emitted object (plus the optional generated runtime source) into a
 * hosted executable with gcc. `ldflags` is the space-separated list collected from
 * -l/-L/-Wl,/--ldflags options; each whitespace-separated word becomes one argv entry. */
static bool run_hosted_link(const char *obj_path, const char *rt_path, const char *out_path,
                            bool needs_libdl, const char *ldflags) {
    char *flags = strdup(ldflags ? ldflags : "");
    /* Fixed args + every ldflags word (at most one per 2 bytes) + NULL */
    enum { FIXED_ARGS = 10 };
    char **argv = flags ? (char **)malloc((FIXED_ARGS + strlen(flags) / 2 + 2) * sizeof(char *)) : NULL;
    if (!argv) {
        fprintf(stderr, "error: out of memory building the link command\n");
        free(flags);
        return false;
    }
    int argc = 0;
    argv[argc++] = "gcc";
    argv[argc++] = "-no-pie";
    if (rt_path[0]) argv[argc++] = "-O2";
    argv[argc++] = (char *)obj_path;
    if (rt_path[0]) argv[argc++] = (char *)rt_path;
    argv[argc++] = "-o";
    argv[argc++] = (char *)out_path;
    argv[argc++] = "-lm";
    argv[argc++] = "-lpthread";
    if (needs_libdl) argv[argc++] = "-ldl";
    for (char *tok = strtok(flags, " \t\n"); tok; tok = strtok(NULL, " \t\n")) argv[argc++] = tok;
    argv[argc] = NULL;
    bool linked = run_program(argv);
    free(argv);
    free(flags);
    return linked;
}

/* The object file's symbols: c->funcs with each extern under its link name. Entries that
 * end up with the same symbol (a `link "sym"` extern next to a direct `sym` call, or two
 * externs linking to one symbol) become a single symbol, so the object never carries a
 * duplicate; relocations are renumbered to match. The arrays are malloc'd. */
static bool build_object_symbols(const UComp *c, LatElfFunc **out_funcs, int *out_func_count,
                                 LatElfReloc **out_relocs) {
    int n = c->func_count;
    LatElfFunc *syms = (LatElfFunc *)malloc((size_t)(n > 0 ? n : 1) * sizeof(LatElfFunc));
    int *sym_of_func = (int *)malloc((size_t)(n > 0 ? n : 1) * sizeof(int));
    LatElfReloc *relocs = (LatElfReloc *)malloc((size_t)(c->reloc_count > 0 ? c->reloc_count : 1) * sizeof(LatElfReloc));
    if (!syms || !sym_of_func || !relocs) {
        free(syms); free(sym_of_func); free(relocs);
        fprintf(stderr, "error: out of memory building the symbol table\n");
        return false;
    }
    /* Lattice names are unique, so symbols can only collide through a link name */
    bool any_link_name = false;
    for (int i = 0; i < n; i++) any_link_name |= c->func_sigs[i].link_name[0] != '\0';
    int sym_count = 0;
    for (int i = 0; i < n; i++) {
        const LatElfFunc *fn = &c->funcs[i];
        const char *symbol = c->func_sigs[i].link_name[0] ? c->func_sigs[i].link_name : fn->name;
        int same = -1;
        for (int k = 0; any_link_name && k < sym_count && same < 0; k++) {
            if (strcmp(syms[k].name, symbol) == 0) same = k;
        }
        if (same < 0) {
            same = sym_count++;
            syms[same] = *fn;
            copy_str64(syms[same].name, symbol);
        } else if (!fn->is_extern) {
            /* Only externs carry link names, so at most one entry per symbol is defined */
            syms[same].offset = fn->offset;
            syms[same].size = fn->size;
            syms[same].is_extern = false;
        }
        sym_of_func[i] = same;
    }
    for (int r = 0; r < c->reloc_count; r++) {
        relocs[r] = c->relocs[r];
        if (relocs[r].sym_index >= 0) relocs[r].sym_index = sym_of_func[relocs[r].sym_index];
    }
    free(sym_of_func);
    *out_funcs = syms;
    *out_func_count = sym_count;
    *out_relocs = relocs;
    return true;
}

static int find_extern_func(UComp *c, const char *name) {
    for (int i = 0; i < c->func_count; i++) {
        if (c->funcs[i].is_extern && strcmp(c->funcs[i].name, name) == 0) return i;
    }
    return -1;
}

/* Emit zero-dependency 8-wide AVX2 algebraic builtins on demand:
 * __lat_alg_at, __lat_alg_fill, __lat_alg_copy, __lat_alg_iota, __lat_alg_reduce_{sum,min,max} */
static void emit_algebraic_builtins(UComp *c) {
    int fi;
    if ((fi = find_extern_func(c, "__lat_alg_at")) >= 0) {
        while (c->text_len & 15) emit_b(c, 0x90);
        size_t s = c->text_len;
        c->funcs[fi].is_extern = false; c->funcs[fi].offset = s;
        emit_b(c, 0x8B); emit_b(c, 0x04); emit_b(c, 0xB7); /* mov eax, [rdi + rsi*4] */
        emit_ret_or_thunk(c);
        c->funcs[fi].size = c->text_len - s;
    }
    if ((fi = find_extern_func(c, "__lat_alg_fill")) >= 0) {
        c->cpu_features |= CPU_FEAT_AVX | CPU_FEAT_AVX2;
        while (c->text_len & 15) emit_b(c, 0x90);
        size_t s = c->text_len;
        c->funcs[fi].is_extern = false; c->funcs[fi].offset = s;
        emit_b(c, 0xC5); emit_b(c, 0xF9); emit_b(c, 0x6E); emit_b(c, 0xC2);
        emit_b(c, 0xC4); emit_b(c, 0xE2); emit_b(c, 0x7D); emit_b(c, 0x18); emit_b(c, 0xC0);
        size_t vl = c->text_len;
        emit_b(c, 0x48); emit_b(c, 0x83); emit_b(c, 0xFE); emit_b(c, 8);
        emit_b(c, 0x7C); size_t jt = c->text_len; emit_b(c, 0);
        emit_b(c, 0xC5); emit_b(c, 0xFC); emit_b(c, 0x11); emit_b(c, 0x07);
        emit_b(c, 0x48); emit_b(c, 0x83); emit_b(c, 0xC7); emit_b(c, 32);
        emit_b(c, 0x48); emit_b(c, 0x83); emit_b(c, 0xEE); emit_b(c, 8);
        emit_b(c, 0xEB); emit_b(c, (uint8_t)(int8_t)(vl - (c->text_len + 1)));
        c->text[jt] = (uint8_t)(int8_t)(c->text_len - (jt + 1));
        size_t tl = c->text_len;
        emit_b(c, 0x48); emit_b(c, 0x85); emit_b(c, 0xF6);
        emit_b(c, 0x7E); size_t jd = c->text_len; emit_b(c, 0);
        emit_b(c, 0xC5); emit_b(c, 0xFA); emit_b(c, 0x11); emit_b(c, 0x07);
        emit_b(c, 0x48); emit_b(c, 0x83); emit_b(c, 0xC7); emit_b(c, 4);
        emit_b(c, 0x48); emit_b(c, 0xFF); emit_b(c, 0xCE);
        emit_b(c, 0x75); emit_b(c, (uint8_t)(int8_t)(tl - (c->text_len + 1)));
        c->text[jd] = (uint8_t)(int8_t)(c->text_len - (jd + 1));
        emit_b(c, 0xC5); emit_b(c, 0xF8); emit_b(c, 0x77);
        emit_b(c, 0x31); emit_b(c, 0xC0);
        emit_ret_or_thunk(c);
        c->funcs[fi].size = c->text_len - s;
    }
    if ((fi = find_extern_func(c, "__lat_alg_copy")) >= 0) {
        c->cpu_features |= CPU_FEAT_AVX | CPU_FEAT_AVX2;
        while (c->text_len & 15) emit_b(c, 0x90);
        size_t s = c->text_len;
        c->funcs[fi].is_extern = false; c->funcs[fi].offset = s;
        size_t vl = c->text_len;
        emit_b(c, 0x48); emit_b(c, 0x83); emit_b(c, 0xFA); emit_b(c, 8);
        emit_b(c, 0x7C); size_t jt = c->text_len; emit_b(c, 0);
        emit_b(c, 0xC5); emit_b(c, 0xFC); emit_b(c, 0x10); emit_b(c, 0x06);
        emit_b(c, 0xC5); emit_b(c, 0xFC); emit_b(c, 0x11); emit_b(c, 0x07);
        emit_b(c, 0x48); emit_b(c, 0x83); emit_b(c, 0xC6); emit_b(c, 32);
        emit_b(c, 0x48); emit_b(c, 0x83); emit_b(c, 0xC7); emit_b(c, 32);
        emit_b(c, 0x48); emit_b(c, 0x83); emit_b(c, 0xEA); emit_b(c, 8);
        emit_b(c, 0xEB); emit_b(c, (uint8_t)(int8_t)(vl - (c->text_len + 1)));
        c->text[jt] = (uint8_t)(int8_t)(c->text_len - (jt + 1));
        size_t tl = c->text_len;
        emit_b(c, 0x48); emit_b(c, 0x85); emit_b(c, 0xD2);
        emit_b(c, 0x7E); size_t jd = c->text_len; emit_b(c, 0);
        emit_b(c, 0xC5); emit_b(c, 0xFA); emit_b(c, 0x10); emit_b(c, 0x06);
        emit_b(c, 0xC5); emit_b(c, 0xFA); emit_b(c, 0x11); emit_b(c, 0x07);
        emit_b(c, 0x48); emit_b(c, 0x83); emit_b(c, 0xC6); emit_b(c, 4);
        emit_b(c, 0x48); emit_b(c, 0x83); emit_b(c, 0xC7); emit_b(c, 4);
        emit_b(c, 0x48); emit_b(c, 0xFF); emit_b(c, 0xCA);
        emit_b(c, 0x75); emit_b(c, (uint8_t)(int8_t)(tl - (c->text_len + 1)));
        c->text[jd] = (uint8_t)(int8_t)(c->text_len - (jd + 1));
        emit_b(c, 0xC5); emit_b(c, 0xF8); emit_b(c, 0x77);
        emit_b(c, 0x31); emit_b(c, 0xC0);
        emit_ret_or_thunk(c);
        c->funcs[fi].size = c->text_len - s;
    }
    if ((fi = find_extern_func(c, "__lat_alg_iota")) >= 0) {
        c->cpu_features |= CPU_FEAT_AVX | CPU_FEAT_AVX2 | CPU_FEAT_FMA;
        static const float iota_consts[9] = {0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
        size_t iro = add_rodata_bytes(c, iota_consts, sizeof(iota_consts), 32);
        while (c->text_len & 15) emit_b(c, 0x90);
        size_t s = c->text_len;
        c->funcs[fi].is_extern = false; c->funcs[fi].offset = s;
        emit_b(c, 0x48); emit_b(c, 0x8D); emit_b(c, 0x05);
        add_reloc(c, c->text_len, -1, R_X86_64_PC32, (int64_t)iro - 4);
        emit_u32(c, 0);
        emit_b(c, 0xC5); emit_b(c, 0xF9); emit_b(c, 0x6E); emit_b(c, 0xCA);
        emit_b(c, 0xC4); emit_b(c, 0xE2); emit_b(c, 0x7D); emit_b(c, 0x18); emit_b(c, 0xC9);
        emit_b(c, 0xC5); emit_b(c, 0xF9); emit_b(c, 0x6E); emit_b(c, 0xD1);
        emit_b(c, 0xC4); emit_b(c, 0xE2); emit_b(c, 0x7D); emit_b(c, 0x18); emit_b(c, 0xD2);
        emit_b(c, 0xC5); emit_b(c, 0xFC); emit_b(c, 0x10); emit_b(c, 0x00);
        emit_b(c, 0xC4); emit_b(c, 0xE2); emit_b(c, 0x6D); emit_b(c, 0xA8); emit_b(c, 0xC1);
        emit_b(c, 0xC4); emit_b(c, 0xE2); emit_b(c, 0x7D); emit_b(c, 0x18); emit_b(c, 0x58); emit_b(c, 32);
        emit_b(c, 0xC5); emit_b(c, 0xE4); emit_b(c, 0x59); emit_b(c, 0xDA);
        size_t vl = c->text_len;
        emit_b(c, 0x48); emit_b(c, 0x83); emit_b(c, 0xFE); emit_b(c, 8);
        emit_b(c, 0x7C); size_t jt = c->text_len; emit_b(c, 0);
        emit_b(c, 0xC5); emit_b(c, 0xFC); emit_b(c, 0x11); emit_b(c, 0x07);
        emit_b(c, 0xC5); emit_b(c, 0xFC); emit_b(c, 0x58); emit_b(c, 0xC3);
        emit_b(c, 0x48); emit_b(c, 0x83); emit_b(c, 0xC7); emit_b(c, 32);
        emit_b(c, 0x48); emit_b(c, 0x83); emit_b(c, 0xEE); emit_b(c, 8);
        emit_b(c, 0xEB); emit_b(c, (uint8_t)(int8_t)(vl - (c->text_len + 1)));
        c->text[jt] = (uint8_t)(int8_t)(c->text_len - (jt + 1));
        size_t tl = c->text_len;
        emit_b(c, 0x48); emit_b(c, 0x85); emit_b(c, 0xF6);
        emit_b(c, 0x7E); size_t jd = c->text_len; emit_b(c, 0);
        emit_b(c, 0xC5); emit_b(c, 0xFA); emit_b(c, 0x11); emit_b(c, 0x07);
        emit_b(c, 0xC5); emit_b(c, 0xFA); emit_b(c, 0x58); emit_b(c, 0xC2);
        emit_b(c, 0x48); emit_b(c, 0x83); emit_b(c, 0xC7); emit_b(c, 4);
        emit_b(c, 0x48); emit_b(c, 0xFF); emit_b(c, 0xCE);
        emit_b(c, 0x75); emit_b(c, (uint8_t)(int8_t)(tl - (c->text_len + 1)));
        c->text[jd] = (uint8_t)(int8_t)(c->text_len - (jd + 1));
        emit_b(c, 0xC5); emit_b(c, 0xF8); emit_b(c, 0x77);
        emit_b(c, 0x31); emit_b(c, 0xC0);
        emit_ret_or_thunk(c);
        c->funcs[fi].size = c->text_len - s;
    }
    const char *rnames[3] = { "__lat_alg_reduce_sum", "__lat_alg_reduce_min", "__lat_alg_reduce_max" };
    const uint8_t rops[3] = { 0x58, 0x5D, 0x5F };
    const uint32_t rids[3] = { 0x00000000u, 0x7F800000u, 0xFF800000u };
    for (int r = 0; r < 3; r++) {
        if ((fi = find_extern_func(c, rnames[r])) < 0) continue;
        c->cpu_features |= CPU_FEAT_AVX | CPU_FEAT_AVX2;
        while (c->text_len & 15) emit_b(c, 0x90);
        size_t s = c->text_len;
        c->funcs[fi].is_extern = false; c->funcs[fi].offset = s;
        if (r == 0) {
            emit_b(c, 0xC5); emit_b(c, 0xFC); emit_b(c, 0x57); emit_b(c, 0xC0);
        } else {
            emit_b(c, 0xB8); emit_u32(c, rids[r]);
            emit_b(c, 0xC5); emit_b(c, 0xF9); emit_b(c, 0x6E); emit_b(c, 0xC0);
            emit_b(c, 0xC4); emit_b(c, 0xE2); emit_b(c, 0x7D); emit_b(c, 0x18); emit_b(c, 0xC0);
        }
        size_t vl = c->text_len;
        emit_b(c, 0x48); emit_b(c, 0x83); emit_b(c, 0xFE); emit_b(c, 8);
        emit_b(c, 0x7C); size_t jh = c->text_len; emit_b(c, 0);
        emit_b(c, 0xC5); emit_b(c, 0xFC); emit_b(c, rops[r]); emit_b(c, 0x07);
        emit_b(c, 0x48); emit_b(c, 0x83); emit_b(c, 0xC7); emit_b(c, 32);
        emit_b(c, 0x48); emit_b(c, 0x83); emit_b(c, 0xEE); emit_b(c, 8);
        emit_b(c, 0xEB); emit_b(c, (uint8_t)(int8_t)(vl - (c->text_len + 1)));
        c->text[jh] = (uint8_t)(int8_t)(c->text_len - (jh + 1));
        emit_b(c, 0xC4); emit_b(c, 0xE3); emit_b(c, 0x7D); emit_b(c, 0x19); emit_b(c, 0xC1); emit_b(c, 0x01);
        emit_b(c, 0xC5); emit_b(c, 0xF8); emit_b(c, rops[r]); emit_b(c, 0xC1);
        emit_b(c, 0xC5); emit_b(c, 0xF8); emit_b(c, 0xC6); emit_b(c, 0xC8); emit_b(c, 0xEE);
        emit_b(c, 0xC5); emit_b(c, 0xF8); emit_b(c, rops[r]); emit_b(c, 0xC1);
        emit_b(c, 0xC5); emit_b(c, 0xF8); emit_b(c, 0xC6); emit_b(c, 0xC8); emit_b(c, 0x55);
        emit_b(c, 0xC5); emit_b(c, 0xFA); emit_b(c, rops[r]); emit_b(c, 0xC1);
        size_t tl = c->text_len;
        emit_b(c, 0x48); emit_b(c, 0x85); emit_b(c, 0xF6);
        emit_b(c, 0x7E); size_t jd = c->text_len; emit_b(c, 0);
        emit_b(c, 0xC5); emit_b(c, 0xFA); emit_b(c, rops[r]); emit_b(c, 0x07);
        emit_b(c, 0x48); emit_b(c, 0x83); emit_b(c, 0xC7); emit_b(c, 4);
        emit_b(c, 0x48); emit_b(c, 0xFF); emit_b(c, 0xCE);
        emit_b(c, 0x75); emit_b(c, (uint8_t)(int8_t)(tl - (c->text_len + 1)));
        c->text[jd] = (uint8_t)(int8_t)(c->text_len - (jd + 1));
        emit_b(c, 0xC5); emit_b(c, 0xF9); emit_b(c, 0x7E); emit_b(c, 0xC0);
        emit_b(c, 0xC5); emit_b(c, 0xF8); emit_b(c, 0x77);
        emit_ret_or_thunk(c);
        c->funcs[fi].size = c->text_len - s;
    }
    /* Zen 3 / Modern x86-64 Hardware Silicon Builtins:
     * F16C (f16_to_f32 / f32_to_f16), 256-bit VAES (vaesenc256 / vaesdec256),
     * 256-bit VPCLMULQDQ (vpclmul256), RDRAND (rdrand64), RDSEED (rdseed64), ADX (adx_add128). */
    if ((fi = find_extern_func(c, "f16_to_f32")) >= 0) {
        c->cpu_features |= CPU_FEAT_AVX | CPU_FEAT_AVX2;
        while (c->text_len & 15) emit_b(c, 0x90);
        size_t s = c->text_len;
        c->funcs[fi].is_extern = false; c->funcs[fi].offset = s;
        size_t vl = c->text_len;
        emit_b(c, 0x48); emit_b(c, 0x83); emit_b(c, 0xFA); emit_b(c, 8); /* cmp rdx, 8 */
        emit_b(c, 0x7C); size_t jt = c->text_len; emit_b(c, 0);
        emit_b(c, 0xC4); emit_b(c, 0xE2); emit_b(c, 0x7D); emit_b(c, 0x13); emit_b(c, 0x06); /* vcvtph2ps ymm0, [rsi] */
        emit_b(c, 0xC5); emit_b(c, 0xFC); emit_b(c, 0x11); emit_b(c, 0x07); /* vmovups [rdi], ymm0 */
        emit_b(c, 0x48); emit_b(c, 0x83); emit_b(c, 0xC6); emit_b(c, 16);
        emit_b(c, 0x48); emit_b(c, 0x83); emit_b(c, 0xC7); emit_b(c, 32);
        emit_b(c, 0x48); emit_b(c, 0x83); emit_b(c, 0xEA); emit_b(c, 8);
        emit_b(c, 0xEB); emit_b(c, (uint8_t)(int8_t)(vl - (c->text_len + 1)));
        c->text[jt] = (uint8_t)(int8_t)(c->text_len - (jt + 1));
        size_t tl = c->text_len;
        emit_b(c, 0x48); emit_b(c, 0x85); emit_b(c, 0xD2);
        emit_b(c, 0x7E); size_t jd = c->text_len; emit_b(c, 0);
        emit_b(c, 0x0F); emit_b(c, 0xB7); emit_b(c, 0x06); /* movzx eax, word [rsi] */
        emit_b(c, 0xC5); emit_b(c, 0xF9); emit_b(c, 0x6E); emit_b(c, 0xC0); /* vmovd xmm0, eax */
        emit_b(c, 0xC4); emit_b(c, 0xE2); emit_b(c, 0x79); emit_b(c, 0x13); emit_b(c, 0xC0); /* vcvtph2ps xmm0, xmm0 */
        emit_b(c, 0xC5); emit_b(c, 0xFA); emit_b(c, 0x11); emit_b(c, 0x07); /* vmovss [rdi], xmm0 */
        emit_b(c, 0x48); emit_b(c, 0x83); emit_b(c, 0xC6); emit_b(c, 2);
        emit_b(c, 0x48); emit_b(c, 0x83); emit_b(c, 0xC7); emit_b(c, 4);
        emit_b(c, 0x48); emit_b(c, 0xFF); emit_b(c, 0xCA);
        emit_b(c, 0x75); emit_b(c, (uint8_t)(int8_t)(tl - (c->text_len + 1)));
        c->text[jd] = (uint8_t)(int8_t)(c->text_len - (jd + 1));
        emit_b(c, 0xC5); emit_b(c, 0xF8); emit_b(c, 0x77);
        emit_b(c, 0x31); emit_b(c, 0xC0);
        emit_ret_or_thunk(c);
        c->funcs[fi].size = c->text_len - s;
    }
    if ((fi = find_extern_func(c, "f32_to_f16")) >= 0) {
        c->cpu_features |= CPU_FEAT_AVX | CPU_FEAT_AVX2;
        while (c->text_len & 15) emit_b(c, 0x90);
        size_t s = c->text_len;
        c->funcs[fi].is_extern = false; c->funcs[fi].offset = s;
        size_t vl = c->text_len;
        emit_b(c, 0x48); emit_b(c, 0x83); emit_b(c, 0xFA); emit_b(c, 8);
        emit_b(c, 0x7C); size_t jt = c->text_len; emit_b(c, 0);
        emit_b(c, 0xC5); emit_b(c, 0xFC); emit_b(c, 0x10); emit_b(c, 0x06); /* vmovups ymm0, [rsi] */
        emit_b(c, 0xC4); emit_b(c, 0xE3); emit_b(c, 0x7D); emit_b(c, 0x1D); emit_b(c, 0x07); emit_b(c, 0x00); /* vcvtps2ph [rdi], ymm0, 0 */
        emit_b(c, 0x48); emit_b(c, 0x83); emit_b(c, 0xC6); emit_b(c, 32);
        emit_b(c, 0x48); emit_b(c, 0x83); emit_b(c, 0xC7); emit_b(c, 16);
        emit_b(c, 0x48); emit_b(c, 0x83); emit_b(c, 0xEA); emit_b(c, 8);
        emit_b(c, 0xEB); emit_b(c, (uint8_t)(int8_t)(vl - (c->text_len + 1)));
        c->text[jt] = (uint8_t)(int8_t)(c->text_len - (jt + 1));
        size_t tl = c->text_len;
        emit_b(c, 0x48); emit_b(c, 0x85); emit_b(c, 0xD2);
        emit_b(c, 0x7E); size_t jd = c->text_len; emit_b(c, 0);
        emit_b(c, 0xC5); emit_b(c, 0xFA); emit_b(c, 0x10); emit_b(c, 0x06); /* vmovss xmm0, [rsi] */
        emit_b(c, 0xC4); emit_b(c, 0xE3); emit_b(c, 0x79); emit_b(c, 0x1D); emit_b(c, 0xC0); emit_b(c, 0x00); /* vcvtps2ph xmm0, xmm0, 0 */
        emit_b(c, 0xC5); emit_b(c, 0xF9); emit_b(c, 0x7E); emit_b(c, 0xC0); /* vmovd eax, xmm0 */
        emit_b(c, 0x66); emit_b(c, 0x89); emit_b(c, 0x07); /* mov [rdi], ax */
        emit_b(c, 0x48); emit_b(c, 0x83); emit_b(c, 0xC6); emit_b(c, 4);
        emit_b(c, 0x48); emit_b(c, 0x83); emit_b(c, 0xC7); emit_b(c, 2);
        emit_b(c, 0x48); emit_b(c, 0xFF); emit_b(c, 0xCA);
        emit_b(c, 0x75); emit_b(c, (uint8_t)(int8_t)(tl - (c->text_len + 1)));
        c->text[jd] = (uint8_t)(int8_t)(c->text_len - (jd + 1));
        emit_b(c, 0xC5); emit_b(c, 0xF8); emit_b(c, 0x77);
        emit_b(c, 0x31); emit_b(c, 0xC0);
        emit_ret_or_thunk(c);
        c->funcs[fi].size = c->text_len - s;
    }
    if ((fi = find_extern_func(c, "vaesenc256")) >= 0) {
        c->cpu_features |= CPU_FEAT_AVX | CPU_FEAT_AVX2 | CPU_FEAT_AES;
        while (c->text_len & 15) emit_b(c, 0x90);
        size_t s = c->text_len;
        c->funcs[fi].is_extern = false; c->funcs[fi].offset = s;
        emit_b(c, 0xC5); emit_b(c, 0xFE); emit_b(c, 0x6F); emit_b(c, 0x06); /* vmovdqu ymm0, [rsi] */
        emit_b(c, 0xC5); emit_b(c, 0xFE); emit_b(c, 0x6F); emit_b(c, 0x0A); /* vmovdqu ymm1, [rdx] */
        emit_b(c, 0xC4); emit_b(c, 0xE2); emit_b(c, 0x7D); emit_b(c, 0xDC); emit_b(c, 0xC1); /* vaesenc ymm0, ymm0, ymm1 */
        emit_b(c, 0xC5); emit_b(c, 0xFE); emit_b(c, 0x7F); emit_b(c, 0x07); /* vmovdqu [rdi], ymm0 */
        emit_b(c, 0xC5); emit_b(c, 0xF8); emit_b(c, 0x77);
        emit_b(c, 0x31); emit_b(c, 0xC0);
        emit_ret_or_thunk(c);
        c->funcs[fi].size = c->text_len - s;
    }
    if ((fi = find_extern_func(c, "vaesdec256")) >= 0) {
        c->cpu_features |= CPU_FEAT_AVX | CPU_FEAT_AVX2 | CPU_FEAT_AES;
        while (c->text_len & 15) emit_b(c, 0x90);
        size_t s = c->text_len;
        c->funcs[fi].is_extern = false; c->funcs[fi].offset = s;
        emit_b(c, 0xC5); emit_b(c, 0xFE); emit_b(c, 0x6F); emit_b(c, 0x06);
        emit_b(c, 0xC5); emit_b(c, 0xFE); emit_b(c, 0x6F); emit_b(c, 0x0A);
        emit_b(c, 0xC4); emit_b(c, 0xE2); emit_b(c, 0x7D); emit_b(c, 0xDE); emit_b(c, 0xC1); /* vaesdec ymm0, ymm0, ymm1 */
        emit_b(c, 0xC5); emit_b(c, 0xFE); emit_b(c, 0x7F); emit_b(c, 0x07);
        emit_b(c, 0xC5); emit_b(c, 0xF8); emit_b(c, 0x77);
        emit_b(c, 0x31); emit_b(c, 0xC0);
        emit_ret_or_thunk(c);
        c->funcs[fi].size = c->text_len - s;
    }
    if ((fi = find_extern_func(c, "vpclmul256")) >= 0) {
        c->cpu_features |= CPU_FEAT_AVX | CPU_FEAT_AVX2 | CPU_FEAT_PCLMUL;
        while (c->text_len & 15) emit_b(c, 0x90);
        size_t s = c->text_len;
        c->funcs[fi].is_extern = false; c->funcs[fi].offset = s;
        emit_b(c, 0xC5); emit_b(c, 0xFE); emit_b(c, 0x6F); emit_b(c, 0x06);
        emit_b(c, 0xC5); emit_b(c, 0xFE); emit_b(c, 0x6F); emit_b(c, 0x0A);
        emit_b(c, 0xC4); emit_b(c, 0xE3); emit_b(c, 0x7D); emit_b(c, 0x44); emit_b(c, 0xC1); emit_b(c, 0x00); /* vpclmulqdq ymm0, ymm0, ymm1, 0 */
        emit_b(c, 0xC5); emit_b(c, 0xFE); emit_b(c, 0x7F); emit_b(c, 0x07);
        emit_b(c, 0xC5); emit_b(c, 0xF8); emit_b(c, 0x77);
        emit_b(c, 0x31); emit_b(c, 0xC0);
        emit_ret_or_thunk(c);
        c->funcs[fi].size = c->text_len - s;
    }
    if ((fi = find_extern_func(c, "rdrand64")) >= 0) {
        while (c->text_len & 15) emit_b(c, 0x90);
        size_t s = c->text_len;
        c->funcs[fi].is_extern = false; c->funcs[fi].offset = s;
        emit_b(c, 0x48); emit_b(c, 0x0F); emit_b(c, 0xC7); emit_b(c, 0xF0); /* rdrand rax */
        emit_b(c, 0x73); emit_b(c, 0xFA); /* jnc -6 (retry until CF=1) */
        emit_ret_or_thunk(c);
        c->funcs[fi].size = c->text_len - s;
    }
    if ((fi = find_extern_func(c, "rdseed64")) >= 0) {
        while (c->text_len & 15) emit_b(c, 0x90);
        size_t s = c->text_len;
        c->funcs[fi].is_extern = false; c->funcs[fi].offset = s;
        emit_b(c, 0x48); emit_b(c, 0x0F); emit_b(c, 0xC7); emit_b(c, 0xF8); /* rdseed rax */
        emit_b(c, 0x73); emit_b(c, 0xFA); /* jnc -6 */
        emit_ret_or_thunk(c);
        c->funcs[fi].size = c->text_len - s;
    }
    if ((fi = find_extern_func(c, "adx_add128")) >= 0) {
        while (c->text_len & 15) emit_b(c, 0x90);
        size_t s = c->text_len;
        c->funcs[fi].is_extern = false; c->funcs[fi].offset = s;
        emit_b(c, 0x31); emit_b(c, 0xC0); /* xor eax, eax (clears CF & OF) */
        emit_b(c, 0x4C); emit_b(c, 0x8B); emit_b(c, 0x06); /* mov r8, [rsi] */
        emit_b(c, 0x66); emit_b(c, 0x4C); emit_b(c, 0x0F); emit_b(c, 0x38); emit_b(c, 0xF6); emit_b(c, 0x02); /* adcx r8, [rdx] */
        emit_b(c, 0x4C); emit_b(c, 0x89); emit_b(c, 0x07); /* mov [rdi], r8 */
        emit_b(c, 0x4C); emit_b(c, 0x8B); emit_b(c, 0x4E); emit_b(c, 8); /* mov r9, [rsi+8] */
        emit_b(c, 0x66); emit_b(c, 0x4C); emit_b(c, 0x0F); emit_b(c, 0x38); emit_b(c, 0xF6); emit_b(c, 0x4A); emit_b(c, 8); /* adcx r9, [rdx+8] */
        emit_b(c, 0x4C); emit_b(c, 0x89); emit_b(c, 0x4F); emit_b(c, 8); /* mov [rdi+8], r9 */
        emit_b(c, 0x0F); emit_b(c, 0x92); emit_b(c, 0xC0); /* setc al */
        emit_ret_or_thunk(c);
        c->funcs[fi].size = c->text_len - s;
    }
    /* Sparse Algebra Builtins: gather (AVX2 vpgatherdps), scatter, compact (stream compaction)
     * plus Hardware State Machine MMIO (mmio_read32 / mmio_write32 with mfence)! */
    if ((fi = find_extern_func(c, "__lat_alg_gather")) >= 0) {
        /* gather(float *dst [rdi], const float *src [rsi], const int32_t *idx [rdx], int64_t N [rcx]) */
        c->cpu_features |= CPU_FEAT_AVX | CPU_FEAT_AVX2;
        while (c->text_len & 15) emit_b(c, 0x90);
        size_t s = c->text_len;
        c->funcs[fi].is_extern = false; c->funcs[fi].offset = s;
        size_t vl = c->text_len;
        emit_b(c, 0x48); emit_b(c, 0x83); emit_b(c, 0xF9); emit_b(c, 8); /* cmp rcx, 8 */
        emit_b(c, 0x7C); size_t jt = c->text_len; emit_b(c, 0);
        emit_b(c, 0xC5); emit_b(c, 0xFE); emit_b(c, 0x6F); emit_b(c, 0x0A); /* vmovdqu ymm1, [rdx] */
        emit_b(c, 0xC5); emit_b(c, 0xED); emit_b(c, 0x76); emit_b(c, 0xD2); /* vpcmpeqd ymm2, ymm2, ymm2 (all-1s mask) */
        emit_b(c, 0xC4); emit_b(c, 0xE2); emit_b(c, 0x6D); emit_b(c, 0x92); emit_b(c, 0x04); emit_b(c, 0x8E); /* vpgatherdps ymm0, [rsi+ymm1*4], ymm2 */
        emit_b(c, 0xC5); emit_b(c, 0xFC); emit_b(c, 0x11); emit_b(c, 0x07); /* vmovups [rdi], ymm0 */
        emit_b(c, 0x48); emit_b(c, 0x83); emit_b(c, 0xC2); emit_b(c, 32);
        emit_b(c, 0x48); emit_b(c, 0x83); emit_b(c, 0xC7); emit_b(c, 32);
        emit_b(c, 0x48); emit_b(c, 0x83); emit_b(c, 0xE9); emit_b(c, 8);
        emit_b(c, 0xEB); emit_b(c, (uint8_t)(int8_t)(vl - (c->text_len + 1)));
        c->text[jt] = (uint8_t)(int8_t)(c->text_len - (jt + 1));
        size_t tl = c->text_len;
        emit_b(c, 0x48); emit_b(c, 0x85); emit_b(c, 0xC9); /* test rcx, rcx */
        emit_b(c, 0x7E); size_t jd = c->text_len; emit_b(c, 0);
        emit_b(c, 0x48); emit_b(c, 0x63); emit_b(c, 0x02); /* movsxd rax, dword [rdx] */
        emit_b(c, 0x8B); emit_b(c, 0x04); emit_b(c, 0x86); /* mov eax, [rsi+rax*4] */
        emit_b(c, 0x89); emit_b(c, 0x07); /* mov [rdi], eax */
        emit_b(c, 0x48); emit_b(c, 0x83); emit_b(c, 0xC2); emit_b(c, 4);
        emit_b(c, 0x48); emit_b(c, 0x83); emit_b(c, 0xC7); emit_b(c, 4);
        emit_b(c, 0x48); emit_b(c, 0xFF); emit_b(c, 0xC9);
        emit_b(c, 0x75); emit_b(c, (uint8_t)(int8_t)(tl - (c->text_len + 1)));
        c->text[jd] = (uint8_t)(int8_t)(c->text_len - (jd + 1));
        emit_b(c, 0xC5); emit_b(c, 0xF8); emit_b(c, 0x77);
        emit_b(c, 0x31); emit_b(c, 0xC0);
        emit_ret_or_thunk(c);
        c->funcs[fi].size = c->text_len - s;
    }
    if ((fi = find_extern_func(c, "__lat_alg_scatter")) >= 0) {
        /* scatter(float *dst [rdi], const float *src [rsi], const int32_t *idx [rdx], int64_t N [rcx]) */
        while (c->text_len & 15) emit_b(c, 0x90);
        size_t s = c->text_len;
        c->funcs[fi].is_extern = false; c->funcs[fi].offset = s;
        size_t tl = c->text_len;
        emit_b(c, 0x48); emit_b(c, 0x85); emit_b(c, 0xC9);
        emit_b(c, 0x7E); size_t jd = c->text_len; emit_b(c, 0);
        emit_b(c, 0x48); emit_b(c, 0x63); emit_b(c, 0x02); /* movsxd rax, dword [rdx] */
        emit_b(c, 0x44); emit_b(c, 0x8B); emit_b(c, 0x06); /* mov r8d, [rsi] */
        emit_b(c, 0x44); emit_b(c, 0x89); emit_b(c, 0x04); emit_b(c, 0x87); /* mov [rdi+rax*4], r8d */
        emit_b(c, 0x48); emit_b(c, 0x83); emit_b(c, 0xC6); emit_b(c, 4);
        emit_b(c, 0x48); emit_b(c, 0x83); emit_b(c, 0xC2); emit_b(c, 4);
        emit_b(c, 0x48); emit_b(c, 0xFF); emit_b(c, 0xC9);
        emit_b(c, 0x75); emit_b(c, (uint8_t)(int8_t)(tl - (c->text_len + 1)));
        c->text[jd] = (uint8_t)(int8_t)(c->text_len - (jd + 1));
        emit_b(c, 0x31); emit_b(c, 0xC0);
        emit_ret_or_thunk(c);
        c->funcs[fi].size = c->text_len - s;
    }
    if ((fi = find_extern_func(c, "__lat_alg_compact")) >= 0) {
        /* compact(float *dst [rdi], const float *src [rsi], const uint32_t *mask [rdx], int64_t N [rcx]) -> count [rax] */
        while (c->text_len & 15) emit_b(c, 0x90);
        size_t s = c->text_len;
        c->funcs[fi].is_extern = false; c->funcs[fi].offset = s;
        emit_b(c, 0x31); emit_b(c, 0xC0); /* xor eax, eax (out_count = 0) */
        size_t tl = c->text_len;
        emit_b(c, 0x48); emit_b(c, 0x85); emit_b(c, 0xC9); /* test rcx, rcx */
        emit_b(c, 0x7E); size_t jd = c->text_len; emit_b(c, 0);
        emit_b(c, 0x44); emit_b(c, 0x8B); emit_b(c, 0x02); /* mov r8d, [rdx] */
        emit_b(c, 0x45); emit_b(c, 0x85); emit_b(c, 0xC0); /* test r8d, r8d */
        emit_b(c, 0x74); size_t jskip = c->text_len; emit_b(c, 0);
        emit_b(c, 0x44); emit_b(c, 0x8B); emit_b(c, 0x0E); /* mov r9d, [rsi] */
        emit_b(c, 0x44); emit_b(c, 0x89); emit_b(c, 0x0C); emit_b(c, 0x87); /* mov [rdi+rax*4], r9d */
        emit_b(c, 0x48); emit_b(c, 0xFF); emit_b(c, 0xC0); /* inc rax */
        c->text[jskip] = (uint8_t)(int8_t)(c->text_len - (jskip + 1));
        emit_b(c, 0x48); emit_b(c, 0x83); emit_b(c, 0xC6); emit_b(c, 4);
        emit_b(c, 0x48); emit_b(c, 0x83); emit_b(c, 0xC2); emit_b(c, 4);
        emit_b(c, 0x48); emit_b(c, 0xFF); emit_b(c, 0xC9);
        emit_b(c, 0x75); emit_b(c, (uint8_t)(int8_t)(tl - (c->text_len + 1)));
        c->text[jd] = (uint8_t)(int8_t)(c->text_len - (jd + 1));
        emit_ret_or_thunk(c);
        c->funcs[fi].size = c->text_len - s;
    }
    if ((fi = find_extern_func(c, "__lat_mmio_write32")) >= 0) {
        /* Hardware MMIO ordered 32-bit register write: mov [rdi+rsi], edx; mfence */
        while (c->text_len & 15) emit_b(c, 0x90);
        size_t s = c->text_len;
        c->funcs[fi].is_extern = false; c->funcs[fi].offset = s;
        emit_b(c, 0x89); emit_b(c, 0x14); emit_b(c, 0x37); /* mov [rdi+rsi], edx */
        emit_b(c, 0x0F); emit_b(c, 0xAE); emit_b(c, 0xF0); /* mfence */
        emit_b(c, 0x31); emit_b(c, 0xC0);
        emit_ret_or_thunk(c);
        c->funcs[fi].size = c->text_len - s;
    }
    if ((fi = find_extern_func(c, "__lat_mmio_read32")) >= 0) {
        /* Hardware MMIO ordered 32-bit register read: mfence; mov eax, [rdi+rsi] */
        while (c->text_len & 15) emit_b(c, 0x90);
        size_t s = c->text_len;
        c->funcs[fi].is_extern = false; c->funcs[fi].offset = s;
        emit_b(c, 0x0F); emit_b(c, 0xAE); emit_b(c, 0xF0); /* mfence */
        emit_b(c, 0x8B); emit_b(c, 0x04); emit_b(c, 0x37); /* mov eax, [rdi+rsi] */
        emit_ret_or_thunk(c);
        c->funcs[fi].size = c->text_len - s;
    }
}

bool lat_compile_unified_opts(const char *in_path, const char *out_path,
                              const LatCompileOpts *opts) {
    double t0 = now_ms();
    UComp *c = (UComp *)calloc(1, sizeof(UComp));
    if (!c) return false;
    c->freestanding   = opts->freestanding || opts->direct_elf || opts->mcmodel_kernel;
    c->win64          = opts->win64;
    c->macos          = opts->macos_x64;
    c->sanitize       = opts->sanitize;
    c->mcmodel_kernel = opts->mcmodel_kernel;
    c->no_red_zone    = opts->no_red_zone;
    c->no_sse         = opts->no_sse;
    c->return_thunk   = opts->return_thunk;
    c->safe_default   = opts->safe_default;

    bool parsed = collect_user_fns(c, in_path);
    c->import_count = 0; /* the main pass visits the same files again, in the same order */
    if (parsed) parsed = parse_file_into(c, in_path);
    free(c->user_fns);
    free(c->vars);
    free(c->visible_vars);
    if (!parsed) {
        p0_mod_free(&c->p0_mod);
        free(c->text); free(c->rodata); free(c->plane12_src); free_plane12_segments(c); free(c);
        return false;
    }

    /* The CUDA launcher and the thread pool live in a generated C runtime that is only built and
     * linked into hosted Linux executables */
    bool link_hosted = opts->link_exe && !opts->win64 && !opts->macos_x64 && !opts->direct_elf;
    bool has_runtime = link_hosted && !c->freestanding;
    int plans_compiled = 0;
    bool has_cuda_plans = c->has_gpu_contracts;
    bool has_par_plans = false;

    /* Optimize, register-allocate, and emit all Plane-0 IR functions (with cross-function inlining!) */
    if (c->p0_mod.func_count > 0) {
        P0EmitTarget tgt;
        tgt.text = &c->text;
        tgt.text_len = &c->text_len;
        tgt.text_cap = &c->text_cap;
        tgt.reloc_ctx = c;
        tgt.add_reloc = p0_reloc_cb;
        tgt.line_ctx = c;
        tgt.add_line = p0_line_cb;
        tgt.unwind_ctx = c;
        tgt.add_unwind = p0_unwind_cb;
        tgt.return_thunk = c->return_thunk;
        c->p0_mod.rodata = c->rodata;
        c->p0_mod.rodata_len = c->rodata_len;
        c->p0_mod.no_simd = c->no_sse;
        for (int i = 0; i < c->p0_mod.func_count; i++) {
            P0Func *fn = c->p0_mod.funcs[i];
            p0_optimize_func(&c->p0_mod, fn);
            if (fn->is_gpu) {
                if (!has_runtime) {
                    fprintf(stderr, "error: @gpu fn '%s' requires a hosted Linux executable\n", fn->name);
                    p0_mod_free(&c->p0_mod);
                    free(c->text); free(c->rodata); free(c->plane12_src); free_plane12_segments(c); free(c);
                    return false;
                }
                char *ptx_str = NULL;
                size_t ptx_len = 0;
                if (!p0_emit_ptx(fn, &ptx_str, &ptx_len)) {
                    fprintf(stderr, "error: failed to emit PTX for @gpu fn '%s'\n", fn->name);
                    p0_mod_free(&c->p0_mod);
                    free(c->text); free(c->rodata); free(c->plane12_src); free_plane12_segments(c); free(c);
                    return false;
                }
                size_t ptx_ro = add_rodata_str(c, ptx_str, ptx_len);
                size_t ent_ro = add_rodata_str(c, fn->name, strlen(fn->name));
                free(ptx_str);
                while (c->text_len & 15) emit_b(c, 0x90);
                size_t stub_off = c->text_len;
                int fn_raw = find_or_add_func(c, "__lat_gpu_launch_packed", true);
                /* rdi = &packed[0] (gx,gy,gz,bx,by,bz,smem,args...), rsi = nargs
                 * -> __lat_gpu_launch_packed(rdi=ptx, rsi=entry, rdx=packed, rcx=nargs) */
                emit_b(c, 0x48); emit_b(c, 0x89); emit_b(c, 0xFA); /* mov rdx, rdi */
                emit_b(c, 0x48); emit_b(c, 0x89); emit_b(c, 0xF1); /* mov rcx, rsi */
                emit_b(c, 0x48); emit_b(c, 0x8D); emit_b(c, 0x35); /* lea rsi, [rip+ent_ro] */
                add_reloc(c, c->text_len, -1, R_X86_64_PC32, (int64_t)ent_ro - 4);
                emit_u32(c, 0);
                emit_b(c, 0x48); emit_b(c, 0x8D); emit_b(c, 0x3D); /* lea rdi, [rip+ptx_ro] */
                add_reloc(c, c->text_len, -1, R_X86_64_PC32, (int64_t)ptx_ro - 4);
                emit_u32(c, 0);
                emit_b(c, 0xE9);                                   /* jmp __lat_gpu_launch_packed */
                add_reloc(c, c->text_len, fn_raw, R_X86_64_PLT32, -4);
                emit_u32(c, 0);
                c->funcs[fn->fidx].offset = stub_off;
                c->funcs[fn->fidx].size = c->text_len - stub_off;
                has_cuda_plans = true;
                continue;
            }
            c->cpu_features |= p0_func_cpu_features(fn);
            p0_regalloc(&c->p0_mod, fn);
            size_t foff = 0, fsz = 0;
            p0_emit_x64(fn, &tgt, &foff, &fsz);
            c->funcs[fn->fidx].offset = foff;
            c->funcs[fn->fidx].size = fsz;
        }
    }
    p0_mod_free(&c->p0_mod);
    emit_algebraic_builtins(c);

    /* Compile all Plane 1/2 plans directly into the SAME .text section as Plane 0! */
    if (c->plane12_len > 0) {
        end_plane0_line_coverage(c);
        if (c->no_sse) {
            fprintf(stderr, "error: Plane 1/2 SIMD/AVX2 plans forbidden under --no-sse\n");
            free(c->text); free(c->rodata); free(c->plane12_src); free_plane12_segments(c); free(c);
            return false;
        }
        LatModule *mod = (LatModule *)calloc(1, sizeof(LatModule));
        /* Auto-mirror compatible Plane-0 structs as Plane-1/2 tables (line=0 so explicit tables override). */
        for (int si = 0; si < c->struct_count && mod->table_count < LAT_MAX_TABLES; si++) {
            const UStruct *st = &c->structs[si];
            if (st->field_count <= 0 || st->field_count > LAT_MAX_FIELDS) continue;
            bool ok = true;
            for (int fi = 0; fi < st->field_count; fi++) {
                const UStructField *sf = &st->fields[fi];
                if (sf->is_array || sf->elem_struct >= 0 || sf->elem_size > 4 || sf->elem_size <= 0) {
                    ok = false;
                    break;
                }
            }
            if (!ok) continue;
            LatTable *tbl = &mod->tables[mod->table_count++];
            memset(tbl, 0, sizeof(*tbl));
            tbl->line = 0;
            snprintf(tbl->name, sizeof(tbl->name), "%s", st->name);
            tbl->field_count = st->field_count;
            for (int fi = 0; fi < st->field_count; fi++) {
                const UStructField *sf = &st->fields[fi];
                snprintf(tbl->fields[fi].name, sizeof(tbl->fields[fi].name), "%s", sf->name);
                if (sf->value_kind == VK_F32) tbl->fields[fi].type = LAT_TYPE_F32;
                else if (sf->elem_size == 4) tbl->fields[fi].type = LAT_TYPE_I32;
                else if (sf->elem_size == 2 && sf->is_signed) tbl->fields[fi].type = LAT_TYPE_I16;
                else if (sf->elem_size == 2) tbl->fields[fi].type = LAT_TYPE_U16;
                else tbl->fields[fi].type = LAT_TYPE_U8;
            }
        }
        if (!lat_parse_source_append(c->plane12_src, in_path, mod) || !lat_verify_and_hash(mod)) {
            for (int i = 0; i < mod->diag_count; i++) report_plane12_diag(c, in_path, &mod->diags[i]);
            free(mod); free(c->text); free(c->rodata); free(c->plane12_src); free_plane12_segments(c); free(c);
            return false;
        }
        for (int i = 0; i < mod->plan_count; i++) {
            const LatPlan *pl = &mod->plans[i];
            const LatKernel *k = &mod->kernels[pl->kernel_idx];
            if (defines_function(c, pl->name)) {
                fprintf(stderr, "error: plan '%s' has the same name as a function\n", pl->name);
                free(mod); free(c->text); free(c->rodata); free(c->plane12_src); free_plane12_segments(c); free(c);
                return false;
            }
            if (!check_safe_plan_calls(c, pl, k)) {
                free(mod); free(c->text); free(c->rodata); free(c->plane12_src); free_plane12_segments(c); free(c);
                return false;
            }
            LatLowered low;
            if (!lat_lower_plan(mod, pl->kernel_idx, i, &low)) {
                fprintf(stderr, "error: failed to lower plan '%s'\n", pl->name);
                free(mod); free(c->text); free(c->rodata); free(c->plane12_src); free_plane12_segments(c); free(c);
                return false;
            }
            if (pl->target == LAT_TARGET_PTX && !has_runtime) {
                fprintf(stderr, "error: plan '%s': target ptx needs a hosted Linux executable "
                        "(not an object file, --freestanding, --direct-elf or another --target)\n", pl->name);
                free(mod); free(c->text); free(c->rodata); free(c->plane12_src); free_plane12_segments(c); free(c);
                return false;
            }
            if (pl->target == LAT_TARGET_PTX) {
                /* Embed zero-dependency PTX 7.0 in .rodata and emit a 30-byte libcuda.so.1 launcher */
                char *ptx_str = NULL;
                size_t ptx_len = 0;
                if (!lat_emit_ptx_mem(&low, &ptx_str, &ptx_len)) {
                    fprintf(stderr, "error: failed to emit PTX for plan '%s'\n", pl->name);
                    free(mod); free(c->text); free(c->rodata); free(c->plane12_src); free_plane12_segments(c); free(c);
                    return false;
                }
                size_t ptx_ro = add_rodata_str(c, ptx_str, ptx_len);
                size_t ent_ro = add_rodata_str(c, k->name, strlen(k->name));
                free(ptx_str);

                struct {
                    uint32_t nbufs, nsc, wg, flags;
                    uint64_t rmask, wmask;
                    uint8_t  esz[64];
                    uint32_t nred;
                    uint8_t  red_ops[8];
                } meta;
                memset(&meta, 0, sizeof(meta));
                bool all_f32 = true;
                for (int p = 0; p < k->param_count; p++) {
                    if (k->params[p].kind == LAT_PARAM_REDUCE && k->params[p].reduce_slot < 8) {
                        meta.red_ops[k->params[p].reduce_slot] = (uint8_t)k->params[p].reduce_op;
                        continue;
                    }
                    if (k->params[p].kind != LAT_PARAM_TABLE) continue;
                    const LatTable *tbl = &mod->tables[k->params[p].table_idx];
                    for (int fi = 0; fi < tbl->field_count; fi++) {
                        uint32_t bit = 1u << fi;
                        if (meta.nbufs >= 64) {
                            fprintf(stderr, "error: GPU plan '%s' exceeds maximum 64 buffer arguments\n", pl->name);
                            free(mod); free(c->text); free(c->rodata); free(c->plane12_src); free_plane12_segments(c); free(c);
                            return false;
                        }
                        if (k->reads_mask[p] & bit)  meta.rmask |= (1ULL << meta.nbufs);
                        if (k->writes_mask[p] & bit) {
                            meta.wmask |= (1ULL << meta.nbufs);
                            /* Predicated (where) stores must preserve masked-off lanes -> upload before launch */
                            if (low.where_inst >= 0) meta.rmask |= (1ULL << meta.nbufs);
                        }
                        LatScalarType ft = tbl->fields[fi].type;
                        if (ft != LAT_TYPE_F32) all_f32 = false;
                        meta.esz[meta.nbufs] = (ft == LAT_TYPE_U8) ? 1 : (ft == LAT_TYPE_U16 || ft == LAT_TYPE_I16) ? 2 : 4;
                        meta.nbufs++;
                    }
                }
                if (k->scalar_param_count > 32) {
                    fprintf(stderr, "error: GPU plan '%s' exceeds maximum 32 scalar arguments\n", pl->name);
                    free(mod); free(c->text); free(c->rodata); free(c->plane12_src); free_plane12_segments(c); free(c);
                    return false;
                }
                meta.nsc = (uint32_t)k->scalar_param_count;
                meta.wg = (uint32_t)pl->workgroup_size;
                meta.nred = (uint32_t)k->reduce_param_count;
                meta.flags = (all_f32 && low.where_inst < 0 && k->reduce_param_count == 0) ? 1u : 0u;
                size_t meta_ro = add_rodata_bytes(c, &meta, sizeof(meta), 8);

                while (c->text_len & 15) emit_b(c, 0x90);
                int fidx = find_or_add_func(c, pl->name, false);
                size_t stub_off = c->text_len;
                c->funcs[fidx].is_extern = false;
                c->funcs[fidx].offset = stub_off;
                int fn_cuda = find_or_add_func(c, "__lat_cuda_launch", true);

                /* rdi=streams, rsi=scalars, rdx=reds_or_flags, rcx=count
                 * -> __lat_cuda_launch(rdi=ptx, rsi=entry, rdx=&meta, rcx=streams, r8=scalars, r9=count, [rsp]=reds_or_flags) */
                emit_b(c, 0x48); emit_b(c, 0x83); emit_b(c, 0xEC); emit_b(c, 24); /* sub rsp, 24 (16B aligned) */
                note_unwind(c, LAT_UNWIND_ALLOC, GPR_RSP, 24);
                emit_b(c, 0x48); emit_b(c, 0x89); emit_b(c, 0x14); emit_b(c, 0x24); /* mov [rsp], rdx */
                emit_b(c, 0x49); emit_b(c, 0x89); emit_b(c, 0xC9); /* mov r9, rcx */
                emit_b(c, 0x49); emit_b(c, 0x89); emit_b(c, 0xF0); /* mov r8, rsi */
                emit_b(c, 0x48); emit_b(c, 0x89); emit_b(c, 0xF9); /* mov rcx, rdi */
                emit_b(c, 0x48); emit_b(c, 0x8D); emit_b(c, 0x15); /* lea rdx, [rip+meta_ro] */
                add_reloc(c, c->text_len, -1, R_X86_64_PC32, (int64_t)meta_ro - 4);
                emit_u32(c, 0);
                emit_b(c, 0x48); emit_b(c, 0x8D); emit_b(c, 0x35); /* lea rsi, [rip+ent_ro] */
                add_reloc(c, c->text_len, -1, R_X86_64_PC32, (int64_t)ent_ro - 4);
                emit_u32(c, 0);
                emit_b(c, 0x48); emit_b(c, 0x8D); emit_b(c, 0x3D); /* lea rdi, [rip+ptx_ro] */
                add_reloc(c, c->text_len, -1, R_X86_64_PC32, (int64_t)ptx_ro - 4);
                emit_u32(c, 0);
                emit_b(c, 0xE8);                                   /* call __lat_cuda_launch */
                add_reloc(c, c->text_len, fn_cuda, R_X86_64_PLT32, -4);
                emit_u32(c, 0);
                emit_b(c, 0x48); emit_b(c, 0x83); emit_b(c, 0xC4); emit_b(c, 24); /* add rsp, 24 */
                note_unwind(c, LAT_UNWIND_FREE, GPR_RSP, 24);
                emit_ret_or_thunk(c);
                c->funcs[fidx].size = c->text_len - stub_off;
                has_cuda_plans = true;
                plans_compiled++;
                continue;
            }
            if (pl->target == LAT_TARGET_SPIRV_VERT ||
                pl->target == LAT_TARGET_SPIRV_FRAG ||
                pl->target == LAT_TARGET_SPIRV_COMP) {
                /* Embed zero-dependency Vulkan SPIR-V bytecode directly in .rodata and emit
                 * __lat_spv_ptr_<plan> / __lat_spv_len_<plan> accessors for spirv_ptr()/spirv_len(). */
                if (strlen(pl->name) + 14 >= 64) {
                    fprintf(stderr, "error: SPIR-V plan name '%s' is too long (max 49 characters)\n", pl->name);
                    free(mod); free(c->text); free(c->rodata); free(c->plane12_src); free_plane12_segments(c); free(c);
                    return false;
                }
                uint8_t *spv_buf = NULL;
                size_t spv_len = 0;
                if (!lat_emit_spirv_mem(&low, &spv_buf, &spv_len, NULL)) {
                    fprintf(stderr, "error: failed to emit SPIR-V for plan '%s'\n", pl->name);
                    free(mod); free(c->text); free(c->rodata); free(c->plane12_src); free_plane12_segments(c); free(c);
                    return false;
                }
                size_t spv_ro = add_rodata_bytes(c, spv_buf, spv_len, 4);
                free(spv_buf);

                char sym_ptr[64], sym_len[64];
                snprintf(sym_ptr, sizeof(sym_ptr), "__lat_spv_ptr_%s", pl->name);
                snprintf(sym_len, sizeof(sym_len), "__lat_spv_len_%s", pl->name);

                while (c->text_len & 15) emit_b(c, 0x90);
                int f_ptr = find_or_add_func(c, sym_ptr, false);
                size_t off_ptr = c->text_len;
                c->funcs[f_ptr].is_extern = false;
                c->funcs[f_ptr].offset = off_ptr;
                /* lea rax, [rip + spv_ro]; ret */
                emit_b(c, 0x48); emit_b(c, 0x8D); emit_b(c, 0x05);
                add_reloc(c, c->text_len, -1, R_X86_64_PC32, (int64_t)spv_ro - 4);
                emit_u32(c, 0);
                emit_ret_or_thunk(c);
                c->funcs[f_ptr].size = c->text_len - off_ptr;

                while (c->text_len & 15) emit_b(c, 0x90);
                int f_len = find_or_add_func(c, sym_len, false);
                size_t off_len = c->text_len;
                c->funcs[f_len].is_extern = false;
                c->funcs[f_len].offset = off_len;
                /* movabs rax, spv_len; ret */
                emit_mov_rax_imm64(c, (int64_t)spv_len);
                emit_ret_or_thunk(c);
                c->funcs[f_len].size = c->text_len - off_len;

                plans_compiled++;
                continue;
            }
            if (c->win64) {
                fprintf(stderr, "error: Plane 1/2 SIMD kernel plan '%s' is not yet supported under --target=win64\n", pl->name);
                free(mod); free(c->text); free(c->rodata); free(c->plane12_src); free_plane12_segments(c); free(c);
                return false;
            }
            bool use_parallel = (pl->parallel > 1 && pl->block_size == 0 &&
                                 k->reduce_param_count == 0 && !c->freestanding && !c->win64);
            if (use_parallel && !has_runtime) {
                /* nothing would provide __lat_par_1d/__lat_par_2d at link time */
                fprintf(stderr, "warning: plan '%s': 'parallel' needs a hosted Linux executable; "
                        "compiling single-threaded\n", pl->name);
                use_parallel = false;
            }
            LatCompiled comp;
            if (!lat_compile_x64_ex(&low, &comp, use_parallel, c->return_thunk)) {
                fprintf(stderr, "error: failed to compile plan '%s'\n", pl->name);
                free(mod); free(c->text); free(c->rodata); free(c->plane12_src); free_plane12_segments(c); free(c);
                return false;
            }
            c->cpu_features |= (pl->vec_mode == LAT_VEC_AVX2) ? CPU_FEAT_AVX | CPU_FEAT_AVX2 : CPU_FEAT_AVX;
            if (pl->fma) c->cpu_features |= CPU_FEAT_FMA;
            /* Align .text to 16 bytes for AVX2 kernel entry */
            while (c->text_len & 15) emit_b(c, 0x90);
            if (use_parallel && strlen(pl->name) + strlen("__lat_w_") >= 64) {
                fprintf(stderr, "error: parallel plan name '%s' is too long (max 55 characters)\n", pl->name);
                lat_free_compiled(&comp);
                free(mod); free(c->text); free(c->rodata); free(c->plane12_src); free_plane12_segments(c); free(c);
                return false;
            }
            if (!use_parallel) {
                int fidx = find_or_add_func(c, pl->name, false);
                c->funcs[fidx].is_extern = false;
                c->funcs[fidx].offset = c->text_len;
                c->funcs[fidx].size = comp.code_size;
                emit_compiled_plan(c, &comp);
            } else if (k->is_2d) {
                /* Persistent futex thread-pool 2D dispatcher (25-byte tail-call stub!) */
                int nthreads = pl->parallel > 64 ? 64 : pl->parallel;
                char wname[96];
                snprintf(wname, sizeof(wname), "__lat_w_%s", pl->name);
                int widx = find_or_add_func(c, wname, false);
                c->funcs[widx].is_extern = false;
                c->funcs[widx].offset = c->text_len;
                c->funcs[widx].size = comp.code_size;
                emit_compiled_plan(c, &comp);

                while (c->text_len & 15) emit_b(c, 0x90);
                int fidx = find_or_add_func(c, pl->name, false);
                size_t disp_off = c->text_len;
                c->funcs[fidx].is_extern = false;
                c->funcs[fidx].offset = disp_off;
                int fn_par2 = find_or_add_func(c, "__lat_par_2d", true);

                /* rdi=streams, rsi=scalars, rdx=width, rcx=height, r8=stride
                 * -> __lat_par_2d(rdi=worker, rsi=streams, rdx=scalars, rcx=width|(N<<48), r8=height, r9=stride) */
                emit_b(c, 0x4D); emit_b(c, 0x89); emit_b(c, 0xC1); /* mov r9, r8 */
                emit_b(c, 0x49); emit_b(c, 0x89); emit_b(c, 0xC8); /* mov r8, rcx */
                emit_b(c, 0x48); emit_b(c, 0x89); emit_b(c, 0xD1); /* mov rcx, rdx */
                emit_b(c, 0x48); emit_b(c, 0xB8); emit_u64(c, (uint64_t)nthreads << 48); /* movabs rax, N<<48 */
                emit_b(c, 0x48); emit_b(c, 0x09); emit_b(c, 0xC1); /* or rcx, rax */
                emit_b(c, 0x48); emit_b(c, 0x89); emit_b(c, 0xF2); /* mov rdx, rsi */
                emit_b(c, 0x48); emit_b(c, 0x89); emit_b(c, 0xFE); /* mov rsi, rdi */
                emit_lea_rdi_func(c, widx);
                emit_b(c, 0xE9); add_reloc(c, c->text_len, fn_par2, R_X86_64_PLT32, -4); emit_u32(c, 0);
                c->funcs[fidx].size = c->text_len - disp_off;
                has_par_plans = true;
            } else {
                /* Persistent futex thread-pool 1D dispatcher (25-byte tail-call stub!) */
                int nthreads = pl->parallel > 64 ? 64 : pl->parallel;
                char wname[96];
                snprintf(wname, sizeof(wname), "__lat_w_%s", pl->name);
                int widx = find_or_add_func(c, wname, false);
                c->funcs[widx].is_extern = false;
                c->funcs[widx].offset = c->text_len;
                c->funcs[widx].size = comp.code_size;
                emit_compiled_plan(c, &comp);

                while (c->text_len & 15) emit_b(c, 0x90);
                int fidx = find_or_add_func(c, pl->name, false);
                size_t disp_off = c->text_len;
                c->funcs[fidx].is_extern = false;
                c->funcs[fidx].offset = disp_off;
                int fn_par1 = find_or_add_func(c, "__lat_par_1d", true);

                /* rdi=streams, rsi=scalars, rdx=reds, rcx=count
                 * -> __lat_par_1d(rdi=worker, rsi=N, rdx=streams, rcx=scalars, r8=reds, r9=count) */
                emit_b(c, 0x49); emit_b(c, 0x89); emit_b(c, 0xC9); /* mov r9, rcx */
                emit_b(c, 0x49); emit_b(c, 0x89); emit_b(c, 0xD0); /* mov r8, rdx */
                emit_b(c, 0x48); emit_b(c, 0x89); emit_b(c, 0xF1); /* mov rcx, rsi */
                emit_b(c, 0x48); emit_b(c, 0x89); emit_b(c, 0xFA); /* mov rdx, rdi */
                emit_b(c, 0xBE); emit_u32(c, (uint32_t)nthreads);  /* mov esi, N */
                emit_lea_rdi_func(c, widx);
                emit_b(c, 0xE9); add_reloc(c, c->text_len, fn_par1, R_X86_64_PLT32, -4); emit_u32(c, 0);
                c->funcs[fidx].size = c->text_len - disp_off;
                has_par_plans = true;
            }
            lat_free_compiled(&comp);
            plans_compiled++;
        }
        free(mod);
    }

    if (!has_cuda_plans && !c->freestanding && !c->win64 && !opts->macos_x64) {
        for (int fi = 0; fi < c->func_count; fi++) {
            if (c->funcs[fi].is_extern && strncmp(c->funcs[fi].name, "gpu_", 4) == 0) {
                has_cuda_plans = true;
                break;
            }
        }
    }

    char obj_path[PATH_MAX];
    if (link_hosted) {
        FILE *of = open_private_temp_file(obj_path, sizeof(obj_path), "lat_unified_", ".o");
        if (of) fclose(of); /* the ELF writer reopens it by name */
        else obj_path[0] = '\0';
    } else {
        snprintf(obj_path, sizeof(obj_path), "%s", out_path);
    }

    LatElfObject obj;
    memset(&obj, 0, sizeof(obj));
    obj.text = c->text;
    obj.text_size = c->text_len;
    obj.rodata = c->rodata;
    obj.rodata_size = c->rodata_len;
    obj.bss_size = c->bss_len;
    obj.bss_align = c->bss_align;
    LatElfFunc *obj_syms = NULL;
    LatElfReloc *obj_relocs = NULL;
    int obj_sym_count = 0;
    bool symbols_ok = build_object_symbols(c, &obj_syms, &obj_sym_count, &obj_relocs);
    obj.funcs = obj_syms;
    obj.func_count = obj_sym_count;
    obj.relocs = obj_relocs;
    obj.reloc_count = c->reloc_count;
    obj.unwind_tables = true;
    obj.unwind_ops = c->unwind_ops;
    obj.unwind_op_count = c->unwind_op_count;
    obj.source_file = in_path;
    obj.lines = c->lines;
    int nf = c->import_count;
    const char **file_names = nf > 0 ? (const char **)malloc((size_t)nf * sizeof(const char *)) : NULL;
    if (nf > 0 && !file_names) {
        fprintf(stderr, "error: out of memory allocating DWARF file table\n");
        free(obj_syms);
        free(obj_relocs);
        free(c->text); free(c->rodata); free(c->plane12_src); free_plane12_segments(c); free(c);
        return false;
    }
    for (int i = 0; i < nf; i++) file_names[i] = c->imported[i];
    obj.source_files = file_names;
    obj.source_file_count = nf;
    obj.line_count = c->line_count;

    /* Imports are only known after parsing; main.c has already checked the input itself */
    bool overwrites_source = false;
    for (int i = 0; i < c->import_count; i++) {
        if (lat_same_file(c->imported[i], out_path)) overwrites_source = true;
    }

    bool ok;
    if (!symbols_ok) {
        ok = false;
    } else if (link_hosted && !obj_path[0]) {
        ok = false; /* open_private_temp_file already reported why */
    } else if (overwrites_source) {
        fprintf(stderr, "error: output '%s' would overwrite a source file of this program\n", out_path);
        ok = false;
    } else if (opts->direct_elf) {
        ok = lat_write_elf64_exe(out_path, &obj, "main");
    } else if (opts->win64) {
        ok = lat_write_coff64_object(obj_path, &obj);
    } else if (opts->macos_x64) {
        ok = lat_write_macho64_multi(obj_path, &obj, false);
    } else {
        ok = lat_write_elf64_multi(obj_path, &obj);
    }
    free(file_names);
    free(obj_syms);
    free(obj_relocs);
    double compile_ms = now_ms() - t0;

    if (ok && link_hosted) {
        char rt_path[PATH_MAX] = "";
        if (has_cuda_plans || has_par_plans || c->cpu_features) {
            FILE *rf = open_private_temp_file(rt_path, sizeof(rt_path), "lat_rt_", ".c");
            if (!rf) ok = false;
            if (rf) {
                if (c->cpu_features) write_cpu_check_runtime(rf, c->cpu_features);
                if (has_par_plans) {
                    static const char k_par_rt[] =
                        "#define _GNU_SOURCE\n"
                        "#include <linux/futex.h>\n"
                        "#include <pthread.h>\n"
                        "#include <stdatomic.h>\n"
                        "#include <stdint.h>\n"
                        "#include <string.h>\n"
                        "#include <sys/syscall.h>\n"
                        "#include <unistd.h>\n"
                        "typedef void (*LatW1D)(void**, const float*, float*, int64_t, int64_t);\n"
                        "typedef void (*LatW2D)(void**, const float*, int64_t, int64_t, int64_t, uint64_t);\n"
                        "static struct {\n"
                        "    _Alignas(64) _Atomic uint32_t gen;\n"
                        "    _Alignas(64) _Atomic uint32_t waiters;\n"
                        "    _Alignas(64) _Atomic uint32_t done;\n"
                        "    _Alignas(64) _Atomic uint32_t main_wait;\n"
                        "    _Alignas(64) _Atomic uint32_t ready;\n"
                        "    _Alignas(64) int nthreads, total_workers, is_2d;\n"
                        "    void *fn; void **streams; const float *scalars; float *reds;\n"
                        "    int64_t count, width, height, stride, chunk;\n"
                        "} g_pool;\n"
                        "static int g_pool_n = 0;\n"
                        "static pthread_t g_pool_tids[64];\n"
                        "static pthread_mutex_t g_pool_mu = PTHREAD_MUTEX_INITIALIZER;\n"
                        "static void *lat_pool_worker(void *arg) {\n"
                        "    int tid = (int)(intptr_t)arg;\n"
                        "    uint32_t last = atomic_load_explicit(&g_pool.gen, memory_order_acquire);\n"
                        "    atomic_fetch_add_explicit(&g_pool.ready, 1, memory_order_release);\n"
                        "    for (;;) {\n"
                        "        uint32_t g;\n"
                        "        for (int sp = 0; sp < 8000; sp++) {\n"
                        "            g = atomic_load_explicit(&g_pool.gen, memory_order_acquire);\n"
                        "            if (g != last) goto run;\n"
                        "            __asm__ volatile(\"pause\");\n"
                        "        }\n"
                        "        atomic_fetch_add_explicit(&g_pool.waiters, 1, memory_order_acq_rel);\n"
                        "        while ((g = atomic_load_explicit(&g_pool.gen, memory_order_acquire)) == last) {\n"
                        "            syscall(SYS_futex, &g_pool.gen, FUTEX_WAIT_PRIVATE, last, NULL, NULL, 0);\n"
                        "        }\n"
                        "        atomic_fetch_sub_explicit(&g_pool.waiters, 1, memory_order_relaxed);\n"
                        "    run:\n"
                        "        last = g;\n"
                        "        if (tid < g_pool.nthreads) {\n"
                        "            if (!g_pool.is_2d) {\n"
                        "                int64_t st = (int64_t)tid * g_pool.chunk;\n"
                        "                int64_t en = (tid == g_pool.nthreads - 1) ? g_pool.count : st + g_pool.chunk;\n"
                        "                if (st > g_pool.count) st = g_pool.count;\n"
                        "                if (en > g_pool.count) en = g_pool.count;\n"
                        "                if (st < en) ((LatW1D)g_pool.fn)(g_pool.streams, g_pool.scalars, g_pool.reds, en, st);\n"
                        "            } else {\n"
                        "                int64_t y0 = (int64_t)tid * g_pool.chunk;\n"
                        "                int64_t y1 = (tid == g_pool.nthreads - 1) ? g_pool.height : y0 + g_pool.chunk;\n"
                        "                if (y0 < y1) ((LatW2D)g_pool.fn)(g_pool.streams, g_pool.scalars, g_pool.width, g_pool.height, g_pool.stride,\n"
                        "                    ((uint64_t)(uint32_t)y0) | ((uint64_t)(uint32_t)y1 << 32));\n"
                        "            }\n"
                        "        }\n"
                        "        if (atomic_fetch_add_explicit(&g_pool.done, 1, memory_order_acq_rel) + 1 == (uint32_t)g_pool.total_workers) {\n"
                        "            if (atomic_load_explicit(&g_pool.main_wait, memory_order_acquire)) {\n"
                        "                syscall(SYS_futex, &g_pool.done, FUTEX_WAKE_PRIVATE, 1, NULL, NULL, 0);\n"
                        "            }\n"
                        "        }\n"
                        "    }\n"
                        "}\n"
                        "/* A forked child has a copy of the pool state but none of its worker threads (and maybe a mutex\n"
                        " * held by a thread that no longer exists), so it would wait forever. Compare pids rather than\n"
                        " * use pthread_atfork, which a program forking with a raw syscall never runs. */\n"
                        "static _Atomic int g_pool_pid = 0;\n"
                        "static void lat_pool_reset_after_fork(void) {\n"
                        "    int pid = (int)getpid(), owner = atomic_load(&g_pool_pid);\n"
                        "    while (owner != pid) {\n"
                        "        if (owner == 0) {\n"
                        "            if (atomic_compare_exchange_strong(&g_pool_pid, &owner, pid)) return;\n"
                        "        } else if (owner != -1 && atomic_compare_exchange_strong(&g_pool_pid, &owner, -1)) {\n"
                        "            memset(&g_pool, 0, sizeof(g_pool));\n"
                        "            g_pool_n = 0;\n"
                        "            pthread_mutex_init(&g_pool_mu, NULL);\n"
                        "            atomic_store(&g_pool_pid, pid);\n"
                        "            return;\n"
                        "        } else {\n"
                        "            owner = atomic_load(&g_pool_pid);\n"
                        "        }\n"
                        "    }\n"
                        "}\n"
                        "static int lat_pool_ensure(int n) {\n"
                        "    if (n > 64) n = 64;\n"
                        "    while (g_pool_n < n - 1) {\n"
                        "        int tid = g_pool_n + 1;\n"
                        "        uint32_t want = atomic_load_explicit(&g_pool.ready, memory_order_relaxed) + 1;\n"
                        "        if (pthread_create(&g_pool_tids[tid], NULL, lat_pool_worker, (void*)(intptr_t)tid) != 0) break;\n"
                        "        while (atomic_load_explicit(&g_pool.ready, memory_order_acquire) < want) __asm__ volatile(\"pause\");\n"
                        "        g_pool_n = tid;\n"
                        "    }\n"
                        "    return (g_pool_n + 1 < n) ? (g_pool_n + 1) : n;\n"
                        "}\n"
                        "static void lat_pool_wait(uint32_t target) {\n"
                        "    for (int sp = 0; sp < 8000; sp++) {\n"
                        "        if (atomic_load_explicit(&g_pool.done, memory_order_acquire) >= target) return;\n"
                        "        __asm__ volatile(\"pause\");\n"
                        "    }\n"
                        "    atomic_store_explicit(&g_pool.main_wait, 1, memory_order_release);\n"
                        "    uint32_t d;\n"
                        "    while ((d = atomic_load_explicit(&g_pool.done, memory_order_acquire)) < target) {\n"
                        "        syscall(SYS_futex, &g_pool.done, FUTEX_WAIT_PRIVATE, d, NULL, NULL, 0);\n"
                        "    }\n"
                        "    atomic_store_explicit(&g_pool.main_wait, 0, memory_order_relaxed);\n"
                        "}\n"
                        "void __lat_par_1d(void *fn, int nthreads, void **streams, const float *scalars, float *reds, int64_t count) {\n"
                        "    if (count < (int64_t)nthreads * 64 || nthreads <= 1) {\n"
                        "        ((LatW1D)fn)(streams, scalars, reds, count, 0);\n"
                        "        return;\n"
                        "    }\n"
                        "    lat_pool_reset_after_fork();\n"
                        "    pthread_mutex_lock(&g_pool_mu);\n"
                        "    nthreads = lat_pool_ensure(nthreads);\n"
                        "    if (nthreads <= 1) {\n"
                        "        pthread_mutex_unlock(&g_pool_mu);\n"
                        "        ((LatW1D)fn)(streams, scalars, reds, count, 0);\n"
                        "        return;\n"
                        "    }\n"
                        "    int64_t chunk = ((count / nthreads) + 7) & ~7LL;\n"
                        "    g_pool.fn = fn; g_pool.nthreads = nthreads; g_pool.total_workers = g_pool_n; g_pool.is_2d = 0;\n"
                        "    g_pool.streams = streams; g_pool.scalars = scalars; g_pool.reds = reds;\n"
                        "    g_pool.count = count; g_pool.chunk = chunk;\n"
                        "    atomic_store_explicit(&g_pool.done, 0, memory_order_relaxed);\n"
                        "    atomic_fetch_add_explicit(&g_pool.gen, 1, memory_order_acq_rel);\n"
                        "    if (atomic_load_explicit(&g_pool.waiters, memory_order_acquire)) {\n"
                        "        syscall(SYS_futex, &g_pool.gen, FUTEX_WAKE_PRIVATE, g_pool_n > 0 ? g_pool_n : 1, NULL, NULL, 0);\n"
                        "    }\n"
                        "    ((LatW1D)fn)(streams, scalars, reds, chunk < count ? chunk : count, 0);\n"
                        "    lat_pool_wait((uint32_t)g_pool_n);\n"
                        "    pthread_mutex_unlock(&g_pool_mu);\n"
                        "}\n"
                        "void __lat_par_2d(void *fn, void **streams, const float *scalars, uint64_t width_n, int64_t height, int64_t stride) {\n"
                        "    int nthreads = (int)(width_n >> 48);\n"
                        "    int64_t width = (int64_t)(width_n & 0xFFFFFFFFFFFFULL);\n"
                        "    /* The stub ORs the thread count (<= 64) into the top bits of width, so a negative width reads\n"
                        "     * as a huge count here. Like the single-threaded kernel, do nothing for empty or negative sizes. */\n"
                        "    if (nthreads > 64 || height <= 0) return;\n"
                        "    if (height < nthreads * 2 || nthreads <= 1) {\n"
                        "        ((LatW2D)fn)(streams, scalars, width, height, stride, (uint64_t)(uint32_t)height << 32);\n"
                        "        return;\n"
                        "    }\n"
                        "    lat_pool_reset_after_fork();\n"
                        "    pthread_mutex_lock(&g_pool_mu);\n"
                        "    nthreads = lat_pool_ensure(nthreads);\n"
                        "    if (nthreads <= 1) {\n"
                        "        pthread_mutex_unlock(&g_pool_mu);\n"
                        "        ((LatW2D)fn)(streams, scalars, width, height, stride, (uint64_t)(uint32_t)height << 32);\n"
                        "        return;\n"
                        "    }\n"
                        "    int64_t chunk = height / nthreads;\n"
                        "    g_pool.fn = fn; g_pool.nthreads = nthreads; g_pool.total_workers = g_pool_n; g_pool.is_2d = 1;\n"
                        "    g_pool.streams = streams; g_pool.scalars = scalars;\n"
                        "    g_pool.width = width; g_pool.height = height; g_pool.stride = stride; g_pool.chunk = chunk;\n"
                        "    atomic_store_explicit(&g_pool.done, 0, memory_order_relaxed);\n"
                        "    atomic_fetch_add_explicit(&g_pool.gen, 1, memory_order_acq_rel);\n"
                        "    if (atomic_load_explicit(&g_pool.waiters, memory_order_acquire)) {\n"
                        "        syscall(SYS_futex, &g_pool.gen, FUTEX_WAKE_PRIVATE, g_pool_n > 0 ? g_pool_n : 1, NULL, NULL, 0);\n"
                        "    }\n"
                        "    ((LatW2D)fn)(streams, scalars, width, height, stride, (uint64_t)(uint32_t)chunk << 32);\n"
                        "    lat_pool_wait((uint32_t)g_pool_n);\n"
                        "    pthread_mutex_unlock(&g_pool_mu);\n"
                        "}\n";
                    fwrite(k_par_rt, 1, sizeof(k_par_rt) - 1, rf);
                }
                if (has_cuda_plans) {
                    static const char k_cuda_rt[] =
                        "#include <dlfcn.h>\n"
                        "#include <pthread.h>\n"
                        "#include <stdint.h>\n"
                        "#include <stdio.h>\n"
                        "#include <stdlib.h>\n"
                        "typedef int (*fn_init)(unsigned);\n"
                        "typedef int (*fn_devget)(int*, int);\n"
                        "typedef int (*fn_ctxret)(void**, int);\n"
                        "typedef int (*fn_ctxset)(void*);\n"
                        "typedef int (*fn_modload)(void**, const void*);\n"
                        "typedef int (*fn_modfn)(void**, void*, const char*);\n"
                        "typedef int (*fn_alloc)(uint64_t*, size_t);\n"
                        "typedef int (*fn_free)(uint64_t);\n"
                        "typedef int (*fn_halloc)(void**, size_t, unsigned);\n"
                        "typedef int (*fn_hfree)(void*);\n"
                        "typedef int (*fn_h2d)(uint64_t, const void*, size_t);\n"
                        "typedef int (*fn_d2h)(void*, uint64_t, size_t);\n"
                        "typedef int (*fn_h2da)(uint64_t, const void*, size_t, void*);\n"
                        "typedef int (*fn_d2ha)(void*, uint64_t, size_t, void*);\n"
                        "typedef int (*fn_screat)(void**, unsigned);\n"
                        "typedef int (*fn_sdest)(void*);\n"
                        "typedef int (*fn_ssync)(void*);\n"
                        "typedef int (*fn_launch)(void*, unsigned,unsigned,unsigned, unsigned,unsigned,unsigned, unsigned, void*, void**, void**);\n"
                        "typedef int (*fn_sync)(void);\n"
                        "typedef int (*fn_gbegin)(void*, int);\n"
                        "typedef int (*fn_gend)(void*, void**);\n"
                        "typedef int (*fn_ginst)(void**, void*, unsigned long long);\n"
                        "typedef int (*fn_glaunch)(void*, void*);\n"
                        "typedef int (*fn_gdest)(void*);\n"
                        "typedef int (*fn_fsetattr)(void*, int, int);\n"
                        "static void *g_lib, *g_ctx;\n"
                        "static __thread void *g_cur_stream; /* gpu_set_stream applies to the calling thread */\n"
                        "static pthread_once_t g_once = PTHREAD_ONCE_INIT;\n"
                        "static pthread_mutex_t g_cache_mu = PTHREAD_MUTEX_INITIALIZER;\n"
                        "static fn_ctxset p_cs; static fn_modload p_modload; static fn_modfn p_modfn; static fn_alloc p_alloc;\n"
                        "static fn_free p_free; static fn_halloc p_halloc; static fn_hfree p_hfree;\n"
                        "static fn_h2d p_h2d; static fn_d2h p_d2h; static fn_h2da p_h2da; static fn_d2ha p_d2ha;\n"
                        "static fn_screat p_screat; static fn_sdest p_sdest; static fn_ssync p_ssync;\n"
                        "static fn_launch p_launch; static fn_sync p_sync; static fn_fsetattr p_fsetattr;\n"
                        "static fn_gbegin p_gbegin; static fn_gend p_gend; static fn_ginst p_ginst;\n"
                        "static fn_glaunch p_glaunch; static fn_gdest p_gexdest; static fn_gdest p_gdest;\n"
                        "typedef struct { const char *ptx; const char *entry; void *mod; void *fn; } LatCuMod;\n"
                        "static LatCuMod *g_cache = NULL;\n"
                        "static int g_cache_n = 0, g_cache_cap = 0;\n"
                        "#define LAT_CU_CHK(expr, name) do { int _rc = (expr); if (_rc) { fprintf(stderr, \"lattice gpu: %s failed (%d)\\n\", (name), _rc); exit(1); } } while (0)\n"
                        "static void lat_cuda_load(void) {\n"
                        "    g_lib = dlopen(\"libcuda.so.1\", RTLD_LAZY);\n"
                        "    if (!g_lib) { fprintf(stderr, \"lattice gpu: failed to load libcuda.so.1\\n\"); exit(1); }\n"
                        "    fn_init p_init = (fn_init)dlsym(g_lib, \"cuInit\");\n"
                        "    fn_devget p_dg = (fn_devget)dlsym(g_lib, \"cuDeviceGet\");\n"
                        "    fn_ctxret p_cr = (fn_ctxret)dlsym(g_lib, \"cuDevicePrimaryCtxRetain\");\n"
                        "    p_cs = (fn_ctxset)dlsym(g_lib, \"cuCtxSetCurrent\");\n"
                        "    p_modload = (fn_modload)dlsym(g_lib, \"cuModuleLoadData\");\n"
                        "    p_modfn   = (fn_modfn)dlsym(g_lib, \"cuModuleGetFunction\");\n"
                        "    p_alloc   = (fn_alloc)dlsym(g_lib, \"cuMemAlloc_v2\");\n"
                        "    p_free    = (fn_free)dlsym(g_lib, \"cuMemFree_v2\");\n"
                        "    p_halloc  = (fn_halloc)dlsym(g_lib, \"cuMemHostAlloc\");\n"
                        "    p_hfree   = (fn_hfree)dlsym(g_lib, \"cuMemFreeHost\");\n"
                        "    p_h2d     = (fn_h2d)dlsym(g_lib, \"cuMemcpyHtoD_v2\");\n"
                        "    p_d2h     = (fn_d2h)dlsym(g_lib, \"cuMemcpyDtoH_v2\");\n"
                        "    p_h2da    = (fn_h2da)dlsym(g_lib, \"cuMemcpyHtoDAsync_v2\");\n"
                        "    p_d2ha    = (fn_d2ha)dlsym(g_lib, \"cuMemcpyDtoHAsync_v2\");\n"
                        "    p_screat  = (fn_screat)dlsym(g_lib, \"cuStreamCreate\");\n"
                        "    p_sdest   = (fn_sdest)dlsym(g_lib, \"cuStreamDestroy_v2\");\n"
                        "    p_ssync   = (fn_ssync)dlsym(g_lib, \"cuStreamSynchronize\");\n"
                        "    p_launch  = (fn_launch)dlsym(g_lib, \"cuLaunchKernel\");\n"
                        "    p_sync    = (fn_sync)dlsym(g_lib, \"cuCtxSynchronize\");\n"
                        "    p_fsetattr = (fn_fsetattr)dlsym(g_lib, \"cuFuncSetAttribute\");\n"
                        "    p_gbegin  = (fn_gbegin)dlsym(g_lib, \"cuStreamBeginCapture_v2\");\n"
                        "    if (!p_gbegin) p_gbegin = (fn_gbegin)dlsym(g_lib, \"cuStreamBeginCapture\");\n"
                        "    p_gend    = (fn_gend)dlsym(g_lib, \"cuStreamEndCapture\");\n"
                        "    p_ginst   = (fn_ginst)dlsym(g_lib, \"cuGraphInstantiateWithFlags\");\n"
                        "    p_glaunch = (fn_glaunch)dlsym(g_lib, \"cuGraphLaunch\");\n"
                        "    p_gexdest = (fn_gdest)dlsym(g_lib, \"cuGraphExecDestroy\");\n"
                        "    p_gdest   = (fn_gdest)dlsym(g_lib, \"cuGraphDestroy\");\n"
                        "    if (!p_init || !p_dg || !p_cr || !p_cs || !p_modload || !p_modfn || !p_alloc || !p_free ||\n"
                        "        !p_halloc || !p_hfree || !p_h2d || !p_d2h || !p_h2da || !p_d2ha || !p_screat ||\n"
                        "        !p_sdest || !p_ssync || !p_launch || !p_sync) {\n"
                        "        fprintf(stderr, \"lattice gpu: missing required CUDA driver symbols\\n\"); exit(1);\n"
                        "    }\n"
                        "    int dev = 0;\n"
                        "    if (p_init(0) || p_dg(&dev, 0) || p_cr(&g_ctx, dev) || p_cs(g_ctx)) {\n"
                        "        fprintf(stderr, \"lattice gpu: CUDA init failed\\n\"); exit(1);\n"
                        "    }\n"
                        "}\n"
                        "/* Load the driver once, then bind the context to the calling thread (current context is per thread) */\n"
                        "static void lat_cuda_init(void) {\n"
                        "    pthread_once(&g_once, lat_cuda_load);\n"
                        "    LAT_CU_CHK(p_cs(g_ctx), \"cuCtxSetCurrent\");\n"
                        "}\n"
                        "typedef struct { uint32_t nbufs, nsc, wg, flags; uint64_t rmask, wmask; uint8_t esz[64]; uint32_t nred; uint8_t red_ops[8]; } LatCuMeta;\n"
                        "static void *lat_cuda_get_fn(const char *ptx, const char *entry) {\n"
                        "    lat_cuda_init();\n"
                        "    void *mod = NULL, *fn = NULL;\n"
                        "    pthread_mutex_lock(&g_cache_mu);\n"
                        "    for (int i = 0; i < g_cache_n; i++) {\n"
                        "        if (g_cache[i].ptx == ptx) {\n"
                        "            mod = g_cache[i].mod;\n"
                        "            if (__builtin_strcmp(g_cache[i].entry, entry) == 0) { fn = g_cache[i].fn; pthread_mutex_unlock(&g_cache_mu); return fn; }\n"
                        "        }\n"
                        "    }\n"
                        "    if (!mod) LAT_CU_CHK(p_modload(&mod, ptx), \"cuModuleLoadData\");\n"
                        "    LAT_CU_CHK(p_modfn(&fn, mod, entry), \"cuModuleGetFunction\");\n"
                        "    if (g_cache_n >= g_cache_cap) {\n"
                        "        int nc = g_cache_cap ? g_cache_cap * 2 : 32;\n"
                        "        LatCuMod *tmp = (LatCuMod *)realloc(g_cache, (size_t)nc * sizeof(LatCuMod));\n"
                        "        if (!tmp) { fprintf(stderr, \"lattice gpu: OOM in module cache\\n\"); exit(1); }\n"
                        "        g_cache = tmp; g_cache_cap = nc;\n"
                        "    }\n"
                        "    g_cache[g_cache_n].ptx = ptx; g_cache[g_cache_n].entry = entry; g_cache[g_cache_n].mod = mod; g_cache[g_cache_n].fn = fn; g_cache_n++;\n"
                        "    pthread_mutex_unlock(&g_cache_mu);\n"
                        "    return fn;\n"
                        "}\n"
                        "/* Same identities as the CPU backends (and the PTX kernels): +-FLT_MAX for min/max */\n"
                        "static float lat_cu_identity(int red_op) {\n"
                        "    return (red_op == 1) ? __FLT_MAX__ : (red_op == 2) ? -__FLT_MAX__ : 0.0f;\n"
                        "}\n"
                        "void __lat_cuda_launch(const char *ptx, const char *entry, const LatCuMeta *m,\n"
                        "                       void **streams, const float *scalars, int64_t count, void *reds_or_flags) {\n"
                        "    if (count < 0 || count > 0xFFFFFFFFLL) {\n"
                        "        fprintf(stderr, \"lattice gpu: element count %lld out of 32-bit range\\n\", (long long)count); exit(1);\n"
                        "    }\n"
                        "    if (count == 0) {\n"
                        "        /* no kernel runs, but reductions still get their identity, as on the CPU */\n"
                        "        for (int r = 0; r < (int)m->nred && reds_or_flags; r++) ((float *)reds_or_flags)[r] = lat_cu_identity(m->red_ops[r]);\n"
                        "        return;\n"
                        "    }\n"
                        "    void *fn = lat_cuda_get_fn(ptx, entry);\n"
                        "    int nbufs = (int)m->nbufs, nsc = (int)m->nsc, wg = (int)m->wg, is_v4 = (int)(m->flags & 1u);\n"
                        "    int nred = (int)m->nred;\n"
                        "    int dev_ptrs = (nred == 0 && ((uintptr_t)reds_or_flags & 1u) != 0);\n"
                        "    float *host_reds = (nred > 0) ? (float *)reds_or_flags : NULL;\n"
                        "    if (nbufs > 64 || nsc > 32 || nred > 8) { fprintf(stderr, \"lattice gpu: too many kernel arguments\\n\"); exit(1); }\n"
                        "    if (wg < 1) wg = 256;\n"
                        "    uint64_t dbufs[64]; size_t bbytes[64]; void *args[98]; float sc_copy[32]; uint32_t cnt32 = (uint32_t)count;\n"
                        "    uint64_t nthreads = is_v4 ? ((uint64_t)count + 3ULL) / 4ULL : (uint64_t)count;\n"
                        "    unsigned grid = (unsigned)((nthreads + (uint64_t)wg - 1ULL) / (uint64_t)wg);\n"
                        "    uint64_t d_red = 0; size_t red_bytes = (size_t)grid * (size_t)nred * sizeof(float);\n"
                        "    int na = 0;\n"
                        "    for (int b = 0; b < nbufs; b++) {\n"
                        "        size_t esz = m->esz[b] ? (size_t)m->esz[b] : 4u;\n"
                        "        bbytes[b] = (size_t)count * esz;\n"
                        "        if (dev_ptrs) {\n"
                        "            dbufs[b] = (uint64_t)(uintptr_t)streams[b];\n"
                        "        } else {\n"
                        "            LAT_CU_CHK(p_alloc(&dbufs[b], bbytes[b]), \"cuMemAlloc\");\n"
                        "            if (m->rmask & (1ULL << b)) LAT_CU_CHK(p_h2da(dbufs[b], streams[b], bbytes[b], g_cur_stream), \"cuMemcpyHtoDAsync\");\n"
                        "        }\n"
                        "        args[na++] = &dbufs[b];\n"
                        "    }\n"
                        "    if (nred > 0) {\n"
                        "        LAT_CU_CHK(p_alloc(&d_red, red_bytes), \"cuMemAlloc(red)\");\n"
                        "        args[na++] = &d_red;\n"
                        "    }\n"
                        "    for (int s = 0; s < nsc; s++) { sc_copy[s] = scalars[s]; args[na++] = &sc_copy[s]; }\n"
                        "    args[na++] = &cnt32;\n"
                        "    LAT_CU_CHK(p_launch(fn, grid, 1, 1, (unsigned)wg, 1, 1, 0, g_cur_stream, args, NULL), \"cuLaunchKernel\");\n"
                        "    if (!dev_ptrs) {\n"
                        "        for (int b = 0; b < nbufs; b++) if (m->wmask & (1ULL << b)) LAT_CU_CHK(p_d2ha(streams[b], dbufs[b], bbytes[b], g_cur_stream), \"cuMemcpyDtoHAsync\");\n"
                        "        float *h_partials = NULL;\n"
                        "        if (nred > 0) {\n"
                        "            h_partials = (float *)malloc(red_bytes);\n"
                        "            if (!h_partials) { fprintf(stderr, \"lattice gpu: OOM allocating reduction buffer (%zu bytes)\\n\", red_bytes); exit(1); }\n"
                        "            LAT_CU_CHK(p_d2ha(h_partials, d_red, red_bytes, g_cur_stream), \"cuMemcpyDtoHAsync(red)\");\n"
                        "        }\n"
                        "        if (g_cur_stream) LAT_CU_CHK(p_ssync(g_cur_stream), \"cuStreamSynchronize\");\n"
                        "        else LAT_CU_CHK(p_sync(), \"cuCtxSynchronize\");\n"
                        "        if (nred > 0) {\n"
                        "            if (host_reds && h_partials) {\n"
                        "                for (int r = 0; r < nred; r++) {\n"
                        "                    float acc = lat_cu_identity(m->red_ops[r]);\n"
                        "                    for (unsigned blk = 0; blk < grid; blk++) {\n"
                        "                        float v = h_partials[(size_t)blk * (size_t)nred + (size_t)r];\n"
                        "                        if (m->red_ops[r] == 1) { if (v < acc) acc = v; }\n"
                        "                        else if (m->red_ops[r] == 2) { if (v > acc) acc = v; }\n"
                        "                        else acc += v;\n"
                        "                    }\n"
                        "                    host_reds[r] = acc;\n"
                        "                }\n"
                        "            }\n"
                        "            free(h_partials);\n"
                        "            LAT_CU_CHK(p_free(d_red), \"cuMemFree(red)\");\n"
                        "        }\n"
                        "        for (int b = 0; b < nbufs; b++) LAT_CU_CHK(p_free(dbufs[b]), \"cuMemFree\");\n"
                        "    }\n"
                        "}\n"
                        "void __lat_gpu_launch_packed(const char *ptx, const char *entry, const uint64_t *packed, int64_t nargs) {\n"
                        "    uint64_t gx = packed[0], gy = packed[1], gz = packed[2];\n"
                        "    uint64_t bx = packed[3], by = packed[4], bz = packed[5], smem = packed[6];\n"
                        "    if (gx == 0 || gy == 0 || gz == 0 || bx == 0 || by == 0 || bz == 0) return;\n"
                        "    /* cuLaunchKernel takes 32-bit dims: a larger (or negative) value must not wrap */\n"
                        "    if ((gx | gy | gz | bx | by | bz | smem) > 0xFFFFFFFFULL) {\n"
                        "        fprintf(stderr, \"lattice gpu: gpu_launch(%s): grid (%lld, %lld, %lld), block (%lld, %lld, %lld) or smem %lld out of 32-bit range\\n\",\n"
                        "                entry, (long long)gx, (long long)gy, (long long)gz, (long long)bx, (long long)by, (long long)bz, (long long)smem);\n"
                        "        exit(1);\n"
                        "    }\n"
                        "    if (nargs < 0 || nargs > 16) { fprintf(stderr, \"lattice gpu: invalid kernel arg count %lld\\n\", (long long)nargs); exit(1); }\n"
                        "    void *fn = lat_cuda_get_fn(ptx, entry);\n"
                        "    if (smem > 49152 && p_fsetattr) LAT_CU_CHK(p_fsetattr(fn, 8, (int)smem), \"cuFuncSetAttribute(MAX_DYNAMIC_SMEM)\");\n"
                        "    uint64_t copy[16]; void *ptrs[16];\n"
                        "    for (int64_t i = 0; i < nargs; i++) { copy[i] = packed[7 + i]; ptrs[i] = &copy[i]; }\n"
                        "    LAT_CU_CHK(p_launch(fn, (unsigned)gx, (unsigned)gy, (unsigned)gz,\n"
                        "                        (unsigned)bx, (unsigned)by, (unsigned)bz,\n"
                        "                        (unsigned)smem, g_cur_stream, ptrs, NULL), \"cuLaunchKernel(@gpu)\");\n"
                        "}\n"
                        "/* cuMemAlloc rejects 0 bytes; like malloc(0), return a null handle that gpu_free accepts */\n"
                        "uint64_t gpu_alloc(size_t bytes) { if (bytes == 0) return 0; lat_cuda_init(); uint64_t p = 0; LAT_CU_CHK(p_alloc(&p, bytes), \"cuMemAlloc\"); return p; }\n"
                        "void gpu_free(uint64_t p) { if (p) { lat_cuda_init(); LAT_CU_CHK(p_free(p), \"cuMemFree\"); } }\n"
                        "void *gpu_alloc_pinned(size_t bytes) { lat_cuda_init(); void *p = NULL; LAT_CU_CHK(p_halloc(&p, bytes, 0), \"cuMemHostAlloc\"); return p; }\n"
                        "void gpu_free_pinned(void *p) { if (p) { lat_cuda_init(); LAT_CU_CHK(p_hfree(p), \"cuMemFreeHost\"); } }\n"
                        "void gpu_h2d(uint64_t dst, const void *src, size_t bytes) { lat_cuda_init(); LAT_CU_CHK(p_h2d(dst, src, bytes), \"cuMemcpyHtoD\"); }\n"
                        "void gpu_d2h(void *dst, uint64_t src, size_t bytes) { lat_cuda_init(); LAT_CU_CHK(p_d2h(dst, src, bytes), \"cuMemcpyDtoH\"); }\n"
                        "void gpu_h2d_async(uint64_t dst, const void *src, size_t bytes, void *s) { lat_cuda_init(); LAT_CU_CHK(p_h2da(dst, src, bytes, s), \"cuMemcpyHtoDAsync\"); }\n"
                        "void gpu_d2h_async(void *dst, uint64_t src, size_t bytes, void *s) { lat_cuda_init(); LAT_CU_CHK(p_d2ha(dst, src, bytes, s), \"cuMemcpyDtoHAsync\"); }\n"
                        "static void lat_cu_scratch_evict(void *s);\n"
                        "void *gpu_stream_create(void) { lat_cuda_init(); void *s = NULL; LAT_CU_CHK(p_screat(&s, 0), \"cuStreamCreate\"); return s; }\n"
                        "void gpu_stream_destroy(void *s) { if (s) { lat_cuda_init(); lat_cu_scratch_evict(s); LAT_CU_CHK(p_sdest(s), \"cuStreamDestroy\"); } }\n"
                        "void gpu_stream_sync(void *s) { if (s) { lat_cuda_init(); LAT_CU_CHK(p_ssync(s), \"cuStreamSynchronize\"); } }\n"
                        "void gpu_set_stream(void *s) { g_cur_stream = s; }\n"
                        "void gpu_sync(void) { lat_cuda_init(); LAT_CU_CHK(p_sync(), \"cuCtxSynchronize\"); }\n"
                        "/* Work launched by this thread goes to g_cur_stream, so while a graph is being captured the\n"
                        " * capture stream is made current (otherwise launches hit the default stream and the capture\n"
                        " * fails with CUDA error 906); gpu_graph_end restores the stream that was current before. */\n"
                        "static __thread void *g_capture_stream, *g_stream_before_capture;\n"
                        "void gpu_graph_begin(void *s) {\n"
                        "    lat_cuda_init();\n"
                        "    if (!p_gbegin) { fprintf(stderr, \"lattice gpu: cuStreamBeginCapture unavailable\\n\"); exit(1); }\n"
                        "    if (g_capture_stream) { fprintf(stderr, \"lattice gpu: gpu_graph_begin while this thread is already capturing (call gpu_graph_end first)\\n\"); exit(1); }\n"
                        "    if (!s) s = g_cur_stream;\n"
                        "    if (!s) { fprintf(stderr, \"lattice gpu: gpu_graph_begin requires a non-default stream (call gpu_stream_create)\\n\"); exit(1); }\n"
                        "    LAT_CU_CHK(p_gbegin(s, 2 /* CU_STREAM_CAPTURE_MODE_RELAXED */), \"cuStreamBeginCapture\");\n"
                        "    g_stream_before_capture = g_cur_stream;\n"
                        "    g_capture_stream = s;\n"
                        "    g_cur_stream = s;\n"
                        "}\n"
                        "void *gpu_graph_end(void *s) {\n"
                        "    lat_cuda_init();\n"
                        "    if (!p_gend || !p_ginst || !p_gdest) { fprintf(stderr, \"lattice gpu: CUDA Graph API unavailable\\n\"); exit(1); }\n"
                        "    if (!g_capture_stream) { fprintf(stderr, \"lattice gpu: gpu_graph_end without gpu_graph_begin on this thread\\n\"); exit(1); }\n"
                        "    if (!s) s = g_capture_stream;\n"
                        "    if (s != g_capture_stream) { fprintf(stderr, \"lattice gpu: gpu_graph_end must get the stream passed to gpu_graph_begin\\n\"); exit(1); }\n"
                        "    g_cur_stream = g_stream_before_capture;\n"
                        "    g_capture_stream = NULL;\n"
                        "    void *graph = NULL, *gexec = NULL;\n"
                        "    LAT_CU_CHK(p_gend(s, &graph), \"cuStreamEndCapture\");\n"
                        "    LAT_CU_CHK(p_ginst(&gexec, graph, 0ULL), \"cuGraphInstantiateWithFlags\");\n"
                        "    LAT_CU_CHK(p_gdest(graph), \"cuGraphDestroy\");\n"
                        "    return gexec;\n"
                        "}\n"
                        "void gpu_graph_launch(void *gexec, void *s) {\n"
                        "    if (!gexec) return;\n"
                        "    lat_cuda_init();\n"
                        "    if (!s) s = g_cur_stream;\n"
                        "    LAT_CU_CHK(p_glaunch(gexec, s), \"cuGraphLaunch\");\n"
                        "}\n"
                        "void gpu_graph_destroy(void *gexec) {\n"
                        "    if (gexec && p_gexdest) { lat_cuda_init(); LAT_CU_CHK(p_gexdest(gexec), \"cuGraphExecDestroy\"); }\n"
                        "}\n"
                        "/* Helpers for the LLM kernel wrappers below. Lattice passes int64 sizes and the kernels take\n"
                        " * u32: a size that does not fit is an error, not something to truncate. */\n"
                        "static inline uint32_t lat_cu_dim(const char *op, int64_t v) {\n"
                        "    if (v < 0 || v > 0xFFFFFFFFLL) { fprintf(stderr, \"lattice gpu: %s: size %lld out of range\\n\", op, (long long)v); exit(1); }\n"
                        "    return (uint32_t)v;\n"
                        "}\n"
                        "static inline void lat_cu_bad_args(const char *op, const char *why) {\n"
                        "    fprintf(stderr, \"lattice gpu: %s: %s\\n\", op, why); exit(1);\n"
                        "}\n"
                        "static inline unsigned lat_cu_blocks(uint32_t n, unsigned per_block) {\n"
                        "    return (unsigned)(((uint64_t)n + per_block - 1u) / per_block); /* n + per_block may not fit u32 */\n"
                        "}\n"
                        "static inline void lat_cu_launch(const char *what, void *fn, unsigned gx, unsigned gy, unsigned bx, unsigned by, void **args) {\n"
                        "    LAT_CU_CHK(p_launch(fn, gx, gy, 1, bx, by, 1, 0, g_cur_stream, args, NULL), what);\n"
                        "}\n"
                        "static inline void lat_cu_launch_z(const char *what, void *fn, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, void **args) {\n"
                        "    LAT_CU_CHK(p_launch(fn, gx, gy, gz, bx, by, 1, 0, g_cur_stream, args, NULL), what);\n"
                        "}\n"
                        "static inline void lat_cu_launch_z_smem(const char *what, void *fn, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, unsigned smem, void **args) {\n"
                        "    if (smem > 49152u && p_fsetattr) LAT_CU_CHK(p_fsetattr(fn, 8, (int)smem), \"cuFuncSetAttribute(MAX_DYNAMIC_SMEM)\");\n"
                        "    LAT_CU_CHK(p_launch(fn, gx, gy, gz, bx, by, 1, smem, g_cur_stream, args, NULL), what);\n"
                        "}\n"
                        "/* Device scratch for wrapper temporaries, one buffer per (stream, slot). Work on one stream runs\n"
                        " * in order, so the next call on that stream may reuse the buffer, but streams never share one.\n"
                        " * Growing frees the old buffer, which a previously captured CUDA graph may still use. */\n"
                        "enum { LAT_CU_SCRATCH_CE_SCALE, LAT_CU_SCRATCH_FAB_LSE };\n"
                        "typedef struct { void *stream; int slot; uint64_t ptr; size_t cap; } LatCuScratch;\n"
                        "static LatCuScratch *g_scratch;\n"
                        "static int g_scratch_n, g_scratch_cap;\n"
                        "static pthread_mutex_t g_scratch_mu = PTHREAD_MUTEX_INITIALIZER;\n"
                        "static void lat_cu_scratch_evict(void *s) {\n"
                        "    pthread_mutex_lock(&g_scratch_mu);\n"
                        "    for (int i = 0; i < g_scratch_n; ) {\n"
                        "        if (g_scratch[i].stream == s) {\n"
                        "            if (g_scratch[i].ptr) LAT_CU_CHK(p_free(g_scratch[i].ptr), \"cuMemFree(scratch)\");\n"
                        "            g_scratch[i] = g_scratch[--g_scratch_n];\n"
                        "        } else {\n"
                        "            i++;\n"
                        "        }\n"
                        "    }\n"
                        "    pthread_mutex_unlock(&g_scratch_mu);\n"
                        "}\n"
                        "static uint64_t lat_cu_scratch(int slot, size_t bytes) {\n"
                        "    lat_cuda_init();\n"
                        "    pthread_mutex_lock(&g_scratch_mu);\n"
                        "    LatCuScratch *e = NULL;\n"
                        "    for (int i = 0; i < g_scratch_n && !e; i++) {\n"
                        "        if (g_scratch[i].stream == g_cur_stream && g_scratch[i].slot == slot) e = &g_scratch[i];\n"
                        "    }\n"
                        "    if (!e) {\n"
                        "        if (g_scratch_n >= g_scratch_cap) {\n"
                        "            int nc = g_scratch_cap ? g_scratch_cap * 2 : 8;\n"
                        "            LatCuScratch *tmp = (LatCuScratch *)realloc(g_scratch, (size_t)nc * sizeof(LatCuScratch));\n"
                        "            if (!tmp) { fprintf(stderr, \"lattice gpu: OOM in scratch table\\n\"); exit(1); }\n"
                        "            g_scratch = tmp; g_scratch_cap = nc;\n"
                        "        }\n"
                        "        e = &g_scratch[g_scratch_n++];\n"
                        "        e->stream = g_cur_stream; e->slot = slot; e->ptr = 0; e->cap = 0;\n"
                        "    }\n"
                        "    if (bytes > e->cap) {\n"
                        "        if (g_capture_stream && g_cur_stream == g_capture_stream) {\n"
                        "            pthread_mutex_unlock(&g_scratch_mu);\n"
                        "            fprintf(stderr, \"lattice gpu: scratch allocation cannot grow during CUDA graph capture (pre-warm op outside gpu_graph_begin..gpu_graph_end)\\n\");\n"
                        "            exit(1);\n"
                        "        }\n"
                        "        if (e->ptr) {\n"
                        "            int _rc = p_free(e->ptr);\n"
                        "            if (_rc == 900) {\n"
                        "                pthread_mutex_unlock(&g_scratch_mu);\n"
                        "                fprintf(stderr, \"lattice gpu: cuMemFree(scratch) failed during stream capture (900): pre-warm op outside gpu_graph_begin..gpu_graph_end\\n\");\n"
                        "                exit(1);\n"
                        "            }\n"
                        "            LAT_CU_CHK(_rc, \"cuMemFree(scratch)\");\n"
                        "        }\n"
                        "        int _rc = p_alloc(&e->ptr, bytes);\n"
                        "        if (_rc == 900) {\n"
                        "            pthread_mutex_unlock(&g_scratch_mu);\n"
                        "            fprintf(stderr, \"lattice gpu: cuMemAlloc(scratch) failed during stream capture (900): pre-warm op outside gpu_graph_begin..gpu_graph_end\\n\");\n"
                        "            exit(1);\n"
                        "        }\n"
                        "        LAT_CU_CHK(_rc, \"cuMemAlloc(scratch)\");\n"
                        "        e->cap = bytes;\n"
                        "    }\n"
                        "    uint64_t ptr = e->ptr;\n"
                        "    pthread_mutex_unlock(&g_scratch_mu);\n"
                        "    return ptr;\n"
                        "}\n"
                        "/* bs_nh_nkv = (B << 44) | (S << 24) | (nh << 12) | nkv for the attention ops (head dim 64).\n"
                        " * Returns 0 for an empty shape. The kernels form element offsets in 32 bits. */\n"
                        "typedef struct { uint32_t B, S, nh, nkv; } LatAttnDims;\n"
                        "static inline int lat_attn_dims(const char *op, int64_t bs_nh_nkv, LatAttnDims *d) {\n"
                        "    uint64_t p = (uint64_t)bs_nh_nkv;\n"
                        "    d->B = (uint32_t)((p >> 44) & 0xFFFFFu); d->S = (uint32_t)((p >> 24) & 0xFFFFFu);\n"
                        "    d->nh = (uint32_t)((p >> 12) & 0xFFFu); d->nkv = (uint32_t)(p & 0xFFFu);\n"
                        "    if (d->B == 0 || d->S == 0 || d->nh == 0) return 0;\n"
                        "    if (d->nkv == 0 || d->nh % d->nkv != 0) lat_cu_bad_args(op, \"nh must be a multiple of nkv (bs_nh_nkv = B << 44 | S << 24 | nh << 12 | nkv)\");\n"
                        "    if ((uint64_t)d->B * d->S * d->nh * 64u > 0xFFFFFFFFu) lat_cu_bad_args(op, \"B * S * nh * 64 must fit in 32 bits\");\n"
                        "    return 1;\n"
                        "}\n"
                        "/* CUDA limits gridDim.y to 65535, so wrappers that index by grid y launch in slices */\n"
                        "#define LAT_CU_MAX_GRID_Y 65535u\n"
                        "/* The helpers below take the kernel the wrapper looked up, so that every wrapper names the\n"
                        " * entry points it launches (the compiler checks those names against the PTX module) */\n"
                        "static inline void lat_rmsnorm_bwd(void *fn, const char *op, uint64_t dx, uint64_t dw, uint64_t dy, uint64_t in, uint64_t w,\n"
                        "                                   int64_t rows_cols, float eps) {\n"
                        "    uint32_t r32 = (uint32_t)((uint64_t)rows_cols >> 32), c32 = (uint32_t)rows_cols;\n"
                        "    if (c32 == 0) return;\n"
                        "    if (r32 == 0) lat_cu_bad_args(op, \"rows_cols must be (rows << 32) | cols\");\n"
                        "    void *args[7] = { &dx, &dw, &dy, &in, &w, &c32, &eps };\n"
                        "    lat_cu_launch(\"cuLaunchKernel(rmsnorm_bwd)\", fn, r32, 1, 256, 1, args);\n"
                        "}\n"
                        "/* lat_relu2_bwd_fp8 quantises src (times ReLU^2' of pre when pre != 0) to fp8 [rows, cols] and\n"
                        " * its transpose [cols, rows]. Grid y covers 32 rows per block, so larger inputs go in row slices. */\n"
                        "static inline void lat_fp8_dual(void *fn, const char *what, uint64_t out, uint64_t out_t, uint64_t scale, uint64_t src,\n"
                        "                                uint64_t pre, uint32_t r32, uint32_t c32) {\n"
                        "    if (r32 == 0 || c32 == 0) return;\n"
                        "    for (uint32_t r0 = 0; r0 < r32; ) {\n"
                        "        uint32_t nr = r32 - r0 < LAT_CU_MAX_GRID_Y * 32u ? r32 - r0 : LAT_CU_MAX_GRID_Y * 32u;\n"
                        "        uint64_t first = (uint64_t)r0 * c32;\n"
                        "        uint64_t o = out ? out + first : 0, ot = out_t ? out_t + r0 : 0;\n"
                        "        uint64_t s = src + first * 4, p = pre ? pre + first * 4 : 0;\n"
                        "        void *args[8] = { &o, &ot, &scale, &s, &p, &nr, &c32, &r32 }; /* r32 = row stride of out_t */\n"
                        "        lat_cu_launch(what, fn, lat_cu_blocks(c32, 32), lat_cu_blocks(nr, 32), 32, 8, args);\n"
                        "        r0 += nr;\n"
                        "    }\n"
                        "}\n";
                    fwrite(k_cuda_rt, 1, sizeof(k_cuda_rt) - 1, rf);
                    if (!emit_gpu_llm_wrappers(c, rf)) ok = false;
                }
                if (!lat_close_output(rf, rt_path)) ok = false;
            }
        }
        if (ok) ok = run_hosted_link(obj_path, rt_path, out_path, has_cuda_plans, opts->ldflags);
        if (rt_path[0]) unlink(rt_path);
    }
    if (link_hosted && obj_path[0]) unlink(obj_path);

    if (ok) {
        /* Line entries are only recorded on the direct path, so IR-only programs get
         * no .debug_line: claim DWARF only when the object actually carries some. */
        const char *elf_kind = c->line_count > 0 ? ", ELF64+DWARF" : ", ELF64";
        printf("Compiled %s -> %s in %.2f ms (%d funcs, %d AVX2/dataflow plans, %zu B .text, %d structs%s%s)\n",
               in_path, out_path, compile_ms, c->func_count, plans_compiled, c->text_len, c->struct_count,
               opts->direct_elf ? ", direct ET_EXEC" : (opts->win64 ? ", Win64 PE/COFF" : (opts->macos_x64 ? ", macOS Mach-O" : elf_kind)),
               opts->return_thunk ? "+retthunk" : "");
    }

    free(c->funcs);
    free(c->func_sigs);
    free(c->relocs);
    free(c->unwind_ops);
    free(c->consts);
    free(c->structs);
    free(c->globals);
    free(c->imported);
    free(c->lines);
    free(c->text);
    free(c->rodata);
    free(c->plane12_src); free_plane12_segments(c);
    free(c);
    return ok;
}

bool lat_compile_unified(const char *in_path, const char *out_path,
                         bool link_exe, bool freestanding, bool win64,
                         bool sanitize, bool direct_elf) {
    LatCompileOpts opts;
    memset(&opts, 0, sizeof(opts));
    opts.link_exe = link_exe;
    opts.freestanding = freestanding;
    opts.win64 = win64;
    opts.sanitize = sanitize;
    opts.direct_elf = direct_elf;
    return lat_compile_unified_opts(in_path, out_path, &opts);
}
