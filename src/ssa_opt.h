#ifndef LATTICE_SSA_H
#define LATTICE_SSA_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/*
 * Lattice-Native Optimizing SSA IR & Linear-Scan x86-64 Backend
 *
 * Designed specifically for Lattice:
 *   - Dynamically grown flat SoA arenas (no fixed instruction limits)
 *   - Near-linear optimization passes: Constant Folding, Algebraic Simplification,
 *     Strength Reduction, Global Value Numbering (GVN/CSE), Dead Code Elimination
 *   - Linear-scan register allocation over x86-64 GPRs + direct machine code emission
 *   - Built-in differential fuzzer (`lattice fuzz-ssa`) verifying optimized native
 *     x86-64 against an unoptimized SSA reference interpreter
 */

typedef enum {
    SSA_NOP = 0,
    SSA_CONST,    /* imm */
    SSA_PARAM,    /* arg0 = param_idx (0..3) */
    SSA_ADD,      /* arg0, arg1 */
    SSA_SUB,
    SSA_MUL,
    SSA_AND,
    SSA_OR,
    SSA_XOR,
    SSA_SHL,      /* arg0 << (arg1 & 63) */
    SSA_SHR,      /* arithmetic arg0 >> (arg1 & 63) */
    SSA_USHR,     /* logical arg0 >>> (arg1 & 63) */
    SSA_SLT,      /* arg0 < arg1 ? 1 : 0 */
    SSA_SEQ,      /* arg0 == arg1 ? 1 : 0 */
    SSA_SELECT,   /* arg0 ? arg1 : arg2 (branchless cmovne!) */
    SSA_RET,      /* arg0 */
} SsaOp;

typedef struct {
    SsaOp op;
    int32_t arg0;
    int32_t arg1;
    int32_t arg2;
    int64_t imm;
    bool dead;
    int reg;      /* allocated x86-64 GPR or -1 if spilled */
    int spill;    /* stack spill slot if reg < 0 */
} SsaInst;

typedef struct {
    SsaInst *insts;
    int count;
    int cap;
    int param_count;
    int spill_count;
    int insts_before_opt;
    int insts_after_opt;
} SsaFunc;

typedef int64_t (*SsaFn4)(int64_t a0, int64_t a1, int64_t a2, int64_t a3);

typedef struct {
    uint8_t *code;
    size_t code_size;
    size_t mmap_size;
    SsaFn4 fn;
    double compile_us;
} SsaCompiled;

void ssa_init(SsaFunc *f, int param_count);
void ssa_free(SsaFunc *f);
int32_t ssa_emit(SsaFunc *f, SsaOp op, int32_t a0, int32_t a1, int32_t a2, int64_t imm);

/* Reference interpreter (ground-truth oracle for fuzzing) */
int64_t ssa_interp(const SsaFunc *f, const int64_t *args);

/* Optimization pipeline: ConstFold + AlgSimp + GVN + DCE */
void ssa_optimize(SsaFunc *f);

/* Linear-scan register allocation + direct x86-64 machine code emission */
bool ssa_compile_x64(SsaFunc *f, SsaCompiled *out);
void ssa_free_compiled(SsaCompiled *c);

/* Differential fuzzer CLI entry */
int ssa_run_fuzzer(int num_progs, uint64_t seed);

/* C header binding generator (cbindgen.c) */
typedef enum {
    BG_TARGET_LINUX = 0, /* x86-64 SysV, LP64 (the default) */
    BG_TARGET_WIN64,     /* x86-64 Windows, LLP64: long is 32 bits, wchar_t 16 */
    BG_TARGET_MACOS,     /* x86-64 macOS: LP64 like Linux, Mach-O symbols */
} BgTarget;

typedef struct {
    bool use_preprocessor;          /* run `$CC -E` first (default); --no-cpp turns it off */
    BgTarget target;
    const char *const *cpp_args;    /* -I/-D/-U/-isystem/-isysroot/-include flags passed through */
    int cpp_arg_count;
} BgOptions;
int lat_cmd_bindgen(const char *header_path, const char *out_path, const BgOptions *opts);

#endif /* LATTICE_SSA_H */
