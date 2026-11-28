#include "lattice.h"
#include "lattice_sys.h"
#include "ssa_opt.h"

#include <errno.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void print_usage(void) {
    fprintf(stderr,
        "Lattice — Two-Plane (Logical Semantics + Physical Realization) Native Toolchain\n"
        "Usage:\n"
        "  lattice check <file.lat> [--json]\n"
        "  lattice query <file.lat> [--json]\n"
        "  lattice emit-ir <file.lat> <plan_name>\n"
        "  lattice emit-asm <file.lat> <plan_name> [--bin <out.bin>]\n"
        "  lattice build <file.lat> <plan_name> -o <out.o> [--symbol <name>]\n"
        "  lattice build-sys <file.lat> -o <out.o>\n"
        "  lattice compile <file.lat> -o <out_exe_or_o> [--freestanding] [--target=win64] [--sanitize] [--direct-elf]\n"
        "  lattice fuzz-ssa [--iters N] [--seed S]\n"
        "  lattice bindgen <header.h> [-o <out.lat>] [-I dir] [-D name[=val]] [--no-cpp]\n"
        "  lattice diff-test <file.lat> <kernel_name> [--json]\n"
        "  lattice bench <file.lat> <kernel_name> [--count N] [--iters K] [--json]\n");
}

static void print_json_str(const char *s) {
    putchar('"');
    for (; *s; s++) {
        unsigned char c = (unsigned char)*s;
        if (c == '"') fputs("\\\"", stdout);
        else if (c == '\\') fputs("\\\\", stdout);
        else if (c == '\n') fputs("\\n", stdout);
        else if (c == '\r') fputs("\\r", stdout);
        else if (c == '\t') fputs("\\t", stdout);
        else if (c < 0x20) printf("\\u%04x", c);
        else putchar(c);
    }
    putchar('"');
}

static void print_diags(const LatModule *mod, bool as_json) {
    if (as_json) {
        printf("{\"ok\":false,\"diagnostics\":[");
        for (int i = 0; i < mod->diag_count; i++) {
            if (i > 0) printf(",");
            printf("{\"line\":%d,\"col\":%d,\"message\":", mod->diags[i].line, mod->diags[i].col);
            print_json_str(mod->diags[i].message);
            putchar('}');
        }
        printf("]}\n");
    } else {
        for (int i = 0; i < mod->diag_count; i++) {
            fprintf(stderr, "%s:%d:%d: error: %s\n",
                    mod->source_path, mod->diags[i].line, mod->diags[i].col, mod->diags[i].message);
        }
    }
}

static int cmd_check(const LatModule *mod, bool as_json) {
    if (as_json) {
        printf("{\"ok\":true,\"tables\":%d,\"kernels\":%d,\"plans\":%d}\n",
               mod->table_count, mod->kernel_count, mod->plan_count);
    } else {
        printf("OK: %s (%d tables, %d kernels, %d plans)\n",
               mod->source_path, mod->table_count, mod->kernel_count, mod->plan_count);
    }
    return 0;
}

static int cmd_query(const LatModule *mod, bool as_json) {
    if (as_json) {
        printf("{\"tables\":[");
        for (int i = 0; i < mod->table_count; i++) {
            const LatTable *t = &mod->tables[i];
            if (i > 0) printf(",");
            printf("{\"name\":\"%s\",\"hash\":\"%016" PRIx64 "\",\"fields\":[",
                   t->name, t->content_hash);
            for (int f = 0; f < t->field_count; f++) {
                if (f > 0) printf(",");
                printf("\"%s\"", t->fields[f].name);
            }
            printf("]}");
        }
        printf("],\"kernels\":[");
        for (int i = 0; i < mod->kernel_count; i++) {
            const LatKernel *k = &mod->kernels[i];
            if (i > 0) printf(",");
            printf("{\"name\":\"%s\",\"hash\":\"%016" PRIx64 "\","
                   "\"insts\":%d,\"requires\":%d,\"has_where\":%s,\"reductions\":%d}",
                   k->name, k->content_hash, k->inst_count, k->require_count,
                   k->where_inst >= 0 ? "true" : "false", k->reduce_param_count);
        }
        printf("],\"plans\":[");
        for (int i = 0; i < mod->plan_count; i++) {
            const LatPlan *pl = &mod->plans[i];
            if (i > 0) printf(",");
            printf("{\"name\":\"%s\",\"kernel\":\"%s\",\"hash\":\"%016" PRIx64 "\","
                   "\"vectorize\":\"%s\",\"unroll\":%d,\"fma\":%s,\"parallel\":%d}",
                   pl->name, pl->kernel_name, pl->content_hash,
                   pl->vec_mode == LAT_VEC_AVX2 ? "avx2" : "scalar",
                   pl->unroll, pl->fma ? "true" : "false", pl->parallel);
        }
        printf("]}\n");
    } else {
        printf("=== Content-Addressed Semantic Graph (%s) ===\n", mod->source_path);
        for (int i = 0; i < mod->table_count; i++) {
            const LatTable *t = &mod->tables[i];
            printf("  table  %-18s  #%016" PRIx64 "  (%d fields)\n",
                   t->name, t->content_hash, t->field_count);
        }
        for (int i = 0; i < mod->kernel_count; i++) {
            const LatKernel *k = &mod->kernels[i];
            printf("  kernel %-18s  #%016" PRIx64 "  (%d insts, %d contracts, where=%s, reductions=%d)\n",
                   k->name, k->content_hash, k->inst_count, k->require_count,
                   k->where_inst >= 0 ? "yes" : "no", k->reduce_param_count);
        }
        for (int i = 0; i < mod->plan_count; i++) {
            const LatPlan *pl = &mod->plans[i];
            printf("  plan   %-18s  #%016" PRIx64 "  -> %s [vec=%s, unroll=%d, fma=%s, parallel=%d]\n",
                   pl->name, pl->content_hash, pl->kernel_name,
                   pl->vec_mode == LAT_VEC_AVX2 ? "avx2" : "scalar",
                   pl->unroll, pl->fma ? "on" : "off", pl->parallel);
        }
    }
    return 0;
}

static const char *field_type_name(LatScalarType t) {
    switch (t) {
        case LAT_TYPE_F32: return "f32";
        case LAT_TYPE_U8:  return "u8";
        case LAT_TYPE_U16: return "u16";
        case LAT_TYPE_I16: return "i16";
        case LAT_TYPE_I32: return "i32";
    }
    return "?";
}

/* diff-test and bench JIT plans and call them in-process with the 1D stream ABI (diff-test also
 * has a block harness). Returns why a plan cannot run that way, or NULL if it can. */
static const char *host_run_skip_reason(const LatModule *mod, const LatPlan *pl, bool allow_block) {
    if (pl->target != LAT_TARGET_CPU_X64 && pl->target != LAT_TARGET_MACOS_X64) {
        return "target is not x86-64 (check GPU/arm64 plans with build / spirv-dis)";
    }
    if (mod->kernels[pl->kernel_idx].is_2d) return "2D stencil plans use the (w, h, stride) ABI";
    if (pl->block_size > 0 && !allow_block) return "block plans use the (src, dst, strides) ABI";
    return NULL;
}

static int cmd_emit_ir(const LatModule *mod, const char *plan_name) {
    int pidx = lat_find_plan(mod, plan_name);
    if (pidx < 0) {
        fprintf(stderr, "error: unknown plan '%s'\n", plan_name);
        return 1;
    }
    const LatPlan *pl = &mod->plans[pidx];
    const LatKernel *k = &mod->kernels[pl->kernel_idx];

    LatLowered low;
    if (!lat_lower_plan(mod, pl->kernel_idx, pidx, &low)) return 1;

    printf("; Lowered SSA IR for plan '%s' (kernel '%s', hash #%016" PRIx64 ")\n",
           pl->name, k->name, low.lowered_hash);
    printf("; vec=%s, unroll=%d, fma=%s, parallel=%d, hoisted_vals=%d, hoisted_ptrs=%d, regs=%d, spills=%d\n",
           pl->vec_mode == LAT_VEC_AVX2 ? "avx2" : "scalar",
           pl->unroll, pl->fma ? "on" : "off", pl->parallel,
           low.hoisted_reg_count, low.hoisted_stream_count,
           low.max_reg_used + 1, low.spill_count);

    const char *rprefix = (pl->vec_mode == LAT_VEC_AVX2) ? "ymm" : "xmm";
    for (int i = 0; i < low.inst_count; i++) {
        const LatInst *in = &low.insts[i];
        if (in->dead) continue;
        if (in->op == LAT_OP_STORE_FIELD) {
            const LatTable *tbl = &mod->tables[k->params[in->arg0].table_idx];
            printf("  store.field  %s.%s <- %%%d%s\n",
                   k->params[in->arg0].name, tbl->fields[in->arg1].name, in->arg2,
                   low.where_inst >= 0 ? " [masked]" : "");
        } else if (in->op == LAT_OP_EMIT_REDUCE) {
            printf("  emit.reduce  red[%d] (%s) <- %%%d%s\n",
                   in->arg0, lat_reduce_name((LatReduceOp)in->arg1), in->arg2,
                   low.where_inst >= 0 ? " [masked]" : "");
        } else {
            char rbuf[32];
            if (low.reg_of[i] >= 0) snprintf(rbuf, sizeof(rbuf), "%s%d", rprefix, low.reg_of[i]);
            else snprintf(rbuf, sizeof(rbuf), "spill%d", low.spill_of[i]);
            printf("  %s%%%d [%s] = %-12s",
                   in->hoisted ? "[HOIST] " : "        ",
                   i, rbuf, lat_op_name(in->op));
            switch (in->op) {
                case LAT_OP_CONST_F32:
                    printf(" %g\n", in->imm_f32);
                    break;
                case LAT_OP_LOAD_SCALAR:
                    printf(" scalar[%d]\n", in->arg0);
                    break;
                case LAT_OP_LOAD_FIELD: {
                    const LatTable *tbl = &mod->tables[k->params[in->arg0].table_idx];
                    printf(" %s.%s (%s)\n", k->params[in->arg0].name,
                           tbl->fields[in->arg1].name,
                           pl->layouts[in->arg0] == LAT_LAYOUT_SOA ? "soa" : "aos");
                    break;
                }
                case LAT_OP_ADD: case LAT_OP_SUB: case LAT_OP_MUL:
                case LAT_OP_DIV: case LAT_OP_MIN: case LAT_OP_MAX:
                case LAT_OP_CMP: case LAT_OP_MASK_AND: case LAT_OP_MASK_OR:
                    printf(" %%%d, %%%d\n", in->arg0, in->arg1);
                    break;
                case LAT_OP_NEG: case LAT_OP_ABS: case LAT_OP_SQRT:
                    printf(" %%%d\n", in->arg0);
                    break;
                case LAT_OP_FMA:
                    printf(" %%%d, %%%d, %%%d\n", in->arg0, in->arg1, in->arg2);
                    break;
                case LAT_OP_ROUND_SAT:
                    printf(" %%%d (as %s)\n", in->arg0, field_type_name((LatScalarType)in->arg1));
                    break;
                default:
                    printf("\n");
                    break;
            }
        }
    }
    return 0;
}

static int cmd_emit_asm(const LatModule *mod, const char *plan_name, const char *bin_out) {
    int pidx = lat_find_plan(mod, plan_name);
    if (pidx < 0) {
        fprintf(stderr, "error: unknown plan '%s'\n", plan_name);
        return 1;
    }
    const LatPlan *pl = &mod->plans[pidx];
    LatLowered low;
    if (!lat_lower_plan(mod, pl->kernel_idx, pidx, &low)) return 1;

    bool is_arm64 = (pl->target == LAT_TARGET_CPU_ARM64 || pl->target == LAT_TARGET_MACOS_ARM64);
    LatCompiled comp;
    bool ok_c = is_arm64 ? lat_compile_arm64(&low, &comp) : lat_compile_x64(&low, &comp);
    if (!ok_c) {
        fprintf(stderr, "error: native codegen failed\n");
        return 1;
    }

    const char *arch_name = is_arm64 ? "AArch64" : "x86-64";
    if (bin_out) {
        FILE *f = fopen(bin_out, "wb");
        if (!f) {
            fprintf(stderr, "error: cannot write '%s'\n", bin_out);
            lat_free_compiled(&comp);
            return 1;
        }
        fwrite(comp.code, 1, comp.code_size, f);
        fclose(f);
        printf("Wrote %zu bytes of %s machine code to %s (compiled in %.1f us)\n",
               comp.code_size, arch_name, bin_out, comp.compile_us);
    } else {
        printf("; %s machine code for plan '%s' (%zu bytes, compiled in %.1f us)\n",
               arch_name, pl->name, comp.code_size, comp.compile_us);
        for (size_t i = 0; i < comp.code_size; i++) {
            if ((i & 15) == 0) printf("%04zx: ", i);
            printf("%02x ", comp.code[i]);
            if ((i & 15) == 15 || i + 1 == comp.code_size) printf("\n");
        }
    }
    lat_free_compiled(&comp);
    return 0;
}

static int cmd_build(const LatModule *mod, const char *plan_name,
                     const char *out_path, const char *symbol_override) {
    int pidx = lat_find_plan(mod, plan_name);
    if (pidx < 0) {
        fprintf(stderr, "error: unknown plan '%s'\n", plan_name);
        return 1;
    }
    const LatPlan *pl = &mod->plans[pidx];
    const LatKernel *k = &mod->kernels[pl->kernel_idx];

    LatLowered low;
    if (!lat_lower_plan(mod, pl->kernel_idx, pidx, &low)) return 1;

    if (pl->target == LAT_TARGET_SPIRV_COMP || pl->target == LAT_TARGET_SPIRV_VERT ||
        pl->target == LAT_TARGET_SPIRV_FRAG) {
        size_t nbytes = 0; double us = 0.0;
        if (!lat_emit_spirv(&low, out_path, &nbytes, &us)) {
            fprintf(stderr, "error: SPIR-V codegen failed for '%s'\n", out_path);
            return 1;
        }
        const char *stage = (pl->target == LAT_TARGET_SPIRV_COMP) ? "compute" :
                            (pl->target == LAT_TARGET_SPIRV_VERT) ? "vertex" : "fragment";
        printf("Built SPIR-V %s shader %s (kernel '%s', %zu bytes, compiled in %.1f us)\n",
               stage, out_path, k->name, nbytes, us);
        return 0;
    }
    if (pl->target == LAT_TARGET_PTX) {
        size_t nbytes = 0; double us = 0.0;
        if (!lat_emit_ptx(&low, out_path, &nbytes, &us)) {
            fprintf(stderr, "error: PTX codegen failed for '%s'\n", out_path);
            return 1;
        }
        printf("Built NVIDIA PTX compute kernel %s (kernel '%s', %zu bytes, compiled in %.1f us)\n",
               out_path, k->name, nbytes, us);
        return 0;
    }
    if (pl->target >= LAT_TARGET_WGSL_COMP && pl->target <= LAT_TARGET_HLSL_FRAG) {
        size_t nbytes = 0; double us = 0.0;
        if (!lat_emit_shader_text(&low, out_path, &nbytes, &us)) {
            fprintf(stderr, "error: GPU shader codegen failed for '%s'\n", out_path);
            return 1;
        }
        const char *lang = (pl->target <= LAT_TARGET_WGSL_FRAG) ? "WGSL" :
                           (pl->target <= LAT_TARGET_GLSL_FRAG) ? "GLSL 450" :
                           (pl->target <= LAT_TARGET_MSL_FRAG)  ? "Metal MSL" : "HLSL";
        printf("Built %s shader %s (kernel '%s', %zu bytes, compiled in %.1f us)\n",
               lang, out_path, k->name, nbytes, us);
        return 0;
    }

    bool is_arm64 = (pl->target == LAT_TARGET_CPU_ARM64 || pl->target == LAT_TARGET_MACOS_ARM64);
    bool is_macho = (pl->target == LAT_TARGET_MACOS_ARM64 || pl->target == LAT_TARGET_MACOS_X64);
    LatCompiled comp;
    bool ok_c = is_arm64 ? lat_compile_arm64(&low, &comp) : lat_compile_x64(&low, &comp);
    if (!ok_c) {
        fprintf(stderr, "error: native codegen failed\n");
        return 1;
    }

    char sym[160];
    if (symbol_override) {
        snprintf(sym, sizeof(sym), "%s", symbol_override);
    } else {
        snprintf(sym, sizeof(sym), "lat_%s_%s", k->name, pl->name);
    }

    bool ok = is_macho ? lat_write_macho64_object(out_path, sym, comp.code, comp.code_size, is_arm64)
            : is_arm64 ? lat_write_elf64_object_arm64(out_path, sym, comp.code, comp.code_size)
                       : lat_write_elf64_object(out_path, sym, comp.code, comp.code_size);
    if (!ok) {
        fprintf(stderr, "error: failed to write object '%s'\n", out_path);
        lat_free_compiled(&comp);
        return 1;
    }

    printf("Built %s object %s (symbol '%s', %zu bytes .text, compiled in %.1f us)\n",
           is_macho ? (is_arm64 ? "macOS ARM64/NEON Mach-O" : "macOS x86-64 Mach-O")
                    : (is_arm64 ? "Linux AArch64/NEON ELF64" : "Linux x86-64 ELF64"),
           out_path, sym, comp.code_size, comp.compile_us);
    lat_free_compiled(&comp);
    return 0;
}

static int cmd_diff_test(const LatModule *mod, const char *kernel_name, bool as_json) {
    int kidx = lat_find_kernel(mod, kernel_name);
    if (kidx < 0) {
        fprintf(stderr, "error: unknown kernel '%s'\n", kernel_name);
        return 1;
    }

    bool all_ok = true;
    int tested = 0;
    if (as_json) printf("{\"kernel\":\"%s\",\"results\":[", kernel_name);
    else printf("=== Differential Equivalence Test: %s ===\n", kernel_name);

    for (int i = 0; i < mod->plan_count; i++) {
        if (mod->plans[i].kernel_idx != kidx) continue;
        const char *skip = host_run_skip_reason(mod, &mod->plans[i], true);
        if (skip) {
            if (!as_json) printf("  [SKIP] %-18s  %s\n", mod->plans[i].name, skip);
            continue;
        }
        LatDiffResult res;
        if (!lat_run_diff_test(mod, kidx, i, &res)) {
            fprintf(stderr, "error: failed to run diff-test for plan '%s'\n", mod->plans[i].name);
            return 1;
        }
        if (!res.passed) all_ok = false;

        if (as_json) {
            if (tested > 0) printf(",");
            printf("{\"plan\":\"%s\",\"passed\":%s,\"elements\":%" PRId64 ","
                   "\"compile_us\":%.1f,\"max_abs_err\":%.3e,\"max_rel_err\":%.3e}",
                   mod->plans[i].name, res.passed ? "true" : "false",
                   res.count, res.compile_us, res.max_abs_err, res.max_rel_err);
        } else {
            if (res.passed) {
                printf("  [PASS] %-18s  compile=%6.1f us  max_rel_err=%.2e  (%" PRId64 " elems)\n",
                       mod->plans[i].name, res.compile_us, res.max_rel_err, res.count);
            } else {
                printf("  [FAIL] %-18s  table=%d field=%d idx=%" PRId64 " expected=%.6f actual=%.6f\n",
                       mod->plans[i].name, res.fail_table, res.fail_field,
                       res.fail_index, res.expected, res.actual);
            }
        }
        tested++;
    }
    if (as_json) printf("],\"all_passed\":%s}\n", all_ok ? "true" : "false");
    if (tested == 0) {
        fprintf(stderr, "error: no plan of kernel '%s' can be diff-tested on this host\n", kernel_name);
        return 1;
    }
    return all_ok ? 0 : 1;
}

static int cmd_bench(const LatModule *mod, const char *kernel_name,
                     int64_t count, int iters, bool as_json) {
    int kidx = lat_find_kernel(mod, kernel_name);
    if (kidx < 0) {
        fprintf(stderr, "error: unknown kernel '%s'\n", kernel_name);
        return 1;
    }

    int ran = 0;
    double baseline_ms = 0.0;

    if (as_json) {
        printf("{\"kernel\":\"%s\",\"count\":%" PRId64 ",\"iters\":%d,\"plans\":[",
               kernel_name, count, iters);
    } else {
        printf("=== Benchmark: %s (N=%" PRId64 ", iters=%d) ===\n", kernel_name, count, iters);
        printf("  %-18s  %3s  %9s  %6s  %8s  %8s  %8s  %8s  %7s\n",
               "Plan", "Thr", "Compile", "Bytes", "Best(ms)", "ns/elem", "GB/s", "GFLOP/s", "Speedup");
    }

    for (int i = 0; i < mod->plan_count; i++) {
        if (mod->plans[i].kernel_idx != kidx) continue;
        const char *skip = host_run_skip_reason(mod, &mod->plans[i], false);
        if (skip) {
            if (!as_json) printf("  %-18s  skipped: %s\n", mod->plans[i].name, skip);
            continue;
        }
        LatBenchResult res;
        if (!lat_run_bench(mod, kidx, i, count, iters, &res)) {
            fprintf(stderr, "error: benchmark failed for plan '%s'\n", mod->plans[i].name);
            return 1;
        }
        if (ran == 0) baseline_ms = res.best_ms;
        double speedup = (res.best_ms > 0.0) ? (baseline_ms / res.best_ms) : 1.0;

        if (as_json) {
            if (ran > 0) printf(",");
            printf("{\"plan\":\"%s\",\"threads\":%d,\"compile_us\":%.1f,\"code_bytes\":%zu,"
                   "\"hoisted_vals\":%d,\"hoisted_ptrs\":%d,"
                   "\"best_ms\":%.4f,\"avg_ms\":%.4f,\"ns_per_elem\":%.3f,"
                   "\"gb_per_sec\":%.2f,\"gflops\":%.2f,\"speedup\":%.2f}",
                   mod->plans[i].name, res.threads, res.compile_us, res.code_bytes,
                   res.hoisted_vals, res.hoisted_ptrs,
                   res.best_ms, res.avg_ms, res.ns_per_elem,
                   res.gb_per_sec, res.gflops, speedup);
        } else {
            printf("  %-18s  %3d  %6.1f us  %6zu  %8.3f  %8.3f  %8.2f  %8.2f  %6.2fx\n",
                   mod->plans[i].name, res.threads, res.compile_us, res.code_bytes,
                   res.best_ms, res.ns_per_elem, res.gb_per_sec, res.gflops, speedup);
        }
        ran++;
    }
    if (as_json) printf("]}\n");
    return 0;
}

/* The commands that take <file> as their first argument, and what their second argument names
 * (NULL when there is none). */
typedef struct {
    const char *name;
    const char *second_arg;
} FileCommand;

static const FileCommand FILE_COMMANDS[] = {
    { "check", NULL },          { "query", NULL },
    { "emit-ir", "plan_name" }, { "emit-asm", "plan_name" }, { "build", "plan_name" },
    { "build-sys", NULL },      { "compile", NULL },
    { "diff-test", "kernel_name" }, { "bench", "kernel_name" },
};

static const FileCommand *find_file_command(const char *name) {
    for (size_t i = 0; i < sizeof(FILE_COMMANDS) / sizeof(FILE_COMMANDS[0]); i++) {
        if (strcmp(FILE_COMMANDS[i].name, name) == 0) return &FILE_COMMANDS[i];
    }
    return NULL;
}

/* A missing positional argument shows up as absent or as the next option ("-o", "--json") */
static bool positional_missing(int argc, char **argv, int i) {
    return i >= argc || argv[i][0] == '-';
}

/* Options whose value is the next argument; a trailing one would otherwise be silently ignored */
static bool option_takes_value(const char *opt) {
    static const char *const VALUE_OPTIONS[] = { "--ldflags", "--count", "--iters", "--bin", "-o", "--symbol" };
    for (size_t i = 0; i < sizeof(VALUE_OPTIONS) / sizeof(VALUE_OPTIONS[0]); i++) {
        if (strcmp(VALUE_OPTIONS[i], opt) == 0) return true;
    }
    return false;
}

/* A whole decimal integer in [min, max], or false with an error naming the option */
static bool parse_int_option(const char *opt, const char *text, int64_t min, int64_t max, int64_t *out) {
    char *end = NULL;
    errno = 0;
    long long v = strtoll(text, &end, 10);
    if (end == text || *end != '\0' || errno == ERANGE || v < min || v > max) {
        fprintf(stderr, "error: %s expects an integer from %" PRId64 " to %" PRId64 ", got '%s'\n", opt, min, max, text);
        return false;
    }
    *out = (int64_t)v;
    return true;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        print_usage();
        return 1;
    }

    const char *cmd = argv[1];
    if (strcmp(cmd, "spirv-dis") == 0) {
        if (argc < 3) { print_usage(); return 1; }
        return lat_spirv_disassemble_and_validate(argv[2]);
    }
    if (strcmp(cmd, "fuzz-ssa") == 0) {
        int n = 10000;
        uint64_t seed = 0x5EEDCAFE12345678ULL;
        for (int i = 2; i < argc; i++) {
            if (strcmp(argv[i], "--iters") == 0 && i + 1 < argc) n = atoi(argv[++i]);
            else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) seed = (uint64_t)strtoull(argv[++i], NULL, 0);
        }
        return ssa_run_fuzzer(n, seed);
    }
    if (strcmp(cmd, "bindgen") == 0) {
        if (argc < 3) { print_usage(); return 1; }
        const char *out_p = NULL;
        /* Preprocessor flags are passed through verbatim; at most every argument is one */
        const char **cpp_args = (const char **)calloc((size_t)argc, sizeof(char *));
        if (!cpp_args) { fprintf(stderr, "bindgen error: out of memory\n"); return 1; }
        BgOptions opts = { true, cpp_args, 0 };
        for (int i = 3; i < argc; i++) {
            const char *a = argv[i];
            bool takes_value = strcmp(a, "-I") == 0 || strcmp(a, "-D") == 0 || strcmp(a, "-U") == 0 ||
                               strcmp(a, "-isystem") == 0 || strcmp(a, "-include") == 0;
            if (strcmp(a, "-o") == 0 && i + 1 < argc) {
                out_p = argv[++i];
            } else if (strcmp(a, "--no-cpp") == 0) {
                opts.use_preprocessor = false;
            } else if (takes_value && i + 1 < argc) {
                cpp_args[opts.cpp_arg_count++] = a;
                cpp_args[opts.cpp_arg_count++] = argv[++i];
            } else if (strncmp(a, "-I", 2) == 0 || strncmp(a, "-D", 2) == 0 || strncmp(a, "-U", 2) == 0) {
                cpp_args[opts.cpp_arg_count++] = a;
            } else {
                fprintf(stderr, "bindgen error: unknown option '%s'\n", a);
                free(cpp_args);
                return 1;
            }
        }
        int rc = lat_cmd_bindgen(argv[2], out_p, &opts);
        free(cpp_args);
        return rc;
    }
    const FileCommand *fc = find_file_command(cmd);
    if (!fc) {
        fprintf(stderr, "error: unknown command '%s'\n", cmd);
        print_usage();
        return 1;
    }
    if (positional_missing(argc, argv, 2)) {
        fprintf(stderr, "error: '%s' needs a <file.lat> argument\n", cmd);
        print_usage();
        return 1;
    }
    if (fc->second_arg && positional_missing(argc, argv, 3)) {
        fprintf(stderr, "error: '%s' needs a <%s> argument after the file\n", cmd, fc->second_arg);
        print_usage();
        return 1;
    }
    const char *file = argv[2];
    bool as_json = false;
    LatCompileOpts copts;
    memset(&copts, 0, sizeof(copts));
    int64_t count = 1000000;
    int iters = 20;
    const char *bin_out = NULL;
    const char *obj_out = NULL;
    const char *sym_name = NULL;

    for (int i = 3; i < argc; i++) {
        if (option_takes_value(argv[i]) && i + 1 >= argc) {
            fprintf(stderr, "error: option %s needs a value\n", argv[i]);
            return 1;
        }
        if (strcmp(argv[i], "--json") == 0) as_json = true;
        else if (strcmp(argv[i], "--freestanding") == 0) copts.freestanding = true;
        else if (strcmp(argv[i], "--target=win64") == 0) copts.win64 = true;
        else if (strcmp(argv[i], "--target=macos-x64") == 0 || strcmp(argv[i], "--target=macos") == 0) copts.macos_x64 = true;
        else if (strcmp(argv[i], "--sanitize") == 0) copts.sanitize = true;
        else if (strcmp(argv[i], "--direct-elf") == 0) copts.direct_elf = true;
        else if (strcmp(argv[i], "--mcmodel=kernel") == 0) { copts.mcmodel_kernel = true; copts.freestanding = true; }
        else if (strcmp(argv[i], "--no-red-zone") == 0) copts.no_red_zone = true;
        else if (strcmp(argv[i], "--no-sse") == 0) copts.no_sse = true;
        else if (strcmp(argv[i], "--return-thunk") == 0) copts.return_thunk = true;
        else if (strcmp(argv[i], "--safe-default") == 0) copts.safe_default = true;
        else if (strncmp(argv[i], "-l", 2) == 0 || strncmp(argv[i], "-L", 2) == 0 ||
                 strncmp(argv[i], "-Wl,", 4) == 0) {
            size_t cur_len = strlen(copts.ldflags);
            snprintf(copts.ldflags + cur_len, sizeof(copts.ldflags) - cur_len, " %s", argv[i]);
        } else if (strcmp(argv[i], "--ldflags") == 0) {
            size_t cur_len = strlen(copts.ldflags);
            snprintf(copts.ldflags + cur_len, sizeof(copts.ldflags) - cur_len, " %s", argv[++i]);
        } else if (strcmp(argv[i], "--count") == 0) {
            /* bench divides by count and iters and allocates count elements per field */
            if (!parse_int_option("--count", argv[++i], 1, INT64_MAX, &count)) return 1;
        } else if (strcmp(argv[i], "--iters") == 0) {
            int64_t v;
            if (!parse_int_option("--iters", argv[++i], 1, INT32_MAX, &v)) return 1;
            iters = (int)v;
        }
        else if (strcmp(argv[i], "--bin") == 0) bin_out = argv[++i];
        else if (strcmp(argv[i], "-o") == 0) obj_out = argv[++i];
        else if (strcmp(argv[i], "--symbol") == 0) sym_name = argv[++i];
    }

    if (strcmp(cmd, "build-sys") == 0) {
        if (!obj_out) { print_usage(); return 1; }
        return lat_compile_sys_file(file, obj_out) ? 0 : 1;
    }
    if (strcmp(cmd, "compile") == 0) {
        if (!obj_out) { print_usage(); return 1; }
        size_t olen = strlen(obj_out);
        bool is_obj = (olen >= 2 && obj_out[olen - 2] == '.' && obj_out[olen - 1] == 'o') ||
                      (olen >= 4 && strcmp(obj_out + olen - 4, ".obj") == 0);
        copts.link_exe = !is_obj && !copts.freestanding && !copts.win64 && !copts.direct_elf;
        return lat_compile_unified_opts(file, obj_out, &copts) ? 0 : 1;
    }

    LatModule *mod = (LatModule *)calloc(1, sizeof(LatModule));
    if (!mod) return 1;

    if (!lat_parse_file(file, mod) || !lat_verify_and_hash(mod)) {
        print_diags(mod, as_json);
        free(mod);
        return 1;
    }

    int rc = 0;
    if (strcmp(cmd, "check") == 0) {
        rc = cmd_check(mod, as_json);
    } else if (strcmp(cmd, "query") == 0) {
        rc = cmd_query(mod, as_json);
    } else if (strcmp(cmd, "emit-ir") == 0) {
        rc = cmd_emit_ir(mod, argv[3]);
    } else if (strcmp(cmd, "emit-asm") == 0) {
        rc = cmd_emit_asm(mod, argv[3], bin_out);
    } else if (strcmp(cmd, "build") == 0) {
        if (!obj_out) { print_usage(); rc = 1; }
        else rc = cmd_build(mod, argv[3], obj_out, sym_name);
    } else if (strcmp(cmd, "diff-test") == 0) {
        rc = cmd_diff_test(mod, argv[3], as_json);
    } else {  /* bench, the last command in FILE_COMMANDS */
        rc = cmd_bench(mod, argv[3], count, iters, as_json);
    }

    free(mod);
    return rc;
}
