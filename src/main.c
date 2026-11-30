#define _POSIX_C_SOURCE 200809L
#include "lattice.h"
#include "lattice_sys.h"
#include "ssa_opt.h"
#include "file_io.h"

#include <errno.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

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
        "  lattice compile <file.lat> -o <out_exe_or_o> [--freestanding] [--target=win64|macos] [--sanitize] [--direct-elf]\n"
        "                  [--safe-default] [--mcmodel=kernel] [--no-red-zone] [--no-sse] [--return-thunk]\n"
        "                  [-lNAME] [-LDIR] [-Wl,...] [--ldflags \"...\"]\n"
        "  lattice fuzz-ssa [--iters N] [--seed S]\n"
        "  lattice bindgen <header.h> [-o <out.lat>] [-I dir] [-D name[=val]] [--no-cpp] [--target=linux|win64|macos]\n"
        "  lattice diff-test <file.lat> <kernel_name> [--json]\n"
        "  lattice bench <file.lat> <kernel_name> [--count N] [--iters K] [--json]\n"
        "  lattice tune <file.lat> <kernel_name> [--count N] [--iters K] [--json]\n");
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
        } else if (in->op == LAT_OP_DISCARD) {
            printf("  discard      if %%%d\n", in->arg0);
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
                case LAT_OP_LOAD_UBO: case LAT_OP_LOAD_PUSH_CONST: {
                    const LatTable *tbl = &mod->tables[k->params[in->arg0].table_idx];
                    printf(" %s.%s\n", k->params[in->arg0].name, tbl->fields[in->arg1].name);
                    break;
                }
                case LAT_OP_ADD: case LAT_OP_SUB: case LAT_OP_MUL:
                case LAT_OP_DIV: case LAT_OP_MIN: case LAT_OP_MAX: case LAT_OP_POW:
                case LAT_OP_CMP: case LAT_OP_MASK_AND: case LAT_OP_MASK_OR:
                    printf(" %%%d, %%%d\n", in->arg0, in->arg1);
                    break;
                case LAT_OP_NEG: case LAT_OP_ABS: case LAT_OP_SQRT:
                case LAT_OP_SIN: case LAT_OP_COS: case LAT_OP_FLOOR: case LAT_OP_FRACT: case LAT_OP_EXP:
                    printf(" %%%d\n", in->arg0);
                    break;
                case LAT_OP_FMA:
                    printf(" %%%d, %%%d, %%%d\n", in->arg0, in->arg1, in->arg2);
                    break;
                case LAT_OP_ROUND_SAT:
                    printf(" %%%d (as %s)\n", in->arg0, field_type_name((LatScalarType)in->arg1));
                    break;
                case LAT_OP_SAMPLE2D_CH:
                    printf(" %s(%%%d, %%%d).%c\n", k->params[in->off_x].name, in->arg0, in->arg1,
                           "rgba"[in->arg2 & 3]);
                    break;
                case LAT_OP_SAMPLE2D_SHAD:
                    printf(" %s(%%%d, %%%d) cmp %%%d\n", k->params[in->off_x].name, in->arg0, in->arg1, in->arg2);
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
    bool is_arm64 = (pl->target == LAT_TARGET_CPU_ARM64 || pl->target == LAT_TARGET_MACOS_ARM64);
    bool is_x64 = (pl->target == LAT_TARGET_CPU_X64 || pl->target == LAT_TARGET_MACOS_X64);
    if (!is_arm64 && !is_x64) {
        fprintf(stderr, "error: emit-asm only supports CPU targets (plan '%s' targets a non-CPU backend)\n",
                pl->name);
        return 1;
    }
    LatLowered low;
    if (!lat_lower_plan(mod, pl->kernel_idx, pidx, &low)) return 1;

    LatCompiled comp;
    bool ok_c = is_arm64 ? lat_compile_arm64(&low, &comp) : lat_compile_x64(&low, &comp);
    if (!ok_c) {
        fprintf(stderr, "error: native codegen failed\n");
        return 1;
    }

    const char *arch_name = is_arm64 ? "AArch64" : "x86-64";
    if (bin_out) {
        if (!lat_write_output_file(bin_out, comp.code, comp.code_size)) {
            lat_free_compiled(&comp);
            return 1;
        }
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
    int sym_len = symbol_override ? snprintf(sym, sizeof(sym), "%s", symbol_override)
                                  : snprintf(sym, sizeof(sym), "lat_%s_%s", k->name, pl->name);
    /* The object writers keep names in LatElfFunc.name; a cut-off symbol would only show up
     * as an undefined reference when the user links */
    const int max_sym_len = (int)sizeof(((LatElfFunc *)0)->name) - 1;
    if (sym_len < 1 || sym_len > max_sym_len) {
        fprintf(stderr, "error: symbol name must be 1 to %d characters, got %d%s\n", max_sym_len, sym_len,
                symbol_override ? "" : " (pass a shorter one with --symbol)");
        lat_free_compiled(&comp);
        return 1;
    }

    bool ok = is_macho ? lat_write_macho64_object(out_path, sym, &comp, is_arm64)
            : is_arm64 ? lat_write_elf64_object_arm64(out_path, sym, comp.code, comp.code_size)
                       : lat_write_elf64_object(out_path, sym, &comp);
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

typedef struct {
    char name[LAT_MAX_NAME];
    LatLayout layout;
    LatVecMode vec_mode;
    bool fma;
    int unroll;
    int parallel;
    LatBenchResult res;
} TuneCand;

static int cmp_tune_cand(const void *a, const void *b) {
    const TuneCand *ca = (const TuneCand *)a;
    const TuneCand *cb = (const TuneCand *)b;
    if (ca->res.best_ms < cb->res.best_ms) return -1;
    if (ca->res.best_ms > cb->res.best_ms) return 1;
    return 0;
}

static int cmd_tune(LatModule *mod, const char *kernel_name,
                    int64_t count, int iters, bool as_json) {
    int kidx = lat_find_kernel(mod, kernel_name);
    if (kidx < 0) {
        fprintf(stderr, "error: unknown kernel '%s'\n", kernel_name);
        return 1;
    }
    const LatKernel *k = &mod->kernels[kidx];
    if (k->is_2d) {
        fprintf(stderr, "error: tune currently supports 1D stream kernels (not 2D stencil '%s')\n", kernel_name);
        return 1;
    }

    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    if (ncpu < 1) ncpu = 1;
    if (ncpu > 16) ncpu = 16;

    /* Reserve a scratch plan slot (overwrite last if full) */
    int pslot = (mod->plan_count < LAT_MAX_PLANS) ? mod->plan_count++ : (LAT_MAX_PLANS - 1);

    TuneCand cands[64];
    int ncand = 0;

    /* Structured schedule grid (no heuristics — empirical measurement across all valid points) */
    typedef struct { LatLayout lay; LatVecMode vec; bool fma; int unroll; int par; } TuneGrid;
    TuneGrid grid[64];
    int ngrid = 0;
    grid[ngrid++] = (TuneGrid){ LAT_LAYOUT_AOS, LAT_VEC_SCALAR, false, 1, 1 };
    grid[ngrid++] = (TuneGrid){ LAT_LAYOUT_SOA, LAT_VEC_SCALAR, false, 1, 1 };
    const int unrolls[] = { 1, 2, 4 };
    const int pars[] = { 1, 2, 4, 8, 16 };
    for (int f = 0; f < 2; f++) {
        for (int u = 0; u < 3; u++) {
            for (int pi = 0; pi < 5; pi++) {
                int par = pars[pi];
                if (par > ncpu) continue;
                if (par > 1 && k->reduce_param_count > 0) continue;
                /* Keep grid fast: for unroll=4 only test fma=on unless par==1 */
                if (unrolls[u] == 4 && f == 0 && par > 1) continue;
                if (ngrid < 64) {
                    grid[ngrid++] = (TuneGrid){ LAT_LAYOUT_SOA, LAT_VEC_AVX2, f != 0, unrolls[u], par };
                }
            }
        }
    }

    struct timespec ts0, ts1;
    clock_gettime(CLOCK_MONOTONIC, &ts0);
    double total_compile_us = 0.0;

    for (int g = 0; g < ngrid; g++) {
        LatPlan *pl = &mod->plans[pslot];
        memset(pl, 0, sizeof(*pl));
        pl->kernel_idx = kidx;
        pl->target = LAT_TARGET_CPU_X64;
        pl->vec_mode = grid[g].vec;
        pl->fma = grid[g].fma;
        pl->unroll = grid[g].unroll;
        pl->parallel = grid[g].par;
        for (int p = 0; p < k->param_count; p++) {
            if (k->params[p].kind == LAT_PARAM_TABLE) pl->layouts[p] = grid[g].lay;
        }
        snprintf(pl->name, sizeof(pl->name), "%s_%s%s_u%d_t%d",
                 grid[g].vec == LAT_VEC_AVX2 ? "avx2" : "scal",
                 grid[g].lay == LAT_LAYOUT_SOA ? "soa" : "aos",
                 grid[g].fma ? "_fma" : "",
                 grid[g].unroll, grid[g].par);
        if (host_run_skip_reason(mod, pl, false)) continue;

        LatBenchResult res;
        if (!lat_run_bench(mod, kidx, pslot, count, iters, &res)) continue;
        total_compile_us += res.compile_us;

        TuneCand *tc = &cands[ncand++];
        snprintf(tc->name, sizeof(tc->name), "%s", pl->name);
        tc->layout = grid[g].lay;
        tc->vec_mode = grid[g].vec;
        tc->fma = grid[g].fma;
        tc->unroll = grid[g].unroll;
        tc->parallel = grid[g].par;
        tc->res = res;
    }

    clock_gettime(CLOCK_MONOTONIC, &ts1);
    double wall_ms = (double)(ts1.tv_sec - ts0.tv_sec) * 1e3 + (double)(ts1.tv_nsec - ts0.tv_nsec) * 1e-6;

    if (ncand == 0) {
        fprintf(stderr, "error: no runnable schedules for kernel '%s'\n", kernel_name);
        return 1;
    }

    double base_ms = cands[0].res.best_ms;
    qsort(cands, (size_t)ncand, sizeof(TuneCand), cmp_tune_cand);
    const TuneCand *best = &cands[0];

    if (as_json) {
        printf("{\"kernel\":\"%s\",\"count\":%" PRId64 ",\"iters\":%d,\"tested\":%d,"
               "\"total_compile_ms\":%.3f,\"wall_ms\":%.2f,\"best\":{\"plan\":\"%s\","
               "\"layout\":\"%s\",\"vectorize\":\"%s\",\"fma\":%s,\"unroll\":%d,\"parallel\":%d,"
               "\"best_ms\":%.4f,\"gb_per_sec\":%.2f,\"gflops\":%.2f,\"speedup\":%.2f}}\n",
               kernel_name, count, iters, ncand, total_compile_us / 1000.0, wall_ms,
               best->name, best->layout == LAT_LAYOUT_SOA ? "soa" : "aos",
               best->vec_mode == LAT_VEC_AVX2 ? "avx2" : "scalar",
               best->fma ? "true" : "false", best->unroll, best->parallel,
               best->res.best_ms, best->res.gb_per_sec, best->res.gflops,
               best->res.best_ms > 0.0 ? base_ms / best->res.best_ms : 1.0);
        return 0;
    }

    printf("=== Autotune: %s (N=%" PRId64 ", iters=%d, %d schedules in %.1f ms, total JIT=%.2f ms) ===\n",
           kernel_name, count, iters, ncand, wall_ms, total_compile_us / 1000.0);
    printf("  %-22s  %3s  %9s  %8s  %8s  %8s  %7s\n",
           "Schedule", "Thr", "Compile", "Best(ms)", "GB/s", "GFLOP/s", "vs Base");
    int show = (ncand < 10) ? ncand : 10;
    for (int i = 0; i < show; i++) {
        double sp = (cands[i].res.best_ms > 0.0) ? (base_ms / cands[i].res.best_ms) : 1.0;
        printf("  %-22s  %3d  %6.1f us  %8.3f  %8.2f  %8.2f  %6.2fx%s\n",
               cands[i].name, cands[i].parallel, cands[i].res.compile_us,
               cands[i].res.best_ms, cands[i].res.gb_per_sec, cands[i].res.gflops,
               sp, (i == 0) ? "  <-- BEST" : "");
    }

    printf("\nOptimal plan (.lat):\n  plan tuned_%s for %s {\n", kernel_name, kernel_name);
    for (int p = 0; p < k->param_count; p++) {
        if (k->params[p].kind == LAT_PARAM_TABLE) {
            printf("    layout %s = %s\n", k->params[p].name, best->layout == LAT_LAYOUT_SOA ? "soa" : "aos");
        }
    }
    printf("    vectorize = %s\n    fma = %s\n",
           best->vec_mode == LAT_VEC_AVX2 ? "avx2" : "scalar", best->fma ? "on" : "off");
    if (best->unroll > 1) printf("    unroll = %d\n", best->unroll);
    if (best->parallel > 1) printf("    parallel = %d\n", best->parallel);
    printf("  }\n");

    printf("\nOptimal plan (.lats):\n  (plan tuned_%s %s", kernel_name, kernel_name);
    for (int p = 0; p < k->param_count; p++) {
        if (k->params[p].kind == LAT_PARAM_TABLE) {
            printf(" (layout %s %s)", k->params[p].name, best->layout == LAT_LAYOUT_SOA ? "soa" : "aos");
        }
    }
    printf(" (vectorize %s) (fma %s)",
           best->vec_mode == LAT_VEC_AVX2 ? "avx2" : "scalar", best->fma ? "on" : "off");
    if (best->unroll > 1) printf(" (unroll %d)", best->unroll);
    if (best->parallel > 1) printf(" (parallel %d)", best->parallel);
    printf(")\n");
    return 0;
}

/* The commands that take <file> as their first argument, what their second argument names
 * (NULL when there is none) and the space-separated options each accepts. */
typedef struct {
    const char *name;
    const char *second_arg;
    const char *options;
} FileCommand;

static const FileCommand FILE_COMMANDS[] = {
    { "check", NULL, "--json" },
    { "query", NULL, "--json" },
    { "emit-ir", "plan_name", "" },
    { "emit-asm", "plan_name", "--bin" },
    { "build", "plan_name", "-o --symbol" },
    { "build-sys", NULL, "-o" },
    { "compile", NULL, "-o --freestanding --target=win64 --target=macos --target=macos-x64 --sanitize "
                       "--direct-elf --mcmodel=kernel --no-red-zone --no-sse --return-thunk --safe-default "
                       "--ldflags" },
    { "diff-test", "kernel_name", "--json" },
    { "bench", "kernel_name", "--count --iters --json" },
    { "tune", "kernel_name", "--count --iters --json" },
};

/* A missing positional argument shows up as absent or as the next option ("-o", "--json") */
static bool positional_missing(int argc, char **argv, int i) {
    return i >= argc || argv[i][0] == '-';
}

static const FileCommand *find_file_command(const char *name) {
    for (size_t i = 0; i < sizeof(FILE_COMMANDS) / sizeof(FILE_COMMANDS[0]); i++) {
        if (strcmp(FILE_COMMANDS[i].name, name) == 0) return &FILE_COMMANDS[i];
    }
    return NULL;
}

/* -lNAME, -LDIR and -Wl,... carry their value attached and go to the linker verbatim */
static bool is_linker_flag(const char *arg) {
    return (strncmp(arg, "-l", 2) == 0 && arg[2]) || (strncmp(arg, "-L", 2) == 0 && arg[2]) ||
           strncmp(arg, "-Wl,", 4) == 0;
}

/* Is arg, or its part before '=', one of the options listed for the command? Listed flags
 * that contain '=' themselves (`--target=win64`) only match in full. */
static bool command_accepts(const FileCommand *fc, const char *arg) {
    size_t full_len = strlen(arg), name_len = strcspn(arg, "=");
    for (const char *p = fc->options; *p; ) {
        size_t len = strcspn(p, " ");
        if (len == full_len && strncmp(p, arg, len) == 0) return true;
        if (name_len < full_len && len == name_len && strncmp(p, arg, len) == 0) return true;
        p += len;
        while (*p == ' ') p++;
    }
    return strcmp(fc->name, "compile") == 0 && is_linker_flag(arg);
}

/* Matches `name value` (advancing *i past the value) or `name=value`. *value is NULL when
 * the value is missing, which includes a following option where a file or name belongs. */
static bool match_value_option(const char *name, int argc, char **argv, int *i, const char **value) {
    const char *arg = argv[*i];
    size_t len = strlen(name);
    if (strncmp(arg, name, len) != 0 || (arg[len] != '\0' && arg[len] != '=')) return false;
    if (arg[len] == '=') {
        *value = arg[len + 1] ? arg + len + 1 : NULL;
        return true;
    }
    /* Linker flags and (out-of-range) counts legitimately start with '-' */
    bool may_start_with_dash = strcmp(name, "--ldflags") == 0 || strcmp(name, "--count") == 0 ||
                               strcmp(name, "--iters") == 0;
    *value = NULL;
    if (*i + 1 < argc && (may_start_with_dash || argv[*i + 1][0] != '-')) *value = argv[++*i];
    return true;
}

static void append_ldflag(char *ldflags, const char *flag) {
    strcat(ldflags, " ");
    strcat(ldflags, flag);
}

/* Refuse to let an output path destroy the file being compiled */
static bool output_overwrites_input(const char *input, const char *output) {
    if (!output || !lat_same_file(input, output)) return false;
    fprintf(stderr, "error: output '%s' would overwrite the input file\n", output);
    return true;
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

static int run_command(int argc, char **argv) {
    if (argc < 2) {
        print_usage();
        return 1;
    }

    const char *cmd = argv[1];
    if (strcmp(cmd, "spirv-dis") == 0) {
        if (argc != 3) { print_usage(); return 1; }
        return lat_spirv_disassemble_and_validate(argv[2]);
    }
    if (strcmp(cmd, "fuzz-ssa") == 0) {
        int n = 10000;
        uint64_t seed = 0x5EEDCAFE12345678ULL;
        for (int i = 2; i < argc; i++) {
            const char *value = NULL;
            if (match_value_option("--iters", argc, argv, &i, &value) && value) {
                int64_t v;
                if (!parse_int_option("--iters", value, 1, INT32_MAX, &v)) return 1;
                n = (int)v;
                continue;
            }
            if (match_value_option("--seed", argc, argv, &i, &value) && value) {
                if (value[0] != '\0') {
                    errno = 0;
                    char *end = NULL;
                    seed = (uint64_t)strtoull(value, &end, 0);
                    if (errno != ERANGE && *end == '\0') continue;
                }
            }
            fprintf(stderr, "error: bad fuzz-ssa argument '%s'\n", argv[i]);
            return 1;
        }
        return ssa_run_fuzzer(n, seed);
    }
    if (strcmp(cmd, "bindgen") == 0) {
        if (argc < 3) { print_usage(); return 1; }
        const char *out_p = NULL;
        /* Preprocessor flags are passed through verbatim; at most every argument is one */
        const char **cpp_args = (const char **)calloc((size_t)argc, sizeof(char *));
        if (!cpp_args) { fprintf(stderr, "bindgen error: out of memory\n"); return 1; }
        BgOptions opts = { .use_preprocessor = true, .target = BG_TARGET_LINUX, .cpp_args = cpp_args };
        for (int i = 3; i < argc; i++) {
            const char *a = argv[i];
            bool takes_value = strcmp(a, "-I") == 0 || strcmp(a, "-D") == 0 || strcmp(a, "-U") == 0 ||
                               strcmp(a, "-isystem") == 0 || strcmp(a, "-include") == 0 ||
                               strcmp(a, "-isysroot") == 0;
            if (strcmp(a, "-o") == 0) {
                if (i + 1 >= argc) {
                    fprintf(stderr, "bindgen error: option '%s' requires a value\n", a);
                    free(cpp_args);
                    return 1;
                }
                out_p = argv[++i];
            } else if (strcmp(a, "--no-cpp") == 0) {
                opts.use_preprocessor = false;
            } else if (strcmp(a, "--target=win64") == 0) {
                opts.target = BG_TARGET_WIN64;
            } else if (strcmp(a, "--target=macos") == 0) {
                opts.target = BG_TARGET_MACOS;
            } else if (strcmp(a, "--target=linux") == 0) {
                opts.target = BG_TARGET_LINUX;
            } else if (takes_value) {
                if (i + 1 >= argc) {
                    fprintf(stderr, "bindgen error: option '%s' requires a value\n", a);
                    free(cpp_args);
                    return 1;
                }
                cpp_args[opts.cpp_arg_count++] = a;
                cpp_args[opts.cpp_arg_count++] = argv[++i];
            } else if ((strncmp(a, "-I", 2) == 0 || strncmp(a, "-D", 2) == 0 || strncmp(a, "-U", 2) == 0) &&
                       a[2] != '\0') {
                cpp_args[opts.cpp_arg_count++] = a;
            } else {
                fprintf(stderr, "bindgen error: unknown option '%s'\n", a);
                free(cpp_args);
                return 1;
            }
        }
        int rc = output_overwrites_input(argv[2], out_p) ? 1 : lat_cmd_bindgen(argv[2], out_p, &opts);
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

    /* Large enough for every argument plus a separator, so linker flags are never cut off */
    size_t ldflags_cap = 1;
    for (int i = 3; i < argc; i++) ldflags_cap += strlen(argv[i]) + 1;
    char *ldflags = (char *)calloc(1, ldflags_cap);
    if (!ldflags) return 1;
    copts.ldflags = ldflags;

    /* Anything not understood is an error: a mistyped `--sanitize` must not silently build
     * an unsanitized binary */
    for (int i = fc->second_arg ? 4 : 3; i < argc; i++) {
        const char *arg = argv[i];
        const char *value = "";
        if (!command_accepts(fc, arg)) {
            fprintf(stderr, "error: unknown argument '%s' for '%s'\n", arg, cmd);
            free(ldflags);
            return 1;
        }
        if (strcmp(arg, "--json") == 0) as_json = true;
        else if (strcmp(arg, "--freestanding") == 0) copts.freestanding = true;
        else if (strcmp(arg, "--target=win64") == 0) copts.win64 = true;
        else if (strcmp(arg, "--target=macos-x64") == 0 || strcmp(arg, "--target=macos") == 0) copts.macos_x64 = true;
        else if (strcmp(arg, "--sanitize") == 0) copts.sanitize = true;
        else if (strcmp(arg, "--direct-elf") == 0) copts.direct_elf = true;
        else if (strcmp(arg, "--mcmodel=kernel") == 0) { copts.mcmodel_kernel = true; copts.freestanding = true; }
        else if (strcmp(arg, "--no-red-zone") == 0) copts.no_red_zone = true;
        else if (strcmp(arg, "--no-sse") == 0) copts.no_sse = true;
        else if (strcmp(arg, "--return-thunk") == 0) copts.return_thunk = true;
        else if (strcmp(arg, "--safe-default") == 0) copts.safe_default = true;
        else if (match_value_option("--ldflags", argc, argv, &i, &value)) {
            if (value) append_ldflag(ldflags, value);
        } else if (match_value_option("--count", argc, argv, &i, &value)) {
            /* bench divides by count and iters and allocates count elements per field */
            if (value && !parse_int_option("--count", value, 1, INT64_MAX, &count)) { free(ldflags); return 1; }
        } else if (match_value_option("--iters", argc, argv, &i, &value)) {
            int64_t v = iters;
            if (value && !parse_int_option("--iters", value, 1, INT32_MAX, &v)) { free(ldflags); return 1; }
            iters = (int)v;
        }
        else if (match_value_option("--bin", argc, argv, &i, &value)) bin_out = value;
        else if (match_value_option("-o", argc, argv, &i, &value)) obj_out = value;
        else if (match_value_option("--symbol", argc, argv, &i, &value)) sym_name = value;
        else if (is_linker_flag(arg)) append_ldflag(ldflags, arg);
        else {  /* `=value` on a flag that takes none */
            fprintf(stderr, "error: unknown argument '%s' for '%s'\n", arg, cmd);
            free(ldflags);
            return 1;
        }

        if (!value) {
            fprintf(stderr, "error: option %s needs a value\n", arg);
            free(ldflags);
            return 1;
        }
    }
    if (output_overwrites_input(file, obj_out) || output_overwrites_input(file, bin_out)) {
        free(ldflags);
        return 1;
    }
    if (copts.win64 + copts.macos_x64 + copts.direct_elf > 1) {
        fprintf(stderr, "error: --target=win64, --target=macos and --direct-elf exclude each other\n");
        free(ldflags);
        return 1;
    }

    if (strcmp(cmd, "build-sys") == 0) {
        free(ldflags);
        if (!obj_out) { print_usage(); return 1; }
        return lat_compile_sys_file(file, obj_out) ? 0 : 1;
    }
    if (strcmp(cmd, "compile") == 0) {
        if (!obj_out) { print_usage(); free(ldflags); return 1; }
        size_t olen = strlen(obj_out);
        bool is_obj = (olen >= 2 && obj_out[olen - 2] == '.' && obj_out[olen - 1] == 'o') ||
                      (olen >= 4 && strcmp(obj_out + olen - 4, ".obj") == 0);
        /* Win64 and macOS builds are always objects: a name like `prog` would hide that */
        if ((copts.win64 || copts.macos_x64) && !is_obj) {
            fprintf(stderr, "error: --target=%s writes an object file; name the output *.o or *.obj\n",
                    copts.win64 ? "win64" : "macos");
            free(ldflags);
            return 1;
        }
        copts.link_exe = !is_obj && !copts.freestanding && !copts.win64 && !copts.direct_elf;
        bool links_with_gcc = copts.link_exe && !copts.macos_x64;
        bool has_ldflags = ldflags[strspn(ldflags, " \t\n")] != '\0';
        if (has_ldflags && !links_with_gcc) {
            fprintf(stderr, "error: -l, -L, -Wl, and --ldflags only apply to hosted Linux executables, "
                    "not to object files, --freestanding, --direct-elf or --target builds\n");
            free(ldflags);
            return 1;
        }
        bool built = lat_compile_unified_opts(file, obj_out, &copts);
        free(ldflags);
        return built ? 0 : 1;
    }
    free(ldflags); /* only compile links */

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
    } else if (strcmp(cmd, "tune") == 0) {
        rc = cmd_tune(mod, argv[3], count, iters, as_json);
    } else {  /* bench */
        rc = cmd_bench(mod, argv[3], count, iters, as_json);
    }

    free(mod);
    return rc;
}

int main(int argc, char **argv) {
    int rc = run_command(argc, argv);
    /* Reports and bindings written to stdout count as output too: `> /dev/full` must fail */
    if (fflush(stdout) != 0 || ferror(stdout)) {
        fprintf(stderr, "error: cannot write to standard output\n");
        return 1;
    }
    return rc;
}
