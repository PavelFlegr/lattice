#include "lattice.h"

#include <float.h>
#include <math.h>
#include <string.h>

/* 64-bit FNV-1a content hash for semantic graph nodes */
static uint64_t fnv_init(void) { return 14695981039346656037ULL; }

static uint64_t fnv_bytes(uint64_t h, const void *data, size_t len) {
    const uint8_t *b = (const uint8_t *)data;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint64_t)b[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static uint64_t fnv_u32(uint64_t h, uint32_t v) { return fnv_bytes(h, &v, sizeof(v)); }
static uint64_t fnv_str(uint64_t h, const char *s) { return fnv_bytes(h, s, strlen(s) + 1); }

int lat_find_table(const LatModule *mod, const char *name) {
    for (int i = 0; i < mod->table_count; i++) {
        if (strcmp(mod->tables[i].name, name) == 0) return i;
    }
    return -1;
}

int lat_find_kernel(const LatModule *mod, const char *name) {
    for (int i = 0; i < mod->kernel_count; i++) {
        if (strcmp(mod->kernels[i].name, name) == 0) return i;
    }
    return -1;
}

int lat_find_plan(const LatModule *mod, const char *name) {
    for (int i = 0; i < mod->plan_count; i++) {
        if (strcmp(mod->plans[i].name, name) == 0) return i;
    }
    return -1;
}

const char *lat_op_name(LatOp op) {
    switch (op) {
        case LAT_OP_CONST_F32:   return "const.f32";
        case LAT_OP_LOAD_SCALAR: return "load.scalar";
        case LAT_OP_LOAD_FIELD:  return "load.field";
        case LAT_OP_STORE_FIELD: return "store.field";
        case LAT_OP_EMIT_REDUCE: return "emit.reduce";
        case LAT_OP_ADD:         return "add.f32";
        case LAT_OP_SUB:         return "sub.f32";
        case LAT_OP_MUL:         return "mul.f32";
        case LAT_OP_DIV:         return "div.f32";
        case LAT_OP_MIN:         return "min.f32";
        case LAT_OP_MAX:         return "max.f32";
        case LAT_OP_NEG:         return "neg.f32";
        case LAT_OP_ABS:         return "abs.f32";
        case LAT_OP_SQRT:        return "sqrt.f32";
        case LAT_OP_FMA:         return "fma.f32";
        case LAT_OP_CMP:         return "cmp.f32";
        case LAT_OP_MASK_AND:    return "mask.and";
        case LAT_OP_MASK_OR:     return "mask.or";
        case LAT_OP_ROUND_SAT:   return "round_sat.f32";
        case LAT_OP_LOAD_UBO:    return "load.ubo";
        case LAT_OP_LOAD_PUSH_CONST: return "load.push_constant";
        case LAT_OP_SAMPLE2D_CH: return "sample2d.ch";
        case LAT_OP_SAMPLE2D_SHAD: return "sample2d.shadow";
        case LAT_OP_DISCARD:     return "discard";
        case LAT_OP_SIN:         return "sin.f32";
        case LAT_OP_COS:         return "cos.f32";
        case LAT_OP_FLOOR:       return "floor.f32";
        case LAT_OP_FRACT:       return "fract.f32";
        case LAT_OP_EXP:         return "exp.f32";
        case LAT_OP_POW:         return "pow.f32";
        case LAT_OP_SAMPLE2D_LOD_CH: return "sample2d.lod.ch";
        case LAT_OP_DPDX:        return "dpdx.f32";
        case LAT_OP_DPDY:        return "dpdy.f32";
        case LAT_OP_LOAD_SSBO:   return "load.ssbo";
    }
    return "unknown";
}

const char *lat_reduce_name(LatReduceOp op) {
    switch (op) {
        case LAT_RED_SUM: return "sum";
        case LAT_RED_MIN: return "min";
        case LAT_RED_MAX: return "max";
    }
    return "unknown";
}

static uint32_t block_member_bytes(LatScalarType t) {
    if (t == LAT_TYPE_U8) return 1;
    if (t == LAT_TYPE_U16 || t == LAT_TYPE_I16) return 2;
    return 4;
}

static uint32_t align_up(uint32_t v, uint32_t align) { return (v + align - 1) / align * align; }

uint32_t lat_block_field_offsets(const LatTable *tbl, uint32_t start, uint32_t *offsets) {
    uint32_t end = start;
    for (int f = 0; f < tbl->field_count; f++) {
        uint32_t size = block_member_bytes(tbl->fields[f].type);
        end = align_up(end, size);
        if (offsets) offsets[f] = end;
        end += size;
    }
    return end;
}

uint32_t lat_push_constant_layout(const LatModule *mod, const LatKernel *k, bool with_count,
                                  uint32_t field_offsets[LAT_MAX_PARAMS][LAT_MAX_FIELDS]) {
    uint32_t end = (with_count ? 4u : 0u) + 4u * (uint32_t)k->scalar_param_count;
    for (int p = 0; p < k->param_count; p++) {
        if (k->params[p].kind != LAT_PARAM_PUSH_CONST) continue;
        end = lat_block_field_offsets(&mod->tables[k->params[p].table_idx], align_up(end, 4),
                                      field_offsets ? field_offsets[p] : NULL);
    }
    return end;
}

static bool op_is_spirv_only(LatOp op) {
    switch (op) {
        case LAT_OP_LOAD_UBO: case LAT_OP_LOAD_PUSH_CONST:
        case LAT_OP_SAMPLE2D_CH: case LAT_OP_SAMPLE2D_SHAD: case LAT_OP_DISCARD:
        case LAT_OP_SIN: case LAT_OP_COS: case LAT_OP_FLOOR: case LAT_OP_FRACT:
        case LAT_OP_EXP: case LAT_OP_POW:
            return true;
        default:
            return false;
    }
}

int lat_find_spirv_only_inst(const LatLowered *low) {
    for (int i = 0; i < low->inst_count; i++) {
        if (!low->insts[i].dead && op_is_spirv_only(low->insts[i].op)) return i;
    }
    return -1;
}

static bool target_is_cpu(LatTarget t) {
    return t == LAT_TARGET_CPU_X64 || t == LAT_TARGET_CPU_ARM64 ||
           t == LAT_TARGET_MACOS_ARM64 || t == LAT_TARGET_MACOS_X64;
}

static bool target_is_spirv(LatTarget t) {
    return t == LAT_TARGET_SPIRV_COMP || t == LAT_TARGET_SPIRV_VERT ||
           t == LAT_TARGET_SPIRV_FRAG;
}

/* GLSL output declares its count and scalars as a `layout(push_constant)` block */
static bool target_uses_glsl_push_constants(LatTarget t) {
    return t == LAT_TARGET_GLSL_COMP || t == LAT_TARGET_GLSL_VERT || t == LAT_TARGET_GLSL_FRAG;
}

/* Each explicit @binding(set, n) must name its own descriptor slot. (Auto-assigned slots --
 * compute SSBOs, then ubo/sampler params without @binding -- skip every explicit set-0 slot.) */
static void check_explicit_bindings(LatModule *mod, const LatKernel *k) {
    for (int p = 0; p < k->param_count; p++) {
        const LatParam *pm = &k->params[p];
        if (pm->binding < 0) continue;
        for (int q = 0; q < p; q++) {
            const LatParam *other = &k->params[q];
            if (other->binding == pm->binding && other->desc_set == pm->desc_set) {
                lat_add_diag(mod, k->line, 1, "kernel '%s': parameters '%s' and '%s' both use @binding(%d, %d)",
                             k->name, other->name, pm->name, pm->desc_set, pm->binding);
            }
        }
    }
}

/* GPU emitters bind one buffer per field (SoA). */
static void verify_target_support(LatModule *mod, const LatPlan *pl, const LatKernel *k) {
    if ((k->ubo_param_count > 0 || k->push_const_param_count > 0 ||
         k->sampler_param_count > 0 || k->ssbo_param_count > 0) &&
        !target_is_spirv(pl->target)) {
        lat_add_diag(mod, pl->line, 1,
                     "plan '%s': ubo, push_constant, ssbo, and sampler2D/sampler2DShadow parameters are only supported on SPIR-V targets",
                     pl->name);
    }
    if (k->has_frag_deriv && pl->target != LAT_TARGET_SPIRV_FRAG) {
        lat_add_diag(mod, pl->line, 1,
                     "plan '%s': 'dFdx'/'dFdy' are only supported on spirv_fragment targets",
                     pl->name);
    }
    if (k->has_spirv_math && !target_is_spirv(pl->target)) {
        lat_add_diag(mod, pl->line, 1,
                     "plan '%s': sin/cos/floor/fract/exp/pow intrinsics are only supported on SPIR-V targets",
                     pl->name);
    }
    if (k->has_discard && pl->target != LAT_TARGET_SPIRV_FRAG) {
        lat_add_diag(mod, pl->line, 1,
                     "plan '%s': 'discard' is only supported on spirv_fragment targets",
                     pl->name);
    }
    if (target_is_spirv(pl->target) || target_uses_glsl_push_constants(pl->target)) {
        bool with_count = (pl->target == LAT_TARGET_SPIRV_COMP || pl->target == LAT_TARGET_GLSL_COMP);
        uint32_t bytes = lat_push_constant_layout(mod, k, with_count, NULL);
        if (bytes > LAT_VK_MIN_PUSH_CONSTANT_BYTES) {
            lat_add_diag(mod, pl->line, 1,
                         "plan '%s': the push-constant block (element count, f32 scalars, push_constant params) "
                         "is %u bytes, but Vulkan only guarantees %d; move fields into a ubo",
                         pl->name, bytes, LAT_VK_MIN_PUSH_CONSTANT_BYTES);
        }
    }
    if (target_is_cpu(pl->target)) return;
    if (pl->block_size > 0) {
        lat_add_diag(mod, pl->line, 1,
                     "plan '%s': block = %dx%d is only supported on CPU targets",
                     pl->name, pl->block_size, pl->block_size);
    }
    if (pl->transpose) {
        lat_add_diag(mod, pl->line, 1,
                     "plan '%s': transpose is only supported on CPU targets",
                     pl->name);
    }
    for (int p = 0; p < k->param_count; p++) {
        if (k->params[p].kind == LAT_PARAM_TABLE && pl->layouts[p] == LAT_LAYOUT_AOS) {
            lat_add_diag(mod, pl->line, 1,
                         "plan '%s': layout %s = aos is only supported on CPU targets "
                         "(GPU targets bind one buffer per field; use soa)",
                         pl->name, k->params[p].name);
        }
    }
}

/* Block kernels map each field of a single f32 table to one row of a block_size x block_size tile
 * (src/dst pointers + row strides), so the table shape must fit that tile exactly. */
static void verify_block_plan(LatModule *mod, const LatPlan *pl, const LatKernel *k) {
    int bs = pl->block_size;
    if (k->table_param_count != 1 || k->param_count != k->table_param_count + k->scalar_param_count) {
        lat_add_diag(mod, pl->line, 1,
                     "plan '%s': block = %dx%d kernels take exactly one table plus optional f32 scalars (no reductions)",
                     pl->name, bs, bs);
        return;
    }
    if (k->is_2d || k->where_inst >= 0) {
        lat_add_diag(mod, pl->line, 1,
                     "plan '%s': block = %dx%d kernels cannot use stencil offsets or 'where'",
                     pl->name, bs, bs);
    }
    for (int p = 0; p < k->param_count; p++) {
        if (k->params[p].kind != LAT_PARAM_TABLE) continue;
        const LatTable *tbl = &mod->tables[k->params[p].table_idx];
        if (tbl->field_count > bs) {
            lat_add_diag(mod, pl->line, 1,
                         "plan '%s': block = %dx%d holds %d rows but table '%s' has %d fields",
                         pl->name, bs, bs, bs, tbl->name, tbl->field_count);
        }
        for (int f = 0; f < tbl->field_count; f++) {
            if (tbl->fields[f].type != LAT_TYPE_F32) {
                lat_add_diag(mod, pl->line, 1,
                             "plan '%s': block kernels require f32 rows (field '%s.%s' is not f32)",
                             pl->name, tbl->name, tbl->fields[f].name);
                break;
            }
        }
    }
}

/* The f32 values a saturating store + reload of the field can produce. For i32 the top is
 * 2^31, not INT32_MAX: storing anything >= 2^31 yields 2147483647, which reads back as the
 * nearest f32, 2^31. Clamping to this range and then rounding gives the reloaded value exactly;
 * backends converting the clamped value to i32 must handle the 2^31 lane themselves, since it
 * overflows the conversion (x64 cvtps2dq returns 0x80000000 there). */
void lat_field_type_range(LatScalarType t, float *lo, float *hi) {
    switch (t) {
        case LAT_TYPE_U8:  *lo = 0.0f;           *hi = 255.0f;        return;
        case LAT_TYPE_U16: *lo = 0.0f;           *hi = 65535.0f;      return;
        case LAT_TYPE_I16: *lo = -32768.0f;      *hi = 32767.0f;      return;
        case LAT_TYPE_I32: *lo = -2147483648.0f; *hi = 2147483648.0f; return;
        case LAT_TYPE_F32: break;
    }
    *lo = -FLT_MAX;
    *hi = FLT_MAX;
}

bool lat_verify_and_hash(LatModule *mod) {
    /* 1. Verify tables & compute canonical hashes */
    for (int i = 0; i < mod->table_count; i++) {
        LatTable *t = &mod->tables[i];
        for (int j = 0; j < i; j++) {
            if (strcmp(mod->tables[j].name, t->name) == 0) {
                lat_add_diag(mod, t->line, 1, "duplicate table name '%s'", t->name);
            }
        }
        if (t->field_count == 0) {
            lat_add_diag(mod, t->line, 1, "table '%s' has no fields", t->name);
        }
        uint64_t h = fnv_str(fnv_init(), "table");
        h = fnv_str(h, t->name);
        for (int f = 0; f < t->field_count; f++) {
            for (int f2 = 0; f2 < f; f2++) {
                if (strcmp(t->fields[f].name, t->fields[f2].name) == 0) {
                    lat_add_diag(mod, t->line, 1, "duplicate field '%s' in table '%s'",
                                 t->fields[f].name, t->name);
                }
            }
            h = fnv_str(h, t->fields[f].name);
            h = fnv_u32(h, (uint32_t)t->fields[f].type);
        }
        t->content_hash = h;
    }

    /* 2. Verify kernels & compute canonical hashes */
    for (int i = 0; i < mod->kernel_count; i++) {
        LatKernel *k = &mod->kernels[i];
        for (int j = 0; j < i; j++) {
            if (strcmp(mod->kernels[j].name, k->name) == 0) {
                lat_add_diag(mod, k->line, 1, "duplicate kernel name '%s'", k->name);
            }
        }
        if (k->table_param_count == 0) {
            lat_add_diag(mod, k->line, 1, "kernel '%s' must take at least one table parameter", k->name);
        }
        check_explicit_bindings(mod, k);
        for (int r = 0; r < k->require_count; r++) {
            LatRequire *req = &k->requires[r];
            if (req->param_a < 0) {
                lat_add_diag(mod, req->line, 1, "require references unknown parameter in kernel '%s'", k->name);
            }
            if (req->kind == LAT_REQ_COUNT_EQ && req->param_b < 0) {
                lat_add_diag(mod, req->line, 1, "count(a) == count(b) references unknown parameter in kernel '%s'", k->name);
            }
        }
        uint64_t h = fnv_str(fnv_init(), "kernel");
        h = fnv_str(h, k->name);
        for (int p = 0; p < k->param_count; p++) {
            h = fnv_u32(h, (uint32_t)k->params[p].kind);
            if (k->params[p].kind == LAT_PARAM_TABLE) {
                h = fnv_bytes(h, &mod->tables[k->params[p].table_idx].content_hash, 8);
            } else if (k->params[p].kind == LAT_PARAM_UBO) {
                h = fnv_bytes(h, &mod->tables[k->params[p].table_idx].content_hash, 8);
                h = fnv_u32(h, (uint32_t)k->params[p].desc_set);
                h = fnv_u32(h, (uint32_t)k->params[p].binding);
            } else if (k->params[p].kind == LAT_PARAM_PUSH_CONST) {
                h = fnv_bytes(h, &mod->tables[k->params[p].table_idx].content_hash, 8);
            } else if (k->params[p].kind == LAT_PARAM_SAMPLER2D ||
                       k->params[p].kind == LAT_PARAM_SAMPLER2D_SHADOW ||
                       k->params[p].kind == LAT_PARAM_SSBO) {
                h = fnv_u32(h, (uint32_t)k->params[p].desc_set);
                h = fnv_u32(h, (uint32_t)k->params[p].binding);
            } else if (k->params[p].kind == LAT_PARAM_REDUCE) {
                h = fnv_u32(h, (uint32_t)k->params[p].reduce_op);
            }
        }
        h = fnv_u32(h, (uint32_t)k->where_inst);
        for (int n = 0; n < k->inst_count; n++) {
            LatInst *in = &k->insts[n];
            h = fnv_u32(h, (uint32_t)in->op);
            h = fnv_u32(h, (uint32_t)in->arg0);
            h = fnv_u32(h, (uint32_t)in->arg1);
            h = fnv_u32(h, (uint32_t)in->arg2);
            h = fnv_bytes(h, &in->imm_f32, sizeof(in->imm_f32));
            h = fnv_u32(h, (uint32_t)(uint16_t)in->off_x);
            h = fnv_u32(h, (uint32_t)(uint16_t)in->off_y);
            h = fnv_u32(h, (uint32_t)in->dead);
        }
        k->content_hash = h;
    }

    /* 3. Verify plans against target kernels */
    for (int i = 0; i < mod->plan_count; i++) {
        LatPlan *pl = &mod->plans[i];
        for (int j = 0; j < i; j++) {
            if (strcmp(mod->plans[j].name, pl->name) == 0) {
                lat_add_diag(mod, pl->line, 1, "duplicate plan name '%s'", pl->name);
            }
        }
        int kidx = lat_find_kernel(mod, pl->kernel_name);
        if (kidx < 0) {
            lat_add_diag(mod, pl->line, 1, "plan '%s' targets unknown kernel '%s'",
                         pl->name, pl->kernel_name);
            continue;
        }
        pl->kernel_idx = kidx;
        const LatKernel *k = &mod->kernels[kidx];

        for (int p = 0; p < k->param_count; p++) {
            pl->layouts[p] = LAT_LAYOUT_SOA;
            pl->layout_specified[p] = false;
        }

        for (int s = 0; s < pl->layout_spec_count; s++) {
            int pidx = -1;
            for (int p = 0; p < k->param_count; p++) {
                if (strcmp(k->params[p].name, pl->layout_param_names[s]) == 0) {
                    pidx = p;
                    break;
                }
            }
            if (pidx < 0 || k->params[pidx].kind != LAT_PARAM_TABLE) {
                lat_add_diag(mod, pl->line, 1,
                             "plan '%s' sets layout for unknown table param '%s'",
                             pl->name, pl->layout_param_names[s]);
                continue;
            }
            pl->layouts[pidx] = pl->layout_param_vals[s];
            pl->layout_specified[pidx] = true;
        }

        verify_target_support(mod, pl, k);
        if (pl->block_size > 0) verify_block_plan(mod, pl, k);

        if (pl->vec_mode == LAT_VEC_AVX2) {
            for (int p = 0; p < k->param_count; p++) {
                if (k->params[p].kind == LAT_PARAM_TABLE && pl->layouts[p] == LAT_LAYOUT_AOS) {
                    const LatTable *tbl = &mod->tables[k->params[p].table_idx];
                    bool all_f32 = true, all_u8 = true;
                    for (int f = 0; f < tbl->field_count; f++) {
                        if (tbl->fields[f].type != LAT_TYPE_F32) all_f32 = false;
                        if (tbl->fields[f].type != LAT_TYPE_U8)  all_u8  = false;
                    }
                    bool aos_ok = (all_f32 && (tbl->field_count == 2 || tbl->field_count == 4)) ||
                                  (all_u8  && (tbl->field_count == 3 || tbl->field_count == 4));
                    if (!aos_ok) {
                        lat_add_diag(mod, pl->line, 1,
                                     "plan '%s': avx2 aos supports 2/4-channel f32 or 3/4-channel u8 (table '%s' has %d fields)",
                                     pl->name, k->params[p].name, tbl->field_count);
                    }
                }
            }
        }

        uint64_t h = fnv_str(fnv_init(), "plan");
        h = fnv_bytes(h, &k->content_hash, 8);
        h = fnv_u32(h, (uint32_t)pl->vec_mode);
        h = fnv_u32(h, (uint32_t)pl->unroll);
        h = fnv_u32(h, (uint32_t)pl->fma);
        h = fnv_u32(h, (uint32_t)pl->parallel);
        h = fnv_u32(h, (uint32_t)pl->fast_math);
        h = fnv_u32(h, (uint32_t)pl->stream_store);
        h = fnv_u32(h, (uint32_t)pl->block_size);
        h = fnv_u32(h, (uint32_t)pl->transpose);
        h = fnv_u32(h, (uint32_t)pl->target);
        h = fnv_u32(h, (uint32_t)pl->workgroup_size);
        for (int p = 0; p < k->param_count; p++) {
            if (k->params[p].kind == LAT_PARAM_TABLE) {
                h = fnv_u32(h, (uint32_t)pl->layouts[p]);
            }
        }
        pl->content_hash = h;
    }

    return mod->diag_count == 0;
}

static bool inst_produces_value(LatOp op) {
    return op != LAT_OP_STORE_FIELD && op != LAT_OP_EMIT_REDUCE && op != LAT_OP_DISCARD;
}

static void remap_inst_args(LatInst *in, const int32_t *remap) {
    switch (in->op) {
        case LAT_OP_ADD: case LAT_OP_SUB: case LAT_OP_MUL: case LAT_OP_DIV:
        case LAT_OP_MIN: case LAT_OP_MAX: case LAT_OP_CMP:
        case LAT_OP_MASK_AND: case LAT_OP_MASK_OR:
        case LAT_OP_SAMPLE2D_CH: case LAT_OP_POW:
            in->arg0 = remap[in->arg0];
            in->arg1 = remap[in->arg1];
            break;
        case LAT_OP_NEG: case LAT_OP_ABS: case LAT_OP_SQRT: case LAT_OP_ROUND_SAT:
        case LAT_OP_DISCARD:
        case LAT_OP_SIN: case LAT_OP_COS: case LAT_OP_FLOOR: case LAT_OP_FRACT: case LAT_OP_EXP:
        case LAT_OP_DPDX: case LAT_OP_DPDY: case LAT_OP_LOAD_SSBO:
            in->arg0 = remap[in->arg0];
            break;
        case LAT_OP_FMA:
        case LAT_OP_SAMPLE2D_SHAD:
        case LAT_OP_SAMPLE2D_LOD_CH:
            in->arg0 = remap[in->arg0];
            in->arg1 = remap[in->arg1];
            in->arg2 = remap[in->arg2];
            break;
        case LAT_OP_STORE_FIELD:
        case LAT_OP_EMIT_REDUCE:
            in->arg2 = remap[in->arg2];
            break;
        default:
            break;
    }
}

static void mark_used(const LatInst *insts, int32_t idx, bool *used) {
    if (idx < 0 || used[idx]) return;
    used[idx] = true;
    const LatInst *in = &insts[idx];
    switch (in->op) {
        case LAT_OP_ADD: case LAT_OP_SUB: case LAT_OP_MUL: case LAT_OP_DIV:
        case LAT_OP_MIN: case LAT_OP_MAX: case LAT_OP_CMP:
        case LAT_OP_MASK_AND: case LAT_OP_MASK_OR:
        case LAT_OP_SAMPLE2D_CH: case LAT_OP_POW:
            mark_used(insts, in->arg0, used);
            mark_used(insts, in->arg1, used);
            break;
        case LAT_OP_NEG: case LAT_OP_ABS: case LAT_OP_SQRT: case LAT_OP_ROUND_SAT:
        case LAT_OP_DISCARD:
        case LAT_OP_SIN: case LAT_OP_COS: case LAT_OP_FLOOR: case LAT_OP_FRACT: case LAT_OP_EXP:
        case LAT_OP_DPDX: case LAT_OP_DPDY: case LAT_OP_LOAD_SSBO:
            mark_used(insts, in->arg0, used);
            break;
        case LAT_OP_FMA:
        case LAT_OP_SAMPLE2D_SHAD:
        case LAT_OP_SAMPLE2D_LOD_CH:
            mark_used(insts, in->arg0, used);
            mark_used(insts, in->arg1, used);
            mark_used(insts, in->arg2, used);
            break;
        case LAT_OP_STORE_FIELD:
        case LAT_OP_EMIT_REDUCE:
            mark_used(insts, in->arg2, used);
            break;
        default:
            break;
    }
}

/*
 * Lower a (Kernel, Plan) pair into executable SSA IR:
 * 1. CSE for loop-invariant loads (CONST_F32 & LOAD_SCALAR)
 * 2. Optional FMA fusion (a*b + c -> fma(a, b, c))
 * 3. Dead code elimination
 * 4. Stream-table assignment + GPR hoisting for top-6 hot stream pointers
 * 5. LICM register pinning for loop-invariant values + linear-scan regalloc for body
 */
bool lat_lower_plan(const LatModule *mod, int kernel_idx, int plan_idx, LatLowered *out) {
    memset(out, 0, sizeof(*out));
    out->mod = mod;
    out->kernel_idx = kernel_idx;
    out->plan_idx = plan_idx;

    const LatKernel *k = &mod->kernels[kernel_idx];
    const LatPlan *pl = &mod->plans[plan_idx];

    out->inst_count = k->inst_count;
    out->where_inst = k->where_inst;
    memcpy(out->insts, k->insts, (size_t)k->inst_count * sizeof(LatInst));

    /* 1. CSE for loop-invariant CONST_F32 and LOAD_SCALAR */
    int32_t remap[LAT_MAX_INSTS];
    for (int i = 0; i < LAT_MAX_INSTS; i++) remap[i] = i;

    for (int i = 0; i < out->inst_count; i++) {
        LatInst *in = &out->insts[i];
        remap_inst_args(in, remap);
        if (in->op == LAT_OP_LOAD_SCALAR) {
            for (int j = 0; j < i; j++) {
                if (out->insts[j].op == LAT_OP_LOAD_SCALAR &&
                    out->insts[j].arg0 == in->arg0) {
                    remap[i] = j;
                    break;
                }
            }
        } else if (in->op == LAT_OP_LOAD_UBO || in->op == LAT_OP_LOAD_PUSH_CONST) {
            for (int j = 0; j < i; j++) {
                if (out->insts[j].op == in->op &&
                    out->insts[j].arg0 == in->arg0 &&
                    out->insts[j].arg1 == in->arg1) {
                    remap[i] = j;
                    break;
                }
            }
        } else if (in->op == LAT_OP_CONST_F32) {
            uint32_t bi, bj;
            memcpy(&bi, &in->imm_f32, 4);
            for (int j = 0; j < i; j++) {
                if (out->insts[j].op == LAT_OP_CONST_F32) {
                    memcpy(&bj, &out->insts[j].imm_f32, 4);
                    if (bi == bj) {
                        remap[i] = j;
                        break;
                    }
                }
            }
        }
    }
    if (out->where_inst >= 0 && out->where_inst < out->inst_count) {
        out->where_inst = remap[out->where_inst];
    }

    /* 1b. Algebraic & Precision Rewrites on pure SSA IR (emitted in topological order):
     *     - Constant folding & fast_math algebraic identities
     *     - Distance-check sqrt elimination: sqrt(x) > c (c>=0) -> x > c*c (also >=)
     *     - Reciprocal hoisting: x / c -> x * (1/c) when fast_math=on! */
    LatInst rw[LAT_MAX_INSTS];
    int rw_cnt = 0;
    int32_t rw_map[LAT_MAX_INSTS];
    for (int i = 0; i < out->inst_count; i++) rw_map[i] = i;

    for (int i = 0; i < out->inst_count; i++) {
        LatInst in = out->insts[i];
        if (in.dead) { rw_map[i] = -1; continue; }
        /* Remap args through CSE remap + topological rw_map */
        if (in.op == LAT_OP_LOAD_FIELD || in.op == LAT_OP_LOAD_UBO ||
            in.op == LAT_OP_LOAD_PUSH_CONST ||
            in.op == LAT_OP_CONST_F32 || in.op == LAT_OP_LOAD_SCALAR) {
            /* no SSA value args */
        } else if (in.op == LAT_OP_STORE_FIELD || in.op == LAT_OP_EMIT_REDUCE) {
            in.arg2 = rw_map[remap[in.arg2]];
        } else if (in.op == LAT_OP_NEG || in.op == LAT_OP_ABS || in.op == LAT_OP_SQRT ||
                   in.op == LAT_OP_ROUND_SAT || in.op == LAT_OP_DISCARD ||
                   in.op == LAT_OP_SIN || in.op == LAT_OP_COS || in.op == LAT_OP_FLOOR ||
                   in.op == LAT_OP_FRACT || in.op == LAT_OP_EXP ||
                   in.op == LAT_OP_DPDX || in.op == LAT_OP_DPDY || in.op == LAT_OP_LOAD_SSBO) {
            in.arg0 = rw_map[remap[in.arg0]];
        } else if (in.op == LAT_OP_FMA || in.op == LAT_OP_SAMPLE2D_SHAD || in.op == LAT_OP_SAMPLE2D_LOD_CH) {
            in.arg0 = rw_map[remap[in.arg0]];
            in.arg1 = rw_map[remap[in.arg1]];
            in.arg2 = rw_map[remap[in.arg2]];
        } else {
            in.arg0 = rw_map[remap[in.arg0]];
            in.arg1 = rw_map[remap[in.arg1]];
        }

        if (pl->fast_math && in.op == LAT_OP_CMP) {
            LatInst *lhs = &rw[in.arg0];
            LatInst *rhs = &rw[in.arg1];
            /* Only rewrite when the test needs sqrt(x) to be the larger side. A negative x
             * makes sqrt(x) NaN, so the original test is false; `x > c*c` stays false but
             * `x < c*c` would be true. fast_math does not license that change of result. */
            bool lhs_must_be_greater = in.arg2 == LAT_CMP_GT || in.arg2 == LAT_CMP_GE;
            if (lhs->op == LAT_OP_SQRT && rhs->op == LAT_OP_CONST_F32 && lhs_must_be_greater &&
                rhs->imm_f32 >= 0.0f && rw_cnt + 2 <= LAT_MAX_INSTS) {
                float sq = rhs->imm_f32 * rhs->imm_f32;
                if (isfinite(sq)) {
                    int32_t c2 = rw_cnt++;
                    memset(&rw[c2], 0, sizeof(LatInst));
                    rw[c2].op = LAT_OP_CONST_F32;
                    rw[c2].imm_f32 = sq;
                    in.arg0 = lhs->arg0;
                    in.arg1 = c2;
                }
            } else if (rhs->op == LAT_OP_SQRT && lhs->op == LAT_OP_CONST_F32 && !lhs_must_be_greater &&
                       lhs->imm_f32 >= 0.0f && rw_cnt + 2 <= LAT_MAX_INSTS) {
                float sq = lhs->imm_f32 * lhs->imm_f32;
                if (isfinite(sq)) {
                    int32_t c2 = rw_cnt++;
                    memset(&rw[c2], 0, sizeof(LatInst));
                    rw[c2].op = LAT_OP_CONST_F32;
                    rw[c2].imm_f32 = sq;
                    in.arg0 = c2;
                    in.arg1 = rhs->arg0;
                }
            }
        } else if (in.op == LAT_OP_ADD) {
            LatInst *l = &rw[in.arg0], *r = &rw[in.arg1];
            if (l->op == LAT_OP_CONST_F32 && r->op == LAT_OP_CONST_F32) {
                in.op = LAT_OP_CONST_F32; in.imm_f32 = l->imm_f32 + r->imm_f32;
            } else if (pl->fast_math && r->op == LAT_OP_CONST_F32 && r->imm_f32 == 0.0f) {
                rw_map[i] = in.arg0; continue;
            } else if (pl->fast_math && l->op == LAT_OP_CONST_F32 && l->imm_f32 == 0.0f) {
                rw_map[i] = in.arg1; continue;
            }
        } else if (in.op == LAT_OP_SUB) {
            LatInst *l = &rw[in.arg0], *r = &rw[in.arg1];
            if (l->op == LAT_OP_CONST_F32 && r->op == LAT_OP_CONST_F32) {
                in.op = LAT_OP_CONST_F32; in.imm_f32 = l->imm_f32 - r->imm_f32;
            } else if (pl->fast_math && r->op == LAT_OP_CONST_F32 && r->imm_f32 == 0.0f) {
                rw_map[i] = in.arg0; continue;
            }
        } else if (in.op == LAT_OP_MUL) {
            LatInst *l = &rw[in.arg0], *r = &rw[in.arg1];
            if (l->op == LAT_OP_CONST_F32 && r->op == LAT_OP_CONST_F32) {
                in.op = LAT_OP_CONST_F32; in.imm_f32 = l->imm_f32 * r->imm_f32;
            } else if (r->op == LAT_OP_CONST_F32 && r->imm_f32 == 1.0f) {
                rw_map[i] = in.arg0; continue;
            } else if (l->op == LAT_OP_CONST_F32 && l->imm_f32 == 1.0f) {
                rw_map[i] = in.arg1; continue;
            } else if (pl->fast_math && ((r->op == LAT_OP_CONST_F32 && r->imm_f32 == 0.0f) ||
                       (l->op == LAT_OP_CONST_F32 && l->imm_f32 == 0.0f))) {
                in.op = LAT_OP_CONST_F32; in.imm_f32 = 0.0f;
            }
        } else if (in.op == LAT_OP_DIV) {
            LatInst *l = &rw[in.arg0], *r = &rw[in.arg1];
            if (l->op == LAT_OP_CONST_F32 && r->op == LAT_OP_CONST_F32 && r->imm_f32 != 0.0f) {
                in.op = LAT_OP_CONST_F32; in.imm_f32 = l->imm_f32 / r->imm_f32;
            } else if (r->op == LAT_OP_CONST_F32 && r->imm_f32 == 1.0f) {
                rw_map[i] = in.arg0; continue;
            } else if (pl->fast_math && r->op == LAT_OP_CONST_F32 && r->imm_f32 != 0.0f &&
                       rw_cnt + 2 <= LAT_MAX_INSTS) {
                /* Skip reciprocal when 1/c overflows or underflows to a subnormal/zero */
                float inv = 1.0f / r->imm_f32;
                if (isfinite(inv) && fabsf(inv) >= FLT_MIN) {
                    int32_t rc = rw_cnt++;
                    memset(&rw[rc], 0, sizeof(LatInst));
                    rw[rc].op = LAT_OP_CONST_F32;
                    rw[rc].imm_f32 = inv;
                    in.op = LAT_OP_MUL;
                    in.arg1 = rc;
                }
            }
        }
        if (rw_cnt >= LAT_MAX_INSTS) return false;
        rw_map[i] = rw_cnt;
        rw[rw_cnt++] = in;
    }
    memcpy(out->insts, rw, (size_t)rw_cnt * sizeof(LatInst));
    out->inst_count = rw_cnt;
    if (out->where_inst >= 0) out->where_inst = rw_map[out->where_inst];

    /* 2. FMA fusion */
    if (pl->fma) {
        for (int i = 0; i < out->inst_count; i++) {
            LatInst *in = &out->insts[i];
            if (in->op == LAT_OP_ADD) {
                LatInst *lhs = &out->insts[in->arg0];
                LatInst *rhs = &out->insts[in->arg1];
                if (lhs->op == LAT_OP_MUL) {
                    in->op = LAT_OP_FMA;
                    int32_t c = in->arg1;
                    in->arg0 = lhs->arg0;
                    in->arg1 = lhs->arg1;
                    in->arg2 = c;
                } else if (rhs->op == LAT_OP_MUL) {
                    in->op = LAT_OP_FMA;
                    int32_t c = in->arg0;
                    in->arg0 = rhs->arg0;
                    in->arg1 = rhs->arg1;
                    in->arg2 = c;
                }
            }
        }
    }

    /* 3. Dead code elimination (skipping stores already marked dead by pipeline fusion) */
    bool used[LAT_MAX_INSTS];
    memset(used, 0, sizeof(used));
    if (out->where_inst >= 0) mark_used(out->insts, out->where_inst, used);
    for (int i = 0; i < out->inst_count; i++) {
        if (out->insts[i].dead) continue;
        if (out->insts[i].op == LAT_OP_STORE_FIELD ||
            out->insts[i].op == LAT_OP_EMIT_REDUCE ||
            out->insts[i].op == LAT_OP_DISCARD) {
            mark_used(out->insts, i, used);
        }
    }
    for (int i = 0; i < out->inst_count; i++) {
        out->insts[i].dead = !used[i];
    }

    /* 3b. Always place all STORE_FIELD / EMIT_REDUCE AFTER all LOAD_FIELD and pure ops
     *     (matches pure SSA dataflow & reference semantics regardless of where_inst!) */
    {
        LatInst reordered[LAT_MAX_INSTS];
        int32_t pos_map[LAT_MAX_INSTS];
        int w = 0;
        for (int i = 0; i < out->inst_count; i++) {
            if (out->insts[i].op != LAT_OP_STORE_FIELD && out->insts[i].op != LAT_OP_EMIT_REDUCE) {
                pos_map[i] = w;
                reordered[w++] = out->insts[i];
            }
        }
        for (int i = 0; i < out->inst_count; i++) {
            if (out->insts[i].op == LAT_OP_STORE_FIELD || out->insts[i].op == LAT_OP_EMIT_REDUCE) {
                pos_map[i] = w;
                reordered[w++] = out->insts[i];
            }
        }
        for (int i = 0; i < w; i++) remap_inst_args(&reordered[i], pos_map);
        if (out->where_inst >= 0) out->where_inst = pos_map[out->where_inst];
        memcpy(out->insts, reordered, (size_t)w * sizeof(LatInst));
    }

    /* 4. Stream-table assignment + GPR hoisting for hot stream base pointers */
    int stream_idx = 0;
    for (int p = 0; p < k->param_count; p++) {
        if (k->params[p].kind == LAT_PARAM_TABLE) {
            out->table_stream_base[p] = stream_idx;
            if (pl->layouts[p] == LAT_LAYOUT_AOS) stream_idx += 1;
            else stream_idx += mod->tables[k->params[p].table_idx].field_count;
        }
    }
    out->total_streams = stream_idx;

    int stream_uses[LAT_MAX_PARAMS * LAT_MAX_TABLE_FIELDS];
    memset(stream_uses, 0, sizeof(stream_uses));
    for (int s = 0; s < out->total_streams; s++) out->stream_gpr[s] = -1;

    for (int i = 0; i < out->inst_count; i++) {
        const LatInst *in = &out->insts[i];
        if (in->dead) continue;
        if (in->op == LAT_OP_LOAD_FIELD || in->op == LAT_OP_STORE_FIELD) {
            int pidx = in->arg0;
            int slot = out->table_stream_base[pidx] +
                       (pl->layouts[pidx] == LAT_LAYOUT_SOA ? in->arg1 : 0);
            stream_uses[slot]++;
        }
    }

    /* Pin up to 6 hottest stream pointers into free GPRs (r8, r9, r10, rdi, rsi, rdx) */
    const int avail_gprs[6] = { 8, 9, 10, 7, 6, 2 };
    int gpr_used = 0;
    for (int g = 0; g < 6; g++) {
        int best_s = -1, best_u = 0;
        for (int s = 0; s < out->total_streams; s++) {
            if (out->stream_gpr[s] < 0 && stream_uses[s] > best_u) {
                best_u = stream_uses[s];
                best_s = s;
            }
        }
        if (best_s < 0) break;
        out->stream_gpr[best_s] = avail_gprs[gpr_used++];
    }
    out->hoisted_stream_count = gpr_used;

    /* 5. LICM: hoist loop-invariant CONST_F32 & LOAD_SCALAR into pinned regs 0..H-1 */
    enum { MAX_ALLOC_REGS = 14, MAX_HOISTED_REGS = 5 };
    for (int i = 0; i < out->inst_count; i++) {
        out->reg_of[i] = -1;
        out->spill_of[i] = -1;
    }

    int hoisted = 0;
    for (int i = 0; i < out->inst_count; i++) {
        LatInst *in = &out->insts[i];
        if (in->dead) continue;
        if ((in->op == LAT_OP_LOAD_SCALAR || in->op == LAT_OP_CONST_F32) &&
            hoisted < MAX_HOISTED_REGS) {
            in->hoisted = true;
            out->reg_of[i] = hoisted++;
        }
    }
    out->hoisted_reg_count = hoisted;
    out->body_reg_base = hoisted;

    /* Linear-scan register allocation for non-hoisted body values over regs [hoisted .. 13] */
    int last_use[LAT_MAX_INSTS];
    for (int i = 0; i < out->inst_count; i++) last_use[i] = i;
    for (int i = 0; i < out->inst_count; i++) {
        const LatInst *in = &out->insts[i];
        if (in->dead) continue;
        switch (in->op) {
            case LAT_OP_ADD: case LAT_OP_SUB: case LAT_OP_MUL: case LAT_OP_DIV:
            case LAT_OP_MIN: case LAT_OP_MAX: case LAT_OP_CMP:
            case LAT_OP_MASK_AND: case LAT_OP_MASK_OR:
            case LAT_OP_SAMPLE2D_CH: case LAT_OP_POW:
                if (i > last_use[in->arg0]) last_use[in->arg0] = i;
                if (i > last_use[in->arg1]) last_use[in->arg1] = i;
                break;
            case LAT_OP_NEG: case LAT_OP_ABS: case LAT_OP_SQRT: case LAT_OP_ROUND_SAT:
            case LAT_OP_DISCARD:
            case LAT_OP_SIN: case LAT_OP_COS: case LAT_OP_FLOOR: case LAT_OP_FRACT: case LAT_OP_EXP:
            case LAT_OP_DPDX: case LAT_OP_DPDY: case LAT_OP_LOAD_SSBO:
                if (i > last_use[in->arg0]) last_use[in->arg0] = i;
                break;
            case LAT_OP_FMA:
            case LAT_OP_SAMPLE2D_SHAD:
            case LAT_OP_SAMPLE2D_LOD_CH:
                if (i > last_use[in->arg0]) last_use[in->arg0] = i;
                if (i > last_use[in->arg1]) last_use[in->arg1] = i;
                if (i > last_use[in->arg2]) last_use[in->arg2] = i;
                break;
            case LAT_OP_STORE_FIELD:
            case LAT_OP_EMIT_REDUCE:
                if (i > last_use[in->arg2]) last_use[in->arg2] = i;
                if (out->where_inst >= 0 && i > last_use[out->where_inst]) {
                    last_use[out->where_inst] = i;
                }
                break;
            default:
                break;
        }
    }

    int reg_owner[MAX_ALLOC_REGS];
    for (int r = 0; r < MAX_ALLOC_REGS; r++) reg_owner[r] = -1;
    out->max_reg_used = hoisted - 1;
    out->body_reg_count = 0;
    out->spill_count = 0;

    for (int i = 0; i < out->inst_count; i++) {
        if (out->insts[i].dead || out->insts[i].hoisted) continue;

        for (int r = hoisted; r < MAX_ALLOC_REGS; r++) {
            if (reg_owner[r] >= 0 && last_use[reg_owner[r]] < i) {
                reg_owner[r] = -1;
            }
        }

        if (!inst_produces_value(out->insts[i].op)) continue;

        int chosen = -1;
        for (int r = hoisted; r < MAX_ALLOC_REGS; r++) {
            if (reg_owner[r] < 0) {
                chosen = r;
                break;
            }
        }
        if (chosen >= 0) {
            reg_owner[chosen] = i;
            out->reg_of[i] = chosen;
            if (chosen > out->max_reg_used) out->max_reg_used = chosen;
            int body_r = chosen - hoisted + 1;
            if (body_r > out->body_reg_count) out->body_reg_count = body_r;
        } else {
            out->spill_of[i] = out->spill_count++;
        }
    }

    out->lowered_hash = pl->content_hash;
    return true;
}
