/* Plane-0 Token-to-Optimizing-IR Lowerer (included by unified_compiler.c) */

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

#define P0_MAX_FOLD_ACCS  16
#define P0_MAX_FOLD_DEPTH 8

typedef struct {
    UComp  *c;
    P0Func *fn;
    P0Loc   locs[U_MAX_LOCALS];
    int     loc_cnt;
    int32_t fold_accs[P0_MAX_FOLD_DEPTH][P0_MAX_FOLD_ACCS];
    int     fold_acc_cnt[P0_MAX_FOLD_DEPTH];
    int     fold_depth;
    int32_t loop_cont[32]; /* per enclosing `while`: label `continue` jumps to */
    int32_t loop_brk[32];  /* ... and label `break` jumps to */
    int     loop_depth;
    int     depth;
    bool    abort;
    int     abort_line;    /* p0_build.inc line of the first abort (LAT_P0_TRACE) */
    int     abort_src_line;
} P0Build;

/* Gives up on the IR path for this function (it then takes the direct path). The first
 * reason is kept so LAT_P0_TRACE=1 can say why a function was not optimized. */
#define P0B_ABORT(bb) do { if (!(bb)->abort) { (bb)->abort_line = __LINE__; (bb)->abort_src_line = (bb)->c->line; } (bb)->abort = true; } while (0)

static int p0b_find_loc(const P0Build *b, const char *name) {
    for (int i = b->loc_cnt - 1; i >= 0; i--) {
        if (strcmp(b->locs[i].name, name) == 0) return i;
    }
    return -1;
}

/* True if `vreg` is an accumulator of fold level `fd` other than accumulator `self`,
 * i.e. a value that a `next` could overwrite before reading it. */
static bool p0b_is_other_fold_acc(const P0Build *b, int fd, int self, int32_t vreg) {
    for (int j = 0; j < b->fold_acc_cnt[fd]; j++) {
        if (j != self && b->fold_accs[fd][j] == vreg) return true;
    }
    return false;
}

static int p0b_add_loc(P0Build *b, const char *name, int sidx, int elem_sz, int64_t arr_len) {
    if (b->loc_cnt >= U_MAX_LOCALS) { P0B_ABORT(b); return 0; }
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

/* The IR-path intrinsic a builtin name stands for (p0_ir.h), or P0_INTRIN_NONE */
static P0Intrin p0b_intrinsic_of_name(const char *name) {
    if (strcmp(name, "atomic_add64") == 0) return P0_INTRIN_XADD64;
    if (strcmp(name, "atomic_xchg64") == 0) return P0_INTRIN_XCHG64;
    if (strcmp(name, "cas64") == 0 || strcmp(name, "atomic_cas64") == 0) return P0_INTRIN_CAS64;
    if (strcmp(name, "atomic_add32") == 0) return P0_INTRIN_XADD32;
    if (strcmp(name, "atomic_xchg32") == 0) return P0_INTRIN_XCHG32;
    if (strcmp(name, "cas32") == 0 || strcmp(name, "atomic_cas32") == 0) return P0_INTRIN_CAS32;
    if (strcmp(name, "atomic_and64") == 0) return P0_INTRIN_AND64;
    if (strcmp(name, "atomic_or64") == 0) return P0_INTRIN_OR64;
    if (strcmp(name, "mfence") == 0) return P0_INTRIN_MFENCE;
    if (strcmp(name, "pause") == 0) return P0_INTRIN_PAUSE;
    if (strcmp(name, "prefetch") == 0) return P0_INTRIN_PREFETCH;
    if (strcmp(name, "compiler_fence") == 0) return P0_INTRIN_COMPILER_FENCE;
    if (strcmp(name, "udiv") == 0) return P0_INTRIN_UDIV;
    if (strcmp(name, "umod") == 0) return P0_INTRIN_UREM;
    if (strcmp(name, "pext64") == 0) return P0_INTRIN_PEXT;
    if (strcmp(name, "bzhi64") == 0) return P0_INTRIN_BZHI;
    if (syscall_intrinsic_arity(name) >= 0) return P0_INTRIN_SYSCALL;
    if (strcmp(name, "call_fn") == 0) return P0_INTRIN_CALL_PTR;
    return P0_INTRIN_NONE;
}

static P0Inst p0_mk(P0Op op, int32_t dst, int32_t s0, int32_t s1, int64_t imm, int32_t aux) {
    P0Inst in;
    memset(&in, 0, sizeof(in));
    in.op = op; in.dst = dst; in.src0 = s0; in.src1 = s1; in.src2 = -1;
    in.imm = imm; in.aux = aux;
    return in;
}

/* True if every instruction in [begin, end) may run whether or not the program would run it:
 * no side effect and no trap (see p0_op_is_pure), or an address computation. */
static bool p0b_insts_speculatable(const P0Func *fn, int begin, int end) {
    for (int i = begin; i < end; i++) {
        P0Op op = fn->insts[i].op;
        if (!p0_op_is_pure(op) && op != P0_LEA_SYM && op != P0_LEA_FRAME) return false;
    }
    return true;
}

/* select(cond, t, f) evaluates only the chosen arm. Both arms have already been lowered in
 * order at [arms_begin, false_begin) and [false_begin, inst_count); when either may trap or
 * has an effect, re-emit them behind a branch on cond:
 *     if (cond == 0) goto Lf;  <t>; res = vt; goto Lend;  Lf: <f>; res = vf;  Lend:
 * Returns the result vreg, or -1 on allocation failure. */
static int32_t p0b_select_as_branch(P0Build *b, int32_t cond, int arms_begin, int false_begin,
                                    int32_t vt, int32_t vf) {
    P0Func *fn = b->fn;
    int arms_len = fn->inst_count - arms_begin;
    P0Inst *arms = NULL;
    if (arms_len > 0) {
        arms = (P0Inst *)malloc((size_t)arms_len * sizeof(P0Inst));
        if (!arms) return -1;
        memcpy(arms, &fn->insts[arms_begin], (size_t)arms_len * sizeof(P0Inst));
    }
    int true_len = false_begin - arms_begin;
    fn->inst_count = arms_begin;

    int32_t res = p0_new_vreg(fn, true); /* assigned on both paths */
    int32_t l_false = p0_new_label(fn), l_end = p0_new_label(fn);
    p0_emit(fn, p0_mk(P0_CBR_ZERO, -1, cond, -1, 0, l_false));
    for (int i = 0; i < true_len; i++) p0_emit(fn, arms[i]);
    p0_emit(fn, p0_mk(P0_MOV, res, vt, -1, 0, 0));
    p0_emit(fn, p0_mk(P0_BR, -1, -1, -1, 0, l_end));
    p0_emit(fn, p0_mk(P0_LABEL, -1, -1, -1, 0, l_false));
    for (int i = true_len; i < arms_len; i++) p0_emit(fn, arms[i]);
    p0_emit(fn, p0_mk(P0_MOV, res, vf, -1, 0, 0));
    p0_emit(fn, p0_mk(P0_LABEL, -1, -1, -1, 0, l_end));
    free(arms);
    return res;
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
        P0B_ABORT(b);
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
    if (b->abort || ++b->depth > 128) { P0B_ABORT(b); return -1; }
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
        if (c->cur.kind != UTOK_RPAREN) { P0B_ABORT(b); b->depth--; return -1; }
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
            if (strcmp(name, "load8") == 0 || strcmp(name, "load16") == 0 ||
                strcmp(name, "load32") == 0 || strcmp(name, "load64") == 0) {
                if (b->fn->is_safe) { P0B_ABORT(b); b->depth--; return -1; }
                int32_t addr = p0b_expr(b);
                if (c->cur.kind != UTOK_RPAREN) { P0B_ABORT(b); b->depth--; return -1; }
                next_tok(c);
                P0Op op = (name[4] == '8') ? P0_LOAD8 : (name[4] == '1') ? P0_LOAD16 : (name[4] == '3') ? P0_LOAD32 : P0_LOAD64;
                res = p0_new_vreg(b->fn, false);
                p0_emit(b->fn, p0_mk(op, res, addr, -1, 0, 0));
            } else if (strcmp(name, "store8") == 0 || strcmp(name, "store16") == 0 ||
                       strcmp(name, "store32") == 0 || strcmp(name, "store64") == 0) {
                if (b->fn->is_safe) { P0B_ABORT(b); b->depth--; return -1; }
                int32_t addr = p0b_expr(b);
                if (c->cur.kind != UTOK_COMMA) { P0B_ABORT(b); b->depth--; return -1; }
                next_tok(c);
                int32_t val = p0b_expr(b);
                if (c->cur.kind != UTOK_RPAREN) { P0B_ABORT(b); b->depth--; return -1; }
                next_tok(c);
                P0Op op = (name[5] == '8') ? P0_STORE8 : (name[5] == '1') ? P0_STORE16 : (name[5] == '3') ? P0_STORE32 : P0_STORE64;
                p0_emit(b->fn, p0_mk(op, -1, addr, val, 0, 0));
                res = val; /* a store yields the stored value, as on the direct path */
            } else if (strcmp(name, "at") == 0 || strcmp(name, "at_f32") == 0 || strcmp(name, "at_u32") == 0 ||
                strcmp(name, "at_u8") == 0 || strcmp(name, "at_u16") == 0 || strcmp(name, "at_u64") == 0) {
                int sz = (strcmp(name, "at_u8") == 0) ? 1 : (strcmp(name, "at_u16") == 0) ? 2 : (strcmp(name, "at_u64") == 0) ? 8 : 4;
                int sh = (sz == 1) ? 0 : (sz == 2) ? 1 : (sz == 4) ? 2 : 3;
                int32_t base = p0b_expr(b);
                if (c->cur.kind != UTOK_COMMA) { P0B_ABORT(b); b->depth--; return -1; }
                next_tok(c);
                int32_t idx = p0b_expr(b);
                if (c->cur.kind != UTOK_RPAREN) { P0B_ABORT(b); b->depth--; return -1; }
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
                if (c->cur.kind != UTOK_COMMA) { P0B_ABORT(b); b->depth--; return -1; }
                next_tok(c);
                int32_t idx = p0b_expr(b);
                if (c->cur.kind != UTOK_COMMA) { P0B_ABORT(b); b->depth--; return -1; }
                next_tok(c);
                int32_t val = p0b_expr(b);
                if (c->cur.kind != UTOK_RPAREN) { P0B_ABORT(b); b->depth--; return -1; }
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
                if (c->cur.kind != UTOK_COMMA) { P0B_ABORT(b); b->depth--; return -1; }
                next_tok(c);
                int32_t a1 = p0b_expr(b);
                if (c->cur.kind != UTOK_RPAREN) { P0B_ABORT(b); b->depth--; return -1; }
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
                if (c->cur.kind != UTOK_RPAREN) { P0B_ABORT(b); b->depth--; return -1; }
                next_tok(c);
                P0Op op = (strcmp(name, "clz64") == 0) ? P0_CLZ64 :
                          (strcmp(name, "ctz64") == 0) ? P0_CTZ64 :
                          (strcmp(name, "popcnt64") == 0) ? P0_POPCNT64 :
                          (strcmp(name, "bswap32") == 0) ? P0_BSWAP32 : P0_BSWAP64;
                res = p0_new_vreg(b->fn, false);
                p0_emit(b->fn, p0_mk(op, res, a0, -1, 0, 0));
            } else if (strcmp(name, "add32") == 0 || strcmp(name, "sub32") == 0) {
                int32_t a0 = p0b_expr(b);
                if (c->cur.kind != UTOK_COMMA) { P0B_ABORT(b); b->depth--; return -1; }
                next_tok(c);
                int32_t a1 = p0b_expr(b);
                if (c->cur.kind != UTOK_RPAREN) { P0B_ABORT(b); b->depth--; return -1; }
                next_tok(c);
                res = p0_new_vreg(b->fn, false);
                p0_emit(b->fn, p0_mk(name[0] == 'a' ? P0_ADD32 : P0_SUB32, res, a0, a1, 0, 0));
            } else if (strcmp(name, "not32") == 0) {
                int32_t a0 = p0b_expr(b);
                if (c->cur.kind != UTOK_RPAREN) { P0B_ABORT(b); b->depth--; return -1; }
                next_tok(c);
                res = p0_new_vreg(b->fn, false);
                p0_emit(b->fn, p0_mk(P0_NOT32, res, a0, -1, 0, 0));
            } else if (strcmp(name, "ult") == 0 || strcmp(name, "ule") == 0 ||
                       strcmp(name, "ugt") == 0 || strcmp(name, "uge") == 0) {
                int32_t a0 = p0b_expr(b);
                if (c->cur.kind != UTOK_COMMA) { P0B_ABORT(b); b->depth--; return -1; }
                next_tok(c);
                int32_t a1 = p0b_expr(b);
                if (c->cur.kind != UTOK_RPAREN) { P0B_ABORT(b); b->depth--; return -1; }
                next_tok(c);
                P0CmpOp cc = (name[1] == 'l' && name[2] == 't') ? P0_CC_ULT :
                             (name[1] == 'l' && name[2] == 'e') ? P0_CC_ULE :
                             (name[1] == 'g' && name[2] == 't') ? P0_CC_UGT : P0_CC_UGE;
                res = p0_new_vreg(b->fn, false);
                p0_emit(b->fn, p0_mk(P0_CMP, res, a0, a1, 0, (int32_t)cc));
            } else if (strcmp(name, "select") == 0) {
                int32_t cond = p0b_expr(b);
                if (c->cur.kind != UTOK_COMMA) { P0B_ABORT(b); b->depth--; return -1; }
                next_tok(c);
                int arms_begin = b->fn->inst_count;
                int32_t vt = p0b_expr(b);
                if (c->cur.kind != UTOK_COMMA) { P0B_ABORT(b); b->depth--; return -1; }
                next_tok(c);
                int false_arm_begin = b->fn->inst_count;
                int32_t vf = p0b_expr(b);
                if (c->cur.kind != UTOK_RPAREN) { P0B_ABORT(b); b->depth--; return -1; }
                next_tok(c);
                if (p0b_insts_speculatable(b->fn, arms_begin, b->fn->inst_count)) {
                    res = p0_new_vreg(b->fn, false);
                    P0Inst sel = p0_mk(P0_SELECT, res, cond, vt, 0, 0);
                    sel.src2 = vf;
                    p0_emit(b->fn, sel);
                } else {
                    res = p0b_select_as_branch(b, cond, arms_begin, false_arm_begin, vt, vf);
                    if (res < 0) { P0B_ABORT(b); b->depth--; return -1; }
                }
            } else if (strcmp(name, "f32_add") == 0 || strcmp(name, "f32_sub") == 0 ||
                       strcmp(name, "f32_mul") == 0 || strcmp(name, "f32_div") == 0 ||
                       strcmp(name, "f32_min") == 0 || strcmp(name, "f32_max") == 0 ||
                       strcmp(name, "f32_lt") == 0  || strcmp(name, "f32_gt") == 0) {
                if (c->no_sse && !b->fn->is_gpu) { P0B_ABORT(b); b->depth--; return -1; }
                int32_t a0 = p0b_expr_as_kind(b, VK_F32);
                if (c->cur.kind != UTOK_COMMA) { P0B_ABORT(b); b->depth--; return -1; }
                next_tok(c);
                int32_t a1 = p0b_expr_as_kind(b, VK_F32);
                if (c->cur.kind != UTOK_RPAREN) { P0B_ABORT(b); b->depth--; return -1; }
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
                if (b->fn->is_safe) { P0B_ABORT(b); b->depth--; return -1; }
                if (c->cur.kind != UTOK_IDENT) { P0B_ABORT(b); b->depth--; return -1; }
                char kname[64];
                copy_str64(kname, c->cur.text);
                next_tok(c);
                /* A wrong target or argument count is reported by the direct path */
                const UUserFn *kernel = find_user_fn(c, kname);
                if (!kernel || !kernel->is_gpu) { P0B_ABORT(b); b->depth--; return -1; }
                int kfidx = find_or_add_func(c, kname, true);
                int32_t packed_v[23]; /* 7 dims/smem + up to 16 kernel args */
                int nvals = 0;
                while (c->cur.kind == UTOK_COMMA && !b->abort) {
                    next_tok(c);
                    if (nvals >= 23) { P0B_ABORT(b); b->depth--; return -1; }
                    UValKind wanted = (nvals >= 7 && nvals - 7 < 16) ? kernel->param_kinds[nvals - 7] : VK_RAW;
                    packed_v[nvals++] = p0b_expr_as_kind(b, wanted);
                }
                if (c->cur.kind != UTOK_RPAREN || nvals < 7 || nvals - 7 != kernel->param_count) {
                    P0B_ABORT(b); b->depth--; return -1;
                }
                next_tok(c);
                int nargs = nvals - 7;
                if (!p0b_reserve_stack(b, (int64_t)nvals * 8)) { P0B_ABORT(b); b->depth--; return -1; }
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
                if (c->cur.kind != UTOK_RPAREN) { P0B_ABORT(b); b->depth--; return -1; }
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
                if (c->cur.kind != UTOK_RPAREN) { P0B_ABORT(b); b->depth--; return -1; }
                next_tok(c);
                p0_emit(b->fn, p0_mk(P0_GPU_CP_ASYNC, -1, -1, -1, 0, (name[9] == 'c') ? 4 : 6));
                res = p0_new_vreg(b->fn, false);
                p0_emit(b->fn, p0_mk(P0_CONST, res, -1, -1, 0, 0));
            } else if (b->fn->is_gpu && strcmp(name, "cp_async_wait") == 0) {
                if (c->cur.kind != UTOK_INT) { P0B_ABORT(b); b->depth--; return -1; }
                int64_t nwait = c->cur.ival;
                next_tok(c);
                if (c->cur.kind != UTOK_RPAREN) { P0B_ABORT(b); b->depth--; return -1; }
                next_tok(c);
                p0_emit(b->fn, p0_mk(P0_GPU_CP_ASYNC, -1, -1, -1, nwait, 5));
                res = p0_new_vreg(b->fn, false);
                p0_emit(b->fn, p0_mk(P0_CONST, res, -1, -1, 0, 0));
            } else if (b->fn->is_gpu && (strcmp(name, "bar_sync") == 0 || strcmp(name, "bar_warp_sync") == 0)) {
                int32_t a0 = p0b_expr(b);
                if (c->cur.kind != UTOK_RPAREN) { P0B_ABORT(b); b->depth--; return -1; }
                next_tok(c);
                p0_emit(b->fn, p0_mk(P0_GPU_BAR, -1, a0, -1, 0, (name[4] == 'w') ? 1 : 0));
                res = p0_new_vreg(b->fn, false);
                p0_emit(b->fn, p0_mk(P0_CONST, res, -1, -1, 0, 0));
            } else if (b->fn->is_gpu && (
                       strcmp(name, "smem_load8") == 0 || strcmp(name, "smem_load16") == 0 ||
                       strcmp(name, "smem_load32") == 0 || strcmp(name, "smem_load64") == 0)) {
                int32_t a0 = p0b_expr(b);
                if (c->cur.kind != UTOK_RPAREN) { P0B_ABORT(b); b->depth--; return -1; }
                next_tok(c);
                int sz = (name[9] == '8') ? 1 : (name[9] == '1') ? 2 : (name[9] == '3') ? 4 : 8;
                res = p0_new_vreg(b->fn, false);
                p0_emit(b->fn, p0_mk(P0_GPU_SMEM_LD, res, a0, -1, 0, sz));
            } else if (b->fn->is_gpu && (
                       strcmp(name, "smem_store8") == 0 || strcmp(name, "smem_store16") == 0 ||
                       strcmp(name, "smem_store32") == 0 || strcmp(name, "smem_store64") == 0)) {
                int32_t a0 = p0b_expr(b);
                if (c->cur.kind != UTOK_COMMA) { P0B_ABORT(b); b->depth--; return -1; }
                next_tok(c);
                int32_t a1 = p0b_expr(b);
                if (c->cur.kind != UTOK_RPAREN) { P0B_ABORT(b); b->depth--; return -1; }
                next_tok(c);
                int sz = (name[10] == '8') ? 1 : (name[10] == '1') ? 2 : (name[10] == '3') ? 4 : 8;
                p0_emit(b->fn, p0_mk(P0_GPU_SMEM_ST, -1, a0, a1, 0, sz));
                res = p0_new_vreg(b->fn, false);
                p0_emit(b->fn, p0_mk(P0_CONST, res, -1, -1, 0, 0));
            } else if (b->fn->is_gpu && (
                       strcmp(name, "ld_global_v4") == 0 || strcmp(name, "smem_load_v4") == 0 ||
                       strcmp(name, "st_global_v4") == 0 || strcmp(name, "smem_store_v4") == 0)) {
                int32_t a0 = p0b_expr(b);
                if (c->cur.kind != UTOK_COMMA) { P0B_ABORT(b); b->depth--; return -1; }
                next_tok(c);
                int32_t a1 = p0b_expr(b);
                if (c->cur.kind != UTOK_RPAREN) { P0B_ABORT(b); b->depth--; return -1; }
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
                if (c->cur.kind != UTOK_COMMA) { P0B_ABORT(b); b->depth--; return -1; }
                next_tok(c);
                int32_t a1 = p0b_expr(b);
                if (c->cur.kind != UTOK_RPAREN) { P0B_ABORT(b); b->depth--; return -1; }
                next_tok(c);
                int mode = (strcmp(name, "cp_async_ca_16") == 0) ? 0 : (strcmp(name, "cp_async_cg_16") == 0) ? 1 : 3;
                p0_emit(b->fn, p0_mk(P0_GPU_CP_ASYNC, -1, a0, a1, 0, mode));
                res = p0_new_vreg(b->fn, false);
                p0_emit(b->fn, p0_mk(P0_CONST, res, -1, -1, 0, 0));
            } else if (b->fn->is_gpu && strcmp(name, "cp_async_cg_16_z") == 0) {
                int32_t a0 = p0b_expr(b);
                if (c->cur.kind != UTOK_COMMA) { P0B_ABORT(b); b->depth--; return -1; }
                next_tok(c);
                int32_t a1 = p0b_expr(b);
                if (c->cur.kind != UTOK_COMMA) { P0B_ABORT(b); b->depth--; return -1; }
                next_tok(c);
                int32_t a2 = p0b_expr(b);
                if (c->cur.kind != UTOK_RPAREN) { P0B_ABORT(b); b->depth--; return -1; }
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
                if (c->cur.kind != UTOK_COMMA) { P0B_ABORT(b); b->depth--; return -1; }
                next_tok(c);
                int32_t a1 = p0b_expr(b);
                if (c->cur.kind != UTOK_RPAREN) { P0B_ABORT(b); b->depth--; return -1; }
                next_tok(c);
                int mode = (name[5] == 'b') ? 0 : (name[5] == 'd') ? 1 : (name[5] == 'u') ? 2 : 3;
                res = p0_new_vreg(b->fn, false);
                p0_emit(b->fn, p0_mk(P0_GPU_SHFL, res, a0, a1, 0, mode));
            } else if (b->fn->is_gpu && (
                       strcmp(name, "ballot_sync") == 0 ||
                       strcmp(name, "warp_vote_all") == 0 || strcmp(name, "warp_vote_any") == 0)) {
                int32_t a0 = p0b_expr(b);
                if (c->cur.kind != UTOK_COMMA) { P0B_ABORT(b); b->depth--; return -1; }
                next_tok(c);
                int32_t a1 = p0b_expr(b);
                if (c->cur.kind != UTOK_RPAREN) { P0B_ABORT(b); b->depth--; return -1; }
                next_tok(c);
                int vmode = (strcmp(name, "ballot_sync") == 0) ? 0 :
                            (strcmp(name, "warp_vote_all") == 0) ? 1 : 2;
                res = p0_new_vreg(b->fn, false);
                p0_emit(b->fn, p0_mk(P0_GPU_BALLOT, res, a0, a1, 0, vmode));
            } else if (b->fn->is_gpu && (
                       strcmp(name, "membar_cta") == 0 || strcmp(name, "membar_gl") == 0 ||
                       strcmp(name, "membar_sys") == 0)) {
                if (c->cur.kind != UTOK_RPAREN) { P0B_ABORT(b); b->depth--; return -1; }
                next_tok(c);
                int mm = (name[7] == 'c') ? 2 : (name[7] == 'g') ? 3 : 4;
                p0_emit(b->fn, p0_mk(P0_GPU_BAR, -1, -1, -1, 0, mm));
                res = p0_new_vreg(b->fn, false);
                p0_emit(b->fn, p0_mk(P0_CONST, res, -1, -1, 0, 0));
            } else if (b->fn->is_gpu && (
                       strcmp(name, "ld_global_nc_u32") == 0 || strcmp(name, "ld_global_nc_u64") == 0 ||
                       strcmp(name, "ld_global_ca_u32") == 0 || strcmp(name, "ld_global_cs_u32") == 0)) {
                int32_t a0 = p0b_expr(b);
                if (c->cur.kind != UTOK_RPAREN) { P0B_ABORT(b); b->depth--; return -1; }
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
                if (c->cur.kind != UTOK_COMMA) { P0B_ABORT(b); b->depth--; return -1; }
                next_tok(c);
                int32_t a1 = p0b_expr(b);
                if (c->cur.kind != UTOK_RPAREN) { P0B_ABORT(b); b->depth--; return -1; }
                next_tok(c);
                int fk = (strcmp(name, "f64_add") == 0) ? 0 : (strcmp(name, "f64_sub") == 0) ? 1 :
                         (strcmp(name, "f64_mul") == 0) ? 2 : (strcmp(name, "f64_div") == 0) ? 3 :
                         (strcmp(name, "f64_min") == 0) ? 4 : 5;
                res = p0_new_vreg(b->fn, false);
                p0_emit(b->fn, p0_mk(P0_GPU_F64, res, a0, a1, 0, fk));
            } else if (b->fn->is_gpu && strcmp(name, "f64_fma") == 0) {
                int32_t a0 = p0b_expr(b);
                if (c->cur.kind != UTOK_COMMA) { P0B_ABORT(b); b->depth--; return -1; }
                next_tok(c);
                int32_t a1 = p0b_expr(b);
                if (c->cur.kind != UTOK_COMMA) { P0B_ABORT(b); b->depth--; return -1; }
                next_tok(c);
                int32_t a2 = p0b_expr(b);
                if (c->cur.kind != UTOK_RPAREN) { P0B_ABORT(b); b->depth--; return -1; }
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
                if (c->cur.kind != UTOK_RPAREN) { P0B_ABORT(b); b->depth--; return -1; }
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
                if (c->cur.kind != UTOK_COMMA) { P0B_ABORT(b); b->depth--; return -1; }
                next_tok(c);
                int32_t a1 = p0b_expr(b);
                if (c->cur.kind != UTOK_RPAREN) { P0B_ABORT(b); b->depth--; return -1; }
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
                if (c->cur.kind != UTOK_COMMA) { P0B_ABORT(b); b->depth--; return -1; }
                next_tok(c);
                int32_t a1 = p0b_expr(b);
                if (c->cur.kind != UTOK_COMMA) { P0B_ABORT(b); b->depth--; return -1; }
                next_tok(c);
                int32_t a2 = p0b_expr(b);
                if (c->cur.kind != UTOK_RPAREN) { P0B_ABORT(b); b->depth--; return -1; }
                next_tok(c);
                int ck = (strcmp(name, "atomic_cas_u32") == 0) ? 2 :
                         (strcmp(name, "atomic_cas_u64") == 0) ? 10 : 16;
                res = p0_new_vreg(b->fn, false);
                P0Inst ai = p0_mk(P0_GPU_ATOMIC, res, a0, a1, 0, ck);
                ai.src2 = a2;
                p0_emit(b->fn, ai);
            } else if (b->fn->is_gpu && strcmp(name, "f32_fma") == 0) {
                int32_t a0 = p0b_expr(b);
                if (c->cur.kind != UTOK_COMMA) { P0B_ABORT(b); b->depth--; return -1; }
                next_tok(c);
                int32_t a1 = p0b_expr(b);
                if (c->cur.kind != UTOK_COMMA) { P0B_ABORT(b); b->depth--; return -1; }
                next_tok(c);
                int32_t a2 = p0b_expr(b);
                if (c->cur.kind != UTOK_RPAREN) { P0B_ABORT(b); b->depth--; return -1; }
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
                if (c->cur.kind != UTOK_RPAREN) { P0B_ABORT(b); b->depth--; return -1; }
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
                if (c->cur.kind != UTOK_RPAREN) { P0B_ABORT(b); b->depth--; return -1; }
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
                if (c->cur.kind != UTOK_COMMA) { P0B_ABORT(b); b->depth--; return -1; }
                next_tok(c);
                int32_t a1 = p0b_expr(b);
                if (c->cur.kind != UTOK_RPAREN) { P0B_ABORT(b); b->depth--; return -1; }
                next_tok(c);
                int kind = (strcmp(name, "cvt_f32x2_to_bf16x2") == 0) ? 2 :
                           (strcmp(name, "cvt_f32x2_to_fp8x2") == 0)  ? 3 : 6;
                res = p0_new_vreg(b->fn, false);
                p0_emit(b->fn, p0_mk(P0_GPU_CVT, res, a0, a1, 0, kind));
            } else if (b->fn->is_gpu && (
                       strcmp(name, "ldmatrix_x4") == 0 || strcmp(name, "ldmatrix_x4_trans") == 0 ||
                       strcmp(name, "ldmatrix_x2") == 0 || strcmp(name, "ldmatrix_x2_trans") == 0)) {
                int32_t a0 = p0b_expr(b);
                if (c->cur.kind != UTOK_COMMA) { P0B_ABORT(b); b->depth--; return -1; }
                next_tok(c);
                int32_t a1 = p0b_expr(b);
                if (c->cur.kind != UTOK_RPAREN) { P0B_ABORT(b); b->depth--; return -1; }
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
                        if (c->cur.kind != UTOK_COMMA) { P0B_ABORT(b); b->depth--; return -1; }
                        next_tok(c);
                    }
                    args4[k] = p0b_expr(b);
                }
                if (c->cur.kind != UTOK_RPAREN) { P0B_ABORT(b); b->depth--; return -1; }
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
                if (c->cur.kind != UTOK_COMMA) { P0B_ABORT(b); b->depth--; return -1; }
                next_tok(c);
                int32_t a1 = p0b_expr(b);
                if (c->cur.kind != UTOK_RPAREN) { P0B_ABORT(b); b->depth--; return -1; }
                next_tok(c);
                P0Op op = (strcmp(name, "umulh64") == 0) ? P0_UMULH64 :
                          (strcmp(name, "smulh64") == 0) ? P0_SMULH64 :
                          (strcmp(name, "udiv64") == 0)  ? P0_UDIV : P0_UREM;
                res = p0_new_vreg(b->fn, false);
                p0_emit(b->fn, p0_mk(op, res, a0, a1, 0, 0));
            } else if (!b->fn->is_gpu && strcmp(name, "f32_abs") == 0) {
                int32_t a0 = p0b_expr_as_kind(b, VK_F32);
                if (c->cur.kind != UTOK_RPAREN) { P0B_ABORT(b); b->depth--; return -1; }
                next_tok(c);
                res = p0_new_vreg(b->fn, false);
                p0_emit(b->fn, p0_mk(P0_F32_ABS, res, a0, -1, 0, 0));
            } else if (!b->fn->is_gpu && !c->no_sse && (
                       strcmp(name, "f32x8_sqrt") == 0 || strcmp(name, "f32x8_hsum") == 0 ||
                       strcmp(name, "f32x8_movemask") == 0 || strcmp(name, "f64x4_sqrt") == 0 ||
                       strcmp(name, "f32x8_from_i32x8") == 0 || strcmp(name, "i32x8_from_f32x8") == 0 ||
                       strcmp(name, "u8x16_to_i16x16") == 0 || strcmp(name, "aesimc") == 0)) {
                int32_t a0 = p0b_expr(b);
                if (c->cur.kind != UTOK_RPAREN) { P0B_ABORT(b); b->depth--; return -1; }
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
                if (c->cur.kind != UTOK_COMMA) { P0B_ABORT(b); b->depth--; return -1; }
                next_tok(c);
                int32_t a1 = p0b_expr(b);
                if (c->cur.kind != UTOK_RPAREN) { P0B_ABORT(b); b->depth--; return -1; }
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
                if (c->cur.kind != UTOK_COMMA) { P0B_ABORT(b); b->depth--; return -1; }
                next_tok(c);
                if (c->cur.kind != UTOK_INT) { P0B_ABORT(b); b->depth--; return -1; }
                int64_t imm = c->cur.ival;
                next_tok(c);
                if (c->cur.kind != UTOK_RPAREN) { P0B_ABORT(b); b->depth--; return -1; }
                next_tok(c);
                int aux = (name[6] == 's') ? 0 : (name[6] == 'l') ? 1 : 2;
                res = p0_new_vreg(b->fn, false);
                p0_emit(b->fn, p0_mk(P0_VI32_SHIFT_IMM, res, a0, -1, imm, aux));
            } else if (!b->fn->is_gpu && !c->no_sse && (
                       strcmp(name, "f32x8_blendv") == 0 || strcmp(name, "f64x4_fma") == 0 ||
                       strcmp(name, "sha256rnds2") == 0)) {
                int32_t a0 = p0b_expr(b);
                if (c->cur.kind != UTOK_COMMA) { P0B_ABORT(b); b->depth--; return -1; }
                next_tok(c);
                int32_t a1 = p0b_expr(b);
                if (c->cur.kind != UTOK_COMMA) { P0B_ABORT(b); b->depth--; return -1; }
                next_tok(c);
                int32_t a2 = p0b_expr(b);
                if (c->cur.kind != UTOK_RPAREN) { P0B_ABORT(b); b->depth--; return -1; }
                next_tok(c);
                res = p0_new_vreg(b->fn, false);
                P0Inst bi = (strcmp(name, "f32x8_blendv") == 0) ? p0_mk(P0_VF32_BLENDV, res, a0, a1, 0, 0) :
                            (strcmp(name, "f64x4_fma") == 0)    ? p0_mk(P0_VF64_FMADD, res, a2, a0, 0, 0) :
                                                                  p0_mk(P0_VSHA256, res, a0, a1, 0, 2);
                bi.src2 = (strcmp(name, "f64x4_fma") == 0) ? a1 : a2;
                p0_emit(b->fn, bi);
            } else if (!b->fn->is_gpu && !c->no_sse && strcmp(name, "pclmulqdq") == 0) {
                int32_t a0 = p0b_expr(b);
                if (c->cur.kind != UTOK_COMMA) { P0B_ABORT(b); b->depth--; return -1; }
                next_tok(c);
                int32_t a1 = p0b_expr(b);
                if (c->cur.kind != UTOK_COMMA) { P0B_ABORT(b); b->depth--; return -1; }
                next_tok(c);
                if (c->cur.kind != UTOK_INT) { P0B_ABORT(b); b->depth--; return -1; }
                int64_t imm = c->cur.ival;
                next_tok(c);
                if (c->cur.kind != UTOK_RPAREN) { P0B_ABORT(b); b->depth--; return -1; }
                next_tok(c);
                res = p0_new_vreg(b->fn, false);
                p0_emit(b->fn, p0_mk(P0_VPCLMUL, res, a0, a1, imm, 0));
            } else if (!b->fn->is_gpu && !c->no_sse && (
                       strcmp(name, "simd_copy16") == 0 || strcmp(name, "simd_copy32") == 0 ||
                       strcmp(name, "simd_cmpeq_u8x32_mask") == 0 || strcmp(name, "simd_cmpgt_i8x32_mask") == 0 ||
                       strcmp(name, "simd_cmpeq_u8x32_mem_mask") == 0 || strcmp(name, "simd_cmpneq_u8x32_mask") == 0)) {
                if (b->fn->is_safe) { P0B_ABORT(b); b->depth--; return -1; }
                int32_t a0 = p0b_expr(b);
                if (c->cur.kind != UTOK_COMMA) { P0B_ABORT(b); b->depth--; return -1; }
                next_tok(c);
                int32_t a1 = p0b_expr(b);
                if (c->cur.kind != UTOK_RPAREN) { P0B_ABORT(b); b->depth--; return -1; }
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
                if (is_ld && b->fn->is_safe) { P0B_ABORT(b); b->depth--; return -1; }
                int32_t a0 = (strcmp(name, "f32x8_splat") == 0) ? p0b_expr_as_kind(b, VK_F32) :
                             (strcmp(name, "f64x4_splat") == 0) ? p0b_expr_as_kind(b, VK_F64) : p0b_expr(b);
                if (c->cur.kind != UTOK_RPAREN) { P0B_ABORT(b); b->depth--; return -1; }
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
                if (b->fn->is_safe) { P0B_ABORT(b); b->depth--; return -1; }
                int32_t ptr = p0b_expr(b);
                if (c->cur.kind != UTOK_COMMA) { P0B_ABORT(b); b->depth--; return -1; }
                next_tok(c);
                int32_t val = p0b_expr(b);
                if (c->cur.kind != UTOK_RPAREN) { P0B_ABORT(b); b->depth--; return -1; }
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
                if (c->cur.kind != UTOK_COMMA) { P0B_ABORT(b); b->depth--; return -1; }
                next_tok(c);
                int32_t a1 = p0b_expr(b);
                if (c->cur.kind != UTOK_RPAREN) { P0B_ABORT(b); b->depth--; return -1; }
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
                if (c->cur.kind != UTOK_COMMA) { P0B_ABORT(b); b->depth--; return -1; }
                next_tok(c);
                int32_t a1 = p0b_expr(b);
                if (c->cur.kind != UTOK_COMMA) { P0B_ABORT(b); b->depth--; return -1; }
                next_tok(c);
                int32_t a2 = p0b_expr(b);
                if (c->cur.kind != UTOK_RPAREN) { P0B_ABORT(b); b->depth--; return -1; }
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
                if (c->cur.kind != UTOK_COMMA) { P0B_ABORT(b); b->depth--; return -1; }
                next_tok(c);
                if (c->cur.kind != UTOK_INT) { P0B_ABORT(b); b->depth--; return -1; }
                int64_t imm = c->cur.ival;
                next_tok(c);
                if (c->cur.kind != UTOK_RPAREN) { P0B_ABORT(b); b->depth--; return -1; }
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
                if (c->no_sse && !b->fn->is_gpu && name[4] != 'n') { P0B_ABORT(b); b->depth--; return -1; }
                bool takes_int = strcmp(name, "f32_from_int") == 0;
                int32_t a0 = takes_int ? p0b_expr(b) : p0b_expr_as_kind(b, VK_F32);
                if (c->cur.kind != UTOK_RPAREN) { P0B_ABORT(b); b->depth--; return -1; }
                next_tok(c);
                P0Op op = (strcmp(name, "f32_neg") == 0) ? P0_F32_NEG :
                          (strcmp(name, "f32_from_int") == 0) ? P0_F32_FROM_INT :
                          (strcmp(name, "f32_to_int") == 0) ? P0_F32_TO_INT : P0_F32_SQRT;
                res = p0_new_vreg(b->fn, false);
                p0_emit(b->fn, p0_mk(op, res, a0, -1, 0, 0));
            } else if (strcmp(name, "bswap16") == 0) {
                int32_t a0 = p0b_expr(b);
                if (c->cur.kind != UTOK_RPAREN) { P0B_ABORT(b); b->depth--; return -1; }
                next_tok(c);
                res = p0_new_vreg(b->fn, false);
                p0_emit(b->fn, p0_mk(P0_BSWAP16, res, a0, -1, 0, 0));
            } else if (strcmp(name, "sizeof") == 0) {
                if (c->cur.kind != UTOK_IDENT) { P0B_ABORT(b); b->depth--; return -1; }
                int sidx = find_struct(c, c->cur.text);
                if (sidx < 0) { P0B_ABORT(b); b->depth--; return -1; }
                next_tok(c);
                if (c->cur.kind != UTOK_RPAREN) { P0B_ABORT(b); b->depth--; return -1; }
                next_tok(c);
                res = p0_new_vreg(b->fn, false);
                p0_emit(b->fn, p0_mk(P0_CONST, res, -1, -1, c->structs[sidx].total_size, 0));
            } else if (strcmp(name, "offsetof") == 0) {
                if (c->cur.kind != UTOK_IDENT) { P0B_ABORT(b); b->depth--; return -1; }
                int sidx = find_struct(c, c->cur.text);
                if (sidx < 0) { P0B_ABORT(b); b->depth--; return -1; }
                next_tok(c);
                if (c->cur.kind != UTOK_COMMA) { P0B_ABORT(b); b->depth--; return -1; }
                next_tok(c);
                if (c->cur.kind != UTOK_IDENT) { P0B_ABORT(b); b->depth--; return -1; }
                int fidx = find_struct_field(&c->structs[sidx], c->cur.text);
                if (fidx < 0) { P0B_ABORT(b); b->depth--; return -1; }
                next_tok(c);
                if (c->cur.kind != UTOK_RPAREN) { P0B_ABORT(b); b->depth--; return -1; }
                next_tok(c);
                res = p0_new_vreg(b->fn, false);
                p0_emit(b->fn, p0_mk(P0_CONST, res, -1, -1, c->structs[sidx].fields[fidx].offset, 0));
            } else if (strcmp(name, "spirv_ptr") == 0 || strcmp(name, "spirv_len") == 0 ||
                       strcmp(name, "shader_ptr") == 0 || strcmp(name, "shader_len") == 0) {
                bool is_len = (strstr(name, "_len") != NULL);
                if (c->cur.kind != UTOK_IDENT) { P0B_ABORT(b); b->depth--; return -1; }
                char sym[64];
                if (strlen(c->cur.text) + 14 >= sizeof(sym)) { P0B_ABORT(b); b->depth--; return -1; }
                snprintf(sym, sizeof(sym), "%s%s", is_len ? "__lat_spv_len_" : "__lat_spv_ptr_", c->cur.text);
                next_tok(c);
                if (c->cur.kind != UTOK_RPAREN) { P0B_ABORT(b); b->depth--; return -1; }
                next_tok(c);
                int fidx = find_or_add_func(c, sym, true);
                P0Inst call = p0_mk(P0_CALL, -1, -1, -1, 0, fidx);
                res = p0_new_vreg(b->fn, false);
                call.dst = res;
                p0_emit(b->fn, call);
                b->fn->has_calls = true;
            } else if (strcmp(name, "fn_addr") == 0) {
                if (c->cur.kind != UTOK_IDENT || b->fn->is_gpu) { P0B_ABORT(b); b->depth--; return -1; }
                char fname[64];
                copy_str64(fname, c->cur.text);
                next_tok(c);
                if (c->cur.kind != UTOK_RPAREN) { P0B_ABORT(b); b->depth--; return -1; }
                next_tok(c);
                int fidx = find_or_add_func(c, fname, true);
                res = p0_new_vreg(b->fn, false);
                /* as emit_symbol_addr_rax: through the GOT when the symbol may be in another module */
                p0_emit(b->fn, p0_mk(symbol_addr_via_got(c) ? P0_LEA_GOT : P0_LEA_SYM, res, -1, -1, 0, fidx));
            } else if (p0b_intrinsic_of_name(name) != P0_INTRIN_NONE) {
                /* Atomics, fences, pause, prefetch: an inline-expanded intrinsic call
                 * (p0_ir.h), which every pass treats as a memory barrier */
                P0Intrin k = p0b_intrinsic_of_name(name);
                bool needs_unsafe = k != P0_INTRIN_PAUSE && k != P0_INTRIN_PREFETCH && k != P0_INTRIN_MFENCE &&
                                    k != P0_INTRIN_COMPILER_FENCE && k != P0_INTRIN_UDIV && k != P0_INTRIN_UREM &&
                                    k != P0_INTRIN_PEXT && k != P0_INTRIN_BZHI && k != P0_INTRIN_SYSCALL;
                /* @safe and @gpu rules, and syscalls off Linux, are reported by the direct path */
                if (b->fn->is_gpu || (b->fn->is_safe && needs_unsafe) ||
                    (k == P0_INTRIN_SYSCALL && (c->win64 || c->macos))) { P0B_ABORT(b); b->depth--; return -1; }
                /* operand count; call_fn takes the function pointer and up to 6 arguments */
                int want = (k == P0_INTRIN_CAS64 || k == P0_INTRIN_CAS32) ? 3 :
                           (k == P0_INTRIN_PREFETCH) ? 1 :
                           (k == P0_INTRIN_SYSCALL) ? syscall_intrinsic_arity(name) + 1 :
                           (k == P0_INTRIN_CALL_PTR) ? -1 :
                           (k == P0_INTRIN_MFENCE || k == P0_INTRIN_PAUSE || k == P0_INTRIN_COMPILER_FENCE) ? 0 : 2;
                P0Inst call = p0_mk(P0_CALL, -1, -1, -1, 0, p0_intrinsic_fidx(k));
                int na = 0;
                while (c->cur.kind != UTOK_RPAREN && c->cur.kind != UTOK_EOF && !b->abort) {
                    if (na >= 7) { P0B_ABORT(b); b->depth--; return -1; }
                    call.call_args[na++] = p0b_expr_as_kind(b, VK_RAW);
                    if (c->cur.kind == UTOK_COMMA) next_tok(c);
                    else if (c->cur.kind != UTOK_RPAREN) P0B_ABORT(b);
                }
                if (b->abort || c->cur.kind != UTOK_RPAREN || (want >= 0 ? na != want : na < 1)) { P0B_ABORT(b); b->depth--; return -1; }
                next_tok(c);
                call.imm = na;
                res = p0_new_vreg(b->fn, false);
                if (k == P0_INTRIN_CALL_PTR) b->fn->has_calls = true; /* a real call */
                if (want != 0 && k != P0_INTRIN_PREFETCH) {
                    call.dst = res; /* the result: old value, quotient, syscall or call return */
                    p0_emit(b->fn, call);
                } else {
                    /* fences, pause, prefetch: no result register; the expression's value is 0 */
                    p0_emit(b->fn, call);
                    p0_emit(b->fn, p0_mk(P0_CONST, res, -1, -1, 0, 0));
                }
            } else if (strcmp(name, "assert") == 0 || strcmp(name, "call_fn") == 0 ||
                       strcmp(name, "fn_addr") == 0 || strcmp(name, "va_arg") == 0 ||
                       strcmp(name, "udiv") == 0 || strcmp(name, "umod") == 0 ||
                       syscall_intrinsic_arity(name) >= 0 || /* (libc's `syscall` is an ordinary call) */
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
                P0B_ABORT(b); b->depth--; return -1;
            } else {
            ordinary_call:;
                /* Host code reaches a @gpu fn only through gpu_launch; the direct path reports it */
                if (user_fn && user_fn->is_gpu && !b->fn->is_gpu) { P0B_ABORT(b); b->depth--; return -1; }
                /* @safe cannot call @system; the direct path reports it */
                if (b->fn->is_safe && user_fn && user_fn->is_system) { P0B_ABORT(b); b->depth--; return -1; }
                /* ... nor raw-pointer algebraic builtins (gather, fill, ...); the direct path reports it */
                if (b->fn->is_safe && !user_fn && raw_buffer_builtin(name)) { P0B_ABORT(b); b->depth--; return -1; }
                /* Direct function call (up to 8 i64 args) */
                int fidx = find_or_add_func(c, name, true);
                c->func_sigs[fidx].called = true;
                if (b->fn->is_safe) note_call_from_safe_fn(c, fidx);
                /* Copy: argument expressions may add funcs and realloc func_sigs */
                const UFuncSig sig_copy = c->func_sigs[fidx];
                const UFuncSig *sig = &sig_copy;
                if (!p0b_sig_is_plain_int(sig)) { P0B_ABORT(b); b->depth--; return -1; }
                P0Inst call = p0_mk(P0_CALL, -1, -1, -1, 0, fidx);
                int na = 0;
                while (c->cur.kind != UTOK_RPAREN && c->cur.kind != UTOK_EOF && !b->abort) {
                    if (na >= P0_MAX_CALL_ARGS) { P0B_ABORT(b); b->depth--; return -1; }
                    /* Only the direct path passes a variadic float in XMM */
                    if (sig->is_variadic && na >= sig->param_count) {
                        UValKind kind = peek_expr_kind(c);
                        if (kind == VK_F32 || kind == VK_F64) { P0B_ABORT(b); b->depth--; return -1; }
                    }
                    /* @safe struct arguments: the direct path accepts more forms and reports errors */
                    if (b->fn->is_safe && user_fn && na < 16 && user_fn->param_struct[na][0] &&
                        !p0b_at_lone_struct_loc(b, user_fn->param_struct[na])) {
                        P0B_ABORT(b); b->depth--; return -1;
                    }
                    UValKind wanted = (user_fn && na < 16) ? user_fn->param_kinds[na] : VK_RAW;
                    call.call_args[na++] = p0b_expr_as_kind(b, wanted);
                    if (c->cur.kind == UTOK_COMMA) next_tok(c);
                    else if (c->cur.kind != UTOK_RPAREN) P0B_ABORT(b); /* the direct path reports it */
                }
                if (c->cur.kind != UTOK_RPAREN) { P0B_ABORT(b); b->depth--; return -1; }
                /* Let the direct path report the arity error */
                if ((sig->has_sig && ((!sig->is_variadic && na != sig->param_count) ||
                                      (sig->is_variadic && na < sig->param_count))) ||
                    (user_fn && na != user_fn->param_count) ||
                    (sig->fused_kernel > 0 && na != c->fused_kernels[sig->fused_kernel - 1].nargs)) {
                    P0B_ABORT(b); b->depth--; return -1;
                }
                next_tok(c);
                call.imm = na;
                call.call_fixed_args = user_fn != NULL || (sig->has_sig && !sig->is_variadic);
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
                        if (c->globals[gidx].is_tls)
                            p0_emit(b->fn, p0_mk(P0_LEA_TLS, res, -1, -1, 0, LAT_TLS_SYM(c->globals[gidx].tls_index)));
                        else
                            p0_emit(b->fn, p0_mk(P0_LEA_SYM, res, -1, -1, (int64_t)c->globals[gidx].offset,
                                                 c->globals[gidx].is_rodata ? -1 : -2));
                        cur_sidx = c->globals[gidx].struct_idx;
                        cur_esz = c->globals[gidx].elem_size > 0 ? c->globals[gidx].elem_size : 8;
                        cur_alen = c->globals[gidx].arr_len;
                    } else {
                        P0B_ABORT(b); b->depth--; return -1;
                    }
                }
            }
        }
    } else {
        P0B_ABORT(b); b->depth--; return -1;
    }

    /* Postfix: ->field and [idx] */
    while (!b->abort && (c->cur.kind == UTOK_ARROW || c->cur.kind == UTOK_LBRACK)) {
        if (c->cur.kind == UTOK_ARROW) {
            next_tok(c);
            if (cur_sidx < 0 || c->cur.kind != UTOK_IDENT) { P0B_ABORT(b); break; }
            int fidx = find_struct_field(&c->structs[cur_sidx], c->cur.text);
            if (fidx < 0) { P0B_ABORT(b); break; }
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
            if (b->fn->is_safe && cur_alen <= 0) { P0B_ABORT(b); break; }
            if (literal_index_out_of_bounds(c, b->fn->is_safe, cur_alen)) { P0B_ABORT(b); break; }
            int32_t idx = p0b_expr(b);
            if (c->cur.kind != UTOK_RBRACK) { P0B_ABORT(b); break; }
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
                if (cur_esz != 1 && cur_esz != 2 && cur_esz != 4 && cur_esz != 8) { P0B_ABORT(b); break; }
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
    if (b->abort || ++b->depth > 128) { P0B_ABORT(b); return -1; }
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
        P0B_ABORT(b);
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
    if (b->abort || ++b->depth > 128) { P0B_ABORT(b); return; }
    if (p0b_can_unwrap_cond_paren(c, stop_at_rparen)) {
        next_tok(c); /* '(' */
        p0b_cond_or(b, l_true, l_false, fall_true, true);
        if (c->cur.kind != UTOK_RPAREN) { P0B_ABORT(b); b->depth--; return; }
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
    if (rounded > U_MAX_FRAME_BYTES - b->fn->stack_buf_bytes) { P0B_ABORT(b); return false; }
    b->fn->stack_buf_bytes += (int32_t)rounded;
    return true;
}

static void p0b_stmt_inner(P0Build *b) {
    UComp *c = b->c;
    if (b->abort || ++b->depth > 128) { P0B_ABORT(b); return; }

    if (accept_kw(c, "let")) {
        if (c->cur.kind != UTOK_IDENT) { P0B_ABORT(b); b->depth--; return; }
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
                if (c->err || c->cur.kind != UTOK_RBRACK || cnt <= 0 || cnt > 65536) { P0B_ABORT(b); b->depth--; return; }
                next_tok(c);
                int esz = 8;
                int elem_sidx = -1;
                bool esigned = false;
                if (c->cur.kind != UTOK_IDENT) { P0B_ABORT(b); b->depth--; return; }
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
                    if (elem_sidx < 0) { P0B_ABORT(b); b->depth--; return; }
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
                P0B_ABORT(b); b->depth--; return; /* the direct path reports it */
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
        if (c->cur.kind != UTOK_EQ) { P0B_ABORT(b); b->depth--; return; }
        /* @safe limits what a struct pointer may be set to; the direct path checks it */
        if (b->fn->is_safe && sidx >= 0) { P0B_ABORT(b); b->depth--; return; }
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
        if (c->fn_is_main && at_float_literal(c)) { P0B_ABORT(b); b->depth--; return; }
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

    if (accept_loop_kw(c, "iterate")) {
        if (c->cur.kind != UTOK_IDENT) { P0B_ABORT(b); b->depth--; return; }
        char iname[64]; copy_str64(iname, c->cur.text);
        next_tok(c);
        if (!accept_kw(c, "in")) { P0B_ABORT(b); b->depth--; return; }
        int32_t lim = p0b_expr(b);
        if (b->abort) { b->depth--; return; }
        if (b->loc_cnt >= U_MAX_LOCALS) { P0B_ABORT(b); b->depth--; return; }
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
        b->loc_cnt = saved_loc_cnt;
        b->depth--;
        return;
    }

    if (accept_loop_kw(c, "fix")) {
        if (c->cur.kind != UTOK_IDENT) { P0B_ABORT(b); b->depth--; return; }
        char iname[64]; copy_str64(iname, c->cur.text);
        next_tok(c);
        if (!accept_kw(c, "in")) { P0B_ABORT(b); b->depth--; return; }
        int32_t lim = p0b_expr(b);
        if (b->abort || !accept_kw(c, "until")) { P0B_ABORT(b); b->depth--; return; }
        if (b->loc_cnt >= U_MAX_LOCALS) { P0B_ABORT(b); b->depth--; return; }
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
        p0_emit(b->fn, p0_mk(P0_LABEL, -1, -1, -1, 0, l_top));
        p0_emit(b->fn, p0_mk(P0_CBR_CMP, -1, iv, lim, 0, p0_cbr_aux(P0_CC_GE, l_exit)));
        int32_t cond = p0b_expr(b);
        if (b->abort) { b->loc_cnt = saved_loc_cnt; b->depth--; return; }
        p0_emit(b->fn, p0_mk(P0_CBR_NONZERO, -1, cond, -1, 0, l_exit));
        p0b_block(b);
        int32_t one = p0_new_vreg(b->fn, false);
        int32_t next_i = p0_new_vreg(b->fn, false);
        p0_emit(b->fn, p0_mk(P0_CONST, one, -1, -1, 1, 0));
        p0_emit(b->fn, p0_mk(P0_ADD, next_i, iv, one, 0, 0));
        p0_emit(b->fn, p0_mk(P0_MOV, iv, next_i, -1, 0, 0));
        p0_emit(b->fn, p0_mk(P0_BR, -1, -1, -1, 0, l_top));
        p0_emit(b->fn, p0_mk(P0_LABEL, -1, -1, -1, 0, l_exit));
        b->loc_cnt = saved_loc_cnt;
        b->depth--;
        return;
    }

    if (accept_loop_kw(c, "fold")) {
        /* Unboxed register-carried pure multi-value fold:
         *   fold i in N with (a = init_a, b = init_b, ...) [until cond] { ... next (na, nb, ...) }
         * Accumulators live in is_local vregs (GPR/XMM/YMM) and remain bound after the loop! */
        if (b->fold_depth >= P0_MAX_FOLD_DEPTH || c->cur.kind != UTOK_IDENT) { P0B_ABORT(b); b->depth--; return; }
        char iname[64]; copy_str64(iname, c->cur.text);
        next_tok(c);
        if (!accept_kw(c, "in")) { P0B_ABORT(b); b->depth--; return; }
        int32_t lim = p0b_expr(b);
        if (b->abort || !accept_kw(c, "with") || c->cur.kind != UTOK_LPAREN) { P0B_ABORT(b); b->depth--; return; }
        next_tok(c);
        char acc_names[P0_MAX_FOLD_ACCS][64];
        int32_t init_v[P0_MAX_FOLD_ACCS];
        int nacc = 0;
        while (!b->abort && c->cur.kind != UTOK_RPAREN && c->cur.kind != UTOK_EOF) {
            if (nacc >= P0_MAX_FOLD_ACCS || c->cur.kind != UTOK_IDENT) { P0B_ABORT(b); break; }
            copy_str64(acc_names[nacc], c->cur.text);
            next_tok(c);
            if (c->cur.kind != UTOK_EQ) { P0B_ABORT(b); break; }
            next_tok(c);
            init_v[nacc] = p0b_expr(b);
            nacc++;
            if (c->cur.kind == UTOK_COMMA) next_tok(c);
            else break;
        }
        if (b->abort || nacc == 0 || c->cur.kind != UTOK_RPAREN) { P0B_ABORT(b); b->depth--; return; }
        next_tok(c);
        if (b->loc_cnt + nacc + 1 > U_MAX_LOCALS) { P0B_ABORT(b); b->depth--; return; }

        int fd = b->fold_depth++;
        b->fold_acc_cnt[fd] = nacc;
        for (int k = 0; k < nacc; k++) {
            int32_t av = p0_new_vreg(b->fn, true);
            p0_emit(b->fn, p0_mk(P0_MOV, av, init_v[k], -1, 0, 0));
            b->fold_accs[fd][k] = av;
            int lidx = b->loc_cnt++;
            memset(&b->locs[lidx], 0, sizeof(b->locs[lidx]));
            copy_str64(b->locs[lidx].name, acc_names[k]);
            b->locs[lidx].vreg = av;
            b->locs[lidx].struct_idx = -1;
        }

        /* Index variable i is scoped to the fold body; accumulators persist after the loop */
        int saved_body_loc_cnt = b->loc_cnt;
        int32_t iv = p0_new_vreg(b->fn, true);
        int iv_loc = b->loc_cnt++;
        memset(&b->locs[iv_loc], 0, sizeof(b->locs[iv_loc]));
        copy_str64(b->locs[iv_loc].name, iname);
        b->locs[iv_loc].vreg = iv;
        b->locs[iv_loc].struct_idx = -1;
        int32_t z = p0_new_vreg(b->fn, false);
        p0_emit(b->fn, p0_mk(P0_CONST, z, -1, -1, 0, 0));
        p0_emit(b->fn, p0_mk(P0_MOV, iv, z, -1, 0, 0));

        int32_t l_top = p0_new_label(b->fn);
        int32_t l_body = p0_new_label(b->fn);
        int32_t l_exit = p0_new_label(b->fn);
        p0_emit(b->fn, p0_mk(P0_LABEL, -1, -1, -1, 0, l_top));
        p0_emit(b->fn, p0_mk(P0_CBR_CMP, -1, iv, lim, 0, p0_cbr_aux(P0_CC_GE, l_exit)));
        if (accept_kw(c, "until")) {
            int32_t cond = p0b_expr(b);
            if (b->abort) { b->fold_depth--; b->loc_cnt = saved_body_loc_cnt; b->depth--; return; }
            p0_emit(b->fn, p0_mk(P0_CBR_NONZERO, -1, cond, -1, 0, l_exit));
        }
        p0_emit(b->fn, p0_mk(P0_LABEL, -1, -1, -1, 0, l_body));
        p0b_block(b);
        int32_t one = p0_new_vreg(b->fn, false);
        int32_t next_i = p0_new_vreg(b->fn, false);
        p0_emit(b->fn, p0_mk(P0_CONST, one, -1, -1, 1, 0));
        p0_emit(b->fn, p0_mk(P0_ADD, next_i, iv, one, 0, 0));
        p0_emit(b->fn, p0_mk(P0_MOV, iv, next_i, -1, 0, 0));
        p0_emit(b->fn, p0_mk(P0_BR, -1, -1, -1, 0, l_top));
        p0_emit(b->fn, p0_mk(P0_LABEL, -1, -1, -1, 0, l_exit));
        b->fold_depth--;
        b->loc_cnt = saved_body_loc_cnt;
        b->depth--;
        return;
    }

    if (at_fold_next(c, b->fold_depth)) {
        next_tok(c); /* next */
        next_tok(c); /* ( */
        int fd = b->fold_depth - 1;
        int nacc = b->fold_acc_cnt[fd];
        int32_t tmp[P0_MAX_FOLD_ACCS];
        int n = 0;
        while (!b->abort && c->cur.kind != UTOK_RPAREN && c->cur.kind != UTOK_EOF) {
            if (n >= P0_MAX_FOLD_ACCS) { P0B_ABORT(b); break; }
            tmp[n++] = p0b_expr(b);
            if (c->cur.kind == UTOK_COMMA) next_tok(c);
            else break;
        }
        if (b->abort || n != nacc || c->cur.kind != UTOK_RPAREN) { P0B_ABORT(b); b->depth--; return; }
        next_tok(c);
        /* `next` is a simultaneous update: every value is read before any accumulator is
         * written. p0b_expr on a bare accumulator name returns that accumulator's own vreg,
         * so `(next b c a)` would otherwise read `b` after the first MOV overwrote `a`.
         * Snapshot any value that is another accumulator of this fold into a fresh vreg. */
        for (int k = 0; k < nacc; k++) {
            if (p0b_is_other_fold_acc(b, fd, k, tmp[k])) {
                int32_t snapshot = p0_new_vreg(b->fn, false);
                p0_emit(b->fn, p0_mk(P0_MOV, snapshot, tmp[k], -1, 0, 0));
                tmp[k] = snapshot;
            }
        }
        for (int k = 0; k < nacc; k++) {
            p0_emit(b->fn, p0_mk(P0_MOV, b->fold_accs[fd][k], tmp[k], -1, 0, 0));
        }
        b->depth--;
        return;
    }

    if (accept_kw(c, "while")) {
        if (b->loop_depth >= 32) { P0B_ABORT(b); b->depth--; return; }
        int32_t l_top = p0_new_label(b->fn);
        int32_t l_body = p0_new_label(b->fn);
        int32_t l_exit = p0_new_label(b->fn);
        b->loop_cont[b->loop_depth] = l_top;
        b->loop_brk[b->loop_depth] = l_exit;
        b->loop_depth++;
        p0_emit(b->fn, p0_mk(P0_LABEL, -1, -1, -1, 0, l_top));
        p0b_cond_branch(b, l_body, l_exit, true, false);
        p0_emit(b->fn, p0_mk(P0_LABEL, -1, -1, -1, 0, l_body));
        p0b_block(b);
        p0_emit(b->fn, p0_mk(P0_BR, -1, -1, -1, 0, l_top));
        p0_emit(b->fn, p0_mk(P0_LABEL, -1, -1, -1, 0, l_exit));
        b->loop_depth--;
        b->depth--;
        return;
    }

    if (accept_kw(c, "break")) {
        if (b->loop_depth <= 0) { P0B_ABORT(b); b->depth--; return; }
        p0_emit(b->fn, p0_mk(P0_BR, -1, -1, -1, 0, b->loop_brk[b->loop_depth - 1]));
        b->depth--;
        return;
    }

    if (accept_kw(c, "continue")) {
        if (b->loop_depth <= 0) { P0B_ABORT(b); b->depth--; return; }
        p0_emit(b->fn, p0_mk(P0_BR, -1, -1, -1, 0, b->loop_cont[b->loop_depth - 1]));
        b->depth--;
        return;
    }

    if (accept_kw(c, "switch")) {
        int32_t disc = p0b_expr(b);
        if (b->abort || c->cur.kind != UTOK_LBRACE) { P0B_ABORT(b); b->depth--; return; }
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
                    if (cidx < 0) { P0B_ABORT(b); break; }
                    val = c->consts[cidx].val;
                    next_tok(c);
                } else {
                    bool neg = false;
                    if (c->cur.kind == UTOK_MINUS) { neg = true; next_tok(c); }
                    if (c->cur.kind != UTOK_INT) { P0B_ABORT(b); break; }
                    val = apply_literal_sign(c->cur.ival, neg);
                    next_tok(c);
                }
                if (c->cur.kind != UTOK_COLON || !case_set_add(&seen_cases, val)) { P0B_ABORT(b); break; }
                next_tok(c);
                int32_t l_next = p0_new_label(b->fn);
                /* Fused compare+branch packs the label into 16 bits; fall back to the direct path rather than abort. */
                if (!p0_cbr_label_fits(l_next)) { P0B_ABORT(b); break; }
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
                if (c->cur.kind != UTOK_COLON || has_default) { P0B_ABORT(b); break; }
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
                P0B_ABORT(b);
                break;
            }
        }
        free(seen_cases.vals);
        if (b->abort || c->cur.kind != UTOK_RBRACE) { P0B_ABORT(b); b->depth--; return; }
        next_tok(c);
        if (has_default) {
            p0_emit(b->fn, p0_mk(P0_BR, -1, -1, -1, 0, l_def));
        }
        p0_emit(b->fn, p0_mk(P0_LABEL, -1, -1, -1, 0, l_end));
        b->depth--;
        return;
    }

    if (c->cur.kind == UTOK_IDENT && strcmp(c->cur.text, "match") == 0 && p0b_find_loc(b, "match") < 0) {
        P0B_ABORT(b); b->depth--; return;
    }

    /* Assignments: x = expr, arr[i] = expr, p->field = expr, p->arr[i]->field = expr */
    if (c->cur.kind == UTOK_IDENT) {
        size_t sp = c->pos; int sl = c->line; UToken st = c->cur;
        char name[64]; copy_str64(name, c->cur.text); next_tok(c);

        if (c->cur.kind == UTOK_EQ) {
            int lidx = p0b_find_loc(b, name);
            /* The direct path reports undefined names and whole-aggregate assignments */
            if (lidx < 0 || b->locs[lidx].is_aggregate) { P0B_ABORT(b); b->depth--; return; }
            /* @safe limits reassigning struct pointers and arrays; the direct path checks it */
            bool typed_pointer = b->locs[lidx].struct_idx >= 0 || b->locs[lidx].arr_len > 0;
            if (b->fn->is_safe && typed_pointer) { P0B_ABORT(b); b->depth--; return; }
            next_tok(c);
            int32_t val = p0b_expr_as_kind(b, store_kind_of_var(find_var_info(c, name)));
            p0_emit(b->fn, p0_mk(P0_MOV, b->locs[lidx].vreg, val, -1, 0, 0));
            b->depth--;
            return;
        }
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
                if (c->globals[gidx].is_tls)
                    p0_emit(b->fn, p0_mk(P0_LEA_TLS, base, -1, -1, 0, LAT_TLS_SYM(c->globals[gidx].tls_index)));
                else
                    p0_emit(b->fn, p0_mk(P0_LEA_SYM, base, -1, -1, (int64_t)c->globals[gidx].offset, -2));
                esz = c->globals[gidx].elem_size > 0 ? c->globals[gidx].elem_size : 8;
                alen = c->globals[gidx].arr_len; sidx = c->globals[gidx].struct_idx;
            }
            if (base >= 0) {
                while (!b->abort && (c->cur.kind == UTOK_ARROW || c->cur.kind == UTOK_LBRACK)) {
                    if (c->cur.kind == UTOK_ARROW) {
                        next_tok(c);
                        if (sidx < 0 || c->cur.kind != UTOK_IDENT) { P0B_ABORT(b); break; }
                        int fidx = find_struct_field(&c->structs[sidx], c->cur.text);
                        if (fidx < 0) { P0B_ABORT(b); break; }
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
                            P0B_ABORT(b); break;
                        }
                    } else {
                        next_tok(c);
                        if (b->fn->is_safe && alen <= 0) { P0B_ABORT(b); break; } /* as in p0b_primary */
                        if (literal_index_out_of_bounds(c, b->fn->is_safe, alen)) { P0B_ABORT(b); break; }
                        int32_t idx = p0b_expr(b);
                        if (c->cur.kind != UTOK_RBRACK) { P0B_ABORT(b); break; }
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
                            P0B_ABORT(b); break;
                        }
                    }
                }
            }
            c->pos = sp; c->line = sl; c->cur = st;
            P0B_ABORT(b); b->depth--; return;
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
    if (b->abort || c->cur.kind != UTOK_LBRACE) { P0B_ABORT(b); return; }
    next_tok(c);
    int outer_loc_cnt = b->loc_cnt; /* block scope, as in parse_block */
    int outer_visible_count = c->visible_count;
    while (!b->abort && c->cur.kind != UTOK_RBRACE && c->cur.kind != UTOK_EOF) {
        p0b_stmt(b);
    }
    b->loc_cnt = outer_loc_cnt;
    c->visible_count = outer_visible_count;
    if (c->cur.kind != UTOK_RBRACE) { P0B_ABORT(b); return; }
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
    if (fn->label_count > P0_MAX_LOWERED_LABELS) P0B_ABORT(&b);
    if (b.abort || c->err) {
        static int trace = -1;
        if (trace < 0) { const char *e = getenv("LAT_P0_TRACE"); trace = e && e[0] == '1'; }
        if (trace) {
            fprintf(stderr, "[p0] %s: direct path (%s at source line %d, p0_build.inc:%d)\n", name,
                    b.abort ? "IR builder gave up" : "error", b.abort ? b.abort_src_line : c->line, b.abort_line);
        }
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
        else if (op == P0_CALL && (p0_intrinsic_of(in->aux) == P0_INTRIN_PEXT || p0_intrinsic_of(in->aux) == P0_INTRIN_BZHI))
            feats |= CPU_FEAT_BMI2;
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
