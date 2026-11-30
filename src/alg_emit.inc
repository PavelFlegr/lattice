/* Algebraic & Hardware Combinator Codegen (included by unified_compiler.c)
 * Covers: contract, scan, pairwise, contract_grad, embedded blobs, and
 * zero-dependency AVX2 algebraic/hardware builtins. */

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

/* The @ptx contraction kernel: 16x16 threads, one C element each, K walked through 16x16 shared
 * tiles. With an epilogue the C parameter goes away: the block stages its 16x16 accumulator tile in
 * shared memory and the epilogue (ptx_epilogue.c) produces every output from it. */
void lat_emit_ptx_semiring_contract(FILE *f, const char *name, int add_op, int mul_op, const EpilogueSpec *epi) {
    const char *zero_lit = (add_op == 0) ? "0f00000000" :
                           (add_op == 1) ? "0f7F800000" : "0fFF800000";
    const char *combine_ptx =
        (add_op == 0 && mul_op == 0) ? "fma.rn.f32 %facc, %fa, %fb, %facc;" :
        (add_op == 1 && mul_op == 1) ? "add.f32 %ft, %fa, %fb; min.f32 %facc, %facc, %ft;" :
        (add_op == 2 && mul_op == 1) ? "add.f32 %ft, %fa, %fb; max.f32 %facc, %facc, %ft;" :
        (add_op == 2 && mul_op == 0) ? "mul.f32 %ft, %fa, %fb; max.f32 %facc, %facc, %ft;" :
        (add_op == 1 && mul_op == 0) ? "mul.f32 %ft, %fa, %fb; min.f32 %facc, %facc, %ft;" :
                                       "add.f32 %ft, %fa, %fb; add.f32 %facc, %facc, %ft;";
    if (epi) {
        fprintf(f, ".version 8.7\n.target sm_120a\n.address_size 64\n"
                   ".visible .entry %s(\n"
                   "  .param .u64 pA, .param .u64 pB,\n"
                   "  .param .u64 pM, .param .u64 pN, .param .u64 pK", name);
        lat_epi_emit_param_decls(f, epi);
        fprintf(f, "\n) {\n  .shared .align 16 .b8 epi_tile[%d];\n", 16 * 80);
    } else {
        fprintf(f, ".version 8.0\n.target sm_80\n.address_size 64\n"
                   ".visible .entry %s(\n"
                   "  .param .u64 pC, .param .u64 pA, .param .u64 pB,\n"
                   "  .param .u64 pM, .param .u64 pN, .param .u64 pK\n"
                   ") {\n", name);
    }
    fprintf(f,
        "  .shared .align 16 .f32 shA[256];\n"
        "  .shared .align 16 .f32 shB[256];\n"
        "  .reg .u32 %%tx, %%ty, %%bx, %%by, %%r, %%c, %%t, %%kk, %%idx, %%sidx;\n"
        "  .reg .u64 %%C, %%A, %%B, %%M, %%N, %%K, %%off, %%ptr, %%row, %%col, %%tk;\n"
        "  .reg .f32 %%facc, %%fa, %%fb, %%ft;\n"
        "  .reg .pred %%p0, %%p1, %%p2;\n");
    if (epi) lat_epi_emit_prologue(f, epi);
    else fprintf(f, "  ld.param.u64 %%C, [pC];\n");
    fprintf(f,
        "  ld.param.u64 %%A, [pA]; ld.param.u64 %%B, [pB];\n"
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
        "L_DONE:\n",
        zero_lit, zero_lit, zero_lit, combine_ptx);
    if (!epi) {
        fprintf(f,
        "  setp.lt.u64 %%p0, %%row, %%M; setp.lt.u64 %%p1, %%col, %%N; and.pred %%p2, %%p0, %%p1;\n"
        "  @!%%p2 bra L_RET;\n"
        "  mul.lo.u64 %%off, %%row, %%N; add.u64 %%off, %%off, %%col; shl.b64 %%off, %%off, 2;\n"
        "  add.u64 %%ptr, %%C, %%off; st.global.f32 [%%ptr], %%facc;\n"
        "L_RET:\n"
        "  ret;\n"
        "}\n");
        return;
    }
    /* Stage the tile (80-byte rows: 64 + 16 padding, keeps v4 alignment), then the epilogue */
    fprintf(f,
        "  {\n"
        "  .reg .u32 %%et, %%ea, %%er0, %%ec0, %%eM, %%eN, %%etid;\n"
        "  mov.u32 %%et, epi_tile; mad.lo.u32 %%ea, %%ty, 80, %%et; mad.lo.u32 %%ea, %%tx, 4, %%ea;\n"
        "  st.shared.f32 [%%ea], %%facc;\n"
        "  bar.sync 0;\n"
        "  shl.b32 %%er0, %%by, 4; shl.b32 %%ec0, %%bx, 4;\n"
        "  cvt.u32.u64 %%eM, %%M; cvt.u32.u64 %%eN, %%N; mad.lo.u32 %%etid, %%ty, 16, %%tx;\n");
    EpiTileCtx tile = { .tile_smem = "%et", .tile_rows = 16, .tile_cols = 16, .row_stride_bytes = 80,
                        .row0 = "%er0", .col0 = "%ec0", .rows = "%eM", .cols = "%eN", .tid = "%etid",
                        .nthreads = 256, .label_prefix = "L_EPI" };
    lat_epi_emit_tile(f, epi, &tile);
    fprintf(f, "  }\n  ret;\n}\n");
}

/* ---- Epilogue specs in the C-like syntax ----------------------------------------------
 *   contract name(C, A, B) : (sum, mul) @ptx epilogue ( <clauses> )
 *   fused_rows name ( <clauses> )
 * The clauses are the S-expressions of ptx_epilogue.c, copied raw from the source. */

/* The current token is '(': returns the text up to its matching ')' (malloc'd, without the outer
 * parentheses) and continues after it. Newlines inside advance c->line so later diagnostics keep
 * their lines; *start_line is the line of the '('. */
static char *capture_paren_text(UComp *c, int *start_line) {
    if (c->cur.kind != UTOK_LPAREN) { u_err(c, "expected '(' starting the epilogue clauses"); return NULL; }
    *start_line = c->cur.line;
    size_t start = c->pos, i = c->pos;
    int depth = 1;
    for (; c->src[i] && depth > 0; i++) {
        if (c->src[i] == '(') depth++;
        else if (c->src[i] == ')') depth--;
        else if (c->src[i] == '\n') c->line++;
    }
    if (depth > 0) { u_err(c, "missing ')' at the end of the epilogue clauses"); return NULL; }
    char *text = strndup(c->src + start, i - 1 - start);
    c->pos = i;
    next_tok(c);
    if (!text) u_err(c, "out of memory");
    return text;
}

static EpilogueSpec *parse_epilogue_clauses(UComp *c, EpiContext ctx) {
    int start_line = c->line;
    char *text = capture_paren_text(c, &start_line);
    if (!text) return NULL;
    char err[256];
    int err_line = 0;
    EpilogueSpec *spec = lat_epi_parse(text, ctx, err, sizeof(err), &err_line);
    free(text);
    if (!spec && !c->err) {
        fprintf(stderr, "%s:%d: error: %s: %s\n", c->cur_file, start_line + err_line,
                ctx == EPI_CTX_ROWS ? "fused_rows" : "epilogue", err);
        c->err = true;
    }
    return spec;
}

/* An error about the declaration starting at `line` (the lexer has moved past its clauses) */
static void u_err_decl(UComp *c, int line, const char *msg) {
    if (c->err) return;
    fprintf(stderr, "%s:%d: error: %s\n", c->cur_file, line, msg);
    c->err = true;
}

/* Declares the C launcher the hosted runtime will define for a generated kernel */
static void register_fused_kernel(UComp *c, int line, const char *name, UFusedKind kind, EpilogueSpec *spec,
                                  int add_op, int mul_op, int nargs) {
    char msg[192];
    msg[0] = '\0';
    if (strncmp(name, "gpu_", 4) == 0 || strncmp(name, "lat_", 4) == 0 || strncmp(name, "__", 2) == 0)
        snprintf(msg, sizeof(msg), "'%s': generated kernel names may not start with gpu_, lat_ or __ (reserved for the runtime)", name);
    for (int i = 0; i < c->fused_count && !msg[0]; i++) {
        if (strcmp(c->fused_kernels[i].name, name) == 0) snprintf(msg, sizeof(msg), "'%s' is already defined as a generated GPU kernel", name);
    }
    if (!msg[0] && defines_function(c, name)) snprintf(msg, sizeof(msg), "'%s' is already defined as a function", name);
    if (msg[0]) {
        u_err_decl(c, line, msg);
        lat_epi_free(spec);
        return;
    }
    if (c->fused_count >= c->fused_cap) {
        int ncap = c->fused_cap ? c->fused_cap * 2 : 8;
        UFusedKernel *grown = (UFusedKernel *)realloc(c->fused_kernels, (size_t)ncap * sizeof(UFusedKernel));
        if (!grown) { u_err(c, "out of memory"); lat_epi_free(spec); return; }
        c->fused_kernels = grown;
        c->fused_cap = ncap;
    }
    UFusedKernel *fk = &c->fused_kernels[c->fused_count++];
    memset(fk, 0, sizeof(*fk));
    copy_str64(fk->name, name);
    fk->kind = kind;
    fk->spec = spec;
    fk->add_op = add_op;
    fk->mul_op = mul_op;
    fk->nargs = nargs;
    int fidx = find_or_add_func(c, name, true);
    c->func_sigs[fidx].fused_kernel = c->fused_count;
    c->has_gpu_contracts = true; /* pulls in the CUDA runtime */
}

/* fused_rows name ( clauses ): a standalone row kernel, called as
 * name(<epilogue parameters in declaration order>, rows, cols) */
static void parse_fused_rows(UComp *c) {
    if (c->cur.kind != UTOK_IDENT) { u_err(c, "expected a kernel name after fused_rows"); return; }
    int line = c->cur.line;
    char name[64];
    copy_str64(name, c->cur.text);
    next_tok(c);
    EpilogueSpec *spec = parse_epilogue_clauses(c, EPI_CTX_ROWS);
    if (!spec) return;
    register_fused_kernel(c, line, name, FUSED_ROWS, spec, 0, 0, lat_epi_param_count(spec) + 2);
}

/* `(contract name (C A B) (sum mul) ptx_tc_fp8|ptx_tc_fp4)`: a host function `name` (defined by the
 * generated C runtime, see ptx_gemm_sm120.h for its parameters) that launches a TMA + mbarrier
 * warp-specialized sm_120a GEMM. The PTX is also embedded like the other PTX contract targets, so
 * shader_ptr / shader_len still return it. `epilogue` (may be NULL; the record takes ownership) is
 * fused after the main loop and replaces the C operand. */
static void emit_sm120_gemm_contract(UComp *c, const char *name, LatSm120GemmKind kind, EpilogueSpec *epilogue) {
    for (int i = 0; i < c->sm120_gemm_count; i++) {
        if (strcmp(c->sm120_gemms[i].name, name) == 0) {
            u_errf(c, "duplicate GEMM contract '%s'", name);
            lat_epi_free(epilogue);
            return;
        }
    }
    int fidx = find_or_add_func(c, name, true);
    if (!c->funcs[fidx].is_extern || c->func_sigs[fidx].declared) {
        u_errf(c, "GEMM contract '%s' clashes with a function of the same name", name);
        lat_epi_free(epilogue);
        return;
    }
    LatSm120Gemm gemm = { kind, name, epilogue };
    if (lat_sm120_gemm_host_param_count(&gemm) > U_MAX_EXTERN_PARAMS) {
        u_errf(c, "GEMM contract '%s' would take %d arguments; its epilogue may add at most %d",
               name, lat_sm120_gemm_host_param_count(&gemm),
               U_MAX_EXTERN_PARAMS - (lat_sm120_gemm_host_param_count(&gemm) - lat_epi_param_count(epilogue)));
        lat_epi_free(epilogue);
        return;
    }
    char *ptx = NULL;
    size_t len = 0;
    if (!lat_sm120_gemm_emit_ptx(&gemm, &ptx, &len)) {
        u_errf(c, "failed to emit PTX for GEMM contract '%s'", name);
        lat_epi_free(epilogue);
        return;
    }
    emit_embedded_blob_accessors(c, name, (const uint8_t *)ptx, len, 1, true);
    free(ptx);

    USm120Gemm *grown = (USm120Gemm *)realloc(c->sm120_gemms, (size_t)(c->sm120_gemm_count + 1) * sizeof(USm120Gemm));
    if (!grown) { u_err(c, "out of memory"); lat_epi_free(epilogue); return; }
    c->sm120_gemms = grown;
    USm120Gemm *rec = &c->sm120_gemms[c->sm120_gemm_count++];
    snprintf(rec->name, sizeof(rec->name), "%s", name);
    rec->kind = kind;
    rec->epilogue = epilogue;

    /* Declare the launcher like a typed extern so calls get their argument count checked.
     * emit_embedded_blob_accessors may have grown func_sigs: index afresh. */
    fidx = find_or_add_func(c, name, true);
    UFuncSig *sig = &c->func_sigs[fidx];
    sig->param_count = lat_sm120_gemm_host_param_count(&gemm);
    for (int i = 0; i < sig->param_count; i++) sig->param_kinds[i] = UARG_I64;
    sig->has_sig = true;
    sig->declared = true;
    c->has_gpu_contracts = true;
}

/* Where a contract's epilogue meets its GPU code generator. @ptx gets the 16x16 tiled kernel with
 * the epilogue applied to each staged tile, callable as name(A, B, M, N, K, <epilogue params>). */
static void dispatch_contract_epilogue(UComp *c, int line, const char *name, int target, int add_op, int mul_op, EpilogueSpec *epi) {
    if (target == 9 || target == 10) {
        /* The sm_120 TMA GEMM (ptx_gemm_sm120.c) runs `epi` through lat_epi_emit_tile on its staged
         * accumulator tile; the record keeps the spec for the runtime launcher */
        if (add_op != 0 || mul_op != 0) {
            u_err(c, "@ptx_tc_fp8/@ptx_tc_fp4 Tensor Core lowering requires (sum, mul) semiring");
            lat_epi_free(epi);
            return;
        }
        emit_sm120_gemm_contract(c, name, target == 9 ? LAT_SM120_GEMM_FP8 : LAT_SM120_GEMM_NVFP4, epi);
        return;
    }
    if (target != 1) {
        u_err_decl(c, line, "an epilogue needs a GPU contract target: @ptx (or @ptx_tc_fp8/@ptx_tc_fp4 with the sm_120 GEMM)");
        lat_epi_free(epi);
        return;
    }
    register_fused_kernel(c, line, name, FUSED_PTX_CONTRACT, epi, add_op, mul_op, 5 + lat_epi_param_count(epi));
}

/* Is cur the `@target` suffix of a contract/scan? An `@` that starts the next declaration's
 * attribute (`@align(32)` of a following global, `@safe fn`, ...) is left alone. */
static bool at_combinator_target(UComp *c) {
    if (c->cur.kind != UTOK_AT) return false;
    size_t sp = c->pos; int sl = c->line; UToken st = c->cur;
    next_tok(c);
    static const char *const k_decl_attrs[] = { "align", "safe", "trusted", "system", "gpu" };
    bool is_decl_attr = false;
    for (size_t i = 0; i < sizeof(k_decl_attrs) / sizeof(k_decl_attrs[0]); i++) {
        if (c->cur.kind == UTOK_IDENT && strcmp(c->cur.text, k_decl_attrs[i]) == 0) is_decl_attr = true;
    }
    c->pos = sp; c->line = sl; c->cur = st;
    return !is_decl_attr;
}

/* Native AVX2 / PTX / SPIR-V / WGSL / Metal / ARM64 Semiring Matrix Contraction emitter:
 *   contract name(C, A, B) : (sum|min|max, mul|add) [@ptx|@spirv|@wgsl|@metal|@arm64]
 * Emits a callable x86-64 AVX2 function (or GPU/ARM64 kernel):
 *   name(C: ptr, A: ptr, B: ptr, M: i64, N: i64, K: i64) -> i64
 * Computes C[i,j] = OPLUS_{k=0..K-1} (A[i,k] OTIMES B[k,j]) with 8-wide YMM inner loop + scalar tail. */
static void parse_contract(UComp *c) {
    char name[64], oplus[32], otimes[32];
    if (c->cur.kind != UTOK_IDENT) { u_err(c, "expected contract name"); return; }
    int decl_line = c->cur.line;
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
    if (at_combinator_target(c)) {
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
    EpilogueSpec *epi = NULL;
    if (accept_kw(c, "epilogue")) {
        epi = parse_epilogue_clauses(c, EPI_CTX_GEMM);
        if (!epi) return;
    }

    int add_op = (strcmp(oplus, "sum") == 0) ? 0 : (strcmp(oplus, "min") == 0) ? 1 : (strcmp(oplus, "max") == 0) ? 2 : -1;
    int mul_op = (strcmp(otimes, "mul") == 0) ? 0 : (strcmp(otimes, "add") == 0) ? 1 : -1;
    if (add_op < 0 || mul_op < 0) {
        u_err(c, "unsupported semiring (expected sum|min|max and mul|add)");
        lat_epi_free(epi);
        return;
    }
    if (epi) {
        dispatch_contract_epilogue(c, decl_line, name, target, add_op, mul_op, epi);
        return;
    }

    /* Targets that only ever emitted a fixed placeholder (ignoring the semiring and M/N/K) and
     * that cannot be verified here are refused rather than silently miscompiled. */
    if (target == 12 || target == 13 || target == 14 || target == 16) {
        static const char *const k_why[] = {
            [12] = "spirv_coop: not implemented (KHR cooperative matrices have no f32 x f32 "
                   "inputs on common GPUs); use spirv",
            [13] = "spirv_rt: ray queries do not compute a contraction; use spirv",
            [14] = "avx512: not implemented (no AVX-512 hardware or emulator to verify it); use the default x64 target",
            [16] = "arm64_dotprod: not implemented (sdot is an int8 dot product, contracts are f32); use arm64",
        };
        u_errf(c, "contract '%s': target %s", name, k_why[target]);
        return;
    }
    if (target == 17 && (add_op != 0 || mul_op != 0)) {
        u_errf(c, "contract '%s': arm64_sme (FMOPA outer products) supports only the (sum, mul) semiring; "
               "use arm64_sve or arm64", name);
        return;
    }

    if (target == 9 || target == 10) {
        if (add_op != 0 || mul_op != 0) {
            u_err(c, "@ptx_tc_fp8/@ptx_tc_fp4 Tensor Core lowering requires (sum, mul) semiring");
            return;
        }
        /* Without an epilogue (with one, dispatch_contract_epilogue got here first) */
        emit_sm120_gemm_contract(c, name, target == 9 ? LAT_SM120_GEMM_FP8 : LAT_SM120_GEMM_NVFP4, NULL);
        return;
    }

    if ((target >= 2 && target <= 5) || target >= 11) {
        uint8_t *buf = NULL;
        size_t len = 0;
        bool ok = false;
        bool is_txt = (target == 3 || target == 4 || target == 11);
        if (target == 2) ok = lat_emit_spirv_contract_mem(add_op, mul_op, &buf, &len);
        else if (target == 3) ok = lat_emit_wgsl_contract_mem(add_op, mul_op, &buf, &len);
        else if (target == 4) ok = lat_emit_metal_contract_mem(add_op, mul_op, &buf, &len);
        else if (target == 5) ok = lat_emit_arm64_contract_mem(add_op, mul_op, &buf, &len);
        else if (target == 11) ok = lat_emit_ptx_advanced_mem(name, target - 7, &buf, &len);
        else if (target == 15) ok = lat_emit_arm64_sve_contract_mem(add_op, mul_op, &buf, &len);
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
        char *ptx = NULL;
        size_t plen = 0;
        FILE *pf = open_memstream(&ptx, &plen);
        if (!pf) { u_err(c, "out of memory"); return; }
        lat_emit_ptx_semiring_contract(pf, name, add_op, mul_op, NULL);
        if (fclose(pf) != 0) { u_err(c, "out of memory"); return; }
        size_t ptx_ro = add_rodata_str(c, ptx, plen);
        free(ptx);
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

    /* Guard: if M <= 0 || N <= 0 -> done. K <= 0 still writes C: an empty sum/min/max is
     * the semiring zero, which is what every other contract target stores. */
    emit_b(c, 0x48); emit_b(c, 0x85); emit_b(c, 0xC9); /* test rcx, rcx */
    emit_b(c, 0x0F); emit_b(c, 0x8E); size_t j_done1 = c->text_len; emit_u32(c, 0);
    emit_b(c, 0x4D); emit_b(c, 0x85); emit_b(c, 0xC0); /* test r8, r8 */
    emit_b(c, 0x0F); emit_b(c, 0x8E); size_t j_done2 = c->text_len; emit_u32(c, 0);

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
    emit_b(c, 0x4D); emit_b(c, 0x85); emit_b(c, 0xDB); /* test r11, r11 */
    emit_b(c, 0x7E); size_t k_vec_loop_skip = c->text_len; emit_b(c, 0); /* jle past the k loop (K <= 0) */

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
    c->text[k_vec_loop_skip] = (uint8_t)(int8_t)(c->text_len - (k_vec_loop_skip + 1));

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
    emit_b(c, 0x4D); emit_b(c, 0x85); emit_b(c, 0xDB); /* test r11, r11 */
    emit_b(c, 0x7E); size_t k_tail_loop_skip = c->text_len; emit_b(c, 0); /* jle past the k loop (K <= 0) */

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
    c->text[k_tail_loop_skip] = (uint8_t)(int8_t)(c->text_len - (k_tail_loop_skip + 1));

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

    /* Target: 0=x64, 1=ptx, 2=spirv, 3=wgsl, 4=metal, 5=arm64, 6=spirv_subgrp.
     * Both SPIR-V scans run as ONE 256-invocation workgroup with PushConstant { u32 N }. */
    int target = 0;
    if (at_combinator_target(c)) {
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
    /* Only the upper triangle is computed and mirrored, so the declared symmetry must be the
     * op's own: dot and sqdist are symmetric, diff (a_i - a_j) is antisymmetric. */
    bool op_antisym = (kind == 2);
    if (antisym != op_antisym) {
        u_errf(c, "pairwise '%s': '%s' is %s, so declare it '%s' (the lower triangle is mirrored "
               "from the upper one)", name, op_kw, op_antisym ? "antisymmetric" : "symmetric",
               op_antisym ? "antisym" : "sym");
        return;
    }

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

        /* With K <= 0 there is no winning k (and dA/dB have no elements): route nothing */
        emit_b(c, 0x48); emit_b(c, 0x85); emit_b(c, 0xED); /* test rbp, rbp */
        emit_b(c, 0x0F); emit_b(c, 0x8E); size_t j_no_k = c->text_len; emit_u32(c, 0); /* jle */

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
        patch_i32(c, j_no_k, (int32_t)(c->text_len - (j_no_k + 4)));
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
        c->cpu_features |= CPU_FEAT_AVX | CPU_FEAT_F16C;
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
        c->cpu_features |= CPU_FEAT_AVX | CPU_FEAT_F16C;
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
        c->cpu_features |= CPU_FEAT_AVX | CPU_FEAT_VAES;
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
        c->cpu_features |= CPU_FEAT_AVX | CPU_FEAT_VAES;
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
        c->cpu_features |= CPU_FEAT_AVX | CPU_FEAT_VPCLMULQDQ;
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
        c->cpu_features |= CPU_FEAT_RDRAND;
        while (c->text_len & 15) emit_b(c, 0x90);
        size_t s = c->text_len;
        c->funcs[fi].is_extern = false; c->funcs[fi].offset = s;
        emit_b(c, 0x48); emit_b(c, 0x0F); emit_b(c, 0xC7); emit_b(c, 0xF0); /* rdrand rax */
        emit_b(c, 0x73); emit_b(c, 0xFA); /* jnc -6 (retry until CF=1) */
        emit_ret_or_thunk(c);
        c->funcs[fi].size = c->text_len - s;
    }
    if ((fi = find_extern_func(c, "rdseed64")) >= 0) {
        c->cpu_features |= CPU_FEAT_RDSEED;
        while (c->text_len & 15) emit_b(c, 0x90);
        size_t s = c->text_len;
        c->funcs[fi].is_extern = false; c->funcs[fi].offset = s;
        emit_b(c, 0x48); emit_b(c, 0x0F); emit_b(c, 0xC7); emit_b(c, 0xF8); /* rdseed rax */
        emit_b(c, 0x73); emit_b(c, 0xFA); /* jnc -6 */
        emit_ret_or_thunk(c);
        c->funcs[fi].size = c->text_len - s;
    }
    if ((fi = find_extern_func(c, "adx_add128")) >= 0) {
        c->cpu_features |= CPU_FEAT_ADX;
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
        /* gather(float *dst [rdi], const float *src [rsi], const uint32_t *idx [rdx], int64_t N [rcx])
         * Indices are unsigned 32-bit (rodata_u32): vpgatherdps would sign-extend those >= 2^31
         * into reads before src, so they are zero-extended to qwords for vgatherqps. */
        c->cpu_features |= CPU_FEAT_AVX | CPU_FEAT_AVX2;
        while (c->text_len & 15) emit_b(c, 0x90);
        size_t s = c->text_len;
        c->funcs[fi].is_extern = false; c->funcs[fi].offset = s;
        size_t vl = c->text_len;
        emit_b(c, 0x48); emit_b(c, 0x83); emit_b(c, 0xF9); emit_b(c, 8); /* cmp rcx, 8 */
        emit_b(c, 0x7C); size_t jt = c->text_len; emit_b(c, 0);
        for (int half = 0; half < 2; half++) {
            emit_b(c, 0xC4); emit_b(c, 0xE2); emit_b(c, 0x7D); emit_b(c, 0x35);          /* vpmovzxdq ymm1, [rdx + 16*half] */
            if (half) { emit_b(c, 0x4A); emit_b(c, 16); } else emit_b(c, 0x0A);
            emit_b(c, 0xC5); emit_b(c, 0xE9); emit_b(c, 0x76); emit_b(c, 0xD2);          /* vpcmpeqd xmm2, xmm2, xmm2 (all-1s mask) */
            emit_b(c, 0xC4); emit_b(c, 0xE2); emit_b(c, 0x6D); emit_b(c, 0x93); emit_b(c, 0x04); emit_b(c, 0x8E); /* vgatherqps xmm0, [rsi+ymm1*4], xmm2 */
            emit_b(c, 0xC5); emit_b(c, 0xF8); emit_b(c, 0x11);                            /* vmovups [rdi + 16*half], xmm0 */
            if (half) { emit_b(c, 0x47); emit_b(c, 16); } else emit_b(c, 0x07);
        }
        emit_b(c, 0x48); emit_b(c, 0x83); emit_b(c, 0xC2); emit_b(c, 32);
        emit_b(c, 0x48); emit_b(c, 0x83); emit_b(c, 0xC7); emit_b(c, 32);
        emit_b(c, 0x48); emit_b(c, 0x83); emit_b(c, 0xE9); emit_b(c, 8);
        emit_b(c, 0xEB); emit_b(c, (uint8_t)(int8_t)(vl - (c->text_len + 1)));
        c->text[jt] = (uint8_t)(int8_t)(c->text_len - (jt + 1));
        size_t tl = c->text_len;
        emit_b(c, 0x48); emit_b(c, 0x85); emit_b(c, 0xC9); /* test rcx, rcx */
        emit_b(c, 0x7E); size_t jd = c->text_len; emit_b(c, 0);
        emit_b(c, 0x8B); emit_b(c, 0x02); /* mov eax, dword [rdx] (zero-extends the u32 index) */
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
        /* scatter(float *dst [rdi], const float *src [rsi], const uint32_t *idx [rdx], int64_t N [rcx]) */
        while (c->text_len & 15) emit_b(c, 0x90);
        size_t s = c->text_len;
        c->funcs[fi].is_extern = false; c->funcs[fi].offset = s;
        size_t tl = c->text_len;
        emit_b(c, 0x48); emit_b(c, 0x85); emit_b(c, 0xC9);
        emit_b(c, 0x7E); size_t jd = c->text_len; emit_b(c, 0);
        emit_b(c, 0x8B); emit_b(c, 0x02); /* mov eax, dword [rdx] (zero-extends the u32 index) */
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
