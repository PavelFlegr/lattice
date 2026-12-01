#define _GNU_SOURCE
#include "lattice.h"
#include "lattice_sys.h"

#include <ctype.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

const char lat_lats_lowered_prelude[] = "struct LatSlice { ptr: i64, len: i64, esz: i64 } ";

/*
 * Unified `.lats` S-Expression Canonical Frontend
 *
 * Parses a single `.lats` file containing ANY combination of:
 *   - Plane 0 Systems:    (import ...) (const ...) (global ...) (struct ...) (extern ...) (fn ...)
 *   - Plane 1/2 Dataflow: (table ...) (kernel ...) (pipeline ...) (plan ...)
 *   - GPU fusion:         (contract ... (epilogue ...)) (fused_rows ...), see ptx_epilogue.c
 *   - Plane 3 Graph DB:   (entity ...) (index ...) (join ...) (view ...) (tx ...) (workload ...)
 *
 * Zero grammar ambiguity, zero precedence rules, zero semicolon/newline friction.
 * Lowers Plane 0 + Plane 1/2 directly into the unified native/SIMD/GPU compiler
 * and extracts Plane 3 Graph DB nodes into an inline semantic graph.
 */

typedef enum { SX_ATOM = 0, SX_STR = 1, SX_LIST = 2 } SxKind;

typedef struct SxNode {
    SxKind kind;
    char *text;
    struct SxNode **items;
    int count;
    int cap;
    size_t src_start;
    size_t src_end;
    int line;
} SxNode;

typedef struct {
    const char *src;
    size_t pos;
    int line;
    int depth;
    bool err;
    char err_msg[256];
} SxParser;

static SxNode *sx_new(SxKind kind, int line) {
    SxNode *n = (SxNode *)calloc(1, sizeof(SxNode));
    if (n) { n->kind = kind; n->line = line; }
    return n;
}

static void sx_free(SxNode *n) {
    if (!n) return;
    free(n->text);
    for (int i = 0; i < n->count; i++) sx_free(n->items[i]);
    free(n->items);
    free(n);
}

static bool sx_push(SxNode *list, SxNode *child) {
    if (list->count >= list->cap) {
        int ncap = list->cap ? list->cap * 2 : 8;
        SxNode **nitems = (SxNode **)realloc(list->items, (size_t)ncap * sizeof(SxNode *));
        if (!nitems) return false;
        list->items = nitems;
        list->cap = ncap;
    }
    list->items[list->count++] = child;
    return true;
}

static void sx_skip_ws(SxParser *p) {
    for (;;) {
        char c = p->src[p->pos];
        if (c == ' ' || c == '\t' || c == '\r') { p->pos++; }
        else if (c == '\n') { p->pos++; p->line++; }
        else if (c == ';' || c == '#') {
            while (p->src[p->pos] && p->src[p->pos] != '\n') p->pos++;
        } else break;
    }
}

/*
 * A char literal, 'x' or '\x', kept verbatim as one atom for the backend lexer to
 * decode. It must be lexed here because the plain atom scan stops at ( ) ; # and
 * whitespace, which would split '(' or ' ' apart. Any single
 * character may follow the backslash.
 */
static SxNode *sx_parse_char_literal(SxParser *p) {
    size_t start = p->pos;
    int line = p->line;
    p->pos++; /* opening quote */
    if (p->src[p->pos] == '\\' && p->src[p->pos + 1]) p->pos++;
    if (p->src[p->pos] == '\n') p->line++;
    if (p->src[p->pos]) p->pos++; /* the character itself */
    if (p->src[p->pos] != '\'') {
        snprintf(p->err_msg, sizeof(p->err_msg), "line %d: unterminated character literal", line);
        p->err = true;
        return NULL;
    }
    p->pos++; /* closing quote */
    size_t len = p->pos - start;
    SxNode *n = sx_new(SX_ATOM, line);
    if (!n) {
        snprintf(p->err_msg, sizeof(p->err_msg), "line %d: out of memory", line);
        p->err = true;
        return NULL;
    }
    n->text = (char *)malloc(len + 1);
    if (!n->text) {
        sx_free(n);
        snprintf(p->err_msg, sizeof(p->err_msg), "line %d: out of memory", line);
        p->err = true;
        return NULL;
    }
    memcpy(n->text, p->src + start, len);
    n->text[len] = '\0';
    n->src_start = start;
    n->src_end = p->pos;
    return n;
}

static SxNode *sx_parse_one(SxParser *p) {
    sx_skip_ws(p);
    char c = p->src[p->pos];
    if (!c) return NULL;
    size_t start = p->pos;
    int line = p->line;

    if (c == '(') {
        if (++p->depth > 256) {
            snprintf(p->err_msg, sizeof(p->err_msg), "line %d: maximum nesting depth exceeded", line);
            p->err = true;
            p->depth--;
            return NULL;
        }
        p->pos++;
        SxNode *list = sx_new(SX_LIST, line);
        if (!list) {
            snprintf(p->err_msg, sizeof(p->err_msg), "line %d: out of memory", line);
            p->err = true;
            p->depth--;
            return NULL;
        }
        list->src_start = start;
        for (;;) {
            sx_skip_ws(p);
            if (!p->src[p->pos]) {
                snprintf(p->err_msg, sizeof(p->err_msg), "line %d: unterminated '('", line);
                p->err = true;
                p->depth--;
                return list;
            }
            if (p->src[p->pos] == ')') {
                p->pos++;
                list->src_end = p->pos;
                p->depth--;
                return list;
            }
            SxNode *ch = sx_parse_one(p);
            if (ch && !sx_push(list, ch)) {
                sx_free(ch);
                snprintf(p->err_msg, sizeof(p->err_msg), "line %d: out of memory", line);
                p->err = true;
                p->depth--;
                return list;
            }
            if (p->err) { p->depth--; return list; }
        }
    }

    if (c == '"') {
        p->pos++;
        size_t s0 = p->pos;
        while (p->src[p->pos] && p->src[p->pos] != '"') {
            if (p->src[p->pos] == '\\' && p->src[p->pos + 1]) {
                /* A backslash-newline still ends a source line; keep later diagnostics aligned */
                if (p->src[p->pos + 1] == '\n') p->line++;
                p->pos += 2;
            } else {
                if (p->src[p->pos] == '\n') p->line++;
                p->pos++;
            }
        }
        size_t len = p->pos - s0;
        if (p->src[p->pos] == '"') {
            p->pos++;
        } else {
            snprintf(p->err_msg, sizeof(p->err_msg), "line %d: unterminated string literal", line);
            p->err = true;
            return NULL;
        }
        SxNode *n = sx_new(SX_STR, line);
        if (!n) {
            snprintf(p->err_msg, sizeof(p->err_msg), "line %d: out of memory", line);
            p->err = true;
            return NULL;
        }
        n->text = (char *)malloc(len + 1);
        if (!n->text) {
            sx_free(n);
            snprintf(p->err_msg, sizeof(p->err_msg), "line %d: out of memory", line);
            p->err = true;
            return NULL;
        }
        memcpy(n->text, p->src + s0, len);
        n->text[len] = '\0';
        n->src_start = start;
        n->src_end = p->pos;
        return n;
    }

    if (c == '\'') return sx_parse_char_literal(p);

    if (c == ')') {
        snprintf(p->err_msg, sizeof(p->err_msg), "line %d: unexpected ')'", line);
        p->err = true;
        return NULL;
    }

    size_t a0 = p->pos;
    while (p->src[p->pos] && !isspace((unsigned char)p->src[p->pos]) &&
           p->src[p->pos] != '(' && p->src[p->pos] != ')' &&
           p->src[p->pos] != ';' && p->src[p->pos] != '#') {
        p->pos++;
    }
    size_t len = p->pos - a0;
    SxNode *n = sx_new(SX_ATOM, line);
    if (!n) {
        snprintf(p->err_msg, sizeof(p->err_msg), "line %d: out of memory", line);
        p->err = true;
        return NULL;
    }
    n->text = (char *)malloc(len + 1);
    if (!n->text) {
        sx_free(n);
        snprintf(p->err_msg, sizeof(p->err_msg), "line %d: out of memory", line);
        p->err = true;
        return NULL;
    }
    memcpy(n->text, p->src + a0, len);
    n->text[len] = '\0';
    n->src_start = start;
    n->src_end = p->pos;
    return n;
}

static bool sx_is_atom(const SxNode *n, const char *s) {
    return n && n->kind == SX_ATOM && n->text && strcmp(n->text, s) == 0;
}

static const char *sx_txt(const SxNode *n) {
    return (n && n->text) ? n->text : "";
}

typedef struct {
    char name[64];
    char params[16][64];
    int param_count;
    SxNode *body;
} SxMacro;

typedef struct {
    int nodes_created;
    int gensym_counter;   /* never reset, so renamed locals stay unique across the file */
    const char *active[64];
    int active_n;
    bool err;
    char err_msg[256];
} SxMacroCtx;

/*
 * Hygiene: a `let` inside a macro body that binds a non-parameter name is renamed
 * per expansion (tmp -> tmp__m3), so it can neither capture nor clobber a caller
 * variable of the same name passed in as an argument.
 */
#define SX_MAX_MACRO_LOCALS 32

typedef struct {
    char from[64];
    char to[80];
} SxRename;

typedef struct {
    SxRename items[SX_MAX_MACRO_LOCALS];
    int count;
} SxRenameSet;

static bool sx_is_macro_param(const SxMacro *m, const char *name) {
    for (int i = 0; i < m->param_count; i++) {
        if (strcmp(m->params[i], name) == 0) return true;
    }
    return false;
}

static const char *sx_find_rename(const SxRenameSet *ren, const char *name) {
    for (int i = 0; ren && i < ren->count; i++) {
        if (strcmp(ren->items[i].from, name) == 0) return ren->items[i].to;
    }
    return NULL;
}

static void sx_collect_macro_locals(const SxNode *n, const SxMacro *m, int gensym, SxRenameSet *ren,
                                    SxMacroCtx *ctx) {
    if (!n || n->kind != SX_LIST || ctx->err) return;
    if (n->count >= 3 && sx_is_atom(n->items[0], "let") && n->items[1]->kind == SX_ATOM) {
        const char *name = n->items[1]->text;
        if (!sx_is_macro_param(m, name) && !sx_find_rename(ren, name)) {
            if (ren->count >= SX_MAX_MACRO_LOCALS || strlen(name) >= sizeof(ren->items[0].from)) {
                ctx->err = true;
                snprintf(ctx->err_msg, sizeof(ctx->err_msg),
                         "line %d: macro '%s' binds too many locals or too long a local name", n->line, m->name);
                return;
            }
            SxRename *r = &ren->items[ren->count++];
            snprintf(r->from, sizeof(r->from), "%s", name);
            snprintf(r->to, sizeof(r->to), "%s__m%d", name, gensym);
        }
    }
    for (int i = 0; i < n->count; i++) sx_collect_macro_locals(n->items[i], m, gensym, ren, ctx);
}

#define SX_MAX_AST_DEPTH 512

/* True if item i of list n is a call target, struct member name, or type name, which a
 * macro-local `let` rename must not touch: slot 0 of any form, (arrow/dot/field/offsetof
 * p x), (struct T), (sizeof T), (offsetof T x), (array N T). */
static bool sx_is_non_var_slot(const SxNode *n, int i) {
    if (n->kind != SX_LIST || n->count == 0 || n->items[0]->kind != SX_ATOM) return false;
    if (i == 0) return true;
    const char *hd = n->items[0]->text;
    if (i == 1) {
        return strcmp(hd, "struct") == 0 || strcmp(hd, "sizeof") == 0 || strcmp(hd, "offsetof") == 0;
    }
    if (i == 2 && n->count >= 3) {
        return strcmp(hd, "arrow") == 0 || strcmp(hd, "dot") == 0 || strcmp(hd, "field") == 0 ||
               strcmp(hd, "offsetof") == 0 || strcmp(hd, "array") == 0;
    }
    return false;
}

/* Clones a macro body, substituting arguments for parameters and applying `ren`.
 * With m == NULL it is a plain deep copy (used for the argument trees themselves). */
static SxNode *sx_clone_subst(const SxNode *n, const SxMacro *m, SxNode **args, int argc,
                              const SxRenameSet *ren, SxMacroCtx *ctx, int depth) {
    if (!n || ctx->err) return NULL;
    if (depth > SX_MAX_AST_DEPTH) {
        ctx->err = true;
        snprintf(ctx->err_msg, sizeof(ctx->err_msg),
                 "line %d: macro expansion exceeded maximum AST depth (%d)", n->line, SX_MAX_AST_DEPTH);
        return NULL;
    }
    if (++ctx->nodes_created > 65536) {
        ctx->err = true;
        snprintf(ctx->err_msg, sizeof(ctx->err_msg), "line %d: macro expansion exceeded maximum node limit (65536)", n->line);
        return NULL;
    }
    const char *renamed = NULL;
    if (m && n->kind == SX_ATOM) {
        for (int i = 0; i < m->param_count && i < argc; i++) {
            if (strcmp(n->text, m->params[i]) == 0) {
                return sx_clone_subst(args[i], NULL, NULL, 0, NULL, ctx, depth + 1);
            }
        }
        renamed = sx_find_rename(ren, n->text);
    }
    SxNode *c = sx_new(n->kind, n->line);
    if (!c) {
        ctx->err = true;
        snprintf(ctx->err_msg, sizeof(ctx->err_msg), "line %d: out of memory", n->line);
        return NULL;
    }
    const char *text = renamed ? renamed : n->text;
    if (text) {
        size_t l = strlen(text);
        c->text = (char *)malloc(l + 1);
        if (!c->text) {
            sx_free(c);
            ctx->err = true;
            snprintf(ctx->err_msg, sizeof(ctx->err_msg), "line %d: out of memory", n->line);
            return NULL;
        }
        memcpy(c->text, text, l + 1);
    }
    for (int i = 0; i < n->count; i++) {
        const SxRenameSet *child_ren = sx_is_non_var_slot(n, i) ? NULL : ren;
        SxNode *ch = sx_clone_subst(n->items[i], m, args, argc, child_ren, ctx, depth + 1);
        if (ctx->err) { sx_free(ch); sx_free(c); return NULL; }
        if (!sx_push(c, ch)) {
            sx_free(ch);
            sx_free(c);
            ctx->err = true;
            snprintf(ctx->err_msg, sizeof(ctx->err_msg), "line %d: out of memory", n->line);
            return NULL;
        }
    }
    return c;
}

static SxNode *sx_expand_macros(SxNode *n, SxMacro *macros, int mcnt, int depth, SxMacroCtx *ctx) {
    if (!n || ctx->err || n->kind != SX_LIST || n->count == 0) return n;
    for (int i = 0; i < n->count; i++) {
        n->items[i] = sx_expand_macros(n->items[i], macros, mcnt, depth, ctx);
        if (ctx->err) return n;
    }
    if (n->items[0]->kind == SX_ATOM) {
        const char *hd = n->items[0]->text;
        for (int i = mcnt - 1; i >= 0; i--) {
            if (strcmp(macros[i].name, hd) == 0) {
                for (int a = 0; a < ctx->active_n; a++) {
                    if (strcmp(ctx->active[a], hd) == 0) {
                        ctx->err = true;
                        snprintf(ctx->err_msg, sizeof(ctx->err_msg), "line %d: recursive macro expansion of '%s'", n->line, hd);
                        return n;
                    }
                }
                if (depth >= 32 || ctx->active_n >= 64) {
                    ctx->err = true;
                    snprintf(ctx->err_msg, sizeof(ctx->err_msg), "line %d: macro expansion depth limit exceeded for '%s'", n->line, hd);
                    return n;
                }
                if (n->count - 1 != macros[i].param_count) {
                    ctx->err = true;
                    snprintf(ctx->err_msg, sizeof(ctx->err_msg), "line %d: macro '%s' expects %d args, got %d",
                             n->line, hd, macros[i].param_count, n->count - 1);
                    return n;
                }
                SxRenameSet ren;
                ren.count = 0;
                sx_collect_macro_locals(macros[i].body, &macros[i], ++ctx->gensym_counter, &ren, ctx);
                SxNode *exp = sx_clone_subst(macros[i].body, &macros[i], &n->items[1], n->count - 1, &ren, ctx, 0);
                sx_free(n);
                if (ctx->err) { sx_free(exp); return NULL; }
                ctx->active[ctx->active_n++] = macros[i].name;
                exp = sx_expand_macros(exp, macros, mcnt, depth + 1, ctx);
                ctx->active_n--;
                return exp;
            }
        }
    }
    return n;
}

static bool is_binop(const char *op) {
    return strcmp(op, "+") == 0 || strcmp(op, "-") == 0 || strcmp(op, "*") == 0 ||
           strcmp(op, "/") == 0 || strcmp(op, "%") == 0 || strcmp(op, "&") == 0 ||
           strcmp(op, "|") == 0 || strcmp(op, "^") == 0 || strcmp(op, "<<") == 0 ||
           strcmp(op, ">>") == 0 || strcmp(op, ">>>") == 0 || strcmp(op, "==") == 0 || strcmp(op, "!=") == 0 ||
           strcmp(op, "<") == 0 || strcmp(op, "<=") == 0 || strcmp(op, ">") == 0 ||
           strcmp(op, ">=") == 0 || strcmp(op, "&&") == 0 || strcmp(op, "||") == 0;
}

/*
 * Lowering output. Every construct is written on the line of the .lats node it came
 * from (nodes sharing a source line share an output line), so diagnostics from the
 * backend parsers report .lats line numbers without needing a line map. Both backend
 * parsers treat newlines as plain whitespace, which is what makes this safe.
 */
typedef struct {
    char name[64];
    int  arity;
} LatsAdtVar;

typedef struct {
    char       name[64];
    LatsAdtVar vars[32];
    int        var_count;
    int        max_arity;
} LatsAdt;

typedef struct {
    char    name[64];
    char    tparams[8][64];
    int     tparam_count;
    SxNode *form; /* cloned (generic-fn ...) AST owned by LatsOut */
} LatsGeneric;

/* A growable list of names; used for the declared callables and the calls to check */
typedef struct {
    char **names;
    int   *lines;
    int    count;
    int    cap;
} LatsNameList;

typedef struct {
    FILE *out;
    FILE *lifted;      /* side stream for auto-lifted Plane-1/2 tables/kernels/plans */
    int lifted_id;
    const char *path;
    int line;          /* 1-based line currently being written */
    int depth;         /* current AST recursion depth in emit_expr / emit_stmt */
    bool line_empty;   /* nothing written on `line` yet, so no separator is needed */
    bool in_machine;   /* true only while lowering a hardware (machine ...) transition */
    bool in_fn_body;   /* lowering a Plane-0 fn body, where calls are checked against declarations */
    bool has_imports;  /* an (import ...) may declare names this file cannot see */
    unsigned slice_mask; /* emitted bounds-checked slice helpers */
    char helper_tag[16]; /* per-file suffix of lifted helper names: imported files lift their own */
    LatsNameList declared; /* fns, externs, plans, ... this file defines (callable by name) */
    LatsNameList calls;    /* every plain call in a fn body, checked once all forms are seen */
    LatsNameList user_fns; /* (fn ...) / (extern ...) names, prescanned before lowering */
    LatsAdt adts[64];
    int adt_count;
    LatsGeneric generics[64];
    int generic_count;
    bool err;
} LatsOut;

/*
 * Deep-copies a generic-fn template with type parameters replaced by `concrete` (also in
 * at_T / put_T / slice-at-T / slice-put-T names). The template's own name becomes
 * `self_alias`, so a self-recursive generic calls its specialization: the template name
 * has no code of its own and used to fail only at link time.
 */
static SxNode *sx_clone_subst_types(const SxNode *n, char tparams[8][64], const char *const *concrete, int nt,
                                    const char *self_name, const char *self_alias) {
    if (!n) return NULL;
    SxNode *c = (SxNode *)calloc(1, sizeof(SxNode));
    if (!c) return NULL;
    c->kind = n->kind;
    c->line = n->line;
    if (n->text) {
        const char *rep = NULL;
        char buf[128];
        if (n->kind == SX_ATOM) {
            for (int i = 0; i < nt; i++) {
                if (strcmp(n->text, tparams[i]) == 0) { rep = concrete[i]; break; }
            }
            if (!rep && self_name && strcmp(n->text, self_name) == 0) rep = self_alias;
            /* Also support typed-op suffix substitution: at_T, put_T, slice-at-T, slice-put-T */
            if (!rep) {
                static const char *const pfxs[] = { "at_", "put_", "slice-at-", "slice-put-" };
                for (int p = 0; p < 4 && !rep; p++) {
                    size_t pl = strlen(pfxs[p]);
                    if (strncmp(n->text, pfxs[p], pl) == 0) {
                        const char *suf = n->text + pl;
                        for (int i = 0; i < nt; i++) {
                            if (strcmp(suf, tparams[i]) == 0) {
                                snprintf(buf, sizeof(buf), "%s%s", pfxs[p], concrete[i]);
                                rep = buf;
                                break;
                            }
                        }
                    }
                }
            }
        }
        const char *src = rep ? rep : n->text;
        size_t sl = strlen(src);
        c->text = (char *)malloc(sl + 1);
        if (c->text) memcpy(c->text, src, sl + 1);
    }
    if (n->count > 0) {
        c->items = (SxNode **)calloc((size_t)n->count, sizeof(SxNode *));
        c->count = n->count;
        c->cap = n->count;
        for (int i = 0; i < n->count; i++) {
            c->items[i] = sx_clone_subst_types(n->items[i], tparams, concrete, nt, self_name, self_alias);
        }
    }
    return c;
}

/*
 * Bounds-checked slices: struct LatSlice { ptr, len, esz } where len counts elements and
 * esz is the element size in bytes recorded by (slice-init s ptr len T). Every typed
 * access checks the index and that T has the recorded size, so a u64 access cannot run
 * past a slice set up for bytes. The checks live in lifted helper fns (_lats_slice_*).
 */
static const char *const SLICE_TY_NAMES[5] = { "u8", "u16", "u32", "u64", "f32" };
static const int SLICE_TY_SIZES[5] = { 1, 2, 4, 8, 4 };

static int slice_ty_index(const char *suf) {
    for (int i = 0; i < 5; i++) if (strcmp(suf, SLICE_TY_NAMES[i]) == 0) return i;
    return -1;
}

typedef enum { SLICE_AT, SLICE_PUT, SLICE_SUB, SLICE_INDEX_OK, SLICE_SUB_OK } SliceHelper;

/* Bit in o->slice_mask for a helper (typed ones get one bit per element type) */
static unsigned slice_helper_bit(SliceHelper kind, int ty_idx) {
    switch (kind) {
    case SLICE_AT: return 1u << ty_idx;
    case SLICE_PUT: return 1u << (5 + ty_idx);
    case SLICE_SUB: return 1u << 10;
    case SLICE_INDEX_OK: return 1u << 11;
    case SLICE_SUB_OK: return 1u << 12;
    }
    return 0;
}

/* The conditions are written once here and shared by the accessors and the call-site checks */
#define SLICE_INDEX_OK_COND "idx >= 0 && idx < s->len && s->esz == esz"
/* start > len first, so `len - start` cannot be negative; `start + sublen` could overflow.
 * A stride of 0 means "the source's element size". */
#define SLICE_SUB_OK_COND \
    "start >= 0 && sublen >= 0 && start <= src->len && sublen <= src->len - start && " \
    "(stride == 0 || stride == src->esz)"

static void ensure_slice_helper(LatsOut *o, SliceHelper kind, int ty_idx) {
    unsigned bit = slice_helper_bit(kind, ty_idx);
    if (o->slice_mask & bit) return;
    o->slice_mask |= bit;
    const char *t = SLICE_TY_NAMES[ty_idx];
    int esz = SLICE_TY_SIZES[ty_idx];
    switch (kind) {
    case SLICE_INDEX_OK:
        fprintf(o->lifted, "\nfn _lats_slice_index_ok%s(s: LatSlice, idx, esz) {\n"
                           "  if " SLICE_INDEX_OK_COND " { return 1 }\n  return 0\n}\n", o->helper_tag);
        break;
    case SLICE_SUB_OK:
        fprintf(o->lifted, "\nfn _lats_slice_sub_ok%s(src: LatSlice, start, sublen, stride) {\n"
                           "  if " SLICE_SUB_OK_COND " { return 1 }\n  return 0\n}\n", o->helper_tag);
        break;
    /* `checked` is the caller's own assert (see emit_slice_call); the helpers check again
     * because a caller with side-effecting operands cannot evaluate them twice */
    case SLICE_AT:
        fprintf(o->lifted,
                "\nfn _lats_slice_at_%s%s(s: LatSlice, idx, checked) {\n"
                "  let esz = %d\n"
                "  if !(" SLICE_INDEX_OK_COND ") { assert(0) }\n"
                "  return at_%s(s->ptr, idx)\n}\n", t, o->helper_tag, esz, t);
        break;
    case SLICE_PUT:
        fprintf(o->lifted,
                "\nfn _lats_slice_put_%s%s(s: LatSlice, idx, val, checked) {\n"
                "  let esz = %d\n"
                "  if !(" SLICE_INDEX_OK_COND ") { assert(0) }\n"
                "  put_%s(s->ptr, idx, val)\n"
                "  return 0\n}\n", t, o->helper_tag, esz, t);
        break;
    case SLICE_SUB:
        fprintf(o->lifted,
                "\nfn _lats_slice_sub%s(dst: LatSlice, src: LatSlice, start, sublen, stride, checked) {\n"
                "  if !(" SLICE_SUB_OK_COND ") { assert(0) }\n"
                "  dst->ptr = src->ptr + start * src->esz\n"
                "  dst->len = sublen\n"
                "  dst->esz = src->esz\n"
                "  return 0\n}\n", o->helper_tag);
        break;
    }
}

/* Moves forward to `src_line` (never back) and separates from text already on the line */
static void lats_at(LatsOut *o, int src_line) {
    while (o->line < src_line) {
        fputc('\n', o->out);
        o->line++;
        o->line_empty = true;
    }
    if (!o->line_empty) fputc(' ', o->out);
    o->line_empty = false;
}

/* Writes `s` on the current line, after a separator */
static void lats_word(LatsOut *o, const char *s) {
    lats_at(o, o->line);
    fputs(s, o->out);
}

static void lats_error(LatsOut *o, const SxNode *n, const char *fmt, const char *arg) {
    fprintf(stderr, "%s:%d: .lats error: ", o->path, n ? n->line : o->line);
    fprintf(stderr, fmt, arg);
    fprintf(stderr, "\n");
    o->err = true;
}

static void emit_expr(LatsOut *o, const SxNode *n);

/* Writes an epilogue S-expression back out for the backend's epilogue parser, every node on its
 * source line (lats_at only ever moves forward), so the backend reports .lats line numbers. */
static void emit_sexpr_on_lines(LatsOut *o, const SxNode *n) {
    if (o->err) return;
    lats_at(o, n->line);
    if (n->kind == SX_STR) {
        lats_error(o, n, "%s", "strings are not allowed in epilogue clauses");
        return;
    }
    if (n->kind == SX_ATOM) {
        fputs(n->text, o->out);
        return;
    }
    fputc('(', o->out);
    for (int i = 0; i < n->count; i++) emit_sexpr_on_lines(o, n->items[i]);
    fputc(')', o->out);
}

/* Clauses items[first..] of a form, each a list, as one parenthesised group */
static void emit_epilogue_clauses(LatsOut *o, const SxNode *form, int first, const char *what) {
    if (first >= form->count) {
        lats_error(o, form, "%s needs at least one clause such as (out name bf16 expr)", what);
        return;
    }
    fputs(" (", o->out);
    for (int i = first; i < form->count && !o->err; i++) {
        const SxNode *cl = form->items[i];
        if (cl->kind != SX_LIST || cl->count == 0 || cl->items[0]->kind != SX_ATOM) {
            lats_error(o, cl, "%s clauses are lists like (out name bf16 expr) or (let name expr)", what);
            return;
        }
        emit_sexpr_on_lines(o, cl);
    }
    fputc(')', o->out);
}

/* Text of an operand that must be a plain atom. A list there used to lower to nothing. */
static const char *lats_atom(LatsOut *o, const SxNode *n) {
    if (n && n->kind == SX_ATOM) return n->text;
    lats_error(o, n, "%s", "expected a name or number here, got a list or string");
    return "";
}

/* The head of a form names it; anything else would make the whole form vanish */
static bool has_named_head(LatsOut *o, const SxNode *n) {
    if (n->count > 0 && n->items[0]->kind == SX_ATOM) return true;
    lats_error(o, n, "%s", "a form must start with a name (use (do ...) to group statements)");
    return false;
}

/* ---- Call checking ----------------------------------------------------------------
 * Any `(op ...)` the frontend does not lower itself becomes a backend call `op(...)`,
 * and the backend treats an unknown callee as an external symbol. A typo or a
 * malformed form like `(iota)` would then
 * compile and fail only at link time, without a source line. So the frontend checks
 * every plain call in a fn body: the callee must be a name this file declares, or a
 * backend builtin. Declarations may come after their first call, so the check runs
 * once the whole file has been lowered. */

static bool name_list_add(LatsNameList *l, const char *name, int line) {
    if (l->count >= l->cap) {
        int ncap = l->cap ? l->cap * 2 : 64;
        char **nnames = (char **)realloc(l->names, (size_t)ncap * sizeof(char *));
        if (!nnames) return false;
        l->names = nnames;
        int *nlines = (int *)realloc(l->lines, (size_t)ncap * sizeof(int));
        if (!nlines) return false;
        l->lines = nlines;
        l->cap = ncap;
    }
    char *copy = strdup(name);
    if (!copy) return false;
    l->names[l->count] = copy;
    l->lines[l->count] = line;
    l->count++;
    return true;
}

static bool name_list_has(const LatsNameList *l, const char *name) {
    for (int i = 0; i < l->count; i++) {
        if (strcmp(l->names[i], name) == 0) return true;
    }
    return false;
}

static void name_list_free(LatsNameList *l) {
    for (int i = 0; i < l->count; i++) free(l->names[i]);
    free(l->names);
    free(l->lines);
    memset(l, 0, sizeof(*l));
}

/* Records a name a fn body may call (fn, extern, plan, generated constructor, ...) */
static void lats_declare(LatsOut *o, const char *name) {
    if (!name_list_add(&o->declared, name, 0)) {
        lats_error(o, NULL, "%s", "out of memory");
    }
}

/* Builtins the backend expands itself (unified_compiler.c, p0_build.inc, p0_ptx.c). */
static const char *const BACKEND_BUILTINS[] = {
    "abs", "add32", "aesdec", "aesdeclast", "aesenc", "aesenclast", "aesimc", "assert", "at",
    "ballot_sync", "bar_sync", "bar_warp_sync", "bit_and", "bit_or", "bit_shl", "bit_shr", "bit_xor",
    "bounds_check", "bswap16", "bswap32", "bswap64", "bzhi64", "call_fn", "cas32", "cas64", "clamp",
    "cli", "clz64", "compiler_fence", "cos", "crc32q", "ctz64", "dFdx", "dFdy", "exp", "floor", "fma", "fn_addr",
    "fract", "hlt", "image_load", "inb", "inl", "invlpg", "inw", "lgdt", "lidt", "ltr", "max",
    "mfence", "min", "not32", "offsetof", "outb", "outl", "outw", "pause", "pclmulqdq", "pext64",
    "popcnt64", "pow", "prefetch", "put", "rdmsr", "rdtsc", "rdtscp", "rol32", "rol64", "ror32",
    "ror64", "select", "shader_len", "shader_ptr", "shared_load", "sin", "sizeof", "smulh64",
    "spirv_len", "spirv_ptr", "sqrt", "sqrtf", "ssbo_load", "sti", "sub32", "swapgs", "syscall",
    "udiv", "udiv64", "uge", "ugt", "ule", "ult", "umod", "umulh64", "urem64", "va_arg", "vmrun",
    "wrmsr", "load8", "load16", "load32", "load64", "store8", "store16", "store32", "store64",
    /* synthesized by alg_emit.inc when called */
    "adx_add128", "f16_to_f32", "rdrand64", "rdseed64", "vaesdec256", "vaesenc256", "vpclmul256",
};

/* Builtin families: typed memory, scalar float, SIMD, atomics, GPU and crypto intrinsics */
static const char *const BACKEND_BUILTIN_PREFIXES[] = {
    "at_", "put_", "f32_", "f64_", "f32x8_", "f64x4_", "i32x8_", "i64x4_", "u32x4_", "u8x16_",
    "u8x32_", "simd_", "atomic_", "smem_", "gpu_", "cp_async_", "shfl_", "ld_global_",
    "st_global_", "ldmatrix_", "mma_", "membar_", "cvt_", "sample", "warp_vote_", "read_cr",
    "write_cr", "sha256", "__lat_", "_lats_", "syscall",
};

static bool is_backend_builtin(const char *name) {
    for (size_t i = 0; i < sizeof(BACKEND_BUILTINS) / sizeof(BACKEND_BUILTINS[0]); i++) {
        if (strcmp(name, BACKEND_BUILTINS[i]) == 0) return true;
    }
    for (size_t i = 0; i < sizeof(BACKEND_BUILTIN_PREFIXES) / sizeof(BACKEND_BUILTIN_PREFIXES[0]); i++) {
        const char *pfx = BACKEND_BUILTIN_PREFIXES[i];
        if (strncmp(name, pfx, strlen(pfx)) == 0) return true;
    }
    return false;
}

/* Statement forms and their syntax, for "malformed" and "not a value" diagnostics */
static const char *const STATEMENT_FORMS[][2] = {
    { "let", "(let name value)" },
    { "set", "(set target value)" },
    { "if", "(if cond then [else])" },
    { "do", "(do stmt...)" },
    { "iterate", "(iterate i count body...)" },
    { "fix", "(fix i count until-cond body...)" },
    { "fold", "(fold (i count) ((acc init) ...) [until cond] body... (next value...))" },
    { "next", "(next value...)" },
    { "while", "(while cond body...)" },
    { "break", "(break)" },
    { "continue", "(continue)" },
    { "slice-init", "(slice-init s ptr len elem-type)" },
    { "match", "(match Type value (Pattern body...) ...)" },
    { "map", "(map (out (v buf) ...) count expr)" },
    { "switch", "(switch value (case v body...) ... (default body...))" },
    { "return", "(return [value])" },
    { "where", "(where pred)" },
    { "discard", "(discard pred)" },
    { "emit", "(emit name value)" },
    { "require", "(require cond)" },
};

static const char *statement_form_usage(const char *name) {
    for (size_t i = 0; i < sizeof(STATEMENT_FORMS) / sizeof(STATEMENT_FORMS[0]); i++) {
        if (strcmp(name, STATEMENT_FORMS[i][0]) == 0) return STATEMENT_FORMS[i][1];
    }
    return NULL;
}

/* Expression forms the frontend lowers itself; reaching the call fallback means a bad shape */
static const char *expression_form_usage(const char *name) {
    static const char *const FORMS[][2] = {
        { "gather", "(gather dst src indices count)" },
        { "scatter", "(scatter dst values indices count)" },
        { "compact", "(compact dst src mask count)" },
        { "iota", "(iota buf count) or (iota buf count start step)" },
        { "fill", "(fill buf count value)" },
        { "copy", "(copy dst src count)" },
        { "reduce", "(reduce sum|min|max buf count)" },
        { "idx", "(idx array index)" },
        { "arrow", "(arrow ptr field)" },
        { "dot", "(dot value field)" },
        { "addr", "(addr place)" },
        { "not", "(not x)" },
        { "!", "(! x)" },
        { "~", "(~ x)" },
        { "-", "(- x) or (- a b ...)" },
        { "slice-len", "(slice-len s)" },
        { "slice-ptr", "(slice-ptr s)" },
        { "slice-sub", "(slice-sub dst src start len [stride])" },
        { "mmio-read", "(mmio-read reg offset)" },
        { "mmio-write", "(mmio-write reg offset value)" },
    };
    for (size_t i = 0; i < sizeof(FORMS) / sizeof(FORMS[0]); i++) {
        if (strcmp(name, FORMS[i][0]) == 0) return FORMS[i][1];
    }
    if (strncmp(name, "slice-at-", 9) == 0) return "(slice-at-T s index)";
    if (strncmp(name, "slice-put-", 10) == 0) return "(slice-put-T s index value)";
    if (is_binop(name)) return "two or more operands: (op a b ...)";
    return NULL;
}

static void lats_error_usage(LatsOut *o, const SxNode *n, const char *what, const char *name,
                             const char *usage) {
    char msg[320];
    snprintf(msg, sizeof(msg), "%s '%s': expected %s", what, name, usage);
    lats_error(o, n, "%s", msg);
}

/* Is n the name of a generic-fn template (callable only through a specialization)? */
static bool is_generic_name(const LatsOut *o, const char *name) {
    for (int i = 0; i < o->generic_count; i++) {
        if (strcmp(o->generics[i].name, name) == 0) return true;
    }
    return false;
}

/* After the whole file is lowered: every recorded call must reach a declaration */
static void check_recorded_calls(LatsOut *o) {
    for (int i = 0; i < o->calls.count && !o->err; i++) {
        const char *name = o->calls.names[i];
        int line = o->calls.lines[i];
        if (name_list_has(&o->declared, name)) continue;
        char msg[320];
        if (is_generic_name(o, name)) {
            snprintf(msg, sizeof(msg),
                     "generic-fn '%s' has no code of its own: call a (specialize %s (Type...) [name]) instance",
                     name, name);
        } else if (is_backend_builtin(name) || o->has_imports) {
            /* An imported file may declare it; the backend reports it if not */
            continue;
        } else {
            /* Existing programs (strata-lattice, for one) call libc without an extern, and a
             * library file may rely on an extern declared by the file that imports it. So this
             * stays a warning with the source line: a typo still fails, at link time. */
            fprintf(stderr, "%s:%d: .lats warning: call to undeclared function '%s' is linked as an extern; "
                            "declare it with (extern ...) or define it with (fn ...)\n", o->path, line, name);
            continue;
        }
        fprintf(stderr, "%s:%d: .lats error: %s\n", o->path, line, msg);
        o->err = true;
    }
}

/*
 * The fallback for `(op args...)` that no form above lowered: a call. Language keywords
 * are diagnosed here, before their operands are lowered as if they were arguments.
 */
static void emit_call(LatsOut *o, const SxNode *n, const char *op) {
    /* Older programs may name a fn like a newer keyword (fill, map, fix, ...); a call
     * of it with a shape the keyword form does not take is still that fn */
    if (name_list_has(&o->user_fns, op)) goto plain_call;
    if (strcmp(op, "if") == 0) {
        lats_error(o, n, "%s", "'if' is a statement and has no value; use (select cond a b) for a value");
        return;
    }
    const char *usage = expression_form_usage(op);
    if (usage) { lats_error_usage(o, n, "malformed", op, usage); return; }
    if (statement_form_usage(op)) {
        lats_error(o, n, "'%s' is a statement and cannot be used as a value", op);
        return;
    }
plain_call:
    if (o->in_fn_body && !name_list_add(&o->calls, op, n->line)) {
        lats_error(o, n, "%s", "out of memory");
        return;
    }
    fprintf(o->out, "%s(", op);
    for (int i = 1; i < n->count; i++) {
        if (i > 1) fprintf(o->out, ", ");
        emit_expr(o, n->items[i]);
    }
    fprintf(o->out, ")");
}

static bool is_comparison(const char *op) {
    return strcmp(op, "==") == 0 || strcmp(op, "!=") == 0 || strcmp(op, "<") == 0 ||
           strcmp(op, "<=") == 0 || strcmp(op, ">") == 0 || strcmp(op, ">=") == 0;
}

/* Binary operator chain without the outer parentheses: (+ a b c) -> a + b + c */
static void emit_binop_chain(LatsOut *o, const SxNode *n) {
    emit_expr(o, n->items[1]);
    for (int i = 2; i < n->count; i++) {
        fprintf(o->out, " %s ", n->items[0]->text);
        emit_expr(o, n->items[i]);
    }
}

static bool is_binop_form(const SxNode *n) {
    return n && n->kind == SX_LIST && n->count >= 3 && n->items[0]->kind == SX_ATOM && is_binop(n->items[0]->text);
}

/* Can n be evaluated a second time without changing the program (no calls or stores)? */
static bool is_pure_operand(const SxNode *n) {
    if (n->kind == SX_ATOM) return true;
    if (n->kind != SX_LIST || n->count < 2 || n->items[0]->kind != SX_ATOM) return false;
    const char *op = n->items[0]->text;
    bool reads_only = is_binop(op) || strcmp(op, "!") == 0 || strcmp(op, "not") == 0 || strcmp(op, "~") == 0 ||
                      strcmp(op, "arrow") == 0 || strcmp(op, "dot") == 0 || strcmp(op, "idx") == 0;
    if (!reads_only) return false;
    for (int i = 1; i < n->count; i++) {
        if (!is_pure_operand(n->items[i])) return false;
    }
    return true;
}

static void emit_args(LatsOut *o, const SxNode *n, int from, int to) {
    for (int i = from; i < to; i++) {
        if (i > from) fprintf(o->out, ", ");
        emit_expr(o, n->items[i]);
    }
}

/*
 * (slice-at-T s i), (slice-put-T s i v), (slice-sub dst src start len [stride]).
 * The helper's own assert would report the helper's line, so when the checked operands
 * are pure the call passes `assert(<check>)` as its last argument, which fails on the
 * caller's line before the helper runs.
 */
static void emit_slice_access(LatsOut *o, const SxNode *n, const char *op) {
    bool is_sub = strcmp(op, "slice-sub") == 0;
    int ti = 0;
    if (!is_sub) {
        bool is_at = strncmp(op, "slice-at-", 9) == 0;
        const char *ty = op + (is_at ? 9 : 10);
        ti = slice_ty_index(ty);
        if (ti < 0) { lats_error(o, n, "unknown slice element type '%s' (u8, u16, u32, u64 or f32)", ty); return; }
        ensure_slice_helper(o, is_at ? SLICE_AT : SLICE_PUT, ti);
        fprintf(o->out, "_lats_slice_%s_%s%s(", is_at ? "at" : "put", SLICE_TY_NAMES[ti], o->helper_tag);
        emit_args(o, n, 1, n->count);
        if (is_pure_operand(n->items[1]) && is_pure_operand(n->items[2])) {
            ensure_slice_helper(o, SLICE_INDEX_OK, 0);
            fprintf(o->out, ", assert(_lats_slice_index_ok%s(", o->helper_tag);
            emit_args(o, n, 1, 3);
            fprintf(o->out, ", %d)))", SLICE_TY_SIZES[ti]);
        } else {
            fprintf(o->out, ", 1)");
        }
        return;
    }
    ensure_slice_helper(o, SLICE_SUB, 0);
    fprintf(o->out, "_lats_slice_sub%s(", o->helper_tag);
    emit_args(o, n, 1, n->count);
    if (n->count == 5) fprintf(o->out, ", 0");
    bool pure = true;
    for (int i = 2; i < n->count; i++) pure = pure && is_pure_operand(n->items[i]);
    if (pure) {
        ensure_slice_helper(o, SLICE_SUB_OK, 0);
        fprintf(o->out, ", assert(_lats_slice_sub_ok%s(", o->helper_tag);
        emit_args(o, n, 2, n->count);
        fprintf(o->out, n->count == 5 ? ", 0)))" : ")))");
    } else {
        fprintf(o->out, ", 1)");
    }
}

static void emit_expr_inner(LatsOut *o, const SxNode *n) {
    if (!n || o->err) return;
    if (n->kind == SX_ATOM) {
        fprintf(o->out, "%s", n->text);
        return;
    }
    if (n->kind == SX_STR) {
        fprintf(o->out, "\"%s\"", n->text);
        /* Raw newlines inside the literal advance the output line like the source */
        for (const char *c = n->text; *c; c++) {
            if (*c == '\n') o->line++;
        }
        return;
    }
    if (!has_named_head(o, n)) return;
    const char *op = n->items[0]->text;

    if (strcmp(op, "-") == 0 && n->count == 2) {
        fprintf(o->out, "(-"); emit_expr(o, n->items[1]); fprintf(o->out, ")");
        return;
    }
    if ((strcmp(op, "!") == 0 || strcmp(op, "not") == 0) && n->count == 2) {
        fprintf(o->out, "(!"); emit_expr(o, n->items[1]); fprintf(o->out, ")");
        return;
    }
    if (strcmp(op, "~") == 0 && n->count == 2) {
        fprintf(o->out, "(~"); emit_expr(o, n->items[1]); fprintf(o->out, ")");
        return;
    }
    if (strcmp(op, "addr") == 0 && n->count == 2) {
        fprintf(o->out, "(&"); emit_expr(o, n->items[1]); fprintf(o->out, ")");
        return;
    }
    if (is_comparison(op) && n->count > 3) {
        /* A left fold would compare the first result (0 or 1) with the third operand */
        lats_error(o, n, "'%s' takes two operands; combine comparisons with (&& ...)", op);
        return;
    }
    if (is_binop_form(n)) {
        /* Support n-ary (+ a b c ...) cleanly! */
        fprintf(o->out, "(");
        emit_binop_chain(o, n);
        fprintf(o->out, ")");
        return;
    }
    if (strcmp(op, "idx") == 0 && n->count == 3) {
        emit_expr(o, n->items[1]);
        fprintf(o->out, "[");
        emit_expr(o, n->items[2]);
        fprintf(o->out, "]");
        return;
    }
    if (strcmp(op, "arrow") == 0 && n->count == 3) {
        emit_expr(o, n->items[1]);
        fprintf(o->out, "->%s", lats_atom(o, n->items[2]));
        return;
    }
    if (strcmp(op, "dot") == 0 && n->count == 3) {
        emit_expr(o, n->items[1]);
        fprintf(o->out, ".%s", lats_atom(o, n->items[2]));
        return;
    }
    if (strcmp(op, "gather") == 0 && n->count == 5) {
        fprintf(o->out, "__lat_alg_gather(");
        emit_expr(o, n->items[1]); fprintf(o->out, ", ");
        emit_expr(o, n->items[2]); fprintf(o->out, ", ");
        emit_expr(o, n->items[3]); fprintf(o->out, ", ");
        emit_expr(o, n->items[4]); fprintf(o->out, ")");
        return;
    }
    if (strcmp(op, "scatter") == 0 && n->count == 5) {
        fprintf(o->out, "__lat_alg_scatter(");
        emit_expr(o, n->items[1]); fprintf(o->out, ", ");
        emit_expr(o, n->items[2]); fprintf(o->out, ", ");
        emit_expr(o, n->items[3]); fprintf(o->out, ", ");
        emit_expr(o, n->items[4]); fprintf(o->out, ")");
        return;
    }
    if (strcmp(op, "compact") == 0 && n->count == 5) {
        fprintf(o->out, "__lat_alg_compact(");
        emit_expr(o, n->items[1]); fprintf(o->out, ", ");
        emit_expr(o, n->items[2]); fprintf(o->out, ", ");
        emit_expr(o, n->items[3]); fprintf(o->out, ", ");
        emit_expr(o, n->items[4]); fprintf(o->out, ")");
        return;
    }
    if (strcmp(op, "mmio-read") == 0 && n->count == 3) {
        if (!o->in_machine) { lats_error(o, n, "%s", "mmio-read is only allowed inside a hardware (machine ...) transition"); return; }
        fprintf(o->out, "__lat_mmio_read32(");
        emit_expr(o, n->items[1]); fprintf(o->out, ", ");
        emit_expr(o, n->items[2]); fprintf(o->out, ")");
        return;
    }
    if (strcmp(op, "slice-len") == 0 && n->count == 2) {
        fprintf(o->out, "("); emit_expr(o, n->items[1]); fprintf(o->out, "->len)");
        return;
    }
    if (strcmp(op, "slice-ptr") == 0 && n->count == 2) {
        fprintf(o->out, "("); emit_expr(o, n->items[1]); fprintf(o->out, "->ptr)");
        return;
    }
    if ((strncmp(op, "slice-at-", 9) == 0 && n->count == 3) ||
        (strncmp(op, "slice-put-", 10) == 0 && n->count == 4) ||
        (strcmp(op, "slice-sub") == 0 && (n->count == 5 || n->count == 6))) {
        emit_slice_access(o, n, op);
        return;
    }
    if (strcmp(op, "mmio-write") == 0 && n->count == 4) {
        if (!o->in_machine) { lats_error(o, n, "%s", "mmio-write is only allowed inside a hardware (machine ...) transition"); return; }
        fprintf(o->out, "__lat_mmio_write32(");
        emit_expr(o, n->items[1]); fprintf(o->out, ", ");
        emit_expr(o, n->items[2]); fprintf(o->out, ", ");
        emit_expr(o, n->items[3]); fprintf(o->out, ")");
        return;
    }
    if (strcmp(op, "iota") == 0 && (n->count == 3 || n->count == 5)) {
        fprintf(o->out, "__lat_alg_iota(");
        emit_expr(o, n->items[1]);
        fprintf(o->out, ", ");
        emit_expr(o, n->items[2]);
        if (n->count == 5) {
            fprintf(o->out, ", "); emit_expr(o, n->items[3]);
            fprintf(o->out, ", "); emit_expr(o, n->items[4]);
        } else {
            fprintf(o->out, ", 0.0, 1.0");
        }
        fprintf(o->out, ")");
        return;
    }
    if (strcmp(op, "fill") == 0 && n->count == 4) {
        fprintf(o->out, "__lat_alg_fill(");
        emit_expr(o, n->items[1]); fprintf(o->out, ", ");
        emit_expr(o, n->items[2]); fprintf(o->out, ", ");
        emit_expr(o, n->items[3]); fprintf(o->out, ")");
        return;
    }
    if (strcmp(op, "copy") == 0 && n->count == 4) {
        fprintf(o->out, "__lat_alg_copy(");
        emit_expr(o, n->items[1]); fprintf(o->out, ", ");
        emit_expr(o, n->items[2]); fprintf(o->out, ", ");
        emit_expr(o, n->items[3]); fprintf(o->out, ")");
        return;
    }
    if (strcmp(op, "reduce") == 0 && n->count == 4 && n->items[1]->kind == SX_ATOM) {
        const char *rop = n->items[1]->text;
        const char *fn = (strcmp(rop, "sum") == 0) ? "__lat_alg_reduce_sum"
                       : (strcmp(rop, "min") == 0) ? "__lat_alg_reduce_min"
                       : (strcmp(rop, "max") == 0) ? "__lat_alg_reduce_max" : NULL;
        if (!fn) { lats_error(o, n, "reduce expects sum, min, or max (got '%s')", rop); return; }
        fprintf(o->out, "%s(", fn);
        emit_expr(o, n->items[2]); fprintf(o->out, ", ");
        emit_expr(o, n->items[3]); fprintf(o->out, ")");
        return;
    }
    if (strcmp(op, "field") == 0) {
        /* Plane 1/2 field read: (field p x) or 2D stencil (field p x dx dy). The backend
         * language has no 1D offset form, so a lone dx would otherwise be dropped. */
        if (n->count != 3 && n->count != 5) {
            lats_error(o, n, "%s", "'field' takes (field p x) or a 2D stencil offset (field p x dx dy)");
            return;
        }
        fprintf(o->out, "%s.%s", lats_atom(o, n->items[1]), lats_atom(o, n->items[2]));
        if (n->count == 5) {
            fprintf(o->out, "[%s, %s]", lats_atom(o, n->items[3]), lats_atom(o, n->items[4]));
        }
        return;
    }
    /* These are declarations, not calls: inside a function they would silently become extern calls */
    if (strcmp(op, "epilogue") == 0 || strcmp(op, "fused_rows") == 0) {
        lats_error(o, n, strcmp(op, "epilogue") == 0
                   ? "'(%s ...)' is a clause of a top-level (contract name (C A B) (sum mul) ptx (epilogue ...))"
                   : "'(%s name ...)' declares a GPU kernel and must be a top-level form", op);
        return;
    }
    emit_call(o, n, op);
}

static void emit_expr(LatsOut *o, const SxNode *n) {
    if (!n || o->err) return;
    if (o->depth >= SX_MAX_AST_DEPTH) {
        lats_error(o, n, "%s", "maximum expression nesting depth exceeded (512)");
        return;
    }
    o->depth++;
    emit_expr_inner(o, n);
    o->depth--;
}

static bool is_logical_form(const SxNode *n) {
    return is_binop_form(n) && (strcmp(n->items[0]->text, "&&") == 0 || strcmp(n->items[0]->text, "||") == 0);
}

static bool is_ordered_cmp(const char *op) {
    return strcmp(op, "<") == 0 || strcmp(op, "<=") == 0 || strcmp(op, ">") == 0 || strcmp(op, ">=") == 0;
}

/* One `a OP b` term of a where clause; the backend grammar wants it unparenthesised */
static void emit_where_cmp(LatsOut *o, const SxNode *n) {
    if (!is_binop_form(n) || n->count != 3 || !is_ordered_cmp(n->items[0]->text)) {
        lats_error(o, n, "%s", "'where' terms must be (< a b), (<= a b), (> a b) or (>= a b)");
        return;
    }
    emit_binop_chain(o, n);
}

/*
 * The backend `where` grammar is `cmp ((&& | ||) cmp)*`, folded strictly left to right
 * with no grouping. A left-nested S-expression chain flattens to exactly that order;
 * a logical group in any later operand position has no flat spelling.
 */
static void emit_where_pred(LatsOut *o, const SxNode *n) {
    if (!is_logical_form(n)) {
        emit_where_cmp(o, n);
        return;
    }
    emit_where_pred(o, n->items[1]);
    for (int i = 2; i < n->count && !o->err; i++) {
        if (is_logical_form(n->items[i])) {
            lats_error(o, n->items[i], "%s",
                       "'where' can only nest &&/|| in the first operand (it folds left to right)");
            return;
        }
        fprintf(o->out, " %s ", n->items[0]->text);
        emit_where_cmp(o, n->items[i]);
    }
}

static void emit_stmt(LatsOut *o, const SxNode *n);

static void emit_map_expr(FILE *out, const SxNode *n, const char **vars, int nvars);

/* Closes a `{` block on the current output line */
static void emit_block_close(LatsOut *o) {
    lats_word(o, "}");
}

/* ---- Constructor patterns (shared by match arms and machine rules) ------------------ */

static bool is_identifier(const char *s) {
    if (!(isalpha((unsigned char)s[0]) || s[0] == '_')) return false;
    for (const char *c = s + 1; *c; c++) {
        if (!(isalnum((unsigned char)*c) || *c == '_')) return false;
    }
    return true;
}

static bool is_wildcard(const SxNode *n) {
    return sx_is_atom(n, "_");
}

/* Constructor name of `Name` or `(Name fields...)`, NULL if the pattern has neither shape */
static const char *pattern_ctor_name(const SxNode *pat) {
    if (pat->kind == SX_ATOM) return pat->text;
    if (pat->kind == SX_LIST && pat->count >= 1 && pat->items[0]->kind == SX_ATOM) return pat->items[0]->text;
    return NULL;
}

static int pattern_field_count(const SxNode *pat) {
    return pat->kind == SX_LIST ? pat->count - 1 : 0;
}

/*
 * The fields of `(Name f0 f1 ...)` bind payload values, so each must be a fresh name or `_`.
 * Only the arity used to be checked: a nested pattern bound nothing yet matched every
 * value, and a literal lowered to `let 5 = ...`. `taken` (may be NULL) holds names
 * already bound by another pattern of the same rule.
 */
static bool check_pattern_fields(LatsOut *o, const SxNode *pat, const SxNode *taken) {
    for (int f = 1; f < pat->count; f++) {
        const SxNode *field = pat->items[f];
        if (field->kind != SX_ATOM || !is_identifier(field->text)) {
            lats_error(o, field, "pattern field '%s' must be a name or _ (literal and nested patterns are not supported)",
                       field->kind == SX_ATOM ? field->text : "(...)");
            return false;
        }
        if (is_wildcard(field)) continue;
        for (int g = 1; g < f; g++) {
            if (sx_is_atom(pat->items[g], field->text)) {
                lats_error(o, field, "pattern binds '%s' twice", field->text);
                return false;
            }
        }
        for (int g = 1; taken && taken->kind == SX_LIST && g < taken->count; g++) {
            if (sx_is_atom(taken->items[g], field->text)) {
                lats_error(o, field, "pattern binds '%s' twice", field->text);
                return false;
            }
        }
    }
    return true;
}

/* Index of `name` in a constructor table of `count` entries with stride-separated names */
static int find_ctor(const char *name, const char *const *names, int count) {
    for (int i = 0; name && i < count; i++) {
        if (strcmp(names[i], name) == 0) return i;
    }
    return -1;
}

/* ---- data ---------------------------------------------------------------------------- */

/*
 * Standalone algebraic data type (sum type):
 *   (data Result (Ok val) (Err code))
 * Emits tag constants, a tagged struct with one i64 per payload slot, and `Name_mk_<Var>`
 * constructors, enabling compile-time exhaustive `(match Name val ...)`. Everything is
 * written on the form's line so later diagnostics keep their .lats line numbers.
 */
static bool emit_data_form(LatsOut *o, const SxNode *top) {
    if (o->adt_count >= 64) { lats_error(o, top, "%s", "too many data ADT declarations (max 64)"); return false; }
    LatsAdt *adt = &o->adts[o->adt_count];
    memset(adt, 0, sizeof(*adt));
    if (strlen(top->items[1]->text) >= sizeof(adt->name)) { lats_error(o, top, "%s", "data type name too long"); return false; }
    snprintf(adt->name, sizeof(adt->name), "%s", top->items[1]->text);
    const char *var_names[32];
    for (int i = 2; i < top->count; i++) {
        if (adt->var_count >= 32) { lats_error(o, top, "%s", "data ADT supports up to 32 variants"); return false; }
        const SxNode *v = top->items[i];
        const char *vname = pattern_ctor_name(v);
        if (!vname || !is_identifier(vname) || is_wildcard(v)) {
            lats_error(o, v, "%s", "a data variant is Name or (Name field...)");
            return false;
        }
        if (find_ctor(vname, var_names, adt->var_count) >= 0) {
            lats_error(o, v, "duplicate data variant '%s'", vname);
            return false;
        }
        LatsAdtVar *av = &adt->vars[adt->var_count];
        if (strlen(vname) >= sizeof(av->name)) { lats_error(o, v, "%s", "data variant name too long"); return false; }
        snprintf(av->name, sizeof(av->name), "%s", vname);
        av->arity = pattern_field_count(v);
        if (av->arity > 4) { lats_error(o, v, "%s", "data variant supports up to 4 payload fields"); return false; }
        if (!check_pattern_fields(o, v, NULL)) return false;
        if (av->arity > adt->max_arity) adt->max_arity = av->arity;
        var_names[adt->var_count] = av->name;
        fprintf(o->out, "const %s_%s = %d ", adt->name, av->name, adt->var_count);
        adt->var_count++;
    }
    o->adt_count++;
    int nfields = adt->max_arity > 0 ? adt->max_arity : 1;
    fprintf(o->out, "struct %s { tag: i64,", adt->name);
    for (int f = 0; f < nfields; f++) fprintf(o->out, " p%d: i64,", f);
    fprintf(o->out, " }");
    for (int v = 0; v < adt->var_count; v++) {
        const LatsAdtVar *av = &adt->vars[v];
        char ctor[160];
        snprintf(ctor, sizeof(ctor), "%s_mk_%s", adt->name, av->name);
        lats_declare(o, ctor);
        fprintf(o->out, " fn %s(dst: %s", ctor, adt->name);
        for (int f = 0; f < av->arity; f++) fprintf(o->out, ", f%d", f);
        fprintf(o->out, ") { dst->tag = %s_%s", adt->name, av->name);
        for (int f = 0; f < nfields; f++) {
            if (f < av->arity) fprintf(o->out, " dst->p%d = f%d", f, f);
            else fprintf(o->out, " dst->p%d = 0", f);
        }
        fprintf(o->out, " return %s_%s }", adt->name, av->name);
    }
    return !o->err;
}

/* ---- match --------------------------------------------------------------------------- */

static const LatsAdt *find_adt(const LatsOut *o, const char *name) {
    for (int i = 0; i < o->adt_count; i++) {
        if (strcmp(o->adts[i].name, name) == 0) return &o->adts[i];
    }
    return NULL;
}

/* Variant index an arm's pattern selects (-1 for `_`), after checking it; -2 on error */
static int check_match_arm(LatsOut *o, const LatsAdt *adt, const SxNode *arm, bool is_last,
                           const bool covered[32]) {
    if (arm->kind != SX_LIST || arm->count < 2) {
        lats_error(o, arm, "%s", "match arm must be (Pattern body...)");
        return -2;
    }
    const SxNode *pat = arm->items[0];
    if (is_wildcard(pat)) {
        /* Arms after `_` could never run, and the lowered else-chain would not parse */
        if (!is_last) { lats_error(o, pat, "%s", "the wildcard arm '_' must be the last match arm"); return -2; }
        return -1;
    }
    const char *vname = pattern_ctor_name(pat);
    int vi = -1;
    for (int v = 0; vname && v < adt->var_count; v++) {
        if (strcmp(adt->vars[v].name, vname) == 0) { vi = v; break; }
    }
    if (vi < 0) {
        char msg[200];
        snprintf(msg, sizeof(msg), "unknown variant '%s' for ADT %s", vname ? vname : "(...)", adt->name);
        lats_error(o, pat, "%s", msg);
        return -2;
    }
    if (covered[vi]) {
        lats_error(o, pat, "duplicate match arm for variant '%s'", adt->vars[vi].name);
        return -2;
    }
    if (pattern_field_count(pat) != adt->vars[vi].arity) {
        char msg[200];
        snprintf(msg, sizeof(msg), "variant '%s' expects %d field(s), got %d", adt->vars[vi].name,
                 adt->vars[vi].arity, pattern_field_count(pat));
        lats_error(o, pat, "%s", msg);
        return -2;
    }
    if (!check_pattern_fields(o, pat, NULL)) return -2;
    return vi;
}

/*
 * Exhaustive ADT pattern match, lowered to an if/else chain on the tag:
 *   (match Type expr
 *     ((Variant a b) body...)
 *     (BareVariant body...)
 *     (_ body...))            ; optional, last
 */
static void emit_match_stmt(LatsOut *o, const SxNode *n) {
    const char *tname = n->items[1]->text;
    const LatsAdt *adt = find_adt(o, tname);
    if (!adt) { lats_error(o, n->items[1], "unknown ADT '%s' in match", tname); return; }
    int mid = ++o->lifted_id;
    fprintf(o->out, "let __lat_m%d: %s = ", mid, tname);
    emit_expr(o, n->items[2]);

    bool covered[32];
    memset(covered, 0, sizeof(covered));
    bool has_wildcard = false;
    for (int a = 3; a < n->count && !o->err; a++) {
        const SxNode *arm = n->items[a];
        int vi = check_match_arm(o, adt, arm, a == n->count - 1, covered);
        if (vi == -2) return;
        lats_at(o, arm->line);
        if (a > 3) fprintf(o->out, "else ");
        if (vi < 0) {
            has_wildcard = true;
            /* A lone wildcard arm still needs a statement head the backend accepts */
            fprintf(o->out, a > 3 ? "{" : "if 1 {");
        } else {
            covered[vi] = true;
            fprintf(o->out, "if __lat_m%d->tag == %s_%s {", mid, tname, adt->vars[vi].name);
            const SxNode *pat = arm->items[0];
            for (int f = 1; f < pattern_field_count(pat) + 1; f++) {
                if (!is_wildcard(pat->items[f])) {
                    fprintf(o->out, " let %s = __lat_m%d->p%d", pat->items[f]->text, mid, f - 1);
                }
            }
        }
        for (int s = 1; s < arm->count; s++) emit_stmt(o, arm->items[s]);
        emit_block_close(o);
    }
    for (int v = 0; v < adt->var_count && !has_wildcard && !o->err; v++) {
        if (!covered[v]) {
            char msg[200];
            snprintf(msg, sizeof(msg), "non-exhaustive match on %s: missing variant '%s'", tname, adt->vars[v].name);
            lats_error(o, n, "%s", msg);
            return;
        }
    }
}

/* ---- machine ------------------------------------------------------------------------- */

#define LATS_MACHINE_MAX_CTORS 32

typedef struct {
    const char *name;
    int arity;
} LatsMachineCtor;

typedef struct {
    const char *name;
    LatsMachineCtor states[LATS_MACHINE_MAX_CTORS];
    LatsMachineCtor events[LATS_MACHINE_MAX_CTORS];
    int nstates, nevents;
    int max_state_arity, max_event_arity;
    bool require_exhaustive;
    bool is_adt;   /* some state or event carries a payload */
} LatsMachine;

static int find_machine_ctor(const LatsMachineCtor *ctors, int count, const char *name) {
    for (int i = 0; name && i < count; i++) {
        if (strcmp(ctors[i].name, name) == 0) return i;
    }
    return -1;
}

/* (states A (B x) ...) or (events ...): fills `ctors`, emitting `Machine_Name` tag constants */
static bool parse_machine_ctors(LatsOut *o, const LatsMachine *m, const SxNode *cl, const char *kind,
                                LatsMachineCtor *ctors, int *count, int *max_arity) {
    for (int k = 1; k < cl->count; k++) {
        const SxNode *it = cl->items[k];
        if (*count >= LATS_MACHINE_MAX_CTORS) { lats_error(o, cl, "machine supports up to 32 %ss", kind); return false; }
        const char *name = pattern_ctor_name(it);
        if (!name || !is_identifier(name) || is_wildcard(it)) {
            lats_error(o, it, "invalid machine %s declaration", kind);
            return false;
        }
        if (find_machine_ctor(ctors, *count, name) >= 0) {
            char msg[160];
            snprintf(msg, sizeof(msg), "duplicate machine %s '%s'", kind, name);
            lats_error(o, it, "%s", msg);
            return false;
        }
        int arity = pattern_field_count(it);
        if (arity > 4) { lats_error(o, it, "machine %s supports up to 4 payload fields", kind); return false; }
        if (!check_pattern_fields(o, it, NULL)) return false;
        if (arity > *max_arity) *max_arity = arity;
        ctors[*count].name = name;
        ctors[*count].arity = arity;
        (*count)++;
        fprintf(o->out, "const %s_%s = %d ", m->name, name, *count - 1);
    }
    return true;
}

static bool is_machine_rule(const SxNode *cl) {
    return cl->kind == SX_LIST && cl->count >= 1 && sx_is_atom(cl->items[0], "on");
}

/* First pass over the clauses: states, events and (exhaustive); rules are checked later */
static bool parse_machine_decls(LatsOut *o, const SxNode *top, LatsMachine *m) {
    for (int i = 2; i < top->count; i++) {
        const SxNode *cl = top->items[i];
        if (is_machine_rule(cl)) continue;
        if (cl->kind == SX_LIST && cl->count >= 1 && sx_is_atom(cl->items[0], "states")) {
            if (!parse_machine_ctors(o, m, cl, "state", m->states, &m->nstates, &m->max_state_arity)) return false;
        } else if (cl->kind == SX_LIST && cl->count >= 1 && sx_is_atom(cl->items[0], "events")) {
            if (!parse_machine_ctors(o, m, cl, "event", m->events, &m->nevents, &m->max_event_arity)) return false;
        } else if (cl->kind == SX_LIST && cl->count == 1 && sx_is_atom(cl->items[0], "exhaustive")) {
            m->require_exhaustive = true;
        } else {
            /* A misspelt clause used to be skipped, silently dropping its rules or check */
            lats_error(o, cl, "unknown machine clause '%s': expected (states ...), (events ...), (exhaustive) "
                              "or (on (State Event) -> Target effects...)",
                       cl->kind == SX_LIST && cl->count >= 1 ? sx_txt(cl->items[0]) : sx_txt(cl));
            return false;
        }
    }
    if (m->nstates == 0 || m->nevents == 0) {
        lats_error(o, top, "%s", "a machine needs (states ...) and (events ...)");
        return false;
    }
    m->is_adt = m->max_state_arity > 0 || m->max_event_arity > 0;
    /* Payload machines have no fallback state to return, so every pair must be handled */
    if (m->is_adt) m->require_exhaustive = true;
    return true;
}

/*
 * Generated names inside Machine_step carry the __lat_ prefix so payload bindings
 * cannot shadow them: `(on ((S e0) (E y)) ...)` used to bind `let e0 = st->p0` and then
 * read the shadowed e0 as the event payload. Only `reg` (and `arg` in payload-free
 * machines) are meant to be visible to rule code.
 */
static void emit_machine_header(LatsOut *o, const LatsMachine *m) {
    char fname[160];
    if (m->is_adt) {
        int nfields = m->max_state_arity > 0 ? m->max_state_arity : 1;
        fprintf(o->out, "struct %s_State { tag: i64,", m->name);
        for (int f = 0; f < nfields; f++) fprintf(o->out, " p%d: i64,", f);
        fprintf(o->out, " }");
        for (int s = 0; s < m->nstates; s++) {
            const LatsMachineCtor *st = &m->states[s];
            snprintf(fname, sizeof(fname), "%s_init_%s", m->name, st->name);
            lats_declare(o, fname);
            fprintf(o->out, " fn %s(st: %s_State", fname, m->name);
            for (int f = 0; f < st->arity; f++) fprintf(o->out, ", f%d", f);
            fprintf(o->out, ") { st->tag = %s_%s", m->name, st->name);
            for (int f = 0; f < nfields; f++) {
                if (f < st->arity) fprintf(o->out, " st->p%d = f%d", f, f);
                else fprintf(o->out, " st->p%d = 0", f);
            }
            fprintf(o->out, " return %s_%s }", m->name, st->name);
        }
        snprintf(fname, sizeof(fname), "%s_step", m->name);
        lats_declare(o, fname);
        fprintf(o->out, " fn %s(__lat_st: %s_State, __lat_event", fname, m->name);
        for (int f = 0; f < m->max_event_arity; f++) fprintf(o->out, ", __lat_e%d", f);
        fprintf(o->out, ", reg) {");
    } else {
        snprintf(fname, sizeof(fname), "%s_step", m->name);
        lats_declare(o, fname);
        fprintf(o->out, "fn %s(__lat_state, __lat_event, arg, reg) {", fname);
    }
}

/* Resolves one side of an (on (State Event) ...) pattern: index, -1 for `_`, -2 on error */
static int check_rule_pattern(LatsOut *o, const LatsMachine *m, const SxNode *pat, const char *kind,
                              const LatsMachineCtor *ctors, int count, const SxNode *taken) {
    if (is_wildcard(pat)) return -1;
    const char *name = pattern_ctor_name(pat);
    int idx = find_machine_ctor(ctors, count, name);
    char msg[200];
    if (idx < 0) {
        snprintf(msg, sizeof(msg), "unknown %s '%s' in machine %s", kind, name ? name : "(...)", m->name);
        lats_error(o, pat, "%s", msg);
        return -2;
    }
    if (pattern_field_count(pat) != ctors[idx].arity) {
        snprintf(msg, sizeof(msg), "%s '%s' expects %d payload field(s), got %d", kind, ctors[idx].name,
                 ctors[idx].arity, pattern_field_count(pat));
        lats_error(o, pat, "%s", msg);
        return -2;
    }
    if (!check_pattern_fields(o, pat, taken)) return -2;
    for (int f = 1; f < pat->count; f++) {
        if (sx_is_atom(pat->items[f], "reg")) {
            lats_error(o, pat->items[f], "%s", "a payload binding named 'reg' would hide the machine's reg parameter");
            return -2;
        }
    }
    return idx;
}

static void emit_machine_target(LatsOut *o, const LatsMachine *m, const SxNode *tgt);

/* A payload-machine target `State` or `(State v...)`: store the payload and tag, return the tag */
static void emit_machine_adt_transition(LatsOut *o, const LatsMachine *m, const SxNode *tgt) {
    const char *name = pattern_ctor_name(tgt);
    int ti = find_machine_ctor(m->states, m->nstates, name);
    char msg[200];
    if (ti < 0) {
        snprintf(msg, sizeof(msg), "unknown target state '%s' in machine %s", name ? name : "(...)", m->name);
        lats_error(o, tgt, "%s", msg);
        return;
    }
    int arity = pattern_field_count(tgt);
    if (arity != m->states[ti].arity) {
        snprintf(msg, sizeof(msg), "target state '%s' expects %d payload field(s), got %d", m->states[ti].name,
                 m->states[ti].arity, arity);
        lats_error(o, tgt, "%s", msg);
        return;
    }
    /* All payload values are computed before any field is overwritten: (S b a) swaps */
    for (int f = 0; f < arity; f++) {
        fprintf(o->out, " let __lat_next%d = ", f);
        emit_expr(o, tgt->items[f + 1]);
    }
    fprintf(o->out, " __lat_st->tag = %s_%s", m->name, m->states[ti].name);
    for (int f = 0; f < arity; f++) fprintf(o->out, " __lat_st->p%d = __lat_next%d", f, f);
    fprintf(o->out, " return %s_%s", m->name, m->states[ti].name);
}

/* A payload-free target: a state name, or any expression yielding a tag */
static void emit_machine_bare_transition(LatsOut *o, const LatsMachine *m, const SxNode *tgt) {
    fprintf(o->out, " return ");
    if (tgt->kind == SX_ATOM) {
        int ti = find_machine_ctor(m->states, m->nstates, tgt->text);
        if (ti < 0) {
            char msg[200];
            snprintf(msg, sizeof(msg), "unknown target state '%s' in machine %s", tgt->text, m->name);
            lats_error(o, tgt, "%s", msg);
            return;
        }
        fprintf(o->out, "%s_%s", m->name, m->states[ti].name);
    } else {
        emit_expr(o, tgt);
    }
}

/* Target := State | (State v...) | (if cond Target Target), for both machine kinds */
static void emit_machine_target(LatsOut *o, const LatsMachine *m, const SxNode *tgt) {
    if (tgt->kind == SX_LIST && tgt->count >= 1 && sx_is_atom(tgt->items[0], "if")) {
        if (tgt->count != 4) {
            lats_error(o, tgt, "%s", "a conditional target is (if cond TargetA TargetB)");
            return;
        }
        fprintf(o->out, " if ");
        emit_expr(o, tgt->items[1]);
        fprintf(o->out, " {");
        emit_machine_target(o, m, tgt->items[2]);
        fprintf(o->out, " } else {");
        emit_machine_target(o, m, tgt->items[3]);
        fprintf(o->out, " }");
        return;
    }
    if (m->is_adt) emit_machine_adt_transition(o, m, tgt);
    else emit_machine_bare_transition(o, m, tgt);
}

/* One (on (State Event) -> Target effects...) rule; marks the pairs it handles in `covered` */
static void emit_machine_rule(LatsOut *o, const LatsMachine *m, const SxNode *cl,
                              bool covered[LATS_MACHINE_MAX_CTORS][LATS_MACHINE_MAX_CTORS]) {
    if (cl->count < 4 || cl->items[1]->kind != SX_LIST || cl->items[1]->count != 2 || !sx_is_atom(cl->items[2], "->")) {
        lats_error(o, cl, "%s", "machine rule must be (on (State Event) -> Target effects...)");
        return;
    }
    const SxNode *sp = cl->items[1]->items[0];
    const SxNode *ep = cl->items[1]->items[1];
    int s_idx = check_rule_pattern(o, m, sp, "state", m->states, m->nstates, NULL);
    if (s_idx == -2) return;
    int e_idx = check_rule_pattern(o, m, ep, "event", m->events, m->nevents, sp);
    if (e_idx == -2) return;
    for (int s = 0; s < m->nstates; s++) {
        for (int e = 0; e < m->nevents; e++) {
            if ((s_idx < 0 || s == s_idx) && (e_idx < 0 || e == e_idx)) covered[s][e] = true;
        }
    }

    lats_at(o, cl->line);
    const char *tag = m->is_adt ? "__lat_st->tag" : "__lat_state";
    if (s_idx >= 0 && e_idx >= 0) {
        fprintf(o->out, "if %s == %s_%s && __lat_event == %s_%s {", tag, m->name, m->states[s_idx].name,
                m->name, m->events[e_idx].name);
    } else if (s_idx >= 0) {
        fprintf(o->out, "if %s == %s_%s {", tag, m->name, m->states[s_idx].name);
    } else if (e_idx >= 0) {
        fprintf(o->out, "if __lat_event == %s_%s {", m->name, m->events[e_idx].name);
    } else {
        fprintf(o->out, "if 1 {");
    }
    for (int f = 1; f < pattern_field_count(sp) + 1; f++) {
        if (!is_wildcard(sp->items[f])) fprintf(o->out, " let %s = __lat_st->p%d", sp->items[f]->text, f - 1);
    }
    for (int f = 1; f < pattern_field_count(ep) + 1; f++) {
        if (!is_wildcard(ep->items[f])) fprintf(o->out, " let %s = __lat_e%d", ep->items[f]->text, f - 1);
    }
    for (int e = 4; e < cl->count; e++) emit_stmt(o, cl->items[e]);
    emit_machine_target(o, m, cl->items[3]);
    fprintf(o->out, " }");
}

/*
 * First-class hardware state machine (coalgebra + ADTs):
 *   (machine Name
 *     (states Idle (Armed deadline_ns) (Fired count))
 *     (events (Arm ticks) (Tick dt) Reset)
 *     [(exhaustive)]
 *     (on ((Armed d) (Tick dt)) -> (if (<= d dt) (Fired 1) (Armed (- d dt)))
 *       (mmio-write reg 0 d)))
 * Payload-free machines get Name_step(state, event, arg, reg) returning the next tag;
 * payload machines get struct Name_State, Name_init_<S> and Name_step(st, ev, e0.., reg).
 */
static bool emit_machine_form(LatsOut *o, const SxNode *top) {
    LatsMachine m;
    memset(&m, 0, sizeof(m));
    m.name = top->items[1]->text;
    if (!parse_machine_decls(o, top, &m)) return false;
    emit_machine_header(o, &m);

    static bool covered[LATS_MACHINE_MAX_CTORS][LATS_MACHINE_MAX_CTORS];
    memset(covered, 0, sizeof(covered));
    o->in_machine = true;
    o->in_fn_body = true;
    for (int i = 2; i < top->count && !o->err; i++) {
        if (is_machine_rule(top->items[i])) emit_machine_rule(o, &m, top->items[i], covered);
    }
    o->in_machine = false;
    o->in_fn_body = false;
    if (o->err) return false;
    for (int s = 0; s < m.nstates && m.require_exhaustive; s++) {
        for (int e = 0; e < m.nevents; e++) {
            if (!covered[s][e]) {
                char msg[200];
                snprintf(msg, sizeof(msg), "machine %s is non-exhaustive: missing transition for (%s, %s)", m.name,
                         m.states[s].name, m.events[e].name);
                lats_error(o, top, "%s", msg);
                return false;
            }
        }
    }
    lats_word(o, "return -1 }");
    return true;
}

static void emit_stmt_inner(LatsOut *o, const SxNode *n) {
    if (!n || o->err) return;
    if (n->kind != SX_LIST) {
        /* A bare atom or string does nothing as a statement; dropping it silently would
         * hide mistakes like (if c 5) where a form was meant */
        lats_error(o, n, "statement must be a list form, got '%s'", sx_txt(n));
        return;
    }
    if (!has_named_head(o, n)) return;
    const char *op = n->items[0]->text;

    if (strcmp(op, "do") == 0 || strcmp(op, "then") == 0 || strcmp(op, "else") == 0) {
        for (int i = 1; i < n->count; i++) emit_stmt(o, n->items[i]);
        return;
    }
    lats_at(o, n->line);
    /* where/discard/emit/require are Plane-1/2 kernel statements; in a fn body a fn of
     * the same name (from before these forms existed) is called instead */
    bool kernel_only_stmt = strcmp(op, "where") == 0 || strcmp(op, "discard") == 0 ||
                            strcmp(op, "emit") == 0 || strcmp(op, "require") == 0;
    if (kernel_only_stmt && o->in_fn_body && name_list_has(&o->user_fns, op)) {
        emit_expr(o, n);
        return;
    }
    if (strcmp(op, "let") == 0) {
        const SxNode *rhs = n->count >= 3 ? n->items[2] : NULL;
        bool is_struct_let = rhs && rhs->kind == SX_LIST && rhs->count >= 2 && sx_is_atom(rhs->items[0], "struct");
        /* Only (let s (struct Foo) init) takes a 4th operand; anything else extra would be dropped */
        int max_count = is_struct_let ? 4 : 3;
        if (n->count < 3 || n->count > max_count || n->items[1]->kind != SX_ATOM) {
            lats_error(o, n, "%s", "'let' takes (let name value)");
            return;
        }
        if (rhs->kind == SX_LIST && rhs->count >= 1 && sx_is_atom(rhs->items[0], "array")) {
            /* (let arr (array 8 i64)) -> let arr: [8]i64 */
            if (rhs->count != 3) {
                lats_error(o, n, "%s", "'array' takes (array count type)");
                return;
            }
            fprintf(o->out, "let %s: [%s]%s", sx_txt(n->items[1]), lats_atom(o, rhs->items[1]),
                    lats_atom(o, rhs->items[2]));
        } else if (is_struct_let) {
            if (rhs->count != 2) {
                lats_error(o, n, "%s", "'struct' takes (struct Name)");
                return;
            }
            /* (let s (struct Foo)) or (let s (struct Foo) init_expr) */
            fprintf(o->out, "let %s: %s", sx_txt(n->items[1]), lats_atom(o, rhs->items[1]));
            if (n->count >= 4) {
                fprintf(o->out, " = ");
                emit_expr(o, n->items[3]);
            }
        } else {
            fprintf(o->out, "let %s = ", sx_txt(n->items[1]));
            emit_expr(o, rhs);
        }
        return;
    }
    if (strcmp(op, "set") == 0) {
        /* Without this check a malformed set falls through to a call of an undefined function 'set' */
        if (n->count != 3) {
            lats_error(o, n, "%s", "'set' takes (set target value)");
            return;
        }
        emit_expr(o, n->items[1]);
        fprintf(o->out, " = ");
        emit_expr(o, n->items[2]);
        return;
    }
    if (strcmp(op, "if") == 0) {
        /* Extra operands would otherwise be silently dropped; use (do ...) for multi-statement branches */
        if (n->count != 3 && n->count != 4) {
            lats_error(o, n, "%s", "'if' takes (if cond then) or (if cond then else)");
            return;
        }
        fprintf(o->out, "if ");
        emit_expr(o, n->items[1]);
        fprintf(o->out, " {");
        emit_stmt(o, n->items[2]);
        if (n->count >= 4) {
            lats_word(o, "} else {");
            emit_stmt(o, n->items[3]);
        }
        emit_block_close(o);
        return;
    }
    if (strcmp(op, "while") == 0 && n->count >= 2) {
        fprintf(o->out, "while ");
        emit_expr(o, n->items[1]);
        fprintf(o->out, " {");
        for (int i = 2; i < n->count; i++) emit_stmt(o, n->items[i]);
        emit_block_close(o);
        return;
    }
    if (strcmp(op, "iterate") == 0 && n->count >= 3 && n->items[1]->kind == SX_ATOM) {
        fprintf(o->out, "iterate %s in ", sx_txt(n->items[1]));
        emit_expr(o, n->items[2]);
        fprintf(o->out, " {");
        for (int i = 3; i < n->count; i++) emit_stmt(o, n->items[i]);
        emit_block_close(o);
        return;
    }
    if (strcmp(op, "fix") == 0 && n->count >= 4 && n->items[1]->kind == SX_ATOM) {
        fprintf(o->out, "fix %s in ", sx_txt(n->items[1]));
        emit_expr(o, n->items[2]);
        fprintf(o->out, " until ");
        emit_expr(o, n->items[3]);
        fprintf(o->out, " {");
        for (int i = 4; i < n->count; i++) emit_stmt(o, n->items[i]);
        emit_block_close(o);
        return;
    }
    if (strcmp(op, "fold") == 0 && n->count >= 4 &&
        n->items[1]->kind == SX_LIST && n->items[1]->count == 2 && n->items[1]->items[0]->kind == SX_ATOM &&
        n->items[2]->kind == SX_LIST && n->items[2]->count >= 1) {
        /* Unboxed register-carried pure multi-value fold:
         *   (fold (i N) ((a init_a) (b init_b) ...) [until cond] body... (next na nb ...))
         * Accumulators a, b, ... stay in CPU registers (GPR/XMM/YMM) across iterations and
         * remain bound in the enclosing scope after the fold completes. */
        const SxNode *iter = n->items[1];
        const SxNode *accs = n->items[2];
        if (accs->count > 16) { lats_error(o, accs, "%s", "fold supports up to 16 register accumulators"); return; }
        fprintf(o->out, "fold %s in ", sx_txt(iter->items[0]));
        emit_expr(o, iter->items[1]);
        fprintf(o->out, " with (");
        for (int k = 0; k < accs->count; k++) {
            const SxNode *b = accs->items[k];
            if (b->kind != SX_LIST || b->count != 2 || b->items[0]->kind != SX_ATOM) {
                lats_error(o, b, "%s", "fold accumulator binding must be (name init_expr)");
                return;
            }
            if (k > 0) fprintf(o->out, ", ");
            fprintf(o->out, "%s = ", sx_txt(b->items[0]));
            emit_expr(o, b->items[1]);
        }
        fprintf(o->out, ")");
        int body_start = 3;
        if (n->count >= 6 && sx_is_atom(n->items[3], "until")) {
            fprintf(o->out, " until ");
            emit_expr(o, n->items[4]);
            body_start = 5;
        }
        fprintf(o->out, " {");
        for (int i = body_start; i < n->count; i++) emit_stmt(o, n->items[i]);
        emit_block_close(o);
        return;
    }
    if (strcmp(op, "next") == 0 && n->count >= 2) {
        fprintf(o->out, "next (");
        for (int i = 1; i < n->count; i++) {
            if (i > 1) fprintf(o->out, ", ");
            emit_expr(o, n->items[i]);
        }
        fprintf(o->out, ")");
        return;
    }
    if (strcmp(op, "slice-init") == 0 && n->count == 5 && n->items[4]->kind == SX_ATOM) {
        /* (slice-init s ptr len T): T's size is recorded so typed accesses can be checked */
        int ti = slice_ty_index(n->items[4]->text);
        if (ti < 0) { lats_error(o, n->items[4], "unknown slice element type '%s' (u8, u16, u32, u64 or f32)", n->items[4]->text); return; }
        emit_expr(o, n->items[1]); fprintf(o->out, "->ptr = "); emit_expr(o, n->items[2]);
        fprintf(o->out, "; ");
        emit_expr(o, n->items[1]); fprintf(o->out, "->len = "); emit_expr(o, n->items[3]);
        fprintf(o->out, "; ");
        emit_expr(o, n->items[1]); fprintf(o->out, "->esz = %d", SLICE_TY_SIZES[ti]);
        return;
    }
    if (strcmp(op, "match") == 0 && n->count >= 4 && n->items[1]->kind == SX_ATOM) {
        emit_match_stmt(o, n);
        return;
    }
    if (strcmp(op, "map") == 0 && n->count == 4 && n->items[1]->kind == SX_LIST && n->items[1]->count >= 2) {
        /* (map (OUT (v1 BUF1) [(v2 BUF2) ...]) N EXPR)
         * Auto-lifts directly into a Plane-1/2 table + kernel + AVX2/FMA plan
         * (with E-graph + balanced reduction trees + critical-path DAG scheduler)! */
        const SxNode *spec = n->items[1];
        int nins = spec->count - 1;
        if (nins > 15) { lats_error(o, n, "%s", "map supports up to 15 input streams"); return; }
        const char *vars[16];
        for (int i = 0; i < nins; i++) {
            const SxNode *b = spec->items[i + 1];
            if (b->kind != SX_LIST || b->count != 2 || b->items[0]->kind != SX_ATOM) {
                lats_error(o, b, "%s", "map input binding must be (var buf)");
                return;
            }
            vars[i] = b->items[0]->text;
        }
        int id = ++o->lifted_id;
        fprintf(o->lifted, "\ntable __lat_mt%d { __out: f32", id);
        for (int i = 0; i < nins; i++) fprintf(o->lifted, ", %s: f32", vars[i]);
        fprintf(o->lifted, " }\n");
        fprintf(o->lifted, "kernel __lat_mk%d(__p: table __lat_mt%d) { __p.__out = ", id, id);
        emit_map_expr(o->lifted, n->items[3], vars, nins);
        fprintf(o->lifted, " }\n");
        fprintf(o->lifted, "plan __lat_mp%d for __lat_mk%d { layout __p = soa vectorize = avx2 fma = on }\n", id, id);

        fprintf(o->out, "let __lat_ms%d: [%d]i64; __lat_ms%d[0] = ", id, nins + 1, id);
        emit_expr(o, spec->items[0]);
        for (int i = 0; i < nins; i++) {
            fprintf(o->out, "; __lat_ms%d[%d] = ", id, i + 1);
            emit_expr(o, spec->items[i + 1]->items[1]);
        }
        fprintf(o->out, "; __lat_mp%d(__lat_ms%d, 0, 0, ", id, id);
        emit_expr(o, n->items[2]);
        fprintf(o->out, ")");
        return;
    }
    if (strcmp(op, "switch") == 0 && n->count >= 2) {
        fprintf(o->out, "switch ");
        emit_expr(o, n->items[1]);
        fprintf(o->out, " {");
        for (int i = 2; i < n->count; i++) {
            const SxNode *c = n->items[i];
            if (c->kind != SX_LIST || c->count == 0) {
                lats_error(o, c, "%s", "switch arms must be (case value ...) or (default ...)");
                return;
            }
            int first_stmt;
            if (sx_is_atom(c->items[0], "case") && c->count >= 2) {
                lats_at(o, c->line);
                fprintf(o->out, "case %s: {", lats_atom(o, c->items[1]));
                first_stmt = 2;
            } else if (sx_is_atom(c->items[0], "default")) {
                lats_at(o, c->line);
                fprintf(o->out, "default: {");
                first_stmt = 1;
            } else {
                lats_error(o, c, "%s", "switch arms must be (case value ...) or (default ...)");
                return;
            }
            for (int j = first_stmt; j < c->count; j++) emit_stmt(o, c->items[j]);
            emit_block_close(o);
        }
        emit_block_close(o);
        return;
    }
    if (strcmp(op, "return") == 0) {
        if (n->count > 2) {
            lats_error(o, n, "%s", "'return' takes at most one value");
            return;
        }
        if (n->count == 2) { fprintf(o->out, "return "); emit_expr(o, n->items[1]); }
        else fprintf(o->out, "return 0");
        return;
    }
    if (strcmp(op, "break") == 0 || strcmp(op, "continue") == 0) {
        /* (break cond) would otherwise lower to an unconditional break */
        if (n->count != 1) {
            lats_error(o, n, "'%s' takes no operands; write (if cond (break))", op);
            return;
        }
        fprintf(o->out, "%s", op);
        return;
    }
    if (strcmp(op, "where") == 0 && n->count == 2) {
        fprintf(o->out, "where ");
        emit_where_pred(o, n->items[1]);
        return;
    }
    if (strcmp(op, "discard") == 0 && n->count == 2) {
        fprintf(o->out, "discard ");
        emit_where_pred(o, n->items[1]);
        return;
    }
    if (strcmp(op, "emit") == 0 && n->count == 3) {
        fprintf(o->out, "emit %s = ", lats_atom(o, n->items[1]));
        emit_expr(o, n->items[2]);
        return;
    }
    if (strcmp(op, "require") == 0 && n->count == 2) {
        /* The contract parser reads `count(a) == count(b)` / `count(a) >= 0` bare, not parenthesised */
        fprintf(o->out, "require ");
        if (is_binop_form(n->items[1])) emit_binop_chain(o, n->items[1]);
        else emit_expr(o, n->items[1]);
        return;
    }

    /* A statement keyword that reaches here has the wrong shape; as a call it would only fail to link */
    const char *usage = statement_form_usage(op);
    if (usage && !name_list_has(&o->user_fns, op)) { lats_error_usage(o, n, "malformed", op, usage); return; }

    /* Expression statement (e.g. function call) */
    emit_expr(o, n);
}

static void emit_map_expr(FILE *out, const SxNode *n, const char **vars, int nvars) {
    if (n->kind == SX_ATOM) {
        for (int i = 0; i < nvars; i++) {
            if (strcmp(n->text, vars[i]) == 0) {
                fprintf(out, "__p.%s", vars[i]);
                return;
            }
        }
        fprintf(out, "%s", n->text);
        return;
    }
    if (n->count == 0 || n->items[0]->kind != SX_ATOM) return;
    const char *op = n->items[0]->text;
    if (strcmp(op, "-") == 0 && n->count == 2) {
        fprintf(out, "(-"); emit_map_expr(out, n->items[1], vars, nvars); fprintf(out, ")");
        return;
    }
    if (is_binop(op) && n->count >= 3) {
        fprintf(out, "(");
        for (int i = 1; i < n->count; i++) {
            if (i > 1) fprintf(out, " %s ", op);
            emit_map_expr(out, n->items[i], vars, nvars);
        }
        fprintf(out, ")");
        return;
    }
    fprintf(out, "%s(", op);
    for (int i = 1; i < n->count; i++) {
        if (i > 1) fprintf(out, ", ");
        emit_map_expr(out, n->items[i], vars, nvars);
    }
    fprintf(out, ")");
}

static void emit_stmt(LatsOut *o, const SxNode *n) {
    if (!n || o->err) return;
    if (o->depth >= SX_MAX_AST_DEPTH) {
        lats_error(o, n, "%s", "maximum statement nesting depth exceeded (512)");
        return;
    }
    o->depth++;
    emit_stmt_inner(o, n);
    o->depth--;
}

/* Parameter lists: (v table Vec) / (r reduce sum) -> `v: table Vec`, (k f32) -> `k: f32`, bare atom */
static void emit_params(LatsOut *o, const SxNode *plist) {
    if (!plist || plist->kind != SX_LIST) {
        lats_error(o, plist, "%s", "expected a parameter list");
        return;
    }
    for (int i = 0; i < plist->count; i++) {
        const SxNode *pm = plist->items[i];
        if (i > 0) fprintf(o->out, ",");
        if (pm->line > o->line) lats_at(o, pm->line);
        else if (i > 0) fputc(' ', o->out);
        if (pm->kind == SX_LIST && pm->count == 4 &&
            pm->items[3]->kind == SX_LIST && pm->items[3]->count == 3 &&
            sx_is_atom(pm->items[3]->items[0], "binding")) {
            fprintf(o->out, "%s: %s %s @binding(%s, %s)", lats_atom(o, pm->items[0]),
                    lats_atom(o, pm->items[1]), lats_atom(o, pm->items[2]),
                    lats_atom(o, pm->items[3]->items[1]), lats_atom(o, pm->items[3]->items[2]));
        } else if (pm->kind == SX_LIST && pm->count == 3 &&
                   pm->items[2]->kind == SX_LIST && pm->items[2]->count == 3 &&
                   sx_is_atom(pm->items[2]->items[0], "binding")) {
            fprintf(o->out, "%s: %s @binding(%s, %s)", lats_atom(o, pm->items[0]),
                    lats_atom(o, pm->items[1]),
                    lats_atom(o, pm->items[2]->items[1]), lats_atom(o, pm->items[2]->items[2]));
        } else if (pm->kind == SX_LIST && pm->count == 3) {
            fprintf(o->out, "%s: %s %s", lats_atom(o, pm->items[0]), lats_atom(o, pm->items[1]),
                    lats_atom(o, pm->items[2]));
        } else if (pm->kind == SX_LIST && pm->count == 2) {
            fprintf(o->out, "%s: %s", lats_atom(o, pm->items[0]), lats_atom(o, pm->items[1]));
        } else if (pm->kind == SX_ATOM) {
            fprintf(o->out, "%s", sx_txt(pm));
        } else {
            lats_error(o, pm, "%s", "a parameter is name, (name type) or (name kind type)");
        }
    }
}

/* `{ name: type ... }` members of table / struct; whitespace-separated, one per source position */
static void emit_typed_members(LatsOut *o, const SxNode *top) {
    for (int i = 2; i < top->count; i++) {
        const SxNode *f = top->items[i];
        if (f->kind != SX_LIST || f->count != 2) {
            lats_error(o, f, "%s", "a member is (name type)");
            return;
        }
        lats_at(o, f->line);
        const SxNode *type = f->items[1];
        if (type->kind == SX_LIST && type->count == 3 && sx_is_atom(type->items[0], "array")) {
            fprintf(o->out, "%s: [%s]%s", lats_atom(o, f->items[0]),
                    lats_atom(o, type->items[1]), lats_atom(o, type->items[2]));
        } else {
            fprintf(o->out, "%s: %s", lats_atom(o, f->items[0]), lats_atom(o, type));
        }
    }
}

/* Is n the `(link "sym")` option of an extern? */
static bool is_link_option(const SxNode *n) {
    return n->kind == SX_LIST && n->count >= 1 && sx_is_atom(n->items[0], "link");
}

/* Options after (extern-global name ...): at most one (link "sym") and one dllimport */
static bool extern_global_options_ok(const SxNode *top) {
    int links = 0, dllimports = 0;
    for (int i = 2; i < top->count; i++) {
        if (is_link_option(top->items[i])) links++;
        else if (sx_is_atom(top->items[i], "dllimport")) dllimports++;
        else return false;
    }
    return links <= 1 && dllimports <= 1;
}

/* Emit ` link "sym"` for an extern's `(link "sym")` option; the backend parser checks the symbol */
static void emit_link_option(LatsOut *o, const SxNode *opt) {
    if (opt->count != 2 || opt->items[1]->kind != SX_STR) {
        lats_error(o, opt, "%s", "the link option is (link \"symbol\")");
        return;
    }
    const char *sym = sx_txt(opt->items[1]);
    if (strpbrk(sym, "\"\\\n")) {
        lats_error(o, opt, "link name '%s' contains a character that is not allowed in a symbol", sym);
        return;
    }
    fprintf(o->out, " link \"%s\"", sym);
}

/* Dataflow forms whose name a fn body can call like a function (plans run kernels, etc.) */
static bool declares_callable_dataflow_name(const char *hd) {
    static const char *const FORMS[] = { "kernel", "pipeline", "plan", "grad", "contract", "scan",
                                         "pairwise", "contract_grad" };
    for (size_t i = 0; i < sizeof(FORMS) / sizeof(FORMS[0]); i++) {
        if (strcmp(hd, FORMS[i]) == 0) return true;
    }
    return false;
}

/* Lowers one macro-expanded top-level form; returns false on a malformed form */
static bool emit_top_form(LatsOut *o, const SxNode *top) {
    const char *hd = top->items[0]->text;
    lats_at(o, top->line);
    if (declares_callable_dataflow_name(hd) && top->count >= 2 && top->items[1]->kind == SX_ATOM) {
        lats_declare(o, top->items[1]->text);
    }

    if (strcmp(hd, "import") == 0 && top->count == 2) {
        o->has_imports = true;
        fprintf(o->out, "import \"%s\"", sx_txt(top->items[1]));
    } else if (strcmp(hd, "const") == 0 && top->count == 3) {
        fprintf(o->out, "const %s = ", sx_txt(top->items[1]));
        if (top->items[2]->kind == SX_LIST && top->items[2]->count == 2 &&
            sx_is_atom(top->items[2]->items[0], "-")) {
            fprintf(o->out, "-%s", sx_txt(top->items[2]->items[1]));
        } else {
            fprintf(o->out, "%s", sx_txt(top->items[2]));
        }
    } else if (strcmp(hd, "extern-global") == 0 && top->count >= 2 && top->count <= 4 &&
               extern_global_options_ok(top)) {
        /* (extern-global name [(link "sym")] [dllimport]) */
        fprintf(o->out, "extern global %s", sx_txt(top->items[1]));
        for (int i = 2; i < top->count; i++) {
            if (is_link_option(top->items[i])) emit_link_option(o, top->items[i]);
            else fprintf(o->out, " dllimport");
        }
    } else if (strcmp(hd, "enum") == 0 && top->count >= 2) {
        fprintf(o->out, "enum %s {", sx_txt(top->items[1]));
        for (int i = 2; i < top->count; i++) {
            const SxNode *e = top->items[i];
            if (e->kind == SX_LIST && e->count == 2) {
                lats_at(o, e->line);
                fprintf(o->out, "%s = %s,", lats_atom(o, e->items[0]), lats_atom(o, e->items[1]));
            } else if (e->kind == SX_ATOM) {
                lats_at(o, e->line);
                fprintf(o->out, "%s,", sx_txt(e));
            } else {
                lats_error(o, e, "%s", "an enum member is name or (name value)");
            }
        }
        emit_block_close(o);
    } else if (strcmp(hd, "data") == 0 && top->count >= 3 && top->items[1]->kind == SX_ATOM) {
        if (!emit_data_form(o, top)) return false;
    } else if (strcmp(hd, "generic-fn") == 0 && top->count >= 5 &&
               top->items[1]->kind == SX_LIST && top->items[1]->count >= 1 &&
               top->items[2]->kind == SX_ATOM && top->items[3]->kind == SX_LIST) {
        /* Monomorphized generic function template:
         *   (generic-fn (T ...) name (params...) body...) */
        if (o->generic_count >= 64) { lats_error(o, top, "%s", "too many generic-fn templates (max 64)"); return false; }
        if (top->items[1]->count > 8) { lats_error(o, top, "%s", "generic-fn supports up to 8 type parameters"); return false; }
        LatsGeneric *g = &o->generics[o->generic_count++];
        memset(g, 0, sizeof(*g));
        snprintf(g->name, sizeof(g->name), "%s", sx_txt(top->items[2]));
        for (int i = 0; i < top->items[1]->count; i++) {
            if (top->items[1]->items[i]->kind != SX_ATOM) { lats_error(o, top, "%s", "generic type parameter must be an identifier"); return false; }
            snprintf(g->tparams[g->tparam_count++], 64, "%s", sx_txt(top->items[1]->items[i]));
        }
        g->form = sx_clone_subst_types(top, g->tparams, NULL, 0, NULL, NULL);
    } else if (strcmp(hd, "specialize") == 0 && (top->count == 3 || top->count == 4) &&
               top->items[1]->kind == SX_ATOM && top->items[2]->kind == SX_LIST) {
        /* Monomorphize a generic-fn for concrete type arguments:
         *   (specialize name (ConcreteT0 ...) [AliasName]) */
        const char *gname = sx_txt(top->items[1]);
        LatsGeneric *g = NULL;
        for (int i = 0; i < o->generic_count; i++) {
            if (strcmp(o->generics[i].name, gname) == 0) { g = &o->generics[i]; break; }
        }
        if (!g) { lats_error(o, top->items[1], "unknown generic-fn '%s'", gname); return false; }
        if (top->items[2]->count != g->tparam_count) {
            lats_error(o, top->items[2], "wrong number of type arguments for generic-fn '%s'", gname);
            return false;
        }
        const char *concrete[8];
        for (int i = 0; i < g->tparam_count; i++) {
            const SxNode *targ = top->items[2]->items[i];
            if (targ->kind != SX_ATOM || !is_identifier(targ->text)) {
                lats_error(o, targ, "%s", "type argument must be an identifier");
                return false;
            }
            concrete[i] = targ->text;
        }
        if (top->count == 4 && (top->items[3]->kind != SX_ATOM || !is_identifier(top->items[3]->text))) {
            lats_error(o, top->items[3], "%s", "the specialization name must be an identifier");
            return false;
        }
        /* The default name joins every type argument: pick_u32 alone would let
         * (specialize pick (u32 u8)) and (specialize pick (u32 u64)) collide */
        char alias[128];
        if (top->count == 4) {
            snprintf(alias, sizeof(alias), "%s", top->items[3]->text);
        } else {
            int len = snprintf(alias, sizeof(alias), "%s", gname);
            for (int i = 0; i < g->tparam_count && len < (int)sizeof(alias); i++) {
                len += snprintf(alias + len, sizeof(alias) - (size_t)len, "_%s", concrete[i]);
            }
        }
        if (strlen(alias) >= 64) {
            lats_error(o, top, "specialization name '%s' is too long (max 63 characters)", alias);
            return false;
        }
        /* Build a synthetic `(fn <alias> <params> <body...>)` with all type params substituted */
        SxNode *spec = (SxNode *)calloc(1, sizeof(SxNode));
        spec->kind = SX_LIST;
        spec->line = top->line;
        spec->count = g->form->count - 1;
        spec->cap = spec->count;
        spec->items = (SxNode **)calloc((size_t)spec->count, sizeof(SxNode *));
        spec->items[0] = (SxNode *)calloc(1, sizeof(SxNode));
        spec->items[0]->kind = SX_ATOM; spec->items[0]->line = top->line;
        spec->items[0]->text = (char *)malloc(3); memcpy(spec->items[0]->text, "fn", 3);
        spec->items[1] = (SxNode *)calloc(1, sizeof(SxNode));
        spec->items[1]->kind = SX_ATOM; spec->items[1]->line = top->line;
        size_t al = strlen(alias);
        spec->items[1]->text = (char *)malloc(al + 1); memcpy(spec->items[1]->text, alias, al + 1);
        for (int i = 3; i < g->form->count; i++) {
            spec->items[i - 1] = sx_clone_subst_types(g->form->items[i], g->tparams, concrete, g->tparam_count,
                                                      gname, alias);
        }
        bool ok = emit_top_form(o, spec);
        sx_free(spec);
        if (!ok) return false;
    } else if (strcmp(hd, "machine") == 0 && top->count >= 4 && top->items[1]->kind == SX_ATOM) {
        if (!emit_machine_form(o, top)) return false;
    } else if (strcmp(hd, "tensor") == 0 && top->count >= 3) {
        fprintf(o->out, "rodata_u32 %s = [", sx_txt(top->items[1]));
        for (int i = 2; i < top->count; i++) {
            if (i > 2) fprintf(o->out, ",");
            const char *txt = lats_atom(o, top->items[i]);
            float fv = strtof(txt, NULL);
            uint32_t bits; memcpy(&bits, &fv, 4);
            fprintf(o->out, "0x%08X", bits);
        }
        fprintf(o->out, "]");
    } else if ((strcmp(hd, "rodata_u8") == 0 || strcmp(hd, "rodata_u32") == 0 ||
                strcmp(hd, "rodata_u64") == 0) && top->count >= 2) {
        fprintf(o->out, "%s %s = [", hd, sx_txt(top->items[1]));
        for (int i = 2; i < top->count; i++) {
            if (i > 2) fprintf(o->out, ",");
            if (i > 2 || top->items[i]->line > o->line) lats_at(o, top->items[i]->line);
            fprintf(o->out, "%s", lats_atom(o, top->items[i]));
        }
        fprintf(o->out, "]");
    } else if (strcmp(hd, "global") == 0 && top->count >= 3) {
        int align = 0;
        bool thread_local = false;
        for (int i = 3; i < top->count; i++) {
            const SxNode *opt = top->items[i];
            if (opt->kind == SX_LIST && opt->count == 1 && sx_is_atom(opt->items[0], "thread_local")) {
                thread_local = true;
                continue;
            }
            if (opt->kind == SX_LIST && opt->count == 2 && sx_is_atom(opt->items[0], "align")) {
                const char *text = lats_atom(o, opt->items[1]);
                char *end = NULL;
                long value = strtol(text, &end, 0);
                if (end == text || *end != '\0' || value <= 0 || value > INT_MAX) {
                    lats_error(o, opt, "'align' needs a positive integer, got '%s'", text);
                }
                align = (int)value;
            } else {
                lats_error(o, opt, "%s", "'global' options are (align N) and (thread_local)");
            }
        }
        /* a thread-local's alignment rides on its own attribute (it lives in .tbss) */
        if (thread_local) fprintf(o->out, "@thread_local(%d) ", align);
        else if (align > 0) fprintf(o->out, "@align(%d) ", align);
        if (top->items[2]->kind == SX_LIST && top->items[2]->count == 2 &&
            sx_is_atom(top->items[2]->items[0], "struct")) {
            fprintf(o->out, "global %s: %s", sx_txt(top->items[1]), lats_atom(o, top->items[2]->items[1]));
        } else {
            fprintf(o->out, "global %s[%s]", sx_txt(top->items[1]), lats_atom(o, top->items[2]));
        }
    } else if (strcmp(hd, "struct") == 0 && top->count >= 2) {
        if (sx_is_atom(top->items[1], "LatSlice")) {
            lats_error(o, top, "%s", "'LatSlice' is the built-in slice type; name this struct differently");
            return false;
        }
        fprintf(o->out, "struct %s {", sx_txt(top->items[1]));
        emit_typed_members(o, top);
        emit_block_close(o);
    } else if (strcmp(hd, "extern") == 0 && top->count >= 3) {
        /* An optional trailing (link "sym") names the object-file symbol */
        int count = top->count;
        const SxNode *link = is_link_option(top->items[count - 1]) ? top->items[count - 1] : NULL;
        if (link) count--;
        if (count != 3 && !(count == 5 && sx_is_atom(top->items[3], "->"))) {
            lats_error(o, top, "%s", "'extern' takes (extern name (params...) [-> type] [(link \"symbol\")])");
            return false;
        }
        /* (extern name (p1 p2)) or (extern name ((p1 f32)) -> f32) */
        lats_declare(o, sx_txt(top->items[1]));
        fprintf(o->out, "extern fn %s(", sx_txt(top->items[1]));
        emit_params(o, top->items[2]);
        fprintf(o->out, ")");
        if (count == 5) fprintf(o->out, " -> %s", lats_atom(o, top->items[4]));
        if (link) emit_link_option(o, link);
    } else if (strcmp(hd, "fn") == 0 && top->count >= 3) {
        int idx = 1;
        if (top->items[idx]->kind == SX_ATOM && top->items[idx]->text[0] == '@') {
            fprintf(o->out, "%s ", top->items[idx]->text);
            idx++;
        }
        if (idx + 2 > top->count || top->items[idx]->kind != SX_ATOM || top->items[idx + 1]->kind != SX_LIST) {
            lats_error(o, top, "%s", "malformed 'fn' (expected name and parameter list)");
            return false;
        }
        lats_declare(o, top->items[idx]->text);
        fprintf(o->out, "fn %s(", top->items[idx]->text);
        emit_params(o, top->items[idx + 1]);
        fprintf(o->out, ") {");
        o->in_fn_body = true;
        for (int i = idx + 2; i < top->count; i++) emit_stmt(o, top->items[i]);
        o->in_fn_body = false;
        emit_block_close(o);
    } else if (strcmp(hd, "table") == 0 && top->count >= 2) {
        fprintf(o->out, "table %s {", sx_txt(top->items[1]));
        emit_typed_members(o, top);
        emit_block_close(o);
    } else if ((strcmp(hd, "kernel") == 0 || strcmp(hd, "pipeline") == 0) && top->count >= 3) {
        fprintf(o->out, "%s %s(", hd, sx_txt(top->items[1]));
        emit_params(o, top->items[2]);
        fprintf(o->out, ") {");
        for (int i = 3; i < top->count; i++) emit_stmt(o, top->items[i]);
        emit_block_close(o);
    } else if (strcmp(hd, "grad") == 0 && top->count == 3) {
        fprintf(o->out, "grad %s for %s {}", sx_txt(top->items[1]), sx_txt(top->items[2]));
    } else if (strcmp(hd, "contract") == 0 && top->count >= 4 && top->count <= 6 &&
               top->items[2]->kind == SX_LIST && top->items[2]->count == 3 &&
               top->items[3]->kind == SX_LIST && top->items[3]->count == 2) {
        /* (contract name (C A B) (oplus otimes) [target] [(epilogue clause...)]) */
        const SxNode *target = NULL, *epilogue = NULL;
        for (int i = 4; i < top->count; i++) {
            const SxNode *it = top->items[i];
            if (it->kind == SX_ATOM && !target && !epilogue) target = it;
            else if (it->kind == SX_LIST && it->count > 0 && sx_is_atom(it->items[0], "epilogue") && !epilogue) epilogue = it;
            else {
                lats_error(o, it, "%s", "after the semiring a contract takes a target name and/or (epilogue clause...)");
                return false;
            }
        }
        fprintf(o->out, "contract %s(%s, %s, %s) : (%s, %s)",
                sx_txt(top->items[1]),
                sx_txt(top->items[2]->items[0]), sx_txt(top->items[2]->items[1]), sx_txt(top->items[2]->items[2]),
                sx_txt(top->items[3]->items[0]), sx_txt(top->items[3]->items[1]));
        if (target) fprintf(o->out, " @%s", sx_txt(target));
        if (epilogue) {
            fputs(" epilogue", o->out);
            emit_epilogue_clauses(o, epilogue, 1, "(epilogue ...)");
        }
    } else if (strcmp(hd, "fused_rows") == 0) {
        /* (fused_rows name clause...): a generated row kernel, see ptx_epilogue.c */
        if (top->count < 2 || top->items[1]->kind != SX_ATOM) {
            lats_error(o, top, "%s", "fused_rows needs a kernel name: (fused_rows name clause...)");
            return false;
        }
        lats_declare(o, top->items[1]->text); /* its launcher is callable from fn bodies */
        fprintf(o->out, "fused_rows %s", top->items[1]->text);
        emit_epilogue_clauses(o, top, 2, "fused_rows");
    } else if (strcmp(hd, "scan") == 0 && (top->count == 4 || top->count == 5) &&
               top->items[2]->kind == SX_LIST && top->items[2]->count == 2) {
        char tgt[64] = "";
        if (top->count == 5 && top->items[4]->kind == SX_ATOM) {
            snprintf(tgt, sizeof(tgt), " @%s", sx_txt(top->items[4]));
        }
        fprintf(o->out, "scan %s(%s, %s) : %s%s",
                sx_txt(top->items[1]),
                sx_txt(top->items[2]->items[0]), sx_txt(top->items[2]->items[1]),
                sx_txt(top->items[3]), tgt);
    } else if (strcmp(hd, "pairwise") == 0 && top->count == 5 &&
               top->items[2]->kind == SX_LIST && top->items[2]->count == 2) {
        fprintf(o->out, "pairwise %s(%s, %s) : %s (%s)",
                sx_txt(top->items[1]),
                sx_txt(top->items[2]->items[0]), sx_txt(top->items[2]->items[1]),
                sx_txt(top->items[3]), sx_txt(top->items[4]));
    } else if (strcmp(hd, "contract_grad") == 0 && top->count == 4 &&
               top->items[2]->kind == SX_LIST && top->items[2]->count == 5 &&
               top->items[3]->kind == SX_LIST && top->items[3]->count == 2) {
        fprintf(o->out, "contract_grad %s(%s, %s, %s, %s, %s) : (%s, %s)",
                sx_txt(top->items[1]),
                sx_txt(top->items[2]->items[0]), sx_txt(top->items[2]->items[1]),
                sx_txt(top->items[2]->items[2]), sx_txt(top->items[2]->items[3]),
                sx_txt(top->items[2]->items[4]),
                sx_txt(top->items[3]->items[0]), sx_txt(top->items[3]->items[1]));
    } else if (strcmp(hd, "plan") == 0 && top->count >= 3) {
        fprintf(o->out, "plan %s for %s {", sx_txt(top->items[1]), sx_txt(top->items[2]));
        for (int i = 3; i < top->count; i++) {
            const SxNode *opt = top->items[i];
            if (opt->kind == SX_LIST && opt->count == 3 && sx_is_atom(opt->items[0], "layout")) {
                lats_at(o, opt->line);
                fprintf(o->out, "layout %s = %s", lats_atom(o, opt->items[1]), lats_atom(o, opt->items[2]));
            } else if (opt->kind == SX_LIST && opt->count == 2) {
                lats_at(o, opt->line);
                fprintf(o->out, "%s = %s", lats_atom(o, opt->items[0]), lats_atom(o, opt->items[1]));
            } else {
                lats_error(o, opt, "%s", "a plan option is (key value) or (layout table kind)");
            }
        }
        emit_block_close(o);
    } else {
        lats_error(o, top, "unknown or malformed top-level form '%s'", hd);
        return false;
    }
    return !o->err;
}

/*
 * Collects the names of top-level (fn [@attr] name ...) and (extern name ...) forms before
 * lowering, so a fn whose name is also a keyword form is recognised at calls that come
 * before its definition. Parse errors are left for the main pass to report.
 */
static void prescan_user_fns(const char *lats_src, LatsNameList *names) {
    SxParser p;
    memset(&p, 0, sizeof(p));
    p.src = lats_src;
    p.line = 1;
    for (;;) {
        SxNode *top = sx_parse_one(&p);
        if (!top || p.err) { sx_free(top); return; }
        if (top->kind == SX_LIST && top->count >= 2 &&
            (sx_is_atom(top->items[0], "fn") || sx_is_atom(top->items[0], "extern"))) {
            int idx = 1;
            if (top->items[1]->kind == SX_ATOM && top->items[1]->text[0] == '@') idx = 2;
            if (idx < top->count && top->items[idx]->kind == SX_ATOM) name_list_add(names, top->items[idx]->text, top->line);
        }
        sx_free(top);
    }
}

bool lat_lower_lats_source(const char *lats_src, const char *path, char **out_lat_src) {
    return lat_lower_lats_source_ex(lats_src, path, out_lat_src, true);
}

/* report_undeclared_calls is for the program's root file only: an imported file may call
 * functions and externs that other files of the program define or declare. */
bool lat_lower_lats_source_ex(const char *lats_src, const char *path, char **out_lat_src,
                              bool report_undeclared_calls) {
    *out_lat_src = NULL;

    SxParser p;
    memset(&p, 0, sizeof(p));
    p.src = lats_src;
    p.line = 1;

    size_t lat_len = 0;
    FILE *flat = open_memstream(out_lat_src, &lat_len);
    if (!flat) return false;
    char *lifted_str = NULL;
    size_t lifted_len = 0;
    FILE *lifted_f = open_memstream(&lifted_str, &lifted_len);
    if (!lifted_f) { fclose(flat); free(*out_lat_src); *out_lat_src = NULL; return false; }
    LatsOut o = { .out = flat, .lifted = lifted_f, .lifted_id = 0, .path = path, .line = 1, .line_empty = true, .err = false };

    prescan_user_fns(lats_src, &o.user_fns);
    /* FNV-1a of the path: a file and the files it imports each lift their own helpers */
    uint32_t path_hash = 2166136261u;
    for (const char *c = path; *c; c++) path_hash = (path_hash ^ (uint8_t)*c) * 16777619u;
    snprintf(o.helper_tag, sizeof(o.helper_tag), "_%08x", path_hash);

    SxMacro macros[64];
    int mcnt = 0;
    SxMacroCtx mctx;
    memset(&mctx, 0, sizeof(mctx));
    bool failed = false;

    for (;;) {
        SxNode *top = sx_parse_one(&p);
        if (p.err) {
            fprintf(stderr, "%s: .lats parse error: %s\n", path, p.err_msg);
            sx_free(top);
            failed = true;
            break;
        }
        if (!top) break;
        if (top->kind != SX_LIST || top->count == 0 || top->items[0]->kind != SX_ATOM) {
            fprintf(stderr, "%s:%d: .lats error: expected top-level S-expression form\n", path, top->line);
            sx_free(top);
            failed = true;
            break;
        }
        if (strcmp(top->items[0]->text, "defmacro") == 0) {
            if (top->count != 4 || top->items[1]->kind != SX_ATOM || top->items[2]->kind != SX_LIST) {
                fprintf(stderr, "%s:%d: .lats error: malformed defmacro\n", path, top->line);
                sx_free(top);
                failed = true;
                break;
            }
            if (mcnt >= 64) {
                fprintf(stderr, "%s:%d: .lats error: too many macros (max 64)\n", path, top->line);
                sx_free(top);
                failed = true;
                break;
            }
            if (top->items[2]->count > 16) {
                fprintf(stderr, "%s:%d: .lats error: macro '%s' exceeds maximum 16 parameters\n",
                        path, top->line, top->items[1]->text);
                sx_free(top);
                failed = true;
                break;
            }
            if (strlen(top->items[1]->text) >= sizeof(macros[0].name)) {
                fprintf(stderr, "%s:%d: .lats error: macro name '%s' exceeds maximum 63 characters\n",
                        path, top->line, top->items[1]->text);
                sx_free(top);
                failed = true;
                break;
            }
            SxMacro *m = &macros[mcnt++];
            memset(m, 0, sizeof(*m));
            snprintf(m->name, sizeof(m->name), "%s", top->items[1]->text);
            for (int i = 0; i < top->items[2]->count; i++) {
                if (top->items[2]->items[i]->kind != SX_ATOM) {
                    fprintf(stderr, "%s:%d: .lats error: macro parameter must be an identifier\n", path, top->line);
                    sx_free(top);
                    failed = true;
                    break;
                }
                if (strlen(top->items[2]->items[i]->text) >= sizeof(m->params[0])) {
                    fprintf(stderr, "%s:%d: .lats error: macro parameter '%s' exceeds maximum 63 characters\n",
                            path, top->line, top->items[2]->items[i]->text);
                    sx_free(top);
                    failed = true;
                    break;
                }
                snprintf(m->params[m->param_count++], 64, "%s", top->items[2]->items[i]->text);
            }
            if (failed) break;
            m->body = top->items[3];
            top->items[3] = NULL;
            sx_free(top);
            continue;
        }
        mctx.nodes_created = 0;
        top = sx_expand_macros(top, macros, mcnt, 0, &mctx);
        if (mctx.err) {
            fprintf(stderr, "%s: .lats macro error: %s\n", path, mctx.err_msg);
            sx_free(top);
            failed = true;
            break;
        }
        if (!top || top->kind != SX_LIST || top->count == 0 || top->items[0]->kind != SX_ATOM) {
            fprintf(stderr, "%s:%d: .lats error: macro expanded to invalid top-level form\n", path, top ? top->line : p.line);
            sx_free(top);
            failed = true;
            break;
        }
        bool ok = emit_top_form(&o, top);
        sx_free(top);
        if (!ok) {
            failed = true;
            break;
        }
    }

    if (!failed) {
        if (report_undeclared_calls) check_recorded_calls(&o);
        failed = o.err;
    }
    name_list_free(&o.declared);
    name_list_free(&o.user_fns);
    name_list_free(&o.calls);
    for (int m = 0; m < mcnt; m++) sx_free(macros[m].body);
    for (int g = 0; g < o.generic_count; g++) sx_free(o.generics[g].form);
    fclose(lifted_f);
    if (lifted_str && lifted_len > 0) {
        fputc('\n', flat);
        fwrite(lifted_str, 1, lifted_len, flat);
    }
    free(lifted_str);
    fputc('\n', flat);
    fclose(flat);
    /* Always defined, so a fn can take a LatSlice parameter without using any slice-* form.
     * No newline: the lowered text must keep every .lats line on its own line number. */
    if (!failed && *out_lat_src) {
        const char *slice_hdr = lat_lats_lowered_prelude;
        size_t hlen = strlen(slice_hdr);
        size_t slen = strlen(*out_lat_src);
        char *with_hdr = (char *)malloc(hlen + slen + 1);
        if (with_hdr) {
            memcpy(with_hdr, slice_hdr, hlen);
            memcpy(with_hdr + hlen, *out_lat_src, slen + 1);
            free(*out_lat_src);
            *out_lat_src = with_hdr;
        }
    }
    if (failed) {
        free(*out_lat_src);
        *out_lat_src = NULL;
        return false;
    }
    return true;
}
