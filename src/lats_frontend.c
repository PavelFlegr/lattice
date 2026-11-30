#define _GNU_SOURCE
#include "lattice.h"
#include "lattice_sys.h"

#include <ctype.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

typedef struct {
    FILE *out;
    FILE *lifted;      /* side stream for auto-lifted Plane-1/2 tables/kernels/plans */
    int lifted_id;
    const char *path;
    int line;          /* 1-based line currently being written */
    int depth;         /* current AST recursion depth in emit_expr / emit_stmt */
    bool line_empty;   /* nothing written on `line` yet, so no separator is needed */
    bool in_machine;   /* true only while lowering a hardware (machine ...) transition */
    bool has_slice;    /* true if any slice-* form was used (emits struct LatSlice) */
    unsigned slice_mask; /* emitted bounds-checked slice helpers */
    LatsAdt adts[64];
    int adt_count;
    LatsGeneric generics[64];
    int generic_count;
    bool err;
} LatsOut;

static SxNode *sx_clone_subst_types(const SxNode *n, char tparams[8][64], const char *const *concrete, int nt) {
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
            c->items[i] = sx_clone_subst_types(n->items[i], tparams, concrete, nt);
        }
    }
    return c;
}

static const char *const SLICE_TY_NAMES[5] = { "u8", "u16", "u32", "u64", "f32" };

static int slice_ty_index(const char *suf) {
    for (int i = 0; i < 5; i++) if (strcmp(suf, SLICE_TY_NAMES[i]) == 0) return i;
    return -1;
}

static void ensure_slice_helper(LatsOut *o, int kind, int ty_idx) {
    /* kind: 0=at, 1=put, 2=sub */
    o->has_slice = true;
    unsigned bit = (kind == 2) ? (1u << 10) : (1u << (kind * 5 + ty_idx));
    if (o->slice_mask & bit) return;
    o->slice_mask |= bit;
    if (kind == 0) {
        const char *t = SLICE_TY_NAMES[ty_idx];
        fprintf(o->lifted,
                "\nfn _lats_slice_at_%s(s: LatSlice, idx) {\n"
                "  if idx < 0 || idx >= s->len { assert(0) }\n"
                "  return at_%s(s->ptr, idx)\n}\n", t, t);
    } else if (kind == 1) {
        const char *t = SLICE_TY_NAMES[ty_idx];
        fprintf(o->lifted,
                "\nfn _lats_slice_put_%s(s: LatSlice, idx, val) {\n"
                "  if idx < 0 || idx >= s->len { assert(0) }\n"
                "  put_%s(s->ptr, idx, val)\n"
                "  return 0\n}\n", t, t);
    } else {
        fprintf(o->lifted,
                "\nfn _lats_slice_sub(dst: LatSlice, src: LatSlice, start, sublen, stride) {\n"
                "  if start < 0 || sublen < 0 || start + sublen > src->len { assert(0) }\n"
                "  dst->ptr = src->ptr + start * stride\n"
                "  dst->len = sublen\n"
                "  return 0\n}\n");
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
        o->has_slice = true;
        fprintf(o->out, "("); emit_expr(o, n->items[1]); fprintf(o->out, "->len)");
        return;
    }
    if (strcmp(op, "slice-ptr") == 0 && n->count == 2) {
        o->has_slice = true;
        fprintf(o->out, "("); emit_expr(o, n->items[1]); fprintf(o->out, "->ptr)");
        return;
    }
    if (strncmp(op, "slice-at-", 9) == 0 && n->count == 3) {
        int ti = slice_ty_index(op + 9);
        if (ti < 0) { lats_error(o, n, "unknown slice element type '%s'", op + 9); return; }
        ensure_slice_helper(o, 0, ti);
        fprintf(o->out, "_lats_slice_at_%s(", SLICE_TY_NAMES[ti]);
        emit_expr(o, n->items[1]); fprintf(o->out, ", ");
        emit_expr(o, n->items[2]); fprintf(o->out, ")");
        return;
    }
    if (strncmp(op, "slice-put-", 10) == 0 && n->count == 4) {
        int ti = slice_ty_index(op + 10);
        if (ti < 0) { lats_error(o, n, "unknown slice element type '%s'", op + 10); return; }
        ensure_slice_helper(o, 1, ti);
        fprintf(o->out, "_lats_slice_put_%s(", SLICE_TY_NAMES[ti]);
        emit_expr(o, n->items[1]); fprintf(o->out, ", ");
        emit_expr(o, n->items[2]); fprintf(o->out, ", ");
        emit_expr(o, n->items[3]); fprintf(o->out, ")");
        return;
    }
    if (strcmp(op, "slice-sub") == 0 && n->count == 6) {
        ensure_slice_helper(o, 2, 0);
        fprintf(o->out, "_lats_slice_sub(");
        emit_expr(o, n->items[1]); fprintf(o->out, ", ");
        emit_expr(o, n->items[2]); fprintf(o->out, ", ");
        emit_expr(o, n->items[3]); fprintf(o->out, ", ");
        emit_expr(o, n->items[4]); fprintf(o->out, ", ");
        emit_expr(o, n->items[5]); fprintf(o->out, ")");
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
    /* Function / intrinsic call */
    fprintf(o->out, "%s(", op);
    for (int i = 1; i < n->count; i++) {
        if (i > 1) fprintf(o->out, ", ");
        emit_expr(o, n->items[i]);
    }
    fprintf(o->out, ")");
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
    if (strcmp(op, "slice-init") == 0 && n->count == 4) {
        o->has_slice = true;
        emit_expr(o, n->items[1]); fprintf(o->out, "->ptr = "); emit_expr(o, n->items[2]);
        fprintf(o->out, "; ");
        emit_expr(o, n->items[1]); fprintf(o->out, "->len = "); emit_expr(o, n->items[3]);
        return;
    }
    if (strcmp(op, "match") == 0 && n->count >= 4 && n->items[1]->kind == SX_ATOM) {
        /* Exhaustive ADT pattern match:
         *   (match Type expr
         *     ((Variant a b) body...)
         *     (BareVariant body...)
         *     (_ body...)) */
        const char *tname = sx_txt(n->items[1]);
        const LatsAdt *adt = NULL;
        for (int i = 0; i < o->adt_count; i++) {
            if (strcmp(o->adts[i].name, tname) == 0) { adt = &o->adts[i]; break; }
        }
        if (!adt) { lats_error(o, n->items[1], "unknown ADT '%s' in match", tname); return; }
        int mid = ++o->lifted_id;
        fprintf(o->out, "let __lat_m%d: %s = ", mid, tname);
        emit_expr(o, n->items[2]);
        fprintf(o->out, "\n");

        bool covered[32];
        memset(covered, 0, sizeof(covered));
        for (int a = 3; a < n->count; a++) {
            const SxNode *arm = n->items[a];
            if (arm->kind != SX_LIST || arm->count < 2) {
                lats_error(o, arm, "%s", "match arm must be (Pattern body...)");
                return;
            }
            const SxNode *pat = arm->items[0];
            bool is_wild = (pat->kind == SX_ATOM && strcmp(sx_txt(pat), "_") == 0);
            int vi = -1;
            if (!is_wild) {
                const char *vn = (pat->kind == SX_ATOM) ? sx_txt(pat) :
                                 (pat->kind == SX_LIST && pat->count >= 1 && pat->items[0]->kind == SX_ATOM) ? sx_txt(pat->items[0]) : NULL;
                int pat_arity = (pat->kind == SX_LIST) ? (pat->count - 1) : 0;
                for (int v = 0; v < adt->var_count; v++) {
                    if (vn && strcmp(adt->vars[v].name, vn) == 0) { vi = v; break; }
                }
                if (vi < 0) {
                    char eb[160]; snprintf(eb, sizeof(eb), "unknown variant '%s' for ADT %s", vn ? vn : "?", tname);
                    lats_error(o, pat, "%s", eb); return;
                }
                if (pat_arity != adt->vars[vi].arity) {
                    char eb[160]; snprintf(eb, sizeof(eb), "variant '%s' expects %d field(s), got %d", adt->vars[vi].name, adt->vars[vi].arity, pat_arity);
                    lats_error(o, pat, "%s", eb); return;
                }
                covered[vi] = true;
            } else {
                for (int v = 0; v < adt->var_count; v++) covered[v] = true;
            }
            if (a > 3) fprintf(o->out, " else ");
            if (is_wild) fprintf(o->out, "{");
            else fprintf(o->out, "if __lat_m%d->tag == %s_%s {", mid, tname, adt->vars[vi].name);
            if (!is_wild && pat->kind == SX_LIST) {
                for (int f = 1; f < pat->count; f++) {
                    if (pat->items[f]->kind == SX_ATOM && strcmp(sx_txt(pat->items[f]), "_") != 0) {
                        fprintf(o->out, "\nlet %s = __lat_m%d->p%d", sx_txt(pat->items[f]), mid, f - 1);
                    }
                }
            }
            for (int s = 1; s < arm->count; s++) {
                fprintf(o->out, "\n");
                emit_stmt(o, arm->items[s]);
            }
            fprintf(o->out, "\n}");
        }
        for (int v = 0; v < adt->var_count; v++) {
            if (!covered[v]) {
                char eb[192]; snprintf(eb, sizeof(eb), "non-exhaustive match on %s: missing variant '%s'", tname, adt->vars[v].name);
                lats_error(o, n, "%s", eb);
                return;
            }
        }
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

/* Lowers one macro-expanded top-level form; returns false on a malformed form */
static bool emit_top_form(LatsOut *o, const SxNode *top) {
    const char *hd = top->items[0]->text;
    lats_at(o, top->line);

    if (strcmp(hd, "import") == 0 && top->count == 2) {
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
        /* Standalone Algebraic Data Type (Sum Type):
         *   (data Result (Ok val) (Err code))
         * Emits tag constants, zero-overhead tagged struct, and `Name_mk_<Var>` constructors,
         * enabling compile-time exhaustive `(match Name val ...)`. */
        if (o->adt_count >= 64) { lats_error(o, top, "%s", "too many data ADT declarations (max 64)"); return false; }
        LatsAdt *adt = &o->adts[o->adt_count++];
        memset(adt, 0, sizeof(*adt));
        snprintf(adt->name, sizeof(adt->name), "%s", sx_txt(top->items[1]));
        for (int i = 2; i < top->count; i++) {
            if (adt->var_count >= 32) { lats_error(o, top, "%s", "data ADT supports up to 32 variants"); return false; }
            const SxNode *v = top->items[i];
            LatsAdtVar *av = &adt->vars[adt->var_count];
            if (v->kind == SX_ATOM) {
                snprintf(av->name, sizeof(av->name), "%s", sx_txt(v));
                av->arity = 0;
            } else if (v->kind == SX_LIST && v->count >= 1 && v->items[0]->kind == SX_ATOM) {
                snprintf(av->name, sizeof(av->name), "%s", sx_txt(v->items[0]));
                av->arity = v->count - 1;
                if (av->arity > 4) { lats_error(o, v, "%s", "data variant supports up to 4 payload fields"); return false; }
                if (av->arity > adt->max_arity) adt->max_arity = av->arity;
            } else {
                lats_error(o, v, "%s", "invalid data variant"); return false;
            }
            fprintf(o->out, "const %s_%s = %d\n", adt->name, av->name, adt->var_count);
            adt->var_count++;
        }
        int nfields = adt->max_arity > 0 ? adt->max_arity : 1;
        fprintf(o->out, "struct %s {\n  tag: i64,\n", adt->name);
        for (int f = 0; f < nfields; f++) fprintf(o->out, "  p%d: i64,\n", f);
        fprintf(o->out, "}\n");
        for (int v = 0; v < adt->var_count; v++) {
            fprintf(o->out, "fn %s_mk_%s(dst: %s", adt->name, adt->vars[v].name, adt->name);
            for (int f = 0; f < adt->vars[v].arity; f++) fprintf(o->out, ", f%d", f);
            fprintf(o->out, ") {\n  dst->tag = %s_%s\n", adt->name, adt->vars[v].name);
            for (int f = 0; f < adt->vars[v].arity; f++) fprintf(o->out, "  dst->p%d = f%d\n", f, f);
            for (int f = adt->vars[v].arity; f < nfields; f++) fprintf(o->out, "  dst->p%d = 0\n", f);
            fprintf(o->out, "  return %s_%s\n}\n", adt->name, adt->vars[v].name);
        }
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
        g->form = sx_clone_subst_types(top, g->tparams, NULL, 0);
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
            if (top->items[2]->items[i]->kind != SX_ATOM) { lats_error(o, top->items[2], "%s", "type argument must be an identifier"); return false; }
            concrete[i] = sx_txt(top->items[2]->items[i]);
        }
        char alias[128];
        if (top->count == 4 && top->items[3]->kind == SX_ATOM) {
            snprintf(alias, sizeof(alias), "%s", sx_txt(top->items[3]));
        } else {
            snprintf(alias, sizeof(alias), "%s_%s", gname, concrete[0]);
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
            spec->items[i - 1] = sx_clone_subst_types(g->form->items[i], g->tparams, concrete, g->tparam_count);
        }
        bool ok = emit_top_form(o, spec);
        sx_free(spec);
        if (!ok) return false;
    } else if (strcmp(hd, "machine") == 0 && top->count >= 4 && top->items[1]->kind == SX_ATOM) {
        /* First-class Hardware State Machine (Coalgebra + Algebraic Data Types):
         *   (machine Name
         *     (states Idle (Armed deadline_ns) (Fired count))
         *     (events (Arm ticks) (Tick dt) Reset)
         *     [(exhaustive)]
         *     (on ((Armed d) (Tick dt)) -> (if (<= d dt) (Fired 1) (Armed (- d dt)))
         *       (mmio-write reg 0 d)))
         * Supports both zero-payload bare machines (Name_step(state, event, arg, reg))
         * and ADT payload-carrying machines (struct Name_State + Name_init_<S> + Name_step(st, ev, e0.., reg))
         * with compile-time variant/arity validation and exhaustiveness checking. */
        const char *mname = sx_txt(top->items[1]);
        typedef struct { const char *name; int arity; } MVar;
        MVar states[32], events[32];
        int nstates = 0, nevents = 0;
        int max_s_arity = 0, max_e_arity = 0;
        bool require_exhaustive = false;

        for (int i = 2; i < top->count; i++) {
            const SxNode *cl = top->items[i];
            if (cl->kind != SX_LIST || cl->count < 1 || cl->items[0]->kind != SX_ATOM) continue;
            if (sx_is_atom(cl->items[0], "exhaustive")) {
                require_exhaustive = true;
            } else if (sx_is_atom(cl->items[0], "states")) {
                for (int k = 1; k < cl->count; k++) {
                    if (nstates >= 32) { lats_error(o, cl, "%s", "machine supports up to 32 states"); return false; }
                    const SxNode *it = cl->items[k];
                    if (it->kind == SX_ATOM) {
                        states[nstates].name = sx_txt(it);
                        states[nstates].arity = 0;
                    } else if (it->kind == SX_LIST && it->count >= 1 && it->items[0]->kind == SX_ATOM) {
                        states[nstates].name = sx_txt(it->items[0]);
                        states[nstates].arity = it->count - 1;
                        if (states[nstates].arity > 4) { lats_error(o, it, "%s", "machine state supports up to 4 payload fields"); return false; }
                        if (states[nstates].arity > max_s_arity) max_s_arity = states[nstates].arity;
                    } else {
                        lats_error(o, it, "%s", "invalid machine state declaration");
                        return false;
                    }
                    fprintf(o->out, "const %s_%s = %d\n", mname, states[nstates].name, nstates);
                    nstates++;
                }
            } else if (sx_is_atom(cl->items[0], "events")) {
                for (int k = 1; k < cl->count; k++) {
                    if (nevents >= 32) { lats_error(o, cl, "%s", "machine supports up to 32 events"); return false; }
                    const SxNode *it = cl->items[k];
                    if (it->kind == SX_ATOM) {
                        events[nevents].name = sx_txt(it);
                        events[nevents].arity = 0;
                    } else if (it->kind == SX_LIST && it->count >= 1 && it->items[0]->kind == SX_ATOM) {
                        events[nevents].name = sx_txt(it->items[0]);
                        events[nevents].arity = it->count - 1;
                        if (events[nevents].arity > 4) { lats_error(o, it, "%s", "machine event supports up to 4 payload fields"); return false; }
                        if (events[nevents].arity > max_e_arity) max_e_arity = events[nevents].arity;
                    } else {
                        lats_error(o, it, "%s", "invalid machine event declaration");
                        return false;
                    }
                    fprintf(o->out, "const %s_%s = %d\n", mname, events[nevents].name, nevents);
                    nevents++;
                }
            }
        }

        bool is_adt = (max_s_arity > 0 || max_e_arity > 0);
        if (is_adt) require_exhaustive = true;

        if (is_adt) {
            int nfields = max_s_arity > 0 ? max_s_arity : 1;
            fprintf(o->out, "struct %s_State {\n  tag: i64,\n", mname);
            for (int f = 0; f < nfields; f++) fprintf(o->out, "  p%d: i64,\n", f);
            fprintf(o->out, "}\n");
            for (int s = 0; s < nstates; s++) {
                fprintf(o->out, "fn %s_init_%s(st: %s_State", mname, states[s].name, mname);
                for (int f = 0; f < states[s].arity; f++) fprintf(o->out, ", f%d", f);
                fprintf(o->out, ") {\n  st->tag = %s_%s\n", mname, states[s].name);
                for (int f = 0; f < states[s].arity; f++) fprintf(o->out, "  st->p%d = f%d\n", f, f);
                for (int f = states[s].arity; f < nfields; f++) fprintf(o->out, "  st->p%d = 0\n", f);
                fprintf(o->out, "  return %s_%s\n}\n", mname, states[s].name);
            }
            fprintf(o->out, "fn %s_step(st: %s_State, event", mname, mname);
            for (int f = 0; f < max_e_arity; f++) fprintf(o->out, ", e%d", f);
            fprintf(o->out, ", reg) {\n");
        } else {
            fprintf(o->out, "fn %s_step(state, event, arg, reg) {\n", mname);
        }

        bool covered[32][32];
        memset(covered, 0, sizeof(covered));
        o->in_machine = true;
        for (int i = 2; i < top->count; i++) {
            const SxNode *cl = top->items[i];
            if (cl->kind != SX_LIST || cl->count < 4 || !sx_is_atom(cl->items[0], "on")) continue;
            const SxNode *pat = cl->items[1];
            if (pat->kind != SX_LIST || pat->count != 2 || !sx_is_atom(cl->items[2], "->")) {
                lats_error(o, cl, "%s", "machine rule must be (on (State Event) -> NextState effects...)");
                o->in_machine = false;
                return false;
            }
            const SxNode *sp = pat->items[0];
            const SxNode *ep = pat->items[1];
            int s_idx = -1, e_idx = -1;
            bool s_wild = (sp->kind == SX_ATOM && strcmp(sx_txt(sp), "_") == 0);
            bool e_wild = (ep->kind == SX_ATOM && strcmp(sx_txt(ep), "_") == 0);

            if (!s_wild) {
                const char *sn = (sp->kind == SX_ATOM) ? sx_txt(sp) :
                                 (sp->kind == SX_LIST && sp->count >= 1 && sp->items[0]->kind == SX_ATOM) ? sx_txt(sp->items[0]) : NULL;
                int s_pat_arity = (sp->kind == SX_LIST) ? (sp->count - 1) : 0;
                for (int s = 0; s < nstates; s++) if (sn && strcmp(states[s].name, sn) == 0) { s_idx = s; break; }
                if (s_idx < 0) {
                    char eb[160]; snprintf(eb, sizeof(eb), "unknown state '%s' in machine %s", sn ? sn : "?", mname);
                    lats_error(o, sp, "%s", eb); o->in_machine = false; return false;
                }
                if (s_pat_arity != states[s_idx].arity) {
                    char eb[160]; snprintf(eb, sizeof(eb), "state '%s' expects %d payload field(s), got %d", states[s_idx].name, states[s_idx].arity, s_pat_arity);
                    lats_error(o, sp, "%s", eb); o->in_machine = false; return false;
                }
            }
            if (!e_wild) {
                const char *en = (ep->kind == SX_ATOM) ? sx_txt(ep) :
                                 (ep->kind == SX_LIST && ep->count >= 1 && ep->items[0]->kind == SX_ATOM) ? sx_txt(ep->items[0]) : NULL;
                int e_pat_arity = (ep->kind == SX_LIST) ? (ep->count - 1) : 0;
                for (int e = 0; e < nevents; e++) if (en && strcmp(events[e].name, en) == 0) { e_idx = e; break; }
                if (e_idx < 0) {
                    char eb[160]; snprintf(eb, sizeof(eb), "unknown event '%s' in machine %s", en ? en : "?", mname);
                    lats_error(o, ep, "%s", eb); o->in_machine = false; return false;
                }
                if (e_pat_arity != events[e_idx].arity) {
                    char eb[160]; snprintf(eb, sizeof(eb), "event '%s' expects %d payload field(s), got %d", events[e_idx].name, events[e_idx].arity, e_pat_arity);
                    lats_error(o, ep, "%s", eb); o->in_machine = false; return false;
                }
            }
            for (int s = 0; s < nstates; s++) {
                if (!s_wild && s != s_idx) continue;
                for (int e = 0; e < nevents; e++) {
                    if (!e_wild && e != e_idx) continue;
                    covered[s][e] = true;
                }
            }

            const char *st_expr = is_adt ? "st->tag" : "state";
            if (!s_wild && !e_wild) {
                fprintf(o->out, "if %s == %s_%s && event == %s_%s {\n", st_expr, mname, states[s_idx].name, mname, events[e_idx].name);
            } else if (!s_wild) {
                fprintf(o->out, "if %s == %s_%s {\n", st_expr, mname, states[s_idx].name);
            } else if (!e_wild) {
                fprintf(o->out, "if event == %s_%s {\n", mname, events[e_idx].name);
            } else {
                fprintf(o->out, "if 1 {\n");
            }
            if (is_adt && sp->kind == SX_LIST) {
                for (int f = 1; f < sp->count; f++) {
                    if (sp->items[f]->kind == SX_ATOM && strcmp(sx_txt(sp->items[f]), "_") != 0) {
                        fprintf(o->out, "let %s = st->p%d\n", sx_txt(sp->items[f]), f - 1);
                    }
                }
            }
            if (is_adt && ep->kind == SX_LIST) {
                for (int f = 1; f < ep->count; f++) {
                    if (ep->items[f]->kind == SX_ATOM && strcmp(sx_txt(ep->items[f]), "_") != 0) {
                        fprintf(o->out, "let %s = e%d\n", sx_txt(ep->items[f]), f - 1);
                    }
                }
            }
            for (int e = 4; e < cl->count; e++) {
                emit_stmt(o, cl->items[e]);
                fprintf(o->out, "\n");
            }

            const SxNode *tgt = cl->items[3];
            if (!is_adt) {
                fprintf(o->out, "return ");
                if (tgt->kind == SX_ATOM) {
                    int ti = -1;
                    for (int s = 0; s < nstates; s++) if (strcmp(states[s].name, sx_txt(tgt)) == 0) { ti = s; break; }
                    if (ti < 0) {
                        char eb[160]; snprintf(eb, sizeof(eb), "unknown target state '%s' in machine %s", sx_txt(tgt), mname);
                        lats_error(o, tgt, "%s", eb); o->in_machine = false; return false;
                    }
                    fprintf(o->out, "%s_%s", mname, states[ti].name);
                } else {
                    emit_expr(o, tgt);
                }
                fprintf(o->out, "\n}\n");
            } else {
                /* Emit ADT state transition (supports bare State, (State p0..), or (if cond TgtA TgtB)) */
                const SxNode *branches[2] = { tgt, NULL };
                const SxNode *cond = NULL;
                int nbranches = 1;
                if (tgt->kind == SX_LIST && tgt->count == 4 && sx_is_atom(tgt->items[0], "if")) {
                    cond = tgt->items[1];
                    branches[0] = tgt->items[2];
                    branches[1] = tgt->items[3];
                    nbranches = 2;
                }
                for (int bi = 0; bi < nbranches; bi++) {
                    if (nbranches == 2) {
                        if (bi == 0) { fprintf(o->out, "if "); emit_expr(o, cond); fprintf(o->out, " {\n"); }
                        else fprintf(o->out, "} else {\n");
                    }
                    const SxNode *bt = branches[bi];
                    const char *tn = (bt->kind == SX_ATOM) ? sx_txt(bt) :
                                     (bt->kind == SX_LIST && bt->count >= 1 && bt->items[0]->kind == SX_ATOM) ? sx_txt(bt->items[0]) : NULL;
                    int t_arity = (bt->kind == SX_LIST) ? (bt->count - 1) : 0;
                    int ti = -1;
                    for (int s = 0; s < nstates; s++) if (tn && strcmp(states[s].name, tn) == 0) { ti = s; break; }
                    if (ti < 0) {
                        char eb[160]; snprintf(eb, sizeof(eb), "unknown target state '%s' in machine %s", tn ? tn : "?", mname);
                        lats_error(o, bt, "%s", eb); o->in_machine = false; return false;
                    }
                    if (t_arity != states[ti].arity) {
                        char eb[160]; snprintf(eb, sizeof(eb), "target state '%s' expects %d payload field(s), got %d", states[ti].name, states[ti].arity, t_arity);
                        lats_error(o, bt, "%s", eb); o->in_machine = false; return false;
                    }
                    for (int f = 0; f < t_arity; f++) {
                        fprintf(o->out, "let __lat_mp%d = ", f);
                        emit_expr(o, bt->items[f + 1]);
                        fprintf(o->out, "\n");
                    }
                    fprintf(o->out, "st->tag = %s_%s\n", mname, states[ti].name);
                    for (int f = 0; f < t_arity; f++) fprintf(o->out, "st->p%d = __lat_mp%d\n", f, f);
                    fprintf(o->out, "return %s_%s\n", mname, states[ti].name);
                }
                if (nbranches == 2) fprintf(o->out, "}\n");
                fprintf(o->out, "}\n");
            }
        }
        o->in_machine = false;
        if (require_exhaustive) {
            for (int s = 0; s < nstates; s++) {
                for (int e = 0; e < nevents; e++) {
                    if (!covered[s][e]) {
                        char eb[192]; snprintf(eb, sizeof(eb), "machine %s is non-exhaustive: missing transition for (%s, %s)",
                                               mname, states[s].name, events[e].name);
                        lats_error(o, top, "%s", eb);
                        return false;
                    }
                }
            }
        }
        fprintf(o->out, "return -1\n}");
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
        for (int i = 3; i < top->count; i++) {
            const SxNode *opt = top->items[i];
            if (opt->kind == SX_LIST && opt->count == 2 && sx_is_atom(opt->items[0], "align")) {
                const char *text = lats_atom(o, opt->items[1]);
                char *end = NULL;
                long value = strtol(text, &end, 0);
                if (end == text || *end != '\0' || value <= 0 || value > INT_MAX) {
                    lats_error(o, opt, "'align' needs a positive integer, got '%s'", text);
                }
                align = (int)value;
            } else {
                lats_error(o, opt, "%s", "the only 'global' option is (align N)");
            }
        }
        if (align > 0) fprintf(o->out, "@align(%d) ", align);
        if (top->items[2]->kind == SX_LIST && top->items[2]->count == 2 &&
            sx_is_atom(top->items[2]->items[0], "struct")) {
            fprintf(o->out, "global %s: %s", sx_txt(top->items[1]), lats_atom(o, top->items[2]->items[1]));
        } else {
            fprintf(o->out, "global %s[%s]", sx_txt(top->items[1]), lats_atom(o, top->items[2]));
        }
    } else if (strcmp(hd, "struct") == 0 && top->count >= 2) {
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
        fprintf(o->out, "fn %s(", top->items[idx]->text);
        emit_params(o, top->items[idx + 1]);
        fprintf(o->out, ") {");
        for (int i = idx + 2; i < top->count; i++) emit_stmt(o, top->items[i]);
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

bool lat_lower_lats_source(const char *lats_src, const char *path, char **out_lat_src) {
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
    if (!failed && o.has_slice && *out_lat_src) {
        static const char slice_hdr[] = "struct LatSlice { ptr: i64, len: i64 } ";
        size_t hlen = sizeof(slice_hdr) - 1;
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
