#define _GNU_SOURCE
#include "lattice.h"
#include "lattice_sys.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * Unified `.lats` S-Expression Canonical Frontend
 *
 * Parses a single `.lats` file containing ANY combination of:
 *   - Plane 0 Systems:    (import ...) (const ...) (global ...) (struct ...) (extern ...) (fn ...)
 *   - Plane 1/2 Dataflow: (table ...) (kernel ...) (pipeline ...) (plan ...)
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

static void sx_push(SxNode *list, SxNode *child) {
    if (list->count >= list->cap) {
        list->cap = list->cap ? list->cap * 2 : 8;
        list->items = (SxNode **)realloc(list->items, (size_t)list->cap * sizeof(SxNode *));
    }
    list->items[list->count++] = child;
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
            if (ch) sx_push(list, ch);
            if (p->err) { p->depth--; return list; }
        }
    }

    if (c == '"') {
        p->pos++;
        size_t s0 = p->pos;
        while (p->src[p->pos] && p->src[p->pos] != '"') {
            if (p->src[p->pos] == '\\' && p->src[p->pos + 1]) p->pos += 2;
            else {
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
        n->text = (char *)malloc(len + 1);
        memcpy(n->text, p->src + s0, len);
        n->text[len] = '\0';
        n->src_start = start;
        n->src_end = p->pos;
        return n;
    }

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
    n->text = (char *)malloc(len + 1);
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
    const char *active[64];
    int active_n;
    bool err;
    char err_msg[256];
} SxMacroCtx;

static SxNode *sx_clone_subst(const SxNode *n, const SxMacro *m, SxNode **args, int argc, SxMacroCtx *ctx) {
    if (!n || ctx->err) return NULL;
    if (++ctx->nodes_created > 65536) {
        ctx->err = true;
        snprintf(ctx->err_msg, sizeof(ctx->err_msg), "line %d: macro expansion exceeded maximum node limit (65536)", n->line);
        return NULL;
    }
    if (n->kind == SX_ATOM) {
        for (int i = 0; i < m->param_count && i < argc; i++) {
            if (strcmp(n->text, m->params[i]) == 0) {
                SxMacro empty;
                memset(&empty, 0, sizeof(empty));
                return sx_clone_subst(args[i], &empty, NULL, 0, ctx);
            }
        }
    }
    SxNode *c = sx_new(n->kind, n->line);
    if (n->text) {
        size_t l = strlen(n->text);
        c->text = (char *)malloc(l + 1);
        memcpy(c->text, n->text, l + 1);
    }
    for (int i = 0; i < n->count; i++) {
        SxNode *ch = sx_clone_subst(n->items[i], m, args, argc, ctx);
        if (ctx->err) { sx_free(ch); sx_free(c); return NULL; }
        sx_push(c, ch);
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
                SxNode *exp = sx_clone_subst(macros[i].body, &macros[i], &n->items[1], n->count - 1, ctx);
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

static void emit_expr(FILE *out, const SxNode *n) {
    if (!n) return;
    if (n->kind == SX_ATOM) {
        fprintf(out, "%s", n->text);
        return;
    }
    if (n->kind == SX_STR) {
        fprintf(out, "\"%s\"", n->text);
        return;
    }
    if (n->count == 0) return;
    const SxNode *hd = n->items[0];
    if (hd->kind != SX_ATOM) return;
    const char *op = hd->text;

    if (strcmp(op, "-") == 0 && n->count == 2) {
        fprintf(out, "(-"); emit_expr(out, n->items[1]); fprintf(out, ")");
        return;
    }
    if ((strcmp(op, "!") == 0 || strcmp(op, "not") == 0) && n->count == 2) {
        fprintf(out, "(!"); emit_expr(out, n->items[1]); fprintf(out, ")");
        return;
    }
    if (strcmp(op, "~") == 0 && n->count == 2) {
        fprintf(out, "(~"); emit_expr(out, n->items[1]); fprintf(out, ")");
        return;
    }
    if (strcmp(op, "addr") == 0 && n->count == 2) {
        fprintf(out, "(&"); emit_expr(out, n->items[1]); fprintf(out, ")");
        return;
    }
    if (is_binop(op) && n->count >= 3) {
        /* Support n-ary (+ a b c ...) cleanly! */
        fprintf(out, "(");
        emit_expr(out, n->items[1]);
        for (int i = 2; i < n->count; i++) {
            fprintf(out, " %s ", op);
            emit_expr(out, n->items[i]);
        }
        fprintf(out, ")");
        return;
    }
    if (strcmp(op, "idx") == 0 && n->count == 3) {
        emit_expr(out, n->items[1]);
        fprintf(out, "[");
        emit_expr(out, n->items[2]);
        fprintf(out, "]");
        return;
    }
    if (strcmp(op, "arrow") == 0 && n->count == 3) {
        emit_expr(out, n->items[1]);
        fprintf(out, "->%s", sx_txt(n->items[2]));
        return;
    }
    if (strcmp(op, "dot") == 0 && n->count == 3) {
        emit_expr(out, n->items[1]);
        fprintf(out, ".%s", sx_txt(n->items[2]));
        return;
    }
    if (strcmp(op, "field") == 0 && n->count >= 3) {
        /* Plane 1/2 field read: (field p x) or 2D stencil (field p x dx dy) */
        fprintf(out, "%s.%s", sx_txt(n->items[1]), sx_txt(n->items[2]));
        if (n->count == 5) {
            fprintf(out, "[%s, %s]", sx_txt(n->items[3]), sx_txt(n->items[4]));
        }
        return;
    }
    /* Function / intrinsic call */
    fprintf(out, "%s(", op);
    for (int i = 1; i < n->count; i++) {
        if (i > 1) fprintf(out, ", ");
        emit_expr(out, n->items[i]);
    }
    fprintf(out, ")");
}

static void emit_indent(FILE *out, int ind) {
    for (int i = 0; i < ind; i++) fputs("    ", out);
}

static void emit_stmt(FILE *out, const SxNode *n, int ind) {
    if (!n || n->kind != SX_LIST || n->count == 0) return;
    const SxNode *hd = n->items[0];
    if (hd->kind != SX_ATOM) return;
    const char *op = hd->text;

    if (strcmp(op, "do") == 0 || strcmp(op, "then") == 0 || strcmp(op, "else") == 0) {
        for (int i = 1; i < n->count; i++) emit_stmt(out, n->items[i], ind);
        return;
    }
    if (strcmp(op, "let") == 0 && n->count >= 3) {
        emit_indent(out, ind);
        const SxNode *rhs = n->items[2];
        if (rhs->kind == SX_LIST && rhs->count >= 3 && sx_is_atom(rhs->items[0], "array")) {
            /* (let arr (array 8 i64)) -> let arr: [8]i64 */
            fprintf(out, "let %s: [%s]%s\n", sx_txt(n->items[1]), sx_txt(rhs->items[1]), sx_txt(rhs->items[2]));
        } else if (rhs->kind == SX_LIST && rhs->count >= 2 && sx_is_atom(rhs->items[0], "struct")) {
            /* (let s (struct Foo)) or (let s (struct Foo) init_expr) */
            fprintf(out, "let %s: %s", sx_txt(n->items[1]), sx_txt(rhs->items[1]));
            if (n->count >= 4) {
                fprintf(out, " = ");
                emit_expr(out, n->items[3]);
            }
            fprintf(out, "\n");
        } else {
            fprintf(out, "let %s = ", sx_txt(n->items[1]));
            emit_expr(out, rhs);
            fprintf(out, "\n");
        }
        return;
    }
    if (strcmp(op, "set") == 0 && n->count == 3) {
        emit_indent(out, ind);
        emit_expr(out, n->items[1]);
        fprintf(out, " = ");
        emit_expr(out, n->items[2]);
        fprintf(out, "\n");
        return;
    }
    if (strcmp(op, "if") == 0 && n->count >= 3) {
        emit_indent(out, ind);
        fprintf(out, "if ");
        emit_expr(out, n->items[1]);
        fprintf(out, " {\n");
        emit_stmt(out, n->items[2], ind + 1);
        emit_indent(out, ind);
        if (n->count >= 4) {
            fprintf(out, "} else {\n");
            emit_stmt(out, n->items[3], ind + 1);
            emit_indent(out, ind);
        }
        fprintf(out, "}\n");
        return;
    }
    if (strcmp(op, "while") == 0 && n->count >= 2) {
        emit_indent(out, ind);
        fprintf(out, "while ");
        emit_expr(out, n->items[1]);
        fprintf(out, " {\n");
        for (int i = 2; i < n->count; i++) emit_stmt(out, n->items[i], ind + 1);
        emit_indent(out, ind);
        fprintf(out, "}\n");
        return;
    }
    if (strcmp(op, "switch") == 0 && n->count >= 2) {
        emit_indent(out, ind);
        fprintf(out, "switch ");
        emit_expr(out, n->items[1]);
        fprintf(out, " {\n");
        for (int i = 2; i < n->count; i++) {
            const SxNode *c = n->items[i];
            if (c->kind != SX_LIST || c->count == 0) continue;
            emit_indent(out, ind + 1);
            if (sx_is_atom(c->items[0], "case") && c->count >= 2) {
                fprintf(out, "case %s: {\n", sx_txt(c->items[1]));
                for (int j = 2; j < c->count; j++) emit_stmt(out, c->items[j], ind + 2);
                emit_indent(out, ind + 1); fprintf(out, "}\n");
            } else if (sx_is_atom(c->items[0], "default")) {
                fprintf(out, "default: {\n");
                for (int j = 1; j < c->count; j++) emit_stmt(out, c->items[j], ind + 2);
                emit_indent(out, ind + 1); fprintf(out, "}\n");
            }
        }
        emit_indent(out, ind);
        fprintf(out, "}\n");
        return;
    }
    if (strcmp(op, "return") == 0) {
        emit_indent(out, ind);
        if (n->count >= 2) { fprintf(out, "return "); emit_expr(out, n->items[1]); fprintf(out, "\n"); }
        else fprintf(out, "return 0\n");
        return;
    }
    if (strcmp(op, "break") == 0) { emit_indent(out, ind); fprintf(out, "break\n"); return; }
    if (strcmp(op, "continue") == 0) { emit_indent(out, ind); fprintf(out, "continue\n"); return; }
    if (strcmp(op, "where") == 0 && n->count == 2) {
        emit_indent(out, ind); fprintf(out, "where "); emit_expr(out, n->items[1]); fprintf(out, "\n");
        return;
    }
    if (strcmp(op, "emit") == 0 && n->count == 3) {
        emit_indent(out, ind); fprintf(out, "emit %s = ", sx_txt(n->items[1])); emit_expr(out, n->items[2]); fprintf(out, "\n");
        return;
    }
    if (strcmp(op, "require") == 0 && n->count == 2) {
        emit_indent(out, ind); fprintf(out, "require "); emit_expr(out, n->items[1]); fprintf(out, "\n");
        return;
    }

    /* Expression statement (e.g. function call) */
    emit_indent(out, ind);
    emit_expr(out, n);
    fprintf(out, "\n");
}

static void emit_kernel_params(FILE *out, const SxNode *plist) {
    if (!plist || plist->kind != SX_LIST) return;
    for (int i = 0; i < plist->count; i++) {
        if (i > 0) fprintf(out, ", ");
        const SxNode *pm = plist->items[i];
        if (pm->kind == SX_LIST && pm->count == 3) {
            /* (v table Vec) or (r reduce sum) */
            fprintf(out, "%s: %s %s", sx_txt(pm->items[0]), sx_txt(pm->items[1]), sx_txt(pm->items[2]));
        } else if (pm->kind == SX_LIST && pm->count == 2) {
            /* (k f32) */
            fprintf(out, "%s: %s", sx_txt(pm->items[0]), sx_txt(pm->items[1]));
        } else if (pm->kind == SX_ATOM) {
            fprintf(out, "%s", sx_txt(pm));
        }
    }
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
        const char *hd = top->items[0]->text;

        if (strcmp(hd, "import") == 0 && top->count == 2) {
            fprintf(flat, "import \"%s\"\n", sx_txt(top->items[1]));
        } else if (strcmp(hd, "const") == 0 && top->count == 3) {
            fprintf(flat, "const %s = ", sx_txt(top->items[1]));
            if (top->items[2]->kind == SX_LIST && top->items[2]->count == 2 &&
                sx_is_atom(top->items[2]->items[0], "-")) {
                fprintf(flat, "-%s\n", sx_txt(top->items[2]->items[1]));
            } else {
                fprintf(flat, "%s\n", sx_txt(top->items[2]));
            }
        } else if (strcmp(hd, "extern-global") == 0 && top->count == 2) {
            fprintf(flat, "extern global %s\n", sx_txt(top->items[1]));
        } else if (strcmp(hd, "enum") == 0 && top->count >= 2) {
            fprintf(flat, "enum %s {\n", sx_txt(top->items[1]));
            for (int i = 2; i < top->count; i++) {
                const SxNode *e = top->items[i];
                if (e->kind == SX_LIST && e->count == 2) {
                    fprintf(flat, "    %s = %s,\n", sx_txt(e->items[0]), sx_txt(e->items[1]));
                } else if (e->kind == SX_ATOM) {
                    fprintf(flat, "    %s,\n", sx_txt(e));
                }
            }
            fprintf(flat, "}\n");
        } else if ((strcmp(hd, "rodata_u8") == 0 || strcmp(hd, "rodata_u32") == 0 ||
                    strcmp(hd, "rodata_u64") == 0) && top->count >= 2) {
            fprintf(flat, "%s %s = [", hd, sx_txt(top->items[1]));
            for (int i = 2; i < top->count; i++) {
                if (i > 2) fprintf(flat, ", ");
                fprintf(flat, "%s", sx_txt(top->items[i]));
            }
            fprintf(flat, "]\n");
        } else if (strcmp(hd, "global") == 0 && top->count >= 3) {
            int align = 0;
            for (int i = 3; i < top->count; i++) {
                if (top->items[i]->kind == SX_LIST && top->items[i]->count == 2 &&
                    sx_is_atom(top->items[i]->items[0], "align")) {
                    align = atoi(sx_txt(top->items[i]->items[1]));
                }
            }
            if (align > 0) fprintf(flat, "@align(%d) ", align);
            if (top->items[2]->kind == SX_LIST && top->items[2]->count == 2 &&
                sx_is_atom(top->items[2]->items[0], "struct")) {
                fprintf(flat, "global %s: %s\n", sx_txt(top->items[1]), sx_txt(top->items[2]->items[1]));
            } else {
                fprintf(flat, "global %s[%s]\n", sx_txt(top->items[1]), sx_txt(top->items[2]));
            }
        } else if (strcmp(hd, "struct") == 0 && top->count >= 2) {
            fprintf(flat, "struct %s {\n", sx_txt(top->items[1]));
            for (int i = 2; i < top->count; i++) {
                const SxNode *f = top->items[i];
                if (f->kind == SX_LIST && f->count == 2) {
                    if (f->items[1]->kind == SX_LIST && f->items[1]->count >= 3 &&
                        sx_is_atom(f->items[1]->items[0], "array")) {
                        fprintf(flat, "    %s: [%s]%s\n", sx_txt(f->items[0]),
                                sx_txt(f->items[1]->items[1]), sx_txt(f->items[1]->items[2]));
                    } else {
                        fprintf(flat, "    %s: %s\n", sx_txt(f->items[0]), sx_txt(f->items[1]));
                    }
                }
            }
            fprintf(flat, "}\n");
        } else if (strcmp(hd, "extern") == 0 && top->count >= 3) {
            /* (extern name (p1 p2)) or (extern name ((p1 f32)) -> f32) */
            fprintf(flat, "extern fn %s(", sx_txt(top->items[1]));
            const SxNode *pl = top->items[2];
            if (pl->kind == SX_LIST) {
                for (int i = 0; i < pl->count; i++) {
                    if (i > 0) fprintf(flat, ", ");
                    if (pl->items[i]->kind == SX_LIST && pl->items[i]->count == 2)
                        fprintf(flat, "%s: %s", sx_txt(pl->items[i]->items[0]), sx_txt(pl->items[i]->items[1]));
                    else fprintf(flat, "%s", sx_txt(pl->items[i]));
                }
            }
            fprintf(flat, ")");
            if (top->count >= 5 && sx_is_atom(top->items[3], "->")) {
                fprintf(flat, " -> %s", sx_txt(top->items[4]));
            }
            fprintf(flat, "\n");
        } else if (strcmp(hd, "fn") == 0 && top->count >= 3) {
            int idx = 1;
            if (top->items[idx]->kind == SX_ATOM && top->items[idx]->text[0] == '@') {
                fprintf(flat, "%s ", top->items[idx]->text);
                idx++;
            }
            if (idx + 2 > top->count || top->items[idx]->kind != SX_ATOM || top->items[idx + 1]->kind != SX_LIST) {
                fprintf(stderr, "%s:%d: .lats error: malformed 'fn' (expected name and parameter list)\n", path, top->line);
                sx_free(top);
                failed = true;
                break;
            }
            const char *fname = top->items[idx++]->text;
            const SxNode *pl = top->items[idx++];
            fprintf(flat, "fn %s(", fname);
            if (pl->kind == SX_LIST) {
                for (int i = 0; i < pl->count; i++) {
                    if (i > 0) fprintf(flat, ", ");
                    if (pl->items[i]->kind == SX_LIST && pl->items[i]->count == 2)
                        fprintf(flat, "%s: %s", sx_txt(pl->items[i]->items[0]), sx_txt(pl->items[i]->items[1]));
                    else fprintf(flat, "%s", sx_txt(pl->items[i]));
                }
            }
            fprintf(flat, ") {\n");
            for (int i = idx; i < top->count; i++) emit_stmt(flat, top->items[i], 1);
            fprintf(flat, "}\n");
        } else if (strcmp(hd, "table") == 0 && top->count >= 2) {
            fprintf(flat, "table %s {\n", sx_txt(top->items[1]));
            for (int i = 2; i < top->count; i++) {
                const SxNode *f = top->items[i];
                if (f->kind == SX_LIST && f->count == 2) {
                    fprintf(flat, "    %s: %s\n", sx_txt(f->items[0]), sx_txt(f->items[1]));
                }
            }
            fprintf(flat, "}\n");
        } else if (strcmp(hd, "kernel") == 0 && top->count >= 3) {
            fprintf(flat, "kernel %s(", sx_txt(top->items[1]));
            emit_kernel_params(flat, top->items[2]);
            fprintf(flat, ") {\n");
            for (int i = 3; i < top->count; i++) emit_stmt(flat, top->items[i], 1);
            fprintf(flat, "}\n");
        } else if (strcmp(hd, "pipeline") == 0 && top->count >= 3) {
            fprintf(flat, "pipeline %s(", sx_txt(top->items[1]));
            emit_kernel_params(flat, top->items[2]);
            fprintf(flat, ") {\n");
            for (int i = 3; i < top->count; i++) emit_stmt(flat, top->items[i], 1);
            fprintf(flat, "}\n");
        } else if (strcmp(hd, "plan") == 0 && top->count >= 3) {
            fprintf(flat, "plan %s for %s { ", sx_txt(top->items[1]), sx_txt(top->items[2]));
            for (int i = 3; i < top->count; i++) {
                const SxNode *o = top->items[i];
                if (o->kind != SX_LIST || o->count < 2) continue;
                if (sx_is_atom(o->items[0], "layout") && o->count == 3) {
                    fprintf(flat, "layout %s = %s  ", sx_txt(o->items[1]), sx_txt(o->items[2]));
                } else if (o->count == 2) {
                    fprintf(flat, "%s = %s  ", sx_txt(o->items[0]), sx_txt(o->items[1]));
                }
            }
            fprintf(flat, "}\n");
        } else {
            fprintf(stderr, "%s:%d: .lats error: unknown or malformed top-level form '%s'\n", path, top->line, hd);
            sx_free(top);
            failed = true;
            break;
        }
        sx_free(top);
    }

    for (int m = 0; m < mcnt; m++) sx_free(macros[m].body);
    fclose(flat);
    if (failed) {
        free(*out_lat_src);
        *out_lat_src = NULL;
        return false;
    }
    return true;
}
