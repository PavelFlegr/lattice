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
        p->pos++;
        SxNode *list = sx_new(SX_LIST, line);
        list->src_start = start;
        for (;;) {
            sx_skip_ws(p);
            if (!p->src[p->pos]) {
                snprintf(p->err_msg, sizeof(p->err_msg), "line %d: unterminated '('", line);
                p->err = true;
                return list;
            }
            if (p->src[p->pos] == ')') {
                p->pos++;
                list->src_end = p->pos;
                return list;
            }
            SxNode *ch = sx_parse_one(p);
            if (ch) sx_push(list, ch);
            if (p->err) return list;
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
        if (p->src[p->pos] == '"') p->pos++;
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
    return n && n->kind == SX_ATOM && strcmp(n->text, s) == 0;
}

static bool is_graph_head(const char *h) {
    return strcmp(h, "rel") == 0      || strcmp(h, "idx") == 0  ||
           strcmp(h, "phys") == 0     || strcmp(h, "join") == 0 ||
           strcmp(h, "view") == 0     || strcmp(h, "tx") == 0   ||
           strcmp(h, "workload") == 0;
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
        fprintf(out, "->%s", n->items[2]->text);
        return;
    }
    if (strcmp(op, "dot") == 0 && n->count == 3) {
        emit_expr(out, n->items[1]);
        fprintf(out, ".%s", n->items[2]->text);
        return;
    }
    if (strcmp(op, "field") == 0 && n->count >= 3) {
        /* Plane 1/2 field read: (field p x) or 2D stencil (field p x dx dy) */
        fprintf(out, "%s.%s", n->items[1]->text, n->items[2]->text);
        if (n->count == 5) {
            fprintf(out, "[%s, %s]", n->items[3]->text, n->items[4]->text);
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
            fprintf(out, "let %s: [%s]%s\n", n->items[1]->text, rhs->items[1]->text, rhs->items[2]->text);
        } else if (rhs->kind == SX_LIST && rhs->count >= 2 && sx_is_atom(rhs->items[0], "struct")) {
            /* (let s (struct Foo)) or (let s (struct Foo) init_expr) */
            fprintf(out, "let %s: %s", n->items[1]->text, rhs->items[1]->text);
            if (n->count >= 4) {
                fprintf(out, " = ");
                emit_expr(out, n->items[3]);
            }
            fprintf(out, "\n");
        } else {
            fprintf(out, "let %s = ", n->items[1]->text);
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
                fprintf(out, "case %s: {\n", c->items[1]->text);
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
        emit_indent(out, ind); fprintf(out, "emit %s = ", n->items[1]->text); emit_expr(out, n->items[2]); fprintf(out, "\n");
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
    for (int i = 0; i < plist->count; i++) {
        if (i > 0) fprintf(out, ", ");
        const SxNode *pm = plist->items[i];
        if (pm->kind == SX_LIST && pm->count == 3) {
            /* (v table Vec) or (r reduce sum) */
            fprintf(out, "%s: %s %s", pm->items[0]->text, pm->items[1]->text, pm->items[2]->text);
        } else if (pm->kind == SX_LIST && pm->count == 2) {
            /* (k f32) */
            fprintf(out, "%s: %s", pm->items[0]->text, pm->items[1]->text);
        } else if (pm->kind == SX_ATOM) {
            fprintf(out, "%s", pm->text);
        }
    }
}

bool lat_lower_lats_source(const char *lats_src, const char *path,
                           char **out_lat_src, char **out_graph_src) {
    *out_lat_src = NULL;
    *out_graph_src = NULL;

    SxParser p;
    memset(&p, 0, sizeof(p));
    p.src = lats_src;
    p.line = 1;

    size_t lat_len = 0, grp_len = 0;
    FILE *flat = open_memstream(out_lat_src, &lat_len);
    FILE *fgrp = open_memstream(out_graph_src, &grp_len);
    if (!flat || !fgrp) {
        if (flat) fclose(flat);
        if (fgrp) fclose(fgrp);
        return false;
    }

    int graph_nodes = 0;
    for (;;) {
        SxNode *top = sx_parse_one(&p);
        if (!top) break;
        if (p.err) {
            fprintf(stderr, "%s: .lats parse error: %s\n", path, p.err_msg);
            sx_free(top);
            fclose(flat); fclose(fgrp);
            free(*out_lat_src); free(*out_graph_src);
            *out_lat_src = NULL; *out_graph_src = NULL;
            return false;
        }
        if (top->kind != SX_LIST || top->count == 0 || top->items[0]->kind != SX_ATOM) {
            sx_free(top);
            continue;
        }
        const char *hd = top->items[0]->text;

        if (is_graph_head(hd)) {
            /* Preserve exact S-expression slice for the Graph DB synthesizer */
            fwrite(lats_src + top->src_start, 1, top->src_end - top->src_start, fgrp);
            fputc('\n', fgrp);
            graph_nodes++;
        } else if (strcmp(hd, "import") == 0 && top->count == 2) {
            fprintf(flat, "import \"%s\"\n", top->items[1]->text);
        } else if (strcmp(hd, "const") == 0 && top->count == 3) {
            fprintf(flat, "const %s = ", top->items[1]->text);
            if (top->items[2]->kind == SX_LIST && top->items[2]->count == 2 &&
                sx_is_atom(top->items[2]->items[0], "-")) {
                fprintf(flat, "-%s\n", top->items[2]->items[1]->text);
            } else {
                fprintf(flat, "%s\n", top->items[2]->text);
            }
        } else if (strcmp(hd, "extern-global") == 0 && top->count == 2) {
            fprintf(flat, "extern global %s\n", top->items[1]->text);
        } else if (strcmp(hd, "enum") == 0 && top->count >= 2) {
            fprintf(flat, "enum %s {\n", top->items[1]->text);
            for (int i = 2; i < top->count; i++) {
                const SxNode *e = top->items[i];
                if (e->kind == SX_LIST && e->count == 2) {
                    fprintf(flat, "    %s = %s,\n", e->items[0]->text, e->items[1]->text);
                } else if (e->kind == SX_ATOM) {
                    fprintf(flat, "    %s,\n", e->text);
                }
            }
            fprintf(flat, "}\n");
        } else if ((strcmp(hd, "rodata_u8") == 0 || strcmp(hd, "rodata_u32") == 0 ||
                    strcmp(hd, "rodata_u64") == 0) && top->count >= 2) {
            fprintf(flat, "%s %s = [", hd, top->items[1]->text);
            for (int i = 2; i < top->count; i++) {
                if (i > 2) fprintf(flat, ", ");
                fprintf(flat, "%s", top->items[i]->text);
            }
            fprintf(flat, "]\n");
        } else if (strcmp(hd, "global") == 0 && top->count >= 3) {
            int align = 0;
            for (int i = 3; i < top->count; i++) {
                if (top->items[i]->kind == SX_LIST && top->items[i]->count == 2 &&
                    sx_is_atom(top->items[i]->items[0], "align")) {
                    align = atoi(top->items[i]->items[1]->text);
                }
            }
            if (align > 0) fprintf(flat, "@align(%d) ", align);
            if (top->items[2]->kind == SX_LIST && top->items[2]->count == 2 &&
                sx_is_atom(top->items[2]->items[0], "struct")) {
                fprintf(flat, "global %s: %s\n", top->items[1]->text, top->items[2]->items[1]->text);
            } else {
                fprintf(flat, "global %s[%s]\n", top->items[1]->text, top->items[2]->text);
            }
        } else if (strcmp(hd, "struct") == 0 && top->count >= 2) {
            fprintf(flat, "struct %s {\n", top->items[1]->text);
            for (int i = 2; i < top->count; i++) {
                const SxNode *f = top->items[i];
                if (f->kind == SX_LIST && f->count == 2) {
                    if (f->items[1]->kind == SX_LIST && f->items[1]->count >= 3 &&
                        sx_is_atom(f->items[1]->items[0], "array")) {
                        fprintf(flat, "    %s: [%s]%s\n", f->items[0]->text,
                                f->items[1]->items[1]->text, f->items[1]->items[2]->text);
                    } else {
                        fprintf(flat, "    %s: %s\n", f->items[0]->text, f->items[1]->text);
                    }
                }
            }
            fprintf(flat, "}\n");
        } else if (strcmp(hd, "extern") == 0 && top->count >= 3) {
            /* (extern name (p1 p2)) or (extern name ((p1 f32)) -> f32) */
            fprintf(flat, "extern fn %s(", top->items[1]->text);
            const SxNode *pl = top->items[2];
            if (pl->kind == SX_LIST) {
                for (int i = 0; i < pl->count; i++) {
                    if (i > 0) fprintf(flat, ", ");
                    if (pl->items[i]->kind == SX_LIST && pl->items[i]->count == 2)
                        fprintf(flat, "%s: %s", pl->items[i]->items[0]->text, pl->items[i]->items[1]->text);
                    else fprintf(flat, "%s", pl->items[i]->text);
                }
            }
            fprintf(flat, ")");
            if (top->count >= 5 && sx_is_atom(top->items[3], "->")) {
                fprintf(flat, " -> %s", top->items[4]->text);
            }
            fprintf(flat, "\n");
        } else if (strcmp(hd, "fn") == 0 && top->count >= 3) {
            int idx = 1;
            if (top->items[idx]->kind == SX_ATOM && top->items[idx]->text[0] == '@') {
                fprintf(flat, "%s ", top->items[idx]->text);
                idx++;
            }
            const char *fname = top->items[idx++]->text;
            const SxNode *pl = top->items[idx++];
            fprintf(flat, "fn %s(", fname);
            if (pl->kind == SX_LIST) {
                for (int i = 0; i < pl->count; i++) {
                    if (i > 0) fprintf(flat, ", ");
                    if (pl->items[i]->kind == SX_LIST && pl->items[i]->count == 2)
                        fprintf(flat, "%s: %s", pl->items[i]->items[0]->text, pl->items[i]->items[1]->text);
                    else fprintf(flat, "%s", pl->items[i]->text);
                }
            }
            fprintf(flat, ") {\n");
            for (int i = idx; i < top->count; i++) emit_stmt(flat, top->items[i], 1);
            fprintf(flat, "}\n");
        } else if (strcmp(hd, "table") == 0 && top->count >= 2) {
            fprintf(flat, "table %s {\n", top->items[1]->text);
            for (int i = 2; i < top->count; i++) {
                const SxNode *f = top->items[i];
                if (f->kind == SX_LIST && f->count == 2) {
                    fprintf(flat, "    %s: %s\n", f->items[0]->text, f->items[1]->text);
                }
            }
            fprintf(flat, "}\n");
        } else if (strcmp(hd, "kernel") == 0 && top->count >= 3) {
            fprintf(flat, "kernel %s(", top->items[1]->text);
            emit_kernel_params(flat, top->items[2]);
            fprintf(flat, ") {\n");
            for (int i = 3; i < top->count; i++) emit_stmt(flat, top->items[i], 1);
            fprintf(flat, "}\n");
        } else if (strcmp(hd, "pipeline") == 0 && top->count >= 3) {
            fprintf(flat, "pipeline %s(", top->items[1]->text);
            emit_kernel_params(flat, top->items[2]);
            fprintf(flat, ") {\n");
            for (int i = 3; i < top->count; i++) emit_stmt(flat, top->items[i], 1);
            fprintf(flat, "}\n");
        } else if (strcmp(hd, "plan") == 0 && top->count >= 3) {
            fprintf(flat, "plan %s for %s { ", top->items[1]->text, top->items[2]->text);
            for (int i = 3; i < top->count; i++) {
                const SxNode *o = top->items[i];
                if (o->kind != SX_LIST || o->count < 2) continue;
                if (sx_is_atom(o->items[0], "layout") && o->count == 3) {
                    fprintf(flat, "layout %s = %s  ", o->items[1]->text, o->items[2]->text);
                } else if (o->count == 2) {
                    fprintf(flat, "%s = %s  ", o->items[0]->text, o->items[1]->text);
                }
            }
            fprintf(flat, "}\n");
        }
        sx_free(top);
    }

    fclose(flat);
    fclose(fgrp);
    if (graph_nodes == 0) {
        free(*out_graph_src);
        *out_graph_src = NULL;
    }
    return true;
}
