#include "lattice.h"
#include "lattice_sys.h"
#include "file_io.h"

#include <ctype.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void lat_add_diag(LatModule *mod, int line, int col, const char *fmt, ...) {
    if (mod->diag_count >= LAT_MAX_DIAGS) return;
    LatDiag *d = &mod->diags[mod->diag_count++];
    d->line = line;
    d->col = col;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(d->message, sizeof(d->message), fmt, ap);
    va_end(ap);
}

typedef enum {
    TOK_EOF = 0,
    TOK_IDENT,
    TOK_NUMBER,
    TOK_LBRACE,
    TOK_RBRACE,
    TOK_LPAREN,
    TOK_RPAREN,
    TOK_LBRACK,
    TOK_RBRACK,
    TOK_COLON,
    TOK_COMMA,
    TOK_DOT,
    TOK_EQ,
    TOK_EQEQ,
    TOK_LT,
    TOK_LE,
    TOK_GT,
    TOK_GE,
    TOK_PLUS,
    TOK_MINUS,
    TOK_STAR,
    TOK_SLASH,
    TOK_AMPAMP,
    TOK_PIPEPIPE,
    TOK_AT,
} TokKind;

typedef struct {
    TokKind kind;
    char text[LAT_MAX_NAME];
    double num_val;
    int line;
    int col;
} Token;

typedef struct {
    const char *src;
    size_t pos;
    int line;
    int col;
    int depth;
    Token cur;
    LatModule *mod;
} Parser;

enum { LAT_MIN_STENCIL_OFFSET = -32768, LAT_MAX_STENCIL_OFFSET = 32767 };

static void copy_name(char dst[LAT_MAX_NAME], const char *src) {
    size_t len = strlen(src);
    if (len >= LAT_MAX_NAME) len = LAT_MAX_NAME - 1;
    memcpy(dst, src, len);
    dst[len] = '\0';
}

static void skip_ws_and_comments(Parser *p) {
    for (;;) {
        char c = p->src[p->pos];
        if (c == ' ' || c == '\t' || c == '\r') {
            p->pos++;
            p->col++;
        } else if (c == '\n') {
            p->pos++;
            p->line++;
            p->col = 1;
        } else if (c == '#' || (c == '/' && p->src[p->pos + 1] == '/')) {
            while (p->src[p->pos] && p->src[p->pos] != '\n') {
                p->pos++;
                p->col++;
            }
        } else {
            break;
        }
    }
}

static void next_token(Parser *p) {
    skip_ws_and_comments(p);
    Token *t = &p->cur;
    t->text[0] = '\0';
    t->num_val = 0.0;
    t->line = p->line;
    t->col = p->col;

    char c = p->src[p->pos];
    if (c == '\0') {
        t->kind = TOK_EOF;
        return;
    }

    if (isalpha((unsigned char)c) || c == '_') {
        size_t start = p->pos;
        while (isalnum((unsigned char)p->src[p->pos]) || p->src[p->pos] == '_') {
            p->pos++;
            p->col++;
        }
        size_t len = p->pos - start;
        /* Truncating silently would let two long names that share a prefix alias. The
         * diagnostic fails the parse; the truncated token only lets parsing continue
         * without a cascade of follow-on errors. */
        if (len >= LAT_MAX_NAME) {
            lat_add_diag(p->mod, t->line, t->col, "identifier '%.20s...' is too long (%zu chars, max %d)",
                         p->src + start, len, LAT_MAX_NAME - 1);
            len = LAT_MAX_NAME - 1;
        }
        memcpy(t->text, p->src + start, len);
        t->text[len] = '\0';
        t->kind = TOK_IDENT;
        return;
    }

    if (isdigit((unsigned char)c) || (c == '.' && isdigit((unsigned char)p->src[p->pos + 1]))) {
        const char *start = p->src + p->pos;
        char *end = NULL;
        t->num_val = strtod(start, &end);
        size_t len = (size_t)(end - start);
        size_t copy = len < LAT_MAX_NAME - 1 ? len : LAT_MAX_NAME - 1;
        memcpy(t->text, start, copy);
        t->text[copy] = '\0';
        p->pos += len;
        p->col += (int)len;
        t->kind = TOK_NUMBER;
        return;
    }

    p->pos++;
    p->col++;
    switch (c) {
        case '{': t->kind = TOK_LBRACE; strcpy(t->text, "{"); return;
        case '}': t->kind = TOK_RBRACE; strcpy(t->text, "}"); return;
        case '(': t->kind = TOK_LPAREN; strcpy(t->text, "("); return;
        case ')': t->kind = TOK_RPAREN; strcpy(t->text, ")"); return;
        case '[': t->kind = TOK_LBRACK; strcpy(t->text, "["); return;
        case ']': t->kind = TOK_RBRACK; strcpy(t->text, "]"); return;
        case ':': t->kind = TOK_COLON;  strcpy(t->text, ":"); return;
        case ',': t->kind = TOK_COMMA;  strcpy(t->text, ","); return;
        case '.': t->kind = TOK_DOT;    strcpy(t->text, "."); return;
        case '+': t->kind = TOK_PLUS;   strcpy(t->text, "+"); return;
        case '-': t->kind = TOK_MINUS;  strcpy(t->text, "-"); return;
        case '*': t->kind = TOK_STAR;   strcpy(t->text, "*"); return;
        case '/': t->kind = TOK_SLASH;  strcpy(t->text, "/"); return;
        case '@': t->kind = TOK_AT;     strcpy(t->text, "@"); return;
        case '=':
            if (p->src[p->pos] == '=') {
                p->pos++; p->col++;
                t->kind = TOK_EQEQ; strcpy(t->text, "==");
            } else {
                t->kind = TOK_EQ; strcpy(t->text, "=");
            }
            return;
        case '<':
            if (p->src[p->pos] == '=') {
                p->pos++; p->col++;
                t->kind = TOK_LE; strcpy(t->text, "<=");
            } else {
                t->kind = TOK_LT; strcpy(t->text, "<");
            }
            return;
        case '>':
            if (p->src[p->pos] == '=') {
                p->pos++; p->col++;
                t->kind = TOK_GE; strcpy(t->text, ">=");
            } else {
                t->kind = TOK_GT; strcpy(t->text, ">");
            }
            return;
        case '&':
            if (p->src[p->pos] == '&') {
                p->pos++; p->col++;
                t->kind = TOK_AMPAMP; strcpy(t->text, "&&");
                return;
            }
            break;
        case '|':
            if (p->src[p->pos] == '|') {
                p->pos++; p->col++;
                t->kind = TOK_PIPEPIPE; strcpy(t->text, "||");
                return;
            }
            break;
        default:
            break;
    }

    lat_add_diag(p->mod, t->line, t->col, "unexpected character '%c'", c);
    t->kind = TOK_EOF;
}

static bool accept_kw(Parser *p, const char *kw) {
    if (p->cur.kind == TOK_IDENT && strcmp(p->cur.text, kw) == 0) {
        next_token(p);
        return true;
    }
    return false;
}

static bool expect_tok(Parser *p, TokKind kind, const char *what) {
    if (p->cur.kind != kind) {
        lat_add_diag(p->mod, p->cur.line, p->cur.col,
                     "expected %s, got '%s'", what,
                     p->cur.kind == TOK_EOF ? "<eof>" : p->cur.text);
        return false;
    }
    next_token(p);
    return true;
}

static bool expect_ident(Parser *p, char out[LAT_MAX_NAME], const char *what) {
    if (p->cur.kind != TOK_IDENT) {
        lat_add_diag(p->mod, p->cur.line, p->cur.col,
                     "expected %s, got '%s'", what,
                     p->cur.kind == TOK_EOF ? "<eof>" : p->cur.text);
        return false;
    }
    copy_name(out, p->cur.text);
    next_token(p);
    return true;
}

typedef struct {
    char name[LAT_MAX_NAME];
    int32_t inst_idx;
} LocalBind;

typedef struct {
    LocalBind items[LAT_MAX_LOCALS];
    int count;
} LocalScope;

static int32_t lookup_local(const LocalScope *s, const char *name) {
    for (int i = s->count - 1; i >= 0; i--) {
        if (strcmp(s->items[i].name, name) == 0) return s->items[i].inst_idx;
    }
    return -1;
}

static int find_param(const LatKernel *k, const char *name) {
    for (int i = 0; i < k->param_count; i++) {
        if (strcmp(k->params[i].name, name) == 0) return i;
    }
    return -1;
}

static int find_field(const LatTable *t, const char *name) {
    for (int i = 0; i < t->field_count; i++) {
        if (strcmp(t->fields[i].name, name) == 0) return i;
    }
    return -1;
}

static int32_t emit_inst(Parser *p, LatKernel *k, LatOp op,
                         int32_t a0, int32_t a1, int32_t a2, float imm, int line) {
    if (k->inst_count >= LAT_MAX_INSTS) {
        lat_add_diag(p->mod, line, 1, "kernel '%s' exceeds max instruction limit (%d)",
                     k->name, LAT_MAX_INSTS);
        return -1;
    }
    int32_t idx = k->inst_count++;
    LatInst *in = &k->insts[idx];
    in->op = op;
    in->arg0 = a0;
    in->arg1 = a1;
    in->arg2 = a2;
    in->imm_f32 = imm;
    in->line = line;
    in->dead = false;
    in->hoisted = false;
    return idx;
}

/* Parses one signed integer stencil offset of `[dx, dy]`. Offsets are stored as int16_t, so
 * anything fractional or outside that range is rejected instead of silently truncated. */
static bool parse_stencil_offset(Parser *p, const char *axis, int16_t *out) {
    int line = p->cur.line;
    double sign = 1.0;
    if (p->cur.kind == TOK_MINUS) { sign = -1.0; next_token(p); }
    else if (p->cur.kind == TOK_PLUS) { next_token(p); }
    if (p->cur.kind != TOK_NUMBER) {
        lat_add_diag(p->mod, line, 1, "expected integer %s offset in 2D stencil [dx, dy]", axis);
        return false;
    }
    double v = sign * p->cur.num_val;
    if (v < LAT_MIN_STENCIL_OFFSET || v > LAT_MAX_STENCIL_OFFSET || v != (double)(int)v) {
        lat_add_diag(p->mod, line, 1, "stencil %s offset %g must be an integer in [%d, %d]",
                     axis, v, LAT_MIN_STENCIL_OFFSET, LAT_MAX_STENCIL_OFFSET);
        return false;
    }
    next_token(p);
    *out = (int16_t)v;
    return true;
}

static int32_t parse_expr(Parser *p, LatKernel *k, LocalScope *scope);
static int32_t parse_bool_pred(Parser *p, LatKernel *k, LocalScope *scope, const char *ctx);

static int32_t parse_primary(Parser *p, LatKernel *k, LocalScope *scope) {
    int line = p->cur.line;
    if (p->depth >= 256) {
        lat_add_diag(p->mod, line, 1, "expression nesting depth limit exceeded");
        return -1;
    }
    if (p->cur.kind == TOK_NUMBER) {
        float v = (float)p->cur.num_val;
        next_token(p);
        return emit_inst(p, k, LAT_OP_CONST_F32, 0, 0, 0, v, line);
    }

    if (p->cur.kind == TOK_LPAREN) {
        p->depth++;
        next_token(p);
        int32_t v = parse_expr(p, k, scope);
        p->depth--;
        if (!expect_tok(p, TOK_RPAREN, "')'")) return -1;
        return v;
    }

    if (p->cur.kind == TOK_IDENT) {
        char name[LAT_MAX_NAME];
        copy_name(name, p->cur.text);
        next_token(p);

        if (p->cur.kind == TOK_LPAREN) {
            p->depth++;
            next_token(p);
            if (strcmp(name, "sqrt") == 0 || strcmp(name, "abs") == 0 ||
                strcmp(name, "sin") == 0 || strcmp(name, "cos") == 0 ||
                strcmp(name, "floor") == 0 || strcmp(name, "fract") == 0 ||
                strcmp(name, "exp") == 0 || strcmp(name, "dFdx") == 0 ||
                strcmp(name, "dFdy") == 0) {
                int32_t a = parse_expr(p, k, scope);
                p->depth--;
                if (a < 0 || !expect_tok(p, TOK_RPAREN, "')'")) return -1;
                LatOp mop = LAT_OP_SQRT;
                if (strcmp(name, "abs") == 0) mop = LAT_OP_ABS;
                else if (strcmp(name, "sin") == 0) { mop = LAT_OP_SIN; k->has_spirv_math = true; }
                else if (strcmp(name, "cos") == 0) { mop = LAT_OP_COS; k->has_spirv_math = true; }
                else if (strcmp(name, "floor") == 0) { mop = LAT_OP_FLOOR; k->has_spirv_math = true; }
                else if (strcmp(name, "fract") == 0) { mop = LAT_OP_FRACT; k->has_spirv_math = true; }
                else if (strcmp(name, "exp") == 0) { mop = LAT_OP_EXP; k->has_spirv_math = true; }
                else if (strcmp(name, "dFdx") == 0) { mop = LAT_OP_DPDX; k->has_frag_deriv = true; }
                else if (strcmp(name, "dFdy") == 0) { mop = LAT_OP_DPDY; k->has_frag_deriv = true; }
                return emit_inst(p, k, mop, a, 0, 0, 0.0f, line);
            }
            if (strcmp(name, "min") == 0 || strcmp(name, "max") == 0 ||
                strcmp(name, "pow") == 0) {
                int32_t a = parse_expr(p, k, scope);
                if (a < 0 || !expect_tok(p, TOK_COMMA, "','")) { p->depth--; return -1; }
                int32_t b = parse_expr(p, k, scope);
                p->depth--;
                if (b < 0 || !expect_tok(p, TOK_RPAREN, "')'")) return -1;
                LatOp mop = LAT_OP_MIN;
                if (strcmp(name, "max") == 0) mop = LAT_OP_MAX;
                else if (strcmp(name, "pow") == 0) { mop = LAT_OP_POW; k->has_spirv_math = true; }
                return emit_inst(p, k, mop, a, b, 0, 0.0f, line);
            }
            if (strcmp(name, "clamp") == 0) {
                int32_t x = parse_expr(p, k, scope);
                if (x < 0 || !expect_tok(p, TOK_COMMA, "','")) { p->depth--; return -1; }
                int32_t lo = parse_expr(p, k, scope);
                if (lo < 0 || !expect_tok(p, TOK_COMMA, "','")) { p->depth--; return -1; }
                int32_t hi = parse_expr(p, k, scope);
                p->depth--;
                if (hi < 0 || !expect_tok(p, TOK_RPAREN, "')'")) return -1;
                int32_t t = emit_inst(p, k, LAT_OP_MAX, x, lo, 0, 0.0f, line);
                if (t < 0) return -1;
                return emit_inst(p, k, LAT_OP_MIN, t, hi, 0, 0.0f, line);
            }
            if (strcmp(name, "select") == 0) {
                bool had_paren = (p->cur.kind == TOK_LPAREN);
                if (had_paren) next_token(p);
                int32_t cond = parse_bool_pred(p, k, scope, "select");
                if (had_paren && !expect_tok(p, TOK_RPAREN, "')'")) { p->depth--; return -1; }
                if (cond < 0 || !expect_tok(p, TOK_COMMA, "','")) { p->depth--; return -1; }
                int32_t tv = parse_expr(p, k, scope);
                if (tv < 0 || !expect_tok(p, TOK_COMMA, "','")) { p->depth--; return -1; }
                int32_t fv = parse_expr(p, k, scope);
                p->depth--;
                if (fv < 0 || !expect_tok(p, TOK_RPAREN, "')'")) return -1;
                return emit_inst(p, k, LAT_OP_SELECT, cond, tv, fv, 0.0f, line);
            }
            if (strcmp(name, "fma") == 0) {
                int32_t a = parse_expr(p, k, scope);
                if (a < 0 || !expect_tok(p, TOK_COMMA, "','")) { p->depth--; return -1; }
                int32_t b = parse_expr(p, k, scope);
                if (b < 0 || !expect_tok(p, TOK_COMMA, "','")) { p->depth--; return -1; }
                int32_t c = parse_expr(p, k, scope);
                p->depth--;
                if (c < 0 || !expect_tok(p, TOK_RPAREN, "')'")) return -1;
                return emit_inst(p, k, LAT_OP_FMA, a, b, c, 0.0f, line);
            }
            if (strcmp(name, "sample_r") == 0 || strcmp(name, "sample_g") == 0 ||
                strcmp(name, "sample_b") == 0 || strcmp(name, "sample_a") == 0 ||
                strcmp(name, "sample") == 0) {
                char sname[LAT_MAX_NAME];
                if (!expect_ident(p, sname, "sampler2D parameter")) { p->depth--; return -1; }
                int pidx = find_param(k, sname);
                if (pidx < 0 || k->params[pidx].kind != LAT_PARAM_SAMPLER2D) {
                    p->depth--;
                    lat_add_diag(p->mod, line, 1, "'%s' is not a sampler2D parameter", sname);
                    return -1;
                }
                if (!expect_tok(p, TOK_COMMA, "','")) { p->depth--; return -1; }
                int32_t u = parse_expr(p, k, scope);
                if (u < 0 || !expect_tok(p, TOK_COMMA, "','")) { p->depth--; return -1; }
                int32_t v = parse_expr(p, k, scope);
                p->depth--;
                if (v < 0 || !expect_tok(p, TOK_RPAREN, "')'")) return -1;
                int ch = -1;
                if (strcmp(name, "sample_r") == 0) ch = 0;
                else if (strcmp(name, "sample_g") == 0) ch = 1;
                else if (strcmp(name, "sample_b") == 0) ch = 2;
                else if (strcmp(name, "sample_a") == 0) ch = 3;
                else {
                    if (!expect_tok(p, TOK_DOT, "'.r', '.g', '.b', or '.a' after sample(...)")) return -1;
                    char swiz[LAT_MAX_NAME];
                    if (!expect_ident(p, swiz, "channel name (r|g|b|a)")) return -1;
                    if (strcmp(swiz, "r") == 0 || strcmp(swiz, "x") == 0) ch = 0;
                    else if (strcmp(swiz, "g") == 0 || strcmp(swiz, "y") == 0) ch = 1;
                    else if (strcmp(swiz, "b") == 0 || strcmp(swiz, "z") == 0) ch = 2;
                    else if (strcmp(swiz, "a") == 0 || strcmp(swiz, "w") == 0) ch = 3;
                    else {
                        lat_add_diag(p->mod, line, 1, "unknown sample channel '.%s' (expected r, g, b, or a)", swiz);
                        return -1;
                    }
                }
                int32_t idx = emit_inst(p, k, LAT_OP_SAMPLE2D_CH, u, v, ch, 0.0f, line);
                if (idx >= 0) k->insts[idx].off_x = (int16_t)pidx;
                return idx;
            }
            if (strcmp(name, "sample_lod_r") == 0 || strcmp(name, "sample_lod_g") == 0 ||
                strcmp(name, "sample_lod_b") == 0 || strcmp(name, "sample_lod_a") == 0 ||
                strcmp(name, "sample_lod") == 0) {
                char sname[LAT_MAX_NAME];
                if (!expect_ident(p, sname, "sampler2D parameter")) { p->depth--; return -1; }
                int pidx = find_param(k, sname);
                if (pidx < 0 || k->params[pidx].kind != LAT_PARAM_SAMPLER2D) {
                    p->depth--;
                    lat_add_diag(p->mod, line, 1, "'%s' is not a sampler2D parameter", sname);
                    return -1;
                }
                if (!expect_tok(p, TOK_COMMA, "','")) { p->depth--; return -1; }
                int32_t u = parse_expr(p, k, scope);
                if (u < 0 || !expect_tok(p, TOK_COMMA, "','")) { p->depth--; return -1; }
                int32_t v = parse_expr(p, k, scope);
                if (v < 0 || !expect_tok(p, TOK_COMMA, "','")) { p->depth--; return -1; }
                int32_t lod = parse_expr(p, k, scope);
                p->depth--;
                if (lod < 0 || !expect_tok(p, TOK_RPAREN, "')'")) return -1;
                int ch = -1;
                if (strcmp(name, "sample_lod_r") == 0) ch = 0;
                else if (strcmp(name, "sample_lod_g") == 0) ch = 1;
                else if (strcmp(name, "sample_lod_b") == 0) ch = 2;
                else if (strcmp(name, "sample_lod_a") == 0) ch = 3;
                else {
                    if (!expect_tok(p, TOK_DOT, "'.r', '.g', '.b', or '.a' after sample_lod(...)")) return -1;
                    char swiz[LAT_MAX_NAME];
                    if (!expect_ident(p, swiz, "channel name (r|g|b|a)")) return -1;
                    if (strcmp(swiz, "r") == 0 || strcmp(swiz, "x") == 0) ch = 0;
                    else if (strcmp(swiz, "g") == 0 || strcmp(swiz, "y") == 0) ch = 1;
                    else if (strcmp(swiz, "b") == 0 || strcmp(swiz, "z") == 0) ch = 2;
                    else if (strcmp(swiz, "a") == 0 || strcmp(swiz, "w") == 0) ch = 3;
                    else {
                        lat_add_diag(p->mod, line, 1, "unknown sample_lod channel '.%s' (expected r, g, b, or a)", swiz);
                        return -1;
                    }
                }
                int32_t idx = emit_inst(p, k, LAT_OP_SAMPLE2D_LOD_CH, u, v, lod, 0.0f, line);
                if (idx >= 0) {
                    k->insts[idx].off_x = (int16_t)pidx;
                    k->insts[idx].off_y = (int16_t)ch;
                }
                return idx;
            }
            if (strcmp(name, "ssbo_load") == 0) {
                char bname[LAT_MAX_NAME];
                if (!expect_ident(p, bname, "ssbo parameter")) { p->depth--; return -1; }
                int pidx = find_param(k, bname);
                if (pidx < 0 || k->params[pidx].kind != LAT_PARAM_SSBO) {
                    p->depth--;
                    lat_add_diag(p->mod, line, 1, "'%s' is not an ssbo parameter", bname);
                    return -1;
                }
                if (!expect_tok(p, TOK_COMMA, "','")) { p->depth--; return -1; }
                int32_t idx_expr = parse_expr(p, k, scope);
                p->depth--;
                if (idx_expr < 0 || !expect_tok(p, TOK_RPAREN, "')'")) return -1;
                return emit_inst(p, k, LAT_OP_LOAD_SSBO, idx_expr, pidx, 0, 0.0f, line);
            }
            if (strcmp(name, "shared_load") == 0) {
                int32_t idx_expr = parse_expr(p, k, scope);
                p->depth--;
                if (idx_expr < 0 || !expect_tok(p, TOK_RPAREN, "')'")) return -1;
                return emit_inst(p, k, LAT_OP_SHARED_LOAD, idx_expr, 0, 0, 0.0f, line);
            }
            if (strcmp(name, "bit_and") == 0 || strcmp(name, "bit_or") == 0 ||
                strcmp(name, "bit_xor") == 0 || strcmp(name, "bit_shl") == 0 ||
                strcmp(name, "bit_shr") == 0) {
                int32_t a = parse_expr(p, k, scope);
                if (a < 0 || !expect_tok(p, TOK_COMMA, "','")) { p->depth--; return -1; }
                int32_t b = parse_expr(p, k, scope);
                p->depth--;
                if (b < 0 || !expect_tok(p, TOK_RPAREN, "')'")) return -1;
                LatOp bop = (strcmp(name, "bit_and") == 0) ? LAT_OP_BIT_AND :
                            (strcmp(name, "bit_or") == 0)  ? LAT_OP_BIT_OR  :
                            (strcmp(name, "bit_xor") == 0) ? LAT_OP_BIT_XOR :
                            (strcmp(name, "bit_shl") == 0) ? LAT_OP_BIT_SHL : LAT_OP_BIT_SHR;
                return emit_inst(p, k, bop, a, b, 0, 0.0f, line);
            }
            if (strcmp(name, "sample_cube") == 0 || strcmp(name, "sample_array") == 0) {
                bool is_cube = (name[7] == 'c');
                char sname[LAT_MAX_NAME];
                if (!expect_ident(p, sname, is_cube ? "samplerCube parameter" : "sampler2DArray parameter")) { p->depth--; return -1; }
                int pidx = find_param(k, sname);
                LatParamKind want = is_cube ? LAT_PARAM_SAMPLER_CUBE : LAT_PARAM_SAMPLER_2D_ARRAY;
                if (pidx < 0 || k->params[pidx].kind != want) {
                    p->depth--;
                    lat_add_diag(p->mod, line, 1, "'%s' is not a %s parameter", sname, is_cube ? "samplerCube" : "sampler2DArray");
                    return -1;
                }
                if (!expect_tok(p, TOK_COMMA, "','")) { p->depth--; return -1; }
                int32_t c0 = parse_expr(p, k, scope);
                if (c0 < 0 || !expect_tok(p, TOK_COMMA, "','")) { p->depth--; return -1; }
                int32_t c1 = parse_expr(p, k, scope);
                if (c1 < 0 || !expect_tok(p, TOK_COMMA, "','")) { p->depth--; return -1; }
                int32_t c2 = parse_expr(p, k, scope);
                p->depth--;
                if (c2 < 0 || !expect_tok(p, TOK_RPAREN, "')'")) return -1;
                int ch = 0;
                if (p->cur.kind == TOK_DOT) {
                    next_token(p);
                    char swz[LAT_MAX_NAME];
                    if (!expect_ident(p, swz, "channel (r|g|b|a)")) return -1;
                    if (strcmp(swz, "r") == 0 || strcmp(swz, "x") == 0) ch = 0;
                    else if (strcmp(swz, "g") == 0 || strcmp(swz, "y") == 0) ch = 1;
                    else if (strcmp(swz, "b") == 0 || strcmp(swz, "z") == 0) ch = 2;
                    else if (strcmp(swz, "a") == 0 || strcmp(swz, "w") == 0) ch = 3;
                    else { lat_add_diag(p->mod, line, 1, "unknown channel '.%s'", swz); return -1; }
                }
                int32_t idx = emit_inst(p, k, is_cube ? LAT_OP_SAMPLE_CUBE_CH : LAT_OP_SAMPLE_ARRAY_CH, c0, c1, c2, 0.0f, line);
                if (idx >= 0) { k->insts[idx].off_x = (int16_t)pidx; k->insts[idx].off_y = (int16_t)ch; }
                return idx;
            }
            if (strcmp(name, "image_load") == 0) {
                char iname[LAT_MAX_NAME];
                if (!expect_ident(p, iname, "image2D parameter")) { p->depth--; return -1; }
                int pidx = find_param(k, iname);
                if (pidx < 0 || k->params[pidx].kind != LAT_PARAM_IMAGE2D) {
                    p->depth--;
                    lat_add_diag(p->mod, line, 1, "'%s' is not an image2D parameter", iname);
                    return -1;
                }
                if (!expect_tok(p, TOK_COMMA, "','")) { p->depth--; return -1; }
                int32_t ix = parse_expr(p, k, scope);
                if (ix < 0 || !expect_tok(p, TOK_COMMA, "','")) { p->depth--; return -1; }
                int32_t iy = parse_expr(p, k, scope);
                p->depth--;
                if (iy < 0 || !expect_tok(p, TOK_RPAREN, "')'")) return -1;
                int ch = 0;
                if (p->cur.kind == TOK_DOT) {
                    next_token(p);
                    char swz[LAT_MAX_NAME];
                    if (!expect_ident(p, swz, "channel (r|g|b|a)")) return -1;
                    if (strcmp(swz, "r") == 0 || strcmp(swz, "x") == 0) ch = 0;
                    else if (strcmp(swz, "g") == 0 || strcmp(swz, "y") == 0) ch = 1;
                    else if (strcmp(swz, "b") == 0 || strcmp(swz, "z") == 0) ch = 2;
                    else if (strcmp(swz, "a") == 0 || strcmp(swz, "w") == 0) ch = 3;
                    else { lat_add_diag(p->mod, line, 1, "unknown channel '.%s'", swz); return -1; }
                }
                int32_t idx = emit_inst(p, k, LAT_OP_IMAGE_LOAD_CH, ix, iy, ch, 0.0f, line);
                if (idx >= 0) k->insts[idx].off_x = (int16_t)pidx;
                return idx;
            }
            if (strcmp(name, "sample_shadow") == 0) {
                char sname[LAT_MAX_NAME];
                if (!expect_ident(p, sname, "sampler2DShadow parameter")) { p->depth--; return -1; }
                int pidx = find_param(k, sname);
                if (pidx < 0 || k->params[pidx].kind != LAT_PARAM_SAMPLER2D_SHADOW) {
                    p->depth--;
                    lat_add_diag(p->mod, line, 1, "'%s' is not a sampler2DShadow parameter", sname);
                    return -1;
                }
                if (!expect_tok(p, TOK_COMMA, "','")) { p->depth--; return -1; }
                int32_t u = parse_expr(p, k, scope);
                if (u < 0 || !expect_tok(p, TOK_COMMA, "','")) { p->depth--; return -1; }
                int32_t v = parse_expr(p, k, scope);
                if (v < 0 || !expect_tok(p, TOK_COMMA, "','")) { p->depth--; return -1; }
                int32_t dref = parse_expr(p, k, scope);
                p->depth--;
                if (dref < 0 || !expect_tok(p, TOK_RPAREN, "')'")) return -1;
                int32_t idx = emit_inst(p, k, LAT_OP_SAMPLE2D_SHAD, u, v, dref, 0.0f, line);
                if (idx >= 0) k->insts[idx].off_x = (int16_t)pidx;
                return idx;
            }
            p->depth--;
            lat_add_diag(p->mod, line, 1, "unknown intrinsic '%s'", name);
            return -1;
        }

        if (p->cur.kind == TOK_DOT) {
            next_token(p);
            char field_name[LAT_MAX_NAME];
            if (!expect_ident(p, field_name, "field name")) return -1;
            int pidx = find_param(k, name);
            if (pidx < 0 || (k->params[pidx].kind != LAT_PARAM_TABLE &&
                             k->params[pidx].kind != LAT_PARAM_UBO &&
                             k->params[pidx].kind != LAT_PARAM_PUSH_CONST)) {
                lat_add_diag(p->mod, line, 1, "'%s' is not a table, ubo, or push_constant parameter", name);
                return -1;
            }
            const LatTable *tbl = &p->mod->tables[k->params[pidx].table_idx];
            int fidx = find_field(tbl, field_name);
            if (fidx < 0) {
                lat_add_diag(p->mod, line, 1, "table '%s' has no field '%s'", tbl->name, field_name);
                return -1;
            }
            if (k->params[pidx].kind == LAT_PARAM_UBO) {
                return emit_inst(p, k, LAT_OP_LOAD_UBO, pidx, fidx, 0, 0.0f, line);
            }
            if (k->params[pidx].kind == LAT_PARAM_PUSH_CONST) {
                return emit_inst(p, k, LAT_OP_LOAD_PUSH_CONST, pidx, fidx, 0, 0.0f, line);
            }
            k->reads_mask[pidx] |= (1u << fidx);
            int32_t ld = emit_inst(p, k, LAT_OP_LOAD_FIELD, pidx, fidx, 0, 0.0f, line);
            if (ld >= 0 && p->cur.kind == TOK_LBRACK) {
                next_token(p);
                int16_t dx, dy;
                if (!parse_stencil_offset(p, "dx", &dx)) return -1;
                if (!expect_tok(p, TOK_COMMA, "','")) return -1;
                if (!parse_stencil_offset(p, "dy", &dy)) return -1;
                if (!expect_tok(p, TOK_RBRACK, "']'")) return -1;
                k->insts[ld].off_x = dx;
                k->insts[ld].off_y = dy;
                k->is_2d = true;
            }
            return ld;
        }

        int32_t loc = lookup_local(scope, name);
        if (loc >= 0) return loc;

        int pidx = find_param(k, name);
        if (pidx >= 0 && k->params[pidx].kind == LAT_PARAM_SCALAR) {
            return emit_inst(p, k, LAT_OP_LOAD_SCALAR, k->params[pidx].scalar_slot, 0, 0, 0.0f, line);
        }

        lat_add_diag(p->mod, line, 1, "undefined identifier '%s'", name);
        return -1;
    }

    lat_add_diag(p->mod, line, p->cur.col, "expected expression, got '%s'", p->cur.text);
    return -1;
}

static int32_t parse_unary(Parser *p, LatKernel *k, LocalScope *scope) {
    if (p->cur.kind == TOK_MINUS) {
        int line = p->cur.line;
        if (++p->depth > 256) {
            lat_add_diag(p->mod, line, 1, "expression nesting depth limit exceeded");
            p->depth--;
            return -1;
        }
        next_token(p);
        int32_t v = parse_unary(p, k, scope);
        p->depth--;
        if (v < 0) return -1;
        return emit_inst(p, k, LAT_OP_NEG, v, 0, 0, 0.0f, line);
    }
    return parse_primary(p, k, scope);
}

static int32_t parse_mul(Parser *p, LatKernel *k, LocalScope *scope) {
    int32_t lhs = parse_unary(p, k, scope);
    if (lhs < 0) return -1;
    while (p->cur.kind == TOK_STAR || p->cur.kind == TOK_SLASH) {
        int line = p->cur.line;
        LatOp op = (p->cur.kind == TOK_STAR) ? LAT_OP_MUL : LAT_OP_DIV;
        next_token(p);
        int32_t rhs = parse_unary(p, k, scope);
        if (rhs < 0) return -1;
        lhs = emit_inst(p, k, op, lhs, rhs, 0, 0.0f, line);
        if (lhs < 0) return -1;
    }
    return lhs;
}

static int32_t parse_expr(Parser *p, LatKernel *k, LocalScope *scope) {
    int32_t lhs = parse_mul(p, k, scope);
    if (lhs < 0) return -1;
    while (p->cur.kind == TOK_PLUS || p->cur.kind == TOK_MINUS) {
        int line = p->cur.line;
        LatOp op = (p->cur.kind == TOK_PLUS) ? LAT_OP_ADD : LAT_OP_SUB;
        next_token(p);
        int32_t rhs = parse_mul(p, k, scope);
        if (rhs < 0) return -1;
        lhs = emit_inst(p, k, op, lhs, rhs, 0, 0.0f, line);
        if (lhs < 0) return -1;
    }
    return lhs;
}

static bool parse_table(Parser *p) {
    char tname[LAT_MAX_NAME];
    int tline = p->cur.line;
    if (!expect_ident(p, tname, "table name")) return false;
    LatTable *t = NULL;
    for (int i = 0; i < p->mod->table_count; i++) {
        if (p->mod->tables[i].line == 0 && strcmp(p->mod->tables[i].name, tname) == 0) {
            t = &p->mod->tables[i];
            break;
        }
    }
    if (!t) {
        if (p->mod->table_count >= LAT_MAX_TABLES) {
            lat_add_diag(p->mod, tline, 1, "too many tables");
            return false;
        }
        t = &p->mod->tables[p->mod->table_count++];
    }
    memset(t, 0, sizeof(*t));
    t->line = tline;
    snprintf(t->name, sizeof(t->name), "%s", tname);
    if (!expect_tok(p, TOK_LBRACE, "'{'")) return false;

    while (p->cur.kind != TOK_RBRACE && p->cur.kind != TOK_EOF) {
        if (t->field_count >= LAT_MAX_FIELDS) {
            lat_add_diag(p->mod, p->cur.line, 1, "table '%s' has too many fields", t->name);
            return false;
        }
        LatField *f = &t->fields[t->field_count++];
        if (!expect_ident(p, f->name, "field name")) return false;
        if (!expect_tok(p, TOK_COLON, "':'")) return false;
        char type_name[LAT_MAX_NAME];
        if (!expect_ident(p, type_name, "field type")) return false;
        if (strcmp(type_name, "f32") == 0) f->type = LAT_TYPE_F32;
        else if (strcmp(type_name, "u8") == 0) f->type = LAT_TYPE_U8;
        else if (strcmp(type_name, "u16") == 0) f->type = LAT_TYPE_U16;
        else if (strcmp(type_name, "i16") == 0) f->type = LAT_TYPE_I16;
        else if (strcmp(type_name, "i32") == 0) f->type = LAT_TYPE_I32;
        else {
            lat_add_diag(p->mod, p->cur.line, 1, "unsupported field type '%s' (supported: f32, u8, u16, i16, i32)", type_name);
            return false;
        }
        if (p->cur.kind == TOK_COMMA) next_token(p);
    }
    return expect_tok(p, TOK_RBRACE, "'}'");
}

static bool parse_require(Parser *p, LatKernel *k) {
    int line = p->cur.line;
    if (k->require_count >= LAT_MAX_REQUIRES) {
        lat_add_diag(p->mod, line, 1, "too many require contracts");
        return false;
    }
    LatRequire *r = &k->requires[k->require_count++];
    r->line = line;
    r->param_a = -1;
    r->param_b = -1;

    char kw[LAT_MAX_NAME];
    if (!expect_ident(p, kw, "contract predicate")) return false;

    if (strcmp(kw, "no_alias") == 0) {
        r->kind = LAT_REQ_NO_ALIAS;
        if (!expect_tok(p, TOK_LPAREN, "'('")) return false;
        char pname[LAT_MAX_NAME];
        if (!expect_ident(p, pname, "table param")) return false;
        r->param_a = find_param(k, pname);
        if (p->cur.kind == TOK_COMMA) {
            next_token(p);
            if (!expect_ident(p, pname, "second table param")) return false;
            r->param_b = find_param(k, pname);
        }
        return expect_tok(p, TOK_RPAREN, "')'");
    }

    if (strcmp(kw, "finite") == 0) {
        r->kind = LAT_REQ_FINITE;
        if (!expect_tok(p, TOK_LPAREN, "'('")) return false;
        char pname[LAT_MAX_NAME];
        if (!expect_ident(p, pname, "param")) return false;
        r->param_a = find_param(k, pname);
        return expect_tok(p, TOK_RPAREN, "')'");
    }

    if (strcmp(kw, "count") == 0) {
        if (!expect_tok(p, TOK_LPAREN, "'('")) return false;
        char pa[LAT_MAX_NAME];
        if (!expect_ident(p, pa, "table param")) return false;
        r->param_a = find_param(k, pa);
        if (!expect_tok(p, TOK_RPAREN, "')'")) return false;

        if (p->cur.kind == TOK_GE) {
            next_token(p);
            if (p->cur.kind != TOK_NUMBER || p->cur.num_val != 0.0) {
                lat_add_diag(p->mod, line, 1, "expected 0 after count(x) >=");
                return false;
            }
            next_token(p);
            r->kind = LAT_REQ_COUNT_GE_ZERO;
            return true;
        }
        if (p->cur.kind == TOK_EQEQ) {
            next_token(p);
            if (!accept_kw(p, "count")) {
                lat_add_diag(p->mod, line, 1, "expected count(...) after '=='");
                return false;
            }
            if (!expect_tok(p, TOK_LPAREN, "'('")) return false;
            char pb[LAT_MAX_NAME];
            if (!expect_ident(p, pb, "table param")) return false;
            r->param_b = find_param(k, pb);
            if (!expect_tok(p, TOK_RPAREN, "')'")) return false;
            r->kind = LAT_REQ_COUNT_EQ;
            return true;
        }
    }

    lat_add_diag(p->mod, line, 1, "unsupported require predicate '%s'", kw);
    return false;
}

/* Parses `name: table T | reduce sum|min|max | f32, ...` up to (not including) ')'.
 * Shared by kernels and pipelines so both validate parameters identically. */
static bool parse_optional_binding(Parser *p, LatParam *pm) {
    if (p->cur.kind != TOK_AT) return true;
    next_token(p);
    if (!accept_kw(p, "binding")) {
        lat_add_diag(p->mod, p->cur.line, p->cur.col, "expected 'binding' after '@'");
        return false;
    }
    if (!expect_tok(p, TOK_LPAREN, "'('")) return false;
    if (p->cur.kind != TOK_NUMBER || p->cur.num_val < 0 || p->cur.num_val > 65535 ||
        p->cur.num_val != (double)(int)p->cur.num_val) {
        lat_add_diag(p->mod, p->cur.line, p->cur.col, "expected non-negative integer descriptor set in @binding(set, binding)");
        return false;
    }
    pm->desc_set = (int)p->cur.num_val;
    next_token(p);
    if (!expect_tok(p, TOK_COMMA, "','")) return false;
    if (p->cur.kind != TOK_NUMBER || p->cur.num_val < 0 || p->cur.num_val > 65535 ||
        p->cur.num_val != (double)(int)p->cur.num_val) {
        lat_add_diag(p->mod, p->cur.line, p->cur.col, "expected non-negative integer binding in @binding(set, binding)");
        return false;
    }
    pm->binding = (int)p->cur.num_val;
    next_token(p);
    return expect_tok(p, TOK_RPAREN, "')'");
}

static bool parse_param_list(Parser *p, LatKernel *k, const char *owner_kind) {
    while (p->cur.kind != TOK_RPAREN && p->cur.kind != TOK_EOF) {
        if (k->param_count >= LAT_MAX_PARAMS) {
            lat_add_diag(p->mod, p->cur.line, 1, "too many %s params (max %d)", owner_kind, LAT_MAX_PARAMS);
            return false;
        }
        int line = p->cur.line;
        LatParam *pm = &k->params[k->param_count];
        memset(pm, 0, sizeof(*pm));
        pm->desc_set = 0;
        pm->binding = -1;
        if (!expect_ident(p, pm->name, "param name")) return false;
        if (find_param(k, pm->name) >= 0) {
            lat_add_diag(p->mod, line, 1, "duplicate parameter name '%s' in %s '%s'",
                         pm->name, owner_kind, k->name);
            return false;
        }
        k->param_count++;
        if (!expect_tok(p, TOK_COLON, "':'")) return false;
        if (accept_kw(p, "table")) {
            char tname[LAT_MAX_NAME];
            if (!expect_ident(p, tname, "table type name")) return false;
            int tidx = lat_find_table(p->mod, tname);
            if (tidx < 0) {
                lat_add_diag(p->mod, p->cur.line, 1, "unknown table '%s'", tname);
                return false;
            }
            /* The per-param reads/writes masks (and the CPU/GPU stream tables) hold one bit
             * per field, so reject wider tables here, before any field index is turned into a
             * mask bit. ubo / push_constant params have no masks and may use all fields. */
            if (p->mod->tables[tidx].field_count > LAT_MAX_TABLE_FIELDS) {
                lat_add_diag(p->mod, line, 1,
                             "table param '%s' has %d fields (max %d for a table param; use ubo or push_constant for larger structs)",
                             pm->name, p->mod->tables[tidx].field_count, LAT_MAX_TABLE_FIELDS);
                return false;
            }
            pm->kind = LAT_PARAM_TABLE;
            pm->table_idx = tidx;
            k->table_param_count++;
        } else if (accept_kw(p, "ubo")) {
            char tname[LAT_MAX_NAME];
            if (!expect_ident(p, tname, "ubo table type name")) return false;
            int tidx = lat_find_table(p->mod, tname);
            if (tidx < 0) {
                lat_add_diag(p->mod, p->cur.line, 1, "unknown table '%s' for ubo", tname);
                return false;
            }
            pm->kind = LAT_PARAM_UBO;
            pm->table_idx = tidx;
            k->ubo_param_count++;
            if (!parse_optional_binding(p, pm)) return false;
        } else if (accept_kw(p, "ssbo")) {
            char etype[LAT_MAX_NAME];
            if (!expect_ident(p, etype, "ssbo element type (f32)")) return false;
            if (strcmp(etype, "f32") != 0) {
                lat_add_diag(p->mod, p->cur.line, 1, "unsupported ssbo element type '%s' (expected f32)", etype);
                return false;
            }
            pm->kind = LAT_PARAM_SSBO;
            k->ssbo_param_count++;
            if (!parse_optional_binding(p, pm)) return false;
        } else if (accept_kw(p, "samplerCube")) {
            pm->kind = LAT_PARAM_SAMPLER_CUBE;
            k->sampler_param_count++;
            if (!parse_optional_binding(p, pm)) return false;
        } else if (accept_kw(p, "sampler2DArray")) {
            pm->kind = LAT_PARAM_SAMPLER_2D_ARRAY;
            k->sampler_param_count++;
            if (!parse_optional_binding(p, pm)) return false;
        } else if (accept_kw(p, "image2D")) {
            pm->kind = LAT_PARAM_IMAGE2D;
            k->sampler_param_count++;
            if (!parse_optional_binding(p, pm)) return false;
        } else if (accept_kw(p, "push_constant")) {
            char tname[LAT_MAX_NAME];
            if (!expect_ident(p, tname, "push_constant table type name")) return false;
            int tidx = lat_find_table(p->mod, tname);
            if (tidx < 0) {
                lat_add_diag(p->mod, p->cur.line, 1, "unknown table '%s' for push_constant", tname);
                return false;
            }
            pm->kind = LAT_PARAM_PUSH_CONST;
            pm->table_idx = tidx;
            k->push_const_param_count++;
        } else if (accept_kw(p, "reduce")) {
            char rop[LAT_MAX_NAME];
            if (!expect_ident(p, rop, "reduce op (sum|min|max)")) return false;
            if (k->reduce_param_count >= LAT_MAX_REDUCTIONS) {
                lat_add_diag(p->mod, p->cur.line, 1, "%s '%s' exceeds max reduction parameters (%d)",
                             owner_kind, k->name, LAT_MAX_REDUCTIONS);
                return false;
            }
            pm->kind = LAT_PARAM_REDUCE;
            pm->reduce_slot = k->reduce_param_count++;
            if (strcmp(rop, "sum") == 0) pm->reduce_op = LAT_RED_SUM;
            else if (strcmp(rop, "min") == 0) pm->reduce_op = LAT_RED_MIN;
            else if (strcmp(rop, "max") == 0) pm->reduce_op = LAT_RED_MAX;
            else {
                lat_add_diag(p->mod, p->cur.line, 1, "unknown reduce op '%s' (expected sum|min|max)", rop);
                return false;
            }
        } else {
            char tname[LAT_MAX_NAME];
            if (!expect_ident(p, tname, "param type")) return false;
            if (strcmp(tname, "sampler2D") == 0) {
                pm->kind = LAT_PARAM_SAMPLER2D;
                k->sampler_param_count++;
                if (!parse_optional_binding(p, pm)) return false;
            } else if (strcmp(tname, "sampler2DShadow") == 0) {
                pm->kind = LAT_PARAM_SAMPLER2D_SHADOW;
                k->sampler_param_count++;
                if (!parse_optional_binding(p, pm)) return false;
            } else if (strcmp(tname, "f32") == 0) {
                pm->kind = LAT_PARAM_SCALAR;
                pm->scalar_slot = k->scalar_param_count++;
            } else {
                lat_add_diag(p->mod, p->cur.line, 1, "unsupported param type '%s'", tname);
                return false;
            }
        }
        if (p->cur.kind == TOK_COMMA) next_token(p);
    }
    return true;
}

/* A kernel makes one pass over all elements, so reading a field at a neighbour offset while also
 * writing that field makes the result depend on traversal order, vector width and thread slicing
 * (the neighbour may or may not have been overwritten yet). Require a separate output field. */
static bool check_no_inplace_stencil(Parser *p, const LatKernel *k, const char *owner_kind) {
    for (int i = 0; i < k->inst_count; i++) {
        const LatInst *in = &k->insts[i];
        if (in->op != LAT_OP_LOAD_FIELD || (in->off_x == 0 && in->off_y == 0)) continue;
        if (!(k->writes_mask[in->arg0] & (1u << in->arg1))) continue;
        const LatParam *pm = &k->params[in->arg0];
        lat_add_diag(p->mod, in->line, 1,
                     "%s '%s' reads '%s.%s' at stencil offset [%d,%d] and also writes it in place; "
                     "write the result to a separate field",
                     owner_kind, k->name, pm->name, p->mod->tables[pm->table_idx].fields[in->arg1].name,
                     in->off_x, in->off_y);
        return false;
    }
    return true;
}

static int32_t parse_bool_pred(Parser *p, LatKernel *k, LocalScope *scope, const char *ctx) {
    int line = p->cur.line;
    int32_t lhs = parse_expr(p, k, scope);
    if (lhs < 0) return -1;
    LatCmpOp cmp;
    if (p->cur.kind == TOK_LT) cmp = LAT_CMP_LT;
    else if (p->cur.kind == TOK_LE) cmp = LAT_CMP_LE;
    else if (p->cur.kind == TOK_GT) cmp = LAT_CMP_GT;
    else if (p->cur.kind == TOK_GE) cmp = LAT_CMP_GE;
    else {
        lat_add_diag(p->mod, p->cur.line, p->cur.col,
                     "expected comparison operator (<, <=, >, >=) in %s clause", ctx);
        return -1;
    }
    next_token(p);
    int32_t rhs = parse_expr(p, k, scope);
    if (rhs < 0) return -1;
    int32_t acc = emit_inst(p, k, LAT_OP_CMP, lhs, rhs, (int32_t)cmp, 0.0f, line);
    if (acc < 0) return -1;

    while (p->cur.kind == TOK_AMPAMP || p->cur.kind == TOK_PIPEPIPE) {
        LatOp mop = (p->cur.kind == TOK_AMPAMP) ? LAT_OP_MASK_AND : LAT_OP_MASK_OR;
        next_token(p);
        int32_t l2 = parse_expr(p, k, scope);
        if (l2 < 0) return -1;
        LatCmpOp c2;
        if (p->cur.kind == TOK_LT) c2 = LAT_CMP_LT;
        else if (p->cur.kind == TOK_LE) c2 = LAT_CMP_LE;
        else if (p->cur.kind == TOK_GT) c2 = LAT_CMP_GT;
        else if (p->cur.kind == TOK_GE) c2 = LAT_CMP_GE;
        else {
            lat_add_diag(p->mod, p->cur.line, p->cur.col,
                         "expected comparison operator in compound %s", ctx);
            return -1;
        }
        next_token(p);
        int32_t r2 = parse_expr(p, k, scope);
        if (r2 < 0) return -1;
        int32_t t2 = emit_inst(p, k, LAT_OP_CMP, l2, r2, (int32_t)c2, 0.0f, line);
        if (t2 < 0) return -1;
        acc = emit_inst(p, k, mop, acc, t2, 0, 0.0f, line);
        if (acc < 0) return -1;
    }
    return acc;
}

static bool parse_kernel(Parser *p) {
    if (p->mod->kernel_count >= LAT_MAX_KERNELS) {
        lat_add_diag(p->mod, p->cur.line, 1, "too many kernels");
        return false;
    }
    LatKernel *k = &p->mod->kernels[p->mod->kernel_count++];
    memset(k, 0, sizeof(*k));
    k->line = p->cur.line;
    k->where_inst = -1;
    if (!expect_ident(p, k->name, "kernel name")) return false;
    if (!expect_tok(p, TOK_LPAREN, "'('")) return false;

    if (!parse_param_list(p, k, "kernel")) return false;
    if (!expect_tok(p, TOK_RPAREN, "')'")) return false;
    if (!expect_tok(p, TOK_LBRACE, "'{'")) return false;

    LocalScope scope;
    scope.count = 0;

    while (p->cur.kind != TOK_RBRACE && p->cur.kind != TOK_EOF) {
        if (accept_kw(p, "require")) {
            if (!parse_require(p, k)) return false;
        } else if (accept_kw(p, "where")) {
            int line = p->cur.line;
            if (k->where_inst >= 0) {
                lat_add_diag(p->mod, line, 1, "kernel '%s' already has a 'where' predicate", k->name);
                return false;
            }
            int32_t acc = parse_bool_pred(p, k, &scope, "where");
            if (acc < 0) return false;
            k->where_inst = acc;
        } else if (accept_kw(p, "discard")) {
            int line = p->cur.line;
            int32_t pred = parse_bool_pred(p, k, &scope, "discard");
            if (pred < 0) return false;
            if (emit_inst(p, k, LAT_OP_DISCARD, pred, 0, 0, 0.0f, line) < 0) return false;
            k->has_discard = true;
        } else if (accept_kw(p, "barrier")) {
            int line = p->cur.line;
            if (!expect_tok(p, TOK_LPAREN, "'('") || !expect_tok(p, TOK_RPAREN, "')'")) return false;
            if (emit_inst(p, k, LAT_OP_BARRIER, 0, 0, 0, 0.0f, line) < 0) return false;
        } else if (accept_kw(p, "shared_store")) {
            int line = p->cur.line;
            if (!expect_tok(p, TOK_LPAREN, "'('")) return false;
            int32_t idx_e = parse_expr(p, k, &scope);
            if (idx_e < 0 || !expect_tok(p, TOK_COMMA, "','")) return false;
            int32_t val_e = parse_expr(p, k, &scope);
            if (val_e < 0 || !expect_tok(p, TOK_RPAREN, "')'")) return false;
            if (emit_inst(p, k, LAT_OP_SHARED_STORE, idx_e, val_e, 0, 0.0f, line) < 0) return false;
        } else if (accept_kw(p, "ssbo_store")) {
            int line = p->cur.line;
            if (!expect_tok(p, TOK_LPAREN, "'('")) return false;
            char bname[LAT_MAX_NAME];
            if (!expect_ident(p, bname, "ssbo parameter")) return false;
            int pidx = find_param(k, bname);
            if (pidx < 0 || k->params[pidx].kind != LAT_PARAM_SSBO) {
                lat_add_diag(p->mod, line, 1, "'%s' is not an ssbo parameter", bname);
                return false;
            }
            if (!expect_tok(p, TOK_COMMA, "','")) return false;
            int32_t idx_e = parse_expr(p, k, &scope);
            if (idx_e < 0 || !expect_tok(p, TOK_COMMA, "','")) return false;
            int32_t val_e = parse_expr(p, k, &scope);
            if (val_e < 0 || !expect_tok(p, TOK_RPAREN, "')'")) return false;
            if (emit_inst(p, k, LAT_OP_STORE_SSBO, idx_e, val_e, pidx, 0.0f, line) < 0) return false;
        } else if (accept_kw(p, "image_store")) {
            int line = p->cur.line;
            if (!expect_tok(p, TOK_LPAREN, "'('")) return false;
            char iname[LAT_MAX_NAME];
            if (!expect_ident(p, iname, "image2D parameter")) return false;
            int pidx = find_param(k, iname);
            if (pidx < 0 || k->params[pidx].kind != LAT_PARAM_IMAGE2D) {
                lat_add_diag(p->mod, line, 1, "'%s' is not an image2D parameter", iname);
                return false;
            }
            if (!expect_tok(p, TOK_COMMA, "','")) return false;
            int32_t ix = parse_expr(p, k, &scope);
            if (ix < 0 || !expect_tok(p, TOK_COMMA, "','")) return false;
            int32_t iy = parse_expr(p, k, &scope);
            if (iy < 0 || !expect_tok(p, TOK_COMMA, "','")) return false;
            int32_t val = parse_expr(p, k, &scope);
            if (val < 0 || !expect_tok(p, TOK_RPAREN, "')'")) return false;
            int32_t st = emit_inst(p, k, LAT_OP_IMAGE_STORE, ix, iy, val, 0.0f, line);
            if (st < 0) return false;
            k->insts[st].off_x = (int16_t)pidx;
        } else if (accept_kw(p, "let")) {
            char vname[LAT_MAX_NAME];
            int line = p->cur.line;
            if (!expect_ident(p, vname, "local variable name")) return false;
            if (lookup_local(&scope, vname) >= 0) {
                lat_add_diag(p->mod, line, 1, "duplicate SSA binding '%s'", vname);
                return false;
            }
            if (!expect_tok(p, TOK_EQ, "'='")) return false;
            int32_t expr = parse_expr(p, k, &scope);
            if (expr < 0) return false;
            if (scope.count >= LAT_MAX_LOCALS) {
                lat_add_diag(p->mod, line, 1, "too many local bindings");
                return false;
            }
            copy_name(scope.items[scope.count].name, vname);
            scope.items[scope.count].inst_idx = expr;
            scope.count++;
        } else if (accept_kw(p, "emit")) {
            int line = p->cur.line;
            char rname[LAT_MAX_NAME];
            if (!expect_ident(p, rname, "reduction param name")) return false;
            if (!expect_tok(p, TOK_EQ, "'='")) return false;
            int pidx = find_param(k, rname);
            if (pidx < 0 || k->params[pidx].kind != LAT_PARAM_REDUCE) {
                lat_add_diag(p->mod, line, 1, "'%s' is not a reduce parameter", rname);
                return false;
            }
            int32_t rhs = parse_expr(p, k, &scope);
            if (rhs < 0) return false;
            int rslot = k->params[pidx].reduce_slot;
            if (k->emitted_reduce_mask & (1u << rslot)) {
                lat_add_diag(p->mod, line, 1, "reduction '%s' emitted more than once", rname);
                return false;
            }
            k->emitted_reduce_mask |= (1u << rslot);
            if (emit_inst(p, k, LAT_OP_EMIT_REDUCE, rslot, (int32_t)k->params[pidx].reduce_op,
                          rhs, 0.0f, line) < 0) return false;
        } else {
            int line = p->cur.line;
            char pname[LAT_MAX_NAME], fname[LAT_MAX_NAME];
            if (!expect_ident(p, pname, "table param")) return false;
            if (!expect_tok(p, TOK_DOT, "'.'")) return false;
            if (!expect_ident(p, fname, "field name")) return false;
            if (!expect_tok(p, TOK_EQ, "'='")) return false;

            int pidx = find_param(k, pname);
            if (pidx < 0 || k->params[pidx].kind != LAT_PARAM_TABLE) {
                if (pidx >= 0 && k->params[pidx].kind == LAT_PARAM_UBO) {
                    lat_add_diag(p->mod, line, 1, "'%s' is a read-only ubo parameter", pname);
                } else if (pidx >= 0 && k->params[pidx].kind == LAT_PARAM_PUSH_CONST) {
                    lat_add_diag(p->mod, line, 1, "'%s' is a read-only push_constant parameter", pname);
                } else {
                    lat_add_diag(p->mod, line, 1, "'%s' is not a table parameter", pname);
                }
                return false;
            }
            const LatTable *tbl = &p->mod->tables[k->params[pidx].table_idx];
            int fidx = find_field(tbl, fname);
            if (fidx < 0) {
                lat_add_diag(p->mod, line, 1, "table '%s' has no field '%s'", tbl->name, fname);
                return false;
            }
            int32_t rhs = parse_expr(p, k, &scope);
            if (rhs < 0) return false;
            if (k->writes_mask[pidx] & (1u << fidx)) {
                lat_add_diag(p->mod, line, 1,
                             "field '%s.%s' written more than once (violates pure dataflow)",
                             pname, fname);
                return false;
            }
            k->writes_mask[pidx] |= (1u << fidx);
            if (emit_inst(p, k, LAT_OP_STORE_FIELD, pidx, fidx, rhs, 0.0f, line) < 0) return false;
        }
    }
    if (!expect_tok(p, TOK_RBRACE, "'}'")) return false;
    return check_no_inplace_stencil(p, k, "kernel");
}

/* Plan numbers are lexed as doubles; check before casting so 2.9 is not silently
 * truncated to 2 and huge values like 1e10 never reach an out-of-range (UB) cast. */
static bool is_int_in_range(double v, int min, int max) {
    return v >= min && v <= max && v == (double)(int)v;
}

static bool parse_plan(Parser *p) {
    if (p->mod->plan_count >= LAT_MAX_PLANS) {
        lat_add_diag(p->mod, p->cur.line, 1, "too many plans");
        return false;
    }
    LatPlan *pl = &p->mod->plans[p->mod->plan_count++];
    memset(pl, 0, sizeof(*pl));
    pl->line = p->cur.line;
    pl->kernel_idx = -1;
    pl->vec_mode = LAT_VEC_SCALAR;
    pl->target = LAT_TARGET_CPU_X64;
    pl->workgroup_size = 64;
    pl->unroll = 1;
    pl->fma = false;
    pl->parallel = 1;

    if (!expect_ident(p, pl->name, "plan name")) return false;
    if (!accept_kw(p, "for")) {
        lat_add_diag(p->mod, p->cur.line, p->cur.col, "expected 'for' in plan header");
        return false;
    }
    if (!expect_ident(p, pl->kernel_name, "kernel name")) return false;
    if (!expect_tok(p, TOK_LBRACE, "'{'")) return false;

    while (p->cur.kind != TOK_RBRACE && p->cur.kind != TOK_EOF) {
        int line = p->cur.line;
        if (accept_kw(p, "layout")) {
            char pname[LAT_MAX_NAME], val[LAT_MAX_NAME];
            if (!expect_ident(p, pname, "table param name")) return false;
            if (!expect_tok(p, TOK_EQ, "'='")) return false;
            if (!expect_ident(p, val, "layout (aos|soa)")) return false;
            LatLayout lay;
            if (strcmp(val, "aos") == 0) lay = LAT_LAYOUT_AOS;
            else if (strcmp(val, "soa") == 0) lay = LAT_LAYOUT_SOA;
            else {
                lat_add_diag(p->mod, line, 1, "invalid layout '%s' (expected aos or soa)", val);
                return false;
            }
            if (pl->layout_spec_count >= LAT_MAX_PARAMS) {
                lat_add_diag(p->mod, line, 1, "plan '%s' has too many layout directives (max %d)",
                             pl->name, LAT_MAX_PARAMS);
                return false;
            }
            copy_name(pl->layout_param_names[pl->layout_spec_count], pname);
            pl->layout_param_vals[pl->layout_spec_count] = lay;
            pl->layout_spec_count++;
        } else if (accept_kw(p, "vectorize")) {
            char val[LAT_MAX_NAME];
            if (!expect_tok(p, TOK_EQ, "'='")) return false;
            if (!expect_ident(p, val, "vectorize mode (scalar|avx2|neon)")) return false;
            if (strcmp(val, "scalar") == 0) pl->vec_mode = LAT_VEC_SCALAR;
            else if (strcmp(val, "avx2") == 0 || strcmp(val, "neon") == 0) pl->vec_mode = LAT_VEC_AVX2;
            else {
                lat_add_diag(p->mod, line, 1, "invalid vectorize mode '%s' (expected scalar, avx2, or neon)", val);
                return false;
            }
        } else if (accept_kw(p, "unroll")) {
            if (!expect_tok(p, TOK_EQ, "'='")) return false;
            if (p->cur.kind != TOK_NUMBER) {
                lat_add_diag(p->mod, line, 1, "expected integer for unroll");
                return false;
            }
            double unroll = p->cur.num_val;
            next_token(p);
            if (unroll != 1 && unroll != 2 && unroll != 4) {
                lat_add_diag(p->mod, line, 1, "unroll must be 1, 2, or 4 (got %g)", unroll);
                return false;
            }
            pl->unroll = (int)unroll;
        } else if (accept_kw(p, "fma")) {
            char val[LAT_MAX_NAME];
            if (!expect_tok(p, TOK_EQ, "'='")) return false;
            if (!expect_ident(p, val, "fma (on|off)")) return false;
            if (strcmp(val, "on") == 0) pl->fma = true;
            else if (strcmp(val, "off") == 0) pl->fma = false;
            else {
                lat_add_diag(p->mod, line, 1, "invalid fma setting '%s' (expected on or off)", val);
                return false;
            }
        } else if (accept_kw(p, "fast_math")) {
            char val[LAT_MAX_NAME];
            if (!expect_tok(p, TOK_EQ, "'='")) return false;
            if (!expect_ident(p, val, "fast_math (on|off)")) return false;
            if (strcmp(val, "on") == 0) pl->fast_math = true;
            else if (strcmp(val, "off") == 0) pl->fast_math = false;
            else {
                lat_add_diag(p->mod, line, 1, "invalid fast_math setting '%s' (expected on or off)", val);
                return false;
            }
        } else if (accept_kw(p, "stream_store")) {
            char val[LAT_MAX_NAME];
            if (!expect_tok(p, TOK_EQ, "'='")) return false;
            if (!expect_ident(p, val, "stream_store (on|off)")) return false;
            if (strcmp(val, "on") == 0) pl->stream_store = true;
            else if (strcmp(val, "off") == 0) pl->stream_store = false;
            else {
                lat_add_diag(p->mod, line, 1, "invalid stream_store setting '%s' (expected on or off)", val);
                return false;
            }
        } else if (accept_kw(p, "target")) {
            char val[LAT_MAX_NAME];
            if (!expect_tok(p, TOK_EQ, "'='")) return false;
            if (!expect_ident(p, val, "target name")) return false;
            if (strcmp(val, "cpu") == 0 || strcmp(val, "x64") == 0) pl->target = LAT_TARGET_CPU_X64;
            else if (strcmp(val, "arm64") == 0 || strcmp(val, "aarch64") == 0 || strcmp(val, "neon") == 0) pl->target = LAT_TARGET_CPU_ARM64;
            else if (strcmp(val, "macos_arm64") == 0 || strcmp(val, "darwin_arm64") == 0) pl->target = LAT_TARGET_MACOS_ARM64;
            else if (strcmp(val, "macos_x64") == 0 || strcmp(val, "darwin_x64") == 0) pl->target = LAT_TARGET_MACOS_X64;
            else if (strcmp(val, "spirv_compute") == 0 || strcmp(val, "spirv") == 0) pl->target = LAT_TARGET_SPIRV_COMP;
            else if (strcmp(val, "ptx") == 0 || strcmp(val, "cuda") == 0) pl->target = LAT_TARGET_PTX;
            else if (strcmp(val, "spirv_vertex") == 0 || strcmp(val, "vertex") == 0) pl->target = LAT_TARGET_SPIRV_VERT;
            else if (strcmp(val, "spirv_fragment") == 0 || strcmp(val, "fragment") == 0) pl->target = LAT_TARGET_SPIRV_FRAG;
            else if (strcmp(val, "wgsl_compute") == 0 || strcmp(val, "wgsl") == 0) pl->target = LAT_TARGET_WGSL_COMP;
            else if (strcmp(val, "wgsl_vertex") == 0) pl->target = LAT_TARGET_WGSL_VERT;
            else if (strcmp(val, "wgsl_fragment") == 0) pl->target = LAT_TARGET_WGSL_FRAG;
            else if (strcmp(val, "glsl_compute") == 0 || strcmp(val, "glsl") == 0) pl->target = LAT_TARGET_GLSL_COMP;
            else if (strcmp(val, "glsl_vertex") == 0) pl->target = LAT_TARGET_GLSL_VERT;
            else if (strcmp(val, "glsl_fragment") == 0) pl->target = LAT_TARGET_GLSL_FRAG;
            else if (strcmp(val, "msl_compute") == 0 || strcmp(val, "msl") == 0 || strcmp(val, "metal") == 0) pl->target = LAT_TARGET_MSL_COMP;
            else if (strcmp(val, "msl_vertex") == 0) pl->target = LAT_TARGET_MSL_VERT;
            else if (strcmp(val, "msl_fragment") == 0) pl->target = LAT_TARGET_MSL_FRAG;
            else if (strcmp(val, "hlsl_compute") == 0 || strcmp(val, "hlsl") == 0) pl->target = LAT_TARGET_HLSL_COMP;
            else if (strcmp(val, "hlsl_vertex") == 0) pl->target = LAT_TARGET_HLSL_VERT;
            else if (strcmp(val, "hlsl_fragment") == 0) pl->target = LAT_TARGET_HLSL_FRAG;
            else {
                lat_add_diag(p->mod, line, 1, "invalid target '%s'", val);
                return false;
            }
        } else if (accept_kw(p, "transpose")) {
            char val[LAT_MAX_NAME];
            if (!expect_tok(p, TOK_EQ, "'='")) return false;
            if (!expect_ident(p, val, "transpose (on|off)")) return false;
            if (strcmp(val, "on") == 0) pl->transpose = true;
            else if (strcmp(val, "off") == 0) pl->transpose = false;
            else {
                lat_add_diag(p->mod, line, 1, "invalid transpose setting '%s' (expected on or off)", val);
                return false;
            }
        } else if (accept_kw(p, "workgroup") || accept_kw(p, "block") || accept_kw(p, "tile")) {
            if (!expect_tok(p, TOK_EQ, "'='")) return false;
            if (p->cur.kind != TOK_NUMBER) {
                lat_add_diag(p->mod, line, 1, "expected integer or 4x4/8x8 for block/workgroup");
                return false;
            }
            double size = p->cur.num_val;
            next_token(p);
            if (p->cur.kind == TOK_IDENT && (strcmp(p->cur.text, "x4") == 0 || strcmp(p->cur.text, "x8") == 0)) {
                int tile = (p->cur.text[1] == '4') ? 4 : 8;
                next_token(p);
                if (size != tile) {
                    lat_add_diag(p->mod, line, 1, "block tile must be 4x4 or 8x8");
                    return false;
                }
                pl->block_size = tile;
            } else {
                if (!is_int_in_range(size, 1, 1024)) {
                    lat_add_diag(p->mod, line, 1, "workgroup size must be an integer 1..1024 (got %g)", size);
                    return false;
                }
                pl->workgroup_size = (int)size;
            }
        } else if (accept_kw(p, "parallel")) {
            if (!expect_tok(p, TOK_EQ, "'='")) return false;
            if (p->cur.kind != TOK_NUMBER) {
                lat_add_diag(p->mod, line, 1, "expected thread count for parallel");
                return false;
            }
            double threads = p->cur.num_val;
            next_token(p);
            if (!is_int_in_range(threads, 1, 64)) {
                lat_add_diag(p->mod, line, 1, "parallel threads must be an integer 1..64 (got %g)", threads);
                return false;
            }
            pl->parallel = (int)threads;
        } else if (accept_kw(p, "swizzle")) {
            if (!expect_tok(p, TOK_EQ, "'='")) return false;
            char val[LAT_MAX_NAME];
            if (!expect_ident(p, val, "swizzle mode (xor|none)")) return false;
            if (strcmp(val, "xor") == 0) pl->swizzle_xor = true;
            else if (strcmp(val, "none") == 0) pl->swizzle_xor = false;
            else {
                lat_add_diag(p->mod, line, 1, "invalid swizzle setting '%s' (expected xor or none)", val);
                return false;
            }
        } else {
            lat_add_diag(p->mod, line, p->cur.col, "unknown physical directive '%s'", p->cur.text);
            return false;
        }
    }
    return expect_tok(p, TOK_RBRACE, "'}'");
}

/* Store-to-load forwarding state while fusing pipeline stages, per (table param, field) */
typedef struct {
    int32_t value[LAT_MAX_PARAMS][LAT_MAX_FIELDS];       /* SSA value a later load sees, or -1 */
    int32_t store[LAT_MAX_PARAMS][LAT_MAX_FIELDS];       /* last published store inst, or -1 */
    bool needs_narrowing[LAT_MAX_PARAMS][LAT_MAX_FIELDS]; /* value is a raw f32 stored to a non-f32 field */
} ForwardState;

typedef struct {
    int table_param;
    int field;
    int32_t value_inst;
    int32_t store_inst;
} PendingStore;

/* Makes a finished stage's stores visible to the stages after it. */
static void publish_stage_stores(const Parser *p, const LatKernel *k, ForwardState *fw,
                                 const PendingStore *pending, int count) {
    for (int s = 0; s < count; s++) {
        const PendingStore *ps = &pending[s];
        LatScalarType ftype = p->mod->tables[k->params[ps->table_param].table_idx].fields[ps->field].type;
        fw->value[ps->table_param][ps->field] = ps->value_inst;
        fw->store[ps->table_param][ps->field] = ps->store_inst;
        fw->needs_narrowing[ps->table_param][ps->field] = (ftype != LAT_TYPE_F32);
    }
}

/* The value a load of (tp, f) sees after earlier stages stored it. A store to a non-f32 field
 * rounds and saturates the value in memory, so the forwarded value must too. The ROUND_SAT is
 * emitted on first use only, so narrow outputs that are never re-read cost nothing. */
static int32_t forwarded_value(Parser *p, LatKernel *k, ForwardState *fw, int tp, int f, int line) {
    if (fw->needs_narrowing[tp][f]) {
        LatScalarType ftype = p->mod->tables[k->params[tp].table_idx].fields[f].type;
        int32_t narrowed = emit_inst(p, k, LAT_OP_ROUND_SAT, fw->value[tp][f], (int32_t)ftype, 0, 0.0f, line);
        if (narrowed < 0) return -1;
        fw->value[tp][f] = narrowed;
        fw->needs_narrowing[tp][f] = false;
    }
    return fw->value[tp][f];
}

/*
 * Copies one stage instruction that is not a field load/store, scalar load or reduction into the
 * fused kernel. Each operand is translated by what it is: SSA operands through `imap` (stage inst
 * -> fused inst), parameter indices through `arg_map` (stage param -> pipeline param), and
 * immediates (compare op, field index, field type, sample channel) unchanged. Every op is listed
 * so a new one fails loudly here instead of being remapped as if its operands were instructions.
 */
static int32_t fuse_value_inst(Parser *p, LatKernel *k, const LatInst *in, const int32_t *imap,
                               const int *arg_map, int line) {
    int32_t fused = -1;
    switch (in->op) {
        case LAT_OP_CONST_F32:
            return emit_inst(p, k, LAT_OP_CONST_F32, 0, 0, 0, in->imm_f32, line);
        case LAT_OP_LOAD_UBO:
        case LAT_OP_LOAD_PUSH_CONST:
            return emit_inst(p, k, in->op, arg_map[in->arg0], in->arg1, 0, 0.0f, line);
        case LAT_OP_NEG: case LAT_OP_ABS: case LAT_OP_SQRT:
        case LAT_OP_SIN: case LAT_OP_COS: case LAT_OP_FLOOR: case LAT_OP_FRACT: case LAT_OP_EXP:
        case LAT_OP_DPDX: case LAT_OP_DPDY:
        case LAT_OP_DISCARD:
            return emit_inst(p, k, in->op, imap[in->arg0], 0, 0, 0.0f, line);
        case LAT_OP_LOAD_SSBO:
            return emit_inst(p, k, in->op, imap[in->arg0], arg_map[in->arg1], 0, 0.0f, line);
        case LAT_OP_STORE_SSBO:
            return emit_inst(p, k, in->op, imap[in->arg0], imap[in->arg1], arg_map[in->arg2], 0.0f, line);
        case LAT_OP_SHARED_LOAD:
            return emit_inst(p, k, in->op, imap[in->arg0], 0, 0, 0.0f, line);
        case LAT_OP_SHARED_STORE:
            return emit_inst(p, k, in->op, imap[in->arg0], imap[in->arg1], 0, 0.0f, line);
        case LAT_OP_BARRIER:
            return emit_inst(p, k, in->op, 0, 0, 0, 0.0f, line);
        case LAT_OP_ADD: case LAT_OP_SUB: case LAT_OP_MUL: case LAT_OP_DIV:
        case LAT_OP_MIN: case LAT_OP_MAX: case LAT_OP_POW:
        case LAT_OP_BIT_AND: case LAT_OP_BIT_OR: case LAT_OP_BIT_XOR:
        case LAT_OP_BIT_SHL: case LAT_OP_BIT_SHR:
        case LAT_OP_MASK_AND: case LAT_OP_MASK_OR:
            return emit_inst(p, k, in->op, imap[in->arg0], imap[in->arg1], 0, 0.0f, line);
        case LAT_OP_FMA:
        case LAT_OP_SELECT:
            return emit_inst(p, k, in->op, imap[in->arg0], imap[in->arg1], imap[in->arg2], 0.0f, line);
        case LAT_OP_CMP: /* arg2 is the compare op */
            return emit_inst(p, k, in->op, imap[in->arg0], imap[in->arg1], in->arg2, 0.0f, line);
        case LAT_OP_ROUND_SAT:
            /* Only present when the stage is itself a pipeline; arg1 is a field type, not a value */
            return emit_inst(p, k, in->op, imap[in->arg0], in->arg1, 0, 0.0f, line);
        case LAT_OP_SAMPLE2D_CH: /* arg2 = channel, off_x = sampler param */
        case LAT_OP_IMAGE_LOAD_CH:
            fused = emit_inst(p, k, in->op, imap[in->arg0], imap[in->arg1], in->arg2, 0.0f, line);
            if (fused >= 0) k->insts[fused].off_x = (int16_t)arg_map[in->off_x];
            return fused;
        case LAT_OP_SAMPLE2D_SHAD: /* arg2 = dref value, off_x = sampler param */
        case LAT_OP_IMAGE_STORE:
            fused = emit_inst(p, k, in->op, imap[in->arg0], imap[in->arg1], imap[in->arg2], 0.0f, line);
            if (fused >= 0) k->insts[fused].off_x = (int16_t)arg_map[in->off_x];
            return fused;
        case LAT_OP_SAMPLE2D_LOD_CH: /* arg2 = lod value, off_x = sampler param, off_y = channel */
        case LAT_OP_SAMPLE_CUBE_CH:
        case LAT_OP_SAMPLE_ARRAY_CH:
            fused = emit_inst(p, k, in->op, imap[in->arg0], imap[in->arg1], imap[in->arg2], 0.0f, line);
            if (fused >= 0) {
                k->insts[fused].off_x = (int16_t)arg_map[in->off_x];
                k->insts[fused].off_y = in->off_y;
            }
            return fused;
        case LAT_OP_LOAD_FIELD: case LAT_OP_STORE_FIELD:
        case LAT_OP_LOAD_SCALAR: case LAT_OP_EMIT_REDUCE:
            break; /* fused by the caller, which tracks store-to-load forwarding */
    }
    lat_add_diag(p->mod, line, 1, "internal error: pipeline fusion cannot copy op '%s'", lat_op_name(in->op));
    return -1;
}

/*
 * Multi-Stage Kernel Fusion: `pipeline name(params...) { stage1(...) stage2(...) }`
 * Fuses all stage kernels into ONE single LatKernel with automatic Store-to-Load
 * forwarding (intermediates stay in YMM/GPU registers; dead intermediate stores vanish!).
 */
static bool parse_pipeline(Parser *p) {
    if (p->mod->kernel_count >= LAT_MAX_KERNELS) {
        lat_add_diag(p->mod, p->cur.line, 1, "too many kernels/pipelines");
        return false;
    }
    LatKernel *k = &p->mod->kernels[p->mod->kernel_count++];
    memset(k, 0, sizeof(*k));
    k->line = p->cur.line;
    k->where_inst = -1;
    if (!expect_ident(p, k->name, "pipeline name")) return false;
    if (!expect_tok(p, TOK_LPAREN, "'('")) return false;

    if (!parse_param_list(p, k, "pipeline")) return false;
    if (!expect_tok(p, TOK_RPAREN, "')'")) return false;
    if (!expect_tok(p, TOK_LBRACE, "'{'")) return false;

    ForwardState fw;
    memset(&fw, 0, sizeof(fw));
    memset(fw.value, 0xFF, sizeof(fw.value)); /* -1: not yet loaded or stored */
    memset(fw.store, 0xFF, sizeof(fw.store));

    while (p->cur.kind != TOK_RBRACE && p->cur.kind != TOK_EOF) {
        int line = p->cur.line;
        char sname[LAT_MAX_NAME];
        if (!expect_ident(p, sname, "stage kernel name")) return false;
        int sk_idx = lat_find_kernel(p->mod, sname);
        if (sk_idx < 0 || sk_idx == p->mod->kernel_count - 1) {
            lat_add_diag(p->mod, line, 1, "unknown stage kernel '%s' in pipeline '%s'", sname, k->name);
            return false;
        }
        const LatKernel *sk = &p->mod->kernels[sk_idx];
        /* One fused mask would wrongly gate the other stages' unconditional stores */
        if ((sk->where_inst >= 0 || k->where_inst >= 0) && k->stage_count > 0) {
            lat_add_diag(p->mod, line, 1,
                         "pipeline '%s': fusing multiple stages with 'where' predicates is not supported",
                         k->name);
            return false;
        }
        if (!expect_tok(p, TOK_LPAREN, "'('")) return false;
        int arg_map[LAT_MAX_PARAMS] = {0};
        int nargs = 0;
        while (p->cur.kind != TOK_RPAREN && p->cur.kind != TOK_EOF) {
            char aname[LAT_MAX_NAME];
            if (!expect_ident(p, aname, "stage arg")) return false;
            int pidx = find_param(k, aname);
            if (pidx < 0) {
                lat_add_diag(p->mod, line, 1, "unknown pipeline param '%s'", aname);
                return false;
            }
            /* Count every arg, even past the map's capacity, so surplus args fail the arity check
             * below (a stage never has more than LAT_MAX_PARAMS params) instead of being dropped */
            if (nargs < LAT_MAX_PARAMS) arg_map[nargs] = pidx;
            nargs++;
            if (p->cur.kind == TOK_COMMA) next_token(p);
        }
        if (!expect_tok(p, TOK_RPAREN, "')'")) return false;
        if (nargs != sk->param_count) {
            lat_add_diag(p->mod, line, 1, "stage '%s' expects %d args, got %d", sname, sk->param_count, nargs);
            return false;
        }
        for (int a = 0; a < nargs; a++) {
            const LatParam *actual = &k->params[arg_map[a]];
            const LatParam *formal = &sk->params[a];
            if (actual->kind != formal->kind) {
                lat_add_diag(p->mod, line, 1, "stage '%s' arg %d ('%s') kind mismatch",
                             sname, a + 1, actual->name);
                return false;
            }
            bool has_table_type = actual->kind == LAT_PARAM_TABLE || actual->kind == LAT_PARAM_UBO ||
                                  actual->kind == LAT_PARAM_PUSH_CONST;
            if (has_table_type && actual->table_idx != formal->table_idx) {
                lat_add_diag(p->mod, line, 1, "stage '%s' arg %d ('%s') table type mismatch",
                             sname, a + 1, actual->name);
                return false;
            }
            if (actual->kind == LAT_PARAM_REDUCE && actual->reduce_op != formal->reduce_op) {
                lat_add_diag(p->mod, line, 1, "stage '%s' arg %d ('%s') reduce op mismatch",
                             sname, a + 1, actual->name);
                return false;
            }
        }

        /* Validate stage no_alias contracts and forbid aliasing two written table formals */
        for (int r = 0; r < sk->require_count; r++) {
            const LatRequire *req = &sk->requires[r];
            if (req->kind != LAT_REQ_NO_ALIAS || req->param_a < 0) continue;
            if (req->param_b >= 0) {
                if (arg_map[req->param_a] == arg_map[req->param_b]) {
                    lat_add_diag(p->mod, line, 1,
                                 "pipeline '%s': stage '%s' aliases '%s' across no_alias formals '%s' and '%s'",
                                 k->name, sname, k->params[arg_map[req->param_a]].name,
                                 sk->params[req->param_a].name, sk->params[req->param_b].name);
                    return false;
                }
            } else {
                for (int o = 0; o < sk->param_count; o++) {
                    if (o == req->param_a || sk->params[o].kind != LAT_PARAM_TABLE) continue;
                    if (arg_map[o] == arg_map[req->param_a]) {
                        lat_add_diag(p->mod, line, 1,
                                     "pipeline '%s': stage '%s' aliases '%s' with no_alias formal '%s'",
                                     k->name, sname, k->params[arg_map[req->param_a]].name,
                                     sk->params[req->param_a].name);
                        return false;
                    }
                }
            }
        }
        for (int a = 0; a < sk->param_count; a++) {
            if (sk->params[a].kind != LAT_PARAM_TABLE || sk->writes_mask[a] == 0) continue;
            for (int b = a + 1; b < sk->param_count; b++) {
                if (sk->params[b].kind != LAT_PARAM_TABLE || sk->writes_mask[b] == 0) continue;
                if (arg_map[a] == arg_map[b]) {
                    lat_add_diag(p->mod, line, 1,
                                 "pipeline '%s': stage '%s' passes '%s' to two written table formals ('%s' and '%s')",
                                 k->name, sname, k->params[arg_map[a]].name,
                                 sk->params[a].name, sk->params[b].name);
                    return false;
                }
            }
        }

        if (k->stage_count >= LAT_MAX_STAGES) {
            lat_add_diag(p->mod, line, 1, "pipeline '%s' has too many stages (max %d)", k->name, LAT_MAX_STAGES);
            return false;
        }
        LatPipelineStage *stage = &k->stages[k->stage_count++];
        stage->kernel_idx = sk_idx;
        memcpy(stage->arg_map, arg_map, sizeof(arg_map));

        /* Inline & fuse stage instructions with store-to-load forwarding. Loads inside a stage must
         * see the values from before the stage (as in a standalone kernel, where sema sinks stores
         * below loads), so this stage's stores are only published to later stages after its last
         * instruction. */
        PendingStore pending[LAT_MAX_INSTS];
        int pending_count = 0;
        int32_t imap[LAT_MAX_INSTS];
        for (int i = 0; i < sk->inst_count; i++) {
            const LatInst *in = &sk->insts[i];
            if (in->op == LAT_OP_LOAD_FIELD) {
                int tp = arg_map[in->arg0];
                int f = in->arg1;
                if ((in->off_x != 0 || in->off_y != 0) && fw.store[tp][f] >= 0) {
                    lat_add_diag(p->mod, line, 1,
                                 "pipeline '%s': cannot fuse stage '%s' reading field at stencil offset [%d,%d] after earlier stage writes it",
                                 k->name, sname, in->off_x, in->off_y);
                    return false;
                }
                if (in->off_x == 0 && in->off_y == 0 && fw.value[tp][f] >= 0) {
                    /* Store-to-load forwarding (or CSE of an earlier load): reuse the register value */
                    imap[i] = forwarded_value(p, k, &fw, tp, f, line);
                    if (imap[i] < 0) return false;
                    continue;
                }
                k->reads_mask[tp] |= (1u << f);
                imap[i] = emit_inst(p, k, LAT_OP_LOAD_FIELD, tp, f, 0, 0.0f, line);
                if (imap[i] >= 0) {
                    k->insts[imap[i]].off_x = in->off_x;
                    k->insts[imap[i]].off_y = in->off_y;
                    if (in->off_x != 0 || in->off_y != 0) k->is_2d = true;
                    if (in->off_x == 0 && in->off_y == 0) fw.value[tp][f] = imap[i];
                }
            } else if (in->op == LAT_OP_STORE_FIELD) {
                /* A nested pipeline stage's overwritten store stays dead (nothing references it) */
                if (in->dead) { imap[i] = -1; continue; }
                int tp = arg_map[in->arg0];
                int f = in->arg1;
                int32_t v = imap[in->arg2];
                if (fw.store[tp][f] >= 0) {
                    /* An earlier stage's store to the same field is overwritten -> dead */
                    k->insts[fw.store[tp][f]].dead = true;
                }
                k->writes_mask[tp] |= (1u << f);
                int32_t sid = emit_inst(p, k, LAT_OP_STORE_FIELD, tp, f, v, 0.0f, line);
                imap[i] = sid;
                pending[pending_count++] = (PendingStore){ tp, f, v, sid };
            } else if (in->op == LAT_OP_LOAD_SCALAR) {
                int sp_idx = -1;
                for (int pp = 0; pp < sk->param_count; pp++) {
                    if (sk->params[pp].kind == LAT_PARAM_SCALAR && sk->params[pp].scalar_slot == in->arg0) {
                        sp_idx = arg_map[pp]; break;
                    }
                }
                int slot = (sp_idx >= 0) ? k->params[sp_idx].scalar_slot : in->arg0;
                imap[i] = emit_inst(p, k, LAT_OP_LOAD_SCALAR, slot, 0, 0, 0.0f, line);
            } else if (in->op == LAT_OP_EMIT_REDUCE) {
                int rp_idx = -1;
                for (int pp = 0; pp < sk->param_count; pp++) {
                    if (sk->params[pp].kind == LAT_PARAM_REDUCE && sk->params[pp].reduce_slot == in->arg0) {
                        rp_idx = arg_map[pp]; break;
                    }
                }
                int rslot = (rp_idx >= 0) ? k->params[rp_idx].reduce_slot : in->arg0;
                if (k->emitted_reduce_mask & (1u << rslot)) {
                    lat_add_diag(p->mod, line, 1, "pipeline '%s': reduction '%s' emitted more than once",
                                 k->name, rp_idx >= 0 ? k->params[rp_idx].name : "?");
                    return false;
                }
                k->emitted_reduce_mask |= (1u << rslot);
                imap[i] = emit_inst(p, k, LAT_OP_EMIT_REDUCE, rslot, in->arg1, imap[in->arg2], 0.0f, line);
            } else {
                imap[i] = fuse_value_inst(p, k, in, imap, arg_map, line);
            }
            if (imap[i] < 0) return false;
        }
        publish_stage_stores(p, k, &fw, pending, pending_count);
        /* The target checks in sema read these, so the fused kernel must inherit them */
        k->has_discard = k->has_discard || sk->has_discard;
        k->has_spirv_math = k->has_spirv_math || sk->has_spirv_math;
        if (sk->where_inst >= 0) {
            int32_t w = imap[sk->where_inst];
            if (k->where_inst < 0) k->where_inst = w;
            else k->where_inst = emit_inst(p, k, LAT_OP_MASK_AND, k->where_inst, w, 0, 0.0f, line);
        }
    }
    if (!expect_tok(p, TOK_RBRACE, "'}'")) return false;
    return check_no_inplace_stencil(p, k, "pipeline");
}

static bool grad_accum(Parser *p, LatKernel *gk, int32_t *slot, int32_t contrib, int line) {
    if (contrib < 0) return false;
    if (*slot < 0) {
        *slot = contrib;
        return true;
    }
    int32_t sum = emit_inst(p, gk, LAT_OP_ADD, *slot, contrib, 0, 0.0f, line);
    if (sum < 0) return false;
    *slot = sum;
    return true;
}

/* Clone an SSA subgraph inside `gk` with every LOAD_FIELD shifted by (sx, sy).
 * Turns forward stencil gather in[x+dx, y+dy] into race-free reverse-mode adjoint
 * gather at (-dx, -dy) for arbitrary linear and nonlinear 2D stencils! */
static int32_t grad_clone_shifted(Parser *p, LatKernel *gk, int32_t idx,
                                  int16_t sx, int16_t sy, int32_t *memo, int line) {
    if (sx == 0 && sy == 0) return idx;
    if (idx < 0 || idx >= gk->inst_count) return idx;
    if (memo[idx] >= 0) return memo[idx];
    LatInst in = gk->insts[idx]; /* copy by value since emit_inst grows gk->insts */
    int32_t a0 = in.arg0, a1 = in.arg1, a2 = in.arg2;
    switch (in.op) {
        case LAT_OP_LOAD_FIELD: {
            int32_t ni = emit_inst(p, gk, LAT_OP_LOAD_FIELD, a0, a1, a2, 0.0f, line);
            if (ni < 0) return -1;
            gk->insts[ni].off_x = (int16_t)(in.off_x + sx);
            gk->insts[ni].off_y = (int16_t)(in.off_y + sy);
            gk->insts[ni].in_bounds_test = in.in_bounds_test;
            memo[idx] = ni;
            return ni;
        }
        case LAT_OP_CONST_F32: case LAT_OP_LOAD_SCALAR:
        case LAT_OP_LOAD_UBO:  case LAT_OP_LOAD_PUSH_CONST:
            memo[idx] = idx;
            return idx;
        case LAT_OP_NEG: case LAT_OP_ABS: case LAT_OP_SQRT:
        case LAT_OP_SIN: case LAT_OP_COS: case LAT_OP_FLOOR: case LAT_OP_FRACT: case LAT_OP_EXP:
            a0 = grad_clone_shifted(p, gk, a0, sx, sy, memo, line);
            if (a0 < 0) return -1;
            break;
        case LAT_OP_FMA: case LAT_OP_SELECT:
            a0 = grad_clone_shifted(p, gk, a0, sx, sy, memo, line);
            a1 = grad_clone_shifted(p, gk, a1, sx, sy, memo, line);
            a2 = grad_clone_shifted(p, gk, a2, sx, sy, memo, line);
            if (a0 < 0 || a1 < 0 || a2 < 0) return -1;
            break;
        default:
            a0 = grad_clone_shifted(p, gk, a0, sx, sy, memo, line);
            a1 = grad_clone_shifted(p, gk, a1, sx, sy, memo, line);
            if (a0 < 0 || a1 < 0) return -1;
            break;
    }
    int32_t ni = emit_inst(p, gk, in.op, a0, a1, a2, in.imm_f32, line);
    if (ni < 0) return -1;
    memo[idx] = ni;
    return ni;
}

static int32_t grad_shifted_value(Parser *p, LatKernel *gk, int32_t value, int16_t sx, int16_t sy, int line) {
    int32_t memo[LAT_MAX_INSTS];
    for (int m = 0; m < LAT_MAX_INSTS; m++) memo[m] = -1;
    return grad_clone_shifted(p, gk, value, sx, sy, memo, line);
}

/* 1.0 when the cell at (sx, sy) from the current one is inside the grid, else 0.0. The field
 * named by (param, field) is only there to make it a well-formed load; no memory is read. */
static int32_t grad_in_bounds(Parser *p, LatKernel *gk, int param, int field, int16_t sx, int16_t sy, int line) {
    if (sx == 0 && sy == 0) return emit_inst(p, gk, LAT_OP_CONST_F32, 0, 0, 0, 1.0f, line);
    int32_t t = emit_inst(p, gk, LAT_OP_LOAD_FIELD, param, field, 0, 0.0f, line);
    if (t < 0) return -1;
    gk->insts[t].off_x = sx;
    gk->insts[t].off_y = sy;
    gk->insts[t].in_bounds_test = true;
    return t;
}

/* Along one axis, a forward load at offset d from output cell q reads input cell clamp(q + d).
 * Seen from input cell c, the outputs reading it are q = c + s for the shifts s from -d to 0:
 * s = -d is the ordinary one (q + d = c) and counts when q is in the grid; every other s counts
 * only when q is in the grid and c is the edge cell the out-of-grid q + d was clamped to (c is the
 * first cell for d < 0, the last for d > 0). Returns that 1.0/0.0 weight for shift s. */
static int32_t grad_axis_weight(Parser *p, LatKernel *gk, int param, int field, int d, int s,
                                bool x_axis, int line) {
    int16_t sx = (int16_t)(x_axis ? s : 0), sy = (int16_t)(x_axis ? 0 : s);
    int32_t q_inside = grad_in_bounds(p, gk, param, field, sx, sy, line);
    if (s == -d || q_inside < 0) return q_inside;
    /* c is the first (last) cell exactly when its neighbour before (after) it is outside */
    int16_t step = (int16_t)(d < 0 ? -1 : 1);
    int32_t past_edge = grad_in_bounds(p, gk, param, field, x_axis ? step : 0, x_axis ? 0 : step, line);
    int32_t one = emit_inst(p, gk, LAT_OP_CONST_F32, 0, 0, 0, 1.0f, line);
    int32_t at_edge = emit_inst(p, gk, LAT_OP_SUB, one, past_edge, 0, 0.0f, line);
    return emit_inst(p, gk, LAT_OP_MUL, q_inside, at_edge, 0, 0.0f, line);
}

/*
 * Adjoint contribution, at input cell c, of a forward load in[clamp(q + (dx, dy))] whose
 * cotangent (as a function of the output cell q) is `g`: the sum of g(q) over every output cell
 * q in the grid that read c. Inside the grid that is just g(c - d); near the edges q = c - d may
 * not exist and several q may have been clamped onto c, so each candidate shift is weighted by
 * the 0/1 test above. Weights select rather than multiply, so a non-finite g evaluated at a
 * cell outside the grid cannot leak in as 0 * inf.
 */
static int32_t grad_adjoint_of_offset_load(Parser *p, LatKernel *gk, int param, int field,
                                           int dx, int dy, int32_t g, int line) {
    int32_t total = -1;
    int sx_lo = dx < 0 ? 0 : -dx, sx_hi = dx < 0 ? -dx : 0;
    int sy_lo = dy < 0 ? 0 : -dy, sy_hi = dy < 0 ? -dy : 0;
    for (int sy = sy_lo; sy <= sy_hi; sy++) {
        int32_t wy = grad_axis_weight(p, gk, param, field, dy, sy, false, line);
        if (wy < 0) return -1;
        for (int sx = sx_lo; sx <= sx_hi; sx++) {
            int32_t wx = grad_axis_weight(p, gk, param, field, dx, sx, true, line);
            int32_t gq = grad_shifted_value(p, gk, g, (int16_t)sx, (int16_t)sy, line);
            if (wx < 0 || gq < 0) return -1;
            int32_t w = emit_inst(p, gk, LAT_OP_MUL, wx, wy, 0, 0.0f, line);
            int32_t half = emit_inst(p, gk, LAT_OP_CONST_F32, 0, 0, 0, 0.5f, line);
            int32_t counts = emit_inst(p, gk, LAT_OP_CMP, w, half, (int32_t)LAT_CMP_GT, 0.0f, line);
            int32_t zero = emit_inst(p, gk, LAT_OP_CONST_F32, 0, 0, 0, 0.0f, line);
            int32_t term = emit_inst(p, gk, LAT_OP_SELECT, counts, gq, zero, 0.0f, line);
            if (!grad_accum(p, gk, &total, term, line)) return -1;
        }
    }
    return total;
}

/* d min(a, b) / da is 1 where a is the one picked (ties go to a), so the cotangent g goes to
 * exactly one operand: a when a <= b for min, a >= b for max. */
static bool grad_min_max(Parser *p, LatKernel *gk, const LatInst *in, const int32_t *fmap,
                         int32_t *adj, int32_t g, int line) {
    LatCmpOp picks_a = (in->op == LAT_OP_MIN) ? LAT_CMP_LE : LAT_CMP_GE;
    int32_t a_wins = emit_inst(p, gk, LAT_OP_CMP, fmap[in->arg0], fmap[in->arg1], (int32_t)picks_a, 0.0f, line);
    int32_t zero = emit_inst(p, gk, LAT_OP_CONST_F32, 0, 0, 0, 0.0f, line);
    int32_t da = emit_inst(p, gk, LAT_OP_SELECT, a_wins, g, zero, 0.0f, line);
    int32_t db = emit_inst(p, gk, LAT_OP_SELECT, a_wins, zero, g, 0.0f, line);
    return grad_accum(p, gk, &adj[in->arg0], da, line) && grad_accum(p, gk, &adj[in->arg1], db, line);
}

/* Whether forward value `idx` depends on any table field (as opposed to constants/scalars). */
static bool grad_depends_on_field(const LatKernel *fwd, int32_t idx, int depth) {
    if (idx < 0 || idx >= fwd->inst_count || depth > LAT_MAX_INSTS) return false;
    const LatInst *in = &fwd->insts[idx];
    switch (in->op) {
        case LAT_OP_LOAD_FIELD: return true;
        case LAT_OP_CONST_F32: case LAT_OP_LOAD_SCALAR: case LAT_OP_LOAD_UBO: case LAT_OP_LOAD_PUSH_CONST:
            return false;
        case LAT_OP_NEG: case LAT_OP_ABS: case LAT_OP_SQRT: case LAT_OP_SIN: case LAT_OP_COS:
        case LAT_OP_FLOOR: case LAT_OP_FRACT: case LAT_OP_EXP:
            return grad_depends_on_field(fwd, in->arg0, depth + 1);
        case LAT_OP_FMA: case LAT_OP_SELECT:
            return grad_depends_on_field(fwd, in->arg0, depth + 1) || grad_depends_on_field(fwd, in->arg1, depth + 1) ||
                   grad_depends_on_field(fwd, in->arg2, depth + 1);
        default:
            return grad_depends_on_field(fwd, in->arg0, depth + 1) || grad_depends_on_field(fwd, in->arg1, depth + 1);
    }
}

static bool parse_grad(Parser *p) {
    int line = p->cur.line;
    if (p->mod->kernel_count >= LAT_MAX_KERNELS) {
        lat_add_diag(p->mod, line, 1, "too many kernels");
        return false;
    }
    char gname[LAT_MAX_NAME], fname[LAT_MAX_NAME];
    if (!expect_ident(p, gname, "grad kernel name")) return false;
    if (!accept_kw(p, "for")) {
        lat_add_diag(p->mod, p->cur.line, p->cur.col, "expected 'for' in grad declaration");
        return false;
    }
    if (!expect_ident(p, fname, "forward kernel name")) return false;
    if (p->cur.kind == TOK_LBRACE) {
        next_token(p);
        if (!expect_tok(p, TOK_RBRACE, "'}'")) return false;
    }

    int fidx = lat_find_kernel(p->mod, fname);
    if (fidx < 0) {
        lat_add_diag(p->mod, line, 1, "grad '%s': unknown forward kernel '%s'", gname, fname);
        return false;
    }
    const LatKernel *fwd = &p->mod->kernels[fidx];
    for (int i = 0; i < fwd->param_count; i++) {
        if (fwd->params[i].kind == LAT_PARAM_REDUCE && fwd->params[i].reduce_op != LAT_RED_SUM) {
            lat_add_diag(p->mod, line, 1, "grad '%s': only 'reduce sum' is differentiable", gname);
            return false;
        }
    }

    LatKernel *gk = &p->mod->kernels[p->mod->kernel_count++];
    memset(gk, 0, sizeof(*gk));
    copy_name(gk->name, gname);
    gk->line = line;
    gk->is_2d = fwd->is_2d;
    gk->where_inst = -1;

    int pmap[LAT_MAX_PARAMS];
    int d_param[LAT_MAX_PARAMS];
    for (int i = 0; i < LAT_MAX_PARAMS; i++) { pmap[i] = -1; d_param[i] = -1; }

    /* Copy non-reduce forward params */
    for (int i = 0; i < fwd->param_count; i++) {
        if (fwd->params[i].kind == LAT_PARAM_REDUCE) continue;
        pmap[i] = gk->param_count;
        gk->params[gk->param_count++] = fwd->params[i];
    }
    gk->table_param_count = fwd->table_param_count;
    gk->scalar_param_count = fwd->scalar_param_count;
    gk->ubo_param_count = fwd->ubo_param_count;
    gk->sampler_param_count = fwd->sampler_param_count;
    gk->push_const_param_count = fwd->push_const_param_count;
    gk->ssbo_param_count = fwd->ssbo_param_count;

    /* Append adjoint table params d_<param> for every table param of fwd */
    for (int i = 0; i < fwd->param_count; i++) {
        if (fwd->params[i].kind != LAT_PARAM_TABLE) continue;
        if (gk->param_count >= LAT_MAX_PARAMS) {
            lat_add_diag(p->mod, line, 1, "grad '%s': too many parameters", gname);
            return false;
        }
        int dp = gk->param_count++;
        gk->table_param_count++;
        d_param[i] = dp;
        gk->params[dp] = fwd->params[i];
        snprintf(gk->params[dp].name, sizeof(gk->params[dp].name), "d_%.*s",
                 (int)(sizeof(gk->params[dp].name) - 3), fwd->params[i].name);
    }

    /* Clone forward value SSA instructions */
    int32_t fmap[LAT_MAX_INSTS];
    int32_t adj[LAT_MAX_INSTS];
    for (int i = 0; i < fwd->inst_count; i++) { fmap[i] = -1; adj[i] = -1; }

    for (int i = 0; i < fwd->inst_count; i++) {
        const LatInst *in = &fwd->insts[i];
        if (in->op == LAT_OP_STORE_FIELD || in->op == LAT_OP_EMIT_REDUCE || in->op == LAT_OP_DISCARD) {
            continue;
        }
        int32_t a0 = in->arg0, a1 = in->arg1, a2 = in->arg2;
        switch (in->op) {
            case LAT_OP_LOAD_FIELD:
                a0 = pmap[a0];
                gk->reads_mask[a0] |= (1u << a1);
                break;
            case LAT_OP_LOAD_UBO:  case LAT_OP_LOAD_PUSH_CONST:
                a0 = pmap[a0];
                break;
            case LAT_OP_CONST_F32: case LAT_OP_LOAD_SCALAR:
                break;
            case LAT_OP_NEG: case LAT_OP_ABS: case LAT_OP_SQRT:
            case LAT_OP_SIN: case LAT_OP_COS: case LAT_OP_FLOOR: case LAT_OP_FRACT: case LAT_OP_EXP:
                a0 = fmap[a0];
                break;
            case LAT_OP_ADD: case LAT_OP_SUB: case LAT_OP_MUL: case LAT_OP_DIV:
            case LAT_OP_MIN: case LAT_OP_MAX: case LAT_OP_POW:
            case LAT_OP_CMP: case LAT_OP_MASK_AND: case LAT_OP_MASK_OR:
                a0 = fmap[a0]; a1 = fmap[a1];
                break;
            case LAT_OP_FMA: case LAT_OP_SELECT:
                a0 = fmap[a0]; a1 = fmap[a1]; a2 = fmap[a2];
                break;
            default:
                lat_add_diag(p->mod, line, 1, "grad '%s': unsupported op '%s' in forward kernel '%s'",
                             gname, lat_op_name(in->op), fname);
                return false;
        }
        int32_t ni = emit_inst(p, gk, in->op, a0, a1, a2, in->imm_f32, line);
        if (ni < 0) return false;
        if (in->op == LAT_OP_LOAD_FIELD) {
            gk->insts[ni].off_x = in->off_x;
            gk->insts[ni].off_y = in->off_y;
        }
        fmap[i] = ni;
    }

    /* Seed upstream cotangents from every forward STORE_FIELD and EMIT_REDUCE (sum) */
    for (int i = 0; i < fwd->inst_count; i++) {
        const LatInst *in = &fwd->insts[i];
        if (in->op == LAT_OP_STORE_FIELD) {
            int dp = d_param[in->arg0];
            if (dp < 0) continue;
            gk->reads_mask[dp] |= (1u << in->arg1);
            int32_t dout = emit_inst(p, gk, LAT_OP_LOAD_FIELD, dp, in->arg1, 0, 0.0f, line);
            if (!grad_accum(p, gk, &adj[in->arg2], dout, line)) return false;
        } else if (in->op == LAT_OP_EMIT_REDUCE) {
            int32_t one = emit_inst(p, gk, LAT_OP_CONST_F32, 0, 0, 0, 1.0f, line);
            if (!grad_accum(p, gk, &adj[in->arg2], one, line)) return false;
        }
    }

    int32_t field_adj[LAT_MAX_PARAMS][LAT_MAX_FIELDS];
    for (int pi = 0; pi < LAT_MAX_PARAMS; pi++) {
        for (int fi = 0; fi < LAT_MAX_FIELDS; fi++) field_adj[pi][fi] = -1;
    }

    /* Reverse-mode chain rule pass */
    for (int i = fwd->inst_count - 1; i >= 0; i--) {
        int32_t g = adj[i];
        if (g < 0) continue;
        const LatInst *in = &fwd->insts[i];
        switch (in->op) {
            case LAT_OP_LOAD_FIELD: {
                int32_t contrib = g;
                if (in->off_x != 0 || in->off_y != 0) {
                    contrib = grad_adjoint_of_offset_load(p, gk, pmap[in->arg0], in->arg1,
                                                          in->off_x, in->off_y, g, line);
                    if (contrib < 0) return false;
                }
                if (!grad_accum(p, gk, &field_adj[in->arg0][in->arg1], contrib, line)) return false;
                break;
            }
            case LAT_OP_ADD:
                if (!grad_accum(p, gk, &adj[in->arg0], g, line)) return false;
                if (!grad_accum(p, gk, &adj[in->arg1], g, line)) return false;
                break;
            case LAT_OP_SUB: {
                int32_t ng = emit_inst(p, gk, LAT_OP_NEG, g, 0, 0, 0.0f, line);
                if (!grad_accum(p, gk, &adj[in->arg0], g, line)) return false;
                if (!grad_accum(p, gk, &adj[in->arg1], ng, line)) return false;
                break;
            }
            case LAT_OP_MUL: {
                int32_t da = emit_inst(p, gk, LAT_OP_MUL, g, fmap[in->arg1], 0, 0.0f, line);
                int32_t db = emit_inst(p, gk, LAT_OP_MUL, g, fmap[in->arg0], 0, 0.0f, line);
                if (!grad_accum(p, gk, &adj[in->arg0], da, line)) return false;
                if (!grad_accum(p, gk, &adj[in->arg1], db, line)) return false;
                break;
            }
            case LAT_OP_FMA: {
                int32_t da = emit_inst(p, gk, LAT_OP_MUL, g, fmap[in->arg1], 0, 0.0f, line);
                int32_t db = emit_inst(p, gk, LAT_OP_MUL, g, fmap[in->arg0], 0, 0.0f, line);
                if (!grad_accum(p, gk, &adj[in->arg0], da, line)) return false;
                if (!grad_accum(p, gk, &adj[in->arg1], db, line)) return false;
                if (!grad_accum(p, gk, &adj[in->arg2], g, line)) return false;
                break;
            }
            case LAT_OP_DIV: {
                /* d(a/b) = g/b * da - (g * a / (b*b)) * db */
                int32_t da = emit_inst(p, gk, LAT_OP_DIV, g, fmap[in->arg1], 0, 0.0f, line);
                int32_t bb = emit_inst(p, gk, LAT_OP_MUL, fmap[in->arg1], fmap[in->arg1], 0, 0.0f, line);
                int32_t ga = emit_inst(p, gk, LAT_OP_MUL, g, fmap[in->arg0], 0, 0.0f, line);
                int32_t q  = emit_inst(p, gk, LAT_OP_DIV, ga, bb, 0, 0.0f, line);
                int32_t db = emit_inst(p, gk, LAT_OP_NEG, q, 0, 0, 0.0f, line);
                if (!grad_accum(p, gk, &adj[in->arg0], da, line)) return false;
                if (!grad_accum(p, gk, &adj[in->arg1], db, line)) return false;
                break;
            }
            case LAT_OP_NEG: {
                int32_t ng = emit_inst(p, gk, LAT_OP_NEG, g, 0, 0, 0.0f, line);
                if (!grad_accum(p, gk, &adj[in->arg0], ng, line)) return false;
                break;
            }
            case LAT_OP_ABS: {
                int32_t eps = emit_inst(p, gk, LAT_OP_CONST_F32, 0, 0, 0, 1e-30f, line);
                int32_t den = emit_inst(p, gk, LAT_OP_MAX, fmap[i], eps, 0, 0.0f, line);
                int32_t sgn = emit_inst(p, gk, LAT_OP_DIV, fmap[in->arg0], den, 0, 0.0f, line);
                int32_t da  = emit_inst(p, gk, LAT_OP_MUL, g, sgn, 0, 0.0f, line);
                if (!grad_accum(p, gk, &adj[in->arg0], da, line)) return false;
                break;
            }
            case LAT_OP_SQRT: {
                int32_t two = emit_inst(p, gk, LAT_OP_CONST_F32, 0, 0, 0, 2.0f, line);
                int32_t den = emit_inst(p, gk, LAT_OP_MUL, two, fmap[i], 0, 0.0f, line);
                int32_t da  = emit_inst(p, gk, LAT_OP_DIV, g, den, 0, 0.0f, line);
                if (!grad_accum(p, gk, &adj[in->arg0], da, line)) return false;
                break;
            }
            case LAT_OP_SIN: {
                int32_t cs = emit_inst(p, gk, LAT_OP_COS, fmap[in->arg0], 0, 0, 0.0f, line);
                int32_t da = emit_inst(p, gk, LAT_OP_MUL, g, cs, 0, 0.0f, line);
                if (!grad_accum(p, gk, &adj[in->arg0], da, line)) return false;
                break;
            }
            case LAT_OP_COS: {
                int32_t sn = emit_inst(p, gk, LAT_OP_SIN, fmap[in->arg0], 0, 0, 0.0f, line);
                int32_t m  = emit_inst(p, gk, LAT_OP_MUL, g, sn, 0, 0.0f, line);
                int32_t da = emit_inst(p, gk, LAT_OP_NEG, m, 0, 0, 0.0f, line);
                if (!grad_accum(p, gk, &adj[in->arg0], da, line)) return false;
                break;
            }
            case LAT_OP_EXP: {
                int32_t da = emit_inst(p, gk, LAT_OP_MUL, g, fmap[i], 0, 0.0f, line);
                if (!grad_accum(p, gk, &adj[in->arg0], da, line)) return false;
                break;
            }
            case LAT_OP_MIN: case LAT_OP_MAX:
                if (!grad_min_max(p, gk, in, fmap, adj, g, line)) return false;
                break;
            case LAT_OP_FRACT: /* fract(x) = x - floor(x): slope 1 between the jumps */
                if (!grad_accum(p, gk, &adj[in->arg0], g, line)) return false;
                break;
            case LAT_OP_SELECT: {
                int32_t zero = emit_inst(p, gk, LAT_OP_CONST_F32, 0, 0, 0, 0.0f, line);
                int32_t dt = emit_inst(p, gk, LAT_OP_SELECT, fmap[in->arg0], g, zero, 0.0f, line);
                int32_t df = emit_inst(p, gk, LAT_OP_SELECT, fmap[in->arg0], zero, g, 0.0f, line);
                if (!grad_accum(p, gk, &adj[in->arg1], dt, line)) return false;
                if (!grad_accum(p, gk, &adj[in->arg2], df, line)) return false;
                break;
            }
            case LAT_OP_POW: {
                /* d/db a^b = a^b ln a needs a log, which kernels do not have */
                if (grad_depends_on_field(fwd, in->arg1, 0)) {
                    lat_add_diag(p->mod, line, 1, "grad '%s': pow with an exponent that depends on a table "
                                 "field is not differentiable (no log op); only the base may vary", gname);
                    return false;
                }
                int32_t one = emit_inst(p, gk, LAT_OP_CONST_F32, 0, 0, 0, 1.0f, line);
                int32_t bm1 = emit_inst(p, gk, LAT_OP_SUB, fmap[in->arg1], one, 0, 0.0f, line);
                int32_t pw  = emit_inst(p, gk, LAT_OP_POW, fmap[in->arg0], bm1, 0, 0.0f, line);
                int32_t bp  = emit_inst(p, gk, LAT_OP_MUL, fmap[in->arg1], pw, 0, 0.0f, line);
                int32_t da  = emit_inst(p, gk, LAT_OP_MUL, g, bp, 0, 0.0f, line);
                if (!grad_accum(p, gk, &adj[in->arg0], da, line)) return false;
                break;
            }
            case LAT_OP_CONST_F32: case LAT_OP_LOAD_SCALAR: case LAT_OP_LOAD_UBO: case LAT_OP_LOAD_PUSH_CONST:
            case LAT_OP_FLOOR: case LAT_OP_CMP: case LAT_OP_MASK_AND: case LAT_OP_MASK_OR:
                break; /* constant w.r.t. table fields, or piecewise constant */
            default:
                lat_add_diag(p->mod, line, 1, "grad '%s': no derivative rule for '%s' in forward kernel '%s'",
                             gname, lat_op_name(in->op), fname);
                return false;
        }
    }

    /* Store accumulated gradients into d_<param>.<field> */
    for (int pi = 0; pi < fwd->param_count; pi++) {
        int dp = d_param[pi];
        if (dp < 0) continue;
        const LatTable *tbl = &p->mod->tables[fwd->params[pi].table_idx];
        for (int fi = 0; fi < tbl->field_count; fi++) {
            if (field_adj[pi][fi] < 0) continue;
            gk->writes_mask[dp] |= (1u << fi);
            if (emit_inst(p, gk, LAT_OP_STORE_FIELD, dp, fi, field_adj[pi][fi], 0.0f, line) < 0) return false;
        }
    }
    return true;
}

bool lat_parse_source_append(const char *source, const char *path, LatModule *out_mod) {
    if (path) {
        size_t len = strlen(path);
        if (len >= sizeof(out_mod->source_path)) len = sizeof(out_mod->source_path) - 1;
        memcpy(out_mod->source_path, path, len);
        out_mod->source_path[len] = '\0';
    }

    Parser p;
    memset(&p, 0, sizeof(p));
    p.src = source;
    p.line = 1;
    p.col = 1;
    p.mod = out_mod;
    next_token(&p);

    while (p.cur.kind != TOK_EOF) {
        if (accept_kw(&p, "table")) {
            if (!parse_table(&p)) return false;
        } else if (accept_kw(&p, "kernel")) {
            if (!parse_kernel(&p)) return false;
        } else if (accept_kw(&p, "pipeline")) {
            if (!parse_pipeline(&p)) return false;
        } else if (accept_kw(&p, "grad")) {
            if (!parse_grad(&p)) return false;
        } else if (accept_kw(&p, "plan")) {
            if (!parse_plan(&p)) return false;
        } else {
            lat_add_diag(out_mod, p.cur.line, p.cur.col,
                         "expected top-level 'table', 'kernel', or 'plan', got '%s'", p.cur.text);
            return false;
        }
    }
    return out_mod->diag_count == 0;
}

bool lat_parse_source(const char *source, const char *path, LatModule *out_mod) {
    memset(out_mod, 0, sizeof(*out_mod));
    return lat_parse_source_append(source, path, out_mod);
}

bool lat_parse_file(const char *path, LatModule *out_mod) {
    memset(out_mod, 0, sizeof(*out_mod));
    char *buf = lat_read_source_file(path);
    if (!buf) {
        lat_add_diag(out_mod, 0, 0, "cannot load file '%s'", path);
        return false;
    }

    char *lowered = NULL;
    if (!lat_lower_lats_source(buf, path, &lowered)) {
        free(buf);
        lat_add_diag(out_mod, 0, 0, "failed to parse .lats file '%s'", path);
        return false;
    }
    /* The Plane-1/2 parser takes only tables, kernels and plans: skip the frontend's Plane-0
     * prelude (its LatSlice struct), as the unified compiler does when it splits the planes. */
    const char *plane12 = lowered;
    size_t prelude_len = strlen(lat_lats_lowered_prelude);
    if (strncmp(plane12, lat_lats_lowered_prelude, prelude_len) == 0) plane12 += prelude_len;
    bool ok = lat_parse_source(plane12, path, out_mod);
    free(lowered);
    free(buf);
    return ok;
}
