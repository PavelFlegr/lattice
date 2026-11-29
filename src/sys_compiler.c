#include "lattice_sys.h"
#include "file_io.h"

#include <ctype.h>
#include <elf.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * Plane-0 Systems Compiler (stage0 in C)
 *
 * Compiles Lattice systems code (`const`, `extern fn`, `fn`, `let`, `if`/`else`,
 * `while`, `break`, `continue`, `return`, `load8/32/64`, `store8/32/64`, strings)
 * directly to x86-64 ELF64 relocatable object (.o) in a single linear pass.
 */

#define SYS_MAX_FUNCS  512
#define SYS_MAX_RELOCS 16384
#define SYS_MAX_CONSTS 1024
#define SYS_MAX_LOCALS 256
#define SYS_MAX_LOOPS  64
#define SYS_MAX_BREAKS 256
#define SYS_MAX_IDENT  63   /* name tables hold 64 bytes including the NUL */
#define SYS_MAX_NEST   256  /* expression + statement nesting; bounds C stack use */

typedef enum {
    STOK_EOF = 0,
    STOK_IDENT,
    STOK_INT,
    STOK_STR,
    STOK_LBRACE, STOK_RBRACE,
    STOK_LPAREN, STOK_RPAREN,
    STOK_COMMA,
    STOK_EQ, STOK_EQEQ, STOK_NE,
    STOK_LT, STOK_LE, STOK_GT, STOK_GE,
    STOK_PLUS, STOK_MINUS, STOK_STAR, STOK_SLASH, STOK_MOD,
    STOK_AMP, STOK_AMPAMP,
    STOK_PIPE, STOK_PIPEPIPE,
    STOK_CARET, STOK_SHL, STOK_SHR,
    STOK_BANG, STOK_TILDE,
} STokKind;

/* One call site, checked against the callee's parameter count once all are known */
typedef struct {
    int fidx;
    int nargs;
    int line;
} SysCall;

typedef struct {
    STokKind kind;
    char text[256];
    int64_t ival;
    int line;
} SToken;

typedef struct {
    char name[64];
    int64_t val;
} SysConst;

typedef struct {
    char name[64];
    int slot; /* stack offset is -(slot * 8) from rbp */
} SysLocal;

typedef struct {
    size_t continue_target;
    size_t break_patches[SYS_MAX_BREAKS];
    int break_count;
} SysLoop;

typedef struct {
    const char *src;
    size_t pos;
    int line;
    SToken cur;
    bool err;

    /* Code & rodata buffers */
    uint8_t *text;
    size_t text_len;
    size_t text_cap;

    uint8_t *rodata;
    size_t rodata_len;
    size_t rodata_cap;

    LatElfFunc funcs[SYS_MAX_FUNCS];
    int func_count;
    int param_counts[SYS_MAX_FUNCS]; /* of the functions defined in this file */

    SysCall calls[SYS_MAX_RELOCS];   /* every call needs a reloc, so this is enough */
    int call_count;

    LatElfReloc relocs[SYS_MAX_RELOCS];
    int reloc_count;

    SysConst consts[SYS_MAX_CONSTS];
    int const_count;

    /* Per-function state */
    SysLocal locals[SYS_MAX_LOCALS];
    int local_count;
    int push_depth;

    SysLoop loops[SYS_MAX_LOOPS];
    int loop_depth;

    int nest_depth; /* current parse_unary/parse_stmt recursion depth */

    /* Prologue/epilogue stack effects for .eh_frame, in text order. bootstrap/compiler.lat
     * encodes the same frames by hand, so the bootstrap stages stay byte-identical. */
    LatUnwindOp *unwind_ops;
    int unwind_op_count;
    int unwind_op_cap;
} SysComp;

static void sys_error(SysComp *c, const char *msg) {
    if (!c->err) {
        fprintf(stderr, "sys-compile:%d: error: %s (near '%s')\n",
                c->line, msg, c->cur.text);
        c->err = true;
    }
}

/* Copies an identifier into a 64-byte name slot. The lexer rejects longer
 * identifiers, so the clamp only guards against misuse. */
static void copy_ident(char *dst, const char *src) {
    size_t len = strlen(src);
    if (len > SYS_MAX_IDENT) len = SYS_MAX_IDENT;
    memcpy(dst, src, len);
    dst[len] = '\0';
}

static void emit_b(SysComp *c, uint8_t b) {
    if (c->text_len + 1 > c->text_cap) {
        c->text_cap = c->text_cap ? c->text_cap * 2 : 16384;
        c->text = (uint8_t *)realloc(c->text, c->text_cap);
    }
    c->text[c->text_len++] = b;
}

static void emit_u32(SysComp *c, uint32_t v) {
    emit_b(c, (uint8_t)(v & 0xFF));
    emit_b(c, (uint8_t)((v >> 8) & 0xFF));
    emit_b(c, (uint8_t)((v >> 16) & 0xFF));
    emit_b(c, (uint8_t)((v >> 24) & 0xFF));
}

static void emit_u64(SysComp *c, uint64_t v) {
    emit_u32(c, (uint32_t)(v & 0xFFFFFFFFu));
    emit_u32(c, (uint32_t)(v >> 32));
}

static void patch_i32(SysComp *c, size_t off, int32_t v) {
    c->text[off + 0] = (uint8_t)(v & 0xFF);
    c->text[off + 1] = (uint8_t)((v >> 8) & 0xFF);
    c->text[off + 2] = (uint8_t)((v >> 16) & 0xFF);
    c->text[off + 3] = (uint8_t)((v >> 24) & 0xFF);
}

static size_t add_rodata_str(SysComp *c, const char *s, size_t len) {
    size_t off = c->rodata_len;
    size_t need = len + 1;
    if (c->rodata_len + need > c->rodata_cap) {
        c->rodata_cap = c->rodata_cap ? c->rodata_cap * 2 : 4096;
        while (c->rodata_cap < c->rodata_len + need) c->rodata_cap *= 2;
        c->rodata = (uint8_t *)realloc(c->rodata, c->rodata_cap);
    }
    memcpy(c->rodata + off, s, len);
    c->rodata[off + len] = '\0';
    c->rodata_len += need;
    return off;
}

static void add_reloc(SysComp *c, size_t text_off, int sym_idx, uint32_t r_type, int64_t addend) {
    if (c->reloc_count >= SYS_MAX_RELOCS) { sys_error(c, "too many relocations"); return; }
    LatElfReloc *r = &c->relocs[c->reloc_count++];
    r->text_offset = text_off;
    r->sym_index = sym_idx;
    r->r_type = r_type;
    r->addend = addend;
}

static int find_or_add_func(SysComp *c, const char *name, bool is_extern) {
    for (int i = 0; i < c->func_count; i++) {
        if (strcmp(c->funcs[i].name, name) == 0) return i;
    }
    if (c->func_count >= SYS_MAX_FUNCS) { sys_error(c, "too many functions"); return 0; }
    int idx = c->func_count++;
    memset(&c->funcs[idx], 0, sizeof(LatElfFunc));
    copy_ident(c->funcs[idx].name, name);
    c->funcs[idx].is_extern = is_extern;
    return idx;
}

static int find_const(const SysComp *c, const char *name) {
    for (int i = 0; i < c->const_count; i++) {
        if (strcmp(c->consts[i].name, name) == 0) return i;
    }
    return -1;
}

static int find_local(const SysComp *c, const char *name) {
    for (int i = c->local_count - 1; i >= 0; i--) {
        if (strcmp(c->locals[i].name, name) == 0) return c->locals[i].slot;
    }
    return -1;
}

static int add_local(SysComp *c, const char *name) {
    if (c->local_count >= SYS_MAX_LOCALS) { sys_error(c, "too many locals"); return 1; }
    int slot = c->local_count + 1;
    SysLocal *l = &c->locals[c->local_count++];
    copy_ident(l->name, name);
    l->slot = slot;
    return slot;
}

/* Lexer */
static void skip_ws(SysComp *c) {
    for (;;) {
        char ch = c->src[c->pos];
        if (ch == ' ' || ch == '\t' || ch == '\r') {
            c->pos++;
        } else if (ch == '\n') {
            c->pos++;
            c->line++;
        } else if (ch == '#' || (ch == '/' && c->src[c->pos + 1] == '/')) {
            while (c->src[c->pos] && c->src[c->pos] != '\n') c->pos++;
        } else {
            break;
        }
    }
}

static int hex_digit_value(char d) {
    if (d >= '0' && d <= '9') return d - '0';
    if (d >= 'a' && d <= 'f') return d - 'a' + 10;
    if (d >= 'A' && d <= 'F') return d - 'A' + 10;
    return -1;
}

/* Same escapes as `lattice compile`: \n \t \r \\ \' \", \xHH and octal \o..\ooo;
 * anything else is an error */
static char read_escape(SysComp *c) {
    if (!c->src[c->pos]) return '\0';
    char ch = c->src[c->pos++];
    if (ch == 'n') return '\n';
    if (ch == 't') return '\t';
    if (ch == 'r') return '\r';
    if (ch == '\\') return '\\';
    if (ch == '\'') return '\'';
    if (ch == '"') return '"';
    if (ch == 'x') {
        int hi = hex_digit_value(c->src[c->pos]);
        int lo = (hi >= 0) ? hex_digit_value(c->src[c->pos + 1]) : -1;
        if (lo < 0) { sys_error(c, "\\x escape needs two hex digits"); return '\0'; }
        c->pos += 2;
        return (char)(hi * 16 + lo);
    }
    if (ch >= '0' && ch <= '7') {
        int val = ch - '0';
        for (int i = 0; i < 2 && c->src[c->pos] >= '0' && c->src[c->pos] <= '7'; i++) {
            val = val * 8 + (c->src[c->pos++] - '0');
        }
        if (val > 255) { sys_error(c, "octal escape is larger than \\377"); return '\0'; }
        return (char)val;
    }
    sys_error(c, "unknown escape sequence");
    return '\0';
}

static void next_tok(SysComp *c) {
    skip_ws(c);
    SToken *t = &c->cur;
    t->text[0] = '\0';
    t->ival = 0;
    t->line = c->line;

    char ch = c->src[c->pos];
    if (ch == '\0') { t->kind = STOK_EOF; return; }

    if (isalpha((unsigned char)ch) || ch == '_') {
        size_t n = 0;
        while (isalnum((unsigned char)c->src[c->pos]) || c->src[c->pos] == '_') {
            if (n < 255) t->text[n++] = c->src[c->pos];
            c->pos++;
        }
        t->text[n] = '\0';
        t->kind = STOK_IDENT;
        /* Reject rather than truncate: two long names sharing a 63-char prefix
         * would otherwise silently resolve to the same symbol */
        if (n > SYS_MAX_IDENT) sys_error(c, "identifier exceeds maximum length (63 chars)");
        return;
    }

    if (isdigit((unsigned char)ch)) {
        /* Accumulate unsigned, as `lattice compile` does: 2^63..2^64-1 are valid bit
         * patterns, anything larger is an error rather than wrapping */
        uint64_t val = 0;
        if (ch == '0' && (c->src[c->pos + 1] == 'x' || c->src[c->pos + 1] == 'X')) {
            c->pos += 2;
            int digits = 0;
            while (isxdigit((unsigned char)c->src[c->pos])) {
                int v = hex_digit_value(c->src[c->pos++]);
                val = (val << 4) | (uint64_t)v;
                if (digits > 0 || v != 0) digits++; /* leading zeros never overflow */
            }
            if (digits > 16) sys_error(c, "hex integer literal does not fit in 64 bits");
        } else {
            bool overflow = false;
            while (isdigit((unsigned char)c->src[c->pos])) {
                uint64_t d = (uint64_t)(c->src[c->pos++] - '0');
                if (val > (UINT64_MAX - d) / 10) overflow = true;
                val = val * 10 + d;
            }
            if (overflow) sys_error(c, "integer literal does not fit in 64 bits");
        }
        t->ival = (int64_t)val;
        t->kind = STOK_INT;
        bool hex_without_digits = ch == '0' && c->pos >= 2 &&
                                  (c->src[c->pos - 1] == 'x' || c->src[c->pos - 1] == 'X');
        if (hex_without_digits || isalnum((unsigned char)c->src[c->pos]) || c->src[c->pos] == '_') {
            sys_error(c, "malformed number");
        }
        return;
    }

    if (ch == '\'') {
        c->pos++;
        char v = '\0';
        if (c->src[c->pos] == '\\') { c->pos++; v = read_escape(c); }
        else if (c->src[c->pos]) { v = c->src[c->pos++]; }
        if (c->src[c->pos] == '\'') c->pos++;
        else sys_error(c, "unterminated character literal");
        t->ival = (unsigned char)v;
        t->kind = STOK_INT;
        return;
    }

    if (ch == '"') {
        c->pos++;
        size_t n = 0;
        bool too_long = false;
        while (c->src[c->pos] && c->src[c->pos] != '"') {
            char v = (c->src[c->pos] == '\\') ? (c->pos++, read_escape(c)) : c->src[c->pos++];
            if (n < sizeof(t->text) - 1) t->text[n++] = v;
            else too_long = true;
        }
        t->text[n] = '\0';
        if (c->src[c->pos] == '"') c->pos++;
        else sys_error(c, "unterminated string literal");
        t->ival = (int64_t)n;
        t->kind = STOK_STR;
        /* Reject rather than silently truncate (matches `lattice compile`) */
        if (too_long) sys_error(c, "string literal exceeds maximum length (255 bytes)");
        return;
    }

    c->pos++;
    char nx = c->src[c->pos];
    switch (ch) {
        case '{': t->kind = STOK_LBRACE; return;
        case '}': t->kind = STOK_RBRACE; return;
        case '(': t->kind = STOK_LPAREN; return;
        case ')': t->kind = STOK_RPAREN; return;
        case ',': t->kind = STOK_COMMA;  return;
        case '+': t->kind = STOK_PLUS;   return;
        case '-': t->kind = STOK_MINUS;  return;
        case '*': t->kind = STOK_STAR;   return;
        case '/': t->kind = STOK_SLASH;  return;
        case '%': t->kind = STOK_MOD;    return;
        case '^': t->kind = STOK_CARET;  return;
        case '~': t->kind = STOK_TILDE;  return;
        case '=':
            if (nx == '=') { c->pos++; t->kind = STOK_EQEQ; }
            else t->kind = STOK_EQ;
            return;
        case '!':
            if (nx == '=') { c->pos++; t->kind = STOK_NE; }
            else t->kind = STOK_BANG;
            return;
        case '<':
            if (nx == '=') { c->pos++; t->kind = STOK_LE; }
            else if (nx == '<') { c->pos++; t->kind = STOK_SHL; }
            else t->kind = STOK_LT;
            return;
        case '>':
            if (nx == '=') { c->pos++; t->kind = STOK_GE; }
            else if (nx == '>') { c->pos++; t->kind = STOK_SHR; }
            else t->kind = STOK_GT;
            return;
        case '&':
            if (nx == '&') { c->pos++; t->kind = STOK_AMPAMP; }
            else t->kind = STOK_AMP;
            return;
        case '|':
            if (nx == '|') { c->pos++; t->kind = STOK_PIPEPIPE; }
            else t->kind = STOK_PIPE;
            return;
        default:
            sys_error(c, "unexpected character");
            t->kind = STOK_EOF;
            return;
    }
}

static bool accept_kw(SysComp *c, const char *kw) {
    if (c->cur.kind == STOK_IDENT && strcmp(c->cur.text, kw) == 0) {
        next_tok(c);
        return true;
    }
    return false;
}

static void expect_tok(SysComp *c, STokKind k, const char *what) {
    if (c->cur.kind != k) sys_error(c, what);
    else next_tok(c);
}

/* x86-64 codegen helpers */
static void emit_push_rax(SysComp *c) {
    emit_b(c, 0x50);
    c->push_depth++;
}

static void emit_pop_rcx(SysComp *c) {
    emit_b(c, 0x59);
    c->push_depth--;
}

static void emit_mov_rax_imm64(SysComp *c, int64_t val) {
    emit_b(c, 0x48);
    emit_b(c, 0xB8);
    emit_u64(c, (uint64_t)val);
}

static void emit_load_local(SysComp *c, int slot) {
    int32_t off = -(slot * 8);
    emit_b(c, 0x48); emit_b(c, 0x8B); emit_b(c, 0x85);
    emit_u32(c, (uint32_t)off);
}

static void emit_store_local(SysComp *c, int slot) {
    int32_t off = -(slot * 8);
    emit_b(c, 0x48); emit_b(c, 0x89); emit_b(c, 0x85);
    emit_u32(c, (uint32_t)off);
}

/* Record the stack effect of the instruction just emitted */
static void add_unwind_op(SysComp *c, LatUnwindKind kind, uint8_t reg) {
    if (c->unwind_op_count >= c->unwind_op_cap) {
        int ncap = c->unwind_op_cap ? c->unwind_op_cap * 2 : 1024;
        LatUnwindOp *nops = (LatUnwindOp *)realloc(c->unwind_ops, (size_t)ncap * sizeof(LatUnwindOp));
        if (!nops) { sys_error(c, "out of memory"); return; }
        c->unwind_ops = nops;
        c->unwind_op_cap = ncap;
    }
    LatUnwindOp *op = &c->unwind_ops[c->unwind_op_count++];
    op->text_offset = c->text_len;
    op->kind = (uint8_t)kind;
    op->reg = reg;
    op->value = 0;
}

static void emit_epilogue(SysComp *c) {
    add_unwind_op(c, LAT_UNWIND_EPILOGUE_BEGIN, LAT_UNWIND_NO_REG);
    /* mov rsp, rbp; pop rbp; ret */
    emit_b(c, 0x48); emit_b(c, 0x89); emit_b(c, 0xEC);
    add_unwind_op(c, LAT_UNWIND_SP_FROM_FRAME, 4 /* rsp */);
    emit_b(c, 0x5D);
    add_unwind_op(c, LAT_UNWIND_POP, 5 /* rbp */);
    emit_b(c, 0xC3);
    add_unwind_op(c, LAT_UNWIND_EPILOGUE_END, LAT_UNWIND_NO_REG);
}

static void parse_expr(SysComp *c);

/* Every nested '(' passes through parse_unary and every nested block through
 * parse_stmt, so counting those two bounds recursion; pathological input (e.g.
 * 300k open parens) then fails with a diagnostic instead of overflowing the stack. */
static bool enter_nesting(SysComp *c) {
    if (c->nest_depth >= SYS_MAX_NEST) {
        sys_error(c, "nesting depth limit exceeded");
        return false;
    }
    c->nest_depth++;
    return true;
}

static void leave_nesting(SysComp *c) {
    c->nest_depth--;
}

static void emit_call(SysComp *c, const char *name, int nargs) {
    /* Pop args in reverse order into System V AMD64 arg regs */
    for (int i = nargs - 1; i >= 0; i--) {
        if (i == 0) emit_b(c, 0x5F);                      /* pop rdi */
        else if (i == 1) emit_b(c, 0x5E);                 /* pop rsi */
        else if (i == 2) emit_b(c, 0x5A);                 /* pop rdx */
        else if (i == 3) emit_b(c, 0x59);                 /* pop rcx */
        else if (i == 4) { emit_b(c, 0x41); emit_b(c, 0x58); } /* pop r8 */
        else if (i == 5) { emit_b(c, 0x41); emit_b(c, 0x59); } /* pop r9 */
        c->push_depth--;
    }

    bool pad = (c->push_depth & 1) != 0;
    if (pad) {
        /* sub rsp, 8 */
        emit_b(c, 0x48); emit_b(c, 0x83); emit_b(c, 0xEC); emit_b(c, 0x08);
    }

    /* xor eax, eax (0 vector args for variadic libc safety) */
    emit_b(c, 0x31); emit_b(c, 0xC0);

    int fidx = find_or_add_func(c, name, true);
    emit_b(c, 0xE8);
    add_reloc(c, c->text_len, fidx, R_X86_64_PLT32, -4);
    emit_u32(c, 0);

    if (pad) {
        /* add rsp, 8 */
        emit_b(c, 0x48); emit_b(c, 0x83); emit_b(c, 0xC4); emit_b(c, 0x08);
    }
}

static void parse_primary(SysComp *c) {
    if (c->cur.kind == STOK_INT) {
        emit_mov_rax_imm64(c, c->cur.ival);
        next_tok(c);
        return;
    }
    if (c->cur.kind == STOK_STR) {
        size_t ro_off = add_rodata_str(c, c->cur.text, (size_t)c->cur.ival);
        /* lea rax, [rip + 0] */
        emit_b(c, 0x48); emit_b(c, 0x8D); emit_b(c, 0x05);
        add_reloc(c, c->text_len, -1, R_X86_64_PC32, (int64_t)ro_off - 4);
        emit_u32(c, 0);
        next_tok(c);
        return;
    }
    if (c->cur.kind == STOK_LPAREN) {
        next_tok(c);
        parse_expr(c);
        expect_tok(c, STOK_RPAREN, "expected ')'");
        return;
    }
    if (c->cur.kind == STOK_IDENT) {
        char name[64];
        copy_ident(name, c->cur.text);
        next_tok(c);

        if (c->cur.kind == STOK_LPAREN) {
            next_tok(c);
            /* Memory load/store intrinsics */
            if (strcmp(name, "load8") == 0 || strcmp(name, "load32") == 0 || strcmp(name, "load64") == 0) {
                parse_expr(c);
                expect_tok(c, STOK_RPAREN, "expected ')'");
                if (name[4] == '8') {
                    /* movzx rax, byte [rax] */
                    emit_b(c, 0x48); emit_b(c, 0x0F); emit_b(c, 0xB6); emit_b(c, 0x00);
                } else if (name[4] == '3') {
                    /* mov eax, [rax] (zero-extends to rax) */
                    emit_b(c, 0x8B); emit_b(c, 0x00);
                } else {
                    /* mov rax, [rax] */
                    emit_b(c, 0x48); emit_b(c, 0x8B); emit_b(c, 0x00);
                }
                return;
            }
            if (strcmp(name, "store8") == 0 || strcmp(name, "store32") == 0 || strcmp(name, "store64") == 0) {
                parse_expr(c);
                emit_push_rax(c);
                expect_tok(c, STOK_COMMA, "expected ','");
                parse_expr(c);
                expect_tok(c, STOK_RPAREN, "expected ')'");
                emit_pop_rcx(c);
                if (name[5] == '8') {
                    /* mov [rcx], al */
                    emit_b(c, 0x88); emit_b(c, 0x01);
                } else if (name[5] == '3') {
                    /* mov [rcx], eax */
                    emit_b(c, 0x89); emit_b(c, 0x01);
                } else {
                    /* mov [rcx], rax */
                    emit_b(c, 0x48); emit_b(c, 0x89); emit_b(c, 0x01);
                }
                return;
            }

            /* Normal function call */
            int nargs = 0;
            while (c->cur.kind != STOK_RPAREN && c->cur.kind != STOK_EOF && !c->err) {
                parse_expr(c);
                emit_push_rax(c);
                nargs++;
                if (c->cur.kind == STOK_COMMA) next_tok(c);
            }
            expect_tok(c, STOK_RPAREN, "expected ')'");
            if (nargs > 6) { sys_error(c, "max 6 call arguments"); return; }
            emit_call(c, name, nargs);
            if (c->call_count < SYS_MAX_RELOCS) {
                SysCall *call = &c->calls[c->call_count++];
                call->fidx = find_or_add_func(c, name, true);
                call->nargs = nargs;
                call->line = c->line;
            }
            return;
        }

        int slot = find_local(c, name);
        if (slot >= 0) { emit_load_local(c, slot); return; }

        int cidx = find_const(c, name);
        if (cidx >= 0) { emit_mov_rax_imm64(c, c->consts[cidx].val); return; }

        sys_error(c, "undefined identifier");
        return;
    }
    sys_error(c, "expected expression");
}

static void parse_unary(SysComp *c);

static void parse_unary_ops(SysComp *c) {
    if (c->cur.kind == STOK_MINUS) {
        next_tok(c);
        parse_unary(c);
        emit_b(c, 0x48); emit_b(c, 0xF7); emit_b(c, 0xD8); /* neg rax */
        return;
    }
    if (c->cur.kind == STOK_TILDE) {
        next_tok(c);
        parse_unary(c);
        emit_b(c, 0x48); emit_b(c, 0xF7); emit_b(c, 0xD0); /* not rax */
        return;
    }
    if (c->cur.kind == STOK_BANG) {
        next_tok(c);
        parse_unary(c);
        emit_b(c, 0x48); emit_b(c, 0x85); emit_b(c, 0xC0); /* test rax, rax */
        emit_b(c, 0x0F); emit_b(c, 0x94); emit_b(c, 0xC0); /* sete al */
        emit_b(c, 0x48); emit_b(c, 0x0F); emit_b(c, 0xB6); emit_b(c, 0xC0); /* movzx rax, al */
        return;
    }
    parse_primary(c);
}

static void parse_unary(SysComp *c) {
    if (!enter_nesting(c)) return;
    parse_unary_ops(c);
    leave_nesting(c);
}

static void parse_mul(SysComp *c) {
    parse_unary(c);
    while (c->cur.kind == STOK_STAR || c->cur.kind == STOK_SLASH || c->cur.kind == STOK_MOD) {
        STokKind op = c->cur.kind;
        next_tok(c);
        emit_push_rax(c);
        parse_unary(c);
        emit_pop_rcx(c);
        if (op == STOK_STAR) {
            emit_b(c, 0x48); emit_b(c, 0x0F); emit_b(c, 0xAF); emit_b(c, 0xC1); /* imul rax, rcx */
        } else {
            emit_b(c, 0x48); emit_b(c, 0x91);                 /* xchg rax, rcx */
            emit_b(c, 0x48); emit_b(c, 0x99);                 /* cqo */
            emit_b(c, 0x48); emit_b(c, 0xF7); emit_b(c, 0xF9);/* idiv rcx */
            if (op == STOK_MOD) {
                emit_b(c, 0x48); emit_b(c, 0x89); emit_b(c, 0xD0); /* mov rax, rdx */
            }
        }
    }
}

static void parse_add(SysComp *c) {
    parse_mul(c);
    while (c->cur.kind == STOK_PLUS || c->cur.kind == STOK_MINUS) {
        STokKind op = c->cur.kind;
        next_tok(c);
        emit_push_rax(c);
        parse_mul(c);
        emit_pop_rcx(c);
        if (op == STOK_PLUS) {
            emit_b(c, 0x48); emit_b(c, 0x01); emit_b(c, 0xC8); /* add rax, rcx */
        } else {
            emit_b(c, 0x48); emit_b(c, 0x29); emit_b(c, 0xC1); /* sub rcx, rax */
            emit_b(c, 0x48); emit_b(c, 0x89); emit_b(c, 0xC8); /* mov rax, rcx */
        }
    }
}

static void parse_shift(SysComp *c) {
    parse_add(c);
    while (c->cur.kind == STOK_SHL || c->cur.kind == STOK_SHR) {
        STokKind op = c->cur.kind;
        next_tok(c);
        emit_push_rax(c);
        parse_add(c);
        emit_pop_rcx(c);
        emit_b(c, 0x48); emit_b(c, 0x91); /* xchg rax, rcx => rax=lhs, cl=shift */
        if (op == STOK_SHL) {
            emit_b(c, 0x48); emit_b(c, 0xD3); emit_b(c, 0xE0); /* shl rax, cl */
        } else {
            emit_b(c, 0x48); emit_b(c, 0xD3); emit_b(c, 0xF8); /* sar rax, cl */
        }
    }
}

static void parse_bitand(SysComp *c) {
    parse_shift(c);
    while (c->cur.kind == STOK_AMP) {
        next_tok(c);
        emit_push_rax(c);
        parse_shift(c);
        emit_pop_rcx(c);
        emit_b(c, 0x48); emit_b(c, 0x21); emit_b(c, 0xC8); /* and rax, rcx */
    }
}

static void parse_bitxor(SysComp *c) {
    parse_bitand(c);
    while (c->cur.kind == STOK_CARET) {
        next_tok(c);
        emit_push_rax(c);
        parse_bitand(c);
        emit_pop_rcx(c);
        emit_b(c, 0x48); emit_b(c, 0x31); emit_b(c, 0xC8); /* xor rax, rcx */
    }
}

static void parse_bitor(SysComp *c) {
    parse_bitxor(c);
    while (c->cur.kind == STOK_PIPE) {
        next_tok(c);
        emit_push_rax(c);
        parse_bitxor(c);
        emit_pop_rcx(c);
        emit_b(c, 0x48); emit_b(c, 0x09); emit_b(c, 0xC8); /* or rax, rcx */
    }
}

static void parse_cmp(SysComp *c) {
    parse_bitor(c);
    while (c->cur.kind == STOK_EQEQ || c->cur.kind == STOK_NE ||
           c->cur.kind == STOK_LT || c->cur.kind == STOK_LE ||
           c->cur.kind == STOK_GT || c->cur.kind == STOK_GE) {
        STokKind op = c->cur.kind;
        next_tok(c);
        emit_push_rax(c);
        parse_bitor(c);
        emit_pop_rcx(c);
        emit_b(c, 0x48); emit_b(c, 0x39); emit_b(c, 0xC1); /* cmp rcx, rax */
        uint8_t cc = 0x94;
        if (op == STOK_NE) cc = 0x95;
        else if (op == STOK_LT) cc = 0x9C;
        else if (op == STOK_LE) cc = 0x9E;
        else if (op == STOK_GT) cc = 0x9F;
        else if (op == STOK_GE) cc = 0x9D;
        emit_b(c, 0x0F); emit_b(c, cc); emit_b(c, 0xC0);   /* setcc al */
        emit_b(c, 0x48); emit_b(c, 0x0F); emit_b(c, 0xB6); emit_b(c, 0xC0);
    }
}

static void parse_logand(SysComp *c) {
    parse_cmp(c);
    while (c->cur.kind == STOK_AMPAMP) {
        next_tok(c);
        emit_b(c, 0x48); emit_b(c, 0x85); emit_b(c, 0xC0); /* test rax, rax */
        emit_b(c, 0x0F); emit_b(c, 0x84);                  /* jz false_label */
        size_t jz_off = c->text_len; emit_u32(c, 0);
        parse_cmp(c);
        emit_b(c, 0x48); emit_b(c, 0x85); emit_b(c, 0xC0);
        emit_b(c, 0x0F); emit_b(c, 0x95); emit_b(c, 0xC0); /* setne al */
        emit_b(c, 0x48); emit_b(c, 0x0F); emit_b(c, 0xB6); emit_b(c, 0xC0);
        emit_b(c, 0xE9);                                   /* jmp end */
        size_t jmp_off = c->text_len; emit_u32(c, 0);
        patch_i32(c, jz_off, (int32_t)(c->text_len - (jz_off + 4)));
        emit_b(c, 0x31); emit_b(c, 0xC0);                  /* xor eax, eax */
        patch_i32(c, jmp_off, (int32_t)(c->text_len - (jmp_off + 4)));
    }
}

static void parse_expr(SysComp *c) {
    parse_logand(c);
    while (c->cur.kind == STOK_PIPEPIPE) {
        next_tok(c);
        emit_b(c, 0x48); emit_b(c, 0x85); emit_b(c, 0xC0); /* test rax, rax */
        emit_b(c, 0x0F); emit_b(c, 0x85);                  /* jnz true_label */
        size_t jnz_off = c->text_len; emit_u32(c, 0);
        parse_logand(c);
        emit_b(c, 0x48); emit_b(c, 0x85); emit_b(c, 0xC0);
        emit_b(c, 0x0F); emit_b(c, 0x95); emit_b(c, 0xC0); /* setne al */
        emit_b(c, 0x48); emit_b(c, 0x0F); emit_b(c, 0xB6); emit_b(c, 0xC0);
        emit_b(c, 0xE9);                                   /* jmp end */
        size_t jmp_off = c->text_len; emit_u32(c, 0);
        patch_i32(c, jnz_off, (int32_t)(c->text_len - (jnz_off + 4)));
        emit_mov_rax_imm64(c, 1);
        patch_i32(c, jmp_off, (int32_t)(c->text_len - (jmp_off + 4)));
    }
}

static void parse_block(SysComp *c);
static void parse_stmt(SysComp *c);

static void parse_stmt_kinds(SysComp *c) {
    if (accept_kw(c, "let")) {
        char name[64];
        copy_ident(name, c->cur.text);
        expect_tok(c, STOK_IDENT, "expected variable name");
        expect_tok(c, STOK_EQ, "expected '='");
        parse_expr(c);
        int slot = add_local(c, name);
        emit_store_local(c, slot);
        return;
    }
    if (accept_kw(c, "return")) {
        if (c->cur.kind != STOK_RBRACE) parse_expr(c);
        else { emit_b(c, 0x31); emit_b(c, 0xC0); }
        emit_epilogue(c);
        return;
    }
    if (accept_kw(c, "if")) {
        parse_expr(c);
        emit_b(c, 0x48); emit_b(c, 0x85); emit_b(c, 0xC0); /* test rax, rax */
        emit_b(c, 0x0F); emit_b(c, 0x84);                  /* jz else_or_end */
        size_t jz_off = c->text_len; emit_u32(c, 0);
        parse_block(c);
        if (accept_kw(c, "else")) {
            emit_b(c, 0xE9);
            size_t jmp_off = c->text_len; emit_u32(c, 0);
            patch_i32(c, jz_off, (int32_t)(c->text_len - (jz_off + 4)));
            if (c->cur.kind == STOK_IDENT && strcmp(c->cur.text, "if") == 0) parse_stmt(c);
            else parse_block(c);
            patch_i32(c, jmp_off, (int32_t)(c->text_len - (jmp_off + 4)));
        } else {
            patch_i32(c, jz_off, (int32_t)(c->text_len - (jz_off + 4)));
        }
        return;
    }
    if (accept_kw(c, "while")) {
        if (c->loop_depth >= SYS_MAX_LOOPS) { sys_error(c, "maximum loop nesting exceeded"); return; }
        SysLoop *lp = &c->loops[c->loop_depth++];
        lp->continue_target = c->text_len;
        lp->break_count = 0;

        parse_expr(c);
        emit_b(c, 0x48); emit_b(c, 0x85); emit_b(c, 0xC0);
        emit_b(c, 0x0F); emit_b(c, 0x84);
        size_t exit_jz = c->text_len; emit_u32(c, 0);

        parse_block(c);

        emit_b(c, 0xE9);
        int32_t back = (int32_t)((int64_t)lp->continue_target - (int64_t)(c->text_len + 4));
        emit_u32(c, (uint32_t)back);

        size_t end_pos = c->text_len;
        patch_i32(c, exit_jz, (int32_t)(end_pos - (exit_jz + 4)));
        for (int i = 0; i < lp->break_count; i++) {
            patch_i32(c, lp->break_patches[i], (int32_t)(end_pos - (lp->break_patches[i] + 4)));
        }
        c->loop_depth--;
        return;
    }
    if (accept_kw(c, "break")) {
        if (c->loop_depth <= 0) { sys_error(c, "break outside loop"); return; }
        SysLoop *lp = &c->loops[c->loop_depth - 1];
        if (lp->break_count >= SYS_MAX_BREAKS) { sys_error(c, "too many breaks in loop"); return; }
        emit_b(c, 0xE9);
        lp->break_patches[lp->break_count++] = c->text_len;
        emit_u32(c, 0);
        return;
    }
    if (accept_kw(c, "continue")) {
        if (c->loop_depth <= 0) { sys_error(c, "continue outside loop"); return; }
        SysLoop *lp = &c->loops[c->loop_depth - 1];
        emit_b(c, 0xE9);
        int32_t back = (int32_t)((int64_t)lp->continue_target - (int64_t)(c->text_len + 4));
        emit_u32(c, (uint32_t)back);
        return;
    }

    /* Assignment (ident = expr) vs expression statement */
    if (c->cur.kind == STOK_IDENT) {
        size_t saved_pos = c->pos;
        int saved_line = c->line;
        SToken saved_tok = c->cur;
        char name[64];
        copy_ident(name, c->cur.text);
        next_tok(c);
        if (c->cur.kind == STOK_EQ) {
            next_tok(c);
            parse_expr(c);
            int slot = find_local(c, name);
            if (slot < 0) { sys_error(c, "assignment to undefined local"); return; }
            emit_store_local(c, slot);
            return;
        }
        /* Rewind and parse as expression */
        c->pos = saved_pos;
        c->line = saved_line;
        c->cur = saved_tok;
    }
    parse_expr(c);
}

static void parse_stmt(SysComp *c) {
    if (!enter_nesting(c)) return;
    parse_stmt_kinds(c);
    leave_nesting(c);
}

static void parse_block(SysComp *c) {
    expect_tok(c, STOK_LBRACE, "expected '{'");
    int outer_local_count = c->local_count;
    while (c->cur.kind != STOK_RBRACE && c->cur.kind != STOK_EOF && !c->err) {
        parse_stmt(c);
    }
    expect_tok(c, STOK_RBRACE, "expected '}'");
    /* Names end with their block. Slots are not reused, so stage1 stays byte-identical
     * to what the self-hosted compiler.lat emits. */
    for (int i = outer_local_count; i < c->local_count; i++) c->locals[i].name[0] = '\0';
}

static bool is_sys_intrinsic(const char *name) {
    static const char *const NAMES[] = { "load8", "load32", "load64", "store8", "store32", "store64" };
    for (size_t i = 0; i < sizeof(NAMES) / sizeof(NAMES[0]); i++) {
        if (strcmp(NAMES[i], name) == 0) return true;
    }
    return false;
}

static void parse_fn(SysComp *c) {
    char name[64];
    copy_ident(name, c->cur.text);
    /* Calls may precede the definition, so the intrinsic cannot be overridden here */
    if (is_sys_intrinsic(name)) { sys_error(c, "build-sys cannot redefine a memory intrinsic"); return; }
    expect_tok(c, STOK_IDENT, "expected function name");
    expect_tok(c, STOK_LPAREN, "expected '('");

    /* Earlier calls registered the name as extern; a defined one is a duplicate */
    int fidx = find_or_add_func(c, name, true);
    if (c->funcs[fidx].size != 0) { sys_error(c, "duplicate function definition"); return; }
    c->funcs[fidx].is_extern = false;
    c->funcs[fidx].offset = c->text_len;

    c->local_count = 0;
    c->push_depth = 0;

    int param_count = 0;
    while (c->cur.kind != STOK_RPAREN && c->cur.kind != STOK_EOF && !c->err) {
        if (find_local(c, c->cur.text) >= 0) { sys_error(c, "duplicate parameter name"); return; }
        add_local(c, c->cur.text);
        param_count++;
        expect_tok(c, STOK_IDENT, "expected param name");
        if (c->cur.kind == STOK_COMMA) next_tok(c);
    }
    expect_tok(c, STOK_RPAREN, "expected ')'");
    c->param_counts[fidx] = param_count;

    /* Prologue: push rbp; mov rbp, rsp; sub rsp, <frame_size> */
    emit_b(c, 0x55);
    add_unwind_op(c, LAT_UNWIND_PUSH, 5 /* rbp */);
    emit_b(c, 0x48); emit_b(c, 0x89); emit_b(c, 0xE5);
    add_unwind_op(c, LAT_UNWIND_SET_FRAME, 5 /* rbp */);
    /* sub rsp, frame: no unwind op, the CFA is rbp-based from here on */
    emit_b(c, 0x48); emit_b(c, 0x81); emit_b(c, 0xEC);
    size_t frame_patch = c->text_len;
    emit_u32(c, 0);

    /* Spill register parameters [0..5] and copy stack parameters [6..] into local slots [rbp - (i+1)*8] */
    for (int i = 0; i < param_count; i++) {
        int32_t off = -((i + 1) * 8);
        if (i == 0) { emit_b(c, 0x48); emit_b(c, 0x89); emit_b(c, 0xBD); emit_u32(c, (uint32_t)off); }
        else if (i == 1) { emit_b(c, 0x48); emit_b(c, 0x89); emit_b(c, 0xB5); emit_u32(c, (uint32_t)off); }
        else if (i == 2) { emit_b(c, 0x48); emit_b(c, 0x89); emit_b(c, 0x95); emit_u32(c, (uint32_t)off); }
        else if (i == 3) { emit_b(c, 0x48); emit_b(c, 0x89); emit_b(c, 0x8D); emit_u32(c, (uint32_t)off); }
        else if (i == 4) { emit_b(c, 0x4C); emit_b(c, 0x89); emit_b(c, 0x85); emit_u32(c, (uint32_t)off); }
        else if (i == 5) { emit_b(c, 0x4C); emit_b(c, 0x89); emit_b(c, 0x8D); emit_u32(c, (uint32_t)off); }
        else {
            int32_t src_off = 16 + (i - 6) * 8;
            emit_b(c, 0x48); emit_b(c, 0x8B); emit_b(c, 0x85); emit_u32(c, (uint32_t)src_off); /* mov rax, [rbp+src_off] */
            emit_b(c, 0x48); emit_b(c, 0x89); emit_b(c, 0x85); emit_u32(c, (uint32_t)off);     /* mov [rbp+off], rax */
        }
    }

    parse_block(c);

    /* Default return 0 */
    emit_b(c, 0x31); emit_b(c, 0xC0);
    emit_epilogue(c);

    int32_t frame_sz = ((c->local_count * 8) + 15) & ~15;
    patch_i32(c, frame_patch, frame_sz);

    c->funcs[fidx].size = c->text_len - c->funcs[fidx].offset;
}

static void check_call_arity(SysComp *c) {
    for (int i = 0; i < c->call_count && !c->err; i++) {
        const SysCall *call = &c->calls[i];
        const LatElfFunc *fn = &c->funcs[call->fidx];
        if (!fn->is_extern && call->nargs != c->param_counts[call->fidx]) {
            fprintf(stderr, "sys-compile:%d: error: function '%s' takes %d argument(s), got %d\n",
                    call->line, fn->name, c->param_counts[call->fidx], call->nargs);
            c->err = true;
        }
    }
}

bool lat_compile_sys_file(const char *in_path, const char *out_obj_path) {
    char *src = lat_read_source_file(in_path);
    if (!src) return false;

    SysComp *c = (SysComp *)calloc(1, sizeof(SysComp));
    c->src = src;
    c->line = 1;
    next_tok(c);

    while (c->cur.kind != STOK_EOF && !c->err) {
        if (accept_kw(c, "const")) {
            char cname[64];
            copy_ident(cname, c->cur.text);
            expect_tok(c, STOK_IDENT, "expected const name");
            expect_tok(c, STOK_EQ, "expected '='");
            bool neg = false;
            if (c->cur.kind == STOK_MINUS) { neg = true; next_tok(c); }
            uint64_t uval = (uint64_t)c->cur.ival;
            expect_tok(c, STOK_INT, "expected integer constant");
            if (c->err) break;
            /* Negate in unsigned arithmetic so -INT64_MIN is not signed-overflow UB */
            if (neg && uval > (uint64_t)INT64_MAX + 1ULL) {
                sys_error(c, "negative integer constant out of 64-bit signed range");
                break;
            }
            int64_t val = neg ? (int64_t)(0ULL - uval) : (int64_t)uval;
            if (c->const_count >= SYS_MAX_CONSTS) { sys_error(c, "too many constants"); break; }
            memcpy(c->consts[c->const_count].name, cname, 64);
            c->consts[c->const_count].val = val;
            c->const_count++;
        } else if (accept_kw(c, "extern")) {
            if (!accept_kw(c, "fn")) { sys_error(c, "expected 'fn' after 'extern'"); break; }
            find_or_add_func(c, c->cur.text, true);
            expect_tok(c, STOK_IDENT, "expected extern fn name");
            expect_tok(c, STOK_LPAREN, "expected '('");
            while (c->cur.kind != STOK_RPAREN && c->cur.kind != STOK_EOF) {
                next_tok(c);
            }
            expect_tok(c, STOK_RPAREN, "expected ')'");
            /* Bootstrap objects only call libc under its own names */
            if (c->cur.kind == STOK_IDENT && strcmp(c->cur.text, "link") == 0) {
                sys_error(c, "link names on extern fn are not supported by build-sys (use 'lattice compile')");
                break;
            }
        } else if (accept_kw(c, "fn")) {
            parse_fn(c);
        } else {
            sys_error(c, "expected 'const', 'extern fn', or 'fn'");
            break;
        }
    }

    if (!c->err) check_call_arity(c);

    bool ok = false;
    if (!c->err) {
        LatElfObject obj;
        memset(&obj, 0, sizeof(obj));
        obj.text = c->text;
        obj.text_size = c->text_len;
        obj.rodata = c->rodata;
        obj.rodata_size = c->rodata_len;
        obj.bss_size = 0;
        obj.funcs = c->funcs;
        obj.func_count = c->func_count;
        obj.relocs = c->relocs;
        obj.reloc_count = c->reloc_count;
        obj.unwind_tables = true;
        obj.unwind_ops = c->unwind_ops;
        obj.unwind_op_count = c->unwind_op_count;
        ok = lat_write_elf64_multi(out_obj_path, &obj);
        if (ok) {
            printf("Built ELF64 systems object %s (%d funcs, %zu bytes .text, %zu bytes .rodata, %d relocs)\n",
                   out_obj_path, c->func_count, c->text_len, c->rodata_len, c->reloc_count);
        }
    }

    free(c->text);
    free(c->rodata);
    free(c->unwind_ops);
    free(c);
    free(src);
    return ok;
}
