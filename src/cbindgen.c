#include "ssa_opt.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * Lightweight C Header Binding Generator (`lattice bindgen <header.h> -o <out.lat>`)
 *
 * Scans C function prototypes (`ret_type func_name(arg_type arg, ...);`) and
 * emits typed Lattice `extern fn` declarations with exact f32/f64/i64/ptr ABI types
 * and width-specific integer returns (i32/u32/i16/u16/i8/u8/bool). Prototypes that
 * Lattice cannot call correctly are skipped with a warning comment.
 *
 * Typedef names are resolved from the header's own `typedef` declarations (in
 * declaration order, so typedef chains work) and from a table of common libc/POSIX
 * typedefs. Enum typedefs map to i32: enumeration constants have type int, and for
 * every value that fits in int, GCC/Clang's choice of `unsigned int` as the
 * underlying type has the same bits, so i32 is exact except for enums with
 * constants above INT_MAX. Struct/union typedefs are still skipped when passed by
 * value; pointers to anything are `ptr`.
 */

#define BG_MAX_TYPEDEFS 1024

/* A typedef declared in the header: either a Lattice ABI type or why it has none */
typedef struct {
    char name[64];
    const char *lat;  /* NULL: not callable by value, see why */
    char why[96];
} BgTypedef;

typedef struct {
    BgTypedef items[BG_MAX_TYPEDEFS];
    int count;
} BgTypedefs;

static const BgTypedef *find_header_typedef(const BgTypedefs *tds, const char *name) {
    if (!tds) return NULL;
    /* Latest declaration wins (a C redefinition must be compatible anyway) */
    for (int i = tds->count - 1; i >= 0; i--) {
        if (strcmp(tds->items[i].name, name) == 0) return &tds->items[i];
    }
    return NULL;
}

/* Split a C type spelling into identifier words, dropping qualifiers and storage
 * classes that do not affect the ABI. Returns the word count (at most max_words). */
static int c_type_words(const char *t, char words[][64], int max_words) {
    static const char *const ignored[] = {
        "const", "volatile", "extern", "static", "inline", "register",
        "restrict", "__restrict", "__restrict__", "__inline", "__inline__",
    };
    int n = 0;
    const char *p = t;
    while (*p && n < max_words) {
        if (!(isalnum((unsigned char)*p) || *p == '_')) { p++; continue; }
        const char *w = p;
        while (isalnum((unsigned char)*p) || *p == '_') p++;
        size_t len = (size_t)(p - w);
        if (len >= 64) len = 63;
        char word[64];
        memcpy(word, w, len);
        word[len] = '\0';
        bool skip = false;
        for (size_t i = 0; i < sizeof(ignored) / sizeof(ignored[0]); i++) {
            if (strcmp(word, ignored[i]) == 0) { skip = true; break; }
        }
        if (!skip) memcpy(words[n++], word, len + 1);
    }
    return n;
}

static bool is_c_builtin_type_word(const char *w) {
    static const char *const builtin[] = {
        "void", "char", "short", "int", "long", "float", "double",
        "signed", "unsigned", "_Bool", "bool",
    };
    for (size_t i = 0; i < sizeof(builtin) / sizeof(builtin[0]); i++) {
        if (strcmp(w, builtin[i]) == 0) return true;
    }
    return false;
}

static bool has_word(char words[][64], int n, const char *w) {
    for (int i = 0; i < n; i++) {
        if (strcmp(words[i], w) == 0) return true;
    }
    return false;
}

/* Fixed-width, libc and POSIX typedefs (x86-64 SysV / LP64 widths). Lattice has
 * no u64 return type; 64-bit unsigned values read the same bits as i64. */
static const char *map_c_typedef(const char *name) {
    static const struct { const char *c; const char *lat; } table[] = {
        { "int8_t", "i8" },   { "uint8_t", "u8" },
        { "int16_t", "i16" }, { "uint16_t", "u16" },
        { "int32_t", "i32" }, { "uint32_t", "u32" },
        { "int64_t", "i64" }, { "uint64_t", "i64" },
        { "size_t", "i64" },  { "ssize_t", "i64" },  { "ptrdiff_t", "i64" },
        { "intptr_t", "i64" }, { "uintptr_t", "i64" },
        { "intmax_t", "i64" }, { "uintmax_t", "i64" },
        { "off_t", "i64" },   { "off64_t", "i64" },  { "time_t", "i64" },
        { "clock_t", "i64" }, { "suseconds_t", "i64" },
        { "dev_t", "i64" },   { "ino_t", "i64" },    { "nlink_t", "i64" },
        { "blksize_t", "i64" }, { "blkcnt_t", "i64" },
        { "pid_t", "i32" },   { "id_t", "u32" },     { "uid_t", "u32" },
        { "gid_t", "u32" },   { "mode_t", "u32" },   { "socklen_t", "u32" },
        { "sa_family_t", "u16" }, { "sig_atomic_t", "i32" },
        { "wchar_t", "i32" }, { "wint_t", "u32" },
        { "char16_t", "u16" }, { "char32_t", "u32" },
    };
    for (size_t i = 0; i < sizeof(table) / sizeof(table[0]); i++) {
        if (strcmp(name, table[i].c) == 0) return table[i].lat;
    }
    return NULL;
}

/*
 * Map a C return or parameter type to its Lattice ABI type, or return NULL and set
 * *why when Lattice cannot express it (struct/union by value, long double, or an
 * unknown typedef that might be a struct).
 *
 * Integer returns keep their width (`i32`, `u16`, `bool`, ...) so the compiler
 * sign/zero-extends rax after the call: the ABI leaves the bits above the C type
 * undefined (an `int` -1 would otherwise read as 4294967295). Integer parameters
 * stay `i64`: Lattice always passes a fully defined 64-bit value.
 */
static const char *map_c_type(const char *t, bool is_return, const BgTypedefs *tds,
                              char *why, size_t why_cap) {
    if (strchr(t, '*') || strchr(t, '[')) return "ptr";
    char words[16][64];
    int n = c_type_words(t, words, 16);
    /* A parameter's trailing non-type word is its name (`int count`, `size_t n`) */
    if (!is_return && n >= 2 && !is_c_builtin_type_word(words[n - 1])) n--;
    if (n == 0) { snprintf(why, why_cap, "missing type"); return NULL; }

    if (has_word(words, n, "struct") || has_word(words, n, "union")) {
        snprintf(why, why_cap, "struct/union passed by value");
        return NULL;
    }
    if (has_word(words, n, "enum")) return is_return ? "i32" : "i64";
    if (has_word(words, n, "long") && has_word(words, n, "double")) {
        snprintf(why, why_cap, "long double is not supported");
        return NULL;
    }
    if (has_word(words, n, "double")) return "f64";
    if (has_word(words, n, "float")) return "f32";
    if (has_word(words, n, "void")) return "void";

    const char *lat = NULL;
    bool is_unsigned = has_word(words, n, "unsigned");
    if (has_word(words, n, "_Bool") || has_word(words, n, "bool")) lat = "bool";
    else if (has_word(words, n, "char")) lat = is_unsigned ? "u8" : "i8"; /* plain char is signed on x86-64 */
    else if (has_word(words, n, "short")) lat = is_unsigned ? "u16" : "i16";
    else if (has_word(words, n, "long")) lat = "i64";
    else if (has_word(words, n, "int") || is_unsigned || has_word(words, n, "signed")) lat = is_unsigned ? "u32" : "i32";
    else {
        const BgTypedef *td = find_header_typedef(tds, words[n - 1]);
        if (td && !td->lat) {
            snprintf(why, why_cap, "typedef '%.40s': %.80s", td->name, td->why);
            return NULL;
        }
        lat = td ? td->lat : map_c_typedef(words[n - 1]);
        /* Non-integer typedefs (float, double, pointers, void) pass through unchanged */
        if (lat && (strcmp(lat, "f32") == 0 || strcmp(lat, "f64") == 0 ||
                    strcmp(lat, "ptr") == 0 || strcmp(lat, "void") == 0)) {
            return lat;
        }
    }

    if (!lat) {
        snprintf(why, why_cap, "unknown type '%s' (may be a struct passed by value)", words[n - 1]);
        return NULL;
    }
    if (!is_return && strcmp(lat, "ptr") != 0) return "i64";
    return lat;
}

static void trim_ws(char *s) {
    size_t len = strlen(s);
    while (len > 0 && isspace((unsigned char)s[len - 1])) s[--len] = '\0';
    char *p = s;
    while (*p && isspace((unsigned char)*p)) p++;
    if (p != s) memmove(s, p, strlen(p) + 1);
}

static bool is_ident_char(char ch) {
    return isalnum((unsigned char)ch) || ch == '_';
}

/* Index just past the string or char literal opening at s[i]. Escapes are honoured;
 * an unterminated literal ends at the newline so one stray quote cannot eat the file. */
static size_t literal_end(const char *s, size_t i) {
    char quote = s[i++];
    while (s[i] && s[i] != quote && s[i] != '\n') {
        if (s[i] == '\\' && s[i + 1]) i++;
        i++;
    }
    return s[i] == quote ? i + 1 : i;
}

/* Index of the ')' or '}' matching the opener at s[open], skipping literals, or the
 * index of the terminating NUL when the group is unbalanced */
static size_t matching_close(const char *s, size_t open) {
    char opener = s[open], closer = opener == '(' ? ')' : '}';
    int depth = 0;
    size_t i = open;
    while (s[i]) {
        if (s[i] == '"' || s[i] == '\'') { i = literal_end(s, i); continue; }
        if (s[i] == opener) depth++;
        else if (s[i] == closer && --depth == 0) return i;
        i++;
    }
    return i;
}

/* The conditional directives that matter for finding `#if 0` regions */
typedef enum { BG_DIR_OTHER, BG_DIR_IF_ZERO, BG_DIR_IF, BG_DIR_ELSE, BG_DIR_ENDIF } BgDirective;

static BgDirective classify_directive(const char *hash) {
    const char *p = hash + 1;
    while (*p == ' ' || *p == '\t') p++;
    const char *word = p;
    while (is_ident_char(*p)) p++;
    size_t len = (size_t)(p - word);
    if (len == 2 && strncmp(word, "if", 2) == 0) {
        while (*p == ' ' || *p == '\t') p++;
        return (p[0] == '0' && !is_ident_char(p[1])) ? BG_DIR_IF_ZERO : BG_DIR_IF;
    }
    if ((len == 5 && strncmp(word, "ifdef", 5) == 0) || (len == 6 && strncmp(word, "ifndef", 6) == 0)) {
        return BG_DIR_IF;
    }
    /* #elif/#elifdef are treated as live: bindgen does not evaluate conditions */
    if (len >= 4 && (strncmp(word, "else", 4) == 0 || strncmp(word, "elif", 4) == 0)) return BG_DIR_ELSE;
    if (len == 5 && strncmp(word, "endif", 5) == 0) return BG_DIR_ENDIF;
    return BG_DIR_OTHER;
}

/*
 * Copy src with comments, preprocessor lines (including '\'-continued macro bodies)
 * and `#if 0` regions blanked out. Newlines are kept and literals are copied verbatim,
 * so a comment opener inside a string does not start a comment.
 */
static char *strip_comments_and_directives(const char *src) {
    size_t len = strlen(src);
    char *out = (char *)malloc(len + 1);
    if (!out) return NULL;
    bool line_start = true;
    int disabled_depth = 0;  /* > 0 inside an `#if 0` group (counts nested #ifs) */
    size_t i = 0;
    while (i < len) {
        if (src[i] == '/' && src[i + 1] == '*') {
            out[i++] = ' '; out[i++] = ' ';
            while (i < len && !(src[i] == '*' && src[i + 1] == '/')) {
                out[i] = src[i] == '\n' ? '\n' : ' ';
                i++;
            }
            if (i < len) { out[i++] = ' '; out[i++] = ' '; }
            continue;
        }
        if ((src[i] == '/' && src[i + 1] == '/') || (line_start && src[i] == '#')) {
            if (src[i] == '#') {
                BgDirective dir = classify_directive(src + i);
                if (disabled_depth > 0) {
                    if (dir == BG_DIR_IF || dir == BG_DIR_IF_ZERO) disabled_depth++;
                    else if (dir == BG_DIR_ENDIF) disabled_depth--;
                    else if (dir == BG_DIR_ELSE && disabled_depth == 1) disabled_depth = 0;
                } else if (dir == BG_DIR_IF_ZERO) {
                    disabled_depth = 1;
                }
            }
            /* Line comment or directive: blank to end of line, honouring '\' continuations */
            while (i < len && src[i] != '\n') {
                if (src[i] == '\\' && src[i + 1] == '\n') { out[i++] = ' '; out[i++] = '\n'; continue; }
                out[i++] = ' ';
            }
            continue;
        }
        if (disabled_depth == 0 && (src[i] == '"' || src[i] == '\'')) {
            size_t end = literal_end(src, i);
            memcpy(out + i, src + i, end - i);
            i = end;
            line_start = false;
            continue;
        }
        out[i] = (disabled_depth > 0 && src[i] != '\n') ? ' ' : src[i];
        if (src[i] == '\n') line_start = true;
        else if (!isspace((unsigned char)src[i])) line_start = false;
        i++;
    }
    out[len] = '\0';
    return out;
}

/* Last identifier in s (a declarator's name), or "" */
static void last_identifier(const char *s, char *out, size_t cap) {
    out[0] = '\0';
    const char *end = s + strlen(s);
    while (end > s && !is_ident_char(end[-1])) end--;
    const char *start = end;
    while (start > s && is_ident_char(start[-1])) start--;
    if (start == end || isdigit((unsigned char)*start)) return;
    snprintf(out, cap, "%.*s", (int)(end - start), start);
}

/* Byte offset just past the last identifier in s (where its declarator suffix starts) */
static size_t after_last_identifier(const char *s) {
    size_t end = strlen(s);
    while (end > 0 && !is_ident_char(s[end - 1])) end--;
    return end;
}

static void add_typedef(BgTypedefs *tds, const char *name, const char *lat, const char *why) {
    if (tds->count >= BG_MAX_TYPEDEFS || name[0] == '\0') return;
    BgTypedef *td = &tds->items[tds->count++];
    snprintf(td->name, sizeof(td->name), "%s", name);
    td->lat = lat;
    snprintf(td->why, sizeof(td->why), "%s", why ? why : "");
}

static bool is_pointer_qualifier(const char *word, size_t len) {
    static const char *const qualifiers[] = {
        "const", "volatile", "restrict", "__restrict", "__restrict__",
    };
    for (size_t i = 0; i < sizeof(qualifiers) / sizeof(qualifiers[0]); i++) {
        if (strlen(qualifiers[i]) == len && strncmp(word, qualifiers[i], len) == 0) return true;
    }
    return false;
}

/*
 * `typedef int (*cb_t)(int);` -> cb_t is a pointer. The first parenthesized group is
 * a pointer declarator only when it contains a '*' and is itself followed by a
 * parameter list or array dimension. Otherwise it is the parameter list of a plain
 * function type (`typedef void fn_t(void *ctx);`), which is only usable through a
 * pointer, so it is not recorded.
 */
static void add_function_pointer_typedef(BgTypedefs *tds, const char *decl) {
    size_t open = (size_t)(strchr(decl, '(') - decl);
    size_t close = matching_close(decl, open);
    if (decl[close] != ')') return;
    const char *after = decl + close + 1;
    while (isspace((unsigned char)*after)) after++;
    if (*after != '(' && *after != '[') return;

    const char *last_star = NULL;
    for (size_t i = open + 1; i < close; i++) {
        if (decl[i] == '*') last_star = decl + i;
    }
    if (!last_star) return;

    /* The name follows the last star, after any qualifiers: `(*const cb_t)` */
    const char *p = last_star + 1;
    for (;;) {
        while (isspace((unsigned char)*p)) p++;
        size_t len = 0;
        while (is_ident_char(p[len])) len++;
        if (len == 0 || !is_pointer_qualifier(p, len)) break;
        p += len;
    }
    char name[64];
    size_t n = 0;
    while (is_ident_char(p[n]) && n < sizeof(name) - 1) { name[n] = p[n]; n++; }
    name[n] = '\0';
    if (isdigit((unsigned char)name[0])) return;
    add_typedef(tds, name, "ptr", NULL);
}

/* A declarator's name: its last identifier before any array dimension, so
 * `buf[16]` names `buf` and `mat[N]` names `mat`, not `N` */
static void declarator_name(const char *declarator, char *out, size_t cap) {
    char head[512];
    size_t len = strcspn(declarator, "[");
    snprintf(head, sizeof(head), "%.*s", (int)len, declarator);
    last_identifier(head, out, cap);
}

/*
 * Record one `typedef <base> <declarator>[, <declarator>...]` (the text between the
 * `typedef` keyword and its ';'). Brace bodies have already been removed, so
 * `typedef enum {...} Color` arrives as "enum Color".
 */
static void add_typedef_decl(BgTypedefs *tds, char *decl) {
    if (strchr(decl, '(')) { add_function_pointer_typedef(tds, decl); return; }

    /* Split declarators at commas; the first one is preceded by the base type */
    char *decls[16];
    int decl_count = 0;
    for (char *tok = strtok(decl, ","); tok && decl_count < 16; tok = strtok(NULL, ",")) {
        decls[decl_count++] = tok;
    }
    if (decl_count == 0) return;

    /* Base type = first declarator's text before its pointer stars and name (array
     * dimensions cut off first so the name, not the dimension, is found) */
    char base[512];
    snprintf(base, sizeof(base), "%.*s", (int)strcspn(decls[0], "["), decls[0]);
    size_t name_end = after_last_identifier(base);
    size_t base_end = name_end;
    while (base_end > 0 && is_ident_char(base[base_end - 1])) base_end--;
    while (base_end > 0 && (base[base_end - 1] == '*' || isspace((unsigned char)base[base_end - 1]))) base_end--;
    base[base_end] = '\0';

    char why[160] = "";
    const char *base_lat = map_c_type(base, true, tds, why, sizeof(why));
    for (int i = 0; i < decl_count; i++) {
        char name[64];
        declarator_name(decls[i], name, sizeof(name));
        const char *declarator = i == 0 ? decls[0] + base_end : decls[i];
        /* Pointers, and arrays (which decay to pointers as parameters), are `ptr` */
        if (strchr(declarator, '*') || strchr(declarator, '[')) add_typedef(tds, name, "ptr", NULL);
        else add_typedef(tds, name, base_lat, why);
    }
}

/* Collect every typedef in the stripped header text, in order */
static void scan_header_typedefs(const char *clean, BgTypedefs *tds) {
    size_t len = strlen(clean);
    for (size_t i = 0; i + 7 <= len; i++) {
        bool at_word = (i == 0 || !is_ident_char(clean[i - 1]));
        if (!at_word || strncmp(clean + i, "typedef", 7) != 0 || is_ident_char(clean[i + 7])) continue;
        /* Gather the declaration up to its ';', dropping brace bodies (enum/struct members) */
        char decl[512];
        size_t dn = 0;
        int depth = 0;
        size_t j = i + 7;
        for (; j < len; j++) {
            char ch = clean[j];
            if (ch == '{') { depth++; continue; }
            if (ch == '}') { if (depth > 0) depth--; continue; }
            if (depth > 0) continue;
            if (ch == ';') break;
            if (dn < sizeof(decl) - 1) decl[dn++] = isspace((unsigned char)ch) ? ' ' : ch;
        }
        decl[dn] = '\0';
        add_typedef_decl(tds, decl);
        i = j;
    }
}

static char *read_whole_file(FILE *f) {
    size_t cap = 8192, n = 0;
    char *buf = (char *)malloc(cap);
    if (!buf) return NULL;
    size_t got;
    while ((got = fread(buf + n, 1, cap - n - 1, f)) > 0) {
        n += got;
        if (n + 1 == cap) {
            cap *= 2;
            char *nb = (char *)realloc(buf, cap);
            if (!nb) { free(buf); return NULL; }
            buf = nb;
        }
    }
    buf[n] = '\0';
    return buf;
}


/* Longest top-level declaration (whitespace collapsed) that bindgen will parse */
#define BG_MAX_DECL 4096

/* Where bindings are written, and how many were emitted or skipped */
typedef struct {
    FILE *out;
    const BgTypedefs *tds;
    int count;
    int skipped;
} BgEmitter;

static void emit_skip(BgEmitter *em, const char *fname, const char *why) {
    fprintf(em->out, "# bindgen: skipped %s: %s\n", fname, why);
    fprintf(stderr, "[lattice bindgen] warning: skipped %s: %s\n", fname, why);
    em->skipped++;
}

static bool is_attribute_keyword(const char *word, size_t len) {
    static const char *const keywords[] = { "__attribute__", "__attribute", "__declspec" };
    for (size_t i = 0; i < sizeof(keywords) / sizeof(keywords[0]); i++) {
        if (strlen(keywords[i]) == len && strncmp(word, keywords[i], len) == 0) return true;
    }
    return false;
}

/* Blank out `__attribute__((...))` and `__declspec(...)` wherever they appear, so a
 * leading attribute's parenthesis is not mistaken for the parameter list */
static void blank_attributes(char *decl) {
    size_t i = 0;
    while (decl[i]) {
        if (!is_ident_char(decl[i])) { i++; continue; }
        size_t len = 0;
        while (is_ident_char(decl[i + len])) len++;
        if (!is_attribute_keyword(decl + i, len)) { i += len; continue; }
        size_t args = i + len;
        while (isspace((unsigned char)decl[args])) args++;
        size_t stop = i + len;
        if (decl[args] == '(') {
            size_t close = matching_close(decl, args);
            stop = decl[close] ? close + 1 : close;
        }
        memset(decl + i, ' ', stop - i);
        i = stop;
    }
}

/* Does the statement text end with the linkage specification `marker` (`extern "C"`)? */
static bool ends_with_linkage(const char *s, const char *marker) {
    size_t len = strlen(s), mlen = strlen(marker);
    if (len < mlen || strcmp(s + len - mlen, marker) != 0) return false;
    return len == mlen || !is_ident_char(s[len - mlen - 1]);
}

/*
 * Append the Lattice parameters for a C parameter list (the text between the
 * parentheses) to decl. Returns false with *why set when a parameter cannot be passed.
 */
static bool append_params(char *params, const BgTypedefs *tds, char *decl, size_t cap,
                          size_t *dlen, char *why, size_t why_cap) {
    int p_idx = 0;
    char *cur = params;
    while (*cur && *dlen < cap) {
        /* Split on top-level commas only so function-pointer params stay intact */
        int pdepth = 0;
        char *q = cur;
        while (*q) {
            if (*q == '(') pdepth++;
            else if (*q == ')' && pdepth > 0) pdepth--;
            else if (*q == ',' && pdepth == 0) break;
            q++;
        }
        bool is_last = *q == '\0';
        *q = '\0';
        char *tok = cur;
        trim_ws(tok);
        const char *sep = p_idx > 0 ? ", " : "";
        if (strcmp(tok, "...") == 0) {
            *dlen += (size_t)snprintf(decl + *dlen, cap - *dlen, "%s...", sep);
        } else {
            const char *pt = map_c_type(tok, false, tds, why, why_cap);
            if (!pt) return false;
            if (strcmp(pt, "void") == 0) {
                /* `(void)`, or `(VOID)` via `typedef void VOID;`, is an empty list */
                if (p_idx == 0 && is_last) return true;
                snprintf(why, why_cap, "void parameter");
                return false;
            }
            *dlen += (size_t)snprintf(decl + *dlen, cap - *dlen, "%sa%d: %s", sep, p_idx, pt);
        }
        p_idx++;
        if (is_last) break;
        cur = q + 1;
    }
    return true;
}

/* Bind one top-level declaration (text before its ';') if it is a function prototype */
static void bind_declaration(char *stmt, BgEmitter *em) {
    /* `extern "C" int f(int);` declares a plain C function; `extern "C++"` ones are
     * C++-only overloads (glibc's const-correct strchr) with no C symbol of their own */
    if (strncmp(stmt, "extern \"C++\"", 12) == 0) return;
    if (strncmp(stmt, "extern \"C\" ", 11) == 0) memset(stmt, ' ', 10);
    trim_ws(stmt);
    if (strncmp(stmt, "typedef", 7) == 0 && !is_ident_char(stmt[7])) return;
    blank_attributes(stmt);

    char *lp = strchr(stmt, '(');
    if (!lp) return; /* a variable, not a function */
    char *rp = stmt + matching_close(stmt, (size_t)(lp - stmt));
    if (*rp != ')') return;
    /* Text after the matching ')' is attributes or macros (`__THROW`, `__nonnull ((1, 2))`,
     * `__wur`), which do not change the ABI and are ignored */

    /* Extract function name right before '(' */
    char prefix[BG_MAX_DECL];
    snprintf(prefix, sizeof(prefix), "%.*s", (int)(lp - stmt), stmt);
    trim_ws(prefix);

    /* Last identifier token in prefix is the function name */
    char *end = prefix + strlen(prefix);
    char *name_start = end;
    while (name_start > prefix && is_ident_char(name_start[-1])) name_start--;
    if (name_start == end || !isalpha((unsigned char)*name_start)) return;
    char fname[128];
    snprintf(fname, sizeof(fname), "%.127s", name_start);
    *name_start = '\0';
    trim_ws(prefix);
    if (prefix[0] == '\0') return;

    char why[160] = "";
    const char *ret_t = map_c_type(prefix, true, em->tds, why, sizeof(why));

    char params[BG_MAX_DECL];
    snprintf(params, sizeof(params), "%.*s", (int)(rp - (lp + 1)), lp + 1);
    trim_ws(params);

    /* Build the parameter list first so an unsupported parameter skips the whole fn */
    char decl[1024];
    size_t dlen = (size_t)snprintf(decl, sizeof(decl), "extern fn %s(", fname);
    if (ret_t && !append_params(params, em->tds, decl, sizeof(decl), &dlen, why, sizeof(why))) {
        ret_t = NULL;
    }
    if (!ret_t) { emit_skip(em, fname, why); return; }
    if (dlen >= sizeof(decl)) { emit_skip(em, fname, "prototype too long"); return; }
    if (strcmp(ret_t, "void") == 0) fprintf(em->out, "%s)\n", decl);
    else fprintf(em->out, "%s) -> %s\n", decl, ret_t);
    em->count++;
}

/*
 * Split the stripped header into top-level declarations (the text before each ';',
 * whitespace collapsed so multi-line prototypes read as one) and bind each one.
 * Brace groups are never prototypes: `extern "C" { ... }` only wraps declarations,
 * an inline function body or a skipped `extern "C++" { ... }` block ends its
 * statement, and a struct/enum/union body or an initializer discards the rest of
 * its statement up to the ';'.
 */
static void scan_header_prototypes(const char *clean, BgEmitter *em) {
    char stmt[BG_MAX_DECL];
    size_t sn = 0;
    bool discard = false;  /* the statement has a non-function brace body */
    bool overflow = false;
    size_t i = 0;
    while (clean[i]) {
        char ch = clean[i];
        if (ch == '{') {
            stmt[sn] = '\0';
            trim_ws(stmt);
            if (ends_with_linkage(stmt, "extern \"C\"")) {
                sn = 0; discard = false; overflow = false;
                i++;
                continue;
            }
            /* `int f(int x) __THROW {` is a function body; `struct S {` and `= {` are not */
            bool is_cxx_block = ends_with_linkage(stmt, "extern \"C++\"");
            blank_attributes(stmt);
            bool is_function_body = strchr(stmt, '(') && !strchr(stmt, '=');
            i = matching_close(clean, i);
            if (clean[i]) i++;
            if (is_function_body || is_cxx_block) { sn = 0; discard = false; overflow = false; }
            else discard = true;
            continue;
        }
        if (ch == '}') { /* closes an `extern "C" {` wrapper */
            sn = 0; discard = false; overflow = false;
            i++;
            continue;
        }
        if (ch == ';') {
            stmt[sn] = '\0';
            if (overflow && strchr(stmt, '(')) {
                char start[64];
                snprintf(start, sizeof(start), "declaration '%.32s...'", stmt);
                emit_skip(em, start, "declaration too long");
            } else if (!overflow && !discard) {
                bind_declaration(stmt, em);
            }
            sn = 0; discard = false; overflow = false;
            i++;
            continue;
        }
        /* Copy literals whole so a ';' or brace inside one does not split the statement */
        size_t next = (ch == '"' || ch == '\'') ? literal_end(clean, i) : i + 1;
        for (; i < next; i++) {
            char c = isspace((unsigned char)clean[i]) ? ' ' : clean[i];
            if (c == ' ' && (sn == 0 || stmt[sn - 1] == ' ')) continue;
            if (sn < sizeof(stmt) - 1) stmt[sn++] = c;
            else overflow = true;
        }
    }
}

int lat_cmd_bindgen(const char *header_path, const char *out_path) {
    FILE *in = fopen(header_path, "rb");
    if (!in) {
        fprintf(stderr, "bindgen error: cannot open '%s'\n", header_path);
        return 1;
    }
    BgTypedefs *tds = (BgTypedefs *)calloc(1, sizeof(BgTypedefs));
    char *header_src = read_whole_file(in);
    fclose(in);
    /* Both scans read the stripped text, so comments, macro bodies and `#if 0`
     * regions never produce typedefs or bindings */
    char *clean = header_src ? strip_comments_and_directives(header_src) : NULL;
    free(header_src);
    if (!tds || !clean) {
        free(tds); free(clean);
        fprintf(stderr, "bindgen error: out of memory reading '%s'\n", header_path);
        return 1;
    }
    scan_header_typedefs(clean, tds);

    FILE *out = out_path ? fopen(out_path, "wb") : stdout;
    if (!out) {
        free(tds); free(clean);
        fprintf(stderr, "bindgen error: cannot write '%s'\n", out_path);
        return 1;
    }

    fprintf(out, "# Auto-generated Lattice C-ABI bindings from %s\n\n", header_path);
    BgEmitter em = { out, tds, 0, 0 };
    scan_header_prototypes(clean, &em);

    free(clean);
    free(tds);
    if (out_path) fclose(out);
    fprintf(stderr, "[lattice bindgen] Generated %d typed extern fn bindings (%d skipped) from %s%s%s\n",
            em.count, em.skipped, header_path, out_path ? " -> " : "", out_path ? out_path : "");
    return 0;
}
