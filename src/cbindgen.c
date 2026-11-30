#define _GNU_SOURCE /* fork/exec/pipe, realpath */
#include "lattice_sys.h"
#include "file_io.h"

#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

/*
 * Lightweight C Header Binding Generator (`lattice bindgen <header.h> -o <out.lats>`)
 *
 * Scans C function prototypes (`ret_type func_name(arg_type arg, ...);`) and
 * emits typed Lattice `extern fn` declarations with exact f32/f64/i64/ptr ABI types
 * and width-specific integer returns (i32/u32/i16/u16/i8/u8/bool). Prototypes that
 * Lattice cannot call correctly are skipped with a warning comment.
 *
 * The header is first run through the C preprocessor (`$CC -E`, default `cc`), so
 * macros (`SDLCALL`, glibc's `__MATHCALL`), conditionals and typedefs from included
 * headers are resolved the way a C compiler sees them. Only declarations from the
 * header's own library are bound (keep_lines_in_scope), so `SDL3/SDL.h` binds SDL but
 * not the libc headers it includes, and `zlib.h` does not bind unistd.h. Without a preprocessor (or with --no-cpp) the raw
 * header text is scanned instead.
 *
 * Typedef names are resolved from the `typedef` declarations seen (in declaration
 * order, so typedef chains work) and from a table of common libc/POSIX typedefs.
 * Enum return types use the enum's underlying type as GCC/Clang choose it (see
 * enum_underlying_type): a C23 fixed type (`enum E : uint8_t`), else the smallest type
 * for `packed` enums, else unsigned int without negative enumerators, int with them,
 * and 64 bits when the values need it. Struct/union typedefs are still skipped when
 * passed by value; pointers to anything are `ptr`.
 *
 * Target ABI (--target): x86-64 System V LP64 for linux (default) and macos; win64 is
 * LLP64, so `long`/`unsigned long` are 32 bits and `wchar_t` is 16. The preprocessor
 * runs for the same target (find_preprocessor), so the target's own headers decide
 * typedefs and asm labels. Enums follow GCC's rules on every target (MSVC always uses
 * int; the two agree for enums whose values fit in an int).
 */

#define BG_MAX_TYPEDEFS 16384 /* preprocessed system headers declare thousands */

/* A typedef declared in the header: either a Lattice ABI type or why it has none */
typedef struct {
    char name[64];
    const char *lat;  /* NULL: not callable by value, see why */
    char why[96];
} BgTypedef;

#define BG_MAX_ENUMS 8192

/* An enumeration constant and its value, for evaluating later enumerators */
typedef struct {
    char name[64];
    int64_t value;
} BgEnumConst;

/* A defined enum (by tag; "" for an anonymous one) and its underlying ABI type */
typedef struct {
    char tag[64];
    const char *lat;  /* NULL: underlying type unknown, see why */
    char why[96];
} BgEnum;

typedef struct {
    bool llp64;  /* win64: long is 32 bits, wchar_t 16 */
    BgTypedef items[BG_MAX_TYPEDEFS];
    int count;
    BgEnum enums[BG_MAX_ENUMS];
    int enum_count;
    BgEnumConst *consts;  /* every enumeration constant seen, in order */
    int const_count, const_cap;
} BgTypedefs;

static const BgTypedef *find_header_typedef(const BgTypedefs *tds, const char *name) {
    if (!tds) return NULL;
    /* Latest declaration wins (a C redefinition must be compatible anyway) */
    for (int i = tds->count - 1; i >= 0; i--) {
        if (strcmp(tds->items[i].name, name) == 0) return &tds->items[i];
    }
    return NULL;
}

static void blank_attributes(char *decl);
static bool is_attribute_keyword(const char *word, size_t len);

static const BgEnum *find_enum(const BgTypedefs *tds, const char *tag) {
    if (!tds) return NULL;
    for (int i = tds->enum_count - 1; i >= 0; i--) {
        if (strcmp(tds->enums[i].tag, tag) == 0) return &tds->enums[i];
    }
    return NULL;
}

/* Split a C type spelling into identifier words, dropping qualifiers and storage
 * classes that do not affect the ABI. Returns the word count (at most max_words). */
static int c_type_words(const char *t, char words[][64], int max_words) {
    static const char *const ignored[] = {
        "const", "volatile", "extern", "static", "inline", "register",
        "restrict", "__restrict", "__restrict__", "__inline", "__inline__",
        "__extension__", "_Atomic", "__const", "__volatile__",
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

static int count_word(char words[][64], int n, const char *w) {
    int count = 0;
    for (int i = 0; i < n; i++) count += strcmp(words[i], w) == 0;
    return count;
}

/* Common typedefs whose width differs on Windows (mingw-w64 / MSVC CRT), for headers
 * that use them without declaring them */
static const char *map_win64_typedef(const char *name) {
    static const struct { const char *c; const char *lat; } table[] = {
        { "wchar_t", "u16" }, { "wint_t", "u16" },
        { "off_t", "i32" },   { "clock_t", "i32" },
        { "ino_t", "u16" },   { "mode_t", "u16" },  { "dev_t", "u32" },
        { "pid_t", "i64" },
    };
    for (size_t i = 0; i < sizeof(table) / sizeof(table[0]); i++) {
        if (strcmp(name, table[i].c) == 0) return table[i].lat;
    }
    return NULL;
}

/* Fixed-width, libc and POSIX typedefs (x86-64 SysV / LP64 widths, with the win64
 * differences above). Lattice has no u64 return type; 64-bit unsigned values read the
 * same bits as i64. */
static const char *map_c_typedef(const char *name, const BgTypedefs *tds) {
    if (tds && tds->llp64) {
        const char *win = map_win64_typedef(name);
        if (win) return win;
    }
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
        /* SysV x86-64 va_list is a one-element array, so it is passed as a pointer */
        { "__builtin_va_list", "ptr" }, { "va_list", "ptr" }, { "__gnuc_va_list", "ptr" },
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
    if (has_word(words, n, "enum")) {
        /* Parameters are passed as full 64-bit values; returns need the underlying width */
        if (!is_return) return "i64";
        int k = 0;
        while (strcmp(words[k], "enum") != 0) k++;
        const BgEnum *en = k + 1 < n ? find_enum(tds, words[k + 1]) : NULL;
        /* An enum never defined (incomplete) gets GCC's default, int-sized */
        if (!en) return "i32";
        if (!en->lat) {
            snprintf(why, why_cap, "enum %.40s: %.80s", en->tag, en->why);
            return NULL;
        }
        return en->lat;
    }
    if (has_word(words, n, "long") && has_word(words, n, "double")) {
        snprintf(why, why_cap, "long double is not supported");
        return NULL;
    }
    if (has_word(words, n, "_Float128") || has_word(words, n, "_Float64x") || has_word(words, n, "__float128")) {
        snprintf(why, why_cap, "128-bit/extended floats are not supported");
        return NULL;
    }
    /* Checked before the words they are combined with: `double _Complex` is not a double
     * (it returns in two registers) and `unsigned __int128` is not a 32-bit unsigned */
    if (has_word(words, n, "_Complex") || has_word(words, n, "__complex__") || has_word(words, n, "__complex")) {
        snprintf(why, why_cap, "complex numbers are not supported");
        return NULL;
    }
    if (has_word(words, n, "__int128") || has_word(words, n, "__int128_t") || has_word(words, n, "__uint128_t")) {
        snprintf(why, why_cap, "128-bit integers are not supported");
        return NULL;
    }
    if (has_word(words, n, "double") || has_word(words, n, "_Float64") || has_word(words, n, "_Float32x")) return "f64";
    if (has_word(words, n, "float") || has_word(words, n, "_Float32")) return "f32";
    if (has_word(words, n, "void")) return "void";

    const char *lat = NULL;
    bool is_unsigned = has_word(words, n, "unsigned");
    if (has_word(words, n, "_Bool") || has_word(words, n, "bool")) lat = "bool";
    else if (has_word(words, n, "char")) lat = is_unsigned ? "u8" : "i8"; /* plain char is signed on x86-64 */
    else if (has_word(words, n, "short")) lat = is_unsigned ? "u16" : "i16";
    else if (has_word(words, n, "long")) {
        /* LLP64 `long` is 32 bits; `long long` is 64 everywhere */
        bool long_long = count_word(words, n, "long") >= 2;
        if (tds && tds->llp64 && !long_long) lat = is_unsigned ? "u32" : "i32";
        else lat = "i64";
    }
    else if (has_word(words, n, "int") || is_unsigned || has_word(words, n, "signed")) lat = is_unsigned ? "u32" : "i32";
    else {
        const BgTypedef *td = find_header_typedef(tds, words[n - 1]);
        if (td && !td->lat) {
            snprintf(why, why_cap, "typedef '%.40s': %.80s", td->name, td->why);
            return NULL;
        }
        lat = td ? td->lat : map_c_typedef(words[n - 1], tds);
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
static void add_one_function_pointer_typedef(BgTypedefs *tds, const char *seg) {
    const char *lp = strchr(seg, '(');
    if (!lp) return;
    size_t open = (size_t)(lp - seg);
    size_t close = matching_close(seg, open);
    if (seg[close] != ')') return;
    const char *after = seg + close + 1;
    while (isspace((unsigned char)*after)) after++;
    if (*after != '(' && *after != '[') return;

    const char *last_star = NULL;
    for (size_t i = open + 1; i < close; i++) {
        if (seg[i] == '*') last_star = seg + i;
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
    if (n == 0 || isdigit((unsigned char)name[0])) return;
    add_typedef(tds, name, "ptr", NULL);
}

static void add_function_pointer_typedef(BgTypedefs *tds, const char *decl) {
    /* Split on top-level commas to handle `typedef int (*fp1)(int), (*fp2)(int);` */
    const char *cur = decl;
    while (*cur) {
        int pdepth = 0;
        const char *q = cur;
        while (*q) {
            if (*q == '(') pdepth++;
            else if (*q == ')' && pdepth > 0) pdepth--;
            else if (*q == ',' && pdepth == 0) break;
            q++;
        }
        char seg[512];
        size_t slen = (size_t)(q - cur);
        if (slen >= sizeof(seg)) slen = sizeof(seg) - 1;
        memcpy(seg, cur, slen);
        seg[slen] = '\0';
        add_one_function_pointer_typedef(tds, seg);
        if (!*q) break;
        cur = q + 1;
    }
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
static void add_typedef_decl(BgTypedefs *tds, char *decl, const char *enum_body_lat, const char *enum_body_why) {
    blank_attributes(decl);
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
    const char *base_lat;
    if (enum_body_why) {
        /* `typedef enum { ... } Name`: the body (already evaluated) gives the type */
        base_lat = enum_body_lat;
        snprintf(why, sizeof(why), "%s", enum_body_why);
    } else {
        base_lat = map_c_type(base, true, tds, why, sizeof(why));
    }
    for (int i = 0; i < decl_count; i++) {
        char name[64];
        declarator_name(decls[i], name, sizeof(name));
        const char *declarator = i == 0 ? decls[0] + base_end : decls[i];
        /* Pointers, and arrays (which decay to pointers as parameters), are `ptr` */
        if (strchr(declarator, '*') || strchr(declarator, '[')) add_typedef(tds, name, "ptr", NULL);
        else add_typedef(tds, name, base_lat, why);
    }
}

/* ---- Enum definitions: evaluating enumerators to find the underlying type ---- */

/* Recursive-descent evaluator for enumerator values: integer and character literals,
 * earlier enumeration constants, casts to integer types, and the C operators. Anything
 * else (sizeof, function-like macros cpp did not expand) sets ok = false. */
#define BG_EXPR_MAX_DEPTH 128

typedef struct {
    const char *p;
    const BgTypedefs *tds;
    bool ok;
    int depth;
} BgExpr;

static void expr_skip_ws(BgExpr *e) {
    while (isspace((unsigned char)*e->p)) e->p++;
}

static bool expr_accept(BgExpr *e, const char *op) {
    expr_skip_ws(e);
    size_t n = strlen(op);
    if (strncmp(e->p, op, n) != 0) return false;
    /* Do not take `<` from `<<`, `&` from `&&`, `|` from `||`, `=` from `==` and so on */
    char next = e->p[n];
    if (n == 1 && (next == op[0] || next == '=') && strchr("<>&|=!", op[0])) return false;
    e->p += n;
    return true;
}

static int64_t expr_conditional(BgExpr *e);

static int64_t expr_char_literal(BgExpr *e) {
    const char *p = e->p + 1;
    if (*p == '\0') { e->ok = false; return 0; }
    int64_t v;
    if (*p == '\\') {
        p++;
        if (*p == '\0') { e->ok = false; return 0; }
        switch (*p) {
        case 'n': v = '\n'; p++; break;
        case 't': v = '\t'; p++; break;
        case 'r': v = '\r'; p++; break;
        case 'a': v = '\a'; p++; break;
        case 'b': v = '\b'; p++; break;
        case 'f': v = '\f'; p++; break;
        case 'v': v = '\v'; p++; break;
        case 'x': v = (int64_t)strtoull(p + 1, (char **)&p, 16); break;
        default:
            if (*p >= '0' && *p <= '7') {
                v = 0;
                for (int k = 0; k < 3 && *p >= '0' && *p <= '7'; k++) v = v * 8 + (*p++ - '0');
            } else {
                v = (unsigned char)*p++; /* \\ \' \" \? */
            }
        }
    } else {
        v = (unsigned char)*p++;
    }
    if (*p != '\'') { e->ok = false; return 0; }
    e->p = p + 1;
    return (int64_t)(signed char)v; /* char constants are int; plain char is signed here */
}

/* Width-truncate v as converting to the integer ABI type lat would */
static int64_t truncate_to(int64_t v, const char *lat) {
    if (strcmp(lat, "i8") == 0) return (int8_t)v;
    if (strcmp(lat, "u8") == 0 || strcmp(lat, "bool") == 0) return strcmp(lat, "bool") == 0 ? v != 0 : (uint8_t)v;
    if (strcmp(lat, "i16") == 0) return (int16_t)v;
    if (strcmp(lat, "u16") == 0) return (uint16_t)v;
    if (strcmp(lat, "i32") == 0) return (int32_t)v;
    if (strcmp(lat, "u32") == 0) return (uint32_t)v;
    return v;
}

static int64_t expr_unary(BgExpr *e);

static int64_t expr_unary_inner(BgExpr *e) {
    expr_skip_ws(e);
    if (expr_accept(e, "-")) return (int64_t)(0 - (uint64_t)expr_unary(e));
    if (expr_accept(e, "+")) return expr_unary(e);
    if (expr_accept(e, "~")) return ~expr_unary(e);
    if (expr_accept(e, "!")) return !expr_unary(e);
    if (*e->p == '(') {
        /* A cast `(unsigned char)x` or a parenthesized expression */
        const char *close = e->p + matching_close(e->p, 0);
        if (*close != ')') { e->ok = false; return 0; }
        char inner[128];
        snprintf(inner, sizeof(inner), "%.*s", (int)(close - e->p - 1), e->p + 1);
        char words[16][64], why[96];
        int n = c_type_words(inner, words, 16);
        bool is_type = n > 0 && (is_c_builtin_type_word(words[0]) || find_header_typedef(e->tds, words[0]) ||
                                 map_c_typedef(words[0], e->tds) || strcmp(words[0], "enum") == 0);
        if (is_type && !strchr(inner, '(')) {
            const char *lat = map_c_type(inner, true, e->tds, why, sizeof(why));
            e->p = close + 1;
            int64_t v = expr_unary(e);
            if (!lat || strcmp(lat, "ptr") == 0 || lat[0] == 'f') { e->ok = false; return 0; }
            return truncate_to(v, lat);
        }
        e->p++;
        int64_t v = expr_conditional(e);
        if (!expr_accept(e, ")")) e->ok = false;
        return v;
    }
    if (*e->p == '\'') return expr_char_literal(e);
    if (isdigit((unsigned char)*e->p)) {
        char *end;
        uint64_t v = strtoull(e->p, &end, 0);
        if (e->p[0] == '0' && (e->p[1] == 'b' || e->p[1] == 'B')) v = strtoull(e->p + 2, &end, 2);
        while (*end == 'u' || *end == 'U' || *end == 'l' || *end == 'L') end++;
        if (is_ident_char(*end) || *end == '.') { e->ok = false; return 0; } /* float or bad suffix */
        e->p = end;
        return (int64_t)v;
    }
    if (is_ident_char(*e->p)) {
        const char *w = e->p;
        while (is_ident_char(*e->p)) e->p++;
        size_t len = (size_t)(e->p - w);
        for (int i = e->tds->const_count - 1; i >= 0; i--) {
            if (strlen(e->tds->consts[i].name) == len && strncmp(e->tds->consts[i].name, w, len) == 0) {
                return e->tds->consts[i].value;
            }
        }
    }
    e->ok = false; /* sizeof, an unknown name, or junk */
    return 0;
}

static int64_t expr_unary(BgExpr *e) {
    /* Cap recursion depth so deeply nested expressions cannot overflow the stack */
    if (!e->ok || e->depth >= BG_EXPR_MAX_DEPTH) { e->ok = false; return 0; }
    e->depth++;
    int64_t v = expr_unary_inner(e);
    e->depth--;
    return v;
}

/* Binary operators by C precedence, lowest last; evaluated with wrapping 64-bit math */
static int64_t expr_binary(BgExpr *e, int level) {
    static const char *const ops[][5] = {
        { "*", "/", "%" }, { "+", "-" }, { "<<", ">>" }, { "<=", ">=", "<", ">" },
        { "==", "!=" }, { "&" }, { "^" }, { "|" }, { "&&" }, { "||" },
    };
    if (!e->ok || e->depth >= BG_EXPR_MAX_DEPTH) { e->ok = false; return 0; }
    if (level < 0) return expr_unary(e);
    int64_t v = expr_binary(e, level - 1);
    for (;;) {
        const char *op = NULL;
        for (int k = 0; k < 5 && ops[level][k]; k++) {
            if (expr_accept(e, ops[level][k])) { op = ops[level][k]; break; }
        }
        if (!op || !e->ok) return v;
        int64_t r = expr_binary(e, level - 1);
        uint64_t uv = (uint64_t)v, ur = (uint64_t)r;
        if ((op[0] == '/' || op[0] == '%') && r == 0) { e->ok = false; return 0; }
        if (strcmp(op, "*") == 0) v = (int64_t)(uv * ur);
        else if (strcmp(op, "/") == 0) v = (r == -1) ? (int64_t)(0 - uv) : v / r;
        else if (strcmp(op, "%") == 0) v = (r == -1) ? 0 : v % r;
        else if (strcmp(op, "+") == 0) v = (int64_t)(uv + ur);
        else if (strcmp(op, "-") == 0) v = (int64_t)(uv - ur);
        else if (strcmp(op, "<<") == 0) v = (int64_t)(uv << (ur & 63));
        else if (strcmp(op, ">>") == 0) v = v >> (ur & 63);
        else if (strcmp(op, "<=") == 0) v = v <= r;
        else if (strcmp(op, ">=") == 0) v = v >= r;
        else if (strcmp(op, "<") == 0) v = v < r;
        else if (strcmp(op, ">") == 0) v = v > r;
        else if (strcmp(op, "==") == 0) v = v == r;
        else if (strcmp(op, "!=") == 0) v = v != r;
        else if (strcmp(op, "&") == 0) v = v & r;
        else if (strcmp(op, "^") == 0) v = v ^ r;
        else if (strcmp(op, "|") == 0) v = v | r;
        else if (strcmp(op, "&&") == 0) v = v && r;
        else v = v || r;
    }
}

static int64_t expr_conditional(BgExpr *e) {
    if (!e->ok || e->depth >= BG_EXPR_MAX_DEPTH) { e->ok = false; return 0; }
    e->depth++;
    int64_t cond = expr_binary(e, 9);
    int64_t res = cond;
    if (e->ok && expr_accept(e, "?")) {
        int64_t a = expr_conditional(e);
        if (!expr_accept(e, ":")) { e->ok = false; res = 0; }
        else {
            int64_t b = expr_conditional(e);
            res = cond ? a : b;
        }
    }
    e->depth--;
    return res;
}

static bool evaluate_enumerator(const char *text, const BgTypedefs *tds, int64_t *value) {
    BgExpr e = { text, tds, true, 0 };
    *value = expr_conditional(&e);
    expr_skip_ws(&e);
    return e.ok && *e.p == '\0';
}

static void add_enum_const(BgTypedefs *tds, const char *name, int64_t value) {
    if (tds->const_count == tds->const_cap) {
        int cap = tds->const_cap ? tds->const_cap * 2 : 1024;
        BgEnumConst *grown = realloc(tds->consts, (size_t)cap * sizeof(*grown));
        if (!grown) return;
        tds->consts = grown;
        tds->const_cap = cap;
    }
    BgEnumConst *c = &tds->consts[tds->const_count++];
    snprintf(c->name, sizeof(c->name), "%s", name);
    c->value = value;
}

/* GCC/Clang's underlying type for an enum without a fixed type, from its value range */
static const char *enum_underlying_type(int64_t min, int64_t max, bool packed) {
    if (packed) {
        if (min >= 0) return max <= UINT8_MAX ? "u8" : max <= UINT16_MAX ? "u16" : max <= UINT32_MAX ? "u32" : "i64";
        if (min >= INT8_MIN && max <= INT8_MAX) return "i8";
        if (min >= INT16_MIN && max <= INT16_MAX) return "i16";
    }
    if (min >= 0 && max <= UINT32_MAX) return "u32";
    if (min >= INT32_MIN && max <= INT32_MAX) return "i32";
    return "i64"; /* (unsigned) long: the same 64 bits either way */
}

static bool mentions_packed(const char *s) {
    return strstr(s, "packed") != NULL; /* `packed` or `__packed__` inside an attribute */
}

/*
 * Parse the enum whose `enum` keyword is at clean[kw] and which has a body; record its
 * constants and its underlying type under its tag. Returns the index just past the
 * closing '}', or 0 when this `enum` has no body (a reference such as `enum E f(void)`).
 * lat_out/why_out receive the type (lat NULL when unknown).
 */
static size_t parse_enum_definition(const char *clean, size_t kw, BgTypedefs *tds,
                                    const char **lat_out, const char **why_out) {
    /* Header: `enum [attributes] [tag] [: type]` up to '{' */
    size_t open = kw + 4;
    while (clean[open] && !strchr("{;),}", clean[open])) {
        if (clean[open] == '[' && clean[open + 1] == '[') {
            const char *end = strstr(clean + open, "]]");
            if (!end) return 0;
            open = (size_t)(end - clean) + 2;
            continue;
        }
        if (clean[open] == '(') {
            /* Only an attribute's group belongs to an enum header; any other '(' means this
             * is a function returning the enum (whose body must not be read as enumerators) */
            size_t w_end = open;
            while (w_end > kw && isspace((unsigned char)clean[w_end - 1])) w_end--;
            size_t w = w_end;
            while (w > kw && is_ident_char(clean[w - 1])) w--;
            if (!is_attribute_keyword(clean + w, w_end - w)) return 0;
            open = matching_close(clean, open);
            if (!clean[open]) return 0;
        }
        open++;
    }
    if (clean[open] != '{') return 0;
    size_t close = matching_close(clean, open);
    if (clean[close] != '}') return 0;
    if (tds->enum_count >= BG_MAX_ENUMS) return close + 1;

    char head[512];
    snprintf(head, sizeof(head), "%.*s", (int)(open - kw - 4), clean + kw + 4);
    bool packed = mentions_packed(head);
    blank_attributes(head);
    char *colon = strchr(head, ':');
    char fixed_type[256] = "";
    if (colon) { snprintf(fixed_type, sizeof(fixed_type), "%s", colon + 1); *colon = '\0'; }
    BgEnum *en = &tds->enums[tds->enum_count++];
    last_identifier(head, en->tag, sizeof(en->tag));
    en->lat = NULL;
    en->why[0] = '\0';

    /* `} __attribute__((packed))` after the body */
    const char *after = clean + close + 1;
    while (isspace((unsigned char)*after)) after++;
    if (strncmp(after, "__attribute__", 13) == 0 || strncmp(after, "__attribute ", 12) == 0) {
        const char *group = strchr(after, '(');
        if (group) {
            size_t g_close = matching_close(group, 0);
            char attrs[256];
            snprintf(attrs, sizeof(attrs), "%.*s", (int)g_close, group);
            packed = packed || mentions_packed(attrs);
        }
    }

    /* Enumerators: `NAME [attributes] [= value]`, separated by top-level commas */
    size_t body_len = close - open - 1;
    char *body = (char *)malloc(body_len + 1);
    if (!body) return close + 1;
    memcpy(body, clean + open + 1, body_len);
    body[body_len] = '\0';
    blank_attributes(body);
    int64_t next = 0, min = 0, max = 0;
    bool any = false;
    char *cur = body;
    while (*cur) {
        char *q = cur;
        int depth = 0;
        while (*q && !(*q == ',' && depth == 0)) {
            if (*q == '(') depth++;
            else if (*q == ')') depth--;
            else if (*q == '\'') { q += literal_end(q, 0) - 1; }
            q++;
        }
        bool last = *q == '\0';
        *q = '\0';
        char *eq = strchr(cur, '=');
        if (eq) *eq = '\0';
        char name[64];
        last_identifier(cur, name, sizeof(name));
        if (name[0]) {
            int64_t value = next;
            if (eq && !evaluate_enumerator(eq + 1, tds, &value)) {
                if (!en->why[0]) snprintf(en->why, sizeof(en->why), "cannot evaluate the value of %.60s", name);
            }
            add_enum_const(tds, name, value);
            if (!any || value < min) min = value;
            if (!any || value > max) max = value;
            any = true;
            next = (int64_t)((uint64_t)value + 1);
        }
        if (last) break;
        cur = q + 1;
    }
    free(body);

    char why[96];
    if (fixed_type[0]) {
        /* C23 fixed underlying type: exactly that type, whatever the values */
        en->lat = map_c_type(fixed_type, true, tds, why, sizeof(why));
        en->why[0] = '\0';
        if (!en->lat) snprintf(en->why, sizeof(en->why), "underlying type: %.70s", why);
    } else if (!en->why[0]) {
        en->lat = enum_underlying_type(min, max, packed);
    }
    *lat_out = en->lat;
    *why_out = en->lat ? "" : en->why;
    return close + 1;
}

static bool word_at(const char *s, size_t i, const char *word) {
    size_t n = strlen(word);
    return (i == 0 || !is_ident_char(s[i - 1])) && strncmp(s + i, word, n) == 0 && !is_ident_char(s[i + n]);
}

/* Collect every typedef and enum definition in the stripped header text, in order */
static void scan_header_typedefs(const char *clean, BgTypedefs *tds) {
    size_t len = strlen(clean);
    for (size_t i = 0; i + 4 <= len; i++) {
        if (clean[i] == '"' || clean[i] == '\'') {
            i = literal_end(clean, i) - 1;
            continue;
        }
        if (word_at(clean, i, "enum")) {
            const char *lat, *why;
            size_t end = parse_enum_definition(clean, i, tds, &lat, &why);
            if (end) i = end - 1;
            continue;
        }
        if (!word_at(clean, i, "typedef")) continue;
        /* Gather the declaration up to its ';', dropping brace bodies (enum/struct members) */
        char decl[512];
        size_t dn = 0;
        int depth = 0;
        size_t j = i + 7;
        size_t enum_kw = 0;               /* `typedef enum ... {`: where `enum` is */
        const char *enum_lat = NULL, *enum_why = NULL;
        for (; j < len; j++) {
            char ch = clean[j];
            if (ch == '"' || ch == '\'') {
                size_t end = literal_end(clean, j);
                if (depth == 0) {
                    for (size_t k = j; k < end; k++) {
                        if (dn < sizeof(decl) - 1) decl[dn++] = isspace((unsigned char)clean[k]) ? ' ' : clean[k];
                    }
                }
                j = end - 1;
                continue;
            }
            if (depth == 0 && enum_kw == 0 && word_at(clean, j, "enum")) enum_kw = j;
            if (ch == '{' && depth == 0 && enum_kw) {
                size_t end = parse_enum_definition(clean, enum_kw, tds, &enum_lat, &enum_why);
                if (end) { j = end - 1; continue; }
            }
            if (ch == '{') { depth++; continue; }
            if (ch == '}') { if (depth > 0) depth--; continue; }
            if (depth > 0) continue;
            if (ch == ';') break;
            if (dn < sizeof(decl) - 1) decl[dn++] = isspace((unsigned char)ch) ? ' ' : ch;
        }
        decl[dn] = '\0';
        add_typedef_decl(tds, decl, enum_lat, enum_why);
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

/* The compiler rejects longer identifiers */
#define BG_MAX_LATTICE_IDENT 63

/* `long strtol(...) __asm__("__isoc23_strtol")`: the C name links as another symbol */
typedef struct {
    char c_name[128];
    char link_name[128];
} BgAsmLabel;

/* Where bindings are written, and how many were emitted or skipped */
typedef struct {
    FILE *out;
    const BgTypedefs *tds;
    BgTarget target;
    int count;
    int skipped;
    char (*seen_names)[128];  /* functions already bound or skipped */
    int seen_count, seen_cap;
    /* First pass (collect_labels): only record asm labels, since a label on a later
     * redeclaration (glibc's C23 strtol) applies to the earlier declarations too */
    bool collect_labels;
    BgAsmLabel *labels;
    int label_count, label_cap;
} BgEmitter;

static void record_asm_label(BgEmitter *em, const char *c_name, const char *link_name) {
    if (em->label_count == em->label_cap) {
        int cap = em->label_cap ? em->label_cap * 2 : 64;
        BgAsmLabel *grown = realloc(em->labels, (size_t)cap * sizeof(*grown));
        if (!grown) return;
        em->labels = grown;
        em->label_cap = cap;
    }
    BgAsmLabel *l = &em->labels[em->label_count++];
    snprintf(l->c_name, sizeof(l->c_name), "%s", c_name);
    snprintf(l->link_name, sizeof(l->link_name), "%s", link_name);
}

static const char *find_asm_label(const BgEmitter *em, const char *c_name) {
    for (int i = em->label_count - 1; i >= 0; i--) {
        if (strcmp(em->labels[i].c_name, c_name) == 0) return em->labels[i].link_name;
    }
    return NULL;
}

/* The symbol named by `__asm__("pre" "name")` / `__asm(...)` / `asm(...)` in stmt
 * (string pieces concatenated), skipping unrelated string/char literals, or false */
static bool extract_asm_label(const char *stmt, char *out, size_t cap) {
    size_t i = 0;
    while (stmt[i]) {
        if (stmt[i] == '"' || stmt[i] == '\'') {
            i = literal_end(stmt, i);
            continue;
        }
        size_t kw_len = 0;
        if (word_at(stmt, i, "__asm__")) kw_len = 7;
        else if (word_at(stmt, i, "__asm")) kw_len = 5;
        else if (word_at(stmt, i, "asm")) kw_len = 3;
        if (kw_len == 0) { i++; continue; }

        const char *q = stmt + i + kw_len;
        while (isspace((unsigned char)*q)) q++;
        if (*q != '(') { i += kw_len; continue; }
        size_t n = 0;
        q++;
        for (;;) {
            while (isspace((unsigned char)*q)) q++;
            if (*q != '"') break;
            q++;
            while (*q && *q != '"') {
                if (*q == '\\' && q[1]) q++;
                if (n + 1 < cap) out[n++] = *q;
                q++;
            }
            if (*q == '"') q++;
        }
        while (isspace((unsigned char)*q)) q++;
        out[n] = '\0';
        if (*q == ')' && n > 0) return true;
        i += kw_len;
    }
    return false;
}

/* C allows repeated compatible declarations (and raw mode sees both #ifdef branches);
 * only the first one is bound. Returns true when name was already handled. */
static bool already_seen(BgEmitter *em, const char *name) {
    for (int i = 0; i < em->seen_count; i++) {
        if (strcmp(em->seen_names[i], name) == 0) return true;
    }
    if (em->seen_count == em->seen_cap) {
        int cap = em->seen_cap ? em->seen_cap * 2 : 256;
        char (*grown)[128] = realloc(em->seen_names, (size_t)cap * sizeof(*grown));
        if (!grown) return false;
        em->seen_names = grown;
        em->seen_cap = cap;
    }
    snprintf(em->seen_names[em->seen_count++], 128, "%s", name);
    return false;
}

static void emit_skip(BgEmitter *em, const char *fname, const char *why) {
    fprintf(em->out, "; bindgen: skipped %s: %s\n", fname, why);
    fprintf(stderr, "[lattice bindgen] warning: skipped %s: %s\n", fname, why);
    em->skipped++;
}

static bool is_attribute_keyword(const char *word, size_t len) {
    static const char *const keywords[] = { "__attribute__", "__attribute", "__declspec", "__asm__", "__asm" };
    for (size_t i = 0; i < sizeof(keywords) / sizeof(keywords[0]); i++) {
        if (strlen(keywords[i]) == len && strncmp(word, keywords[i], len) == 0) return true;
    }
    return false;
}

/* Blank out `__attribute__((...))`, `__declspec(...)`, `__asm__("label")` and C23
 * `[[...]]` attributes wherever they appear, so a leading attribute's parenthesis is not
 * mistaken for the parameter list and `[[nodiscard]] int` is not read as an array */
static void blank_attributes(char *decl) {
    size_t i = 0;
    while (decl[i]) {
        if (decl[i] == '[' && decl[i + 1] == '[') {
            /* `]]` cannot occur inside a C23 attribute except in its string arguments */
            size_t j = i + 2;
            while (decl[j] && !(decl[j] == ']' && decl[j + 1] == ']')) {
                j = (decl[j] == '"') ? literal_end(decl, j) : j + 1;
            }
            size_t stop = decl[j] ? j + 2 : j;
            memset(decl + i, ' ', stop - i);
            i = stop;
            continue;
        }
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
        const char *sep = p_idx > 0 ? " " : "";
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
            *dlen += (size_t)snprintf(decl + *dlen, cap - *dlen, "%s(a%d %s)", sep, p_idx, pt);
        }
        p_idx++;
        if (is_last) break;
        cur = q + 1;
    }
    return true;
}

/*
 * `png_uint_32 (png_access_version_number)(void)`: the name is parenthesized (so that a
 * function-like macro of the same name does not expand). Recognised by a group holding one
 * identifier and directly followed by the parameter list; on success lp and rp are moved to
 * that list and fname is set.
 */
static bool find_parenthesized_name(char *stmt, char **lp, char **rp, char *fname, size_t cap) {
    char *name = *lp + 1;
    while (isspace((unsigned char)*name)) name++;
    char *name_end = name;
    while (is_ident_char(*name_end)) name_end++;
    char *after_name = name_end;
    while (isspace((unsigned char)*after_name)) after_name++;
    if (name_end == name || isdigit((unsigned char)*name) || after_name != *rp) return false;
    char *params_open = *rp + 1;
    while (isspace((unsigned char)*params_open)) params_open++;
    if (*params_open != '(') return false;
    char *params_close = stmt + matching_close(stmt, (size_t)(params_open - stmt));
    if (*params_close != ')') return false;
    snprintf(fname, cap, "%.*s", (int)(name_end - name), name);
    *lp = params_open;
    *rp = params_close;
    return true;
}

/* Public C function name: starts with a letter or single underscore (e.g. `_open`,
 * `_exit`), while still skipping double-underscore reserved names (`__...`). */
static bool is_public_func_name(const char *name, size_t len) {
    if (len == 0) return false;
    if (isalpha((unsigned char)name[0])) return true;
    return name[0] == '_' && len > 1 && name[1] != '_';
}

static bool has_word_before(const char *stmt, const char *end, const char *word) {
    size_t limit = (size_t)(end - stmt);
    size_t wlen = strlen(word);
    for (size_t i = 0; i + wlen <= limit; i++) {
        if (word_at(stmt, i, word)) return true;
    }
    return false;
}

/*
 * `void (*signal(int sig, void (*h)(int)))(int)`: a function returning a function
 * pointer. The first '(' opens `(*name(params))`; on success lp/rp are moved to name's
 * own parameter list and *returns_pointer is set. A plain function pointer variable
 * (`int (*fp)(int)`) has no parameter list after its name and returns false.
 */
static bool find_pointer_returning_declarator(char *stmt, char **lp, char **rp, char *fname, size_t cap) {
    char *p = *lp + 1;
    while (isspace((unsigned char)*p) || *p == '*') p++;
    for (;;) { /* qualifiers between the stars and the name: `(*const f(...))` */
        size_t len = 0;
        while (is_ident_char(p[len])) len++;
        if (len == 0 || !is_pointer_qualifier(p, len)) break;
        p += len;
        while (isspace((unsigned char)*p) || *p == '*') p++;
    }
    char *name = p;
    while (is_ident_char(*p)) p++;
    if (!is_public_func_name(name, (size_t)(p - name))) return false;
    snprintf(fname, cap, "%.*s", (int)(p - name), name);
    while (isspace((unsigned char)*p)) p++;
    if (*p != '(') return false;
    char *params_close = stmt + matching_close(stmt, (size_t)(p - stmt));
    if (*params_close != ')') return false;
    *lp = p;
    *rp = params_close;
    return true;
}

/* Is there an '=' (an initializer) or a '[' (an array) outside parentheses before the
 * first '('? Then the declaration is a variable, whatever parentheses follow:
 * `static const int K = sizeof(int);`, `int buf[sizeof(long)];`. */
static bool declares_variable(const char *stmt) {
    for (const char *p = stmt; *p && *p != '('; p++) {
        if (*p == '=' || *p == '[') return true;
    }
    return false;
}

/* Can `link "name"` carry this symbol? (The compiler's rule: 1-63 symbol characters) */
static bool is_link_name(const char *name) {
    size_t len = strlen(name);
    if (len == 0 || len > BG_MAX_LATTICE_IDENT) return false;
    for (const char *p = name; *p; p++) {
        if (!is_ident_char(*p) && *p != '.' && *p != '$' && *p != '@') return false;
    }
    return true;
}

/* The `link "..."` value for an asm label, or false (with *why) if Lattice cannot express it.
 * Darwin labels are raw Mach-O symbols (`"_opendir$INODE64"`) while Lattice link names
 * get the Mach-O underscore added like every other symbol, so one is removed. */
static bool asm_label_link_name(BgTarget target, const char *label, char out[64], char *why, size_t why_cap) {
    const char *sym = label;
    if (target == BG_TARGET_MACOS) {
        if (sym[0] != '_') {
            snprintf(why, why_cap, "links as Mach-O symbol '%.100s' without the C '_' prefix", label);
            return false;
        }
        sym++;
    }
    if (!is_link_name(sym)) {
        snprintf(why, why_cap, "links as '%.100s' (__asm__ label), which is not a valid link name", label);
        return false;
    }
    snprintf(out, 64, "%s", sym);
    return true;
}

/* Emit `extern fn <name>(<params>) [-> ret] [link "sym"]`: the C name, linked to the asm
 * label's symbol if it has one (glibc's C23 strtol links as __isoc23_strtol) */
static void emit_binding(BgEmitter *em, const char *fname, char *params, const char *ret_t) {
    if (strlen(fname) > BG_MAX_LATTICE_IDENT) {
        emit_skip(em, fname, "name is longer than Lattice's 63-character identifier limit");
        return;
    }
    char why[192] = "", link_name[64] = "";
    const char *label = find_asm_label(em, fname);
    if (label && !asm_label_link_name(em->target, label, link_name, why, sizeof(why))) {
        emit_skip(em, fname, why);
        return;
    }
    char decl[1024];
    size_t dlen = (size_t)snprintf(decl, sizeof(decl), "(extern %s (", fname);
    if (!append_params(params, em->tds, decl, sizeof(decl), &dlen, why, sizeof(why))) {
        emit_skip(em, fname, why);
        return;
    }
    if (dlen >= sizeof(decl)) { emit_skip(em, fname, "prototype too long"); return; }
    fprintf(em->out, "%s)", decl);
    if (strcmp(ret_t, "void") != 0) fprintf(em->out, " -> %s", ret_t);
    if (link_name[0] && strcmp(link_name, fname) != 0) fprintf(em->out, " (link \"%s\")", link_name);
    fprintf(em->out, ")\n");
    em->count++;
}

/* Bind one top-level declaration (text before its ';') if it is a function prototype */
static void bind_declaration(char *stmt, BgEmitter *em) {
    /* `extern "C" int f(int);` declares a plain C function; `extern "C++"` ones are
     * C++-only overloads (glibc's const-correct strchr) with no C symbol of their own */
    if (strncmp(stmt, "extern \"C++\"", 12) == 0) return;
    if (strncmp(stmt, "extern \"C\" ", 11) == 0) memset(stmt, ' ', 10);
    if (strncmp(stmt, "__extension__", 13) == 0) memset(stmt, ' ', 13);
    trim_ws(stmt);
    if (strncmp(stmt, "typedef", 7) == 0 && !is_ident_char(stmt[7])) return;
    char asm_label[128];
    bool has_asm_label = extract_asm_label(stmt, asm_label, sizeof(asm_label));
    blank_attributes(stmt);
    if (declares_variable(stmt)) return;

    char *lp = strchr(stmt, '(');
    if (!lp) return; /* a variable, not a function */
    /* Internal-linkage prototypes (`static` / `static inline`) have no external symbol */
    if (has_word_before(stmt, lp, "static")) return;
    char *rp = stmt + matching_close(stmt, (size_t)(lp - stmt));
    if (*rp != ')') return;
    /* Text after the matching ')' is attributes or macros (`__THROW`, `__nonnull ((1, 2))`,
     * `__wur`), which do not change the ABI and are ignored */

    char fname[128];
    const char *ret_t;
    char why[160] = "";
    const char *after_open = lp + 1;
    while (isspace((unsigned char)*after_open)) after_open++;
    if (*after_open == '*') {
        /* `ret (*name(params))(...)`: a function returning a pointer (whatever the pointee),
         * or `ret (*name)(...)`, a function-pointer variable. No parameter list starts with
         * '*', so this test does not depend on what precedes the '(' (`void (*signal(...`). */
        if (!find_pointer_returning_declarator(stmt, &lp, &rp, fname, sizeof(fname))) {
            char inner[64];
            snprintf(inner, sizeof(inner), "declaration '%.40s...'", stmt);
            /* A variable's group holds no parameter list; anything else is a declarator we
             * cannot read, which must not vanish silently */
            const char *group_close = stmt + matching_close(stmt, (size_t)(strchr(stmt, '(') - stmt));
            if (memchr(strchr(stmt, '(') + 1, '(', (size_t)(group_close - strchr(stmt, '(')))) {
                if (!em->collect_labels) emit_skip(em, inner, "unsupported function declarator");
            }
            return;
        }
        ret_t = "ptr";
    } else {
        /* The return type is everything before the declarator's first '(' */
        char prefix[BG_MAX_DECL];
        snprintf(prefix, sizeof(prefix), "%.*s", (int)(lp - stmt), stmt);
        trim_ws(prefix);
        if (!find_parenthesized_name(stmt, &lp, &rp, fname, sizeof(fname))) {
            /* Ordinary prototype: the last identifier before '(' is the function name */
            char *name_start = prefix + strlen(prefix);
            while (name_start > prefix && is_ident_char(name_start[-1])) name_start--;
            if (!is_public_func_name(name_start, strlen(name_start))) return; /* skips reserved __names */
            snprintf(fname, sizeof(fname), "%.127s", name_start);
            *name_start = '\0';
            trim_ws(prefix);
        }
        if (prefix[0] == '\0') return;
        ret_t = map_c_type(prefix, true, em->tds, why, sizeof(why));
    }

    if (em->collect_labels) {
        if (has_asm_label) record_asm_label(em, fname, asm_label);
        return;
    }
    if (already_seen(em, fname)) return;
    if (!ret_t) { emit_skip(em, fname, why); return; }
    char params[BG_MAX_DECL];
    snprintf(params, sizeof(params), "%.*s", (int)(rp - (lp + 1)), lp + 1);
    trim_ws(params);
    emit_binding(em, fname, params, ret_t);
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
                if (!em->collect_labels) emit_skip(em, start, "declaration too long");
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

/* Is there an executable `name` in $PATH? */
static bool program_in_path(const char *name) {
    const char *path = getenv("PATH");
    while (path && *path) {
        const char *end = strchr(path, ':');
        size_t len = end ? (size_t)(end - path) : strlen(path);
        char candidate[PATH_MAX];
        if (len > 0 && snprintf(candidate, sizeof(candidate), "%.*s/%s", (int)len, path, name) < (int)sizeof(candidate) &&
            access(candidate, X_OK) == 0) {
            return true;
        }
        path = end ? end + 1 : NULL;
    }
    return false;
}

static bool is_clang(const char *cc) {
    const char *base = strrchr(cc, '/');
    return strstr(base ? base + 1 : cc, "clang") != NULL;
}

/* A C compiler whose -E preprocesses for the target, so the target's headers decide
 * typedefs and asm labels: $CC (default cc) for linux; for win64 a mingw-w64 gcc, else
 * clang with --target; for macos clang with --target (a macOS SDK comes from SDKROOT or
 * -isysroot). Returns false with a message when none is available. */
static bool find_preprocessor(BgTarget target, const char **cc_out, const char **target_flag_out) {
    const char *cc = getenv("CC");
    if (!cc || !cc[0] || strchr(cc, ' ')) cc = NULL; /* a multi-word $CC would need a shell */
    *target_flag_out = NULL;
    if (target == BG_TARGET_LINUX) {
        *cc_out = cc ? cc : "cc";
        return true;
    }
    if (target == BG_TARGET_WIN64) {
        if (cc && strstr(cc, "mingw32")) { *cc_out = cc; return true; }
        if (program_in_path("x86_64-w64-mingw32-gcc")) { *cc_out = "x86_64-w64-mingw32-gcc"; return true; }
    }
    const char *clang_target = target == BG_TARGET_WIN64 ? "--target=x86_64-w64-mingw32" : "--target=x86_64-apple-macos";
    if (cc && is_clang(cc)) { *cc_out = cc; *target_flag_out = clang_target; return true; }
    if (program_in_path("clang")) { *cc_out = "clang"; *target_flag_out = clang_target; return true; }
    fprintf(stderr, "bindgen error: --target=%s needs a preprocessor for that target: %s, or pass --no-cpp\n",
            target == BG_TARGET_WIN64 ? "win64" : "macos",
            target == BG_TARGET_WIN64 ? "install x86_64-w64-mingw32-gcc or clang (or set CC to either)"
                                      : "install clang (or set CC to it)");
    return false;
}

/*
 * Run `$CC -E [--target=...] -x c <cpp_args> header` (see find_preprocessor) and return
 * its stdout, or NULL when no preprocessor could be run or it reported an error.
 * fork/exec instead of popen so header paths and -D values need no shell quoting.
 */
static char *run_preprocessor(const char *header_path, const char *cc, const char *target_flag,
                              const BgOptions *opts) {
    const char **argv = (const char **)calloc((size_t)opts->cpp_arg_count + 7, sizeof(char *));
    if (!argv) return NULL;
    int argc = 0;
    argv[argc++] = cc;
    argv[argc++] = "-E";
    if (target_flag) argv[argc++] = target_flag;
    argv[argc++] = "-x";
    argv[argc++] = "c";
    for (int i = 0; i < opts->cpp_arg_count; i++) argv[argc++] = opts->cpp_args[i];
    argv[argc++] = header_path;
    argv[argc] = NULL;

    int pipe_fds[2];
    if (pipe(pipe_fds) != 0) { free(argv); return NULL; }
    fflush(stdout);
    pid_t pid = fork();
    if (pid < 0) { close(pipe_fds[0]); close(pipe_fds[1]); free(argv); return NULL; }
    if (pid == 0) {
        dup2(pipe_fds[1], STDOUT_FILENO);
        close(pipe_fds[0]);
        close(pipe_fds[1]);
        execvp(cc, (char *const *)argv);
        _exit(127);
    }
    close(pipe_fds[1]);
    free(argv);
    FILE *from_cpp = fdopen(pipe_fds[0], "rb");
    char *text = from_cpp ? read_whole_file(from_cpp) : NULL;
    if (from_cpp) fclose(from_cpp); else close(pipe_fds[0]);
    int status = 0;
    while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) { free(text); return NULL; }
    return text;
}

/* Is path (resolved) inside directory dir (resolved, no trailing '/')? */
static bool path_is_under(const char *path, const char *dir) {
    size_t n = strlen(dir);
    if (n == 1 && dir[0] == '/') return path[0] == '/';
    return strncmp(path, dir, n) == 0 && (path[n] == '/' || path[n] == '\0');
}

/* Which preprocessed lines belong to the bound header (see keep_lines_in_scope) */
typedef struct {
    char header[PATH_MAX];      /* the header named on the command line, resolved */
    char dir[PATH_MAX];         /* its directory */
    bool dir_is_include_root;   /* dir is a search root such as /usr/include */
} BgScope;

/* A file seen in cpp's line markers and whether its declarations are bound */
typedef struct {
    char path[PATH_MAX];
    bool in_scope;
} BgScopedFile;

/*
 * Does a file entered from an in-scope file belong to the header's library? Inside a
 * library directory (`SDL3/`) every header there does. In an include root
 * (`/usr/include`) neighbours are separate libraries (zlib.h's zconf.h pulls in
 * unistd.h), so only subdirectories count: glibc's bits/ and sys/ implementation files.
 */
static bool file_belongs_to_header(const BgScope *scope, const char *resolved) {
    if (!path_is_under(resolved, scope->dir)) return false;
    if (!scope->dir_is_include_root) return true;
    size_t dlen = strlen(scope->dir);
    const char *rel;
    if (dlen == 1 && scope->dir[0] == '/') {
        rel = resolved + 1;
    } else {
        if (resolved[dlen] != '/') return false;
        rel = resolved + dlen + 1;
    }
    return strchr(rel, '/') != NULL;
}

/*
 * Copy of preprocessed text keeping only lines from files that belong to the header,
 * following the `# <line> "<file>" <flags>` markers cpp emits (flag 1 = entering an
 * #include). A file belongs when the file including it does and it passes
 * file_belongs_to_header, so everything a neighbouring library pulls in stays out.
 * Other lines become blank (newlines kept): their prototypes are not bound while the
 * full text still supplies their typedefs.
 */
static char *keep_lines_in_scope(const char *text, const BgScope *scope) {
    size_t len = strlen(text);
    char *out = (char *)malloc(len + 1);
    BgScopedFile *files = NULL;
    int file_count = 0, file_cap = 0;
    if (!out) return NULL;
    bool in_scope = false;
    size_t i = 0;
    while (i < len) {
        size_t line_end = i;
        while (line_end < len && text[line_end] != '\n') line_end++;
        const char *line = text + i;
        bool is_marker = line[0] == '#' && line[1] == ' ' && isdigit((unsigned char)line[2]);
        const char *q = is_marker ? memchr(line, '"', line_end - i) : NULL;
        const char *q_end = q ? memchr(q + 1, '"', (size_t)(text + line_end - q - 1)) : NULL;
        if (q_end) {
            char file[PATH_MAX], resolved[PATH_MAX];
            snprintf(file, sizeof(file), "%.*s", (int)(q_end - q - 1), q + 1);
            /* Flags follow the file name; "1" first means this marker enters an #include */
            bool entering = q_end + 2 < text + line_end && q_end[1] == ' ' && q_end[2] == '1' &&
                            (q_end + 3 == text + line_end || q_end[3] == ' ');
            if (!realpath(file, resolved)) {
                in_scope = false; /* <built-in>, <command-line> */
            } else if (strcmp(resolved, scope->header) == 0) {
                in_scope = true;
            } else {
                int found = -1;
                for (int f = 0; f < file_count; f++) {
                    if (strcmp(files[f].path, resolved) == 0) { found = f; break; }
                }
                if (found < 0 && entering) {
                    if (file_count == file_cap) {
                        file_cap = file_cap ? file_cap * 2 : 64;
                        BgScopedFile *grown = realloc(files, (size_t)file_cap * sizeof(*grown));
                        if (!grown) { free(files); free(out); return NULL; }
                        files = grown;
                    }
                    found = file_count++;
                    snprintf(files[found].path, sizeof(files[found].path), "%s", resolved);
                    files[found].in_scope = in_scope && file_belongs_to_header(scope, resolved);
                }
                in_scope = found >= 0 && files[found].in_scope;
            }
        }
        if (is_marker || !in_scope) memset(out + i, ' ', line_end - i);
        else memcpy(out + i, line, line_end - i);
        if (line_end < len) out[line_end] = '\n';
        i = line_end + 1;
    }
    out[len] = '\0';
    free(files);
    return out;
}

/* Is dir a directory the compiler searches for <...> includes (or one passed with -I)? */
static bool is_include_root(const char *dir, const BgOptions *opts) {
    static const char *const system_roots[] = {
        "/usr/include", "/usr/local/include",
        /* mingw-w64 cross headers (Fedora, Debian) */
        "/usr/x86_64-w64-mingw32/sys-root/mingw/include", "/usr/x86_64-w64-mingw32/include",
    };
    for (size_t i = 0; i < sizeof(system_roots) / sizeof(system_roots[0]); i++) {
        if (strcmp(dir, system_roots[i]) == 0) return true;
    }
    for (int i = 0; i < opts->cpp_arg_count; i++) {
        const char *a = opts->cpp_args[i];
        const char *root = NULL;
        if (strcmp(a, "-I") == 0 || strcmp(a, "-isystem") == 0) root = i + 1 < opts->cpp_arg_count ? opts->cpp_args[i + 1] : NULL;
        else if (strncmp(a, "-I", 2) == 0) root = a + 2;
        char resolved[PATH_MAX];
        if (root && realpath(root, resolved) && strcmp(resolved, dir) == 0) return true;
    }
    return false;
}

/* Resolved directory containing path, or false */
static bool header_directory(const char *path, char *out, size_t cap) {
    char resolved[PATH_MAX];
    if (!realpath(path, resolved)) return false;
    char *slash = strrchr(resolved, '/');
    if (slash == resolved) slash[1] = '\0'; else if (slash) *slash = '\0';
    snprintf(out, cap, "%s", resolved);
    return true;
}

/*
 * Produce the text both scans read: *typedef_text (every declaration the header
 * pulls in) and *prototype_text (only the header's own library, see keep_lines_in_scope). Comments,
 * macro bodies and `#if 0` regions are blanked in both.
 */
static bool load_header_text(const char *header_path, const BgOptions *opts,
                             char **typedef_text, char **prototype_text) {
    *typedef_text = *prototype_text = NULL;
    if (opts->use_preprocessor) {
        const char *cc, *target_flag;
        if (!find_preprocessor(opts->target, &cc, &target_flag)) return false;
        BgScope scope;
        bool resolved = realpath(header_path, scope.header) &&
                        header_directory(header_path, scope.dir, sizeof(scope.dir));
        scope.dir_is_include_root = resolved && is_include_root(scope.dir, opts);
        char *pre = resolved ? run_preprocessor(header_path, cc, target_flag, opts) : NULL;
        if (pre) {
            char *own = keep_lines_in_scope(pre, &scope);
            *typedef_text = strip_comments_and_directives(pre);
            *prototype_text = own ? strip_comments_and_directives(own) : NULL;
            free(pre);
            free(own);
            if (*typedef_text && *prototype_text) return true;
            free(*typedef_text); free(*prototype_text);
            *typedef_text = *prototype_text = NULL;
            return false;
        }
        /* Scanning the raw text instead would bind both #ifdef branches and unexpanded
         * macros, so a failed preprocessor run is an error; --no-cpp asks for raw mode */
        fprintf(stderr, "bindgen error: preprocessing '%s' failed (see the compiler's messages above); "
                        "fix the -I/-D options or pass --no-cpp to scan the raw header\n", header_path);
        return false;
    }
    FILE *in = fopen(header_path, "rb");
    if (!in) return false;
    char *header_src = read_whole_file(in);
    fclose(in);
    *typedef_text = header_src ? strip_comments_and_directives(header_src) : NULL;
    free(header_src);
    if (!*typedef_text) return false;
    *prototype_text = strdup(*typedef_text);
    if (!*prototype_text) { free(*typedef_text); *typedef_text = NULL; return false; }
    return true;
}

int lat_cmd_bindgen(const char *header_path, const char *out_path, const BgOptions *opts) {
    struct stat header_stat;
    if (access(header_path, R_OK) != 0 || stat(header_path, &header_stat) != 0 ||
        S_ISDIR(header_stat.st_mode)) {
        fprintf(stderr, "bindgen error: cannot open '%s'\n", header_path);
        return 1;
    }
    BgTypedefs *tds = (BgTypedefs *)calloc(1, sizeof(BgTypedefs));
    if (tds) tds->llp64 = opts->target == BG_TARGET_WIN64;
    char *typedef_text = NULL, *clean = NULL;
    if (!tds || !load_header_text(header_path, opts, &typedef_text, &clean)) {
        free(tds);
        if (!opts->use_preprocessor) fprintf(stderr, "bindgen error: cannot read '%s'\n", header_path);
        return 1;
    }
    scan_header_typedefs(typedef_text, tds);
    free(typedef_text);

    FILE *out = out_path ? fopen(out_path, "wb") : stdout;
    if (!out) {
        free(tds->consts); free(tds); free(clean);
        fprintf(stderr, "bindgen error: cannot write '%s'\n", out_path);
        return 1;
    }

    fprintf(out, "; Auto-generated Lattice (.lats) C-ABI bindings from %s\n", header_path);
    static const char *const abi_names[] = {
        [BG_TARGET_LINUX] = "x86-64 System V (LP64), for compile without --target",
        [BG_TARGET_WIN64] = "x86-64 Windows (LLP64), for compile --target=win64",
        [BG_TARGET_MACOS] = "x86-64 System V (LP64) on macOS, for compile --target=macos",
    };
    fprintf(out, "; Target ABI: %s\n\n", abi_names[opts->target]);
    BgEmitter em = { .out = out, .tds = tds, .target = opts->target, .collect_labels = true };
    scan_header_prototypes(clean, &em);
    em.collect_labels = false;
    scan_header_prototypes(clean, &em);
    free(em.seen_names);
    free(em.labels);

    free(clean);
    free(tds->consts);
    free(tds);
    if (out_path && !lat_close_output(out, out_path)) return 1;
    fprintf(stderr, "[lattice bindgen] Generated %d typed extern fn bindings (%d skipped) from %s%s%s\n",
            em.count, em.skipped, header_path, out_path ? " -> " : "", out_path ? out_path : "");
    return 0;
}
