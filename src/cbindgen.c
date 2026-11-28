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

/* Copy src with comments and preprocessor lines blanked out (newlines kept) */
static char *strip_comments_and_directives(const char *src) {
    size_t len = strlen(src);
    char *out = (char *)malloc(len + 1);
    if (!out) return NULL;
    bool line_start = true;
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
            /* Line comment or directive: blank to end of line, honouring '\' continuations */
            while (i < len && src[i] != '\n') {
                if (src[i] == '\\' && src[i + 1] == '\n') { out[i++] = ' '; out[i++] = '\n'; continue; }
                out[i++] = ' ';
            }
            continue;
        }
        out[i] = src[i];
        if (src[i] == '\n') line_start = true;
        else if (!isspace((unsigned char)src[i])) line_start = false;
        i++;
    }
    out[len] = '\0';
    return out;
}

static bool is_ident_char(char ch) {
    return isalnum((unsigned char)ch) || ch == '_';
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

/* `typedef int (*cb_t)(int);` -> cb_t is a pointer. Plain function types
 * (`typedef int fn_t(int);`) are only usable through a pointer, so not recorded. */
static void add_function_pointer_typedef(BgTypedefs *tds, const char *decl) {
    const char *star = strchr(strchr(decl, '('), '*');
    if (!star) return;
    while (*star == '*' || isspace((unsigned char)*star)) star++;
    char name[64];
    size_t n = 0;
    while (is_ident_char(star[n]) && n < sizeof(name) - 1) { name[n] = star[n]; n++; }
    name[n] = '\0';
    add_typedef(tds, name, "ptr", NULL);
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

    /* Base type = first declarator's text before its pointer stars and name */
    char base[512];
    snprintf(base, sizeof(base), "%s", decls[0]);
    size_t name_end = after_last_identifier(base);
    size_t base_end = name_end;
    while (base_end > 0 && is_ident_char(base[base_end - 1])) base_end--;
    while (base_end > 0 && (base[base_end - 1] == '*' || isspace((unsigned char)base[base_end - 1]))) base_end--;
    base[base_end] = '\0';

    char why[160] = "";
    const char *base_lat = map_c_type(base, true, tds, why, sizeof(why));
    for (int i = 0; i < decl_count; i++) {
        char name[64];
        last_identifier(decls[i], name, sizeof(name));
        const char *declarator = i == 0 ? decls[0] + base_end : decls[i];
        /* Pointers, and arrays (which decay to pointers as parameters), are `ptr` */
        if (strchr(declarator, '*') || strchr(declarator, '[')) add_typedef(tds, name, "ptr", NULL);
        else add_typedef(tds, name, base_lat, why);
    }
}

/* Collect every typedef in the header, in order, outside comments and directives */
static void scan_header_typedefs(const char *src, BgTypedefs *tds) {
    char *clean = strip_comments_and_directives(src);
    if (!clean) return;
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
    free(clean);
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

int lat_cmd_bindgen(const char *header_path, const char *out_path) {
    FILE *in = fopen(header_path, "rb");
    if (!in) {
        fprintf(stderr, "bindgen error: cannot open '%s'\n", header_path);
        return 1;
    }
    BgTypedefs *tds = (BgTypedefs *)calloc(1, sizeof(BgTypedefs));
    char *header_src = read_whole_file(in);
    if (!tds || !header_src) {
        fclose(in); free(tds); free(header_src);
        fprintf(stderr, "bindgen error: out of memory reading '%s'\n", header_path);
        return 1;
    }
    scan_header_typedefs(header_src, tds);
    free(header_src);
    rewind(in);

    FILE *out = out_path ? fopen(out_path, "wb") : stdout;
    if (!out) {
        fclose(in); free(tds);
        fprintf(stderr, "bindgen error: cannot write '%s'\n", out_path);
        return 1;
    }

    fprintf(out, "# Auto-generated Lattice C-ABI bindings from %s\n\n", header_path);

    char line[1024];
    int count = 0, skipped = 0;
    /* > 0 inside struct/enum/inline-function bodies, whose lines are not prototypes */
    int brace_depth = 0;
    while (fgets(line, sizeof(line), in)) {
        trim_ws(line);
        bool in_body = brace_depth > 0;
        bool is_directive = line[0] == '#';
        /* `extern "C" {` only wraps declarations; it does not open a body */
        if (!is_directive && strstr(line, "extern \"C\"") == NULL) {
            for (const char *q = line; *q; q++) {
                if (*q == '{') brace_depth++;
                else if (*q == '}' && brace_depth > 0) brace_depth--;
            }
        }
        if (in_body || line[0] == '\0' || is_directive || (line[0] == '/' && line[1] == '/') ||
            (line[0] == '/' && line[1] == '*') || strncmp(line, "typedef", 7) == 0 ||
            strchr(line, '{') != NULL || strchr(line, '}') != NULL) {
            continue;
        }
        char *lp = strchr(line, '(');
        char *semi = lp ? strrchr(lp, ';') : NULL;
        char *rp = NULL;
        if (lp && semi) {
            for (char *q = semi - 1; q > lp; q--) {
                if (*q == ')') { rp = q; break; }
            }
        }
        if (!lp || !rp || !semi) continue;

        /* Extract function name right before '(' */
        char prefix[256];
        size_t plen = (size_t)(lp - line);
        if (plen >= sizeof(prefix)) plen = sizeof(prefix) - 1;
        memcpy(prefix, line, plen);
        prefix[plen] = '\0';
        trim_ws(prefix);

        /* Last identifier token in prefix is the function name */
        char *end = prefix + strlen(prefix);
        char *name_start = end;
        while (name_start > prefix && (isalnum((unsigned char)name_start[-1]) || name_start[-1] == '_')) {
            name_start--;
        }
        if (name_start == end || !isalpha((unsigned char)*name_start)) continue;
        char fname[128];
        snprintf(fname, sizeof(fname), "%.127s", name_start);
        *name_start = '\0';
        trim_ws(prefix);
        if (prefix[0] == '\0') continue;

        char why[160] = "";
        const char *ret_t = map_c_type(prefix, true, tds, why, sizeof(why));

        /* Parse parameter list inside (...) */
        char params_buf[512];
        size_t alen = (size_t)(rp - (lp + 1));
        if (alen >= sizeof(params_buf)) alen = sizeof(params_buf) - 1;
        memcpy(params_buf, lp + 1, alen);
        params_buf[alen] = '\0';
        trim_ws(params_buf);

        /* Build the parameter list first so an unsupported parameter skips the whole fn */
        char decl[1024];
        size_t dlen = 0;
        dlen += (size_t)snprintf(decl + dlen, sizeof(decl) - dlen, "extern fn %s(", fname);
        if (ret_t && params_buf[0] != '\0' && strcmp(params_buf, "void") != 0) {
            int p_idx = 0;
            char *cur = params_buf;
            while (*cur && dlen < sizeof(decl)) {
                /* Split on top-level commas only so function-pointer params stay intact */
                int pdepth = 0;
                char *q = cur;
                while (*q) {
                    if (*q == '(') pdepth++;
                    else if (*q == ')' && pdepth > 0) pdepth--;
                    else if (*q == ',' && pdepth == 0) break;
                    q++;
                }
                char saved = *q;
                *q = '\0';
                char *tok = cur;
                trim_ws(tok);
                const char *sep = p_idx > 0 ? ", " : "";
                if (strcmp(tok, "...") == 0) {
                    dlen += (size_t)snprintf(decl + dlen, sizeof(decl) - dlen, "%s...", sep);
                } else {
                    const char *pt = map_c_type(tok, false, tds, why, sizeof(why));
                    if (!pt) { ret_t = NULL; break; }
                    dlen += (size_t)snprintf(decl + dlen, sizeof(decl) - dlen, "%sa%d: %s", sep, p_idx, pt);
                }
                p_idx++;
                if (saved == '\0') break;
                cur = q + 1;
            }
        }
        if (!ret_t) {
            fprintf(out, "# bindgen: skipped %s: %s\n", fname, why);
            fprintf(stderr, "[lattice bindgen] warning: skipped %s: %s\n", fname, why);
            skipped++;
            continue;
        }
        if (dlen >= sizeof(decl)) {
            fprintf(out, "# bindgen: skipped %s: prototype too long\n", fname);
            fprintf(stderr, "[lattice bindgen] warning: skipped %s: prototype too long\n", fname);
            skipped++;
            continue;
        }
        if (strcmp(ret_t, "void") == 0) fprintf(out, "%s)\n", decl);
        else fprintf(out, "%s) -> %s\n", decl, ret_t);
        count++;
    }

    fclose(in);
    free(tds);
    if (out_path) fclose(out);
    fprintf(stderr, "[lattice bindgen] Generated %d typed extern fn bindings (%d skipped) from %s%s%s\n",
            count, skipped, header_path, out_path ? " -> " : "", out_path ? out_path : "");
    return 0;
}
