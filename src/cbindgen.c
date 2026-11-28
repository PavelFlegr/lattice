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
 */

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

/* Fixed-width and 64-bit standard typedefs */
static const char *map_c_typedef(const char *name) {
    static const struct { const char *c; const char *lat; } table[] = {
        { "int8_t", "i8" },   { "uint8_t", "u8" },
        { "int16_t", "i16" }, { "uint16_t", "u16" },
        { "int32_t", "i32" }, { "uint32_t", "u32" },
        { "int64_t", "i64" }, { "uint64_t", "i64" },
        { "size_t", "i64" },  { "ssize_t", "i64" },  { "ptrdiff_t", "i64" },
        { "intptr_t", "i64" }, { "uintptr_t", "i64" },
        { "intmax_t", "i64" }, { "uintmax_t", "i64" },
        { "off_t", "i64" },   { "time_t", "i64" },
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
static const char *map_c_type(const char *t, bool is_return, char *why, size_t why_cap) {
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
    else lat = map_c_typedef(words[n - 1]);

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

int lat_cmd_bindgen(const char *header_path, const char *out_path) {
    FILE *in = fopen(header_path, "rb");
    if (!in) {
        fprintf(stderr, "bindgen error: cannot open '%s'\n", header_path);
        return 1;
    }
    FILE *out = out_path ? fopen(out_path, "wb") : stdout;
    if (!out) {
        fclose(in);
        fprintf(stderr, "bindgen error: cannot write '%s'\n", out_path);
        return 1;
    }

    fprintf(out, "# Auto-generated Lattice C-ABI bindings from %s\n\n", header_path);

    char line[1024];
    int count = 0, skipped = 0;
    while (fgets(line, sizeof(line), in)) {
        trim_ws(line);
        if (line[0] == '\0' || line[0] == '#' || (line[0] == '/' && line[1] == '/') ||
            (line[0] == '/' && line[1] == '*') || strncmp(line, "typedef", 7) == 0 ||
            strchr(line, '{') != NULL) {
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
        const char *ret_t = map_c_type(prefix, true, why, sizeof(why));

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
            char *tok = strtok(params_buf, ",");
            while (tok && dlen < sizeof(decl)) {
                trim_ws(tok);
                const char *sep = p_idx > 0 ? ", " : "";
                if (strcmp(tok, "...") == 0) {
                    dlen += (size_t)snprintf(decl + dlen, sizeof(decl) - dlen, "%s...", sep);
                } else {
                    const char *pt = map_c_type(tok, false, why, sizeof(why));
                    if (!pt) { ret_t = NULL; break; }
                    dlen += (size_t)snprintf(decl + dlen, sizeof(decl) - dlen, "%sa%d: %s", sep, p_idx, pt);
                }
                p_idx++;
                tok = strtok(NULL, ",");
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
    if (out_path) fclose(out);
    fprintf(stderr, "[lattice bindgen] Generated %d typed extern fn bindings (%d skipped) from %s%s%s\n",
            count, skipped, header_path, out_path ? " -> " : "", out_path ? out_path : "");
    return 0;
}
