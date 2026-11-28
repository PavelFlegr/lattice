#include "ssa_opt.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * Lightweight C Header Binding Generator (`lattice bindgen <header.h> -o <out.lat>`)
 *
 * Scans C function prototypes (`ret_type func_name(arg_type arg, ...);`) and
 * emits typed Lattice `extern fn` declarations with exact f32/f64/i64/ptr ABI types.
 */

static bool has_c_word(const char *s, const char *w) {
    size_t wl = strlen(w);
    const char *p = s;
    while ((p = strstr(p, w)) != NULL) {
        bool left_ok = (p == s) || !(isalnum((unsigned char)p[-1]) || p[-1] == '_');
        bool right_ok = !(isalnum((unsigned char)p[wl]) || p[wl] == '_');
        if (left_ok && right_ok) return true;
        p += wl;
    }
    return false;
}

static const char *map_c_type(const char *t) {
    if (strchr(t, '*')) return "ptr";
    /* Strip trailing parameter name if present (keep only type specifiers) */
    char buf[256];
    snprintf(buf, sizeof(buf), "%.255s", t);
    size_t len = strlen(buf);
    while (len > 0 && isspace((unsigned char)buf[len - 1])) buf[--len] = '\0';
    char *last = buf + len;
    while (last > buf && (isalnum((unsigned char)last[-1]) || last[-1] == '_')) last--;
    if (last > buf && isspace((unsigned char)last[-1])) {
        if (strcmp(last, "int") != 0 && strcmp(last, "long") != 0 && strcmp(last, "short") != 0 &&
            strcmp(last, "char") != 0 && strcmp(last, "float") != 0 && strcmp(last, "double") != 0 &&
            strcmp(last, "void") != 0 && strcmp(last, "signed") != 0 && strcmp(last, "unsigned") != 0 &&
            strcmp(last, "const") != 0) {
            *last = '\0';
        }
    }
    if (has_c_word(buf, "long") && has_c_word(buf, "double")) return "i64";
    if (has_c_word(buf, "double")) return "f64";
    if (has_c_word(buf, "float")) return "f32";
    if (has_c_word(buf, "void")) return "void";
    return "i64";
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
    int count = 0;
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

        const char *ret_t = map_c_type(prefix);

        /* Parse parameter list inside (...) */
        char params_buf[512];
        size_t alen = (size_t)(rp - (lp + 1));
        if (alen >= sizeof(params_buf)) alen = sizeof(params_buf) - 1;
        memcpy(params_buf, lp + 1, alen);
        params_buf[alen] = '\0';
        trim_ws(params_buf);

        fprintf(out, "extern fn %s(", fname);
        if (params_buf[0] != '\0' && strcmp(params_buf, "void") != 0) {
            int p_idx = 0;
            char *tok = strtok(params_buf, ",");
            while (tok) {
                trim_ws(tok);
                if (p_idx > 0) fprintf(out, ", ");
                if (strcmp(tok, "...") == 0) {
                    fprintf(out, "...");
                } else {
                    fprintf(out, "a%d: %s", p_idx, map_c_type(tok));
                }
                p_idx++;
                tok = strtok(NULL, ",");
            }
        }
        if (strcmp(ret_t, "void") == 0) fprintf(out, ")\n");
        else fprintf(out, ") -> %s\n", ret_t);
        count++;
    }

    fclose(in);
    if (out_path) fclose(out);
    fprintf(stderr, "[lattice bindgen] Generated %d typed extern fn bindings from %s%s%s\n",
            count, header_path, out_path ? " -> " : "", out_path ? out_path : "");
    return 0;
}
