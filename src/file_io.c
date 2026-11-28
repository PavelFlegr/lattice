#define _POSIX_C_SOURCE 200809L /* lstat */
#include "file_io.h"

#include <errno.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

char *lat_read_source_file(const char *path) {
    struct stat st;
    if (stat(path, &st) == 0 && S_ISDIR(st.st_mode)) {
        fprintf(stderr, "error: '%s' is a directory\n", path);
        return NULL;
    }
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "error: cannot open '%s': %s\n", path, strerror(errno));
        return NULL;
    }
    /* Read until EOF instead of seeking for the size, so pipes and /dev/stdin work */
    size_t cap = 4096, len = 0;
    char *text = (char *)malloc(cap);
    while (text) {
        len += fread(text + len, 1, cap - 1 - len, f);
        if (len < cap - 1) break;
        cap *= 2;
        char *grown = (char *)realloc(text, cap);
        if (!grown) free(text);
        text = grown;
    }
    bool read_failed = ferror(f) != 0;
    fclose(f);
    if (!text || read_failed) {
        fprintf(stderr, "error: cannot read '%s': %s\n", path, text ? "read error" : "out of memory");
        free(text);
        return NULL;
    }
    text[len] = '\0';
    if (strlen(text) != len) {
        fprintf(stderr, "error: '%s' contains a NUL byte at offset %zu\n", path, strlen(text));
        free(text);
        return NULL;
    }
    return text;
}

bool lat_same_file(const char *a, const char *b) {
    struct stat sa, sb;
    return stat(a, &sa) == 0 && stat(b, &sb) == 0 && sa.st_dev == sb.st_dev && sa.st_ino == sb.st_ino;
}

/* Remove a half-written output so a later build step cannot mistake it for a finished one.
 * Only regular files: `-o /dev/full` must not delete the device node or a symlink. */
static void discard_partial_output(const char *path) {
    struct stat st;
    if (lstat(path, &st) == 0 && S_ISREG(st.st_mode)) unlink(path);
}

bool lat_close_output(FILE *f, const char *path) {
    errno = 0;
    bool flushed = fflush(f) == 0 && !ferror(f);
    int write_errno = errno;
    bool closed = fclose(f) == 0;
    if (flushed && closed) return true;
    if (flushed) write_errno = errno;
    fprintf(stderr, "error: cannot write '%s': %s\n", path,
            write_errno ? strerror(write_errno) : "write error");
    discard_partial_output(path);
    return false;
}

bool lat_write_output_file(const char *path, const void *data, size_t size) {
    FILE *f = fopen(path, "wb");
    if (!f) {
        fprintf(stderr, "error: cannot write '%s': %s\n", path, strerror(errno));
        return false;
    }
    /* A short write sets the stream's error flag, which lat_close_output reports */
    if (size > 0) (void)!fwrite(data, 1, size, f);
    return lat_close_output(f, path);
}
