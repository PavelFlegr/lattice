#ifndef LATTICE_FILE_IO_H
#define LATTICE_FILE_IO_H

#include <stdbool.h>
#include <stddef.h>
#include <stdio.h>

/* Whole contents of a source file as a NUL-terminated string the caller frees. Returns NULL
 * after printing why: unreadable, a directory, or containing a NUL byte (every parser here
 * works on C strings, so anything after it would silently vanish from the program). */
char *lat_read_source_file(const char *path);

/* True when both paths exist and name the same file, however they are spelled */
bool lat_same_file(const char *a, const char *b);

/* Close a stream opened on output file `path`. False (after printing why, and removing the
 * truncated file) unless every byte was written: a full disk often only shows up when
 * fclose flushes the last buffer. */
bool lat_close_output(FILE *f, const char *path);

/* Create or replace `path` with `size` bytes of `data`; false after printing why */
bool lat_write_output_file(const char *path, const void *data, size_t size);

#endif /* LATTICE_FILE_IO_H */
