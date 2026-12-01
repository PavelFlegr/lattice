#ifndef LATTICE_SYS_H
#define LATTICE_SYS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "lattice.h" /* LatUnwindOp */

/*
 * Plane-0 Systems Layer ("fn" + "extern fn" + "const")
 *
 * Provides the minimal, explicit low-level systems core needed to write
 * standalone native programs and self-host the Lattice compiler itself.
 */

typedef struct {
    char name[64];
    size_t offset;
    size_t size;
    bool is_extern;
} LatElfFunc;

typedef struct {
    size_t text_offset; /* offset in .text where 32-bit disp sits */
    int sym_index;      /* >=0: funcs[idx], -1: .rodata section sym, -2: .bss section sym */
    uint32_t r_type;    /* R_X86_64_PLT32 (4), R_X86_64_PC32 (2), or R_X86_64_REX_GOTPCRELX (42)
                           on the disp32 of a `mov reg, [rip + disp32]` (REX.W 8B modrm) */
    int64_t addend;
} LatElfReloc;

typedef struct {
    size_t text_offset;
    int line;
    int file_index;     /* index into LatElfObject.source_files; ignored when
                           source_file_count == 0 (all lines in source_file) */
} LatLineEntry;

typedef struct {
    const uint8_t *text;
    size_t text_size;
    const uint8_t *rodata;
    size_t rodata_size;
    size_t bss_size;
    size_t bss_align;
    const LatElfFunc *funcs;
    int func_count;
    const LatElfReloc *relocs;
    int reloc_count;
    const char *source_file;          /* main file: DWARF compile-unit name */
    const char *const *source_files;  /* optional per-file table (main + imports) */
    int source_file_count;
    const LatLineEntry *lines;
    int line_count;
    /* x86-64 frame descriptions, sorted by text_offset. Each op belongs to the defined
     * function whose range (offset, offset + size] contains it; a function without ops is
     * frameless. */
    bool unwind_tables;               /* emit unwind tables for every defined function */
    const LatUnwindOp *unwind_ops;
    int unwind_op_count;
    uint16_t e_machine; /* 0 = EM_X86_64, EM_AARCH64 (183) for ARM64 */
    /* Thread-local globals: zero-initialised, in .tbss. A relocation whose sym_index is
     * LAT_TLS_SYM(k) refers to tls_syms[k] (a local STT_TLS symbol); only ELF objects
     * (lat_write_elf64_multi) can carry them. */
    size_t tbss_size;
    size_t tbss_align;
    const struct LatTlsSym *tls_syms;
    int tls_sym_count;
} LatElfObject;

typedef struct LatTlsSym {
    char name[64];
    size_t offset;  /* in .tbss */
    size_t size;
} LatTlsSym;

/* sym_index of a relocation against thread-local tls_syms[k] */
#define LAT_TLS_SYM_BASE (-100)
#define LAT_TLS_SYM(k) (LAT_TLS_SYM_BASE - (k))
#define R_X86_64_GOTTPOFF_TYPE 22u /* mov reg, [rip + sym@GOTTPOFF] (initial-exec TLS) */

/* Where an FDE's pc_begin field (in .eh_frame) must point: .text + text_off */
typedef struct {
    size_t field_off;
    size_t text_off;
} LatEhFramePcRef;

/* Indices of the defined, non-empty functions in address order (malloc'd; NULL on OOM) */
int *lat_defined_funcs_by_offset(const LatElfObject *obj, int *out_count);

/* Build .eh_frame contents (one CIE, one FDE per defined function) from obj->unwind_ops.
 * ptr_size is 4 (pcrel sdata4, ELF) or 8 (pcrel absptr, Mach-O). pc_begin fields are left
 * zero; *out_refs lists them for the caller to relocate. Returns NULL on failure. */
uint8_t *lat_build_eh_frame(const LatElfObject *obj, int ptr_size, size_t *out_len,
                            LatEhFramePcRef **out_refs, int *out_ref_count);

/* elf_emit.c & coff_emit.c */
/* True when any relocation targets the given section pseudo-symbol (-1 or -2) */
bool lat_obj_references_section(const LatElfObject *obj, int section_sym_index);
bool lat_write_elf64_multi(const char *out_path, const LatElfObject *obj);
bool lat_write_elf64_exe(const char *out_path, const LatElfObject *obj,
                         const char *entry_name);
bool lat_write_coff64_object(const char *out_path, const LatElfObject *obj);
bool lat_write_macho64_multi(const char *out_path, const LatElfObject *obj, bool is_arm64);

/* C header binding generator (cbindgen.c) */
typedef enum {
    BG_TARGET_LINUX = 0, /* x86-64 SysV, LP64 (the default) */
    BG_TARGET_WIN64,     /* x86-64 Windows, LLP64: long is 32 bits, wchar_t 16 */
    BG_TARGET_MACOS,     /* x86-64 macOS: LP64 like Linux, Mach-O symbols */
} BgTarget;

typedef struct {
    bool use_preprocessor;          /* run `$CC -E` first (default); --no-cpp turns it off */
    BgTarget target;
    const char *const *cpp_args;    /* -I/-D/-U/-isystem/-isysroot/-include flags passed through */
    int cpp_arg_count;
} BgOptions;
int lat_cmd_bindgen(const char *header_path, const char *out_path, const BgOptions *opts);

typedef struct {
    bool link_exe;
    bool freestanding;
    bool win64;
    bool macos_x64;
    bool sanitize;
    bool direct_elf;
    bool mcmodel_kernel;
    bool no_red_zone;
    bool no_sse;
    bool return_thunk;
    bool safe_default;
    const char *ldflags; /* space-separated linker words, or NULL */
} LatCompileOpts;

/* lats_frontend.c (unified .lats S-expression canonical frontend with defmacro) */
/* Plane-0 declarations the lowered text always starts with (no newline, so line numbers hold) */
extern const char lat_lats_lowered_prelude[];
bool lat_lower_lats_source(const char *lats_src, const char *path, char **out_lat_src);
bool lat_lower_lats_source_ex(const char *lats_src, const char *path, char **out_lat_src,
                              bool report_undeclared_calls);

/* unified_compiler.c (unified Plane 0 + Plane 1/2 optimizing compiler) */
bool lat_compile_unified_opts(const char *in_path, const char *out_path,
                              const LatCompileOpts *opts);
bool lat_compile_unified(const char *in_path, const char *out_path,
                         bool link_exe, bool freestanding, bool win64,
                         bool sanitize, bool direct_elf);

#endif /* LATTICE_SYS_H */
