#include "lattice_sys.h"
#include "file_io.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * Direct Windows x86-64 PE/COFF Relocatable Object (.obj) Emitter
 *
 * Emits a standards-compliant COFF object (IMAGE_FILE_MACHINE_AMD64 = 0x8664)
 * with .text, .rdata, .bss, IMAGE_REL_AMD64_REL32 relocations, and COFF symbol
 * table — linkable via lld-link, mingw-w64, or MSVC link.exe. With unwind tables it
 * adds .xdata (one UNWIND_INFO per function) and .pdata (RUNTIME_FUNCTION entries), so
 * SEH and C++ exceptions can unwind through the code.
 */

#define IMAGE_FILE_MACHINE_AMD64 0x8664
#define IMAGE_SCN_CNT_CODE       0x00000020u
#define IMAGE_SCN_CNT_INIT_DATA  0x00000040u
#define IMAGE_SCN_CNT_UNINIT     0x00000080u
#define IMAGE_SCN_ALIGN_4BYTES   0x00300000u
#define IMAGE_SCN_ALIGN_16BYTES  0x00500000u
#define IMAGE_SCN_MEM_EXECUTE    0x20000000u
#define IMAGE_SCN_MEM_READ       0x40000000u
#define IMAGE_SCN_MEM_WRITE      0x80000000u
#define IMAGE_REL_AMD64_ADDR32NB 0x0003u
#define IMAGE_REL_AMD64_REL32    0x0004u
#define IMAGE_SYM_CLASS_EXTERNAL 2
#define IMAGE_SYM_CLASS_STATIC   3

static void put_u16(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFF);
    p[1] = (uint8_t)(v >> 8);
}

static void put_u32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFF);
    p[1] = (uint8_t)((v >> 8) & 0xFF);
    p[2] = (uint8_t)((v >> 16) & 0xFF);
    p[3] = (uint8_t)((v >> 24) & 0xFF);
}

static size_t align16(size_t v) { return (v + 15) & ~(size_t)15; }

/* LatElfReloc.r_type of a GOT load (ELF numbering); COFF has no GOT */
#define ELF_R_X86_64_REX_GOTPCRELX 42u

/* ---- Win64 unwind data (.xdata UNWIND_INFO + .pdata RUNTIME_FUNCTION) ---- */

enum {
    UWOP_PUSH_NONVOL = 0,
    UWOP_ALLOC_LARGE = 1,
    UWOP_ALLOC_SMALL = 2,
    UWOP_SET_FPREG   = 3,
    UWOP_SAVE_NONVOL = 4,
    UWOP_SAVE_NONVOL_FAR = 5,
    WIN64_MAX_CODES  = 255,
    WIN64_REG_RBP    = 5,
};

static bool is_prologue_op(const LatUnwindOp *op) {
    switch ((LatUnwindKind)op->kind) {
    case LAT_UNWIND_PUSH:      return op->reg != LAT_UNWIND_NO_REG;
    case LAT_UNWIND_ALLOC:
    case LAT_UNWIND_SET_FRAME:
    case LAT_UNWIND_SAVE_REG:  return true;
    default:                   return false;
    }
}

static uint16_t unwind_code(uint8_t code_offset, uint8_t op, uint8_t info) {
    return (uint16_t)(code_offset | (op << 8) | (info << 12));
}

/* The unwind slots of one prologue instruction, in slot order */
typedef struct {
    uint16_t slot[3];
    int len;
} UnwindCodeGroup;

/*
 * Append the UNWIND_INFO for one function starting at fn_start to xdata. Win64 unwind
 * codes describe only the prologue (the unwinder recognises canonical epilogues), so the
 * function's leading prologue ops are encoded, and later ops may move rsp only once rbp
 * holds the frame. Returns false (after printing why) for frames it cannot describe.
 */
static bool build_unwind_info(uint8_t *xdata, size_t *xdata_len, const char *fn_name,
                              size_t fn_start, const LatUnwindOp *ops, int count) {
    int prologue_len = 0;
    while (prologue_len < count && is_prologue_op(&ops[prologue_len])) prologue_len++;
    if (prologue_len > WIN64_MAX_CODES) {
        fprintf(stderr, "coff error: function '%s' has a prologue too long for Win64 unwind data\n", fn_name);
        return false;
    }

    /* SAVE_NONVOL offsets count from the frame base: rsp when rbp was set, or rsp after
     * the whole prologue without a frame register. depth = CFA - rsp. */
    int32_t depth = 8, base_depth = -1;
    for (int i = 0; i < prologue_len; i++) {
        const LatUnwindOp *op = &ops[i];
        if (op->kind == LAT_UNWIND_PUSH) depth += 8;
        else if (op->kind == LAT_UNWIND_ALLOC) {
            if (op->value < 0) {
                fprintf(stderr, "coff error: function '%s' has negative stack allocation %d in prologue\n",
                        fn_name, op->value);
                return false;
            }
            depth += op->value;
        } else if (op->kind == LAT_UNWIND_SET_FRAME && base_depth < 0) base_depth = depth;
    }
    const bool has_frame_reg = base_depth >= 0;
    if (!has_frame_reg) base_depth = depth;
    for (int i = prologue_len; i < count; i++) {
        if (!has_frame_reg && (ops[i].kind == LAT_UNWIND_PUSH || ops[i].kind == LAT_UNWIND_ALLOC)) {
            fprintf(stderr, "coff error: function '%s' moves rsp after its prologue without a frame "
                            "pointer, which Win64 unwind data cannot describe\n", fn_name);
            return false;
        }
    }

    UnwindCodeGroup groups[WIN64_MAX_CODES];
    int ngroups = 0;
    uint8_t frame_offset = 0, prologue_size = 0;
    size_t prev_offset = fn_start;
    depth = 8;
    for (int i = 0; i < prologue_len; i++) {
        const LatUnwindOp *op = &ops[i];
        if (op->text_offset < prev_offset) {
            fprintf(stderr, "coff error: function '%s' has non-monotonic prologue unwind offsets\n", fn_name);
            return false;
        }
        prev_offset = op->text_offset;
        size_t code_offset = op->text_offset - fn_start;
        if (code_offset > 255) {
            fprintf(stderr, "coff error: function '%s' has a prologue too long for Win64 unwind data\n", fn_name);
            return false;
        }
        const uint8_t off8 = (uint8_t)code_offset;
        UnwindCodeGroup *g = &groups[ngroups];
        g->len = 0;
        if (op->kind == LAT_UNWIND_PUSH) {
            g->slot[g->len++] = unwind_code(off8, UWOP_PUSH_NONVOL, op->reg);
            depth += 8;
        } else if (op->kind == LAT_UNWIND_ALLOC) {
            uint32_t size = (uint32_t)op->value;
            depth += op->value;
            if (size % 8 != 0) {
                fprintf(stderr, "coff error: function '%s' allocates %u bytes, not a multiple of 8\n", fn_name, size);
                return false;
            }
            if (size == 0) {
                /* nothing to undo */
            } else if (size <= 128) {
                g->slot[g->len++] = unwind_code(off8, UWOP_ALLOC_SMALL, (uint8_t)(size / 8 - 1));
            } else if (size / 8 <= 0xFFFF) {
                g->slot[g->len++] = unwind_code(off8, UWOP_ALLOC_LARGE, 0);
                g->slot[g->len++] = (uint16_t)(size / 8);
            } else {
                g->slot[g->len++] = unwind_code(off8, UWOP_ALLOC_LARGE, 1);
                g->slot[g->len++] = (uint16_t)(size & 0xFFFF);
                g->slot[g->len++] = (uint16_t)(size >> 16);
            }
        } else if (op->kind == LAT_UNWIND_SET_FRAME) {
            if (op->reg != WIN64_REG_RBP || op->value < 0 || op->value > 240 || op->value % 16 != 0) {
                fprintf(stderr, "coff error: function '%s' sets a frame pointer Win64 cannot describe\n", fn_name);
                return false;
            }
            frame_offset = (uint8_t)(op->value / 16);
            g->slot[g->len++] = unwind_code(off8, UWOP_SET_FPREG, 0);
        } else { /* LAT_UNWIND_SAVE_REG */
            int32_t from_base = op->value + base_depth - depth;
            if (from_base < 0 || from_base % 8 != 0) {
                fprintf(stderr, "coff error: function '%s' saves a register below its frame base\n", fn_name);
                return false;
            }
            if (from_base / 8 <= 0xFFFF) {
                g->slot[g->len++] = unwind_code(off8, UWOP_SAVE_NONVOL, op->reg);
                g->slot[g->len++] = (uint16_t)(from_base / 8);
            } else {
                g->slot[g->len++] = unwind_code(off8, UWOP_SAVE_NONVOL_FAR, op->reg);
                g->slot[g->len++] = (uint16_t)(from_base & 0xFFFF);
                g->slot[g->len++] = (uint16_t)((uint32_t)from_base >> 16);
            }
        }
        if (g->len > 0) {
            ngroups++;
            prologue_size = off8;
        }
    }

    /* The code array lists the prologue's instructions last first */
    uint8_t *u = xdata + *xdata_len;
    int nslots = 0;
    for (int gi = ngroups - 1; gi >= 0; gi--) {
        for (int j = 0; j < groups[gi].len; j++) put_u16(u + 4 + 2 * nslots++, groups[gi].slot[j]);
    }
    if (nslots > WIN64_MAX_CODES) {
        fprintf(stderr, "coff error: function '%s' needs more than %d unwind codes\n", fn_name, WIN64_MAX_CODES);
        return false;
    }
    u[0] = 1;                                   /* Version 1, no handler flags */
    u[1] = prologue_size;
    u[2] = (uint8_t)nslots;
    u[3] = (uint8_t)((has_frame_reg ? WIN64_REG_RBP : 0) | (frame_offset << 4));
    *xdata_len += 4 + 2 * (size_t)((nslots + 1) & ~1); /* slots padded to an even count */
    return true;
}

/* Largest UNWIND_INFO: header + up to 3 slots per prologue instruction, padded */
#define WIN64_MAX_UNWIND_INFO (4 + 2 * (3 * WIN64_MAX_CODES + 1))

/* IMAGE_SCN_ALIGN_* is a 4-bit field topping out at 8192 bytes (0xE << 20) */
#define COFF_MAX_SECTION_ALIGN   8192u

/* Section alignment flag for align <= COFF_MAX_SECTION_ALIGN (checked by lat_write_coff64_object) */
static uint32_t coff_align_flag(size_t align) {
    if (align <= 16) return IMAGE_SCN_ALIGN_16BYTES;
    uint32_t p = 5; /* 16 = 2^4 -> 5 << 20 */
    size_t a = 16;
    while (a < align && p < 14) { a <<= 1; p++; }
    return p << 20;
}

typedef struct {
    uint8_t *xdata;      /* UNWIND_INFO records */
    size_t xdata_len;
    uint8_t *pdata;      /* RUNTIME_FUNCTION {begin, end, unwind info} RVAs, 12 bytes each */
    uint8_t *relocs;     /* .pdata relocations, 10 bytes each */
    int func_count;
} Win64UnwindTables;

static void free_unwind_tables(Win64UnwindTables *t) {
    free(t->xdata); free(t->pdata); free(t->relocs);
}

static void put_addr32nb_reloc(uint8_t *r, uint32_t offset, uint32_t sym_idx) {
    put_u32(r + 0, offset);
    put_u32(r + 4, sym_idx);
    put_u16(r + 8, IMAGE_REL_AMD64_ADDR32NB);
}

/* Build .xdata/.pdata for every defined function; fn symbols are at 2 + func index and
 * the .xdata section symbol at xdata_sym */
static bool build_unwind_tables(const LatElfObject *obj, uint32_t xdata_sym, Win64UnwindTables *t) {
    memset(t, 0, sizeof(*t));
    int nfuncs = 0;
    int *order = lat_defined_funcs_by_offset(obj, &nfuncs);
    if (!order) return false;
    t->xdata = (uint8_t *)calloc((size_t)nfuncs + 1, WIN64_MAX_UNWIND_INFO);
    t->pdata = (uint8_t *)calloc((size_t)nfuncs + 1, 12);
    t->relocs = (uint8_t *)calloc((size_t)nfuncs * 3 + 1, 10);
    if (!t->xdata || !t->pdata || !t->relocs) { free(order); free_unwind_tables(t); return false; }

    const int op_count = obj->unwind_ops ? obj->unwind_op_count : 0;
    int op_cursor = 0;
    for (int k = 0; k < nfuncs; k++) {
        const LatElfFunc *fn = &obj->funcs[order[k]];
        int first_op = op_cursor;
        while (op_cursor < op_count && obj->unwind_ops[op_cursor].text_offset <= fn->offset + fn->size) op_cursor++;
        size_t info_off = t->xdata_len;
        if (!build_unwind_info(t->xdata, &t->xdata_len, fn->name, fn->offset,
                               obj->unwind_ops + first_op, op_cursor - first_op)) {
            free(order); free_unwind_tables(t);
            return false;
        }
        /* ADDR32NB adds the inline value to the symbol's RVA */
        uint8_t *rf = t->pdata + (size_t)k * 12;
        put_u32(rf + 0, 0);
        put_u32(rf + 4, (uint32_t)fn->size);
        put_u32(rf + 8, (uint32_t)info_off);
        uint32_t fn_sym = (uint32_t)(2 + order[k]);
        put_addr32nb_reloc(t->relocs + (size_t)(3 * k + 0) * 10, (uint32_t)(k * 12 + 0), fn_sym);
        put_addr32nb_reloc(t->relocs + (size_t)(3 * k + 1) * 10, (uint32_t)(k * 12 + 4), fn_sym);
        put_addr32nb_reloc(t->relocs + (size_t)(3 * k + 2) * 10, (uint32_t)(k * 12 + 8), xdata_sym);
    }
    free(order);
    t->func_count = nfuncs;
    return true;
}

bool lat_write_coff64_object(const char *out_path, const LatElfObject *obj) {
    if (obj->bss_align > COFF_MAX_SECTION_ALIGN) {
        /* Clamping would silently under-align the @align globals in .bss */
        fprintf(stderr, "coff error: .bss alignment %zu exceeds the COFF section limit (%u); "
                        "use @align(N) with N <= %u for win64\n",
                obj->bss_align, COFF_MAX_SECTION_ALIGN, COFF_MAX_SECTION_ALIGN);
        return false;
    }
    if (obj->reloc_count > 65535) {
        fprintf(stderr, "coff error: relocation count %d exceeds COFF 16-bit limit (65535)\n", obj->reloc_count);
        return false;
    }
    /* Sections:
     *   [1] .text
     *   [2] .rdata
     *   [3] .bss (optional, always emitted for fixed section numbering)
     *   [4] .xdata, [5] .pdata (with unwind tables)
     *
     * COFF Symbol Table (18 bytes per entry):
     *   [0] .rdata (static section sym, sec=2)
     *   [1] .bss   (static section sym, sec=3)
     *   [2 .. 2+func_count-1] external defined & undefined function symbols
     *   [2+func_count] .xdata (static section sym, sec=4; with unwind tables)
     */
    const bool has_unwind = obj->unwind_tables;
    const int num_sections = has_unwind ? 5 : 3;
    const int num_syms = 2 + obj->func_count + (has_unwind ? 1 : 0);
    const uint32_t xdata_sym = (uint32_t)(2 + obj->func_count);
    Win64UnwindTables unw;
    memset(&unw, 0, sizeof(unw));
    if (has_unwind) {
        if (!build_unwind_tables(obj, xdata_sym, &unw)) return false;
        if (unw.func_count * 3 > 65535) {
            fprintf(stderr, "coff error: %d functions need more .pdata relocations than COFF allows\n",
                    unw.func_count);
            free_unwind_tables(&unw);
            return false;
        }
    }

    /* Build COFF string table (starts with 4-byte total size) */
    size_t strtab_cap = 256;
    for (int i = 0; i < obj->func_count; i++) {
        strtab_cap += strlen(obj->funcs[i].name) + 1;
    }
    uint8_t *strtab = (uint8_t *)calloc(1, strtab_cap);
    if (!strtab) { free_unwind_tables(&unw); return false; }
    size_t strtab_len = 4;

    /* Build COFF symbol table */
    uint8_t *syms = (uint8_t *)calloc((size_t)num_syms, 18);
    if (!syms) { free(strtab); free_unwind_tables(&unw); return false; }

    /* [0] .rdata */
    memcpy(syms + 0, ".rdata", 6);
    put_u16(syms + 12, 2); /* SectionNumber = 2 (.rdata) */
    syms[16] = IMAGE_SYM_CLASS_STATIC;

    /* [1] .bss */
    memcpy(syms + 18, ".bss", 4);
    put_u16(syms + 18 + 12, 3); /* SectionNumber = 3 (.bss) */
    syms[18 + 16] = IMAGE_SYM_CLASS_STATIC;

    for (int i = 0; i < obj->func_count; i++) {
        uint8_t *s = syms + (size_t)(2 + i) * 18;
        const LatElfFunc *fn = &obj->funcs[i];
        size_t nlen = strlen(fn->name);
        if (nlen <= 8) {
            memcpy(s, fn->name, nlen);
        } else {
            put_u32(s + 0, 0);
            put_u32(s + 4, (uint32_t)strtab_len);
            memcpy(strtab + strtab_len, fn->name, nlen + 1);
            strtab_len += nlen + 1;
        }
        if (fn->is_extern) {
            put_u32(s + 8, 0);
            put_u16(s + 12, 0); /* IMAGE_SYM_UNDEFINED */
        } else {
            put_u32(s + 8, (uint32_t)fn->offset);
            put_u16(s + 12, 1); /* Section 1 (.text) */
        }
        put_u16(s + 14, 0x20); /* DT_FCN */
        s[16] = IMAGE_SYM_CLASS_EXTERNAL;
    }
    if (has_unwind) {
        uint8_t *s = syms + (size_t)xdata_sym * 18;
        memcpy(s, ".xdata", 6);
        put_u16(s + 12, 4); /* SectionNumber = 4 (.xdata) */
        s[16] = IMAGE_SYM_CLASS_STATIC;
    }
    put_u32(strtab, (uint32_t)strtab_len);

    /* Copy .text so we can patch COFF REL32 inline addends (COFF stores addend in .text!) */
    size_t text_sz = obj->text_size > 0 ? obj->text_size : 1;
    uint8_t *text_copy = (uint8_t *)calloc(1, text_sz);
    if (!text_copy) { free(syms); free(strtab); free_unwind_tables(&unw); return false; }
    if (obj->text_size > 0) memcpy(text_copy, obj->text, obj->text_size);

    /* Build COFF relocations (10 bytes each) */
    uint8_t *relocs = NULL;
    size_t relocs_sz = (size_t)obj->reloc_count * 10;
    if (obj->reloc_count > 0) {
        relocs = (uint8_t *)calloc((size_t)obj->reloc_count, 10);
        if (!relocs) { free(text_copy); free(syms); free(strtab); free_unwind_tables(&unw); return false; }
        for (int i = 0; i < obj->reloc_count; i++) {
            const LatElfReloc *r = &obj->relocs[i];
            uint32_t sym_idx;
            if (r->sym_index == -1) sym_idx = 0;      /* .rdata */
            else if (r->sym_index == -2) sym_idx = 1; /* .bss */
            else sym_idx = (uint32_t)(2 + r->sym_index);

            /* COFF REL32 adds the 32-bit displacement already in .text (no separate r_addend);
             * ELF addend was (target_off - 4), so COFF inline disp is (addend + 4). */
            int32_t inline_disp = (int32_t)(r->addend + 4);
            if (r->r_type == ELF_R_X86_64_REX_GOTPCRELX && r->text_offset >= 2 &&
                text_copy[r->text_offset - 2] == 0x8B) {
                text_copy[r->text_offset - 2] = 0x8D; /* no GOT: mov reg, [sym] -> lea reg, [sym] */
            }
            if (r->text_offset + 4 <= text_sz) {
                put_u32(text_copy + r->text_offset, (uint32_t)inline_disp);
            }
            uint8_t *cr = relocs + (size_t)i * 10;
            put_u32(cr + 0, (uint32_t)r->text_offset);
            put_u32(cr + 4, sym_idx);
            put_u16(cr + 8, IMAGE_REL_AMD64_REL32);
        }
    }

    size_t rdata_sz = obj->rodata_size > 0 ? obj->rodata_size : 1;
    size_t hdr_size = 20 + (size_t)num_sections * 40;
    size_t text_off   = align16(hdr_size);
    size_t reloc_off  = text_off + text_sz;
    size_t rdata_off  = align16(reloc_off + relocs_sz);
    size_t pdata_sz   = (size_t)unw.func_count * 12;
    size_t pdata_relocs_sz = (size_t)unw.func_count * 3 * 10;
    size_t xdata_off  = align16(rdata_off + rdata_sz);
    size_t pdata_off  = align16(xdata_off + unw.xdata_len);
    size_t pdata_reloc_off = pdata_off + pdata_sz;
    size_t symtab_off = align16(pdata_reloc_off + pdata_relocs_sz);
    size_t total_sz   = symtab_off + (size_t)num_syms * 18 + strtab_len;

    uint8_t *filebuf = (uint8_t *)calloc(1, total_sz);
    if (!filebuf) { free(relocs); free(text_copy); free(syms); free(strtab); free_unwind_tables(&unw); return false; }

    /* COFF File Header (20 bytes) */
    put_u16(filebuf + 0, IMAGE_FILE_MACHINE_AMD64);
    put_u16(filebuf + 2, (uint16_t)num_sections);
    put_u32(filebuf + 8, (uint32_t)symtab_off);
    put_u32(filebuf + 12, (uint32_t)num_syms);

    /* Section Header 1: .text (40 bytes) */
    uint8_t *sh1 = filebuf + 20;
    memcpy(sh1, ".text", 5);
    put_u32(sh1 + 16, (uint32_t)text_sz);
    put_u32(sh1 + 20, (uint32_t)text_off);
    put_u32(sh1 + 24, obj->reloc_count > 0 ? (uint32_t)reloc_off : 0);
    put_u16(sh1 + 32, (uint16_t)obj->reloc_count);
    put_u32(sh1 + 36, IMAGE_SCN_CNT_CODE | IMAGE_SCN_ALIGN_16BYTES |
                      IMAGE_SCN_MEM_EXECUTE | IMAGE_SCN_MEM_READ);

    /* Section Header 2: .rdata */
    uint8_t *sh2 = filebuf + 60;
    memcpy(sh2, ".rdata", 6);
    put_u32(sh2 + 16, (uint32_t)rdata_sz);
    put_u32(sh2 + 20, (uint32_t)rdata_off);
    put_u32(sh2 + 36, IMAGE_SCN_CNT_INIT_DATA | IMAGE_SCN_ALIGN_16BYTES | IMAGE_SCN_MEM_READ);

    /* Section Header 3: .bss */
    uint8_t *sh3 = filebuf + 100;
    memcpy(sh3, ".bss", 4);
    put_u32(sh3 + 16, (uint32_t)obj->bss_size);
    put_u32(sh3 + 36, IMAGE_SCN_CNT_UNINIT | coff_align_flag(obj->bss_align) |
                      IMAGE_SCN_MEM_READ | IMAGE_SCN_MEM_WRITE);

    if (has_unwind) {
        uint8_t *sh4 = filebuf + 140;
        memcpy(sh4, ".xdata", 6);
        put_u32(sh4 + 16, (uint32_t)unw.xdata_len);
        put_u32(sh4 + 20, (uint32_t)xdata_off);
        put_u32(sh4 + 36, IMAGE_SCN_CNT_INIT_DATA | IMAGE_SCN_ALIGN_4BYTES | IMAGE_SCN_MEM_READ);

        uint8_t *sh5 = filebuf + 180;
        memcpy(sh5, ".pdata", 6);
        put_u32(sh5 + 16, (uint32_t)pdata_sz);
        put_u32(sh5 + 20, (uint32_t)pdata_off);
        put_u32(sh5 + 24, unw.func_count > 0 ? (uint32_t)pdata_reloc_off : 0);
        put_u16(sh5 + 32, (uint16_t)(unw.func_count * 3));
        put_u32(sh5 + 36, IMAGE_SCN_CNT_INIT_DATA | IMAGE_SCN_ALIGN_4BYTES | IMAGE_SCN_MEM_READ);

        memcpy(filebuf + xdata_off, unw.xdata, unw.xdata_len);
        memcpy(filebuf + pdata_off, unw.pdata, pdata_sz);
        memcpy(filebuf + pdata_reloc_off, unw.relocs, pdata_relocs_sz);
    }

    memcpy(filebuf + text_off, text_copy, text_sz);
    if (relocs_sz > 0) memcpy(filebuf + reloc_off, relocs, relocs_sz);
    if (obj->rodata_size > 0) memcpy(filebuf + rdata_off, obj->rodata, obj->rodata_size);
    memcpy(filebuf + symtab_off, syms, (size_t)num_syms * 18);
    memcpy(filebuf + symtab_off + (size_t)num_syms * 18, strtab, strtab_len);

    bool ok = lat_write_output_file(out_path, filebuf, total_sz);

    free(filebuf);
    free(relocs);
    free(text_copy);
    free(syms);
    free(strtab);
    free_unwind_tables(&unw);
    return ok;
}
