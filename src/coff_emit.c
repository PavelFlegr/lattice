#include "lattice_sys.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * Direct Windows x86-64 PE/COFF Relocatable Object (.obj) Emitter
 *
 * Emits a standards-compliant COFF object (IMAGE_FILE_MACHINE_AMD64 = 0x8664)
 * with .text, .rdata, .bss, IMAGE_REL_AMD64_REL32 relocations, and COFF symbol
 * table — linkable via lld-link, mingw-w64, or MSVC link.exe.
 */

#define IMAGE_FILE_MACHINE_AMD64 0x8664
#define IMAGE_SCN_CNT_CODE       0x00000020u
#define IMAGE_SCN_CNT_INIT_DATA  0x00000040u
#define IMAGE_SCN_CNT_UNINIT     0x00000080u
#define IMAGE_SCN_ALIGN_16BYTES  0x00500000u
#define IMAGE_SCN_MEM_EXECUTE    0x20000000u
#define IMAGE_SCN_MEM_READ       0x40000000u
#define IMAGE_SCN_MEM_WRITE      0x80000000u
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
     *
     * COFF Symbol Table (18 bytes per entry):
     *   [0] .rdata (static section sym, sec=2)
     *   [1] .bss   (static section sym, sec=3)
     *   [2 .. 2+func_count-1] external defined & undefined function symbols
     */
    const int num_sections = 3;
    const int num_syms = 2 + obj->func_count;

    /* Build COFF string table (starts with 4-byte total size) */
    size_t strtab_cap = 256;
    for (int i = 0; i < obj->func_count; i++) {
        strtab_cap += strlen(obj->funcs[i].name) + 1;
    }
    uint8_t *strtab = (uint8_t *)calloc(1, strtab_cap);
    if (!strtab) return false;
    size_t strtab_len = 4;

    /* Build COFF symbol table */
    uint8_t *syms = (uint8_t *)calloc((size_t)num_syms, 18);
    if (!syms) { free(strtab); return false; }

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
    put_u32(strtab, (uint32_t)strtab_len);

    /* Copy .text so we can patch COFF REL32 inline addends (COFF stores addend in .text!) */
    size_t text_sz = obj->text_size > 0 ? obj->text_size : 1;
    uint8_t *text_copy = (uint8_t *)calloc(1, text_sz);
    if (!text_copy) { free(syms); free(strtab); return false; }
    if (obj->text_size > 0) memcpy(text_copy, obj->text, obj->text_size);

    /* Build COFF relocations (10 bytes each) */
    uint8_t *relocs = NULL;
    size_t relocs_sz = (size_t)obj->reloc_count * 10;
    if (obj->reloc_count > 0) {
        relocs = (uint8_t *)calloc((size_t)obj->reloc_count, 10);
        if (!relocs) { free(text_copy); free(syms); free(strtab); return false; }
        for (int i = 0; i < obj->reloc_count; i++) {
            const LatElfReloc *r = &obj->relocs[i];
            uint32_t sym_idx;
            if (r->sym_index == -1) sym_idx = 0;      /* .rdata */
            else if (r->sym_index == -2) sym_idx = 1; /* .bss */
            else sym_idx = (uint32_t)(2 + r->sym_index);

            /* COFF REL32 adds the 32-bit displacement already in .text (no separate r_addend);
             * ELF addend was (target_off - 4), so COFF inline disp is (addend + 4). */
            int32_t inline_disp = (int32_t)(r->addend + 4);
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
    size_t symtab_off = align16(rdata_off + rdata_sz);
    size_t total_sz   = symtab_off + (size_t)num_syms * 18 + strtab_len;

    uint8_t *filebuf = (uint8_t *)calloc(1, total_sz);
    if (!filebuf) { free(relocs); free(text_copy); free(syms); free(strtab); return false; }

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

    memcpy(filebuf + text_off, text_copy, text_sz);
    if (relocs_sz > 0) memcpy(filebuf + reloc_off, relocs, relocs_sz);
    if (obj->rodata_size > 0) memcpy(filebuf + rdata_off, obj->rodata, obj->rodata_size);
    memcpy(filebuf + symtab_off, syms, (size_t)num_syms * 18);
    memcpy(filebuf + symtab_off + (size_t)num_syms * 18, strtab, strtab_len);

    FILE *f = fopen(out_path, "wb");
    bool ok = false;
    if (f) {
        ok = (fwrite(filebuf, 1, total_sz, f) == total_sz);
        fclose(f);
    }

    free(filebuf);
    free(relocs);
    free(text_copy);
    free(syms);
    free(strtab);
    return ok;
}
