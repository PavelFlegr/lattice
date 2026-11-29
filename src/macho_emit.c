#include "lattice.h"
#include "lattice_sys.h"
#include "file_io.h"

#include <elf.h> /* EM_AARCH64 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * Direct Zero-Dependency macOS Mach-O 64-bit Relocatable Object (.o) Writer
 *
 * Supports both:
 *   - Apple Silicon (CPU_TYPE_ARM64  = 0x0100000C)
 *   - Intel macOS   (CPU_TYPE_X86_64 = 0x01000007)
 *
 * Emits MH_OBJECT with LC_SEGMENT_64 (__TEXT/__text, __TEXT/__const, __TEXT/__eh_frame,
 * __DATA/__bss),
 * LC_BUILD_VERSION (macOS 14.0), LC_SYMTAB (underscore-prefixed Mach-O ABI symbols),
 * and Mach-O x86-64/arm64 relocations.
 */

#define MH_MAGIC_64               0xFEEDFACFu
#define MH_OBJECT                 1u

#define CPU_TYPE_X86_64           0x01000007u
#define CPU_SUBTYPE_X86_64_ALL    3u
#define CPU_TYPE_ARM64            0x0100000Cu
#define CPU_SUBTYPE_ARM64_ALL     0u

#define LC_SYMTAB                 0x02u
#define LC_SEGMENT_64             0x19u
#define LC_BUILD_VERSION          0x32u

#define S_ZEROFILL                0x1u
#define S_COALESCED               0xBu
#define S_ATTR_NO_TOC             0x40000000u
#define S_ATTR_STRIP_STATIC_SYMS  0x20000000u
#define S_ATTR_LIVE_SUPPORT       0x08000000u
#define S_ATTR_PURE_INSTRUCTIONS  0x80000000u
#define S_ATTR_SOME_INSTRUCTIONS  0x00000400u

#define N_UNDF                    0x00u
#define N_SECT                    0x0Eu
#define N_EXT                     0x01u

#define X86_64_RELOC_SIGNED       1u
#define X86_64_RELOC_BRANCH       2u
#define X86_64_RELOC_GOT_LOAD     3u

/* LatElfReloc.r_type values (ELF numbering) */
#define ELF_R_X86_64_PLT32        4u
#define ELF_R_X86_64_REX_GOTPCRELX 42u

typedef struct {
    uint32_t magic, cputype, cpusubtype, filetype, ncmds, sizeofcmds, flags, reserved;
} MachHeader64;

typedef struct {
    uint32_t cmd, cmdsize;
    char     segname[16];
    uint64_t vmaddr, vmsize, fileoff, filesize;
    uint32_t maxprot, initprot, nsects, flags;
} SegmentCmd64;

typedef struct {
    char     sectname[16];
    char     segname[16];
    uint64_t addr, size;
    uint32_t offset, align, reloff, nreloc, flags, reserved1, reserved2, reserved3;
} Section64;

typedef struct {
    uint32_t cmd, cmdsize, platform, minos, sdk, ntools;
} BuildVersionCmd;

typedef struct {
    uint32_t cmd, cmdsize, symoff, nsyms, stroff, strsize;
} SymtabCmd;

typedef struct {
    uint32_t n_strx;
    uint8_t  n_type, n_sect;
    uint16_t n_desc;
    uint64_t n_value;
} Nlist64;

typedef struct {
    int32_t  r_address;
    uint32_t r_info;
} MachReloc;

static size_t m_align(size_t v, size_t a) { return (v + a - 1) & ~(a - 1); }

static uint32_t log2_u32(size_t a) {
    uint32_t p = 0;
    while ((1ULL << p) < a && p < 16) p++;
    return p;
}

bool lat_write_macho64_multi(const char *out_path, const LatElfObject *obj, bool is_arm64) {
    /* A section referenced by a relocation must exist (and get its L_ symbol)
     * even when empty, e.g. a zero-size global; otherwise the reloc would fall
     * back to symbol 0, an unrelated symbol. */
    bool has_ro  = obj->rodata_size > 0 || lat_obj_references_section(obj, -1);
    bool has_bss = obj->bss_size > 0 || lat_obj_references_section(obj, -2);
    bool has_eh  = obj->unwind_tables;
    uint32_t nsects = 1u + (has_ro ? 1u : 0u) + (has_eh ? 1u : 0u) + (has_bss ? 1u : 0u);
    uint8_t ro_sect_idx  = has_ro ? 2 : 0;
    uint8_t bss_sect_idx = has_bss ? (uint8_t)nsects : 0;

    /* DWARF CFI for every function. ld64 and ld64.lld resolve an FDE's pc_begin from its
     * pc-relative value and the section addresses, so it needs no relocation, and they
     * derive the compact unwind entries from the FDEs. */
    uint8_t *eh = NULL;
    size_t eh_size = 0;
    LatEhFramePcRef *eh_refs = NULL;
    int eh_ref_count = 0;
    if (has_eh) {
        eh = lat_build_eh_frame(obj, 8, &eh_size, &eh_refs, &eh_ref_count);
        if (!eh) return false;
    }

    /* Copy .text so we can patch in-place Mach-O PC-relative addends */
    uint8_t *text_copy = (uint8_t *)malloc(obj->text_size ? obj->text_size : 1);
    if (!text_copy) { free(eh); free(eh_refs); return false; }
    if (obj->text_size > 0) memcpy(text_copy, obj->text, obj->text_size);

    /* Virtual layout inside the object (starting at vmaddr 0) */
    uint64_t text_vm = 0;
    uint64_t ro_vm   = m_align(obj->text_size, 16);
    uint64_t eh_vm   = m_align(ro_vm + (has_ro ? obj->rodata_size : 0), 8);
    uint64_t bss_align = obj->bss_align > 16 ? obj->bss_align : 16;
    uint64_t bss_vm  = m_align(eh_vm + eh_size, bss_align);
    for (int i = 0; i < eh_ref_count; i++) {
        int64_t pc_rel = (int64_t)(text_vm + eh_refs[i].text_off) - (int64_t)(eh_vm + eh_refs[i].field_off);
        memcpy(eh + eh_refs[i].field_off, &pc_rel, 8);
    }
    free(eh_refs);
    uint64_t total_vm = bss_vm + (has_bss ? obj->bss_size : 0);

    /* Build symbol table: [optional L_rodata, optional L_bss, then all funcs with '_' prefix] */
    int extra_syms = (has_ro ? 1 : 0) + (has_bss ? 1 : 0);
    int ro_sym_idx  = has_ro ? 0 : -1;
    int bss_sym_idx = has_bss ? (has_ro ? 1 : 0) : -1;
    int nsyms = extra_syms + obj->func_count;

    size_t str_cap = 256 + (size_t)nsyms * 80;
    char *strtab = (char *)calloc(1, str_cap);
    Nlist64 *syms = (Nlist64 *)calloc((size_t)(nsyms > 0 ? nsyms : 1), sizeof(Nlist64));
    if (!strtab || !syms) { free(text_copy); free(strtab); free(syms); free(eh); return false; }

    size_t str_len = 1; /* byte 0 is NUL */
    if (has_ro) {
        syms[ro_sym_idx].n_strx  = (uint32_t)str_len;
        syms[ro_sym_idx].n_type  = N_SECT;
        syms[ro_sym_idx].n_sect  = ro_sect_idx;
        syms[ro_sym_idx].n_value = ro_vm;
        memcpy(strtab + str_len, "L_rodata", 9);
        str_len += 9;
    }
    if (has_bss) {
        syms[bss_sym_idx].n_strx  = (uint32_t)str_len;
        syms[bss_sym_idx].n_type  = N_SECT;
        syms[bss_sym_idx].n_sect  = bss_sect_idx;
        syms[bss_sym_idx].n_value = bss_vm;
        memcpy(strtab + str_len, "L_bss", 6);
        str_len += 6;
    }
    for (int i = 0; i < obj->func_count; i++) {
        Nlist64 *nl = &syms[extra_syms + i];
        nl->n_strx = (uint32_t)str_len;
        strtab[str_len++] = '_'; /* macOS Mach-O C ABI underscore prefix */
        size_t l = strlen(obj->funcs[i].name);
        memcpy(strtab + str_len, obj->funcs[i].name, l + 1);
        str_len += l + 1;
        if (obj->funcs[i].is_extern) {
            nl->n_type  = N_UNDF | N_EXT;
            nl->n_sect  = 0;
            nl->n_value = 0;
        } else {
            nl->n_type  = N_SECT | N_EXT;
            nl->n_sect  = 1;
            nl->n_value = text_vm + obj->funcs[i].offset;
        }
    }

    /* Build Mach-O relocations for __text */
    MachReloc *mrels = NULL;
    uint32_t nreloc = (uint32_t)obj->reloc_count;
    if (is_arm64 && nreloc > 0) {
        /* Relocation patching and r_info below use x86-64 encodings; emitting them
         * into an ARM64 object would corrupt 32-bit AArch64 instructions. */
        fprintf(stderr, "macho error: ARM64 relocations are not supported (%u relocations)\n", nreloc);
        free(text_copy); free(strtab); free(syms); free(eh);
        return false;
    }
    if (nreloc > 0) {
        mrels = (MachReloc *)calloc(nreloc, sizeof(MachReloc));
        if (!mrels) { free(text_copy); free(strtab); free(syms); free(eh); return false; }
        for (uint32_t i = 0; i < nreloc; i++) {
            const LatElfReloc *r = &obj->relocs[i];
            uint32_t symnum = 0;
            uint32_t rtype = (r->r_type == ELF_R_X86_64_PLT32) ? X86_64_RELOC_BRANCH
                           : (r->r_type == ELF_R_X86_64_REX_GOTPCRELX) ? X86_64_RELOC_GOT_LOAD
                           : X86_64_RELOC_SIGNED;
            int32_t disp = (int32_t)(r->addend + 4);
            if (r->sym_index == -1 && ro_sym_idx >= 0) {
                symnum = (uint32_t)ro_sym_idx;
                rtype = X86_64_RELOC_SIGNED;
            } else if (r->sym_index == -2 && bss_sym_idx >= 0) {
                symnum = (uint32_t)bss_sym_idx;
                rtype = X86_64_RELOC_SIGNED;
            } else if (r->sym_index >= 0) {
                symnum = (uint32_t)(extra_syms + r->sym_index);
            }
            if (r->text_offset + 4 <= obj->text_size) {
                /* Always overwrite placeholder bytes even when disp == 0 */
                memcpy(text_copy + r->text_offset, &disp, 4);
            }
            mrels[i].r_address = (int32_t)r->text_offset;
            /* symnum(24) | pcrel(1<<24) | length=2(2<<25) | extern(1<<27) | type(<<28) */
            mrels[i].r_info = (symnum & 0x00FFFFFFu) | (1u << 24) | (2u << 25) | (1u << 27) | ((rtype & 0xFu) << 28);
        }
    }

    /* Compute file offsets */
    uint32_t seg_cmd_sz = (uint32_t)(sizeof(SegmentCmd64) + nsects * sizeof(Section64));
    uint32_t sizeofcmds = seg_cmd_sz + (uint32_t)sizeof(BuildVersionCmd) + (uint32_t)sizeof(SymtabCmd);
    size_t hdr_end = sizeof(MachHeader64) + sizeofcmds;
    size_t text_off = m_align(hdr_end, 16);
    size_t ro_off   = m_align(text_off + obj->text_size, 16);
    size_t eh_off   = m_align(ro_off + (has_ro ? obj->rodata_size : 0), 8);
    size_t seg_file_end = eh_off + eh_size;
    size_t rel_off  = m_align(seg_file_end, 8);
    size_t sym_off  = m_align(rel_off + (size_t)nreloc * sizeof(MachReloc), 8);
    size_t str_off  = sym_off + (size_t)nsyms * sizeof(Nlist64);
    size_t file_sz  = m_align(str_off + str_len, 8);

    uint8_t *img = (uint8_t *)calloc(1, file_sz);
    if (!img) { free(text_copy); free(strtab); free(syms); free(mrels); free(eh); return false; }

    /* 1. Mach-O Header */
    MachHeader64 mh;
    memset(&mh, 0, sizeof(mh));
    mh.magic      = MH_MAGIC_64;
    mh.cputype    = is_arm64 ? CPU_TYPE_ARM64 : CPU_TYPE_X86_64;
    mh.cpusubtype = is_arm64 ? CPU_SUBTYPE_ARM64_ALL : CPU_SUBTYPE_X86_64_ALL;
    mh.filetype   = MH_OBJECT;
    mh.ncmds      = 3;
    mh.sizeofcmds = sizeofcmds;
    /* No MH_SUBSECTIONS_VIA_SYMBOLS: parallel-plan dispatchers reach their
     * __lat_w_* workers through unrelocated rip-relative displacements, so ld64
     * must not reorder or dead-strip individual functions. */
    mh.flags      = 0;

    /* 2. LC_SEGMENT_64 + Sections */
    SegmentCmd64 seg;
    memset(&seg, 0, sizeof(seg));
    seg.cmd      = LC_SEGMENT_64;
    seg.cmdsize  = seg_cmd_sz;
    seg.vmaddr   = 0;
    seg.vmsize   = total_vm;
    seg.fileoff  = text_off;
    seg.filesize = seg_file_end - text_off;
    seg.maxprot  = 7;
    seg.initprot = 7;
    seg.nsects   = nsects;

    Section64 secs[4];
    memset(secs, 0, sizeof(secs));
    memcpy(secs[0].sectname, "__text", 6);
    memcpy(secs[0].segname,  "__TEXT", 6);
    secs[0].addr   = text_vm;
    secs[0].size   = obj->text_size;
    secs[0].offset = (uint32_t)text_off;
    secs[0].align  = 4;
    secs[0].reloff = nreloc ? (uint32_t)rel_off : 0;
    secs[0].nreloc = nreloc;
    secs[0].flags  = S_ATTR_PURE_INSTRUCTIONS | S_ATTR_SOME_INSTRUCTIONS;

    int si = 1;
    if (has_ro) {
        memcpy(secs[si].sectname, "__const", 7);
        memcpy(secs[si].segname,  "__TEXT", 6);
        secs[si].addr   = ro_vm;
        secs[si].size   = obj->rodata_size;
        secs[si].offset = (uint32_t)ro_off;
        secs[si].align  = 4;
        si++;
    }
    if (has_eh) {
        memcpy(secs[si].sectname, "__eh_frame", 10);
        memcpy(secs[si].segname,  "__TEXT", 6);
        secs[si].addr   = eh_vm;
        secs[si].size   = eh_size;
        secs[si].offset = (uint32_t)eh_off;
        secs[si].align  = 3;
        secs[si].flags  = S_COALESCED | S_ATTR_NO_TOC | S_ATTR_STRIP_STATIC_SYMS | S_ATTR_LIVE_SUPPORT;
        si++;
    }
    if (has_bss) {
        memcpy(secs[si].sectname, "__bss", 5);
        memcpy(secs[si].segname,  "__DATA", 6);
        secs[si].addr   = bss_vm;
        secs[si].size   = obj->bss_size;
        secs[si].offset = 0;
        secs[si].align  = log2_u32(bss_align);
        secs[si].flags  = S_ZEROFILL;
    }

    /* 3. LC_BUILD_VERSION (macOS 14.0) */
    BuildVersionCmd bv;
    memset(&bv, 0, sizeof(bv));
    bv.cmd      = LC_BUILD_VERSION;
    bv.cmdsize  = sizeof(BuildVersionCmd);
    bv.platform = 1; /* PLATFORM_MACOS */
    bv.minos    = 0x000E0000u;
    bv.sdk      = 0x000E0000u;

    /* 4. LC_SYMTAB */
    SymtabCmd st;
    memset(&st, 0, sizeof(st));
    st.cmd     = LC_SYMTAB;
    st.cmdsize = sizeof(SymtabCmd);
    st.symoff  = (uint32_t)sym_off;
    st.nsyms   = (uint32_t)nsyms;
    st.stroff  = (uint32_t)str_off;
    st.strsize = (uint32_t)str_len;

    size_t pos = 0;
    memcpy(img + pos, &mh, sizeof(mh));   pos += sizeof(mh);
    memcpy(img + pos, &seg, sizeof(seg)); pos += sizeof(seg);
    memcpy(img + pos, secs, nsects * sizeof(Section64)); pos += nsects * sizeof(Section64);
    memcpy(img + pos, &bv, sizeof(bv));   pos += sizeof(bv);
    memcpy(img + pos, &st, sizeof(st));

    if (obj->text_size > 0) memcpy(img + text_off, text_copy, obj->text_size);
    if (obj->rodata_size > 0) memcpy(img + ro_off, obj->rodata, obj->rodata_size);
    if (has_eh) memcpy(img + eh_off, eh, eh_size);
    if (nreloc > 0) memcpy(img + rel_off, mrels, (size_t)nreloc * sizeof(MachReloc));
    if (nsyms > 0) memcpy(img + sym_off, syms, (size_t)nsyms * sizeof(Nlist64));
    memcpy(img + str_off, strtab, str_len);

    bool ok = lat_write_output_file(out_path, img, file_sz);

    free(img); free(text_copy); free(strtab); free(syms); free(mrels); free(eh);
    return ok;
}

bool lat_write_macho64_object(const char *out_path, const char *symbol_name,
                              const LatCompiled *kernel, bool is_arm64) {
    LatElfFunc fn;
    memset(&fn, 0, sizeof(fn));
    size_t len = strlen(symbol_name);
    if (len >= sizeof(fn.name)) len = sizeof(fn.name) - 1;
    memcpy(fn.name, symbol_name, len);
    fn.offset = 0;
    fn.size = kernel->code_size;
    fn.is_extern = false;

    LatElfObject obj;
    memset(&obj, 0, sizeof(obj));
    obj.text = kernel->code;
    obj.text_size = kernel->code_size;
    obj.funcs = &fn;
    obj.func_count = 1;
    obj.unwind_tables = true;
    obj.e_machine = is_arm64 ? EM_AARCH64 : 0; /* selects the CIE; arm64 kernels have no ops */
    obj.unwind_ops = kernel->unwind_ops;
    obj.unwind_op_count = kernel->unwind_op_count;
    return lat_write_macho64_multi(out_path, &obj, is_arm64);
}
