#define _POSIX_C_SOURCE 200809L /* getcwd */

#include "lattice.h"
#include "lattice_sys.h"
#include "file_io.h"

#include <elf.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

/*
 * Direct ELF64 Emitter for Linux x86-64:
 *   - lat_write_elf64_multi: relocatable .o with .text, .rodata, .rela.text,
 *     .symtab, .strtab, .shstrtab, .note.GNU-stack, optional .bss, and
 *     optional DWARF v4 line info (.debug_line, .debug_info compile unit,
 *     .debug_abbrev, and their .rela.* sections).
 *   - lat_write_elf64_exe: built-in linker emitting a directly executable
 *     standalone Linux x86-64 ELF64 binary (ET_EXEC, zero gcc/ld/libc!).
 */

static size_t align_up(size_t v, size_t align) {
    return (v + align - 1) & ~(align - 1);
}

/* Emit unsigned LEB128 into buffer */
static size_t put_uleb128(uint8_t *dst, uint64_t v) {
    size_t n = 0;
    do {
        uint8_t b = (uint8_t)(v & 0x7Fu);
        v >>= 7;
        if (v != 0) b |= 0x80u;
        dst[n++] = b;
    } while (v != 0);
    return n;
}

/* Emit signed LEB128 into buffer */
static size_t put_sleb128(uint8_t *dst, int64_t v) {
    size_t n = 0;
    bool more = true;
    while (more) {
        uint8_t b = (uint8_t)(v & 0x7F);
        v >>= 7;
        if ((v == 0 && (b & 0x40) == 0) || (v == -1 && (b & 0x40) != 0)) {
            more = false;
        } else {
            b |= 0x80u;
        }
        dst[n++] = b;
    }
    return n;
}

/* DWARF v4 constants used by the minimal debug-info writer below */
enum {
    DW_TAG_compile_unit = 0x11,
    DW_AT_name          = 0x03,
    DW_AT_stmt_list     = 0x10,
    DW_AT_low_pc        = 0x11,
    DW_AT_high_pc       = 0x12,
    DW_AT_comp_dir      = 0x1b,
    DW_AT_producer      = 0x25,
    DW_FORM_addr        = 0x01,
    DW_FORM_data8       = 0x07,
    DW_FORM_string      = 0x08,
    DW_FORM_sec_offset  = 0x17,
    DW_LNS_copy         = 1,
    DW_LNS_advance_pc   = 2,
    DW_LNS_advance_line = 3,
    DW_LNS_set_file     = 4,
    DW_LNE_end_sequence = 1,
    DW_LNE_set_address  = 2,
};

static const char *main_source_name(const LatElfObject *obj) {
    return obj->source_file ? obj->source_file : "input.lats";
}

static bool has_per_file_lines(const LatElfObject *obj) {
    return obj->source_file_count > 0 && obj->source_files != NULL;
}

/* DWARF file numbers are 1-based; lines without a usable file go to file 1 */
static uint64_t dwarf_file_number(const LatElfObject *obj, const LatLineEntry *ln) {
    if (!has_per_file_lines(obj)) return 1;
    if (ln->file_index < 0 || ln->file_index >= obj->source_file_count) return 1;
    return (uint64_t)ln->file_index + 1;
}

/*
 * Build a DWARF v4 .debug_line section.  *out_addr_off receives the offset of
 * the DW_LNE_set_address operand, which is written as 0 and must be relocated
 * against .text by the caller.
 */
static uint8_t *build_dwarf_debug_line(const LatElfObject *obj, size_t *out_len,
                                       size_t *out_addr_off) {
    const bool per_file = has_per_file_lines(obj);
    const int file_count = per_file ? obj->source_file_count : 1;
    /* Worst case per line entry: set_file + advance_pc + advance_line + copy */
    size_t cap = 512 + (size_t)obj->line_count * 32;
    for (int i = 0; i < file_count; i++) {
        cap += strlen(per_file ? obj->source_files[i] : main_source_name(obj)) + 8;
    }
    uint8_t *buf = (uint8_t *)calloc(1, cap);
    if (!buf) return NULL;
    size_t p = 0;

    /* Unit length placeholder (4 bytes, patched at end) */
    p += 4;
    /* Version = 4 (2 bytes) */
    buf[p++] = 4; buf[p++] = 0;
    /* Header length placeholder (4 bytes) */
    size_t hdr_len_off = p;
    p += 4;
    size_t hdr_start = p;

    buf[p++] = 1;  /* minimum_instruction_length = 1 */
    buf[p++] = 1;  /* maximum_operations_per_instruction = 1 */
    buf[p++] = 1;  /* default_is_stmt = 1 */
    buf[p++] = (uint8_t)(int8_t)-5; /* line_base = -5 */
    buf[p++] = 14; /* line_range = 14 */
    buf[p++] = 13; /* opcode_base = 13 */
    /* standard_opcode_lengths[1..12] */
    static const uint8_t std_lens[12] = {0, 1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 1};
    memcpy(buf + p, std_lens, 12);
    p += 12;

    /* include_directories: empty (single NUL); relative paths use comp_dir */
    buf[p++] = 0;

    /* file_names: each "<path>\0", dir=0, mtime=0, size=0, then NUL */
    for (int i = 0; i < file_count; i++) {
        const char *fname = per_file ? obj->source_files[i] : main_source_name(obj);
        size_t flen = strlen(fname);
        memcpy(buf + p, fname, flen + 1);
        p += flen + 1;
        buf[p++] = 0; /* dir_index */
        buf[p++] = 0; /* mtime */
        buf[p++] = 0; /* length */
    }
    buf[p++] = 0; /* end of file_names */

    uint32_t hdr_len = (uint32_t)(p - hdr_start);
    memcpy(buf + hdr_len_off, &hdr_len, 4);

    /* Line number program: DW_LNE_set_address (0, 9, 2, addr64) */
    buf[p++] = 0; buf[p++] = 9; buf[p++] = DW_LNE_set_address;
    *out_addr_off = p;
    p += 8;

    size_t cur_addr = 0;
    int cur_line = 1;
    uint64_t cur_file = 1;
    for (int i = 0; i < obj->line_count; i++) {
        const LatLineEntry *ln = &obj->lines[i];
        if (ln->line < 0) continue; /* line 0 = code without a source line */
        if (ln->text_offset < cur_addr) continue;
        uint64_t file = dwarf_file_number(obj, ln);
        if (file != cur_file) {
            buf[p++] = DW_LNS_set_file;
            p += put_uleb128(buf + p, file);
            cur_file = file;
        }
        size_t d_addr = ln->text_offset - cur_addr;
        int d_line = ln->line - cur_line;
        if (d_addr > 0) {
            buf[p++] = DW_LNS_advance_pc;
            p += put_uleb128(buf + p, (uint64_t)d_addr);
            cur_addr = ln->text_offset;
        }
        if (d_line != 0) {
            buf[p++] = DW_LNS_advance_line;
            p += put_sleb128(buf + p, (int64_t)d_line);
            cur_line = ln->line;
        }
        buf[p++] = DW_LNS_copy;
    }

    /* Advance to end of .text and emit DW_LNE_end_sequence */
    if (obj->text_size > cur_addr) {
        buf[p++] = DW_LNS_advance_pc;
        p += put_uleb128(buf + p, (uint64_t)(obj->text_size - cur_addr));
    }
    buf[p++] = 0; buf[p++] = 1; buf[p++] = DW_LNE_end_sequence;

    uint32_t unit_len = (uint32_t)(p - 4);
    memcpy(buf, &unit_len, 4);
    *out_len = p;
    return buf;
}

/* Abbreviation table for the single compile-unit DIE in .debug_info */
static const uint8_t dwarf_debug_abbrev[] = {
    1, DW_TAG_compile_unit, 0 /* DW_CHILDREN_no */,
    DW_AT_producer,  DW_FORM_string,
    DW_AT_name,      DW_FORM_string,
    DW_AT_comp_dir,  DW_FORM_string,
    DW_AT_stmt_list, DW_FORM_sec_offset,
    DW_AT_low_pc,    DW_FORM_addr,
    DW_AT_high_pc,   DW_FORM_data8, /* DWARF 4: length relative to low_pc */
    0, 0,
    0, /* end of abbreviations */
};

/* Offsets of the .debug_info fields that need relocations */
typedef struct {
    size_t abbrev_off;    /* -> .debug_abbrev (32-bit) */
    size_t stmt_list_off; /* -> .debug_line (32-bit) */
    size_t low_pc_off;    /* -> .text (64-bit) */
} DwarfInfoRelocSites;

/*
 * Build a DWARF v4 .debug_info section holding one DW_TAG_compile_unit that
 * covers all of .text.  gdb and addr2line only find .debug_line through a
 * CU's DW_AT_stmt_list, so without this the line table is ignored.
 */
static uint8_t *build_dwarf_debug_info(const LatElfObject *obj, size_t *out_len,
                                       DwarfInfoRelocSites *sites) {
    static const char producer[] = "Lattice";
    const char *name = main_source_name(obj);
    char cwd[4096];
    const char *comp_dir = getcwd(cwd, sizeof(cwd)) ? cwd : ".";
    size_t name_len = strlen(name) + 1;
    size_t dir_len = strlen(comp_dir) + 1;

    uint8_t *buf = (uint8_t *)calloc(1, 64 + sizeof(producer) + name_len + dir_len);
    if (!buf) return NULL;
    size_t p = 4;                          /* unit_length, patched below */
    buf[p++] = 4; buf[p++] = 0;            /* version 4 */
    sites->abbrev_off = p;  p += 4;        /* debug_abbrev_offset (reloc) */
    buf[p++] = 8;                          /* address_size */
    buf[p++] = 1;                          /* abbrev code 1 */
    memcpy(buf + p, producer, sizeof(producer)); p += sizeof(producer);
    memcpy(buf + p, name, name_len);             p += name_len;
    memcpy(buf + p, comp_dir, dir_len);          p += dir_len;
    sites->stmt_list_off = p;  p += 4;     /* DW_AT_stmt_list (reloc) */
    sites->low_pc_off = p;     p += 8;     /* DW_AT_low_pc (reloc) */
    uint64_t text_len = (uint64_t)obj->text_size;
    memcpy(buf + p, &text_len, 8); p += 8; /* DW_AT_high_pc */

    uint32_t unit_len = (uint32_t)(p - 4);
    memcpy(buf, &unit_len, 4);
    *out_len = p;
    return buf;
}

static Elf64_Rela make_rela(size_t offset, uint32_t sym_idx, uint32_t r_type) {
    Elf64_Rela r;
    r.r_offset = (Elf64_Addr)offset;
    r.r_info   = ELF64_R_INFO(sym_idx, r_type);
    r.r_addend = 0;
    return r;
}

/* ---- .eh_frame: DWARF call frame information for every function ---- */

typedef struct {
    uint8_t *buf;
    size_t len, cap;
    bool oom;
} ByteBuf;

static void bb_reserve(ByteBuf *b, size_t extra) {
    if (b->oom || b->len + extra <= b->cap) return;
    size_t ncap = b->cap ? b->cap * 2 : 1024;
    while (ncap < b->len + extra) ncap *= 2;
    uint8_t *nb = (uint8_t *)realloc(b->buf, ncap);
    if (!nb) { b->oom = true; return; }
    b->buf = nb;
    b->cap = ncap;
}

static void bb_bytes(ByteBuf *b, const void *data, size_t n) {
    bb_reserve(b, n);
    if (b->oom) return;
    memcpy(b->buf + b->len, data, n);
    b->len += n;
}

static void bb_u8(ByteBuf *b, uint8_t v) { bb_bytes(b, &v, 1); }
static void bb_u16(ByteBuf *b, uint16_t v) { bb_bytes(b, &v, 2); }
static void bb_u32(ByteBuf *b, uint32_t v) { bb_bytes(b, &v, 4); }

static void bb_uleb(ByteBuf *b, uint64_t v) {
    uint8_t tmp[10];
    bb_bytes(b, tmp, put_uleb128(tmp, v));
}

static void bb_sleb(ByteBuf *b, int64_t v) {
    uint8_t tmp[10];
    bb_bytes(b, tmp, put_sleb128(tmp, v));
}

static void bb_patch_u32(ByteBuf *b, size_t off, uint32_t v) {
    if (!b->oom) memcpy(b->buf + off, &v, 4);
}

enum {
    DW_CFA_advance_loc     = 0x40,
    DW_CFA_offset          = 0x80,
    DW_CFA_restore         = 0xC0,
    DW_CFA_nop             = 0x00,
    DW_CFA_advance_loc1    = 0x02,
    DW_CFA_advance_loc2    = 0x03,
    DW_CFA_advance_loc4    = 0x04,
    DW_CFA_remember_state  = 0x0A,
    DW_CFA_restore_state   = 0x0B,
    DW_CFA_def_cfa         = 0x0C,
    DW_CFA_def_cfa_offset  = 0x0E,
    DW_EH_PE_absptr        = 0x00,
    DW_EH_PE_pcrel         = 0x10,
    DW_EH_PE_sdata4        = 0x0B,
    DWARF_REG_RBP          = 6,
    DWARF_REG_RSP          = 7,
    DWARF_REG_RA           = 16,
    DWARF_REG_A64_LR       = 30, /* x30, the AArch64 link register */
    DWARF_REG_A64_SP       = 31,
    CFI_MAX_EPILOGUE_NEST  = 8,
};

/* DWARF register number of each x86-64 hardware register encoding */
static const uint8_t DWARF_REG_OF_HW[16] = { 0, 2, 1, 3, 7, 6, 4, 5, 8, 9, 10, 11, 12, 13, 14, 15 };

static bool is_callee_saved_hw(int reg) {
    return reg == 3 || reg == 5 || (reg >= 12 && reg <= 15); /* rbx, rbp, r12-r15 */
}

/* Where the CFA (the caller's rsp before its call) is, relative to rsp or rbp */
typedef struct {
    bool on_rbp;
    int32_t sp_depth; /* CFA - rsp */
    int32_t fp_depth; /* CFA - rbp, once a frame pointer is set */
} CfaState;

static void cfi_advance(ByteBuf *b, size_t delta) {
    if (delta == 0) return;
    if (delta < 64) {
        bb_u8(b, (uint8_t)(DW_CFA_advance_loc | delta));
    } else if (delta <= 0xFF) {
        bb_u8(b, DW_CFA_advance_loc1); bb_u8(b, (uint8_t)delta);
    } else if (delta <= 0xFFFF) {
        bb_u8(b, DW_CFA_advance_loc2); bb_u16(b, (uint16_t)delta);
    } else {
        bb_u8(b, DW_CFA_advance_loc4); bb_u32(b, (uint32_t)delta);
    }
}

static void cfi_def_cfa(ByteBuf *b, int dwarf_reg, int32_t offset) {
    bb_u8(b, DW_CFA_def_cfa); bb_uleb(b, (uint64_t)dwarf_reg); bb_uleb(b, (uint64_t)offset);
}

/* Register saved at CFA - cfa_distance (data alignment factor is -8) */
static bool cfi_saved_at(ByteBuf *b, int hw_reg, int32_t cfa_distance) {
    if (cfa_distance <= 0 || cfa_distance % 8 != 0) return false;
    bb_u8(b, (uint8_t)(DW_CFA_offset | DWARF_REG_OF_HW[hw_reg])); bb_uleb(b, (uint64_t)(cfa_distance / 8));
    return true;
}

/* rsp moved while it locates the CFA */
static void cfi_sp_moved(ByteBuf *b, const CfaState *st) {
    if (!st->on_rbp) { bb_u8(b, DW_CFA_def_cfa_offset); bb_uleb(b, (uint64_t)st->sp_depth); }
}

/* Translate one function's unwind ops into CFA instructions. False on ops that do not
 * form a well-nested frame (an internal error in a code generator). */
static bool build_fde_program(ByteBuf *out, size_t fn_start, const LatUnwindOp *ops, int count) {
    CfaState st = { false, 8, 0 };
    CfaState saved[CFI_MAX_EPILOGUE_NEST];
    int saved_count = 0;
    size_t loc = fn_start;
    ByteBuf insn = { NULL, 0, 0, false }; /* CFA instructions for the current op */
    ByteBuf *b = &insn;
    bool ok = true;
    for (int i = 0; i < count && ok; i++) {
        const LatUnwindOp *op = &ops[i];
        if (op->text_offset < loc) { ok = false; break; }
        bool saved_reg = op->reg < 16 && is_callee_saved_hw(op->reg);
        insn.len = 0;
        switch ((LatUnwindKind)op->kind) {
        case LAT_UNWIND_PUSH:
            st.sp_depth += 8;
            cfi_sp_moved(b, &st);
            if (saved_reg && !cfi_saved_at(b, op->reg, st.sp_depth)) ok = false;
            break;
        case LAT_UNWIND_POP:
            st.sp_depth -= 8;
            if (op->reg == 5 && st.on_rbp) {
                st.on_rbp = false; /* pop rbp: the frame pointer is gone */
                cfi_def_cfa(b, DWARF_REG_RSP, st.sp_depth);
            } else {
                cfi_sp_moved(b, &st);
            }
            if (saved_reg) bb_u8(b, (uint8_t)(DW_CFA_restore | DWARF_REG_OF_HW[op->reg]));
            break;
        case LAT_UNWIND_ALLOC:
            st.sp_depth += op->value;
            cfi_sp_moved(b, &st);
            break;
        case LAT_UNWIND_FREE:
            st.sp_depth -= op->value;
            cfi_sp_moved(b, &st);
            break;
        case LAT_UNWIND_SET_FRAME:
            st.on_rbp = true;
            st.fp_depth = st.sp_depth - op->value;
            cfi_def_cfa(b, DWARF_REG_RBP, st.fp_depth);
            break;
        case LAT_UNWIND_SP_FROM_FRAME:
            ok = st.on_rbp;
            st.sp_depth = st.fp_depth - op->value;
            break;
        case LAT_UNWIND_SAVE_REG:
            ok = saved_reg && cfi_saved_at(b, op->reg, st.sp_depth - op->value);
            break;
        case LAT_UNWIND_RESTORE_REG:
            ok = saved_reg;
            if (ok) bb_u8(b, (uint8_t)(DW_CFA_restore | DWARF_REG_OF_HW[op->reg]));
            break;
        case LAT_UNWIND_EPILOGUE_BEGIN:
            ok = saved_count < CFI_MAX_EPILOGUE_NEST;
            if (ok) saved[saved_count++] = st;
            bb_u8(b, DW_CFA_remember_state);
            break;
        case LAT_UNWIND_EPILOGUE_END:
            ok = saved_count > 0;
            if (ok) st = saved[--saved_count];
            bb_u8(b, DW_CFA_restore_state);
            break;
        default:
            ok = false;
            break;
        }
        if (st.sp_depth < 8) ok = false;
        /* Ops that leave the rule table unchanged (e.g. rsp moves under an rbp-based CFA)
         * need no location advance either */
        if (insn.len > 0) {
            cfi_advance(out, op->text_offset - loc);
            loc = op->text_offset;
            bb_bytes(out, insn.buf, insn.len);
        }
    }
    if (insn.oom) out->oom = true;
    free(insn.buf);
    return ok;
}

static void bb_pad_entry(ByteBuf *b, size_t entry_start, size_t align) {
    while ((b->len - entry_start) % align != 0) bb_u8(b, DW_CFA_nop);
}

int *lat_defined_funcs_by_offset(const LatElfObject *obj, int *out_count) {
    int *order = (int *)malloc((size_t)(obj->func_count > 0 ? obj->func_count : 1) * sizeof(int));
    if (!order) return NULL;
    int n = 0;
    for (int i = 0; i < obj->func_count; i++) {
        if (!obj->funcs[i].is_extern && obj->funcs[i].size > 0) order[n++] = i;
    }
    /* Insertion sort: functions are nearly always emitted in address order already */
    for (int i = 1; i < n; i++) {
        int f = order[i];
        int j = i;
        while (j > 0 && obj->funcs[order[j - 1]].offset > obj->funcs[f].offset) {
            order[j] = order[j - 1];
            j--;
        }
        order[j] = f;
    }
    *out_count = n;
    return order;
}

uint8_t *lat_build_eh_frame(const LatElfObject *obj, int ptr_size, size_t *out_len,
                            LatEhFramePcRef **out_refs, int *out_ref_count) {
    *out_len = 0;
    *out_refs = NULL;
    *out_ref_count = 0;
    int nfuncs = 0;
    int *order = lat_defined_funcs_by_offset(obj, &nfuncs);
    LatEhFramePcRef *refs = (LatEhFramePcRef *)calloc((size_t)(nfuncs > 0 ? nfuncs : 1), sizeof(*refs));
    if (!order || !refs) { free(order); free(refs); return NULL; }

    ByteBuf b = { NULL, 0, 0, false };
    /* CIE: augmentation "zR" (FDE address encoding), code alignment 1, data alignment -8.
     * x86-64: return address in DWARF column 16; at entry CFA = rsp + 8 and the return
     * address is at CFA - 8.
     * AArch64: return address in x30 (column 30), CFA = sp at entry. The arm64 code
     * generator only emits frameless leaves (no sp change, caller-saved registers only),
     * so these initial rules describe every instruction and x30 stays live throughout. */
    const bool is_arm64 = obj->e_machine == EM_AARCH64;
    const uint8_t ptr_encoding = DW_EH_PE_pcrel | (ptr_size == 4 ? DW_EH_PE_sdata4 : DW_EH_PE_absptr);
    bb_u32(&b, 0);                    /* length, patched */
    bb_u32(&b, 0);                    /* CIE id */
    bb_u8(&b, 1);                     /* version */
    bb_bytes(&b, "zR", 3);
    bb_uleb(&b, 1);
    bb_sleb(&b, -8);
    bb_uleb(&b, is_arm64 ? DWARF_REG_A64_LR : DWARF_REG_RA);
    bb_uleb(&b, 1);                   /* augmentation data length */
    bb_u8(&b, ptr_encoding);
    if (is_arm64) {
        cfi_def_cfa(&b, DWARF_REG_A64_SP, 0);
    } else {
        cfi_def_cfa(&b, DWARF_REG_RSP, 8);
        bb_u8(&b, (uint8_t)(DW_CFA_offset | DWARF_REG_RA)); bb_uleb(&b, 1);
    }
    bb_pad_entry(&b, 0, 8);
    bb_patch_u32(&b, 0, (uint32_t)(b.len - 4));

    bool ok = true;
    int op_cursor = 0;
    const int op_count = obj->unwind_ops ? obj->unwind_op_count : 0;
    if (is_arm64 && op_count > 0) {
        /* LatUnwindOp describes x86-64 instructions only */
        fprintf(stderr, "internal error: x86-64 unwind ops in an AArch64 object\n");
        ok = false;
    }
    for (int k = 0; k < nfuncs && ok; k++) {
        const LatElfFunc *fn = &obj->funcs[order[k]];
        size_t start = fn->offset, end = fn->offset + fn->size;
        if (op_cursor < op_count && obj->unwind_ops[op_cursor].text_offset <= start) ok = false;
        int first_op = op_cursor;
        while (op_cursor < op_count && obj->unwind_ops[op_cursor].text_offset <= end) op_cursor++;

        size_t fde_start = b.len;
        bb_u32(&b, 0);                              /* length, patched */
        bb_u32(&b, (uint32_t)(b.len));              /* CIE pointer: back to offset 0 */
        refs[k].field_off = b.len;
        refs[k].text_off = start;
        if (ptr_size == 4) { bb_u32(&b, 0); bb_u32(&b, (uint32_t)fn->size); }
        else { uint64_t zero = 0, size = fn->size; bb_bytes(&b, &zero, 8); bb_bytes(&b, &size, 8); }
        bb_uleb(&b, 0);                             /* augmentation data length */
        if (!build_fde_program(&b, start, obj->unwind_ops + first_op, op_cursor - first_op)) {
            fprintf(stderr, "internal error: malformed frame description for function '%s'\n", fn->name);
            ok = false;
        }
        bb_pad_entry(&b, fde_start, 8);
        bb_patch_u32(&b, fde_start, (uint32_t)(b.len - fde_start - 4));
    }
    if (ok && op_cursor != op_count) {
        fprintf(stderr, "internal error: unwind op at .text+0x%zx lies outside every function\n",
                obj->unwind_ops[op_cursor].text_offset);
        ok = false;
    }
    free(order);
    if (!ok || b.oom) { free(b.buf); free(refs); return NULL; }
    *out_len = b.len;
    *out_refs = refs;
    *out_ref_count = nfuncs;
    return b.buf;
}

bool lat_obj_references_section(const LatElfObject *obj, int section_sym_index) {
    for (int i = 0; i < obj->reloc_count; i++) {
        if (obj->relocs[i].sym_index == section_sym_index) return true;
    }
    return false;
}

bool lat_write_elf64_multi(const char *out_path, const LatElfObject *obj) {
    /*
     * Keep exact 8-section layout (+ .eh_frame/.rela.eh_frame) when there is no .bss
     * and no line info: bootstrap/compiler.lats writes that layout by hand.
     * A zero-size .bss global still has relocations against the .bss section
     * symbol, so the section must exist whenever anything references it.
     */
    const bool has_bss = obj->bss_size > 0 || lat_obj_references_section(obj, -2);
    const bool has_dbg = (obj->line_count > 0 && obj->lines != NULL);
    const bool extended = has_bss || has_dbg;
    /* .eh_frame/.rela.eh_frame are appended after the sections above, so objects
     * without unwind tables keep their layout */
    const bool has_unwind = obj->unwind_tables;

    static const char shstrtab_base[] =
        "\0"
        ".text\0"
        ".rodata\0"
        ".rela.text\0"
        ".symtab\0"
        ".strtab\0"
        ".shstrtab\0"
        ".note.GNU-stack\0";
    static const char shstrtab_ext[] =
        "\0"
        ".text\0"
        ".rodata\0"
        ".rela.text\0"
        ".symtab\0"
        ".strtab\0"
        ".shstrtab\0"
        ".note.GNU-stack\0"
        ".bss\0"
        ".debug_line\0"
        ".rela.debug_line\0"
        ".debug_info\0"
        ".rela.debug_info\0"
        ".debug_abbrev\0";

    /* With unwind tables: the extended names plus ".rela.eh_frame", whose tail also
     * names .eh_frame */
    static const char rela_eh_frame_name[] = ".rela.eh_frame";
    char shstrtab_unwind[sizeof(shstrtab_ext) + sizeof(rela_eh_frame_name)];
    memcpy(shstrtab_unwind, shstrtab_ext, sizeof(shstrtab_ext));
    memcpy(shstrtab_unwind + sizeof(shstrtab_ext), rela_eh_frame_name, sizeof(rela_eh_frame_name));
    const uint32_t sh_relaehframe_off = (uint32_t)sizeof(shstrtab_ext);
    const uint32_t sh_ehframe_off = sh_relaehframe_off + 5; /* skip ".rela" */

    const char *shstrtab_chosen = has_unwind ? shstrtab_unwind : extended ? shstrtab_ext : shstrtab_base;
    const size_t shstrtab_chosen_sz = has_unwind ? sizeof(shstrtab_unwind)
                                    : extended ? sizeof(shstrtab_ext) : sizeof(shstrtab_base);
    /* ".tbss" is appended to whichever name table is in use */
    char shstrtab_tbss[sizeof(shstrtab_unwind) + sizeof(".tbss")];
    memcpy(shstrtab_tbss, shstrtab_chosen, shstrtab_chosen_sz);
    memcpy(shstrtab_tbss + shstrtab_chosen_sz, ".tbss", sizeof(".tbss"));
    const uint32_t sh_tbss_off = (uint32_t)shstrtab_chosen_sz;
    const char *shstrtab = obj->tls_sym_count > 0 ? shstrtab_tbss : shstrtab_chosen;
    const size_t shstrtab_sz = shstrtab_chosen_sz + (obj->tls_sym_count > 0 ? sizeof(".tbss") : 0);

    const uint32_t sh_text_off     = 1;
    const uint32_t sh_rodata_off   = 7;
    const uint32_t sh_rela_off     = 15;
    const uint32_t sh_symtab_off   = 26;
    const uint32_t sh_strtab_off   = 34;
    const uint32_t sh_shstrtab_off = 42;
    const uint32_t sh_gnustack_off = 52;
    const uint32_t sh_bss_off      = 68;
    const uint32_t sh_dbgline_off  = 73;
    const uint32_t sh_reladbgline_off = 85;
    const uint32_t sh_dbginfo_off  = 102;
    const uint32_t sh_reladbginfo_off = 114;
    const uint32_t sh_dbgabbrev_off = 131;

    enum {
        SEC_TEXT     = 1,
        SEC_RODATA   = 2,
        SEC_RELA     = 3,
        SEC_SYMTAB   = 4,
        SEC_STRTAB   = 5,
        SEC_SHSTRTAB = 6,
        SEC_GNUSTACK = 7,
        SEC_BSS      = 8,
        SEC_DBGLINE  = 9,
        SEC_RELA_DBGLINE = 10,
        SEC_DBGINFO  = 11,
        SEC_RELA_DBGINFO = 12,
        SEC_DBGABBREV = 13,
        SEC_MAX_COUNT = 17, /* + .eh_frame, .rela.eh_frame, .tbss */
    };
    const int num_base_sections = has_dbg ? 14 : (has_bss ? 9 : 8);
    const int sec_ehframe = num_base_sections;
    const int sec_rela_ehframe = num_base_sections + 1;
    /* .tbss (thread-locals) comes last, so objects without it keep their layout */
    const bool has_tbss = obj->tls_sym_count > 0;
    const int sec_tbss = num_base_sections + (has_unwind ? 2 : 0);
    const int num_sections = sec_tbss + (has_tbss ? 1 : 0);

    /* Local section symbols; all locals must precede the global symbols */
    enum {
        SYM_RODATA = 1,
        SYM_BSS = 2,       /* extended layout only */
        SYM_TEXT = 3,      /* debug-info layout only (targets of DWARF relocs) */
        SYM_DBGLINE = 4,
        SYM_DBGABBREV = 5,
    };
    int first_global_sym = has_dbg ? 6 : (extended ? 3 : 2);
    /* .eh_frame relocates against the .text section symbol; add one if needed */
    int sym_text = has_dbg ? SYM_TEXT : -1;
    if (has_unwind && !has_dbg) sym_text = first_global_sym++;
    /* one local STT_TLS symbol per thread-local global (TLS relocations name the variable,
     * not the section) */
    const int first_tls_sym = first_global_sym;
    first_global_sym += obj->tls_sym_count;

    /* DWARF relocation types differ per machine */
    const bool is_arm64 = obj->e_machine == EM_AARCH64;
    const uint32_t r_abs64 = is_arm64 ? R_AARCH64_ABS64 : R_X86_64_64;
    const uint32_t r_abs32 = is_arm64 ? R_AARCH64_ABS32 : R_X86_64_32;

    uint8_t *dbgline_buf = NULL, *dbginfo_buf = NULL;
    size_t dbgline_sz = 0, dbginfo_sz = 0;
    Elf64_Rela dbgline_relas[1];
    Elf64_Rela dbginfo_relas[3];
    if (has_dbg) {
        size_t set_address_off = 0;
        DwarfInfoRelocSites sites;
        dbgline_buf = build_dwarf_debug_line(obj, &dbgline_sz, &set_address_off);
        dbginfo_buf = build_dwarf_debug_info(obj, &dbginfo_sz, &sites);
        if (!dbgline_buf || !dbginfo_buf) {
            free(dbgline_buf); free(dbginfo_buf);
            return false;
        }
        dbgline_relas[0] = make_rela(set_address_off, SYM_TEXT, r_abs64);
        dbginfo_relas[0] = make_rela(sites.abbrev_off, SYM_DBGABBREV, r_abs32);
        dbginfo_relas[1] = make_rela(sites.stmt_list_off, SYM_DBGLINE, r_abs32);
        dbginfo_relas[2] = make_rela(sites.low_pc_off, SYM_TEXT, r_abs64);
    }
    const size_t dbgabbrev_sz = has_dbg ? sizeof(dwarf_debug_abbrev) : 0;
    const size_t rela_dbgline_sz = has_dbg ? sizeof(dbgline_relas) : 0;
    const size_t rela_dbginfo_sz = has_dbg ? sizeof(dbginfo_relas) : 0;

    uint8_t *ehframe_buf = NULL;
    size_t ehframe_sz = 0;
    Elf64_Rela *ehframe_relas = NULL;
    int ehframe_rela_count = 0;
    if (has_unwind) {
        LatEhFramePcRef *refs = NULL;
        ehframe_buf = lat_build_eh_frame(obj, 4, &ehframe_sz, &refs, &ehframe_rela_count);
        ehframe_relas = ehframe_buf ? (Elf64_Rela *)calloc((size_t)ehframe_rela_count + 1, sizeof(Elf64_Rela)) : NULL;
        if (!ehframe_relas) {
            free(refs); free(ehframe_buf); free(dbgline_buf); free(dbginfo_buf);
            return false;
        }
        for (int i = 0; i < ehframe_rela_count; i++) {
            ehframe_relas[i] = make_rela(refs[i].field_off, (uint32_t)sym_text,
                                         is_arm64 ? R_AARCH64_PREL32 : R_X86_64_PC32);
            ehframe_relas[i].r_addend = (Elf64_Sxword)refs[i].text_off;
        }
        free(refs);
    }
    const size_t rela_ehframe_sz = (size_t)ehframe_rela_count * sizeof(Elf64_Rela);

    size_t strtab_cap = 256;
    for (int i = 0; i < obj->func_count; i++) {
        strtab_cap += strlen(obj->funcs[i].name) + 1;
    }
    for (int i = 0; i < obj->tls_sym_count; i++) strtab_cap += strlen(obj->tls_syms[i].name) + 1;
    char *strtab = (char *)calloc(1, strtab_cap);
    if (!strtab) { free(dbgline_buf); free(dbginfo_buf); free(ehframe_buf); free(ehframe_relas); return false; }
    size_t strtab_len = 1;

    int num_syms = first_global_sym + obj->func_count;
    Elf64_Sym *syms = (Elf64_Sym *)calloc((size_t)num_syms, sizeof(Elf64_Sym));
    if (!syms) { free(strtab); free(dbgline_buf); free(dbginfo_buf); free(ehframe_buf); free(ehframe_relas); return false; }

    syms[SYM_RODATA].st_info  = ELF64_ST_INFO(STB_LOCAL, STT_SECTION);
    syms[SYM_RODATA].st_shndx = SEC_RODATA;
    if (extended) {
        syms[SYM_BSS].st_info  = ELF64_ST_INFO(STB_LOCAL, STT_SECTION);
        syms[SYM_BSS].st_shndx = SEC_BSS;
    }
    if (sym_text >= 0) {
        syms[sym_text].st_info  = ELF64_ST_INFO(STB_LOCAL, STT_SECTION);
        syms[sym_text].st_shndx = SEC_TEXT;
    }
    if (has_dbg) {
        syms[SYM_DBGLINE].st_info   = ELF64_ST_INFO(STB_LOCAL, STT_SECTION);
        syms[SYM_DBGLINE].st_shndx  = SEC_DBGLINE;
        syms[SYM_DBGABBREV].st_info  = ELF64_ST_INFO(STB_LOCAL, STT_SECTION);
        syms[SYM_DBGABBREV].st_shndx = SEC_DBGABBREV;
    }

    for (int i = 0; i < obj->tls_sym_count; i++) {
        Elf64_Sym *s = &syms[first_tls_sym + i];
        s->st_name = (Elf64_Word)strtab_len;
        size_t nlen = strlen(obj->tls_syms[i].name);
        memcpy(strtab + strtab_len, obj->tls_syms[i].name, nlen + 1);
        strtab_len += nlen + 1;
        s->st_info  = ELF64_ST_INFO(STB_LOCAL, STT_TLS);
        s->st_shndx = (Elf64_Half)sec_tbss;
        s->st_value = (Elf64_Addr)obj->tls_syms[i].offset;
        s->st_size  = (Elf64_Xword)obj->tls_syms[i].size;
    }

    for (int i = 0; i < obj->func_count; i++) {
        const LatElfFunc *fn = &obj->funcs[i];
        Elf64_Sym *s = &syms[first_global_sym + i];
        s->st_name = (Elf64_Word)strtab_len;
        size_t nlen = strlen(fn->name);
        memcpy(strtab + strtab_len, fn->name, nlen + 1);
        strtab_len += nlen + 1;

        if (fn->is_extern) {
            s->st_info  = ELF64_ST_INFO(STB_GLOBAL, STT_NOTYPE);
            s->st_shndx = SHN_UNDEF;
            s->st_value = 0;
            s->st_size  = 0;
        } else {
            s->st_info  = ELF64_ST_INFO(STB_GLOBAL, STT_FUNC);
            s->st_shndx = SEC_TEXT;
            s->st_value = (Elf64_Addr)fn->offset;
            s->st_size  = (Elf64_Xword)fn->size;
        }
    }

    size_t rela_size = (size_t)obj->reloc_count * sizeof(Elf64_Rela);
    Elf64_Rela *relas = NULL;
    if (obj->reloc_count > 0) {
        relas = (Elf64_Rela *)calloc((size_t)obj->reloc_count, sizeof(Elf64_Rela));
        if (!relas) { free(syms); free(strtab); free(dbgline_buf); free(dbginfo_buf); free(ehframe_buf); free(ehframe_relas); return false; }
        for (int i = 0; i < obj->reloc_count; i++) {
            const LatElfReloc *r = &obj->relocs[i];
            uint32_t sym_idx;
            if (r->sym_index == -1) sym_idx = SYM_RODATA;
            else if (r->sym_index == -2) sym_idx = SYM_BSS;
            else if (r->sym_index <= LAT_TLS_SYM_BASE) sym_idx = (uint32_t)(first_tls_sym + (LAT_TLS_SYM_BASE - r->sym_index));
            else sym_idx = (uint32_t)(first_global_sym + r->sym_index);
            relas[i].r_offset = (Elf64_Addr)r->text_offset;
            relas[i].r_info   = ELF64_R_INFO(sym_idx, r->r_type);
            relas[i].r_addend = (Elf64_Sxword)r->addend;
        }
    }

    size_t rodata_sz = obj->rodata_size > 0 ? obj->rodata_size : 1;
    size_t symtab_sz = (size_t)num_syms * sizeof(Elf64_Sym);

    size_t text_off     = align_up(sizeof(Elf64_Ehdr), 16);
    size_t rodata_off   = align_up(text_off + obj->text_size, 16);
    size_t rela_off     = align_up(rodata_off + rodata_sz, 8);
    size_t symtab_off   = align_up(rela_off + rela_size, 8);
    size_t strtab_off   = symtab_off + symtab_sz;
    size_t shstrtab_off = strtab_off + strtab_len;
    size_t dbgline_off  = shstrtab_off + shstrtab_sz;
    size_t rela_dbgline_off = align_up(dbgline_off + dbgline_sz, 8);
    size_t dbginfo_off  = rela_dbgline_off + rela_dbgline_sz;
    size_t rela_dbginfo_off = align_up(dbginfo_off + dbginfo_sz, 8);
    size_t dbgabbrev_off = rela_dbginfo_off + rela_dbginfo_sz;
    size_t ehframe_off  = align_up(dbgabbrev_off + dbgabbrev_sz, 8);
    size_t rela_ehframe_off = align_up(ehframe_off + ehframe_sz, 8);
    size_t shdr_off     = align_up(rela_ehframe_off + rela_ehframe_sz, 8);

    Elf64_Ehdr ehdr;
    memset(&ehdr, 0, sizeof(ehdr));
    memcpy(ehdr.e_ident, ELFMAG, SELFMAG);
    ehdr.e_ident[EI_CLASS]   = ELFCLASS64;
    ehdr.e_ident[EI_DATA]    = ELFDATA2LSB;
    ehdr.e_ident[EI_VERSION] = EV_CURRENT;
    ehdr.e_type      = ET_REL;
    ehdr.e_machine   = obj->e_machine ? obj->e_machine : EM_X86_64;
    ehdr.e_version   = EV_CURRENT;
    ehdr.e_shoff     = (Elf64_Off)shdr_off;
    ehdr.e_ehsize    = sizeof(Elf64_Ehdr);
    ehdr.e_shentsize = sizeof(Elf64_Shdr);
    ehdr.e_shnum     = (Elf64_Half)num_sections;
    ehdr.e_shstrndx  = SEC_SHSTRTAB;

    Elf64_Shdr shdrs[SEC_MAX_COUNT];
    memset(shdrs, 0, sizeof(shdrs));

    shdrs[SEC_TEXT].sh_name      = sh_text_off;
    shdrs[SEC_TEXT].sh_type      = SHT_PROGBITS;
    shdrs[SEC_TEXT].sh_flags     = SHF_ALLOC | SHF_EXECINSTR;
    shdrs[SEC_TEXT].sh_offset    = (Elf64_Off)text_off;
    shdrs[SEC_TEXT].sh_size      = (Elf64_Xword)obj->text_size;
    shdrs[SEC_TEXT].sh_addralign = 16;

    shdrs[SEC_RODATA].sh_name      = sh_rodata_off;
    shdrs[SEC_RODATA].sh_type      = SHT_PROGBITS;
    shdrs[SEC_RODATA].sh_flags     = SHF_ALLOC;
    shdrs[SEC_RODATA].sh_offset    = (Elf64_Off)rodata_off;
    shdrs[SEC_RODATA].sh_size      = (Elf64_Xword)rodata_sz;
    shdrs[SEC_RODATA].sh_addralign = 16;

    shdrs[SEC_RELA].sh_name      = sh_rela_off;
    shdrs[SEC_RELA].sh_type      = SHT_RELA;
    shdrs[SEC_RELA].sh_offset    = (Elf64_Off)rela_off;
    shdrs[SEC_RELA].sh_size      = (Elf64_Xword)rela_size;
    shdrs[SEC_RELA].sh_link      = SEC_SYMTAB;
    shdrs[SEC_RELA].sh_info      = SEC_TEXT;
    shdrs[SEC_RELA].sh_addralign = 8;
    shdrs[SEC_RELA].sh_entsize   = sizeof(Elf64_Rela);

    shdrs[SEC_SYMTAB].sh_name      = sh_symtab_off;
    shdrs[SEC_SYMTAB].sh_type      = SHT_SYMTAB;
    shdrs[SEC_SYMTAB].sh_offset    = (Elf64_Off)symtab_off;
    shdrs[SEC_SYMTAB].sh_size      = (Elf64_Xword)symtab_sz;
    shdrs[SEC_SYMTAB].sh_link      = SEC_STRTAB;
    shdrs[SEC_SYMTAB].sh_info      = (Elf64_Word)first_global_sym;
    shdrs[SEC_SYMTAB].sh_addralign = 8;
    shdrs[SEC_SYMTAB].sh_entsize   = sizeof(Elf64_Sym);

    shdrs[SEC_STRTAB].sh_name      = sh_strtab_off;
    shdrs[SEC_STRTAB].sh_type      = SHT_STRTAB;
    shdrs[SEC_STRTAB].sh_offset    = (Elf64_Off)strtab_off;
    shdrs[SEC_STRTAB].sh_size      = (Elf64_Xword)strtab_len;
    shdrs[SEC_STRTAB].sh_addralign = 1;

    shdrs[SEC_SHSTRTAB].sh_name      = sh_shstrtab_off;
    shdrs[SEC_SHSTRTAB].sh_type      = SHT_STRTAB;
    shdrs[SEC_SHSTRTAB].sh_offset    = (Elf64_Off)shstrtab_off;
    shdrs[SEC_SHSTRTAB].sh_size      = (Elf64_Xword)shstrtab_sz;
    shdrs[SEC_SHSTRTAB].sh_addralign = 1;

    shdrs[SEC_GNUSTACK].sh_name      = sh_gnustack_off;
    shdrs[SEC_GNUSTACK].sh_type      = SHT_PROGBITS;
    shdrs[SEC_GNUSTACK].sh_offset    = (Elf64_Off)shdr_off;
    shdrs[SEC_GNUSTACK].sh_size      = 0;
    shdrs[SEC_GNUSTACK].sh_addralign = 1;

    if (extended) {
        shdrs[SEC_BSS].sh_name      = sh_bss_off;
        shdrs[SEC_BSS].sh_type      = SHT_NOBITS;
        shdrs[SEC_BSS].sh_flags     = SHF_ALLOC | SHF_WRITE;
        shdrs[SEC_BSS].sh_offset    = (Elf64_Off)shdr_off;
        shdrs[SEC_BSS].sh_size      = (Elf64_Xword)obj->bss_size;
        shdrs[SEC_BSS].sh_addralign = (Elf64_Xword)(obj->bss_align > 16 ? obj->bss_align : 16);
    }
    if (has_dbg) {
        shdrs[SEC_DBGLINE].sh_name      = sh_dbgline_off;
        shdrs[SEC_DBGLINE].sh_type      = SHT_PROGBITS;
        shdrs[SEC_DBGLINE].sh_offset    = (Elf64_Off)dbgline_off;
        shdrs[SEC_DBGLINE].sh_size      = (Elf64_Xword)dbgline_sz;
        shdrs[SEC_DBGLINE].sh_addralign = 1;

        shdrs[SEC_RELA_DBGLINE].sh_name      = sh_reladbgline_off;
        shdrs[SEC_RELA_DBGLINE].sh_type      = SHT_RELA;
        shdrs[SEC_RELA_DBGLINE].sh_flags     = SHF_INFO_LINK;
        shdrs[SEC_RELA_DBGLINE].sh_offset    = (Elf64_Off)rela_dbgline_off;
        shdrs[SEC_RELA_DBGLINE].sh_size      = (Elf64_Xword)rela_dbgline_sz;
        shdrs[SEC_RELA_DBGLINE].sh_link      = SEC_SYMTAB;
        shdrs[SEC_RELA_DBGLINE].sh_info      = SEC_DBGLINE;
        shdrs[SEC_RELA_DBGLINE].sh_addralign = 8;
        shdrs[SEC_RELA_DBGLINE].sh_entsize   = sizeof(Elf64_Rela);

        shdrs[SEC_DBGINFO].sh_name      = sh_dbginfo_off;
        shdrs[SEC_DBGINFO].sh_type      = SHT_PROGBITS;
        shdrs[SEC_DBGINFO].sh_offset    = (Elf64_Off)dbginfo_off;
        shdrs[SEC_DBGINFO].sh_size      = (Elf64_Xword)dbginfo_sz;
        shdrs[SEC_DBGINFO].sh_addralign = 1;

        shdrs[SEC_RELA_DBGINFO].sh_name      = sh_reladbginfo_off;
        shdrs[SEC_RELA_DBGINFO].sh_type      = SHT_RELA;
        shdrs[SEC_RELA_DBGINFO].sh_flags     = SHF_INFO_LINK;
        shdrs[SEC_RELA_DBGINFO].sh_offset    = (Elf64_Off)rela_dbginfo_off;
        shdrs[SEC_RELA_DBGINFO].sh_size      = (Elf64_Xword)rela_dbginfo_sz;
        shdrs[SEC_RELA_DBGINFO].sh_link      = SEC_SYMTAB;
        shdrs[SEC_RELA_DBGINFO].sh_info      = SEC_DBGINFO;
        shdrs[SEC_RELA_DBGINFO].sh_addralign = 8;
        shdrs[SEC_RELA_DBGINFO].sh_entsize   = sizeof(Elf64_Rela);

        shdrs[SEC_DBGABBREV].sh_name      = sh_dbgabbrev_off;
        shdrs[SEC_DBGABBREV].sh_type      = SHT_PROGBITS;
        shdrs[SEC_DBGABBREV].sh_offset    = (Elf64_Off)dbgabbrev_off;
        shdrs[SEC_DBGABBREV].sh_size      = (Elf64_Xword)dbgabbrev_sz;
        shdrs[SEC_DBGABBREV].sh_addralign = 1;
    }
    if (has_unwind) {
        shdrs[sec_ehframe].sh_name      = sh_ehframe_off;
        shdrs[sec_ehframe].sh_type      = is_arm64 ? SHT_PROGBITS : SHT_X86_64_UNWIND;
        shdrs[sec_ehframe].sh_flags     = SHF_ALLOC;
        shdrs[sec_ehframe].sh_offset    = (Elf64_Off)ehframe_off;
        shdrs[sec_ehframe].sh_size      = (Elf64_Xword)ehframe_sz;
        shdrs[sec_ehframe].sh_addralign = 8;

        shdrs[sec_rela_ehframe].sh_name      = sh_relaehframe_off;
        shdrs[sec_rela_ehframe].sh_type      = SHT_RELA;
        shdrs[sec_rela_ehframe].sh_flags     = SHF_INFO_LINK;
        shdrs[sec_rela_ehframe].sh_offset    = (Elf64_Off)rela_ehframe_off;
        shdrs[sec_rela_ehframe].sh_size      = (Elf64_Xword)rela_ehframe_sz;
        shdrs[sec_rela_ehframe].sh_link      = SEC_SYMTAB;
        shdrs[sec_rela_ehframe].sh_info      = (Elf64_Word)sec_ehframe;
        shdrs[sec_rela_ehframe].sh_addralign = 8;
        shdrs[sec_rela_ehframe].sh_entsize   = sizeof(Elf64_Rela);
    }

    if (has_tbss) {
        shdrs[sec_tbss].sh_name      = sh_tbss_off;
        shdrs[sec_tbss].sh_type      = SHT_NOBITS;
        shdrs[sec_tbss].sh_flags     = SHF_ALLOC | SHF_WRITE | SHF_TLS;
        shdrs[sec_tbss].sh_offset    = (Elf64_Off)shdr_off;
        shdrs[sec_tbss].sh_size      = (Elf64_Xword)obj->tbss_size;
        shdrs[sec_tbss].sh_addralign = (Elf64_Xword)(obj->tbss_align > 8 ? obj->tbss_align : 8);
    }

    size_t shdrs_bytes = (size_t)num_sections * sizeof(Elf64_Shdr);
    size_t total_size = shdr_off + shdrs_bytes;
    uint8_t *filebuf = (uint8_t *)calloc(1, total_size);
    if (!filebuf) {
        free(relas); free(syms); free(strtab); free(dbgline_buf); free(dbginfo_buf); free(ehframe_buf); free(ehframe_relas);
        return false;
    }

    memcpy(filebuf, &ehdr, sizeof(ehdr));
    if (obj->text_size > 0) memcpy(filebuf + text_off, obj->text, obj->text_size);
    if (obj->rodata_size > 0) memcpy(filebuf + rodata_off, obj->rodata, obj->rodata_size);
    if (rela_size > 0) memcpy(filebuf + rela_off, relas, rela_size);
    memcpy(filebuf + symtab_off, syms, symtab_sz);
    memcpy(filebuf + strtab_off, strtab, strtab_len);
    memcpy(filebuf + shstrtab_off, shstrtab, shstrtab_sz);
    if (has_dbg) {
        memcpy(filebuf + dbgline_off, dbgline_buf, dbgline_sz);
        memcpy(filebuf + rela_dbgline_off, dbgline_relas, rela_dbgline_sz);
        memcpy(filebuf + dbginfo_off, dbginfo_buf, dbginfo_sz);
        memcpy(filebuf + rela_dbginfo_off, dbginfo_relas, rela_dbginfo_sz);
        memcpy(filebuf + dbgabbrev_off, dwarf_debug_abbrev, dbgabbrev_sz);
    }
    if (has_unwind) {
        memcpy(filebuf + ehframe_off, ehframe_buf, ehframe_sz);
        if (rela_ehframe_sz > 0) memcpy(filebuf + rela_ehframe_off, ehframe_relas, rela_ehframe_sz);
    }
    memcpy(filebuf + shdr_off, shdrs, shdrs_bytes);

    bool ok = lat_write_output_file(out_path, filebuf, total_size);

    free(filebuf); free(relas); free(syms); free(strtab); free(dbgline_buf); free(dbginfo_buf); free(ehframe_buf); free(ehframe_relas);
    return ok;
}

/*
 * Built-In Direct Linux x86-64 ELF64 Executable Linker (ET_EXEC, zero gcc/ld/libc!)
 *
 * Resolves all internal function & .rodata/.bss relocations in-memory and writes
 * a standalone executable Linux binary with a 16-byte `_start` stub that calls
 * `entry_name` and exits via Linux `sys_exit` (syscall 60).
 *
 * Segments (each starts on its own page, file offset == vaddr - base):
 *   R+X  ELF/program headers, _start stub, .text
 *   R    .rodata
 *   RW   .bss (zero-fill only; omitted when empty)
 */
bool lat_write_elf64_exe(const char *out_path, const LatElfObject *obj,
                         const char *entry_name) {
    if (obj->e_machine != 0 && obj->e_machine != EM_X86_64) {
        fprintf(stderr, "direct-elf error: unsupported e_machine %u (only x86-64 is supported)\n",
                (unsigned)obj->e_machine);
        return false;
    }

    int entry_idx = -1;
    for (int i = 0; i < obj->func_count; i++) {
        if (!obj->funcs[i].is_extern && strcmp(obj->funcs[i].name, entry_name) == 0) {
            entry_idx = i;
            break;
        }
    }
    if (entry_idx < 0) {
        fprintf(stderr, "direct-elf error: entry function '%s' not defined\n", entry_name);
        return false;
    }

    const uint64_t BASE_VADDR = 0x400000ULL;
    const size_t PAGE = 0x1000;
    /* Map a RW .bss page whenever .bss is non-empty or referenced by a relocation
     * (e.g. a zero-size global), so resolved .bss addresses always land in mapped memory. */
    const bool has_bss = obj->bss_size > 0 || lat_obj_references_section(obj, -2);
    const int phnum = has_bss ? 4 : 3;
    const size_t HDR_SIZE = sizeof(Elf64_Ehdr) + (size_t)phnum * sizeof(Elf64_Phdr);
    const size_t STUB_OFF = align_up(HDR_SIZE, 16);
    const size_t STUB_LEN = 32;
    const size_t TEXT_OFF = STUB_OFF + STUB_LEN;
    const size_t TEXT_END = TEXT_OFF + obj->text_size;
    const size_t RODATA_OFF = align_up(TEXT_END, PAGE);
    const size_t RODATA_SZ = obj->rodata_size > 0 ? obj->rodata_size : 1;
    const size_t FILESZ = RODATA_OFF + RODATA_SZ;
    const size_t bss_align = obj->bss_align > PAGE ? obj->bss_align : PAGE;
    const size_t BSS_OFF = align_up(FILESZ, bss_align); /* vaddr - base; not in the file */

    uint8_t *buf = (uint8_t *)calloc(1, FILESZ);
    if (!buf) return false;

    /* Copy .text & .rodata */
    if (obj->text_size > 0) memcpy(buf + TEXT_OFF, obj->text, obj->text_size);
    if (obj->rodata_size > 0) memcpy(buf + RODATA_OFF, obj->rodata, obj->rodata_size);

    /* Emit _start stub. The kernel enters with argc at [rsp], then argv[], NULL, envp[];
     * hand those to the entry function as a C runtime would. rsp is 16-byte aligned here,
     * so the call leaves the alignment the SysV ABI promises a callee. */
    static const uint8_t START_STUB[32] = {
        0x48, 0x8B, 0x3C, 0x24,             /* mov rdi, [rsp]             (argc) */
        0x48, 0x8D, 0x74, 0x24, 0x08,       /* lea rsi, [rsp + 8]         (argv) */
        0x48, 0x8D, 0x54, 0xFC, 0x10,       /* lea rdx, [rsp + rdi*8 + 16] (envp) */
        0xE8, 0, 0, 0, 0,                   /* call entry */
        0x89, 0xC7,                         /* mov edi, eax */
        0xB8, 60, 0, 0, 0,                  /* mov eax, 60 (sys_exit) */
        0x0F, 0x05,                         /* syscall */
        0x90, 0x90, 0x90                    /* padding */
    };
    const size_t CALL_OFF = 14, CALL_LEN = 5;
    uint8_t *st = buf + STUB_OFF;
    memcpy(st, START_STUB, sizeof(START_STUB));
    uint64_t entry_vaddr = BASE_VADDR + TEXT_OFF + obj->funcs[entry_idx].offset;
    uint64_t call_next_vaddr = BASE_VADDR + STUB_OFF + CALL_OFF + CALL_LEN;
    int64_t entry_rel64 = (int64_t)entry_vaddr - (int64_t)call_next_vaddr;
    if (entry_rel64 < INT32_MIN || entry_rel64 > INT32_MAX) {
        fprintf(stderr, "direct-elf error: entry function '%s' is out of 32-bit call range\n", entry_name);
        free(buf);
        return false;
    }
    int32_t entry_rel = (int32_t)entry_rel64;
    memcpy(st + CALL_OFF + 1, &entry_rel, 4);

    /* Resolve all relocations directly in-memory */
    for (int i = 0; i < obj->reloc_count; i++) {
        const LatElfReloc *r = &obj->relocs[i];
        if (r->text_offset > obj->text_size || obj->text_size - r->text_offset < 4) {
            fprintf(stderr, "direct-elf error: relocation offset 0x%zx exceeds .text size 0x%zx\n",
                    r->text_offset, obj->text_size);
            free(buf);
            return false;
        }
        if (r->r_type != R_X86_64_PC32 && r->r_type != R_X86_64_PLT32 &&
            r->r_type != R_X86_64_REX_GOTPCRELX) {
            fprintf(stderr, "direct-elf error: unsupported relocation type %u at .text+0x%zx\n",
                    r->r_type, r->text_offset);
            free(buf);
            return false;
        }
        uint64_t target_vaddr = 0;
        if (r->sym_index == -1) {
            target_vaddr = BASE_VADDR + RODATA_OFF;
        } else if (r->sym_index == -2) {
            target_vaddr = BASE_VADDR + BSS_OFF;
        } else if (r->sym_index >= 0 && r->sym_index < obj->func_count) {
            if (obj->funcs[r->sym_index].is_extern) {
                fprintf(stderr, "direct-elf error: unresolved extern symbol '%s'\n",
                        obj->funcs[r->sym_index].name);
                free(buf);
                return false;
            }
            target_vaddr = BASE_VADDR + TEXT_OFF + obj->funcs[r->sym_index].offset;
        } else {
            fprintf(stderr, "direct-elf error: invalid relocation symbol index %d\n", r->sym_index);
            free(buf);
            return false;
        }
        uint64_t patch_vaddr = BASE_VADDR + TEXT_OFF + r->text_offset;
        int64_t disp64 = (int64_t)target_vaddr + r->addend - (int64_t)patch_vaddr;
        if (disp64 < INT32_MIN || disp64 > INT32_MAX) {
            fprintf(stderr, "direct-elf error: relocation at .text+0x%zx is out of 32-bit range\n", r->text_offset);
            free(buf);
            return false;
        }
        int32_t disp = (int32_t)disp64;
        uint8_t *opcode = buf + TEXT_OFF + r->text_offset - 2;
        if (r->r_type == R_X86_64_REX_GOTPCRELX && r->text_offset >= 2 && *opcode == 0x8B) {
            *opcode = 0x8D; /* no GOT in a static image: mov reg, [sym] -> lea reg, [sym] */
        }
        memcpy(buf + TEXT_OFF + r->text_offset, &disp, 4);
    }

    /* ELF64 Executable Header */
    Elf64_Ehdr ehdr;
    memset(&ehdr, 0, sizeof(ehdr));
    memcpy(ehdr.e_ident, ELFMAG, SELFMAG);
    ehdr.e_ident[EI_CLASS]   = ELFCLASS64;
    ehdr.e_ident[EI_DATA]    = ELFDATA2LSB;
    ehdr.e_ident[EI_VERSION] = EV_CURRENT;
    ehdr.e_type      = ET_EXEC;
    ehdr.e_machine   = EM_X86_64;
    ehdr.e_version   = EV_CURRENT;
    ehdr.e_entry     = BASE_VADDR + STUB_OFF;
    ehdr.e_phoff     = sizeof(Elf64_Ehdr);
    ehdr.e_ehsize    = sizeof(Elf64_Ehdr);
    ehdr.e_phentsize = sizeof(Elf64_Phdr);
    ehdr.e_phnum     = (Elf64_Half)phnum;

    Elf64_Phdr phdrs[4];
    memset(phdrs, 0, sizeof(phdrs));
    int ph = 0;
    phdrs[ph].p_type   = PT_LOAD;                     /* headers + stub + .text */
    phdrs[ph].p_flags  = PF_R | PF_X;
    phdrs[ph].p_offset = 0;
    phdrs[ph].p_vaddr  = BASE_VADDR;
    phdrs[ph].p_paddr  = BASE_VADDR;
    phdrs[ph].p_filesz = TEXT_END;
    phdrs[ph].p_memsz  = TEXT_END;
    phdrs[ph].p_align  = PAGE;
    ph++;
    phdrs[ph].p_type   = PT_LOAD;                     /* .rodata */
    phdrs[ph].p_flags  = PF_R;
    phdrs[ph].p_offset = RODATA_OFF;
    phdrs[ph].p_vaddr  = BASE_VADDR + RODATA_OFF;
    phdrs[ph].p_paddr  = BASE_VADDR + RODATA_OFF;
    phdrs[ph].p_filesz = RODATA_SZ;
    phdrs[ph].p_memsz  = RODATA_SZ;
    phdrs[ph].p_align  = PAGE;
    ph++;
    if (has_bss) {
        phdrs[ph].p_type   = PT_LOAD;                 /* .bss: zero-filled, no file bytes */
        phdrs[ph].p_flags  = PF_R | PF_W;
        phdrs[ph].p_offset = RODATA_OFF;              /* any page-aligned offset: filesz is 0 */
        phdrs[ph].p_vaddr  = BASE_VADDR + BSS_OFF;
        phdrs[ph].p_paddr  = BASE_VADDR + BSS_OFF;
        phdrs[ph].p_filesz = 0;
        phdrs[ph].p_memsz  = obj->bss_size > 0 ? obj->bss_size : 1;
        phdrs[ph].p_align  = PAGE;
        ph++;
    }
    phdrs[ph].p_type   = PT_GNU_STACK;                /* non-executable stack */
    phdrs[ph].p_flags  = PF_R | PF_W;
    ph++;

    memcpy(buf, &ehdr, sizeof(ehdr));
    memcpy(buf + sizeof(ehdr), phdrs, (size_t)ph * sizeof(Elf64_Phdr));

    bool ok = lat_write_output_file(out_path, buf, FILESZ);
    if (ok) chmod(out_path, 0755);
    free(buf);
    return ok;
}

bool lat_write_elf64_object(const char *out_path, const char *symbol_name, const LatCompiled *kernel) {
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
    obj.unwind_ops = kernel->unwind_ops;
    obj.unwind_op_count = kernel->unwind_op_count;
    return lat_write_elf64_multi(out_path, &obj);
}

bool lat_write_elf64_object_arm64(const char *out_path, const char *symbol_name,
                                  const uint8_t *code, size_t code_size) {
    LatElfFunc fn;
    memset(&fn, 0, sizeof(fn));
    size_t len = strlen(symbol_name);
    if (len >= sizeof(fn.name)) len = sizeof(fn.name) - 1;
    memcpy(fn.name, symbol_name, len);
    fn.offset = 0;
    fn.size = code_size;
    fn.is_extern = false;

    LatElfObject obj;
    memset(&obj, 0, sizeof(obj));
    obj.text = code;
    obj.text_size = code_size;
    obj.funcs = &fn;
    obj.func_count = 1;
    obj.e_machine = EM_AARCH64;
    obj.unwind_tables = true; /* frameless leaf: no unwind ops */
    return lat_write_elf64_multi(out_path, &obj);
}
