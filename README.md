# Lattice

A working prototype of a **Two-Plane (Logical Semantics + Physical Realization)** LLM-native native toolchain (~3,420 LoC of zero-dependency C11).

Instead of entangling business logic with memory layouts, pointer arithmetic, and SIMD intrinsics, Lattice splits every program into two orthogonal planes:

1. **Logical Plane (`table`, `kernel`, `require`, `where`, `reduce`, `emit`)** — Pure relational schemas, explicit contracts (`no_alias`, `finite`, `count`), predicated filtering (`where`), reductions (`sum`, `min`, `max`), and pure SSA dataflow equations. Zero mention of AoS/SoA, loops, pointers, threads, or SIMD.
2. **Physical Plane (`plan`)** — Hardware realization directives (`layout = aos|soa`, `vectorize = scalar|avx2`, `unroll = 1|2|4`, `fma = on|off`, `parallel = N`) lowered directly to native x86-64 machine code in **~12–35 microseconds**—either executed in-memory via `mmap` or emitted as a linkable **ELF64 `.o` object file**.

## Key Capabilities

* **Loop-Invariant Code Motion (LICM):** Deduplicates and hoists scalar/constant loads into pinned `ymm` registers and hot column pointers into GPRs (`r8, r9, r10, rdi, rsi, rdx`) before the inner loop.
* **Branchless Predicated SIMD (`where`):** Lowers `where` predicates to `vcmpps` + `vblendvps` on both stores and reductions with zero control-flow divergence.
* **Vectorized + Parallel Reductions (`reduce sum|min|max`):** 8-wide AVX2 accumulation with horizontal fold (`vextractf128` + `vshufps`), scalar tail handling, and multi-threaded `pthread` fan-out/merge when `parallel = N`.
* **Standalone ELF64 Object Emission (`lattice build`):** Emits standards-compliant Linux x86-64 `.o` files with System V AMD64 C ABI directly linkable from C/C++/Rust/Zig/Odin (demonstrated in `examples/c_host_demo.c`).
* **LLM-Native Feedback (`--json`):** `check`, `query`, `diff-test`, and `bench` emit structured JSON with canonical 64-bit content hashes, equivalence tolerances, compile times, and hardware throughput.

## Build & Run

```bash
make
make test
```

## CLI Commands

```bash
./lattice check examples/filtered_energy.lat [--json]
./lattice query examples/filtered_energy.lat [--json]
./lattice emit-ir examples/filtered_energy.lat avx2_soa
./lattice emit-asm examples/filtered_energy.lat avx2_soa [--bin out.bin]
./lattice build examples/filtered_energy.lat avx2_soa -o out.o [--symbol name]
./lattice diff-test examples/filtered_energy.lat filtered_step [--json]
./lattice bench examples/filtered_energy.lat filtered_step --count 2000000 --iters 20 [--json]
```

## Architecture

| File | Responsibility |
| :--- | :--- |
| `src/lattice.h` | Flat arena-indexed IR, semantic graph structs, diagnostics, and C ABI |
| `src/parser.c` | Single-pass lexer and parser for Logical (`table`/`kernel`/`where`/`reduce`) and Physical (`plan`) planes |
| `src/sema.c` | Verifier, FNV-1a content hashing, CSE, FMA fusion, DCE, LICM hoisting, and linear-scan regalloc |
| `src/codegen_x64.c` | Direct x86-64 machine code emitter (AoS/SoA, scalar AVX + 8-wide AVX2, FMA, `vblendvps`, horizontal reductions, unrolling, scalar tail) |
| `src/elf_emit.c` | Direct Linux x86-64 ELF64 `.o` object writer |
| `src/runtime.c` | Logical reference oracle, `pthread` parallel executor, `diff-test`, and benchmark harness |
| `src/main.c` | CLI with human-readable and `--json` output |
