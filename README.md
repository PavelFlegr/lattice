# Lattice

A **zero-dependency, AI-native, self-hosting systems, SIMD, GPU, and semantic-graph compiler** — with **`.lats`** S-expressions as its canonical unified format (zero LLVM, zero external assemblers, zero SDK headers).

Lattice compiles a single `.lats` source file directly into native **x86-64 (AVX2/FMA)**, **AArch64 (ARM NEON)**, **Ring-0 bare-metal kernels**, **Windows PE/COFF**, **direct Linux `ET_EXEC` binaries**, **6 GPU compute/graphics shader targets**, and **synthesized relational database indexes** — in milliseconds.

---

## One Unified Format: `.lats`

A single `.lats` file can mix all three planes freely:

```lisp
; Plane 3: Semantic Graph DB -> synthesized native x86-64 Robin Hood hash index
(rel  Items     (id:i64 score:i64) (inv (unique id)))
(idx  ItemsById Items id -> score  (eff (reads Items) no_alloc))
(phys items_hash -> ItemsById robin_hood_hash (cap 1024))

; Plane 1/2: Pure SSA Dataflow -> CPU AVX2, ARM NEON, or NVIDIA/Vulkan/WebGPU/Metal/DX12
(table Vec (a f32) (b f32) (c f32))
(kernel axpy ((v table Vec) (k f32))
    (set (field v c) (+ (* (field v a) k) (field v b))))

(plan cpu_axpy axpy (layout v soa) (vectorize avx2) (fma on) (parallel 8))
(plan gpu_axpy axpy (layout v soa) (target ptx) (workgroup 256) (fma on) (stream_store on))

; Plane 0: Native Systems Code calling all planes directly
(fn main ()
    (items_hash_upsert DB_STATE 42 9001)
    (cpu_axpy st_cpu sc 0 1024)
    (gpu_axpy st_gpu sc 0 1024)
    (return 0))
```

See [examples/unified_all.lats](examples/unified_all.lats) for a complete runnable 3-plane program.

---

## Capabilities

### 1. Plane 0 — Native Systems & Ring-0 Compiler
- **Direct x86-64 machine code + ELF64/DWARF v4**, **direct `ET_EXEC` linker** (`--direct-elf`, zero `gcc`/`ld`/`libc`), and **Windows x64 PE/COFF** (`--target=win64`).
- **Ring-0 / OS kernel mode**: `--mcmodel=kernel`, `--no-red-zone`, `--no-sse`, `--return-thunk` (retpoline + return thunks), `--safe-default`, `@align(N)`, `extern global`, `@safe`/`@trusted`/`@system`, and bare-metal CPU intrinsics (`rdmsr`/`wrmsr`, `cr0`–`cr4`, `invlpg`, `lgdt`/`lidt`/`ltr`, `swapgs`, `vmrun`, atomics).
- **Codec bit-manipulation intrinsics**: `clz64` (`lzcnt`), `ctz64` (`tzcnt`), `popcnt64`, `bswap16`/`32`/`64`, `pext64` (BMI2), `bzhi64` (BMI2).

### 2. Plane 1/2 — High-Performance CPU SIMD (x86-64 AVX2/FMA & AArch64 NEON)
- **Packed pixel & integer types**: `f32`, `u8`, `u16`, `i16`, `i32` with AVX2 widening loads (`vpmovzxbd`/`vpmovzxwd`/`vpmovsxwd`) and saturating pack stores (`vpackusdw`/`vpackuswb`/`vpackssdw`), plus NEON equivalents (`ushll`/`fcvtnu`/`uqxtn`).
- **Vectorized AoS (interleaved) SIMD**: 2-channel `f32` (stereo PCM), 4-channel `f32` (RGBA float), 4-channel `u8` (RGBA8), and 3-channel `u8` (RGB24 via `vpshufb`).
- **2D Strided Stencils (`(field img src dx dy)`)**: automatic `(width, height, stride)` ABI with border clamping on edges and zero-clamp AVX2 sliding-window interior.
- **Fixed-Size Block Kernels (`block = 4x4|8x8`, `transpose = on`)**: register-resident block transforms with in-register AVX2 4×4 and 8×8 transpose for codecs (DCT/IDCT/Hadamard).
- **Persistent Cache-Line-Aligned Futex Thread Pool (`parallel = N`)**: zero-syscall spin+futex dispatch for 1D and 2D plans, plus `stream_store = on` (`vmovntps` + `sfence`).
- **Multi-Stage Kernel Fusion (`pipeline`) & Algebraic Rewrites**: automatic store-to-load forwarding, constant folding, reciprocal hoisting, and `fast_math = on` rewrites.
- **AArch64 + ARM NEON Backend (`target = arm64`, `vectorize = neon`)**: direct `EM_AARCH64` ELF64 `.o` emission with zero external assembler.

### 3. Plane 1/2 — 6 Zero-Dependency GPU Compute & Graphics Backends
- **NVIDIA CUDA PTX 7.0 (`target = ptx`)**: 128-bit vectorized `v4.f32` loads/stores + scalar tail, `ld.global.nc` read-only cache hints, `st.global.cs` streaming stores, `fast_math` SFU `div.approx`/`sqrt.approx`, and native `u8`/`u16`/`i16`/`i32` hardware saturation (`cvt.rni.sat.*`).
  - **Live zero-SDK GPU execution in `lattice compile`**: embeds PTX in `.rodata` and dispatches via `dlopen("libcuda.so.1")` with module caching, **pinned host DMA (`gpu_alloc_pinned`)**, **persistent zero-copy device buffers (`gpu_alloc`)**, and **async CUDA streams (`gpu_stream_create`, `gpu_h2d_async`, `gpu_d2h_async`)** — measured at **~736 GB/s** sustained STREAM Triad on an RTX 5070 Ti.
- **SPIR-V 1.0 (`spirv_compute`, `spirv_vertex`, `spirv_fragment`)** with built-in validator/disassembler (`lattice spirv-dis`) and `NonWritable`/`NonReadable` decorations.
- **WGSL**, **GLSL 450**, **Apple Metal MSL**, and **DirectX 12 HLSL** (compute, vertex, and fragment stages with read-only / SRV `t#` / `readonly restrict` / `device const` qualifiers).

### 4. Plane 3 — Semantic Graph Database Synthesis
- Declarative `(rel ...)`, `(idx ...)`, `(phys ...)`, `(join ...)`, `(view ...)`, `(tx ...)`, and `(workload ...)` nodes synthesized directly to x86-64 machine code (linear scan, sorted binary search, branchless B-tree, Robin Hood hash with hardware `crc32q`, cost-based `auto` selection, incremental delta views, MVCC snapshots, CRC32C WAL + recovery, and `--return-thunk` support for Ring-0).

### 5. Verified Bit-Identical Self-Hosting Bootstrap
- [bootstrap/compiler.lats](bootstrap/compiler.lats) is a **470-line self-hosting `.lats` → x86-64 ELF64 compiler** written in pure `.lats`.
- `make bootstrap-lats` compiles it across 3 stages and verifies **bit-for-bit identical SHA-256** (`stage2.o == stage3.o`).

---

## Build & Quick Start

```bash
make -j4

# Compile and run a 3-plane .lats program (Graph DB + AVX2 + RTX GPU)
./lattice compile examples/unified_all.lats -o /tmp/unified_all
/tmp/unified_all

# Verify bit-identical self-hosting .lats bootstrap
make bootstrap-lats

# Emit AArch64/NEON ELF64 object
./lattice build examples/arm64_neon.lat arm64_neon_axpy -o /tmp/arm_axpy.o

# Emit GPU shaders (SPIR-V, PTX, WGSL, GLSL, Metal, HLSL)
./lattice build examples/game_shaders.lat gpu_particles_wgsl -o /tmp/particles.wgsl
./lattice build examples/game_shaders.lat gpu_particles_spv  -o /tmp/particles.spv
./lattice spirv-dis /tmp/particles.spv

# Run full test suite
make test
```

---

## Architecture

| File | Responsibility |
| :--- | :--- |
| `src/lats_frontend.c` | Unified `.lats` S-expression parser and canonical frontend (Planes 0, 1/2, and 3) |
| `src/unified_compiler.c` | Plane-0 x86-64 optimizing compiler, Ring-0 flags, persistent futex pool, and `libcuda.so.1` PTX/pinned/async runtime |
| `src/parser.c` / `src/sema.c` | Plane 1/2 IR parser, verifier, content hashing, pipeline fusion, algebraic rewrites, LICM, regalloc |
| `src/codegen_x64.c` | Direct x86-64 AVX2/FMA emitter (SoA, vectorized AoS, `u8`/`u16`/`i16`/`i32`, 2D stencils, `4x4`/`8x8` blocks + transpose, `vmovntps`) |
| `src/codegen_arm64.c` | Direct AArch64 + ARM NEON 128-bit SIMD machine code emitter |
| `src/gpu_emit.c` | Direct zero-dependency SPIR-V 1.0, CUDA PTX 7.0 (`v4.f32`), WGSL, GLSL 450, Metal MSL, and DirectX 12 HLSL emitter |
| `src/graph_db.c` / `src/synth_x64.c` | Semantic Graph DB packer, cost-based optimizer, and x86-64 index/join/view/TX/WAL synthesizer |
| `src/elf_emit.c` / `src/coff_emit.c` | Direct ELF64 (`EM_X86_64` & `EM_AARCH64`) + DWARF v4 + direct `ET_EXEC` linker + Win64 PE/COFF writer |
| `bootstrap/compiler.lats` | 470-line self-hosting `.lats` → x86-64 ELF64 compiler (`make bootstrap-lats`) |
