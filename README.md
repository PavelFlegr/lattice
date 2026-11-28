# Lattice

A **zero-dependency, AI-native, self-hosting systems, SIMD, and GPU compiler** — with **`.lats`** S-expressions as its canonical unified format (zero LLVM, zero external assemblers, zero SDK headers).

Lattice stays focused on **composable low-level hardware primitives** (raw syscalls/I/O, atomics, `cas64`, `crc32q`, BMI2 bitops, `@align`, compile-time `defmacro`, and two-plane SIMD/GPU dataflow) so applications — databases, OS kernels, codecs, and game engines — can build domain-specific abstractions in user space with zero runtime overhead.

---

## Unified `.lats` Format

```lisp
; Compile-time S-expression macros + hardware intrinsics (crc32q, cas64, prefetch, mfence)
(defmacro hash_slot (key mask)
    (& (crc32q 0 key) mask))

; Plane 1/2: Pure SSA Dataflow -> CPU AVX2, ARM NEON, or NVIDIA/Vulkan/WebGPU/Metal/DX12
(table Vec (a f32) (b f32) (c f32))
(kernel axpy ((v table Vec) (k f32))
    (set (field v c) (+ (* (field v a) k) (field v b))))

(plan cpu_axpy axpy (layout v soa) (vectorize avx2) (fma on) (parallel 8))
(plan gpu_axpy axpy (layout v soa) (target ptx) (workgroup 256) (fma on) (stream_store on))

; Plane 0: Native Systems Code calling CPU SIMD, GPU, and hardware primitives directly
(fn main ()
    (let slot (hash_slot 42 1023))
    (cpu_axpy st_cpu sc 0 1024)
    (gpu_axpy st_gpu sc 0 1024)
    (return 0))
```

See [examples/unified_all.lats](examples/unified_all.lats) for a runnable end-to-end program.

---

## Capabilities

### 1. Plane 0 — Native Systems, Ring-0 & Hardware Primitives
- **Direct x86-64 machine code + ELF64 (minimal DWARF `.debug_line`/`.debug_info` for functions compiled on the direct path)**, **direct `ET_EXEC` linker** (`--direct-elf`, zero `gcc`/`ld`/`libc`), **macOS Mach-O 64-bit** (`--target=macos-x64`, `target = macos_arm64|macos_x64`), and **Windows x64 PE/COFF** (`--target=win64`).
- **Low-level hardware & I/O primitives**: raw Linux syscalls (`syscall0`–`syscall6`; args in `rdi, rsi, rdx, r10, r8, r9`), `crc32q` (SSE4.2), `cas64` (`lock cmpxchg`), `atomic_add64`, `atomic_xchg64`, `prefetch`, `mfence`, `pause`, `clz64`/`ctz64`/`popcnt64`, `bswap16`/`32`/`64`, `pext64`/`bzhi64` (BMI2), and compile-time `(defmacro ...)` in `.lats`.
- **Ring-0 / OS kernel mode**: `--mcmodel=kernel`, `--no-red-zone`, `--no-sse`, `--return-thunk` (retpoline + return thunks), `--safe-default`, `@align(N)`, `extern global`, `@safe`/`@trusted`/`@system`, and bare-metal CPU intrinsics (`rdmsr`/`wrmsr`, `cr0`–`cr4`, `invlpg`, `lgdt`/`lidt`/`ltr`, `swapgs`, `vmrun`).

### 2. Plane 1/2 — High-Performance CPU SIMD (x86-64 AVX2/FMA & AArch64 NEON)
- **Packed pixel & integer types**: `f32`, `u8`, `u16`, `i16`, `i32` with AVX2 widening loads (`vpmovzxbd`/`vpmovzxwd`/`vpmovsxwd`) and saturating pack stores (`vpackusdw`/`vpackuswb`/`vpackssdw`), plus NEON equivalents (`ushll`/`fcvtnu`/`uqxtn`).
- **Vectorized AoS (interleaved) SIMD**: 2-channel `f32` (stereo PCM), 4-channel `f32` (RGBA float), 4-channel `u8` (RGBA8), and 3-channel `u8` (RGB24 via `vpshufb`).
- **2D Strided Stencils (`(field img src dx dy)`)**: automatic `(width, height, stride)` ABI with border clamping on edges and zero-clamp AVX2 sliding-window interior.
- **Fixed-Size Block Kernels (`block = 4x4|8x8`, `transpose = on`)**: register-resident block transforms with in-register AVX2 4×4 and 8×8 transpose for codecs (DCT/IDCT/Hadamard).
- **Persistent Cache-Line-Aligned Futex Thread Pool (`parallel = N`)**: zero-syscall spin+futex dispatch for 1D and 2D plans in hosted Linux builds (macOS, Windows, and freestanding builds run plans single-threaded), plus `stream_store = on` (`vmovntps` + `sfence`).
- **Multi-Stage Kernel Fusion (`pipeline`) & Algebraic Rewrites**: automatic store-to-load forwarding, constant folding, reciprocal hoisting, and `fast_math = on` rewrites.
- **AArch64 + ARM NEON Backend (`target = arm64`, `vectorize = neon`)**: direct `EM_AARCH64` ELF64 `.o` emission with zero external assembler.

### 3. Plane 1/2 — 6 Zero-Dependency GPU Compute & Graphics Backends
- **NVIDIA CUDA PTX 7.0 (`target = ptx`)**: 128-bit vectorized `v4.f32` loads/stores + scalar tail, `ld.global.nc` read-only cache hints, `st.global.cs` streaming stores, `fast_math` SFU `div.approx`/`sqrt.approx`, and native `u8`/`u16`/`i16`/`i32` hardware saturation (`cvt.rni.sat.*`).
  - **Live zero-SDK GPU execution in `lattice compile`**: embeds PTX in `.rodata` and dispatches via `dlopen("libcuda.so.1")` with module caching, **pinned host DMA (`gpu_alloc_pinned`)**, **persistent zero-copy device buffers (`gpu_alloc`)**, and **async CUDA streams (`gpu_stream_create`, `gpu_h2d_async`, `gpu_d2h_async`)** — measured at **~736 GB/s** sustained STREAM Triad on an RTX 5070 Ti.
- **SPIR-V 1.0 (`spirv_compute`, `spirv_vertex`, `spirv_fragment`)** with a built-in disassembler and structural checker for the SPIR-V subset Lattice emits (`lattice spirv-dis`; not a full `spirv-val`) and `NonWritable`/`NonReadable` decorations.
- **WGSL**, **GLSL 450**, **Apple Metal MSL**, and **DirectX 12 HLSL** (compute, vertex, and fragment stages with read-only / SRV `t#` / `readonly restrict` / `device const` qualifiers).

### 4. Verified Bit-Identical Self-Hosting Bootstrap
- [bootstrap/compiler.lats](bootstrap/compiler.lats) is a **808-line self-hosting `.lats` → x86-64 ELF64 compiler** written in pure `.lats`.
- `make bootstrap-lats` compiles it across 3 stages and verifies **bit-for-bit identical SHA-256** (`stage2.o == stage3.o`).

---

## Benchmarks

Measured on **AMD Ryzen 7 5800X (8C/16T)** + **NVIDIA GeForce RTX 5070 Ti** via `./benchmarks/run_benchmarks.sh` ([benchmarks/suite.lats](benchmarks/suite.lats), with output verification assertions on every workload; throughput varies with host load):

| Workload | Lattice Result | Notes |
| :--- | :---: | :--- |
| **4K 8-bit Video Filter** (`3840×2160 u8`, `y*gain+bias`) | **509–810 FPS** (1T) / **up to 2560 FPS** (8T) | `vpmovzxbd` → `vfmadd231ps` → `vpackuswb`; persistent futex pool |
| **1080p 2D 3×3 Stencil Blur** (`1920×1080 f32`) | **386+ FPS** (1T) / **8T row-parallel** | Initialized input, clamped edges + AVX2 sliding-window interior |
| **Hardware `crc32q` Hashing** (`64M × 8B = 512 MB`) | **~5.0 GB/s** (`102 ms`) | Pure `.lats` loop using SSE4.2 `crc32q` intrinsic |
| **GPU STREAM Triad** (`50× 16M floats`, async) | **~650–790 GB/s** | Zero-SDK PTX 7.0 (`ld.global.nc.v4.f32` + `st.global.cs.v4.f32`) |
| **Pinned DMA + 2-Stream Async GPU Round-Trip** (`128 MiB`) | **~13–17 GB/s** | Full H2D + RTX 5070 Ti compute + D2H overlapped across 2 streams |
| **Self-Hosting `.lats` Object Emission** (`45 funcs`, `.o`) | **~2.6 ms** | Direct x86-64 + ELF64 `.o` emission (zero LLVM/assembler; hosted executables link libc/pthread/runtime via `gcc`, while `--direct-elf` links standalone Linux `ET_EXEC` with zero `gcc`/`ld`) |

Reproduce locally:
```bash
./benchmarks/run_benchmarks.sh
```

---

## Build & Quick Start

```bash
make -j4

# Compile and run a unified .lats program (defmacro + crc32q/cas64 + AVX2 + RTX GPU)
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

## Language Notes & Limits

- **Identifiers** are limited to 63 characters; **string literals** to 255 bytes (250 in the self-hosted `compiler.lats`). Longer ones are compile errors, never silently truncated.
- **Structs** cannot contain themselves by value; use a `ptr` field for links.
- **`import`** accepts paths relative to the importing file or absolute paths.
- **`extern fn`** return types `i32|u32|i16|u16|i8|u8|bool` are sign/zero-extended after the call. `lattice bindgen` emits these and skips struct/union-by-value, `long double`, and unknown-typedef signatures with a `# bindgen: skipped` comment.
- **`.lats` `defmacro`** is hygienic for `let`-bound locals (renamed per expansion); `(where ...)` supports a top-level comparison joined by `&&`/`||` only in the first operand.
- **GPU `fma = off`** (the default) forbids contraction: PTX `.rn` ops, SPIR-V `NoContraction`, GLSL/HLSL `precise`. Fragment fields 0–3 write color location 0; fields ≥ 4 write locations 1–7. `layout = aos` is CPU-only.
- **Pipelines** forward stage results exactly as a sequential run would (narrow-type stores are clamped and rounded before forwarding, on CPU and GPU targets alike). Non-f32 (`u8`/`u16`/`i16`/`i32`) fields are supported on CPU and PTX; SPIR-V and the WGSL/GLSL/MSL/HLSL targets require f32 fields.

---

## Architecture

| File | Responsibility |
| :--- | :--- |
| `src/lats_frontend.c` | Unified `.lats` S-expression parser, compile-time `defmacro` expander, and frontend |
| `src/unified_compiler.c` | Plane-0 x86-64 optimizing compiler, hardware/Ring-0 intrinsics, persistent futex pool, and `libcuda.so.1` PTX/pinned/async runtime |
| `src/parser.c` / `src/sema.c` | Plane 1/2 IR parser, verifier, content hashing, pipeline fusion, algebraic rewrites, LICM, regalloc |
| `src/codegen_x64.c` | Direct x86-64 AVX2/FMA emitter (SoA, vectorized AoS, `u8`/`u16`/`i16`/`i32`, 2D stencils, `4x4`/`8x8` blocks + transpose, `vmovntps`) |
| `src/codegen_arm64.c` | Direct AArch64 + ARM NEON 128-bit SIMD machine code emitter |
| `src/gpu_emit.c` | Direct zero-dependency SPIR-V 1.0, CUDA PTX 7.0 (`v4.f32`), WGSL, GLSL 450, Metal MSL, and DirectX 12 HLSL emitter |
| `src/elf_emit.c` / `src/coff_emit.c` / `src/macho_emit.c` | Direct ELF64 (`EM_X86_64` & `EM_AARCH64`) + direct `ET_EXEC` + Win64 PE/COFF + macOS Mach-O 64-bit (`ARM64` & `x86_64`) |
| `bootstrap/compiler.lats` | 808-line self-hosting `.lats` → x86-64 ELF64 compiler (`make bootstrap-lats`) |
