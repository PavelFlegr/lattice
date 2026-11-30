# Lattice

An **AI-native, self-hosting systems, SIMD, and GPU compiler** — with **`.lats`** S-expressions as its canonical unified format (zero LLVM, zero external assemblers, zero SDK headers).

Building the compiler needs `gcc` and `make`. So does linking a hosted executable: Lattice emits the object itself, then calls `gcc` to link it against libc/pthread and to build its small C runtime when the program needs one. Object files and `--direct-elf` executables need no external tools. `(target ptx)` plans load NVIDIA's `libcuda.so.1` at run time.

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

(global A 4096 (align 32))
(global B 4096 (align 32))
(global C 4096 (align 32))

; Plane 0: Native Systems Code calling CPU SIMD, GPU, and hardware primitives directly
(fn main ()
    (let slot (hash_slot 42 1023))
    (iota A 1024 0.0 1.0)               ; A[i] = i
    (fill B 1024 10.0)
    (let cols (array 3 i64))            ; a plan takes one pointer per table field...
    (set (idx cols 0) A)
    (set (idx cols 1) B)
    (set (idx cols 2) C)
    (let k (array 1 u32))               ; ...and its scalar parameters as f32 bits
    (store32 k 2.0)
    (cpu_axpy cols k 0 1024)
    (gpu_axpy cols k 0 1024)
    (return (!= (f32_to_int (load32 (+ C 400))) 210)))   ; C[100] = 100 * 2 + 10
```

See [examples/unified_all.lats](examples/unified_all.lats) for a runnable end-to-end program.

---

## Capabilities

### 1. Plane 0 — Native Systems, Ring-0 & Hardware Primitives
- **Direct x86-64 machine code + ELF64 (minimal DWARF `.debug_line`/`.debug_info` line tables in ELF `.o` files and hosted executables, not `--direct-elf` `ET_EXEC`, for Plane-0 functions on both the optimizing IR path and the direct path; inlined callees keep their own file/line, but with no subprogram/inlined-subroutine DIEs a breakpoint on an inlined callee line binds only to its out-of-line copy, and Plane 1/2 plan code is marked line 0)**, **direct `ET_EXEC` linker** (`--direct-elf`, zero `gcc`/`ld`/`libc`), **macOS Mach-O 64-bit** (`--target=macos-x64`, `(target macos_arm64|macos_x64)`), and **Windows x64 PE/COFF** (`--target=win64`).
- **Low-level hardware & I/O primitives**: raw Linux syscalls (`syscall0`–`syscall6`; args in `rdi, rsi, rdx, r10, r8, r9`; a compile error for Win64 and macOS targets), `crc32q` (SSE4.2), `cas64` (`lock cmpxchg`), `atomic_add64`, `atomic_xchg64`, `prefetch`, `mfence`, `pause`, `clz64`/`ctz64`/`popcnt64`, `bswap16`/`32`/`64`, `pext64`/`bzhi64` (BMI2), and compile-time `(defmacro ...)` in `.lats`.
- **Ring-0 / OS kernel mode**: `--mcmodel=kernel`, `--no-red-zone`, `--no-sse`, `--return-thunk` (retpoline + return thunks), `--safe-default`, `@align(N)`, `extern-global`, `@safe`/`@trusted`/`@system`, and bare-metal CPU intrinsics (`rdmsr`/`wrmsr`, `cr0`–`cr4`, `invlpg`, `lgdt`/`lidt`/`ltr`, `swapgs`, `vmrun`).

### 2. Plane 1/2 — High-Performance CPU SIMD (x86-64 AVX2/FMA & AArch64 NEON)
- **Packed pixel & integer types**: `f32`, `u8`, `u16`, `i16`, `i32` with AVX2 widening loads (`vpmovzxbd`/`vpmovzxwd`/`vpmovsxwd`) and saturating pack stores (`vpackusdw`/`vpackuswb`/`vpackssdw`), plus NEON equivalents (`ushll`/`fcvtnu`/`uqxtn`).
- **Vectorized AoS (interleaved) SIMD**: 2-channel `f32` (stereo PCM), 4-channel `f32` (RGBA float), 4-channel `u8` (RGBA8), and 3-channel `u8` (RGB24 via `vpshufb`).
- **2D Strided Stencils (`(field img src dx dy)`)**: automatic `(width, height, stride)` ABI with border clamping on edges and zero-clamp AVX2 sliding-window interior.
- **Fixed-Size Block Kernels (`(block 4x4|8x8)`, `(transpose on)`)**: register-resident block transforms with in-register AVX2 4×4 and 8×8 transpose for codecs (DCT/IDCT/Hadamard).
- **Persistent Cache-Line-Aligned Futex Thread Pool (`(parallel N)`)**: zero-syscall spin+futex dispatch for 1D and 2D plans in hosted Linux executables (object files, macOS, `--freestanding` and `--direct-elf` builds run them single-threaded; object files and macOS warn about it; `--target=win64` rejects CPU kernel plans), plus `(stream_store on)` (`vmovntps` + `sfence`).
- **Multi-Stage Kernel Fusion (`pipeline`) & Algebraic Rewrites**: automatic store-to-load forwarding, constant folding, reciprocal hoisting, and `(fast_math on)` rewrites. Float operations are only reassociated (reduction chains rebalanced into trees, reciprocals, distributive factoring) under `fast_math`; without it kernels evaluate `+`/`*` in source order.
- **AArch64 + ARM NEON Backend (`(target arm64)`, `(vectorize neon)`)**: direct `EM_AARCH64` ELF64 `.o` emission with zero external assembler. ELF and Mach-O arm64 objects carry unwind tables (`.eh_frame` / `__eh_frame`, AArch64 CIE with the return address in x30), so debuggers, `_Unwind_Backtrace` and signal-handler backtraces get through a NEON kernel; the kernels are frameless leaves (no stack frame, caller-saved registers only), and ld64.lld turns the FDE into a DWARF-mode compact unwind entry.

### 3. Plane 1/2 — 6 Zero-SDK GPU Compute & Graphics Backends
- **NVIDIA CUDA PTX 7.0–8.4 (`(target ptx)` & `@gpu fn`)**:
  - **Plane 1/2 `(target ptx)`**: 128-bit vectorized `v4.f32` loads/stores + scalar tail, `ld.global.nc` read-only cache hints, `st.global.cs` streaming stores, `fast_math` SFU `div.approx`/`sqrt.approx`, native `u8`/`u16`/`i16`/`i32` hardware saturation (`cvt.rni.sat.*`), **warp-level `shfl.sync.bfly.b32` + `.shared` reductions** (`reduce sum/min/max`, fused `gpu_rmsnorm_f32` & `gpu_softmax_f32`), and **Tensor Core `mma.sync` GEMMs** (`gpu_gemm_bf16` `m16n8k16` & `gpu_gemm_fp8` `m16n8k32` `e4m3` with `.shared` tiling, see [examples/llm_gpu_ptx.lats](examples/llm_gpu_ptx.lats)).
  - **User-space `@gpu fn` kernel primitives ([docs/gpu_primitives.md](docs/gpu_primitives.md))**: write arbitrary tiled GPU kernels directly in `.lats` with coordinates (`gpu_ctaid_*`/`gpu_tid_*`/`gpu_laneid`/`gpu_warpid`), dynamic `.shared` + `bar_sync`, `shfl_sync` + `ballot_sync`, `cp_async_{ca,cg}` + `commit`/`wait`, `atomic_add_{f32,u32}`, BF16/FP16/FP8 casts, and Tensor Core `ldmatrix` + `mma_m16n8k16`/`m16n8k32`, launched via `(gpu_launch kernel gx gy gz bx by bz smem args...)` (see [examples/gpu_primitives_test.lats](examples/gpu_primitives_test.lats)).
  - **Live zero-SDK GPU execution in `lattice compile`**: embeds PTX in `.rodata` and dispatches via `dlopen("libcuda.so.1")` with module caching, **pinned host DMA (`gpu_alloc_pinned`)**, **persistent zero-copy device buffers (`gpu_alloc`)**, and **async CUDA streams (`gpu_stream_create`, `gpu_h2d_async`, `gpu_d2h_async`)** — measured at **~780 GB/s** STREAM Triad on an RTX 5070 Ti. `(target ptx)` plans are accepted only in hosted Linux executables (`lattice build` still emits standalone PTX).
  - **Blackwell FP8 / NVFP4 GEMM contracts (RTX 50xx, `sm_120a`)**: `(contract name (C A B) (sum mul) ptx_tc_fp8)` and `ptx_tc_fp4` define a host function `name` that computes C = A·Bᵀ with A `[M, K]`, B `[N, K]` (both K-contiguous) and C `[M, N]` row-major. Operands use exactly the layouts of the built-in quantizers, so the functions are drop-in for `gpu_gemm_fp8_ex` / `gpu_gemm_nvfp4_ex` without transpose flags:
    - `name(C, A, B, sA, sB, M, N, K, flags)` (`ptx_tc_fp8`): A, B e4m3 bytes; sA `[M]` / sB `[N]` f32 dequantisation scales from `gpu_f32_to_fp8_rowwise`, or one per-tensor scale each with flag 16. C = (A·Bᵀ)·sA[m]·sB[n]. K must be a multiple of 16.
    - `name(C, Aq, Bq, SA, SB, stA, stB, M, N, K, flags)` (`ptx_tc_fp4`): e2m1 pairs `[rows, K/2]` and ue4m3 1×16 block scales `[rows, K/16]` as written by `gpu_quant_nvfp4` / `gpu_quant_dual_nvfp4_bf16`; stA, stB point to the f32 tensor scales (absmax/448) the quantizer was given. C = (A·Bᵀ)·stA·stB/36. K must be a multiple of 64.
    - `flags`: 4 = bf16 output, 8 = accumulate (C += A·Bᵀ), 16 = per-tensor FP8 scales, `n << 8` = force n-way split-K (1 = off; by default K is split only when the output tiles cannot fill the GPU). M and N are arbitrary: loads past the edges read zeros and stores are bounded. A and B must be 16-byte aligned. Bad shapes, flags or alignment stop the program with a message.
    - With `(epilogue clause...)` after the target, the f32 tile (already dequantised) runs through the epilogue before anything reaches memory, and C is dropped from the signature: `name(A, B, sA, sB, M, N, K, flags, <epilogue parameters>)` (FP8) and `name(Aq, Bq, SA, SB, stA, stB, M, N, K, flags, <epilogue parameters>)` (NVFP4); flag 16 applies, and split-K (flag `n << 8`, or automatic) only when the epilogue is linear (every output an `accum` f32 value linear in `x`). [examples/gemm_sm120_epilogue_test.lats](examples/gemm_sm120_epilogue_test.lats) fuses ReLU² → bf16 + NVFP4 and matches GEMM + `gpu_relu2_nvfp4_bf16` byte for byte.
    - Kernel: persistent CTAs of one producer warp (TMA `cp.async.bulk.tensor` with 128B (FP8) / 64B (NVFP4) swizzle into a 3-stage mbarrier full/empty ring) and eight consumer warps (`ldmatrix` + `mma.sync` m16n8k32 e4m3 / m16n8k64 `kind::mxf4nvf4.block_scale.scale_vec::4X`), 128×128 output tiles. Tests: `bash examples/gemm_sm120_test.sh`; benchmarks: [bench/gemm_sm120_bench.lats](bench/gemm_sm120_bench.lats), [bench/gemm_sm120_epilogue_bench.lats](bench/gemm_sm120_epilogue_bench.lats).
  - **`LAT_GPU_PROFILE=1`** times every kernel launch with CUDA events and prints a per-kernel table (median / min / mean µs, grouped by kernel and grid) at exit; `LAT_GPU_PROFILE_WARMUP=n` leaves out the first n launches of each group. Unset, it costs nothing measurable.
  - `gpu_set_stream` applies to the calling thread only. `gpu_rmsnorm_bwd_eps_f32(dx, dw, dy, in, w, rows_cols, eps_bits)` takes the forward pass's eps (`rows_cols` is `(rows << 32) | cols`); `gpu_rmsnorm_bwd_f32` (deprecated) assumes 1e-6. The built-in ops, the host runtime and CUDA graph capture are documented in [docs/gpu_primitives.md](docs/gpu_primitives.md#6-host-runtime-memory-streams-and-cuda-graphs).
- **SPIR-V 1.0 (`spirv_compute`, `spirv_vertex`, `spirv_fragment`)** with a built-in disassembler and structural checker for the SPIR-V subset Lattice emits (`lattice spirv-dis`; not a full `spirv-val`) and `NonWritable`/`NonReadable` decorations. `u8`/`u16`/`i16` fields use native 8/16-bit storage buffers (`StorageBuffer8BitAccess`/`StorageBuffer16BitAccess`).
- **WGSL**, **GLSL 450**, **Apple Metal MSL**, and **DirectX 12 HLSL** (compute, vertex, and fragment stages with read-only / SRV `t#` / `readonly restrict` / `device const` qualifiers), with `u8`/`u16`/`i16`/`i32` fields (see the per-target layout below).

### 4. Verified Bit-Identical Self-Hosting Bootstrap
- [bootstrap/compiler.lats](bootstrap/compiler.lats) is a **self-hosting `.lats` → x86-64 ELF64 compiler** written in pure `.lats`.
- `make bootstrap-lats` builds it with `lattice compile` (stage 1), lets it compile itself twice (stages 2 and 3) and compares the stage-2 and stage-3 objects byte for byte.
- Its objects carry `.eh_frame` unwind tables (one FDE per function, all with the same `push rbp; mov rbp, rsp` frame), encoded by hand, so debuggers and `_Unwind_Backtrace` get through their frames.

---

## Benchmarks

Measured on **AMD Ryzen 7 5800X (8C/16T)** + **NVIDIA GeForce RTX 5070 Ti** via [benchmarks/suite.lats](benchmarks/suite.lats): ranges over 7 consecutive runs on a desktop at load average 1.5–2. The suite checks every output element (and the CRC value) against a reference and exits non-zero on a mismatch. Expect lower figures on a busy machine or shared GPU (one run gave less than half the GPU rates).

| Workload | Lattice Result | Notes |
| :--- | :---: | :--- |
| **4K 8-bit Video Filter** (`3840×2160 u8`, `y*gain+bias`) | **880–910 FPS** (1T) / **3500–6200 FPS** (8T) | `vpmovzxbd` → `vfmadd231ps` → `vpackuswb`; persistent futex pool. Scalar plan: ~135 FPS |
| **1080p 2D 3×3 Stencil Blur** (`1920×1080 f32`) | **970–1250 FPS** (1T) / **4300–7000 FPS** (8T) | Clamped edges + AVX2 sliding-window interior |
| **Hardware `crc32q` Hashing** (512 MB buffer) | **10–11 GB/s** (45–50 ms) | Pure `.lats` loop: `load64` + SSE4.2 `crc32q` |
| **GPU STREAM Triad** (`50× 16M floats`, async) | **775–790 GB/s** | Zero-SDK PTX 7.0 (`ld.global.nc.v4.f32` + `st.global.cs.v4.f32`) |
| **Pinned DMA + 2-Stream Async GPU Round-Trip** (`128 MiB`) | **27–31 GB/s** | Full H2D + RTX 5070 Ti compute + D2H overlapped across 2 streams |
| **Self-Hosting `.lats` Object Emission** (`compiler.lats`, 73 funcs) | **~1.7 ms** | The self-hosted compiler writing its own `.o`, whole process wall time (median of 30) |

`lattice bench` is a separate kernel timer: it runs `parallel` plans on its own persistent pthread pool (condition-variable wake-up, threads reused across calls), not on the futex pool compiled programs use, so its multi-threaded figures do not predict theirs. It does not check results; use `lattice diff-test` for that.

Reproduce locally:
```bash
./benchmarks/run_benchmarks.sh
```

**Compiler comparison and gate** (`bench/`): `python3 bench/perf_loop.py` compares 5 workloads (ChaCha20, BLAKE2b, X25519, SoA f32 physics, grid stencil) against `clang`/`gcc -O3 -march=native -ffp-contract=off` with the same algorithm, sizes and 64-byte-aligned data. Every run must print exactly `bench/workloads/<name>.expected`, and times are the minimum of 7 runs of user+sys CPU time after a warm-up. `bench/gate.sh` fails on a mismatch, a missing input or a slowdown of more than 5% against `bench/baseline.json` (locked 2026-11-29 under heavy machine load: geomean 0.93x clang, physics 1.01x). `bench/victims/run_victims.py` runs 9 larger programs and checks their full outputs against C references. Its GPU rows compare an `@gpu fn` kernel (approximate rcp/rsqrt/ex2, bf16 tensor cores) with the **single-threaded scalar C** reference, so a "100x faster" there is GPU vs one CPU core, not a compiler comparison.

---

## Build & Quick Start

```bash
make -j4

# Compile and run a unified .lats program (defmacro + crc32q/cas64 + AVX2 + RTX GPU)
./lattice compile examples/unified_all.lats -o /tmp/unified_all
/tmp/unified_all

# Self-hosting bootstrap: stage 2 and stage 3 of bootstrap/compiler.lats must be identical
make bootstrap-lats

# Emit AArch64/NEON ELF64 object
./lattice build examples/arm64_neon.lats arm64_neon_axpy -o /tmp/arm_axpy.o

# Emit GPU shaders (SPIR-V, PTX, WGSL, GLSL, Metal, HLSL)
./lattice build examples/game_shaders.lats gpu_particles_wgsl -o /tmp/particles.wgsl
./lattice build examples/game_shaders.lats gpu_particles_spv  -o /tmp/particles.spv
./lattice spirv-dis /tmp/particles.spv

# Run the CPU test suite (examples, r7 scripts, regress/); make test-gpu needs a CUDA GPU
make test
```

---

## Language Notes & Limits

- **Arity**: calls to functions the program defines, and to externs with typed parameters, must pass the right number of arguments. Externs with untyped parameters and plan calls are not checked.
- **`@safe` fns** (all fns under `--safe-default`; `@trusted`/`@system` opt out) only dereference memory whose extent the compiler knows. They reject raw memory builtins (`load*`/`store*`, `call_fn`, ...) and indexing a pointer of unknown length; typed arrays are bounds-checked and cannot be reassigned. A struct-typed variable (`(let s (struct S) x)`, `(set s x)`) and a struct-typed parameter of any called function (`(f x)` for `(fn f ((p S)) ...)`) only accept a variable of that struct type or a stack/global buffer at least the struct's size, never an integer, expression or array of structs. Plans whose kernel takes tables or reductions get raw buffer pointers and a count, so `@safe` fns cannot call them. Untyped parameters and externs still take any value: those callees are trusted code.
- **`select`** `(select c a b)` evaluates `c`, then only the chosen arm, like `if`: `(select (!= b 0) (/ a b) 0)` never divides by zero and an arm with a call, load or store runs only when chosen. Arms of plain arithmetic, logic, compares and `f32` math cannot trap, so the compiler may evaluate both and emit a branch-free `cmov`. (Plane-1/2 kernel `select` is a per-lane SIMD blend of two computed values.)
- **Scope**: `let` is block-scoped. An inner `let` shadows the outer variable only until the block ends.
- **Your functions win over builtins** of the same name (`popcnt64`, `udiv`, ...). `sizeof` and `offsetof` are reserved.
- **Rejected with an error**: unknown type names; duplicate functions, globals, constants, structs, fields, parameters and `case` values; a constant and a global with the same name; a function with the same name as a plan; function names starting with `__lat_` (reserved for the compiler); assigning a whole struct or stack array (assign its members or use `memcpy`); malformed numbers, integer literals above 2^64-1 and implicit `enum` values past the largest i64; unknown string/character escapes (supported in strings: `\n \t \r \\ \' \"`, `\xHH` and octal `\o`..`\ooo`, so `\0` is NUL; character literals currently take only a single character after `\`); malformed forms and chained comparisons such as `(< a b c)` (use `&&`).
- **CPU features**: Plane-0 code may use AVX/AVX2 (auto-vectorized loops, `f32_*` ops in optimized functions) and BMI1 `andn`, plus the instructions of the intrinsics you call (`crc32q` SSE4.2, `popcnt64` POPCNT, `clz64` LZCNT, `ctz64` BMI1, `pext64`/`bzhi64` BMI2). CPU plans need AVX, AVX2 with `(vectorize avx2)`, and FMA with `(fma on)`. Hosted Linux executables check for these at startup and exit with an error naming the missing extensions. Object files, `--freestanding`, `--direct-elf`, Win64 and macOS outputs have no such check, so the program embedding them must make sure the CPU has them. `--no-sse` turns the vectorizers off and rejects float operations and CPU plans, so the code uses general-purpose registers only.
- **CLI**: unknown or inapplicable options are errors, `--opt=value` is accepted, and an output path that would overwrite the input is refused. Linker options (`-lNAME`, `-LDIR`, `-Wl,...`, `--ldflags`) only apply to hosted Linux executables, so they are errors for `.o` outputs, `--freestanding`, `--direct-elf` and `--target` builds. `--target=win64` and `--target=macos` always write an object file, so their output must be named `*.o` or `*.obj`.
- **Identifiers** are limited to 63 characters; **string literals** to 255 bytes (250 in the self-hosted `compiler.lats`). Longer ones, including a `build --symbol` over 63 characters, are errors, never silently truncated.
- **Structs** cannot contain themselves by value; use a `ptr` field for links.
- **`import`** accepts paths relative to the importing file or absolute paths.
- **Extern link names**: an extern links under its Lattice name unless it names another symbol: `(extern strtol ((s ptr) (end ptr) (base i64)) -> i64 (link "__isoc23_strtol"))` and `(extern-global env (link "environ"))`. Source code calls `strtol`; the object file references `__isoc23_strtol` on every target (ELF, COFF, and Mach-O, which adds its `_` prefix as for every symbol; `--direct-elf` has no externs). This is C's `__asm__("sym")` label, for functions glibc renames (C23 `strtol` → `__isoc23_strtol`, `*64` LFS names). The link name is 1-63 characters from `[A-Za-z0-9_.$@]`. Every reference to the name uses it, including calls compiled before the declaration was seen; all declarations of one extern must agree on it, and a function the program defines cannot have one. Two names linking to one symbol (or a direct call to `__isoc23_strtol` next to `strtol`) share a single symbol. The bootstrap compiler rejects link names with an error.
- **Typed `extern`** return types `i32|u32|i16|u16|i8|u8|bool` are sign/zero-extended after the call. `lattice bindgen <header.h> [-o out.lats] [-I dir] [-D name[=val]] [--no-cpp] [--target=linux|win64|macos]` emits these. It first runs the header through the C preprocessor (`$CC -E`, default `cc`), so calling-convention macros (`SDLCALL`), macro-generated prototypes (glibc `math.h`), `#ifdef` branches and typedefs from included headers resolve as a C compiler sees them; feature macros such as `-D_GNU_SOURCE` and include paths are passed through. Only the header's own library is bound: every header in its directory for a library directory like `SDL3/`, and only the header plus its `bits/`/`sys/` implementation files for a header directly in an include root like `/usr/include` (so `zlib.h` does not also bind `unistd.h`). Typedefs resolve from everything included (integer/float typedef chains by width, pointer, array, function-pointer and `va_list` types as `ptr`) plus common libc/POSIX ones (`size_t`, `pid_t`, ...). Enum returns get the enum's underlying type as GCC/Clang choose it: a C23 fixed type (`enum E : uint8_t`), the smallest fitting type for `packed` enums, otherwise `u32` without negative enumerators, `i32` with them, `i64` for wider values; a function returning an enum whose values bindgen cannot evaluate (e.g. `sizeof`) is skipped. C23 `[[...]]` attributes are ignored. A function declared with an `__asm__("symbol")` label is bound under its C name with that link name: glibc's C23 `strtol` is `(extern strtol (...) -> i64 (link "__isoc23_strtol"))`, so calling `strtol` gets the C23 one, as in C. Functions returning function pointers (`signal`) return `ptr`; repeated declarations are bound once. `--target` picks the ABI the bindings are for, matching `lattice compile --target`: `linux` (default, x86-64 System V LP64), `win64` (LLP64: `long`/`unsigned long` are `i32`/`u32`, `wchar_t`/`wint_t` are `u16`) and `macos` (LP64; Darwin asm labels such as `"_opendir$INODE64"` lose the leading `_` the Mach-O writer adds back). The preprocessor runs for the same target: for `win64` `$CC` if it is a mingw compiler, else `x86_64-w64-mingw32-gcc`, else clang (`$CC` or `clang`) with `--target=x86_64-w64-mingw32`; for `macos` clang with `--target=x86_64-apple-macos` (point it at an SDK with `SDKROOT` or `-isysroot`). Without one bindgen stops with an error (`--no-cpp` still applies the target's type widths). Enums use GCC's rules on every target; MSVC always makes them `int`, which agrees for enums whose values fit in an `int`. Struct/union-by-value, `long double`/`_Float128`, and unknown-typedef signatures are skipped with a `; bindgen: skipped` comment. If the preprocessor fails (or cannot be run) bindgen stops with an error; `--no-cpp` scans the raw header text instead, which cannot expand macros or choose `#ifdef` branches. Values are converted to `f32`/`f64` (int to float, and between the two widths) when their kind is evident from the source (float literals, which are exact at either width, `f32_*`/`f64_*` results, `f32`/`f64`/`i64` struct fields and array elements, typed extern results). This happens for typed extern parameters, `f32`/`f64` parameters of your own functions, the arguments of `f32_*`/`f64_*` builtins, and values stored into `f32`/`f64` struct fields and array elements (`(set (arrow p x) 1)` stores 1.0 into an `f32` field `x`). Such floats passed to a variadic slot are promoted to `f64`. A `let` takes the kind of its value, and kinds follow block scope: an inner `(let n (f64_from_int 4))` does not change what the outer `n` is. The variadic slot must be declared: print floats with `(extern printf ((fmt ptr) ...))`, not `(extern printf (fmt))`. Values of unknown kind (untyped parameters, `load*`, Lattice function results) pass as raw bits; convert integers explicitly with `f32_from_int`/`f64_from_int`.
- **`(extern-global NAME)`** is the address of a symbol defined elsewhere (another object, a linker script); read it with `(load64 NAME)`. Hosted ELF and Mach-O code takes the address from the GOT, so the data may live in a shared library. For data exported by a Windows DLL write **`(extern-global NAME dllimport)`**, the counterpart of MSVC's `__declspec(dllimport)`: under `--target=win64` the address is loaded from the import slot `__imp_NAME` that the DLL's import library provides, so it links with `-Wl,--disable-auto-import` and works wherever the DLL is loaded. Without it, mingw's ld auto-imports the variable with a 32-bit pseudo-relocation, which aborts at startup ("32 bit pseudo relocation ... out of range") when the DLL is more than 2 GiB from the executable, as it usually is. `dllimport` data must come from a DLL (GNU ld reports an undefined `__imp_NAME` for a static definition); other targets ignore the keyword.
- **`defmacro`** is hygienic for `let`-bound locals (renamed per expansion); `(where ...)` supports a top-level comparison joined by `&&`/`||` only in the first operand.
- **GPU `(fma off)`** (the default) forbids contraction: PTX `.rn` ops, SPIR-V `NoContraction`, GLSL/HLSL `precise`, MSL `#pragma METAL fp contract(off)` (MSL 3.2+; on older Metal also compile with `MTLCompileOptions.mathMode = .safe`). WGSL has no such control and drivers do fuse `a*b+c` there, so every WGSL product is written as `bitcast<f32>(bitcast<u32>(a * b) ^ pc.fma_guard)`. **The host must set the trailing `fma_guard: u32` member of `Params` to 0.** The compiler can't see that value, so it can't fuse the product into an add. That WGSL `Params` (and its binding) also exists for vertex/fragment stages without scalars. Fragment fields 0–3 write color location 0; fields ≥ 4 write locations 1–7 (see stage interface locations below). `(layout p aos)` is CPU-only.
- **GPU compute dispatch**: element `gid.y * (num_workgroups.x * workgroup) + gid.x` is processed when it is `< count`. A 1D dispatch of `ceil(count / workgroup)` groups still works, but one dimension is capped at 65535 workgroups, so for larger counts dispatch `(gx, gy, 1)` with `gx * gy * workgroup >= count`, for example `gx = min(groups, 65535)` and `gy = ceil(groups / gx)`. SPIR-V/GLSL read `gl_NumWorkGroups` and WGSL reads `@builtin(num_workgroups)`. MSL reads `threads_per_grid` (row pitch `grid.x`). HLSL has no group-count builtin, so its `cbuffer Params` ends with `uint groups_x`, which the host sets to `gx` (it may be left 0 for a 1D dispatch). Dispatch z must be 1.
- **Stage interface locations** (vertex/fragment, every backend: SPIR-V and GLSL `Location`, HLSL `TEXCOORDn`/`SV_Targetn`, MSL `attribute(n)`/`user(locn)`/`color(n)`, WGSL `@location(n)`) follow field indices, not which fields a stage touches. Each table param the stage reads takes a range of input locations, one per field, in declaration order: location = range start + field index. Each table param it writes takes a range for its fields ≥ 4 (fields 0–3 are `gl_Position` / colour 0): location = range start + field index − 4, with the first range starting at 0 in a vertex stage and at 1 in a fragment stage. So a vertex output table and a fragment input table that list the same varyings in the same order (the fragment table without the 4 position fields) always link, whichever fields each stage uses.
- **Vulkan shader parameters** (SPIR-V targets only): `(name ubo T)`, `(name push_constant T)`, `(name sampler2D)`, `(name sampler2DShadow)`. `ubo`, `sampler2D` and `sampler2DShadow` take an optional `(binding set n)`, e.g. `(tex sampler2D (binding 1 1))`. Two params with the same explicit `(set, n)` are an error. Everything else is auto-numbered in set 0, skipping every explicitly used set-0 binding: compute SSBOs first (one per used field, in param/field order), then the `ubo`/sampler params without `(binding ...)`. `ubo` and `push_constant` fields may be `f32`/`i32`/`u16`/`i16`/`u8`. Each field is aligned to its own size (the std140/std430 scalar rule, i.e. the C layout of a struct with the same fields), so the host can pass the matching C struct as-is. `u8` needs `uniformAndStorageBuffer8BitAccess` (ubo) or `storagePushConstant8` (push constant), and `u16`/`i16` need `uniformAndStorageBuffer16BitAccess` or `storagePushConstant16`. The push-constant block is `[u32 count (compute only)] [f32 scalar params] [each push_constant param, starting 4-byte aligned]`. If that block is larger than 128 bytes (the `maxPushConstantsSize` every Vulkan device supports), the plan is an error, and the same applies to GLSL plans. Move the larger data into a `ubo`. Table params have at most 32 fields; `ubo`/`push_constant` types may have up to 128.
- **Pipelines** forward stage results exactly as a sequential run would (narrow-type stores are clamped and rounded before forwarding, on CPU and GPU targets alike).
- **Non-f32 fields (`u8`/`u16`/`i16`/`i32`)** work on every target. Loads widen to f32. Stores turn NaN into 0, clamp to the field's range in f32, round half to even, then convert, which gives the same values as the CPU backends. Example: [examples/gpu_int_fields.lats](examples/gpu_int_fields.lats). Compute buffers keep the CPU column layout (tightly packed, little-endian), one buffer per field:
  - **SPIR-V**: `u8`/`u16`/`i16` are `StorageBuffer`-class arrays of 8/16-bit ints. The module declares `StorageBuffer8BitAccess`/`StorageBuffer16BitAccess` and `SPV_KHR_8bit_storage`/`SPV_KHR_16bit_storage`/`SPV_KHR_storage_buffer_storage_class`. Enable the Vulkan features `storageBuffer8BitAccess`/`storageBuffer16BitAccess` (core in Vulkan 1.2, extensions before that). `i32` needs nothing extra.
  - **GLSL 450** (Vulkan GLSL): `uint8_t`/`uint16_t`/`int16_t` arrays via `GL_EXT_shader_8bit_storage`/`GL_EXT_shader_16bit_storage`. The device features are the same as for SPIR-V. Compile with `--target-env=vulkan1.1` or newer: glslang's Vulkan 1.0 output uses `Uniform`+`BufferBlock`, which needs `uniformAndStorageBuffer8BitAccess` instead.
  - **MSL**: native `uchar`/`ushort`/`short`/`int` device pointers.
  - **WGSL** has no 8/16-bit storage types, so `u8`/`u16`/`i16` are bound as `array<u32>` words. A written field is `array<atomic<u32>>`: each store is an `atomicAnd` that clears the invocation's bits, then an `atomicOr` that sets them. Reads of a written field use `atomicLoad`. Invocations that share a word therefore never race.
  - **HLSL**: `u8`/`u16`/`i16` use `ByteAddressBuffer`/`RWByteAddressBuffer` words with `InterlockedAnd` + `InterlockedOr` stores. Reads of a written field use `InterlockedOr(addr, 0, v)`. This works on SM 5.0+ and needs neither `-enable-16bit-types` nor 8-bit types. `i32` uses `(RW)StructuredBuffer<int>`.
  - On WGSL and HLSL, round the byte size of each packed buffer up to a multiple of 4. The padding bytes past `count` are never modified.
  - **Vertex/fragment stages**: a non-f32 field is a 32-bit integer input or output (`uint` for `u8`/`u16`, `int` for `i16`/`i32`), and integer varyings are flat (`Flat` / `flat` / `@interpolate(flat)` / `nointerpolation`). Use integer vertex formats (e.g. `R8_UINT`, `R16_SINT`, `R32_SINT`) and integer colour targets for fragment fields ≥ 4. Fields 0–3 go to `gl_Position` / colour 0 as floats that hold the rounded and saturated value.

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
| `src/p0_ptx.c` | Direct zero-dependency PTX 8.0 / 8.4 backend for user-space `@gpu fn` kernels (`.shared`, `bar.sync`, `shfl.sync`, `cp.async`, `ldmatrix`, Tensor Core `mma`) |
| `src/elf_emit.c` / `src/coff_emit.c` / `src/macho_emit.c` | Direct ELF64 (`EM_X86_64` & `EM_AARCH64`) + direct `ET_EXEC` + Win64 PE/COFF + macOS Mach-O 64-bit (`ARM64` & `x86_64`) |
| `bootstrap/compiler.lats` | Self-hosting `.lats` → x86-64 ELF64 compiler (`make bootstrap-lats`) |
