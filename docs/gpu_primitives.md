# Lattice `@gpu fn` — Direct PTX 8.0 / 8.4 Kernel Primitives

Lattice exposes low-level NVIDIA GPU kernel primitives directly in `.lats` (and `.lat`) via **`@gpu fn`**, compiled straight from Plane-0 3-address IR (`P0Func`) to PTX 8.0 / 8.4 by [`src/p0_ptx.c`](../src/p0_ptx.c) and launched at runtime via `dlopen("libcuda.so.1")` — with **zero CUDA SDK, zero `nvcc`, and zero LLVM**.

This lets you write arbitrary tiled Tensor Core kernels (GEMMs, FlashAttention, fused RMSNorm/Softmax, custom reductions, quantizers, etc.) in user-space `.lats` libraries instead of hardcoding domain kernels into the compiler.

---

## 1. Defining & Launching Kernels

### Defining a `@gpu` kernel

In `.lats`:
```lisp
(fn @gpu my_kernel (d_out d_in n)
    (let gid (+ (* (gpu_ctaid_x) (gpu_ntid_x)) (gpu_tid_x)))
    (if (< gid n)
        (store32 (+ d_out (* gid 4)) (load32 (+ d_in (* gid 4))))))
```

In `.lat`:
```c
@gpu fn my_kernel(d_out, d_in, n) {
    let gid = gpu_ctaid_x() * gpu_ntid_x() + gpu_tid_x();
    if gid < n {
        store32(d_out + gid * 4, load32(d_in + gid * 4));
    }
}
```

- **Parameters**: Up to **16** scalar 64-bit parameters (device pointers, integers, or `f32` bit-patterns in the low 32 bits).
- **Control flow**: Full structured control flow (`if`/`else`, `while`, `for`, `break`, `continue`, `return`) and local variables (`let`, `set`, `array`).
- **Helper inlining**: Regular non-`@gpu` helper `fn`s called from a `@gpu fn` are inlined into the kernel by `p0_inline_calls`.
- **PTX target auto-selection**: Emits `.version 8.0` / `.target sm_80` (Ampere+) by default, and automatically upgrades to `.version 8.4` / `.target sm_89` (Ada / Blackwell) when FP8 ops (`mma_m16n8k32_fp8_f32` or `cvt_f32x2_to_fp8x2`) are used.
- **Hosted Linux executables**: `@gpu fn` kernels embed their PTX in `.rodata` and link against Lattice's `libcuda.so.1` driver runtime (same as `target = ptx` plans).

### Launching from host code

```lisp
(gpu_launch kernel_name gx gy gz bx by bz smem_bytes arg0 arg1 ...)
```

| Argument | Meaning |
| :--- | :--- |
| `kernel_name` | Identifier of a `@gpu fn` |
| `gx, gy, gz` | Grid dimensions (blocks). Launching with any dimension `0` is a no-op. |
| `bx, by, bz` | Block dimensions (threads per block). |
| `smem_bytes` | Dynamic `.shared` memory size in bytes. If `> 49152`, the runtime automatically calls `cuFuncSetAttribute(CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES)` so Ada/Blackwell kernels can request > 48 KB. |
| `arg0 ...` | `0..16` kernel arguments matching the `@gpu fn` parameter list. |

The launch runs on the calling thread's current CUDA stream (default stream unless set via `gpu_set_stream`). Standard host memory helpers (`gpu_alloc`, `gpu_free`, `gpu_h2d`, `gpu_d2h`, `gpu_h2d_async`, `gpu_d2h_async`, `gpu_sync`, `gpu_stream_create`, `gpu_stream_sync`, `gpu_stream_destroy`) are declared as `(extern ...)` and resolved by the same runtime.

---

## 2. Value Representation

All Plane-0 vregs are 64-bit (`u64`/`i64`). Single-precision floats (`f32`) are held as IEEE-754 bit patterns in the low 32 bits of a vreg (e.g., `(f32_from_int 1)` or hex bit literals like `0x3FB8AA3B`). Standard Plane-0 scalar integer (`+`, `-`, `*`, `/`, `%`, `&`, `|`, `^`, `<<`, `>>`, `>>>`, `add32`, `sub32`, `not32`, `ult`/`ule`/`ugt`/`uge`, `select`, `clz64`, `ctz64`, `popcnt64`) and `f32` (`f32_add`, `f32_sub`, `f32_mul`, `f32_div`, `f32_min`, `f32_max`, `f32_lt`, `f32_gt`, `f32_neg`, `f32_sqrt`, `f32_from_int`, `f32_to_int`) operations all lower directly to PTX.

---

## 3. Intrinsic Reference

### Coordinates & Special Registers

| Intrinsic | PTX | Notes |
| :--- | :--- | :--- |
| `(gpu_tid_x)` / `_y` / `_z` | `%tid.x` / `.y` / `.z` | Thread index within block |
| `(gpu_ntid_x)` / `_y` / `_z` | `%ntid.x` / `.y` / `.z` | Block dimensions |
| `(gpu_ctaid_x)` / `_y` / `_z` | `%ctaid.x` / `.y` / `.z` | Block index within grid |
| `(gpu_nctaid_x)` / `_y` / `_z` | `%nctaid.x` / `.y` / `.z` | Grid dimensions |
| `(gpu_laneid)` | `%laneid` | Lane index within warp (`0..31`) |
| `(gpu_warpid)` | `%tid.x >> 5` | Logical warp index within CTA (not hardware SM slot) |
| `(gpu_activemask)` | `activemask.b32` | Active lane bitmask in current warp |
| `(gpu_smem_ptr)` | `mov.u64 %v, __lat_smem` | `.shared`-space base address of dynamic shared memory |

### Shared Memory & Synchronization

| Intrinsic | PTX | Notes |
| :--- | :--- | :--- |
| `(smem_load8 addr)` / `16` / `32` / `64` | `ld.shared.{u8,u16,u32,u64}` | `addr` is in `.shared` space (e.g., `(+ (gpu_smem_ptr) off)`) |
| `(smem_store8 addr val)` / `16` / `32` / `64` | `st.shared.{u8,u16,u32,u64}` | Stores low 8/16/32/64 bits of `val` |
| `(smem_load_v4 dst_local smem_addr)` | `ld.shared.v4.u32` | Loads 16 bytes into local `u32[4]` array `dst_local` |
| `(smem_store_v4 smem_addr src_local)` | `st.shared.v4.u32` | Stores 16 bytes from local `u32[4]` array `src_local` |
| `(bar_sync id)` | `bar.sync id` | CTA-wide barrier (typically `0`) |
| `(bar_warp_sync mask)` | `bar.warp.sync mask` | Warp-level barrier |

### Global Memory, 128-bit Vector Access & Atomics

| Intrinsic | PTX | Notes |
| :--- | :--- | :--- |
| `(load8 ptr)` / `16` / `32` / `64` | `ld.{global,generic}.{u8,u16,u32,u64}` | Uses `ld.local` for static local arrays |
| `(store8 ptr val)` / `16` / `32` / `64` | `st.{global,generic}.{u8,u16,u32,u64}` | Uses `st.local` for static local arrays |
| `(ld_global_v4 dst_local gmem_addr)` | `ld.global.v4.u32` | 128-bit coalesced load into local `u32[4]` |
| `(st_global_v4 gmem_addr src_local)` | `st.global.v4.u32` | 128-bit coalesced store from local `u32[4]` |
| `(atomic_add_f32 ptr val)` | `atom.global.add.f32` | Returns previous `f32` value |
| `(atomic_add_u32 ptr val)` | `atom.global.add.u32` | Returns previous `u32` value |
| `(atomic_cas_u32 ptr cmp val)` | `atom.global.cas.b32` | Atomic compare-and-swap; returns previous `u32` |

### Asynchronous Global-to-Shared Copy (`cp.async`)

| Intrinsic | PTX | Notes |
| :--- | :--- | :--- |
| `(cp_async_ca_16 smem_addr gmem_addr)` | `cp.async.ca.shared.global [s], [g], 16` | Cache-all 16-byte async copy |
| `(cp_async_cg_16 smem_addr gmem_addr)` | `cp.async.cg.shared.global [s], [g], 16` | Cache-global (L2 bypass L1) 16-byte async copy |
| `(cp_async_cg_16_z smem_addr gmem_addr src_bytes)` | `cp.async.cg.shared.global [s], [g], 16, src_bytes` | Zero-fills remaining `16 - src_bytes` bytes (bounds-safe tail) |
| `(cp_async_ca_4 smem_addr gmem_addr)` | `cp.async.ca.shared.global [s], [g], 4` | 4-byte async copy |
| `(cp_async_commit)` | `cp.async.commit_group` | Commits prior `cp.async` ops into a group |
| `(cp_async_wait N)` | `cp.async.wait_group N` | `N` must be an integer literal (`0` = wait for all committed groups; `1`/`2` = pipeline depth) |
| `(cp_async_wait_all)` | `cp.async.wait_all` | Waits for all outstanding `cp.async` operations |

### Warp Shuffles & Ballot

| Intrinsic | PTX | Notes |
| :--- | :--- | :--- |
| `(shfl_bfly_f32 val mask)` / `_u32` | `shfl.sync.bfly.b32` | XOR butterfly exchange across full warp (`0xffffffff`) |
| `(shfl_down_f32 val delta)` / `_u32` | `shfl.sync.down.b32` | Shift from higher lane `lane + delta` |
| `(shfl_up_f32 val delta)` / `_u32` | `shfl.sync.up.b32` | Shift from lower lane `lane - delta` |
| `(shfl_idx_f32 val src_lane)` / `_u32` | `shfl.sync.idx.b32` | Broadcast from `src_lane` |
| `(ballot_sync mask pred)` | `vote.sync.ballot.b32` | Bitmask of lanes in `mask` where `pred != 0` |

### Fast GPU Math & Low-Precision Conversions

| Intrinsic | PTX | Notes |
| :--- | :--- | :--- |
| `(f32_fma a b c)` | `fma.rn.f32` | `a * b + c` (fused multiply-add) |
| `(f32_ex2_approx x)` | `ex2.approx.ftz.f32` | Fast `2^x` (SFU) |
| `(f32_lg2_approx x)` | `lg2.approx.ftz.f32` | Fast `log2(x)` (SFU) |
| `(f32_rcp_approx x)` | `rcp.approx.ftz.f32` | Fast `1 / x` (SFU) |
| `(f32_rsqrt_approx x)` | `rsqrt.approx.ftz.f32` | Fast `1 / sqrt(x)` (SFU) |
| `(f32_abs x)` | `abs.f32` | `|x|` |
| `(cvt_f32_to_bf16 x)` | `cvt.rn.bf16.f32` | Returns 16-bit BF16 in low 16 bits |
| `(cvt_bf16_to_f32 h)` | `shl.b32 %r, h, 16` | Exact widening of BF16 bits to `f32` |
| `(cvt_f32x2_to_bf16x2 a b)` | `cvt.rn.bf16x2.f32` | Packs `a` (low 16b) and `b` (high 16b) into `u32` |
| `(cvt_f32x2_to_fp8x2 a b)` | `cvt.rn.satfinite.e4m3x2.f32` | Packs `a` (low 8b) and `b` (high 8b) into low 16b (`sm_89`) |
| `(cvt_f32_to_f16 x)` / `(cvt_f16_to_f32 h)` | `cvt.rn.f16.f32` / `cvt.f32.f16` | FP16 scalar conversion |
| `(cvt_f32x2_to_f16x2 a b)` | `cvt.rn.f16x2.f32` | Packs 2 `f32` into `f16x2` (`u32`) |

### Tensor Core `ldmatrix` & `mma`

| Intrinsic | PTX | Fragment Sizes |
| :--- | :--- | :--- |
| `(ldmatrix_x4 dst_local smem_addr)` | `ldmatrix.sync.aligned.m8n8.x4.shared.b16` | Writes `u32[4]` into `dst_local` |
| `(ldmatrix_x4_trans dst_local smem_addr)` | `ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16` | Transposed `u32[4]` |
| `(ldmatrix_x2 dst_local smem_addr)` | `ldmatrix.sync.aligned.m8n8.x2.shared.b16` | Writes `u32[2]` into `dst_local` |
| `(ldmatrix_x2_trans dst_local smem_addr)` | `ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16` | Transposed `u32[2]` |
| `(mma_m16n8k16_bf16_f32 d a b c)` | `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` | `d,c`: `u32[4]` (`f32`), `a`: `u32[4]`, `b`: `u32[2]` |
| `(mma_m16n8k16_f16_f32 d a b c)` | `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` | `d,c`: `u32[4]` (`f32`), `a`: `u32[4]`, `b`: `u32[2]` |
| `(mma_m16n8k32_fp8_f32 d a b c)` | `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32` | `d,c`: `u32[4]` (`f32`), `a`: `u32[4]`, `b`: `u32[2]` (`sm_89`) |

`d` and `c` may alias (e.g. `(mma_m16n8k16_bf16_f32 acc fa fb acc)`).

---

## 4. Register Tiles & Fragment Layout

Declare local fragment/accumulator arrays with `(let acc (array 4 u32))` (or `(array 64 u32)` for a multi-tile warp accumulator, indexing sub-tiles with `(+ acc (* t 16))` at constant offsets). `p0_ptx.c` tracks static offsets into `__lat_loc` and emits `ld.local`/`st.local` at compile-time offsets, which `ptxas` SROA-promotes directly into hardware SASS registers with zero local-memory spills.

For `mma.m16n8k16` (BF16/FP16) and `mma.m16n8k32` (FP8 e4m3), each warp computes a `16 x 8` output tile where lane `l = (gpu_laneid)`, `grp = l >> 2` (`0..7`), `c2 = (l & 3) * 2`:
- `acc[0]` → `(row = grp,     col = c2)`
- `acc[1]` → `(row = grp,     col = c2 + 1)`
- `acc[2]` → `(row = grp + 8, col = c2)`
- `acc[3]` → `(row = grp + 8, col = c2 + 1)`

---

## 5. Complete Example

See [`examples/gpu_primitives_test.lats`](../examples/gpu_primitives_test.lats) for 5 end-to-end verified user-space `@gpu fn` kernels:
1. Fused RMSNorm (`64 x 512`, `shfl_bfly_f32` + `.shared` + `bar_sync` + `rsqrt` + `fma`)
2. Fused Softmax (`64 x 512`, `shfl_bfly_f32` + `.shared` + `bar_sync` + `ex2` + `rcp`)
3. Parallel Dot Product (`shfl_down_f32` + `atomic_add_f32`)
4. Tiled BF16 Tensor Core GEMM (`64 x 64 x 64`, `cp_async_cg_16` + `ldmatrix_x4/x2` + `mma_m16n8k16_bf16_f32`)
5. FP8 e4m3 Tensor Core GEMM (`16 x 8 x 32`, `cvt_f32x2_to_fp8x2` + `ldmatrix_x4/x2` + `mma_m16n8k32_fp8_f32`)

```bash
./lattice compile examples/gpu_primitives_test.lats -o /tmp/gpu_prim_test && /tmp/gpu_prim_test
```
