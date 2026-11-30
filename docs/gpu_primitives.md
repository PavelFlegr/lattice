# Lattice `@gpu fn` — Direct PTX 8.0 / 8.4 Kernel Primitives

Lattice exposes low-level NVIDIA GPU kernel primitives directly in `.lats` via **`@gpu fn`**, compiled straight from Plane-0 3-address IR (`P0Func`) to PTX 8.0 / 8.4 by [`src/p0_ptx.c`](../src/p0_ptx.c) and launched at runtime via `dlopen("libcuda.so.1")` — with **zero CUDA SDK, zero `nvcc`, and zero LLVM**.

This lets you write arbitrary tiled Tensor Core kernels (GEMMs, FlashAttention, fused RMSNorm/Softmax, custom reductions, quantizers, etc.) in user-space `.lats` libraries instead of hardcoding domain kernels into the compiler.

---

## 1. Defining & Launching Kernels

### Defining a `@gpu` kernel

```lisp
(extern gpu_alloc (bytes))
(extern gpu_h2d (dst src bytes))
(extern gpu_d2h (dst src bytes))
(extern gpu_sync ())

(fn @gpu my_kernel (d_out d_in n)
    (let gid (+ (* (gpu_ctaid_x) (gpu_ntid_x)) (gpu_tid_x)))
    (if (< gid n)
        (store32 (+ d_out (* gid 4)) (load32 (+ d_in (* gid 4))))))

(global HOST 4096)

(fn main ()
    (iota HOST 1000 0.0 1.0)
    (let d_in (gpu_alloc 4000))
    (let d_out (gpu_alloc 4000))
    (gpu_h2d d_in HOST 4000)
    (gpu_launch my_kernel 4 1 1 256 1 1 0 d_out d_in 1000)   ; 4 blocks x 256 threads
    (gpu_sync)
    (fill HOST 1000 0.0)
    (gpu_d2h HOST d_out 4000)
    (return (!= (f32_to_int (load32 (+ HOST 3996))) 999)))   ; HOST[999] copied back
```

- **Parameters**: Up to **16** scalar 64-bit parameters (device pointers, integers, or `f32` bit-patterns in the low 32 bits).
- **Control flow**: Structured control flow (`if`/`else`, `while`, `break`, `continue`, `return`) and local variables (`let`, `set`, `array`).
- **Helper inlining**: Regular non-`@gpu` helper `fn`s called from a `@gpu fn` are inlined into the kernel by `p0_inline_calls`.
- **PTX target auto-selection**: Emits `.version 8.0` / `.target sm_80` (Ampere+) by default, and automatically upgrades to `.version 8.4` / `.target sm_89` (Ada / Blackwell) when FP8 ops (`mma_m16n8k32_fp8_f32` or `cvt_f32x2_to_fp8x2`) are used.
- **Hosted Linux executables**: `@gpu fn` kernels embed their PTX in `.rodata` and link against Lattice's `libcuda.so.1` driver runtime (same as `(target ptx)` plans).

### Launching from host code

```lisp
(gpu_launch kernel_name gx gy gz bx by bz smem_bytes arg0 arg1 ...)
```

| Argument | Meaning |
| :--- | :--- |
| `kernel_name` | Identifier of a `@gpu fn` |
| `gx, gy, gz` | Grid dimensions (blocks). Launching with any grid or block dimension `0` is a no-op. |
| `bx, by, bz` | Block dimensions (threads per block). Launching with any dimension `0` is a no-op. |
| `smem_bytes` | Dynamic `.shared` memory size in bytes. If `> 49152`, the runtime automatically calls `cuFuncSetAttribute(CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES)` so Ada/Blackwell kernels can request > 48 KB. |
| `arg0 ...` | `0..16` kernel arguments matching the `@gpu fn` parameter list. |

The compiler checks that `kernel_name` is a `@gpu fn` and that the number of kernel arguments equals its parameter count; anything else is a compile error. Calling a `@gpu fn` directly from host code is a compile error too (use `gpu_launch`). Each grid/block dimension and `smem_bytes` must fit in 32 bits: a larger or negative value stops the program with an error instead of wrapping.

The launch runs on the calling thread's current CUDA stream (default stream unless set via `gpu_set_stream`, or the capture stream while a graph is being captured, see [Host runtime](#6-host-runtime-memory-streams-and-cuda-graphs)). Standard host memory helpers (`gpu_alloc`, `gpu_free`, `gpu_h2d`, `gpu_d2h`, `gpu_h2d_async`, `gpu_d2h_async`, `gpu_sync`, `gpu_stream_create`, `gpu_stream_sync`, `gpu_stream_destroy`) are declared as `(extern ...)` and resolved by the same runtime.

---

## 2. Value Representation

All Plane-0 vregs are 64-bit (`u64`/`i64`). Single-precision floats (`f32`) are held as IEEE-754 bit patterns in the low 32 bits of a vreg (e.g., `(f32_from_int 1)` or hex bit literals like `0x3FB8AA3B`). Standard Plane-0 scalar integer (`+`, `-`, `*`, `/`, `%`, `&`, `|`, `^`, `<<`, `>>`, `>>>`, `add32`, `sub32`, `not32`, `rol32`, `ror32`, `rol64`, `ror64`, `ult`/`ule`/`ugt`/`uge`, `select`, `clz64`, `ctz64`, `popcnt64`) and `f32` (`f32_add`, `f32_sub`, `f32_mul`, `f32_div`, `f32_min`, `f32_max`, `f32_lt`, `f32_gt`, `f32_neg`, `f32_sqrt`, `f32_from_int`, `f32_to_int`) operations all lower directly to PTX.

They give the same results as the CPU backends:
- Shift counts are taken modulo 64 (`1 << 64` is `1`), and `rol32`/`ror32` counts modulo 32, as on x86. PTX itself would clamp them.
- `i8`/`i16`/`i32` array elements and struct fields are sign-extended when loaded; `u8`/`u16`/`u32` ones are zero-extended.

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

---

## 6. Host runtime: memory, streams and CUDA graphs

These are resolved by the generated runtime when declared `(extern ...)`; handles are 64-bit values.

| Function | Meaning |
| :--- | :--- |
| `(gpu_alloc bytes)` | Device allocation. `(gpu_alloc 0)` returns `0`, a null handle that every op accepts with size 0 and `gpu_free` ignores. An allocation failure stops the program. |
| `(gpu_free d)` | Frees `d` (`0` is a no-op). |
| `(gpu_alloc_pinned bytes)` | Page-locked (pinned) host memory via `cuMemHostAlloc` (required for async DMA). Unlike `gpu_alloc`, `bytes` must be `> 0`; allocation failure stops the program. |
| `(gpu_free_pinned p)` | Frees pinned host memory `p` (`0` is a no-op). |
| `(gpu_h2d d host bytes)` / `(gpu_d2h host d bytes)` | Synchronous copies. |
| `(gpu_h2d_async d host bytes s)` / `(gpu_d2h_async host d bytes s)` | Copies on stream `s` (use `gpu_alloc_pinned` host memory). |
| `(gpu_stream_create)`, `(gpu_stream_sync s)`, `(gpu_stream_destroy s)` | Streams. |
| `(gpu_set_stream s)` | Makes `s` the calling thread's current stream (`0` = default stream). `gpu_launch` and the built-in ops run on it. |
| `(gpu_sync)` | Waits for all work on the device. |
| `(gpu_graph_begin s)` | Starts capturing a CUDA graph on stream `s` (`0` means the current stream, which must then not be the default stream). Until `gpu_graph_end`, `s` is the thread's current stream, so `gpu_launch` and the built-in ops issued by this thread are recorded into the graph; you do not need `gpu_set_stream`. One capture per thread at a time. |
| `(gpu_graph_end s)` | Ends the capture (`s` must be the stream passed to `gpu_graph_begin`, or `0`), restores the stream that was current before `gpu_graph_begin`, and returns an executable graph. |
| `(gpu_graph_launch g s)` | Replays graph `g` on stream `s` (`0` = current stream). It runs asynchronously; use `gpu_stream_sync`. |
| `(gpu_graph_destroy g)` | Frees `g`. |

During a capture only stream work may be issued: the synchronous copies, `gpu_sync` and Plane 1/2 `(target ptx)` plans (which copy and synchronise) are not capturable and make CUDA report an error. A graph records buffer addresses, so the buffers it uses must stay allocated while it is replayed. Some built-in ops keep a small per-stream scratch buffer (`gpu_linear_ce_f32` with the default scale, `gpu_flash_attn_bwd_bf16`); a later call on the same stream with a larger shape reallocates it, after which a graph captured earlier with that op must be captured again.

---

## 7. Built-in LLM training ops

Declaring one of these `(extern ...)` makes the compiler embed its PTX module and a C wrapper in the executable. Sizes are `i64` and must fit the 32-bit ranges the kernels use (otherwise the program stops with an error); several ops pack two or more sizes into one argument as shown. `f32` scalars are passed as bit patterns (`*_bits`). The compiler checks at build time that every kernel a wrapper launches exists in its module.

| Op | Computes |
| :--- | :--- |
| `gpu_emb_fwd_f32 out w toks m d` | `out[i, :] = w[toks[i], :]` for `m` rows of width `d`; `toks` are `i32` and must be valid rows of `w`. |
| `gpu_emb_bwd_f32 gw dy toks m d` | `gw[toks[i], :] += dy[i, :]` (atomic; zero `gw` first). |
| `gpu_axpby_f32 out a b sa_bits sb_bits n` | `out = sa * a + sb * b`. |
| `gpu_scale_f32 x s_bits n` | `x *= s` in place. |
| `gpu_sumsq_f32 out x n` | `out[0] += sum(x^2)` (atomic; zero `out[0]` first). |
| `gpu_adamw_update_f32 w g m v lr_wd b1_b2 ibc n` | Decoupled AdamW with eps 1e-8. Pairs of f32 bit patterns are packed `(hi << 32) \| lo`: `lr_wd = (lr, wd)`, `b1_b2 = (beta1, beta2)`, `ibc = (1 / (1 - beta1^t), 1 / (1 - beta2^t))`. Updates `m`, `v` and `w` in place. |
| `gpu_qkv_prep_bf16 q k v qkv qnw knw cs bs_nh_nkv` | Splits `qkv [B, S, (nh + 2 nkv) * 64]` (f32) into bf16 `q`, `k`, `v [B * nh, S, 64]`: RMSNorm (eps 1e-6) with weights `qnw`/`knw` and RoPE on Q and K, V copied; K and V are repeated for the `nh / nkv` query heads of each KV head. `cs` holds `cos [S, 32]` then `sin [S, 32]`. `bs_nh_nkv = (B << 44) \| (S << 24) \| (nh << 12) \| nkv`; `nh` must be a multiple of `nkv`. |
| `gpu_q_bwd_f32 dqkv gqnw dq qkv qnw cs bs_nh_nkv` | Backward of the Q part of `gpu_qkv_prep_bf16`: writes the Q columns of `dqkv` and adds to `gqnw` (zero it first). `dq` is f32 `[B * nh, S, 64]`. |
| `gpu_kv_bwd_f32 dqkv gknw dk dv qkv knw cs bs_nh_nkv` | Backward of the K and V parts: sums the repeated heads, writes the K and V columns of `dqkv` and adds to `gknw` (zero it first). |
| `gpu_attn_tr_f32 out in b_s h_dir` | f32 transpose of 64-wide heads: `dir 0` is `[B, H, S, 64] -> [B, S, H, 64]`, `dir 1` the reverse. `b_s = (B << 32) \| S`, `h_dir = (H << 32) \| dir`. |
| `gpu_flash_attn_bwd_bf16 dq dk dv q k v o_do bh_s` | Causal attention backward for head dim 64 (scale 1/8): bf16 `q`, `k`, `v [BH, S, 64]`, `o_do` points to two device handles `(o, dO)` (f32 forward output and its gradient); writes f32 `dq`, `dk`, `dv`. `bh_s = (BH << 32) \| S`. |
| `gpu_flash_attn_bf16 o q k v bh_s d_flags` | FlashAttention forward, `D <= 128`; `d_flags = (flags << 32) \| D` with flags bit 0 causal, bit 1 f32 output. |
| `gpu_gemm_bf16 c a b m n k`, `gpu_gemm_fp8 ...` | `C[M, N] = A[M, K] B[N, K]^T` (bf16 or fp8 e4m3 inputs, f32 output). |
| `gpu_gemm_bf16_ex c a b m n k flags` | Flags: 1 A stored `[K, M]`, 2 B stored `[K, N]`, 4 bf16 output, 8 accumulate into `C`. |
| `gpu_gemm_fp8_ex c a b sa sb m_n k_flags` | As `_ex` above plus bit 16: dequantise with the scalars `sa[0] * sb[0]` instead of the per-row `sa[m]` and per-column `sb[n]` scales. The scales apply to both f32 and bf16 output. `m_n = (M << 32) \| N`, `k_flags = (flags << 32) \| K`. |
| `gpu_gemm_fp8_batched c a b sa sb m_n k_b flags` | `B` independent `gpu_gemm_fp8_ex` products in one launch, `k_b = (K << 32) \| B`: batch `b` uses `a + b*M*K`, `b + b*N*K`, `c + b*M*N` elements and its own scales, `sa[b]`, `sb[b]` with flag 16, else per-row `sa[b*M + m]` and per-column `sb[b*N + n]`. |
| `gpu_linear_ce_f32 loss logits targets rows vocab scale_bits` | Fused cross-entropy: adds `scale * sum(lse - logit[target])` to `loss[0]` (zero it first) and overwrites `logits` with `scale * (softmax - one_hot)`. A row whose `i32` target is outside `[0, vocab)` (for example PyTorch's `ignore_index = -100`) is ignored: no loss and a zero gradient row. `scale_bits = 0` means the mean over the rows that are not ignored, as in PyTorch's `reduction='mean'`; when every row is ignored the loss and gradient are 0 (PyTorch gives NaN). |
| `gpu_rmsnorm_f32 out x w rows cols eps_bits` | `out = x / sqrt(mean(x^2) + eps) * w` per row. |
| `gpu_rmsnorm_bwd_eps_f32 dx dw dy x w rows_cols eps_bits` | Its backward with the forward pass's eps: writes `dx`, adds to `dw` (zero it first). `rows_cols = (rows << 32) \| cols`. |
| `gpu_rmsnorm_bwd_f32 dx dw dy x w rows_cols` | **Deprecated**: the same with eps fixed at 1e-6, which is wrong for a forward pass with another eps. Use `gpu_rmsnorm_bwd_eps_f32`. |
| `gpu_softmax_f32`, `gpu_add_f32`, `gpu_relu2_fwd_f32`, `gpu_relu2_bwd_f32`, `gpu_sgd_update_f32`, `gpu_zero_f32`, `gpu_f32_to_bf16`, `gpu_transpose_f32_to_bf16` | Row softmax, `a + b`, `max(x, 0)^2` and its backward, `w -= lr * dw`, zero fill, bf16 conversion (round to nearest even). |
| `gpu_f32_to_fp8_rowwise`, `gpu_transpose_f32_to_fp8_rowwise`, `gpu_absmax_scale_f32`, `gpu_f32_to_fp8_scaled`, `gpu_transpose_f32_to_fp8_scaled`, `gpu_fp8_scale_rc`, `gpu_fp8_accum_scaled`, `gpu_rmsnorm_fp8`, `gpu_relu2_fp8` | FP8 e4m3 quantisation helpers (row-wise or tensor-wise scales). |
| `gpu_relu2_bwd_fp8 out out_t scale grad pre rows cols` / `gpu_f32_to_fp8_dual out out_t scale src rows cols` | Quantise `grad * 2 max(pre, 0)` (or `src`) divided by `scale[0]` to fp8 `[rows, cols]` and its transpose `[cols, rows]`; either output may be `0` to skip it. Any number of rows. |

The ops run on the calling thread's current stream and are asynchronous; call `gpu_sync` (or `gpu_stream_sync`) before reading results on the host.
