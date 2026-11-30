CC = gcc
CFLAGS = -std=c11 -O2 -Wall -Wextra -Werror -g
LDFLAGS = -lm -lpthread

SRCS = src/main.c src/parser.c src/sema.c src/codegen_x64.c src/codegen_arm64.c src/gpu_emit.c src/elf_emit.c src/coff_emit.c src/macho_emit.c src/runtime.c src/unified_compiler.c src/lats_frontend.c src/cbindgen.c src/p0_opt.c src/p0_x64.c src/p0_ptx.c src/file_io.c src/ptx_gemm_sm120.c src/ptx_epilogue.c
OBJS = $(SRCS:.c=.o)
TARGET = lattice

.PHONY: all clean test test-gpu bootstrap-lats perf-bench perf-gate perf-lock bench-epilogue

all: $(TARGET)

# Stages go in a fresh private directory: fixed /tmp names collide between concurrent runs
# (or users) and can be pre-planted. Each recipe is one shell so the trap removes it on
# failure too.
bootstrap-lats: $(TARGET)
	set -e; dir=$$(mktemp -d); trap 'rm -rf "$$dir"' EXIT; \
	./$(TARGET) compile bootstrap/compiler.lats -o "$$dir/lats-stage1"; \
	"$$dir/lats-stage1" bootstrap/compiler.lats -o "$$dir/lats_s2.o"; \
	$(CC) -no-pie "$$dir/lats_s2.o" -o "$$dir/lats-stage2"; \
	"$$dir/lats-stage2" bootstrap/compiler.lats -o "$$dir/lats_s3.o"; \
	cmp "$$dir/lats_s2.o" "$$dir/lats_s3.o"; \
	cd "$$dir" && sha256sum lats_s2.o lats_s3.o

$(TARGET): $(OBJS)
	$(CC) $(CFLAGS) -o $@ $(OBJS) $(LDFLAGS)

src/%.o: src/%.c src/lattice.h src/lattice_sys.h src/p0_ir.h src/file_io.h src/ptx_epilogue.h src/ptx_gemm_sm120.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/unified_compiler.o: src/p0_build.inc src/alg_emit.inc

clean:
	rm -f $(OBJS) $(TARGET)

# make test: CPU-only regression suite. Outputs go to a private mktemp -d directory that the
# trap removes (fixed /tmp names collide between concurrent runs). GPU examples are in
# `make test-gpu` (the GPU is shared with other jobs, so plain `make test` does not run GPU code).
#
# r7 test convention: every examples/r7_*_test.lats / .sh is picked up automatically.
#   - If one of its first 3 lines is a header comment `; cmd: <command>` (also `# cmd:`),
#     that command is run with sh from the repository root. $LATTICE is the compiler
#     (./lattice) and $R7_TMP a private scratch directory for its outputs.
#   - Otherwise a .lats file is compiled with `./lattice compile` and run; it passes when
#     it exits 0. A .sh file without a cmd header is run as `sh <file> ./lattice`.
CPU_EXAMPLES = pure_lattice_demo all_hardware_test pure_nn_train pure_pde_heat \
	pure_graph_geometry pure_hw_crypto_telemetry pure_coalgebra_test \
	pure_fold_adt_machine_test pure_adt_generics_slices_test \
	autodiff_test math_magic_test unified_app strata_core_test
GPU_EXAMPLES = pure_gpu_typed_mem_test unified_all semiring_contract_test scan_monoid_test \
	algebraic_superpowers_test gpu_primitives_test llm_gpu_ptx codec_gpu_test \
	media_followup_test gpu_opt_bench pool_and_pinned_bench

test: $(TARGET)
	set -e; dir=$$(mktemp -d); trap 'rm -rf "$$dir"' EXIT; \
	./$(TARGET) check examples/particles.lats; \
	./$(TARGET) diff-test examples/particles.lats integrate_step; \
	./$(TARGET) bench examples/particles.lats integrate_step --count 2000000 --iters 20; \
	./$(TARGET) check examples/black_scholes.lats; \
	./$(TARGET) diff-test examples/black_scholes.lats compute_payoff; \
	./$(TARGET) bench examples/black_scholes.lats compute_payoff --count 2000000 --iters 20; \
	./$(TARGET) check examples/filtered_energy.lats; \
	./$(TARGET) diff-test examples/filtered_energy.lats filtered_step; \
	./$(TARGET) bench examples/filtered_energy.lats filtered_step --count 2000000 --iters 20; \
	./$(TARGET) diff-test examples/fused_pipeline.lats fused_physics; \
	./$(TARGET) diff-test examples/fused_pipeline.lats cull_fast; \
	./$(TARGET) diff-test examples/gpu_int_fields.lats mix_int; \
	./$(TARGET) build examples/filtered_energy.lats avx2_soa -o "$$dir/lat_filtered.o"; \
	$(CC) -O2 examples/c_host_demo.c "$$dir/lat_filtered.o" -o "$$dir/c_host_demo" -lm; \
	"$$dir/c_host_demo"; \
	for t in $(CPU_EXAMPLES); do \
	    echo "==> examples/$$t.lats"; \
	    ./$(TARGET) compile "examples/$$t.lats" -o "$$dir/$$t"; "$$dir/$$t"; \
	done; \
	for t in $(GPU_EXAMPLES); do ./$(TARGET) compile "examples/$$t.lats" -o "$$dir/$$t" >/dev/null; done; \
	./$(TARGET) compile examples/stdlib_test.lats -o "$$dir/stdlib_test" --safe-default; \
	"$$dir/stdlib_test"; \
	./$(TARGET) compile examples/direct_elf_hello.lats -o "$$dir/direct_hello" --direct-elf; \
	"$$dir/direct_hello"; \
	./$(TARGET) compile examples/strata_core_slice.lats -o "$$dir/strata_core.o" --freestanding; \
	test -z "$$(nm -u "$$dir/strata_core.o")"; \
	./$(TARGET) compile examples/ring0_phase3_test.lats -o "$$dir/ring0_phase3.o" --mcmodel=kernel --no-red-zone --no-sse --return-thunk --safe-default; \
	./$(TARGET) compile examples/ring0_kernel_test.lats -o "$$dir/ring0_kernel.o" --mcmodel=kernel --no-red-zone --no-sse --return-thunk --safe-default; \
	if ./$(TARGET) compile examples/game_abi_test.lats -o "$$dir/game_abi.o" >"$$dir/game_abi.log" 2>&1; then \
	    $(CC) -no-pie "$$dir/game_abi.o" examples/game_abi_c_lib.c -o "$$dir/game_abi_test" -lm; \
	    "$$dir/game_abi_test"; \
	    echo "XPASS examples/game_abi_test.lats: the known bug is fixed, drop its KNOWN BUG step"; exit 1; \
	elif grep -q "wrong argument count in function call (near 'assert')" "$$dir/game_abi.log"; then \
	    echo "XFAIL examples/game_abi_test.lats (KNOWN BUG: assert vs a typed printf extern)"; \
	else cat "$$dir/game_abi.log"; exit 1; fi; \
	./$(TARGET) compile examples/strata_core_slice.lats -o "$$dir/strata_win64.obj" --target=win64 --freestanding; \
	objdump -h "$$dir/strata_win64.obj" >/dev/null; \
	./$(TARGET) compile examples/strata_core_slice.lats -o "$$dir/strata_macos.o" --target=macos --freestanding; \
	llvm-objdump -h "$$dir/strata_macos.o" | grep -q 'mach-o 64-bit x86-64'; \
	llvm-objdump -d "$$dir/strata_macos.o" >/dev/null; \
	./$(TARGET) build examples/arm64_neon.lats arm64_neon_axpy -o "$$dir/neon.o"; \
	llvm-objdump -d "$$dir/neon.o" | grep -q 'fmla'; \
	./$(TARGET) build examples/arm64_neon.lats macos_arm64_axpy -o "$$dir/neon_macos.o"; \
	llvm-objdump -h "$$dir/neon_macos.o" | grep -q 'mach-o arm64'; \
	for t in examples/r7_*_test.lats examples/r7_*_test.sh; do \
	    [ -e "$$t" ] || continue; \
	    cmd=$$(head -n 3 "$$t" | sed -n 's%^[[:space:]]*\(#\|;\+\)[[:space:]]*cmd:[[:space:]]*%%p' | head -n 1); \
	    R7_TMP="$$dir/r7_$$(basename "$$t")"; mkdir -p "$$R7_TMP"; \
	    echo "==> $$t"; \
	    if [ -n "$$cmd" ]; then LATTICE=./$(TARGET) R7_TMP="$$R7_TMP" sh -c "$$cmd"; \
	    elif [ "$${t##*.}" = sh ]; then sh "$$t" ./$(TARGET); \
	    else ./$(TARGET) compile "$$t" -o "$$R7_TMP/test_exe"; "$$R7_TMP/test_exe"; fi; \
	done; \
	sh regress/run.sh ./$(TARGET); \
	sh regress/arm64.sh ./$(TARGET); \
	echo "make test: PASS"

# GPU examples (need a CUDA GPU; gemm_sm120_test.sh an RTX 50xx / sm_120; run by bench/gate.sh).
# The epilogue-fusion test checks generated kernels against the hand-written ones and a
# double-precision host reference (examples/gpu_epilogue_ref.c).
# KNOWN BUG: examples/r7_gpu_suite.sh's C driver hits CUDA error 716 (misaligned address) in
# its first gpu_gemm_fp8_ex call (first bad commit 3150309; tests/gpu/builtin_ops_vs_cpu is the
# same), so that step is an XFAIL until it is fixed.
test-gpu: $(TARGET)
	set -e; dir=$$(mktemp -d); trap 'rm -rf "$$dir"' EXIT; \
	for t in $(GPU_EXAMPLES); do \
	    echo "==> examples/$$t.lats"; \
	    ./$(TARGET) compile "examples/$$t.lats" -o "$$dir/$$t"; timeout 120 "$$dir/$$t"; \
	done; \
	if timeout 600 bash examples/r7_gpu_suite.sh >"$$dir/r7_gpu.log" 2>&1; then \
	    cat "$$dir/r7_gpu.log"; echo "XPASS examples/r7_gpu_suite.sh: the known bug is fixed, drop its KNOWN BUG step"; exit 1; \
	elif grep -q "cuCtxSynchronize failed (716)" "$$dir/r7_gpu.log"; then \
	    echo "XFAIL examples/r7_gpu_suite.sh (KNOWN BUG: CUDA error 716 in gpu_gemm_fp8_ex)"; \
	else cat "$$dir/r7_gpu.log"; exit 1; fi; \
	$(CC) -O2 -c examples/gpu_epilogue_ref.c -o "$$dir/epi_ref.o"; \
	./$(TARGET) compile examples/gpu_epilogue_fusion_test.lats -o "$$dir/epi_fusion" --ldflags "$$dir/epi_ref.o -lm"; \
	timeout 300 "$$dir/epi_fusion"; \
	bash examples/gemm_sm120_test.sh; \
	sh regress/run.sh --gpu ./$(TARGET); \
	echo "make test-gpu: PASS"

# Fused epilogue / row kernels vs the kernel sequences they replace (needs a CUDA GPU)
bench-epilogue: $(TARGET)
	set -e; dir=$$(mktemp -d); trap 'rm -rf "$$dir"' EXIT; \
	$(CC) $(CFLAGS) -o "$$dir/epi_bench" bench/epilogue_fusion_bench.c $(filter-out src/main.o,$(OBJS)) $(LDFLAGS) -ldl; \
	"$$dir/epi_bench"

perf-bench: $(TARGET)
	python3 bench/perf_loop.py --runs 3

perf-gate:
	bash bench/gate.sh

perf-lock:
	bash bench/gate.sh --lock
