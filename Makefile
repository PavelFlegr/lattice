CC = gcc
CFLAGS = -std=c11 -O2 -Wall -Wextra -Werror -g
LDFLAGS = -lm -lpthread

SRCS = src/main.c src/parser.c src/sema.c src/codegen_x64.c src/codegen_arm64.c src/gpu_emit.c src/elf_emit.c src/coff_emit.c src/macho_emit.c src/runtime.c src/sys_compiler.c src/unified_compiler.c src/lats_frontend.c src/ssa_opt.c src/cbindgen.c src/p0_opt.c src/p0_x64.c src/p0_ptx.c src/file_io.c
OBJS = $(SRCS:.c=.o)
TARGET = lattice

.PHONY: all clean test test-gpu bootstrap bootstrap-lats perf-bench perf-gate perf-lock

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

bootstrap: $(TARGET)
	set -e; dir=$$(mktemp -d); trap 'rm -rf "$$dir"' EXIT; \
	./$(TARGET) build-sys bootstrap/compiler.lat -o "$$dir/stage1.o"; \
	$(CC) -no-pie "$$dir/stage1.o" -o "$$dir/lattice-stage1"; \
	"$$dir/lattice-stage1" bootstrap/compiler.lat -o "$$dir/stage2.o"; \
	$(CC) -no-pie "$$dir/stage2.o" -o "$$dir/lattice-stage2"; \
	"$$dir/lattice-stage2" bootstrap/compiler.lat -o "$$dir/stage3.o"; \
	cmp "$$dir/stage1.o" "$$dir/stage2.o"; \
	cmp "$$dir/stage2.o" "$$dir/stage3.o"; \
	cd "$$dir" && sha256sum stage1.o stage2.o stage3.o

$(TARGET): $(OBJS)
	$(CC) $(CFLAGS) -o $@ $(OBJS) $(LDFLAGS)

src/%.o: src/%.c src/lattice.h src/lattice_sys.h src/ssa_opt.h src/p0_ir.h src/file_io.h
	$(CC) $(CFLAGS) -c -o $@ $<

clean:
	rm -f $(OBJS) $(TARGET)

# make test: CPU-only regression suite. Outputs go to a private mktemp -d directory that the
# trap removes (fixed /tmp names collide between concurrent runs). GPU examples are in
# `make test-gpu` (the GPU is shared with other jobs, so plain `make test` does not touch it
# beyond the small unified_all PTX check).
#
# r7 test convention: every examples/r7_*_test.lat / .lats / .sh is picked up automatically.
#   - If one of its first 3 lines is a header comment `# cmd: <command>` (also `; cmd:` or
#     `// cmd:`), that command is run with sh from the repository root. $LATTICE is the
#     compiler (./lattice) and $R7_TMP a private scratch directory for its outputs.
#   - Otherwise a .lat/.lats file is compiled with `./lattice compile` and run; it passes when
#     it exits 0. A .sh file without a cmd header is run as `sh <file> ./lattice`.
test: $(TARGET)
	set -e; dir=$$(mktemp -d); trap 'rm -rf "$$dir"' EXIT; \
	./$(TARGET) check examples/particles.lat; \
	./$(TARGET) diff-test examples/particles.lat integrate_step; \
	./$(TARGET) bench examples/particles.lat integrate_step --count 2000000 --iters 20; \
	./$(TARGET) check examples/black_scholes.lat; \
	./$(TARGET) diff-test examples/black_scholes.lat compute_payoff; \
	./$(TARGET) bench examples/black_scholes.lat compute_payoff --count 2000000 --iters 20; \
	./$(TARGET) check examples/filtered_energy.lat; \
	./$(TARGET) diff-test examples/filtered_energy.lat filtered_step; \
	./$(TARGET) bench examples/filtered_energy.lat filtered_step --count 2000000 --iters 20; \
	./$(TARGET) diff-test examples/fused_pipeline.lat fused_physics; \
	./$(TARGET) diff-test examples/fused_pipeline.lat cull_fast; \
	./$(TARGET) diff-test examples/gpu_int_fields.lat mix_int; \
	./$(TARGET) build examples/filtered_energy.lat avx2_soa -o "$$dir/lat_filtered.o"; \
	$(CC) -O2 examples/c_host_demo.c "$$dir/lat_filtered.o" -o "$$dir/c_host_demo" -lm; \
	"$$dir/c_host_demo"; \
	for t in unified_app.lat strata_core_test.lat p0_opt_bugs_test.lat game_fixes_test.lat \
	         media_batch2_test.lat video_u8_test.lat; do \
	    ./$(TARGET) compile "examples/$$t" -o "$$dir/run_test"; "$$dir/run_test"; \
	done; \
	./$(TARGET) compile examples/unified_all.lats -o "$$dir/unified_all"; \
	./$(TARGET) compile examples/stdlib_test.lat -o "$$dir/stdlib_test" --safe-default; \
	"$$dir/stdlib_test"; \
	./$(TARGET) compile examples/direct_elf_hello.lat -o "$$dir/direct_hello" --direct-elf; \
	"$$dir/direct_hello"; \
	./$(TARGET) compile examples/strata_core_slice.lat -o "$$dir/strata_core.o" --freestanding; \
	test -z "$$(nm -u "$$dir/strata_core.o")"; \
	./$(TARGET) compile examples/ring0_phase3_test.lat -o "$$dir/ring0_phase3.o" --mcmodel=kernel --no-red-zone --no-sse --return-thunk --safe-default; \
	./$(TARGET) compile examples/ring0_kernel_test.lat -o "$$dir/ring0_kernel.o" --mcmodel=kernel --no-red-zone --no-sse --return-thunk --safe-default; \
	./$(TARGET) compile examples/game_abi_test.lat -o "$$dir/game_abi.o"; \
	$(CC) -no-pie "$$dir/game_abi.o" examples/game_abi_c_lib.c -o "$$dir/game_abi_test" -lm; \
	"$$dir/game_abi_test"; \
	./$(TARGET) compile examples/strata_core_slice.lat -o "$$dir/strata_win64.obj" --target=win64 --freestanding; \
	objdump -h "$$dir/strata_win64.obj" >/dev/null; \
	./$(TARGET) compile examples/strata_core_slice.lat -o "$$dir/strata_macos.o" --target=macos --freestanding; \
	llvm-objdump -h "$$dir/strata_macos.o" | grep -q 'mach-o 64-bit x86-64'; \
	llvm-objdump -d "$$dir/strata_macos.o" >/dev/null; \
	./$(TARGET) build examples/arm64_neon.lat arm64_neon_axpy -o "$$dir/neon.o"; \
	llvm-objdump -d "$$dir/neon.o" | grep -q 'fmla'; \
	./$(TARGET) build examples/arm64_neon.lat macos_arm64_axpy -o "$$dir/neon_macos.o"; \
	llvm-objdump -h "$$dir/neon_macos.o" | grep -q 'mach-o arm64'; \
	for t in examples/r7_*_test.lat examples/r7_*_test.lats examples/r7_*_test.sh; do \
	    [ -e "$$t" ] || continue; \
	    cmd=$$(head -n 3 "$$t" | sed -n 's%^[[:space:]]*\(#\|;\+\|//\)[[:space:]]*cmd:[[:space:]]*%%p' | head -n 1); \
	    R7_TMP="$$dir/r7_$$(basename "$$t")"; mkdir -p "$$R7_TMP"; \
	    echo "==> $$t"; \
	    if [ -n "$$cmd" ]; then LATTICE=./$(TARGET) R7_TMP="$$R7_TMP" sh -c "$$cmd"; \
	    elif [ "$${t##*.}" = sh ]; then sh "$$t" ./$(TARGET); \
	    else ./$(TARGET) compile "$$t" -o "$$R7_TMP/test_exe"; "$$R7_TMP/test_exe"; fi; \
	done; \
	echo "make test: PASS"

# GPU examples (need a CUDA GPU; run by bench/gate.sh). Small and bounded by timeouts.
test-gpu: $(TARGET)
	set -e; dir=$$(mktemp -d); trap 'rm -rf "$$dir"' EXIT; \
	for t in llm_gpu_ptx.lats gpu_primitives_test.lats codec_gpu_test.lat media_followup_test.lat \
	         gpu_opt_bench.lat pool_and_pinned_bench.lat unified_all.lats; do \
	    ./$(TARGET) compile "examples/$$t" -o "$$dir/gpu_test"; timeout 120 "$$dir/gpu_test"; \
	done; \
	timeout 600 bash examples/r7_gpu_suite.sh; \
	echo "make test-gpu: PASS"

perf-bench: $(TARGET)
	python3 bench/perf_loop.py --runs 3

perf-gate:
	bash bench/gate.sh

perf-lock:
	bash bench/gate.sh --lock
