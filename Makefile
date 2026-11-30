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

# make test: Native .lats pure algebraic, hardware, coalgebra, fold/ADT, and GPU compile suite.
test: $(TARGET)
	set -e; dir=$$(mktemp -d); trap 'rm -rf "$$dir"' EXIT; \
	for t in pure_lattice_demo all_hardware_test pure_nn_train pure_pde_heat \
	         pure_graph_geometry pure_hw_crypto_telemetry pure_coalgebra_test \
	         pure_gpu_typed_mem_test pure_fold_adt_machine_test \
	         pure_adt_generics_slices_test; do \
	    echo "==> examples/$$t.lats"; \
	    ./$(TARGET) compile "examples/$$t.lats" -o "$$dir/$$t"; \
	    "$$dir/$$t"; \
	done; \
	sh regress/run.sh ./$(TARGET); \
	sh regress/arm64.sh ./$(TARGET); \
	echo "make test: PASS"

# GPU examples (need a CUDA GPU; gemm_sm120_test.sh an RTX 50xx / sm_120). The epilogue-fusion test
# checks generated kernels against the hand-written ones and a double-precision host reference
# (examples/gpu_epilogue_ref.c).
test-gpu: $(TARGET)
	set -e; dir=$$(mktemp -d); trap 'rm -rf "$$dir"' EXIT; \
	./$(TARGET) compile examples/pure_gpu_typed_mem_test.lats -o "$$dir/gpu_test"; \
	timeout 120 "$$dir/gpu_test"; \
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
