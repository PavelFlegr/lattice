CC = gcc
CFLAGS = -std=c11 -O2 -Wall -Wextra -Werror -g
LDFLAGS = -lm -lpthread

SRCS = src/main.c src/parser.c src/sema.c src/codegen_x64.c src/codegen_arm64.c src/gpu_emit.c src/elf_emit.c src/coff_emit.c src/macho_emit.c src/runtime.c src/sys_compiler.c src/unified_compiler.c src/lats_frontend.c src/ssa_opt.c src/cbindgen.c src/p0_opt.c src/p0_x64.c src/p0_ptx.c src/file_io.c
OBJS = $(SRCS:.c=.o)
TARGET = lattice

.PHONY: all clean test bootstrap bootstrap-lats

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
	rm -f $(OBJS) $(TARGET) /tmp/lat_filtered.o /tmp/c_host_demo

test: $(TARGET)
	./$(TARGET) check examples/particles.lat
	./$(TARGET) diff-test examples/particles.lat integrate_step
	./$(TARGET) bench examples/particles.lat integrate_step --count 2000000 --iters 20
	./$(TARGET) check examples/black_scholes.lat
	./$(TARGET) diff-test examples/black_scholes.lat compute_payoff
	./$(TARGET) bench examples/black_scholes.lat compute_payoff --count 2000000 --iters 20
	./$(TARGET) check examples/filtered_energy.lat
	./$(TARGET) diff-test examples/filtered_energy.lat filtered_step
	./$(TARGET) bench examples/filtered_energy.lat filtered_step --count 2000000 --iters 20
	./$(TARGET) build examples/filtered_energy.lat avx2_soa -o /tmp/lat_filtered.o
	$(CC) -O2 examples/c_host_demo.c /tmp/lat_filtered.o -o /tmp/c_host_demo -lm
	/tmp/c_host_demo
	./$(TARGET) compile examples/unified_app.lat -o /tmp/unified_app
	/tmp/unified_app
	./$(TARGET) compile examples/strata_core_slice.lat -o /tmp/strata_core.o --freestanding
	test -z "$$(nm -u /tmp/strata_core.o)"
	./$(TARGET) compile examples/strata_core_test.lat -o /tmp/strata_core_test
	/tmp/strata_core_test
	./$(TARGET) compile examples/unified_all.lats -o /tmp/unified_all
	/tmp/unified_all
	./$(TARGET) compile examples/stdlib_test.lat -o /tmp/stdlib_test --safe-default
	/tmp/stdlib_test
	./$(TARGET) compile examples/ring0_phase3_test.lat -o /tmp/ring0_phase3.o --mcmodel=kernel --no-red-zone --no-sse --return-thunk --safe-default
	./$(TARGET) compile examples/game_abi_test.lat -o /tmp/game_abi.o
	$(CC) -no-pie /tmp/game_abi.o examples/game_abi_c_lib.c -o /tmp/game_abi_test -lm
	/tmp/game_abi_test
	./$(TARGET) compile examples/strata_core_slice.lat -o /tmp/strata_win64.obj --target=win64 --freestanding
	objdump -h /tmp/strata_win64.obj >/dev/null
	rm -f /tmp/lat_filtered.o /tmp/c_host_demo /tmp/unified_app /tmp/strata_core.o /tmp/strata_core_test /tmp/unified_all /tmp/stdlib_test /tmp/ring0_phase3.o /tmp/game_abi.o /tmp/game_abi_test /tmp/strata_win64.obj

perf-bench: $(TARGET)
	python3 bench/perf_loop.py --runs 3

perf-gate:
	bash bench/gate.sh

perf-lock:
	bash bench/gate.sh --lock
