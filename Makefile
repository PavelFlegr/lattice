CC = gcc
CFLAGS = -std=c11 -O2 -Wall -Wextra -Werror -g
LDFLAGS = -lm -lpthread

SRCS = src/main.c src/parser.c src/sema.c src/codegen_x64.c src/codegen_arm64.c src/gpu_emit.c src/elf_emit.c src/coff_emit.c src/runtime.c src/sys_compiler.c src/unified_compiler.c src/lats_frontend.c src/graph_db.c src/synth_x64.c src/ssa_opt.c src/cbindgen.c
OBJS = $(SRCS:.c=.o)
TARGET = lattice

.PHONY: all clean test bootstrap bootstrap-lats

all: $(TARGET)

bootstrap-lats: $(TARGET)
	./$(TARGET) compile bootstrap/compiler.lats -o /tmp/lats-stage1
	/tmp/lats-stage1 bootstrap/compiler.lats -o /tmp/lats_s2.o
	$(CC) -no-pie /tmp/lats_s2.o -o /tmp/lats-stage2
	/tmp/lats-stage2 bootstrap/compiler.lats -o /tmp/lats_s3.o
	cmp /tmp/lats_s2.o /tmp/lats_s3.o
	sha256sum /tmp/lats_s2.o /tmp/lats_s3.o
	rm -f /tmp/lats-stage1 /tmp/lats-stage2 /tmp/lats_s2.o /tmp/lats_s3.o

bootstrap: $(TARGET)
	./$(TARGET) build-sys bootstrap/compiler.lat -o /tmp/stage1.o
	$(CC) -no-pie /tmp/stage1.o -o /tmp/lattice-stage1
	/tmp/lattice-stage1 bootstrap/compiler.lat -o /tmp/stage2.o
	$(CC) -no-pie /tmp/stage2.o -o /tmp/lattice-stage2
	/tmp/lattice-stage2 bootstrap/compiler.lat -o /tmp/stage3.o
	cmp /tmp/stage1.o /tmp/stage2.o
	cmp /tmp/stage2.o /tmp/stage3.o
	sha256sum /tmp/stage1.o /tmp/stage2.o /tmp/stage3.o
	rm -f /tmp/stage1.o /tmp/stage2.o /tmp/stage3.o /tmp/lattice-stage1 /tmp/lattice-stage2

$(TARGET): $(OBJS)
	$(CC) $(CFLAGS) -o $@ $(OBJS) $(LDFLAGS)

src/%.o: src/%.c src/lattice.h src/lattice_sys.h src/lattice_graph.h src/ssa_opt.h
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
	./$(TARGET) graph pack examples/pages_index.lats -o /tmp/pages.latb
	./$(TARGET) graph check /tmp/pages.latb
	./$(TARGET) graph query /tmp/pages.latb
	./$(TARGET) graph diff-test /tmp/pages.latb PagesById
	./$(TARGET) graph bench /tmp/pages.latb PagesById --items 4096 --ops 200000
	rm -f /tmp/pages.latb
	./$(TARGET) compile examples/game_abi_test.lat -o /tmp/game_abi.o
	$(CC) -no-pie /tmp/game_abi.o examples/game_abi_c_lib.c -o /tmp/game_abi_test -lm
	/tmp/game_abi_test
	./$(TARGET) compile examples/posts_app.lat -o /tmp/posts_app --direct-elf
	/tmp/posts_app
	./$(TARGET) compile examples/strata_full_app.lat -o /tmp/strata_full_app --direct-elf
	/tmp/strata_full_app
	./$(TARGET) compile examples/strata_core_slice.lat -o /tmp/strata_win64.obj --target=win64 --freestanding
	objdump -h /tmp/strata_win64.obj >/dev/null
	rm -f /tmp/lat_filtered.o /tmp/c_host_demo /tmp/unified_app /tmp/strata_core.o /tmp/strata_core_test /tmp/game_abi.o /tmp/game_abi_test /tmp/posts_app /tmp/strata_full_app /tmp/strata_win64.obj
