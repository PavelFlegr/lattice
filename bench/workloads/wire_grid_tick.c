#include <stdint.h>
#include <stdio.h>

typedef struct { int64_t cur[4096]; int64_t nxt[4096]; } Grid;

__attribute__((noinline))
static int64_t step_grid(Grid *g) {
    for (int y = 1; y < 63; y++) {
        int row = y * 64;
        for (int x = 1; x < 63; x++) {
            int idx_c = row + x;
            int64_t s = (g->cur[idx_c - 1] + g->cur[idx_c + 1]) +
                        (g->cur[idx_c - 64] + g->cur[idx_c + 64]);
            int64_t v = (s + g->cur[idx_c]) >> 2;
            if (v > 1000) v -= 500;
            g->nxt[idx_c] = v;
        }
    }
    uint64_t h = 2166136261ULL;
    for (int i = 0; i < 4096; i++) {
        int64_t v = g->nxt[i];
        g->cur[i] = v;
        h = (h ^ (uint64_t)(v & 255)) * 16777619ULL;
    }
    return (int64_t)(h & 255);
}

int main(void) {
    /* Aligned like the Lattice stack struct (32 bytes there; 64 here, also split-free). */
    static Grid g __attribute__((aligned(64)));
    for (int i = 0; i < 4096; i++) {
        g.cur[i] = (i * 37) & 1023;
        g.nxt[i] = g.cur[i];
    }
    int64_t acc = 0;
    for (int t = 0; t < 40000; t++) acc ^= step_grid(&g);
    uint64_t h = 0xcbf29ce484222325ULL;
    for (int i = 0; i < 4096; i++) h = (h ^ (uint64_t)g.cur[i]) * 0x100000001b3ULL;
    printf("wire_grid_tick acc=%lld grid_fnv=%016llx\n", (long long)(acc & 255), (unsigned long long)h);
    return 0;
}
