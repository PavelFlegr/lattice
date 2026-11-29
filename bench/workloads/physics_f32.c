#include <stdint.h>
#include <stdio.h>
#include <string.h>

typedef struct { float px[4096], py[4096], vx[4096], vy[4096]; } Particles;

__attribute__((noinline))
static void tick(Particles *p, int n, float dt, float damp, float grav) {
    for (int i = 0; i < n; i++) {
        float px = p->px[i], py = p->py[i], vx = p->vx[i], vy = p->vy[i];
        vy = vy + grav * dt;
        vx = vx * damp;
        vy = vy * damp;
        px = px + vx * dt;
        py = py + vy * dt;
        p->px[i] = px; p->py[i] = py; p->vx[i] = vx; p->vy[i] = vy;
    }
}

int main(void) {
    /* 64-byte aligned so no 32-byte vector access splits a cache line. The Lattice side keeps
     * the struct in its 32-byte aligned stack frame, which gives the same guarantee. */
    static Particles p __attribute__((aligned(64)));
    for (int i = 0; i < 4096; i++) {
        p.px[i] = (float)i; p.py[i] = (float)(i + 1); p.vx[i] = 1.0f; p.vy[i] = 2.0f;
    }
    float dt = 1.0f / 60.0f, damp = 99.0f / 100.0f, grav = -10.0f;
    for (int t = 0; t < 200000; t++) tick(&p, 4096, dt, damp, grav);
    uint64_t h = 0xcbf29ce484222325ULL;
    for (int i = 0; i < 4096; i++) {
        const float vals[4] = { p.px[i], p.py[i], p.vx[i], p.vy[i] };
        for (int k = 0; k < 4; k++) {
            uint32_t bits;
            memcpy(&bits, &vals[k], 4);
            h = (h ^ bits) * 0x100000001b3ULL;
        }
    }
    uint32_t py0;
    memcpy(&py0, &p.py[0], 4);
    printf("physics_f32 fnv=%016llx py0_bits=%08x\n", (unsigned long long)h, py0);
    return 0;
}
