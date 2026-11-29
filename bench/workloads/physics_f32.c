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
    static Particles p;
    for (int i = 0; i < 4096; i++) {
        p.px[i] = (float)i; p.py[i] = (float)(i + 1); p.vx[i] = 1.0f; p.vy[i] = 2.0f;
    }
    float dt = 1.0f / 60.0f, damp = 99.0f / 100.0f, grav = -10.0f;
    for (int t = 0; t < 20000; t++) tick(&p, 4096, dt, damp, grav);
    return ((int)p.py[0]) & 255;
}
