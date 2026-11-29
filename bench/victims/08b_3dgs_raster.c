#define _GNU_SOURCE
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

/* Writes the output buffer to the file named by environment variable env_name, if it is set.
 * run_victims.py uses this to compare the full output with the Lattice build. */
static void dump_output(const char *env_name, const void *buf, size_t bytes) {
    const char *path = getenv(env_name);
    if (!path) return;
    FILE *f = fopen(path, "wb");
    if (!f || fwrite(buf, 1, bytes, f) != bytes) { perror(path); exit(1); }
    fclose(f);
}

static int64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000000000LL + (int64_t)ts.tv_nsec;
}

static void gen_gaussians(float *buf, int n) {
    for (int i = 0; i < n; i++) {
        float *p = buf + i * 8;
        float sx = 4.0f + (float)(i % 12);
        float sy = 4.0f + (float)((i * 3) % 12);
        p[0] = (float)(((i + 13) * 137) % 512);
        p[1] = (float)(((i + 29) * 251) % 512);
        p[2] = 0.5f / (sx * sx);
        p[3] = 0.5f / (sy * sy);
        p[4] = (float)(1 + (i % 7)) * 0.14f;
        p[5] = (float)(1 + ((i * 3) % 7)) * 0.14f;
        p[6] = (float)(1 + ((i * 5) % 7)) * 0.14f;
        p[7] = 0.35f;
    }
}

static void raster_cpu(uint32_t *fb, const float *g, int ngauss, int w, int h) {
    for (int py = 0; py < h; py++) {
        float fy = (float)py;
        for (int px = 0; px < w; px++) {
            float fx = (float)px;
            float T = 1.0f, cr = 0.0f, cg = 0.0f, cb = 0.0f;
            for (int k = 0; k < ngauss; k++) {
                const float *gp = g + k * 8;
                float dx = fx - gp[0], dy = fy - gp[1];
                /* Same operation order as the GPU kernel: fma, and exp(-d2) as exp2(d2 * -log2 e). */
                float d2 = fmaf(dy * dy, gp[3], (dx * dx) * gp[2]);
                if (d2 < 9.0f) {
                    float alpha = gp[7] * exp2f(d2 * -1.44269504f);
                    if (alpha > 0.004f) {
                        if (alpha > 0.99f) alpha = 0.99f;
                        float wt = alpha * T;
                        cr = fmaf(wt, gp[4], cr); cg = fmaf(wt, gp[5], cg); cb = fmaf(wt, gp[6], cb);
                        T *= (1.0f - alpha);
                        if (T < 0.004f) break;
                    }
                }
            }
            int ir = (int)((cr < 1.0f ? cr : 1.0f) * 255.0f);
            int ig = (int)((cg < 1.0f ? cg : 1.0f) * 255.0f);
            int ib = (int)((cb < 1.0f ? cb : 1.0f) * 255.0f);
            fb[py * w + px] = (uint32_t)ir | ((uint32_t)ig << 8) | ((uint32_t)ib << 16);
        }
    }
}

int main(void) {
    int w = 512, h = 512, npix = w * h, ngauss = 2048;
    float *g = calloc((size_t)ngauss * 8, 4);
    uint32_t *fb = calloc((size_t)npix, 4);
    gen_gaussians(g, ngauss);

    /* The CPU takes ~450 ms per frame, so time 2 frames. Like the Lattice GPU build (50
     * frames), report the total time and the frame count: the harness divides. */
    int frames = 2;
    int64_t t0 = now_ns();
    for (int f = 0; f < frames; f++) raster_cpu(fb, g, ngauss, w, h);
    int64_t t1 = now_ns();
    int64_t elapsed_us = (t1 - t0) / 1000;

    int64_t chk = 0;
    for (int i = 0; i < npix; i++) {
        uint32_t px = fb[i];
        chk += (px & 255u) + ((px >> 8) & 255u) + ((px >> 16) & 255u);
    }
    dump_output("VICTIM_DUMP", fb, (size_t)npix * 4);
    printf("RESULT name=08b_3dgs_raster us=%lld checksum=%lld frames=%d\n",
           (long long)elapsed_us, (long long)chk, frames);
    free(g); free(fb);
    return 0;
}
