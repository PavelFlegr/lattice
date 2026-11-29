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

static inline float fminf_fast(float a, float b) { return a < b ? a : b; }
static inline float fmaxf_fast(float a, float b) { return a > b ? a : b; }

static void build_scene(float *spheres, float *bvh) {
    for (int c = 0; c < 8; c++) {
        float base_x = (float)((c & 3) - 2) * 2.2f;
        float base_y = (float)((c >> 2) - 1) * 2.2f;
        float minx = 1000.0f, miny = 1000.0f, minz = 1000.0f;
        float maxx = -1000.0f, maxy = -1000.0f, maxz = -1000.0f;
        for (int s = 0; s < 8; s++) {
            int si = c * 8 + s;
            float cx = base_x + (float)((s & 3) - 1) * 0.45f;
            float cy = base_y + (float)(s >> 2) * 0.45f;
            float cz = 5.0f + (float)((c + s) & 3) * 0.4f;
            float r = 0.22f;
            spheres[si * 4 + 0] = cx; spheres[si * 4 + 1] = cy;
            spheres[si * 4 + 2] = cz; spheres[si * 4 + 3] = r * r;
            minx = fminf_fast(minx, cx - r); miny = fminf_fast(miny, cy - r); minz = fminf_fast(minz, cz - r);
            maxx = fmaxf_fast(maxx, cx + r); maxy = fmaxf_fast(maxy, cy + r); maxz = fmaxf_fast(maxz, cz + r);
        }
        bvh[c * 6 + 0] = minx; bvh[c * 6 + 1] = miny; bvh[c * 6 + 2] = minz;
        bvh[c * 6 + 3] = maxx; bvh[c * 6 + 4] = maxy; bvh[c * 6 + 5] = maxz;
    }
}

static void trace_cpu(const float *spheres, const float *bvh, uint8_t *out, int w, int h) {
    float inv_w = 1.0f / (float)w, inv_h = 1.0f / (float)h;
    float lx = 0.57735027f, ly = 0.57735027f, lz = -0.57735027f;
    for (int y = 0; y < h; y++) {
        float py = 1.0f - (float)y * inv_h * 2.0f;
        for (int x = 0; x < w; x++) {
            float px = (float)x * inv_w * 2.0f - 1.0f;
            float inv_len = 1.0f / sqrtf(px * px + py * py + 1.0f);
            float dx = px * inv_len, dy = py * inv_len, dz = inv_len;
            float idx_x = 1.0f / (dx + 0.0000001f);
            float idx_y = 1.0f / (dy + 0.0000001f);
            float idx_z = 1.0f / dz;
            float best_t = 1000.0f;
            int hit_s = -1;
            for (int c = 0; c < 8; c++) {
                const float *bp = bvh + c * 6;
                float tx1 = bp[0] * idx_x, tx2 = bp[3] * idx_x;
                float tmin = fminf_fast(tx1, tx2), tmax = fmaxf_fast(tx1, tx2);
                float ty1 = bp[1] * idx_y, ty2 = bp[4] * idx_y;
                tmin = fmaxf_fast(tmin, fminf_fast(ty1, ty2));
                tmax = fminf_fast(tmax, fmaxf_fast(ty1, ty2));
                float tz1 = bp[2] * idx_z, tz2 = bp[5] * idx_z;
                tmin = fmaxf_fast(tmin, fminf_fast(tz1, tz2));
                tmax = fminf_fast(tmax, fmaxf_fast(tz1, tz2));
                if (tmax > 0.0f && tmin < tmax && tmin < best_t) {
                    for (int s = 0; s < 8; s++) {
                        int si = c * 8 + s;
                        const float *sp = spheres + si * 4;
                        float cx = sp[0], cy = sp[1], cz = sp[2], r2 = sp[3];
                        float b = cx * dx + cy * dy + cz * dz;
                        float cc = cx * cx + cy * cy + cz * cz - r2;
                        float disc = b * b - cc;
                        if (disc > 0.0f) {
                            float t = b - sqrtf(disc);
                            if (t > 0.001f && t < best_t) { best_t = t; hit_s = si; }
                        }
                    }
                }
            }
            int lum = 0;
            if (hit_s >= 0) {
                const float *sp = spheres + hit_s * 4;
                float hx = dx * best_t - sp[0], hy = dy * best_t - sp[1], hz = dz * best_t - sp[2];
                float ninv = 1.0f / sqrtf(hx * hx + hy * hy + hz * hz);
                float ndl = (hx * lx + hy * ly + hz * lz) * ninv;
                if (ndl < 0.0f) ndl = 0.0f;
                lum = (int)((0.15f + ndl * 0.85f) * 255.0f);
            }
            out[y * w + x] = (uint8_t)lum;
        }
    }
}

int main(void) {
    int w = 512, h = 512, npix = w * h;
    float *spheres = calloc(64 * 4, sizeof(float));
    float *bvh = calloc(8 * 6, sizeof(float));
    uint8_t *out = calloc((size_t)npix, 1);
    build_scene(spheres, bvh);

    trace_cpu(spheres, bvh, out, w, h);
    int iters = 10;
    int64_t t0 = now_ns();
    for (int it = 0; it < iters; it++) trace_cpu(spheres, bvh, out, w, h);
    int64_t t1 = now_ns();

    int64_t chk = 0;
    for (int i = 0; i < npix; i++) chk += out[i];
    dump_output("VICTIM_DUMP", out, (size_t)npix);
    printf("RESULT name=07_bvh_pathtracer us=%lld checksum=%lld\n",
           (long long)((t1 - t0) / 1000), (long long)chk);
    free(spheres); free(bvh); free(out);
    return 0;
}
