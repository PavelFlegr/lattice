#define _GNU_SOURCE
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000000000LL + (int64_t)ts.tv_nsec;
}

static inline int qoi_hash(int r, int g, int b, int a) {
    return (r * 3 + g * 5 + b * 7 + a * 11) & 63;
}

static int64_t qoi_encode(const uint32_t *pixels, int64_t npix, uint8_t *out, uint32_t *index) {
    memset(index, 0, 64 * 4);
    int64_t p = 0;
    int pr = 0, pg = 0, pb = 0, pa = 255;
    int run = 0;
    int64_t last = npix - 1;
    for (int64_t i = 0; i < npix; i++) {
        uint32_t px = pixels[i];
        int r = (int)(px & 255u);
        int g = (int)((px >> 8) & 255u);
        int b = (int)((px >> 16) & 255u);
        int a = (int)((px >> 24) & 255u);
        if (r == pr && g == pg && b == pb && a == pa) {
            run++;
            if (run == 62 || i == last) {
                out[p++] = (uint8_t)(0xC0 | (run - 1));
                run = 0;
            }
        } else {
            if (run > 0) {
                out[p++] = (uint8_t)(0xC0 | (run - 1));
                run = 0;
            }
            int h = qoi_hash(r, g, b, a);
            if (index[h] == px) {
                out[p++] = (uint8_t)h;
            } else {
                index[h] = px;
                if (a == pa) {
                    int8_t vr = (int8_t)(r - pr);
                    int8_t vg = (int8_t)(g - pg);
                    int8_t vb = (int8_t)(b - pb);
                    int vg_r = vr - vg;
                    int vg_b = vb - vg;
                    if (vr > -3 && vr < 2 && vg > -3 && vg < 2 && vb > -3 && vb < 2) {
                        out[p++] = (uint8_t)(0x40 | ((vr + 2) << 4) | ((vg + 2) << 2) | (vb + 2));
                    } else if (vg_r > -9 && vg_r < 8 && vg > -33 && vg < 32 && vg_b > -9 && vg_b < 8) {
                        out[p++] = (uint8_t)(0x80 | (vg + 32));
                        out[p++] = (uint8_t)(((vg_r + 8) << 4) | (vg_b + 8));
                    } else {
                        out[p++] = 0xFE;
                        out[p++] = (uint8_t)r;
                        out[p++] = (uint8_t)g;
                        out[p++] = (uint8_t)b;
                    }
                } else {
                    out[p++] = 0xFF;
                    out[p++] = (uint8_t)r;
                    out[p++] = (uint8_t)g;
                    out[p++] = (uint8_t)b;
                    out[p++] = (uint8_t)a;
                }
            }
        }
        pr = r; pg = g; pb = b; pa = a;
    }
    return p;
}

static int64_t qoi_decode(const uint8_t *data, int64_t dlen, uint32_t *pixels, int64_t npix, uint32_t *index) {
    memset(index, 0, 64 * 4);
    int64_t p = 0;
    int r = 0, g = 0, b = 0, a = 255;
    uint32_t px = 0xFF000000u;
    int run = 0;
    for (int64_t i = 0; i < npix; i++) {
        if (run > 0) {
            run--;
        } else if (p < dlen) {
            uint8_t b1 = data[p++];
            if (b1 == 0xFE) {
                r = data[p]; g = data[p + 1]; b = data[p + 2]; p += 3;
            } else if (b1 == 0xFF) {
                r = data[p]; g = data[p + 1]; b = data[p + 2]; a = data[p + 3]; p += 4;
            } else if ((b1 & 0xC0) == 0x00) {
                px = index[b1];
                r = (int)(px & 255u); g = (int)((px >> 8) & 255u);
                b = (int)((px >> 16) & 255u); a = (int)((px >> 24) & 255u);
            } else if ((b1 & 0xC0) == 0x40) {
                r = (r + (((b1 >> 4) & 3) - 2)) & 255;
                g = (g + (((b1 >> 2) & 3) - 2)) & 255;
                b = (b + ((b1 & 3) - 2)) & 255;
            } else if ((b1 & 0xC0) == 0x80) {
                uint8_t b2 = data[p++];
                int vg = (b1 & 63) - 32;
                r = (r + (vg - 8) + ((b2 >> 4) & 15)) & 255;
                g = (g + vg) & 255;
                b = (b + (vg - 8) + (b2 & 15)) & 255;
            } else {
                run = b1 & 63;
            }
            px = (uint32_t)r | ((uint32_t)g << 8) | ((uint32_t)b << 16) | ((uint32_t)a << 24);
            index[qoi_hash(r, g, b, a)] = px;
        }
        pixels[i] = px;
    }
    return npix;
}

static void gen_image(uint32_t *pixels, int w, int h) {
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            int r = 0, g = 0, b = 0, a = 255;
            if (y < 256) { r = (x >> 5) & 255; g = (y >> 4) & 255; b = 180; }
            else if (y < 768) {
                r = ((x >> 2) + (y & 3)) & 255;
                g = ((y >> 2) + (x & 1)) & 255;
                b = (((x + y) >> 3) + ((x ^ y) & 3)) & 255;
            } else {
                r = (x * 17) & 255; g = (y * 31) & 255; b = ((x + y) * 13) & 255;
                if ((x & 7) == 0) a = 200;
            }
            pixels[y * w + x] = (uint32_t)r | ((uint32_t)g << 8) | ((uint32_t)b << 16) | ((uint32_t)a << 24);
        }
    }
}

int main(void) {
    int w = 1024, h = 1024, npix = w * h;
    uint32_t *src = malloc((size_t)npix * 4);
    uint8_t *enc = malloc((size_t)npix * 5);
    uint32_t *dec = malloc((size_t)npix * 4);
    uint32_t *idx_buf = calloc(64, 4);
    gen_image(src, w, h);

    int64_t elen = qoi_encode(src, npix, enc, idx_buf);
    qoi_decode(enc, elen, dec, npix, idx_buf);
    if (memcmp(src, dec, (size_t)npix * 4) != 0) { printf("FAIL\n"); return 1; }

    int iters = 20;
    int64_t t0 = now_ns();
    int64_t chk = 0;
    for (int it = 0; it < iters; it++) {
        elen = qoi_encode(src, npix, enc, idx_buf);
        qoi_decode(enc, elen, dec, npix, idx_buf);
        chk += elen;
    }
    int64_t t1 = now_ns();
    printf("RESULT name=02_qoi us=%lld checksum=%lld elen=%lld\n",
           (long long)((t1 - t0) / 1000), (long long)chk, (long long)elen);
    free(src); free(enc); free(dec); free(idx_buf);
    return 0;
}
