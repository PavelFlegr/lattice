// build: relu_neon
// build: relu_scalar
// build: band_neon
#include "a64rt.h"
typedef void kernel_fn(float **bufs, void *scalars, i64 start, i64 count);
kernel_fn lat_relu_relu_neon, lat_relu_relu_scalar, lat_band_band_neon;

static float relu_ref(float a) { return a > 0.0f ? a : -1.0f; }
static float band_ref(float a) { return (a >= -2.0f && a < 3.0f) ? a * 10.0f : a; }

/* 13 elements: three 4-lane groups and a scalar tail, values -6 .. 6 */
static int check(kernel_fn *fn, float (*ref)(float), const char *what) {
    float a[13], b[13];
    for (int i = 0; i < 13; i++) { a[i] = (float)(i - 6); b[i] = 99.0f; }
    float *bufs[2] = { a, b };
    fn(bufs, 0, 0, 13);
    int bad = 0;
    for (int i = 0; i < 13; i++) {
        if (b[i] != ref(a[i])) {
            put_str(what); put_str(": element "); put_int(i); put_str(" = "); put_int((i64)b[i]);
            put_str(", want "); put_int((i64)ref(a[i])); put_str("\n");
            bad = 1;
        }
    }
    return bad;
}

int main(void) {
    int bad = check(lat_relu_relu_neon, relu_ref, "relu_neon");
    bad |= check(lat_relu_relu_scalar, relu_ref, "relu_scalar");
    bad |= check(lat_band_band_neon, band_ref, "band_neon");
    return bad;
}
