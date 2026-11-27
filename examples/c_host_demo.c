#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

/*
 * Standalone C host program linked directly against a Lattice-emitted ELF64 .o!
 * Build:
 *   ./lattice build examples/filtered_energy.lat avx2_soa -o /tmp/lat_filtered.o
 *   gcc -O2 examples/c_host_demo.c /tmp/lat_filtered.o -o /tmp/c_host_demo -lm
 */
extern void lat_filtered_step_avx2_soa(float **streams, const float *scalars,
                                       float *reductions, int64_t count);

int main(void) {
    const int64_t N = 10003; /* awkward non-multiple-of-8 size */
    float *px     = (float *)calloc((size_t)N, sizeof(float));
    float *py     = (float *)calloc((size_t)N, sizeof(float));
    float *vx     = (float *)calloc((size_t)N, sizeof(float));
    float *vy     = (float *)calloc((size_t)N, sizeof(float));
    float *mass   = (float *)calloc((size_t)N, sizeof(float));
    float *energy = (float *)calloc((size_t)N, sizeof(float));

    const float dt = 0.05f;
    const float min_mass = 2.0f;

    double ref_ke = 0.0;
    float ref_max_spd = -1e30f;
    float ref_min_ke = 1e30f;
    int active_count = 0;

    for (int64_t i = 0; i < N; i++) {
        px[i] = (float)i * 0.1f;
        py[i] = (float)i * 0.2f;
        vx[i] = 1.0f + (float)(i % 7) * 0.5f;
        vy[i] = 2.0f + (float)(i % 5) * 0.25f;
        mass[i] = (i % 3 == 0) ? 1.0f : 3.5f; /* 1/3 filtered out by where clause */
        energy[i] = -999.0f;                  /* sentinel: must stay untouched if filtered */

        if (mass[i] > min_mass) {
            float v2 = vx[i] * vx[i] + vy[i] * vy[i];
            float spd = sqrtf(v2);
            float ke = 0.5f * mass[i] * v2;
            ref_ke += ke;
            if (spd > ref_max_spd) ref_max_spd = spd;
            if (ke < ref_min_ke) ref_min_ke = ke;
            active_count++;
        }
    }

    float *streams[6] = { px, py, vx, vy, mass, energy };
    float scalars[2] = { dt, min_mass };
    float reductions[3] = { 0.0f, 0.0f, 0.0f };

    /* Call directly into the Lattice-compiled ELF64 AVX2 native function */
    lat_filtered_step_avx2_soa(streams, scalars, reductions, N);

    /* Verify sentinel preservation on filtered-out rows and exact reductions */
    int sentinel_ok = 1;
    for (int64_t i = 0; i < N; i++) {
        if (mass[i] <= min_mass && energy[i] != -999.0f) {
            sentinel_ok = 0;
            fprintf(stderr, "FAIL: filtered row %lld was overwritten (got %f)\n",
                    (long long)i, energy[i]);
            break;
        }
    }

    double ke_rel = fabs((double)reductions[0] - ref_ke) / ref_ke;
    double spd_err = fabs((double)reductions[1] - (double)ref_max_spd);
    double min_err = fabs((double)reductions[2] - (double)ref_min_ke);

    printf("[C Host + ELF64 .o] N=%lld (active=%d) total_ke=%.2f (rel_err=%.2e) "
           "max_speed=%.4f (err=%.2e) min_energy=%.4f (err=%.2e) sentinel=%s\n",
           (long long)N, active_count, reductions[0], ke_rel,
           reductions[1], spd_err, reductions[2], min_err,
           sentinel_ok ? "OK" : "FAIL");

    free(px); free(py); free(vx); free(vy); free(mass); free(energy);
    return (sentinel_ok && ke_rel < 1e-4 && spd_err < 1e-5 && min_err < 1e-5) ? 0 : 1;
}
