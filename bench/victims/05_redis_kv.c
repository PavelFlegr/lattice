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

static inline uint64_t hash_u64(uint64_t k) {
    uint64_t h = k ^ (k >> 33);
    h *= 0xFF51AFD7ED558CCDULL;
    h ^= h >> 33;
    h *= 0xC4CEB9FE1A85EC53ULL;
    return h ^ (h >> 33);
}

static inline int kv_set(uint8_t *tags, uint64_t *keys, uint64_t *vals, uint64_t mask, uint64_t key, uint64_t val) {
    uint64_t h = hash_u64(key);
    uint8_t tag = (uint8_t)(0x80u | ((h >> 57) & 127u));
    uint64_t idx = h & mask;
    for (;;) {
        uint8_t t = tags[idx];
        if (t == 0) { tags[idx] = tag; keys[idx] = key; vals[idx] = val; return 1; }
        if (t == tag && keys[idx] == key) { vals[idx] = val; return 0; }
        idx = (idx + 1) & mask;
    }
}

static inline uint64_t kv_get(const uint8_t *tags, const uint64_t *keys, const uint64_t *vals, uint64_t mask, uint64_t key) {
    uint64_t h = hash_u64(key);
    uint8_t tag = (uint8_t)(0x80u | ((h >> 57) & 127u));
    uint64_t idx = h & mask;
    for (;;) {
        uint8_t t = tags[idx];
        if (t == 0) return 0;
        if (t == tag && keys[idx] == key) return vals[idx];
        idx = (idx + 1) & mask;
    }
}

static int64_t append_dec(uint8_t *buf, int64_t p, uint64_t v) {
    uint8_t tmp[24];
    int n = 0;
    if (v == 0) { buf[p] = '0'; return p + 1; }
    while (v > 0) { tmp[n++] = (uint8_t)('0' + (v % 10)); v /= 10; }
    for (int i = n - 1; i >= 0; i--) buf[p++] = tmp[i];
    return p;
}

static int64_t gen_workload(uint8_t *buf, int64_t nops) {
    int64_t p = 0;
    uint64_t rng = 0x9E3779B97F4A7C15ULL;
    for (int64_t i = 0; i < nops; i++) {
        rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
        uint64_t key = rng & 131071ULL;
        if (i < 200000) {
            buf[p++] = 'S'; p = append_dec(buf, p, key);
            buf[p++] = ' '; p = append_dec(buf, p, key * 7 + (uint64_t)(i & 255));
            buf[p++] = '\n';
        } else if ((i & 3) == 0) {
            buf[p++] = 'S'; p = append_dec(buf, p, key);
            buf[p++] = ' '; p = append_dec(buf, p, key * 11 + (uint64_t)(i & 1023));
            buf[p++] = '\n';
        } else {
            buf[p++] = 'G'; p = append_dec(buf, p, key); buf[p++] = '\n';
        }
    }
    return p;
}

static int64_t run_wire(const uint8_t *buf, int64_t len, uint8_t *tags, uint64_t *keys, uint64_t *vals, uint64_t mask) {
    int64_t p = 0;
    uint64_t sum = 0;
    while (p < len) {
        uint8_t cmd = buf[p++];
        uint64_t k = 0;
        while (p < len) {
            uint8_t c = buf[p++];
            if (c >= '0' && c <= '9') k = k * 10 + (uint64_t)(c - '0');
            else break;
        }
        if (cmd == 'S') {
            uint64_t v = 0;
            while (p < len) {
                uint8_t c = buf[p++];
                if (c >= '0' && c <= '9') v = v * 10 + (uint64_t)(c - '0');
                else break;
            }
            kv_set(tags, keys, vals, mask, k, v);
        } else {
            sum += kv_get(tags, keys, vals, mask, k);
        }
    }
    return (int64_t)sum;
}

int main(void) {
    int64_t cap = 262144;
    uint64_t mask = (uint64_t)(cap - 1);
    uint8_t *tags = calloc((size_t)cap, 1);
    uint64_t *keys = calloc((size_t)cap, 8);
    uint64_t *vals = calloc((size_t)cap, 8);
    int64_t nops = 1000000;
    uint8_t *buf = malloc(24000000);
    int64_t len = gen_workload(buf, nops);

    int64_t chk = run_wire(buf, len, tags, keys, vals, mask);

    int iters = 5;
    int64_t t0 = now_ns();
    for (int it = 0; it < iters; it++) {
        memset(tags, 0, (size_t)cap);
        chk = run_wire(buf, len, tags, keys, vals, mask);
    }
    int64_t t1 = now_ns();
    printf("RESULT name=05_redis_kv us=%lld checksum=%lld ops=%lld\n",
           (long long)((t1 - t0) / 1000), (long long)chk, (long long)(nops * iters));
    free(tags); free(keys); free(vals); free(buf);
    return 0;
}
