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

static int64_t append_str(uint8_t *dst, int64_t pos, const char *s, int64_t len) {
    memcpy(dst + pos, s, (size_t)len);
    return pos + len;
}

static int64_t append_int(uint8_t *dst, int64_t pos, int64_t v) {
    uint8_t tmp[24];
    int n = 0;
    if (v == 0) { dst[pos] = '0'; return pos + 1; }
    while (v > 0) { tmp[n++] = (uint8_t)('0' + (v % 10)); v /= 10; }
    for (int i = n - 1; i >= 0; i--) dst[pos++] = tmp[i];
    return pos;
}

static int64_t gen_json(uint8_t *buf, int64_t nrecs) {
    int64_t p = 0;
    buf[p++] = '[';
    for (int64_t i = 0; i < nrecs; i++) {
        if (i > 0) buf[p++] = ',';
        p = append_str(buf, p, "{\"id\":", 6);
        p = append_int(buf, p, 1000 + i);
        p = append_str(buf, p, ",\"name\":\"user_\\\"tag\\\"_", 22);
        p = append_int(buf, p, i % 997);
        p = append_str(buf, p, "\",\"scores\":[", 12);
        p = append_int(buf, p, (i % 100) * 3);
        buf[p++] = ',';
        p = append_int(buf, p, 10 + ((i * 7) % 500));
        buf[p++] = ',';
        p = append_int(buf, p, (i * 13) % 1000);
        if ((i & 1) == 0) p = append_str(buf, p, "],\"active\":true,\"meta\":{\"tier\":2,\"zip\":94107}}", 47);
        else p = append_str(buf, p, "],\"active\":false,\"meta\":null}", 29);
    }
    buf[p++] = ']';
    buf[p] = 0;
    return p;
}

static int64_t parse_json(const uint8_t *buf, int64_t len) {
    int64_t p = 0, int_sum = 0, tok_cnt = 0;
    while (p < len) {
        uint8_t c = buf[p];
        if (c == ' ' || c == '\n' || c == '\r' || c == '\t' || c == ',' || c == ':') {
            p++;
        } else if (c == '"') {
            p++;
            int64_t slen = 0;
            while (p < len) {
                uint8_t sc = buf[p++];
                if (sc == '"') break;
                if (sc == '\\') p++;
                slen++;
            }
            tok_cnt++;
            int_sum += slen;
        } else if (c == '-' || (c >= '0' && c <= '9')) {
            int neg = 0;
            if (c == '-') { neg = 1; p++; }
            int64_t v = 0;
            while (p < len) {
                uint8_t dc = buf[p];
                if (dc >= '0' && dc <= '9') { v = v * 10 + (dc - '0'); p++; }
                else break;
            }
            if (neg) v = -v;
            int_sum += v;
            tok_cnt++;
        } else if (c == 't') { p += 4; tok_cnt++; int_sum++; }
        else if (c == 'f') { p += 5; tok_cnt++; }
        else if (c == 'n') { p += 4; tok_cnt++; }
        else { p++; tok_cnt++; }
    }
    return int_sum * 31 + tok_cnt;
}

int main(void) {
    int64_t nrecs = 36000;
    uint8_t *buf = malloc(8388608);
    int64_t len = gen_json(buf, nrecs);

    int iters = 20;
    int64_t t0 = now_ns();
    int64_t chk = 0;
    for (int it = 0; it < iters; it++) chk += parse_json(buf, len);
    int64_t t1 = now_ns();
    printf("RESULT name=03_json us=%lld checksum=%lld bytes=%lld\n",
           (long long)((t1 - t0) / 1000), (long long)chk, (long long)len);
    free(buf);
    return 0;
}
