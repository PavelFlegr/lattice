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

static inline uint32_t load32(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return v; }
static inline uint64_t load64(const uint8_t *p) { uint64_t v; memcpy(&v, p, 8); return v; }
static inline uint16_t load16(const uint8_t *p) { uint16_t v; memcpy(&v, p, 2); return v; }
static inline void store16(uint8_t *p, uint16_t v) { memcpy(p, &v, 2); }
static inline void store64(uint8_t *p, uint64_t v) { memcpy(p, &v, 8); }

static inline uint32_t lz4_hash4(uint32_t v) {
    return (uint32_t)(((uint64_t)v * 2654435761ULL) >> 18) & 16383u;
}

static inline void wildcopy8(uint8_t *dst, const uint8_t *src, uint8_t *dst_end) {
    while (dst < dst_end) {
        store64(dst, load64(src));
        dst += 8;
        src += 8;
    }
}

static int64_t lz4_compress(const uint8_t *src, int64_t src_len, uint8_t *dst, uint32_t *htab) {
    memset(htab, 0, 16384 * 4);
    const uint8_t *ip = src;
    const uint8_t *anchor = src;
    const uint8_t *iend = src + src_len;
    const uint8_t *mflimit = iend - 12;
    const uint8_t *matchlimit = iend - 5;
    uint8_t *op = dst;

    htab[lz4_hash4(load32(ip))] = 0;
    ip++;

    int done = 0;
    while (!done && ip < mflimit) {
        const uint8_t *forward_ip = ip;
        int64_t step = 1;
        int64_t search_match_nb = 64;
        const uint8_t *ref = NULL;
        int found = 0;
        while (!found) {
            ip = forward_ip;
            forward_ip = ip + step;
            search_match_nb++;
            step = search_match_nb >> 6;
            if (forward_ip > mflimit) {
                done = 1;
                found = 2;
            } else {
                uint32_t cur_val = load32(ip);
                uint32_t h = lz4_hash4(cur_val);
                uint32_t ref_off = htab[h];
                htab[h] = (uint32_t)(ip - src);
                ref = src + ref_off;
                if ((ip - ref) < 65536 && ip > ref && load32(ref) == cur_val) {
                    found = 1;
                }
            }
        }

        if (found == 1) {
            int64_t lit_len = ip - anchor;
            uint8_t *token_ptr = op++;
            if (lit_len >= 15) {
                *token_ptr = 240;
                int64_t rem = lit_len - 15;
                while (rem >= 255) { *op++ = 255; rem -= 255; }
                *op++ = (uint8_t)rem;
            } else {
                *token_ptr = (uint8_t)(lit_len << 4);
            }
            wildcopy8(op, anchor, op + lit_len);
            op += lit_len;

            store16(op, (uint16_t)(ip - ref));
            op += 2;

            ip += 4;
            ref += 4;
            const uint8_t *match_start = ip;
            int diff_hit = 0;
            while (ip + 8 < matchlimit) {
                uint64_t diff = load64(ip) ^ load64(ref);
                if (diff != 0) {
                    ip += (__builtin_ctzll(diff) >> 3);
                    diff_hit = 1;
                    break;
                }
                ip += 8;
                ref += 8;
            }
            if (!diff_hit) {
                while (ip < matchlimit && *ip == *ref) { ip++; ref++; }
            }
            int64_t mlen = ip - match_start;

            if (mlen >= 15) {
                *token_ptr |= 15;
                int64_t rem = mlen - 15;
                while (rem >= 255) { *op++ = 255; rem -= 255; }
                *op++ = (uint8_t)rem;
            } else {
                *token_ptr |= (uint8_t)mlen;
            }

            anchor = ip;
            if (ip < mflimit) {
                htab[lz4_hash4(load32(ip - 2))] = (uint32_t)((ip - 2) - src);
            }
        }
    }

    int64_t last_lit = iend - anchor;
    if (last_lit >= 15) {
        *op++ = 240;
        int64_t rem = last_lit - 15;
        while (rem >= 255) { *op++ = 255; rem -= 255; }
        *op++ = (uint8_t)rem;
    } else {
        *op++ = (uint8_t)(last_lit << 4);
    }
    memcpy(op, anchor, (size_t)last_lit);
    op += last_lit;
    return op - dst;
}

static int64_t lz4_decompress(const uint8_t *src, int64_t src_len, uint8_t *dst) {
    const uint8_t *ip = src;
    const uint8_t *iend = src + src_len;
    uint8_t *op = dst;
    while (ip < iend) {
        uint8_t tok = *ip++;
        int64_t lit_len = tok >> 4;
        if (lit_len == 15) {
            uint8_t s = 255;
            while (s == 255) { s = *ip++; lit_len += s; }
        }
        uint8_t *cpy = op + lit_len;
        if (ip + lit_len < iend) {
            wildcopy8(op, ip, cpy);
            ip += lit_len;
            op = cpy;
        } else {
            memcpy(op, ip, (size_t)lit_len);
            op = cpy;
            break;
        }

        uint16_t off = load16(ip);
        ip += 2;
        uint8_t *match = op - off;
        int64_t mlen = tok & 15;
        if (mlen == 15) {
            uint8_t s = 255;
            while (s == 255) { s = *ip++; mlen += s; }
        }
        mlen += 4;
        uint8_t *mend = op + mlen;
        if (off >= 8) {
            wildcopy8(op, match, mend);
            op = mend;
        } else {
            while (op < mend) *op++ = *match++;
        }
    }
    return op - dst;
}

static void gen_corpus(uint8_t *buf, int64_t n) {
    uint64_t state = 0x123456789ABCDEFULL;
    for (int64_t i = 0; i < n; i++) {
        int64_t kind = (i >> 6) & 3;
        if (kind == 0) buf[i] = (uint8_t)(65 + ((i * 7 + (i >> 5)) % 26));
        else if (kind == 1) buf[i] = (uint8_t)(48 + ((i & 15) % 10));
        else if (kind == 2) buf[i] = (uint8_t)(97 + ((i >> 4) & 7));
        else {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            buf[i] = (uint8_t)(state & 255);
        }
    }
}

int main(void) {
    int64_t n = 4194304;
    uint8_t *src = malloc((size_t)n + 64);
    uint8_t *comp = malloc((size_t)n + 262144);
    uint8_t *dec = malloc((size_t)n + 64);
    uint32_t *htab = calloc(16384, 4);
    gen_corpus(src, n);

    int64_t clen = lz4_compress(src, n, comp, htab);
    int64_t dlen = lz4_decompress(comp, clen, dec);
    if (dlen != n || memcmp(src, dec, (size_t)n) != 0) {
        printf("FAIL: roundtrip\n");
        return 1;
    }

    int iters = 20;
    int64_t t0 = now_ns();
    int64_t chk = 0;
    for (int it = 0; it < iters; it++) {
        clen = lz4_compress(src, n, comp, htab);
        dlen = lz4_decompress(comp, clen, dec);
        chk += clen + dlen;
    }
    int64_t t1 = now_ns();
    printf("RESULT name=01_lz4 us=%lld checksum=%lld clen=%lld\n",
           (long long)((t1 - t0) / 1000), (long long)chk, (long long)clen);
    free(src); free(comp); free(dec); free(htab);
    return 0;
}
