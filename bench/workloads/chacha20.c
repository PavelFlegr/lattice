#include <stdint.h>
#include <stdio.h>

static inline uint32_t rotl32(uint32_t x, int n) { return (x << n) | (x >> (32 - n)); }
static inline uint32_t load_le32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static inline void store_le32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8); p[2] = (uint8_t)(v >> 16); p[3] = (uint8_t)(v >> 24);
}
static inline void qr(uint32_t s[16], int a, int b, int c, int d) {
    s[a] += s[b]; s[d] ^= s[a]; s[d] = rotl32(s[d], 16);
    s[c] += s[d]; s[b] ^= s[c]; s[b] = rotl32(s[b], 12);
    s[a] += s[b]; s[d] ^= s[a]; s[d] = rotl32(s[d], 8);
    s[c] += s[d]; s[b] ^= s[c]; s[b] = rotl32(s[b], 7);
}
__attribute__((noinline))
static void chacha20_block(const uint8_t key[32], uint32_t counter, const uint8_t nonce[12], uint8_t out[64]) {
    uint32_t init[16], st[16];
    init[0] = 0x61707865u; init[1] = 0x3320646eu; init[2] = 0x79622d32u; init[3] = 0x6b206574u;
    for (int i = 0; i < 8; i++) init[4 + i] = load_le32(key + i * 4);
    init[12] = counter;
    for (int i = 0; i < 3; i++) init[13 + i] = load_le32(nonce + i * 4);
    for (int i = 0; i < 16; i++) st[i] = init[i];
    for (int r = 0; r < 10; r++) {
        qr(st, 0, 4, 8, 12); qr(st, 1, 5, 9, 13); qr(st, 2, 6, 10, 14); qr(st, 3, 7, 11, 15);
        qr(st, 0, 5, 10, 15); qr(st, 1, 6, 11, 12); qr(st, 2, 7, 8, 13); qr(st, 3, 4, 9, 14);
    }
    for (int i = 0; i < 16; i++) store_le32(out + i * 4, st[i] + init[i]);
}
int main(void) {
    uint8_t key[32], nonce[12], out[64];
    for (int i = 0; i < 32; i++) key[i] = (uint8_t)i;
    for (int i = 0; i < 12; i++) nonce[i] = (uint8_t)i;
    uint64_t acc = 0;
    for (uint32_t n = 0; n < 2097152u; n++) {
        chacha20_block(key, n, nonce, out);
        acc = acc * 31 + out[n & 63];
    }
    printf("chacha20 acc=%016llx last=", (unsigned long long)acc);
    for (int i = 0; i < 64; i++) printf("%02x", out[i]);
    printf("\n");
    return 0;
}
