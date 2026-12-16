#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <time.h>

typedef struct __attribute__((aligned(64))) {
    uint16_t magic_ver;          // 0..2
    uint8_t  frame_type;         // 2..3
    uint8_t  flags;              // 3..4
    uint32_t stream_id;          // 4..8
    uint64_t state_epoch;        // 8..16
    uint64_t sketch_lo;          // 16..24 (128-bit SimHash low, 16-byte aligned)
    uint64_t sketch_hi;          // 24..32 (128-bit SimHash high)
    uint32_t budget_us;          // 32..36
    uint16_t epistemic_h;        // 36..38
    uint16_t tier_policy;        // 38..40
    uint32_t payload_len;        // 40..44
    uint32_t seq_num;            // 44..48
    uint64_t auth_tag_lo;        // 48..56 (128-bit keyed MAC low, 16-byte aligned)
    uint64_t auth_tag_hi;        // 56..64 (128-bit keyed MAC high)
} EwpHeader;

_Static_assert(sizeof(EwpHeader) == 64, "EwpHeader must be exactly 64 bytes");
_Static_assert(offsetof(EwpHeader, state_epoch) == 8, "state_epoch offset must be 8");
_Static_assert(offsetof(EwpHeader, sketch_lo) == 16, "semantic_sketch must be 16-byte aligned");
_Static_assert(offsetof(EwpHeader, auth_tag_lo) == 48, "auth_tag must be 16-byte aligned");

typedef struct __attribute__((aligned(32))) {
    uint64_t sketch_lo;
    uint64_t sketch_hi;
    uint64_t state_epoch;
    uint32_t tenant_id;
    uint32_t entry_id;
} CacheEntry;

static inline uint64_t rotl64(uint64_t x, int b) {
    return (x << b) | (x >> (64 - b));
}

static void compute_mac128(const uint8_t *data, size_t len, uint64_t k0, uint64_t k1, uint32_t tenant_id,
                           uint64_t *out_lo, uint64_t *out_hi) {
    uint64_t v0 = 0x736f6d6570736575ULL ^ k0 ^ ((uint64_t)tenant_id << 32);
    uint64_t v1 = 0x646f72616e646f6dULL ^ k1;
    uint64_t v2 = 0x6c7967656e657261ULL ^ k0;
    uint64_t v3 = 0x7465646279746573ULL ^ k1 ^ tenant_id;

    size_t blocks = len / 8;
    const uint64_t *w = (const uint64_t *)data;
    for (size_t i = 0; i < blocks; i++) {
        uint64_t m = w[i];
        v3 ^= m;
        for (int r = 0; r < 2; r++) {
            v0 += v1; v1 = rotl64(v1, 13); v1 ^= v0; v0 = rotl64(v0, 32);
            v2 += v3; v3 = rotl64(v3, 16); v3 ^= v2;
            v0 += v3; v3 = rotl64(v3, 21); v3 ^= v0;
            v2 += v1; v1 = rotl64(v1, 17); v1 ^= v2; v2 = rotl64(v2, 32);
        }
        v0 ^= m;
    }
    v2 ^= 0xee;
    for (int r = 0; r < 4; r++) {
        v0 += v1; v1 = rotl64(v1, 13); v1 ^= v0; v0 = rotl64(v0, 32);
        v2 += v3; v3 = rotl64(v3, 16); v3 ^= v2;
        v0 += v3; v3 = rotl64(v3, 21); v3 ^= v0;
        v2 += v1; v1 = rotl64(v1, 17); v1 ^= v2; v2 = rotl64(v2, 32);
    }
    *out_lo = v0 ^ v1 ^ v2 ^ v3;
    v1 ^= 0xdd;
    for (int r = 0; r < 4; r++) {
        v0 += v1; v1 = rotl64(v1, 13); v1 ^= v0; v0 = rotl64(v0, 32);
        v2 += v3; v3 = rotl64(v3, 16); v3 ^= v2;
        v0 += v3; v3 = rotl64(v3, 21); v3 ^= v0;
        v2 += v1; v1 = rotl64(v1, 17); v1 ^= v2; v2 = rotl64(v2, 32);
    }
    *out_hi = v0 ^ v1 ^ v2 ^ v3;
}

static inline double now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}

static uint64_t xorshift64(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    return x;
}

void run_ewp_benchmark(int cache_size, int iterations, int threshold,
                       double *out_latencies_ns, double *out_parse_mac_ns, int *out_hits) {
    CacheEntry *cache = aligned_alloc(64, (size_t)cache_size * sizeof(CacheEntry));
    uint64_t seed = 0xDEADBEEFCAFEBABEULL;
    for (int i = 0; i < cache_size; i++) {
        cache[i].sketch_lo = xorshift64(&seed);
        cache[i].sketch_hi = xorshift64(&seed);
        cache[i].state_epoch = 42;
        cache[i].tenant_id = (uint32_t)(i % 10);
        cache[i].entry_id = (uint32_t)i;
    }

    uint64_t k0 = 0x0123456789ABCDEFULL, k1 = 0xFEDCBA9876543210ULL;
    uint8_t wire_buf[64] __attribute__((aligned(64)));
    int hits = 0;

    for (int it = 0; it < iterations; it++) {
        EwpHeader *hdr = (EwpHeader *)wire_buf;
        hdr->magic_ver = 0xE101;
        hdr->frame_type = 1;
        hdr->flags = 0x07;
        hdr->stream_id = (uint32_t)(it + 1);
        hdr->state_epoch = 42;
        uint32_t tenant_id = (uint32_t)(it % 10);

        if (it % 2 == 0) {
            int idx = (it * 7) % cache_size;
            tenant_id = cache[idx].tenant_id;
            hdr->sketch_lo = cache[idx].sketch_lo ^ 0x0FULL;
            hdr->sketch_hi = cache[idx].sketch_hi ^ 0x03ULL;
        } else {
            hdr->sketch_lo = xorshift64(&seed);
            hdr->sketch_hi = xorshift64(&seed);
        }
        hdr->budget_us = 50000;
        hdr->epistemic_h = 0;
        hdr->tier_policy = 1;
        hdr->payload_len = 256;
        hdr->seq_num = (uint32_t)(it + 1);
        compute_mac128(wire_buf, 48, k0, k1, tenant_id, &hdr->auth_tag_lo, &hdr->auth_tag_hi);

        double t0 = now_ns();
        const EwpHeader *rx = (const EwpHeader *)wire_buf;

        uint64_t mac_lo, mac_hi;
        compute_mac128(wire_buf, 48, k0, k1, tenant_id, &mac_lo, &mac_hi);
        int valid = (rx->magic_ver == 0xE101) && (mac_lo == rx->auth_tag_lo) && (mac_hi == rx->auth_tag_hi);
        double t_mac = now_ns();
        out_parse_mac_ns[it] = t_mac - t0;

        int best_id = -1;
        if (valid) {
            uint64_t s_lo = rx->sketch_lo;
            uint64_t s_hi = rx->sketch_hi;
            uint64_t req_ep = rx->state_epoch;
            for (int i = 0; i < cache_size; i++) {
                if (cache[i].tenant_id == tenant_id && cache[i].state_epoch == req_ep) {
                    int dist = __builtin_popcountll(s_lo ^ cache[i].sketch_lo) +
                               __builtin_popcountll(s_hi ^ cache[i].sketch_hi);
                    if (dist <= threshold) {
                        best_id = (int)cache[i].entry_id;
                        break;
                    }
                }
            }
        }
        double t1 = now_ns();
        out_latencies_ns[it] = t1 - t0;
        if (best_id >= 0) hits++;
    }
    *out_hits = hits;
    free(cache);
}
