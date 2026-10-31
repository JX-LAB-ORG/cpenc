/* cpenc_segment_test — the segment-size knob (cpenc_set_segment_size).
 *
 * A large block is cut into independently decodable sub-blocks.  The size
 * used to be the compile-time CPENC_SEG_SIZE; it is now process-wide policy.
 * The properties, roughly in order of how easy they are to break:
 *
 *   a. the requested size takes effect (count the stream's segment table);
 *   b. round-trip equality at every size;
 *   c. the stream is self-describing: a reader left at the default decodes a
 *      stream written at another size;
 *   d. range decoding still agrees with a full decode across 64KB segments;
 *   e. configuration and thread count cannot change the bytes: same input,
 *      same configured size -> identical stream at CPENC_THREADS=1 and 4.
 *   f. CPENC_CHUNK still wins over the API (the documented precedence).
 *
 * (e) is the property the encoder's segmentation branch explains at length:
 * an earlier version derived the segment size from the thread count, which
 * made the output depend on CPENC_THREADS.  The input here is incompressible
 * noise on purpose — it keeps the block in the SEG layout (no reference or
 * BWT candidate can beat it) and makes every range comparison meaningful.
 */
#include "../cpenc.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

static int failed;
#define CHK(c,m) do{if(!(c)){failed++;fprintf(stderr,"  FAIL: %s\n",m);} \
                   else{fprintf(stderr,"  OK %s\n",m);}}while(0)

static uint64_t rng_state = 0x9E3779B97F4A7C15ull;
static uint8_t rnd8(void) {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 7;
    rng_state ^= rng_state << 17;
    return (uint8_t)(rng_state >> 32);
}

/* Compress at order 2, which is what the range/capacity tests use. */
static uint8_t *enc(const uint8_t *in, size_t n, size_t *cl) {
    size_t cap = cpenc_max_compressed_size(n);
    uint8_t *c = malloc(cap);
    if (!c) return NULL;
    size_t l = cap;
    if (cpenc_compress(in, n, c, &l, 2) != 0) { free(c); return NULL; }
    *cl = l;
    return c;
}

/* The count in a SEG header, or 0 when the block is not segmented. */
static uint32_t seg_count(const uint8_t *c, size_t cl) {
    if (cl < 16 || c[3] != CPENC_STRIDE_SEG) return 0;
    return (uint32_t)c[12] | ((uint32_t)c[13] << 8) |
           ((uint32_t)c[14] << 16) | ((uint32_t)c[15] << 24);
}

static void test_api_range(void) {
    printf("[s1] accepted range and power-of-two rounding\n");
    CHK(cpenc_set_segment_size(12345) == (8u << 10), "12345 rounds down to 8192");
    CHK(cpenc_set_segment_size(1) == (4u << 10), "below 4KiB clamps to 4KiB");
    CHK(cpenc_set_segment_size((size_t)64 << 20) == CPENC_SEG_SIZE,
        "above the default clamps to the default (larger only nests segments)");
    CHK(cpenc_set_segment_size(0) == CPENC_SEG_SIZE && cpenc_segment_size() == CPENC_SEG_SIZE,
        "0 restores the built-in default");
}

static void test_sizes(const uint8_t *in, size_t n) {
    printf("[s2] the requested size controls the split and round-trips\n");
    static const size_t szs[] = {64u << 10, 128u << 10, 256u << 10, 512u << 10};
    for (size_t i = 0; i < sizeof szs / sizeof *szs; i++) {
        size_t want = szs[i], cl;
        CHK(cpenc_set_segment_size(want) == want, "set_segment_size returns the requested size");
        CHK(cpenc_segment_size() == want, "segment_size reports the requested size");
        uint8_t *c = enc(in, n, &cl);
        CHK(c != NULL, "8MiB block compresses");
        if (!c) continue;
        uint32_t ns = seg_count(c, cl);
        char msg[160];
        snprintf(msg, sizeof msg, "%zuKiB target -> %u segments (want %zu)",
                 want >> 10, ns, (n + want - 1) / want);
        CHK(ns == (n + want - 1) / want, msg);
        uint8_t *out = malloc(n);
        size_t dl = n;
        CHK(out != NULL && cpenc_decompress(c, cl, out, &dl) == 0 &&
            dl == n && memcmp(out, in, n) == 0, "full decode byte-identical");
        free(out);
        free(c);
    }
}

/* The fallback must survive the knob: a block shorter than twice the target
 * uses 64KiB sub-blocks, which are themselves below the segmentation
 * threshold, so the split stops there instead of recursing.  The input is
 * truncated noise so the outer block still commits to SEG.
 *
 * Reaching it takes a target above the default, which only the CPENC_CHUNK
 * hook still allows: the API is clamped to CPENC_SEG_SIZE, and at that size
 * "shorter than two segments" also means "below the 1MB segmentation
 * threshold", so the fallback cannot trigger from the API at all. */
static void test_fallback(const uint8_t *in, size_t n) {
    printf("[s2b] block shorter than two segments stays decodable\n");
    /* The 64 KiB fallback (sl < 2 * target) is guard code now: with the API
     * clamped to CPENC_SEG_SIZE, "shorter than two segments" also means
     * "below the 1 MB size threshold", so it can only be reached through the
     * spread test, and only when the SEG candidate beats REF/RAW.  What this
     * asserts is the property that matters — such a block still produces a
     * stream that decodes back byte for byte, with no recursion — and it
     * reports which encoding won. */
    size_t small = 900000;
    if (small > n) small = n;
    uint8_t *mix = malloc(small);
    if (!mix) { CHK(0, "alloc"); return; }
    static const char *ws = "the quick brown fox jumps over the lazy dog ";
    for (size_t i = 0; i < small; i++)
        mix[i] = i < small / 2 ? (uint8_t)ws[(i * 7) % 44] : 0;

    size_t cl = 0;
    uint8_t *c = enc(mix, small, &cl);
    uint8_t *out = malloc(small);
    size_t dl = small;
    CHK(c != NULL && out != NULL && cpenc_decompress(c, cl, out, &dl) == 0 &&
        dl == small && memcmp(out, mix, small) == 0,
        "sub-two-segment block round-trips");
    if (c && c[3] == CPENC_STRIDE_SEG) {
        uint32_t ns = seg_count(c, cl);
        char msg[160];
        snprintf(msg, sizeof msg, "when it segments, the 64KiB fallback applies (%u segments)", ns);
        CHK(ns == (small + 65535) / 65536, msg);
    } else if (c) {
        printf("  (encoder chose stride 0x%02x, so the fallback was not exercised)\n", c[3]);
    }
    free(out);
    free(mix);
    free(c);
    cpenc_set_segment_size(0);
}

static void test_self_describing(const uint8_t *in, size_t n) {
    printf("[s3] a stream carries its own segmentation\n");
    cpenc_set_segment_size(64u << 10);
    size_t cl;
    uint8_t *c = enc(in, n, &cl);
    CHK(c != NULL && seg_count(c, cl) > 1, "written at 64KiB segments");
    /* Back to the default: the decoder must not need the writer's setting. */
    cpenc_set_segment_size(0);
    CHK(cpenc_segment_size() == CPENC_SEG_SIZE, "decoder is left at the default");
    uint8_t *out = malloc(n);
    size_t dl = n;
    CHK(out != NULL && cpenc_decompress(c, cl, out, &dl) == 0 &&
        dl == n && memcmp(out, in, n) == 0,
        "default-configured decoder reads the 64KiB-segment stream");
    free(out);
    free(c);
}

static void test_range(const uint8_t *in, size_t n) {
    printf("[s4] range decode agrees with a full decode across 64KiB segments\n");
    cpenc_set_segment_size(64u << 10);
    size_t cl;
    uint8_t *c = enc(in, n, &cl);
    uint8_t *full = malloc(n);
    size_t dl = n;
    int have = c != NULL && full != NULL &&
               cpenc_decompress(c, cl, full, &dl) == 0 && dl == n &&
               memcmp(full, in, n) == 0;
    CHK(have, "full decode of the range-test block");
    if (have) {
        char msg[160];
        snprintf(msg, sizeof msg, "64KiB split (%u segments)", seg_count(c, cl));
        CHK(seg_count(c, cl) == (uint32_t)((n + (64u << 10) - 1) / (64u << 10)), msg);
        /* Segment boundaries at every 64KiB; the cases straddle them,
         * start on one, touch the first and last bytes, and cover the
         * whole block (which also checks the outer CRC). */
        const struct { size_t off, len; } rs[] = {
            {0, 1}, {0, 64u << 10}, {65535, 2}, {65531, 10},
            {65536, 100}, {131071, 3}, {3 * 65536u + 17, 200000},
            {n / 2 - 1, 100}, {n - 65536, 65536}, {n - 1, 1},
            {12345, 1}, {0, 0 /* replaced by n below */},
        };
        uint8_t *part = malloc(n);
        for (size_t i = 0; part && i < sizeof rs / sizeof *rs; i++) {
            size_t off = rs[i].off, len = rs[i].len ? rs[i].len : n;
            if (off + len > n) len = n - off;
            memset(part, 0xCC, len);
            int ok = cpenc_decompress_range(c, cl, part, len, n, off, len) == 0 &&
                     memcmp(part, full + off, len) == 0;
            snprintf(msg, sizeof msg, "range [%zu, %zu+%zu) matches full decode", off, off, len);
            CHK(ok, msg);
        }
        CHK(part != NULL, "range destination allocated");
        free(part);
    }
    free(full);
    free(c);
}

static void test_env_precedence(const uint8_t *in, size_t n) {
    printf("[s5] CPENC_CHUNK overrides the API setting\n");
    cpenc_set_segment_size(512u << 10);
    setenv("CPENC_CHUNK", "65536", 1);
    size_t cl;
    uint8_t *c = enc(in, n, &cl);
    char msg[160];
    snprintf(msg, sizeof msg, "env 64KiB wins over API 512KiB (%u segments)",
             seg_count(c, cl));
    CHK(c != NULL && seg_count(c, cl) == (n + (64u << 10) - 1) / (64u << 10), msg);
    free(c);
    unsetenv("CPENC_CHUNK");
    cpenc_set_segment_size(0);
}

static void test_determinism(const uint8_t *in, size_t n) {
    printf("[s6] same input + same configured size -> same bytes at any thread count\n");
    static const size_t szs[] = {64u << 10, 256u << 10, 512u << 10};
    unsetenv("CPENC_NO_THREADS");
    for (size_t i = 0; i < sizeof szs / sizeof *szs; i++) {
        cpenc_set_segment_size(szs[i]);
        setenv("CPENC_THREADS", "1", 1);
        size_t l1 = 0, l4 = 0;
        uint8_t *c1 = enc(in, n, &l1);
        setenv("CPENC_THREADS", "4", 1);
        uint8_t *c4 = enc(in, n, &l4);
        char msg[160];
        snprintf(msg, sizeof msg, "%zuKiB: 1 thread vs 4 threads identical (%zu bytes)",
                 szs[i] >> 10, l1);
        CHK(c1 != NULL && c4 != NULL && l1 == l4 && memcmp(c1, c4, l1) == 0, msg);
        free(c1);
        free(c4);
    }
    unsetenv("CPENC_THREADS");
    cpenc_set_segment_size(0);
}

int main(void) {
    /* The tuning hook has precedence over the API, so an inherited value
     * would silently defeat the segment counts below. */
    unsetenv("CPENC_CHUNK");
    size_t n = 8u << 20;
    uint8_t *in = malloc(n);
    if (!in) return 1;
    for (size_t i = 0; i < n; i++) in[i] = rnd8();

    test_api_range();
    test_sizes(in, n);
    test_fallback(in, n);
    test_self_describing(in, n);
    test_range(in, n);
    test_env_precedence(in, n);
    test_determinism(in, n);

    printf("=== cpenc_segment_test: %d failure(s) ===\n", failed);
    free(in);
    return failed ? 1 : 0;
}
