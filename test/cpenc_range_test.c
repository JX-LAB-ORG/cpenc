/* cpenc_decompress_range: a partial decode must equal the same bytes of a
 * full decode, for every encoding the encoder can pick, at every kind of
 * offset (segment boundary, block edge, unaligned, single byte). */
#include "../cpenc.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures = 0;
#define CHK(c, m) do { if (!(c)) { failures++; printf("  FAIL: %s\n", m); } } while (0)

static uint64_t rng = 0x243F6A8885A308D3ull;
static uint64_t xr(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; }

/* Three shapes: text-ish (BWT/SEG territory), mixed (segmentation), random
 * (RAW).  All three must answer a range decode correctly. */
static void fill(uint8_t *p, size_t n, int kind) {
    static const char *w[] = {"the", "quick", "brown", "fox", "jumps", "over",
                              "lazy", "dog", "pack", "my", "box", "with"};
    for (size_t i = 0; i < n; i++) {
        switch (kind) {
        case 0: p[i] = (uint8_t)w[(i / 3) % 12][i % 3 % strlen(w[(i / 3) % 12])]; break;
        case 1: p[i] = (i & 63) ? (uint8_t)((i * 7) >> 3) : (uint8_t)xr(); break;
        case 2: p[i] = (uint8_t)"0123456789abcdef"[i % 16]; break;   /* HEX layer */
        case 3:
            /* Hash-style lines in the first 512 KiB, noise after: the encoder
             * segments this and the first sub-block becomes a HEX wrapper,
             * i.e. a segment whose header records a FOLDED length. */
            if (i < (512u << 10)) p[i] = (i % 65 == 64) ? '\n'
                                     : (uint8_t)"0123456789abcdef"[(i * 7 + (i >> 6)) % 16];
            else p[i] = (uint8_t)xr();
            break;
        default: p[i] = (uint8_t)xr(); break;
        }
    }
}

static uint32_t rd32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
/* Uncompressed offset where segment k starts, from the sub-block headers. */
static size_t uoff_of(const uint8_t *src, size_t n, const uint8_t *comp, size_t cl, uint32_t k) {
    (void)src; (void)n;
    uint32_t ns = rd32(comp + 12);
    if (k >= ns) return (size_t)-1;
    const uint8_t *tbl = comp + 16;
    const uint8_t *seg = tbl + (size_t)ns * 4;
    size_t u = 0;
    for (uint32_t i = 0; i < ns; i++) {
        if (i == k) return u;
        u += rd32(seg + 4);
        seg += rd32(tbl + (size_t)i * 4);
    }
    (void)cl;
    return (size_t)-1;
}

static int one(const uint8_t *src, size_t n, int kind, size_t *seg_blocks) {
    size_t cap = cpenc_max_compressed_size(n) + 64;
    uint8_t *comp = malloc(cap), *full = malloc(n), *part = malloc(n);
    if (!comp || !full || !part) return 1;
    size_t cl = cap;
    if (cpenc_compress(src, n, comp, &cl, 2) != 0) { printf("  compress failed\n"); return 1; }
    size_t dl = n;
    if (cpenc_decompress(comp, cl, full, &dl) != 0 || dl != n || memcmp(full, src, n)) {
        printf("  full decode mismatch\n"); return 1;
    }
    if (comp[3] == 0xFD) (*seg_blocks)++;

    size_t offs[64]; size_t nof = 0;
    offs[nof++] = 0;
    offs[nof++] = 1;
    offs[nof++] = n - 1;
    offs[nof++] = n / 2;
    offs[nof++] = (n / 2) + 1;
    for (size_t b = 4096; b < n && nof < 48; b += 4096) { offs[nof++] = b - 1; offs[nof++] = b; offs[nof++] = b + 1; }
    for (size_t b = 512u << 10; b < n && nof < 60; b += 512u << 10) { offs[nof++] = b - 1; offs[nof++] = b; offs[nof++] = b + 1; }

    static const size_t lens[] = {1, 512, 4096, 65536, 1u << 20};
    int bad = 0;
    for (size_t i = 0; i < nof; i++) {
        size_t off = offs[i];
        if (off >= n) continue;
        for (size_t li = 0; li < sizeof lens / sizeof *lens; li++) {
            size_t len = lens[li];
            if (len > n - off) len = n - off;
            if (!len) continue;
            memset(part, 0xCC, n);
            if (cpenc_decompress_range(comp, cl, part, len, n, off, len) != 0 ||
                memcmp(part, full + off, len) != 0) {
                printf("  range mismatch kind=%d n=%zu off=%zu len=%zu\n", kind, n, off, len);
                bad = 1;
            }
        }
        /* whole rest of the block, and the exact whole block */
        if (cpenc_decompress_range(comp, cl, part, n - off, n, off, n - off) != 0 ||
            memcmp(part, full + off, n - off) != 0) { printf("  tail mismatch\n"); bad = 1; }
    }
    if (cpenc_decompress_range(comp, cl, part, n, n, 0, n) != 0 || memcmp(part, full, n)) {
        printf("  whole-block range mismatch\n"); bad = 1;
    }
    /* Rejections: out of bounds, short destination, range past the end. */
    CHK(cpenc_decompress_range(comp, cl, part, n + 1, n, 0, n + 1) == -1, "past the end is refused");
    CHK(cpenc_decompress_range(comp, cl, part, 16, n, 0, 4096) == -1, "short destination is refused");
    CHK(cpenc_decompress_range(comp, cl, part, 1, n, n, 1) == -1, "offset at the end is refused");

    /* Corruption that a partial read must catch on its own — not via the
     * whole-block trailer, which a partial read never verifies. */
    if (!bad && cl > 40) {
        uint8_t *c2 = malloc(cl);
        memcpy(c2, comp, cl);
        c2[cl - 1] ^= 0xFF;
        CHK(cpenc_decompress_range(c2, cl, part, n, n, 0, n) != 0,
            "trailer corruption is caught by a whole-block range decode");
        c2[cl - 1] ^= 0xFF;
        c2[cl / 2] ^= 0xFF;
        {
            int r2 = cpenc_decompress_range(c2, cl, part, n, n, 0, n);
            CHK(r2 != 0 || memcmp(part, full, n) == 0,
                "mid-stream corruption is caught or lands on unused padding");
        }
        /* A slice elsewhere may legitimately still succeed: a partial read
         * verifies only the segments it covers.  The SEG case below proves
         * the flip is caught when it lands in the requested segment. */
        free(c2);
    }
    if (comp[3] == 0xFD && cl > 40) {
        /* A SEG block: flip one byte inside a middle segment's payload and
         * ask for that segment's own range.  The segment CRC must catch it. */
        size_t p0 = 12;
        uint32_t ns = rd32(comp + p0);
        const uint8_t *tbl = comp + p0 + 4;
        const uint8_t *seg = tbl + (size_t)ns * 4;
        uint32_t k = ns / 2;
        for (uint32_t i = 0; i < k; i++) seg += rd32(tbl + (size_t)i * 4);
        size_t segoff = (size_t)(seg - comp);
        size_t ul = uoff_of(src, n, comp, cl, k);     /* uncompressed offset */
        if (ul != (size_t)-1 && rd32(tbl + (size_t)k * 4) > 16 && segoff + 16 < cl) {
            uint8_t *c3 = malloc(cl);
            memcpy(c3, comp, cl);
            c3[segoff + 16] ^= 0xFF;                  /* payload, past the header */
            CHK(cpenc_decompress_range(c3, cl, part, 4096, n, ul, 4096) != 0,
                "a corrupted segment is caught by its own range read");
            free(c3);
        }
        /* Tamper the locator metadata instead: lengthen segment 0 so the
         * walk lands mid-segment-1.  Nothing in the per-segment CRCs covers
         * the length table, so this must be refused by the tiling check. */
        if (ns >= 2) {
            uint8_t *c4 = malloc(cl);
            memcpy(c4, comp, cl);
            uint32_t c0 = rd32(c4 + p0 + 4), c1 = rd32(c4 + p0 + 8);
            uint32_t nv = c0 + c1 + 1;
            memcpy(c4 + p0 + 4, &nv, 4);
            int rc = cpenc_decompress_range(c4, cl, part, 4096, n, 0, 4096);
            CHK(rc != 0, "a tampered length table is refused, not slid over");
            free(c4);

            /* The other half of the locator metadata: a single bit flipped in
             * a sub-block header's original_size.  Nothing covers that field,
             * so without the tiling check every later segment would slide by
             * one byte and a partial read would still return bytes. */
            uint8_t *c5 = malloc(cl);
            memcpy(c5, comp, cl);
            uint8_t *sh0 = c5 + p0 + 4 + (size_t)ns * 4;
            uint32_t u0 = rd32(sh0 + 4) + 1;
            memcpy(sh0 + 4, &u0, 4);
            CHK(cpenc_decompress_range(c5, cl, part, 4096, n, n - 4096, 4096) != 0,
                "a flipped sub-block length is refused, not slid over");
            free(c5);
        }
    }
    free(comp); free(full); free(part);
    return bad;
}

int main(void) {
    static const size_t sizes[] = {1u << 18, 1u << 20, 1u << 23};
    size_t seg_blocks = 0;
    int bad = 0;
    for (int kind = 0; kind < 5; kind++) {
        for (size_t s = 0; s < sizeof sizes / sizeof *sizes; s++) {
            size_t n = sizes[s];
            uint8_t *d = malloc(n);
            if (!d) return 1;
            fill(d, n, kind);
            bad |= one(d, n, kind, &seg_blocks);
            free(d);
        }
    }
    printf("=== cpenc_range_test: %d mismatch group(s), %zu SEG block(s) exercised, %d check failure(s) ===\n",
           bad, seg_blocks, failures);
    CHK(seg_blocks > 0, "at least one SEG block was exercised");
    return (bad || failures) ? 1 : 0;
}
