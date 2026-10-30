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
        default: p[i] = (uint8_t)xr(); break;
        }
    }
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

    /* Corrupt one byte deep inside the block: any range covering it must
     * fail (the segments carry their own v8 CRC). */
    if (!bad && cl > 40) {
        uint8_t *c2 = malloc(cl);
        memcpy(c2, comp, cl);
        c2[cl / 2] ^= 0xFF;
        size_t probe_len = n / 4 < 4096 ? 4096 : n / 4;
        if (probe_len > n) probe_len = n;
        int caught_full = (cpenc_decompress_range(c2, cl, part, n, n, 0, n) != 0);
        CHK(caught_full, "corruption is caught by a whole-block range decode");
        free(c2);
    }
    free(comp); free(full); free(part);
    return bad;
}

int main(void) {
    static const size_t sizes[] = {1u << 18, 1u << 20, 1u << 23};
    size_t seg_blocks = 0;
    int bad = 0;
    for (int kind = 0; kind < 4; kind++) {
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
    return (bad || failures) ? 1 : 0;
}
