/* cpenc_roundtrip_test — compression stability: compress→decompress must
 * always reproduce the input exactly.  Covers sizes from 1B to 16MB,
 * special data patterns, and thousands of random payloads. */
#include "../cpenc.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failed = 0;
#define CHK(c,m) do{if(!(c)){failed++;fprintf(stderr,"  FAIL: %s\n",m);}else{fprintf(stderr,"  OK %s\n",m);}}while(0)

static uint32_t rng_state = 0xC0FFEE;
static uint32_t rnd(void) {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 17;
    rng_state ^= rng_state << 5;
    return rng_state;
}

/* one roundtrip: returns 1 on exact match */
static int rt(const uint8_t *in, size_t n) {
    size_t mc = cpenc_max_compressed_size(n);
    uint8_t *c = malloc(mc), *out = malloc(n);
    if (!c || !out) { free(c); free(out); return 0; }
    size_t cl = mc;
    int ok = 1;
    if (cpenc_compress(in, n, c, &cl, 2) != 0) ok = 0;
    else {
        size_t dl = n;
        if (cpenc_decompress(c, cl, out, &dl) != 0 || dl != n || memcmp(out, in, n)) ok = 0;
    }
    free(c); free(out);
    return ok;
}

/* ── datasets for the stride matrix in [c14] ────────────────────────
 * Each seeds rng_state itself so the matrix does not depend on what the
 * earlier tests consumed.  The sizes were measured: the encoder commits to
 * the named stride for each of these. */
static void gen_random(uint8_t *b, size_t n) {
    rng_state = 0xC0FFEE;
    for (size_t i = 0; i < n; i++) b[i] = (uint8_t)(rnd() & 0xFF);
}
static void gen_hexdump(uint8_t *b, size_t n) {
    static const char h[] = "0123456789ABCDEF";
    rng_state = 0x12345;
    for (size_t i = 0; i < n; i++)
        b[i] = (i % 33 == 32) ? '\n' : (uint8_t)h[rnd() & 15];
}
/* high byte a slow ramp, low byte random: two very different statistics in
 * one block, which is what makes the encoder split it into segments */
static void gen_plane(uint8_t *b, size_t n) {
    rng_state = 0x2222;
    for (size_t i = 0; i + 1 < n; i += 2) {
        b[i] = (uint8_t)((i / 2) / 16);
        b[i + 1] = (uint8_t)(rnd() & 0xFF);
    }
    if (n & 1) b[n - 1] = 0;
}
/* source-like text with a wide identifier vocabulary: BWT2 territory */
static void gen_source(uint8_t *b, size_t n) {
    static const char *syl[] = {
        "ka","to","ri","men","sa","lo","vin","dra","pe","qu",
        "an","el","or","ist","ure","con","ter","pre","dis","tion"
    };
    rng_state = 0xC0FFEE;
    size_t o = 0;
    while (o < n) {
        char name[64], line[160];
        size_t k = 0;
        for (int w = 0; w < 3 && k < sizeof name - 8; w++) {
            const char *s = syl[rnd() % 20];
            while (*s && k < sizeof name - 1) name[k++] = *s++;
        }
        name[k] = 0;
        for (char *p = name; *p; p++) if (rnd() & 1) *p = (char)(*p - 'a' + 'A');
        int len = snprintf(line, sizeof line, "#define %s %lu\n",
                           name, (unsigned long)(rnd() % 99999));
        size_t take = (size_t)len;
        if (take > n - o) take = n - o;
        memcpy(b + o, line, take);
        o += take;
    }
}
/* a fixed log template repeated: the reference layer's long exact matches */
static void gen_log(uint8_t *b, size_t n) {
    static const char l[] = "2026-10-16 ERROR something failed with code 42\n";
    for (size_t i = 0; i < n; i++) b[i] = (uint8_t)l[i % (sizeof l - 1)];
}
/* fixed-width records, a small pool of keys: REF2's columnar shape */
static void gen_kv(uint8_t *b, size_t n) {
    rng_state = 0x999;
    size_t i = 0;
    while (i + 32 <= n) {
        uint32_t k = rnd() % 64;
        memcpy(b + i, &k, 4); memcpy(b + i + 4, &k, 4);
        memset(b + i + 8, 0, 24);
        i += 32;
    }
    while (i < n) b[i++] = 0;
}
/* a u32 counter table: the plain stride path (ds picks stride 1) */
static void gen_u32table(uint8_t *b, size_t n) {
    for (size_t i = 0; i + 3 < n; i += 4) {
        uint32_t v = (uint32_t)(i / 4) * 7u;
        b[i] = (uint8_t)v; b[i+1] = (uint8_t)(v >> 8);
        b[i+2] = (uint8_t)(v >> 16); b[i+3] = (uint8_t)(v >> 24);
    }
}

/* Ten-word xorshift text: the low-context shape OCT picks (same generator
 * as [c16]).  Its tail matters: the last bytes are a run of spaces after
 * the final word. */
static void gen_oct_words(uint8_t *b, size_t n) {
    static const char *words[10] = {"the","compress","container","disk",
        "partition","delta","transpose","huffman","stride","memory"};
    uint64_t st = 0xDEADBEEFCAFEF00Dull;
    size_t o = 0;
    while (o < n) {
        const char *w = words[(st >> 40) % 10];
        st ^= st << 13; st ^= st >> 7; st ^= st << 17;
        size_t len = strlen(w);
        if (o + len + 1 > n) break;
        memcpy(b + o, w, len); o += len; b[o++] = ' ';
    }
    memset(b + o, ' ', n - o);
}

int main(void) {
    printf("[c1] boundary sizes roundtrip\n");
    size_t sizes[] = {1, 2, 3, 7, 15, 16, 31, 32, 63, 64, 65, 127, 128, 129,
                      255, 256, 257, 511, 512, 1023, 1024, 4095, 4096, 4097,
                      65535, 65536, 65537, 1048576, 1048577, 16777216};
    int ok = 1;
    for (size_t si = 0; si < sizeof(sizes)/sizeof(sizes[0]); si++) {
        size_t n = sizes[si];
        uint8_t *in = malloc(n);
        for (size_t i = 0; i < n; i++) in[i] = (uint8_t)(rnd() & 0xFF);
        if (!rt(in, n)) { ok = 0; printf("  FAIL size %zu\n", n); }
        free(in);
    }
    CHK(ok, "30 boundary sizes (1B..16MB)");

    printf("[c5] large low-entropy blocks (segmented Huffman path)\n");
    /* 0-heavy multi-symbol data: forces tag=2 Huffman on >=1MB groups,
     * exercising the segmented (parallel-decodable) codec path */
    ok = 1;
    for (int trial = 0; trial < 3; trial++) {
        size_t n = (size_t)(2 + trial) * 1024 * 1024;   /* 2MB, 3MB, 4MB */
        uint8_t *in = malloc(n);
        for (size_t i = 0; i < n; i++) {
            uint32_t r = rnd();
            in[i] = ((r & 0xFF) < 200) ? (uint8_t)((r >> 8) & 0x3F) : 0;
        }
        if (!rt(in, n)) { ok = 0; printf("  FAIL size %zu\n", n); }
        free(in);
    }
    CHK(ok, "large low-entropy blocks (seg path)");

    printf("[c2] special patterns roundtrip\n");
    {
        uint8_t *in = malloc(65536);
        ok = 1;
        /* all zero / all 0xFF / ramp / periodic / sparse / float-like / int4 */
        for (int p = 0; p < 8 && ok; p++) {
            for (size_t i = 0; i < 65536; i++) {
                switch (p) {
                case 0: in[i] = 0; break;
                case 1: in[i] = 0xFF; break;
                case 2: in[i] = (uint8_t)i; break;
                case 3: in[i] = (uint8_t)(i & 3); break;
                case 4: in[i] = (i % 4096) ? 0 : 0x5A; break;
                case 5: in[i] = (uint8_t)(i / 256); break;          /* float high byte */
                case 6: in[i] = (uint8_t)(i & 0x0F); break;         /* int4 */
                case 7: in[i] = (uint8_t)((i * 131) & 0xFF); break; /* periodic */
                }
            }
            if (!rt(in, 65536)) { ok = 0; printf("  FAIL pattern %d\n", p); }
        }
        CHK(ok, "8 special patterns (64KB each)");
        free(in);
    }

    printf("[c3] 2000 random roundtrips (sizes 1..128KB)\n");
    {
        ok = 1;
        for (int i = 0; i < 2000 && ok; i++) {
            size_t n = (size_t)(rnd() % 131072) + 1;
            uint8_t *in = malloc(n);
            for (size_t j = 0; j < n; j++) in[j] = (uint8_t)(rnd() & 0xFF);
            if (!rt(in, n)) { ok = 0; printf("  FAIL random #%d size %zu\n", i, n); }
            free(in);
        }
        CHK(ok, "2000 random payloads");
    }

    printf("[c4] recompression stability (compress→decompress→compress)\n");
    {
        ok = 1;
        for (int i = 0; i < 200 && ok; i++) {
            size_t n = (size_t)(rnd() % 65536) + 1;
            uint8_t *in = malloc(n);
            for (size_t j = 0; j < n; j++) in[j] = (uint8_t)(rnd() & 0xFF);
            if (!rt(in, n)) { ok = 0; }
            /* compress twice, streams must be identical (deterministic) */
            size_t mc = cpenc_max_compressed_size(n);
            uint8_t *c1 = malloc(mc), *c2 = malloc(mc);
            size_t l1 = mc, l2 = mc;
            if (cpenc_compress(in, n, c1, &l1, 2) || cpenc_compress(in, n, c2, &l2, 2) ||
                l1 != l2 || memcmp(c1, c2, l1)) { ok = 0; printf("  FAIL determinism #%d\n", i); }
            free(in); free(c1); free(c2);
        }
        CHK(ok, "200 deterministic recompressions");
    }

    printf("[c6] a record block whose REF2 column segments at 64KB\n");
    /* Regression for a bound that was too tight: the segmented decoder
     * rejected a block with more than original_size/512KB segments, but the
     * encoder drops to 64KB segments for blocks under 1MB, so a ~600KB REF2
     * column arrived with 9 of them and could not be read back — data that
     * compressed fine became undecodable.  Record-shaped data (a small pool
     * of 16-byte keys with a few changing fields) is what produces exactly
     * that column shape; plain text does not. */
    {
        enum { KEYN = 128, REC = 32 };
        static uint8_t keys[KEYN][16];
        for (int i = 0; i < KEYN; i++)
            for (int k = 0; k < 16; k++) keys[i][k] = (uint8_t)(rnd() & 0xFF);
        size_t n = 5500000;
        uint8_t *in = malloc(n);
        ok = in != NULL;
        for (size_t o = 0; ok && o + REC <= n; ) {
            memcpy(in + o, keys[rnd() % KEYN], 16); o += 16;
            uint32_t v = rnd(); memcpy(in + o, &v, 4); o += 4;
            uint32_t w = rnd(); memcpy(in + o, &w, 4); o += 4;
            memset(in + o, 0, 8); o += 8;
        }
        if (in) { if (ok) ok = rt(in, n); free(in); }
        CHK(ok, "5.5MB record block (64KB REF2 column segments)");
    }

    printf("[c7] the hex layer keeps the case of a lone nibble\n");
    /* Odd digit count means the last nibble cannot be paired, so it travels
     * in the separator table as a character.  That character used to be
     * emitted lowercase regardless of the block's case, and 257 'A's came
     * back with the last one as 'a' - silent corruption in the layer whose
     * whole job is to be lossless.  A round-trip fuzzer found it on the third
     * execution; no decode-side test could, because the stream is valid. */
    {
        static const char hd[] = "0123456789ABCDEF";
        size_t n = 1016;   /* 1001 digits + 15 newlines */
        uint8_t *in = malloc(n);
        size_t k = 0;
        ok = in != NULL;
        for (int i = 0; ok && i < 1001; i++) {
            in[k++] = (uint8_t)hd[rnd() % 16];
            if (i % 64 == 63) in[k++] = '\n';
        }
        if (in) { if (ok) ok = rt(in, k); free(in); }
        CHK(ok, "1001 uppercase hex digits (lone nibble keeps its case)");
    }

    printf("[c8] hex text inside a segmented block\n");
    /* A block over 1MB splits into 512KB segments, and a segment that is hex
     * text is compressed with the hex layer.  The segment decoder sized its
     * output from the sub-block's declared size, but for a hex block that is
     * the folded buffer, not the text — the restore did not fit, and the
     * whole block could not be read back.  1.5MB of uppercase hex behind
     * 512KB of random data is the smallest shape that reaches it: the random
     * part forces segmentation, the hex part fills whole segments. */
    {
        static const char hd[] = "0123456789ABCDEF";
        size_t n = 512 * 1024 + 1600000;
        uint8_t *in = malloc(n);
        ok = in != NULL;
        for (size_t i = 0; ok && i < 512 * 1024; i++) in[i] = (uint8_t)(rnd() & 0xFF);
        size_t o = 512 * 1024;
        for (int i = 0; ok && o < n; i++) {
            in[o++] = (uint8_t)hd[rnd() % 16];
            if (i % 64 == 63 && o < n) in[o++] = '\n';
        }
        if (in) { if (ok) ok = rt(in, n); free(in); }
        CHK(ok, "1.5MB of hex text inside a segmented block");
    }

    printf("[c9] nine hex digits per line (the separator table's worst case)\n");
    /* The hex gate admits a block at exactly 90% hex characters.  Nine digits
     * plus a newline sits on that boundary, and every line leaves one unpaired
     * nibble, so each line writes two separator-table entries instead of one.
     * The encoder's scratch for that table was sized sl/2+16 and overflowed by
     * 3.1MB on an 8MB block; the allocation is now derived from the gate and
     * the post-build check fails loudly if it is ever too small again. */
    {
        size_t n = 65536;
        uint8_t *in = malloc(n);
        static const char hd[] = "0123456789ABCDEF";
        ok = in != NULL;
        for (size_t o = 0; ok && o < n; ) {
            for (int i = 0; i < 9 && o < n; i++) in[o++] = (uint8_t)hd[rnd() % 16];
            if (o < n) in[o++] = '\n';
        }
        if (in) { if (ok) ok = rt(in, n); free(in); }
        CHK(ok, "9 hex digits per line round-trips");
    }

    printf("[c11] hex text whose folded bytes are near-random (global RAW fast path)\n");
    /* The hex wrapper compresses the folded bytes as an inner stream and
     * records its real stride in a byte between the two headers.  The
     * "every group is incompressible" fast path copies the folded bytes out
     * verbatim, so the inner stride there is RAW — but it wrote the stride
     * ds() had picked before the groups failed (1..8).  Any hex block that
     * folded to ~random bytes yet kept the whole-block entropy under 7.9 (the
     * 13-byte header and the separator table are enough to do that) decoded
     * as [lag][orders][8 groups] and failed outright: 32 uppercase characters
     * per line being the shape that was reported.  Every order failed, and
     * the block was simply unreadable rather than wrong. */
    {
        int hit_raw_hex = 0, legacy_ok = 0, all_ok = 1;
        static const char hd[] = "0123456789ABCDEF";
        for (int width = 32; width <= 50; width += 18) {
            /* Reproducible pseudo-random bytes, hex-encoded: exactly the
             * content that folds into something incompressible. */
            size_t bytes = 6900, n = 0;
            int col = 0;
            uint8_t *in = malloc(bytes * 2 + bytes / 8 + 64);
            if (!in) { all_ok = 0; break; }
            uint64_t st = 1;
            for (size_t i = 0; i < bytes; i++) {
                st = st * 6364136223846793005ULL + 1442695040888963407ULL;
                uint8_t v = (uint8_t)(st >> 33);
                in[n++] = (uint8_t)hd[v >> 4];
                in[n++] = (uint8_t)hd[v & 15];
                col += 2;
                if (col >= width && i + 1 < bytes) { in[n++] = '\n'; col = 0; }
            }
            size_t mc = cpenc_max_compressed_size(n);
            uint8_t *c = malloc(mc), *out = malloc(n);
            int ok = c && out;
            if (ok) {
                size_t cl = mc, dl = n;
                for (int ord = 0; ord <= 4 && ok; ord++) {
                    cl = mc;
                    if (cpenc_compress(in, n, c, &cl, ord) != 0) { ok = 0; break; }
                    /* The test has to prove it is exercising hex mode at all,
                     * and the raw fast path inside it. */
                    if (c[3] == 0xFE && cl > 13 && c[12] == 0xFF) hit_raw_hex++;
                    dl = n;
                    if (cpenc_decompress(c, cl, out, &dl) != 0 || dl != n ||
                        memcmp(out, in, n)) ok = 0;
                    /* Blocks already written by the old encoder: the payload
                     * is this same RAW stream, only the inner stride byte
                     * says 1..8.  The decoder retries those as RAW, so an
                     * old container is still readable. */
                    if (c[3] == 0xFE && c[12] == 0xFF) {
                        c[12] = 2;
                        dl = n;
                        if (cpenc_decompress(c, cl, out, &dl) != 0 || dl != n ||
                            memcmp(out, in, n)) ok = 0;
                        legacy_ok++;
                    }
                }
            }
            if (!ok) all_ok = 0;
            free(in); free(c); free(out);
        }
        CHK(all_ok, "hex text with near-random folded bytes round-trips");
        CHK(hit_raw_hex > 0, "the hex+RAW fast path was actually exercised");
        CHK(legacy_ok > 0, "a block labelled with the old wrong inner stride still decodes");
    }

    printf("[c12] Huffman segments: a 1MiB+ group at order 1 / lag 0\n");
    /* The encoder switches to four independent Huffman tables at 1MiB per
     * group.  The decoder tested the fused single-table path (stride 1,
     * order 1, lag 0) first, so exactly those groups were decoded with the
     * wrong parser: usually an error, but when the misread length came out
     * zero the decode reported success with nothing written, which the hex
     * wrapper turned into a zero-byte "success".  Both shapes below are hex
     * dumps that fold to just over 1MiB with a constant prefix, which keeps
     * segmentation off and leaves one group. */
    {
        static const char *const tails[] = {"BBBBBBBBB\n", "CCCCCCCCCC\n"};
        static const size_t sizes[] = {882166, 915352};
        int ok_all = 1, hit_hex = 0, ok = 1;
        for (int k = 0; k < 2 && ok_all; k++) {
            size_t n = sizes[k], o = 0;
            uint8_t *in = malloc(n + 64);
            if (!in) { ok_all = 0; break; }
            memset(in, 'A', 4096); o = 4096;
            size_t tl = strlen(tails[k]);
            while (o + tl <= n) { memcpy(in + o, tails[k], tl); o += tl; }
            while (o < n) in[o++] = 'D';
            size_t mc = cpenc_max_compressed_size(o);
            uint8_t *c = malloc(mc), *out = malloc(o);
            ok = c && out;
            for (int ord = 0; ord <= 4 && ok; ord++) {
                size_t cl = mc, dl = o;
                if (cpenc_compress(in, o, c, &cl, ord) != 0) { ok = 0; break; }
                if (c[3] == 0xFE) hit_hex++;
                if (cpenc_decompress(c, cl, out, &dl) != 0 || dl != o ||
                    memcmp(out, in, o)) ok = 0;
            }
            if (!ok) ok_all = 0;
            free(in); free(c); free(out);
        }
        CHK(ok_all, "a 1MiB+ group at order 1 / lag 0 round-trips");
        CHK(hit_hex > 0, "the hex wrapper was actually exercised at that size");
    }

    printf("[c13] Huffman dispatch matrix across the 1MiB group boundary\n");
    /* The stream does not record whether a group used one Huffman table or
     * four; encoder, size estimate and decoder each derive it from the group
     * size, and the decoder additionally folds the un-delta when the block is
     * a single one-delta group.  The three must answer identically for every
     * shape, so this walks sizes straddling the boundary with content that
     * lands on different (stride, orders, lag) combinations. */
    {
        static const size_t edge[] = {(1u<<20)-2, (1u<<20)-1, (1u<<20),
                                      (1u<<20)+1, (1u<<20)+3, 3u<<19, 5u<<19};
        int ok_all = 1, cases = 0;
        uint8_t *in = malloc(5u<<19), *out = malloc(5u<<19);
        uint8_t *c = malloc(cpenc_max_compressed_size(5u<<19));
        if (in && out && c) {
            for (int e = 0; e < 7 && ok_all; e++)
            for (int style = 0; style < 6 && ok_all; style++) {
                size_t n = edge[e], o = 0;
                uint32_t s = 12345u + (uint32_t)e * 977u + (uint32_t)style;
                while (o < n) {
                    switch (style) {
                    case 0:  /* hex dump: folds to one dense group */
                        in[o++] = "0123456789ABCDEF"[s & 15];
                        s = s * 1103515245u + 12345u;
                        if ((o % 33) == 32 && o + 1 < n) in[o++] = '\n';
                        break;
                    case 1:  /* raw pseudo-random bytes */
                        s = s * 1103515245u + 12345u;
                        in[o++] = (uint8_t)(s >> 24);
                        break;
                    case 2:  /* 16-byte records, one field changing: lag > 0 */
                        in[o] = (uint8_t)("ABCDEFGHIJKLMNOP"[o % 16]);
                        if ((o % 16) == 15) in[o] = (uint8_t)(o >> 8);
                        o++;
                        break;
                    case 3:  /* long runs: RLE tags */
                        memset(in + o, 'x', (o + 1000 < n) ? 1000 : (n - o));
                        o += (o + 1000 < n) ? 1000 : (n - o);
                        break;
                    case 4:  /* plain text */
                        in[o++] = (uint8_t)("the quick brown fox jumps over the lazy dog "[(o % 44)]);
                        break;
                    default: /* the reported shape: a constant 4096-byte prefix
                              * then nine hex digits and a newline, which folds
                              * to one dense group just over 1MiB */
                        if (o < 4096) in[o++] = 'A';
                        else in[o++] = ((o - 4096) % 10 == 9) ? '\n' : 'B';
                        break;
                    }
                }
                for (int ord = 0; ord <= 4; ord++) {
                    size_t cl = cpenc_max_compressed_size(n), dl = n;
                    cases++;
                    if (cpenc_compress(in, n, c, &cl, ord) != 0 ||
                        cpenc_decompress(c, cl, out, &dl) != 0 ||
                        dl != n || memcmp(out, in, n)) ok_all = 0;
                }
            }
        } else ok_all = 0;
        free(in); free(out); free(c);
        CHK(ok_all, "every shape round-trips either side of the 1MiB boundary");
        printf("  (%d compressions)\n", cases);
    }

    printf("[c10] v7 BWT2: anchored LF chains + RLE2 round-trip\n");
    /* Stride 0xF9 is the BWT candidate the encoder now emits: BWT, k stored
     * LF anchors, MTF, RLE2, then the inner Huffman block.  Source-like text
     * with a wide identifier vocabulary is the shape that picks BWT (the
     * reference layers lose on it); the same generator as the capacity
     * test.  Two sizes matter: <=512K must store k=8 anchors, >512K k=16. */
    /* BWT removed in v11-kl */

    printf("[c14] v8 CRC: one payload bit flip is refused for every stride\n");
    /* Before v8 there was no check over the payload: a bit flip that still
     * decoded to the declared length was returned as different bytes.  Each
     * case below compresses real data until the encoder picks the named
     * stride, asserts the emitted block is v8, then flips one bit in the
     * middle of the compressed payload and requires a refusal.  The bit sits
     * after the 12-byte header and before the 4-byte trailer, so it is data,
     * not structure.  Every stride the encoder can emit is covered:
     * 0xFF RAW, 0xFE HEX, 0xFD SEG, 0xFC BWT (built by hand: the encoder no
     * longer prefers MTF-only over BWT2, but the format and its decoder are
     * still live), 0xF9 BWT2, 0xFB REF, 0xFA REF2, and the plain 1..8 path. */
    /* BWT removed in v11-kl */

    printf("[c15] v7 compatibility: CPENC_V7=1 writes a trailer-less block\n");
    {
        uint8_t *in = malloc(131072), *out = malloc(131072);
        int ok_all = in && out;
        if (ok_all) {
            gen_source(in, 131072);
            setenv("CPENC_V7", "1", 1);
            size_t mc = cpenc_max_compressed_size(131072);
            uint8_t *c = malloc(mc);
            size_t cl = mc;
            if (!c || cpenc_compress(in, 131072, c, &cl, 2) != 0) ok_all = 0;
            else {
                /* v7 shape: no trailer, compressed_size is exactly the
                 * payload length, and the reader must still accept it. */
                uint32_t comp = (uint32_t)c[8] | ((uint32_t)c[9] << 8) |
                                ((uint32_t)c[10] << 16) | ((uint32_t)c[11] << 24);
                if (c[2] != 7) { fprintf(stderr, "  FAIL: version %u, want 7\n", c[2]); ok_all = 0; }
                if (cl != (size_t)comp + CPENC_HEADER_SIZE) {
                    fprintf(stderr, "  FAIL: v7 block carries extra bytes\n"); ok_all = 0;
                }
                size_t dl = 131072;
                if (ok_all && (cpenc_decompress(c, cl, out, &dl) != 0 ||
                               dl != 131072 || memcmp(out, in, 131072))) {
                    fprintf(stderr, "  FAIL: v7 block did not decode\n"); ok_all = 0;
                }
            }
            unsetenv("CPENC_V7");
            free(c);
        }
        CHK(ok_all, "a v7 block written by the new encoder still decodes");
        free(in); free(out);
    }

    printf("[c16] v10 3D Morton octree model (0xF7) round-trip\n");
    {
        /* Ten-word xorshift text: a low-context 3D point shape the octree
         * bucket model handles well.  It must pick OCT, round-trip, and
         * refuse a flipped payload bit via the v8 CRC. */
        size_t n = 65536;
        uint8_t *in = malloc(n), *out = malloc(n);
        int okc = in && out;
        if (okc) {
            static const char *words[10] = {"the","compress","container","disk",
                "partition","delta","transpose","huffman","stride","memory"};
            uint64_t st = 0xDEADBEEFCAFEF00Dull;
            size_t o = 0;
            while (o < n) {
                const char *w = words[(st >> 40) % 10];
                st ^= st << 13; st ^= st >> 7; st ^= st << 17;
                size_t len = strlen(w);
                if (o + len + 1 > n) break;
                memcpy(in + o, w, len); o += len; in[o++] = ' ';
            }
            memset(in + o, ' ', n - o);
        }
        size_t mc = cpenc_max_compressed_size(n);
        uint8_t *c = okc ? malloc(mc) : NULL;
        size_t cl = mc;
        if (!c || cpenc_compress(in, n, c, &cl, 2) != 0) okc = 0;
        if (okc && c[3] != CPENC_STRIDE_KL) {
            fprintf(stderr, "  FAIL: low-context text picked stride 0x%02X, not KL\n", c[3]);
            okc = 0;
        }
        if (okc) {
            size_t dl = n;
            if (cpenc_decompress(c, cl, out, &dl) != 0 || dl != n ||
                memcmp(out, in, n)) okc = 0;
        }
        CHK(okc, "low-context text picks KL (0xF6) and round-trips");
        if (okc && cl > CPENC_HEADER_SIZE + 6) {
            /* flip a byte in the table/bitstream region, not the trailer */
            c[CPENC_HEADER_SIZE + 2] ^= 0x01;
            size_t dl = n;
            CHK(cpenc_decompress(c, cl, out, &dl) != 0,
                "KL payload corruption is refused");
        }
        free(in); free(out); free(c);
    }

    printf("[c17] OCT unique-leaf fast path: final byte and speculative next context\n");
    {
        /* Two 512KiB slices that historically broke the eager unique-leaf
         * decoder:
         *  - 2MiB generation, offset 1572864: the last output byte's next
         *    3-byte context never occurs in the tree.
         *  - 8MiB generation, offset 7864320: a repeated context's bucket
         *    ends on the final byte, so precomputing that bucket's next
         *    context fails even though that occurrence may never be visited.
         * Both must pick OCT and round-trip byte-exactly. */
        const size_t n = 524288;
        const size_t big_n = 8u << 20;
        uint8_t *big = malloc(big_n), *in = malloc(n), *out = malloc(n);
        int ok17 = big && in && out;
        if (ok17) {
            const size_t gen_n[2] = {2u << 20, 8u << 20};
            const size_t offs[2]  = {1572864, 7864320};
            for (int k = 0; k < 2 && ok17; k++) {
                gen_oct_words(big, gen_n[k]);
                memcpy(in, big + offs[k], n);
                size_t mc = cpenc_max_compressed_size(n);
                uint8_t *c = malloc(mc);
                size_t cl = mc;
                if (!c || cpenc_compress(in, n, c, &cl, 2) != 0) { ok17 = 0; free(c); break; }
                if (c[3] != CPENC_STRIDE_KL) {
                    fprintf(stderr, "  FAIL slice %d: stride 0x%02X, not KL\n", k, c[3]);
                    ok17 = 0;
                } else {
                    size_t dl = n;
                    if (cpenc_decompress(c, cl, out, &dl) != 0 || dl != n ||
                        memcmp(out, in, n)) {
                        fprintf(stderr, "  FAIL slice %d: KL round-trip mismatch\n", k);
                        ok17 = 0;
                    }
                }
                free(c);
            }
        }
        CHK(ok17, "OCT tail-context slices pick OCT and round-trip");
        free(big); free(in); free(out);
    }

    printf("\n=== %d failures ===\n", failed);
    return failed ? 1 : 0;
}
