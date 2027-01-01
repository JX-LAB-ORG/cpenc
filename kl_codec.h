#ifndef KL_CODEC_H
#define KL_CODEC_H

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#if defined(__SSE2__)
#include <immintrin.h>
#endif

/* =====================================================================
 * Kraken-Lite (CPENC_STRIDE_KL = 0xF6)
 *   - 3-Rep LZ (min=3, full 512 KiB window)
 *   - Sub-log2 offset buckets (38 buckets, 1-bit mantissa) + raw obits
 *   - 4-way branchless 11-bit Canonical Huffman (4 KB L1 LUT)
 *   - Encoders: level 0 = Tag-s1 (32KB L1), level 1 = R8-Greedy (256KB L2)
 *   - Decoder: ZERO hash/context table, 100% bounds-checked & fuzz-safe
 * ===================================================================== */

#define KL_OC_MAX 38
#define KL_HMAX   11
#define KL_HLUT   (1u << KL_HMAX)

static uint32_t kl_oc_base[KL_OC_MAX];
static uint8_t  kl_oc_bits[KL_OC_MAX];
static uint32_t kl_oc_mask[KL_OC_MAX];
static uint16_t kl_rev11[KL_HLUT];
static int      kl_tables_ready = 0;

static void kl_init_tables(void) {
    if (kl_tables_ready) return;
    for (int oc = 0; oc < KL_OC_MAX; oc++) {
        if (oc < 4) {
            kl_oc_base[oc] = (uint32_t)(oc + 1);
            kl_oc_bits[oc] = 0;
            kl_oc_mask[oc] = 0;
        } else {
            int nb = (oc - 2) >> 1;
            kl_oc_base[oc] = ((2u | (uint32_t)(oc & 1)) << nb) + 1u;
            kl_oc_bits[oc] = (uint8_t)nb;
            kl_oc_mask[oc] = (1u << nb) - 1u;
        }
    }
    for (uint32_t x = 0; x < KL_HLUT; x++) {
        uint32_t r = 0, v = x;
        for (int i = 0; i < KL_HMAX; i++) { r = (r << 1) | (v & 1); v >>= 1; }
        kl_rev11[x] = (uint16_t)r;
    }
    kl_tables_ready = 1;
}

static inline void kl_st32le(uint8_t *p, uint32_t v) {
    memcpy(p, &v, 4);
}
static inline uint32_t kl_ld32le(const uint8_t *p) {
    uint32_t v; memcpy(&v, p, 4); return v;
}

static inline int kl_off_to_oc(uint32_t off) {
    uint32_t d = off - 1u;
    if (d < 4u) return (int)d;
    int hb = 31 - __builtin_clz(d);
    return (hb << 1) + (int)((d >> (hb - 1)) & 1u);
}

static inline size_t kl_match_len(const uint8_t *a, const uint8_t *b, size_t maxl) {
    size_t l = 0;
    while (l + 8 <= maxl) {
        uint64_t va, vb;
        memcpy(&va, a + l, 8);
        memcpy(&vb, b + l, 8);
        uint64_t d = va ^ vb;
        if (d) return l + (size_t)(__builtin_ctzll(d) >> 3);
        l += 8;
    }
    while (l < maxl && a[l] == b[l]) l++;
    return l;
}

static inline void kl_wild_copy16(uint8_t *dst, const uint8_t *src, size_t len) {
    size_t k = 0;
#if defined(__SSE2__)
    do {
        __m128i v = _mm_loadu_si128((const __m128i *)(src + k));
        _mm_storeu_si128((__m128i *)(dst + k), v);
        k += 16;
    } while (k < len);
#else
    do {
        uint64_t v0, v1;
        memcpy(&v0, src + k, 8); memcpy(&v1, src + k + 8, 8);
        memcpy(dst + k, &v0, 8); memcpy(dst + k + 8, &v1, 8);
        k += 16;
    } while (k < len);
#endif
}

/* Wide SIMD wild-copy: caller guarantees avail = (dend - dst) >= len + stride
 * and non-overlapping stride (off >= stride). Zero OOB writes. */
static inline void kl_wild_copy_wide(uint8_t *dst, const uint8_t *src, size_t len,
                                     size_t off, size_t avail) {
#if defined(__AVX512F__)
    if (off >= 64 && avail >= len + 64) {
        size_t k = 0;
        do {
            __m512i v = _mm512_loadu_si512((const void *)(src + k));
            _mm512_storeu_si512((void *)(dst + k), v);
            k += 64;
        } while (k < len);
        return;
    }
#endif
#if defined(__AVX2__)
    if (off >= 32 && avail >= len + 32) {
        size_t k = 0;
        do {
            __m256i v = _mm256_loadu_si256((const __m256i *)(src + k));
            _mm256_storeu_si256((__m256i *)(dst + k), v);
            k += 32;
        } while (k < len);
        return;
    }
#endif
    (void)off; (void)avail;
    kl_wild_copy16(dst, src, len);
}

/* ---------- Fast Binary-Heap Canonical Huffman ---------- */
typedef struct { uint32_t freq; uint16_t idx; } KlHeapItem;

static inline void kl_heap_push(KlHeapItem *h, int *hs, KlHeapItem x) {
    int i = (*hs)++;
    while (i > 0) {
        int p = (i - 1) >> 1;
        if (h[p].freq <= x.freq) break;
        h[i] = h[p]; i = p;
    }
    h[i] = x;
}

static inline KlHeapItem kl_heap_pop(KlHeapItem *h, int *hs) {
    KlHeapItem top = h[0], last = h[--(*hs)];
    int i = 0, n = *hs;
    while (1) {
        int l = (i << 1) + 1; if (l >= n) break;
        int r = l + 1;
        int c = (r < n && h[r].freq < h[l].freq) ? r : l;
        if (last.freq <= h[c].freq) break;
        h[i] = h[c]; i = c;
    }
    h[i] = last;
    return top;
}

static void kl_build_huff_lens(const uint32_t freq[256], uint8_t lens[256], int max_sym) {
    memset(lens, 0, (size_t)(max_sym + 1));
    int active[256], na = 0;
    for (int i = 0; i <= max_sym; i++) if (freq[i]) active[na++] = i;
    if (na == 0) return;
    if (na == 1) { lens[active[0]] = 1; return; }
    uint32_t f[256];
    for (int i = 0; i < na; i++) f[active[i]] = freq[active[i]];
    for (int attempt = 0; attempt < 24; attempt++) {
        uint16_t parent[512]; uint8_t depth[512]; KlHeapItem heap[256]; int hs = 0;
        for (int i = 0; i < na; i++) {
            int s = active[i];
            kl_heap_push(heap, &hs, (KlHeapItem){ f[s], (uint16_t)s });
        }
        int nn = 256;
        while (hs > 1) {
            KlHeapItem a = kl_heap_pop(heap, &hs), b = kl_heap_pop(heap, &hs);
            parent[a.idx] = (uint16_t)nn; parent[b.idx] = (uint16_t)nn;
            kl_heap_push(heap, &hs, (KlHeapItem){ a.freq + b.freq, (uint16_t)nn });
            nn++;
        }
        depth[nn - 1] = 0;
        for (int u = nn - 2; u >= 256; u--) depth[u] = depth[parent[u]] + 1;
        int maxd = 0;
        for (int i = 0; i < na; i++) {
            int s = active[i];
            uint8_t d = depth[parent[s]] + 1;
            lens[s] = d;
            if (d > maxd) maxd = d;
        }
        if (maxd <= KL_HMAX) return;
        for (int i = 0; i < na; i++) {
            int s = active[i];
            f[s] = (f[s] + 1) >> 1;
            if (f[s] == 0) f[s] = 1;
        }
    }
}

static int kl_build_huff_dec_lut(const uint8_t lens[256], uint16_t lut[KL_HLUT], int max_sym) {
    int bl_cnt[KL_HMAX + 1] = {0};
    int active = 0;
    for (int i = 0; i <= max_sym; i++) {
        uint8_t l = lens[i];
        if (l > KL_HMAX) return -1;
        if (l) { bl_cnt[l]++; active++; }
    }
    if (active == 0) return -1;
    /* Kraft inequality check (allow single-symbol l=1 tree) */
    uint32_t kraft = 0;
    for (int b = 1; b <= KL_HMAX; b++) kraft += (uint32_t)bl_cnt[b] << (KL_HMAX - b);
    if (kraft > KL_HLUT || (active > 1 && kraft != KL_HLUT)) return -1;

    uint16_t next_code[KL_HMAX + 1]; uint16_t c = 0;
    for (int b = 1; b <= KL_HMAX; b++) {
        c = (uint16_t)((c + bl_cnt[b - 1]) << 1);
        next_code[b] = c;
    }
    if (active == 1) {
        /* Fill entire LUT with single symbol */
        int sym = 0;
        for (int i = 0; i <= max_sym; i++) if (lens[i]) { sym = i; break; }
        uint16_t entry = (uint16_t)((1u << 8) | (uint16_t)sym);
        for (uint32_t k = 0; k < KL_HLUT; k++) lut[k] = entry;
        return 0;
    }
    for (int s = 0; s <= max_sym; s++) {
        int l = lens[s];
        if (!l) continue;
        uint16_t rc = kl_rev11[next_code[l]++] >> (KL_HMAX - l);
        uint16_t entry = (uint16_t)(((uint16_t)l << 8) | (uint16_t)s);
        uint32_t step = 1u << l;
        for (uint32_t k = rc; k < KL_HLUT; k += step) lut[k] = entry;
    }
    return 0;
}

static size_t kl_huff4_compress(const uint8_t *src, size_t n, uint8_t *dst) {
    if (n < 64) {
        dst[0] = 0;
        if (n) memcpy(dst + 1, src, n);
        return 1 + n;
    }
    uint32_t f0[256] = {0}, f1[256] = {0}, f2[256] = {0}, f3[256] = {0};
    size_t i = 0;
    for (; i + 4 <= n; i += 4) { f0[src[i]]++; f1[src[i+1]]++; f2[src[i+2]]++; f3[src[i+3]]++; }
    for (; i < n; i++) f0[src[i]]++;
    uint32_t freq[256]; int max_sym = 0;
    for (int s = 0; s < 256; s++) {
        uint32_t c = f0[s] + f1[s] + f2[s] + f3[s];
        freq[s] = c;
        if (c) max_sym = s;
    }
    uint8_t lens[256];
    kl_build_huff_lens(freq, lens, max_sym);

    int bl_cnt[KL_HMAX + 1] = {0};
    for (int s = 0; s <= max_sym; s++) bl_cnt[lens[s]]++;
    bl_cnt[0] = 0;
    uint16_t next_code[KL_HMAX + 1]; uint16_t c = 0;
    for (int b = 1; b <= KL_HMAX; b++) { c = (uint16_t)((c + bl_cnt[b - 1]) << 1); next_code[b] = c; }
    uint16_t code[256] = {0};
    for (int s = 0; s <= max_sym; s++) {
        int l = lens[s];
        if (l) code[s] = kl_rev11[next_code[l]++] >> (KL_HMAX - l);
    }

    uint8_t *op = dst;
    *op++ = 1;
    *op++ = (uint8_t)max_sym;
    int n_nib = (max_sym + 2) / 2;
    for (int s = 0; s < n_nib * 2; s += 2) {
        uint8_t l0 = (s <= max_sym) ? lens[s] : 0;
        uint8_t l1 = (s + 1 <= max_sym) ? lens[s + 1] : 0;
        *op++ = (uint8_t)((l0 & 0xF) | ((l1 & 0xF) << 4));
    }
    uint8_t *sz_ptr = op;
    op += 16;

    size_t q = n / 4;
    for (int k = 0; k < 4; k++) {
        const uint8_t *s = src + (size_t)k * q;
        size_t len = (k == 3) ? (n - 3 * q) : q;
        uint8_t *start = op;
        uint64_t bb = 0; int nb = 0;
        size_t j = 0;
        for (; j + 4 <= len; j += 4) {
            uint8_t s0 = s[j], s1 = s[j+1], s2 = s[j+2], s3 = s[j+3];
            bb |= ((uint64_t)code[s0] << nb); nb += lens[s0];
            bb |= ((uint64_t)code[s1] << nb); nb += lens[s1];
            bb |= ((uint64_t)code[s2] << nb); nb += lens[s2];
            bb |= ((uint64_t)code[s3] << nb); nb += lens[s3];
            memcpy(op, &bb, 8);
            int bytes = nb >> 3; op += bytes; bb >>= (bytes << 3); nb &= 7;
        }
        for (; j < len; j++) {
            uint8_t sym = s[j];
            bb |= ((uint64_t)code[sym] << nb); nb += lens[sym];
        }
        while (nb > 0) { *op++ = (uint8_t)bb; bb >>= 8; nb -= 8; }
        memset(op, 0, 8); op += 8;
        kl_st32le(sz_ptr + k * 4, (uint32_t)(op - start));
    }
    size_t tot = (size_t)(op - dst);
    if (tot >= 1 + n) {
        dst[0] = 0;
        memcpy(dst + 1, src, n);
        return 1 + n;
    }
    return tot;
}

static int kl_huff4_decompress(const uint8_t *src, size_t src_len, size_t n_out, uint8_t *dst) {
    if (src_len < 1) return -1;
    if (src[0] == 0) {
        if (src_len != 1 + n_out) return -1;
        if (n_out) memcpy(dst, src + 1, n_out);
        return 0;
    }
    if (src[0] != 1) return -1;
    if (src_len < 2) return -1;
    int max_sym = src[1];
    int n_nib = (max_sym + 2) / 2;
    size_t hdr = 2 + (size_t)n_nib + 16;
    if (src_len < hdr) return -1;

    uint8_t lens[256] = {0};
    const uint8_t *p = src + 2;
    for (int i = 0; i < n_nib * 2; i += 2) {
        uint8_t b = *p++;
        if (i <= max_sym) lens[i] = b & 0xF;
        if (i + 1 <= max_sym) lens[i + 1] = b >> 4;
    }
    uint16_t lut[KL_HLUT];
    if (kl_build_huff_dec_lut(lens, lut, max_sym) != 0) return -1;

    uint32_t slen[4];
    uint64_t sum_s = 0;
    for (int k = 0; k < 4; k++) {
        slen[k] = kl_ld32le(p + k * 4);
        if (slen[k] < 8) return -1; /* must have 8B pad */
        sum_s += slen[k];
    }
    p += 16;
    if (sum_s != (uint64_t)(src_len - hdr)) return -1;

    const uint8_t *ip0 = p;
    const uint8_t *ip1 = ip0 + slen[0];
    const uint8_t *ip2 = ip1 + slen[1];
    const uint8_t *ip3 = ip2 + slen[2];
    const uint8_t *e0 = ip1 - 8;
    const uint8_t *e1 = ip2 - 8;
    const uint8_t *e2 = ip3 - 8;
    const uint8_t *e3 = ip3 + slen[3] - 8;

    size_t q = n_out / 4;
    uint8_t *o0 = dst, *o1 = dst + q, *o2 = dst + 2 * q, *o3 = dst + 3 * q;
    size_t bp0 = 0, bp1 = 0, bp2 = 0, bp3 = 0;
    size_t i = 0, q4 = q & ~(size_t)3;

    #define KL_DEC1(b, bp, out) do { \
        uint16_t e = lut[(b) & (KL_HLUT - 1)]; \
        uint32_t l = e >> 8; \
        (b) >>= l; (bp) += l; \
        (out) = (uint8_t)e; \
    } while (0)

    for (; i < q4; i += 4) {
        if (__builtin_expect(ip0 > e0 || ip1 > e1 || ip2 > e2 || ip3 > e3, 0)) return -1;
        uint64_t b0, b1, b2, b3;
        memcpy(&b0, ip0, 8); b0 >>= bp0;
        memcpy(&b1, ip1, 8); b1 >>= bp1;
        memcpy(&b2, ip2, 8); b2 >>= bp2;
        memcpy(&b3, ip3, 8); b3 >>= bp3;

        KL_DEC1(b0, bp0, o0[i+0]); KL_DEC1(b1, bp1, o1[i+0]); KL_DEC1(b2, bp2, o2[i+0]); KL_DEC1(b3, bp3, o3[i+0]);
        KL_DEC1(b0, bp0, o0[i+1]); KL_DEC1(b1, bp1, o1[i+1]); KL_DEC1(b2, bp2, o2[i+1]); KL_DEC1(b3, bp3, o3[i+1]);
        KL_DEC1(b0, bp0, o0[i+2]); KL_DEC1(b1, bp1, o1[i+2]); KL_DEC1(b2, bp2, o2[i+2]); KL_DEC1(b3, bp3, o3[i+2]);
        KL_DEC1(b0, bp0, o0[i+3]); KL_DEC1(b1, bp1, o1[i+3]); KL_DEC1(b2, bp2, o2[i+3]); KL_DEC1(b3, bp3, o3[i+3]);

        ip0 += (bp0 >> 3); bp0 &= 7;
        ip1 += (bp1 >> 3); bp1 &= 7;
        ip2 += (bp2 >> 3); bp2 &= 7;
        ip3 += (bp3 >> 3); bp3 &= 7;
    }
    for (; i < q; i++) {
        if (ip0 > e0 || ip1 > e1 || ip2 > e2 || ip3 > e3) return -1;
        uint64_t b0, b1, b2, b3;
        memcpy(&b0, ip0, 8); b0 >>= bp0; KL_DEC1(b0, bp0, o0[i]); ip0 += (bp0 >> 3); bp0 &= 7;
        memcpy(&b1, ip1, 8); b1 >>= bp1; KL_DEC1(b1, bp1, o1[i]); ip1 += (bp1 >> 3); bp1 &= 7;
        memcpy(&b2, ip2, 8); b2 >>= bp2; KL_DEC1(b2, bp2, o2[i]); ip2 += (bp2 >> 3); bp2 &= 7;
        memcpy(&b3, ip3, 8); b3 >>= bp3; KL_DEC1(b3, bp3, o3[i]); ip3 += (bp3 >> 3); bp3 &= 7;
    }
    size_t rem = n_out - 4 * q;
    for (size_t k = 0; k < rem; k++) {
        if (ip3 > e3) return -1;
        uint64_t b3;
        memcpy(&b3, ip3, 8); b3 >>= bp3; KL_DEC1(b3, bp3, o3[q + k]); ip3 += (bp3 >> 3); bp3 &= 7;
    }
    #undef KL_DEC1
    return (ip0 <= e0 + 1 && ip1 <= e1 + 1 && ip2 <= e2 + 1 && ip3 <= e3 + 1) ? 0 : -1;
}

typedef struct {
    uint8_t *lits;   size_t n_lit;
    uint8_t *toks;   size_t n_tok;
    uint8_t *ocodes; size_t n_off;
    uint8_t *obits;  size_t n_obits;
    uint8_t *exts;   size_t n_ext;
} KlStreams;

/* Level 0: 13-bit Tag-packed L1 Hash (dynamically sized for 4KB/16KB/64KB/512KB!) */
static void kl_lz_enc_tag(const uint8_t *src, size_t n, KlStreams *st) {
    int bits = 13;
    if (n <= 4096) bits = 10;
    else if (n <= 16384) bits = 11;
    else if (n <= 65536) bits = 12;
    size_t hsz = (size_t)1u << bits;
    uint32_t ht_stack[1u << 13];
    memset(ht_stack, 0, hsz * sizeof(uint32_t));

    const uint32_t pos_mask = 0x7FFFFu;
    const uint32_t tag_mask = 0xFFF80000u;

    uint32_t r0 = 1;
    uint8_t *lp = st->lits, *tp = st->toks, *ocp = st->ocodes, *ep = st->exts, *obp = st->obits;
    uint64_t obb = 0; int onb = 0;

    size_t i = 1, lit_start = 0;
    size_t limit = (n > 16) ? (n - 16) : 0;

    while (i < limit) {
        uint32_t p = 0, v4 = 0;
        while (i < limit) {
            memcpy(&v4, src + i, 4);
            uint32_t hash = v4 * 2654435761u;
            uint32_t h = hash >> (32 - bits);
            uint32_t tag = ((hash << bits) & tag_mask) | 0x80000u;
            uint32_t e = ht_stack[h];
            ht_stack[h] = tag | (uint32_t)i;
            if (__builtin_expect((e & tag_mask) == tag, 0)) {
                p = e & pos_mask;
                if (p < i) {
                    uint32_t vp; memcpy(&vp, src + p, 4);
                    if (vp == v4) break;
                }
            }
            i++;
        }
        if (i >= limit) break;

        uint32_t off = (uint32_t)(i - p);
        while (i > lit_start && p > 0 && src[i - 1] == src[p - 1]) { i--; p--; }
        size_t maxl = n - i; if (maxl > 1024) maxl = 1024;
        size_t ml;
        if (maxl >= 12) {
            uint64_t va, vb;
            memcpy(&va, src + p + 4, 8); memcpy(&vb, src + i + 4, 8);
            uint64_t xd = va ^ vb;
            if (__builtin_expect(xd != 0, 1)) ml = 4 + (size_t)(__builtin_ctzll(xd) >> 3);
            else ml = 12 + kl_match_len(src + p + 12, src + i + 12, maxl - 12);
        } else {
            ml = 4 + kl_match_len(src + p + 4, src + i + 4, maxl - 4);
        }

        size_t ll = i - lit_start;
        if (ll) { memcpy(lp, src + lit_start, ll); lp += ll; }

        uint32_t rr = (off == r0) ? 0u : 3u;
        uint8_t ll_c = (ll < 3) ? (uint8_t)ll : 3;
        uint8_t ml_c = (ml < 18) ? (uint8_t)(ml - 3) : 15;
        *tp++ = (uint8_t)((ll_c << 6) | (rr << 4) | ml_c);
        if (__builtin_expect(ll >= 3, 0)) {
            size_t rem = ll - 3;
            while (rem >= 255) { *ep++ = 255; rem -= 255; }
            *ep++ = (uint8_t)rem;
        }
        if (__builtin_expect(ml >= 18, 0)) {
            size_t rem = ml - 18;
            while (rem >= 255) { *ep++ = 255; rem -= 255; }
            *ep++ = (uint8_t)rem;
        }
        if (__builtin_expect(rr == 3u, 1)) {
            int oc = kl_off_to_oc(off);
            *ocp++ = (uint8_t)oc;
            int nb = kl_oc_bits[oc];
            uint32_t extra = off - kl_oc_base[oc];
            obb |= ((uint64_t)extra << onb);
            onb += nb;
            memcpy(obp, &obb, 8);
            int bytes = onb >> 3; obp += bytes; obb >>= (bytes << 3); onb &= 7;
            r0 = off;
        }
        i += ml;
        lit_start = i;
        if (i < limit && i >= 2) {
            uint32_t ve; memcpy(&ve, src + i - 2, 4);
            uint32_t hash = ve * 2654435761u;
            uint32_t h = hash >> (32 - bits);
            uint32_t tag = ((hash << bits) & tag_mask) | 0x80000u;
            ht_stack[h] = tag | (uint32_t)(i - 2);
        }
    }
    size_t tail = n - lit_start;
    if (tail) { memcpy(lp, src + lit_start, tail); lp += tail; }
    while (onb > 0) { *obp++ = (uint8_t)obb; obb >>= 8; onb -= 8; }
    memset(obp, 0, 8); obp += 8;

    st->n_lit = (size_t)(lp - st->lits);
    st->n_tok = (size_t)(tp - st->toks);
    st->n_off = (size_t)(ocp - st->ocodes);
    st->n_ext = (size_t)(ep - st->exts);
    st->n_obits = (size_t)(obp - st->obits);
}

/* Level 1: Single-Cache-Line 8-Way Row-Hash (Greedy) */
typedef struct {
    uint8_t  tags[8];
    uint32_t head;
    uint32_t pad;
    uint32_t pos[8];
} KlRow8;

static void kl_lz_enc_r8(const uint8_t *src, size_t n, KlStreams *st) {
    int bits = (n <= 16384) ? 10 : ((n <= 65536) ? 11 : 12);
    size_t hsz = (size_t)1u << bits;
    KlRow8 *tab = (KlRow8 *)calloc(hsz, sizeof(KlRow8));
    if (!tab) { kl_lz_enc_tag(src, n, st); return; }

    uint32_t r0 = 1, r1 = 4;
    uint8_t *lp = st->lits, *tp = st->toks, *ocp = st->ocodes, *ep = st->exts, *obp = st->obits;
    uint64_t obb = 0; int onb = 0;
    size_t i = 0, lit_start = 0;
    size_t limit = (n > 12) ? (n - 12) : 0;

    while (i < limit) {
        size_t maxl = n - i; if (maxl > 1024) maxl = 1024;
        uint32_t v4; memcpy(&v4, src + i, 4);
        size_t best_len = 0; uint32_t best_off = 0; int best_rr = -1; int best_sc = 0;

        if (r0 <= i) {
            uint32_t vr; memcpy(&vr, src + i - r0, 4);
            if ((vr & 0xFFFFFFu) == (v4 & 0xFFFFFFu)) {
                size_t l = 3 + kl_match_len(src + i - r0 + 3, src + i + 3, maxl - 3);
                int sc = (int)l * 10 - 14;
                if (sc > best_sc) { best_len = l; best_off = r0; best_rr = 0; best_sc = sc; }
            }
        }
        if (best_len < 32 && r1 <= i) {
            uint32_t vr; memcpy(&vr, src + i - r1, 4);
            if ((vr & 0xFFFFFFu) == (v4 & 0xFFFFFFu)) {
                size_t l = 3 + kl_match_len(src + i - r1 + 3, src + i + 3, maxl - 3);
                int sc = (int)l * 10 - 14;
                if (sc > best_sc) { best_len = l; best_off = r1; best_rr = 1; best_sc = sc; }
            }
        }

        uint32_t hash = v4 * 2654435761u;
        uint32_t h = hash >> (32 - bits);
        uint8_t tag = (uint8_t)((hash >> 12) | 1u);
        KlRow8 *b = &tab[h];

        if (best_len < 32) {
            uint32_t mask = 0;
#if defined(__SSE2__)
            __m128i vt = _mm_set1_epi8((char)tag);
            __m128i vb = _mm_loadl_epi64((const __m128i *)b->tags);
            mask = (uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(vt, vb)) & 0xFFu;
#else
            for (int k = 0; k < 8; k++) if (b->tags[k] == tag) mask |= (1u << k);
#endif
            while (mask) {
                int slot = __builtin_ctz(mask); mask &= (mask - 1u);
                uint32_t p = b->pos[slot];
                if (p >= i) continue;
                uint32_t vp; memcpy(&vp, src + p, 4);
                if (vp == v4) {
                    uint32_t off = (uint32_t)(i - p);
                    if (best_len < 4 || src[p + best_len - 1] == src[i + best_len - 1] || off < best_off) {
                        size_t l = 4 + kl_match_len(src + p + 4, src + i + 4, maxl - 4);
                        int sc = (int)l * 10 - 20 - 2 * kl_oc_bits[kl_off_to_oc(off)];
                        if (sc > best_sc) {
                            best_len = l; best_off = off; best_rr = 3; best_sc = sc;
                            if (l >= 64) break;
                        }
                    }
                }
            }
        }
        uint32_t slot = b->head & 7u;
        b->tags[slot] = tag; b->pos[slot] = (uint32_t)i; b->head = slot + 1u;

        if (best_rr >= 0 && best_len >= 3) {
            while (i > lit_start && best_off < i && src[i - 1] == src[i - best_off - 1] && best_len < 1024) {
                i--; best_len++;
            }
            size_t ll = i - lit_start;
            if (ll) { memcpy(lp, src + lit_start, ll); lp += ll; }
            uint8_t ll_c = (ll < 3) ? (uint8_t)ll : 3;
            uint8_t ml_c = (best_len < 18) ? (uint8_t)(best_len - 3) : 15;
            *tp++ = (uint8_t)((ll_c << 6) | ((uint8_t)best_rr << 4) | ml_c);
            if (ll >= 3) {
                size_t rem = ll - 3;
                while (rem >= 255) { *ep++ = 255; rem -= 255; }
                *ep++ = (uint8_t)rem;
            }
            if (best_len >= 18) {
                size_t rem = best_len - 18;
                while (rem >= 255) { *ep++ = 255; rem -= 255; }
                *ep++ = (uint8_t)rem;
            }
            if (best_rr == 3) {
                int oc = kl_off_to_oc(best_off);
                *ocp++ = (uint8_t)oc;
                int nb = kl_oc_bits[oc];
                uint32_t extra = best_off - kl_oc_base[oc];
                obb |= ((uint64_t)extra << onb);
                onb += nb;
                memcpy(obp, &obb, 8);
                int bytes = onb >> 3; obp += bytes; obb >>= (bytes << 3); onb &= 7;
                r1 = r0; r0 = best_off;
            } else if (best_rr == 1) {
                uint32_t t = r1; r1 = r0; r0 = t;
            }
            size_t next_i = i + best_len;
            if (next_i > i + 2 && next_i - 2 < limit) {
                uint32_t ve; memcpy(&ve, src + next_i - 2, 4);
                uint32_t h2 = ve * 2654435761u;
                KlRow8 *b2 = &tab[h2 >> (32 - bits)];
                uint32_t s2 = b2->head & 7u;
                b2->tags[s2] = (uint8_t)((h2 >> 12) | 1u);
                b2->pos[s2] = (uint32_t)(next_i - 2);
                b2->head = s2 + 1u;
            }
            i = next_i;
            lit_start = i;
        } else {
            i++;
        }
    }
    size_t tail = n - lit_start;
    if (tail) { memcpy(lp, src + lit_start, tail); lp += tail; }
    while (onb > 0) { *obp++ = (uint8_t)obb; obb >>= 8; onb -= 8; }
    memset(obp, 0, 8); obp += 8;

    st->n_lit = (size_t)(lp - st->lits);
    st->n_tok = (size_t)(tp - st->toks);
    st->n_off = (size_t)(ocp - st->ocodes);
    st->n_ext = (size_t)(ep - st->exts);
    st->n_obits = (size_t)(obp - st->obits);
    free(tab);
}

/* Encode block into dst[0..dst_cap); returns compressed payload bytes or 0 on overflow/fail */
static size_t kl_encode_block(const uint8_t *src, size_t n, uint8_t *dst, size_t dst_cap, int level) {
    if (n < 64 || n > 524288 || dst_cap < 64) return 0;
    kl_init_tables();

    /* Single contiguous scratch allocation for streams + compressed buffers */
    size_t cap_s = n + 64;
    size_t cap_c = n + 1024;
    uint8_t *buf = (uint8_t *)malloc(cap_s * 5 + cap_c * 4);
    if (!buf) return 0;

    KlStreams st;
    st.lits   = buf;
    st.toks   = buf + cap_s;
    st.ocodes = buf + cap_s * 2;
    st.obits  = buf + cap_s * 3;
    st.exts   = buf + cap_s * 4;

    uint8_t *c_lit = buf + cap_s * 5;
    uint8_t *c_tok = c_lit + cap_c;
    uint8_t *c_oc  = c_tok + cap_c;
    uint8_t *c_ext = c_oc  + cap_c;

    if (level >= 1) kl_lz_enc_r8(src, n, &st);
    else kl_lz_enc_tag(src, n, &st);

    size_t l_lit = kl_huff4_compress(st.lits, st.n_lit, c_lit);
    size_t l_tok = kl_huff4_compress(st.toks, st.n_tok, c_tok);
    size_t l_oc  = kl_huff4_compress(st.ocodes, st.n_off, c_oc);
    size_t l_ext = kl_huff4_compress(st.exts, st.n_ext, c_ext);

    size_t tot = 36 + l_lit + l_tok + l_oc + l_ext + st.n_obits;
    if (tot > dst_cap || tot >= n) { free(buf); return 0; }

    kl_st32le(dst + 0,  (uint32_t)st.n_lit);
    kl_st32le(dst + 4,  (uint32_t)st.n_tok);
    kl_st32le(dst + 8,  (uint32_t)st.n_off);
    kl_st32le(dst + 12, (uint32_t)st.n_ext);
    kl_st32le(dst + 16, (uint32_t)st.n_obits);
    kl_st32le(dst + 20, (uint32_t)l_lit);
    kl_st32le(dst + 24, (uint32_t)l_tok);
    kl_st32le(dst + 28, (uint32_t)l_oc);
    kl_st32le(dst + 32, (uint32_t)l_ext);

    uint8_t *op = dst + 36;
    memcpy(op, c_lit, l_lit); op += l_lit;
    memcpy(op, c_tok, l_tok); op += l_tok;
    memcpy(op, c_oc,  l_oc);  op += l_oc;
    memcpy(op, c_ext, l_ext); op += l_ext;
    memcpy(op, st.obits, st.n_obits);

    free(buf);
    return tot;
}

/* Zero-malloc per-thread scratch for typical <=128 KiB KL segments */
#define KL_DEC_TLS_CAP (262144u)

/* Fuzz-safe Turbo Decoder: zero OOB writes even when dst has exact size n_out! */
static int kl_decode_block(const uint8_t *src, size_t src_len, uint8_t *dst, size_t n_out) {
    static _Thread_local uint8_t kl_dec_tls[KL_DEC_TLS_CAP];

    if (src_len < 36 || n_out > 524288) return -1;
    kl_init_tables();

    uint32_t n_lit   = kl_ld32le(src + 0);
    uint32_t n_tok   = kl_ld32le(src + 4);
    uint32_t n_off   = kl_ld32le(src + 8);
    uint32_t n_ext   = kl_ld32le(src + 12);
    uint32_t n_obits = kl_ld32le(src + 16);
    uint32_t l_lit   = kl_ld32le(src + 20);
    uint32_t l_tok   = kl_ld32le(src + 24);
    uint32_t l_oc    = kl_ld32le(src + 28);
    uint32_t l_ext   = kl_ld32le(src + 32);

    if (n_lit > n_out || n_tok > n_out || n_off > n_tok || n_ext > n_out || n_obits < 8) return -1;
    uint64_t need = 36ull + l_lit + l_tok + l_oc + l_ext + n_obits;
    if (need != (uint64_t)src_len) return -1;

    /* Single scratch with +64B pad on lits for safe wild 16B/32B/64B SIMD load */
    size_t sz_l = (size_t)n_lit + 64;
    size_t sz_t = (size_t)n_tok + 16;
    size_t sz_o = (size_t)n_off + 16;
    size_t sz_e = (size_t)n_ext + 16;
    size_t total_buf = sz_l + sz_t + sz_o + sz_e;
    uint8_t *buf;
    int heap_buf = 0;
    if (__builtin_expect(total_buf <= KL_DEC_TLS_CAP, 1)) {
        buf = kl_dec_tls;
    } else {
        buf = (uint8_t *)malloc(total_buf);
        if (!buf) return -2;
        heap_buf = 1;
    }

    uint8_t *lits   = buf;
    uint8_t *toks   = lits + sz_l;
    uint8_t *ocodes = toks + sz_t;
    uint8_t *exts   = ocodes + sz_o;

    const uint8_t *p = src + 36;
    if (kl_huff4_decompress(p, l_lit, n_lit, lits) != 0) goto fail;
    p += l_lit;
    if (kl_huff4_decompress(p, l_tok, n_tok, toks) != 0) goto fail;
    p += l_tok;
    if (kl_huff4_decompress(p, l_oc, n_off, ocodes) != 0) goto fail;
    p += l_oc;
    if (kl_huff4_decompress(p, l_ext, n_ext, exts) != 0) goto fail;
    p += l_ext;

    const uint8_t *obp = p;
    const uint8_t *ob_lim = p + n_obits - 8;

    uint32_t r0 = 1, r1 = 4, r2 = 8;
    const uint8_t *lp = lits, *lend = lits + n_lit;
    const uint8_t *tp = toks, *tend = toks + n_tok;
    const uint8_t *ocp = ocodes, *ocend = ocodes + n_off;
    const uint8_t *ep = exts, *eend = exts + n_ext;
    uint8_t *op = dst, *dend = dst + n_out;
    uint8_t *dsafe = (n_out > 32) ? (dend - 32) : dst;
    size_t bitpos = 0;

    while (tp < tend) {
        uint8_t tok = *tp++;
        size_t ll = tok >> 6;
        if (__builtin_expect(ll == 3, 0)) {
            uint8_t x;
            do {
                if (__builtin_expect(ep >= eend, 0)) goto fail;
                x = *ep++; ll += x;
                if (__builtin_expect(ll > n_out, 0)) goto fail;
            } while (x == 255);
        }
        if (__builtin_expect((size_t)(lend - lp) < ll || (size_t)(dend - op) < ll, 0)) {
            goto fail;
        }
#if defined(__SSE2__)
        if (__builtin_expect(ll <= 16 && op < dsafe, 1)) {
            __m128i lv = _mm_loadu_si128((const __m128i *)lp);
            _mm_storeu_si128((__m128i *)op, lv);
        } else if (ll) {
            size_t avail = (size_t)(dend - op);
            if (avail >= ll + 64) kl_wild_copy_wide(op, lp, ll, 64, avail);
            else memcpy(op, lp, ll);
        }
#else
        if (__builtin_expect(ll <= 8 && op < dsafe, 1)) {
            uint64_t lv; memcpy(&lv, lp, 8); memcpy(op, &lv, 8);
        } else if (ll) {
            memcpy(op, lp, ll);
        }
#endif
        op += ll; lp += ll;

        size_t ml = (tok & 15) + 3;
        if (__builtin_expect(ml == 18, 0)) {
            uint8_t x;
            do {
                if (__builtin_expect(ep >= eend, 0)) goto fail;
                x = *ep++; ml += x;
                if (__builtin_expect(ml > n_out, 0)) goto fail;
            } while (x == 255);
        }
        if (__builtin_expect((size_t)(dend - op) < ml, 0)) goto fail;

        uint32_t rr = (tok >> 4) & 3u;
        uint32_t off;
        if (__builtin_expect(rr == 3u, 1)) {
            if (__builtin_expect(ocp >= ocend || obp > ob_lim, 0)) goto fail;
            uint32_t oc = *ocp++;
            if (__builtin_expect(oc >= KL_OC_MAX, 0)) goto fail;
            uint64_t w; memcpy(&w, obp, 8);
            uint32_t extra = (uint32_t)(w >> bitpos) & kl_oc_mask[oc];
            bitpos += kl_oc_bits[oc];
            obp += (bitpos >> 3);
            bitpos &= 7;
            off = kl_oc_base[oc] + extra;
            r2 = r1; r1 = r0; r0 = off;
        } else if (rr == 0u) {
            off = r0;
        } else if (rr == 1u) {
            off = r1; r1 = r0; r0 = off;
        } else {
            off = r2; r2 = r1; r1 = r0; r0 = off;
        }
        if (__builtin_expect(off == 0 || off > (size_t)(op - dst), 0)) goto fail;

        const uint8_t *mp = op - off;
        size_t avail = (size_t)(dend - op);
        if (__builtin_expect(off >= 16 && avail >= ml + 16, 1)) {
#if defined(__SSE2__)
            if (__builtin_expect(ml <= 16, 1)) {
                __m128i v = _mm_loadu_si128((const __m128i *)mp);
                _mm_storeu_si128((__m128i *)op, v);
            } else {
                kl_wild_copy_wide(op, mp, ml, off, avail);
            }
#else
            kl_wild_copy16(op, mp, ml);
#endif
        } else if (off >= ml) {
            memcpy(op, mp, ml);
        } else {
            for (size_t k = 0; k < ml; k++) op[k] = mp[k];
        }
        op += ml;
    }

    size_t rem = (size_t)(dend - op);
    if ((size_t)(lend - lp) != rem) goto fail;
    if (rem) memcpy(op, lp, rem);
    if (heap_buf) free(buf);
    return 0;

fail:
    if (heap_buf) free(buf);
    return -1;
}

#endif /* KL_CODEC_H */
