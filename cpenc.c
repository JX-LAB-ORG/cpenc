#include "cpenc.h"
#include <pthread.h>
#if defined(__aarch64__) && defined(__linux__)
#include <sys/auxv.h>
#ifndef HWCAP_CRC32
#define HWCAP_CRC32 (1 << 7)
#endif
#endif
#if defined(__x86_64__)
#include <wmmintrin.h>
#include <smmintrin.h>
#endif
#include "bwt.h"
#include <string.h>
#include <stdlib.h>
#include <unistd.h>
#include <math.h>
#include <stdio.h>

#if defined(__aarch64__)
#include "cpenc_neon.h"
#endif
#if defined(__x86_64__) && defined(__AVX2__)
#include "cpenc_avx2.h"
#endif


/* ── Header writes ───────────────────────────────────────────────
 * The destination is the caller's buffer, and an internal nested block is
 * not guaranteed to start on a 4-byte boundary: a segmented block written
 * inside a hex wrapper begins right after the wrapper's one-byte stride
 * marker.  Writing CPEncHeader fields through a struct pointer there is an
 * unaligned store — undefined behaviour (UBSan flags it, strict-alignment
 * targets fault).  These stay byte-wise, mirroring what the decoder already
 * does with memcpy on the read side. */
static inline void hdr_head(uint8_t *p, uint8_t stride, uint32_t orig) {
    p[0] = (uint8_t)(CPENC_MAGIC & 0xFF);
    p[1] = (uint8_t)(CPENC_MAGIC >> 8);
    p[2] = (uint8_t)CPENC_VERSION;
    p[3] = stride;
    p[4] = (uint8_t)orig; p[5] = (uint8_t)(orig >> 8);
    p[6] = (uint8_t)(orig >> 16); p[7] = (uint8_t)(orig >> 24);
}
static inline void hdr_comp(uint8_t *p, uint32_t comp) {
    p[8]  = (uint8_t)comp; p[9]  = (uint8_t)(comp >> 8);
    p[10] = (uint8_t)(comp >> 16); p[11] = (uint8_t)(comp >> 24);
}
static inline void hdr_put(uint8_t *p, uint8_t stride, uint32_t orig, uint32_t comp) {
    hdr_head(p, stride, orig);
    hdr_comp(p, comp);
}

/* ── v8 payload integrity ────────────────────────────────────────
 * CRC-32 (IEEE 802.3, reflected polynomial 0xEDB88320) over the ORIGINAL
 * bytes a block reconstructs, stored as a 4-byte little-endian trailer.
 *
 * Why over the original and not the compressed bytes: it verifies the whole
 * pipeline in one compare.  A flip in the compressed payload, in a stride
 * table, in an outer wrapper's own fields (BWT primary index, RLE2
 * boundaries, SEG length table), or a wrong-mode decode that happens to
 * produce the declared length all end in the same place — different output
 * bytes — and all are caught.  Verifying the compressed bytes would catch
 * only the first of those, and would need the payload length to be correct
 * before it could even be located.
 *
 * The table is a literal (not lazily built): the encoder runs segments on
 * several threads, and a lazy table would need a lock or once-init on the
 * hot path.  It was generated from the reflected polynomial and checked
 * against the standard vector CRC32_IEEE("123456789") == 0xCBF43926. */
static const uint32_t crc32_tab[256] = {
    0x00000000u, 0x77073096u, 0xEE0E612Cu, 0x990951BAu, 0x076DC419u, 0x706AF48Fu, 0xE963A535u, 0x9E6495A3u,
    0x0EDB8832u, 0x79DCB8A4u, 0xE0D5E91Eu, 0x97D2D988u, 0x09B64C2Bu, 0x7EB17CBDu, 0xE7B82D07u, 0x90BF1D91u,
    0x1DB71064u, 0x6AB020F2u, 0xF3B97148u, 0x84BE41DEu, 0x1ADAD47Du, 0x6DDDE4EBu, 0xF4D4B551u, 0x83D385C7u,
    0x136C9856u, 0x646BA8C0u, 0xFD62F97Au, 0x8A65C9ECu, 0x14015C4Fu, 0x63066CD9u, 0xFA0F3D63u, 0x8D080DF5u,
    0x3B6E20C8u, 0x4C69105Eu, 0xD56041E4u, 0xA2677172u, 0x3C03E4D1u, 0x4B04D447u, 0xD20D85FDu, 0xA50AB56Bu,
    0x35B5A8FAu, 0x42B2986Cu, 0xDBBBC9D6u, 0xACBCF940u, 0x32D86CE3u, 0x45DF5C75u, 0xDCD60DCFu, 0xABD13D59u,
    0x26D930ACu, 0x51DE003Au, 0xC8D75180u, 0xBFD06116u, 0x21B4F4B5u, 0x56B3C423u, 0xCFBA9599u, 0xB8BDA50Fu,
    0x2802B89Eu, 0x5F058808u, 0xC60CD9B2u, 0xB10BE924u, 0x2F6F7C87u, 0x58684C11u, 0xC1611DABu, 0xB6662D3Du,
    0x76DC4190u, 0x01DB7106u, 0x98D220BCu, 0xEFD5102Au, 0x71B18589u, 0x06B6B51Fu, 0x9FBFE4A5u, 0xE8B8D433u,
    0x7807C9A2u, 0x0F00F934u, 0x9609A88Eu, 0xE10E9818u, 0x7F6A0DBBu, 0x086D3D2Du, 0x91646C97u, 0xE6635C01u,
    0x6B6B51F4u, 0x1C6C6162u, 0x856530D8u, 0xF262004Eu, 0x6C0695EDu, 0x1B01A57Bu, 0x8208F4C1u, 0xF50FC457u,
    0x65B0D9C6u, 0x12B7E950u, 0x8BBEB8EAu, 0xFCB9887Cu, 0x62DD1DDFu, 0x15DA2D49u, 0x8CD37CF3u, 0xFBD44C65u,
    0x4DB26158u, 0x3AB551CEu, 0xA3BC0074u, 0xD4BB30E2u, 0x4ADFA541u, 0x3DD895D7u, 0xA4D1C46Du, 0xD3D6F4FBu,
    0x4369E96Au, 0x346ED9FCu, 0xAD678846u, 0xDA60B8D0u, 0x44042D73u, 0x33031DE5u, 0xAA0A4C5Fu, 0xDD0D7CC9u,
    0x5005713Cu, 0x270241AAu, 0xBE0B1010u, 0xC90C2086u, 0x5768B525u, 0x206F85B3u, 0xB966D409u, 0xCE61E49Fu,
    0x5EDEF90Eu, 0x29D9C998u, 0xB0D09822u, 0xC7D7A8B4u, 0x59B33D17u, 0x2EB40D81u, 0xB7BD5C3Bu, 0xC0BA6CADu,
    0xEDB88320u, 0x9ABFB3B6u, 0x03B6E20Cu, 0x74B1D29Au, 0xEAD54739u, 0x9DD277AFu, 0x04DB2615u, 0x73DC1683u,
    0xE3630B12u, 0x94643B84u, 0x0D6D6A3Eu, 0x7A6A5AA8u, 0xE40ECF0Bu, 0x9309FF9Du, 0x0A00AE27u, 0x7D079EB1u,
    0xF00F9344u, 0x8708A3D2u, 0x1E01F268u, 0x6906C2FEu, 0xF762575Du, 0x806567CBu, 0x196C3671u, 0x6E6B06E7u,
    0xFED41B76u, 0x89D32BE0u, 0x10DA7A5Au, 0x67DD4ACCu, 0xF9B9DF6Fu, 0x8EBEEFF9u, 0x17B7BE43u, 0x60B08ED5u,
    0xD6D6A3E8u, 0xA1D1937Eu, 0x38D8C2C4u, 0x4FDFF252u, 0xD1BB67F1u, 0xA6BC5767u, 0x3FB506DDu, 0x48B2364Bu,
    0xD80D2BDAu, 0xAF0A1B4Cu, 0x36034AF6u, 0x41047A60u, 0xDF60EFC3u, 0xA867DF55u, 0x316E8EEFu, 0x4669BE79u,
    0xCB61B38Cu, 0xBC66831Au, 0x256FD2A0u, 0x5268E236u, 0xCC0C7795u, 0xBB0B4703u, 0x220216B9u, 0x5505262Fu,
    0xC5BA3BBEu, 0xB2BD0B28u, 0x2BB45A92u, 0x5CB36A04u, 0xC2D7FFA7u, 0xB5D0CF31u, 0x2CD99E8Bu, 0x5BDEAE1Du,
    0x9B64C2B0u, 0xEC63F226u, 0x756AA39Cu, 0x026D930Au, 0x9C0906A9u, 0xEB0E363Fu, 0x72076785u, 0x05005713u,
    0x95BF4A82u, 0xE2B87A14u, 0x7BB12BAEu, 0x0CB61B38u, 0x92D28E9Bu, 0xE5D5BE0Du, 0x7CDCEFB7u, 0x0BDBDF21u,
    0x86D3D2D4u, 0xF1D4E242u, 0x68DDB3F8u, 0x1FDA836Eu, 0x81BE16CDu, 0xF6B9265Bu, 0x6FB077E1u, 0x18B74777u,
    0x88085AE6u, 0xFF0F6A70u, 0x66063BCAu, 0x11010B5Cu, 0x8F659EFFu, 0xF862AE69u, 0x616BFFD3u, 0x166CCF45u,
    0xA00AE278u, 0xD70DD2EEu, 0x4E048354u, 0x3903B3C2u, 0xA7672661u, 0xD06016F7u, 0x4969474Du, 0x3E6E77DBu,
    0xAED16A4Au, 0xD9D65ADCu, 0x40DF0B66u, 0x37D83BF0u, 0xA9BCAE53u, 0xDEBB9EC5u, 0x47B2CF7Fu, 0x30B5FFE9u,
    0xBDBDF21Cu, 0xCABAC28Au, 0x53B39330u, 0x24B4A3A6u, 0xBAD03605u, 0xCDD70693u, 0x54DE5729u, 0x23D967BFu,
    0xB3667A2Eu, 0xC4614AB8u, 0x5D681B02u, 0x2A6F2B94u, 0xB40BBE37u, 0xC30C8EA1u, 0x5A05DF1Bu, 0x2D02EF8Du,
};
static uint32_t crc32_sb8[8][256];
static uint32_t crc32_pow2_mat[64][32];
static int crc32_hw_avail = 0;
static pthread_once_t crc32_init_once = PTHREAD_ONCE_INIT;

static uint32_t gf2_times(const uint32_t *mat, uint32_t vec) {
    uint32_t sum = 0;
    while (vec) { if (vec & 1) sum ^= *mat; vec >>= 1; mat++; }
    return sum;
}
static void gf2_square(uint32_t *sq, const uint32_t *m) {
    for (int n = 0; n < 32; n++) sq[n] = gf2_times(m, m[n]);
}

static void crc32_tables_init(void) {
    for (int i = 0; i < 256; i++) crc32_sb8[0][i] = crc32_tab[i];
    for (int t = 1; t < 8; t++)
        for (int i = 0; i < 256; i++)
            crc32_sb8[t][i] = (crc32_sb8[t - 1][i] >> 8) ^ crc32_tab[crc32_sb8[t - 1][i] & 0xFF];

    /* Precompute GF(2) zero-byte shift matrices: crc32_pow2_mat[k] shifts by 2^k bytes */
    uint32_t m1[32], m2[32], m4[32];
    m1[0] = 0xEDB88320u;
    { uint32_t row = 1; for (int n = 1; n < 32; n++) { m1[n] = row; row <<= 1; } }
    gf2_square(m2, m1);                 /* 2 bits */
    gf2_square(m4, m2);                 /* 4 bits */
    gf2_square(crc32_pow2_mat[0], m4);  /* 8 bits = 1 byte */
    for (int k = 1; k < 64; k++)
        gf2_square(crc32_pow2_mat[k], crc32_pow2_mat[k - 1]);

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    crc32_hw_avail = (__builtin_cpu_supports("pclmul") && __builtin_cpu_supports("sse4.1")) ? 1 : 0;
#elif defined(__aarch64__) && defined(__linux__) && (defined(__GNUC__) || defined(__clang__))
    crc32_hw_avail = (getauxval(AT_HWCAP) & HWCAP_CRC32) ? 1 : 0;
#elif defined(__ARM_FEATURE_CRC32)
    crc32_hw_avail = 1;
#endif
}

static inline uint32_t crc32_shift_zeros(uint32_t crc, uint64_t nbytes) {
    if (!nbytes || !crc) return crc;
    pthread_once(&crc32_init_once, crc32_tables_init);
    while (nbytes) {
        int bit = __builtin_ctzll(nbytes);
        crc = gf2_times(crc32_pow2_mat[bit], crc);
        nbytes &= nbytes - 1;
    }
    return crc;
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("pclmul,sse4.1")))
static uint32_t crc32_pclmul(const uint8_t *b, size_t n, uint32_t crc) {
    /* Intel white-paper 64-byte PCLMULQDQ folding for IEEE CRC-32 (0xEDB88320) */
    __m128i x0 = _mm_loadu_si128((const __m128i *)b);
    __m128i x1 = _mm_loadu_si128((const __m128i *)(b + 16));
    __m128i x2 = _mm_loadu_si128((const __m128i *)(b + 32));
    __m128i x3 = _mm_loadu_si128((const __m128i *)(b + 48));
    x0 = _mm_xor_si128(x0, _mm_cvtsi32_si128((int)crc));
    b += 64; n -= 64;

    const __m128i k12 = _mm_set_epi64x(0x00000001c6e41596LL, 0x0000000154442bd4LL);
    while (n >= 64) {
        __m128i t0 = _mm_clmulepi64_si128(x0, k12, 0x00);
        __m128i t1 = _mm_clmulepi64_si128(x1, k12, 0x00);
        __m128i t2 = _mm_clmulepi64_si128(x2, k12, 0x00);
        __m128i t3 = _mm_clmulepi64_si128(x3, k12, 0x00);
        x0 = _mm_xor_si128(_mm_clmulepi64_si128(x0, k12, 0x11), t0);
        x1 = _mm_xor_si128(_mm_clmulepi64_si128(x1, k12, 0x11), t1);
        x2 = _mm_xor_si128(_mm_clmulepi64_si128(x2, k12, 0x11), t2);
        x3 = _mm_xor_si128(_mm_clmulepi64_si128(x3, k12, 0x11), t3);
        x0 = _mm_xor_si128(x0, _mm_loadu_si128((const __m128i *)b));
        x1 = _mm_xor_si128(x1, _mm_loadu_si128((const __m128i *)(b + 16)));
        x2 = _mm_xor_si128(x2, _mm_loadu_si128((const __m128i *)(b + 32)));
        x3 = _mm_xor_si128(x3, _mm_loadu_si128((const __m128i *)(b + 48)));
        b += 64; n -= 64;
    }
    const __m128i k34 = _mm_set_epi64x(0x00000000ccaa009eLL, 0x00000001751997d0LL);
    x1 = _mm_xor_si128(x1, _mm_xor_si128(_mm_clmulepi64_si128(x0, k34, 0x00), _mm_clmulepi64_si128(x0, k34, 0x11)));
    x2 = _mm_xor_si128(x2, _mm_xor_si128(_mm_clmulepi64_si128(x1, k34, 0x00), _mm_clmulepi64_si128(x1, k34, 0x11)));
    x3 = _mm_xor_si128(x3, _mm_xor_si128(_mm_clmulepi64_si128(x2, k34, 0x00), _mm_clmulepi64_si128(x2, k34, 0x11)));
    while (n >= 16) {
        x3 = _mm_xor_si128(_mm_loadu_si128((const __m128i *)b),
                           _mm_xor_si128(_mm_clmulepi64_si128(x3, k34, 0x00), _mm_clmulepi64_si128(x3, k34, 0x11)));
        b += 16; n -= 16;
    }
    uint8_t rem[16];
    _mm_storeu_si128((__m128i *)rem, x3);
    uint32_t c = 0;
    for (int i = 0; i < 16; i++) c = crc32_tab[(c ^ rem[i]) & 0xFF] ^ (c >> 8);
    while (n--) c = crc32_tab[(c ^ *b++) & 0xFF] ^ (c >> 8);
    return c;
}
#endif

#if defined(__aarch64__) && defined(__clang__)
#define CPENC_CRC32X(c, w) __builtin_arm_crc32d((c), (w))
#define CPENC_CRC32B(c, b) __builtin_arm_crc32b((c), (b))
#elif defined(__aarch64__) && defined(__GNUC__)
#define CPENC_CRC32X(c, w) __builtin_aarch64_crc32x((c), (w))
#define CPENC_CRC32B(c, b) __builtin_aarch64_crc32b((c), (b))
#endif

#if defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("+crc")))
static uint32_t crc32_arm64(const uint8_t *b, size_t n, uint32_t c) {
    /* 3-way parallel crc32x for blocks >= 3072 bytes to saturate OoO pipelines */
    while (n >= 3072) {
        const size_t blk = 1024;
        const uint8_t *b0 = b, *b1 = b + blk, *b2 = b + 2 * blk;
        uint32_t c0 = c, c1 = 0, c2 = 0;
        for (size_t i = 0; i < blk; i += 8) {
            uint64_t w0, w1, w2;
            memcpy(&w0, b0 + i, 8);
            memcpy(&w1, b1 + i, 8);
            memcpy(&w2, b2 + i, 8);
            c0 = CPENC_CRC32X(c0, w0);
            c1 = CPENC_CRC32X(c1, w1);
            c2 = CPENC_CRC32X(c2, w2);
        }
        c = crc32_shift_zeros(c0, blk) ^ c1;
        c = crc32_shift_zeros(c, blk) ^ c2;
        b += 3 * blk;
        n -= 3 * blk;
    }
    while (n >= 8) {
        uint64_t w; memcpy(&w, b, 8);
        c = CPENC_CRC32X(c, w);
        b += 8; n -= 8;
    }
    while (n--) c = CPENC_CRC32B(c, *b++);
    return c;
}
#endif

static uint32_t crc32_update_raw(uint32_t c, const uint8_t *b, size_t n) {
    pthread_once(&crc32_init_once, crc32_tables_init);
#if defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
    if (crc32_hw_avail) return crc32_arm64(b, n, c);
#elif defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (n >= 64 && crc32_hw_avail) return crc32_pclmul(b, n, c);
#endif
    while (n >= 8) {
        uint32_t lo, hi;
        memcpy(&lo, b, 4); memcpy(&hi, b + 4, 4);
        c ^= lo;
        c = crc32_sb8[7][c & 0xFF] ^ crc32_sb8[6][(c >> 8) & 0xFF] ^
            crc32_sb8[5][(c >> 16) & 0xFF] ^ crc32_sb8[4][c >> 24] ^
            crc32_sb8[3][hi & 0xFF] ^ crc32_sb8[2][(hi >> 8) & 0xFF] ^
            crc32_sb8[1][(hi >> 16) & 0xFF] ^ crc32_sb8[0][hi >> 24];
        b += 8; n -= 8;
    }
    while (n--) c = crc32_tab[(c ^ *b++) & 0xFF] ^ (c >> 8);
    return c;
}

uint32_t cpenc_crc32(const void *p, size_t n) {
    return crc32_update_raw(0xFFFFFFFFu, (const uint8_t *)p, n) ^ 0xFFFFFFFFu;
}

/* ── Incremental CRC-32: O(len + popcount(suf)) with precomputed GF(2) tables ── */
uint32_t cpenc_crc32_combine(uint32_t crc1, uint32_t crc2, size_t len2) {
    if (len2 == 0) return crc1;
    return crc32_shift_zeros(crc1, (uint64_t)len2) ^ crc2;
}

int cpenc_crc32_patch(uint32_t crc, uint32_t *out,
                      const void *oldp, const void *newp,
                      size_t len, uint64_t off, uint64_t total) {
    if (!out || len == 0 || off > total || len > total - off) return -1;
    const uint8_t *a = (const uint8_t *)oldp;
    const uint8_t *b = (const uint8_t *)newp;
    uint8_t d[4096];
    uint32_t dc = 0;
    size_t rem = len;
    while (rem > 0) {
        size_t chunk = rem > sizeof(d) ? sizeof(d) : rem;
        for (size_t i = 0; i < chunk; i++) d[i] = (uint8_t)(a[i] ^ b[i]);
        dc = crc32_update_raw(dc, d, chunk);
        a += chunk; b += chunk; rem -= chunk;
    }
    *out = crc ^ crc32_shift_zeros(dc, total - off - len);
    return 0;
}
/* Payload length (bytes after the 12-byte header, excluding a v8 trailer).
 * compressed_size always counted "everything after the header", so the only
 * translation a v8 block needs is dropping the 4 trailer bytes. */
static inline size_t cpenc_payload_len(const CPEncHeader *h) {
    return h->version >= 8 ? (size_t)h->compressed_size - 4
                           : (size_t)h->compressed_size;
}
static inline uint32_t ld32le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static inline void st32le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8);
    p[2] = (uint8_t)(v >> 16); p[3] = (uint8_t)(v >> 24);
}

#define HUFF_MAX 12
#define HUFF_WSZ (1<<HUFF_MAX)

/* Hard ceiling on a block's decompressed size.  The format's field is a
 * u32, but nothing in cpenc or cfs ever produces a block anywhere near this:
 * cfs splits files at 64MB and the device layer uses 8MB.  Without a ceiling
 * a 28-byte block claiming 1GB makes the decoder allocate and grind for
 * seconds — fuzzing found that, and it is a denial-of-service knob that a
 * container controls. */
#define CPENC_MAX_BLOCK (256u << 20)

/* How many bytes are left between a cursor and the end of its buffer.
 * `(size_t)(end - p)` is the usual way to write this and it is wrong once p
 * is already past end: the subtraction wraps, the comparison passes, and the
 * "not enough bytes left" guard lets a read through.  Fuzzing found exactly
 * that — h_dec was handed an end 256 bytes BEHIND its cursor and read into a
 * guard page.  Every length check in the decoder uses this now. */
#define REMAIN(p, end) ((p) > (end) ? (size_t)0 : (size_t)((end) - (p)))
#define HUFF_TABSZ (HUFF_WSZ * 2)

/* ── entropy from freq table ─────────────────────────────────
 * fq_ent is called per group (tens of thousands per block); 256 libm
 * log2 calls each would dominate — precompute log2 for the integer
 * count range (segmented groups are <= 64KB so the table covers the
 * hot path; larger counts fall back to log2). */
static double lg2t[65537];
static int lg2_init_done = 0;
static void lg2_init(void) {
    if (lg2_init_done) return;
    for (int i = 0; i <= 65536; i++) lg2t[i] = log2((double)i);
    lg2_init_done = 1;
}
static double fq_ent(const uint32_t fq[256], size_t tot) {
    if(!tot) return 0;
    double h=0;
    double lgt = tot <= 65536 ? lg2t[tot] : log2((double)tot);
    for(int i=0;i<256;i++){
        uint32_t c = fq[i];
        if(c){
            double lc = c <= 65536 ? lg2t[c] : log2((double)c);
            h -= (double)c * (lc - lgt) / (double)tot;
        }
    }
    return h;
}

static double ent(const uint8_t *p, size_t n) {
    uint32_t c[256]={0};
    size_t k = n < 8192 ? n : 8192;
    for(size_t i=0;i<k;i++) c[p[i]]++;
    return fq_ent(c, k);
}

static void tr(const uint8_t *s, uint8_t *d, size_t n, int str) {
    size_t e=n/(size_t)str, end=e*(size_t)str;
    for(int g=0;g<str;g++)
        for(size_t i=(size_t)g;i<end;i+=(size_t)str) *d++=s[i];
    if(end<n) memcpy(d, s+end, n-end);
}
static void ur(const uint8_t *s, uint8_t *d, size_t n, int str) {
    size_t e=n/(size_t)str, end=e*(size_t)str;
    for(int g=0;g<str;g++){
        size_t o=(size_t)g*e;
        for(size_t i=(size_t)g;i<end;i+=(size_t)str) d[i]=s[o++];
    }
    if(end<n) memcpy(d+end, s+end, n-end);
}

static void de(uint8_t *p, size_t n, int o) {
    if(n<2) return;
    while(o--) for(size_t i=n-1;i>0;i--) p[i]-=p[i-1];
}
static void dd(uint8_t *p, size_t n, int o) {
    if(n<2) return;
#if defined(__aarch64__) && !defined(CPENC_SCALAR_DD)
    /* Prefix sum via path doubling inside each 16-byte lane (Kogge-Stone):
     * four shift+add steps replace the 16-step serial carry chain. */
    while(o--) ne_undelta1(p, n);
#else
    while(o--) for(size_t i=1;i<n;i++) p[i]+=p[i-1];
#endif
}

static int ds(const uint8_t *p, size_t n) {
    size_t k=n<1024?n:1024;
    uint8_t t[1024], d[1024];
    int bs=1; double be=1e99;
    int cd[4]={1,2,4,8};
    for(int ci=0;ci<4;ci++){
        int s=cd[ci]; if(k<(size_t)s*4) continue;
        size_t e=k/(size_t)s;
        tr(p,t,k,s);
        for(int g=0;g<s;g++){uint8_t *q=t+(size_t)g*e; d[g*e]=q[0];
            for(size_t j=1;j<e;j++) d[g*e+j]=q[j]-q[j-1];}
        double ev=ent(d,k); if(ev<be){be=ev;bs=s;}
    }
    return bs;
}

/* ── vector-space features (algebraic classification) ─────────────
 * The block is a vector x over Z_256.  Instead of trial-compressing every
 * candidate, measure the quantities the linear operators act on:
 *
 *   z    = #{i : x[i] == x[i-1]} / (n-1)      sparsity of the difference
 *                                              vector Dx  -> delta family
 *   a_k  = #{i : x[i] == x[i-k]} / (n-k)      lag-k equality (autocorrelation
 *                                              of the value vector) -> stride
 *   w    = repeated 4-byte windows            collision rate of the window
 *                                              vector w_i -> match layer
 *
 * w is exactly the "f(x1)=f(x2)" statistic: it counts how often two
 * positions of the window vector take the same value.  All of this is
 * O(n) counting on a bounded sample, with no histogram and no trial. */
typedef struct { double z, a1, a2, a4, a8, w, lr, lr16, lr32, cover, ap1, ap2, rsim, rdup, dapprox, dshape, ml_short, ml_long; double e0, d4; double rho[17]; int kbest; double drho; } VFeat;

/* with_rho: the lag-k correlation is O(16n) 64-bit multiplies and must not
 * run on the hot path; the match-layer gate needs only w, which costs one
 * pass over a 64KB window sample. */
static void vfeat(const uint8_t *p, size_t n, VFeat *f, int with_rho) {
    size_t kmax = with_rho ? (64u << 10) : (16u << 10);
    size_t k = n < kmax ? n : kmax;
    memset(f, 0, sizeof *f);
    if (k < 16) return;
    size_t z = 0, a2 = 0, a4 = 0, a8 = 0;
    for (size_t i = 1; i < 8; i++) {
        uint8_t c = p[i];
        z += (c == p[i-1]);
        if (i >= 2) a2 += (c == p[i-2]);
        if (i >= 4) a4 += (c == p[i-4]);
    }
    for (size_t i = 8; i < k; i++) {
        uint8_t c = p[i];
        z  += (c == p[i-1]);
        a2 += (c == p[i-2]);
        a4 += (c == p[i-4]);
        a8 += (c == p[i-8]);
    }
    f->z = (double)z / (double)(k - 1);
    f->a1 = f->z;
    f->a2 = (double)a2 / (double)(k - 2);
    f->a4 = (double)a4 / (double)(k - 4);
    f->a8 = (double)a8 / (double)(k - 8);

    /* Correlation of the value vector with its lag-k shift.  The peak of
     * rho[k]-rho[k-1] is the structural period (stride); the decay rate is
     * how predictable the block is.  Measured at 512K: f32 peaks at k=4
     * (d=0.17), ELF at k=8 (d=0.10), text is flat. */
    if (with_rho) {
        size_t m = n < (16u << 10) ? n : (16u << 10);
        for (int lag = 1; lag <= 8; lag++) {
            if ((size_t)lag + 16 > m) break;
            uint64_t sxy = 0, sxx = 0, syy = 0;
            for (size_t i = (size_t)lag; i < m; i++) {
                uint64_t a = p[i], b = p[i - lag];
                sxy += a * b; sxx += a * a; syy += b * b;
            }
            double den = sqrt((double)sxx) * sqrt((double)syy);
            f->rho[lag] = den > 0 ? (double)sxy / den : 0;
        }
        for (int lag = 2; lag <= 8; lag++) {
            double d = f->rho[lag] - f->rho[lag - 1];
            if (d > 0.02 && d > f->drho) { f->drho = d; f->kbest = lag; }
        }
    }

    size_t rep = 0, tot = 0;
    if (!with_rho) {
        enum { WB_F = 13, WS_F = 1u << WB_F };
        uint32_t stab[WS_F];
        uint8_t used[WS_F];
        memset(used, 0, sizeof(used));
        for (size_t i = 0; i + 4 <= k; i += 4) {
            uint32_t v; memcpy(&v, p + i, 4);
            uint32_t h = (v * 2654435761u) >> (32 - WB_F);
            for (int pr = 0; pr < 8; pr++) {
                uint32_t idx = (h + (uint32_t)pr) & (WS_F - 1);
                if (!used[idx]) { used[idx] = 1; stab[idx] = v; break; }
                if (stab[idx] == v) { rep++; break; }
            }
            tot++;
        }
    } else {
        enum { WB = 16, WS = 1u << WB };
        uint64_t *tab = calloc(WS, sizeof(uint64_t));
        if (tab) {
            for (size_t i = 0; i + 4 <= k; i += 4) {
                uint32_t v; memcpy(&v, p + i, 4);
                uint64_t key = ((uint64_t)v << 1) | 1u;
                uint32_t h = (v * 2654435761u) >> (32 - WB);
                for (int pr = 0; pr < 8; pr++) {
                    uint64_t *slot = &tab[(h + (uint32_t)pr) & (WS - 1)];
                    if (*slot == 0) { *slot = key; break; }
                    if (*slot == key) { rep++; break; }
                }
                tot++;
            }
            free(tab);
        }
    }
    f->w = tot ? (double)rep / (double)tot : 0;

    /* Region-pair statistics: split the sample into 1KB regions, describe
     * each by (mean value, net slope) and a hash.  rdup = fraction of pairs
     * that are byte-identical (REF's territory); rsim = fraction whose mean
     * and slope are both close (BWT's territory: two different regions with
     * approximately the same f and k). */
    if (with_rho) {
        enum { RG = 1024, RM = 64 };
        size_t nr = k / RG; if (nr > RM) nr = RM;
        if (nr >= 2) {
            double mu[RM]; double sl[RM]; uint64_t hh[RM];
            for (size_t r = 0; r < nr; r++) {
                const uint8_t *q = p + r * RG;
                uint64_t sum = 0, h = 0xcbf29ce484222325ULL;
                for (size_t i = 0; i < RG; i++) {
                    sum += q[i];
                    h = (h ^ q[i]) * 0x100000001b3ULL;
                }
                int net = (int)q[RG-1] - (int)q[0];
                if (net > 127) net -= 256; if (net < -128) net += 256;
                mu[r] = (double)sum / RG;
                sl[r] = (double)net / RG;
                hh[r] = h;
            }
            size_t dup = 0, sim = 0, pairs = 0;
            for (size_t a = 0; a < nr; a++)
                for (size_t b = a + 1; b < nr; b++) {
                    pairs++;
                    if (hh[a] == hh[b]) dup++;
                    double dm = mu[a] - mu[b]; if (dm < 0) dm = -dm;
                    double ds = sl[a] - sl[b]; if (ds < 0) ds = -ds;
                    if (dm <= 8 && ds <= 0.05) sim++;
                }
            if (pairs) { f->rdup = (double)dup / pairs; f->rsim = (double)sim / pairs; }
        }
    }

    /* ap2/ap1 are cheap O(k) counts (no multiplies), so they belong to the
     * default classification path too: they separate REF territory (smooth
     * near-duplicates, ap1/ap2 both high) from context-heavy text where the
     * BWT/local model wins (ap1 and ap2 both low). */
    /* ap2: curvature — how often the slope itself barely changes
     * (|k_i - k_{i-1}| <= 2).  BWT needs BOTH this and ap1: a nearly flat
     * level set that also varies slowly is what turns into long MTF runs. */
    {
        size_t c2 = 0;
        for (size_t i = 2; i < k; i++) {
            int k1 = (int)p[i] - (int)p[i-1];
            int k0 = (int)p[i-1] - (int)p[i-2];
            if (k1 > 127) k1 -= 256; if (k1 < -128) k1 += 256;
            if (k0 > 127) k0 -= 256; if (k0 < -128) k0 += 256;
            int d = k1 - k0; if (d < 0) d = -d;
            if (d <= 2) c2++;
        }
        f->ap2 = (double)c2 / (double)(k - 2);
    }

    /* ap1: how often adjacent values are within +-2 (mod 256) — the
     * "k-neighbourhood approximation" that BWT turns into local runs. */
    {
        size_t ap = 0;
        for (size_t i = 1; i < k; i++) {
            int d = (int)p[i] - (int)p[i-1];
            if (d < 0) d = -d;
            if (d > 128) d = 256 - d;
            if (d <= 2) ap++;
        }
        f->ap1 = (double)ap / (double)(k - 1);
    }

    /* Short-range predictability of the sample: byte entropy e0 and the
     * entropy after a lag-4 delta (d4).  On incrementing numeric tables the
     * lag-4 delta collapses to a tiny alphabet while the raw bytes look
     * nearly uniform; a bare stride-4 transpose cannot see that, so the
     * fast stride-4 path consults e0 - d4 before taking over. */
    {
        uint32_t h0[256] = {0}, h4[256] = {0};
        for (size_t i = 0; i < k; i++) h0[p[i]]++;
        for (size_t i = 4; i < k; i++) h4[(uint8_t)(p[i] - p[i-4])]++;
        f->e0 = fq_ent(h0, k);
        f->d4 = fq_ent(h4, k - 4);
    }

    if (with_rho) {
    /* Match-length histogram from a cheap sampled matcher: the direct
     * "short exact vs long exact" quantity.  Greedy over a 64KB sample,
     * 4-byte hash, chain depth 8, match capped at 256 bytes.  Short means
     * 4 .. 15, long means 16+. */
    {
        enum { MH = 1 << 16, MD = 8, MCAP = 256 };
        int32_t *head = malloc(MH * 4), *chain = malloc(MH * 4);
        if (head && chain) {
            memset(head, 0xFF, MH * 4);
            size_t m = k < (64u << 10) ? k : (64u << 10);
            size_t cshort = 0, clong = 0, tot = 0;
            for (size_t i = 0; i + 4 <= m; i++) {
                uint32_t v; memcpy(&v, p + i, 4);
                uint32_t h = ((v * 2654435761u) >> 16) & (MH - 1);
                int32_t c = head[h]; int best = 0, tries = 0;
                while (c >= 0 && tries < MD) {
                    size_t cd = i - (size_t)c;
                    if (cd && !memcmp(p + c, p + i, 4)) {
                        size_t L = 4;
                        while (L < MCAP && i + L < m && cd + L < i && p[c + L] == p[i + L]) L++;
                        if ((int)L > best) best = (int)L;
                    }
                    c = chain[c & (MH - 1)]; tries++;
                }
                chain[i & (MH - 1)] = head[h]; head[h] = (int32_t)i;
                if (best >= 4) { if (best < 16) cshort++; else clong++; }
                tot++;
            }
            f->ml_short = tot ? (double)cshort / (double)tot : 0;
            f->ml_long  = tot ? (double)clong / (double)tot : 0;
        }
        free(head); free(chain);
    }

    /* Similar-region coverage.  Two different x-intervals are "the same
     * region" when f(x) (level), the local slope amplitude |k|, and the
     * amplitude of k's rate of change |k'| agree.  Each 8-byte block is
     * reduced to that signature; repeated signatures at a different position
     * extended over consecutive blocks give the repeat length in x. */
    {
        enum { BS = 8, MAXB = 8192 };
        size_t nb = k / BS; if (nb > MAXB) nb = MAXB;
        uint8_t sig[MAXB], sig2[MAXB];
        for (size_t b = 0; b < nb; b++) {
            const uint8_t *q = p + b * BS;
            unsigned sum = 0, kacc = 0, k2acc = 0;
            for (int j = 0; j < BS; j++) sum += q[j];
            for (int j = 0; j + 1 < BS; j++) {
                int d = (int)q[j+1] - (int)q[j];
                if (d > 127) d -= 256; if (d < -128) d += 256;
                kacc += (unsigned)(d < 0 ? -d : d);
            }
            for (int j = 0; j + 2 < BS; j++) {
                int d1 = (int)q[j+1] - (int)q[j];
                int d2 = (int)q[j+2] - (int)q[j+1];
                if (d1 > 127) d1 -= 256; if (d1 < -128) d1 += 256;
                if (d2 > 127) d2 -= 256; if (d2 < -128) d2 += 256;
                int dd = d2 - d1;
                k2acc += (unsigned)(dd < 0 ? -dd : dd);
            }
            unsigned m1 = kacc / (BS - 1), m2 = k2acc / (BS - 2);
            unsigned fq  = (sum / BS) >> 4;
            unsigned kq  = m1 == 0 ? 0 : m1 < 4 ? 1 : m1 < 16 ? 2 : 3;
            unsigned k2q = m2 == 0 ? 0 : m2 < 4 ? 1 : m2 < 16 ? 2 : 3;
            sig[b] = (uint8_t)(fq * 16 + kq * 4 + k2q);
        }
        int32_t tab[256]; memset(tab, 0xFF, sizeof tab);
        size_t covered = 0, b = 0;
        while (b < nb) {
            int32_t prev = tab[sig[b]];
            tab[sig[b]] = (int32_t)b;
            if (prev >= 0 && (size_t)prev + 8 <= b) {
                size_t d = b - (size_t)prev, len = 1;
                while (b + len < nb && sig[b + len] == sig[b + len - d]) len++;
                if (len >= 8) { covered += len * BS; b += len; continue; }
            }
            b++;
        }
        f->dapprox = nb ? (double)covered / (double)(nb * BS) : 0;

        /* Level-free variant: same derivative profile at a different level is
         * exactly the "base + constant offset" candidate pool. */
        int32_t tab2[256]; memset(tab2, 0xFF, sizeof tab2);
        size_t cov2 = 0; b = 0;
        while (b < nb) {
            int32_t prev = tab2[sig2[b]];
            tab2[sig2[b]] = (int32_t)b;
            if (prev >= 0 && (size_t)prev + 8 <= b) {
                size_t d = b - (size_t)prev, len = 1;
                while (b + len < nb && sig2[b + len] == sig2[b + len - d]) len++;
                if (len >= 8) { cov2 += len * BS; b += len; continue; }
            }
            b++;
        }
        f->dshape = nb ? (double)cov2 / (double)(nb * BS) : 0;
    }

    /* cover: fraction of the sample covered by greedy exact matches of at
     * least 8 bytes — the "same f, different x" quantity REF wins on.
     * O(n) with one hash table; no output is produced. */
    {
        enum { CB = 16, CS = 1u << CB, NIL = 0xFFFFFFFFu };
        uint32_t *pos = malloc(CS * sizeof(uint32_t));
        if (pos) {
            memset(pos, 0xFF, CS * sizeof(uint32_t));
            size_t i = 0, covered = 0;
            while (i + 8 <= k) {
                uint64_t v; memcpy(&v, p + i, 8);
                uint64_t hh = v * 0xff51afd7ed558ccdULL; hh ^= hh >> 33;
                uint32_t h = (uint32_t)hh & (CS - 1);
                uint32_t prev = pos[h];
                pos[h] = (uint32_t)i;
                size_t len = 0;
                if (prev != NIL && prev < i && memcmp(p + prev, p + i, 8) == 0) {
                    while (i + len < k && p[prev + len] == p[i + len]) len++;
                }
                if (len >= 8) { covered += len; i += len; }
                else i++;
            }
            f->cover = (double)covered / (double)k;
            free(pos);
        }
    }
    }

    if (with_rho) {
    /* Long-range repeat rate: 8-byte windows seen before at a distance
     * greater than 4KB.  This is the statistic that separates the blocks
     * REF wins (tables, repeated templates) from prose, where BWT wins. */
    {
        enum { LB = 17, LS = 1u << LB, NIL = 0xFFFFFFFFu };
        uint32_t *pos = malloc(LS * sizeof(uint32_t));
        if (pos) {
            memset(pos, 0xFF, LS * sizeof(uint32_t));
            size_t lrn = 0, lrt = 0;
            for (size_t i = 0; i + 8 <= k; i += 8) {
                uint64_t v; memcpy(&v, p + i, 8);
                v ^= v >> 33; v *= 0xff51afd7ed558ccdULL; v ^= v >> 33;
                uint32_t h = (uint32_t)v & (LS - 1);
                uint32_t prev = pos[h];
                if (prev != NIL && i - prev > 4096) lrn++;
                pos[h] = (uint32_t)i;
                lrt++;
            }
            f->lr = lrt ? (double)lrn / (double)lrt : 0;
            free(pos);
        }
        /* Longer windows: a repeat of 16 or 32 bytes is a long match, which
         * is what REF wins on, as opposed to the short clustering BWT eats. */
        for (int wlen = 16; wlen <= 32; wlen += 16) {
            enum { LS2 = 1u << 17 };
            uint32_t *p2 = malloc(LS2 * sizeof(uint32_t));
            if (!p2) continue;
            memset(p2, 0xFF, LS2 * sizeof(uint32_t));
            size_t rn2 = 0, rt2 = 0;
            for (size_t i = 0; i + (size_t)wlen <= k; i += 8) {
                uint64_t h = 0xcbf29ce484222325ULL;
                for (int b = 0; b < wlen; b++) h = (h ^ p[i + b]) * 0x100000001b3ULL;
                uint32_t idx = (uint32_t)(h ^ (h >> 32)) & (LS2 - 1);
                uint32_t prev = p2[idx];
                if (prev != 0xFFFFFFFFu && i - prev > 4096) rn2++;
                p2[idx] = (uint32_t)i;
                rt2++;
            }
            double v = rt2 ? (double)rn2 / (double)rt2 : 0;
            if (wlen == 16) f->lr16 = v; else f->lr32 = v;
            free(p2);
        }
    }
    }
}

/* 4-interleaved frequency counter — breaks the per-iteration data dependency
 * chain on fq[], letting modern CPUs execute 4 increments in parallel.
 * Measured ~2-3× faster than single-stream fq[p[i]]++ on aarch64. */
static inline __attribute__((always_inline)) void freq256(const uint8_t *p, size_t n, uint32_t fq[256]) {
    uint32_t a[256]={0},b[256]={0},c[256]={0},d[256]={0};
    size_t i=0;
    /* Main loop: 16 bytes per iteration, 4 independent streams */
    for(;i+16<=n;i+=16){
        a[p[i  ]]++; b[p[i+1]]++; c[p[i+2]]++; d[p[i+3]]++;
        a[p[i+4]]++; b[p[i+5]]++; c[p[i+6]]++; d[p[i+7]]++;
        a[p[i+8]]++; b[p[i+9]]++; c[p[i+10]]++; d[p[i+11]]++;
        a[p[i+12]]++; b[p[i+13]]++; c[p[i+14]]++; d[p[i+15]]++;
    }
    for(;i+4<=n;i+=4){a[p[i]]++;b[p[i+1]]++;c[p[i+2]]++;d[p[i+3]]++;}
    /* Tail bytes must land in a[] — writing fq[] directly would be
     * clobbered by the merge below, silently dropping the last 1-3
     * bytes' frequencies (breaks Huffman/LUT for non-4-aligned sizes). */
    for(;i<n;i++) a[p[i]]++;
    /* Merge */
    for(int j=0;j<256;j++) fq[j]=a[j]+b[j]+c[j]+d[j];
}

/* ── Huffman engine ──────────────────────────────────────────── */
typedef struct { uint32_t f; int sym; } HPair;
static void hp_push(HPair *h,int *n,uint32_t f,int sym){
    int i=(*n)++;while(i>0&&h[(i-1)/2].f>f){h[i]=h[(i-1)/2];i=(i-1)/2;}
    h[i].f=f;h[i].sym=sym;
}
static HPair hp_pop(HPair *h,int *n){
    HPair r=h[0];h[0]=h[--(*n)];int i=0;
    while(2*i+1<*n){int c=2*i+1;if(c+1<*n&&h[c+1].f<h[c].f)c++;if(h[i].f<=h[c].f)break;HPair t=h[i];h[i]=h[c];h[c]=t;i=c;}
    return r;
}
static void hlens(const uint32_t fq[256],uint8_t lens[256]){
    memset(lens,0,256);
    uint32_t f[256];
    memcpy(f, fq, sizeof(f));
    /* Code lengths are the tree depths, which are already optimal for the
     * frequencies they were built from — no canonical re-assignment is
     * needed (and one would only be correct if the depth histogram were
     * untouched).
     *
     * Depth is capped by flattening the distribution when it exceeds
     * HUFF_MAX: halve every nonzero frequency and rebuild.  The previous
     * approach (a hand-rolled JPEG K.3 rebalance) did `cnt[i] -= 2;
     * cnt[i+1] += 1`, which loses one symbol per iteration instead of
     * preserving the count — for a bell-shaped byte distribution with 30
     * over-long codes that dropped 18 of 85 symbols, and the leftovers
     * were then all forced to 12 bits: 5.42 bits/symbol against an
     * entropy of 3.63 (48% worse than the 3.67 the tree actually gave). */
    for (int attempt = 0; attempt < 40; attempt++) {
        HPair heap[512]; int n=0;
        for(int i=0;i<256;i++) if(f[i]) hp_push(heap,&n,f[i],i);
        if(n==0) return;
        if(n==1){lens[heap[0].sym]=1;return;}
        int left[512],right[512],next_id=256;
        memset(left,-1,sizeof(left)); memset(right,-1,sizeof(right));
        while(n>1){HPair a=hp_pop(heap,&n),b=hp_pop(heap,&n);left[next_id]=a.sym;right[next_id]=b.sym;hp_push(heap,&n,a.f+b.f,next_id++);}
        int root=heap[0].sym,q[512],qh=0,qt=0,depth[512];
        memset(depth,0,sizeof(depth));
        q[qt++]=root; depth[root]=0;
        /* Leaf depths are set here from their parent's depth; re-visiting
         * a leaf in the BFS would recompute d = depth[v]+1 and add 1 to
         * every symbol's code length (a long-standing -1 bit/symbol
         * penalty). */
        while(qh<qt){int v=q[qh++];
            if(v>=256){int d=depth[v]+1;
                if(left[v]>=0){depth[left[v]]=d;q[qt++]=left[v];}
                if(right[v]>=0){depth[right[v]]=d;q[qt++]=right[v];}
            }
        }
        int maxd = 0;
        for (int i = 0; i < 256; i++) if (depth[i] > maxd) maxd = depth[i];
        if (maxd <= HUFF_MAX) {
            for (int i = 0; i < 256; i++) lens[i] = (uint8_t)depth[i];
            return;
        }
        for (int i = 0; i < 256; i++) if (f[i]) f[i] = (f[i] + 1) >> 1;
    }
    /* unreachable in practice (uniform frequencies give depth <= 8) */
    for (int i = 0; i < 256; i++) if (fq[i]) lens[i] = HUFF_MAX;
}
static void hcodes(const uint8_t lens[256],uint16_t code[256],uint8_t bits[256]){
    /* On the decode side `lens` comes straight off the wire (h_dec_p copies
     * 256 bytes of the stream into it), so it is untrusted: lengths above
     * HUFF_MAX are not a code this decoder can build, and indexing cnt[] and
     * next[], both 16 entries, with them walked off the stack.  Treat those
     * symbols as absent instead — the decoder then fails to match them and
     * returns -1, which is the answer a corrupt block deserves.  Encoder
     * callers are unaffected: hlens() never emits more than HUFF_MAX. */
    uint8_t l2[256];
    for(int i=0;i<256;i++) l2[i] = (lens[i] <= HUFF_MAX) ? lens[i] : 0;
    int cnt[16]={0};for(int i=0;i<256;i++)if(l2[i])cnt[l2[i]]++;
    uint32_t cur=0;uint16_t next[16];
    for(int L=1;L<=15;L++){next[L]=(uint16_t)cur;cur=(cur+(uint32_t)cnt[L])<<1;if(cur>65535)cur=65535;}
    for(int i=0;i<256;i++){if(l2[i]){code[i]=next[l2[i]]++;bits[i]=l2[i];}else{code[i]=0;bits[i]=0;}}
}
static uint32_t h_enc_raw(const uint8_t *d, size_t n,
                          const uint16_t code[256], const uint8_t bits[256],
                          uint8_t *op) {
    uint8_t *bst = op;
    uint64_t buf = 0;
    int cnt = 0;
    size_t i = 0;
    /* 2-symbol unroll with 32-bit MSB flush: cnt <= 31 + 2*12 = 55 <= 64 */
    for (; i + 2 <= n; i += 2) {
        int s0 = d[i], s1 = d[i + 1];
        int b0 = bits[s0], b1 = bits[s1];
        buf = (buf << b0) | code[s0];
        buf = (buf << b1) | code[s1];
        cnt += b0 + b1;
        if (cnt >= 32) {
            cnt -= 32;
            uint32_t w = __builtin_bswap32((uint32_t)(buf >> cnt));
            memcpy(op, &w, 4);
            op += 4;
        }
    }
    for (; i < n; i++) {
        int s = d[i];
        buf = (buf << bits[s]) | code[s];
        cnt += bits[s];
        if (cnt >= 32) {
            cnt -= 32;
            uint32_t w = __builtin_bswap32((uint32_t)(buf >> cnt));
            memcpy(op, &w, 4);
            op += 4;
        }
    }
    while (cnt >= 8) { cnt -= 8; *op++ = (uint8_t)(buf >> cnt); }
    if (cnt > 0) *op++ = (uint8_t)(buf << (8 - cnt));
    return (uint32_t)(op - bst);
}

#define HUFF4_MIN_N 4096
static uint32_t h_enc(const uint8_t *d,size_t n,const uint8_t lens[256],const uint16_t code[256],const uint8_t bits[256],uint8_t *ob,size_t cap){
    if(cap < 264 + n + 32) return 0;
    memcpy(ob, lens, 256);
    ob[256]=n&0xFF;ob[257]=(n>>8)&0xFF;ob[258]=(n>>16)&0xFF;ob[259]=(uint8_t)(n>>24);
    uint8_t *bst = ob + 264;
    if (n >= HUFF4_MIN_N) {
        /* v9 4-stream interleaved Huffman: bit 31 of bsl marks 4-stream layout:
         * [u32 l0][u32 l1][u32 l2][stream0][stream1][stream2][stream3]
         * Shares the single 256-byte lens[] table (+12B overhead total). */
        size_t q = n >> 2;
        uint8_t *op = bst + 12;
        uint32_t l0 = h_enc_raw(d,         q,         code, bits, op); op += l0;
        uint32_t l1 = h_enc_raw(d + q,     q,         code, bits, op); op += l1;
        uint32_t l2 = h_enc_raw(d + 2 * q, q,         code, bits, op); op += l2;
        uint32_t l3 = h_enc_raw(d + 3 * q, n - 3 * q, code, bits, op); op += l3;
        bst[0]=(uint8_t)l0; bst[1]=(uint8_t)(l0>>8); bst[2]=(uint8_t)(l0>>16); bst[3]=(uint8_t)(l0>>24);
        bst[4]=(uint8_t)l1; bst[5]=(uint8_t)(l1>>8); bst[6]=(uint8_t)(l1>>16); bst[7]=(uint8_t)(l1>>24);
        bst[8]=(uint8_t)l2; bst[9]=(uint8_t)(l2>>8); bst[10]=(uint8_t)(l2>>16); bst[11]=(uint8_t)(l2>>24);
        uint32_t bsl = (12u + l0 + l1 + l2 + l3) | 0x80000000u;
        ob[260]=(uint8_t)bsl; ob[261]=(uint8_t)(bsl>>8); ob[262]=(uint8_t)(bsl>>16); ob[263]=(uint8_t)(bsl>>24);
        return (uint32_t)(op - ob);
    }
    uint32_t bsl = h_enc_raw(d, n, code, bits, bst);
    ob[260]=(uint8_t)bsl; ob[261]=(uint8_t)(bsl>>8); ob[262]=(uint8_t)(bsl>>16); ob[263]=(uint8_t)(bsl>>24);
    return 264u + bsl;
}

static int h_dec(const uint8_t **sp,const uint8_t *end,uint8_t *dst,size_t n);
static _Thread_local int t_in_worker = 0;
/* ── segment-size policy ────────────────────────────────────────
 * The encoder splits a large block into independently decodable sub-blocks.
 * The size used to be the CPENC_SEG_SIZE compile-time constant; it is now a
 * process-wide setting so a caller can trade ratio against per-segment
 * decode granularity.  The setting must stay a pure function of the
 * configuration: the determinism note at the segmentation branch below
 * explains why it may not be derived from the thread count.
 *
 * 0 means "not configured", which keeps the built-in default.  The range is
 * bounded because below 4KB the per-segment header/length-table overhead
 * dominates (and the decoder's max-segment bound assumes 4KB).  The upper
 * bound is the default, not 8MB, because a segment larger than the default
 * buys nothing and costs: measured on 8MB blocks, 512KB -> 1MB/2MB leaves the
 * ratio byte-identical (segments are then themselves segmented by the
 * 2x rule below, at 64KB inside), while a one-segment decode gets 2.3-8x
 * slower and whole-block throughput drops 14-20%.  So the knob only turns
 * down; CPENC_CHUNK keeps its old unclamped semantics for benchmarks.
 * Rounding down to a power of two makes the split arithmetic exact and keeps
 * the documented sizes stable: a caller asking for 100KB gets 64KB back, not
 * a size that happens to depend on the input. */
/* How many times smaller a whole-block candidate must be before a
 * random-access caller gives up the segment split for it.  See the comment at
 * the match candidate in the segmentation branch. */
#define CPENC_RA_MAX_TRADEOFF 4u
#define SEG_CFG_MIN (4u << 10)
#define SEG_CFG_MAX CPENC_SEG_SIZE
static size_t seg_cfg;          /* 0 = CPENC_SEG_SIZE */
size_t cpenc_set_segment_size(size_t bytes) {
    if (bytes == 0) { seg_cfg = 0; return CPENC_SEG_SIZE; }
    if (bytes < SEG_CFG_MIN) bytes = SEG_CFG_MIN;
    if (bytes > SEG_CFG_MAX) bytes = SEG_CFG_MAX;
    size_t p = 1;
    while (p <= bytes / 2) p <<= 1;     /* floor to a power of two */
    seg_cfg = p;
    return p;
}
size_t cpenc_segment_size(void) {
    return seg_cfg ? seg_cfg : CPENC_SEG_SIZE;
}

/* ── per-call encoder policy ────────────────────────────────────
 * CPENC_F_RANDOM_ACCESS belongs to one top-level call, not to the process:
 * the same process may write a disk (which must stay sliceable) and a file
 * (which need not be).  It is carried in thread-local state across the
 * nested calls a block makes, and cleared for them, because a segment is
 * already inside the split the flag exists to preserve. */
static _Thread_local int t_enc_depth;   /* nesting of compress calls */
static _Thread_local int t_enc_ra;      /* policy of the current chain */
/* ── segment-level parallelism ─────────────────────────────────
 * v5 segments are independent: compress/decompress them across
 * threads.  Opt-in: default auto (only for enough segments),
 * CPENC_THREADS=N forces N, CPENC_NO_THREADS=1 forces 1 (PRoot's
 * scheduler can wedge under load — the env fallback stays). */
static int seg_threads(size_t n_seg) {
    /* default single-threaded: PRoot's scheduler penalizes threads,
     * and small blocks lose to thread setup.  CPENC_THREADS=N opts in
     * (real hardware / servers); CPENC_NO_THREADS=1 forces off. */
    const char *ts = getenv("CPENC_THREADS");
    if (t_in_worker) return 1;      /* never spawn threads inside a worker */
    if (getenv("CPENC_NO_THREADS")) return 1;
    if (!ts) return 1;
    int n = atoi(ts);
    if (n < 1) return 1;
    if (n > 16) n = 16;
    if ((size_t)n > n_seg) n = (int)n_seg;
    return n;
}
typedef struct { const uint8_t *src; size_t len; uint8_t *out; size_t cap; size_t outlen; int rc; int mo; } SegEncJob;
int cpenc_compress_impl(const void *sv, size_t sl, void *dv, size_t *dl,
                        int mo, int no_bwt, int no_lz);
/* Persistent workers with a shared counter.  Creating and joining a
 * thread per batch of segments cost 59-127us per thread on the phone
 * (measured), and an 8MB block has 128 segments — 8-16ms of thread
 * management against ~44ms of actual compression, which is why 3 cores
 * bought only 19%.  Now `nthr` threads are created once per block. */
typedef struct {
    const uint8_t *src; size_t sl; size_t n_seg; size_t seg_sz;
    SegEncJob *jobs; size_t next;
    pthread_mutex_t mtx; int mo; int no_bwt; int no_lz;
} SegPool;
static void *seg_pool_worker(void *arg) {
    SegPool *p = arg;
    for (;;) {
        pthread_mutex_lock(&p->mtx);
        size_t k = p->next < p->n_seg ? p->next++ : (size_t)-1;
        pthread_mutex_unlock(&p->mtx);
        if (k == (size_t)-1) break;
        SegEncJob *j = &p->jobs[k];
        size_t off = k * p->seg_sz;
        size_t len = p->sl - off;
        if (len > p->seg_sz) len = p->seg_sz;
        size_t dl = j->cap;
        j->src = p->src + off; j->len = len; j->mo = p->mo;
        t_in_worker++;                 /* no nested pools */
        j->rc = cpenc_compress_impl(j->src, j->len, j->out, &dl, j->mo, p->no_bwt, p->no_lz);
        t_in_worker--;
        j->outlen = dl;
    }
    return NULL;
}
typedef struct { const uint8_t *src; size_t clen; uint8_t *out; size_t cap; size_t outlen; int rc; } SegDecJob;
/* Output capacity for one segment of a segmented block.  The header's
 * original_size describes what the sub-block decodes to, EXCEPT for a
 * hex-wrapped one: there the declared size is the folded hex buffer, and the
 * text it restores to is up to twice as long.  Sizing the buffer from the
 * declaration alone made every hex segment inside a segmented block
 * undecodable - the restore did not fit and the length check then failed. */
static size_t seg_out_cap(const uint8_t *src, size_t declared) {
    if (src[3] == CPENC_STRIDE_HEX) return 2 * declared + 16;
    return declared;
}

static void *seg_dec_worker(void *arg) {
    SegDecJob *j = arg;
    size_t dl = j->cap;
    t_in_worker++;                    /* a nested segmented block must not
                                       * spawn its own pool inside a worker */
    j->rc = cpenc_decompress(j->src, j->clen, j->out, &dl);
    t_in_worker--;
    j->outlen = dl;
    return NULL;
}
/* ── const+exceptions sub-block (subtag 4): [len u32][cval u8][nex u32]
 *    [pos LEB128][val u8] each — for streams dominated by one symbol ── */
static int sub5_encode(uint8_t **po, const uint8_t *edd, const uint8_t *sym,
                       size_t n, const uint32_t cnt[256]) {
    uint8_t *out = *po;
    uint32_t dom = 0, domv = 0;
    for (int i = 0; i < 256; i++) if (cnt[i] > dom) { dom = cnt[i]; domv = (uint32_t)i; }
    if (out + 9 > edd) return -1;
    *out++ = (uint8_t)(n & 0xFF); *out++ = (uint8_t)((n >> 8) & 0xFF);
    *out++ = (uint8_t)((n >> 16) & 0xFF); *out++ = (uint8_t)((n >> 24) & 0xFF);
    *out++ = (uint8_t)domv;
    uint32_t nex = (uint32_t)n - dom;
    *out++ = (uint8_t)(nex & 0xFF); *out++ = (uint8_t)((nex >> 8) & 0xFF);
    *out++ = (uint8_t)((nex >> 16) & 0xFF); *out++ = (uint8_t)((nex >> 24) & 0xFF);
    for (size_t k = 0; k < n; k++) {
        if (sym[k] != (uint8_t)domv) {
            uint32_t pos = (uint32_t)k;
            uint8_t lb[4]; int ln = 0;
            do { lb[ln++] = (uint8_t)(pos & 0x7F); pos >>= 7;
                 if (pos) lb[ln-1] |= 0x80; } while (pos);
            for (int b2 = 0; b2 < ln; b2++) { if (out >= edd) return -1; *out++ = lb[b2]; }
            if (out >= edd) return -1;
            *out++ = sym[k];
        }
    }
    *po = out;
    return 0;
}
static int sub5_decode(const uint8_t **pp, const uint8_t *edd, uint8_t *out,
                       size_t outcap, uint32_t *plen) {
    const uint8_t *p = *pp;
    if (REMAIN(p,edd) < 9) return -1;
    uint32_t len = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24); p += 4;
    if (len > outcap) return -1;
    uint8_t cval = *p++;
    uint32_t nex = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24); p += 4;
    if (nex > len) return -1;
    memset(out, cval, len);
    for (uint32_t i = 0; i < nex; i++) {
        uint32_t pos = 0; int sh2 = 0;
        for (;;) {
            if (p >= edd) return -1;
            uint8_t b = *p++;
            pos |= (uint32_t)(b & 0x7F) << sh2;
            if (!(b & 0x80)) break;
            sh2 += 7;
            if (sh2 >= 28) return -1;
        }
        if (pos >= len) return -1;
        if (p >= edd) return -1;
        out[pos] = *p++;
    }
    *pp = p;
    *plen = len;
    return 0;
}
/* ── reference layer (stride 0xFB) ───────────────────────────────
 * Emit "N bytes equal what is D back" instead of the literals.  This is
 * the piece the delta/RLE tag family cannot express — RLE handles runs of
 * one value, tag5 a constant base, but a repeated *line* needs a
 * reference to an earlier region.  Logs are exactly that: a fixed
 * template repeated per record, which is why xz beats us 40x there while
 * we beat it 13x on structured tables.
 *
 * There is no dictionary: the reference points into the output produced
 * so far (head[]/chain[] are only a position index for finding
 * candidates).  The token stream is then compressed by the normal
 * machinery, so literals and tags still go through the same
 * delta/transpose/Huffman/RLE pipeline:
 *   [0][len LEB128][len bytes]                        literal run
 *   [1][len LEB128][dist LEB128]                      exact reference
 *   [2][len][dist][nex][(gap)(val)]*nex               base + patches
 * Greedy parse over a 64K-entry hash chain; distances therefore cap at
 * the chain window, which is ample for line- and record-level repeats. */
#define REF_LAZY 1
#define REF_MINM   4
/* Approximate match ("base + exceptions"): a base that is nearly, not
 * exactly, equal — the log/record case where a long body repeats with a
 * few fields changed.  Only taken when the base is long and the
 * differences sparse; on short lines (where exact matching already
 * decomposes the template into matches plus literals) merging costs more
 * than it saves and steals the anchors later matches need.  Measured:
 * 1KB records +23%, 2KB records +65%; logs and text unchanged. */
#define REF_MAXMIS  8
#define REF_APPMIN  128
#define REF_APPDIV  64
#define REF_HBITS  16
#define REF_HSZ    (1u << REF_HBITS)
#define REF_HMASK  (REF_HSZ - 1)
#define REF_MAXTRY 16   /* real data is insensitive to depth (logs, records,
                        * source all identical at 8..64); only the synthetic
                        * word-soup loses ratio, 6.49x -> 5.79x, while
                        * throughput gains 40%+ */
static uint32_t ref_h4(const uint8_t *p) {
    uint32_t v = (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
                 ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
    return (v * 2654435761u) >> (32 - REF_HBITS);
}
static int leb_put(uint8_t *p, uint32_t v) {
    int n = 0;
    do { uint8_t b = (uint8_t)(v & 0x7F); v >>= 7; if (v) b |= 0x80; p[n++] = b; } while (v);
    return n;
}
static int leb_len(uint32_t v) { int n = 1; while (v >= 128) { v >>= 7; n++; } return n; }
/* Exact byte size of the subtag-4 (const+exceptions) encoding of one
 * sub-stream: [len u32][cval u8][nex u32] + per exception (pos LEB)(val). */
static size_t sub5_abs_size(const uint32_t cnt[256], const uint8_t *sym, size_t n) {
    uint32_t dom = 0, domv = 0;
    for (int i = 0; i < 256; i++) if (cnt[i] > dom) { dom = cnt[i]; domv = (uint32_t)i; }
    size_t sz = 9;
    for (size_t k = 0; k < n; k++)
        if (sym[k] != (uint8_t)domv) sz += (size_t)leb_len((uint32_t)k) + 1;
    return sz;
}
/* Choose the cheapest subtag (0 const, 1 LUT, 2 Huffman, 3 RAW, 4 const+
 * exceptions) for the RLE runs/vals sub-streams and return its EXACT
 * encoded size, including the subtag byte.  The estimate and the emit
 * both call this, so a group's tag-4 bid is its real byte count — the old
 * inline estimates used floor-plus-slack and an entropy guess, and could
 * under- or overbid by thousands of bytes on long streams. */
static int sub_choose(const uint32_t cnt[256], const uint8_t *sym, size_t n, size_t *psz) {
    int nz = 0; for (int i = 0; i < 256; i++) if (cnt[i]) nz++;
    if (nz <= 1) { *psz = 7; return 0; }   /* st+len u32+val+nz-1 */
    int bits = 1; while ((1 << bits) < nz && bits < HUFF_MAX) bits++;
    size_t sz_lut = 6 + (size_t)nz + ((size_t)n * (size_t)bits + 7) / 8;
    uint8_t lens[256]; hlens(cnt, lens);
    size_t hbits = 0;
    for (int i = 0; i < 256; i++) if (cnt[i]) hbits += (size_t)cnt[i] * lens[i];
    size_t sz_h = 1 + 264 + (hbits + 7) / 8;
    size_t sz_raw = 5 + n;
    size_t sz_s5 = 1 + sub5_abs_size(cnt, sym, n);
    int st = 1; size_t best = sz_lut;
    if (sz_h < best) { best = sz_h; st = 2; }
    if (sz_raw < best) { best = sz_raw; st = 3; }
    if (sz_s5 < best) { best = sz_s5; st = 4; }
    *psz = best;
    return st;
}
/* Build the tag-4 (RLE) streams for a zero-heavy group: run lengths,
 * nonzero values, escaped 8-bit run stream, exact payload size, and the
 * chosen subtag for each sub-stream.  Selection and emit both call this,
 * so a group's RLE bid is the size it will actually occupy. */
static int rle_build(const uint8_t *gp, size_t gs,
                     uint32_t **pruns, uint8_t **pvls, size_t *pnv,
                     uint8_t **pr8, size_t *pnr8, size_t *psz,
                     int *pst_r, int *pst_v) {
    /* Sized for the worst case, not for what the caller's zero-density
     * gate happens to guarantee: the run count is bounded by the number
     * of non-zero bytes plus one, and relying on that gate made the
     * buffer overflow the moment anyone loosened it (found by an audit
     * that relaxed fq[0] > gs/2 to gs/8 and crashed here on records). */
    uint32_t *runs = malloc((gs+2)*sizeof(uint32_t));
    uint8_t *vls = malloc(gs);
    if (!runs || !vls) { free(runs); free(vls); return -1; }
    size_t nr = 0, nv = 0, i;
    if (gp[0] != 0) runs[nr++] = 0;
    for (i = 0; i < gs;) {
        if (gp[i] == 0) {
            size_t j = i; while (j < gs && gp[j] == 0) j++;
            runs[nr++] = (uint32_t)(j - i); i = j;
        } else {
            if (i > 0 && gp[i-1] != 0) runs[nr++] = 0;
            vls[nv++] = gp[i]; i++;
        }
    }
    uint8_t *r8 = malloc(nr*5+2);
    if (!r8) { free(runs); free(vls); return -1; }
    size_t nr8 = 0;
    for (size_t k = 0; k < nr; k++) {
        if (runs[k] < 255) r8[nr8++] = (uint8_t)runs[k];
        else {
            r8[nr8++] = 255;
            uint32_t r = runs[k] - 255;
            do { uint8_t b = (uint8_t)(r & 0x7F); r >>= 7;
                 if (r) b |= 0x80;
                 r8[nr8++] = b; } while (r);
        }
    }
    uint32_t rq[256] = {0}; for (size_t k = 0; k < nr8; k++) rq[r8[k]]++;
    uint32_t vq[256] = {0}; for (size_t k = 0; k < nv; k++) vq[vls[k]]++;
    size_t s_r, s_v;
    *pst_r = sub_choose(rq, r8, nr8, &s_r);
    *pst_v = sub_choose(vq, vls, nv, &s_v);
    *psz = s_r + s_v;
    *pruns = runs; *pvls = vls; *pr8 = r8;
    *pnv = nv; *pnr8 = nr8;
    return 0;
}
/* Tag 6 (bit planes): split the group into its 8 bit planes.  Each plane
 * is stored one of three ways, and the marker byte says which:
 *   0 constant — one value byte;
 *   1 packed   — pn bytes, bit i of byte i>>3 is plane bit i;
 *   2 sparse   — 4-byte count, then (LEB gap, byte) per nonzero packed
 *                byte; stores the plane's minority when it is the 1s;
 *   3 sparse, inverted — like 2, the minority is the 0s; the decoder
 *                inverts the plane after unpacking.
 * Exact payload size, filling mk[8] so the emit can reuse the decision.
 * Constant and near-constant planes are the win: quantisation scale
 * factors (E8M0) have 7 planes that barely move, while a byte Huffman
 * code must still pay for the bits that do. */
static void plane_pack(const uint8_t *gp, size_t gs, int b, uint8_t *pk) {
    size_t i = 0;
    for (; i + 8 <= gs; i += 8) {
        pk[i >> 3] = (uint8_t)(((gp[i  ] >> b) & 1)       | ((gp[i+1] >> b) & 1) << 1 |
                               ((gp[i+2] >> b) & 1) << 2  | ((gp[i+3] >> b) & 1) << 3 |
                               ((gp[i+4] >> b) & 1) << 4  | ((gp[i+5] >> b) & 1) << 5 |
                               ((gp[i+6] >> b) & 1) << 6  | ((gp[i+7] >> b) & 1) << 7);
    }
    if (i < gs) {
        uint8_t v = 0;
        for (int j = 0; i + (size_t)j < gs; j++)
            v |= (uint8_t)(((gp[i + (size_t)j] >> b) & 1) << j);
        pk[i >> 3] = v;
    }
}
static size_t bitplane_plan(const uint8_t *gp, size_t gs, const size_t bcnt[8],
                            uint8_t mk[8]) {
    size_t pn = (gs + 7) / 8;
    uint8_t *pk = malloc(pn ? pn : 1);
    if (!pk) return (size_t)-1;
    size_t sz = 8;                        /* marker bytes */
    for (int b = 0; b < 8; b++) {
        size_t o = bcnt[b];
        if (o == 0 || o == gs) { mk[b] = 0; sz += 1; continue; }
        /* A set byte costs at least 2 bytes and holds at most 8 minority
         * bits, so a plane with a dense minority cannot go sparse — decide
         * that from the counts and skip packing it (random data lands here
         * for all 8 planes). */
        {
            size_t mn0 = o < gs - o ? o : gs - o;
            if (4 + 2 * ((mn0 + 7) / 8) >= pn) { mk[b] = 1; sz += pn; continue; }
        }
        plane_pack(gp, gs, b, pk);
        int inv = (o > gs - o);           /* minority are zeros */
        if (inv) for (size_t i = 0; i < pn; i++) pk[i] ^= 0xFF;
        size_t nz = 0;
        for (size_t i = 0; i < pn; i++) nz += (pk[i] != 0);
        size_t sp = pn;
        /* every set byte costs at least 2 bytes, so below this the gaps
         * cannot possibly beat the packed form — skip the walk when they
         * cannot (packed planes are the common case) */
        if (4 + 2 * nz < pn) {
            sp = 4; uint32_t prev = 0;
            for (size_t i = 0; i < pn; i++) if (pk[i]) {
                sp += (size_t)leb_len((uint32_t)i - prev) + 1;
                prev = (uint32_t)i;
            }
        }
        if (sp < pn) { mk[b] = (uint8_t)(inv ? 3 : 2); sz += sp; }
        else { mk[b] = 1; sz += pn; }
    }
    free(pk);
    return sz;
}
/* Returns token-stream length, or 0 if the block is not worth matching. */
/* Read-only longest-match search at position i (no hash insertion), so
 * the lazy step below can look one byte ahead without disturbing the
 * chain.  Same walk as the greedy loop it replaces. */
typedef struct { int32_t h0, h1; } RefSlot;
static __thread RefSlot t_ref_ht[REF_HSZ];

static inline void ref_find_slot(const uint8_t *s, size_t n, size_t i,
                                 const RefSlot *ht, uint32_t hh,
                                 int *bestp, size_t *bestdp) {
    int best = 0; size_t bestd = 0;
    if (__builtin_expect(i + REF_MINM <= n, 1)) {
        uint32_t iv; memcpy(&iv, s + i, 4);
        RefSlot sl = ht[hh];
        int32_t cands[2] = { sl.h0, sl.h1 };
        for (int tries = 0; tries < 2; tries++) {
            int32_t c = cands[tries];
            if (c < 0) break;
            size_t cd = i - (size_t)c;
            uint32_t cv; memcpy(&cv, s + c, 4);
            if (cd && cv == iv) {
                if (best && i + (size_t)best < n && s[c + best] != s[i + best]) continue;
                size_t L = 4;
                while (i + L + 8 <= n) {
                    uint64_t a, b;
                    memcpy(&a, s + c + L, 8); memcpy(&b, s + i + L, 8);
                    uint64_t diff = a ^ b;
                    if (diff) { L += (size_t)(__builtin_ctzll(diff) >> 3); goto done_ext; }
                    L += 8;
                }
                while (i + L < n && s[c + L] == s[i + L]) L++;
            done_ext:
                if ((int)L > best) { best = (int)L; bestd = cd; }
            }
        }
    }
    *bestp = best; *bestdp = bestd;
}

static size_t ref_encode(const uint8_t *s, size_t n, uint8_t *t, size_t cap) {
    if (n < 256) return 0;
    RefSlot *ht = t_ref_ht;
    memset(ht, 0xFF, REF_HSZ * sizeof(RefSlot));
    size_t ti = 0, i = 0, lit0 = 0, miss = 0;
    int fail = 0;
    while (i < n && !fail) {
        int best = 0; size_t bestd = 0;
        uint32_t hh = (i + REF_MINM <= n) ? ref_h4(s + i) : 0;
        ref_find_slot(s, n, i, ht, hh, &best, &bestd);
        if (REF_LAZY && best >= REF_MINM && best < 8 && i + 1 + REF_MINM <= n) {
            int best2 = 0; size_t bestd2 = 0;
            uint32_t hh2 = ref_h4(s + i + 1);
            ref_find_slot(s, n, i + 1, ht, hh2, &best2, &bestd2);
            if (best2 > best) {
                ht[hh].h1 = ht[hh].h0;
                ht[hh].h0 = (int32_t)i;
                i++;
                continue;
            }
        }
        if (best >= REF_MINM) {
            size_t alen = 0; int ane = 0;
            uint32_t aeoff[REF_MAXMIS]; uint8_t aeval[REF_MAXMIS];
            if (bestd && best >= 16) {
                size_t c = i - bestd, k = 0, lastgood = 0; int ne = 0;
                while (i + k < n && c + k < i) {
                    if (s[i + k] == s[c + k]) { k++; lastgood = k; }
                    else {
                        if (ne >= REF_MAXMIS) break;
                        aeoff[ne] = (uint32_t)k; aeval[ne] = s[i + k]; ne++; k++;
                    }
                }
                while (ne > 0 && aeoff[ne - 1] >= lastgood) ne--;
                if (lastgood >= REF_APPMIN && (size_t)ne * REF_APPDIV < lastgood) {
                    alen = lastgood; ane = ne;
                }
            }
            long cex = 1 + leb_len((uint32_t)bestd) + leb_len((uint32_t)best);
            long capx = 0;
            if (alen) {
                capx = 1 + leb_len((uint32_t)bestd) + leb_len((uint32_t)alen) + leb_len((uint32_t)ane);
                uint32_t prev = 0;
                for (int k = 0; k < ane; k++) { capx += leb_len(aeoff[k] - prev) + 1; prev = aeoff[k]; }
            }
            int use_ap = (alen && (long)alen - capx > (long)best - cex);
            size_t mlen = use_ap ? alen : (size_t)best;

            size_t ll = i - lit0;
            if (ll) {
                if (ti + 1 + 5 + ll > cap) { fail = 1; break; }
                t[ti++] = 0;
                ti += (size_t)leb_put(t + ti, (uint32_t)ll);
                memcpy(t + ti, s + lit0, ll); ti += ll;
            }
            if (ti + 1 + 5 + 5 + 5 + (size_t)ane * 6 > cap) { fail = 1; break; }
            if (use_ap) {
                t[ti++] = 2;
                ti += (size_t)leb_put(t + ti, (uint32_t)alen);
                ti += (size_t)leb_put(t + ti, (uint32_t)bestd);
                ti += (size_t)leb_put(t + ti, (uint32_t)ane);
                uint32_t prev = 0;
                for (int k = 0; k < ane; k++) {
                    ti += (size_t)leb_put(t + ti, aeoff[k] - prev);
                    t[ti++] = aeval[k];
                    prev = aeoff[k];
                }
            } else {
                t[ti++] = 1;
                ti += (size_t)leb_put(t + ti, (uint32_t)best);
                ti += (size_t)leb_put(t + ti, (uint32_t)bestd);
            }
            /* Insert match start + sampled interior points (avoids 32 inserts on short matches) */
            ht[hh].h1 = ht[hh].h0;
            ht[hh].h0 = (int32_t)i;
            if (mlen > 4) {
                size_t step = (mlen > 16) ? (mlen >> 2) : 2;
                for (size_t k = step; k < mlen; k += step) {
                    size_t p = i + k;
                    if (p + REF_MINM <= n) {
                        uint32_t hp = ref_h4(s + p);
                        ht[hp].h1 = ht[hp].h0;
                        ht[hp].h0 = (int32_t)p;
                    }
                }
            }
            i += mlen; lit0 = i; miss = 0;
        } else {
            if (i + REF_MINM <= n) {
                ht[hh].h1 = ht[hh].h0;
                ht[hh].h0 = (int32_t)i;
            }
            miss++;
            size_t adv = 1 + (miss >> 4);
            if (adv > 16) adv = 16;
            i += adv;
        }
    }
    if (!fail) {
        size_t ll = n - lit0;
        if (ll) {
            if (ti + 1 + 5 + ll > cap) fail = 1;
            else {
                t[ti++] = 0;
                ti += (size_t)leb_put(t + ti, (uint32_t)ll);
                memcpy(t + ti, s + lit0, ll); ti += ll;
            }
        }
    }
    return fail ? 0 : ti;
}
/* Ultra-fast L1-resident LZ encoder for <=16 KiB random-access pages (zswap/swap).
 * Uses an 8 KiB stack hash table (4096 x int16_t) instead of 512 KiB, emitting
 * the exact standard CPENC_STRIDE_REF v1 token stream (zero format change). */
static size_t ref_encode_small(const uint8_t *s, size_t n, uint8_t *t, size_t cap) {
    if (n < 64 || n > 16384) return 0;
    int16_t ht[4096];
    memset(ht, 0xFF, sizeof(ht));
    size_t ti = 0, i = 0, lit0 = 0, miss = 0;
    while (i + 4 <= n) {
        uint32_t iv; memcpy(&iv, s + i, 4);
        uint32_t hh = (iv * 2654435761u) >> 20;
        int16_t c = ht[hh];
        ht[hh] = (int16_t)i;
        if (c >= 0) {
            size_t cu = (size_t)c;
            uint32_t cv; memcpy(&cv, s + cu, 4);
            if (cv == iv && i > cu) {
                size_t L = 4;
                while (i + L + 8 <= n) {
                    uint64_t a, b;
                    memcpy(&a, s + cu + L, 8); memcpy(&b, s + i + L, 8);
                    uint64_t diff = a ^ b;
                    if (diff) { L += (size_t)(__builtin_ctzll(diff) >> 3); goto sm_done; }
                    L += 8;
                }
                while (i + L < n && s[cu + L] == s[i + L]) L++;
            sm_done:;
                size_t dist = i - cu;
                size_t ll = i - lit0;
                if (ll) {
                    if (ti + 1 + 3 + ll > cap) return 0;
                    t[ti++] = 0;
                    if (ll < 128) t[ti++] = (uint8_t)ll;
                    else ti += (size_t)leb_put(t + ti, (uint32_t)ll);
                    memcpy(t + ti, s + lit0, ll); ti += ll;
                }
                if (ti + 1 + 6 > cap) return 0;
                t[ti++] = 1;
                if (L < 128) t[ti++] = (uint8_t)L;
                else ti += (size_t)leb_put(t + ti, (uint32_t)L);
                if (dist < 128) t[ti++] = (uint8_t)dist;
                else ti += (size_t)leb_put(t + ti, (uint32_t)dist);
                /* Insert one interior anchor on longer matches */
                if (L >= 8 && i + (L >> 1) + 4 <= n) {
                    size_t p = i + (L >> 1);
                    uint32_t pv; memcpy(&pv, s + p, 4);
                    ht[(pv * 2654435761u) >> 20] = (int16_t)p;
                }
                i += L; lit0 = i; miss = 0;
                continue;
            }
        }
        miss++;
        i += 1 + (miss >> 5);
    }
    size_t ll = n - lit0;
    if (ll) {
        if (ti + 1 + 3 + ll > cap) return 0;
        t[ti++] = 0;
        if (ll < 128) t[ti++] = (uint8_t)ll;
        else ti += (size_t)leb_put(t + ti, (uint32_t)ll);
        memcpy(t + ti, s + lit0, ll); ti += ll;
    }
    return ti;
}

static int ref_decode(const uint8_t *t, size_t tn, uint8_t *out, size_t outn) {
    size_t ti = 0, o = 0;
    while (ti < tn) {
        uint8_t tag = t[ti++];
        if (__builtin_expect(ti >= tn, 0)) return -1;
        uint32_t len = t[ti++];
        if (__builtin_expect(len & 0x80, 0)) {
            len &= 0x7F; int sh = 7;
            for (;;) {
                if (ti >= tn || sh > 28) return -1;
                uint8_t b = t[ti++];
                len |= (uint32_t)(b & 0x7F) << sh;
                if (!(b & 0x80)) break;
                sh += 7;
            }
        }
        if (tag == 0) {
            if (__builtin_expect(ti + len > tn || o + len > outn, 0)) return -1;
            if (__builtin_expect(len <= 16 && ti + 16 <= tn && o + 16 <= outn, 1))
                memcpy(out + o, t + ti, 16);
            else
                memcpy(out + o, t + ti, len);
            o += len; ti += len;
        } else if (__builtin_expect(tag == 1, 1)) {
            if (__builtin_expect(ti >= tn, 0)) return -1;
            uint32_t dist = t[ti++];
            if (__builtin_expect(dist & 0x80, 0)) {
                dist &= 0x7F; int sh = 7;
                for (;;) {
                    if (ti >= tn || sh > 28) return -1;
                    uint8_t b = t[ti++];
                    dist |= (uint32_t)(b & 0x7F) << sh;
                    if (!(b & 0x80)) break;
                    sh += 7;
                }
            }
            if (__builtin_expect(!dist || dist > o || o + len > outn, 0)) return -1;
            const uint8_t *srcm = out + o - dist;
            uint8_t *dstm = out + o;
            if (__builtin_expect(dist >= 16 && len <= 16 && o + 16 <= outn, 1)) {
                memcpy(dstm, srcm, 16);
            } else if (dist >= len) {
                memcpy(dstm, srcm, len);
            } else if (dist >= 8) {
                uint32_t k = 0;
                for (; k + 8 <= len; k += 8) memcpy(dstm + k, srcm + k, 8);
                for (; k < len; k++) dstm[k] = srcm[k];
            } else if (dist == 1) {
                memset(dstm, srcm[0], len);
            } else {
                for (uint32_t k = 0; k < len; k++) dstm[k] = srcm[k];
            }
            o += len;
        } else if (tag == 2) {
            uint32_t dist = 0; int sh = 0;
            for (;;) {
                if (ti >= tn || sh > 28) return -1;
                uint8_t b = t[ti++];
                dist |= (uint32_t)(b & 0x7F) << sh;
                if (!(b & 0x80)) break;
                sh += 7;
            }
            if (!dist || dist > o || o + len > outn) return -1;
            if (dist >= len) memcpy(out + o, out + o - dist, len);
            else for (uint32_t k = 0; k < len; k++) out[o + k] = out[o + k - dist];
            uint32_t nex = 0; sh = 0;
            for (;;) {
                if (ti >= tn || sh > 28) return -1;
                uint8_t b = t[ti++];
                nex |= (uint32_t)(b & 0x7F) << sh;
                if (!(b & 0x80)) break;
                sh += 7;
            }
            uint32_t prev = 0;
            for (uint32_t e = 0; e < nex; e++) {
                uint32_t gap = 0; sh = 0;
                for (;;) {
                    if (ti >= tn || sh > 28) return -1;
                    uint8_t b = t[ti++];
                    gap |= (uint32_t)(b & 0x7F) << sh;
                    if (!(b & 0x80)) break;
                    sh += 7;
                }
                prev += gap;
                if (prev >= len || ti >= tn) return -1;
                out[o + prev] = t[ti++];
            }
            o += len;
        } else return -1;
    }
    return o == outn ? 0 : -1;
}

#define REF2_NSUB 6
#define REF2_HDR  (4 + 8 * REF2_NSUB)
static size_t ref_split2(const uint8_t *tok, size_t tn, uint8_t *col,
                         size_t plen[REF2_NSUB]) {
    size_t nt = 0, nl = 0, ndl = 0, ndh = 0, ne = 0, nx = 0, ti = 0;
    if (!col) {
    while (ti < tn) {                                  /* pass 1: sizes */
        uint8_t tag = tok[ti++]; nt++;
        uint32_t len = 0; int sh = 0;
        while (1) {
            uint8_t b = tok[ti++]; nl++;
            len |= (uint32_t)(b & 0x7F) << sh;
            if (!(b & 0x80)) break;
            sh += 7;
        }
        if (tag == 0) { nx += len; ti += len; }
        else {
            uint32_t dist = 0; sh = 0;
            while (1) {
                uint8_t b = tok[ti++];
                dist |= (uint32_t)(b & 0x7F) << sh;
                if (!(b & 0x80)) break;
                sh += 7;
            }
            ndl += 2;                                  /* dist low 16 bits */
            uint32_t dh = dist >> 16;                  /* dist high bits */
            do { ndh++; dh >>= 7; } while (dh);
            if (tag == 2) {
                uint32_t nex = 0; int sh = 0;
                while (1) {
                    uint8_t b = tok[ti++]; ne++;
                    nex |= (uint32_t)(b & 0x7F) << sh;
                    if (!(b & 0x80)) break;
                    sh += 7;
                }
                for (uint32_t e = 0; e < nex; e++) {
                    while (1) { uint8_t b = tok[ti++]; ne++; if (!(b & 0x80)) break; }
                    ne++; ti++;                        /* exception value byte */
                }
            }
        }
    }
    plen[0] = nt; plen[1] = nl; plen[2] = ndl; plen[3] = ndh; plen[4] = ne; plen[5] = nx;
    return nt + nl + ndl + ndh + ne + nx;
    }
    nt = plen[0]; nl = plen[1]; ndl = plen[2]; ndh = plen[3]; ne = plen[4]; nx = plen[5];
    uint8_t *ct = col, *cl = col + nt, *cdl = col + nt + nl,
            *cdh = col + nt + nl + ndl, *ce = col + nt + nl + ndl + ndh,
            *cx = col + nt + nl + ndl + ndh + ne;
    size_t q1 = 0, q2 = 0, q3 = 0, q4 = 0, q5 = 0, q6 = 0; ti = 0;
    while (ti < tn) {                                  /* pass 2: fill */
        uint8_t tag = tok[ti++]; ct[q1++] = tag;
        uint32_t len = 0; int sh = 0;
        while (1) {
            uint8_t b = tok[ti++];
            cl[q2++] = b;
            len |= (uint32_t)(b & 0x7F) << sh;
            if (!(b & 0x80)) break;
            sh += 7;
        }
        if (tag == 0) { memcpy(cx + q6, tok + ti, len); q6 += len; ti += len; }
        else {
            uint32_t dist = 0; sh = 0;
            while (1) {
                uint8_t b = tok[ti++];
                dist |= (uint32_t)(b & 0x7F) << sh;
                if (!(b & 0x80)) break;
                sh += 7;
            }
            cdl[q3++] = (uint8_t)dist; cdl[q3++] = (uint8_t)(dist >> 8);
            uint32_t dh = dist >> 16;
            do { uint8_t b = dh & 0x7F; dh >>= 7; if (dh) b |= 0x80; cdh[q4++] = b; } while (dh);
            if (tag == 2) {
                uint32_t nex = 0; int sh = 0;
                while (1) {
                    uint8_t b = tok[ti++];
                    ce[q5++] = b;
                    nex |= (uint32_t)(b & 0x7F) << sh;
                    if (!(b & 0x80)) break;
                    sh += 7;
                }
                for (uint32_t e = 0; e < nex; e++) {
                    while (1) { uint8_t b = tok[ti++]; ce[q5++] = b; if (!(b & 0x80)) break; }
                    ce[q5++] = tok[ti++];
                }
            }
        }
    }
    return nt + nl + ndl + ndh + ne + nx;
}
/* Pack tok[0..tn) into out; returns payload size or 0 on failure. */
static size_t ref_pack2(const uint8_t *tok, size_t tn, uint8_t *out, size_t cap, int mo) {
    if (tn < 16) return 0;
    size_t plen[REF2_NSUB];
    size_t colsz = ref_split2(tok, tn, NULL, plen);
    uint8_t *col = malloc(colsz + 64);
    if (!col) return 0;
    ref_split2(tok, tn, col, plen);
    size_t off[REF2_NSUB]; { size_t a = 0; for (int i = 0; i < REF2_NSUB; i++) { off[i] = a; a += plen[i]; } }
    uint8_t *blk[REF2_NSUB] = {0}; size_t blen[REF2_NSUB] = {0};
    size_t tot = REF2_HDR; int ok = 1;
    for (int i = 0; i < REF2_NSUB && ok; i++) {
        size_t bc = cpenc_max_compressed_size(plen[i]) + 64;
        uint8_t *bb = malloc(bc);
        if (!bb) { ok = 0; break; }
        size_t cl = bc;
        if (cpenc_compress_impl(col + off[i], plen[i], bb, &cl, 0, 1, 1)) {
            free(bb); ok = 0; break;
        }
        blk[i] = bb; blen[i] = cl;
        tot += blen[i];
    }
    if (ok && tot <= cap) {
        out[0]=(uint8_t)tn; out[1]=(uint8_t)(tn>>8); out[2]=(uint8_t)(tn>>16); out[3]=(uint8_t)(tn>>24);
        for (int i = 0; i < REF2_NSUB; i++) {
            uint32_t c = (uint32_t)blen[i], u = (uint32_t)plen[i];
            out[4+4*i+0]=(uint8_t)c; out[4+4*i+1]=(uint8_t)(c>>8); out[4+4*i+2]=(uint8_t)(c>>16); out[4+4*i+3]=(uint8_t)(c>>24);
            out[28+4*i+0]=(uint8_t)u; out[28+4*i+1]=(uint8_t)(u>>8); out[28+4*i+2]=(uint8_t)(u>>16); out[28+4*i+3]=(uint8_t)(u>>24);
        }
        size_t w = REF2_HDR;
        for (int i = 0; i < REF2_NSUB; i++) { memcpy(out + w, blk[i], blen[i]); w += blen[i]; }
    } else ok = 0;
    for (int i = 0; i < REF2_NSUB; i++) free(blk[i]);
    free(col);
    return ok ? tot : 0;
}

/* Single-pass L2-resident 1-probe LZ encoder that emits directly into the 6
 * REF2 columns (zero interleaved tok buffer, zero ref_split2 double pass).
 * Produces a 100% standard CPENC_STRIDE_REF2 bitstream. */
static __thread int32_t t_ref_ht1[16384];

/* Zero-recursion direct sub-column encoder: skips lag/stride/delta/bitplane/dom
 * competition completely and emits a standard v8 stride=1 or RAW block + CRC32. */
static uint32_t h_enc_seg(const uint8_t *d, size_t n, uint8_t *ob, size_t cap);
static int huff_segmented(size_t n);
static size_t huff_size_exact(const uint8_t *p, size_t n, const uint32_t fq[256]);
static int ref_emit_subcol(const uint8_t *s, size_t n, uint8_t *d, size_t *dl, int col_id) {
    if (*dl < CPENC_HEADER_SIZE + 8) return -1;
    if (n == 0) {
        memset(d, 0, CPENC_HEADER_SIZE);
        hdr_put(d, CPENC_STRIDE_RAW, 0, 4);
        st32le(d + CPENC_HEADER_SIZE, cpenc_crc32(s, 0));
        *dl = CPENC_HEADER_SIZE + 4;
        return 0;
    }
    if (n < 64) {
        if (*dl < CPENC_HEADER_SIZE + 1 + n + 4) return -1;
        hdr_put(d, CPENC_STRIDE_RAW, (uint32_t)n, (uint32_t)(1 + n + 4));
        d[CPENC_HEADER_SIZE] = CPENC_LAG_NONE;
        memcpy(d + CPENC_HEADER_SIZE + 1, s, n);
        st32le(d + CPENC_HEADER_SIZE + 1 + n, cpenc_crc32(s, n));
        *dl = CPENC_HEADER_SIZE + 1 + n + 4;
        return 0;
    }
    /* cdl (col 2, low 16-bit offsets) is often near-uniform; quick 2KB entropy check */
    if (col_id == 2 && n >= 2048 && ent(s, 2048) > 7.45) {
        if (*dl < CPENC_HEADER_SIZE + 1 + n + 4) return -1;
        hdr_put(d, CPENC_STRIDE_RAW, (uint32_t)n, (uint32_t)(1 + n + 4));
        d[CPENC_HEADER_SIZE] = CPENC_LAG_NONE;
        memcpy(d + CPENC_HEADER_SIZE + 1, s, n);
        st32le(d + CPENC_HEADER_SIZE + 1 + n, cpenc_crc32(s, n));
        *dl = CPENC_HEADER_SIZE + 1 + n + 4;
        return 0;
    }
    uint32_t fq[256];
    freq256(s, n, fq);
    int nz = 0;
    for (int i = 0; i < 256; i++) if (fq[i]) nz++;

    uint8_t *out = d + CPENC_HEADER_SIZE;
    uint8_t *edd = d + *dl - 4;
    if (out + 2 >= edd) return -1;
    *out++ = CPENC_LAG_NONE;
    *out++ = 0; /* order 0 */

    if (nz <= 1) {
        uint8_t val = 0;
        for (int i = 0; i < 256; i++) if (fq[i]) { val = (uint8_t)i; break; }
        if (out + 7 > edd) return -1;
        *out++ = 0; /* tag 0: constant */
        *out++ = (uint8_t)(n); *out++ = (uint8_t)(n >> 8);
        *out++ = (uint8_t)(n >> 16); *out++ = (uint8_t)(n >> 24);
        *out++ = val;
        *out++ = 0;
    } else if (col_id == 0 && nz <= 2) {
        /* ct (col 0) is binary (0/1): direct 1-bit LUT pack, zero Huffman needed */
        int bits = 1;
        uint8_t lut[2] = {0, 0}, rev[256] = {0};
        int li = 0;
        for (int i = 0; i < 256 && li < nz; i++) if (fq[i]) { lut[li] = (uint8_t)i; rev[i] = (uint8_t)li; li++; }
        size_t need = 1 + 6 + (size_t)nz + (n + 7) / 8 + 1;
        if ((size_t)(edd - out) < need) return -1;
        *out++ = 1; /* tag 1: LUT */
        *out++ = (uint8_t)(n); *out++ = (uint8_t)(n >> 8);
        *out++ = (uint8_t)(n >> 16); *out++ = (uint8_t)(n >> 24);
        *out++ = (uint8_t)(nz - 1);
        for (int i = 0; i < nz; i++) *out++ = lut[i];
        uint64_t enc_buf = 0; int enc_bc = 0;
        for (size_t i = 0; i < n; i++) {
            enc_buf |= (uint64_t)rev[s[i]] << enc_bc;
            enc_bc += bits;
            if (enc_bc >= 8) { *out++ = (uint8_t)(enc_buf & 0xFF); enc_buf >>= 8; enc_bc -= 8; }
        }
        if (enc_bc > 0) *out++ = (uint8_t)(enc_buf & 0xFF);
    } else {
        size_t sz_h = huff_size_exact(s, n, fq);
        if (sz_h < 4 + n) {
            if (out + 1 >= edd) return -1;
            *out++ = 2; /* tag 2: Huffman */
            uint32_t used;
            if (huff_segmented(n)) {
                used = h_enc_seg(s, n, out, (size_t)(edd - out));
            } else {
                uint8_t lens[256]; uint16_t code[256]; uint8_t bits[256];
                hlens(fq, lens); hcodes(lens, code, bits);
                used = h_enc(s, n, lens, code, bits, out, (size_t)(edd - out));
            }
            if (used == 0 || (size_t)(edd - out) < used) return -1;
            out += used;
        } else {
            if ((size_t)(edd - out) < 5 + n) return -1;
            *out++ = 3; /* tag 3: RAW group */
            *out++ = (uint8_t)(n); *out++ = (uint8_t)(n >> 8);
            *out++ = (uint8_t)(n >> 16); *out++ = (uint8_t)(n >> 24);
            memcpy(out, s, n);
            out += n;
        }
    }
    uint32_t pl_len = (uint32_t)(out - (d + CPENC_HEADER_SIZE));
    hdr_put(d, 1, (uint32_t)n, pl_len + 4);
    st32le(out, cpenc_crc32(s, n));
    *dl = CPENC_HEADER_SIZE + (size_t)pl_len + 4;
    return 0;
}

static __thread uint8_t *t_fast_slab = NULL;
static __thread size_t   t_fast_slab_cap = 0;
static uint8_t *fast_slab_get(size_t need) {
    if (need <= t_fast_slab_cap && t_fast_slab) return t_fast_slab;
    size_t ncap = need < (2u << 20) ? (2u << 20) : need;
    uint8_t *p = realloc(t_fast_slab, ncap);
    if (!p) return NULL;
    t_fast_slab = p;
    t_fast_slab_cap = ncap;
    return p;
}

static size_t ref_pack2_cols(uint8_t *cols[REF2_NSUB], const size_t plen[REF2_NSUB],
                             size_t tn, uint8_t *out, size_t cap) {
    if (tn < 16 || cap < REF2_HDR) return 0;
    size_t blen[REF2_NSUB] = {0};
    size_t w = REF2_HDR;
    for (int i = 0; i < REF2_NSUB; i++) {
        if (w >= cap) return 0;
        size_t cl = cap - w;
        if (ref_emit_subcol(cols[i], plen[i], out + w, &cl, i)) return 0;
        blen[i] = cl;
        w += cl;
    }
    out[0]=(uint8_t)tn; out[1]=(uint8_t)(tn>>8); out[2]=(uint8_t)(tn>>16); out[3]=(uint8_t)(tn>>24);
    for (int i = 0; i < REF2_NSUB; i++) {
        uint32_t c = (uint32_t)blen[i], u = (uint32_t)plen[i];
        out[4+4*i+0]=(uint8_t)c; out[4+4*i+1]=(uint8_t)(c>>8); out[4+4*i+2]=(uint8_t)(c>>16); out[4+4*i+3]=(uint8_t)(c>>24);
        out[28+4*i+0]=(uint8_t)u; out[28+4*i+1]=(uint8_t)(u>>8); out[28+4*i+2]=(uint8_t)(u>>16); out[28+4*i+3]=(uint8_t)(u>>24);
    }
    return w;
}

static size_t ref_try_fast2(const uint8_t *s, size_t sl, uint8_t *d, size_t cap,
                            size_t base_len) {
    if (sl < 4096) return 0;
    size_t max_tok = sl / 2 + 32;
    size_t cap_ct  = max_tok;
    size_t cap_cl  = max_tok + sl / 64 + 64;
    size_t cap_cdl = (sl / 4 + 16) * 2;
    size_t cap_cdh = (sl / 4 + 16) * 3;
    size_t cap_cx  = sl + 32;
    size_t cap_pl  = sl + sl / 8 + 4096;
    uint8_t *slab = fast_slab_get(cap_ct + cap_cl + cap_cdl + cap_cdh + cap_cx + cap_pl);
    if (!slab) return 0;
    uint8_t *ct  = slab;
    uint8_t *cl  = ct + cap_ct;
    uint8_t *cdl = cl + cap_cl;
    uint8_t *cdh = cdl + cap_cdl;
    uint8_t *cx  = cdh + cap_cdh;
    uint8_t *pl  = cx + cap_cx;

    int32_t *ht = t_ref_ht1;
    memset(ht, 0xFF, sizeof(t_ref_ht1));
    size_t q1 = 0, q2 = 0, q3 = 0, q4 = 0, q6 = 0;
    size_t i = 0, lit0 = 0, miss = 0;
    const size_t limit = sl - 4;
    while (i <= limit) {
        uint32_t iv; memcpy(&iv, s + i, 4);
        uint32_t hh = (iv * 2654435761u) >> 18;
        int32_t c = ht[hh];
        ht[hh] = (int32_t)i;
        if (c >= 0) {
            uint32_t cv; memcpy(&cv, s + c, 4);
            if (cv == iv && (size_t)c < i) {
                size_t dist = i - (size_t)c;
                size_t L = 4;
                while (i + L + 8 <= sl) {
                    uint64_t a, b;
                    memcpy(&a, s + c + L, 8); memcpy(&b, s + i + L, 8);
                    uint64_t diff = a ^ b;
                    if (diff) { L += (size_t)(__builtin_ctzll(diff) >> 3); goto done_ext_f; }
                    L += 8;
                }
                while (i + L < sl && s[c + L] == s[i + L]) L++;
            done_ext_f:;
                size_t ll = i - lit0;
                if (ll) {
                    ct[q1++] = 0;
                    if (__builtin_expect(ll < 128, 1)) cl[q2++] = (uint8_t)ll;
                    else q2 += (size_t)leb_put(cl + q2, (uint32_t)ll);
                    memcpy(cx + q6, s + lit0, ll); q6 += ll;
                }
                ct[q1++] = 1;
                if (__builtin_expect(L < 128, 1)) cl[q2++] = (uint8_t)L;
                else q2 += (size_t)leb_put(cl + q2, (uint32_t)L);
                cdl[q3++] = (uint8_t)dist;
                cdl[q3++] = (uint8_t)(dist >> 8);
                uint32_t dh = (uint32_t)(dist >> 16);
                if (__builtin_expect(dh < 128, 1)) cdh[q4++] = (uint8_t)dh;
                else {
                    do { uint8_t b = (uint8_t)(dh & 0x7F); dh >>= 7; if (dh) b |= 0x80; cdh[q4++] = b; } while (dh);
                }
                i += L;
                if (L >= 8 && i - 2 <= limit) {
                    uint32_t tv; memcpy(&tv, s + i - 2, 4);
                    ht[(tv * 2654435761u) >> 18] = (int32_t)(i - 2);
                }
                lit0 = i;
                miss = 0;
                continue;
            }
        }
        miss++;
        size_t adv = 1 + (miss >> 4);
        if (adv > 16) adv = 16;
        i += adv;
    }
    if (lit0 < sl) {
        size_t ll = sl - lit0;
        ct[q1++] = 0;
        if (ll < 128) cl[q2++] = (uint8_t)ll;
        else q2 += (size_t)leb_put(cl + q2, (uint32_t)ll);
        memcpy(cx + q6, s + lit0, ll); q6 += ll;
    }

    size_t tn_est = q1 + q2 + q3 + q4 + q6;
    /* Bail out only when no matches were found; uncompressed column sum tn_est
     * can exceed sl (e.g. ELF) while compressed REF2 is still ~1.6x smaller. */
    if (q3 == 0 || tn_est < 16 || cap <= CPENC_HEADER_SIZE) {
        return 0;
    }

    /* For very sparse/tiny token streams (logs, highly repetitive text),
     * serialize the already-found tokens directly into v1 (0xFB) without
     * re-scanning via ref_encode, avoiding REF2's ~150B column header overhead. */
    if (tn_est < 4096) {
        uint8_t tok_buf[8192];
        size_t tp = 0, p2 = 0, p3 = 0, p4 = 0, p6 = 0;
        int ok_v1 = 1;
        for (size_t k = 0; k < q1; k++) {
            uint8_t tag = ct[k];
            uint32_t len = cl[p2++];
            if (len & 0x80) {
                len &= 0x7F; int sh = 7;
                for (;;) { uint8_t b = cl[p2++]; len |= (uint32_t)(b & 0x7F) << sh; if (!(b & 0x80)) break; sh += 7; }
            }
            if (tp + 16 + (tag == 0 ? len : 0) > sizeof(tok_buf)) { ok_v1 = 0; break; }
            tok_buf[tp++] = tag;
            tp += (size_t)leb_put(tok_buf + tp, len);
            if (tag == 0) {
                memcpy(tok_buf + tp, cx + p6, len); tp += len; p6 += len;
            } else {
                uint32_t dl2 = (uint32_t)cdl[p3] | ((uint32_t)cdl[p3 + 1] << 8); p3 += 2;
                uint32_t dh2 = cdh[p4++];
                if (dh2 & 0x80) {
                    dh2 &= 0x7F; int sh = 7;
                    for (;;) { uint8_t b = cdh[p4++]; dh2 |= (uint32_t)(b & 0x7F) << sh; if (!(b & 0x80)) break; sh += 7; }
                }
                uint32_t dist = dl2 | (dh2 << 16);
                tp += (size_t)leb_put(tok_buf + tp, dist);
            }
        }
        if (ok_v1 && tp > 0 && tp < sl) {
            size_t cl1 = cap_pl;
            if (cpenc_compress_impl(tok_buf, tp, pl, &cl1, 2, 1, 1) == 0) {
                size_t tot = CPENC_HEADER_SIZE + cl1;
                if (tot < base_len && tot <= cap) {
                    hdr_put((uint8_t *)d, CPENC_STRIDE_REF, (uint32_t)sl, (uint32_t)cl1);
                    memcpy(d + CPENC_HEADER_SIZE, pl, cl1);
                    return tot;
                }
            }
        }
    }

    uint8_t *cols[REF2_NSUB] = { ct, cl, cdl, cdh, ct, cx };
    size_t plen[REF2_NSUB]   = { q1, q2, q3, q4, 0, q6 };
    size_t pn = ref_pack2_cols(cols, plen, tn_est, pl, cap_pl);
    if (pn) {
        size_t tot = CPENC_HEADER_SIZE + pn;
        if (tot < base_len && tot <= cap) {
            hdr_put((uint8_t *)d, CPENC_STRIDE_REF2, (uint32_t)sl, (uint32_t)pn);
            memcpy(d + CPENC_HEADER_SIZE, pl, pn);
            return tot;
        }
    }
    return 0;
}
static int ref_decode2(const uint8_t *pl, size_t pln, size_t tn, uint8_t *out, size_t outn) {
    if (pln < REF2_HDR) return -1;
    uint32_t cl[REF2_NSUB], ul[REF2_NSUB];
    size_t tot_u = 0;
    for (int i = 0; i < REF2_NSUB; i++) {
        cl[i] = ld32le(pl + 4 + 4 * i);
        ul[i] = ld32le(pl + 28 + 4 * i);
        if (ul[i] > tn * 4 + 64) return -1;
        tot_u += (size_t)ul[i] + 32; /* 32-byte slack per sub-column for safe wildcopy */
    }
    uint8_t *scratch = malloc(tot_u ? tot_u : 1);
    if (!scratch) return -2;
    uint8_t *ub[REF2_NSUB];
    size_t off = REF2_HDR, soff = 0;
    int rc = 0;
    for (int i = 0; i < REF2_NSUB; i++) {
        if (off + cl[i] > pln) { rc = -1; break; }
        ub[i] = scratch + soff;
        soff += (size_t)ul[i] + 32;
        size_t o = ul[i];
        if (cpenc_decompress(pl + off, cl[i], ub[i], &o) != 0 || o != ul[i]) { rc = -1; break; }
        off += cl[i];
    }
    if (rc == 0) {
        const uint8_t *ct = ub[0], *cln = ub[1], *cdl = ub[2], *cdh = ub[3], *ce = ub[4], *cx = ub[5];
        const size_t ul0 = ul[0], ul1 = ul[1], ul2 = ul[2], ul3 = ul[3], ul4 = ul[4], ul5 = ul[5];
        size_t p1 = 0, p2 = 0, p3 = 0, p4 = 0, p5 = 0, p6 = 0, o = 0;

        /* Fast inner loop while comfortably away from stream & output tails */
        while (p1 < ul0 && o + 32 <= outn) {
            uint8_t tag = ct[p1++];
            if (__builtin_expect(p2 >= ul1, 0)) { rc = -1; goto out2; }
            uint32_t len = cln[p2++];
            if (__builtin_expect(len & 0x80, 0)) {
                len &= 0x7F; int sh = 7;
                for (;;) {
                    if (p2 >= ul1 || sh > 28) { rc = -1; goto out2; }
                    uint8_t b = cln[p2++];
                    len |= (uint32_t)(b & 0x7F) << sh;
                    if (!(b & 0x80)) break;
                    sh += 7;
                }
            }
            if (tag == 0) {
                if (__builtin_expect((size_t)len > ul5 - p6 || (size_t)len > outn - o, 0)) { rc = -1; goto out2; }
                if (__builtin_expect(len <= 16, 1)) {
                    memcpy(out + o, cx + p6, 16);
                } else if (len <= 32) {
                    memcpy(out + o, cx + p6, 16);
                    memcpy(out + o + 16, cx + p6 + 16, 16);
                } else {
                    memcpy(out + o, cx + p6, len);
                }
                o += len; p6 += len;
            } else if (__builtin_expect(tag == 1, 1)) {
                if (__builtin_expect(p3 + 2 > ul2 || p4 >= ul3, 0)) { rc = -1; goto out2; }
                uint16_t dlo; memcpy(&dlo, cdl + p3, 2); p3 += 2;
                uint32_t dh = cdh[p4++];
                if (__builtin_expect(dh & 0x80, 0)) {
                    dh &= 0x7F; int sh = 7;
                    for (;;) {
                        if (p4 >= ul3 || sh > 28) { rc = -1; goto out2; }
                        uint8_t b = cdh[p4++];
                        dh |= (uint32_t)(b & 0x7F) << sh;
                        if (!(b & 0x80)) break;
                        sh += 7;
                    }
                }
                uint32_t dist = (uint32_t)dlo | (dh << 16);
                if (__builtin_expect(!dist || dist > o || (size_t)len > outn - o, 0)) { rc = -1; goto out2; }
                const uint8_t *srcm = out + o - dist;
                uint8_t *dstm = out + o;
                if (__builtin_expect(dist >= 16, 1)) {
                    if (__builtin_expect(len <= 16, 1)) {
                        memcpy(dstm, srcm, 16);
                    } else if (len <= 32) {
                        memcpy(dstm, srcm, 16);
                        memcpy(dstm + 16, srcm + 16, 16);
                    } else if (dist >= len) {
                        memcpy(dstm, srcm, len);
                    } else {
                        uint32_t k = 0;
                        for (; k + 16 <= len; k += 16) memcpy(dstm + k, srcm + k, 16);
                        for (; k < len; k++) dstm[k] = srcm[k];
                    }
                } else if (dist >= 8) {
                    uint32_t k = 0;
                    for (; k + 8 <= len; k += 8) memcpy(dstm + k, srcm + k, 8);
                    for (; k < len; k++) dstm[k] = srcm[k];
                } else if (dist == 1) {
                    memset(dstm, srcm[0], len);
                } else {
                    for (uint32_t k = 0; k < len; k++) dstm[k] = srcm[k];
                }
                o += len;
            } else if (tag == 2) {
                if (__builtin_expect(p3 + 2 > ul2 || p4 >= ul3, 0)) { rc = -1; goto out2; }
                uint16_t dlo; memcpy(&dlo, cdl + p3, 2); p3 += 2;
                uint32_t dh = cdh[p4++];
                if (__builtin_expect(dh & 0x80, 0)) {
                    dh &= 0x7F; int sh = 7;
                    for (;;) {
                        if (p4 >= ul3 || sh > 28) { rc = -1; goto out2; }
                        uint8_t b = cdh[p4++];
                        dh |= (uint32_t)(b & 0x7F) << sh;
                        if (!(b & 0x80)) break;
                        sh += 7;
                    }
                }
                uint32_t dist = (uint32_t)dlo | (dh << 16);
                if (__builtin_expect(!dist || dist > o || (size_t)len > outn - o, 0)) { rc = -1; goto out2; }
                if (dist >= len) memcpy(out + o, out + o - dist, len);
                else for (uint32_t k = 0; k < len; k++) out[o + k] = out[o + k - dist];
                uint32_t nex = 0; int sh = 0;
                for (;;) {
                    if (p5 >= ul4 || sh > 28) { rc = -1; goto out2; }
                    uint8_t b = ce[p5++];
                    nex |= (uint32_t)(b & 0x7F) << sh;
                    if (!(b & 0x80)) break;
                    sh += 7;
                }
                uint32_t prev = 0;
                for (uint32_t e = 0; e < nex; e++) {
                    uint32_t gap = 0; sh = 0;
                    for (;;) {
                        if (p5 >= ul4 || sh > 28) { rc = -1; goto out2; }
                        uint8_t b = ce[p5++];
                        gap |= (uint32_t)(b & 0x7F) << sh;
                        if (!(b & 0x80)) break;
                        sh += 7;
                    }
                    prev += gap;
                    if (prev >= len || p5 >= ul4) { rc = -1; goto out2; }
                    out[o + prev] = ce[p5++];
                }
                o += len;
            } else { rc = -1; goto out2; }
        }

        /* Exact tail loop for last <32 output bytes */
        while (p1 < ul0) {
            uint8_t tag = ct[p1++];
            if (p2 >= ul1) { rc = -1; goto out2; }
            uint32_t len = cln[p2++];
            if (len & 0x80) {
                len &= 0x7F; int sh = 7;
                for (;;) {
                    if (p2 >= ul1 || sh > 28) { rc = -1; goto out2; }
                    uint8_t b = cln[p2++];
                    len |= (uint32_t)(b & 0x7F) << sh;
                    if (!(b & 0x80)) break;
                    sh += 7;
                }
            }
            if (tag == 0) {
                if (p6 > ul5 || (size_t)len > ul5 - p6 || (size_t)len > outn - o) { rc = -1; goto out2; }
                memcpy(out + o, cx + p6, len);
                o += len; p6 += len;
            } else if (tag == 1 || tag == 2) {
                if (ul2 < 2 || p3 > ul2 - 2 || p4 >= ul3) { rc = -1; goto out2; }
                uint16_t dlo; memcpy(&dlo, cdl + p3, 2); p3 += 2;
                uint32_t dh = cdh[p4++];
                if (dh & 0x80) {
                    dh &= 0x7F; int sh = 7;
                    for (;;) {
                        if (p4 >= ul3 || sh > 28) { rc = -1; goto out2; }
                        uint8_t b = cdh[p4++];
                        dh |= (uint32_t)(b & 0x7F) << sh;
                        if (!(b & 0x80)) break;
                        sh += 7;
                    }
                }
                uint32_t dist = (uint32_t)dlo | (dh << 16);
                if (!dist || dist > o || (size_t)len > outn - o) { rc = -1; goto out2; }
                if (dist >= len) memcpy(out + o, out + o - dist, len);
                else for (uint32_t k = 0; k < len; k++) out[o + k] = out[o + k - dist];
                if (tag == 2) {
                    uint32_t nex = 0; int sh = 0;
                    for (;;) {
                        if (p5 >= ul4 || sh > 28) { rc = -1; goto out2; }
                        uint8_t b = ce[p5++];
                        nex |= (uint32_t)(b & 0x7F) << sh;
                        if (!(b & 0x80)) break;
                        sh += 7;
                    }
                    uint32_t prev = 0;
                    for (uint32_t e = 0; e < nex; e++) {
                        uint32_t gap = 0; sh = 0;
                        for (;;) {
                            if (p5 >= ul4 || sh > 28) { rc = -1; goto out2; }
                            uint8_t b = ce[p5++];
                            gap |= (uint32_t)(b & 0x7F) << sh;
                            if (!(b & 0x80)) break;
                            sh += 7;
                        }
                        prev += gap;
                        if (prev >= len || p5 >= ul4) { rc = -1; goto out2; }
                        out[o + prev] = ce[p5++];
                    }
                }
                o += len;
            } else { rc = -1; goto out2; }
        }
        if (o != outn) rc = -1;
    }
out2:
    free(scratch);
    return rc;
}

static uint64_t ref_h16(const uint8_t *p) {
    uint64_t a, b;
    memcpy(&a, p, 8); memcpy(&b, p + 8, 8);
    a ^= a >> 33; a *= 0xff51afd7ed558ccdULL;
    b ^= b >> 29; b *= 0xc4ceb9fe1a85ec53ULL;
    return (a ^ b) >> 16;
}
/* Fraction of 16-byte windows that repeat elsewhere in the block.  The
 * sample must be chosen by CONTENT, not by position: sampling every k-th
 * byte only sees duplicates whose distance happens to be a multiple of k,
 * so a 29KB prefix repeated at a 32.6KB distance (shared-prefix KV) scored
 * 0.00% against a true duplication of 68% and the whole block lost the
 * match layer.  Keeping one position in 16 by a hash of the bytes there
 * keeps both copies of a repeated region together whatever the distance.
 *
 * The same walk also reports `bestpos`/`bestlen`: the earlier occurrence of
 * the longest match it saw (extension capped at REF_LONG) and its length.
 * Both are used by the profitability probe below.  Sampling at `bestpos`
 * rather than at the head matters for a mixed block (varied source in front
 * of a periodic table): its head is unmatchable, a 256KB head sample scored
 * the reference layer at 17.8x the main path, the layer was skipped and the
 * block lost 114x -> 62x.  A sample drawn from the most repetitive region
 * sees what the matcher will see.  `bestlen` covers the case no sample can:
 * a repeat megabytes away (4 concatenated copies of a 1MB record block
 * score bestlen 65536 but any 256KB window sees only its own copy and
 * looks like ordinary records).
 *
 * The extension is bounded twice: it stops at REF_LONG (past that the
 * "long match" test is already decided) and is only run once per
 * REF_EXT_STRIDE bytes of block, so the walks spread over the whole block
 * instead of piling up on the first hits.  Walking every hit cost libstdc++
 * 2x — it has 36% duplicate windows whose matches run tens of KB, and every
 * one was walked; a fixed count instead missed the long matches entirely on
 * a 4MB concatenated-record block, whose first 128 hits are all short
 * template matches and whose cross-copy matches only start 1MB in. */
#define REF_LONG      (1024u)   /* a match this long is "large-scale structure" */
#define REF_EXT_STRIDE (4096u)  /* walk at most one hit per this many bytes */
static double ref_dup_frac_best(const uint8_t *s, size_t n, size_t *bestpos,
                                size_t *bestlenp) {
    if (n < 4096 || n > 0x7FFFFFF0u) { *bestpos = 0; *bestlenp = 0; return 0.0; }
    int32_t *tab = malloc(65536 * sizeof(int32_t));
    if (!tab) { *bestpos = 0; *bestlenp = 0; return 1.0; }  /* OOM: permissive */
    for (int i = 0; i < 65536; i++) tab[i] = -1;
    size_t hits = 0, tot = 0, bestlen = 0, last_ext = (size_t)-1;
    *bestpos = 0;
    for (size_t i = 0; i + 16 <= n; i += 4) {           /* 4-byte grid: repeats
        * of binary data land on it, and the scan costs a quarter as much */
        uint32_t v; memcpy(&v, s + i, 4);
        if (((v * 2654435761u) >> 28) != 0) continue;   /* 1 in 16, by content */
        uint32_t h = (uint32_t)(ref_h16(s + i) & 0xFFFF);
        int32_t p = tab[h];
        if (p >= 0 && memcmp(s + (size_t)p, s + i, 16) == 0) {
            hits++;
            if (bestlen < REF_LONG && (last_ext == (size_t)-1 ||
                                       i - last_ext >= REF_EXT_STRIDE)) {
                last_ext = i;
                size_t L = 16;
                while (L < REF_LONG && i + L < n && s[(size_t)p + L] == s[i + L]) L++;
                if (L > bestlen) { bestlen = L; *bestpos = (size_t)p; }
            }
        } else tab[h] = (int32_t)i;
        tot++;
    }
    free(tab);
    *bestlenp = bestlen;
    return tot ? (double)hits / (double)tot : 0.0;
}
/* Compressed size of the reference path over the first S bytes of s: the
 * matcher followed by the normal machinery on its token stream.  0 if the
 * sample cannot be matched at all (token stream no smaller than the input). */
static size_t ref_sample_size(const uint8_t *s, size_t S, int mo) {
    size_t tcap = S + S / 64 + 64;
    uint8_t *tok = malloc(tcap);
    if (!tok) return 0;
    size_t tn = ref_encode(s, S, tok, tcap);
    size_t tot = 0;
    if (tn && tn < S) {
        size_t bcap = cpenc_max_compressed_size(tn) + 64;
        uint8_t *bb = malloc(bcap);
        if (bb) {
            size_t cl = bcap - CPENC_HEADER_SIZE;
            if (cpenc_compress_impl(tok, tn, bb + CPENC_HEADER_SIZE, &cl, mo, 1, 1) == 0)
                tot = CPENC_HEADER_SIZE + cl;
            free(bb);
        }
        size_t pcap = cpenc_max_compressed_size(tn) + 8 * REF2_NSUB + 64;
        uint8_t *pl = malloc(pcap);
        if (pl) {
            size_t pn = ref_pack2(tok, tn, pl, pcap, mo);
            if (pn && (!tot || CPENC_HEADER_SIZE + pn < tot)) tot = CPENC_HEADER_SIZE + pn;
            free(pl);
        }
    }
    free(tok);
    return tot;
}
/* Will the reference layer beat base_len?  The duplication gate above only
 * proves repeats EXIST; on a log whose fields are random the template
 * repeats but matching still loses to the main path, and the full pass was
 * pure waste (4MB random-field log: 13.3 -> 10.1 MB/s, ratio unchanged).
 * So run the real pipeline on two nested samples and fit size(S) = a + b*S,
 * which separates the fixed cost (the first occurrence is always literals)
 * from the marginal one.  Extrapolating the raw ratio instead made a
 * periodic table look unprofitable — its whole ref stream is one 4KB
 * period, so size(S)/S shrinks as S grows and a single sample overstates
 * it (ratio 1.01 vs 0.03 for the fit).
 *
 * The threshold is loose on purpose: this gate is a speed guard, and the
 * cost of being wrong is asymmetric.  A false "skip" loses a real ratio
 * (the reference layer reaches 3013x on the periodic table); a false "run"
 * costs one pass.  Measured ratios (projected/base): periodic 0.03, text
 * 0.00, log template 0.06, mixed 0.02, records 1.10, random-field log 1.91
 * — so 1.4 sits in an empty band, not against a cluster.
 *
 * A long match short-circuits the probe: it is large-scale structure no
 * sample of this size can see (it may be megabytes away), and every corpus
 * with one profited hugely — the periodic table, the single-line log, the
 * concatenated record block.  The short-match corpora are exactly the ones
 * the probe is for. */
#define REF_PROBE  (128u << 10)                /* samples: 128KB and 256KB */
static int ref_profitable(const uint8_t *s, size_t sl, size_t base_len,
                          int mo, size_t bestpos, size_t bestlen) {
    size_t S1 = REF_PROBE, S2 = REF_PROBE * 2;
    if (bestlen >= REF_LONG) return 1;
    if (S2 >= sl) return 1;                    /* small block: the pass is cheap */
    size_t start = bestpos;
    if (start + S2 > sl) start = sl - S2;
    size_t t1 = ref_sample_size(s + start, S1, mo);
    /* The sample could not be matched at all: its repetition lives further
     * away than 128KB reaches (a table whose period is 2MB), so the sample
     * is unrepresentative — defer to the duplication gate. */
    if (!t1) return 1;
    size_t t2 = ref_sample_size(s + start, S2, mo);
    if (!t2) return 1;
    double b = (t2 > t1) ? (double)(t2 - t1) / (double)(S2 - S1) : 0.0;
    double a = (double)t1 - b * (double)S1;
    if (a < 0.0) a = 0.0;
    double proj = a + b * (double)sl;
    return proj < (double)base_len * 1.4;
}
/* Try the match layer against base_len (the best size so far).  On a win
 * it writes the whole block into d and returns its length, else 0.
 * Called from two places: the RAW passthrough needs it too, because
 * records that differ in a few scattered bytes look like noise to
 * delta/BWT and fall back to RAW — returning there meant the candidate
 * never ran and 1KB-record data stored at 1.00x instead of 57x. */
static size_t ref_try_ex(const uint8_t *s, size_t sl, uint8_t *d, size_t cap,
                        size_t base_len, int mo, int skip_dup16) {
    if (sl < 4096) return 0;
    /* No "main path is already good enough" shortcut here.  It cost a
     * periodic table 31x: the main path reached 95x and the reference
     * layer was never given a chance, when matching the 4KB period takes
     * it to 3013x.  The duplication sample below is the right gate —
     * it looks at the data, not at what the main path scored — and on
     * records, text and random data the outcome is unchanged. */
    {
        if (sl < 4096) return 0;
        if (!skip_dup16) {
            size_t bestpos = 0, bestlen = 0;
            if (ref_dup_frac_best(s, sl, &bestpos, &bestlen) < REF_DUP_MIN) return 0;
            if (base_len < sl && !ref_profitable(s, sl, base_len, mo, bestpos, bestlen)) return 0;
        }
    }
    /* Fast single-pass direct-column REF2 for large blocks (>=64KB): skips
     * tok allocation/serialization + double-pass ref_split2 + 2-way lazy probe.
     * Falls back to ref_encode if tn < 16KB (where v1 0xFB can win). */
    if (sl >= 65536) {
        return ref_try_fast2(s, sl, d, cap, base_len);
    }
    size_t tcap = sl + sl / 64 + 64;
    uint8_t *tok = malloc(tcap);
    if (!tok) return 0;
    size_t tn = ref_encode(s, sl, tok, tcap);
    size_t res = 0;
    if (tn && tn < sl) {
        /* v1 only pays on small/sparse token streams where REF2_HDR overhead matters */
        if (tn < 16384) {
        /* v1: the interleaved token stream as one block — wins on logs,
         * records and near-constant text, where matches are long and few
         * and the fixed columnar header dominates. */
        size_t bcap = cpenc_max_compressed_size(tn) + 64;
        uint8_t *bb = malloc(bcap);
        if (bb) {
            size_t cl = bcap - CPENC_HEADER_SIZE;
            if (cpenc_compress_impl(tok, tn, bb + CPENC_HEADER_SIZE, &cl, mo, 1, 1) == 0) {
                size_t tot = CPENC_HEADER_SIZE + cl;
                if (tot < base_len && tot <= cap) {
                    hdr_put((uint8_t *)bb, CPENC_STRIDE_REF, (uint32_t)sl, (uint32_t)cl);
                    memcpy(d, bb, tot);
                    res = tot;
                }
            }
            free(bb);
        }
        }
        /* v2: columnar sub-streams — wins on source-like text, where the
         * token stream is dense short matches and each column gets its
         * own model.  Kept only if strictly smaller than v1. */
        size_t pcap = cpenc_max_compressed_size(tn) + 8 * REF2_NSUB + 64;
        uint8_t *pl = malloc(pcap);
        if (pl) {
            size_t pn = ref_pack2(tok, tn, pl, pcap, mo);
            if (pn) {
                size_t tot = CPENC_HEADER_SIZE + pn;
                size_t lim = res ? res : base_len;
                if (tot < lim && tot <= cap) {
                    hdr_put((uint8_t *)d, CPENC_STRIDE_REF2, (uint32_t)sl, (uint32_t)pn);
                    memcpy(d + CPENC_HEADER_SIZE, pl, pn);
                    res = tot;
                }
            }
            free(pl);
        }
    }
    free(tok);
    return res;
}
static size_t ref_try(const uint8_t *s, size_t sl, uint8_t *d, size_t cap,
                      size_t base_len, int mo) {
    return ref_try_ex(s, sl, d, cap, base_len, mo, 0);
}

/* Segmented Huffman: split the symbol stream into SEGS independent
 * Huffman blocks (own table each).  Header: [SEGS][SEGS x u32 len].  Lets
 * the decoder run segments in parallel; table overhead ~SEGS*264B. */
#define HUFF_SEGS 4
static uint32_t h_enc_seg(const uint8_t *d, size_t n, uint8_t *ob, size_t cap) {
    if (cap < 1 + 4*HUFF_SEGS + 264u + n) return 0;
    size_t segn = (n + HUFF_SEGS - 1) / HUFF_SEGS;
    uint8_t *lp = ob;
    *lp++ = HUFF_SEGS;
    uint8_t *lens_out = lp;                       /* lengths, patched later */
    memset(lens_out, 0, 4*HUFF_SEGS);
    lp += 4*HUFF_SEGS;
    uint32_t total = 0;
    for (int k = 0; k < HUFF_SEGS; k++) {
        size_t off = (size_t)k * segn;
        size_t ln = (off + segn <= n) ? segn : n - off;
        if (!ln) { lens_out[k] = 0; continue; }
        uint32_t fq[256];
        freq256(d + off, ln, fq);
        uint8_t lens[256]; uint16_t code[256]; uint8_t bits[256];
        hlens(fq, lens); hcodes(lens, code, bits);
        uint32_t used = h_enc(d + off, ln, lens, code, bits, lp, cap - (size_t)(lp - ob));
        if (!used) return 0;
        lens_out[4*k+0] = (uint8_t)used;
        lens_out[4*k+1] = (uint8_t)(used >> 8);
        lens_out[4*k+2] = (uint8_t)(used >> 16);
        lens_out[4*k+3] = (uint8_t)(used >> 24);
        lp += used;
        total += used;
    }
    for (int k = 0; k < HUFF_SEGS; k++) {
        size_t off = (size_t)k * segn;
        size_t ln = (off + segn <= n) ? segn : n - off;
        (void)ln;
    }
    return (uint32_t)(lp - ob);
}
/* ── One Huffman choice, three callers ────────────────────────────
 * A group's Huffman payload is either a classical single table or four
 * independent segments.  Nothing in the stream marks which: the size
 * estimate, the encoder and the decoder all derive it from the group size.
 * They have to derive it from the same function, because a disagreement is
 * not a decode error — it is unreadable data, and it was silent when the
 * misread length came out zero.  Keeping the constant in one place is the
 * point of these two predicates. */
static int huff_segmented(size_t n) { return n >= (1u << 20); }

/* The fused decoder walks the Huffman tree and applies the un-delta in the
 * same pass.  Only a classical, single-group, one-delta, no-lag stream has
 * the shape it implements.  The !huff_segmented() term is not implied by the
 * rest: it is there so that no future reordering of these tests can route a
 * segmented stream into the fused decoder again. */
static int huff_can_fuse(size_t n, int stride, int orders, int lag) {
    return !huff_segmented(n) && stride == 1 && orders == 1 && lag == 0;
}

/* Exact size of the Huffman payload emitted for a whole group: h_enc, or
 * h_enc_seg once the group crosses 1MB.  Computing the size from the code
 * lengths avoids an entropy estimate whose error (even 1%) is thousands of
 * bytes on an 8MB group. */
static size_t huff_size_exact(const uint8_t *p, size_t n, const uint32_t fq[256]) {
    if (huff_segmented(n)) {
        size_t segn = (n + HUFF_SEGS - 1) / HUFF_SEGS;
        size_t total = 1 + 4 * HUFF_SEGS;
        for (int k = 0; k < HUFF_SEGS; k++) {
            size_t off = (size_t)k * segn;
            size_t ln = (off + segn <= n) ? segn : n - off;
            if (!ln) continue;
            uint32_t f2[256]; freq256(p + off, ln, f2);
            uint8_t lens[256]; hlens(f2, lens);
            size_t hb = 0;
            for (int i = 0; i < 256; i++) if (f2[i]) hb += (size_t)f2[i] * lens[i];
            total += 264 + (hb + 7) / 8;
        }
        return total;
    }
    uint8_t lens[256]; hlens(fq, lens);
    size_t hb = 0;
    for (int i = 0; i < 256; i++) if (fq[i]) hb += (size_t)fq[i] * lens[i];
    return 264 + (hb + 7) / 8 + (n >= HUFF4_MIN_N ? 15 : 0);
}
typedef struct {
    const uint8_t *data[2];  /* segment starts */
    const uint8_t *end[2];   /* segment ends */
    uint8_t *dst[2];
    size_t n[2];
    int rc;
} SegJob;
static void *seg_worker(void *arg) {
    SegJob *j = (SegJob *)arg;
    j->rc = 0;
    for (int k = 0; k < 2; k++) {
        if (!j->n[k]) continue;
        const uint8_t *seg = j->data[k];
        if (h_dec(&seg, j->end[k], j->dst[k], j->n[k])) { j->rc = -1; break; }
    }
    return NULL;
}
static int h_dec_seg(const uint8_t **sp, const uint8_t *end, uint8_t *dst, size_t n) {
    const uint8_t *src = *sp;
    if (REMAIN(src,end) < 1 + 4*HUFF_SEGS) return -1;
    int segs = *src++;
    if (segs != HUFF_SEGS) return -1;
    uint32_t lens[4];
    for (int k = 0; k < HUFF_SEGS; k++)
        lens[k] = (uint32_t)src[4*k] | ((uint32_t)src[4*k+1] << 8) |
                  ((uint32_t)src[4*k+2] << 16) | ((uint32_t)src[4*k+3] << 24);
    src += 4*HUFF_SEGS;
    size_t segn = (n + HUFF_SEGS - 1) / HUFF_SEGS;
    const uint8_t *segp[HUFF_SEGS];
    segp[0] = src;
    /* Validate every segment as it is laid out, not just the last one: the
     * lengths come from the stream, and with a raised lens[0] the later
     * starts land past `end`, where the old end-minus-start check wrapped
     * and passed.  That is how a corrupt block reached h_dec with an end
     * pointer beyond its buffer. */
    for (int k = 0; k < HUFF_SEGS; k++) {
        if (segp[k] > end || REMAIN(segp[k], end) < lens[k]) return -1;
        if (k + 1 < HUFF_SEGS) segp[k+1] = segp[k] + lens[k];
    }
    /* 2 workers x 2 segments, segments independent.  Threads are the
     * default (real hardware scales ~linearly); CPENC_NO_THREADS=1 falls
     * back to sequential where thread scheduling misbehaves (PRoot). */
    SegJob jobs[2];
    pthread_t th[2];
    for (int k = 0; k < HUFF_SEGS; k++) {
        size_t off = (size_t)k * segn;
        size_t ln = (off + segn <= n) ? segn : n - off;
        int w = k / 2, s = k % 2;
        jobs[w].data[s] = segp[k];
        jobs[w].end[s] = segp[k] + lens[k];
        jobs[w].dst[s] = dst + off;
        jobs[w].n[s] = ln;
        jobs[w].rc = 0;
    }
    if (getenv("CPENC_NO_THREADS")) {
        for (int w = 0; w < 2; w++) {
            const uint8_t *s0 = jobs[w].data[0];
            if (jobs[w].n[0] && h_dec(&s0, jobs[w].end[0], jobs[w].dst[0], jobs[w].n[0])) return -1;
            const uint8_t *s1 = jobs[w].data[1];
            if (jobs[w].n[1] && h_dec(&s1, jobs[w].end[1], jobs[w].dst[1], jobs[w].n[1])) return -1;
        }
    } else {
        if (pthread_create(&th[0], NULL, seg_worker, &jobs[0]) != 0) return -1;
        if (pthread_create(&th[1], NULL, seg_worker, &jobs[1]) != 0) return -1;
        pthread_join(th[0], NULL);
        pthread_join(th[1], NULL);
        if (jobs[0].rc || jobs[1].rc) return -1;
    }
    *sp = segp[HUFF_SEGS-1] + lens[HUFF_SEGS-1];
    return 0;
}

static int h_dec(const uint8_t **sp,const uint8_t *end,uint8_t *dst,size_t n);
static int h_dec_1stream(const uint16_t fast[HUFF_WSZ], int complete,
                         const uint8_t *src, const uint8_t *bse, int bit_off,
                         uint8_t *dst, size_t tgt) {
    size_t dc = 0;
    if (complete) {
        int has_z1 = ((fast[0] >> 8) == 1);
        uint8_t zsym = (uint8_t)fast[0];
        while (dc + 4 <= tgt && src + 8 <= bse) {
            uint64_t w; memcpy(&w, src, 8);
            uint64_t bb = __builtin_bswap64(w) << bit_off;
            if (has_z1 && !(bb >> (64 - 4))) {
                int avail = 64 - bit_off;
                int z = bb ? __builtin_clzll(bb) : avail;
                if (z > avail) z = avail;
                size_t rem = tgt - dc;
                if ((size_t)z > rem) z = (int)rem;
                memset(dst + dc, zsym, (size_t)z);
                dc += (size_t)z;
                bit_off += z;
                src += bit_off >> 3;
                bit_off &= 7;
                continue;
            }
            uint16_t v0 = fast[bb >> (64 - HUFF_MAX)]; int l0 = v0 >> 8; bb <<= l0;
            uint16_t v1 = fast[bb >> (64 - HUFF_MAX)]; int l1 = v1 >> 8; bb <<= l1;
            uint16_t v2 = fast[bb >> (64 - HUFF_MAX)]; int l2 = v2 >> 8; bb <<= l2;
            uint16_t v3 = fast[bb >> (64 - HUFF_MAX)]; int l3 = v3 >> 8;
            dst[dc]     = (uint8_t)v0;
            dst[dc + 1] = (uint8_t)v1;
            dst[dc + 2] = (uint8_t)v2;
            dst[dc + 3] = (uint8_t)v3;
            dc += 4;
            bit_off += l0 + l1 + l2 + l3;
            src += bit_off >> 3;
            bit_off &= 7;
        }
    }
    uint64_t buf = 0; int cnt = 0;
    if (bit_off) {
        if (src >= bse) return -1;
        buf = (uint64_t)((*src++) & ((1u << (8 - bit_off)) - 1));
        cnt = 8 - bit_off;
    }
    for (; dc < tgt;) {
        while (cnt < HUFF_MAX && src < bse) { buf = (buf << 8) | (*src++); cnt += 8; }
        if (cnt < HUFF_MAX) { buf <<= (HUFF_MAX - cnt); cnt = HUFF_MAX; }
        uint16_t v = fast[(buf >> (cnt - HUFF_MAX)) & (HUFF_WSZ - 1)];
        if (!(v >> 8)) return -1;
        dst[dc++] = (uint8_t)v;
        cnt -= (v >> 8);
    }
    return 0;
}

static int h_dec_4stream(const uint16_t fast[HUFF_WSZ], int complete,
                         const uint8_t *src, uint32_t bsl,
                         uint8_t *dst, size_t tgt) {
    if (bsl < 12) return -1;
    uint32_t l0 = (uint32_t)src[0] | ((uint32_t)src[1]<<8) | ((uint32_t)src[2]<<16) | ((uint32_t)src[3]<<24);
    uint32_t l1 = (uint32_t)src[4] | ((uint32_t)src[5]<<8) | ((uint32_t)src[6]<<16) | ((uint32_t)src[7]<<24);
    uint32_t l2 = (uint32_t)src[8] | ((uint32_t)src[9]<<8) | ((uint32_t)src[10]<<16) | ((uint32_t)src[11]<<24);
    if ((uint64_t)12 + l0 + l1 + l2 > bsl) return -1;
    uint32_t l3 = bsl - 12 - l0 - l1 - l2;
    const uint8_t *s0 = src + 12, *e0 = s0 + l0;
    const uint8_t *s1 = e0,       *e1 = s1 + l1;
    const uint8_t *s2 = e1,       *e2 = s2 + l2;
    const uint8_t *s3 = e2,       *e3 = s3 + l3;

    size_t q = tgt >> 2;
    uint8_t *o0 = dst, *o1 = dst + q, *o2 = dst + 2 * q, *o3 = dst + 3 * q;
    size_t c = 0;
    int bo0 = 0, bo1 = 0, bo2 = 0, bo3 = 0;

    if (complete) {
        int has_z1 = ((fast[0] >> 8) == 1);
        uint8_t zsym = (uint8_t)fast[0];
        while (c + 4 <= q && s0 + 8 <= e0 && s1 + 8 <= e1 && s2 + 8 <= e2 && s3 + 8 <= e3) {
            uint64_t w0, w1, w2, w3;
            memcpy(&w0, s0, 8); memcpy(&w1, s1, 8); memcpy(&w2, s2, 8); memcpy(&w3, s3, 8);
            uint64_t b0 = __builtin_bswap64(w0) << bo0;
            uint64_t b1 = __builtin_bswap64(w1) << bo1;
            uint64_t b2 = __builtin_bswap64(w2) << bo2;
            uint64_t b3 = __builtin_bswap64(w3) << bo3;

            /* Super-fast all-zero-run skip when all 4 streams are in a 1-bit run */
            if (has_z1 && !((b0 | b1 | b2 | b3) >> (64 - 8))) {
                uint64_t comb = b0 | b1 | b2 | b3;
                int avail = 64 - bo0;
                if (64 - bo1 < avail) avail = 64 - bo1;
                if (64 - bo2 < avail) avail = 64 - bo2;
                if (64 - bo3 < avail) avail = 64 - bo3;
                int z = comb ? __builtin_clzll(comb) : avail;
                if (z > avail) z = avail;
                size_t rem = q - c;
                if ((size_t)z > rem) z = (int)rem;
                memset(o0 + c, zsym, (size_t)z);
                memset(o1 + c, zsym, (size_t)z);
                memset(o2 + c, zsym, (size_t)z);
                memset(o3 + c, zsym, (size_t)z);
                c += (size_t)z;
                bo0 += z; s0 += bo0 >> 3; bo0 &= 7;
                bo1 += z; s1 += bo1 >> 3; bo1 &= 7;
                bo2 += z; s2 += bo2 >> 3; bo2 &= 7;
                bo3 += z; s3 += bo3 >> 3; bo3 &= 7;
                continue;
            }

            /* 4 independent streams x 4 symbols = 16 symbols/iter (4x ILP + 32-bit stores) */
            uint16_t v0 = fast[b0 >> (64 - HUFF_MAX)]; int k0 = v0 >> 8; b0 <<= k0; uint32_t p0 = (uint8_t)v0; int t0 = k0;
            uint16_t v1 = fast[b1 >> (64 - HUFF_MAX)]; int k1 = v1 >> 8; b1 <<= k1; uint32_t p1 = (uint8_t)v1; int t1 = k1;
            uint16_t v2 = fast[b2 >> (64 - HUFF_MAX)]; int k2 = v2 >> 8; b2 <<= k2; uint32_t p2 = (uint8_t)v2; int t2 = k2;
            uint16_t v3 = fast[b3 >> (64 - HUFF_MAX)]; int k3 = v3 >> 8; b3 <<= k3; uint32_t p3 = (uint8_t)v3; int t3 = k3;

            v0 = fast[b0 >> (64 - HUFF_MAX)]; k0 = v0 >> 8; b0 <<= k0; p0 |= (uint32_t)(uint8_t)v0 << 8; t0 += k0;
            v1 = fast[b1 >> (64 - HUFF_MAX)]; k1 = v1 >> 8; b1 <<= k1; p1 |= (uint32_t)(uint8_t)v1 << 8; t1 += k1;
            v2 = fast[b2 >> (64 - HUFF_MAX)]; k2 = v2 >> 8; b2 <<= k2; p2 |= (uint32_t)(uint8_t)v2 << 8; t2 += k2;
            v3 = fast[b3 >> (64 - HUFF_MAX)]; k3 = v3 >> 8; b3 <<= k3; p3 |= (uint32_t)(uint8_t)v3 << 8; t3 += k3;

            v0 = fast[b0 >> (64 - HUFF_MAX)]; k0 = v0 >> 8; b0 <<= k0; p0 |= (uint32_t)(uint8_t)v0 << 16; t0 += k0;
            v1 = fast[b1 >> (64 - HUFF_MAX)]; k1 = v1 >> 8; b1 <<= k1; p1 |= (uint32_t)(uint8_t)v1 << 16; t1 += k1;
            v2 = fast[b2 >> (64 - HUFF_MAX)]; k2 = v2 >> 8; b2 <<= k2; p2 |= (uint32_t)(uint8_t)v2 << 16; t2 += k2;
            v3 = fast[b3 >> (64 - HUFF_MAX)]; k3 = v3 >> 8; b3 <<= k3; p3 |= (uint32_t)(uint8_t)v3 << 16; t3 += k3;

            v0 = fast[b0 >> (64 - HUFF_MAX)]; k0 = v0 >> 8; p0 |= (uint32_t)(uint8_t)v0 << 24; t0 += k0;
            v1 = fast[b1 >> (64 - HUFF_MAX)]; k1 = v1 >> 8; p1 |= (uint32_t)(uint8_t)v1 << 24; t1 += k1;
            v2 = fast[b2 >> (64 - HUFF_MAX)]; k2 = v2 >> 8; p2 |= (uint32_t)(uint8_t)v2 << 24; t2 += k2;
            v3 = fast[b3 >> (64 - HUFF_MAX)]; k3 = v3 >> 8; p3 |= (uint32_t)(uint8_t)v3 << 24; t3 += k3;

            memcpy(o0 + c, &p0, 4); memcpy(o1 + c, &p1, 4);
            memcpy(o2 + c, &p2, 4); memcpy(o3 + c, &p3, 4);

            c += 4;
            bo0 += t0; s0 += bo0 >> 3; bo0 &= 7;
            bo1 += t1; s1 += bo1 >> 3; bo1 &= 7;
            bo2 += t2; s2 += bo2 >> 3; bo2 &= 7;
            bo3 += t3; s3 += bo3 >> 3; bo3 &= 7;
        }
    }
    if (c < q && h_dec_1stream(fast, complete, s0, e0, bo0, o0 + c, q - c)) return -1;
    if (c < q && h_dec_1stream(fast, complete, s1, e1, bo1, o1 + c, q - c)) return -1;
    if (c < q && h_dec_1stream(fast, complete, s2, e2, bo2, o2 + c, q - c)) return -1;
    if (c < tgt - 3 * q && h_dec_1stream(fast, complete, s3, e3, bo3, o3 + c, (tgt - 3 * q) - c)) return -1;
    return 0;
}

static int h_dec_core(const uint8_t **sp, const uint8_t *end, uint8_t *dst, size_t n, int do_prefix) {
    const uint8_t *src = *sp;
    if (REMAIN(src, end) < 264) return -1;
    uint8_t lens[256]; memcpy(lens, src, 256);
    uint32_t ul = (uint32_t)src[256] | ((uint32_t)src[257]<<8) | ((uint32_t)src[258]<<16) | ((uint32_t)src[259]<<24);
    uint32_t raw_bsl = (uint32_t)src[260] | ((uint32_t)src[261]<<8) | ((uint32_t)src[262]<<16) | ((uint32_t)src[263]<<24);
    int is4 = (int)(raw_bsl >> 31);
    uint32_t bsl = raw_bsl & 0x7FFFFFFFu;
    if (bsl > (uint32_t)(end - src) - 264) return -1;
    src += 264;
    const uint8_t *bse = src + bsl;
    uint16_t code[256]; uint8_t bits[256]; hcodes(lens, code, bits);
    uint16_t fast[HUFF_WSZ]; memset(fast, 0, sizeof(fast));
    size_t filled = 0;
    for (int s = 0; s < 256; s++) {
        if (lens[s] && lens[s] <= HUFF_MAX) {
            uint16_t c = code[s]; int b = lens[s];
            int xm = 1 << (HUFF_MAX - b);
            uint16_t v = (uint16_t)(((uint32_t)b << 8) | s);
            uint32_t base = (uint32_t)c << (HUFF_MAX - b);
            if (base + (uint32_t)xm <= HUFF_WSZ) {
                for (int x = 0; x < xm; x++) fast[base + (uint32_t)x] = v;
                filled += (size_t)xm;
            }
        }
    }
    size_t tgt = ul < n ? ul : n;
    int complete = (filled == HUFF_WSZ);
    int rc;
    if (is4) {
        rc = h_dec_4stream(fast, complete, src, bsl, dst, tgt);
    } else {
        rc = h_dec_1stream(fast, complete, src, bse, 0, dst, tgt);
    }
    if (rc) return -1;
    if (do_prefix && tgt > 0) {
        uint8_t prev = dst[0];
        size_t i = 1;
        for (; i + 4 <= tgt; i += 4) {
            prev = (uint8_t)(prev + dst[i]);     dst[i]     = prev;
            prev = (uint8_t)(prev + dst[i + 1]); dst[i + 1] = prev;
            prev = (uint8_t)(prev + dst[i + 2]); dst[i + 2] = prev;
            prev = (uint8_t)(prev + dst[i + 3]); dst[i + 3] = prev;
        }
        for (; i < tgt; i++) { prev = (uint8_t)(prev + dst[i]); dst[i] = prev; }
    }
    *sp = bse;
    return 0;
}
static int h_dec_p(const uint8_t **sp,const uint8_t *end,uint8_t *dst,size_t n,int prefix){
    (void)prefix;
    return h_dec_core(sp, end, dst, n, 1);
}
static int h_dec(const uint8_t **sp,const uint8_t *end,uint8_t *dst,size_t n){
    return h_dec_core(sp, end, dst, n, 0);
}

/* ── RLE2: bzip2-style zero-run coding on the MTF stream (v7) ─────
 * MTF turns BWT clustering into long runs of rank 0, which the generic
 * order-0 Huffman backend still pays a full symbol each for.  RLE2 folds a
 * run of z+1 zeros into ceil(log2(z+2)) bytes, bzip2's scheme:
 *
 *   code 0 = RUNA (run bit 0), 1 = RUNB (run bit 1),
 *   2..254 = a literal byte 1..253 (value = code - 1),
 *   255 = escape followed by the raw byte.
 *
 * The escape exists because MTF rank 255 would otherwise need code 256.
 * Ranks 254 and 255 therefore cost two bytes; every other literal costs
 * one, and runs cost far less.  Same scheme as the /tmp/algo/codec.c
 * prototype, which measured +8% ratio on text at 512K blocks.
 *
 * rle2_enc returns the encoded length, or 0 if the output does not fit the
 * capacity (0 can never be a valid encoding: the input is never empty on
 * this path).  rle2_dec returns the number of bytes it produced — compare
 * against the expected length — or 0 on a malformed stream. */
static size_t rle2_enc(const uint8_t *in, size_t n, uint8_t *out, size_t cap) {
    size_t o = 0, i = 0;
    while (i < n) {
        if (in[i] == 0) {
            size_t j = i; while (j < n && in[j] == 0) j++;
            uint32_t z = (uint32_t)(j - i) - 1;
            do {
                if (o + 2 > cap) return 0;
                out[o++] = (uint8_t)((z & 1) ? 1 : 0);
                if (z < 2) break;
                z = (z - 2) / 2;
            } while (1);
            i = j;
        } else {
            if (o + 2 > cap) return 0;
            uint8_t b = in[i++];
            if (b <= 253) out[o++] = (uint8_t)(b + 1);
            else { out[o++] = 255; out[o++] = b; }
        }
    }
    return o;
}
static size_t rle2_dec(const uint8_t *in, size_t m, uint8_t *out, size_t n) {
    size_t i = 0, k = 0;
    while (i < n) {
        if (k >= m) return 0;
        uint8_t b = in[k++];
        if (b <= 1) {
            /* The run length is accumulated in 64 bits and rejected as soon
             * as it exceeds what is left: the old int32_t addition hit
             * signed-overflow UB (caught by UBSan) before the es<0 check. */
            int64_t es = -1; uint64_t N = 1; int have = 0;
            uint64_t rem = (uint64_t)(n - i) + 1;
            for (;;) {
                if (N > rem) return 0;
                uint64_t add = (b == 0) ? N : 2 * N;
                if (add > rem) return 0;
                es += (int64_t)add;
                N <<= 1;
                if (k >= m) break;
                b = in[k++];
                if (b > 1) { have = 1; break; }
            }
            es++;
            if (es < 0 || (uint64_t)es > n - i) return 0;
            memset(out + i, 0, (size_t)es);
            i += (size_t)es;
            if (!have) { if (i != n) return 0; break; }
        }
        if (b == 255) {
            if (k >= m || i >= n) return 0;
            out[i++] = in[k++];
        } else {
            if (b < 2) return 0;
            out[i++] = (uint8_t)(b - 1);
        }
    }
    return i;
}

/* Fused RLE2 + MTF decode, for the v7 BWT2 path.  The two passes it
 * replaces touch a n1-byte intermediate buffer that nothing else reads, and
 * the run case has a shortcut: a run of zeros decodes to MTF rank 0, whose
 * move-to-front is a no-op, so the whole run is the current front byte
 * repeated (a memset) and the MTF state does not change.  Only literals pay
 * the O(rank) shift.  Saves ~1.8 ms/MB on 512K text blocks.
 * Same contract as rle2_dec: returns the number of bytes produced, or 0 on
 * a malformed stream. */
static size_t rle2_mtf_dec(const uint8_t *in, size_t m, uint8_t *out, size_t n) {
    uint8_t st[256];
    for (int i = 0; i < 256; i++) st[i] = (uint8_t)i;
    size_t i = 0, k = 0;
    while (i < n) {
        if (k >= m) return 0;
        uint8_t b = in[k++];
        if (b <= 1) {
            /* 64-bit accumulation with an early bound: see rle2_dec(). */
            int64_t es = -1; uint64_t N = 1; int have = 0;
            uint64_t rem = (uint64_t)(n - i) + 1;
            for (;;) {
                if (N > rem) return 0;
                uint64_t add = (b == 0) ? N : 2 * N;
                if (add > rem) return 0;
                es += (int64_t)add;
                N <<= 1;
                if (k >= m) break;
                b = in[k++];
                if (b > 1) { have = 1; break; }
            }
            es++;
            if (es < 0 || (uint64_t)es > n - i) return 0;
            memset(out + i, st[0], (size_t)es);   /* rank 0 is a no-op move */
            i += (size_t)es;
            if (!have) { if (i != n) return 0; break; }
        }
        uint8_t r;
        if (b == 255) {
            if (k >= m || i >= n) return 0;
            r = in[k++];
        } else {
            if (b < 2) return 0;
            r = (uint8_t)(b - 1);
        }
        uint8_t v = st[r];
        out[i++] = v;
        for (int j = r; j > 0; j--) st[j] = st[j - 1];
        st[0] = v;
    }
    return i;
}

/* ═══════════════════════════════════════════════════════════════
   Public API
   ═══════════════════════════════════════════════════════════════ */

size_t cpenc_max_compressed_size(size_t sl) {
    /* ... + 4 for the v8 CRC trailer.  The encoder reserves those 4 bytes
     * before it runs, so the body still sees exactly the old budget. */
    return CPENC_HEADER_SIZE+16+sl+sl/2+16384+4;
}

/* v7: the BWT2 inner call needs the main path with the lag-delta
 * preprocessor disabled.  The lag scan (v3) is chosen on a sample and is
 * right for framed records, but on an RLE2-coded MTF stream it fires often
 * and destroys the run-code structure: measured on the 16MB text corpus it
 * cost 224KB (5.76x -> 5.50x), while the zero-dense MTF stream it was
 * already tuned to skip.  `no_lag` is the only difference; every other
 * caller (including the recursive ones inside) goes through the unchanged
 * 7-argument entry point, so no existing path changes behaviour. */
static int cpenc_compress_body(const void *sv, size_t sl, void *dv, size_t *dl,
                               int mo, int no_bwt, int no_lz, int no_lag, int ra);
/* v8 wrapper: run the encoder body with 4 bytes reserved at the end, then
 * append the CRC32 trailer over the ORIGINAL input and fold those 4 bytes
 * into compressed_size.  Every success path of the body (and every nested
 * call, since they re-enter through cpenc_compress_impl) lands here, so one
 * place owns the trailer and no branch can forget it.
 *
 * Reserving the trailer from `*dl` keeps the body's arithmetic identical to
 * v7: its buffer contract was measured against cpenc_max_compressed_size(),
 * which grew by exactly 4, so the room it sees is unchanged.  Candidate
 * size comparisons inside the body are also unchanged: a candidate and the
 * main path both omit the (same) outer trailer, and the nested blocks they
 * carry already include their own.
 *
 * CPENC_V7=1 (compatibility testing) leaves the stream at version 7 with no
 * trailer, which every reader since v1 accepts.  It is read per call rather
 * than cached so a test can toggle it inside one process. */
/* ── v10: 3D Morton octree context-bucket model (stride 0xF7) ──────
 * The "3D" model here is spatial, not a byte-context table: each byte
 * position i>=3 gives a 3D point made from the three preceding bytes,
 * x=s[i-1], y=s[i-2], z=s[i-3] (8-bit coordinates, 24-bit Morton key).
 * An adaptive octree (Morton/binary split on the coordinate bits) over
 * the observed points stops at leaves with <= T bytes; those leaves are
 * the buckets.  The encoder scatters the following bytes into buckets
 * (FIFO order) in O(N), compresses the octree structure + leaf counts
 * with adaptive range coding, then codes the reordered stream with
 * MTF + zero-run RLE + adaptive rank/run models.  No suffix sort and no
 * MTF/RLE2/Huffman BWT backend.  Decoding walks the same 3D tree using
 * the already-restored bytes and consumes each leaf's pointer in O(N).
 * Raw payload: [3 seed bytes][range-coded tree/counts + MTF/RLE0 data].
 */
/* ---------- range coder ---------- */
typedef struct { uint8_t *buf; size_t pos,cap; uint64_t low; uint32_t range; uint8_t cache; uint64_t cache_size; } RcEnc;
static void rce_init(RcEnc*e,uint8_t*b,size_t cap){e->buf=b;e->pos=0;e->cap=cap;e->low=0;e->range=0xFFFFFFFFu;e->cache=0;e->cache_size=1;}
static inline void rce_shift(RcEnc*e){
    if((e->low>>32)!=0 || (uint32_t)e->low<0xFF000000u){
        uint8_t temp=e->cache;
        do{ uint8_t bt=(uint8_t)(temp+(uint8_t)(e->low>>32)); if(e->pos<e->cap)e->buf[e->pos++]=bt; else e->pos++; temp=0xFF; }while(--e->cache_size);
        e->cache=(uint8_t)(e->low>>24);
    }
    e->cache_size++;
    e->low=(uint64_t)((uint32_t)e->low<<8);
}
static inline void rce_sym(RcEnc*e,uint32_t cum,uint32_t freq,uint32_t tot){
    e->range/=tot; e->low+=(uint64_t)cum*e->range; e->range*=freq;
    while(e->range<(1u<<24)){ e->range<<=8; rce_shift(e); }
}
static inline void rce_bit(RcEnc*e,int bit){ rce_sym(e,(uint32_t)bit,1,2); }
static size_t rce_flush(RcEnc*e){ for(int i=0;i<5;i++)rce_shift(e); return e->pos<=e->cap?e->pos:0; }
typedef struct { const uint8_t*buf; size_t pos,len; uint32_t code,range; } RcDec;
static inline uint8_t rcd_byte(RcDec*d){return d->pos<d->len?d->buf[d->pos++]:0;}
static void rcd_init(RcDec*d,const uint8_t*b,size_t len){d->buf=b;d->pos=0;d->len=len;d->range=0xFFFFFFFFu;d->code=0;for(int i=0;i<5;i++)d->code=(d->code<<8)|rcd_byte(d);}
static inline uint32_t rcd_get(RcDec*d,uint32_t tot){d->range/=tot;uint32_t v=d->code/d->range;return v<tot?v:tot-1;}
static inline void rcd_upd(RcDec*d,uint32_t cum,uint32_t freq){d->code-=cum*d->range;d->range*=freq;while(d->range<(1u<<24)){d->code=(d->code<<8)|rcd_byte(d);d->range<<=8;}}
static inline int rcd_bit(RcDec*d){uint32_t b=rcd_get(d,2);rcd_upd(d,b,1);return (int)b;}

/* ---------- small adaptive symbol model (linear cum; n<=32) ---------- */
typedef struct { uint32_t c[32]; uint32_t tot; int n; } SmallModel;
static void sm_init(SmallModel*m,int n){ m->n=n; m->tot=n; for(int i=0;i<n;i++)m->c[i]=1; }
static inline void sm_update(SmallModel*m,int s){
    m->c[s]++; m->tot++;
    if(m->tot>=16384){ m->tot=0; for(int i=0;i<m->n;i++){ m->c[i]=(m->c[i]+1)>>1; m->tot+=m->c[i]; } }
}
static void sm_enc(SmallModel*m,RcEnc*rc,int s){
    uint32_t cum=0; for(int i=0;i<s;i++)cum+=m->c[i];
    rce_sym(rc,cum,m->c[s],m->tot); sm_update(m,s);
}
static int sm_dec(SmallModel*m,RcDec*rc){
    uint32_t target=rcd_get(rc,m->tot), cum=0; int s=0;
    for(;s<m->n;s++){ if(target<cum+m->c[s])break; cum+=m->c[s]; }
    if(s>=m->n) return -1;
    rcd_upd(rc,cum,m->c[s]); sm_update(m,s); return s;
}

/* ---------- octree ---------- */
static inline uint32_t spread3(uint32_t v){
    // 8-bit -> bits at 0,3,..,21
    v=(v|(v<<16))&0x030000FFu; v=(v|(v<<8))&0x0300F00Fu; v=(v|(v<<4))&0x030C30C3u; v=(v|(v<<2))&0x09249249u; return v;
}
static inline uint32_t morton24(uint8_t x,uint8_t y,uint8_t z){ // x=b[i-1], y=b[i-2], z=b[i-3]
    return spread3(x) | (spread3(y)<<1) | (spread3(z)<<2);
}
typedef struct { uint32_t pid, cnt, leaf; } Ent;
static int cmp_ent(const void*a,const void*b){ uint32_t x=((const Ent*)a)->pid,y=((const Ent*)b)->pid; return (x>y)-(x<y); }

typedef struct { uint32_t first_edge; uint32_t leaf_id; uint8_t mask; } Node;
typedef struct {
    Node *nodes; uint32_t nn, ncap;
    uint32_t *edges; uint32_t ne, ecap;
    uint32_t *leaf_cnt; uint32_t nl, lcap;
} Tree;
static int tree_init(Tree*t){ memset(t,0,sizeof *t); t->ncap=1024; t->nodes=malloc(t->ncap*sizeof(Node)); t->ecap=1024; t->edges=malloc(t->ecap*sizeof(uint32_t)); t->lcap=1024; t->leaf_cnt=malloc(t->lcap*sizeof(uint32_t)); return t->nodes&&t->edges&&t->leaf_cnt?0:-1; }
static void tree_free(Tree*t){ free(t->nodes);free(t->edges);free(t->leaf_cnt); }
static int tree_newnode(Tree*t,uint32_t*out){
    if(t->nn==t->ncap){ uint32_t nc=t->ncap*2; Node*p=realloc(t->nodes,nc*sizeof(Node)); if(!p)return -1; t->nodes=p;t->ncap=nc; }
    uint32_t id=t->nn++; t->nodes[id].first_edge=0; t->nodes[id].leaf_id=0xFFFFFFFFu; t->nodes[id].mask=0; *out=id; return 0;
}
static int tree_newleaf(Tree*t,uint32_t total,uint32_t*out){
    if(t->nl==t->lcap){ uint32_t nc=t->lcap*2; uint32_t*p=realloc(t->leaf_cnt,nc*sizeof(uint32_t)); if(!p)return -1; t->leaf_cnt=p;t->lcap=nc; }
    uint32_t id=t->nl++; t->leaf_cnt[id]=total; *out=id; return 0;
}
static int tree_reserve_edges(Tree*t,uint32_t k,uint32_t*base){
    if(t->ne+k>t->ecap){ uint32_t nc=t->ecap; while(nc<t->ne+k)nc*=2; uint32_t*p=realloc(t->edges,nc*sizeof(uint32_t)); if(!p)return -1; t->edges=p;t->ecap=nc; }
    *base=t->ne; t->ne+=k; return 0;
}

typedef struct { Tree tr; uint32_t T; int shared; } BuildCtx;
static uint32_t build_node(BuildCtx*bc, Ent*ents, uint64_t*pref, uint32_t lo, uint32_t hi, int depth, uint32_t*leaf_id_out){
    uint32_t total=(uint32_t)(pref[hi]-pref[lo]);
    uint32_t idx; if(tree_newnode(&bc->tr,&idx)!=0) return 0xFFFFFFFFu;
    if(depth==8 || total<=bc->T){
        if(hi-lo>1) bc->shared=1;
        uint32_t lid; if(tree_newleaf(&bc->tr,total,&lid)!=0)return 0xFFFFFFFFu;
        bc->tr.nodes[idx].leaf_id=lid; bc->tr.nodes[idx].mask=0;
        for(uint32_t k=lo;k<hi;k++) ents[k].leaf=lid;
        if(leaf_id_out)*leaf_id_out=lid;
        return idx;
    }
    int shift=21-3*depth;
    uint32_t parts[8][2]; uint32_t mask=0;
    int cur=-1;
    for(uint32_t k=lo;k<hi;k++){
        int o=(int)((ents[k].pid>>shift)&7u);
        if(o!=cur){
            if(cur>=0) parts[cur][1]=k;
            cur=o; parts[o][0]=k;
        }
        mask|=1u<<o;
    }
    if(cur>=0) parts[cur][1]=hi;
    // collect present octants in ascending order
    uint32_t octs[8]; int nc=0;
    for(int o=0;o<8;o++) if(mask>>o&1u) octs[nc++]=(uint32_t)o;
    uint32_t base; if(tree_reserve_edges(&bc->tr,(uint32_t)nc,&base)!=0) return 0xFFFFFFFFu;
    bc->tr.nodes[idx].mask=(uint8_t)mask; bc->tr.nodes[idx].leaf_id=0xFFFFFFFFu;
    bc->tr.nodes[idx].first_edge=base;
    // need place children in order of octant; bc->tr.nodes may realloc during recursion! store fields locally and rewrite after?
    // We must be careful: recurse can realloc nodes; don't hold pointer. Set first_edge/mask before recursion is fine via index, but edges data structure indexed base+pos.
    for(int j=0;j<nc;j++){
        int o=(int)octs[j]; uint32_t a=parts[o][0], b=parts[o][1];
        uint32_t cidx=build_node(bc,ents,pref,a,b,depth+1,NULL);
        if(cidx==0xFFFFFFFFu) return 0xFFFFFFFFu;
        bc->tr.edges[base+(uint32_t)j]=cidx; // edges may have realloc during recursion; recompute pointer via bc->tr.edges
    }
    return idx;
}

/* tree encode/decode with adaptive models */
typedef struct {
    uint16_t mb[9][8][2];
    SmallModel lc[9];
} TreeModels;
static void tm_init(TreeModels*m){
    for(int d=0;d<9;d++){ for(int c=0;c<8;c++){m->mb[d][c][0]=1;m->mb[d][c][1]=1;} sm_init(&m->lc[d],22); }
}
static void enc_mask_bit(TreeModels*m,RcEnc*rc,int depth,int c,int bit){
    uint16_t *p=m->mb[depth][c]; uint32_t tot=(uint32_t)p[0]+p[1];
    rce_sym(rc,bit?p[0]:0,p[bit],tot);
    if(++p[bit],(uint32_t)p[0]+p[1]>=16384){ p[0]=(p[0]+1)>>1; p[1]=(p[1]+1)>>1; }
}
static int dec_mask_bit(TreeModels*m,RcDec*rc,int depth,int c){
    uint16_t *p=m->mb[depth][c]; uint32_t tot=(uint32_t)p[0]+p[1];
    uint32_t target=rcd_get(rc,tot); int bit=target>=p[0];
    rcd_upd(rc,bit?p[0]:0,p[bit]);
    if(++p[bit],(uint32_t)p[0]+p[1]>=16384){ p[0]=(p[0]+1)>>1; p[1]=(p[1]+1)>>1; }
    return bit;
}
static void enc_leaf_count(TreeModels*m,RcEnc*rc,int depth,uint32_t cnt){
    int b=0; uint32_t v=cnt; while(v>>=1)b++; sm_enc(&m->lc[depth],rc,b);
    for(int k=b-1;k>=0;k--) rce_bit(rc,(int)((cnt>>k)&1));
}
static uint32_t dec_leaf_count(TreeModels*m,RcDec*rc,int depth,int*err){
    int b=sm_dec(&m->lc[depth],rc); if(b<0||b>21){*err=1;return 0;}
    uint32_t v=1u<<b;
    for(int k=b-1;k>=0;k--){ int bit=rcd_bit(rc); v|=(uint32_t)bit<<k; }
    return v;
}
static int encode_tree_node(Tree*tr,uint32_t idx,int depth,TreeModels*tm,RcEnc*rc){
    if(depth<8){
        uint32_t mask=tr->nodes[idx].mask;
        for(int c=0;c<8;c++) enc_mask_bit(tm,rc,depth,c,(int)((mask>>c)&1u));
        if(mask==0){
            enc_leaf_count(tm,rc,depth,tr->leaf_cnt[tr->nodes[idx].leaf_id]);
            return 0;
        }
    }
    if(depth==8){
        uint32_t lid=tr->nodes[idx].leaf_id;
        if(lid==0xFFFFFFFFu) return -1;
        enc_leaf_count(tm,rc,depth,tr->leaf_cnt[lid]); return 0;
    }
    uint32_t mask=tr->nodes[idx].mask; uint32_t base=tr->nodes[idx].first_edge; uint32_t p=0;
    for(int c=0;c<8;c++) if(mask>>c&1u){
        uint32_t ch=tr->edges[base+p++];
        if(encode_tree_node(tr,ch,depth+1,tm,rc)!=0) return -1;
    }
    return 0;
}

/* ---------- main encode/decode ---------- */
typedef struct { uint32_t *keys,*vals; uint32_t cap,mask,nent; } PidMap;
static inline uint32_t hash32(uint32_t x){ x^=x>>16; x*=0x7feb352dU; x^=x>>15; x*=0x846ca68bU; x^=x>>16; return x; }
static int pmap_init(PidMap*m,uint32_t cap_pow2){
    m->cap=cap_pow2; m->mask=cap_pow2-1; m->nent=0;
    m->keys=calloc(cap_pow2,sizeof(uint32_t)); m->vals=calloc(cap_pow2,sizeof(uint32_t));
    return (m->keys&&m->vals)?0:-1;
}
static void pmap_free(PidMap*m){ free(m->keys); free(m->vals); }
static int pmap_grow(PidMap*m){
    uint32_t old=m->cap, nmask=old*2-1;
    uint32_t *nk=calloc((size_t)old*2,sizeof(uint32_t)), *nv=calloc((size_t)old*2,sizeof(uint32_t));
    if(!nk||!nv){ free(nk); free(nv); return -1; }
    for(uint32_t i=0;i<old;i++) if(m->vals[i]){ uint32_t k=m->keys[i], h=hash32(k)&nmask; while(nv[h]) h=(h+1)&nmask; nk[h]=k; nv[h]=m->vals[i]; }
    free(m->keys); free(m->vals); m->keys=nk; m->vals=nv; m->cap=old*2; m->mask=nmask; return 0;
}
static int pmap_inc(PidMap*m,uint32_t key,int*overflow){
    if((m->nent+1)*10 > m->cap*7){ if(pmap_grow(m)!=0){ *overflow=1; return -1; } }
    uint32_t h=hash32(key)&m->mask;
    while(m->vals[h]){ if(m->keys[h]==key){ m->vals[h]++; return 0; } h=(h+1)&m->mask; }
    m->keys[h]=key; m->vals[h]=1; m->nent++; return 0;
}
static uint32_t pmap_get(const PidMap*m,uint32_t key){
    uint32_t h=hash32(key)&m->mask;
    while(m->vals[h]){ if(m->keys[h]==key) return m->vals[h]; h=(h+1)&m->mask; }
    return 0;
}
static int pmap_put(PidMap*m,uint32_t key,uint32_t val){
    if((m->nent+1)*10 > m->cap*7){ if(pmap_grow(m)!=0) return -1; }
    uint32_t h=hash32(key)&m->mask;
    while(m->vals[h]){ if(m->keys[h]==key){ m->vals[h]=val; return 0; } h=(h+1)&m->mask; }
    m->keys[h]=key; m->vals[h]=val; m->nent++; return 0;
}
#define MAX_CTX 65536
#define MAX_NODES (8u*MAX_CTX+16u)
#define MAX_LEAVES MAX_CTX
static inline uint32_t bitlen32(uint32_t v){ uint32_t b=0; while(v){ b++; v>>=1; } return b; }
static inline int popc8(uint32_t x){ return __builtin_popcount(x&0xffu); }

#define OCT_CHUNK 16384
#define OCT_PB 12
#define OCT_TOT (1u << OCT_PB)
#define OCT_RANS_L (1u << 23)

typedef struct { uint8_t *buf; size_t cap, pos; uint64_t acc; int bits; } OctBW;
static void obw_put(OctBW *w, uint32_t v, int n) {
    w->acc = (w->acc << n) | (v & ((1u << n) - 1u));
    w->bits += n;
    while (w->bits >= 8) {
        w->bits -= 8;
        if (w->pos < w->cap) w->buf[w->pos] = (uint8_t)(w->acc >> w->bits);
        w->pos++;
    }
}
static size_t obw_flush(OctBW *w){
    if(w->bits>0){ if(w->pos<w->cap) w->buf[w->pos]=(uint8_t)(w->acc<<(8-w->bits)); w->pos++; w->bits=0; }
    return w->pos;
}
static size_t oct_put_var(uint8_t *p, uint32_t v){
    size_t n=0; while(v>=0x80){ p[n++]=(uint8_t)(v|0x80); v>>=7; } p[n++]=(uint8_t)v; return n;
}
static uint32_t oct_bitlen32(uint32_t v){ uint32_t b=0; while(v){b++;v>>=1;} return b; }

/* rANS byte encoder for one chunk. out layout:
 * [u32 n][varint nsym][(u8 sym,varint freq)...][u32 rlen][rans bytes] */
static int oct_rans_encode_chunk(const uint8_t *sym, size_t n, uint8_t *out, size_t cap, size_t *olen){
    if(n==0||n>0xFFFFFFFFu) return -1;
    uint32_t hist[256]={0};
    for(size_t i=0;i<n;i++) hist[sym[i]]++;
    uint16_t freq[256]={0}, cum[256];
    uint8_t used[256]; int nu=0;
    uint64_t tot=0; for(int i=0;i<256;i++){ if(hist[i]){used[nu++]=(uint8_t)i;tot+=hist[i];} }
    if(nu==0) return -1;
    uint32_t sum=0;
    for(int k=0;k<nu;k++){
        int s=used[k];
        uint32_t f=(uint32_t)((uint64_t)hist[s]*OCT_TOT/tot);
        if(f<1) f=1;
        freq[s]=(uint16_t)f; sum+=f;
    }
    while(sum>OCT_TOT){
        int best=-1; uint32_t bf=0;
        for(int k=0;k<nu;k++){ int s=used[k]; if(freq[s]>1 && freq[s]>bf){bf=freq[s];best=s;} }
        if(best<0) return -1;
        freq[best]--; sum--;
    }
    while(sum<OCT_TOT){
        int best=used[0];
        for(int k=1;k<nu;k++) if(hist[used[k]]>hist[best]) best=used[k];
        freq[best]++; sum++;
    }
    uint32_t acc=0;
    for(int s=0;s<256;s++){ cum[s]=(uint16_t)acc; acc+=freq[s]; }
    if(acc!=OCT_TOT) return -1;
    uint8_t *p=out,*end=out+cap;
    if((size_t)(end-p)<8) return -1;
    p[0]=(uint8_t)n;p[1]=(uint8_t)(n>>8);p[2]=(uint8_t)(n>>16);p[3]=(uint8_t)(n>>24); p+=4;
    if((size_t)(end-p) < (size_t)nu*8+16) return -1;
    p+=oct_put_var(p,(uint32_t)nu);
    for(int k=0;k<nu;k++){ int s=used[k]; *p++=(uint8_t)s; p+=oct_put_var(p,freq[s]); }
    uint8_t *lenp=p; if((size_t)(end-p)<4) return -1; p+=4;
    size_t tmpcap=n*2+64;
    uint8_t *tmp=malloc(tmpcap); if(!tmp) return -1;
    uint8_t *ptr=tmp+tmpcap;
    uint32_t state=OCT_RANS_L;
    for(size_t ii=n; ii-- >0; ){
        int s=sym[ii]; uint32_t f=freq[s];
        uint32_t xmax=((OCT_RANS_L >> OCT_PB) << 8) * f;
        while(state>=xmax){
            if(ptr<=tmp){ free(tmp); return -1; }
            *--ptr=(uint8_t)(state&0xFFu); state>>=8;
        }
        state=((state/f)<<OCT_PB)+(state%f)+cum[s];
    }
    if(ptr-tmp<4){ free(tmp); return -1; }
    ptr-=4; ptr[0]=(uint8_t)state; ptr[1]=(uint8_t)(state>>8); ptr[2]=(uint8_t)(state>>16); ptr[3]=(uint8_t)(state>>24);
    size_t rlen=(size_t)((tmp+tmpcap)-ptr);
    if(rlen>0xFFFFFFFFu || (size_t)(end-p)<rlen){ free(tmp); return -1; }
    lenp[0]=(uint8_t)rlen;lenp[1]=(uint8_t)(rlen>>8);lenp[2]=(uint8_t)(rlen>>16);lenp[3]=(uint8_t)(rlen>>24);
    memcpy(p,ptr,rlen); p+=rlen;
    free(tmp);
    *olen=(size_t)(p-out);
    return 0;
}

static size_t oct_encode_block(const uint8_t*s,size_t N,uint8_t*out,size_t cap,uint32_t T,size_t *tree_bytes_out){
    (void)tree_bytes_out;
    if(N<4||cap<32) return 0;
    size_t total=N-3;
    PidMap cm; if(pmap_init(&cm,1024)!=0) return 0;
    int overflow=0;
    for(size_t i=3;i<N;i++){
        uint32_t pid=morton24(s[i-1],s[i-2],s[i-3]);
        if(pmap_inc(&cm,pid,&overflow)!=0||overflow||cm.nent>MAX_CTX){ pmap_free(&cm); return 0; }
    }
    uint32_t K=cm.nent;
    Ent*ents=malloc((size_t)K*sizeof(Ent));
    if(!ents){ pmap_free(&cm); return 0; }
    uint32_t ei=0;
    for(uint32_t i=0;i<cm.cap;i++) if(cm.vals[i]){ ents[ei].pid=cm.keys[i]; ents[ei].cnt=cm.vals[i]; ents[ei].leaf=0; ei++; }
    qsort(ents,K,sizeof(Ent),cmp_ent);
    pmap_free(&cm);
    uint64_t*pref=malloc((size_t)(K+1)*sizeof(uint64_t));
    if(!pref){ free(ents); return 0; }
    pref[0]=0; for(uint32_t i=0;i<K;i++) pref[i+1]=pref[i]+ents[i].cnt;
    BuildCtx bc; memset(&bc,0,sizeof bc); bc.T=T;
    if(tree_init(&bc.tr)!=0){ free(pref); free(ents); return 0; }
    uint32_t root=build_node(&bc,ents,pref,0,K,0,NULL);
    free(pref);
    if(root==0xFFFFFFFFu){ tree_free(&bc.tr); free(ents); return 0; }
    int unique_leaf = (bc.shared==0);
    Tree *tr=&bc.tr;
    PidMap lm; uint32_t lcap=1024; while(lcap<(uint32_t)K*2) lcap<<=1;
    if(pmap_init(&lm,lcap)!=0){ tree_free(tr); free(ents); return 0; }
    for(uint32_t i=0;i<K;i++){
        if(pmap_put(&lm,ents[i].pid,ents[i].leaf+1)!=0){ pmap_free(&lm); tree_free(tr); free(ents); return 0; }
    }
    uint32_t nl=tr->nl;
    uint32_t*offs=malloc((size_t)nl*sizeof(uint32_t));
    uint32_t*ptr=malloc((size_t)nl*sizeof(uint32_t));
    uint32_t*lcnt=malloc((size_t)nl*sizeof(uint32_t));
    if(!offs||!ptr||!lcnt){ free(offs);free(ptr);free(lcnt);pmap_free(&lm);tree_free(tr);free(ents);return 0; }
    uint64_t accum=0;
    for(uint32_t l=0;l<nl;l++){ offs[l]=(uint32_t)accum; ptr[l]=(uint32_t)accum; lcnt[l]=tr->leaf_cnt[l]; accum+=tr->leaf_cnt[l]; }
    if(accum!=total){ free(offs);free(ptr);free(lcnt);pmap_free(&lm);tree_free(tr);free(ents);return 0; }
    uint8_t*reord=malloc(total);
    if(!reord){ free(offs);free(ptr);free(lcnt);pmap_free(&lm);tree_free(tr);free(ents);return 0; }
    int ok=1;
    for(size_t i=3;i<N;i++){
        uint32_t pid=morton24(s[i-1],s[i-2],s[i-3]);
        uint32_t lv=pmap_get(&lm,pid);
        if(!lv||lv-1>=nl){ ok=0; break; }
        uint32_t l=lv-1; reord[ptr[l]++]=s[i];
    }
    pmap_free(&lm); free(ptr); free(ents);
    if(!ok){ free(reord);free(offs);free(lcnt);tree_free(tr);return 0; }

    uint8_t *meta_buf=NULL,*nzbuf=NULL,*rbuf=NULL,*rawbuf=NULL,*nzreg=NULL,*rbreg=NULL;
    size_t meta_cap=total+65536, raw_cap=total+64;
    size_t reg_cap=total*2+ (total/OCT_CHUNK+2)*2048 + 1024;
    size_t plen=0;
    meta_buf=malloc(meta_cap); nzbuf=malloc(total+1); rbuf=malloc(total+2); rawbuf=malloc(raw_cap);
    nzreg=malloc(reg_cap); rbreg=malloc(reg_cap);
    if(!meta_buf||!nzbuf||!rbuf||!rawbuf||!nzreg||!rbreg) goto done;
    RcEnc mrc; rce_init(&mrc,meta_buf,meta_cap);
    TreeModels tm; tm_init(&tm);
    if(encode_tree_node(tr,root,0,&tm,&mrc)!=0) goto done;
    size_t meta_len=rce_flush(&mrc);
    if(!meta_len||mrc.pos>meta_cap) goto done;
    uint8_t st[256],pos[256];
    for(int i=0;i<256;i++){ st[i]=(uint8_t)i; pos[i]=(uint8_t)i; }
    OctBW bw={rawbuf,raw_cap,0,0,0};
    uint32_t zrun=0; size_t rnz=0,rrun=0;
    uint8_t prev_rank=0;
    for(size_t i=0;i<total;i++){
        uint8_t ch=reord[i]; int r=pos[ch];
        uint8_t d=(uint8_t)((unsigned)r-(unsigned)prev_rank);
        prev_rank=(uint8_t)r;
        if(d==0){ zrun++; }
        else {
            uint32_t b=zrun?oct_bitlen32(zrun):0;
            if(b>21) goto done;
            rbuf[rrun++]=(uint8_t)b;
            if(b){ for(int k=(int)b-2;k>=0;k--) obw_put(&bw,(zrun>>k)&1u,1); }
            zrun=0;
            nzbuf[rnz++]=(uint8_t)(d-1u);
        }
        if(r!=0){
            for(int j=r;j>0;j--){ st[j]=st[j-1]; pos[st[j]]=(uint8_t)j; }
            st[0]=ch; pos[ch]=0;
        }
    }
    if(zrun>0){
        uint32_t b=oct_bitlen32(zrun); if(b>21) goto done;
        rbuf[rrun++]=(uint8_t)b;
        for(int k=(int)b-2;k>=0;k--) obw_put(&bw,(zrun>>k)&1u,1);
    }
    size_t raw_len=obw_flush(&bw);
    if(bw.pos>raw_cap) goto done;
    size_t nz_len=0, rb_len=0;
    for(size_t off=0; off<rnz; off+=OCT_CHUNK){
        size_t n=rnz-off<OCT_CHUNK?rnz-off:OCT_CHUNK, cl=0;
        if(oct_rans_encode_chunk(nzbuf+off,n,nzreg+nz_len,reg_cap-nz_len,&cl)!=0) goto done;
        nz_len+=cl;
    }
    for(size_t off=0; off<rrun; off+=OCT_CHUNK){
        size_t n=rrun-off<OCT_CHUNK?rrun-off:OCT_CHUNK, cl=0;
        if(oct_rans_encode_chunk(rbuf+off,n,rbreg+rb_len,reg_cap-rb_len,&cl)!=0) goto done;
        rb_len+=cl;
    }
    {
        size_t need=3+24+meta_len+nz_len+rb_len+raw_len;
        if(need>cap) goto done;
        uint8_t *p=out;
        p[0]=s[0]; p[1]=s[1]; p[2]=s[2]; p+=3;
        uint32_t raw_field=(uint32_t)raw_len | (unique_leaf?0x80000000u:0u);
        uint32_t vals[6]={(uint32_t)meta_len,(uint32_t)rnz,(uint32_t)rrun,raw_field,(uint32_t)nz_len,(uint32_t)rb_len};
        for(int k=0;k<6;k++){ p[0]=(uint8_t)vals[k]; p[1]=(uint8_t)(vals[k]>>8); p[2]=(uint8_t)(vals[k]>>16); p[3]=(uint8_t)(vals[k]>>24); p+=4; }
        memcpy(p,meta_buf,meta_len); p+=meta_len;
        if(nz_len){ memcpy(p,nzreg,nz_len); p+=nz_len; }
        if(rb_len){ memcpy(p,rbreg,rb_len); p+=rb_len; }
        if(raw_len){ memcpy(p,rawbuf,raw_len); p+=raw_len; }
        plen=(size_t)(p-out);
    }
done:
    free(meta_buf);free(nzbuf);free(rbuf);free(rawbuf);free(nzreg);free(rbreg);
    free(reord);free(offs);free(lcnt);tree_free(tr);
    return plen;
}

static int dec_tree_node(RcDec*rc,TreeModels*tm,Tree*tr,int depth,uint32_t*out_idx,uint64_t*leaf_sum,uint64_t max_total){
    uint32_t idx;
    if(depth==8){
        if(tr->nn>=MAX_NODES) return -1;
        if(tree_newnode(tr,&idx)!=0) return -1;
        tr->nodes[idx].mask=0;
        int err=0; uint32_t cnt=dec_leaf_count(tm,rc,depth,&err);
        if(err||cnt==0||tr->nl>=MAX_LEAVES) return -1;
        *leaf_sum+=cnt; if(*leaf_sum>max_total) return -1;
        uint32_t lid; if(tree_newleaf(tr,cnt,&lid)!=0) return -1;
        tr->nodes[idx].leaf_id=lid; *out_idx=idx; return 0;
    }
    uint32_t mask=0;
    for(int c=0;c<8;c++) if(dec_mask_bit(tm,rc,depth,c)) mask|=1u<<c;
    if(tr->nn>=MAX_NODES) return -1;
    if(tree_newnode(tr,&idx)!=0) return -1;
    tr->nodes[idx].mask=(uint8_t)mask;
    if(mask==0){
        int err=0; uint32_t cnt=dec_leaf_count(tm,rc,depth,&err);
        if(err||cnt==0||tr->nl>=MAX_LEAVES) return -1;
        *leaf_sum+=cnt; if(*leaf_sum>max_total) return -1;
        uint32_t lid; if(tree_newleaf(tr,cnt,&lid)!=0) return -1;
        tr->nodes[idx].leaf_id=lid; *out_idx=idx; return 0;
    }
    int nc=popc8(mask); uint32_t base;
    if(tree_reserve_edges(tr,(uint32_t)nc,&base)!=0) return -1;
    tr->nodes[idx].first_edge=base;
    int p=0;
    for(int c=0;c<8;c++) if(mask>>c&1u){
        uint32_t ch;
        int e=dec_tree_node(rc,tm,tr,depth+1,&ch,leaf_sum,max_total);
        if(e) return e;
        tr->edges[base+(uint32_t)p++]=(uint32_t)ch;
    }
    *out_idx=idx; return 0;
}

typedef struct { const uint8_t *buf; size_t pos, len; uint64_t acc; int bits; } OctBR;
static int obr_get(OctBR *r, int n, uint32_t *out) {
    uint32_t v = 0;
    while (n > 0) {
        if (r->bits == 0) {
            if (r->pos >= r->len) return -1;
            r->acc = r->buf[r->pos++]; r->bits = 8;
        }
        int take = n < r->bits ? n : r->bits;
        v = (v << take) | (uint32_t)((r->acc >> (r->bits - take)) & ((1u << take) - 1u));
        r->bits -= take; n -= take;
    }
    *out = v; return 0;
}
static inline uint32_t oct_ld32(const uint8_t *p){ return (uint32_t)p[0]|((uint32_t)p[1]<<8)|((uint32_t)p[2]<<16)|((uint32_t)p[3]<<24); }
static int oct_get_var(const uint8_t **pp, const uint8_t *end, uint32_t *out){
    uint32_t v=0; int sh=0; const uint8_t *p=*pp;
    while(p<end && sh<35){ uint8_t b=*p++; v|=(uint32_t)(b&0x7f)<<sh; if(!(b&0x80)){ *pp=p; *out=v; return 0; } sh+=7; }
    return -1;
}
static int oct_rans_decode_chunk(const uint8_t **pp, const uint8_t *end, uint8_t *out, size_t maxn, size_t *nout){
    const uint8_t *p=*pp;
    if((size_t)(end-p)<4) return -1;
    uint32_t n=oct_ld32(p); p+=4;
    if(n==0||n>maxn) return -1;
    uint32_t nu; if(oct_get_var(&p,end,&nu)!=0||nu==0||nu>256) return -1;
    uint16_t freq[256]={0}, cum[256];
    uint32_t sum=0; uint8_t seen[256]={0};
    for(uint32_t k=0;k<nu;k++){
        if(p>=end) return -1;
        uint8_t s=*p++;
        uint32_t f; if(oct_get_var(&p,end,&f)!=0||f==0||f>OCT_TOT) return -1;
        if(seen[s]) return -1; seen[s]=1;
        freq[s]=(uint16_t)f; sum+=f;
    }
    if(sum!=OCT_TOT) return -1;
    if((size_t)(end-p)<4) return -1;
    uint32_t rlen=oct_ld32(p); p+=4;
    if(rlen<4 || (size_t)(end-p)<rlen) return -1;
    const uint8_t *rend=p+rlen;
    uint32_t code=oct_ld32(p); p+=4;
    uint32_t acc=0; for(int s=0;s<256;s++){ cum[s]=(uint16_t)acc; acc+=freq[s]; }
    uint16_t slot_tab[OCT_TOT];
    for(int s=0;s<256;s++){
        uint16_t f=freq[s];
        for(uint32_t k=0;k<f;k++) slot_tab[cum[s]+k]=(uint16_t)s;
    }
    for(uint32_t i=0;i<n;i++){
        uint32_t slot=code & (OCT_TOT-1u);
        uint16_t s=slot_tab[slot];
        uint32_t f=freq[s];
        code=f*(code>>OCT_PB)+slot-cum[s];
        while(code<OCT_RANS_L){
            if(p>=rend) return -1;
            code=(code<<8)|*p++;
        }
        out[i]=(uint8_t)s;
    }
    if(p!=rend) return -1;
    *pp=rend; *nout=n; return 0;
}

typedef struct { uint32_t key, ptr, end, next_slot; uint8_t nextb; } OctUEnt;
static inline uint32_t oct_resolve(OctUEnt *tab,uint32_t tmask,int tbits,Tree *tr,uint32_t root,uint32_t nl,
                                   const uint32_t *loff,const uint8_t *reord,uint32_t key,int *ok){
    uint32_t h=(key*2654435761u)>>(32-tbits);
    while(tab[h].key!=0xFFFFFFFFu && tab[h].key!=key) h=(h+1)&tmask;
    OctUEnt *E=&tab[h];
    if(E->key!=key){
        uint8_t x=(uint8_t)(key>>16), y=(uint8_t)(key>>8), z=(uint8_t)key;
        uint32_t node=root; int depth=0;
        while(depth<8 && tr->nodes[node].mask){
            unsigned bit=7u-(unsigned)depth;
            unsigned oct=((x>>bit)&1u)|(((y>>bit)&1u)<<1)|(((z>>bit)&1u)<<2);
            uint32_t mask=tr->nodes[node].mask;
            if(!((mask>>oct)&1u)){ *ok=0; return 0xFFFFFFFFu; }
            unsigned p=(unsigned)popc8(mask & ((1u<<oct)-1u));
            uint32_t ep=tr->nodes[node].first_edge+p;
            if(ep>=tr->ne){ *ok=0; return 0xFFFFFFFFu; }
            node=tr->edges[ep]; depth++;
            if(node>=tr->nn){ *ok=0; return 0xFFFFFFFFu; }
        }
        uint32_t lid=tr->nodes[node].leaf_id;
        if(lid>=nl){ *ok=0; return 0xFFFFFFFFu; }
        E->key=key; E->ptr=loff[lid]; E->end=E->ptr+tr->leaf_cnt[lid];
        if(E->ptr>=E->end){ *ok=0; return 0xFFFFFFFFu; }
        E->nextb=reord[E->ptr];
        E->next_slot=0xFFFFFFFFu;
    }
    return h;
}
static int oct_decode_block(const uint8_t*in,size_t plen,uint8_t*out,size_t N,size_t*tree_est_out){
    if(N<4||plen<27) return -1;
    out[0]=in[0]; out[1]=in[1]; out[2]=in[2];
    size_t total=N-3;
    uint32_t meta_len=oct_ld32(in+3), rnz=oct_ld32(in+7), rrun=oct_ld32(in+11);
    uint32_t raw_field=oct_ld32(in+15), nz_len=oct_ld32(in+19), rb_len=oct_ld32(in+23);
    uint32_t raw_len=raw_field&0x7FFFFFFFu;
    int unique_leaf=(int)(raw_field>>31);
    size_t off=27;
    if(meta_len>(size_t)plen-off) return -1;
    const uint8_t *meta=in+off; off+=meta_len;
    if(nz_len>(size_t)plen-off) return -1;
    const uint8_t *nzreg=in+off; off+=nz_len;
    if(rb_len>(size_t)plen-off) return -1;
    const uint8_t *rbreg=in+off; off+=rb_len;
    if(raw_len>(size_t)plen-off) return -1;
    const uint8_t *raw=in+off; off+=raw_len;
    if((size_t)rnz>total || (size_t)rrun>total+1 || rrun<1 || rrun>(size_t)rnz+1 || raw_len>total+128) return -1;
    if(rnz==0 && rrun!=1) return -1;

    RcDec rc; rcd_init(&rc,meta,meta_len);
    Tree tr; if(tree_init(&tr)!=0){tree_free(&tr);return -1;}
    TreeModels tm; tm_init(&tm);
    uint64_t leaf_sum=0; uint32_t root;
    if(dec_tree_node(&rc,&tm,&tr,0,&root,&leaf_sum,total)!=0||leaf_sum!=total){
        tree_free(&tr); return -1;
    }
    uint32_t nl=tr.nl;
    typedef struct { uint32_t ptr, end; uint8_t nextb; } OctLeaf;
    OctLeaf *leafs=unique_leaf?NULL:malloc((size_t)nl*sizeof(OctLeaf));
    uint8_t*reord=malloc(total+1);
    uint8_t*nzbuf=rnz?malloc(rnz):NULL;
    uint8_t*rbuf=rrun?malloc(rrun):NULL;
    if((!unique_leaf&&!leafs)||!reord||(rnz&&!nzbuf)||!rbuf){
        free(leafs);free(reord);free(nzbuf);free(rbuf);tree_free(&tr);
        return -2;
    }
    int ok=1;
    if(rnz){
        const uint8_t *p=nzreg, *e=nzreg+nz_len;
        size_t got=0;
        while(got<rnz){
            size_t n=0;
            if(oct_rans_decode_chunk(&p,e,nzbuf+got,rnz-got,&n)!=0){ ok=0; break; }
            got+=n;
        }
        if(ok && p!=e) ok=0;
    } else if(nz_len!=0) ok=0;
    if(ok){
        const uint8_t *p=rbreg, *e=rbreg+rb_len;
        size_t got=0;
        while(got<rrun){
            size_t n=0;
            if(oct_rans_decode_chunk(&p,e,rbuf+got,rrun-got,&n)!=0){ ok=0; break; }
            got+=n;
        }
        if(ok && p!=e) ok=0;
    }
    if(ok){
        OctBR br={raw,0,raw_len,0,0};
        uint8_t st[256]; for(int i=0;i<256;i++) st[i]=(uint8_t)i;
        size_t produced=0,nidx=0,ridx=0;
        uint32_t cur_rank=0;
        while(produced<total){
            if(ridx>=rrun){ ok=0; break; }
            uint32_t b=rbuf[ridx++];
            uint32_t run=0;
            if(b>21){ ok=0; break; }
            if(b>0){
                uint32_t low=0;
                if(obr_get(&br,(int)b-1,&low)!=0){ ok=0; break; }
                run=(1u<<(b-1))|low;
            }
            if(run>total-produced){ ok=0; break; }
            if(run){
                if(cur_rank==0){ memset(reord+produced,st[0],run); produced+=run; }
                else {
                    for(uint32_t k=0;k<run;k++){
                        uint8_t ch=st[cur_rank];
                        for(uint32_t j=cur_rank;j>0;j--) st[j]=st[j-1];
                        st[0]=ch; reord[produced++]=ch;
                    }
                }
            }
            if(produced==total) break;
            if(nidx>=rnz){ ok=0; break; }
            uint32_t d=(uint32_t)nzbuf[nidx++]+1u;
            cur_rank=(cur_rank+d)&255u;
            uint8_t ch=st[cur_rank];
            for(uint32_t j=cur_rank;j>0;j--) st[j]=st[j-1];
            st[0]=ch;
            reord[produced++]=ch;
        }
        if(ok && (nidx!=rnz || ridx!=rrun)) ok=0;
    }
    if(ok && unique_leaf){
        uint32_t tsz=16; while(tsz < nl*8) tsz<<=1;
        uint32_t tmask=tsz-1, tbits=0; while((1u<<tbits)<tsz) tbits++;
        OctUEnt *tab=malloc((size_t)tsz*sizeof(OctUEnt));
        uint32_t *loff=malloc((size_t)nl*4);
        if(!tab||!loff) ok=0;
        else{
            memset(tab,0xFF,(size_t)tsz*sizeof(OctUEnt));
            uint64_t acc=0; for(uint32_t l=0;l<nl;l++){ loff[l]=(uint32_t)acc; acc+=tr.leaf_cnt[l]; }
            uint32_t key=((uint32_t)out[2]<<16)|((uint32_t)out[1]<<8)|out[0];
            uint32_t cur=oct_resolve(tab,tmask,tbits,&tr,root,nl,loff,reord,key,&ok);
            for(size_t i=3;i<N && ok;i++){
                if(cur==0xFFFFFFFFu){ ok=0; break; }
                OctUEnt *E=&tab[cur];
                if(E->ptr>=E->end){ ok=0; break; }
                uint8_t nv=E->nextb;
                /* After the final byte there is no next context in the tree;
                 * resolving it eagerly rejected valid streams whose closing
                 * 3-byte window never occurs as a context. */
                if(i+1==N){ out[i]=nv; break; }
                uint32_t nxt=E->next_slot;
                if(nxt==0xFFFFFFFFu){
                    uint32_t nk=((E->key>>8)&0xFFFFu)|((uint32_t)nv<<16);
                    nxt=oct_resolve(tab,tmask,tbits,&tr,root,nl,loff,reord,nk,&ok);
                    if(!ok) break;
                    E->next_slot=nxt;
                }
                E->ptr++;
                if(E->ptr<E->end){
                    E->nextb=reord[E->ptr];
                    uint32_t nk2=((E->key>>8)&0xFFFFu)|((uint32_t)E->nextb<<16);
                    /* This precomputes the transition for the NEXT visit to
                     * this bucket, which may be the stream's final byte and
                     * therefore have no following context in the tree.
                     * A missing key here is not an error yet: leave the
                     * sentinel so a real visit resolves (and validates) it,
                     * while the final-byte path above never resolves it. */
                    int sok=1;
                    uint32_t ns=oct_resolve(tab,tmask,tbits,&tr,root,nl,loff,reord,nk2,&sok);
                    E->next_slot=sok?ns:0xFFFFFFFFu;
                } else E->next_slot=0xFFFFFFFFu;
                out[i]=nv;
                cur=nxt;
            }
        }
        free(tab); free(loff);
    } else if(ok){
        uint64_t accum=0;
        for(uint32_t l=0;l<nl;l++){
            leafs[l].ptr=(uint32_t)accum;
            accum+=tr.leaf_cnt[l];
            leafs[l].end=(uint32_t)accum;
            if(leafs[l].ptr>=leafs[l].end){ ok=0; break; }
            leafs[l].nextb=reord[leafs[l].ptr];
        }
        if(ok){
            enum { OC_CSZ = 2048 };
            uint64_t *cent = malloc(OC_CSZ * sizeof(uint64_t));
            if (!cent) ok = 0;
            else {
                for (int i = 0; i < OC_CSZ; i++) cent[i] = 0xFFFFFFFFFFFFFFFFull;
                uint32_t key=((uint32_t)out[2]<<16)|((uint32_t)out[1]<<8)|out[0];
                for(size_t i=3;i<N && ok;i++){
                    uint32_t ch=(key*2654435761u)>>(32-11);
                    uint64_t e=cent[ch];
                    uint32_t lid;
                    if((uint32_t)(e>>16)==key && (uint32_t)(e&0xFFFFu)<nl) lid=(uint32_t)(e&0xFFFFu);
                    else {
                        uint8_t x=(uint8_t)(key>>16), y=(uint8_t)(key>>8), z=(uint8_t)key;
                        uint32_t node=root; int depth=0;
                        while(depth<8 && tr.nodes[node].mask){
                            unsigned bit=7u-(unsigned)depth;
                            unsigned oct=((x>>bit)&1u)|(((y>>bit)&1u)<<1)|(((z>>bit)&1u)<<2);
                            uint32_t mask=tr.nodes[node].mask;
                            if(!((mask>>oct)&1u)){ ok=0; break; }
                            unsigned p=(unsigned)popc8(mask & ((1u<<oct)-1u));
                            uint32_t ep=tr.nodes[node].first_edge+p;
                            if(ep>=tr.ne){ ok=0; break; }
                            node=tr.edges[ep]; depth++;
                            if(node>=tr.nn){ ok=0; break; }
                        }
                        if(!ok) break;
                        lid=tr.nodes[node].leaf_id;
                        if(lid>=nl){ ok=0; break; }
                        cent[ch]=((uint64_t)key<<16)|(uint64_t)(lid&0xFFFFu);
                    }
                    OctLeaf *L=&leafs[lid];
                    if(L->ptr>=L->end){ ok=0; break; }
                    uint8_t nv=L->nextb;
                    L->ptr++;
                    if(L->ptr<L->end) L->nextb=reord[L->ptr];
                    out[i]=nv;
                    key=((key>>8)&0xFFFFu)|((uint32_t)nv<<16);
                }
            }
            free(cent);
        }
    }
    if(tree_est_out) *tree_est_out=meta_len;
    free(leafs);free(reord);free(nzbuf);free(rbuf);tree_free(&tr);
    return ok?0:-1;
}

static int cpenc_compress_core(const void *sv, size_t sl, void *dv, size_t *dl,
                               int mo, int no_bwt, int no_lz, int no_lag) {
    int v7 = getenv("CPENC_V7") != NULL;
    if (*dl < 4) return -1;
    size_t room = v7 ? *dl : *dl - 4;
    size_t bl = room;
    /* Only the outermost call carries the policy; everything it spawns
     * (segments, the match layer's token stream, BWT's inner block) is
     * already inside the layout the policy is about. */
    int ra = (t_enc_depth == 0) && t_enc_ra;
    t_enc_depth++;
    int rc = cpenc_compress_body(sv, sl, dv, &bl, mo, no_bwt, no_lz, no_lag, ra);
    t_enc_depth--;
    if (rc != 0) return rc;
    if (bl < CPENC_HEADER_SIZE || bl > room) return -1;
    uint8_t *d = (uint8_t *)dv;
    if (v7) {
        d[2] = 7;                       /* hdr_head wrote CPENC_VERSION */
        *dl = bl;
        return 0;
    }
    d[2] = CPENC_VERSION;
    hdr_comp(d, (uint32_t)(bl - CPENC_HEADER_SIZE + 4));
    {
        /* If SEG block where all sub-blocks are v8+ non-HEX, combine their
         * already-computed CRCs in O(n_seg) with zero second scan of sv. */
        int combined = 0;
        uint32_t acc = 0;
        if (d[3] == CPENC_STRIDE_SEG && bl >= CPENC_HEADER_SIZE + 4) {
            uint32_t n_seg = ld32le(d + CPENC_HEADER_SIZE);
            if (n_seg >= 1 && bl >= CPENC_HEADER_SIZE + 4 + (size_t)n_seg * 4) {
                const uint8_t *lp = d + CPENC_HEADER_SIZE + 4;
                const uint8_t *sp = lp + (size_t)n_seg * 4;
                size_t uacc = 0;
                int ok = 1;
                for (uint32_t k = 0; k < n_seg; k++) {
                    uint32_t clen = ld32le(lp + (size_t)k * 4);
                    if (clen < CPENC_HEADER_SIZE + 4 || (size_t)(sp - d) + clen > bl) { ok = 0; break; }
                    if (sp[2] < 8 || sp[3] == CPENC_STRIDE_HEX) { ok = 0; break; }
                    uint32_t sc = ld32le(sp + 8);
                    if (sc < 4 || CPENC_HEADER_SIZE + (size_t)sc > clen) { ok = 0; break; }
                    uint32_t ulen = ld32le(sp + 4);
                    uint32_t scrc = ld32le(sp + CPENC_HEADER_SIZE + sc - 4);
                    acc = (k == 0) ? scrc : cpenc_crc32_combine(acc, scrc, ulen);
                    uacc += ulen;
                    sp += clen;
                }
                if (ok && uacc == sl) combined = 1;
            }
        }
        st32le(d + bl, combined ? acc : cpenc_crc32(sv, sl));
    }
    *dl = bl + 4;
    return 0;
}
int cpenc_compress_impl(const void *sv, size_t sl, void *dv, size_t *dl, int mo, int no_bwt, int no_lz) {
    return cpenc_compress_core(sv, sl, dv, dl, mo, no_bwt, no_lz, 0);
}
static int cpenc_compress_body(const void *sv, size_t sl, void *dv, size_t *dl,
                               int mo, int no_bwt, int no_lz, int no_lag, int ra) {
    lg2_init();
    const uint8_t *s=(const uint8_t*)sv; uint8_t *d=(uint8_t*)dv;
    if(*dl<CPENC_HEADER_SIZE) return -1;
    if(sl>0xFFFFFFFFU) return -2;
    mo=mo<0?0:mo>4?4:mo;
    if(sl==0){memset(d,0,CPENC_HEADER_SIZE);hdr_put((uint8_t*)d,CPENC_STRIDE_RAW,0,0);
        *dl=CPENC_HEADER_SIZE;return 0;}
    /* Tiny inputs: the stride/group machinery breaks down (gs can be 0)
     * and compression gains are nil — store RAW, always safe to decode. */
    if(sl<64){
        if(*dl<CPENC_HEADER_SIZE+1+sl) return -1;
        hdr_put((uint8_t*)d,CPENC_STRIDE_RAW,(uint32_t)sl,(uint32_t)(1+sl));
        d[CPENC_HEADER_SIZE]=CPENC_LAG_NONE;
        memcpy(d+CPENC_HEADER_SIZE+1,s,sl);*dl=CPENC_HEADER_SIZE+1+sl;return 0;
    }

    /* Small-page random-access fast path (<=16 KiB, e.g. 4K/16K zswap/swap):
     * skips vfeat/hex/BWT/multi-stride/512KB-hash-clear and runs an L1-cached
     * 8 KB LZ + single-pass Huffman (or RAW), 100% standard wire format. */
    if (ra && sl <= 16384 && !(no_bwt && no_lz)) {
        uint8_t tok[17408];
        size_t tn = ref_encode_small(s, sl, tok, sizeof(tok));
        size_t raw_tot = CPENC_HEADER_SIZE + 1 + sl;
        if (tn > 0 && tn + CPENC_HEADER_SIZE + 1 + 4 < sl) {
            /* Emit CPENC_STRIDE_REF wrapping inner CPENC_STRIDE_1 (Huffman) or RAW */
            uint8_t *inner = d + CPENC_HEADER_SIZE;
            size_t icap = (*dl > CPENC_HEADER_SIZE + 4) ? (*dl - CPENC_HEADER_SIZE - 4) : 0;
            size_t ilen = 0;
            /* Try 1-pass Huffman on token stream if >= 512 bytes */
            if (tn >= 256 && icap >= CPENC_HEADER_SIZE + 3 + tn + 4) {
                uint32_t fq[256]; freq256(tok, tn, fq);
                uint8_t lens[256]; uint16_t code[256]; uint8_t bits[256];
                hlens(fq, lens); hcodes(lens, code, bits);
                uint8_t *ho = inner + CPENC_HEADER_SIZE;
                ho[0] = CPENC_LAG_NONE;
                ho[1] = 0; /* order = 0 */
                ho[2] = 2; /* tag = 2 (Huffman) */
                uint32_t used = h_enc(tok, tn, lens, code, bits, ho + 3, icap - CPENC_HEADER_SIZE - 3 - 4);
                if (used > 0 && (size_t)used + 3 < 1 + tn) {
                    size_t body = 3 + (size_t)used;
                    hdr_put(inner, 1, (uint32_t)tn, (uint32_t)(body + 4));
                    st32le(inner + CPENC_HEADER_SIZE + body, cpenc_crc32(tok, tn));
                    ilen = CPENC_HEADER_SIZE + body + 4;
                }
            }
            if (ilen == 0 && icap >= CPENC_HEADER_SIZE + 1 + tn + 4) {
                hdr_put(inner, CPENC_STRIDE_RAW, (uint32_t)tn, (uint32_t)(1 + tn + 4));
                inner[CPENC_HEADER_SIZE] = CPENC_LAG_NONE;
                memcpy(inner + CPENC_HEADER_SIZE + 1, tok, tn);
                st32le(inner + CPENC_HEADER_SIZE + 1 + tn, cpenc_crc32(tok, tn));
                ilen = CPENC_HEADER_SIZE + 1 + tn + 4;
            }
            if (ilen > 0 && CPENC_HEADER_SIZE + ilen < raw_tot) {
                hdr_put(d, CPENC_STRIDE_REF, (uint32_t)sl, (uint32_t)ilen);
                *dl = CPENC_HEADER_SIZE + ilen;
                return 0;
            }
        }
        /* Fallback: single-pass Huffman directly on raw page, else RAW */
        if (*dl >= CPENC_HEADER_SIZE + 3 + sl) {
            {
            uint32_t fq[256]; freq256(s, sl, fq);
            uint8_t lens[256]; uint16_t code[256]; uint8_t bits[256];
            hlens(fq, lens); hcodes(lens, code, bits);
            uint8_t *ho = d + CPENC_HEADER_SIZE;
            ho[0] = CPENC_LAG_NONE;
            ho[1] = 0;
            ho[2] = 2;
            uint32_t used = h_enc(s, sl, lens, code, bits, ho + 3, *dl - CPENC_HEADER_SIZE - 3);
            if (used > 0 && (size_t)used + 3 < 1 + sl) {
                hdr_put(d, 1, (uint32_t)sl, (uint32_t)(3 + used));
                *dl = CPENC_HEADER_SIZE + 3 + (size_t)used;
                return 0;
            }
        }
        }
        if (*dl < raw_tot) return -1;
        hdr_put(d, CPENC_STRIDE_RAW, (uint32_t)sl, (uint32_t)(1 + sl));
        d[CPENC_HEADER_SIZE] = CPENC_LAG_NONE;
        memcpy(d + CPENC_HEADER_SIZE + 1, s, sl);
        *dl = raw_tot;
        return 0;
    }

    /* Algebraic gate: w is the f(x1)=f(x2) statistic over the window
     * vector.  A block with almost no repeated 4-byte windows cannot win
     * with a match layer, so REF/BWT are skipped instead of trial-
     * compressed.  Measured: floats and BF16 lose zero ratio while the
     * encoder gets 1.6-2.4x faster; text/records/ELF keep w >= 0.6 and run
     * both candidates unchanged.  Inner recursions (no_bwt && no_lz) skip
     * the measurement; CPENC_NO_GATE disables the gate for A/B tests. */
    int allow_ref = 1, allow_bwt = 1;
    VFeat vf; memset(&vf, 0, sizeof(vf));
    int vf_valid = 0;
    if (!(no_bwt && no_lz) && (!getenv("CPENC_NO_GATE") || getenv("CPENC_VFEAT"))) {
        int vf_deep = getenv("CPENC_VFEAT") || getenv("CPENC_CHOOSE");
        vfeat(s, sl, &vf, vf_deep);
        vf_valid = 1;
        if (getenv("CPENC_VFEAT"))
            fprintf(stderr, "VFEAT n=%zu z=%.3f a2=%.3f a4=%.3f a8=%.3f w=%.4f "
                    "r1=%.3f r2=%.3f r4=%.3f r8=%.3f r16=%.3f kbest=%d drho=%.3f lr=%.4f lr16=%.4f lr32=%.4f cover=%.3f ap1=%.3f ap2=%.3f rsim=%.3f rdup=%.3f dapprox=%.3f dshape=%.3f ms=%.3f ml=%.3f e0=%.3f d4=%.3f\n",
                    sl, vf.z, vf.a2, vf.a4, vf.a8, vf.w,
                    vf.rho[1], vf.rho[2], vf.rho[4], vf.rho[8], vf.rho[16],
                    vf.kbest, vf.drho, vf.lr, vf.lr16, vf.lr32, vf.cover, vf.ap1, vf.ap2, vf.rsim, vf.rdup, vf.dapprox, vf.dshape, vf.ml_short, vf.ml_long, vf.e0, vf.d4);
        allow_ref = vf.w >= 0.005;
        allow_bwt = vf.w >= 0.10;
        if (!allow_ref && !allow_bwt && vf.z < 0.02 && vf.a2 < 0.02 && vf.a4 < 0.02 && vf.a8 < 0.02 &&
            sl >= 4096 && sl < CPENC_SEG_MIN && ent(s, 4096) > 7.85 && ent(s + sl / 2, 2048) > 7.85) {
            if (*dl < CPENC_HEADER_SIZE + 1 + sl) return -1;
            hdr_put((uint8_t*)d, CPENC_STRIDE_RAW, (uint32_t)sl, (uint32_t)(1 + sl));
            d[CPENC_HEADER_SIZE] = CPENC_LAG_NONE;
            memcpy(d + CPENC_HEADER_SIZE + 1, s, sl);
            *dl = CPENC_HEADER_SIZE + 1 + sl;
            return 0;
        }
        /* Threshold rule (fitted on 32 text blocks, 30/32): when both
         * approximation rates are high the block is REF territory, else
         * context/BWT territory (the short-range model).  ap1/ap2 are cheap
         * O(k) counts now computed on every path, so this runs by default;
         * the k-rate clause still needs with_rho (CPENC_CHOOSE/VFEAT).
         * CPENC_NO_CHOOSE restores the old "try both" route for A/B tests.
         * Exclusive choice = one match layer instead of two. */
        if (!getenv("CPENC_NO_CHOOSE") && allow_ref && allow_bwt) {
            /* REF -> context.  Two REF regimes measured: smooth
             * near-duplicates (both approximation rates high) and
             * fixed-width records (k-rate peak at 8, as in ELF).  Blocks
             * near the boundary run both candidates. */
            int ref_conf = (vf.ap1 >= 0.241 && vf.ap2 >= 0.129) ||
                           (vf_deep && vf.kbest == 8 && vf.drho >= 0.10);
            /* Both rates must be low: a periodic line such as a log record
             * has ap1~0.19 but ap2~0.085 and wants REF, while word-salad
             * text (ap1~0.19, ap2~0.05) wants the context model. */
            int bwt_conf = (vf.ap1 <= 0.200 && vf.ap2 <= 0.070);
            if (ref_conf) allow_bwt = 0;
            else if (bwt_conf) allow_ref = 0;
        }
    }
    /* The octree model only pays on context-heavy, low-approximation data
     * (word-salad text).  Running it on REF/structured/float blocks costs a
     * full tree build + MTF/rANS pass and never wins there. */
    int oct_gate = allow_bwt;
    if (vf_valid && (vf.ap1 > 0.200 || vf.ap2 > 0.070)) oct_gate = 0;

    /* v4: hex-ascii layer — text-form numbers (log hex dumps) waste the
     * delta machinery on half-byte interleave ('F' 'F' = 0xFF, two chars
     * per value).  Detect hex-heavy text, fold 2 chars -> 1 byte, and keep
     * the non-hex layout chars (newlines etc.) in a position table so the
     * byte stream is restored exactly.  Encoded as [bin_len u32][n_sep u32]
     * [(idx LEB128)(char)]*n_sep [bin bytes]. */
    int hex_mode = 0;
    uint8_t *hexbuf = NULL;
    /* Sampling gate first: deciding whether to try the hex layer by
     * scanning every byte costs 12-18ms on an 8MB block — 18% of total
     * compression time, and 39% on a small KV block.  Binary data has
     * 22/256 = 8.6% hex characters and hex text is >=90%, so four spread
     * windows separate them; anything in between still gets the exact
     * scan, so the only risk is a hex file whose every sampled window
     * looks binary. */
    int hex_scan = (sl < 256 || (no_bwt && no_lz)) ? 0 : 1;
    if (hex_scan && sl >= 8192) {
        hex_scan = 0;
        for (int k = 0; k < 4 && !hex_scan; k++) {
            size_t off = (sl - 2048) * (size_t)k / 3;
            size_t hx = 0;
            for (size_t i = 0; i < 2048; i++) {
                uint8_t c = s[off + i];
                if ((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') ||
                    (c >= 'A' && c <= 'F')) hx++;
            }
            if (hx * 2 >= 2048) hex_scan = 1;      /* >=50%: look properly */
        }
    }
    if (hex_scan) {
        size_t hexc = 0, badc = 0, hi_upper = 0, hi_lower = 0;
        for (size_t i = 0; i < sl; i++) {
            uint8_t c = s[i];
            if ((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F')) {
                hexc++;
                if (c >= 'a') hi_lower++;
                else if (c >= 'A') hi_upper++;
            }
            else if (c == '\n' || c == '\r' || c == '\t' || c == ' ' || c == ':' || c == ',' || c == '-' || c == '|') { /* layout chars ok */ }
            else badc++;
        }
        /* >=90% hex chars, <1% foreign, uniform case ('B' vs 'b' both map to
         * one nibble — mixed case would lose letters on restore) */
        if (hexc * 10 >= sl * 9 && badc * 100 < sl && (hi_upper == 0 || hi_lower == 0)) {
            uint8_t hex_case = hi_upper > 0 ? 1 : 0;
            /* A lone nibble (odd digit count, or one left before a foreign
             * char) travels in the separator table as a character, and it
             * has to carry the block's case: writing it lowercase turned
             * the last 'A' of 257 of them into 'a' on the way back. */
            uint8_t hex_lit = (uint8_t)(hex_case ? 'A' : 'a');
            /* The separator table is written at offset 13+sl and moved down
             * afterwards, so it needs its own worst-case scratch.  The gate
             * above guarantees at least 90% hex characters, so separators are
             * at most sl/10; each separator can cost two entries (a lone
             * nibble and the separator itself), and an entry is a LEB128 index
             * (up to 5 bytes) plus the character — 1.2*sl in the limit.  The
             * old sl/2+16 was not enough: 9 hex digits per line hits the gate
             * exactly and overran it by 3.1MB on an 8MB block. */
            size_t blk = 13 + sl + sl + sl / 4 + 64;
            hexbuf = malloc(blk);
            if (hexbuf) {
                size_t n_sep = 0, bin_len = 0;
                size_t v = 0;                        /* values emitted so far */
                int pend = -1;                       /* pending hex nibble */
                uint32_t orig_len = (uint32_t)sl;
                for (size_t i = 0; i < sl; i++) {
                    uint8_t c = s[i];
                    int hv;
                    if (c >= '0' && c <= '9') hv = c - '0';
                    else if (c >= 'a' && c <= 'f') hv = c - 'a' + 10;
                    else if (c >= 'A' && c <= 'F') hv = c - 'A' + 10;
                    else hv = -1;
                    if (hv >= 0) {
                        if (pend < 0) pend = hv;
                        else { hexbuf[13 + bin_len] = (uint8_t)((pend << 4) | hv); bin_len++; pend = -1; v++; }
                    } else {
                        if (pend >= 0) {             /* lone nibble kept as char */
                            uint32_t p = (uint32_t)v;
                            uint8_t lb[4]; int ln = 0;
                            do { lb[ln++] = (uint8_t)(p & 0x7F); p >>= 7; if (p) lb[ln - 1] |= 0x80; } while (p);
                            for (int b2 = 0; b2 < ln; b2++) hexbuf[13 + sl + n_sep++] = lb[b2];
                            hexbuf[13 + sl + n_sep++] = (uint8_t)(pend < 10 ? '0' + pend : hex_lit + pend - 10);
                            pend = -1;
                        }
                        uint32_t p = (uint32_t)v;
                        uint8_t lb[4]; int ln = 0;
                        do { lb[ln++] = (uint8_t)(p & 0x7F); p >>= 7; if (p) lb[ln - 1] |= 0x80; } while (p);
                        for (int b2 = 0; b2 < ln; b2++) hexbuf[13 + sl + n_sep++] = lb[b2];
                        hexbuf[13 + sl + n_sep++] = c;
                    }
                }
                if (pend >= 0) {
                    uint32_t p = (uint32_t)v;
                    uint8_t lb[4]; int ln = 0;
                    do { lb[ln++] = (uint8_t)(p & 0x7F); p >>= 7; if (p) lb[ln - 1] |= 0x80; } while (p);
                    for (int b2 = 0; b2 < ln; b2++) hexbuf[13 + sl + n_sep++] = lb[b2];
                    hexbuf[13 + sl + n_sep++] = (uint8_t)(pend < 10 ? '0' + pend : hex_lit + pend - 10);
                }
                /* The allocation above is sized for the worst case the gate
                 * can admit; this guards the invariant rather than a known
                 * input, so a future bound change fails loudly instead of
                 * quietly corrupting the heap. */
                if ((size_t)13 + bin_len + n_sep > blk) { free(hexbuf); return -1; }
                memmove(hexbuf + 13 + bin_len, hexbuf + 13 + sl, n_sep);  /* table after bin: lag scan sees clean bin */
                hexbuf[0] = (uint8_t)(orig_len & 0xFF); hexbuf[1] = (uint8_t)((orig_len >> 8) & 0xFF);
                hexbuf[2] = (uint8_t)((orig_len >> 16) & 0xFF); hexbuf[3] = (uint8_t)((orig_len >> 24) & 0xFF);
                hexbuf[4] = hex_case;
                hexbuf[5] = (uint8_t)(bin_len & 0xFF); hexbuf[6] = (uint8_t)((bin_len >> 8) & 0xFF);
                hexbuf[7] = (uint8_t)((bin_len >> 16) & 0xFF); hexbuf[8] = (uint8_t)((bin_len >> 24) & 0xFF);
                hexbuf[9] = (uint8_t)(n_sep & 0xFF); hexbuf[10] = (uint8_t)((n_sep >> 8) & 0xFF);
                hexbuf[11] = (uint8_t)((n_sep >> 16) & 0xFF); hexbuf[12] = (uint8_t)((n_sep >> 24) & 0xFF);
                sl = 13 + bin_len + n_sep;
                s = hexbuf;
                hex_mode = 1;
            }
        }
    }

    /* v5: internal segmentation — mixed blocks (struct tables + text +
     * random...) can't share one lag/stride; a single global pick helps
     * the sampled region and hurts the rest.  Split into 64KB segments,
     * each compressed independently as a sub-block (own lag/stride/tags);
     * segment lengths make the stream self-delimiting.  Segments smaller
     * than the threshold recurse as plain single-block calls.
     *
     * Below 1MB the split used to be skipped, which cost whole blocks: a
     * 384KB byte-plane split of a K tensor (compressible high bytes, then
     * random low bytes) has every group straddling both halves, so no tag
     * can price it and the block fell to RAW at 1.00x where xz reaches
     * 1.17x.  The spread test below segments those without paying the
     * per-segment overhead on blocks that really are homogeneous. */
    /* Segment size.  It is the content-isolation granularity (big enough
     * that the per-segment table costs fade, small enough to keep mixed
     * regions apart), and it must be a pure function of the configuration
     * and the DATA: an earlier version widened it to sl/nthr ("one big
     * chunk per core"), which made the encoder's output depend on
     * CPENC_THREADS.  The nested calls a top-level block makes — the match
     * layer recompressing its token stream (ref_try), and every segment a
     * worker compresses — run this same code, and ref_try runs on the main
     * thread where the t_in_worker guard is clear, so a thread count of 4
     * cut an 8MB records block into 2MB chunks at the top and 1MB chunks
     * inside the match layer instead of the 512KB both used at t=1.  4 x
     * 1MB chunks is exactly the pathological split for that token stream:
     * 1MB < 2*seg_sz forces the 64KB fallback, whose chunks then trip the
     * constant-block test (ent < 1.0) and switch segmentation off entirely,
     * and 1373045 bytes became 1540207 (6.1095x -> 5.4464x).  The pool
     * splits by the shared counter now, so the per-core chunking buys
     * nothing: the configured size feeds 4 workers just as well, and the
     * top level is bit-identical at any thread count.
     *
     * cpenc_set_segment_size() is the supported knob; CPENC_CHUNK remains
     * the benchmark hook and wins over it (see the hook below).  Either way
     * the value is the same for every call in the block, so neither can
     * reintroduce a thread-count dependency. */
    size_t seg_sz = cpenc_segment_size();
    int want_seg = (sl >= CPENC_SEG_MIN);
    /* The spread test must not fire on a block that is already one
     * segment: n_seg would be 1 and the recursive call would re-enter
     * this branch with the same size — infinite recursion (a 256KB
     * segment of records overflowed the stack the moment SEG_SIZE was
     * raised above the 128KB test threshold).  It compares against the
     * *configured* size, so a larger setting suppresses this sub-1MB split
     * (the block is not even two segments long at that granularity); the
     * 64KB fallback below still applies exactly as before. */
    if (!want_seg && sl > seg_sz && sl >= (128u << 10)) {
        size_t w = 1024, nw = 16;
        double lo = 9.0, hi = 0.0;
        if (sl / w >= nw) {
            for (size_t i = 0; i < nw; i++) {
                size_t off = (sl - w) * i / (nw - 1);
                double e = ent(s + off, w);
                if (e < lo) lo = e;
                if (e > hi) hi = e;
            }
            want_seg = (hi - lo) > 1.0;
        }
    }
    int nthr = seg_threads(16);
    if (sl < 2 * seg_sz) seg_sz = (64u << 10);   /* too small to split coarsely */
    /* Env tuning hook: top level only (nested calls pass no_lz).  Its
     * precedence is deliberate and documented: CPENC_CHUNK, when set to a
     * value >= 4096, overrides cpenc_set_segment_size().  It keeps the old
     * unrounded semantics because existing benchmark scripts pass values
     * that were never validated. */
    if (!no_lz) {
        const char *cs = getenv("CPENC_CHUNK");
        if (cs) { long v = atol(cs); if (v >= 4096) seg_sz = (size_t)v; }
    }
    size_t n_seg = want_seg ? (sl + seg_sz - 1) / seg_sz : 0;
    /* n_seg < 2 would recurse into this same branch at the same size;
     * ent < 1.0 means a constant block, which the normal path encodes in
     * a few bytes. */
    if (want_seg && (n_seg < 2 || ent(s, 2048) < 1.0)) want_seg = 0;
    if (want_seg && (size_t)nthr > n_seg) nthr = (int)n_seg;
    if (want_seg) {
        /* Multi-point distribution probe: detect heterogeneous (mixed) blocks
         * across 16 spread 2KB windows (<30us).  Mixed blocks skip monolithic
         * pre_ref and route each segment independently via its own vfeat(). */
        int block_mixed = 0;
        if (!no_lz && !hex_mode && !ra && allow_ref && sl >= (256u << 10)) {
            const size_t KW = 16, W = 2048;
            size_t n_rand = 0, n_stride = 0;
            for (size_t wi = 0; wi < KW; wi++) {
                size_t off = (sl - W) * wi / (KW - 1);
                const uint8_t *wp = s + off;
                double ew = ent(wp, W);
                size_t zw = 0, a4w = 0;
                for (size_t j = 1; j < W; j++) if (wp[j] == wp[j - 1]) zw++;
                for (size_t j = 4; j < W; j++) if (wp[j] == wp[j - 4]) a4w++;
                double fz = (double)zw / (double)(W - 1);
                double fa4 = (double)a4w / (double)(W - 4);
                if (ew > 7.85 && fz < 0.02 && fa4 < 0.02) n_rand++;
                else if (fa4 > 0.40 && fz < 0.15) n_stride++;
            }
            if ((n_rand > 0 && n_rand < KW) || (n_stride > 0 && n_stride < KW))
                block_mixed = 1;
        }
        uint8_t *pre_ref = NULL;
        size_t pre_ref_len = 0;
        int pre_ref_ran = 0;
        if (!no_lz && !hex_mode && !ra && allow_ref && !block_mixed) {
            pre_ref_ran = 1;
            size_t r = ref_try(s, sl, d, *dl, sl, mo);
            if (r && r * 10 <= sl * 9) {
                *dl = r;
                free(hexbuf);
                return 0;
            }
            if (r) {
                pre_ref = malloc(r);
                if (pre_ref) { memcpy(pre_ref, d, r); pre_ref_len = r; }
            }
        }
        size_t ext = hex_mode ? 1 : 0;      /* real-stride byte for hex wrapper */
        size_t need = CPENC_HEADER_SIZE + ext + 4 + n_seg * 4;
        if (*dl < need) { free(pre_ref); free(hexbuf); return -1; }
        hdr_head((uint8_t*)d, hex_mode ? CPENC_STRIDE_HEX : CPENC_STRIDE_SEG, (uint32_t)sl);
        uint8_t *op = d + CPENC_HEADER_SIZE;
        if (hex_mode) *op++ = CPENC_STRIDE_SEG;
        *op++ = (uint8_t)(n_seg & 0xFF); *op++ = (uint8_t)((n_seg >> 8) & 0xFF);
        *op++ = (uint8_t)((n_seg >> 16) & 0xFF); *op++ = (uint8_t)((n_seg >> 24) & 0xFF);
        uint8_t *lenp = op;
        op += n_seg * 4;
        if (nthr > 1) {
            /* parallel: each segment compresses into its own buffer,
             * then a sequential pass assembles the stream */
            uint8_t **bufs = malloc(n_seg * sizeof(uint8_t*));
            SegEncJob *jobs = calloc(n_seg, sizeof(SegEncJob));
            if (!bufs || !jobs) { free(bufs); free(jobs); free(pre_ref); free(hexbuf); return -1; }
            for (size_t k = 0; k < n_seg; k++) {
                bufs[k] = malloc(cpenc_max_compressed_size(seg_sz) + 64);
                if (!bufs[k]) { for (size_t j = 0; j < k; j++) free(bufs[j]); free(bufs); free(jobs); free(pre_ref); free(hexbuf); return -1; }
                jobs[k].src = s + k * seg_sz;
                jobs[k].len = sl - k * seg_sz;
                if (jobs[k].len > seg_sz) jobs[k].len = seg_sz;
                jobs[k].out = bufs[k];
                jobs[k].cap = cpenc_max_compressed_size(seg_sz) + 64;
                jobs[k].mo = mo;
            }
            pthread_t th[16];
            SegPool pool;
            pool.src = s; pool.sl = sl; pool.n_seg = n_seg; pool.seg_sz = seg_sz;
            pool.jobs = jobs; pool.next = 0; pool.mo = mo;
            pool.no_bwt = (ra || block_mixed) ? 1 : no_bwt;
            pool.no_lz  = (ra || block_mixed) ? 0 : 1;
            pthread_mutex_init(&pool.mtx, NULL);
            int made = 0;
            for (int i = 0; i < nthr; i++)
                if (pthread_create(&th[i], NULL, seg_pool_worker, &pool) == 0) made++;
            if (!made) {   /* could not start any worker: do it inline */
                pool.next = 0;
                seg_pool_worker(&pool);
            }
            for (int i = 0; i < made; i++) pthread_join(th[i], NULL);
            pthread_mutex_destroy(&pool.mtx);
            for (size_t k = 0; k < n_seg; k++) {
                if (jobs[k].rc != 0 || jobs[k].outlen > (size_t)(*dl - (op - d))) {
                    for (size_t j = 0; j < n_seg; j++) free(bufs[j]);
                    free(bufs); free(jobs); free(pre_ref); free(hexbuf); return -1;
                }
                lenp[k * 4 + 0] = (uint8_t)(jobs[k].outlen & 0xFF);
                lenp[k * 4 + 1] = (uint8_t)((jobs[k].outlen >> 8) & 0xFF);
                lenp[k * 4 + 2] = (uint8_t)((jobs[k].outlen >> 16) & 0xFF);
                lenp[k * 4 + 3] = (uint8_t)((jobs[k].outlen >> 24) & 0xFF);
                memcpy(op, bufs[k], jobs[k].outlen);
                op += jobs[k].outlen;
            }
            for (size_t j = 0; j < n_seg; j++) free(bufs[j]);
            free(bufs); free(jobs);
        } else {
            int seg_no_bwt = (ra || block_mixed) ? 1 : no_bwt;
            int seg_no_lz  = (ra || block_mixed) ? 0 : 1;
            for (size_t k = 0; k < n_seg; k++) {
                size_t seg_off = k * seg_sz;
                size_t seg_len = sl - seg_off;
                if (seg_len > seg_sz) seg_len = seg_sz;
                size_t clen = (size_t)(*dl - (op - d));
                if (cpenc_compress_impl(s + seg_off, seg_len, op, &clen, mo, seg_no_bwt, seg_no_lz) != 0) {
                    free(pre_ref); free(hexbuf); return -1;
                }
                lenp[k * 4 + 0] = (uint8_t)(clen & 0xFF);
                lenp[k * 4 + 1] = (uint8_t)((clen >> 8) & 0xFF);
                lenp[k * 4 + 2] = (uint8_t)((clen >> 16) & 0xFF);
                lenp[k * 4 + 3] = (uint8_t)((clen >> 24) & 0xFF);
                op += clen;
            }
        }
        hdr_comp((uint8_t*)d, (uint32_t)(op - d - CPENC_HEADER_SIZE));
        *dl = (size_t)(op - d);
        /* Match layer runs on the WHOLE block here, not per segment: a
         * segment has no predecessor, so its first record is literals —
         * for 1KB records that cold start (~1KB) is as large as the rest
         * of the segment's compressed output, halving the ratio (57x -> 31x
         * measured).  Matching across segment boundaries removes it. */
        /* A whole-block match candidate would replace the split with one
         * stream.  For a caller that serves partial reads that is a bad
         * trade however small it is: measured on a 32 MB ELF, the blocks
         * that take it here cost a whole-block decode (56 ms) per 4 KiB
         * read, while the segmented layout answers the same read in 8 ms.
         * With CPENC_F_RANDOM_ACCESS the split wins by default.
         *
         * Not unconditionally, though.  A block whose data repeats across
         * segment boundaries collapses only for a whole-block matcher: a
         * 32 MB test image of one repeated 1 MB pattern measures 31184x
         * whole-block against 1.00x segmented, and paying that to keep
         * random access would turn a 32 MB disk into 32 MB of stored data
         * per copy.  So the candidate is still accepted when it is this
         * many times smaller: beyond that the block is data that has no
         * per-segment structure to preserve, and its reads stay whole-block
         * (which such a block decodes quickly: the payload is a repeat
         * reference, not megabytes of literals). */
        if (!no_lz && !hex_mode && !block_mixed) {
            if (!ra) {
                if (pre_ref_ran) {
                    if (pre_ref && pre_ref_len < *dl) {
                        memcpy(d, pre_ref, pre_ref_len);
                        *dl = pre_ref_len;
                    }
                    free(pre_ref);
                } else {
                    size_t r = ref_try(s, sl, d, *dl, (size_t)(op - d), mo);
                    if (r) *dl = r;
                }
            } else {
                /* ref_try writes the whole block into its destination on a
                 * win, so a candidate that is going to be declined must not
                 * be built in place: doing that left d holding a REF header
                 * with the segmented length still in *dl.  Build it in
                 * scratch and copy only when it is accepted. */
                /* The threshold is testable: CPENC_RA_TRADEOFF=1 forces the
                 * split always, a huge value never.  Read once per block —
                 * not per byte. */
                unsigned tradeoff = CPENC_RA_MAX_TRADEOFF;
                {
                    const char *e = getenv("CPENC_RA_TRADEOFF");
                    if (e) { long v = atol(e); if (v >= 1) tradeoff = (unsigned)v; }
                }
                uint8_t *tmp = malloc(*dl);
                if (tmp) {
                    size_t r = ref_try(s, sl, tmp, *dl, (size_t)(op - d), mo);
                    if (r && r * tradeoff <= *dl) {
                        memcpy(d, tmp, r);
                        *dl = r;
                    }
                    free(tmp);
                }
            }
        }
        free(hexbuf);
        return 0;
    }

    /* (v6 BWT candidate moved to the end of this function: it is only
     * worth taking when it actually beats the main path — see the note
     * there.  It must run on the ORIGINAL bytes, so keep them: the lag
     * pass below rebinds `s` to the differenced buffer, and the BWT
     * decode path has no un-diff step.) */
    const uint8_t *s_bwt = s;

    /* Per-segment / block distribution fast-route: when vfeat shows strong
     * 4-byte repeat structure without pure stride-4 numeric dominance (text,
     * code, ELF, logs), run REF directly first and skip redundant lag-delta +
     * stride-transpose + Huffman trial work on a clear win. */
    int pre_seg_ref_tried = 0;
    if (no_bwt && !no_lz && !hex_mode && allow_ref && vf_valid && sl >= 4096 &&
        vf.w >= 0.05 && !(vf.a4 > vf.z + 0.35 && vf.w < 0.25)) {
        pre_seg_ref_tried = 1;
        size_t r = ref_try_ex(s_bwt, sl, d, *dl, sl, mo, vf.w >= 0.15);
        if (r && r * 10 <= sl * 9) {
            *dl = r;
            free(hexbuf);
            return 0;
        }
    }

    /* Per-segment / block vfeat direct numeric stride-4 path:
     * When vfeat confirms strong 4-byte periodic structure and no match/BWT
     * candidate is needed, skip lag scan, ds(), 4-order histogram, and bitplane.
     * A high a4 alone also matches incrementing numeric tables whose lag-4
     * delta collapses far below the raw byte entropy (structured u32:
     * e0~7.5, d4~1.5).  On those blocks a cheap lag-4 delta before the
     * transpose keeps the fast path and restores the ratio (519x vs 15x);
     * when the delta buys little the block goes out byte-for-byte as before. */
    if (!hex_mode && vf_valid && !allow_ref && (no_bwt || !allow_bwt) &&
        sl >= 4096 && vf.a4 > vf.z + 0.35 && (sl % 4) == 0) {
        const size_t gs = sl / 4;
        int use_lag4 = (vf.e0 - vf.d4) >= 1.5;
        uint8_t *trans = malloc(sl);
        uint8_t *lagbuf = NULL;
        if (trans && use_lag4) {
            lagbuf = malloc(sl);
            if (lagbuf) {
                for (size_t i = 0; i < 4 && i < sl; i++) lagbuf[i] = s[i];
                for (size_t i = 4; i < sl; i++) lagbuf[i] = (uint8_t)(s[i] - s[i - 4]);
            } else {
                use_lag4 = 0;
            }
        }
        if (trans) {
            tr(use_lag4 ? lagbuf : s, trans, sl, 4);
            uint8_t *out = d + CPENC_HEADER_SIZE + 1 + 4;
            uint8_t *edd = d + *dl;
            if (out <= edd) {
                d[CPENC_HEADER_SIZE] = use_lag4 ? 4 : CPENC_LAG_NONE;
                uint8_t *ordp = d + CPENC_HEADER_SIZE + 1;
                int ok_fast = 1;
                for (int g = 0; g < 4 && ok_fast; g++) {
                    uint8_t *gp = trans + (size_t)g * gs;
                    /* 1-pass check order-0 vs order-1 on 4KB sample */
                    size_t smp = gs < 4096 ? gs : 4096;
                    uint32_t h0[256] = {0}, h1[256] = {0};
                    uint8_t prev = 0;
                    for (size_t i2 = 0; i2 < smp; i2++) {
                        uint8_t a0 = gp[i2];
                        uint8_t a1 = (uint8_t)(a0 - (i2 ? prev : 0));
                        h0[a0]++; h1[a1]++; prev = a0;
                    }
                    int bo = (fq_ent(h1, smp) < fq_ent(h0, smp) - 0.3) ? 1 : 0;
                    ordp[g] = (uint8_t)bo;
                    if (bo) de(gp, gs, 1);
                    uint32_t fq[256];
                    freq256(gp, gs, fq);
                    int nz = 0;
                    for (int i2 = 0; i2 < 256; i2++) if (fq[i2]) nz++;
                    uint8_t tag = 3;
                    size_t sz_best = 4 + gs;
                    if (nz <= 1) { tag = 0; }
                    else {
                        uint32_t *f_runs = NULL; uint8_t *f_vls = NULL, *f_r8 = NULL;
                        size_t f_nv = 0, f_nr8 = 0, f_sz_rle = 0;
                        int f_st_r = 0, f_st_v = 0;
                        if (fq[0] > (uint32_t)(gs * 3 / 4) && gs >= 64) {
                            if (rle_build(gp, gs, &f_runs, &f_vls, &f_nv, &f_r8, &f_nr8, &f_sz_rle, &f_st_r, &f_st_v) == 0 && f_sz_rle < sz_best) {
                                tag = 4; sz_best = f_sz_rle;
                            } else {
                                free(f_r8); free(f_runs); free(f_vls); f_r8 = NULL; f_runs = NULL; f_vls = NULL;
                                size_t sz_h = huff_size_exact(gp, gs, fq);
                                if (sz_h < sz_best) { tag = 2; sz_best = sz_h; }
                            }
                        } else {
                            size_t sz_h = huff_size_exact(gp, gs, fq);
                            if (sz_h < sz_best) { tag = 2; sz_best = sz_h; }
                            if (fq[0] > (uint32_t)gs / 2 && gs >= 64) {
                                if (rle_build(gp, gs, &f_runs, &f_vls, &f_nv, &f_r8, &f_nr8, &f_sz_rle, &f_st_r, &f_st_v) == 0) {
                                    if (f_sz_rle < sz_best) { tag = 4; sz_best = f_sz_rle; }
                                    else { free(f_r8); free(f_runs); free(f_vls); f_r8 = NULL; f_runs = NULL; f_vls = NULL; }
                                }
                            }
                        }
                        if (tag == 4) {
                            if (out >= edd) { free(f_r8); free(f_runs); free(f_vls); ok_fast = 0; break; }
                            *out++ = 4;
                            /* Emit runs + vals sub-blocks inline */
                            const uint8_t *sb_arr[2] = { f_r8, f_vls };
                            size_t sb_len[2] = { f_nr8, f_nv };
                            int sb_st[2] = { f_st_r, f_st_v };
                            for (int p2 = 0; p2 < 2 && ok_fast; p2++) {
                                const uint8_t *sb = sb_arr[p2]; size_t sn = sb_len[p2]; int st2 = sb_st[p2];
                                uint32_t sq[256] = {0}; for (size_t k = 0; k < sn; k++) sq[sb[k]]++;
                                int snz = 0; for (int i2 = 0; i2 < 256; i2++) if (sq[i2]) snz++;
                                if (out >= edd) { ok_fast = 0; break; }
                                *out++ = (uint8_t)st2;
                                if (st2 == 0) {
                                    uint8_t val = 0; for (int i2 = 0; i2 < 256; i2++) if (sq[i2]) { val = (uint8_t)i2; break; }
                                    if (out + 6 > edd) { ok_fast = 0; break; }
                                    *out++ = sn & 0xFF; *out++ = (sn >> 8) & 0xFF; *out++ = (sn >> 16) & 0xFF; *out++ = sn >> 24;
                                    *out++ = val; *out++ = (uint8_t)(snz - 1);
                                } else if (st2 == 4) {
                                    if (sub5_encode(&out, edd, sb, sn, sq) != 0) { ok_fast = 0; break; }
                                } else if (st2 == 1) {
                                    int rb = 1; while ((1 << rb) < snz && rb < HUFF_MAX) rb++;
                                    uint8_t lut[256], rev[256] = {0}; int li = 0;
                                    for (int i2 = 0; i2 < 256 && li < snz; i2++) if (sq[i2]) { lut[li] = (uint8_t)i2; rev[i2] = (uint8_t)li; li++; }
                                    size_t need = 6 + (size_t)snz + sn * (size_t)rb / 8 + 1;
                                    if ((size_t)(edd - out) < need) { ok_fast = 0; break; }
                                    *out++ = sn & 0xFF; *out++ = (sn >> 8) & 0xFF; *out++ = (sn >> 16) & 0xFF; *out++ = sn >> 24;
                                    *out++ = (uint8_t)(snz - 1);
                                    for (int i2 = 0; i2 < snz; i2++) *out++ = lut[i2];
                                    uint64_t eb = 0; int ec = 0;
                                    for (size_t k = 0; k < sn; k++) { eb |= (uint64_t)rev[sb[k]] << ec; ec += rb; while (ec >= 8) { *out++ = (uint8_t)(eb & 0xFF); eb >>= 8; ec -= 8; } }
                                    if (ec > 0) *out++ = (uint8_t)(eb & 0xFF);
                                } else if (st2 == 2) {
                                    uint8_t lens[256]; uint16_t code[256]; uint8_t bits[256];
                                    hlens(sq, lens); hcodes(lens, code, bits);
                                    uint32_t used = h_enc(sb, sn, lens, code, bits, out, (size_t)(edd - out));
                                    if (used == 0 || (size_t)(edd - out) < used) { ok_fast = 0; break; }
                                    out += used;
                                } else {
                                    if ((size_t)(edd - out) < 4 + sn) { ok_fast = 0; break; }
                                    *out++ = sn & 0xFF; *out++ = (sn >> 8) & 0xFF; *out++ = (sn >> 16) & 0xFF; *out++ = sn >> 24;
                                    memcpy(out, sb, sn); out += sn;
                                }
                            }
                            free(f_r8); free(f_runs); free(f_vls);
                            continue;
                        }
                        /* tag 5: single-value dominance — same layout as the
                         * main path.  A lag-4 delta leaves each group almost
                         * constant plus a few mismatches (carry positions),
                         * where binary Huffman wastes a full bit per symbol. */
                        uint32_t dom = 0, domv = 0;
                        for (int i2 = 0; i2 < 256; i2++)
                            if (fq[i2] > dom) { dom = fq[i2]; domv = (uint32_t)i2; }
                        if (dom > (uint32_t)gs - gs / 10 && dom < (uint32_t)gs &&
                            gs >= 1024) {
                            size_t sz_c = 6;
                            uint32_t prev = 0; int first = 1;
                            for (size_t i2 = 0; i2 < gs; i2++)
                                if (gp[i2] != (uint8_t)domv) {
                                    uint32_t pos = (uint32_t)i2;
                                    uint32_t enc = first ? pos : (pos - prev - 1);
                                    first = 0; prev = pos;
                                    sz_c += (size_t)leb_len(enc) + 1;
                                }
                            if (sz_c < sz_best) { tag = 5; sz_best = sz_c; }
                        }
                    }
                    if (out >= edd) { ok_fast = 0; break; }
                    *out++ = tag;
                    if (tag == 0) {
                        uint8_t val = 0;
                        for (int i2 = 0; i2 < 256; i2++) if (fq[i2]) { val = (uint8_t)i2; break; }
                        if (out + 6 > edd) { ok_fast = 0; break; }
                        *out++ = gs & 0xFF; *out++ = (gs >> 8) & 0xFF;
                        *out++ = (gs >> 16) & 0xFF; *out++ = gs >> 24;
                        *out++ = val; *out++ = 0;
                    } else if (tag == 2) {
                        uint32_t used;
                        if (huff_segmented(gs)) used = h_enc_seg(gp, gs, out, (size_t)(edd - out));
                        else {
                            uint8_t lens[256]; uint16_t code[256]; uint8_t bits[256];
                            hlens(fq, lens); hcodes(lens, code, bits);
                            used = h_enc(gp, gs, lens, code, bits, out, (size_t)(edd - out));
                        }
                        if (used == 0 || (size_t)(edd - out) < used) { ok_fast = 0; break; }
                        out += used;
                    } else if (tag == 5) {
                        /* const + exceptions: [val u16][nex u32][gap LEB][val] */
                        uint32_t domv2 = 0, dom2 = 0;
                        for (int i2 = 0; i2 < 256; i2++)
                            if (fq[i2] > dom2) { dom2 = fq[i2]; domv2 = (uint32_t)i2; }
                        uint32_t nex = (uint32_t)gs - dom2;
                        if (out + 6 > edd) { ok_fast = 0; break; }
                        *out++ = (uint8_t)(domv2 & 0xFF);
                        *out++ = (uint8_t)(domv2 >> 8);
                        *out++ = nex & 0xFF; *out++ = (nex >> 8) & 0xFF;
                        *out++ = (nex >> 16) & 0xFF; *out++ = nex >> 24;
                        uint32_t prev = 0; int first = 1;
                        for (size_t i2 = 0; i2 < gs; i2++) {
                            if (gp[i2] == (uint8_t)domv2) continue;
                            uint32_t pos = (uint32_t)i2;
                            uint32_t enc = first ? pos : (pos - prev - 1);
                            first = 0; prev = pos;
                            uint8_t lb[4]; int ln = 0;
                            do { lb[ln++] = (uint8_t)(enc & 0x7F); enc >>= 7;
                                 if (enc) lb[ln - 1] |= 0x80; } while (enc);
                            if ((size_t)(edd - out) < (size_t)ln + 1) { ok_fast = 0; break; }
                            for (int b2 = 0; b2 < ln; b2++) *out++ = lb[b2];
                            *out++ = gp[i2];
                        }
                        if (!ok_fast) break;
                    } else {
                        if ((size_t)(edd - out) < 4 + gs) { ok_fast = 0; break; }
                        *out++ = gs & 0xFF; *out++ = (gs >> 8) & 0xFF;
                        *out++ = (gs >> 16) & 0xFF; *out++ = gs >> 24;
                        memcpy(out, gp, gs); out += gs;
                    }
                }
                if (ok_fast) {
                    hdr_put((uint8_t*)d, 4, (uint32_t)sl, (uint32_t)(out - (d + CPENC_HEADER_SIZE)));
                    *dl = (size_t)(out - d);
                    free(lagbuf);
                    free(trans);
                    free(hexbuf);
                    return 0;
                }
            }
            free(lagbuf);
            free(trans);
        } else {
            free(lagbuf);
        }
    }

    /* v3: lag-delta preprocessing — catches fixed-frame periodicity
     * (log rows, protocol frames, config tables).  Coarse scan (every 16)
     * then fine scan around the best; high-entropy segments skip entirely
     * (no frame periodicity to find).  Diff + entropy merged into one pass. */
    int lag_idx = CPENC_LAG_NONE;
    uint8_t *lagbuf = NULL;
    if (!no_lag && sl >= 4096) {
        size_t k = sl < 8192 ? sl : 8192;
        double best_e = ent(s, k);
        int best_p = 0;
        /* zero-dense streams (BWT+MTF output, sparse data): a lag diff only
         * pollutes — 0 - nonzero wraps to 255 spikes (measured).  Skip the
         * scan entirely; the 0-run machinery handles these. */
        if (best_e > 1.0 && best_e < 6.0) {
            uint32_t zc = 0;
            for (size_t i = 0; i < k; i++) if (!s[i]) zc++;
            if (zc * 2 <= k) {
            /* near-uniform (>6.0) or near-constant (<1.0) segments have no
             * frame periodicity worth scanning for */
            /* coarse: 16 candidates instead of 240, small sample (frame
             * periods 16..255 are visible in 2048 bytes) */
            size_t kc = k < 2048 ? k : 2048;
            for (int p = CPENC_LAG_MIN; p <= CPENC_LAG_MAX && p < (int)kc; p += 16) {
                uint32_t c[256] = {0};
                for (size_t i = 0; i < kc; i++) {
                    uint8_t v = (uint8_t)(s[i] - (i >= (size_t)p ? s[i - (size_t)p] : 0));
                    c[v]++;
                }
                double h = fq_ent(c, kc);
                if (h < best_e - 0.05) { best_e = h; best_p = p; }
            }
            if (best_p) {
                lag_idx = best_p;               /* coarse candidate as floor:
                                                 * fine scan re-tests it at the
                                                 * same entropy, which can't
                                                 * beat the -0.05 margin */
                size_t kf = k < 4096 ? k : 4096;
                int lo = best_p - 8; if (lo < CPENC_LAG_MIN) lo = CPENC_LAG_MIN;
                int hi = best_p + 8; if (hi > CPENC_LAG_MAX) hi = CPENC_LAG_MAX;
                for (int p = lo; p <= hi && p < (int)kf; p++) {
                    uint32_t c[256] = {0};
                    for (size_t i = 0; i < kf; i++) {
                        uint8_t v = (uint8_t)(s[i] - (i >= (size_t)p ? s[i - (size_t)p] : 0));
                        c[v]++;
                    }
                    double h = fq_ent(c, kf);
                    if (h < best_e - 0.05) { best_e = h; lag_idx = p; }
                }
            }
            }
        }
    }
    if (lag_idx) {
        lagbuf = malloc(sl);
        if (!lagbuf) return -2;
        for (size_t i = 0; i < sl; i++)
            lagbuf[i] = (uint8_t)(s[i] - (i >= (size_t)lag_idx ? s[i - (size_t)lag_idx] : 0));
        s = lagbuf;
    }

    /* near-random segments: entropy > 7.5 means no delta/transform can
     * help — store raw.  lag_idx is 0 here (pre-filter skips the scan),
     * so the RAW decode path's lag restore is a no-op. */
    if (sl >= 1024) {
        double seg_e = ent(s, sl);
        /* 7.9, not 7.5: real Q4_K_M weights sit at 7.78 and still have
         * 2.7% of entropy coding in them.  Truly random data is 7.9998, so
         * this still short-circuits the genuinely incompressible case. */
        if (seg_e > 7.9) {
            size_t ext = hex_mode ? 2 : 1;
            if (*dl < CPENC_HEADER_SIZE + ext + sl) { free(lagbuf); free(hexbuf); return -1; }
            /* Near-random *bytes* can still be a repeated record with a few
             * fields changed (byte entropy ~8.0, structure highly
             * redundant) — let the match layer bid before falling to RAW. */
            if(!no_lz && !hex_mode && allow_ref){
                size_t r = ref_try(s_bwt, sl, d, *dl, CPENC_HEADER_SIZE+ext+sl, mo);
                if(r){ *dl=r; free(lagbuf);free(hexbuf); return 0; }
            }
            hdr_put((uint8_t*)d, hex_mode ? CPENC_STRIDE_HEX : CPENC_STRIDE_RAW,
                    (uint32_t)sl,(uint32_t)(ext+sl));
            if(hex_mode) d[CPENC_HEADER_SIZE]=CPENC_STRIDE_RAW;
            d[CPENC_HEADER_SIZE+ext-1]=(uint8_t)lag_idx;
            memcpy(d+CPENC_HEADER_SIZE+ext,s,sl);*dl=CPENC_HEADER_SIZE+ext+sl;
            free(lagbuf);free(hexbuf);return 0;
        }
    }

    int stride=ds(s,sl);
    if(stride<1||stride>8) stride=1;

    /* Stride>1 override: only force stride=1 when raw entropy 3.0-6.0.
     * Above 6.0, the high-byte group in a multi-byte format (int16/float16/
     * float32) often shows strong pattern that stride>1 can exploit. */
    if(stride>1&&sl>=1024){
        int strong_stride = vf_valid && !allow_ref && sl >= (256u << 10) &&
            ((stride == 2 && vf.a2 > vf.z + 0.45) ||
             (stride == 4 && vf.a4 > vf.z + 0.45) ||
             (stride == 8 && vf.a8 > vf.z + 0.45));
        if (!strong_stride) {
            double e=ent(s,sl);
            if(e>=3.0&&e<6.0)stride=1;
        }
    }

    if(stride>1&&sl>=256){
        size_t k2 = sl < 1024 ? sl : 1024;
        size_t gs_test = k2/(size_t)stride;
        if(gs_test >= 64){
            uint8_t *tt=malloc(k2),*tb=malloc(gs_test);
            int nraw=0;
            if(tt&&tb){
                tr(s,tt,k2,stride);
                for(int g=0;g<stride;g++){uint8_t *gp=tt+(size_t)g*gs_test;
                    memcpy(tb,gp,gs_test);double e0=ent(tb,gs_test);
                    de(tb,gs_test,1);double e1=ent(tb,gs_test);
                    if(e0>6.5&&e1>6.5)nraw++;}
                if(nraw==stride)stride=1;
            }
            free(tt);free(tb);
        }
    }

    size_t gs=sl/(size_t)stride;
    uint8_t *trans = malloc(sl); if(!trans){free(lagbuf);free(hexbuf);return -2;}
    uint8_t *trial = malloc(4096); if(!trial){free(trans);free(lagbuf);return-2;}

    if(stride==1){memcpy(trans,s,sl);}
    else{tr(s,trans,sl,stride);}

    uint8_t orders[8];
    int nraw=0;

    for(int g=0;g<stride;g++){
        uint8_t *gp = trans + (size_t)g*gs;
        int best_o=0;
        /* One pass builds all four histograms.  Trying each order by
         * copying the sample, differencing it and running an entropy pass
         * costs ~11 traversals of the sample; this loop was 71% of
         * compression time on structured tables.  The chained difference
         * here is the same operator `de` applies in place. */
        size_t sample = gs<4096?gs:4096;
        uint32_t hq[4][256];
        memset(hq, 0, sizeof(hq));
        {
            uint8_t a0p=0, a1p=0, a2p=0;
            for (size_t i2 = 0; i2 < sample; i2++) {
                uint8_t a0 = gp[i2];
                uint8_t a1 = (uint8_t)(a0 - (i2 ? a0p : 0));
                hq[0][a0]++; hq[1][a1]++;
                uint8_t a2 = (uint8_t)(a1 - (i2 ? a1p : 0));
                uint8_t a3 = (uint8_t)(a2 - (i2 ? a2p : 0));
                if (mo>=2) hq[2][a2]++;
                if (mo>=3) hq[3][a3]++;
                a0p=a0; a1p=a1; a2p=a2;
            }
        }
        double sample_e = fq_ent(hq[0], sample);
        double e1 = fq_ent(hq[1], sample);
        if(e1<sample_e-0.3){
            best_o=1; double best_e=e1;
            if(mo>=2 && best_e>1.0){double e2=fq_ent(hq[2],sample);if(e2<best_e-0.01){best_o=2;best_e=e2;}}
            if(mo>=3 && best_e>1.0){double e3=fq_ent(hq[3],sample);if(e3<best_e-0.01){best_o=3;}}
        }else if(sample_e>7.5){best_o=0;nraw++;}   /* 7.5, not 6.5: a 6.6-bit
            * group still has ~17% of entropy coding in it (real FP8 weight
            * blocks sit at 6.67 and were being stored RAW) */
        de(gp,gs,best_o);
        orders[g]=(uint8_t)best_o;
    }

    /* Global RAW only for stride>1 where all groups independently
     * failed delta — a single-group stride=1 with high entropy may
     * still benefit from Huffman/LUT. Let per-group tag selection decide. */
    if(nraw==stride && stride>1 && sl>=256){
        size_t ext = hex_mode ? 2 : 1;
        if(*dl<CPENC_HEADER_SIZE+ext+sl){free(trial);free(trans);free(lagbuf);free(hexbuf);return-1;}
        /* The match layer gets first refusal: RAW is what delta/BWT produce
         * on data that is really a repeated record with a few fields
         * changed, and returning here would hide the match layer's win. */
        if(!no_lz && !hex_mode){
            size_t r = ref_try(s_bwt, sl, d, *dl, CPENC_HEADER_SIZE+ext+sl, mo);
            if(r){ *dl=r; free(trial);free(trans);free(lagbuf);free(hexbuf); return 0; }
        }
        hdr_put((uint8_t*)d, hex_mode ? CPENC_STRIDE_HEX : CPENC_STRIDE_RAW,
                (uint32_t)sl,(uint32_t)(ext+sl));
        /* The payload below is `s` copied verbatim — no stride transpose, no
         * delta — so the inner stride is RAW, whatever stride ds() picked
         * before the groups failed.  Writing the picked stride here told the
         * decoder to parse folded hex as [lag][orders][8 groups]: every block
         * that reached this branch (hex text whose folded bytes are ~random
         * but whose header and separator table pull the whole-block entropy
         * under 7.9) came back as a decode failure.  The near-random branch
         * above has always written CPENC_STRIDE_RAW; this one did not, from
         * the v4 hex layer until now. */
        if(hex_mode) d[CPENC_HEADER_SIZE]=CPENC_STRIDE_RAW;
        d[CPENC_HEADER_SIZE+ext-1]=(uint8_t)lag_idx;
        memcpy(d+CPENC_HEADER_SIZE+ext,s,sl);*dl=CPENC_HEADER_SIZE+ext+sl;
        free(trial);free(trans);free(lagbuf);free(hexbuf);return 0;
    }

    uint8_t *out=d+CPENC_HEADER_SIZE,*edd=d+*dl;
    if(out>=edd){free(trial);free(trans);free(lagbuf);free(hexbuf);return-1;}
    if(hex_mode){ if(out>=edd){free(trial);free(trans);free(lagbuf);free(hexbuf);return-1;} *out++=(uint8_t)stride; }   /* real stride for the inner block */
    *out++=(uint8_t)lag_idx;
    for(int g=0;g<stride;g++){if(out>=edd){free(trial);free(trans);free(lagbuf);free(hexbuf);return-1;}*out++=orders[g];}

    for(int g=0;g<stride;g++){
        uint8_t *gp = trans + (size_t)g*gs;
        uint32_t fq[256];
        freq256(gp, gs, fq);
        int nz=0;for(int i=0;i<256;i++)if(fq[i])nz++;

        size_t sz_raw=4+gs; uint8_t tag;
        uint8_t mk_bp[8] = {0};   /* tag 6 plane plan, reused by the emit */
        size_t bcnt_bp[8] = {0};  /* tag 6 per-plane set-bit counts */
        /* Every candidate's bid is its exact emitted byte count, so the
         * tag competition is a true minimum.  Entropy estimates with a
         * safety margin used to forfeit gains under 3% (at 8MB that margin
         * is ~245KB); on real Q4_K_M weights that gave 0.9997x where gzip
         * reached 1.0223x. */
        size_t sz_h = huff_size_exact(gp, gs, fq);

        if(nz<=1){tag=0;}
        else{
            int bits=1;while((1<<bits)<nz&&bits<HUFF_MAX)bits++;
            size_t sz_l=6+(size_t)nz+((size_t)gs*(size_t)bits+7)/8;
            size_t sz_best=sz_raw; tag=3;
            if(sz_l<sz_best){tag=1;sz_best=sz_l;}
            if(sz_h<sz_best){tag=2;sz_best=sz_h;}
            /* tag 6: bit planes.  Packed planes alone can never beat a byte
             * Huffman code (H(byte) <= sum of plane entropies), so the tag
             * only pays where a plane is constant or near-constant.  Plan
             * only when a cheap lower bound can still beat the best bid:
             * per plane, the minority needs at least ceil(mn/8) packed
             * bytes at 2 bytes each, or pn if that is less.  Without this
             * the pack ran on every text group (ASCII has a constant top
             * plane) and halved throughput. */
            {
                size_t pn_bp = (gs + 7) / 8;
                size_t lb = 8;
                for (int b = 0; b < 8; b++) {
                    size_t o = 0;
                    for (int i2 = 0; i2 < 256; i2++)
                        if (fq[i2] && ((i2 >> b) & 1)) o += fq[i2];
                    bcnt_bp[b] = o;
                    if (o == 0 || o == gs) { lb += 1; continue; }
                    size_t mn = o < gs - o ? o : gs - o;
                    size_t sp_lb = 4 + 2 * ((mn + 7) / 8);
                    lb += sp_lb < pn_bp ? sp_lb : pn_bp;
                }
                if (lb < sz_best) {
                    size_t sz_bp = (no_bwt && no_lz) ? ((size_t)-1) : bitplane_plan(gp, gs, bcnt_bp, mk_bp);
                    if (sz_bp != (size_t)-1 && sz_bp < sz_best) {
                        tag = 6; sz_best = sz_bp;
                    }
                }
            }
            /* tag 5: single-value dominance — one symbol covers >99% of the
             * group.  Encode the constant plus a short exception list
             * (positions LEB128 + values), vs Huffman's wasteful 1-bit-per-
             * symbol all-zero bitstream.  Complements RLE (zeros) with
             * non-zero constants (e.g. transposed struct groups). */
            {
                uint32_t dom = 0, domv = 0;
                for (int i2 = 0; i2 < 256; i2++)
                    if (fq[i2] > dom) { dom = fq[i2]; domv = (uint32_t)i2; }
                if (dom > (uint32_t)gs - gs/10 && dom < (uint32_t)gs && gs >= 1024) {
                    /* Exact: [val u16][nex u32] + per exception (gap LEB)(val).
                     * The old 3-byte-per-exception guess both overbid short
                     * gaps and ignored long ones. */
                    size_t sz_c = 6;
                    uint32_t prev = 0; int first = 1;
                    for (size_t i2 = 0; i2 < gs; i2++)
                        if (gp[i2] != (uint8_t)domv) {
                            uint32_t pos = (uint32_t)i2;
                            uint32_t enc = first ? pos : (pos - prev - 1);
                            first = 0; prev = pos;
                            sz_c += (size_t)leb_len(enc) + 1;
                        }
                    if (sz_c < sz_best) { tag = 5; sz_best = sz_c; }
                }
            }
            /* RLE candidate (tag 4): zero-heavy groups get run-length coded.
             * Strict alternation: zero-run then value; consecutive nonzeros
             * are separated by run=0.  Runs are 8-bit with 255 = continuation.
             * Threshold lowered to 50% so BWT+MTF streams (0 ~57-70%, long
             * runs) qualify; run count is scanned (cheap, only for zero-heavy
             * groups) because the alternating-stream bound 2nv+1 overestimates
             * clustered zeros by ~5x and would steer them to Huffman.
             * The decoder sizes its run buffer from this same threshold
             * (rle_max_run_bytes): the encoded run stream is a byte stream
             * with 255+LEB128 escapes, so it is longer than the run count.
             * Loosening gs/2 here means loosening that bound too. */
            if(fq[0] > (uint32_t)gs/2 && gs >= 64){
                uint32_t *runs; uint8_t *vls, *r8; size_t nv, nr8, sz_rle;
                int st_r, st_v;
                if (rle_build(gp, gs, &runs, &vls, &nv, &r8, &nr8, &sz_rle,
                              &st_r, &st_v) == 0) {
                    if (sz_rle < sz_best) { tag = 4; sz_best = sz_rle; }
                    free(r8); free(runs); free(vls);
                }
            }
        }

        if(out>=edd){free(trial);free(trans);free(lagbuf);free(hexbuf);return-1;} *out++=tag;
        if(tag==4){
            /* RLE: the same builder that priced the group; its subtag
             * choices are the ones the bid was computed from. */
            uint32_t *runs; uint8_t *vls, *r8; size_t nv, nr8, sz_rle;
            int st, st_v;
            if (rle_build(gp, gs, &runs, &vls, &nv, &r8, &nr8, &sz_rle,
                          &st, &st_v) != 0) {
                free(trial);free(trans);free(lagbuf);free(hexbuf);return-1;
            }
            uint32_t rq[256]={0};for(size_t k=0;k<nr8;k++)rq[r8[k]]++;
            int rnz=0;for(int i2=0;i2<256;i2++)if(rq[i2])rnz++;
            if(out>=edd){free(r8);free(runs);free(vls);free(trial);free(trans);free(lagbuf);free(hexbuf);return-1;}
            *out++=st;
            if(st==0){
                uint8_t val=0;for(int i2=0;i2<256;i2++)if(rq[i2]){val=(uint8_t)i2;break;}
                if(out+6>edd){free(r8);free(runs);free(vls);free(trial);free(trans);free(lagbuf);free(hexbuf);return-1;}
                *out++=nr8&0xFF;*out++=(nr8>>8)&0xFF;*out++=(nr8>>16)&0xFF;*out++=nr8>>24;
                *out++=val;*out++=(uint8_t)(rnz-1);
            }else if(st==4){
                if(sub5_encode(&out,edd,r8,nr8,rq)!=0){free(r8);free(runs);free(vls);free(trial);free(trans);free(lagbuf);free(hexbuf);return-1;}
            }else if(st==1){
                int rb=1;while((1<<rb)<rnz&&rb<HUFF_MAX)rb++;
                uint8_t lut[256],rev[256]={0};int li=0;
                for(int i2=0;i2<256&&li<rnz;i2++)if(rq[i2]){lut[li]=(uint8_t)i2;rev[i2]=(uint8_t)li;li++;}
                size_t need=6+(size_t)rnz+nr8*(size_t)rb/8+1;
                if((size_t)(edd-out)<need){free(r8);free(runs);free(vls);free(trial);free(trans);free(lagbuf);free(hexbuf);return-1;}
                *out++=nr8&0xFF;*out++=(nr8>>8)&0xFF;*out++=(nr8>>16)&0xFF;*out++=nr8>>24;
                *out++=(uint8_t)(rnz-1);
                for(int i2=0;i2<rnz;i2++)*out++=lut[i2];
                uint64_t enc_buf=0;int enc_bc=0;
                for(size_t k=0;k<nr8;k++){enc_buf|=(uint64_t)rev[r8[k]]<<enc_bc;enc_bc+=rb;
                    while(enc_bc>=8){*out++=(uint8_t)(enc_buf&0xFF);enc_buf>>=8;enc_bc-=8;}}
                if(enc_bc>0)*out++=(uint8_t)(enc_buf&0xFF);
            }else if(st==2){
                uint8_t lens[256];uint16_t code[256];uint8_t bits[256];
                hlens(rq,lens);hcodes(lens,code,bits);
                uint32_t used=h_enc(r8,nr8,lens,code,bits,out,(size_t)(edd-out));
                if(used==0||(size_t)(edd-out)<used){free(r8);free(runs);free(vls);free(trial);free(trans);free(lagbuf);free(hexbuf);return-1;}
                out+=used;
            }else{
                if((size_t)(edd-out)<4+nr8){free(r8);free(runs);free(vls);free(trial);free(trans);free(lagbuf);free(hexbuf);return-1;}
                *out++=nr8&0xFF;*out++=(nr8>>8)&0xFF;*out++=(nr8>>16)&0xFF;*out++=nr8>>24;
                memcpy(out,r8,nr8);out+=nr8;
            }
            /* encode vals sub-block */
            uint32_t vq[256]={0};for(size_t k=0;k<nv;k++)vq[vls[k]]++;
            int vnz=0;for(int i2=0;i2<256;i2++)if(vq[i2])vnz++;
            st=st_v;
            if(out>=edd){free(r8);free(runs);free(vls);free(trial);free(trans);free(lagbuf);free(hexbuf);return-1;}
            *out++=st;
            if(st==0){
                uint8_t val=0;for(int i2=0;i2<256;i2++)if(vq[i2]){val=(uint8_t)i2;break;}
                if(out+6>edd){free(r8);free(runs);free(vls);free(trial);free(trans);free(lagbuf);free(hexbuf);return-1;}
                *out++=nv&0xFF;*out++=(nv>>8)&0xFF;*out++=(nv>>16)&0xFF;*out++=nv>>24;
                *out++=val;*out++=(uint8_t)(vnz-1);
            }else if(st==4){
                if(sub5_encode(&out,edd,vls,nv,vq)!=0){free(r8);free(runs);free(vls);free(trial);free(trans);free(lagbuf);free(hexbuf);return-1;}
            }else if(st==1){
                int vb=1;while((1<<vb)<vnz&&vb<HUFF_MAX)vb++;
                uint8_t lut[256],rev[256]={0};int li=0;
                for(int i2=0;i2<256&&li<vnz;i2++)if(vq[i2]){lut[li]=(uint8_t)i2;rev[i2]=(uint8_t)li;li++;}
                size_t need=6+(size_t)vnz+nv*(size_t)vb/8+1;
                if((size_t)(edd-out)<need){free(r8);free(runs);free(vls);free(trial);free(trans);free(lagbuf);free(hexbuf);return-1;}
                *out++=nv&0xFF;*out++=(nv>>8)&0xFF;*out++=(nv>>16)&0xFF;*out++=nv>>24;
                *out++=(uint8_t)(vnz-1);
                for(int i2=0;i2<vnz;i2++)*out++=lut[i2];
                uint64_t enc_buf=0;int enc_bc=0;
                for(size_t k=0;k<nv;k++){enc_buf|=(uint64_t)rev[vls[k]]<<enc_bc;enc_bc+=vb;
                    while(enc_bc>=8){*out++=(uint8_t)(enc_buf&0xFF);enc_buf>>=8;enc_bc-=8;}}
                if(enc_bc>0)*out++=(uint8_t)(enc_buf&0xFF);
            }else if(st==2){
                uint8_t lens[256];uint16_t code[256];uint8_t bits[256];
                hlens(vq,lens);hcodes(lens,code,bits);
                uint32_t used=h_enc(vls,nv,lens,code,bits,out,(size_t)(edd-out));
                if(used==0||(size_t)(edd-out)<used){free(r8);free(runs);free(vls);free(trial);free(trans);free(lagbuf);free(hexbuf);return-1;}
                out+=used;
            }else{
                if((size_t)(edd-out)<4+nv){free(r8);free(runs);free(vls);free(trial);free(trans);free(lagbuf);free(hexbuf);return-1;}
                *out++=nv&0xFF;*out++=(nv>>8)&0xFF;*out++=(nv>>16)&0xFF;*out++=nv>>24;
                memcpy(out,vls,nv);out+=nv;
            }
            free(r8);free(runs);free(vls);
        }else if(tag==0){
            uint8_t val=0;for(int i=0;i<256;i++)if(fq[i]){val=(uint8_t)i;break;}
            if(out+6>edd){free(trial);free(trans);free(lagbuf);free(hexbuf);return-1;}
            *out++=gs&0xFF;*out++=(gs>>8)&0xFF;*out++=(gs>>16)&0xFF;*out++=gs>>24;
            *out++=val;*out++=(uint8_t)(nz-1);
        }else if(tag==5){
            /* const + exceptions: [val][nex 4B][pos LEB128 stream][val stream] */
            uint32_t domv2 = 0, dom2 = 0;
            for (int i2 = 0; i2 < 256; i2++) if (fq[i2] > dom2) { dom2 = fq[i2]; domv2 = (uint32_t)i2; }
            uint32_t nex = (uint32_t)gs - dom2;
            if (out+6 > edd){free(trial);free(trans);free(lagbuf);free(hexbuf);return-1;}
            *out++=(uint8_t)(domv2&0xFF);*out++=(uint8_t)(domv2>>8);
            *out++=nex&0xFF;*out++=(nex>>8)&0xFF;*out++=(nex>>16)&0xFF;*out++=nex>>24;
            /* exception positions: first absolute, then gaps (avg gap is
             * small for zero-dominated data — 1 LEB128 byte vs 3-4 for
             * absolute) */
            uint32_t prev = 0;
            int first = 1;
            for (size_t i2 = 0; i2 < gs; i2++) {
                if (gp[i2] != (uint8_t)domv2) {
                    uint32_t pos = (uint32_t)i2;
                    uint32_t enc = first ? pos : (pos - prev - 1);
                    first = 0; prev = pos;
                    uint8_t lb[4]; int ln = 0;
                    do { lb[ln++] = (uint8_t)(enc & 0x7F); enc >>= 7;
                         if (enc) lb[ln-1] |= 0x80; } while (enc);
                    for (int b2 = 0; b2 < ln; b2++) { if (out >= edd){free(trial);free(trans);free(lagbuf);free(hexbuf);return-1;} *out++ = lb[b2]; }
                    if (out >= edd){free(trial);free(trans);free(lagbuf);free(hexbuf);return-1;}
                    *out++ = gp[i2];
                }
            }
        }else if(tag==1){
            int bits=1;while((1<<bits)<nz&&bits<HUFF_MAX)bits++;
            uint8_t lut[256],rev[256]={0};int li=0;
            for(int i=0;i<256&&li<nz;i++)if(fq[i]){uint8_t v=(uint8_t)i;lut[li]=v;rev[v]=(uint8_t)li;li++;}
            size_t need=6+(size_t)nz+gs*(size_t)bits/8+1;
            if((size_t)(edd-out)<need){free(trial);free(trans);free(lagbuf);free(hexbuf);return-1;}
            *out++=gs&0xFF;*out++=(gs>>8)&0xFF;*out++=(gs>>16)&0xFF;*out++=gs>>24;
            *out++=(uint8_t)(nz-1);
            for(int i=0;i<nz;i++)*out++=lut[i];
            /* Wide scalar LUT encode — 8 bytes per batch */
            uint64_t enc_buf=0;int enc_bc=0;
            size_t enc_i;
            for(enc_i=0;enc_i+8<=gs;enc_i+=8){
                uint64_t ei0=rev[gp[enc_i]],ei1=rev[gp[enc_i+1]],ei2=rev[gp[enc_i+2]],ei3=rev[gp[enc_i+3]],
                         ei4=rev[gp[enc_i+4]],ei5=rev[gp[enc_i+5]],ei6=rev[gp[enc_i+6]],ei7=rev[gp[enc_i+7]];
                enc_buf|=ei0<<enc_bc;enc_bc+=bits;while(enc_bc>=8){*out++=(uint8_t)(enc_buf&0xFF);enc_buf>>=8;enc_bc-=8;}
                enc_buf|=ei1<<enc_bc;enc_bc+=bits;while(enc_bc>=8){*out++=(uint8_t)(enc_buf&0xFF);enc_buf>>=8;enc_bc-=8;}
                enc_buf|=ei2<<enc_bc;enc_bc+=bits;while(enc_bc>=8){*out++=(uint8_t)(enc_buf&0xFF);enc_buf>>=8;enc_bc-=8;}
                enc_buf|=ei3<<enc_bc;enc_bc+=bits;while(enc_bc>=8){*out++=(uint8_t)(enc_buf&0xFF);enc_buf>>=8;enc_bc-=8;}
                enc_buf|=ei4<<enc_bc;enc_bc+=bits;while(enc_bc>=8){*out++=(uint8_t)(enc_buf&0xFF);enc_buf>>=8;enc_bc-=8;}
                enc_buf|=ei5<<enc_bc;enc_bc+=bits;while(enc_bc>=8){*out++=(uint8_t)(enc_buf&0xFF);enc_buf>>=8;enc_bc-=8;}
                enc_buf|=ei6<<enc_bc;enc_bc+=bits;while(enc_bc>=8){*out++=(uint8_t)(enc_buf&0xFF);enc_buf>>=8;enc_bc-=8;}
                enc_buf|=ei7<<enc_bc;enc_bc+=bits;while(enc_bc>=8){*out++=(uint8_t)(enc_buf&0xFF);enc_buf>>=8;enc_bc-=8;}
            }
            for(;enc_i<gs;enc_i++){enc_buf|=(uint64_t)rev[gp[enc_i]]<<enc_bc;enc_bc+=bits;
                while(enc_bc>=8){*out++=(uint8_t)(enc_buf&0xFF);enc_buf>>=8;enc_bc-=8;}}
            if(enc_bc>0)*out++=(uint8_t)(enc_buf&0xFF);
        }else if(tag==2){
            uint32_t used;
            if(huff_segmented(gs))
                used = h_enc_seg(gp, gs, out, (size_t)(edd-out));
            else {
                uint8_t lens[256];uint16_t code[256];uint8_t bits[256];
                hlens(fq,lens);hcodes(lens,code,bits);
                used = h_enc(gp,gs,lens,code,bits,out,(size_t)(edd-out));
            }
            if(used==0||(size_t)(edd-out)<used){free(trial);free(trans);free(lagbuf);free(hexbuf);return-1;}
            out+=used;
        }else if(tag==6){
            /* bit planes — markers were planned during selection */
            size_t pn_bp = (gs + 7) / 8;
            if ((size_t)(edd - out) < 16) { free(trial);free(trans);free(lagbuf);free(hexbuf); return -1; }
            uint8_t *mk = out; out += 8;
            memcpy(mk, mk_bp, 8);
            uint8_t *pk = malloc(pn_bp ? pn_bp : 1);
            if (!pk) { free(trial);free(trans);free(lagbuf);free(hexbuf); return -1; }
            for (int b = 0; b < 8; b++) {
                if (mk[b] == 0) { *out++ = (uint8_t)(bcnt_bp[b] ? 1 : 0); continue; }
                plane_pack(gp, gs, b, pk);
                if (mk[b] == 3)
                    for (size_t i2 = 0; i2 < pn_bp; i2++) pk[i2] ^= 0xFF;
                if (mk[b] >= 2) {
                    size_t nz = 0;
                    for (size_t i2 = 0; i2 < pn_bp; i2++) if (pk[i2]) nz++;
                    if ((size_t)(edd - out) < 4 + nz*6) {
                        free(pk);free(trial);free(trans);free(lagbuf);free(hexbuf); return -1;
                    }
                    *out++ = (uint8_t)(nz & 0xFF); *out++ = (uint8_t)((nz >> 8) & 0xFF);
                    *out++ = (uint8_t)((nz >> 16) & 0xFF); *out++ = (uint8_t)((nz >> 24) & 0xFF);
                    uint32_t prev = 0;
                    for (size_t i2 = 0; i2 < pn_bp; i2++) if (pk[i2]) {
                        out += leb_put(out, (uint32_t)i2 - prev);
                        *out++ = pk[i2]; prev = (uint32_t)i2;
                    }
                } else {
                    if ((size_t)(edd - out) < pn_bp) {
                        free(pk);free(trial);free(trans);free(lagbuf);free(hexbuf); return -1;
                    }
                    memcpy(out, pk, pn_bp); out += pn_bp;
                }
            }
            free(pk);
        }else{
            if((size_t)(edd-out)<4+gs){free(trial);free(trans);free(lagbuf);free(hexbuf);return-1;}
            *out++=gs&0xFF;*out++=(gs>>8)&0xFF;*out++=(gs>>16)&0xFF;*out++=gs>>24;
            memcpy(out,gp,gs);out+=gs;
        }
    }

    hdr_head((uint8_t*)d, hex_mode ? CPENC_STRIDE_HEX : (uint8_t)stride, (uint32_t)sl);
    /* v2: store the stride remainder (tail bytes not covered by any group)
     * so decompress can restore them exactly */
    {
        size_t gend = gs * (size_t)stride;
        if (gend < sl) {
            size_t rem = sl - gend;
            if ((size_t)(edd - out) < rem) { free(trial); free(trans); free(hexbuf); return -1; }
            memcpy(out, trans + gend, rem);
            out += rem;
        }
    }
    /* v7: match-layer candidate — exact repeats as back-references.  Logs
     * are a fixed template repeated per record, which the delta/RLE family
     * cannot express: measured xz 116x vs cpenc 2.9x on a repetitive log,
     * while cpenc wins 317x vs 24x on structured tables.  Built after the
     * main path and kept only if smaller, so it can never make a block
     * worse; the main_len gate skips it where it loses (structured tables,
     * source code and access logs all beat it).
     * Format: [payload], payload = compressed token stream. */
    int lz_won = 0;
    size_t main_len = 0;
    if (!no_lz && !hex_mode && allow_ref && !pre_seg_ref_tried) {
        /* Do NOT return on a win: the BWT candidate below still gets to
         * compete against this result.  On source code the reference layer lands between
         * the main path and BWT, and returning here hid BWT's win
         * (4.65x -> 3.30x). */
        size_t r = ref_try(s_bwt, sl, d, *dl, (size_t)(out - d), mo);
        if (r) { out = d + r; lz_won = 1; }
    }

    /* v10: 3D Morton octree candidate.  O(N) two-pass scatter over the
     * preceding-three-byte point; compete on size with the main path/REF
     * result first, then let BWT compete below when it is allowed. */
    size_t main_len_best = (size_t)(out - d);
    int oct_written = 0;
    if (!no_bwt && !hex_mode && sl >= 8192 && sl <= (1u << 20) &&
        oct_gate && !getenv("CPENC_NO_OCT")) {
        size_t oc_cap = sl * 2 + 65536;
        uint8_t *ob = malloc(oc_cap);
        size_t octlen = ob ? oct_encode_block(s_bwt, sl, ob, oc_cap, 128, NULL) : 0;
        if (octlen && CPENC_HEADER_SIZE + octlen < main_len_best) {
            hdr_put((uint8_t *)d, CPENC_STRIDE_OCT, (uint32_t)sl, (uint32_t)octlen);
            memcpy(d + CPENC_HEADER_SIZE, ob, octlen);
            main_len_best = CPENC_HEADER_SIZE + octlen;
            oct_written = 1;
        }
        free(ob);
    }

    /* v6: BWT candidate — reorder so context-similar bytes are adjacent,
     * then the lag/stride machinery eats the order-1 structure ("BWT is
     * the delta aligner").  Built AFTER the main path and kept only if it
     * is strictly smaller: a byte-entropy bound is a poor proxy for what
     * delta+transpose already achieves (a structured u32 table has raw
     * byte entropy ~7.1 but collapses to a few hundred bytes), and
     * accepting on that bound lost 317x -> 68x.  Archive-oriented: the
     * sort is slow, so it must earn its place.
     *
     * v7 (stride 0xF9) adds a second candidate.  Format:
     *   [u8 k][eof_row u32][k * anchor u32][inner cpenc block]
     * where the inner block is the RLE2-coded MTF stream, compressed with
     * no_bwt=1, no_lz=1 so it never re-enters this candidate.  The anchors
     * let decode run k LF chains at once.  It competes with the v6 0xFC
     * stream (MTF only, serial decode) and the smaller block is emitted;
     * 0xFC therefore still appears, and still decodes through its original
     * path. */
    /* Probe measured unconditionally under CPENC_VFEAT so the REF-winning
     * blocks get a drop value too — this is the experiment that decides
     * whether the drop can act as a pre-REF discriminator. */
    if (getenv("CPENC_VFEAT") && !no_bwt && !hex_mode && sl >= 8192 && sl <= (1u<<20)) {
        size_t pn = sl < 4096 ? sl : 4096;
        uint8_t *pb = malloc(pn + 1);
        if (pb) {
            bwt_enc(s, pn, pb);
            mtf_enc_inplace(pb, pn + 1);
            uint32_t pc[256] = {0};
            for (size_t i = 0; i <= pn; i++) pc[pb[i]]++;
            fprintf(stderr, "PROBE idx=%s n=%zu drop=%.4f\n", getenv("CPENC_BLKIDX") ? getenv("CPENC_BLKIDX") : "-", sl, ent(s, pn) - fq_ent(pc, pn + 1));
            free(pb);
        }
    }
    if (!no_bwt && !hex_mode && allow_bwt && sl >= 8192 && sl <= (1u<<20)) {
        double e = ent(s_bwt, 2048);
        main_len = main_len_best;
        /* Two cheap gates before paying for the sort (~4ms per 64KB):
         *  - main_len*8 > sl: BWT tops out around 4-5x, so when the main
         *    path already beats 8x the sort cannot pay for itself (keeps
         *    structured tables at 317x instead of sorting to reject).
         *  - probe: sort a 4KB sample and require MTF to actually
         *    collapse it.  f32-style data passes the entropy window on
         *    ~248 of 256 segments and loses every one of them; the probe
         *    rejects those at 1/16th the sort cost (measured MTF drop:
         *    text +2.85, f32 -0.12 — a clean separation the entropy
         *    window cannot make, since their per-segment byte entropies
         *    overlap at 5.1-6.1).
         * The old lower bound e > 4.7 is gone: a block whose first 2KB are
         * very repetitive but whose body is not (a header over a log, mixed
         * segments) was being skipped, and with anchors+RLE2 the BWT
         * candidate now beats the main path there.  Measured on the 16MB
         * text corpus: 3 of 32 blocks flip to BWT2, 5.52x -> 5.60x, while
         * floats/random/binary are unchanged (their prefix entropy is above
         * the old bound anyway and the probe still rejects them).  The
         * upper bound stays: above 7.2 bits/byte there is nothing to sort. */
        if (e < 7.2 && main_len > CPENC_HEADER_SIZE + 4 + 64 &&
            main_len * 8 > sl) {
            size_t pn = sl < 4096 ? sl : 4096;
            uint8_t *pb = malloc(pn + 1);
            int probe_ok = 0;
            if (pb) {
                bwt_enc(s_bwt, pn, pb);
                mtf_enc_inplace(pb, pn + 1);
                uint32_t pc[256] = {0};
                for (size_t i = 0; i <= pn; i++) pc[pb[i]]++;
                double e0 = ent(s_bwt, pn);
                double e1 = fq_ent(pc, pn + 1);
                probe_ok = (e1 < e0 - 0.3);
                if (getenv("CPENC_VFEAT"))
                    fprintf(stderr, "PROBE n=%zu drop=%.4f ok=%d\n", sl, e0 - e1, probe_ok);
                free(pb);
            }
            uint8_t *bw = probe_ok ? malloc(sl + 1) : NULL;
            if (bw) {
                size_t oi = bwt_enc(s_bwt, sl, bw);
                /* v7: record k anchors along the LF cycle *before* MTF
                 * destroys the L column.  anchor[j] is the position j*m
                 * steps along the cycle (m = (sl+1)/k); the decoder starts
                 * one chain per anchor, which breaks the serial latency of
                 * the single LF chain.  8 anchors already reach the
                 * memory-level-parallelism plateau; 16 help on 1MB blocks. */
                int k = (sl <= (512u << 10)) ? 8 : 16;
                uint32_t anc[16];
                int anc_ok = bwt_make_anchors(bw, sl + 1, oi, anc, k) == 0;
                /* bzip2-style: MTF on the BWT stream turns its local
                 * clustering into long zero runs (RLE territory) */
                mtf_enc_inplace(bw, sl + 1);
                /* RLE2: fold those zero runs before the Huffman pass.
                 * MTF ranks 254/255 cost two bytes each, everything else
                 * stays one, so this is the bzip2 scheme. */
                uint8_t *rle = anc_ok ? malloc(2 * (sl + 1) + 8) : NULL;
                size_t rn = rle ? rle2_enc(bw, sl + 1, rle, 2 * (sl + 1) + 8) : 0;
                /* Never trust a transform blind: decode the run stream back
                 * and compare before spending a Huffman pass on it.  The
                 * standalone prototype's self-test caught a real bug, so it
                 * ships in the encoder too; a mismatch drops the candidate
                 * rather than emitting a stream that cannot round-trip. */
                int rle_ok = 0;
                if (rn) {
                    uint8_t *chk = malloc(sl + 1);
                    if (chk) {
                        rle_ok = (rle2_dec(rle, rn, chk, sl + 1) == sl + 1 &&
                                  memcmp(chk, bw, sl + 1) == 0);
                        free(chk);
                    }
                }
                if (rle_ok) {
                    /* One candidate, chosen by the only cheap signal that
                     * predicts the winner: whether RLE2 actually shortens the
                     * MTF stream.  MTF ranks 254/255 cost two bytes each, so
                     * RLE2 can expand; when it does, the plain MTF stream
                     * wins.  Measured on 16MB of text: RLE2 wins 30 of 32
                     * blocks, records 16 of 16, and the two MTF wins are
                     * 0.15% and 0.66% of their block.  Compressing both
                     * candidates bought 0.02% ratio for 2x encode, so the
                     * loser is not computed any more. */
                    int use_rle = (rn < sl + 1);
                    size_t ovh = use_rle ? (1 + 4 + (size_t)k * 4) : 4;
                    size_t bcap = cpenc_max_compressed_size(use_rle ? rn : sl + 1) + 64;
                    uint8_t *bb = malloc(bcap);
                    if (bb) {
                        size_t cl = bcap - (CPENC_HEADER_SIZE + ovh);
                        int rc;
                        if (use_rle)
                            rc = cpenc_compress_core(rle, rn, bb + CPENC_HEADER_SIZE + ovh,
                                                     &cl, mo, 1, 1, 1);
                        else
                            rc = cpenc_compress_impl(bw, sl + 1, bb + CPENC_HEADER_SIZE + ovh,
                                                     &cl, mo, 1, 1);
                        if (rc == 0 && CPENC_HEADER_SIZE + ovh + cl < main_len) {
                            uint8_t *p = bb + CPENC_HEADER_SIZE;
                            if (use_rle) {
                                hdr_put((uint8_t*)bb, CPENC_STRIDE_BWT2, (uint32_t)sl,
                                        (uint32_t)(ovh + cl));
                                *p++ = (uint8_t)k;
                                *p++ = (uint8_t)oi;
                                *p++ = (uint8_t)(oi >> 8);
                                *p++ = (uint8_t)(oi >> 16);
                                *p++ = (uint8_t)(oi >> 24);
                                for (int j = 0; j < k; j++) {
                                    *p++ = (uint8_t)anc[j];
                                    *p++ = (uint8_t)(anc[j] >> 8);
                                    *p++ = (uint8_t)(anc[j] >> 16);
                                    *p++ = (uint8_t)(anc[j] >> 24);
                                }
                            } else {
                                hdr_put((uint8_t*)bb, CPENC_STRIDE_BWT, (uint32_t)sl,
                                        (uint32_t)(ovh + cl));
                                *p++ = (uint8_t)oi;
                                *p++ = (uint8_t)(oi >> 8);
                                *p++ = (uint8_t)(oi >> 16);
                                *p++ = (uint8_t)(oi >> 24);
                            }
                            memcpy(d, bb, CPENC_HEADER_SIZE + ovh + cl);
                            *dl = CPENC_HEADER_SIZE + ovh + cl;
                            free(bb); free(rle); free(bw);
                            free(trial); free(trans); free(lagbuf); free(hexbuf);
                            return 0;
                        }
                        free(bb);
                    }
                }
                free(rle);
                free(bw);
            }
        }
    }

    if (oct_written) {
        /* BWT ran (if allowed) and did not beat the octree result in d. */
        *dl = main_len_best;
        free(trial); free(trans); free(lagbuf); free(hexbuf);
        return 0;
    }

    /* The reference candidate wrote its own header into d; BWT (which returns
     * directly on a win) had first refusal on beating it.  Nothing left to
     * do but publish the size — rewriting the header here would clobber
     * the candidate's stride. */
    if (lz_won) {
        *dl = (size_t)(out - d);
        free(trial); free(trans); free(lagbuf); free(hexbuf);
        return 0;
    }

    hdr_head((uint8_t*)d, hex_mode ? CPENC_STRIDE_HEX : (uint8_t)stride, (uint32_t)sl);
    hdr_comp((uint8_t*)d, (uint32_t)(out-(d+CPENC_HEADER_SIZE)));
    *dl=(size_t)(out-d); free(trial); free(trans); free(lagbuf); free(hexbuf); return 0;
}

/* Upper bound on the ENCODED run stream of a tag-4 (RLE) group — which is
 * not the run count.  rle_build() writes a run of 255 or more as the byte 255
 * followed by a LEB128 remainder, so one run can occupy several bytes; the
 * decoder walks those bytes, so what it has to size its buffer for is the
 * byte count, not the number of runs.
 *
 * The run count itself is bounded by the encoder's zero-density gate
 * (fq[0] > gs/2, in the RLE candidate of cpenc_compress_impl).  Runs and
 * values strictly alternate, so with z zero-blocks, b non-zero blocks and nv
 * non-zero bytes the run count is z + (nv-b) + [gp[0]!=0]; a group starting
 * with a zero block has z <= b+1 and one starting with a non-zero has z <= b,
 * so either way nr <= nv+1.  The gate caps nv at ceil(gs/2)-1.
 * Each run of 255 or more then adds at most 5 continuation bytes and eats at
 * least 255 zeros, so at most gs/255 of them exist.
 *
 * Both halves come from that one gate: if it is ever loosened, this bound
 * has to be loosened with it.  (It was loosened once — to gs/8 — and the
 * encoder's own runs[] buffer is what overflowed; see the note in
 * rle_build.)  The bound is a corrupt-input guard, so erring large is safe. */
static size_t rle_max_run_bytes(size_t gs) {
    return gs/2 + 2 + 5*(gs/255) + 8;
}

/* ── Nested-call range check ─────────────────────────────────────
 * Every nested decompress works on bytes its caller was given: either a
 * slice of that stream, or a fresh copy (the hex layer makes one).  A call
 * that is neither has had its pointer or its length computed from an
 * untrusted field incorrectly — and once that happens every bounds check
 * further down is arithmetic on a lie, which is how a corrupted block
 * reached h_dec with an end pointer beyond its buffer.  Checking here costs
 * a few compares per block, not per byte, and refuses the block instead. */
#define CPENC_MAX_NEST 8
static __thread const void *g_rb[CPENC_MAX_NEST];
static __thread size_t      g_rn[CPENC_MAX_NEST];
static __thread int         g_rd;

static int cpenc_decompress_body(const void *sv, size_t sl, void *dv, size_t *dl);
static int cpenc_decompress_impl(const void *sv, size_t sl, void *dv, size_t *dl);

int cpenc_decompress(const void *sv, size_t sl, void *dv, size_t *dl) {
    uintptr_t b0 = (uintptr_t)sv, b1 = b0 + sl;
    /* Nesting has a natural bound: hex and the reference layers each wrap
     * one inner block, so a real block is at most two or three deep.  A
     * crafted one can nest arbitrarily far and blow the stack (fuzzing found
     * that as a stack-overflow before it found anything else). */
    if (g_rd >= CPENC_MAX_NEST) return -1;
    if (g_rd > 0) {
        uintptr_t p0 = (uintptr_t)g_rb[g_rd - 1], p1 = p0 + g_rn[g_rd - 1];
        int inside   = (b0 >= p0 && b1 <= p1);
        int disjoint = (b1 <= p0 || b0 >= p1);
        if (!inside && !disjoint) {
#ifdef CPENC_RANGE_REPORT
            fprintf(stderr, "RANGE: [%p,+%zu) neither within nor disjoint from [%p,+%zu) ra=%p\n",
                    (void *)b0, sl, (void *)p0, g_rn[g_rd - 1], __builtin_return_address(0));
            abort();
#endif
            return -1;
        }
    }
    int save = g_rd;
    if (g_rd < CPENC_MAX_NEST) { g_rb[g_rd] = sv; g_rn[g_rd] = sl; }
    g_rd++;
    int rc = cpenc_decompress_impl(sv, sl, dv, dl);
    g_rd = save;
    return rc;
}

/* ── Range decode: pay for the segment, not the block ──────────────
 * A SEG block (0xFD) is a sequence of independently decodable sub-blocks:
 * each carries its own header, its own delta chain and its own tables, which
 * is what makes the stream worth segmenting in the first place.  Decoding
 * all of them to serve a 4 KiB read throws that away — measured on an 8 MiB
 * text block, whole-block decode is 116.7 ms and one 512 KiB segment is
 * 6.2 ms.
 *
 * This walks the segment length table and decodes only the segments that
 * overlap [off, off+len).  Every other encoding is one stream with no
 * interior entry point, so it is decoded whole and the range copied out.
 *
 * Integrity: each segment carries its own v8 CRC and is verified when it is
 * decoded, so slicing keeps the check at the granularity it is used.  The
 * outer block CRC covers the reassembled bytes and is therefore only checked
 * by the whole-block path (cpenc_decompress); a range decode does not read
 * the bytes outside the range, so it cannot recompute it. */
int cpenc_decompress_range(const void *sv, size_t sl, void *dv, size_t dcap,
                           size_t orig_len, size_t off, size_t len) {
    const uint8_t *s = (const uint8_t *)sv;
    uint8_t *d = (uint8_t *)dv;
    if (!s || !d || sl < CPENC_HEADER_SIZE || len > dcap) return -1;
    /* Same ceiling the full decoder enforces before allocating. */
    if (sl > CPENC_MAX_BLOCK + 64) return -1;
    if (off > (size_t)-1 - len || off + len > orig_len) return -1;
    CPEncHeader h;
    memcpy(&h, s, CPENC_HEADER_SIZE);
    if (h.magic != CPENC_MAGIC || h.version < 1 || h.version > CPENC_VERSION) return -1;
    if (len == 0) return 0;

    /* A HEX wrapper records the folded length, so its stride is not SEG and
     * it cannot be range-decoded; neither can a SEG header whose size does
     * not match what the container says the block holds.  Both fall through
     * to a full decode sized by the caller's number. */
    int range_ok = (h.stride == CPENC_STRIDE_SEG &&
                    (size_t)h.original_size == orig_len);

    const uint8_t *lens = NULL;
    const uint8_t *end = s + sl;
    uint32_t n_seg = 0;
    if (range_ok) {
        const uint8_t *p = s + CPENC_HEADER_SIZE;
        if (p + 4 > end) return -1;
        n_seg = ld32le(p); p += 4;
        /* Same bound the full decoder uses: the encoder's finest granularity
         * is 4 KiB, so a legal block cannot have more segments than that
         * implies. */
        if (n_seg < 1 || n_seg > orig_len / (4u << 10) + 2) return -1;
        if ((size_t)(end - p) < (size_t)n_seg * 4) return -1;
        lens = p;

        /* Validation pass over the whole table, not just the segments this
         * range needs.  Two reasons, both found by an adversarial review:
         *
         *  1. A segment can itself be HEX, and a HEX sub-block records the
         *     FOLDED length in its header.  Walking by that number puts every
         *     later segment at the wrong offset, and the decoder would then
         *     return another segment's bytes with rc=0.  Such a block is
         *     decoded whole instead (cpenc_decompress handles a SEG-of-HEX).
         *  2. The per-segment CRCs cover decoded bytes, not the locator
         *     metadata: the length table and each sub-block's original_size
         *     are unverified.  Requiring the declared sizes to tile
         *     orig_len exactly is the cheap invariant that catches a flipped
         *     table entry or header, which would otherwise slide later
         *     segments while a partial read still "succeeded". */
        const uint8_t *q = p + (size_t)n_seg * 4;
        size_t sum = 0;
        for (uint32_t k = 0; k < n_seg; k++) {
            uint32_t clen = ld32le(lens + (size_t)k * 4);
            if (clen < CPENC_HEADER_SIZE || (size_t)(end - q) < clen) return -1;
            CPEncHeader sh;
            memcpy(&sh, q, CPENC_HEADER_SIZE);
            if (sh.magic != CPENC_MAGIC || sh.version < 1 || sh.version > CPENC_VERSION)
                return -1;
            if (sh.stride == CPENC_STRIDE_HEX) { range_ok = 0; break; }
            if (sh.original_size == 0 || sum + sh.original_size > orig_len) return -1;
            sum += sh.original_size;
            q += clen;
        }
        if (range_ok && sum != orig_len) return -1;
    }

    if (!range_ok) {
        /* One stream (or a SEG the table walk cannot serve): decode and copy. */
        size_t olen = orig_len;
        uint8_t *tmp = malloc(olen ? olen : 1);
        if (!tmp) return -1;
        size_t dl = olen;
        int rc = cpenc_decompress(s, sl, tmp, &dl);
        if (rc == 0 && dl == olen) memcpy(d, tmp + off, len); else rc = -1;
        free(tmp);
        return rc;
    }

    const uint8_t *sp = s + CPENC_HEADER_SIZE + 4 + (size_t)n_seg * 4;
    size_t uoff = 0;            /* uncompressed offset of segment k */
    uint8_t *tmp = NULL;
    size_t tmpcap = 0;
    int rc = 0;
    for (uint32_t k = 0; k < n_seg && uoff < off + len; k++) {
        uint32_t clen = ld32le(lens + (size_t)k * 4);
        CPEncHeader sh;
        memcpy(&sh, sp, CPENC_HEADER_SIZE);
        size_t ulen = sh.original_size;
        if (uoff + ulen > off && uoff < off + len) {
            if (ulen > tmpcap) {
                uint8_t *nt = realloc(tmp, ulen);
                if (!nt) { rc = -1; break; }
                tmp = nt; tmpcap = ulen;
            }
            size_t dl = ulen;
            if (cpenc_decompress(sp, clen, tmp, &dl) != 0 || dl != ulen) { rc = -1; break; }
            size_t a = uoff > off ? uoff : off;
            size_t b = uoff + ulen < off + len ? uoff + ulen : off + len;
            memcpy(d + (a - off), tmp + (a - uoff), b - a);
        }
        uoff += ulen;
        sp += clen;
    }
    free(tmp);
    if (rc == 0 && uoff < off + len) rc = -1;   /* stream shorter than it claims */
    /* A range that happens to cover the whole block is a normal full decode:
     * verify the outer v8 trailer too, so callers get cpenc_decompress()'s
     * guarantee on that path.  Partial ranges cannot: the CRC covers bytes
     * this call never reads. */
    if (rc == 0 && off == 0 && len == orig_len && h.version >= 8) {
        uint32_t comp = ld32le(s + 8);
        if (comp < 4 || (size_t)comp > sl - CPENC_HEADER_SIZE ||
            cpenc_crc32(d, len) != ld32le(s + CPENC_HEADER_SIZE + comp - 4))
            rc = -1;
    }
    return rc;
}

static int cpenc_decompress_impl(const void *sv, size_t sl, void *dv, size_t *dl) {
    int rc = cpenc_decompress_body(sv, sl, dv, dl);
    if (rc != 0) return rc;
    /* v8 integrity check, in one place for every stride.  The body has
     * already reconstructed the ORIGINAL bytes into dst (that is what all
     * branches promise), so verifying here covers payload flips, table
     * flips, wrapper-field flips and wrong-mode decodes alike, and it is
     * O(original_size) — one pass over the output, the same size the caller
     * asked to be produced.  RAW is included: its "payload" is the data and
     * this runs immediately after the copy/lag-restore.
     *
     * compressed_size is untrusted too.  Requiring 4 <= compressed_size <=
     * sl - 12 places the trailer entirely inside the caller's buffer before
     * a byte of it is read; anything else is a malformed v8 block. */
    if (sl < CPENC_HEADER_SIZE) return -1;
    const uint8_t *s = (const uint8_t *)sv;
    if (s[2] < 8) return 0;                 /* v1-v7: no trailer, no check */
    uint32_t comp = ld32le(s + 8);
    if (comp < 4 || (size_t)comp > sl - CPENC_HEADER_SIZE) return -1;
    uint32_t want = ld32le(s + CPENC_HEADER_SIZE + comp - 4);
    {
        /* If SEG block and every sub-block is v8+ non-HEX, cpenc_decompress_body
         * has already verified each segment's bytes against its own CRC trailer.
         * Combine those verified CRCs algebraically to avoid a second full-RAM scan. */
        int combined = 0;
        uint32_t acc = 0;
        if (s[3] == CPENC_STRIDE_SEG && sl >= CPENC_HEADER_SIZE + 4) {
            uint32_t n_seg = ld32le(s + CPENC_HEADER_SIZE);
            size_t body_end = CPENC_HEADER_SIZE + (size_t)comp - 4;
            if (n_seg >= 1 && body_end >= CPENC_HEADER_SIZE + 4 + (size_t)n_seg * 4) {
                const uint8_t *lp = s + CPENC_HEADER_SIZE + 4;
                const uint8_t *sp = lp + (size_t)n_seg * 4;
                size_t uacc = 0;
                int ok = 1;
                for (uint32_t k = 0; k < n_seg; k++) {
                    uint32_t clen = ld32le(lp + (size_t)k * 4);
                    if (clen < CPENC_HEADER_SIZE + 4 || (size_t)(sp - s) + clen > body_end) { ok = 0; break; }
                    if (sp[2] < 8 || sp[3] == CPENC_STRIDE_HEX) { ok = 0; break; }
                    uint32_t sc = ld32le(sp + 8);
                    if (sc < 4 || CPENC_HEADER_SIZE + (size_t)sc > clen) { ok = 0; break; }
                    uint32_t ulen = ld32le(sp + 4);
                    uint32_t scrc = ld32le(sp + CPENC_HEADER_SIZE + sc - 4);
                    acc = (k == 0) ? scrc : cpenc_crc32_combine(acc, scrc, ulen);
                    uacc += ulen;
                    sp += clen;
                }
                if (ok && uacc == *dl) combined = 1;
            }
        }
        uint32_t got = combined ? acc : cpenc_crc32(dv, *dl);
        if (got != want) return -1;
    }
    return 0;
}

static int cpenc_decompress_body(const void *sv, size_t sl, void *dv, size_t *dl) {
    const uint8_t *s=(const uint8_t*)sv; uint8_t *d=(uint8_t*)dv;
    if(sl<CPENC_HEADER_SIZE) return -1;
    /* Copy the header out rather than casting: the API takes const void*, so
     * a caller may legitimately hand over a slice that is not 4-byte
     * aligned, and the cast made that undefined behaviour (fuzzing found it
     * with UBSan).  The container always passes malloc'd blocks, but there
     * is no reason for the contract to require it. */
    CPEncHeader hb;
    memcpy(&hb, s, sizeof hb);
    const CPEncHeader *h = &hb;
    /* v1 blocks (no stride remainder) remain decodable; reject only
     * unknown versions and garbage magic */
    if(h->magic!=CPENC_MAGIC||h->version<1||h->version>CPENC_VERSION) return -1;
    if(h->original_size > CPENC_MAX_BLOCK) return -1;
    /* Same ceiling on the compressed side.  A block cannot legitimately be
     * larger than the data it holds (RAW costs original_size + 13), so
     * anything past this is a caller handing over a length it computed from
     * a corrupt field — and every subsequent bounds check inside would be
     * arithmetic on a pointer that far out of range. */
    if(sl > (size_t)CPENC_MAX_BLOCK + 64) return -1;
    /* v8: compressed_size describes the payload plus the 4-byte CRC
     * trailer, so it must leave room for the trailer inside the buffer the
     * caller actually supplied.  Established once, here, so cpenc_payload_len
     * cannot underflow and no branch has to repeat it.  The trailer's VALUE
     * is checked by the wrapper after the output exists. */
    if (h->version >= 8 &&
        (h->compressed_size < 4 ||
         (size_t)h->compressed_size > sl - CPENC_HEADER_SIZE))
        return -1;
    /* Every stride except HEX and SEG produces exactly h->original_size bytes,
     * so the caller's capacity can be checked once, here, rather than trusting
     * each branch to remember.  BWT2 (0xF9) is in that flat group: it emits
     * exactly original_size bytes.  It did not: the BWT branch wrote
     * original_size bytes into whatever buffer it was handed, which is a heap
     * overflow when the caller sized that buffer from a different (equally
     * untrusted) number.  HEX and SEG are exempt because they legitimately
     * expand beyond the declared size — a hex sub-block restores to about
     * twice its folded length — and carry their own checks. */
    if (h->stride != CPENC_STRIDE_HEX && h->stride != CPENC_STRIDE_SEG &&
        *dl < (size_t)h->original_size)
        return -1;
    if(h->stride==CPENC_STRIDE_SEG){
        /* v5: independent sub-blocks, lengths in a u32 array */
        const uint8_t *p = s + CPENC_HEADER_SIZE;
        if(sl < CPENC_HEADER_SIZE + 4) return -1;
        uint32_t n_seg = (uint32_t)p[0] | ((uint32_t)p[1]<<8) | ((uint32_t)p[2]<<16) | ((uint32_t)p[3]<<24);
        p += 4;
        /* The encoder splits at CPENC_SEG_SIZE (512KB) by default, except
         * below 1MB, where it drops to 64KB to keep mixed blocks apart;
         * cpenc_set_segment_size() or CPENC_CHUNK may lower that to 4KB.
         * This decoder deliberately reads no policy: every sub-block
         * carries its own header, so the bound only needs the encoder's
         * floor.  The bound has to be the floor, not the
         * default: bounding it by 512KB rejected real encoder output (a
         * 512KB REF2 column arrives as 9 segments, not 1) and made blocks
         * that had compressed fine impossible to read back.  The old /4
         * bound was the opposite mistake — 64M segments in a 256MB block,
         * multi-gigabyte job arrays (fuzzing found that at 1.9GB RSS). */
        uint32_t max_seg = h->original_size / (4u << 10) + 2;
        if(n_seg < 1 || n_seg > max_seg) return -1;
        if(sl < CPENC_HEADER_SIZE + 4 + (size_t)n_seg * 4) return -1;
        const uint8_t *sp = p + (size_t)n_seg * 4;
        /* validate all lengths up front */
        for(uint32_t k = 0; k < n_seg; k++) {
            uint32_t clen = (uint32_t)p[k*4] | ((uint32_t)p[k*4+1]<<8) | ((uint32_t)p[k*4+2]<<16) | ((uint32_t)p[k*4+3]<<24);
            if((size_t)(sp + clen) > (size_t)s + sl) return -1;
            sp += clen;
        }
        sp = p + (size_t)n_seg * 4;
        int nthr = seg_threads(n_seg);
        if (nthr > 1) {
            /* parallel decode into per-segment buffers, then assemble */
            uint8_t **bufs = malloc(n_seg * sizeof(uint8_t*));
            SegDecJob *jobs = calloc(n_seg, sizeof(SegDecJob));
            size_t *wants = calloc(n_seg, sizeof(size_t));
            if (!bufs || !jobs || !wants) { free(bufs); free(jobs); free(wants); return -1; }
            for (uint32_t k = 0; k < n_seg; k++) {
                uint32_t clen = (uint32_t)p[k*4] | ((uint32_t)p[k*4+1]<<8) | ((uint32_t)p[k*4+2]<<16) | ((uint32_t)p[k*4+3]<<24);
                /* Segment sizes are an encoder choice; the stream only
                 * stores each sub-block's compressed length.  Its own
                 * header carries original_size, so read it rather than
                 * assuming a fixed granularity. */
                if (clen < CPENC_HEADER_SIZE) { for (uint32_t j = 0; j < k; j++) free(bufs[j]); free(bufs); free(jobs); free(wants); return -1; }
                size_t dl_k = (size_t)sp[4] | ((size_t)sp[5] << 8) | ((size_t)sp[6] << 16) | ((size_t)sp[7] << 24);
                size_t cap = seg_out_cap(sp, dl_k);
                wants[k] = dl_k;
                bufs[k] = malloc(cap ? cap : 1);
                if (!bufs[k]) { for (uint32_t j = 0; j < k; j++) free(bufs[j]); free(bufs); free(jobs); free(wants); return -1; }
                jobs[k].src = sp; jobs[k].clen = clen;
                jobs[k].out = bufs[k]; jobs[k].cap = cap;
                sp += clen;
            }
            pthread_t th[16];
            for (uint32_t base = 0; base < n_seg; base += (uint32_t)nthr) {
                int nb = (int)(n_seg - base < (uint32_t)nthr ? n_seg - base : (uint32_t)nthr);
                for (int i = 0; i < nb; i++) pthread_create(&th[i], NULL, seg_dec_worker, &jobs[base + i]);
                for (int i = 0; i < nb; i++) pthread_join(th[i], NULL);
            }
            size_t o = 0;
            for (uint32_t k = 0; k < n_seg; k++) {
                if (jobs[k].rc != 0 || jobs[k].outlen > jobs[k].cap ||
                    (jobs[k].src[3] != CPENC_STRIDE_HEX && jobs[k].outlen != wants[k])) {
                    for (uint32_t j = 0; j < n_seg; j++) free(bufs[j]);
                    free(bufs); free(jobs); free(wants); return -1;
                }
                if ((size_t)*dl < o + jobs[k].outlen) {
                    for (uint32_t j = 0; j < n_seg; j++) free(bufs[j]);
                    free(bufs); free(jobs); free(wants); return -1;
                }
                memcpy(d + o, bufs[k], jobs[k].outlen);
                o += jobs[k].outlen;
            }
            for (uint32_t j = 0; j < n_seg; j++) free(bufs[j]);
            free(bufs); free(jobs); free(wants);
            *dl = o;
            return 0;
        }
        size_t o = 0;
        for(uint32_t k = 0; k < n_seg; k++) {
            uint32_t clen = (uint32_t)p[k*4] | ((uint32_t)p[k*4+1]<<8) | ((uint32_t)p[k*4+2]<<16) | ((uint32_t)p[k*4+3]<<24);
            /* The parallel path rejects a segment shorter than a header before
             * reading it; this one read four bytes of sp[4..7] regardless, off
             * the end of a short segment near the block's tail. */
            if (clen < CPENC_HEADER_SIZE) return -1;
            size_t dl_k = (size_t)sp[4] | ((size_t)sp[5] << 8) | ((size_t)sp[6] << 16) | ((size_t)sp[7] << 24);
            /* decode into the remaining output space: a hex-wrapped segment
             * restores to more than its declared size */
            size_t cap = (size_t)*dl - o;
            if (cap < dl_k) return -1;
            size_t got = cap;
            if(cpenc_decompress(sp, clen, d + o, &got) != 0) return -1;
            if (got < dl_k || got > cap) return -1;
            if (sp[3] != CPENC_STRIDE_HEX && got != dl_k) return -1;
            o += got;
            sp += clen;
        }
        *dl = o;
        return 0;
    }
    if(h->stride==CPENC_STRIDE_HEX){
        /* v4 hex layer: the payload is a standard block compressing
         * [bin_len u32][n_sep u32][(idx LEB128)(char)]*n_sep [bin bytes].
         * Decompress it as an ordinary block (stride forced to 1 so this
         * branch isn't re-entered), then restore the hex-ascii layout. */
        size_t blk = h->original_size;
        if(sl < CPENC_HEADER_SIZE + 1) return -1;
        int rs = s[CPENC_HEADER_SIZE];      /* real stride of the inner block */
        if(!((rs >= 1 && rs <= 8) || rs == CPENC_STRIDE_SEG || rs == CPENC_STRIDE_RAW)) return -1;
        uint8_t *ns = malloc(sl);
        if(!ns) return -1;
        memcpy(ns, s, sl);
        ((CPEncHeader*)ns)->stride = (uint8_t)rs;
        size_t inner_len;
        if (h->version >= 8) {
            /* Outer v8 layout: [hdr][rs][inner stride payload][outer CRC].
             * The synthetic inner block is [hdr][inner stride payload]; the
             * 4-byte trailer at the end belongs to the TEXT this wrapper
             * restores, not to the folded buffer, so it stays outside the
             * inner block.  Its version is set to 7 to tell the recursive
             * decoder there is no inner trailer to verify (the outer check
             * covers these bytes through the restored text). */
            size_t plen = cpenc_payload_len(h);      /* 1 + stride payload */
            if (plen < 1) { free(ns); return -1; }
            inner_len = CPENC_HEADER_SIZE + plen - 1;
            memmove(ns + CPENC_HEADER_SIZE, ns + CPENC_HEADER_SIZE + 1, plen - 1);
            ((CPEncHeader*)ns)->version = 7;
            ((CPEncHeader*)ns)->compressed_size = (uint32_t)(plen - 1);
        } else {
            /* Legacy layout: compressed_size counts the rs byte and there is
             * no trailer; the one-byte-short buffer is what every v4-v7
             * block has always produced, so keep it byte for byte. */
            inner_len = sl;
            memmove(ns + CPENC_HEADER_SIZE, ns + CPENC_HEADER_SIZE + 1, sl - CPENC_HEADER_SIZE - 1);
        }
        uint8_t *tmp = malloc(blk ? blk : 1);
        if(!tmp){ free(ns); return -1; }
        size_t tdl = blk;
        if(cpenc_decompress(ns, inner_len, tmp, &tdl) != 0){
            /* Compatibility with blocks written before the encoder fix: the
             * "all groups incompressible" fast path copied the folded bytes
             * out verbatim but recorded the stride ds() had picked (1..8)
             * instead of RAW, so the payload is a RAW stream wearing a
             * stride-(1..8) header.  The layout is otherwise identical — the
             * lag byte is in the same place — so retry as RAW once.  A block
             * that really was stride-coded decodes on the first attempt and
             * never reaches this. */
            if(!(rs >= 1 && rs <= 8)){ free(ns); free(tmp); return -1; }
            ((CPEncHeader*)ns)->stride = CPENC_STRIDE_RAW;
            tdl = blk;
            if(cpenc_decompress(ns, inner_len, tmp, &tdl) != 0){ free(ns); free(tmp); return -1; }
        }
        free(ns);
        if(tdl < 13){ free(tmp); return -1; }
        uint32_t orig_len = (uint32_t)tmp[0] | ((uint32_t)tmp[1]<<8) | ((uint32_t)tmp[2]<<16) | ((uint32_t)tmp[3]<<24);
        int hex_case = tmp[4] ? 1 : 0;
        uint32_t bin_len = (uint32_t)tmp[5] | ((uint32_t)tmp[6]<<8) | ((uint32_t)tmp[7]<<16) | ((uint32_t)tmp[8]<<24);
        uint32_t n_sep = (uint32_t)tmp[9] | ((uint32_t)tmp[10]<<8) | ((uint32_t)tmp[11]<<16) | ((uint32_t)tmp[12]<<24);
        if((size_t)13 + n_sep + bin_len > tdl){ free(tmp); return -1; }
        size_t restore = (size_t)orig_len;
        if(*dl < restore){ free(tmp); return -1; }
        /* `restore` is a number the payload declares; the loop below writes
         * 2*bin_len characters plus one per separator-table entry, and only
         * the final `o != restore` catches a mismatch — long after the writes
         * have happened.  A payload declaring a short text length alongside a
         * long packed buffer therefore walked past the caller's capacity.
         * Bound every write instead of trusting a relation: n_sep is the
         * table's byte length, not its entry count, so no closed-form check
         * is available anyway. */
        const size_t dcap = *dl;
        const uint8_t *bin = tmp + 13;
        const uint8_t *tab = bin + bin_len;
        static const char *hexd_lc = "0123456789abcdef";
        static const char *hexd_uc = "0123456789ABCDEF";
        const char *hexd = hex_case ? hexd_uc : hexd_lc;
        size_t o = 0, oi = 0, vi = 0;

        for(size_t i = 0; i < bin_len; i++) {
            for(;;) {                        /* insert chars at value index vi */
                size_t save = oi;
                if(oi >= n_sep) break;
                uint32_t idx = 0; int sh = 0;
                for (;;) {
                    if (sh > 28) { free(tmp); return -1; }
                    uint8_t b = tab[oi++];
                    idx |= (uint32_t)(b & 0x7F) << sh;
                    if (!(b & 0x80)) break;
                    sh += 7;
                    if (oi >= n_sep && (b & 0x80)) { free(tmp); return -1; }
                }
                if(idx == vi) {
                    if (o + 1 > dcap) { free(tmp); return -1; }
                    d[o++] = tab[oi++];
                }
                else { oi = save; break; }
            }
            if (o + 2 > dcap) { free(tmp); return -1; }
            d[o++] = (uint8_t)hexd[bin[i] >> 4];
            d[o++] = (uint8_t)hexd[bin[i] & 0xF];
            vi++;
        }
        while(oi < n_sep) {                  /* trailing entries (idx == bin_len) */
            uint32_t idx = 0; int sh = 0;
            for (;;) {
                if (oi >= n_sep || sh > 28) { free(tmp); return -1; }
                uint8_t b = tab[oi++];
                idx |= (uint32_t)(b & 0x7F) << sh;
                if (!(b & 0x80)) break;
                sh += 7;
            }
            if(idx != vi){ free(tmp); return -1; }
            if (o + 1 > dcap) { free(tmp); return -1; }
            d[o++] = tab[oi++];
        }
        if(o != restore){ free(tmp); return -1; }
        *dl = o;
        free(tmp);
        return 0;
    }
    if(h->stride==CPENC_STRIDE_OCT){
        size_t pl = cpenc_payload_len(h);
        if(pl > (size_t)(sl - CPENC_HEADER_SIZE)) return -1;
        if(h->original_size < 4) return -1;
        if(*dl < h->original_size) return -1;
        int rc = oct_decode_block(s + CPENC_HEADER_SIZE, pl, d, h->original_size, NULL);
        if (rc == 0) *dl = h->original_size;
        return rc;
    }

    if(h->stride==CPENC_STRIDE_BWT){
        if(sl < CPENC_HEADER_SIZE+4) return -1;
        const uint8_t *rp = s + CPENC_HEADER_SIZE;
        uint32_t oi=(uint32_t)rp[0]|((uint32_t)rp[1]<<8)|((uint32_t)rp[2]<<16)|((uint32_t)rp[3]<<24);
        size_t pl = cpenc_payload_len(h) - 4;
        if(pl > (size_t)(sl - CPENC_HEADER_SIZE - 4)) return -1;
        /* Redundant with the entry check above, and kept on purpose: this is
         * the branch that lost it once, and the memcpy at the end writes
         * exactly this many bytes. */
        if(*dl < h->original_size) return -1;
        uint8_t *bw = malloc(h->original_size + 1);
        if(!bw) return -2;
        size_t outl = h->original_size + 1;
        int rc = cpenc_decompress(rp + 4, pl, bw, &outl);
        if(rc != 0 || outl != h->original_size + 1){ free(bw); return -1; }
        mtf_dec_inplace(bw, outl);               /* undo MTF -> BWT stream */
        uint8_t *tmp = malloc(outl);
        if(!tmp){ free(bw); return -2; }
        /* n+1 rows, the EOF row first.  bwt_dec validates the primary index
         * and the LF chain: both come out of the untrusted payload. */
        if (bwt_dec(bw, outl, oi, tmp) != 0) { free(tmp); free(bw); return -1; }
        memcpy(d, tmp + 1, h->original_size);    /* strip the EOF symbol */
        free(tmp);
        free(bw);
        *dl = h->original_size;
        return 0;
    }

    if(h->stride==CPENC_STRIDE_BWT2){
        /* v7: [u8 k][eof_row u32][k * u32 anchors][inner cpenc block].
         * The inner block decodes to the RLE2 stream; undo RLE2, undo MTF,
         * then walk the LF cycle as k interleaved chains and strip the
         * sentinel exactly as the 0xFC path does.  Everything in the
         * payload is untrusted: k, the primary index, the anchors and the
         * inner header all come off disk. */
        if(sl < CPENC_HEADER_SIZE + 1 + 4) return -1;
        const uint8_t *rp = s + CPENC_HEADER_SIZE;
        size_t pl = cpenc_payload_len(h);
        if(pl > (size_t)(sl - CPENC_HEADER_SIZE)) return -1;
        unsigned k = rp[0];
        if(k < 8 || k > 16) return -1;           /* the format's own range */
        size_t ovh = 1 + 4 + (size_t)k * 4;
        if(pl < ovh + CPENC_HEADER_SIZE) return -1;
        /* Redundant with the entry check, as in the 0xFC branch: this is
         * the memcpy that writes original_size bytes. */
        if(*dl < h->original_size) return -1;
        size_t n1 = (size_t)h->original_size + 1;
        if(n1 < (size_t)k) return -1;
        uint32_t oi = (uint32_t)rp[1] | ((uint32_t)rp[2] << 8) |
                      ((uint32_t)rp[3] << 16) | ((uint32_t)rp[4] << 24);
        uint32_t anc[16];
        for (unsigned j = 0; j < k; j++) {
            const uint8_t *q = rp + 5 + (size_t)j * 4;
            anc[j] = (uint32_t)q[0] | ((uint32_t)q[1] << 8) |
                     ((uint32_t)q[2] << 16) | ((uint32_t)q[3] << 24);
        }
        /* Reject a corrupt table before allocating: the walk below must
         * never start from a position it cannot trust.  The anchors are
         * positions along the LF cycle, so they are in range but unordered;
         * only duplicates are structurally invalid (two chains would start
         * on the same cycle position).  bwt_dec_anchors repeats these
         * checks (defence in depth) and bounds every step. */
        if(oi >= n1 || anc[0] != 0) return -1;
        for (unsigned j = 0; j < k; j++) {
            if(anc[j] >= n1) return -1;
            for (unsigned i = 0; i < j; i++)
                if(anc[j] == anc[i]) return -1;
        }
        const uint8_t *ip = rp + ovh;
        size_t ilen = pl - ovh;
        /* The inner block's declared size is the RLE2 stream length.  RLE2
         * output is at most 2 bytes per input byte, so a stream longer than
         * 2*n1 cannot belong to this block — and this bound keeps the
         * malloc from following a corrupt header anywhere.  HEX/SEG inner
         * blocks restore to more than they declare, so those get the
         * expanded bound; the recursive decoder checks every write against
         * the capacity it is handed. */
        uint32_t in_orig = (uint32_t)ip[4] | ((uint32_t)ip[5] << 8) |
                           ((uint32_t)ip[6] << 16) | ((uint32_t)ip[7] << 24);
        if(in_orig == 0 || (size_t)in_orig > 2 * n1) return -1;
        size_t rcap = (ip[3] == CPENC_STRIDE_HEX || ip[3] == CPENC_STRIDE_SEG)
                      ? 4 * n1 + 64 : (size_t)in_orig;
        uint8_t *r = malloc(rcap);
        uint8_t *bw = malloc(n1);
        uint8_t *tmp = malloc(n1);
        if(!r || !bw || !tmp){ free(r); free(bw); free(tmp); return -2; }
        size_t outl = rcap;
        int rc = cpenc_decompress(ip, ilen, r, &outl);
        if(rc != 0 || outl > rcap) rc = -1;
        /* Undo RLE2 and MTF in one pass (no intermediate buffer), then walk
         * the LF cycle as k interleaved chains. */
        else if(rle2_mtf_dec(r, outl, bw, n1) != n1) rc = -1;
        else rc = bwt_dec_anchors(bw, n1, oi, anc, (int)k, tmp);
        if(rc == 0){
            memcpy(d, tmp + 1, h->original_size);   /* strip the EOF symbol */
            *dl = h->original_size;
        }
        free(r); free(bw); free(tmp);
        return rc == 0 ? 0 : -1;
    }

    if(h->stride==CPENC_STRIDE_REF){
        /* payload = compressed token stream; its own header carries the
         * stream length, which is what ref_decode needs to know */
        if(sl < CPENC_HEADER_SIZE + CPENC_HEADER_SIZE) return -1;
        if(*dl < h->original_size) return -1;
        const uint8_t *rp = s + CPENC_HEADER_SIZE;
        /* The stream length comes from the same untrusted header as
         * everything else, so it has to be checked against what is actually
         * there before it is handed to the inner decoder as a buffer length:
         * a header claiming more than the block holds made the inner decode
         * read past the end (fuzzing caught it; REF2 already had this check
         * and REF did not). */
        size_t pln = cpenc_payload_len(h);
        if(pln > (size_t)(sl - CPENC_HEADER_SIZE) || pln < CPENC_HEADER_SIZE) return -1;
        uint32_t tn = (uint32_t)rp[4] | ((uint32_t)rp[5]<<8) |
                      ((uint32_t)rp[6]<<16) | ((uint32_t)rp[7]<<24);
        /* tn comes from the payload: bound it against the output it can
         * possibly produce before it becomes a malloc size. */
        if(!tn || tn > (size_t)h->original_size * 4 + 64) return -1;
        int rc;
        if (rp[3] == CPENC_STRIDE_RAW && pln >= CPENC_HEADER_SIZE + 1 + tn &&
            rp[CPENC_HEADER_SIZE] == CPENC_LAG_NONE) {
            /* Zero-copy RAW token stream inside REF (outer v8 CRC covers decoded bytes) */
            if (rp[2] >= 8) {
                uint32_t icomp = ld32le(rp + 8);
                if (icomp < 4 || CPENC_HEADER_SIZE + (size_t)icomp > pln ||
                    cpenc_crc32(rp + CPENC_HEADER_SIZE + 1, tn) != ld32le(rp + CPENC_HEADER_SIZE + icomp - 4))
                    return -1;
            }
            rc = ref_decode(rp + CPENC_HEADER_SIZE + 1, tn, d, h->original_size);
        } else {
            uint8_t sbuf[20480];
            uint8_t *tok = (tn <= sizeof(sbuf)) ? sbuf : malloc(tn);
            if (!tok) return -2;
            size_t outl = tn;
            if (cpenc_decompress(rp, pln, tok, &outl) != 0 || outl != tn) {
                if (tok != sbuf) free(tok);
                return -1;
            }
            rc = ref_decode(tok, tn, d, h->original_size);
            if (tok != sbuf) free(tok);
        }
        if(rc != 0) return -1;
        *dl = h->original_size;
        return 0;
    }

    if(h->stride==CPENC_STRIDE_REF2){
        /* v2: columnar sub-streams.  Rebuild the v1 token stream and
         * hand it to the unchanged ref_decode. */
        if(sl < CPENC_HEADER_SIZE + REF2_HDR) return -1;
        if(*dl < h->original_size) return -1;
        const uint8_t *pl = s + CPENC_HEADER_SIZE;
        size_t pln = cpenc_payload_len(h);
        if(pln > (size_t)(sl - CPENC_HEADER_SIZE) || pln < REF2_HDR) return -1;
        uint32_t tn = (uint32_t)pl[0] | ((uint32_t)pl[1]<<8) |
                      ((uint32_t)pl[2]<<16) | ((uint32_t)pl[3]<<24);
        /* tn comes from the payload: bound it against the output it can
         * possibly produce before it becomes a malloc size. */
        if(!tn || tn > (size_t)h->original_size * 4 + 64) return -1;
        int rc = ref_decode2(pl, pln, tn, d, h->original_size);
        if(rc != 0) return rc;
        *dl = h->original_size;
        return 0;
    }

    if(h->stride==CPENC_STRIDE_RAW){
        if(h->original_size==0){*dl=0;return 0;}
        if(*dl<h->original_size) return -1;
        const uint8_t *rp = s+CPENC_HEADER_SIZE;
        int lag_idx = CPENC_LAG_NONE;
        if(h->version>=3){
            if(sl<CPENC_HEADER_SIZE+1+(size_t)h->original_size) return -1;
            lag_idx=*rp++;
        } else if((size_t)(sl-CPENC_HEADER_SIZE)<(size_t)h->original_size) return -1;
        memcpy(d,rp,h->original_size);
        if(lag_idx){
            for(size_t i=(size_t)lag_idx;i<h->original_size;i++) d[i]+=d[i-(size_t)lag_idx];
        }
        *dl=h->original_size;return 0;}

    int stride=(int)h->stride; if(stride<1||stride>8) return -1;
    size_t orig=h->original_size, gs=orig/(size_t)stride;
    if(*dl<orig) return -1;
    const uint8_t *p=s+CPENC_HEADER_SIZE, *edd=s+sl;
    int lag_idx = CPENC_LAG_NONE;
    if(h->version>=3){ if(p>=edd)return-1; lag_idx=*p++; }
    uint8_t orders[8];
    for(int g=0;g<stride;g++){if(p>=edd)return-1;orders[g]=*p++;}

    uint8_t *trans = (stride==1) ? d : malloc(orig);
    if(!trans) return -2;
    int fused[8] = {0};   /* groups whose un-delta the fused decoder already did */

    for(int g=0;g<stride;g++){
        if(p>=edd){if(stride>1)free(trans);return-1;}
        uint8_t tag=*p++;
        uint8_t *gp=trans+g*gs;

        if(tag==3){
            if(REMAIN(p,edd)<4){if(stride>1)free(trans);return-1;}
            uint32_t rl=(uint32_t)p[0]|((uint32_t)p[1]<<8)|((uint32_t)p[2]<<16)|((uint32_t)p[3]<<24);p+=4;
            if(rl!=gs||REMAIN(p,edd)<rl){if(stride>1)free(trans);return-1;}
            memcpy(gp,p,rl);p+=rl;
        }else if(tag==0){
            if(REMAIN(p,edd)<6){if(stride>1)free(trans);return-1;}
            uint32_t tgs=(uint32_t)p[0]|((uint32_t)p[1]<<8)|((uint32_t)p[2]<<16)|((uint32_t)p[3]<<24);p+=4;
            uint8_t val=*p++;p++;
            if(tgs!=gs){if(stride>1)free(trans);return-1;}
            memset(gp,val,gs);
        }else if(tag==1){
            if(REMAIN(p,edd)<6){if(stride>1)free(trans);return-1;}
            uint32_t tgs=(uint32_t)p[0]|((uint32_t)p[1]<<8)|((uint32_t)p[2]<<16)|((uint32_t)p[3]<<24);p+=4;
            uint8_t nz1=*p++;int nz=nz1+1;
            if(nz>256){if(stride>1)free(trans);return-1;}
            int nbits=1;while((1<<nbits)<nz&&nbits<HUFF_MAX)nbits++;
            uint8_t lut[256];
            for(int i=0;i<nz;i++){if(p>=edd){if(stride>1)free(trans);return-1;}lut[i]=*p++;}
            if(tgs!=gs){if(stride>1)free(trans);return-1;}
            /* Use fast 32-bit batch decode when nbits <= 8 */
            if(nbits <= 8){
                uint32_t mask = (uint32_t)((1 << nbits) - 1);
                uint64_t rbuf = 0; int rbc = 0;
                size_t i = 0;
#if defined(__aarch64__)
                /* NEON: 16 symbols per batch (16*nbits bits = 2*nbits whole
                 * bytes, so every batch starts byte-aligned).  Covers
                 * nz<=64, which is every LUT group in the reference set. */
                if (nz <= 64) {
                    uint8_t t64[64];
                    for (int k = 0; k < nz; k++) t64[k] = lut[k];
                    for (int k = nz; k < 64; k++) t64[k] = lut[0];
                    for (; i + 16 <= gs && REMAIN(p,edd) >= 17; i += 16) {
                        vst1q_u8(gp + i, ne_lut16(p, nbits, t64));
                        p += 2 * nbits;
                    }
                }
#endif
#if defined(__x86_64__) && defined(__AVX2__)
                /* AVX2: same 16-symbol batch contract as the NEON path, so
                 * the bounds, the 2*nbits stride and the scalar tail below
                 * are unchanged. */
                if (nz <= 64) {
                    uint8_t t64[64];
                    for (int k = 0; k < nz; k++) t64[k] = lut[k];
                    for (int k = nz; k < 64; k++) t64[k] = lut[0];
                    for (; i + 16 <= gs && REMAIN(p,edd) >= 17; i += 16) {
                        _mm_storeu_si128((__m128i *)(gp + i), avx2_lut16(p, nbits, t64));
                        p += 2 * nbits;
                    }
                }
#endif
                /* Process 4 bytes (32 bits) at a time where possible */
                for (; i + 4 <= gs; i += 4) {
                    /* Fill exactly the 4 symbols' worth of bits: the old
                     * nbits*4+8 target drifted one byte per group (each
                     * batch consumed nbits*4 but buffered nbits*4+8),
                     * corrupting every following group. */
                    while (rbc < nbits * 4 && p < edd) { rbuf |= (uint64_t)(*p++) << rbc; rbc += 8; }
                    uint8_t i0 = rbuf & mask; rbuf >>= nbits; rbc -= nbits;
                    uint8_t i1 = rbuf & mask; rbuf >>= nbits; rbc -= nbits;
                    uint8_t i2 = rbuf & mask; rbuf >>= nbits; rbc -= nbits;
                    uint8_t i3 = rbuf & mask; rbuf >>= nbits; rbc -= nbits;
                    gp[i]   = i0 < nz ? lut[i0] : lut[0];
                    gp[i+1] = i1 < nz ? lut[i1] : lut[0];
                    gp[i+2] = i2 < nz ? lut[i2] : lut[0];
                    gp[i+3] = i3 < nz ? lut[i3] : lut[0];
                }
                for (; i < gs; i++) {
                    while (rbc < nbits && p < edd) { rbuf |= (uint64_t)(*p++) << rbc; rbc += 8; }
                    uint8_t idx = rbuf & mask; rbuf >>= nbits; rbc -= nbits;
                    gp[i] = idx < nz ? lut[idx] : lut[0];
                }
            } else {
                /* nbits > 8: use original bit-by-bit loop */
                uint64_t rbuf=0;int rbc=0;
                for(size_t i=0;i<gs;i++){
                    while(rbc<nbits&&p<edd){rbuf|=(uint64_t)(*p++)<<rbc;rbc+=8;}
                    uint8_t idx=rbuf&((1<<nbits)-1);rbuf>>=nbits;rbc-=nbits;
                    gp[i]=idx<nz?lut[idx]:lut[0];
                }
            }
        }else if(tag==6){
            /* bit planes: [8 markers][per plane: 1 value byte | pn packed
             * bytes | 4-byte count + (gap LEB, byte)*] */
            if(REMAIN(p,edd)<8){if(stride>1)free(trans);return-1;}
            const uint8_t *mk=p; p+=8;
            size_t pn_bp=(gs+7)/8;
            memset(gp,0,gs);
            for(int b=0;b<8;b++){
                if(mk[b]==0){
                    if(p>=edd){if(stride>1)free(trans);return-1;}
                    if(*p++) for(size_t i2=0;i2<gs;i2++) gp[i2]|=(uint8_t)(1u<<b);
                }else if(mk[b]==1){
                    if(REMAIN(p,edd)<pn_bp){if(stride>1)free(trans);return-1;}
                    for(size_t i2=0;i2<gs;i2++)
                        if((p[i2>>3]>>(i2&7))&1) gp[i2]|=(uint8_t)(1u<<b);
                    p+=pn_bp;
                }else{
                    if(REMAIN(p,edd)<4){if(stride>1)free(trans);return-1;}
                    uint32_t nz=(uint32_t)p[0]|((uint32_t)p[1]<<8)|((uint32_t)p[2]<<16)|((uint32_t)p[3]<<24);p+=4;
                    uint32_t prev=0;
                    for(uint32_t k=0;k<nz;k++){
                        uint32_t g2=0,sh2=0;
                        for(;;){
                            if(p>=edd||sh2>=32){if(stride>1)free(trans);return-1;}
                            uint8_t bb=*p++;
                            g2|=(uint32_t)(bb&0x7F)<<sh2;
                            if(!(bb&0x80))break;
                            sh2+=7;
                        }
                        prev+=g2;
                        if(prev>=pn_bp||p>=edd){if(stride>1)free(trans);return-1;}
                        uint8_t v=*p++;
                        for(int j2=0;j2<8;j2++) if((v>>j2)&1){
                            size_t idx=(size_t)prev*8+j2;
                            if(idx<gs) gp[idx]|=(uint8_t)(1u<<b);
                        }
                    }
                    if(mk[b]==3) for(size_t i2=0;i2<gs;i2++) gp[i2]^=(uint8_t)(1u<<b);
                }
            }
        }else if(tag==5){
            /* const + exceptions: [val][nex][pos LEB128][values] */
            if(REMAIN(p,edd)<6){if(stride>1)free(trans);return-1;}
            uint16_t cval=(uint16_t)(p[0]|(p[1]<<8));p+=2;
            uint32_t nex=(uint32_t)p[0]|((uint32_t)p[1]<<8)|((uint32_t)p[2]<<16)|((uint32_t)p[3]<<24);p+=4;
            if(nex>gs){if(stride>1)free(trans);return-1;}
            memset(gp,cval,gs);
            uint32_t pos=0;
            for(uint32_t k=0;k<nex;k++){
                uint32_t gap=0,shift=0;
                for(;;){
                    if(p>=edd||shift>28){if(stride>1)free(trans);return-1;}
                    uint8_t b=*p++;
                    gap|=(uint32_t)(b&0x7F)<<shift;
                    if(!(b&0x80))break;
                    shift+=7;
                }
                pos = (k == 0) ? gap : (pos + 1 + gap);
                if(p>=edd||pos>=gs){if(stride>1)free(trans);return-1;}
                gp[pos]=*p++;
            }
        }else if(tag==4){
            /* RLE: decode runs and vals sub-blocks, alternate fill */
            if(p>=edd){if(stride>1)free(trans);return-1;}
            uint8_t st=*p++;
            size_t rb_cap = rle_max_run_bytes(gs);   /* encoded run bytes */
            uint32_t *runs_buf = malloc(rb_cap*sizeof(uint32_t));
            uint8_t *vals_buf = malloc(gs);
            uint8_t *scratch = malloc(gs);
            if(!runs_buf||!vals_buf||!scratch){free(runs_buf);free(vals_buf);free(scratch);if(stride>1)free(trans);return-1;}
            size_t nr=0,nv=0;
            if(st==0){
                if(REMAIN(p,edd)<6){free(runs_buf);free(vals_buf);free(scratch);if(stride>1)free(trans);return-1;}
                uint32_t tgs=(uint32_t)p[0]|((uint32_t)p[1]<<8)|((uint32_t)p[2]<<16)|((uint32_t)p[3]<<24);p+=4;
                uint8_t val=*p++;p++;
                if(tgs>rb_cap){free(runs_buf);free(vals_buf);free(scratch);if(stride>1)free(trans);return-1;}
                for(size_t k=0;k<tgs;k++)runs_buf[nr++]=(uint32_t)val;
            }else if(st==1){
                if(REMAIN(p,edd)<6){free(runs_buf);free(vals_buf);free(scratch);if(stride>1)free(trans);return-1;}
                uint32_t tgs=(uint32_t)p[0]|((uint32_t)p[1]<<8)|((uint32_t)p[2]<<16)|((uint32_t)p[3]<<24);p+=4;
                uint8_t nz1=*p++;int nz=nz1+1;
                uint8_t lut[256];for(int i=0;i<nz;i++){if(p>=edd){free(runs_buf);free(vals_buf);free(scratch);if(stride>1)free(trans);return-1;}lut[i]=*p++;}
                if(tgs>rb_cap){free(runs_buf);free(vals_buf);free(scratch);if(stride>1)free(trans);return-1;}
                int nbits=1;while((1<<nbits)<nz&&nbits<12)nbits++;
                uint64_t rbuf=0;int rbc=0;
                size_t i=0;
#if defined(__aarch64__)
                if (nbits <= 8 && nz <= 64) {
                    uint8_t t64[64], tmp[16];
                    for (int k = 0; k < nz; k++) t64[k] = lut[k];
                    for (int k = nz; k < 64; k++) t64[k] = lut[0];
                    for (; i + 16 <= tgs && REMAIN(p,edd) >= 17; i += 16) {
                        vst1q_u8(tmp, ne_lut16(p, nbits, t64));
                        for (int j = 0; j < 16; j++) runs_buf[nr++] = (uint32_t)tmp[j];
                        p += 2 * nbits;
                    }
                }
#endif
#if defined(__x86_64__) && defined(__AVX2__)
                if (nbits <= 8 && nz <= 64) {
                    uint8_t t64[64], tmp[16];
                    for (int k = 0; k < nz; k++) t64[k] = lut[k];
                    for (int k = nz; k < 64; k++) t64[k] = lut[0];
                    for (; i + 16 <= tgs && REMAIN(p,edd) >= 17; i += 16) {
                        _mm_storeu_si128((__m128i *)tmp, avx2_lut16(p, nbits, t64));
                        for (int j = 0; j < 16; j++) runs_buf[nr++] = (uint32_t)tmp[j];
                        p += 2 * nbits;
                    }
                }
#endif
                for(;i<tgs;i++){
                    while(rbc<nbits&&p<edd){rbuf|=(uint64_t)(*p++)<<rbc;rbc+=8;}
                    uint8_t idx=rbuf&((1<<nbits)-1);rbuf>>=nbits;rbc-=nbits;
                    runs_buf[nr++]=(uint32_t)(idx<nz?lut[idx]:lut[0]);
                }
            }else if(st==2){
                /* huffman sub-block: symbol count lives in the stream header */
                if(REMAIN(p,edd)<264){free(runs_buf);free(vals_buf);free(scratch);if(stride>1)free(trans);return-1;}
                uint32_t rn=(uint32_t)p[256]|((uint32_t)p[257]<<8)|((uint32_t)p[258]<<16)|((uint32_t)p[259]<<24);
                /* Two different bounds: rn counts entries in runs_buf (sized
                 * rb_cap) and bytes written into scratch (sized gs).  For a
                 * small group rb_cap is the larger of the two — its +8 slack
                 * dominates — so checking only rb_cap let h_dec write past
                 * scratch. */
                if(rn>rb_cap||rn>gs){free(runs_buf);free(vals_buf);free(scratch);if(stride>1)free(trans);return-1;}
                if(h_dec(&p,edd,scratch,rn)<0){free(runs_buf);free(vals_buf);free(scratch);if(stride>1)free(trans);return-1;}
                for(size_t k=0;k<rn;k++)runs_buf[nr++]=(uint32_t)scratch[k];
            }else if(st==3){
                if(REMAIN(p,edd)<4){free(runs_buf);free(vals_buf);free(scratch);if(stride>1)free(trans);return-1;}
                uint32_t rl=(uint32_t)p[0]|((uint32_t)p[1]<<8)|((uint32_t)p[2]<<16)|((uint32_t)p[3]<<24);p+=4;
                if(rl>rb_cap||REMAIN(p,edd)<rl){free(runs_buf);free(vals_buf);free(scratch);if(stride>1)free(trans);return-1;}
                for(size_t k=0;k<rl;k++)runs_buf[nr++]=(uint32_t)p[k];
                p+=rl;
            }else if(st==4){
                uint32_t tlen=0;
                /* Capacity is scratch's gs, not rb_cap: the two differ for
                 * small groups, and ASan caught the memset in sub5_decode
                 * writing two bytes past a 4-byte scratch. */
                if(sub5_decode(&p,edd,scratch,gs,&tlen)!=0){free(runs_buf);free(vals_buf);free(scratch);if(stride>1)free(trans);return-1;}
                if(tlen>rb_cap){free(runs_buf);free(vals_buf);free(scratch);if(stride>1)free(trans);return-1;}
                for(size_t k=0;k<tlen;k++)runs_buf[nr++]=(uint32_t)scratch[k];
            }
            /* vals sub-block */

            if(p>=edd){free(runs_buf);free(vals_buf);free(scratch);if(stride>1)free(trans);return-1;}
            st=*p++;

            if(st==0){
                if(REMAIN(p,edd)<6){free(runs_buf);free(vals_buf);free(scratch);if(stride>1)free(trans);return-1;}
                uint32_t tgs=(uint32_t)p[0]|((uint32_t)p[1]<<8)|((uint32_t)p[2]<<16)|((uint32_t)p[3]<<24);p+=4;
                uint8_t val=*p++;p++;
                if(tgs>gs){free(runs_buf);free(vals_buf);free(scratch);if(stride>1)free(trans);return-1;}
                for(size_t k=0;k<tgs;k++)vals_buf[nv++]=(uint8_t)val;
            }else if(st==1){
                if(REMAIN(p,edd)<6){free(runs_buf);free(vals_buf);free(scratch);if(stride>1)free(trans);return-1;}
                uint32_t tgs=(uint32_t)p[0]|((uint32_t)p[1]<<8)|((uint32_t)p[2]<<16)|((uint32_t)p[3]<<24);p+=4;
                uint8_t nz1=*p++;int nz=nz1+1;
                uint8_t lut[256];for(int i=0;i<nz;i++){if(p>=edd){free(runs_buf);free(vals_buf);free(scratch);if(stride>1)free(trans);return-1;}lut[i]=*p++;}
                if(tgs>gs){free(runs_buf);free(vals_buf);free(scratch);if(stride>1)free(trans);return-1;}
                int nbits=1;while((1<<nbits)<nz&&nbits<12)nbits++;
                uint64_t rbuf=0;int rbc=0;
                size_t i=0;
#if defined(__aarch64__)
                if (nbits <= 8 && nz <= 64) {
                    uint8_t t64[64];
                    for (int k = 0; k < nz; k++) t64[k] = lut[k];
                    for (int k = nz; k < 64; k++) t64[k] = lut[0];
                    for (; i + 16 <= tgs && REMAIN(p,edd) >= 17; i += 16) {
                        vst1q_u8(vals_buf + nv, ne_lut16(p, nbits, t64));
                        nv += 16;
                        p += 2 * nbits;
                    }
                }
#endif
#if defined(__x86_64__) && defined(__AVX2__)
                if (nbits <= 8 && nz <= 64) {
                    uint8_t t64[64];
                    for (int k = 0; k < nz; k++) t64[k] = lut[k];
                    for (int k = nz; k < 64; k++) t64[k] = lut[0];
                    for (; i + 16 <= tgs && REMAIN(p,edd) >= 17; i += 16) {
                        _mm_storeu_si128((__m128i *)(vals_buf + nv), avx2_lut16(p, nbits, t64));
                        nv += 16;
                        p += 2 * nbits;
                    }
                }
#endif
                for(;i<tgs;i++){
                    while(rbc<nbits&&p<edd){rbuf|=(uint64_t)(*p++)<<rbc;rbc+=8;}
                    uint8_t idx=rbuf&((1<<nbits)-1);rbuf>>=nbits;rbc-=nbits;
                    vals_buf[nv++]=(uint8_t)(idx<nz?lut[idx]:lut[0]);
                }
            }else if(st==2){
                if(REMAIN(p,edd)<264){free(runs_buf);free(vals_buf);free(scratch);if(stride>1)free(trans);return-1;}
                uint32_t rn=(uint32_t)p[256]|((uint32_t)p[257]<<8)|((uint32_t)p[258]<<16)|((uint32_t)p[259]<<24);
                if(rn>gs){free(runs_buf);free(vals_buf);free(scratch);if(stride>1)free(trans);return-1;}
                if(h_dec(&p,edd,vals_buf,rn)<0){free(runs_buf);free(vals_buf);free(scratch);if(stride>1)free(trans);return-1;}
                nv=rn;
            }else if(st==3){
                if(REMAIN(p,edd)<4){free(runs_buf);free(vals_buf);free(scratch);if(stride>1)free(trans);return-1;}
                uint32_t rl=(uint32_t)p[0]|((uint32_t)p[1]<<8)|((uint32_t)p[2]<<16)|((uint32_t)p[3]<<24);p+=4;
                if(rl>gs||REMAIN(p,edd)<rl){free(runs_buf);free(vals_buf);free(scratch);if(stride>1)free(trans);return-1;}
                memcpy(vals_buf,p,rl);nv=rl;p+=rl;
            }else if(st==4){
                uint32_t tlen=0;
                if(sub5_decode(&p,edd,vals_buf,gs,&tlen)!=0){free(runs_buf);free(vals_buf);free(scratch);if(stride>1)free(trans);return-1;}
                nv=tlen;
            }
            /* alternate fill: run zeros, then value */
            size_t di=0,ri=0,vi=0;
            while(di<gs){
                /* decode one LEB128 run length */
                uint32_t r=0,shift=0;

                for(;;){
                    if(ri>=nr){free(runs_buf);free(vals_buf);free(scratch);if(stride>1)free(trans);return-1;}
                    uint8_t b=(uint8_t)runs_buf[ri++];
                    if(b<255){r=(uint32_t)b;break;}
                    r=255;
                    /* escape: remainder in LEB128 — accumulate with + (r is
                     * preset 255 whose bits are all set; |= would no-op) */
                    for(;;){
                        if(ri>=nr||shift>28){free(runs_buf);free(vals_buf);free(scratch);if(stride>1)free(trans);return-1;}
                        uint8_t c2=(uint8_t)runs_buf[ri++];
                        r+=(uint32_t)(c2&0x7F)<<shift;
                        if(!(c2&0x80))break;
                        shift+=7;
                    }
                    break;
                }
                if(r>gs-di)r=(uint32_t)(gs-di);
                memset(gp+di,0,r);di+=r;
                if(di<gs){
                    if(vi>=nv){free(runs_buf);free(vals_buf);free(scratch);if(stride>1)free(trans);return-1;}
                    gp[di++]=vals_buf[vi++];
                }
            }
            free(runs_buf);free(vals_buf);free(scratch);
        }else{
            int hrc;
            /* The encoder picks h_enc_seg for any group of 1MiB or more,
             * whatever its orders/lag are, so this test has to come first.
             * With the fused test in front, a single group (stride 1) at
             * order 1 and lag 0 went to h_dec_p, which read a segmented
             * stream as a classical table: usually a decode error, but when
             * the misread length came out zero it returned success with an
             * empty output, and the hex wrapper above turned that into
             * "0 bytes decompressed, no error" — silent whole-block loss.
             * h_dec_seg is not fused, so the dd() at the end of the group
             * loop applies the un-delta as usual. */
            if(huff_segmented(gs))   hrc = h_dec_seg(&p,edd,gp,gs);
            else if(huff_can_fuse(gs, stride, orders[g], lag_idx)){
                hrc = h_dec_p(&p,edd,gp,gs,1);       /* fused prefix sum */
                fused[g] = 1;
            }
            else                     hrc = h_dec(&p,edd,gp,gs);
            if(hrc<0){if(stride>1)free(trans);return-1;}
        }
    }
    /* v2: read the stride remainder tail bytes (never delta-coded) */
    if (h->version >= 2) {
        size_t gend = gs * (size_t)stride;
        if (orig > gend) {
            size_t rem = orig - gend;
            if (REMAIN(p,edd) < rem) { if (stride > 1) free(trans); return -1; }
            memcpy(trans + gend, p, rem);
            p += rem;
        }
    }
    /* Un-delta each group.  A group decoded through the fused prefix-sum
     * decoder (h_dec_p) already has the un-delta folded into its output,
     * so un-deltaing it here a second time corrupts the block — the
     * stride=1/order=1/Huffman case.  h_dec_p is only reached when
     * stride==1, so the fused group is group 0. */
    for(int g=0;g<stride;g++)
        if(!fused[g]) dd(trans+g*gs,gs,orders[g]);
    if(stride>1){ur(trans,d,orig,stride);free(trans);}
    /* v3: undo lag-delta (applied pre-transpose on the raw byte order) */
    if(lag_idx){
        for(size_t i=(size_t)lag_idx;i<orig;i++) d[i]+=d[i-(size_t)lag_idx];
    }
    *dl=orig; return 0;
}

int cpenc_compress(const void *sv, size_t sl, void *dv, size_t *dl, int mo) {
    return cpenc_compress_ex(sv, sl, dv, dl, mo, 0);
}
int cpenc_compress_ex(const void *sv, size_t sl, void *dv, size_t *dl, int mo,
                      unsigned flags) {
    int save = t_enc_ra;
    if (flags & CPENC_F_SUBSEG) {
        t_enc_ra = 0;
        int rc = cpenc_compress_impl(sv, sl, dv, dl, mo, 1, 0);
        t_enc_ra = save;
        return rc;
    }
    t_enc_ra = (flags & CPENC_F_RANDOM_ACCESS) ? 1 : 0;
    int rc = cpenc_compress_impl(sv, sl, dv, dl, mo, 0, 0);
    t_enc_ra = save;
    return rc;
}
