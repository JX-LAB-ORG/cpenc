#ifndef CPENC_H
#define CPENC_H
#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ─── CPEnc block header (12 + stride bytes + optional CRC) ──── */
#define CPENC_MAGIC   0x4350   /* 'CP' */
#define CPENC_VERSION 11       /* what each version added:
                                * v2: stride remainder bytes in stream;
                                * v3: 1 lag byte before orders (lag delta);
                                * v4: stride 0xFE = hex-ascii to binary layer;
                                * v5: stride 0xFD = internal segmentation;
                                * v6: stride 0xFC = BWT layer and 0xFB/0xFA =
                                *     reference layers (repeats);
                                * v7: stride 0xF9 = BWT with stored LF anchors
                                *     and RLE2; 0xFC still decodes;
                                * v8: a 4-byte CRC32 trailer (little-endian)
                                *     follows the stride payload.  The CRC is
                                *     over the ORIGINAL (pre-compression) bytes
                                *     this block reconstructs; compressed_size
                                *     includes the trailer.  Every nested block
                                *     carries its own.  A v8 block with a
                                *     missing or mismatched CRC is refused.
                                *     v1-v7 blocks have no trailer and decode
                                *     without verification;
                                * v10: stride 0xF7 = 3D Morton octree
                                *     context-bucket model (MTF+RLE0, range
                                *     coded);
                                * v11: stride 0xF6 = Kraken-Lite (3-Rep LZ,
                                *     sub-log2 offsets, 4-way Huffman),
                                *     0xFD adaptive coalesced segments,
                                *     0xF5 immutable base + append-only range
                                *     patches; BWT/REF/OCT decoders removed. */
#define CPENC_STRIDE_RAW 0xFF  /* RAW passthrough stride */
#define CPENC_STRIDE_HEX 0xFE  /* hex-ascii text: 2:1 to binary + sep table */
#define CPENC_STRIDE_SEG 0xFD  /* segmented: per-segment lag+stride */
#define CPENC_STRIDE_REF2 0xFA /* reference layer v2: the token stream split
                                 * into columnar sub-streams, one compressor
                                 * model each (source-code win) */
#define CPENC_STRIDE_KL    0xF6  /* v11: Kraken-Lite (3-Rep LZ + sub-log2 off +
                                * 4-way branchless 11-bit Huffman).  Zero
                                * hash/context table in decoder. */
/* Reference layer: run it when this fraction of spread 16-byte windows
 * repeat, even if the head sample looked unmatchable. */
#define REF_DUP_MIN 0.10
#define CPENC_LAG_NONE 0
#define CPENC_SEG_SIZE  (512u << 10)  /* default content-isolation granularity (cpenc_set_segment_size
                                      * changes it per process): 64KB segments spent ~35% of a
                                      * structured table on per-segment tables */
#define CPENC_SEG_MIN   (1u << 20)    /* block must be >= 1MB to segment */
#define CPENC_LAG_MIN  16
#define CPENC_LAG_MAX  255      /* lag byte stores the lag itself */
#define CPENC_STRIDE_PATCH 0xF5 /* v11: immutable base block + append-only derived patches */

typedef struct {
    uint16_t magic;           /* 0x4350 */
    uint8_t  version;         /* 1 */
    uint8_t  stride;          /* 1/2/4/8 or 0xFF = RAW */
    uint32_t original_size;
    uint32_t compressed_size; /* total after header, including per-group tANS
                               * tables and, for v8, the 4-byte CRC trailer */
} CPEncHeader;
#define CPENC_HEADER_SIZE 12
/* After the 12-byte header, there are 'stride' uint8_t order values.
 * A v8 block ends with a 4-byte little-endian CRC32 of the reconstructed
 * original bytes; it lies at header + compressed_size - 4. */

/* ─── Public API ──────────────────────────────────────────────── */

/* Compress src_len bytes from src into dst.
 *
 * Buffer contract: `*dst_len` is the capacity on input, and it must be at
 * least cpenc_max_compressed_size(src_len).  That bound is what the encoder
 * is written against; a smaller buffer is refused with -1 even when the
 * stream that would eventually be produced fits, because the encoder builds
 * and measures candidate layouts (stride, delta, BWT, reference, hex) before
 * it picks one, and those need the worst-case room.  "Exactly as large as
 * the last output for this input" is therefore not a valid size.
 *
 * dst_len: [in] capacity, [out] compressed size on success.
 * max_order: 0-4, smaller = faster but lower ratio. Tier1 uses 2, Tier2 uses 4.
 * Returns 0 on success, -1 if the buffer is below the contract or the result
 * does not fit, -2 if src_len exceeds what one block can describe
 * (0xFFFFFFFF). */
int cpenc_compress(const void *src, size_t src_len,
                   void *dst, size_t *dst_len,
                   int max_order);

/* Compress with a policy flag.  cpenc_compress() is this with flags = 0.
 *
 * CPENC_F_RANDOM_ACCESS: the caller will serve partial reads, so the block
 * must stay decodable piecewise.  A block of 1 MB and up is split into
 * segments anyway, but a whole-block match candidate can still beat that
 * split and replace it with one stream — which has no interior entry point,
 * so a 4 KiB read costs the whole block.  With this flag the segmented
 * layout is kept whenever it exists, and the block pays a little ratio
 * instead of losing random access (measured on a 32 MB ELF: whole-block
 * candidates win on some blocks, and those are exactly the ones that read
 * back at 56 ms per 4 KiB).
 *
 * The flag applies to the top-level block only; the nested calls that
 * compress its segments must not re-enter it. */
#define CPENC_F_RANDOM_ACCESS  0x1u
#define CPENC_F_SUBSEG         0x2u
int cpenc_compress_ex(const void *src, size_t src_len,
                      void *dst, size_t *dst_len,
                      int max_order, unsigned flags);

/* Encoder policy: target size of the independent sub-blocks a large block is
 * split into.  0 = built-in default (CPENC_SEG_SIZE, 512 KiB).  Accepted
 * range: 4 KiB .. CPENC_SEG_SIZE, rounded down to a power of two; values
 * outside the range are clamped to the nearest end.  Returns the value
 * actually in effect.
 *
 * The knob only turns down.  Measured on 8 MiB blocks, going below the
 * default is a straight trade of ratio for random-read latency — 256 KiB
 * halves a one-segment decode and costs 0.7% (records) to 4.5% (text);
 * above the default nothing improves, because segments then get segmented
 * again by the 2x rule (512KB -> 1MB made a one-segment decode 2.3x slower
 * with an identical ratio).
 *
 * Decoders do not need this: every sub-block carries its own header, so a
 * container written with any segment size is readable by any build.
 *
 * Precedence when an encoder picks the size: CPENC_CHUNK (the benchmark
 * tuning hook — a value >= 4096, top-level blocks only) overrides
 * cpenc_set_segment_size(), which overrides the default.  The setting is
 * process-wide policy: set it before compressing, not concurrently with a
 * compress call.  It is a pure function of the configuration and the input,
 * never of CPENC_THREADS, which is what keeps the output byte-identical at
 * any thread count. */
size_t cpenc_set_segment_size(size_t bytes);
size_t cpenc_segment_size(void);

/* Decompress src_len bytes from src into dst.
 *
 * dst must have room for the whole original block: a decode is not
 * incremental, and the size in the stream's header is what the caller has to
 * have believed when it sized the buffer.
 *
 * dst_len: [in] size of dst buffer, [out] actual decompressed size.
 * Returns 0 on success, -1 if dst is too small or the stream is corrupt or
 * not self-consistent, -2 if an internal allocation failed. */
int cpenc_decompress(const void *src, size_t src_len,
                     void *dst, size_t *dst_len);

/* Decode only the part of a block that covers [off, off+len).
 *
 * A SEG block (stride 0xFD) is a run of independently decodable sub-blocks —
 * each has its own header, delta chain and tables — so this decodes just the
 * segments the range touches and the caller pays for the segment rather than
 * the block (measured: 6.2 ms vs 116.7 ms for a 4 KiB read of an 8 MiB text
 * block).  Every other encoding is a single stream with no interior entry
 * point, so it is decoded whole and the range copied out.
 *
 * Each segment's own v8 CRC is verified as it is decoded, so slicing keeps
 * the integrity check at the granularity actually read; a whole-block CRC is
 * only checked by cpenc_decompress(), which reads every byte.
 *
 * `orig_len` is the block's real decoded size, which the caller has (the
 * container's block table) but the stream does not always state: the HEX
 * layer records the FOLDED length in its header, so a hex-wrapped block is
 * decoded whole into an `orig_len` buffer rather than trusted to be SEG.
 *
 * Returns 0 on success, -1 on a bad range, a corrupt stream or allocation
 * failure.  A zero-length range is a no-op and succeeds even at
 * off == orig_len (there is nothing to read and nothing to check); a
 * non-empty range that starts at the end is out of bounds and returns -1. */
int cpenc_decompress_range(const void *src, size_t src_len,
                           void *dst, size_t dst_cap,
                           size_t orig_len, size_t off, size_t len);

/* Quick estimate of max compressed size needed (worst case). */
size_t cpenc_max_compressed_size(size_t src_len);

/* CRC-32 (IEEE) of a buffer — the same function the v8 trailer uses.  Exposed
 * so a caller that builds a block by hand (libcfs does, for RAW payloads it
 * already has in memory) can produce a valid v8 block instead of a header
 * that claims v8 and carries no checksum. */
uint32_t cpenc_crc32(const void *p, size_t n);

/* ─── Incremental CRC-32 (slice patching) ───────────────────────────────
 * CRC-32 is affine, so for two equal-length messages C(a XOR b) =
 * C(a) XOR C(b) XOR C(0^n).  Replacing a slice [off, off+len) of a stored
 * block changes it by a delta that is zero everywhere else, which means the
 * block's whole-block CRC can be updated from the old CRC, the delta and
 * three zero-run CRCs — O(len + log total), with no whole-block read.
 *
 * cpenc_crc32_combine(crc1, crc2, len2) returns the CRC of buf1||buf2 given
 * the CRCs of the two parts and the length of the second (zlib's
 * crc32_combine semantics).
 *
 * cpenc_crc32_patch() takes the block's current CRC in *out, the old and new
 * bytes of the changed slice, and where that slice sits in a `total`-byte
 * block, and stores the block's new CRC.  Returns 0, or -1 on a bad range or
 * allocation failure (in which case *out is untouched). */
uint32_t cpenc_crc32_combine(uint32_t crc1, uint32_t crc2, size_t len2);
int      cpenc_crc32_patch(uint32_t crc, uint32_t *out,
                           const void *oldp, const void *newp,
                           size_t len, uint64_t off, uint64_t total);


/* Append a derived byte-range patch onto an existing compressed block without
 * decompressing or re-encoding the immutable base block.
 * On the 1st edit, wraps the base block into CPENC_STRIDE_PATCH (0xF5);
 * subsequent edits are pure O(1) tail appends (12 + len bytes, per-entry CRC32).
 * Returns 0 on success, -1 on invalid args / insufficient cap. */
int cpenc_patch_append(void *buf, size_t *blen, size_t cap,
                       size_t off, const void *data, size_t len);

/* Inspect patch metadata on a compressed block (returns 0 even on non-PATCH blocks,
 * with n_patches=0, patch_bytes=0, base_bytes=blen). */
int cpenc_patch_info(const void *buf, size_t blen,
                     uint32_t *n_patches, size_t *patch_bytes, size_t *base_bytes);


/* Optional external parallel-for hook (e.g. libood ood_cpu_parallel_for).
 * Keeps cpenc 100% dependency-free while eliminating per-block pthread_create. */
typedef void (*cpenc_par_fn)(size_t idx, void *ctx);
typedef void (*cpenc_par_for_fn)(size_t n_tasks, cpenc_par_fn fn, void *ctx, void *user);
void cpenc_set_parallel_hook(cpenc_par_for_fn par_for, void *user);

/* Optional external allocator hook (e.g. libood ood_arena / 2 MiB THP pool).
 * When unset, large scratch allocations (>= 256 KiB) use mmap + MADV_HUGEPAGE
 * so libood_engine.so automatically intercepts and backs them with 2 MiB THP. */
typedef void *(*cpenc_alloc_fn)(size_t bytes, void *user);
typedef void  (*cpenc_free_fn)(void *ptr, size_t bytes, void *user);
void cpenc_set_alloc_hook(cpenc_alloc_fn alloc_fn, cpenc_free_fn free_fn, void *user);

/* Release the calling thread's cached TLS scratch buffers (also released
 * automatically on thread exit). */
void cpenc_scratch_trim(void);


#ifdef __cplusplus
}
#endif
#endif /* CPENC_H */
