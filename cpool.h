#ifndef CPOOL_H
#define CPOOL_H
#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ─── Opaque handle ────────────────────────────────────────── */
typedef uint64_t CHandle;

/* ─── Configuration ────────────────────────────────────────── */
/* Mode flags: 0 (default) = compress + evict (linked mode).
 *   CPOOL_NO_COMPRESS : store blocks raw (swap-only mode)
 *   CPOOL_NO_EVICT    : RAM-only (compression-only mode, no disk spill) */
#define CPOOL_NO_COMPRESS (1u << 0)
#define CPOOL_NO_EVICT    (1u << 1)

/* Optional OOD-compatible allocator & async EU offload hooks (zero libood header dep). */
typedef void *(*cpool_alloc_fn)(size_t bytes, void *user);
typedef void  (*cpool_free_fn)(void *ptr, size_t bytes, void *user);
typedef int   (*cpool_async_spawn_fn)(void (*fn)(void *arg), void *arg, void *user);
typedef void  (*cpool_async_drain_fn)(void *user);

typedef struct {
    size_t warm_limit;            /* max compressed RAM bytes (2 MiB THP mmap-backed) */
    const char *file_path;        /* disk backing file (NULL=RAM only) */
    size_t file_limit;            /* max disk bytes, 0=unlimited */
    int    compress_cores[8];     /* CPU affinity for compress workers */
    int    n_compress_cores;      /* 0=no pinning */
    int    batch_flush_size;      /* bytes to batch before disk flush */
    unsigned flags;               /* CPOOL_NO_* bits; 0 = linked mode */

    /* Optional custom backing backend (e.g. a cfs partition).
     * When backend_open is set, file_path is ignored. */
    int  (*backend_open)(void **ctx, uint64_t limit);
    int  (*backend_write)(void *ctx, const void *data, size_t sz, uint64_t off);
    int  (*backend_read)(void *ctx, void *data, size_t sz, uint64_t off);
    void (*backend_close)(void *ctx);

    /* ── OOD Large Cache extensions (all optional, 0/NULL = legacy mode) ── */
    size_t               hot_limit;    /* Tier 0 uncompressed hot RAM cache bytes (0=immediate compress) */
    cpool_alloc_fn       alloc_fn;     /* optional arena/THP allocator (e.g. libood ood_arena) */
    cpool_free_fn        free_fn;      /* matching free function */
    void                *alloc_user;
    cpool_async_spawn_fn async_spawn;  /* optional idle-EU offload (e.g. ood_cpu_try_spawn_eu) */
    cpool_async_drain_fn async_drain;  /* optional drain barrier (e.g. ood_cpu_wait_eu) */
    void                *async_user;
} CPoolConfig;

/* ─── Opaque pool handle ───────────────────────────────────── */
typedef struct CPool CPool;

/* ─── Lifecycle ────────────────────────────────────────────── */
CPool *cpool_create(const CPoolConfig *cfg);
void   cpool_destroy(CPool *pool);

/* ─── Alloc / Free ─────────────────────────────────────────── */
CHandle cpool_alloc(CPool *pool, size_t size);
void    cpool_free(CPool *pool, CHandle h);

/* ─── Access / Release (read / write temporary buffer) ─────── */
void  *cpool_access(CPool *pool, CHandle h);
void   cpool_release(CPool *pool, CHandle h);

/* ─── OOD Large Cache Sub-Block & Prefetch APIs ────────────── */
/* Read [off, off+len) directly from Tier 0 hot cache or via cpenc_decompress_range. */
int  cpool_read_range(CPool *pool, CHandle h, size_t off, void *dst, size_t len);

/* Write [off, off+len) into Tier 0 hot cache or O(1) CPENC_STRIDE_PATCH (0xF5) in Tier 1. */
int  cpool_write_patch(CPool *pool, CHandle h, size_t off, const void *src, size_t len);

/* Warm a Tier 1/2 block into Tier 0 hot cache (async via OOD EU if configured). */
int  cpool_prefetch(CPool *pool, CHandle h);

/* Drain async OOD tasks and demote dirty Tier 0 hot blocks to Tier 1. */
void cpool_flush(CPool *pool);

/* ─── Hint (optional) ──────────────────────────────────────── */
void   cpool_hint_cold(CPool *pool, CHandle h);

/* ─── Statistics ───────────────────────────────────────────── */
typedef struct {
    size_t   warm_used;           /* compressed bytes in RAM */
    size_t   warm_uncompressed;   /* equivalent uncompressed */
    size_t   file_used;           /* bytes on disk */
    size_t   file_uncompressed;
    float    compress_ratio;      /* overall */
    uint64_t compress_count;
    uint64_t decompress_count;
    uint64_t file_write_bytes;
    uint64_t file_read_bytes;
    /* OOD Large Cache stats */
    size_t   hot_used;            /* uncompressed bytes resident in Tier 0 hot cache */
    uint64_t hot_hits;            /* Tier 0 fast-path hits */
    uint64_t hot_misses;          /* Tier 1/2 decompress misses */
    uint64_t patch_count;         /* O(1) 0xF5 patch appends */
    uint64_t async_offloads;      /* tasks offloaded to OOD async EU */
} CPoolStats;
void cpool_stats(CPool *pool, CPoolStats *out);

/* ─── Internals (for test/debug) ───────────────────────────── */
size_t cpool_warm_free(const CPool *pool);

#ifdef __cplusplus
}
#endif
#endif /* CPOOL_H */
