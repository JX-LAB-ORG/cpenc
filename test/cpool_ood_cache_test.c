#include "../cpool.h"
#include "../cpenc.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stdatomic.h>

static int failed = 0;
#define CHK(c, m) do { if (!(c)) { failed++; fprintf(stderr, "  FAIL: %s\n", m); } else { fprintf(stderr, "  OK %s\n", m); } } while (0)

static atomic_size_t g_hook_allocs = 0;
static atomic_size_t g_hook_frees  = 0;
static atomic_size_t g_hook_bytes  = 0;

static void *test_alloc(size_t sz, void *u) {
    (void)u;
    atomic_fetch_add(&g_hook_allocs, 1);
    atomic_fetch_add(&g_hook_bytes, sz);
    return malloc(sz);
}
static void test_free(void *p, size_t sz, void *u) {
    (void)u; (void)sz;
    atomic_fetch_add(&g_hook_frees, 1);
    free(p);
}

static atomic_int g_async_calls = 0;
static int test_async_spawn(void (*fn)(void *), void *arg, void *u) {
    (void)u;
    atomic_fetch_add(&g_async_calls, 1);
    fn(arg); /* deterministic inline execution for unit test */
    return 0;
}
static void test_async_drain(void *u) { (void)u; }

int main(void) {
    /* 1. Custom OOD allocator hook + Tier 0 hot cache + LRU demotion */
    cpenc_set_alloc_hook(test_alloc, test_free, NULL);
    CPoolConfig cfg = {
        .warm_limit  = 8 * 1024 * 1024,
        .hot_limit   = 512 * 1024, /* 512 KiB Tier 0 hot cache */
        .flags       = CPOOL_NO_EVICT,
        .alloc_fn    = test_alloc,
        .free_fn     = test_free,
        .async_spawn = test_async_spawn,
        .async_drain = test_async_drain,
    };
    CPool *p = cpool_create(&cfg);
    CHK(p != NULL, "create OOD large-cache cpool");
    if (!p) return 1;

    /* Alloc 4 blocks x 256 KiB = 1 MiB > 512 KiB hot_limit -> forces LRU demote to Tier 1 */
    const size_t BS = 256 * 1024;
    CHandle hs[4];
    uint8_t *ref[4];
    for (int k = 0; k < 4; k++) {
        hs[k] = cpool_alloc(p, BS);
        ref[k] = malloc(BS);
        for (size_t i = 0; i < BS; i++)
            ref[k][i] = (uint8_t)((i * (k + 3) + (i >> 8) * 17) & 0xFF);
        void *buf = cpool_access(p, hs[k]);
        CHK(buf != NULL, "access new 256K block");
        memcpy(buf, ref[k], BS);
        cpool_release(p, hs[k]);
    }

    CPoolStats st;
    cpool_stats(p, &st);
    CHK(st.hot_used <= cfg.hot_limit, "hot_used respects hot_limit after LRU demote");
    CHK(st.warm_used > 0 && st.compress_count >= 2, "cold blocks demoted & compressed to Tier 1");

    /* 2. Tier 0 fast-path hot hit on block 3 (most recent) */
    uint64_t hits_before = st.hot_hits;
    uint64_t decomps_before = st.decompress_count;
    void *h3 = cpool_access(p, hs[3]);
    CHK(h3 && memcmp(h3, ref[3], BS) == 0, "Tier 0 hot block bit-exact");
    cpool_release(p, hs[3]);
    cpool_stats(p, &st);
    CHK(st.hot_hits > hits_before && st.decompress_count == decomps_before,
        "Tier 0 hit performs zero decompression");

    /* 3. Fast sub-block range read on Tier 1 compressed block 0 */
    uint8_t rbuf[4096];
    CHK(cpool_read_range(p, hs[0], 65536 + 123, rbuf, sizeof(rbuf)) == 0 &&
        memcmp(rbuf, ref[0] + 65536 + 123, sizeof(rbuf)) == 0,
        "cpool_read_range on Tier 1 compressed block bit-exact");

    /* 4. O(1) 0xF5 PATCH write on Tier 1 compressed block 0 */
    uint8_t patch_data[64];
    for (int i = 0; i < 64; i++) patch_data[i] = (uint8_t)(0xE0 ^ i);
    for (int iter = 0; iter < 8; iter++) {
        size_t off = (size_t)iter * 10000 + 77;
        CHK(cpool_write_patch(p, hs[0], off, patch_data, sizeof(patch_data)) == 0,
            "cpool_write_patch Tier 1 O(1) append");
        memcpy(ref[0] + off, patch_data, sizeof(patch_data));
    }
    cpool_stats(p, &st);
    CHK(st.patch_count >= 8, "patch_count incremented on Tier 1 0xF5 appends");

    /* Verify patched bytes via both range read and full access */
    CHK(cpool_read_range(p, hs[0], 3 * 10000 + 77, rbuf, 64) == 0 &&
        memcmp(rbuf, patch_data, 64) == 0,
        "cpool_read_range sees 0xF5 patched bytes");

    /* 5. Async prefetch + hint_cold + flush */
    CHK(cpool_prefetch(p, hs[1]) == 0, "cpool_prefetch via async_spawn");
    cpool_hint_cold(p, hs[3]);
    cpool_flush(p);
    cpool_stats(p, &st);
    CHK(st.hot_used == 0, "cpool_flush drains Tier 0 hot cache to Tier 1");
    CHK(atomic_load(&g_async_calls) >= 2, "OOD async_spawn invoked for prefetch & hint_cold");

    /* Final full bit-exact check on all 4 blocks */
    int all_ok = 1;
    for (int k = 0; k < 4; k++) {
        void *v = cpool_access(p, hs[k]);
        if (!v || memcmp(v, ref[k], BS) != 0) all_ok = 0;
        cpool_release(p, hs[k]);
        free(ref[k]);
        cpool_free(p, hs[k]);
    }
    CHK(all_ok, "all 4 blocks 100% bit-exact after hot/warm/patch/prefetch/flush");

    cpool_destroy(p);
    cpenc_scratch_trim();
    cpenc_set_alloc_hook(NULL, NULL, NULL);

    CHK(atomic_load(&g_hook_allocs) > 0 && atomic_load(&g_hook_allocs) == atomic_load(&g_hook_frees),
        "alloc_hook balanced (0 leaks)");

    fprintf(stderr, "=== cpool_ood_cache_test: %d failure(s) (allocs=%zu, frees=%zu) ===\n",
            failed, atomic_load(&g_hook_allocs), atomic_load(&g_hook_frees));
    return failed ? 1 : 0;
}
