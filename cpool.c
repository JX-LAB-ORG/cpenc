#include "cpool.h"
#include "cpenc.h"
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <fcntl.h>
#include <unistd.h>
#if defined(__linux__)
#include <sys/mman.h>
#endif

#define MAX_BLOCKS    4096
#define HANDLE_SHIFT   12
#define HANDLE_MASK    ((1ULL << HANDLE_SHIFT) - 1)

typedef struct {
    uint64_t id;
    size_t   original_size;
    uint8_t  tier;         /* 0=hot(uncompressed RAM), 1=warm(compressed RAM), 2=disk */
    uint8_t  busy;         /* 1 while compress/decompress/prefetch is running lock-free */
    uint8_t  dirty;        /* 1 when Tier 0 buffer has uncommitted modifications */
    uint8_t  access_count;
    uint64_t last_access;
    void    *warm_ptr;
    size_t   warm_size;
    size_t   warm_alloc;
    void    *temp_buf;
    size_t   temp_alloc;   /* backing capacity of temp_buf (for arena/mmap free) */
    uint64_t file_offset;
    size_t   file_size;    /* compressed bytes on disk */
} BlockMeta;

typedef struct FlNode { struct FlNode *next; size_t size; } FlNode;

struct CPool {
    CPoolConfig     cfg;
    pthread_mutex_t lock;
    pthread_cond_t  busy_cv;
    uint8_t        *warm_buf;
    size_t          warm_capacity;
    size_t          warm_mmap_len; /* >0 when warm_buf came from mmap */
    FlNode         *free_head;
    uint64_t        tick;
    BlockMeta       blocks[MAX_BLOCKS];
    uint32_t        n_blocks;
    CPoolStats      st;
    int             disk_fd;       /* disk backing file (-1 = backend mode) */
    void           *backend_ctx;   /* custom backend context */
    uint64_t        disk_end;      /* next write position */
};

static inline size_t align8(size_t x) { return (x + 7u) & ~(size_t)7u; }

/* ── OOD-friendly Arena / 2 MiB THP Allocator ─────────────────── */
static void *pool_alloc_mem(struct CPool *p, size_t sz, size_t *out_cap, int *used_mmap) {
    if (used_mmap) *used_mmap = 0;
    if (sz == 0) sz = 1;
    if (p->cfg.alloc_fn && p->cfg.free_fn) {
        void *ptr = p->cfg.alloc_fn(sz, p->cfg.alloc_user);
        if (ptr) { if (out_cap) *out_cap = sz; return ptr; }
    }
#if defined(__linux__)
    if (sz >= (256u << 10)) {
        size_t aligned = (sz + 4095u) & ~(size_t)4095u;
        void *ptr = mmap(NULL, aligned, PROT_READ | PROT_WRITE,
                         MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (ptr != MAP_FAILED) {
#ifdef MADV_HUGEPAGE
            if (aligned >= (2u << 20)) (void)madvise(ptr, aligned, MADV_HUGEPAGE);
#endif
            if (out_cap) *out_cap = aligned;
            if (used_mmap) *used_mmap = 1;
            return ptr;
        }
    }
#endif
    void *ptr = malloc(sz);
    if (out_cap) *out_cap = ptr ? sz : 0;
    return ptr;
}

static void pool_free_mem(struct CPool *p, void *ptr, size_t cap, int used_mmap) {
    if (!ptr) return;
    if (p->cfg.alloc_fn && p->cfg.free_fn && !used_mmap) {
        p->cfg.free_fn(ptr, cap, p->cfg.alloc_user);
        return;
    }
#if defined(__linux__)
    if (used_mmap) {
        munmap(ptr, cap);
        return;
    }
#endif
    free(ptr);
}

static void *block_buf_alloc(struct CPool *p, size_t sz, size_t *out_cap) {
    int mm = 0;
    void *ptr = pool_alloc_mem(p, sz, out_cap, &mm);
    /* Encode mmap bit in high bit of temp_alloc? Simpler: check threshold + alignment. */
    (void)mm;
    return ptr;
}

static void block_buf_free(struct CPool *p, void *ptr, size_t cap) {
    if (!ptr) return;
    if (p->cfg.alloc_fn && p->cfg.free_fn) {
        p->cfg.free_fn(ptr, cap, p->cfg.alloc_user);
        return;
    }
#if defined(__linux__)
    if (cap >= (256u << 10) && (cap & 4095u) == 0) {
        munmap(ptr, cap);
        return;
    }
#endif
    free(ptr);
}

/* ── Warm Arena Free List ─────────────────────────────────────── */
static void fl_insert(struct CPool *p, void *ptr, size_t sz) {
    if (sz < sizeof(FlNode)) return;
    FlNode *n = (FlNode *)ptr; n->size = sz;
    FlNode **pp = &p->free_head;
    while (*pp && (uintptr_t)(*pp) < (uintptr_t)n) pp = &(*pp)->next;
    n->next = *pp; *pp = n;
    if (n->next && (uint8_t *)n + n->size == (uint8_t *)n->next)
        { n->size += n->next->size; n->next = n->next->next; }
    for (FlNode *cur = p->free_head; cur && cur != n; cur = cur->next)
        if ((uint8_t *)cur + cur->size == (uint8_t *)n)
            { cur->size += n->size; cur->next = n->next; break; }
}

static void *fl_alloc(struct CPool *p, size_t need, size_t *out_size) {
    need = align8(need);
    if (need < sizeof(FlNode)) need = sizeof(FlNode);
    FlNode **pp = &p->free_head;
    while (*pp) {
        if ((*pp)->size >= need) {
            FlNode *n = *pp; *pp = n->next;
            size_t rem = n->size - need;
            if (rem >= sizeof(FlNode) + 8) { fl_insert(p, (uint8_t *)n + need, rem); *out_size = need; }
            else *out_size = n->size;
            return n;
        }
        pp = &(*pp)->next;
    }
    return NULL;
}

/* ── Disk Backing I/O ─────────────────────────────────────────── */
static int disk_write(struct CPool *p, const void *data, size_t sz, uint64_t *out_off) {
    if (p->cfg.file_limit > 0 && p->disk_end + sz > p->cfg.file_limit) return -1;
    *out_off = p->disk_end;
    if (p->cfg.backend_open) {
        if (p->cfg.backend_write(p->backend_ctx, data, sz, p->disk_end) != 0) return -1;
    } else {
        if (p->disk_fd < 0) return -1;
        if (pwrite(p->disk_fd, data, sz, (off_t)p->disk_end) != (ssize_t)sz) return -1;
    }
    p->disk_end += sz;
    p->st.file_write_bytes += sz;
    return 0;
}

static void *disk_read(struct CPool *p, uint64_t off, size_t sz) {
    void *buf = malloc(sz ? sz : 1);
    if (!buf) return NULL;
    if (p->cfg.backend_open) {
        if (p->cfg.backend_read(p->backend_ctx, buf, sz, off) != 0) { free(buf); return NULL; }
    } else {
        if (p->disk_fd < 0) { free(buf); return NULL; }
        if (pread(p->disk_fd, buf, sz, (off_t)off) != (ssize_t)sz) { free(buf); return NULL; }
    }
    p->st.file_read_bytes += sz;
    return buf;
}

/* ── Evict one LRU block from warm RAM (tier=1) ───────────────── */
static int evict_one_warm(struct CPool *p) {
    uint64_t oldest = UINT64_MAX; int idx = -1;
    for (int i = 0; i < MAX_BLOCKS; i++) {
        BlockMeta *b = &p->blocks[i];
        if (b->tier == 1 && !b->busy && b->access_count == 0 && b->warm_ptr && b->last_access < oldest)
            { oldest = b->last_access; idx = i; }
    }
    if (idx < 0) return 0;
    BlockMeta *b = &p->blocks[idx];

    if (!(p->cfg.flags & CPOOL_NO_EVICT) && (p->cfg.backend_open || p->disk_fd >= 0)) {
        uint64_t off;
        if (disk_write(p, b->warm_ptr, b->warm_size, &off) == 0) {
            b->file_offset = off;
            b->file_size   = b->warm_size;
            b->tier        = 2;
            p->st.file_uncompressed += b->original_size;
        }
    }

    p->st.warm_used         -= b->warm_size;
    p->st.warm_uncompressed -= b->original_size;
    if (b->warm_ptr) fl_insert(p, b->warm_ptr, b->warm_alloc);
    b->warm_ptr  = NULL;
    b->warm_size = 0;
    b->warm_alloc = 0;
    return 1;
}

static int make_space(struct CPool *p, size_t need) {
    need = align8(need);
    if (need < sizeof(FlNode)) need = sizeof(FlNode);
    for (FlNode *n = p->free_head; n; n = n->next) if (n->size >= need) return 1;
    if (p->cfg.flags & CPOOL_NO_EVICT) return 0;
    for (int i = 0; i < 8; i++) {
        if (!evict_one_warm(p)) break;
        for (FlNode *n = p->free_head; n; n = n->next) if (n->size >= need) return 1;
    }
    return 0;
}

/* ── Lock-free compression helper (caller holds p->lock, block is NOT busy) ── */
static int demote_block_locked(struct CPool *p, BlockMeta *b) {
    if (!b->temp_buf) return 0;
    uint64_t id = b->id;
    size_t orig_sz = b->original_size;
    void *src_buf = b->temp_buf;
    size_t src_cap = b->temp_alloc;
    int no_comp = (p->cfg.flags & CPOOL_NO_COMPRESS) != 0;

    /* Clean Tier 0 block that already has an up-to-date Tier 1/2 copy? Just drop hot buf! */
    if (!b->dirty && (b->warm_ptr != NULL || b->file_size > 0)) {
        if (b->tier == 0) {
            p->st.hot_used -= orig_sz;
            b->tier = b->warm_ptr ? 1 : 2;
        }
        b->temp_buf = NULL;
        b->temp_alloc = 0;
        block_buf_free(p, src_buf, src_cap);
        return 0;
    }

    b->busy = 1;
    pthread_mutex_unlock(&p->lock);

    /* Compress OUTSIDE the global lock so multiple OOD EUs run in parallel! */
    size_t cl = 0;
    uint8_t *comp = NULL;
    int rc = 0;
    if (no_comp) {
        cl = orig_sz;
        comp = (uint8_t *)malloc(cl ? cl : 1);
        if (!comp) rc = -1;
        else memcpy(comp, src_buf, cl);
    } else {
        size_t mc = cpenc_max_compressed_size(orig_sz);
        comp = (uint8_t *)malloc(mc);
        if (!comp) rc = -1;
        else {
            cl = mc;
            if (cpenc_compress(src_buf, orig_sz, comp, &cl, 2) != 0) rc = -1;
        }
    }

    pthread_mutex_lock(&p->lock);
    b->busy = 0;
    pthread_cond_broadcast(&p->busy_cv);

    if (rc != 0 || b->id != id) {
        free(comp);
        return -1;
    }

    /* Free old warm storage if present */
    if (b->warm_ptr) {
        p->st.warm_used -= b->warm_size;
        p->st.warm_uncompressed -= b->original_size;
        fl_insert(p, b->warm_ptr, b->warm_alloc);
        b->warm_ptr = NULL; b->warm_size = 0; b->warm_alloc = 0;
    }
    if (b->tier == 2) {
        p->st.file_uncompressed -= b->original_size;
        b->file_size = 0;
    }

    if (!make_space(p, cl)) {
        for (int i = 0; i < 32; i++) {
            if (p->cfg.flags & CPOOL_NO_EVICT) break;
            if (!evict_one_warm(p)) break;
            if (make_space(p, cl)) break;
        }
        if (!make_space(p, cl)) {
            if (!(p->cfg.flags & CPOOL_NO_EVICT) && (p->cfg.backend_open || p->disk_fd >= 0)) {
                uint64_t off;
                if (disk_write(p, comp, cl, &off) == 0) {
                    if (b->tier == 0) p->st.hot_used -= orig_sz;
                    b->file_offset = off; b->file_size = cl; b->tier = 2; b->dirty = 0;
                    p->st.file_uncompressed += orig_sz;
                    p->st.compress_count++;
                    b->temp_buf = NULL; b->temp_alloc = 0;
                    block_buf_free(p, src_buf, src_cap);
                    free(comp);
                    return 0;
                }
            }
            free(comp);
            return -1;
        }
    }

    size_t alloc_sz = 0;
    void *wp = fl_alloc(p, cl, &alloc_sz);
    if (!wp) { free(comp); return -1; }
    memcpy(wp, comp, cl);
    free(comp);

    if (b->tier == 0) p->st.hot_used -= orig_sz;
    b->warm_ptr = wp; b->warm_size = cl; b->warm_alloc = alloc_sz;
    b->tier = 1; b->dirty = 0;
    p->st.warm_used += cl;
    p->st.warm_uncompressed += orig_sz;
    p->st.compress_count++;
    b->temp_buf = NULL; b->temp_alloc = 0;
    block_buf_free(p, src_buf, src_cap);
    return 0;
}

typedef struct {
    struct CPool *pool;
    CHandle       handle;
} AsyncBlockTask;

static void async_demote_worker(void *arg) {
    AsyncBlockTask *t = (AsyncBlockTask *)arg;
    struct CPool *p = t->pool;
    CHandle h = t->handle;
    free(t);

    pthread_mutex_lock(&p->lock);
    uint32_t idx = (uint32_t)(h & HANDLE_MASK);
    if (idx < MAX_BLOCKS) {
        BlockMeta *b = &p->blocks[idx];
        while (b->id == h && b->busy) pthread_cond_wait(&p->busy_cv, &p->lock);
        if (b->id == h && b->tier == 0 && b->access_count == 0 && b->temp_buf) {
            (void)demote_block_locked(p, b);
        }
    }
    pthread_mutex_unlock(&p->lock);
}

static void evict_hot_to_limit_locked(struct CPool *p) {
    if (p->cfg.hot_limit == 0) return;
    while (p->st.hot_used > p->cfg.hot_limit) {
        uint64_t oldest = UINT64_MAX;
        int idx = -1;
        for (int i = 0; i < MAX_BLOCKS; i++) {
            BlockMeta *b = &p->blocks[i];
            if (b->tier == 0 && !b->busy && b->access_count == 0 && b->temp_buf && b->last_access < oldest) {
                oldest = b->last_access;
                idx = i;
            }
        }
        if (idx < 0) break;
        if (demote_block_locked(p, &p->blocks[idx]) != 0) break;
    }
}

/* ── Lifecycle ────────────────────────────────────────────── */
CPool *cpool_create(const CPoolConfig *cfg) {
    CPool *p = (CPool *)calloc(1, sizeof(*p));
    if (!p) return NULL;
    p->cfg = *cfg;
    if (p->cfg.warm_limit == 0) p->cfg.warm_limit = 256ULL * 1024 * 1024;
    p->warm_capacity = p->cfg.warm_limit;

    int mm = 0;
    size_t got_cap = 0;
    p->warm_buf = (uint8_t *)pool_alloc_mem(p, p->warm_capacity, &got_cap, &mm);
    if (!p->warm_buf) { free(p); return NULL; }
    p->warm_capacity = got_cap;
    p->warm_mmap_len = mm ? got_cap : 0;
    fl_insert(p, p->warm_buf, p->warm_capacity);

    p->disk_fd = -1;
    if (p->cfg.flags & CPOOL_NO_EVICT) {
        /* RAM-only */
    } else if (p->cfg.backend_open) {
        if (p->cfg.backend_open(&p->backend_ctx, p->cfg.file_limit) != 0) {
            pool_free_mem(p, p->warm_buf, p->warm_capacity, mm);
            free(p); return NULL;
        }
        p->disk_end = 0;
    } else if (p->cfg.file_path && p->cfg.file_path[0]) {
        p->disk_fd = open(p->cfg.file_path, O_CREAT | O_RDWR | O_TRUNC, 0600);
        if (p->disk_fd < 0) {
            pool_free_mem(p, p->warm_buf, p->warm_capacity, mm);
            free(p); return NULL;
        }
        if (p->cfg.file_limit > 0) (void)ftruncate(p->disk_fd, (off_t)p->cfg.file_limit);
        p->disk_end = 0;
    }

    pthread_mutex_init(&p->lock, NULL);
    pthread_cond_init(&p->busy_cv, NULL);
    return p;
}

void cpool_destroy(CPool *p) {
    if (!p) return;
    if (p->cfg.async_drain) p->cfg.async_drain(p->cfg.async_user);
    pthread_mutex_lock(&p->lock);
    for (int i = 0; i < MAX_BLOCKS; i++) {
        if (p->blocks[i].temp_buf) {
            block_buf_free(p, p->blocks[i].temp_buf, p->blocks[i].temp_alloc);
            p->blocks[i].temp_buf = NULL;
        }
    }
    pthread_mutex_unlock(&p->lock);
    pthread_cond_destroy(&p->busy_cv);
    pthread_mutex_destroy(&p->lock);
    pool_free_mem(p, p->warm_buf, p->warm_capacity, p->warm_mmap_len > 0);
    if (p->cfg.backend_open) {
        if (p->cfg.backend_close) p->cfg.backend_close(p->backend_ctx);
    } else if (p->disk_fd >= 0) {
        close(p->disk_fd);
        if (p->cfg.file_path && p->cfg.file_path[0]) unlink(p->cfg.file_path);
    }
    free(p);
}

/* ── Alloc ────────────────────────────────────────────────── */
CHandle cpool_alloc(CPool *p, size_t size) {
    if (!p || size == 0) return 0;
    pthread_mutex_lock(&p->lock);
    int slot = -1;
    for (int i = 0; i < MAX_BLOCKS; i++) if (p->blocks[i].id == 0) { slot = i; break; }
    if (slot < 0) { pthread_mutex_unlock(&p->lock); return 0; }
    BlockMeta *b = &p->blocks[slot];
    memset(b, 0, sizeof(*b));
    b->id = ((uint64_t)(++p->tick) << HANDLE_SHIFT) | (uint64_t)(uint32_t)slot;
    b->original_size = size;
    b->tier = 1;
    p->n_blocks++;
    CHandle h = b->id;
    pthread_mutex_unlock(&p->lock);
    return h;
}

/* ── Free ─────────────────────────────────────────────────── */
void cpool_free(CPool *p, CHandle h) {
    if (!p || h == 0) return;
    pthread_mutex_lock(&p->lock);
    uint32_t idx = (uint32_t)(h & HANDLE_MASK);
    if (idx >= MAX_BLOCKS) { pthread_mutex_unlock(&p->lock); return; }
    BlockMeta *b = &p->blocks[idx];
    while (b->id == h && b->busy) pthread_cond_wait(&p->busy_cv, &p->lock);
    if (b->id != h) { pthread_mutex_unlock(&p->lock); return; }
    if (b->tier == 0) p->st.hot_used -= b->original_size;
    if (b->warm_ptr) {
        p->st.warm_used -= b->warm_size;
        p->st.warm_uncompressed -= b->original_size;
        fl_insert(p, b->warm_ptr, b->warm_alloc);
    }
    if (b->tier == 2) p->st.file_uncompressed -= b->original_size;
    if (b->temp_buf) block_buf_free(p, b->temp_buf, b->temp_alloc);
    memset(b, 0, sizeof(*b));
    p->n_blocks--;
    pthread_mutex_unlock(&p->lock);
}

/* ── Access (Tier 0 O(1) hit; Tier 1/2 lock-free decompress) ─ */
void *cpool_access(CPool *p, CHandle h) {
    if (!p || h == 0) return NULL;
    pthread_mutex_lock(&p->lock);
    uint32_t idx = (uint32_t)(h & HANDLE_MASK);
    if (idx >= MAX_BLOCKS) { pthread_mutex_unlock(&p->lock); return NULL; }
    BlockMeta *b = &p->blocks[idx];
    while (b->id == h && b->busy) pthread_cond_wait(&p->busy_cv, &p->lock);
    if (b->id != h) { pthread_mutex_unlock(&p->lock); return NULL; }

    b->access_count++;
    b->last_access = ++p->tick;
    if (b->temp_buf) {
        b->dirty = 1;
        p->st.hot_hits++;
        void *ret = b->temp_buf;
        pthread_mutex_unlock(&p->lock);
        return ret;
    }

    p->st.hot_misses++;
    size_t orig_sz = b->original_size;
    size_t tcap = 0;
    void *tbuf = block_buf_alloc(p, orig_sz, &tcap);
    if (!tbuf) { b->access_count--; pthread_mutex_unlock(&p->lock); return NULL; }

    int no_comp = (p->cfg.flags & CPOOL_NO_COMPRESS) != 0;

    if (b->tier == 1 && b->warm_ptr) {
        /* Copy compressed bytes or pin warm_ptr? Mark busy so warm_ptr cannot be evicted! */
        const void *wptr = b->warm_ptr;
        size_t wsz = b->warm_size;
        b->busy = 1;
        pthread_mutex_unlock(&p->lock);

        size_t ol = orig_sz;
        int rc = 0;
        if (no_comp) memcpy(tbuf, wptr, orig_sz);
        else if (cpenc_decompress(wptr, wsz, tbuf, &ol) != 0 || ol != orig_sz) rc = -1;

        pthread_mutex_lock(&p->lock);
        b->busy = 0;
        pthread_cond_broadcast(&p->busy_cv);
        if (rc != 0) {
            block_buf_free(p, tbuf, tcap);
            b->access_count--;
            pthread_mutex_unlock(&p->lock);
            return NULL;
        }
        p->st.decompress_count++;
    } else if (b->tier == 2 && b->file_size > 0) {
        void *disk_buf = disk_read(p, b->file_offset, b->file_size);
        size_t fsz = b->file_size;
        if (!disk_buf) {
            block_buf_free(p, tbuf, tcap);
            b->access_count--;
            pthread_mutex_unlock(&p->lock);
            return NULL;
        }
        b->busy = 1;
        pthread_mutex_unlock(&p->lock);

        size_t ol = orig_sz;
        int rc = 0;
        if (no_comp) memcpy(tbuf, disk_buf, orig_sz);
        else if (cpenc_decompress(disk_buf, fsz, tbuf, &ol) != 0 || ol != orig_sz) rc = -1;
        free(disk_buf);

        pthread_mutex_lock(&p->lock);
        b->busy = 0;
        pthread_cond_broadcast(&p->busy_cv);
        if (rc != 0) {
            block_buf_free(p, tbuf, tcap);
            b->access_count--;
            pthread_mutex_unlock(&p->lock);
            return NULL;
        }
        p->st.decompress_count++;
    } else {
        memset(tbuf, 0, orig_sz);
    }

    b->temp_buf = tbuf;
    b->temp_alloc = tcap;
    b->dirty = 1;
    if (p->cfg.hot_limit > 0 && b->tier != 0) {
        b->tier = 0;
        p->st.hot_used += orig_sz;
    }
    pthread_mutex_unlock(&p->lock);
    return tbuf;
}

/* ── Release ──────────────────────────────────────────────── */
void cpool_release(CPool *p, CHandle h) {
    if (!p || h == 0) return;
    pthread_mutex_lock(&p->lock);
    uint32_t idx = (uint32_t)(h & HANDLE_MASK);
    if (idx >= MAX_BLOCKS) { pthread_mutex_unlock(&p->lock); return; }
    BlockMeta *b = &p->blocks[idx];
    while (b->id == h && b->busy) pthread_cond_wait(&p->busy_cv, &p->lock);
    if (b->id != h || b->access_count == 0) { pthread_mutex_unlock(&p->lock); return; }
    b->access_count--;
    if (b->access_count > 0 || !b->temp_buf) { pthread_mutex_unlock(&p->lock); return; }

    /* OOD Large Cache mode (hot_limit > 0): keep resident in Tier 0! */
    if (p->cfg.hot_limit > 0) {
        if (b->tier != 0) {
            b->tier = 0;
            p->st.hot_used += b->original_size;
        }
        if (p->st.hot_used > p->cfg.hot_limit) {
            evict_hot_to_limit_locked(p);
        }
        pthread_mutex_unlock(&p->lock);
        return;
    }

    /* Legacy immediate-compress mode (hot_limit == 0) */
    (void)demote_block_locked(p, b);
    pthread_mutex_unlock(&p->lock);
}

/* ── Fast Sub-Block Range Read ────────────────────────────── */
int cpool_read_range(CPool *p, CHandle h, size_t off, void *dst, size_t len) {
    if (!p || h == 0 || (!dst && len > 0)) return -1;
    if (len == 0) return 0;

    pthread_mutex_lock(&p->lock);
    uint32_t idx = (uint32_t)(h & HANDLE_MASK);
    if (idx >= MAX_BLOCKS) { pthread_mutex_unlock(&p->lock); return -1; }
    BlockMeta *b = &p->blocks[idx];
    while (b->id == h && b->busy) pthread_cond_wait(&p->busy_cv, &p->lock);
    if (b->id != h || off > b->original_size || len > b->original_size - off) {
        pthread_mutex_unlock(&p->lock);
        return -1;
    }
    b->last_access = ++p->tick;

    /* Fast path: Tier 0 hot cache direct memcpy */
    if (b->temp_buf) {
        memcpy(dst, (const uint8_t *)b->temp_buf + off, len);
        p->st.hot_hits++;
        pthread_mutex_unlock(&p->lock);
        return 0;
    }

    size_t orig_sz = b->original_size;
    int no_comp = (p->cfg.flags & CPOOL_NO_COMPRESS) != 0;

    if (b->tier == 1 && b->warm_ptr) {
        const void *wptr = b->warm_ptr;
        size_t wsz = b->warm_size;
        b->busy = 1;
        pthread_mutex_unlock(&p->lock);

        int rc = 0;
        if (no_comp) memcpy(dst, (const uint8_t *)wptr + off, len);
        else rc = cpenc_decompress_range(wptr, wsz, dst, len, orig_sz, off, len);

        pthread_mutex_lock(&p->lock);
        b->busy = 0;
        pthread_cond_broadcast(&p->busy_cv);
        if (rc == 0) p->st.decompress_count++;
        pthread_mutex_unlock(&p->lock);
        return rc;
    } else if (b->tier == 2 && b->file_size > 0) {
        void *disk_buf = disk_read(p, b->file_offset, b->file_size);
        size_t fsz = b->file_size;
        if (!disk_buf) { pthread_mutex_unlock(&p->lock); return -1; }
        b->busy = 1;
        pthread_mutex_unlock(&p->lock);

        int rc = 0;
        if (no_comp) memcpy(dst, (const uint8_t *)disk_buf + off, len);
        else rc = cpenc_decompress_range(disk_buf, fsz, dst, len, orig_sz, off, len);
        free(disk_buf);

        pthread_mutex_lock(&p->lock);
        b->busy = 0;
        pthread_cond_broadcast(&p->busy_cv);
        if (rc == 0) p->st.decompress_count++;
        pthread_mutex_unlock(&p->lock);
        return rc;
    } else {
        memset(dst, 0, len);
        pthread_mutex_unlock(&p->lock);
        return 0;
    }
}

/* ── Fast Sub-Block O(1) Patch Write ──────────────────────── */
int cpool_write_patch(CPool *p, CHandle h, size_t off, const void *src, size_t len) {
    if (!p || h == 0 || (!src && len > 0)) return -1;
    if (len == 0) return 0;

    pthread_mutex_lock(&p->lock);
    uint32_t idx = (uint32_t)(h & HANDLE_MASK);
    if (idx >= MAX_BLOCKS) { pthread_mutex_unlock(&p->lock); return -1; }
    BlockMeta *b = &p->blocks[idx];
    while (b->id == h && b->busy) pthread_cond_wait(&p->busy_cv, &p->lock);
    if (b->id != h || off > b->original_size || len > b->original_size - off) {
        pthread_mutex_unlock(&p->lock);
        return -1;
    }
    b->last_access = ++p->tick;

    /* Fast path 1: Tier 0 hot cache direct in-place memcpy */
    if (b->temp_buf) {
        memcpy((uint8_t *)b->temp_buf + off, src, len);
        b->dirty = 1;
        p->st.hot_hits++;
        pthread_mutex_unlock(&p->lock);
        return 0;
    }

    /* Fast path 1.5: Tier 1 warm uncompressed block -> direct in-place memcpy */
    if (b->tier == 1 && b->warm_ptr && (p->cfg.flags & CPOOL_NO_COMPRESS)) {
        memcpy((uint8_t *)b->warm_ptr + off, src, len);
        p->st.hot_hits++;
        pthread_mutex_unlock(&p->lock);
        return 0;
    }

    /* Fast path 2: Tier 1 warm compressed block -> O(1) CPENC_STRIDE_PATCH (0xF5) */
    if (b->tier == 1 && b->warm_ptr && !(p->cfg.flags & CPOOL_NO_COMPRESS)) {
        uint32_t np = 0;
        size_t pbytes = 0, bbytes = 0;
        if (cpenc_patch_info(b->warm_ptr, b->warm_size, &np, &pbytes, &bbytes) == 0) {
            size_t thresh = (bbytes / 2 > 4096u) ? (bbytes / 2) : 4096u;
            size_t extra = (np == 0 ? (CPENC_HEADER_SIZE + 8u) : 0u) + 12u + len;
            size_t need = b->warm_size + extra;
            if (pbytes + 12u + len <= thresh) {
                /* Try in-place append if warm_alloc has room! */
                if (need <= b->warm_alloc) {
                    size_t nlen = b->warm_size;
                    if (cpenc_patch_append(b->warm_ptr, &nlen, b->warm_alloc, off, src, len) == 0) {
                        p->st.warm_used += (nlen - b->warm_size);
                        b->warm_size = nlen;
                        p->st.patch_count++;
                        pthread_mutex_unlock(&p->lock);
                        return 0;
                    }
                }
                /* Scale patch slack with write size (e.g. 4x 4KiB) capped at remaining patch budget */
                size_t slack = (len > 256u) ? (len * 4u) : 256u;
                size_t rem_budget = (thresh > pbytes + 12u + len) ? (thresh - (pbytes + 12u + len)) : 0u;
                if (slack > rem_budget) slack = rem_budget;
                if (slack < 256u) slack = 256u;
                size_t want = need + slack;
                if (make_space(p, want)) {
                    size_t alloc_sz = 0;
                    void *nwp = fl_alloc(p, want, &alloc_sz);
                    if (nwp) {
                        memcpy(nwp, b->warm_ptr, b->warm_size);
                        size_t nlen = b->warm_size;
                        if (cpenc_patch_append(nwp, &nlen, alloc_sz, off, src, len) == 0) {
                            p->st.warm_used = p->st.warm_used - b->warm_size + nlen;
                            fl_insert(p, b->warm_ptr, b->warm_alloc);
                            b->warm_ptr = nwp;
                            b->warm_size = nlen;
                            b->warm_alloc = alloc_sz;
                            p->st.patch_count++;
                            pthread_mutex_unlock(&p->lock);
                            return 0;
                        }
                        fl_insert(p, nwp, alloc_sz);
                    }
                }
            }
        }
    }
    pthread_mutex_unlock(&p->lock);

    /* Fallback (auto-compact, Tier 2 disk, NO_COMPRESS, or fresh block) */
    void *buf = cpool_access(p, h);
    if (!buf) return -1;
    memcpy((uint8_t *)buf + off, src, len);
    cpool_release(p, h);
    return 0;
}

/* ── OOD Async Prefetch into Tier 0 Hot Cache ─────────────── */
static void async_prefetch_worker(void *arg) {
    AsyncBlockTask *t = (AsyncBlockTask *)arg;
    struct CPool *p = t->pool;
    CHandle h = t->handle;
    free(t);

    void *ptr = cpool_access(p, h);
    if (ptr) {
        pthread_mutex_lock(&p->lock);
        uint32_t idx = (uint32_t)(h & HANDLE_MASK);
        if (idx < MAX_BLOCKS && p->blocks[idx].id == h) {
            p->blocks[idx].dirty = 0; /* prefetch is clean */
        }
        pthread_mutex_unlock(&p->lock);
        cpool_release(p, h);
    }
}

int cpool_prefetch(CPool *p, CHandle h) {
    if (!p || h == 0 || p->cfg.hot_limit == 0) return -1;
    if (p->cfg.async_spawn) {
        AsyncBlockTask *t = (AsyncBlockTask *)malloc(sizeof(*t));
        if (!t) return -1;
        t->pool = p; t->handle = h;
        if (p->cfg.async_spawn(async_prefetch_worker, t, p->cfg.async_user) == 0) {
            pthread_mutex_lock(&p->lock);
            p->st.async_offloads++;
            pthread_mutex_unlock(&p->lock);
            return 0;
        }
        free(t);
    }
    void *ptr = cpool_access(p, h);
    if (!ptr) return -1;
    pthread_mutex_lock(&p->lock);
    uint32_t idx = (uint32_t)(h & HANDLE_MASK);
    if (idx < MAX_BLOCKS && p->blocks[idx].id == h) p->blocks[idx].dirty = 0;
    pthread_mutex_unlock(&p->lock);
    cpool_release(p, h);
    return 0;
}

/* ── Flush & Hint Cold ────────────────────────────────────── */
void cpool_flush(CPool *p) {
    if (!p) return;
    if (p->cfg.async_drain) p->cfg.async_drain(p->cfg.async_user);
    pthread_mutex_lock(&p->lock);
    for (int i = 0; i < MAX_BLOCKS; i++) {
        BlockMeta *b = &p->blocks[i];
        while (b->id != 0 && b->busy) pthread_cond_wait(&p->busy_cv, &p->lock);
        if (b->id != 0 && b->tier == 0 && b->access_count == 0 && b->temp_buf) {
            (void)demote_block_locked(p, b);
        }
    }
    pthread_mutex_unlock(&p->lock);
}

void cpool_hint_cold(CPool *p, CHandle h) {
    if (!p || h == 0) return;
    int do_async = 0;
    pthread_mutex_lock(&p->lock);
    uint32_t idx = (uint32_t)(h & HANDLE_MASK);
    if (idx < MAX_BLOCKS && p->blocks[idx].id == h) {
        BlockMeta *b = &p->blocks[idx];
        b->last_access = 0;
        if (b->tier == 0 && !b->busy && b->access_count == 0 && b->temp_buf && p->cfg.async_spawn) {
            do_async = 1;
        }
    }
    pthread_mutex_unlock(&p->lock);
    if (do_async) {
        AsyncBlockTask *t = (AsyncBlockTask *)malloc(sizeof(*t));
        if (t) {
            t->pool = p; t->handle = h;
            if (p->cfg.async_spawn(async_demote_worker, t, p->cfg.async_user) == 0) {
                pthread_mutex_lock(&p->lock);
                p->st.async_offloads++;
                pthread_mutex_unlock(&p->lock);
            } else {
                free(t);
            }
        }
    }
}

void cpool_stats(CPool *p, CPoolStats *out) {
    if (!p || !out) return;
    pthread_mutex_lock(&p->lock);
    *out = p->st;
    out->compress_ratio = (p->st.warm_used + p->st.file_write_bytes) > 0
        ? (float)(p->st.warm_uncompressed + p->st.file_uncompressed)
          / (float)(p->st.warm_used + p->st.file_write_bytes)
        : 1.0f;
    pthread_mutex_unlock(&p->lock);
}

size_t cpool_warm_free(const CPool *p) {
    if (!p) return 0;
    size_t total = 0;
    for (FlNode *n = p->free_head; n; n = n->next) total += n->size;
    return total;
}
