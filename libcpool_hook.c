#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "cpool.h"
#include <pthread.h>
#include <dlfcn.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <stdio.h>
#include <errno.h>
#include <sys/mman.h>

/* ─── Threshold: only manage allocations >= 4KB to avoid overhead ─────── */
#define HOOK_THRESHOLD 4096

/* ─── Reentrancy guard: prevent infinite recursion when cpool or dlsym
       internally calls malloc/calloc/free ────────────────────────────── */
static __thread int hook_busy;
static __thread int in_dlsym;

/* ─── Tiny static bootstrap buffer for glibc dlsym() -> calloc() ─────── */
static unsigned char boot_buf[4096];
static size_t boot_off;

static inline int is_boot_ptr(const void *ptr) {
    const unsigned char *p = (const unsigned char *)ptr;
    return p >= boot_buf && p < boot_buf + sizeof(boot_buf);
}

/* ─── Global pool instance ──────────────────────────────────────────── */
static CPool *glob_pool;
static int hook_shutting_down;
static pthread_mutex_t glob_lock = PTHREAD_MUTEX_INITIALIZER;

/* ─── O(1) open-addressing Pointer -> CHandle hash table ──────────────
       Uses linear probing + backward-shift deletion (zero tombstones). */
#define MAP_CAP      65536u
#define MAP_MASK     (MAP_CAP - 1u)
#define MAP_MAX_LOAD ((MAP_CAP * 3u) / 4u)

typedef struct {
    void   *ptr;
    CHandle h;
    size_t  size;
} PtrMap;

static PtrMap ptr_map[MAP_CAP];
static size_t ptr_map_n;

/* ─── Real libc function pointers ───────────────────────────────────── */
static void *(*real_malloc)(size_t)                             = NULL;
static void  (*real_free)(void *)                               = NULL;
static void *(*real_realloc)(void *, size_t)                    = NULL;
static void *(*real_calloc)(size_t, size_t)                     = NULL;
static void *(*real_mmap)(void *, size_t, int, int, int, off_t) = NULL;
static int   (*real_munmap)(void *, size_t)                     = NULL;

static void resolve_real_funcs(void) {
    if (real_malloc && real_free && real_realloc && real_calloc &&
        real_mmap && real_munmap)
        return;
    in_dlsym = 1;
    if (!real_malloc)  real_malloc  = (typeof(real_malloc))dlsym(RTLD_NEXT, "malloc");
    if (!real_free)    real_free    = (typeof(real_free))dlsym(RTLD_NEXT, "free");
    if (!real_realloc) real_realloc = (typeof(real_realloc))dlsym(RTLD_NEXT, "realloc");
    if (!real_calloc)  real_calloc  = (typeof(real_calloc))dlsym(RTLD_NEXT, "calloc");
    if (!real_mmap)    real_mmap    = (typeof(real_mmap))dlsym(RTLD_NEXT, "mmap");
    if (!real_munmap)  real_munmap  = (typeof(real_munmap))dlsym(RTLD_NEXT, "munmap");
    in_dlsym = 0;
}

/* ─── Hash table helpers (caller MUST hold glob_lock) ───────────────── */
static inline size_t ptr_hash(const void *ptr) {
    uintptr_t x = (uintptr_t)ptr >> 4;
    x ^= x >> 30;
    x *= (uintptr_t)0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= (uintptr_t)0x94d049bb133111ebULL;
    x ^= x >> 31;
    return (size_t)(x & MAP_MASK);
}

static int map_add(void *ptr, CHandle h, size_t sz) {
    if (!ptr || ptr_map_n >= MAP_MAX_LOAD) return 0;
    size_t idx = ptr_hash(ptr);
    for (;;) {
        if (ptr_map[idx].ptr == NULL) {
            ptr_map[idx].ptr  = ptr;
            ptr_map[idx].h    = h;
            ptr_map[idx].size = sz;
            ptr_map_n++;
            return 1;
        }
        if (ptr_map[idx].ptr == ptr) {
            ptr_map[idx].h    = h;
            ptr_map[idx].size = sz;
            return 1;
        }
        idx = (idx + 1u) & MAP_MASK;
    }
}

static ptrdiff_t map_find_slot(const void *ptr) {
    if (!ptr || ptr_map_n == 0) return -1;
    size_t idx = ptr_hash(ptr);
    for (;;) {
        if (ptr_map[idx].ptr == NULL) return -1;
        if (ptr_map[idx].ptr == ptr)  return (ptrdiff_t)idx;
        idx = (idx + 1u) & MAP_MASK;
    }
}

static void map_del_slot(size_t hole) {
    ptr_map[hole].ptr  = NULL;
    ptr_map[hole].h    = 0;
    ptr_map[hole].size = 0;
    ptr_map_n--;

    size_t scan = (hole + 1u) & MAP_MASK;
    while (ptr_map[scan].ptr != NULL) {
        size_t home = ptr_hash(ptr_map[scan].ptr);
        if (((hole - home) & MAP_MASK) < ((scan - home) & MAP_MASK)) {
            ptr_map[hole]      = ptr_map[scan];
            ptr_map[scan].ptr  = NULL;
            ptr_map[scan].h    = 0;
            ptr_map[scan].size = 0;
            hole = scan;
        }
        scan = (scan + 1u) & MAP_MASK;
    }
}

/* ─── Lazy pool init (caller MUST hold glob_lock and hook_busy = 1) ─── */
static CPool *get_pool_locked(void) {
    if (hook_shutting_down) return NULL;
    if (!glob_pool) {
        size_t mb = 256;
        const char *e = getenv("CPOOL_LIMIT_MB");
        if (!e) e = getenv("LIBCPOOL_MB");
        if (e) {
            long v = atol(e);
            if (v >= 16) mb = (size_t)v;
            else mb = 16;
        }
        CPoolConfig cfg = {
            .warm_limit = mb * 1024ULL * 1024ULL,
            .file_path  = NULL,
            .file_limit = 0,
        };
        glob_pool = cpool_create(&cfg);
    }
    return glob_pool;
}

/* ═══════════════════════════════════════════════════════════════════════
   Hooked functions
   ═══════════════════════════════════════════════════════════════════════ */

void *malloc(size_t size) {
    if (!real_malloc) resolve_real_funcs();
    if (hook_busy || in_dlsym || hook_shutting_down || size < HOOK_THRESHOLD)
        return real_malloc(size);

    hook_busy = 1;
    pthread_mutex_lock(&glob_lock);

    if (ptr_map_n >= MAP_MAX_LOAD) {
        pthread_mutex_unlock(&glob_lock);
        hook_busy = 0;
        return real_malloc(size);
    }

    CPool *p = get_pool_locked();
    if (!p) {
        pthread_mutex_unlock(&glob_lock);
        hook_busy = 0;
        return real_malloc(size);
    }

    CHandle h = cpool_alloc(p, size);
    if (!h) {
        pthread_mutex_unlock(&glob_lock);
        hook_busy = 0;
        return real_malloc(size);
    }

    void *ptr = cpool_access(p, h);
    if (!ptr || !map_add(ptr, h, size)) {
        cpool_free(p, h);
        pthread_mutex_unlock(&glob_lock);
        hook_busy = 0;
        return real_malloc(size);
    }

    pthread_mutex_unlock(&glob_lock);
    hook_busy = 0;
    return ptr;
}

void free(void *ptr) {
    if (!ptr || is_boot_ptr(ptr)) return;
    if (!real_free) resolve_real_funcs();
    if (hook_busy || in_dlsym) {
        real_free(ptr);
        return;
    }

    hook_busy = 1;
    pthread_mutex_lock(&glob_lock);
    ptrdiff_t slot = map_find_slot(ptr);
    if (slot >= 0) {
        CHandle h = ptr_map[slot].h;
        map_del_slot((size_t)slot);
        if (glob_pool) {
            cpool_free(glob_pool, h);
        }
        pthread_mutex_unlock(&glob_lock);
        hook_busy = 0;
        return;
    }
    pthread_mutex_unlock(&glob_lock);
    hook_busy = 0;
    real_free(ptr);
}

void *realloc(void *ptr, size_t size) {
    if (!ptr) return malloc(size);
    if (size == 0) {
        free(ptr);
        return NULL;
    }
    if (!real_realloc) resolve_real_funcs();
    if (hook_busy || in_dlsym) return real_realloc(ptr, size);

    hook_busy = 1;
    pthread_mutex_lock(&glob_lock);
    ptrdiff_t slot = map_find_slot(ptr);
    if (slot >= 0 && glob_pool) {
        CHandle old_h   = ptr_map[slot].h;
        size_t  old_sz  = ptr_map[slot].size;
        size_t  copy_sz = size < old_sz ? size : old_sz;

        if (size < HOOK_THRESHOLD) {
            void *np = real_malloc(size);
            if (!np) {
                /* C standard: on failure, original block must remain intact */
                pthread_mutex_unlock(&glob_lock);
                hook_busy = 0;
                return NULL;
            }
            if (copy_sz > 0) memcpy(np, ptr, copy_sz);
            map_del_slot((size_t)slot);
            cpool_free(glob_pool, old_h);
            pthread_mutex_unlock(&glob_lock);
            hook_busy = 0;
            return np;
        }

        CHandle new_h = cpool_alloc(glob_pool, size);
        if (!new_h) {
            pthread_mutex_unlock(&glob_lock);
            hook_busy = 0;
            return NULL;
        }
        void *np = cpool_access(glob_pool, new_h);
        if (!np) {
            cpool_free(glob_pool, new_h);
            pthread_mutex_unlock(&glob_lock);
            hook_busy = 0;
            return NULL;
        }

        /* Copy BEFORE releasing/freeing the old block (fixes UAF) */
        if (copy_sz > 0) memcpy(np, ptr, copy_sz);
        map_del_slot((size_t)slot);
        cpool_free(glob_pool, old_h);

        /* Deleting the old slot guarantees space for the new entry */
        map_add(np, new_h, size);
        pthread_mutex_unlock(&glob_lock);
        hook_busy = 0;
        return np;
    }
    pthread_mutex_unlock(&glob_lock);
    hook_busy = 0;
    return real_realloc(ptr, size);
}

void *calloc(size_t nmemb, size_t size) {
    if (nmemb != 0 && size > SIZE_MAX / nmemb) {
        errno = ENOMEM;
        return NULL;
    }
    size_t total = nmemb * size;

    if (in_dlsym) {
        size_t aligned = (total + 15u) & ~(size_t)15u;
        if (boot_off + aligned > sizeof(boot_buf)) {
            errno = ENOMEM;
            return NULL;
        }
        void *p = boot_buf + boot_off;
        boot_off += aligned;
        memset(p, 0, total);
        return p;
    }

    if (!real_calloc) resolve_real_funcs();
    if (hook_busy || hook_shutting_down || total < HOOK_THRESHOLD)
        return real_calloc(nmemb, size);

    /* Allocate via cpool (already zero-filled by cpool_access) or fall back to real_calloc */
    hook_busy = 1;
    pthread_mutex_lock(&glob_lock);
    if (ptr_map_n < MAP_MAX_LOAD) {
        CPool *p = get_pool_locked();
        if (p) {
            CHandle h = cpool_alloc(p, total);
            if (h) {
                void *ptr = cpool_access(p, h);
                if (ptr && map_add(ptr, h, total)) {
                    pthread_mutex_unlock(&glob_lock);
                    hook_busy = 0;
                    return ptr;
                }
                cpool_free(p, h);
            }
        }
    }
    pthread_mutex_unlock(&glob_lock);
    hook_busy = 0;
    return real_calloc(nmemb, size);
}

void *mmap(void *addr, size_t length, int prot, int flags,
           int fd, off_t offset) {
    if (!real_mmap) resolve_real_funcs();
    if (hook_busy || in_dlsym || hook_shutting_down)
        return real_mmap(addr, length, prot, flags, fd, offset);

    /* Only intercept private, non-fixed, non-stack, non-exec writable anonymous mappings */
    if (addr == NULL && fd == -1 && (flags & MAP_ANONYMOUS) &&
        (flags & MAP_PRIVATE) && !(flags & (MAP_FIXED | MAP_STACK)) &&
        !(prot & PROT_EXEC) && (prot & PROT_WRITE) &&
        length >= HOOK_THRESHOLD) {
        hook_busy = 1;
        pthread_mutex_lock(&glob_lock);

        if (ptr_map_n >= MAP_MAX_LOAD) {
            pthread_mutex_unlock(&glob_lock);
            hook_busy = 0;
            return real_mmap(addr, length, prot, flags, fd, offset);
        }

        CPool *p = get_pool_locked();
        if (!p) {
            pthread_mutex_unlock(&glob_lock);
            hook_busy = 0;
            return real_mmap(addr, length, prot, flags, fd, offset);
        }

        CHandle h = cpool_alloc(p, length);
        if (!h) {
            pthread_mutex_unlock(&glob_lock);
            hook_busy = 0;
            return real_mmap(addr, length, prot, flags, fd, offset);
        }

        void *ptr = cpool_access(p, h);
        if (!ptr || !map_add(ptr, h, length)) {
            if (ptr) cpool_release(p, h);
            cpool_free(p, h);
            pthread_mutex_unlock(&glob_lock);
            hook_busy = 0;
            return real_mmap(addr, length, prot, flags, fd, offset);
        }

        pthread_mutex_unlock(&glob_lock);
        hook_busy = 0;
        return ptr;
    }

    return real_mmap(addr, length, prot, flags, fd, offset);
}

int munmap(void *addr, size_t length) {
    if (!addr) return 0;
    if (!real_munmap) resolve_real_funcs();
    if (hook_busy || in_dlsym) return real_munmap(addr, length);

    hook_busy = 1;
    pthread_mutex_lock(&glob_lock);
    ptrdiff_t slot = map_find_slot(addr);
    if (slot >= 0) {
        CHandle h = ptr_map[slot].h;
        map_del_slot((size_t)slot);
        if (glob_pool) {
            cpool_free(glob_pool, h);
        }
        pthread_mutex_unlock(&glob_lock);
        hook_busy = 0;
        return 0;
    }
    pthread_mutex_unlock(&glob_lock);
    hook_busy = 0;
    return real_munmap(addr, length);
}

/* ─── Lifecycle ─────────────────────────────────────────────────────── */
__attribute__((constructor)) static void _hook_init(void) {
    resolve_real_funcs();
    const char *e = getenv("CPOOL_LIMIT_MB");
    if (!e) e = getenv("LIBCPOOL_MB");
    if (e) {
        hook_busy = 1;
        pthread_mutex_lock(&glob_lock);
        (void)get_pool_locked();
        pthread_mutex_unlock(&glob_lock);
        hook_busy = 0;
    }
}

__attribute__((destructor)) static void _hook_fini(void) {
    hook_busy = 1;
    pthread_mutex_lock(&glob_lock);
    hook_shutting_down = 1;
    if (glob_pool) {
        cpool_destroy(glob_pool);
        glob_pool = NULL;
    }
    ptr_map_n = 0;
    pthread_mutex_unlock(&glob_lock);
    hook_busy = 0;
}
