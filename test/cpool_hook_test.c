#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <assert.h>
#include <pthread.h>
#include <sys/mman.h>

static void fill_pattern(unsigned char *p, size_t n, uint8_t seed) {
    for (size_t i = 0; i < n; i++) p[i] = (uint8_t)((i * 31u + seed) & 0xFFu);
}

static void check_pattern(const unsigned char *p, size_t n, uint8_t seed) {
    for (size_t i = 0; i < n; i++) {
        uint8_t exp = (uint8_t)((i * 31u + seed) & 0xFFu);
        if (p[i] != exp) {
            fprintf(stderr, "MISMATCH at %zu: got %u expected %u\n", i, p[i], exp);
            abort();
        }
    }
}

static void *worker(void *arg) {
    int tid = (int)(intptr_t)arg;
    void *ptrs[256] = {0};
    size_t sizes[256] = {0};
    uint8_t seeds[256] = {0};

    for (int iter = 0; iter < 1200; iter++) {
        int slot = (iter * 7 + tid * 13) & 255;
        if (ptrs[slot]) {
            check_pattern(ptrs[slot], sizes[slot], seeds[slot]);
            if (iter % 3 == 0) {
                /* Grow or shrink via realloc (including across 4KB threshold) */
                size_t nsz = (iter % 6 == 0) ? 1024 : (size_t)(4096 + ((iter * 257) % 16384));
                size_t keep = nsz < sizes[slot] ? nsz : sizes[slot];
                unsigned char *np = realloc(ptrs[slot], nsz);
                assert(np != NULL);
                check_pattern(np, keep, seeds[slot]);
                uint8_t nseed = (uint8_t)(seeds[slot] + 17);
                fill_pattern(np, nsz, nseed);
                ptrs[slot] = np;
                sizes[slot] = nsz;
                seeds[slot] = nseed;
            } else {
                free(ptrs[slot]);
                ptrs[slot] = NULL;
                sizes[slot] = 0;
            }
        } else {
            size_t sz = (iter % 5 == 0) ? 512 : (size_t)(4096 + ((iter * 131 + tid * 64) % 12288));
            uint8_t s = (uint8_t)(iter + tid * 37);
            unsigned char *p = (iter % 4 == 0) ? calloc(1, sz) : malloc(sz);
            assert(p != NULL);
            if (iter % 4 == 0) {
                for (size_t i = 0; i < sz; i++) assert(p[i] == 0);
            }
            fill_pattern(p, sz, s);
            ptrs[slot] = p;
            sizes[slot] = sz;
            seeds[slot] = s;
        }
    }

    for (int i = 0; i < 256; i++) {
        if (ptrs[i]) {
            check_pattern(ptrs[i], sizes[i], seeds[i]);
            free(ptrs[i]);
        }
    }
    return NULL;
}

int main(void) {
    /* 1. Explicit realloc UAF regression: grow, shrink > 4KB, shrink < 4KB */
    unsigned char *a = malloc(8192);
    assert(a != NULL);
    fill_pattern(a, 8192, 0x42);

    a = realloc(a, 24576);
    assert(a != NULL);
    check_pattern(a, 8192, 0x42);
    fill_pattern(a, 24576, 0x55);

    a = realloc(a, 6000);
    assert(a != NULL);
    check_pattern(a, 6000, 0x55);

    a = realloc(a, 1024); /* cross below HOOK_THRESHOLD */
    assert(a != NULL);
    check_pattern(a, 1024, 0x55);
    free(a);

    /* 2. Anonymous mmap / munmap */
    unsigned char *m = mmap(NULL, 16384, PROT_READ | PROT_WRITE,
                            MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    assert(m != MAP_FAILED);
    fill_pattern(m, 16384, 0x77);
    check_pattern(m, 16384, 0x77);
    assert(munmap(m, 16384) == 0);

    /* 3. Multithreaded churn across 4 threads */
    pthread_t th[4];
    for (int i = 0; i < 4; i++) assert(pthread_create(&th[i], NULL, worker, (void *)(intptr_t)i) == 0);
    for (int i = 0; i < 4; i++) assert(pthread_join(th[i], NULL) == 0);

    printf("cpool_hook_test: ALL PASSED\n");
    return 0;
}
