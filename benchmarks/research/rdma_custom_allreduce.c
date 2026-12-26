/* SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright 2026 Roger Ngo
 * SPDX-FileCopyrightText: MCDMA contributors (developed by Ash Hart)
 * Host-spin custom all-reduce prototype over libmcdma-fabric (MCDMA ABI 1).
 * Uses the MCDMA ABI / TensorFold-inspired research notes; see THIRD_PARTY_NOTICES.md.
 * Portions adapted from MCDMA rpc/fabric_check.c (https://github.com/ashhart/MCDMA,
 * developed by Ash Hart, Apache-2.0): clock_ns, expected/fill/wrong, report,
 * await_word, by_value and number helpers. See LICENSES/Apache-2.0.txt.
 *
 * The two ranks exchange fixed-size partials (default 6144 bytes = 3072 BF16
 * hidden values, plus larger TP batch/MoE sizes) with one fused
 * mcdma_fabric_write_signal per step and spin-wait on the peer's flag word.
 * No MLX JACCL, no daemon, no CPU stream handoff.
 *
 * Build on a Mac with MCDMA built (`make -C /path/to/MCDMA/rpc`):
 *   cc -std=c11 -O2 -Wall -Wextra -I/path/to/MCDMA/rpc \
 *      -L/path/to/MCDMA/build/rpc \
 *      -o rdma_custom_allreduce benchmarks/research/rdma_custom_allreduce.c \
 *      -lmcdma-fabric -lpthread
 * The MCDMA dylib's install name is /usr/local/lib/libmcdma-fabric.dylib by default.
 * Either `make -C rpc PREFIX=$HOME/.local install` (or /usr/local with sudo), or patch the
 * binary: install_name_tool -change /usr/local/lib/libmcdma-fabric.dylib \
 *   /path/to/MCDMA/build/rpc/libmcdma-fabric.dylib rdma_custom_allreduce
 *
 * Run on both Macs (same NAME, ROUNDS, SIZES, MODE; each VIA names the peer's IP
 * on the Thunderbolt interface; GID_INDEX is "auto" or an index such as 1):
 *   ./rdma_custom_allreduce rdma_en3 auto en3/10.0.0.2 7500 cust 0 1000
 *   ./rdma_custom_allreduce rdma_en3 auto en3/10.0.0.1 7500 cust 1 1000
 *
 * Optional args: [ROUNDS [SIZES [MODE]]]
 *   SIZES: comma-separated byte counts (must be <= 32704), default "6144,12288,14336"
 *   MODE:  "exchange" (default, time write_signal -> peer flag)
 *          "sum" (also add local+peer BF16 results in the host and time the sum)
 */
#ifdef __APPLE__
#define _DARWIN_C_SOURCE 1
#else
#define _DEFAULT_SOURCE 1
#endif
#include "mcdma_fabric.h"

#include <errno.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define PAGE 16384ull
#define SLOT (32ull << 10)          /* 3 source + 3 destination slots, payload max SLOT - 64 */
#define DST_BASE 0ull
#define SRC_BASE (3 * SLOT)
#define FLAG (6 * SLOT)             /* one monotonic u64 flag word in each window */
#define WINDOW (6 * SLOT + PAGE)    /* page-aligned: 13 * 16 KiB */
#define SECOND 1000000000ull

static uint64_t clock_ns(void) {
#ifdef __APPLE__
    return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
#else
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC_RAW, &t);
    return (uint64_t)t.tv_sec * SECOND + (uint64_t)t.tv_nsec;
#endif
}

static uint64_t expected(uint64_t round, int rank, uint64_t i) {
    return (round << 32 | (uint64_t)rank << 31) ^ (i * 0x9e3779b97f4a7c15ull);
}

static void fill(unsigned char *p, uint64_t len, uint64_t round, int rank) {
    for (uint64_t i = 0; i * 8 < len; ++i) {
        uint64_t w = expected(round, rank, i);
        memcpy(p + i * 8, &w, len - i * 8 < 8 ? len - i * 8 : 8);
    }
}

static uint64_t wrong(const unsigned char *p, uint64_t len, uint64_t round, int rank) {
    uint64_t bad = 0;
    for (uint64_t i = 0; i * 8 < len; ++i) {
        uint64_t w = expected(round, rank, i);
        bad += memcmp(p + i * 8, &w, len - i * 8 < 8 ? len - i * 8 : 8) != 0;
    }
    return bad;
}

static uint64_t src_off(uint64_t n) {
    return SRC_BASE + (n % 3) * SLOT + MCDMA_FABRIC_WS_ROOM;
}
static uint64_t dst_off(uint64_t n) { return DST_BASE + (n % 3) * SLOT; }

static int report(int status, const char *what) {
    if (status) fprintf(stderr, "rdma-custom-allreduce: %s failed with status %d\n", what, status);
    return status;
}

/* Spin directly on a word in our registered window; progress threads place incoming writes. */
static int await_word(struct mcdma_fabric *f, struct mcdma_fabric_peer *p, const unsigned char *w,
                      uint64_t off, uint64_t value, uint64_t timeout_ns) {
    (void)f;
    const uint64_t *word = (const uint64_t *)(const void *)(w + off);
    uint64_t deadline = clock_ns() + timeout_ns;
    for (unsigned spins = 1; __atomic_load_n(word, __ATOMIC_ACQUIRE) < value; ++spins) {
        if (spins % 4096) continue;
        char why[96];
        if (mcdma_fabric_peer_status(p, why, sizeof(why))) {
            fprintf(stderr, "rdma-custom-allreduce: peer down: %s\n", why);
            return MCDMA_FABRIC_PEER;
        }
        if (clock_ns() > deadline) return MCDMA_FABRIC_TIMEOUT;
    }
    return MCDMA_FABRIC_OK;
}

/* Fast BF16 -> FP32 -> BF16(RNE) add for a small vector. Input bytes are two BF16
 * values per uint32; output is written as BF16 little-endian in the same layout. */
static void sum_bf16(const unsigned char *a, const unsigned char *b, unsigned char *out, size_t len) {
    size_t n = len / 2;
    for (size_t i = 0; i < n; ++i) {
        uint16_t ha, hb;
        memcpy(&ha, a + 2 * i, 2);
        memcpy(&hb, b + 2 * i, 2);
        uint32_t ua = (uint32_t)ha << 16;
        uint32_t ub = (uint32_t)hb << 16;
        float fa, fb;
        memcpy(&fa, &ua, 4);
        memcpy(&fb, &ub, 4);
        float s = fa + fb;
        uint32_t us;
        memcpy(&us, &s, 4);
        /* round to nearest even bf16, preserving NaN quietness */
        uint32_t lsb = (us >> 16) & 1u;
        uint32_t rounded = us + 0x7fffu + lsb;
        uint16_t ho = (uint16_t)(rounded >> 16);
        memcpy(out + 2 * i, &ho, 2);
    }
}

static int by_value(const void *a, const void *b) {
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return x < y ? -1 : x > y;
}

static int number(const char *s, uint64_t max, uint64_t *out) {
    char *end;
    if (!s || !*s || *s == '-') return 0;
    errno = 0;
    unsigned long long n = strtoull(s, &end, 10);
    if (errno || *end || n > max) return 0;
    *out = n;
    return 1;
}

static int parse_sizes(const char *s, uint64_t *sizes, int cap) {
    if (!s || !*s) return 0;
    int n = 0;
    while (*s) {
        char *end;
        errno = 0;
        unsigned long long v = strtoull(s, &end, 10);
        if (errno || end == s || v == 0 || v > SLOT - MCDMA_FABRIC_WS_ROOM) return 0;
        if (n >= cap) return 0;
        sizes[n++] = v;
        if (!*end) return n;
        if (*end != ',') return 0;
        s = end + 1;
        if (!*s) return 0;
    }
    return n;
}

int main(int argc, char **argv) {
    if (argc < 7 || argc > 10) {
        fprintf(stderr,
                "usage: %s DEVICE GID_INDEX VIA PORT NAME RANK [ROUNDS [SIZES [MODE]]]\n"
                "  GID_INDEX: auto or index (1 typical on Thunderbolt)\n"
                "  MODE: exchange (default) or sum\n",
                argv[0]);
        return 2;
    }
    const char *device = argv[1];
    int gid = -1;
    if (strcmp(argv[2], "auto") != 0) {
        uint64_t g = 0;
        if (!number(argv[2], INT_MAX, &g)) {
            fprintf(stderr, "bad GID_INDEX\n");
            return 2;
        }
        gid = (int)g;
    }
    const char *via = argv[3];
    uint64_t port = 0, rank_arg = 0;
    if (!number(argv[4], 65535, &port) || !port || !number(argv[6], 1, &rank_arg)) {
        fprintf(stderr, "bad PORT or RANK\n");
        return 2;
    }
    int rank = (int)rank_arg;
    uint64_t rounds = 1000;
    if (argc > 7 && !number(argv[7], UINT32_MAX, &rounds)) {
        fprintf(stderr, "bad ROUNDS\n");
        return 2;
    }
    uint64_t sizes[16];
    int n_sizes = 1;
    sizes[0] = 6144;
    if (argc > 8) {
        n_sizes = parse_sizes(argv[8], sizes, 16);
        if (n_sizes <= 0) {
            fprintf(stderr, "bad SIZES (comma-separated bytes <= %llu)\n",
                    (unsigned long long)(SLOT - MCDMA_FABRIC_WS_ROOM));
            return 2;
        }
    }
    int do_sum = 0;
    if (argc > 9) {
        if (strcmp(argv[9], "exchange") == 0) do_sum = 0;
        else if (strcmp(argv[9], "sum") == 0) do_sum = 1;
        else {
            fprintf(stderr, "MODE must be exchange or sum\n");
            return 2;
        }
    }

    setenv("MCDMA_FABRIC_QOS", getenv("MCDMA_FABRIC_QOS") ? getenv("MCDMA_FABRIC_QOS") : "1", 0);
    unsigned char *w = NULL;
    if (posix_memalign((void **)&w, PAGE, WINDOW)) {
        fprintf(stderr, "posix_memalign failed\n");
        return 1;
    }
    memset(w, 0, WINDOW);

    struct mcdma_fabric *f = NULL;
    struct mcdma_fabric_peer *p = NULL;
    int rc = 1;
    int status = mcdma_fabric_open(device, gid, 4096, w, WINDOW, -1, 0,
                                   MCDMA_FABRIC_PROGRESS_THREAD, &f);
    if (report(status, "open")) goto done;
    status = mcdma_fabric_connect(f, via, (int)port, 0, argv[5], 120 * SECOND, &p);
    if (report(status, "connect")) goto done;
    printf("rdma-custom-allreduce: rank %d connected over %s device=%s gid=%d links=%u procs=%u qos=%s\n",
           rank, mcdma_fabric_link(p) == MCDMA_FABRIC_THUNDERBOLT ? "thunderbolt" : "roce",
           device, gid, mcdma_fabric_link_count(p), mcdma_fabric_progress_threads(p),
           getenv("MCDMA_FABRIC_QOS") ? getenv("MCDMA_FABRIC_QOS") : "unset");
    fflush(stdout);

    uint64_t step = 0;
    unsigned char *sum_buf = malloc(SLOT);
    if (!sum_buf) goto done;

    for (int si = 0; si < n_sizes; ++si) {
        uint64_t len = sizes[si];
        if (rounds == 0) continue;
        uint64_t *t_flag = calloc(rounds, sizeof(uint64_t));
        uint64_t *t_total = do_sum ? calloc(rounds, sizeof(uint64_t)) : NULL;
        uint64_t *t_sum = do_sum ? calloc(rounds, sizeof(uint64_t)) : NULL;
        if (!t_flag || (do_sum && (!t_total || !t_sum))) {
            fprintf(stderr, "out of memory\n");
            free(t_flag); free(t_total); free(t_sum);
            goto done;
        }
        uint64_t bad = 0;
        for (uint64_t r = 0; r < rounds; ++r) {
            uint64_t n = ++step;
            unsigned char *src = w + src_off(n);
            unsigned char *dst = w + dst_off(n);
            fill(src, len, n, rank);
            uint64_t began = clock_ns();
            if (report(mcdma_fabric_write_signal(p, src_off(n), dst_off(n), len, FLAG, n),
                       "write_signal") ||
                report(await_word(f, p, w, FLAG, n, 10 * SECOND), "wait peer flag")) {
                free(t_flag); free(t_total); free(t_sum);
                goto done;
            }
            uint64_t flag_done = clock_ns();
            t_flag[r] = flag_done - began;
            bad += wrong(dst, len, n, !rank);
            if (do_sum) {
                uint64_t sum_began = clock_ns();
                sum_bf16(src, dst, sum_buf, len);
                uint64_t sum_done = clock_ns();
                t_sum[r] = sum_done - sum_began;
                t_total[r] = sum_done - began;
            }
        }
        qsort(t_flag, rounds, sizeof(uint64_t), by_value);
        double med_us = (double)t_flag[rounds / 2] / 1e3;
        double p99_us = (double)t_flag[(uint64_t)rounds * 99 / 100] / 1e3;
        double max_us = (double)t_flag[rounds - 1] / 1e3;
        double gbs = 2.0 * (double)len / ((double)t_flag[rounds / 2] / 1e9) / 1e9;
        printf("rdma-custom-allreduce: rank %d size=%llu rounds=%llu wrong_words=%llu "
               "flag_median_us=%.2f flag_p99_us=%.2f flag_max_us=%.2f gb_s=%.3f",
               rank, (unsigned long long)len, (unsigned long long)rounds,
               (unsigned long long)bad, med_us, p99_us, max_us, gbs);
        if (do_sum) {
            qsort(t_sum, rounds, sizeof(uint64_t), by_value);
            qsort(t_total, rounds, sizeof(uint64_t), by_value);
            printf(" sum_median_us=%.2f total_median_us=%.2f total_p99_us=%.2f",
                   (double)t_sum[rounds / 2] / 1e3,
                   (double)t_total[rounds / 2] / 1e3,
                   (double)t_total[(uint64_t)rounds * 99 / 100] / 1e3);
        }
        printf("\n");
        fflush(stdout);
        free(t_flag); free(t_total); free(t_sum);
    }
    free(sum_buf);
    if (report(mcdma_fabric_flush(p, 10 * SECOND), "final flush")) goto done;
    rc = 0;

done:
    if (p) mcdma_fabric_disconnect(&p);
    if (f) mcdma_fabric_close(&f);
    free(w);
    return rc;
}
