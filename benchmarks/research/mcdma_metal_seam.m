/* SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright 2026 Roger Ngo
 * SPDX-FileCopyrightText: MCDMA contributors (developed by Ash Hart)
 * Standalone TP=2 all-reduce seam prototype:
 * See THIRD_PARTY_NOTICES.md for MCDMA/TensorFold (Apache-2.0) attribution.
 * Helpers clock_ns, report and await_flag are adapted from MCDMA
 * rpc/fabric_check.c (developed by Ash Hart, Apache-2.0); the host-relay /
 * Metal SharedEvent seam design is informed by TensorFold's Mac-pair work
 * (no TensorFold source is copied). See LICENSES/Apache-2.0.txt and
 * LICENSES/TensorFold-NOTICE.txt.
 *   GPU produce -> MTLSharedEvent posted -> host MCDMA write_signal -> peer flag
 *   -> host sets landed SharedEvent -> GPU consume (fused all-reduce + RMSNorm)
 *   using an MCDMA-registered window wrapped as Metal buffer.
 *
 * This MLX-independent seam experiment measures the
 * per-collective cost of a TensorFold-style host-relay + Metal SharedEvent seam
 * without MLX scheduler overhead.  One command buffer carries ROUNDS seams.
 *
 * Build on a Mac with MCDMA built at /tmp/mcdma:
 *   cc -std=c11 -O2 -fobjc-arc -I/tmp/mcdma/rpc \
 *      -o /tmp/mcdma_metal_seam benchmarks/research/mcdma_metal_seam.m \
 *      /tmp/mcdma/rpc/libmcdma_rpc_metal.m \
 *      -L/tmp/mcdma/build/rpc -lmcdma-fabric -lpthread \
 *      -framework Metal -framework Foundation
 *   install_name_tool -change /usr/local/lib/libmcdma-fabric.dylib \
 *      /tmp/mcdma/build/rpc/libmcdma-fabric.dylib /tmp/mcdma_metal_seam
 *
 * Run on both Macs (same NAME, ROUNDS; VIA names peer IP on en3; GID auto or 1):
 *   MCDMA_FABRIC_QOS=1 /tmp/mcdma_metal_seam rdma_en3 auto en3/10.0.0.2 7530 seam 0 200
 *   MCDMA_FABRIC_QOS=1 /tmp/mcdma_metal_seam rdma_en3 auto en3/10.0.0.1 7530 seam 1 200
 *
 * Optional args: [ROUNDS [DIM]] default 200 rounds, DIM=3072 half elements
 * (6144-byte payload, matching 3072 BF16 TP hidden).
 *
 * Observed on M5 Ultra/macOS 27.2.1: see docs/MCDMA_RESEARCH.md §7.
 */
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include "mcdma_fabric.h"
#include "mcdma_rpc.h"

#include <errno.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define PAGE 16384ull
#define SLOT (16ull << 10)          /* 16 KiB per half slot; payload <= SLOT - 64 */
#define SEND_BASE 0ull
#define RECV_BASE (3 * SLOT)
#define FLAG (6 * SLOT)             /* one u64 flag word in each window */
#define WINDOW (6 * SLOT + PAGE)    /* 7 * 16 KiB */
#define WS_ROOM 64ull
#define SECOND 1000000000ull

static uint64_t clock_ns(void) {
    return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
}

static int report(int status, const char *what) {
    if (status) fprintf(stderr, "mcdma-metal-seam: %s failed with status %d\n", what, status);
    return status;
}

static int await_flag(struct mcdma_fabric_peer *peer, const unsigned char *win, uint64_t value,
                      uint64_t timeout_ns) {
    const uint64_t *word = (const uint64_t *)(const void *)(win + FLAG);
    uint64_t deadline = clock_ns() + timeout_ns;
    for (unsigned spins = 1; __atomic_load_n(word, __ATOMIC_ACQUIRE) < value; ++spins) {
        if (spins % 4096) continue;
        char why[96];
        if (mcdma_fabric_peer_status(peer, why, sizeof(why))) {
            fprintf(stderr, "mcdma-metal-seam: peer down: %s\n", why);
            return MCDMA_FABRIC_PEER;
        }
        if (clock_ns() > deadline) return MCDMA_FABRIC_TIMEOUT;
    }
    return MCDMA_FABRIC_OK;
}

static const char *kernel_src =
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"kernel void produce(device half* buf [[buffer(0)]], constant uint& n [[buffer(1)]],\n"
"                    constant uint& rank [[buffer(2)]], uint tid [[thread_position_in_grid]]) {\n"
"  if (tid < n) buf[tid] = half(float(rank + 1u));\n"
"}\n"
"kernel void consume(device const half* local [[buffer(0)]],\n"
"                    device const half* peer [[buffer(1)]],\n"
"                    device const half* norm_w [[buffer(2)]],\n"
"                    device half* out [[buffer(3)]],\n"
"                    constant uint& n [[buffer(4)]], uint tid [[thread_position_in_threadgroup]]) {\n"
"  threadgroup float red[256];\n"
"  float vals[16];\n"
"  float acc = 0.0f;\n"
"  for (uint k = 0; k < 16; ++k) {\n"
"    uint i = tid + k * 256u;\n"
"    if (i < n) {\n"
"      float v = float(local[i]) + float(peer[i]);\n"
"      vals[k] = v;\n"
"      acc += v * v;\n"
"    } else {\n"
"      vals[k] = 0.0f;\n"
"    }\n"
"  }\n"
"  red[tid] = acc;\n"
"  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"  for (uint s = 128; s > 0; s >>= 1) {\n"
"    if (tid < s) red[tid] += red[tid + s];\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"  }\n"
"  float scale = rsqrt(red[0] / float(n) + 1e-5f);\n"
"  for (uint k = 0; k < 16; ++k) {\n"
"    uint i = tid + k * 256u;\n"
"    if (i < n) out[i] = half(vals[k] * scale * float(norm_w[i]));\n"
"  }\n"
"}\n";

int main(int argc, char **argv) {
    @autoreleasepool {
        setbuf(stdout, NULL);
        if (argc < 7 || argc > 9) {
            fprintf(stderr,
                    "usage: %s DEVICE GID_INDEX VIA PORT NAME RANK [ROUNDS [DIM]]\n"
                    "  GID_INDEX: auto or index (1 typical on Thunderbolt)\n",
                    argv[0]);
            return 2;
        }
        const char *device = argv[1];
        int gid = -1;
        if (strcmp(argv[2], "auto") != 0) {
            char *end = NULL;
            long g = strtol(argv[2], &end, 10);
            if (!*argv[2] || *end || g < 0 || g > INT_MAX) return 2;
            gid = (int)g;
        }
        const char *via = argv[3];
        char *end = NULL;
        unsigned long port_ul = strtoul(argv[4], &end, 10);
        if (!*argv[4] || *end || port_ul < 1 || port_ul > 65535) return 2;
        unsigned long rank_ul = strtoul(argv[6], &end, 10);
        if (!*argv[6] || *end || rank_ul > 1) return 2;
        unsigned rank = (unsigned)rank_ul;
        unsigned long rounds_ul = argc > 7 ? strtoul(argv[7], &end, 10) : 200;
        if (argc > 7 && (!*argv[7] || *end || rounds_ul == 0 || rounds_ul > 1000000)) return 2;
        unsigned dim = argc > 8 ? (unsigned)strtoul(argv[8], &end, 10) : 3072;
        if (argc > 8 && (!*argv[8] || *end || dim == 0 || dim > 4096)) return 2;
        uint32_t rounds = (uint32_t)rounds_ul;
        size_t payload = (size_t)dim * 2;

        setenv("MCDMA_FABRIC_QOS", getenv("MCDMA_FABRIC_QOS") ? getenv("MCDMA_FABRIC_QOS") : "1", 0);

        id<MTLCommandBuffer> cb = nil;
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { fprintf(stderr, "no Metal device\n"); return 1; }
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kernel_src]
                                               options:[MTLCompileOptions new] error:&err];
        if (!lib) {
            fprintf(stderr, "Metal compile failed: %s\n", err ? err.localizedDescription.UTF8String : "?");
            return 1;
        }
        id<MTLFunction> f_produce = [lib newFunctionWithName:@"produce"];
        id<MTLFunction> f_consume = [lib newFunctionWithName:@"consume"];
        id<MTLComputePipelineState> p_produce = [dev newComputePipelineStateWithFunction:f_produce error:&err];
        id<MTLComputePipelineState> p_consume = [dev newComputePipelineStateWithFunction:f_consume error:&err];
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        if (!p_produce || !p_consume || !queue) {
            fprintf(stderr, "Metal pipeline failed: %s\n", err ? err.localizedDescription.UTF8String : "?");
            return 1;
        }
        id<MTLSharedEvent> posted = [dev newSharedEvent];
        id<MTLSharedEvent> landed = [dev newSharedEvent];
        if (!posted || !landed) { fprintf(stderr, "newSharedEvent failed\n"); return 1; }
        // norm weights all 1.0 half
        id<MTLBuffer> norm_buf = [dev newBufferWithLength:(size_t)dim * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> out_buf = [dev newBufferWithLength:(size_t)dim * 2 options:MTLResourceStorageModeShared];
        uint16_t *norm_host = (uint16_t *)[norm_buf contents];
        uint16_t *out_host = (uint16_t *)[out_buf contents];
        for (unsigned i = 0; i < dim; ++i) norm_host[i] = 0x3c00u; // half 1.0
        memset(out_host, 0, (size_t)dim * 2);

        unsigned char *win = NULL;
        if (posix_memalign((void **)&win, PAGE, WINDOW)) { fprintf(stderr, "posix_memalign failed\n"); return 1; }
        memset(win, 0, WINDOW);
        void *wrapped = mcdma_rpc_metal_wrap(win, WINDOW);
        id<MTLBuffer> wbuf = (__bridge id<MTLBuffer>)wrapped;
        if (!wbuf) { fprintf(stderr, "mcdma_rpc_metal_wrap failed\n"); return 1; }

        struct mcdma_fabric *fabric = NULL;
        struct mcdma_fabric_peer *peer = NULL;
        int rc = 1;
        if (report(mcdma_fabric_open(device, gid, 4096, win, WINDOW, -1, 0,
                                     MCDMA_FABRIC_PROGRESS_THREAD, &fabric), "open") ||
            report(mcdma_fabric_connect(fabric, via, (int)port_ul, 0, argv[5], 120 * SECOND, &peer), "connect")) {
            goto done;
        }
        printf("mcdma-metal-seam: rank %u connected device=%s gid=%d rounds=%u dim=%u payload=%zu "
               "qos=%s\n", rank, device, gid, rounds, dim, payload,
               getenv("MCDMA_FABRIC_QOS") ? getenv("MCDMA_FABRIC_QOS") : "unset");

        // Build one command buffer with `rounds` seams.
        cb = [queue commandBuffer];
        for (uint32_t r = 1; r <= rounds; ++r) {
            uint32_t parity = r % 3u;
            uint64_t src_off = SEND_BASE + parity * SLOT + WS_ROOM;
            uint64_t dst_off = RECV_BASE + parity * SLOT;
            // produce this rank's partial into local send slot
            id<MTLComputeCommandEncoder> e1 = [cb computeCommandEncoder];
            [e1 setComputePipelineState:p_produce];
            [e1 setBuffer:wbuf offset:src_off atIndex:0];
            [e1 setBytes:&dim length:4 atIndex:1];
            [e1 setBytes:&rank length:4 atIndex:2];
            uint32_t tg = (dim + 255) / 256;
            [e1 dispatchThreadgroups:MTLSizeMake(tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [e1 endEncoding];
            [cb encodeSignalEvent:posted value:(uint64_t)r];
            [cb encodeWaitForEvent:landed value:(uint64_t)r];
            // consume: local send + peer recv (peer landed at dst_off in our window)
            id<MTLComputeCommandEncoder> e2 = [cb computeCommandEncoder];
            [e2 setComputePipelineState:p_consume];
            [e2 setBuffer:wbuf offset:src_off atIndex:0];
            [e2 setBuffer:wbuf offset:dst_off atIndex:1];
            [e2 setBuffer:norm_buf offset:0 atIndex:2];
            [e2 setBuffer:out_buf offset:0 atIndex:3];
            [e2 setBytes:&dim length:4 atIndex:4];
            [e2 dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [e2 endEncoding];
        }
        uint64_t began = clock_ns();
        [cb commit];
        uint64_t t_post_wait = 0, t_send = 0, t_flag_wait = 0, t_land = 0;
        for (uint32_t r = 1; r <= rounds; ++r) {
            uint64_t t0 = clock_ns();
            [posted waitUntilSignaledValue:(uint64_t)r timeoutMS:1000];
            uint64_t t1 = clock_ns();
            uint32_t parity = r % 3u;
            uint64_t src_off = SEND_BASE + parity * SLOT + WS_ROOM;
            uint64_t dst_off = RECV_BASE + parity * SLOT;
            if (report(mcdma_fabric_write_signal(peer, src_off, dst_off, payload, FLAG, r),
                       "write_signal")) {
                [cb waitUntilCompleted];
                goto done;
            }
            uint64_t t2 = clock_ns();
            if (report(await_flag(peer, win, r, 10 * SECOND), "wait peer flag")) {
                [cb waitUntilCompleted];
                goto done;
            }
            uint64_t t3 = clock_ns();
            [landed setSignaledValue:(uint64_t)r];
            uint64_t t4 = clock_ns();
            t_post_wait += t1 - t0;
            t_send += t2 - t1;
            t_flag_wait += t3 - t2;
            t_land += t4 - t3;
        }
        [cb waitUntilCompleted];
        uint64_t elapsed = clock_ns() - began;
        uint64_t t_relay = t_post_wait + t_send + t_flag_wait + t_land;
        if (cb.status != MTLCommandBufferStatusCompleted) {
            fprintf(stderr, "mcdma-metal-seam: command buffer failed status=%ld err=%s\n",
                    (long)cb.status, cb.error ? cb.error.localizedDescription.UTF8String : "?");
            goto done;
        }
        double us_per_round = (double)elapsed / 1e3 / (double)rounds;
        double ready_us = (double)t_relay / 1e3 / (double)rounds;
        // Verify fused output from the last round (both partials are 1 and 2 -> sum 3 -> RMSNorm 1)
        float max_dev = 0.0f;
        for (unsigned i = 0; i < dim; ++i) {
            // half to float (approx; expected 1.0)
            uint16_t h = out_host[i];
            // decode half
            uint32_t sign = (h >> 15) & 1u;
            uint32_t exp = (h >> 10) & 0x1fu;
            uint32_t mant = h & 0x3ffu;
            float v;
            if (exp == 0) v = (float)mant * 5.960464477539063e-8f;
            else if (exp == 31) v = 0.0f;
            else {
                uint32_t bits = ((exp + 112u) << 23) | (mant << 13);
                memcpy(&v, &bits, 4);
            }
            if (sign) v = -v;
            float d = v - 1.0f;
            if (d < 0) d = -d;
            if (d > max_dev) max_dev = d;
        }
        printf("mcdma-metal-seam: rank %u rounds=%u dim=%u payload=%zu "
               "seam_total_us_per_round=%.2f relay_us=%.2f "
               "(post=%.2f send=%.2f flag=%.2f land=%.2f) "
               "total_ms=%.2f max_out_dev=%.4f %s\n",
               rank, rounds, dim, payload, us_per_round, ready_us,
               (double)t_post_wait / 1e3 / rounds, (double)t_send / 1e3 / rounds,
               (double)t_flag_wait / 1e3 / rounds, (double)t_land / 1e3 / rounds,
               (double)elapsed / 1e6, max_dev, max_dev < 0.02f ? "OK" : "BAD");
        rc = max_dev < 0.02f ? 0 : 1;
done:
        [landed setSignaledValue:(uint64_t)(rounds + 1)]; // release any leftover GPU wait
        if (peer) mcdma_fabric_disconnect(&peer);
        if (fabric) mcdma_fabric_close(&fabric);
        if (wrapped) mcdma_rpc_metal_release(wrapped);
        free(win);
        return rc;
    }
}
