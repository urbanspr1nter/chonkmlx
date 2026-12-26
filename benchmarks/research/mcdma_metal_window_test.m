/* SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright 2026 Roger Ngo
 * SPDX-FileCopyrightText: MCDMA contributors (developed by Ash Hart)
 * Diagnostic: can Metal access a libmcdma-fabric registered window via mcdma_rpc_metal_wrap,
 * See THIRD_PARTY_NOTICES.md for MCDMA/TensorFold (Apache-2.0) attribution.
 * This standalone diagnostic is original code inspired by MCDMA's rpc/metal_poll.m
 * resident-polling test; see LICENSES/Apache-2.0.txt.
 * and can a resident Metal kernel observe concurrent CPU writes to the shared window?
 *
 * Build on a Mac (MCDMA checkout at /tmp/mcdma):
 *   cc -std=c11 -O2 -fobjc-arc -I/tmp/mcdma/rpc -o /tmp/mcdma_metal_window_test \
 *      benchmarks/research/mcdma_metal_window_test.m /tmp/mcdma/rpc/libmcdma_rpc_metal.m \
 *      -framework Metal -framework Foundation
 *
 * Run: /tmp/mcdma_metal_window_test [wrap=1|new=0|wc=2] [volatile=0|1|memflags=2] [spin_rounds]
 *
 * Observed on M5 Ultra / macOS 27.2.1:
 *   - read_test/write_test pass with mcdma_rpc_metal_wrap (and with plain shared MTLBuffers):
 *     the GPU can read host-initialized window bytes and write bytes the host sees after wait.
 *   - spin_test fails: a resident kernel never sees a concurrent host flag write (20M polls,
 *     even with atomic/volatile loads and CPU cache write-combined mode). This matches MCDMA's
 *     `metal-poll cpu` / `metal-poll nic-gpu` failures on the same machines.
 */
#import <Metal/Metal.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include "mcdma_rpc.h"

static const char *src =
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"kernel void read_test(device const uint* in [[buffer(0)]], device uint* out [[buffer(1)]], constant uint& n [[buffer(2)]], uint tid [[thread_position_in_grid]]) {\n"
"  if (tid == 0) { uint s = 0; for (uint i = 0; i < n; ++i) s += in[i]; out[0] = s; }\n"
"}\n"
"kernel void write_test(device uint* buf [[buffer(0)]], constant uint& n [[buffer(1)]], constant uint& val [[buffer(2)]], uint tid [[thread_position_in_grid]]) {\n"
"  if (tid == 0) { for (uint i = 0; i < n; ++i) buf[i] = val; }\n"
"}\n"
"kernel void spin_atomic(device atomic_uint* flag [[buffer(0)]], device uint* out [[buffer(1)]], constant uint& lim [[buffer(2)]], uint tid [[thread_position_in_grid]]) {\n"
"  if (tid == 0) { uint i = 0; while (atomic_load_explicit(flag, memory_order_relaxed) != 1u && i < lim) ++i; out[0] = i; }\n"
"}\n"
"kernel void spin_volatile(device volatile uint* flag [[buffer(0)]], device uint* out [[buffer(1)]], constant uint& lim [[buffer(2)]], uint tid [[thread_position_in_grid]]) {\n"
"  if (tid == 0) { uint i = 0; while (flag[0] != 1u && i < lim) ++i; out[0] = i; }\n"
"}\n"
"kernel void spin_memflags(device atomic_uint* flag [[buffer(0)]], device uint* out [[buffer(1)]], constant uint& lim [[buffer(2)]], uint tid [[thread_position_in_grid]]) {\n"
"  if (tid == 0) { uint i = 0; while (atomic_load_explicit(flag, memory_order_relaxed, mem_flags::mem_device) != 1u && i < lim) ++i; out[0] = i; }\n"
"}\n";

static int run_case(int wrap_mode, int spin_mode, int rounds) {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) { printf("no metal device\n"); return 1; }
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:src]
                                           options:[MTLCompileOptions new] error:&err];
    if (!lib) { printf("compile failed: %s\n", err ? err.localizedDescription.UTF8String : "?"); return 1; }
    id<MTLFunction> f_read = [lib newFunctionWithName:@"read_test"];
    id<MTLFunction> f_write = [lib newFunctionWithName:@"write_test"];
    const char *spin_name = spin_mode == 1 ? "spin_volatile" : (spin_mode == 2 ? "spin_memflags" : "spin_atomic");
    id<MTLFunction> f_spin = [lib newFunctionWithName:[NSString stringWithUTF8String:spin_name]];
    id<MTLComputePipelineState> p_read = [dev newComputePipelineStateWithFunction:f_read error:&err];
    id<MTLComputePipelineState> p_write = [dev newComputePipelineStateWithFunction:f_write error:&err];
    id<MTLComputePipelineState> p_spin = [dev newComputePipelineStateWithFunction:f_spin error:&err];
    id<MTLCommandQueue> q = [dev newCommandQueue];
    if (!p_read || !p_write || !p_spin || !q) {
        printf("pipeline failed: %s\n", err ? err.localizedDescription.UTF8String : "?");
        return 1;
    }
    const uint32_t N = 4096;  /* 16 KiB */
    void *mem = NULL;
    if (posix_memalign(&mem, 16384, 65536)) return 1;
    memset(mem, 0, 65536);
    for (uint32_t i = 0; i < N; ++i) ((uint32_t *)mem)[i] = i + 1;
    id<MTLBuffer> buf = nil;
    void *raw = NULL;
    if (wrap_mode == 1) {
        raw = mcdma_rpc_metal_wrap(mem, 65536);
        buf = (__bridge id<MTLBuffer>)raw;
        if (!buf) { printf("wrap failed\n"); return 1; }
    } else if (wrap_mode == 2) {
        buf = [dev newBufferWithBytesNoCopy:mem length:65536
                                    options:(MTLResourceStorageModeShared | MTLResourceCPUCacheModeWriteCombined)
                                deallocator:nil];
        if (!buf) { printf("write-combined wrap failed\n"); return 1; }
    } else {
        buf = [dev newBufferWithBytes:mem length:65536 options:MTLResourceStorageModeShared];
    }
    uint32_t *host = (uint32_t *)[buf contents];
    id<MTLBuffer> outbuf = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];

    {
        uint32_t n = N;
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:p_read];
        [e setBuffer:buf offset:0 atIndex:0];
        [e setBuffer:outbuf offset:0 atIndex:1];
        [e setBytes:&n length:4 atIndex:2];
        [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        uint32_t got = ((uint32_t *)[outbuf contents])[0];
        uint64_t want = (uint64_t)N * (N + 1) / 2;
        printf("read_test(mode=%d): got=%u want=%llu %s\n", wrap_mode, got,
               (unsigned long long)want, got == (uint32_t)want ? "OK" : "BAD");
    }
    {
        uint32_t n = N, val = 0x12345678;
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:p_write];
        [e setBuffer:buf offset:0 atIndex:0];
        [e setBytes:&n length:4 atIndex:1];
        [e setBytes:&val length:4 atIndex:2];
        [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        printf("write_test(mode=%d): host sees 0x%x %s\n", wrap_mode, host[0],
               host[0] == val ? "OK" : "BAD");
    }
    for (int r = 0; r < rounds; ++r) {
        memset(host, 0, 65536);
        uint32_t lim = 20000000u;
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:p_spin];
        [e setBuffer:buf offset:0 atIndex:0];
        [e setBuffer:outbuf offset:0 atIndex:1];
        [e setBytes:&lim length:4 atIndex:2];
        [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        [e endEncoding];
        [cb commit];
        usleep(5000);  /* time for the resident kernel to enter its loop */
        __atomic_store_n(&host[0], 1u, __ATOMIC_RELEASE);
        [cb waitUntilCompleted];
        uint32_t spins = ((uint32_t *)[outbuf contents])[0];
        printf("spin_test(mode=%d,spin=%d,round=%d): spins=%u saw_update=%s\n",
               wrap_mode, spin_mode, r, spins, spins < lim ? "YES" : "NO");
    }
    if (raw) mcdma_rpc_metal_release(raw);
    free(mem);
    return 0;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        setbuf(stdout, NULL);
        int wrap_mode = argc > 1 ? atoi(argv[1]) : 1;
        int spin_mode = argc > 2 ? atoi(argv[2]) : 0;
        int rounds = argc > 3 ? atoi(argv[3]) : 1;
        return run_case(wrap_mode, spin_mode, rounds);
    }
}
