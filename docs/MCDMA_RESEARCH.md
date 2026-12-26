# MCDMA / TensorFold deep-dive notes (Phase 5)

> MCDMA/TensorFold research notes: upstream projects are Apache-2.0
> (TensorFold pre-0.6 code MIT); see `THIRD_PARTY_NOTICES.md` and `LICENSES/`.

This document records the full-source investigation of
[ashhart/MCDMA](https://github.com/ashhart/MCDMA) and
[ashhart/TensorFold](https://github.com/ashhart/TensorFold), plus the first
hardware results on our two M5 Ultra Mac Studios. It complements
[`docs/RDMA.md`](RDMA.md).

## 1. Full clones and build

Repos were cloned fully (shallow depth-1 with checkout, not blobless partial):

```bash
git clone --depth 1 --single-branch https://github.com/ashhart/MCDMA.git
git clone --depth 1 --single-branch https://github.com/ashhart/TensorFold.git
```

Sizes: MCDMA **6.3 MB**, TensorFold **332 MB** (~21,400 files).
Local copies: `/tmp/rdma-research/{mcdma,tensorfold}`;
MCDMA was copied to both Macs at `/tmp/mcdma`.

### MCDMA `rpc/` builds on macOS without root/kext/SIP

`make -C rpc -j4` builds cleanly on Mac Studio (stock Xcode command-line tools,
macOS 27.2.1) against Apple's system **`-lrdma`**:

- `build/rpc/libmcdma-fabric.dylib` — one-sided `write`, `write_signal`, `signal`,
  `flush`, `wait`, registered windows; supports Thunderbolt + N bonded links.
- `build/rpc/libmcdma-rpc.dylib` — link daemon client + `mcdma_rpc_metal_wrap()`.
- `build/rpc/fabric-check`, `mesh-check`, `metal-poll`, `mcdma-rpcd`, `rpc-echo`.

Important: MCDMA's kext/SIP/Recovery setup in its README is for the **ConnectX-5
provider** (Mac↔Spark QSFP/RoCE). The Thunderbolt-only `rpc/` tooling here builds
and runs unprivileged using Apple's built-in Thunderbolt RDMA verbs; no kext or
SIP change was needed on our Macs.

## 2. Hardware measurements on our two M5 Ultra Macs

Setup: one Thunderbolt 5 cable, `rdma_en3` on both, `en3` addresses `10.0.0.1`
(mac1) and `10.0.0.2` (mac2). MCDMA selected GID index 1 (IPv6 link-local) with
`gid_index=auto`; the IPv4-mapped GID is index 2 on mac1. Default MCDMA geometry:
1 physical device, **2 QPs per device**, 2 receive progress threads.

### `fabric-check` — pingpong, split write/signal, progress=0, library wait

Command on both ranks (200 rounds, every-byte verification):

```bash
# mac1 (rank 0)
./build/rpc/fabric-check rdma_en3 auto en3/10.0.0.2 7490 fctest 0 200 \
  64,4096,14336,1048576 0 0 split 0 library pingpong
# mac2 (rank 1)
./build/rpc/fabric-check rdma_en3 auto en3/10.0.0.1 7490 fctest 1 200 \
  64,4096,14336,1048576 0 0 split 0 library pingpong
```

Result: **PASS**, `wrong_words=0`, both ranks:

| Payload | Round-trip median | p99 | Effective GB/s (2*size/rtt) |
|---:|---:|---:|---:|
| 64 B | 37.58 µs | 99.71 µs | 0.003 |
| 4 KiB | 39.79 µs | 74.62 µs | 0.206 |
| 14 KiB | 41.29 µs | 87.21 µs | 0.694 |
| 1 MiB | 428.79 µs | 500.50 µs | 4.891 |

This is the library's default shell: two-sided Thunderbolt SEND/RECV path with
progress thread and library wait (blocking wait + wake), not the fastest mode.

### `fabric-check` — **swap pattern, combined `write_signal`, progress=1, spin wait**

This matches a TP engine's exchange more closely: both ranks write-and-signal at
once, then wait for each other's flag, spinning on the window word.

```bash
# mac1
./build/rpc/fabric-check rdma_en3 auto en3/10.0.0.2 7491 fctest2 0 200 \
  64,4096,14336,1048576 0 0 combined 1 spin swap
# mac2
./build/rpc/fabric-check rdma_en3 auto en3/10.0.0.1 7491 fctest2 1 200 \
  64,4096,14336,1048576 0 0 combined 1 spin swap
```

Result: **PASS**, `wrong_words=0`:

| Payload | Swap median | p99 | Effective GB/s |
|---:|---:|---:|---:|
| 64 B | **3.71 µs** | 29.88 µs | 0.035 |
| 4 KiB | **4.75 µs** | 12.04 µs | 1.725 |
| 14 KiB | **7.54 µs** | 18.58 µs | 3.802 |
| 1 MiB | 407.50 µs | 449.79 µs | 5.146 |

Our TP hidden vector is 3072 BF16 = **6 KiB** (12 KiB for B=2; packed MoE 7.5 KiB);
MCDMA host-spin exchange is therefore ~5–7 µs in this pattern, versus ~18 µs
observed per in-context MLX JACCL all-reduce. This is the strongest evidence so
far that a custom fabric collective can win, **before** accounting for GPU kernel
handoff.

### `metal-poll cpu` — preliminary failure (needs follow-up)

MCDMA's resident-kernel polling test (`metal-poll cpu ROUNDS`) failed twice on
mac1 (100 and 2000 rounds):

```text
metal-poll: cpu rounds=100 missed=1 line_timeouts=64 torn_lines=0 rtt_max_us=2000000.50 FAIL
```

64 lines timed out (2 s spin cap), no torn lines. This suggests a resident Metal
kernel did **not** observe CPU-written shared-ring words in our unprivileged SSH
run at the expected time. Possible causes: GPU scheduling/QoS when headless/SSH,
memory/coherence details of `newBufferWithBytesNoCopy`, or the test's CPU-thread
handshake. MCDMA's docs explicitly say Apple does not document whether a resident
Metal kernel sees such words; this is exactly what `metal-poll` is meant to
measure. **Do not assume GPU polling works until this is reproduced/debugged.**
Host-spin `fabric-check` works reliably, and host threads can still spin on words
GPU writes; the host↔GPU handoff design is the next thing to validate.

## 3. TensorFold deep dive

### 3.1 Mac↔Mac speed-up mode (`docs/speed-up-mode.md`)

- Both Macs hold the **whole model**; every prompt chunk and decode round is split
  between them over MCDMA (one or two bonded Thunderbolt cables).
- Tested with Qwen3.8-Flash-Next MLX-6bit (158 GB weights, ~172 GB/server per
  256 GB Mac) and Qwen3.8-27B; one reply at a time; greedy only.
- Results on two M5 Ultras over one TB5 cable (their published numbers):
  - Decode 179–390 tok/s depending content (code/edit/chat), 256-token replies.
  - Cold prompt prefill 7.8–7.9k tok/s at 32k and 64k tokens; first token
    0.25–0.30 s at 1k and 1.19–1.29 s at 8k.
  - MCDMA_FABRIC_QOS=1 (user-interactive progress threads) mattered a lot:
    with 36 busy threads on mac1, decode was 65 tok/s with QoS=0 vs 105 tok/s
    with QoS enabled. Both the server relay thread and MCDMA progress thread use
    user-interactive QoS.
- Answers are bit-identical at every draft depth between the pair (aside from
  fp32 reduction-order differences vs a single Mac).
- Current limit: one reply at a time (requests queue); known issue that a drafted
  request right after non-drafted can decode slower in speed-up mode.

### 3.2 Mac pair implementation (`zig/src/core/pair_rows*.zig`)

This is the real Mac speed-up transport, not the generic TP test path:

- `pair_rows_layout.zig`: registered window layout with:
  - two parity slots (`JOBS=4096`) for send/recv, each page-padded;
  - command input/output pages (`CMD_BYTES`, up to 262,144-token prompt command);
  - flag page (`FLAG`, `HELLO`, `CMD_FLAG`, `CMD_ACK`, `READY`, `FINGERPRINT` 5
    words, `BEAT`), sync page (`POSTED`, `FAILED`, `OBSERVED`), 16 KiB pages.
- `pair_rows.zig`:
  - GPU kernels `pair_stage`, `pair_gather`, `pair_argmax`, `pair_pick`.
  - A **seam** per exchange (`pair_rows_layout.seam`):
    ```
    fence.update; enc.end;
    commandBuffer.signaled(posted, x);
    commandBuffer.waitFor(landed, x);
    new encoder; fence.wait
    ```
    `posted`/`landed` are **Metal SharedEvents**. The comment says the event wait
    is a real scheduler hand-off, not a spin.
  - A host service thread relays each published seam over MCDMA:
    `posted` -> host reads bytes count -> MCDMA write/writeSignal -> waits on peer
    flag -> sets `landed` event for GPU.
  - Trace fields (`pair_rows_trace.zig`): `post_wait` (encode/commit lag),
    `submit` (MCDMA writeSignal), `peer_wait` (submit to peer flag). Comment says
    peer timeout 250 ms is 300× measured tail (p99 ~700 µs) and cold peer wait
    includes one-time Metal pipeline compile (1.07 s measured, 0.14 s warm).
  - This architecture explains TensorFold's shape of results: prefill/TTFT gains
    (chunks are large, GPU event/seam overhead amortized) vs modest decode gains
    (decode round is small, every seam pays GPU↔host SharedEvent handoff + host
    relay).
- `zig/src/fabric/collective.zig`: lockstep one-sided write collectives over
  MCDMA windows:
  - per step parity: for each sender one flag word `(step << 32 | len)` and a
    slot; `post` writes chunk then signals flag; `complete` spin-loads local flag
    words (`ep.local(flag)`), validates len, then flushes;
  - no atomics; deterministic rank-order FP32 reduce, BF16 round;
  - double-buffered parity slots allow one round of overlap;
  - `inline_barrier` encodes Metal shared-event barriers for GPU streams.
- `zig/src/fabric/packet.zig`: typed 64-byte-header full-span frames over
  sender-owned double buffers, credit returned only after receiver releases view;
  `write2Signal` fuses write+flag.
- `zig/src/fabric/sendrecv.zig` and `fabric_link.zig` `TwoSided`: Apple
  Thunderbolt RDMA is SEND/RECV-only (no RDMA write/read/atomics), so TensorFold
  has an explicit two-sided data/control path in addition to MCDMA's emulated
  one-sided windows.
- `zig/src/fabric/mcdma_sp.zig`: sequence-parallel **prefill** collectives:
  row-shard plans with 16-row alignment, SLC-sized column groups, BF16 All-Gather,
  EP/wo_a All-to-All, rank-fold Reduce-Scatter, deterministic rank-ordered FP32
  sums, double-buffered registered windows. This is the prefill-scalable portion
  of their design (our engine currently uses TP with all-reduce for both prefill
  and decode).
- `zig/src/xpu/tp.zig` has **XPU_TP_SPIN=1** on TP=2 (Intel XPU): device epoch
  flags, peer-store spin AllReduce, fused `tp2_allreduce_hc_norm_spin` (48 rows ×
  up to 2560 floats), no Level Zero events. So TensorFold already explores
  GPU-spin collectives on XPU, but its Mac pair path documented above still uses
  host relay + Metal SharedEvents.

## 4. Conclusions / implications for our engine

1. **MCDMA transport is usable now**: `libmcdma-fabric.dylib` compiles on our Macs
   without kext/SIP and `fabric-check` passes with byte verification. We do not
   need to write an RDMA verbs driver from scratch; we can write our collective
   protocol and Metal kernels against this library (and potentially extend it).
2. **Host-spin swap latency is promising**: MCDMA combined `write_signal` + spin
   gives ~4.75 µs for 4 KiB and ~7.5 µs for 14 KiB, compared to ~18 µs
   in-context MLX JACCL all-reduce. Even before solving GPU handoff, a custom
   host-collective path could plausibly cut collective cost 2–3× if integrated
   without extra copies/events.
3. **GPU handoff is the hard part**: our first `metal-poll cpu` run failed, so
   direct resident-Metal polling of RDMA/CPU-written window words is not yet
   proven on our machines. TensorFold's Mac pair also uses Metal SharedEvents
   with host relay (comments: real scheduler handoff, p99 ~700 µs at seam level),
   which bounds decode gains. Our plan should:
   - first reproduce/debug `metal-poll` (foreground/QoS/storage-mode variations,
     and `metal-poll nic-gpu`/`nic-send` with actual RDMA into the ring);
   - prototype a host-spin custom all-reduce over MCDMA windows driving a custom
     Metal add kernel via mapped buffers; measure end-to-end per-token vs MLX
     JACCL;
   - only then decide whether resident GPU polling/fused collectives are viable
     on Mac.
4. **Batch and prefill technique**: TensorFold's `mcdma_sp.zig` argues for
   sequence-parallel prefill collectives (row-sharded all-gather, reduce-scatter)
   instead of all-reducing the full hidden every layer; our batched decode result
   (TP2 aggregate +22% at B=4–8) and this prefill design are complementary.
5. **Prior art check**: TensorFold has a complete Mac pair over MCDMA and an XPU
   spin-AllReduce; we would not be first to combine RDMA with TP, nor first to
   explore spin collectives. We could still be early for a documented **MLX**
   engine with custom MCDMA-backed collectives/fused Metal kernels, and first/few
   to expose a GPU-pollable ring if our `metal-poll` investigation succeeds.

## 5. Artifacts / reproduction notes

- Local full clones: `/tmp/rdma-research/mcdma` (6.3 MB),
  `/tmp/rdma-research/tensorfold` (332 MB).
- Mac copies: `/tmp/mcdma` on mac1/mac2 (built `build/rpc/*`).
- MCDMA build: `make -C /tmp/mcdma/rpc -j4`.
- Fabric checks: logs `/tmp/fc0.log` (pingpong) and `/tmp/fc2_0.log` (swap) on
  mac1; both ranks exited 0 (`wrong_words=0`, `PASS`).
- Make sure both Macs' RDMA device (`rdma_en3`) has an IPv4 address on `en3` as
  described in `docs/RDMA.md`; `fabric-check --gids rdma_en3` confirmed active
  port, MTU 4096, GIDs index1 link-local and index2 `::ffff:10.0.0.1`.
- `MCDMA_FABRIC_QOS=1` should be set for production speed-up if using MCDMA
  progress threads (TensorFold sets it by default unless user overrides).
- If macOS asks a detached process for Local Network permission for RDMA, run it
  from a terminal/session or grant permission; `nohup`-detached processes may
  have packets dropped even when `fabric-check` passes (TensorFold docs).


## 6. Phase 6: standalone host-spin all-reduce + Metal window / polling tests

Artifacts added to the repository:

- `benchmarks/research/rdma_custom_allreduce.c` — standalone two-rank custom all-reduce
  prototype over `libmcdma-fabric` ABI 1. It allocates a 208 KiB page-aligned window
  (3 source + 3 destination slots of 32 KiB, one monotonic flag word), opens with
  `MCDMA_FABRIC_PROGRESS_THREAD`, connects with `mcdma_fabric_connect`, and for each
  round does one `mcdma_fabric_write_signal` (source slot → peer destination slot,
  flag value = round), spins directly on its own flag word with acquire loads
  (checking `mcdma_fabric_peer_status` every 4096 spins), verifies every received
  byte, and optionally sums the two BF16 partials on the host into a local buffer.
  It reserves the 64-byte `MCDMA_FABRIC_WS_ROOM` before each source slot.
- `benchmarks/research/mcdma_metal_window_test.m` — Objective-C/Metal diagnostic that wraps
  a 64 KiB aligned window with `mcdma_rpc_metal_wrap` (and plain shared /
  write-combined `MTLBuffer` variants) and tests GPU read, GPU write, and a resident
  kernel spin-polling a CPU-written flag.

### 6.1 Build note for `libmcdma-fabric.dylib`

On our builds `make -C rpc` leaves the dylib install name as
`/usr/local/lib/libmcdma-fabric.dylib`. Linking with `-L.../build/rpc -lmcdma-fabric`
records that absolute install name; `DYLD_LIBRARY_PATH`/rpath did not override it in
our test. Either install with `make -C rpc PREFIX=... install` (or `/usr/local` with
sudo) or patch the produced binary:

```bash
install_name_tool -change /usr/local/lib/libmcdma-fabric.dylib \
  /tmp/mcdma/build/rpc/libmcdma-fabric.dylib /tmp/rdma_custom_allreduce
```

### 6.2 Custom host-spin all-reduce results (one TB5 cable, 2000 rounds, both ranks)

Run command (foreground SSH sessions kept open; both ranks connected):

```bash
# mac1
MCDMA_FABRIC_QOS=0 /tmp/rdma_custom_allreduce rdma_en3 auto en3/10.0.0.2 7518 cust 0 2000 6144,12288,14336 sum
# mac2
MCDMA_FABRIC_QOS=0 /tmp/rdma_custom_allreduce rdma_en3 auto en3/10.0.0.1 7518 cust 1 2000 6144,12288,14336 sum
```

Every run verified all bytes: `wrong_words=0`. Results (rank 0 / rank 1 medians;
`flag` = `write_signal` to peer-flag observation; `sum` = scalar host BF16 add;
`total` = send → sum done):

| Payload | `flag` median | `flag` p99 | `sum` median (host scalar) | `total` median | `total` p99 |
|---:|---:|---:|---:|---:|---:|
| 6,144 B (3072 BF16) | 6.29 / 4.96 µs | 17.17 / 15.29 µs | 2.50 / 2.83 µs | **10.88 / 10.83 µs** | 24.46 / 23.96 µs |
| 12,288 B (6144 BF16) | 7.17 / 6.83 µs | 22.21 / 21.54 µs | 4.08 / 4.08 µs | 15.21 / 15.17 µs | 30.12 / 29.67 µs |
| 14,336 B (7168 BF16) | 7.67 / 7.42 µs | 25.88 / 24.67 µs | 4.58 / 4.62 µs | 16.96 / 17.58 µs | 35.83 / 33.79 µs |

`MCDMA_FABRIC_QOS=1` exchange-only (no host sum), 2000 rounds:
6,144 B flag median **6.08 / 6.38 µs**, p99 16.0/15.7 µs; 12,288 B 6.67/6.54 µs;
14,336 B 6.62/6.75 µs.

Interpretation:
- Transport exchange is ~5–7 µs for TP-sized vectors, matching raw MLX JACCL all-reduce
  (~6 µs chained) and far below the ~18 µs observed per in-context JACCL all-reduce.
- The host scalar BF16 sum is not optimized (simple loop); NEON/vectorized or a GPU sum
  would reduce the ~2.5–4.6 µs component. Still, even scalar, 3072-BF16 total
  (~10.8 µs) is below the in-context JACCL cost (~18 µs).
- This prototype only does the transport + host sum on memory already in the registered
  window. Integrating with MLX requires staging partials from GPU buffers into the window
  and consuming results without copies/handoff overhead; that is the next engineering
  step, not solved here.

### 6.3 Metal window access and concurrent GPU polling

`benchmarks/research/mcdma_metal_window_test.m` results on mac1 (M5 Ultra, 20M-poll cap):

- **GPU read/write over the registered window works** with `mcdma_rpc_metal_wrap`:
  - `read_test`: GPU sum of 4096 host-initialized u32 = 8390656 expected/got OK.
  - `write_test`: GPU wrote `0x12345678`; host saw it after command buffer completion OK.
- **Resident-kernel concurrent polling does NOT observe a CPU flag write** in any
  tested variant:
  - `mcdma_rpc_metal_wrap` (`storageModeShared`) with Metal `atomic_load_relaxed`:
    `spins=20000000 saw_update=NO`.
  - Same with `volatile` load: `NO`.
  - Same with `mem_flags::mem_device`: `NO`.
  - Plain `newBufferWithBytes` shared buffer: `NO`.
  - `MTLResourceCPUCacheModeWriteCombined` wrapper: `NO`.
- This reproduces the earlier `metal-poll cpu` failure (`missed=1 line_timeouts=64
  torn_lines=0 rtt_max≈2s`) and is consistent with `metal-poll nic-gpu` / `nic-send`
  failing on our two Macs (both ranks rc=1; `line_timeouts=64`, 2 s wait):
  ```
  metal-poll nic-send ... rounds=20 missed=1 line_timeouts=0 rtt_max=2000001.75us FAIL
  metal-poll nic-gpu  ... rounds=20 missed=1 line_timeouts=64 rtt_max=2000000.04us FAIL
  ```
- **Conclusion:** on this M5 Ultra / macOS 27.2.1 setup, a resident Metal kernel cannot
  reliably spin-poll host-memory words written concurrently by the CPU or RDMA NIC
  (even though GPU can read/write the same MTLBuffer at command boundaries). MCDMA's
  docs explicitly listed this as undocumented; our measurements say it does not work
  here. Therefore:
  - GPU-direct polling rings / fused all-reduce-wait kernels are **not viable** without
    a coherence mechanism or driver/OS change.
  - TensorFold's Mac pair design (host service thread relays MCDMA and signals a
    Metal `SharedEvent`; GPU waits on the event) is the pragmatic correct architecture.
  - Our remaining path to reduce collective overhead is host-relay + event handoff with
    fewer/fused boundaries or smaller handoffs, plus overlapping compute; not pure
    resident-kernel polling.

### 6.4 What this implies for the engine

1. Custom host-spin allreduce over MCDMA windows is viable for the transport and can
   beat JACCL in-context if GPU↔host staging/handoff is solved (e.g., a custom MLX
   primitive or a separate staged buffer and Metal SharedEvent seam like TensorFold).
2. Direct GPU polling of peer flags is ruled out on this OS/GPU for now.
3. Continuous batching and batched prefill remain the highest-value easy wins and are
   independent of this transport research; the fixed-batch decode path is already in.
4. N-link Thunderbolt bonding could not be tested: `system_profiler` shows only **one**
   Thunderbolt device connected (Bus 2, 80 Gb/s); the other TB ports report no device.
   Bonding needs a second physical cable on both Macs and the N-aware MCDMA userspace
   build.


## 7. Phase 8: TP-aware continuous batching + Metal SharedEvent seam prototype

### 7.1 TP-aware continuous batching scheduler

`ContinuousBatchScheduler` now supports TP lockstep in addition to single-node:

- Both ranks submit identical requests and call `step()` in lockstep.
- Admission/prefill uses the normal TP `Model.forward_chunk` collectives.
- Sampling combines local vocab-shard logits `[B,V/tp]` with
  `Engine._combine_batch_logits` (all-gather on both ranks), then rank 0 samples
  (single concatenated argmax for all-greedy rows, per-row sampler otherwise) and
  broadcasts a per-row action vector via `Engine._broadcast_int_vector`:
  `0` = finished/drop, `token+1` = continue with token.
- Rank 1 never samples/tokenizes; it applies the broadcast codes to keep active
  lists/sessions in lockstep and receives placeholder `done` events.
- Membership changes still call `BatchSession.sync_back()` and rebuild the
  stacked-GDP `BatchSession` on both ranks.

TP correctness check: a 5-prompt (4 immediate + 1 delayed) greedy max_tokens=8
scheduler test under `mlx.launch` matched TP single-request `Engine.generate`
token-for-token, including the 5th prompt whose tokens differ from single-node
due to TP numerical ordering (TP model itself gives `[18677,1044,2643,...]`).

TP continuous benchmark (`continuous_batch_bench.py`, prompt 128, max_batch 8,
12 requests with max_tokens 64/48/32/16 cycles, single M5 Ultra vs TP2 JACCL):

| Mode | Single request decode | Continuous 12 requests | Aggregate |
|---|---:|---:|---:|
| Single node | 105.8 tok/s | max_active=8, wall 3.496 s | 137.3 tok/s |
| TP2 JACCL | 110.6 tok/s | max_active=8, wall 2.621 s | **183.1 tok/s** |

Continuous TP2 is ~33% faster than single-node continuous for this workload; it
still includes sequential prefills in wall time, so chunked/batched prefill is the
next scheduler improvement. Fixed-batch decode-only TP2 already reaches ~495 tok/s
aggregate at B=8 (single ~405 tok/s) when prompts are prefetched.

### 7.2 Metal SharedEvent seam prototype (`benchmarks/research/mcdma_metal_seam.m`)

Standalone seam prototype (no MLX) using MCDMA registered window wrapped as
`MTLBuffer` via `mcdma_rpc_metal_wrap`:

- One command buffer contains `ROUNDS` seams. Each seam:
  1. GPU `produce` kernel writes a 6144-byte (3072 half) partial into the local
     send slot; command buffer encodes `signal posted(r)`.
  2. Host waits for `posted.signaledValue >= r` (spin or
     `waitUntilSignaledValue`), posts `mcdma_fabric_write_signal` to peer recv
     slot + flag, spins on local peer flag, then calls host
     `[landed setSignaledValue:r]`.
  3. GPU waits `landed(r)`, then `consume` kernel fuses all-reduce (local+peer)
     + RMSNorm and writes the output.
- Correctness: both ranks `max_out_dev=0.0000` (sum of rank partials 1+2=3,
  RMSNorm = 1.0), every run OK.

Measured on two M5 Ultras, one TB5 cable, 100 rounds, dim=3072 (6144 B payload),
`MCDMA_FABRIC_QOS=1`:

| Variant | seam total / round | post wait | send (`write_signal`) | peer flag wait | landed set |
|---|---:|---:|---:|---:|---:|
| host spin on posted | 323.4 / 314.4 µs | 296.9 / — | 5.0 µs | 15.6 µs | 2.7 µs |
| `waitUntilSignaledValue` | 316.5 / 319.2 µs | 275.6 / 285.2 µs | 5.0 / 3.3 µs | 29.7 / 24.1 µs | 3.6 µs |

The **~280–300 µs post wait** dominates: GPU `MTLSharedEvent` signal → host
observation / command-buffer handoff, not RDMA (send+flag ~20–35 µs). This is
consistent with TensorFold's comment that the Metal event wait is "a real
scheduler hand-off" and their ~700 µs seam p99. A per-collective seam for 100
TP collectives/token would cost ~30 ms/token on this classic `MTLCommandBuffer` +
`MTLSharedEvent` path — far worse than MLX JACCL's ~18 µs in-context collective.

Conclusion for custom TP=2:
- Host-spin MCDMA transport itself is fast (~5–7 µs for 6–14 KiB; ~11 µs including
  host BF16 sum).
- GPU polling of peer/host flags is not viable on this OS/GPU (Phase 6).
- A naive per-layer Metal SharedEvent seam is not viable either (~0.3 ms/seam);
  any viable custom TP path would need far fewer seams (e.g. row-split once per
  chunk/round like TensorFold's model-level speed-up), a lower-latency Metal 4
  event path, or custom engine integration. For MLX engine, TP-aware continuous
  batching (above) is the practical next win.
