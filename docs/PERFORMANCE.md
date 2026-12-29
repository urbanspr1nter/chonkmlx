# Performance notes and benchmark history

Detailed throughput measurements, TP2 collective analysis, kernel and MLX-patch
optimization notes, and historical accuracy/long-context runs. Current headline
evaluation results and protocols live in [`EVALS.md`](EVALS.md).

## Short-context throughput and TP2 analysis

### Prefill / decode throughput (mxfp8 weights, no extra quantization)

| Prompt tokens | Mode | Prefill tok/s | Decode tok/s |
|---:|---|---:|---:|
| 128 | single | 747 | 105.9 |
| 512 | single | 2,712 | 105.5 |
| 2,048 | single | 3,161 | 99.4 |
| 8,192 | single | 2,685 | 96.5 |
| 128 | TP2 (JACCL RDMA) | 1,132 | 111.0 |
| 512 | TP2 (JACCL RDMA) | 3,025 | 109.8 |
| 2,048 | TP2 (JACCL RDMA) | 3,296 | 103.6 |
| 8,192 | TP2 (JACCL RDMA) | 2,893 | 100.8 |

Progress from the initial engine: single-node decode was ~82 tok/s (11.9–12.9 ms/token),
now **~135 tok/s** (prompt 256, 32 tokens, greedy; Phase 12) — about +64% without
further weight quantization. Fused MoE expert kernels, BF16 gate projection, fused
activations, shorter session allocation, indexer skip, SDPA sparse decode, single-eval
greedy sampling, parallel router top-k, 1024-thread/fused wide-residual kernels, fused
GDP decay/beta projection, custom GDP MXFP8 GEMV, compiled T=1 MoE/dense/GDP wrappers,
faster batched MoE kernels and Phase 12 kernels account for the gain.

Phase 15 table below (prompt 256, 32 tokens, greedy): single **136.1 tok/s**, TP2
**170.9 tok/s** (+25.6%); B=8 aggregate single ~551 tok/s, TP2 **713.1 tok/s**.
Effective single-node body bandwidth is ~0.97 TB/s (6.52 GB active body weights / ~6.72 ms
GPU eval), close to practical sustained bandwidth on M5 Ultra (~0.9–1.1 TB/s; 1.2 TB/s
spec peak). TP2 body is ~5.41–5.44 ms/token; identity-allreduce compute body is ~4.75 ms.

### Why RDMA TP2 is ~26% faster for single-token decode (and what limits it)

Phase 15 decomposition on the two Macs (after kernel/fusion + MLX fence/collective work):
- Single-node forward body (no LM head/sampling): **~6.72 ms/token**
- TP2 forward body with identity all-reduce (compute-only ideal): **~4.75 ms/token**
- TP2 forward body with real collectives: **~5.41–5.44 ms/token** (100 collectives ~0.66 ms)
- Full TP2 decode step with head + BF16 logits all-gather + argmax: ~5.9–6.0 ms/token

Single-node is now near sustained memory bandwidth (~0.96 TB/s effective vs 1.2 TB/s
spec peak). The TP2 computation itself is largely memory-bandwidth saturated on per-rank
shards: e.g. GDP qkv GEMV runs at ~994 GB/s, shared expert ~1 TB/s; the remaining TP2
overhead is the serialized 100-collective chain plus replicated work (wide residual,
gate/router, MoE down/up, norms, graph build ~0.4 ms).

Each token requires **100 serialized all-reduces** (40 mixer updates + 4 dense FFN +
2 per MoE layer × 28) along the sequential layer dependency chain. Raw chained RDMA
all-reduce is ~5.5–6 µs (0.54–0.60 ms for 100), while in the real forward graph (MLX JACCL
communication runs on a CPU stream, with GPU/CPU coherence fences and per-layer rank sync)
the 100 collectives now cost **~0.66 ms/token** (was ~1.8 ms in Phase 2, ~1.3–1.4 ms in
Phase 12, ~0.97 ms in Phase 13) — only ~0.12 ms above the raw transport chain. Phase 15
fuses 72/100 CPU→GPU fence waits (wide-kernel consumers) directly into the custom wide
kernels via the MLX wait-fusion patch; 28 routed-latent waits still consume built-in
`mx.fast.rms_norm`. Skipping only mixer all-reduces still saves ~0.5 ms; dense FFN ARs 4
cost ~0.07 ms; MoE routed/shared ARs are largely hidden behind compute. Replicating
MoE/DSA/dense to remove collectives was tested and was slower because extra per-rank
compute outweighed saved barriers (DSA replicate also measured slower).

Phase 12–13 improved TP2 by:
- Patching MLX v0.33 fast-synch path (`scripts/mlx_0.33_fence_fast_synch.patch`,
  installed on both Mac Studio venvs; touches `device.h`, `fence.cpp`, `eval.cpp`,
  `common/custom_kernel.cpp`, `metal/custom_kernel.cpp`, `scheduler.cpp`):
  * fused runtime `coherent_update` kernel replaces per-crossing `input_coherent` +
    barrier + `fence_update` (uint4 vectorized coherent touch on active threads,
    system fences, timestamp write);
  * `fence_wait` spin kernel now dispatched into the current concurrent encoder instead
    of ending/restarting encoders per collective; the CPU-written target buffer is
    registered via `register_output_array(target)` so MLX's buffer-hazard tracking emits
    the required memory barrier before the next consumer; wait pipeline cached per device;
    CPU fence spin uses acquire loads;
  * CPU stream scheduler drains queued tasks in one batch per lock acquisition;
  * Phase 15 wait-fusion: `Fence::wait(GPU)` defers a `PendingFenceWait` (timestamp
    buffer/value/owner + target array) on the GPU CommandEncoder; marker-enabled custom
    kernels (`// __MLX_WAIT_FUSION__`) consume it and execute the wait inside the kernel
    (thread0 system-fence spin, threadgroup barrier, then all-thread system-scope acquire
    loop) instead of launching a separate `fence_wait` kernel. The target is registered
    as encoder output for hazard ordering; non-marker kernels / non-single-threadgroup
    layouts flush with the old path. Saves ~0.12 ms TP body (exposed collectives
    ~0.97→~0.66 ms; 72/100 waits fused). Corrected patch verified token-identical to
    stock MLX on deterministic TP sampling. Stock MLX still runs the engine (slower TP).
- Exact w2 half2 MXFP4 unpack, w1 vectorized BF16 x loads, exact BF16 gate GEMV, and
  TP-only BF16 up-proj GEMV (single-node keeps exact MLX up-proj).
- Phase 14 kernels: fused MXFP8 GEMV + clamped-ReLU² activation for TP2 shared-expert w1;
  T=1 custom MXFP8 GEMV + fused activation for dense FFN (both modes); T=1 custom MXFP8
  GEMV for DSA qkv projection.
- Phase 15 MLX wait-fusion marker on wide-residual kernels (TP-only via
  `K.set_wait_fusion`, stripped for single-node) to fuse CPU→GPU waits into the wide
  kernels' prologues.
- **Stability corrections (Dec 26-29 2026):** the deferred `PendingFenceWait` path
  could place a GPU spin wait in the same command encoder as earlier work; under
  TP2/JACCL this could stall (prefill stall or decode collapse with rank 0 in
  `all_reduce`, rank 1 in `Fence::wait`, Metal submit blocked). The patch restores
  MLX's isolated spin-wait encoder (`end_encoding(true)`, PR #4689); wait-fusion
  markers remain inert (the pending queue is empty). Fused `coherent_update` and
  scheduler task batching are retained.
  A second issue found Dec 29: under `MLX_METAL_FAST_SYNCH=1`, MLX 0.33
  `Fence::wait`/`Fence::update` created autoreleased Metal objects outside any
  autorelease pool. This leaked ~10 KiB of `AGXG17XFamilyComputeContext` objects
  per generated token in TP2 (60-143 contexts/token; process footprint grew from
  ~54 GB to ~110 GB over ~41 h, with active MLX memory flat), eventually causing a
  Metal allocation failure in the scheduler worker. Adding
  `auto pool = metal::new_scoped_memory_pool();` at the top of both functions
  eliminated the leak (baseline and delta compute-context count 0; footprint
  stable over repeated TP2 stress). Worker exceptions are now logged and
  propagated instead of silently exiting rank 1 while rank 0 waits in JACCL.
  Current libmlx md5 `47a1c8615a61b2c301d60c2ab255596a`.
- Lazy-weight compile guard (`Model._materialize_weights`) so T=1-first compiles don't
  hit a ~51 ms/token lazy-Load slow path.
- Phase 16: GPU categorical sampling (`mx.random.categorical`, GPU min_p/top_p/top_k;
  deterministic seed via MLX key) and startup warmup (`Engine(..., warmup=True)`) so
  lazy weight load + kernel JIT are not counted as prompt prefill.
- Phase 17: TP2 CPU BF16 min_p fast sampler (BF16 logits from all_gather stay on CPU;
  candidate filtering typically 1–5 tokens) + independent token-identical sampling on
  both ranks (seed broadcast once) removes the per-token GPU idle gap/broadcast; TP2
  real-world recommended-sampling decode now 147 tok/s vs single 119 (+24%).

RDMA all-reduce microbenchmark on 3072 BF16 elements: ~6–7 µs each with JACCL vs ~154 µs
each with the TCP ring backend.

### Batched decode throughput (prompt 256, decode 32, greedy)

`python benchmarks/batched_decode_bench.py --batch-sizes 1,2,4,8 --prompt-tokens 256 --max-tokens 32`
(or the same command under `mlx.launch` for TP2):

Phase 15 results (prompt 256, 32 tokens, greedy; MLX wait-fusion patch, w2 half2 MXFP4,
w1 vectorized x, BF16 gate/up GEMV, Phase14 dense/shared/DSA kernels):

| Batch B | Single agg tok/s | TP2 agg tok/s |
|---:|---:|---:|
| 1 | **136.1** | **170.9** |
| 2 | 244.2 | 291.9 |
| 4 | 347.1 | 461.9 |
| 8 | 550.8 | 713.1 |

Per-sequence rates: single 136→122→87→69 tok/s; TP2 171→146→115→89 tok/s. TP2's
advantage is **+26% at B=1**, ~20% at B=2, ~33% at B=4, ~29% at B=8. (Phase 14 was
135.9/165.3, 244.2/295.8, 347.1/463.3, 550.8/712.2; B>1 varies ~1% run-to-run and
wait-fusion is a T=1 path.)
Details/limitations: [`docs/BATCHED_DECODE.md`](BATCHED_DECODE.md).

Continuous scheduler benchmark (`continuous_batch_bench.py`, prompt 128, max_batch 8,
12 requests): single ~293 agg tok/s continuous (Phase13/12 unchanged path); TP2
**163.2** single-request decode / ~**349.5 agg tok/s** continuous (wall 1.373 s).
Includes batched prefills; non-streaming scheduler requests skip per-token tokenizer
decode. See [`docs/CONTINUOUS_BATCHING.md`](CONTINUOUS_BATCHING.md).

## Historical accuracy and long-context runs

Earlier regression checks — **GSM8K** (first 20 test examples, greedy, low reasoning, max 512 tokens):

| Mode | Correct | Accuracy | Elapsed | Decode |
|---|---:|---:|---:|---:|
| Single (mxfp8) | 19/20 | 95.0% | 33.4 s | 130.5 tok/s |
| TP2 (JACCL RDMA) | **20/20** | 100.0% | 30.1 s | 162.3 tok/s |

First 60 examples single-node greedy low reasoning: **54/60 = 90.0%**, exactly matching the
pre-optimization baseline (54/60); the one formatting miss (`57.00` vs `57`) is present in
both. No accuracy regression from the custom decode kernels.

**Real-world clean-context test** (prompt `Generate an SVG of a pelican riding a bicycle.`,
`reasoning_effort=max`, recommended sampling `temperature=1.0, top_p=1.0, min_p=0.005`,
no max-token cap / `max_tokens=None`, `max_model_len=1,048,576`; outputs retained
locally outside the repository): single generated 12,990 tokens / valid SVG
at **118.74 decode tok/s** (8.422 ms/tok, 0.160s warm prefill); TP2 generated 13,014 tokens /
valid SVG at **147.27 decode tok/s** (6.790 ms/tok, 0.165s warm prefill) — **TP2 +24%**.
Startup warmup weights/JIT are included in Engine init (`Engine(..., warmup=True)`), and
TP2 uses a CPU BF16 min_p fast sampler plus independent lockstep sampling on both ranks
(no per-token broadcast); complex sampling options fall back to the broadcast protocol.
Latest clean-context run with MTP on (2026-12-24): single **155.37** / TP2 **195.33**
decode tok/s (valid SVGs; TP2 +25.7%); see [`docs/EVALS.md`](EVALS.md).

**MTP speculative decoding (Phase 19-23):** MTP weights are converted to
`mtp.safetensors`; sequential MTP draft/verify is enabled with `--use-mtp` or
`CHONKMLX_MTP=1` (TP under `mlx.launch --env CHONKMLX_MTP=1`). Greedy and
temperature/min_p stochastic rejection sampling are supported, with streaming/stop
strings and adaptive draft depth; logprobs/penalties fall back to non-MTP. Phase 21
added lazy KV-cache growth to avoid 1M-buffer overhead, and Phase 23 moved full-vocab
min-p support compaction to a GPU kernel in the same eval graph as draft/verify logits,
fixing a macOS GPU clock/DVFS decay triggered by per-round CPU support gaps. Results:
TP2 pelican recommended-sampling **190.07 tok/s** (valid SVG; vs single 151.18 tok/s and
Phase 21 TP 155.51 tok/s); matched TP forced 8000 tokens seed123 ~217 tok/s; eager dense
`idx_k` materialization + sparse warmup removed the one-time ~93 ms dense→sparse crossing
spike (max decode eval now ~10-12 ms early T4); GSM8K first20 **19/20** single & TP2 (decode 170.5 /
205.8 tok/s); needle 4k/8k/16k **9/9** both. See [`docs/EVALS.md`](EVALS.md) for current summaries.

**Long-context sparse DSA decode (Phase 18 Step 1):** T=1 sparse decode now uses a fused
Metal indexer score/key kernel plus a deterministic GPU cooperative radix top-k (4x8-bit
histogram passes) instead of MLX `argpartition` (which fell back to full merge sort on
Metal). Single-node synthetic decode benchmark (`benchmarks/long_context_decode_bench.py`):
262K context 11.01→10.31ms/token (97.0 tok/s), 900K 14.33→12.01ms/token (83.3 tok/s;
isolated fast runs ~10.7ms/93.7 tok/s); 16K/64K essentially unchanged (~8.5/8.8ms).
Needle 4k/8k/16k 9/9, 64k 1/1, TP2 9/9; GSM8K 19/20 both.

Streaming decoding uses an incremental detokenizer (`IncrementalDecoder`) rather than
re-decoding the whole prefix each token, removing O(n²) streaming text overhead.

TP2 sampling fallbacks (top_p/top_k/logprobs) now use the CPU fast/lockstep path too
(no per-token broadcast); fused RMSNorm+up-proj wait-fusion was prototyped and reverted
(no isolated gain and full TP regressed from multi-group coherent-fence spinning).

TP2 HTTP serving is supported under `mlx.launch`: rank0 serves OpenAI-compatible HTTP
(streaming, cancel, multimodal) while rank1 mirrors submissions/cancellations over MLX
distributed control collectives and runs the lockstep continuous-batching scheduler.

**Needle-in-a-haystack** (48 max tokens, low reasoning, greedy):

- Single, contexts 4096 / 8192 / 16384 and depths 0.25 / 0.5 / 0.75: **9/9** correct
  (Phase 12: elapsed 39.0 s; 16k prefill 6.41 s, decode 113.5 tok/s).
- TP2 JACCL RDMA, same 4k/8k/16k × depths matrix: **9/9** correct (Phase 15: elapsed
  32.8 s; single 9/9, elapsed 39.6 s).

**Long-context prefill scaling and aggressive needle tests** (single M5 Ultra, grouped
sparse prefill on: G=256, R=4, exact tail=32, trunk chunk=2048):

| Prompt tokens | Exact prefill | Grouped approx prefill |
|---:|---:|---:|
| 31,464 | 12.92 s (2,435 tok/s) | — |
| 62,904 | 28.23 s (2,228 tok/s) | 21.2–24.9 s (~2,550–2,970 tok/s) |
| 125,832 | 77.33 s (1,627 tok/s) | 42.29 s (2,976 tok/s) |
| 251,664 | — | 88.64 s (2,839 tok/s) |
| 900,000 | extrapolated ~40 min | **312.21 s (2,882 tok/s)** |

Aggressive needle-in-a-haystack sweep (greedy, low reasoning; passkey must appear in
reasoning or answer):

| Target ctx | Actual prompt tokens | Depths tested | Result |
|---:|---:|---|---|
| 16,384 | 15,720 | 0.25, 0.5, 0.75, 0.9, 0.99 | 5/5 |
| 65,536 | 62,904 | 0.0, 0.1, 0.5, 0.9, 0.95, 0.99 | 6/6 |
| 262,144 | 251,664 | 0.0, 0.1, 0.5, 0.9, 0.95, 0.99, 0.999 | 7/7 |
| 900,000 | 864,000 | 0.99 | 1/1 (passkey in reasoning; max_tokens 48) |
| 900,000 | **900,000** | **0.999** | **1/1**, prefill 312.21 s, decode 1.49 s, final answer `915965` |

All 20 aggressive checks passed. Depth is the fraction of filler before the needle; at
depth 0.999 on a 900k prompt the needle sits ~900 filler tokens before the final question,
outside the 32-token exact tail. `make_prompt` was calibrated so `ctx=900000` produces
exactly 900,000 prompt tokens (previously repeated-filler BPE boundary merges made it 0.96×).

**Max context**: `Engine(max_model_len=1048576)` allocates caches successfully in 0.8 s and
generates tokens in a fresh process (~3.7 s including first-run JIT). The 900,000-token
needle test ran on a single 96 GB M5 Ultra using the grouped sparse prefill path; exact
per-query prefill remains available via `--approx-prefill off` for shorter prompts.


## Long-context batched decode optimization

`benchmarks/long_context_batched_decode_bench.py` builds synthetic long KV/indexer
caches and decodes several tokens for B independent sequences (single-sequence T=1
path plus `BatchSession`). It exposed that batched decode (`_dsa_forward_batched`)
used dense `mx.matmul` indexer scoring plus `mx.argpartition` on the full prefix for
each sequence and DSA layer, instead of the fused `dsa_indexer_topk_t1` Metal kernel
used by the single-sequence path. `mx.argpartition` on 600k-element rows was the
dominant slowdown.

After switching the batched long-context path to `dsa_indexer_topk_t1` per query
(verified with single-node and TP2 runs; decode tokens=2):

| Context | Mode | Before fix | After fix |
|---:|---|---:|---:|
| 600,000 | Single-node B=2 | 28.6 tok/s/stream (57.2 agg), 34.96 ms/step | **58.3 tok/s/stream (116.5 agg), 17.17 ms/step** |
| 600,000 | TP2 B=2 | — | **82.9 tok/s/stream (165.9 agg), 12.06 ms/step** |
| 262,144 | TP2 B=2 | — | **100.8 tok/s/stream (201.6 agg), 9.92 ms/step** |
| 262,144 | Single-node B=2 | 73.9 tok/s/stream (147.8 agg), 13.53 ms/step | **77.1 tok/s/stream (154.2 agg), 12.97 ms/step** |

Single-sequence reference at 600k: single-node 66.0 tok/s (15.14 ms/step), TP2
118.6 tok/s (8.43 ms/step). This explains the observed concurrent long-context
eval slowdown (~25–30 tok/s/stream at ~600k): it was the batched indexer/top-k
fallback, not GDP linear attention or inherent DSA scaling.

## Exact suffix prefill optimization (Dec 25 2026)
- Fused Metal `dsa_prefill_keys` kernel replaces the F32 score materialization
  and `argpartition` in exact sparse prefill, using per-row cooperative top-k
  on sortable uint32 keys (with deterministic index sorting).
- At L=200k context, full-model exact forward T=256 improved **258.8→180.7ms**
  (989→1417 tok/s, -30.2%); T=512 331.4ms (1545 tok/s).
- Exact suffix prefill remains O(T×L) for new tool outputs at long context.

### TP2 split exact-prefill indexer (Dec 25 2026)
- Exact prefill indexer scoring/top-k is now split by query rows across TP2
  ranks (`Model._prefill_indexer_topk`), with one all-gather of top-k indices
  per subchunk. Only DSA attention heads were already split; indexer work was
  duplicated before.
- L=200k synthetic exact forward: T=256 **180.5→137.1ms** (1418→1867 tok/s),
  T=512 **316.5→246.1ms** (1618→2081 tok/s) single-node→TP2 (~24–29% faster).
- `benchmarks/tp2_prefill_parity.py` confirms identical greedy token output on
  2600-token prompt between single-node and TP2.

## TP2 concurrency soak (Dec 25 2026, stochastic recommended sampling)
`benchmarks/soak_concurrency.py`, warm shared prefix cached, unique short suffix
per request, 64 decode tokens; actual prompt tokens 17,772 and 71,112. Server
`max_batch=8`, 42GB pool. Per-request decode is from server timing (`decode_ms`);
`wall agg` = completion tokens / wave wall time.

| Context | B | Per-req decode median | Wall agg | Wave wall | Prefill median |
|---:|---:|---:|---:|---:|---:|
| 17.8k | 1 | 119.7 tok/s | 114 | 0.56s | 15ms |
| 17.8k | 2 | 118.5 | 181 | 0.71s | 7ms |
| 17.8k | 4 | 81.6 | 275 | 0.93s | 7ms |
| 17.8k | 8 | 45.8 | 289 | 1.55s | 8ms |
| 17.8k | 16 | 44.0 | 302 | 3.03s | 8ms |
| 71.1k | 1 | 202.1 (solo MTP) | 185 | 0.35s | 14ms |
| 71.1k | 2 | 105.3 | 172 | 0.75s | 8ms |
| 71.1k | 4 | 71.6 | 239 | 1.07s | 8ms |
| 71.1k | 8 | 46.6 | 310 | 1.65s | 9ms |
| 71.1k | 16 | 44.1 | 312 | 3.08s | 9ms |

5-round soak at 71.1k for B8 and B16: 0 errors, 0 evictions, 100% prefix hits,
aggregate 238-311 tok/s, suffix prefill 0.9-25ms. B16 exceeds `max_batch=8` and
runs as two queued batches with similar aggregate throughput.

### Non-spinning prefill top-k + hang fix (Dec 25 2026)
- Replaced per-row cooperative top-k launch loop in exact prefill with one
  multi-row shared-memory radix kernel (`dsa_prefill_topk`, one threadgroup per
  row, no grid spin barriers); cooperative top-k remains for T=1 decode and
  grouped prefill.
- Clean L=200k exact forward: single T=256 180.5→161.2ms / T=512 316.5→275.8ms;
  TP2 T=256 137.1→130.3ms / T=512 246.1→222.5ms.
- `/health` now exposes `prefill_progress` for active prefills.

### Exact suffix prefill benchmark + non-spin top-k pass 2 (Dec 26 2026)
- New benchmark `benchmarks/exact_suffix_prefill_bench.py` (single-node or TP2
  via mlx.launch): populates synthetic paged KV/indexer caches for `--context`,
  then times exact prefill over `--suffix-tokens` starting at that position.
  Supports `--fill-kv` (avoid zero-KV degenerate activations) and `--mtp`
  (server cache-fill path); prints JSON with best/median latency and tok/s.
  Command used:
  `mlx.launch --hostfile /tmp/hostfile_jaccl.json --python "$HOME/.chonkmlx/venv/bin/python" --cwd "$HOME/.chonkmlx/engine" benchmarks/exact_suffix_prefill_bench.py --contexts 300000 --suffix-tokens 1024 --chunk-size 1024 --repeats 2 --warmup 1 --fill-kv`
- Optimized exact prefill top-k (`dsa_prefill_topk` in `kernels.py`):
  - 1024-thread threadgroups (was 256; ~4x more active warps per row)
  - vectorized 4-key-per-thread coalesced scans
  - 3 radix passes 12/10/10 bits instead of 4×8 bits (four scans incl. compaction vs five)
  - standalone top-k at rows=64, L=300000, kk=2048: **1.08ms → 0.49ms**
    (prior TG512→new; ~2.2x; original TG256 ~1.2–1.4ms)
- Full synthetic exact-suffix benchmark at L=300000, suffix=1024, fill-KV:
  - Single-node: **543.6 → 522.0 ms** (1882 → 1962 tok/s, +4.2%)
  - TP2: **482.4 → 434.6 ms** (2122 → 2356 tok/s, **+11.0%**; −9.9% latency)
  - MTP cache-fill path adds ~0–1 ms in benchmark.
  - T=2048/chunk=2048 TP2 = 846.4 ms (2419 tok/s; ~3% faster per token but
    higher peak memory, not changed as scheduler cold budget stays 1024).
- Correctness tests: `test_prefill_topk_matches_reference` now covers full
  32-bit key range; new `test_prefill_topk_realistic_keys` uses keys from
  `dsa_prefill_keys` (L=70000, kk=2048) with threshold-tie-aware validation.
  All MLX suites pass with server stopped: paged 9/9, prefix 6/6,
  hardening 9/9, MTP 12/12, multimodal 6/6, SSE 3/3.

### Exact suffix prefill pass 3: candidate top-k + fused keys/top-k + in-kernel sort (Dec 26 2026)
- `dsa_prefill_topk` now extracts pass-0-bucket candidates into a 32KB shared
  memory union (histogram + up to 7136 indices) and performs passes 1/2 and
  compaction over the shared candidate list only, reducing full key scans from
  4 to 2 for typical buckets (automatic fallback to full scans if the bucket
  overflows shared capacity).
- Deterministic tie handling: if the threshold bucket contains more keys than
  needed, a 20-bit radix select on the original index picks the lowest `rem`
  indices; repeated runs and cached-vs-cold prefill now select identical key
  sets (fixes a prefix-parity regression exposed by candidate ordering).
- In-kernel ascending bitonic sort of the selected K<=2048 indices replaces
  `mx.sort` in `_prefill_indexer_topk`; returned indices are already sorted.
- New fused kernel `dsa_prefill_keys_topk`: one threadgroup per query row
  computes the four-head BF16 indexer score keys from the matmul output, writes
  the keys scratch and accumulates pass-0 histogram in a single scan (bitwise
  keys match `dsa_prefill_keys`), then runs the candidate top-k.
- Benchmark (L=300000, suffix=1024, fill-KV, clean single/TP2):
  - Single: **543.6 → 500.8 ms** (1882 → 2045 tok/s, +8.6% vs original baseline)
  - TP2: **482.4 → 421.7 ms** (2122 → 2428 tok/s, **+14.4% / −12.6% latency**)
  - Since previous f702058 TP2 434.6ms → 421.7ms (−3.0%); single 522.0→500.8ms.
- End-to-end TP2 server check (streaming, temp1/minp0.005, warm 300,002-token
  prefix): suffix prompt 315,968 tokens (300,002 cached, **15,966 new**)
  finished prefill in **6.883 s = 2320 tok/s**, decode 147.4 tok/s; previous
  observed workload spike was 26.2 s for 16,498 new tokens (~629 tok/s).
- Tests: paged **11/11** (new deterministic equal-key/fallback repeat test and
  fused keys/top-k bitwise+causal-mask parity test), prefix 6/6, hardening 9/9,
  MTP 12/12, multimodal 6/6, SSE 3/3.
