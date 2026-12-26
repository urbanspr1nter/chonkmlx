# Batched decode (fixed-batch) in ChonkMLX

This document explains what batched decode is, what was implemented in this repo,
what the benchmarks show, and what is still missing (dynamic/continuous batching
and batched prefill). See `docs/RDMA.md` for the RDMA/TP context.

## 1. What is batched decode?

Single-stream decode processes one token of one conversation per model forward:

```
sample token -> run full model on 1 token -> sample next token -> repeat
```

At batch size 1 every linear layer is a matrix-vector product (GEMV): the same
weight matrix is read for one row, matrix units are mostly idle, and each TP
all-reduce carries a single `[1, 3072]` hidden vector. The fixed collective
handoff/latency (~18 µs in-context with MLX JACCL) is paid for one token.

Batched decode keeps **B independent sequences** active and runs one token from
each through the model together:

```
for each decode step:
    take the next token from each active sequence -> B tokens
    run the model once on B token rows
    sample one next token per sequence
```

- The same weights are read once per step and multiplied by B token vectors; a
  GEMV becomes a small GEMM with B rows, improving GPU utilization.
- One all-reduce now carries `[B, 3072]` BF16: the fixed handshake/sync cost is
  shared by B tokens. For small B the payload is still tiny for RDMA
  (e.g. B=8: 49 KB per hidden all-reduce).
- **Continuous batching** is the serving version: finished requests leave the
  batch and new ones enter on the next step. Our current implementation is
  **fixed-batch** (all B rows stay allocated; finished rows are fed dummy token 0
  until every row finishes).

Analogy: instead of sending one car through a toll booth per trip (one token per
full forward + ~100 collective tolls), send a convoy of B cars through the toll
once.

## 2. What is implemented

### Engine API

```python
outs = eng.generate_batch(
    [prompt_ids_0, prompt_ids_1, ...],
    params=[SamplingParams(max_tokens=32, temperature=0.0), ...],
)
```

- `prompts`: list of token-id lists (raw prompts; chat/tool/image preprocessing
  is not wired into batch API yet).
- `params`: one `SamplingParams` or a list matching the batch.
- Prefills each prompt sequentially using the normal single-request prefill path
  (including long-context grouped sparse prefill and TP collectives).
- Stacks the last prompt hidden states `[B, 3072]`, computes logits once, samples
  the first token per sequence, then enters the batched decode loop.
- Supports greedy and per-sequence sampling, stop token IDs, stop strings,
  logprobs, per-sequence `max_tokens`, including `max_tokens=0`.
- Runs on **single node and TP2** over `mlx.launch` using the same API; TP ranks
  stay in lockstep.

### Model/runtime changes

- `chonkmlx/kernels.py`:
  - New `gdp_decode_batched` Metal kernel (`gdp_decode_batched_fused`): grid
    `(256, H, B)`, `threadgroup_position_in_grid.z` selects the sequence. State
    `[B,H,64,128]` FP32 and conv state `[B,3,C]` BF16 are updated per sequence in
    one launch. Outputs verified **bit-exact** vs running `gdp_decode` separately
    for each sequence.
- `chonkmlx/model.py`:
  - `BatchSession` wraps B `Session`s: stacks GDP states to `[B,...]`, shares
    each sequence's DSA KV/indexer caches by reference, tracks per-sequence
    positions, and can `sync_back()` states/positions.
  - `forward_chunk` detects `session.batched`; wide-residual kernels already
    support arbitrary row count T=B, so streams/read/write fuse per row with no
    cross-row mixing.
  - `_gdp_forward` uses the batched GDP kernel when cache is batched.
  - `_dsa_forward_batched`: batched QKV/indexer projections for all B rows; then
    per-sequence KV/indexer cache writes and dense/sparse attention (each
    sequence uses its own `Session` cache; exact top-k per sequence for long
    contexts).
  - `_dense_ffn` and `_moe` are row-independent and already work on `[B,H]`
    rows. B=1 uses custom `moe_experts_decode`; B=2..8 now use custom
    `moe_experts_decode_batched` (MXFP4 w1/w2 kernels with token/assignment
    mapping) — ~30% faster expert chain than `mx.gather_qmm`; prefill T>8 still
    uses the sorted/gathered `mx.gather_qmm` path.
  - `generate_batch` prefills all prompts in one batched forward (`forward_chunk_batched_prefill`,
    up to 2048 total prompt tokens, exact/non-approx) instead of B sequential
    prefills; falls back to sequential when over budget/approx.
- `chonkmlx/engine.py`:
  - `generate_batch(prompts, params)` allocates all sessions with a common cache
    capacity (`prompt + max_tokens` max across the batch), prefills sequentially,
    then loops over fixed B rows.
  - TP logits: each rank computes local vocab-shard logits `[B,V/tp]`; one
    `mx.distributed.all_gather` yields `[tp*B,V/tp]`, reshaped to `[B,V]`.
  - TP token broadcast: rank 0 samples all active sequences and broadcasts a
    single int vector `[B]` of `token+1`/`0` feed codes via one all-gather per
    step; rank 1 does not sample/tokenize and stays in collective lockstep.
  - Greedy fast path: if all requests are greedy/no-penalty/no-logprobs, one
    `mx.argmax(full_logits, axis=-1).tolist()` samples all B rows with one
    sync. Mixed/non-greedy falls back to per-row `Sampler`.
- `benchmarks/batched_decode_bench.py`: benchmark script for B in `1,2,4,8`,
  single node or `mlx.launch` TP2.

### Limitations of this first implementation

- **Fixed batch**, not continuous batching: finished rows keep running dummy
  token 0 until all finish. A serving scheduler should compact/refill the batch
  each step.
- **Sequential prefill** per request. Batched decode throughput is measured
  after prefill; prefill-heavy workloads still pay B separate prefills.
- All sessions allocate a **common max cache length** `max(prompt+max_tokens)`,
  so memory is B × that capacity (fine for short benchmark prompts; for many
  long-context requests, per-sequence cache/position compaction is needed).
- No streaming output, chat-template/tool/image batching, or `n>1` handling in
  `generate_batch` yet.
- Batched forwards use different accumulation/kernel paths than B=1 for some
  ops (e.g. MoE gather_qmm vs custom T=1 kernel), so logits/tokens can diverge
  slightly from B=1; tested examples matched single-stream greedy tokens, but
  validate on evals before production.
- The engine-level fixed-batch API remains fixed B; the HTTP server now uses
  continuous batching (`docs/CONTINUOUS_BATCHING.md`). `generate_batch` itself still
  keeps finished rows until all finish (fixed-batch semantics).

## 3. Benchmarks (M5 Ultra, prompt 256 tokens, 32 decode tokens, greedy)

`python -m chonkmlx.cli` is not used here; run:

```bash
# single node
python benchmarks/batched_decode_bench.py --batch-sizes 1,2,4,8 \
  --prompt-tokens 256 --max-tokens 32

# TP2 over JACCL RDMA
mlx.launch --hostfile /tmp/hostfile_jaccl.json \
  --python ~/.chonkmlx/venv/bin/python --cwd ~/.chonkmlx/engine \
  benchmarks/batched_decode_bench.py --batch-sizes 1,2,4,8 \
  --prompt-tokens 256 --max-tokens 32
```

Measured decode wall time (prefill excluded, includes sampling sync) and aggregate
throughput across all B sequences:

Phase 9 updated results (batched MoE decode kernel for B=2..8 + batched prefill in
`generate_batch`; prompt 256, 32 decode tokens, greedy):

Phase 15 updated results (MLX wait-fusion patch + Phase14 fused shared/dense/DSA kernels;
prompt 256, 32 decode tokens, greedy):

| Batch B | Single decode wall | Single agg tok/s | TP2 decode wall | TP2 agg tok/s | TP2 vs single agg |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.235 s | **136.1** | 0.187 s | **170.9** | +26% |
| 2 | 0.262 s | 244.2 | 0.219 s | 291.9 | +20% |
| 4 | 0.369 s | 347.1 | 0.277 s | 461.9 | +33% |
| 8 | 0.465 s | 550.8 | 0.359 s | 713.1 | +29% |

Per-sequence token rates: single 136→122→87→69 tok/s; TP2 171→146→115→89 tok/s.
Aggregate throughput scales 4.1× (single) / 4.2× (TP2) from B=1 to B=8. (Phase 14
baseline: 135.9/165.3, 244.2/295.8, 347.1/463.3, 550.8/712.2; B>1 has ~1% noise and
wait-fusion is on the T=1 path.) Batched prefill still reduces total wall at B=8
(~1.10 s single / ~0.98 s TP2).

Key findings:
- Batching amortizes both GPU work per weight read and TP collective overhead:
  TP2's advantage over single grows from ~20% at B=1 to ~29–33% at B=4–8; at B=8 TP2
  serves ~719 tok/s aggregate vs ~557 tok/s single.
- Phase 13 same-encoder fence wait + barrier bookkeeping + CPU stream task batching
  cut exposed collective cost from ~1.3–1.4 ms to ~0.97 ms/token (TP body 6.06 -> 5.72 ms).
- Phase 14 fused shared-w1 MXFP8 GEMV+activation (TP-only), dense T=1 custom MXFP8 GEMV,
  and DSA qkv custom GEMV cut TP body to ~5.52–5.55 ms and single to ~6.71 ms.
- Phase 15 MLX wait-fusion feeds CPU→GPU fence waits directly into marker-enabled custom
  wide kernels (72/100 waits fused), cutting TP body to ~5.41–5.44 ms and exposed
  collective cost to ~0.66 ms; TP B=1 is now +26% over single (170.9 vs136.1).
- Remaining TP gap is still fixed replicated work and per-collective handoff;
  custom GPU-direct collectives (see `docs/RDMA.md`) plus continuous batching
  and batched prefill should widen it further.

## 4. Next steps

1. **Continuous batching scheduler/server**: maintain active request slots,
   remove finished requests, admit queued/new ones each step, stream per-request
   SSE from batched decode; keep single-request fast path.
2. **Dynamic batch compaction / per-sequence cache lengths** to avoid B× common
   cache allocation and dummy rows.
3. **Batched prefill / chunked prefill scheduling** so long prompts and decode
   requests share the GPU without stalling decode.
4. Optimize batched MoE for small B (B=2/4/8) with a batched custom decode kernel
   instead of gather_qmm; consider packed MoE all-reduce only under batch where
   overlap/latency tradeoff differs.
5. Add batched-mode quality checks (GSM8K subset, needle) and document any
   numerical-batch differences.
