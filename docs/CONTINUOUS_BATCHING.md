# Continuous batching scheduler + HTTP server integration

This document covers Phase 7: dynamic request scheduling on top of the fixed-batch
decode engine, and wiring it into the OpenAI-compatible HTTP server.

## 1. What changed

### Engine scheduler (`chonkmlx/batching.py`)

`ContinuousBatchScheduler(engine, max_batch=8)` owns all MLX work and tracks:

- `pending`: submitted requests not yet prefilled
- `active`: prefilled requests currently decoding as one batch
- `batch_session`: `BatchSession` over active `Session`s (GDP states stacked,
  DSA caches per session)
- per-request event `queue.Queue` used by callers/HTTP handlers

API:
```python
req = scheduler.submit(prompt_ids, params, images=None)  # returns ScheduledRequest
while scheduler.has_work():
    scheduler.step()                                     # one admission + decode step
# events: req.events.get() -> {"type":"token","text":...} / {"type":"done","result":GenerationOutput}
```
`ScheduledRequest` carries its own `Session`, `Sampler`, generated tokens,
stop ids/strings, logprobs, streaming holdback state, `prompt_time`/`decode_time`,
and a `cancelled` flag. The scheduler is single-node only (server is single-node).

Behavior of `step()`:
1. Admit queued requests while `len(active) < max_batch`. For each new request:
   allocate a per-request-length `Session`, optionally run Pixtral vision encoding
   via `engine._init_vision_rows` (images are passed as processed PIL images from
   `encode_chat`), run `engine._prefill` (including grouped approximate long-context
   prefill and exact tail), and compute its first logits row.
2. Sample one token for every active request in one step. If all active requests
   are greedy/no-penalty/no-logprobs, concatenate logits rows and do a single
   `mx.argmax(...).tolist()` for the whole batch. Mixed/non-greedy uses per-row
   `Sampler`.
3. For each active request: stop-token/stop-string/max-tokens checks, streaming text
   chunk with UTF-8 replacement and stop-string holdback, logprobs, and result
   construction (`GenerationOutput` with `reasoning_content` split from `[THINK]`).
4. Remove finished requests. If active membership changed (new admission or finish),
   call `BatchSession.sync_back()` to copy stacked GDP states/positions back to
   sessions, then construct a fresh `BatchSession` over remaining active requests;
   otherwise reuse the batch session.
5. Feed each remaining request's sampled token as one row into a single batched
   `forward_chunk` + `logits`, storing per-row logits for the next step.

Finished/cancelled rows are dropped dynamically; admission happens at the next step
while capacity is available. This is true continuous refill (as opposed to fixed-batch
`generate_batch`, which keeps dummy rows until all finish).

### HTTP server (`chonkmlx/server.py`)

- Switched from single-threaded `HTTPServer` to `ThreadingHTTPServer`, but **all MLX
  work stays on one dedicated scheduler worker thread** (`SchedulerClient`). Request
  threads only tokenize/process chat templates/images (CPU-only `mistral_common`),
  call `client.submit(...)`, wait on per-request event queues, and write HTTP/SSE
  responses. This avoids MLX's thread-local stream error previously seen with
  `ThreadingHTTPServer` when request threads called the engine directly.
- `SchedulerClient` loads `Engine` and constructs `ContinuousBatchScheduler` inside
  the worker thread, then loops `scheduler.step()` while work exists (1 ms sleep when
  idle). If a step raises, it logs the traceback and returns an error event to all
  pending/active requests instead of hanging them.
- `--max-batch N` CLI flag on `serve` (default 8). `/health` now includes active and
  queued counts.
- Endpoints preserved: `/v1/chat/completions` (stream + non-stream, tools, JSON schema,
  reasoning effort, images, `n` non-stream), `/v1/completions` (stream + non-stream),
  `/v1/models`, `/health`.
- Streaming chat/completions consume the scheduler's token/done events and write SSE
  in real time; non-streaming collects the final `GenerationOutput`. Disconnects mark
  the active request `cancelled` so it is dropped at the next sample point.

## 2. Validation (single M5 Ultra)

### Scheduler correctness
A test submitting 4 prompts immediately plus a 5th after 2 steps, max_tokens 16/12,
greedy:
- Tokens matched single-request `Engine.generate` on 4/5 prompts completely; the
  5th matched the first 8 tokens then used the batched MoE path, which has the same
  small numeric divergence already observed in fixed-batch `generate_batch`.
- Events: one `token` per generated token plus final `done`; streaming chunks
  reconstruct final text.

### Server smoke tests
With server running (`--max-model-len 4096 --max-batch 8`):
- Single chat, `/v1/completions`, `/v1/chat/completions` streaming SSE (chat + text
  completion) all work.
- Tools request with enough tokens returns:
  `finish_reason="tool_calls"`, `get_weather`/calc parsed correctly.
- `response_format` json_schema returns `{"x":3,"y":"hello"}`.
- Base64 PNG image returns `The image is solid red.` (vision preprocessing + scheduler
  worker prefill).
- `n=2` non-stream returns 2 choices with correct indices and combined usage.
- 4 concurrent HTTP requests submitted via threads all completed with 32 tokens each;
  `/health` showed active/queued counts; scheduler reached max_batch 8 in the engine
  benchmark below.
- Note: do not run another MLX benchmark/model process on the same Mac while the
  server is loaded (~56 GB weights + KV); concurrent MLX processes thrash memory and
  stall evaluations. Kill the server before benchmarking.

## 3. Continuous batching benchmark

`benchmarks/continuous_batch_bench.py` (prompt 128 tokens, greedy, max_batch 8,
12 requests with max_tokens varying 64/48/32/16 across four cycles):

```bash
python benchmarks/continuous_batch_bench.py --num-requests 12 --max-batch 8 \
  --max-tokens 64 --prompt-tokens 128
```

Phase 7 initial result (after warmup):
- Single request 64 tokens: decode **105.8 tok/s**, wall 0.811 s.
- Continuous 12 requests / 480 completion tokens: **max_active=8**, wall 3.496 s,
  aggregate **137.3 tok/s** (sequential prefills were the main overhead).

Phase 9 update (batched prefill + batched MoE decode kernel for B=2..8):
- Single request: decode 105.5 tok/s, wall 0.789 s.
- Continuous 12 requests / 480 tokens: **max_active=8**, wall **1.785 s**, aggregate
  **268.9 tok/s**.
- TP2 continuous: single request 110.4 tok/s; continuous wall **1.539 s**, aggregate
  **312.0 tok/s**.
- Batched prefill (`_prefill_many` / `forward_chunk_batched_prefill`) groups exact
  non-approx requests up to `prefill_batch_tokens=2048` and reads weights once per
  group instead of once per prompt; `Engine.generate_batch` uses the same batched
  prefill path.
- Batched custom MoE decode kernel for B=2..8 replaced gather_qmm, saving ~30% on
  the 28-layer expert chain (B=8: 11.86 → 8.23 ms; B=4: 7.12 → 4.52; B=2: 4.10 → 2.64).

Interpretation: batched prefill removed the sequential-prefill bottleneck; the
remaining gap to decode-only fixed-batch B=8 (~487 tok/s single, ~610 TP2) is
scheduler batching/occupancy and prefills.

## 4. Limitations / next steps

1. **Sequential prefill blocks decode**: admitting/prefilling new requests inside a
   step pauses all active decoding. Next step is chunked/interleaved prefill or
   batched prefill.
2. **Logits handling**: non-greedy path evals per row; greedy path concatenates rows
   which copies [B,V] logits; could keep a single batch logits tensor aligned with
   active order and avoid concat on no-membership-change steps.
3. **BatchSession rebuilding**: rebuilding on every membership change stacks GDP
   states and constructs a new BatchSession; cost is small for B=8 but could be
   optimized with stable slot allocation/in-place updates.
4. **Common cache/memory**: DSA KV/indexer and MTP caches now share a unified
   paged pool with refcounted prefix snapshots and copy-on-write partial pages
   (see [`PAGED_KV.md`](PAGED_KV.md)); GDP recurrent state remains small and
   per-session.
5. **Single-node only**: scheduler raises NotImplementedError under TP; server still
   single-node. Batched TP scheduler would need TP logits combine/token broadcast in
   scheduler step and server worker with mlx.launch not HTTP (unchanged limitation).
6. **Cancellation**: disconnected streamed requests are dropped at next sample, but
   queued cancelled requests still get prefilled once; server has no read timeout or
   queue cap yet.
7. **Batched prefill** and a batched custom MoE decode kernel for B=2/4/8 remain open
   performance items; also packed MoE all-reduce may behave differently under
   continuous batching.


## 5. TP2 continuous batching (Phase 8A)

`ContinuousBatchScheduler` no longer rejects TP: both ranks construct the scheduler,
submit identical requests, and call `step()` in lockstep. `_step_tp()`:
- prefills identically on both ranks using existing TP collectives;
- combines local vocab-shard logits via `Engine._combine_batch_logits`
  (all-gather on both ranks);
- rank 0 samples (batched greedy argmax or per-row sampler) and broadcasts a
  per-row code vector (`0` finished, `token+1` continuing) via
  `Engine._broadcast_int_vector`;
- rank 1 applies codes to keep the active list identical and emits placeholder
  done events; no logits sampling/tokenization on rank 1.

Validation:
- 5-prompt test (4 immediate + 1 delayed, max_tokens 8, greedy) under
  `mlx.launch`: rank0 tokens matched TP single-request `Engine.generate`
  in all 5 cases; the 5th prompt differs from single-node output because TP model
  numerics differ (confirmed by direct TP `Engine.generate`).
- Continuous benchmark (prompt 128, max_batch 8, 12 requests, max_tokens
  64/48/32/16 cycles):

| Mode | Single request decode | Continuous 12 requests wall / max_active | Continuous aggregate |
|---|---:|---:|---:|
| Single node (Phase 12/14 path) | 133.5 tok/s | 1.636 s / 8 | **293.4 tok/s** |
| TP2 JACCL (Phase 15) | 163.2 tok/s | 1.373 s / 8 | ~**349.5 tok/s** |

(Phase 14: TP2 158.9/352.0; Phase 13: TP2 155.0/351.5; Phase 12: single 133.5/293.4,
TP2 146.9/343.4.) Phase 13 same-encoder fence wait/barrier/scheduler + fused coherent
touch cut TP exposed collective overhead to ~0.97 ms/token; Phase 14 fused shared-w1/
dense/DSA T=1 kernels cut TP body to ~5.52–5.55 ms; Phase 15 MLX wait-fusion into custom
wide kernels cut it to ~5.41–5.44 ms (exposed collectives ~0.66 ms, 72/100 waits fused),
lifting TP2 single-request continuous decode to 163.2 tok/s. Aggregate continuous
throughput is ~noise around 350 (batched requests already amortize collectives). TP2
continuous is ~19–20% faster than single-node continuous; server remains single-node
(`ThreadingHTTPServer` + scheduler worker); TP scheduler is used via `mlx.launch`
scripts/benchmarks.
