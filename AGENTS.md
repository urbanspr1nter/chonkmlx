# AGENTS.md — ChonkMLX (NemoChonk / Mistral 5 Nano inference engine)

Concise handoff for continuing work. Detailed history/benchmarks live in
`docs/` (`PERFORMANCE.md`, `EVALS.md`, `PAGED_KV.md`, `CONTINUOUS_BATCHING.md`,
`BATCHED_DECODE.md`, `RDMA.md`, `MCDMA_RESEARCH.md`); git history has older logs.


### Prefix-cache metadata / working-set budget fix (Dec 26 2026 ~18:35 PST)

- Diagnosed from the degraded state: `PagedPrefixCache` charged only unique KV
  pages. Every cached entry also retained 32 GDP layers' `state` + `conv_state`
  arrays (13.55 MiB/entry at TP2), `last_hidden`, and token ndarray outside the
  pool; 641 entries held 8.48 GiB/rank unaccounted. Degraded server active
  memory was ~80.2 GiB vs MLX allocator `gc_limit = 0.95 * 77.76 = 73.87 GiB`,
  with buffer cache collapsed to 43 MiB and frequent BufferCache clears.
- Fixed in public repo: `PagedPrefixCache` tracks a separate page budget and
  `metadata_budget` (`metadata_used_mb`, `page_used_mb`, `used_mb`), charges
  snapshot metadata on insert and LRU-evicts on either budget; fixed non-first
  entry removal hitting dataclass numpy-array equality (`eq=False` + identity
  removal); planner now reads MLX `max_recommended_working_set_size` and caps
  planned base + vision + pool + metadata below 85% of the allocator GC limit,
  reserving 15% of the effective pool budget as `prefix_metadata_mb`; server
  passes it through, Engine direct uses `pool_budget_mb`, health/metrics expose
  the new fields; docs/env example updated.
- Validation: controlled TP2 reproduction showed metadata leak accounting
  (64 entries -> 0.875 GiB active delta vs 22.5 MiB charged page), cache cliff
  at >=74 GiB, but did NOT reproduce the server's throughput collapse at 82 GiB
  in short runs (decode/prefill remained healthy), so TP2 fence/JACCL issue
  below is still open. Tests passed: pure 17, paged 16, prefix 6, hardening 9,
  MTP 12, SSE 3.
- Deployed to both Macs and restarted TP2 server. Startup budget line:
  `available=27.5GB ... max_kv_mb=13968 prefix_cache_mb=10477
  prefix_metadata_mb=3666 gc_limit=73.9GB safe_active=62.8GB` (explicit env
  request 24000+18000 capped to safe pool 24435 MB / 1086 pages). Health after
  startup: active ~50.8 GiB, cache ~5.4 GiB; cached chat follow-up reports
  `page_used_mb=22.5`, `metadata_used_mb=13.55`, `used_mb=36.05`.

### Debug mode added (Dec 26 2026 ~20:05 PST, built locally; deploy after live session)

- New `chonkmlx/debug.py`: thread-safe `TimingRing` (bounded 512 events, cumulative
  counts, step/phase p50/p90/p99/max, progress/busy tracking), persistent debug
  logger, diagnostics capture, and non-destructive stall watcher.
- CLI/env: `--debug` / `CHONKMLX_DEBUG=1`, `--debug-log-dir` /
  `CHONKMLX_DEBUG_LOG_DIR` / `CHONKMLX_LOG_DIR` (default `~/.chonkmlx/logs`),
  `--debug-stall-s` / `CHONKMLX_DEBUG_STALL_S` (default 30s, 0 disables
  watcher). Working with `scripts/tp2_server_entry.py` via env.
- Debug log: `chonkmlx-r<rank>-<timestamp>.log` under log dir; console keeps
  requested log level while file gets DEBUG. Path printed in startup banner
  (`🔧 debug logging enabled: ...`) and `/health.debug.log_path`.
- Instrumentation (`chonkmlx/batching.py`): timing ring added to scheduler
  (`submit`, `image_init`, `prefill_start`, `prefill_done`, phase events for
  `vision`, `prefill`, `prefill_batch`, `mtp_round`, `step`/`step_start`).
  `prefill_progress` now includes `phase` (`vision`/`prefill`), `images`, and
  `vision_layers_done/total` when applicable.
- Observability: `/health.debug.timing` summary; `/metrics` adds debug enabled,
  ring/busy/progress, step/phase latency gauges, slow-event and image-request
  counters; `GET /debug/recent?limit=N` returns ring events; `GET /debug/snapshot`
  writes health/timing/system/sample diagnostics to timestamped dir. Watcher
  records memory every 5s and on busy + no progress >= stall_s captures once per
  stall episode (does not kill/restart).
- Diagnostics UI (`chonkmlx/dashboard.py`, served at `/ui` or `/dashboard`,
  self-contained dense page, no external assets): memory/GC/pool/prefix gauges,
  current prefill phase + images + vision layer progress, MTP stats, timing
  phase table + step percentiles, debug/runtime panel, recent event ring table
  with text/kind/slow filters, pause/refresh/interval controls, copy diagnostics
  and `/diagnostics.json` download, snapshot button (debug-only). Added
  `/diagnostics.json`; `/debug/recent` now works even without `--debug` while
  `/debug/snapshot` remains debug-only. Startup banner prints UI URL.
- Validation: pure tests 26 plus Mac MLX tests passed at deployment
  (`tests.test_sse_keepalive_mlx` 4 incl debug endpoints, scheduler hardening 9,
  MTP 12). Deployed to both Macs and restarted TP2 server with
  `CHONKMLX_DEBUG=1` in `~/.chonkmlx/server.env` (backup:
  `~/.chonkmlx/server.env.bak_predebug`). Startup prints rank debug log paths and
  `📊 diagnostics UI: http://HOST:PORT/ui`. Verified live: `/ui` 200 (24 KB),
  `/diagnostics.json` (tp2/status ok/recent), `/debug/snapshot` writes
  `health.json/timing.json/system.txt/sample.txt` (~1.3s), text + image request
  OK (image request instrumented 30 vision layers + prefill phases).
- Deployment note: a too-fast restart once left distributed init at `tp_size=1`
  (silent `strict=False` fallback -> full model/52 GB active/full-model planner
  collapse). Clean kill + wait until no local/remote `tp2_server_entry.py` and
  port closed + 4s settle restored normal TP2 (`tp_size=2`, pool 24.4 GB,
  active ~50.8 GiB). Worth adding an Engine fail-fast guard when MLX_RANK/JACCL
  env is present but group size <= 1.

## Current triage — TP2 fence degradation RECURRED on fixed lib (Dec 26 2026 ~17:45 PST)

### Immediate state (preserve for debugging)
- TP2 server is **still RUNNING in degraded state** for observation:
  `mlx.launch` PID `57620`, rank0 PID `57625` on mac1, rank1 PID `24135` on mac2;
  started 11:08 PST on patched lib md5 `b887ecf56453f48ba74ac6fa0e5f3fd0`.
  Uptime ~6.5 h, ~645 solo requests, 528,674 solo tokens.
- Degradation timeline today: logs 17:27–17:30 decode fell to
  122/106/126/80/118/60/80/32 tok/s; a request from ~17:30 timed out
  `status=499 duration_ms=310951 client_disconnect` at 17:36:04. Current request at
  17:44: prompt **293,646**, `approx:true`, position **101,447** at
  **elapsed 182.3 s** (~550 tok/s vs ~3,000 tok/s normal). Still advancing slowly,
  effectively livelocked.
- Captured evidence on the Macs (do not overwrite):
  mac1 `/tmp/degraded_health.json`, `/tmp/degraded_log_tail.txt`,
  `/tmp/sample_degraded_mac1.txt`, `/tmp/sample_now_pref.txt`;
  mac2 `/tmp/sample_degraded_mac2.txt`.
- Both rank samples again show the same signature: main eval thread in
  `Scheduler::wait_for_capacity`; CPU stream thread wedged/spinning in
  `Fence::wait` CPU lambda + JACCL `all_reduce`/`all_sum`; Metal
  `IOGPUCommandQueueSubmitCommandBuffers` blocked. Rank1 sample: 123/193 samples in
  JACCL all_sum, 33/193 in CPU `Fence::wait`.
- Decision pending: leave server up briefly to inspect live state; kill all ranks
  before rebuilding/testing Macs, then restart on the next lib. Do NOT run a second
  heavy MLX process while server is up.

### Why the earlier fix was insufficient
- Commit `e34a662` claimed to fix the TP2 fence livelock by restoring upstream
  isolated spin-wait encoder (`Fence::wait` ends/restarts encoder +
  `end_encoding(true)`, MLX PR #4689) and making wait-fusion pending path inert,
  while keeping fused `coherent_update` + scheduler task batching. Current
  recurrence proves this was not sufficient (or another retained patch component /
  JACCL interaction is the real trigger).
- Be honest: earlier "fixed" docs are premature; treat TP2 fence livelock as ACTIVE.

### Next experiments / suspects
1. Rebuild libmlx with **stock `Fence::update`** (revert fused `coherent_update` to
   input_coherent + barrier + fence_update), keeping isolated wait; test stability.
2. Revert patched **`scheduler.cpp` task batching** (single task per lock loop) while
   keeping isolated wait/coherent_update; test stability.
3. Test **stock MLX 0.33 libmlx** with `MLX_METAL_FAST_SYNCH=0` and `=1` (download
   wheel/extract stock dylib from PyPI into a temp lib path) to isolate our patch.
4. Inspect degraded health JSON for prefix-cache/pool/memory state; check JACCL
   connection/QP errors via server logs (`Connection::check_stalled` would error).
5. Add a reliable repro/soak that forces long-lived TP2 decode+prefill cycles and
   detect fence degradation; compare variants with per-round latency tracking.

### Rebuild infrastructure (on mac1)
- Source: `/tmp/mlx-033` = MLX v0.33.0 with fence.cpp fixed + local build hacks:
  CMakeLists forces `MLX_METAL_VERSION=400` and kernels/CMakeLists skips
  metallib build (no `metal` compiler on Mac; reuses existing wheel `mlx.metallib`);
  `/tmp/mlx-033/mlx_scan_headers.py` replaces `xcrun metal` header preprocessing in
  `make_compiled_preamble.sh` (build-only hack; do not commit to patch).
- Build dir `/tmp/mlx-build-shared` configured
  `-DBUILD_SHARED_LIBS=ON -DMLX_BUILD_TESTS=OFF -DMLX_BUILD_EXAMPLES=OFF
   -DMLX_BUILD_BENCHMARKS=OFF -DMLX_BUILD_PYTHON_BINDINGS=OFF -DMLX_BUILD_GGUF=OFF
   -DMLX_BUILD_SAFETENSORS=ON`; `ninja mlx`; output
  `/tmp/mlx-build-shared/libmlx.dylib` (links existing package libjaccl.dylib).
- Tools: `/tmp/mlxtools/venv/bin/{cmake,ninja}`.
- Deploy: copy `libmlx.dylib` to `~/.chonkmlx/venv/lib/python3.12/site-packages/mlx/lib/`
  on both Macs (copy to the same venv path on Mac2); rerun `scripts/check_runtime.py`.
- Backups on each Mac: `/tmp/libmlx.dylib.orig` (pre-e34a662 patched lib with
  PendingFenceWait), `/tmp/libmlx.dylib.fixed_wait_only` (current e34a662 lib).
  Existing `mlx.metallib` and `libjaccl.dylib` are unchanged stock 0.33.
- General patch file in repo: `scripts/mlx_0.33_fence_fast_synch.patch` (e34a662);
  source test copy `/tmp/mlx-033-clean` stock clone for validating patches.
- Stress: `/tmp/mtp_tp2_stress.py N P MAXLEN` (TP2 MTP decode with slow-round logs);
  new lib short stress `/tmp/stress_mtp_fixed2.log` (8000 tokens, 256 prompt, 227.6 tok/s,
  0 slow). `/tmp/hostfile_jaccl_nofast.json` sets `MLX_METAL_FAST_SYNCH=0`;
  `/tmp/stress_mtp_nofast.log` showed fast-synch-off much slower (~50 ms rounds).
- Incident harness transcript (scratch directory outside repo) confirmed two
  incidents: turn6 step64 300 s idle timeout, turn7 step40 ~217 reasoning chunks
  over 611 s (~0.4 tok/s); not prompt-specific.

### Earlier resolved fixes (do not regress)
- **`<unk>` loop:** `dsa_topk_coop_t1` device-scope barriers/fences; non-finite
  logits guards in engine; regression tests paged 13/13 etc; 800k topk stress and
  20k MTP replay clean.
- Repo state: public `chonkmlx` at commit `e34a662`; Mac `chonkmlx/`, scripts, tests
  synced; `scripts/check_runtime.py` expects md5 `b887...` (will change per rebuild).

## 1. Goal, constraints, decisions

- Custom MLX + Metal inference engine for **NemoChonk-Nano-95B-A7B-Preview**
  (Mistral 5 Nano): fast prefill/decode, full generation options, Pixtral
  multimodal input, 1,048,576 max context, single-node and TP2 over Thunderbolt
  RDMA/MLX JACCL.
- **Never quantize weights further for performance** (checkpoint-faithful:
  MXFP8 trunk, checkpoint MXFP4 routed experts, BF16 router gate/down/up; GDP
  and LM head use MXFP8 at load). Experimental MXFP4 code/artifacts removed.
- Final branding/package `chonkmlx` (launcher `scripts/chonkmlx`, `chonkmlx`
  console entry). Personal/coworker agentic use only: **no auth/TLS/multi-tenant
  or quotas required**.
- **TP2 failure policy:** no built-in watchdog/auto-restart; if either rank
  fails, kill all ranks and restart cleanly.
- **Reasoning history:** preserve historical assistant `reasoning_content` by
  default (`preserve_reasoning=True`); opt-in strip with `--strip-reasoning` /
  `CHONKMLX_STRIP_REASONING=1`.
- **Defaults:** model max context **1,048,576** (`resolve_max_model_len`);
  `min_p=0.005` (`DEFAULT_MIN_P` in `server_utils.py`); reasoning effort falls
  back to template **high** unless request/env/flag overrides production uses
  `max`; MTP off in fresh CLI unless `--use-mtp`/`CHONKMLX_MTP=1`; server
  `max_tokens` defaults to remaining context and is clamped in `server.py`.
- **MTP policy:** acceptance-based depth only (`_mtp_choose_depth`); never set
  `kdyn=0` from low `p_est` (caused real regression). Default
  `mtp_rounds_per_step=8` to amortize TP control exchange; no context-length
  toggle yet. MTP is solo-only under concurrency with handoff/resume.
- **Eval discipline:** kill+archive jobs before syncing/restarting servers;
  never mutate config mid-run; preserve Pi transcripts/trajectory/logs before
  killing containers/trials.
- **Validation discipline:** every real fix needs a regression test/benchmark;
  decode rate and prefill latency are first-class metrics; don't accept
  unexplained slowdowns.
- **Attribution:** see `THIRD_PARTY_NOTICES.md` + `LICENSES/`; specific adapted
  code is `chonkmlx/config.py` (vLLM fork Apache-2.0 pattern/weight mapping),
  MCDMA `rpc/fabric_check.c` helper portions in
  `benchmarks/research/{rdma_custom_allreduce.c,mcdma_metal_seam.m}`, and the
  MLX patch `scripts/mlx_0.33_fence_fast_synch.patch`. ChonkMLX itself is
  **Apache-2.0** (`Copyright 2026 Roger Ngo`; top-level `LICENSE`/`NOTICE`;
  SPDX headers in source files).
- **Runtime pins** (`pyproject.toml`): `mlx==0.33.0`, `numpy==2.5.5`,
  `pillow==13.0.0`, `opencv-python-headless==5.1.0.95`,
  `mistral_common==2.0.0rc1`. Tested patched `libmlx.dylib` md5
  `b887ecf56453f48ba74ac6fa0e5f3fd0` (patch:
  `scripts/mlx_0.33_fence_fast_synch.patch`; stock MLX also runs).
  `scripts/check_runtime.py` verifies versions/checksum.

## 2. Environment / machines

- Local repo: `<repo-root>` on the workstation (`origin` is a private git
  remote; branch `main`). Model source: `<local-model-cache>/NemoChonk-Nano-95B-A7B-Preview`.
  Scratch: `<local-scratch>/inference-engine-scratch/`.
- Production TP2 Mac Studios (M5 Ultra 64-core GPU, 96 GB, macOS 27.2.1):
  - **mac1 (head)** `<mac1-ssh-alias>` (VPN), LAN `<mac1-lan-ip>`, TB
    `<mac1-tb-ip>`; `en3`/`rdma_en3`.
  - **mac2** `<mac2-ssh-alias>` (VPN), LAN `<mac2-lan-ip>`, TB `<mac2-tb-ip>`;
    `en3`/`rdma_en3`.
  - SSH mac1→mac2 uses `<mac2-tb-ip>` (keys installed); hostfile
    `/tmp/hostfile_jaccl.json` (generated by `scripts/make_jaccl_hostfile.sh`).
  - Both: deployment code `$HOME/.chonkmlx/engine` (symlink to
    `$HOME/nemochonk/engine`), venv `$HOME/.chonkmlx/venv`, converted weights
    `$HOME/.chonkmlx/models/converted` (~56 GB), cache GSM8K. Python 3.12 via
    uv. Macs lack `rg`; zsh breaks `echo ===X===` (use `printf`); `mlx.launch`
    rejects `--host`; use `nohup ... >log 2>&1 </dev/null &`.
- **Live TP2 server** (check `ps`/health; PID changes on restart):
  - Started via `CHONKMLX_ENV_FILE=~/.chonkmlx/server.env scripts/run_server.sh`
    from `~/.chonkmlx/engine`; head is `mlx.launch` on mac1 (last seen PID
    `54105`, rank0 child `54111`; rank1 over SSH `<mac2-tb-ip>`).
  - Endpoint: LAN `http://<mac1-lan-ip>:8000/v1`, VPN
    `http://<mac1-vpn-ip>:8000/v1`; health `/health`; log
    `/tmp/chonkmlx_server.log`; model name `NemoChonk-Nano-95B-A7B-Preview`.
  - `~/.chonkmlx/server.env`: `TP=1`, `HOSTFILE=/tmp/hostfile_jaccl.json`,
    `MAX_MODEL_LEN=1048576`, `MAX_BATCH=8`, `MAX_QUEUE=256`,
    `PREFIX_CACHE_MB=18000`, `MAX_KV_MB=24000` (unified pool 42 GB = 1866
    pages), `APPROX_PREFILL=auto`, `MTP=1`, `MTP_DEPTH=3`,
    `MTP_ROUNDS_PER_STEP=8`, `MAX_BODY_MB=512`, `DEFAULT_REASONING_EFFORT=max`,
    `DEFAULT_MAX_TOKENS=0` (remaining context), `DEFAULT_MIN_P=0.005`,
    `SSE_KEEPALIVE_S=5` (default).
  - Startup prints config line, `✅ ChonkMLX server ready to receive requests
    at http://...`, and health now exposes `prefill_progress`.
- **M3 Max 128 GB**: single-node clone at `<repo-root>`; stock MLX worked,
  ~40 tok/s single-node; needs `git pull` for latest; requires model HF path
  or converted dir. `chonkmlx` launcher auto-creates `~/.chonkmlx/venv`,
  installs pinned deps, auto-converts raw HF dir to
  `~/.chonkmlx/models/<name>-converted` (same `-m`/env reuses it; bare no-`-m`
  only checks `CHONKMLX_MODEL`/`CHONKMLX_WEIGHTS` or
  `~/.chonkmlx/models/converted`). Symlink `~/.local/bin/chonkmlx` remains
  optional/manual (for bare command from any cwd; `./scripts/chonkmlx` works).
- Eval VM (8 vCPU/32 GB): Harbor viewer `http://<eval-vm-host>:8080`, workspace
  `~/evals/terminal-bench/`, launch `~/evals/terminal-bench/run_pi_vllm.sh`;
  completed job `pi-vllm-mtp8-3x` under `jobs/`; archives in `aborted_jobs/`.
  Protocol: 3-trial c=2 Pi job, model URL `http://<mac1-lan-ip>:8000/v1`,
  `reasoning_effort=max`, 1M context/window, `disable_web_search=true`.
  Preserve transcripts (`sessions/*.jsonl`, `trajectory.json`, `pi.txt`, job
  logs) before killing containers.

## 3. Model architecture / math facts

- `dim=3072`, 40 logical blocks from 72-sublayer pattern: **32 GDP** linear
  attention, **8 DSA** sparse attention (topk 2048, indexer 4 heads×128,
  BF16 indexer keys/scores, NoPE MQA 16 q heads×256, 1 KV head; KV cache BF16
  paged), **4 dense FFN** (clamped ReLU², clamp 16), **28 shortcut-MoE**
  (512 routed experts top-10, latent768, expert hidden4096, shared expert,
  routed scale3.16, checkpoint MXFP4 experts; BF16 router gate/down/up;
  score-space router bias; clamped_relu2_moe BF16 intermediate rounding).
- 3-stream wide residual: read/write logits (sigmoid / 2*sigmoid),
  retention `1-0.1*sigmoid(-x)`, BF16 streams for Nano; each block read →
  mixer → write → read → FFN/MoE → write; shortcut-MoE has shortcut read/norm.
- GDP: 24 heads, qk128, v64, conv width4+SiLU, 3 Householder steps, softplus
  decay (`neg_exp_a=-exp(A_log)`); layout facts in `config.py`/`model.py`;
  FP32 state `[H,64,128]`; custom fused decode/prefill/batched Metal kernels.
- Vision: Pixtral 30-layer tower, 2D RoPE, patch conv14, 2×2 patch merger
  `(d,kh,kw)` layout, adapter w_in/GELU-tanh/w_out; image tokens `[IMG]`=10,
  `[IMG_BREAK]`=12, `[IMG_END]`=13; preprocessing via `mistral_common`.
- MTP: one shared decoder layer repeated depth3 (DSA + latent MoE), input
  concat norm(emb)+norm(target hidden), fills MTP KV/indexer cache during
  prefill; speculative verification T≤4 with GDP state capture/commit; solo
  only under concurrency, handoff/resume with RNG state.
- Quantization: MXFP8 trunk + LM head + GDP projections at load; MXFP4 routed
  experts only; checkpoint-faithful.

## 4. Code map (`chonkmlx/`)

- `config.py` — params parsing, layer pattern mapping, `resolve_max_model_len`.
- `convert.py` — HF shards → `embed.safetensors`, `layer_XX.safetensors`,
  `vision.safetensors`, `mtp.safetensors`, `manifest.json`, params/tekken.
- `safetensors_io.py`, `tokenizer.py` (Tekken chat/tools/images,
  `preserve_reasoning`, incremental decoder), `sampling.py`
  (`SamplingParams` default `min_p=0.005`, greedy/GPU/CPU-minp fast paths).
- `model.py` — `Model`, `Session`, `BatchSession`; wide-residual, GDP, DSA
  dense/paged/grouped-approx/exact paths, MoE, vision; paged helpers
  (`_paged_write`, `_paged_range`, `_paged_gather_kv`), exact prefill
  indexer `_prefill_indexer_topk`.
- `kernels.py` — custom `mx.fast.metal_kernel` kernels: wide read/write
  fused pairs, GDP decode/prefill/batched, clamped ReLU², router top-k, MXFP4
  T1 expert kernels + batched experts, MXFP8/BF16 GEMV decode, paged pool
  in-place `pool_write_rows`/`pool_copy_page`/`pool_gather_kv`, DSA indexer
  T1/paged/multi-query, exact prefill `dsa_prefill_keys` +
  `dsa_prefill_topk` + fused `dsa_prefill_keys_topk` (candidate fast path,
  deterministic index tie-break, in-kernel bitonic sort), min_p support rows,
  prefetch_alloc decodes, wait-fusion markers.
- `paged_kv.py` — `PagePool`/`PageTable`/`PagedPrefixCache`; page size2048,
  unified active+prefix pool; snapshots by page refs, COW; `read_pool_range`,
  `write_pool_rows`, `write_pool_range`.
- `batching.py` — `ScheduledRequest`, `ContinuousBatchScheduler`: chunked
  prefill/MTP/continuous batching, prefix cache restore/capture, incremental
  prefill chunks (`prefill_step_tokens=256`, `cold_prefill_step_tokens=1024`,
  `prefill_chunk_size=2048`), approx/exact selection, MTP handoff/resume,
  stats incl `prefill_progress`.
- `engine.py` — `Engine` (`max_model_len` defaults model max, budgets, warmup,
  `generate`/`generate_batch`), `_prefill`, `_prefill_suffix`, MTP loops,
  adaptive depth `_mtp_choose_depth`.
- `mtp.py` — `MTPHead` load/shard/materialize, paged cache, prefill_cache,
  draft_step.
- `server.py` — stdlib `ThreadingHTTPServer` + `SchedulerClient` owning
  MLX Engine/scheduler on a dedicated worker thread; OpenAI chat/completions,
  models/health/metrics, SSE keepalive (`sse_keepalive_s=5`), think/tool
  streaming parsing, `ChonkHTTPServer` suppresses benign disconnect
  tracebacks, ready banner, `serve()`.
- `cli.py` — `generate`, `chat`, `serve`, `bench`, `convert`, `info`, global
  flags incl `--use-mtp`, `--strip-reasoning`, `--max-model-len`, approx flags.
- `server_utils.py` (`DEFAULT_MTP_ROUNDS_PER_STEP=8`, `DEFAULT_MIN_P=0.005`,
  `clamp_max_tokens`, `access_log_fields`), `memory.py` (RAM budget planning),
  `metrics.py`, `streaming.py`, `vision.py`.
- `scripts/chonkmlx` launcher (auto venv/deps/convert; `tp2` wrapper),
  `scripts/run_server.sh`, `scripts/tp2_server_entry.py`,
  `scripts/bootstrap_mac.sh`, `scripts/check_runtime.py`,
  `scripts/make_jaccl_hostfile.sh`, `scripts/install_launchd.sh`.

## 5. Current performance / validation snapshot

- Decode (M5 Ultra):
  - Single-node short context: **~105–106 tok/s** (9.46 ms/tok).
  - TP2 JACCL RDMA short context: **~110–111 tok/s** (raw all-reduce ~6 µs;
    TP2 body ~8.3 ms, all-reduce chain adds; head sharding).
  - Pelican long/stochastic: **178.2 tok/s** (13,160 tokens, decode 73.86 s,
    MTP accepted 6080/9305=65%, 1.86 tok/round); direct engine 2k ~190 tok/s.
  - Full GSM8K avg@4: single **97.37%**, decode 173.08 tok/s; TP2 **97.21%**,
    decode 220.65 tok/s (+27.5% decode, −21.4% wall). Details `docs/EVALS.md`.
- Exact suffix prefill benchmark (`benchmarks/exact_suffix_prefill_bench.py`,
  L=300k, suffix=1024, `--fill-kv`, TP2/single):
  - Original baseline: single 543.6 ms / 1882 tok/s; TP2 482.4 ms / 2122 tok/s.
  - Current (`9cf71f0`): single **500.8 ms / 2045 tok/s**; TP2
    **421.7 ms / 2428 tok/s** (−12.6% latency / +14.4% throughput TP2).
  - Live TP2 server streaming check after warm 300k prefix: suffix prompt
    315,968 (300,002 cached, **15,966 new**) prefill **6.883 s = 2320 tok/s**,
    decode 147.4 tok/s. Old observed spike was 26.2 s for 16,498 new tokens.
- Long context: grouped approximate prefill ≥32768 only for long unprefilled
  spans; prefix-cache suffix prefill remains exact (approximating suffix broke
  quality earlier). 900k-token prompt prefilled 312.21 s (~2882 tok/s) on one
  96 GB M5 Ultra; aggressive needle 20/20 across 16k/64k/256k/900k depths up
  to .999; max 1M context works. Details `docs/PERFORMANCE.md`.
- Concurrency soak (TP2 server, stochastic recommended sampling, 64 decode
  tokens; `benchmarks/soak_concurrency.py`):
  - 17.8k ctx: B1 119.7 tok/s; B4 81.6 (275 agg); B8 45.8 (289 agg);
    B16 44.0 (302 agg).
  - 71.1k ctx: B1 **202.1** (solo MTP); B2 105.3 each (172 agg); B4 71.6
    (239 agg); B8 46.6 (**310 agg**); B16 44.1 (**312 agg**); 5-round soak
    0 errors, 0 evictions, 100% prefix hits. `max_batch=8`; B16 queues 2nd
    batch.
- Batched decode (`Engine.generate_batch`): aggregate B=1→8 single 108→405
  tok/s, TP2 115→495 tok/s; 71k B1 MTP ~202 tok/s. Details
  `docs/BATCHED_DECODE.md`.
- Final eval `pi-vllm-mtp8-3x` (3 trials c=2, 0 errors): **1/3 pass**
  (mean .333, pass@2 .667); 759 reqs, 190.9M prompt / 99.34% cached /
  662,660 completion; decode median 92.9 tok/s, p90 119, max 231.8; failures
  were task/parser capability not engine degeneration. Details `docs/EVALS.md`.
- M3 Max 128GB single-node (~40 tok/s decode; stock MLX, no TP).
- Runtime pins verified OK on mac1; pure tests **20/20**; latest MLX suites
  (run each separately with server stopped): paged **11/11**, prefix **6/6**,
  hardening **9/9**, MTP **12/12**, multimodal **6/6**, SSE **3/3**.
  (`test_mtp_prefix_reuse_and_stream` is stochastic/unseeded and occasionally
  samples EOS first; rerun if it flakes — deterministic seed would be a small
  cleanup.)

## 6. Key recent fixes / design notes

- **Unified paged pool**: page2048; active+cached share one 42 GB pool (server
  split 24 GB KV/18 GB prefix budgets, physical capacity shared). Snapshot =
  page references, COW on partial page. LRU charges unique physical pages once.
  All pool writes/copies/gathers use in-place custom kernels; MLX
  `slice_update` on the 42 GB flat pool materialized full-pool copies (fixed).
- **Exact suffix prefill**: scheduler approximates only when unprefilled span
  `n - start >= approx_threshold`; cache-hit suffixes stay exact. Exact indexer
  uses fused `dsa_prefill_keys_topk`: one 1024-thread group per query row,
  computes 4-head BF16 score keys/ReLU/weights → sortable uint32 keys, writes
  scratch + share-memory pass-0 histogram in one scan (bitwise matches
  `dsa_prefill_keys`), candidate fast path in shared (up to 7136 indices; 2
  = full key scans instead of 4; fallback if bucket overflows), deterministic
  lowest-index tie-break via 20-bit index radix, in-kernel bitonic sort for
  ascending indices. TP2 splits query rows across ranks and exchanges
  `[h,kk]` int32 via one all_gather; T=1 decode/grouped prefill use cooperative
  top-k (single launch).
- **Exact-prefill hang fix**: old cooperative spin-barrier top-k launched per
  row inside prefill graph could deadlock (`mlx Scheduler::wait_for_capacity`;
  old samples/logs preserved on mac1/mac2 `/tmp/sample_srv.txt`,
  `/tmp/sample_rank1.txt`, `/tmp/chonkmlx_server.hang.log`). Prefill now uses
  non-spinning multi-row kernel only; no recurrence. `/health` exposes
  `prefill_progress` (prompt_tokens/position/approx/elapsed_s).
- **Server defaults/fixes**: model max 1M default propagated to
  `SchedulerClient.max_model_len` (previously None → 500 in clamp); default
  `min_p=0.005`; ready banner; benign client reset/timeout tracebacks
  suppressed (request still logs clean `status=499 client_disconnect`);
  SSE headers flush immediately and `: keepalive` comments every 5 s during
  prefill; `max_tokens` clamped to remaining context.
- **MTP regression fixed**: removed scheduler-only no-spec fallback from low
  `p_est`; raised default `mtp_rounds_per_step` to8; MTP prefix snapshots filled
  during prefill and restored with boundary row; fallback to target-only
  snapshot disables MTP rather than re-prefilling.
- **Long-context DSA**: multi-query paged indexer kernel for T=2..4 verify when
  `pos >= 2*index_topk` (`CHONKMLX_DSA_MULTI=0` disables); fused sorted top-k;
  batched DSA per-sequence exact topk (fix `9a5efa1`); prefix snapshot exact
  tail; grouped approx prefill G256/R4/tail32.
- **MTP handoff/resume**, continuous batching scheduler, fixed-batch decode,
  prefix cache snapshot restore/capture, exact suffix state handling tested by
  `test_prefix_cache_mlx.py`, `test_scheduler_mtp_mlx.py`,
  `test_scheduler_hardening_mlx.py`.
- **Reasoning history**: default preserve; `--strip-reasoning` removes old
  reasoning_content; previous failure mode was Vibe looping when history was
  dropped.
- **Multimodal**: fixture `tests/fixtures/images/unicorn_bunny_dalia.png`;
  tests cover DALIA, quadrant Blue, red square, multi-image layout/cap,
  data-URL/path parity, HTTP nonstream/stream/invalid, TP2 image parity
  (`benchmarks/tp2_multimodal_parity.py`).
- **Docs/eval history** retained in `docs/EVALS.md`, `docs/PERFORMANCE.md`,
  `docs/PAGED_KV.md`, `docs/CONTINUOUS_BATCHING.md`, `docs/BATCHED_DECODE.md`,
  `docs/RDMA.md`, `docs/MCDMA_RESEARCH.md`.

## 7. Tests / benchmarks / commands

- Pure tests (no MLX/weights, local):
  `python3 -m unittest tests.test_prefix_cache tests.test_memory_budget tests.test_streaming tests.test_metrics tests.test_server_utils`
- MLX tests on Mac (stop server first; run **each module separately** to avoid
  loading multiple 56 GB engines):
  `cd ~/.chonkmlx/engine && "$HOME/.chonkmlx/venv/bin/python" -m unittest <module>`
  Modules: `tests.test_paged_kv_mlx`, `tests.test_prefix_cache_mlx`,
  `tests.test_scheduler_hardening_mlx`, `tests.test_scheduler_mtp_mlx`,
  `tests.test_multimodal_mlx`, `tests.test_sse_keepalive_mlx`.
- Exact suffix benchmark (single or TP2):
  ```bash
  mlx.launch --hostfile /tmp/hostfile_jaccl.json \
    --python "$HOME/.chonkmlx/venv/bin/python" \
    --cwd "$HOME/.chonkmlx/engine" \
    benchmarks/exact_suffix_prefill_bench.py \
    --contexts 300000 --suffix-tokens 1024 --chunk-size 1024 \
    --repeats 2 --warmup 1 --fill-kv
  ```
- TP2 launch pattern (also scripts `tp2_server_entry.py`, `run_server.sh`):
  `source ~/nemochonk/venv/bin/activate; cd ~/.chonkmlx/engine;
   mlx.launch --hostfile /tmp/hostfile_jaccl.json --python
   "$HOME/.chonkmlx/venv/bin/python" --cwd "$HOME/.chonkmlx/engine" ...`
- Sync code from local:
  `rsync -az --delete --exclude .git --exclude __pycache__ ./ "$USER@HOST:$HOME/nemochonk/engine/"`
  then restart server; sync both mac1/mac2. Do not run heavy MLX tests while
  server is serving; never run two heavy MLX processes on one 96 GB Mac.
- Server smoke/health:
  `curl -sS http://<mac1-vpn-ip>:8000/health`; access log fields
  `prefill_ms, decode_ms, decode_tok_s, prompt_tokens, completion_tokens,
  cached_tokens`; `/metrics` Prometheus text.
- Eval jobs on VM: `JOB_NAME=... N_SAMPLES=3 N_CONC=2 MODEL_BASE_URL=... ~/evals/terminal-bench/run_pi_vllm.sh`; viewer
  `http://<eval-vm-host>:8080`.

## 8. Known limitations / next work

1. **Exact suffix prefill** still O(T×L); current bottleneck is indexer
   matmul+keys (memory bandwidth from full dots [T*4,L] BF16) and SDPA+gather
   (~29 ms SDPA, ~7 ms gather per 1024 at300k TP2; trunk ~320 ms). Candidate
   next steps: fused custom sparse attention / FP8 indexer (reference uses
   FP8 E4M3+UE8M0; earlier naive test only ~8% and was reverted), reduce
   dots/keys materialization, larger exact chunk (T=2048 ~3% but higher peak).
   Exact suffix latency spikes still affect large tool outputs; harness-side
   output compaction/truncation is a cheap mitigation.
2. **Onboarding polish**: bare `chonkmlx` after auto-convert doesn't discover
   `~/.chonkmlx/models/*-converted` (only same `-m`/env or fixed
   `models/converted`); optional auto-symlink `~/.local/bin/chonkmlx`; M3 Max
   `check_runtime.py` md5 note; pull latest commits.
3. **Flaky stochastic MTP test** (unseeded EOS first token); optionally seed.
4. **Operations**: optional kill/restart helper, log rotation, launchd TP2
   service; no built-in watchdog by decision. MTP/TP collective optimization
   candidates: TP2 exposed collective ~0.66 ms vs raw JACCL ~0.54 ms; preserve
   overlap (packed MoE allreduce regressed 110.7→106.4 tok/s in Phase4 and was
   reverted). MCDMA research follow-ups in `docs/MCDMA_RESEARCH.md` (host-spin
   prototype, `metal-poll` debug) lower priority.
5. **Eval**: optional 3-trial rerun after major changes; SWE-Atlas needs judge
   API key; N-link TB bonding untestable with one cable; subagent runtime
   unavailable (configured model error).
6. **Parked/decided:** no further weight quantization; no auth/TLS/quotas; no
   built-in server watchdog; no FlashAttention port (MLX SDPA already fused);
   no heterogeneous NVIDIA prefill (checkpoint/routing state compatibility).

## 9. Troubleshooting / MLX quirks

- `mx.fast.metal_kernel` source is inserted inside kernel body: no helper
  functions; template ints via `template=[("H", ...)]`; inputs <8 elements are
  constant, larger device; outputs via `output_shapes`/`output_dtypes`;
  threadgroup shared max **32768 bytes including scalar shared vars** (exceeding
  gives `Threadgroup memory size ... exceeds maximum`).
- Sequential F32 `volatile` staged add/mul matches MLX `mx.sum(axis=1)`
  bitwise for indexer keys; tree/reassociation does not.
- Spin-barrier kernels (`dsa_topk_coop_t1` with cross-group barrier) are only
  safe for single-launch T=1/grouped decode; never launch thousands inside a
  prefill graph (prior GPU deadlock under `Scheduler::wait_for_capacity`).
- Atomic tie outcomes are nondeterministic; select ties deterministically by
  index when outputs must be reproducible/parity-tested.
- MLX `slice_update`/`__setitem__` on large flat pool tensors copies whole
  slices; use in-place kernels (`pool_write_rows`, `pool_copy_page`) and chain
  dependency tokens. Page pool uses dense flat arrays with page tables; random
  page order itself is fine (benchmarked).
- Server uses `ThreadingHTTPServer`; MLX Engine/scheduler live on one dedicated
  `SchedulerClient` worker thread (`Self.lock`/queues serialize tokenizer and
  requests). Do not call MLX from HTTP threads.
- Memory: 96 GB Mac cannot hold two engines/pools; single-node weights +42 GB
  pool (~98 GB MLX active) swaps badly; TP2 each rank ~73 GB active fits.
  Stop server before MLX tests/benchmarks. `kv_used_mb`/pool stats in health;
  `/health` `prefill_progress` diagnoses stalled prefills.
- SSH/terminal quirks: use `nohup ... </dev/null &`; `mlx.launch` rejects
  `--host`; sync `scripts/benchmarks/tests` to both Macs; old Mac hostfile and
  ansible aliases; IPv4 must be on `en3` (`rdma_en3`) for JACCL.
- Client `status=499 client_disconnect` is client-side timeout/reset (use SSE
  streaming + keepalive or raise timeout); benign reset tracebacks now
  suppressed. Eval/server log fields and artifacts are documented in
  `docs/EVALS.md`; preserve before killing trials.
- RDMA/MCDMA research findings and build notes: `docs/RDMA.md`,
  `docs/MCDMA_RESEARCH.md`; Apple Thunderbolt RDMA is SEND/RECV-only.
