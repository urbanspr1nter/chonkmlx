# ChonkMLX

<p align="center">
  <img src="assets/chonkmlx-logo.svg" alt="ChonkMLX — Le Chonk on an MLX chip" width="760">
</p>

**True tensor-parallel (TP2) inference for NemoChonk on Apple Silicon over
Thunderbolt RDMA** — sharding every GDP/DSA/MoE layer across two Macs with
custom fused Metal kernels, MTP speculative decoding, multimodal vision, and
continuous batching.

ChonkMLX is a custom inference engine for **Mistral 5 Nano /
NemoChonk-Nano-95B-A7B-Preview** built on Apple MLX + Metal.

Logo/mascot SVG variants live in [`assets/`](assets/): horizontal
[`chonkmlx-logo.svg`](assets/chonkmlx-logo.svg), square
[`chonkmlx-mark.svg`](assets/chonkmlx-mark.svg), and transparent
[`chonkmlx-mascot.svg`](assets/chonkmlx-mascot.svg).

## Documentation

| Document | Contents |
|---|---|
| [`docs/EVALS.md`](docs/EVALS.md) | Current evaluation results (full GSM8K avg@4, pelican, long-context, Terminal-Bench) |
| [`docs/PERFORMANCE.md`](docs/PERFORMANCE.md) | Throughput tables, TP2 collective analysis, kernel/patch optimization history |
| [`docs/BATCHED_DECODE.md`](docs/BATCHED_DECODE.md) | Batched decode architecture, API, benchmarks, limitations |
| [`docs/CONTINUOUS_BATCHING.md`](docs/CONTINUOUS_BATCHING.md) | Continuous batching scheduler and HTTP server integration |
| [`docs/RDMA.md`](docs/RDMA.md) | Thunderbolt RDMA testbed notes, TP2 design, MCDMA/TensorFold prior art |
| [`docs/MCDMA_RESEARCH.md`](docs/MCDMA_RESEARCH.md) | MCDMA/TensorFold source study and hardware measurements |
| [`AGENTS.md`](AGENTS.md) | Contributor/agent guide: architecture internals, shell, testing, cleanup roadmap |
| [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) | Upstream projects, licenses, and attribution |
| [`LICENSE`](LICENSE) / [`NOTICE`](NOTICE) | ChonkMLX license (Apache-2.0) and copyright notice |

## Features

- **Full NemoChonk-A7B architecture** — 32 GDP linear-attention layers, 8 DSA
  sparse-attention layers (top-k 2048 indexer), 28 shortcut-MoE layers (512
  routed experts, top-10, latent 768, shared expert), 4 dense clamped-ReLU² FFN
  layers, 3-stream wide residual, and Pixtral vision input.
- **Checkpoint-faithful quantization** — no additional weight quantization for
  speed. Trunk linears are MXFP8 (verified against checkpoint scales); routed
  experts use the checkpoint's packed MXFP4 weights/scales; router gate/down/up
  stay BF16. GDP projections and LM head are converted to MXFP8 at load
  (`quantize_gdp="mxfp8"`, `quantize_head="mxfp8"` defaults; pass `False` for
  BF16).
- **Fast Metal execution** — fused GDP recurrence/conv/gates, fused clamped-ReLU²
  activations, parallel wide-residual write/read kernels, T=1 fused MXFP4 MoE
  kernels, GPU routing/top-k and sparse indexer kernels; greedy sampling on BF16
  logits with one graph eval per token.
- **Long context** — 1,048,576-token maximum context; grouped sparse DSA prefill
  is enabled for long unprefilled spans (≥32,768 tokens; prefix-cache suffix
  prefills stay exact; grouped mode uses an exact tail + exact decode;
  `--approx-prefill off` forces exact per-query prefill).
- **MTP speculative decoding** — optional sequential draft/verify depth 3
  (`--use-mtp` / `CHONKMLX_MTP=1`) with greedy and stochastic rejection sampling;
  opportunistic stepwise operation under concurrency.
- **Batched & continuous serving** — `Engine.generate_batch` for fixed batches;
  continuous-batching scheduler with chunked prefills, incremental vision
  encoding, prefix cache (including image content hashes), cancellation/timeouts,
  auto KV/prefix budgets, Prometheus metrics, and OpenAI-compatible HTTP API.
- **Tensor parallelism** — 2-node TP2 over Thunderbolt 5 RDMA (MLX JACCL),
  including TP2 HTTP server mode via `chonkmlx tp2`.
- **Generation options** — temperature, top-p, top-k, min-p, repetition/frequency/
  presence penalties, seed, stop strings/ids, logprobs/top-logprobs, `n`
  (non-streaming), tools/tool calls, JSON-schema output, reasoning effort
  (`low`/`high`/`max`), streaming, and multimodal images.

## Quick start (Apple Silicon Mac)

Requirements: macOS with Metal, Python 3.12 via `uv`, and the HF consolidated
NemoChonk checkpoint (`consolidated-*.safetensors`, `params.json`,
`tekken.json`).

```bash
# Put the launcher on PATH (or run ./scripts/chonkmlx directly)
ln -sf "$PWD/scripts/chonkmlx" ~/.local/bin/chonkmlx

# One-command launcher: first run creates ~/.chonkmlx/venv and installs the engine.
# Point -m at a converted dir OR a raw HF checkpoint dir (auto-converted once to
# ~/.chonkmlx/models/<model-name>-converted; override with CHONKMLX_MODELS_DIR).
chonkmlx serve -m /path/to/NemoChonk-Nano-95B-A7B-Preview \
  --host 0.0.0.0 --port 8000

# Generate / chat
chonkmlx generate -m ~/.chonkmlx/models/NemoChonk-Nano-95B-A7B-Preview-converted \
  --chat --prompt "Write a short paragraph about the ocean." \
  --max-tokens 128 --temperature 0 --reasoning-effort low

# Explicit conversion (optional; raw HF paths auto-convert above)
chonkmlx convert --hf-dir /path/to/NemoChonk-Nano-95B-A7B-Preview \
  --out-dir ~/.chonkmlx/models/NemoChonk-Nano-95B-A7B-Preview-converted
```

Defaults: the model's full 1,048,576-token context is available
(`CHONKMLX_MAX_MODEL_LEN` / `--max-model-len` can lower it), `min_p=0.005` for
stochastic sampling (`CHONKMLX_DEFAULT_MIN_P`), and reasoning effort falls back
to the model template default (`high`) unless a request or
`--default-reasoning-effort`/`CHONKMLX_DEFAULT_REASONING_EFFORT` overrides it.

If `-m` is omitted on an interactive terminal, `chonkmlx` prompts for a model
path. Advanced users can reuse an existing environment with
`CHONKMLX_VENV=/path/to/venv` or use the manual
`scripts/bootstrap_mac.sh /path/to/model` flow.

### Generation and chat

```bash
MODEL=~/.chonkmlx/models/NemoChonk-Nano-95B-A7B-Preview-converted

# Raw completion (no chat template)
chonkmlx generate -m "$MODEL" --prompt "The capital of France is" --max-tokens 32 --temperature 0

# Chat with reasoning effort and sampling
chonkmlx generate -m "$MODEL" --chat --prompt "Explain quicksort briefly." \
  --reasoning-effort high --temperature 1.0 --top-p 1.0 --min-p 0.005 \
  --max-tokens 1024 --show-thinking

# Streaming output
chonkmlx generate -m "$MODEL" --chat --prompt "Count to five." --stream
```

CLI commands: `generate`, `chat`, `serve`, `bench`, `convert`, `info`.

### OpenAI-compatible server

```bash
curl http://localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "NemoChonk-Nano-95B-A7B-Preview",
  "messages": [{"role":"user","content":"What is 2+2?"}],
  "max_tokens": 128, "temperature": 0.0, "reasoning_effort": "low"
}'
```

Supported endpoints: `/v1/chat/completions`, `/v1/completions`, `/v1/models`,
`/health` (`/healthz`, `/readyz`), and `/metrics` (Prometheus). Features:

- Streaming SSE, including `stream_options.include_usage` final usage chunk
- OpenAI `tools` + incremental `tool_calls` streaming, `response_format`
  (`json_schema`/`json_object`), `reasoning_effort`, `stop`, `logprobs`, `n`
  (non-streaming)
- Image content parts (`data:image/...;base64,...`, HTTP URLs, file paths)
- **Unified paged KV/indexer pool**: active sequences and cached prefixes share
  physical pages with refcounted page tables and copy-on-write partial pages;
  prefix snapshots keep page references instead of copying KV. See
  [`docs/PAGED_KV.md`](docs/PAGED_KV.md). Usage reports
  `prompt_tokens_details.cached_tokens`; `/health` and `/metrics` report pool and
  prefix-cache stats
- **Incremental concurrency**: bounded scheduler steps
  (`--prefill-step-tokens`, `--cold-prefill-step-tokens`, `--vision-step-layers`)
  keep decode/interleaved vision moving while prompts prefill
- **Cooperative MTP**: `--use-mtp` runs stepwise draft/verify rounds solo and
  hands off to regular continuous batching when another request arrives,
  resuming when the batch drains to one
- **Memory budgets**: `--max-kv-mb` / `--prefix-cache-mb` default to `auto`
  (bounded by RAM minus weights/vision/headroom and 85% of MLX's working-set
  GC limit, ~75/25 split with a one-session floor); their sum is the unified
  paged-pool byte capacity and a separate `prefix_metadata_mb` (15% of the pool
  budget) caps prefix snapshot GDP/conv state and token metadata. Explicit MB
  values or `0` override, capped to the working-set safe limit with a warning.
  MLX's recycled Metal buffer cache is separately capped
  (`--mlx-cache-limit-mb` / `CHONKMLX_MLX_CACHE_LIMIT_MB`, default 2048 MB;
  `0` disables caching) so long multimodal sessions cannot accumulate tens of
  GiB of cached buffers above the active working set
- Request validation (`400`), oversized bodies (`413`, `--max-body-mb`, default 1024 MB), queue
  limits (`429`, `--max-queue`), timeouts (`--request-timeout`)
- **Debug mode** (`--debug` / `CHONKMLX_DEBUG=1`): lightweight timing ring
  (scheduler steps, vision, prefill, MTP rounds, memory samples) exposed via
  `/health`, `/metrics`, and `/debug/recent`; persistent debug log under
  `~/.chonkmlx/logs/` (path printed at startup and in `/health.debug.log_path`);
  opt-in non-destructive stall snapshots (`/debug/snapshot` and automatic after
  `--debug-stall-s`, default 30s). Dense self-contained diagnostics UI at
  `/ui` (alias `/dashboard`) with memory/pool gauges, prefill/vision/MTP/phase
  timings, recent events with filters, aggregate 1s decode-window rate/tokens, copy/download `/diagnostics.json`, and
  one-click snapshot; the timing ring/recent UI works even without `--debug`.
- Defaults for omitted fields: `--default-reasoning-effort`,
  `--default-max-tokens` (`0`/unset = no completion cap, remaining context),
  `--default-min-p`; JSON access logs via `--log-json`

### Debugging and diagnostics

Start the server with debug telemetry enabled:

```bash
chonkmlx serve -m /path/to/NemoChonk-Nano-95B-A7B-Preview \
  --debug --debug-stall-s 30 \
  --host 0.0.0.0 --port 8000
# equivalent via environment: CHONKMLX_DEBUG=1 CHONKMLX_DEBUG_STALL_S=30 ...
```

With `--debug`, startup prints the rank debug log path
(`~/.chonkmlx/logs/chonkmlx-r<rank>-<timestamp>.log`), and the server exposes
the live diagnostics UI at `http://<host>:8000/ui` (alias `/dashboard`).
The page shows memory/GC/pool/prefix gauges, active prefill/vision/MTP
progress, phase and step timing percentiles, recent timing events with filters,
and buttons to copy/download `/diagnostics.json` or take a `/debug/snapshot`.
The timing ring, `/diagnostics.json`, and the recent-events view also work
without `--debug`; persistent DEBUG file logging, automatic stall capture, and
`/debug/snapshot` are enabled by `--debug`
(`--debug-log-dir`, `--debug-stall-s`; stall capture is non-destructive and
does not restart the server).

Server/service configuration is documented in
[`scripts/server.env.example`](scripts/server.env.example); `scripts/run_server.sh`
launches single-node or TP2, `scripts/install_launchd.sh` manages a per-user
LaunchAgent, and `scripts/check_server.py` runs a health/metrics/stream smoke test.

### Multimodal

Images are preprocessed/tokenized with `mistral-common` (Tekken v15 + Pixtral
encoder). Pass OpenAI-style image content parts or use `generate --chat --image
path.png`; image tokens (`[IMG]`) are replaced with merged vision embeddings.
2D RoPE and 2×2 patch-merger ordering are verified with a spatial quadrant-color
prompt.

## Weights and conversion

```bash
chonkmlx convert --hf-dir <HF dir> --out-dir <converted dir>
```

Reads the four `consolidated-*.safetensors` shards with mmap and writes:

- `embed.safetensors` — embeddings, LM head, final norm, wide-residual readout
- `layer_00.safetensors` … `layer_39.safetensors` — one logical block each
- `vision.safetensors` — Pixtral encoder + patch merger + adapter
- `manifest.json`, `params.json`, `tekken.json`

Conversion takes ~30–65 s on an M5 Ultra SSD and produces ~56 GB. The converted
directory is self-contained and portable between Macs. Quantization details are
checkpoint-faithful as described in Features; KV/indexer caches are BF16
(1M context ≈ 10.7 GB for all 8 DSA layers + indexer keys) stored in the unified
paged pool, GDP recurrent state is FP32.

## Distributed TP over Thunderbolt RDMA

MLX JACCL needs an IPv4 address on the physical Thunderbolt interface backing the
RDMA device (`en3` / `rdma_en3`), not just the software bridge `bridge0`. On both
Macs (edit addresses/interfaces as needed):

```bash
# mac1
sudo ifconfig bridge0 down
sudo ifconfig en3 inet 10.0.0.1 netmask 255.255.255.0
# mac2
sudo ifconfig bridge0 down
sudo ifconfig en3 inet 10.0.0.2 netmask 255.255.255.0
```

SSH keys from mac1 to `10.0.0.2` and `127.0.0.1` are required. Both ranks need
converted weights at the same path. From mac1:

```bash
# Optional overrides: MAC1_IP=10.0.0.1 MAC2_IP=10.0.0.2 MAC2_SSH=10.0.0.2 RDMA_DEV=rdma_en3
scripts/make_jaccl_hostfile.sh /tmp/hostfile_jaccl.json

# Both Macs need the same converted weights path and venv path.
chonkmlx tp2 --hostfile /tmp/hostfile_jaccl.json \
  serve -m /path/to/converted --use-mtp \
  --host 0.0.0.0 --port 8000
```

- `chonkmlx tp2` wraps `mlx.launch` for two-Mac tensor parallel serving or
  commands: rank 0 serves HTTP and ranks stay lockstep via MLX distributed
  control collectives (same venv path and converted weights on both Macs).
- `chonkmlx tp2` forwards exported `CHONKMLX_*` variables and sets up
  `mlx.launch`/JACCL from the hostfile (`MLX_METAL_FAST_SYNCH=1`).
- The recommended patched MLX 0.33 fast-synch build is reproducible from
  [`scripts/mlx_0.33_fence_fast_synch.patch`](scripts/mlx_0.33_fence_fast_synch.patch);
  `pyproject.toml` pins the tested dependency versions (`mlx==0.33.0`,
  `numpy==2.5.5`, `pillow==13.0.0`, `opencv-python-headless==5.1.0.95`,
  `mistral_common==2.0.0rc1`). The tested patched libmlx checksum is
  `47a1c8615a61b2c301d60c2ab255596a`; run `python scripts/check_runtime.py`
  on a new Mac to verify versions/patch. A locally rebuilt patched dylib may
  have a different checksum; verify correctness/benchmarks then.
  Stock MLX also runs the engine (slower TP2).
- Cleanup: wrapper environments/auto-converted weights live under `~/.chonkmlx`
  (`rm -rf ~/.chonkmlx` to remove); manually managed weights may also be under
  `~/.chonkmlx`. Restore networking if desired:
  `sudo ifconfig en3 inet 0.0.0.0; sudo ifconfig bridge0 up`.

## Benchmarks (M5 Ultra)

Headline results only. Full protocols, accuracy tables, failure analysis, and
reproduction commands are in [`docs/EVALS.md`](docs/EVALS.md); detailed
throughput measurements and engineering history are in
[`docs/PERFORMANCE.md`](docs/PERFORMANCE.md).

| Benchmark | Single-node | TP2 (JACCL RDMA) |
|---|---:|---:|
| GSM8K full test set, avg@4, high reasoning, MTP depth 3 | **97.37%** | **97.21%** |
| Clean-context pelican SVG decode (max reasoning, MTP) | **155.37 tok/s** | **195.33 tok/s** |
| Full 1,319-question GSM8K wall time | 3h01m | 2h22m |

- **Long context:** needle sweep **20/20** across 16k/64k/256k/900k contexts and
  depths up to 0.999; a 900,000-token prompt prefilled in **312.21 s
  (~2,882 tok/s)** on one 96 GB M5 Ultra; 1,048,576-token max context.
- See [`docs/EVALS.md`](docs/EVALS.md) for details.

## Notes and limitations

- **Quantization:** no extra weight quantization beyond the checkpoint-faithful
  scheme described above; do not switch defaults to MXFP4 for speed.
- **MTP:** opportunistic solo-request speculation only; concurrent batches use
  regular batched decode and resume MTP when the batch drains to one. Logprobs,
  penalties, or non-min-p sampling fall back to regular decode; batched MTP
  verification is not implemented. Vision requests use MTP when solo.
- **Reasoning history:** historical assistant `reasoning_content` is preserved
  in prompt history by default (matching the model's chat template). Pass
  `--strip-reasoning` or `CHONKMLX_STRIP_REASONING=1` to drop it instead; current
  responses still stream reasoning content normally.
- **Seeded stochastic determinism:** explicit-seed requests use a canonical
  non-MTP padded path (no prefix-cache lookup, fixed-width decode) so identical
  requests reproduce identical tokens within the same deployment config; they
  are slower solo. Unseeded stochastic MTP handoff remains schedule-dependent by
  design.
- **Long context:** prefill uses grouped sparse approximation by default at
  ≥32,768 tokens; exact per-query prefill is quadratic and can be forced with
  `--approx-prefill off`. All final-32-token prompt work and decode steps are
  exact.
- **Concurrency:** cancellation is cooperative at scheduler boundaries
  (one prefill chunk/vision layer/MTP round); defaults bound atomic work to
  hundreds of ms. No batched MTP verification.
- **Memory:** BF16 KV/indexer pages in a unified shared pool; 1M context fits
  alongside model weights on 96 GB Apple Silicon.
- **Attribution:** see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) and
  [`LICENSES/`](LICENSES/) for upstream credits and full license texts.

## Development provenance

ChonkMLX was developed with **AI coding assistance**. The engine design,
implementation, Metal kernels, tests, benchmarks, documentation, and logo were
produced through an AI-assisted workflow using the open-weights model
**DeepSeek-V4.1-Flash-1214** as the coding assistant, with human direction,
hardware access, review, and validation on Apple Silicon Macs.

## License

ChonkMLX is licensed under the **Apache License, Version 2.0**
(`Copyright 2026 Roger Ngo`). See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).
Third-party components, adapted portions, and their full license texts are
listed in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) and
[`LICENSES/`](LICENSES/).
