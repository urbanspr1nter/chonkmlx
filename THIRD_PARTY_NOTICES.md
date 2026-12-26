# Third-party notices and attribution

ChonkMLX is an independent MLX/Metal inference engine for
NemoChonk-Nano-95B-A7B-Preview. No upstream model weights are included here.
The engine is an original implementation, with specific small portions adapted
from upstream projects as called out below. Reference projects consulted for
architecture/math/behavior are credited too. Full license texts are in
[`LICENSES/`](LICENSES/).

## ChonkMLX itself — Apache-2.0

Copyright 2026 Roger Ngo. ChonkMLX is licensed under the Apache License,
Version 2.0; see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE) (top-level
files). The adapted portions listed below are Apache-2.0-compatible and retain
their upstream attribution.

## Files with specifically adapted code

| Local file | Upstream source | License | Notes |
|---|---|---|---|
| `chonkmlx/config.py` | Mistral 5 vLLM fork: `vllm/models/mistral/common/layer_pattern.py`, `vllm/models/mistral/mistral_large5/nvidia/model.py` | Apache-2.0 | Hybrid layer-pattern parsing and checkpoint weight-name mapping adapted (renamed/canonicalized for this engine). |
| `benchmarks/research/rdma_custom_allreduce.c` | MCDMA `rpc/fabric_check.c` | Apache-2.0 | `clock_ns`, `expected`/`fill`/`wrong`, `report`, `await_word`, `by_value`, `number` helpers adapted; remainder is custom prototype code. |
| `benchmarks/research/mcdma_metal_seam.m` | MCDMA `rpc/fabric_check.c`; design informed by TensorFold | Apache-2.0 | `clock_ns`, `report`, `await_flag` helpers adapted; seam experiment original. No TensorFold source copied. |
| `benchmarks/research/mcdma_metal_window_test.m` | Inspired by MCDMA `rpc/metal_poll.m` | Apache-2.0 | Original standalone diagnostic; no upstream code copied. |
| `scripts/mlx_0.33_fence_fast_synch.patch` | MLX 0.33 | MIT | Patch against MLX source; contains MLX context/code. |

An automated line/token similarity scan of the core engine (`chonkmlx/`,
operators, kernels, MTP, paged KV, scheduler, server) against local checkouts
of MLX, the Mistral 5 vLLM fork, llama.cpp PR #35028, MCDMA and TensorFold
found no other multi-line copied blocks beyond the mappings/helpers listed
above; remaining matches were generic Python/API boilerplate. This is a
practical provenance check, not a legal audit.

## MLX (Apple Inc.) — MIT License

- Project: <https://github.com/ml-explore/mlx>
- License: MIT (`Copyright © 2023 Apple Inc.`); full text in
  [`LICENSES/MIT-MLX.txt`](LICENSES/MIT-MLX.txt) and below.
- Use: primary tensor/runtime library. `scripts/mlx_0.33_fence_fast_synch.patch`
  patches MLX 0.33 (wait-fusion/fast-synch); the patch contains context from
  MLX source and is distributed under MLX's MIT license.

```text
MIT License

Copyright © 2023 Apple Inc.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Mistral 5 NemoChonk vLLM fork (Mistral AI / vLLM contributors) — Apache-2.0

- Project: <https://github.com/mistralai/Mistral5-NemoChonk-Preview>
- License: Apache License 2.0; full text in
  [`LICENSES/Apache-2.0.txt`](LICENSES/Apache-2.0.txt).
- Source-derived portions:
  - `chonkmlx/config.py`: `parse_hybrid_layer_pattern`, `map_layer_subname`,
    `map_hf_name` adapted from `vllm/models/mistral/common/layer_pattern.py`
    and `vllm/models/mistral/mistral_large5/nvidia/model.py`
    (`SPDX-FileCopyrightText: Copyright contributors to the vLLM project`),
    modified to use this engine's canonical names.
- Also used as reference for model architecture, weight layout/names,
  tokenizer/chat behavior, reasoning/thinking format, and tool-call format;
  the engine implementation is otherwise independent MLX/Metal code.

## llama.cpp PR #35028 (`xsn/chonkmlx`) — MIT License

- PR: <https://github.com/ggml-org/llama.cpp/pull/35028>
- License: MIT (`Copyright (c) 2023-2026 The ggml authors`); full text in
  [`LICENSES/MIT-llama.cpp.txt`](LICENSES/MIT-llama.cpp.txt).
- Use: reference for NemoChonk/Mistral 5 Nano architecture details (GDP, DSA,
  wide residual, MoE/MTP). No llama.cpp source was found copied into this
  repository.

## MCDMA and TensorFold (Ash Hart / contributors) — Apache-2.0

- MCDMA: <https://github.com/ashhart/MCDMA> — developed by Ash Hart, Apache-2.0
  ([`LICENSES/Apache-2.0.txt`](LICENSES/Apache-2.0.txt)).
- TensorFold: <https://github.com/ashhart/TensorFold> — Apache License 2.0 from
  release 0.6.0; releases up to 0.5.0 were MIT-licensed (legacy notice copied
  to [`LICENSES/MIT-TensorFold-legacy.txt`](LICENSES/MIT-TensorFold-legacy.txt)
  and [`LICENSES/TensorFold-NOTICE.txt`](LICENSES/TensorFold-NOTICE.txt)).
- Use:
  - `benchmarks/research/rdma_custom_allreduce.c` and
    `benchmarks/research/mcdma_metal_seam.m` include helper routines adapted
    from MCDMA `rpc/fabric_check.c` (see table above), and link against the
    MCDMA userspace ABI (`libmcdma-fabric`).
  - `benchmarks/research/mcdma_metal_window_test.m` is an original diagnostic
    inspired by MCDMA's resident-polling experiments.
  - `docs/RDMA.md` and `docs/MCDMA_RESEARCH.md` summarize and benchmark MCDMA
    and TensorFold; the prototype designs are informed by TensorFold's
    host-relay/Metal SharedEvent seam and collective work, without copying
    TensorFold source. No MCDMA or TensorFold source is vendored here.
  - Retain the upstream copyright/license/NOTICE notices if redistributing a
    combined work with MCDMA/TensorFold source or binaries.

## Runtime Python dependencies

Declared in `pyproject.toml` and installed separately; see each package for
its full license texts:

- `mlx` / `mlx-metal` 0.33.0 — MIT
- `mistral_common` 2.0.0rc1 — Apache-2.0
- `numpy` 2.5.5 — BSD-3-Clause (with bundled permissive licenses)
- `pillow` 13.0.0 — MIT-CMU
- `opencv-python-headless` 5.1.0.95 — Apache-2.0

## Evaluation tooling (not bundled)

Evaluation instructions in `docs/EVALS.md` reference external tools:
- Harbor: <https://github.com/harbor-framework/harbor>
- Terminal-Bench: <https://github.com/harbor-framework/terminal-bench> / <https://www.tbench.ai/>
- Mistral Vibe: <https://github.com/mistralai/mistral-vibe>
- GSM8K dataset: <https://github.com/openai/grade-school-math>

These are separate projects with their own licenses; no code from them is
included in this repository.
