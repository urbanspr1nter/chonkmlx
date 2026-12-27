# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Roger Ngo

"""Pure helpers shared by the HTTP server and unit tests."""
from __future__ import annotations

import numpy as np

# Amortize the TP control-loop exchange across multiple solo MTP rounds.
DEFAULT_MTP_ROUNDS_PER_STEP = 8
# Model-card recommended sampling threshold (also enables stochastic MTP).
DEFAULT_MIN_P = 0.005
# Default maximum HTTP request body size in MB (large multi-image prompts).
DEFAULT_MAX_BODY_MB = 1024


def pack_tp_payload(payload: bytes):
    """Pack arbitrary bytes into uint32 words for TP all_gather transport."""
    plen = len(payload)
    nwords = (plen + 3) // 4
    if nwords == 0:
        return np.zeros((0,), dtype=np.uint32), 0
    buf = payload + b"\x00" * (nwords * 4 - plen)
    return np.frombuffer(buf, dtype=np.uint32).copy(), plen


def unpack_tp_words(gathered, nwords: int, plen: int) -> bytes:
    """Extract rank0's payload bytes from a gathered uint32 buffer.

    Converts directly through NumPy (never Python-int ``tolist()``) so large
    image-bearing control payloads do not create multi-GiB int lists.
    """
    if plen <= 0:
        return b""
    flat = np.asarray(gathered, dtype=np.uint32).reshape(-1)
    return flat[:int(nwords)].tobytes()[:int(plen)]


def clamp_max_tokens(sp, n_prompt: int, max_model_len: int, minimum: int = 1):
    """Clamp request max_tokens to the remaining model context."""
    remaining = max(int(minimum), int(max_model_len) - int(n_prompt))
    if sp.max_tokens is None or sp.max_tokens > remaining:
        sp.max_tokens = remaining
    return sp


def access_log_fields(method, path, status, duration_ms, usage=None,
                      error=None, timings=None, ts=None):
    fields = {
        "ts": round(float(ts if ts is not None else 0.0), 3),
        "event": "http_request",
        "method": method,
        "path": path,
        "status": int(status),
        "duration_ms": round(float(duration_ms), 2),
    }
    if timings:
        pt = float(timings.get("prompt_time", 0.0) or 0.0)
        dt = float(timings.get("decode_time", 0.0) or 0.0)
        fields["prefill_ms"] = round(pt * 1000.0, 2)
        fields["decode_ms"] = round(dt * 1000.0, 2)
        ct = int((usage or {}).get("completion_tokens", 0) or 0)
        if dt > 0.0 and ct > 0:
            fields["decode_tok_s"] = round(ct / dt, 1)
    if usage:
        if "prompt_tokens" in usage:
            fields["prompt_tokens"] = int(usage.get("prompt_tokens", 0) or 0)
        if "completion_tokens" in usage:
            fields["completion_tokens"] = int(usage.get("completion_tokens", 0) or 0)
        details = usage.get("prompt_tokens_details") or {}
        if details.get("cached_tokens"):
            fields["cached_tokens"] = int(details["cached_tokens"])
    if error:
        fields["error"] = str(error)
    return fields
