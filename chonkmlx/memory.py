# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Roger Ngo

"""Memory accounting and automatic KV / prefix-cache budget planning.

The server's admission budgets are per rank.  Auto sizing is computed once at
startup after Engine warmup from total physical RAM, measured MLX active/cache
footprint, lazy vision-weight reserve, and a safety headroom.  On TP2 the
budgets are computed by rank 0 and broadcast so both ranks make identical
admission and prefix-cache eviction decisions (lockstep requirement).
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

MB = 1024 * 1024
GB = 1024 * MB

# Reserve metadata bytes as a fraction of the KV+prefix pool budget.  Prefix
# snapshots retain GDP/conv state arrays and token arrays outside the paged
# pool; this fraction caps that overhead and is included in memory planning.
DEFAULT_PREFIX_METADATA_FRAC = 0.15
# Default cap for MLX's recycled Metal buffer cache.  Without an explicit cap
# the allocator default lets cached buffers grow until active+cache reaches the
# working-set GC limit (~74 GiB here), leaving too little headroom for Python,
# images, TP control payloads, and the OS.
DEFAULT_MLX_CACHE_LIMIT_MB = 2048
# MLX's MetalAllocator sets gc_limit = 0.95 * recommendedMaxWorkingSetSize.
MLX_GC_LIMIT_FRAC = 0.95
# Keep planned active allocations below this fraction of the allocator GC
# limit so temporary buffers do not trip constant buffer-cache flushing.
MLX_WORKING_SET_SAFE_FRAC = 0.85


def normalize_mlx_cache_limit_mb(limit_mb=None) -> int:
    """Resolve an MLX buffer-cache limit in MB (None -> default, clamp >=0)."""
    if limit_mb is None:
        return int(DEFAULT_MLX_CACHE_LIMIT_MB)
    return max(0, int(limit_mb))


def apply_mlx_cache_limit(mx_module, limit_mb=None) -> bool:
    """Apply the MLX recycled-buffer cache cap and clear existing cache.

    Accepts the mx module (or a small fake in tests). Prefers the modern
    top-level ``mx.set_cache_limit``/``mx.clear_cache`` API and falls back to
    ``mx.metal.*`` for older MLX builds. Returns True on success.
    """
    limit = normalize_mlx_cache_limit_mb(limit_mb)
    try:
        set_limit = getattr(mx_module, "set_cache_limit", None)
        if set_limit is None:
            set_limit = mx_module.metal.set_cache_limit
        clear_cache = getattr(mx_module, "clear_cache", None)
        if clear_cache is None:
            clear_cache = mx_module.metal.clear_cache
        set_limit(int(limit) * MB)
        clear_cache()
        return True
    except Exception:
        return False


def total_ram_bytes() -> int:
    try:
        if sys.platform == "darwin":
            out = subprocess.check_output(
                ["sysctl", "-n", "hw.memsize"], text=True, timeout=3).strip()
            if out:
                return int(out)
    except Exception:
        pass
    try:
        return int(os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))
    except Exception:
        return 0


def mlx_memory_report() -> dict:
    """Live MLX allocator counters (bytes). Call only on the scheduler thread."""
    try:
        import mlx.core as mx
        return {
            "active_bytes": int(mx.get_active_memory()),
            "peak_bytes": int(mx.get_peak_memory()),
            "cache_bytes": int(mx.get_cache_memory()),
        }
    except Exception:
        return {"active_bytes": 0, "peak_bytes": 0, "cache_bytes": 0}


def mlx_working_set_bytes() -> int:
    """Return the Metal device's recommended working-set size, or 0 if unknown."""
    try:
        import mlx.core as mx
        fn = getattr(mx, "device_info", None)
        info = fn() if fn is not None else mx.metal.device_info()
        if hasattr(info, "get"):
            return max(0, int(info.get("max_recommended_working_set_size", 0) or 0))
    except Exception:
        pass
    return 0


def vision_reserve_bytes(weights_dir) -> int:
    p = Path(weights_dir) / "vision.safetensors"
    try:
        return int(p.stat().st_size) if p.exists() else 0
    except OSError:
        return 0


def estimate_session_bytes(engine, max_seq_len: int, include_mtp: bool = True) -> int:
    """Estimated KV + recurrent-state bytes for one session of max_seq_len.

    Target DSA KV/indexer caches are replicated on TP ranks, so the per-token
    cost is the same as single-node.  GDP recurrent/conv state uses the local
    head count (halved on TP2), so its fixed cost is smaller under TP.
    """
    cfg = engine.cfg
    model = engine.model
    h_loc = int(getattr(model, "gdp_heads_local", cfg.gdp_heads))
    n_gdp = len(model.gdp_layer_indices)
    state_b = h_loc * int(cfg.gdp_v_head_dim) * int(cfg.gdp_qk_head_dim) * 4
    conv_b = (int(cfg.gdp_conv_kernel) - 1) * h_loc * (
        int(cfg.gdp_qk_head_dim) * (1 + int(cfg.gdp_num_householder))
        + int(cfg.gdp_v_head_dim) * int(cfg.gdp_num_householder)) * 2
    fixed = n_gdp * (state_b + conv_b)
    n_dsa = len(model.dsa_layer_indices)
    target_bpt = n_dsa * (2 * int(cfg.head_dim) * 2)
    if int(max_seq_len) > int(cfg.index_topk):
        target_bpt += n_dsa * int(cfg.index_head_dim) * 2
    mtp_bpt = 0
    if include_mtp and getattr(engine, "mtp", None) is not None:
        kv_dim = int(cfg.n_kv_heads) * int(cfg.head_dim)
        mtp_bpt = 2 * kv_dim * 2
        if int(max_seq_len) > int(cfg.index_topk):
            mtp_bpt += int(cfg.index_head_dim) * 2
    return int(fixed + int(max_seq_len) * (target_bpt + mtp_bpt))


def compute_budget_plan(total_ram_bytes: int, base_model_bytes: int,
                        vision_bytes: int, headroom_bytes: int,
                        one_session_bytes: int, requested_kv_mb,
                        requested_prefix_mb, headroom_frac: float = 0.20,
                        working_set_bytes=None, metadata_frac: float = 0.0,
                        working_set_safe_frac: float = MLX_WORKING_SET_SAFE_FRAC) -> dict:
    """Pure budget planning (unit-testable without MLX).

    requested_*_mb: None = auto, 0 = disabled, positive int = explicit MB.

    When working_set_bytes is supplied, available memory is additionally capped
    so base model + vision + pool + prefix metadata stays below
    working_set_safe_frac * gc_limit, where MLX's gc_limit is
    0.95 * recommendedMaxWorkingSetSize.  If metadata_frac > 0, that fraction
    of the KV+prefix pool budget is reserved as a separate metadata cap.
    """
    total_mb = total_ram_bytes // MB
    base_mb = base_model_bytes // MB
    vision_mb = vision_bytes // MB
    headroom_mb = headroom_bytes // MB
    raw_available_bytes = max(0, int(total_ram_bytes) - int(base_model_bytes)
                              - int(vision_bytes) - int(headroom_bytes))
    working_set_mb = 0
    gc_limit_mb = 0
    safe_active_mb = 0
    available_bytes = raw_available_bytes
    if working_set_bytes is not None and int(working_set_bytes) > 0:
        gc_limit_bytes = int(MLX_GC_LIMIT_FRAC * int(working_set_bytes))
        safe_active_bytes = int(float(working_set_safe_frac) * gc_limit_bytes)
        working_set_mb = int(working_set_bytes) // MB
        gc_limit_mb = gc_limit_bytes // MB
        safe_active_mb = safe_active_bytes // MB
        ws_available = max(0, safe_active_bytes - int(base_model_bytes)
                           - int(vision_bytes))
        available_bytes = min(available_bytes, ws_available)
    available_mb = available_bytes // MB
    one_session_mb = (int(one_session_bytes) + MB - 1) // MB
    auto_kv = requested_kv_mb is None
    auto_prefix = requested_prefix_mb is None
    meta_frac = (max(0.0, float(metadata_frac))
                 if requested_prefix_mb != 0 else 0.0)
    if meta_frac > 0.0:
        pool_avail_mb = int(available_mb / (1.0 + meta_frac))
    else:
        pool_avail_mb = available_mb

    warnings = []
    if auto_kv and auto_prefix:
        kv_mb = int(pool_avail_mb * 0.75)
        prefix_mb = max(0, pool_avail_mb - kv_mb)
        if kv_mb < one_session_mb:
            if pool_avail_mb >= one_session_mb:
                kv_mb = one_session_mb
                prefix_mb = max(0, pool_avail_mb - kv_mb)
                warnings.append(
                    "KV auto share raised to fit one max-context session")
            else:
                kv_mb = pool_avail_mb
                prefix_mb = 0
                warnings.append(
                    "available memory is below one max-context session estimate")
    elif auto_kv and not auto_prefix:
        prefix_mb = int(requested_prefix_mb)
        kv_mb = max(0, pool_avail_mb - prefix_mb)
        if kv_mb < one_session_mb:
            warnings.append(
                "auto KV budget is below one max-context session estimate")
    elif (not auto_kv) and auto_prefix:
        kv_mb = int(requested_kv_mb)
        prefix_mb = max(0, pool_avail_mb - kv_mb)
    else:
        kv_mb = int(requested_kv_mb)
        prefix_mb = int(requested_prefix_mb)

    cap_active = working_set_bytes is not None and int(working_set_bytes) > 0
    if cap_active and not (auto_kv and auto_prefix) and (
            int(kv_mb) + int(prefix_mb) > pool_avail_mb):
        req_total = int(kv_mb) + int(prefix_mb)
        if req_total > 0:
            kv_new = (int(kv_mb) * pool_avail_mb) // req_total
            prefix_new = pool_avail_mb - kv_new
        else:
            kv_new, prefix_new = pool_avail_mb, 0
        if kv_new < one_session_mb and pool_avail_mb >= one_session_mb:
            kv_new = one_session_mb
            prefix_new = pool_avail_mb - kv_new
            warnings.append(
                "KV budget floored to fit one max-context session under working-set cap")
        elif kv_new < one_session_mb:
            kv_new, prefix_new = pool_avail_mb, 0
            warnings.append(
                "working-set cap is below one max-context session estimate")
        warnings.append(
            f"KV+prefix budget capped to working-set safe limit "
            f"(pool {pool_avail_mb} MB before metadata reserve)")
        kv_mb, prefix_mb = kv_new, prefix_new

    kv_mb = max(0, int(kv_mb))
    prefix_mb = max(0, int(prefix_mb))
    metadata_mb = (int((kv_mb + prefix_mb) * meta_frac)
                   if (meta_frac > 0.0 and prefix_mb > 0) else 0)
    planned_mb = kv_mb + prefix_mb + metadata_mb
    over_mb = max(0, planned_mb - available_mb)
    if over_mb > 0:
        warnings.append(
            f"planned KV+prefix budgets exceed estimated available memory by {over_mb} MB")
    return {
        "source": "plan",
        "total_ram_mb": total_mb,
        "base_model_mb": base_mb,
        "vision_reserve_mb": vision_mb,
        "headroom_mb": headroom_mb,
        "headroom_frac": headroom_frac,
        "available_mb": available_mb,
        "raw_available_mb": raw_available_bytes // MB,
        "working_set_mb": working_set_mb,
        "gc_limit_mb": gc_limit_mb,
        "safe_active_mb": safe_active_mb,
        "one_session_mb": one_session_mb,
        "max_kv_mb": kv_mb,
        "prefix_cache_mb": prefix_mb,
        "prefix_metadata_mb": metadata_mb,
        "metadata_frac": meta_frac,
        "pool_budget_mb": kv_mb + prefix_mb,
        "kv_source": "auto" if auto_kv else "explicit",
        "prefix_source": "auto" if auto_prefix else "explicit",
        "planned_budget_mb": planned_mb,
        "over_budget_mb": over_mb,
        "warnings": warnings,
    }

def resolve_budgets(engine, max_model_len: int, requested_prefix_mb=None,
                    requested_kv_mb=None, headroom_mb=None,
                    headroom_frac: float = 0.20) -> dict:
    """Measure model/MLX memory and resolve auto/explicit budgets.

    On TP>1 rank 0's resolved budgets are broadcast so every rank uses identical
    KV admission and prefix-cache eviction limits.
    """
    total = total_ram_bytes()
    mem = mlx_memory_report()
    active = mem["active_bytes"]
    peak = mem["peak_bytes"]
    cache = mem["cache_bytes"]
    base = max(active + cache, peak)
    vision = vision_reserve_bytes(engine.weights_dir)
    if headroom_mb is None:
        headroom = max(8 * GB, int(total * headroom_frac))
    else:
        headroom = max(0, int(headroom_mb)) * MB
    one_session = estimate_session_bytes(
        engine, int(max_model_len),
        include_mtp=getattr(engine, "mtp", None) is not None)
    working_set = mlx_working_set_bytes()
    plan = compute_budget_plan(
        total, base, vision, headroom, one_session,
        requested_kv_mb, requested_prefix_mb, headroom_frac=headroom_frac,
        working_set_bytes=working_set if working_set > 0 else None,
        metadata_frac=DEFAULT_PREFIX_METADATA_FRAC)
    plan.update({
        "active_mb": active // MB,
        "peak_mb": peak // MB,
        "cache_mb": cache // MB,
        "auto": {"kv": requested_kv_mb is None,
                 "prefix": requested_prefix_mb is None},
        "tp_size": int(getattr(engine, "tp_size", 1)),
        "tp_rank": int(getattr(engine, "tp_rank", 0)),
    })

    if plan["tp_size"] > 1:
        import mlx.core as mx
        rank = plan["tp_rank"]
        vals = ([plan["max_kv_mb"], plan["prefix_cache_mb"],
                 plan["prefix_metadata_mb"]]
                if rank == 0 else [0, 0, 0])
        arr = mx.array(vals, dtype=mx.int32)
        gathered = mx.distributed.all_gather(arr, group=engine.tp_group)
        mx.eval(gathered)
        flat = gathered.tolist()
        # First tp-size entries belong to rank 0 (rank-major order).
        kv = int(flat[0])
        prefix = int(flat[1])
        meta = int(flat[2])
        plan["max_kv_mb"] = kv
        plan["prefix_cache_mb"] = prefix
        plan["prefix_metadata_mb"] = meta
        plan["tp_broadcast"] = True
        # Recompute over-budget/warnings against local availability using the
        # broadcast values so both ranks report consistent budgets.
        plan["pool_budget_mb"] = kv + prefix
        planned = kv + prefix + meta
        plan["planned_budget_mb"] = planned
        plan["over_budget_mb"] = max(0, planned - plan["available_mb"])
    else:
        plan["tp_broadcast"] = False
    return plan


def format_budget_line(plan: dict) -> str:
    return (
        f"[memory] ram={plan['total_ram_mb']/1024:.1f}GB "
        f"active={plan['active_mb']/1024:.1f}GB peak={plan['peak_mb']/1024:.1f}GB "
        f"cache={plan['cache_mb']/1024:.1f}GB vision_reserve={plan['vision_reserve_mb']/1024:.1f}GB "
        f"headroom={plan['headroom_mb']/1024:.1f}GB available={plan['available_mb']/1024:.1f}GB "
        f"one_session={plan['one_session_mb']/1024:.1f}GB -> "
        f"max_kv_mb={plan['max_kv_mb']} ({plan['kv_source']}) "
        f"prefix_cache_mb={plan['prefix_cache_mb']} ({plan['prefix_source']}) "
        f"prefix_metadata_mb={plan.get('prefix_metadata_mb', 0)}"
        + (f" gc_limit={plan['gc_limit_mb']/1024:.1f}GB"
           f" safe_active={plan['safe_active_mb']/1024:.1f}GB"
           if plan.get("gc_limit_mb") else "")
        + (f" cache_limit_mb={plan['mlx_cache_limit_mb']}"
           if plan.get("mlx_cache_limit_mb") is not None else "")
        + (f" warnings={plan['warnings']}" if plan["warnings"] else "")
    )
