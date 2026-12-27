# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Roger Ngo

"""Small thread-safe counters + Prometheus text rendering for the server."""
from __future__ import annotations

import threading


def _esc(value) -> str:
    return str(value).replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


class ServerMetrics:
    def __init__(self):
        self._lock = threading.Lock()
        self._counters: dict[tuple[str, tuple[tuple[str, str], ...]], float] = {}

    def inc(self, name: str, value=1, labels: dict | None = None):
        key = (name, tuple(sorted((str(k), str(v)) for k, v in (labels or {}).items())))
        with self._lock:
            self._counters[key] = self._counters.get(key, 0) + value

    def snapshot(self) -> dict:
        with self._lock:
            return {"\0".join([name] + [f"{k}={v}" for k, v in labels]): val
                    for (name, labels), val in self._counters.items()}

    @staticmethod
    def _metric(lines: list[str], name: str, value, labels: dict | None = None):
        if labels:
            lab = ",".join(f'{k}="{_esc(v)}"' for k, v in sorted(labels.items()))
            lines.append(f"{name}{{{lab}}} {value}")
        else:
            lines.append(f"{name} {value}")

    def render(self, client) -> str:
        lines: list[str] = [
            "# HELP chonkmlx_up Whether the server is up.",
            "# TYPE chonkmlx_up gauge",
            "chonkmlx_up 1",
        ]
        with self._lock:
            items = sorted(self._counters.items(),
                           key=lambda kv: (kv[0][0], kv[0][1]))
        # Reconstruct labels from key tuples.
        for (name, labels), val in items:
            if val == int(val):
                val = int(val)
            self._metric(lines, name, val, dict(labels) if labels else None)

        try:
            st = client.stats()
        except Exception:
            st = {}
        dbg = st.get("debug") or {}
        self._metric(lines, "chonkmlx_debug_enabled", 1 if dbg.get("enabled") else 0)
        timing = dbg.get("timing") or {}
        if timing:
            self._metric(lines, "chonkmlx_timing_ring_entries",
                         timing.get("ring_entries", 0))
            self._metric(lines, "chonkmlx_timing_ring_capacity",
                         timing.get("ring_capacity", 0))
            self._metric(lines, "chonkmlx_timing_busy",
                         1 if timing.get("busy") else 0)
            self._metric(lines, "chonkmlx_last_progress_age_s",
                         timing.get("last_progress_age_s", 0.0))
            self._metric(lines, "chonkmlx_debug_slow_events_total",
                         timing.get("slow_events", 0))
            step = timing.get("step_ms") or {}
            for key in ("last_ms", "p50_ms", "p90_ms", "p99_ms", "max_ms"):
                if step:
                    self._metric(lines, f"chonkmlx_scheduler_step_ms_{key[:-3]}",
                                 step.get(key, 0.0))
            phases = timing.get("phases") or {}
            for ph, stph in sorted(phases.items()):
                for key in ("last_ms", "p90_ms", "max_ms"):
                    self._metric(
                        lines, f"chonkmlx_phase_ms_{key[:-3]}",
                        stph.get(key, 0.0), {"phase": ph})
            counts = timing.get("counts") or {}
            if "image_init" in counts:
                self._metric(lines, "chonkmlx_image_requests_total",
                             counts.get("image_init", 0))
        self._metric(lines, "chonkmlx_active_requests", st.get("active", 0))
        self._metric(lines, "chonkmlx_queued_requests", st.get("queued", 0))
        self._metric(lines, "chonkmlx_prefilling_requests", st.get("prefilling", 0))
        self._metric(lines, "chonkmlx_kv_used_mb", st.get("kv_used_mb", 0.0))
        self._metric(lines, "chonkmlx_kv_budget_mb", st.get("kv_budget_mb", 0.0))
        pc = st.get("prefix_cache", {}) or {}
        self._metric(lines, "chonkmlx_prefix_cache_entries", pc.get("entries", 0))
        self._metric(lines, "chonkmlx_prefix_cache_mtp_entries", pc.get("mtp_entries", 0))
        self._metric(lines, "chonkmlx_prefix_cache_used_mb", pc.get("used_mb", 0.0))
        self._metric(lines, "chonkmlx_prefix_cache_budget_mb", pc.get("budget_mb", 0.0))
        self._metric(lines, "chonkmlx_prefix_cache_page_used_mb",
                     pc.get("page_used_mb", 0.0))
        self._metric(lines, "chonkmlx_prefix_cache_metadata_used_mb",
                     pc.get("metadata_used_mb", 0.0))
        self._metric(lines, "chonkmlx_prefix_cache_metadata_budget_mb",
                     pc.get("metadata_budget_mb", 0.0))
        self._metric(lines, "chonkmlx_prefix_cache_hits_total", pc.get("hits", 0))
        self._metric(lines, "chonkmlx_prefix_cache_misses_total", pc.get("misses", 0))
        self._metric(lines, "chonkmlx_prefix_cache_evictions_total", pc.get("evictions", 0))
        self._metric(lines, "chonkmlx_prefix_cache_reused_tokens_total",
                     pc.get("reused_tokens", 0))
        pool = st.get("kv_pool") or {}
        self._metric(lines, "chonkmlx_kv_pool_pages_total", pool.get("pages_total", 0))
        self._metric(lines, "chonkmlx_kv_pool_pages_used", pool.get("pages_used", 0))
        self._metric(lines, "chonkmlx_kv_pool_used_mb", pool.get("used_mb", 0.0))
        self._metric(lines, "chonkmlx_kv_pool_budget_mb", pool.get("budget_mb", 0.0))
        self._metric(lines, "chonkmlx_kv_pool_shared_pages",
                     pool.get("ref_shared_pages", 0))
        self._metric(lines, "chonkmlx_kv_pool_evict_requests",
                     pool.get("evict_requests", 0))
        mtp = st.get("mtp", {}) or {}
        self._metric(lines, "chonkmlx_mtp_enabled", 1 if mtp.get("enabled") else 0)
        self._metric(lines, "chonkmlx_mtp_solo_requests_total",
                     mtp.get("solo_requests", 0))
        self._metric(lines, "chonkmlx_mtp_solo_tokens_total",
                     mtp.get("solo_tokens", 0))
        last = mtp.get("last_stats") or {}
        if last:
            self._metric(lines, "chonkmlx_mtp_last_rounds", last.get("rounds", 0))
            self._metric(lines, "chonkmlx_mtp_last_proposed", last.get("proposed", 0))
            self._metric(lines, "chonkmlx_mtp_last_accepted", last.get("accepted", 0))
        mem = st.get("memory", {}) or {}
        for key, name in (
            ("total_ram_mb", "chonkmlx_memory_total_ram_mb"),
            ("base_model_mb", "chonkmlx_memory_model_base_mb"),
            ("vision_reserve_mb", "chonkmlx_memory_vision_reserve_mb"),
            ("headroom_mb", "chonkmlx_memory_headroom_mb"),
            ("available_mb", "chonkmlx_memory_available_mb"),
            ("one_session_mb", "chonkmlx_memory_one_session_mb"),
            ("active_mb", "chonkmlx_memory_active_now_mb"),
            ("peak_mb", "chonkmlx_memory_peak_mb"),
            ("cache_mb", "chonkmlx_memory_cache_mb"),
            ("gc_limit_mb", "chonkmlx_memory_gc_limit_mb"),
            ("safe_active_mb", "chonkmlx_memory_safe_active_mb"),
            ("working_set_mb", "chonkmlx_memory_working_set_mb"),
            ("prefix_metadata_mb", "chonkmlx_memory_prefix_metadata_mb"),
        ):
            if key in mem:
                self._metric(lines, name, mem[key])
        return "\n".join(lines) + "\n"
