# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Roger Ngo

"""Lightweight timing ring buffer, debug logging, and diagnostics capture."""
from __future__ import annotations

from collections import deque
import json
import logging
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

DEFAULT_TIMING_RING_SIZE = 512
DEFAULT_DEBUG_STALL_S = 30.0
DEFAULT_MEM_SAMPLE_S = 5.0


def default_debug_log_dir(env=None) -> Path:
    env = os.environ if env is None else env
    root = env.get("CHONKMLX_ROOT")
    base = Path(root).expanduser() if root else Path.home() / ".chonkmlx"
    return base / "logs"


def resolve_debug_config(debug=False, log_dir=None, stall_s=None, env=None):
    """Resolve --debug / CHONKMLX_DEBUG* settings into a plain dict."""
    env = os.environ if env is None else env
    truthy = ("1", "true", "yes", "on")
    env_debug = str(env.get("CHONKMLX_DEBUG", "")).strip().lower() in truthy
    enabled = bool(debug) or env_debug
    if log_dir is None:
        log_dir = env.get("CHONKMLX_DEBUG_LOG_DIR") or env.get("CHONKMLX_LOG_DIR")
    path = Path(log_dir).expanduser() if log_dir else default_debug_log_dir(env)
    if stall_s is None:
        raw = env.get("CHONKMLX_DEBUG_STALL_S")
        if raw is None or str(raw).strip() == "":
            stall_s = DEFAULT_DEBUG_STALL_S
        else:
            try:
                stall_s = float(raw)
            except ValueError:
                stall_s = DEFAULT_DEBUG_STALL_S
    return {
        "enabled": enabled,
        "log_dir": str(path),
        "stall_s": max(0.0, float(stall_s)),
    }


def configure_logging(debug=False, log_dir=None, level_name="INFO", rank=None):
    """Configure console + optional persistent debug file logging.

    Returns the debug log file path when debug logging is active, else None.
    The console keeps the requested level; the debug file receives DEBUG.
    """
    base_level = getattr(logging, str(level_name).upper(), logging.INFO)
    root = logging.getLogger()
    for h in list(root.handlers):
        root.removeHandler(h)
        try:
            h.close()
        except Exception:
            pass
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    console = logging.StreamHandler(sys.stderr)
    console.setFormatter(fmt)
    console.setLevel(base_level)
    root.addHandler(console)
    if not debug:
        root.setLevel(base_level)
        return None
    root.setLevel(logging.DEBUG)
    out_dir = Path(log_dir).expanduser() if log_dir else default_debug_log_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    rank_tag = f"r{rank}-" if rank is not None else ""
    stamp = time.strftime("%Y%m%d-%H%M%S")
    path = out_dir / f"chonkmlx-{rank_tag}{stamp}.log"
    n = 1
    while path.exists():
        path = out_dir / f"chonkmlx-{rank_tag}{stamp}-{n}.log"
        n += 1
    fh = logging.FileHandler(path, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    root.addHandler(fh)
    logging.getLogger("chonkmlx").debug(
        "debug logging initialized path=%s rank=%s pid=%s",
        path, rank, os.getpid())
    return str(path)


def _pct(vals, p):
    if not vals:
        return 0.0
    if len(vals) == 1:
        return vals[0]
    idx = int(round((len(vals) - 1) * p))
    return vals[max(0, min(len(vals) - 1, idx))]


def _dur_stats(durs):
    if not durs:
        return {"count": 0, "last_ms": 0.0, "p50_ms": 0.0,
                "p90_ms": 0.0, "p99_ms": 0.0, "max_ms": 0.0}
    s = sorted(float(x) for x in durs)
    return {
        "count": len(s),
        "last_ms": round(float(durs[-1]), 2),
        "p50_ms": round(_pct(s, 0.50), 2),
        "p90_ms": round(_pct(s, 0.90), 2),
        "p99_ms": round(_pct(s, 0.99), 2),
        "max_ms": round(s[-1], 2),
    }


class DecodeAccumulator:
    """Aggregate batched decode progress into one event per ~1s window."""

    def __init__(self, interval_s: float = 1.0):
        self.interval_s = max(0.05, float(interval_s))
        self.start = None
        self.tokens = 0
        self.steps = 0
        self.active = 0

    @property
    def pending(self) -> bool:
        return self.tokens > 0

    def add(self, now: float, tokens: int, active: int, steps: int = 1):
        tokens = int(tokens)
        if tokens <= 0:
            return None
        if self.start is None:
            self.start = float(now)
        self.tokens += tokens
        self.steps += max(1, int(steps))
        self.active = max(self.active, int(active))
        elapsed = float(now) - self.start
        if elapsed < self.interval_s:
            return None
        return self._take(elapsed)

    def flush(self, now: float):
        if self.tokens <= 0:
            return None
        elapsed = max(float(now) - float(self.start if self.start is not None
                                        else now), 1e-6)
        return self._take(elapsed)

    def _take(self, elapsed: float):
        tokens = max(0, self.tokens)
        steps = max(1, self.steps)
        active = max(1, self.active)
        ev = {
            "window_ms": round(elapsed * 1000.0, 2),
            "active": active,
            "tokens": tokens,
            "steps": steps,
            "tok_s": round(tokens / elapsed, 1) if elapsed > 0 else 0.0,
            "per_req_tok_s": (round(tokens / elapsed / active, 1)
                              if elapsed > 0 else 0.0),
            "ms_per_step": round(elapsed * 1000.0 / steps, 2),
        }
        self.start = None
        self.tokens = 0
        self.steps = 0
        self.active = 0
        return ev


class TimingRing:
    """Thread-safe bounded event ring with cheap aggregates for /metrics."""

    def __init__(self, maxlen: int = DEFAULT_TIMING_RING_SIZE):
        self._maxlen = max(1, int(maxlen))
        self._events = deque(maxlen=self._maxlen)
        self._lock = threading.Lock()
        now = time.monotonic()
        self._t0 = now
        self._wall0 = time.time()
        self._last_t = now
        self._last_progress_t = now
        self._busy = False
        self._slow_events = 0
        self._counts: dict[str, int] = {}
        self._phase_counts: dict[str, int] = {}

    @staticmethod
    def _clean(v):
        if isinstance(v, (int, float, str, bool)) or v is None:
            return v
        try:
            return float(v)
        except Exception:
            return str(v)

    def record(self, event: str, **fields):
        now = time.monotonic()
        rec = {
            "event": str(event),
            "t": round(now - self._t0, 4),
            "ts": round(self._wall0 + (now - self._t0), 3),
        }
        for k, v in fields.items():
            rec[k] = self._clean(v)
        phase = rec.get("phase")
        with self._lock:
            self._events.append(rec)
            self._last_t = now
            ev = rec["event"]
            self._counts[ev] = self._counts.get(ev, 0) + 1
            if phase is not None:
                ph = str(phase)
                self._phase_counts[ph] = self._phase_counts.get(ph, 0) + 1
            if rec.get("slow"):
                self._slow_events += 1
        return rec

    def mark_progress(self):
        with self._lock:
            self._last_progress_t = time.monotonic()

    def set_busy(self, busy: bool):
        with self._lock:
            self._busy = bool(busy)

    def progress_token(self):
        with self._lock:
            return self._last_progress_t

    def recent(self, limit: int | None = None):
        with self._lock:
            events = list(self._events)
        if limit is not None and int(limit) > 0:
            events = events[-int(limit):]
        return events

    def summary(self):
        now = time.monotonic()
        with self._lock:
            events = list(self._events)
            last_t = self._last_t
            last_progress = self._last_progress_t
            busy = self._busy
            slow_events = self._slow_events
            counts = dict(self._counts)
            phase_counts = dict(self._phase_counts)
        step_durs = [e.get("duration_ms", 0.0) for e in events
                     if e.get("event") == "step" and "duration_ms" in e]
        phase_durs: dict[str, list[float]] = {}
        for e in events:
            if (e.get("event") == "phase" and e.get("phase") is not None
                    and "duration_ms" in e):
                phase_durs.setdefault(str(e["phase"]), []).append(
                    float(e["duration_ms"]))
        phases = {ph: _dur_stats(ds) for ph, ds in phase_durs.items()}
        recent_slow = [e for e in events if e.get("slow")][-10:]
        return {
            "ring_entries": len(events),
            "ring_capacity": self._maxlen,
            "busy": bool(busy),
            "last_event_age_s": round(max(0.0, now - last_t), 3),
            "last_progress_age_s": round(max(0.0, now - last_progress), 3),
            "slow_events": slow_events,
            "counts": counts,
            "phase_counts": phase_counts,
            "step_ms": _dur_stats(step_durs),
            "phases": phases,
            "recent_slow": recent_slow,
        }


def _write_json(path: Path, obj):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, default=str),
                    encoding="utf-8")


def _system_summary() -> str:
    lines = []
    if sys.platform == "darwin":
        for cmd in (["sysctl", "-n", "vm.swapusage"], ["vm_stat"]):
            try:
                out = subprocess.check_output(cmd, text=True, timeout=3)
                lines.append("$ " + " ".join(cmd) + "\n" + out)
            except Exception as e:
                lines.append("$ " + " ".join(cmd) + f" failed: {e}\n")
    else:
        try:
            out = subprocess.check_output(["free", "-m"], text=True, timeout=3)
            lines.append("$ free -m\n" + out)
        except Exception:
            pass
    return "\n".join(lines)


def capture_diagnostics(out_dir, tag="stall", client_stats=None,
                        recent=None, pid=None, sample=True, extra=None):
    """Write diagnostic artifacts into a timestamped directory (non-fatal)."""
    base = Path(out_dir).expanduser()
    base.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    path = base / f"{tag}-{stamp}"
    n = 1
    while path.exists():
        path = base / f"{tag}-{stamp}-{n}"
        n += 1
    path.mkdir(parents=True, exist_ok=False)
    meta = {
        "tag": tag,
        "created": time.time(),
        "pid": int(pid if pid is not None else os.getpid()),
        "hostname": socket.gethostname(),
        "platform": sys.platform,
    }
    if extra:
        meta.update(extra)
    _write_json(path / "meta.json", meta)
    _write_json(path / "health.json", client_stats or {})
    _write_json(path / "timing.json", recent or [])
    try:
        (path / "system.txt").write_text(_system_summary(), encoding="utf-8")
    except Exception:
        pass
    if sample and sys.platform == "darwin":
        try:
            if shutil.which("sample"):
                subprocess.run(
                    ["sample", str(meta["pid"]), "1",
                     "-file", str(path / "sample.txt")],
                    timeout=15, stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL)
        except Exception as e:
            (path / "sample_error.txt").write_text(str(e), encoding="utf-8")
    files = sorted(p.name for p in path.iterdir())
    return {"dir": str(path), "files": files, "tag": tag}


def start_debug_watcher(client, stall_s: float, stop_event=None):
    """Spawn a daemon thread that records memory and captures stalled states.

    It never kills or restarts anything; it only writes diagnostics into the
    configured debug log directory.
    """
    stall_s = float(stall_s or 0.0)
    if stall_s <= 0.0:
        return None
    logger = logging.getLogger("chonkmlx.debug")
    stop = stop_event if stop_event is not None else getattr(
        client, "stop_event", threading.Event())

    def _loop():
        last_captured = None
        last_mem = 0.0
        while not stop.wait(1.0):
            try:
                now = time.monotonic()
                ring = getattr(client, "timing", None)
                if ring is not None:
                    summ = ring.summary()
                    if now - last_mem >= DEFAULT_MEM_SAMPLE_S:
                        last_mem = now
                        try:
                            st = client.stats()
                            mem = st.get("memory") or {}
                            ring.record(
                                "mem",
                                active_mb=mem.get("active_mb"),
                                peak_mb=mem.get("peak_mb"),
                                cache_mb=mem.get("cache_mb"),
                                kv_pages=(st.get("kv_pool") or {}).get("pages_used"),
                                active_req=st.get("active"),
                                queued=st.get("queued"),
                                prefilling=st.get("prefilling"),
                                last_progress_age_s=summ.get("last_progress_age_s"),
                            )
                        except Exception:
                            pass
                    if summ.get("busy") and (
                            summ.get("last_progress_age_s", 0.0) >= stall_s):
                        token = ring.progress_token()
                        if token != last_captured:
                            last_captured = token
                            logger.warning(
                                "stall detected: busy for %.1fs without progress; capturing diagnostics",
                                stall_s)
                            info = client.capture_debug_snapshot(
                                tag="stall",
                                extra={"stall_s": stall_s})
                            if info:
                                logger.warning("stall diagnostics: %s", info["dir"])
            except Exception:
                logger.exception("debug watcher error")

    t = threading.Thread(target=_loop, name="chonkmlx-debug-watcher", daemon=True)
    t.start()
    return t
