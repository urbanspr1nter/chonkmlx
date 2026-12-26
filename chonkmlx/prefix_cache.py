# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Roger Ngo

"""Token-prefix state cache for multi-request / multi-turn serving.

Entries hold compact snapshots of the target model's DSA KV+indexer caches and
GDP recurrent/conv states at request-prompt boundaries, plus the final prompt
hidden state.  A later request whose prompt starts with an earlier cached prompt
restores that state and only prefills the suffix.
"""
from __future__ import annotations

from dataclasses import dataclass
import threading
import numpy as np


@dataclass
class PrefixEntry:
    tokens: np.ndarray                 # int32 token ids (owned copy)
    length: int
    dsa: dict                         # layer index -> {k,v,idx_k?}
    gdp: dict                         # layer index -> {state,conv_state}
    last_hidden: object               # mx.array [1,H]
    nbytes: int
    has_indexer: bool = False
    mtp: dict | None = None
    has_mtp: bool = False
    image_hashes: tuple = ()
    last_used: int = 0


class PrefixCache:
    """LRU cache of prefix snapshots with an approximate byte budget.

    Lookup only accepts entries whose entire prompt token sequence is a prefix
    of the new prompt, so the snapshot's recurrent state/position matches its
    exact length.  The longest such entry wins.
    """

    def __init__(self, budget_mb: int = 4096, min_tokens: int = 64):
        self.budget_bytes = max(0, int(budget_mb)) * 1024 * 1024
        self.min_tokens = max(0, int(min_tokens))
        self.entries: list[PrefixEntry] = []
        self.bytes = 0
        self._clock = 0
        self._lock = threading.Lock()
        self._hits = 0
        self._misses = 0
        self._reused_tokens = 0
        self._stored = 0
        self._evictions = 0
        self._skipped = 0
        self._lookup_entries = 0

    @property
    def enabled(self) -> bool:
        return self.budget_bytes > 0

    def lookup(self, token_ids, require_indexer: bool = False,
               require_mtp: bool = False, image_hashes=None):
        if not self.enabled or len(token_ids) < self.min_tokens:
            return 0, None
        arr = np.asarray(token_ids, dtype=np.int32)
        n = int(arr.size)
        new_hashes = tuple(image_hashes or ())
        best = None
        best_len = 0
        with self._lock:
            self._lookup_entries += len(self.entries)
            for e in self.entries:
                L = e.length
                if L <= best_len or L > n:
                    continue
                if require_indexer and not e.has_indexer:
                    continue
                if require_mtp and not e.has_mtp:
                    continue
                eh = getattr(e, "image_hashes", ())
                if eh:
                    if (len(new_hashes) < len(eh) or
                            new_hashes[:len(eh)] != eh):
                        continue
                if e.tokens[0] != arr[0] or e.tokens[L - 1] != arr[L - 1]:
                    continue
                if np.array_equal(e.tokens, arr[:L]):
                    best = e
                    best_len = L
            if best is not None:
                self._clock += 1
                best.last_used = self._clock
                self._hits += 1
                self._reused_tokens += best_len
                return best_len, best
            self._misses += 1
            return 0, None

    def insert(self, token_ids, dsa: dict, gdp: dict, last_hidden,
               nbytes: int, has_indexer: bool, mtp: dict | None = None,
               has_mtp: bool = False, image_hashes=None):
        if not self.enabled:
            return None
        arr = np.array(token_ids, dtype=np.int32, copy=True)
        length = int(arr.size)
        img_h = tuple(image_hashes or ())
        total = int(nbytes) + int(arr.nbytes)
        with self._lock:
            if length < self.min_tokens:
                self._skipped += 1
                return None
            if total > self.budget_bytes:
                self._skipped += 1
                return None
            # Replace an identical-prefix entry in place rather than stacking
            # duplicate snapshots (common for repeated identical prompts).
            for idx, e in enumerate(self.entries):
                if (e.length == length and
                        getattr(e, "image_hashes", ()) == img_h and
                        np.array_equal(e.tokens, arr)):
                    self.bytes -= e.nbytes
                    self.entries.pop(idx)
                    break
            while self.entries and self.bytes + total > self.budget_bytes:
                # Entries are few; evict the least-recently-used entry.
                lru_i = min(range(len(self.entries)),
                            key=lambda i: self.entries[i].last_used)
                old = self.entries.pop(lru_i)
                self.bytes -= old.nbytes
                self._evictions += 1
            self._clock += 1
            entry = PrefixEntry(
                tokens=arr, length=length, dsa=dsa, gdp=gdp,
                last_hidden=last_hidden, nbytes=total,
                has_indexer=bool(has_indexer), mtp=mtp,
                has_mtp=bool(has_mtp), image_hashes=img_h,
                last_used=self._clock)
            self.entries.append(entry)
            self.bytes += total
            self._stored += 1
            return entry

    def stats(self) -> dict:
        with self._lock:
            total_lookups = self._hits + self._misses
            return {
                "enabled": self.enabled,
                "budget_mb": round(self.budget_bytes / (1024 * 1024), 1),
                "used_mb": round(self.bytes / (1024 * 1024), 2),
                "entries": len(self.entries),
                "mtp_entries": sum(1 for e in self.entries if e.has_mtp),
                "image_entries": sum(
                    1 for e in self.entries
                    if getattr(e, "image_hashes", ())),
                "hits": self._hits,
                "misses": self._misses,
                "hit_rate": round(self._hits / total_lookups, 4) if total_lookups else 0.0,
                "reused_tokens": self._reused_tokens,
                "stored": self._stored,
                "evictions": self._evictions,
                "skipped": self._skipped,
                "avg_entries_scanned": round(
                    self._lookup_entries / total_lookups, 2) if total_lookups else 0.0,
            }
