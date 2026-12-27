# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Roger Ngo

"""Unified paged KV/indexer cache pool with block-level prefix sharing.

Active sequences and cached prompt prefixes share one physical page pool.
A page holds all DSA layers (plus the MTP cache slot when enabled) for
PAGE_SIZE consecutive token positions.  Prefix snapshots store page ids and
retain references instead of copying KV tensors; active sequences also retain
pages and use copy-on-write when extending a shared partial page.

The model kernels accept a page table for sparse indexer/attention gathers so
decode does not materialize the dense prefix cache.
"""
from __future__ import annotations

from dataclasses import dataclass
import threading
import numpy as np

import mlx.core as mx

from . import kernels as K
from .memory import DEFAULT_PREFIX_METADATA_FRAC

PAGE_SIZE = 2048


class PagePool:
    """Fixed-capacity physical page pool shared by sessions and prefix cache."""

    def __init__(self, model, budget_bytes: int, include_mtp: bool = False,
                 page_size: int = PAGE_SIZE):
        if page_size & (page_size - 1):
            raise ValueError("page_size must be a power of two")
        cfg = model.cfg
        self.page_size = int(page_size)
        self.page_shift = self.page_size.bit_length() - 1
        self.page_mask = self.page_size - 1
        self.kv_dim = int(cfg.n_kv_heads) * int(cfg.head_dim)
        self.idx_dim = int(cfg.index_head_dim)
        self.dsa_layers = list(model.dsa_layer_indices)
        self.layer_slot = {li: i for i, li in enumerate(self.dsa_layers)}
        self.num_target_slots = len(self.dsa_layers)
        self.mtp_slot = self.num_target_slots if include_mtp else None
        self.num_slots = self.num_target_slots + (1 if include_mtp else 0)
        self.bytes_per_token = self.num_slots * (
            2 * self.kv_dim + self.idx_dim) * 2
        self.bytes_per_page = self.bytes_per_token * self.page_size
        self.max_pages = int(budget_bytes) // self.bytes_per_page
        if self.max_pages < 2:
            raise ValueError(
                f"KV pool budget {budget_bytes} too small for pages "
                f"(bytes/page={self.bytes_per_page})")
        self.capacity_tokens = self.max_pages * self.page_size
        rows = self.capacity_tokens
        self.k = [None] * self.num_slots
        self.v = [None] * self.num_slots
        self.idx = [None] * self.num_slots
        init = []
        for slot in range(self.num_slots):
            self.k[slot] = mx.zeros((rows, self.kv_dim), dtype=mx.bfloat16)
            self.v[slot] = mx.zeros((rows, self.kv_dim), dtype=mx.bfloat16)
            self.idx[slot] = mx.zeros((rows, self.idx_dim), dtype=mx.bfloat16)
            init.extend([self.k[slot], self.v[slot], self.idx[slot]])
        mx.eval(*init)
        self.refcounts = [0] * self.max_pages
        self.free_list = list(range(self.max_pages - 1, -1, -1))
        self.used_pages = 0
        self._evict_cb = None
        self._lock = threading.RLock()
        self._alloc_count = 0
        self._evict_requested = 0

    def set_evict_callback(self, cb):
        self._evict_cb = cb

    def refcount(self, page_id: int) -> int:
        return self.refcounts[page_id]

    def alloc_page(self) -> int:
        with self._lock:
            while not self.free_list:
                if self._evict_cb is None:
                    break
                self._evict_requested += 1
                if not self._evict_cb():
                    break
            if not self.free_list:
                raise RuntimeError(
                    "paged KV pool exhausted: no free pages after prefix-cache "
                    f"eviction (used={self.used_pages}/{self.max_pages})")
            pid = self.free_list.pop()
            if self.refcounts[pid] != 0:
                raise RuntimeError(f"free page {pid} has refcount {self.refcounts[pid]}")
            self.refcounts[pid] = 1
            self.used_pages += 1
            self._alloc_count += 1
            return pid

    def retain_pages(self, page_ids):
        with self._lock:
            for pid in page_ids:
                if self.refcounts[pid] <= 0:
                    raise RuntimeError(f"retain of free page {pid}")
                self.refcounts[pid] += 1

    def release_page(self, pid: int):
        with self._lock:
            rc = self.refcounts[pid]
            if rc <= 0:
                raise RuntimeError(f"release of free page {pid}")
            rc -= 1
            self.refcounts[pid] = rc
            if rc == 0:
                self.used_pages -= 1
                self.free_list.append(pid)

    def release_pages(self, page_ids):
        for pid in page_ids:
            self.release_page(pid)

    def copy_page(self, old_pid: int, new_pid: int, nrows: int):
        nrows = max(0, min(int(nrows), self.page_size))
        if nrows == 0:
            return
        toks = []
        for slot in range(self.num_slots):
            toks.append(K.pool_copy_page(
                self.k[slot], self.v[slot], self.idx[slot],
                old_pid, new_pid, nrows))
        mx.eval(*toks)

    def stats(self) -> dict:
        used_bytes = self.used_pages * self.bytes_per_page
        return {
            "pages_total": self.max_pages,
            "pages_used": self.used_pages,
            "pages_free": self.max_pages - self.used_pages,
            "used_mb": round(used_bytes / (1024 * 1024), 2),
            "budget_mb": round(
                self.max_pages * self.bytes_per_page / (1024 * 1024), 2),
            "ref_shared_pages": sum(1 for r in self.refcounts if r > 1),
            "allocs": self._alloc_count,
            "evict_requests": self._evict_requested,
        }


class PageTable:
    """Per-sequence logical-page -> physical-page map."""

    def __init__(self, pool: PagePool, max_seq_len: int):
        self.pool = pool
        self.max_seq_len = int(max_seq_len)
        self.page_ids: list[int] = []
        self._mx_pages = None
        self._released = False

    def _clear_mx(self):
        self._mx_pages = None

    def mx_pages(self) -> mx.array:
        if self._mx_pages is None:
            self._mx_pages = mx.array(self.page_ids, dtype=mx.int32)
        return self._mx_pages

    def attach_pages(self, page_ids, length: int):
        page_ids = list(page_ids)
        need = (int(length) + self.pool.page_size - 1) // self.pool.page_size
        if len(page_ids) != need:
            raise ValueError(
                f"snapshot has {len(page_ids)} pages for {length} tokens")
        self.pool.retain_pages(page_ids)
        self.page_ids = page_ids
        self._clear_mx()

    def prepare_write(self, pos: int, n_tokens: int):
        if n_tokens <= 0:
            return
        ps = self.pool.page_size
        lp0 = pos // ps
        lp1 = (pos + n_tokens - 1) // ps
        for lp in range(lp0, lp1 + 1):
            while len(self.page_ids) <= lp:
                pid = self.pool.alloc_page()
                self.page_ids.append(pid)
                self._clear_mx()
            pid = self.page_ids[lp]
            if self.pool.refcount(pid) > 1:
                new_pid = self.pool.alloc_page()
                # Copy the whole page: shared pages may hold both target KV
                # and MTP rows, and an MTP write can occur inside the last
                # cached page while target rows must stay intact.
                self.pool.copy_page(pid, new_pid, ps)
                self.page_ids[lp] = new_pid
                self.pool.release_page(pid)
                self._clear_mx()



    def release(self):
        if self._released:
            return
        self._released = True
        if self.page_ids:
            self.pool.release_pages(self.page_ids)
            self.page_ids = []
        self._clear_mx()

    def reset(self):
        if self._released:
            self._released = False
            return
        if self.page_ids:
            self.pool.release_pages(self.page_ids)
            self.page_ids = []
        self._clear_mx()

    def __del__(self):
        try:
            self.release()
        except Exception:
            pass


def read_pool_range(pool: PagePool, slot: int, table: PageTable,
                    which: str, start: int, end: int) -> mx.array:
    """Materialize a contiguous logical slice from paged storage."""
    attr = "idx" if which == "idx_k" else which
    arr = getattr(pool, attr)[slot]
    ps = pool.page_size
    if end <= start:
        dim = pool.kv_dim if which != "idx" else pool.idx_dim
        return mx.zeros((0, dim), dtype=mx.bfloat16)
    parts = []
    p = int(start)
    while p < int(end):
        lp = p // ps
        off = p % ps
        n = min(int(end) - p, ps - off)
        pid = table.page_ids[lp]
        base = pid * ps + off
        parts.append(arr[base:base + n])
        p += n
    if len(parts) == 1:
        return parts[0]
    return mx.concatenate(parts, axis=0)


def physical_rows(table: PageTable, pos: int, n: int) -> list[int]:
    ps = table.pool.page_size
    out: list[int] = []
    p = int(pos)
    end = p + int(n)
    while p < end:
        lp = p // ps
        off = p % ps
        take = min(end - p, ps - off)
        pid = table.page_ids[lp]
        base = pid * ps + off
        out.extend(range(base, base + take))
        p += take
    return out


def write_pool_rows(pool: PagePool, slot: int, rows, k: mx.array,
                    v: mx.array, idx: mx.array | None) -> mx.array:
    n = int(k.shape[0])
    rows_arr = mx.array([int(r) for r in rows], dtype=mx.int32)
    if idx is None:
        idx = mx.zeros((n, pool.idx_dim), dtype=mx.bfloat16)
    return K.pool_write_rows(
        pool.k[slot], pool.v[slot], pool.idx[slot],
        rows_arr, k, v, idx)


def write_pool_range(pool: PagePool, slot: int, table: PageTable,
                     pos: int, k: mx.array, v: mx.array, idx: mx.array | None):
    """Write k/v/indexer rows into paged storage, allocating/COWing pages."""
    n = int(k.shape[0])
    if n <= 0:
        return None
    table.prepare_write(pos, n)
    rows = physical_rows(table, pos, n)
    return write_pool_rows(pool, slot, rows, k, v, idx)


def _obj_nbytes(obj) -> int:
    """Best-effort byte size of an MLX/NumPy array or nested container."""
    if obj is None:
        return 0
    nb = getattr(obj, "nbytes", None)
    if isinstance(nb, (int, np.integer)):
        return int(nb)
    if isinstance(obj, dict):
        return sum(_obj_nbytes(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(_obj_nbytes(v) for v in obj)
    return 0


def snapshot_metadata_bytes(tokens_arr, snap: dict) -> int:
    """Bytes retained per snapshot outside the paged KV pool."""
    return (_obj_nbytes(tokens_arr)
            + _obj_nbytes(snap.get("last_hidden"))
            + _obj_nbytes(snap.get("gdp")))


@dataclass(eq=False)
class PagedPrefixEntry:
    tokens: np.ndarray
    length: int
    page_ids: list
    gdp: dict
    last_hidden: object
    nbytes: int
    has_indexer: bool
    has_mtp: bool
    image_hashes: tuple = ()
    last_used: int = 0
    meta_bytes: int = 0


class PagedPrefixCache:
    """LRU block prefix cache whose snapshots reference pooled pages.

    The page budget bounds unique pooled pages; metadata_budget bounds the
    per-entry GDP/conv state, last_hidden and token arrays retained outside the
    pool. Both are charged during insertion and LRU eviction.
    """

    def __init__(self, pool: PagePool, budget_mb: int = 4096,
                 min_tokens: int = 64, metadata_budget_mb: int | None = None):
        self.pool = pool
        self.page_budget_bytes = max(0, int(budget_mb)) * 1024 * 1024
        if metadata_budget_mb is None:
            if self.page_budget_bytes > 0:
                metadata_budget_mb = max(
                    64, int(round(int(budget_mb) * DEFAULT_PREFIX_METADATA_FRAC)))
            else:
                metadata_budget_mb = 0
        self.metadata_budget_bytes = max(0, int(metadata_budget_mb)) * 1024 * 1024
        self.budget_bytes = self.page_budget_bytes + self.metadata_budget_bytes
        self.min_tokens = max(0, int(min_tokens))
        self.entries: list[PagedPrefixEntry] = []
        # Unique physical pages currently referenced by cache entries (a page
        # shared by multiple entries is charged once, not once per entry).
        self._page_counts: dict[int, int] = {}
        self._page_bytes = 0
        self._metadata_bytes = 0
        self.bytes = 0
        self._clock = 0
        self._lock = threading.RLock()
        self._hits = 0
        self._misses = 0
        self._reused_tokens = 0
        self._stored = 0
        self._evictions = 0
        self._skipped = 0
        self._lookup_entries = 0
        if self.page_budget_bytes > 0:
            pool.set_evict_callback(self._pool_evict_locked)

    @property
    def enabled(self) -> bool:
        return self.page_budget_bytes > 0

    def _remove_entry_locked(self, e: PagedPrefixEntry):
        idx = None
        for i, item in enumerate(self.entries):
            if item is e:
                idx = i
                break
        if idx is None:
            return
        self.entries.pop(idx)
        bpp = self.pool.bytes_per_page
        for pid in e.page_ids:
            cnt = self._page_counts.get(pid, 0)
            if cnt <= 1:
                self._page_counts.pop(pid, None)
                self._page_bytes -= bpp
            else:
                self._page_counts[pid] = cnt - 1
        self._metadata_bytes -= int(e.meta_bytes)
        if self._page_bytes < 0:
            self._page_bytes = 0
        if self._metadata_bytes < 0:
            self._metadata_bytes = 0
        self.bytes = self._page_bytes + self._metadata_bytes
        self.pool.release_pages(e.page_ids)

    def _pool_evict_locked(self) -> bool:
        with self._lock:
            if not self.entries:
                return False
            e = min(self.entries, key=lambda x: x.last_used)
            self._remove_entry_locked(e)
            self._evictions += 1
            return True

    def _evict_lru_locked(self):
        if not self.entries:
            return None
        e = min(self.entries, key=lambda x: x.last_used)
        self._remove_entry_locked(e)
        self._evictions += 1
        return e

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
                eh = e.image_hashes
                if eh:
                    if (len(new_hashes) < len(eh) or
                            new_hashes[:len(eh)] != eh):
                        continue
                if e.tokens.shape[0] != L:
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

    def insert_paged(self, token_ids, snap: dict, image_hashes=None):
        if not self.enabled:
            return None
        length = int(snap["length"])
        page_ids = list(snap["page_ids"])
        arr = np.array(token_ids, dtype=np.int32, copy=True)
        if length < self.min_tokens or arr.size < length:
            self._skipped += 1
            return None
        arr = arr[:length]
        img_h = tuple(image_hashes or ())
        bpp = self.pool.bytes_per_page
        nbytes = int(len(page_ids) * bpp)
        meta_bytes = snapshot_metadata_bytes(arr, snap)
        with self._lock:
            temp_held = False
            # Replace an identical entry before checking/evicting budget.
            for e in list(self.entries):
                if (e.length == length and e.tokens.shape[0] == length and
                        e.image_hashes == img_h and
                        np.array_equal(e.tokens, arr)):
                    # Keep the new snapshot's pages alive while removing the
                    # old entry (they may be the same pages and this may be
                    # their only reference).
                    self.pool.retain_pages(page_ids)
                    temp_held = True
                    self._remove_entry_locked(e)
                    break
            while True:
                additional = sum(
                    bpp for pid in set(page_ids)
                    if pid not in self._page_counts)
                fits_pages = (self._page_bytes + additional <=
                              self.page_budget_bytes)
                fits_meta = (self._metadata_bytes + meta_bytes <=
                             self.metadata_budget_bytes)
                if fits_pages and fits_meta:
                    break
                if not self.entries:
                    if temp_held:
                        self.pool.release_pages(page_ids)
                    self._skipped += 1
                    return None
                self._evict_lru_locked()
            if not temp_held:
                self.pool.retain_pages(page_ids)
            for pid in page_ids:
                self._page_counts[pid] = self._page_counts.get(pid, 0) + 1
            self._page_bytes += additional
            self._metadata_bytes += meta_bytes
            self.bytes = self._page_bytes + self._metadata_bytes
            self._clock += 1
            entry = PagedPrefixEntry(
                tokens=arr, length=length, page_ids=page_ids,
                gdp=snap["gdp"], last_hidden=snap["last_hidden"],
                nbytes=nbytes, has_indexer=bool(snap.get("has_indexer", True)),
                has_mtp=bool(snap.get("has_mtp", False)),
                image_hashes=img_h, last_used=self._clock,
                meta_bytes=meta_bytes)
            self.entries.append(entry)
            self._stored += 1
            return entry

    def insert(self, token_ids, dsa, gdp, last_hidden, nbytes,
               has_indexer, mtp=None, has_mtp=False, image_hashes=None):
        # Compatibility with the dense snapshot API when no page ids are
        # present (used by legacy paths/tests).
        if isinstance(dsa, dict) and "page_ids" in dsa:
            snap = {
                "length": len(token_ids),
                "page_ids": dsa["page_ids"],
                "gdp": gdp, "last_hidden": last_hidden,
                "has_indexer": has_indexer, "has_mtp": has_mtp,
            }
            return self.insert_paged(token_ids, snap, image_hashes=image_hashes)
        raise RuntimeError("PagedPrefixCache requires paged snapshots")

    def stats(self) -> dict:
        with self._lock:
            total_lookups = self._hits + self._misses
            return {
                "enabled": self.enabled,
                "budget_mb": round(self.budget_bytes / (1024 * 1024), 1),
                "page_budget_mb": round(
                    self.page_budget_bytes / (1024 * 1024), 1),
                "page_used_mb": round(
                    self._page_bytes / (1024 * 1024), 2),
                "metadata_budget_mb": round(
                    self.metadata_budget_bytes / (1024 * 1024), 1),
                "metadata_used_mb": round(
                    self._metadata_bytes / (1024 * 1024), 2),
                "used_mb": round(self.bytes / (1024 * 1024), 2),
                "entries": len(self.entries),
                "mtp_entries": sum(1 for e in self.entries if e.has_mtp),
                "image_entries": sum(1 for e in self.entries if e.image_hashes),
                "hits": self._hits,
                "misses": self._misses,
                "hit_rate": round(self._hits / total_lookups, 4) if total_lookups else 0.0,
                "reused_tokens": self._reused_tokens,
                "stored": self._stored,
                "evictions": self._evictions,
                "skipped": self._skipped,
                "avg_entries_scanned": round(
                    self._lookup_entries / total_lookups, 2) if total_lookups else 0.0,
                "pool": self.pool.stats(),
            }
