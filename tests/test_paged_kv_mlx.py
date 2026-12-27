# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Roger Ngo

"""Direct tests for the unified paged KV pool, COW, in-place writes, eviction."""
import os
import sys
import unittest

import mlx.core as mx
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from chonkmlx.paged_kv import (PagePool, PageTable, PagedPrefixCache,
                               read_pool_range, write_pool_range)
from chonkmlx.paged_kv import PAGE_SIZE


class _Cfg:
    n_kv_heads = 1
    head_dim = 256
    index_head_dim = 128


class _Model:
    dsa_layer_indices = [0, 1]

    def __init__(self):
        self.cfg = _Cfg()


def _page_bytes(model, include_mtp=False):
    slots = len(model.dsa_layer_indices) + (1 if include_mtp else 0)
    return slots * (2 * 256 + 128) * 2 * PAGE_SIZE


class PagedKVTest(unittest.TestCase):
    def setUp(self):
        self.model = _Model()
        self.probe = PagePool(self.model, 2 * _page_bytes(self.model))
        self.bpp = self.probe.bytes_per_page
        del self.probe

    def _pool(self, pages):
        return PagePool(self.model, pages * self.bpp)

    def test_refcounts_and_inplace_write_rows(self):
        pool = self._pool(3)
        table = PageTable(pool, 4096)
        k = mx.ones((3, 256), dtype=mx.bfloat16) * 2.0
        v = mx.ones((3, 256), dtype=mx.bfloat16) * 3.0
        idx = mx.ones((3, 128), dtype=mx.bfloat16) * 4.0
        tok = write_pool_range(pool, 0, table, 0, k, v, idx)
        self.assertIsNotNone(tok)
        mx.eval(tok, k, v, idx)
        got_k = read_pool_range(pool, 0, table, "k", 0, 3)
        got_v = read_pool_range(pool, 0, table, "v", 0, 3)
        got_i = read_pool_range(pool, 0, table, "idx_k", 0, 3)
        mx.eval(got_k, got_v, got_i)
        self.assertTrue(np.allclose(np.array(got_k.astype(mx.float32)), 2.0))
        self.assertTrue(np.allclose(np.array(got_v.astype(mx.float32)), 3.0))
        self.assertTrue(np.allclose(np.array(got_i.astype(mx.float32)), 4.0))
        self.assertEqual(pool.used_pages, 1)
        self.assertEqual(pool.refcount(table.page_ids[0]), 1)
        table.release()
        self.assertEqual(pool.used_pages, 0)

    def test_cow_preserves_old_page_and_writes_new(self):
        pool = self._pool(4)
        t1 = PageTable(pool, 4096)
        k1 = mx.ones((1, 256), dtype=mx.bfloat16) * 5.0
        v1 = mx.ones((1, 256), dtype=mx.bfloat16) * 6.0
        i1 = mx.ones((1, 128), dtype=mx.bfloat16) * 7.0
        tok = write_pool_range(pool, 0, t1, 0, k1, v1, i1)
        mx.eval(tok, k1, v1, i1)
        old_pid = t1.page_ids[0]
        # Restore/share the same physical page to a second table.
        t2 = PageTable(pool, 4096)
        t2.attach_pages([old_pid], 4)
        self.assertEqual(pool.refcount(old_pid), 2)
        # Writing at offset 1 in the shared partial page triggers COW.
        k2 = mx.ones((1, 256), dtype=mx.bfloat16) * 8.0
        v2 = mx.ones((1, 256), dtype=mx.bfloat16) * 9.0
        i2 = mx.ones((1, 128), dtype=mx.bfloat16) * 10.0
        tok = write_pool_range(pool, 0, t2, 1, k2, v2, i2)
        mx.eval(tok, k2, v2, i2)
        new_pid = t2.page_ids[0]
        self.assertNotEqual(new_pid, old_pid)
        self.assertEqual(pool.refcount(old_pid), 1)  # still owned by t1
        # Old page row 0 unchanged; new page row 0 copied and row 1 updated.
        old_vals = read_pool_range(pool, 0, t1, "k", 0, 1)
        new_vals = read_pool_range(pool, 0, t2, "k", 0, 2)
        mx.eval(old_vals, new_vals)
        self.assertTrue(np.allclose(np.array(old_vals.astype(mx.float32)), 5.0))
        arr = np.array(new_vals.astype(mx.float32))
        self.assertTrue(np.allclose(arr[0], 5.0))
        self.assertTrue(np.allclose(arr[1], 8.0))
        t1.release()
        t2.release()
        self.assertEqual(pool.used_pages, 0)

    def test_write_spans_page_boundary(self):
        pool = self._pool(3)
        table = PageTable(pool, 4096)
        n = PAGE_SIZE + 2
        k = mx.ones((n, 256), dtype=mx.bfloat16) * 1.5
        v = mx.ones((n, 256), dtype=mx.bfloat16) * 2.5
        idx = mx.ones((n, 128), dtype=mx.bfloat16) * 3.5
        tok = write_pool_range(pool, 1, table, 0, k, v, idx)
        mx.eval(tok)
        self.assertEqual(len(table.page_ids), 2)
        got = read_pool_range(pool, 1, table, "k", PAGE_SIZE - 1, PAGE_SIZE + 2)
        mx.eval(got)
        self.assertTrue(np.allclose(np.array(got.astype(mx.float32)), 1.5))
        table.release()
        self.assertEqual(pool.used_pages, 0)

    def test_pool_gather_kv_matches_logical_rows(self):
        from chonkmlx import kernels as K
        pool = self._pool(3)
        table = PageTable(pool, 4096)
        n = 6
        k = mx.arange(n * 256, dtype=mx.bfloat16).reshape(n, 256) * 0.001
        v = k + 10.0
        idx = mx.ones((n, 128), dtype=mx.bfloat16)
        tok = write_pool_range(pool, 1, table, 0, k, v, idx)
        mx.eval(tok, k, v)
        rows = [5, 0, 3, 1]
        logical = mx.array(rows, dtype=mx.int32)
        gk, gv = K.pool_gather_kv(
            pool.k[1], pool.v[1], table.mx_pages(), logical)
        mx.eval(gk, gv)
        ref_k = read_pool_range(pool, 1, table, "k", 0, n)
        ref_v = read_pool_range(pool, 1, table, "v", 0, n)
        mx.eval(ref_k, ref_v)
        ref_k = np.array(ref_k.astype(mx.float32))
        ref_v = np.array(ref_v.astype(mx.float32))
        got_k = np.array(gk.astype(mx.float32))
        got_v = np.array(gv.astype(mx.float32))
        for i, r in enumerate(rows):
            self.assertTrue(np.allclose(got_k[i], ref_k[r]))
            self.assertTrue(np.allclose(got_v[i], ref_v[r]))
        table.release()

    def test_multi_query_indexer_matches_single_and_causal(self):
        from chonkmlx import kernels as K
        L = 4096
        T = 4
        Ltot = L + T
        # Three physical pages; page table permutes them.
        n_phys = 3
        pool_idx = mx.random.normal(
            (n_phys * PAGE_SIZE, 128), dtype=mx.bfloat16,
            key=mx.random.key(321))
        pt = mx.array([2, 0, 1], dtype=mx.int32)
        q_idx = mx.random.normal(
            (T, 4, 128), dtype=mx.bfloat16, key=mx.random.key(322))
        weights = mx.random.normal(
            (T, 4), dtype=mx.float32, key=mx.random.key(323))
        keys_all = K.dsa_indexer_keys_paged_multi(
            q_idx, pool_idx, pt, weights, Ltot, page_shift=11)
        mx.eval(keys_all)
        flat = keys_all.reshape(Ltot, T)
        kk = 2048
        for t in range(T):
            nvalid = L + t + 1
            ref = K.dsa_indexer_keys_paged(
                q_idx[t], pool_idx, pt, weights[t], nvalid, page_shift=11)
            mx.eval(ref)
            got = np.array(flat[:nvalid, t])
            expect = np.array(ref)
            self.assertTrue(np.array_equal(got, expect))
            if nvalid < Ltot:
                self.assertTrue(np.all(np.array(flat[nvalid:, t]) == 0))
            idx_m = K.dsa_topk_coop_t1(
                keys_all, kk, key_stride=T, key_offset=t, n_keys=Ltot)
            idx_r = K.dsa_topk_coop_t1(ref, kk)
            mx.eval(idx_m, idx_r)
            m = set(int(x) for x in idx_m.tolist())
            r = set(int(x) for x in idx_r.tolist())
            self.assertEqual(m, r)
            self.assertTrue(all(0 <= i < nvalid for i in m))

    def test_prefill_keys_kernel_matches_reference_topk(self):
        from chonkmlx import kernels as K
        Ts, L, kk = 4, 4096, 32
        dots = mx.random.normal(
            (Ts * 4, L), dtype=mx.bfloat16, key=mx.random.key(411))
        weights = mx.random.normal(
            (Ts * 4,), dtype=mx.float32, key=mx.random.key(412))
        end_pos = 2000
        keys = K.dsa_prefill_keys(dots, weights, L, end_pos)
        ref = mx.maximum(dots.astype(mx.float32), 0.0).reshape(Ts, 4, L)
        ref = mx.sum(ref * weights.reshape(Ts, 4, 1), axis=1)
        mask = mx.arange(L)[None, :] > (end_pos + mx.arange(Ts)[:, None])
        ref = mx.where(mask, mx.array(-3.402823466e+38, dtype=mx.float32), ref)
        rows = keys.reshape(Ts, L)
        # Decode sortable uint32 keys back to float and compare to reference.
        u = np.array(rows)
        bits = np.where(u & 0x80000000, u ^ 0x80000000, ~u).astype(np.uint32)
        got_scores = bits.view(np.float32)
        ref_scores = np.array(ref)
        self.assertLess(float(np.max(np.abs(got_scores - ref_scores))), 1e-6)
        mx.eval(rows, ref)
        for t in range(Ts):
            got = K.dsa_topk_coop_t1(rows[t], kk)
            expect = mx.argpartition(ref[t], L - kk, axis=-1)[-kk:]
            mx.eval(got, expect)
            g = set(int(x) for x in got.tolist())
            e = set(int(x) for x in expect.tolist())
            self.assertGreaterEqual(len(g & e), kk - 1)

    def test_prefill_topk_matches_reference(self):
        from chonkmlx import kernels as K
        rows, L, kk = 3, 4096, 64
        lo = mx.random.randint(0, 2**31 - 1, shape=(rows * L,),
                               dtype=mx.uint32, key=mx.random.key(511))
        hi = mx.random.randint(0, 1, shape=(rows * L,),
                               dtype=mx.uint32, key=mx.random.key(512))
        keys = mx.concatenate([lo | (hi << 31),
                               mx.zeros((L,), dtype=mx.uint32)])
        rows += 1
        got = K.dsa_prefill_topk(keys, L, kk)
        mx.eval(got)
        arr = np.array(keys.reshape(rows, L))
        for r in range(rows):
            g = set(int(x) for x in np.array(got[r]).tolist())
            self.assertEqual(len(g), kk)
            if r < rows - 1:
                ref = set(int(x) for x in
                          np.argpartition(arr[r], L - kk)[-kk:].tolist())
                self.assertEqual(g, ref)
            else:
                self.assertTrue(all(0 <= x < L for x in g))

    def test_prefill_topk_realistic_keys(self):
        from chonkmlx import kernels as K
        rows, L, kk = 2, 70000, 2048
        w = mx.abs(mx.random.normal((rows * 4,), dtype=mx.float32,
                                    key=mx.random.key(601)))
        dots = mx.random.normal((rows * 4, L), dtype=mx.bfloat16,
                                key=mx.random.key(602))
        keys = K.dsa_prefill_keys(dots, w, L, L)
        got = K.dsa_prefill_topk(keys, L, kk)
        mx.eval(got)
        arr = np.array(keys).reshape(rows, L)
        out = np.array(got).reshape(rows, kk)
        for r in range(rows):
            self.assertEqual(len(set(out[r].tolist())), kk)
            cut = np.partition(arr[r], L - kk)[L - kk]
            vals = arr[r][out[r]]
            self.assertTrue(np.all(vals >= cut))
            above = set(np.flatnonzero(arr[r] > cut).tolist())
            self.assertTrue(above.issubset(set(out[r].tolist())))

    def test_prefill_keys_topk_fused_matches_reference(self):
        from chonkmlx import kernels as K
        rows, L, kk, end_pos = 2, 5000, 128, 3000
        w = mx.abs(mx.random.normal((rows * 4,), dtype=mx.float32,
                                    key=mx.random.key(701)))
        dots = mx.random.normal((rows * 4, L), dtype=mx.bfloat16,
                                key=mx.random.key(702))
        ref_keys = K.dsa_prefill_keys(dots, w, L, end_pos)
        ref_idx = mx.sort(K.dsa_prefill_topk(ref_keys, L, kk), axis=-1)
        keys, idx = K.dsa_prefill_keys_topk(dots, w, L, end_pos, kk)
        mx.eval(ref_keys, ref_idx, keys, idx)
        self.assertEqual(np.array(keys).dtype, np.uint32)
        self.assertTrue(np.array_equal(np.array(keys), np.array(ref_keys)))
        self.assertTrue(np.array_equal(np.array(idx), np.array(ref_idx)))

    def test_prefill_topk_equal_keys_shared_and_fallback(self):
        from chonkmlx import kernels as K
        kk = 2048
        for L in (4096, 12000):  # shared-candidate path and >7168 fallback
            keys = mx.zeros((L,), dtype=mx.uint32)
            got = K.dsa_prefill_topk(keys, L, kk)
            got2 = K.dsa_prefill_topk(keys, L, kk)
            mx.eval(got, got2)
            vals = np.array(got).reshape(-1).tolist()
            self.assertEqual(len(vals), kk)
            self.assertEqual(len(set(vals)), kk)
            self.assertTrue(all(0 <= v < L for v in vals))
            # Deterministic tie-break: repeated calls select the same indices.
            self.assertEqual(sorted(vals),
                             sorted(np.array(got2).reshape(-1).tolist()))

    def test_coop_topk_outputs_valid_multi_stress(self):
        from chonkmlx import kernels as K
        T, L, kk = 4, 60000, 2048
        keys = mx.random.randint(0, 2**31 - 1, shape=(L * T,),
                                 dtype=mx.uint32, key=mx.random.key(811))
        mx.eval(keys)
        refs = []
        for t in range(T):
            row = mx.contiguous(keys.reshape(L, T)[:, t])
            ref = K.dsa_prefill_topk(row, L, kk)
            mx.eval(ref)
            refs.append(set(int(x) for x in np.array(ref).reshape(-1).tolist()))
        for rnd in range(16):
            outs = []
            for layer in range(8):
                for t in range(T):
                    outs.append(K.dsa_topk_coop_t1(
                        keys, kk, key_stride=T, key_offset=t, n_keys=L))
            mx.eval(*outs)
            for z, out in enumerate(outs):
                arr = np.array(out).reshape(-1)
                self.assertEqual(arr.size, kk)
                self.assertGreaterEqual(int(arr.min()), 0)
                self.assertLess(int(arr.max()), L)
                got = set(int(x) for x in arr.tolist())
                self.assertEqual(len(got), kk)
                self.assertEqual(got, refs[z % T])

    def test_sampler_rejects_nonfinite_logits(self):
        from chonkmlx.engine import _np_filtered_probs
        good = np.zeros(16, dtype=np.float32)
        idx, probs = _np_filtered_probs(good, 0.005, 1.0)
        self.assertEqual(len(idx), 16)
        bad = good.copy()
        bad[3] = np.nan
        with self.assertRaises(RuntimeError):
            _np_filtered_probs(bad, 0.005, 1.0)
        bad[3] = np.inf
        with self.assertRaises(RuntimeError):
            _np_filtered_probs(bad, 0.005, 1.0)

    def test_prefix_cache_evicts_under_pool_pressure(self):
        pool = self._pool(2)
        cache = PagedPrefixCache(pool, budget_mb=64, min_tokens=1)
        t1 = PageTable(pool, 4096)
        t1.prepare_write(0, 2 * PAGE_SIZE)
        self.assertEqual(len(t1.page_ids), 2)
        snap = {
            "length": 2 * PAGE_SIZE,
            "page_ids": list(t1.page_ids),
            "gdp": {},
            "last_hidden": mx.zeros((1, 4), dtype=mx.bfloat16),
            "has_indexer": True,
            "has_mtp": False,
        }
        entry = cache.insert_paged(list(range(2 * PAGE_SIZE)), snap)
        self.assertIsNotNone(entry)
        self.assertEqual(pool.used_pages, 2)
        t1.release()
        # Cache now holds both pages; a new sequence must evict the LRU entry.
        t2 = PageTable(pool, 4096)
        t2.prepare_write(0, 1)
        self.assertEqual(cache.stats()["evictions"], 1)
        self.assertEqual(cache.stats()["entries"], 0)
        self.assertEqual(pool.used_pages, 1)
        t2.release()

    def test_prefix_cache_metadata_accounted_and_evicted(self):
        pool = self._pool(4)
        # Metadata budget 1 MiB; each entry retains ~400 KiB GDP state plus
        # tokens/last_hidden, so a third entry must evict the LRU one.
        cache = PagedPrefixCache(
            pool, budget_mb=64, min_tokens=1, metadata_budget_mb=1)
        table = PageTable(pool, 4096)
        table.prepare_write(0, 2 * PAGE_SIZE)
        self.assertEqual(len(table.page_ids), 2)
        lh = mx.zeros((1, 4), dtype=mx.bfloat16)
        meta_each = []
        for i in range(3):
            state = mx.zeros((100_000,), dtype=mx.float32)  # 400 KB
            snap = {
                "length": 2 * PAGE_SIZE,
                "page_ids": list(table.page_ids),
                "gdp": {0: {"state": state, "conv_state": lh}},
                "last_hidden": lh,
                "has_indexer": True,
                "has_mtp": False,
            }
            toks = [i + 1] + [0] * (2 * PAGE_SIZE - 1)
            entry = cache.insert_paged(toks, snap)
            self.assertIsNotNone(entry)
            meta_each.append(entry.meta_bytes)
        st = cache.stats()
        self.assertEqual(st["entries"], 2)
        self.assertEqual(st["evictions"], 1)
        self.assertEqual(st["stored"], 3)
        self.assertGreater(st["metadata_used_mb"], 0.7)
        self.assertLessEqual(st["metadata_used_mb"],
                             st["metadata_budget_mb"] + 0.01)
        self.assertGreater(st["page_used_mb"], 0)
        self.assertAlmostEqual(
            st["used_mb"], st["page_used_mb"] + st["metadata_used_mb"],
            delta=0.05)
        self.assertAlmostEqual(
            st["budget_mb"],
            st["page_budget_mb"] + st["metadata_budget_mb"], delta=0.2)
        self.assertEqual(meta_each[0], meta_each[1])
        self.assertEqual(pool.used_pages, 2)
        table.release()
        self.assertEqual(pool.used_pages, 2)  # still held by cache entries

    def test_prefix_cache_metadata_too_large_is_skipped(self):
        pool = self._pool(2)
        cache = PagedPrefixCache(
            pool, budget_mb=64, min_tokens=1, metadata_budget_mb=1)
        table = PageTable(pool, 4096)
        table.prepare_write(0, 1)
        huge = mx.zeros((1_000_000,), dtype=mx.float32)  # 4 MB
        snap = {
            "length": 1,
            "page_ids": list(table.page_ids),
            "gdp": {0: {"state": huge}},
            "last_hidden": mx.zeros((1, 4), dtype=mx.bfloat16),
            "has_indexer": True,
            "has_mtp": False,
        }
        self.assertIsNone(cache.insert_paged([7], snap))
        self.assertEqual(cache.stats()["entries"], 0)
        self.assertEqual(cache.stats()["skipped"], 1)
        self.assertEqual(pool.used_pages, 1)
        table.release()
        self.assertEqual(pool.used_pages, 0)

    def test_prefix_cache_replaces_nonfirst_entry_without_numpy_eq(self):
        pool = self._pool(4)
        cache = PagedPrefixCache(
            pool, budget_mb=64, min_tokens=1, metadata_budget_mb=64)
        table = PageTable(pool, 4096)
        table.prepare_write(0, 2 * PAGE_SIZE)
        lh = mx.zeros((1, 4), dtype=mx.bfloat16)
        def snap():
            return {
                "length": 2 * PAGE_SIZE,
                "page_ids": list(table.page_ids),
                "gdp": {0: {"state": mx.zeros((4,), dtype=mx.float32)}},
                "last_hidden": lh,
                "has_indexer": True,
                "has_mtp": False,
            }
        toks_a = [1] * (2 * PAGE_SIZE)
        toks_b = [2] * (2 * PAGE_SIZE)
        cache.insert_paged(toks_a, snap())
        cache.insert_paged(toks_b, snap())
        self.assertEqual(cache.stats()["entries"], 2)
        # Re-inserting B must remove the existing second entry (non-first).
        cache.insert_paged(toks_b, snap())
        st = cache.stats()
        self.assertEqual(st["entries"], 2)
        self.assertEqual(st["stored"], 3)
        table.release()
        self.assertEqual(pool.used_pages, 2)


if __name__ == "__main__":
    unittest.main()
