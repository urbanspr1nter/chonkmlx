# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Roger Ngo

"""Unit tests for prefix snapshot cache matching / LRU accounting (no MLX)."""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from chonkmlx.prefix_cache import PrefixCache


def entry_args(tokens, nbytes, has_indexer=True):
    return (tokens, {"dsa": True}, {"gdp": True}, None, nbytes, has_indexer)


class PrefixCacheTest(unittest.TestCase):
    def test_longest_prefix_and_partial_rejection(self):
        c = PrefixCache(budget_mb=1, min_tokens=1)
        c.insert(*entry_args(list(range(10)), 100))
        c.insert(*entry_args(list(range(8)), 80))
        self.assertEqual(c.lookup(list(range(10)) + [99])[0], 10)
        self.assertEqual(c.lookup(list(range(8)) + [99])[0], 8)
        # An entry longer than the query cannot be used.
        c2 = PrefixCache(budget_mb=1, min_tokens=1)
        c2.insert(*entry_args(list(range(10)), 100))
        self.assertEqual(c2.lookup(list(range(5)))[0], 0)
        # Mismatch in the middle is not a prefix hit.
        self.assertEqual(c.lookup([0, 1, 2, 99, 4, 5, 6, 7])[0], 0)

    def test_require_indexer(self):
        c = PrefixCache(budget_mb=1, min_tokens=1)
        c.insert(*entry_args([1, 2, 3], 10, has_indexer=False))
        self.assertEqual(c.lookup([1, 2, 3], require_indexer=False)[0], 3)
        self.assertEqual(c.lookup([1, 2, 3], require_indexer=True)[0], 0)
        c.insert(*entry_args([1, 2, 3], 10, has_indexer=True))
        self.assertEqual(c.lookup([1, 2, 3], require_indexer=True)[0], 3)

    def test_lru_eviction_and_replacement(self):
        # budget 250 bytes
        c = PrefixCache(budget_mb=1, min_tokens=1)
        c.budget_bytes = 250
        c.insert(*entry_args([1, 2, 3], 100))
        c.insert(*entry_args([2, 2, 3], 100))
        # Touch first entry so second becomes LRU.
        self.assertEqual(c.lookup([1, 2, 3, 4])[0], 3)
        c.insert(*entry_args([9, 9, 9], 100))
        self.assertEqual(c.lookup([2, 2, 3, 4])[0], 0)
        self.assertEqual(c.lookup([1, 2, 3, 4])[0], 3)
        self.assertEqual(c.lookup([9, 9, 9, 4])[0], 3)
        # Re-inserting identical prefix replaces rather than duplicates.
        c.insert(*entry_args([1, 2, 3], 90))
        st = c.stats()
        self.assertEqual(st["entries"], 2)
        self.assertEqual(st["evictions"], 1)
        self.assertEqual(st["stored"], 4)

    def test_skip_and_min_tokens(self):
        c = PrefixCache(budget_mb=1, min_tokens=4)
        c.insert(*entry_args([1, 2, 3], 10))
        self.assertEqual(c.stats()["skipped"], 1)
        c.budget_bytes = 50
        c.insert(*entry_args([1, 2, 3, 4], 100))
        self.assertEqual(c.stats()["skipped"], 2)
        self.assertEqual(c.stats()["entries"], 0)

    def test_stats_hit_miss_reused(self):
        c = PrefixCache(budget_mb=1, min_tokens=1)
        self.assertEqual(c.lookup([1, 2, 3])[0], 0)
        c.insert(*entry_args([1, 2, 3], 10))
        self.assertEqual(c.lookup([1, 2, 3, 4])[0], 3)
        st = c.stats()
        self.assertEqual((st["hits"], st["misses"], st["reused_tokens"]), (1, 1, 3))
        self.assertAlmostEqual(st["hit_rate"], 0.5)

    def test_image_hash_prefix_matching(self):
        c = PrefixCache(budget_mb=1, min_tokens=1)
        c.insert(*entry_args([1, 2, 3], 10), image_hashes=("imgA",))
        self.assertEqual(
            c.lookup([1, 2, 3, 4], image_hashes=("imgA", "imgB"))[0], 3)
        self.assertEqual(c.lookup([1, 2, 3, 4], image_hashes=("imgB",))[0], 0)
        self.assertEqual(c.lookup([1, 2, 3, 4], image_hashes=())[0], 0)
        # Same token ids with a different image must not collide.
        c.insert(*entry_args([1, 2, 3], 10), image_hashes=("imgB",))
        self.assertEqual(c.lookup([1, 2, 3], image_hashes=("imgB",))[0], 3)
        self.assertEqual(c.lookup([1, 2, 3], image_hashes=("imgA",))[0], 3)
        self.assertEqual(c.stats()["image_entries"], 2)
        # A text-only prefix can be reused by a later image prompt.
        c.insert(*entry_args([5, 6, 7], 10))
        self.assertEqual(
            c.lookup([5, 6, 7, 8], image_hashes=("imgC",))[0], 3)

    def test_require_mtp(self):
        c = PrefixCache(budget_mb=1, min_tokens=1)
        c.insert(*entry_args([1, 2, 3], 10), mtp=None, has_mtp=False)
        self.assertEqual(c.lookup([1, 2, 3], require_mtp=True)[0], 0)
        self.assertEqual(c.lookup([1, 2, 3], require_mtp=False)[0], 3)
        c.insert(*entry_args([1, 2, 3], 10), mtp={"k": 1}, has_mtp=True)
        self.assertEqual(c.lookup([1, 2, 3], require_mtp=True)[0], 3)
        self.assertEqual(c.stats()["mtp_entries"], 1)


if __name__ == "__main__":
    unittest.main()
