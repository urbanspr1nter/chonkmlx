# Unified paged KV/indexer pool

The engine previously gave every request a dense `Session` sized to its
requested context and stored prefix-cache snapshots as full copied KV tensors.
With two long agentic streams this duplicated multi-GB state, and a small
prefix budget thrashed whole snapshots so a cache miss re-prefilled the entire
context.

The serving path now uses a **unified paged pool** shared by active sequences
and cached prompt prefixes (`chonkmlx/paged_kv.py`):

- **Pages**: `PAGE_SIZE=2048` tokens. Each physical page holds every DSA layer
  (`k`, `v`, `idx_k`) and, when MTP is enabled, an MTP slot. Target slots have
  K/V dim 256 and indexer dim 128; a page is ~20 MiB (target) or ~23.6 MiB
  (with MTP).
- **Page tables**: each `Session` owns a logical-page → physical-page map. All
  DSA layers of a sequence (and its MTP cache) use the same table.
- **Shared prefixes**: `PagedPrefixCache` entries store page ids, GDP state
  references and `last_hidden` instead of copying KV. Retaining a prefix or
  restoring it merely increments page refcounts.
- **Copy-on-write**: appending tokens inside a shared partial page copies that
  page once for the active sequence and leaves the cached prefix immutable.
  Full-page prefixes are never copied.
- **Eviction**: the pool is a single capacity bound. LRU prefix entries are
  evicted via a pool callback only when a new page is needed; active sessions
  pin their pages through refcounts.
- **Decode**: a paged Metal indexer kernel (`dsa_indexer_keys_paged`) scores
  keys directly through the page table, and sparse attention gathers K/V by
  translating logical indices to physical rows. Short contexts (≤2048 tokens)
  read their single page directly.
- **Prefill**: exact prefill materializes the per-layer indexer prefix once per
  chunk for the existing matmul/top-k path; grouped approximate prefill scores
  up to 4 representative queries against paged keys in one Metal kernel.

## How it works

### Page layout and size

Each token needs, across the 8 DSA layers, a 256-wide BF16 K row, a 256-wide
BF16 V row and a 128-wide BF16 indexer-key row:

```
per token, target slots: 8 * (256 + 256 + 128) * 2 = 10,240 bytes
plus MTP slot:           1 * (256 + 256 + 128) * 2 =  1,280 bytes
```

With `PAGE_SIZE = 2048`, one physical page is ~20 MiB (target only) or ~23.6
MiB (with MTP). A physical page contains every DSA layer plus the MTP slot for
2,048 consecutive logical positions, so all layers share one page table.

### Page table arithmetic

A `PageTable` is a list of physical page ids indexed by logical page. Writing
token position `pos` maps as:

```
logical_page = pos // 2048
offset       = pos % 2048
phys_page    = page_table[logical_page]
pool_row     = phys_page * 2048 + offset
```

Prefill allocates pages as tokens arrive; decode appends into the tail page and
allocates a fresh page at each 2,048-token boundary.

### Prefix sharing and copy-on-write

A cached prefix stores page ids, GDP state references, `last_hidden` and the
prefix token ids — no KV copy. On a hit:

1. match the longest cached prompt token prefix;
2. restore the GDP/hidden state;
3. attach the entry's page ids to the new session page table (incrementing
   refcounts);
4. prefill only the suffix.

Example: a 4,500-token prompt `A` has pages `[p3, p7, p9]` (`p9` partial).
A follow-up `B = A + 20 tokens` attaches `[p3, p7, p9]`; `p3`/`p7` are full and
stay shared read-only, while writing into partial `p9` triggers one
copy-on-write to `p11`. Snapshot `A` remains `[p3, p7, p9]`; snapshot `B` is
`[p3, p7, p11]`. Full pages are shared by reference across the whole turn chain.

A page is copied before writing only when its refcount is greater than one.
When the refcount is one, the active session writes directly.

### Eviction

The page pool is the single physical KV bound. When `alloc_page()` has no
free page it calls the prefix cache's LRU eviction callback, which drops an
entry and releases its page references. Pages still referenced by active
sessions stay alive until the session finishes; when the last reference goes
away the page returns to the free list.

Prefix entries also retain GDP recurrent/conv state arrays, `last_hidden`, and
a token-id array outside the pool (~13.5 MiB per entry at TP2). `PagedPrefixCache`
tracks those as `metadata_used_mb` and evicts LRU entries independently when
the metadata budget (`metadata_budget_mb`, planned as `prefix_metadata_mb`) is
exceeded, so high prefix-hit workloads cannot accumulate unbounded memory
outside the pool.

### In-place pool writes

Pool tensors are large flat arrays (a 42 GB pool with 9 slots gives multi-GB
per-layer tensors). MLX `slice_update` on a flat pool tensor followed by reads
from the same tensor makes MLX materialize a full copy of that tensor in the
decode graph. With batched decode writing multiple rows into the same tensor,
that became a full-pool copy per token (~7 s for 66 tokens at 42 GB).

Pool writes now use a custom Metal kernel (`pool_write_rows` in
`kernels.py`) that writes scattered physical rows directly into the pool
buffers. A tiny dependency token from the write kernel is chained into the next
query/indexer computation so the write is ordered before pool reads without a
synchronizing `mx.eval`. Copy-on-write page copies also use an in-place Metal
copy kernel (`pool_copy_page`). This keeps the single flat pool layout needed
by the paged indexer kernel while avoiding whole-tensor copies.

Measured effect (TP2, cached 4k prefix, 66 decode tokens, 42 GB pool):
- batched c=2 stochastic: `~7.6 s` (17 tok/s aggregate) → `~0.61 s` (218 tok/s)
- batched c=2 greedy+MTP: `7.4 s` → `~0.57 s` (231 tok/s)
- single c=1 stochastic: `~0.50 s` (133 tok/s)

The server access log now reports `prefill_ms`, `decode_ms` and
`decode_tok_s` separately so decode throughput is no longer mixed with prompt
prefill wall time.

### Long-context decode follow-ups

- Removed the redundant `mx.sort` after cooperative top-k in T=1 and grouped
  prefill paths (attention is order-independent over selected keys).
- Replaced paired `mx.take` K/V gathers with a single `pool_gather_kv` Metal
  kernel that resolves `page_table[idx]` and emits dense K/V together.
- Fixed the MTP adaptive draft-depth controller: it previously collapsed to
  depth 1 permanently after transient rejection because deeper position
  estimates were never updated. It now keeps per-depth acceptance estimates
  and probes full depth periodically with exponential backoff on failed probes.
  Note: an experimental one-token no-speculation fallback for low EMA acceptance
  was removed after it caused a real-world pelican decode regression (many
  target-only rounds despite profitable depth-1 speculation); both direct
  engine and scheduler now always speculate at least depth 1.
  At long context with real prompts, 64-token cached decodes at 260k tokens
  measured ~115 tok/s steady for greedy MTP, stochastic no-MTP and stochastic
  MTP (vs ~38–60 tok/s in the stuck-controller eval tail); at 65k, stochastic
  MTP reached ~166 tok/s vs ~121 tok/s no-MTP.
- Multi-token sparse verify optimization: paged T=2..4 exact decode (MTP
  verification / short multi-token loops) previously materialized the dense
  `idx_k` range, ran a dense query matmul and `argpartition` over the full
  prefix per query. New `dsa_indexer_keys_paged_multi` Metal kernel scans the
  paged indexer keys once for all T causal queries (per-query sentinel masking),
  and cooperative top-k now accepts stride/offset template args to select from
  the interleaved score buffer without copying. Active for paged T=2..4 when
  `pos >= 2*index_topk`; falls back to dense path otherwise (disable with
  `CHONKMLX_DSA_MULTI=0`). At 262k context single-node full forward body:
  T1 8.90ms; T2 **13.08→10.79ms** (-17.5%); T3 **15.75→13.14ms** (-16.6%);
  T4 **16.95→14.99ms** (-11.6%); T4 per-token 4.24→3.75ms. Hidden diff vs old
  path max ~0.008, top-2048 overlap 2047–2048/2048. Tests:
  `tests.test_paged_kv_mlx` multi-query parity/causal test and
  `tests.test_prefix_cache_mlx` model-branch parity test.
- `long_context_batched_decode_bench.py`: populate paged idx via in-place
  `write_pool_rows` (old slice writes were extremely slow in setup), warm up 32
  decode tokens and read one scalar per token before timing so short TP2 runs
  reflect steady server-like decode (no sync made TP2 appear variable/faster).
  TP2 262k decode8 now: single **126.2 tok/s**, B2 **108.2/stream (216.4 agg)**.
- TP2 long-context benchmark (`long_context_batched_decode_bench`, decode 8):
  context 262k gives ~125 tok/s single, ~108 tok/s/stream (216 tok/s aggregate)
  for B=2; DSA total accounts for ~2.7 ms of a ~9.8 ms single-node step
  (no-indexer ablation ~1.4 ms, gather ablation ~1.5 ms before fusion).
  Remaining gap: 100 serialized TP all-reduces (~0.66 ms) and residual paged
  indexer / sparse-attention cost at large context.

### Model access

- **Dense context (`L <= 2048`)**: the whole prefix fits in logical page 0; the
  model slices that one physical page directly.
- **Sparse decode (T=1)**: the paged Metal indexer kernel
  (`dsa_indexer_keys_paged`) maps each logical key row through the page table
  to score the flat indexer pool; the cooperative radix top-k returns the
  selected logical indices. Attention translates those indices to physical
  rows (`page_table[idx >> 11] * 2048 + (idx & 2047)`) and gathers K/V from
  the flat pool with `mx.take`, then runs SDPA.
- **Grouped approximate prefill**: up to `R=4` representative queries score
  paged indexer keys in one kernel (`NR=4`), taking the elementwise max across
  representatives before top-k; local group keys are read from their pages.
- **Exact sparse prefill (T>1)**: temporarily materializes one layer's dense
  `idx_k` prefix for the existing matmul/argpartition path; K/V attention still
  gathers through the page table.
- **GDP**: recurrent/conv state is fixed-size per sequence (~14 MiB total) and
  stays dense inside the `Session`; prefix snapshots keep references to it.

## Memory budget

The server constructs one pool for both live and cached KV. The configured
`max_kv_mb + prefix_cache_mb` is the pool byte capacity (for example the hot
server config requests `24000 + 18000`), and a separate metadata cap
(`prefix_metadata_mb`, default 15% of the effective pool budget) bounds GDP /
conv-state snapshots and token arrays retained by prefix entries. On a 9-slot
(MTP) pool, 42 GB is 1,866 pages ≈ 3.82M tokens of live+cached KV.

`PagedPrefixCache` charges each **unique physical page referenced by cached
entries once** (not once per entry, since entries share page refs) against the
page budget, and bills each entry's snapshot metadata against the metadata
budget. Both budgets participate in LRU eviction; `/health` reports
`page_used_mb`, `metadata_used_mb`, `used_mb`, and the corresponding budgets.

The memory planner (`chonkmlx/memory.py`) reads MLX's
`max_recommended_working_set_size` and keeps planned active memory (base model
+ vision reserve + pool + metadata) below 85% of MLX's allocator GC limit
(`0.95 * recommendedMaxWorkingSetSize`). Explicit `max_kv_mb` /
`prefix_cache_mb` requests that exceed this cap are scaled down with a warning
so the buffer-cache GC cliff is not triggered; `prefix_cache_mb=0` still
disables the prefix cache and `max_kv_mb` still bounds admission estimates.
If `Engine` is used directly without an explicit budget it sizes the pool from
`max_model_len` and the available-memory plan.

## Validation

- MLX scheduler suites: prefix-cache (2), hardening (8), MTP (7) all pass.
- Token parity vs legacy dense session: short, sparse 3,000-token exact
  prefill, and 4,500-token grouped-approximate prefill all produce identical
  greedy tokens; 8k-context paged single-node decode is ~114 tok/s vs ~118
  dense (~3% overhead).
- Server prefix-cache test: 4,016-token prompt stored, two concurrent 4,022-token
  follow-ups hit `cached_tokens=4016`, share the completed page, COW their last
  page, and match the no-cache token outputs. Subsequent cached suffix turns
  complete in 0.1–0.3s.
- Pool operational check: 42 GB pool starts with the TP2 server in ~6s; live
  hits show shared pages and no evictions at small concurrency.
- Memory-leak regression: 641 retained GDP snapshots accounted 8.48 GiB
  metadata with only one shared physical page; metadata accounting now evicts
  entries and the planner caps pool+metadata below the MLX working-set limit.

## Known limits / next tuning

- `PAGE_SIZE=2048` is coarse for short contexts (a 300-token prompt occupies a
  full page) and partial-page COW copies a whole page; smaller pages or a
  separate small probe/dense segment would improve small-request memory.
- GDP recurrent/conv states stay per-session (fixed ~14 MB total, not token
  scaled) rather than paged.
- Exact sparse prefill with T>1 still materializes one layer's indexer prefix
  dense for the matmul/top-k path; decode and grouped approximate prefill are
  fully paged.
- MTP is allocated a slot in every page when enabled, a small capacity tax for
  target-only traffic. The scheduler fills the MTP cache during every prompt
  prefill (solo or concurrent), so prefix snapshots are MTP-capable and a later
  solo MTP turn can reuse them. If an older/target-only snapshot has no MTP
  cache, lookup falls back to restoring the target KV snapshot and disables
  MTP for that request instead of re-prefilling the whole prompt.
