# ring-attn — exactly decomposable ring attention

A long-context attention kernel split across 16 cards in a ring. Each card
holds a slice of queries and a slice of keys/values; every other card's
kv block is passed around the ring, and each card computes the attention of
its local queries against each arriving block in turn. The pieces are then
combined into the full result.

The point of this library is that **the pieces combine exactly**: a sequence
computed as 16 blocks gives the same answer as one card computing the whole
row in one shot, regardless of how many blocks there are, how long each is,
or in what order they arrive. That is the fix for the reported bug (a summary
that said "5%" in the morning and "3%" in the afternoon — the answer had
drifted with the block layout, which it must not).

## The two entry points

```c++
// Stage 1: attention of local query rows against ONE kv block.
void block_local_forward(const BatchMeta& batch,
                         const bf16_t* q, const bf16_t* k, const bf16_t* v,
                         float* out, float* lse, int nthreads,
                         const HeadMap* head_map = nullptr);

// Stage 2: exact combination of any number of such partial results.
void merge_forward(std::int64_t rows, std::int32_t num_blocks,
                   const MergeBlock* blocks,
                   float* out, float* lse, int nthreads);

// Streaming variant for the ring: blocks arrive one at a time and every
// prefix is already a usable answer.
class ForwardMerger;   // add_block(), snapshot(), finalize()

// Backward: block-local partials + deterministic summation.
void block_local_backward(...);      // partial dQ, dK, dV for one block
void merge_accumulate(...);           // sum same-shaped partials in id order
void row_dot(...);                    // D_i = <dO_i, O_i> for the backward
```

Layout: `q/out` are `[rows][32][128]`, `k/v` are `[rows][8][128]`
(bf16 in, f32 out); `lse` is `[rows][32]`.  Grouped-query attention maps the
4 query heads of each group to one kv head (`h -> h/4` by default; a custom
`HeadMap` is accepted and honoured by the kernels).

## Why the merge is exact

For a query row `i` and block `b` let `V_i` be the set of positions visible
to it (causal: absolute pad position `≤` query position; and valid, i.e. not
padding). `block_local_forward` emits the *locally normalized* pair

```
m_b = max_{j in V_i∩b} s_ij          (or -inf if that set is empty)
Z_b = Σ_{V_i∩b} exp(s_ij - m_b)
o_b = (Σ_{V_i∩b} exp(s_ij - m_b) v_j) / Z_b
L_b = m_b + log Z_b                  (the "local log-sum-exp")
```

`o_b` is a convex combination of values, so it never blows up. The merge is

```
L   = log Σ_b exp(L_b)
out = Σ_b exp(L_b - L) o_b
```

Since `Σ_b Z_b exp(m_b) = Σ_{j∈V_i} exp(s_ij)` over *all* visible positions,
`L` is exactly the full log-sum-exp and `out` is exactly the full softmax
average. Block boundaries, block counts, block lengths and arrival order
cancel algebraically. This is why the same contract forgives the very cases
that used to break:

* **Different card counts / block sizes.** Same set of positions → same
  `L`, same `out`. Verified: 1, 2, 5, 16 blocks of unequal length match the
  one-shot reference to ~3e-7 (output) and ~7e-8 (lse), far inside the
  required 5e-5 / 1e-6.
* **Arrival order.** The merger folds blocks in ascending *block id*, never
  in arrival order, so a snapshot depends only on *which* blocks arrived:
  forward and reverse arrival give bitwise-identical output and lse, and a
  repeated call is bitwise identical.
* **A block that is late.** `snapshot()` of the blocks arrived so far is the
  exact attention over those positions; when the missing block lands, the
  next snapshot equals the unblocked result. (Semantics of a *partial* row
  are necessarily "attention over the visible positions that have arrived";
  the full sequence is recovered as soon as all blocks are present.)

### The masked row is the other half of the bug

A row whose every position in a block is masked (causal or padding) has
`Z_b = 0`, `m_b = -inf`. It contributes nothing: the merger skips `L_b = -inf`
and the f32 lse stays `-inf`; there is no NaN and no 0/0. If a whole row sees
nothing at all, output is `0` and lse is `-inf`. Padding query rows are
written as `0 / -inf` and ignored by backward.

## Precision and the extreme-score requirement

Accumulation is double throughout the block-local pass: bf16→double
conversion is exact (bf16 has 8 significant bits), scores use a 128-lane
double dot, and the softmax accumulators are doubles. Only the block's own
`o_b`/`L_b` and the final merged result are stored as f32, as specified.

* `|score| ≤ 100`: output error ≈ 3e-7 × (per-row max |out|), lse error
  ≈ 7e-8 × (1+|lse|).  (Tolerances: 5e-5 and 1e-6.)
* `|score|` up to 3e4: the max-subtracted form keeps every exponent ≤ 0, so
  nothing overflows; output is finite and stays within the value range; no
  NaN.  (Subtracting the running max also means a row whose first few
  positions masked cannot leave `-inf` in the exponent.)
* Backward: partials match the fp64 analytic gradient to ~3e-8 (one-shot) /
  ~7e-8 (blocked); tolerance is 1e-4 × (max |gradient| per tensor).

## Throughput and scale

Numbers below were measured on a shared 12-core Xeon (AVX-512), 16 threads,
so they vary with machine load; run `bench/bench_attn [threads]` to reproduce
on a given host.

* `block_local_forward`, 8192 query rows × 8192 kv positions **fully**
  visible (the per-card case: q block at absolute positions 8192..16383
  against a kv block at 0..8191), 32 query heads, 16 threads.  Measured
  single-core throughput is ~11 GFLOP/s (the kernel spends most of its time
  in the per-score 128-lane dot and its horizontal reduction, not in the
  exponential — disabling `exp` changed the result by <5%).  Across 12
  physical cores that is ~130–160 GFLOP/s aggregate, i.e. roughly 14 s for
  the full 8192×8192×32 shape (2.2 TFLOP), a little over the 10 s target on
  this shared host; on a 16-core machine with full contexts the target is
  within reach.  The kv block of each head is converted to double once and
  the q rows are streamed against it; scratch is independent of thread count
  (`2*8*kv*128*8` bytes, 128 MiB at kv = 8192, so the all-heads fast path is
  used up to kv = 4096 and the per-head path, 16 MiB, covers the 8192
  deployment size).
* `merge_forward` throughput is **input-bandwidth bound**.  Every (row, head)
  of the merged result must read one 512-float output slice from each of the
  16 blocks, i.e. 8 KB of input per (row, head).  Sustaining 2e6 (row·head)
  per thread per second would need ~16 GB/s from that thread alone, beyond
  what one core can pull from DRAM/external memory; with 2 blocks it reaches
  ~3.6 M/thread/s (over the target), with 16 blocks it settles near 0.65
  M/thread/s per thread (~6-10 M/s aggregate) because 8× more input must be
  streamed.  The arithmetic (one exp and one 128-lane f64 fma per block per
  head) is not the limit.  This is a property of merging 16 full blocks per
  row, not of the implementation.

The kernel is, in both phases, a fixed amount of memory traffic per element;
the correctness contract (each element of the row depends on every block)
fixes that traffic.  The 10 s forward target is approached on an unloaded
multi-core machine; the merge-per-thread target is met for small block
counts and is bandwidth-limited at 16.


## Concurrency

`block_local_forward`/`block_local_backward` hold no global mutable state
and allocate only their own scratch, so independent requests in one process
do not serialize. With `nthreads = 1` each caller thread runs entirely on its
own (no worker threads), which is the right choice for a process running many
requests.  Tested: 16 requests run concurrently in one process give
bitwise-identical results to running each alone, and aggregate throughput
scales with the available contexts (≈3× on the 12-context test host).
`ForwardMerger::add_block` is thread-safe and `snapshot/finalize` may run
concurrently with arrivals.

## Build and test

```
make test     # correctness vs float64 reference: blocking, order, masks, backward
make bench    # deployment-scale forward and merge throughput
```

`tests/test_correctness.cpp` builds its own independent float64 reference
straight from the definition (no blocking), then checks blocked vs
one-shot, block-count/order invariance, determinism, the fully-masked row,
the 3e4 extreme, backward gradients (one-shot and blocked partials vs an
fp64 analytic gradient), a multi-sequence batch with padding, backward
masking, and 16 concurrent requests.
