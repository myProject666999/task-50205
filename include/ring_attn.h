/*
 * ring_attn.h — ring-attention block computations that are exactly
 * decomposable: any split of the key/value axis into per-card blocks yields
 * the same result as computing the whole row in one shot.
 *
 * Overall picture
 * ---------------
 * A sequence of length n is spread over cards: card b owns a contiguous slice
 * of *queries* and a (possibly different) contiguous slice of *keys/values*.
 * Every card receives every other card's key/value block in a ring, and after
 * receiving block j it can compute the attention of its local queries against
 * that block alone.  Those partial results are later combined into the full
 * row.  This header exposes exactly two forward stages:
 *
 *   block_local_forward()  — queries x one kv block -> per-row partial output
 *                            and per-row "local log-sum-exp" (the log of the
 *                            sum of exponentials of the scores that were
 *                            visible inside that block);
 *   ForwardMerger / merge_forward()
 *                          — combines any number of such partial results into
 *                            the exact full-row output.
 *
 * The decomposition used is exact, not approximate.  If block b sees the
 * score s_ij = q_i . k_j / sqrt(128) for its positions j, define
 *
 *     m_b  = max_{j visible in b} s_ij              (or -inf)
 *     Z_b  = sum_{j visible in b} exp(s_ij - m_b)   (or 0)
 *     o_b  = (sum_{j visible in b} exp(s_ij - m_b) v_j) / Z_b
 *     L_b  = m_b + log Z_b                          (= local log-sum-exp)
 *
 * and the merged row is
 *
 *     L      = log sum_b exp(L_b)
 *     out    = sum_b exp(L_b - L) * o_b .
 *
 * Because sum_b Z_b exp(m_b) = sum over *all* visible positions of the
 * exponentials, L is exactly the full log-sum-exp and out is exactly the
 * softmax-weighted average of all visible values; the block boundaries,
 * block sizes, block counts and block arrival order cancel identically
 * (up to floating-point rounding, which is bounded far below the required
 * tolerances — see README.md).
 *
 * Attention definition (identical to the public scaled-dot-product form)
 * ----------------------------------------------------------------------
 * For query row i (absolute position qi = q_first + i, 0 <= qi < n) and
 * query head h:
 *
 *     s_ij = <q_i[h], k_j[head_map[h]]> / sqrt(128)
 *     visible(i, j)  <=>  kv_first + j <= qi         (causal, diagonal
 *                                            included: query i sees key i)
 *                          AND kv_valid[j]           (no padding positions)
 *                          AND q_valid[i]
 *     lse_i[h] = log sum_{j visible} exp(s_ij)
 *     out_i[h] = sum_{j visible} exp(s_ij - lse_i[h]) v_j[head_map[h]]
 *
 * If no position is visible to a row, its output is 0 and its lse is -inf
 * (never NaN).  A padding query row contributes no output: it is written as
 * out = 0, lse = -inf, and it is ignored by the backward pass.
 * Padding key/value positions are never visible and receive zero gradient.
 *
 * Data layout
 * ------------
 *   q       [total_q_rows][32][128]  bf16
 *   k, v    [total_kv_rows][8][128]  bf16
 *   out     [total_q_rows][32][128]  f32
 *   lse     [total_q_rows][32]       f32
 *
 * total_q_rows must be >= every q_offset + q_rows; likewise for kv.  A batch
 * holds at most 64 sequences; a sequence may hold any number of rows (the
 * per-call total number of local query rows is not limited by this header —
 * the 8192-per-card figure in the task statement is a deployment size).
 * Sequence/block boundaries need not align with the 128-element head width:
 * every row is independent.
 *
 * Threading
 * ---------
 * Every function takes `nthreads`:
 *    0  — use the hardware concurrency reported for this process;
 *    1  — run entirely on the calling thread (no worker threads are created
 *         at all; this is the mode to use when 16 inference requests share
 *         the process, one caller thread each);
 *    >1 — use at most that many worker threads from a process-wide pool.
 * The number of threads never changes the numerical result: each output row
 * is produced by one thread in a fixed order.
 *
 * Determinism / arrival order
 * ----------------------------
 * ForwardMerger folds blocks in ascending block-id order.  Its result
 * therefore depends only on *which* blocks have arrived, never on the order
 * in which they arrived; two snapshots taken over the same set of blocks are
 * bitwise identical, and a repeated call on identical input is bitwise
 * identical.  A missing block simply means the row is the exact attention
 * over the positions that have arrived so far; when the last block lands the
 * result equals the unblocked reference.
 *
 * All arithmetic in the combining steps is carried out in double precision;
 * the only f32 rounding is the storage of each block's own partial result and
 * the final store.  See README.md for the error analysis.
 */

#ifndef RING_ATTN_H
#define RING_ATTN_H

#include <cstddef>
#include <cstdint>

namespace ringattn {

constexpr int kNumQHeads = 32;
constexpr int kNumKvHeads = 8;
constexpr int kHeadDim = 128;
constexpr int kGroupSize = kNumQHeads / kNumKvHeads;  // 4 q heads : 1 kv head
constexpr int kMaxSeqs = 64;
constexpr int kMaxBlockId = 4096;  // upper bound on ring blocks per merge

using bf16_t = std::uint16_t;

/*
 * Geometry of one sequence inside one call.
 *
 *   q_rows    number of local query rows owned by this card for this seq
 *   kv_rows   number of key/value positions in the local kv block
 *   q_first   absolute position of local query row 0 (>= 0).  Query row i
 *             has absolute position q_first + i.
 *   kv_first  absolute position of local kv position 0 (>= 0).  Kv position
 *             j has absolute position kv_first + j.
 *   q_offset  index of query row 0 inside the q/out/lse arrays
 *   kv_offset index of kv position 0 inside the k/v arrays
 *   q_valid   NULL, or q_rows bytes (0 = padding row: no output, no gradient)
 *   kv_valid  NULL, or kv_rows bytes (0 = padding position: never visible)
 *
 * The caller guarantees q_first + q_rows <= kv_first + kv_rows <= n, i.e. a
 * query never reaches past the end of the sequence.  Positions with absolute
 * index >= n must be marked invalid through kv_valid (or equivalently lie
 * beyond every query's causal range); the library itself never assumes n.
 */
struct SeqMeta {
    std::int32_t q_rows = 0;
    std::int32_t kv_rows = 0;
    std::int32_t q_first = 0;
    std::int32_t kv_first = 0;
    std::int32_t q_offset = 0;
    std::int32_t kv_offset = 0;
    const std::uint8_t* q_valid = nullptr;
    const std::uint8_t* kv_valid = nullptr;
};

/*
 * Batched geometry.  total_q_rows / total_kv_rows are the extents of the
 * q/out/lse and k/v arrays; when left at 0 they are derived from the seqs.
 */
struct BatchMeta {
    std::int32_t num_seqs = 0;
    const SeqMeta* seqs = nullptr;
    std::int64_t total_q_rows = 0;
    std::int64_t total_kv_rows = 0;
};

/*
 * Query-head -> key/value-head mapping (grouped-query attention).  The default
 * is the grouping convention q head h reads kv head h / 4; pass a different
 * map when the checkpoint uses another convention.  head_map[h] must be in
 * [0, kNumKvHeads).
 */
struct HeadMap {
    std::int32_t q_to_kv[kNumQHeads];

    HeadMap() {
        for (int h = 0; h < kNumQHeads; ++h) q_to_kv[h] = h / kGroupSize;
    }
    explicit HeadMap(const std::int32_t* map) {
        for (int h = 0; h < kNumQHeads; ++h) q_to_kv[h] = map[h];
    }
};

/*
 * Stage 1 (forward): attention of the local query block against one
 * key/value block.
 *
 * For every (query row, q head) this writes the partial, *locally normalized*
 * output o_b (a convex combination of the visible v vectors, so no intermediate
 * blow-up) and the local log-sum-exp L_b into out/lse.  Rows with no visible
 * position get out = 0, lse = -inf.  Padding rows get out = 0, lse = -inf.
 * Inputs are read-only; out/lse need not be initialized.
 *
 * Thread count never changes the numerical result: each (row, head) is
 * produced by one thread in a fixed loop order.
 */
void block_local_forward(const BatchMeta& batch,
                         const bf16_t* q, const bf16_t* k, const bf16_t* v,
                         float* out, float* lse,
                         int nthreads,
                         const HeadMap* head_map = nullptr);

/*
 * A block's contribution as handed to the merger.  out is [rows][32][128] f32,
 * lse is [rows][32] f32, rows is the flat query-row count used by the merger
 * (not per sequence).  The buffers must stay alive and unchanged until the
 * merger is destroyed; no copy is made.
 */
struct MergeBlock {
    const float* out = nullptr;
    const float* lse = nullptr;
};

/*
 * Stage 2 (forward), one-shot form: exact combination of `num_blocks`
 * contributions covering the same `rows` query rows.
 *
 * All blocks must be supplied up front (blocks with no arrived data can be
 * passed as {nullptr, nullptr}, which is equivalent to lse = -inf).  The
 * result is independent of the order in which the blocks are listed only
 * insofar as the array order defines block ids; blocks are folded by id.
 */
void merge_forward(std::int64_t rows, std::int32_t num_blocks,
                   const MergeBlock* blocks,
                   float* out, float* lse, int nthreads);

/*
 * Stage 2 (forward), streaming form used by the ring: blocks arrive one at a
 * time and any prefix must already produce a usable (partial) answer.
 *
 * Thread safety: add_block() may be called concurrently from any threads;
 * snapshot()/finalize() may run concurrently with add_block() and always
 * observe a consistent set of blocks.  A duplicate block id is ignored (first
 * arrival wins) and add_block returns false.  `rows` is the total number of
 * flat [row][head] combinations (each with 128 values).
 *
 *   snapshot(out, lse)  — the exact attention over every block that has
 *                          arrived so far.  A partial answer is the exact
 *                          result restricted to the arrived positions (never
 *                          a stale or pending-lock artifact); when the last
 *                          block arrives it equals the unblocked result.
 *                          Depends only on *which* blocks arrived, never on
 *                          their arrival order; bitwise reproducible.
 *   finalize(out, lse)  — same, but returns false and leaves the buffers
 *                          untouched unless every block has arrived.
 *
 * Both write rows*32*128 floats to out and rows*32 to lse.
 */
class ForwardMerger {
public:
    ForwardMerger(std::int64_t rows, std::int32_t num_blocks);
    ~ForwardMerger();
    ForwardMerger(const ForwardMerger&) = delete;
    ForwardMerger& operator=(const ForwardMerger&) = delete;

    bool add_block(std::int32_t block_id, const float* out, const float* lse);
    bool has_block(std::int32_t block_id) const;
    std::int64_t missing_blocks() const;
    std::int64_t rows() const;
    std::int32_t num_blocks() const;

    void snapshot(float* out, float* lse, int nthreads) const;
    bool finalize(float* out, float* lse, int nthreads) const;

private:
    struct Impl;
    Impl* impl_;
};

/*
 * Backward.
 *
 * With O_i = sum_j p_ij v_j, p_ij = exp(s_ij - lse_i), the usual identities
 * (dS_ij = p_ij (dP_ij - D_i), D_i = <dO_i, O_i>, dP_ij = <dO_i, v_j>) give
 *
 *   dV_j = sum_i p_ij dO_i
 *   dK_j = sum_i dS_ij q_i / sqrt(128)
 *   dQ_i = sum_j dS_ij k_j / sqrt(128)
 *
 * All three are sums over a disjoint axis (k/v positions for dQ, query rows
 * for dK/dV), so a block only ever computes its local partial sum and the
 * merge stage adds the partials in a fixed order.  The global lse and the
 * row scalar D_i are produced by the forward stage; row_dot() below computes
 * D_i from the final output and dO.
 *
 * Stage 1 (backward): partial gradients from the local query block against
 * one key/value block.  Requires the *global* lse_i[h] of every local row
 * (the forward merge output) and D_i[h]; those two, together with d_out, are
 * indexed by the *global* row (q_offset + local row), matching the forward
 * buffers.  dq is a compact partial for the local query block only
 * ([q_rows][32][128], local row 0 first); dk and dv are compact partials for
 * the local kv block only ([kv_rows][8][128], local position 0 first).
 * Buffers are overwritten, not accumulated.  Because each partial covers a
 * disjoint slice of queries or positions, summing them with
 * merge_accumulate() yields the same gradient as the unblocked pass.
 *
 * Stage 2 (backward): merge_accumulate() sums same-shaped partials in
 * ascending array order (block id order), so the result is independent of
 * arrival/thread scheduling.
 */
void row_dot(const float* d_out, const float* out, std::int64_t rows,
             float* d_row_sum, int nthreads);

void block_local_backward(const BatchMeta& batch,
                          const bf16_t* q, const bf16_t* k, const bf16_t* v,
                          const float* d_out,
                          const float* lse, const float* d_row_sum,
                          float* dq, float* dk, float* dv,
                          int nthreads,
                          const HeadMap* head_map = nullptr);

/*
 * total[i][e] = sum_b parts[b][i][e] over the `rows` rows and `elems_per_row`
 * floats per row (32*128 for dQ, 8*128 for dK/dV).  Folding order is the
 * array order, i.e. caller-defined block ids.
 */
void merge_accumulate(std::int64_t rows, std::int32_t num_blocks,
                      const float* const* parts, std::int32_t elems_per_row,
                      float* total, int nthreads);

/* Number of worker threads nthreads == 0 resolves to on this machine. */
int default_threads();

/* "1.0.0" */
const char* version();

}  // namespace ringattn

#endif  // RING_ATTN_H
