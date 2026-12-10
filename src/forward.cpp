// Forward: block-local attention and the exact block merger.
//
// block_local_forward() computes, for every local query row and every query
// head, the attention of that row against one kv block:
//
//     m = max_j s_ij,  Z = sum_j exp(s_ij - m),
//     o = (sum_j exp(s_ij - m) v_j) / Z,  L = m + log Z
//
// (omitting padding positions and positions after the causal diagonal).
//
// merge_forward() / ForwardMerger combine any number of such (o, L) pairs
// exactly: L_full = log sum_b exp(L_b), out_full = sum_b exp(L_b-L_full) o_b.
// Because sum_b Z_b exp(m_b) is the sum of exponentials over every visible
// position, this is exactly the unblocked result; block count, block size and
// arrival order cancel identically (up to rounding, bounded far below the
// required tolerances).
//
// Work decomposition and memory:
//   * the kv block of one (sequence, kv head) is converted to double once
//     (2 * kv_rows * 128 doubles = at most 16.8 MB for the 8192-row
//     deployment size) and shared by all query rows of that sequence;
//   * parallelism is over query rows within that (sequence, kv head) phase,
//     so there is no per-thread scratch: total temporary space is a single
//     such buffer per sequence being processed, independent of thread count;
//   * each (row, head) is computed by exactly one thread in a fixed loop
//     order, so results are bitwise independent of thread count.
#include "ring_attn.h"

#include "internal.h"

#include <algorithm>
#include <cstring>
#include <mutex>
#include <vector>

namespace ringattn {
namespace {

struct RowIndex {
    std::int32_t seq;
    std::int32_t row;
};

struct Plan {
    std::vector<std::int64_t> kv_rows;
    std::vector<std::int64_t> kv_first;
    std::vector<std::int64_t> q_first;
    std::vector<std::int64_t> q_offset;
    std::vector<std::int64_t> kv_offset;
    std::vector<std::int32_t> nq;      // query rows per seq
    std::vector<const std::uint8_t*> q_valid;
    std::vector<const std::uint8_t*> kv_valid;
    std::vector<std::uint8_t> kv_all_valid;
    std::vector<std::int64_t> q_row_base;  // first flat row index per seq
    std::int64_t total_q = 0;
    std::int64_t total_kv = 0;
};

bool build_plan(const BatchMeta& batch, Plan* plan) {
    if (batch.num_seqs < 0 || batch.num_seqs > kMaxSeqs) return false;
    if (batch.num_seqs > 0 && batch.seqs == nullptr) return false;
    const std::int32_t ns = batch.num_seqs;
    plan->kv_rows.assign(ns, 0);
    plan->kv_first.assign(ns, 0);
    plan->q_first.assign(ns, 0);
    plan->q_offset.assign(ns, 0);
    plan->kv_offset.assign(ns, 0);
    plan->nq.assign(ns, 0);
    plan->q_valid.assign(ns, nullptr);
    plan->kv_valid.assign(ns, nullptr);
    plan->kv_all_valid.assign(ns, 0);
    plan->q_row_base.assign(ns + 1, 0);
    std::int64_t total_q = 0, total_kv = 0;
    for (std::int32_t s = 0; s < ns; ++s) {
        const SeqMeta& m = batch.seqs[s];
        if (m.q_rows < 0 || m.kv_rows < 0) return false;
        if (m.q_first < 0 || m.kv_first < 0) return false;
        if (m.q_offset < 0 || m.kv_offset < 0) return false;
        plan->kv_rows[s] = m.kv_rows;
        plan->kv_first[s] = m.kv_first;
        plan->q_first[s] = m.q_first;
        plan->q_offset[s] = m.q_offset;
        plan->kv_offset[s] = m.kv_offset;
        plan->nq[s] = m.q_rows;
        plan->q_valid[s] = m.q_valid;
        plan->kv_valid[s] = m.kv_valid;
        bool all = m.kv_valid == nullptr;
        if (m.kv_valid != nullptr) {
            all = true;
            for (std::int32_t j = 0; j < m.kv_rows; ++j)
                if (!m.kv_valid[j]) { all = false; break; }
        }
        plan->kv_all_valid[s] = all ? 1 : 0;
        plan->q_row_base[s + 1] = plan->q_row_base[s] + m.q_rows;
        if (static_cast<std::int64_t>(m.q_offset) + m.q_rows > total_q)
            total_q = static_cast<std::int64_t>(m.q_offset) + m.q_rows;
        if (static_cast<std::int64_t>(m.kv_offset) + m.kv_rows > total_kv)
            total_kv = static_cast<std::int64_t>(m.kv_offset) + m.kv_rows;
    }
    if (batch.total_q_rows > 0 && batch.total_q_rows < total_q) return false;
    if (batch.total_kv_rows > 0 && batch.total_kv_rows < total_kv) return false;
    plan->total_q = batch.total_q_rows > 0 ? batch.total_q_rows : total_q;
    plan->total_kv = batch.total_kv_rows > 0 ? batch.total_kv_rows : total_kv;
    return true;
}

// Convert the kv block of one (sequence, kh) to double k/v vectors.
void prepare_kv_head(const Plan& plan, std::int32_t s, int kh, const bf16_t* k,
                     const bf16_t* v, double* kk, double* vv, int nthreads) {
    const std::int64_t kvr = plan.kv_offset[s];
    const std::int64_t n = plan.kv_rows[s];
    const std::int64_t base = kvr * (kNumKvHeads * kHeadDim) + kh * kHeadDim;
    const std::int64_t stride = kNumKvHeads * kHeadDim;
    detail::parallel_for(n, nthreads, [&](std::int64_t j) {
        detail::bf16_to_f64(k + base + j * stride, kk + j * kHeadDim, kHeadDim);
        detail::bf16_to_f64(v + base + j * stride, vv + j * kHeadDim, kHeadDim);
    });
}

// One query row against one pre-converted kv head, all heads of its group.
void row_forward_one_head(const Plan& plan, std::int32_t s, std::int32_t i, int kh,
                          const detail::HeadGroups& hg, const bf16_t* q,
                          const double* kk, const double* vv,
                          float* out_row, float* lse_row) {
    const std::int64_t r = plan.q_offset[s] + i;
    const bf16_t* q_row = q + r * (kNumQHeads * kHeadDim);
    const std::uint8_t* valid = plan.kv_valid[s];
    const bool all_valid = plan.kv_all_valid[s] != 0;
    const std::int64_t qi = plan.q_first[s] + i;

    double qd[4][kHeadDim];
    for (int g = 0; g < hg.count[kh]; ++g)
        detail::bf16_to_f64(q_row + hg.head[kh][g] * kHeadDim, qd[g], kHeadDim);

    {
        std::int64_t jmax = qi - plan.kv_first[s] + 1;
        if (jmax < 0) jmax = 0;
        if (jmax > plan.kv_rows[s]) jmax = plan.kv_rows[s];
        const int ng = hg.count[kh];
        double acc[4][kHeadDim];
        double m[4], l[4];
        for (int g = 0; g < ng; ++g) {
            m[g] = detail::kNegInf; l[g] = 0.0;
            for (int e = 0; e < kHeadDim; ++e) acc[g][e] = 0.0;
        }
        for (std::int64_t j = 0; j < jmax; ++j) {
            if (!all_valid && !valid[j]) continue;
            const double* kd = kk + j * kHeadDim;
            const double* vd = vv + j * kHeadDim;
            double sc[4];
            for (int g = 0; g < ng; ++g)
                sc[g] = detail::dot_f64(qd[g], kd) * detail::kInvSqrtHeadDim;
            // Branch-free online softmax update (a la flash-attention):
            //   m_new = max(m, s); alpha = exp(m - m_new); p = exp(s - m_new)
            //   l = l*alpha + p; acc = acc*alpha + p*v
            // All four groups share one value row, so the value update is done
            // in a single fused pass over vd (see fuse4_update).
            double alpha[4], pp[4];
            for (int g = 0; g < ng; ++g) {
                const double sg = sc[g];
                const double mn = sg > m[g] ? sg : m[g];
                alpha[g] = detail::fast_exp(m[g] - mn);
                pp[g] = detail::fast_exp(sg - mn);
                l[g] = l[g] * alpha[g] + pp[g];
                m[g] = mn;
            }
            if (ng == 4) {
                detail::fuse4_update(acc, alpha, pp, vd);
            } else {
                for (int g = 0; g < ng; ++g) {
                    if (alpha[g] != 1.0) detail::scale_f64(acc[g], alpha[g]);
                    detail::axpy_f64(acc[g], pp[g], vd);
                }
            }
        }
        for (int g = 0; g < ng; ++g) {
            const int h = hg.head[kh][g];
            if (l[g] > 0.0 && std::isfinite(m[g])) {
                const double inv = 1.0 / l[g];
                for (int e = 0; e < kHeadDim; ++e) acc[g][e] *= inv;
                detail::f64_to_f32(acc[g], out_row + h * kHeadDim, kHeadDim);
                lse_row[h] = static_cast<float>(m[g] + std::log(l[g]));
            } else {
                std::memset(out_row + h * kHeadDim, 0, sizeof(float) * kHeadDim);
                lse_row[h] = -INFINITY;
            }
        }
    }
}

// All kv heads at once for one query row: the row's q is read and converted
// to double once, then reused across all 8 head groups; the kv blocks are
// already double (converted once per (sequence, head)).
void row_forward_all_heads(const Plan& plan, std::int32_t s, std::int32_t i,
                           const detail::HeadGroups& hg, const bf16_t* q,
                           const double* const* kk, const double* const* vv,
                           float* out_row, float* lse_row) {
    const std::int64_t r = plan.q_offset[s] + i;
    const bf16_t* q_row = q + r * (kNumQHeads * kHeadDim);
    const std::uint8_t* valid = plan.kv_valid[s];
    const bool all_valid = plan.kv_all_valid[s] != 0;
    const std::int64_t qi = plan.q_first[s] + i;

    double qd[kNumKvHeads][4][kHeadDim];
    for (int kh = 0; kh < kNumKvHeads; ++kh)
        for (int g = 0; g < hg.count[kh]; ++g)
            detail::bf16_to_f64(q_row + hg.head[kh][g] * kHeadDim, qd[kh][g], kHeadDim);

    for (int kh = 0; kh < kNumKvHeads; ++kh) {
        std::int64_t jmax = qi - plan.kv_first[s] + 1;
        if (jmax < 0) jmax = 0;
        if (jmax > plan.kv_rows[s]) jmax = plan.kv_rows[s];
        const int ng = hg.count[kh];
        double acc[4][kHeadDim];
        double m[4], l[4];
        for (int g = 0; g < ng; ++g) {
            m[g] = detail::kNegInf; l[g] = 0.0;
            for (int e = 0; e < kHeadDim; ++e) acc[g][e] = 0.0;
        }
        for (std::int64_t j = 0; j < jmax; ++j) {
            if (!all_valid && !valid[j]) continue;
            const double* kd = kk[kh] + j * kHeadDim;
            const double* vd = vv[kh] + j * kHeadDim;
            double sc[4];
            for (int g = 0; g < ng; ++g)
                sc[g] = detail::dot_f64(qd[kh][g], kd) * detail::kInvSqrtHeadDim;
            // Branch-free online softmax update (a la flash-attention):
            //   m_new = max(m, s); alpha = exp(m - m_new); p = exp(s - m_new)
            //   l = l*alpha + p; acc = acc*alpha + p*v
            // All four groups share one value row, so the value update is done
            // in a single fused pass over vd (see fuse4_update).
            double alpha[4], pp[4];
            for (int g = 0; g < ng; ++g) {
                const double sg = sc[g];
                const double mn = sg > m[g] ? sg : m[g];
                alpha[g] = detail::fast_exp(m[g] - mn);
                pp[g] = detail::fast_exp(sg - mn);
                l[g] = l[g] * alpha[g] + pp[g];
                m[g] = mn;
            }
            if (ng == 4) {
                detail::fuse4_update(acc, alpha, pp, vd);
            } else {
                for (int g = 0; g < ng; ++g) {
                    if (alpha[g] != 1.0) detail::scale_f64(acc[g], alpha[g]);
                    detail::axpy_f64(acc[g], pp[g], vd);
                }
            }
        }
        for (int g = 0; g < ng; ++g) {
            const int h = hg.head[kh][g];
            if (l[g] > 0.0 && std::isfinite(m[g])) {
                const double inv = 1.0 / l[g];
                for (int e = 0; e < kHeadDim; ++e) acc[g][e] *= inv;
                detail::f64_to_f32(acc[g], out_row + h * kHeadDim, kHeadDim);
                lse_row[h] = static_cast<float>(m[g] + std::log(l[g]));
            } else {
                std::memset(out_row + h * kHeadDim, 0, sizeof(float) * kHeadDim);
                lse_row[h] = -INFINITY;
            }
        }
    }
}

}  // namespace

void block_local_forward(const BatchMeta& batch,
                         const bf16_t* q, const bf16_t* k, const bf16_t* v,
                         float* out, float* lse, int nthreads,
                         const HeadMap* head_map) {
    Plan plan;
    HeadMap hm = head_map ? *head_map : HeadMap();
    detail::HeadGroups hg;
    if (!detail::make_head_groups(hm, &hg)) return;
    if (!build_plan(batch, &plan)) return;
    const std::int32_t ns = batch.num_seqs;
    if (ns == 0) return;
    const int nt = nthreads <= 0 ? detail::hardware_threads() : nthreads;

    // Padding rows: zero output, -inf lse, regardless of any kv block.
    for (std::int32_t s = 0; s < ns; ++s) {
        if (plan.q_valid[s] == nullptr) continue;
        for (std::int32_t i = 0; i < plan.nq[s]; ++i) {
            if (plan.q_valid[s][i] != 0) continue;
            const std::int64_t r = plan.q_offset[s] + i;
            std::memset(out + r * (kNumQHeads * kHeadDim), 0,
                        sizeof(float) * kNumQHeads * kHeadDim);
            for (int h = 0; h < kNumQHeads; ++h)
                lse[r * kNumQHeads + h] = -INFINITY;
        }
    }

    // Conversion scratch.  Two strategies, chosen by the kv size:
    //   * if the whole kv block for all 8 heads fits in 64 MiB
    //     (2*8*kv*128*4 <= 64 MiB, i.e. kv <= 8192 -- the ring deployment),
    //     convert every head once and read the q row once per head;
    //   * otherwise convert one head at a time (2*kv*128*4 <= 16 MiB) and
    //     re-read the q row for each head.
    // Both keep the scratch independent of thread count.
    std::int64_t max_kv = 0;
    for (std::int32_t s = 0; s < ns; ++s)
        max_kv = std::max(max_kv, plan.kv_rows[s]);
    if (max_kv <= 0) return;
    constexpr std::int64_t kScratchBudgetBytes = 64ll << 20;
    // double storage: 2*8*kv*128*8 bytes = 128 MiB at kv=8192, so this path
    // is only used when it fits the 64 MB budget (kv <= 4096); the per-head
    // path below (16 MiB) covers the 8192 deployment size.
    const std::int64_t allheads_bytes =
        static_cast<std::int64_t>(2) * kNumKvHeads * max_kv * kHeadDim * sizeof(double);
    const bool all_heads = allheads_bytes <= kScratchBudgetBytes;

    if (all_heads) {
        std::vector<double> kvbuf(static_cast<std::size_t>(allheads_bytes / sizeof(double)));
        const double* kk_ptr[kNumKvHeads];
        const double* vv_ptr[kNumKvHeads];
        for (std::int32_t s = 0; s < ns; ++s) {
            if (plan.nq[s] <= 0 || plan.kv_rows[s] <= 0) continue;
            for (int kh = 0; kh < kNumKvHeads; ++kh) {
                double* kk = kvbuf.data() +
                    static_cast<std::int64_t>(kh) * 2 * max_kv * kHeadDim;
                double* vv = kk + max_kv * kHeadDim;
                prepare_kv_head(plan, s, kh, k, v, kk, vv, nt);
                kk_ptr[kh] = kk;
                vv_ptr[kh] = vv;
            }
            detail::parallel_for(plan.nq[s], nt, [&](std::int64_t i) {
                if (plan.q_valid[s] != nullptr && !plan.q_valid[s][i]) return;
                const std::int64_t r = plan.q_offset[s] + i;
                row_forward_all_heads(plan, s, static_cast<std::int32_t>(i), hg, q,
                                      kk_ptr, vv_ptr,
                                      out + r * (kNumQHeads * kHeadDim),
                                      lse + r * kNumQHeads);
            });
        }
        return;
    }

    // kv block too large for an all-head conversion: one head at a time.
    std::vector<double> kvbuf(static_cast<std::size_t>(2 * max_kv * kHeadDim));
    double* const kk = kvbuf.data();
    double* const vv = kvbuf.data() + max_kv * kHeadDim;
    for (std::int32_t s = 0; s < ns; ++s) {
        if (plan.nq[s] <= 0 || plan.kv_rows[s] <= 0) continue;
        for (int kh = 0; kh < kNumKvHeads; ++kh) {
            prepare_kv_head(plan, s, kh, k, v, kk, vv, nt);
            detail::parallel_for(plan.nq[s], nt, [&](std::int64_t i) {
                if (plan.q_valid[s] != nullptr && !plan.q_valid[s][i]) return;
                const std::int64_t r = plan.q_offset[s] + i;
                row_forward_one_head(plan, s, static_cast<std::int32_t>(i), kh, hg,
                                     q, kk, vv, out + r * (kNumQHeads * kHeadDim),
                                     lse + r * kNumQHeads);
            });
        }
    }
}

namespace {

// merge_one_row: L = log sum_b exp(L_b), out = sum_b exp(L_b - L) o_b, blocks
// folded in ascending id order (so only the *set* of arrived blocks matters).
//
// The weight exp(L_b - lmax) depends only on (block, head), so it is computed
// once per head and reused across the 128 value lanes; the lane accumulation
// is an AVX-512 float->double axpy.
void merge_one_row(std::int64_t r, std::int32_t nblocks,
                   const float* const* outs, const float* const* lses,
                   float* out, float* lse) {
    double acc[kNumQHeads][kHeadDim];
    double lmax[kNumQHeads];
    double zsum[kNumQHeads];
    for (int h = 0; h < kNumQHeads; ++h) lmax[h] = -INFINITY;
    for (std::int32_t b = 0; b < nblocks; ++b) {
        if (lses[b] == nullptr) continue;
        const float* L = lses[b] + r * kNumQHeads;
        for (int h = 0; h < kNumQHeads; ++h) {
            const float lb = L[h];
            if (lb > -INFINITY && lb > lmax[h]) lmax[h] = lb;
        }
    }
    for (int h = 0; h < kNumQHeads; ++h) {
        zsum[h] = 0.0;
        for (int e = 0; e < kHeadDim; ++e) acc[h][e] = 0.0;
    }
    for (std::int32_t b = 0; b < nblocks; ++b) {
        if (lses[b] == nullptr || outs[b] == nullptr) continue;
        const float* L = lses[b] + r * kNumQHeads;
        const float* O = outs[b] + r * (kNumQHeads * kHeadDim);
        for (int h = 0; h < kNumQHeads; ++h) {
            const float lb = L[h];
            if (!(lb > -INFINITY) || !std::isfinite(lb)) continue;
            const double wv = detail::fast_exp(static_cast<double>(lb) - lmax[h]);
            zsum[h] += wv;
            detail::axpy_f64_f32v(acc[h], wv, O + h * kHeadDim);
        }
    }
    for (int h = 0; h < kNumQHeads; ++h) {
        float* orow = out + r * (kNumQHeads * kHeadDim) + h * kHeadDim;
        if (zsum[h] > 0.0) {
            const double inv = 1.0 / zsum[h];
            double tmp[kHeadDim];
            for (int e = 0; e < kHeadDim; ++e) tmp[e] = acc[h][e] * inv;
            detail::f64_to_f32(tmp, orow, kHeadDim);
            lse[r * kNumQHeads + h] =
                static_cast<float>(lmax[h] + std::log(zsum[h]));
        } else {
            std::memset(orow, 0, sizeof(float) * kHeadDim);
            lse[r * kNumQHeads + h] = -INFINITY;
        }
    }
}

}  // namespace

void merge_forward(std::int64_t rows, std::int32_t num_blocks,
                   const MergeBlock* blocks,
                   float* out, float* lse, int nthreads) {
    if (rows <= 0 || num_blocks < 0) return;
    if (num_blocks > 0 && blocks == nullptr) return;
    std::vector<const float*> outs(num_blocks), lses(num_blocks);
    for (std::int32_t b = 0; b < num_blocks; ++b) {
        outs[b] = blocks[b].out;
        lses[b] = blocks[b].lse;
    }
    const int nt = nthreads <= 0 ? detail::hardware_threads() : nthreads;

    // Pass 1 (parallel over rows): per (row, head) find L_full and the per-
    // block weights exp(L_b - L_full).  This pass is the only one that reads
    // lse and evaluates exp; it touches 32 floats per row per block.
    // Pass 2 (parallel over rows): stream the 128-lane outputs with those
    // weights.  Splitting them keeps the bandwidth-heavy pass free of exp
    // latency.
    std::vector<float> weights(static_cast<std::size_t>(rows) * num_blocks * kNumQHeads);
    std::vector<float> lfull(static_cast<std::size_t>(rows) * kNumQHeads);
    std::vector<float> zinv(static_cast<std::size_t>(rows) * kNumQHeads);
    detail::parallel_for(rows, nt, [&](std::int64_t r) {
        float* wrow = weights.data() + r * num_blocks * kNumQHeads;
        float* lf = lfull.data() + r * kNumQHeads;
        for (int h = 0; h < kNumQHeads; ++h) {
            double lmax = -INFINITY;
            for (std::int32_t b = 0; b < num_blocks; ++b) {
                const float* L = lses[b];
                if (!L) continue;
                const float lb = L[r * kNumQHeads + h];
                if (lb > -INFINITY && lb > lmax) lmax = lb;
            }
            double z = 0.0;
            for (std::int32_t b = 0; b < num_blocks; ++b) {
                float* w = wrow + b * kNumQHeads;
                const float* L = lses[b];
                if (!L || !outs[b]) { w[h] = 0.0f; continue; }
                const float lb = L[r * kNumQHeads + h];
                if (!(lb > -INFINITY) || !std::isfinite(lb)) { w[h] = 0.0f; continue; }
                const double wv = detail::fast_exp(static_cast<double>(lb) - lmax);
                w[h] = static_cast<float>(wv);
                z += wv;
            }
            lf[h] = z > 0.0 ? static_cast<float>(lmax + std::log(z)) : -INFINITY;
            zinv[r * kNumQHeads + h] =
                z > 0.0 ? static_cast<float>(1.0 / z) : 0.0f;
        }
    });
    detail::parallel_for(rows, nt, [&](std::int64_t r) {
        const float* wrow = weights.data() + r * num_blocks * kNumQHeads;
        const float* lf = lfull.data() + r * kNumQHeads;
        float* orow = out + r * (kNumQHeads * kHeadDim);
        for (int h = 0; h < kNumQHeads; ++h) {
            lse[r * kNumQHeads + h] = lf[h];
            const double zi = static_cast<double>(zinv[r * kNumQHeads + h]);
            double acc[kHeadDim];
            for (int e = 0; e < kHeadDim; ++e) acc[e] = 0.0;
            for (std::int32_t b = 0; b < num_blocks; ++b) {
                const float wv = wrow[b * kNumQHeads + h];
                if (wv == 0.0f || outs[b] == nullptr) continue;
                detail::axpy_f64_f32v(acc, zi * static_cast<double>(wv),
                                      outs[b] + r * (kNumQHeads * kHeadDim) + h * kHeadDim);
            }
            if (lf[h] > -INFINITY) {
                detail::f64_to_f32(acc, orow + h * kHeadDim, kHeadDim);
            } else {
                std::memset(orow + h * kHeadDim, 0, sizeof(float) * kHeadDim);
            }
        }
    });
}

struct ForwardMerger::Impl {
    std::int64_t rows;
    std::int32_t nblocks;
    mutable std::mutex mu;
    std::vector<const float*> outs;
    std::vector<const float*> lses;
    std::vector<std::uint8_t> present;
    std::int64_t arrived = 0;
};

ForwardMerger::ForwardMerger(std::int64_t rows, std::int32_t num_blocks)
    : impl_(new Impl) {
    impl_->rows = rows;
    impl_->nblocks = num_blocks < 0 ? 0 : num_blocks;
    const std::size_t n = static_cast<std::size_t>(impl_->nblocks);
    impl_->outs.assign(n, nullptr);
    impl_->lses.assign(n, nullptr);
    impl_->present.assign(n, 0);
}

ForwardMerger::~ForwardMerger() { delete impl_; }

bool ForwardMerger::add_block(std::int32_t block_id, const float* out,
                              const float* lse) {
    if (block_id < 0 || block_id >= impl_->nblocks) return false;
    if (out == nullptr || lse == nullptr) return false;
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (impl_->present[block_id]) return false;
    impl_->outs[block_id] = out;
    impl_->lses[block_id] = lse;
    impl_->present[block_id] = 1;
    ++impl_->arrived;
    return true;
}

bool ForwardMerger::has_block(std::int32_t block_id) const {
    if (block_id < 0 || block_id >= impl_->nblocks) return false;
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->present[block_id] != 0;
}

std::int64_t ForwardMerger::missing_blocks() const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return static_cast<std::int64_t>(impl_->nblocks) - impl_->arrived;
}

std::int64_t ForwardMerger::rows() const { return impl_->rows; }
std::int32_t ForwardMerger::num_blocks() const { return impl_->nblocks; }

void ForwardMerger::snapshot(float* out, float* lse, int nthreads) const {
    std::vector<const float*> outs, lses;
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        outs.reserve(static_cast<std::size_t>(impl_->arrived));
        lses.reserve(static_cast<std::size_t>(impl_->arrived));
        for (std::int32_t b = 0; b < impl_->nblocks; ++b) {
            if (!impl_->present[b]) continue;
            outs.push_back(impl_->outs[b]);
            lses.push_back(impl_->lses[b]);
        }
    }
    const std::int32_t nb = static_cast<std::int32_t>(outs.size());
    const int nt = nthreads <= 0 ? detail::hardware_threads() : nthreads;
    detail::parallel_for(impl_->rows, nt, [&](std::int64_t r) {
        merge_one_row(r, nb, outs.data(), lses.data(), out, lse);
    });
}

bool ForwardMerger::finalize(float* out, float* lse, int nthreads) const {
    if (missing_blocks() != 0) return false;
    snapshot(out, lse, nthreads);
    return true;
}

}  // namespace ringattn
