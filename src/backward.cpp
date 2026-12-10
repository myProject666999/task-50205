// Backward: block-local gradients and the deterministic partial-sum merger.
//
// The block-local backward pass owns one query block and one kv block (which
// may sit at different absolute positions).  It produces this card's partial
// dQ for its query rows *computed against the local kv block only*, and its
// partial dK/dV for its kv positions *computed against the local query block
// only*.  Those partials are summed across the ring by merge_accumulate(),
// in block-id order, so the total matches the unblocked gradient.
#include "ring_attn.h"

#include "internal.h"

#include <cstring>
#include <vector>

namespace ringattn {
namespace {

struct RowIndex {
    std::int32_t seq;
    std::int32_t row;
};

struct Plan {
    std::vector<RowIndex> rows;    // all local query rows, flat
    std::vector<RowIndex> kv_pos;  // all local kv positions, flat
    std::vector<std::int32_t> local_q_idx;   // compact row index per plan.rows
    std::vector<std::int32_t> local_kv_idx;  // compact row index per plan.kv_pos
    std::vector<std::int64_t> kv_rows;
    std::vector<std::int64_t> kv_first;
    std::vector<std::int64_t> q_first;
    std::vector<std::int64_t> q_offset;
    std::vector<std::int64_t> kv_offset;
    std::vector<const std::uint8_t*> q_valid;
    std::vector<const std::uint8_t*> kv_valid;
    std::vector<std::int32_t> q_rows;
    std::vector<std::uint8_t> kv_all_valid;
};

bool build_plan(const BatchMeta& batch, Plan* plan) {
    if (batch.num_seqs < 0 || batch.num_seqs > kMaxSeqs) return false;
    if (batch.num_seqs > 0 && batch.seqs == nullptr) return false;
    const std::int32_t ns = batch.num_seqs;
    plan->rows.clear();
    plan->kv_pos.clear();
    plan->local_q_idx.clear();
    plan->local_kv_idx.clear();
    plan->kv_rows.assign(ns, 0);
    plan->kv_first.assign(ns, 0);
    plan->q_first.assign(ns, 0);
    plan->q_offset.assign(ns, 0);
    plan->kv_offset.assign(ns, 0);
    plan->q_valid.assign(ns, nullptr);
    plan->kv_valid.assign(ns, nullptr);
    plan->q_rows.assign(ns, 0);
    plan->kv_all_valid.assign(ns, 0);
    for (std::int32_t s = 0; s < ns; ++s) {
        const SeqMeta& m = batch.seqs[s];
        if (m.q_rows < 0 || m.kv_rows < 0) return false;
        if (m.q_first < 0 || m.kv_first < 0) return false;
        if (m.q_offset < 0 || m.kv_offset < 0) return false;
        for (std::int32_t i = 0; i < m.q_rows; ++i) {
            plan->rows.push_back(RowIndex{s, i});
            plan->local_q_idx.push_back(i);
        }
        for (std::int32_t j = 0; j < m.kv_rows; ++j) {
            plan->kv_pos.push_back(RowIndex{s, j});
            plan->local_kv_idx.push_back(j);
        }
        plan->kv_rows[s] = m.kv_rows;
        plan->q_rows[s] = m.q_rows;
        plan->kv_first[s] = m.kv_first;
        plan->q_first[s] = m.q_first;
        plan->q_offset[s] = m.q_offset;
        plan->kv_offset[s] = m.kv_offset;
        plan->q_valid[s] = m.q_valid;
        plan->kv_valid[s] = m.kv_valid;
        bool all = true;
        if (m.kv_valid != nullptr) {
            for (std::int32_t j = 0; j < m.kv_rows; ++j)
                if (!m.kv_valid[j]) { all = false; break; }
        }
        plan->kv_all_valid[s] = all ? 1 : 0;
    }
    return true;
}

inline std::int64_t row_jmax(const Plan& plan, std::int32_t s, std::int32_t i) {
    std::int64_t jmax = plan.q_first[s] + i - plan.kv_first[s] + 1;
    if (jmax < 0) jmax = 0;
    if (jmax > plan.kv_rows[s]) jmax = plan.kv_rows[s];
    return jmax;
}

inline std::int64_t kv_imin(const Plan& plan, std::int32_t s, std::int32_t j) {
    std::int64_t imin = plan.kv_first[s] + j - plan.q_first[s];
    if (imin < 0) imin = 0;
    return imin;
}

struct RowGroups {
    float q[4][kHeadDim];
    float dO[4][kHeadDim];
    double D[4];
    double L[4];
    bool live[4];
    int ng;
};

void load_row_cache(const Plan& plan, std::int32_t s, std::int32_t i, int kh,
                    const bf16_t* q, const float* d_out, const float* lse,
                    const float* d_row_sum, const detail::HeadGroups& hg,
                    RowGroups* rc) {
    const std::int64_t r = plan.q_offset[s] + i;
    const bf16_t* q_row = q + r * (kNumQHeads * kHeadDim);
    const float* dO_row = d_out + r * (kNumQHeads * kHeadDim);
    rc->ng = hg.count[kh];
    for (int g = 0; g < rc->ng; ++g) {
        const int h = hg.head[kh][g];
        detail::bf16_to_f32_buf(q_row + h * kHeadDim, rc->q[g], kHeadDim);
        for (int e = 0; e < kHeadDim; ++e)
            rc->dO[g][e] = dO_row[h * kHeadDim + e];
        rc->D[g] = static_cast<double>(d_row_sum[r * kNumQHeads + h]);
        const float lf = lse[r * kNumQHeads + h];
        rc->L[g] = std::isfinite(lf) ? static_cast<double>(lf) : -INFINITY;
        rc->live[g] = rc->L[g] != -INFINITY;
    }
}

// dQ phase: one flat query row against the whole local kv block, all heads.
void row_dq(const Plan& plan, std::int32_t s, std::int32_t i,
            const bf16_t* q, const bf16_t* k, const bf16_t* v,
            const float* d_out, const float* lse, const float* d_row_sum,
            const detail::HeadGroups& hg, float* dq_row) {
    const bool row_valid = plan.q_valid[s] == nullptr || plan.q_valid[s][i] != 0;
    if (!row_valid) {
        std::memset(dq_row, 0, sizeof(float) * kNumQHeads * kHeadDim);
        return;
    }
    const std::int64_t jmax = row_jmax(plan, s, i);
    const std::int64_t kvr = plan.kv_offset[s];
    const std::uint8_t* valid = plan.kv_valid[s];
    const bool all_valid = plan.kv_all_valid[s] != 0;

    for (int kh = 0; kh < kNumKvHeads; ++kh) {
        RowGroups rc;
        load_row_cache(plan, s, i, kh, q, d_out, lse, d_row_sum, hg, &rc);
        double dq_acc[4][kHeadDim];
        for (int g = 0; g < rc.ng; ++g)
            for (int e = 0; e < kHeadDim; ++e) dq_acc[g][e] = 0.0;
        float kd[kHeadDim], vd[kHeadDim];
        for (std::int64_t j = 0; j < jmax; ++j) {
            if (!all_valid && !valid[j]) continue;
            const bf16_t* krow = k + (kvr + j) * (kNumKvHeads * kHeadDim);
            const bf16_t* vrow = v + (kvr + j) * (kNumKvHeads * kHeadDim);
            detail::bf16_to_f32_buf(krow + kh * kHeadDim, kd, kHeadDim);
            detail::bf16_to_f32_buf(vrow + kh * kHeadDim, vd, kHeadDim);
            for (int g = 0; g < rc.ng; ++g) {
                if (!rc.live[g]) continue;
                const double sg = detail::dot_f32_f64(rc.q[g], kd) * detail::kInvSqrtHeadDim;
                const double p = detail::fast_exp(sg - rc.L[g]);
                const double dP = detail::dot_f32_f64(rc.dO[g], vd);
                const double dS = p * (dP - rc.D[g]);
                detail::axpy_f64_f32v(dq_acc[g], dS * detail::kInvSqrtHeadDim, kd);
            }
        }
        for (int g = 0; g < rc.ng; ++g) {
            const int h = hg.head[kh][g];
            for (int e = 0; e < kHeadDim; ++e)
                dq_row[h * kHeadDim + e] = static_cast<float>(dq_acc[g][e]);
        }
    }
}

// dK/dV phase: one flat kv position, all 8 kv heads, over the whole local
// query block.  Writes to the kv rows are owned exclusively by this item.
void pos_dkdv(const Plan& plan, std::int32_t s, std::int32_t j,
              const bf16_t* q, const bf16_t* k, const bf16_t* v,
              const float* d_out, const float* lse, const float* d_row_sum,
              const detail::HeadGroups& hg, float* dk_row, float* dv_row) {
    const std::int64_t kdr = plan.kv_offset[s] + j;
    const bool pos_valid = plan.kv_valid[s] == nullptr || plan.kv_valid[s][j] != 0;
    if (!pos_valid) {
        std::memset(dk_row, 0, sizeof(float) * kNumKvHeads * kHeadDim);
        std::memset(dv_row, 0, sizeof(float) * kNumKvHeads * kHeadDim);
        return;
    }
    const std::int64_t imin = kv_imin(plan, s, j);
    const std::int32_t qn = plan.q_rows[s];
    // A query row sees this position iff its absolute position is >= the
    // position's absolute index, which is exactly i >= imin.
    for (int kh = 0; kh < kNumKvHeads; ++kh) {
        double dk_acc[kHeadDim], dv_acc[kHeadDim];
        for (int e = 0; e < kHeadDim; ++e) { dk_acc[e] = 0.0; dv_acc[e] = 0.0; }
        const bf16_t* krow = k + kdr * (kNumKvHeads * kHeadDim);
        const bf16_t* vrow = v + kdr * (kNumKvHeads * kHeadDim);
        float kd[kHeadDim], vd[kHeadDim];
        detail::bf16_to_f32_buf(krow + kh * kHeadDim, kd, kHeadDim);
        detail::bf16_to_f32_buf(vrow + kh * kHeadDim, vd, kHeadDim);
        for (std::int32_t i = static_cast<std::int32_t>(imin); i < qn; ++i) {
            if (plan.q_valid[s] != nullptr && !plan.q_valid[s][i]) continue;
            RowGroups rc;
            load_row_cache(plan, s, i, kh, q, d_out, lse, d_row_sum, hg, &rc);
            for (int g = 0; g < rc.ng; ++g) {
                if (!rc.live[g]) continue;
                const double sg = detail::dot_f32_f64(rc.q[g], kd) * detail::kInvSqrtHeadDim;
                const double p = detail::fast_exp(sg - rc.L[g]);
                const double dP = detail::dot_f32_f64(rc.dO[g], vd);
                const double dS = p * (dP - rc.D[g]);
                detail::axpy_f64_f32v(dv_acc, p, rc.dO[g]);
                detail::axpy_f64_f32v(dk_acc, dS * detail::kInvSqrtHeadDim, rc.q[g]);
            }
        }
        const std::int32_t off = kh * kHeadDim;
        for (int e = 0; e < kHeadDim; ++e) dk_row[off + e] = static_cast<float>(dk_acc[e]);
        for (int e = 0; e < kHeadDim; ++e) dv_row[off + e] = static_cast<float>(dv_acc[e]);
    }
}

}  // namespace

void row_dot(const float* d_out, const float* out, std::int64_t rows,
             float* d_row_sum, int nthreads) {
    if (rows <= 0) return;
    const int nt = nthreads <= 0 ? detail::hardware_threads() : nthreads;
    detail::parallel_for(rows, nt, [&](std::int64_t r) {
        for (int h = 0; h < kNumQHeads; ++h) {
            const float* a = d_out + (r * kNumQHeads + h) * kHeadDim;
            const float* b = out + (r * kNumQHeads + h) * kHeadDim;
            double s = 0.0;
            for (int e = 0; e < kHeadDim; ++e)
                s += static_cast<double>(a[e]) * static_cast<double>(b[e]);
            d_row_sum[r * kNumQHeads + h] = static_cast<float>(s);
        }
    });
}

void block_local_backward(const BatchMeta& batch,
                          const bf16_t* q, const bf16_t* k, const bf16_t* v,
                          const float* d_out,
                          const float* lse, const float* d_row_sum,
                          float* dq, float* dk, float* dv,
                          int nthreads,
                          const HeadMap* head_map) {
    Plan plan;
    HeadMap hm = head_map ? *head_map : HeadMap();
    detail::HeadGroups hg;
    if (!detail::make_head_groups(hm, &hg)) return;
    if (!build_plan(batch, &plan)) return;
    const int nt = nthreads <= 0 ? detail::hardware_threads() : nthreads;

    detail::parallel_for(static_cast<std::int64_t>(plan.rows.size()), nt,
                         [&](std::int64_t t) {
                             const RowIndex& ri = plan.rows[t];
                             // dq is a compact partial for the local query
                             // block: row 0 of the output is the first local row.
                             // (lse/d_out/d_row_sum inside row_dq are indexed
                             // by q_offset, i.e. globally.)
                             float* dq_row = dq + static_cast<std::int64_t>(plan.local_q_idx[t]) *
                                                      (kNumQHeads * kHeadDim);
                             row_dq(plan, ri.seq, ri.row, q, k, v, d_out, lse,
                                    d_row_sum, hg, dq_row);
                         });

    detail::parallel_for(static_cast<std::int64_t>(plan.kv_pos.size()), nt,
                         [&](std::int64_t t) {
                             const RowIndex& ri = plan.kv_pos[t];
                             // dk/dv are compact partials for the local kv
                             // block.
                             const std::int64_t kdr = plan.local_kv_idx[t];
                             float* dk_row = dk + kdr * (kNumKvHeads * kHeadDim);
                             float* dv_row = dv + kdr * (kNumKvHeads * kHeadDim);
                             pos_dkdv(plan, ri.seq, ri.row, q, k, v, d_out, lse,
                                      d_row_sum, hg, dk_row, dv_row);
                         });
}

void merge_accumulate(std::int64_t rows, std::int32_t num_blocks,
                      const float* const* parts, std::int32_t elems_per_row,
                      float* total, int nthreads) {
    if (rows <= 0 || elems_per_row <= 0) return;
    const int nt = nthreads <= 0 ? detail::hardware_threads() : nthreads;
    detail::parallel_for(rows, nt, [&](std::int64_t r) {
        float* trow = total + r * elems_per_row;
        for (std::int32_t e = 0; e < elems_per_row; ++e) trow[e] = 0.0f;
        for (std::int32_t b = 0; b < num_blocks; ++b) {
            if (parts[b] == nullptr) continue;
            const float* prow = parts[b] + r * elems_per_row;
            for (std::int32_t e = 0; e < elems_per_row; ++e) trow[e] += prow[e];
        }
    });
}

}  // namespace ringattn
