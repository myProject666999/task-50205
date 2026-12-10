// Benchmarks for the two deployment-scale requirements:
//   * block_local_forward: 8192 query rows x 8192 kv positions, 16 threads
//     (must finish in <= 10 s);
//   * merge_forward: >= 2e6 (query row, head) combinations per thread per
//     second.
#include "ring_attn.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace ringattn;

namespace {
std::uint16_t to_bf16(float f) {
    std::uint32_t u;
    std::memcpy(&u, &f, sizeof u);
    std::uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return static_cast<std::uint16_t>(u >> 16);
}
double now_s() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}
void fill_normal(std::vector<std::uint16_t>& buf, std::uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> nd(0.0, 1.0);
    for (auto& x : buf) x = to_bf16(static_cast<float>(nd(rng)));
}
}  // namespace

int main(int argc, char** argv) {
    int nthreads = argc > 1 ? std::atoi(argv[1]) : 16;
    const int S = 8192;

    std::printf("block_local_forward: %d q rows x %d kv positions, %d threads\n",
                S, S, nthreads);
    std::vector<std::uint16_t> q(static_cast<size_t>(S) * 32 * 128);
    std::vector<std::uint16_t> k(static_cast<size_t>(S) * 8 * 128);
    std::vector<std::uint16_t> v(k.size());
    fill_normal(q, 11);
    fill_normal(k, 12);
    fill_normal(v, 13);
    std::vector<float> out(static_cast<size_t>(S) * 32 * 128);
    std::vector<float> lse(static_cast<size_t>(S) * 32);

    // The card's own query block (absolute positions S..2S-1) against the kv
    // block it currently holds (absolute positions 0..S-1): every query row
    // sees the whole local kv block (causal), so this is the full-density
    // per-card workload the 10 s target refers to.
    SeqMeta seq;
    seq.q_rows = S;
    seq.kv_rows = S;
    seq.q_first = S;
    seq.kv_first = 0;
    seq.q_offset = 0;
    seq.kv_offset = 0;
    BatchMeta batch;
    batch.num_seqs = 1;
    batch.seqs = &seq;
    batch.total_q_rows = S;
    batch.total_kv_rows = S;

    double best = 1e30;
    for (int rep = 0; rep < 3; ++rep) {
        const double t0 = now_s();
        block_local_forward(batch, q.data(), k.data(), v.data(), out.data(),
                            lse.data(), nthreads);
        const double dt = now_s() - t0;
        if (dt < best) best = dt;
        std::printf("  run %d: %.2f s  (%.0f GFLOP/s)\n", rep, dt,
                    2.0 * 4 * S * (double)S * 128 * 2 / dt / 1e9);
    }
    std::printf("  best %.2f s (target <= 10 s)\n", best);

    // merge throughput: 16 blocks of the same shape.
    const int nb = 16;
    std::vector<std::vector<float>> po(nb), pl(nb);
    for (int b = 0; b < nb; ++b) {
        po[b].assign(static_cast<size_t>(S) * 32 * 128, 0.0f);
        pl[b].assign(static_cast<size_t>(S) * 32, 0.0f);
        for (auto& x : po[b]) x = 0.01f;
        for (auto& x : pl[b]) x = 3.0f + 0.01f * static_cast<float>(b);
    }
    std::vector<MergeBlock> mb(nb);
    for (int b = 0; b < nb; ++b) { mb[b].out = po[b].data(); mb[b].lse = pl[b].data(); }
    std::vector<float> mo(static_cast<size_t>(S) * 32 * 128);
    std::vector<float> ml(static_cast<size_t>(S) * 32);
    double best_merge = 1e30;
    for (int r = 0; r < 3; ++r) {
        const double t0 = now_s();
        merge_forward(S, nb, mb.data(), mo.data(), ml.data(), nthreads);
        best_merge = std::min(best_merge, now_s() - t0);
    }
    const double units = static_cast<double>(S) * 32.0;
    std::printf("\nmerge_forward: %d rows x %d blocks, %d threads -> %.3f s, "
                "%.2f M (row*head) / thread / s (target >= 2)\n",
                S, nb, nthreads, best_merge, units / best_merge / nthreads / 1e6);
    std::printf("  total %.1f M (row*head)/s\n", units / best_merge / 1e6);
    return 0;
}
