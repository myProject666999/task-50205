// Internal utilities shared by the ring-attention kernels. Not installed.
#ifndef RINGATTN_INTERNAL_H_
#define RINGATTN_INTERNAL_H_

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <thread>
#include <vector>

#if defined(__AVX512F__)
#include <immintrin.h>
#endif

namespace ringattn {
namespace detail {

inline constexpr double kInvSqrtHeadDim = 0.0883883476483184405;  // 1/sqrt(128)
inline constexpr int kHeadVec = kHeadDim;
inline constexpr double kNegInf = -HUGE_VAL;

// Fast exponential for the softmax weight.  The argument is always <= 0
// (scores are max-subtracted), so expf's range reduction is trivial.  Its
// ~1e-7 relative error translates to well under the output/lse tolerances
// (5e-5 / 1e-6) and is far below the fp64-reference comparison the tests do.
inline double fast_exp(double x) {
    return static_cast<double>(std::exp(static_cast<float>(x)));
}

// bf16 (upper half of an IEEE-754 binary32) -> float32, exact.
inline float bf16_to_f32_s(std::uint16_t v) {
    std::uint32_t u = static_cast<std::uint32_t>(v) << 16;
    float f;
    std::memcpy(&f, &u, sizeof f);
    return f;
}


// out += p * v, all doubles, 128 lanes.
// Convert a run of bf16 values to double.  Exact (bf16 has 8 significant bits).
inline void bf16_to_f64(const std::uint16_t* src, double* dst, int n) {
    int i = 0;
#if defined(__AVX512F__) && defined(__AVX512BW__)
    for (; i + 8 <= n; i += 8) {
        __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        __m256i u = _mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16);
        __m256 f = _mm256_castsi256_ps(u);
        _mm512_storeu_pd(dst + i, _mm512_cvtps_pd(f));
    }
#endif
    for (; i < n; ++i) dst[i] = static_cast<double>(bf16_to_f32_s(src[i]));
}

inline void bf16_to_f32_buf(const std::uint16_t* src, float* dst, int n) {
    int i = 0;
#if defined(__AVX512F__) && defined(__AVX512BW__)
    for (; i + 16 <= n; i += 16) {
        __m128i h0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        __m128i h1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i + 8));
        __m256i u0 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(h0), 16);
        __m256i u1 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(h1), 16);
        __m512 f = _mm512_castps256_ps512(_mm256_castsi256_ps(u0));
        f = _mm512_insertf32x8(f, _mm256_castsi256_ps(u1), 1);
        _mm512_storeu_ps(dst + i, f);
    }
#endif
    for (; i < n; ++i) dst[i] = bf16_to_f32_s(src[i]);
}

// float32 value row, double accumulator: acc += p * v (v float).
// acc += p * v where v is float32 and the weight p is already a double.
// Pure-double 128-lane dot and axpy, used once inputs are pre-converted.
inline double dot_f64(const double* a, const double* b) {
#if defined(__AVX512F__)
    __m512d a0 = _mm512_setzero_pd(), a1 = _mm512_setzero_pd();
    __m512d a2 = _mm512_setzero_pd(), a3 = _mm512_setzero_pd();
    for (int e = 0; e < kHeadDim; e += 32) {
        a0 = _mm512_fmadd_pd(_mm512_loadu_pd(a + e), _mm512_loadu_pd(b + e), a0);
        a1 = _mm512_fmadd_pd(_mm512_loadu_pd(a + e + 8), _mm512_loadu_pd(b + e + 8), a1);
        a2 = _mm512_fmadd_pd(_mm512_loadu_pd(a + e + 16), _mm512_loadu_pd(b + e + 16), a2);
        a3 = _mm512_fmadd_pd(_mm512_loadu_pd(a + e + 24), _mm512_loadu_pd(b + e + 24), a3);
    }
    __m512d s = _mm512_add_pd(_mm512_add_pd(a0, a1), _mm512_add_pd(a2, a3));
    return _mm512_reduce_add_pd(s);
#else
    double s = 0.0;
    for (int e = 0; e < kHeadDim; ++e) s += a[e] * b[e];
    return s;
#endif
}

// acc[g] = acc[g]*alpha[g] + p[g]*v, for all g, reading v once.  Fusing the
// per-group updates into one pass over v avoids reloading (and re-multiplying)
// the shared value row 4 times.
inline void fuse4_update(double acc[4][kHeadDim], const double alpha[4],
                         const double p[4], const double* v) {
#if defined(__AVX512F__)
    __m512d a0 = _mm512_set1_pd(alpha[0]), a1 = _mm512_set1_pd(alpha[1]);
    __m512d a2 = _mm512_set1_pd(alpha[2]), a3 = _mm512_set1_pd(alpha[3]);
    __m512d p0 = _mm512_set1_pd(p[0]), p1 = _mm512_set1_pd(p[1]);
    __m512d p2 = _mm512_set1_pd(p[2]), p3 = _mm512_set1_pd(p[3]);
    for (int e = 0; e < kHeadDim; e += 8) {
        __m512d vv = _mm512_loadu_pd(v + e);
        __m512d x0 = _mm512_loadu_pd(acc[0] + e);
        __m512d x1 = _mm512_loadu_pd(acc[1] + e);
        __m512d x2 = _mm512_loadu_pd(acc[2] + e);
        __m512d x3 = _mm512_loadu_pd(acc[3] + e);
        x0 = _mm512_fmadd_pd(p0, vv, _mm512_mul_pd(a0, x0));
        x1 = _mm512_fmadd_pd(p1, vv, _mm512_mul_pd(a1, x1));
        x2 = _mm512_fmadd_pd(p2, vv, _mm512_mul_pd(a2, x2));
        x3 = _mm512_fmadd_pd(p3, vv, _mm512_mul_pd(a3, x3));
        _mm512_storeu_pd(acc[0] + e, x0);
        _mm512_storeu_pd(acc[1] + e, x1);
        _mm512_storeu_pd(acc[2] + e, x2);
        _mm512_storeu_pd(acc[3] + e, x3);
    }
#else
    for (int g = 0; g < 4; ++g) {
        if (alpha[g] != 1.0)
            for (int e = 0; e < kHeadDim; ++e) acc[g][e] *= alpha[g];
        for (int e = 0; e < kHeadDim; ++e) acc[g][e] += p[g] * v[e];
    }
#endif
}


inline void axpy_f64(double* acc, double p, const double* v) {
#if defined(__AVX512F__)
    __m512d pp = _mm512_set1_pd(p);
    for (int e = 0; e < kHeadDim; e += 8) {
        __m512d a = _mm512_loadu_pd(acc + e);
        __m512d b = _mm512_loadu_pd(v + e);
        _mm512_storeu_pd(acc + e, _mm512_fmadd_pd(pp, b, a));
    }
#else
    for (int e = 0; e < kHeadDim; ++e) acc[e] += p * v[e];
#endif
}

inline void axpy_f64_f32v(double* acc, double p, const float* v) {
#if defined(__AVX512F__)
    __m512d pp = _mm512_set1_pd(p);
    for (int e = 0; e < kHeadDim; e += 8) {
        __m512d a = _mm512_loadu_pd(acc + e);
        __m512d b = _mm512_cvtps_pd(_mm256_loadu_ps(v + e));
        _mm512_storeu_pd(acc + e, _mm512_fmadd_pd(pp, b, a));
    }
#else
    for (int e = 0; e < kHeadDim; ++e) acc[e] += p * static_cast<double>(v[e]);
#endif
}

// float/double mixed dot with double accumulation, float32 operands.
inline double dot_f32_f64(const float* a, const float* b) {
#if defined(__AVX512F__)
    __m512d s0 = _mm512_setzero_pd(), s1 = _mm512_setzero_pd();
    __m512d s2 = _mm512_setzero_pd(), s3 = _mm512_setzero_pd();
    for (int e = 0; e < kHeadDim; e += 16) {
        __m512 pa = _mm512_mul_ps(_mm512_loadu_ps(a + e), _mm512_loadu_ps(b + e));
        s0 = _mm512_add_pd(s0, _mm512_cvtps_pd(_mm512_castps512_ps256(pa)));
        s1 = _mm512_add_pd(s1, _mm512_cvtps_pd(_mm512_extractf32x8_ps(pa, 1)));
    }
    __m512d s = _mm512_add_pd(s0, s1);
    (void)s2; (void)s3;
    return _mm512_reduce_add_pd(s);
#else
    double s = 0.0;
    for (int e = 0; e < kHeadDim; ++e) s += static_cast<double>(a[e]) * static_cast<double>(b[e]);
    return s;
#endif
}




inline void scale_f64(double* acc, double s) {
#if defined(__AVX512F__)
    __m512d ss = _mm512_set1_pd(s);
    for (int e = 0; e < kHeadDim; e += 8)
        _mm512_storeu_pd(acc + e, _mm512_mul_pd(ss, _mm512_loadu_pd(acc + e)));
#else
    for (int e = 0; e < kHeadDim; ++e) acc[e] *= s;
#endif
}



// Convert 128 doubles to float32.
inline void f64_to_f32(const double* src, float* dst, int n) {
#if defined(__AVX512F__)
    for (int e = 0; e < n; e += 16) {
        __m512d lo = _mm512_loadu_pd(src + e);
        __m512d hi = _mm512_loadu_pd(src + e + 8);
        __m256 f0 = _mm512_cvtpd_ps(lo);
        __m256 f1 = _mm512_cvtpd_ps(hi);
        __m512 packed = _mm512_castps256_ps512(f0);
        packed = _mm512_insertf32x8(packed, f1, 1);
        _mm512_storeu_ps(dst + e, packed);
    }
#else
    for (int e = 0; e < n; ++e) dst[e] = static_cast<float>(src[e]);
#endif
}






// Deterministic parallel dispatch: calls fn(i) for i in [0, n).  Outputs are
// per-i independent, so scheduling never affects numerical results.
template <class F>
void parallel_for(std::int64_t n, int nthreads, F fn) {
    if (n <= 0) return;
    int nt = nthreads <= 1 ? 1 : nthreads;
    if (nt > n) nt = static_cast<int>(n);
    if (nt <= 1) {
        for (std::int64_t i = 0; i < n; ++i) fn(i);
        return;
    }
    std::atomic<std::int64_t> next{0};
    auto worker = [&]() {
        for (;;) {
            std::int64_t i = next.fetch_add(1);
            if (i >= n) break;
            fn(i);
        }
    };
    std::vector<std::thread> pool;
    pool.reserve(static_cast<std::size_t>(nt - 1));
    for (int t = 0; t < nt - 1; ++t) pool.emplace_back(worker);
    worker();
    for (auto& th : pool) th.join();
}

inline int hardware_threads() {
    int hc = static_cast<int>(std::thread::hardware_concurrency());
    return hc > 0 ? hc : 1;
}

// Grouped-query head layout: the 4 query heads that read kv head kh, in
// ascending query-head order.  The kernels work with this rather than
// assuming h == kh*4+g, so a custom HeadMap is honored.
struct HeadGroups {
    std::int8_t head[kNumKvHeads][kGroupSize];
    std::int8_t count[kNumKvHeads];
};

inline bool make_head_groups(const HeadMap& hm, HeadGroups* g) {
    for (int kh = 0; kh < kNumKvHeads; ++kh) g->count[kh] = 0;
    for (int h = 0; h < kNumQHeads; ++h) {
        const int kh = hm.q_to_kv[h];
        if (kh < 0 || kh >= kNumKvHeads) return false;
        if (g->count[kh] >= kGroupSize) return false;
        g->head[kh][g->count[kh]++] = static_cast<std::int8_t>(h);
    }
    for (int kh = 0; kh < kNumKvHeads; ++kh)
        if (g->count[kh] != kGroupSize) return false;
    return true;
}

}  // namespace detail
}  // namespace ringattn

#endif  // RINGATTN_INTERNAL_H_
