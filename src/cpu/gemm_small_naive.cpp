#include "cpu/gemm_small.hpp"

#include "cpu/gemm_order.hpp"

#include <algorithm>
#include <cmath>

namespace pg::cpu {

// The scalar twin of gemm_small_avx2.cpp and the reference its bits are held
// to: std::fma rounds once, as VFMADD does, and C starts at +0.0, so a chain
// that underflowed to -0.0 still lands as +0.0.
template <typename T>
void gemm_small_ldc_naive(const T* a, int64_t rs_a, int64_t cs_a, const T* b, int64_t rs_b, int64_t cs_b, T* c,
                          int64_t ldc, int64_t m, int64_t k, int64_t n) {
    constexpr int64_t W = 512;
    T sum[W];
    for (int64_t i = 0; i < m; ++i) {
        for (int64_t j0 = 0; j0 < n; j0 += W) {
            const int64_t w = std::min(W, n - j0);
            T* ci = c + i * ldc + j0;
            std::fill_n(ci, w, T(0));
            for (int64_t p0 = 0; p0 < k; p0 += CHAIN_K) {
                const int64_t p1 = std::min(p0 + CHAIN_K, k);
                std::fill_n(sum, w, T(0));
                for (int64_t p = p0; p < p1; ++p) {
                    const T aip = a[i * rs_a + p * cs_a];
                    const T* bp = b + p * rs_b + j0 * cs_b;
                    for (int64_t j = 0; j < w; ++j) {
                        sum[j] = std::fma(aip, bp[j * cs_b], sum[j]);
                    }
                }
                for (int64_t j = 0; j < w; ++j) {
                    ci[j] += sum[j];
                }
            }
        }
    }
}

template <typename T>
void gemm_small_naive(const T* a, int64_t rs_a, int64_t cs_a, const T* b, int64_t rs_b, int64_t cs_b, T* c,
                      int64_t m, int64_t k, int64_t n) {
    gemm_small_ldc_naive<T>(a, rs_a, cs_a, b, rs_b, cs_b, c, n, m, k, n);
}

template void gemm_small_naive<float>(const float*, int64_t, int64_t, const float*, int64_t, int64_t, float*, int64_t, int64_t, int64_t);
template void gemm_small_naive<double>(const double*, int64_t, int64_t, const double*, int64_t, int64_t, double*, int64_t, int64_t, int64_t);
template void gemm_small_ldc_naive<float>(const float*, int64_t, int64_t, const float*, int64_t, int64_t, float*, int64_t, int64_t, int64_t, int64_t);
template void gemm_small_ldc_naive<double>(const double*, int64_t, int64_t, const double*, int64_t, int64_t, double*, int64_t, int64_t, int64_t, int64_t);

} // namespace pg::cpu
