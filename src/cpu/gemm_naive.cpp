#include "cpu/gemm_naive.hpp"

#include "cpu/gemm_order.hpp"
#include "cpu/threads.hpp"

#include <algorithm>
#include <cstring>

namespace pg::cpu {

template <typename T>
void gemm_naive(const T* a, int64_t rs_a, int64_t cs_a, const T* b, int64_t rs_b, int64_t cs_b,
                T* c, int64_t m, int64_t k, int64_t n) {
    if (m == 0 || n == 0) {
        return;
    }
    std::memset(c, 0, static_cast<size_t>(m) * static_cast<size_t>(n) * sizeof(T));
    if (k == 0) {
        return; // NumPy semantics: (m, 0) @ (0, n) is an m x n zero matrix
    }

    // The columns of C one chain sums at a time, on the stack.
    constexpr int64_t W = 512;

    const int nt = call_threads();
    const unsigned csr = mxcsr();
#if defined(_OPENMP)
#pragma omp parallel num_threads(nt) if(nt > 1)
#endif
    {
        const mxcsr_scope fp(csr);
        T sum[W];
#if defined(_OPENMP)
#pragma omp for schedule(static)
#endif
        for (int64_t i = 0; i < m; ++i) {
            for (int64_t j0 = 0; j0 < n; j0 += W) {
                const int64_t w = std::min(W, n - j0);
                T* ci = c + i * n + j0;
                for (int64_t p0 = 0; p0 < k; p0 += CHAIN_K) {
                    const int64_t p1 = std::min(p0 + CHAIN_K, k);
                    std::fill_n(sum, w, T(0));
                    for (int64_t p = p0; p < p1; ++p) {
                        const T aval = a[i * rs_a + p * cs_a];
                        const T* bp = b + p * rs_b + j0 * cs_b;
                        // The same arithmetic either way; the unit-stride form is
                        // the one the compiler vectorizes.
                        if (cs_b == 1) {
                            for (int64_t j = 0; j < w; ++j) {
                                sum[j] += aval * bp[j];
                            }
                        } else {
                            for (int64_t j = 0; j < w; ++j) {
                                sum[j] += aval * bp[j * cs_b];
                            }
                        }
                    }
                    for (int64_t j = 0; j < w; ++j) {
                        ci[j] += sum[j];
                    }
                }
            }
        }
    }
}

template void gemm_naive<float>(const float*, int64_t, int64_t, const float*, int64_t, int64_t,
                                float*, int64_t, int64_t, int64_t);
template void gemm_naive<double>(const double*, int64_t, int64_t, const double*, int64_t, int64_t,
                                 double*, int64_t, int64_t, int64_t);

} // namespace pg::cpu
