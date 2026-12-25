#include "cpu/gemm_small.hpp"

#include "cpu/gemm_order.hpp"
#include "cpu/pack.hpp"
#include "cpu/threads.hpp"

#include <cstring>
#include <immintrin.h>

#if defined(_OPENMP)
#include <omp.h>
#endif

namespace pg::cpu {

namespace {

// The light pack of B, half of the 32 KiB L1d, so a panel and the A rows that
// stream past it stay in L1 together. A panel holds as many k rows as fit, so
// k beyond that runs in blocks, and a chain cut between two is stored exactly.
constexpr int64_t PACK_BYTES = 16 * 1024;

// The k block for at most four rows of C over B read in place. Such a tile walks
// down one panel of B, a new row and often a new page per step, and the next
// panel repeats the walk one panel to the right; past about 32 rows the rows
// stop sharing the prefetcher's streams and L1 sets, and every step misses.
// Single-call diagnostic, f64 (4, 2048, 8192): 19.7 ms at 256, 8.8 at 32, 9.2
// at 16; with more rows of C the tile reuses each panel row from L1 instead,
// and the deep block saves C reloads ((96, 96, 96) 40 us at 256, 49 at 32).
constexpr int64_t SHALLOW_KB = 32;

// The rows of in-place B one column chunk may span, half of the 256 KiB L2.
constexpr int64_t CHUNK_BYTES = 128 * 1024;

// gemm_small splits the rows of C between two threads from 2^16 vector FMAs
// (m * k * n / W: a float64 64-cube or a float32 81-cube, about 11 us on one
// thread). In-process diagnostics, 6-thread setting, 100 ms samples, medians:
// float64 64-cube 11.2 us on one thread, 7.4 on two, 5.3 on four; 96-cube 35.5,
// 22.0, 12.8. The sample CV was 5 to 7 percent at one and two threads and 6 to
// 11 at four, and two already put both cubes past 2x NumPy, so the team stops
// at two; below the threshold one thread keeps cells that already pass free of
// team noise.
constexpr double TEAM_FROM = 65536.0;
constexpr int TEAM_MAX = 2;

// Prefetch distance for a crowding column-major A, in k steps, and both ends
// of the step's six values. Same diagnostic, ff at the 6-thread setting,
// median over placements: 4 steps 1.046, 8 steps 1.051, 8 with both ends
// 1.035, 12 with both ends 1.044. Each prefetch is a uop in a tile that issues
// close to four per cycle, so tiles over other layouts never carry it.
constexpr int64_t PF_STEPS = 8;

inline int64_t lesser(int64_t x, int64_t y) {
    return x < y ? x : y;
}

// Whether the six-row tile of a column-major A crowds L1. A pitch that is a
// multiple of 64 bytes reaches only 64 / gcd(pitch / 64, 64) of the 64 sets of
// the 32 KiB 8-way L1d, and kb steps of six values touch up to 2 * kb lines (a
// step that straddles a line touches two), so a tile evicts itself and the B
// rows that share its sets. Such an A is read in place over packed B panels,
// each step prefetching the columns PF_STEPS ahead, rather than copied into a
// six-row panel ahead of in-place B: the copy is a serial phase per tile and
// in-place B at a 16-byte offset splits half its vector loads across lines.
// Diagnostic, float64 64-cube, one fixed C-order reference, eight random
// 16-byte operand placements, time ratio range: one thread at_b 1.06-1.24 ->
// 1.10-1.15, ff 1.09-1.13 -> 1.07-1.10; 6-thread setting at_b 1.07-1.21 ->
// 1.06-1.12, ff 1.13-1.18 -> 1.03-1.10 (with the panel split below).
inline bool crowds_l1(int64_t pitch_bytes, int64_t kb) {
    if (pitch_bytes <= 0 || pitch_bytes % 64 != 0) {
        return false;
    }
    const int64_t lines = pitch_bytes / 64;
    int64_t g = 1;
    while (g < 64 && lines % (2 * g) == 0) {
        g *= 2;
    }
    return 2 * kb > 8 * (64 / g);
}

template <typename T>
struct simd;

template <>
struct simd<double> {
    using reg = __m256d;
    static constexpr int64_t W = 4;
    static reg zero() { return _mm256_setzero_pd(); }
    static reg load(const double* p) { return _mm256_loadu_pd(p); }
    static reg bcast(const double* p) { return _mm256_broadcast_sd(p); }
    static reg fmadd(reg x, reg y, reg acc) { return _mm256_fmadd_pd(x, y, acc); }
    static reg add(reg x, reg y) { return _mm256_add_pd(x, y); }
    // v + 0.0 is written v - (-0.0), the same IEEE operation under every rounding
    // mode and MXCSR state, because MSVC folds an intrinsic add of +0.0 to v and
    // would leak an underflowed -0.0.
    static reg plus_zero(reg v) { return _mm256_sub_pd(v, _mm256_set1_pd(-0.0)); }
    static void store(double* p, reg v) { _mm256_storeu_pd(p, v); }
    // VMASKMOV touches no memory in masked-off lanes, so a partial vector at the
    // very end of C or of a row never faults.
    static __m256i mask(int64_t live) {
        return _mm256_cmpgt_epi64(_mm256_set1_epi64x(live), _mm256_setr_epi64x(0, 1, 2, 3));
    }
    static reg load_part(const double* p, int64_t live) { return _mm256_maskload_pd(p, mask(live)); }
    static void store_part(double* p, int64_t live, reg v) { _mm256_maskstore_pd(p, mask(live), v); }
};

template <>
struct simd<float> {
    using reg = __m256;
    static constexpr int64_t W = 8;
    static reg zero() { return _mm256_setzero_ps(); }
    static reg load(const float* p) { return _mm256_loadu_ps(p); }
    static reg bcast(const float* p) { return _mm256_broadcast_ss(p); }
    static reg fmadd(reg x, reg y, reg acc) { return _mm256_fmadd_ps(x, y, acc); }
    static reg add(reg x, reg y) { return _mm256_add_ps(x, y); }
    static reg plus_zero(reg v) { return _mm256_sub_ps(v, _mm256_set1_ps(-0.0f)); }
    static void store(float* p, reg v) { _mm256_storeu_ps(p, v); }
    static __m256i mask(int64_t live) {
        return _mm256_cmpgt_epi32(_mm256_set1_epi32(static_cast<int>(live)), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
    }
    static reg load_part(const float* p, int64_t live) { return _mm256_maskload_ps(p, mask(live)); }
    static void store_part(float* p, int64_t live, reg v) { _mm256_maskstore_ps(p, mask(live), v); }
};

// Vector v of row r of an array laid out like C, whose live columns are nr. The
// pointer is formed only for a live vector, never past the end of a row; a dead
// one reads as zero and is not stored.
template <typename T>
inline typename simd<T>::reg get(const T* c, int64_t ldc, int r, int v, int64_t nr) {
    using S = simd<T>;
    const int64_t live = nr - v * S::W;
    if (live <= 0) {
        return S::zero();
    }
    const T* cr = c + r * ldc + v * S::W;
    return live >= S::W ? S::load(cr) : S::load_part(cr, live);
}

template <typename T>
inline void put(T* c, int64_t ldc, int r, int v, int64_t nr, typename simd<T>::reg x) {
    using S = simd<T>;
    const int64_t live = nr - v * S::W;
    if (live <= 0) {
        return;
    }
    T* cr = c + r * ldc + v * S::W;
    if (live >= S::W) {
        S::store(cr, x);
    } else {
        S::store_part(cr, live, x);
    }
}

// Every (row, vector) accumulator a tile shape uses: one row of 8 vectors, two
// of 4, three of 3, or up to six of 2. The accumulators are named locals and
// each row's broadcast is consumed by its FMAs at once, the microkernel's
// layout: MSVC keeps a loop-indexed accumulator array on the stack (every FMA
// loaded and stored it), and does not inline the lambdas of a compile-time
// unroll.
#define PG_TILE_ACCS(X)                                                                                      \
    X(0, 0) X(0, 1) X(0, 2) X(0, 3) X(0, 4) X(0, 5) X(0, 6) X(0, 7) X(1, 0) X(1, 1) X(1, 2) X(1, 3) X(2, 0) \
    X(2, 1) X(2, 2) X(3, 0) X(3, 1) X(4, 0) X(4, 1) X(5, 0) X(5, 1)
#define PG_DECL(r, v) [[maybe_unused]] typename S::reg c##r##v = S::zero();
#define PG_START(r, v)                                                                                       \
    if constexpr (r < MR && v < NV) {                                                                        \
        c##r##v = get(wait, ldc, r, v, nr);                                                                  \
    }
#define PG_JOIN(r, v)                                                                                        \
    if constexpr (r < MR && v < NV) {                                                                        \
        c##r##v = S::add(get(c, ldc, r, v, nr), c##r##v);                                                    \
    }
#define PG_ZERO(r, v)                                                                                        \
    if constexpr (r < MR && v < NV) {                                                                        \
        c##r##v = S::plus_zero(c##r##v);                                                                     \
    }
#define PG_PUT(r, v)                                                                                         \
    if constexpr (r < MR && v < NV) {                                                                        \
        put(to, ldc, r, v, nr, c##r##v);                                                                     \
    }
#define PG_B(v)                                                                                              \
    if constexpr (v < NV) {                                                                                  \
        b##v = S::load(bq + v * S::W);                                                                       \
    }
#define PG_F(r, v)                                                                                           \
    if constexpr (v < NV) {                                                                                  \
        c##r##v = S::fmadd(av, b##v, c##r##v);                                                               \
    }
#define PG_ROW(r, fmas)                                                                                      \
    if constexpr (r < MR) {                                                                                  \
        av = S::bcast(ap + r * rs_a);                                                                        \
        fmas                                                                                                 \
    }

// Which piece of its chain a tile runs. first starts the chain from +0.0, not
// from what an earlier k block left in wait. last ends it: the first chain is
// stored to C with the final + 0.0, and a later one is added to C.
struct piece {
    bool first, last, later;
};

// One MR x (NV vectors) tile of C over kb steps of one chain. a is the tile's
// first A row at the first of those k columns; row p of the B panel is
// bp + p * ldb, NV full vectors wide. nr is the live column count, so the
// panel's padded columns are never stored. ONE marks a sum of a single tile call
// per element: the chains start from +0.0 in registers and take the final + 0.0
// unconditionally, since the run-time checks cost a branch or two per
// accumulator at both ends of the tile (out=, float64 16-cube 341 -> 305 ns,
// float32 32-cube 988 -> 907).
template <typename T, int MR, int NV, bool ONE, bool PF>
void tile(const T* a, int64_t rs_a, int64_t cs_a, const T* bp, int64_t ldb, T* c, int64_t ldc, int64_t kb, int64_t nr,
          piece at, T* wait) {
    using S = simd<T>;
    static_assert(MR >= 1 && MR <= 6 && NV >= 1 && NV <= (MR == 1 ? 8 : MR == 2 ? 4 : MR == 3 ? 3 : 2));
    PG_TILE_ACCS(PG_DECL)
    if (!ONE && !at.first) {
        PG_TILE_ACCS(PG_START)
    }
    [[maybe_unused]] typename S::reg b0, b1, b2, b3, b4, b5, b6, b7;
    typename S::reg av;
    [[maybe_unused]] const int64_t ahead = PF_STEPS * cs_a;
    for (int64_t p = 0; p < kb; ++p) {
        const T* bq = bp + p * ldb;
        const T* ap = a + p * cs_a;
        if constexpr (PF) {
            _mm_prefetch(reinterpret_cast<const char*>(ap + ahead), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(ap + ahead + (MR - 1)), _MM_HINT_T0);
        }
        PG_B(0) PG_B(1) PG_B(2) PG_B(3) PG_B(4) PG_B(5) PG_B(6) PG_B(7)
        PG_ROW(0, PG_F(0, 0) PG_F(0, 1) PG_F(0, 2) PG_F(0, 3) PG_F(0, 4) PG_F(0, 5) PG_F(0, 6) PG_F(0, 7))
        PG_ROW(1, PG_F(1, 0) PG_F(1, 1) PG_F(1, 2) PG_F(1, 3))
        PG_ROW(2, PG_F(2, 0) PG_F(2, 1) PG_F(2, 2))
        PG_ROW(3, PG_F(3, 0) PG_F(3, 1))
        PG_ROW(4, PG_F(4, 0) PG_F(4, 1))
        PG_ROW(5, PG_F(5, 0) PG_F(5, 1))
    }
    if (!ONE && at.last && at.later) {
        PG_TILE_ACCS(PG_JOIN)
    } else if (ONE || at.last) {
        PG_TILE_ACCS(PG_ZERO)
    }
    T* const to = ONE || at.last ? c : wait;
    PG_TILE_ACCS(PG_PUT)
}

#undef PG_TILE_ACCS
#undef PG_DECL
#undef PG_START
#undef PG_JOIN
#undef PG_ZERO
#undef PG_PUT
#undef PG_B
#undef PG_F
#undef PG_ROW

// The chains that a k block of kb steps touches, in order: how many of its steps
// belong to each, and where a chain that the block cuts waits for the next one,
// a scratch laid out like C, or C itself for the first chain. A block holds at
// most 512 steps, so it touches three at most.
template <typename T>
struct kblock {
    int64_t kb;
    bool one; // the block is the whole sum, in one chain
    int count = 0;
    struct {
        int64_t steps;
        T* wait;
        piece at;
    } chains[3];

    // Steps [p0, p0 + kb) of a sum over k steps into c.
    kblock(T* c, T* part, int64_t p0, int64_t kb_, int64_t k) : kb(kb_), one(kb_ == k && k <= CHAIN_K) {
        for (int64_t p = p0; !one && p < p0 + kb; p += chains[count++].steps) {
            const int64_t done = p % CHAIN_K;
            const int64_t steps = lesser(CHAIN_K - done, p0 + kb - p);
            const piece at{done == 0, done + steps == CHAIN_K || p + steps == k, p >= CHAIN_K};
            chains[count] = {steps, at.later && !(at.first && at.last) ? part : c, at};
        }
    }
};

// A row tile over a block that is not the whole sum, chain by chain. c and wait
// are the arrays themselves, and off the tile's place in both.
template <typename T, int MR, int NV, bool PF>
void chains(const T* a, int64_t rs_a, int64_t cs_a, const T* bp, int64_t ldb, T* c, int64_t ldc, int64_t off,
            int64_t nr, const kblock<T>& bk) {
    int64_t q = 0;
    for (int i = 0; i < bk.count; ++i) {
        const auto& ch = bk.chains[i];
        tile<T, MR, NV, false, PF>(a + q * cs_a, rs_a, cs_a, bp + q * ldb, ldb, c + off, ldc, ch.steps, nr, ch.at,
                                   ch.wait + off);
        q += ch.steps;
    }
}

// The row tile for the last mr < MR rows of C.
template <typename T, int MR, int NV, bool PF = false>
void rows(int64_t mr, const T* a, int64_t rs_a, int64_t cs_a, const T* bp, int64_t ldb, T* c, int64_t ldc, int64_t off,
          int64_t nr, const kblock<T>& bk) {
    if constexpr (MR > 1) {
        if (mr < MR) {
            rows<T, MR - 1, NV, PF>(mr, a, rs_a, cs_a, bp, ldb, c, ldc, off, nr, bk);
            return;
        }
    }
    if (bk.one) {
        tile<T, MR, NV, true, PF>(a, rs_a, cs_a, bp, ldb, c + off, ldc, bk.kb, nr, piece{}, nullptr);
    } else {
        chains<T, MR, NV, PF>(a, rs_a, cs_a, bp, ldb, c, ldc, off, nr, bk);
    }
}

// The light pack of unit-stride rows, a vector at a time: whole vectors are
// copied, a partial one comes through a masked load whose dead lanes read as
// zero, and the vectors past nr are zero. Element by element it cost about a
// third of a float32 12-cube (out= 263 -> 182 ns, 20-cube 590 -> 476).
template <typename T, int NV>
void pack_rows(T* dst, const T* src, int64_t rs, int64_t kb, int64_t nr) {
    using S = simd<T>;
    for (int64_t p = 0; p < kb; ++p) {
        const T* s = src + p * rs;
        T* d = dst + p * NV * S::W;
        for (int v = 0; v < NV; ++v) {
            const int64_t live = nr - v * S::W;
            const typename S::reg x = live >= S::W ? S::load(s + v * S::W)
                                      : live > 0   ? S::load_part(s + v * S::W, live)
                                                   : S::zero();
            S::store(d + v * S::W, x);
        }
    }
}

// Copies kb x nr of B into a panel of width columns, zero-padding the rest, so
// the tile loads full vectors from any layout. The source is read along its
// nearer stride: walking the far one touches a new line per element, and at a
// power-of-two row pitch those lines share one L1 set.
template <typename T>
void light_pack(T* dst, const T* src, int64_t rs, int64_t cs, int64_t kb, int64_t nr, int64_t width) {
    if ((cs < 0 ? -cs : cs) <= (rs < 0 ? -rs : rs)) {
        for (int64_t p = 0; p < kb; ++p) {
            for (int64_t j = 0; j < nr; ++j) {
                dst[p * width + j] = src[p * rs + j * cs];
            }
        }
    } else {
        for (int64_t j = 0; j < nr; ++j) {
            for (int64_t p = 0; p < kb; ++p) {
                dst[p * width + j] = src[p * rs + j * cs];
            }
        }
    }
    for (int64_t p = 0; p < kb; ++p) {
        for (int64_t j = nr; j < width; ++j) {
            dst[p * width + j] = T(0);
        }
    }
}

// k blocks outermost, so a block's rows of B serve every panel and row tile
// before the next block is read. B read in place (unit-stride rows; only a
// partial last panel is packed) is swept in column chunks whose rows of B stay
// in L2, row tiles outside panels, so C is written in row segments: walking
// panels outside row tiles wrote C in 64-byte column strips, and a line that
// straddles two strips was fetched twice (single-call diagnostic, f64
// (2000, 4, 2000), one thread: 1.24x the old packed path's time by strips,
// 0.28x by chunks).
// Strided B, and unit-stride B rows under a crowding column-major A, are packed
// one panel at a time and reused by every row tile; a
// column-major B in two-vector panels goes through the packed engine's
// in-register transposes instead, since the element walk cost a float32
// 64-cube 1.24x the C-order operands' time and the transposes 1.03x
// (kernel-only, layouts interleaved, one thread).
template <typename T, int MR, int NV>
void drive(const T* a, int64_t rs_a, int64_t cs_a, const T* b, int64_t rs_b, int64_t cs_b, T* c, int64_t ldc,
           T* part, int64_t m, int64_t k, int64_t n) {
    constexpr int64_t NR = NV * simd<T>::W;
    constexpr int64_t KB = PACK_BYTES / static_cast<int64_t>(sizeof(T)) / NR;
    static_assert(MR <= 4 || KB % CHAIN_K == 0, "more than four rows never cut a chain, so they need no part");
    alignas(32) T buf[KB * NR];
    [[maybe_unused]] const int64_t pitch = (cs_a < 0 ? -cs_a : cs_a) * static_cast<int64_t>(sizeof(T));
    const int64_t depth = cs_b == 1 && m <= 4 ? lesser(KB, SHALLOW_KB) : KB;
    for (int64_t p0 = 0; p0 < k; p0 += depth) {
        const int64_t kb = lesser(depth, k - p0);
        const kblock<T> bk(c, part, p0, kb, k);
        const bool crowded = rs_a == 1 && cs_a != 1 && crowds_l1(pitch, kb);
        if (cs_b == 1 && !(crowded && MR == 6)) {
            const int64_t full = n - n % NR;
            if (full < n) {
                pack_rows<T, NV>(buf, b + p0 * rs_b + full, rs_b, kb, n - full);
            }
            // The division is skipped when all of B fits one chunk: a 64-bit
            // divide costs about 11 ns of a 16-cube's 250 (paired diagnostic).
            const int64_t row_bytes = kb * static_cast<int64_t>(sizeof(T));
            const int64_t fit = n * row_bytes <= CHUNK_BYTES ? n : CHUNK_BYTES / row_bytes / NR * NR;
            const int64_t jb = fit > NR ? fit : NR;
            for (int64_t j1 = 0; j1 < n; j1 += jb) {
                const int64_t j2 = lesser(j1 + jb, n);
                for (int64_t i0 = 0; i0 < m; i0 += MR) {
                    const int64_t mr = lesser(MR, m - i0);
                    const T* ai = a + i0 * rs_a + p0 * cs_a;
                    for (int64_t j0 = j1; j0 < j2; j0 += NR) {
                        const bool edge = j0 >= full;
                        rows<T, MR, NV>(mr, ai, rs_a, cs_a, edge ? buf : b + p0 * rs_b + j0, edge ? NR : rs_b, c, ldc,
                                        i0 * ldc + j0, lesser(NR, n - j0), bk);
                    }
                }
            }
            continue;
        }
        for (int64_t j0 = 0; j0 < n; j0 += NR) {
            const int64_t nr = lesser(NR, n - j0);
            if constexpr (NV == 2) {
                if (rs_b == 1 || cs_b == 1) {
                    pack_b_panels<NR, T>(buf, b + p0 * rs_b + j0 * cs_b, rs_b, cs_b, kb, nr, 0, 1);
                } else {
                    light_pack(buf, b + p0 * rs_b + j0 * cs_b, rs_b, cs_b, kb, nr, NR);
                }
            } else {
                light_pack(buf, b + p0 * rs_b + j0 * cs_b, rs_b, cs_b, kb, nr, NR);
            }
            for (int64_t i0 = 0; i0 < m; i0 += MR) {
                if (crowded) {
                    rows<T, MR, NV, true>(lesser(MR, m - i0), a + i0 * rs_a + p0 * cs_a, rs_a, cs_a, buf, NR, c, ldc,
                                          i0 * ldc + j0, nr, bk);
                } else {
                    rows<T, MR, NV>(lesser(MR, m - i0), a + i0 * rs_a + p0 * cs_a, rs_a, cs_a, buf, NR, c, ldc,
                                    i0 * ldc + j0, nr, bk);
                }
            }
        }
    }
}

// The narrowest panel that covers n, so a short row of C does not pay for
// columns it does not have.
template <typename T, int MR, int NV>
void widths(int64_t nv, const T* a, int64_t rs_a, int64_t cs_a, const T* b, int64_t rs_b, int64_t cs_b, T* c,
            int64_t ldc, T* part, int64_t m, int64_t k, int64_t n) {
    if constexpr (NV > 1) {
        if (nv < NV) {
            widths<T, MR, NV - 1>(nv, a, rs_a, cs_a, b, rs_b, cs_b, c, ldc, part, m, k, n);
            return;
        }
    }
    drive<T, MR, NV>(a, rs_a, cs_a, b, rs_b, cs_b, c, ldc, part, m, k, n);
}

} // namespace

// Tiles: 6 x 2 vectors is the packed microkernel's 12 accumulators plus two B
// registers and a broadcast, 15 of the 16 ymm. Fewer rows get wider tiles so at
// least 8 independent chains cover the 4-cycle FMA latency on both FMA ports:
// 1 x 8 (B straight from memory), 2 x 4, 3 x 3, and 4 x 2, the widest four-row
// tile that leaves the register file a spare.
template <typename T>
void gemm_small_ldc(const T* a, int64_t rs_a, int64_t cs_a, const T* b, int64_t rs_b, int64_t cs_b, T* c,
                    int64_t ldc, T* part, int64_t m, int64_t k, int64_t n) {
    if (m <= 0 || n <= 0) {
        return;
    }
    if (k <= 0) {
        for (int64_t i = 0; i < m; ++i) {
            std::memset(c + i * ldc, 0, static_cast<size_t>(n) * sizeof(T));
        }
        return;
    }
    const int64_t nv = (n + simd<T>::W - 1) / simd<T>::W;
    switch (m) {
    case 1:
        widths<T, 1, 8>(nv, a, rs_a, cs_a, b, rs_b, cs_b, c, ldc, part, m, k, n);
        break;
    case 2:
        widths<T, 2, 4>(nv, a, rs_a, cs_a, b, rs_b, cs_b, c, ldc, part, m, k, n);
        break;
    case 3:
        widths<T, 3, 3>(nv, a, rs_a, cs_a, b, rs_b, cs_b, c, ldc, part, m, k, n);
        break;
    case 4:
        widths<T, 4, 2>(nv, a, rs_a, cs_a, b, rs_b, cs_b, c, ldc, part, m, k, n);
        break;
    default:
        widths<T, 6, 2>(nv, a, rs_a, cs_a, b, rs_b, cs_b, c, ldc, part, m, k, n);
        break;
    }
}

template <typename T>
void gemm_small(const T* a, int64_t rs_a, int64_t cs_a, const T* b, int64_t rs_b, int64_t cs_b, T* c, int64_t m,
                int64_t k, int64_t n) {
    // Threads take whole six-row tiles or whole two-vector panels of C, so each
    // keeps the tile shapes a single thread would use and every element its
    // one chain.
    constexpr int64_t MR = 6;
    constexpr int64_t NR = 2 * simd<T>::W;
    const int64_t units = (m + MR - 1) / MR;
    const double fmas = static_cast<double>(m) * static_cast<double>(k) * static_cast<double>(n) / simd<T>::W;
    const int nt = team_size(fmas, TEAM_FROM, TEAM_FROM / TEAM_MAX, lesser(units, TEAM_MAX));
    // Dispatch sends k <= 96 here, so only a direct call allocates.
    T* const part = k > CHAIN_K ? new T[static_cast<size_t>(m) * static_cast<size_t>(n)] : nullptr;
    if (nt <= 1) {
        gemm_small_ldc<T>(a, rs_a, cs_a, b, rs_b, cs_b, c, n, part, m, k, n);
        delete[] part;
        return;
    }
    const int64_t panels = (n + NR - 1) / NR;
    // A column-major operand is packed (B) or read across all of its columns (A)
    // per panel, so a row split had both members pack all of B, and six-row
    // tiles split a 64-row C 30 / 34. Panels split evenly halve both. Odd panel
    // counts stay on rows, which split more evenly there. Diagnostic, 6-thread
    // setting, paired against C order in one process: float64 64-cube a_bt
    // 0.97 -> 0.91, ff 1.08 -> 1.00; 72-cube (nine panels) rows a_bt 1.00 and
    // ff 1.03, panels 1.03 and 1.06; float32 (90, 96, 65) (five panels) rows
    // 1.05 / 1.08, panels 1.15 / 1.19.
    const bool cols = panels % nt == 0 && ((rs_b == 1 && cs_b != 1) || (rs_a == 1 && cs_a != 1));
    const unsigned csr = mxcsr();
#if defined(_OPENMP)
#pragma omp parallel num_threads(nt)
#endif
    {
        const mxcsr_scope fp(csr);
#if defined(_OPENMP)
        const int64_t t = omp_get_thread_num(), team = omp_get_num_threads();
#else
        const int64_t t = 0, team = 1;
#endif
        if (cols) {
            const int64_t j0 = lesser(n, panels * t / team * NR);
            const int64_t j1 = lesser(n, panels * (t + 1) / team * NR);
            if (j0 < j1) {
                gemm_small_ldc<T>(a, rs_a, cs_a, b + j0 * cs_b, rs_b, cs_b, c + j0, n, part ? part + j0 : nullptr, m, k,
                                  j1 - j0);
            }
        } else {
            const int64_t i0 = units * t / team * MR;
            const int64_t i1 = lesser(m, units * (t + 1) / team * MR);
            if (i0 < i1) {
                gemm_small_ldc<T>(a + i0 * rs_a, rs_a, cs_a, b, rs_b, cs_b, c + i0 * n, n,
                                  part ? part + i0 * n : nullptr, i1 - i0, k, n);
            }
        }
    }
    delete[] part;
}

template void gemm_small<float>(const float*, int64_t, int64_t, const float*, int64_t, int64_t, float*, int64_t, int64_t, int64_t);
template void gemm_small<double>(const double*, int64_t, int64_t, const double*, int64_t, int64_t, double*, int64_t, int64_t, int64_t);
template void gemm_small_ldc<float>(const float*, int64_t, int64_t, const float*, int64_t, int64_t, float*, int64_t, float*, int64_t, int64_t, int64_t);
template void gemm_small_ldc<double>(const double*, int64_t, int64_t, const double*, int64_t, int64_t, double*, int64_t, double*, int64_t, int64_t, int64_t);

} // namespace pg::cpu
