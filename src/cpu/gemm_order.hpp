#pragma once
#include <cstdint>

namespace pg::cpu {

// The order every host matmul kernel adds in. An element of C is a sum over k:
// CHAIN_K steps run as one chain of multiply-adds from +0.0, and the chains are
// added to C in k order. One chain over all of k would lose digits as k grows:
// 2^24 float32 ones sum to 2^24, and adding another 1 no longer changes it.
// CHAIN_K is the packed engine's KC, so every AVX2 kernel gives the same bits.
inline constexpr int64_t CHAIN_K = 256;

// The most steps one kernel call adds in order. Dispatch splits a longer k into
// halves and adds their sums, so a term is rounded about 510 + log2(k / RANGE_K)
// times at most, however long k is (docs/numerics.md).
inline constexpr int64_t RANGE_K = 256 * CHAIN_K;

} // namespace pg::cpu
