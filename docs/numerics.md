# Numerics

Peregrine stands in for a few NumPy calls, so this page says exactly how far a
result may be from the right one, and where that number comes from. The test
suite holds every kernel to it, and `python -m peregrine.check` tries the main
promises on your own machine.

## The same bits every time

On the CPU, an operation gives the same bits on any number of threads. Each
output element is computed by one chain of operations, in an order that depends
only on the shapes, and threads only decide who computes which elements. The
same goes for memory layout: a matmul of Fortran-ordered inputs, transposed views
or negative strides has the bits of the C-ordered product. The tests run every
operation on 1 to 8 threads.

This holds for one build of Peregrine on any CPU with AVX2 and FMA. Without them
it uses plain kernels that keep the same bounds, and the larger products have
other bits. On the GPU the order of adding belongs to cuBLAS.

## How close a matmul is

For `got = pg.matmul(a, b)` on the CPU, with inner dimension `k`:

    |got - exact| <= min(k, 280) * eps * (|a| @ |b|) + k * s

`exact` is the product without any rounding, `eps` is 2^-23 in float32 and 2^-52
in float64, and `s` is the smallest subnormal number of the dtype. The factor
stops at 280 however long `k` is. In a plain loop it grows with `k`, and float32
runs out of digits: the sum of 33,554,432 ones stops at 16,777,216, because
adding another 1 no longer changes it.

It follows from the order Peregrine adds in. An element is a sum of `k`
products. Every 256 of them go through one chain of fused multiply-adds that
starts from zero, and the chains' sums are added in order, up to 256 chains. A
longer `k` is cut in half until the pieces are that short, and the halves' sums
are added. So a product is rounded at most 256 times in its chain, 255 times
while the chains are added, and once for each time `k` was halved. That is 511
roundings up to `k` = 65,536 and one more for each doubling after that. Each is
off by at most half an `eps`, so the total stays under 280 `eps` for any `k` up
to 2^64 (Higham, *Accuracy and Stability of Numerical Algorithms*, section 3.1).
The last term covers products too small for the dtype, which are rounded to a
whole number of `s`.

NumPy leaves the order to its BLAS library. In any order at all, the error is at
most `k * eps * (|a| @ |b|)` (Higham, section 3.5), so two results can differ by
the two bounds together. That's what the suite allows when it compares float64
with NumPy. It compares float32 with the float64 product.

`tests/test_accuracy.py` checks the bound against exact arithmetic, on long thin
products with random, all-positive and constant operands, and on operands chosen
to nearly reach it. Random signs alone would miss a bad order, since their
rounding errors cancel.

A product that runs on the GPU is only held to the bound for any order.

## Sums and means

    sum:   |got - exact| <= 90 * eps * sum(|a|)
    mean:  |got - exact| <= 90 * eps * sum(|a|) / count + s

With `axis=None` and `axis=1` the elements are added in a pairwise tree whose
leaves hold up to 128 of them. Along `axis=0`, blocks of 128 rows are added in
order and the blocks are combined pairwise. An element is rounded at most 127
times in its block and once for each level above it, which stays under 90 `eps`
for any size that fits in memory.

## The fused operations

`fma3(x, y, z)` is the exact `x*y + z` rounded once, so no float is closer.
NumPy's `x*y + z` rounds the product and then the sum, and the two can differ by

    |got - numpy| <= eps * (|x*y| + |numpy|) + 2 * s

When `x*y` nearly cancels `z` that is most of the result. With
`x = y = 1 + 2^-30` and `z = -(1 + 2^-29)` in float64, `fma3` gives 2^-60, which
is exact, and NumPy gives 0.

`axpby` and `scaled_relu` round wherever NumPy's expressions do, so on the CPU
their results equal `a*x + b*y` and `np.maximum(scale*x, 0)` exactly. On the GPU
`axpby` may be fused, and is held to the bound above with both products in it.

`transpose` moves values and computes nothing.

## What is never changed for speed

**No fast-math.** The library is compiled with `/fp:precise` on MSVC and the
default floating-point model on GCC and Clang, never with `/fp:fast`,
`-ffast-math` or `-funsafe-math-optimizations`. The compiler may not reorder
sums, assume values are finite, or drop signed zeros.

**NaN and Inf land where NumPy puts them.** A NaN or an infinity in the inputs
gives a NaN or an infinity of the same sign at the same places as the matching
NumPy expression. `scaled_relu` keeps a NaN the way `np.maximum` does. When
several NaNs meet in one element of a fused operation, the result carries the
payload of the first one in the written expression, quieted, whatever the
array's alignment or the thread count. Which payload survives inside a matmul or
a reduction isn't promised.

**The floating-point mode is left alone.** Peregrine doesn't turn on
flush-to-zero or denormals-are-zero. If the calling thread has turned them on,
the worker threads take over its mode for the call, so the result is the one a
single thread would give.

**float64 matmul never goes to the GPU by itself.** The RTX 3060 Laptop GPU runs
float64 at 1/64 of its float32 rate, slower than the CPU. GPU float32 products
use full float32 arithmetic; TF32 is off unless `PEREGRINE_ALLOW_TF32` is set.

## Dtypes

| Inputs | Result |
|---|---|
| float32 and float32 | float32 |
| float64 and float64 | float64 |
| float32 and float64 | float64 |
| an integer and a float | NumPy's promotion (int8, int16, uint8 and uint16 with float32 give float32; other pairs give float64) |
| two integers | float64 (NumPy keeps an integer type; Peregrine is a floating-point library) |
| bool, float16, complex, object | `TypeError` naming the dtype |

## Edge cases

- `(m, 0) @ (0, n)` returns zeros and `(0, k) @ (k, n)` returns an empty
  `(0, n)` array, as NumPy does.
- A matmul whose every product underflows to -0.0 returns +0.0, as NumPy does,
  because the accumulation starts from +0.0.
- `mean` over an empty axis returns NaN with NumPy's "Mean of empty slice"
  warning.
- The sizes the first kernel got wrong in 2025 (1, 3, 7, 50, 250, 333, 750) stay
  in the test grid for both dtypes.
