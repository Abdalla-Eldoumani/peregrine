# Peregrine

Peregrine multiplies NumPy arrays, and the answer has the same bits on one thread as on eight, in whatever memory order you hand it the arrays. It's a small linear algebra library for Python code that has to give the same numbers on every run, with its own AVX2 kernels in C++ and an optional CUDA backend.

NumPy's answer moves in the last digits. On a two-core Xeon server, going from one thread to two changed 752,315 of the 1,000,000 numbers in its float32 product of two 1000x1000 matrices. Peregrine's didn't change at all.

![Share of one core's peak against matrix size, Peregrine above NumPy with OpenBLAS at every size](https://raw.githubusercontent.com/Abdalla-Eldoumani/peregrine/main/benchmarks/results/one_thread_share_of_peak.png)

<!-- report:one_core -->
This is one core of an Intel Core i7-10750H, with version 3.1.0. At 2048x2048 in float32, Peregrine runs at 89% of the fastest the chip can do fused multiply-adds, and OpenBLAS, which NumPy uses, runs at 87%. In float64 it's 85% and 81%. Both returned a new array, which cost NumPy new pages from Windows every time while Peregrine reused a freed one, so part of the gap is memory.
<!-- /report:one_core -->

That laptop CPU has AVX2 and no AVX-512. On a CPU with AVX-512, NumPy's OpenBLAS uses it and Peregrine doesn't yet, so NumPy is the faster one at matrix multiply there.

## Try it

`peregrine` on PyPI is someone else's blog system for Django, so install this one from the repo. pip builds it from source, which takes an x86-64 machine and a C++20 compiler (GCC or Visual Studio 2022).

```bash
pip install git+https://github.com/Abdalla-Eldoumani/peregrine
python -m peregrine.check
```

The second command tries the promises on your own machine. It runs every operation on 1 to 8 threads and compares the bits, measures the error of long products against exact arithmetic, and forks a process after a threaded product. On a two-core Xeon server it took 19 seconds of processor time and printed this, ending with `All three hold`.

```
Peregrine 3.2.0, NumPy 2.5.5, 2 CPUs
The same calls on 1 to 8 threads, in C and in Fortran order
  peregrine  0 of 60 results change with the thread count, 0 of 22 with the memory order
  numpy      20 of 44 results change with the thread count, 5 of 22 with the memory order
Error of long products against exact arithmetic, in eps * (|a| @ |b|)
  float32  X.T @ X, X normal, 1,000,000 x 2            peregrine   0.54  numpy   9.70  bound 280
  float32  a dot product of 1,000,000 values in [0, 1) peregrine   0.42  numpy   5.15  bound 280
  float32  1,000,000 copies of 0.1, squared and added  peregrine   6.80  numpy 354.14  bound 280
  float32  random shapes                               peregrine   4.17  numpy   5.98  bound 280
  float64  X.T @ X, X normal, 1,000,000 x 2            peregrine   0.34  numpy   9.15  bound 280
  float64  a dot product of 1,000,000 values in [0, 1) peregrine   0.30  numpy   3.45  bound 280
  float64  1,000,000 copies of 0.1, squared and added  peregrine  23.44  numpy  82.24  bound 280
  float64  random shapes                               peregrine   3.56  numpy   5.79  bound 280
  float32  33,554,432 ones times ones: 33,554,432
Fork after a product on 4 threads: the child's product has the same bits
```

## Use it

```python
import numpy as np
import peregrine as pg

rng = np.random.default_rng(0)
a, b = rng.random((500, 300)), rng.random((300, 400))

c = pg.matmul(a, b)              # a @ b
pg.matmul(a, b, out=c)           # the same, into an array you already have
pg.sum(c, axis=0)                # also pg.mean and pg.transpose
pg.axpby(a, a, a=2.0, b=-0.5)    # 2*a - 0.5*a in one pass
pg.fma3(a, a, a)                 # a*a + a, rounded once
pg.scaled_relu(a, scale=3.0)     # maximum(3*a, 0)
```

It takes two-dimensional float32 and float64 arrays, reads them in place, and gives back ordinary NumPy arrays. `pg.set_num_threads(n)` or the `PEREGRINE_NUM_THREADS` variable sets the thread count, which is otherwise one per core. On Linux, a process forked after importing Peregrine runs its calls on one thread.

For an NVIDIA GPU, add `--config-settings=cmake.define.PG_ENABLE_CUDA=ON` to the install, with the CUDA Toolkit 12.8 in place. `pg.to_device(a)` puts an array on the GPU and a product of two such arrays runs there. After `pg.calibrate()`, large float32 products of ordinary arrays go to the GPU by themselves when that's faster on your machine.

## How it works

Each number in a product is a sum, and with floats the order you add in changes the last digits. NumPy's OpenBLAS cuts that sum in different places when the thread count changes. Peregrine always adds in one order. 256 steps go through a single chain of fused multiply-adds, and the chains are added one after another. Threads only split up which numbers they compute.

That order also keeps long products accurate. Add up ones in a float32 total and it stops at 16,777,216. With short chains the error stays under a bound that doesn't grow with the length, and [docs/numerics.md](https://github.com/Abdalla-Eldoumani/peregrine/blob/main/docs/numerics.md) has the proof.

The shapes pick the kernel. Small products are computed straight from your arrays, long thin ones are read once from end to end, and the rest go through a packed kernel laid out like BLIS. A CPU without AVX2 gets a plain loop. [docs/architecture.md](https://github.com/Abdalla-Eldoumani/peregrine/blob/main/docs/architecture.md) goes through the pieces.

## How fast it is

<!-- report:headline -->
Median times of Peregrine 3.1.0 and NumPy 2.5.4 with OpenBLAS, six threads each, on an Intel Core i7-10750H with an NVIDIA GeForce RTX 3060 Laptop GPU. The ratio is NumPy's time divided by Peregrine's. Each call returned a new array, except fma3, which wrote into one it was given. From 512 KiB up Peregrine reuses an array that was freed and NumPy gets new pages from Windows every time, so part of the gap at 512 and above is memory. Where the timings never settled, the ratio is the range over the runs, marked noisy.

| operation | dtype | shape | NumPy | Peregrine | ratio |
|---|---|---|---|---|---|
| matmul | float32 | 64x64x64 | 9.40 us | 5.29 us | 1.78x |
| matmul | float32 | 512x512x512 | 813 us | 519 us | 1.57x |
| matmul | float32 | 2048x2048x2048 | - | - | 1.13x to 1.16x (noisy) |
| matmul | float64 | 64x64x64 | 15.1 us | 6.98 us | 2.19x |
| matmul | float64 | 512x512x512 | 1.55 ms | 1.11 ms | 1.40x |
| matmul | float64 | 2048x2048x2048 | 77.6 ms | 68.6 ms | 1.13x |
| sum | float64 | 4096x4096 | 23.2 ms | 6.85 ms | 3.39x |
| fma3 | float32 | 1024x1024 | 647 us | 223 us | 2.90x |
| matmul on the GPU, arrays already there | float32 | 1024x1024x1024 | 5.60 ms | 402 us | 13.93x |
| matmul on the GPU, copies included | float32 | 2048x2048x2048 | - | - | 5.44x to 5.98x (noisy) |
<!-- /report:headline -->

NumPy is faster at a dot product, and at a small result with a long inner dimension, such as 8x1000 times 1000x8. Float64 runs slower on that GPU than on the CPU, so Peregrine never sends it there by itself. [docs/benchmarks.md](https://github.com/Abdalla-Eldoumani/peregrine/blob/main/docs/benchmarks.md) has every other shape, how it was measured, and the commands to run it yourself.

## What it doesn't do yet

It has no AVX-512 kernels and no ARM build, it isn't on PyPI, and it only covers the seven operations above. The GPU's answers come from cuBLAS, so the same-bits promise stops at the CPU.

## Working on it

```bash
pip install -e ".[test]"
python -m pytest tests -q
```

CI runs the suite on Windows with MSVC and on Linux with GCC, without AVX2, without the native fast paths, and under the address and undefined-behavior sanitizers.

MIT licensed. The wheels include the third-party code listed in [THIRD_PARTY_NOTICES.md](https://github.com/Abdalla-Eldoumani/peregrine/blob/main/THIRD_PARTY_NOTICES.md).
