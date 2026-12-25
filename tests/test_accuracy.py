"""The error bounds of docs/numerics.md against exact arithmetic.

An element of a product is off by at most min(k, 280) * eps * (|a| @ |b|) plus k
subnormal steps, and a sum by at most 90 * eps * sum(|a|), however long the
operands are. The reference is math.fsum over terms that add up to the exact
result, never NumPy, whose own error depends on how its BLAS splits the work.

Random signs hide the growth these bounds rule out, because the rounding errors
cancel, so most operands here are positive or constant.
"""

import math
from fractions import Fraction

import numpy as np
import pytest

import peregrine as pg
from conftest import MATMUL_EPS, SUM_EPS
from peregrine.check import error

DTYPES = [np.float32, np.float64]
CHAIN, RANGE = 256, 65536  # the lengths src/cpu/gemm_order.hpp cuts k at


# The operands of an m x k times k x n product, by kind.


def positive(rng, shape, dtype):
    return rng.random(shape).astype(dtype)


def normal(rng, shape, dtype):
    return rng.standard_normal(shape).astype(dtype)


def constant(rng, shape, dtype):
    return np.full(shape, 0.1, dtype)


def small_after_large(rng, shape, dtype):
    # The first product is 1 and each later one a little under half an eps, too
    # small to change it: a running sum loses every one of them, and the bound is
    # nearly reached.
    x = np.full(shape, (0.49 * float(np.finfo(dtype).eps)) ** 0.5, dtype)
    if shape[0] > shape[1]:
        x[0] = 1
    else:
        x[:, 0] = 1
    return x


KINDS = [positive, normal, constant, small_after_large]


def test_the_error_measure_agrees_with_fractions():
    rng = np.random.default_rng(3)
    for dtype in DTYPES:
        for _ in range(30):
            k = int(rng.integers(1, 40))
            a = (rng.standard_normal((2, k)) * 10.0 ** rng.integers(-6, 6, (2, k))).astype(dtype)
            b = (rng.standard_normal((k, 2)) * 10.0 ** rng.integers(-6, 6, (k, 2))).astype(dtype)
            got = a @ b
            got[0, 0] *= 1 + 2.0**-8  # so the errors are not all below one eps
            worst = 0.0
            for i in range(2):
                for j in range(2):
                    terms = [Fraction(float(p)) * Fraction(float(q)) for p, q in zip(a[i], b[:, j])]
                    off = abs(Fraction(float(got[i, j])) - sum(terms))
                    worst = max(worst, float(off / (sum(map(abs, terms)) * Fraction(float(np.finfo(dtype).eps)))))
            assert math.isclose(error(got, a, b), worst, rel_tol=1e-9)


@pytest.mark.parametrize("kind", KINDS, ids=lambda f: f.__name__)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("k", [1, 7, CHAIN - 1, CHAIN, CHAIN + 1, 1000, RANGE - 1, RANGE, RANGE + 1, 3 * RANGE + 5])
def test_long_inner_dimension(dtype, kind, k):
    # One shape for each way a thin product is computed, then one that is packed.
    rng = np.random.default_rng(k)
    for m, n in [(1, 1), (3, 2), (6, 1), (1, 9), (5, 5)]:
        a, b = kind(rng, (m, k), dtype), kind(rng, (k, n), dtype)
        # One element settles them all when every row and every column is the same.
        a[:], b[:] = a[:1], b[:, :1]
        got = pg.matmul(a, b)
        assert got.shape == (m, n) and np.all(got == got[0, 0])
        assert error(got[:1, :1], a[:1], b[:, :1]) <= min(k, MATMUL_EPS), (m, n)


@pytest.mark.parametrize("dtype", DTYPES)
def test_random_shapes(dtype):
    rng = np.random.default_rng(17)
    for _ in range(60):
        m, n = (int(v) for v in rng.integers(1, 7, 2))
        k = int(10 ** rng.uniform(0, 5))
        kind = KINDS[int(rng.integers(len(KINDS)))]
        a, b = kind(rng, (m, k), dtype), kind(rng, (k, n), dtype)
        if rng.random() < 0.3:
            a = np.asfortranarray(a)
        if rng.random() < 0.3:
            b = np.asfortranarray(b)
        got = pg.matmul(a, b)
        i, j = int(rng.integers(m)), int(rng.integers(n))
        off = error(got[i:i + 1, j:j + 1], a[i:i + 1], b[:, j:j + 1])
        assert off <= min(k, MATMUL_EPS), (m, k, n, kind.__name__, i, j, off)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("rows", [100_000, 1_000_000])
def test_gram_matrix_of_a_tall_array(dtype, rows):
    x = np.random.default_rng(rows).standard_normal((rows, 3)).astype(dtype)
    got = pg.matmul(x.T, x)
    for j in range(3):
        assert error(got[j:j + 1, j:j + 1], x.T[j:j + 1], x[:, j:j + 1]) <= MATMUL_EPS


def test_a_long_row_of_ones():
    # One running float32 sum stops at 2**24: adding another 1 no longer changes it.
    ones = np.ones((1, 2**25), np.float32)
    assert pg.matmul(ones, ones.T)[0, 0] == 2**25
    assert np.all(pg.matmul(np.ones((2, 2**25), np.float32), ones.T) == 2**25)


@pytest.mark.parametrize("dtype", DTYPES)
def test_products_in_the_subnormal_range(dtype):
    # Every product rounds to a whole number of subnormal steps, so the bound's
    # absolute term is what is left.
    step = float(np.finfo(dtype).smallest_subnormal)
    x = float(np.sqrt(np.finfo(dtype).tiny)) * 2.0 ** -8
    rng = np.random.default_rng(5)
    a, b = ((x * rng.random(s)).astype(dtype) for s in ((1, 3000), (3000, 1)))
    exact = math.fsum(float(Fraction(float(p)) * Fraction(float(q)) / Fraction(step)) for p, q in zip(a[0], b[:, 0]))
    assert abs(float(pg.matmul(a, b)[0, 0]) / step - exact) <= 3000


@pytest.mark.parametrize("kind", [positive, constant], ids=lambda f: f.__name__)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("r", [1, 7, 127, 128, 129, 1000, 65537, 1_000_000])
def test_sums_and_means(dtype, kind, r):
    eps = float(np.finfo(dtype).eps)
    x = kind(np.random.default_rng(r), (r, 1), dtype)
    exact = math.fsum(x[:, 0].tolist())
    size = math.fsum(np.abs(x[:, 0]).tolist())
    for got in (pg.sum(x), pg.sum(x, axis=0)[0], pg.sum(x.T, axis=1)[0]):
        assert abs(float(got) - exact) <= SUM_EPS * eps * size
    for got in (pg.mean(x), pg.mean(x, axis=0)[0], pg.mean(x.T, axis=1)[0]):
        assert abs(float(got) - exact / r) <= SUM_EPS * eps * size / r
