"""The native matmul fast entry, and what falls through to the Python path.

At n=8 the wrapper's helpers alone (asarray, the dtype promotion, the layout
checks) cost about as much as NumPy's whole call, so a pair the kernels can read
as it is goes straight to a native entry. These tests pin that the entry is
taken for such a pair, that everything else goes through the wrapper's checks,
and that neither path copies an operand it can read.
"""

import tracemalloc

import numpy as np
import pytest

import peregrine as pg
from conftest import assert_matmul_close


@pytest.fixture(params=["native", "python"])
def entry(request, monkeypatch):
    # "native" forces the cpu backend, so routing cannot hand the pair back to
    # Python; "python" stubs the native entry out.
    if request.param == "native":
        monkeypatch.setattr(pg, "_fast_matmul", pg._core._fast_matmul)
        pg.set_backend("cpu")
        yield request.param
        pg.set_backend("auto")
    else:
        monkeypatch.setattr(pg, "_fast_matmul", pg._no_fast_entry)
        yield request.param


def _qualifying(dtype):
    a = np.ascontiguousarray(np.random.default_rng(0).standard_normal((8, 8)), dtype=dtype)
    b = np.ascontiguousarray(np.random.default_rng(1).standard_normal((8, 8)), dtype=dtype)
    return a, b


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_native_entry_skips_the_wrapper(monkeypatch, dtype):
    # Every helper, the router, and the nanobind binding explode. The call can
    # only succeed if the native entry computed the product by itself.
    def _boom(*args, **kwargs):
        raise AssertionError("the native entry must take a qualifying pair")

    monkeypatch.setattr(pg, "_fast_matmul", pg._core._fast_matmul)
    monkeypatch.setattr(pg, "_prepare", _boom)
    monkeypatch.setattr(pg, "_matmul_operand", _boom)
    monkeypatch.setattr(np, "result_type", _boom)
    monkeypatch.setattr(pg._routing, "_host_backend_for", _boom)
    monkeypatch.setattr(pg._routing, "_matmul_into", _boom)

    a, b = _qualifying(dtype)
    pg.set_backend("cpu")
    try:
        got = pg.matmul(a, b)
    finally:
        pg.set_backend("auto")
    assert got.dtype == dtype
    assert got.shape == (8, 8)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_both_entries_give_the_kernel_bits(entry, dtype):
    a, b = _qualifying(dtype)
    got = pg.matmul(a, b)
    assert_matmul_close(got, a @ b, a, b)
    kernel = pg._routing._matmul_cpu(a, b)
    assert got.dtype == kernel.dtype
    assert got.tobytes() == kernel.tobytes()


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_native_entry_takes_f_order_and_transposed_views(monkeypatch, dtype):
    # The kernels read strides, so an F-ordered operand or a transposed view
    # needs none of the helper chain either, and gives the C-order bits.
    def _boom(*args, **kwargs):
        raise AssertionError("the native entry must take F-ordered and transposed operands")

    a, b = _qualifying(dtype)
    pairs = [(np.asfortranarray(a), b), (a, np.asfortranarray(b)), (a.T, b.T)]
    refs = [pg.matmul(np.ascontiguousarray(x), np.ascontiguousarray(y)) for x, y in pairs]
    monkeypatch.setattr(pg, "_fast_matmul", pg._core._fast_matmul)
    monkeypatch.setattr(pg, "_prepare", _boom)
    monkeypatch.setattr(pg, "_matmul_operand", _boom)
    monkeypatch.setattr(pg._routing, "_matmul_into", _boom)
    pg.set_backend("cpu")
    try:
        for (x, y), ref in zip(pairs, refs):
            assert pg.matmul(x, y).tobytes() == ref.tobytes()
    finally:
        pg.set_backend("auto")


def test_non_contiguous_falls_through_to_slow_path():
    # A row-sliced operand is neither C- nor F-contiguous, so the native entry
    # declines it; the slow path then reads it in place, with no copy, and gives
    # the bits of the same values in C order.
    rng = np.random.default_rng(0)
    a = rng.standard_normal((32, 8))[::2]
    b = rng.standard_normal((8, 4))
    pg.set_backend("cpu")
    try:
        assert pg._core._fast_matmul(a, b, None) is NotImplemented
    finally:
        pg.set_backend("auto")
    assert pg._matmul_operand(a, a.dtype) is a
    got = pg.matmul(a, b)
    assert_matmul_close(got, a @ b, a, b)
    assert got.tobytes() == pg.matmul(np.ascontiguousarray(a), b).tobytes()


def test_mixed_dtype_falls_through_to_slow_path():
    # Same-shape, both C-contiguous, but different dtypes: must NOT take the
    # fast path (it would skip the promotion the result dtype depends on).
    rng = np.random.default_rng(0)
    a = rng.standard_normal((8, 8)).astype(np.float32)
    b = rng.standard_normal((8, 8)).astype(np.float64)
    got = pg.matmul(a, b)
    assert got.dtype == np.float64
    assert_matmul_close(got, a @ b, a, b)


def test_integer_input_falls_through_and_promotes():
    # int inputs are C-contiguous and 2-D but not an accepted float dtype; the
    # fast path must decline so the int->float64 promotion still happens.
    a = np.arange(6, dtype=np.int64).reshape(2, 3)
    b = np.arange(12, dtype=np.int64).reshape(3, 4)
    got = pg.matmul(a, b)
    assert got.dtype == np.float64
    np.testing.assert_array_equal(got, (a @ b).astype(np.float64))


def test_rejected_dtype_still_raises_on_fast_path_candidate():
    # float16 is C-contiguous, 2-D, same dtype on both operands: a shape match
    # for the fast path, but the dtype is rejected, and the TypeError must
    # still fire.
    a = np.zeros((8, 8), dtype=np.float16)
    with pytest.raises(TypeError, match="unsupported dtype float16"):
        pg.matmul(a, a)


def test_list_input_falls_through_to_slow_path():
    # Python lists are not ndarrays, so the native entry declines them and
    # _prepare runs.
    a = [[1.0, 2.0], [3.0, 4.0]]
    b = [[1.0, 0.0], [0.0, 1.0]]
    got = pg.matmul(a, b)
    np.testing.assert_array_equal(got, np.array(a) @ np.array(b))


@pytest.mark.parametrize("layout", ["C", "F", "T"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_fast_path_is_zero_copy(entry, dtype, layout):
    # Neither path may copy a matching-dtype input in C order, F order, or a
    # transposed view; the result owns its own buffer but the inputs must
    # reach the kernel without a defensive copy (the zero-copy contract the
    # wrapper promises). NumPy reports its buffer allocations to tracemalloc,
    # so with all three arrays the same size, a copy of either input would at
    # least double the traced peak over the result alone.
    rng = np.random.default_rng(0)
    a = rng.standard_normal((256, 256)).astype(dtype)
    b = rng.standard_normal((256, 256)).astype(dtype)
    if layout == "F":
        a, b = np.asfortranarray(a), np.asfortranarray(b)
    elif layout == "T":
        a, b = a.T, b.T
    pg.matmul(a, b)

    def traced_peak(call):
        tracemalloc.start()
        try:
            call()
            return tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()

    assert traced_peak(lambda: pg.matmul(a, b)) < 1.5 * a.nbytes
    # the instrument sees a copy when there is one
    assert traced_peak(a.copy) >= a.nbytes
