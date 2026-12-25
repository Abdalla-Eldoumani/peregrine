"""Matrix products, sums, transposes and three fused operations on NumPy arrays.

This module checks the arguments, promotes the dtypes and words the errors; the
kernels are in the native module ``_core``. ``python -m peregrine.check`` tries the
promises in docs/numerics.md on this machine.
"""

from __future__ import annotations

import os
import warnings
from importlib.metadata import PackageNotFoundError, version as _version

import numpy as np

# On Windows, Python looks for an extension module's DLLs in added directories
# and not on PATH, so a CUDA build's _core needs the toolkit's bin directory
# registered before it is imported.
if os.name == "nt":
    _cuda_bin = os.path.join(os.environ.get("CUDA_PATH", ""), "bin")
    if _cuda_bin.strip(os.sep) and os.path.isdir(_cuda_bin):
        try:
            os.add_dll_directory(_cuda_bin)
        except OSError:
            pass

from . import _core
from ._checks import (
    _check_axis,
    _check_disjoint_out,
    _check_out,
    _check_same_shape,
    _disjoint_out,
    _fused_out,
    _matmul_operand,
    _normalize,
    _prepare,
    _resolve_dtype,
)
from ._core import cpu_features
from ._core import axpby_into as _axpby_into
from ._core import fma3_into as _fma3_into
from ._core import scaled_relu_into as _scaled_relu_into
from ._core import sum_all as _sum_all_native
from ._core import sum_axis_into as _sum_axis_into
from ._core import transpose_into as _transpose_into
from ._device import (
    _MIXED_RESIDENCY_MSG,
    Array,
    _axpby_device,
    _fma3_device,
    _matmul_device,
    _mixed_residency_msg,
    _on_device,
    _scaled_relu_device,
    from_device,
    to_device,
)
from ._routing import _matmul_host, has_cuda, set_backend


def _no_fast_entry(*args):
    return NotImplemented


def _fast_entry(name):
    # Each native fast entry takes the common host case of one op and returns
    # NotImplemented for anything else, which then runs the Python path below.
    # PEREGRINE_DISABLE_FAST_ENTRIES (any non-empty value, read once here)
    # binds the stub instead, so the Python path stays a fully tested path.
    if os.environ.get("PEREGRINE_DISABLE_FAST_ENTRIES"):
        return _no_fast_entry
    return getattr(_core, name, _no_fast_entry)


_fast_matmul = _fast_entry("_fast_matmul")
_fast_transpose = _fast_entry("_fast_transpose")
_fast_sum = _fast_entry("_fast_sum")
_fast_mean = _fast_entry("_fast_mean")
_fast_axpby = _fast_entry("_fast_axpby")
_fast_fma3 = _fast_entry("_fast_fma3")
_fast_scaled_relu = _fast_entry("_fast_scaled_relu")

# The function takes the submodule's name in this namespace, so pg.calibrate(...)
# is the call. Importing it measures nothing.
from .calibrate import calibrate

try:
    __version__ = _version("peregrine-linalg")
except PackageNotFoundError:
    __version__ = "unknown"  # copied somewhere without its metadata
__all__ = [
    "matmul",
    "transpose",
    "sum",
    "mean",
    "axpby",
    "fma3",
    "scaled_relu",
    "calibrate",
    "set_backend",
    "set_num_threads",
    "get_num_threads",
    "to_device",
    "from_device",
    "Array",
    "cpu_features",
    "has_cuda",
    "__version__",
]


def set_num_threads(n: int) -> None:
    """Set how many CPU threads each later call may use.

    The setting is process-wide: it applies to every later call from any Python
    thread, and replaces the value chosen at import (see get_num_threads). A call
    uses at most ``n`` threads, fewer when OpenMP's own limit on the calling
    thread is lower (OMP_NUM_THREADS or threadpoolctl can lower it), and fewer
    for work too small to split. Results are bitwise identical for any thread
    count, so the setting changes speed only.

    Parameters
    ----------
    n : int
        A positive number of threads. Values above the logical CPU count are
        accepted; each call is still capped by OpenMP's limit.

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If ``n`` is not a positive int (a bool is not accepted); the message is
        ``"set_num_threads: n must be a positive int, got <value>"``.

    Examples
    --------
    >>> import peregrine as pg
    >>> previous = pg.get_num_threads()
    >>> pg.set_num_threads(2)
    >>> pg.get_num_threads()
    2
    >>> pg.set_num_threads(previous)
    """
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError(f"set_num_threads: n must be a positive int, got {n!r}")
    # The native setting is a C int; a larger request is capped per call anyway.
    _core._set_num_threads(min(int(n), 2**31 - 1))


def get_num_threads() -> int:
    """Return the CPU thread setting.

    This is the value set_num_threads stored or, before any call to it, the
    value chosen at import: PEREGRINE_NUM_THREADS when it holds a positive int,
    else OMP_NUM_THREADS when it does (its first entry, if it lists one per
    nesting level), else the number of physical cores in the process affinity
    mask. Any other environment value is ignored. The setting is an upper bound
    per call, not the count a given call runs: OpenMP's limit on the calling
    thread also caps it, and small work runs on fewer threads.

    Returns
    -------
    int
        The thread setting, at least 1.

    Examples
    --------
    >>> import peregrine as pg
    >>> pg.get_num_threads() >= 1
    True
    """
    return _core._get_num_threads()


def matmul(a, b, *, out=None):
    """Matrix product of two 2-D arrays.

    Matches numpy.matmul for float32 and float64 operands, including
    zero-sized dimensions and NaN/Inf propagation.

    The return type follows operand residency: two host arrays give a host
    ndarray, two device pg.Arrays give a device pg.Array (the float32 GPU
    path), and a mix of one host and one device operand raises TypeError rather
    than transferring silently. A device float64 product computes on the GPU only
    when both operands were explicitly placed there with to_device; a host
    float64 product never auto-routes to the GPU (its FP64 throughput is below
    the CPU). If a host product routed to the GPU fails there, the call
    computes it on the CPU and warns, once per session; auto mode then keeps
    every later host product on the CPU. A device product is queued and returns
    at once; a failure in it raises at the next point that waits for the device
    (from_device, or ``Array.__dlpack__``).

    Parameters
    ----------
    a : array_like or pg.Array
        Left operand; must be 2-D.
    b : array_like or pg.Array
        Right operand; must be 2-D with as many rows as a has columns, and on
        the same side (host or device) as a.
    out : numpy.ndarray, optional
        Host operands only, keyword-only. The product is written into ``out``,
        which is returned. It must be an exact numpy.ndarray of the result
        dtype in native byte order, of shape ``(a.shape[0], b.shape[1])``,
        C-contiguous, aligned, and writeable, and its memory must not overlap
        either operand (a product cannot be computed in place).

    Returns
    -------
    numpy.ndarray or pg.Array
        The matrix product, on the host for host operands and on the device for
        device operands; ``out`` itself when given. The result dtype is
        np.result_type(a, b) when that lands on float32 or float64, so
        int8/int16/uint8/uint16 mixed with float32 give float32.
        Integer-with-integer products always promote to float64, unlike NumPy,
        which keeps int64: this is a float library, so every result is a float
        array. A host product computed on the GPU without ``out`` is lent from
        the page-locked pool described in :func:`from_device` (``owndata`` is
        False); a host product computed on the CPU is owned by NumPy.

    Raises
    ------
    ValueError
        If an operand is not 2-D, the inner dimensions do not match, ``out``
        has the wrong shape or is not a writeable, aligned C-contiguous array,
        or ``out`` overlaps an operand.
    TypeError
        If exactly one operand is a pg.Array (mixed residency), or device
        operands come with ``out``, or an operand dtype is bool, float16,
        complex64, complex128, or object, or if promotion lands on anything
        other than float32, float64, or an integer dtype (longdouble and
        clongdouble on platforms where they are distinct), or ``out`` is not
        a numpy.ndarray of the result dtype.
    RuntimeError
        If a device product cannot be started (for example the output does
        not fit in device memory); the message starts with the cuda error
        name.

    Warns
    -----
    RuntimeWarning
        Once per session, if a host product routed to the GPU fails there and
        the call falls back to the CPU.

    Notes
    -----
    Host operands are read in place in any memory layout (C or Fortran
    order, transposed, sliced, or reversed views), and the result is bitwise
    the same as for C-ordered copies of them. Only a misaligned, byte-swapped,
    or other-dtype operand is copied first.

    Examples
    --------
    >>> import numpy as np
    >>> import peregrine as pg
    >>> pg.matmul(np.array([[1.0, 2.0], [3.0, 4.0]]), np.eye(2))
    array([[1., 2.],
           [3., 4.]])
    >>> pg.matmul(np.array([[1, 2], [3, 4]]), np.array([[1, 0], [0, 1]])).dtype
    dtype('float64')
    >>> out = np.empty((2, 2))
    >>> pg.matmul(np.array([[1.0, 2.0], [3.0, 4.0]]), np.eye(2), out=out) is out
    True
    >>> out
    array([[1., 2.],
           [3., 4.]])
    """
    r = _fast_matmul(a, b, out)
    if r is not NotImplemented:
        return r

    a_is_dev = isinstance(a, Array)
    b_is_dev = isinstance(b, Array)
    if a_is_dev != b_is_dev or (a_is_dev and out is not None):
        # One operand on each side, or a device product asked to land in a host
        # out: either way a transfer nobody asked for.
        raise TypeError(_MIXED_RESIDENCY_MSG)
    if a_is_dev:
        # float64 gets here only when the caller put both operands on the device.
        # A device failure raises: no host copy exists to compute from.
        return _matmul_device(a, b)

    a_arr = _prepare(a, "a")
    b_arr = _prepare(b, "b")
    common = _resolve_dtype((a_arr, b_arr), "matmul")
    # Before any output exists: a mismatched pair must raise the shape error,
    # never a MemoryError from an (m, n) result it could not have produced.
    if a_arr.shape[1] != b_arr.shape[0]:
        raise ValueError(
            f"matmul: inner dimensions do not match: {a_arr.shape} @ {b_arr.shape}"
        )
    if out is not None:
        # The arrays as passed, before any copy, so the overlap rule is the same
        # whatever layout the caller used.
        shape = (a_arr.shape[0], b_arr.shape[1])
        _check_disjoint_out(out, (a_arr, b_arr), "matmul", common, shape)
    return _matmul_host(_matmul_operand(a_arr, common), _matmul_operand(b_arr, common), out)


def transpose(a, *, out=None) -> np.ndarray:
    """Transpose of a 2-D array, as an owned copy.

    Matches the values of ``numpy.transpose`` for float32 and float64
    operands, including zero-sized dimensions.

    Parameters
    ----------
    a : array_like
        Input; must be 2-D.
    out : numpy.ndarray, optional
        Keyword-only. The transpose is written into ``out``, which is returned.
        It must be an exact numpy.ndarray of the result dtype in native byte
        order, of shape ``(a.shape[1], a.shape[0])``, C-contiguous, aligned, and
        writeable, and its memory must not overlap ``a``.

    Returns
    -------
    numpy.ndarray
        A new C-contiguous array, the transpose of ``a``; ``out`` itself when
        given. Unlike NumPy's ``a.T``, which is a view sharing memory with
        ``a``, this is always its own buffer: mutating the result never touches
        the input. The result dtype is the input dtype after promotion
        (integers become float64).

    Raises
    ------
    ValueError
        If ``a`` is not 2-D, or ``out`` has the wrong shape, is not a writeable
        aligned C-contiguous array, or overlaps ``a``.
    TypeError
        If the dtype is bool, float16, complex64, complex128, object, or any
        promoted dtype other than float32 or float64, or ``out`` is not a
        numpy.ndarray of the result dtype.

    Examples
    --------
    >>> import numpy as np
    >>> import peregrine as pg
    >>> pg.transpose(np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]))
    array([[1., 4.],
           [2., 5.],
           [3., 6.]])
    >>> a = np.array([[1.0, 2.0], [3.0, 4.0]])
    >>> t = pg.transpose(a)
    >>> t[0, 0] = 99.0  # owned copy: the input is untouched
    >>> float(a[0, 0])
    1.0
    """
    r = _fast_transpose(a, out)
    if r is not NotImplemented:
        return r
    arr = _prepare(a, "a", "transpose")
    common = _resolve_dtype((arr,), "transpose")
    out = _disjoint_out(out, arr, "transpose", common, arr.shape[::-1])
    _transpose_into(_normalize(arr, common), out)
    return out


def _reduce(arr: np.ndarray, axis, out, op: str):
    # The sum over axis of a 2-D input, in out or a new array. axis 0 leaves one
    # value per column, axis 1 one per row, None a scalar (a 0-d out holds it).
    common = _resolve_dtype((arr,), op)
    if axis is None:
        if out is not None:
            _check_out(out, op, common, ())
        # The native sum is a Python float, which a float32 value survives.
        total = common.type(_sum_all_native(_normalize(arr, common)))
        if out is None:
            return total
        out[()] = total
        return out
    out = _disjoint_out(out, arr, op, common, (arr.shape[1 - axis],))
    _sum_axis_into(_normalize(arr, common), int(axis), out)
    return out


def sum(a, *, axis=None, out=None):
    """Sum of array elements over an axis.

    Matches ``numpy.sum`` for float32 and float64 operands, including
    zero-sized dimensions and NaN/Inf propagation, with summation performed
    in the input dtype. Rows and the whole array sum pairwise, as NumPy sums
    a contiguous axis. Along axis 0, blocks of up to 128 rows sum
    sequentially, as NumPy does, and the blocks then add pairwise, so tall
    arrays round less than a running sum. The result does not depend on the
    thread count.

    Parameters
    ----------
    a : array_like
        Input; must be 2-D.
    axis : None, 0, or 1, optional
        Axis to reduce. None sums every element to a scalar; 0 reduces over
        rows to a length-n vector; 1 reduces over columns to a length-m
        vector. Keyword-only, and stricter than NumPy: only None, 0, and 1
        are accepted.
    out : numpy.ndarray, optional
        Keyword-only. The result is written into ``out``, which is returned. It
        must be an exact numpy.ndarray of the result dtype in native byte order,
        of the result's shape (``()`` for ``axis=None``), C-contiguous, aligned,
        and writeable, and its memory must not overlap ``a``.

    Returns
    -------
    numpy.floating or numpy.ndarray
        A NumPy scalar of the result dtype for ``axis=None``, otherwise a 1-D
        array of the result dtype; ``out`` itself when given. The result dtype
        is the input dtype after promotion (integers become float64). The sum
        of an empty axis is 0.0, matching NumPy.

    Raises
    ------
    ValueError
        If ``a`` is not 2-D, or ``axis`` is an integer other than 0 or 1, or
        ``out`` has the wrong shape, is not a writeable aligned C-contiguous
        array, or overlaps ``a``.
    TypeError
        If the dtype is unsupported, or ``axis`` is neither None nor an int, or
        ``out`` is not a numpy.ndarray of the result dtype.

    Examples
    --------
    >>> import numpy as np
    >>> import peregrine as pg
    >>> float(pg.sum(np.array([[1.0, 2.0], [3.0, 4.0]])))
    10.0
    >>> pg.sum(np.array([[1.0, 2.0], [3.0, 4.0]]), axis=0)
    array([4., 6.])
    >>> pg.sum(np.array([[1.0, 2.0], [3.0, 4.0]]), axis=1)
    array([3., 7.])
    """
    r = _fast_sum(a, axis, out)
    if r is not NotImplemented:
        return r
    _check_axis(axis, "sum")
    return _reduce(_prepare(a, "a", "sum"), axis, out, "sum")


def mean(a, *, axis=None, out=None):
    """Arithmetic mean of array elements over an axis.

    Matches ``numpy.mean`` for float32 and float64 operands, including the
    empty-slice behavior: the mean of an empty axis is NaN and emits the
    same RuntimeWarnings NumPy does.

    Parameters
    ----------
    a : array_like
        Input; must be 2-D.
    axis : None, 0, or 1, optional
        Axis to reduce. None averages every element to a scalar; 0 reduces
        over rows to a length-n vector; 1 reduces over columns to a length-m
        vector. Keyword-only, and stricter than NumPy: only None, 0, and 1
        are accepted.
    out : numpy.ndarray, optional
        Keyword-only. The result is written into ``out``, which is returned. It
        must be an exact numpy.ndarray of the result dtype in native byte order,
        of the result's shape (``()`` for ``axis=None``), C-contiguous, aligned,
        and writeable, and its memory must not overlap ``a``.

    Returns
    -------
    numpy.floating or numpy.ndarray
        A NumPy scalar of the result dtype for ``axis=None``, otherwise a 1-D
        array of the result dtype; ``out`` itself when given. The result dtype
        is the input dtype after promotion (integers become float64).

    Raises
    ------
    ValueError
        If ``a`` is not 2-D, or ``axis`` is an integer other than 0 or 1, or
        ``out`` has the wrong shape, is not a writeable aligned C-contiguous
        array, or overlaps ``a``.
    TypeError
        If the dtype is unsupported, or ``axis`` is neither None nor an int, or
        ``out`` is not a numpy.ndarray of the result dtype.

    Warns
    -----
    RuntimeWarning
        When the reduced axis is empty and the output is non-empty, exactly
        as NumPy: a "Mean of empty slice" warning followed by an
        invalid-value divide warning, and the result is NaN.

    Examples
    --------
    >>> import numpy as np
    >>> import peregrine as pg
    >>> float(pg.mean(np.array([[1.0, 2.0], [3.0, 4.0]])))
    2.5
    >>> pg.mean(np.array([[1.0, 2.0], [3.0, 4.0]]), axis=0)
    array([2., 3.])
    >>> pg.mean(np.array([[1.0, 2.0], [3.0, 4.0]]), axis=1)
    array([1.5, 3.5])
    """
    r = _fast_mean(a, axis, out)
    if r is not NotImplemented:
        return r
    _check_axis(axis, "mean")
    arr = _prepare(a, "a", "mean")
    total = _reduce(arr, axis, out, "mean")
    count = arr.size if axis is None else arr.shape[axis]
    # NumPy warns "Mean of empty slice" when it averages nothing into something,
    # and the division by 0 below then gives its second warning and the NaN.
    if count == 0 and total.size > 0:
        warnings.warn("Mean of empty slice", RuntimeWarning, stacklevel=2)
    # True division, never reciprocal multiply: x / count and x * (1 / count)
    # round differently, and NumPy composes mean with a division. count is a
    # Python int, so NumPy's weak-scalar rule converts it to the result dtype
    # and divides in that dtype (float32 stays float32, never a double divide).
    # In place, so out and the _new_output buffer stay the result; a scalar
    # total simply rebinds.
    total /= count
    return total


def axpby(x, y, *, a=1.0, b=1.0, out=None):
    """Elementwise ``a*x + b*y`` for two same-shape 2-D arrays.

    Computes the unfused expression ``a*x + b*y`` within the elementwise
    tolerance for float32 and float64, including exact NaN/Inf propagation
    (matching the NumPy expression positionally).

    The scalars ``a`` and ``b`` are keyword-only. The two arrays must have the
    same shape: nothing broadcasts, so a shape mismatch raises ValueError.
    The return type follows operand residency: host arrays give a host ndarray,
    pg.Array operands give a pg.Array.

    Parameters
    ----------
    x, y : array_like or pg.Array
        Operands; must be 2-D and the same shape, and on the same side (both
        host or both device).
    a, b : float, optional
        Scalar coefficients, keyword-only. Default 1.0 each. Each converts to
        the result dtype before the multiply, as NumPy does for a Python
        scalar, so float32 operands give a float32 result computed with
        float32 coefficients.
    out : numpy.ndarray, optional
        Host operands only, keyword-only. The result is written into ``out``,
        which is returned. It must be an exact numpy.ndarray of the result
        dtype in native byte order, of the operands' shape, C-contiguous,
        aligned, and writeable. It may be exactly one of the operands (same
        buffer, shape, and dtype) for an in-place update; any other overlap
        with an operand raises ValueError.

    Returns
    -------
    numpy.ndarray
        ``a*x + b*y`` elementwise; ``out`` itself when given. The result dtype
        is np.result_type across the operands when that lands on float32 or
        float64; integer operands promote to float64 (this is a float library).

    Raises
    ------
    ValueError
        If an operand is not 2-D, or the operands differ in shape,
        or ``out`` has the wrong shape, is not a writeable aligned C-contiguous
        array, or overlaps an operand other than exactly.
    TypeError
        If an operand dtype is bool, float16, complex64, complex128, or object,
        if promotion lands on anything other than float32/float64/integer, if
        the operands are split across host and device, or if
        ``out`` is not a numpy.ndarray of the result dtype, or device operands
        come with ``out``.

    Examples
    --------
    >>> import numpy as np
    >>> import peregrine as pg
    >>> x = np.array([[1.0, 2.0], [3.0, 4.0]])
    >>> y = np.array([[10.0, 20.0], [30.0, 40.0]])
    >>> pg.axpby(x, y, a=2.0, b=-1.0)
    array([[ -8., -16.],
           [-24., -32.]])
    >>> pg.axpby(x, y, a=2.0, b=-1.0, out=x) is x
    True
    >>> x
    array([[ -8., -16.],
           [-24., -32.]])
    """
    r = _fast_axpby(x, y, a, b, out)
    if r is not NotImplemented:
        return r
    if _on_device((x, y), "axpby"):
        if out is not None:
            raise TypeError(_mixed_residency_msg("axpby"))
        return _axpby_device(x, y, float(a), float(b))
    xa = _prepare(x, "x", "axpby")
    ya = _prepare(y, "y", "axpby")
    common = _resolve_dtype((xa, ya), "axpby")
    _check_same_shape((xa, ya), "axpby")
    out = _fused_out(out, (xa, ya), "axpby", common)
    _axpby_into(
        _normalize(xa, common), _normalize(ya, common), float(a), float(b), out
    )
    return out


def fma3(x, y, z, *, out=None):
    """Elementwise fused multiply-add ``x*y + z`` for three same-shape arrays.

    Computes ``x*y + z`` in a single rounding (a true fused multiply-add), so it
    can be closer to the real-number result than the two-rounding unfused NumPy
    ``x*y + z``; both stay within the elementwise tolerance. NaN/Inf match the
    NumPy expression positionally, including ``inf*0 + z`` giving NaN.

    The three arrays must have the same shape: nothing broadcasts, so a shape
    mismatch raises ValueError. The return type follows operand residency.

    Parameters
    ----------
    x, y, z : array_like or pg.Array
        Operands; must be 2-D and the same shape, and on the same side (all host
        or all device).
    out : numpy.ndarray, optional
        Host operands only, keyword-only. The result is written into ``out``,
        which is returned. It must be an exact numpy.ndarray of the result
        dtype in native byte order, of the operands' shape, C-contiguous,
        aligned, and writeable. It may be exactly one of the operands (same
        buffer, shape, and dtype) for an in-place update; any other overlap
        with an operand raises ValueError.

    Returns
    -------
    numpy.ndarray
        ``x*y + z`` elementwise; ``out`` itself when given. The result dtype is
        np.result_type across all three operands when that lands on float32 or
        float64; integer operands promote to float64.

    Raises
    ------
    ValueError
        If an operand is not 2-D, or the operands differ in shape,
        or ``out`` has the wrong shape, is not a writeable aligned C-contiguous
        array, or overlaps an operand other than exactly.
    TypeError
        If an operand dtype is bool, float16, complex64, complex128, or object,
        if promotion lands on anything other than float32/float64/integer, if
        the operands are split across host and device, or if
        ``out`` is not a numpy.ndarray of the result dtype, or device operands
        come with ``out``.

    Examples
    --------
    >>> import numpy as np
    >>> import peregrine as pg
    >>> x = np.array([[1.0, 2.0], [3.0, 4.0]])
    >>> y = np.array([[5.0, 6.0], [7.0, 8.0]])
    >>> z = np.array([[1.0, 1.0], [1.0, 1.0]])
    >>> pg.fma3(x, y, z)
    array([[ 6., 13.],
           [22., 33.]])
    >>> out = np.empty((2, 2))
    >>> pg.fma3(x, y, z, out=out) is out
    True
    """
    r = _fast_fma3(x, y, z, out)
    if r is not NotImplemented:
        return r
    if _on_device((x, y, z), "fma3"):
        if out is not None:
            raise TypeError(_mixed_residency_msg("fma3"))
        return _fma3_device(x, y, z)
    xa = _prepare(x, "x", "fma3")
    ya = _prepare(y, "y", "fma3")
    za = _prepare(z, "z", "fma3")
    common = _resolve_dtype((xa, ya, za), "fma3")
    _check_same_shape((xa, ya, za), "fma3")
    out = _fused_out(out, (xa, ya, za), "fma3", common)
    _fma3_into(
        _normalize(xa, common), _normalize(ya, common), _normalize(za, common), out
    )
    return out


def scaled_relu(x, *, scale=1.0, out=None):
    """Elementwise ``maximum(scale*x, 0)`` for a 2-D array.

    Computes ``np.maximum(scale*x, 0)`` within the elementwise tolerance for
    float32 and float64. A NaN input PROPAGATES as NaN exactly like np.maximum
    (it does not collapse to 0); signed Inf matches positionally.

    The scalar ``scale`` is keyword-only. The return type follows operand
    residency (a host array gives a host ndarray).

    Parameters
    ----------
    x : array_like or pg.Array
        Input; must be 2-D.
    scale : float, optional
        Scalar multiplier applied before the rectifier, keyword-only. Default
        1.0. It converts to the result dtype before the multiply, as NumPy does
        for a Python scalar, so a float32 input gives a float32 result.
    out : numpy.ndarray, optional
        Host operands only, keyword-only. The result is written into ``out``,
        which is returned. It must be an exact numpy.ndarray of the result
        dtype in native byte order, of the input's shape, C-contiguous,
        aligned, and writeable. It may be exactly ``x`` (same
        buffer, shape, and dtype) for an in-place update; any other overlap
        with ``x`` raises ValueError.

    Returns
    -------
    numpy.ndarray
        ``maximum(scale*x, 0)`` elementwise; ``out`` itself when given. The
        result dtype is the input dtype after promotion (integers promote to
        float64).

    Raises
    ------
    ValueError
        If ``x`` is not 2-D, or ``out`` has the wrong shape, is not a writeable
        aligned C-contiguous array, or overlaps ``x`` other than exactly.
    TypeError
        If the dtype is bool, float16, complex64, complex128, object, or any
        promoted dtype other than float32 or float64, or if
        ``out`` is not a numpy.ndarray of the result dtype, or device operands
        come with ``out``.

    Examples
    --------
    >>> import numpy as np
    >>> import peregrine as pg
    >>> x = np.array([[-1.0, 2.0], [3.0, -4.0]])
    >>> pg.scaled_relu(x, scale=3.0)
    array([[0., 6.],
           [9., 0.]])
    >>> pg.scaled_relu(x, scale=3.0, out=x) is x
    True
    >>> x
    array([[0., 6.],
           [9., 0.]])
    """
    r = _fast_scaled_relu(x, scale, out)
    if r is not NotImplemented:
        return r
    if _on_device((x,), "scaled_relu"):
        if out is not None:
            raise TypeError(_mixed_residency_msg("scaled_relu"))
        return _scaled_relu_device(x, float(scale))
    xa = _prepare(x, "x", "scaled_relu")
    common = _resolve_dtype((xa,), "scaled_relu")
    out = _fused_out(out, (xa,), "scaled_relu", common)
    _scaled_relu_into(_normalize(xa, common), float(scale), out)
    return out
