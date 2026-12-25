"""The operand and ``out=`` checks every op shares, and the one dtype policy."""

from __future__ import annotations

import numpy as np

from ._core import _new_output

# Checked per operand before np.result_type runs, which would turn a float16 or
# a bool into an accepted dtype and hide a conversion nobody asked for. complex
# and object have no kernel at all.
_REJECT = frozenset(
    map(np.dtype, ("bool", "float16", "complex64", "complex128", "object"))
)

# What the native kernels take.
_ACCEPTED = frozenset(map(np.dtype, ("float32", "float64")))


def _prepare(x, name: str, op: str = "matmul") -> np.ndarray:
    arr = np.asarray(x)
    if arr.ndim != 2:
        raise ValueError(f"{op}: {name} must be 2-dimensional, got ndim={arr.ndim}")
    return arr


def _normalize(arr: np.ndarray, common: np.dtype) -> np.ndarray:
    # require is a no-op for arrays that already qualify, which is the
    # zero-copy fast path. The reductions and elementwise ops compute on C
    # order (their bits depend on memory order), so strided views pay one copy
    # here, and so do unaligned ones: the kernels load whole elements, and a
    # misaligned element load is undefined behavior.
    return np.require(arr, dtype=common, requirements=("C", "A"))


def _matmul_operand(arr: np.ndarray, common: np.dtype) -> np.ndarray:
    # The matmul kernels read any element strides (negative and zero ones
    # included) and give the same bits for every layout, so an aligned native
    # operand of the result dtype goes in as it is. Only what they cannot read
    # is copied: another dtype or byte order, a misaligned element, or a byte
    # stride that is not a whole number of elements.
    if (
        arr.dtype == common
        and arr.flags.aligned
        and all(s % arr.itemsize == 0 for s in arr.strides)
    ):
        return arr
    return np.array(arr, dtype=common, order="C")


def _resolve_dtype(arrs, op: str) -> np.dtype:
    # The result dtype of an op on arrs: NumPy's promotion, then float64 for
    # integers only. Taking a longdouble or a complex result to float64 would
    # drop precision or the imaginary part.
    for arr in arrs:
        if arr.dtype in _REJECT:
            raise TypeError(
                f"{op}: unsupported dtype {arr.dtype.name}, "
                "expected float32 or float64 (ints promote)"
            )
    common = np.result_type(*(arr.dtype for arr in arrs))
    if common not in _ACCEPTED:
        if not np.issubdtype(common, np.integer):
            raise TypeError(
                f"{op}: unsupported dtype {common.name}, "
                "expected float32 or float64 (ints promote)"
            )
        common = np.dtype(np.float64)
    return common


def _check_same_shape(arrs, op: str) -> None:
    # The fused ops do not broadcast, so a mismatch is an error.
    s0 = arrs[0].shape
    for arr in arrs[1:]:
        if arr.shape != s0:
            raise ValueError(
                f"{op}: operands must have the same shape, got {s0} and {arr.shape}"
            )


def _check_axis(axis, op: str) -> None:
    # bool is an int subclass, so True would pass as axis 1.
    if axis is None:
        return
    if isinstance(axis, bool) or not isinstance(axis, (int, np.integer)):
        raise TypeError(f"{op}: axis must be None, 0, or 1, got {type(axis).__name__}")
    if axis not in (0, 1):
        raise ValueError(f"{op}: axis {axis} is out of bounds for 2-dimensional input")


def _check_out(out, op: str, dtype: np.dtype, shape: tuple) -> None:
    # The kernel writes the result straight into out's buffer, so out must
    # already be exactly the array a fresh result would be. A dtype compare
    # includes byte order, and str() of a swapped dtype ('>f8') tells it apart
    # from the native one in the message.
    if type(out) is not np.ndarray:
        raise TypeError(
            f"{op}: out must be a numpy.ndarray of dtype {dtype.name}, "
            f"got {type(out).__name__}"
        )
    if out.dtype != dtype:
        raise TypeError(
            f"{op}: out must be a numpy.ndarray of dtype {dtype.name}, got {out.dtype}"
        )
    flags = out.flags
    if out.shape != shape:
        detail = f"shape {out.shape}"
    elif not flags.c_contiguous:
        detail = "a non-C-contiguous array"
    elif not flags.aligned:
        detail = "an unaligned array"
    elif not flags.writeable:
        detail = "a read-only array"
    else:
        return
    raise ValueError(
        f"{op}: out must be a writeable C-contiguous array of shape {shape}, "
        f"got {detail}"
    )


def _check_disjoint_out(out, arrs, op: str, dtype: np.dtype, shape: tuple) -> None:
    # For the ops that cannot work in place.
    _check_out(out, op, dtype, shape)
    if any(np.may_share_memory(arr, out) for arr in arrs):
        raise ValueError(f"{op}: out must not overlap an input")


def _disjoint_out(out, arr, op: str, dtype: np.dtype, shape: tuple) -> np.ndarray:
    if out is None:
        return _new_output(shape, dtype)
    _check_disjoint_out(out, (arr,), op, dtype, shape)
    return out


def _fused_out(out, arrs, op: str, dtype: np.dtype) -> np.ndarray:
    # Every fused kernel computes out[i] from the inputs at index i alone, so
    # an input that is out itself (same buffer, extent, and dtype) is an exact
    # in-place update. Any other overlap would read elements already
    # overwritten. may_share_memory without max_work compares byte bounds
    # only, the cheap test the fast path repeats in C.
    shape = arrs[0].shape
    if out is None:
        return _new_output(shape, dtype)
    _check_out(out, op, dtype, shape)
    ptr = out.__array_interface__["data"][0]
    for arr in arrs:
        if np.may_share_memory(arr, out) and not (
            arr.dtype == dtype
            and arr.flags.c_contiguous
            and arr.__array_interface__["data"][0] == ptr
        ):
            raise ValueError(
                f"{op}: out must be one of the inputs exactly or not overlap them"
            )
    return out
