"""Arrays that live on the CUDA device, and the copies to and from it."""

from __future__ import annotations

import numpy as np

from ._checks import _normalize, _prepare, _resolve_dtype
from ._core import _has_cuda_build
from ._routing import _cuda_unavailable_reason

if _has_cuda_build():
    from ._core import Array
    from ._core import _axpby_device, _fma3_device, _matmul_device, _scaled_relu_device
    from ._core import from_device as _from_device_native
    from ._core import to_device as _to_device_native
else:

    class Array:
        """Placeholder for pg.Array on a CPU-only build.

        The device array type exists only when peregrine is built with
        ``PG_ENABLE_CUDA=ON``. On a CPU-only build this class exists so the
        public name is importable and ``isinstance(x, pg.Array)`` is always
        False; constructing it raises, since there is no device to hold.
        """

        def __init__(self, *args, **kwargs):
            raise RuntimeError(
                "cuda backend requested but no build "
                "(peregrine was built with PG_ENABLE_CUDA=OFF)"
            )

    # Named so the ops can import them; a call needs an Array, and none exists.
    _matmul_device = _axpby_device = _fma3_device = _scaled_relu_device = None

_MIXED_RESIDENCY_MSG = (
    "matmul: one input is on cuda and one on cpu, "
    "call to_device or from_device first"
)


def _mixed_residency_msg(op: str) -> str:
    return (
        f"{op}: inputs must all be on the same device, "
        "call to_device or from_device first"
    )


def _on_device(operands, op: str) -> bool:
    # True when every operand is on the device, False when every one is on the
    # host. A mix raises, since moving one would be a transfer nobody asked for.
    dev = [isinstance(x, Array) for x in operands]
    if any(dev) and not all(dev):
        raise TypeError(_mixed_residency_msg(op))
    return all(dev)


def to_device(a) -> Array:
    """Copy a host array to the CUDA device, returning a pg.Array.

    The returned pg.Array holds a device-resident copy of ``a``; pass it to
    matmul for the device path, or back through from_device to retrieve the
    values. Accepts both float32 and float64: it is a memory transfer, not a
    routing decision. A float64 array is stored on the device, but a float64
    matmul never auto-routes to this GPU (its FP64 throughput is far below the
    CPU); a forced device-resident float64 matmul computes correctly and slowly.

    The copy is queued on peregrine's device stream and may still be in flight
    when this returns; ``a`` may be changed or freed at once, and every later
    device operation on the result runs after the copy.

    Parameters
    ----------
    a : array_like
        Input; must be 2-D with a float32, float64, or integer dtype (integers
        promote to float64, matching the host matmul promotion).

    Returns
    -------
    pg.Array
        A device-resident copy of ``a`` after promotion and contiguity
        normalization.

    Raises
    ------
    RuntimeError
        If no usable CUDA device is available.
    ValueError
        If ``a`` is not 2-D.
    TypeError
        If the dtype is unsupported.
    """
    reason = _cuda_unavailable_reason()
    if reason:
        raise RuntimeError(f"cuda backend requested but {reason}")
    arr = _prepare(a, "a", "to_device")
    return _to_device_native(_normalize(arr, _resolve_dtype((arr,), "to_device")))


def from_device(x: Array) -> np.ndarray:
    """Copy a pg.Array back to a host NumPy array.

    Waits for the device work that produces ``x`` and for the copy before
    returning, so the result is fully populated. This is where an error from
    earlier queued device work surfaces.

    Parameters
    ----------
    x : pg.Array
        A device-resident array produced by to_device or a device operation.

    Returns
    -------
    numpy.ndarray
        A host copy of ``x``, writeable. Its memory is a page-locked buffer
        peregrine lends from a pool of at most 256 MB (an ordinary pageable
        buffer once the pool cannot fit it), so ``owndata`` is False and
        ``base`` holds the buffer; it goes back to the pool when the array and
        every view of it are gone.

    Raises
    ------
    RuntimeError
        If no usable CUDA device is available, or if queued device work failed;
        the message starts with the cuda error name.
    TypeError
        If ``x`` is not a pg.Array.
    """
    reason = _cuda_unavailable_reason()
    if reason:
        raise RuntimeError(f"cuda backend requested but {reason}")
    if not isinstance(x, Array):
        raise TypeError(
            f"from_device: expected a pg.Array, got {type(x).__name__}"
        )
    return _from_device_native(x)
