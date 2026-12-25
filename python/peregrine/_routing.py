"""Where a host matmul runs: the backend setting, the device check, and the
calibration the auto router reads.

Importing this asks no device and reads no file. The device is looked for on the
first call that needs the answer, and the calibration is loaded on the first
automatic choice that could pick the GPU.
"""

from __future__ import annotations

import functools
import math
import os
import threading
import warnings

import numpy as np

from . import policy
from ._core import _clear_routing_facts, _has_cuda_build, _new_output, _set_routing_facts
from ._core import matmul_into as _matmul_into

if _has_cuda_build():
    from ._core import _cuda_device_probe
    from ._core import _gemm_host as _gemm_host_native
else:
    _cuda_device_probe = None

# Set the first time a host product fails on the GPU, so the session warns once
# and the auto router sends the device nothing more. The lock makes the
# check-then-set one step for callers on several threads.
_cuda_fallback_lock = threading.Lock()
_cuda_fallback_warned = False

# "auto", "cpu", or "cuda". A bad PEREGRINE_BACKEND falls back to "auto", since
# raising here would make the package impossible to import; set_backend raises
# on a bad name.
_backend = os.environ.get("PEREGRINE_BACKEND", "auto")
if _backend not in policy.BACKENDS:
    _backend = "auto"

# The calibration the auto router uses, kept for the session once loaded, so
# later calls touch no file. None means no usable cache or no device, hence the
# separate value for not loaded yet. calibrate() replaces it with what it wrote.
_UNSET = object()
_routing_calibration = _UNSET


def _cuda_error_name(exc: Exception) -> str:
    """Return the cuda error name from a native cuda_error message.

    The native message is "<cudaErrorName> at <file>:<line>" or a plain
    sentence. The fallback warning quotes the part before the file.
    """
    msg = str(exc)
    return msg.split(" at ", 1)[0].strip() or msg


@functools.cache
def _cuda_unavailable_reason() -> str:
    """Return why the cuda backend is unavailable, or "" when it is usable.

    "no build", "no device", or "driver too old", the words the
    ``cuda backend requested but <reason>`` error uses. Asked on every auto
    dispatch and every transfer and fixed for the process, so it is cached;
    _reset_routing_state() clears it.
    """
    if not _has_cuda_build():
        return "no build"
    probe = _cuda_device_probe()
    if probe["present"]:
        return ""
    # The probe also says "compute capability too low", which counts as no device.
    return "driver too old" if "driver" in probe["reason"] else "no device"


def has_cuda() -> bool:
    """Return whether a usable CUDA device is available.

    True only when peregrine was built with CUDA support AND a usable device
    is present: the driver loads, at least one device exists, and its compute
    capability is at least 7.0. False (never an exception) on a CPU-only build
    or a machine without a usable device, so auto-mode code can branch on it
    without a try/except and stays silent when there is no GPU.

    The first call asks the driver; it builds no CUDA context. Later calls reuse
    the answer.

    Returns
    -------
    bool
        True if a CUDA device is built-in and usable, otherwise False.

    Examples
    --------
    >>> import peregrine as pg
    >>> isinstance(pg.has_cuda(), bool)
    True
    """
    return _cuda_unavailable_reason() == ""


def _push_routing_facts(auto_ready: bool, calibration=None) -> None:
    # The native matmul entry routes host products on these facts and declines
    # whatever they leave open, so they only ever hold a decision this module
    # would make itself. Until auto mode has looked at the device and the
    # calibration (auto_ready), the entry hands every auto product back here.
    usable = auto_ready and not _cuda_fallback_warned and has_cuda()
    bound = policy.f32_cpu_flops_bound(calibration) if usable else math.inf
    _set_routing_facts(_backend, auto_ready, usable, bound)


# A forced backend reaches the native entry from the first call; auto waits
# for its first dispatch, so import touches no device and reads no file.
_push_routing_facts(False)


def _install_routing_calibration(calibration) -> None:
    # The one place the auto router's calibration changes, so the native entry
    # always routes on the calibration this module routes on.
    global _routing_calibration
    _routing_calibration = calibration
    _push_routing_facts(True, calibration)


def _reset_routing_state() -> None:
    # Drops every per-process routing memo so the next dispatch re-derives it.
    # Tests point PEREGRINE_CACHE_DIR somewhere new per test and stub the device,
    # and a memo from the previous test would otherwise route this one.
    # The warn-once fallback flag stays set: it records a real device failure,
    # and clearing it would let a failing device take auto-routed work again.
    global _routing_calibration
    _routing_calibration = _UNSET
    _clear_routing_facts()
    _cuda_unavailable_reason.cache_clear()
    from .calibrate import _machine_signature

    _machine_signature.cache_clear()


def set_backend(name: str) -> None:
    """Set the dispatch backend for the rest of the session.

    Overrides how matmul routes a host array pair. ``"auto"`` (the default, and
    the value at import unless PEREGRINE_BACKEND says otherwise) runs the measured
    per-machine policy: a host float32 product routes to the GPU only when the
    calibrated crossover says the device wins after the host<->device transfer is
    paid, and float64 never auto-routes to the GPU. ``"cpu"`` forces every product
    onto the CPU. ``"cuda"`` forces a host float32 product onto the GPU (via a
    host->device staging copy), and raises immediately if no usable CUDA device is
    present, so the failure surfaces here at the set rather than later mid-matmul.

    This is one of three functions that change global state (with calibrate and
    set_num_threads). It sets a process-wide module global and forgets the
    calibration the auto router loaded, so the next auto dispatch reads the cache
    again; it does not build a CUDA context, read the calibration cache, or run
    any measurement itself, so it is cheap.

    Parameters
    ----------
    name : {"auto", "cpu", "cuda"}
        The backend to use. ``"auto"`` consults the policy; ``"cpu"`` and
        ``"cuda"`` force that side.

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If ``name`` is not one of ``"auto"``, ``"cpu"``, or ``"cuda"``.
    RuntimeError
        If ``name`` is ``"cuda"`` but no usable CUDA device is available; the
        message is ``"cuda backend requested but <reason>"`` (no build, no device,
        or driver too old), the same words to_device raises.

    Examples
    --------
    >>> import peregrine as pg
    >>> pg.set_backend("cpu") is None
    True
    >>> pg.set_backend("auto") is None
    True
    """
    if name not in policy.BACKENDS:
        raise ValueError(
            f"set_backend: unknown backend {name!r}, "
            f"expected one of {', '.join(policy.BACKENDS)}"
        )
    if name == "cuda":
        reason = _cuda_unavailable_reason()
        if reason:
            raise RuntimeError(f"cuda backend requested but {reason}")
    global _backend, _routing_calibration
    _backend = name
    _routing_calibration = _UNSET
    _push_routing_facts(False)


def _matmul_cpu(a, b, out=None):
    # a and b are normalized host operands; out is validated or None. Every
    # host result comes from _new_output, the allocation the fast entries
    # make, so the two paths' results have the same provenance.
    if out is None:
        out = _new_output((a.shape[0], b.shape[1]), a.dtype)
    _matmul_into(a, b, out)
    return out


def _matmul_gpu_staged(a, b, out=None):
    # A HOST pair routed to the GPU: one native call uploads both operands,
    # computes, downloads the product (into out when given), and waits for the
    # device, so any device error, including one from earlier queued work,
    # surfaces here while a and b are still on the host. That is the one place a
    # failure can fall back: warn once for the session and recompute on the CPU.
    # a and b are normalized C-contiguous host ndarrays of the result dtype.
    try:
        if out is None:
            return _gemm_host_native(a, b)
        _gemm_host_native(a, b, out)
        return out
    except RuntimeError as exc:
        global _cuda_fallback_warned
        with _cuda_fallback_lock:
            should_warn = not _cuda_fallback_warned
            _cuda_fallback_warned = True
        _push_routing_facts(True)
        if should_warn:
            name = _cuda_error_name(exc)
            warnings.warn(
                f"cuda matmul failed ({name}), "
                "falling back to cpu for this session",
                RuntimeWarning,
                stacklevel=2,
            )
        return _matmul_cpu(a, b, out)


def _host_backend_for(a_arr, b_arr) -> str:
    # "cpu" or "cuda" for a normalized host pair.
    if _backend == "cpu":
        return "cpu"
    if _backend == "cuda":
        # PEREGRINE_BACKEND=cuda is read at import, where raising would make the
        # package unimportable, so the device check set_backend("cuda") makes
        # happens here instead, with the same message.
        reason = _cuda_unavailable_reason()
        if reason:
            raise RuntimeError(f"cuda backend requested but {reason}")
        return "cuda"
    # Without a device the policy could only say "cpu", so skip the signature
    # and the cache read. After a device failure the session has been told its
    # work falls back to the cpu, so the device gets no more of it.
    if _cuda_fallback_warned or not has_cuda():
        if _routing_calibration is _UNSET:
            _install_routing_calibration(None)
        return "cpu"
    calibration = _routing_calibration
    if calibration is _UNSET:
        from .calibrate import _machine_signature

        signature = _machine_signature()
        calibration = policy._load_cache(policy._cache_path(signature), signature)
        _install_routing_calibration(calibration)
    dtype = a_arr.dtype.name
    m, k = a_arr.shape
    n = b_arr.shape[1]
    return policy.choose_backend(dtype, m, k, n, calibration=calibration, backend="auto")


def _matmul_host(a, b, out):
    if _host_backend_for(a, b) == "cuda":
        # The device upload takes C order; the CPU kernels read any strides.
        return _matmul_gpu_staged(np.ascontiguousarray(a), np.ascontiguousarray(b), out)
    return _matmul_cpu(a, b, out)
