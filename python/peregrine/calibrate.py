"""Times this machine's matmul on both sides and writes the cache policy.py reads.

Each point is the minimum over a few runs after warmup, because the system, the
display and a clock change only ever add time. The display GPU idles at low clocks,
so it runs products until two batches agree before the first measurement, and
briefly again before each size. The series are

* ``cpu``: the native kernel, with the backend forced to ``"cpu"``, since the auto
  router would add its own cost and could send the product to the GPU;
* ``gpu``: the product on the device alone, timed by CUDA events;
* ``staged``: upload, product and download, the route auto takes;
* ``transfer``: the upload and download bandwidths.

A CPU-only build writes only ``cpu``. Importing this module runs nothing.
"""

from __future__ import annotations

import datetime
import functools
import json
import os
import platform
import time

import numpy as np

import peregrine as pg

from . import _core, _device, _routing
from .policy import SCHEMA, _cache_path, _load_cache

# The grid only has to bracket each place where the CPU and the staged GPU route
# trade the lead; more sizes are measured inside those brackets afterwards.
_GRID = (16, 32, 64, 128, 256, 512, 1024, 2048, 4096)

# Sizes added to each bracket, spaced geometrically since time is a power of n.
_REFINE_POINTS = 3

# One representative time per size is enough here; the benchmark's 30 samples
# would take minutes at n = 4096.
_WARMUP = 2
_REPS_SMALL = 5  # n <= 1024
_REPS_LARGE = 3  # n > 1024
_LARGE_N = 1024

_GPU_WARMUP = 2
_GPU_REPS = 5

# (minimum, maximum) seconds of continuous GEMMs. The first warmup lifts the GPU
# out of its idle clock state; the short one before each size undoes the decay
# while the CPU side of that size was being measured.
_FIRST_WARM = (2.0, 4.0)
_REWARM = (0.2, 1.0)
# Two consecutive warmup batches within this fraction of each other mean the
# clocks have settled.
_WARM_AGREE = 0.05
# One warmup batch lasts about this long, so a batch is a stable sample.
_WARM_BATCH_S = 0.05


def _reps_for(n: int) -> int:
    return _REPS_LARGE if n > _LARGE_N else _REPS_SMALL


def _min_time(fn, reps: int, warmup: int) -> float:
    """The smallest time of ``fn()``, in seconds; build its inputs outside it."""
    for _ in range(warmup):
        fn()
    best = None
    for _ in range(reps):
        t0 = time.perf_counter_ns()
        fn()
        t = (time.perf_counter_ns() - t0) / 1e9
        best = t if best is None else min(best, t)
    return best


def _cpu_brand() -> str:
    """The CPU's marketing name. ``platform.processor()`` gives only a family and model on Windows."""
    if os.name == "nt":
        try:
            import winreg

            key = winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            )
            try:
                brand, _ = winreg.QueryValueEx(key, "ProcessorNameString")
            finally:
                winreg.CloseKey(key)
            if brand:
                return brand.strip()
        except OSError:
            pass
    else:
        try:
            with open("/proc/cpuinfo") as f:
                for line in f:
                    if line.startswith("model name"):
                        return line.split(":", 1)[1].strip()
        except OSError:
            pass
    return platform.processor() or "unknown"


def _load_nvml():
    """The NVIDIA driver's own library, by absolute path, so no search path can swap in another.

    It is in System32 for DCH drivers and in the NVSMI folder for standard ones. On
    Linux the driver ships the versioned name. Raises OSError when there is none.
    """
    import ctypes

    if os.name != "nt":
        return ctypes.CDLL("libnvidia-ml.so.1")
    candidates = []
    system_root = os.environ.get("SystemRoot")
    if system_root:
        candidates.append(os.path.join(system_root, "System32", "nvml.dll"))
    program_files = os.environ.get("ProgramW6432")
    if program_files:
        candidates.append(
            os.path.join(program_files, "NVIDIA Corporation", "NVSMI", "nvml.dll")
        )
    for path in candidates:
        try:
            return ctypes.CDLL(path)
        except OSError:
            continue
    raise OSError("nvml library not found")


def _nvml_driver_version() -> str:
    """The NVIDIA driver version, or ``"n/a"``.

    It is part of the cache's key because a driver update can change the speed of
    products and transfers. cudaDriverGetVersion reports the highest CUDA version
    supported, which many drivers share.
    """
    import ctypes

    try:
        nvml = _load_nvml()
        if nvml.nvmlInit_v2() != 0:
            return "n/a"
        try:
            # NVML documents 80 bytes, terminator included, as the maximum.
            buf = ctypes.create_string_buffer(80)
            if nvml.nvmlSystemGetDriverVersion(buf, ctypes.c_uint(80)) != 0:
                return "n/a"
            return buf.value.decode("ascii").strip() or "n/a"
        finally:
            nvml.nvmlShutdown()
    except (OSError, AttributeError, ValueError):
        return "n/a"


@functools.cache
def _machine_signature() -> str:
    """``cpu|gpu|driver|version``, which names the machine and build a cache belongs to.

    Without a device it says ``none|n/a``, so a cache written without a GPU is not
    read once there is one. Kept for the process, because every auto-routed call
    needs it.
    """
    cpu = _cpu_brand()
    if _routing.has_cuda():
        gpu = _routing._cuda_device_probe()["name"] or "none"
        driver = _nvml_driver_version()
    else:
        gpu = "none"
        driver = "n/a"
    return f"{cpu}|{gpu}|{driver}|{pg.__version__}"


def _write_cache_atomic(path: str, payload: dict) -> None:
    """Write JSON to a temporary file and move it into place, so a crash leaves the old file or the new one."""
    import tempfile

    directory = os.path.dirname(path)
    os.makedirs(directory, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=directory, suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(payload, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _seeded_square(n: int, dtype) -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.standard_normal((n, n)).astype(dtype)


def _time_cpu(n: int, dtype) -> float:
    a = _seeded_square(n, dtype)
    b = _seeded_square(n, dtype)
    return _min_time(lambda: _routing._matmul_cpu(a, b), _reps_for(n), _WARMUP)


def _gpu_warm(xa, xb, min_seconds: float, max_seconds: float) -> None:
    """Run products on the device until two batches agree, for at least and at most these times."""
    start = time.perf_counter()
    reps = 1
    prev = None
    while True:
        ms = _core._cuda_time_matmul(xa, xb, reps, 0)
        elapsed = time.perf_counter() - start
        settled = prev is not None and abs(ms - prev) <= _WARM_AGREE * prev
        if (settled and elapsed >= min_seconds) or elapsed >= max_seconds:
            return
        prev = ms
        reps = max(1, int(_WARM_BATCH_S / max(ms / 1e3, 1e-7)))


def _time_gpu(n: int, warm: tuple) -> tuple:
    """``(device_s, staged_s)`` in float32, the only dtype auto sends to the GPU."""
    a = _seeded_square(n, np.float32)
    b = _seeded_square(n, np.float32)
    xa = _device._to_device_native(a)
    xb = _device._to_device_native(b)
    _gpu_warm(xa, xb, *warm)
    # One event pair per call, so the minimum is taken per repetition.
    device_ms = min(
        _core._cuda_time_matmul(xa, xb, 1, 0) for _ in range(_GPU_REPS)
    )
    staged = _min_time(lambda: _routing._matmul_gpu_staged(a, b), _reps_for(n), _WARMUP)
    return device_ms / 1e3, staged


def _refine_sizes(lo: int, hi: int) -> list:
    steps = _REFINE_POINTS + 1
    mids = {round(lo * (hi / lo) ** (i / steps)) for i in range(1, steps)}
    return sorted(mids - {lo, hi})


def _measure_grid(budget_seconds: float, start: float, cuda: bool) -> dict:
    """``{n: (cpu_f32_s, cpu_f64_s, gpu_s, staged_s)}``, the last two None without a device.

    The budget is checked between sizes, so the last one may run past it, and the
    smallest is always measured.
    """
    points = {}

    def out_of_budget() -> bool:
        return bool(points) and (time.perf_counter() - start) >= budget_seconds

    def measure(n: int, warm: tuple) -> None:
        cpu32 = _time_cpu(n, np.float32)
        cpu64 = _time_cpu(n, np.float64)
        gpu, staged = _time_gpu(n, warm) if cuda else (None, None)
        points[n] = (cpu32, cpu64, gpu, staged)

    for n in _GRID:
        if out_of_budget():
            break
        measure(n, _REWARM if points else _FIRST_WARM)

    if cuda:
        coarse = sorted(points)
        for lo, hi in zip(coarse, coarse[1:]):
            cpu_wins_lo = points[lo][0] < points[lo][3]
            cpu_wins_hi = points[hi][0] < points[hi][3]
            if cpu_wins_lo == cpu_wins_hi:
                continue
            for n in _refine_sizes(lo, hi):
                if out_of_budget():
                    break
                measure(n, _REWARM)
    return points


def _measure_transfer(sizes: list) -> dict:
    """The two bandwidths, from the largest size, and the fixed cost of a round trip, from the smallest."""
    def _upload(arr):
        dev = _device._to_device_native(arr)
        _core._cuda_sync()
        return dev

    def _h2d(arr) -> float:
        return _min_time(lambda: _upload(arr), _GPU_REPS, _GPU_WARMUP)

    def _d2h(dev) -> float:
        return _min_time(lambda: _device._from_device_native(dev), _GPU_REPS, _GPU_WARMUP)

    big = sizes[-1]
    a_big = _seeded_square(big, np.float32)
    dev_big = _device._to_device_native(a_big)
    big_bytes = big * big * 4
    h2d_big = _h2d(a_big)
    d2h_big = _d2h(dev_big)
    # A coarse timer can read 0 for a fast transfer.
    h2d_gbps = big_bytes / max(h2d_big, 1e-9) / 1e9
    d2h_gbps = big_bytes / max(d2h_big, 1e-9) / 1e9

    small = sizes[0]
    a_small = _seeded_square(small, np.float32)
    dev_small = _device._to_device_native(a_small)
    small_bytes = small * small * 4
    round_trip_small = _h2d(a_small) + _d2h(dev_small)
    # What the bandwidth doesn't explain of the smallest round trip is fixed cost.
    explained = small_bytes / (max(h2d_gbps, 1e-12) * 1e9) + \
        small_bytes / (max(d2h_gbps, 1e-12) * 1e9)
    fixed_overhead_s = max(round_trip_small - explained, 0.0)

    return {
        "h2d_gbps": h2d_gbps,
        "d2h_gbps": d2h_gbps,
        "fixed_overhead_s": fixed_overhead_s,
    }


def calibrate(force: bool = False, budget_seconds: float = 120) -> dict:
    """Time matmul on this machine, on the CPU and on the GPU if there is one.

    With a CUDA device, ``set_backend("auto")`` uses the result to decide which host
    float32 products go to it. The result is kept for this process and written to a
    file in ``PEREGRINE_CACHE_DIR``, or else the user's cache folder, for the next.

    Parameters
    ----------
    force : bool, optional
        Measure again even when this machine already has a cache file.
    budget_seconds : float, optional
        No further size is started once this much time has passed (default 120).
        The one being measured finishes.

    Returns
    -------
    dict
        ``"cpu"`` holds ``[n, seconds]`` pairs for each dtype. ``"gpu"``,
        ``"staged"`` and ``"transfer"`` are there only with a CUDA device.

    Examples
    --------
    >>> import os, tempfile
    >>> from peregrine.calibrate import calibrate
    >>> with tempfile.TemporaryDirectory() as d:
    ...     os.environ["PEREGRINE_CACHE_DIR"] = d
    ...     try:
    ...         result = calibrate(force=True, budget_seconds=1)
    ...     finally:
    ...         del os.environ["PEREGRINE_CACHE_DIR"]
    >>> "cpu" in result
    True
    """
    signature = _machine_signature()
    path = _cache_path(signature)

    if not force:
        cached = _load_cache(path, signature)
        if cached is not None:
            _routing._install_routing_calibration(cached)
            return cached

    start = time.perf_counter()
    cuda = _routing.has_cuda()
    # The CPU series must time the CPU even under a forced or cached GPU route.
    saved_backend = _routing._backend
    _routing._backend = "cpu"
    try:
        points = _measure_grid(budget_seconds, start, cuda)
        sizes = sorted(points)
        transfer = _measure_transfer(sizes) if cuda else None
    finally:
        _routing._backend = saved_backend

    payload = {
        "schema": SCHEMA,
        "signature": signature,
        "cpu": {
            "float32": [[n, points[n][0]] for n in sizes],
            "float64": [[n, points[n][1]] for n in sizes],
        },
        "calibrated_at": datetime.datetime.now().isoformat(),
    }

    if cuda:
        payload["gpu"] = {"float32": [[n, points[n][2]] for n in sizes]}
        payload["staged"] = {"float32": [[n, points[n][3]] for n in sizes]}
        payload["transfer"] = transfer

    _write_cache_atomic(path, payload)
    _routing._install_routing_calibration(payload)
    return payload
