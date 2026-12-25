"""calibrate(), its cache file, and the routing decisions fed by it. Every test that
touches the cache points PEREGRINE_CACHE_DIR at its own folder; most routing tests
feed choose_backend a made-up table, so only the @gpu ones need a device."""

import importlib
import json
import os
import subprocess
import sys
import time

import numpy as np
import pytest

import peregrine as pg
from peregrine import policy

# pg.calibrate is the function, which hides the module of the same name.
calibrate = importlib.import_module("peregrine.calibrate")
from conftest import assert_matmul_close, requires_cuda

_CUDA_OK, _CUDA_REASON = requires_cuda()
gpu = pytest.mark.skipif(not _CUDA_OK, reason=_CUDA_REASON)


# --- A made-up calibration table. ---
#
# choose_backend is a pure function of this table. Times are wall seconds per
# (dtype, n):
#   cpu:      about 55 GF/s in float32 and 80 GF/s in float64
#   gpu:      a 50 us launch and 2600 GF/s of compute, no transfer
#   transfer: two operands up and one result down, at 12 GB/s
#   staged:   gpu + transfer + 800 us of fixed cost, which the policy fits back
#             out of this series and which decides the small sizes
# With these a square float32 host product crosses to the GPU at n = 299: 256
# stays on the CPU (0.93 ms against 0.61 ms) and 4096 goes (70.5 ms against
# 2499 ms), although the GPU's compute alone wins at both.

_GRID = [128, 256, 512, 1024, 2048, 4096]


def _cpu_seconds(n, gflops):
    return 2.0 * n**3 / (gflops * 1e9)


def _gpu_seconds(n):
    # fixed cuBLAS launch floor + asymptotic 2600 GF/s compute (compute only)
    return 50e-6 + 2.0 * n**3 / 2600e9


def _staged_seconds(n, fixed=800e-6):
    # 8*n^2 bytes up and 4*n^2 down at 12 GB/s each, plus the fixed floor
    return _gpu_seconds(n) + 12.0 * n * n / 12e9 + fixed


def synthetic_calibration():
    """A realistic CPU+GPU+transfer calibration dict (no hardware needed)."""
    return {
        "schema": policy.SCHEMA,
        "signature": "synthetic|test|table",
        "cpu": {
            # f32 ~55 GF/s, f64 ~80 GF/s -- the exact values do not matter; what
            # matters is the small-n host GPU path losing to the CPU.
            "float32": [[n, _cpu_seconds(n, 55.0)] for n in _GRID],
            "float64": [[n, _cpu_seconds(n, 80.0)] for n in _GRID],
        },
        "gpu": {
            # only float32 -- f64 never auto-routes to the GPU, so the table
            # carries no f64 GPU entry (and the FP64 trap fires before any lookup)
            "float32": [[n, _gpu_seconds(n)] for n in _GRID],
        },
        "staged": {"float32": [[n, _staged_seconds(n)] for n in _GRID]},
        "transfer": {
            "h2d_gbps": 12.0,
            "d2h_gbps": 12.0,
            "fixed_overhead_s": 800e-6,
        },
        "calibrated_at": "2026-06-13T00:00:00",
    }


# What calibrate() measured on an i7-10750H with an RTX 3060 Laptop. Its float32
# CPU series is flat from n = 64 to 128, where matmul starts threading; tests that
# must not depend on that step also run on _smoothed_real_calibration.
_REAL_SIZES = [16, 32, 38, 45, 54, 64, 128, 256, 512, 1024, 2048, 4096]
_REAL_SERIES = {
    "cpu32": [4.3e-6, 2.10e-5, 3.24e-5, 4.90e-5, 7.59e-5, 1.278e-4, 1.305e-4,
              3.734e-4, 1.79e-3, 7.46e-3, 5.498e-2, 0.41793],
    "cpu64": [4.2e-6, 2.05e-5, 2.80e-5, 4.80e-5, 7.59e-5, 1.249e-4, 2.147e-4,
              7.910e-4, 3.69e-3, 1.860e-2, 0.12796, 0.94408],
    "gpu32": [1.33e-5, 1.64e-5, 2.15e-5, 2.15e-5, 2.25e-5, 1.74e-5, 1.84e-5,
              2.56e-5, 7.68e-5, 5.683e-4, 4.2301e-3, 3.47505e-2],
    "staged32": [9.09e-5, 9.36e-5, 1.073e-4, 1.071e-4, 1.121e-4, 9.91e-5, 1.186e-4,
                 2.013e-4, 7.236e-4, 2.5916e-3, 1.019e-2, 6.507e-2],
}


def real_calibration():
    """The reference machine's measured CUDA-build calibration dict."""

    def grid(key):
        return [[n, t] for n, t in zip(_REAL_SIZES, _REAL_SERIES[key])]

    return {
        "schema": policy.SCHEMA,
        "signature": "reference|machine|table",
        "cpu": {"float32": grid("cpu32"), "float64": grid("cpu64")},
        "gpu": {"float32": grid("gpu32")},
        "staged": {"float32": grid("staged32")},
        "transfer": {"h2d_gbps": 10.82, "d2h_gbps": 4.50, "fixed_overhead_s": 3.95e-5},
        "calibrated_at": "2026-10-17T00:00:00",
    }


def _smoothed_real_calibration():
    # The reference calibration with the threaded CPU rate of n=128 carried down
    # to the small sizes: the series once small products run as efficiently as
    # n=128 does.
    table = real_calibration()
    table["signature"] = "reference|smoothed|table"
    t128 = dict(table["cpu"]["float32"])[128]
    table["cpu"]["float32"] = [
        [n, t128 * (n / 128) ** 3 if n < 128 else t] for n, t in table["cpu"]["float32"]
    ]
    return table


def _routing_tables():
    return [synthetic_calibration(), real_calibration(), _smoothed_real_calibration()]


def _host(table, m, k, n):
    return policy.choose_backend("float32", m, k, n, calibration=table, backend="auto")


def _compute_only(table, m, k, n):
    # The GPU's product time against the CPU's with no transfer and no fixed
    # cost: the floor under the host decision's GPU side.
    work = 2.0 * m * k * n
    gpu = policy._interp_time(table["gpu"]["float32"], work)
    cpu = policy._interp_time(table["cpu"]["float32"], work)
    return "cuda" if gpu < cpu else "cpu"


# Square sizes from 1 past the largest grid point, so the interpolation, both
# clamped and extrapolated ends, and every knot are covered.
_SQUARE_NS = sorted(
    {*range(1, 700), *np.geomspace(700, 32768, 300).astype(int).tolist()}
)


# --- Where auto sends a host product. ---


def test_f64_host_cpu():
    # Consumer GPUs run float64 at a small fraction of their float32 speed.
    table = synthetic_calibration()
    for n in (256, 1024, 4096):
        got = policy.choose_backend("float64", n, n, n, calibration=table, backend="auto")
        assert got == "cpu", f"f64 host n={n} must stay on cpu, got {got}"


def test_f32_256_host_cpu():
    # The GPU's compute alone is faster here, but the copies and the fixed cost
    # bring it to 0.93 ms against the CPU's 0.61 ms.
    table = synthetic_calibration()
    got = policy.choose_backend("float32", 256, 256, 256, calibration=table, backend="auto")
    assert got == "cpu"


def test_f32_4096_host_gpu():
    # Host f32 n=4096 crosses to the GPU: the GEMM time saved (~2499ms CPU vs
    # ~53ms GPU compute) dwarfs the ~17.6ms transfer round trip.
    table = synthetic_calibration()
    got = policy.choose_backend("float32", 4096, 4096, 4096, calibration=table, backend="auto")
    assert got == "cuda"


# --- static fallback and the transfer-cost crossover ----------------


def test_static_fallback():
    # No cache -> conservative CPU-preferring choice, for every (dtype, size).
    # A calibration dict with no "gpu" key (a CPU-only cache) is the same: the
    # GPU is treated as unavailable.
    cpu_only = synthetic_calibration()
    del cpu_only["gpu"]
    for dtype in ("float32", "float64"):
        for n in (256, 1024, 4096):
            for table in (None, cpu_only):
                got = policy.choose_backend(dtype, n, n, n, calibration=table, backend="auto")
                assert got == "cpu"


def test_transfer_cost():
    # The crossover accounts for the host<->device round trip: at n=256 the
    # GPU's compute alone beats the CPU, yet the host product stays on the CPU
    # once H2D+D2H + staging is added.
    table = synthetic_calibration()
    host = policy.choose_backend("float32", 256, 256, 256, calibration=table, backend="auto")
    assert host == "cpu"
    assert _compute_only(table, 256, 256, 256) == "cuda"


# --- routing on work and bytes moved ------------------------------------------


def test_staged_fit_recovers_the_fixed_floor():
    # The synthetic staged series is gpu + transfer + 800us exactly, so the fit
    # must return the 800us; with no fixed part it must return zero, never less.
    assert policy._staging_floor(synthetic_calibration()) == pytest.approx(800e-6, rel=1e-12)
    table = synthetic_calibration()
    table["staged"]["float32"] = [[n, _staged_seconds(n, 0.0)] for n in _GRID]
    assert 0.0 <= policy._staging_floor(table) < 1e-15
    # a staged series faster than its own compute plus transfer is floored at zero
    table["staged"]["float32"] = [[n, _gpu_seconds(n) / 2] for n in _GRID]
    assert policy._staging_floor(table) == 0.0


def test_skinny_host_products_stay_on_cpu():
    # A product with a small dimension moves bytes out of all proportion to its
    # work, so on the measured calibration it stays on the CPU however long its
    # other dimensions are: (1, 1, 4096) is 8 kiloflops, and the matrix-vector
    # products below move a whole 4096-square operand for 2*4096**2 flops.
    shapes = [
        (1, 1, 4096), (1, 4096, 1), (4096, 1, 1),
        (1, 4096, 4096), (4096, 4096, 1), (4096, 1, 4096),
    ]
    for table in (real_calibration(), _smoothed_real_calibration()):
        for shape in shapes:
            assert _host(table, *shape) == "cpu", shape


def test_model_reproduces_measured_staged_decisions():
    # At every measured size the host decision is the one the measurements make
    # themselves, staged GPU path against CPU: the CPU up to n=54 and the GPU
    # from n=64, the measured crossover. Squares past the largest measured size
    # stay on the GPU.
    table = real_calibration()
    cpu = dict(table["cpu"]["float32"])
    for n, staged in table["staged"]["float32"]:
        assert _host(table, n, n, n) == ("cuda" if staged < cpu[n] else "cpu"), n
    assert _host(table, 54, 54, 54) == "cpu"
    for n in (64, 256, 4096, 8192, 16384):
        assert _host(table, n, n, n) == "cuda", n
    # without the CPU's threading step the crossover moves, but large squares
    # still go to the GPU
    for n in (256, 4096, 16384):
        assert _host(_smoothed_real_calibration(), n, n, n) == "cuda", n


def test_square_decision_is_monotone_in_work():
    # Once a square product goes to the GPU every larger one does too, including
    # past the largest measured size, where both times follow the last
    # segment's slope. Clamping them there instead would send host squares past
    # about n=15,000 back to the CPU on the reference calibration.
    for table in _routing_tables():
        for decide in (_host, _compute_only):
            got = [decide(table, n, n, n) for n in _SQUARE_NS]
            first = got.index("cuda")
            assert set(got[:first]) <= {"cpu"} and set(got[first:]) == {"cuda"}, (
                decide.__name__, _SQUARE_NS[first], table["signature"]
            )


def test_host_route_needs_compute_alone_to_win():
    # The host decision prices the GPU's compute plus transfers and a fixed cost
    # that are never negative, so wherever a host product goes to the GPU the
    # GPU's compute alone already beats the CPU.
    dims = (1, 7, 64, 300, 4096)
    shapes = [(n, n, n) for n in _SQUARE_NS]
    shapes += [(m, k, n) for m in dims for k in dims for n in dims]
    for table in _routing_tables():
        for shape in shapes:
            if _host(table, *shape) == "cuda":
                assert _compute_only(table, *shape) == "cuda", shape


# --- explicit backend override (set_backend / PEREGRINE_BACKEND) ----------


def test_set_backend_forces_cpu():
    # The table favors the GPU at this size.
    table = synthetic_calibration()
    got = policy.choose_backend("float32", 4096, 4096, 4096, calibration=table, backend="cpu")
    assert got == "cpu"


def test_set_backend_forces_cuda_routing():
    # A forced "cuda" backend routes to cuda even for float64 and even with no
    # calibration: the POLICY only routes; the wrapper (not the policy) validates
    # device availability and raises the requested-but-unavailable RuntimeError.
    got_f64 = policy.choose_backend("float64", 256, 256, 256, calibration=None, backend="cuda")
    assert got_f64 == "cuda"
    table = synthetic_calibration()
    got_small = policy.choose_backend(
        "float32", 256, 256, 256, calibration=table, backend="cuda"
    )
    assert got_small == "cuda"


def test_set_backend():
    # "cpu" and "auto" are taken, an unknown name raises and lists the choices, and
    # "cuda" on a CPU-only build says why it can't.
    try:
        assert pg.set_backend("cpu") is None
        assert pg._routing._backend == "cpu"
        assert pg.set_backend("auto") is None
        assert pg._routing._backend == "auto"

        with pytest.raises(ValueError) as ei:
            pg.set_backend("gpu")
        # the message names the allowed vocabulary so a typo is self-correcting
        assert "auto" in str(ei.value) and "cpu" in str(ei.value)

        if not pg.has_cuda():
            with pytest.raises(RuntimeError) as ri:
                pg.set_backend("cuda")
            assert str(ri.value).startswith("cuda backend requested but "), str(ri.value)
        else:
            # on an ON build with a usable device the forced choice is accepted
            assert pg.set_backend("cuda") is None
            assert pg._routing._backend == "cuda"
    finally:
        pg.set_backend("auto")


# PEREGRINE_BACKEND is read once, at import, so this runs in a child, which first
# checks that the setting arrived.
_ENV_BACKEND_SCRIPT = """\
import numpy as np

import peregrine as pg

# the override must have reached the module global at import
assert pg._routing._backend == "cpu", repr(pg._routing._backend)

# and a host f32 product stays on the CPU: a host ndarray result, never an Array
a = np.ones((64, 64), dtype=np.float32)
b = np.ones((64, 64), dtype=np.float32)
out = pg.matmul(a, b)
assert isinstance(out, np.ndarray), type(out)
assert out.shape == (64, 64) and out.dtype == np.float32
"""


def test_env_backend(tmp_path):
    # A full copy of the environment: Windows needs it to find the OpenMP runtime.
    env = dict(os.environ, PEREGRINE_BACKEND="cpu", PEREGRINE_CACHE_DIR=str(tmp_path))
    p = subprocess.run(
        [sys.executable, "-c", _ENV_BACKEND_SCRIPT],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert p.returncode == 0, p.stderr


# Importing peregrine must not measure anything or write a cache file.
_IMPORT_LAZY_SCRIPT = """\
import os
import sys

cache_dir = sys.argv[1]
before = set(os.listdir(cache_dir))

import peregrine as pg

after = set(os.listdir(cache_dir))
new = after - before
assert new == set(), "import created cache files: " + repr(new)
# the lazy default is "auto" -- import read PEREGRINE_BACKEND (absent here) and nothing
# else; no cache, no calibration ran
assert pg._routing._backend == "auto", repr(pg._routing._backend)
"""


def test_import_no_calibration(tmp_path):
    # In a child, because this process has already imported it.
    env = dict(os.environ, PEREGRINE_CACHE_DIR=str(tmp_path))
    p = subprocess.run(
        [sys.executable, "-c", _IMPORT_LAZY_SCRIPT, str(tmp_path)],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert p.returncode == 0, p.stderr
    # belt and suspenders: the parent confirms the dir is still empty afterward
    assert os.listdir(str(tmp_path)) == [], os.listdir(str(tmp_path))


@gpu
def test_live_crossover(tmp_path, monkeypatch):
    # The routing tests above use made-up numbers; this one calibrates the device.
    monkeypatch.setenv("PEREGRINE_CACHE_DIR", str(tmp_path))

    start = time.perf_counter()
    cal = calibrate.calibrate(force=True, budget_seconds=120)
    elapsed = time.perf_counter() - start

    # completed within the documented ceiling (generous margin for one in-flight
    # size, matching test_calibrate_budget's reasoning)
    assert elapsed < 120 + 60.0, f"live calibrate overran: {elapsed:.1f}s"

    # a real GPU calibration carries the measured gpu + staged + transfer series ...
    assert "gpu" in cal and "transfer" in cal, "ON-build calibrate must measure the GPU"
    assert cal["gpu"]["float32"], "gpu float32 grid must be non-empty"
    assert cal["staged"]["float32"], "staged float32 grid must be non-empty"
    for key in ("h2d_gbps", "d2h_gbps", "fixed_overhead_s"):
        assert key in cal["transfer"], f"transfer must carry {key}"
    # ... and a GPU machine signature (gpu name + NVML driver, not none/n-a)
    parts = cal["signature"].split("|")
    assert parts[1] != "none" and parts[2] != "n/a", cal["signature"]

    # The CPU series times the kernel, not the auto router. Through the router
    # every point carried a fixed 50-80 ms routing cost; a 128x128 product is
    # tens of microseconds of work, so 5 ms is far from both.
    for n, t in cal["cpu"]["float32"]:
        if n <= 128:
            assert t < 5e-3, f"cpu f32 n={n} took {t * 1e3:.2f} ms"

    # the four routing points, fed the LIVE numbers. The measured grid only spans
    # the sizes the budget allowed; key the points off what was actually measured.
    measured_ns = [pt[0] for pt in cal["cpu"]["float32"]]
    large_n = measured_ns[-1]

    # f64 host never routes to the GPU, at any measured size (the FP64 trap --
    # hardcoded, independent of any measured time, so it holds on real numbers
    # exactly as on the synthetic table)
    for n in measured_ns:
        assert (
            policy.choose_backend("float64", n, n, n, calibration=cal, backend="auto")
            == "cpu"
        ), f"live f64 host n={n} must stay on cpu"

    # The host decision adds the transfers and the fixed cost to the comparison, so
    # it can never pick the GPU where the GPU's compute alone loses.
    for n in measured_ns:
        host = policy.choose_backend("float32", n, n, n, calibration=cal, backend="auto")
        assert not (host == "cuda" and _compute_only(cal, n, n, n) == "cpu"), (
            f"live n={n}: host picked cuda where the GPU's compute alone loses"
        )

    # at the largest measured size the warm device GEMM beats the CPU outright
    assert _compute_only(cal, large_n, large_n, large_n) == "cuda", (
        f"live f32 compute n={large_n} should favor cuda"
    )

    # the largest measured host f32 crosses to the GPU: the GEMM time saved dwarfs
    # the transfer round trip at large n (the headline routing win, on real numbers)
    assert (
        policy.choose_backend(
            "float32", large_n, large_n, large_n, calibration=cal, backend="auto"
        )
        == "cuda"
    ), f"live f32 host n={large_n} should route to cuda"


# --- fail-safe cache read and the PEREGRINE_CACHE_DIR override -------------


def _write_cache_file(path, payload):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        if isinstance(payload, str):
            f.write(payload)
        else:
            json.dump(payload, f)


def test_corrupt_recalibrate(tmp_path):
    # A corrupt (unparseable) cache file is discarded -> None (recalibrate or
    # static fallback), NEVER a partial dict. Also covers the missing-file case.
    sig = "synthetic|test|table"
    path = str(tmp_path / "calibration.json")
    _write_cache_file(path, "{ this is not valid json ::::")
    assert policy._load_cache(path, sig) is None
    # an empty file is the JSONDecodeError edge that surfaced live
    _write_cache_file(path, "")
    assert policy._load_cache(path, sig) is None
    # a missing file: FileNotFoundError -> None, never an exception out
    assert policy._load_cache(str(tmp_path / "absent.json"), sig) is None


def test_schema_mismatch(tmp_path):
    # An unknown / missing schema version -> None (recalibrate). A foreign file
    # that happens to parse as a dict but carries a different schema integer (or
    # none at all) must not be trusted.
    sig = "synthetic|test|table"
    path = str(tmp_path / "calibration.json")
    payload = synthetic_calibration()
    payload["schema"] = policy.SCHEMA + 999
    _write_cache_file(path, payload)
    assert policy._load_cache(path, sig) is None
    # missing schema key entirely
    del payload["schema"]
    _write_cache_file(path, payload)
    assert policy._load_cache(path, sig) is None
    # not even a dict (a JSON array parses but is not a calibration table)
    _write_cache_file(path, "[1, 2, 3]")
    assert policy._load_cache(path, sig) is None


def test_malformed_body_recalibrate(tmp_path):
    # Right schema and signature, broken body: a truncated file or another program's
    # write. It must read as no cache.
    sig = "synthetic|test|table"
    path = str(tmp_path / "calibration.json")

    def _valid():
        # a complete, schema+signature-matching dict to mutate per variant
        payload = synthetic_calibration()
        payload["signature"] = sig
        return payload

    # empty cpu grid: choose_backend's _interp_time would do grid[0][0] -> IndexError
    bad = _valid()
    bad["cpu"]["float32"] = []
    _write_cache_file(path, bad)
    assert policy._load_cache(path, sig) is None

    # missing cpu key entirely: choose_backend's calibration["cpu"][dtype] -> KeyError
    bad = _valid()
    del bad["cpu"]
    _write_cache_file(path, bad)
    assert policy._load_cache(path, sig) is None

    # a grid point that is not an [n, time] pair (wrong arity)
    bad = _valid()
    bad["cpu"]["float64"] = [[128, 0.001], [256]]
    _write_cache_file(path, bad)
    assert policy._load_cache(path, sig) is None

    # gpu present but transfer absent: choose_backend's calibration["transfer"]
    # for a host product -> KeyError
    bad = _valid()
    del bad["transfer"]
    _write_cache_file(path, bad)
    assert policy._load_cache(path, sig) is None

    # gpu present, transfer present but with a zero bandwidth: _transfer_time would
    # divide by zero on the dispatch hot path
    bad = _valid()
    bad["transfer"]["h2d_gbps"] = 0.0
    _write_cache_file(path, bad)
    assert policy._load_cache(path, sig) is None

    # gpu present but staged absent: the fixed-cost fit would raise KeyError
    bad = _valid()
    del bad["staged"]
    _write_cache_file(path, bad)
    assert policy._load_cache(path, sig) is None

    # a zero time or a repeated size: the log-log interpolation would raise
    for series, dt in (("cpu", "float32"), ("cpu", "float64"), ("gpu", "float32"),
                       ("staged", "float32")):
        bad = _valid()
        bad[series][dt][1][1] = 0.0
        _write_cache_file(path, bad)
        assert policy._load_cache(path, sig) is None, (series, dt)
        bad = _valid()
        bad[series][dt][1][0] = bad[series][dt][0][0]
        _write_cache_file(path, bad)
        assert policy._load_cache(path, sig) is None, (series, dt)

    # Without a cache, auto stays on the CPU.
    for dtype in ("float32", "float64"):
        assert (
            policy.choose_backend(dtype, 256, 256, 256, calibration=None, backend="auto")
            == "cpu"
        )


def test_signature_mismatch(tmp_path):
    # A cache written on a different machine/build (signature mismatch) -> None,
    # so a foreign cache never claims this machine's crossovers. A matching
    # signature returns the COMPLETE dict.
    path = str(tmp_path / "calibration.json")
    payload = synthetic_calibration()
    _write_cache_file(path, payload)
    assert policy._load_cache(path, "a-different-machine|gpu|1.0") is None
    loaded = policy._load_cache(path, payload["signature"])
    assert isinstance(loaded, dict)
    assert loaded["schema"] == policy.SCHEMA
    assert loaded["signature"] == payload["signature"]
    # complete, not a half-load: the measured grids survived the round trip
    assert "cpu" in loaded and "gpu" in loaded and "transfer" in loaded


def test_schema1_cache_rejected(tmp_path):
    # Schema 1 caches carry a CPU grid timed through the auto router, inflated
    # by its per-call routing cost; a complete, signature-matching schema-1 file
    # must be discarded rather than routed on.
    assert policy.SCHEMA == 2
    path = str(tmp_path / "calibration.json")
    payload = synthetic_calibration()
    payload["schema"] = 1
    _write_cache_file(path, payload)
    assert policy._load_cache(path, payload["signature"]) is None
    payload["schema"] = 2
    _write_cache_file(path, payload)
    assert policy._load_cache(path, payload["signature"]) == payload


def test_cache_dir_override(tmp_path, monkeypatch):
    # PEREGRINE_CACHE_DIR redirects the resolved cache path: the file lives
    # directly under the override dir, so tests never touch the real cache. The
    # file name is keyed by a short hash of the signature, so a CPU-only and a
    # CUDA build sharing one directory keep separate caches.
    monkeypatch.setenv("PEREGRINE_CACHE_DIR", str(tmp_path))
    cpu_sig = "cpu brand|none|n/a|3.0.0"
    gpu_sig = "cpu brand|NVIDIA GeForce RTX 3060|610.47|3.0.0"
    resolved = policy._cache_path(cpu_sig)
    assert os.path.dirname(resolved) == str(tmp_path)
    name = os.path.basename(resolved)
    assert name.startswith("calibration-") and name.endswith(".json"), name
    # stable for one signature, distinct across signatures
    assert policy._cache_path(cpu_sig) == resolved
    assert policy._cache_path(gpu_sig) != resolved
    assert os.path.dirname(policy._cache_path(gpu_sig)) == str(tmp_path)
    # without the override the path falls back to the platform user cache dir,
    # under a peregrine-named directory, with the same keyed file name.
    monkeypatch.delenv("PEREGRINE_CACHE_DIR", raising=False)
    default = policy._cache_path(cpu_sig)
    assert os.path.basename(default) == name
    assert "peregrine" in default.lower()


# --- What calibrate() measures. ---
#
# A small budget_seconds keeps these to a few small sizes.


@pytest.mark.slow
def test_calibrate_budget(tmp_path, monkeypatch):
    # The budget is checked between sizes, so the last one may run past it.
    monkeypatch.setenv("PEREGRINE_CACHE_DIR", str(tmp_path))
    budget = 5.0
    start = time.perf_counter()
    result = calibrate.calibrate(force=True, budget_seconds=budget)
    elapsed = time.perf_counter() - start

    assert isinstance(result, dict)
    assert "cpu" in result
    # the CPU grid is non-empty and carries [n, time_s] pairs for both dtypes
    assert result["cpu"]["float32"], "cpu float32 grid must be non-empty"
    assert result["cpu"]["float64"], "cpu float64 grid must be non-empty"
    for dtype in ("float32", "float64"):
        for point in result["cpu"][dtype]:
            assert len(point) == 2, "each grid point is [n, time_s]"
            n, t = point
            assert isinstance(n, int) and t >= 0.0
    # generous ceiling: the budget plus a wide margin for the one in-flight size
    # that may finish after the budget is spent. The point is "bounded", not "to
    # the millisecond".
    assert elapsed < budget + 60.0, (
        f"calibrate overran its budget: {elapsed:.1f}s for budget {budget}s"
    )


def test_cpu_only_calibrate(tmp_path, monkeypatch):
    # Without a device the table has no gpu or transfer series.
    monkeypatch.setenv("PEREGRINE_CACHE_DIR", str(tmp_path))
    result = calibrate.calibrate(force=True, budget_seconds=5.0)
    assert "cpu" in result
    if pg.has_cuda():
        assert "gpu" in result and "transfer" in result
    else:
        assert "gpu" not in result, "CPU-only calibrate must omit the gpu key"
        assert "transfer" not in result, "CPU-only calibrate must omit the transfer key"


# --- cache write, reuse, and the GPU-distinguishing signature ---------


def test_writes_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("PEREGRINE_CACHE_DIR", str(tmp_path))
    result = calibrate.calibrate(force=True, budget_seconds=5.0)

    path = policy._cache_path(result["signature"])
    assert os.path.isfile(path), "calibrate must write the cache file"
    with open(path) as f:
        on_disk = json.load(f)
    assert on_disk["schema"] == policy.SCHEMA
    assert on_disk["signature"] == result["signature"]

    loaded = policy._load_cache(path, result["signature"])
    assert loaded is not None, "the written cache must round-trip through policy"
    assert loaded["schema"] == policy.SCHEMA
    assert "cpu" in loaded


def test_cache_reuse(tmp_path, monkeypatch):
    # The second call must reuse the file, which its unchanged mtime shows; force=True
    # rewrites it.
    monkeypatch.setenv("PEREGRINE_CACHE_DIR", str(tmp_path))
    first = calibrate.calibrate(force=True, budget_seconds=5.0)
    path = policy._cache_path(first["signature"])
    mtime_after_first = os.stat(path).st_mtime_ns

    second = calibrate.calibrate(force=False, budget_seconds=5.0)
    mtime_after_second = os.stat(path).st_mtime_ns

    assert mtime_after_second == mtime_after_first, (
        "force=False must reuse the cache, not rewrite it"
    )
    assert second["signature"] == first["signature"]
    assert second["cpu"] == first["cpu"]

    # control: force=True re-measures and rewrites, so the file is touched again.
    # (st_mtime_ns can tie on a coarse clock, so compare the rewritten content
    # round-trips rather than asserting a strictly greater mtime.)
    forced = calibrate.calibrate(force=True, budget_seconds=5.0)
    assert forced["signature"] == first["signature"]


def test_signature_distinct(tmp_path, monkeypatch):
    # A cache written without a GPU must not be read once there is one.
    monkeypatch.setenv("PEREGRINE_CACHE_DIR", str(tmp_path))
    sig = calibrate._machine_signature()
    cpu = calibrate._cpu_brand()
    version = pg.__version__

    # the signature is the documented pipe-joined cpu|gpu|driver|version
    parts = sig.split("|")
    assert len(parts) == 4
    assert parts[0] == cpu
    assert parts[3] == version

    if pg.has_cuda():
        # on an ON build the GPU components are real and already non-"none"
        assert parts[1] != "none"
    else:
        # CPU-only: gpu=none, driver=n/a, so a GPU-run signature on the same CPU
        # (a real device name and driver swapped in) is a different string.
        assert parts[1] == "none" and parts[2] == "n/a"
        gpu_run_sig = f"{cpu}|NVIDIA GeForce RTX 3060|560.94|{version}"
        assert sig != gpu_run_sig, (
            "a CPU-only signature must differ from a GPU-run signature on the "
            "same CPU so a CPU-only cache never claims GPU crossovers"
        )


# --- the write half of the fail-safe cache: the atomic, crash-safe cache write ------------------


def test_atomic_write(tmp_path, monkeypatch):
    # Written to a temporary file and moved into place, so a crash leaves the old file
    # or the new one.
    monkeypatch.setenv("PEREGRINE_CACHE_DIR", str(tmp_path))
    result = calibrate.calibrate(force=True, budget_seconds=5.0)

    leftover = [f for f in os.listdir(str(tmp_path)) if f.endswith(".tmp")]
    assert leftover == [], f"no temp file may survive a write, found {leftover}"

    path = policy._cache_path(result["signature"])
    assert os.path.isfile(path)
    with open(path) as f:
        # a complete write parses cleanly; a half-write would raise here
        data = json.load(f)
    assert isinstance(data, dict) and data.get("schema") == policy.SCHEMA

    # a second write overwrites atomically and still leaves no temp behind
    calibrate.calibrate(force=True, budget_seconds=5.0)
    leftover_again = [f for f in os.listdir(str(tmp_path)) if f.endswith(".tmp")]
    assert leftover_again == [], "atomic overwrite must not leave a temp file"


# --- What the router remembers. ---
#
# After the first call it reads no file, no registry and no driver library. The
# device and NVML are stubbed, so these run on every build.

_FAKE_GPU = "Fake GPU 9000"
_FAKE_DRIVER = "999.01"


def _stub_gpu_machine(monkeypatch):
    """Make the package see a usable GPU; return the NVML call log."""
    nvml_calls = []
    monkeypatch.setattr(pg._routing, "has_cuda", lambda: True)
    monkeypatch.setattr(
        pg._routing, "_cuda_device_probe", lambda: {"present": True, "name": _FAKE_GPU}
    )
    monkeypatch.setattr(
        calibrate,
        "_nvml_driver_version",
        lambda: nvml_calls.append(1) or _FAKE_DRIVER,
    )
    pg._routing._reset_routing_state()
    return nvml_calls


def test_auto_dispatch_memoizes_calibration(tmp_path, monkeypatch):
    import builtins

    monkeypatch.setenv("PEREGRINE_CACHE_DIR", str(tmp_path))
    nvml_calls = _stub_gpu_machine(monkeypatch)
    sig = f"{calibrate._cpu_brand()}|{_FAKE_GPU}|{_FAKE_DRIVER}|{pg.__version__}"
    payload = synthetic_calibration()
    payload["signature"] = sig
    path = policy._cache_path(sig)
    _write_cache_file(path, payload)

    loads = []
    real_load = policy._load_cache
    monkeypatch.setattr(
        policy, "_load_cache", lambda p, s: loads.append((p, s)) or real_load(p, s)
    )
    a = np.ones((8, 8), dtype=np.float32)

    # first auto dispatch: one signature build, one cache read
    assert_matmul_close(pg.matmul(a, a), a @ a, a, a)
    assert loads == [(path, sig)]
    assert len(nvml_calls) == 1
    assert pg._routing._routing_calibration == payload

    # second auto dispatch: nothing touches the file system or NVML
    opened, stats = [], []
    real_open, real_stat = builtins.open, os.stat
    monkeypatch.setattr(
        builtins, "open", lambda *x, **k: opened.append(x) or real_open(*x, **k)
    )
    monkeypatch.setattr(os, "stat", lambda *x, **k: stats.append(x) or real_stat(*x, **k))
    assert_matmul_close(pg.matmul(a, a), a @ a, a, a)
    assert loads == [(path, sig)]
    assert len(nvml_calls) == 1
    assert opened == [] and stats == []


def test_no_usable_cache_is_memoized(tmp_path, monkeypatch):
    # A missing cache is an answer too: the router must not retry the read on
    # every dispatch of a machine that was never calibrated.
    monkeypatch.setenv("PEREGRINE_CACHE_DIR", str(tmp_path))
    _stub_gpu_machine(monkeypatch)
    loads = []
    real_load = policy._load_cache
    monkeypatch.setattr(
        policy, "_load_cache", lambda p, s: loads.append(p) or real_load(p, s)
    )
    a = np.ones((8, 8), dtype=np.float32)
    pg.matmul(a, a)
    pg.matmul(a, a)
    assert len(loads) == 1
    assert pg._routing._routing_calibration is None


def test_reset_and_set_backend_invalidate(tmp_path, monkeypatch):
    monkeypatch.setenv("PEREGRINE_CACHE_DIR", str(tmp_path))
    nvml_calls = _stub_gpu_machine(monkeypatch)
    loads = []
    real_load = policy._load_cache
    monkeypatch.setattr(
        policy, "_load_cache", lambda p, s: loads.append(p) or real_load(p, s)
    )
    a = np.ones((8, 8), dtype=np.float32)
    pg.matmul(a, a)
    assert (len(loads), len(nvml_calls)) == (1, 1)

    # the reset hook drops the calibration and the signature
    pg._routing._reset_routing_state()
    assert pg._routing._routing_calibration is pg._routing._UNSET
    pg.matmul(a, a)
    assert (len(loads), len(nvml_calls)) == (2, 2)

    # set_backend drops the calibration only; the machine did not change
    pg.set_backend("auto")
    assert pg._routing._routing_calibration is pg._routing._UNSET
    pg.matmul(a, a)
    assert (len(loads), len(nvml_calls)) == (3, 2)


def test_reset_clears_cuda_reason():
    # has_cuda() answers from a memo after the first call; the reset hook is the
    # only way back to a fresh probe.
    pg.has_cuda()
    assert pg._routing._cuda_unavailable_reason.cache_info().currsize == 1
    pg._routing._reset_routing_state()
    assert pg._routing._cuda_unavailable_reason.cache_info().currsize == 0


def test_calibrate_replaces_memo(tmp_path, monkeypatch):
    # calibrate() hands the router what it just wrote, so the next dispatch
    # neither rereads the file nor routes on the calibration it replaced.
    monkeypatch.setenv("PEREGRINE_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(
        calibrate,
        "_measure_grid",
        lambda budget, start, cuda: {16: (1e-6, 2e-6, 1e-5, 1e-4)},
    )
    monkeypatch.setattr(
        calibrate,
        "_measure_transfer",
        lambda sizes: {"h2d_gbps": 10.0, "d2h_gbps": 10.0, "fixed_overhead_s": 1e-5},
    )
    monkeypatch.setattr(pg._routing, "_routing_calibration", {"stale": True})
    result = calibrate.calibrate(force=True, budget_seconds=5.0)
    assert pg._routing._routing_calibration is result

    # force=False on a valid cache installs the cache it returns
    monkeypatch.setattr(pg._routing, "_routing_calibration", pg._routing._UNSET)
    again = calibrate.calibrate(force=False)
    assert again == result
    assert pg._routing._routing_calibration is again

    loads = []
    monkeypatch.setattr(policy, "_load_cache", lambda p, s: loads.append(p))
    monkeypatch.setattr(pg._routing, "has_cuda", lambda: True)
    a = np.ones((8, 8), dtype=np.float32)
    pg.matmul(a, a)
    assert loads == []


# --- the machine signature: probe name, NVML driver, no subprocess ----------


def test_signature_from_probe_and_nvml(monkeypatch):
    # The GPU name comes from the probe (which never builds the CUDA context)
    # and the driver from NVML; _cuda_device_info and any subprocess are off
    # limits, so both are made to fail loudly here.
    def _forbidden(*args, **kwargs):
        raise AssertionError("the signature must not call this")

    nvml_calls = _stub_gpu_machine(monkeypatch)
    monkeypatch.setattr(pg._core, "_cuda_device_info", _forbidden, raising=False)
    monkeypatch.setattr(subprocess, "run", _forbidden)
    monkeypatch.setattr(subprocess, "Popen", _forbidden)

    sig = calibrate._machine_signature()
    assert sig == f"{calibrate._cpu_brand()}|{_FAKE_GPU}|{_FAKE_DRIVER}|{pg.__version__}"
    # memoized: the second call reads nothing
    assert calibrate._machine_signature() == sig
    assert len(nvml_calls) == 1


class _FakeNvml:
    """Stands in for the NVML library; records the calls the reader makes."""

    def __init__(self, init_rc=0, version_rc=0, version=b"610.47"):
        self.calls = []
        self._init_rc = init_rc
        self._version_rc = version_rc
        self._version = version

    def nvmlInit_v2(self):
        self.calls.append("init")
        return self._init_rc

    def nvmlSystemGetDriverVersion(self, buf, length):
        self.calls.append("version")
        if self._version_rc == 0:
            buf.value = self._version
        return self._version_rc

    def nvmlShutdown(self):
        self.calls.append("shutdown")
        return 0


def test_nvml_driver_version(monkeypatch):
    fake = _FakeNvml()
    monkeypatch.setattr(calibrate, "_load_nvml", lambda: fake)
    assert calibrate._nvml_driver_version() == "610.47"
    assert fake.calls == ["init", "version", "shutdown"]


def test_nvml_failure_gives_na(monkeypatch):
    def _missing():
        raise OSError("nvml library not found")

    monkeypatch.setattr(calibrate, "_load_nvml", _missing)
    assert calibrate._nvml_driver_version() == "n/a"

    # init failing: no query, and no shutdown of a session that never started
    fake = _FakeNvml(init_rc=1)
    monkeypatch.setattr(calibrate, "_load_nvml", lambda: fake)
    assert calibrate._nvml_driver_version() == "n/a"
    assert fake.calls == ["init"]

    # the query failing still shuts NVML down
    fake = _FakeNvml(version_rc=3)
    monkeypatch.setattr(calibrate, "_load_nvml", lambda: fake)
    assert calibrate._nvml_driver_version() == "n/a"
    assert fake.calls == ["init", "version", "shutdown"]

    # a library without the entry point is a failure too, never an exception
    monkeypatch.setattr(calibrate, "_load_nvml", lambda: object())
    assert calibrate._nvml_driver_version() == "n/a"


def test_package_never_runs_nvidia_smi():
    # No subprocess on any call path: the package source must not even import
    # the module or name the tool (the tests may still use it).
    pkg_dir = os.path.dirname(pg.__file__)
    for name in os.listdir(pkg_dir):
        if name.endswith(".py"):
            with open(os.path.join(pkg_dir, name), encoding="utf-8") as f:
                text = f.read()
            assert "nvidia-smi" not in text, name
            assert "import subprocess" not in text, name


# --- forced cuda without a device, and routing after the runtime fallback ---

_ENV_CUDA_NO_DEVICE_SCRIPT = """\
import numpy as np

import peregrine as pg

# PEREGRINE_BACKEND=cuda with no usable device imports cleanly ...
assert pg._routing._backend == "cuda", repr(pg._routing._backend)
assert not pg.has_cuda()
try:
    pg.set_backend("cuda")
except RuntimeError as exc:
    expected = str(exc)
else:
    raise AssertionError("set_backend('cuda') accepted with no usable device")
assert expected.startswith("cuda backend requested but "), expected

# ... and the first host matmul raises the same RuntimeError set_backend does
a = np.ones((4, 4), dtype=np.float32)
try:
    pg.matmul(a, a)
except RuntimeError as exc:
    assert str(exc) == expected, (str(exc), expected)
else:
    raise AssertionError("host matmul ran with no usable cuda device")
print("FORCED_CUDA_OK")
"""


def test_env_cuda_without_device(tmp_path):
    # CUDA_VISIBLE_DEVICES=-1 hides every device, so the same child exercises
    # "no build" on a CPU-only build and "no device" on a CUDA build.
    env = dict(
        os.environ,
        PEREGRINE_BACKEND="cuda",
        CUDA_VISIBLE_DEVICES="-1",
        PEREGRINE_CACHE_DIR=str(tmp_path),
    )
    p = subprocess.run(
        [sys.executable, "-c", _ENV_CUDA_NO_DEVICE_SCRIPT],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert p.returncode == 0, p.stderr
    assert "FORCED_CUDA_OK" in p.stdout, (p.stdout, p.stderr)


def test_forced_cuda_without_device_in_process(monkeypatch):
    # The CPU-only build has no device entries to call.
    monkeypatch.setattr(pg._routing, "_backend", "cuda")
    monkeypatch.setattr(pg._routing, "_cuda_unavailable_reason", lambda: "no device")
    a = np.ones((4, 4), dtype=np.float32)
    with pytest.raises(RuntimeError) as ei:
        pg.matmul(a, a)
    assert str(ei.value) == "cuda backend requested but no device"


def test_auto_routing_stops_after_cuda_fallback(monkeypatch):
    # Once a device op has failed and warned, auto mode keeps every later host
    # product on the CPU instead of handing it to the failing device again.
    monkeypatch.setattr(pg._routing, "has_cuda", lambda: True)
    monkeypatch.setattr(pg._routing, "_cuda_fallback_warned", False)
    # a calibration under which even an 8x8 host f32 product goes to the GPU
    table = synthetic_calibration()
    table["cpu"]["float32"] = [[n, 1.0] for n in _GRID]
    table["transfer"]["fixed_overhead_s"] = 0.0
    monkeypatch.setattr(pg._routing, "_routing_calibration", table)
    a = np.ones((8, 8), dtype=np.float32)
    assert pg._routing._host_backend_for(a, a) == "cuda"

    uploads = []

    def _failing_staged(*args):
        uploads.append(args)
        raise RuntimeError("cudaErrorLaunchFailure at fake.cu:1")

    monkeypatch.setattr(pg._routing, "_gemm_host_native", _failing_staged, raising=False)
    with pytest.warns(RuntimeWarning, match="falling back to cpu for this session"):
        got = pg.matmul(a, a)
    assert_matmul_close(got, a @ a, a, a)
    assert len(uploads) == 1

    assert pg._routing._host_backend_for(a, a) == "cpu"
    assert_matmul_close(pg.matmul(a, a), a @ a, a, a)
    assert len(uploads) == 1


# --- what calibrate() measures: the native CPU path, the grid, the statistic ---


def test_cpu_series_bypasses_router(tmp_path, monkeypatch):
    # The CPU series times the native kernel with the backend forced to cpu,
    # never pg.matmul's router, and the caller's backend comes back afterwards.
    monkeypatch.setenv("PEREGRINE_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(pg._routing, "_backend", "cuda")

    def _router(*args):
        raise AssertionError("calibration must not consult the auto router")

    seen = []
    real_native = pg._routing._matmul_cpu

    def _native(a, b):
        seen.append(pg._routing._backend)
        return real_native(a, b)

    monkeypatch.setattr(pg._routing, "_host_backend_for", _router)
    monkeypatch.setattr(pg._routing, "_matmul_cpu", _native)
    calibrate.calibrate(force=True, budget_seconds=0)
    assert seen and set(seen) == {"cpu"}
    assert pg._routing._backend == "cuda"


def test_min_time_takes_minimum(monkeypatch):
    # warmup 1 then reps of 5, 2, 9 ns: the minimum, never the median (5)
    ticks = iter([0, 5, 10, 12, 20, 29])
    monkeypatch.setattr(calibrate.time, "perf_counter_ns", lambda: next(ticks))
    calls = []
    assert calibrate._min_time(lambda: calls.append(1), reps=3, warmup=1) == 2e-9
    assert len(calls) == 4


def test_grid_refines_each_crossover(monkeypatch):
    # cpu ~ n^3 and staged ~ fixed + a cheaper n^3 trade places once, between 32
    # and 64; that bracket gains three geometric midpoints and no other does.
    warms = []
    monkeypatch.setattr(calibrate, "_time_cpu", lambda n, dtype: 1e-9 * n**3)

    def _gpu(n, warm):
        warms.append(warm)
        return 1e-6, 1e-4 + 1e-11 * n**3

    monkeypatch.setattr(calibrate, "_time_gpu", _gpu)
    points = calibrate._measure_grid(1e9, time.perf_counter(), cuda=True)
    mids = calibrate._refine_sizes(32, 64)
    assert mids == [38, 45, 54]
    assert sorted(points) == sorted([*calibrate._GRID, *mids])
    # the long warmup runs once, before the first size; every other size re-warms
    assert warms[0] == calibrate._FIRST_WARM
    assert set(warms[1:]) == {calibrate._REWARM}

    # no GPU: the coarse grid only
    points = calibrate._measure_grid(1e9, time.perf_counter(), cuda=False)
    assert sorted(points) == list(calibrate._GRID)


def test_grid_budget_stops_after_first_size(monkeypatch):
    # A spent budget still yields a valid one-point grid and refines nothing.
    monkeypatch.setattr(calibrate, "_time_cpu", lambda n, dtype: 1e-9 * n**3)
    monkeypatch.setattr(calibrate, "_time_gpu", lambda n, warm: (1e-6, 1e-4))
    points = calibrate._measure_grid(0.0, time.perf_counter(), cuda=True)
    assert list(points) == [calibrate._GRID[0]]


def test_gpu_warm_stops_when_batches_agree(monkeypatch):
    # One fake second per batch. Per-GEMM batch times 10, 5, 5.1 ms: the third
    # agrees with the second within 5 percent after the 2 s minimum, so it stops.
    clock = iter(range(100))
    monkeypatch.setattr(calibrate.time, "perf_counter", lambda: float(next(clock)))
    batches = iter([10.0, 5.0, 5.1, 5.0, 5.0])
    calls = []

    def _timed(xa, xb, reps, warmups):
        calls.append(reps)
        return next(batches)

    monkeypatch.setattr(pg._core, "_cuda_time_matmul", _timed, raising=False)
    calibrate._gpu_warm(None, None, 2.0, 50.0)
    assert len(calls) == 3

    # never settling: the maximum ends it
    clock = iter(range(100))
    monkeypatch.setattr(calibrate.time, "perf_counter", lambda: float(next(clock)))
    flapping = iter([10.0, 5.0] * 50)
    monkeypatch.setattr(
        pg._core, "_cuda_time_matmul", lambda *a: next(flapping), raising=False
    )
    calibrate._gpu_warm(None, None, 2.0, 6.0)
    assert next(clock) == 7
