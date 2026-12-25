"""Shared pytest infrastructure: hypothesis profiles, the slow marker, the
machine manifest header, and the three toleranced comparisons, one per family:
assert_matmul_close, assert_reduce_close, and assert_fused_close. An inline
rtol or atol anywhere else is a defect.

These compare with NumPy, whose own error is part of each bound, over the shapes
the kernels' edges need. test_accuracy.py holds the results to exact arithmetic.
docs/numerics.md states both contracts and where the constants come from.

Special values are exact everywhere: NaN positions, Inf positions, and Inf signs
must match NumPy, and the bound applies to what is finite on both sides.
"""

import os
import platform
import shutil
import subprocess
import tempfile

import numpy as np
import pytest
from hypothesis import settings

# A CUDA-enabled _core links cublas64_12.dll / cublasLt64_12.dll, which live in
# the toolkit bin and are NOT found by the secure DLL search Python uses for
# extension modules on Windows (PATH is ignored there since 3.8). Without this
# the CUDA build raises "DLL load failed" at import and test_cuda would error at
# collection instead of skipping cleanly. Best-effort and Windows-only: on the
# CPU-only build _core has no CUDA dependency so this changes nothing, and a
# missing CUDA_PATH simply skips. The production package wires its own import-
# time discovery; this is test-harness setup.
if os.name == "nt":
    _cuda_bin = os.path.join(os.environ.get("CUDA_PATH", ""), "bin")
    if _cuda_bin.strip(os.sep) and os.path.isdir(_cuda_bin):
        try:
            os.add_dll_directory(_cuda_bin)
        except OSError:
            pass

import peregrine as pg

try:
    from threadpoolctl import threadpool_info
except ImportError:
    threadpool_info = None

# hypothesis never reads the HYPOTHESIS_PROFILE env var on its own; only the
# --hypothesis-profile CLI flag is plugin-handled, and that flag cleanly
# overrides this load if ever passed. The explicit load below is therefore
# mandatory, not a convenience. deadline=None in both profiles: spike shapes
# breach the default 200 ms per-example deadline.
settings.register_profile("dev", max_examples=50, deadline=None)
settings.register_profile(
    "ci", max_examples=200, derandomize=True, print_blob=True, deadline=None
)
settings.load_profile(os.getenv("HYPOTHESIS_PROFILE", "dev"))

EPS64 = float(np.finfo(np.float64).eps)
EPS32 = float(np.finfo(np.float32).eps)
SMALLEST_SUBNORMAL = float(np.finfo(np.float64).smallest_subnormal)
SMALLEST_SUBNORMAL32 = float(np.finfo(np.float32).smallest_subnormal)
# How many eps of |a| @ |b| a matmul element, and of the sum of magnitudes a
# reduction, may be off by, whatever the length (docs/numerics.md).
MATMUL_EPS = 280
SUM_EPS = 90


def requires_cuda():
    """Return (ok, reason): whether the CUDA path can actually run here.

    ok is True only when _core was built with CUDA and pg.has_cuda() finds a
    usable device, so the CUDA tests skip with a stated reason everywhere else.
    """
    if not pg._core._has_cuda_build():
        return False, "built without cuda (PG_ENABLE_CUDA=OFF)"
    if not pg.has_cuda():
        return False, "no usable cuda device present"
    return True, ""


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: long-running property spikes")
    # The suite never routes on the developer's own calibration: a cache written
    # by pg.calibrate() sends large float32 host products to the GPU on a CUDA
    # build, which would make results depend on the machine's state. Tests that
    # need a calibration write one into their own directory; subprocesses
    # inherit this. Set here, not at import, because the benchmarks import this
    # module for its oracles and must route on the real calibration.
    os.environ.setdefault("PEREGRINE_CACHE_DIR", tempfile.mkdtemp(prefix="pg-test-cache-"))


@pytest.fixture(autouse=True)
def _fresh_routing_state():
    # The package memoizes the device verdict, the machine signature, and the
    # loaded calibration for the process. Tests point PEREGRINE_CACHE_DIR at a
    # new directory and stub the device per test, so each test must start from
    # nothing. Autouse fixtures set up first and tear down last, so this runs
    # after monkeypatch has restored every patched attribute.
    yield
    pg._routing._reset_routing_state()


def _gpu_manifest():
    """(gpu, driver) for the manifest header, best-effort, never raises.

    Returns ("none", "n/a") when there is no build, no device, or no nvidia-smi,
    so the header reads the same on every CPU-only run. It asks the build flag,
    not has_cuda(): a CPU-only build reads "none" whatever GPU the machine has.
    """
    if not pg._core._has_cuda_build():
        return "none", "n/a"
    smi = shutil.which("nvidia-smi")
    if smi is None:
        return "none", "n/a"
    try:
        out = subprocess.run(
            [smi, "--query-gpu=name,driver_version",
             "--format=csv,noheader"],
            capture_output=True, text=True, timeout=15,
        )
    except (OSError, subprocess.SubprocessError):
        return "none", "n/a"
    if out.returncode != 0 or not out.stdout.strip():
        return "none", "n/a"
    first = out.stdout.strip().splitlines()[0]
    name, _, driver = first.partition(",")
    return name.strip() or "none", driver.strip() or "n/a"


def pytest_report_header(config):
    if threadpool_info is None:
        pools = "threadpoolctl not installed"
    else:
        pools = "; ".join(
            f"{d.get('internal_api')} {d.get('version') or '?'} "
            f"({d.get('num_threads')} threads)"
            for d in threadpool_info()
        )
    gpu, driver = _gpu_manifest()
    return [
        f"machine: {platform.platform()} | python {platform.python_version()}",
        f"numpy {np.__version__} | pg {pg.__version__} "
        f"| cpu_features {pg.cpu_features()}",
        f"threadpools: {pools}",
        f"gpu: {gpu} | driver: {driver}",
    ]


def _finite_part(got, ref):
    """Check shape, dtype, and special values; return both arrays and the mask of
    the elements that are finite in both."""
    got, ref = np.asarray(got), np.asarray(ref)
    assert got.shape == ref.shape, f"shape mismatch: {got.shape} vs {ref.shape}"
    assert got.dtype == ref.dtype, f"dtype mismatch: {got.dtype} vs {ref.dtype}"
    np.testing.assert_array_equal(np.isnan(got), np.isnan(ref))
    np.testing.assert_array_equal(np.isinf(got), np.isinf(ref))
    inf = np.isinf(ref)
    # value equality at the inf positions checks each inf's sign
    np.testing.assert_array_equal(got[inf], ref[inf])
    return got, ref, np.isfinite(got) & np.isfinite(ref)


def _assert_within(got, ref, bound, what):
    # A non-finite bound would pass any result at all.
    assert np.isfinite(bound).all(), f"{what}: operand magnitudes overflow the bound"
    diff = np.abs(got.astype(np.float64) - ref.astype(np.float64))
    ok = diff <= bound
    if not ok.all():
        worst = int(np.argmax(diff - bound))
        raise AssertionError(
            f"{what} off at {int((~ok).sum())} of {diff.size} elements, worst "
            f"{float(diff.flat[worst]):.3e} against a bound of {float(bound.flat[worst]):.3e}"
        )


def assert_matmul_close(got, ref, a, b):
    """Assert the product got of a and b matches NumPy's ref.

    Peregrine's error is at most min(k, 280) * eps * (|a| @ |b|) plus k times
    the smallest subnormal, and NumPy's at most k * eps * (|a| @ |b|) in any
    order of adding. A float64 result is compared with ref under the sum of the
    two. A float32 one is compared with the float64 product instead, whose own
    error is far below the bound, so ref only settles the special values.

    Pass the operands actually multiplied. An element that is finite on both
    sides met no NaN and no Inf, so those count as 0 in |a| @ |b|.
    """
    got, ref, finite = _finite_part(got, ref)
    k = a.shape[1]
    wide = [np.where(np.isfinite(x), x, 0).astype(np.float64) for x in (a, b)]
    size = np.abs(wide[0]) @ np.abs(wide[1])
    if got.dtype == np.float64:
        bound = (min(k, MATMUL_EPS) + k) * EPS64 * size + 2 * k * SMALLEST_SUBNORMAL
    else:
        ref = wide[0] @ wide[1]
        bound = (min(k, MATMUL_EPS) * EPS32 + k * EPS64) * size + k * SMALLEST_SUBNORMAL32
    _assert_within(got[finite], ref[finite], bound[finite], f"matmul (k={k})")


def assert_reduce_close(got, ref, a, axis, kind="sum"):
    """Assert the sum or mean got of a over axis matches NumPy's ref.

    NumPy adds along a non-contiguous axis one element after another, so its
    error can reach r * eps * S, for r addends whose magnitudes sum to S.
    Peregrine's is at most 90 * eps * S. The bound is the two together; a mean
    divides it by r and rounds the division on each side.

    Pass the operand actually reduced as a. A finite output met no NaN and no
    Inf, so those count as 0 in S.
    """
    got, ref, finite = _finite_part(got, ref)
    r = a.size if axis is None else a.shape[axis]
    size = np.where(np.isfinite(a), np.abs(a), 0).sum(axis=axis, dtype=np.float64)
    info = np.finfo(got.dtype)
    bound = np.asarray((r + SUM_EPS) * float(info.eps) * size)
    if kind == "mean":
        bound = bound / max(r, 1) + 2 * float(info.eps) * np.abs(ref).astype(np.float64)
        bound = bound + float(info.smallest_subnormal)
    _assert_within(got[finite], ref[finite], bound[finite], f"{kind} (r={r})")


def assert_fused_close(got, ref, *terms):
    """Assert an elementwise result matches the NumPy expression ref.

    terms are the products the expression adds up, as NumPy rounds them: x*y for
    fma3, a*x and b*y for axpby on the GPU. ref rounds each product and then the
    sum, and a fused result rounds only at the end, so the two differ by at most
    eps * (sum of |terms| + |ref|) plus two subnormal steps. Without the terms a
    bound relative to ref alone fails wherever x*y nearly cancels z.
    """
    got, ref, finite = _finite_part(got, ref)
    info = np.finfo(got.dtype)
    size = np.abs(ref).astype(np.float64)
    for t in terms:
        size = size + np.abs(t).astype(np.float64)
    bound = float(info.eps) * size + 2 * float(info.smallest_subnormal)
    _assert_within(got[finite], ref[finite], bound[finite], "fused op")
