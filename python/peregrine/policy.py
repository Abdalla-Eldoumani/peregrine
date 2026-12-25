"""Where a host product runs: the calibration cache and the choice it feeds.

``choose_backend`` compares measured times, interpolated at the product's work,
and not one GFLOP/s figure per side. With one figure every product goes to the
GPU, a 256x256 one included, because the small ones never reach the GPU's top
speed: launching the work and staging the copies takes most of their time.

The cache is JSON, so reading a tampered one can't run code. The worst it can do
is send a product to the slower side.
"""

import json
import math
import os

# Bump when a field of the calibration dict changes: calibrate.py writes it and
# _load_cache rejects any other. Schema 1 timed the CPU through the auto router,
# so its CPU times include the router's own cost.
SCHEMA = 2

# "cpu" and "cuda" force that side without consulting the calibration; "auto"
# runs the measured policy. The wrapper checks PEREGRINE_BACKEND and set_backend
# against this set.
BACKENDS = ("auto", "cpu", "cuda")


def _cache_path(signature: str) -> str:
    """The cache file for one machine signature, in PEREGRINE_CACHE_DIR or the user's cache folder.

    The name carries a hash of the signature, so a CPU-only build and a CUDA build
    keep separate files. The imports are here because only dispatch needs them.
    """
    import hashlib

    override = os.environ.get("PEREGRINE_CACHE_DIR")
    if override:
        base = override
    else:
        import platformdirs

        base = platformdirs.user_cache_dir("peregrine", appauthor=False)
    digest = hashlib.sha256(signature.encode("utf-8")).hexdigest()[:12]
    return os.path.join(base, f"calibration-{digest}.json")


def _load_cache(path: str, expected_signature: str):
    """The calibration dict in ``path``, or None when there isn't a complete one for this machine.

    A matching schema and signature don't prove the rest is whole, since the file
    may be cut short or written by something else, so the grids are checked too:
    choose_backend indexes them, divides by them and takes their logs.
    """
    try:
        with open(path, "r") as f:
            data = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return None
    if not isinstance(data, dict) or data.get("schema") != SCHEMA:
        return None
    if data.get("signature") != expected_signature:
        return None
    cpu = data.get("cpu")
    if not isinstance(cpu, dict):
        return None
    if not (_is_grid(cpu.get("float32")) and _is_grid(cpu.get("float64"))):
        return None
    gpu = data.get("gpu")
    if gpu is not None:
        staged = data.get("staged")
        if not (
            isinstance(gpu, dict)
            and _is_grid(gpu.get("float32"))
            and isinstance(staged, dict)
            and _is_grid(staged.get("float32"))
        ):
            return None
        transfer = data.get("transfer")
        if not isinstance(transfer, dict) or not all(
            k in transfer for k in ("h2d_gbps", "d2h_gbps", "fixed_overhead_s")
        ):
            return None
        if not (transfer["h2d_gbps"] > 0 and transfer["d2h_gbps"] > 0):
            return None
    return data


def _is_grid(grid) -> bool:
    # The log-log interpolation divides by logs of neighbouring sizes and times,
    # so it needs positive values and strictly ascending sizes.
    return (
        isinstance(grid, list)
        and len(grid) > 0
        and all(isinstance(p, list) and len(p) == 2 and p[0] > 0 and p[1] > 0 for p in grid)
        and all(p[0] < q[0] for p, q in zip(grid, grid[1:]))
    )


def _interp_time(grid, flops) -> float:
    """The time of a product of ``flops`` work, read off a grid of square products.

    ``grid`` is ascending ``[n, seconds]`` pairs. A product's time is close to a
    power of its work, which is a straight line between logs, so that is what is
    drawn between neighbours. Below the grid the time is clamped, since nothing
    measured says how much faster a smaller product is. Above it the last slope
    goes on: clamping would freeze both sides' compute while the transfers kept
    growing, and send the largest products back to the CPU.
    """
    side = (flops / 2.0) ** (1.0 / 3.0)
    if side <= grid[0][0] or len(grid) == 1:
        return grid[0][1]
    i = 1
    while i < len(grid) - 1 and side > grid[i][0]:
        i += 1
    (n0, t0), (n1, t1) = grid[i - 1], grid[i]
    return t0 * (side / n0) ** (math.log(t1 / t0) / math.log(n1 / n0))


def _transfer_time(transfer, m, k, n) -> float:
    """Seconds to send a float32 product's operands up and its result back."""
    # The floor keeps a bandwidth that rounded to almost nothing from dividing by
    # zero; the GPU just loses.
    up = 4.0 * (m * k + k * n) / (max(transfer["h2d_gbps"], 1e-12) * 1e9)
    down = 4.0 * m * n / (max(transfer["d2h_gbps"], 1e-12) * 1e9)
    return up + down


def _staging_floor(calibration) -> float:
    """The fixed cost of the staged GPU route, in seconds, fitted to its measured series.

    A staged square product should take gpu + transfer + fixed. This is the fixed
    cost with the least squared relative error over the series, which is the mean of
    what is left, ``staged - gpu - transfer``, weighted by ``1/staged**2``. An
    absolute fit would be settled by the largest sizes, where what is left is error
    in the transfer times, while the fixed cost only matters at the small ones.
    """
    gpu = calibration["gpu"]["float32"]
    # calibrate() times both series at the same sizes, so the lookup is exact
    # and the interpolation only serves a cache written some other way.
    gpu_at = dict(gpu)
    # A square product moves n**2 times the bytes of a 1x1x1 one each way.
    unit_transfer = _transfer_time(calibration["transfer"], 1, 1, 1)
    num = den = 0.0
    for n, staged in calibration["staged"]["float32"]:
        g = gpu_at[n] if n in gpu_at else _interp_time(gpu, 2.0 * n**3)
        w = 1.0 / staged**2
        num += w * (staged - g - unit_transfer * n * n)
        den += w
    return max(num / den, 0.0)


def choose_backend(dtype, m, k, n, *, calibration, backend) -> str:
    """``"cpu"`` or ``"cuda"`` for one product of host arrays, (m, k) times (k, n).

    A forced ``backend`` wins, for float64 too; the caller checks that the device
    exists. Under ``"auto"``, float64 stays on the CPU, because consumer GPUs run it
    at a small fraction of their float32 speed, and so does everything when
    ``calibration`` is None or has no ``"gpu"`` series. A float32 product goes to
    whichever side the measured times favor at its work, with the bytes it moves and
    the staged route's fixed cost added to the GPU's.

    >>> from peregrine import policy
    >>> policy.choose_backend("float32", 256, 256, 256, calibration=None, backend="auto")
    'cpu'
    """
    if backend == "cpu":
        return "cpu"
    if backend == "cuda":
        return "cuda"

    if dtype == "float64":
        return "cpu"

    if calibration is None or not calibration.get("gpu"):
        return "cpu"

    # The work is formed in double in the same order the native entry forms it,
    # so both sides compare the same number to the bound.
    flops = 2.0 * m * k * n
    cpu_t = _interp_time(calibration["cpu"][dtype], flops)
    gpu_t = _interp_time(calibration["gpu"][dtype], flops)

    # The fixed cost keeps the small products on the CPU, and the bytes keep a
    # matrix-vector product there at any size.
    host_t = (
        gpu_t
        + _transfer_time(calibration["transfer"], m, k, n)
        + _staging_floor(calibration)
    )
    return "cuda" if host_t < cpu_t else "cpu"


# The walk in f32_cpu_flops_bound steps through the work F by this ratio, up to a
# cube of side 2**20, whose operands would take 13 TB.
_BOUND_STEP = 2.0 ** (1.0 / 32.0)
_BOUND_TOP = 2.0 * 2.0**60


def f32_cpu_flops_bound(calibration) -> float:
    """The work, ``2*m*k*n``, up to which every host float32 product stays on the CPU.

    The native matmul entry runs a product this small without asking
    choose_backend, so the bound may never admit a shape that choose_backend would
    send to the GPU. For work F, no shape's GPU cost is below ``gpu_t(F) + fixed +
    12*(F/2)**(2/3) / bandwidth``: ``4*(m*k + k*n + m*n) >= 12*(m*k*n)**(2/3)`` with
    equality for a cube (AM-GM), and no byte moves faster than the faster direction.

    The walk includes every calibration size, so both times are monotone between
    neighbouring points. A step passes only if the CPU's slower end is no slower
    than the GPU's faster end plus the costs at the step's start, which covers
    everything in between. The result is 0.0 when even the smallest product may go
    to the GPU and inf when none does or there is no calibration.

    >>> from peregrine import policy
    >>> policy.f32_cpu_flops_bound(None)
    inf
    """
    if calibration is None or not calibration.get("gpu"):
        return math.inf
    cpu = calibration["cpu"]["float32"]
    gpu = calibration["gpu"]["float32"]
    fixed = _staging_floor(calibration)
    transfer = calibration["transfer"]
    bandwidth = max(transfer["h2d_gbps"], transfer["d2h_gbps"], 1e-12) * 1e9
    steps = math.ceil(math.log(_BOUND_TOP / 2.0) / math.log(_BOUND_STEP))
    points = sorted(
        {2.0 * _BOUND_STEP**i for i in range(steps + 1)}
        | {2.0 * n**3 for n, _ in cpu + gpu if 2.0 * n**3 < _BOUND_TOP}
    )
    bound = 0.0
    lo = points[0]
    cpu_lo, gpu_lo = _interp_time(cpu, lo), _interp_time(gpu, lo)
    for hi in points[1:]:
        cpu_hi, gpu_hi = _interp_time(cpu, hi), _interp_time(gpu, hi)
        floor = min(gpu_lo, gpu_hi) + fixed + 12.0 * (lo / 2.0) ** (2.0 / 3.0) / bandwidth
        if max(cpu_lo, cpu_hi) > floor:
            return bound
        bound, lo, cpu_lo, gpu_lo = hi, hi, cpu_hi, gpu_hi
    return math.inf
