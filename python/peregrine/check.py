"""Try Peregrine's promises on this machine: ``python -m peregrine.check``.

It multiplies a set of matrices on 1 to 8 threads, in C and in Fortran order, and
compares the bits, measures the error of long products against exact arithmetic, and
forks a process after a threaded product. It prints what it saw next to what NumPy
did and exits with 1 if a promise is broken.
"""

import hashlib
import json
import math
import os
import subprocess
import sys
import time

import numpy as np

import peregrine as pg

THREADS = range(1, 9)
# The most eps * (|a| @ |b|) an element of a product may be off by, however long
# the inner dimension is (docs/numerics.md).
BOUND = 280
DTYPES = (np.float32, np.float64)
FORTRAN = ", both in Fortran order"
# (m, k, n), at least one for every way a product is split between threads.
SHAPES = [
    (90, 96, 88), (1, 700, 5000), (5000, 700, 1), (4, 300, 6000), (6000, 300, 3), (900, 3, 1100),
    (333, 750, 250), (513, 700, 257), (700, 700, 700), (3, 200_000, 5), (40, 70_000, 9),
]


def exact_terms(x, y) -> list:
    """Floats whose exact sum is the exact dot product of x and y."""
    if x.dtype == np.float32:
        return (x.astype(np.float64) * y).tolist()  # 24 + 24 bits fit in 53
    # Dekker's splitting: p + e is the exact product of two float64 values.
    p = x * y
    (xh, xl), (yh, yl) = (_split(x), _split(y))
    e = ((xh * yh - p) + xh * yl + xl * yh) + xl * yl
    return p.tolist() + e.tolist()


def _split(v):
    c = 134217729.0 * v  # 2**27 + 1
    high = c - (c - v)
    return high, v - high


def error(got, a, b) -> float:
    """The largest error in got = a @ b, in units of eps * (|a| @ |b|)."""
    unit = np.abs(a.astype(np.float64)) @ np.abs(b.astype(np.float64)) * float(np.finfo(got.dtype).eps)
    worst = 0.0
    for i in range(got.shape[0]):
        for j in range(got.shape[1]):
            # fsum rounds once, at the end, so this is the exact error rounded.
            off = abs(math.fsum([*exact_terms(a[i], b[:, j]), -float(got[i, j])]))
            if off:
                worst = max(worst, off / float(unit[i, j]))
    return worst


def long_products(rng, dtype):
    """(name, a, b) for products whose inner dimension is long."""
    x = rng.standard_normal((1_000_000, 2)).astype(dtype)
    yield "X.T @ X, X normal, 1,000,000 x 2", x.T, x
    x = rng.random((1, 1_000_000)).astype(dtype)
    yield "a dot product of 1,000,000 values in [0, 1)", x, x.T
    x = np.full((1, 1_000_000), 0.1, dtype)
    yield "1,000,000 copies of 0.1, squared and added", x, x.T
    for _ in range(12):
        m, n = rng.integers(1, 5, 2)
        k = int(10 ** rng.uniform(0, 5))
        a, b = rng.random((m, k)), rng.random((k, n))
        yield "random shapes", a.astype(dtype), b.astype(dtype)


def _digest(x) -> str:
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()[:16]


def digests() -> dict:
    """The bits of every op on this process's thread count, and of NumPy's products."""
    rng = np.random.default_rng(0)
    ours, numpys = {}, {}
    for dtype in DTYPES:
        for m, k, n in SHAPES:
            a, b = rng.standard_normal((m, k)).astype(dtype), rng.standard_normal((k, n)).astype(dtype)
            name = f"{dtype.__name__} {m}x{k}x{n}"
            fa, fb = np.asfortranarray(a), np.asfortranarray(b)
            ours[name], ours[name + FORTRAN] = _digest(pg.matmul(a, b)), _digest(pg.matmul(fa, fb))
            numpys[name], numpys[name + FORTRAN] = _digest(a @ b), _digest(fa @ fb)
        x, y, z = (rng.standard_normal((1500, 1100)).astype(dtype) for _ in range(3))
        for name, r in {
            "transpose": pg.transpose(x), "sum": pg.sum(x), "sum 0": pg.sum(x, axis=0),
            "sum 1": pg.sum(x, axis=1), "mean 0": pg.mean(x, axis=0), "axpby": pg.axpby(x, y, a=2.5, b=-0.3),
            "fma3": pg.fma3(x, y, z), "scaled_relu": pg.scaled_relu(x, scale=1.7),
        }.items():
            ours[f"{dtype.__name__} {name}"] = _digest(r)
    team = pg._core._team_size(math.inf, 0.0, 1.0, 1 << 30)
    return {"team": team, "peregrine": ours, "numpy": numpys}


def forked() -> str:
    """Fork after a threaded product and say what the child's product looked like."""
    import select
    import signal

    a = np.random.default_rng(0).standard_normal((600, 600))
    want = _digest(pg.matmul(a, a)).encode()
    r, w = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.write(w, _digest(pg.matmul(a, a)).encode())
        os._exit(0)
    answered, _, _ = select.select([r], [], [], 30)
    if not answered:
        os.kill(pid, signal.SIGKILL)
    os.waitpid(pid, 0)
    if not answered:
        return "hung"
    return "same bits" if os.read(r, 64) == want else "other bits"


def _child(what: str, threads: int):
    # A thread count is fixed when OpenMP and OpenBLAS load, so each one gets a
    # process of its own.
    env = {k: v for k, v in os.environ.items() if k != "PEREGRINE_NUM_THREADS"}
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env[name] = str(threads)
    out = subprocess.run([sys.executable, "-m", "peregrine.check", what], env=env, check=True,
                         capture_output=True, text=True, timeout=600)
    return json.loads(out.stdout)


def check_bits() -> bool:
    runs = [_child("--digests", t) for t in THREADS]
    teams = [r["team"] for r in runs]
    print(f"The same calls on {teams[0]} to {teams[-1]} threads, in C and in Fortran order")
    held = teams == list(THREADS)
    for who in ("peregrine", "numpy"):
        first = runs[0][who]
        threads = [k for k in first if any(r[who][k] != first[k] for r in runs)]
        pairs = [k for k in first if k + FORTRAN in first]
        order = [k for k in pairs if any(r[who][k] != r[who][k + FORTRAN] for r in runs)]
        print(f"  {who:9s}  {len(threads)} of {len(first)} results change with the thread count, "
              f"{len(order)} of {len(pairs)} with the memory order")
        if who == "peregrine":
            held = held and not threads and not order
    return held


def check_accuracy() -> bool:
    print("Error of long products against exact arithmetic, in eps * (|a| @ |b|)")
    rng = np.random.default_rng(1)
    ok = True
    for dtype in DTYPES:
        worst = {}
        for name, a, b in long_products(rng, dtype):
            ours = error(pg.matmul(a, b), a, b)
            ok = ok and ours <= min(a.shape[1], BOUND)
            old = worst.get(name, (0.0, 0.0))
            worst[name] = (max(old[0], ours), max(old[1], error(a @ b, a, b)))
        for name, (ours, numpys) in worst.items():
            print(f"  {dtype.__name__}  {name:43s} peregrine {ours:6.2f}  numpy {numpys:6.2f}  bound {BOUND}")
    ones = np.ones((1, 1 << 25), np.float32)
    got = pg.matmul(ones, ones.T)[0, 0]
    print(f"  float32  33,554,432 ones times ones: {got:,.0f}")
    return ok and got == 1 << 25


def check_fork() -> bool:
    if not hasattr(os, "fork"):
        print("Fork: this system has no fork")
        return True
    seen = _child("--fork", 4)
    print(f"Fork after a product on 4 threads: the child's product has the {seen}" if seen != "hung"
          else "Fork after a product on 4 threads: the child hung")
    return seen == "same bits"


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv == ["--digests"]:
        print(json.dumps(digests()))
        return 0
    if argv == ["--fork"]:
        print(json.dumps(forked()))
        return 0
    start = time.perf_counter()
    print(f"Peregrine {pg.__version__}, NumPy {np.__version__}, {os.cpu_count()} CPUs")
    held = [check_bits(), check_accuracy(), check_fork()]
    print(f"{'All three hold' if all(held) else 'BROKEN'} ({time.perf_counter() - start:.0f} s)")
    return 0 if all(held) else 1


if __name__ == "__main__":
    pg.set_backend("cpu")  # the promises are about the CPU kernels
    sys.exit(main())
