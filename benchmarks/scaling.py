"""How a float64 matmul scales with threads, at n = 1024.

The OpenMP runtime reads OMP_NUM_THREADS once, when it loads, so a single
process cannot measure at several thread counts. Each count gets a child process
with the variable set before it imports peregrine and a full copy of the
environment, which the Windows DLL search for the OpenMP runtime needs. The child
checks its own result and prints its timings as JSON on stdout; a child whose
result is wrong fails the run.

Usage:
    python benchmarks/scaling.py --save benchmarks/results/tuning/scaling_refbox.json
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import subprocess
import sys
import time

from bench_matmul import _machine_manifest

# Child program: pin already happened via the inherited env (set before launch),
# import, build seeded inputs outside timing, verify, bench, print one JSON line.
# n and the protocol floors arrive as argv so the parent owns them.
_CHILD = """\
import json
import sys
import time
import statistics

import numpy as np

import peregrine as pg

_TESTS = sys.argv[4]
if _TESTS not in sys.path:
    sys.path.insert(0, _TESTS)
from conftest import assert_matmul_close

n = int(sys.argv[1])
reps = int(sys.argv[2])
warmup = int(sys.argv[3])

rng = np.random.default_rng(0)
a = rng.standard_normal((n, n))
b = rng.standard_normal((n, n))
ref = a @ b
got = np.empty((n, n))
pg.matmul(a, b, out=got)
assert_matmul_close(got, ref, a, b)

for _ in range(warmup):
    pg.matmul(a, b, out=got)
times = []
for _ in range(reps):
    t0 = time.perf_counter_ns()
    pg.matmul(a, b, out=got)
    times.append((time.perf_counter_ns() - t0) / 1e9)
median = statistics.median(times)
cv = statistics.stdev(times) / median if reps >= 2 and median > 0 else float("nan")
gflop = 2 * n ** 3 / 1e9
# Other programs only ever slow a call: they take a core from one worker and the
# rest of the team waits for it, which gets likelier with more threads. So the
# fastest rep is reported next to the median.
print(json.dumps({
    "n": n,
    "median_s": median,
    "min_s": min(times),
    "cv": cv,
    "gflops": gflop / median,
    "min_gflops": gflop / min(times),
    "reps": reps,
    "verified": True,
}))
"""


def _tests_dir() -> str:
    return os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tests"
    )


def _measure(threads: int, n: int, reps: int, warmup: int) -> dict:
    # Full env copy with the thread count and pinning merged in BEFORE launch:
    # the child's OpenMP runtime reads them at import. A stripped env breaks the
    # Windows DLL search for the OpenMP runtime.
    env = dict(
        os.environ,
        OMP_NUM_THREADS=str(threads),
        OMP_PROC_BIND="close",
        OMP_PLACES="cores",
    )
    # PEREGRINE_NUM_THREADS outranks OMP_NUM_THREADS, so an inherited value
    # would run every point at one count.
    env.pop("PEREGRINE_NUM_THREADS", None)
    p = subprocess.run(
        [sys.executable, "-c", _CHILD, str(n), str(reps), str(warmup), _tests_dir()],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    # stderr in the message so a child import or verification failure reads as
    # itself rather than as an opaque JSON parse error.
    assert p.returncode == 0, p.stderr
    return json.loads(p.stdout.strip().splitlines()[-1])


def run(threads: list[int], n: int, reps: int, warmup: int, cooldown: float) -> dict:
    manifest = _machine_manifest()
    manifest["omp"] = {
        "OMP_PROC_BIND": "close",
        "OMP_PLACES": "cores",
        "OMP_WAIT_POLICY": os.environ.get("OMP_WAIT_POLICY", "unset"),
    }
    results = {
        "manifest": manifest,
        "dtype": "float64",
        "n": n,
        "thread_counts": threads,
        "cooldown_s": cooldown,
        "series": [],
    }
    med_by_threads: dict[int, float] = {}
    min_by_threads: dict[int, float] = {}
    for i, t in enumerate(threads):
        # A chip still hot from the last series starts the next one slow.
        if i > 0 and cooldown > 0:
            time.sleep(cooldown)
        m = _measure(t, n, reps, warmup)
        m["threads"] = t
        results["series"].append(m)
        med_by_threads[t] = m["gflops"]
        min_by_threads[t] = m["min_gflops"]
        print(
            f"threads={t:2d}  n={n}  median {m['gflops']:6.1f} GF/s"
            f"  fastest {m['min_gflops']:6.1f} GF/s  cv {m['cv']*100:4.1f}%"
        )

    if 1 in med_by_threads:
        results["scaling_vs_1_median"] = {
            str(t): med_by_threads[t] / med_by_threads[1] for t in threads
        }
        results["scaling_vs_1_floor"] = {
            str(t): min_by_threads[t] / min_by_threads[1] for t in threads
        }
        if 6 in med_by_threads:
            ratio_med = med_by_threads[6] / med_by_threads[1]
            ratio_floor = min_by_threads[6] / min_by_threads[1]
            results["ratio_6_vs_1_median"] = ratio_med
            results["ratio_6_vs_1_floor"] = ratio_floor
            print(
                f"\n6 threads against 1 at n={n}:"
                f" {ratio_floor:.2f}x by the fastest run, {ratio_med:.2f}x by the median"
            )
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    # 12 is two threads per core on a six-core CPU.
    p.add_argument("--threads", type=int, nargs="+", default=[1, 2, 4, 6, 12])
    p.add_argument("--n", type=int, default=1024)
    # 50 reps, so that some of them fall in a quiet moment.
    p.add_argument("--reps", type=int, default=50)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--cooldown", type=float, default=5.0)
    p.add_argument("--save", type=str, default=None)
    args = p.parse_args()

    if args.reps < 30 or args.warmup < 5:
        print(
            f"warning: reps={args.reps} warmup={args.warmup} is too few for a stable "
            "median (30 reps after 5 warmups); don't quote numbers from this run"
        )

    out = run(args.threads, args.n, args.reps, args.warmup, args.cooldown)
    out["measured_at"] = datetime.datetime.now().isoformat()
    if args.save:
        with open(args.save, "w") as f:
            json.dump(out, f, indent=2)
        print(f"saved {args.save}")
