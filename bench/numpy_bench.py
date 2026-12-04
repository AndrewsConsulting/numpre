"""Same workloads as numpre/examples/bench.rs, in NumPy. python3 bench/numpy_bench.py"""
import json
import time

import numpy as np


def best(reps, f):
    f()
    b = float("inf")
    for _ in range(reps):
        t = time.perf_counter()
        f()
        b = min(b, time.perf_counter() - t)
    return b * 1e3


def r(name, ms):
    print(json.dumps({"lib": "numpy", "op": name, "ms": round(ms, 3)}))


n = 10_000_000
a = np.linspace(0, 1, n)
b = np.linspace(1, 2, n)
c = np.linspace(2, 3, n)
r("a*b+c (operators, 1 temporary)", best(10, lambda: a * b + c))
r("sum(1e7)", best(10, lambda: a.sum()))
m = np.linspace(0, 1, 4000 * 4000).reshape(4000, 4000)
r("transpose+add 4000x4000 (m + m.T)", best(5, lambda: m + m.T))
r("sum axis0 4000x4000", best(5, lambda: m.sum(axis=0)))
r("sum axis1 4000x4000", best(5, lambda: m.sum(axis=1)))
for s in (256, 512, 1024):
    x = np.linspace(-1, 1, s * s).reshape(s, s)
    ms = best(3, lambda: x @ x)
    r(f"matmul {s}", ms)
    r(f"matmul {s} GFLOP/s", 2 * s**3 / ms / 1e6)
print(json.dumps({"lib": "numpy", "config": np.show_config(mode="dicts")["Build Dependencies"]["blas"]["name"]}))
