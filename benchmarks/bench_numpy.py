"""The same measurements in NumPy. Prints: name <tab> milliseconds"""
import time

import numpy as np

WARMUP_SECONDS = 1
MEASURE_SECONDS = 3
MIN_RUNS = 7


def measure(name, action):
    end = time.perf_counter() + WARMUP_SECONDS
    while time.perf_counter() < end:
        action()
    times = []
    end = time.perf_counter() + MEASURE_SECONDS
    while time.perf_counter() < end or len(times) < MIN_RUNS:
        start = time.perf_counter()
        action()
        times.append((time.perf_counter() - start) * 1000)
    times.sort()
    print(f"{name}\t{times[len(times) // 2]:.4f}", flush=True)


rng = np.random.default_rng(1)
for n in [128, 512, 1024]:
    a, b = rng.random((n, n)), rng.random((n, n))
    measure(f"matmul float64 {n}", lambda: a @ b)
    a32, b32 = a.astype("float32"), b.astype("float32")
    measure(f"matmul float32 {n}", lambda: a32 @ b32)

a, b = rng.random((1000, 1000)), rng.random((1000, 1000))
row, column = rng.random(1000), rng.random((1000, 1))
measure("add (1000,1000) + (1000,1000)", lambda: a + b)
measure("add (1000,1000) + (1000,)", lambda: a + row)
measure("add (1000,1000) + (1000,1)", lambda: a + column)
measure("sum of (1000,1000)", lambda: a.sum())
measure("sum of (1000,1000) axis 0", lambda: a.sum(axis=0))
measure("sum of (1000,1000) axis 1", lambda: a.sum(axis=1))
