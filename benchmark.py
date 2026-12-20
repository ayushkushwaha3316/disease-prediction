"""Time the sorted split search against the naive one.

    python benchmark.py

Both functions return the same split (checked here and in the tests); only
the running time differs. Writes results/benchmark.json.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

import numpy as np

from diseasepred.tree import best_split_naive, best_split_sorted


def timed(fn, *a, repeat=3):
    best = float("inf")
    for _ in range(repeat):
        t0 = time.perf_counter(); out = fn(*a); best = min(best, time.perf_counter() - t0)
    return out, best


def main():
    rng = np.random.default_rng(0)
    rows = []
    for n in [250, 500, 1000, 2000, 4000]:
        x = rng.normal(size=n)
        y = (x + rng.normal(scale=0.8, size=n) > 0).astype(int)
        (s1, t1), sec_sorted = timed(best_split_sorted, x, y, 2)
        (s2, t2), sec_naive = timed(best_split_naive, x, y, 2)
        assert abs(s1 - s2) < 1e-12 and abs(t1 - t2) < 1e-12
        rows.append({"n": n, "sorted_ms": round(sec_sorted * 1e3, 3),
                     "naive_ms": round(sec_naive * 1e3, 3),
                     "speedup": round(sec_naive / sec_sorted, 1)})
        print(f"n={n:>5}  sorted {sec_sorted*1e3:8.2f} ms   naive {sec_naive*1e3:9.2f} ms   "
              f"x{sec_naive/sec_sorted:.0f}")
    Path("results").mkdir(exist_ok=True)
    Path("results/benchmark.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
