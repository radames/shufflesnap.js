"""Native baseline: upstream shufflesnap (C++) on the same input files as bench/run.js.

    node bench/data.js        # once, writes bench/data/*.f64
    uv run --no-project --with shufflesnap==0.7.0 --with scipy python bench/python_baseline.py [--n 10000] ...

Times ss.assign(points, preset=..., solver=..., threads=..., device="cpu"), the whole call
like the JS runner: median of --runs after one warmup. Rows are merged into
bench/python_baseline.json (same key = replaced), which bench/run.js folds into results.json.
"""
import argparse
import json
import os
import statistics
import time
from pathlib import Path

import numpy as np
import shufflesnap as ss

HERE = Path(__file__).parent
OUT = HERE / "python_baseline.json"
DATASETS = ["uniform", "gaussianMixture", "spiral", "checkerboard"]


def csv(kind):
    return lambda s: [kind(x) for x in s.split(",")]


parser = argparse.ArgumentParser()
parser.add_argument("--dataset", type=csv(str), default=DATASETS)
parser.add_argument("--n", type=csv(int), default=[10_000, 100_000])
parser.add_argument("--preset", type=csv(str), default=["fast", "balanced", "quality"])
parser.add_argument("--solver", type=csv(str), default=["hungarian", "geometric"])
parser.add_argument("--threads", type=csv(int), default=[1, 0], help="0 = all cores")
parser.add_argument("--runs", type=int, default=5)
args = parser.parse_args()

rows = json.loads(OUT.read_text())["rows"] if OUT.exists() else []
key = lambda r: (r["solver"], r["threads"], r["dataset"], r["n"], r["preset"])
for dataset in args.dataset:
    for n in args.n:
        P = np.fromfile(HERE / "data" / f"{dataset}-{n}.f64", dtype="<f8").reshape(-1, 2)
        for preset in args.preset:
            for solver in args.solver:
                for threads in args.threads:
                    run = lambda: ss.assign(P, preset=preset, solver=solver, threads=threads, device="cpu")
                    run()  # warmup (thread pool, caches)
                    times = []
                    for _ in range(args.runs):
                        t0 = time.perf_counter()
                        res = run()
                        times.append(time.perf_counter() - t0)
                    row = dict(runtime="native", version=f"shufflesnap {ss.__version__}", solver=solver,
                               threads=threads or os.cpu_count(), dataset=dataset, n=n, preset=preset,
                               seconds=statistics.median(times), times=times, costPerN=res.mean_sq_displacement)
                    rows = [r for r in rows if key(r) != key(row)] + [row]
                    print(f"{dataset:16} {n:>7} {preset:9} {solver:10} threads={row['threads']:<3}"
                          f"{row['seconds']:8.3f} s  cost/N {row['costPerN']:.4f}", flush=True)
                    OUT.write_text(json.dumps({"rows": rows}, indent=1) + "\n")
