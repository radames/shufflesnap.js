"""Generate the parity fixtures for the JS tests from upstream ShuffleSnap.

Run once from the repo root (the JSON files are checked in):

    uv run --no-project --with shufflesnap==0.7.0 --with scipy python test/fixtures/generate.py

Writes test/fixtures/schedules.json (build_schedule tables) and one parity_*.json per
case: points already in grid units, a start assignment, and the cells upstream returns
from that start on one thread, with each window solver: the plain Hungarian method
(`expected`, `cost`) and upstream's default geometric solver (`expected_geometric`,
`cost_geometric`).
"""
import json
import math
from pathlib import Path

import numpy as np
import shufflesnap as ss

OUT = Path(__file__).parent
SQRT2 = 2 ** 0.5


def stage_rows(table):
    return [[int(v) for v in row] for row in table]


def schedules():
    sizes = [(1, 1), (2, 3), (7, 7), (8, 9), (40, 40), (70, 25), (25, 70), (317, 317), (1000, 10),
             (1024, 768), (3163, 3163), (10000, 3)]
    configs = [dict(window=5, schedule="geometric", ratio=SQRT2),
               dict(window=8, schedule="geometric", ratio=SQRT2),
               dict(window=12, schedule="geometric", ratio=SQRT2),
               dict(window=6, schedule="halving"),
               dict(window=8, schedule="geometric", ratio=1.6),  # 4 / 1.6 = 2.5 rounds to 2
               dict(window=4, schedule="geometric", ratio=1.25, start_stride=20),
               dict(window=8, schedule="halving", rounds_per_stride=2, final_rounds=3),
               dict(window=8, schedule="flat")]
    out = []
    for w, h in sizes:
        for cfg in configs:
            out.append(dict(width=w, height=h, options=cfg,
                            stages=stage_rows(ss.build_schedule(w, h, **cfg))))
    return out


def parity_case(name, mask, n, window, points, seed, pitch=(1.0, 1.0)):
    grid = ss.Grid.from_mask(mask, pitch=pitch)
    rng = np.random.default_rng(seed)
    start = rng.permutation(grid.n_cells)[:n].astype(np.int32)
    stages = ss.build_schedule(grid.width, grid.height, window, "geometric", ratio=SQRT2)
    C = grid.centers
    result = {}
    for solver in ("hungarian", "geometric"):
        pos = start.copy()
        _, finished = ss.run_schedule(points, grid, pos, stages, window=window, solver=solver, threads=1)
        assert finished
        result[solver] = (pos.tolist(), float(((points - C[pos]) ** 2).sum()))
    return dict(name=name, width=grid.width, height=grid.height, pitch=list(pitch),
                mask=mask.astype(np.uint8).ravel().tolist(), window=window,
                stages=stage_rows(stages), points=points.ravel().tolist(), start=start.tolist(),
                expected=result["hungarian"][0], cost=result["hungarian"][1],
                expected_geometric=result["geometric"][0], cost_geometric=result["geometric"][1])


def main():
    (OUT / "schedules.json").write_text(json.dumps(schedules()))
    rng = np.random.default_rng(1234)
    cases = []

    # Square, full, uniform points, balanced window.
    H = W = 40
    pts = rng.uniform(-0.5, W - 0.5, size=(W * H, 2))
    cases.append(parity_case("square40_w8", np.ones((H, W), bool), W * H, 8, pts, 1))

    # Rectangle with non-square pitch, clustered points, fast window.
    W, H = 70, 25
    centers = rng.uniform([0, 0], [W - 1, (H - 1) * 0.75], size=(6, 2))
    pts = centers[rng.integers(0, 6, W * H)] + rng.normal(scale=4.0, size=(W * H, 2))
    cases.append(parity_case("rect70x25_w5_pitch", np.ones((H, W), bool), W * H, 5, pts, 2, pitch=(1.0, 0.75)))

    # Masked disk-with-holes, 80% occupied (surplus cells), quality window.
    W, H = 60, 45
    yy, xx = np.mgrid[0:H, 0:W]
    mask = ((xx - 29.5) / 30) ** 2 + ((yy - 22) / 23) ** 2 < 1
    mask &= rng.random((H, W)) > 0.1
    n = int(mask.sum() * 0.8)
    pts = rng.normal([30, 22], [10, 7], size=(n, 2))
    cases.append(parity_case("masked_surplus_w12", mask, n, 12, pts, 3))

    # Small near-square grid with a free last row: 500 points in 23 x 22 = 506 cells.
    W, H = 23, 22
    pts = rng.uniform(0, [W - 1, H - 1], size=(500, 2))
    cases.append(parity_case("free500_w8", np.ones((H, W), bool), 500, 8, pts, 4))

    # Larger rectangle, window 8, about 3000 points with 10% surplus.
    W, H = 64, 52
    n = 3000
    pts = np.column_stack([rng.uniform(0, W - 1, n), rng.beta(2, 5, n) * (H - 1)])
    cases.append(parity_case("rect64x52_surplus_w8", np.ones((H, W), bool), n, 8, pts, 5))

    # Exact ties: points on whole and half cell coordinates, so many windows have several
    # optimal assignments and the two solvers' tie-breaking decides which one is kept
    # (upstream's hungarian and geometric results differ on these, unlike on the cases above).
    W, H = 36, 30
    pts = (rng.integers(0, W // 3, size=(W * H, 2)) * 3).astype(float)
    cases.append(parity_case("ties_lattice_w8", np.ones((H, W), bool), W * H, 8, pts, 6))

    n = 800
    pts = rng.integers(0, 2 * W, size=(n, 2)) / 2.0
    pts[:, 1] = np.minimum(pts[:, 1], H - 1)
    cases.append(parity_case("ties_halves_surplus_w8", np.ones((H, W), bool), n, 8, pts, 7))

    locs = np.array([[5, 5], [30, 5], [18, 15], [5, 25], [30, 25]], float)
    pts = locs[rng.integers(0, 5, 900)]
    cases.append(parity_case("ties_clusters_w12", np.ones((H, W), bool), 900, 12, pts, 8))

    for c in cases:
        (OUT / f"parity_{c['name']}.json").write_text(json.dumps(c))
        n = len(c["start"])
        same = sum(a == b for a, b in zip(c["expected"], c["expected_geometric"]))
        print(c["name"], c["width"], c["height"], n, "cost/N hungarian", c["cost"] / n,
              "geometric", c["cost_geometric"] / n, f"same cells {same}/{n}")


if __name__ == "__main__":
    main()
