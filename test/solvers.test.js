// The faster window solvers (Geometric, the default, and HungarianGreedy in bench/solvers/)
// must be exact: same optimal cost as Hungarian.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { Geometric, Grid, Hungarian, assign, sfc32 } from '../index.js';
import { HungarianGreedy } from '../bench/solvers/hungarian_greedy.js';

const SOLVERS = { HungarianGreedy, Geometric };

function bruteForce(cost, k, m) {
  let best = Infinity;
  const used = new Array(m).fill(false);
  const go = (r, sum) => {
    if (r === k) {
      best = Math.min(best, sum);
      return;
    }
    for (let c = 0; c < m; c++) {
      if (used[c]) continue;
      used[c] = true;
      go(r + 1, sum + cost[r * m + c]);
      used[c] = false;
    }
  };
  go(0, 0);
  return best;
}

// A window as runPhase builds it: m cells of a w x w lattice (some missing, like a
// clipped or masked window), k <= m occupants, cost = squared distance. The occupants
// are spread over the window, clustered far away, or on cell centers (many ties).
function windowProblem(random, w, kind) {
  const cellXY = [];
  for (let y = 0; y < w; y++) for (let x = 0; x < w; x++) if (random() < 0.85) cellXY.push(3 * x, 2 * y);
  if (cellXY.length < 4) cellXY.push(0, 0, 3, 0);
  const m = cellXY.length / 2;
  const k = random() < 0.5 ? m : 1 + Math.floor(random() * m);
  const pointXY = [];
  const cx = 40 * random() - 20,
    cy = 40 * random() - 20;
  for (let i = 0; i < k; i++) {
    if (kind === 'spread') pointXY.push(3 * w * random() - 2, 2 * w * random() - 2);
    else if (kind === 'cluster') pointXY.push(cx + random(), cy + random());
    else pointXY.push(...cellXY.slice(2 * (i % m), 2 * (i % m) + 2)); // on centers
  }
  const cost = new Float64Array(k * m);
  for (let i = 0; i < k; i++) {
    for (let j = 0; j < m; j++) {
      cost[i * m + j] = (pointXY[2 * i] - cellXY[2 * j]) ** 2 + (pointXY[2 * i + 1] - cellXY[2 * j + 1]) ** 2;
    }
  }
  return { cost, k, m, pointXY: Float64Array.from(pointXY), cellXY: Float64Array.from(cellXY) };
}

function checkSolution(cost, k, m, rowToCol, total) {
  const cols = Array.from(rowToCol.subarray(0, k));
  assert.equal(new Set(cols).size, k, 'columns are distinct');
  assert.ok(
    cols.every((c) => c >= 0 && c < m),
    'columns in range',
  );
  assert.equal(
    total,
    cols.reduce((s, c, r) => s + cost[r * m + c], 0),
    'returned total matches',
  );
}

for (const [name, Solver] of Object.entries(SOLVERS)) {
  test(`${name} matches brute force on small random k <= m matrices`, () => {
    const random = sfc32(11);
    const solver = new Solver(7);
    const rowToCol = new Int32Array(7);
    for (let trial = 0; trial < 400; trial++) {
      const m = 1 + Math.floor(random() * 7);
      const k = 1 + Math.floor(random() * m);
      const cost = new Float64Array(k * m);
      const integer = trial % 3 === 0; // small integers: many ties
      for (let i = 0; i < cost.length; i++) cost[i] = integer ? Math.floor(random() * 4) : random() * 10 - 2;
      const total = solver.solve(cost, k, m, rowToCol);
      checkSolution(cost, k, m, rowToCol, total);
      assert.ok(Math.abs(total - bruteForce(cost, k, m)) < 1e-9, `k=${k} m=${m}`);
    }
  });

  test(`${name} matches Hungarian's optimum on window-like problems`, () => {
    const random = sfc32(5);
    const reference = new Hungarian(144);
    const solver = new Solver(144);
    const ref = new Int32Array(144),
      got = new Int32Array(144);
    let rectangular = 0;
    for (let trial = 0; trial < 600; trial++) {
      const w = [2, 3, 5, 8, 12][trial % 5];
      const kind = ['spread', 'cluster', 'centers'][Math.floor(trial / 5) % 3];
      const { cost, k, m, pointXY, cellXY } = windowProblem(random, w, kind);
      if (k < m) rectangular++;
      const best = reference.solve(cost, k, m, ref);
      // With the window's coordinates (as runPhase passes them) and without.
      for (const coords of [[pointXY, cellXY], []]) {
        got.fill(-1);
        const total = solver.solve(cost, k, m, got, ...coords);
        checkSolution(cost, k, m, got, total);
        assert.ok(Math.abs(total - best) <= 1e-9 * Math.max(1, best), `${kind} w=${w} k=${k} m=${m}`);
      }
    }
    assert.ok(rectangular > 100, 'both k = m and k < m are covered');
  });
}

// Every solver finds an optimal window, so end to end the schedule takes the same steps;
// only ties between equally good windows could make the paths differ.
test('assign gives the same cost with every solver', () => {
  const random = sfc32(3);
  const cases = [
    { points: Array.from({ length: 3000 }, () => [random(), random()]), opts: {} },
    { points: Array.from({ length: 2000 }, () => [random() ** 3, random()]), opts: { preset: 'quality' } },
    {
      // clustered, with surplus cells
      points: Array.from({ length: 1500 }, (_, i) => [(i % 5) + 0.05 * random(), (i % 3) + 0.05 * random()]),
      opts: { grid: Grid.rectangle(50, 40), preset: 'fast' },
    },
  ];
  for (const { points, opts } of cases) {
    const reference = assign(points, { ...opts, solver: Hungarian });
    for (const Solver of [Geometric, HungarianGreedy]) {
      const result = assign(points, { ...opts, solver: Solver });
      assert.ok(
        Math.abs(result.cost - reference.cost) <= 1e-9 * reference.cost,
        `${Solver.name}: ${result.cost} vs ${reference.cost}`,
      );
    }
  }
});
