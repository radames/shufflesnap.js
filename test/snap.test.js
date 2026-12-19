import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, readdirSync } from 'node:fs';
import {
  Geometric,
  Grid,
  Hungarian,
  assign,
  buildSchedule,
  defaultOffsets,
  runSchedule,
  strides,
  totalCost,
  randomCells,
  sfc32,
} from '../index.js';

function assertInjective(cell, nCells) {
  const used = new Uint8Array(nCells);
  for (const c of cell) {
    assert.ok(c >= 0 && c < nCells, 'cell in range');
    assert.equal(used[c], 0, 'cell used once');
    used[c] = 1;
  }
}

function randomPoints(n, seed) {
  const random = sfc32(seed);
  return Array.from({ length: n }, () => [random(), random() ** 2]);
}

test('cost never increases across phases and the result is injective (incl. surplus cells)', () => {
  const cases = [
    { n: 900, grid: Grid.rectangle(30, 30), window: 8 },
    { n: 700, grid: Grid.rectangle(40, 25), window: 5 }, // 300 surplus cells
    { n: 400, grid: Grid.forCount(400, { aspect: 2, partial: 'free' }), window: 6 },
    {
      n: 500,
      grid: Grid.fromRows(
        Array.from({ length: 30 }, (_, y) =>
          Array.from({ length: 30 }, (_, x) => (x - 14.5) ** 2 + (y - 14.5) ** 2 < 220),
        ),
      ),
      window: 12,
    },
  ];
  for (const { n, grid, window } of cases) {
    const P = new Float64Array(n * 2);
    const random = sfc32(n);
    for (let i = 0; i < 2 * n; i++) P[i] = random() * (i % 2 ? grid.height : grid.width);
    const pos = randomCells(grid.nCells, n, 1);
    const stages = buildSchedule(grid.width, grid.height, { window, schedule: 'geometric', ratio: Math.SQRT2 });
    let last = totalCost(P, grid, pos);
    let phases = 0;
    const { finished } = runSchedule(P, grid, pos, stages, {
      window,
      onPhase: () => {
        const cost = totalCost(P, grid, pos);
        assert.ok(cost <= last, `phase ${phases}: ${cost} > ${last}`);
        last = cost;
        phases++;
      },
    });
    assert.ok(finished);
    assert.ok(phases > 4);
    assertInjective(pos, grid.nCells);
  }
});

test('assign: defaults, flat input, explicit init, options', () => {
  const pts = randomPoints(2000, 11);
  const r = assign(pts);
  assert.equal(r.grid.nCells, 2000);
  assertInjective(r.cell, r.grid.nCells);
  assert.ok(r.finished);
  assert.equal(r.xy.length, 4000);
  assert.equal(r.xy[0], r.grid.col[r.cell[0]]);
  assert.equal(r.xy[1], r.grid.row[r.cell[0]]);
  assert.ok(Math.abs(r.meanSqDisplacement - r.cost / 2000) < 1e-12);

  // The same points as a flat array give the same cells; so does an explicit start.
  const flat = assign(pts.flat());
  assert.deepEqual(flat.cell, r.cell);
  const start = randomCells(2000, 2000, 0);
  assert.deepEqual(assign(pts, { init: start }).cell, r.cell);

  // A different seed gives a different but similar result.
  const other = assign(pts, { seed: 5 });
  assert.notDeepEqual(other.cell, r.cell);
  assert.ok(Math.abs(other.cost / r.cost - 1) < 0.1);

  // Better presets are not worse (on this instance).
  const fast = assign(pts, { preset: 'fast' });
  const quality = assign(pts, { preset: 'quality' });
  assert.ok(quality.cost <= fast.cost * 1.01);

  // Surplus cells.
  const big = assign(pts, { grid: Grid.rectangle(50, 50), normalize: 'fit' });
  assertInjective(big.cell, 2500);

  assert.throws(() => assign(pts, { grid: Grid.rectangle(10, 10) }), /do not fit/);
  assert.throws(() => assign(pts, { preset: 'nope' }));
  assert.throws(
    () =>
      assign(
        [
          [0, 0],
          [1, 1],
        ],
        { init: [0, 0] },
      ),
    /share a cell/,
  );
});

test('timeBudget: 0 returns the start unfinished', () => {
  const pts = randomPoints(3000, 2);
  const start = randomCells(3000, 3000, 9);
  const r = assign(pts, { init: start, timeBudget: 0 });
  assert.equal(r.finished, false);
  assert.deepEqual(r.cell, start);
  const quick = assign(pts, { timeBudget: 0.002 });
  assertInjective(quick.cell, quick.grid.nCells);
});

// Exact parity with Python shufflesnap.run_schedule(..., threads=1) from the same start, with
// both window solvers (fixtures written by test/fixtures/generate.py). The ties_* fixtures
// have many exactly tied windows, where upstream's two solvers keep different optima, so
// they check that each port breaks ties as its upstream solver does.
const dir = new URL('./fixtures/', import.meta.url);
const PARITY_SOLVERS = [
  { name: 'hungarian', solver: Hungarian, expected: 'expected', cost: 'cost' },
  { name: 'geometric', solver: Geometric, expected: 'expected_geometric', cost: 'cost_geometric' },
];
for (const file of readdirSync(dir).filter((f) => f.startsWith('parity_'))) {
  const fx = JSON.parse(readFileSync(new URL(file, dir)));
  const grid = Grid.fromMask(fx.mask, fx.width, fx.height, { pitch: fx.pitch });
  const stages = buildSchedule(grid.width, grid.height, {
    window: fx.window,
    schedule: 'geometric',
    ratio: Math.SQRT2,
  });

  test(`schedule of the parity fixture: ${file}`, () => {
    assert.deepEqual(
      stages.map((s) => [s.sx, s.sy, s.rounds === Infinity ? -1 : s.rounds, +s.untilStable]),
      fx.stages,
    );
  });

  for (const { name, solver, expected, cost } of PARITY_SOLVERS) {
    test(`exact parity with upstream, solver ${name}: ${file}`, () => {
      const P = Float64Array.from(fx.points);
      const pos = Int32Array.from(fx.start);
      const { finished } = runSchedule(P, grid, pos, stages, { window: fx.window, solver });
      assert.ok(finished);
      const mismatches = pos.reduce((n, c, i) => n + (c !== fx[expected][i]), 0);
      assert.equal(mismatches, 0, `${mismatches} of ${pos.length} points differ`);
      assert.ok(Math.abs(totalCost(P, grid, pos) - fx[cost]) <= 1e-9 * fx[cost]);

      // assign() with normalize "none" and the same explicit start gives the same cells.
      const r = assign(fx.points, { grid, window: fx.window, normalize: 'none', init: fx.start, solver });
      assert.deepEqual(Array.from(r.cell), fx[expected]);
    });
  }

  test(`the default solver is geometric: ${file}`, () => {
    const r = assign(fx.points, { grid, window: fx.window, normalize: 'none', init: fx.start });
    assert.deepEqual(Array.from(r.cell), fx.expected_geometric);
  });
}

test('bad window or init throws instead of hanging or wrapping to cell 0', () => {
  const points = [
    [0, 0],
    [1, 1],
  ];
  for (const window of [-1, 0, 2.5, 33, NaN, Infinity]) {
    assert.throws(() => assign(points, { window }), /window must be/, `window ${window}`);
    assert.throws(() => buildSchedule(4, 4, { window }), /window must be/, `buildSchedule ${window}`);
    assert.throws(() => defaultOffsets(window), /window must be/, `defaultOffsets ${window}`);
  }
  assert.throws(() => strides(10, 8, 1), /ratio must be > 1/);
  for (const bad of [NaN, 2 ** 32, -1, 0.5, 2]) {
    assert.throws(() => assign(points, { init: [bad, 1] }), /cell index out of range/, `init ${bad}`);
  }
  assert.throws(() => assign(points, { init: [1, 1] }), /share a cell/);
});
