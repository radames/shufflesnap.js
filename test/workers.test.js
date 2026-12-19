// shufflesnap/workers must give exactly the single-threaded core's result from the same
// start, cell for cell, on any number of threads. Imported by package name, through the
// "exports" of package.json, as users import it.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { Geometric, Grid, Hungarian, assign, buildSchedule, randomCells, runSchedule, sfc32 } from 'shufflesnap';
import * as workers from 'shufflesnap/workers';

// Grids large enough that a phase wakes more than 2 threads (see teamSize in shared.js).
const disc = Grid.fromRows(
  Array.from({ length: 80 }, (_, y) =>
    Array.from({ length: 80 }, (_, x) => (x - 39.5) ** 2 + (y - 39.5) ** 2 < 39 ** 2),
  ),
);
const CASES = [
  { name: 'square', grid: Grid.rectangle(64, 64), n: 4096, window: 8 },
  { name: 'masked', grid: disc, n: disc.nCells - 200, window: 8 },
  { name: 'surplus', grid: Grid.rectangle(100, 80), n: 6000, window: 5 },
];

// Points denser at the top (windows of uneven work), a random start, the balanced schedule.
function problem({ grid, n, window }) {
  const random = sfc32(n);
  const P = new Float64Array(2 * n);
  for (let i = 0; i < n; i++) {
    P[2 * i] = random() * grid.width;
    P[2 * i + 1] = random() ** 1.5 * grid.height;
  }
  const start = randomCells(grid.nCells, n, 3);
  const stages = buildSchedule(grid.width, grid.height, { window, schedule: 'geometric', ratio: Math.SQRT2 });
  return { P, start, stages };
}

function assertInjective(cell, nCells) {
  const used = new Uint8Array(nCells);
  for (const c of cell) {
    assert.ok(c >= 0 && c < nCells && !used[c], `cell ${c} valid and used once`);
    used[c] = 1;
  }
}

for (const c of CASES) {
  test(`workers match single-thread runSchedule cell for cell: ${c.name}`, async () => {
    const { P, start, stages } = problem(c);
    for (const [Solver, threads] of [
      [Geometric, 1],
      [Geometric, 2],
      [Geometric, 4],
      [Hungarian, 3],
    ]) {
      const want = Int32Array.from(start);
      const wantMoved = [];
      runSchedule(P, c.grid, want, stages, {
        window: c.window,
        solver: Solver,
        onPhase: (s) => wantMoved.push(s.moved),
      });

      const pos = Int32Array.from(start);
      const moved = [];
      let largestTeam = 0;
      const { finished } = await workers.runSchedule(P, c.grid, pos, stages, {
        window: c.window,
        threads,
        solver: Solver,
        onPhase: (s) => {
          moved.push(s.moved);
          largestTeam = Math.max(largestTeam, s.team);
        },
      });
      const what = `${Solver.name}, ${threads} threads`;
      assert.ok(finished, what);
      assert.deepEqual(pos, want, what);
      assert.deepEqual(moved, wantMoved, `${what}: same moves in every phase`);
      assert.equal(largestTeam, threads, `${what}: some phase used them all`);
    }
  });
}

test('workers assign() equals the core assign(), default threads and options', async () => {
  const random = sfc32(21);
  const points = Array.from({ length: 5000 }, () => [random(), random() ** 2]);
  for (const options of [{}, { preset: 'fast', seed: 3 }, { grid: Grid.rectangle(80, 70), normalize: 'fit' }]) {
    const want = assign(points, options);
    const got = await workers.assign(points, options);
    assert.deepEqual(got.cell, want.cell);
    assert.deepEqual(got.xy, want.xy);
    assert.equal(got.cost, want.cost);
    assert.equal(got.finished, true);
  }
});

test('workers timeBudget: 0 returns the start unfinished, a short budget a valid assignment', async () => {
  const random = sfc32(4);
  const points = Array.from({ length: 30000 }, () => [random(), random()]);
  const start = randomCells(30000, 30000, 9);
  const none = await workers.assign(points, { init: start, timeBudget: 0, threads: 3 });
  assert.equal(none.finished, false);
  assert.deepEqual(none.cell, start);

  // Too short for the whole schedule (about 0.37 s on 4 threads on an M1 Pro). On a slow
  // machine the budget can run out before the first phase, so the cost may equal the start's.
  const startCost = assign(points, { init: start, timeBudget: 0 }).cost;
  const t0 = performance.now();
  const some = await workers.assign(points, { init: start, timeBudget: 0.1, threads: 4 });
  const seconds = (performance.now() - t0) / 1000;
  assertInjective(some.cell, some.grid.nCells);
  assert.equal(some.finished, false);
  assert.ok(some.cost <= startCost, 'no worse than the start');
  assert.ok(seconds < 0.1 + 1, `stopped soon after the budget (${seconds.toFixed(3)} s)`);

  // A budget that is long enough changes nothing. This fails if the budget is not passed on
  // as given (for example cut to 0), on any machine speed.
  const small = points.slice(0, 2000);
  const untimed = await workers.assign(small, { threads: 3 });
  const timed = await workers.assign(small, { threads: 3, timeBudget: 600 });
  assert.equal(timed.finished, true);
  assert.deepEqual(timed.cell, untimed.cell);
});

test('workers: bad options and failures reject cleanly', async () => {
  const points = [
    [0, 0],
    [1, 1],
    [2, 0],
  ];
  class Custom extends Hungarian {}
  await assert.rejects(workers.assign(points, { solver: Custom }), /Geometric and Hungarian/);
  await assert.rejects(workers.assign(points, { threads: 0 }), /threads/);
  await assert.rejects(workers.assign(points, { init: [0, 0, 1] }), /share a cell/);

  // An error in onPhase stops the run and rejects; the workers are terminated (else this
  // test file would not exit) and the next call works.
  const { P, start, stages } = problem(CASES[0]);
  const fail = () => {
    throw new Error('stop here');
  };
  await assert.rejects(
    workers.runSchedule(P, CASES[0].grid, Int32Array.from(start), stages, { window: 8, threads: 2, onPhase: fail }),
    /stop here/,
  );
  const r = await workers.assign(points, { threads: 2 });
  assertInjective(r.cell, r.grid.nCells);
});
