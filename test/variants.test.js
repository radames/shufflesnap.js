// The workers and WASM variants (bench/workers/, bench/wasm/) must give exactly the
// single-threaded JS result from the same start, cell for cell.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { Grid, buildSchedule, randomCells, runSchedule, sfc32 } from '../index.js';
import { Geometric } from '../bench/solvers/geometric.js';
import { SOLVERS as WORKER_SOLVERS, runScheduleWorkers } from '../bench/workers/parallel.js';
import { loadWasm, runScheduleWasm } from '../bench/wasm/snap_wasm.js';

// Grids large enough that a phase wakes more than 2 threads (see teamSize in parallel.js).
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
const JS_SOLVERS = { hungarian: undefined, geometric: Geometric }; // undefined: the default

// Points denser at the top (windows of uneven work), a random start, the balanced schedule,
// and what single-threaded runSchedule makes of it with each solver.
function problem({ grid, n, window }) {
  const random = sfc32(n);
  const P = new Float64Array(2 * n);
  for (let i = 0; i < n; i++) {
    P[2 * i] = random() * grid.width;
    P[2 * i + 1] = random() ** 1.5 * grid.height;
  }
  const start = randomCells(grid.nCells, n, 3);
  const stages = buildSchedule(grid.width, grid.height, { window, schedule: 'geometric', ratio: Math.SQRT2 });
  const expected = {};
  for (const [name, solver] of Object.entries(JS_SOLVERS)) {
    const pos = Int32Array.from(start);
    const moved = [];
    runSchedule(P, grid, pos, stages, { window, solver, onPhase: (s) => moved.push(s.moved) });
    expected[name] = { pos, moved };
  }
  return { P, start, stages, expected };
}

const wasm = { base: await loadWasm(), simd: await loadWasm({ simd: true }) };

for (const c of CASES) {
  const { P, start, stages, expected } = problem(c);

  test(`workers match single-thread runSchedule cell for cell: ${c.name}`, async () => {
    for (const [solver, threads] of [
      ['hungarian', 1],
      ['hungarian', 2],
      ['hungarian', 4],
      ['geometric', 3],
    ]) {
      const pos = Int32Array.from(start);
      const moved = [];
      let largestTeam = 0;
      await runScheduleWorkers(P, c.grid, pos, stages, {
        window: c.window,
        threads,
        solver: WORKER_SOLVERS[solver],
        onPhase: (s) => {
          moved.push(s.moved);
          largestTeam = Math.max(largestTeam, s.team);
        },
      });
      const what = `${solver}, ${threads} threads`;
      assert.deepEqual(pos, expected[solver].pos, what);
      assert.deepEqual(moved, expected[solver].moved, `${what}: same moves in every phase`);
      assert.equal(largestTeam, threads, `${what}: some phase used them all`);
    }
  });

  test(`wasm matches single-thread runSchedule cell for cell: ${c.name}`, () => {
    for (const [build, exports] of Object.entries(wasm)) {
      for (const solver of Object.keys(JS_SOLVERS)) {
        const pos = Int32Array.from(start);
        const moved = [];
        runScheduleWasm(exports, P, c.grid, pos, stages, {
          window: c.window,
          solver,
          onPhase: (s) => moved.push(s.moved),
        });
        assert.deepEqual(pos, expected[solver].pos, `${build} build, ${solver}`);
        assert.deepEqual(moved, expected[solver].moved, `${build} build, ${solver}: same moves in every phase`);
      }
    }
  });
}
