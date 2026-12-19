// The WASM variant (bench/wasm/, not shipped) must give exactly the single-threaded JS
// result from the same start, cell for cell. (shufflesnap/workers: test/workers.test.js.)
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { Grid, Hungarian, buildSchedule, randomCells, runSchedule, sfc32 } from '../index.js';
import { loadWasm, runScheduleWasm } from '../bench/wasm/snap_wasm.js';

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
const JS_SOLVERS = { hungarian: Hungarian, geometric: undefined }; // undefined: the default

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
