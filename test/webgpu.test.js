// shufflesnap/webgpu computes in f32, so unlike the workers and WASM it cannot match the
// core cell for cell. It must give a valid assignment of about the same
// cost from the same start. Needs navigator.gpu: run with `deno test -A test/webgpu.test.js`.
// Under Node, which has no WebGPU, the tests are skipped.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { Grid, assign, buildSchedule, randomCells, runSchedule, sfc32, totalCost } from 'shufflesnap';
import * as webgpu from 'shufflesnap/webgpu';

const device = globalThis.navigator?.gpu ? await webgpu.getDevice().catch(() => null) : null;
const skip = device ? false : 'no WebGPU here (run under Deno or a browser)';

// The same cases as test/workers.test.js.
const disc = Grid.fromRows(
  Array.from({ length: 80 }, (_, y) =>
    Array.from({ length: 80 }, (_, x) => (x - 39.5) ** 2 + (y - 39.5) ** 2 < 39 ** 2),
  ),
);
const CASES = [
  { name: 'square', grid: Grid.rectangle(64, 64), n: 4096, window: 8 },
  { name: 'masked', grid: disc, n: disc.nCells - 200, window: 8 },
  { name: 'surplus', grid: Grid.rectangle(100, 80), n: 6000, window: 5 },
  { name: 'square, window 12', grid: Grid.rectangle(60, 60), n: 3600, window: 12 },
];

// How far the GPU's final cost may be from the core's, relative. Both end at a local
// optimum of the same schedule, but the GPU rounds costs to f32 (about 7 digits) and only
// takes a window's new assignment if it gains more than 1e-5 of the window's cost, so the
// two runs part ways at near-ties and end at slightly different optima. Measured gaps
// (Apple M1 Pro) are under 1e-6 on these cases and under 2e-4 on the 100k benchmarks. An
// independent review found 2e-3 on a 369-point masked input with many ties, so this is a
// tolerance for these cases, not a bound; it still catches a broken solver, which lands far off.
const COST_TOLERANCE = 1e-3;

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

function assertInjective(pos, nCells) {
  const seen = new Uint8Array(nCells);
  for (const c of pos) {
    assert.ok(c >= 0 && c < nCells, `cell ${c} out of range`);
    assert.equal(seen[c], 0, `cell ${c} used twice`);
    seen[c] = 1;
  }
}

for (const c of CASES) {
  test(`webgpu gives a valid assignment close to the core's cost: ${c.name}`, { skip }, async () => {
    const { P, start, stages } = problem(c);
    const core = Int32Array.from(start);
    runSchedule(P, c.grid, core, stages, { window: c.window });
    const pos = Int32Array.from(start);
    const { finished, capped } = await webgpu.runSchedule(device, P, c.grid, pos, stages, { window: c.window });
    assert.ok(finished && !capped);
    assertInjective(pos, c.grid.nCells);
    const want = totalCost(P, c.grid, core);
    const got = totalCost(P, c.grid, pos);
    assert.ok(Math.abs(got - want) <= COST_TOLERANCE * want, `cost ${got} vs core ${want}`);
    assert.ok(got < 0.5 * totalCost(P, c.grid, start), 'improved on the random start');
  });
}

test('webgpu: cost never increases across phases', { skip }, async () => {
  for (const c of [
    { grid: Grid.rectangle(30, 30), n: 900, window: 8 },
    { grid: Grid.rectangle(40, 25), n: 700, window: 5 }, // 300 surplus cells
  ]) {
    const { P, start, stages } = problem(c);
    const pos = Int32Array.from(start);
    let last = totalCost(P, c.grid, pos);
    let phases = 0;
    const { finished } = await webgpu.runSchedule(device, P, c.grid, pos, stages, {
      window: c.window,
      onPhase: (s) => {
        assertInjective(s.pos, c.grid.nCells);
        const cost = totalCost(P, c.grid, s.pos);
        assert.ok(cost <= last, `phase ${phases}: ${cost} > ${last}`);
        last = cost;
        phases++;
      },
    });
    assert.ok(finished);
    assert.ok(phases > 4);
    assert.equal(totalCost(P, c.grid, pos), last);
  }
});

test('webgpu assign(): a valid assignment close to the core, and no timeBudget', { skip }, async () => {
  const random = sfc32(6);
  const points = Array.from({ length: 5000 }, () => [random(), random() ** 2]);
  const want = assign(points);
  const got = await webgpu.assign(points, { device });
  assertInjective(got.cell, got.grid.nCells);
  assert.ok(got.finished && !got.capped);
  assert.ok(Math.abs(got.cost - want.cost) <= COST_TOLERANCE * want.cost, `cost ${got.cost} vs core ${want.cost}`);
  await assert.rejects(webgpu.assign(points, { device, timeBudget: 1 }), /no timeBudget/);
});

test('webgpu: maxRounds caps only the stages that run until stable', { skip }, async () => {
  const P = new Float64Array([1, 1, 0, 0]);
  const run = (stage) =>
    webgpu.runSchedule(device, P, Grid.rectangle(2, 1), new Int32Array([0, 1]), [stage], { window: 2, maxRounds: 1 });
  // A fixed stage runs all its rounds: 3 rounds of 4 tilings.
  const fixed = await run({ sx: 1, sy: 1, rounds: 3, untilStable: false });
  assert.deepEqual([fixed.phases, fixed.finished, fixed.capped], [12, true, false]);
  // The first round moves both points, so one round cannot show that the stage is stable.
  const capped = await run({ sx: 1, sy: 1, rounds: Infinity, untilStable: true });
  assert.deepEqual([capped.phases, capped.finished, capped.capped], [4, false, true]);
});
