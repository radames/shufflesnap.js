// The three entry points resolve through the "exports" of package.json (imported by the
// package's own name, as users do) and export what index.d.ts and the README promise.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import * as core from 'shufflesnap';
import * as workers from 'shufflesnap/workers';
import * as webgpu from 'shufflesnap/webgpu';

test('entry points export their API', () => {
  for (const name of ['assign', 'runSchedule', 'totalCost', 'Grid', 'Geometric', 'Hungarian', 'PRESETS']) {
    assert.ok(core[name], `shufflesnap exports ${name}`);
  }
  assert.deepEqual(Object.keys(workers).sort(), ['assign', 'runSchedule']);
  assert.deepEqual(Object.keys(webgpu).sort(), ['assign', 'getDevice', 'runSchedule']);
});

test('the default solver is Geometric', () => {
  const random = core.sfc32(8);
  const points = Array.from({ length: 1500 }, () => [random(), random() ** 3]);
  assert.deepEqual(core.assign(points).cell, core.assign(points, { solver: core.Geometric }).cell);
});

test(
  'shufflesnap/webgpu rejects with a clear error where WebGPU is missing',
  { skip: !!globalThis.navigator?.gpu },
  async () => {
    await assert.rejects(webgpu.assign([[0, 0]]), /WebGPU is not available/);
  },
);
