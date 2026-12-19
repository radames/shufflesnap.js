import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { buildSchedule, defaultOffsets, roundHalfEven } from '../src/schedule.js';

// Expected tables from Python shufflesnap.api.build_schedule (test/fixtures/generate.py).
const tables = JSON.parse(readFileSync(new URL('./fixtures/schedules.json', import.meta.url)));

// Python's stage rows are (sx, sy, max_rounds, stop_when_no_moves), -1 = unlimited.
const toRow = (s) => [s.sx, s.sy, s.rounds === Infinity ? -1 : s.rounds, s.untilStable ? 1 : 0];

test('buildSchedule equals Python build_schedule', () => {
  assert.ok(tables.length > 50);
  for (const { width, height, options, stages } of tables) {
    const opts = {
      window: options.window,
      schedule: options.schedule,
      ratio: options.ratio ?? 2,
      startStride: options.start_stride ?? null,
      roundsPerStride: options.rounds_per_stride ?? 1,
      finalRounds: options.final_rounds ?? null,
    };
    const got = buildSchedule(width, height, opts).map(toRow);
    assert.deepEqual(got, stages, `${width}x${height} ${JSON.stringify(options)}`);
  }
});

test('roundHalfEven rounds halves like Python', () => {
  assert.deepEqual([0.5, 1.5, 2.5, 3.5, 2.4999, 2.5001, 7].map(roundHalfEven), [0, 2, 2, 4, 2, 3, 7]);
});

test('defaultOffsets', () => {
  assert.deepEqual(defaultOffsets(8), [
    [0, 0],
    [0, 4],
    [4, 0],
    [4, 4],
  ]);
  assert.deepEqual(defaultOffsets(5), [
    [0, 0],
    [0, 2],
    [2, 0],
    [2, 2],
  ]);
  assert.deepEqual(defaultOffsets(1), [[0, 0]]);
});
