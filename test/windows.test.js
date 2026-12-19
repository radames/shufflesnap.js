import { test } from 'node:test';
import assert from 'node:assert/strict';
import { Grid } from '../src/grid.js';
import { makeWindows } from '../src/windows.js';
import { defaultOffsets } from '../src/schedule.js';
import { sfc32 } from '../src/random.js';

// Independent tiling: cell (x, y) lies in the window keyed by its residue (x mod sx,
// y mod sy) and its tile ((x div sx + w - ox) div w, same for y), as in reference.py.
function referenceGroups(grid, sx, sy, w, ox, oy) {
  const groups = new Map();
  for (let c = 0; c < grid.nCells; c++) {
    const x = grid.col[c],
      y = grid.row[c];
    const key = [
      x % sx,
      y % sy,
      Math.floor((Math.floor(x / sx) + w - ox) / w),
      Math.floor((Math.floor(y / sy) + w - oy) / w),
    ].join();
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(c);
  }
  return groups;
}

function grids() {
  const random = sfc32(3);
  const holes = (w, h, keep) =>
    Grid.fromMask(
      Array.from({ length: w * h }, () => random() < keep),
      w,
      h,
    );
  return [
    Grid.rectangle(1, 1),
    Grid.rectangle(7, 5),
    Grid.rectangle(14, 14),
    Grid.rectangle(40, 9),
    Grid.rectangle(61, 97),
    holes(30, 30, 0.6),
    holes(61, 47, 0.9),
    holes(13, 40, 0.3),
    Grid.forCount(1000, { partial: 'center' }),
  ];
}

test('every tiling covers each usable cell exactly once, except windows with < 2 cells', () => {
  for (const grid of grids()) {
    for (const [sx, sy] of [
      [1, 1],
      [2, 2],
      [4, 1],
      [3, 5],
      [8, 16],
      [32, 32],
    ]) {
      for (const w of [5, 6, 8]) {
        for (const [ox, oy] of defaultOffsets(w)) {
          const win = makeWindows(grid, sx, sy, w, ox, oy);
          const seen = new Uint8Array(grid.nCells);
          const got = new Set();
          for (let i = 0; i < win.count; i++) {
            const cells = Array.from(win.cells.subarray(win.start[i], win.start[i + 1]));
            assert.ok(cells.length >= 2 && cells.length <= w * w);
            for (const c of cells) seen[c]++;
            got.add([...cells].sort((a, b) => a - b).join());
          }
          // Expected: the reference groups with at least 2 cells.
          const expected = new Set();
          for (const cells of referenceGroups(grid, sx, sy, w, ox, oy).values()) {
            if (cells.length >= 2)
              expected.add(cells.join()); // already sorted by id
            else assert.equal(seen[cells[0]], 0);
          }
          assert.deepEqual(got, expected, `${grid.width}x${grid.height} s=${sx},${sy} w=${w} o=${ox},${oy}`);
          for (let c = 0; c < grid.nCells; c++) assert.ok(seen[c] <= 1);
        }
      }
    }
  }
});

test('cells within a window are listed row by row, left to right', () => {
  const grid = Grid.rectangle(10, 10);
  const win = makeWindows(grid, 2, 2, 3, 0, 0);
  assert.deepEqual(Array.from(win.cells.subarray(win.start[0], win.start[1])), [0, 2, 4, 20, 22, 24, 40, 42, 44]);
});
