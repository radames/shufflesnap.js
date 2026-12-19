import { test } from 'node:test';
import assert from 'node:assert/strict';
import { Grid } from '../src/grid.js';
import { normalizePoints, toFlatPoints } from '../src/normalize.js';

test('Grid.forCount matches upstream for_count', () => {
  const g = Grid.forCount(10); // 4 x 3, last row keeps 2 cells, centered
  assert.equal(g.width, 4);
  assert.equal(g.height, 3);
  assert.equal(g.nCells, 10);
  assert.deepEqual(Array.from(g.index.subarray(8)), [-1, 8, 9, -1]);
  assert.deepEqual(Array.from(Grid.forCount(10, { partial: 'start' }).index.subarray(8)), [8, 9, -1, -1]);
  assert.equal(Grid.forCount(10, { partial: 'free' }).nCells, 12);
  const wide = Grid.forCount(100, { aspect: 4 });
  assert.equal(wide.width, 20);
  assert.equal(wide.height, 5);
});

test('Grid.fromRows, cell order, centers and pitch', () => {
  const g = Grid.fromRows(['.#.', '###'], { pitch: [2, 0.5] });
  assert.equal(g.nCells, 4);
  assert.deepEqual(Array.from(g.index), [-1, 0, -1, 1, 2, 3]);
  assert.deepEqual(Array.from(g.col), [1, 0, 1, 2]);
  assert.deepEqual(Array.from(g.row), [0, 1, 1, 1]);
  assert.deepEqual(Array.from(g.cx), [2, 0, 2, 4]);
  assert.deepEqual(Array.from(g.cy), [0, 0.5, 0.5, 0.5]);
  assert.deepEqual(
    Array.from(
      Grid.fromRows([
        [0, 1],
        [true, false],
      ]).index,
    ),
    [-1, 0, 1, -1],
  );
  assert.throws(() => Grid.fromRows(['..']), /no usable cells/);
});

test('points: nested or flat input, normalization modes', () => {
  assert.deepEqual(
    Array.from(
      toFlatPoints([
        [1, 2],
        [3, 4],
      ]),
    ),
    [1, 2, 3, 4],
  );
  assert.deepEqual(Array.from(toFlatPoints([1, 2, 3, 4])), [1, 2, 3, 4]);
  assert.throws(() => toFlatPoints([[0, NaN]]));
  const grid = Grid.rectangle(5, 3); // centers span [0, 4] x [0, 2]
  const P = toFlatPoints([
    [10, 10],
    [20, 30],
    [15, 20],
  ]);
  assert.deepEqual(Array.from(normalizePoints(P, grid, 'bbox')), [0, 0, 4, 2, 2, 1]);
  // fit: scale min(4/10, 2/20) = 0.1, centered at (2, 1)
  const fit = Array.from(normalizePoints(P, grid, 'fit'));
  [1.5, 0, 2.5, 2, 2, 1].forEach((v, i) => assert.ok(Math.abs(fit[i] - v) < 1e-12));
  assert.equal(normalizePoints(P, grid, 'none'), P);
  // An axis where all points coincide goes to the middle.
  assert.deepEqual(
    Array.from(
      normalizePoints(
        toFlatPoints([
          [1, 5],
          [2, 5],
        ]),
        grid,
        'bbox',
      ),
    ),
    [0, 1, 4, 1],
  );
});
