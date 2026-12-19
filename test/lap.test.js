import { test } from 'node:test';
import assert from 'node:assert/strict';
import { Hungarian } from '../src/lap.js';
import { sfc32 } from '../src/random.js';

// Smallest total over all injective row -> column maps, by trying every one.
function bruteForce(cost, k, m) {
  let best = Infinity;
  const usedCols = new Array(m).fill(false);
  const go = (r, sum) => {
    if (r === k) {
      best = Math.min(best, sum);
      return;
    }
    for (let c = 0; c < m; c++) {
      if (usedCols[c]) continue;
      usedCols[c] = true;
      go(r + 1, sum + cost[r * m + c]);
      usedCols[c] = false;
    }
  };
  go(0, 0);
  return best;
}

test('Hungarian matches brute force on small random k <= m matrices', () => {
  const random = sfc32(7);
  const solver = new Hungarian(7);
  const rowToCol = new Int32Array(7);
  for (let trial = 0; trial < 400; trial++) {
    const m = 1 + Math.floor(random() * 7);
    const k = 1 + Math.floor(random() * m);
    const cost = new Float64Array(k * m);
    // Mix of continuous and small-integer costs (the latter have ties).
    const integer = trial % 3 === 0;
    for (let i = 0; i < cost.length; i++) cost[i] = integer ? Math.floor(random() * 4) : random() * 10 - 2;
    const total = solver.solve(cost, k, m, rowToCol);

    const cols = Array.from(rowToCol.subarray(0, k));
    assert.equal(new Set(cols).size, k, 'columns are distinct');
    assert.ok(cols.every((c) => c >= 0 && c < m));
    const check = cols.reduce((s, c, r) => s + cost[r * m + c], 0);
    assert.equal(total, check);
    assert.ok(Math.abs(total - bruteForce(cost, k, m)) < 1e-9, `k=${k} m=${m}`);
  }
});

test('Hungarian rejects k > m', () => {
  assert.throws(() => new Hungarian(4).solve(new Float64Array(6), 3, 2, new Int32Array(3)));
});
