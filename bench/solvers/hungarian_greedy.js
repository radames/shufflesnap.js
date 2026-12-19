// Hungarian method with a greedy warm start (port of upstream lap_hungarian_greedy).
//
// Row reduction u_i = min_j cost_ij with v = 0 is a feasible dual (and keeps the free
// columns at v = 0, which a rectangular problem needs). Every row whose cheapest column
// is still free takes it: a zero reduced-cost edge. Only the remaining rows are
// augmented by shortest paths, exactly as in src/lap.js. Same optimum as Hungarian.
//
// Same interface as Hungarian; the window coordinates are not used.

import { Hungarian } from '../../src/lap.js';

export class HungarianGreedy extends Hungarian {
  constructor(maxCols) {
    super(maxCols);
    this.rest = new Int32Array(maxCols + 1); // rows left for the shortest-path phase
  }

  solve(cost, k, m, rowToCol) {
    if (k > m || m > this.maxCols) throw new Error('need k <= m <= maxCols');
    const { u, v, minv, p, way, todo, tree, rest } = this;
    v.fill(0, 0, m + 1);
    p.fill(0, 0, m + 1);
    way.fill(0, 0, m + 1);
    u[0] = 0;

    // Warm start: row minima, and a greedy matching on them.
    let nRest = 0;
    for (let i = 1; i <= k; i++) {
      const rowStart = (i - 1) * m;
      let min = cost[rowStart];
      let jMin = 0;
      for (let j = 1; j < m; j++) {
        if (cost[rowStart + j] < min) {
          min = cost[rowStart + j];
          jMin = j;
        }
      }
      u[i] = min;
      if (p[jMin + 1] === 0) p[jMin + 1] = i;
      else rest[nRest++] = i;
    }

    // Shortest augmenting paths for the rest (the loop body of Hungarian.solve).
    for (let r = 0; r < nRest; r++) {
      const i = rest[r];
      p[0] = i;
      let j0 = 0;
      let nTodo = m;
      let nTree = 0;
      for (let j = 1; j <= m; j++) {
        todo[j - 1] = j;
        minv[j] = Infinity;
      }
      let lastDelta = 0;
      do {
        tree[nTree++] = j0;
        const i0 = p[j0];
        const rowStart = (i0 - 1) * m - 1;
        const ui0 = u[i0];
        let delta = Infinity;
        let t1 = 0;
        for (let t = 0; t < nTodo; t++) {
          const j = todo[t];
          minv[j] -= lastDelta;
          const cur = cost[rowStart + j] - ui0 - v[j];
          if (cur < minv[j]) {
            minv[j] = cur;
            way[j] = j0;
          }
          if (minv[j] < delta) {
            delta = minv[j];
            t1 = t;
          }
        }
        for (let t = 0; t < nTree; t++) {
          const j = tree[t];
          u[p[j]] += delta;
          v[j] -= delta;
        }
        lastDelta = delta;
        const j1 = todo[t1];
        nTodo--;
        for (let t = t1; t < nTodo; t++) todo[t] = todo[t + 1];
        j0 = j1;
      } while (p[j0] !== 0);
      do {
        const j1 = way[j0];
        p[j0] = p[j1];
        j0 = j1;
      } while (j0 !== 0);
    }

    for (let j = 1; j <= m; j++) if (p[j] !== 0) rowToCol[p[j] - 1] = j - 1;
    let total = 0;
    for (let r = 0; r < k; r++) total += cost[r * m + rowToCol[r]];
    return total;
  }
}
