// Geometric window solver: the default (port of upstream lap_geometric, also upstream's default).
//
// For squared-distance costs between k points and m cells. Exact like Hungarian: the
// geometry only builds the starting duals, the rest is a standard exact LAP finish.
//   1. Quantile start: the optimal cell duals of a squared-distance transport problem
//      are a discretized Brenier potential v(q) = |q|^2 - 2 psi(q), psi convex. Per axis
//      the 1D optimal map (sorted points to sorted cells) has such a potential, so the
//      start is the sum of the two axes' 1D potentials. This removes the bulk offset of
//      clustered windows, where every point would otherwise want the same corner cell.
//   2. Row reduction u_i = min_j (c_ij - v_j), greedy matching on each row's argmin,
//      then column reduction v_j = min_i (c_ij - u_i). Both keep the duals feasible.
//   3. Kuhn's augmenting paths restricted to tight edges, for the rows still free.
//   4. Shortest augmenting paths (Dijkstra over a shrinking list of unscanned columns,
//      lazy dual updates, ties broken towards free columns) for the rest.
// Arbitrary starting duals are only valid for a square problem, so a window with empty
// cells (k < m) is padded with zero-cost rows when it uses the geometric start. If it
// looks uniform (few rows collide on their cheapest cell) it is instead solved
// rectangular from v = 0, which saves one shortest-path search per empty cell.
//
// Same interface as Hungarian (lap.js), and the same cells as upstream's solver, ties
// included. Without coordinates the start is v = 0.
// All indices here are 0-based; rows k..m-1 are the zero-cost padding rows.

const RECT_COLLIDE = 0.5; // upstream GEO_RECT_COLLIDE

export class Geometric {
  constructor(maxCols) {
    const m = maxCols;
    this.maxCols = m;
    this.zero = new Float64Array(m); // the cost row of every padding row
    this.u = new Float64Array(m); // row duals
    this.v = new Float64Array(m); // column duals
    this.row4col = new Int32Array(m); // row matched to each column, -1 = free
    this.col4row = new Int32Array(m); // column matched to each row, -1 = free
    this.free = new Int32Array(m); // rows left unmatched by the greedy start
    this.rest = new Int32Array(m); // rows left unmatched by Kuhn's paths
    // Kuhn's depth-first search
    this.seen = new Int32Array(m);
    this.stackRow = new Int32Array(m + 1);
    this.stackCol = new Int32Array(m + 1);
    // shortest augmenting paths
    this.dist = new Float64Array(m); // shortest path cost to each column
    this.path = new Int32Array(m); // row before each column on the path
    this.unscanned = new Int32Array(m);
    this.scannedRows = new Int32Array(m);
    // quantile start
    this.ps = new Float64Array(m);
    this.cs = new Float64Array(m);
    this.cv = new Float64Array(m); // distinct cell coordinates
    this.psi = new Float64Array(m); // 1D potential at each of them
  }

  solve(cost, k, m, rowToCol, pointXY = null, cellXY = null) {
    if (k > m || m > this.maxCols) throw new Error('need k <= m <= maxCols');
    const { u, v, row4col, col4row } = this;
    const geometry = pointXY != null && cellXY != null && k > 0;

    let n = m; // rows: square or padded
    let nFree;
    if (k < m) {
      v.fill(0, 0, m);
      nFree = this.greedy(cost, k, m, k);
      if (!geometry || nFree <= RECT_COLLIDE * k) n = k;
    }
    if (n === m) {
      if (geometry) this.quantileDuals(pointXY, cellXY, k, m);
      else v.fill(0, 0, m);
      nFree = this.greedy(cost, k, m, n);
      // Column reduction: keeps the duals feasible, never lowers v, and leaves the
      // greedy edges tight (each matched row attains its column's minimum).
      if (nFree > 0) {
        for (let j = 0; j < m; j++) {
          let min = Infinity;
          for (let i = 0; i < n; i++) {
            const c = (i < k ? cost[i * m + j] : 0) - u[i];
            if (c < min) min = c;
          }
          v[j] = min;
        }
      }
    }
    if (nFree > 0) {
      const nRest = this.kuhn(cost, k, m, nFree);
      for (let r = 0; r < nRest; r++) this.augment(cost, k, m, this.rest[r]);
    }

    let total = 0;
    for (let r = 0; r < k; r++) {
      rowToCol[r] = col4row[r];
      total += cost[r * m + col4row[r]];
    }
    return total;
  }

  // Row reduction u_i = min_j (c_ij - v_j) for rows 0..n-1, and each row takes its
  // cheapest column if it is free. Returns the number of rows left in `free`.
  greedy(cost, k, m, n) {
    const { u, v, row4col, col4row, free } = this;
    row4col.fill(-1, 0, m);
    let nFree = 0;
    for (let i = 0; i < n; i++) {
      const row = i < k ? cost : this.zero;
      const base = i < k ? i * m : 0;
      let min = Infinity;
      let jMin = 0;
      for (let j = 0; j < m; j++) {
        const x = row[base + j] - v[j];
        if (x < min) {
          min = x;
          jMin = j;
        }
      }
      u[i] = min;
      if (row4col[jMin] < 0) {
        row4col[jMin] = i;
        col4row[i] = jMin;
      } else {
        col4row[i] = -1;
        free[nFree++] = i;
      }
    }
    return nFree;
  }

  // v_j = sum over both axes of (q_j^2 - 2 psi(q_j)), in coordinates centred on the cells' mean.
  quantileDuals(pointXY, cellXY, k, m) {
    const { v, ps, cs, cv, psi } = this;
    v.fill(0, 0, m);
    for (let t = 0; t < 2; t++) {
      let c0 = 0;
      for (let j = 0; j < m; j++) c0 += cellXY[2 * j + t];
      c0 /= m;
      for (let i = 0; i < k; i++) ps[i] = pointXY[2 * i + t] - c0;
      for (let j = 0; j < m; j++) cs[j] = cellXY[2 * j + t] - c0;
      ps.subarray(0, k).sort();
      cs.subarray(0, m).sort();
      // psi at each distinct cell coordinate: its slope between consecutive ones is the
      // point quantile at that cumulative cell mass (linear interpolation).
      let nv = 0;
      let acc = 0;
      for (let j = 0; j < m;) {
        let e = j;
        while (e < m && cs[e] === cs[j]) e++;
        if (nv > 0) {
          const pos = (j / m) * k - 0.5;
          let q;
          if (pos <= 0) q = ps[0];
          else if (pos >= k - 1) q = ps[k - 1];
          else {
            const lo = Math.floor(pos);
            q = ps[lo] + (pos - lo) * (ps[lo + 1] - ps[lo]);
          }
          acc += (cs[j] - cv[nv - 1]) * q;
        }
        cv[nv] = cs[j];
        psi[nv] = acc;
        nv++;
        j = e;
      }
      for (let j = 0; j < m; j++) {
        const c = cellXY[2 * j + t] - c0;
        let lo = 0,
          hi = nv; // lower bound of c in cv (it is always there)
        while (lo < hi) {
          const mid = (lo + hi) >> 1;
          if (cv[mid] < c) lo = mid + 1;
          else hi = mid;
        }
        v[j] += c * c - 2 * psi[lo];
      }
    }
  }

  // Kuhn's augmenting paths on tight edges (zero reduced cost), as an iterative
  // depth-first search that visits each column once per start row. Rows that find no
  // path are left in `rest`; returns their count.
  kuhn(cost, k, m, nFree) {
    const { u, v, row4col, col4row, free, rest, seen, stackRow, stackCol, zero } = this;
    seen.fill(-1, 0, m);
    let nRest = 0;
    for (let f = 0; f < nFree; f++) {
      const i0 = free[f];
      let depth = 0;
      stackRow[0] = i0;
      stackCol[0] = 0;
      let found = false;
      while (depth >= 0 && !found) {
        const i = stackRow[depth];
        const row = i < k ? cost : zero;
        const base = i < k ? i * m : 0;
        let pushed = false;
        for (let j = stackCol[depth]; j < m; j++) {
          if (seen[j] === i0 || row[base + j] - u[i] - v[j] > 0) continue;
          seen[j] = i0;
          if (row4col[j] < 0) {
            // Flip the path: every row on the stack takes the column after it.
            for (let s = depth, jj = j; s >= 0; s--) {
              const ii = stackRow[s];
              const old = col4row[ii];
              row4col[jj] = ii;
              col4row[ii] = jj;
              jj = old;
            }
            found = true;
            break;
          }
          stackCol[depth] = j + 1;
          depth++;
          stackRow[depth] = row4col[j];
          stackCol[depth] = 0;
          pushed = true;
          break;
        }
        if (!found && !pushed) depth--;
      }
      if (!found) rest[nRest++] = i0;
    }
    return nRest;
  }

  // One shortest augmenting path from free row `start`, then the dual update and flip.
  augment(cost, k, m, start) {
    const { u, v, row4col, col4row, dist, path, unscanned, scannedRows, zero } = this;
    for (let j = 0; j < m; j++) {
      unscanned[j] = j;
      dist[j] = Infinity;
    }
    let nUnscanned = m,
      nRows = 0,
      i = start,
      sink = -1;
    let minVal = 0;
    while (sink < 0) {
      scannedRows[nRows++] = i;
      const row = i < k ? cost : zero;
      const base = i < k ? i * m : 0;
      const ui = u[i];
      let lowest = Infinity;
      let index = 0;
      for (let t = 0; t < nUnscanned; t++) {
        const j = unscanned[t];
        const r = minVal + row[base + j] - ui - v[j];
        if (r < dist[j]) {
          path[j] = i;
          dist[j] = r;
        }
        if (dist[j] < lowest || (dist[j] === lowest && row4col[j] < 0)) {
          lowest = dist[j];
          index = t;
        }
      }
      minVal = lowest;
      const j = unscanned[index];
      if (row4col[j] < 0) sink = j;
      else i = row4col[j];
      unscanned[index] = unscanned[--nUnscanned];
      unscanned[nUnscanned] = j; // scanned columns collect at the tail
    }
    u[start] += minVal;
    for (let s = 1; s < nRows; s++) u[scannedRows[s]] += minVal - dist[col4row[scannedRows[s]]];
    for (let t = nUnscanned; t < m; t++) v[unscanned[t]] -= minVal - dist[unscanned[t]];
    for (let j = sink; ;) {
      const ii = path[j];
      row4col[j] = ii;
      const next = col4row[ii];
      col4row[ii] = j;
      if (ii === start) break;
      j = next;
    }
  }
}
