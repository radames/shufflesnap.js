// Exact solver for the small dense assignment problem inside one window: the short
// reference solver (`solver: Hungarian`). The default, Geometric (geometric.js), finds
// the same optimum about 2x faster with a warm start built from the window's geometry.
//
// Port of upstream lap_hungarian: the O(k^2 m) Hungarian method in its shortest
// augmenting path form (Jonker–Volgenant / Dijkstra style, with row and column
// potentials). k rows (points) are matched to m >= k columns (cells).
// Arrays are 1-based as in the classic formulation: column 0 is a virtual start.
//
// One change from upstream, for speed in JS: instead of testing a `used` flag on
// every column, the columns not yet in the shortest-path tree are kept in a list
// (in increasing order, so ties resolve exactly as upstream), and the columns in the
// tree in another. Every number is computed with the same operations as upstream,
// so the results are bit-identical.
//
// All work arrays are allocated once and reused for every window.
//
// Solver interface (also used by geometric.js and bench/solvers/): `new Solver(maxCols)`,
// then `solve(cost, k, m, rowToCol, pointXY, cellXY)`. The last two are the window's
// occupant and cell coordinates (x0, y0, x1, y1, ...); solvers that do not need the
// geometry, like this one, ignore them.

export class Hungarian {
  /** @param {number} maxCols  largest m that will be solved (window * window) */
  constructor(maxCols) {
    const n = maxCols + 1;
    this.maxCols = maxCols;
    this.u = new Float64Array(n); // row potentials
    this.v = new Float64Array(n); // column potentials
    this.minv = new Float64Array(n); // smallest reduced cost reaching each column
    this.p = new Int32Array(n); // row matched to each column (0 = none)
    this.way = new Int32Array(n); // previous column on the shortest path
    this.todo = new Int32Array(n); // columns not in the tree yet, increasing
    this.tree = new Int32Array(n); // columns in the tree
  }

  /**
   * Solve min sum cost[r * m + rowToCol[r]] over injective rowToCol.
   * @param {Float64Array} cost  k x m, row-major
   * @param {Int32Array} rowToCol  receives the column of every row
   * @returns {number} the optimal total cost
   */
  solve(cost, k, m, rowToCol) {
    if (k > m || m > this.maxCols) throw new Error('need k <= m <= maxCols');
    const { u, v, minv, p, way, todo, tree } = this;
    u.fill(0, 0, k + 1);
    v.fill(0, 0, m + 1);
    p.fill(0, 0, m + 1);
    way.fill(0, 0, m + 1);

    for (let i = 1; i <= k; i++) {
      // Grow a shortest-path tree from row i until it reaches a free column.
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
        const rowStart = (i0 - 1) * m - 1; // cost of (i0, j) is cost[rowStart + j]
        const ui0 = u[i0];
        let delta = Infinity;
        let t1 = 0;
        for (let t = 0; t < nTodo; t++) {
          const j = todo[t];
          minv[j] -= lastDelta; // the previous step's potential shift, applied here to save a pass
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
        // Shift potentials so the new tree edge has zero reduced cost.
        for (let t = 0; t < nTree; t++) {
          const j = tree[t];
          u[p[j]] += delta;
          v[j] -= delta;
        }
        lastDelta = delta;
        // Move the closest column j1 from `todo` to the tree (next iteration).
        const j1 = todo[t1];
        nTodo--;
        for (let t = t1; t < nTodo; t++) todo[t] = todo[t + 1];
        j0 = j1;
      } while (p[j0] !== 0);
      // Flip the matching along the path back to the start.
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
