//! Port of bench/solvers/geometric.js (upstream lap_geometric): an exact solver for
//! squared-distance windows that starts from geometric duals, then finishes with greedy
//! matching, Kuhn's paths on tight edges and shortest augmenting paths.
//! See geometric.js for the explanation; this file follows it line by line.
//! Indices are 0-based; rows k..m-1 are zero-cost padding rows; NONE means "no row/column".

use alloc::vec;
use alloc::vec::Vec;

use crate::Solver;

const RECT_COLLIDE: f64 = 0.5; // upstream GEO_RECT_COLLIDE
const NONE: usize = usize::MAX;

pub struct Geometric {
    zero: Vec<f64>,        // the cost row of every padding row
    u: Vec<f64>,           // row duals
    v: Vec<f64>,           // column duals
    row4col: Vec<usize>,   // row matched to each column
    col4row: Vec<usize>,   // column matched to each row
    free: Vec<usize>,      // rows left unmatched by the greedy start
    rest: Vec<usize>,      // rows left unmatched by Kuhn's paths
    seen: Vec<usize>,      // Kuhn: start row that last visited each column
    stack_row: Vec<usize>, // Kuhn: depth-first search stack
    stack_col: Vec<usize>,
    dist: Vec<f64>,        // shortest path cost to each column
    path: Vec<usize>,      // row before each column on the path
    unscanned: Vec<usize>,
    scanned_rows: Vec<usize>,
    ps: Vec<f64>,          // quantile start: sorted point coordinates
    cs: Vec<f64>,          // sorted cell coordinates
    cv: Vec<f64>,          // distinct cell coordinates
    psi: Vec<f64>,         // 1D potential at each of them
}

/// Cost row i of the (padded) problem.
fn row<'a>(cost: &'a [f64], zero: &'a [f64], k: usize, m: usize, i: usize) -> &'a [f64] {
    if i < k { &cost[i * m..(i + 1) * m] } else { &zero[..m] }
}

impl Geometric {
    pub fn new(max_cols: usize) -> Self {
        let m = max_cols;
        Geometric {
            zero: vec![0.0; m],
            u: vec![0.0; m],
            v: vec![0.0; m],
            row4col: vec![NONE; m],
            col4row: vec![NONE; m],
            free: vec![0; m],
            rest: vec![0; m],
            seen: vec![NONE; m],
            stack_row: vec![0; m + 1],
            stack_col: vec![0; m + 1],
            dist: vec![0.0; m],
            path: vec![0; m],
            unscanned: vec![0; m],
            scanned_rows: vec![0; m],
            ps: vec![0.0; m],
            cs: vec![0.0; m],
            cv: vec![0.0; m],
            psi: vec![0.0; m],
        }
    }

    // Row reduction u_i = min_j (c_ij - v_j) for rows 0..n-1, and each row takes its
    // cheapest column if it is free. Returns the number of rows left in `free`.
    fn greedy(&mut self, cost: &[f64], k: usize, m: usize, n: usize) -> usize {
        self.row4col[..m].fill(NONE);
        let mut n_free = 0;
        for i in 0..n {
            let r = row(cost, &self.zero, k, m, i);
            let mut min = f64::INFINITY;
            let mut j_min = 0;
            for j in 0..m {
                let x = r[j] - self.v[j];
                if x < min {
                    min = x;
                    j_min = j;
                }
            }
            self.u[i] = min;
            if self.row4col[j_min] == NONE {
                self.row4col[j_min] = i;
                self.col4row[i] = j_min;
            } else {
                self.col4row[i] = NONE;
                self.free[n_free] = i;
                n_free += 1;
            }
        }
        n_free
    }

    // v_j = sum over both axes of (q_j^2 - 2 psi(q_j)), in coordinates centred on the cells' mean.
    fn quantile_duals(&mut self, point_xy: &[f64], cell_xy: &[f64], k: usize, m: usize) {
        self.v[..m].fill(0.0);
        for t in 0..2 {
            let mut c0 = 0.0;
            for j in 0..m {
                c0 += cell_xy[2 * j + t];
            }
            c0 /= m as f64;
            for i in 0..k {
                self.ps[i] = point_xy[2 * i + t] - c0;
            }
            for j in 0..m {
                self.cs[j] = cell_xy[2 * j + t] - c0;
            }
            // total_cmp orders -0 before +0, like a JS typed array sort.
            self.ps[..k].sort_unstable_by(f64::total_cmp);
            self.cs[..m].sort_unstable_by(f64::total_cmp);
            let (ps, cs, cv, psi) = (&self.ps, &self.cs, &mut self.cv, &mut self.psi);
            // psi at each distinct cell coordinate: its slope between consecutive ones is the
            // point quantile at that cumulative cell mass (linear interpolation).
            let mut nv = 0;
            let mut acc = 0.0;
            let mut j = 0;
            while j < m {
                let mut e = j;
                while e < m && cs[e] == cs[j] {
                    e += 1;
                }
                if nv > 0 {
                    let pos = (j as f64 / m as f64) * k as f64 - 0.5;
                    let q = if pos <= 0.0 {
                        ps[0]
                    } else if pos >= (k - 1) as f64 {
                        ps[k - 1]
                    } else {
                        let lo = pos as usize; // floor, as pos > 0
                        ps[lo] + (pos - lo as f64) * (ps[lo + 1] - ps[lo])
                    };
                    acc += (cs[j] - cv[nv - 1]) * q;
                }
                cv[nv] = cs[j];
                psi[nv] = acc;
                nv += 1;
                j = e;
            }
            for j in 0..m {
                let c = cell_xy[2 * j + t] - c0;
                let (mut lo, mut hi) = (0, nv); // lower bound of c in cv (it is always there)
                while lo < hi {
                    let mid = (lo + hi) >> 1;
                    if cv[mid] < c { lo = mid + 1 } else { hi = mid }
                }
                self.v[j] += c * c - 2.0 * psi[lo];
            }
        }
    }

    // Kuhn's augmenting paths on tight edges (zero reduced cost), as an iterative
    // depth-first search that visits each column once per start row. Rows that find no
    // path are left in `rest`; returns their count.
    fn kuhn(&mut self, cost: &[f64], k: usize, m: usize, n_free: usize) -> usize {
        self.seen[..m].fill(NONE);
        let mut n_rest = 0;
        for f in 0..n_free {
            let i0 = self.free[f];
            let mut depth = 0;
            self.stack_row[0] = i0;
            self.stack_col[0] = 0;
            let mut found = false;
            'search: loop {
                let i = self.stack_row[depth];
                let r = row(cost, &self.zero, k, m, i);
                for j in self.stack_col[depth]..m {
                    if self.seen[j] == i0 || r[j] - self.u[i] - self.v[j] > 0.0 {
                        continue;
                    }
                    self.seen[j] = i0;
                    if self.row4col[j] == NONE {
                        // Flip the path: every row on the stack takes the column after it.
                        let mut jj = j;
                        for s in (0..=depth).rev() {
                            let ii = self.stack_row[s];
                            let old = self.col4row[ii];
                            self.row4col[jj] = ii;
                            self.col4row[ii] = jj;
                            jj = old;
                        }
                        found = true;
                        break 'search;
                    }
                    self.stack_col[depth] = j + 1;
                    depth += 1;
                    self.stack_row[depth] = self.row4col[j];
                    self.stack_col[depth] = 0;
                    continue 'search;
                }
                if depth == 0 {
                    break;
                }
                depth -= 1;
            }
            if !found {
                self.rest[n_rest] = i0;
                n_rest += 1;
            }
        }
        n_rest
    }

    // One shortest augmenting path from free row `start`, then the dual update and flip.
    fn augment(&mut self, cost: &[f64], k: usize, m: usize, start: usize) {
        for j in 0..m {
            self.unscanned[j] = j;
            self.dist[j] = f64::INFINITY;
        }
        let (mut n_unscanned, mut n_rows, mut i, mut sink) = (m, 0, start, NONE);
        let mut min_val = 0.0;
        while sink == NONE {
            self.scanned_rows[n_rows] = i;
            n_rows += 1;
            let r = row(cost, &self.zero, k, m, i);
            let ui = self.u[i];
            let mut lowest = f64::INFINITY;
            let mut index = 0;
            for t in 0..n_unscanned {
                let j = self.unscanned[t];
                let reduced = min_val + r[j] - ui - self.v[j];
                if reduced < self.dist[j] {
                    self.path[j] = i;
                    self.dist[j] = reduced;
                }
                if self.dist[j] < lowest || (self.dist[j] == lowest && self.row4col[j] == NONE) {
                    lowest = self.dist[j];
                    index = t;
                }
            }
            min_val = lowest;
            let j = self.unscanned[index];
            if self.row4col[j] == NONE {
                sink = j;
            } else {
                i = self.row4col[j];
            }
            n_unscanned -= 1;
            self.unscanned[index] = self.unscanned[n_unscanned];
            self.unscanned[n_unscanned] = j; // scanned columns collect at the tail
        }
        self.u[start] += min_val;
        for s in 1..n_rows {
            let r = self.scanned_rows[s];
            self.u[r] += min_val - self.dist[self.col4row[r]];
        }
        for t in n_unscanned..m {
            let j = self.unscanned[t];
            self.v[j] -= min_val - self.dist[j];
        }
        let mut j = sink;
        loop {
            let ii = self.path[j];
            self.row4col[j] = ii;
            let next = self.col4row[ii];
            self.col4row[ii] = j;
            if ii == start {
                break;
            }
            j = next;
        }
    }
}

impl Solver for Geometric {
    fn solve(&mut self, cost: &[f64], k: usize, m: usize, row_to_col: &mut [usize],
             point_xy: &[f64], cell_xy: &[f64]) -> f64 {
        let geometry = k > 0 && !point_xy.is_empty() && !cell_xy.is_empty();

        let mut n = m; // rows: square or padded
        let mut n_free = 0;
        if k < m {
            self.v[..m].fill(0.0);
            n_free = self.greedy(cost, k, m, k);
            if !geometry || n_free as f64 <= RECT_COLLIDE * k as f64 {
                n = k;
            }
        }
        if n == m {
            if geometry {
                self.quantile_duals(point_xy, cell_xy, k, m);
            } else {
                self.v[..m].fill(0.0);
            }
            n_free = self.greedy(cost, k, m, n);
            // Column reduction: keeps the duals feasible, never lowers v, and leaves the
            // greedy edges tight (each matched row attains its column's minimum).
            if n_free > 0 {
                for j in 0..m {
                    let mut min = f64::INFINITY;
                    for i in 0..n {
                        let c = (if i < k { cost[i * m + j] } else { 0.0 }) - self.u[i];
                        if c < min {
                            min = c;
                        }
                    }
                    self.v[j] = min;
                }
            }
        }
        if n_free > 0 {
            let n_rest = self.kuhn(cost, k, m, n_free);
            for r in 0..n_rest {
                let start = self.rest[r];
                self.augment(cost, k, m, start);
            }
        }

        let mut total = 0.0;
        for r in 0..k {
            row_to_col[r] = self.col4row[r];
            total += cost[r * m + self.col4row[r]];
        }
        total
    }
}
