//! Port of src/lap.js (itself a port of upstream lap_hungarian): the O(k^2 m) Hungarian
//! method in shortest augmenting path form, with the columns not yet in the tree kept in
//! an increasing list. Arrays are 1-based; column 0 is the virtual start.
//! See lap.js for the explanation; this file follows it line by line.

use alloc::vec;
use alloc::vec::Vec;

use crate::Solver;

pub struct Hungarian {
    u: Vec<f64>,      // row potentials
    v: Vec<f64>,      // column potentials
    minv: Vec<f64>,   // smallest reduced cost reaching each column
    p: Vec<usize>,    // row matched to each column (0 = none)
    way: Vec<usize>,  // previous column on the shortest path
    todo: Vec<usize>, // columns not in the tree yet, increasing
    tree: Vec<usize>, // columns in the tree
}

impl Hungarian {
    pub fn new(max_cols: usize) -> Self {
        let n = max_cols + 1;
        Hungarian {
            u: vec![0.0; n],
            v: vec![0.0; n],
            minv: vec![0.0; n],
            p: vec![0; n],
            way: vec![0; n],
            todo: vec![0; n],
            tree: vec![0; n],
        }
    }
}

impl Solver for Hungarian {
    fn solve(&mut self, cost: &[f64], k: usize, m: usize, row_to_col: &mut [usize], _: &[f64], _: &[f64]) -> f64 {
        let Hungarian { u, v, minv, p, way, todo, tree } = self;
        u[..=k].fill(0.0);
        v[..=m].fill(0.0);
        p[..=m].fill(0);
        way[..=m].fill(0);

        for i in 1..=k {
            // Grow a shortest-path tree from row i until it reaches a free column.
            p[0] = i;
            let mut j0 = 0;
            let mut n_todo = m;
            let mut n_tree = 0;
            for j in 1..=m {
                todo[j - 1] = j;
                minv[j] = f64::INFINITY;
            }
            let mut last_delta = 0.0;
            loop {
                tree[n_tree] = j0;
                n_tree += 1;
                let i0 = p[j0];
                let row = &cost[(i0 - 1) * m..i0 * m]; // cost of (i0, j) is row[j - 1]
                let ui0 = u[i0];
                let mut delta = f64::INFINITY;
                let mut t1 = 0;
                for t in 0..n_todo {
                    let j = todo[t];
                    minv[j] -= last_delta; // the previous step's potential shift, applied here
                    let cur = row[j - 1] - ui0 - v[j];
                    if cur < minv[j] {
                        minv[j] = cur;
                        way[j] = j0;
                    }
                    if minv[j] < delta {
                        delta = minv[j];
                        t1 = t;
                    }
                }
                // Shift potentials so the new tree edge has zero reduced cost.
                for &j in &tree[..n_tree] {
                    u[p[j]] += delta;
                    v[j] -= delta;
                }
                last_delta = delta;
                // Move the closest column j1 from `todo` to the tree (next iteration).
                let j1 = todo[t1];
                n_todo -= 1;
                todo.copy_within(t1 + 1..n_todo + 1, t1);
                j0 = j1;
                if p[j0] == 0 {
                    break;
                }
            }
            // Flip the matching along the path back to the start.
            loop {
                let j1 = way[j0];
                p[j0] = p[j1];
                j0 = j1;
                if j0 == 0 {
                    break;
                }
            }
        }

        for j in 1..=m {
            if p[j] != 0 {
                row_to_col[p[j] - 1] = j - 1;
            }
        }
        let mut total = 0.0;
        for r in 0..k {
            total += cost[r * m + row_to_col[r]];
        }
        total
    }
}
