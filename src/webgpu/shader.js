// The WGSL shader of shufflesnap/webgpu, as a string so that it loads without fetch or a
// build step in browsers, Deno and bundlers. The shader itself follows; `W` is replaced by
// the driver (index.js) with the window side.

export const SHADER = /* wgsl */ `
// One phase of ShuffleSnap on the GPU: every workgroup solves one window of one tiling.
//
// The windows of a phase are disjoint, so each workgroup reads and writes only its own
// cells (occ, stamp) and their occupants (pos): no two workgroups touch the same entry.
// The steps are those of solveWindows in src/snap.js. The window solver is the Hungarian
// method of src/lap.js with the warm start of src/geometric.js, in f32, with the
// squared distances computed from coordinates instead of read from a cost matrix.
//
// Why a workgroup per window rather than a thread: a phase has only about N / 64 windows,
// too few to keep a GPU busy one thread each, and a thread's own arrays of 145 entries
// would spill to slow memory. Here the columns (cells) are dealt out to the threads, the
// solver state lives in fast workgroup memory, and each step of a shortest-path search
// scans the columns in parallel and finds the closest one with two atomicMin calls.

// Window side. The driver replaces this line, as array sizes must be constants.
const W: u32 = 8u;
const MAXC: u32 = W * W; // most cells in a window
const T: u32 = 64u; // threads per workgroup (a power of two, for the final sum)
const C: u32 = (MAXC + T - 1u) / T; // columns per thread: thread t owns columns t + 1, t + 1 + T, ...
const BIG: f32 = 1e30; // stands in for infinity (WGSL has no literal for it)
const NONE: u32 = 0xffffffffu;

// A window is reassigned only if its cost drops by more than this fraction. f32 has about
// 7 digits and a window sums up to 144 terms, so anything smaller could be rounding noise,
// and accepting noise could move points back and forth forever.
const TOL: f32 = 1e-5;

struct Phase {
  id: i32, // phase number, for the change stamps
  count: u32, // windows in this tiling
  cellsAt: u32, // where the cell lists start in 'windows'
}

@group(0) @binding(0) var<uniform> phase: Phase;
@group(0) @binding(1) var<storage, read> points: array<vec2f>; // grid units
@group(0) @binding(2) var<storage, read> cellXY: array<vec2f>; // cell centres
@group(0) @binding(3) var<storage, read_write> occ: array<i32>; // point in each cell, or -1
@group(0) @binding(4) var<storage, read_write> pos: array<i32>; // cell of each point
@group(0) @binding(5) var<storage, read_write> stamp: array<i32>; // last phase each cell changed
// The tiling as makeWindows (src/windows.js) gives it: start[0 .. count], then the cells.
@group(0) @binding(6) var<storage, read> windows: array<i32>;
@group(0) @binding(7) var<storage, read_write> lastSolved: array<i32>; // per window
// counters[0]: windows whose solve failed (must stay 0); counters[1 + phase]: points moved.
@group(0) @binding(8) var<storage, read_write> counters: array<atomic<u32>>;

// The window. Columns are its cells, rows its occupants (both 0-based here).
var<workgroup> colXY: array<vec2f, MAXC>; // cell centres, relative to the window's middle
var<workgroup> colPoint: array<i32, MAXC>; // occupant of each cell before the solve, or -1
var<workgroup> colPointXY: array<vec2f, MAXC>; // its coordinates
var<workgroup> rowXY: array<vec2f, MAXC>; // occupant coordinates, relative to the middle
var<workgroup> rowPoint: array<i32, MAXC>; // point id of each row
var<workgroup> rowCol: array<u32, MAXC>; // current column of each row
var<workgroup> k: u32; // rows (occupants)
var<workgroup> newest: atomic<i32>; // newest change stamp among the cells
var<workgroup> moved: atomic<u32>;
var<workgroup> flag: u32; // a decision of thread 0 that every thread then follows
var<workgroup> sumF: array<f32, T>; // per-thread sums, added up in halves
var<workgroup> sumG: array<f32, T>;

// Solver state shared by the threads, 1-based as in src/lap.js (column 0 is the virtual start).
var<workgroup> u: array<f32, MAXC + 1>; // row potentials
var<workgroup> v: array<f32, MAXC + 1>; // column potentials
var<workgroup> p: array<u32, MAXC + 1>; // row matched to each column (0 = none)
var<workgroup> way: array<u32, MAXC + 1>; // previous column on the shortest path
var<workgroup> j0: u32; // column whose row the search scans next
var<workgroup> minKey: array<atomic<u32>, 2>; // least reduced cost of a step (as orderKey)
var<workgroup> minCol: array<atomic<u32>, 2>; // least column that has it
// Warm start.
var<workgroup> rowBest: array<u32, MAXC>; // cheapest column of each row
var<workgroup> claim: array<atomic<u32>, MAXC + 1>; // least row whose cheapest column it is
var<workgroup> freeRows: array<u32, MAXC>; // rows the start left unmatched
var<workgroup> nFree: u32;
var<workgroup> sortedP: array<f32, MAXC>; // one axis of the points, sorted
var<workgroup> sortedC: array<f32, MAXC>; // one axis of the cells, sorted
var<workgroup> psiAt: array<f32, MAXC>; // the 1D potential at each sorted cell
var<workgroup> firstAt: array<u32, MAXC>; // sorted position of the first cell equal to each column's

// The search state of the columns a thread owns.
var<private> minv: array<f32, C>; // smallest reduced cost reaching the column
var<private> used: array<bool, C>; // column is in the shortest-path tree

fn cost(a: vec2f, b: vec2f) -> f32 {
  let d = a - b;
  return dot(d, d);
}

// Order-preserving map from f32 to u32, so that atomicMin finds the least float.
fn orderKey(x: f32) -> u32 {
  let b = bitcast<u32>(x);
  return select(b | 0x80000000u, ~b, x < 0.0);
}

fn fromKey(key: u32) -> f32 {
  return bitcast<f32>(select(~key, key & 0x7fffffffu, (key & 0x80000000u) != 0u));
}

// Quantile start for a square window (see src/geometric.js): v_j is the sum over
// both axes of q_j^2 - 2 psi(q_j), where psi is the potential of the 1D optimal map from
// the sorted points to the sorted cells. Clustered windows then need far shorter searches.
fn quantileDuals(t: u32, m: u32) {
  for (var axis = 0u; axis < 2u; axis++) {
    // Sort both axes by counting, for every entry, the entries before it.
    for (var r = t; r < m; r += T) {
      let x = rowXY[r][axis];
      var rank = 0u;
      for (var s = 0u; s < m; s++) {
        let y = rowXY[s][axis];
        rank += u32(y < x || (y == x && s < r));
      }
      sortedP[rank] = x;
    }
    for (var j = t; j < m; j += T) {
      let x = colXY[j][axis];
      var below = 0u;
      var ties = 0u;
      for (var s = 0u; s < m; s++) {
        let y = colXY[s][axis];
        below += u32(y < x);
        ties += u32(y == x && s < j);
      }
      sortedC[below + ties] = x;
      firstAt[j] = below;
    }
    workgroupBarrier();
    // psi grows, from one distinct cell value to the next, by the gap times the point
    // quantile at that cell mass: with as many points as cells, the mean of the two
    // sorted points on either side.
    if (t == 0u) {
      var psi = 0.0;
      psiAt[0] = 0.0;
      for (var s = 1u; s < m; s++) {
        if (sortedC[s] != sortedC[s - 1u]) {
          psi += (sortedC[s] - sortedC[s - 1u]) * 0.5 * (sortedP[s - 1u] + sortedP[s]);
        }
        psiAt[s] = psi;
      }
    }
    workgroupBarrier();
    for (var j = t; j < m; j += T) {
      let x = colXY[j][axis];
      v[j + 1u] += x * x - 2.0 * psiAt[firstAt[j]];
    }
    workgroupBarrier();
  }
}

// Warm start (as in src/geometric.js): starting duals, then u_i = min_j (c_ij - v_j)
// and each row takes its cheapest column unless a lower row wants it too. The duals stay
// feasible and the matched edges tight, so only the rows left free need a search; they are
// listed in freeRows. The quantile duals and the column reduction are only valid for a
// square window: with empty cells, every column must start at v = 0.
fn warmStart(t: u32, m: u32, rows: u32) {
  let square = rows == m;
  for (var j = t; j <= m; j += T) {
    p[j] = 0u;
    v[j] = 0.0;
    atomicStore(&claim[j], NONE);
  }
  workgroupBarrier();
  if (square) {
    quantileDuals(t, m);
  }
  for (var r = t; r < rows; r += T) {
    var best = BIG;
    var bestJ = 0u;
    for (var j = 1u; j <= m; j++) {
      let x = cost(rowXY[r], colXY[j - 1u]) - v[j];
      if (x < best) {
        best = x;
        bestJ = j;
      }
    }
    u[r + 1u] = best;
    rowBest[r] = bestJ;
    atomicMin(&claim[bestJ], r + 1u);
  }
  workgroupBarrier();
  for (var r = t; r < rows; r += T) {
    if (atomicLoad(&claim[rowBest[r]]) == r + 1u) {
      p[rowBest[r]] = r + 1u;
    }
  }
  workgroupBarrier();
  // Column reduction v_j = min_i (c_ij - u_i) on the free columns: keeps the duals feasible
  // and tightens them, so the searches end sooner.
  if (square) {
    for (var j = t + 1u; j <= m; j += T) {
      if (p[j] == 0u) {
        var least = BIG;
        for (var r = 0u; r < rows; r++) {
          least = min(least, cost(rowXY[r], colXY[j - 1u]) - u[r + 1u]);
        }
        v[j] = least;
      }
    }
  }
  if (t == 0u) {
    var n = 0u;
    for (var r = 0u; r < rows; r++) {
      if (p[rowBest[r]] != r + 1u) {
        freeRows[n] = r + 1u;
        n++;
      }
    }
    nFree = n;
  }
  workgroupBarrier();
}

// Shortest augmenting path from free row i (Dijkstra over the columns, as in src/lap.js),
// then the flip along it. Returns false if a step finds no column to add, which cannot
// happen with finite costs; it guards against an endless loop.
fn search(t: u32, m: u32, i: u32) -> bool {
  for (var c = 0u; c < C; c++) {
    minv[c] = BIG;
    used[c] = false;
  }
  if (t == 0u) {
    p[0] = i;
    j0 = 0u;
    atomicStore(&minKey[0], NONE);
    atomicStore(&minCol[0], NONE);
  }
  workgroupBarrier();
  for (var step = 0u; ; step++) {
    // Add column j0 to the tree and scan the row matched to it.
    let col0 = j0;
    let i0 = p[col0];
    let xy = rowXY[i0 - 1u];
    let ui0 = u[i0];
    var best = BIG;
    var bestJ = 0u;
    for (var c = 0u; c < C; c++) {
      let j = t + 1u + c * T;
      if (j > m) {
        break;
      }
      if (j == col0) {
        used[c] = true;
      }
      if (!used[c]) {
        let x = cost(xy, colXY[j - 1u]) - ui0 - v[j];
        if (x < minv[c]) {
          minv[c] = x;
          way[j] = col0;
        }
        if (minv[c] < best) {
          best = minv[c];
          bestJ = j;
        }
      }
    }
    // The closest column not in the tree: the least value over the threads, then the least
    // column with that value. The slots alternate between steps, so that thread 0 can reset
    // the other one without a third barrier.
    let slot = step & 1u;
    let key = orderKey(best);
    atomicMin(&minKey[slot], key);
    workgroupBarrier();
    if (bestJ != 0u && key == atomicLoad(&minKey[slot])) {
      atomicMin(&minCol[slot], bestJ);
    }
    if (t == 0u) {
      atomicStore(&minKey[1u - slot], NONE);
      atomicStore(&minCol[1u - slot], NONE);
    }
    workgroupBarrier();
    let delta = fromKey(atomicLoad(&minKey[slot]));
    let j1 = atomicLoad(&minCol[slot]);

    // Shift potentials so the new tree edge has zero reduced cost.
    if (t == 0u) {
      u[i] += delta; // the row of the virtual column 0
    }
    for (var c = 0u; c < C; c++) {
      let j = t + 1u + c * T;
      if (j > m) {
        break;
      }
      if (used[c]) {
        u[p[j]] += delta;
        v[j] -= delta;
      } else {
        minv[c] -= delta;
      }
    }
    // Thread 0 decides: 0 = go on from j1, 1 = j1 is free (path found), 2 = no column.
    if (t == 0u) {
      j0 = j1;
      flag = select(select(0u, 1u, p[j1] == 0u), 2u, j1 == NONE);
    }
    let next = workgroupUniformLoad(&flag);
    if (next == 2u) {
      return false;
    }
    if (next == 1u) {
      break;
    }
  }
  // Flip the matching along the path back to the start.
  if (t == 0u) {
    var j = j0;
    loop {
      let prev = way[j];
      p[j] = p[prev];
      j = prev;
      if (j == 0u) {
        break;
      }
    }
  }
  workgroupBarrier();
  return true;
}

@compute @workgroup_size(T)
fn main(@builtin(workgroup_id) group: vec3u, @builtin(num_workgroups) groups: vec3u, @builtin(local_invocation_index) t: u32) {
  // The driver folds the windows into a 2D grid of workgroups when there are too many for x.
  let win = group.y * groups.x + group.x;
  if (win >= phase.count) {
    return;
  }
  let first = u32(windows[win]);
  let m = u32(windows[win + 1u]) - first;
  let cells = phase.cellsAt + first; // cell of column c is windows[cells + c]

  // Gather each column's cell and occupant. Coordinates are taken relative to the middle of
  // the window's first and last cell, so that f32 keeps the digits that tell cells apart.
  let middle = 0.5 * (cellXY[windows[cells]] + cellXY[windows[cells + m - 1u]]);
  if (t == 0u) {
    atomicStore(&newest, -1);
    atomicStore(&moved, 0u);
  }
  workgroupBarrier();
  for (var c = t; c < m; c += T) {
    let cell = windows[cells + c];
    colXY[c] = cellXY[cell] - middle;
    let o = occ[cell];
    colPoint[c] = o;
    if (o >= 0) {
      colPointXY[c] = points[o] - middle;
    }
    atomicMax(&newest, stamp[cell]);
  }
  workgroupBarrier();
  // Thread 0 lists the occupants as rows and decides whether the window needs a solve.
  if (t == 0u) {
    var n = 0u;
    for (var c = 0u; c < m; c++) {
      if (colPoint[c] >= 0) {
        rowXY[n] = colPointXY[c];
        rowPoint[n] = colPoint[c];
        rowCol[n] = c;
        n++;
      }
    }
    k = n;
    let last = lastSolved[win];
    // Skip an empty window, and one unchanged since it was solved (it is still optimal).
    flag = select(1u, 0u, n == 0u || (last >= 0 && atomicLoad(&newest) <= last));
  }
  if (workgroupUniformLoad(&flag) == 0u) {
    return;
  }
  let rows = workgroupUniformLoad(&k);

  // Solve: p[j] becomes the row of column j.
  warmStart(t, m, rows);
  let searches = workgroupUniformLoad(&nFree);
  for (var q = 0u; q < searches; q++) {
    if (!search(t, m, freeRows[q])) {
      if (t == 0u) {
        atomicAdd(&counters[0], 1u);
      }
      return;
    }
  }

  // Gain of the new assignment, summed per point as |p - old|^2 - |p - new|^2 =
  // (new - old) . (2p - old - new), which loses fewer digits than subtracting two totals.
  var current = 0.0;
  var gain = 0.0;
  for (var j = t + 1u; j <= m; j += T) {
    if (p[j] != 0u) {
      let r = p[j] - 1u;
      let a = colXY[rowCol[r]];
      let b = colXY[j - 1u];
      current += cost(rowXY[r], a);
      gain += dot(b - a, 2.0 * rowXY[r] - a - b);
    }
  }
  sumF[t] = current;
  sumG[t] = gain;
  workgroupBarrier();
  for (var half = T / 2u; half > 0u; half /= 2u) {
    if (t < half) {
      sumF[t] += sumF[t + half];
      sumG[t] += sumG[t + half];
    }
    workgroupBarrier();
  }
  if (t == 0u) {
    lastSolved[win] = phase.id;
    flag = select(0u, 1u, sumG[0] > TOL * sumF[0]); // keep only strict improvements
  }
  if (workgroupUniformLoad(&flag) == 0u) {
    return;
  }

  // Write the new occupants; stamp only the cells that changed.
  for (var j = t + 1u; j <= m; j += T) {
    var o = -1;
    if (p[j] != 0u) {
      o = rowPoint[p[j] - 1u];
    }
    if (o != colPoint[j - 1u]) {
      let cell = windows[cells + j - 1u];
      occ[cell] = o;
      stamp[cell] = phase.id;
      if (o >= 0) {
        pos[o] = cell;
        atomicAdd(&moved, 1u);
      }
    }
  }
  workgroupBarrier();
  if (t == 0u) {
    atomicAdd(&counters[1u + u32(phase.id)], atomicLoad(&moved));
  }
}
`;
