// ShuffleSnap: strided, windowed, exact reassignment of points to grid cells.
//
// Start from any one-to-one assignment. Then, coarse to fine, cut the grid into small
// windows of cells spaced `stride` apart, and inside every window reassign the
// current occupants among the window's cells by an exact assignment solve on squared
// distances. A window's new assignment is kept only if it lowers the cost, so the
// total cost never increases.
//
// Ports upstream run_schedule / run_phase (_core.cpp) single-threaded. The window
// solver is Geometric (geometric.js) unless another is passed, e.g. the plain
// Hungarian method of lap.js, which is shorter and slower but finds the same optimum.

import { Grid } from './grid.js';
import { Geometric } from './geometric.js';
import { MODES, normalizePoints, toFlatPoints } from './normalize.js';
import { randomCells } from './random.js';
import { PRESETS, buildSchedule, checkWindow, defaultOffsets } from './schedule.js';
import { makeWindows } from './windows.js';

// A window is reassigned only if its cost drops by more than this relative amount.
// Ties never move, so the cost strictly decreases and the schedule terminates.
const TOL = 1e-12;

/** Total squared displacement of every point from its cell center. */
export function totalCost(P, grid, pos) {
  const { cx, cy } = grid;
  let sum = 0;
  for (let i = 0; i < pos.length; i++) {
    const dx = P[2 * i] - cx[pos[i]];
    const dy = P[2 * i + 1] - cy[pos[i]];
    sum += dx * dx + dy * dy;
  }
  return sum;
}

// Scratch arrays for one window, allocated once per run and thread (a window has at most w * w cells).
export function makeWorkspace(w, Solver) {
  const maxCells = w * w;
  return {
    solver: new Solver(maxCells),
    cost: new Float64Array(maxCells * maxCells), // occupants x cells
    pointXY: new Float64Array(2 * maxCells), // occupant coordinates, x0, y0, x1, y1, ...
    cellXY: new Float64Array(2 * maxCells), // cell centers
    points: new Int32Array(maxCells), // occupants of the window
    curCol: new Int32Array(maxCells), // current cell (column) of each occupant
    newCol: new Int32Array(maxCells), // optimal cell of each occupant
    oldOcc: new Int32Array(maxCells), // occupant of each cell before (-1 = empty)
    newOcc: new Int32Array(maxCells), // occupant of each cell after
  };
}

/**
 * Solve windows `from` .. `to - 1` of one tiling. The windows of a tiling are disjoint,
 * so their order does not matter, and disjoint ranges of the same tiling may be solved
 * at the same time by different threads (see workers/) with identical results.
 *
 * `state` holds the points P, the cell centers cx, cy, the assignment occ / pos, the
 * change stamps and the window workspace ws (from makeWorkspace).
 *
 * Skip-clean: `stamp[cell]` is the last phase in which the cell changed occupant and
 * `lastSolved[win]` the last phase in which the window was solved. A window whose
 * cells have not changed since it was solved is still optimal and is skipped.
 *
 * Returns counts for the range; `timedOut` is set if the deadline passed mid-range.
 */
export function solveWindows(state, windows, lastSolved, phaseId, from, to, deadline = Infinity) {
  const { P, cx, cy, occ, pos, stamp, ws } = state;
  const { solver, cost, pointXY, cellXY, points, curCol, newCol, oldOcc, newOcc } = ws;
  const { start, cells } = windows;
  let solved = 0,
    improved = 0,
    moved = 0;

  for (let win = from; win < to; win++) {
    // Checking the clock costs time too, so look only every 16 windows.
    if (deadline !== Infinity && (win & 15) === 15 && performance.now() >= deadline) {
      return { solved, improved, moved, timedOut: true };
    }
    const first = start[win];
    const m = start[win + 1] - first;

    // Gather the occupants and the newest change among the window's cells.
    let k = 0;
    let newest = -1;
    for (let c = 0; c < m; c++) {
      const cell = cells[first + c];
      const o = occ[cell];
      oldOcc[c] = o;
      if (o >= 0) {
        points[k] = o;
        curCol[k] = c;
        k++;
      }
      if (stamp[cell] > newest) newest = stamp[cell];
    }
    if (k === 0) continue;
    if (lastSolved[win] >= 0 && newest <= lastSolved[win]) continue; // unchanged since solved

    // Cost matrix: squared distance from each occupant to each cell.
    for (let c = 0; c < m; c++) {
      cellXY[2 * c] = cx[cells[first + c]];
      cellXY[2 * c + 1] = cy[cells[first + c]];
    }
    for (let r = 0; r < k; r++) {
      const px = (pointXY[2 * r] = P[2 * points[r]]);
      const py = (pointXY[2 * r + 1] = P[2 * points[r] + 1]);
      const row = r * m;
      for (let c = 0; c < m; c++) {
        const dx = px - cellXY[2 * c];
        const dy = py - cellXY[2 * c + 1];
        cost[row + c] = dx * dx + dy * dy;
      }
    }
    let current = 0;
    for (let r = 0; r < k; r++) current += cost[r * m + curCol[r]];
    // The coordinates are for solvers that use the window's geometry (Geometric); Hungarian ignores them.
    const best = solver.solve(cost, k, m, newCol, pointXY, cellXY);
    solved++;
    lastSolved[win] = phaseId;

    if (best < current - TOL * current) {
      // Write the new occupants; stamp only the cells that changed.
      newOcc.fill(-1, 0, m);
      for (let r = 0; r < k; r++) newOcc[newCol[r]] = points[r];
      for (let c = 0; c < m; c++) {
        if (newOcc[c] === oldOcc[c]) continue;
        const cell = cells[first + c];
        occ[cell] = newOcc[c];
        stamp[cell] = phaseId;
        if (newOcc[c] >= 0) {
          pos[newOcc[c]] = cell;
          moved++;
        }
      }
      improved++;
    }
  }
  return { solved, improved, moved, timedOut: false };
}

/**
 * Check the arguments of runSchedule (also used by workers/, webgpu/ and bench/) and return
 * occ, the inverse of pos: the point in each cell, or -1.
 */
export function checkStart(P, grid, pos, stages, window, timeBudget) {
  const N = pos.length;
  const M = grid.nCells;
  if (P.length !== 2 * N) throw new Error('need one cell per point');
  checkWindow(window);
  if (timeBudget != null && !(timeBudget >= 0)) {
    throw new Error('timeBudget must be null or a non-negative number of seconds');
  }
  for (const s of stages) {
    if (!(s.sx >= 1 && s.sy >= 1)) throw new Error('strides must be at least 1');
    if (s.rounds === Infinity && !s.untilStable && timeBudget == null) {
      throw new Error('a stage with unlimited rounds needs untilStable or a time budget');
    }
  }
  const occ = new Int32Array(M).fill(-1);
  for (let i = 0; i < N; i++) {
    const c = pos[i];
    if (!(c >= 0 && c < M)) throw new Error('cell index out of range');
    if (occ[c] >= 0) throw new Error('two points share a cell');
    occ[c] = i;
  }
  return occ;
}

/**
 * Improve `pos` (cell of each point; one distinct cell per point) in place under a
 * stage list. `P` is a flat Float64Array of points already in grid units.
 *
 * Options: window (side, 1..32), offsets (the tilings of one round, default
 * defaultOffsets(window)), timeBudget (seconds; the best assignment so far is kept when it
 * runs out), onPhase (called after every phase with its counts, e.g. to trace the cost),
 * solver (window solver class, default Geometric; see lap.js for the interface).
 *
 * @returns {{finished: boolean}} finished is false if the time budget ran out first
 */
export function runSchedule(
  P,
  grid,
  pos,
  stages,
  { window = 6, offsets = defaultOffsets(window), timeBudget = null, onPhase = null, solver = Geometric } = {},
) {
  const t0 = performance.now();
  const occ = checkStart(P, grid, pos, stages, window, timeBudget);
  const deadline = timeBudget == null ? Infinity : t0 + timeBudget * 1000;
  const stamp = new Int32Array(grid.nCells).fill(-1);
  const state = { P, cx: grid.cx, cy: grid.cy, occ, pos, stamp, ws: makeWorkspace(window, solver) };
  let phaseId = 0;

  for (let s = 0; s < stages.length; s++) {
    const { sx, sy, rounds, untilStable } = stages[s];
    // Windows are fixed within a stage, and so is each window's "last solved" phase.
    const tilings = offsets.map(([ox, oy]) => makeWindows(grid, sx, sy, window, ox, oy));
    const lastSolved = tilings.map((t) => new Int32Array(t.count).fill(-1));

    for (let round = 0; round < rounds; round++) {
      let roundMoves = 0;
      for (let k = 0; k < tilings.length; k++) {
        if (performance.now() >= deadline) return { finished: false };
        const windows = tilings[k];
        const stats = solveWindows(state, windows, lastSolved[k], phaseId++, 0, windows.count, deadline);
        roundMoves += stats.moved;
        if (onPhase) onPhase({ stage: s, round, phase: k, sx, sy, windows: windows.count, ...stats });
        if (stats.timedOut) return { finished: false };
      }
      if (untilStable && roundMoves === 0) break;
    }
  }
  return { finished: true };
}

/**
 * Assign every point to its own grid cell, minimizing the total squared displacement.
 *
 * @param points  [[x, y], ...] or a flat [x0, y0, x1, y1, ...] array
 * @param options
 *   grid        target cells (default Grid.forCount(N): near-square, exactly N cells)
 *   preset      "fast" | "balanced" (default) | "quality"
 *   window      window side, overrides the preset
 *   normalize   "bbox" (default) | "fit" | "none" (points already in grid units)
 *   seed        seed of the random start (default 0)
 *   init        "random" (default) or an explicit start: one distinct cell id per point
 *   timeBudget  seconds for the whole call; when it runs out the best assignment so far
 *               is returned with finished = false
 *   solver      window solver class: Geometric (default) or Hungarian. Both give an
 *               optimal window, so this changes the speed, not the quality
 */
export function assign(points, options = {}) {
  const job = prepareAssign(points, options);
  const { finished } = runSchedule(job.P, job.grid, job.pos, job.stages, {
    window: job.window,
    timeBudget: job.timeBudget,
    solver: options.solver ?? Geometric,
  });
  return assignResult(job, finished);
}

/**
 * Everything assign() does before the schedule runs: check the options, normalize the
 * points, pick the start and build the stages. `timeBudget` is what is left of it.
 * Split out so that workers/, webgpu/ and bench/ can run their own schedule in between.
 */
export function prepareAssign(
  points,
  {
    grid = null,
    preset = 'balanced',
    window = null,
    normalize = 'bbox',
    seed = 0,
    init = 'random',
    timeBudget = null,
  } = {},
) {
  const t0 = performance.now();
  if (!(preset in PRESETS)) throw new Error(`preset must be one of ${Object.keys(PRESETS).join(', ')}`);
  if (!MODES.includes(normalize)) throw new Error(`normalize must be one of ${MODES.join(', ')}`);
  if (timeBudget != null && !(timeBudget >= 0)) {
    throw new Error('timeBudget must be null or a non-negative number of seconds');
  }

  const raw = toFlatPoints(points);
  const N = raw.length / 2;
  grid ??= Grid.forCount(Math.max(1, N));
  if (N > grid.nCells) throw new Error(`${N} points do not fit into ${grid.nCells} cells`);
  window ??= PRESETS[preset].window;
  checkWindow(window);

  const P = normalizePoints(raw, grid, normalize);
  let pos;
  if (init === 'random') pos = randomCells(grid.nCells, N, seed);
  else if (typeof init === 'string') throw new Error("init must be 'random' or an array of cells");
  else if (init.length !== N) throw new Error('explicit init must have one cell per point');
  else {
    // Checked here, before Int32Array wraps NaN or 2 ** 32 to cell 0; runSchedule checks duplicates.
    for (const c of init) {
      if (!(Number.isInteger(c) && c >= 0 && c < grid.nCells)) throw new Error('cell index out of range');
    }
    pos = Int32Array.from(init);
  }

  const stages = buildSchedule(grid.width, grid.height, {
    window,
    schedule: 'geometric',
    ratio: PRESETS[preset].ratio,
  });
  const remaining = timeBudget == null ? null : Math.max(0, timeBudget - (performance.now() - t0) / 1000);
  return { P, grid, pos, stages, window, timeBudget: remaining };
}

/** The result object of assign() once the schedule has run on `job.pos`. */
export function assignResult({ P, grid, pos }, finished) {
  const N = pos.length;
  const cost = totalCost(P, grid, pos);
  const xy = new Int32Array(2 * N);
  for (let i = 0; i < N; i++) {
    xy[2 * i] = grid.col[pos[i]];
    xy[2 * i + 1] = grid.row[pos[i]];
  }
  return { cell: pos, xy, cost, meanSqDisplacement: cost / Math.max(1, N), finished, grid };
}
