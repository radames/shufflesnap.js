// WASM variant: runSchedule with each phase's loop over windows, and the window solver,
// in WebAssembly (Rust in src/, built by build.sh). The schedule loop stays in JS and is
// the core's (src/snap.js); the result is identical to it, cell for cell.
//
//   const wasm = await loadWasm();                 // or loadWasm({ simd: true })
//   const result = assignWasm(wasm, points, { preset: 'balanced', solver: 'geometric' });
//
// Memory: at the start of a run, JS reserves every array in WASM memory (points, cell
// centers, occ, pos, stamps, window lists, and the solver workspace), copies the input in,
// and calls solve_windows once per phase with their addresses; pos is copied out at the end.

import { assignResult, checkStart, prepareAssign } from '../../src/snap.js';
import { defaultOffsets } from '../../src/schedule.js';
import { makeWindows } from '../../src/windows.js';

export const SOLVERS = { hungarian: 0, geometric: 1 };

/** Instantiate shufflesnap.wasm (or shufflesnap_simd.wasm, which needs WASM SIMD). */
export async function loadWasm({ simd = false } = {}) {
  const url = new URL(simd ? './shufflesnap_simd.wasm' : './shufflesnap.wasm', import.meta.url);
  // The runtime-specific part: files are read from disk in node, bun and deno, fetched in browsers.
  const bytes =
    url.protocol === 'file:' ? (await import('node:fs')).readFileSync(url) : await (await fetch(url)).arrayBuffer();
  const { instance } = await WebAssembly.instantiate(bytes);
  return instance.exports;
}

/**
 * Like runSchedule (src/snap.js), with the same result. `wasm` is from loadWasm().
 * Options: window, offsets, onPhase, solver ('hungarian' or 'geometric'). No time budget.
 */
export function runScheduleWasm(
  wasm,
  P,
  grid,
  pos,
  stages,
  { window = 6, offsets = defaultOffsets(window), solver = 'hungarian', onPhase = null } = {},
) {
  if (!(solver in SOLVERS)) throw new Error(`solver must be one of ${Object.keys(SOLVERS).join(', ')}`);
  const occ = checkStart(P, grid, pos, stages, window, null);
  const N = pos.length;
  const M = grid.nCells;
  const maxWindows = Math.floor(M / 2) + 1; // every window has at least 2 cells

  // Reserve everything first: growing the memory replaces memory.buffer, which would
  // leave views made before it pointing at the old, empty buffer.
  wasm.reset();
  const f64 = (n) => ({ Type: Float64Array, n, at: wasm.reserve(8 * n) });
  const i32 = (n) => ({ Type: Int32Array, n, at: wasm.reserve(4 * n) });
  const at = {
    P: f64(2 * N),
    cx: f64(M),
    cy: f64(M),
    occ: i32(M),
    pos: i32(N),
    stamp: i32(M),
    counts: i32(3),
    tilings: offsets.map(() => ({ start: i32(maxWindows + 1), cells: i32(M), lastSolved: i32(maxWindows) })),
  };
  const ws = wasm.new_workspace(window * window);
  const view = ({ Type, n, at: address }) => new Type(wasm.memory.buffer, address, n);

  view(at.P).set(P);
  view(at.cx).set(grid.cx);
  view(at.cy).set(grid.cy);
  view(at.occ).set(occ);
  view(at.pos).set(pos);
  view(at.stamp).fill(-1);
  const counts = view(at.counts);

  let phaseId = 0;
  for (let s = 0; s < stages.length; s++) {
    const { sx, sy, rounds, untilStable } = stages[s];
    const tilings = offsets.map(([ox, oy]) => makeWindows(grid, sx, sy, window, ox, oy));
    tilings.forEach(({ count, start, cells }, k) => {
      view(at.tilings[k].start).set(start);
      view(at.tilings[k].cells).set(cells);
      view(at.tilings[k].lastSolved).fill(-1, 0, count);
    });

    for (let round = 0; round < rounds; round++) {
      let roundMoves = 0;
      for (let k = 0; k < tilings.length; k++) {
        const { start, cells, lastSolved } = at.tilings[k];
        const count = tilings[k].count;
        wasm.solve_windows(
          ws,
          SOLVERS[solver],
          at.P.at,
          at.cx.at,
          at.cy.at,
          at.occ.at,
          at.pos.at,
          at.stamp.at,
          N,
          M,
          start.at,
          cells.at,
          count,
          lastSolved.at,
          phaseId++,
          at.counts.at,
        );
        const [solved, improved, moved] = counts;
        roundMoves += moved;
        if (onPhase) onPhase({ stage: s, round, phase: k, sx, sy, windows: count, solved, improved, moved });
      }
      if (untilStable && roundMoves === 0) break;
    }
  }
  pos.set(view(at.pos));
  return { finished: true };
}

/** assign() (src/snap.js) in WASM. Extra option: solver ('hungarian' or 'geometric'); no timeBudget. */
export function assignWasm(wasm, points, options = {}) {
  if (options.timeBudget != null) throw new Error('the wasm variant has no time budget');
  const job = prepareAssign(points, options);
  runScheduleWasm(wasm, job.P, job.grid, job.pos, job.stages, { window: job.window, solver: options.solver });
  return assignResult(job, true);
}
