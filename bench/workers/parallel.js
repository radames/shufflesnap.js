// Workers variant: runSchedule with each phase's windows split across threads.
//
// The windows of one phase (one tiling) are disjoint, so they can be solved in any order
// and on any thread without locks, and the result is identical to the single-threaded
// core, cell for cell. The schedule loop is the core's (src/snap.js), except that a phase
// is run by a team of threads over shared memory (shared.js) instead of one call:
//
//   caller: write the phase into ctl, wake team - 1 workers, solve windows too, then
//           wait at the barrier until every woken worker has checked in.
//   worker: wake, claim chunks of windows from a shared counter, check in, sleep.
//
// Threads are started once per run. `threads` counts the calling thread, as upstream does.
//
// Browsers: SharedArrayBuffer needs a cross-origin isolated page (headers
// Cross-Origin-Opener-Policy: same-origin and Cross-Origin-Embedder-Policy: require-corp),
// and the page's main thread may not block in Atomics.wait. So call this from a dedicated
// Worker (it then starts nested workers, which browsers support): that keeps one code path,
// and the page stays responsive. (Atomics.waitAsync at the barrier would also work on the
// main thread, but then the main thread could not solve windows itself without janking.)

import { checkStart, makeWorkspace, prepareAssign, assignResult } from '../../src/snap.js';
import { defaultOffsets } from '../../src/schedule.js';
import { makeWindows } from '../../src/windows.js';
import { COUNT, DONE, FAILED, GO, IMPROVED, MOVED, NEXT, PHASE_ID, SOLVED, TILING, shared, work } from './shared.js';

// A solver is given by module URL and export name, because workers import it themselves.
export const SOLVERS = {
  hungarian: { url: new URL('../../src/lap.js', import.meta.url).href, name: 'Hungarian' },
  geometric: { url: new URL('../solvers/geometric.js', import.meta.url).href, name: 'Geometric' },
};

const defaultThreads = () => globalThis.navigator?.hardwareConcurrency ?? 4;

// Waking a thread costs about as much as solving windows with 1,700 cells, so a small
// phase wakes fewer threads (upstream run_phase's rule, measured there for window 8).
export function teamSize(threads, nWindows, window) {
  const useful = 2 + Math.floor((nWindows * window * window * window) / 13600);
  return Math.max(1, Math.min(threads, useful));
}

/**
 * Like runSchedule (src/snap.js), with the same result, on `threads` threads.
 * Options: window, offsets, onPhase (its counts also give the team size), threads
 * (default: all cores), solver ({url, name}, default SOLVERS.hungarian).
 * No time budget: a phase always runs to the end.
 */
export async function runScheduleWorkers(
  P,
  grid,
  pos,
  stages,
  {
    window = 6,
    offsets = defaultOffsets(window),
    threads = defaultThreads(),
    solver = SOLVERS.hungarian,
    onPhase = null,
  } = {},
) {
  const occ = checkStart(P, grid, pos, stages, window, null);
  const M = grid.nCells;
  // Every window has at least 2 cells, so a tiling has at most M / 2 windows.
  const maxWindows = Math.floor(M / 2) + 1;
  const mem = {
    P: shared(Float64Array, P.length, P),
    cx: shared(Float64Array, M, grid.cx),
    cy: shared(Float64Array, M, grid.cy),
    occ: shared(Int32Array, M, occ),
    pos: shared(Int32Array, pos.length, pos),
    stamp: shared(Int32Array, M).fill(-1),
    tilings: offsets.map(() => ({ start: shared(Int32Array, maxWindows + 1), cells: shared(Int32Array, M) })),
    lastSolved: offsets.map(() => shared(Int32Array, maxWindows)),
    ctl: shared(Int32Array, GO + threads),
  };
  const { ctl } = mem;
  const Solver = (await import(solver.url))[solver.name];
  const state = {
    P: mem.P,
    cx: mem.cx,
    cy: mem.cy,
    occ: mem.occ,
    pos: mem.pos,
    stamp: mem.stamp,
    ws: makeWorkspace(window, Solver),
  };
  const workers = await Promise.all(
    Array.from({ length: threads - 1 }, (_, i) => startWorker({ id: i + 1, window, solver, mem })),
  );

  // One phase on a team of threads; the caller is member 0.
  function runPhase(k, phaseId, count, team) {
    Atomics.store(ctl, TILING, k);
    Atomics.store(ctl, PHASE_ID, phaseId);
    Atomics.store(ctl, COUNT, count);
    for (const slot of [NEXT, DONE, SOLVED, IMPROVED, MOVED]) Atomics.store(ctl, slot, 0);
    for (let t = 1; t < team; t++) {
      Atomics.add(ctl, GO + t, 1);
      Atomics.notify(ctl, GO + t);
    }
    work(ctl, mem, state);
    for (let done; (done = Atomics.load(ctl, DONE)) < team - 1;) Atomics.wait(ctl, DONE, done);
    if (Atomics.load(ctl, FAILED)) throw new Error('a worker failed (its error is printed above)');
    return {
      solved: Atomics.load(ctl, SOLVED),
      improved: Atomics.load(ctl, IMPROVED),
      moved: Atomics.load(ctl, MOVED),
    };
  }

  try {
    let phaseId = 0;
    for (let s = 0; s < stages.length; s++) {
      const { sx, sy, rounds, untilStable } = stages[s];
      // The stage's windows go into the shared slots (no thread is running now).
      const tilings = offsets.map(([ox, oy]) => makeWindows(grid, sx, sy, window, ox, oy));
      tilings.forEach(({ count, start, cells }, k) => {
        mem.tilings[k].start.set(start);
        mem.tilings[k].cells.set(cells);
        mem.lastSolved[k].fill(-1, 0, count);
      });

      for (let round = 0; round < rounds; round++) {
        let roundMoves = 0;
        for (let k = 0; k < tilings.length; k++) {
          const count = tilings[k].count;
          const team = teamSize(threads, count, window);
          const stats = runPhase(k, phaseId++, count, team);
          roundMoves += stats.moved;
          if (onPhase) onPhase({ stage: s, round, phase: k, sx, sy, windows: count, team, ...stats });
        }
        if (untilStable && roundMoves === 0) break;
      }
    }
    pos.set(mem.pos);
    return { finished: true };
  } finally {
    for (let t = 1; t < threads; t++) {
      Atomics.store(ctl, GO + t, -1);
      Atomics.notify(ctl, GO + t);
    }
    for (const worker of workers) worker.terminate();
  }
}

/** assign() (src/snap.js) on threads. Extra options: threads, solver ({url, name}); no timeBudget. */
export async function assignWorkers(points, options = {}) {
  if (options.timeBudget != null) throw new Error('the workers variant has no time budget');
  const job = prepareAssign(points, options);
  await runScheduleWorkers(job.P, job.grid, job.pos, job.stages, {
    window: job.window,
    threads: options.threads,
    solver: options.solver,
  });
  return assignResult(job, true);
}

// The runtime-specific part: Node has worker_threads; bun, deno and browsers have Web
// Workers. Resolves once the worker has loaded its solver and is waiting for phases.
async function startWorker(message) {
  const url = new URL('./worker.js', import.meta.url);
  if (typeof globalThis.Worker === 'function') {
    const worker = new Worker(url, { type: 'module' });
    await new Promise((resolve, reject) => {
      worker.onmessage = resolve;
      worker.onerror = (event) => reject(event.error ?? new Error(event.message));
      worker.postMessage(message);
    });
    return worker;
  }
  const { Worker: NodeWorker } = await import('node:worker_threads');
  const worker = new NodeWorker(url);
  await new Promise((resolve, reject) => {
    worker.once('message', resolve);
    worker.once('error', reject);
    worker.postMessage(message);
  });
  return worker;
}
