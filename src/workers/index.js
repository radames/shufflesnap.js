// shufflesnap/workers: assign() with each phase's windows solved on several threads.
//
// The windows of one phase (one tiling) are disjoint, so they can be solved in any order
// and on any thread without locks, and the result is identical to the single-threaded
// core, cell for cell. The schedule loop is the core's (../snap.js), except that a phase
// is run by a team of threads over shared memory (shared.js) instead of one call.
//
// All the solving happens in `threads` workers (worker.js); thread 0 leads the schedule.
// The calling thread only starts them, waits for messages and copies the result back, so
// it is never blocked: this works on a browser page's main thread, which may not use
// Atomics.wait, and keeps it responsive.
//
// Requirements: SharedArrayBuffer and module workers. Node (worker_threads), Bun and
// Deno have both. Browsers have SharedArrayBuffer only on cross-origin isolated pages,
// served with the headers
//   Cross-Origin-Opener-Policy: same-origin
//   Cross-Origin-Embedder-Policy: require-corp
// (examples/browser/ has such a page and server, and checks it in headless Chrome.)

import { Geometric } from '../geometric.js';
import { Hungarian } from '../lap.js';
import { assignResult, checkStart, prepareAssign } from '../snap.js';
import { defaultOffsets } from '../schedule.js';
import { GO, shared } from './shared.js';

// Workers import their solver themselves, so it is passed by name.
const SOLVER_NAMES = new Map([
  [Geometric, 'geometric'],
  [Hungarian, 'hungarian'],
]);

// The default thread count is the number of cores, capped so that a many-core machine does
// not start dozens of workers for one call (pass `threads` to use more).
const MAX_DEFAULT_THREADS = 16;

async function defaultThreads() {
  let cores = globalThis.navigator?.hardwareConcurrency;
  if (!cores && globalThis.process?.versions?.node) {
    // Node before 21 has no navigator.
    const os = await import(/* webpackIgnore: true */ /* @vite-ignore */ 'node:os');
    cores = os.availableParallelism?.() ?? os.cpus().length;
  }
  return Math.max(1, Math.min(cores || 4, MAX_DEFAULT_THREADS));
}

// Starts worker.js and returns { post, terminate }. The runtime-specific part: Node has
// worker_threads; Bun, Deno and browsers have Web Workers. `onError` gets load errors,
// uncaught errors and (Node) an unexpected exit.
async function spawn(onMessage, onError) {
  if (typeof globalThis.Worker === 'function') {
    // Written as one expression so that bundlers find and bundle the worker file.
    const worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
    worker.onmessage = (event) => onMessage(event.data);
    worker.onerror = (event) => {
      event.preventDefault?.();
      onError(event.error ?? new Error(`shufflesnap worker failed: ${event.message ?? 'could not start'}`));
    };
    return { post: (message) => worker.postMessage(message), terminate: () => worker.terminate() };
  }
  const { Worker: NodeWorker } = await import(/* webpackIgnore: true */ /* @vite-ignore */ 'node:worker_threads');
  const worker = new NodeWorker(new URL('./worker.js', import.meta.url));
  worker.on('message', onMessage);
  worker.on('error', onError);
  worker.on('exit', (code) => onError(new Error(`shufflesnap worker exited (code ${code})`)));
  return { post: (message) => worker.postMessage(message), terminate: () => worker.terminate() };
}

/**
 * Like runSchedule of the core (same result, cell for cell), on `threads` threads.
 * Improves `pos` in place and resolves to { finished }.
 *
 * Options: window, offsets, timeBudget (seconds, checked before every phase and every chunk
 * of 8 windows; the best assignment so far is kept), onPhase (called with each phase's
 * counts, including `team`, the threads it used, before the promise resolves), threads
 * (default: the number of cores, at most 16), solver (Geometric or Hungarian from the core).
 */
export async function runSchedule(
  P,
  grid,
  pos,
  stages,
  { window = 6, offsets = defaultOffsets(window), timeBudget = null, onPhase = null, threads, solver = Geometric } = {},
) {
  const t0 = performance.now();
  if (typeof SharedArrayBuffer !== 'function') {
    throw new Error(
      'shufflesnap/workers needs SharedArrayBuffer; in a browser the page must be cross-origin isolated ' +
        '(Cross-Origin-Opener-Policy: same-origin, Cross-Origin-Embedder-Policy: require-corp)',
    );
  }
  const solverName = SOLVER_NAMES.get(solver);
  if (!solverName) throw new Error('shufflesnap/workers supports the Geometric and Hungarian solvers only');
  threads ??= await defaultThreads();
  if (!(Number.isInteger(threads) && threads >= 1)) throw new Error('threads must be a positive integer');
  const occ = checkStart(P, grid, pos, stages, window, timeBudget);
  // In epoch milliseconds, as each worker has its own performance.now() origin.
  const deadline = timeBudget == null ? null : performance.timeOrigin + t0 + timeBudget * 1000;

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

  const team = [];
  let resolve, reject;
  const done = new Promise((res, rej) => ((resolve = res), (reject = rej)));
  done.catch(() => {}); // an error while workers are still starting is handled at `await done`
  let ready = 0;
  const onMessage = (message) => {
    if (message.type === 'ready' && ++ready === threads) {
      // Everyone is waiting: the leader can start. It builds the windows from the grid's index.
      const { width, height, nCells, index } = grid;
      const run = { grid: { width, height, nCells, index }, stages, offsets, window, threads, trace: !!onPhase };
      team[0].post({ type: 'run', ...run });
    } else if (message.type === 'phase') {
      try {
        onPhase(message.info);
      } catch (error) {
        reject(error);
      }
    } else if (message.type === 'done') resolve(message.finished);
    else if (message.type === 'error') reject(new Error(`shufflesnap worker failed: ${message.message}`));
  };

  try {
    for (let id = 0; id < threads; id++) {
      team.push(await spawn(onMessage, reject));
      team[id].post({ type: 'init', id, window, solver: solverName, mem, deadline });
    }
    const finished = await done;
    pos.set(mem.pos);
    return { finished };
  } finally {
    // Always stop every worker that was started, also after an error.
    for (const worker of team) worker.terminate();
  }
}

/**
 * assign() of the core on threads: same options and result (`cell`, `xy`, `cost`, ...),
 * same cells for the same input, as a promise. Extra option: threads.
 */
export async function assign(points, options = {}) {
  const job = prepareAssign(points, options);
  const { finished } = await runSchedule(job.P, job.grid, job.pos, job.stages, {
    window: job.window,
    timeBudget: job.timeBudget,
    threads: options.threads,
    solver: options.solver ?? Geometric,
  });
  return assignResult(job, finished);
}
