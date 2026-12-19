// What the calling thread and the workers share in the workers variant.
//
// Everything a window solve reads or writes lives in SharedArrayBuffers: the points, the
// cell centers, occ, pos, the change stamps, and for the current stage the window lists
// and "last solved" phases of every tiling. One small Int32Array `ctl` says which phase to
// run, hands out windows and is the barrier at the end of the phase.
//
// No locks are needed: the windows of one tiling are disjoint, so two threads never touch
// the same cell, point or window. Atomics on ctl order the plain reads and writes of the
// other arrays (a write before Atomics.add is seen by whoever reads the new value).

import { solveWindows } from '../../src/snap.js';

// Windows claimed at a time: small enough to balance uneven windows, large enough that
// the shared counter is not the bottleneck (upstream uses 8 too).
export const CHUNK = 8;

// Slots of ctl. GO + t is thread t's wake-up counter: bumped to start a phase, -1 to stop.
export const TILING = 0,
  PHASE_ID = 1,
  COUNT = 2,
  NEXT = 3,
  DONE = 4;
export const SOLVED = 5,
  IMPROVED = 6,
  MOVED = 7,
  FAILED = 8,
  GO = 9;

/** An array of `Type` over shared memory, optionally filled from `source`. */
export function shared(Type, length, source = null) {
  const array = new Type(new SharedArrayBuffer(length * Type.BYTES_PER_ELEMENT));
  if (source) array.set(source);
  return array;
}

/**
 * Claim chunks of the current phase's windows until none are left, then add this
 * thread's counts to the totals. Run by every thread of the team, the caller included.
 * `mem` holds the shared arrays and `state` is the thread's view for solveWindows.
 */
export function work(ctl, mem, state) {
  const k = Atomics.load(ctl, TILING);
  const phaseId = Atomics.load(ctl, PHASE_ID);
  const count = Atomics.load(ctl, COUNT);
  const windows = mem.tilings[k];
  const lastSolved = mem.lastSolved[k];
  let solved = 0,
    improved = 0,
    moved = 0;
  for (let from; (from = Atomics.add(ctl, NEXT, CHUNK)) < count;) {
    const s = solveWindows(state, windows, lastSolved, phaseId, from, Math.min(from + CHUNK, count));
    solved += s.solved;
    improved += s.improved;
    moved += s.moved;
  }
  Atomics.add(ctl, SOLVED, solved);
  Atomics.add(ctl, IMPROVED, improved);
  Atomics.add(ctl, MOVED, moved);
}
