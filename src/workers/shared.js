// What the threads of shufflesnap/workers share.
//
// Everything a window solve reads or writes lives in SharedArrayBuffers: the points, the
// cell centers, occ, pos, the change stamps, and for the current stage the window lists
// and "last solved" phases of every tiling. One small Int32Array `ctl` says which phase to
// run, hands out windows and is the barrier at the end of the phase.
//
// No locks are needed: the windows of one tiling are disjoint, so two threads never touch
// the same cell, point or window. Atomics on ctl order the plain reads and writes of the
// other arrays (a write before Atomics.add is seen by whoever reads the new value).

import { solveWindows } from '../snap.js';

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
  TIMED_OUT = 9,
  GO = 10;

/** An array of `Type` over shared memory, optionally filled from `source`. */
export function shared(Type, length, source = null) {
  const array = new Type(new SharedArrayBuffer(length * Type.BYTES_PER_ELEMENT));
  if (source) array.set(source);
  return array;
}

// Waking a thread costs about as much as solving windows with 1,700 cells, so a small
// phase wakes fewer threads (upstream run_phase's rule, measured there for window 8).
export function teamSize(threads, nWindows, window) {
  const useful = 2 + Math.floor((nWindows * window * window * window) / 13600);
  return Math.max(1, Math.min(threads, useful));
}

/**
 * Claim chunks of the current phase's windows until none are left or the deadline (this
 * thread's performance.now() clock) has passed, then add this thread's counts to the
 * totals. Run by every thread of the team, the leader included. `mem` holds the shared
 * arrays and `state` is the thread's view for solveWindows.
 */
export function work(ctl, mem, state, deadline) {
  const k = Atomics.load(ctl, TILING);
  const phaseId = Atomics.load(ctl, PHASE_ID);
  const count = Atomics.load(ctl, COUNT);
  const windows = mem.tilings[k];
  const lastSolved = mem.lastSolved[k];
  let solved = 0,
    improved = 0,
    moved = 0;
  for (let from; (from = Atomics.add(ctl, NEXT, CHUNK)) < count;) {
    // Out of time: stop here. Every window solved so far is kept, so the result is valid.
    if (deadline !== Infinity && performance.now() >= deadline) {
      Atomics.store(ctl, TIMED_OUT, 1);
      break;
    }
    const s = solveWindows(state, windows, lastSolved, phaseId, from, Math.min(from + CHUNK, count), deadline);
    solved += s.solved;
    improved += s.improved;
    moved += s.moved;
    if (s.timedOut) {
      Atomics.store(ctl, TIMED_OUT, 1);
      break;
    }
  }
  Atomics.add(ctl, SOLVED, solved);
  Atomics.add(ctl, IMPROVED, improved);
  Atomics.add(ctl, MOVED, moved);
}
