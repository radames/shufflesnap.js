// One thread of shufflesnap/workers (see index.js). The same file runs as a Node
// worker_threads worker and as a module Web Worker (Bun, Deno, browsers).
//
// Every thread first gets the shared arrays ('init') and answers 'ready'. Thread 0, the
// leader, then gets 'run': it runs the schedule loop of runSchedule (../snap.js), solving
// windows itself and waking the others for each phase, and posts the result. The other
// threads sleep on their wake-up counter and help with every phase the leader starts.
// The leader, not the caller, waits at the barrier, because a browser page's main thread
// may not block in Atomics.wait; this way the caller only exchanges messages.

import { Geometric } from '../geometric.js';
import { Hungarian } from '../lap.js';
import { makeWorkspace } from '../snap.js';
import { makeWindows } from '../windows.js';
import {
  COUNT,
  DONE,
  FAILED,
  GO,
  IMPROVED,
  MOVED,
  NEXT,
  PHASE_ID,
  SOLVED,
  TILING,
  TIMED_OUT,
  teamSize,
  work,
} from './shared.js';

const SOLVERS = { geometric: Geometric, hungarian: Hungarian };

// The runtime-specific part: Node delivers messages through worker_threads' parentPort,
// everywhere else the worker's global scope `self` is the port.
const nodePort =
  typeof self === 'undefined'
    ? (await import(/* webpackIgnore: true */ /* @vite-ignore */ 'node:worker_threads')).parentPort
    : null;
const post = (message) => (nodePort ?? self).postMessage(message);
const onMessage = (message) => {
  try {
    if (message.type === 'init') init(message);
    else if (message.type === 'run') lead(message);
  } catch (error) {
    post({ type: 'error', message: String(error?.stack ?? error) });
  }
};
if (nodePort) nodePort.on('message', onMessage);
else self.onmessage = (event) => onMessage(event.data);

let thread; // this thread's view: id, shared arrays, solver workspace, deadline

function init({ id, window, solver, mem, deadline }) {
  const state = {
    P: mem.P,
    cx: mem.cx,
    cy: mem.cy,
    occ: mem.occ,
    pos: mem.pos,
    stamp: mem.stamp,
    ws: makeWorkspace(window, SOLVERS[solver]),
  };
  // The caller gives the deadline in epoch milliseconds, as every thread has its own
  // performance.now() origin.
  thread = { id, mem, state, deadline: deadline == null ? Infinity : deadline - performance.timeOrigin };
  post({ type: 'ready' });
  if (id > 0) help();
}

// Threads 1, 2, ...: sleep until the leader bumps this thread's counter, help, check in.
function help() {
  const { id, mem, state, deadline } = thread;
  const { ctl } = mem;
  for (let seen = 0; ;) {
    Atomics.wait(ctl, GO + id, seen); // returns at once if the counter already moved on
    seen = Atomics.load(ctl, GO + id);
    if (seen < 0) return; // stop
    try {
      work(ctl, mem, state, deadline);
    } catch (error) {
      console.error(error);
      Atomics.store(ctl, FAILED, 1); // the leader checks after the barrier
    }
    Atomics.add(ctl, DONE, 1);
    Atomics.notify(ctl, DONE);
  }
}

// Thread 0: the schedule loop of runSchedule, with each phase run by a team of threads.
function lead({ grid, stages, offsets, window, threads, trace }) {
  const { mem, state, deadline } = thread;
  const { ctl } = mem;

  // One phase on a team of threads; the leader is member 0.
  function runPhase(k, phaseId, count, team) {
    Atomics.store(ctl, TILING, k);
    Atomics.store(ctl, PHASE_ID, phaseId);
    Atomics.store(ctl, COUNT, count);
    for (const slot of [NEXT, DONE, SOLVED, IMPROVED, MOVED]) Atomics.store(ctl, slot, 0);
    for (let t = 1; t < team; t++) {
      Atomics.add(ctl, GO + t, 1);
      Atomics.notify(ctl, GO + t);
    }
    work(ctl, mem, state, deadline);
    for (let done; (done = Atomics.load(ctl, DONE)) < team - 1;) Atomics.wait(ctl, DONE, done);
    if (Atomics.load(ctl, FAILED)) throw new Error('a worker failed (its error is printed above)');
    return {
      solved: Atomics.load(ctl, SOLVED),
      improved: Atomics.load(ctl, IMPROVED),
      moved: Atomics.load(ctl, MOVED),
      timedOut: Atomics.load(ctl, TIMED_OUT) === 1,
    };
  }

  try {
    post({ type: 'done', finished: schedule() });
  } finally {
    // Stop the other threads, also after an error (the caller then terminates them too).
    for (let t = 1; t < threads; t++) {
      Atomics.store(ctl, GO + t, -1);
      Atomics.notify(ctl, GO + t);
    }
  }

  // Returns false if the deadline passed before the schedule completed.
  function schedule() {
    let phaseId = 0;
    for (let s = 0; s < stages.length; s++) {
      const { sx, sy, rounds, untilStable } = stages[s];
      // The stage's windows go into the shared slots (no other thread is running now).
      const tilings = offsets.map(([ox, oy]) => makeWindows(grid, sx, sy, window, ox, oy));
      tilings.forEach(({ count, start, cells }, k) => {
        mem.tilings[k].start.set(start);
        mem.tilings[k].cells.set(cells);
        mem.lastSolved[k].fill(-1, 0, count);
      });

      for (let round = 0; round < rounds; round++) {
        let roundMoves = 0;
        for (let k = 0; k < tilings.length; k++) {
          if (performance.now() >= deadline) return false;
          const count = tilings[k].count;
          const team = teamSize(threads, count, window);
          const stats = runPhase(k, phaseId++, count, team);
          roundMoves += stats.moved;
          if (trace) {
            post({ type: 'phase', info: { stage: s, round, phase: k, sx, sy, windows: count, team, ...stats } });
          }
          if (stats.timedOut) return false;
        }
        if (untilStable && roundMoves === 0) break;
      }
    }
    return true;
  }
}
